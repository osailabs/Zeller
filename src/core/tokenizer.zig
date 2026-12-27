//! Zero-Python Pure-Zig HuggingFace `tokenizer.json` BPE Tokenizer.
//!
//! Supports `OSAILABS/Inkling-2-3.6B` (200K vocab + 424K merges, `o200k_base` regex,
//! `ByteLevel` pre-tokenizer/decoder, v0.20+ array-pair merges) as well as GPT-2,
//! `cl100k_base` (Llama-3 / Qwen), and legacy space-separated string merges.
//!
//! Key performance properties:
//! - Fast streaming RFC 8259 JSON cursor (zero DOM tree allocation).
//! - String storage backed by an internal `ArenaAllocator` (caller may free `json_bytes`
//!   immediately after `loadFromMemory`).
//! - Integer-only BPE merge table: `u64 (left_id << 32 | right_id) -> { rank, merged_id }`
//!   with splitmix64 hashing and zero string concatenation during `encode`.
//! - Exact hand-written UTF-8 `o200k_base` / `cl100k_base` / `gpt2` pre-tokenizers.

const std = @import("std");

pub const PreTokenizerMode = enum {
    o200k_base,
    cl100k_base,
    gpt2,
    none,
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
};

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool = false,
    single_word: bool = false,
    lstrip: bool = false,
    rstrip: bool = false,
};

pub const MergeEntry = struct {
    rank: u32,
    merged_id: u32,
};

const U64FastContext = struct {
    pub fn hash(_: @This(), key: u64) u64 {
        var x = key;
        x ^= x >> 30;
        x *%= 0xbf58476d1ce4e5b9;
        x ^= x >> 27;
        x *%= 0x94d049bb133111eb;
        x ^= x >> 31;
        return x;
    }

    pub fn eql(_: @This(), a: u64, b: u64) bool {
        return a == b;
    }
};

const MergeMap = std.HashMapUnmanaged(u64, MergeEntry, U64FastContext, 80);

const MAX_VOCAB_ID: u32 = 16 * 1024 * 1024;
const MAX_FILE_BYTES: usize = 256 * 1024 * 1024;
const PAIR_HEAP_THRESHOLD: usize = 64;

inline fn pairKey(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | @as(u64, right);
}

// ---------------------------------------------------------------------------
// Comptime GPT-2 ByteLevel reversible byte <-> Unicode tables
// ---------------------------------------------------------------------------

const ByteLevelTables = struct {
    utf8: [256][2]u8,
    utf8_len: [256]u8,
    cp_to_byte: [0x144]i16,
};

fn buildByteLevelTables() ByteLevelTables {
    @setEvalBranchQuota(10_000);
    var t: ByteLevelTables = .{
        .utf8 = [_][2]u8{.{ 0, 0 }} ** 256,
        .utf8_len = [_]u8{0} ** 256,
        .cp_to_byte = [_]i16{-1} ** 0x144,
    };

    var next_extra: u21 = 0x100;
    var b: usize = 0;
    while (b < 256) : (b += 1) {
        const direct = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        const cp: u21 = if (direct) @intCast(b) else blk: {
            const c = next_extra;
            next_extra += 1;
            break :blk c;
        };
        t.cp_to_byte[cp] = @intCast(b);
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        if (n > 2) @compileError("GPT-2 ByteLevel codepoint unexpectedly exceeded 2 UTF-8 bytes");
        t.utf8_len[b] = @intCast(n);
        t.utf8[b][0] = buf[0];
        t.utf8[b][1] = if (n > 1) buf[1] else 0;
    }
    if (next_extra != 0x144) @compileError("GPT-2 ByteLevel table size mismatch");
    return t;
}

const byte_level_tables = buildByteLevelTables();

pub inline fn byteToUtf8Slice(b: u8) []const u8 {
    return byte_level_tables.utf8[b][0..byte_level_tables.utf8_len[b]];
}

pub inline fn unicodeToByte(cp: u21) ?u8 {
    if (cp >= byte_level_tables.cp_to_byte.len) return null;
    const v = byte_level_tables.cp_to_byte[cp];
    if (v < 0) return null;
    return @intCast(v);
}

// ---------------------------------------------------------------------------
// Fast streaming RFC 8259 JSON cursor
// ---------------------------------------------------------------------------

const JsonCursor = struct {
    input: []const u8,
    pos: usize = 0,

    inline fn skipWs(self: *JsonCursor) void {
        while (self.pos < self.input.len) : (self.pos += 1) {
            switch (self.input[self.pos]) {
                ' ', '\t', '\r', '\n' => {},
                else => return,
            }
        }
    }

    inline fn peek(self: *JsonCursor) !u8 {
        self.skipWs();
        if (self.pos >= self.input.len) return error.InvalidTokenizerJson;
        return self.input[self.pos];
    }

    inline fn expectByte(self: *JsonCursor, ch: u8) !void {
        self.skipWs();
        if (self.pos >= self.input.len or self.input[self.pos] != ch) return error.InvalidTokenizerJson;
        self.pos += 1;
    }

    inline fn parseHex4(s: []const u8) !u16 {
        if (s.len < 4) return error.InvalidTokenizerJson;
        var v: u16 = 0;
        for (s[0..4]) |c| {
            const d: u16 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => return error.InvalidTokenizerJson,
            };
            v = (v << 4) | d;
        }
        return v;
    }

    /// Parses a JSON string. If the string contains no escape sequences, returns a zero-copy
    /// slice directly into `self.input` (`escaped == false`). Otherwise unescapes into `scratch`
    /// and returns `scratch.items` (`escaped == true`).
    fn parseStringRef(self: *JsonCursor, scratch: *std.ArrayListUnmanaged(u8), scratch_alloc: std.mem.Allocator) ![]const u8 {
        try self.expectByte('"');
        const start = self.pos;
        const input = self.input;

        // Fast path: scan until closing quote, backslash, or unescaped control char.
        while (self.pos < input.len) : (self.pos += 1) {
            const c = input[self.pos];
            if (c == '"') {
                const slice = input[start..self.pos];
                self.pos += 1;
                return slice;
            }
            if (c == '\\') break;
            if (c < 0x20) return error.InvalidTokenizerJson;
        }
        if (self.pos >= input.len) return error.InvalidTokenizerJson;

        // Slow path: unescape into `scratch`.
        scratch.clearRetainingCapacity();
        try scratch.appendSlice(scratch_alloc, input[start..self.pos]);

        while (self.pos < input.len) {
            const c = input[self.pos];
            if (c == '"') {
                self.pos += 1;
                return scratch.items;
            }
            if (c == '\\') {
                self.pos += 1;
                if (self.pos >= input.len) return error.InvalidTokenizerJson;
                const esc = input[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"' => try scratch.append(scratch_alloc, '"'),
                    '\\' => try scratch.append(scratch_alloc, '\\'),
                    '/' => try scratch.append(scratch_alloc, '/'),
                    'b' => try scratch.append(scratch_alloc, 0x08),
                    'f' => try scratch.append(scratch_alloc, 0x0C),
                    'n' => try scratch.append(scratch_alloc, '\n'),
                    'r' => try scratch.append(scratch_alloc, '\r'),
                    't' => try scratch.append(scratch_alloc, '\t'),
                    'u' => {
                        if (self.pos + 4 > input.len) return error.InvalidTokenizerJson;
                        const unit1 = try parseHex4(input[self.pos .. self.pos + 4]);
                        self.pos += 4;
                        var cp: u21 = undefined;
                        if (unit1 >= 0xD800 and unit1 <= 0xDBFF) {
                            if (self.pos + 6 > input.len or input[self.pos] != '\\' or input[self.pos + 1] != 'u') {
                                return error.InvalidTokenizerJson;
                            }
                            const unit2 = try parseHex4(input[self.pos + 2 .. self.pos + 6]);
                            if (unit2 < 0xDC00 or unit2 > 0xDFFF) return error.InvalidTokenizerJson;
                            self.pos += 6;
                            cp = 0x10000 + ((@as(u21, unit1 - 0xD800) << 10) | @as(u21, unit2 - 0xDC00));
                        } else if (unit1 >= 0xDC00 and unit1 <= 0xDFFF) {
                            return error.InvalidTokenizerJson;
                        } else {
                            cp = unit1;
                        }
                        var ubuf: [4]u8 = undefined;
                        const ulen = try std.unicode.utf8Encode(cp, &ubuf);
                        try scratch.appendSlice(scratch_alloc, ubuf[0..ulen]);
                    },
                    else => return error.InvalidTokenizerJson,
                }
            } else if (c < 0x20) {
                return error.InvalidTokenizerJson;
            } else {
                try scratch.append(scratch_alloc, c);
                self.pos += 1;
            }
        }
        return error.InvalidTokenizerJson;
    }

    fn parseStringOwned(self: *JsonCursor, arena_alloc: std.mem.Allocator, scratch: *std.ArrayListUnmanaged(u8), scratch_alloc: std.mem.Allocator) ![]const u8 {
        const ref = try self.parseStringRef(scratch, scratch_alloc);
        return try arena_alloc.dupe(u8, ref);
    }

    fn parseU32(self: *JsonCursor) !u32 {
        self.skipWs();
        const start = self.pos;
        var val: u64 = 0;
        while (self.pos < self.input.len) : (self.pos += 1) {
            const c = self.input[self.pos];
            if (c < '0' or c > '9') break;
            val = val * 10 + (c - '0');
            if (val > std.math.maxInt(u32)) return error.InvalidTokenizerJson;
        }
        if (self.pos == start) return error.InvalidTokenizerJson;
        return @intCast(val);
    }

    fn parseBool(self: *JsonCursor) !bool {
        self.skipWs();
        if (std.mem.startsWith(u8, self.input[self.pos..], "true")) {
            self.pos += 4;
            return true;
        }
        if (std.mem.startsWith(u8, self.input[self.pos..], "false")) {
            self.pos += 5;
            return false;
        }
        return error.InvalidTokenizerJson;
    }

    fn skipString(self: *JsonCursor) !void {
        try self.expectByte('"');
        const input = self.input;
        while (self.pos < input.len) {
            const c = input[self.pos];
            if (c == '"') {
                self.pos += 1;
                return;
            }
            if (c == '\\') {
                if (self.pos + 2 > input.len) return error.InvalidTokenizerJson;
                self.pos += 2;
            } else if (c < 0x20) {
                return error.InvalidTokenizerJson;
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidTokenizerJson;
    }

    fn skipValue(self: *JsonCursor) anyerror!void {
        const ch = try self.peek();
        switch (ch) {
            '"' => try self.skipString(),
            '{' => {
                self.pos += 1;
                if ((try self.peek()) == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipString();
                    try self.expectByte(':');
                    try self.skipValue();
                    const sep = try self.peek();
                    if (sep == ',') {
                        self.pos += 1;
                    } else if (sep == '}') {
                        self.pos += 1;
                        return;
                    } else return error.InvalidTokenizerJson;
                }
            },
            '[' => {
                self.pos += 1;
                if ((try self.peek()) == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue();
                    const sep = try self.peek();
                    if (sep == ',') {
                        self.pos += 1;
                    } else if (sep == ']') {
                        self.pos += 1;
                        return;
                    } else return error.InvalidTokenizerJson;
                }
            },
            't' => {
                if (!std.mem.startsWith(u8, self.input[self.pos..], "true")) return error.InvalidTokenizerJson;
                self.pos += 4;
            },
            'f' => {
                if (!std.mem.startsWith(u8, self.input[self.pos..], "false")) return error.InvalidTokenizerJson;
                self.pos += 5;
            },
            'n' => {
                if (!std.mem.startsWith(u8, self.input[self.pos..], "null")) return error.InvalidTokenizerJson;
                self.pos += 4;
            },
            '-', '0'...'9' => {
                if (self.input[self.pos] == '-') self.pos += 1;
                const dstart = self.pos;
                while (self.pos < self.input.len and self.input[self.pos] >= '0' and self.input[self.pos] <= '9') self.pos += 1;
                if (self.pos == dstart) return error.InvalidTokenizerJson;
                if (self.pos < self.input.len and self.input[self.pos] == '.') {
                    self.pos += 1;
                    const fstart = self.pos;
                    while (self.pos < self.input.len and self.input[self.pos] >= '0' and self.input[self.pos] <= '9') self.pos += 1;
                    if (self.pos == fstart) return error.InvalidTokenizerJson;
                }
                if (self.pos < self.input.len and (self.input[self.pos] == 'e' or self.input[self.pos] == 'E')) {
                    self.pos += 1;
                    if (self.pos < self.input.len and (self.input[self.pos] == '+' or self.input[self.pos] == '-')) self.pos += 1;
                    const estart = self.pos;
                    while (self.pos < self.input.len and self.input[self.pos] >= '0' and self.input[self.pos] <= '9') self.pos += 1;
                    if (self.pos == estart) return error.InvalidTokenizerJson;
                }
            },
            else => return error.InvalidTokenizerJson,
        }
    }
};

// ---------------------------------------------------------------------------
// Unicode character classification & exact o200k_base / cl100k_base / gpt2
// ---------------------------------------------------------------------------

const CharInfo = struct {
    cp: u21,
    byte_len: usize,
    is_ws: bool,
    is_nl: bool,
    is_num: bool,
    is_letter: bool,
    is_upper: bool, // Lu | Lt
    is_lower: bool, // Ll
    is_lm_or_lo: bool, // Lm | Lo
    is_mark: bool, // M
};

inline fn isAsciiWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0B or c == 0x0C;
}

const UnicodeRange = struct {
    lo: u21,
    hi: u21,
    step: u8,
};

/// O(log N) lookup across exact Unicode 16.0.0 step-compressed category ranges (cp >= 0x80).
inline fn inUnicodeRanges(cp: u21, ranges: []const UnicodeRange) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return r.step == 1 or ((cp - r.lo) % r.step) == 0;
        }
    }
    return false;
}

const unicode_ws_ranges = [_]UnicodeRange{
    .{ .lo = 0x85, .hi = 0x85, .step = 1 },     .{ .lo = 0xA0, .hi = 0xA0, .step = 1 },     .{ .lo = 0x1680, .hi = 0x1680, .step = 1 }, .{ .lo = 0x2000, .hi = 0x200A, .step = 1 },
    .{ .lo = 0x2028, .hi = 0x2029, .step = 1 }, .{ .lo = 0x202F, .hi = 0x202F, .step = 1 }, .{ .lo = 0x205F, .hi = 0x205F, .step = 1 }, .{ .lo = 0x3000, .hi = 0x3000, .step = 1 },
};

const unicode_mark_ranges = [_]UnicodeRange{
    .{ .lo = 0x300, .hi = 0x36F, .step = 1 },     .{ .lo = 0x483, .hi = 0x489, .step = 1 },     .{ .lo = 0x591, .hi = 0x5BD, .step = 1 },     .{ .lo = 0x5BF, .hi = 0x5BF, .step = 1 },
    .{ .lo = 0x5C1, .hi = 0x5C2, .step = 1 },     .{ .lo = 0x5C4, .hi = 0x5C5, .step = 1 },     .{ .lo = 0x5C7, .hi = 0x5C7, .step = 1 },     .{ .lo = 0x610, .hi = 0x61A, .step = 1 },
    .{ .lo = 0x64B, .hi = 0x65F, .step = 1 },     .{ .lo = 0x670, .hi = 0x670, .step = 1 },     .{ .lo = 0x6D6, .hi = 0x6DC, .step = 1 },     .{ .lo = 0x6DF, .hi = 0x6E4, .step = 1 },
    .{ .lo = 0x6E7, .hi = 0x6E8, .step = 1 },     .{ .lo = 0x6EA, .hi = 0x6ED, .step = 1 },     .{ .lo = 0x711, .hi = 0x711, .step = 1 },     .{ .lo = 0x730, .hi = 0x74A, .step = 1 },
    .{ .lo = 0x7A6, .hi = 0x7B0, .step = 1 },     .{ .lo = 0x7EB, .hi = 0x7F3, .step = 1 },     .{ .lo = 0x7FD, .hi = 0x7FD, .step = 1 },     .{ .lo = 0x816, .hi = 0x819, .step = 1 },
    .{ .lo = 0x81B, .hi = 0x823, .step = 1 },     .{ .lo = 0x825, .hi = 0x827, .step = 1 },     .{ .lo = 0x829, .hi = 0x82D, .step = 1 },     .{ .lo = 0x859, .hi = 0x85B, .step = 1 },
    .{ .lo = 0x897, .hi = 0x89F, .step = 1 },     .{ .lo = 0x8CA, .hi = 0x8E1, .step = 1 },     .{ .lo = 0x8E3, .hi = 0x903, .step = 1 },     .{ .lo = 0x93A, .hi = 0x93C, .step = 1 },
    .{ .lo = 0x93E, .hi = 0x94F, .step = 1 },     .{ .lo = 0x951, .hi = 0x957, .step = 1 },     .{ .lo = 0x962, .hi = 0x963, .step = 1 },     .{ .lo = 0x981, .hi = 0x983, .step = 1 },
    .{ .lo = 0x9BC, .hi = 0x9BC, .step = 1 },     .{ .lo = 0x9BE, .hi = 0x9C4, .step = 1 },     .{ .lo = 0x9C7, .hi = 0x9C8, .step = 1 },     .{ .lo = 0x9CB, .hi = 0x9CD, .step = 1 },
    .{ .lo = 0x9D7, .hi = 0x9D7, .step = 1 },     .{ .lo = 0x9E2, .hi = 0x9E3, .step = 1 },     .{ .lo = 0x9FE, .hi = 0x9FE, .step = 1 },     .{ .lo = 0xA01, .hi = 0xA03, .step = 1 },
    .{ .lo = 0xA3C, .hi = 0xA3C, .step = 1 },     .{ .lo = 0xA3E, .hi = 0xA42, .step = 1 },     .{ .lo = 0xA47, .hi = 0xA48, .step = 1 },     .{ .lo = 0xA4B, .hi = 0xA4D, .step = 1 },
    .{ .lo = 0xA51, .hi = 0xA51, .step = 1 },     .{ .lo = 0xA70, .hi = 0xA71, .step = 1 },     .{ .lo = 0xA75, .hi = 0xA75, .step = 1 },     .{ .lo = 0xA81, .hi = 0xA83, .step = 1 },
    .{ .lo = 0xABC, .hi = 0xABC, .step = 1 },     .{ .lo = 0xABE, .hi = 0xAC5, .step = 1 },     .{ .lo = 0xAC7, .hi = 0xAC9, .step = 1 },     .{ .lo = 0xACB, .hi = 0xACD, .step = 1 },
    .{ .lo = 0xAE2, .hi = 0xAE3, .step = 1 },     .{ .lo = 0xAFA, .hi = 0xAFF, .step = 1 },     .{ .lo = 0xB01, .hi = 0xB03, .step = 1 },     .{ .lo = 0xB3C, .hi = 0xB3C, .step = 1 },
    .{ .lo = 0xB3E, .hi = 0xB44, .step = 1 },     .{ .lo = 0xB47, .hi = 0xB48, .step = 1 },     .{ .lo = 0xB4B, .hi = 0xB4D, .step = 1 },     .{ .lo = 0xB55, .hi = 0xB57, .step = 1 },
    .{ .lo = 0xB62, .hi = 0xB63, .step = 1 },     .{ .lo = 0xB82, .hi = 0xB82, .step = 1 },     .{ .lo = 0xBBE, .hi = 0xBC2, .step = 1 },     .{ .lo = 0xBC6, .hi = 0xBC8, .step = 1 },
    .{ .lo = 0xBCA, .hi = 0xBCD, .step = 1 },     .{ .lo = 0xBD7, .hi = 0xBD7, .step = 1 },     .{ .lo = 0xC00, .hi = 0xC04, .step = 1 },     .{ .lo = 0xC3C, .hi = 0xC3C, .step = 1 },
    .{ .lo = 0xC3E, .hi = 0xC44, .step = 1 },     .{ .lo = 0xC46, .hi = 0xC48, .step = 1 },     .{ .lo = 0xC4A, .hi = 0xC4D, .step = 1 },     .{ .lo = 0xC55, .hi = 0xC56, .step = 1 },
    .{ .lo = 0xC62, .hi = 0xC63, .step = 1 },     .{ .lo = 0xC81, .hi = 0xC83, .step = 1 },     .{ .lo = 0xCBC, .hi = 0xCBC, .step = 1 },     .{ .lo = 0xCBE, .hi = 0xCC4, .step = 1 },
    .{ .lo = 0xCC6, .hi = 0xCC8, .step = 1 },     .{ .lo = 0xCCA, .hi = 0xCCD, .step = 1 },     .{ .lo = 0xCD5, .hi = 0xCD6, .step = 1 },     .{ .lo = 0xCE2, .hi = 0xCE3, .step = 1 },
    .{ .lo = 0xCF3, .hi = 0xCF3, .step = 1 },     .{ .lo = 0xD00, .hi = 0xD03, .step = 1 },     .{ .lo = 0xD3B, .hi = 0xD3C, .step = 1 },     .{ .lo = 0xD3E, .hi = 0xD44, .step = 1 },
    .{ .lo = 0xD46, .hi = 0xD48, .step = 1 },     .{ .lo = 0xD4A, .hi = 0xD4D, .step = 1 },     .{ .lo = 0xD57, .hi = 0xD57, .step = 1 },     .{ .lo = 0xD62, .hi = 0xD63, .step = 1 },
    .{ .lo = 0xD81, .hi = 0xD83, .step = 1 },     .{ .lo = 0xDCA, .hi = 0xDCA, .step = 1 },     .{ .lo = 0xDCF, .hi = 0xDD4, .step = 1 },     .{ .lo = 0xDD6, .hi = 0xDD6, .step = 1 },
    .{ .lo = 0xDD8, .hi = 0xDDF, .step = 1 },     .{ .lo = 0xDF2, .hi = 0xDF3, .step = 1 },     .{ .lo = 0xE31, .hi = 0xE31, .step = 1 },     .{ .lo = 0xE34, .hi = 0xE3A, .step = 1 },
    .{ .lo = 0xE47, .hi = 0xE4E, .step = 1 },     .{ .lo = 0xEB1, .hi = 0xEB1, .step = 1 },     .{ .lo = 0xEB4, .hi = 0xEBC, .step = 1 },     .{ .lo = 0xEC8, .hi = 0xECE, .step = 1 },
    .{ .lo = 0xF18, .hi = 0xF19, .step = 1 },     .{ .lo = 0xF35, .hi = 0xF39, .step = 2 },     .{ .lo = 0xF3E, .hi = 0xF3F, .step = 1 },     .{ .lo = 0xF71, .hi = 0xF84, .step = 1 },
    .{ .lo = 0xF86, .hi = 0xF87, .step = 1 },     .{ .lo = 0xF8D, .hi = 0xF97, .step = 1 },     .{ .lo = 0xF99, .hi = 0xFBC, .step = 1 },     .{ .lo = 0xFC6, .hi = 0xFC6, .step = 1 },
    .{ .lo = 0x102B, .hi = 0x103E, .step = 1 },   .{ .lo = 0x1056, .hi = 0x1059, .step = 1 },   .{ .lo = 0x105E, .hi = 0x1060, .step = 1 },   .{ .lo = 0x1062, .hi = 0x1064, .step = 1 },
    .{ .lo = 0x1067, .hi = 0x106D, .step = 1 },   .{ .lo = 0x1071, .hi = 0x1074, .step = 1 },   .{ .lo = 0x1082, .hi = 0x108D, .step = 1 },   .{ .lo = 0x108F, .hi = 0x108F, .step = 1 },
    .{ .lo = 0x109A, .hi = 0x109D, .step = 1 },   .{ .lo = 0x135D, .hi = 0x135F, .step = 1 },   .{ .lo = 0x1712, .hi = 0x1715, .step = 1 },   .{ .lo = 0x1732, .hi = 0x1734, .step = 1 },
    .{ .lo = 0x1752, .hi = 0x1753, .step = 1 },   .{ .lo = 0x1772, .hi = 0x1773, .step = 1 },   .{ .lo = 0x17B4, .hi = 0x17D3, .step = 1 },   .{ .lo = 0x17DD, .hi = 0x17DD, .step = 1 },
    .{ .lo = 0x180B, .hi = 0x180D, .step = 1 },   .{ .lo = 0x180F, .hi = 0x180F, .step = 1 },   .{ .lo = 0x1885, .hi = 0x1886, .step = 1 },   .{ .lo = 0x18A9, .hi = 0x18A9, .step = 1 },
    .{ .lo = 0x1920, .hi = 0x192B, .step = 1 },   .{ .lo = 0x1930, .hi = 0x193B, .step = 1 },   .{ .lo = 0x1A17, .hi = 0x1A1B, .step = 1 },   .{ .lo = 0x1A55, .hi = 0x1A5E, .step = 1 },
    .{ .lo = 0x1A60, .hi = 0x1A7C, .step = 1 },   .{ .lo = 0x1A7F, .hi = 0x1A7F, .step = 1 },   .{ .lo = 0x1AB0, .hi = 0x1ACE, .step = 1 },   .{ .lo = 0x1B00, .hi = 0x1B04, .step = 1 },
    .{ .lo = 0x1B34, .hi = 0x1B44, .step = 1 },   .{ .lo = 0x1B6B, .hi = 0x1B73, .step = 1 },   .{ .lo = 0x1B80, .hi = 0x1B82, .step = 1 },   .{ .lo = 0x1BA1, .hi = 0x1BAD, .step = 1 },
    .{ .lo = 0x1BE6, .hi = 0x1BF3, .step = 1 },   .{ .lo = 0x1C24, .hi = 0x1C37, .step = 1 },   .{ .lo = 0x1CD0, .hi = 0x1CD2, .step = 1 },   .{ .lo = 0x1CD4, .hi = 0x1CE8, .step = 1 },
    .{ .lo = 0x1CED, .hi = 0x1CED, .step = 1 },   .{ .lo = 0x1CF4, .hi = 0x1CF4, .step = 1 },   .{ .lo = 0x1CF7, .hi = 0x1CF9, .step = 1 },   .{ .lo = 0x1DC0, .hi = 0x1DFF, .step = 1 },
    .{ .lo = 0x20D0, .hi = 0x20F0, .step = 1 },   .{ .lo = 0x2CEF, .hi = 0x2CF1, .step = 1 },   .{ .lo = 0x2D7F, .hi = 0x2D7F, .step = 1 },   .{ .lo = 0x2DE0, .hi = 0x2DFF, .step = 1 },
    .{ .lo = 0x302A, .hi = 0x302F, .step = 1 },   .{ .lo = 0x3099, .hi = 0x309A, .step = 1 },   .{ .lo = 0xA66F, .hi = 0xA672, .step = 1 },   .{ .lo = 0xA674, .hi = 0xA67D, .step = 1 },
    .{ .lo = 0xA69E, .hi = 0xA69F, .step = 1 },   .{ .lo = 0xA6F0, .hi = 0xA6F1, .step = 1 },   .{ .lo = 0xA802, .hi = 0xA802, .step = 1 },   .{ .lo = 0xA806, .hi = 0xA806, .step = 1 },
    .{ .lo = 0xA80B, .hi = 0xA80B, .step = 1 },   .{ .lo = 0xA823, .hi = 0xA827, .step = 1 },   .{ .lo = 0xA82C, .hi = 0xA82C, .step = 1 },   .{ .lo = 0xA880, .hi = 0xA881, .step = 1 },
    .{ .lo = 0xA8B4, .hi = 0xA8C5, .step = 1 },   .{ .lo = 0xA8E0, .hi = 0xA8F1, .step = 1 },   .{ .lo = 0xA8FF, .hi = 0xA8FF, .step = 1 },   .{ .lo = 0xA926, .hi = 0xA92D, .step = 1 },
    .{ .lo = 0xA947, .hi = 0xA953, .step = 1 },   .{ .lo = 0xA980, .hi = 0xA983, .step = 1 },   .{ .lo = 0xA9B3, .hi = 0xA9C0, .step = 1 },   .{ .lo = 0xA9E5, .hi = 0xA9E5, .step = 1 },
    .{ .lo = 0xAA29, .hi = 0xAA36, .step = 1 },   .{ .lo = 0xAA43, .hi = 0xAA43, .step = 1 },   .{ .lo = 0xAA4C, .hi = 0xAA4D, .step = 1 },   .{ .lo = 0xAA7B, .hi = 0xAA7D, .step = 1 },
    .{ .lo = 0xAAB0, .hi = 0xAAB0, .step = 1 },   .{ .lo = 0xAAB2, .hi = 0xAAB4, .step = 1 },   .{ .lo = 0xAAB7, .hi = 0xAAB8, .step = 1 },   .{ .lo = 0xAABE, .hi = 0xAABF, .step = 1 },
    .{ .lo = 0xAAC1, .hi = 0xAAC1, .step = 1 },   .{ .lo = 0xAAEB, .hi = 0xAAEF, .step = 1 },   .{ .lo = 0xAAF5, .hi = 0xAAF6, .step = 1 },   .{ .lo = 0xABE3, .hi = 0xABEA, .step = 1 },
    .{ .lo = 0xABEC, .hi = 0xABED, .step = 1 },   .{ .lo = 0xFB1E, .hi = 0xFB1E, .step = 1 },   .{ .lo = 0xFE00, .hi = 0xFE0F, .step = 1 },   .{ .lo = 0xFE20, .hi = 0xFE2F, .step = 1 },
    .{ .lo = 0x101FD, .hi = 0x101FD, .step = 1 }, .{ .lo = 0x102E0, .hi = 0x102E0, .step = 1 }, .{ .lo = 0x10376, .hi = 0x1037A, .step = 1 }, .{ .lo = 0x10A01, .hi = 0x10A03, .step = 1 },
    .{ .lo = 0x10A05, .hi = 0x10A06, .step = 1 }, .{ .lo = 0x10A0C, .hi = 0x10A0F, .step = 1 }, .{ .lo = 0x10A38, .hi = 0x10A3A, .step = 1 }, .{ .lo = 0x10A3F, .hi = 0x10A3F, .step = 1 },
    .{ .lo = 0x10AE5, .hi = 0x10AE6, .step = 1 }, .{ .lo = 0x10D24, .hi = 0x10D27, .step = 1 }, .{ .lo = 0x10D69, .hi = 0x10D6D, .step = 1 }, .{ .lo = 0x10EAB, .hi = 0x10EAC, .step = 1 },
    .{ .lo = 0x10EFC, .hi = 0x10EFF, .step = 1 }, .{ .lo = 0x10F46, .hi = 0x10F50, .step = 1 }, .{ .lo = 0x10F82, .hi = 0x10F85, .step = 1 }, .{ .lo = 0x11000, .hi = 0x11002, .step = 1 },
    .{ .lo = 0x11038, .hi = 0x11046, .step = 1 }, .{ .lo = 0x11070, .hi = 0x11070, .step = 1 }, .{ .lo = 0x11073, .hi = 0x11074, .step = 1 }, .{ .lo = 0x1107F, .hi = 0x11082, .step = 1 },
    .{ .lo = 0x110B0, .hi = 0x110BA, .step = 1 }, .{ .lo = 0x110C2, .hi = 0x110C2, .step = 1 }, .{ .lo = 0x11100, .hi = 0x11102, .step = 1 }, .{ .lo = 0x11127, .hi = 0x11134, .step = 1 },
    .{ .lo = 0x11145, .hi = 0x11146, .step = 1 }, .{ .lo = 0x11173, .hi = 0x11173, .step = 1 }, .{ .lo = 0x11180, .hi = 0x11182, .step = 1 }, .{ .lo = 0x111B3, .hi = 0x111C0, .step = 1 },
    .{ .lo = 0x111C9, .hi = 0x111CC, .step = 1 }, .{ .lo = 0x111CE, .hi = 0x111CF, .step = 1 }, .{ .lo = 0x1122C, .hi = 0x11237, .step = 1 }, .{ .lo = 0x1123E, .hi = 0x1123E, .step = 1 },
    .{ .lo = 0x11241, .hi = 0x11241, .step = 1 }, .{ .lo = 0x112DF, .hi = 0x112EA, .step = 1 }, .{ .lo = 0x11300, .hi = 0x11303, .step = 1 }, .{ .lo = 0x1133B, .hi = 0x1133C, .step = 1 },
    .{ .lo = 0x1133E, .hi = 0x11344, .step = 1 }, .{ .lo = 0x11347, .hi = 0x11348, .step = 1 }, .{ .lo = 0x1134B, .hi = 0x1134D, .step = 1 }, .{ .lo = 0x11357, .hi = 0x11357, .step = 1 },
    .{ .lo = 0x11362, .hi = 0x11363, .step = 1 }, .{ .lo = 0x11366, .hi = 0x1136C, .step = 1 }, .{ .lo = 0x11370, .hi = 0x11374, .step = 1 }, .{ .lo = 0x113B8, .hi = 0x113C0, .step = 1 },
    .{ .lo = 0x113C2, .hi = 0x113C2, .step = 1 }, .{ .lo = 0x113C5, .hi = 0x113C5, .step = 1 }, .{ .lo = 0x113C7, .hi = 0x113CA, .step = 1 }, .{ .lo = 0x113CC, .hi = 0x113D0, .step = 1 },
    .{ .lo = 0x113D2, .hi = 0x113D2, .step = 1 }, .{ .lo = 0x113E1, .hi = 0x113E2, .step = 1 }, .{ .lo = 0x11435, .hi = 0x11446, .step = 1 }, .{ .lo = 0x1145E, .hi = 0x1145E, .step = 1 },
    .{ .lo = 0x114B0, .hi = 0x114C3, .step = 1 }, .{ .lo = 0x115AF, .hi = 0x115B5, .step = 1 }, .{ .lo = 0x115B8, .hi = 0x115C0, .step = 1 }, .{ .lo = 0x115DC, .hi = 0x115DD, .step = 1 },
    .{ .lo = 0x11630, .hi = 0x11640, .step = 1 }, .{ .lo = 0x116AB, .hi = 0x116B7, .step = 1 }, .{ .lo = 0x1171D, .hi = 0x1172B, .step = 1 }, .{ .lo = 0x1182C, .hi = 0x1183A, .step = 1 },
    .{ .lo = 0x11930, .hi = 0x11935, .step = 1 }, .{ .lo = 0x11937, .hi = 0x11938, .step = 1 }, .{ .lo = 0x1193B, .hi = 0x1193E, .step = 1 }, .{ .lo = 0x11940, .hi = 0x11940, .step = 1 },
    .{ .lo = 0x11942, .hi = 0x11943, .step = 1 }, .{ .lo = 0x119D1, .hi = 0x119D7, .step = 1 }, .{ .lo = 0x119DA, .hi = 0x119E0, .step = 1 }, .{ .lo = 0x119E4, .hi = 0x119E4, .step = 1 },
    .{ .lo = 0x11A01, .hi = 0x11A0A, .step = 1 }, .{ .lo = 0x11A33, .hi = 0x11A39, .step = 1 }, .{ .lo = 0x11A3B, .hi = 0x11A3E, .step = 1 }, .{ .lo = 0x11A47, .hi = 0x11A47, .step = 1 },
    .{ .lo = 0x11A51, .hi = 0x11A5B, .step = 1 }, .{ .lo = 0x11A8A, .hi = 0x11A99, .step = 1 }, .{ .lo = 0x11C2F, .hi = 0x11C36, .step = 1 }, .{ .lo = 0x11C38, .hi = 0x11C3F, .step = 1 },
    .{ .lo = 0x11C92, .hi = 0x11CA7, .step = 1 }, .{ .lo = 0x11CA9, .hi = 0x11CB6, .step = 1 }, .{ .lo = 0x11D31, .hi = 0x11D36, .step = 1 }, .{ .lo = 0x11D3A, .hi = 0x11D3A, .step = 1 },
    .{ .lo = 0x11D3C, .hi = 0x11D3D, .step = 1 }, .{ .lo = 0x11D3F, .hi = 0x11D45, .step = 1 }, .{ .lo = 0x11D47, .hi = 0x11D47, .step = 1 }, .{ .lo = 0x11D8A, .hi = 0x11D8E, .step = 1 },
    .{ .lo = 0x11D90, .hi = 0x11D91, .step = 1 }, .{ .lo = 0x11D93, .hi = 0x11D97, .step = 1 }, .{ .lo = 0x11EF3, .hi = 0x11EF6, .step = 1 }, .{ .lo = 0x11F00, .hi = 0x11F01, .step = 1 },
    .{ .lo = 0x11F03, .hi = 0x11F03, .step = 1 }, .{ .lo = 0x11F34, .hi = 0x11F3A, .step = 1 }, .{ .lo = 0x11F3E, .hi = 0x11F42, .step = 1 }, .{ .lo = 0x11F5A, .hi = 0x11F5A, .step = 1 },
    .{ .lo = 0x13440, .hi = 0x13440, .step = 1 }, .{ .lo = 0x13447, .hi = 0x13455, .step = 1 }, .{ .lo = 0x1611E, .hi = 0x1612F, .step = 1 }, .{ .lo = 0x16AF0, .hi = 0x16AF4, .step = 1 },
    .{ .lo = 0x16B30, .hi = 0x16B36, .step = 1 }, .{ .lo = 0x16F4F, .hi = 0x16F4F, .step = 1 }, .{ .lo = 0x16F51, .hi = 0x16F87, .step = 1 }, .{ .lo = 0x16F8F, .hi = 0x16F92, .step = 1 },
    .{ .lo = 0x16FE4, .hi = 0x16FE4, .step = 1 }, .{ .lo = 0x16FF0, .hi = 0x16FF1, .step = 1 }, .{ .lo = 0x1BC9D, .hi = 0x1BC9E, .step = 1 }, .{ .lo = 0x1CF00, .hi = 0x1CF2D, .step = 1 },
    .{ .lo = 0x1CF30, .hi = 0x1CF46, .step = 1 }, .{ .lo = 0x1D165, .hi = 0x1D169, .step = 1 }, .{ .lo = 0x1D16D, .hi = 0x1D172, .step = 1 }, .{ .lo = 0x1D17B, .hi = 0x1D182, .step = 1 },
    .{ .lo = 0x1D185, .hi = 0x1D18B, .step = 1 }, .{ .lo = 0x1D1AA, .hi = 0x1D1AD, .step = 1 }, .{ .lo = 0x1D242, .hi = 0x1D244, .step = 1 }, .{ .lo = 0x1DA00, .hi = 0x1DA36, .step = 1 },
    .{ .lo = 0x1DA3B, .hi = 0x1DA6C, .step = 1 }, .{ .lo = 0x1DA75, .hi = 0x1DA75, .step = 1 }, .{ .lo = 0x1DA84, .hi = 0x1DA84, .step = 1 }, .{ .lo = 0x1DA9B, .hi = 0x1DA9F, .step = 1 },
    .{ .lo = 0x1DAA1, .hi = 0x1DAAF, .step = 1 }, .{ .lo = 0x1E000, .hi = 0x1E006, .step = 1 }, .{ .lo = 0x1E008, .hi = 0x1E018, .step = 1 }, .{ .lo = 0x1E01B, .hi = 0x1E021, .step = 1 },
    .{ .lo = 0x1E023, .hi = 0x1E024, .step = 1 }, .{ .lo = 0x1E026, .hi = 0x1E02A, .step = 1 }, .{ .lo = 0x1E08F, .hi = 0x1E08F, .step = 1 }, .{ .lo = 0x1E130, .hi = 0x1E136, .step = 1 },
    .{ .lo = 0x1E2AE, .hi = 0x1E2AE, .step = 1 }, .{ .lo = 0x1E2EC, .hi = 0x1E2EF, .step = 1 }, .{ .lo = 0x1E4EC, .hi = 0x1E4EF, .step = 1 }, .{ .lo = 0x1E5EE, .hi = 0x1E5EF, .step = 1 },
    .{ .lo = 0x1E8D0, .hi = 0x1E8D6, .step = 1 }, .{ .lo = 0x1E944, .hi = 0x1E94A, .step = 1 }, .{ .lo = 0xE0100, .hi = 0xE01EF, .step = 1 },
};

const unicode_num_ranges = [_]UnicodeRange{
    .{ .lo = 0xB2, .hi = 0xB3, .step = 1 },       .{ .lo = 0xB9, .hi = 0xB9, .step = 1 },       .{ .lo = 0xBC, .hi = 0xBE, .step = 1 },       .{ .lo = 0x660, .hi = 0x669, .step = 1 },
    .{ .lo = 0x6F0, .hi = 0x6F9, .step = 1 },     .{ .lo = 0x7C0, .hi = 0x7C9, .step = 1 },     .{ .lo = 0x966, .hi = 0x96F, .step = 1 },     .{ .lo = 0x9E6, .hi = 0x9EF, .step = 1 },
    .{ .lo = 0x9F4, .hi = 0x9F9, .step = 1 },     .{ .lo = 0xA66, .hi = 0xA6F, .step = 1 },     .{ .lo = 0xAE6, .hi = 0xAEF, .step = 1 },     .{ .lo = 0xB66, .hi = 0xB6F, .step = 1 },
    .{ .lo = 0xB72, .hi = 0xB77, .step = 1 },     .{ .lo = 0xBE6, .hi = 0xBF2, .step = 1 },     .{ .lo = 0xC66, .hi = 0xC6F, .step = 1 },     .{ .lo = 0xC78, .hi = 0xC7E, .step = 1 },
    .{ .lo = 0xCE6, .hi = 0xCEF, .step = 1 },     .{ .lo = 0xD58, .hi = 0xD5E, .step = 1 },     .{ .lo = 0xD66, .hi = 0xD78, .step = 1 },     .{ .lo = 0xDE6, .hi = 0xDEF, .step = 1 },
    .{ .lo = 0xE50, .hi = 0xE59, .step = 1 },     .{ .lo = 0xED0, .hi = 0xED9, .step = 1 },     .{ .lo = 0xF20, .hi = 0xF33, .step = 1 },     .{ .lo = 0x1040, .hi = 0x1049, .step = 1 },
    .{ .lo = 0x1090, .hi = 0x1099, .step = 1 },   .{ .lo = 0x1369, .hi = 0x137C, .step = 1 },   .{ .lo = 0x16EE, .hi = 0x16F0, .step = 1 },   .{ .lo = 0x17E0, .hi = 0x17E9, .step = 1 },
    .{ .lo = 0x17F0, .hi = 0x17F9, .step = 1 },   .{ .lo = 0x1810, .hi = 0x1819, .step = 1 },   .{ .lo = 0x1946, .hi = 0x194F, .step = 1 },   .{ .lo = 0x19D0, .hi = 0x19DA, .step = 1 },
    .{ .lo = 0x1A80, .hi = 0x1A89, .step = 1 },   .{ .lo = 0x1A90, .hi = 0x1A99, .step = 1 },   .{ .lo = 0x1B50, .hi = 0x1B59, .step = 1 },   .{ .lo = 0x1BB0, .hi = 0x1BB9, .step = 1 },
    .{ .lo = 0x1C40, .hi = 0x1C49, .step = 1 },   .{ .lo = 0x1C50, .hi = 0x1C59, .step = 1 },   .{ .lo = 0x2070, .hi = 0x2070, .step = 1 },   .{ .lo = 0x2074, .hi = 0x2079, .step = 1 },
    .{ .lo = 0x2080, .hi = 0x2089, .step = 1 },   .{ .lo = 0x2150, .hi = 0x2182, .step = 1 },   .{ .lo = 0x2185, .hi = 0x2189, .step = 1 },   .{ .lo = 0x2460, .hi = 0x249B, .step = 1 },
    .{ .lo = 0x24EA, .hi = 0x24FF, .step = 1 },   .{ .lo = 0x2776, .hi = 0x2793, .step = 1 },   .{ .lo = 0x2CFD, .hi = 0x2CFD, .step = 1 },   .{ .lo = 0x3007, .hi = 0x3007, .step = 1 },
    .{ .lo = 0x3021, .hi = 0x3029, .step = 1 },   .{ .lo = 0x3038, .hi = 0x303A, .step = 1 },   .{ .lo = 0x3192, .hi = 0x3195, .step = 1 },   .{ .lo = 0x3220, .hi = 0x3229, .step = 1 },
    .{ .lo = 0x3248, .hi = 0x324F, .step = 1 },   .{ .lo = 0x3251, .hi = 0x325F, .step = 1 },   .{ .lo = 0x3280, .hi = 0x3289, .step = 1 },   .{ .lo = 0x32B1, .hi = 0x32BF, .step = 1 },
    .{ .lo = 0xA620, .hi = 0xA629, .step = 1 },   .{ .lo = 0xA6E6, .hi = 0xA6EF, .step = 1 },   .{ .lo = 0xA830, .hi = 0xA835, .step = 1 },   .{ .lo = 0xA8D0, .hi = 0xA8D9, .step = 1 },
    .{ .lo = 0xA900, .hi = 0xA909, .step = 1 },   .{ .lo = 0xA9D0, .hi = 0xA9D9, .step = 1 },   .{ .lo = 0xA9F0, .hi = 0xA9F9, .step = 1 },   .{ .lo = 0xAA50, .hi = 0xAA59, .step = 1 },
    .{ .lo = 0xABF0, .hi = 0xABF9, .step = 1 },   .{ .lo = 0xFF10, .hi = 0xFF19, .step = 1 },   .{ .lo = 0x10107, .hi = 0x10133, .step = 1 }, .{ .lo = 0x10140, .hi = 0x10178, .step = 1 },
    .{ .lo = 0x1018A, .hi = 0x1018B, .step = 1 }, .{ .lo = 0x102E1, .hi = 0x102FB, .step = 1 }, .{ .lo = 0x10320, .hi = 0x10323, .step = 1 }, .{ .lo = 0x10341, .hi = 0x10341, .step = 1 },
    .{ .lo = 0x1034A, .hi = 0x1034A, .step = 1 }, .{ .lo = 0x103D1, .hi = 0x103D5, .step = 1 }, .{ .lo = 0x104A0, .hi = 0x104A9, .step = 1 }, .{ .lo = 0x10858, .hi = 0x1085F, .step = 1 },
    .{ .lo = 0x10879, .hi = 0x1087F, .step = 1 }, .{ .lo = 0x108A7, .hi = 0x108AF, .step = 1 }, .{ .lo = 0x108FB, .hi = 0x108FF, .step = 1 }, .{ .lo = 0x10916, .hi = 0x1091B, .step = 1 },
    .{ .lo = 0x109BC, .hi = 0x109BD, .step = 1 }, .{ .lo = 0x109C0, .hi = 0x109CF, .step = 1 }, .{ .lo = 0x109D2, .hi = 0x109FF, .step = 1 }, .{ .lo = 0x10A40, .hi = 0x10A48, .step = 1 },
    .{ .lo = 0x10A7D, .hi = 0x10A7E, .step = 1 }, .{ .lo = 0x10A9D, .hi = 0x10A9F, .step = 1 }, .{ .lo = 0x10AEB, .hi = 0x10AEF, .step = 1 }, .{ .lo = 0x10B58, .hi = 0x10B5F, .step = 1 },
    .{ .lo = 0x10B78, .hi = 0x10B7F, .step = 1 }, .{ .lo = 0x10BA9, .hi = 0x10BAF, .step = 1 }, .{ .lo = 0x10CFA, .hi = 0x10CFF, .step = 1 }, .{ .lo = 0x10D30, .hi = 0x10D39, .step = 1 },
    .{ .lo = 0x10D40, .hi = 0x10D49, .step = 1 }, .{ .lo = 0x10E60, .hi = 0x10E7E, .step = 1 }, .{ .lo = 0x10F1D, .hi = 0x10F26, .step = 1 }, .{ .lo = 0x10F51, .hi = 0x10F54, .step = 1 },
    .{ .lo = 0x10FC5, .hi = 0x10FCB, .step = 1 }, .{ .lo = 0x11052, .hi = 0x1106F, .step = 1 }, .{ .lo = 0x110F0, .hi = 0x110F9, .step = 1 }, .{ .lo = 0x11136, .hi = 0x1113F, .step = 1 },
    .{ .lo = 0x111D0, .hi = 0x111D9, .step = 1 }, .{ .lo = 0x111E1, .hi = 0x111F4, .step = 1 }, .{ .lo = 0x112F0, .hi = 0x112F9, .step = 1 }, .{ .lo = 0x11450, .hi = 0x11459, .step = 1 },
    .{ .lo = 0x114D0, .hi = 0x114D9, .step = 1 }, .{ .lo = 0x11650, .hi = 0x11659, .step = 1 }, .{ .lo = 0x116C0, .hi = 0x116C9, .step = 1 }, .{ .lo = 0x116D0, .hi = 0x116E3, .step = 1 },
    .{ .lo = 0x11730, .hi = 0x1173B, .step = 1 }, .{ .lo = 0x118E0, .hi = 0x118F2, .step = 1 }, .{ .lo = 0x11950, .hi = 0x11959, .step = 1 }, .{ .lo = 0x11BF0, .hi = 0x11BF9, .step = 1 },
    .{ .lo = 0x11C50, .hi = 0x11C6C, .step = 1 }, .{ .lo = 0x11D50, .hi = 0x11D59, .step = 1 }, .{ .lo = 0x11DA0, .hi = 0x11DA9, .step = 1 }, .{ .lo = 0x11F50, .hi = 0x11F59, .step = 1 },
    .{ .lo = 0x11FC0, .hi = 0x11FD4, .step = 1 }, .{ .lo = 0x12400, .hi = 0x1246E, .step = 1 }, .{ .lo = 0x16130, .hi = 0x16139, .step = 1 }, .{ .lo = 0x16A60, .hi = 0x16A69, .step = 1 },
    .{ .lo = 0x16AC0, .hi = 0x16AC9, .step = 1 }, .{ .lo = 0x16B50, .hi = 0x16B59, .step = 1 }, .{ .lo = 0x16B5B, .hi = 0x16B61, .step = 1 }, .{ .lo = 0x16D70, .hi = 0x16D79, .step = 1 },
    .{ .lo = 0x16E80, .hi = 0x16E96, .step = 1 }, .{ .lo = 0x1CCF0, .hi = 0x1CCF9, .step = 1 }, .{ .lo = 0x1D2C0, .hi = 0x1D2D3, .step = 1 }, .{ .lo = 0x1D2E0, .hi = 0x1D2F3, .step = 1 },
    .{ .lo = 0x1D360, .hi = 0x1D378, .step = 1 }, .{ .lo = 0x1D7CE, .hi = 0x1D7FF, .step = 1 }, .{ .lo = 0x1E140, .hi = 0x1E149, .step = 1 }, .{ .lo = 0x1E2F0, .hi = 0x1E2F9, .step = 1 },
    .{ .lo = 0x1E4F0, .hi = 0x1E4F9, .step = 1 }, .{ .lo = 0x1E5F1, .hi = 0x1E5FA, .step = 1 }, .{ .lo = 0x1E8C7, .hi = 0x1E8CF, .step = 1 }, .{ .lo = 0x1E950, .hi = 0x1E959, .step = 1 },
    .{ .lo = 0x1EC71, .hi = 0x1ECAB, .step = 1 }, .{ .lo = 0x1ECAD, .hi = 0x1ECAF, .step = 1 }, .{ .lo = 0x1ECB1, .hi = 0x1ECB4, .step = 1 }, .{ .lo = 0x1ED01, .hi = 0x1ED2D, .step = 1 },
    .{ .lo = 0x1ED2F, .hi = 0x1ED3D, .step = 1 }, .{ .lo = 0x1F100, .hi = 0x1F10C, .step = 1 }, .{ .lo = 0x1FBF0, .hi = 0x1FBF9, .step = 1 },
};

const unicode_upper_ranges = [_]UnicodeRange{
    .{ .lo = 0xC0, .hi = 0xD6, .step = 1 },       .{ .lo = 0xD8, .hi = 0xDE, .step = 1 },       .{ .lo = 0x100, .hi = 0x136, .step = 2 },     .{ .lo = 0x139, .hi = 0x147, .step = 2 },
    .{ .lo = 0x14A, .hi = 0x178, .step = 2 },     .{ .lo = 0x179, .hi = 0x17D, .step = 2 },     .{ .lo = 0x181, .hi = 0x182, .step = 1 },     .{ .lo = 0x184, .hi = 0x184, .step = 1 },
    .{ .lo = 0x186, .hi = 0x187, .step = 1 },     .{ .lo = 0x189, .hi = 0x18B, .step = 1 },     .{ .lo = 0x18E, .hi = 0x191, .step = 1 },     .{ .lo = 0x193, .hi = 0x194, .step = 1 },
    .{ .lo = 0x196, .hi = 0x198, .step = 1 },     .{ .lo = 0x19C, .hi = 0x19D, .step = 1 },     .{ .lo = 0x19F, .hi = 0x1A0, .step = 1 },     .{ .lo = 0x1A2, .hi = 0x1A6, .step = 2 },
    .{ .lo = 0x1A7, .hi = 0x1A7, .step = 1 },     .{ .lo = 0x1A9, .hi = 0x1A9, .step = 1 },     .{ .lo = 0x1AC, .hi = 0x1AC, .step = 1 },     .{ .lo = 0x1AE, .hi = 0x1AF, .step = 1 },
    .{ .lo = 0x1B1, .hi = 0x1B3, .step = 1 },     .{ .lo = 0x1B5, .hi = 0x1B5, .step = 1 },     .{ .lo = 0x1B7, .hi = 0x1B8, .step = 1 },     .{ .lo = 0x1BC, .hi = 0x1BC, .step = 1 },
    .{ .lo = 0x1C4, .hi = 0x1C5, .step = 1 },     .{ .lo = 0x1C7, .hi = 0x1C8, .step = 1 },     .{ .lo = 0x1CA, .hi = 0x1CB, .step = 1 },     .{ .lo = 0x1CD, .hi = 0x1DB, .step = 2 },
    .{ .lo = 0x1DE, .hi = 0x1EE, .step = 2 },     .{ .lo = 0x1F1, .hi = 0x1F2, .step = 1 },     .{ .lo = 0x1F4, .hi = 0x1F4, .step = 1 },     .{ .lo = 0x1F6, .hi = 0x1F8, .step = 1 },
    .{ .lo = 0x1FA, .hi = 0x232, .step = 2 },     .{ .lo = 0x23A, .hi = 0x23B, .step = 1 },     .{ .lo = 0x23D, .hi = 0x23E, .step = 1 },     .{ .lo = 0x241, .hi = 0x241, .step = 1 },
    .{ .lo = 0x243, .hi = 0x246, .step = 1 },     .{ .lo = 0x248, .hi = 0x24E, .step = 2 },     .{ .lo = 0x370, .hi = 0x370, .step = 1 },     .{ .lo = 0x372, .hi = 0x372, .step = 1 },
    .{ .lo = 0x376, .hi = 0x376, .step = 1 },     .{ .lo = 0x37F, .hi = 0x37F, .step = 1 },     .{ .lo = 0x386, .hi = 0x386, .step = 1 },     .{ .lo = 0x388, .hi = 0x38A, .step = 1 },
    .{ .lo = 0x38C, .hi = 0x38C, .step = 1 },     .{ .lo = 0x38E, .hi = 0x38F, .step = 1 },     .{ .lo = 0x391, .hi = 0x3A1, .step = 1 },     .{ .lo = 0x3A3, .hi = 0x3AB, .step = 1 },
    .{ .lo = 0x3CF, .hi = 0x3CF, .step = 1 },     .{ .lo = 0x3D2, .hi = 0x3D4, .step = 1 },     .{ .lo = 0x3D8, .hi = 0x3EE, .step = 2 },     .{ .lo = 0x3F4, .hi = 0x3F4, .step = 1 },
    .{ .lo = 0x3F7, .hi = 0x3F7, .step = 1 },     .{ .lo = 0x3F9, .hi = 0x3FA, .step = 1 },     .{ .lo = 0x3FD, .hi = 0x42F, .step = 1 },     .{ .lo = 0x460, .hi = 0x480, .step = 2 },
    .{ .lo = 0x48A, .hi = 0x4C0, .step = 2 },     .{ .lo = 0x4C1, .hi = 0x4CD, .step = 2 },     .{ .lo = 0x4D0, .hi = 0x52E, .step = 2 },     .{ .lo = 0x531, .hi = 0x556, .step = 1 },
    .{ .lo = 0x10A0, .hi = 0x10C5, .step = 1 },   .{ .lo = 0x10C7, .hi = 0x10C7, .step = 1 },   .{ .lo = 0x10CD, .hi = 0x10CD, .step = 1 },   .{ .lo = 0x13A0, .hi = 0x13F5, .step = 1 },
    .{ .lo = 0x1C89, .hi = 0x1C89, .step = 1 },   .{ .lo = 0x1C90, .hi = 0x1CBA, .step = 1 },   .{ .lo = 0x1CBD, .hi = 0x1CBF, .step = 1 },   .{ .lo = 0x1E00, .hi = 0x1E94, .step = 2 },
    .{ .lo = 0x1E9E, .hi = 0x1EFE, .step = 2 },   .{ .lo = 0x1F08, .hi = 0x1F0F, .step = 1 },   .{ .lo = 0x1F18, .hi = 0x1F1D, .step = 1 },   .{ .lo = 0x1F28, .hi = 0x1F2F, .step = 1 },
    .{ .lo = 0x1F38, .hi = 0x1F3F, .step = 1 },   .{ .lo = 0x1F48, .hi = 0x1F4D, .step = 1 },   .{ .lo = 0x1F59, .hi = 0x1F5F, .step = 2 },   .{ .lo = 0x1F68, .hi = 0x1F6F, .step = 1 },
    .{ .lo = 0x1F88, .hi = 0x1F8F, .step = 1 },   .{ .lo = 0x1F98, .hi = 0x1F9F, .step = 1 },   .{ .lo = 0x1FA8, .hi = 0x1FAF, .step = 1 },   .{ .lo = 0x1FB8, .hi = 0x1FBC, .step = 1 },
    .{ .lo = 0x1FC8, .hi = 0x1FCC, .step = 1 },   .{ .lo = 0x1FD8, .hi = 0x1FDB, .step = 1 },   .{ .lo = 0x1FE8, .hi = 0x1FEC, .step = 1 },   .{ .lo = 0x1FF8, .hi = 0x1FFC, .step = 1 },
    .{ .lo = 0x2102, .hi = 0x2102, .step = 1 },   .{ .lo = 0x2107, .hi = 0x2107, .step = 1 },   .{ .lo = 0x210B, .hi = 0x210D, .step = 1 },   .{ .lo = 0x2110, .hi = 0x2112, .step = 1 },
    .{ .lo = 0x2115, .hi = 0x2115, .step = 1 },   .{ .lo = 0x2119, .hi = 0x211D, .step = 1 },   .{ .lo = 0x2124, .hi = 0x212A, .step = 2 },   .{ .lo = 0x212B, .hi = 0x212D, .step = 1 },
    .{ .lo = 0x2130, .hi = 0x2133, .step = 1 },   .{ .lo = 0x213E, .hi = 0x213F, .step = 1 },   .{ .lo = 0x2145, .hi = 0x2145, .step = 1 },   .{ .lo = 0x2183, .hi = 0x2183, .step = 1 },
    .{ .lo = 0x2C00, .hi = 0x2C2F, .step = 1 },   .{ .lo = 0x2C60, .hi = 0x2C60, .step = 1 },   .{ .lo = 0x2C62, .hi = 0x2C64, .step = 1 },   .{ .lo = 0x2C67, .hi = 0x2C6D, .step = 2 },
    .{ .lo = 0x2C6E, .hi = 0x2C70, .step = 1 },   .{ .lo = 0x2C72, .hi = 0x2C72, .step = 1 },   .{ .lo = 0x2C75, .hi = 0x2C75, .step = 1 },   .{ .lo = 0x2C7E, .hi = 0x2C80, .step = 1 },
    .{ .lo = 0x2C82, .hi = 0x2CE2, .step = 2 },   .{ .lo = 0x2CEB, .hi = 0x2CEB, .step = 1 },   .{ .lo = 0x2CED, .hi = 0x2CED, .step = 1 },   .{ .lo = 0x2CF2, .hi = 0x2CF2, .step = 1 },
    .{ .lo = 0xA640, .hi = 0xA66C, .step = 2 },   .{ .lo = 0xA680, .hi = 0xA69A, .step = 2 },   .{ .lo = 0xA722, .hi = 0xA72E, .step = 2 },   .{ .lo = 0xA732, .hi = 0xA76E, .step = 2 },
    .{ .lo = 0xA779, .hi = 0xA77D, .step = 2 },   .{ .lo = 0xA77E, .hi = 0xA786, .step = 2 },   .{ .lo = 0xA78B, .hi = 0xA78B, .step = 1 },   .{ .lo = 0xA78D, .hi = 0xA78D, .step = 1 },
    .{ .lo = 0xA790, .hi = 0xA790, .step = 1 },   .{ .lo = 0xA792, .hi = 0xA792, .step = 1 },   .{ .lo = 0xA796, .hi = 0xA7AA, .step = 2 },   .{ .lo = 0xA7AB, .hi = 0xA7AE, .step = 1 },
    .{ .lo = 0xA7B0, .hi = 0xA7B4, .step = 1 },   .{ .lo = 0xA7B6, .hi = 0xA7C4, .step = 2 },   .{ .lo = 0xA7C5, .hi = 0xA7C7, .step = 1 },   .{ .lo = 0xA7C9, .hi = 0xA7C9, .step = 1 },
    .{ .lo = 0xA7CB, .hi = 0xA7CC, .step = 1 },   .{ .lo = 0xA7D0, .hi = 0xA7D0, .step = 1 },   .{ .lo = 0xA7D6, .hi = 0xA7DC, .step = 2 },   .{ .lo = 0xA7F5, .hi = 0xA7F5, .step = 1 },
    .{ .lo = 0xFF21, .hi = 0xFF3A, .step = 1 },   .{ .lo = 0x10400, .hi = 0x10427, .step = 1 }, .{ .lo = 0x104B0, .hi = 0x104D3, .step = 1 }, .{ .lo = 0x10570, .hi = 0x1057A, .step = 1 },
    .{ .lo = 0x1057C, .hi = 0x1058A, .step = 1 }, .{ .lo = 0x1058C, .hi = 0x10592, .step = 1 }, .{ .lo = 0x10594, .hi = 0x10595, .step = 1 }, .{ .lo = 0x10C80, .hi = 0x10CB2, .step = 1 },
    .{ .lo = 0x10D50, .hi = 0x10D65, .step = 1 }, .{ .lo = 0x118A0, .hi = 0x118BF, .step = 1 }, .{ .lo = 0x16E40, .hi = 0x16E5F, .step = 1 }, .{ .lo = 0x1D400, .hi = 0x1D419, .step = 1 },
    .{ .lo = 0x1D434, .hi = 0x1D44D, .step = 1 }, .{ .lo = 0x1D468, .hi = 0x1D481, .step = 1 }, .{ .lo = 0x1D49C, .hi = 0x1D49C, .step = 1 }, .{ .lo = 0x1D49E, .hi = 0x1D49F, .step = 1 },
    .{ .lo = 0x1D4A2, .hi = 0x1D4A2, .step = 1 }, .{ .lo = 0x1D4A5, .hi = 0x1D4A6, .step = 1 }, .{ .lo = 0x1D4A9, .hi = 0x1D4AC, .step = 1 }, .{ .lo = 0x1D4AE, .hi = 0x1D4B5, .step = 1 },
    .{ .lo = 0x1D4D0, .hi = 0x1D4E9, .step = 1 }, .{ .lo = 0x1D504, .hi = 0x1D505, .step = 1 }, .{ .lo = 0x1D507, .hi = 0x1D50A, .step = 1 }, .{ .lo = 0x1D50D, .hi = 0x1D514, .step = 1 },
    .{ .lo = 0x1D516, .hi = 0x1D51C, .step = 1 }, .{ .lo = 0x1D538, .hi = 0x1D539, .step = 1 }, .{ .lo = 0x1D53B, .hi = 0x1D53E, .step = 1 }, .{ .lo = 0x1D540, .hi = 0x1D544, .step = 1 },
    .{ .lo = 0x1D546, .hi = 0x1D546, .step = 1 }, .{ .lo = 0x1D54A, .hi = 0x1D550, .step = 1 }, .{ .lo = 0x1D56C, .hi = 0x1D585, .step = 1 }, .{ .lo = 0x1D5A0, .hi = 0x1D5B9, .step = 1 },
    .{ .lo = 0x1D5D4, .hi = 0x1D5ED, .step = 1 }, .{ .lo = 0x1D608, .hi = 0x1D621, .step = 1 }, .{ .lo = 0x1D63C, .hi = 0x1D655, .step = 1 }, .{ .lo = 0x1D670, .hi = 0x1D689, .step = 1 },
    .{ .lo = 0x1D6A8, .hi = 0x1D6C0, .step = 1 }, .{ .lo = 0x1D6E2, .hi = 0x1D6FA, .step = 1 }, .{ .lo = 0x1D71C, .hi = 0x1D734, .step = 1 }, .{ .lo = 0x1D756, .hi = 0x1D76E, .step = 1 },
    .{ .lo = 0x1D790, .hi = 0x1D7A8, .step = 1 }, .{ .lo = 0x1D7CA, .hi = 0x1D7CA, .step = 1 }, .{ .lo = 0x1E900, .hi = 0x1E921, .step = 1 },
};

const unicode_lower_ranges = [_]UnicodeRange{
    .{ .lo = 0xB5, .hi = 0xB5, .step = 1 },       .{ .lo = 0xDF, .hi = 0xF6, .step = 1 },       .{ .lo = 0xF8, .hi = 0xFF, .step = 1 },       .{ .lo = 0x101, .hi = 0x137, .step = 2 },
    .{ .lo = 0x138, .hi = 0x148, .step = 2 },     .{ .lo = 0x149, .hi = 0x177, .step = 2 },     .{ .lo = 0x17A, .hi = 0x17E, .step = 2 },     .{ .lo = 0x17F, .hi = 0x180, .step = 1 },
    .{ .lo = 0x183, .hi = 0x183, .step = 1 },     .{ .lo = 0x185, .hi = 0x185, .step = 1 },     .{ .lo = 0x188, .hi = 0x188, .step = 1 },     .{ .lo = 0x18C, .hi = 0x18D, .step = 1 },
    .{ .lo = 0x192, .hi = 0x192, .step = 1 },     .{ .lo = 0x195, .hi = 0x195, .step = 1 },     .{ .lo = 0x199, .hi = 0x19B, .step = 1 },     .{ .lo = 0x19E, .hi = 0x19E, .step = 1 },
    .{ .lo = 0x1A1, .hi = 0x1A5, .step = 2 },     .{ .lo = 0x1A8, .hi = 0x1A8, .step = 1 },     .{ .lo = 0x1AA, .hi = 0x1AB, .step = 1 },     .{ .lo = 0x1AD, .hi = 0x1AD, .step = 1 },
    .{ .lo = 0x1B0, .hi = 0x1B0, .step = 1 },     .{ .lo = 0x1B4, .hi = 0x1B4, .step = 1 },     .{ .lo = 0x1B6, .hi = 0x1B6, .step = 1 },     .{ .lo = 0x1B9, .hi = 0x1BA, .step = 1 },
    .{ .lo = 0x1BD, .hi = 0x1BF, .step = 1 },     .{ .lo = 0x1C6, .hi = 0x1C6, .step = 1 },     .{ .lo = 0x1C9, .hi = 0x1C9, .step = 1 },     .{ .lo = 0x1CC, .hi = 0x1DC, .step = 2 },
    .{ .lo = 0x1DD, .hi = 0x1EF, .step = 2 },     .{ .lo = 0x1F0, .hi = 0x1F0, .step = 1 },     .{ .lo = 0x1F3, .hi = 0x1F3, .step = 1 },     .{ .lo = 0x1F5, .hi = 0x1F5, .step = 1 },
    .{ .lo = 0x1F9, .hi = 0x233, .step = 2 },     .{ .lo = 0x234, .hi = 0x239, .step = 1 },     .{ .lo = 0x23C, .hi = 0x23C, .step = 1 },     .{ .lo = 0x23F, .hi = 0x240, .step = 1 },
    .{ .lo = 0x242, .hi = 0x242, .step = 1 },     .{ .lo = 0x247, .hi = 0x24F, .step = 2 },     .{ .lo = 0x250, .hi = 0x293, .step = 1 },     .{ .lo = 0x295, .hi = 0x2AF, .step = 1 },
    .{ .lo = 0x371, .hi = 0x371, .step = 1 },     .{ .lo = 0x373, .hi = 0x373, .step = 1 },     .{ .lo = 0x377, .hi = 0x377, .step = 1 },     .{ .lo = 0x37B, .hi = 0x37D, .step = 1 },
    .{ .lo = 0x390, .hi = 0x390, .step = 1 },     .{ .lo = 0x3AC, .hi = 0x3CE, .step = 1 },     .{ .lo = 0x3D0, .hi = 0x3D1, .step = 1 },     .{ .lo = 0x3D5, .hi = 0x3D7, .step = 1 },
    .{ .lo = 0x3D9, .hi = 0x3EF, .step = 2 },     .{ .lo = 0x3F0, .hi = 0x3F3, .step = 1 },     .{ .lo = 0x3F5, .hi = 0x3F5, .step = 1 },     .{ .lo = 0x3F8, .hi = 0x3F8, .step = 1 },
    .{ .lo = 0x3FB, .hi = 0x3FC, .step = 1 },     .{ .lo = 0x430, .hi = 0x45F, .step = 1 },     .{ .lo = 0x461, .hi = 0x481, .step = 2 },     .{ .lo = 0x48B, .hi = 0x4BF, .step = 2 },
    .{ .lo = 0x4C2, .hi = 0x4CE, .step = 2 },     .{ .lo = 0x4CF, .hi = 0x52F, .step = 2 },     .{ .lo = 0x560, .hi = 0x588, .step = 1 },     .{ .lo = 0x10D0, .hi = 0x10FA, .step = 1 },
    .{ .lo = 0x10FD, .hi = 0x10FF, .step = 1 },   .{ .lo = 0x13F8, .hi = 0x13FD, .step = 1 },   .{ .lo = 0x1C80, .hi = 0x1C88, .step = 1 },   .{ .lo = 0x1C8A, .hi = 0x1C8A, .step = 1 },
    .{ .lo = 0x1D00, .hi = 0x1D2B, .step = 1 },   .{ .lo = 0x1D6B, .hi = 0x1D77, .step = 1 },   .{ .lo = 0x1D79, .hi = 0x1D9A, .step = 1 },   .{ .lo = 0x1E01, .hi = 0x1E95, .step = 2 },
    .{ .lo = 0x1E96, .hi = 0x1E9D, .step = 1 },   .{ .lo = 0x1E9F, .hi = 0x1EFF, .step = 2 },   .{ .lo = 0x1F00, .hi = 0x1F07, .step = 1 },   .{ .lo = 0x1F10, .hi = 0x1F15, .step = 1 },
    .{ .lo = 0x1F20, .hi = 0x1F27, .step = 1 },   .{ .lo = 0x1F30, .hi = 0x1F37, .step = 1 },   .{ .lo = 0x1F40, .hi = 0x1F45, .step = 1 },   .{ .lo = 0x1F50, .hi = 0x1F57, .step = 1 },
    .{ .lo = 0x1F60, .hi = 0x1F67, .step = 1 },   .{ .lo = 0x1F70, .hi = 0x1F7D, .step = 1 },   .{ .lo = 0x1F80, .hi = 0x1F87, .step = 1 },   .{ .lo = 0x1F90, .hi = 0x1F97, .step = 1 },
    .{ .lo = 0x1FA0, .hi = 0x1FA7, .step = 1 },   .{ .lo = 0x1FB0, .hi = 0x1FB4, .step = 1 },   .{ .lo = 0x1FB6, .hi = 0x1FB7, .step = 1 },   .{ .lo = 0x1FBE, .hi = 0x1FBE, .step = 1 },
    .{ .lo = 0x1FC2, .hi = 0x1FC4, .step = 1 },   .{ .lo = 0x1FC6, .hi = 0x1FC7, .step = 1 },   .{ .lo = 0x1FD0, .hi = 0x1FD3, .step = 1 },   .{ .lo = 0x1FD6, .hi = 0x1FD7, .step = 1 },
    .{ .lo = 0x1FE0, .hi = 0x1FE7, .step = 1 },   .{ .lo = 0x1FF2, .hi = 0x1FF4, .step = 1 },   .{ .lo = 0x1FF6, .hi = 0x1FF7, .step = 1 },   .{ .lo = 0x210A, .hi = 0x210A, .step = 1 },
    .{ .lo = 0x210E, .hi = 0x210F, .step = 1 },   .{ .lo = 0x2113, .hi = 0x2113, .step = 1 },   .{ .lo = 0x212F, .hi = 0x212F, .step = 1 },   .{ .lo = 0x2134, .hi = 0x2134, .step = 1 },
    .{ .lo = 0x2139, .hi = 0x2139, .step = 1 },   .{ .lo = 0x213C, .hi = 0x213D, .step = 1 },   .{ .lo = 0x2146, .hi = 0x2149, .step = 1 },   .{ .lo = 0x214E, .hi = 0x214E, .step = 1 },
    .{ .lo = 0x2184, .hi = 0x2184, .step = 1 },   .{ .lo = 0x2C30, .hi = 0x2C5F, .step = 1 },   .{ .lo = 0x2C61, .hi = 0x2C61, .step = 1 },   .{ .lo = 0x2C65, .hi = 0x2C66, .step = 1 },
    .{ .lo = 0x2C68, .hi = 0x2C6C, .step = 2 },   .{ .lo = 0x2C71, .hi = 0x2C71, .step = 1 },   .{ .lo = 0x2C73, .hi = 0x2C74, .step = 1 },   .{ .lo = 0x2C76, .hi = 0x2C7B, .step = 1 },
    .{ .lo = 0x2C81, .hi = 0x2CE3, .step = 2 },   .{ .lo = 0x2CE4, .hi = 0x2CE4, .step = 1 },   .{ .lo = 0x2CEC, .hi = 0x2CEC, .step = 1 },   .{ .lo = 0x2CEE, .hi = 0x2CEE, .step = 1 },
    .{ .lo = 0x2CF3, .hi = 0x2CF3, .step = 1 },   .{ .lo = 0x2D00, .hi = 0x2D25, .step = 1 },   .{ .lo = 0x2D27, .hi = 0x2D27, .step = 1 },   .{ .lo = 0x2D2D, .hi = 0x2D2D, .step = 1 },
    .{ .lo = 0xA641, .hi = 0xA66D, .step = 2 },   .{ .lo = 0xA681, .hi = 0xA69B, .step = 2 },   .{ .lo = 0xA723, .hi = 0xA72F, .step = 2 },   .{ .lo = 0xA730, .hi = 0xA731, .step = 1 },
    .{ .lo = 0xA733, .hi = 0xA771, .step = 2 },   .{ .lo = 0xA772, .hi = 0xA778, .step = 1 },   .{ .lo = 0xA77A, .hi = 0xA77A, .step = 1 },   .{ .lo = 0xA77C, .hi = 0xA77C, .step = 1 },
    .{ .lo = 0xA77F, .hi = 0xA787, .step = 2 },   .{ .lo = 0xA78C, .hi = 0xA78C, .step = 1 },   .{ .lo = 0xA78E, .hi = 0xA78E, .step = 1 },   .{ .lo = 0xA791, .hi = 0xA791, .step = 1 },
    .{ .lo = 0xA793, .hi = 0xA795, .step = 1 },   .{ .lo = 0xA797, .hi = 0xA7A9, .step = 2 },   .{ .lo = 0xA7AF, .hi = 0xA7AF, .step = 1 },   .{ .lo = 0xA7B5, .hi = 0xA7C3, .step = 2 },
    .{ .lo = 0xA7C8, .hi = 0xA7C8, .step = 1 },   .{ .lo = 0xA7CA, .hi = 0xA7CA, .step = 1 },   .{ .lo = 0xA7CD, .hi = 0xA7CD, .step = 1 },   .{ .lo = 0xA7D1, .hi = 0xA7DB, .step = 2 },
    .{ .lo = 0xA7F6, .hi = 0xA7F6, .step = 1 },   .{ .lo = 0xA7FA, .hi = 0xA7FA, .step = 1 },   .{ .lo = 0xAB30, .hi = 0xAB5A, .step = 1 },   .{ .lo = 0xAB60, .hi = 0xAB68, .step = 1 },
    .{ .lo = 0xAB70, .hi = 0xABBF, .step = 1 },   .{ .lo = 0xFB00, .hi = 0xFB06, .step = 1 },   .{ .lo = 0xFB13, .hi = 0xFB17, .step = 1 },   .{ .lo = 0xFF41, .hi = 0xFF5A, .step = 1 },
    .{ .lo = 0x10428, .hi = 0x1044F, .step = 1 }, .{ .lo = 0x104D8, .hi = 0x104FB, .step = 1 }, .{ .lo = 0x10597, .hi = 0x105A1, .step = 1 }, .{ .lo = 0x105A3, .hi = 0x105B1, .step = 1 },
    .{ .lo = 0x105B3, .hi = 0x105B9, .step = 1 }, .{ .lo = 0x105BB, .hi = 0x105BC, .step = 1 }, .{ .lo = 0x10CC0, .hi = 0x10CF2, .step = 1 }, .{ .lo = 0x10D70, .hi = 0x10D85, .step = 1 },
    .{ .lo = 0x118C0, .hi = 0x118DF, .step = 1 }, .{ .lo = 0x16E60, .hi = 0x16E7F, .step = 1 }, .{ .lo = 0x1D41A, .hi = 0x1D433, .step = 1 }, .{ .lo = 0x1D44E, .hi = 0x1D454, .step = 1 },
    .{ .lo = 0x1D456, .hi = 0x1D467, .step = 1 }, .{ .lo = 0x1D482, .hi = 0x1D49B, .step = 1 }, .{ .lo = 0x1D4B6, .hi = 0x1D4B9, .step = 1 }, .{ .lo = 0x1D4BB, .hi = 0x1D4BB, .step = 1 },
    .{ .lo = 0x1D4BD, .hi = 0x1D4C3, .step = 1 }, .{ .lo = 0x1D4C5, .hi = 0x1D4CF, .step = 1 }, .{ .lo = 0x1D4EA, .hi = 0x1D503, .step = 1 }, .{ .lo = 0x1D51E, .hi = 0x1D537, .step = 1 },
    .{ .lo = 0x1D552, .hi = 0x1D56B, .step = 1 }, .{ .lo = 0x1D586, .hi = 0x1D59F, .step = 1 }, .{ .lo = 0x1D5BA, .hi = 0x1D5D3, .step = 1 }, .{ .lo = 0x1D5EE, .hi = 0x1D607, .step = 1 },
    .{ .lo = 0x1D622, .hi = 0x1D63B, .step = 1 }, .{ .lo = 0x1D656, .hi = 0x1D66F, .step = 1 }, .{ .lo = 0x1D68A, .hi = 0x1D6A5, .step = 1 }, .{ .lo = 0x1D6C2, .hi = 0x1D6DA, .step = 1 },
    .{ .lo = 0x1D6DC, .hi = 0x1D6E1, .step = 1 }, .{ .lo = 0x1D6FC, .hi = 0x1D714, .step = 1 }, .{ .lo = 0x1D716, .hi = 0x1D71B, .step = 1 }, .{ .lo = 0x1D736, .hi = 0x1D74E, .step = 1 },
    .{ .lo = 0x1D750, .hi = 0x1D755, .step = 1 }, .{ .lo = 0x1D770, .hi = 0x1D788, .step = 1 }, .{ .lo = 0x1D78A, .hi = 0x1D78F, .step = 1 }, .{ .lo = 0x1D7AA, .hi = 0x1D7C2, .step = 1 },
    .{ .lo = 0x1D7C4, .hi = 0x1D7C9, .step = 1 }, .{ .lo = 0x1D7CB, .hi = 0x1D7CB, .step = 1 }, .{ .lo = 0x1DF00, .hi = 0x1DF09, .step = 1 }, .{ .lo = 0x1DF0B, .hi = 0x1DF1E, .step = 1 },
    .{ .lo = 0x1DF25, .hi = 0x1DF2A, .step = 1 }, .{ .lo = 0x1E922, .hi = 0x1E943, .step = 1 },
};

const unicode_lm_lo_ranges = [_]UnicodeRange{
    .{ .lo = 0xAA, .hi = 0xAA, .step = 1 },       .{ .lo = 0xBA, .hi = 0xBA, .step = 1 },       .{ .lo = 0x1BB, .hi = 0x1BB, .step = 1 },     .{ .lo = 0x1C0, .hi = 0x1C3, .step = 1 },
    .{ .lo = 0x294, .hi = 0x294, .step = 1 },     .{ .lo = 0x2B0, .hi = 0x2C1, .step = 1 },     .{ .lo = 0x2C6, .hi = 0x2D1, .step = 1 },     .{ .lo = 0x2E0, .hi = 0x2E4, .step = 1 },
    .{ .lo = 0x2EC, .hi = 0x2EC, .step = 1 },     .{ .lo = 0x2EE, .hi = 0x2EE, .step = 1 },     .{ .lo = 0x374, .hi = 0x374, .step = 1 },     .{ .lo = 0x37A, .hi = 0x37A, .step = 1 },
    .{ .lo = 0x559, .hi = 0x559, .step = 1 },     .{ .lo = 0x5D0, .hi = 0x5EA, .step = 1 },     .{ .lo = 0x5EF, .hi = 0x5F2, .step = 1 },     .{ .lo = 0x620, .hi = 0x64A, .step = 1 },
    .{ .lo = 0x66E, .hi = 0x66F, .step = 1 },     .{ .lo = 0x671, .hi = 0x6D3, .step = 1 },     .{ .lo = 0x6D5, .hi = 0x6D5, .step = 1 },     .{ .lo = 0x6E5, .hi = 0x6E6, .step = 1 },
    .{ .lo = 0x6EE, .hi = 0x6EF, .step = 1 },     .{ .lo = 0x6FA, .hi = 0x6FC, .step = 1 },     .{ .lo = 0x6FF, .hi = 0x6FF, .step = 1 },     .{ .lo = 0x710, .hi = 0x710, .step = 1 },
    .{ .lo = 0x712, .hi = 0x72F, .step = 1 },     .{ .lo = 0x74D, .hi = 0x7A5, .step = 1 },     .{ .lo = 0x7B1, .hi = 0x7B1, .step = 1 },     .{ .lo = 0x7CA, .hi = 0x7EA, .step = 1 },
    .{ .lo = 0x7F4, .hi = 0x7F5, .step = 1 },     .{ .lo = 0x7FA, .hi = 0x7FA, .step = 1 },     .{ .lo = 0x800, .hi = 0x815, .step = 1 },     .{ .lo = 0x81A, .hi = 0x81A, .step = 1 },
    .{ .lo = 0x824, .hi = 0x824, .step = 1 },     .{ .lo = 0x828, .hi = 0x828, .step = 1 },     .{ .lo = 0x840, .hi = 0x858, .step = 1 },     .{ .lo = 0x860, .hi = 0x86A, .step = 1 },
    .{ .lo = 0x870, .hi = 0x887, .step = 1 },     .{ .lo = 0x889, .hi = 0x88E, .step = 1 },     .{ .lo = 0x8A0, .hi = 0x8C9, .step = 1 },     .{ .lo = 0x904, .hi = 0x939, .step = 1 },
    .{ .lo = 0x93D, .hi = 0x93D, .step = 1 },     .{ .lo = 0x950, .hi = 0x950, .step = 1 },     .{ .lo = 0x958, .hi = 0x961, .step = 1 },     .{ .lo = 0x971, .hi = 0x980, .step = 1 },
    .{ .lo = 0x985, .hi = 0x98C, .step = 1 },     .{ .lo = 0x98F, .hi = 0x990, .step = 1 },     .{ .lo = 0x993, .hi = 0x9A8, .step = 1 },     .{ .lo = 0x9AA, .hi = 0x9B0, .step = 1 },
    .{ .lo = 0x9B2, .hi = 0x9B2, .step = 1 },     .{ .lo = 0x9B6, .hi = 0x9B9, .step = 1 },     .{ .lo = 0x9BD, .hi = 0x9BD, .step = 1 },     .{ .lo = 0x9CE, .hi = 0x9CE, .step = 1 },
    .{ .lo = 0x9DC, .hi = 0x9DD, .step = 1 },     .{ .lo = 0x9DF, .hi = 0x9E1, .step = 1 },     .{ .lo = 0x9F0, .hi = 0x9F1, .step = 1 },     .{ .lo = 0x9FC, .hi = 0x9FC, .step = 1 },
    .{ .lo = 0xA05, .hi = 0xA0A, .step = 1 },     .{ .lo = 0xA0F, .hi = 0xA10, .step = 1 },     .{ .lo = 0xA13, .hi = 0xA28, .step = 1 },     .{ .lo = 0xA2A, .hi = 0xA30, .step = 1 },
    .{ .lo = 0xA32, .hi = 0xA33, .step = 1 },     .{ .lo = 0xA35, .hi = 0xA36, .step = 1 },     .{ .lo = 0xA38, .hi = 0xA39, .step = 1 },     .{ .lo = 0xA59, .hi = 0xA5C, .step = 1 },
    .{ .lo = 0xA5E, .hi = 0xA5E, .step = 1 },     .{ .lo = 0xA72, .hi = 0xA74, .step = 1 },     .{ .lo = 0xA85, .hi = 0xA8D, .step = 1 },     .{ .lo = 0xA8F, .hi = 0xA91, .step = 1 },
    .{ .lo = 0xA93, .hi = 0xAA8, .step = 1 },     .{ .lo = 0xAAA, .hi = 0xAB0, .step = 1 },     .{ .lo = 0xAB2, .hi = 0xAB3, .step = 1 },     .{ .lo = 0xAB5, .hi = 0xAB9, .step = 1 },
    .{ .lo = 0xABD, .hi = 0xABD, .step = 1 },     .{ .lo = 0xAD0, .hi = 0xAD0, .step = 1 },     .{ .lo = 0xAE0, .hi = 0xAE1, .step = 1 },     .{ .lo = 0xAF9, .hi = 0xAF9, .step = 1 },
    .{ .lo = 0xB05, .hi = 0xB0C, .step = 1 },     .{ .lo = 0xB0F, .hi = 0xB10, .step = 1 },     .{ .lo = 0xB13, .hi = 0xB28, .step = 1 },     .{ .lo = 0xB2A, .hi = 0xB30, .step = 1 },
    .{ .lo = 0xB32, .hi = 0xB33, .step = 1 },     .{ .lo = 0xB35, .hi = 0xB39, .step = 1 },     .{ .lo = 0xB3D, .hi = 0xB3D, .step = 1 },     .{ .lo = 0xB5C, .hi = 0xB5D, .step = 1 },
    .{ .lo = 0xB5F, .hi = 0xB61, .step = 1 },     .{ .lo = 0xB71, .hi = 0xB71, .step = 1 },     .{ .lo = 0xB83, .hi = 0xB83, .step = 1 },     .{ .lo = 0xB85, .hi = 0xB8A, .step = 1 },
    .{ .lo = 0xB8E, .hi = 0xB90, .step = 1 },     .{ .lo = 0xB92, .hi = 0xB95, .step = 1 },     .{ .lo = 0xB99, .hi = 0xB9A, .step = 1 },     .{ .lo = 0xB9C, .hi = 0xB9C, .step = 1 },
    .{ .lo = 0xB9E, .hi = 0xB9F, .step = 1 },     .{ .lo = 0xBA3, .hi = 0xBA4, .step = 1 },     .{ .lo = 0xBA8, .hi = 0xBAA, .step = 1 },     .{ .lo = 0xBAE, .hi = 0xBB9, .step = 1 },
    .{ .lo = 0xBD0, .hi = 0xBD0, .step = 1 },     .{ .lo = 0xC05, .hi = 0xC0C, .step = 1 },     .{ .lo = 0xC0E, .hi = 0xC10, .step = 1 },     .{ .lo = 0xC12, .hi = 0xC28, .step = 1 },
    .{ .lo = 0xC2A, .hi = 0xC39, .step = 1 },     .{ .lo = 0xC3D, .hi = 0xC3D, .step = 1 },     .{ .lo = 0xC58, .hi = 0xC5A, .step = 1 },     .{ .lo = 0xC5D, .hi = 0xC5D, .step = 1 },
    .{ .lo = 0xC60, .hi = 0xC61, .step = 1 },     .{ .lo = 0xC80, .hi = 0xC80, .step = 1 },     .{ .lo = 0xC85, .hi = 0xC8C, .step = 1 },     .{ .lo = 0xC8E, .hi = 0xC90, .step = 1 },
    .{ .lo = 0xC92, .hi = 0xCA8, .step = 1 },     .{ .lo = 0xCAA, .hi = 0xCB3, .step = 1 },     .{ .lo = 0xCB5, .hi = 0xCB9, .step = 1 },     .{ .lo = 0xCBD, .hi = 0xCBD, .step = 1 },
    .{ .lo = 0xCDD, .hi = 0xCDE, .step = 1 },     .{ .lo = 0xCE0, .hi = 0xCE1, .step = 1 },     .{ .lo = 0xCF1, .hi = 0xCF2, .step = 1 },     .{ .lo = 0xD04, .hi = 0xD0C, .step = 1 },
    .{ .lo = 0xD0E, .hi = 0xD10, .step = 1 },     .{ .lo = 0xD12, .hi = 0xD3A, .step = 1 },     .{ .lo = 0xD3D, .hi = 0xD3D, .step = 1 },     .{ .lo = 0xD4E, .hi = 0xD4E, .step = 1 },
    .{ .lo = 0xD54, .hi = 0xD56, .step = 1 },     .{ .lo = 0xD5F, .hi = 0xD61, .step = 1 },     .{ .lo = 0xD7A, .hi = 0xD7F, .step = 1 },     .{ .lo = 0xD85, .hi = 0xD96, .step = 1 },
    .{ .lo = 0xD9A, .hi = 0xDB1, .step = 1 },     .{ .lo = 0xDB3, .hi = 0xDBB, .step = 1 },     .{ .lo = 0xDBD, .hi = 0xDBD, .step = 1 },     .{ .lo = 0xDC0, .hi = 0xDC6, .step = 1 },
    .{ .lo = 0xE01, .hi = 0xE30, .step = 1 },     .{ .lo = 0xE32, .hi = 0xE33, .step = 1 },     .{ .lo = 0xE40, .hi = 0xE46, .step = 1 },     .{ .lo = 0xE81, .hi = 0xE82, .step = 1 },
    .{ .lo = 0xE84, .hi = 0xE84, .step = 1 },     .{ .lo = 0xE86, .hi = 0xE8A, .step = 1 },     .{ .lo = 0xE8C, .hi = 0xEA3, .step = 1 },     .{ .lo = 0xEA5, .hi = 0xEA5, .step = 1 },
    .{ .lo = 0xEA7, .hi = 0xEB0, .step = 1 },     .{ .lo = 0xEB2, .hi = 0xEB3, .step = 1 },     .{ .lo = 0xEBD, .hi = 0xEBD, .step = 1 },     .{ .lo = 0xEC0, .hi = 0xEC4, .step = 1 },
    .{ .lo = 0xEC6, .hi = 0xEC6, .step = 1 },     .{ .lo = 0xEDC, .hi = 0xEDF, .step = 1 },     .{ .lo = 0xF00, .hi = 0xF00, .step = 1 },     .{ .lo = 0xF40, .hi = 0xF47, .step = 1 },
    .{ .lo = 0xF49, .hi = 0xF6C, .step = 1 },     .{ .lo = 0xF88, .hi = 0xF8C, .step = 1 },     .{ .lo = 0x1000, .hi = 0x102A, .step = 1 },   .{ .lo = 0x103F, .hi = 0x103F, .step = 1 },
    .{ .lo = 0x1050, .hi = 0x1055, .step = 1 },   .{ .lo = 0x105A, .hi = 0x105D, .step = 1 },   .{ .lo = 0x1061, .hi = 0x1061, .step = 1 },   .{ .lo = 0x1065, .hi = 0x1066, .step = 1 },
    .{ .lo = 0x106E, .hi = 0x1070, .step = 1 },   .{ .lo = 0x1075, .hi = 0x1081, .step = 1 },   .{ .lo = 0x108E, .hi = 0x108E, .step = 1 },   .{ .lo = 0x10FC, .hi = 0x10FC, .step = 1 },
    .{ .lo = 0x1100, .hi = 0x1248, .step = 1 },   .{ .lo = 0x124A, .hi = 0x124D, .step = 1 },   .{ .lo = 0x1250, .hi = 0x1256, .step = 1 },   .{ .lo = 0x1258, .hi = 0x1258, .step = 1 },
    .{ .lo = 0x125A, .hi = 0x125D, .step = 1 },   .{ .lo = 0x1260, .hi = 0x1288, .step = 1 },   .{ .lo = 0x128A, .hi = 0x128D, .step = 1 },   .{ .lo = 0x1290, .hi = 0x12B0, .step = 1 },
    .{ .lo = 0x12B2, .hi = 0x12B5, .step = 1 },   .{ .lo = 0x12B8, .hi = 0x12BE, .step = 1 },   .{ .lo = 0x12C0, .hi = 0x12C0, .step = 1 },   .{ .lo = 0x12C2, .hi = 0x12C5, .step = 1 },
    .{ .lo = 0x12C8, .hi = 0x12D6, .step = 1 },   .{ .lo = 0x12D8, .hi = 0x1310, .step = 1 },   .{ .lo = 0x1312, .hi = 0x1315, .step = 1 },   .{ .lo = 0x1318, .hi = 0x135A, .step = 1 },
    .{ .lo = 0x1380, .hi = 0x138F, .step = 1 },   .{ .lo = 0x1401, .hi = 0x166C, .step = 1 },   .{ .lo = 0x166F, .hi = 0x167F, .step = 1 },   .{ .lo = 0x1681, .hi = 0x169A, .step = 1 },
    .{ .lo = 0x16A0, .hi = 0x16EA, .step = 1 },   .{ .lo = 0x16F1, .hi = 0x16F8, .step = 1 },   .{ .lo = 0x1700, .hi = 0x1711, .step = 1 },   .{ .lo = 0x171F, .hi = 0x1731, .step = 1 },
    .{ .lo = 0x1740, .hi = 0x1751, .step = 1 },   .{ .lo = 0x1760, .hi = 0x176C, .step = 1 },   .{ .lo = 0x176E, .hi = 0x1770, .step = 1 },   .{ .lo = 0x1780, .hi = 0x17B3, .step = 1 },
    .{ .lo = 0x17D7, .hi = 0x17D7, .step = 1 },   .{ .lo = 0x17DC, .hi = 0x17DC, .step = 1 },   .{ .lo = 0x1820, .hi = 0x1878, .step = 1 },   .{ .lo = 0x1880, .hi = 0x1884, .step = 1 },
    .{ .lo = 0x1887, .hi = 0x18A8, .step = 1 },   .{ .lo = 0x18AA, .hi = 0x18AA, .step = 1 },   .{ .lo = 0x18B0, .hi = 0x18F5, .step = 1 },   .{ .lo = 0x1900, .hi = 0x191E, .step = 1 },
    .{ .lo = 0x1950, .hi = 0x196D, .step = 1 },   .{ .lo = 0x1970, .hi = 0x1974, .step = 1 },   .{ .lo = 0x1980, .hi = 0x19AB, .step = 1 },   .{ .lo = 0x19B0, .hi = 0x19C9, .step = 1 },
    .{ .lo = 0x1A00, .hi = 0x1A16, .step = 1 },   .{ .lo = 0x1A20, .hi = 0x1A54, .step = 1 },   .{ .lo = 0x1AA7, .hi = 0x1AA7, .step = 1 },   .{ .lo = 0x1B05, .hi = 0x1B33, .step = 1 },
    .{ .lo = 0x1B45, .hi = 0x1B4C, .step = 1 },   .{ .lo = 0x1B83, .hi = 0x1BA0, .step = 1 },   .{ .lo = 0x1BAE, .hi = 0x1BAF, .step = 1 },   .{ .lo = 0x1BBA, .hi = 0x1BE5, .step = 1 },
    .{ .lo = 0x1C00, .hi = 0x1C23, .step = 1 },   .{ .lo = 0x1C4D, .hi = 0x1C4F, .step = 1 },   .{ .lo = 0x1C5A, .hi = 0x1C7D, .step = 1 },   .{ .lo = 0x1CE9, .hi = 0x1CEC, .step = 1 },
    .{ .lo = 0x1CEE, .hi = 0x1CF3, .step = 1 },   .{ .lo = 0x1CF5, .hi = 0x1CF6, .step = 1 },   .{ .lo = 0x1CFA, .hi = 0x1CFA, .step = 1 },   .{ .lo = 0x1D2C, .hi = 0x1D6A, .step = 1 },
    .{ .lo = 0x1D78, .hi = 0x1D78, .step = 1 },   .{ .lo = 0x1D9B, .hi = 0x1DBF, .step = 1 },   .{ .lo = 0x2071, .hi = 0x2071, .step = 1 },   .{ .lo = 0x207F, .hi = 0x207F, .step = 1 },
    .{ .lo = 0x2090, .hi = 0x209C, .step = 1 },   .{ .lo = 0x2135, .hi = 0x2138, .step = 1 },   .{ .lo = 0x2C7C, .hi = 0x2C7D, .step = 1 },   .{ .lo = 0x2D30, .hi = 0x2D67, .step = 1 },
    .{ .lo = 0x2D6F, .hi = 0x2D6F, .step = 1 },   .{ .lo = 0x2D80, .hi = 0x2D96, .step = 1 },   .{ .lo = 0x2DA0, .hi = 0x2DA6, .step = 1 },   .{ .lo = 0x2DA8, .hi = 0x2DAE, .step = 1 },
    .{ .lo = 0x2DB0, .hi = 0x2DB6, .step = 1 },   .{ .lo = 0x2DB8, .hi = 0x2DBE, .step = 1 },   .{ .lo = 0x2DC0, .hi = 0x2DC6, .step = 1 },   .{ .lo = 0x2DC8, .hi = 0x2DCE, .step = 1 },
    .{ .lo = 0x2DD0, .hi = 0x2DD6, .step = 1 },   .{ .lo = 0x2DD8, .hi = 0x2DDE, .step = 1 },   .{ .lo = 0x2E2F, .hi = 0x2E2F, .step = 1 },   .{ .lo = 0x3005, .hi = 0x3006, .step = 1 },
    .{ .lo = 0x3031, .hi = 0x3035, .step = 1 },   .{ .lo = 0x303B, .hi = 0x303C, .step = 1 },   .{ .lo = 0x3041, .hi = 0x3096, .step = 1 },   .{ .lo = 0x309D, .hi = 0x309F, .step = 1 },
    .{ .lo = 0x30A1, .hi = 0x30FA, .step = 1 },   .{ .lo = 0x30FC, .hi = 0x30FF, .step = 1 },   .{ .lo = 0x3105, .hi = 0x312F, .step = 1 },   .{ .lo = 0x3131, .hi = 0x318E, .step = 1 },
    .{ .lo = 0x31A0, .hi = 0x31BF, .step = 1 },   .{ .lo = 0x31F0, .hi = 0x31FF, .step = 1 },   .{ .lo = 0x3400, .hi = 0x4DBF, .step = 1 },   .{ .lo = 0x4E00, .hi = 0xA48C, .step = 1 },
    .{ .lo = 0xA4D0, .hi = 0xA4FD, .step = 1 },   .{ .lo = 0xA500, .hi = 0xA60C, .step = 1 },   .{ .lo = 0xA610, .hi = 0xA61F, .step = 1 },   .{ .lo = 0xA62A, .hi = 0xA62B, .step = 1 },
    .{ .lo = 0xA66E, .hi = 0xA66E, .step = 1 },   .{ .lo = 0xA67F, .hi = 0xA67F, .step = 1 },   .{ .lo = 0xA69C, .hi = 0xA69D, .step = 1 },   .{ .lo = 0xA6A0, .hi = 0xA6E5, .step = 1 },
    .{ .lo = 0xA717, .hi = 0xA71F, .step = 1 },   .{ .lo = 0xA770, .hi = 0xA770, .step = 1 },   .{ .lo = 0xA788, .hi = 0xA788, .step = 1 },   .{ .lo = 0xA78F, .hi = 0xA78F, .step = 1 },
    .{ .lo = 0xA7F2, .hi = 0xA7F4, .step = 1 },   .{ .lo = 0xA7F7, .hi = 0xA7F9, .step = 1 },   .{ .lo = 0xA7FB, .hi = 0xA801, .step = 1 },   .{ .lo = 0xA803, .hi = 0xA805, .step = 1 },
    .{ .lo = 0xA807, .hi = 0xA80A, .step = 1 },   .{ .lo = 0xA80C, .hi = 0xA822, .step = 1 },   .{ .lo = 0xA840, .hi = 0xA873, .step = 1 },   .{ .lo = 0xA882, .hi = 0xA8B3, .step = 1 },
    .{ .lo = 0xA8F2, .hi = 0xA8F7, .step = 1 },   .{ .lo = 0xA8FB, .hi = 0xA8FB, .step = 1 },   .{ .lo = 0xA8FD, .hi = 0xA8FE, .step = 1 },   .{ .lo = 0xA90A, .hi = 0xA925, .step = 1 },
    .{ .lo = 0xA930, .hi = 0xA946, .step = 1 },   .{ .lo = 0xA960, .hi = 0xA97C, .step = 1 },   .{ .lo = 0xA984, .hi = 0xA9B2, .step = 1 },   .{ .lo = 0xA9CF, .hi = 0xA9CF, .step = 1 },
    .{ .lo = 0xA9E0, .hi = 0xA9E4, .step = 1 },   .{ .lo = 0xA9E6, .hi = 0xA9EF, .step = 1 },   .{ .lo = 0xA9FA, .hi = 0xA9FE, .step = 1 },   .{ .lo = 0xAA00, .hi = 0xAA28, .step = 1 },
    .{ .lo = 0xAA40, .hi = 0xAA42, .step = 1 },   .{ .lo = 0xAA44, .hi = 0xAA4B, .step = 1 },   .{ .lo = 0xAA60, .hi = 0xAA76, .step = 1 },   .{ .lo = 0xAA7A, .hi = 0xAA7A, .step = 1 },
    .{ .lo = 0xAA7E, .hi = 0xAAAF, .step = 1 },   .{ .lo = 0xAAB1, .hi = 0xAAB1, .step = 1 },   .{ .lo = 0xAAB5, .hi = 0xAAB6, .step = 1 },   .{ .lo = 0xAAB9, .hi = 0xAABD, .step = 1 },
    .{ .lo = 0xAAC0, .hi = 0xAAC0, .step = 1 },   .{ .lo = 0xAAC2, .hi = 0xAAC2, .step = 1 },   .{ .lo = 0xAADB, .hi = 0xAADD, .step = 1 },   .{ .lo = 0xAAE0, .hi = 0xAAEA, .step = 1 },
    .{ .lo = 0xAAF2, .hi = 0xAAF4, .step = 1 },   .{ .lo = 0xAB01, .hi = 0xAB06, .step = 1 },   .{ .lo = 0xAB09, .hi = 0xAB0E, .step = 1 },   .{ .lo = 0xAB11, .hi = 0xAB16, .step = 1 },
    .{ .lo = 0xAB20, .hi = 0xAB26, .step = 1 },   .{ .lo = 0xAB28, .hi = 0xAB2E, .step = 1 },   .{ .lo = 0xAB5C, .hi = 0xAB5F, .step = 1 },   .{ .lo = 0xAB69, .hi = 0xAB69, .step = 1 },
    .{ .lo = 0xABC0, .hi = 0xABE2, .step = 1 },   .{ .lo = 0xAC00, .hi = 0xD7A3, .step = 1 },   .{ .lo = 0xD7B0, .hi = 0xD7C6, .step = 1 },   .{ .lo = 0xD7CB, .hi = 0xD7FB, .step = 1 },
    .{ .lo = 0xF900, .hi = 0xFA6D, .step = 1 },   .{ .lo = 0xFA70, .hi = 0xFAD9, .step = 1 },   .{ .lo = 0xFB1D, .hi = 0xFB1D, .step = 1 },   .{ .lo = 0xFB1F, .hi = 0xFB28, .step = 1 },
    .{ .lo = 0xFB2A, .hi = 0xFB36, .step = 1 },   .{ .lo = 0xFB38, .hi = 0xFB3C, .step = 1 },   .{ .lo = 0xFB3E, .hi = 0xFB3E, .step = 1 },   .{ .lo = 0xFB40, .hi = 0xFB41, .step = 1 },
    .{ .lo = 0xFB43, .hi = 0xFB44, .step = 1 },   .{ .lo = 0xFB46, .hi = 0xFBB1, .step = 1 },   .{ .lo = 0xFBD3, .hi = 0xFD3D, .step = 1 },   .{ .lo = 0xFD50, .hi = 0xFD8F, .step = 1 },
    .{ .lo = 0xFD92, .hi = 0xFDC7, .step = 1 },   .{ .lo = 0xFDF0, .hi = 0xFDFB, .step = 1 },   .{ .lo = 0xFE70, .hi = 0xFE74, .step = 1 },   .{ .lo = 0xFE76, .hi = 0xFEFC, .step = 1 },
    .{ .lo = 0xFF66, .hi = 0xFFBE, .step = 1 },   .{ .lo = 0xFFC2, .hi = 0xFFC7, .step = 1 },   .{ .lo = 0xFFCA, .hi = 0xFFCF, .step = 1 },   .{ .lo = 0xFFD2, .hi = 0xFFD7, .step = 1 },
    .{ .lo = 0xFFDA, .hi = 0xFFDC, .step = 1 },   .{ .lo = 0x10000, .hi = 0x1000B, .step = 1 }, .{ .lo = 0x1000D, .hi = 0x10026, .step = 1 }, .{ .lo = 0x10028, .hi = 0x1003A, .step = 1 },
    .{ .lo = 0x1003C, .hi = 0x1003D, .step = 1 }, .{ .lo = 0x1003F, .hi = 0x1004D, .step = 1 }, .{ .lo = 0x10050, .hi = 0x1005D, .step = 1 }, .{ .lo = 0x10080, .hi = 0x100FA, .step = 1 },
    .{ .lo = 0x10280, .hi = 0x1029C, .step = 1 }, .{ .lo = 0x102A0, .hi = 0x102D0, .step = 1 }, .{ .lo = 0x10300, .hi = 0x1031F, .step = 1 }, .{ .lo = 0x1032D, .hi = 0x10340, .step = 1 },
    .{ .lo = 0x10342, .hi = 0x10349, .step = 1 }, .{ .lo = 0x10350, .hi = 0x10375, .step = 1 }, .{ .lo = 0x10380, .hi = 0x1039D, .step = 1 }, .{ .lo = 0x103A0, .hi = 0x103C3, .step = 1 },
    .{ .lo = 0x103C8, .hi = 0x103CF, .step = 1 }, .{ .lo = 0x10450, .hi = 0x1049D, .step = 1 }, .{ .lo = 0x10500, .hi = 0x10527, .step = 1 }, .{ .lo = 0x10530, .hi = 0x10563, .step = 1 },
    .{ .lo = 0x105C0, .hi = 0x105F3, .step = 1 }, .{ .lo = 0x10600, .hi = 0x10736, .step = 1 }, .{ .lo = 0x10740, .hi = 0x10755, .step = 1 }, .{ .lo = 0x10760, .hi = 0x10767, .step = 1 },
    .{ .lo = 0x10780, .hi = 0x10785, .step = 1 }, .{ .lo = 0x10787, .hi = 0x107B0, .step = 1 }, .{ .lo = 0x107B2, .hi = 0x107BA, .step = 1 }, .{ .lo = 0x10800, .hi = 0x10805, .step = 1 },
    .{ .lo = 0x10808, .hi = 0x10808, .step = 1 }, .{ .lo = 0x1080A, .hi = 0x10835, .step = 1 }, .{ .lo = 0x10837, .hi = 0x10838, .step = 1 }, .{ .lo = 0x1083C, .hi = 0x1083C, .step = 1 },
    .{ .lo = 0x1083F, .hi = 0x10855, .step = 1 }, .{ .lo = 0x10860, .hi = 0x10876, .step = 1 }, .{ .lo = 0x10880, .hi = 0x1089E, .step = 1 }, .{ .lo = 0x108E0, .hi = 0x108F2, .step = 1 },
    .{ .lo = 0x108F4, .hi = 0x108F5, .step = 1 }, .{ .lo = 0x10900, .hi = 0x10915, .step = 1 }, .{ .lo = 0x10920, .hi = 0x10939, .step = 1 }, .{ .lo = 0x10980, .hi = 0x109B7, .step = 1 },
    .{ .lo = 0x109BE, .hi = 0x109BF, .step = 1 }, .{ .lo = 0x10A00, .hi = 0x10A00, .step = 1 }, .{ .lo = 0x10A10, .hi = 0x10A13, .step = 1 }, .{ .lo = 0x10A15, .hi = 0x10A17, .step = 1 },
    .{ .lo = 0x10A19, .hi = 0x10A35, .step = 1 }, .{ .lo = 0x10A60, .hi = 0x10A7C, .step = 1 }, .{ .lo = 0x10A80, .hi = 0x10A9C, .step = 1 }, .{ .lo = 0x10AC0, .hi = 0x10AC7, .step = 1 },
    .{ .lo = 0x10AC9, .hi = 0x10AE4, .step = 1 }, .{ .lo = 0x10B00, .hi = 0x10B35, .step = 1 }, .{ .lo = 0x10B40, .hi = 0x10B55, .step = 1 }, .{ .lo = 0x10B60, .hi = 0x10B72, .step = 1 },
    .{ .lo = 0x10B80, .hi = 0x10B91, .step = 1 }, .{ .lo = 0x10C00, .hi = 0x10C48, .step = 1 }, .{ .lo = 0x10D00, .hi = 0x10D23, .step = 1 }, .{ .lo = 0x10D4A, .hi = 0x10D4F, .step = 1 },
    .{ .lo = 0x10D6F, .hi = 0x10D6F, .step = 1 }, .{ .lo = 0x10E80, .hi = 0x10EA9, .step = 1 }, .{ .lo = 0x10EB0, .hi = 0x10EB1, .step = 1 }, .{ .lo = 0x10EC2, .hi = 0x10EC4, .step = 1 },
    .{ .lo = 0x10F00, .hi = 0x10F1C, .step = 1 }, .{ .lo = 0x10F27, .hi = 0x10F27, .step = 1 }, .{ .lo = 0x10F30, .hi = 0x10F45, .step = 1 }, .{ .lo = 0x10F70, .hi = 0x10F81, .step = 1 },
    .{ .lo = 0x10FB0, .hi = 0x10FC4, .step = 1 }, .{ .lo = 0x10FE0, .hi = 0x10FF6, .step = 1 }, .{ .lo = 0x11003, .hi = 0x11037, .step = 1 }, .{ .lo = 0x11071, .hi = 0x11072, .step = 1 },
    .{ .lo = 0x11075, .hi = 0x11075, .step = 1 }, .{ .lo = 0x11083, .hi = 0x110AF, .step = 1 }, .{ .lo = 0x110D0, .hi = 0x110E8, .step = 1 }, .{ .lo = 0x11103, .hi = 0x11126, .step = 1 },
    .{ .lo = 0x11144, .hi = 0x11144, .step = 1 }, .{ .lo = 0x11147, .hi = 0x11147, .step = 1 }, .{ .lo = 0x11150, .hi = 0x11172, .step = 1 }, .{ .lo = 0x11176, .hi = 0x11176, .step = 1 },
    .{ .lo = 0x11183, .hi = 0x111B2, .step = 1 }, .{ .lo = 0x111C1, .hi = 0x111C4, .step = 1 }, .{ .lo = 0x111DA, .hi = 0x111DA, .step = 1 }, .{ .lo = 0x111DC, .hi = 0x111DC, .step = 1 },
    .{ .lo = 0x11200, .hi = 0x11211, .step = 1 }, .{ .lo = 0x11213, .hi = 0x1122B, .step = 1 }, .{ .lo = 0x1123F, .hi = 0x11240, .step = 1 }, .{ .lo = 0x11280, .hi = 0x11286, .step = 1 },
    .{ .lo = 0x11288, .hi = 0x11288, .step = 1 }, .{ .lo = 0x1128A, .hi = 0x1128D, .step = 1 }, .{ .lo = 0x1128F, .hi = 0x1129D, .step = 1 }, .{ .lo = 0x1129F, .hi = 0x112A8, .step = 1 },
    .{ .lo = 0x112B0, .hi = 0x112DE, .step = 1 }, .{ .lo = 0x11305, .hi = 0x1130C, .step = 1 }, .{ .lo = 0x1130F, .hi = 0x11310, .step = 1 }, .{ .lo = 0x11313, .hi = 0x11328, .step = 1 },
    .{ .lo = 0x1132A, .hi = 0x11330, .step = 1 }, .{ .lo = 0x11332, .hi = 0x11333, .step = 1 }, .{ .lo = 0x11335, .hi = 0x11339, .step = 1 }, .{ .lo = 0x1133D, .hi = 0x1133D, .step = 1 },
    .{ .lo = 0x11350, .hi = 0x11350, .step = 1 }, .{ .lo = 0x1135D, .hi = 0x11361, .step = 1 }, .{ .lo = 0x11380, .hi = 0x11389, .step = 1 }, .{ .lo = 0x1138B, .hi = 0x1138B, .step = 1 },
    .{ .lo = 0x1138E, .hi = 0x1138E, .step = 1 }, .{ .lo = 0x11390, .hi = 0x113B5, .step = 1 }, .{ .lo = 0x113B7, .hi = 0x113B7, .step = 1 }, .{ .lo = 0x113D1, .hi = 0x113D1, .step = 1 },
    .{ .lo = 0x113D3, .hi = 0x113D3, .step = 1 }, .{ .lo = 0x11400, .hi = 0x11434, .step = 1 }, .{ .lo = 0x11447, .hi = 0x1144A, .step = 1 }, .{ .lo = 0x1145F, .hi = 0x11461, .step = 1 },
    .{ .lo = 0x11480, .hi = 0x114AF, .step = 1 }, .{ .lo = 0x114C4, .hi = 0x114C5, .step = 1 }, .{ .lo = 0x114C7, .hi = 0x114C7, .step = 1 }, .{ .lo = 0x11580, .hi = 0x115AE, .step = 1 },
    .{ .lo = 0x115D8, .hi = 0x115DB, .step = 1 }, .{ .lo = 0x11600, .hi = 0x1162F, .step = 1 }, .{ .lo = 0x11644, .hi = 0x11644, .step = 1 }, .{ .lo = 0x11680, .hi = 0x116AA, .step = 1 },
    .{ .lo = 0x116B8, .hi = 0x116B8, .step = 1 }, .{ .lo = 0x11700, .hi = 0x1171A, .step = 1 }, .{ .lo = 0x11740, .hi = 0x11746, .step = 1 }, .{ .lo = 0x11800, .hi = 0x1182B, .step = 1 },
    .{ .lo = 0x118FF, .hi = 0x11906, .step = 1 }, .{ .lo = 0x11909, .hi = 0x11909, .step = 1 }, .{ .lo = 0x1190C, .hi = 0x11913, .step = 1 }, .{ .lo = 0x11915, .hi = 0x11916, .step = 1 },
    .{ .lo = 0x11918, .hi = 0x1192F, .step = 1 }, .{ .lo = 0x1193F, .hi = 0x1193F, .step = 1 }, .{ .lo = 0x11941, .hi = 0x11941, .step = 1 }, .{ .lo = 0x119A0, .hi = 0x119A7, .step = 1 },
    .{ .lo = 0x119AA, .hi = 0x119D0, .step = 1 }, .{ .lo = 0x119E1, .hi = 0x119E1, .step = 1 }, .{ .lo = 0x119E3, .hi = 0x119E3, .step = 1 }, .{ .lo = 0x11A00, .hi = 0x11A00, .step = 1 },
    .{ .lo = 0x11A0B, .hi = 0x11A32, .step = 1 }, .{ .lo = 0x11A3A, .hi = 0x11A3A, .step = 1 }, .{ .lo = 0x11A50, .hi = 0x11A50, .step = 1 }, .{ .lo = 0x11A5C, .hi = 0x11A89, .step = 1 },
    .{ .lo = 0x11A9D, .hi = 0x11A9D, .step = 1 }, .{ .lo = 0x11AB0, .hi = 0x11AF8, .step = 1 }, .{ .lo = 0x11BC0, .hi = 0x11BE0, .step = 1 }, .{ .lo = 0x11C00, .hi = 0x11C08, .step = 1 },
    .{ .lo = 0x11C0A, .hi = 0x11C2E, .step = 1 }, .{ .lo = 0x11C40, .hi = 0x11C40, .step = 1 }, .{ .lo = 0x11C72, .hi = 0x11C8F, .step = 1 }, .{ .lo = 0x11D00, .hi = 0x11D06, .step = 1 },
    .{ .lo = 0x11D08, .hi = 0x11D09, .step = 1 }, .{ .lo = 0x11D0B, .hi = 0x11D30, .step = 1 }, .{ .lo = 0x11D46, .hi = 0x11D46, .step = 1 }, .{ .lo = 0x11D60, .hi = 0x11D65, .step = 1 },
    .{ .lo = 0x11D67, .hi = 0x11D68, .step = 1 }, .{ .lo = 0x11D6A, .hi = 0x11D89, .step = 1 }, .{ .lo = 0x11D98, .hi = 0x11D98, .step = 1 }, .{ .lo = 0x11EE0, .hi = 0x11EF2, .step = 1 },
    .{ .lo = 0x11F02, .hi = 0x11F02, .step = 1 }, .{ .lo = 0x11F04, .hi = 0x11F10, .step = 1 }, .{ .lo = 0x11F12, .hi = 0x11F33, .step = 1 }, .{ .lo = 0x11FB0, .hi = 0x11FB0, .step = 1 },
    .{ .lo = 0x12000, .hi = 0x12399, .step = 1 }, .{ .lo = 0x12480, .hi = 0x12543, .step = 1 }, .{ .lo = 0x12F90, .hi = 0x12FF0, .step = 1 }, .{ .lo = 0x13000, .hi = 0x1342F, .step = 1 },
    .{ .lo = 0x13441, .hi = 0x13446, .step = 1 }, .{ .lo = 0x13460, .hi = 0x143FA, .step = 1 }, .{ .lo = 0x14400, .hi = 0x14646, .step = 1 }, .{ .lo = 0x16100, .hi = 0x1611D, .step = 1 },
    .{ .lo = 0x16800, .hi = 0x16A38, .step = 1 }, .{ .lo = 0x16A40, .hi = 0x16A5E, .step = 1 }, .{ .lo = 0x16A70, .hi = 0x16ABE, .step = 1 }, .{ .lo = 0x16AD0, .hi = 0x16AED, .step = 1 },
    .{ .lo = 0x16B00, .hi = 0x16B2F, .step = 1 }, .{ .lo = 0x16B40, .hi = 0x16B43, .step = 1 }, .{ .lo = 0x16B63, .hi = 0x16B77, .step = 1 }, .{ .lo = 0x16B7D, .hi = 0x16B8F, .step = 1 },
    .{ .lo = 0x16D40, .hi = 0x16D6C, .step = 1 }, .{ .lo = 0x16F00, .hi = 0x16F4A, .step = 1 }, .{ .lo = 0x16F50, .hi = 0x16F50, .step = 1 }, .{ .lo = 0x16F93, .hi = 0x16F9F, .step = 1 },
    .{ .lo = 0x16FE0, .hi = 0x16FE1, .step = 1 }, .{ .lo = 0x16FE3, .hi = 0x16FE3, .step = 1 }, .{ .lo = 0x17000, .hi = 0x187F7, .step = 1 }, .{ .lo = 0x18800, .hi = 0x18CD5, .step = 1 },
    .{ .lo = 0x18CFF, .hi = 0x18D08, .step = 1 }, .{ .lo = 0x1AFF0, .hi = 0x1AFF3, .step = 1 }, .{ .lo = 0x1AFF5, .hi = 0x1AFFB, .step = 1 }, .{ .lo = 0x1AFFD, .hi = 0x1AFFE, .step = 1 },
    .{ .lo = 0x1B000, .hi = 0x1B122, .step = 1 }, .{ .lo = 0x1B132, .hi = 0x1B132, .step = 1 }, .{ .lo = 0x1B150, .hi = 0x1B152, .step = 1 }, .{ .lo = 0x1B155, .hi = 0x1B155, .step = 1 },
    .{ .lo = 0x1B164, .hi = 0x1B167, .step = 1 }, .{ .lo = 0x1B170, .hi = 0x1B2FB, .step = 1 }, .{ .lo = 0x1BC00, .hi = 0x1BC6A, .step = 1 }, .{ .lo = 0x1BC70, .hi = 0x1BC7C, .step = 1 },
    .{ .lo = 0x1BC80, .hi = 0x1BC88, .step = 1 }, .{ .lo = 0x1BC90, .hi = 0x1BC99, .step = 1 }, .{ .lo = 0x1DF0A, .hi = 0x1DF0A, .step = 1 }, .{ .lo = 0x1E030, .hi = 0x1E06D, .step = 1 },
    .{ .lo = 0x1E100, .hi = 0x1E12C, .step = 1 }, .{ .lo = 0x1E137, .hi = 0x1E13D, .step = 1 }, .{ .lo = 0x1E14E, .hi = 0x1E14E, .step = 1 }, .{ .lo = 0x1E290, .hi = 0x1E2AD, .step = 1 },
    .{ .lo = 0x1E2C0, .hi = 0x1E2EB, .step = 1 }, .{ .lo = 0x1E4D0, .hi = 0x1E4EB, .step = 1 }, .{ .lo = 0x1E5D0, .hi = 0x1E5ED, .step = 1 }, .{ .lo = 0x1E5F0, .hi = 0x1E5F0, .step = 1 },
    .{ .lo = 0x1E7E0, .hi = 0x1E7E6, .step = 1 }, .{ .lo = 0x1E7E8, .hi = 0x1E7EB, .step = 1 }, .{ .lo = 0x1E7ED, .hi = 0x1E7EE, .step = 1 }, .{ .lo = 0x1E7F0, .hi = 0x1E7FE, .step = 1 },
    .{ .lo = 0x1E800, .hi = 0x1E8C4, .step = 1 }, .{ .lo = 0x1E94B, .hi = 0x1E94B, .step = 1 }, .{ .lo = 0x1EE00, .hi = 0x1EE03, .step = 1 }, .{ .lo = 0x1EE05, .hi = 0x1EE1F, .step = 1 },
    .{ .lo = 0x1EE21, .hi = 0x1EE22, .step = 1 }, .{ .lo = 0x1EE24, .hi = 0x1EE24, .step = 1 }, .{ .lo = 0x1EE27, .hi = 0x1EE27, .step = 1 }, .{ .lo = 0x1EE29, .hi = 0x1EE32, .step = 1 },
    .{ .lo = 0x1EE34, .hi = 0x1EE37, .step = 1 }, .{ .lo = 0x1EE39, .hi = 0x1EE39, .step = 1 }, .{ .lo = 0x1EE3B, .hi = 0x1EE3B, .step = 1 }, .{ .lo = 0x1EE42, .hi = 0x1EE42, .step = 1 },
    .{ .lo = 0x1EE47, .hi = 0x1EE4D, .step = 2 }, .{ .lo = 0x1EE4E, .hi = 0x1EE4F, .step = 1 }, .{ .lo = 0x1EE51, .hi = 0x1EE52, .step = 1 }, .{ .lo = 0x1EE54, .hi = 0x1EE54, .step = 1 },
    .{ .lo = 0x1EE57, .hi = 0x1EE61, .step = 2 }, .{ .lo = 0x1EE62, .hi = 0x1EE62, .step = 1 }, .{ .lo = 0x1EE64, .hi = 0x1EE64, .step = 1 }, .{ .lo = 0x1EE67, .hi = 0x1EE6A, .step = 1 },
    .{ .lo = 0x1EE6C, .hi = 0x1EE72, .step = 1 }, .{ .lo = 0x1EE74, .hi = 0x1EE77, .step = 1 }, .{ .lo = 0x1EE79, .hi = 0x1EE7C, .step = 1 }, .{ .lo = 0x1EE7E, .hi = 0x1EE7E, .step = 1 },
    .{ .lo = 0x1EE80, .hi = 0x1EE89, .step = 1 }, .{ .lo = 0x1EE8B, .hi = 0x1EE9B, .step = 1 }, .{ .lo = 0x1EEA1, .hi = 0x1EEA3, .step = 1 }, .{ .lo = 0x1EEA5, .hi = 0x1EEA9, .step = 1 },
    .{ .lo = 0x1EEAB, .hi = 0x1EEBB, .step = 1 }, .{ .lo = 0x20000, .hi = 0x2A6DF, .step = 1 }, .{ .lo = 0x2A700, .hi = 0x2B739, .step = 1 }, .{ .lo = 0x2B740, .hi = 0x2B81D, .step = 1 },
    .{ .lo = 0x2B820, .hi = 0x2CEA1, .step = 1 }, .{ .lo = 0x2CEB0, .hi = 0x2EBE0, .step = 1 }, .{ .lo = 0x2EBF0, .hi = 0x2EE5D, .step = 1 }, .{ .lo = 0x2F800, .hi = 0x2FA1D, .step = 1 },
    .{ .lo = 0x30000, .hi = 0x3134A, .step = 1 }, .{ .lo = 0x31350, .hi = 0x323AF, .step = 1 },
};

fn isUnicodeWhitespace(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_ws_ranges);
}

fn isUnicodeMark(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_mark_ranges);
}

fn isUnicodeNumber(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_num_ranges);
}

fn isUnicodeUpper(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_upper_ranges);
}

fn isUnicodeLower(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_lower_ranges);
}

fn isUnicodeLmOrLo(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_lm_lo_ranges);
}

inline fn decodeChar(text: []const u8, pos: usize) CharInfo {
    const b0 = text[pos];
    if (b0 < 0x80) {
        const is_nl = (b0 == '\n' or b0 == '\r');
        const is_ws = isAsciiWs(b0);
        const is_num = (b0 >= '0' and b0 <= '9');
        const is_upper = (b0 >= 'A' and b0 <= 'Z');
        const is_lower = (b0 >= 'a' and b0 <= 'z');
        return .{
            .cp = b0,
            .byte_len = 1,
            .is_ws = is_ws,
            .is_nl = is_nl,
            .is_num = is_num,
            .is_letter = is_upper or is_lower,
            .is_upper = is_upper,
            .is_lower = is_lower,
            .is_lm_or_lo = false,
            .is_mark = false,
        };
    }

    const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch {
        return .{
            .cp = b0,
            .byte_len = 1,
            .is_ws = false,
            .is_nl = false,
            .is_num = false,
            .is_letter = false,
            .is_upper = false,
            .is_lower = false,
            .is_lm_or_lo = false,
            .is_mark = false,
        };
    };
    if (pos + seq_len > text.len) {
        return .{
            .cp = b0,
            .byte_len = 1,
            .is_ws = false,
            .is_nl = false,
            .is_num = false,
            .is_letter = false,
            .is_upper = false,
            .is_lower = false,
            .is_lm_or_lo = false,
            .is_mark = false,
        };
    }
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch {
        return .{
            .cp = b0,
            .byte_len = 1,
            .is_ws = false,
            .is_nl = false,
            .is_num = false,
            .is_letter = false,
            .is_upper = false,
            .is_lower = false,
            .is_lm_or_lo = false,
            .is_mark = false,
        };
    };

    const is_ws = isUnicodeWhitespace(cp);
    const is_mark = if (is_ws) false else isUnicodeMark(cp);
    const is_num = if (is_ws or is_mark) false else isUnicodeNumber(cp);
    const is_upper = if (is_ws or is_mark or is_num) false else isUnicodeUpper(cp);
    const is_lower = if (is_ws or is_mark or is_num or is_upper) false else isUnicodeLower(cp);
    const is_lm_or_lo = if (is_ws or is_mark or is_num or is_upper or is_lower) false else isUnicodeLmOrLo(cp);
    return .{
        .cp = cp,
        .byte_len = seq_len,
        .is_ws = is_ws,
        .is_nl = false,
        .is_num = is_num,
        .is_letter = is_upper or is_lower or is_lm_or_lo,
        .is_upper = is_upper,
        .is_lower = is_lower,
        .is_lm_or_lo = is_lm_or_lo,
        .is_mark = is_mark,
    };
}

inline fn isUExt(ci: CharInfo) bool {
    return ci.is_upper or ci.is_lm_or_lo or ci.is_mark;
}

inline fn isLExt(ci: CharInfo) bool {
    return ci.is_lower or ci.is_lm_or_lo or ci.is_mark;
}

inline fn asciiLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn matchContraction(text: []const u8, pos: usize, case_insensitive: bool) usize {
    if (pos + 2 > text.len or text[pos] != '\'') return 0;
    const c1 = if (case_insensitive) asciiLower(text[pos + 1]) else text[pos + 1];
    switch (c1) {
        's', 't', 'm', 'd' => return 2,
        'r', 'v', 'l' => {
            if (pos + 3 <= text.len) {
                const c2 = if (case_insensitive) asciiLower(text[pos + 2]) else text[pos + 2];
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    return 3;
                }
            }
            return 0;
        },
        else => return 0,
    }
}

/// Exact match for `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
/// starting at `start`. Returns end offset on match, else null.
fn matchO200kBody1(text: []const u8, start: usize) ?usize {
    var p = start;
    var last_l_end: ?usize = null;

    // Phase 1: consume U_ext* (recording last char that is also L_ext: Lm/Lo/M).
    while (p < text.len) {
        const ci = decodeChar(text, p);
        if (isUExt(ci)) {
            p += ci.byte_len;
            if (isLExt(ci)) last_l_end = p;
        } else if (ci.is_lower) {
            // Transition into Phase 2: L_ext+
            p += ci.byte_len;
            last_l_end = p;
            while (p < text.len) {
                const ci2 = decodeChar(text, p);
                if (!isLExt(ci2)) break;
                p += ci2.byte_len;
                last_l_end = p;
            }
            return last_l_end;
        } else {
            break;
        }
    }
    return last_l_end;
}

/// Exact match for `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
/// starting at `start`. Returns end offset on match, else null.
fn matchO200kBody2(text: []const u8, start: usize) ?usize {
    var p = start;
    var u_count: usize = 0;
    while (p < text.len) {
        const ci = decodeChar(text, p);
        if (!isUExt(ci)) break;
        p += ci.byte_len;
        u_count += 1;
    }
    if (u_count == 0) return null;
    while (p < text.len) {
        const ci = decodeChar(text, p);
        if (!isLExt(ci)) break;
        p += ci.byte_len;
    }
    return p;
}

fn nextPreTokenO200k(text: []const u8, pos: usize) usize {
    std.debug.assert(pos < text.len);
    const c0 = decodeChar(text, pos);
    const can_prefix = !c0.is_nl and !c0.is_letter and !c0.is_num;

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (can_prefix) {
        if (matchO200kBody1(text, pos + c0.byte_len)) |end| {
            return end + matchContraction(text, end, true);
        }
    }
    if (matchO200kBody1(text, pos)) |end| {
        return end + matchContraction(text, end, true);
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if (can_prefix) {
        if (matchO200kBody2(text, pos + c0.byte_len)) |end| {
            return end + matchContraction(text, end, true);
        }
    }
    if (matchO200kBody2(text, pos)) |end| {
        return end + matchContraction(text, end, true);
    }

    // Branch 3: \p{N}{1,3}
    if (c0.is_num) {
        var p = pos + c0.byte_len;
        var count: usize = 1;
        while (count < 3 and p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_num) break;
            p += ci.byte_len;
            count += 1;
        }
        return p;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        var p = pos;
        if (text[p] == ' ') p += 1;
        const punct_start = p;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (ci.is_ws or ci.is_letter or ci.is_num) break;
            p += ci.byte_len;
        }
        if (p > punct_start) {
            while (p < text.len) {
                const b = text[p];
                if (b == '\r' or b == '\n' or b == '/') {
                    p += 1;
                } else break;
            }
            return p;
        }
    }

    // Branch 5: \s*[\r\n]+
    {
        var p = pos;
        var last_nl_end: ?usize = null;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_ws) break;
            p += ci.byte_len;
            if (ci.is_nl) last_nl_end = p;
        }
        if (last_nl_end) |end| return end;
    }

    // Branch 6: \s+(?!\S)
    if (c0.is_ws) {
        var p = pos;
        var prev_p = pos;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_ws) break;
            prev_p = p;
            p += ci.byte_len;
        }
        if (p == text.len) return p;
        if (prev_p > pos) return prev_p;
        // Branch 7: \s+
        return p;
    }

    // Fallback safety: always advance by at least one codepoint.
    return pos + c0.byte_len;
}

fn nextPreTokenCl100k(text: []const u8, pos: usize) usize {
    std.debug.assert(pos < text.len);
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    const ctr = matchContraction(text, pos, true);
    if (ctr > 0) return pos + ctr;

    const c0 = decodeChar(text, pos);
    const can_prefix = !c0.is_nl and !c0.is_letter and !c0.is_num;
    if (can_prefix and pos + c0.byte_len < text.len) {
        const c1 = decodeChar(text, pos + c0.byte_len);
        if (c1.is_letter) {
            var p = pos + c0.byte_len + c1.byte_len;
            while (p < text.len) {
                const ci = decodeChar(text, p);
                if (!ci.is_letter) break;
                p += ci.byte_len;
            }
            return p;
        }
    }
    if (c0.is_letter) {
        var p = pos + c0.byte_len;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_letter) break;
            p += ci.byte_len;
        }
        return p;
    }
    if (c0.is_num) {
        var p = pos + c0.byte_len;
        var count: usize = 1;
        while (count < 3 and p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_num) break;
            p += ci.byte_len;
            count += 1;
        }
        return p;
    }
    {
        var p = pos;
        if (text[p] == ' ') p += 1;
        const punct_start = p;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (ci.is_ws or ci.is_letter or ci.is_num) break;
            p += ci.byte_len;
        }
        if (p > punct_start) {
            while (p < text.len and (text[p] == '\r' or text[p] == '\n')) p += 1;
            return p;
        }
    }
    {
        var p = pos;
        var last_nl_end: ?usize = null;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_ws) break;
            p += ci.byte_len;
            if (ci.is_nl) last_nl_end = p;
        }
        if (last_nl_end) |end| return end;
    }
    if (c0.is_ws) {
        var p = pos;
        var prev_p = pos;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_ws) break;
            prev_p = p;
            p += ci.byte_len;
        }
        if (p == text.len) return p;
        if (prev_p > pos) return prev_p;
        return p;
    }
    return pos + c0.byte_len;
}

fn nextPreTokenGpt2(text: []const u8, pos: usize) usize {
    std.debug.assert(pos < text.len);
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    const ctr = matchContraction(text, pos, false);
    if (ctr > 0) return pos + ctr;

    const has_space = text[pos] == ' ';
    const start = if (has_space) pos + 1 else pos;
    if (start < text.len) {
        const cs = decodeChar(text, start);
        if (cs.is_letter) {
            var p = start + cs.byte_len;
            while (p < text.len) {
                const ci = decodeChar(text, p);
                if (!ci.is_letter) break;
                p += ci.byte_len;
            }
            return p;
        }
        if (cs.is_num) {
            var p = start + cs.byte_len;
            while (p < text.len) {
                const ci = decodeChar(text, p);
                if (!ci.is_num) break;
                p += ci.byte_len;
            }
            return p;
        }
        if (!cs.is_ws) {
            var p = start + cs.byte_len;
            while (p < text.len) {
                const ci = decodeChar(text, p);
                if (ci.is_ws or ci.is_letter or ci.is_num) break;
                p += ci.byte_len;
            }
            return p;
        }
    }
    const c0 = decodeChar(text, pos);
    if (c0.is_ws) {
        var p = pos;
        var prev_p = pos;
        while (p < text.len) {
            const ci = decodeChar(text, p);
            if (!ci.is_ws) break;
            prev_p = p;
            p += ci.byte_len;
        }
        if (p == text.len) return p;
        if (prev_p > pos) return prev_p;
        return p;
    }
    return pos + c0.byte_len;
}

inline fn isWordChar(ci: CharInfo) bool {
    return ci.is_letter or ci.is_num or ci.is_mark or ci.cp == '_';
}

/// Decodes the Unicode codepoint immediately preceding byte offset `pos`.
inline fn decodePrevChar(text: []const u8, pos: usize) CharInfo {
    var start = pos - 1;
    var back: usize = 0;
    while (start > 0 and back < 3 and (text[start] & 0xC0) == 0x80) : (back += 1) {
        start -= 1;
    }
    const ci = decodeChar(text, start);
    if (start + ci.byte_len != pos) {
        // Invalid/truncated trailing UTF-8 sequence right before `pos`.
        return .{
            .cp = text[pos - 1],
            .byte_len = 1,
            .is_ws = false,
            .is_nl = false,
            .is_num = false,
            .is_letter = false,
            .is_upper = false,
            .is_lower = false,
            .is_lm_or_lo = false,
            .is_mark = false,
        };
    }
    return ci;
}

// ---------------------------------------------------------------------------
// BPE Tokenizer
// ---------------------------------------------------------------------------

const RawMerge = struct {
    left: []const u8,
    right: []const u8,
    rank: u32,
};

pub const BpeTokenizer = struct {
    backing_allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,

    id_to_token: [][]const u8,
    id_is_special: []bool,
    id_is_added: []bool,
    token_to_id: std.StringHashMapUnmanaged(u32),
    merges: MergeMap,

    added_tokens: []AddedToken,
    added_first_byte: [256]bool,
    added_unique_first_bytes: []u8,

    byte_to_token_id: [256]u32,
    has_byte_token: [256]bool,

    pre_tok_mode: PreTokenizerMode = .o200k_base,
    use_byte_level: bool = true,
    add_prefix_space: bool = false,

    eos_id: ?u32 = null,
    bos_id: ?u32 = null,

    pub fn loadFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const bytes = try file.readToEndAlloc(allocator, MAX_FILE_BYTES);
        defer allocator.free(bytes);
        return try loadFromMemory(allocator, bytes);
    }

    pub fn loadFromMemory(allocator: std.mem.Allocator, json_bytes: []const u8) !BpeTokenizer {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        // Pre-size hash tables conservatively from file size to avoid rehashing on 200K/424K files.
        const vocab_hint: usize = if (json_bytes.len > 4096) @min(@as(usize, 500_000), json_bytes.len / 64) else 64;
        const merge_hint: usize = if (json_bytes.len > 4096) @min(@as(usize, 1_000_000), json_bytes.len / 32) else 64;

        var token_to_id: std.StringHashMapUnmanaged(u32) = .{};
        try token_to_id.ensureTotalCapacity(aa, @intCast(vocab_hint));

        var merges: MergeMap = .{};
        try merges.ensureTotalCapacity(aa, @intCast(merge_hint));

        var added_list: std.ArrayListUnmanaged(AddedToken) = .{};
        var raw_merges_temp: std.ArrayListUnmanaged(RawMerge) = .{};
        defer raw_merges_temp.deinit(allocator);

        var scratch_a: std.ArrayListUnmanaged(u8) = .{};
        defer scratch_a.deinit(allocator);
        var scratch_b: std.ArrayListUnmanaged(u8) = .{};
        defer scratch_b.deinit(allocator);
        var merged_buf: std.ArrayListUnmanaged(u8) = .{};
        defer merged_buf.deinit(allocator);

        var max_id: usize = 0;
        var has_any_id = false;
        var vocab_seen = false;
        var model_type_ok = true;
        var saw_byte_level_pre = false;
        var saw_byte_level_dec = false;
        var add_prefix_space = false;
        var byte_level_use_regex = true;
        var saw_split_regex = false;
        var pre_tok_mode: PreTokenizerMode = .o200k_base;

        var cur = JsonCursor{ .input = json_bytes };
        try cur.expectByte('{');
        if ((try cur.peek()) != '}') {
            while (true) {
                const top_key = try cur.parseStringRef(&scratch_a, allocator);
                try cur.expectByte(':');

                if (std.mem.eql(u8, top_key, "model")) {
                    try parseModelSection(
                        &cur,
                        allocator,
                        aa,
                        &token_to_id,
                        &merges,
                        &raw_merges_temp,
                        &scratch_a,
                        &scratch_b,
                        &merged_buf,
                        &max_id,
                        &has_any_id,
                        &vocab_seen,
                        &model_type_ok,
                    );
                } else if (std.mem.eql(u8, top_key, "added_tokens")) {
                    try parseAddedTokensSection(&cur, allocator, aa, &added_list, &scratch_a, &max_id, &has_any_id);
                } else if (std.mem.eql(u8, top_key, "pre_tokenizer")) {
                    try parsePreTokenizerSection(
                        &cur,
                        allocator,
                        &scratch_a,
                        &saw_byte_level_pre,
                        &add_prefix_space,
                        &byte_level_use_regex,
                        &saw_split_regex,
                        &pre_tok_mode,
                    );
                } else if (std.mem.eql(u8, top_key, "decoder")) {
                    try parseDecoderSection(&cur, allocator, &scratch_a, &saw_byte_level_dec);
                } else if (std.mem.eql(u8, top_key, "normalizer")) {
                    try parseNormalizerSection(&cur, allocator, &scratch_a);
                } else {
                    try cur.skipValue();
                }

                const sep = try cur.peek();
                if (sep == ',') {
                    cur.pos += 1;
                } else if (sep == '}') {
                    cur.pos += 1;
                    break;
                } else {
                    return error.InvalidTokenizerJson;
                }
            }
        } else {
            cur.pos += 1;
        }

        if (!model_type_ok) return error.UnsupportedTokenizerModel;
        if (!vocab_seen and added_list.items.len == 0) return error.InvalidTokenizerJson;

        if (!saw_split_regex and saw_byte_level_pre) {
            pre_tok_mode = if (byte_level_use_regex) .gpt2 else .none;
        }

        // If `merges` appeared before `vocab` in JSON key order, resolve deferred merges now.
        if (raw_merges_temp.items.len > 0) {
            for (raw_merges_temp.items) |rm| {
                try insertMergeIfValid(aa, &token_to_id, &merges, &merged_buf, allocator, rm.left, rm.right, rm.rank);
            }
        }

        // Build dense ID tables covering both `model.vocab` and `added_tokens`.
        const vocab_len: usize = if (has_any_id) max_id + 1 else 0;
        if (vocab_len > MAX_VOCAB_ID + 1) return error.InvalidTokenizerJson;

        const id_to_token = try aa.alloc([]const u8, vocab_len);
        @memset(id_to_token, "");
        const id_is_special = try aa.alloc(bool, vocab_len);
        @memset(id_is_special, false);
        const id_is_added = try aa.alloc(bool, vocab_len);
        @memset(id_is_added, false);

        var vit = token_to_id.iterator();
        while (vit.next()) |entry| {
            const id: usize = entry.value_ptr.*;
            if (id < id_to_token.len) {
                id_to_token[id] = entry.key_ptr.*;
            }
        }

        // Register added_tokens authoritatively in lookup tables.
        for (added_list.items) |at| {
            const id: usize = at.id;
            if (id < id_to_token.len) {
                id_to_token[id] = at.content;
                id_is_special[id] = at.special;
                id_is_added[id] = true;
            }
            try token_to_id.put(aa, at.content, at.id);
        }

        // Sort added_tokens longest-first (tie-break by id ascending) for exact greedy matching.
        std.mem.sort(AddedToken, added_list.items, {}, struct {
            fn lessThan(_: void, a: AddedToken, b: AddedToken) bool {
                if (a.content.len != b.content.len) return a.content.len > b.content.len;
                return a.id < b.id;
            }
        }.lessThan);

        var added_first_byte = [_]bool{false} ** 256;
        var unique_fb: std.ArrayListUnmanaged(u8) = .{};
        for (added_list.items) |at| {
            if (at.content.len == 0) continue;
            const fb = at.content[0];
            if (!added_first_byte[fb]) {
                added_first_byte[fb] = true;
                try unique_fb.append(aa, fb);
            }
        }

        const use_byte_level = saw_byte_level_pre or saw_byte_level_dec or
            (token_to_id.get(byteToUtf8Slice(' ')) != null);

        var byte_to_token_id = [_]u32{0} ** 256;
        var has_byte_token = [_]bool{false} ** 256;
        if (use_byte_level) {
            var b: usize = 0;
            while (b < 256) : (b += 1) {
                if (token_to_id.get(byteToUtf8Slice(@intCast(b)))) |tid| {
                    byte_to_token_id[b] = tid;
                    has_byte_token[b] = true;
                }
            }
        } else {
            var b: usize = 0;
            while (b < 256) : (b += 1) {
                const s = [_]u8{@intCast(b)};
                if (token_to_id.get(&s)) |tid| {
                    byte_to_token_id[b] = tid;
                    has_byte_token[b] = true;
                }
            }
        }

        const eos_candidates = [_][]const u8{ "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "</s>", "<eos>" };
        var eos_id: ?u32 = null;
        for (eos_candidates) |tok| {
            if (token_to_id.get(tok)) |id| {
                eos_id = id;
                break;
            }
        }

        const bos_candidates = [_][]const u8{ "<|begin_of_text|>", "<|startoftext|>", "<s>", "<bos>", "<|im_start|>" };
        var bos_id: ?u32 = null;
        for (bos_candidates) |tok| {
            if (token_to_id.get(tok)) |id| {
                bos_id = id;
                break;
            }
        }

        return .{
            .backing_allocator = allocator,
            .arena = arena,
            .id_to_token = id_to_token,
            .id_is_special = id_is_special,
            .id_is_added = id_is_added,
            .token_to_id = token_to_id,
            .merges = merges,
            .added_tokens = try added_list.toOwnedSlice(aa),
            .added_first_byte = added_first_byte,
            .added_unique_first_bytes = try unique_fb.toOwnedSlice(aa),
            .byte_to_token_id = byte_to_token_id,
            .has_byte_token = has_byte_token,
            .pre_tok_mode = pre_tok_mode,
            .use_byte_level = use_byte_level,
            .add_prefix_space = add_prefix_space,
            .eos_id = eos_id,
            .bos_id = bos_id,
        };
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.arena.deinit();
    }

    pub fn vocabSize(self: *const BpeTokenizer) usize {
        return self.id_to_token.len;
    }

    pub fn eosTokenId(self: *const BpeTokenizer) ?u32 {
        return self.eos_id;
    }

    pub fn bosTokenId(self: *const BpeTokenizer) ?u32 {
        return self.bos_id;
    }

    pub fn tokenToId(self: *const BpeTokenizer, token: []const u8) ?u32 {
        return self.token_to_id.get(token);
    }

    pub fn idToToken(self: *const BpeTokenizer, id: u32) ?[]const u8 {
        if (id >= self.id_to_token.len) return null;
        return self.id_to_token[id];
    }

    /// Exposes exact pre-tokenization chunks for testing and inspection.
    pub fn preTokenize(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8) ![][]const u8 {
        var out: std.ArrayListUnmanaged([]const u8) = .{};
        errdefer out.deinit(allocator);
        var pos: usize = 0;
        while (pos < text.len) {
            const end = switch (self.pre_tok_mode) {
                .o200k_base => nextPreTokenO200k(text, pos),
                .cl100k_base => nextPreTokenCl100k(text, pos),
                .gpt2 => nextPreTokenGpt2(text, pos),
                .none => text.len,
            };
            try out.append(allocator, text[pos..end]);
            pos = end;
        }
        return try out.toOwnedSlice(allocator);
    }

    /// Encodes `text` into token IDs owned by `allocator`.
    /// When `parse_special` is true, added/special tokens are split out verbatim before BPE.
    pub fn encode(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, parse_special: bool) ![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .{};
        errdefer out.deinit(allocator);

        var syms: std.ArrayListUnmanaged(u32) = .{};
        defer syms.deinit(allocator);

        var prefix_buf: std.ArrayListUnmanaged(u8) = .{};
        defer prefix_buf.deinit(allocator);

        if (text.len == 0) return try out.toOwnedSlice(allocator);

        var seg_start: usize = 0;
        var pos: usize = 0;
        const scan_added = self.added_tokens.len > 0;

        while (pos < text.len and scan_added) {
            const next_pos = self.findNextAddedCandidate(text, pos) orelse break;
            if (self.matchAddedAt(text, next_pos, parse_special)) |m| {
                const plain_end = m.lstrip_start;
                if (plain_end > seg_start) {
                    try self.encodePlainSegment(allocator, text[seg_start..plain_end], seg_start == 0, &prefix_buf, &syms, &out);
                }
                try out.append(allocator, m.id);
                pos = m.rstrip_end;
                seg_start = pos;
            } else {
                pos = next_pos + 1;
            }
        }

        if (seg_start < text.len) {
            try self.encodePlainSegment(allocator, text[seg_start..], seg_start == 0, &prefix_buf, &syms, &out);
        }

        return try out.toOwnedSlice(allocator);
    }

    /// Decodes `token_ids` back into raw UTF-8 bytes owned by `allocator`.
    pub fn decode(self: *const BpeTokenizer, allocator: std.mem.Allocator, token_ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .{};
        errdefer out.deinit(allocator);

        for (token_ids) |id| {
            if (id >= self.id_to_token.len) continue;
            if (self.id_is_special[id]) {
                if (skip_special) continue;
                try out.appendSlice(allocator, self.id_to_token[id]);
                continue;
            }
            const tok = self.id_to_token[id];
            if (tok.len == 0) continue;
            if (self.id_is_added[id] or !self.use_byte_level) {
                try out.appendSlice(allocator, tok);
                continue;
            }

            // ByteLevel inverse mapping: decode UTF-8 codepoints back to original bytes.
            var i: usize = 0;
            while (i < tok.len) {
                const seq_len = std.unicode.utf8ByteSequenceLength(tok[i]) catch {
                    try out.append(allocator, tok[i]);
                    i += 1;
                    continue;
                };
                if (i + seq_len > tok.len) {
                    try out.append(allocator, tok[i]);
                    i += 1;
                    continue;
                }
                const cp = std.unicode.utf8Decode(tok[i .. i + seq_len]) catch {
                    try out.append(allocator, tok[i]);
                    i += 1;
                    continue;
                };
                if (unicodeToByte(cp)) |raw_b| {
                    try out.append(allocator, raw_b);
                } else {
                    try out.appendSlice(allocator, tok[i .. i + seq_len]);
                }
                i += seq_len;
            }
        }

        return try out.toOwnedSlice(allocator);
    }

    /// Formats chat messages into a prompt using the tokenizer's native chat template:
    /// 1. Inkling-2 (`<|message_user|>` / `<|message_assistant|>`)
    /// 2. ChatML (`<|im_start|>` / `<|im_end|>`)
    /// 3. Llama-3 (`<|start_header_id|>` / `<|end_header_id|>` / `<|eot_id|>`)
    /// 4. Plain `User: ...\nAssistant: ` fallback
    pub fn formatChatMessages(self: *const BpeTokenizer, allocator: std.mem.Allocator, messages: []const ChatMessage) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .{};
        errdefer out.deinit(allocator);

        const has_inkling = (self.token_to_id.get("<|message_user|>") != null) and
            (self.token_to_id.get("<|message_assistant|>") != null);
        const has_chatml = (self.token_to_id.get("<|im_start|>") != null) and
            (self.token_to_id.get("<|im_end|>") != null);
        const has_llama3 = (self.token_to_id.get("<|start_header_id|>") != null) and
            (self.token_to_id.get("<|end_header_id|>") != null) and
            (self.token_to_id.get("<|eot_id|>") != null);

        if (has_inkling) {
            const has_sys = self.token_to_id.get("<|message_system|>") != null;
            const has_alt_sys = self.token_to_id.get("<|system|>") != null;
            const end_tok: []const u8 = if (self.token_to_id.get("<|message_end|>") != null)
                "<|message_end|>"
            else if (self.token_to_id.get("<|end_of_turn|>") != null)
                "<|end_of_turn|>"
            else
                "\n";

            for (messages) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    if (has_sys) {
                        try out.appendSlice(allocator, "<|message_system|>");
                    } else if (has_alt_sys) {
                        try out.appendSlice(allocator, "<|system|>");
                    } else {
                        // Preserve system role distinctly when no dedicated system marker exists.
                        try out.appendSlice(allocator, "System: ");
                    }
                } else if (std.mem.eql(u8, msg.role, "assistant")) {
                    try out.appendSlice(allocator, "<|message_assistant|>");
                } else if (std.mem.eql(u8, msg.role, "user")) {
                    try out.appendSlice(allocator, "<|message_user|>");
                } else {
                    try out.appendSlice(allocator, msg.role);
                    try out.appendSlice(allocator, ": ");
                }
                try out.appendSlice(allocator, msg.content);
                try out.appendSlice(allocator, end_tok);
            }
            try out.appendSlice(allocator, "<|message_assistant|>");
        } else if (has_chatml) {
            for (messages) |msg| {
                try out.appendSlice(allocator, "<|im_start|>");
                try out.appendSlice(allocator, msg.role);
                try out.append(allocator, '\n');
                try out.appendSlice(allocator, msg.content);
                try out.appendSlice(allocator, "<|im_end|>\n");
            }
            try out.appendSlice(allocator, "<|im_start|>assistant\n");
        } else if (has_llama3) {
            if (self.token_to_id.get("<|begin_of_text|>") != null) {
                try out.appendSlice(allocator, "<|begin_of_text|>");
            }
            for (messages) |msg| {
                try out.appendSlice(allocator, "<|start_header_id|>");
                try out.appendSlice(allocator, msg.role);
                try out.appendSlice(allocator, "<|end_header_id|>\n\n");
                try out.appendSlice(allocator, msg.content);
                try out.appendSlice(allocator, "<|eot_id|>");
            }
            try out.appendSlice(allocator, "<|start_header_id|>assistant<|end_header_id|>\n\n");
        } else {
            for (messages) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    try out.appendSlice(allocator, "System: ");
                } else if (std.mem.eql(u8, msg.role, "assistant")) {
                    try out.appendSlice(allocator, "Assistant: ");
                } else if (std.mem.eql(u8, msg.role, "user")) {
                    try out.appendSlice(allocator, "User: ");
                } else {
                    try out.appendSlice(allocator, msg.role);
                    try out.appendSlice(allocator, ": ");
                }
                try out.appendSlice(allocator, msg.content);
                try out.append(allocator, '\n');
            }
            try out.appendSlice(allocator, "Assistant: ");
        }

        return try out.toOwnedSlice(allocator);
    }

    // -----------------------------------------------------------------------
    // Internal encoding helpers
    // -----------------------------------------------------------------------

    fn findNextAddedCandidate(self: *const BpeTokenizer, text: []const u8, start: usize) ?usize {
        if (self.added_unique_first_bytes.len == 1) {
            return std.mem.indexOfScalarPos(u8, text, start, self.added_unique_first_bytes[0]);
        }
        var p = start;
        while (p < text.len) : (p += 1) {
            if (self.added_first_byte[text[p]]) return p;
        }
        return null;
    }

    const AddedMatch = struct {
        id: u32,
        lstrip_start: usize,
        rstrip_end: usize,
    };

    fn matchAddedAt(self: *const BpeTokenizer, text: []const u8, pos: usize, parse_special: bool) ?AddedMatch {
        const rest = text[pos..];
        for (self.added_tokens) |at| {
            if (at.special and !parse_special) continue;
            if (at.content.len == 0 or at.content.len > rest.len) continue;
            if (at.content[0] != rest[0]) continue;
            if (!std.mem.eql(u8, rest[0..at.content.len], at.content)) continue;

            if (at.single_word) {
                if (pos > 0 and isWordChar(decodePrevChar(text, pos))) continue;
                const end = pos + at.content.len;
                if (end < text.len and isWordChar(decodeChar(text, end))) continue;
            }

            var ls = pos;
            if (at.lstrip) {
                while (ls > 0) {
                    const prev = decodePrevChar(text, ls);
                    if (!prev.is_ws) break;
                    ls -= prev.byte_len;
                }
            }
            var re = pos + at.content.len;
            if (at.rstrip) {
                while (re < text.len) {
                    const next = decodeChar(text, re);
                    if (!next.is_ws) break;
                    re += next.byte_len;
                }
            }
            return .{ .id = at.id, .lstrip_start = ls, .rstrip_end = re };
        }
        return null;
    }

    fn encodePlainSegment(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        raw_seg: []const u8,
        at_start_of_text: bool,
        prefix_buf: *std.ArrayListUnmanaged(u8),
        syms: *std.ArrayListUnmanaged(u32),
        out: *std.ArrayListUnmanaged(u32),
    ) !void {
        if (raw_seg.len == 0) return;

        var seg = raw_seg;
        if (self.add_prefix_space and at_start_of_text and raw_seg[0] != ' ') {
            prefix_buf.clearRetainingCapacity();
            try prefix_buf.ensureUnusedCapacity(allocator, raw_seg.len + 1);
            prefix_buf.appendAssumeCapacity(' ');
            prefix_buf.appendSliceAssumeCapacity(raw_seg);
            seg = prefix_buf.items;
        }

        var pos: usize = 0;
        while (pos < seg.len) {
            const end = switch (self.pre_tok_mode) {
                .o200k_base => nextPreTokenO200k(seg, pos),
                .cl100k_base => nextPreTokenCl100k(seg, pos),
                .gpt2 => nextPreTokenGpt2(seg, pos),
                .none => seg.len,
            };
            try self.encodeChunk(allocator, seg[pos..end], syms, out);
            pos = end;
        }
    }

    fn encodeChunk(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        syms: *std.ArrayListUnmanaged(u32),
        out: *std.ArrayListUnmanaged(u32),
    ) !void {
        if (chunk.len == 0) return;

        syms.clearRetainingCapacity();
        try syms.ensureTotalCapacity(allocator, chunk.len);

        if (self.use_byte_level) {
            for (chunk) |b| {
                if (self.has_byte_token[b]) {
                    syms.appendAssumeCapacity(self.byte_to_token_id[b]);
                } else {
                    return error.MissingByteToken;
                }
            }
        } else {
            var i: usize = 0;
            while (i < chunk.len) {
                const seq_len = std.unicode.utf8ByteSequenceLength(chunk[i]) catch 1;
                const take = @min(seq_len, chunk.len - i);
                if (self.token_to_id.get(chunk[i .. i + take])) |tid| {
                    syms.appendAssumeCapacity(tid);
                    i += take;
                } else if (self.has_byte_token[chunk[i]]) {
                    syms.appendAssumeCapacity(self.byte_to_token_id[chunk[i]]);
                    i += 1;
                } else {
                    return error.MissingByteToken;
                }
            }
        }

        if (syms.items.len <= 1) {
            try out.appendSlice(allocator, syms.items);
            return;
        }

        if (syms.items.len <= PAIR_HEAP_THRESHOLD) {
            try self.bpeMergeInPlace(syms.items, out, allocator);
        } else {
            try self.bpeMergeHeap(allocator, syms.items, out);
        }
    }

    fn bpeMergeInPlace(
        self: *const BpeTokenizer,
        syms: []u32,
        out: *std.ArrayListUnmanaged(u32),
        allocator: std.mem.Allocator,
    ) !void {
        var n = syms.len;
        while (n >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: usize = 0;
            var best_merged: u32 = 0;
            var found = false;

            var i: usize = 0;
            while (i + 1 < n) : (i += 1) {
                if (self.merges.get(pairKey(syms[i], syms[i + 1]))) |entry| {
                    if (!found or entry.rank < best_rank) {
                        found = true;
                        best_rank = entry.rank;
                        best_idx = i;
                        best_merged = entry.merged_id;
                    }
                }
            }
            if (!found) break;

            syms[best_idx] = best_merged;
            std.mem.copyForwards(u32, syms[best_idx + 1 .. n - 1], syms[best_idx + 2 .. n]);
            n -= 1;
        }
        try out.appendSlice(allocator, syms[0..n]);
    }

    const HeapNode = struct {
        rank: u32,
        left: usize,
        right: usize,
        pair_key: u64,
        merged_id: u32,
    };

    fn heapOrder(_: void, a: HeapNode, b: HeapNode) std.math.Order {
        const ro = std.math.order(a.rank, b.rank);
        if (ro != .eq) return ro;
        return std.math.order(a.left, b.left);
    }

    fn bpeMergeHeap(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        initial: []const u32,
        out: *std.ArrayListUnmanaged(u32),
    ) !void {
        const n = initial.len;
        const NONE: usize = std.math.maxInt(usize);

        const toks = try allocator.alloc(u32, n);
        defer allocator.free(toks);
        @memcpy(toks, initial);

        const prev = try allocator.alloc(usize, n);
        defer allocator.free(prev);
        const next = try allocator.alloc(usize, n);
        defer allocator.free(next);
        const alive = try allocator.alloc(bool, n);
        defer allocator.free(alive);

        var i: usize = 0;
        while (i < n) : (i += 1) {
            prev[i] = if (i == 0) NONE else i - 1;
            next[i] = if (i + 1 == n) NONE else i + 1;
            alive[i] = true;
        }

        var pq = std.PriorityQueue(HeapNode, void, heapOrder).init(allocator, {});
        defer pq.deinit();

        i = 0;
        while (i + 1 < n) : (i += 1) {
            const k = pairKey(toks[i], toks[i + 1]);
            if (self.merges.get(k)) |entry| {
                try pq.add(.{
                    .rank = entry.rank,
                    .left = i,
                    .right = i + 1,
                    .pair_key = k,
                    .merged_id = entry.merged_id,
                });
            }
        }

        while (pq.removeOrNull()) |top| {
            if (!alive[top.left] or !alive[top.right]) continue;
            if (next[top.left] != top.right) continue;
            if (pairKey(toks[top.left], toks[top.right]) != top.pair_key) continue;

            toks[top.left] = top.merged_id;
            alive[top.right] = false;
            const rr = next[top.right];
            next[top.left] = rr;
            if (rr != NONE) prev[rr] = top.left;

            const ll = prev[top.left];
            if (ll != NONE) {
                const lk = pairKey(toks[ll], toks[top.left]);
                if (self.merges.get(lk)) |entry| {
                    try pq.add(.{
                        .rank = entry.rank,
                        .left = ll,
                        .right = top.left,
                        .pair_key = lk,
                        .merged_id = entry.merged_id,
                    });
                }
            }
            if (rr != NONE) {
                const rk = pairKey(toks[top.left], toks[rr]);
                if (self.merges.get(rk)) |entry| {
                    try pq.add(.{
                        .rank = entry.rank,
                        .left = top.left,
                        .right = rr,
                        .pair_key = rk,
                        .merged_id = entry.merged_id,
                    });
                }
            }
        }

        var cur: usize = 0;
        while (cur != NONE) : (cur = next[cur]) {
            if (alive[cur]) try out.append(allocator, toks[cur]);
        }
    }
};

// ---------------------------------------------------------------------------
// JSON section parsers
// ---------------------------------------------------------------------------

fn insertMergeIfValid(
    aa: std.mem.Allocator,
    token_to_id: *const std.StringHashMapUnmanaged(u32),
    merges: *MergeMap,
    merged_buf: *std.ArrayListUnmanaged(u8),
    scratch_alloc: std.mem.Allocator,
    left: []const u8,
    right: []const u8,
    rank: u32,
) !void {
    const left_id = token_to_id.get(left) orelse return;
    const right_id = token_to_id.get(right) orelse return;

    merged_buf.clearRetainingCapacity();
    try merged_buf.ensureUnusedCapacity(scratch_alloc, left.len + right.len);
    merged_buf.appendSliceAssumeCapacity(left);
    merged_buf.appendSliceAssumeCapacity(right);

    const merged_id = token_to_id.get(merged_buf.items) orelse return;
    const gop = try merges.getOrPut(aa, pairKey(left_id, right_id));
    if (!gop.found_existing) {
        gop.value_ptr.* = .{ .rank = rank, .merged_id = merged_id };
    }
}

fn parseModelSection(
    cur: *JsonCursor,
    scratch_alloc: std.mem.Allocator,
    aa: std.mem.Allocator,
    token_to_id: *std.StringHashMapUnmanaged(u32),
    merges: *MergeMap,
    raw_merges_temp: *std.ArrayListUnmanaged(RawMerge),
    scratch_a: *std.ArrayListUnmanaged(u8),
    scratch_b: *std.ArrayListUnmanaged(u8),
    merged_buf: *std.ArrayListUnmanaged(u8),
    max_id: *usize,
    has_any_id: *bool,
    vocab_seen: *bool,
    model_type_ok: *bool,
) !void {
    try cur.expectByte('{');
    if ((try cur.peek()) == '}') {
        cur.pos += 1;
        return;
    }

    while (true) {
        const key = try cur.parseStringRef(scratch_a, scratch_alloc);
        try cur.expectByte(':');

        if (std.mem.eql(u8, key, "type")) {
            const tname = try cur.parseStringRef(scratch_a, scratch_alloc);
            if (!std.mem.eql(u8, tname, "BPE")) {
                model_type_ok.* = false;
            }
        } else if (std.mem.eql(u8, key, "vocab")) {
            vocab_seen.* = true;
            try cur.expectByte('{');
            if ((try cur.peek()) != '}') {
                while (true) {
                    const tok_owned = try cur.parseStringOwned(aa, scratch_a, scratch_alloc);
                    try cur.expectByte(':');
                    const id = try cur.parseU32();
                    if (id > MAX_VOCAB_ID) return error.InvalidTokenizerJson;
                    try token_to_id.put(aa, tok_owned, id);
                    if (!has_any_id.* or id > max_id.*) {
                        max_id.* = id;
                        has_any_id.* = true;
                    }
                    const sep = try cur.peek();
                    if (sep == ',') {
                        cur.pos += 1;
                    } else if (sep == '}') {
                        cur.pos += 1;
                        break;
                    } else return error.InvalidTokenizerJson;
                }
            } else {
                cur.pos += 1;
            }
        } else if (std.mem.eql(u8, key, "merges")) {
            try cur.expectByte('[');
            var rank: u32 = 0;
            if ((try cur.peek()) != ']') {
                while (true) {
                    const ch = try cur.peek();
                    var left: []const u8 = undefined;
                    var right: []const u8 = undefined;
                    if (ch == '[') {
                        // HF v0.20+ array-of-2-strings format: ["a", "b"]
                        cur.pos += 1;
                        left = try cur.parseStringRef(scratch_a, scratch_alloc);
                        try cur.expectByte(',');
                        right = try cur.parseStringRef(scratch_b, scratch_alloc);
                        try cur.expectByte(']');
                    } else if (ch == '"') {
                        // Legacy space-separated string format: "a b"
                        const pair_str = try cur.parseStringRef(scratch_a, scratch_alloc);
                        const sp = std.mem.indexOfScalar(u8, pair_str, ' ') orelse return error.InvalidTokenizerJson;
                        left = pair_str[0..sp];
                        right = pair_str[sp + 1 ..];
                    } else {
                        return error.InvalidTokenizerJson;
                    }

                    if (vocab_seen.*) {
                        try insertMergeIfValid(aa, token_to_id, merges, merged_buf, scratch_alloc, left, right, rank);
                    } else {
                        try raw_merges_temp.append(scratch_alloc, .{
                            .left = try aa.dupe(u8, left),
                            .right = try aa.dupe(u8, right),
                            .rank = rank,
                        });
                    }
                    rank += 1;

                    const sep = try cur.peek();
                    if (sep == ',') {
                        cur.pos += 1;
                    } else if (sep == ']') {
                        cur.pos += 1;
                        break;
                    } else return error.InvalidTokenizerJson;
                }
            } else {
                cur.pos += 1;
            }
        } else {
            try cur.skipValue();
        }

        const sep = try cur.peek();
        if (sep == ',') {
            cur.pos += 1;
        } else if (sep == '}') {
            cur.pos += 1;
            break;
        } else return error.InvalidTokenizerJson;
    }
}

fn parseAddedTokensSection(
    cur: *JsonCursor,
    scratch_alloc: std.mem.Allocator,
    aa: std.mem.Allocator,
    added_list: *std.ArrayListUnmanaged(AddedToken),
    scratch_a: *std.ArrayListUnmanaged(u8),
    max_id: *usize,
    has_any_id: *bool,
) !void {
    if ((try cur.peek()) == 'n') {
        try cur.skipValue();
        return;
    }
    try cur.expectByte('[');
    if ((try cur.peek()) == ']') {
        cur.pos += 1;
        return;
    }
    while (true) {
        try cur.expectByte('{');
        var at = AddedToken{ .id = 0, .content = "" };
        var saw_id = false;
        var saw_content = false;
        if ((try cur.peek()) != '}') {
            while (true) {
                const key = try cur.parseStringRef(scratch_a, scratch_alloc);
                try cur.expectByte(':');
                if (std.mem.eql(u8, key, "id")) {
                    at.id = try cur.parseU32();
                    if (at.id > MAX_VOCAB_ID) return error.InvalidTokenizerJson;
                    saw_id = true;
                } else if (std.mem.eql(u8, key, "content")) {
                    at.content = try cur.parseStringOwned(aa, scratch_a, scratch_alloc);
                    saw_content = true;
                } else if (std.mem.eql(u8, key, "special")) {
                    at.special = try cur.parseBool();
                } else if (std.mem.eql(u8, key, "single_word")) {
                    at.single_word = try cur.parseBool();
                } else if (std.mem.eql(u8, key, "lstrip")) {
                    at.lstrip = try cur.parseBool();
                } else if (std.mem.eql(u8, key, "rstrip")) {
                    at.rstrip = try cur.parseBool();
                } else {
                    try cur.skipValue();
                }

                const sep = try cur.peek();
                if (sep == ',') {
                    cur.pos += 1;
                } else if (sep == '}') {
                    cur.pos += 1;
                    break;
                } else return error.InvalidTokenizerJson;
            }
        } else {
            cur.pos += 1;
        }

        if (saw_id and saw_content) {
            try added_list.append(aa, at);
            if (!has_any_id.* or at.id > max_id.*) {
                max_id.* = at.id;
                has_any_id.* = true;
            }
        }

        const sep = try cur.peek();
        if (sep == ',') {
            cur.pos += 1;
        } else if (sep == ']') {
            cur.pos += 1;
            break;
        } else return error.InvalidTokenizerJson;
    }
}

fn parsePreTokenizerSection(
    cur: *JsonCursor,
    scratch_alloc: std.mem.Allocator,
    scratch_a: *std.ArrayListUnmanaged(u8),
    saw_byte_level: *bool,
    add_prefix_space: *bool,
    byte_level_use_regex: *bool,
    saw_split_regex: *bool,
    pre_tok_mode: *PreTokenizerMode,
) anyerror!void {
    const first = try cur.peek();
    if (first == 'n') {
        try cur.skipValue();
        return;
    }
    try cur.expectByte('{');
    if ((try cur.peek()) == '}') {
        cur.pos += 1;
        return;
    }

    var is_byte_level = false;
    var is_split = false;
    var local_add_prefix = false;
    var local_use_regex = true;
    var detected_mode: ?PreTokenizerMode = null;

    while (true) {
        const key = try cur.parseStringRef(scratch_a, scratch_alloc);
        try cur.expectByte(':');
        if (std.mem.eql(u8, key, "type")) {
            const tname = try cur.parseStringRef(scratch_a, scratch_alloc);
            if (std.mem.eql(u8, tname, "ByteLevel")) {
                is_byte_level = true;
            } else if (std.mem.eql(u8, tname, "Split")) {
                is_split = true;
            }
        } else if (std.mem.eql(u8, key, "add_prefix_space")) {
            local_add_prefix = try cur.parseBool();
        } else if (std.mem.eql(u8, key, "use_regex")) {
            local_use_regex = try cur.parseBool();
        } else if (std.mem.eql(u8, key, "pattern")) {
            if ((try cur.peek()) == '{') {
                cur.pos += 1;
                if ((try cur.peek()) != '}') {
                    while (true) {
                        const pk = try cur.parseStringRef(scratch_a, scratch_alloc);
                        try cur.expectByte(':');
                        if (std.mem.eql(u8, pk, "Regex")) {
                            const regex = try cur.parseStringRef(scratch_a, scratch_alloc);
                            detected_mode = classifySplitRegex(regex);
                        } else {
                            try cur.skipValue();
                        }
                        const psep = try cur.peek();
                        if (psep == ',') {
                            cur.pos += 1;
                        } else if (psep == '}') {
                            cur.pos += 1;
                            break;
                        } else return error.InvalidTokenizerJson;
                    }
                } else {
                    cur.pos += 1;
                }
            } else {
                try cur.skipValue();
            }
        } else if (std.mem.eql(u8, key, "pretokenizers")) {
            try cur.expectByte('[');
            if ((try cur.peek()) != ']') {
                while (true) {
                    try parsePreTokenizerSection(
                        cur,
                        scratch_alloc,
                        scratch_a,
                        saw_byte_level,
                        add_prefix_space,
                        byte_level_use_regex,
                        saw_split_regex,
                        pre_tok_mode,
                    );
                    const asep = try cur.peek();
                    if (asep == ',') {
                        cur.pos += 1;
                    } else if (asep == ']') {
                        cur.pos += 1;
                        break;
                    } else return error.InvalidTokenizerJson;
                }
            } else {
                cur.pos += 1;
            }
        } else {
            try cur.skipValue();
        }

        const sep = try cur.peek();
        if (sep == ',') {
            cur.pos += 1;
        } else if (sep == '}') {
            cur.pos += 1;
            break;
        } else return error.InvalidTokenizerJson;
    }

    if (is_byte_level) {
        saw_byte_level.* = true;
        add_prefix_space.* = local_add_prefix;
        byte_level_use_regex.* = local_use_regex;
    }
    if (is_split) {
        if (detected_mode) |m| {
            saw_split_regex.* = true;
            pre_tok_mode.* = m;
        }
    }
}

fn classifySplitRegex(regex: []const u8) PreTokenizerMode {
    if (std.mem.indexOf(u8, regex, "\\p{Lu}") != null and std.mem.indexOf(u8, regex, "\\p{Lt}") != null) {
        return .o200k_base;
    }
    if (std.mem.indexOf(u8, regex, "\\p{L}+") != null and std.mem.indexOf(u8, regex, "\\p{N}{1,3}") != null) {
        return .cl100k_base;
    }
    if (std.mem.indexOf(u8, regex, "'s|'t|'re|'ve|'m|'ll|'d") != null) {
        return .gpt2;
    }
    return .o200k_base;
}

fn parseDecoderSection(
    cur: *JsonCursor,
    scratch_alloc: std.mem.Allocator,
    scratch_a: *std.ArrayListUnmanaged(u8),
    saw_byte_level: *bool,
) anyerror!void {
    if ((try cur.peek()) == 'n') {
        try cur.skipValue();
        return;
    }
    try cur.expectByte('{');
    if ((try cur.peek()) == '}') {
        cur.pos += 1;
        return;
    }
    while (true) {
        const key = try cur.parseStringRef(scratch_a, scratch_alloc);
        try cur.expectByte(':');
        if (std.mem.eql(u8, key, "type")) {
            const tname = try cur.parseStringRef(scratch_a, scratch_alloc);
            if (std.mem.eql(u8, tname, "ByteLevel")) saw_byte_level.* = true;
        } else if (std.mem.eql(u8, key, "decoders")) {
            try cur.expectByte('[');
            if ((try cur.peek()) != ']') {
                while (true) {
                    try parseDecoderSection(cur, scratch_alloc, scratch_a, saw_byte_level);
                    const asep = try cur.peek();
                    if (asep == ',') {
                        cur.pos += 1;
                    } else if (asep == ']') {
                        cur.pos += 1;
                        break;
                    } else return error.InvalidTokenizerJson;
                }
            } else {
                cur.pos += 1;
            }
        } else {
            try cur.skipValue();
        }
        const sep = try cur.peek();
        if (sep == ',') {
            cur.pos += 1;
        } else if (sep == '}') {
            cur.pos += 1;
            break;
        } else return error.InvalidTokenizerJson;
    }
}

/// Validates the HuggingFace `normalizer` field at load time.
/// Allows `null`, empty/no-op `Sequence`, and ByteLevel-safe no-op normalizers;
/// rejects unsupported mutating normalizers (e.g. `Lowercase`, `NFKC`, `Replace`, `NFC`, etc.)
/// so callers never experience silent preprocessing drift.
fn parseNormalizerSection(
    cur: *JsonCursor,
    scratch_alloc: std.mem.Allocator,
    scratch_a: *std.ArrayListUnmanaged(u8),
) anyerror!void {
    if ((try cur.peek()) == 'n') {
        try cur.skipValue();
        return;
    }
    try cur.expectByte('{');
    if ((try cur.peek()) == '}') {
        return error.UnsupportedNormalizer;
    }

    var saw_type = false;
    var is_sequence = false;
    var is_noop_type = false;
    while (true) {
        const key = try cur.parseStringRef(scratch_a, scratch_alloc);
        try cur.expectByte(':');
        if (std.mem.eql(u8, key, "type")) {
            const tname = try cur.parseStringRef(scratch_a, scratch_alloc);
            saw_type = true;
            if (std.mem.eql(u8, tname, "Sequence")) {
                is_sequence = true;
            } else if (std.mem.eql(u8, tname, "ByteLevel") or std.mem.eql(u8, tname, "Noop")) {
                is_noop_type = true;
            } else {
                return error.UnsupportedNormalizer;
            }
        } else if (std.mem.eql(u8, key, "normalizers")) {
            const nch = try cur.peek();
            if (nch == 'n') {
                try cur.skipValue();
            } else {
                try cur.expectByte('[');
                if ((try cur.peek()) != ']') {
                    while (true) {
                        try parseNormalizerSection(cur, scratch_alloc, scratch_a);
                        const asep = try cur.peek();
                        if (asep == ',') {
                            cur.pos += 1;
                        } else if (asep == ']') {
                            cur.pos += 1;
                            break;
                        } else return error.InvalidTokenizerJson;
                    }
                } else {
                    cur.pos += 1;
                }
            }
        } else {
            try cur.skipValue();
        }
        const sep = try cur.peek();
        if (sep == ',') {
            cur.pos += 1;
        } else if (sep == '}') {
            cur.pos += 1;
            break;
        } else return error.InvalidTokenizerJson;
    }
    if (!saw_type or (!is_sequence and !is_noop_type)) {
        return error.UnsupportedNormalizer;
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

fn appendAll256ByteVocabJson(out: *std.ArrayList(u8), extras: []const struct { tok: []const u8, id: u32 }) !void {
    const w = out.writer();
    var first = true;
    var b: usize = 0;
    while (b < 256) : (b += 1) {
        if (!first) try w.writeByte(',');
        first = false;
        try w.writeByte('"');
        const s = byteToUtf8Slice(@intCast(b));
        for (s) |c| {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                else => try w.writeByte(c),
            }
        }
        try w.print("\":{d}", .{b});
    }
    for (extras) |e| {
        try w.writeByte(',');
        try w.writeByte('"');
        for (e.tok) |c| {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                else => try w.writeByte(c),
            }
        }
        try w.print("\":{d}", .{e.id});
    }
}

test "byte level mapping matches GPT-2 spec exactly" {
    try std.testing.expectEqualStrings("!", byteToUtf8Slice('!'));
    try std.testing.expectEqualStrings("~", byteToUtf8Slice('~'));
    try std.testing.expectEqual(@as(?u8, 0), unicodeToByte(0x0100));
    try std.testing.expectEqual(@as(?u8, '\t'), unicodeToByte(0x0109));
    try std.testing.expectEqual(@as(?u8, '\n'), unicodeToByte(0x010A));
    try std.testing.expectEqual(@as(?u8, '\r'), unicodeToByte(0x010D));
    try std.testing.expectEqual(@as(?u8, ' '), unicodeToByte(0x0120));
    try std.testing.expectEqual(@as(?u8, 127), unicodeToByte(0x0121));
    try std.testing.expectEqual(@as(?u8, 160), unicodeToByte(0x0142));
    try std.testing.expectEqual(@as(?u8, 173), unicodeToByte(0x0143));
    try std.testing.expectEqual(@as(?u8, null), unicodeToByte(0x0144));

    // Verify full 256-entry bijection.
    var seen = [_]bool{false} ** 256;
    var b: usize = 0;
    while (b < 256) : (b += 1) {
        const s = byteToUtf8Slice(@intCast(b));
        const cp = try std.unicode.utf8Decode(s);
        const inv = unicodeToByte(cp).?;
        try std.testing.expectEqual(@as(u8, @intCast(b)), inv);
        try std.testing.expect(!seen[inv]);
        seen[inv] = true;
    }
}

test "array-pair merges (Inkling-2/o200k_base schema), special tokens, and roundtrip" {
    const alloc = std.testing.allocator;
    var json = std.ArrayList(u8).init(alloc);
    defer json.deinit();
    const w = json.writer();

    try w.writeAll(
        \\{"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
        \\{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
        \\"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
        \\"added_tokens":[
        \\{"id":262,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\{"id":263,"content":"<|message_user|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\{"id":264,"content":"<|message_assistant|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        \\],"model":{"type":"BPE","vocab":{
    );
    try appendAll256ByteVocabJson(&json, &.{
        .{ .tok = "de", .id = 256 },
        .{ .tok = "def", .id = 257 },
        .{ .tok = "\xc4\xa0f", .id = 258 },
        .{ .tok = "\xc4\xa0fo", .id = 259 },
        .{ .tok = "\xc4\xa0foo", .id = 260 },
        .{ .tok = "re", .id = 261 },
    });
    try w.writeAll(
        \\},"merges":[["d","e"],["de","f"],["\u0120","f"],["\u0120f","o"],["\u0120fo","o"],["r","e"]]}}
    );

    var tok = try BpeTokenizer.loadFromMemory(alloc, json.items);
    defer tok.deinit();

    try std.testing.expectEqual(@as(usize, 265), tok.vocabSize());
    try std.testing.expectEqual(@as(?u32, 262), tok.eosTokenId());
    try std.testing.expectEqual(PreTokenizerMode.o200k_base, tok.pre_tok_mode);

    // Exact o200k_base pre-tokenization checks.
    const pt_code = try tok.preTokenize(alloc, "def foo(x):\n    return x + 1");
    defer alloc.free(pt_code);
    const expected_code = [_][]const u8{ "def", " foo", "(x", "):\n", "   ", " return", " x", " +", " ", "1" };
    try std.testing.expectEqual(expected_code.len, pt_code.len);
    for (expected_code, pt_code) |exp, got| {
        try std.testing.expectEqualStrings(exp, got);
    }

    const pt_misc = try tok.preTokenize(alloc, "I'm don't 1234567 你好a  \n   🚀 ");
    defer alloc.free(pt_misc);
    const expected_misc = [_][]const u8{ "I'm", " don't", " ", "123", "456", "7", " 你好a", "  \n", "  ", " 🚀", " " };
    try std.testing.expectEqual(expected_misc.len, pt_misc.len);
    for (expected_misc, pt_misc) |exp, got| {
        try std.testing.expectEqualStrings(exp, got);
    }

    // Verify BPE merges fired as expected: "def" -> [257], " foo" -> [260].
    const ids_merged = try tok.encode(alloc, "def foo", true);
    defer alloc.free(ids_merged);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 257, 260 }, ids_merged);

    // Verify lossless round-trip across ASCII, code, UTF-8 emojis/Unicode, newlines, tabs, leading/trailing spaces.
    const samples = [_][]const u8{
        "  def foo(x):\n    return x + 1\t  ",
        "Hello, world! 🌍🚀🔥 Café 你好世界 日本語 한국어 1234567\r\n\r\n",
        "   leading and trailing   \n\t\r",
        "I'm sure WE'RE gonna love don't's punctuation///\n!",
        "a" ** 128, // exercises heap merge path (> PAIR_HEAP_THRESHOLD)
    };
    for (samples) |s| {
        const ids = try tok.encode(alloc, s, true);
        defer alloc.free(ids);
        const dec = try tok.decode(alloc, ids, false);
        defer alloc.free(dec);
        try std.testing.expectEqualStrings(s, dec);
    }

    // Special token splitting (parse_special = true vs false) and skip_special decode.
    const sp_text = "<|message_user|>def foo<|endoftext|><|message_assistant|>";
    const sp_ids = try tok.encode(alloc, sp_text, true);
    defer alloc.free(sp_ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 263, 257, 260, 262, 264 }, sp_ids);

    const sp_dec_keep = try tok.decode(alloc, sp_ids, false);
    defer alloc.free(sp_dec_keep);
    try std.testing.expectEqualStrings(sp_text, sp_dec_keep);

    const sp_dec_skip = try tok.decode(alloc, sp_ids, true);
    defer alloc.free(sp_dec_skip);
    try std.testing.expectEqualStrings("def foo", sp_dec_skip);

    const no_sp_ids = try tok.encode(alloc, "<|endoftext|>", false);
    defer alloc.free(no_sp_ids);
    try std.testing.expect(no_sp_ids.len > 1);
    const no_sp_dec = try tok.decode(alloc, no_sp_ids, false);
    defer alloc.free(no_sp_dec);
    try std.testing.expectEqualStrings("<|endoftext|>", no_sp_dec);

    // Chat formatting selects Inkling-2 template when <|message_user|> / <|message_assistant|> exist.
    const chat = try tok.formatChatMessages(alloc, &.{
        .{ .role = "user", .content = "def foo" },
    });
    defer alloc.free(chat);
    try std.testing.expectEqualStrings("<|message_user|>def foo\n<|message_assistant|>", chat);
}

test "legacy space-separated string merges and ChatML template and merges-before-vocab" {
    const alloc = std.testing.allocator;
    var json = std.ArrayList(u8).init(alloc);
    defer json.deinit();
    const w = json.writer();

    // Put merges BEFORE vocab to also test deferred merge resolution!
    try w.writeAll(
        \\{"added_tokens":[
        \\{"id":259,"content":"<|im_start|>","special":true},
        \\{"id":260,"content":"<|im_end|>","special":true}
        \\],"model":{"type":"BPE","merges":["a b","ab c"],"vocab":{
    );
    try appendAll256ByteVocabJson(&json, &.{
        .{ .tok = "ab", .id = 256 },
        .{ .tok = "abc", .id = 257 },
        .{ .tok = "bc", .id = 258 },
    });
    try w.writeAll("}}}");

    var tok = try BpeTokenizer.loadFromMemory(alloc, json.items);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 260), tok.eosTokenId());

    const ids = try tok.encode(alloc, "abc", true);
    defer alloc.free(ids);
    try std.testing.expectEqualSlices(u32, &[_]u32{257}, ids);

    const dec = try tok.decode(alloc, ids, false);
    defer alloc.free(dec);
    try std.testing.expectEqualStrings("abc", dec);

    const chat = try tok.formatChatMessages(alloc, &.{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Hi" },
    });
    defer alloc.free(chat);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        chat,
    );
}

test "multilingual Unicode categories, single_word non-ASCII boundaries, normalizer validation, and Inkling system role" {
    const alloc = std.testing.allocator;

    // 1. Build a ByteLevel o200k_base tokenizer with a single_word added token "cat" and Inkling markers (no <|message_system|>).
    var json = std.ArrayList(u8).init(alloc);
    defer json.deinit();
    const w = json.writer();
    try w.writeAll(
        \\{"normalizer":{"type":"Sequence","normalizers":[]},
        \\"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
        \\{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
        \\"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
        \\"added_tokens":[
        \\{"id":256,"content":"cat","single_word":true,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
        \\{"id":257,"content":"<|message_user|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\{"id":258,"content":"<|message_assistant|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        \\],"model":{"type":"BPE","vocab":{
    );
    try appendAll256ByteVocabJson(&json, &.{});
    try w.writeAll("},\"merges\":[]}}");

    var tok = try BpeTokenizer.loadFromMemory(alloc, json.items);
    defer tok.deinit();

    // Exact Unicode Lo/M/Lu/Ll handling: "aᛉa" (Runic U+16C9 Lo) stays ONE pre-token!
    {
        const pt = try tok.preTokenize(alloc, "a\u{16C9}a");
        defer alloc.free(pt);
        try std.testing.expectEqual(@as(usize, 1), pt.len);
        try std.testing.expectEqualStrings("a\u{16C9}a", pt[0]);
    }
    // Combining mark and less-common script letters stay attached to their word.
    {
        const pt = try tok.preTokenize(alloc, "e\u{0301} \u{13A0}\u{13A1} \u{00C9}cat cat\u{603B}");
        defer alloc.free(pt);
        try std.testing.expectEqual(@as(usize, 4), pt.len);
        try std.testing.expectEqualStrings("e\u{0301}", pt[0]);
        try std.testing.expectEqualStrings(" \u{13A0}\u{13A1}", pt[1]);
        try std.testing.expectEqualStrings(" \u{00C9}cat", pt[2]);
        try std.testing.expectEqualStrings(" cat\u{603B}", pt[3]);
    }
    // single_word boundary check across non-ASCII letters (Écat, cat总, aᛉcat must NOT emit id 256!).
    {
        const ids_ecat = try tok.encode(alloc, "\u{00C9}cat", true);
        defer alloc.free(ids_ecat);
        try std.testing.expect(std.mem.indexOfScalar(u32, ids_ecat, 256) == null);

        const ids_cat_cjk = try tok.encode(alloc, "cat\u{603B}", true);
        defer alloc.free(ids_cat_cjk);
        try std.testing.expect(std.mem.indexOfScalar(u32, ids_cat_cjk, 256) == null);

        const ids_standalone = try tok.encode(alloc, " cat!", true);
        defer alloc.free(ids_standalone);
        try std.testing.expect(std.mem.indexOfScalar(u32, ids_standalone, 256) != null);
        const dec_standalone = try tok.decode(alloc, ids_standalone, false);
        defer alloc.free(dec_standalone);
        try std.testing.expectEqualStrings(" cat!", dec_standalone);
    }

    // Inkling chat template preserves system role distinctly when <|message_system|> is absent.
    {
        const chat = try tok.formatChatMessages(alloc, &.{
            .{ .role = "system", .content = "Be concise." },
            .{ .role = "user", .content = "Hi" },
        });
        defer alloc.free(chat);
        try std.testing.expectEqualStrings("System: Be concise.\n<|message_user|>Hi\n<|message_assistant|>", chat);
    }

    // Unsupported normalizers fail explicitly at load time.
    const bad_normalizers = [_][]const u8{
        "{\"type\":\"Lowercase\"}",
        "{\"type\":\"NFKC\"}",
        "{\"type\":\"Replace\",\"pattern\":{\"String\":\"a\"},\"content\":\"b\"}",
        "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Lowercase\"}]}",
        "{}",
    };
    for (bad_normalizers) |norm_json| {
        var bad = std.ArrayList(u8).init(alloc);
        defer bad.deinit();
        try bad.writer().print("{{\"normalizer\":{s},\"model\":{{\"type\":\"BPE\",\"vocab\":{{", .{norm_json});
        try appendAll256ByteVocabJson(&bad, &.{});
        try bad.appendSlice("},\"merges\":[]}}");
        try std.testing.expectError(error.UnsupportedNormalizer, BpeTokenizer.loadFromMemory(alloc, bad.items));
    }

    // Inkling chat template uses <|message_system|> when present.
    {
        var sys_json = std.ArrayList(u8).init(alloc);
        defer sys_json.deinit();
        try sys_json.appendSlice(
            \\{"normalizer":{"type":"ByteLevel"},"added_tokens":[
            \\{"id":256,"content":"<|message_system|>","special":true},
            \\{"id":257,"content":"<|message_user|>","special":true},
            \\{"id":258,"content":"<|message_assistant|>","special":true},
            \\{"id":259,"content":"<|message_end|>","special":true}
            \\],"model":{"type":"BPE","vocab":{
        );
        try appendAll256ByteVocabJson(&sys_json, &.{});
        try sys_json.appendSlice("},\"merges\":[]}}");
        var sys_tok = try BpeTokenizer.loadFromMemory(alloc, sys_json.items);
        defer sys_tok.deinit();
        const chat = try sys_tok.formatChatMessages(alloc, &.{
            .{ .role = "system", .content = "Be concise." },
            .{ .role = "user", .content = "Hi" },
        });
        defer alloc.free(chat);
        try std.testing.expectEqualStrings(
            "<|message_system|>Be concise.<|message_end|><|message_user|>Hi<|message_end|><|message_assistant|>",
            chat,
        );
    }
}
