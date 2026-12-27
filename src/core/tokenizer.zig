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

fn isUnicodeWhitespace(cp: u21) bool {
    return switch (cp) {
        0x0085, 0x00A0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        0x2000...0x200A => true,
        else => false,
    };
}

fn isUnicodeMark(cp: u21) bool {
    return switch (cp) {
        0x0300...0x036F,
        0x0483...0x0489,
        0x0591...0x05BD,
        0x05BF,
        0x05C1...0x05C2,
        0x05C4...0x05C5,
        0x05C7,
        0x0610...0x061A,
        0x064B...0x065F,
        0x0670,
        0x06D6...0x06DC,
        0x06DF...0x06E4,
        0x06E7...0x06E8,
        0x06EA...0x06ED,
        0x0900...0x0903,
        0x093A...0x094F,
        0x0951...0x0957,
        0x0962...0x0963,
        0x0981...0x0983,
        0x09BC,
        0x09BE...0x09C4,
        0x09C7...0x09C8,
        0x09CB...0x09CD,
        0x09D7,
        0x09E2...0x09E3,
        0x0E31,
        0x0E34...0x0E3A,
        0x0E47...0x0E4E,
        0x1AB0...0x1AFF,
        0x1DC0...0x1DFF,
        0x20D0...0x20FF,
        0x302A...0x302F,
        0x3099...0x309A,
        0xFE00...0xFE0F,
        0xFE20...0xFE2F,
        0xE0100...0xE01EF,
        => true,
        else => false,
    };
}

fn isUnicodeNumber(cp: u21) bool {
    return switch (cp) {
        0x00B2...0x00B3,
        0x00B9,
        0x00BC...0x00BE,
        0x0660...0x0669,
        0x06F0...0x06F9,
        0x07C0...0x07C9,
        0x0966...0x096F,
        0x09E6...0x09EF,
        0x0A66...0x0A6F,
        0x0AE6...0x0AEF,
        0x0B66...0x0B6F,
        0x0BE6...0x0BEF,
        0x0C66...0x0C6F,
        0x0CE6...0x0CEF,
        0x0D66...0x0D6F,
        0x0E50...0x0E59,
        0x0ED0...0x0ED9,
        0x0F20...0x0F29,
        0x1040...0x1049,
        0x17E0...0x17E9,
        0x1810...0x1819,
        0x2070,
        0x2074...0x2079,
        0x2080...0x2089,
        0x2150...0x2182,
        0x2185...0x2189,
        0xFF10...0xFF19,
        => true,
        else => false,
    };
}

fn isUnicodeUpper(cp: u21) bool {
    if (cp >= 0x00C0 and cp <= 0x00D6) return true;
    if (cp >= 0x00D8 and cp <= 0x00DE) return true;
    if (cp >= 0x0100 and cp <= 0x012E and (cp & 1) == 0) return true;
    if (cp == 0x0130 or cp == 0x0132 or cp == 0x0134 or cp == 0x0136) return true;
    if (cp >= 0x0139 and cp <= 0x0147 and (cp & 1) == 1) return true;
    if (cp >= 0x014A and cp <= 0x0176 and (cp & 1) == 0) return true;
    if (cp == 0x0178 or cp == 0x0179 or cp == 0x017B or cp == 0x017D) return true;
    if (cp >= 0x0181 and cp <= 0x0182) return true;
    if (cp == 0x01C4 or cp == 0x01C5 or cp == 0x01C7 or cp == 0x01C8 or cp == 0x01CA or cp == 0x01CB or cp == 0x01F1 or cp == 0x01F2) return true;
    if (cp >= 0x01CD and cp <= 0x01DB and (cp & 1) == 1) return true;
    if (cp >= 0x01DE and cp <= 0x01EE and (cp & 1) == 0) return true;
    if (cp >= 0x01F8 and cp <= 0x021E and (cp & 1) == 0) return true;
    if (cp >= 0x0222 and cp <= 0x0232 and (cp & 1) == 0) return true;
    if (cp == 0x0386 or (cp >= 0x0388 and cp <= 0x038A) or cp == 0x038C or cp == 0x038E or cp == 0x038F) return true;
    if ((cp >= 0x0391 and cp <= 0x03A1) or (cp >= 0x03A3 and cp <= 0x03AB)) return true;
    if (cp >= 0x0400 and cp <= 0x042F) return true;
    if (cp >= 0x0460 and cp <= 0x0480 and (cp & 1) == 0) return true;
    if (cp >= 0x048A and cp <= 0x04BE and (cp & 1) == 0) return true;
    if (cp >= 0x04C1 and cp <= 0x04CD and (cp & 1) == 1) return true;
    if (cp >= 0x04D0 and cp <= 0x052E and (cp & 1) == 0) return true;
    if (cp >= 0x0531 and cp <= 0x0556) return true;
    if (cp >= 0x10A0 and cp <= 0x10C5) return true;
    if (cp >= 0x1E00 and cp <= 0x1E94 and (cp & 1) == 0) return true;
    if (cp >= 0x1EA0 and cp <= 0x1EFE and (cp & 1) == 0) return true;
    if (cp >= 0xFF21 and cp <= 0xFF3A) return true;
    return false;
}

fn isUnicodeLower(cp: u21) bool {
    if (cp >= 0x00DF and cp <= 0x00F6) return true;
    if (cp >= 0x00F8 and cp <= 0x00FF) return true;
    if (cp >= 0x0101 and cp <= 0x012F and (cp & 1) == 1) return true;
    if (cp == 0x0131 or cp == 0x0133 or cp == 0x0135 or cp == 0x0137 or cp == 0x0138) return true;
    if (cp >= 0x013A and cp <= 0x0148 and (cp & 1) == 0) return true;
    if (cp == 0x0149) return true;
    if (cp >= 0x014B and cp <= 0x0177 and (cp & 1) == 1) return true;
    if (cp == 0x017A or cp == 0x017C or cp == 0x017E or cp == 0x017F) return true;
    if (cp == 0x01C6 or cp == 0x01C9 or cp == 0x01CC or cp == 0x01F3) return true;
    if (cp >= 0x01CE and cp <= 0x01DC and (cp & 1) == 0) return true;
    if (cp >= 0x01DF and cp <= 0x01EF and (cp & 1) == 1) return true;
    if (cp >= 0x01F9 and cp <= 0x021F and (cp & 1) == 1) return true;
    if (cp >= 0x0223 and cp <= 0x0233 and (cp & 1) == 1) return true;
    if (cp >= 0x0250 and cp <= 0x0293) return true;
    if (cp == 0x0390 or (cp >= 0x03AC and cp <= 0x03CE)) return true;
    if (cp >= 0x0430 and cp <= 0x045F) return true;
    if (cp >= 0x0461 and cp <= 0x0481 and (cp & 1) == 1) return true;
    if (cp >= 0x048B and cp <= 0x04BF and (cp & 1) == 1) return true;
    if (cp >= 0x04C2 and cp <= 0x04CE and (cp & 1) == 0) return true;
    if (cp >= 0x04D1 and cp <= 0x052F and (cp & 1) == 1) return true;
    if (cp >= 0x0561 and cp <= 0x0587) return true;
    if (cp >= 0x1E01 and cp <= 0x1E95 and (cp & 1) == 1) return true;
    if (cp == 0x1E96 or cp == 0x1E97 or cp == 0x1E98 or cp == 0x1E99 or cp == 0x1E9A or cp == 0x1E9B or cp == 0x1E9F) return true;
    if (cp >= 0x1EA1 and cp <= 0x1EFF and (cp & 1) == 1) return true;
    if (cp >= 0xFF41 and cp <= 0xFF5A) return true;
    return false;
}

fn isUnicodeLmOrLo(cp: u21) bool {
    return switch (cp) {
        0x00AA,
        0x00BA,
        0x02B0...0x02C1,
        0x02C6...0x02D1,
        0x02E0...0x02E4,
        0x02EC,
        0x02EE,
        0x05D0...0x05EA,
        0x05EF...0x05F2,
        0x0620...0x064A,
        0x066E...0x066F,
        0x0671...0x06D3,
        0x06D5,
        0x06E5...0x06E6,
        0x06EE...0x06EF,
        0x06FA...0x06FC,
        0x06FF,
        0x0904...0x0939,
        0x093D,
        0x0950,
        0x0958...0x0961,
        0x0971...0x0980,
        0x0985...0x098C,
        0x098F...0x0990,
        0x0993...0x09A8,
        0x09AA...0x09B0,
        0x09B2,
        0x09B6...0x09B9,
        0x09BD,
        0x09CE,
        0x0E01...0x0E30,
        0x0E32...0x0E33,
        0x0E40...0x0E46,
        0x1100...0x11FF,
        0x3005...0x3006,
        0x3031...0x3035,
        0x3041...0x3096,
        0x309D...0x309F,
        0x30A1...0x30FA,
        0x30FC...0x30FF,
        0x3131...0x318E,
        0x3400...0x4DBF,
        0x4E00...0x9FFF,
        0xAC00...0xD7A3,
        0xF900...0xFAFF,
        0xFF66...0xFF9D,
        0x20000...0x2A6DF,
        0x2A700...0x2EBEF,
        0x30000...0x3134F,
        => true,
        else => false,
    };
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

inline fn isWordByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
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
            const end_tok: []const u8 = if (self.token_to_id.get("<|message_end|>") != null)
                "<|message_end|>"
            else if (self.token_to_id.get("<|end_of_turn|>") != null)
                "<|end_of_turn|>"
            else
                "\n";

            for (messages) |msg| {
                if (std.mem.eql(u8, msg.role, "system") and has_sys) {
                    try out.appendSlice(allocator, "<|message_system|>");
                } else if (std.mem.eql(u8, msg.role, "assistant")) {
                    try out.appendSlice(allocator, "<|message_assistant|>");
                } else if (std.mem.eql(u8, msg.role, "system")) {
                    try out.appendSlice(allocator, "<|message_user|>");
                } else {
                    try out.appendSlice(allocator, "<|message_user|>");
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
                if (pos > 0 and isWordByte(text[pos - 1])) continue;
                const end = pos + at.content.len;
                if (end < text.len and isWordByte(text[end])) continue;
            }

            var ls = pos;
            if (at.lstrip) {
                while (ls > 0 and isAsciiWs(text[ls - 1])) ls -= 1;
            }
            var re = pos + at.content.len;
            if (at.rstrip) {
                while (re < text.len and isAsciiWs(text[re])) re += 1;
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
