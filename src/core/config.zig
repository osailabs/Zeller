const std = @import("std");

pub const Precision = enum {
    bf16,
    fp8,
    blockfp4,
    mxfp4,
    nvfp4,

    pub fn isFp4(self: Precision) bool {
        return self == .blockfp4 or self == .mxfp4 or self == .nvfp4;
    }

    pub fn parse(s: []const u8) !Precision {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8")) return .fp8;
        if (std.mem.eql(u8, s, "blockfp4")) return .blockfp4;
        if (std.mem.eql(u8, s, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
        return error.UnknownPrecision;
    }
};

pub const ModelConfig = struct {
    name: []const u8,
    vocab_size: usize,
    d_model: usize,
    n_layers: usize,
    /// Number of looped passes over core layers [core_start .. core_end). 1 = standard Transformer.
    n_passes: usize = 1,
    core_start: usize = 0,
    core_end: usize = 0,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_ff: usize,
    /// Sparse Top-K MoE configuration (n_experts == 0 => standard dense MLP).
    n_experts: usize = 0,
    top_k: usize = 0,
    d_ff_exp: usize = 0,
    route_scale: f32 = 1.0,
    moe_use_sigmoid: bool = true,
    rms_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    logit_softcap: f32 = 30.0,
    use_soft_swiglu: bool = true,

    pub fn isMoe(self: ModelConfig) bool {
        return self.n_experts > 0 and self.top_k > 0 and self.d_ff_exp > 0;
    }

    pub fn kvDim(self: ModelConfig) usize {
        return self.n_kv_heads * self.head_dim;
    }

    pub fn qDim(self: ModelConfig) usize {
        return self.n_heads * self.head_dim;
    }

    pub fn effectiveLayers(self: ModelConfig) usize {
        if (self.n_passes <= 1 or self.core_end <= self.core_start) return self.n_layers;
        const core = self.core_end - self.core_start;
        return self.n_layers + (self.n_passes - 1) * core;
    }

    pub fn totalParams(self: ModelConfig) u64 {
        const d: u64 = @intCast(self.d_model);
        const v: u64 = @intCast(self.vocab_size);
        const qd: u64 = @intCast(self.qDim());
        const kvd: u64 = @intCast(self.kvDim());
        const l: u64 = @intCast(self.n_layers);

        const embed: u64 = v * d;
        const mlp_params: u64 = if (self.isMoe()) blk: {
            const e: u64 = @intCast(self.n_experts);
            const ffe: u64 = @intCast(self.d_ff_exp);
            break :blk e * d + e * d * (2 * ffe) + e * ffe * d;
        } else blk: {
            const ff: u64 = @intCast(self.d_ff);
            break :blk d * (2 * ff) + ff * d;
        };
        const per_layer: u64 = d + // attn_norm
            d * (qd + 2 * kvd) + // wqkv
            qd * d + // wo
            d + // mlp_norm
            mlp_params;
        const head: u64 = d + v * d; // final_norm + untied lm_head
        return embed + l * per_layer + head;
    }

    pub fn activeNonEmbedParams(self: ModelConfig) u64 {
        const d: u64 = @intCast(self.d_model);
        const v: u64 = @intCast(self.vocab_size);
        const qd: u64 = @intCast(self.qDim());
        const kvd: u64 = @intCast(self.kvDim());
        const l_eff: u64 = @intCast(self.effectiveLayers());

        const active_mlp: u64 = if (self.isMoe()) blk: {
            const e: u64 = @intCast(self.n_experts);
            const k: u64 = @intCast(self.top_k);
            const ffe: u64 = @intCast(self.d_ff_exp);
            break :blk e * d + k * (d * (2 * ffe) + ffe * d);
        } else blk: {
            const ff: u64 = @intCast(self.d_ff);
            break :blk d * (2 * ff) + ff * d;
        };
        const per_layer: u64 = d + d * (qd + 2 * kvd) + qd * d + d + active_mlp;
        return l_eff * per_layer + d + v * d;
    }

    /// Standard 6N + 12*L_eff*H*d_h*S training FLOPs per token (matches ReiShI physics exactly).
    pub fn trainFlopsPerToken(self: ModelConfig, seq_len: usize) f64 {
        const n_act: f64 = @floatFromInt(self.activeNonEmbedParams());
        const l_eff: f64 = @floatFromInt(self.effectiveLayers());
        const qd: f64 = @floatFromInt(self.qDim());
        const s: f64 = @floatFromInt(seq_len);
        return 6.0 * n_act + 12.0 * l_eff * qd * s;
    }

    pub fn fromPreset(name: []const u8) !ModelConfig {
        if (std.mem.eql(u8, name, "tiny_parity")) {
            return .{
                .name = "tiny_parity",
                .vocab_size = 1024,
                .d_model = 256,
                .n_layers = 4,
                .n_passes = 2,
                .core_start = 1,
                .core_end = 3,
                .n_heads = 4,
                .n_kv_heads = 2,
                .head_dim = 64,
                .d_ff = 512,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "rung0")) {
            return .{
                .name = "rung0",
                .vocab_size = 32768,
                .d_model = 768,
                .n_layers = 12,
                .n_passes = 2,
                .core_start = 3,
                .core_end = 9,
                .n_heads = 12,
                .n_kv_heads = 4,
                .head_dim = 64,
                .d_ff = 2048,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier350m")) {
            return .{
                .name = "frontier350m",
                .vocab_size = 65536,
                .d_model = 1024,
                .n_layers = 24,
                .n_passes = 1,
                .core_start = 0,
                .core_end = 0,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 64,
                .d_ff = 2816,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier350m_loop3")) {
            return .{
                .name = "frontier350m_loop3",
                .vocab_size = 65536,
                .d_model = 1024,
                .n_layers = 16,
                .n_passes = 3,
                .core_start = 4,
                .core_end = 12,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 64,
                .d_ff = 2816,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier1b")) {
            return .{
                .name = "frontier1b",
                .vocab_size = 65536,
                .d_model = 2048,
                .n_layers = 24,
                .n_passes = 1,
                .core_start = 0,
                .core_end = 0,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 128,
                .d_ff = 5632,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier1b_loop3")) {
            return .{
                .name = "frontier1b_loop3",
                .vocab_size = 65536,
                .d_model = 2048,
                .n_layers = 16,
                .n_passes = 3,
                .core_start = 4,
                .core_end = 12,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 128,
                .d_ff = 5632,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "tiny_moe_parity")) {
            return .{
                .name = "tiny_moe_parity",
                .vocab_size = 1024,
                .d_model = 256,
                .n_layers = 4,
                .n_passes = 2,
                .core_start = 1,
                .core_end = 3,
                .n_heads = 4,
                .n_kv_heads = 2,
                .head_dim = 64,
                .d_ff = 512,
                .n_experts = 8,
                .top_k = 2,
                .d_ff_exp = 256,
                .route_scale = 1.0,
                .moe_use_sigmoid = true,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier_moe_32e8")) {
            return .{
                .name = "frontier_moe_32e8",
                .vocab_size = 65536,
                .d_model = 1024,
                .n_layers = 16,
                .n_passes = 1,
                .core_start = 0,
                .core_end = 0,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 64,
                .d_ff = 2816,
                .n_experts = 32,
                .top_k = 8,
                .d_ff_exp = 512,
                .route_scale = 1.0,
                .moe_use_sigmoid = true,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        if (std.mem.eql(u8, name, "frontier_moe_32e8_loop3")) {
            return .{
                .name = "frontier_moe_32e8_loop3",
                .vocab_size = 65536,
                .d_model = 1024,
                .n_layers = 16,
                .n_passes = 3,
                .core_start = 4,
                .core_end = 12,
                .n_heads = 16,
                .n_kv_heads = 4,
                .head_dim = 64,
                .d_ff = 2816,
                .n_experts = 32,
                .top_k = 8,
                .d_ff_exp = 512,
                .route_scale = 1.0,
                .moe_use_sigmoid = true,
                .logit_softcap = 30.0,
                .use_soft_swiglu = true,
            };
        }
        return error.UnknownPreset;
    }
};

test "config effective layers and flop accounting" {
    const cfg = try ModelConfig.fromPreset("frontier350m_loop3");
    try std.testing.expectEqual(@as(usize, 32), cfg.effectiveLayers());
    try std.testing.expect(cfg.activeNonEmbedParams() > cfg.totalParams());
    try std.testing.expect(cfg.trainFlopsPerToken(1024) > 0.0);

    const moe_cfg = try ModelConfig.fromPreset("frontier_moe_32e8");
    try std.testing.expect(moe_cfg.isMoe());
    try std.testing.expect(moe_cfg.totalParams() > moe_cfg.activeNonEmbedParams());
    try std.testing.expectEqual(@as(usize, 32), moe_cfg.n_experts);
    try std.testing.expectEqual(@as(usize, 8), moe_cfg.top_k);

    try std.testing.expectEqual(Precision.bf16, try Precision.parse("bf16"));
    try std.testing.expectEqual(Precision.fp8, try Precision.parse("fp8"));
    try std.testing.expectEqual(Precision.blockfp4, try Precision.parse("blockfp4"));
    try std.testing.expectEqual(Precision.mxfp4, try Precision.parse("mxfp4"));
    try std.testing.expectEqual(Precision.nvfp4, try Precision.parse("nvfp4"));
    try std.testing.expect(!Precision.bf16.isFp4());
    try std.testing.expect(!Precision.fp8.isFp4());
    try std.testing.expect(Precision.blockfp4.isFp4());
    try std.testing.expect(Precision.mxfp4.isFp4());
    try std.testing.expect(Precision.nvfp4.isFp4());
}
