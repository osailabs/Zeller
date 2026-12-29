//! Zeller CLI — Zero-Python Zig + Native CUDA/cuBLASLt Trainer & Parity Harness.

const std = @import("std");
const build_opts = @import("build_options");
const cfg_mod = @import("core/config.zig");
const arch_spec_mod = @import("core/arch_spec.zig");
const tok_mod = @import("core/tokenizer.zig");
const http_mod = @import("serve/openai_http.zig");

const ModelConfig = cfg_mod.ModelConfig;
const Precision = cfg_mod.Precision;

fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn makeEngineHttpBackend(comptime EngineT: type, engine: *EngineT, model_id: []const u8) http_mod.Backend {
    const Adapter = struct {
        fn generate(ctx: *anyopaque, alloc: std.mem.Allocator, req: http_mod.GenerateRequest) anyerror!http_mod.GenerateResponse {
            const eng: *EngineT = @ptrCast(@alignCast(ctx));
            const b = eng.opts.batch;
            const p_len = req.prompt_tokens.len;
            if (p_len == 0) return error.InvalidPrompt;
            if (p_len >= eng.opts.max_seq) return error.SequenceExceedsMaxSeq;
            const avail = eng.opts.max_seq - p_len;
            const gen_len = @min(req.max_tokens, avail);
            const n_req = @max(@as(usize, 1), req.n);

            const batch_prompt = try alloc.alloc(u32, b * p_len);
            defer alloc.free(batch_prompt);
            for (0..b) |bi| {
                @memcpy(batch_prompt[bi * p_len .. (bi + 1) * p_len], req.prompt_tokens);
            }

            const choices = try alloc.alloc(http_mod.ChoiceResult, n_req);
            errdefer alloc.free(choices);

            const saved_temp = eng.opts.temperature;
            const saved_topk = eng.opts.top_k;
            const saved_topp = eng.opts.top_p;
            const saved_seed = eng.opts.rng_seed;
            const saved_stops = eng.opts.stop_token_ids;
            defer {
                eng.opts.temperature = saved_temp;
                eng.opts.top_k = saved_topk;
                eng.opts.top_p = saved_topp;
                eng.opts.rng_seed = saved_seed;
                eng.opts.stop_token_ids = saved_stops;
            }
            eng.opts.temperature = req.temperature;
            eng.opts.top_k = req.top_k;
            eng.opts.top_p = req.top_p;
            eng.opts.stop_token_ids = req.stop_token_ids;

            var produced: usize = 0;
            var chunk_idx: u64 = 0;
            var pre_ms_sum: f64 = 0.0;
            var dec_ms_sum: f64 = 0.0;
            var pre_tps_last: f64 = 0.0;
            var dec_tps_last: f64 = 0.0;

            while (produced < n_req) : (chunk_idx += 1) {
                eng.opts.rng_seed = req.seed +% chunk_idx *% 0x9e3779b97f4a7c15;
                const rep = try eng.generate(batch_prompt, p_len, gen_len);
                defer eng.allocator.free(rep.tokens);
                defer eng.allocator.free(rep.logprobs);
                pre_ms_sum += rep.prefill_ms;
                dec_ms_sum += rep.decode_ms;
                pre_tps_last = rep.prefill_tok_per_s;
                dec_tps_last = rep.decode_tok_per_s;

                const take = @min(b, n_req - produced);
                const actual_steps = rep.new_tokens;
                for (0..take) |lane| {
                    var valid_len: usize = actual_steps;
                    var hit_stop = false;
                    for (0..actual_steps) |t| {
                        const tid = rep.tokens[t * b + lane];
                        for (req.stop_token_ids) |sid| {
                            if (tid == sid) {
                                valid_len = t;
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                    const out_toks = try alloc.alloc(u32, valid_len);
                    const out_lps = try alloc.alloc(f32, valid_len);
                    for (0..valid_len) |t| {
                        out_toks[t] = rep.tokens[t * b + lane];
                        out_lps[t] = rep.logprobs[t * b + lane];
                    }
                    choices[produced] = .{
                        .tokens = out_toks,
                        .logprobs = out_lps,
                        .finish_reason = if (hit_stop) "stop" else "length",
                    };
                    produced += 1;
                }
            }

            return .{
                .choices = choices,
                .prefill_ms = pre_ms_sum,
                .decode_ms = dec_ms_sum,
                .prefill_tok_per_s = pre_tps_last,
                .decode_tok_per_s = dec_tps_last,
            };
        }
    };
    return .{
        .ctx = @ptrCast(engine),
        .model_id = model_id,
        .generateFn = Adapter.generate,
        .healthFn = null,
    };
}

fn peakTflopsForGpu(name: []const u8, precision: Precision) f64 {
    const is_fp8 = (precision == .fp8);
    const is_fp4 = precision.isFp4();
    if (std.mem.indexOf(u8, name, "B200") != null) return if (is_fp4) 9000.0 else if (is_fp8) 4500.0 else 2250.0;
    if (std.mem.indexOf(u8, name, "H200") != null or std.mem.indexOf(u8, name, "H100") != null) return if (is_fp8) 1979.0 else 989.0;
    if (std.mem.indexOf(u8, name, "RTX PRO 6000") != null) return if (is_fp4) 2016.0 else if (is_fp8) 1008.0 else 504.0;
    if (std.mem.indexOf(u8, name, "5090") != null) return if (is_fp4) 1676.0 else if (is_fp8) 838.0 else 419.0;
    if (std.mem.indexOf(u8, name, "5070") != null) return if (is_fp4) 492.0 else if (is_fp8) 246.0 else 123.0;
    return if (is_fp4) 2000.0 else if (is_fp8) 1000.0 else 500.0;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const stdout = std.io.getStdOut().writer();

    // Zero-GPU Utilities (`--dry-run-plan` and `--tokenize-test`)!
    // Works on ANY machine (including CPU-only builds without CUDA installed).
    {
        var pre_args = try std.process.argsWithAllocator(allocator);
        defer pre_args.deinit();
        _ = pre_args.next();
        var dry_run_plan = false;
        var dry_arch_spec: ?[]const u8 = null;
        var dry_batch: usize = 8;
        var dry_seq: usize = 1024;
        var dry_gpu_sku: []const u8 = "h200_sxm";
        var tok_test_path: ?[]const u8 = null;
        var tok_test_prompt: ?[]const u8 = null;
        var tok_test_jsonl: ?[]const u8 = null;
        while (pre_args.next()) |a| {
            if (std.mem.eql(u8, a, "--dry-run-plan")) {
                dry_run_plan = true;
            } else if (std.mem.eql(u8, a, "--arch-spec")) {
                dry_arch_spec = pre_args.next() orelse return error.MissingArgValue;
            } else if (std.mem.eql(u8, a, "--batch")) {
                dry_batch = try std.fmt.parseInt(usize, pre_args.next() orelse return error.MissingArgValue, 10);
            } else if (std.mem.eql(u8, a, "--seq")) {
                dry_seq = try std.fmt.parseInt(usize, pre_args.next() orelse return error.MissingArgValue, 10);
            } else if (std.mem.eql(u8, a, "--gpu-sku")) {
                dry_gpu_sku = pre_args.next() orelse return error.MissingArgValue;
            } else if (std.mem.eql(u8, a, "--tokenize-test")) {
                tok_test_path = pre_args.next() orelse return error.MissingArgValue;
            } else if (std.mem.eql(u8, a, "--prompt")) {
                tok_test_prompt = pre_args.next() orelse return error.MissingArgValue;
            } else if (std.mem.eql(u8, a, "--tokenize-jsonl")) {
                tok_test_jsonl = pre_args.next() orelse return error.MissingArgValue;
            }
        }
        if (dry_run_plan) {
            const sp_path = dry_arch_spec orelse return error.MissingArchSpec;
            var parsed = try arch_spec_mod.ArchSpec.loadFile(allocator, sp_path);
            defer parsed.deinit();
            const sku = try arch_spec_mod.GpuSku.parse(dry_gpu_sku);
            const report = try arch_spec_mod.analyzeRoofline(parsed.value, dry_batch, dry_seq, sku);
            try report.formatSummary(stdout);
            return;
        }
        if (tok_test_path) |tp| {
            var timer = try std.time.Timer.start();
            var tok = try tok_mod.BpeTokenizer.loadFile(allocator, tp);
            defer tok.deinit();
            const load_ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
            if (tok_test_jsonl) |jp| {
                const raw = if (std.mem.eql(u8, jp, "-"))
                    try std.io.getStdIn().readToEndAlloc(allocator, 64 * 1024 * 1024)
                else blk: {
                    const f = try std.fs.cwd().openFile(jp, .{});
                    defer f.close();
                    break :blk try f.readToEndAlloc(allocator, 64 * 1024 * 1024);
                };
                defer allocator.free(raw);
                try stdout.print("{{\"load_ms\":{d:.2},\"vocab_size\":{d},\"pre_tok\":\"{s}\",\"eos_id\":", .{
                    load_ms,
                    tok.vocabSize(),
                    @tagName(tok.pre_tok_mode),
                });
                if (tok.eosTokenId()) |eid| try stdout.print("{d}", .{eid}) else try stdout.writeAll("null");
                try stdout.writeAll(",\"results\":[");
                var it = std.mem.splitScalar(u8, raw, '\n');
                var first = true;
                while (it.next()) |line_raw| {
                    const line = std.mem.trim(u8, line_raw, " \r\t");
                    if (line.len == 0) continue;
                    const parsed_s = try std.json.parseFromSlice([]const u8, allocator, line, .{});
                    defer parsed_s.deinit();
                    const ids = try tok.encode(allocator, parsed_s.value, true);
                    defer allocator.free(ids);
                    const dec = try tok.decode(allocator, ids, false);
                    defer allocator.free(dec);
                    if (!first) try stdout.writeByte(',');
                    first = false;
                    try stdout.writeAll("{\"ids\":[");
                    for (ids, 0..) |id, idx| {
                        if (idx > 0) try stdout.writeByte(',');
                        try stdout.print("{d}", .{id});
                    }
                    try stdout.writeAll("],\"decoded\":");
                    try writeJsonEscaped(stdout, dec);
                    try stdout.writeByte('}');
                }
                try stdout.writeAll("]}\n");
                return;
            }
            const prompt_s = tok_test_prompt orelse "Hello, world!";
            const ids = try tok.encode(allocator, prompt_s, true);
            defer allocator.free(ids);
            const dec = try tok.decode(allocator, ids, false);
            defer allocator.free(dec);
            try stdout.print("{{\"load_ms\":{d:.2},\"vocab_size\":{d},\"pre_tok\":\"{s}\",\"eos_id\":", .{
                load_ms,
                tok.vocabSize(),
                @tagName(tok.pre_tok_mode),
            });
            if (tok.eosTokenId()) |eid| try stdout.print("{d}", .{eid}) else try stdout.writeAll("null");
            try stdout.writeAll(",\"ids\":[");
            for (ids, 0..) |id, idx| {
                if (idx > 0) try stdout.writeByte(',');
                try stdout.print("{d}", .{id});
            }
            try stdout.writeAll("],\"decoded\":");
            try writeJsonEscaped(stdout, dec);
            try stdout.writeAll("}\n");
            return;
        }
    }

    if (!build_opts.enable_cuda) {
        try stdout.print("Zeller built in CPU-only mode (run `zig build test`, `--dry-run-plan --arch-spec <json>`, or `bash scripts/build_cuda.sh` on a CUDA machine).\n", .{});
        return;
    }

    const hal = @import("hal/cuda.zig");
    const dist_hal = @import("hal/dist.zig");
    const tr = @import("model/transformer.zig");
    const ink2 = @import("model/inkling2.zig");
    const ink2_inf = @import("model/inkling2_infer.zig");
    const inf = @import("model/infer.zig");

    const env_dist = dist_hal.EnvDistConfig.fromEnv();
    var dist_rank: c_int = env_dist.rank;
    var dist_local_rank: c_int = env_dist.local_rank;
    var dist_world_size: c_int = env_dist.world_size;
    var dist_rendezvous: ?[]const u8 = if (env_dist.rendezvous_file) |rf| rf else null;
    var device_override: ?c_int = null;
    var enable_nvml: bool = true;

    var inkling2_dir: ?[]const u8 = null;
    var resume_dir: ?[]const u8 = null;
    var save_optim: bool = false;
    var use_rust_loader: bool = false;
    var grad_accum: usize = 4;
    var lr_graft: f32 = 1e-3;
    var wd: f32 = 0.01;
    var grad_clip: f32 = 1.0;
    var eval_only: bool = false;
    var rlvr_logp_in: ?[]const u8 = null;
    var rlvr_logp_out: ?[]const u8 = null;
    var rlvr_train_path: ?[]const u8 = null;
    var rlvr_epochs: usize = 1;
    var rlvr_kl_beta: f32 = 0.01;
    var rlvr_clip_low: f32 = 0.20;
    var rlvr_clip_high: f32 = 0.28;
    var rlvr_flag_set: bool = false;
    var token_weight_mode: ink2.TokenWeightMode = .unweighted;
    var token_weight_mode_set: bool = false;
    var goldilocks_floor: f32 = 0.25;
    var goldilocks_low_tau: f32 = 0.5;
    var goldilocks_high_tau: f32 = 8.0;
    var goldilocks_set: bool = false;
    var save_ckpt_dir: ?[]const u8 = null;
    var save_ckpt_dir_set: bool = false;
    var save_every: usize = 0;
    var save_every_set: bool = false;
    var save_acts_mode: ink2.SaveActsMode = .auto;
    var save_acts_set: bool = false;
    var use_fused_rpb: bool = true;
    var fused_rpb_set: bool = false;
    var resume_dir_set: bool = false;
    var save_optim_flag_set: bool = false;
    var use_rust_loader_flag_set: bool = false;
    var grad_accum_set: bool = false;
    var lr_graft_set: bool = false;
    var allow_random_weights: bool = false;

    var preset: []const u8 = "frontier350m";
    var arch_spec_path: ?[]const u8 = null;
    var batch: usize = 8;
    var seq: usize = 1024;
    var steps: usize = 30;
    var warmup: usize = 5;
    var precision: Precision = .bf16;
    var precision_set: bool = false;
    var mlp_act: tr.MlpAct = .swiglu;
    var sub1x_bwd: bool = false;
    var sub1x_alpha: f32 = 0.10;
    var bwd_prec: tr.BwdPrec = .default;
    var attn_dw_stride: usize = 1;
    var d_model_override: usize = 0;
    var n_layers_override: usize = 0;
    var n_heads_override: usize = 0;
    var n_kv_heads_override: usize = 0;
    var d_ff_override: usize = 0;
    var val_bpt: f64 = 0.0;
    var profile_split: bool = false;
    var fp4_rht: bool = false;
    var fp4_rht_set: bool = false;
    var fp4_sr: bool = false;
    var fp4_sr_set: bool = false;
    var fp4_sr_all: bool = false;
    var fp4_2d_weights: bool = false;
    var fp4_2d_weights_set: bool = false;
    var fp4_emulate: bool = false;
    var fp4_cooldown_frac: f64 = 0.0;
    var fp4_cooldown_set: bool = false;
    var optimizer: tr.OptimizerKind = .adamw;
    var optimizer_set: bool = false;
    var use_wmma_attn: bool = true;
    var use_cce: bool = true;
    var cce_chunk_tokens: usize = 0;
    var vocab_override: usize = 0;
    var use_cuda_graph: bool = true;
    var fused_bwd_opt: bool = false;
    var force_fp8_moe: ?bool = null;
    var lr: f32 = 3e-4;
    var muon_lr: f32 = 1e-2;
    var parity_file: ?[]const u8 = null;
    var data_dir: ?[]const u8 = null;
    var val_dir: ?[]const u8 = null;
    var eval_every: usize = 0;
    var eval_steps: usize = 8;
    var load_ckpt: ?[]const u8 = null;
    var save_ckpt: ?[]const u8 = null;
    var load_optim: ?[]const u8 = null;
    var save_optim_path: ?[]const u8 = null;
    var log_jsonl: ?[]const u8 = null;
    var log_every: usize = 0;

    // Native Zero-Python Inference / FlashDecoding / OpenAI HTTP Server CLI flags
    var infer_mode: bool = false;
    var infer_parity_check: bool = false;
    var serve_mode: bool = false;
    var serve_host: []const u8 = "127.0.0.1";
    var serve_port: u16 = 8080;
    var tokenizer_path: ?[]const u8 = null;
    var prompt_text: ?[]const u8 = null;
    var prompt_len: usize = 128;
    var max_new_tokens: usize = 64;
    var max_seq_override: usize = 0;
    var infer_temp: f32 = 0.0;
    var infer_top_k: i32 = 64;
    var infer_top_p: f32 = 1.0;
    var infer_splits: usize = 0;
    var kv_fp8: bool = false;
    var weight_fp8: bool = false;
    var spec_verify_k: usize = 0;

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--preset")) {
            preset = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--arch-spec")) {
            arch_spec_path = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--gpu-sku")) {
            _ = args.next();
        } else if (std.mem.eql(u8, arg, "--batch")) {
            batch = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--seq")) {
            seq = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            warmup = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--precision")) {
            const p_str = args.next() orelse return error.MissingArgValue;
            precision = try Precision.parse(p_str);
            precision_set = true;
        } else if (std.mem.eql(u8, arg, "--mlp-act")) {
            mlp_act = try tr.MlpAct.parse(args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--sub1x-bwd")) {
            sub1x_bwd = !std.mem.eql(u8, args.next() orelse "0", "0");
        } else if (std.mem.eql(u8, arg, "--sub1x-alpha")) {
            sub1x_alpha = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--bwd-prec")) {
            bwd_prec = try tr.BwdPrec.parse(args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--attn-dw-stride")) {
            attn_dw_stride = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
            if (attn_dw_stride < 1 or attn_dw_stride > 3) return error.InvalidAttnDwStride;
        } else if (std.mem.eql(u8, arg, "--d-model")) {
            d_model_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--n-layers")) {
            n_layers_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--n-heads")) {
            n_heads_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--n-kv-heads")) {
            n_kv_heads_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--d-ff")) {
            d_ff_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--val-bpt")) {
            val_bpt = try std.fmt.parseFloat(f64, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--profile-split")) {
            profile_split = !std.mem.eql(u8, args.next() orelse "0", "0");
        } else if (std.mem.eql(u8, arg, "--rht") or std.mem.eql(u8, arg, "--fp4-rht")) {
            fp4_rht = std.mem.eql(u8, args.next() orelse "0", "1");
            fp4_rht_set = true;
        } else if (std.mem.eql(u8, arg, "--sr") or std.mem.eql(u8, arg, "--fp4-sr")) {
            fp4_sr = std.mem.eql(u8, args.next() orelse "0", "1");
            fp4_sr_set = true;
        } else if (std.mem.eql(u8, arg, "--fp4-sr-all")) {
            fp4_sr_all = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--fp4-2d-weights") or std.mem.eql(u8, arg, "--block-2d-w")) {
            fp4_2d_weights = std.mem.eql(u8, args.next() orelse "0", "1");
            fp4_2d_weights_set = true;
        } else if (std.mem.eql(u8, arg, "--fp4-emulate")) {
            fp4_emulate = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--optimizer")) {
            const o_str = args.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, o_str, "normuon")) {
                optimizer = .normuon;
            } else if (std.mem.eql(u8, o_str, "adamw")) {
                optimizer = .adamw;
            } else {
                try std.io.getStdErr().writer().print(
                    "[Zeller] Error: unknown --optimizer '{s}' (expected 'adamw' or 'normuon')\n",
                    .{o_str},
                );
                return error.UnknownOptimizer;
            }
            optimizer_set = true;
        } else if (std.mem.eql(u8, arg, "--attn")) {
            const a_str = args.next() orelse return error.MissingArgValue;
            use_wmma_attn = !std.mem.eql(u8, a_str, "scalar");
        } else if (std.mem.eql(u8, arg, "--cce")) {
            use_cce = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--cce-chunk")) {
            cce_chunk_tokens = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--vocab-size")) {
            vocab_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--cuda-graph")) {
            use_cuda_graph = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--fused-bwd-opt")) {
            fused_bwd_opt = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--fp8-moe")) {
            force_fp8_moe = std.mem.eql(u8, args.next() orelse "1", "1");
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--muon-lr")) {
            muon_lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--parity-file")) {
            parity_file = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--data-dir")) {
            data_dir = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--val-dir")) {
            val_dir = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            eval_every = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--eval-steps")) {
            eval_steps = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--load-ckpt")) {
            load_ckpt = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--save-ckpt")) {
            save_ckpt = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--log-jsonl")) {
            log_jsonl = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            log_every = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--inkling2-dir")) {
            inkling2_dir = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            grad_accum = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
            grad_accum_set = true;
        } else if (std.mem.eql(u8, arg, "--lr-graft")) {
            lr_graft = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            lr_graft_set = true;
        } else if (std.mem.eql(u8, arg, "--wd")) {
            wd = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            grad_clip = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--eval-only")) {
            eval_only = true;
        } else if (std.mem.eql(u8, arg, "--rlvr-logp-in")) {
            rlvr_logp_in = args.next() orelse return error.MissingArgValue;
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--rlvr-logp-out")) {
            rlvr_logp_out = args.next() orelse return error.MissingArgValue;
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--rlvr-train")) {
            rlvr_train_path = args.next() orelse return error.MissingArgValue;
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--rlvr-epochs")) {
            rlvr_epochs = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--kl-beta")) {
            rlvr_kl_beta = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--clip-low")) {
            rlvr_clip_low = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--clip-high")) {
            rlvr_clip_high = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            rlvr_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--token-weight-mode")) {
            token_weight_mode = try ink2.TokenWeightMode.parse(args.next() orelse return error.MissingArgValue);
            token_weight_mode_set = true;
        } else if (std.mem.eql(u8, arg, "--goldilocks-floor")) {
            goldilocks_floor = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            goldilocks_set = true;
        } else if (std.mem.eql(u8, arg, "--goldilocks-low-tau")) {
            goldilocks_low_tau = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            goldilocks_set = true;
        } else if (std.mem.eql(u8, arg, "--goldilocks-high-tau")) {
            goldilocks_high_tau = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
            goldilocks_set = true;
        } else if (std.mem.eql(u8, arg, "--save-ckpt-dir")) {
            save_ckpt_dir = args.next() orelse return error.MissingArgValue;
            save_ckpt_dir_set = true;
        } else if (std.mem.eql(u8, arg, "--save-every")) {
            save_every = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
            save_every_set = true;
        } else if (std.mem.eql(u8, arg, "--save-acts")) {
            save_acts_mode = try ink2.SaveActsMode.parse(args.next() orelse return error.MissingArgValue);
            save_acts_set = true;
        } else if (std.mem.eql(u8, arg, "--fused-rpb")) {
            use_fused_rpb = !std.mem.eql(u8, args.next() orelse "1", "0");
            fused_rpb_set = true;
        } else if (std.mem.eql(u8, arg, "--resume-dir")) {
            resume_dir = args.next() orelse return error.MissingArgValue;
            resume_dir_set = true;
        } else if (std.mem.eql(u8, arg, "--save-optim")) {
            save_optim = !std.mem.eql(u8, args.next() orelse "1", "0");
            save_optim_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--use-rust-loader")) {
            use_rust_loader = !std.mem.eql(u8, args.next() orelse "1", "0");
            use_rust_loader_flag_set = true;
        } else if (std.mem.eql(u8, arg, "--load-optim")) {
            load_optim = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--save-optim-path")) {
            save_optim_path = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--fp4-cooldown-frac")) {
            fp4_cooldown_frac = try std.fmt.parseFloat(f64, args.next() orelse return error.MissingArgValue);
            fp4_cooldown_set = true;
        } else if (std.mem.eql(u8, arg, "--device")) {
            device_override = try std.fmt.parseInt(c_int, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--rank")) {
            dist_rank = try std.fmt.parseInt(c_int, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--local-rank")) {
            dist_local_rank = try std.fmt.parseInt(c_int, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--world-size")) {
            dist_world_size = try std.fmt.parseInt(c_int, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--rendezvous")) {
            dist_rendezvous = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--nvml")) {
            enable_nvml = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--infer") or std.mem.eql(u8, arg, "--generate")) {
            infer_mode = true;
        } else if (std.mem.eql(u8, arg, "--infer-parity-check")) {
            infer_mode = true;
            infer_parity_check = true;
        } else if (std.mem.eql(u8, arg, "--serve")) {
            infer_mode = true;
            serve_mode = true;
        } else if (std.mem.eql(u8, arg, "--host")) {
            serve_host = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--port")) {
            serve_port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--tokenizer")) {
            tokenizer_path = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            prompt_text = args.next() orelse return error.MissingArgValue;
            infer_mode = true;
        } else if (std.mem.eql(u8, arg, "--prompt-len")) {
            prompt_len = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--max-new-tokens")) {
            max_new_tokens = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--max-seq")) {
            max_seq_override = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--temp") or std.mem.eql(u8, arg, "--temperature")) {
            infer_temp = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            infer_top_k = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            infer_top_p = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--num-splits")) {
            infer_splits = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--kv-fp8")) {
            kv_fp8 = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--weight-fp8")) {
            weight_fp8 = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--spec-verify")) {
            spec_verify_k = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgValue, 10);
            infer_mode = true;
        } else if (std.mem.eql(u8, arg, "--allow-random-weights")) {
            allow_random_weights = true;
        } else {
            try std.io.getStdErr().writer().print("[Zeller] Error: unknown argument '{s}'\n", .{arg});
            return error.UnknownArgument;
        }
    }

    if (inkling2_dir == null and !infer_mode and fused_bwd_opt and dist_world_size > 1) {
        try std.io.getStdErr().writer().print(
            "[Zeller] Error: --fused-bwd-opt 1 is unsupported when world_size={d} (>1) because it bypasses gradient AllReduce and global clipping.\n",
            .{dist_world_size},
        );
        return error.UnsupportedFusedOptMultiRank;
    }

    const active_device: c_int = device_override orelse dist_local_rank;
    var rdv_z: ?[:0]u8 = null;
    defer if (rdv_z) |rz| allocator.free(rz);
    if (dist_rendezvous) |rdv| {
        rdv_z = try allocator.dupeZ(u8, rdv);
    }
    const dist_ctx = dist_hal.osai_dist_init(
        dist_rank,
        active_device,
        dist_world_size,
        if (rdv_z) |rz| rz.ptr else null,
    ) orelse return error.DistInitFailed;
    defer dist_hal.osai_dist_destroy(dist_ctx);

    var gpu_name_buf: [128]u8 = std.mem.zeroes([128]u8);
    var sm_maj: c_int = 0;
    var sm_min: c_int = 0;
    var sm_cnt: c_int = 0;
    var vram_gb: f64 = 0.0;
    hal.osai_cuda_device_info(active_device, &gpu_name_buf, gpu_name_buf.len, &sm_maj, &sm_min, &sm_cnt, &vram_gb);
    const gpu_name = std.mem.sliceTo(&gpu_name_buf, 0);

    // Native Zero-Python Inkling-2-3.76B-Grafted Inference / HTTP Server / CPT Mode!
    if (inkling2_dir) |id| {
        if (infer_mode) {
            // Auto-detect {inkling2_dir}/tokenizer.json unless --tokenizer was explicitly passed
            var auto_tok_path: ?[]u8 = null;
            defer if (auto_tok_path) |atp| allocator.free(atp);
            const eff_tok_path: ?[]const u8 = if (tokenizer_path) |tp| tp else blk: {
                const cand = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{id});
                if (std.fs.cwd().access(cand, .{})) {
                    auto_tok_path = cand;
                    break :blk cand;
                } else |_| {
                    allocator.free(cand);
                    break :blk null;
                }
            };

            var loaded_tok: ?tok_mod.BpeTokenizer = null;
            defer if (loaded_tok) |*t| t.deinit();
            if (eff_tok_path) |tp| {
                loaded_tok = try tok_mod.BpeTokenizer.loadFile(allocator, tp);
            }

            var encoded_prompt: ?[]u32 = null;
            defer if (encoded_prompt) |ep| allocator.free(ep);
            var eff_prompt_len = prompt_len;
            if (prompt_text) |pt| {
                const tok_ptr = if (loaded_tok) |*t| t else return error.MissingTokenizerForPrompt;
                encoded_prompt = try tok_ptr.encode(allocator, pt, true);
                if (encoded_prompt.?.len == 0) return error.EmptyPrompt;
                eff_prompt_len = encoded_prompt.?.len;
            }

            const eff_max_seq = if (max_seq_override > 0) max_seq_override else @max(seq, eff_prompt_len + max_new_tokens + 16);
            var ink_eng = try ink2_inf.Inkling2InferEngine.init(allocator, .{
                .batch = batch,
                .max_seq = eff_max_seq,
                .num_splits = infer_splits,
                .use_cuda_graph = use_cuda_graph,
                .weight_fp8 = weight_fp8,
                .temperature = infer_temp,
                .top_k = infer_top_k,
                .top_p = infer_top_p,
                .device_id = active_device,
            });
            defer ink_eng.deinit();
            try ink_eng.loadCheckpoint(id);

            if (serve_mode) {
                const tok_ptr = if (loaded_tok) |*t| t else return error.MissingTokenizerForServe;
                if (use_cuda_graph) {
                    try ink_eng.captureDecodeGraph();
                }
                const backend = makeEngineHttpBackend(ink2_inf.Inkling2InferEngine, &ink_eng, "OSAI-Kernel-1-Inkling2-3.76B-Grafted");
                try stdout.print(
                    "[ZellerServe] Listening on http://{s}:{d} (model=OSAI-Kernel-1-Inkling2-3.76B-Grafted, batch={d}, max_seq={d}, vocab={d}, slab_mb={d:.1}, zero_python=true)\n",
                    .{ serve_host, serve_port, batch, eff_max_seq, tok_ptr.vocabSize(), @as(f64, @floatFromInt(ink_eng.mem_stats.total_slab_bytes)) / (1024.0 * 1024.0) },
                );
                try http_mod.serve(allocator, .{ .host = serve_host, .port = serve_port }, tok_ptr, backend);
                return;
            }

            const prompt_toks = try allocator.alloc(u32, batch * eff_prompt_len);
            defer allocator.free(prompt_toks);
            if (encoded_prompt) |ep| {
                for (0..batch) |bi| {
                    @memcpy(prompt_toks[bi * eff_prompt_len .. (bi + 1) * eff_prompt_len], ep);
                }
            } else {
                var prng = std.Random.DefaultPrng.init(42);
                const rnd = prng.random();
                for (prompt_toks) |*pt| {
                    pt.* = rnd.uintLessThan(u32, @intCast(ink2_inf.V_UNPADDED));
                }
            }

            var parity_cos: ?f64 = null;
            if (infer_parity_check) {
                parity_cos = try ink_eng.verifyPrefillDecodeParity(prompt_toks, eff_prompt_len);
            }

            if (warmup > 0) {
                const warm_rep = try ink_eng.generate(prompt_toks, eff_prompt_len, @min(max_new_tokens, 8));
                allocator.free(warm_rep.tokens);
                allocator.free(warm_rep.logprobs);
            }

            const rep = try ink_eng.generate(prompt_toks, eff_prompt_len, max_new_tokens);
            defer allocator.free(rep.tokens);
            defer allocator.free(rep.logprobs);

            const ims = ink_eng.mem_stats;
            try stdout.print(
                "{{\"engine\":\"zeller_inkling2_infer\",\"gpu\":\"{s}\",\"sm\":\"sm_{d}{d}\",\"model\":\"Inkling-2-3.76B-Grafted\",\"effective_layers\":{d},\"batch\":{d},\"prompt_len\":{d},\"max_new_tokens\":{d},\"max_seq\":{d},\"splits\":{d},\"cuda_graph\":{},\"weight_fp8\":{},\"temperature\":{d:.3},\"top_k\":{d},\"top_p\":{d:.3},\"prefill_ms\":{d:.3},\"prefill_tok_per_s\":{d:.1},\"decode_ms\":{d:.3},\"decode_tok_per_s\":{d:.1},\"effective_hbm_gbs\":{d:.1},\"slab_mb\":{d:.2},\"kv_cache_mb\":{d:.2},\"sconv_state_mb\":{d:.2},\"first_tok\":{d},\"first_logp\":{d:.5}",
                .{
                    gpu_name,
                    sm_maj,
                    sm_min,
                    ink2_inf.L_EFF,
                    batch,
                    eff_prompt_len,
                    max_new_tokens,
                    eff_max_seq,
                    ink_eng.effective_splits,
                    use_cuda_graph,
                    weight_fp8,
                    infer_temp,
                    infer_top_k,
                    infer_top_p,
                    rep.prefill_ms,
                    rep.prefill_tok_per_s,
                    rep.decode_ms,
                    rep.decode_tok_per_s,
                    rep.effective_hbm_gbs,
                    @as(f64, @floatFromInt(ims.total_slab_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(ims.kv_cache_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(ims.sconv_state_bytes)) / (1024.0 * 1024.0),
                    if (rep.tokens.len > 0) rep.tokens[0] else 0,
                    if (rep.logprobs.len > 0) rep.logprobs[0] else 0.0,
                },
            );
            if (parity_cos) |pc| {
                try stdout.print(",\"prefill_decode_cos\":{d:.8}", .{pc});
            }
            if (loaded_tok) |*t| {
                const lane0 = try allocator.alloc(u32, rep.new_tokens);
                defer allocator.free(lane0);
                for (0..rep.new_tokens) |step_i| {
                    lane0[step_i] = rep.tokens[step_i * batch];
                }
                const gen_text = try t.decode(allocator, lane0, true);
                defer allocator.free(gen_text);
                try stdout.writeAll(",\"generated_text\":");
                try writeJsonEscaped(stdout, gen_text);
            }
            try stdout.print("}}\n", .{});
            return;
        }

        const ink_opt: ink2.OptimizerKind = if (optimizer == .normuon) .normuon else .adamw;
        const base_ink_opts = ink2.Inkling2Options{
            .ckpt_dir = id,
            .resume_dir = resume_dir,
            .device_id = active_device,
            .rank = @intCast(@max(dist_rank, 0)),
            .world_size = @intCast(@max(dist_world_size, 1)),
            .dist_ctx = dist_ctx,
            .enable_nvml = enable_nvml,
            .batch = batch,
            .grad_accum = grad_accum,
            .seq = seq,
            .precision = precision,
            .optimizer = ink_opt,
            .cce_chunk_tokens = if (cce_chunk_tokens > 0) cce_chunk_tokens else 2048,
            .lr_base = lr,
            .lr_graft = lr_graft,
            .muon_lr = muon_lr,
            .wd = wd,
            .grad_clip = grad_clip,
            .token_weight_mode = token_weight_mode,
            .goldilocks_floor = goldilocks_floor,
            .goldilocks_low_tau = goldilocks_low_tau,
            .goldilocks_high_tau = goldilocks_high_tau,
            .save_acts = save_acts_mode,
            .force_fp8_moe = force_fp8_moe,
            .use_fused_rpb = use_fused_rpb,
            .use_cuda_graph = use_cuda_graph,
            .save_optim = save_optim,
            .save_every = save_every,
            .use_rust_loader = use_rust_loader,
        };

        if (rlvr_logp_in) |logp_in_p| {
            const logp_out_p = rlvr_logp_out orelse return error.MissingRlvrLogpOut;
            try ink2.runRlvrLogpCli(allocator, base_ink_opts, logp_in_p, logp_out_p, gpu_name);
            return;
        }
        if (rlvr_train_path) |traj_p| {
            try ink2.runRlvrTrainCli(
                allocator,
                base_ink_opts,
                traj_p,
                .{
                    .epochs = @max(rlvr_epochs, 1),
                    .kl_beta = rlvr_kl_beta,
                    .clip_low = rlvr_clip_low,
                    .clip_high = rlvr_clip_high,
                },
                log_jsonl,
                save_ckpt_dir,
                gpu_name,
            );
            return;
        }

        const dd = data_dir orelse return error.MissingDataDir;
        try ink2.runCli(
            allocator,
            base_ink_opts,
            dd,
            steps,
            eval_only,
            eval_every,
            log_every,
            log_jsonl,
            save_ckpt_dir,
            gpu_name,
            peakTflopsForGpu(gpu_name, .bf16),
        );
        return;
    }

    const stderr = std.io.getStdErr().writer();
    if (token_weight_mode_set or goldilocks_set or save_ckpt_dir_set or save_every_set or
        save_acts_set or fused_rpb_set or resume_dir_set or save_optim_flag_set or
        use_rust_loader_flag_set or grad_accum_set or lr_graft_set or rlvr_flag_set)
    {
        const bad_flag: []const u8 = if (rlvr_flag_set)
            "--rlvr-*"
        else if (token_weight_mode_set)
            "--token-weight-mode"
        else if (goldilocks_set)
            "--goldilocks-*"
        else if (save_ckpt_dir_set)
            "--save-ckpt-dir"
        else if (save_every_set)
            "--save-every"
        else if (save_acts_set)
            "--save-acts"
        else if (fused_rpb_set)
            "--fused-rpb"
        else if (resume_dir_set)
            "--resume-dir"
        else if (save_optim_flag_set)
            "--save-optim"
        else if (use_rust_loader_flag_set)
            "--use-rust-loader"
        else if (grad_accum_set)
            "--grad-accum"
        else
            "--lr-graft";
        try stderr.print("[Zeller] Error: flag '{s}' is only supported in --inkling2-dir mode.\n", .{bad_flag});
        return error.UnsupportedFlagForGenericMode;
    }

    var parsed_arch_spec: ?std.json.Parsed(arch_spec_mod.ArchSpec) = null;
    defer if (parsed_arch_spec) |*ps| ps.deinit();

    var cfg: ModelConfig = undefined;
    if (arch_spec_path) |asp| {
        parsed_arch_spec = try arch_spec_mod.ArchSpec.loadFile(allocator, asp);
        const spec = parsed_arch_spec.?.value;
        arch_spec_mod.validateExecutable(spec) catch |err| {
            if (arch_spec_mod.firstUnsupportedFeature(spec)) |feat| {
                try stderr.print(
                    "[Zeller] Error: ArchSpec '{s}' requests feature '{s}' which is not implemented in generic ZellerTrainer ({s}). Use --dry-run-plan for roofline planning.\n",
                    .{ spec.name, feat, @errorName(err) },
                );
            }
            return err;
        };
        cfg = try arch_spec_mod.toModelConfig(spec);
        if (!precision_set) precision = try Precision.parse(spec.precision);
        if (!fp4_rht_set) fp4_rht = spec.fp4_rht;
        if (!fp4_sr_set) fp4_sr = spec.fp4_sr;
        if (!fp4_2d_weights_set) fp4_2d_weights = spec.fp4_2d_weights;
        if (!fp4_cooldown_set) fp4_cooldown_frac = @floatCast(spec.fp4_cooldown_frac);
        if (!optimizer_set) {
            const spec_opt = try arch_spec_mod.OptimizerKind.parse(spec.optimizer);
            optimizer = switch (spec_opt) {
                .adamw => .adamw,
                .normuon => .normuon,
            };
        }
    } else {
        cfg = try ModelConfig.fromPreset(preset);
    }
    if (vocab_override > 0) cfg.vocab_size = vocab_override;
    if (d_model_override > 0) cfg.d_model = d_model_override;
    if (n_layers_override > 0) {
        cfg.n_layers = n_layers_override;
        cfg.n_passes = 1;
        cfg.core_start = 0;
        cfg.core_end = 0;
    }
    if (n_heads_override > 0) cfg.n_heads = n_heads_override;
    if (n_kv_heads_override > 0) cfg.n_kv_heads = n_kv_heads_override;
    if (d_ff_override > 0) cfg.d_ff = d_ff_override;
    if (d_model_override > 0 or n_heads_override > 0) {
        cfg.head_dim = cfg.d_model / cfg.n_heads;
    }

    // Native Zero-Python Batched KV-Cache FlashDecoding Inference & OpenAI HTTP Server Mode!
    if (infer_mode) {
        var loaded_tok: ?tok_mod.BpeTokenizer = null;
        defer if (loaded_tok) |*t| t.deinit();
        if (tokenizer_path) |tp| {
            loaded_tok = try tok_mod.BpeTokenizer.loadFile(allocator, tp);
            if (vocab_override == 0 and loaded_tok.?.vocabSize() > cfg.vocab_size) {
                try stderr.print(
                    "[Zeller] Warning: tokenizer vocab_size ({d}) exceeds model vocab_size ({d}); out-of-range prompt tokens will be rejected.\n",
                    .{ loaded_tok.?.vocabSize(), cfg.vocab_size },
                );
            }
        }

        var encoded_prompt: ?[]u32 = null;
        defer if (encoded_prompt) |ep| allocator.free(ep);
        var eff_prompt_len = prompt_len;
        if (prompt_text) |pt| {
            const tok_ptr = if (loaded_tok) |*t| t else return error.MissingTokenizerForPrompt;
            encoded_prompt = try tok_ptr.encode(allocator, pt, true);
            if (encoded_prompt.?.len == 0) return error.EmptyPrompt;
            const vocab_u32 = std.math.cast(u32, cfg.vocab_size) orelse return error.InvalidVocabSize;
            for (encoded_prompt.?) |tid| {
                if (tid >= vocab_u32) {
                    try stderr.print("[Zeller] Error: prompt token ID {d} >= model vocab_size {d}.\n", .{ tid, vocab_u32 });
                    return error.PromptTokenOutOfRange;
                }
            }
            eff_prompt_len = encoded_prompt.?.len;
        }

        if (serve_mode and load_ckpt == null and !allow_random_weights) {
            try stderr.print("[Zeller] Error: --serve requires --load-ckpt (or explicit --allow-random-weights for dev testing).\n", .{});
            return error.MissingCheckpointForServe;
        }

        const eff_max_seq = if (max_seq_override > 0) max_seq_override else @max(seq, eff_prompt_len + max_new_tokens + 16);
        var engine = try inf.ZellerInferEngine.init(allocator, cfg, .{
            .batch = batch,
            .max_seq = eff_max_seq,
            .num_splits = infer_splits,
            .use_cuda_graph = use_cuda_graph,
            .kv_fp8 = kv_fp8,
            .weight_fp8 = weight_fp8,
            .temperature = infer_temp,
            .top_k = infer_top_k,
            .top_p = infer_top_p,
            .device_id = active_device,
            .use_wmma_attn = use_wmma_attn,
        });
        defer engine.deinit();

        if (load_ckpt) |lc| {
            try engine.loadCheckpointSafetensors(lc);
        }

        if (serve_mode) {
            const tok_ptr = if (loaded_tok) |*t| t else return error.MissingTokenizerForServe;
            if (use_cuda_graph) {
                try engine.captureDecodeGraph();
            }
            const backend = makeEngineHttpBackend(inf.ZellerInferEngine, &engine, cfg.name);
            try stdout.print(
                "[ZellerServe] Listening on http://{s}:{d} (model={s}, batch={d}, max_seq={d}, vocab={d}, zero_python=true)\n",
                .{ serve_host, serve_port, cfg.name, batch, eff_max_seq, tok_ptr.vocabSize() },
            );
            try http_mod.serve(allocator, .{ .host = serve_host, .port = serve_port }, tok_ptr, backend);
            return;
        }

        // Build prompt tokens: real BPE-encoded prompt if `--prompt` was given, else deterministic synthetic tokens
        const prompt_toks = try allocator.alloc(u32, batch * eff_prompt_len);
        defer allocator.free(prompt_toks);
        if (encoded_prompt) |ep| {
            for (0..batch) |bi| {
                @memcpy(prompt_toks[bi * eff_prompt_len .. (bi + 1) * eff_prompt_len], ep);
            }
        } else {
            var prng = std.Random.DefaultPrng.init(42);
            const rnd = prng.random();
            for (prompt_toks) |*pt| {
                pt.* = rnd.uintLessThan(u32, @intCast(cfg.vocab_size));
            }
        }

        var parity_cos: ?f64 = null;
        if (infer_parity_check) {
            parity_cos = try engine.verifyPrefillDecodeParity(prompt_toks, eff_prompt_len);
        }
        var spec_acc: ?usize = null;
        if (spec_verify_k > 0) {
            spec_acc = try engine.verifySpeculativeSelfAccept(prompt_toks, eff_prompt_len, spec_verify_k);
        }

        // Warmup once before timed generation so cuBLASLt heuristics / CUDA Graph are hot
        if (warmup > 0) {
            const warm_rep = try engine.generate(prompt_toks, eff_prompt_len, @min(max_new_tokens, 8));
            allocator.free(warm_rep.tokens);
            allocator.free(warm_rep.logprobs);
        }

        const rep = try engine.generate(prompt_toks, eff_prompt_len, max_new_tokens);
        defer allocator.free(rep.tokens);
        defer allocator.free(rep.logprobs);

        const ims = engine.mem_stats;
        try stdout.print(
            "{{\"engine\":\"zeller_infer\",\"gpu\":\"{s}\",\"sm\":\"sm_{d}{d}\",\"preset\":\"{s}\",\"total_params\":{d},\"active_params\":{d},\"effective_layers\":{d},\"batch\":{d},\"prompt_len\":{d},\"max_new_tokens\":{d},\"max_seq\":{d},\"splits\":{d},\"cuda_graph\":{},\"kv_fp8\":{},\"weight_fp8\":{},\"temperature\":{d:.3},\"top_k\":{d},\"top_p\":{d:.3},\"prefill_ms\":{d:.3},\"prefill_tok_per_s\":{d:.1},\"decode_ms\":{d:.3},\"decode_tok_per_s\":{d:.1},\"effective_hbm_gbs\":{d:.1},\"slab_mb\":{d:.2},\"kv_cache_mb\":{d:.2},\"first_tok\":{d},\"first_logp\":{d:.5}",
            .{
                gpu_name,
                sm_maj,
                sm_min,
                cfg.name,
                cfg.totalParams(),
                cfg.activeNonEmbedParams(),
                cfg.effectiveLayers(),
                batch,
                eff_prompt_len,
                max_new_tokens,
                eff_max_seq,
                engine.effective_splits,
                use_cuda_graph,
                kv_fp8,
                weight_fp8,
                infer_temp,
                infer_top_k,
                infer_top_p,
                rep.prefill_ms,
                rep.prefill_tok_per_s,
                rep.decode_ms,
                rep.decode_tok_per_s,
                rep.effective_hbm_gbs,
                @as(f64, @floatFromInt(ims.total_slab_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ims.kv_cache_bytes)) / (1024.0 * 1024.0),
                if (rep.tokens.len > 0) rep.tokens[0] else 0,
                if (rep.logprobs.len > 0) rep.logprobs[0] else 0.0,
            },
        );
        if (parity_cos) |pc| {
            try stdout.print(",\"prefill_decode_cos\":{d:.8}", .{pc});
        }
        if (spec_acc) |sa| {
            try stdout.print(",\"spec_verify_accepted\":{d},\"spec_verify_k_draft\":{d}", .{ sa, spec_verify_k });
        }
        if (loaded_tok) |*t| {
            const lane0 = try allocator.alloc(u32, rep.new_tokens);
            defer allocator.free(lane0);
            for (0..rep.new_tokens) |step_i| {
                lane0[step_i] = rep.tokens[step_i * batch];
            }
            const gen_text = try t.decode(allocator, lane0, true);
            defer allocator.free(gen_text);
            try stdout.writeAll(",\"generated_text\":");
            try writeJsonEscaped(stdout, gen_text);
        }
        try stdout.print("}}\n", .{});
        return;
    }

    if (fused_bwd_opt and dist_world_size > 1) {
        try stderr.print(
            "[Zeller] Error: --fused-bwd-opt 1 is unsupported when world_size={d} (>1) because it bypasses gradient AllReduce and global clipping.\n",
            .{dist_world_size},
        );
        return error.UnsupportedFusedOptMultiRank;
    }
    if (!build_opts.enable_rust_loader and (data_dir != null or val_dir != null)) {
        try stderr.print(
            "[Zeller] Error: --data-dir/--val-dir requested, but this binary was built with -Drust_loader=false.\n",
            .{},
        );
        return error.RustLoaderDisabled;
    }
    if (eval_only and val_dir == null) {
        try stderr.print("[Zeller] Error: --eval-only requires --val-dir in generic mode.\n", .{});
        return error.MissingValDir;
    }
    if (eval_only and eval_steps == 0) {
        try stderr.print("[Zeller] Error: --eval-only requires --eval-steps > 0.\n", .{});
        return error.InvalidEvalSteps;
    }

    var trainer = try tr.ZellerTrainer.init(allocator, cfg, .{
        .device_id = active_device,
        .dist_ctx = dist_ctx,
        .batch = batch,
        .seq = seq,
        .precision = precision,
        .mlp_act = mlp_act,
        .sub1x_bwd = sub1x_bwd,
        .sub1x_alpha = sub1x_alpha,
        .bwd_prec = bwd_prec,
        .attn_dw_stride = attn_dw_stride,
        .fp4_rht = fp4_rht,
        .fp4_sr = fp4_sr,
        .fp4_sr_all = fp4_sr_all,
        .fp4_2d_weights = fp4_2d_weights,
        .fp4_emulate = fp4_emulate,
        .optimizer = optimizer,
        .use_wmma_attn = use_wmma_attn,
        .use_cce = use_cce,
        .cce_chunk_tokens = cce_chunk_tokens,
        .use_cuda_graph = use_cuda_graph,
        .fused_bwd_opt = fused_bwd_opt,
        .force_fp8_moe = force_fp8_moe,
        .lr = lr,
        .muon_lr = muon_lr,
        .wd = wd,
    });
    defer trainer.deinit();
    const fp4_native = (precision.isFp4() and !fp4_emulate and precision != .blockfp4 and hal.osai_fp4_device_supports_native(active_device) != 0);

    // Parity audit mode: load exact PyTorch safetensors dump, run 1 fwd+bwd (no opt) + 1 opt step
    if (parity_file) |pf| {
        try trainer.loadParitySafetensors(pf);
        try trainer.recordStepOps(false);
        const gn = try trainer.readGradNormOnly();
        var rep0 = try trainer.readStepReport();
        rep0.grad_norm = gn;
        // Now run 1 full step with optimizer
        try trainer.loadParitySafetensors(pf);
        try trainer.recordStepOps(true);
        const rep1 = try trainer.readStepReport();
        try stdout.print(
            "{{\"mode\":\"parity\",\"preset\":\"{s}\",\"precision\":\"{s}\",\"loss\":{d:.6},\"grad_norm\":{d:.6},\"w0_l2_sq_before\":{d:.6},\"w0_l2_sq_after\":{d:.6}}}\n",
            .{ cfg.name, @tagName(precision), rep0.loss, rep0.grad_norm, rep0.w_checksum_sq, rep1.w_checksum_sq },
        );
        return;
    }

    const is_main_rank = (dist_rank == 0);
    const bt = try std.math.mul(usize, batch, seq);
    const bt_bytes = try std.math.mul(usize, bt, @sizeOf(u32));
    var rust_loader_ptr: ?*anyopaque = null;
    var pin_in: ?[*]u32 = null;
    var pin_tgt: ?[*]u32 = null;
    var eval_pin_in: ?[*]u32 = null;
    var eval_pin_tgt: ?[*]u32 = null;
    defer {
        if (pin_in) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (pin_tgt) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (eval_pin_in) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (eval_pin_tgt) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (build_opts.enable_rust_loader) {
            const lhal = @import("hal/loader.zig");
            if (rust_loader_ptr) |lp| lhal.zeller_loader_destroy(@ptrCast(lp));
        }
    }
    // LIFO defer order: sync GPU stream FIRST before freeing pinned host buffers above.
    defer _ = hal.osai_cuda_sync(trainer.ctx);

    const validateHostBatch = struct {
        fn call(vocab_size: usize, p_in: [*]const u32, p_tgt: [*]const u32, n_toks: usize) !void {
            const vocab_u32 = std.math.cast(u32, vocab_size) orelse return error.InvalidVocabSize;
            for (p_in[0..n_toks]) |tok_id| {
                if (tok_id >= vocab_u32) return error.InputTokenOutOfRange;
            }
            for (p_tgt[0..n_toks]) |tgt_id| {
                if (tgt_id >= vocab_u32 and tgt_id != 0xFFFFFFFF) return error.TargetTokenOutOfRange;
            }
        }
    }.call;

    const feedBatch = struct {
        fn call(
            t_ref: *tr.ZellerTrainer,
            lp_opt: ?*anyopaque,
            p_in: ?[*]u32,
            p_tgt: ?[*]u32,
            n_toks: usize,
            nbytes: usize,
            batches_counter: *u64,
            base_batch: u64,
        ) !void {
            if (!build_opts.enable_rust_loader) return;
            const lp = lp_opt orelse return;
            const lhal = @import("hal/loader.zig");
            // Synchronize compute stream before refilling pinned host staging buffers so the CPU
            // can never overwrite source memory while an earlier async H2D copy is still in flight.
            try hal.check(hal.osai_cuda_sync(t_ref.ctx));
            const rc = lhal.zeller_loader_next_batch(@ptrCast(lp), p_in.?, p_tgt.?);
            if (rc != 0) return error.RustLoaderReadFailed;
            try validateHostBatch(t_ref.cfg.vocab_size, p_in.?, p_tgt.?, n_toks);
            try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.input_ids.ptrAt(t_ref.slab_base), @ptrCast(p_in.?), nbytes));
            try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.target_ids.ptrAt(t_ref.slab_base), @ptrCast(p_tgt.?), nbytes));
            batches_counter.* += 1;
            t_ref.batches_served = base_batch + batches_counter.*;
        }
    }.call;

    const evalValidation = struct {
        fn call(
            alloc: std.mem.Allocator,
            t_ref: *tr.ZellerTrainer,
            vd_opt: ?[]const u8,
            p_in: ?[*]u32,
            p_tgt: ?[*]u32,
            n_toks: usize,
            nbytes: usize,
            b_val: usize,
            s_val: usize,
            n_eval: usize,
        ) !?f32 {
            if (!build_opts.enable_rust_loader) return null;
            const vd = vd_opt orelse return null;
            if (n_eval == 0) return null;
            const lhal = @import("hal/loader.zig");
            const vd_z = try alloc.dupeZ(u8, vd);
            defer alloc.free(vd_z);
            const path_arr = [_][*:0]const u8{vd_z.ptr};
            // Deterministic seed=1337 on every eval so every checkpoint sees identical validation tokens!
            const vlp = lhal.zeller_loader_create(&path_arr, 1, b_val, s_val, 2, 1337) orelse return error.RustLoaderInitFailed;
            defer lhal.zeller_loader_destroy(vlp);
            var sum_loss: f64 = 0.0;
            for (0..n_eval) |_| {
                try hal.check(hal.osai_cuda_sync(t_ref.ctx));
                const rc = lhal.zeller_loader_next_batch(vlp, p_in.?, p_tgt.?);
                if (rc != 0) return error.RustLoaderReadFailed;
                try validateHostBatch(t_ref.cfg.vocab_size, p_in.?, p_tgt.?, n_toks);
                try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.input_ids.ptrAt(t_ref.slab_base), @ptrCast(p_in.?), nbytes));
                try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.target_ids.ptrAt(t_ref.slab_base), @ptrCast(p_tgt.?), nbytes));
                sum_loss += @as(f64, try t_ref.evalLossStep());
            }
            return @floatCast(sum_loss / @as(f64, @floatFromInt(n_eval)));
        }
    }.call;

    if (load_ckpt) |lc| {
        try trainer.loadWeightsSafetensors(lc);
    }
    var start_step: u32 = 0;
    var start_batch: u64 = 0;
    if (load_optim) |lo| {
        start_step = try trainer.loadOptimSafetensors(lo);
        start_batch = trainer.resumed_batches_served;
    }

    if (build_opts.enable_rust_loader and val_dir != null) {
        eval_pin_in = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
        eval_pin_tgt = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
    }

    var log_file: ?std.fs.File = null;
    defer if (log_file) |f| f.close();
    if (is_main_rank) {
        if (log_jsonl) |lp| {
            log_file = try std.fs.cwd().createFile(lp, .{ .truncate = true });
        }
    }

    // Strict read-only evaluation mode: dispatch BEFORE any training loader setup, graph capture,
    // warmup, or training loop so generic --eval-only performs zero optimizer updates.
    if (eval_only) {
        const vl = try evalValidation(allocator, &trainer, val_dir, eval_pin_in, eval_pin_tgt, bt, bt_bytes, batch, seq, eval_steps) orelse return error.EvalReturnedNoData;
        const step_after = try trainer.readStepCounter();
        const toks_pos: u64 = start_batch * @as(u64, bt);
        if (log_file) |lf| {
            try lf.writer().print(
                "{{\"mode\":\"eval_only\",\"step\":{d},\"tokens\":{d},\"val_loss\":{d:.6},\"eval_steps\":{d},\"optimizer_steps\":0,\"precision\":\"{s}\",\"optimizer\":\"{s}\"}}\n",
                .{ step_after, toks_pos, vl, eval_steps, @tagName(precision), @tagName(optimizer) },
            );
        }
        try stdout.print(
            "{{\"engine\":\"zeller\",\"mode\":\"eval_only\",\"preset\":\"{s}\",\"batch\":{d},\"seq\":{d},\"precision\":\"{s}\",\"optimizer\":\"{s}\",\"eval_steps\":{d},\"val_loss\":{d:.6},\"optimizer_steps\":0,\"optimizer_steps_total\":{d},\"start_step\":{d},\"start_batch\":{d}}}\n",
            .{ cfg.name, batch, seq, @tagName(precision), @tagName(optimizer), eval_steps, vl, step_after, start_step, start_batch },
        );
        return;
    }

    // Optional Rust zero-Python async token-shard prefetcher + dedicated training pinned buffers
    // (initialized AFTER loadOptimSafetensors so resume fast-forwards to exact `start_batch`!).
    if (build_opts.enable_rust_loader and data_dir != null) {
        pin_in = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
        pin_tgt = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
        const lhal = @import("hal/loader.zig");
        const dd_z = try allocator.dupeZ(u8, data_dir.?);
        defer allocator.free(dd_z);
        const path_arr = [_][*:0]const u8{dd_z.ptr};
        const lp = lhal.zeller_loader_create_sharded(
            &path_arr,
            1,
            batch,
            seq,
            8,
            42,
            @intCast(@max(dist_rank, 0)),
            @intCast(@max(dist_world_size, 1)),
            start_batch,
        ) orelse return error.RustLoaderInitFailed;
        rust_loader_ptr = @ptrCast(lp);
    }

    const data_source: []const u8 = if (data_dir != null) "shards" else "synthetic";
    var batches_this_run: u64 = 0;
    var opt_steps_this_run: u64 = 0;
    var capture_warmup_opt_steps: u64 = 0;

    const val_loss_start = try evalValidation(allocator, &trainer, val_dir, eval_pin_in, eval_pin_tgt, bt, bt_bytes, batch, seq, eval_steps);
    if (val_loss_start) |vls| {
        if (log_file) |lf| {
            try lf.writer().print(
                "{{\"step\":{d},\"tokens\":{d},\"val_loss\":{d:.6},\"precision\":\"{s}\",\"optimizer\":\"{s}\"}}\n",
                .{ start_step, start_batch * @as(u64, bt), vls, @tagName(precision), @tagName(optimizer) },
            );
        }
    }

    if (use_cuda_graph) {
        const preserve_on_capture = (load_optim != null);
        // Only feed a real training batch before capture when capture executes an un-restored live
        // optimizer step (fresh NorMuon). AdamW capture warms with run_optimizer=false (0 updates!).
        if (optimizer == .normuon and !preserve_on_capture) {
            try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt, bt_bytes, &batches_this_run, start_batch);
        }
        const capture_did_opt = try trainer.captureGraphEx(preserve_on_capture);
        if (capture_did_opt) {
            capture_warmup_opt_steps = 1;
            opt_steps_this_run += 1;
        }
    }
    for (0..warmup) |_| {
        try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt, bt_bytes, &batches_this_run, start_batch);
        try trainer.runStep();
        opt_steps_this_run += 1;
    }
    try hal.check(hal.osai_cuda_sync(trainer.ctx));
    const rep_start = try trainer.readStepReport();

    var total_train_ms: f64 = 0.0;
    var timer_running: bool = true;
    const cooldown_start_step: usize = if (precision.isFp4() and fp4_cooldown_frac > 0.0 and fp4_cooldown_frac < 1.0 and steps >= 2)
        @max(1, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(steps)) * (1.0 - fp4_cooldown_frac)))))
    else
        steps + 1;
    var cooldown_switched: bool = false;
    try hal.check(hal.osai_cuda_timer_start(trainer.ctx));
    for (0..steps) |s_idx| {
        const cur_step = s_idx + 1;
        if (!cooldown_switched and cur_step > cooldown_start_step) {
            total_train_ms += @as(f64, hal.osai_cuda_timer_stop_ms(trainer.ctx));
            timer_running = false;
            try trainer.switchToBf16Cooldown();
            cooldown_switched = true;
            try hal.check(hal.osai_cuda_timer_start(trainer.ctx));
            timer_running = true;
        }
        try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt, bt_bytes, &batches_this_run, start_batch);
        try trainer.runStep();
        opt_steps_this_run += 1;

        if (sub1x_bwd and mlp_act == .relu2 and (cur_step % 16 == 0) and cur_step < steps) {
            const flipped = try trainer.refreshSub1xDispatch();
            if (flipped and use_cuda_graph) {
                total_train_ms += @as(f64, hal.osai_cuda_timer_stop_ms(trainer.ctx));
                timer_running = false;
                _ = try trainer.captureGraphEx(true);
                try hal.check(hal.osai_cuda_timer_start(trainer.ctx));
                timer_running = true;
            }
        }

        const should_log_train = (log_file != null) and blk: {
            const interval = if (log_every > 0) log_every else 10;
            break :blk (cur_step % interval == 0 or cur_step == steps);
        };
        // Snapshot training loss BEFORE validation so evalValidation can never overwrite it.
        var rep_mid: ?tr.StepReport = null;
        if (should_log_train) {
            rep_mid = try trainer.readStepReport();
        }
        const global_step: u64 = @as(u64, start_step) + opt_steps_this_run;
        const toks_seen: u64 = (start_batch + batches_this_run) * @as(u64, bt);

        const do_eval = (val_dir != null and eval_every > 0 and (cur_step % eval_every == 0) and cur_step < steps);
        if (do_eval) {
            total_train_ms += @as(f64, hal.osai_cuda_timer_stop_ms(trainer.ctx));
            timer_running = false;
            const vl_mid = try evalValidation(allocator, &trainer, val_dir, eval_pin_in, eval_pin_tgt, bt, bt_bytes, batch, seq, eval_steps);
            if (log_file) |lf| {
                if (vl_mid) |vl| {
                    try lf.writer().print(
                        "{{\"step\":{d},\"tokens\":{d},\"val_loss\":{d:.6},\"precision\":\"{s}\",\"optimizer\":\"{s}\"}}\n",
                        .{ global_step, toks_seen, vl, @tagName(precision), @tagName(optimizer) },
                    );
                }
            }
            try hal.check(hal.osai_cuda_timer_start(trainer.ctx));
            timer_running = true;
        }
        if (should_log_train) {
            const lf = log_file.?;
            const r = rep_mid.?;
            try lf.writer().print(
                "{{\"step\":{d},\"tokens\":{d},\"loss\":{d:.6},\"precision\":\"{s}\",\"optimizer\":\"{s}\"}}\n",
                .{ global_step, toks_seen, r.loss, @tagName(precision), @tagName(optimizer) },
            );
        }
    }
    if (timer_running) {
        total_train_ms += @as(f64, hal.osai_cuda_timer_stop_ms(trainer.ctx));
    }
    const rep_end = try trainer.readStepReport();
    const optimizer_steps_total: u64 = @as(u64, start_step) + opt_steps_this_run;
    const batches_consumed_total: u64 = start_batch + batches_this_run;
    const val_loss_end = try evalValidation(allocator, &trainer, val_dir, eval_pin_in, eval_pin_tgt, bt, bt_bytes, batch, seq, eval_steps);
    if (val_loss_end) |vle| {
        if (log_file) |lf| {
            const toks_seen: u64 = batches_consumed_total * @as(u64, bt);
            try lf.writer().print(
                "{{\"step\":{d},\"tokens\":{d},\"val_loss\":{d:.6},\"precision\":\"{s}\",\"optimizer\":\"{s}\"}}\n",
                .{ optimizer_steps_total, toks_seen, vle, @tagName(precision), @tagName(optimizer) },
            );
        }
    }

    if (is_main_rank) {
        if (save_ckpt) |sc| {
            try trainer.saveCheckpointSafetensors(sc);
        }
        if (save_optim_path) |sop| {
            try trainer.saveOptimSafetensorsWithCursor(sop, batches_consumed_total);
        }
    }

    var loader_batches: u64 = 0;
    var loader_stall_ns: u64 = 0;
    if (build_opts.enable_rust_loader) {
        if (rust_loader_ptr) |lp| {
            const lhal = @import("hal/loader.zig");
            lhal.zeller_loader_stats(@ptrCast(lp), &loader_batches, null, &loader_stall_ns);
        }
    }

    const step_ms = total_train_ms / @as(f64, @floatFromInt(@max(steps, 1)));
    const toks_per_step: f64 = @floatFromInt(bt);
    const tok_per_s = toks_per_step / (step_ms / 1000.0);
    const flops_per_step = cfg.trainFlopsPerToken(seq) * toks_per_step;
    const tflops = flops_per_step / (step_ms * 1e9);
    const peak_bf16 = peakTflopsForGpu(gpu_name, .bf16);
    const peak_cur = peakTflopsForGpu(gpu_name, precision);
    const mfu_bf16_pct = 100.0 * tflops / peak_bf16;
    const mfu_cur_pct = 100.0 * tflops / peak_cur;
    const ms = trainer.mem_stats;

    try stdout.print(
        "{{\"engine\":\"zeller\",\"gpu\":\"{s}\",\"sm\":\"sm_{d}{d}\",\"preset\":\"{s}\",\"data_source\":\"{s}\",\"total_params\":{d},\"active_params\":{d},\"effective_layers\":{d},\"batch\":{d},\"seq\":{d},\"precision\":\"{s}\",\"fp4_native\":{},\"fp4_rht\":{},\"fp4_sr\":{},\"fp4_2d_weights\":{},\"optimizer\":\"{s}\",\"attn\":\"{s}\",\"cce\":{},",
        .{
            gpu_name,
            sm_maj,
            sm_min,
            cfg.name,
            data_source,
            cfg.totalParams(),
            cfg.activeNonEmbedParams(),
            cfg.effectiveLayers(),
            batch,
            seq,
            @tagName(precision),
            fp4_native,
            fp4_rht,
            fp4_sr or fp4_sr_all,
            fp4_2d_weights,
            @tagName(optimizer),
            if (use_wmma_attn) "wmma" else "scalar",
            use_cce,
        },
    );
    try stdout.print(
        "\"cuda_graph\":{},\"fused_bwd_opt\":{},\"steps\":{d},\"timed_steps\":{d},\"warmup_steps\":{d},\"capture_warmup_opt_steps\":{d},\"start_step\":{d},\"start_batch\":{d},\"optimizer_steps_this_run\":{d},\"optimizer_steps_total\":{d},\"batches_consumed_total\":{d},\"step_ms\":{d:.3},\"tok_per_s\":{d:.1},\"achieved_tflops\":{d:.2},\"mfu_vs_bf16_pct\":{d:.2},\"mfu_vs_precision_pct\":{d:.2},\"slab_mb\":{d:.2},\"grads_mb\":{d:.2},\"opt_mb\":{d:.2},\"scratch_mb\":{d:.2},\"scratch_savings_pct\":{d:.1},\"loss_start\":{d:.4},\"loss_end\":{d:.4},\"rust_loader_batches\":{d},\"rust_loader_stall_ms\":{d:.3}",
        .{
            use_cuda_graph,
            fused_bwd_opt,
            steps,
            steps,
            warmup,
            capture_warmup_opt_steps,
            start_step,
            start_batch,
            opt_steps_this_run,
            optimizer_steps_total,
            batches_consumed_total,
            step_ms,
            tok_per_s,
            tflops,
            mfu_bf16_pct,
            mfu_cur_pct,
            @as(f64, @floatFromInt(ms.total_slab_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.grads_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.opt_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.scratch_high_water_bytes)) / (1024.0 * 1024.0),
            ms.scratch_savings_pct,
            rep_start.loss,
            rep_end.loss,
            loader_batches,
            @as(f64, @floatFromInt(loader_stall_ns)) / 1e6,
        },
    );
    const sub1x_stats = try trainer.readSub1xStats();
    const split_opt: ?tr.TimingBreakdown = if (profile_split) try trainer.profileStepBreakdown(3) else null;

    if (val_loss_start) |vls| {
        try stdout.print(",\"val_loss_start\":{d:.4}", .{vls});
    }
    if (val_loss_end) |vle| {
        try stdout.print(",\"val_loss_end\":{d:.4}", .{vle});
        if (val_bpt > 0.0) {
            const val_bpb = @as(f64, vle) / @log(@as(f64, 2.0)) / val_bpt;
            try stdout.print(",\"val_bpb_end\":{d:.5}", .{val_bpb});
        }
    }
    try stdout.print(
        ",\"mlp_act\":\"{s}\",\"sub1x_bwd\":{},\"sub1x_alpha\":{d:.3},\"bwd_prec\":\"{s}\",\"attn_dw_stride\":{d}",
        .{ @tagName(mlp_act), sub1x_bwd, sub1x_alpha, @tagName(bwd_prec), attn_dw_stride },
    );
    if (sub1x_stats.elem_sum > 0) {
        const nnz_pct = 100.0 * @as(f64, @floatFromInt(sub1x_stats.nnz_sum)) / @as(f64, @floatFromInt(sub1x_stats.elem_sum));
        try stdout.print(
            ",\"sub1x_nnz_pct\":{d:.3},\"sub1x_csr_hits\":{d},\"sub1x_csc_hits\":{d},\"sub1x_dense_hits\":{d}",
            .{ nnz_pct, sub1x_stats.csr_hits, sub1x_stats.csc_hits, sub1x_stats.dense_hits },
        );
    }
    if (split_opt) |sp| {
        const b_f_ms = if (sp.fwd_ms > 0.0) sp.bwd_ms / sp.fwd_ms else 0.0;
        const d_f: f64 = @floatFromInt(cfg.d_model);
        const ff_f: f64 = @floatFromInt(cfg.d_ff);
        const qd_f: f64 = @floatFromInt(cfg.qDim());
        const kvd_f: f64 = @floatFromInt(cfg.kvDim());
        const l_f: f64 = @floatFromInt(cfg.effectiveLayers());
        const v_f: f64 = @floatFromInt(cfg.vocab_size);
        const s_f: f64 = @floatFromInt(seq);
        const mlp_w: f64 = if (mlp_act == .relu2) (2.0 * d_f * ff_f) else (3.0 * d_f * ff_f);
        const attn_w: f64 = d_f * (qd_f + 2.0 * kvd_f) + qd_f * d_f;
        const attn_fl_fwd: f64 = 4.0 * l_f * qd_f * s_f;
        const fwd_fl: f64 = 2.0 * (l_f * (attn_w + mlp_w) + v_f * d_f) + attn_fl_fwd;
        const sp_ratio: f64 = if (sub1x_bwd and sub1x_stats.elem_sum > 0)
            @as(f64, @floatFromInt(sub1x_stats.nnz_sum)) / @as(f64, @floatFromInt(sub1x_stats.elem_sum))
        else
            1.0;
        const stride_f: f64 = @floatFromInt(attn_dw_stride);
        const bwd_attn_w_fl: f64 = 2.0 * l_f * attn_w * (1.0 + 1.0 / stride_f);
        const bwd_mlp_fl: f64 = if (sub1x_bwd and mlp_act == .relu2)
            ((4.0 * d_f * ff_f * 2.0) + @max(@as(f64, 0.0), l_f - 1.0) * (6.0 * d_f * ff_f * sp_ratio))
        else
            (4.0 * l_f * mlp_w);
        const bwd_fl: f64 = bwd_attn_w_fl + bwd_mlp_fl + 4.0 * v_f * d_f + 2.0 * attn_fl_fwd;
        const b_f_fl = if (fwd_fl > 0.0) bwd_fl / fwd_fl else 0.0;
        try stdout.print(
            ",\"fwd_ms\":{d:.3},\"bwd_ms\":{d:.3},\"opt_ms\":{d:.3},\"bwd_fwd_ms\":{d:.3},\"bwd_fwd_flops\":{d:.3}",
            .{ sp.fwd_ms, sp.bwd_ms, sp.opt_ms, b_f_ms, b_f_fl },
        );
    }
    if (cooldown_switched) {
        try stdout.print(",\"fp4_cooldown_start_step\":{d}", .{cooldown_start_step + 1});
    }
    if (enable_nvml) {
        var nvml: dist_hal.OsaiNvmlSample = .{};
        if (dist_hal.osai_nvml_sample(active_device, &nvml) == 0 and nvml.valid != 0) {
            try stdout.print(
                ",\"power_watts\":{d:.1},\"temp_c\":{d:.1},\"sm_clock_mhz\":{d},\"gpu_util_pct\":{d},\"mem_used_gb\":{d:.2}",
                .{ nvml.power_watts, nvml.temp_c, nvml.sm_clock_mhz, nvml.gpu_util_pct, @as(f64, @floatFromInt(nvml.mem_used_bytes)) / 1e9 },
            );
        }
    }
    try stdout.print("}}\n", .{});
}

test {
    _ = @import("core/arena.zig");
    _ = @import("core/arch_spec.zig");
    _ = @import("core/config.zig");
    _ = @import("core/safetensors.zig");
    _ = @import("core/safetensors_writer.zig");
    _ = @import("core/tokenizer.zig");
    _ = @import("serve/openai_http.zig");
    _ = @import("hal/dist.zig");
    _ = @import("hal/infer.zig");
    _ = @import("hal/infer_fast.zig");
    _ = @import("hal/inkling_infer.zig");
    _ = @import("hal/tt.zig");
    _ = @import("hal/tt_infer.zig");
    _ = @import("model/inkling2.zig");
}
