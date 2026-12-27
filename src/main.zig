//! Zeller CLI — Zero-Python Zig + Native CUDA/cuBLASLt Trainer & Parity Harness.

const std = @import("std");
const build_opts = @import("build_options");
const cfg_mod = @import("core/config.zig");

const ModelConfig = cfg_mod.ModelConfig;
const Precision = cfg_mod.Precision;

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

    if (!build_opts.enable_cuda) {
        try stdout.print("Zeller built in CPU-only mode (run `zig build test` or `bash scripts/build_cuda.sh` on a CUDA machine).\n", .{});
        return;
    }

    const hal = @import("hal/cuda.zig");
    const tr = @import("model/transformer.zig");

    var preset: []const u8 = "frontier350m";
    var batch: usize = 8;
    var seq: usize = 1024;
    var steps: usize = 30;
    var warmup: usize = 5;
    var precision: Precision = .bf16;
    var fp4_rht: bool = false;
    var fp4_sr: bool = false;
    var fp4_sr_all: bool = false;
    var fp4_2d_weights: bool = false;
    var fp4_emulate: bool = false;
    var optimizer: tr.OptimizerKind = .adamw;
    var use_wmma_attn: bool = true;
    var use_cuda_graph: bool = true;
    var fused_bwd_opt: bool = false;
    var lr: f32 = 3e-4;
    var muon_lr: f32 = 1e-2;
    var parity_file: ?[]const u8 = null;
    var data_dir: ?[]const u8 = null;

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--preset")) {
            preset = args.next() orelse return error.MissingArgValue;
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
        } else if (std.mem.eql(u8, arg, "--rht") or std.mem.eql(u8, arg, "--fp4-rht")) {
            fp4_rht = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--sr") or std.mem.eql(u8, arg, "--fp4-sr")) {
            fp4_sr = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--fp4-sr-all")) {
            fp4_sr_all = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--fp4-2d-weights") or std.mem.eql(u8, arg, "--block-2d-w")) {
            fp4_2d_weights = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--fp4-emulate")) {
            fp4_emulate = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--optimizer")) {
            const o_str = args.next() orelse return error.MissingArgValue;
            optimizer = if (std.mem.eql(u8, o_str, "normuon")) .normuon else .adamw;
        } else if (std.mem.eql(u8, arg, "--attn")) {
            const a_str = args.next() orelse return error.MissingArgValue;
            use_wmma_attn = !std.mem.eql(u8, a_str, "scalar");
        } else if (std.mem.eql(u8, arg, "--cuda-graph")) {
            use_cuda_graph = !std.mem.eql(u8, args.next() orelse "1", "0");
        } else if (std.mem.eql(u8, arg, "--fused-bwd-opt")) {
            fused_bwd_opt = std.mem.eql(u8, args.next() orelse "0", "1");
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--muon-lr")) {
            muon_lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--parity-file")) {
            parity_file = args.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--data-dir")) {
            data_dir = args.next() orelse return error.MissingArgValue;
        }
    }

    const cfg = try ModelConfig.fromPreset(preset);
    var gpu_name_buf: [128]u8 = std.mem.zeroes([128]u8);
    var sm_maj: c_int = 0;
    var sm_min: c_int = 0;
    var sm_cnt: c_int = 0;
    var vram_gb: f64 = 0.0;
    hal.osai_cuda_device_info(0, &gpu_name_buf, gpu_name_buf.len, &sm_maj, &sm_min, &sm_cnt, &vram_gb);
    const gpu_name = std.mem.sliceTo(&gpu_name_buf, 0);

    var trainer = try tr.ZellerTrainer.init(allocator, cfg, .{
        .batch = batch,
        .seq = seq,
        .precision = precision,
        .fp4_rht = fp4_rht,
        .fp4_sr = fp4_sr,
        .fp4_sr_all = fp4_sr_all,
        .fp4_2d_weights = fp4_2d_weights,
        .fp4_emulate = fp4_emulate,
        .optimizer = optimizer,
        .use_wmma_attn = use_wmma_attn,
        .use_cuda_graph = use_cuda_graph,
        .fused_bwd_opt = fused_bwd_opt,
        .lr = lr,
        .muon_lr = muon_lr,
    });
    defer trainer.deinit();
    const fp4_native = (precision.isFp4() and !fp4_emulate and precision != .blockfp4 and hal.osai_fp4_device_supports_native(0) != 0);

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

    // Optional Rust zero-Python async token-shard prefetcher + pinned host buffers
    const bt = batch * seq;
    const bt_bytes = bt * @sizeOf(u32);
    var rust_loader_ptr: ?*anyopaque = null;
    var pin_in: ?[*]u32 = null;
    var pin_tgt: ?[*]u32 = null;
    defer {
        if (pin_in) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (pin_tgt) |p| hal.osai_cuda_free_host_pinned(@ptrCast(p));
        if (build_opts.enable_rust_loader) {
            const lhal = @import("hal/loader.zig");
            if (rust_loader_ptr) |lp| lhal.zeller_loader_destroy(@ptrCast(lp));
        }
    }
    if (build_opts.enable_rust_loader) {
        if (data_dir) |dd| {
            const lhal = @import("hal/loader.zig");
            const dd_z = try allocator.dupeZ(u8, dd);
            defer allocator.free(dd_z);
            const path_arr = [_][*:0]const u8{dd_z.ptr};
            const lp = lhal.zeller_loader_create(&path_arr, 1, batch, seq, 8, 42) orelse return error.RustLoaderInitFailed;
            rust_loader_ptr = @ptrCast(lp);
            pin_in = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
            pin_tgt = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt_bytes) orelse return error.CudaOutOfMemory));
        }
    }

    const feedBatch = struct {
        fn call(t_ref: *tr.ZellerTrainer, lp_opt: ?*anyopaque, p_in: ?[*]u32, p_tgt: ?[*]u32, nbytes: usize) !void {
            if (!build_opts.enable_rust_loader) return;
            const lp = lp_opt orelse return;
            const lhal = @import("hal/loader.zig");
            const rc = lhal.zeller_loader_next_batch(@ptrCast(lp), p_in.?, p_tgt.?);
            if (rc != 0) return error.RustLoaderReadFailed;
            try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.input_ids.ptrAt(t_ref.slab_base), @ptrCast(p_in.?), nbytes));
            try hal.check(hal.osai_cuda_memcpy_h2d_async(t_ref.ctx, t_ref.target_ids.ptrAt(t_ref.slab_base), @ptrCast(p_tgt.?), nbytes));
        }
    }.call;

    // Benchmark / Training Mode
    try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt_bytes);
    if (use_cuda_graph) {
        try trainer.captureGraph();
    }
    for (0..warmup) |_| {
        try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt_bytes);
        try trainer.runStep();
    }
    try hal.check(hal.osai_cuda_sync(trainer.ctx));
    const rep_start = try trainer.readStepReport();

    try hal.check(hal.osai_cuda_timer_start(trainer.ctx));
    for (0..steps) |_| {
        try feedBatch(&trainer, rust_loader_ptr, pin_in, pin_tgt, bt_bytes);
        try trainer.runStep();
    }
    const elapsed_ms = hal.osai_cuda_timer_stop_ms(trainer.ctx);
    const rep_end = try trainer.readStepReport();

    var loader_batches: u64 = 0;
    var loader_stall_ns: u64 = 0;
    if (build_opts.enable_rust_loader) {
        if (rust_loader_ptr) |lp| {
            const lhal = @import("hal/loader.zig");
            lhal.zeller_loader_stats(@ptrCast(lp), &loader_batches, null, &loader_stall_ns);
        }
    }

    const step_ms = @as(f64, elapsed_ms) / @as(f64, @floatFromInt(steps));
    const toks_per_step: f64 = @floatFromInt(batch * seq);
    const tok_per_s = toks_per_step / (step_ms / 1000.0);
    const flops_per_step = cfg.trainFlopsPerToken(seq) * toks_per_step;
    const tflops = flops_per_step / (step_ms * 1e9);
    const peak_bf16 = peakTflopsForGpu(gpu_name, .bf16);
    const peak_cur = peakTflopsForGpu(gpu_name, precision);
    const mfu_bf16_pct = 100.0 * tflops / peak_bf16;
    const mfu_cur_pct = 100.0 * tflops / peak_cur;
    const ms = trainer.mem_stats;

    try stdout.print(
        "{{\"engine\":\"zeller\",\"gpu\":\"{s}\",\"sm\":\"sm_{d}{d}\",\"preset\":\"{s}\",\"total_params\":{d},\"active_params\":{d},\"effective_layers\":{d},\"batch\":{d},\"seq\":{d},\"precision\":\"{s}\",\"fp4_native\":{},\"fp4_rht\":{},\"fp4_sr\":{},\"fp4_2d_weights\":{},\"optimizer\":\"{s}\",\"attn\":\"{s}\",",
        .{
            gpu_name,
            sm_maj,
            sm_min,
            cfg.name,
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
        },
    );
    try stdout.print(
        "\"cuda_graph\":{},\"fused_bwd_opt\":{},\"steps\":{d},\"step_ms\":{d:.3},\"tok_per_s\":{d:.1},\"achieved_tflops\":{d:.2},\"mfu_vs_bf16_pct\":{d:.2},\"mfu_vs_precision_pct\":{d:.2},\"slab_mb\":{d:.2},\"grads_mb\":{d:.2},\"opt_mb\":{d:.2},\"scratch_mb\":{d:.2},\"scratch_savings_pct\":{d:.1},\"loss_start\":{d:.4},\"loss_end\":{d:.4},\"rust_loader_batches\":{d},\"rust_loader_stall_ms\":{d:.3}}}\n",
        .{
            use_cuda_graph,
            fused_bwd_opt,
            steps,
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
}

test {
    _ = @import("core/arena.zig");
    _ = @import("core/config.zig");
    _ = @import("core/safetensors.zig");
}
