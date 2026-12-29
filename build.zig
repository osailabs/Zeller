const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const enable_cuda = b.option(bool, "cuda", "Link pre-compiled native CUDA/cuBLASLt kernels") orelse false;
    const enable_rust_loader = b.option(bool, "rust_loader", "Link Rust async token-shard prefetcher (libzeller_loader.a)") orelse false;
    const cuda_home = b.option([]const u8, "cuda_home", "CUDA toolkit root directory") orelse "/usr/local/cuda";
    const cuda_obj = b.option([]const u8, "cuda_obj", "Path to compiled osai_kernels.o") orelse "build/osai_kernels.o";

    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_cuda", enable_cuda);
    build_options.addOption(bool, "enable_rust_loader", enable_rust_loader);

    const exe = b.addExecutable(.{
        .name = "zeller",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe.root_module.addOptions("build_options", build_options);

    if (enable_cuda) {
        exe.addObjectFile(b.path(cuda_obj));
        exe.addObjectFile(b.path("build/osai_wmma_attn.o"));
        exe.addObjectFile(b.path("build/osai_normuon.o"));
        exe.addObjectFile(b.path("build/osai_fast_ops.o"));
        exe.addObjectFile(b.path("build/osai_fp8_fast.o"));
        exe.addObjectFile(b.path("build/osai_fp4.o"));
        exe.addObjectFile(b.path("build/osai_cce.o"));
        exe.addObjectFile(b.path("build/osai_moe.o"));
        exe.addObjectFile(b.path("build/osai_arch.o"));
        exe.addObjectFile(b.path("build/osai_inkling_ops.o"));
        exe.addObjectFile(b.path("build/osai_rpb_attn.o"));
        exe.addObjectFile(b.path("build/osai_dist.o"));
        exe.addObjectFile(b.path("build/osai_decode_attn.o"));
        exe.addObjectFile(b.path("build/osai_moe_fp4.o"));
        exe.addObjectFile(b.path("build/osai_sub1x_bwd.o"));
        exe.addObjectFile(b.path("build/osai_inkling_infer.o"));
        exe.addObjectFile(b.path("build/osai_infer_fast.o"));
        exe.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_home}) });
        exe.linkSystemLibrary("cudart");
        exe.linkSystemLibrary("cublasLt");
        exe.linkSystemLibrary("cublas");
        exe.linkSystemLibrary("stdc++");
        if (target.result.os.tag == .linux) {
            exe.linkSystemLibrary("dl");
        }
        exe.linkLibC();
    }
    if (enable_rust_loader) {
        exe.addObjectFile(b.path("loaders/rust/target/release/libzeller_loader.a"));
        exe.linkSystemLibrary("pthread");
        exe.linkSystemLibrary("dl");
        exe.linkLibC();
    }

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run zeller");
    run_step.dependOn(&run_cmd.step);

    const unit_tests = b.addTest(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    unit_tests.root_module.addOptions("build_options", build_options);
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run pure-Zig CPU unit tests");
    test_step.dependOn(&run_tests.step);
}
