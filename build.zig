const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const enable_cuda = b.option(bool, "cuda", "Link pre-compiled native CUDA/cuBLASLt kernels") orelse false;
    const cuda_home = b.option([]const u8, "cuda_home", "CUDA toolkit root directory") orelse "/usr/local/cuda";
    const cuda_obj = b.option([]const u8, "cuda_obj", "Path to compiled osai_kernels.o") orelse "build/osai_kernels.o";

    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_cuda", enable_cuda);

    const exe = b.addExecutable(.{
        .name = "zeller",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe.root_module.addOptions("build_options", build_options);

    if (enable_cuda) {
        exe.addObjectFile(b.path(cuda_obj));
        exe.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_home}) });
        exe.linkSystemLibrary("cudart");
        exe.linkSystemLibrary("cublasLt");
        exe.linkSystemLibrary("cublas");
        exe.linkSystemLibrary("stdc++");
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
