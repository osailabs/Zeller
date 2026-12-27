// Native zero-Python Tenstorrent Blackhole (p150a) HAL for Zeller.
// Compiled into libosai_tt.so against libtt_metal.so + _ttnncpp.so.
// Pure C ABI boundary: zero C++ exceptions may escape extern "C" functions.

#include "osai_tt.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/spec/layout/layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <hostdevcommon/kernel_structs.h>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/repeat_interleave/repeat_interleave.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/embedding_backward/embedding_backward.hpp>
#include <ttnn/operations/experimental/transformer/rotate_half/rotate_half.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm.hpp>
#include <ttnn/operations/moreh/moreh_softmax_backward/moreh_softmax_backward.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>

namespace tt_m = tt::tt_metal;
namespace tt_d = tt::tt_metal::distributed;

namespace {

thread_local std::string g_last_error;

void set_error(const char* fn, const std::string& msg) {
    g_last_error = std::string(fn) + ": " + msg;
    std::fprintf(stderr, "[osai_tt] %s\n", g_last_error.c_str());
}

void clear_error() {
    g_last_error.clear();
}

int map_exception(const char* fn, const std::exception& e) {
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr) {
        set_error(fn, std::string("OOM: ") + e.what());
        return OSAI_TT_ERR_OOM;
    }
    set_error(fn, e.what());
    return OSAI_TT_ERR_RUNTIME;
}

bool dir_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void ensure_runtime_env() {
    if (const char* cur = std::getenv("TT_METAL_RUNTIME_ROOT"); cur && cur[0] != '\0' && dir_exists(cur)) {
        return;
    }
    if (const char* home = std::getenv("TT_METAL_HOME"); home && home[0] != '\0' && dir_exists(home)) {
        ::setenv("TT_METAL_RUNTIME_ROOT", home, 1);
        return;
    }
    // Derive ttnn root relative to libtt_metal.so (<root>/build/lib/libtt_metal.so)
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(static_cast<tt_m::Program (*)()>(&tt_m::CreateProgram)), &info) != 0 &&
        info.dli_fname != nullptr) {
        std::filesystem::path p(info.dli_fname);
        auto root = p.parent_path().parent_path().parent_path();
        if (dir_exists((root / "tt_metal").string())) {
            ::setenv("TT_METAL_RUNTIME_ROOT", root.string().c_str(), 1);
            return;
        }
    }
    const char* fallback = "/opt/venv/lib/python3.10/site-packages/ttnn";
    if (dir_exists(std::string(fallback) + "/tt_metal")) {
        ::setenv("TT_METAL_RUNTIME_ROOT", fallback, 1);
    }
}

uint32_t float_to_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Preserve NaN payload cleanly; round-to-nearest-even otherwise
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
}

size_t product_shape(const uint32_t* shape, uint32_t rank) {
    size_t total = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        total *= static_cast<size_t>(shape[i]);
    }
    return total;
}

tt_m::DataType to_tt_dtype(int dtype, bool* ok) {
    *ok = true;
    switch (dtype) {
        case OSAI_TT_BF16:   return tt_m::DataType::BFLOAT16;
        case OSAI_TT_BFP8_B: return tt_m::DataType::BFLOAT8_B;
        case OSAI_TT_BFP4_B: return tt_m::DataType::BFLOAT4_B;
        case OSAI_TT_F32:    return tt_m::DataType::FLOAT32;
        default:
            *ok = false;
            return tt_m::DataType::INVALID;
    }
}

tt_m::MathFidelity to_tt_fidelity(int fidelity, bool* ok) {
    *ok = true;
    switch (fidelity) {
        case OSAI_TT_LOFI:  return tt_m::MathFidelity::LoFi;
        case OSAI_TT_HIFI2: return tt_m::MathFidelity::HiFi2;
        case OSAI_TT_HIFI3: return tt_m::MathFidelity::HiFi3;
        case OSAI_TT_HIFI4: return tt_m::MathFidelity::HiFi4;
        default:
            *ok = false;
            return tt_m::MathFidelity::Invalid;
    }
}

ttnn::ComputeKernelConfig make_compute_cfg(int fidelity, bool fp32_acc, bool approx_mode, bool packer_l1_acc = false) {
    bool ok = false;
    auto mf = to_tt_fidelity(fidelity, &ok);
    if (!ok) {
        mf = tt_m::MathFidelity::HiFi4;
    }
    ttnn::ComputeKernelConfig cfg{};
    cfg.math_fidelity = mf;
    cfg.math_approx_mode = approx_mode;
    cfg.fp32_dest_acc_en = fp32_acc;
    cfg.packer_l1_acc = packer_l1_acc;
    cfg.dst_full_sync_en = false;
    return cfg;
}

tt_m::MemoryConfig dram_interleaved_cfg() {
    return tt_m::MemoryConfig(tt_m::TensorMemoryLayout::INTERLEAVED, tt_m::BufferType::DRAM);
}

tt_m::MemoryConfig l1_interleaved_cfg() {
    return tt_m::MemoryConfig(tt_m::TensorMemoryLayout::INTERLEAVED, tt_m::BufferType::L1);
}

bool make_mem_config(
    tt_d::MeshDevice* device,
    int mem_layout,
    const std::vector<uint32_t>& shape,
    tt_m::MemoryConfig* out_cfg,
    std::string* err
) {
    if (mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED) {
        *out_cfg = dram_interleaved_cfg();
        return true;
    }
    if (mem_layout == OSAI_TT_MEM_L1_INTERLEAVED) {
        *out_cfg = l1_interleaved_cfg();
        return true;
    }
    if (mem_layout == OSAI_TT_MEM_DRAM_WIDTH_SHARDED) {
        if (shape.size() < 2) {
            *err = "DRAM width sharding requires rank >= 2";
            return false;
        }
        size_t k = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i) {
            k *= static_cast<size_t>(shape[i]);
        }
        size_t n = shape.back();
        constexpr size_t kTile = 32;
        size_t k_pad = ceil_div(k, kTile) * kTile;
        auto dg = device->dram_grid_size();
        size_t banks = static_cast<size_t>(dg.x) * static_cast<size_t>(dg.y);
        if (banks == 0) {
            *err = "Device reported 0 DRAM banks";
            return false;
        }
        size_t n_tiles = ceil_div(n, kTile);
        size_t shard_w = ceil_div(n_tiles, banks) * kTile;
        tt_m::CoreRangeSet dram_cores(tt_m::CoreRange(tt_m::CoreCoord(0, 0), tt_m::CoreCoord(dg.x - 1, dg.y - 1)));
        tt_m::ShardSpec spec(
            dram_cores,
            {static_cast<uint32_t>(k_pad), static_cast<uint32_t>(shard_w)},
            tt_m::ShardOrientation::ROW_MAJOR
        );
        *out_cfg = tt_m::MemoryConfig(tt_m::TensorMemoryLayout::WIDTH_SHARDED, tt_m::BufferType::DRAM, spec);
        return true;
    }
    *err = "Invalid mem_layout enum value";
    return false;
}

tt_m::Shape to_tt_shape(const std::vector<uint32_t>& shape) {
    ttsl::SmallVector<uint32_t> dims;
    dims.reserve(shape.size());
    for (uint32_t d : shape) {
        dims.push_back(d);
    }
    return tt_m::Shape(dims);
}

bool can_reuse_output(const ttnn::Tensor& expected_like, const OsaiTtTensor* out);

// ---- Direct Native tt-metalium Custom Tensix Kernel Source Strings ----
// Bypass ttnn op dispatch completely: explicit RISC-V dataflow + Tensix SFPU/FPU compute.

static constexpr const char* kSoftcapReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t src_addr    = get_arg_val<uint32_t>(0);
    uint32_t start_tile  = get_arg_val<uint32_t>(1);
    uint32_t num_tiles   = get_arg_val<uint32_t>(2);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr uint32_t kChunk = 4;
    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_reserve_back(cb_in, n);
        uint32_t l1_write_addr = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_tile(start_tile + done + i, src, l1_write_addr + i * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kSoftcapWriterSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t dst_addr    = get_arg_val<uint32_t>(0);
    uint32_t start_tile  = get_arg_val<uint32_t>(1);
    uint32_t num_tiles   = get_arg_val<uint32_t>(2);

    constexpr auto dst_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t kChunk = 4;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_wait_front(cb_out, n);
        uint32_t l1_read_addr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_tile(start_tile + done + i, dst, l1_read_addr + i * tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kSoftcapComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softcap.h"

void kernel_main() {
    uint32_t num_tiles       = get_arg_val<uint32_t>(0);
    uint32_t beta_bits       = get_arg_val<uint32_t>(1);
    uint32_t beta_recip_bits = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_in  = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t kChunk = 4;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    softcap_tile_init();

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_wait_front(cb_in, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_in, i, i);
            softcap_tile(i, beta_bits, beta_recip_bits);
        }
        tile_regs_commit();

        tile_regs_wait();
        cb_reserve_back(cb_out, n);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kAddReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t a_addr      = get_arg_val<uint32_t>(0);
    uint32_t b_addr      = get_arg_val<uint32_t>(1);
    uint32_t start_tile  = get_arg_val<uint32_t>(2);
    uint32_t num_tiles   = get_arg_val<uint32_t>(3);

    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_1;
    constexpr uint32_t kChunk = 4;
    const uint32_t tile_bytes = get_tile_size(cb_a);
    const auto a_acc = TensorAccessor(a_args, a_addr, tile_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, tile_bytes);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_reserve_back(cb_a, n);
        cb_reserve_back(cb_b, n);
        uint32_t a_l1 = get_write_ptr(cb_a);
        uint32_t b_l1 = get_write_ptr(cb_b);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t tid = start_tile + done + i;
            noc_async_read_tile(tid, a_acc, a_l1 + i * tile_bytes);
            noc_async_read_tile(tid, b_acc, b_l1 + i * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, n);
        cb_push_back(cb_b, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kAddComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_a   = tt::CBIndex::c_0;
    constexpr uint32_t cb_b   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t kChunk = 4;

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
    binary_tiles_init<true, EltwiseBinaryType::ELWADD>(cb_a, cb_b);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_wait_front(cb_a, n);
        cb_wait_front(cb_b, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            add_tiles(cb_a, cb_b, i, i, i);
        }
        tile_regs_commit();

        tile_regs_wait();
        cb_reserve_back(cb_out, n);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_a, n);
        cb_pop_front(cb_b, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kSiluMulComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/silu_glu.h"

void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_gate = tt::CBIndex::c_0;
    constexpr uint32_t cb_up   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;
    constexpr uint32_t kChunk  = 4;

    compute_kernel_hw_startup(cb_gate, cb_out);
    copy_init(cb_gate);
    silu_glu_tile_init();

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_wait_front(cb_gate, n);
        cb_wait_front(cb_up, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_gate, i, i);
            copy_tile(cb_up, i, kChunk + i);
            silu_glu_tile(i, kChunk + i, i);
        }
        tile_regs_commit();

        tile_regs_wait();
        cb_reserve_back(cb_out, n);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_gate, n);
        cb_pop_front(cb_up, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
)KERNEL";

static constexpr const char* kRmsNormReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t x_addr    = get_arg_val<uint32_t>(0);
    uint32_t w_addr    = get_arg_val<uint32_t>(1);
    uint32_t start_row = get_arg_val<uint32_t>(2);
    uint32_t num_rows  = get_arg_val<uint32_t>(3);
    uint32_t Wt        = get_arg_val<uint32_t>(4);

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const auto x_acc = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, tile_bytes);

    // Populate 1-tile reduction scaler filled with BF16 1.0f (0x3f80) once per core
    cb_reserve_back(cb_scaler, 1);
    volatile uint32_t* sc_ptr = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_scaler));
    constexpr uint32_t kOnesPair = 0x3f803f80u;
    const uint32_t words = tile_bytes >> 2;
    for (uint32_t i = 0; i < words; ++i) {
        sc_ptr[i] = kOnesPair;
    }
    cb_push_back(cb_scaler, 1);

    // Stream row 0 of x first so compute starts Pass 1a/1b immediately;
    // overlap weight row-0 slice fetch (128 B/tile instead of 2048 B/tile = 16x less DRAM traffic!)
    // behind Pass 1a/1b/2a since w is only consumed in Pass 2b.
    if (num_rows > 0) {
        cb_reserve_back(cb_x, Wt);
        uint32_t x_l1 = get_write_ptr(cb_x);
        const uint32_t row_tile = start_row * Wt;
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row_tile + t, x_acc, x_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
    }

    // Load only row 0 of Face 0 (bytes 0..63) and Face 1 (bytes 512..575) of each weight tile;
    // mul_tiles_bcast_rows reads strictly row 0 of Faces 0 and 1. (64-byte aligned for Blackhole DRAM.)
    cb_reserve_back(cb_w, Wt);
    uint32_t w_l1 = get_write_ptr(cb_w);
    for (uint32_t t = 0; t < Wt; ++t) {
        const uint32_t dst_tile = w_l1 + t * tile_bytes;
        noc_async_read(w_acc.get_noc_addr(t, 0u), dst_tile, 64u);
        noc_async_read(w_acc.get_noc_addr(t, 512u), dst_tile + 512u, 64u);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, Wt);

    // Stream remaining tile-rows of x from GDDR6 into double-buffered L1
    for (uint32_t r = 1; r < num_rows; ++r) {
        const uint32_t row_tile = (start_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        uint32_t x_l1 = get_write_ptr(cb_x);
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row_tile + t, x_acc, x_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
    }
}
)KERNEL";

static constexpr const char* kRmsNormWriterSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t out_addr  = get_arg_val<uint32_t>(0);
    uint32_t start_row = get_arg_val<uint32_t>(1);
    uint32_t num_rows  = get_arg_val<uint32_t>(2);
    uint32_t Wt        = get_arg_val<uint32_t>(3);

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t kChunk = 8;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_tile = (start_row + r) * Wt;
        uint32_t done = 0;
        while (done < Wt) {
            uint32_t n = Wt - done;
            if (n > kChunk) n = kChunk;
            cb_wait_front(cb_out, n);
            uint32_t l1_addr = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page(row_tile + done + i, out_acc, l1_addr + i * tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, n);
            done += n;
        }
    }
}
)KERNEL";

static constexpr const char* kRmsNormComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    uint32_t num_rows   = get_arg_val<uint32_t>(0);
    uint32_t Wt         = get_arg_val<uint32_t>(1);
    uint32_t inv_d_bits = get_arg_val<uint32_t>(2);
    uint32_t eps_bits   = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_tmp    = tt::CBIndex::c_3;  // stores x^2, then reused for x * rstd
    constexpr uint32_t cb_rstd   = tt::CBIndex::c_4;  // 1-tile row rsqrt(mean(x^2) + eps)
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;
    constexpr uint32_t kChunk    = 4;

    compute_kernel_hw_startup(cb_x, cb_x, cb_tmp);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Wt);

        // Pass 1a: cb_tmp[t] = x[t] * x[t] (all in L1)
        mul_init(cb_x, cb_x, false);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles(cb_x, cb_x, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);
        }

        // Pass 1b: row-sum in FP32 DST -> * (1/D) -> + eps -> rsqrt -> cb_rstd
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_scaler, cb_tmp);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_rstd);
        tile_regs_acquire();
        for (uint32_t t = 0; t < Wt; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, t, 0, 0);
        }
        reduce_uninit();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d_bits, VectorMode::C);
        add_unary_tile(0, eps_bits, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        tile_regs_commit();
        cb_pop_front(cb_tmp, Wt);

        tile_regs_wait();
        cb_reserve_back(cb_rstd, 1);
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);

        // Pass 2a: cb_tmp[t] = x[t] * rstd (reusing cb_tmp in L1, zero DRAM traffic)
        cb_wait_front(cb_rstd, 1);
        reconfig_data_format(cb_x, cb_rstd);
        mul_bcast_cols_init(cb_x, cb_rstd);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_cols(cb_x, cb_rstd, t + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);
        }
        cb_pop_front(cb_x, Wt);
        cb_pop_front(cb_rstd, 1);

        // Pass 2b: cb_out[t] = cb_tmp[t] * w[t] (broadcast row 0 of w; wait for w only here!)
        if (r == 0) cb_wait_front(cb_w, Wt);
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_tmp, cb_w);
        mul_bcast_rows_init(cb_tmp, cb_w);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_rows(cb_tmp, cb_w, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, n);
        }
        cb_pop_front(cb_tmp, Wt);
    }
}
)KERNEL";

struct CachedMetalKernel {
    tt_d::MeshWorkload workload;
    tt_m::KernelHandle reader_id = 0;
    tt_m::KernelHandle compute_id = 0;
    tt_m::KernelHandle writer_id = 0;
    tt_m::CoreRangeSet all_cores;
    tt_m::CoreRangeSet group_1;
    tt_m::CoreRangeSet group_2;
    uint32_t work_g1 = 0;
    uint32_t work_g2 = 0;
    uint32_t num_cores = 0;
};

static constexpr const char* kAdamwF32ReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t w_addr     = get_arg_val<uint32_t>(0);
    uint32_t g_addr     = get_arg_val<uint32_t>(1);
    uint32_t m_addr     = get_arg_val<uint32_t>(2);
    uint32_t v_addr     = get_arg_val<uint32_t>(3);
    uint32_t start_tile = get_arg_val<uint32_t>(4);
    uint32_t num_tiles  = get_arg_val<uint32_t>(5);

    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_m = tt::CBIndex::c_2;
    constexpr uint32_t cb_v = tt::CBIndex::c_3;

    const uint32_t f32_bytes  = get_tile_size(cb_w);
    const uint32_t bf16_bytes = get_tile_size(cb_g);

    const auto w_acc = TensorAccessor(w_args, w_addr, f32_bytes);
    const auto g_acc = TensorAccessor(g_args, g_addr, bf16_bytes);
    const auto m_acc = TensorAccessor(m_args, m_addr, f32_bytes);
    const auto v_acc = TensorAccessor(v_args, v_addr, f32_bytes);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_w, 1);
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_v, 1);
        noc_async_read_tile(tid, w_acc, get_write_ptr(cb_w));
        noc_async_read_tile(tid, g_acc, get_write_ptr(cb_g));
        noc_async_read_tile(tid, m_acc, get_write_ptr(cb_m));
        noc_async_read_tile(tid, v_acc, get_write_ptr(cb_v));
        noc_async_read_barrier();
        cb_push_back(cb_w, 1);
        cb_push_back(cb_g, 1);
        cb_push_back(cb_m, 1);
        cb_push_back(cb_v, 1);
    }
}
)KERNEL";

static constexpr const char* kAdamwF32WriterSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t w_addr     = get_arg_val<uint32_t>(0);
    uint32_t m_addr     = get_arg_val<uint32_t>(1);
    uint32_t v_addr     = get_arg_val<uint32_t>(2);
    uint32_t start_tile = get_arg_val<uint32_t>(3);
    uint32_t num_tiles  = get_arg_val<uint32_t>(4);

    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto m_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_w_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_m_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_18;

    const uint32_t f32_bytes = get_tile_size(cb_w_out);
    const auto w_acc = TensorAccessor(w_args, w_addr, f32_bytes);
    const auto m_acc = TensorAccessor(m_args, m_addr, f32_bytes);
    const auto v_acc = TensorAccessor(v_args, v_addr, f32_bytes);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_wait_front(cb_m_out, 1);
        cb_wait_front(cb_v_out, 1);
        cb_wait_front(cb_w_out, 1);
        noc_async_write_tile(tid, m_acc, get_read_ptr(cb_m_out));
        noc_async_write_tile(tid, v_acc, get_read_ptr(cb_v_out));
        noc_async_write_tile(tid, w_acc, get_read_ptr(cb_w_out));
        noc_async_write_barrier();
        cb_pop_front(cb_m_out, 1);
        cb_pop_front(cb_v_out, 1);
        cb_pop_front(cb_w_out, 1);
    }
}
)KERNEL";

static constexpr const char* kAdamwF32ComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/comp.h"

void kernel_main() {
    uint32_t num_tiles         = get_arg_val<uint32_t>(0);
    uint32_t beta1_bits        = get_arg_val<uint32_t>(1);
    uint32_t omb1_bits         = get_arg_val<uint32_t>(2);
    uint32_t beta2_bits        = get_arg_val<uint32_t>(3);
    uint32_t omb2_bits         = get_arg_val<uint32_t>(4);
    uint32_t inv_sqrt_bc2_bits = get_arg_val<uint32_t>(5);
    uint32_t eps_bits          = get_arg_val<uint32_t>(6);
    uint32_t step_size_bits    = get_arg_val<uint32_t>(7);
    uint32_t wd_factor_bits    = get_arg_val<uint32_t>(8);
    uint32_t lr_wd_bits        = get_arg_val<uint32_t>(9);
    uint32_t cautious_wd       = get_arg_val<uint32_t>(10);

    constexpr uint32_t cb_w     = tt::CBIndex::c_0;
    constexpr uint32_t cb_g     = tt::CBIndex::c_1;
    constexpr uint32_t cb_m     = tt::CBIndex::c_2;
    constexpr uint32_t cb_v     = tt::CBIndex::c_3;
    constexpr uint32_t cb_m_tmp = tt::CBIndex::c_4;
    constexpr uint32_t cb_v_tmp = tt::CBIndex::c_5;
    constexpr uint32_t cb_w_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_m_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_18;

    compute_kernel_hw_startup(cb_m, cb_m_out);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        // ---- Batch 1: m_new = beta1*m + (1-beta1)*g, v_new = beta2*v + (1-beta2)*g^2 ----
        cb_wait_front(cb_m, 1);
        cb_wait_front(cb_v, 1);
        cb_wait_front(cb_g, 1);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_m);
        copy_init(cb_m);
        copy_tile(cb_m, 0, 0);  // dst[0] = m
        copy_tile(cb_v, 0, 1);  // dst[1] = v

        reconfig_data_format_srca(cb_g);
        copy_init(cb_g);
        copy_tile(cb_g, 0, 2);  // dst[2] = g (unpacked BF16->FP32)

        mul_binary_tile_init();
        mul_binary_tile(2, 2, 3);  // dst[3] = g^2

        binop_with_scalar_tile_init();
        mul_unary_tile(0, beta1_bits);
        mul_unary_tile(2, omb1_bits);
        mul_unary_tile(1, beta2_bits);
        mul_unary_tile(3, omb2_bits);

        add_binary_tile_init();
        add_binary_tile(0, 2, 0);  // dst[0] = m_new
        add_binary_tile(1, 3, 1);  // dst[1] = v_new
        tile_regs_commit();

        cb_pop_front(cb_m, 1);
        cb_pop_front(cb_v, 1);
        cb_pop_front(cb_g, 1);

        tile_regs_wait();
        cb_reserve_back(cb_m_out, 1);
        cb_reserve_back(cb_v_out, 1);
        cb_reserve_back(cb_m_tmp, 1);
        cb_reserve_back(cb_v_tmp, 1);
        pack_tile(0, cb_m_out);
        pack_tile(1, cb_v_out);
        pack_tile(0, cb_m_tmp);
        pack_tile(1, cb_v_tmp);
        tile_regs_release();
        cb_push_back(cb_m_out, 1);
        cb_push_back(cb_v_out, 1);
        cb_push_back(cb_m_tmp, 1);
        cb_push_back(cb_v_tmp, 1);

        // ---- Batch 2: w_new = w * (1 - lr*wd) - step_size * m_new / (sqrt(v_new)*inv_sqrt_bc2 + eps) ----
        // Or with cautious_wd: decay only where upd * w > 0.
        cb_wait_front(cb_m_tmp, 1);
        cb_wait_front(cb_v_tmp, 1);
        cb_wait_front(cb_w, 1);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_m_tmp);
        copy_init(cb_m_tmp);
        copy_tile(cb_m_tmp, 0, 0);  // dst[0] = m_new
        copy_tile(cb_v_tmp, 0, 1);  // dst[1] = v_new
        copy_tile(cb_w, 0, 2);      // dst[2] = w

        sqrt_tile_init();
        sqrt_tile(1);  // dst[1] = sqrt(v_new)

        binop_with_scalar_tile_init();
        mul_unary_tile(1, inv_sqrt_bc2_bits);
        add_unary_tile(1, eps_bits);

        recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
        recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(1);

        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // dst[0] = m_new / denom

        binop_with_scalar_tile_init();
        mul_unary_tile(0, step_size_bits);  // dst[0] = step_size * m_new / denom = upd

        if (cautious_wd != 0u) {
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 3);  // dst[3] = upd * w
            gtz_tile_init();
            gtz_tile(3);               // dst[3] = (upd * w > 0) ? 1.0f : 0.0f
            mul_binary_tile_init();
            mul_binary_tile(3, 2, 3);  // dst[3] = mask * w
            binop_with_scalar_tile_init();
            mul_unary_tile(3, lr_wd_bits);
            sub_binary_tile_init();
            sub_binary_tile(2, 0, 2);
            sub_binary_tile(2, 3, 2);
        } else {
            binop_with_scalar_tile_init();
            mul_unary_tile(2, wd_factor_bits);
            sub_binary_tile_init();
            sub_binary_tile(2, 0, 2);
        }
        tile_regs_commit();

        cb_pop_front(cb_m_tmp, 1);
        cb_pop_front(cb_v_tmp, 1);
        cb_pop_front(cb_w, 1);

        tile_regs_wait();
        cb_reserve_back(cb_w_out, 1);
        pack_tile(2, cb_w_out);
        tile_regs_release();
        cb_push_back(cb_w_out, 1);
    }
}
)KERNEL";

static constexpr const char* kCePatchDataflowSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

static inline float bf16_to_f32_dev(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rn_dev(float x) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void kernel_main() {
    uint32_t s_addr   = get_arg_val<uint32_t>(0);
    uint32_t ds_addr  = get_arg_val<uint32_t>(1);
    uint32_t tgt_addr = get_arg_val<uint32_t>(2);
    uint32_t out_addr = get_arg_val<uint32_t>(3);
    uint32_t start_rt = get_arg_val<uint32_t>(4);
    uint32_t num_rt   = get_arg_val<uint32_t>(5);
    uint32_t c_len    = get_arg_val<uint32_t>(6);
    uint32_t vt       = get_arg_val<uint32_t>(7);
    uint32_t need_bwd = get_arg_val<uint32_t>(8);

    constexpr auto s_args   = TensorAccessorArgs<0>();
    constexpr auto ds_args  = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto tgt_args = TensorAccessorArgs<ds_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tgt_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_s   = tt::CBIndex::c_0;
    constexpr uint32_t cb_ds  = tt::CBIndex::c_1;
    constexpr uint32_t cb_tgt = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_3;

    const uint32_t s_tile_bytes  = get_tile_size(cb_s);
    const uint32_t ds_tile_bytes = get_tile_size(cb_ds);
    const uint32_t tgt_page_bytes = 32u * 4u;

    const auto s_acc   = TensorAccessor(s_args, s_addr, s_tile_bytes);
    const auto ds_acc  = TensorAccessor(ds_args, ds_addr, ds_tile_bytes);
    const auto tgt_acc = TensorAccessor(tgt_args, tgt_addr, tgt_page_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, tgt_page_bytes);

    cb_reserve_back(cb_s, 1);
    cb_reserve_back(cb_ds, 1);
    cb_reserve_back(cb_tgt, 1);
    cb_reserve_back(cb_out, 1);

    uint32_t l1_s   = get_write_ptr(cb_s);
    uint32_t l1_ds  = get_write_ptr(cb_ds);
    uint32_t l1_tgt = get_write_ptr(cb_tgt);
    uint32_t l1_out = get_write_ptr(cb_out);

    volatile uint16_t* s_ptr   = reinterpret_cast<volatile uint16_t*>(l1_s);
    volatile uint16_t* ds_ptr  = reinterpret_cast<volatile uint16_t*>(l1_ds);
    volatile uint32_t* tgt_ptr = reinterpret_cast<volatile uint32_t*>(l1_tgt);
    volatile float*    out_ptr = reinterpret_cast<volatile float*>(l1_out);

    for (uint32_t rti = 0; rti < num_rt; ++rti) {
        const uint32_t rt = start_rt + rti;
        const uint32_t base_r = rt * 32u;

        noc_async_read_page(rt, tgt_acc, l1_tgt);
        noc_async_read_barrier();

        for (uint32_t rr = 0; rr < 32u; ++rr) {
            const uint32_t r = base_r + rr;
            if (r >= c_len) {
                out_ptr[rr] = 0.0f;
                continue;
            }
            const uint32_t tok = tgt_ptr[rr];
            const uint32_t ct = tok >> 5;
            const uint32_t cc = tok & 31u;
            const uint32_t tile_id = rt * vt + ct;
            const uint32_t elem = ((rr >= 16u) ? 512u : 0u) + ((cc >= 16u) ? 256u : 0u) + ((rr & 15u) << 4) + (cc & 15u);

            noc_async_read_tile(tile_id, s_acc, l1_s);
            if (need_bwd != 0u) {
                noc_async_read_tile(tile_id, ds_acc, l1_ds);
            }
            noc_async_read_barrier();

            out_ptr[rr] = bf16_to_f32_dev(s_ptr[elem]);

            if (need_bwd != 0u) {
                float p_val = bf16_to_f32_dev(ds_ptr[elem]);
                ds_ptr[elem] = f32_to_bf16_rn_dev(p_val - 1.0f);
                noc_async_write_tile(tile_id, ds_acc, l1_ds);
                noc_async_write_barrier();
            }
        }
        noc_async_write_page(rt, out_acc, l1_out);
        noc_async_write_barrier();
    }
}
)KERNEL";

struct MetalKernelKey {
    uint32_t kind;   // 0 = softcap, 1 = add, 2 = silu_mul, 3 = rmsnorm, 4 = adamw_f32, 5 = ce_patch, 6 = swiglu_bwd, 7 = ce_bwd_softcap, 8 = rmsnorm_bwd
    uint32_t num_tiles;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t tile_bytes;
    uint32_t param;  // 0 for eltwise, Wt for rmsnorm/rmsnorm_bwd, cautious_wd for adamw_f32, ds_tile_bytes for ce_patch

    bool operator==(const MetalKernelKey& o) const {
        return kind == o.kind && num_tiles == o.num_tiles &&
               grid_x == o.grid_x && grid_y == o.grid_y &&
               tile_bytes == o.tile_bytes && param == o.param;
    }
};

struct MetalKernelKeyHash {
    size_t operator()(const MetalKernelKey& k) const {
        size_t h = std::hash<uint32_t>{}(k.kind);
        h ^= std::hash<uint32_t>{}(k.num_tiles) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.grid_x) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.grid_y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.tile_bytes) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.param) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct RopeTableKey {
    uint32_t max_seq = 0;
    uint32_t head_dim = 0;
    uint32_t theta_bits = 0;

    bool operator==(const RopeTableKey& o) const {
        return max_seq == o.max_seq && head_dim == o.head_dim && theta_bits == o.theta_bits;
    }
};

struct RopeTableKeyHash {
    size_t operator()(const RopeTableKey& k) const {
        size_t h = std::hash<uint32_t>{}(k.max_seq);
        h ^= std::hash<uint32_t>{}(k.head_dim) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.theta_bits) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct ZeroRmKey {
    uint32_t b = 0;
    uint32_t k = 0;
    uint32_t d = 0;

    bool operator==(const ZeroRmKey& o) const {
        return b == o.b && k == o.k && d == o.d;
    }
};

struct ZeroRmKeyHash {
    size_t operator()(const ZeroRmKey& z) const {
        size_t h = std::hash<uint32_t>{}(z.b);
        h ^= std::hash<uint32_t>{}(z.k) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(z.d) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct RopeTable {
    ttnn::Tensor cos_tile;     // [1, 1, max_seq, head_dim] TILE BF16 DRAM interleaved
    ttnn::Tensor sin_tile;     // [1, 1, max_seq, head_dim] TILE BF16 DRAM interleaved
    ttnn::Tensor neg_sin_tile; // [1, 1, max_seq, head_dim] TILE BF16 DRAM interleaved (exact bwd transpose)
    uint32_t max_seq = 0;
    uint32_t head_dim = 0;
};

}  // namespace

struct OsaiTtCtx {
    std::shared_ptr<tt_d::MeshDevice> device;
    int device_id = 0;
    bool in_trace_capture = false;
    uint32_t active_trace_id = 0;
    std::unordered_map<uint32_t, tt_d::MeshTraceId> traces;
    std::unordered_map<MetalKernelKey, std::shared_ptr<CachedMetalKernel>, MetalKernelKeyHash> metal_cache;
    // Cached lower-triangular causal attention masks [1, 1, T, T] keyed by T (BF16: 0 allowed, -1e4 masked)
    std::unordered_map<uint32_t, ttnn::Tensor> causal_masks;
    // Cached half-split RoPE cos/sin/-sin tables [1, 1, exact_seq, head_dim]
    std::unordered_map<RopeTableKey, RopeTable, RopeTableKeyHash> rope_tables;
    // Cached zero ROW_MAJOR BF16 strips [B, k, D] for zero-cross-batch ShortConv4 shifting
    std::unordered_map<ZeroRmKey, ttnn::Tensor, ZeroRmKeyHash> zero_rm_cache;
    // Keep temporary per-trace custom kernel workloads alive until trace release
    std::vector<std::shared_ptr<CachedMetalKernel>> trace_pinned_kernels;
};

struct OsaiTtTensor {
    ttnn::Tensor tensor;
    std::vector<uint32_t> logical_shape;
    int dtype = OSAI_TT_BF16;
    int mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
    bool initialized = false;
};

namespace {

bool can_reuse_output(const ttnn::Tensor& expected_like, const OsaiTtTensor* out) {
    if (!out || !out->initialized) return false;
    if (!out->tensor.is_allocated()) return false;
    if (out->tensor.dtype() != expected_like.dtype()) return false;
    if (out->tensor.layout() != expected_like.layout()) return false;
    if (out->tensor.logical_shape() != expected_like.logical_shape()) return false;
    if (out->tensor.memory_config() != expected_like.memory_config()) return false;
    return true;
}

bool tensor_num_tiles(const ttnn::Tensor& t, uint32_t* out_tiles) {
    if (t.layout() != tt_m::Layout::TILE) return false;
    const auto& ps = t.padded_shape();
    uint32_t rank = ps.rank();
    if (rank < 2) return false;
    uint64_t elems = 1;
    for (uint32_t i = 0; i < rank; ++i) {
        elems *= ps[i];
    }
    constexpr uint64_t kTileElems = 32 * 32;
    if (elems == 0 || (elems % kTileElems) != 0) return false;
    *out_tiles = static_cast<uint32_t>(elems / kTileElems);
    return true;
}

std::shared_ptr<CachedMetalKernel> build_softcap_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& in_buf,
    const tt_m::Buffer& out_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t tile_bytes = in_buf.page_size();
    constexpr uint32_t kCbTiles = 8;

    tt_m::CircularBufferConfig cb_in_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_in_cfg);

    tt_m::CircularBufferConfig cb_out_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_out_cfg);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(in_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(out_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kSoftcapReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kSoftcapWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kSoftcapComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

std::shared_ptr<CachedMetalKernel> build_add_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& a_buf,
    const tt_m::Buffer& b_buf,
    const tt_m::Buffer& out_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t tile_bytes = a_buf.page_size();
    constexpr uint32_t kCbTiles = 8;

    tt_m::CircularBufferConfig cb_a_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_a_cfg);

    tt_m::CircularBufferConfig cb_b_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_1, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_b_cfg);

    tt_m::CircularBufferConfig cb_out_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_out_cfg);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(a_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(b_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(out_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kAddReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kSoftcapWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = false;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kAddComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

std::shared_ptr<CachedMetalKernel> build_silu_mul_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& gate_buf,
    const tt_m::Buffer& up_buf,
    const tt_m::Buffer& out_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t tile_bytes = gate_buf.page_size();
    constexpr uint32_t kCbTiles = 16;

    tt_m::CircularBufferConfig cb_gate_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_gate_cfg);

    tt_m::CircularBufferConfig cb_up_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_1, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_up_cfg);

    tt_m::CircularBufferConfig cb_out_cfg =
        tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_out_cfg);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(gate_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(up_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(out_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kAddReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kSoftcapWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    // fp32_dest_acc_en = false gives 8 DST tiles per half-sync (4 gate + 4 up);
    // silu_glu_tile achieves <= 0.523 ULP on BF16 in either DEST mode on Blackhole.
    compute_cfg.fp32_dest_acc_en = false;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kSiluMulComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

std::shared_ptr<CachedMetalKernel> build_rmsnorm_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& x_buf,
    const tt_m::Buffer& w_buf,
    const tt_m::Buffer& out_buf,
    uint32_t mt,
    uint32_t wt
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, mt);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t tile_bytes = x_buf.page_size();
    // Double-buffer cb_x when 4*Wt tiles + overhead fit comfortably inside Blackhole's 1.5 MiB L1 SRAM
    const uint32_t x_cb_tiles = (4u * wt * tile_bytes + 64u * 1024u <= 1120u * 1024u) ? (2u * wt) : wt;
    constexpr uint32_t kOutCbTiles = 16u;

    tt_m::CircularBufferConfig cb_x_cfg =
        tt_m::CircularBufferConfig(x_cb_tiles * tile_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_0, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_x_cfg);

    tt_m::CircularBufferConfig cb_w_cfg =
        tt_m::CircularBufferConfig(wt * tile_bytes, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_1, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_w_cfg);

    tt_m::CircularBufferConfig cb_scaler_cfg =
        tt_m::CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_2, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_2, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_scaler_cfg);

    tt_m::CircularBufferConfig cb_tmp_cfg =
        tt_m::CircularBufferConfig(wt * tile_bytes, {{tt::CBIndex::c_3, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_3, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_tmp_cfg);

    tt_m::CircularBufferConfig cb_rstd_cfg =
        tt_m::CircularBufferConfig(tile_bytes, {{tt::CBIndex::c_4, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_4, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_rstd_cfg);

    tt_m::CircularBufferConfig cb_out_cfg =
        tt_m::CircularBufferConfig(kOutCbTiles * tile_bytes, {{tt::CBIndex::c_16, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_16, tile_bytes);
    tt_m::CreateCircularBuffer(program, all_cores, cb_out_cfg);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(x_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(w_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(out_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kRmsNormReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kRmsNormWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kRmsNormComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

static constexpr const char* kRmsNormBwdReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t x_addr    = get_arg_val<uint32_t>(0);
    uint32_t dy_addr   = get_arg_val<uint32_t>(1);
    uint32_t w_addr    = get_arg_val<uint32_t>(2);
    uint32_t start_row = get_arg_val<uint32_t>(3);
    uint32_t num_rows  = get_arg_val<uint32_t>(4);
    uint32_t Wt        = get_arg_val<uint32_t>(5);

    constexpr auto x_args  = TensorAccessorArgs<0>();
    constexpr auto dy_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args  = TensorAccessorArgs<dy_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_dy     = tt::CBIndex::c_1;
    constexpr uint32_t cb_w      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const auto x_acc  = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto dy_acc = TensorAccessor(dy_args, dy_addr, tile_bytes);
    const auto w_acc  = TensorAccessor(w_args, w_addr, tile_bytes);

    // Populate 1-tile reduction scaler filled with BF16 1.0f (0x3f80) once per core
    cb_reserve_back(cb_scaler, 1);
    volatile uint32_t* sc_ptr = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_scaler));
    constexpr uint32_t kOnesPair = 0x3f803f80u;
    const uint32_t words = tile_bytes >> 2;
    for (uint32_t i = 0; i < words; ++i) {
        sc_ptr[i] = kOnesPair;
    }
    cb_push_back(cb_scaler, 1);

    if (num_rows > 0) {
        const uint32_t row0_tile = start_row * Wt;
        // Stream x[0] first so compute begins Pass 1a/1b/2a immediately while dy[0] and w load.
        cb_reserve_back(cb_x, Wt);
        uint32_t x_l1 = get_write_ptr(cb_x);
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row0_tile + t, x_acc, x_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);

        cb_reserve_back(cb_dy, Wt);
        uint32_t dy_l1 = get_write_ptr(cb_dy);
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row0_tile + t, dy_acc, dy_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dy, Wt);

        // Fetch strictly row 0 of Face 0 (bytes 0..63) and Face 1 (bytes 512..575) of each w tile (64B aligned).
        cb_reserve_back(cb_w, Wt);
        uint32_t w_l1 = get_write_ptr(cb_w);
        for (uint32_t t = 0; t < Wt; ++t) {
            const uint32_t dst_tile = w_l1 + t * tile_bytes;
            noc_async_read(w_acc.get_noc_addr(t, 0u), dst_tile, 64u);
            noc_async_read(w_acc.get_noc_addr(t, 512u), dst_tile + 512u, 64u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, Wt);
    }

    for (uint32_t r = 1; r < num_rows; ++r) {
        const uint32_t row_tile = (start_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        uint32_t x_l1 = get_write_ptr(cb_x);
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row_tile + t, x_acc, x_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);

        cb_reserve_back(cb_dy, Wt);
        uint32_t dy_l1 = get_write_ptr(cb_dy);
        for (uint32_t t = 0; t < Wt; ++t) {
            noc_async_read_page(row_tile + t, dy_acc, dy_l1 + t * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dy, Wt);
    }
}
)KERNEL";

static constexpr const char* kRmsNormBwdWriterSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t dx_addr      = get_arg_val<uint32_t>(0);
    uint32_t dw_part_addr = get_arg_val<uint32_t>(1);
    uint32_t start_row    = get_arg_val<uint32_t>(2);
    uint32_t num_rows     = get_arg_val<uint32_t>(3);
    uint32_t Wt           = get_arg_val<uint32_t>(4);
    uint32_t core_id      = get_arg_val<uint32_t>(5);

    constexpr auto dx_args = TensorAccessorArgs<0>();
    constexpr auto dw_args = TensorAccessorArgs<dx_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_dx     = tt::CBIndex::c_16;
    constexpr uint32_t cb_dw_out = tt::CBIndex::c_17;
    constexpr uint32_t kChunk = 8;

    const uint32_t bf16_tile_bytes = get_tile_size(cb_dx);
    const uint32_t dw_page_bytes   = Wt * 128u;  // [num_cores, D] FP32 ROW_MAJOR: 32 * 4 = 128 B/tile
    const auto dx_acc = TensorAccessor(dx_args, dx_addr, bf16_tile_bytes);
    const auto dw_acc = TensorAccessor(dw_args, dw_part_addr, dw_page_bytes);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_tile = (start_row + r) * Wt;
        uint32_t done = 0;
        while (done < Wt) {
            uint32_t n = Wt - done;
            if (n > kChunk) n = kChunk;
            cb_wait_front(cb_dx, n);
            uint32_t l1_addr = get_read_ptr(cb_dx);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page(row_tile + done + i, dx_acc, l1_addr + i * bf16_tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_dx, n);
            done += n;
        }
    }

    if (num_rows > 0) {
        const uint64_t dw_row_base = dw_acc.get_noc_addr(core_id, 0u);
        for (uint32_t t = 0; t < Wt; ++t) {
            cb_wait_front(cb_dw_out, 1);
            uint32_t l1_addr = get_read_ptr(cb_dw_out);
            // FP32 tile layout: Face 0 row 0 = 16 floats (64B) @ +0, Face 1 row 0 = 16 floats (64B) @ +1024
            noc_async_write(l1_addr, dw_row_base + t * 128u, 64u);
            noc_async_write(l1_addr + 1024u, dw_row_base + t * 128u + 64u, 64u);
            noc_async_write_barrier();
            cb_pop_front(cb_dw_out, 1);
        }
    }
}
)KERNEL";

static constexpr const char* kRmsNormBwdComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    uint32_t num_rows   = get_arg_val<uint32_t>(0);
    uint32_t Wt         = get_arg_val<uint32_t>(1);
    uint32_t inv_d_bits = get_arg_val<uint32_t>(2);
    uint32_t eps_bits   = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_dy     = tt::CBIndex::c_1;
    constexpr uint32_t cb_w      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_xhat   = tt::CBIndex::c_4;
    constexpr uint32_t cb_dyw    = tt::CBIndex::c_5;
    constexpr uint32_t cb_tmp    = tt::CBIndex::c_6;
    constexpr uint32_t cb_rstd   = tt::CBIndex::c_7;
    constexpr uint32_t cb_proj   = tt::CBIndex::c_8;
    constexpr uint32_t cb_diff   = tt::CBIndex::c_9;
    constexpr uint32_t cb_dw_row = tt::CBIndex::c_10;  // Float32 [Wt]
    constexpr uint32_t cb_dw_acc = tt::CBIndex::c_11;  // Float32 [Wt + 1]
    constexpr uint32_t cb_dx     = tt::CBIndex::c_16;
    constexpr uint32_t cb_dw_out = tt::CBIndex::c_17;  // Float32 [4]
    constexpr uint32_t kChunk    = 4;

    compute_kernel_hw_startup(cb_x, cb_x, cb_tmp);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        if (r > 0) {
            reconfig_data_format(cb_x, cb_x);
            pack_reconfig_data_format(cb_tmp);
        }
        cb_wait_front(cb_x, Wt);

        // Pass 1a: cb_tmp[t] = x[t] * x[t]
        mul_init(cb_x, cb_x, false);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles(cb_x, cb_x, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);
        }

        // Pass 1b: rstd = rsqrt(mean(x^2) + eps) -> cb_rstd (FP32 DST -> VectorMode::C)
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_scaler, cb_tmp);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_rstd);
        tile_regs_acquire();
        for (uint32_t t = 0; t < Wt; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, t, 0, 0);
        }
        reduce_uninit();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d_bits, VectorMode::C);
        add_unary_tile(0, eps_bits, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        tile_regs_commit();
        cb_pop_front(cb_tmp, Wt);

        tile_regs_wait();
        cb_reserve_back(cb_rstd, 1);
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);

        // Pass 2a: cb_xhat[t] = x[t] * bcast_cols(rstd); keep cb_rstd for Pass 3c
        cb_wait_front(cb_rstd, 1);
        reconfig_data_format(cb_x, cb_rstd);
        mul_bcast_cols_init(cb_x, cb_rstd);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_cols(cb_x, cb_rstd, t + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_xhat, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_xhat);
            }
            tile_regs_release();
            cb_push_back(cb_xhat, n);
        }
        cb_pop_front(cb_x, Wt);

        // Pass 2b: cb_dyw[t] = dy[t] * bcast_rows(w[t])
        if (r == 0) cb_wait_front(cb_w, Wt);
        cb_wait_front(cb_dy, Wt);
        reconfig_data_format(cb_dy, cb_w);
        mul_bcast_rows_init(cb_dy, cb_w);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_rows(cb_dy, cb_w, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_dyw, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_dyw);
            }
            tile_regs_release();
            cb_push_back(cb_dyw, n);
        }

        // Pass 2c: cb_proj = mean((dy * w) * x_hat, dim=-1)
        cb_wait_front(cb_dyw, Wt);
        cb_wait_front(cb_xhat, Wt);
        reconfig_data_format(cb_dyw, cb_xhat);
        mul_init(cb_dyw, cb_xhat, false);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles(cb_dyw, cb_xhat, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);
        }
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_scaler, cb_tmp);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_proj);
        tile_regs_acquire();
        for (uint32_t t = 0; t < Wt; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, t, 0, 0);
        }
        reduce_uninit();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d_bits, VectorMode::C);
        tile_regs_commit();
        cb_pop_front(cb_tmp, Wt);
        tile_regs_wait();
        cb_reserve_back(cb_proj, 1);
        pack_tile(0, cb_proj);
        tile_regs_release();
        cb_push_back(cb_proj, 1);

        // Pass 3: dx[t] = rstd * (dyw[t] - xhat[t] * proj)
        cb_wait_front(cb_proj, 1);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;

            // 3a: cb_tmp = xhat * proj
            mul_bcast_cols_init(cb_xhat, cb_proj);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_cols(cb_xhat, cb_proj, t + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);

            // 3b: cb_diff = dyw - cb_tmp
            cb_wait_front(cb_tmp, n);
            sub_init(cb_dyw, cb_tmp);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                sub_tiles(cb_dyw, cb_tmp, t + i, i, i);
            }
            tile_regs_commit();
            cb_pop_front(cb_tmp, n);
            tile_regs_wait();
            cb_reserve_back(cb_diff, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_diff);
            }
            tile_regs_release();
            cb_push_back(cb_diff, n);

            // 3c: cb_dx = cb_diff * bcast_cols(rstd)
            cb_wait_front(cb_diff, n);
            mul_bcast_cols_init(cb_diff, cb_rstd);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles_bcast_cols(cb_diff, cb_rstd, i, 0, i);
            }
            tile_regs_commit();
            cb_pop_front(cb_diff, n);
            tile_regs_wait();
            cb_reserve_back(cb_dx, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_dx);
            }
            tile_regs_release();
            cb_push_back(cb_dx, n);
        }
        cb_pop_front(cb_dyw, Wt);
        cb_pop_front(cb_rstd, 1);
        cb_pop_front(cb_proj, 1);

        // Pass 4a: cb_tmp[t] = dy[t] * xhat[t] (both already in L1, zero DRAM traffic)
        mul_init(cb_dy, cb_xhat, false);
        for (uint32_t t = 0; t < Wt; t += kChunk) {
            uint32_t n = Wt - t;
            if (n > kChunk) n = kChunk;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles(cb_dy, cb_xhat, t + i, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_tmp, n);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, n);
        }
        cb_pop_front(cb_dy, Wt);
        cb_pop_front(cb_xhat, Wt);

        // Pass 4b: column-reduce each tile (32 rows -> row 0) in FP32 DST into F32 CB
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_scaler, cb_tmp);
        if (r == 0) {
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, cb_dw_acc);
            pack_reconfig_data_format(cb_dw_acc);
            for (uint32_t t = 0; t < Wt; ++t) {
                tile_regs_acquire();
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, t, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_dw_acc, 1);
                pack_tile(0, cb_dw_acc);
                tile_regs_release();
                cb_push_back(cb_dw_acc, 1);
            }
            reduce_uninit();
            cb_pop_front(cb_tmp, Wt);
        } else {
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, cb_dw_row);
            pack_reconfig_data_format(cb_dw_row);
            for (uint32_t t = 0; t < Wt; ++t) {
                tile_regs_acquire();
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, t, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_dw_row, 1);
                pack_tile(0, cb_dw_row);
                tile_regs_release();
                cb_push_back(cb_dw_row, 1);
            }
            reduce_uninit();
            cb_pop_front(cb_tmp, Wt);

            // Pass 4c: exact FP32 accumulation into cb_dw_acc (capacity Wt+1 => zero aliasing)
            reconfig_data_format_srca(cb_dw_acc);
            pack_reconfig_data_format(cb_dw_acc);
            for (uint32_t t = 0; t < Wt; ++t) {
                cb_wait_front(cb_dw_acc, 1);
                cb_wait_front(cb_dw_row, 1);
                tile_regs_acquire();
                copy_init(cb_dw_acc);
                copy_tile(cb_dw_acc, 0, 0);
                copy_tile(cb_dw_row, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                cb_pop_front(cb_dw_acc, 1);
                cb_pop_front(cb_dw_row, 1);
                tile_regs_wait();
                cb_reserve_back(cb_dw_acc, 1);
                pack_tile(0, cb_dw_acc);
                tile_regs_release();
                cb_push_back(cb_dw_acc, 1);
            }
        }
    }

    // Emit final per-core partial FP32 dw tiles to writer via cb_dw_out
    if (num_rows > 0) {
        reconfig_data_format_srca(cb_dw_acc);
        pack_reconfig_data_format(cb_dw_out);
        copy_init(cb_dw_acc);
        for (uint32_t t = 0; t < Wt; ++t) {
            cb_wait_front(cb_dw_acc, 1);
            tile_regs_acquire();
            copy_tile(cb_dw_acc, 0, 0);
            tile_regs_commit();
            cb_pop_front(cb_dw_acc, 1);
            tile_regs_wait();
            cb_reserve_back(cb_dw_out, 1);
            pack_tile(0, cb_dw_out);
            tile_regs_release();
            cb_push_back(cb_dw_out, 1);
        }
    }
}
)KERNEL";

std::shared_ptr<CachedMetalKernel> build_rmsnorm_bwd_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& x_buf,
    const tt_m::Buffer& dy_buf,
    const tt_m::Buffer& w_buf,
    const tt_m::Buffer& dx_buf,
    const tt_m::Buffer& dw_part_buf,
    uint32_t mt,
    uint32_t wt
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, mt);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t bf16_bytes = x_buf.page_size();
    const uint32_t f32_bytes = 4096u;
    const uint32_t fixed_bytes = 23u * bf16_bytes + 4u * f32_bytes;
    const uint32_t single_bytes = fixed_bytes + (6u * bf16_bytes + 2u * f32_bytes) * wt + f32_bytes;
    const bool dbl_buf = (single_bytes + 2u * wt * bf16_bytes <= 1120u * 1024u);
    const uint32_t io_tiles = dbl_buf ? (2u * wt) : wt;

    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles, uint32_t page_bytes, tt::DataFormat fmt) {
        tt_m::CircularBufferConfig cfg =
            tt_m::CircularBufferConfig(tiles * page_bytes, {{idx, fmt}}).set_page_size(idx, page_bytes);
        tt_m::CreateCircularBuffer(program, all_cores, cfg);
    };
    add_cb(tt::CBIndex::c_0, io_tiles, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_1, io_tiles, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_2, wt, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_3, 1u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_4, wt, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_5, wt, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_6, wt, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_7, 1u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_8, 1u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_9, 4u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_10, wt, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_11, wt + 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_16, 16u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_17, 4u, f32_bytes, tt::DataFormat::Float32);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(x_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(dy_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(w_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(dx_buf).append_to(writer_ctas);
    tt_m::TensorAccessorArgs(dw_part_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kRmsNormBwdReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kRmsNormBwdWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kRmsNormBwdComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

void update_rmsnorm_bwd_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t x_addr,
    uint32_t dy_addr,
    uint32_t w_addr,
    uint32_t dx_addr,
    uint32_t dw_part_addr,
    uint32_t wt,
    uint32_t inv_d_bits,
    uint32_t eps_bits
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t row_offset = 0;
    uint32_t core_id = 0;
    for (const auto& core : cores) {
        uint32_t rows = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {x_addr, dy_addr, w_addr, row_offset, rows, wt});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {dx_addr, dw_part_addr, row_offset, rows, wt, core_id});
        tt_m::SetRuntimeArgs(prog, ck.compute_id, core, {rows, wt, inv_d_bits, eps_bits});
        row_offset += rows;
        ++core_id;
    }
}

void update_rmsnorm_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t x_addr,
    uint32_t w_addr,
    uint32_t out_addr,
    uint32_t wt,
    uint32_t inv_d_bits,
    uint32_t eps_bits
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t row_offset = 0;
    for (const auto& core : cores) {
        uint32_t rows = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {x_addr, w_addr, row_offset, rows, wt});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {out_addr, row_offset, rows, wt});
        tt_m::SetRuntimeArgs(prog, ck.compute_id, core, {rows, wt, inv_d_bits, eps_bits});
        row_offset += rows;
    }
}

void update_softcap_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t in_addr,
    uint32_t out_addr,
    uint32_t beta_bits,
    uint32_t beta_recip_bits
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {in_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {out_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.compute_id, core, {work, beta_bits, beta_recip_bits});
        offset += work;
    }
}

void update_add_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t a_addr,
    uint32_t b_addr,
    uint32_t out_addr
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {a_addr, b_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {out_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.compute_id, core, {work});
        offset += work;
    }
}

std::shared_ptr<CachedMetalKernel> build_adamw_f32_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& w_buf,
    const tt_m::Buffer& g_buf,
    const tt_m::Buffer& m_buf,
    const tt_m::Buffer& v_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t f32_bytes = w_buf.page_size();
    const uint32_t bf16_bytes = g_buf.page_size();
    constexpr uint32_t kCbTiles = 2u;

    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles, uint32_t page_bytes, tt::DataFormat fmt) {
        tt_m::CircularBufferConfig cfg =
            tt_m::CircularBufferConfig(tiles * page_bytes, {{idx, fmt}}).set_page_size(idx, page_bytes);
        tt_m::CreateCircularBuffer(program, all_cores, cfg);
    };
    add_cb(tt::CBIndex::c_0, kCbTiles, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_1, kCbTiles, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_2, kCbTiles, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_3, kCbTiles, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_4, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_5, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_16, kCbTiles, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_17, kCbTiles, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_18, kCbTiles, f32_bytes, tt::DataFormat::Float32);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(w_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(g_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(m_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(v_buf).append_to(reader_ctas);

    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(w_buf).append_to(writer_ctas);
    tt_m::TensorAccessorArgs(m_buf).append_to(writer_ctas);
    tt_m::TensorAccessorArgs(v_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kAdamwF32ReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kAdamwF32WriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kAdamwF32ComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

void update_adamw_f32_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t w_addr,
    uint32_t g_addr,
    uint32_t m_addr,
    uint32_t v_addr,
    uint32_t beta1_bits,
    uint32_t omb1_bits,
    uint32_t beta2_bits,
    uint32_t omb2_bits,
    uint32_t inv_sqrt_bc2_bits,
    uint32_t eps_bits,
    uint32_t step_size_bits,
    uint32_t wd_factor_bits,
    uint32_t lr_wd_bits,
    uint32_t cautious_wd
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {w_addr, g_addr, m_addr, v_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {w_addr, m_addr, v_addr, offset, work});
        tt_m::SetRuntimeArgs(
            prog,
            ck.compute_id,
            core,
            {work, beta1_bits, omb1_bits, beta2_bits, omb2_bits, inv_sqrt_bc2_bits, eps_bits, step_size_bits, wd_factor_bits, lr_wd_bits, cautious_wd}
        );
        offset += work;
    }
}

std::shared_ptr<CachedMetalKernel> build_ce_patch_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& s_buf,
    const tt_m::Buffer& ds_buf,
    const tt_m::Buffer& tgt_buf,
    const tt_m::Buffer& out_buf,
    uint32_t num_rt
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_rt);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t s_tile_bytes = s_buf.page_size();
    const uint32_t ds_tile_bytes = ds_buf.page_size();
    constexpr uint32_t kRowPageBytes = 32u * 4u;

    auto add_cb = [&](tt::CBIndex idx, uint32_t page_bytes, tt::DataFormat fmt) {
        tt_m::CircularBufferConfig cfg =
            tt_m::CircularBufferConfig(page_bytes, {{idx, fmt}}).set_page_size(idx, page_bytes);
        tt_m::CreateCircularBuffer(program, all_cores, cfg);
    };
    add_cb(tt::CBIndex::c_0, s_tile_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_1, ds_tile_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_2, kRowPageBytes, tt::DataFormat::UInt32);
    add_cb(tt::CBIndex::c_3, kRowPageBytes, tt::DataFormat::Float32);

    std::vector<uint32_t> ctas;
    tt_m::TensorAccessorArgs(s_buf).append_to(ctas);
    tt_m::TensorAccessorArgs(ds_buf).append_to(ctas);
    tt_m::TensorAccessorArgs(tgt_buf).append_to(ctas);
    tt_m::TensorAccessorArgs(out_buf).append_to(ctas);

    tt_m::DataMovementConfig cfg{};
    cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    cfg.noc = tt_m::NOC::RISCV_0_default;
    cfg.compile_args = ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kCePatchDataflowSrc, all_cores, cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

static constexpr const char* kSwiGluBwdReaderSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t g_addr      = get_arg_val<uint32_t>(0);
    uint32_t u_addr      = get_arg_val<uint32_t>(1);
    uint32_t do_addr     = get_arg_val<uint32_t>(2);
    uint32_t start_tile  = get_arg_val<uint32_t>(3);
    uint32_t num_tiles   = get_arg_val<uint32_t>(4);

    constexpr auto g_args  = TensorAccessorArgs<0>();
    constexpr auto u_args  = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto do_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_g  = tt::CBIndex::c_0;
    constexpr uint32_t cb_u  = tt::CBIndex::c_1;
    constexpr uint32_t cb_do = tt::CBIndex::c_2;
    const uint32_t tile_bytes = get_tile_size(cb_g);

    const auto g_acc  = TensorAccessor(g_args, g_addr, tile_bytes);
    const auto u_acc  = TensorAccessor(u_args, u_addr, tile_bytes);
    const auto do_acc = TensorAccessor(do_args, do_addr, tile_bytes);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_u, 1);
        cb_reserve_back(cb_do, 1);
        noc_async_read_tile(tid, g_acc, get_write_ptr(cb_g));
        noc_async_read_tile(tid, u_acc, get_write_ptr(cb_u));
        noc_async_read_tile(tid, do_acc, get_write_ptr(cb_do));
        noc_async_read_barrier();
        cb_push_back(cb_g, 1);
        cb_push_back(cb_u, 1);
        cb_push_back(cb_do, 1);
    }
}
)KERNEL";

static constexpr const char* kSwiGluBwdWriterSrc = R"KERNEL(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    uint32_t dg_addr    = get_arg_val<uint32_t>(0);
    uint32_t du_addr    = get_arg_val<uint32_t>(1);
    uint32_t start_tile = get_arg_val<uint32_t>(2);
    uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr auto dg_args = TensorAccessorArgs<0>();
    constexpr auto du_args = TensorAccessorArgs<dg_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_dg = tt::CBIndex::c_16;
    constexpr uint32_t cb_du = tt::CBIndex::c_17;
    const uint32_t tile_bytes = get_tile_size(cb_dg);

    const auto dg_acc = TensorAccessor(dg_args, dg_addr, tile_bytes);
    const auto du_acc = TensorAccessor(du_args, du_addr, tile_bytes);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_wait_front(cb_dg, 1);
        cb_wait_front(cb_du, 1);
        noc_async_write_tile(tid, dg_acc, get_read_ptr(cb_dg));
        noc_async_write_tile(tid, du_acc, get_read_ptr(cb_du));
        noc_async_write_barrier();
        cb_pop_front(cb_dg, 1);
        cb_pop_front(cb_du, 1);
    }
}
)KERNEL";

static constexpr const char* kSwiGluBwdComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    uint32_t use_cap    = get_arg_val<uint32_t>(1);
    uint32_t c_025      = get_arg_val<uint32_t>(2);
    uint32_t c_4        = get_arg_val<uint32_t>(3);
    uint32_t c_004      = get_arg_val<uint32_t>(4);
    uint32_t c_25       = get_arg_val<uint32_t>(5);
    uint32_t c_n00625   = get_arg_val<uint32_t>(6);
    uint32_t c_n00016   = get_arg_val<uint32_t>(7);
    uint32_t c_n1       = get_arg_val<uint32_t>(8);
    uint32_t c_1        = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_g    = tt::CBIndex::c_0;
    constexpr uint32_t cb_u    = tt::CBIndex::c_1;
    constexpr uint32_t cb_do   = tt::CBIndex::c_2;
    constexpr uint32_t cb_gc   = tt::CBIndex::c_3;
    constexpr uint32_t cb_uc   = tt::CBIndex::c_4;
    constexpr uint32_t cb_sig  = tt::CBIndex::c_5;
    constexpr uint32_t cb_gact = tt::CBIndex::c_6;
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_7;
    constexpr uint32_t cb_dg   = tt::CBIndex::c_16;
    constexpr uint32_t cb_du   = tt::CBIndex::c_17;

    compute_kernel_hw_startup(cb_g, cb_dg);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        if (use_cap != 0u) {
            // Batch 1: sig = sigmoid(g), gc = 4*tanh(0.25*g), uc = 25*tanh(0.04*u), g_act = gc * sig
            cb_wait_front(cb_g, 1);
            cb_wait_front(cb_u, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_g);
            copy_init(cb_g);
            copy_tile(cb_g, 0, 0);
            copy_tile(cb_u, 0, 1);
            copy_tile(cb_g, 0, 2);

            sigmoid_tile_init();
            sigmoid_tile(2);

            binop_with_scalar_tile_init();
            mul_unary_tile(0, c_025);
            mul_unary_tile(1, c_004);

            tanh_tile_init();
            tanh_tile(0);
            tanh_tile(1);

            binop_with_scalar_tile_init();
            mul_unary_tile(0, c_4);
            mul_unary_tile(1, c_25);

            mul_binary_tile_init();
            mul_binary_tile(0, 2, 3);
            tile_regs_commit();

            cb_pop_front(cb_g, 1);
            cb_pop_front(cb_u, 1);

            tile_regs_wait();
            pack_reconfig_data_format(cb_gc);
            cb_reserve_back(cb_gc, 1);
            cb_reserve_back(cb_uc, 1);
            cb_reserve_back(cb_sig, 1);
            cb_reserve_back(cb_gact, 1);
            pack_tile(0, cb_gc);
            pack_tile(1, cb_uc);
            pack_tile(2, cb_sig);
            pack_tile(3, cb_gact);
            tile_regs_release();
            cb_push_back(cb_gc, 1);
            cb_push_back(cb_uc, 1);
            cb_push_back(cb_sig, 1);
            cb_push_back(cb_gact, 1);

            // Batch 2: tmp = do * ((1 - 0.0625*gc^2)*sig + g_act*(1 - sig))
            cb_wait_front(cb_gc, 1);
            cb_wait_front(cb_sig, 1);
            cb_wait_front(cb_gact, 1);
            cb_wait_front(cb_do, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_gc);
            copy_init(cb_gc);
            copy_tile(cb_gc, 0, 0);
            copy_tile(cb_sig, 0, 1);
            copy_tile(cb_gact, 0, 2);
            reconfig_data_format_srca(cb_do);
            copy_init(cb_do);
            copy_tile(cb_do, 0, 3);

            square_tile_init();
            square_tile(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, c_n00625);
            add_unary_tile(0, c_1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);

            binop_with_scalar_tile_init();
            mul_unary_tile(1, c_n1);
            add_unary_tile(1, c_1);
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0);
            tile_regs_commit();

            cb_pop_front(cb_gc, 1);
            cb_pop_front(cb_sig, 1);

            tile_regs_wait();
            cb_reserve_back(cb_tmp, 1);
            pack_tile(0, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, 1);

            // Batch 3: dgate = tmp * uc, dup = do * g_act * (1 - 0.0016*uc^2)
            cb_wait_front(cb_tmp, 1);
            cb_wait_front(cb_uc, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_tmp);
            copy_init(cb_tmp);
            copy_tile(cb_tmp, 0, 0);
            copy_tile(cb_uc, 0, 1);
            copy_tile(cb_gact, 0, 2);
            reconfig_data_format_srca(cb_do);
            copy_init(cb_do);
            copy_tile(cb_do, 0, 3);

            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            square_tile_init();
            square_tile(1);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, c_n00016);
            add_unary_tile(1, c_1);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            mul_binary_tile(2, 1, 2);
            tile_regs_commit();

            cb_pop_front(cb_tmp, 1);
            cb_pop_front(cb_uc, 1);
            cb_pop_front(cb_gact, 1);
            cb_pop_front(cb_do, 1);

            tile_regs_wait();
            pack_reconfig_data_format(cb_dg);
            cb_reserve_back(cb_dg, 1);
            cb_reserve_back(cb_du, 1);
            pack_tile(0, cb_dg);
            pack_tile(2, cb_du);
            tile_regs_release();
            cb_push_back(cb_dg, 1);
            cb_push_back(cb_du, 1);
        } else {
            // Standard SwiGLU bwd: y = g * sig(g) * u
            cb_wait_front(cb_g, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_g);
            copy_init(cb_g);
            copy_tile(cb_g, 0, 0);
            copy_tile(cb_g, 0, 1);
            sigmoid_tile_init();
            sigmoid_tile(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 2);
            tile_regs_commit();

            tile_regs_wait();
            pack_reconfig_data_format(cb_sig);
            cb_reserve_back(cb_sig, 1);
            cb_reserve_back(cb_gact, 1);
            pack_tile(1, cb_sig);
            pack_tile(2, cb_gact);
            tile_regs_release();
            cb_push_back(cb_sig, 1);
            cb_push_back(cb_gact, 1);

            cb_wait_front(cb_sig, 1);
            cb_wait_front(cb_gact, 1);
            cb_wait_front(cb_u, 1);
            cb_wait_front(cb_do, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_g);
            copy_init(cb_g);
            copy_tile(cb_g, 0, 0);
            copy_tile(cb_u, 0, 2);
            copy_tile(cb_do, 0, 3);
            reconfig_data_format_srca(cb_sig);
            copy_init(cb_sig);
            copy_tile(cb_sig, 0, 1);

            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            mul_binary_tile(2, 1, 2);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, c_n1);
            add_unary_tile(1, c_1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, c_1);
            mul_binary_tile_init();
            mul_binary_tile(2, 0, 0);
            tile_regs_commit();

            cb_pop_front(cb_g, 1);
            cb_pop_front(cb_sig, 1);
            cb_pop_front(cb_u, 1);

            tile_regs_wait();
            pack_reconfig_data_format(cb_dg);
            cb_reserve_back(cb_dg, 1);
            pack_tile(0, cb_dg);
            tile_regs_release();
            cb_push_back(cb_dg, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(cb_gact);
            copy_init(cb_gact);
            copy_tile(cb_gact, 0, 0);
            reconfig_data_format_srca(cb_do);
            copy_init(cb_do);
            copy_tile(cb_do, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();

            cb_pop_front(cb_gact, 1);
            cb_pop_front(cb_do, 1);

            tile_regs_wait();
            cb_reserve_back(cb_du, 1);
            pack_tile(0, cb_du);
            tile_regs_release();
            cb_push_back(cb_du, 1);
        }
    }
}
)KERNEL";

static constexpr const char* kCeBwdSoftcapComputeSrc = R"KERNEL(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    uint32_t inv_bt     = get_arg_val<uint32_t>(1);
    uint32_t inv_cap    = get_arg_val<uint32_t>(2);
    uint32_t c_n1       = get_arg_val<uint32_t>(3);
    uint32_t c_1        = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_ds  = tt::CBIndex::c_0;
    constexpr uint32_t cb_s   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t kChunk = 2;

    compute_kernel_hw_startup(cb_ds, cb_out);
    copy_init(cb_ds);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = num_tiles - done;
        if (n > kChunk) n = kChunk;
        cb_wait_front(cb_ds, n);
        cb_wait_front(cb_s, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_ds, i, i);
            copy_tile(cb_s, i, kChunk + i);
            binop_with_scalar_tile_init();
            mul_unary_tile(kChunk + i, inv_cap);
            square_tile_init();
            square_tile(kChunk + i);
            binop_with_scalar_tile_init();
            mul_unary_tile(kChunk + i, c_n1);
            add_unary_tile(kChunk + i, c_1);
            mul_unary_tile(kChunk + i, inv_bt);
            mul_binary_tile_init();
            mul_binary_tile(i, kChunk + i, i);
        }
        tile_regs_commit();

        tile_regs_wait();
        cb_reserve_back(cb_out, n);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_ds, n);
        cb_pop_front(cb_s, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
)KERNEL";

std::shared_ptr<CachedMetalKernel> build_swiglu_bwd_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& g_buf,
    const tt_m::Buffer& u_buf,
    const tt_m::Buffer& do_buf,
    const tt_m::Buffer& dg_buf,
    const tt_m::Buffer& du_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t bf16_bytes = g_buf.page_size();
    const uint32_t f32_bytes = 4096u;
    auto add_cb = [&](tt::CBIndex idx, uint32_t tiles, uint32_t page_bytes, tt::DataFormat fmt) {
        tt_m::CircularBufferConfig cfg =
            tt_m::CircularBufferConfig(tiles * page_bytes, {{idx, fmt}}).set_page_size(idx, page_bytes);
        tt_m::CreateCircularBuffer(program, all_cores, cfg);
    };
    add_cb(tt::CBIndex::c_0, 2u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_1, 2u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_2, 2u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_3, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_4, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_5, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_6, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_7, 1u, f32_bytes, tt::DataFormat::Float32);
    add_cb(tt::CBIndex::c_16, 2u, bf16_bytes, tt::DataFormat::Float16_b);
    add_cb(tt::CBIndex::c_17, 2u, bf16_bytes, tt::DataFormat::Float16_b);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(g_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(u_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(do_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(dg_buf).append_to(writer_ctas);
    tt_m::TensorAccessorArgs(du_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kSwiGluBwdReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kSwiGluBwdWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kSwiGluBwdComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

void update_swiglu_bwd_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t g_addr,
    uint32_t u_addr,
    uint32_t do_addr,
    uint32_t dg_addr,
    uint32_t du_addr,
    uint32_t use_cap
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    const uint32_t c_025 = float_to_bits(0.25f);
    const uint32_t c_4 = float_to_bits(4.0f);
    const uint32_t c_004 = float_to_bits(0.04f);
    const uint32_t c_25 = float_to_bits(25.0f);
    const uint32_t c_n00625 = float_to_bits(-0.0625f);
    const uint32_t c_n00016 = float_to_bits(-0.0016f);
    const uint32_t c_n1 = float_to_bits(-1.0f);
    const uint32_t c_1 = float_to_bits(1.0f);
    uint32_t offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {g_addr, u_addr, do_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {dg_addr, du_addr, offset, work});
        tt_m::SetRuntimeArgs(
            prog, ck.compute_id, core,
            {work, use_cap, c_025, c_4, c_004, c_25, c_n00625, c_n00016, c_n1, c_1}
        );
        offset += work;
    }
}

std::shared_ptr<CachedMetalKernel> build_ce_bwd_softcap_kernel(
    tt_d::MeshDevice* device,
    const tt_m::Buffer& ds_buf,
    const tt_m::Buffer& s_buf,
    const tt_m::Buffer& out_buf,
    uint32_t num_tiles
) {
    auto ck = std::make_shared<CachedMetalKernel>();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, g1, g2, w1, w2] = tt_m::split_work_to_cores(grid, num_tiles);
    ck->all_cores = all_cores;
    ck->group_1 = g1;
    ck->group_2 = g2;
    ck->work_g1 = w1;
    ck->work_g2 = w2;
    ck->num_cores = num_cores;

    tt_m::Program program = tt_m::CreateProgram();
    const uint32_t tile_bytes = ds_buf.page_size();
    constexpr uint32_t kCbTiles = 4u;
    auto add_cb = [&](tt::CBIndex idx) {
        tt_m::CircularBufferConfig cfg =
            tt_m::CircularBufferConfig(kCbTiles * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                .set_page_size(idx, tile_bytes);
        tt_m::CreateCircularBuffer(program, all_cores, cfg);
    };
    add_cb(tt::CBIndex::c_0);
    add_cb(tt::CBIndex::c_1);
    add_cb(tt::CBIndex::c_16);

    std::vector<uint32_t> reader_ctas;
    tt_m::TensorAccessorArgs(ds_buf).append_to(reader_ctas);
    tt_m::TensorAccessorArgs(s_buf).append_to(reader_ctas);
    std::vector<uint32_t> writer_ctas;
    tt_m::TensorAccessorArgs(out_buf).append_to(writer_ctas);

    tt_m::DataMovementConfig reader_cfg{};
    reader_cfg.processor = tt_m::DataMovementProcessor::RISCV_0;
    reader_cfg.noc = tt_m::NOC::RISCV_0_default;
    reader_cfg.compile_args = reader_ctas;
    ck->reader_id = tt_m::CreateKernelFromString(program, kAddReaderSrc, all_cores, reader_cfg);

    tt_m::DataMovementConfig writer_cfg{};
    writer_cfg.processor = tt_m::DataMovementProcessor::RISCV_1;
    writer_cfg.noc = tt_m::NOC::RISCV_1_default;
    writer_cfg.compile_args = writer_ctas;
    ck->writer_id = tt_m::CreateKernelFromString(program, kSoftcapWriterSrc, all_cores, writer_cfg);

    tt_m::ComputeConfig compute_cfg{};
    compute_cfg.math_fidelity = tt_m::MathFidelity::HiFi4;
    compute_cfg.fp32_dest_acc_en = true;
    compute_cfg.math_approx_mode = false;
    ck->compute_id = tt_m::CreateKernelFromString(program, kCeBwdSoftcapComputeSrc, all_cores, compute_cfg);

    tt_d::MeshCoordinateRange range(device->shape());
    ck->workload.add_program(range, std::move(program));
    return ck;
}

void update_ce_bwd_softcap_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t ds_addr,
    uint32_t s_addr,
    uint32_t out_addr,
    uint32_t inv_bt_bits,
    uint32_t inv_cap_bits
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    const uint32_t c_n1 = float_to_bits(-1.0f);
    const uint32_t c_1 = float_to_bits(1.0f);
    uint32_t offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {ds_addr, s_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.writer_id, core, {out_addr, offset, work});
        tt_m::SetRuntimeArgs(prog, ck.compute_id, core, {work, inv_bt_bits, inv_cap_bits, c_n1, c_1});
        offset += work;
    }
}

void update_ce_patch_args(
    CachedMetalKernel& ck,
    tt_d::MeshDevice* device,
    uint32_t s_addr,
    uint32_t ds_addr,
    uint32_t tgt_addr,
    uint32_t out_addr,
    uint32_t c_len,
    uint32_t vt,
    uint32_t need_bwd
) {
    tt_d::MeshCoordinateRange range(device->shape());
    auto& prog = ck.workload.get_programs().at(range);
    auto cores = tt_m::corerange_to_cores(ck.all_cores, ck.num_cores, true);
    uint32_t rt_offset = 0;
    for (const auto& core : cores) {
        uint32_t work = ck.group_1.contains(core) ? ck.work_g1 : ck.work_g2;
        tt_m::SetRuntimeArgs(prog, ck.reader_id, core, {s_addr, ds_addr, tgt_addr, out_addr, rt_offset, work, c_len, vt, need_bwd});
        rt_offset += work;
    }
}

const ttnn::Tensor& get_or_create_causal_mask(OsaiTtCtx* ctx, uint32_t seq_len) {
    auto it = ctx->causal_masks.find(seq_len);
    if (it != ctx->causal_masks.end()) {
        return it->second;
    }
    const size_t n = static_cast<size_t>(seq_len) * static_cast<size_t>(seq_len);
    std::vector<bfloat16> host_mask(n);
    const bfloat16 zero = bfloat16(0.0f);
    const bfloat16 neg_inf = bfloat16(-1.0e4f);
    for (uint32_t i = 0; i < seq_len; ++i) {
        const size_t row = static_cast<size_t>(i) * seq_len;
        for (uint32_t j = 0; j < seq_len; ++j) {
            host_mask[row + j] = (j <= i) ? zero : neg_inf;
        }
    }
    tt_m::TensorSpec spec(
        tt_m::Shape({1u, 1u, seq_len, seq_len}),
        tt_m::TensorLayout(
            tt_m::DataType::BFLOAT16,
            tt_m::PageConfig(tt_m::Layout::TILE),
            dram_interleaved_cfg()
        )
    );
    ttnn::Tensor mask = ttnn::Tensor::from_vector(std::move(host_mask), spec, ctx->device.get());
    auto [ins_it, _] = ctx->causal_masks.emplace(seq_len, std::move(mask));
    return ins_it->second;
}

const RopeTable& get_or_build_rope_exact(
    OsaiTtCtx* ctx,
    uint32_t exact_seq,
    uint32_t head_dim,
    float rope_theta
) {
    uint32_t theta_bits = float_to_bits(rope_theta);
    RopeTableKey key{exact_seq, head_dim, theta_bits};
    auto it = ctx->rope_tables.find(key);
    if (it != ctx->rope_tables.end()) {
        return it->second;
    }

    const uint32_t half = head_dim / 2u;
    const double inv_dh = -2.0 / static_cast<double>(head_dim);
    const double theta_d = static_cast<double>(rope_theta);

    std::vector<bfloat16> cos_host(static_cast<size_t>(exact_seq) * head_dim);
    std::vector<bfloat16> sin_host(static_cast<size_t>(exact_seq) * head_dim);
    std::vector<bfloat16> neg_sin_host(static_cast<size_t>(exact_seq) * head_dim);
    for (uint32_t pos = 0; pos < exact_seq; ++pos) {
        const size_t row = static_cast<size_t>(pos) * head_dim;
        for (uint32_t d = 0; d < half; ++d) {
            const double inv_freq = std::pow(theta_d, static_cast<double>(d) * inv_dh);
            const double ang = static_cast<double>(pos) * inv_freq;
            const double c_d = std::cos(ang);
            const double s_d = std::sin(ang);
            const uint16_t cb = f32_to_bf16_rn(static_cast<float>(c_d));
            const uint16_t sb = f32_to_bf16_rn(static_cast<float>(s_d));
            const uint16_t nsb = f32_to_bf16_rn(static_cast<float>(-s_d));
            bfloat16 cv, sv, nsv;
            std::memcpy(&cv, &cb, sizeof(cv));
            std::memcpy(&sv, &sb, sizeof(sv));
            std::memcpy(&nsv, &nsb, sizeof(nsv));
            cos_host[row + d] = cv;
            cos_host[row + d + half] = cv;
            sin_host[row + d] = sv;
            sin_host[row + d + half] = sv;
            neg_sin_host[row + d] = nsv;
            neg_sin_host[row + d + half] = nsv;
        }
    }

    const auto mem = dram_interleaved_cfg();
    tt_m::TensorSpec tile_spec(
        tt_m::Shape({1u, 1u, exact_seq, head_dim}),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
    );

    RopeTable tbl;
    tbl.max_seq = exact_seq;
    tbl.head_dim = head_dim;
    tbl.cos_tile = ttnn::Tensor::from_vector(std::move(cos_host), tile_spec, ctx->device.get());
    tbl.sin_tile = ttnn::Tensor::from_vector(std::move(sin_host), tile_spec, ctx->device.get());
    tbl.neg_sin_tile = ttnn::Tensor::from_vector(std::move(neg_sin_host), tile_spec, ctx->device.get());
    auto [ins_it, _] = ctx->rope_tables.insert_or_assign(key, std::move(tbl));
    return ins_it->second;
}

const ttnn::Tensor& get_or_create_zero_rm(OsaiTtCtx* ctx, uint32_t b, uint32_t k, uint32_t d) {
    ZeroRmKey key{b, k, d};
    auto it = ctx->zero_rm_cache.find(key);
    if (it != ctx->zero_rm_cache.end()) {
        return it->second;
    }
    const size_t n = static_cast<size_t>(b) * static_cast<size_t>(k) * static_cast<size_t>(d);
    std::vector<bfloat16> zeros(n, bfloat16(0.0f));
    tt_m::TensorSpec spec(
        tt_m::Shape({b, k, d}),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), dram_interleaved_cfg())
    );
    ttnn::Tensor z = ttnn::Tensor::from_vector(std::move(zeros), spec, ctx->device.get());
    auto [ins_it, _] = ctx->zero_rm_cache.emplace(key, std::move(z));
    return ins_it->second;
}

const RopeTable& get_or_build_rope(
    OsaiTtCtx* ctx,
    uint32_t min_seq,
    uint32_t head_dim,
    float rope_theta
) {
    uint32_t theta_bits = float_to_bits(rope_theta);
    for (const auto& [k, tbl] : ctx->rope_tables) {
        if (k.head_dim == head_dim && k.theta_bits == theta_bits && tbl.max_seq >= min_seq) {
            return tbl;
        }
    }

    const uint32_t max_seq = std::max<uint32_t>(static_cast<uint32_t>(ceil_div(min_seq, 32u) * 32u), 256u);
    RopeTableKey key{max_seq, head_dim, theta_bits};
    const uint32_t half = head_dim / 2u;
    const double inv_dh = -2.0 / static_cast<double>(head_dim);
    const double theta_d = static_cast<double>(rope_theta);

    std::vector<bfloat16> cos_host(static_cast<size_t>(max_seq) * head_dim);
    std::vector<bfloat16> sin_host(static_cast<size_t>(max_seq) * head_dim);
    std::vector<bfloat16> neg_sin_host(static_cast<size_t>(max_seq) * head_dim);
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        const size_t row = static_cast<size_t>(pos) * head_dim;
        for (uint32_t d = 0; d < half; ++d) {
            const double inv_freq = std::pow(theta_d, static_cast<double>(d) * inv_dh);
            const double ang = static_cast<double>(pos) * inv_freq;
            const double c_d = std::cos(ang);
            const double s_d = std::sin(ang);
            const uint16_t cb = f32_to_bf16_rn(static_cast<float>(c_d));
            const uint16_t sb = f32_to_bf16_rn(static_cast<float>(s_d));
            const uint16_t nsb = f32_to_bf16_rn(static_cast<float>(-s_d));
            bfloat16 cv, sv, nsv;
            std::memcpy(&cv, &cb, sizeof(cv));
            std::memcpy(&sv, &sb, sizeof(sv));
            std::memcpy(&nsv, &nsb, sizeof(nsv));
            cos_host[row + d] = cv;
            cos_host[row + d + half] = cv;
            sin_host[row + d] = sv;
            sin_host[row + d + half] = sv;
            neg_sin_host[row + d] = nsv;
            neg_sin_host[row + d + half] = nsv;
        }
    }

    const auto mem = dram_interleaved_cfg();
    tt_m::TensorSpec tile_spec(
        tt_m::Shape({1u, 1u, max_seq, head_dim}),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
    );

    RopeTable tbl;
    tbl.max_seq = max_seq;
    tbl.head_dim = head_dim;
    tbl.cos_tile = ttnn::Tensor::from_vector(std::move(cos_host), tile_spec, ctx->device.get());
    tbl.sin_tile = ttnn::Tensor::from_vector(std::move(sin_host), tile_spec, ctx->device.get());
    tbl.neg_sin_tile = ttnn::Tensor::from_vector(std::move(neg_sin_host), tile_spec, ctx->device.get());
    auto [ins_it, _] = ctx->rope_tables.insert_or_assign(key, std::move(tbl));
    return ins_it->second;
}

ttnn::Tensor apply_rope_half_split(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos_bcast,
    const ttnn::Tensor& sin_bcast,
    const tt_m::MemoryConfig& mem
) {
    // Exact half-split RoPE: x * cos + rotate_half(x) * sin
    // For backward transpose, caller passes neg_sin_bcast (-sin).
    // ttnn::experimental::rotate_half requires padded last dim % 64 == 0; for head_dim == 32
    // (or other non-64-aligned even dims), compute [-x1, x0] via ROW_MAJOR slice + concat.
    const auto shp = x.logical_shape();
    const uint32_t dh = shp[3];
    ttnn::Tensor x_rot;
    if ((dh % 64u) == 0u) {
        x_rot = ttnn::experimental::rotate_half(x, mem);
    } else {
        const uint32_t half = dh / 2u;
        ttnn::Tensor neg_x = ttnn::multiply(x, -1.0f, std::nullopt, mem);
        ttnn::Tensor x_rm = ttnn::to_layout(x, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);
        ttnn::Tensor neg_x_rm = ttnn::to_layout(neg_x, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);
        ttsl::SmallVector<uint32_t> b0 = {0u, 0u, 0u, 0u};
        ttsl::SmallVector<uint32_t> e0 = {shp[0], shp[1], shp[2], half};
        ttsl::SmallVector<uint32_t> b1 = {0u, 0u, 0u, half};
        ttsl::SmallVector<uint32_t> e1 = {shp[0], shp[1], shp[2], dh};
        ttsl::SmallVector<uint32_t> st = {1u, 1u, 1u, 1u};
        ttnn::Tensor x0 = ttnn::slice(x_rm, b0, e0, st, mem);
        ttnn::Tensor neg_x1 = ttnn::slice(neg_x_rm, b1, e1, st, mem);
        ttnn::Tensor rot_rm = ttnn::concat(std::vector<ttnn::Tensor>{neg_x1, x0}, -1, mem);
        x_rot = ttnn::to_layout(rot_rm, tt_m::Layout::TILE, std::nullopt, mem);
    }
    ttnn::Tensor t1 = ttnn::multiply(x, cos_bcast, std::nullopt, mem);
    ttnn::Tensor t2 = ttnn::multiply(x_rot, sin_bcast, std::nullopt, mem);
    return ttnn::add(t1, t2, std::nullopt, mem);
}

std::vector<float> download_tensor_f32(const OsaiTtTensor* src, size_t expected_elems) {
    ttnn::Tensor t = src->tensor;
    const auto mem = dram_interleaved_cfg();
    if (t.memory_config() != mem) {
        t = ttnn::to_memory_config(t, mem);
    }
    if (t.dtype() == tt_m::DataType::FLOAT32) {
        std::vector<float> out = t.to_vector<float>();
        if (out.size() != expected_elems) {
            throw std::runtime_error("download_tensor_f32 size mismatch");
        }
        return out;
    }
    if (t.dtype() != tt_m::DataType::BFLOAT16) {
        t = ttnn::typecast(t, tt_m::DataType::BFLOAT16, mem);
    }
    std::vector<bfloat16> raw = t.to_vector<bfloat16>();
    if (raw.size() != expected_elems) {
        throw std::runtime_error("download_tensor_f32 bf16 size mismatch");
    }
    std::vector<uint16_t> bits(expected_elems);
    std::memcpy(bits.data(), raw.data(), expected_elems * sizeof(uint16_t));
    std::vector<float> out(expected_elems);
    for (size_t i = 0; i < expected_elems; ++i) {
        out[i] = bf16_to_f32(bits[i]);
    }
    return out;
}

void upload_tensor_f32(OsaiTtCtx* ctx, OsaiTtTensor* dst, const std::vector<float>& vals) {
    bool ok = false;
    auto target_dt = to_tt_dtype(dst->dtype, &ok);
    if (!ok) {
        throw std::runtime_error("upload_tensor_f32 invalid dst dtype");
    }
    tt_m::MemoryConfig target_mem;
    std::string err;
    if (!make_mem_config(ctx->device.get(), dst->mem_layout, dst->logical_shape, &target_mem, &err)) {
        throw std::runtime_error(err);
    }
    const auto mem = dram_interleaved_cfg();
    ttnn::Tensor uploaded;
    if (target_dt == tt_m::DataType::FLOAT32) {
        tt_m::TensorSpec f32_spec(
            to_tt_shape(dst->logical_shape),
            tt_m::TensorLayout(tt_m::DataType::FLOAT32, tt_m::PageConfig(tt_m::Layout::TILE), mem)
        );
        std::vector<float> copy(vals);
        uploaded = ttnn::Tensor::from_vector(std::move(copy), f32_spec, ctx->device.get());
    } else {
        std::vector<bfloat16> bf16_vals(vals.size());
        std::vector<uint16_t> bits(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            bits[i] = f32_to_bf16_rn(vals[i]);
        }
        std::memcpy(bf16_vals.data(), bits.data(), vals.size() * sizeof(uint16_t));
        tt_m::TensorSpec bf16_spec(
            to_tt_shape(dst->logical_shape),
            tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
        );
        uploaded = ttnn::Tensor::from_vector(std::move(bf16_vals), bf16_spec, ctx->device.get());
        if (target_dt != tt_m::DataType::BFLOAT16) {
            uploaded = ttnn::typecast(uploaded, target_dt, target_mem);
        }
    }
    if (uploaded.memory_config() != target_mem) {
        uploaded = ttnn::to_memory_config(uploaded, target_mem);
    }
    dst->tensor = std::move(uploaded);
    dst->initialized = true;
}

ttnn::Tensor ensure_f32(const ttnn::Tensor& t, const tt_m::MemoryConfig& mem) {
    if (t.dtype() == tt_m::DataType::FLOAT32 && t.memory_config() == mem) {
        return t;
    }
    if (t.dtype() == tt_m::DataType::FLOAT32) {
        return ttnn::to_memory_config(t, mem);
    }
    return ttnn::typecast(t, tt_m::DataType::FLOAT32, mem);
}

ttnn::Tensor cast_to_handle(const ttnn::Tensor& t, const OsaiTtTensor* dst, const tt_m::MemoryConfig& dst_mem) {
    bool ok = false;
    auto target_dt = to_tt_dtype(dst->dtype, &ok);
    if (!ok) target_dt = tt_m::DataType::BFLOAT16;
    ttnn::Tensor out = t;
    if (out.dtype() != target_dt || out.memory_config() != dst_mem) {
        out = ttnn::typecast(out, target_dt, dst_mem);
    }
    return out;
}

}  // namespace

extern "C" {

const char* osai_tt_last_error(void) {
    return g_last_error.c_str();
}

OsaiTtCtx* osai_tt_init(int device_id, size_t l1_small_bytes, size_t trace_region_bytes) {
    clear_error();
    try {
        ensure_runtime_env();
        if (l1_small_bytes == 0) {
            l1_small_bytes = OSAI_TT_DEFAULT_L1_SMALL_BYTES;
        }
        if (trace_region_bytes == 0) {
            trace_region_bytes = OSAI_TT_DEFAULT_TRACE_REGION_BYTES;
        }
        auto ctx = std::make_unique<OsaiTtCtx>();
        ctx->device_id = device_id;
        ctx->device = tt_d::MeshDevice::create_unit_mesh(
            device_id,
            l1_small_bytes,
            trace_region_bytes,
            /*num_command_queues=*/1,
            tt_m::DispatchCoreConfig{}
        );
        if (!ctx->device) {
            set_error("osai_tt_init", "create_unit_mesh returned null");
            return nullptr;
        }
        return ctx.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_init", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_init", "unknown exception");
        return nullptr;
    }
}

void osai_tt_destroy(OsaiTtCtx* ctx) {
    if (!ctx) return;
    try {
        ctx->metal_cache.clear();
        ctx->causal_masks.clear();
        ctx->rope_tables.clear();
        ctx->zero_rm_cache.clear();
        ctx->trace_pinned_kernels.clear();
        if (ctx->device) {
            for (const auto& [tid_u32, tid] : ctx->traces) {
                (void)tid_u32;
                try {
                    ctx->device->release_mesh_trace(tid);
                } catch (...) {}
            }
            ctx->traces.clear();
            try {
                tt_d::Finish(ctx->device->mesh_command_queue());
            } catch (...) {}
            ctx->device->close();
            ctx->device.reset();
        }
    } catch (const std::exception& e) {
        map_exception("osai_tt_destroy", e);
    } catch (...) {
        set_error("osai_tt_destroy", "unknown exception");
    }
    delete ctx;
}

int osai_tt_device_info(
    OsaiTtCtx* ctx,
    char* name_buf,
    size_t name_cap,
    int* grid_x,
    int* grid_y,
    double* dram_gb,
    int* num_dram_channels
) {
    clear_error();
    if (!ctx || !ctx->device) {
        set_error("osai_tt_device_info", "null ctx");
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        auto* dev = ctx->device.get();
        auto arch = dev->arch();
        const char* arch_name = "unknown";
        switch (arch) {
            case tt::ARCH::BLACKHOLE:   arch_name = "Tenstorrent Blackhole (p150a)"; break;
            case tt::ARCH::WORMHOLE_B0: arch_name = "Tenstorrent Wormhole B0"; break;
            default:                    arch_name = "Tenstorrent Device"; break;
        }
        auto grid = dev->compute_with_storage_grid_size();
        int n_ch = dev->num_dram_channels();
        uint32_t per_ch = dev->dram_size_per_channel();
        double total_gb = static_cast<double>(static_cast<uint64_t>(n_ch) * static_cast<uint64_t>(per_ch)) /
                          (1024.0 * 1024.0 * 1024.0);
        if (name_buf && name_cap > 0) {
            std::snprintf(name_buf, name_cap, "%s", arch_name);
        }
        if (grid_x) *grid_x = static_cast<int>(grid.x);
        if (grid_y) *grid_y = static_cast<int>(grid.y);
        if (dram_gb) *dram_gb = total_gb;
        if (num_dram_channels) *num_dram_channels = n_ch;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_device_info", e);
    } catch (...) {
        set_error("osai_tt_device_info", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_ai_clock_mhz(OsaiTtCtx* ctx, int* out_mhz) {
    clear_error();
    if (!ctx || !ctx->device || !out_mhz) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        *out_mhz = ctx->device->get_clock_rate_mhz();
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_ai_clock_mhz", e);
    } catch (...) {
        set_error("osai_tt_ai_clock_mhz", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_sync(OsaiTtCtx* ctx) {
    clear_error();
    if (!ctx || !ctx->device) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        tt_d::Finish(ctx->device->mesh_command_queue());
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_sync", e);
    } catch (...) {
        set_error("osai_tt_sync", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_trace_begin(OsaiTtCtx* ctx, uint32_t* out_trace_id) {
    clear_error();
    if (!ctx || !ctx->device || !out_trace_id) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if (ctx->in_trace_capture) {
        set_error("osai_tt_trace_begin", "trace capture already active");
        return OSAI_TT_ERR_TRACE;
    }
    try {
        auto& cq = ctx->device->mesh_command_queue();
        tt_d::Finish(cq);
        tt_d::MeshTraceId tid = ctx->device->begin_mesh_trace(cq);
        uint32_t tid_u32 = *tid;
        ctx->traces.insert_or_assign(tid_u32, tid);
        ctx->in_trace_capture = true;
        ctx->active_trace_id = tid_u32;
        *out_trace_id = tid_u32;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_trace_begin", e);
    } catch (...) {
        set_error("osai_tt_trace_begin", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_trace_end(OsaiTtCtx* ctx, uint32_t trace_id) {
    clear_error();
    if (!ctx || !ctx->device) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if (!ctx->in_trace_capture || ctx->active_trace_id != trace_id) {
        set_error("osai_tt_trace_end", "trace_id is not currently being captured");
        return OSAI_TT_ERR_TRACE;
    }
    try {
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) {
            return OSAI_TT_ERR_TRACE;
        }
        auto& cq = ctx->device->mesh_command_queue();
        ctx->device->end_mesh_trace(cq, it->second);
        ctx->in_trace_capture = false;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        ctx->in_trace_capture = false;
        return map_exception("osai_tt_trace_end", e);
    } catch (...) {
        ctx->in_trace_capture = false;
        set_error("osai_tt_trace_end", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_trace_replay(OsaiTtCtx* ctx, uint32_t trace_id, int blocking) {
    clear_error();
    if (!ctx || !ctx->device) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) {
            set_error("osai_tt_trace_replay", "unknown trace_id");
            return OSAI_TT_ERR_TRACE;
        }
        auto& cq = ctx->device->mesh_command_queue();
        ctx->device->replay_mesh_trace(cq, it->second, blocking != 0);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_trace_replay", e);
    } catch (...) {
        set_error("osai_tt_trace_replay", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_trace_release(OsaiTtCtx* ctx, uint32_t trace_id) {
    clear_error();
    if (!ctx || !ctx->device) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) {
            return OSAI_TT_ERR_TRACE;
        }
        ctx->device->release_mesh_trace(it->second);
        ctx->traces.erase(it);
        if (ctx->traces.empty()) {
            ctx->trace_pinned_kernels.clear();
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_trace_release", e);
    } catch (...) {
        set_error("osai_tt_trace_release", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

OsaiTtTensor* osai_tt_tensor_create_empty(
    OsaiTtCtx* ctx,
    const uint32_t* shape,
    uint32_t rank,
    int dtype,
    int mem_layout
) {
    clear_error();
    if (!ctx || !ctx->device || !shape || rank == 0 || rank > 8) {
        set_error("osai_tt_tensor_create_empty", "invalid arguments");
        return nullptr;
    }
    try {
        bool ok = false;
        auto tt_dt = to_tt_dtype(dtype, &ok);
        if (!ok) {
            set_error("osai_tt_tensor_create_empty", "invalid dtype");
            return nullptr;
        }
        std::vector<uint32_t> shp(shape, shape + rank);
        tt_m::MemoryConfig mem_cfg;
        std::string err;
        if (!make_mem_config(ctx->device.get(), mem_layout, shp, &mem_cfg, &err)) {
            set_error("osai_tt_tensor_create_empty", err);
            return nullptr;
        }
        auto t = ttnn::empty(to_tt_shape(shp), tt_dt, tt_m::Layout::TILE, ctx->device.get(), mem_cfg);
        auto out = std::make_unique<OsaiTtTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->mem_layout = mem_layout;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_tensor_create_empty", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_tensor_create_empty", "unknown exception");
        return nullptr;
    }
}

OsaiTtTensor* osai_tt_tensor_create_from_bf16(
    OsaiTtCtx* ctx,
    const uint16_t* data_bf16,
    const uint32_t* shape,
    uint32_t rank,
    int dtype,
    int mem_layout
) {
    clear_error();
    if (!ctx || !ctx->device || !data_bf16 || !shape || rank == 0 || rank > 8) {
        set_error("osai_tt_tensor_create_from_bf16", "invalid arguments");
        return nullptr;
    }
    try {
        bool ok = false;
        auto target_dt = to_tt_dtype(dtype, &ok);
        if (!ok) {
            set_error("osai_tt_tensor_create_from_bf16", "invalid dtype");
            return nullptr;
        }
        std::vector<uint32_t> shp(shape, shape + rank);
        size_t n = product_shape(shape, rank);
        tt_m::MemoryConfig target_mem;
        std::string err;
        if (!make_mem_config(ctx->device.get(), mem_layout, shp, &target_mem, &err)) {
            set_error("osai_tt_tensor_create_from_bf16", err);
            return nullptr;
        }

        // Pack raw IEEE BF16 bits into host bfloat16 vector -> TILE layout on device
        std::vector<bfloat16> host_bf16(n);
        static_assert(sizeof(bfloat16) == sizeof(uint16_t), "bfloat16 must be 16-bit");
        std::memcpy(host_bf16.data(), data_bf16, n * sizeof(uint16_t));

        tt_m::TensorSpec bf16_spec(
            to_tt_shape(shp),
            tt_m::TensorLayout(
                tt_m::DataType::BFLOAT16,
                tt_m::PageConfig(tt_m::Layout::TILE),
                dram_interleaved_cfg()
            )
        );
        ttnn::Tensor t = ttnn::Tensor::from_vector(std::move(host_bf16), bf16_spec, ctx->device.get());

        if (target_dt != tt_m::DataType::BFLOAT16) {
            t = ttnn::typecast(t, target_dt, target_mem);
        } else if (mem_layout != OSAI_TT_MEM_DRAM_INTERLEAVED) {
            t = ttnn::to_memory_config(t, target_mem);
        }

        auto out = std::make_unique<OsaiTtTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->mem_layout = mem_layout;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_tensor_create_from_bf16", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_tensor_create_from_bf16", "unknown exception");
        return nullptr;
    }
}

int osai_tt_tensor_upload_bf16(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor,
    const uint16_t* data_bf16,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !data_bf16) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        size_t expected = product_shape(tensor->logical_shape.data(), static_cast<uint32_t>(tensor->logical_shape.size()));
        if (num_elems != expected) {
            set_error("osai_tt_tensor_upload_bf16", "element count mismatch");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        bool ok = false;
        auto target_dt = to_tt_dtype(tensor->dtype, &ok);
        if (!ok) return OSAI_TT_ERR_INVALID_ARG;

        tt_m::MemoryConfig target_mem;
        std::string err;
        if (!make_mem_config(ctx->device.get(), tensor->mem_layout, tensor->logical_shape, &target_mem, &err)) {
            set_error("osai_tt_tensor_upload_bf16", err);
            return OSAI_TT_ERR_UNSUPPORTED;
        }

        std::vector<bfloat16> host_bf16(num_elems);
        std::memcpy(host_bf16.data(), data_bf16, num_elems * sizeof(uint16_t));

        tt_m::TensorSpec bf16_spec(
            to_tt_shape(tensor->logical_shape),
            tt_m::TensorLayout(
                tt_m::DataType::BFLOAT16,
                tt_m::PageConfig(tt_m::Layout::TILE),
                dram_interleaved_cfg()
            )
        );
        ttnn::Tensor uploaded = ttnn::Tensor::from_vector(std::move(host_bf16), bf16_spec, ctx->device.get());
        if (target_dt != tt_m::DataType::BFLOAT16) {
            tensor->tensor = ttnn::typecast(uploaded, target_dt, target_mem);
        } else if (tensor->mem_layout != OSAI_TT_MEM_DRAM_INTERLEAVED) {
            tensor->tensor = ttnn::to_memory_config(uploaded, target_mem);
        } else {
            tensor->tensor = std::move(uploaded);
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_tensor_upload_bf16", e);
    } catch (...) {
        set_error("osai_tt_tensor_upload_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_tensor_download_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* tensor,
    uint16_t* out_bf16,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !out_bf16) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        ttnn::Tensor t = tensor->tensor;
        if (t.memory_config() != dram_interleaved_cfg()) {
            t = ttnn::to_memory_config(t, dram_interleaved_cfg());
        }
        if (t.dtype() != tt_m::DataType::BFLOAT16) {
            t = ttnn::typecast(t, tt_m::DataType::BFLOAT16, dram_interleaved_cfg());
        }
        std::vector<bfloat16> host_vec = t.to_vector<bfloat16>();
        if (host_vec.size() != num_elems) {
            set_error(
                "osai_tt_tensor_download_bf16",
                "size mismatch: got " + std::to_string(host_vec.size()) + " expected " + std::to_string(num_elems)
            );
            return OSAI_TT_ERR_INVALID_ARG;
        }
        std::memcpy(out_bf16, host_vec.data(), num_elems * sizeof(uint16_t));
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_tensor_download_bf16", e);
    } catch (...) {
        set_error("osai_tt_tensor_download_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_tensor_shape(
    const OsaiTtTensor* tensor,
    uint32_t* out_shape,
    uint32_t max_rank,
    uint32_t* out_rank
) {
    if (!tensor || !tensor->initialized) return OSAI_TT_ERR_INVALID_ARG;
    uint32_t r = static_cast<uint32_t>(tensor->tensor.logical_shape().rank());
    if (out_rank) *out_rank = r;
    if (out_shape) {
        if (max_rank < r) return OSAI_TT_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < r; ++i) {
            out_shape[i] = tensor->tensor.logical_shape()[i];
        }
    }
    return OSAI_TT_OK;
}

int osai_tt_tensor_dtype(const OsaiTtTensor* tensor) {
    if (!tensor || !tensor->initialized) return OSAI_TT_ERR_INVALID_ARG;
    return tensor->dtype;
}

void osai_tt_tensor_destroy(OsaiTtTensor* tensor) {
    if (!tensor) return;
    try {
        delete tensor;
    } catch (...) {}
}

int osai_tt_matmul(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out,
    int transpose_a,
    int transpose_b,
    int math_fidelity
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out || !a->initialized || !b->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        bool ok = false;
        auto mf = to_tt_fidelity(math_fidelity, &ok);
        if (!ok) {
            set_error("osai_tt_matmul", "invalid math_fidelity");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        bool out_ok = false;
        auto out_dt = to_tt_dtype(out->dtype, &out_ok);
        if (!out_ok) out_dt = tt_m::DataType::BFLOAT16;

        // Enable FP32 accumulation & L1 packer acc for HiFi2/3/4; keep LoFi fast for BFP4/BFP8 throughput
        bool fp32_acc = (mf != tt_m::MathFidelity::LoFi);
        bool approx = (mf == tt_m::MathFidelity::LoFi);
        auto cfg = make_compute_cfg(math_fidelity, fp32_acc, approx, /*packer_l1_acc=*/true);

        tt_m::MemoryConfig out_mem = dram_interleaved_cfg();
        std::string err;
        if (!make_mem_config(ctx->device.get(), out->mem_layout, out->logical_shape, &out_mem, &err)) {
            out_mem = dram_interleaved_cfg();
        }

        std::optional<ttnn::Tensor> opt_out = std::nullopt;
        if (out->initialized && out->tensor.is_allocated() &&
            out->tensor.dtype() == out_dt &&
            out->tensor.memory_config() == out_mem &&
            out->tensor.logical_shape().rank() == a->tensor.logical_shape().rank()) {
            // Check exact output shape before reusing buffer
            const auto& sa = a->tensor.logical_shape();
            const auto& sb = b->tensor.logical_shape();
            uint32_t ra = sa.rank(), rb = sb.rank();
            if (ra >= 2 && rb >= 2 && out->tensor.logical_shape().rank() == std::max(ra, rb)) {
                uint32_t m = transpose_a ? sa[ra - 1] : sa[ra - 2];
                uint32_t n = transpose_b ? sb[rb - 2] : sb[rb - 1];
                const auto& so = out->tensor.logical_shape();
                if (so[so.rank() - 2] == m && so[so.rank() - 1] == n) {
                    opt_out = out->tensor;
                }
            }
        }

        ttnn::Tensor res = ttnn::matmul(
            a->tensor,
            b->tensor,
            transpose_a != 0,
            transpose_b != 0,
            out_mem,
            out_dt,
            /*program_config=*/std::nullopt,
            /*activation=*/std::nullopt,
            cfg,
            /*core_grid=*/std::nullopt,
            /*output_tile=*/std::nullopt,
            opt_out
        );
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_matmul", e);
    } catch (...) {
        set_error("osai_tt_matmul", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_rmsnorm_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    OsaiTtTensor* out,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w || !out || !x->initialized || !w->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        tt_m::MemoryConfig out_mem = dram_interleaved_cfg();
        ttnn::Tensor res = ttnn::rms_norm(
            x->tensor,
            eps,
            w->tensor,
            /*bias=*/std::nullopt,
            /*residual_input_tensor=*/std::nullopt,
            out_mem,
            /*program_config=*/std::nullopt,
            cfg
        );
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_BF16;
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_rmsnorm_fwd", e);
    } catch (...) {
        set_error("osai_tt_rmsnorm_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_add(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out || !a->initialized || !b->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(a->tensor, out)
                                                  ? std::optional<ttnn::Tensor>(out->tensor)
                                                  : std::nullopt;
        ttnn::Tensor res = ttnn::add(a->tensor, b->tensor, std::nullopt, dram_interleaved_cfg(), opt_out);
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_add", e);
    } catch (...) {
        set_error("osai_tt_add", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_mul(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out || !a->initialized || !b->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(a->tensor, out)
                                                  ? std::optional<ttnn::Tensor>(out->tensor)
                                                  : std::nullopt;
        ttnn::Tensor res = ttnn::multiply(a->tensor, b->tensor, std::nullopt, dram_interleaved_cfg(), opt_out);
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_mul", e);
    } catch (...) {
        set_error("osai_tt_mul", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_swiglu_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate,
    const OsaiTtTensor* up,
    OsaiTtTensor* out,
    int use_softcap
) {
    clear_error();
    if (!ctx || !ctx->device || !gate || !up || !out || !gate->initialized || !up->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(gate->tensor, out)
                                                  ? std::optional<ttnn::Tensor>(out->tensor)
                                                  : std::nullopt;
        ttnn::Tensor res;
        if (use_softcap) {
            // Model-1 SoftSwiGLU: (4 * tanh(gate/4)) * sigmoid(gate) * (25 * tanh(up/25))
            ttnn::Tensor gc = ttnn::softcap(gate->tensor, 4.0f, dram_interleaved_cfg());
            ttnn::Tensor sig = ttnn::sigmoid(
                gate->tensor,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                dram_interleaved_cfg()
            );
            ttnn::Tensor uc = ttnn::softcap(up->tensor, 25.0f, dram_interleaved_cfg());
            ttnn::Tensor g_act = ttnn::multiply(gc, sig, std::nullopt, dram_interleaved_cfg());
            res = ttnn::multiply(g_act, uc, std::nullopt, dram_interleaved_cfg(), opt_out);
        } else {
            ttnn::Tensor s = ttnn::silu(gate->tensor, dram_interleaved_cfg());
            res = ttnn::multiply(s, up->tensor, std::nullopt, dram_interleaved_cfg(), opt_out);
        }
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_swiglu_fwd", e);
    } catch (...) {
        set_error("osai_tt_swiglu_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_sdpa_causal_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !out ||
        !q->initialized || !k->initialized || !v->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        std::optional<float> scale_opt = (scale > 0.0f) ? std::optional<float>(scale) : std::nullopt;
        auto cfg = make_compute_cfg(OSAI_TT_HIFI2, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
        ttnn::Tensor res = ttnn::transformer::scaled_dot_product_attention(
            q->tensor,
            k->tensor,
            v->tensor,
            /*attn_mask=*/std::nullopt,
            /*is_causal=*/true,
            scale_opt,
            /*sliding_window_size=*/std::nullopt,
            dram_interleaved_cfg(),
            /*program_config=*/std::nullopt,
            cfg
        );
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_BF16;
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_sdpa_causal_fwd", e);
    } catch (...) {
        set_error("osai_tt_sdpa_causal_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_sgd_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    float lr
) {
    clear_error();
    if (!ctx || !ctx->device || !weight || !grad || !weight->initialized || !grad->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        ttnn::Tensor step = ttnn::multiply(grad->tensor, lr, std::nullopt, dram_interleaved_cfg());
        weight->tensor = ttnn::subtract(weight->tensor, step, std::nullopt, dram_interleaved_cfg(), weight->tensor);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_sgd_step", e);
    } catch (...) {
        set_error("osai_tt_sgd_step", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_adamw_step_ex(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    OsaiTtTensor* m,
    OsaiTtTensor* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    int cautious_wd,
    uint32_t step
) {
    clear_error();
    if (!ctx || !ctx->device || !weight || !grad || !m || !v ||
        !weight->initialized || !grad->initialized || !m->initialized || !v->initialized || step == 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        const float step_size = lr / bc1;
        const float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
        const float wd_factor = 1.0f - lr * wd;
        const float lr_wd = lr * wd;

        // Fast path: 1-dispatch bare-metal tt-metalium fused FP32 AdamW (+ CautiousWD) across all Tensix cores
        uint32_t wt = 0, gt = 0, mt = 0, vt = 0;
        const bool fast_eligible =
            !ctx->in_trace_capture &&
            weight->tensor.dtype() == tt_m::DataType::FLOAT32 &&
            grad->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            m->tensor.dtype() == tt_m::DataType::FLOAT32 &&
            v->tensor.dtype() == tt_m::DataType::FLOAT32 &&
            weight->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            grad->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            m->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            v->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            tensor_num_tiles(weight->tensor, &wt) &&
            tensor_num_tiles(grad->tensor, &gt) &&
            tensor_num_tiles(m->tensor, &mt) &&
            tensor_num_tiles(v->tensor, &vt) &&
            wt == gt && wt == mt && wt == vt &&
            weight->tensor.buffer() != nullptr &&
            grad->tensor.buffer() != nullptr &&
            m->tensor.buffer() != nullptr &&
            v->tensor.buffer() != nullptr;

        if (fast_eligible && std::getenv("OSAI_TT_DISABLE_FUSED_ADAMW") == nullptr) {
            auto* w_buf = weight->tensor.buffer();
            auto* g_buf = grad->tensor.buffer();
            auto* m_buf = m->tensor.buffer();
            auto* v_buf = v->tensor.buffer();
            auto grid = ctx->device->compute_with_storage_grid_size();
            MetalKernelKey key{
                4u,
                wt,
                static_cast<uint32_t>(grid.x),
                static_cast<uint32_t>(grid.y),
                static_cast<uint32_t>(w_buf->page_size()),
                static_cast<uint32_t>(g_buf->page_size())
            };
            std::shared_ptr<CachedMetalKernel> ck;
            auto it = ctx->metal_cache.find(key);
            if (it == ctx->metal_cache.end()) {
                ck = build_adamw_f32_kernel(ctx->device.get(), *w_buf, *g_buf, *m_buf, *v_buf, wt);
                ctx->metal_cache.emplace(key, ck);
            } else {
                ck = it->second;
            }
            update_adamw_f32_args(
                *ck,
                ctx->device.get(),
                w_buf->address(),
                g_buf->address(),
                m_buf->address(),
                v_buf->address(),
                float_to_bits(beta1),
                float_to_bits(1.0f - beta1),
                float_to_bits(beta2),
                float_to_bits(1.0f - beta2),
                float_to_bits(inv_sqrt_bc2),
                float_to_bits(eps),
                float_to_bits(step_size),
                float_to_bits(wd_factor),
                float_to_bits(lr_wd),
                cautious_wd != 0 ? 1u : 0u
            );
            tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);
            return OSAI_TT_OK;
        }

        // Exact fallback via ttnn FP32 ops (supports arbitrary dtypes/trace capture/CautiousWD)
        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor g = grad->tensor;
        if (weight->tensor.dtype() == tt_m::DataType::FLOAT32 && g.dtype() != tt_m::DataType::FLOAT32) {
            g = ttnn::typecast(g, tt_m::DataType::FLOAT32, mem);
        }
        // m = beta1 * m + (1 - beta1) * grad
        ttnn::Tensor m1 = ttnn::multiply(m->tensor, beta1, std::nullopt, mem);
        ttnn::Tensor g1 = ttnn::multiply(g, 1.0f - beta1, std::nullopt, mem);
        m->tensor = ttnn::add(m1, g1, std::nullopt, mem, m->tensor);

        // v = beta2 * v + (1 - beta2) * grad^2
        ttnn::Tensor g2 = ttnn::multiply(g, g, std::nullopt, mem);
        ttnn::Tensor v1 = ttnn::multiply(v->tensor, beta2, std::nullopt, mem);
        ttnn::Tensor g2s = ttnn::multiply(g2, 1.0f - beta2, std::nullopt, mem);
        v->tensor = ttnn::add(v1, g2s, std::nullopt, mem, v->tensor);

        ttnn::Tensor sqrt_v = ttnn::sqrt(v->tensor, /*fast_and_approximate_mode=*/false, mem);
        ttnn::Tensor denom = ttnn::add(ttnn::multiply(sqrt_v, inv_sqrt_bc2, std::nullopt, mem), eps, std::nullopt, mem);
        ttnn::Tensor upd = ttnn::multiply(ttnn::divide(m->tensor, denom, std::nullopt, mem), step_size, std::nullopt, mem);
        if (wd != 0.0f) {
            if (cautious_wd != 0) {
                ttnn::Tensor prod = ttnn::multiply(upd, weight->tensor, std::nullopt, mem);
                ttnn::Tensor mask = ttnn::gt(prod, 0.0f, std::nullopt, mem);
                ttnn::Tensor decay = ttnn::multiply(
                    ttnn::multiply(mask, weight->tensor, std::nullopt, mem),
                    lr_wd,
                    std::nullopt,
                    mem
                );
                weight->tensor = ttnn::subtract(
                    ttnn::subtract(weight->tensor, upd, std::nullopt, mem),
                    decay,
                    std::nullopt,
                    mem,
                    weight->tensor
                );
            } else {
                weight->tensor = ttnn::subtract(
                    ttnn::multiply(weight->tensor, wd_factor, std::nullopt, mem),
                    upd,
                    std::nullopt,
                    mem,
                    weight->tensor
                );
            }
        } else {
            weight->tensor = ttnn::subtract(weight->tensor, upd, std::nullopt, mem, weight->tensor);
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_adamw_step_ex", e);
    } catch (...) {
        set_error("osai_tt_adamw_step_ex", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_adamw_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    OsaiTtTensor* m,
    OsaiTtTensor* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t step
) {
    return osai_tt_adamw_step_ex(ctx, weight, grad, m, v, lr, beta1, beta2, eps, wd, /*cautious_wd=*/0, step);
}

int osai_tt_metal_softcap_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* in_tensor,
    OsaiTtTensor* out_tensor,
    float softcap
) {
    clear_error();
    if (!ctx || !ctx->device || !in_tensor || !out_tensor ||
        !in_tensor->initialized || !out_tensor->initialized || softcap == 0.0f) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (in_tensor->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
            out_tensor->tensor.dtype() != tt_m::DataType::BFLOAT16) {
            set_error("osai_tt_metal_softcap_bf16", "requires BF16 tensors");
            return OSAI_TT_ERR_UNSUPPORTED;
        }
        uint32_t in_tiles = 0, out_tiles = 0;
        if (!tensor_num_tiles(in_tensor->tensor, &in_tiles) ||
            !tensor_num_tiles(out_tensor->tensor, &out_tiles) ||
            in_tiles != out_tiles) {
            set_error("osai_tt_metal_softcap_bf16", "requires TILE-layout tensors with equal tile count");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        auto* in_buf = in_tensor->tensor.buffer();
        auto* out_buf = out_tensor->tensor.buffer();
        if (!in_buf || !out_buf) {
            set_error("osai_tt_metal_softcap_bf16", "tensor has no allocated device buffer");
            return OSAI_TT_ERR_DEVICE;
        }

        auto grid = ctx->device->compute_with_storage_grid_size();
        MetalKernelKey key{
            0u,
            in_tiles,
            static_cast<uint32_t>(grid.x),
            static_cast<uint32_t>(grid.y),
            static_cast<uint32_t>(in_buf->page_size()),
            0u
        };
        std::shared_ptr<CachedMetalKernel> ck;

        auto it = ctx->metal_cache.find(key);
        if (it == ctx->metal_cache.end()) {
            if (ctx->in_trace_capture) {
                set_error("osai_tt_metal_softcap_bf16", "warm up kernel once before trace capture");
                return OSAI_TT_ERR_TRACE;
            }
            ck = build_softcap_kernel(ctx->device.get(), *in_buf, *out_buf, in_tiles);
            ctx->metal_cache.emplace(key, ck);
        } else {
            ck = it->second;
        }

        update_softcap_args(
            *ck,
            ctx->device.get(),
            in_buf->address(),
            out_buf->address(),
            float_to_bits(softcap),
            float_to_bits(1.0f / softcap)
        );
        tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_metal_softcap_bf16", e);
    } catch (...) {
        set_error("osai_tt_metal_softcap_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_metal_add_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out ||
        !a->initialized || !b->initialized || !out->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (a->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
            b->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
            out->tensor.dtype() != tt_m::DataType::BFLOAT16) {
            set_error("osai_tt_metal_add_bf16", "requires BF16 tensors");
            return OSAI_TT_ERR_UNSUPPORTED;
        }
        uint32_t ta = 0, tb = 0, to = 0;
        if (!tensor_num_tiles(a->tensor, &ta) ||
            !tensor_num_tiles(b->tensor, &tb) ||
            !tensor_num_tiles(out->tensor, &to) ||
            ta != tb || ta != to) {
            set_error("osai_tt_metal_add_bf16", "requires TILE-layout tensors with equal tile count");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        auto* a_buf = a->tensor.buffer();
        auto* b_buf = b->tensor.buffer();
        auto* out_buf = out->tensor.buffer();
        if (!a_buf || !b_buf || !out_buf) {
            set_error("osai_tt_metal_add_bf16", "tensor has no allocated device buffer");
            return OSAI_TT_ERR_DEVICE;
        }

        auto grid = ctx->device->compute_with_storage_grid_size();
        MetalKernelKey key{
            1u,
            ta,
            static_cast<uint32_t>(grid.x),
            static_cast<uint32_t>(grid.y),
            static_cast<uint32_t>(a_buf->page_size()),
            0u
        };
        std::shared_ptr<CachedMetalKernel> ck;

        auto it = ctx->metal_cache.find(key);
        if (it == ctx->metal_cache.end()) {
            if (ctx->in_trace_capture) {
                set_error("osai_tt_metal_add_bf16", "warm up kernel once before trace capture");
                return OSAI_TT_ERR_TRACE;
            }
            ck = build_add_kernel(ctx->device.get(), *a_buf, *b_buf, *out_buf, ta);
            ctx->metal_cache.emplace(key, ck);
        } else {
            ck = it->second;
        }

        update_add_args(*ck, ctx->device.get(), a_buf->address(), b_buf->address(), out_buf->address());
        tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_metal_add_bf16", e);
    } catch (...) {
        set_error("osai_tt_metal_add_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_metal_silu_mul_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate_bf16,
    const OsaiTtTensor* up_bf16,
    OsaiTtTensor* out_bf16
) {
    clear_error();
    if (!ctx || !ctx->device || !gate_bf16 || !up_bf16 || !out_bf16 ||
        !gate_bf16->initialized || !up_bf16->initialized || !out_bf16->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (gate_bf16->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
            up_bf16->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
            out_bf16->tensor.dtype() != tt_m::DataType::BFLOAT16) {
            set_error("osai_tt_metal_silu_mul_bf16", "requires BF16 tensors");
            return OSAI_TT_ERR_UNSUPPORTED;
        }
        uint32_t tg = 0, tu = 0, to = 0;
        if (!tensor_num_tiles(gate_bf16->tensor, &tg) ||
            !tensor_num_tiles(up_bf16->tensor, &tu) ||
            !tensor_num_tiles(out_bf16->tensor, &to) ||
            tg != tu || tg != to) {
            set_error("osai_tt_metal_silu_mul_bf16", "requires TILE-layout tensors with equal tile count");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        auto* g_buf = gate_bf16->tensor.buffer();
        auto* u_buf = up_bf16->tensor.buffer();
        auto* out_buf = out_bf16->tensor.buffer();
        if (!g_buf || !u_buf || !out_buf) {
            set_error("osai_tt_metal_silu_mul_bf16", "tensor has no allocated device buffer");
            return OSAI_TT_ERR_DEVICE;
        }

        auto grid = ctx->device->compute_with_storage_grid_size();
        MetalKernelKey key{
            2u,
            tg,
            static_cast<uint32_t>(grid.x),
            static_cast<uint32_t>(grid.y),
            static_cast<uint32_t>(g_buf->page_size()),
            0u
        };
        std::shared_ptr<CachedMetalKernel> ck;

        auto it = ctx->metal_cache.find(key);
        if (it == ctx->metal_cache.end()) {
            if (ctx->in_trace_capture) {
                set_error("osai_tt_metal_silu_mul_bf16", "warm up kernel once before trace capture");
                return OSAI_TT_ERR_TRACE;
            }
            ck = build_silu_mul_kernel(ctx->device.get(), *g_buf, *u_buf, *out_buf, tg);
            ctx->metal_cache.emplace(key, ck);
        } else {
            ck = it->second;
        }

        update_add_args(*ck, ctx->device.get(), g_buf->address(), u_buf->address(), out_buf->address());
        tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_metal_silu_mul_bf16", e);
    } catch (...) {
        set_error("osai_tt_metal_silu_mul_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_metal_rmsnorm_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x_bf16,
    const OsaiTtTensor* w_bf16,
    OsaiTtTensor* out_bf16,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x_bf16 || !w_bf16 || !out_bf16 ||
        !x_bf16->initialized || !w_bf16->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto& xs = x_bf16->logical_shape;
        const auto& ws = w_bf16->logical_shape;
        if (xs.size() < 2) {
            return osai_tt_rmsnorm_fwd(ctx, x_bf16, w_bf16, out_bf16, eps);
        }
        const uint32_t d = xs.back();
        if (d == 0 || product_shape(ws.data(), static_cast<uint32_t>(ws.size())) != d) {
            set_error("osai_tt_metal_rmsnorm_bf16", "weight element count must equal last dim D");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        // Clean fallback to ttnn::rms_norm when not tile-aligned BF16 DRAM-interleaved
        // or when hidden dim D exceeds L1 single-row capacity (Wt > 128, i.e., D > 4096).
        constexpr uint32_t kMaxWt = 128u;
        const uint32_t wt = d / 32u;
        const bool eligible =
            x_bf16->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            w_bf16->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            out_bf16->initialized &&
            out_bf16->tensor.is_allocated() &&
            out_bf16->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            x_bf16->tensor.layout() == tt_m::Layout::TILE &&
            w_bf16->tensor.layout() == tt_m::Layout::TILE &&
            out_bf16->tensor.layout() == tt_m::Layout::TILE &&
            x_bf16->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            w_bf16->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            out_bf16->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            (d % 32u) == 0 &&
            wt > 0 && wt <= kMaxWt &&
            out_bf16->logical_shape == xs;
        if (!eligible) {
            return osai_tt_rmsnorm_fwd(ctx, x_bf16, w_bf16, out_bf16, eps);
        }

        uint32_t x_tiles = 0, w_tiles = 0, out_tiles = 0;
        if (!tensor_num_tiles(x_bf16->tensor, &x_tiles) ||
            !tensor_num_tiles(w_bf16->tensor, &w_tiles) ||
            !tensor_num_tiles(out_bf16->tensor, &out_tiles) ||
            x_tiles != out_tiles || w_tiles != wt || (x_tiles % wt) != 0) {
            return osai_tt_rmsnorm_fwd(ctx, x_bf16, w_bf16, out_bf16, eps);
        }
        const uint32_t mt = x_tiles / wt;

        auto* x_buf = x_bf16->tensor.buffer();
        auto* w_buf = w_bf16->tensor.buffer();
        auto* out_buf = out_bf16->tensor.buffer();
        if (!x_buf || !w_buf || !out_buf) {
            set_error("osai_tt_metal_rmsnorm_bf16", "tensor has no allocated device buffer");
            return OSAI_TT_ERR_DEVICE;
        }

        auto grid = ctx->device->compute_with_storage_grid_size();
        MetalKernelKey key{
            3u,
            x_tiles,
            static_cast<uint32_t>(grid.x),
            static_cast<uint32_t>(grid.y),
            static_cast<uint32_t>(x_buf->page_size()),
            wt
        };
        std::shared_ptr<CachedMetalKernel> ck;

        auto it = ctx->metal_cache.find(key);
        if (it == ctx->metal_cache.end()) {
            if (ctx->in_trace_capture) {
                set_error("osai_tt_metal_rmsnorm_bf16", "warm up kernel once before trace capture");
                return OSAI_TT_ERR_TRACE;
            }
            ck = build_rmsnorm_kernel(ctx->device.get(), *x_buf, *w_buf, *out_buf, mt, wt);
            ctx->metal_cache.emplace(key, ck);
        } else {
            ck = it->second;
        }

        const float inv_d = 1.0f / static_cast<float>(d);
        update_rmsnorm_args(
            *ck,
            ctx->device.get(),
            x_buf->address(),
            w_buf->address(),
            out_buf->address(),
            wt,
            float_to_bits(inv_d),
            float_to_bits(eps)
        );
        tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_metal_rmsnorm_bf16", e);
    } catch (...) {
        set_error("osai_tt_metal_rmsnorm_bf16", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_cast(OsaiTtCtx* ctx, const OsaiTtTensor* src, OsaiTtTensor* dst) {
    clear_error();
    if (!ctx || !ctx->device || !src || !dst || !src->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        bool ok = false;
        auto target_dt = to_tt_dtype(dst->dtype, &ok);
        if (!ok) {
            set_error("osai_tt_cast", "invalid dst dtype");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        tt_m::MemoryConfig dst_mem;
        std::string err;
        if (!make_mem_config(ctx->device.get(), dst->mem_layout, src->logical_shape, &dst_mem, &err)) {
            set_error("osai_tt_cast", err);
            return OSAI_TT_ERR_UNSUPPORTED;
        }
        std::optional<ttnn::Tensor> opt_out = std::nullopt;
        if (dst->initialized && dst->tensor.is_allocated() &&
            dst->tensor.dtype() == target_dt &&
            dst->tensor.layout() == src->tensor.layout() &&
            dst->tensor.logical_shape() == src->tensor.logical_shape() &&
            dst->tensor.memory_config() == dst_mem) {
            opt_out = dst->tensor;
        }
        ttnn::Tensor res;
        if (src->tensor.dtype() == target_dt && src->tensor.memory_config() == dst_mem && !opt_out.has_value()) {
            res = ttnn::identity(src->tensor, dst_mem);
        } else {
            res = ttnn::typecast(src->tensor, target_dt, dst_mem, opt_out);
        }
        dst->tensor = std::move(res);
        dst->logical_shape.assign(dst->tensor.logical_shape().cbegin(), dst->tensor.logical_shape().cend());
        dst->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_cast", e);
    } catch (...) {
        set_error("osai_tt_cast", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_zero(OsaiTtCtx* ctx, OsaiTtTensor* tensor) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        bool ok = false;
        auto dt = to_tt_dtype(tensor->dtype, &ok);
        if (!ok) return OSAI_TT_ERR_INVALID_ARG;
        tt_m::MemoryConfig mem;
        std::string err;
        if (!make_mem_config(ctx->device.get(), tensor->mem_layout, tensor->logical_shape, &mem, &err)) {
            set_error("osai_tt_zero", err);
            return OSAI_TT_ERR_UNSUPPORTED;
        }
        tensor->tensor = ttnn::full(
            to_tt_shape(tensor->logical_shape),
            0.0f,
            dt,
            tt_m::Layout::TILE,
            std::ref(*ctx->device),
            mem
        );
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_zero", e);
    } catch (...) {
        set_error("osai_tt_zero", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_add_inplace(OsaiTtCtx* ctx, OsaiTtTensor* dst, const OsaiTtTensor* src) {
    clear_error();
    if (!ctx || !ctx->device || !dst || !src || !dst->initialized || !src->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor s = src->tensor;
        if (s.dtype() != dst->tensor.dtype()) {
            s = ttnn::typecast(s, dst->tensor.dtype(), mem);
        }
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(dst->tensor, dst)
                                                  ? std::optional<ttnn::Tensor>(dst->tensor)
                                                  : std::nullopt;
        dst->tensor = ttnn::add(dst->tensor, s, std::nullopt, mem, opt_out);
        dst->logical_shape.assign(dst->tensor.logical_shape().cbegin(), dst->tensor.logical_shape().cend());
        dst->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_add_inplace", e);
    } catch (...) {
        set_error("osai_tt_add_inplace", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_sum_sq_f32(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* tensor,
    float* out_sum_sq_f32
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !out_sum_sq_f32) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        ttnn::Tensor tf = ensure_f32(tensor->tensor, mem);
        ttnn::Tensor sq = ttnn::square(tf, mem);
        ttnn::Tensor s = ttnn::sum(sq, std::nullopt, /*keepdim=*/false, mem, cfg);
        std::vector<float> vals = s.to_vector<float>();
        double acc = 0.0;
        for (float v : vals) {
            acc += static_cast<double>(v);
        }
        *out_sum_sq_f32 = static_cast<float>(acc);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_sum_sq_f32", e);
    } catch (...) {
        set_error("osai_tt_sum_sq_f32", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_scale_inplace(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(tensor->tensor, tensor)
                                                  ? std::optional<ttnn::Tensor>(tensor->tensor)
                                                  : std::nullopt;
        tensor->tensor = ttnn::multiply(tensor->tensor, scale, std::nullopt, mem, opt_out);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_scale_inplace", e);
    } catch (...) {
        set_error("osai_tt_scale_inplace", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_rmsnorm_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    OsaiTtTensor* dw,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w || !dy || !dx || !dw ||
        !x->initialized || !w->initialized || !dy->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto& xs = x->logical_shape;
        const auto& ys = dy->logical_shape;
        if (xs.size() < 2 || xs != ys) {
            set_error("osai_tt_rmsnorm_bwd", "x and dy must have matching rank>=2 shapes");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        uint32_t d = xs.back();
        size_t m_sz = product_shape(xs.data(), static_cast<uint32_t>(xs.size())) / d;
        uint32_t m = static_cast<uint32_t>(m_sz);
        if (m == 0 || d == 0) return OSAI_TT_ERR_INVALID_ARG;
        const auto& ws = w->logical_shape;
        if (product_shape(ws.data(), static_cast<uint32_t>(ws.size())) != d) {
            set_error("osai_tt_rmsnorm_bwd", "w element count must equal last dim D");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        // Fast path: 1-dispatch bare-metal tt-metalium fused rmsnorm_bwd across all Tensix cores
        // (eliminates ~15 full [BT, D] FP32 DRAM passes per norm!).
        const uint32_t wt = d / 32u;
        const uint32_t mt = m / 32u;
        constexpr uint32_t kMaxWt = 128u;
        uint32_t x_tiles = 0, dy_tiles = 0, w_tiles = 0;
        bool metal_eligible =
            !ctx->in_trace_capture &&
            std::getenv("OSAI_TT_DISABLE_METAL_RMSNORM_BWD") == nullptr &&
            x->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            dy->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            w->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            x->tensor.layout() == tt_m::Layout::TILE &&
            dy->tensor.layout() == tt_m::Layout::TILE &&
            w->tensor.layout() == tt_m::Layout::TILE &&
            x->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            dy->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            w->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            (d % 32u) == 0u &&
            (m % 32u) == 0u &&
            wt > 0u && wt <= kMaxWt &&
            mt > 0u &&
            tensor_num_tiles(x->tensor, &x_tiles) &&
            tensor_num_tiles(dy->tensor, &dy_tiles) &&
            tensor_num_tiles(w->tensor, &w_tiles) &&
            x_tiles == dy_tiles &&
            x_tiles == mt * wt &&
            w_tiles == wt &&
            x->tensor.buffer() != nullptr &&
            dy->tensor.buffer() != nullptr &&
            w->tensor.buffer() != nullptr;

        if (metal_eligible) {
            const uint32_t bf16_b = static_cast<uint32_t>(x->tensor.buffer()->page_size());
            const uint32_t f32_b = 4096u;
            const uint32_t fixed_b = 23u * bf16_b + 4u * f32_b;
            const uint32_t single_b = fixed_b + (6u * bf16_b + 2u * f32_b) * wt + f32_b;
            if (single_b <= 1120u * 1024u) {
                auto grid = ctx->device->compute_with_storage_grid_size();
                auto [num_cores, _ac, _g1, _g2, _w1, _w2] = tt_m::split_work_to_cores(grid, mt);
                (void)_ac; (void)_g1; (void)_g2; (void)_w1; (void)_w2;
                ttnn::Tensor dx_out = ttnn::empty(to_tt_shape(xs), tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), mem);
                ttnn::Tensor dw_part = ttnn::empty(
                    tt_m::Shape({num_cores, d}), tt_m::DataType::FLOAT32, tt_m::Layout::ROW_MAJOR, ctx->device.get(), mem
                );
                auto* x_buf = x->tensor.buffer();
                auto* dy_buf = dy->tensor.buffer();
                auto* w_buf = w->tensor.buffer();
                auto* dx_buf = dx_out.buffer();
                auto* dw_part_buf = dw_part.buffer();
                if (dx_buf != nullptr && dw_part_buf != nullptr) {
                    MetalKernelKey key{
                        8u, x_tiles, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
                        bf16_b, wt
                    };
                    std::shared_ptr<CachedMetalKernel> ck;
                    auto it = ctx->metal_cache.find(key);
                    if (it == ctx->metal_cache.end()) {
                        ck = build_rmsnorm_bwd_kernel(ctx->device.get(), *x_buf, *dy_buf, *w_buf, *dx_buf, *dw_part_buf, mt, wt);
                        ctx->metal_cache.emplace(key, ck);
                    } else {
                        ck = it->second;
                    }
                    const float inv_d = 1.0f / static_cast<float>(d);
                    update_rmsnorm_bwd_args(
                        *ck, ctx->device.get(),
                        x_buf->address(), dy_buf->address(), w_buf->address(),
                        dx_buf->address(), dw_part_buf->address(),
                        wt, float_to_bits(inv_d), float_to_bits(eps)
                    );
                    tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);

                    // Reduce tiny [num_cores, D] FP32 partial sums on device (~0.05 ms)
                    ttnn::Tensor dw_tile = ttnn::to_layout(dw_part, tt_m::Layout::TILE, std::nullopt, mem);
                    ttnn::Tensor dw_2d = ttnn::sum(dw_tile, 0, /*keepdim=*/true, mem, cfg);
                    ttnn::Tensor dw_res = (ws.size() == 1) ? ttnn::reshape(dw_2d, tt_m::Shape({d}), mem) : dw_2d;

                    dx->tensor = cast_to_handle(dx_out, dx, mem);
                    dx->logical_shape = xs;
                    dx->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
                    dx->initialized = true;

                    dw->tensor = cast_to_handle(dw_res, dw, mem);
                    dw->logical_shape = ws;
                    dw->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
                    dw->initialized = true;
                    return OSAI_TT_OK;
                }
            }
        }

        ttnn::Tensor xf = ensure_f32(x->tensor, mem);
        ttnn::Tensor dyf = ensure_f32(dy->tensor, mem);
        ttnn::Tensor wf = ensure_f32(w->tensor, mem);

        if (xs.size() > 2) {
            xf = ttnn::reshape(xf, tt_m::Shape({m, d}), mem);
            dyf = ttnn::reshape(dyf, tt_m::Shape({m, d}), mem);
        }
        if (ws.size() != 2 || ws[0] != 1u || ws[1] != d) {
            wf = ttnn::reshape(wf, tt_m::Shape({1u, d}), mem);
        }

        // Compute in FP32 for exact gradients across small eps & wide magnitudes
        ttnn::Tensor x2 = ttnn::square(xf, mem);
        ttnn::Tensor ms = ttnn::mean(x2, -1, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor ms_eps = ttnn::add(ms, eps, std::nullopt, mem);
        ttnn::Tensor inv = ttnn::rsqrt(ms_eps, /*fast_and_approximate_mode=*/false, mem);
        ttnn::Tensor x_hat = ttnn::multiply(xf, inv, std::nullopt, mem);

        // dw = sum(dy * x_hat, dim=0)
        ttnn::Tensor dy_xh = ttnn::multiply(dyf, x_hat, std::nullopt, mem);
        ttnn::Tensor dw_2d = ttnn::sum(dy_xh, 0, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor dw_res = dw_2d;
        if (ws.size() == 1) {
            dw_res = ttnn::reshape(dw_2d, tt_m::Shape({d}), mem);
        }

        // dx = inv * (dy * w - x_hat * mean(dy * w * x_hat, dim=-1, keepdim=true))
        ttnn::Tensor dy_w = ttnn::multiply(dyf, wf, std::nullopt, mem);
        ttnn::Tensor proj = ttnn::mean(ttnn::multiply(dy_w, x_hat, std::nullopt, mem), -1, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor dx_2d = ttnn::multiply(
            inv,
            ttnn::subtract(dy_w, ttnn::multiply(x_hat, proj, std::nullopt, mem), std::nullopt, mem),
            std::nullopt,
            mem
        );
        ttnn::Tensor dx_res = dx_2d;
        if (xs.size() > 2) {
            dx_res = ttnn::reshape(dx_2d, to_tt_shape(xs), mem);
        }

        dx->tensor = cast_to_handle(dx_res, dx, mem);
        dx->logical_shape = xs;
        dx->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dx->initialized = true;

        dw->tensor = cast_to_handle(dw_res, dw, mem);
        dw->logical_shape = ws;
        dw->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dw->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_rmsnorm_bwd", e);
    } catch (...) {
        set_error("osai_tt_rmsnorm_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_swiglu_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate,
    const OsaiTtTensor* up,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dgate,
    OsaiTtTensor* dup,
    int use_softcap
) {
    clear_error();
    if (!ctx || !ctx->device || !gate || !up || !dout || !dgate || !dup ||
        !gate->initialized || !up->initialized || !dout->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (gate->logical_shape != up->logical_shape || gate->logical_shape != dout->logical_shape) {
            set_error("osai_tt_swiglu_bwd", "gate, up, dout must have identical shapes");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const auto mem = dram_interleaved_cfg();
        uint32_t g_tiles = 0;
        const bool can_metal =
            !ctx->in_trace_capture &&
            std::getenv("OSAI_TT_DISABLE_METAL_SWIGLU_BWD") == nullptr &&
            gate->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            up->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            dout->tensor.dtype() == tt_m::DataType::BFLOAT16 &&
            gate->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            up->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            dout->mem_layout == OSAI_TT_MEM_DRAM_INTERLEAVED &&
            tensor_num_tiles(gate->tensor, &g_tiles) &&
            gate->tensor.buffer() != nullptr &&
            up->tensor.buffer() != nullptr &&
            dout->tensor.buffer() != nullptr;

        if (can_metal) {
            const tt_m::Shape shp = to_tt_shape(gate->logical_shape);
            ttnn::Tensor dg_out = ttnn::empty(shp, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), mem);
            ttnn::Tensor du_out = ttnn::empty(shp, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), mem);
            auto grid = ctx->device->compute_with_storage_grid_size();
            MetalKernelKey key{
                6u, g_tiles, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
                static_cast<uint32_t>(gate->tensor.buffer()->page_size()), 0u
            };
            std::shared_ptr<CachedMetalKernel> ck;
            auto it = ctx->metal_cache.find(key);
            if (it == ctx->metal_cache.end()) {
                ck = build_swiglu_bwd_kernel(
                    ctx->device.get(), *gate->tensor.buffer(), *up->tensor.buffer(), *dout->tensor.buffer(),
                    *dg_out.buffer(), *du_out.buffer(), g_tiles
                );
                ctx->metal_cache.emplace(key, ck);
            } else {
                ck = it->second;
            }
            update_swiglu_bwd_args(
                *ck, ctx->device.get(),
                gate->tensor.buffer()->address(), up->tensor.buffer()->address(), dout->tensor.buffer()->address(),
                dg_out.buffer()->address(), du_out.buffer()->address(),
                use_softcap ? 1u : 0u
            );
            tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), ck->workload, /*blocking=*/false);

            dgate->tensor = cast_to_handle(dg_out, dgate, mem);
            dgate->logical_shape = gate->logical_shape;
            dgate->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
            dgate->initialized = true;

            dup->tensor = cast_to_handle(du_out, dup, mem);
            dup->logical_shape = up->logical_shape;
            dup->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
            dup->initialized = true;
            return OSAI_TT_OK;
        }

        ttnn::Tensor g = ensure_f32(gate->tensor, mem);
        ttnn::Tensor u = ensure_f32(up->tensor, mem);
        ttnn::Tensor do_t = ensure_f32(dout->tensor, mem);
        ttnn::Tensor sig = ttnn::sigmoid(
            g,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            mem
        );
        ttnn::Tensor one_minus_sig = ttnn::rsub_sfpu(sig, 1.0f, mem);

        ttnn::Tensor dg_res;
        ttnn::Tensor du_res;
        if (use_softcap) {
            // gc = 4 * tanh(g / 4), uc = 25 * tanh(u / 25), y = gc * sig * uc
            // d(gc)/dg = 1 - (gc / 4)^2 = 1 - 0.0625 * gc^2
            // d(uc)/du = 1 - (uc / 25)^2 = 1 - 0.0016 * uc^2
            ttnn::Tensor gc = ttnn::multiply(
                ttnn::tanh(ttnn::multiply(g, 0.25f, std::nullopt, mem), mem, std::nullopt, false),
                4.0f, std::nullopt, mem
            );
            ttnn::Tensor uc = ttnn::multiply(
                ttnn::tanh(ttnn::multiply(u, 0.04f, std::nullopt, mem), mem, std::nullopt, false),
                25.0f, std::nullopt, mem
            );
            ttnn::Tensor dgc = ttnn::rsub_sfpu(ttnn::multiply(ttnn::square(gc, mem), 0.0625f, std::nullopt, mem), 1.0f, mem);
            ttnn::Tensor duc = ttnn::rsub_sfpu(ttnn::multiply(ttnn::square(uc, mem), 0.0016f, std::nullopt, mem), 1.0f, mem);
            ttnn::Tensor g_act = ttnn::multiply(gc, sig, std::nullopt, mem);
            ttnn::Tensor dg_act = ttnn::add(
                ttnn::multiply(dgc, sig, std::nullopt, mem),
                ttnn::multiply(g_act, one_minus_sig, std::nullopt, mem),
                std::nullopt, mem
            );
            dg_res = ttnn::multiply(ttnn::multiply(do_t, uc, std::nullopt, mem), dg_act, std::nullopt, mem);
            du_res = ttnn::multiply(ttnn::multiply(do_t, g_act, std::nullopt, mem), duc, std::nullopt, mem);
        } else {
            // y = silu(g) * u = (g * sig) * u
            ttnn::Tensor silu_g = ttnn::multiply(g, sig, std::nullopt, mem);
            ttnn::Tensor d_silu = ttnn::multiply(
                sig,
                ttnn::add(ttnn::multiply(g, one_minus_sig, std::nullopt, mem), 1.0f, std::nullopt, mem),
                std::nullopt, mem
            );
            dg_res = ttnn::multiply(ttnn::multiply(do_t, u, std::nullopt, mem), d_silu, std::nullopt, mem);
            du_res = ttnn::multiply(do_t, silu_g, std::nullopt, mem);
        }

        dgate->tensor = cast_to_handle(dg_res, dgate, mem);
        dgate->logical_shape = gate->logical_shape;
        dgate->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dgate->initialized = true;

        dup->tensor = cast_to_handle(du_res, dup, mem);
        dup->logical_shape = up->logical_shape;
        dup->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dup->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_swiglu_bwd", e);
    } catch (...) {
        set_error("osai_tt_swiglu_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_ce_fwd_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* logits,
    const uint32_t* targets_host,
    int bt,
    int vocab,
    float softcap,
    OsaiTtTensor* dlogits_out,
    float* out_loss_f32
) {
    clear_error();
    if (!ctx || !ctx->device || !logits || !logits->initialized || !targets_host ||
        !out_loss_f32 || bt <= 0 || vocab <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const size_t n = static_cast<size_t>(bt) * static_cast<size_t>(vocab);
        if (product_shape(logits->logical_shape.data(), static_cast<uint32_t>(logits->logical_shape.size())) != n) {
            set_error("osai_tt_ce_fwd_bwd", "logits element count != bt * vocab");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        for (int r = 0; r < bt; ++r) {
            if (targets_host[r] >= static_cast<uint32_t>(vocab)) {
                set_error("osai_tt_ce_fwd_bwd", "target token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        std::vector<float> z = download_tensor_f32(logits, n);
        std::vector<float> grad(dlogits_out ? n : 0, 0.0f);
        std::vector<double> s_row(static_cast<size_t>(vocab));
        const bool use_cap = (softcap > 0.0f);
        const double cap = static_cast<double>(softcap);
        const double inv_cap = use_cap ? (1.0 / cap) : 0.0;
        const double inv_bt = 1.0 / static_cast<double>(bt);
        double total_loss = 0.0;

        for (int r = 0; r < bt; ++r) {
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(vocab);
            double mx = -1e300;
            for (int c = 0; c < vocab; ++c) {
                double val = static_cast<double>(z[base + static_cast<size_t>(c)]);
                if (use_cap) {
                    val = cap * std::tanh(val * inv_cap);
                }
                s_row[static_cast<size_t>(c)] = val;
                if (val > mx) mx = val;
            }
            double sum_exp = 0.0;
            for (int c = 0; c < vocab; ++c) {
                sum_exp += std::exp(s_row[static_cast<size_t>(c)] - mx);
            }
            const double lse = mx + std::log(sum_exp);
            const uint32_t tgt = targets_host[r];
            total_loss += (lse - s_row[static_cast<size_t>(tgt)]);

            if (dlogits_out) {
                for (int c = 0; c < vocab; ++c) {
                    const double s = s_row[static_cast<size_t>(c)];
                    const double p = std::exp(s - lse);
                    double g = (p - (static_cast<uint32_t>(c) == tgt ? 1.0 : 0.0)) * inv_bt;
                    if (use_cap) {
                        const double t = s * inv_cap;
                        g *= (1.0 - t * t);
                    }
                    grad[base + static_cast<size_t>(c)] = static_cast<float>(g);
                }
            }
        }
        *out_loss_f32 = static_cast<float>(total_loss * inv_bt);

        if (dlogits_out) {
            dlogits_out->logical_shape = logits->logical_shape;
            upload_tensor_f32(ctx, dlogits_out, grad);
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_ce_fwd_bwd", e);
    } catch (...) {
        set_error("osai_tt_ce_fwd_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_embed_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* weight,
    const uint32_t* tokens_host,
    int bt,
    int d_model,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !weight || !weight->initialized || !tokens_host || !out ||
        bt <= 0 || d_model <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (weight->logical_shape.size() != 2 || weight->logical_shape[1] != static_cast<uint32_t>(d_model)) {
            set_error("osai_tt_embed_fwd", "weight must have shape [vocab, d_model]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t vocab = weight->logical_shape[0];
        for (int r = 0; r < bt; ++r) {
            if (tokens_host[r] >= vocab) {
                set_error("osai_tt_embed_fwd", "token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        const size_t w_elems = static_cast<size_t>(vocab) * static_cast<size_t>(d_model);
        std::vector<float> w_host = download_tensor_f32(weight, w_elems);
        std::vector<float> out_host(static_cast<size_t>(bt) * static_cast<size_t>(d_model));
        for (int r = 0; r < bt; ++r) {
            const uint32_t tok = tokens_host[r];
            std::memcpy(
                out_host.data() + static_cast<size_t>(r) * d_model,
                w_host.data() + static_cast<size_t>(tok) * d_model,
                static_cast<size_t>(d_model) * sizeof(float)
            );
        }
        out->logical_shape = {static_cast<uint32_t>(bt), static_cast<uint32_t>(d_model)};
        upload_tensor_f32(ctx, out, out_host);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_embed_fwd", e);
    } catch (...) {
        set_error("osai_tt_embed_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_embed_bwd(
    OsaiTtCtx* ctx,
    const uint32_t* tokens_host,
    int bt,
    int vocab,
    int d_model,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dweight
) {
    clear_error();
    if (!ctx || !ctx->device || !tokens_host || !dy || !dy->initialized || !dweight ||
        bt <= 0 || vocab <= 0 || d_model <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        for (int r = 0; r < bt; ++r) {
            if (tokens_host[r] >= static_cast<uint32_t>(vocab)) {
                set_error("osai_tt_embed_bwd", "token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        const size_t dy_elems = static_cast<size_t>(bt) * static_cast<size_t>(d_model);
        if (product_shape(dy->logical_shape.data(), static_cast<uint32_t>(dy->logical_shape.size())) != dy_elems) {
            set_error("osai_tt_embed_bwd", "dy element count != bt * d_model");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        std::vector<float> dy_host = download_tensor_f32(dy, dy_elems);
        std::vector<float> dw_host(static_cast<size_t>(vocab) * static_cast<size_t>(d_model), 0.0f);
        for (int r = 0; r < bt; ++r) {
            const size_t dst_row = static_cast<size_t>(tokens_host[r]) * static_cast<size_t>(d_model);
            const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(d_model);
            for (int c = 0; c < d_model; ++c) {
                dw_host[dst_row + static_cast<size_t>(c)] += dy_host[src_row + static_cast<size_t>(c)];
            }
        }
        dweight->logical_shape = {static_cast<uint32_t>(vocab), static_cast<uint32_t>(d_model)};
        upload_tensor_f32(ctx, dweight, dw_host);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_embed_bwd", e);
    } catch (...) {
        set_error("osai_tt_embed_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_gqa_causal_fwd_train(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !out || !probs_out ||
        !q->initialized || !k->initialized || !v->initialized ||
        n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || (n_heads % n_kv_heads) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (q->logical_shape.size() != 2 || k->logical_shape.size() != 2 || v->logical_shape.size() != 2) {
            set_error("osai_tt_gqa_causal_fwd_train", "q, k, v must be 2D [T, dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t t_len = q->logical_shape[0];
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;
        if (t_len == 0 || q->logical_shape[1] != q_dim ||
            k->logical_shape[0] != t_len || k->logical_shape[1] != kv_dim ||
            v->logical_shape[0] != t_len || v->logical_shape[1] != kv_dim) {
            set_error("osai_tt_gqa_causal_fwd_train", "q/k/v shape mismatch with head config");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

        ttnn::Tensor q_bf16 = (q->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q->tensor
                                  : ttnn::typecast(q->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k->tensor
                                  : ttnn::typecast(k->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v->tensor
                                  : ttnn::typecast(v->tensor, tt_m::DataType::BFLOAT16, mem);

        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({1u, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({1u, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({1u, t_len, h_kv, dh}), mem), 1, 2, mem);

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        ttnn::Tensor scores = ttnn::matmul(
            q4, k_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        const ttnn::Tensor& mask = get_or_create_causal_mask(ctx, t_len);
        ttnn::Tensor scores_masked = ttnn::add(
            ttnn::multiply(scores, eff_scale, std::nullopt, mem),
            mask,
            std::nullopt,
            mem
        );
        ttnn::Tensor probs = ttnn::softmax(
            scores_masked, -1, mem, cfg, /*numeric_stable=*/true
        );
        ttnn::Tensor o4 = ttnn::matmul(
            probs, v_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        ttnn::Tensor o2 = ttnn::reshape(ttnn::transpose(o4, 1, 2, mem), tt_m::Shape({t_len, q_dim}), mem);

        out->tensor = cast_to_handle(o2, out, mem);
        out->logical_shape = {t_len, q_dim};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;

        probs_out->tensor = cast_to_handle(probs, probs_out, mem);
        probs_out->logical_shape = {1u, h, t_len, t_len};
        probs_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        probs_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_causal_fwd_train", e);
    } catch (...) {
        set_error("osai_tt_gqa_causal_fwd_train", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_gqa_causal_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq,
    OsaiTtTensor* dk,
    OsaiTtTensor* dv,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !probs || !dout || !dq || !dk || !dv ||
        !q->initialized || !k->initialized || !v->initialized || !probs->initialized || !dout->initialized ||
        n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || (n_heads % n_kv_heads) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t t_len = q->logical_shape[0];
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;
        if (q->logical_shape.size() != 2 || k->logical_shape.size() != 2 ||
            v->logical_shape.size() != 2 || dout->logical_shape.size() != 2 ||
            t_len == 0 || q->logical_shape[1] != q_dim || dout->logical_shape[0] != t_len ||
            dout->logical_shape[1] != q_dim || k->logical_shape[0] != t_len ||
            k->logical_shape[1] != kv_dim || v->logical_shape[0] != t_len ||
            v->logical_shape[1] != kv_dim) {
            set_error("osai_tt_gqa_causal_bwd", "shape mismatch with head config");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

        ttnn::Tensor q_bf16 = (q->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q->tensor : ttnn::typecast(q->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k->tensor : ttnn::typecast(k->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v->tensor : ttnn::typecast(v->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor p_bf16 = (probs->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? probs->tensor : ttnn::typecast(probs->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor do_bf16 = (dout->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                   ? dout->tensor : ttnn::typecast(dout->tensor, tt_m::DataType::BFLOAT16, mem);

        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({1u, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({1u, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({1u, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor do4 = ttnn::transpose(ttnn::reshape(do_bf16, tt_m::Shape({1u, t_len, h, dh}), mem), 1, 2, mem);

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        // dV_exp = P^T @ dO
        ttnn::Tensor dv_exp = ttnn::matmul(
            p_bf16, do4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        // dP = dO @ V_exp^T
        ttnn::Tensor dp_bf16 = ttnn::matmul(
            do4, v_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        // Softmax backward in FP32 to prevent cancellation in (dP - row_dot)
        ttnn::Tensor p_f32 = ensure_f32(p_bf16, mem);
        ttnn::Tensor dp_f32 = ensure_f32(dp_bf16, mem);
        ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_f32, p_f32, std::nullopt, mem), -1, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor ds_f32 = ttnn::multiply(
            ttnn::multiply(p_f32, ttnn::subtract(dp_f32, row_dot, std::nullopt, mem), std::nullopt, mem),
            eff_scale, std::nullopt, mem
        );
        ttnn::Tensor ds_bf16 = ttnn::typecast(ds_f32, tt_m::DataType::BFLOAT16, mem);

        // dQ = dS @ K_exp, dK_exp = dS^T @ Q
        ttnn::Tensor dq4 = ttnn::matmul(
            ds_bf16, k_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        ttnn::Tensor dk_exp = ttnn::matmul(
            ds_bf16, q4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );

        ttnn::Tensor dk4 = dk_exp;
        ttnn::Tensor dv4 = dv_exp;
        if (groups > 1u) {
            dk4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dk_exp, tt_m::Shape({h_kv, groups, t_len, dh}), mem), 1, /*keepdim=*/false, mem, cfg),
                tt_m::Shape({1u, h_kv, t_len, dh}),
                mem
            );
            dv4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dv_exp, tt_m::Shape({h_kv, groups, t_len, dh}), mem), 1, /*keepdim=*/false, mem, cfg),
                tt_m::Shape({1u, h_kv, t_len, dh}),
                mem
            );
        }

        ttnn::Tensor dq2 = ttnn::reshape(ttnn::transpose(dq4, 1, 2, mem), tt_m::Shape({t_len, q_dim}), mem);
        ttnn::Tensor dk2 = ttnn::reshape(ttnn::transpose(dk4, 1, 2, mem), tt_m::Shape({t_len, kv_dim}), mem);
        ttnn::Tensor dv2 = ttnn::reshape(ttnn::transpose(dv4, 1, 2, mem), tt_m::Shape({t_len, kv_dim}), mem);

        dq->tensor = cast_to_handle(dq2, dq, mem);
        dq->logical_shape = {t_len, q_dim};
        dq->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dq->initialized = true;

        dk->tensor = cast_to_handle(dk2, dk, mem);
        dk->logical_shape = {t_len, kv_dim};
        dk->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dk->initialized = true;

        dv->tensor = cast_to_handle(dv2, dv, mem);
        dv->logical_shape = {t_len, kv_dim};
        dv->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dv->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_causal_bwd", e);
    } catch (...) {
        set_error("osai_tt_gqa_causal_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

static int rope_half_split_impl(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int n_heads,
    int head_dim,
    float rope_theta,
    bool inverse,
    const char* fn_name
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !out || !x->initialized ||
        n_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t row_dim = h * dh;
        if (x->logical_shape.size() != 2 || x->logical_shape[0] == 0 || x->logical_shape[1] != row_dim) {
            set_error(fn_name, "x must be 2D [T, n_heads * head_dim] with T > 0");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t t_len = x->logical_shape[0];
        const auto mem = dram_interleaved_cfg();

        ttnn::Tensor x_bf16 = (x->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? x->tensor
                                  : ttnn::typecast(x->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor x4 = ttnn::transpose(ttnn::reshape(x_bf16, tt_m::Shape({1u, t_len, h, dh}), mem), 1, 2, mem);

        const auto& rope = get_or_build_rope_exact(ctx, t_len, dh, rope_theta);
        ttnn::Tensor y4 = apply_rope_half_split(x4, rope.cos_tile, inverse ? rope.neg_sin_tile : rope.sin_tile, mem);
        ttnn::Tensor y2 = ttnn::reshape(ttnn::transpose(y4, 1, 2, mem), tt_m::Shape({t_len, row_dim}), mem);

        out->tensor = cast_to_handle(y2, out, mem);
        out->logical_shape = {t_len, row_dim};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception(fn_name, e);
    } catch (...) {
        set_error(fn_name, "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_rope_half_split_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    return rope_half_split_impl(ctx, x, out, n_heads, head_dim, rope_theta, /*inverse=*/false, "osai_tt_rope_half_split_fwd");
}

int osai_tt_rope_half_split_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    return rope_half_split_impl(ctx, dy, dx, n_heads, head_dim, rope_theta, /*inverse=*/true, "osai_tt_rope_half_split_bwd");
}

// ============================================================================
// Batched [B, T] Ops (2D [B*T, dim] activation layout)
// ============================================================================

static int rope_half_split_batched_impl(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int batch,
    int seq_len,
    int n_heads,
    int head_dim,
    float rope_theta,
    bool inverse,
    const char* fn_name
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !out || !x->initialized ||
        batch <= 0 || seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b = static_cast<uint32_t>(batch);
        const uint32_t t_len = static_cast<uint32_t>(seq_len);
        const uint32_t bt = b * t_len;
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t row_dim = h * dh;
        if (x->logical_shape.size() != 2 || x->logical_shape[0] != bt || x->logical_shape[1] != row_dim) {
            set_error(fn_name, "x must be 2D [batch * seq_len, n_heads * head_dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor x_bf16 = (x->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? x->tensor
                                  : ttnn::typecast(x->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor x4 = ttnn::transpose(ttnn::reshape(x_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);

        const auto& rope = get_or_build_rope_exact(ctx, t_len, dh, rope_theta);
        ttnn::Tensor y4 = apply_rope_half_split(x4, rope.cos_tile, inverse ? rope.neg_sin_tile : rope.sin_tile, mem);
        ttnn::Tensor y2 = ttnn::reshape(ttnn::transpose(y4, 1, 2, mem), tt_m::Shape({bt, row_dim}), mem);

        out->tensor = cast_to_handle(y2, out, mem);
        out->logical_shape = {bt, row_dim};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception(fn_name, e);
    } catch (...) {
        set_error(fn_name, "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_rope_half_split_fwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int batch,
    int seq_len,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    return rope_half_split_batched_impl(ctx, x, out, batch, seq_len, n_heads, head_dim, rope_theta, false, "osai_tt_rope_half_split_fwd_batched");
}

int osai_tt_rope_half_split_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int batch,
    int seq_len,
    int n_heads,
    int head_dim,
    float rope_theta
) {
    return rope_half_split_batched_impl(ctx, dy, dx, batch, seq_len, n_heads, head_dim, rope_theta, true, "osai_tt_rope_half_split_bwd_batched");
}

int osai_tt_gqa_causal_fwd_train_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !out || !probs_out ||
        !q->initialized || !k->initialized || !v->initialized ||
        batch <= 0 || seq_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        (n_heads % n_kv_heads) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b = static_cast<uint32_t>(batch);
        const uint32_t t_len = static_cast<uint32_t>(seq_len);
        const uint32_t bt = b * t_len;
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;
        if (q->logical_shape.size() != 2 || k->logical_shape.size() != 2 || v->logical_shape.size() != 2 ||
            q->logical_shape[0] != bt || q->logical_shape[1] != q_dim ||
            k->logical_shape[0] != bt || k->logical_shape[1] != kv_dim ||
            v->logical_shape[0] != bt || v->logical_shape[1] != kv_dim) {
            set_error("osai_tt_gqa_causal_fwd_train_batched", "q/k/v shape mismatch with [B*T, dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

        ttnn::Tensor q_bf16 = (q->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q->tensor : ttnn::typecast(q->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k->tensor : ttnn::typecast(k->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v->tensor : ttnn::typecast(v->tensor, tt_m::DataType::BFLOAT16, mem);

        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        ttnn::Tensor scores = ttnn::matmul(
            q4, k_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        const ttnn::Tensor& mask = get_or_create_causal_mask(ctx, t_len);
        ttnn::Tensor scores_masked = ttnn::add(
            ttnn::multiply(scores, eff_scale, std::nullopt, mem),
            mask,
            std::nullopt,
            mem
        );
        ttnn::Tensor probs = ttnn::softmax(scores_masked, -1, mem, cfg, /*numeric_stable=*/true);
        ttnn::Tensor o4 = ttnn::matmul(
            probs, v_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        ttnn::Tensor o2 = ttnn::reshape(ttnn::transpose(o4, 1, 2, mem), tt_m::Shape({bt, q_dim}), mem);

        out->tensor = cast_to_handle(o2, out, mem);
        out->logical_shape = {bt, q_dim};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;

        probs_out->tensor = cast_to_handle(probs, probs_out, mem);
        probs_out->logical_shape = {b, h, t_len, t_len};
        probs_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        probs_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_causal_fwd_train_batched", e);
    } catch (...) {
        set_error("osai_tt_gqa_causal_fwd_train_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_gqa_causal_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq,
    OsaiTtTensor* dk,
    OsaiTtTensor* dv,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !probs || !dout || !dq || !dk || !dv ||
        !q->initialized || !k->initialized || !v->initialized || !probs->initialized || !dout->initialized ||
        batch <= 0 || seq_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        (n_heads % n_kv_heads) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b = static_cast<uint32_t>(batch);
        const uint32_t t_len = static_cast<uint32_t>(seq_len);
        const uint32_t bt = b * t_len;
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;
        if (q->logical_shape.size() != 2 || k->logical_shape.size() != 2 ||
            v->logical_shape.size() != 2 || dout->logical_shape.size() != 2 ||
            q->logical_shape[0] != bt || q->logical_shape[1] != q_dim ||
            dout->logical_shape[0] != bt || dout->logical_shape[1] != q_dim ||
            k->logical_shape[0] != bt || k->logical_shape[1] != kv_dim ||
            v->logical_shape[0] != bt || v->logical_shape[1] != kv_dim) {
            set_error("osai_tt_gqa_causal_bwd_batched", "shape mismatch with [B*T, dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

        ttnn::Tensor q_bf16 = (q->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q->tensor : ttnn::typecast(q->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k->tensor : ttnn::typecast(k->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v->tensor : ttnn::typecast(v->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor p_bf16 = (probs->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? probs->tensor : ttnn::typecast(probs->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor do_bf16 = (dout->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                   ? dout->tensor : ttnn::typecast(dout->tensor, tt_m::DataType::BFLOAT16, mem);

        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor do4 = ttnn::transpose(ttnn::reshape(do_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        ttnn::Tensor dv_exp = ttnn::matmul(
            p_bf16, do4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        ttnn::Tensor dp_bf16 = ttnn::matmul(
            do4, v_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );

        ttnn::Tensor ds_bf16;
        const bool use_moreh_sm = (std::getenv("OSAI_TT_DISABLE_MOREH_SOFTMAX_BWD") == nullptr);
        if (use_moreh_sm) {
            try {
                ttnn::Tensor ds_raw = ttnn::moreh_softmax_backward(
                    p_bf16,
                    dp_bf16,
                    /*dim=*/3u,
                    /*input_grad_tensor=*/std::nullopt,
                    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp::SOFTMAX,
                    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
                    mem,
                    cfg
                );
                ds_bf16 = ttnn::multiply(ds_raw, eff_scale, std::nullopt, mem);
            } catch (...) {
                ttnn::Tensor p_f32 = ensure_f32(p_bf16, mem);
                ttnn::Tensor dp_f32 = ensure_f32(dp_bf16, mem);
                ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_f32, p_f32, std::nullopt, mem), -1, true, mem, cfg);
                ttnn::Tensor ds_f32 = ttnn::multiply(
                    ttnn::multiply(p_f32, ttnn::subtract(dp_f32, row_dot, std::nullopt, mem), std::nullopt, mem),
                    eff_scale, std::nullopt, mem
                );
                ds_bf16 = ttnn::typecast(ds_f32, tt_m::DataType::BFLOAT16, mem);
            }
        } else {
            ttnn::Tensor p_f32 = ensure_f32(p_bf16, mem);
            ttnn::Tensor dp_f32 = ensure_f32(dp_bf16, mem);
            ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_f32, p_f32, std::nullopt, mem), -1, true, mem, cfg);
            ttnn::Tensor ds_f32 = ttnn::multiply(
                ttnn::multiply(p_f32, ttnn::subtract(dp_f32, row_dot, std::nullopt, mem), std::nullopt, mem),
                eff_scale, std::nullopt, mem
            );
            ds_bf16 = ttnn::typecast(ds_f32, tt_m::DataType::BFLOAT16, mem);
        }

        ttnn::Tensor dq4 = ttnn::matmul(
            ds_bf16, k_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );
        ttnn::Tensor dk_exp = ttnn::matmul(
            ds_bf16, q4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, cfg
        );

        ttnn::Tensor dk4 = dk_exp;
        ttnn::Tensor dv4 = dv_exp;
        if (groups > 1u) {
            // Reduce via rank-4 [B*Hkv, groups, T, Dh] -> sum(dim=1) -> [B, Hkv, T, Dh]
            dk4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dk_exp, tt_m::Shape({b * h_kv, groups, t_len, dh}), mem), 1, false, mem, cfg),
                tt_m::Shape({b, h_kv, t_len, dh}),
                mem
            );
            dv4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dv_exp, tt_m::Shape({b * h_kv, groups, t_len, dh}), mem), 1, false, mem, cfg),
                tt_m::Shape({b, h_kv, t_len, dh}),
                mem
            );
        }

        ttnn::Tensor dq2 = ttnn::reshape(ttnn::transpose(dq4, 1, 2, mem), tt_m::Shape({bt, q_dim}), mem);
        ttnn::Tensor dk2 = ttnn::reshape(ttnn::transpose(dk4, 1, 2, mem), tt_m::Shape({bt, kv_dim}), mem);
        ttnn::Tensor dv2 = ttnn::reshape(ttnn::transpose(dv4, 1, 2, mem), tt_m::Shape({bt, kv_dim}), mem);

        dq->tensor = cast_to_handle(dq2, dq, mem);
        dq->logical_shape = {bt, q_dim};
        dq->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dq->initialized = true;

        dk->tensor = cast_to_handle(dk2, dk, mem);
        dk->logical_shape = {bt, kv_dim};
        dk->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dk->initialized = true;

        dv->tensor = cast_to_handle(dv2, dv, mem);
        dv->logical_shape = {bt, kv_dim};
        dv->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dv->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_causal_bwd_batched", e);
    } catch (...) {
        set_error("osai_tt_gqa_causal_bwd_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// 100% On-Device Embedding Fwd & Bwd (zero [V, D] PCIe round-trips!)
// ============================================================================

int osai_tt_embed_fwd_fast(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* weight,
    const uint32_t* tokens_host,
    int bt,
    int d_model,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !weight || !weight->initialized || !tokens_host || !out ||
        bt <= 0 || d_model <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if ((d_model % 32) != 0) {
        return osai_tt_embed_fwd(ctx, weight, tokens_host, bt, d_model, out);
    }
    try {
        if (weight->logical_shape.size() != 2 || weight->logical_shape[1] != static_cast<uint32_t>(d_model)) {
            set_error("osai_tt_embed_fwd_fast", "weight must have shape [vocab, d_model]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t vocab = weight->logical_shape[0];
        const uint32_t bt_u = static_cast<uint32_t>(bt);
        const uint32_t d_u = static_cast<uint32_t>(d_model);
        const uint32_t bt_pad = static_cast<uint32_t>(ceil_div(bt_u, 32u) * 32u);
        for (int r = 0; r < bt; ++r) {
            if (tokens_host[r] >= vocab) {
                set_error("osai_tt_embed_fwd_fast", "token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }

        const auto mem = dram_interleaved_cfg();
        std::vector<uint32_t> idx_host(bt_pad, 0u);
        std::memcpy(idx_host.data(), tokens_host, static_cast<size_t>(bt_u) * sizeof(uint32_t));
        tt_m::TensorSpec idx_spec(
            tt_m::Shape({1u, bt_pad}),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
        );
        ttnn::Tensor idx_t = ttnn::Tensor::from_vector(std::move(idx_host), idx_spec, ctx->device.get());

        ttnn::Tensor w_bf16 = (weight->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? weight->tensor
                                  : ttnn::typecast(weight->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor w_rm = ttnn::to_layout(w_bf16, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);
        ttnn::Tensor w_4d = ttnn::reshape(w_rm, tt_m::Shape({1u, 1u, vocab, d_u}), mem);

        ttnn::Tensor emb_3d = ttnn::embedding(
            idx_t,
            w_4d,
            /*pad_token=*/std::nullopt,
            tt_m::Layout::TILE,
            ttnn::prim::EmbeddingsType::GENERIC,
            tt_m::DataType::BFLOAT16,
            mem
        );
        ttnn::Tensor emb_2d = ttnn::reshape(emb_3d, tt_m::Shape({bt_pad, d_u}), mem);
        if (bt_pad != bt_u) {
            ttsl::SmallVector<uint32_t> b0 = {0u, 0u};
            ttsl::SmallVector<uint32_t> e0 = {bt_u, d_u};
            ttsl::SmallVector<uint32_t> st = {1u, 1u};
            emb_2d = ttnn::slice(emb_2d, b0, e0, st, mem);
        }

        out->tensor = cast_to_handle(emb_2d, out, mem);
        out->logical_shape = {bt_u, d_u};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_embed_fwd_fast", e);
    } catch (...) {
        set_error("osai_tt_embed_fwd_fast", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_embed_bwd_fast(
    OsaiTtCtx* ctx,
    const uint32_t* tokens_host,
    int bt,
    int vocab,
    int d_model,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dweight
) {
    clear_error();
    if (!ctx || !ctx->device || !tokens_host || !dy || !dy->initialized || !dweight ||
        bt <= 0 || vocab <= 0 || d_model <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if ((d_model % 32) != 0) {
        return osai_tt_embed_bwd(ctx, tokens_host, bt, vocab, d_model, dy, dweight);
    }
    try {
        const uint32_t bt_u = static_cast<uint32_t>(bt);
        const uint32_t v_u = static_cast<uint32_t>(vocab);
        const uint32_t d_u = static_cast<uint32_t>(d_model);
        const uint32_t bt_pad = static_cast<uint32_t>(ceil_div(bt_u, 32u) * 32u);
        for (int r = 0; r < bt; ++r) {
            if (tokens_host[r] >= v_u) {
                set_error("osai_tt_embed_bwd_fast", "token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        const size_t dy_elems = static_cast<size_t>(bt_u) * static_cast<size_t>(d_u);
        if (product_shape(dy->logical_shape.data(), static_cast<uint32_t>(dy->logical_shape.size())) != dy_elems) {
            set_error("osai_tt_embed_bwd_fast", "dy element count != bt * d_model");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const auto mem = dram_interleaved_cfg();
        std::vector<uint32_t> idx_host(bt_pad, 0u);
        std::memcpy(idx_host.data(), tokens_host, static_cast<size_t>(bt_u) * sizeof(uint32_t));
        tt_m::TensorSpec idx_spec(
            tt_m::Shape({1u, 1u, 1u, bt_pad}),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
        );
        ttnn::Tensor idx_t = ttnn::Tensor::from_vector(std::move(idx_host), idx_spec, ctx->device.get());

        ttnn::Tensor dy_bf16 = (dy->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                   ? dy->tensor
                                   : ttnn::typecast(dy->tensor, tt_m::DataType::BFLOAT16, mem);
        if (dy_bf16.layout() != tt_m::Layout::TILE) {
            dy_bf16 = ttnn::to_layout(dy_bf16, tt_m::Layout::TILE, std::nullopt, mem);
        }
        if (bt_pad != bt_u) {
            ttnn::Tensor dy_2d = ttnn::reshape(dy_bf16, tt_m::Shape({bt_u, d_u}), mem);
            ttsl::SmallVector<std::array<uint32_t, 2>> padding = {{0u, bt_pad - bt_u}, {0u, 0u}};
            dy_bf16 = ttnn::pad(dy_2d, padding, 0.0f, /*use_multicore=*/true, mem);
        }
        ttnn::Tensor dy_4d = ttnn::reshape(dy_bf16, tt_m::Shape({1u, 1u, bt_pad, d_u}), mem);

        // embedding_bw uses weight only for shape [1, 1, vocab, d_model]
        ttnn::Tensor w_dummy = ttnn::empty(
            tt_m::Shape({1u, 1u, v_u, d_u}),
            tt_m::DataType::BFLOAT16,
            tt_m::Layout::TILE,
            ctx->device.get(),
            mem
        );
        ttnn::Tensor dw_4d = ttnn::embedding_bw(
            idx_t,
            w_dummy,
            dy_4d,
            tt_m::DataType::BFLOAT16,
            mem
        );
        ttnn::Tensor dw_2d = ttnn::reshape(dw_4d, tt_m::Shape({v_u, d_u}), mem);

        dweight->tensor = cast_to_handle(dw_2d, dweight, mem);
        dweight->logical_shape = {v_u, d_u};
        dweight->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dweight->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_embed_bwd_fast", e);
    } catch (...) {
        set_error("osai_tt_embed_bwd_fast", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// 100% On-Device Chunked LM-Head + Softcap + Cross-Entropy
// Zero [BT, V] PCIe round-trips! Downloads only scalar loss (and 2KB lse/tgt_s per chunk).
// ============================================================================

int osai_tt_lm_head_ce_chunked_fwd_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x_final,
    const OsaiTtTensor* lm_head_w,
    const uint32_t* targets_host,
    int bt,
    int d_model,
    int vocab,
    int chunk_tokens,
    float softcap,
    int math_fidelity,
    OsaiTtTensor* dx_final_out,
    OsaiTtTensor* dlm_head_out,
    float* out_loss_f32
) {
    clear_error();
    if (!ctx || !ctx->device || !x_final || !lm_head_w || !targets_host || !out_loss_f32 ||
        !x_final->initialized || !lm_head_w->initialized ||
        bt <= 0 || d_model <= 0 || vocab <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if (ctx->in_trace_capture) {
        set_error("osai_tt_lm_head_ce_chunked_fwd_bwd", "cannot run inside trace capture");
        return OSAI_TT_ERR_TRACE;
    }
    try {
        const uint32_t bt_u = static_cast<uint32_t>(bt);
        const uint32_t d_u = static_cast<uint32_t>(d_model);
        const uint32_t v_u = static_cast<uint32_t>(vocab);
        if (x_final->logical_shape.size() != 2 || x_final->logical_shape[0] != bt_u || x_final->logical_shape[1] != d_u) {
            set_error("osai_tt_lm_head_ce_chunked_fwd_bwd", "x_final must have shape [bt, d_model]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        if (lm_head_w->logical_shape.size() != 2 || lm_head_w->logical_shape[0] != d_u || lm_head_w->logical_shape[1] != v_u) {
            set_error("osai_tt_lm_head_ce_chunked_fwd_bwd", "lm_head_w must have shape [d_model, vocab]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        for (int r = 0; r < bt; ++r) {
            if (targets_host[r] >= v_u) {
                set_error("osai_tt_lm_head_ce_chunked_fwd_bwd", "target token id out of [0, vocab)");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }

        uint32_t eff_chunk = (chunk_tokens > 0) ? static_cast<uint32_t>(chunk_tokens) : 512u;
        if (eff_chunk >= 32u) {
            eff_chunk = (eff_chunk / 32u) * 32u;
        }
        if (eff_chunk > bt_u) {
            eff_chunk = bt_u;
        }

        bool mf_ok = false;
        auto mf = to_tt_fidelity(math_fidelity, &mf_ok);
        if (!mf_ok) mf = tt_m::MathFidelity::HiFi4;
        const bool fp32_acc = (mf != tt_m::MathFidelity::LoFi);
        const bool approx = (mf == tt_m::MathFidelity::LoFi);
        auto mm_cfg = make_compute_cfg(math_fidelity, fp32_acc, approx, /*packer_l1_acc=*/true);
        auto f32_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        const auto mem = dram_interleaved_cfg();

        const bool use_cap = (softcap > 0.0f);
        const float inv_cap = use_cap ? (1.0f / softcap) : 0.0f;
        const float inv_bt = 1.0f / static_cast<float>(bt);
        const bool need_dx = (dx_final_out != nullptr);
        const bool need_dw = (dlm_head_out != nullptr);
        const bool need_bwd = (need_dx || need_dw);

        const uint32_t vt = static_cast<uint32_t>(ceil_div(v_u, 32u));
        double total_loss = 0.0;
        std::vector<ttnn::Tensor> dx_chunks;
        ttnn::Tensor dw_accum;
        bool dw_inited = false;

        // Cast x_final once if matching lm_head_w dtype (e.g. BF16, BFP8_B, or BFP4_B)
        ttnn::Tensor x_exec = x_final->tensor;
        ttnn::Tensor w_exec = lm_head_w->tensor;
        if (x_exec.dtype() != w_exec.dtype() &&
            (w_exec.dtype() == tt_m::DataType::BFLOAT16 ||
             w_exec.dtype() == tt_m::DataType::BFLOAT8_B ||
             w_exec.dtype() == tt_m::DataType::BFLOAT4_B)) {
            x_exec = ttnn::typecast(x_exec, w_exec.dtype(), mem);
        }

        for (uint32_t start = 0; start < bt_u; start += eff_chunk) {
            const uint32_t c_len = std::min(eff_chunk, bt_u - start);
            const uint32_t num_rt = static_cast<uint32_t>(ceil_div(c_len, 32u));
            const uint32_t c_pad = num_rt * 32u;

            ttnn::Tensor x_chunk = (start == 0u && c_len == bt_u)
                                       ? x_exec
                                       : ttnn::slice(x_exec, ttsl::SmallVector<uint32_t>{start, 0u}, ttsl::SmallVector<uint32_t>{start + c_len, d_u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem);

            // 1. z = x_chunk @ lm_head_w -> [c_len, vocab] BF16
            ttnn::Tensor z = ttnn::matmul(
                x_chunk, w_exec, false, false, mem, tt_m::DataType::BFLOAT16,
                std::nullopt, std::nullopt, mm_cfg
            );

            // 2. Optional softcap: s = softcap * tanh(z / softcap)
            ttnn::Tensor s_bf16 = z;
            if (use_cap) {
                // Compute in accurate FP32 SFPU / softcap (use bare-metal kernel when tile-aligned BF16)
                uint32_t z_tiles = 0;
                if (z.dtype() == tt_m::DataType::BFLOAT16 && tensor_num_tiles(z, &z_tiles) && z.buffer() != nullptr) {
                    ttnn::Tensor s_out = ttnn::empty(
                        tt_m::Shape({c_len, v_u}), tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), mem
                    );
                    auto grid = ctx->device->compute_with_storage_grid_size();
                    MetalKernelKey skey{
                        0u, z_tiles, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
                        static_cast<uint32_t>(z.buffer()->page_size()), 0u
                    };
                    std::shared_ptr<CachedMetalKernel> sck;
                    auto sit = ctx->metal_cache.find(skey);
                    if (sit == ctx->metal_cache.end()) {
                        sck = build_softcap_kernel(ctx->device.get(), *z.buffer(), *s_out.buffer(), z_tiles);
                        ctx->metal_cache.emplace(skey, sck);
                    } else {
                        sck = sit->second;
                    }
                    update_softcap_args(
                        *sck, ctx->device.get(), z.buffer()->address(), s_out.buffer()->address(),
                        float_to_bits(softcap), float_to_bits(inv_cap)
                    );
                    tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), sck->workload, /*blocking=*/false);
                    s_bf16 = std::move(s_out);
                } else {
                    s_bf16 = ttnn::softcap(z, softcap, mem);
                }
            }

            // 3. LogSumExp + probs on device (BF16 elementwise + FP32 sum reduction by default; OSAI_TT_CE_F32=1 for F32 path)
            const bool use_ce_f32 = (std::getenv("OSAI_TT_CE_F32") != nullptr);
            ttnn::Tensor lse_t;
            ttnn::Tensor ds_bf16 = s_bf16;
            ttnn::Tensor s_f32_opt;
            if (use_ce_f32) {
                s_f32_opt = ensure_f32(s_bf16, mem);
                ttnn::Tensor row_max = ttnn::max(s_f32_opt, -1, /*keepdim=*/true, mem);
                ttnn::Tensor shifted = ttnn::subtract(s_f32_opt, row_max, std::nullopt, mem);
                ttnn::Tensor exps = ttnn::exp(shifted, /*fast_and_approximate_mode=*/false, mem);
                ttnn::Tensor sum_exp = ttnn::sum(exps, -1, /*keepdim=*/true, mem, f32_cfg);
                lse_t = ttnn::add(ttnn::log(sum_exp, /*fast_and_approximate_mode=*/false, mem), row_max, std::nullopt, mem);
                if (need_bwd) {
                    ttnn::Tensor probs_f32 = ttnn::divide(exps, sum_exp, std::nullopt, mem);
                    ds_bf16 = ttnn::typecast(probs_f32, tt_m::DataType::BFLOAT16, mem);
                }
            } else {
                ttnn::Tensor row_max_b = ttnn::max(s_bf16, -1, /*keepdim=*/true, mem);
                ttnn::Tensor shifted_b = ttnn::subtract(s_bf16, row_max_b, std::nullopt, mem);
                ttnn::Tensor exps_b = ttnn::exp(shifted_b, /*fast_and_approximate_mode=*/false, mem);
                ttnn::Tensor sum_exp_b = ttnn::sum(exps_b, -1, /*keepdim=*/true, mem, f32_cfg);
                ttnn::Tensor sum_exp_f32 = ensure_f32(sum_exp_b, mem);
                ttnn::Tensor row_max_f32 = ensure_f32(row_max_b, mem);
                lse_t = ttnn::add(ttnn::log(sum_exp_f32, /*fast_and_approximate_mode=*/false, mem), row_max_f32, std::nullopt, mem);
                if (need_bwd) {
                    ttnn::Tensor inv_sum_f32 = ttnn::reciprocal(sum_exp_f32, mem);
                    ttnn::Tensor inv_sum_b = ttnn::typecast(inv_sum_f32, tt_m::DataType::BFLOAT16, mem);
                    ds_bf16 = ttnn::multiply(exps_b, inv_sum_b, std::nullopt, mem);
                }
            }

            // 4. Tiny bare-metal RISC-V gather target_s[r] & in-place patch ds[r, tgt[r]] -= 1.0 (zero [C, V] PCIe!)
            std::vector<uint32_t> tgt_pad(c_pad, 0u);
            std::memcpy(tgt_pad.data(), targets_host + start, static_cast<size_t>(c_len) * sizeof(uint32_t));
            tt_m::TensorSpec tgt_spec(
                tt_m::Shape({num_rt, 32u}),
                tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
            );
            tt_m::TensorSpec out_s_spec(
                tt_m::Shape({num_rt, 32u}),
                tt_m::TensorLayout(tt_m::DataType::FLOAT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
            );
            ttnn::Tensor tgt_dev = ttnn::Tensor::from_vector(std::move(tgt_pad), tgt_spec, ctx->device.get());
            std::vector<float> out_s_zeros(c_pad, 0.0f);
            ttnn::Tensor target_s_dev = ttnn::Tensor::from_vector(std::move(out_s_zeros), out_s_spec, ctx->device.get());

            auto* s_buf = s_bf16.buffer();
            auto* ds_buf = ds_bf16.buffer();
            auto* tgt_buf = tgt_dev.buffer();
            auto* out_s_buf = target_s_dev.buffer();
            if (!s_buf || !ds_buf || !tgt_buf || !out_s_buf) {
                throw std::runtime_error("missing device buffer in chunked CE");
            }

            auto grid = ctx->device->compute_with_storage_grid_size();
            MetalKernelKey pkey{
                5u, num_rt, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
                static_cast<uint32_t>(s_buf->page_size()), static_cast<uint32_t>(ds_buf->page_size())
            };
            std::shared_ptr<CachedMetalKernel> pck;
            auto pit = ctx->metal_cache.find(pkey);
            if (pit == ctx->metal_cache.end()) {
                pck = build_ce_patch_kernel(ctx->device.get(), *s_buf, *ds_buf, *tgt_buf, *out_s_buf, num_rt);
                ctx->metal_cache.emplace(pkey, pck);
            } else {
                pck = pit->second;
            }
            update_ce_patch_args(
                *pck, ctx->device.get(),
                s_buf->address(), ds_buf->address(), tgt_buf->address(), out_s_buf->address(),
                c_len, vt, need_bwd ? 1u : 0u
            );
            tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), pck->workload, /*blocking=*/false);

            // Download ONLY 2 tiny vectors of length c_len (2 KB each for c_len=512!)
            std::vector<float> lse_host = lse_t.to_vector<float>();
            std::vector<float> tgt_s_host = target_s_dev.to_vector<float>();
            for (uint32_t r = 0; r < c_len; ++r) {
                total_loss += static_cast<double>(lse_host[r]) - static_cast<double>(tgt_s_host[r]);
            }

            // 5. Backward GEMMs on device: dx_chunk = dlogits @ W^T, dW += x_chunk^T @ dlogits
            if (need_bwd) {
                ttnn::Tensor dlogits;
                if (use_cap) {
                    // Single-pass bare-metal BF16->FP32-DST->BF16 fused Jacobian + scale
                    uint32_t ds_tiles = 0;
                    if (!use_ce_f32 &&
                        ds_bf16.dtype() == tt_m::DataType::BFLOAT16 &&
                        s_bf16.dtype() == tt_m::DataType::BFLOAT16 &&
                        tensor_num_tiles(ds_bf16, &ds_tiles) &&
                        ds_bf16.buffer() != nullptr && s_bf16.buffer() != nullptr) {
                        ttnn::Tensor dl_out = ttnn::empty(
                            tt_m::Shape({c_len, v_u}), tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), mem
                        );
                        MetalKernelKey bkey{
                            7u, ds_tiles, static_cast<uint32_t>(grid.x), static_cast<uint32_t>(grid.y),
                            static_cast<uint32_t>(ds_bf16.buffer()->page_size()), 0u
                        };
                        std::shared_ptr<CachedMetalKernel> bck;
                        auto bit = ctx->metal_cache.find(bkey);
                        if (bit == ctx->metal_cache.end()) {
                            bck = build_ce_bwd_softcap_kernel(
                                ctx->device.get(), *ds_bf16.buffer(), *s_bf16.buffer(), *dl_out.buffer(), ds_tiles
                            );
                            ctx->metal_cache.emplace(bkey, bck);
                        } else {
                            bck = bit->second;
                        }
                        update_ce_bwd_softcap_args(
                            *bck, ctx->device.get(),
                            ds_bf16.buffer()->address(), s_bf16.buffer()->address(), dl_out.buffer()->address(),
                            float_to_bits(inv_bt), float_to_bits(inv_cap)
                        );
                        tt_d::EnqueueMeshWorkload(ctx->device->mesh_command_queue(), bck->workload, /*blocking=*/false);
                        dlogits = std::move(dl_out);
                    } else {
                        // F32 fallback path
                        ttnn::Tensor s_f32 = use_ce_f32 ? s_f32_opt : ensure_f32(s_bf16, mem);
                        ttnn::Tensor ds_f32 = ensure_f32(ds_bf16, mem);
                        ttnn::Tensor t_val = ttnn::multiply(s_f32, inv_cap, std::nullopt, mem);
                        ttnn::Tensor jac = ttnn::multiply(
                            ttnn::rsub_sfpu(ttnn::square(t_val, mem), 1.0f, mem),
                            inv_bt, std::nullopt, mem
                        );
                        dlogits = ttnn::typecast(ttnn::multiply(ds_f32, jac, std::nullopt, mem), tt_m::DataType::BFLOAT16, mem);
                    }
                } else {
                    dlogits = ttnn::multiply(ds_bf16, inv_bt, std::nullopt, mem);
                }
                ttnn::Tensor dlogits_mm = dlogits;
                if (w_exec.dtype() == tt_m::DataType::BFLOAT8_B || w_exec.dtype() == tt_m::DataType::BFLOAT4_B) {
                    dlogits_mm = ttnn::typecast(dlogits, w_exec.dtype(), mem);
                }
                if (need_dx) {
                    ttnn::Tensor dx_c = ttnn::matmul(
                        dlogits_mm, w_exec, false, true, mem, tt_m::DataType::BFLOAT16,
                        std::nullopt, std::nullopt, mm_cfg
                    );
                    dx_chunks.push_back(std::move(dx_c));
                }
                if (need_dw) {
                    ttnn::Tensor dw_c = ttnn::matmul(
                        x_chunk, dlogits_mm, true, false, mem, tt_m::DataType::BFLOAT16,
                        std::nullopt, std::nullopt, mm_cfg
                    );
                    if (!dw_inited) {
                        dw_accum = std::move(dw_c);
                        dw_inited = true;
                    } else {
                        dw_accum = ttnn::add(dw_accum, dw_c, std::nullopt, mem, dw_accum);
                    }
                }
            }
        }

        *out_loss_f32 = static_cast<float>(total_loss / static_cast<double>(bt_u));
        if (need_dx) {
            ttnn::Tensor dx_all = (dx_chunks.size() == 1) ? std::move(dx_chunks[0]) : ttnn::concat(dx_chunks, 0, mem);
            dx_final_out->tensor = cast_to_handle(dx_all, dx_final_out, mem);
            dx_final_out->logical_shape = {bt_u, d_u};
            dx_final_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
            dx_final_out->initialized = true;
        }
        if (need_dw) {
            dlm_head_out->tensor = cast_to_handle(dw_accum, dlm_head_out, mem);
            dlm_head_out->logical_shape = {d_u, v_u};
            dlm_head_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
            dlm_head_out->initialized = true;
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_lm_head_ce_chunked_fwd_bwd", e);
    } catch (...) {
        set_error("osai_tt_lm_head_ce_chunked_fwd_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// Fused Multi-Tensor Grad Clipping (ttnn::moreh_clip_grad_norm + fallback)
// ============================================================================

int osai_tt_clip_grad_norm_multi(
    OsaiTtCtx* ctx,
    OsaiTtTensor* const* grads,
    size_t n_grads,
    float max_norm,
    float* out_norm_f32
) {
    clear_error();
    if (!ctx || !ctx->device || !grads || !out_norm_f32) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if (n_grads == 0) {
        *out_norm_f32 = 0.0f;
        return OSAI_TT_OK;
    }
    try {
        // Default to fast sum_sq_f32 + scale_inplace (~39 ms faster than moreh_clip_grad_norm on p150a);
        // set OSAI_TT_ENABLE_MOREH_CLIP=1 to opt into ttnn::moreh_clip_grad_norm.
        bool can_moreh = (max_norm > 0.0f) && (std::getenv("OSAI_TT_ENABLE_MOREH_CLIP") != nullptr);
        std::vector<ttnn::Tensor> inputs;
        inputs.reserve(n_grads);
        for (size_t i = 0; i < n_grads; ++i) {
            if (!grads[i] || !grads[i]->initialized) return OSAI_TT_ERR_INVALID_ARG;
            if (grads[i]->tensor.dtype() != tt_m::DataType::BFLOAT16 ||
                grads[i]->mem_layout != OSAI_TT_MEM_DRAM_INTERLEAVED) {
                can_moreh = false;
            }
            inputs.push_back(grads[i]->tensor);
        }

        if (can_moreh) {
            try {
                const auto mem = dram_interleaved_cfg();
                auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
                ttnn::Tensor total_norm_t = ttnn::moreh_clip_grad_norm(
                    inputs,
                    max_norm,
                    /*norm_type=*/2.0f,
                    /*error_if_nonfinite=*/false,
                    /*total_norm=*/std::nullopt,
                    mem,
                    cfg
                );
                // Keep updated tensor references (moreh_clip_grad_norm scales in place on device buffer)
                std::vector<float> nv;
                if (total_norm_t.dtype() == tt_m::DataType::FLOAT32) {
                    nv = total_norm_t.to_vector<float>();
                } else {
                    ttnn::Tensor tn_f32 = ttnn::typecast(total_norm_t, tt_m::DataType::FLOAT32, mem);
                    nv = tn_f32.to_vector<float>();
                }
                *out_norm_f32 = nv.empty() ? 0.0f : nv[0];
                return OSAI_TT_OK;
            } catch (...) {
                // Clean fallback below
            }
        }

        double sum_sq = 0.0;
        for (size_t i = 0; i < n_grads; ++i) {
            float part = 0.0f;
            int rc = osai_tt_sum_sq_f32(ctx, grads[i], &part);
            if (rc != OSAI_TT_OK) return rc;
            sum_sq += static_cast<double>(part);
        }
        const float norm = static_cast<float>(std::sqrt(sum_sq));
        *out_norm_f32 = norm;
        if (!std::isfinite(norm)) {
            set_error("osai_tt_clip_grad_norm_multi", "non-finite grad norm");
            return OSAI_TT_ERR_RUNTIME;
        }
        if (max_norm > 0.0f && norm > max_norm) {
            const float scale = max_norm / (norm + 1e-6f);
            for (size_t i = 0; i < n_grads; ++i) {
                int rc = osai_tt_scale_inplace(ctx, grads[i], scale);
                if (rc != OSAI_TT_OK) return rc;
            }
        }
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_clip_grad_norm_multi", e);
    } catch (...) {
        set_error("osai_tt_clip_grad_norm_multi", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// 100% On-Device PolarExpress NorMuon + Cautious Weight Decay
// ============================================================================

int osai_tt_normuon_step_ex(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight_f32,
    const OsaiTtTensor* grad_bf16,
    OsaiTtTensor* momentum_f32,
    float lr,
    float beta,
    float wd,
    int cautious_wd,
    int ns_steps,
    int nesterov,
    int use_polarexpress
) {
    clear_error();
    if (!ctx || !ctx->device || !weight_f32 || !grad_bf16 || !momentum_f32 ||
        !weight_f32->initialized || !grad_bf16->initialized || !momentum_f32->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        if (weight_f32->logical_shape.size() != 2 ||
            grad_bf16->logical_shape != weight_f32->logical_shape ||
            momentum_f32->logical_shape != weight_f32->logical_shape) {
            set_error("osai_tt_normuon_step_ex", "weight, grad, and momentum must be matching 2D tensors");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t rows = weight_f32->logical_shape[0];
        const uint32_t cols = weight_f32->logical_shape[1];
        if (rows == 0 || cols == 0) return OSAI_TT_ERR_INVALID_ARG;
        if (ns_steps <= 0) ns_steps = 5;

        const auto mem = dram_interleaved_cfg();
        auto mm_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
        auto red_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        // 1. Update momentum m = beta * m + (1 - beta) * g in F32
        ttnn::Tensor g_f32 = ensure_f32(grad_bf16->tensor, mem);
        ttnn::Tensor m_f32 = ensure_f32(momentum_f32->tensor, mem);
        ttnn::Tensor m_new = ttnn::add(
            ttnn::multiply(m_f32, beta, std::nullopt, mem),
            ttnn::multiply(g_f32, 1.0f - beta, std::nullopt, mem),
            std::nullopt,
            mem
        );
        momentum_f32->tensor = (momentum_f32->tensor.dtype() == tt_m::DataType::FLOAT32)
                                   ? m_new
                                   : ttnn::typecast(m_new, momentum_f32->tensor.dtype(), mem);

        // Nesterov lookahead if requested: u = (1 - beta) * g + beta * m_new
        ttnn::Tensor u_f32 = (nesterov != 0)
                                 ? ttnn::add(
                                       ttnn::multiply(g_f32, 1.0f - beta, std::nullopt, mem),
                                       ttnn::multiply(m_new, beta, std::nullopt, mem),
                                       std::nullopt,
                                       mem
                                   )
                                 : m_new;

        // 2. On-device Frobenius pre-normalization: X_0 = u * rsqrt(||u||_F^2 + 1e-14f) (/ 1.01 for PolarExpress)
        ttnn::Tensor u_norm_sq = ttnn::sum(ttnn::square(u_f32, mem), std::nullopt, /*keepdim=*/true, mem, red_cfg);
        ttnn::Tensor inv_norm_t = ttnn::rsqrt(ttnn::add(u_norm_sq, 1e-14f, std::nullopt, mem), /*fast_and_approx=*/false, mem);
        if (use_polarexpress != 0) {
            inv_norm_t = ttnn::multiply(inv_norm_t, 1.0f / 1.01f, std::nullopt, mem);
        }
        ttnn::Tensor x = ttnn::typecast(ttnn::multiply(u_f32, inv_norm_t, std::nullopt, mem), tt_m::DataType::BFLOAT16, mem);
        const bool do_trans = (rows > cols);
        if (do_trans) {
            x = ttnn::transpose(x, 0, 1, mem);
        }

        // 3. Quintic Newton-Schulz (default, EXP-0102) or exact Amsel et al. (2025) PolarExpress minimax schedule
        //    (matches packages/kernels/src/model1/kernels/triton/muon.py _POLAR_EXPRESS_RAW verbatim!)
        static constexpr double kPolarExpressRaw[7][3] = {
            {8.28721201814563,  -23.595886519098837, 17.300387312530933},
            {4.107059111542203,  -2.9478499167379106, 0.5448431082926601},
            {3.9486908534822946, -2.908902115962949,  0.5518191394370137},
            {3.3184196573706015, -2.488488024314874,  0.51004894012372},
            {2.300652019954817,  -1.6689039845747493, 0.4188073119525673},
            {1.891301407787398,  -1.2679958271945868, 0.37680408948524835},
            {1.8750014808534479, -1.2500016453999487, 0.3750001645474248},
        };
        constexpr double kSf = 1.01;
        constexpr double kSf3 = kSf * kSf * kSf;
        constexpr double kSf5 = kSf3 * kSf * kSf;
        constexpr float kConstA = 3.4445f;
        constexpr float kConstB = -4.7750f;
        constexpr float kConstC = 2.0315f;

        for (int it = 0; it < ns_steps; ++it) {
            float kA = kConstA;
            float kB = kConstB;
            float kC = kConstC;
            if (use_polarexpress != 0) {
                const int idx = std::min(it, 6);
                double a_d = kPolarExpressRaw[idx][0];
                double b_d = kPolarExpressRaw[idx][1];
                double c_d = kPolarExpressRaw[idx][2];
                if (it < ns_steps - 1) {
                    a_d /= kSf;
                    b_d /= kSf3;
                    c_d /= kSf5;
                }
                kA = static_cast<float>(a_d);
                kB = static_cast<float>(b_d);
                kC = static_cast<float>(c_d);
            }
            ttnn::Tensor a = ttnn::matmul(x, x, false, true, mem, tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, mm_cfg);
            ttnn::Tensor a2 = ttnn::matmul(a, a, false, false, mem, tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, mm_cfg);
            ttnn::Tensor b = ttnn::add(
                ttnn::multiply(a, kB, std::nullopt, mem),
                ttnn::multiply(a2, kC, std::nullopt, mem),
                std::nullopt,
                mem
            );
            ttnn::Tensor bx = ttnn::matmul(b, x, false, false, mem, tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, mm_cfg);
            x = ttnn::add(ttnn::multiply(x, kA, std::nullopt, mem), bx, std::nullopt, mem);
        }
        if (do_trans) {
            x = ttnn::transpose(x, 0, 1, mem);
        }

        // 4. On-device NorMuon per-row RMS scaling + sqrt(max(1, rows/cols)) aspect scaling (zero host sync!)
        ttnn::Tensor x_f32 = ensure_f32(x, mem);
        ttnn::Tensor x_sq = ttnn::square(x_f32, mem);
        ttnn::Tensor row_ms = ttnn::mean(x_sq, -1, /*keepdim=*/true, mem, red_cfg);
        ttnn::Tensor frob_t = ttnn::mean(row_ms, std::nullopt, /*keepdim=*/true, mem, red_cfg);
        const float aspect_scale = std::sqrt(std::max(1.0f, static_cast<float>(rows) / static_cast<float>(cols)));
        ttnn::Tensor target_rms_t = ttnn::multiply(ttnn::sqrt(frob_t, /*fast_and_approx=*/false, mem), aspect_scale, std::nullopt, mem);

        ttnn::Tensor inv_row_rms = ttnn::rsqrt(ttnn::add(row_ms, 1e-12f, std::nullopt, mem), /*fast_and_approx=*/false, mem);
        ttnn::Tensor row_scale = ttnn::multiply(inv_row_rms, target_rms_t, std::nullopt, mem);
        ttnn::Tensor upd = ttnn::multiply(x_f32, row_scale, std::nullopt, mem);

        // 5. Weight update with optional Cautious Weight Decay
        ttnn::Tensor w_cur = ensure_f32(weight_f32->tensor, mem);
        ttnn::Tensor w_new;
        if (wd != 0.0f) {
            if (cautious_wd != 0) {
                ttnn::Tensor mask = ttnn::gt(ttnn::multiply(upd, w_cur, std::nullopt, mem), 0.0f, std::nullopt, mem);
                ttnn::Tensor decay = ttnn::multiply(ttnn::multiply(mask, w_cur, std::nullopt, mem), wd, std::nullopt, mem);
                w_new = ttnn::subtract(
                    w_cur,
                    ttnn::multiply(ttnn::add(upd, decay, std::nullopt, mem), lr, std::nullopt, mem),
                    std::nullopt,
                    mem
                );
            } else {
                w_new = ttnn::subtract(
                    ttnn::multiply(w_cur, 1.0f - lr * wd, std::nullopt, mem),
                    ttnn::multiply(upd, lr, std::nullopt, mem),
                    std::nullopt,
                    mem
                );
            }
        } else {
            w_new = ttnn::subtract(w_cur, ttnn::multiply(upd, lr, std::nullopt, mem), std::nullopt, mem);
        }

        weight_f32->tensor = (weight_f32->tensor.dtype() == tt_m::DataType::FLOAT32)
                                 ? w_new
                                 : ttnn::typecast(w_new, weight_f32->tensor.dtype(), mem);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_normuon_step_ex", e);
    } catch (...) {
        set_error("osai_tt_normuon_step_ex", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_normuon_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight_f32,
    const OsaiTtTensor* grad_bf16,
    OsaiTtTensor* momentum_f32,
    float lr,
    float beta,
    float wd,
    int cautious_wd,
    int ns_steps,
    int nesterov
) {
    return osai_tt_normuon_step_ex(ctx, weight_f32, grad_bf16, momentum_f32, lr, beta, wd, cautious_wd, ns_steps, nesterov, /*use_polarexpress=*/0);
}

// ============================================================================
// Per-Head Unweighted RMSNorm (QK-Norm & TALA Base Norm) + Residual Highway Ops
// ============================================================================

int osai_tt_qk_norm_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int n_heads,
    int head_dim,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !out || !x->initialized || n_heads <= 0 || head_dim <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        if (x->logical_shape.size() != 2 || x->logical_shape[0] == 0 || x->logical_shape[1] != h * dh) {
            set_error("osai_tt_qk_norm_fwd", "x must have shape [BT, n_heads * head_dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t bt = x->logical_shape[0];
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        ttnn::Tensor x_bf16 = (x->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? x->tensor : ttnn::typecast(x->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor x_h = (h == 1u) ? x_bf16 : ttnn::reshape(x_bf16, tt_m::Shape({bt * h, dh}), mem);
        ttnn::Tensor y_h = ttnn::rms_norm(x_h, eps, std::nullopt, std::nullopt, std::nullopt, mem, std::nullopt, cfg);
        ttnn::Tensor y = (h == 1u) ? y_h : ttnn::reshape(y_h, tt_m::Shape({bt, h * dh}), mem);
        out->tensor = cast_to_handle(y, out, mem);
        out->logical_shape = {bt, h * dh};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_qk_norm_fwd", e);
    } catch (...) {
        set_error("osai_tt_qk_norm_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_qk_norm_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int n_heads,
    int head_dim,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !dy || !dx || !x->initialized || !dy->initialized || n_heads <= 0 || head_dim <= 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        if (x->logical_shape.size() != 2 || x->logical_shape != dy->logical_shape || x->logical_shape[1] != h * dh) {
            set_error("osai_tt_qk_norm_bwd", "x and dy must match [BT, n_heads * head_dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const uint32_t bt = x->logical_shape[0];
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        ttnn::Tensor xf = ensure_f32(x->tensor, mem);
        ttnn::Tensor dyf = ensure_f32(dy->tensor, mem);
        if (h > 1u) {
            xf = ttnn::reshape(xf, tt_m::Shape({bt * h, dh}), mem);
            dyf = ttnn::reshape(dyf, tt_m::Shape({bt * h, dh}), mem);
        }
        ttnn::Tensor x2 = ttnn::square(xf, mem);
        ttnn::Tensor ms = ttnn::mean(x2, -1, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, eps, std::nullopt, mem), /*fast_and_approx=*/false, mem);
        ttnn::Tensor x_hat = ttnn::multiply(xf, inv, std::nullopt, mem);
        ttnn::Tensor proj = ttnn::mean(ttnn::multiply(dyf, x_hat, std::nullopt, mem), -1, /*keepdim=*/true, mem, cfg);
        ttnn::Tensor dx_h = ttnn::multiply(
            inv,
            ttnn::subtract(dyf, ttnn::multiply(x_hat, proj, std::nullopt, mem), std::nullopt, mem),
            std::nullopt,
            mem
        );
        ttnn::Tensor dx_res = (h == 1u) ? dx_h : ttnn::reshape(dx_h, tt_m::Shape({bt, h * dh}), mem);
        dx->tensor = cast_to_handle(dx_res, dx, mem);
        dx->logical_shape = {bt, h * dh};
        dx->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dx->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_qk_norm_bwd", e);
    } catch (...) {
        set_error("osai_tt_qk_norm_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_axpby(
    OsaiTtCtx* ctx,
    float a,
    const OsaiTtTensor* x,
    float b,
    const OsaiTtTensor* y,
    OsaiTtTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !y || !out || !x->initialized || !y->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor ax = ttnn::multiply(x->tensor, a, std::nullopt, mem);
        ttnn::Tensor by = ttnn::multiply(y->tensor, b, std::nullopt, mem);
        ttnn::Tensor res = ttnn::add(ax, by, std::nullopt, mem);
        out->tensor = cast_to_handle(res, out, mem);
        out->logical_shape = x->logical_shape;
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_axpby", e);
    } catch (...) {
        set_error("osai_tt_axpby", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_dot_f32(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    float* out_dot_f32
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out_dot_f32 || !a->initialized || !b->initialized) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        ttnn::Tensor af = ensure_f32(a->tensor, mem);
        ttnn::Tensor bf = ensure_f32(b->tensor, mem);
        ttnn::Tensor s = ttnn::sum(ttnn::multiply(af, bf, std::nullopt, mem), std::nullopt, /*keepdim=*/false, mem, cfg);
        std::vector<float> vals = s.to_vector<float>();
        double acc = 0.0;
        for (float v : vals) acc += static_cast<double>(v);
        *out_dot_f32 = static_cast<float>(acc);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_dot_f32", e);
    } catch (...) {
        set_error("osai_tt_dot_f32", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// Fused 4D [B, H, T, Dh] QK-RMSNorm (optional) + Cached Exact RoPE + Causal GQA
// ============================================================================

int osai_tt_gqa_rope_causal_fwd_train_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_in,
    const OsaiTtTensor* k_in,
    const OsaiTtTensor* v_in,
    OsaiTtTensor* q_rope_4d_out,
    OsaiTtTensor* k_rope_4d_out,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q_in || !k_in || !v_in || !q_rope_4d_out || !k_rope_4d_out ||
        !out || !probs_out || !q_in->initialized || !k_in->initialized || !v_in->initialized ||
        batch <= 0 || seq_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        (head_dim % 32) != 0 || (n_heads % n_kv_heads) != 0 ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b = static_cast<uint32_t>(batch);
        const uint32_t t_len = static_cast<uint32_t>(seq_len);
        const uint32_t bt = b * t_len;
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;
        if (q_in->logical_shape.size() != 2 || k_in->logical_shape.size() != 2 || v_in->logical_shape.size() != 2 ||
            q_in->logical_shape[0] != bt || q_in->logical_shape[1] != q_dim ||
            k_in->logical_shape[0] != bt || k_in->logical_shape[1] != kv_dim ||
            v_in->logical_shape[0] != bt || v_in->logical_shape[1] != kv_dim) {
            set_error("osai_tt_gqa_rope_causal_fwd_train_batched", "q/k/v shape mismatch with [B*T, dim]");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto mm_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
        auto norm_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        ttnn::Tensor q_bf16 = (q_in->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q_in->tensor : ttnn::typecast(q_in->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k_in->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k_in->tensor : ttnn::typecast(k_in->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v_in->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v_in->tensor : ttnn::typecast(v_in->tensor, tt_m::DataType::BFLOAT16, mem);

        // Single 2D -> 4D [B, H, T, Dh] entry (no round-trip between QK-norm, RoPE, and GQA!)
        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);

        if (do_qk_norm != 0) {
            q4 = ttnn::rms_norm(q4, rms_eps, std::nullopt, std::nullopt, std::nullopt, mem, std::nullopt, norm_cfg);
            k4 = ttnn::rms_norm(k4, rms_eps, std::nullopt, std::nullopt, std::nullopt, mem, std::nullopt, norm_cfg);
        }

        const auto& rope = get_or_build_rope_exact(ctx, t_len, dh, rope_theta);
        q4 = apply_rope_half_split(q4, rope.cos_tile, rope.sin_tile, mem);
        k4 = apply_rope_half_split(k4, rope.cos_tile, rope.sin_tile, mem);

        // Save rotated Q/K directly in 4D [B, H, T, Dh] / [B, Hkv, T, Dh] so bwd skips 2 transpose+reshapes!
        q_rope_4d_out->tensor = cast_to_handle(q4, q_rope_4d_out, mem);
        q_rope_4d_out->logical_shape = {b, h, t_len, dh};
        q_rope_4d_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        q_rope_4d_out->initialized = true;

        k_rope_4d_out->tensor = cast_to_handle(k4, k_rope_4d_out, mem);
        k_rope_4d_out->logical_shape = {b, h_kv, t_len, dh};
        k_rope_4d_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        k_rope_4d_out->initialized = true;

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        ttnn::Tensor scores = ttnn::matmul(
            q4, k_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );
        const ttnn::Tensor& mask = get_or_create_causal_mask(ctx, t_len);
        ttnn::Tensor scores_masked = ttnn::add(
            ttnn::multiply(scores, eff_scale, std::nullopt, mem),
            mask,
            std::nullopt,
            mem
        );
        ttnn::Tensor probs = ttnn::softmax(scores_masked, -1, mem, mm_cfg, /*numeric_stable=*/true);
        ttnn::Tensor o4 = ttnn::matmul(
            probs, v_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );
        ttnn::Tensor o2 = ttnn::reshape(ttnn::transpose(o4, 1, 2, mem), tt_m::Shape({bt, q_dim}), mem);

        out->tensor = cast_to_handle(o2, out, mem);
        out->logical_shape = {bt, q_dim};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;

        probs_out->tensor = cast_to_handle(probs, probs_out, mem);
        probs_out->logical_shape = {b, h, t_len, t_len};
        probs_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        probs_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_rope_causal_fwd_train_batched", e);
    } catch (...) {
        set_error("osai_tt_gqa_rope_causal_fwd_train_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_gqa_rope_causal_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_rope_4d,
    const OsaiTtTensor* k_rope_4d,
    const OsaiTtTensor* q_pre_opt,
    const OsaiTtTensor* k_pre_opt,
    const OsaiTtTensor* v_in,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq_out,
    OsaiTtTensor* dk_out,
    OsaiTtTensor* dv_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale
) {
    clear_error();
    if (!ctx || !ctx->device || !q_rope_4d || !k_rope_4d || !v_in || !probs || !dout ||
        !dq_out || !dk_out || !dv_out ||
        !q_rope_4d->initialized || !k_rope_4d->initialized || !v_in->initialized ||
        !probs->initialized || !dout->initialized ||
        batch <= 0 || seq_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        (head_dim % 32) != 0 || (n_heads % n_kv_heads) != 0 ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    if (do_qk_norm != 0 && (!q_pre_opt || !k_pre_opt || !q_pre_opt->initialized || !k_pre_opt->initialized)) {
        set_error("osai_tt_gqa_rope_causal_bwd_batched", "q_pre_opt and k_pre_opt are required when do_qk_norm != 0");
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b = static_cast<uint32_t>(batch);
        const uint32_t t_len = static_cast<uint32_t>(seq_len);
        const uint32_t bt = b * t_len;
        const uint32_t h = static_cast<uint32_t>(n_heads);
        const uint32_t h_kv = static_cast<uint32_t>(n_kv_heads);
        const uint32_t dh = static_cast<uint32_t>(head_dim);
        const uint32_t q_dim = h * dh;
        const uint32_t kv_dim = h_kv * dh;

        const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(dh)));
        const uint32_t groups = h / h_kv;
        const auto mem = dram_interleaved_cfg();
        auto mm_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
        auto norm_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        ttnn::Tensor q_src = (q_rope_4d->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                 ? q_rope_4d->tensor : ttnn::typecast(q_rope_4d->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_src = (k_rope_4d->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                 ? k_rope_4d->tensor : ttnn::typecast(k_rope_4d->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v_in->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v_in->tensor : ttnn::typecast(v_in->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor p_bf16 = (probs->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? probs->tensor : ttnn::typecast(probs->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor do_bf16 = (dout->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                   ? dout->tensor : ttnn::typecast(dout->tensor, tt_m::DataType::BFLOAT16, mem);

        ttnn::Tensor q4 = (q_rope_4d->logical_shape.size() == 4)
                              ? q_src
                              : ttnn::transpose(ttnn::reshape(q_src, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);
        ttnn::Tensor k4 = (k_rope_4d->logical_shape.size() == 4)
                              ? k_src
                              : ttnn::transpose(ttnn::reshape(k_src, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
        ttnn::Tensor do4 = ttnn::transpose(ttnn::reshape(do_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);

        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k4, groups, 1, mem) : k4;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        ttnn::Tensor dv_exp = ttnn::matmul(
            p_bf16, do4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );
        ttnn::Tensor dp_bf16 = ttnn::matmul(
            do4, v_exp, false, true, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );

        ttnn::Tensor ds_bf16;
        const bool use_moreh_sm = (std::getenv("OSAI_TT_DISABLE_MOREH_SOFTMAX_BWD") == nullptr);
        if (use_moreh_sm) {
            try {
                ttnn::Tensor ds_raw = ttnn::moreh_softmax_backward(
                    p_bf16,
                    dp_bf16,
                    /*dim=*/3u,
                    /*input_grad_tensor=*/std::nullopt,
                    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOp::SOFTMAX,
                    ttnn::operations::moreh::moreh_softmax_backward::MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
                    mem,
                    mm_cfg
                );
                ds_bf16 = ttnn::multiply(ds_raw, eff_scale, std::nullopt, mem);
            } catch (...) {
                ttnn::Tensor p_f32 = ensure_f32(p_bf16, mem);
                ttnn::Tensor dp_f32 = ensure_f32(dp_bf16, mem);
                ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_f32, p_f32, std::nullopt, mem), -1, true, mem, mm_cfg);
                ttnn::Tensor ds_f32 = ttnn::multiply(
                    ttnn::multiply(p_f32, ttnn::subtract(dp_f32, row_dot, std::nullopt, mem), std::nullopt, mem),
                    eff_scale, std::nullopt, mem
                );
                ds_bf16 = ttnn::typecast(ds_f32, tt_m::DataType::BFLOAT16, mem);
            }
        } else {
            ttnn::Tensor p_f32 = ensure_f32(p_bf16, mem);
            ttnn::Tensor dp_f32 = ensure_f32(dp_bf16, mem);
            ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_f32, p_f32, std::nullopt, mem), -1, true, mem, mm_cfg);
            ttnn::Tensor ds_f32 = ttnn::multiply(
                ttnn::multiply(p_f32, ttnn::subtract(dp_f32, row_dot, std::nullopt, mem), std::nullopt, mem),
                eff_scale, std::nullopt, mem
            );
            ds_bf16 = ttnn::typecast(ds_f32, tt_m::DataType::BFLOAT16, mem);
        }

        ttnn::Tensor dq4 = ttnn::matmul(
            ds_bf16, k_exp, false, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );
        ttnn::Tensor dk_exp = ttnn::matmul(
            ds_bf16, q4, true, false, mem, tt_m::DataType::BFLOAT16,
            std::nullopt, std::nullopt, mm_cfg
        );

        ttnn::Tensor dk4 = dk_exp;
        ttnn::Tensor dv4 = dv_exp;
        if (groups > 1u) {
            dk4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dk_exp, tt_m::Shape({b * h_kv, groups, t_len, dh}), mem), 1, false, mem, mm_cfg),
                tt_m::Shape({b, h_kv, t_len, dh}),
                mem
            );
            dv4 = ttnn::reshape(
                ttnn::sum(ttnn::reshape(dv_exp, tt_m::Shape({b * h_kv, groups, t_len, dh}), mem), 1, false, mem, mm_cfg),
                tt_m::Shape({b, h_kv, t_len, dh}),
                mem
            );
        }

        // Apply RoPE backward directly in 4D [B, H, T, Dh] (zero transpose/reshape round-trip!)
        const auto& rope = get_or_build_rope_exact(ctx, t_len, dh, rope_theta);
        dq4 = apply_rope_half_split(dq4, rope.cos_tile, rope.neg_sin_tile, mem);
        dk4 = apply_rope_half_split(dk4, rope.cos_tile, rope.neg_sin_tile, mem);

        // Optional per-head QK-RMSNorm backward directly in 4D [B, H, T, Dh]
        if (do_qk_norm != 0) {
            auto unit_norm_bwd_4d = [&](const ttnn::Tensor& x4_raw, const ttnn::Tensor& dy4_raw) {
                ttnn::Tensor xf = ensure_f32(x4_raw, mem);
                ttnn::Tensor dyf = ensure_f32(dy4_raw, mem);
                ttnn::Tensor ms = ttnn::mean(ttnn::square(xf, mem), -1, true, mem, norm_cfg);
                ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, rms_eps, std::nullopt, mem), false, mem);
                ttnn::Tensor x_hat = ttnn::multiply(xf, inv, std::nullopt, mem);
                ttnn::Tensor proj = ttnn::mean(ttnn::multiply(dyf, x_hat, std::nullopt, mem), -1, true, mem, norm_cfg);
                ttnn::Tensor res = ttnn::multiply(
                    inv,
                    ttnn::subtract(dyf, ttnn::multiply(x_hat, proj, std::nullopt, mem), std::nullopt, mem),
                    std::nullopt,
                    mem
                );
                return ttnn::typecast(res, tt_m::DataType::BFLOAT16, mem);
            };
            ttnn::Tensor qp_bf16 = (q_pre_opt->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                       ? q_pre_opt->tensor : ttnn::typecast(q_pre_opt->tensor, tt_m::DataType::BFLOAT16, mem);
            ttnn::Tensor kp_bf16 = (k_pre_opt->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                       ? k_pre_opt->tensor : ttnn::typecast(k_pre_opt->tensor, tt_m::DataType::BFLOAT16, mem);
            ttnn::Tensor qp4 = ttnn::transpose(ttnn::reshape(qp_bf16, tt_m::Shape({b, t_len, h, dh}), mem), 1, 2, mem);
            ttnn::Tensor kp4 = ttnn::transpose(ttnn::reshape(kp_bf16, tt_m::Shape({b, t_len, h_kv, dh}), mem), 1, 2, mem);
            dq4 = unit_norm_bwd_4d(qp4, dq4);
            dk4 = unit_norm_bwd_4d(kp4, dk4);
        }

        ttnn::Tensor dq2 = ttnn::reshape(ttnn::transpose(dq4, 1, 2, mem), tt_m::Shape({bt, q_dim}), mem);
        ttnn::Tensor dk2 = ttnn::reshape(ttnn::transpose(dk4, 1, 2, mem), tt_m::Shape({bt, kv_dim}), mem);
        ttnn::Tensor dv2 = ttnn::reshape(ttnn::transpose(dv4, 1, 2, mem), tt_m::Shape({bt, kv_dim}), mem);

        dq_out->tensor = cast_to_handle(dq2, dq_out, mem);
        dq_out->logical_shape = {bt, q_dim};
        dq_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dq_out->initialized = true;

        dk_out->tensor = cast_to_handle(dk2, dk_out, mem);
        dk_out->logical_shape = {bt, kv_dim};
        dk_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dk_out->initialized = true;

        dv_out->tensor = cast_to_handle(dv2, dv_out, mem);
        dv_out->logical_shape = {bt, kv_dim};
        dv_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dv_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_gqa_rope_causal_bwd_batched", e);
    } catch (...) {
        set_error("osai_tt_gqa_rope_causal_bwd_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// 4-Tap Causal Depthwise Residual ShortConv4 (Canon-A, Strict Per-Batch Causality)
//   y[b, t, d] = x[b, t, d] + sum_{k=0..3} w[k, d] * x[b, t - k, d]
// ============================================================================

int osai_tt_shortconv4_fwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    OsaiTtTensor* out,
    int batch,
    int seq_len,
    int d_model
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w || !out || !x->initialized || !w->initialized ||
        batch <= 0 || seq_len <= 0 || d_model <= 0 || (d_model % 32) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b_u = static_cast<uint32_t>(batch);
        const uint32_t t_u = static_cast<uint32_t>(seq_len);
        const uint32_t bt_u = b_u * t_u;
        const uint32_t d_u = static_cast<uint32_t>(d_model);
        if (x->logical_shape.size() != 2 || x->logical_shape[0] != bt_u || x->logical_shape[1] != d_u ||
            product_shape(w->logical_shape.data(), static_cast<uint32_t>(w->logical_shape.size())) != 4u * d_u) {
            set_error("osai_tt_shortconv4_fwd_batched", "x must be [B*T, D] and w must have 4*D elements");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const auto mem = dram_interleaved_cfg();

        ttnn::Tensor x_bf16 = (x->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? x->tensor : ttnn::typecast(x->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor w_f32 = ensure_f32(w->tensor, mem);
        if (w->logical_shape.size() != 2 || w->logical_shape[0] != 4u || w->logical_shape[1] != d_u) {
            w_f32 = ttnn::reshape(w_f32, tt_m::Shape({4u, d_u}), mem);
        }
        ttnn::Tensor w_rm = ttnn::to_layout(w_f32, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);

        ttnn::Tensor x_f32 = ensure_f32(x_bf16, mem);
        ttnn::Tensor x_rm_2d = ttnn::to_layout(x_bf16, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);
        ttnn::Tensor x_rm = ttnn::reshape(x_rm_2d, tt_m::Shape({b_u, t_u, d_u}), mem);

        // Tap k=0 (no shift)
        ttnn::Tensor w0 = ttnn::to_layout(
            ttnn::slice(w_rm, ttsl::SmallVector<uint32_t>{0u, 0u}, ttsl::SmallVector<uint32_t>{1u, d_u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem),
            tt_m::Layout::TILE, std::nullopt, mem
        );
        ttnn::Tensor acc = ttnn::add(x_f32, ttnn::multiply(x_f32, w0, std::nullopt, mem), std::nullopt, mem);

        // Taps k=1,2,3: ROW_MAJOR concat with cached zero strips [B, k, D] (zero front-pad TT_FATAL, zero cross-batch leakage!)
        for (uint32_t k = 1u; k < 4u; ++k) {
            if (k >= t_u) break;
            ttnn::Tensor wk = ttnn::to_layout(
                ttnn::slice(w_rm, ttsl::SmallVector<uint32_t>{k, 0u}, ttsl::SmallVector<uint32_t>{k + 1u, d_u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem),
                tt_m::Layout::TILE, std::nullopt, mem
            );
            ttnn::Tensor pref = ttnn::slice(
                x_rm,
                ttsl::SmallVector<uint32_t>{0u, 0u, 0u},
                ttsl::SmallVector<uint32_t>{b_u, t_u - k, d_u},
                ttsl::SmallVector<uint32_t>{1u, 1u, 1u},
                mem
            );
            const ttnn::Tensor& zeros = get_or_create_zero_rm(ctx, b_u, k, d_u);
            ttnn::Tensor shifted_rm = ttnn::concat(std::vector<ttnn::Tensor>{zeros, pref}, 1, mem);
            ttnn::Tensor shifted_2d_rm = ttnn::reshape(shifted_rm, tt_m::Shape({bt_u, d_u}), mem);
            ttnn::Tensor shifted_2d = ensure_f32(ttnn::to_layout(shifted_2d_rm, tt_m::Layout::TILE, std::nullopt, mem), mem);
            acc = ttnn::add(acc, ttnn::multiply(shifted_2d, wk, std::nullopt, mem), std::nullopt, mem);
        }

        out->tensor = cast_to_handle(acc, out, mem);
        out->logical_shape = {bt_u, d_u};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_shortconv4_fwd_batched", e);
    } catch (...) {
        set_error("osai_tt_shortconv4_fwd_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_shortconv4_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    OsaiTtTensor* dw,
    int batch,
    int seq_len,
    int d_model
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w || !dy || !dx || !dw ||
        !x->initialized || !w->initialized || !dy->initialized ||
        batch <= 0 || seq_len <= 0 || d_model <= 0 || (d_model % 32) != 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const uint32_t b_u = static_cast<uint32_t>(batch);
        const uint32_t t_u = static_cast<uint32_t>(seq_len);
        const uint32_t bt_u = b_u * t_u;
        const uint32_t d_u = static_cast<uint32_t>(d_model);
        if (x->logical_shape.size() != 2 || x->logical_shape != dy->logical_shape ||
            x->logical_shape[0] != bt_u || x->logical_shape[1] != d_u ||
            product_shape(w->logical_shape.data(), static_cast<uint32_t>(w->logical_shape.size())) != 4u * d_u) {
            set_error("osai_tt_shortconv4_bwd_batched", "shape mismatch");
            return OSAI_TT_ERR_INVALID_ARG;
        }
        const auto mem = dram_interleaved_cfg();
        auto red_cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);

        ttnn::Tensor x_bf16 = (x->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? x->tensor : ttnn::typecast(x->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor dy_bf16 = (dy->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                   ? dy->tensor : ttnn::typecast(dy->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor w_f32 = ensure_f32(w->tensor, mem);
        if (w->logical_shape.size() != 2 || w->logical_shape[0] != 4u || w->logical_shape[1] != d_u) {
            w_f32 = ttnn::reshape(w_f32, tt_m::Shape({4u, d_u}), mem);
        }
        ttnn::Tensor w_rm = ttnn::to_layout(w_f32, tt_m::Layout::ROW_MAJOR, std::nullopt, mem);

        ttnn::Tensor x_f32 = ensure_f32(x_bf16, mem);
        ttnn::Tensor dy_f32 = ensure_f32(dy_bf16, mem);
        ttnn::Tensor x_rm = ttnn::reshape(ttnn::to_layout(x_bf16, tt_m::Layout::ROW_MAJOR, std::nullopt, mem), tt_m::Shape({b_u, t_u, d_u}), mem);
        ttnn::Tensor dy_rm = ttnn::reshape(ttnn::to_layout(dy_bf16, tt_m::Layout::ROW_MAJOR, std::nullopt, mem), tt_m::Shape({b_u, t_u, d_u}), mem);

        std::vector<ttnn::Tensor> dw_rows;
        dw_rows.reserve(4);

        // Tap k=0: dx = dy + w0 * dy, dw[0] = sum(dy * x, dim=0)
        ttnn::Tensor w0 = ttnn::to_layout(
            ttnn::slice(w_rm, ttsl::SmallVector<uint32_t>{0u, 0u}, ttsl::SmallVector<uint32_t>{1u, d_u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem),
            tt_m::Layout::TILE, std::nullopt, mem
        );
        ttnn::Tensor dx_acc = ttnn::add(dy_f32, ttnn::multiply(dy_f32, w0, std::nullopt, mem), std::nullopt, mem);
        ttnn::Tensor dw0 = ttnn::sum(ttnn::multiply(dy_f32, x_f32, std::nullopt, mem), 0, /*keepdim=*/true, mem, red_cfg);
        dw_rows.push_back(ttnn::to_layout(dw0, tt_m::Layout::ROW_MAJOR, std::nullopt, mem));

        for (uint32_t k = 1u; k < 4u; ++k) {
            if (k >= t_u) {
                dw_rows.push_back(ttnn::full(tt_m::Shape({1u, d_u}), 0.0f, tt_m::DataType::FLOAT32, tt_m::Layout::ROW_MAJOR, std::ref(*ctx->device), mem));
                continue;
            }
            const ttnn::Tensor& zeros = get_or_create_zero_rm(ctx, b_u, k, d_u);

            // dw[k] uses forward-shifted x (zeros at front of dim 1)
            ttnn::Tensor x_pref = ttnn::slice(
                x_rm,
                ttsl::SmallVector<uint32_t>{0u, 0u, 0u},
                ttsl::SmallVector<uint32_t>{b_u, t_u - k, d_u},
                ttsl::SmallVector<uint32_t>{1u, 1u, 1u},
                mem
            );
            ttnn::Tensor x_sh_rm = ttnn::reshape(ttnn::concat(std::vector<ttnn::Tensor>{zeros, x_pref}, 1, mem), tt_m::Shape({bt_u, d_u}), mem);
            ttnn::Tensor x_sh = ensure_f32(ttnn::to_layout(x_sh_rm, tt_m::Layout::TILE, std::nullopt, mem), mem);
            ttnn::Tensor dwk = ttnn::sum(ttnn::multiply(dy_f32, x_sh, std::nullopt, mem), 0, /*keepdim=*/true, mem, red_cfg);
            dw_rows.push_back(ttnn::to_layout(dwk, tt_m::Layout::ROW_MAJOR, std::nullopt, mem));

            // dx uses backward-shifted dy (zeros at back of dim 1)
            ttnn::Tensor wk = ttnn::to_layout(
                ttnn::slice(w_rm, ttsl::SmallVector<uint32_t>{k, 0u}, ttsl::SmallVector<uint32_t>{k + 1u, d_u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem),
                tt_m::Layout::TILE, std::nullopt, mem
            );
            ttnn::Tensor dy_suf = ttnn::slice(
                dy_rm,
                ttsl::SmallVector<uint32_t>{0u, k, 0u},
                ttsl::SmallVector<uint32_t>{b_u, t_u, d_u},
                ttsl::SmallVector<uint32_t>{1u, 1u, 1u},
                mem
            );
            ttnn::Tensor dy_sh_rm = ttnn::reshape(ttnn::concat(std::vector<ttnn::Tensor>{dy_suf, zeros}, 1, mem), tt_m::Shape({bt_u, d_u}), mem);
            ttnn::Tensor dy_sh = ensure_f32(ttnn::to_layout(dy_sh_rm, tt_m::Layout::TILE, std::nullopt, mem), mem);
            dx_acc = ttnn::add(dx_acc, ttnn::multiply(dy_sh, wk, std::nullopt, mem), std::nullopt, mem);
        }

        ttnn::Tensor dw_4d_rm = ttnn::concat(dw_rows, 0, mem);
        ttnn::Tensor dw_tile = ttnn::to_layout(dw_4d_rm, tt_m::Layout::TILE, std::nullopt, mem);
        ttnn::Tensor dw_res = (w->logical_shape.size() == 1)
                                  ? ttnn::reshape(dw_tile, tt_m::Shape({4u * d_u}), mem)
                                  : dw_tile;

        dx->tensor = cast_to_handle(dx_acc, dx, mem);
        dx->logical_shape = {bt_u, d_u};
        dx->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dx->initialized = true;

        dw->tensor = cast_to_handle(dw_res, dw, mem);
        dw->logical_shape = w->logical_shape;
        dw->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dw->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_shortconv4_bwd_batched", e);
    } catch (...) {
        set_error("osai_tt_shortconv4_bwd_batched", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

// ============================================================================
// Lightweight Depth-Wise BlockAttnRes Over K Saved Block Checkpoints
//   alpha = softmax_j((rmsnorm_unit(state_j) @ w_q) / sqrt(D))
//   out   = sum_j alpha_j * state_j
// ============================================================================

int osai_tt_block_attn_res_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* const* states,
    int n_states,
    const OsaiTtTensor* w_q,
    OsaiTtTensor* out,
    OsaiTtTensor* alphas_out,
    float rms_eps
) {
    clear_error();
    if (!ctx || !ctx->device || !states || !w_q || !out || !alphas_out ||
        !w_q->initialized || n_states < 2 || n_states > 8) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        for (int j = 0; j < n_states; ++j) {
            if (!states[j] || !states[j]->initialized || states[j]->logical_shape.size() != 2 ||
                states[j]->logical_shape != states[0]->logical_shape) {
                set_error("osai_tt_block_attn_res_fwd", "all states must be matching initialized 2D [BT, D] tensors");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        const uint32_t bt = states[0]->logical_shape[0];
        const uint32_t d = states[0]->logical_shape[1];
        if (bt == 0 || d == 0 ||
            product_shape(w_q->logical_shape.data(), static_cast<uint32_t>(w_q->logical_shape.size())) != d) {
            set_error("osai_tt_block_attn_res_fwd", "w_q must have D elements");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));

        ttnn::Tensor wq_f = ensure_f32(w_q->tensor, mem);
        if (w_q->logical_shape.size() != 2 || w_q->logical_shape[0] != 1u || w_q->logical_shape[1] != d) {
            wq_f = ttnn::reshape(wq_f, tt_m::Shape({1u, d}), mem);
        }

        std::vector<ttnn::Tensor> v_list;
        std::vector<ttnn::Tensor> logits;
        v_list.reserve(static_cast<size_t>(n_states));
        logits.reserve(static_cast<size_t>(n_states));
        for (int j = 0; j < n_states; ++j) {
            ttnn::Tensor vf = ensure_f32(states[j]->tensor, mem);
            ttnn::Tensor ms = ttnn::mean(ttnn::square(vf, mem), -1, true, mem, cfg);
            ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, rms_eps, std::nullopt, mem), false, mem);
            ttnn::Tensor kn = ttnn::multiply(vf, inv, std::nullopt, mem);
            ttnn::Tensor lg = ttnn::multiply(
                ttnn::matmul(kn, wq_f, false, true, mem, tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, cfg),
                scale, std::nullopt, mem
            );
            v_list.push_back(std::move(vf));
            logits.push_back(std::move(lg));
        }

        ttnn::Tensor mx = ttnn::maximum(logits[0], logits[1], std::nullopt, mem);
        for (int j = 2; j < n_states; ++j) {
            mx = ttnn::maximum(mx, logits[static_cast<size_t>(j)], std::nullopt, mem);
        }
        std::vector<ttnn::Tensor> exps;
        exps.reserve(static_cast<size_t>(n_states));
        ttnn::Tensor sum_exp;
        for (int j = 0; j < n_states; ++j) {
            ttnn::Tensor ej = ttnn::exp(ttnn::subtract(logits[static_cast<size_t>(j)], mx, std::nullopt, mem), false, mem);
            if (j == 0) {
                sum_exp = ej;
            } else {
                sum_exp = ttnn::add(sum_exp, ej, std::nullopt, mem);
            }
            exps.push_back(std::move(ej));
        }

        std::vector<ttnn::Tensor> alpha_rm_vec;
        alpha_rm_vec.reserve(static_cast<size_t>(n_states));
        ttnn::Tensor acc;
        for (int j = 0; j < n_states; ++j) {
            ttnn::Tensor aj = ttnn::divide(exps[static_cast<size_t>(j)], sum_exp, std::nullopt, mem);
            ttnn::Tensor term = ttnn::multiply(v_list[static_cast<size_t>(j)], aj, std::nullopt, mem);
            if (j == 0) {
                acc = std::move(term);
            } else {
                acc = ttnn::add(acc, term, std::nullopt, mem);
            }
            alpha_rm_vec.push_back(ttnn::to_layout(aj, tt_m::Layout::ROW_MAJOR, std::nullopt, mem));
        }

        ttnn::Tensor alphas_rm = ttnn::concat(alpha_rm_vec, 1, mem);
        ttnn::Tensor alphas_tile = ttnn::to_layout(alphas_rm, tt_m::Layout::TILE, std::nullopt, mem);

        out->tensor = cast_to_handle(acc, out, mem);
        out->logical_shape = {bt, d};
        out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        out->initialized = true;

        alphas_out->tensor = cast_to_handle(alphas_tile, alphas_out, mem);
        alphas_out->logical_shape = {bt, static_cast<uint32_t>(n_states)};
        alphas_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        alphas_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_block_attn_res_fwd", e);
    } catch (...) {
        set_error("osai_tt_block_attn_res_fwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

int osai_tt_block_attn_res_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* const* states,
    int n_states,
    const OsaiTtTensor* w_q,
    const OsaiTtTensor* alphas,
    const OsaiTtTensor* dout,
    OsaiTtTensor* const* dstates_out,
    OsaiTtTensor* dw_q_out,
    float rms_eps
) {
    clear_error();
    if (!ctx || !ctx->device || !states || !w_q || !alphas || !dout || !dstates_out || !dw_q_out ||
        !w_q->initialized || !alphas->initialized || !dout->initialized || n_states < 2 || n_states > 8) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        for (int j = 0; j < n_states; ++j) {
            if (!states[j] || !states[j]->initialized || !dstates_out[j] ||
                states[j]->logical_shape.size() != 2 || states[j]->logical_shape != states[0]->logical_shape) {
                set_error("osai_tt_block_attn_res_bwd", "invalid state/dstate tensor");
                return OSAI_TT_ERR_INVALID_ARG;
            }
        }
        const uint32_t bt = states[0]->logical_shape[0];
        const uint32_t d = states[0]->logical_shape[1];
        if (dout->logical_shape.size() != 2 || dout->logical_shape[0] != bt || dout->logical_shape[1] != d ||
            alphas->logical_shape.size() != 2 || alphas->logical_shape[0] != bt ||
            alphas->logical_shape[1] != static_cast<uint32_t>(n_states) ||
            product_shape(w_q->logical_shape.data(), static_cast<uint32_t>(w_q->logical_shape.size())) != d) {
            set_error("osai_tt_block_attn_res_bwd", "shape mismatch");
            return OSAI_TT_ERR_INVALID_ARG;
        }

        const auto mem = dram_interleaved_cfg();
        auto cfg = make_compute_cfg(OSAI_TT_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));

        ttnn::Tensor wq_f = ensure_f32(w_q->tensor, mem);
        if (w_q->logical_shape.size() != 2 || w_q->logical_shape[0] != 1u || w_q->logical_shape[1] != d) {
            wq_f = ttnn::reshape(wq_f, tt_m::Shape({1u, d}), mem);
        }
        ttnn::Tensor dout_f = ensure_f32(dout->tensor, mem);
        ttnn::Tensor alphas_rm = ttnn::to_layout(ensure_f32(alphas->tensor, mem), tt_m::Layout::ROW_MAJOR, std::nullopt, mem);

        std::vector<ttnn::Tensor> v_list, inv_list, kn_list, a_list, da_list;
        v_list.reserve(static_cast<size_t>(n_states));
        inv_list.reserve(static_cast<size_t>(n_states));
        kn_list.reserve(static_cast<size_t>(n_states));
        a_list.reserve(static_cast<size_t>(n_states));
        da_list.reserve(static_cast<size_t>(n_states));

        ttnn::Tensor row_dot;
        for (int j = 0; j < n_states; ++j) {
            const uint32_t ju = static_cast<uint32_t>(j);
            ttnn::Tensor vf = ensure_f32(states[j]->tensor, mem);
            ttnn::Tensor ms = ttnn::mean(ttnn::square(vf, mem), -1, true, mem, cfg);
            ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, rms_eps, std::nullopt, mem), false, mem);
            ttnn::Tensor kn = ttnn::multiply(vf, inv, std::nullopt, mem);
            ttnn::Tensor aj = ttnn::to_layout(
                ttnn::slice(alphas_rm, ttsl::SmallVector<uint32_t>{0u, ju}, ttsl::SmallVector<uint32_t>{bt, ju + 1u}, ttsl::SmallVector<uint32_t>{1u, 1u}, mem),
                tt_m::Layout::TILE, std::nullopt, mem
            );
            ttnn::Tensor daj = ttnn::sum(ttnn::multiply(dout_f, vf, std::nullopt, mem), -1, true, mem, cfg);
            ttnn::Tensor prod = ttnn::multiply(aj, daj, std::nullopt, mem);
            if (j == 0) {
                row_dot = std::move(prod);
            } else {
                row_dot = ttnn::add(row_dot, prod, std::nullopt, mem);
            }
            v_list.push_back(std::move(vf));
            inv_list.push_back(std::move(inv));
            kn_list.push_back(std::move(kn));
            a_list.push_back(std::move(aj));
            da_list.push_back(std::move(daj));
        }

        ttnn::Tensor dwq_acc;
        for (int j = 0; j < n_states; ++j) {
            const size_t js = static_cast<size_t>(j);
            ttnn::Tensor dlg = ttnn::multiply(
                ttnn::multiply(a_list[js], ttnn::subtract(da_list[js], row_dot, std::nullopt, mem), std::nullopt, mem),
                scale, std::nullopt, mem
            );
            ttnn::Tensor dwq_j = ttnn::matmul(dlg, kn_list[js], true, false, mem, tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, cfg);
            if (j == 0) {
                dwq_acc = std::move(dwq_j);
            } else {
                dwq_acc = ttnn::add(dwq_acc, dwq_j, std::nullopt, mem);
            }

            ttnn::Tensor dkn = ttnn::matmul(dlg, wq_f, false, false, mem, tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, cfg);
            ttnn::Tensor proj = ttnn::mean(ttnn::multiply(dkn, kn_list[js], std::nullopt, mem), -1, true, mem, cfg);
            ttnn::Tensor dv_kn = ttnn::multiply(
                inv_list[js],
                ttnn::subtract(dkn, ttnn::multiply(kn_list[js], proj, std::nullopt, mem), std::nullopt, mem),
                std::nullopt,
                mem
            );
            ttnn::Tensor dv_j = ttnn::add(ttnn::multiply(a_list[js], dout_f, std::nullopt, mem), dv_kn, std::nullopt, mem);
            dstates_out[j]->tensor = cast_to_handle(dv_j, dstates_out[j], mem);
            dstates_out[j]->logical_shape = {bt, d};
            dstates_out[j]->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
            dstates_out[j]->initialized = true;
        }

        ttnn::Tensor dwq_res = (w_q->logical_shape.size() == 1)
                                   ? ttnn::reshape(dwq_acc, tt_m::Shape({d}), mem)
                                   : dwq_acc;
        dw_q_out->tensor = cast_to_handle(dwq_res, dw_q_out, mem);
        dw_q_out->logical_shape = w_q->logical_shape;
        dw_q_out->mem_layout = OSAI_TT_MEM_DRAM_INTERLEAVED;
        dw_q_out->initialized = true;
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_block_attn_res_bwd", e);
    } catch (...) {
        set_error("osai_tt_block_attn_res_bwd", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
}

}  // extern "C"
