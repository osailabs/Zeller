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
#include <ttnn/operations/data_movement/repeat_interleave/repeat_interleave.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/transformer/rotate_half/rotate_half.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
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

struct MetalKernelKey {
    uint32_t kind;   // 0 = softcap, 1 = add, 2 = silu_mul, 3 = rmsnorm
    uint32_t num_tiles;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t tile_bytes;
    uint32_t param;  // 0 for eltwise kernels, Wt for rmsnorm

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
    // Cached half-split RoPE cos/sin/-sin tables [1, 1, max_seq, head_dim]
    std::unordered_map<RopeTableKey, RopeTable, RopeTableKeyHash> rope_tables;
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
    clear_error();
    if (!ctx || !ctx->device || !weight || !grad || !m || !v ||
        !weight->initialized || !grad->initialized || !m->initialized || !v->initialized || step == 0) {
        return OSAI_TT_ERR_INVALID_ARG;
    }
    try {
        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor g = grad->tensor;
        if (weight->tensor.dtype() == tt_m::DataType::FLOAT32 && g.dtype() != tt_m::DataType::FLOAT32) {
            g = ttnn::typecast(g, tt_m::DataType::FLOAT32, mem);
        }
        // Decoupled weight decay: w *= (1 - lr * wd)
        if (wd != 0.0f) {
            weight->tensor = ttnn::multiply(weight->tensor, 1.0f - lr * wd, std::nullopt, mem, weight->tensor);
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

        // Bias-corrected update: w -= (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        float step_size = lr / bc1;
        float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);

        ttnn::Tensor sqrt_v = ttnn::sqrt(v->tensor, /*fast_and_approximate_mode=*/false, mem);
        ttnn::Tensor denom = ttnn::add(ttnn::multiply(sqrt_v, inv_sqrt_bc2, std::nullopt, mem), eps, std::nullopt, mem);
        ttnn::Tensor upd = ttnn::multiply(ttnn::divide(m->tensor, denom, std::nullopt, mem), step_size, std::nullopt, mem);
        weight->tensor = ttnn::subtract(weight->tensor, upd, std::nullopt, mem, weight->tensor);
        return OSAI_TT_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_adamw_step", e);
    } catch (...) {
        set_error("osai_tt_adamw_step", "unknown exception");
        return OSAI_TT_ERR_UNKNOWN;
    }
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

        const auto& rope = get_or_build_rope(ctx, t_len, dh, rope_theta);
        ttsl::SmallVector<uint32_t> begins = {0u, 0u, 0u, 0u};
        ttsl::SmallVector<uint32_t> ends = {1u, 1u, t_len, dh};
        ttsl::SmallVector<uint32_t> steps = {1u, 1u, 1u, 1u};
        ttnn::Tensor cos_s = ttnn::slice(rope.cos_tile, begins, ends, steps, mem);
        ttnn::Tensor sin_s = ttnn::slice(inverse ? rope.neg_sin_tile : rope.sin_tile, begins, ends, steps, mem);

        ttnn::Tensor y4 = apply_rope_half_split(x4, cos_s, sin_s, mem);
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

}  // extern "C"
