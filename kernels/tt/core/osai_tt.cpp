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
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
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
    uint32_t kind;  // 0 = softcap, 1 = add
    uint32_t num_tiles;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t tile_bytes;

    bool operator==(const MetalKernelKey& o) const {
        return kind == o.kind && num_tiles == o.num_tiles &&
               grid_x == o.grid_x && grid_y == o.grid_y && tile_bytes == o.tile_bytes;
    }
};

struct MetalKernelKeyHash {
    size_t operator()(const MetalKernelKey& k) const {
        size_t h = std::hash<uint32_t>{}(k.kind);
        h ^= std::hash<uint32_t>{}(k.num_tiles) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.grid_x) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.grid_y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.tile_bytes) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

}  // namespace

struct OsaiTtCtx {
    std::shared_ptr<tt_d::MeshDevice> device;
    int device_id = 0;
    bool in_trace_capture = false;
    uint32_t active_trace_id = 0;
    std::unordered_map<uint32_t, tt_d::MeshTraceId> traces;
    std::unordered_map<MetalKernelKey, std::shared_ptr<CachedMetalKernel>, MetalKernelKeyHash> metal_cache;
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
        // Decoupled weight decay: w *= (1 - lr * wd)
        if (wd != 0.0f) {
            weight->tensor = ttnn::multiply(weight->tensor, 1.0f - lr * wd, std::nullopt, mem, weight->tensor);
        }
        // m = beta1 * m + (1 - beta1) * grad
        ttnn::Tensor m1 = ttnn::multiply(m->tensor, beta1, std::nullopt, mem);
        ttnn::Tensor g1 = ttnn::multiply(grad->tensor, 1.0f - beta1, std::nullopt, mem);
        m->tensor = ttnn::add(m1, g1, std::nullopt, mem, m->tensor);

        // v = beta2 * v + (1 - beta2) * grad^2
        ttnn::Tensor g2 = ttnn::multiply(grad->tensor, grad->tensor, std::nullopt, mem);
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
            static_cast<uint32_t>(in_buf->page_size())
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
            static_cast<uint32_t>(a_buf->page_size())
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

}  // extern "C"
