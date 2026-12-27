// Native zero-Python Tenstorrent Blackhole (p150a) KV-Cache Autoregressive Inference HAL.
// Compiled into libosai_tt_infer.so against libtt_metal.so + _ttnncpp.so.
// Pure C ABI boundary: zero C++ exceptions may escape extern "C" functions.

#include "osai_tt_infer.h"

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
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/tensor/spec/layout/layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/repeat_interleave/repeat_interleave.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/paged_cache/paged_cache.hpp>
#include <ttnn/operations/experimental/transformer/rotate_half/rotate_half.hpp>
#include <ttnn/operations/kv_cache/kv_cache.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace tt_m = tt::tt_metal;
namespace tt_d = tt::tt_metal::distributed;

namespace {

thread_local std::string g_last_error;

void set_error(const char* fn, const std::string& msg) {
    g_last_error = std::string(fn) + ": " + msg;
    std::fprintf(stderr, "[osai_tt_infer] %s\n", g_last_error.c_str());
}

void clear_error() {
    g_last_error.clear();
}

int map_exception(const char* fn, const std::exception& e) {
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr) {
        set_error(fn, std::string("OOM: ") + e.what());
        return OSAI_TT_INFER_ERR_OOM;
    }
    set_error(fn, e.what());
    return OSAI_TT_INFER_ERR_RUNTIME;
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

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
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

uint64_t bytes_per_tile_for_dtype(int dtype) {
    switch (dtype) {
        case OSAI_TT_INFER_BF16:   return 2048ull;
        case OSAI_TT_INFER_BFP8_B: return 1088ull;
        case OSAI_TT_INFER_BFP4_B: return 576ull;
        case OSAI_TT_INFER_F32:
        case OSAI_TT_INFER_INT32:
        case OSAI_TT_INFER_UINT32: return 4096ull;
        default:                   return 2048ull;
    }
}

tt_m::DataType to_tt_dtype(int dtype, bool* ok) {
    *ok = true;
    switch (dtype) {
        case OSAI_TT_INFER_BF16:   return tt_m::DataType::BFLOAT16;
        case OSAI_TT_INFER_BFP8_B: return tt_m::DataType::BFLOAT8_B;
        case OSAI_TT_INFER_BFP4_B: return tt_m::DataType::BFLOAT4_B;
        case OSAI_TT_INFER_F32:    return tt_m::DataType::FLOAT32;
        case OSAI_TT_INFER_INT32:  return tt_m::DataType::INT32;
        case OSAI_TT_INFER_UINT32: return tt_m::DataType::UINT32;
        default:
            *ok = false;
            return tt_m::DataType::INVALID;
    }
}

tt_m::MathFidelity to_tt_fidelity(int fidelity, bool* ok) {
    *ok = true;
    switch (fidelity) {
        case OSAI_TT_INFER_LOFI:  return tt_m::MathFidelity::LoFi;
        case OSAI_TT_INFER_HIFI2: return tt_m::MathFidelity::HiFi2;
        case OSAI_TT_INFER_HIFI3: return tt_m::MathFidelity::HiFi3;
        case OSAI_TT_INFER_HIFI4: return tt_m::MathFidelity::HiFi4;
        default:
            *ok = false;
            return tt_m::MathFidelity::Invalid;
    }
}

ttnn::ComputeKernelConfig make_compute_cfg(int fidelity, bool fp32_acc, bool approx_mode, bool packer_l1_acc) {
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

tt_m::Shape to_tt_shape(const std::vector<uint32_t>& shape) {
    ttsl::SmallVector<uint32_t> dims;
    dims.reserve(shape.size());
    for (uint32_t d : shape) {
        dims.push_back(d);
    }
    return tt_m::Shape(dims);
}

bool make_dram_width_sharded_cfg(
    tt_d::MeshDevice* device,
    uint32_t rows,
    uint32_t cols,
    tt_m::MemoryConfig* out_cfg,
    uint32_t* out_num_banks,
    uint32_t* out_shard_w_tiles
) {
    constexpr uint32_t kTile = 32u;
    if (rows < kTile || cols < kTile) {
        return false;
    }
    auto dg = device->dram_grid_size();
    uint32_t banks = static_cast<uint32_t>(dg.x) * static_cast<uint32_t>(dg.y);
    if (banks == 0) {
        return false;
    }
    uint32_t k_pad = static_cast<uint32_t>(ceil_div(rows, kTile) * kTile);
    uint32_t n_tiles = static_cast<uint32_t>(ceil_div(cols, kTile));
    if (n_tiles < banks) {
        return false;
    }
    uint32_t shard_w_tiles = static_cast<uint32_t>(ceil_div(n_tiles, banks));
    uint32_t shard_w = shard_w_tiles * kTile;
    tt_m::CoreRangeSet dram_cores(tt_m::CoreRange(tt_m::CoreCoord(0, 0), tt_m::CoreCoord(dg.x - 1, dg.y - 1)));
    tt_m::ShardSpec spec(dram_cores, {k_pad, shard_w}, tt_m::ShardOrientation::ROW_MAJOR);
    *out_cfg = tt_m::MemoryConfig(tt_m::TensorMemoryLayout::WIDTH_SHARDED, tt_m::BufferType::DRAM, spec);
    if (out_num_banks) *out_num_banks = banks;
    if (out_shard_w_tiles) *out_shard_w_tiles = shard_w_tiles;
    return true;
}

uint32_t largest_pow2_divisor_capped(uint32_t n, uint32_t cap) {
    uint32_t best = 1u;
    for (uint32_t d = 1u; d <= cap; d <<= 1u) {
        if (n % d == 0u) best = d;
    }
    return best;
}

uint32_t pick_in0_block_w(uint32_t k_tiles, uint32_t shard_w_tiles, bool multicore_pipeline) {
    if (multicore_pipeline) {
        for (uint32_t cand : {8u, 4u, 2u, 1u}) {
            if (cand <= k_tiles && (k_tiles % cand == 0u)) {
                return cand;
            }
        }
        return 1u;
    }
    for (uint32_t cand : {8u, 4u, 2u, 1u}) {
        if (k_tiles % cand == 0u && (shard_w_tiles % cand == 0u || cand % shard_w_tiles == 0u)) {
            return cand;
        }
    }
    return 1u;
}

tt_m::CoreRangeSet make_1d_grid(uint32_t num_cores, const tt_m::CoreCoord& grid_size) {
    // Prefer a contiguous row-major rectangle fitting within compute_with_storage_grid_size.
    if (num_cores <= grid_size.x) {
        return tt_m::CoreRangeSet(tt_m::CoreRange(tt_m::CoreCoord(0, 0), tt_m::CoreCoord(num_cores - 1, 0)));
    }
    std::vector<tt_m::CoreRange> ranges;
    uint32_t remaining = num_cores;
    uint32_t y = 0;
    while (remaining > 0 && y < grid_size.y) {
        uint32_t take = std::min(remaining, static_cast<uint32_t>(grid_size.x));
        ranges.emplace_back(tt_m::CoreCoord(0, y), tt_m::CoreCoord(take - 1, y));
        remaining -= take;
        ++y;
    }
    return tt_m::CoreRangeSet(std::move(ranges));
}

struct RopeTableKey {
    uint32_t max_seq;
    uint32_t head_dim;
    uint32_t theta_bits;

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
    ttnn::Tensor cos_rm;   // [max_seq, head_dim] ROW_MAJOR BF16 DRAM interleaved (for decode embedding)
    ttnn::Tensor sin_rm;   // [max_seq, head_dim] ROW_MAJOR BF16 DRAM interleaved
    ttnn::Tensor cos_tile; // [1, 1, max_seq, head_dim] TILE BF16 DRAM interleaved (for prefill slice)
    ttnn::Tensor sin_tile; // [1, 1, max_seq, head_dim] TILE BF16 DRAM interleaved
    uint32_t max_seq = 0;
    uint32_t head_dim = 0;
};

}  // namespace

struct OsaiTtInferCtx {
    std::shared_ptr<tt_d::MeshDevice> device;
    int device_id = 0;
    bool in_trace_capture = false;
    uint32_t active_trace_id = 0;
    int dram_workers_per_bank = 2;
    bool dram_multicore_pipeline = true;
    bool logged_dram_fallback = false;
    uint64_t dram_sharded_calls = 0;
    uint64_t interleaved_calls = 0;
    std::unordered_map<uint32_t, uint64_t> trace_sharded_calls;
    std::unordered_map<uint32_t, uint64_t> trace_interleaved_calls;
    // Per-step caches (invalidated on every mutation, pos change, and trace boundary)
    std::optional<ttnn::Tensor> cached_decode_cos;
    std::optional<ttnn::Tensor> cached_decode_sin;
    uint32_t cached_rope_head_dim = 0;
    uint32_t cached_rope_theta_bits = 0;
    const void* cached_rope_pos_ptr = nullptr;
    std::optional<ttnn::Tensor> cached_in0_ws;
    uint64_t cached_in0_addr = 0;
    uint32_t cached_in0_k_tiles = 0;
    uint32_t cached_in0_cores = 0;
    uint32_t cached_in0_shard_w = 0;
    std::unordered_map<uint32_t, tt_d::MeshTraceId> traces;
    std::unordered_map<RopeTableKey, RopeTable, RopeTableKeyHash> rope_tables;

    void clear_step_caches() {
        cached_decode_cos.reset();
        cached_decode_sin.reset();
        cached_rope_head_dim = 0;
        cached_rope_theta_bits = 0;
        cached_rope_pos_ptr = nullptr;
        cached_in0_ws.reset();
        cached_in0_addr = 0;
        cached_in0_k_tiles = 0;
        cached_in0_cores = 0;
        cached_in0_shard_w = 0;
    }

    void clear_in0_cache() {
        cached_in0_ws.reset();
        cached_in0_addr = 0;
        cached_in0_k_tiles = 0;
        cached_in0_cores = 0;
        cached_in0_shard_w = 0;
    }
};

struct OsaiTtInferTensor {
    ttnn::Tensor tensor;
    std::vector<uint32_t> logical_shape;
    int dtype = OSAI_TT_INFER_BF16;
    bool dram_sharded = false;
    uint32_t dram_banks = 0;
    uint32_t dram_shard_w_tiles = 0;
    bool is_row_major = false;
    bool initialized = false;
};

struct OsaiTtInferPosTensor {
    ttnn::Tensor pos_i32_rm; // [B] INT32 ROW_MAJOR DRAM interleaved (for paged_update_cache + sdpa_decode)
    ttnn::Tensor pos_u32_rm; // [1, B] UINT32 ROW_MAJOR DRAM interleaved (for RoPE embedding lookup)
    uint32_t batch_size = 1;
};

namespace {

bool can_reuse_output(const ttnn::Tensor& expected_like, const OsaiTtInferTensor* out) {
    if (!out || !out->initialized) return false;
    if (!out->tensor.is_allocated()) return false;
    if (out->tensor.dtype() != expected_like.dtype()) return false;
    if (out->tensor.layout() != expected_like.layout()) return false;
    if (out->tensor.logical_shape() != expected_like.logical_shape()) return false;
    if (out->tensor.memory_config() != expected_like.memory_config()) return false;
    return true;
}

const RopeTable& get_or_build_rope(
    OsaiTtInferCtx* ctx,
    uint32_t min_seq,
    uint32_t head_dim,
    float rope_theta
) {
    uint32_t theta_bits = 0;
    std::memcpy(&theta_bits, &rope_theta, sizeof(theta_bits));
    // Reuse an existing table with max_seq >= min_seq if one already matches (head_dim, rope_theta).
    for (const auto& [k, tbl] : ctx->rope_tables) {
        if (k.head_dim == head_dim && k.theta_bits == theta_bits && tbl.max_seq >= min_seq) {
            return tbl;
        }
    }

    uint32_t max_seq = std::max<uint32_t>(min_seq, 256u);
    RopeTableKey key{max_seq, head_dim, theta_bits};
    const uint32_t half = head_dim / 2u;
    const double inv_dh = -2.0 / static_cast<double>(head_dim);
    const double theta_d = static_cast<double>(rope_theta);

    std::vector<bfloat16> cos_host(static_cast<size_t>(max_seq) * head_dim);
    std::vector<bfloat16> sin_host(static_cast<size_t>(max_seq) * head_dim);
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        const size_t row = static_cast<size_t>(pos) * head_dim;
        for (uint32_t d = 0; d < half; ++d) {
            const double inv_freq = std::pow(theta_d, static_cast<double>(d) * inv_dh);
            const double ang = static_cast<double>(pos) * inv_freq;
            const uint16_t cb = f32_to_bf16_rn(static_cast<float>(std::cos(ang)));
            const uint16_t sb = f32_to_bf16_rn(static_cast<float>(std::sin(ang)));
            bfloat16 cv, sv;
            std::memcpy(&cv, &cb, sizeof(cv));
            std::memcpy(&sv, &sb, sizeof(sv));
            cos_host[row + d] = cv;
            cos_host[row + d + half] = cv;
            sin_host[row + d] = sv;
            sin_host[row + d + half] = sv;
        }
    }

    auto mem = dram_interleaved_cfg();
    std::vector<bfloat16> cos_host_copy = cos_host;
    std::vector<bfloat16> sin_host_copy = sin_host;

    tt_m::TensorSpec rm_spec(
        to_tt_shape({max_seq, head_dim}),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
    );
    tt_m::TensorSpec tile_spec(
        to_tt_shape({1u, 1u, max_seq, head_dim}),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
    );

    RopeTable tbl;
    tbl.max_seq = max_seq;
    tbl.head_dim = head_dim;
    tbl.cos_rm = ttnn::Tensor::from_vector(std::move(cos_host), rm_spec, ctx->device.get());
    tbl.sin_rm = ttnn::Tensor::from_vector(std::move(sin_host), rm_spec, ctx->device.get());
    tbl.cos_tile = ttnn::Tensor::from_vector(std::move(cos_host_copy), tile_spec, ctx->device.get());
    tbl.sin_tile = ttnn::Tensor::from_vector(std::move(sin_host_copy), tile_spec, ctx->device.get());

    auto [it, inserted] = ctx->rope_tables.insert_or_assign(key, std::move(tbl));
    (void)inserted;
    return it->second;
}

ttnn::Tensor apply_rope_half_split(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos_bcast,
    const ttnn::Tensor& sin_bcast,
    const tt_m::MemoryConfig& mem
) {
    // Exact half-split RoPE: x * cos + rotate_half(x) * sin
    // where rotate_half([x0, x1]) = [-x1, x0] yields [x0*c - x1*s, x1*c + x0*s].
    // Fallback for head_dim % 64 != 0 (e.g. head_dim == 32) since rotate_half requires TILE_WIDTH * 2.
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

OsaiTtInferTensor* create_weight_from_bf16_vec(
    OsaiTtInferCtx* ctx,
    std::vector<bfloat16>&& host_bf16,
    uint32_t rows,
    uint32_t cols,
    int dtype,
    int dram_sharded
) {
    bool ok = false;
    auto target_dt = to_tt_dtype(dtype, &ok);
    if (!ok || (dtype != OSAI_TT_INFER_BF16 && dtype != OSAI_TT_INFER_BFP8_B && dtype != OSAI_TT_INFER_BFP4_B)) {
        set_error("upload_weight", "unsupported weight dtype (use BF16, BFP8_B, or BFP4_B)");
        return nullptr;
    }

    auto mem_interleaved = dram_interleaved_cfg();
    std::vector<uint32_t> shp = {rows, cols};
    tt_m::TensorSpec bf16_spec(
        to_tt_shape(shp),
        tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem_interleaved)
    );
    ttnn::Tensor t_bf16 = ttnn::Tensor::from_vector(std::move(host_bf16), bf16_spec, ctx->device.get());

    bool actual_sharded = false;
    uint32_t banks = 0;
    uint32_t shard_w_tiles = 0;
    ttnn::Tensor final_t;

    if (dram_sharded != 0) {
        tt_m::MemoryConfig ws_cfg;
        if (make_dram_width_sharded_cfg(ctx->device.get(), rows, cols, &ws_cfg, &banks, &shard_w_tiles)) {
            try {
                if (target_dt != tt_m::DataType::BFLOAT16) {
                    final_t = ttnn::typecast(t_bf16, target_dt, ws_cfg);
                } else {
                    final_t = ttnn::to_memory_config(t_bf16, ws_cfg);
                }
                actual_sharded = true;
            } catch (const std::exception& e) {
                std::fprintf(
                    stderr,
                    "[osai_tt_infer] WARN: DRAM width-sharding failed for [%u,%u] dtype=%d (%s); falling back to interleaved\n",
                    rows,
                    cols,
                    dtype,
                    e.what()
                );
                actual_sharded = false;
            }
        }
    }

    if (!actual_sharded) {
        banks = 0;
        shard_w_tiles = 0;
        if (target_dt != tt_m::DataType::BFLOAT16) {
            final_t = ttnn::typecast(t_bf16, target_dt, mem_interleaved);
        } else {
            final_t = std::move(t_bf16);
        }
    }

    auto out = std::make_unique<OsaiTtInferTensor>();
    out->tensor = std::move(final_t);
    out->logical_shape = std::move(shp);
    out->dtype = dtype;
    out->dram_sharded = actual_sharded;
    out->dram_banks = banks;
    out->dram_shard_w_tiles = shard_w_tiles;
    out->is_row_major = false;
    out->initialized = true;
    return out.release();
}

bool try_dram_sharded_linear(
    OsaiTtInferCtx* ctx,
    const ttnn::Tensor& x,
    const OsaiTtInferTensor* w,
    int math_fidelity,
    ttnn::Tensor* out_tensor,
    std::string* err_out
) {
    constexpr uint32_t kTile = 32u;
    const auto& x_ps = x.padded_shape();
    const auto& w_ps = w->tensor.padded_shape();
    if (x_ps.rank() < 2 || w_ps.rank() != 2) {
        *err_out = "rank mismatch";
        return false;
    }
    uint32_t m_tiles = 1;
    for (uint32_t i = 0; i + 1 < x_ps.rank(); ++i) {
        m_tiles *= x_ps[i];
    }
    if (m_tiles != kTile) {
        *err_out = "m_tiles != 1";
        return false;
    }
    uint32_t k_pad = x_ps[-1];
    uint32_t k_tiles = k_pad / kTile;
    uint32_t n_tiles = w_ps[1] / kTile;
    if (w_ps[0] != k_pad || k_tiles == 0 || n_tiles == 0 || w->dram_banks == 0) {
        *err_out = "shape mismatch";
        return false;
    }

    auto compute_grid = ctx->device->compute_with_storage_grid_size();
    uint32_t num_a_cores = w->dram_banks;
    if (num_a_cores > static_cast<uint32_t>(compute_grid.x) * static_cast<uint32_t>(compute_grid.y)) {
        *err_out = "grid too small";
        return false;
    }
    // Single-reader DRAM-sharded requires K_tiles divisible by num_a_cores (or clean shard divisibility).
    uint32_t a_shard_w_tiles = static_cast<uint32_t>(ceil_div(k_tiles, num_a_cores));
    if (k_tiles % num_a_cores != 0) {
        // Pick largest valid core count <= num_a_cores dividing K_tiles.
        uint32_t found = 0;
        for (uint32_t c = num_a_cores; c >= 1; --c) {
            if (k_tiles % c == 0) {
                found = c;
                break;
            }
        }
        if (found == 0) {
            *err_out = "no core divisor";
            return false;
        }
        num_a_cores = found;
        a_shard_w_tiles = k_tiles / num_a_cores;
    }

    auto a_grid = make_1d_grid(num_a_cores, compute_grid);
    tt_m::ShardSpec a_spec(a_grid, {kTile, a_shard_w_tiles * kTile}, tt_m::ShardOrientation::ROW_MAJOR);
    tt_m::MemoryConfig a_mem(tt_m::TensorMemoryLayout::WIDTH_SHARDED, tt_m::BufferType::L1, a_spec);

    uint32_t out_shard_w_tiles = static_cast<uint32_t>(ceil_div(n_tiles, num_a_cores));
    tt_m::ShardSpec o_spec(a_grid, {kTile, out_shard_w_tiles * kTile}, tt_m::ShardOrientation::ROW_MAJOR);
    tt_m::MemoryConfig o_mem(tt_m::TensorMemoryLayout::WIDTH_SHARDED, tt_m::BufferType::L1, o_spec);

    bool ok = false;
    auto mf = to_tt_fidelity(math_fidelity, &ok);
    if (!ok) mf = tt_m::MathFidelity::HiFi2;
    const bool use_mc = ctx->dram_multicore_pipeline && ctx->dram_workers_per_bank >= 2;
    const bool fp32_acc = (mf != tt_m::MathFidelity::LoFi);
    const bool approx = (mf == tt_m::MathFidelity::LoFi);
    auto compute_cfg = make_compute_cfg(math_fidelity, fp32_acc, approx, /*packer_l1_acc=*/true);

    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig prog_cfg{};
    prog_cfg.in0_block_w = pick_in0_block_w(k_tiles, a_shard_w_tiles, use_mc);
    prog_cfg.per_core_M = 1u;
    prog_cfg.per_core_N = w->dram_shard_w_tiles;
    prog_cfg.fused_activation = std::nullopt;
    prog_cfg.num_workers_per_dram_bank = static_cast<size_t>(std::max(1, ctx->dram_workers_per_bank));
    prog_cfg.use_multicore_pipeline = use_mc;

    try {
        uint64_t x_addr = x.is_allocated() ? static_cast<uint64_t>(x.buffer()->address()) : 0ull;
        ttnn::Tensor x_ws;
        if (x_addr != 0 && ctx->cached_in0_ws.has_value() &&
            ctx->cached_in0_addr == x_addr &&
            ctx->cached_in0_k_tiles == k_tiles &&
            ctx->cached_in0_cores == num_a_cores &&
            ctx->cached_in0_shard_w == a_shard_w_tiles) {
            x_ws = ctx->cached_in0_ws.value();
        } else {
            x_ws = ttnn::to_memory_config(x, a_mem);
            ctx->cached_in0_ws = x_ws;
            ctx->cached_in0_addr = x_addr;
            ctx->cached_in0_k_tiles = k_tiles;
            ctx->cached_in0_cores = num_a_cores;
            ctx->cached_in0_shard_w = a_shard_w_tiles;
        }
        ttnn::Tensor y_ws = ttnn::matmul(
            x_ws,
            w->tensor,
            /*transpose_a=*/false,
            /*transpose_b=*/false,
            o_mem,
            tt_m::DataType::BFLOAT16,
            prog_cfg,
            /*activation=*/std::nullopt,
            compute_cfg
        );
        *out_tensor = ttnn::to_memory_config(y_ws, dram_interleaved_cfg());
        return true;
    } catch (const std::exception& e) {
        *err_out = e.what();
        return false;
    }
}

}  // namespace

extern "C" {

const char* osai_tt_infer_last_error(void) {
    return g_last_error.c_str();
}

OsaiTtInferCtx* osai_tt_infer_init(int device_id, size_t trace_region_bytes) {
    clear_error();
    try {
        ensure_runtime_env();
        if (trace_region_bytes == 0) {
            trace_region_bytes = OSAI_TT_INFER_DEFAULT_TRACE_REGION_BYTES;
        }
        auto ctx = std::make_unique<OsaiTtInferCtx>();
        ctx->device_id = device_id;
        ctx->device = tt_d::MeshDevice::create_unit_mesh(
            device_id,
            OSAI_TT_INFER_DEFAULT_L1_SMALL_BYTES,
            trace_region_bytes,
            /*num_command_queues=*/1,
            tt_m::DispatchCoreConfig{}
        );
        if (!ctx->device) {
            set_error("osai_tt_infer_init", "create_unit_mesh returned null");
            return nullptr;
        }
        return ctx.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_init", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_init", "unknown exception");
        return nullptr;
    }
}

void osai_tt_infer_destroy(OsaiTtInferCtx* ctx) {
    if (!ctx) return;
    try {
        ctx->clear_step_caches();
        ctx->rope_tables.clear();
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
        map_exception("osai_tt_infer_destroy", e);
    } catch (...) {
        set_error("osai_tt_infer_destroy", "unknown exception");
    }
    delete ctx;
}

int osai_tt_infer_sync(OsaiTtInferCtx* ctx) {
    clear_error();
    if (!ctx || !ctx->device) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        tt_d::Finish(ctx->device->mesh_command_queue());
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_sync", e);
    } catch (...) {
        set_error("osai_tt_infer_sync", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_device_info(
    OsaiTtInferCtx* ctx,
    char* name_buf,
    size_t name_cap,
    int* grid_x,
    int* grid_y,
    double* dram_gb,
    int* num_dram_channels
) {
    clear_error();
    if (!ctx || !ctx->device) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        auto* dev = ctx->device.get();
        const char* arch_name = "Tenstorrent Device";
        switch (dev->arch()) {
            case tt::ARCH::BLACKHOLE:   arch_name = "Tenstorrent Blackhole (p150a)"; break;
            case tt::ARCH::WORMHOLE_B0: arch_name = "Tenstorrent Wormhole B0"; break;
            default: break;
        }
        auto grid = dev->compute_with_storage_grid_size();
        int n_ch = dev->num_dram_channels();
        uint32_t per_ch = dev->dram_size_per_channel();
        double total_gb = static_cast<double>(static_cast<uint64_t>(n_ch) * static_cast<uint64_t>(per_ch)) /
                          (1024.0 * 1024.0 * 1024.0);
        if (name_buf && name_cap > 0) std::snprintf(name_buf, name_cap, "%s", arch_name);
        if (grid_x) *grid_x = static_cast<int>(grid.x);
        if (grid_y) *grid_y = static_cast<int>(grid.y);
        if (dram_gb) *dram_gb = total_gb;
        if (num_dram_channels) *num_dram_channels = n_ch;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_device_info", e);
    } catch (...) {
        set_error("osai_tt_infer_device_info", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_ai_clock_mhz(OsaiTtInferCtx* ctx, int* out_mhz) {
    clear_error();
    if (!ctx || !ctx->device || !out_mhz) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        *out_mhz = ctx->device->get_clock_rate_mhz();
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_ai_clock_mhz", e);
    } catch (...) {
        set_error("osai_tt_infer_ai_clock_mhz", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_set_dram_workers(OsaiTtInferCtx* ctx, int num_workers_per_bank) {
    if (!ctx || num_workers_per_bank < 1 || num_workers_per_bank > 4) return OSAI_TT_INFER_ERR_INVALID_ARG;
    ctx->dram_workers_per_bank = num_workers_per_bank;
    return OSAI_TT_INFER_OK;
}

int osai_tt_infer_set_dram_multicore_pipeline(OsaiTtInferCtx* ctx, int enable) {
    if (!ctx) return OSAI_TT_INFER_ERR_INVALID_ARG;
    ctx->dram_multicore_pipeline = (enable != 0);
    return OSAI_TT_INFER_OK;
}

OsaiTtInferTensor* osai_tt_infer_upload_weight(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    uint32_t rows,
    uint32_t cols,
    int dtype,
    int dram_sharded
) {
    clear_error();
    if (!ctx || !ctx->device || !f32_data || rows == 0 || cols == 0) {
        set_error("osai_tt_infer_upload_weight", "invalid arguments");
        return nullptr;
    }
    try {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<bfloat16> host_bf16(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = f32_to_bf16_rn(f32_data[i]);
            std::memcpy(&host_bf16[i], &b, sizeof(b));
        }
        return create_weight_from_bf16_vec(ctx, std::move(host_bf16), rows, cols, dtype, dram_sharded);
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_upload_weight", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_upload_weight", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_upload_weight_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    uint32_t rows,
    uint32_t cols,
    int dtype,
    int dram_sharded
) {
    clear_error();
    if (!ctx || !ctx->device || !bf16_data || rows == 0 || cols == 0) {
        set_error("osai_tt_infer_upload_weight_bf16", "invalid arguments");
        return nullptr;
    }
    try {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<bfloat16> host_bf16(n);
        std::memcpy(host_bf16.data(), bf16_data, n * sizeof(uint16_t));
        return create_weight_from_bf16_vec(ctx, std::move(host_bf16), rows, cols, dtype, dram_sharded);
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_upload_weight_bf16", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_upload_weight_bf16", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_upload_embed_f32(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    uint32_t vocab,
    uint32_t d_model
) {
    clear_error();
    if (!ctx || !ctx->device || !f32_data || vocab == 0 || d_model == 0) {
        set_error("osai_tt_infer_upload_embed_f32", "invalid arguments");
        return nullptr;
    }
    try {
        const size_t n = static_cast<size_t>(vocab) * d_model;
        std::vector<bfloat16> host_bf16(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = f32_to_bf16_rn(f32_data[i]);
            std::memcpy(&host_bf16[i], &b, sizeof(b));
        }
        std::vector<uint32_t> shp = {vocab, d_model};
        tt_m::TensorSpec spec(
            to_tt_shape(shp),
            tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), dram_interleaved_cfg())
        );
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = ttnn::Tensor::from_vector(std::move(host_bf16), spec, ctx->device.get());
        out->logical_shape = std::move(shp);
        out->dtype = OSAI_TT_INFER_BF16;
        out->is_row_major = true;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_upload_embed_f32", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_upload_embed_f32", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_upload_embed_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    uint32_t vocab,
    uint32_t d_model
) {
    clear_error();
    if (!ctx || !ctx->device || !bf16_data || vocab == 0 || d_model == 0) {
        set_error("osai_tt_infer_upload_embed_bf16", "invalid arguments");
        return nullptr;
    }
    try {
        const size_t n = static_cast<size_t>(vocab) * d_model;
        std::vector<bfloat16> host_bf16(n);
        std::memcpy(host_bf16.data(), bf16_data, n * sizeof(uint16_t));
        std::vector<uint32_t> shp = {vocab, d_model};
        tt_m::TensorSpec spec(
            to_tt_shape(shp),
            tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), dram_interleaved_cfg())
        );
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = ttnn::Tensor::from_vector(std::move(host_bf16), spec, ctx->device.get());
        out->logical_shape = std::move(shp);
        out->dtype = OSAI_TT_INFER_BF16;
        out->is_row_major = true;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_upload_embed_bf16", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_upload_embed_bf16", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_tensor_create_empty(
    OsaiTtInferCtx* ctx,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
) {
    clear_error();
    if (!ctx || !ctx->device || !shape || rank == 0 || rank > 8) {
        set_error("osai_tt_infer_tensor_create_empty", "invalid arguments");
        return nullptr;
    }
    try {
        bool ok = false;
        auto tt_dt = to_tt_dtype(dtype, &ok);
        if (!ok) {
            set_error("osai_tt_infer_tensor_create_empty", "invalid dtype");
            return nullptr;
        }
        std::vector<uint32_t> shp(shape, shape + rank);
        auto t = ttnn::empty(to_tt_shape(shp), tt_dt, tt_m::Layout::TILE, ctx->device.get(), dram_interleaved_cfg());
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->is_row_major = false;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_tensor_create_empty", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_tensor_create_empty", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_tensor_create_from_f32(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
) {
    clear_error();
    if (!ctx || !ctx->device || !f32_data || !shape || rank == 0 || rank > 8) {
        set_error("osai_tt_infer_tensor_create_from_f32", "invalid arguments");
        return nullptr;
    }
    try {
        bool ok = false;
        auto target_dt = to_tt_dtype(dtype, &ok);
        if (!ok) {
            set_error("osai_tt_infer_tensor_create_from_f32", "invalid dtype");
            return nullptr;
        }
        std::vector<uint32_t> shp(shape, shape + rank);
        const size_t n = product_shape(shape, rank);
        auto mem = dram_interleaved_cfg();
        ttnn::Tensor t;
        if (target_dt == tt_m::DataType::FLOAT32) {
            std::vector<float> vals(f32_data, f32_data + n);
            tt_m::TensorSpec spec(
                to_tt_shape(shp),
                tt_m::TensorLayout(tt_m::DataType::FLOAT32, tt_m::PageConfig(tt_m::Layout::TILE), mem)
            );
            t = ttnn::Tensor::from_vector(std::move(vals), spec, ctx->device.get());
        } else {
            std::vector<bfloat16> bf16_vals(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t b = f32_to_bf16_rn(f32_data[i]);
                std::memcpy(&bf16_vals[i], &b, sizeof(b));
            }
            tt_m::TensorSpec spec(
                to_tt_shape(shp),
                tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
            );
            t = ttnn::Tensor::from_vector(std::move(bf16_vals), spec, ctx->device.get());
            if (target_dt != tt_m::DataType::BFLOAT16) {
                t = ttnn::typecast(t, target_dt, mem);
            }
        }
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->is_row_major = false;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_tensor_create_from_f32", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_tensor_create_from_f32", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_tensor_create_from_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
) {
    clear_error();
    if (!ctx || !ctx->device || !bf16_data || !shape || rank == 0 || rank > 8) {
        set_error("osai_tt_infer_tensor_create_from_bf16", "invalid arguments");
        return nullptr;
    }
    try {
        bool ok = false;
        auto target_dt = to_tt_dtype(dtype, &ok);
        if (!ok) {
            set_error("osai_tt_infer_tensor_create_from_bf16", "invalid dtype");
            return nullptr;
        }
        std::vector<uint32_t> shp(shape, shape + rank);
        const size_t n = product_shape(shape, rank);
        std::vector<bfloat16> bf16_vals(n);
        std::memcpy(bf16_vals.data(), bf16_data, n * sizeof(uint16_t));
        auto mem = dram_interleaved_cfg();
        tt_m::TensorSpec spec(
            to_tt_shape(shp),
            tt_m::TensorLayout(tt_m::DataType::BFLOAT16, tt_m::PageConfig(tt_m::Layout::TILE), mem)
        );
        ttnn::Tensor t = ttnn::Tensor::from_vector(std::move(bf16_vals), spec, ctx->device.get());
        if (target_dt != tt_m::DataType::BFLOAT16) {
            t = ttnn::typecast(t, target_dt, mem);
        }
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->is_row_major = false;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_tensor_create_from_bf16", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_tensor_create_from_bf16", "unknown exception");
        return nullptr;
    }
}

OsaiTtInferTensor* osai_tt_infer_tensor_create_u32_rm(
    OsaiTtInferCtx* ctx,
    const uint32_t* data,
    uint32_t rows,
    uint32_t cols
) {
    clear_error();
    if (!ctx || !ctx->device || rows == 0 || cols == 0) {
        set_error("osai_tt_infer_tensor_create_u32_rm", "invalid arguments");
        return nullptr;
    }
    try {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<uint32_t> vals(n, 0u);
        if (data) std::memcpy(vals.data(), data, n * sizeof(uint32_t));
        std::vector<uint32_t> shp = {rows, cols};
        tt_m::TensorSpec spec(
            to_tt_shape(shp),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), dram_interleaved_cfg())
        );
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = ttnn::Tensor::from_vector(std::move(vals), spec, ctx->device.get());
        out->logical_shape = std::move(shp);
        out->dtype = OSAI_TT_INFER_UINT32;
        out->is_row_major = true;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_tensor_create_u32_rm", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_tensor_create_u32_rm", "unknown exception");
        return nullptr;
    }
}

int osai_tt_infer_tensor_set_u32_rm(
    OsaiTtInferCtx* ctx,
    OsaiTtInferTensor* tensor,
    const uint32_t* data,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !data || tensor->dtype != OSAI_TT_INFER_UINT32) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        size_t expected = product_shape(tensor->logical_shape.data(), static_cast<uint32_t>(tensor->logical_shape.size()));
        if (num_elems != expected) {
            set_error("osai_tt_infer_tensor_set_u32_rm", "element count mismatch");
            return OSAI_TT_INFER_ERR_INVALID_ARG;
        }
        std::vector<uint32_t> vals(data, data + num_elems);
        tt_m::TensorSpec host_spec(
            to_tt_shape(tensor->logical_shape),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), tt_m::MemoryConfig{})
        );
        ttnn::Tensor host_t = ttnn::Tensor::from_vector(std::move(vals), host_spec);
        ttnn::copy_to_device(host_t, tensor->tensor);
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_tensor_set_u32_rm", e);
    } catch (...) {
        set_error("osai_tt_infer_tensor_set_u32_rm", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_tensor_download_f32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    float* out_f32,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !out_f32) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ttnn::Tensor t = tensor->tensor;
        if (t.memory_config() != dram_interleaved_cfg()) {
            t = ttnn::to_memory_config(t, dram_interleaved_cfg());
        }
        if (t.dtype() == tt_m::DataType::FLOAT32) {
            std::vector<float> hv = t.to_vector<float>();
            if (hv.size() != num_elems) {
                set_error("osai_tt_infer_tensor_download_f32", "size mismatch");
                return OSAI_TT_INFER_ERR_INVALID_ARG;
            }
            std::memcpy(out_f32, hv.data(), num_elems * sizeof(float));
        } else {
            if (t.dtype() != tt_m::DataType::BFLOAT16) {
                t = ttnn::typecast(t, tt_m::DataType::BFLOAT16, dram_interleaved_cfg());
            }
            std::vector<bfloat16> hv = t.to_vector<bfloat16>();
            if (hv.size() != num_elems) {
                set_error("osai_tt_infer_tensor_download_f32", "size mismatch");
                return OSAI_TT_INFER_ERR_INVALID_ARG;
            }
            for (size_t i = 0; i < num_elems; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, &hv[i], sizeof(b));
                out_f32[i] = bf16_to_f32(b);
            }
        }
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_tensor_download_f32", e);
    } catch (...) {
        set_error("osai_tt_infer_tensor_download_f32", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_tensor_download_bf16(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    uint16_t* out_bf16,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !out_bf16) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ttnn::Tensor t = tensor->tensor;
        if (t.memory_config() != dram_interleaved_cfg()) {
            t = ttnn::to_memory_config(t, dram_interleaved_cfg());
        }
        if (t.dtype() != tt_m::DataType::BFLOAT16) {
            t = ttnn::typecast(t, tt_m::DataType::BFLOAT16, dram_interleaved_cfg());
        }
        std::vector<bfloat16> hv = t.to_vector<bfloat16>();
        if (hv.size() != num_elems) {
            set_error("osai_tt_infer_tensor_download_bf16", "size mismatch");
            return OSAI_TT_INFER_ERR_INVALID_ARG;
        }
        std::memcpy(out_bf16, hv.data(), num_elems * sizeof(uint16_t));
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_tensor_download_bf16", e);
    } catch (...) {
        set_error("osai_tt_infer_tensor_download_bf16", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_tensor_download_u32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    uint32_t* out_u32,
    size_t num_elems
) {
    clear_error();
    if (!ctx || !ctx->device || !tensor || !tensor->initialized || !out_u32) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ttnn::Tensor t = tensor->tensor;
        if (t.memory_config() != dram_interleaved_cfg()) {
            t = ttnn::to_memory_config(t, dram_interleaved_cfg());
        }
        std::vector<uint32_t> hv = t.to_vector<uint32_t>();
        if (hv.size() < num_elems) {
            set_error("osai_tt_infer_tensor_download_u32", "size mismatch");
            return OSAI_TT_INFER_ERR_INVALID_ARG;
        }
        std::memcpy(out_u32, hv.data(), num_elems * sizeof(uint32_t));
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_tensor_download_u32", e);
    } catch (...) {
        set_error("osai_tt_infer_tensor_download_u32", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_tensor_shape(
    const OsaiTtInferTensor* tensor,
    uint32_t* out_shape,
    uint32_t max_rank,
    uint32_t* out_rank
) {
    if (!tensor || !tensor->initialized) return OSAI_TT_INFER_ERR_INVALID_ARG;
    uint32_t r = static_cast<uint32_t>(tensor->tensor.logical_shape().rank());
    if (out_rank) *out_rank = r;
    if (out_shape) {
        if (max_rank < r) return OSAI_TT_INFER_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < r; ++i) {
            out_shape[i] = tensor->tensor.logical_shape()[i];
        }
    }
    return OSAI_TT_INFER_OK;
}

int osai_tt_infer_tensor_dtype(const OsaiTtInferTensor* tensor) {
    if (!tensor || !tensor->initialized) return OSAI_TT_INFER_ERR_INVALID_ARG;
    return tensor->dtype;
}

int osai_tt_infer_tensor_is_dram_sharded(const OsaiTtInferTensor* tensor) {
    if (!tensor || !tensor->initialized) return 0;
    return tensor->dram_sharded ? 1 : 0;
}

uint64_t osai_tt_infer_tensor_num_bytes(const OsaiTtInferTensor* tensor) {
    if (!tensor || !tensor->initialized) return 0;
    const auto& ps = tensor->tensor.padded_shape();
    uint64_t elems = 1;
    for (uint32_t i = 0; i < ps.rank(); ++i) elems *= ps[i];
    if (tensor->is_row_major) {
        uint64_t bpe = (tensor->dtype == OSAI_TT_INFER_BF16) ? 2ull : 4ull;
        return elems * bpe;
    }
    uint64_t tiles = ceil_div(static_cast<size_t>(elems), 1024u);
    return tiles * bytes_per_tile_for_dtype(tensor->dtype);
}

void osai_tt_infer_tensor_destroy(OsaiTtInferTensor* tensor) {
    if (!tensor) return;
    try {
        delete tensor;
    } catch (...) {}
}

OsaiTtInferPosTensor* osai_tt_infer_pos_create(OsaiTtInferCtx* ctx, uint32_t batch_size, uint32_t init_pos) {
    clear_error();
    if (!ctx || !ctx->device || batch_size == 0) {
        set_error("osai_tt_infer_pos_create", "invalid arguments");
        return nullptr;
    }
    try {
        auto mem = dram_interleaved_cfg();
        std::vector<int32_t> i32_vals(batch_size, static_cast<int32_t>(init_pos));
        std::vector<uint32_t> u32_vals(batch_size, init_pos);
        tt_m::TensorSpec i32_spec(
            to_tt_shape({batch_size}),
            tt_m::TensorLayout(tt_m::DataType::INT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
        );
        tt_m::TensorSpec u32_spec(
            to_tt_shape({1u, batch_size}),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), mem)
        );
        auto out = std::make_unique<OsaiTtInferPosTensor>();
        out->batch_size = batch_size;
        out->pos_i32_rm = ttnn::Tensor::from_vector(std::move(i32_vals), i32_spec, ctx->device.get());
        out->pos_u32_rm = ttnn::Tensor::from_vector(std::move(u32_vals), u32_spec, ctx->device.get());
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_pos_create", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_pos_create", "unknown exception");
        return nullptr;
    }
}

int osai_tt_infer_set_pos_u32(OsaiTtInferCtx* ctx, OsaiTtInferPosTensor* pos_tensor, uint32_t pos_val) {
    clear_error();
    if (!ctx || !ctx->device || !pos_tensor) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        ctx->clear_step_caches();
        std::vector<int32_t> i32_vals(pos_tensor->batch_size, static_cast<int32_t>(pos_val));
        std::vector<uint32_t> u32_vals(pos_tensor->batch_size, pos_val);
        tt_m::TensorSpec i32_host_spec(
            to_tt_shape({pos_tensor->batch_size}),
            tt_m::TensorLayout(tt_m::DataType::INT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), tt_m::MemoryConfig{})
        );
        tt_m::TensorSpec u32_host_spec(
            to_tt_shape({1u, pos_tensor->batch_size}),
            tt_m::TensorLayout(tt_m::DataType::UINT32, tt_m::PageConfig(tt_m::Layout::ROW_MAJOR), tt_m::MemoryConfig{})
        );
        ttnn::Tensor hi = ttnn::Tensor::from_vector(std::move(i32_vals), i32_host_spec);
        ttnn::Tensor hu = ttnn::Tensor::from_vector(std::move(u32_vals), u32_host_spec);
        ttnn::copy_to_device(hi, pos_tensor->pos_i32_rm);
        ttnn::copy_to_device(hu, pos_tensor->pos_u32_rm);
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_set_pos_u32", e);
    } catch (...) {
        set_error("osai_tt_infer_set_pos_u32", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

void osai_tt_infer_pos_destroy(OsaiTtInferPosTensor* pos_tensor) {
    if (!pos_tensor) return;
    try {
        delete pos_tensor;
    } catch (...) {}
}

OsaiTtInferTensor* osai_tt_infer_kv_cache_alloc(
    OsaiTtInferCtx* ctx,
    uint32_t max_batch_tile,
    uint32_t n_kv_heads,
    uint32_t max_seq,
    uint32_t head_dim,
    int dtype
) {
    clear_error();
    if (!ctx || !ctx->device || max_batch_tile == 0 || n_kv_heads == 0 || max_seq == 0 || head_dim == 0) {
        set_error("osai_tt_infer_kv_cache_alloc", "invalid arguments");
        return nullptr;
    }
    if (dtype != OSAI_TT_INFER_BF16 && dtype != OSAI_TT_INFER_BFP8_B) {
        set_error("osai_tt_infer_kv_cache_alloc", "KV cache dtype must be BF16 or BFP8_B");
        return nullptr;
    }
    if ((head_dim % 32u) != 0u) {
        set_error("osai_tt_infer_kv_cache_alloc", "head_dim must be a multiple of 32");
        return nullptr;
    }
    try {
        bool ok = false;
        auto tt_dt = to_tt_dtype(dtype, &ok);
        uint32_t max_seq_pad = static_cast<uint32_t>(ceil_div(max_seq, 32u) * 32u);
        std::vector<uint32_t> shp = {max_batch_tile, n_kv_heads, max_seq_pad, head_dim};
        auto t = ttnn::zeros(to_tt_shape(shp), tt_dt, tt_m::Layout::TILE, *ctx->device, dram_interleaved_cfg());
        auto out = std::make_unique<OsaiTtInferTensor>();
        out->tensor = std::move(t);
        out->logical_shape = std::move(shp);
        out->dtype = dtype;
        out->is_row_major = false;
        out->initialized = true;
        return out.release();
    } catch (const std::exception& e) {
        map_exception("osai_tt_infer_kv_cache_alloc", e);
        return nullptr;
    } catch (...) {
        set_error("osai_tt_infer_kv_cache_alloc", "unknown exception");
        return nullptr;
    }
}

int osai_tt_infer_kv_cache_zero(OsaiTtInferCtx* ctx, OsaiTtInferTensor* cache) {
    clear_error();
    if (!ctx || !ctx->device || !cache || !cache->initialized) return OSAI_TT_INFER_ERR_INVALID_ARG;
    if (!ctx->traces.empty() || ctx->in_trace_capture) {
        set_error("osai_tt_infer_kv_cache_zero", "cannot reallocate KV cache while a Metal Trace is active");
        return OSAI_TT_INFER_ERR_TRACE;
    }
    try {
        bool ok = false;
        auto tt_dt = to_tt_dtype(cache->dtype, &ok);
        cache->tensor = ttnn::zeros(
            to_tt_shape(cache->logical_shape), tt_dt, tt_m::Layout::TILE, *ctx->device, dram_interleaved_cfg()
        );
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_kv_cache_zero", e);
    } catch (...) {
        set_error("osai_tt_infer_kv_cache_zero", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_rope_prepare(
    OsaiTtInferCtx* ctx,
    uint32_t max_seq,
    uint32_t head_dim,
    float rope_theta
) {
    clear_error();
    if (!ctx || !ctx->device || max_seq == 0 || head_dim == 0 || (head_dim % 32u) != 0u ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        (void)get_or_build_rope(ctx, max_seq, head_dim, rope_theta);
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_rope_prepare", e);
    } catch (...) {
        set_error("osai_tt_infer_rope_prepare", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_prefill_attn(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* q,
    const OsaiTtInferTensor* k,
    const OsaiTtInferTensor* v,
    OsaiTtInferTensor* k_cache,
    OsaiTtInferTensor* v_cache,
    OsaiTtInferTensor* o_out,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    float rope_theta
) {
    clear_error();
    if (!ctx || !ctx->device || !q || !k || !v || !k_cache || !v_cache || !o_out ||
        !q->initialized || !k->initialized || !v->initialized || !k_cache->initialized || !v_cache->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    if (n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0 || seq_len == 0 || head_dim == 0 ||
        (head_dim % 32u) != 0 || !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        const auto mem = dram_interleaved_cfg();
        const uint32_t q_dim = n_heads * head_dim;
        const uint32_t kv_dim = n_kv_heads * head_dim;
        const uint32_t groups = n_heads / n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        ttnn::Tensor q_bf16 = (q->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q->tensor : ttnn::typecast(q->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k->tensor : ttnn::typecast(k->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v->tensor : ttnn::typecast(v->tensor, tt_m::DataType::BFLOAT16, mem);

        // Reshape [1, 1, T, H*Dh] -> [1, T, H, Dh] -> transpose(1,2) -> [1, H, T, Dh]
        ttnn::Tensor q4 = ttnn::transpose(ttnn::reshape(q_bf16, tt_m::Shape({1u, seq_len, n_heads, head_dim}), mem), 1, 2, mem);
        ttnn::Tensor k4 = ttnn::transpose(ttnn::reshape(k_bf16, tt_m::Shape({1u, seq_len, n_kv_heads, head_dim}), mem), 1, 2, mem);
        ttnn::Tensor v4 = ttnn::transpose(ttnn::reshape(v_bf16, tt_m::Shape({1u, seq_len, n_kv_heads, head_dim}), mem), 1, 2, mem);

        // Slice precomputed RoPE cos/sin [1, 1, 0..seq_len, Dh] and apply exact half-split RoPE
        const auto& rope = get_or_build_rope(ctx, seq_len, head_dim, rope_theta);
        ttsl::SmallVector<uint32_t> begins = {0u, 0u, 0u, 0u};
        ttsl::SmallVector<uint32_t> ends = {1u, 1u, seq_len, head_dim};
        ttsl::SmallVector<uint32_t> steps = {1u, 1u, 1u, 1u};
        ttnn::Tensor cos_s = ttnn::slice(rope.cos_tile, begins, ends, steps, mem);
        ttnn::Tensor sin_s = ttnn::slice(rope.sin_tile, begins, ends, steps, mem);

        ttnn::Tensor q_rot = apply_rope_half_split(q4, cos_s, sin_s, mem);
        ttnn::Tensor k_rot = apply_rope_half_split(k4, cos_s, sin_s, mem);

        // Populate KV cache [1, Hkv, max_seq_pad, Dh] at [0..seq_len-1]
        auto cache_dt = k_cache->tensor.dtype();
        ttnn::Tensor k_for_cache = (k_rot.dtype() == cache_dt) ? k_rot : ttnn::typecast(k_rot, cache_dt, mem);
        ttnn::Tensor v_for_cache = (v4.dtype() == cache_dt) ? v4 : ttnn::typecast(v4, cache_dt, mem);
        ttnn::fill_cache_for_user_(k_cache->tensor, k_for_cache, /*batch_index=*/0u, /*update_idx=*/0u);
        ttnn::fill_cache_for_user_(v_cache->tensor, v_for_cache, /*batch_index=*/0u, /*update_idx=*/0u);

        // Run causal GQA SDPA (expand KV heads for groups > 1 to match verified Blackhole path)
        ttnn::Tensor k_exp = (groups > 1u) ? ttnn::repeat_interleave(k_rot, groups, 1, mem) : k_rot;
        ttnn::Tensor v_exp = (groups > 1u) ? ttnn::repeat_interleave(v4, groups, 1, mem) : v4;

        auto cfg = make_compute_cfg(OSAI_TT_INFER_HIFI2, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
        ttnn::Tensor o4 = ttnn::transformer::scaled_dot_product_attention(
            q_rot,
            k_exp,
            v_exp,
            /*attn_mask=*/std::nullopt,
            /*is_causal=*/true,
            scale,
            /*sliding_window_size=*/std::nullopt,
            mem,
            /*program_config=*/std::nullopt,
            cfg
        );
        ttnn::Tensor o_flat = ttnn::reshape(ttnn::transpose(o4, 1, 2, mem), tt_m::Shape({1u, 1u, seq_len, q_dim}), mem);

        o_out->tensor = std::move(o_flat);
        o_out->logical_shape = {1u, 1u, seq_len, q_dim};
        o_out->dtype = OSAI_TT_INFER_BF16;
        o_out->dram_sharded = false;
        o_out->is_row_major = false;
        o_out->initialized = true;
        (void)kv_dim;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_prefill_attn", e);
    } catch (...) {
        set_error("osai_tt_infer_prefill_attn", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_decode_attn(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* q_step,
    const OsaiTtInferTensor* k_step,
    const OsaiTtInferTensor* v_step,
    OsaiTtInferTensor* k_cache,
    OsaiTtInferTensor* v_cache,
    OsaiTtInferTensor* o_out,
    const OsaiTtInferPosTensor* pos_tensor,
    uint32_t pos_scalar,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float rope_theta
) {
    clear_error();
    if (!ctx || !ctx->device || !q_step || !k_step || !v_step || !k_cache || !v_cache || !o_out ||
        !q_step->initialized || !k_step->initialized || !v_step->initialized ||
        !k_cache->initialized || !v_cache->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    if (n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0 || head_dim == 0 ||
        (head_dim % 32u) != 0 || !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        const auto mem = dram_interleaved_cfg();
        const uint32_t q_dim = n_heads * head_dim;
        const uint32_t max_seq_pad = k_cache->tensor.padded_shape()[2];
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        if (!pos_tensor && pos_scalar >= max_seq_pad) {
            set_error("osai_tt_infer_decode_attn", "pos_scalar >= cache max_seq");
            return OSAI_TT_INFER_ERR_INVALID_ARG;
        }

        ttnn::Tensor q_bf16 = (q_step->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? q_step->tensor : ttnn::typecast(q_step->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor k_bf16 = (k_step->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? k_step->tensor : ttnn::typecast(k_step->tensor, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor v_bf16 = (v_step->tensor.dtype() == tt_m::DataType::BFLOAT16)
                                  ? v_step->tensor : ttnn::typecast(v_step->tensor, tt_m::DataType::BFLOAT16, mem);

        // Reshape [1, 1, 1, H*Dh] -> [1, 1, H, Dh] and [1, 1, Hkv, Dh]
        ttnn::Tensor q4 = ttnn::reshape(q_bf16, tt_m::Shape({1u, 1u, n_heads, head_dim}), mem);
        ttnn::Tensor k4 = ttnn::reshape(k_bf16, tt_m::Shape({1u, 1u, n_kv_heads, head_dim}), mem);
        ttnn::Tensor v4 = ttnn::reshape(v_bf16, tt_m::Shape({1u, 1u, n_kv_heads, head_dim}), mem);

        // On-device RoPE lookup (cached across all layers within one decode step; trace-safe!)
        const auto& rope = get_or_build_rope(ctx, max_seq_pad, head_dim, rope_theta);
        uint32_t theta_bits = 0;
        std::memcpy(&theta_bits, &rope_theta, sizeof(theta_bits));
        ttnn::Tensor cos_row;
        ttnn::Tensor sin_row;
        if (pos_tensor != nullptr) {
            if (ctx->cached_decode_cos.has_value() && ctx->cached_decode_sin.has_value() &&
                ctx->cached_rope_head_dim == head_dim &&
                ctx->cached_rope_theta_bits == theta_bits &&
                ctx->cached_rope_pos_ptr == static_cast<const void*>(pos_tensor)) {
                cos_row = ctx->cached_decode_cos.value();
                sin_row = ctx->cached_decode_sin.value();
            } else {
                ttnn::Tensor c3 = ttnn::embedding(
                    pos_tensor->pos_u32_rm, rope.cos_rm, std::nullopt, tt_m::Layout::TILE,
                    ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, mem
                );
                ttnn::Tensor s3 = ttnn::embedding(
                    pos_tensor->pos_u32_rm, rope.sin_rm, std::nullopt, tt_m::Layout::TILE,
                    ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, mem
                );
                cos_row = ttnn::reshape(c3, tt_m::Shape({1u, 1u, 1u, head_dim}), mem);
                sin_row = ttnn::reshape(s3, tt_m::Shape({1u, 1u, 1u, head_dim}), mem);
                ctx->cached_decode_cos = cos_row;
                ctx->cached_decode_sin = sin_row;
                ctx->cached_rope_head_dim = head_dim;
                ctx->cached_rope_theta_bits = theta_bits;
                ctx->cached_rope_pos_ptr = static_cast<const void*>(pos_tensor);
            }
        } else {
            ttsl::SmallVector<uint32_t> begins = {0u, 0u, pos_scalar, 0u};
            ttsl::SmallVector<uint32_t> ends = {1u, 1u, pos_scalar + 1u, head_dim};
            ttsl::SmallVector<uint32_t> steps = {1u, 1u, 1u, 1u};
            cos_row = ttnn::slice(rope.cos_tile, begins, ends, steps, mem);
            sin_row = ttnn::slice(rope.sin_tile, begins, ends, steps, mem);
        }

        ttnn::Tensor q_rot = apply_rope_half_split(q4, cos_row, sin_row, mem);
        ttnn::Tensor k_rot = apply_rope_half_split(k4, cos_row, sin_row, mem);

        // Update K_cache / V_cache in-place in parallel via fused single-launch kernel on disjoint cores!
        auto update_cfg = make_compute_cfg(OSAI_TT_INFER_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        tt_m::CoreRangeSet k_core(tt_m::CoreRange(tt_m::CoreCoord(0, 0), tt_m::CoreCoord(0, 0)));
        tt_m::CoreRangeSet v_core(tt_m::CoreRange(tt_m::CoreCoord(1, 0), tt_m::CoreCoord(1, 0)));
        tt_m::ShardSpec k_shard(k_core, {32u, head_dim}, tt_m::ShardOrientation::ROW_MAJOR);
        tt_m::ShardSpec v_shard(v_core, {32u, head_dim}, tt_m::ShardOrientation::ROW_MAJOR);
        tt_m::MemoryConfig k_hs_mem(tt_m::TensorMemoryLayout::HEIGHT_SHARDED, tt_m::BufferType::L1, k_shard);
        tt_m::MemoryConfig v_hs_mem(tt_m::TensorMemoryLayout::HEIGHT_SHARDED, tt_m::BufferType::L1, v_shard);

        ttnn::Tensor k_hs = ttnn::to_memory_config(k_rot, k_hs_mem);
        ttnn::Tensor v_hs = ttnn::to_memory_config(v4, v_hs_mem);

        if (pos_tensor != nullptr) {
            ttnn::experimental::paged_fused_update_cache(
                k_cache->tensor, k_hs,
                v_cache->tensor, v_hs,
                {}, pos_tensor->pos_i32_rm,
                /*share_cache=*/false, /*page_table=*/std::nullopt, /*batch_offset=*/0u,
                update_cfg, /*mesh_coords=*/std::nullopt
            );
        } else {
            std::vector<uint32_t> idxs = {pos_scalar};
            ttnn::experimental::paged_fused_update_cache(
                k_cache->tensor, k_hs,
                v_cache->tensor, v_hs,
                idxs, std::nullopt,
                /*share_cache=*/false, /*page_table=*/std::nullopt, /*batch_offset=*/0u,
                update_cfg, /*mesh_coords=*/std::nullopt
            );
        }

        // Run causal GQA scaled_dot_product_attention_decode
        auto grid = ctx->device->compute_with_storage_grid_size();
        uint32_t k_chunk = largest_pow2_divisor_capped(max_seq_pad, 128u);
        if (k_chunk < 32u) k_chunk = 32u;
        ttnn::operations::transformer::SDPAProgramConfig sdpa_cfg{};
        sdpa_cfg.compute_with_storage_grid_size = grid;
        sdpa_cfg.q_chunk_size = 32u;
        sdpa_cfg.k_chunk_size = k_chunk;
        sdpa_cfg.exp_approx_mode = false;

        auto sdpa_compute_cfg = make_compute_cfg(OSAI_TT_INFER_HIFI2, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

        std::vector<uint32_t> cur_pos_vec;
        std::optional<const ttnn::Tensor> cur_pos_opt = std::nullopt;
        if (pos_tensor != nullptr) {
            cur_pos_opt.emplace(pos_tensor->pos_i32_rm);
        } else {
            cur_pos_vec.push_back(pos_scalar);
        }

        ttnn::Tensor o_dec = ttnn::transformer::scaled_dot_product_attention_decode(
            q_rot,
            k_cache->tensor,
            v_cache->tensor,
            /*is_causal=*/true,
            /*attn_mask=*/std::nullopt,
            cur_pos_vec,
            cur_pos_opt,
            /*attention_sink=*/std::nullopt,
            scale,
            /*sliding_window_size=*/std::nullopt,
            mem,
            sdpa_cfg,
            sdpa_compute_cfg
        );
        ttnn::Tensor o_flat = ttnn::reshape(o_dec, tt_m::Shape({1u, 1u, 1u, q_dim}), mem);

        o_out->tensor = std::move(o_flat);
        o_out->logical_shape = {1u, 1u, 1u, q_dim};
        o_out->dtype = OSAI_TT_INFER_BF16;
        o_out->dram_sharded = false;
        o_out->is_row_major = false;
        o_out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_decode_attn", e);
    } catch (...) {
        set_error("osai_tt_infer_decode_attn", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_linear(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    const OsaiTtInferTensor* w_transposed,
    OsaiTtInferTensor* out,
    int math_fidelity
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w_transposed || !out || !x->initialized || !w_transposed->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        // Fast single-token DRAM WIDTH_SHARDED decode matmul path
        if (w_transposed->dram_sharded) {
            ttnn::Tensor ds_out;
            std::string ds_err;
            if (try_dram_sharded_linear(ctx, x->tensor, w_transposed, math_fidelity, &ds_out, &ds_err)) {
                out->tensor = std::move(ds_out);
                out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
                out->dtype = OSAI_TT_INFER_BF16;
                out->dram_sharded = false;
                out->is_row_major = false;
                out->initialized = true;
                ctx->dram_sharded_calls++;
                if (ctx->in_trace_capture) {
                    ctx->trace_sharded_calls[ctx->active_trace_id]++;
                }
                return OSAI_TT_INFER_OK;
            }
            if (!ctx->logged_dram_fallback && ds_err != "m_tiles != 1") {
                std::fprintf(
                    stderr,
                    "[osai_tt_infer] INFO: DRAM-sharded decode matmul fell back to interleaved (%s)\n",
                    ds_err.c_str()
                );
                ctx->logged_dram_fallback = true;
            }
        }

        // Standard interleaved matmul (prefill or fallback)
        bool ok = false;
        auto mf = to_tt_fidelity(math_fidelity, &ok);
        if (!ok) mf = tt_m::MathFidelity::HiFi2;
        const bool fp32_acc = (mf != tt_m::MathFidelity::LoFi);
        const bool approx = (mf == tt_m::MathFidelity::LoFi);
        auto cfg = make_compute_cfg(math_fidelity, fp32_acc, approx, /*packer_l1_acc=*/true);

        const auto mem = dram_interleaved_cfg();
        ttnn::Tensor w_use = w_transposed->dram_sharded
                                 ? ttnn::to_memory_config(w_transposed->tensor, mem)
                                 : w_transposed->tensor;
        ttnn::Tensor res = ttnn::matmul(
            x->tensor,
            w_use,
            /*transpose_a=*/false,
            /*transpose_b=*/false,
            mem,
            tt_m::DataType::BFLOAT16,
            /*program_config=*/std::nullopt,
            /*activation=*/std::nullopt,
            cfg
        );
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        ctx->interleaved_calls++;
        if (ctx->in_trace_capture) {
            ctx->trace_interleaved_calls[ctx->active_trace_id]++;
        }
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_linear", e);
    } catch (...) {
        set_error("osai_tt_infer_linear", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_rmsnorm(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    const OsaiTtInferTensor* w,
    OsaiTtInferTensor* out,
    float eps
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !w || !out || !x->initialized || !w->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto cfg = make_compute_cfg(OSAI_TT_INFER_HIFI4, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/false);
        ttnn::Tensor res = ttnn::rms_norm(
            x->tensor,
            eps,
            w->tensor,
            /*bias=*/std::nullopt,
            /*residual_input_tensor=*/std::nullopt,
            dram_interleaved_cfg(),
            /*program_config=*/std::nullopt,
            cfg
        );
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_rmsnorm", e);
    } catch (...) {
        set_error("osai_tt_infer_rmsnorm", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_add_inplace(
    OsaiTtInferCtx* ctx,
    OsaiTtInferTensor* dst,
    const OsaiTtInferTensor* src
) {
    clear_error();
    if (!ctx || !ctx->device || !dst || !src || !dst->initialized || !src->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto mem = dram_interleaved_cfg();
        ttnn::Tensor res = ttnn::add(dst->tensor, src->tensor, std::nullopt, mem, dst->tensor);
        dst->tensor = std::move(res);
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_add_inplace", e);
    } catch (...) {
        set_error("osai_tt_infer_add_inplace", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_add(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* a,
    const OsaiTtInferTensor* b,
    OsaiTtInferTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !a || !b || !out || !a->initialized || !b->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto mem = dram_interleaved_cfg();
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(a->tensor, out)
                                                  ? std::optional<ttnn::Tensor>(out->tensor)
                                                  : std::nullopt;
        ttnn::Tensor res = ttnn::add(a->tensor, b->tensor, std::nullopt, mem, opt_out);
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_add", e);
    } catch (...) {
        set_error("osai_tt_infer_add", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_swiglu(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* gate,
    const OsaiTtInferTensor* up,
    OsaiTtInferTensor* out,
    int use_softcap
) {
    clear_error();
    if (!ctx || !ctx->device || !gate || !up || !out || !gate->initialized || !up->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto mem = dram_interleaved_cfg();
        std::optional<ttnn::Tensor> opt_out = can_reuse_output(gate->tensor, out)
                                                  ? std::optional<ttnn::Tensor>(out->tensor)
                                                  : std::nullopt;
        ttnn::Tensor res;
        if (use_softcap != 0) {
            // Model-1 SoftSwiGLU: (4 * tanh(gate/4)) * sigmoid(gate) * (25 * tanh(up/25))
            ttnn::Tensor gc = ttnn::softcap(gate->tensor, 4.0f, mem);
            ttnn::Tensor sig = ttnn::sigmoid(
                gate->tensor,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                mem
            );
            ttnn::Tensor uc = ttnn::softcap(up->tensor, 25.0f, mem);
            ttnn::Tensor g_act = ttnn::multiply(gc, sig, std::nullopt, mem);
            res = ttnn::multiply(g_act, uc, std::nullopt, mem, opt_out);
        } else {
            ttnn::Tensor s = ttnn::silu(gate->tensor, mem);
            res = ttnn::multiply(s, up->tensor, std::nullopt, mem, opt_out);
        }
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_swiglu", e);
    } catch (...) {
        set_error("osai_tt_infer_swiglu", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_softcap(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    OsaiTtInferTensor* out,
    float cap
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !out || !x->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto mem = dram_interleaved_cfg();
        ttnn::Tensor res;
        if (cap > 0.0f) {
            std::optional<ttnn::Tensor> opt_out = can_reuse_output(x->tensor, out)
                                                      ? std::optional<ttnn::Tensor>(out->tensor)
                                                      : std::nullopt;
            res = ttnn::softcap(x->tensor, cap, mem, opt_out);
        } else {
            res = x->tensor;
        }
        out->tensor = std::move(res);
        out->logical_shape.assign(out->tensor.logical_shape().cbegin(), out->tensor.logical_shape().cend());
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_softcap", e);
    } catch (...) {
        set_error("osai_tt_infer_softcap", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_embed_lookup(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* embed_rm,
    const OsaiTtInferTensor* token_ids_rm,
    OsaiTtInferTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !embed_rm || !token_ids_rm || !out ||
        !embed_rm->initialized || !token_ids_rm->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_step_caches();
        auto mem = dram_interleaved_cfg();
        ttnn::Tensor emb = ttnn::embedding(
            token_ids_rm->tensor,
            embed_rm->tensor,
            std::nullopt,
            tt_m::Layout::TILE,
            ttnn::prim::EmbeddingsType::GENERIC,
            tt_m::DataType::BFLOAT16,
            mem
        );
        // [1, T, D] -> [1, 1, T, D]
        const auto& s = emb.logical_shape();
        uint32_t t_len = s[s.rank() - 2];
        uint32_t d_model = s[s.rank() - 1];
        ttnn::Tensor emb4 = ttnn::reshape(emb, tt_m::Shape({1u, 1u, t_len, d_model}), mem);
        out->tensor = std::move(emb4);
        out->logical_shape = {1u, 1u, t_len, d_model};
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_embed_lookup", e);
    } catch (...) {
        set_error("osai_tt_infer_embed_lookup", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_slice_last_row(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    uint32_t seq_len,
    uint32_t dim,
    OsaiTtInferTensor* out
) {
    clear_error();
    if (!ctx || !ctx->device || !x || !out || !x->initialized || seq_len == 0 || dim == 0) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        ctx->clear_in0_cache();
        auto mem = dram_interleaved_cfg();
        ttsl::SmallVector<uint32_t> begins = {0u, 0u, seq_len - 1u, 0u};
        ttsl::SmallVector<uint32_t> ends = {1u, 1u, seq_len, dim};
        ttsl::SmallVector<uint32_t> steps = {1u, 1u, 1u, 1u};
        ttnn::Tensor sliced = ttnn::slice(x->tensor, begins, ends, steps, mem);
        out->tensor = std::move(sliced);
        out->logical_shape = {1u, 1u, 1u, dim};
        out->dtype = OSAI_TT_INFER_BF16;
        out->dram_sharded = false;
        out->is_row_major = false;
        out->initialized = true;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_slice_last_row", e);
    } catch (...) {
        set_error("osai_tt_infer_slice_last_row", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_argmax_u32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* logits,
    OsaiTtInferTensor* out_tok_rm,
    uint32_t* out_host_u32
) {
    clear_error();
    if (!ctx || !ctx->device || !logits || !logits->initialized) {
        return OSAI_TT_INFER_ERR_INVALID_ARG;
    }
    try {
        auto mem = dram_interleaved_cfg();
        const auto& s = logits->tensor.logical_shape();
        uint32_t vocab = s[s.rank() - 1];
        // Convert [1, 1, 1, V] TILE -> [1, V] ROW_MAJOR for fast multi-core last-dim argmax
        ttnn::Tensor l_rm = ttnn::to_layout(logits->tensor, tt_m::Layout::ROW_MAJOR, tt_m::DataType::BFLOAT16, mem);
        ttnn::Tensor l_2d = ttnn::reshape(l_rm, tt_m::Shape({1u, vocab}), mem);

        std::optional<ttnn::Tensor> opt_out = std::nullopt;
        uint64_t prev_tok_addr = 0;
        if (out_tok_rm && out_tok_rm->initialized && out_tok_rm->dtype == OSAI_TT_INFER_UINT32 &&
            out_tok_rm->is_row_major && out_tok_rm->tensor.logical_shape().volume() == 1u) {
            opt_out = out_tok_rm->tensor;
            if (out_tok_rm->tensor.is_allocated()) {
                prev_tok_addr = static_cast<uint64_t>(out_tok_rm->tensor.buffer()->address());
            }
        }
        ttnn::Tensor idx = ttnn::argmax(
            l_2d,
            /*dim=*/-1,
            /*keepdim=*/true,
            /*sub_core_grids=*/std::nullopt,
            mem,
            opt_out
        );
        if (out_tok_rm) {
            uint64_t new_addr = idx.is_allocated() ? static_cast<uint64_t>(idx.buffer()->address()) : 0ull;
            if (prev_tok_addr != 0 && new_addr != prev_tok_addr && ctx->in_trace_capture) {
                std::fprintf(
                    stderr,
                    "[osai_tt_infer] WARN: argmax_u32 output buffer moved during trace capture (0x%llx -> 0x%llx)\n",
                    static_cast<unsigned long long>(prev_tok_addr),
                    static_cast<unsigned long long>(new_addr)
                );
            }
            out_tok_rm->tensor = idx;
            out_tok_rm->logical_shape.assign(idx.logical_shape().cbegin(), idx.logical_shape().cend());
            out_tok_rm->dtype = OSAI_TT_INFER_UINT32;
            out_tok_rm->is_row_major = true;
            out_tok_rm->initialized = true;
        }
        if (out_host_u32) {
            std::vector<uint32_t> hv = idx.to_vector<uint32_t>();
            if (hv.empty()) {
                set_error("osai_tt_infer_argmax_u32", "empty argmax result");
                return OSAI_TT_INFER_ERR_RUNTIME;
            }
            *out_host_u32 = hv[0];
        }
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_argmax_u32", e);
    } catch (...) {
        set_error("osai_tt_infer_argmax_u32", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_trace_begin(OsaiTtInferCtx* ctx, uint32_t* out_trace_id) {
    clear_error();
    if (!ctx || !ctx->device || !out_trace_id) return OSAI_TT_INFER_ERR_INVALID_ARG;
    if (ctx->in_trace_capture) {
        set_error("osai_tt_infer_trace_begin", "trace capture already active");
        return OSAI_TT_INFER_ERR_TRACE;
    }
    try {
        ctx->clear_step_caches();
        auto& cq = ctx->device->mesh_command_queue();
        tt_d::Finish(cq);
        tt_d::MeshTraceId tid = ctx->device->begin_mesh_trace(cq);
        uint32_t tid_u32 = *tid;
        ctx->traces.insert_or_assign(tid_u32, tid);
        ctx->trace_sharded_calls[tid_u32] = 0;
        ctx->trace_interleaved_calls[tid_u32] = 0;
        ctx->in_trace_capture = true;
        ctx->active_trace_id = tid_u32;
        *out_trace_id = tid_u32;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_trace_begin", e);
    } catch (...) {
        set_error("osai_tt_infer_trace_begin", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_trace_end(OsaiTtInferCtx* ctx, uint32_t trace_id) {
    clear_error();
    if (!ctx || !ctx->device) return OSAI_TT_INFER_ERR_INVALID_ARG;
    if (!ctx->in_trace_capture || ctx->active_trace_id != trace_id) {
        set_error("osai_tt_infer_trace_end", "trace_id is not currently being captured");
        return OSAI_TT_INFER_ERR_TRACE;
    }
    try {
        ctx->clear_step_caches();
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) return OSAI_TT_INFER_ERR_TRACE;
        auto& cq = ctx->device->mesh_command_queue();
        ctx->device->end_mesh_trace(cq, it->second);
        ctx->in_trace_capture = false;
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        ctx->in_trace_capture = false;
        return map_exception("osai_tt_infer_trace_end", e);
    } catch (...) {
        ctx->in_trace_capture = false;
        set_error("osai_tt_infer_trace_end", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_trace_replay(OsaiTtInferCtx* ctx, uint32_t trace_id, int blocking) {
    clear_error();
    if (!ctx || !ctx->device) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        ctx->clear_step_caches();
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) {
            set_error("osai_tt_infer_trace_replay", "unknown trace_id");
            return OSAI_TT_INFER_ERR_TRACE;
        }
        auto& cq = ctx->device->mesh_command_queue();
        ctx->device->replay_mesh_trace(cq, it->second, blocking != 0);
        if (auto sc = ctx->trace_sharded_calls.find(trace_id); sc != ctx->trace_sharded_calls.end()) {
            ctx->dram_sharded_calls += sc->second;
        }
        if (auto ic = ctx->trace_interleaved_calls.find(trace_id); ic != ctx->trace_interleaved_calls.end()) {
            ctx->interleaved_calls += ic->second;
        }
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_trace_replay", e);
    } catch (...) {
        set_error("osai_tt_infer_trace_replay", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

int osai_tt_infer_trace_release(OsaiTtInferCtx* ctx, uint32_t trace_id) {
    clear_error();
    if (!ctx || !ctx->device) return OSAI_TT_INFER_ERR_INVALID_ARG;
    try {
        auto it = ctx->traces.find(trace_id);
        if (it == ctx->traces.end()) return OSAI_TT_INFER_ERR_TRACE;
        ctx->device->release_mesh_trace(it->second);
        ctx->traces.erase(it);
        ctx->trace_sharded_calls.erase(trace_id);
        ctx->trace_interleaved_calls.erase(trace_id);
        return OSAI_TT_INFER_OK;
    } catch (const std::exception& e) {
        return map_exception("osai_tt_infer_trace_release", e);
    } catch (...) {
        set_error("osai_tt_infer_trace_release", "unknown exception");
        return OSAI_TT_INFER_ERR_UNKNOWN;
    }
}

void osai_tt_infer_reset_stats(OsaiTtInferCtx* ctx) {
    if (!ctx) return;
    ctx->dram_sharded_calls = 0;
    ctx->interleaved_calls = 0;
}

void osai_tt_infer_get_stats(
    const OsaiTtInferCtx* ctx,
    uint64_t* out_dram_sharded_calls,
    uint64_t* out_interleaved_calls
) {
    if (!ctx) return;
    if (out_dram_sharded_calls) *out_dram_sharded_calls = ctx->dram_sharded_calls;
    if (out_interleaved_calls) *out_interleaved_calls = ctx->interleaved_calls;
}

}  // extern "C"
