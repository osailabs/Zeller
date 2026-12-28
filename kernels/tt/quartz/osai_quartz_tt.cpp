// Standalone zero-Python Tenstorrent Blackhole (p150a) C++20 tt-metalium / ttnn HAL
// for Project Quartz v0.2.
//
// Strictly self-contained: zero imports from osai_tt.h / osai_tt.cpp / Zig modules.
// Implements the frozen C ABI contract in osai_quartz_tt.h verbatim with zero C++
// exceptions escaping extern "C" entrypoints and zero libpython linkage.

#include "osai_quartz_tt.h"

#include <dlfcn.h>
#include <sys/stat.h>
#if defined(__x86_64__) && (defined(__AVX2__) || defined(__FMA__))
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Persistent worker pool with atomic dynamic work-stealing (handles hybrid P/E/LP-E CPUs)
// and async submission so CPU LTM overlaps Blackhole Tensix execution on the calling thread.
class PersistentPool {
public:
    explicit PersistentPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ <= 1) return;
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t - 1); });
        }
    }
    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    int size() const { return n_threads_; }
    int num_workers() const { return static_cast<int>(workers_.size()); }

    template <typename Fn>
    void run(int count, Fn&& fn) {
        run_dynamic(count, 1, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void run_dynamic(int count, int grain, Fn&& fn) {
        if (count <= 0) return;
        if (n_threads_ <= 1 || count <= grain) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::atomic<int> next_idx{0};
        const int g = std::max(1, grain);
        auto worker_fn = [&](int /*wid*/) {
            for (;;) {
                const int lo = next_idx.fetch_add(g, std::memory_order_relaxed);
                if (lo >= count) break;
                const int hi = std::min(count, lo + g);
                for (int i = lo; i < hi; ++i) fn(i);
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_fn_ = &worker_fn;
            job_call_ = [](void* p, int wid) { (*static_cast<decltype(worker_fn)*>(p))(wid); };
            active_ = static_cast<int>(workers_.size());
            ++gen_;
        }
        cv_.notify_all();
        worker_fn(-1);
        wait_async();
    }

    // Launch fn(worker_id, num_workers) on background workers ONLY; caller stays free!
    // Caller MUST keep fn alive and call wait_async() before reusing pool or freeing fn state.
    template <typename Fn>
    bool submit_workers_async(Fn* fn_ptr) {
        const int nw = static_cast<int>(workers_.size());
        if (nw <= 0) {
            (*fn_ptr)(0, 1);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_fn_ = fn_ptr;
            job_call_ = [](void* p, int wid) { (*static_cast<Fn*>(p))(wid, 0); };
            active_ = nw;
            ++gen_;
        }
        cv_.notify_all();
        return true;
    }

    void wait_async() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return active_ == 0; });
        job_fn_ = nullptr;
        job_call_ = nullptr;
    }

private:
    void worker_loop(int wid) {
        uint64_t seen = 0;
        for (;;) {
            void* fn_ptr = nullptr;
            void (*call_ptr)(void*, int) = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                fn_ptr = job_fn_;
                call_ptr = job_call_;
            }
            if (call_ptr) call_ptr(fn_ptr, wid);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_ == 0) done_cv_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool stop_ = false;
    void* job_fn_ = nullptr;
    void (*job_call_)(void*, int) = nullptr;
};

struct AsyncPoolGuard {
    PersistentPool* pool = nullptr;
    bool active = false;
    AsyncPoolGuard() = default;
    AsyncPoolGuard(PersistentPool* p, bool a) : pool(p), active(a) {}
    AsyncPoolGuard(const AsyncPoolGuard&) = delete;
    AsyncPoolGuard& operator=(const AsyncPoolGuard&) = delete;
    void wait() {
        if (active && pool) {
            pool->wait_async();
            active = false;
        }
    }
    ~AsyncPoolGuard() { wait(); }
};

PersistentPool& get_pool() {
    static PersistentPool pool([]() {
        if (const char* env = std::getenv("OSAI_QUARTZ_TT_CPU_THREADS"); env && env[0] != '\0') {
            int n = std::atoi(env);
            if (n >= 1 && n <= 64) return n;
        }
        unsigned hw = std::thread::hardware_concurrency();
        return hw > 0u ? static_cast<int>(std::min<unsigned>(hw, 24u)) : 1;
    }());
    return pool;
}

template <typename Fn>
void parallel_for_range(int count, int min_parallel, Fn&& fn) {
    if (count < min_parallel) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    get_pool().run(count, std::forward<Fn>(fn));
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/tensor/spec/layout/layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/gather/gather.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/scatter/scatter.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/embedding_backward/embedding_backward.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/reduction/topk/topk.hpp>

namespace tt_m = tt::tt_metal;
namespace tt_d = tt::tt_metal::distributed;

namespace {

constexpr int kMaxEchoScales = 16;
constexpr int kMaxLtmTopM = 16;
constexpr int kMaxKMax = 32;
constexpr uint32_t kTile = 32u;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kNegInf = -1.0e9f;
constexpr size_t kDefaultL1SmallBytes = 0u;
constexpr size_t kDefaultTraceRegionBytes = 64u * 1024u * 1024u;
constexpr uint64_t kMaxSavedLogitsBytes = 4ull * 1024ull * 1024ull * 1024ull;

enum class LtmMode {
    Device,
    Hybrid,
    Cpu,
};

thread_local std::string g_last_error;

void set_error(const char* fn, const std::string& msg) {
    g_last_error = std::string(fn) + ": " + msg;
    std::fprintf(stderr, "[osai_quartz_tt] %s\n", g_last_error.c_str());
}

void clear_error() {
    g_last_error.clear();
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

inline uint32_t pad32(uint32_t x) {
    return ((x + 31u) / 32u) * 32u;
}

inline int pad32_i(int x) {
    return ((x + 31) / 32) * 32;
}

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

inline double sigmoid_f64(double x) {
    if (x >= 0.0) {
        double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = std::exp(x);
    return e / (1.0 + e);
}

inline float clock_phase_val(int idx, int d_phase, int k, int k_max) {
    float tau = static_cast<float>(k) / static_cast<float>(k_max);
    if (tau > 1.0f) tau = 1.0f;
    if (d_phase == 2) {
        return (idx == 0) ? std::sin(kPi * tau) : std::cos(kPi * tau);
    }
    if (idx == 0) return tau;
    const int p = (idx - 1) >> 1;
    const float freq = 2.0f * kPi * static_cast<float>(1u << p);
    return ((idx - 1) & 1) == 0 ? std::sin(freq * tau) : std::cos(freq * tau);
}

inline bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline tt_m::MemoryConfig dram_mem() {
    return tt_m::MemoryConfig(tt_m::TensorMemoryLayout::INTERLEAVED, tt_m::BufferType::DRAM);
}

inline tt_m::DataType gemm_dtype_from_prec(int prec) {
    switch (prec) {
        case OSAI_QUARTZ_TT_PREC_BFP8: return tt_m::DataType::BFLOAT8_B;
        case OSAI_QUARTZ_TT_PREC_BFP4: return tt_m::DataType::BFLOAT4_B;
        default:                       return tt_m::DataType::BFLOAT16;
    }
}

inline tt_m::MathFidelity math_fidelity_from_cfg(int fid) {
    switch (fid) {
        case OSAI_QUARTZ_TT_FID_LOFI:  return tt_m::MathFidelity::LoFi;
        case OSAI_QUARTZ_TT_FID_HIFI2: return tt_m::MathFidelity::HiFi2;
        case OSAI_QUARTZ_TT_FID_HIFI3: return tt_m::MathFidelity::HiFi3;
        default:                       return tt_m::MathFidelity::HiFi4;
    }
}

inline uint32_t tt_tile_bytes(tt_m::DataType dt) {
    switch (dt) {
        case tt_m::DataType::BFLOAT4_B: return 576u;
        case tt_m::DataType::BFLOAT8_B: return 1088u;
        case tt_m::DataType::FLOAT32:   return 4096u;
        default:                        return 2048u;
    }
}

inline ttnn::ComputeKernelConfig make_compute_cfg(
    tt_m::MathFidelity mf,
    bool fp32_acc,
    bool approx_mode = false,
    bool packer_l1_acc = false
) {
    ttnn::ComputeKernelConfig cfg{};
    cfg.math_fidelity = mf;
    cfg.math_approx_mode = approx_mode;
    cfg.fp32_dest_acc_en = fp32_acc;
    cfg.packer_l1_acc = packer_l1_acc;
    cfg.dst_full_sync_en = false;
    return cfg;
}

inline ttnn::ComputeKernelConfig make_hifi4_fp32_cfg(bool packer_l1_acc = true) {
    return make_compute_cfg(tt_m::MathFidelity::HiFi4, /*fp32_acc=*/true, /*approx_mode=*/false, packer_l1_acc);
}

inline tt_m::TensorSpec make_spec(
    tt_m::Shape shape,
    tt_m::DataType dt,
    tt_m::Layout layout = tt_m::Layout::TILE
) {
    return tt_m::TensorSpec(
        std::move(shape),
        tt_m::TensorLayout(dt, tt_m::PageConfig(layout), dram_mem())
    );
}

inline bool tensor_ready(const ttnn::Tensor& t) {
    return t.tensor_attributes != nullptr && t.is_allocated();
}

inline uint64_t tensor_bytes(const ttnn::Tensor& t) {
    const auto& ps = t.padded_shape();
    uint64_t elems = 1;
    for (uint32_t i = 0; i < ps.rank(); ++i) elems *= static_cast<uint64_t>(ps[i]);
    const auto dt = t.dtype();
    if (dt == tt_m::DataType::FLOAT32 || dt == tt_m::DataType::UINT32 || dt == tt_m::DataType::INT32) {
        return elems * 4ull;
    }
    if (dt == tt_m::DataType::BFLOAT8_B) {
        return (elems / 1024ull) * 1088ull;
    }
    if (dt == tt_m::DataType::BFLOAT4_B) {
        return (elems / 1024ull) * 576ull;
    }
    return elems * 2ull;
}

inline ttnn::Tensor upload_f32_2d(
    tt_d::MeshDevice* dev,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t rows_pad,
    uint32_t cols_pad,
    tt_m::DataType dst_dt = tt_m::DataType::FLOAT32,
    tt_m::Layout dst_layout = tt_m::Layout::TILE
) {
    std::vector<float> buf(static_cast<size_t>(rows_pad) * cols_pad, 0.0f);
    if (src) {
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(buf.data() + static_cast<size_t>(r) * cols_pad, src + static_cast<size_t>(r) * cols, cols * sizeof(float));
        }
    }
    ttnn::Tensor t = ttnn::Tensor::from_vector(
        std::move(buf),
        make_spec(tt_m::Shape({rows_pad, cols_pad}), tt_m::DataType::FLOAT32, tt_m::Layout::ROW_MAJOR),
        dev
    );
    if (dst_layout == tt_m::Layout::TILE || dst_dt != tt_m::DataType::FLOAT32) {
        t = ttnn::to_layout(t, dst_layout, dst_dt, dram_mem());
    }
    return t;
}

inline ttnn::Tensor upload_f32_4d(
    tt_d::MeshDevice* dev,
    std::vector<float> buf,
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    tt_m::DataType dst_dt = tt_m::DataType::BFLOAT16,
    tt_m::Layout dst_layout = tt_m::Layout::TILE
) {
    ttnn::Tensor t = ttnn::Tensor::from_vector(
        std::move(buf),
        make_spec(tt_m::Shape({d0, d1, d2, d3}), tt_m::DataType::FLOAT32, tt_m::Layout::ROW_MAJOR),
        dev
    );
    if (dst_layout == tt_m::Layout::TILE || dst_dt != tt_m::DataType::FLOAT32) {
        t = ttnn::to_layout(t, dst_layout, dst_dt, dram_mem());
    }
    return t;
}

inline ttnn::Tensor upload_bf16_2d(
    tt_d::MeshDevice* dev,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t rows_pad,
    uint32_t cols_pad,
    tt_m::Layout dst_layout = tt_m::Layout::TILE
) {
    std::vector<bfloat16> buf(static_cast<size_t>(rows_pad) * cols_pad, bfloat16(0.0f));
    if (src) {
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                buf[static_cast<size_t>(r) * cols_pad + c] = bfloat16(src[static_cast<size_t>(r) * cols + c]);
            }
        }
    }
    ttnn::Tensor t = ttnn::Tensor::from_vector(
        std::move(buf),
        make_spec(tt_m::Shape({rows_pad, cols_pad}), tt_m::DataType::BFLOAT16, tt_m::Layout::ROW_MAJOR),
        dev
    );
    if (dst_layout == tt_m::Layout::TILE) {
        t = ttnn::to_layout(t, tt_m::Layout::TILE, tt_m::DataType::BFLOAT16, dram_mem());
    }
    return t;
}

inline ttnn::Tensor upload_u32_shape(
    tt_d::MeshDevice* dev,
    std::vector<uint32_t> buf,
    const tt_m::Shape& shape
) {
    return ttnn::Tensor::from_vector(
        std::move(buf),
        make_spec(shape, tt_m::DataType::UINT32, tt_m::Layout::ROW_MAJOR),
        dev
    );
}

inline std::vector<float> download_to_f32_vec(const ttnn::Tensor& t) {
    ttnn::Tensor f = t;
    if (f.dtype() != tt_m::DataType::FLOAT32) {
        f = ttnn::typecast(f, tt_m::DataType::FLOAT32, dram_mem());
    }
    if (f.layout() != tt_m::Layout::ROW_MAJOR) {
        f = ttnn::to_layout(f, tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem());
    }
    return f.to_vector<float>();
}

inline std::vector<bfloat16> download_bf16_2d_unpad(
    const ttnn::Tensor& t,
    uint32_t rows,
    uint32_t cols,
    uint32_t cols_pad
) {
    ttnn::Tensor rm = t;
    if (rm.dtype() != tt_m::DataType::BFLOAT16) {
        rm = ttnn::typecast(rm, tt_m::DataType::BFLOAT16, dram_mem());
    }
    if (rm.layout() != tt_m::Layout::ROW_MAJOR) {
        rm = ttnn::to_layout(rm, tt_m::Layout::ROW_MAJOR, tt_m::DataType::BFLOAT16, dram_mem());
    }
    std::vector<bfloat16> raw = rm.to_vector<bfloat16>();
    if (cols == cols_pad && raw.size() >= static_cast<size_t>(rows) * cols) {
        raw.resize(static_cast<size_t>(rows) * cols);
        return raw;
    }
    std::vector<bfloat16> out(static_cast<size_t>(rows) * cols, bfloat16(0.0f));
    for (uint32_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + static_cast<size_t>(r) * cols, raw.data() + static_cast<size_t>(r) * cols_pad, cols * sizeof(bfloat16));
    }
    return out;
}

inline ttnn::Tensor upload_bf16_vec_2d(
    tt_d::MeshDevice* dev,
    std::vector<bfloat16>&& buf,
    uint32_t rows_pad,
    uint32_t cols_pad,
    tt_m::Layout dst_layout = tt_m::Layout::TILE
) {
    ttnn::Tensor t = ttnn::Tensor::from_vector(
        std::move(buf),
        make_spec(tt_m::Shape({rows_pad, cols_pad}), tt_m::DataType::BFLOAT16, tt_m::Layout::ROW_MAJOR),
        dev
    );
    if (dst_layout == tt_m::Layout::TILE) {
        t = ttnn::to_layout(t, tt_m::Layout::TILE, tt_m::DataType::BFLOAT16, dram_mem());
    }
    return t;
}

inline float bf16_to_f32_fast(const bfloat16& x) {
    uint16_t raw = 0;
    std::memcpy(&raw, &x, sizeof(raw));
    return bf16_bits_to_f32(raw);
}

inline std::vector<float> download_f32_2d_unpad(
    const ttnn::Tensor& t,
    uint32_t rows,
    uint32_t cols,
    uint32_t cols_pad
) {
    std::vector<float> raw = download_to_f32_vec(t);
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + static_cast<size_t>(r) * cols, raw.data() + static_cast<size_t>(r) * cols_pad, cols * sizeof(float));
    }
    return out;
}

inline ttnn::Tensor ensure_dtype_tile(const ttnn::Tensor& t, tt_m::DataType dt) {
    ttnn::Tensor out = t;
    if (out.layout() != tt_m::Layout::TILE) {
        out = ttnn::to_layout(out, tt_m::Layout::TILE, dt, dram_mem());
    } else if (out.dtype() != dt) {
        out = ttnn::typecast(out, dt, dram_mem());
    }
    return out;
}

inline ttnn::Tensor ensure_rm_bf16(const ttnn::Tensor& t) {
    ttnn::Tensor out = t;
    if (out.dtype() != tt_m::DataType::BFLOAT16) {
        out = ttnn::typecast(out, tt_m::DataType::BFLOAT16, dram_mem());
    }
    if (out.layout() != tt_m::Layout::ROW_MAJOR) {
        out = ttnn::to_layout(out, tt_m::Layout::ROW_MAJOR, tt_m::DataType::BFLOAT16, dram_mem());
    }
    return out;
}

inline ttnn::Tensor slice_2d(const ttnn::Tensor& t, uint32_t r0, uint32_t c0, uint32_t r1, uint32_t c1) {
    ttsl::SmallVector<uint32_t> begins = {r0, c0};
    ttsl::SmallVector<uint32_t> ends = {r1, c1};
    ttsl::SmallVector<uint32_t> step = {1u, 1u};
    return ttnn::slice(t, begins, ends, step, dram_mem());
}

inline ttnn::Tensor slice_4d(
    const ttnn::Tensor& t,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3
) {
    ttsl::SmallVector<uint32_t> begins = {b0, b1, b2, b3};
    ttsl::SmallVector<uint32_t> ends = {e0, e1, e2, e3};
    ttsl::SmallVector<uint32_t> step = {1u, 1u, 1u, 1u};
    return ttnn::slice(t, begins, ends, step, dram_mem());
}

inline ttnn::Tensor zeros_tile(tt_d::MeshDevice* dev, const tt_m::Shape& shape, tt_m::DataType dt) {
    return ttnn::zeros(shape, dt, tt_m::Layout::TILE, std::ref(*dev), dram_mem());
}

inline ttnn::Tensor full_tile(tt_d::MeshDevice* dev, const tt_m::Shape& shape, float val, tt_m::DataType dt) {
    return ttnn::full(shape, val, dt, tt_m::Layout::TILE, std::ref(*dev), dram_mem());
}

// L1-guarded 2D-Multicast Matmul ProgramConfig builder for Blackhole p150a (11x10, 1.5 MiB L1/core).
std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>
make_2d_mcast_cfg(
    tt_d::MeshDevice* device,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    tt_m::DataType da,
    tt_m::DataType db,
    tt_m::DataType dout,
    bool fp32_acc,
    bool trans_a
) {
    static const bool disabled = (std::getenv("OSAI_QUARTZ_TT_DISABLE_2D_MCAST") != nullptr);
    if (disabled || !device) return std::nullopt;
    if (M < 64u || K < 64u || N < 64u || (M % 32u) != 0u || (K % 32u) != 0u || (N % 32u) != 0u) {
        return std::nullopt;
    }
    const uint32_t Mt = M / 32u;
    const uint32_t Kt = K / 32u;
    const uint32_t Nt = N / 32u;
    const auto g = device->compute_with_storage_grid_size();
    if (g.x < 2u || g.y < 2u) return std::nullopt;

    const bool t_mcast_pref = (Nt > Mt);
    const uint32_t ba = tt_tile_bytes(da);
    const uint32_t bb = tt_tile_bytes(db);
    const uint32_t bo = tt_tile_bytes(dout);
    const uint32_t bi = fp32_acc ? 4096u : 2048u;
    const uint32_t max_sub = fp32_acc ? 4u : 8u;
    constexpr uint32_t kStaticBase = 112640u;
    // Conservative Blackhole L1 CB guard (<= 1.35 MB active CB + static base <= 1.52 MB).
    constexpr uint32_t kL1Limit = 1480000u;

    for (int ori = 0; ori < 2; ++ori) {
        const bool tm = (ori == 0) ? t_mcast_pref : !t_mcast_pref;
        uint32_t gm = tm ? g.x : g.y;
        uint32_t gn = tm ? g.y : g.x;
        if (Mt < gm || Nt < gn) {
            if (ori == 0) continue;
            gm = std::min(gm, Mt);
            gn = std::min(gn, Nt);
        }
        if (gm == 0u || gn == 0u) continue;
        if (ori == 1 && (gm * gn) < 16u) continue;

        const uint32_t pcM = (Mt + gm - 1u) / gm;
        const uint32_t pcN = (Nt + gn - 1u) / gn;
        const uint32_t eff_gx = tm ? gm : gn;
        const uint32_t eff_gy = tm ? gn : gm;
        const uint32_t obh = pcM;
        const uint32_t out_bytes = pcM * pcN * bo;

        std::vector<uint32_t> obw_cands;
        for (uint32_t w = pcN; w >= 1u; --w) {
            if ((pcN % w) == 0u) obw_cands.push_back(w);
        }
        uint32_t best_obw = 0u, best_bw = 0u, best_sh = 1u, best_sw = 1u;
        int best_score = -1;
        for (uint32_t obw : obw_cands) {
            const uint32_t interm_bytes = obh * obw * bi;
            if (kStaticBase + out_bytes + interm_bytes >= kL1Limit) continue;
            uint32_t sh = 1u, sw = 1u, sub_area = 0u;
            for (uint32_t h = 1u; h <= max_sub && h <= obh; ++h) {
                if ((obh % h) != 0u) continue;
                for (uint32_t w = 1u; w <= max_sub && w <= obw; ++w) {
                    if (h * w > max_sub || (obw % w) != 0u) continue;
                    if (h * w > sub_area || (h * w == sub_area && w > sw)) {
                        sub_area = h * w;
                        sh = h;
                        sw = w;
                    }
                }
            }
            for (uint32_t bw : {8u, 4u, 2u, 1u}) {
                if ((Kt % bw) != 0u) continue;
                const uint32_t in0_bytes = (trans_a ? 4u : 2u) * pcM * bw * ba;
                const uint32_t in1_bytes = 2u * bw * obw * bb;
                const uint32_t total = kStaticBase + in0_bytes + in1_bytes + out_bytes + interm_bytes;
                if (total <= kL1Limit) {
                    const int score = static_cast<int>(obw == pcN ? 1000 : 0) +
                                      static_cast<int>(obw >= 4u ? 200 : 0) +
                                      static_cast<int>(sub_area * 20) +
                                      static_cast<int>(bw * 10) +
                                      static_cast<int>(obw);
                    if (score > best_score) {
                        best_score = score;
                        best_obw = obw;
                        best_bw = bw;
                        best_sh = sh;
                        best_sw = sw;
                    }
                    break;
                }
            }
            if (best_obw == pcN && best_bw >= 4u) break;
        }
        if (best_obw > 0u) {
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig cfg{};
            cfg.compute_with_storage_grid_size = tt_m::CoreCoord(eff_gx, eff_gy);
            cfg.in0_block_w = best_bw;
            cfg.out_subblock_h = best_sh;
            cfg.out_subblock_w = best_sw;
            cfg.out_block_h = obh;
            cfg.out_block_w = best_obw;
            cfg.per_core_M = pcM;
            cfg.per_core_N = pcN;
            cfg.transpose_mcast = tm;
            cfg.fused_activation = std::nullopt;
            cfg.fuse_batch = true;
            return cfg;
        }
    }
    return std::nullopt;
}

ttnn::Tensor run_matmul_2d(
    tt_d::MeshDevice* dev,
    const ttnn::Tensor& a,
    const ttnn::Tensor& b,
    bool transpose_a,
    bool transpose_b,
    tt_m::DataType out_dt,
    const ttnn::ComputeKernelConfig& ccfg,
    bool fp32_acc
) {
    std::optional<ttnn::operations::matmul::MatmulProgramConfig> pcfg = std::nullopt;
    const auto& sa = a.logical_shape();
    const auto& sb = b.logical_shape();
    if (sa.rank() == 2 && sb.rank() == 2) {
        const uint32_t M = transpose_a ? sa[1] : sa[0];
        const uint32_t K = transpose_a ? sa[0] : sa[1];
        const uint32_t N = transpose_b ? sb[0] : sb[1];
        auto m2d = make_2d_mcast_cfg(dev, M, K, N, a.dtype(), b.dtype(), out_dt, fp32_acc, transpose_a);
        if (m2d.has_value()) {
            pcfg = *m2d;
        }
    }
    return ttnn::matmul(
        a, b, transpose_a, transpose_b, dram_mem(), out_dt,
        pcfg, std::nullopt, ccfg
    );
}

struct ParamTensor {
    int rows = 0;
    int log_cols = 0;
    int rows_pad = 0;
    int cols_pad = 0;
    size_t log_len = 0;
    size_t phys_len = 0;
    bool apply_wd = false;
    bool needs_gemm_copy = false;
    bool is_1d_bias = false;
    bool is_scalar_or_small = false;

    std::vector<float> host_f32;   // exact shadow for small/1D/LTM hybrid/diagnostics
    ttnn::Tensor f32;              // [rows_pad, cols_pad] FP32 TILE (master)
    ttnn::Tensor grad;             // [rows_pad, cols_pad] FP32 TILE
    ttnn::Tensor m;                // [rows_pad, cols_pad] FP32 TILE
    ttnn::Tensor v;                // [rows_pad, cols_pad] FP32 TILE
    ttnn::Tensor w_bf16;           // [rows_pad, cols_pad] BF16 TILE (for inference / embedding / LTM)
    ttnn::Tensor w_gemm;           // [rows_pad, cols_pad] gemm_dtype TILE (BF16/BFP8_B/BFP4_B)
    bool allocated = false;
};

struct TickCache {
    ttnn::Tensor z_in;        // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor z_hat;       // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor inv_rms_z;   // [BT_pad, 32] FP32 TILE (col 0 = inv_rms)
    ttnn::Tensor q_ep;        // [BT_pad, d_k_pad] BF16 TILE
    ttnn::Tensor r_ep;        // [BT_pad, d_v_pad] BF16 TILE
    ttnn::Tensor ep_probs;    // [B, H_ep, T_pad, T_pad] BF16 TILE
    ttnn::Tensor effort;      // [BT_pad, 32] FP32 TILE (col 0 = effort)
    ttnn::Tensor q_lt;        // [BT_pad, d_k_pad] BF16 TILE
    ttnn::Tensor r_lt_raw;    // [BT_pad, d_v_pad] BF16 TILE
    ttnn::Tensor inp_pad;     // [BT_pad, d_inp_pad] BF16 TILE
    ttnn::Tensor ode_h_pre;   // [BT_pad, d_ode_pad] BF16 TILE (when d_ode > 0)
    ttnn::Tensor cand;        // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor gate;        // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor dz;          // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor z_next;      // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor dz_norm;     // [BT_pad, 32] FP32 TILE
    ttnn::Tensor z_norm;      // [BT_pad, 32] FP32 TILE
    ttnn::Tensor settle;      // [BT_pad, 32] FP32 TILE
    ttnn::Tensor hazard;      // [BT_pad, 32] FP32 TILE
    ttnn::Tensor z_out_hat;   // [BT_pad, d_z_pad] BF16 TILE
    ttnn::Tensor inv_rms_out; // [BT_pad, 32] FP32 TILE
    ttnn::Tensor logits;      // [BT_pad, V_pad] BF16 TILE (optional saved)
    ttnn::Tensor probs_out;   // [BT_pad, V_pad] BF16 TILE (optional saved)
    ttnn::Tensor ce;          // [BT_pad, 32] FP32 TILE (col 0 = ce)
    ttnn::Tensor pred;        // [BT_pad] UINT32 RM

    // LTM sparse metadata (for backward)
    ttnn::Tensor ltm_slot_u32;   // [H_lt * BT_pad, top_m] UINT32 RM
    ttnn::Tensor ltm_i_u32;      // [H_lt * BT_pad, top_m] UINT32 RM
    ttnn::Tensor ltm_j_u32;      // [H_lt * BT_pad, top_m] UINT32 RM
    ttnn::Tensor ltm_w_bf16;     // [H_lt * BT_pad, top_m_pad] BF16 TILE
    // Host metadata for hybrid/cpu LTM mode
    std::vector<int32_t> h_ltm_slot;
    std::vector<uint16_t> h_ltm_i;
    std::vector<uint16_t> h_ltm_j;
    std::vector<float> h_ltm_w;
    std::vector<bfloat16> h_q_lt_bf16;
};

struct HostTickStats {
    std::vector<float> effort;
    std::vector<float> settle;
    std::vector<float> hazard;
    std::vector<float> survival;
    std::vector<float> p_pop;
    std::vector<float> ce;
    std::vector<float> d_effort_loss;
    std::vector<float> d_h;
    std::vector<uint32_t> pred;
    std::vector<float> z_next; // lazily populated if requested
};

LtmMode parse_ltm_mode() {
    const char* env = std::getenv("OSAI_QUARTZ_TT_LTM_MODE");
    if (!env || env[0] == '\0') return LtmMode::Hybrid;
    std::string s(env);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "device" || s == "on_device" || s == "tt") return LtmMode::Device;
    if (s == "cpu") return LtmMode::Cpu;
    return LtmMode::Hybrid;
}

}  // namespace

struct OsaiQuartzTtCtx {
    OsaiQuartzTtConfig cfg{};
    std::shared_ptr<tt_d::MeshDevice> device;
    LtmMode ltm_mode = LtmMode::Hybrid;

    int d_k_h_ep = 0;
    int d_v_h_ep = 0;
    int d_pk_h = 0;
    int d_v_lt = 0;
    int d_eff_in = 0;
    int d_inp = 0;
    int d_inp_pad = 0;
    int cand_w = 0;
    int max_bt = 0;

    // Tile-aligned logical dimensions
    uint32_t d_mem_p = 0;
    uint32_t d_k_p = 0;
    uint32_t d_v_p = 0;
    uint32_t d_z_p = 0;
    uint32_t d_ode_p = 0;
    uint32_t d_inp_p = 0;
    uint32_t d_v_pad_vocab = 0;
    uint32_t g_pad = 0;
    uint32_t cand_w_p = 0;
    uint32_t top_m_p = 0;
    uint32_t cand_sq_p = 0;
    uint32_t d_k_h_ep_p = 0;
    uint32_t d_v_h_ep_p = 0;
    uint32_t d_pk_h_p = 0;
    uint32_t d_v_lt_p = 0;
    uint32_t max_bt_p = 0;
    uint32_t max_t_p = 0;

    bool save_logits_for_bwd = true;
    int64_t step_count = 0;
    int last_b = 0;
    int last_t = 0;
    int last_bt = 0;
    uint32_t last_bt_p = 0;
    int last_active_tokens = 0;
    float last_grad_norm = 0.0f;
    OsaiQuartzTtMetrics last_metrics{};
    uint64_t tracked_dram_bytes = 0;

    ParamTensor params[OQTT_PARAM_COUNT];

    // Batch inputs/targets (host + device)
    std::vector<uint32_t> h_inputs;
    std::vector<uint32_t> h_targets;
    std::vector<uint32_t> h_safe_targets;
    std::vector<float> h_tgt_valid; // 1.0 if valid else 0.0
    ttnn::Tensor d_inputs_u32_1d;   // [1, BT_pad] UINT32 RM
    ttnn::Tensor d_inputs_u32_4d;   // [1, 1, 1, BT_pad] UINT32 RM
    ttnn::Tensor d_tgt_col_u32;     // [BT_pad, 1] UINT32 RM
    ttnn::Tensor d_tgt_valid_f32;   // [BT_pad, 32] FP32 TILE
    ttnn::Tensor d_tgt_neg_mask;    // [BT_pad, 1] BF16 RM (-1 if valid else 0)
    ttnn::Tensor d_tgt_oh_bf16;     // [BT_pad, V_pad] BF16 TILE (one-hot target for fast TILE CE fwd+bwd)
    bool use_oh_ce = false;
    uint32_t cached_bt_p = 0;
    ttnn::Tensor cached_bt_mask_col; // [BT_pad, 1] FP32 TILE
    std::vector<ttnn::Tensor> cached_phase_full; // [k_max] each [BT_pad, d_phase] BF16 TILE
    // Cached small weight tensors (invalidated on set_param / adamw_step)
    bool small_cache_dirty = true;
    ttnn::Tensor cached_w_pop_col_f32;
    ttnn::Tensor cached_w_pop_row_f32;
    ttnn::Tensor cached_we_z_row_f32;
    ttnn::Tensor cached_we_v_row_f32;
    ttnn::Tensor cached_we_z_col_f32;
    ttnn::Tensor cached_we_v_col_f32;
    std::vector<ttnn::Tensor> cached_smix_bf16;
    std::vector<ttnn::Tensor> cached_smix_f32;

    // Cached EchoBinder scan matrices (invalidated when logit_lambda changes)
    bool echo_mats_dirty = true;
    int echo_mats_t = 0;
    std::vector<ttnn::Tensor> echo_M;    // [n_scales] each [T_p, T_p] BF16 TILE
    std::vector<ttnn::Tensor> echo_dM;   // [n_scales] each [T_p, T_p] FP32 TILE

    // Cached EpisodicTape recency masks (invalidated when log_decay changes)
    bool ep_mask_dirty = true;
    int ep_mask_t = 0;
    ttnn::Tensor ep_dist_mask_f32;       // [1, 1, T_p, T_p] FP32 TILE: -(t-j) for j<=t, 0 else
    ttnn::Tensor ep_causal_inf_bf16;     // [1, 1, T_p, T_p] BF16 TILE: 0 for j<=t, -1e9 else
    ttnn::Tensor ep_decay_bias_bf16;     // [1, H_ep, T_p, T_p] BF16 TILE

    // Cached LTM col mask for invalid G..G_pad-1 cols
    ttnn::Tensor ltm_col_mask_bf16;      // [1, G_pad] BF16 TILE (0 for <G, -1e9 for >=G)
    ttnn::Tensor ltm_k1_rm_4d;           // [H_lt * G, d_pk_h_p] BF16 RM (for embedding)
    ttnn::Tensor ltm_k2_rm_4d;           // [H_lt * G, d_pk_h_p] BF16 RM
    ttnn::Tensor ltm_vmem_rm_4d;         // [H_lt * G * G, d_v_lt_p] BF16 RM
    ttnn::Tensor ltm_k1_b_f32;           // [H_lt, d_pk_h_p, G_pad] BF16 TILE (for s1 GEMM)
    ttnn::Tensor ltm_k2_b_f32;           // [H_lt, d_pk_h_p, G_pad] BF16 TILE (for s2 GEMM)
    bool ltm_views_dirty = true;

    // Forward activations saved for backward
    ttnn::Tensor act_e;        // [BT_pad, d_mem_p] BF16 TILE
    ttnn::Tensor act_bind_in;  // [BT_pad, 2 * d_mem_p] BF16 TILE
    ttnn::Tensor act_u;        // [BT_pad, d_mem_p] BF16 TILE
    ttnn::Tensor act_tape_k;   // [BT_pad, d_k_p] BF16 TILE
    ttnn::Tensor act_tape_v;   // [BT_pad, d_v_p] BF16 TILE
    ttnn::Tensor act_z0;       // [BT_pad, d_z_p] BF16 TILE
    std::vector<ttnn::Tensor> act_s_all; // [n_scales] each [B, T_p, d_mem_p] BF16 TILE

    std::vector<TickCache> ticks;
    std::vector<HostTickStats> h_ticks;

    // Precomputed clock phase vectors [k_max][d_phase] (cached on device as [1, 32] tensors)
    std::vector<ttnn::Tensor> phase_dev; // [k_max] each [1, 32] FP32 TILE

    // Streaming 1-token FSM inference state
    int infer_len = 0;
    std::vector<float> inf_echo_state; // [n_scales * d_mem] FP32
    std::vector<float> inf_tape_k;     // [max_seq_len * d_k] FP32 (BF16-rounded values)
    std::vector<float> inf_tape_v;     // [max_seq_len * d_v] FP32 (BF16-rounded values)
    ttnn::Tensor inf_z_cur;            // [32, d_z_p] BF16 TILE (row 0 active)

    // Scratch / host mirrors for hybrid/cpu LTM
    bool host_params_dirty = true;

    void track_param(const ParamTensor& p) {
        if (!p.allocated) return;
        tracked_dram_bytes += tensor_bytes(p.f32);
        tracked_dram_bytes += tensor_bytes(p.grad);
        tracked_dram_bytes += tensor_bytes(p.m);
        tracked_dram_bytes += tensor_bytes(p.v);
        if (p.needs_gemm_copy) {
            tracked_dram_bytes += tensor_bytes(p.w_bf16);
            tracked_dram_bytes += tensor_bytes(p.w_gemm);
        }
    }
};

namespace {

bool is_row_major_small(int param_id) {
    return param_id == OQTT_PARAM_LOGIT_LAMBDA ||
           param_id == OQTT_PARAM_SCALE_MIX ||
           param_id == OQTT_PARAM_LOG_DECAY ||
           param_id == OQTT_PARAM_W_E ||
           param_id == OQTT_PARAM_B_E ||
           param_id == OQTT_PARAM_W_POP ||
           param_id == OQTT_PARAM_LOG_GAMMA ||
           param_id == OQTT_PARAM_B_POP;
}

void init_param_meta(OsaiQuartzTtCtx* ctx, int pid, int rows, int log_cols, int cols_pad, bool apply_wd, bool needs_gemm, bool is_bias = false) {
    ParamTensor& p = ctx->params[pid];
    p.rows = rows;
    p.log_cols = log_cols;
    p.rows_pad = (rows > 0) ? pad32_i(rows) : 0;
    p.cols_pad = (cols_pad > 0) ? pad32_i(cols_pad) : 0;
    p.log_len = static_cast<size_t>(rows) * static_cast<size_t>(log_cols);
    p.phys_len = static_cast<size_t>(p.rows_pad) * static_cast<size_t>(p.cols_pad);
    p.apply_wd = apply_wd;
    p.needs_gemm_copy = needs_gemm;
    p.is_1d_bias = is_bias;
    p.is_scalar_or_small = is_row_major_small(pid);
    if (p.log_len == 0) {
        p.allocated = false;
        return;
    }
    p.host_f32.assign(p.log_len, 0.0f);
    tt_m::Shape sh({static_cast<uint32_t>(p.rows_pad), static_cast<uint32_t>(p.cols_pad)});
    p.f32 = zeros_tile(ctx->device.get(), sh, tt_m::DataType::FLOAT32);
    p.grad = zeros_tile(ctx->device.get(), sh, tt_m::DataType::FLOAT32);
    p.m = zeros_tile(ctx->device.get(), sh, tt_m::DataType::FLOAT32);
    p.v = zeros_tile(ctx->device.get(), sh, tt_m::DataType::FLOAT32);
    if (p.needs_gemm_copy) {
        p.w_bf16 = zeros_tile(ctx->device.get(), sh, tt_m::DataType::BFLOAT16);
        auto gdt = gemm_dtype_from_prec(ctx->cfg.precision);
        p.w_gemm = (gdt == tt_m::DataType::BFLOAT16) ? p.w_bf16 : zeros_tile(ctx->device.get(), sh, gdt);
    }
    p.allocated = true;
    ctx->track_param(p);
}

void sync_param_working_copy(OsaiQuartzTtCtx* ctx, int pid) {
    ParamTensor& p = ctx->params[pid];
    if (!p.allocated || !p.needs_gemm_copy) return;
    p.w_bf16 = ttnn::typecast(p.f32, tt_m::DataType::BFLOAT16, dram_mem());
    auto gdt = gemm_dtype_from_prec(ctx->cfg.precision);
    p.w_gemm = (gdt == tt_m::DataType::BFLOAT16) ? p.w_bf16 : ttnn::typecast(p.w_bf16, gdt, dram_mem());
    if (pid == OQTT_PARAM_LTM_K1 || pid == OQTT_PARAM_LTM_K2 || pid == OQTT_PARAM_LTM_VMEM) {
        ctx->ltm_views_dirty = true;
    }
}

void refresh_host_shadow_if_needed(OsaiQuartzTtCtx* ctx, int pid) {
    ParamTensor& p = ctx->params[pid];
    if (!p.allocated) return;
    p.host_f32 = download_f32_2d_unpad(p.f32, static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.cols_pad));
}

void ensure_echo_mats(OsaiQuartzTtCtx* ctx, int T) {
    const uint32_t T_p = pad32(static_cast<uint32_t>(T));
    if (!ctx->echo_mats_dirty && ctx->echo_mats_t == T) return;
    const auto& lams_logit = ctx->params[OQTT_PARAM_LOGIT_LAMBDA].host_f32;
    const int ns = ctx->cfg.n_scales;
    ctx->echo_M.resize(static_cast<size_t>(ns));
    ctx->echo_dM.resize(static_cast<size_t>(ns));
    for (int s = 0; s < ns; ++s) {
        const double lam = sigmoid_f64(static_cast<double>(lams_logit[s]));
        const double one_m = 1.0 - lam;
        std::vector<float> M(static_cast<size_t>(T_p) * T_p, 0.0f);
        std::vector<float> dM(static_cast<size_t>(T_p) * T_p, 0.0f);
        for (int t = 0; t < T; ++t) {
            double pow_lam = 1.0;        // lam^0
            double pow_lam_prev = 0.0;   // lam^(delta - 1)
            for (int delta = 0; delta <= t; ++delta) {
                const int j = t - delta;
                M[static_cast<size_t>(t) * T_p + j] = static_cast<float>(one_m * pow_lam);
                double deriv;
                if (delta == 0) {
                    deriv = -1.0;
                } else {
                    deriv = (static_cast<double>(delta) * one_m - lam) * pow_lam_prev;
                }
                dM[static_cast<size_t>(t) * T_p + j] = static_cast<float>(deriv);
                pow_lam_prev = pow_lam;
                pow_lam *= lam;
            }
        }
        ctx->echo_M[s] = upload_f32_2d(ctx->device.get(), M.data(), T_p, T_p, T_p, T_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);
        ctx->echo_dM[s] = upload_f32_2d(ctx->device.get(), dM.data(), T_p, T_p, T_p, T_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    }
    ctx->echo_mats_t = T;
    ctx->echo_mats_dirty = false;
}

void ensure_episodic_masks(OsaiQuartzTtCtx* ctx, int T) {
    const uint32_t T_u = static_cast<uint32_t>(T);
    const uint32_t T_p = pad32(T_u);
    const uint32_t H = static_cast<uint32_t>(ctx->cfg.h_ep);
    if (ctx->ep_mask_t != T) {
        std::vector<float> dist(static_cast<size_t>(T_p) * T_p, 0.0f);
        std::vector<float> causal(static_cast<size_t>(T_p) * T_p, 0.0f);
        for (uint32_t t = 0; t < T_p; ++t) {
            for (uint32_t j = 0; j < T_p; ++j) {
                if (t < T_u && j < T_u && j <= t) {
                    dist[static_cast<size_t>(t) * T_p + j] = -static_cast<float>(t - j);
                    causal[static_cast<size_t>(t) * T_p + j] = 0.0f;
                } else {
                    dist[static_cast<size_t>(t) * T_p + j] = 0.0f;
                    causal[static_cast<size_t>(t) * T_p + j] = kNegInf;
                }
            }
        }
        ctx->ep_dist_mask_f32 = upload_f32_4d(ctx->device.get(), std::move(dist), 1u, 1u, T_p, T_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
        ctx->ep_causal_inf_bf16 = upload_f32_4d(ctx->device.get(), std::move(causal), 1u, 1u, T_p, T_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);
        ctx->ep_mask_t = T;
        ctx->ep_mask_dirty = true;
    }
    if (ctx->ep_mask_dirty) {
        const auto& ld = ctx->params[OQTT_PARAM_LOG_DECAY].host_f32;
        std::vector<float> decays_buf(static_cast<size_t>(H) * T_p * T_p, 0.0f);
        // Build [1, H, T_p, T_p] bias directly so even BF16 has exact (t-j) * decay + causal mask
        for (uint32_t h = 0; h < H; ++h) {
            const float dec = std::exp(ld[h]);
            float* dst = decays_buf.data() + static_cast<size_t>(h) * T_p * T_p;
            for (uint32_t t = 0; t < T_p; ++t) {
                for (uint32_t j = 0; j < T_p; ++j) {
                    if (t < T_u && j < T_u && j <= t) {
                        dst[static_cast<size_t>(t) * T_p + j] = -dec * static_cast<float>(t - j);
                    } else {
                        dst[static_cast<size_t>(t) * T_p + j] = kNegInf;
                    }
                }
            }
        }
        ctx->ep_decay_bias_bf16 = upload_f32_4d(ctx->device.get(), std::move(decays_buf), 1u, H, T_p, T_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);
        ctx->ep_mask_dirty = false;
    }
}

void ensure_ltm_views(OsaiQuartzTtCtx* ctx) {
    if (!ctx->ltm_views_dirty) return;
    const uint32_t H = static_cast<uint32_t>(ctx->cfg.h_lt);
    const uint32_t G = static_cast<uint32_t>(ctx->cfg.ltm_grid);
    const uint32_t G_p = ctx->g_pad;
    const uint32_t dpk = static_cast<uint32_t>(ctx->d_pk_h);
    const uint32_t dpk_p = ctx->d_pk_h_p;
    const uint32_t dv = static_cast<uint32_t>(ctx->d_v_lt);
    const uint32_t dv_p = ctx->d_v_lt_p;
    const uint32_t slots_h = G * G;

    // Build RM embedding views for device-mode LTM
    if (ctx->ltm_mode == LtmMode::Device) {
        ttnn::Tensor k1_rm = ensure_rm_bf16(slice_2d(ctx->params[OQTT_PARAM_LTM_K1].w_bf16, 0u, 0u, H * G, dpk_p));
        ttnn::Tensor k2_rm = ensure_rm_bf16(slice_2d(ctx->params[OQTT_PARAM_LTM_K2].w_bf16, 0u, 0u, H * G, dpk_p));
        ttnn::Tensor v_rm = ensure_rm_bf16(slice_2d(ctx->params[OQTT_PARAM_LTM_VMEM].w_bf16, 0u, 0u, H * slots_h, dv_p));
        ctx->ltm_k1_rm_4d = ttnn::reshape(k1_rm, tt_m::Shape({1u, 1u, H * G, dpk_p}), dram_mem());
        ctx->ltm_k2_rm_4d = ttnn::reshape(k2_rm, tt_m::Shape({1u, 1u, H * G, dpk_p}), dram_mem());
        ctx->ltm_vmem_rm_4d = ttnn::reshape(v_rm, tt_m::Shape({1u, 1u, H * slots_h, dv_p}), dram_mem());

        // Also build [H, G_p, d_pk_h_p] -> transposed [H, d_pk_h_p, G_p] for fast scoring GEMMs
        std::vector<float> k1_host = download_f32_2d_unpad(ctx->params[OQTT_PARAM_LTM_K1].f32, H * G, dpk, dpk_p);
        std::vector<float> k2_host = download_f32_2d_unpad(ctx->params[OQTT_PARAM_LTM_K2].f32, H * G, dpk, dpk_p);
        std::vector<float> k1_t(static_cast<size_t>(H) * dpk_p * G_p, 0.0f);
        std::vector<float> k2_t(static_cast<size_t>(H) * dpk_p * G_p, 0.0f);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t i = 0; i < G; ++i) {
                for (uint32_t d = 0; d < dpk; ++d) {
                    k1_t[(static_cast<size_t>(h) * dpk_p + d) * G_p + i] = k1_host[(static_cast<size_t>(h) * G + i) * dpk + d];
                    k2_t[(static_cast<size_t>(h) * dpk_p + d) * G_p + i] = k2_host[(static_cast<size_t>(h) * G + i) * dpk + d];
                }
            }
        }
        ctx->ltm_k1_b_f32 = upload_f32_4d(ctx->device.get(), std::move(k1_t), 1u, H, dpk_p, G_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);
        ctx->ltm_k2_b_f32 = upload_f32_4d(ctx->device.get(), std::move(k2_t), 1u, H, dpk_p, G_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);

        if (!tensor_ready(ctx->ltm_col_mask_bf16)) {
            std::vector<float> mask(static_cast<size_t>(32u) * G_p, 0.0f);
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t g = G; g < G_p; ++g) {
                    mask[static_cast<size_t>(r) * G_p + g] = kNegInf;
                }
            }
            ctx->ltm_col_mask_bf16 = upload_f32_2d(ctx->device.get(), mask.data(), 32u, G_p, 32u, G_p, tt_m::DataType::BFLOAT16, tt_m::Layout::TILE);
        }
    }

    // Refresh host mirrors for Hybrid / Cpu mode (and for 1-token FSM inference)
    if (ctx->ltm_mode != LtmMode::Device || ctx->host_params_dirty) {
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_K1);
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_K2);
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_VMEM);
    }
    ctx->ltm_views_dirty = false;
}

// Linear forward: Y[M_p, N_p] = X[M_p, K_p] @ W[N_p, K_p]^T (+ bias[1, N_p] optional)
ttnn::Tensor linear_fwd(
    OsaiQuartzTtCtx* ctx,
    const ttnn::Tensor& x_bf16,
    int w_pid,
    int b_pid, // -1 for no bias
    bool force_bf16 = false
) {
    const auto gdt = force_bf16 ? tt_m::DataType::BFLOAT16 : gemm_dtype_from_prec(ctx->cfg.precision);
    const auto mf = force_bf16 ? tt_m::MathFidelity::HiFi4 : math_fidelity_from_cfg(ctx->cfg.math_fidelity);
    const auto ccfg = make_compute_cfg(mf, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

    const ttnn::Tensor& w = force_bf16 ? ctx->params[w_pid].w_bf16 : ctx->params[w_pid].w_gemm;
    ttnn::Tensor x_in = (x_bf16.dtype() == gdt) ? x_bf16 : ttnn::typecast(x_bf16, gdt, dram_mem());
    ttnn::Tensor y = run_matmul_2d(
        ctx->device.get(), x_in, w, /*ta=*/false, /*tb=*/true,
        tt_m::DataType::BFLOAT16, ccfg, /*fp32_acc=*/true
    );
    if (b_pid >= 0 && ctx->params[b_pid].allocated) {
        ttnn::Tensor b_bf16 = ttnn::typecast(ctx->params[b_pid].f32, tt_m::DataType::BFLOAT16, dram_mem());
        // Broadcast [32, N_p] row 0 using row-0 broadcast via slice/reshape [1, N_p]
        ttnn::Tensor b_row = slice_2d(b_bf16, 0u, 0u, 1u, static_cast<uint32_t>(ctx->params[b_pid].cols_pad));
        y = ttnn::add(y, b_row, std::nullopt, dram_mem());
    }
    return y;
}

// Linear backward: accumulates dW (and optional dB) in FP32, returns (or accumulates) dX in BF16.
void linear_bwd_accum(
    OsaiQuartzTtCtx* ctx,
    const ttnn::Tensor& dy_bf16,
    const ttnn::Tensor& x_bf16,
    int w_pid,
    int b_pid,
    ttnn::Tensor& dx_accum_bf16,
    bool accum_dx
) {
    const auto gdt = gemm_dtype_from_prec(ctx->cfg.precision);
    const auto mf = math_fidelity_from_cfg(ctx->cfg.math_fidelity);
    const auto ccfg_dw = make_compute_cfg(mf, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);
    const auto ccfg_dx = make_compute_cfg(mf, /*fp32_acc=*/true, /*approx_mode=*/false, /*packer_l1_acc=*/true);

    ttnn::Tensor dy_g = (dy_bf16.dtype() == gdt) ? dy_bf16 : ttnn::typecast(dy_bf16, gdt, dram_mem());
    ttnn::Tensor x_g = (x_bf16.dtype() == gdt) ? x_bf16 : ttnn::typecast(x_bf16, gdt, dram_mem());

    // dW[N_p, K_p] += dy[M_p, N_p]^T @ x[M_p, K_p] accumulated in FP32
    ttnn::Tensor dw = run_matmul_2d(
        ctx->device.get(), dy_g, x_g, /*ta=*/true, /*tb=*/false,
        tt_m::DataType::FLOAT32, ccfg_dw, /*fp32_acc=*/true
    );
    ctx->params[w_pid].grad = ttnn::add(ctx->params[w_pid].grad, dw, std::nullopt, dram_mem());

    if (b_pid >= 0 && ctx->params[b_pid].allocated) {
        ttnn::Tensor dy_f32 = ttnn::typecast(dy_bf16, tt_m::DataType::FLOAT32, dram_mem());
        ttnn::Tensor db = ttnn::sum(dy_f32, 0, /*keepdim=*/true, dram_mem(), make_hifi4_fp32_cfg());
        // Pad row dim from 1 -> 32 so grad stays [32, N_p] TILE
        ttsl::SmallVector<std::array<uint32_t, 2>> pad_b = {{0u, 31u}, {0u, 0u}};
        ttnn::Tensor db_tile = ttnn::pad(db, pad_b, 0.0f, /*use_multicore=*/true, dram_mem());
        ctx->params[b_pid].grad = ttnn::add(ctx->params[b_pid].grad, db_tile, std::nullopt, dram_mem());
    }

    // dX[M_p, K_p] = dy[M_p, N_p] @ W[N_p, K_p]
    ttnn::Tensor dx = run_matmul_2d(
        ctx->device.get(), dy_g, ctx->params[w_pid].w_gemm, /*ta=*/false, /*tb=*/false,
        tt_m::DataType::BFLOAT16, ccfg_dx, /*fp32_acc=*/true
    );
    if (accum_dx) {
        dx_accum_bf16 = ttnn::add(dx_accum_bf16, dx, std::nullopt, dram_mem());
    } else {
        dx_accum_bf16 = std::move(dx);
    }
}

// RMSNorm forward (no gamma): out = x * rsqrt(sum(x^2)/D_logical + eps).
// Works identically even when x is zero-padded from D_logical to D_pad.
std::pair<ttnn::Tensor, ttnn::Tensor> rms_norm_fwd(
    const ttnn::Tensor& x_bf16,
    int d_logical,
    float eps
) {
    const auto ccfg = make_hifi4_fp32_cfg();
    ttnn::Tensor x_f32 = ttnn::typecast(x_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor x_sq = ttnn::square(x_f32, dram_mem());
    const float inv_d = 1.0f / static_cast<float>(d_logical);
    ttnn::Tensor mean_sq = ttnn::sum(x_sq, -1, /*keepdim=*/true, dram_mem(), ccfg, inv_d);
    ttnn::Tensor inv_rms = ttnn::rsqrt(ttnn::add(mean_sq, eps, std::nullopt, dram_mem()), false, dram_mem());
    ttnn::Tensor out_f32 = ttnn::multiply(x_f32, inv_rms, std::nullopt, dram_mem());
    return {ttnn::typecast(out_f32, tt_m::DataType::BFLOAT16, dram_mem()), inv_rms};
}

// RMSNorm backward: dx_out = dx_prev + d_out * inv_rms - x * (inv_rms^3 * dot(d_out, x) / D_logical)
ttnn::Tensor rms_norm_bwd_accum(
    const ttnn::Tensor& x_bf16,
    const ttnn::Tensor& inv_rms_f32,
    const ttnn::Tensor& d_out_bf16,
    const ttnn::Tensor& dx_prev_bf16,
    int d_logical
) {
    const auto ccfg = make_hifi4_fp32_cfg();
    ttnn::Tensor x_f32 = ttnn::typecast(x_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor do_f32 = ttnn::typecast(d_out_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor dxp_f32 = ttnn::typecast(dx_prev_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor dot_v = ttnn::sum(ttnn::multiply(do_f32, x_f32, std::nullopt, dram_mem()), -1, /*keepdim=*/true, dram_mem(), ccfg);
    ttnn::Tensor inv2 = ttnn::square(inv_rms_f32, dram_mem());
    ttnn::Tensor inv3 = ttnn::multiply(inv2, inv_rms_f32, std::nullopt, dram_mem());
    const float inv_d = 1.0f / static_cast<float>(d_logical);
    ttnn::Tensor scale = ttnn::multiply(ttnn::multiply(inv3, dot_v, std::nullopt, dram_mem()), inv_d, std::nullopt, dram_mem());
    ttnn::Tensor t1 = ttnn::multiply(do_f32, inv_rms_f32, std::nullopt, dram_mem());
    ttnn::Tensor t2 = ttnn::multiply(x_f32, scale, std::nullopt, dram_mem());
    ttnn::Tensor dx = ttnn::subtract(ttnn::add(dxp_f32, t1, std::nullopt, dram_mem()), t2, std::nullopt, dram_mem());
    return ttnn::typecast(dx, tt_m::DataType::BFLOAT16, dram_mem());
}

// Helper: extract row 0 of a [32, D] FP32 TILE param as [1, D] FP32 TILE
ttnn::Tensor row0_f32(const ParamTensor& p) {
    return slice_2d(p.f32, 0u, 0u, 1u, static_cast<uint32_t>(p.cols_pad));
}

// Helper: accumulate a [1, D] (or [BT, D] -> reduced) FP32 row grad into [32, D] param grad
void accum_row_grad_f32(ParamTensor& p, const ttnn::Tensor& g_1d_or_2d) {
    ttnn::Tensor g_f32 = (g_1d_or_2d.dtype() == tt_m::DataType::FLOAT32)
                             ? g_1d_or_2d
                             : ttnn::typecast(g_1d_or_2d, tt_m::DataType::FLOAT32, dram_mem());
    if (g_f32.logical_shape()[0] != 1u) {
        g_f32 = ttnn::sum(g_f32, 0, /*keepdim=*/true, dram_mem(), make_hifi4_fp32_cfg());
    }
    ttsl::SmallVector<std::array<uint32_t, 2>> pad_r = {{0u, 31u}, {0u, 0u}};
    ttnn::Tensor g_tile = ttnn::pad(g_f32, pad_r, 0.0f, /*use_multicore=*/true, dram_mem());
    p.grad = ttnn::add(p.grad, g_tile, std::nullopt, dram_mem());
}

// Zero rows [BT, BT_pad) of a 2D [BT_pad, D] tensor using a pre-made mask or slice/pad
ttnn::Tensor mask_bt_rows(const ttnn::Tensor& t, uint32_t bt, uint32_t bt_pad, uint32_t cols) {
    if (bt == bt_pad) return t;
    ttnn::Tensor valid = slice_2d(t, 0u, 0u, bt, cols);
    ttsl::SmallVector<std::array<uint32_t, 2>> pad_r = {{0u, bt_pad - bt}, {0u, 0u}};
    return ttnn::pad(valid, pad_r, 0.0f, /*use_multicore=*/true, dram_mem());
}

inline void load_bf16_to_f32_vec(const bfloat16* src, float* dst, int n) {
    static_assert(sizeof(bfloat16) == 2, "expected 16-bit bfloat16");
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(src);
    int i = 0;
#if defined(__AVX2__)
    for (; i + 7 < n; i += 8) {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u16 + i));
        __m256i shifted = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(shifted));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_bits_to_f32(u16[i]);
}

inline void store_f32_to_bf16_vec(const float* src, bfloat16* dst, int n) {
    uint16_t* u16 = reinterpret_cast<uint16_t*>(dst);
    int i = 0;
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256i round_base = _mm256_set1_epi32(0x7fff);
    for (; i + 7 < n; i += 8) {
        __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        __m256i bias = _mm256_add_epi32(round_base, _mm256_and_si256(_mm256_srli_epi32(u, 16), ones));
        __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
        __m256i packed = _mm256_packus_epi32(r, r);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(u16 + i), _mm256_castsi256_si128(packed));
    }
#endif
    for (; i < n; ++i) dst[i] = bfloat16(src[i]);
}

// Fast BT-blocked (4 queries reuse every K1/K2 row in L1!) zero-malloc AVX2+FMA LTM forward.
void ltm_cpu_fwd_block(
    int bt0,
    int bt1,
    int H,
    int G,
    int dpk,
    int dv,
    int top_m,
    int cand_w,
    int d_k_head,
    int d_k_tot,
    int d_v_tot,
    float inv_sqrt,
    int64_t slots_h,
    const float* k1,
    const float* k2,
    const float* vmem,
    const bfloat16* q_lt_bf,
    const float* q_lt_f32,
    bfloat16* r_lt_out_bf,
    float* r_lt_out_f32,
    int32_t* slot_out,
    uint16_t* i_out,
    uint16_t* j_out,
    float* w_out
) {
    constexpr int kBlk = 4;
    const int n_r = bt1 - bt0;
    float q1_stack[kBlk * 128], q2_stack[kBlk * 128];
    thread_local std::vector<float> q1_dyn, q2_dyn;
    float* q1_blk = q1_stack;
    float* q2_blk = q2_stack;
    if (dpk > 128) {
        if (static_cast<int>(q1_dyn.size()) < kBlk * dpk) {
            q1_dyn.resize(static_cast<size_t>(kBlk) * dpk);
            q2_dyn.resize(static_cast<size_t>(kBlk) * dpk);
        }
        q1_blk = q1_dyn.data();
        q2_blk = q2_dyn.data();
    }

    auto push_top = [](float* vals, int* idxs, int k_lim, int& cnt, float val, int idx) {
        if (cnt == k_lim && !better_pair(val, idx, vals[k_lim - 1], idxs[k_lim - 1])) return;
        int pos = (cnt < k_lim) ? cnt++ : (k_lim - 1);
        while (pos > 0 && better_pair(val, idx, vals[pos - 1], idxs[pos - 1])) {
            vals[pos] = vals[pos - 1];
            idxs[pos] = idxs[pos - 1];
            --pos;
        }
        vals[pos] = val;
        idxs[pos] = idx;
    };

    float t1v[kBlk][kMaxLtmTopM], t2v[kBlk][kMaxLtmTopM];
    int t1i[kBlk][kMaxLtmTopM], t2i[kBlk][kMaxLtmTopM];
    int c1_cnt[kBlk], c2_cnt[kBlk];
    float acc_stack[128];
    thread_local std::vector<float> acc_dyn;
    float* acc = (dv <= 128) ? acc_stack : (acc_dyn.resize(dv), acc_dyn.data());

    for (int h = 0; h < H; ++h) {
        for (int r = 0; r < n_r; ++r) {
            const size_t q_off = static_cast<size_t>(bt0 + r) * d_k_tot + h * d_k_head;
            if (q_lt_bf) {
                load_bf16_to_f32_vec(q_lt_bf + q_off, q1_blk + static_cast<size_t>(r) * dpk, dpk);
                load_bf16_to_f32_vec(q_lt_bf + q_off + dpk, q2_blk + static_cast<size_t>(r) * dpk, dpk);
            } else {
                std::memcpy(q1_blk + static_cast<size_t>(r) * dpk, q_lt_f32 + q_off, static_cast<size_t>(dpk) * sizeof(float));
                std::memcpy(q2_blk + static_cast<size_t>(r) * dpk, q_lt_f32 + q_off + dpk, static_cast<size_t>(dpk) * sizeof(float));
            }
            c1_cnt[r] = 0;
            c2_cnt[r] = 0;
        }

        const float* k1_h = k1 + static_cast<size_t>(h) * G * dpk;
        const float* k2_h = k2 + static_cast<size_t>(h) * G * dpk;
        const float* v_h = vmem + static_cast<size_t>(h) * static_cast<size_t>(slots_h) * dv;

#if defined(__AVX2__) && defined(__FMA__)
        if (dpk == 32 && (G % 4) == 0 && G <= 256) {
            auto hsum8_4 = [](__m256 a0, __m256 a1, __m256 a2, __m256 a3, float out[4]) {
                __m256 t01 = _mm256_hadd_ps(a0, a1);
                __m256 t23 = _mm256_hadd_ps(a2, a3);
                __m256 t   = _mm256_hadd_ps(t01, t23);
                __m128 sum = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
                _mm_storeu_ps(out, sum);
            };
            const __m256 vscale = _mm256_set1_ps(inv_sqrt);
            float s1_buf[256], s2_buf[256];
            for (int r = 0; r < n_r; ++r) {
                const float* q1r = q1_blk + static_cast<size_t>(r) * 32;
                const float* q2r = q2_blk + static_cast<size_t>(r) * 32;
                {
                    const __m256 q0 = _mm256_mul_ps(_mm256_loadu_ps(q1r), vscale);
                    const __m256 q1 = _mm256_mul_ps(_mm256_loadu_ps(q1r + 8), vscale);
                    const __m256 q2 = _mm256_mul_ps(_mm256_loadu_ps(q1r + 16), vscale);
                    const __m256 q3 = _mm256_mul_ps(_mm256_loadu_ps(q1r + 24), vscale);
                    for (int i = 0; i < G; i += 4) {
                        const float* p = k1_h + static_cast<size_t>(i) * 32;
                        __m256 a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p));
                        __m256 a1 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 32));
                        __m256 a2 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 64));
                        __m256 a3 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 96));
                        a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 8), a0);
                        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 40), a1);
                        a2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 72), a2);
                        a3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 104), a3);
                        a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 16), a0);
                        a1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 48), a1);
                        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 80), a2);
                        a3 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 112), a3);
                        a0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 24), a0);
                        a1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 56), a1);
                        a2 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 88), a2);
                        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 120), a3);
                        hsum8_4(a0, a1, a2, a3, s1_buf + i);
                    }
                }
                {
                    const __m256 q0 = _mm256_mul_ps(_mm256_loadu_ps(q2r), vscale);
                    const __m256 q1 = _mm256_mul_ps(_mm256_loadu_ps(q2r + 8), vscale);
                    const __m256 q2 = _mm256_mul_ps(_mm256_loadu_ps(q2r + 16), vscale);
                    const __m256 q3 = _mm256_mul_ps(_mm256_loadu_ps(q2r + 24), vscale);
                    for (int i = 0; i < G; i += 4) {
                        const float* p = k2_h + static_cast<size_t>(i) * 32;
                        __m256 a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(p));
                        __m256 a1 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 32));
                        __m256 a2 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 64));
                        __m256 a3 = _mm256_mul_ps(q0, _mm256_loadu_ps(p + 96));
                        a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 8), a0);
                        a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 40), a1);
                        a2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 72), a2);
                        a3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 104), a3);
                        a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 16), a0);
                        a1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 48), a1);
                        a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 80), a2);
                        a3 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 112), a3);
                        a0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 24), a0);
                        a1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 56), a1);
                        a2 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 88), a2);
                        a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 120), a3);
                        hsum8_4(a0, a1, a2, a3, s2_buf + i);
                    }
                }
                for (int i = 0; i < G; ++i) {
                    if (c1_cnt[r] < cand_w || s1_buf[i] >= t1v[r][cand_w - 1]) {
                        push_top(t1v[r], t1i[r], cand_w, c1_cnt[r], s1_buf[i], i);
                    }
                    if (c2_cnt[r] < cand_w || s2_buf[i] >= t2v[r][cand_w - 1]) {
                        push_top(t2v[r], t2i[r], cand_w, c2_cnt[r], s2_buf[i], i);
                    }
                }
            }
        } else
#endif
        for (int i = 0; i < G; ++i) {
            const float* k1_i = k1_h + static_cast<size_t>(i) * dpk;
            const float* k2_i = k2_h + static_cast<size_t>(i) * dpk;
            float p1[kBlk]{}, p2[kBlk]{};
#if defined(__AVX2__) && defined(__FMA__)
            __m256 a1[kBlk], a2[kBlk];
            for (int r = 0; r < kBlk; ++r) { a1[r] = _mm256_setzero_ps(); a2[r] = _mm256_setzero_ps(); }
            int d = 0;
            if (n_r == kBlk) {
                for (; d + 7 < dpk; d += 8) {
                    const __m256 kv1 = _mm256_loadu_ps(k1_i + d);
                    const __m256 kv2 = _mm256_loadu_ps(k2_i + d);
                    a1[0] = _mm256_fmadd_ps(_mm256_loadu_ps(q1_blk + 0 * dpk + d), kv1, a1[0]);
                    a2[0] = _mm256_fmadd_ps(_mm256_loadu_ps(q2_blk + 0 * dpk + d), kv2, a2[0]);
                    a1[1] = _mm256_fmadd_ps(_mm256_loadu_ps(q1_blk + 1 * dpk + d), kv1, a1[1]);
                    a2[1] = _mm256_fmadd_ps(_mm256_loadu_ps(q2_blk + 1 * dpk + d), kv2, a2[1]);
                    a1[2] = _mm256_fmadd_ps(_mm256_loadu_ps(q1_blk + 2 * dpk + d), kv1, a1[2]);
                    a2[2] = _mm256_fmadd_ps(_mm256_loadu_ps(q2_blk + 2 * dpk + d), kv2, a2[2]);
                    a1[3] = _mm256_fmadd_ps(_mm256_loadu_ps(q1_blk + 3 * dpk + d), kv1, a1[3]);
                    a2[3] = _mm256_fmadd_ps(_mm256_loadu_ps(q2_blk + 3 * dpk + d), kv2, a2[3]);
                }
            } else {
                for (; d + 7 < dpk; d += 8) {
                    const __m256 kv1 = _mm256_loadu_ps(k1_i + d);
                    const __m256 kv2 = _mm256_loadu_ps(k2_i + d);
                    for (int r = 0; r < n_r; ++r) {
                        a1[r] = _mm256_fmadd_ps(_mm256_loadu_ps(q1_blk + static_cast<size_t>(r) * dpk + d), kv1, a1[r]);
                        a2[r] = _mm256_fmadd_ps(_mm256_loadu_ps(q2_blk + static_cast<size_t>(r) * dpk + d), kv2, a2[r]);
                    }
                }
            }
            for (int r = 0; r < n_r; ++r) {
                __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(a1[r]), _mm256_extractf128_ps(a1[r], 1));
                h1 = _mm_add_ps(h1, _mm_movehl_ps(h1, h1));
                h1 = _mm_add_ss(h1, _mm_shuffle_ps(h1, h1, 1));
                p1[r] = _mm_cvtss_f32(h1);
                __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(a2[r]), _mm256_extractf128_ps(a2[r], 1));
                h2 = _mm_add_ps(h2, _mm_movehl_ps(h2, h2));
                h2 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
                p2[r] = _mm_cvtss_f32(h2);
                for (int dt = d; dt < dpk; ++dt) {
                    p1[r] += q1_blk[static_cast<size_t>(r) * dpk + dt] * k1_i[dt];
                    p2[r] += q2_blk[static_cast<size_t>(r) * dpk + dt] * k2_i[dt];
                }
            }
#else
            for (int r = 0; r < n_r; ++r) {
                const float* q1r = q1_blk + static_cast<size_t>(r) * dpk;
                const float* q2r = q2_blk + static_cast<size_t>(r) * dpk;
                float s1 = 0.0f, s2 = 0.0f;
                for (int d = 0; d < dpk; ++d) { s1 += q1r[d] * k1_i[d]; s2 += q2r[d] * k2_i[d]; }
                p1[r] = s1; p2[r] = s2;
            }
#endif
            for (int r = 0; r < n_r; ++r) {
                push_top(t1v[r], t1i[r], cand_w, c1_cnt[r], p1[r] * inv_sqrt, i);
                push_top(t2v[r], t2i[r], cand_w, c2_cnt[r], p2[r] * inv_sqrt, i);
            }
        }

        for (int r = 0; r < n_r; ++r) {
            const int bt = bt0 + r;
            float sel_sc[kMaxLtmTopM];
            int sel_sl[kMaxLtmTopM], sel_i[kMaxLtmTopM], sel_j[kMaxLtmTopM];
            int m_cnt = 0;
            for (int ca = 0; ca < c1_cnt[r]; ++ca) {
                const float tv1 = t1v[r][ca];
                const int ti1g = t1i[r][ca] * G;
                if (m_cnt == top_m && tv1 + t2v[r][0] < sel_sc[top_m - 1]) break;
                for (int cb = 0; cb < c2_cnt[r]; ++cb) {
                    const float sc = tv1 + t2v[r][cb];
                    const int sl = ti1g + t2i[r][cb];
                    if (m_cnt == top_m && !better_pair(sc, sl, sel_sc[top_m - 1], sel_sl[top_m - 1])) {
                        if (sc < sel_sc[top_m - 1]) break;
                        continue;
                    }
                    int pos = (m_cnt < top_m) ? m_cnt++ : (top_m - 1);
                    while (pos > 0 && better_pair(sc, sl, sel_sc[pos - 1], sel_sl[pos - 1])) {
                        sel_sc[pos] = sel_sc[pos - 1];
                        sel_sl[pos] = sel_sl[pos - 1];
                        sel_i[pos] = sel_i[pos - 1];
                        sel_j[pos] = sel_j[pos - 1];
                        --pos;
                    }
                    sel_sc[pos] = sc; sel_sl[pos] = sl;
                    sel_i[pos] = t1i[r][ca]; sel_j[pos] = t2i[r][cb];
                }
            }
            float max_s = -FLT_MAX;
            for (int a = 0; a < top_m; ++a) max_s = std::max(max_s, sel_sc[a]);
            float sum_e = 0.0f;
            float w_loc[kMaxLtmTopM];
            for (int a = 0; a < top_m; ++a) {
                w_loc[a] = std::exp(sel_sc[a] - max_s);
                sum_e += w_loc[a];
            }
            const float inv_e = 1.0f / sum_e;
            const size_t mb = (static_cast<size_t>(bt) * H + h) * top_m;
            for (int a = 0; a < top_m; ++a) {
                w_loc[a] *= inv_e;
                if (slot_out) slot_out[mb + a] = sel_sl[a];
                if (i_out) i_out[mb + a] = static_cast<uint16_t>(sel_i[a]);
                if (j_out) j_out[mb + a] = static_cast<uint16_t>(sel_j[a]);
                if (w_out) w_out[mb + a] = w_loc[a];
            }
            const size_t o_off = static_cast<size_t>(bt) * d_v_tot + h * dv;
            const float* v_ptrs[kMaxLtmTopM];
            for (int a = 0; a < top_m; ++a) v_ptrs[a] = v_h + static_cast<size_t>(sel_sl[a]) * dv;
            int d = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; d + 7 < dv; d += 8) {
                __m256 va_sum = _mm256_setzero_ps();
                for (int a = 0; a < top_m; ++a) {
                    va_sum = _mm256_fmadd_ps(_mm256_set1_ps(w_loc[a]), _mm256_loadu_ps(v_ptrs[a] + d), va_sum);
                }
                _mm256_storeu_ps(acc + d, va_sum);
            }
#endif
            for (; d < dv; ++d) {
                float s = 0.0f;
                for (int a = 0; a < top_m; ++a) s += w_loc[a] * v_ptrs[a][d];
                acc[d] = s;
            }
            if (r_lt_out_bf) {
                store_f32_to_bf16_vec(acc, r_lt_out_bf + o_off, dv);
            } else {
                std::memcpy(r_lt_out_f32 + o_off, acc, static_cast<size_t>(dv) * sizeof(float));
            }
        }
    }
}

struct LtmFwdJob {
    int BT = 0, n_blks = 0;
    int H = 0, G = 0, dpk = 0, dv = 0, top_m = 0, cand_w = 0;
    int d_k_head = 0, d_k_tot = 0, d_v_tot = 0;
    float inv_sqrt = 0.0f;
    int64_t slots_h = 0;
    const float* k1 = nullptr;
    const float* k2 = nullptr;
    const float* vmem = nullptr;
    const bfloat16* q_lt_bf = nullptr;
    const float* q_lt_f32 = nullptr;
    bfloat16* r_lt_out_bf = nullptr;
    float* r_lt_out_f32 = nullptr;
    int32_t* slot_out = nullptr;
    uint16_t* i_out = nullptr;
    uint16_t* j_out = nullptr;
    float* w_out = nullptr;
    std::atomic<int> next_blk{0};

    void operator()(int /*wid*/, int /*mode*/) {
        constexpr int kBlk = 4;
        constexpr int kGrain = 8; // 8 * 4 = 32 tokens per atomic grab
        for (;;) {
            const int b0 = next_blk.fetch_add(kGrain, std::memory_order_relaxed);
            if (b0 >= n_blks) break;
            const int b1 = std::min(n_blks, b0 + kGrain);
            for (int blk = b0; blk < b1; ++blk) {
                const int bt0 = blk * kBlk;
                const int bt1 = std::min(BT, bt0 + kBlk);
                ltm_cpu_fwd_block(bt0, bt1, H, G, dpk, dv, top_m, cand_w, d_k_head, d_k_tot, d_v_tot,
                                  inv_sqrt, slots_h, k1, k2, vmem, q_lt_bf, q_lt_f32,
                                  r_lt_out_bf, r_lt_out_f32, slot_out, i_out, j_out, w_out);
            }
        }
    }
};

void fill_ltm_fwd_job(
    LtmFwdJob& job,
    OsaiQuartzTtCtx* ctx,
    int BT,
    const bfloat16* q_lt_bf,
    const float* q_lt_f32,
    bfloat16* r_lt_out_bf,
    float* r_lt_out_f32,
    int32_t* slot_out,
    uint16_t* i_out,
    uint16_t* j_out,
    float* w_out
) {
    job.BT = BT;
    job.n_blks = (BT + 3) / 4;
    job.H = ctx->cfg.h_lt;
    job.G = ctx->cfg.ltm_grid;
    job.dpk = ctx->d_pk_h;
    job.dv = ctx->d_v_lt;
    job.top_m = ctx->cfg.ltm_top_m;
    job.cand_w = ctx->cand_w;
    job.d_k_head = 2 * job.dpk;
    job.d_k_tot = job.H * job.d_k_head;
    job.d_v_tot = job.H * job.dv;
    job.inv_sqrt = 1.0f / std::sqrt(static_cast<float>(job.dpk));
    job.slots_h = static_cast<int64_t>(job.G) * job.G;
    job.k1 = ctx->params[OQTT_PARAM_LTM_K1].host_f32.data();
    job.k2 = ctx->params[OQTT_PARAM_LTM_K2].host_f32.data();
    job.vmem = ctx->params[OQTT_PARAM_LTM_VMEM].host_f32.data();
    job.q_lt_bf = q_lt_bf;
    job.q_lt_f32 = q_lt_f32;
    job.r_lt_out_bf = r_lt_out_bf;
    job.r_lt_out_f32 = r_lt_out_f32;
    job.slot_out = slot_out;
    job.i_out = i_out;
    job.j_out = j_out;
    job.w_out = w_out;
    job.next_blk.store(0, std::memory_order_relaxed);
}

void ltm_cpu_fwd_impl(
    OsaiQuartzTtCtx* ctx,
    int BT,
    const bfloat16* q_lt_bf,
    const float* q_lt_f32,
    bfloat16* r_lt_out_bf,
    float* r_lt_out_f32,
    int32_t* slot_out,
    uint16_t* i_out,
    uint16_t* j_out,
    float* w_out
) {
    LtmFwdJob job;
    fill_ltm_fwd_job(job, ctx, BT, q_lt_bf, q_lt_f32, r_lt_out_bf, r_lt_out_f32, slot_out, i_out, j_out, w_out);
    if (BT < 64 || get_pool().size() <= 1) {
        job(0, 0);
        return;
    }
    bool async = get_pool().submit_workers_async(&job);
    if (async) {
        job(-1, 0);
        get_pool().wait_async();
    }
}

void ltm_cpu_fwd(
    OsaiQuartzTtCtx* ctx,
    int BT,
    const float* q_lt,
    float* r_lt_out,
    int32_t* slot_out,
    uint16_t* i_out,
    uint16_t* j_out,
    float* w_out
) {
    ltm_cpu_fwd_impl(ctx, BT, nullptr, q_lt, nullptr, r_lt_out, slot_out, i_out, j_out, w_out);
}

// 2-Phase Deadlock-Free AVX2+FMA LTM Backward:
//   Phase 1 (dynamic across all workers): dw, dot_wdw, scaled_buf, and d_qlt_bf (zero contention!)
//   Phase 2 (2 * H contention-free workers): H threads scatter dV_mem, H threads scatter dK1 & dK2!
struct LtmBwdJob {
    int BT = 0, H = 0, G = 0, dpk = 0, dv = 0, top_m = 0;
    int d_k_head = 0, d_k_tot = 0, d_v_tot = 0;
    float inv_sqrt = 0.0f;
    int64_t slots_h = 0;
    const float* k1 = nullptr;
    const float* k2 = nullptr;
    const float* vmem = nullptr;
    const bfloat16* q_lt_bf = nullptr;
    const int32_t* slot_in = nullptr;
    const uint16_t* i_in = nullptr;
    const uint16_t* j_in = nullptr;
    const float* w_in = nullptr;
    const bfloat16* d_rlt_bf = nullptr;
    bfloat16* d_qlt_bf = nullptr;
    float* dk1_acc = nullptr;
    float* dk2_acc = nullptr;
    float* dvmem_acc = nullptr;
    float* scaled_buf = nullptr;
    int n_participants = 1;
    std::atomic<int> next_bt{0};
    std::atomic<int> p1_done{0};
    std::atomic<int> next_p2{0};

    void run_p1_row(int bt) {
        float dr_stack[128], dq_stack[256];
        thread_local std::vector<float> dr_dyn, dq_dyn;
        float* drp = (dv <= 128) ? dr_stack : (dr_dyn.resize(dv), dr_dyn.data());
        float* dqp = (d_k_head <= 256) ? dq_stack : (dq_dyn.resize(d_k_head), dq_dyn.data());

        for (int h = 0; h < H; ++h) {
            const size_t mb = (static_cast<size_t>(bt) * H + h) * top_m;
            const size_t q_off = static_cast<size_t>(bt) * d_k_tot + h * d_k_head;
            const size_t dr_off = static_cast<size_t>(bt) * d_v_tot + h * dv;
            const float* k1_h = k1 + static_cast<size_t>(h) * G * dpk;
            const float* k2_h = k2 + static_cast<size_t>(h) * G * dpk;
            const float* v_h = vmem + static_cast<size_t>(h) * static_cast<size_t>(slots_h) * dv;
            load_bf16_to_f32_vec(d_rlt_bf + dr_off, drp, dv);

            float dw[kMaxLtmTopM];
            float dot_wdw = 0.0f;
            for (int a = 0; a < top_m; ++a) {
                const int sl = slot_in[mb + a];
                const float wa = w_in[mb + a];
                const float* v_r = v_h + static_cast<size_t>(sl) * dv;
                float p = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                __m256 av = _mm256_setzero_ps();
                int d = 0;
                for (; d + 7 < dv; d += 8) av = _mm256_fmadd_ps(_mm256_loadu_ps(drp + d), _mm256_loadu_ps(v_r + d), av);
                __m128 hh = _mm_add_ps(_mm256_castps256_ps128(av), _mm256_extractf128_ps(av, 1));
                hh = _mm_add_ps(hh, _mm_movehl_ps(hh, hh));
                hh = _mm_add_ss(hh, _mm_shuffle_ps(hh, hh, 1));
                p = _mm_cvtss_f32(hh);
                for (; d < dv; ++d) p += drp[d] * v_r[d];
#else
                for (int d = 0; d < dv; ++d) p += drp[d] * v_r[d];
#endif
                dw[a] = p;
                dot_wdw += wa * p;
            }
            float sc_loc[kMaxLtmTopM];
            for (int a = 0; a < top_m; ++a) {
                sc_loc[a] = w_in[mb + a] * (dw[a] - dot_wdw) * inv_sqrt;
                scaled_buf[mb + a] = sc_loc[a];
            }
            int d = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; d + 7 < dpk; d += 8) {
                __m256 s1 = _mm256_setzero_ps();
                __m256 s2 = _mm256_setzero_ps();
                for (int a = 0; a < top_m; ++a) {
                    const __m256 scv = _mm256_set1_ps(sc_loc[a]);
                    const int ii = static_cast<int>(i_in[mb + a]);
                    const int jj = static_cast<int>(j_in[mb + a]);
                    s1 = _mm256_fmadd_ps(scv, _mm256_loadu_ps(k1_h + static_cast<size_t>(ii) * dpk + d), s1);
                    s2 = _mm256_fmadd_ps(scv, _mm256_loadu_ps(k2_h + static_cast<size_t>(jj) * dpk + d), s2);
                }
                _mm256_storeu_ps(dqp + d, s1);
                _mm256_storeu_ps(dqp + dpk + d, s2);
            }
#endif
            for (; d < dpk; ++d) {
                float s1 = 0.0f, s2 = 0.0f;
                for (int a = 0; a < top_m; ++a) {
                    const int ii = static_cast<int>(i_in[mb + a]);
                    const int jj = static_cast<int>(j_in[mb + a]);
                    s1 += sc_loc[a] * k1_h[static_cast<size_t>(ii) * dpk + d];
                    s2 += sc_loc[a] * k2_h[static_cast<size_t>(jj) * dpk + d];
                }
                dqp[d] = s1;
                dqp[dpk + d] = s2;
            }
            store_f32_to_bf16_vec(dqp, d_qlt_bf + q_off, d_k_head);
        }
    }

    void run_p2_task(int task_id) {
        if (task_id < H) {
            const int h = task_id;
            float* dv_h = dvmem_acc + static_cast<size_t>(h) * static_cast<size_t>(slots_h) * dv;
            float dr_stack[128];
            thread_local std::vector<float> dr_dyn;
            float* drp = (dv <= 128) ? dr_stack : (dr_dyn.resize(dv), dr_dyn.data());
            for (int bt = 0; bt < BT; ++bt) {
                const size_t mb = (static_cast<size_t>(bt) * H + h) * top_m;
                const size_t dr_off = static_cast<size_t>(bt) * d_v_tot + h * dv;
                load_bf16_to_f32_vec(d_rlt_bf + dr_off, drp, dv);
                for (int a = 0; a < top_m; ++a) {
                    const int sl = slot_in[mb + a];
                    const float wa = w_in[mb + a];
                    float* dv_r = dv_h + static_cast<size_t>(sl) * dv;
                    int d = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 wv = _mm256_set1_ps(wa);
                    for (; d + 7 < dv; d += 8) {
                        _mm256_storeu_ps(dv_r + d, _mm256_fmadd_ps(wv, _mm256_loadu_ps(drp + d), _mm256_loadu_ps(dv_r + d)));
                    }
#endif
                    for (; d < dv; ++d) dv_r[d] += wa * drp[d];
                }
            }
        } else {
            const int h = task_id - H;
            float* dk1_h = dk1_acc + static_cast<size_t>(h) * G * dpk;
            float* dk2_h = dk2_acc + static_cast<size_t>(h) * G * dpk;
            float q_stack[256];
            thread_local std::vector<float> q_dyn;
            float* qp = (d_k_head <= 256) ? q_stack : (q_dyn.resize(d_k_head), q_dyn.data());
            for (int bt = 0; bt < BT; ++bt) {
                const size_t mb = (static_cast<size_t>(bt) * H + h) * top_m;
                const size_t q_off = static_cast<size_t>(bt) * d_k_tot + h * d_k_head;
                load_bf16_to_f32_vec(q_lt_bf + q_off, qp, d_k_head);
                for (int a = 0; a < top_m; ++a) {
                    const float sc = scaled_buf[mb + a];
                    const int ii = static_cast<int>(i_in[mb + a]);
                    const int jj = static_cast<int>(j_in[mb + a]);
                    float* dk1_r = dk1_h + static_cast<size_t>(ii) * dpk;
                    float* dk2_r = dk2_h + static_cast<size_t>(jj) * dpk;
                    int d = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 scv = _mm256_set1_ps(sc);
                    for (; d + 7 < dpk; d += 8) {
                        _mm256_storeu_ps(dk1_r + d, _mm256_fmadd_ps(scv, _mm256_loadu_ps(qp + d), _mm256_loadu_ps(dk1_r + d)));
                        _mm256_storeu_ps(dk2_r + d, _mm256_fmadd_ps(scv, _mm256_loadu_ps(qp + dpk + d), _mm256_loadu_ps(dk2_r + d)));
                    }
#endif
                    for (; d < dpk; ++d) {
                        dk1_r[d] += sc * qp[d];
                        dk2_r[d] += sc * qp[dpk + d];
                    }
                }
            }
        }
    }

    void operator()(int /*wid*/, int /*mode*/) {
        constexpr int kGrain = 32;
        for (;;) {
            const int b0 = next_bt.fetch_add(kGrain, std::memory_order_relaxed);
            if (b0 >= BT) break;
            const int b1 = std::min(BT, b0 + kGrain);
            for (int bt = b0; bt < b1; ++bt) run_p1_row(bt);
        }
        p1_done.fetch_add(1, std::memory_order_release);
        while (p1_done.load(std::memory_order_acquire) < n_participants) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
        const int total_p2 = 2 * H;
        for (;;) {
            const int t = next_p2.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_p2) break;
            run_p2_task(t);
        }
    }
};

void fill_ltm_bwd_job(
    LtmBwdJob& job,
    OsaiQuartzTtCtx* ctx,
    int BT,
    const bfloat16* q_lt_bf,
    const int32_t* slot_in,
    const uint16_t* i_in,
    const uint16_t* j_in,
    const float* w_in,
    const bfloat16* d_rlt_bf,
    bfloat16* d_qlt_bf,
    std::vector<float>& dk1_acc,
    std::vector<float>& dk2_acc,
    std::vector<float>& dvmem_acc,
    std::vector<float>& scaled_buf
) {
    job.BT = BT;
    job.H = ctx->cfg.h_lt;
    job.G = ctx->cfg.ltm_grid;
    job.dpk = ctx->d_pk_h;
    job.dv = ctx->d_v_lt;
    job.top_m = ctx->cfg.ltm_top_m;
    job.d_k_head = 2 * job.dpk;
    job.d_k_tot = job.H * job.d_k_head;
    job.d_v_tot = job.H * job.dv;
    job.inv_sqrt = 1.0f / std::sqrt(static_cast<float>(job.dpk));
    job.slots_h = static_cast<int64_t>(job.G) * job.G;
    job.k1 = ctx->params[OQTT_PARAM_LTM_K1].host_f32.data();
    job.k2 = ctx->params[OQTT_PARAM_LTM_K2].host_f32.data();
    job.vmem = ctx->params[OQTT_PARAM_LTM_VMEM].host_f32.data();
    job.q_lt_bf = q_lt_bf;
    job.slot_in = slot_in;
    job.i_in = i_in;
    job.j_in = j_in;
    job.w_in = w_in;
    job.d_rlt_bf = d_rlt_bf;
    job.d_qlt_bf = d_qlt_bf;
    job.dk1_acc = dk1_acc.data();
    job.dk2_acc = dk2_acc.data();
    job.dvmem_acc = dvmem_acc.data();
    scaled_buf.resize(static_cast<size_t>(BT) * job.H * job.top_m);
    job.scaled_buf = scaled_buf.data();
    job.next_bt.store(0, std::memory_order_relaxed);
    job.p1_done.store(0, std::memory_order_relaxed);
    job.next_p2.store(0, std::memory_order_relaxed);
}

void ltm_cpu_bwd_bf16(
    OsaiQuartzTtCtx* ctx,
    int BT,
    const bfloat16* q_lt_bf,
    const int32_t* slot_in,
    const uint16_t* i_in,
    const uint16_t* j_in,
    const float* w_in,
    const bfloat16* d_rlt_bf,
    bfloat16* d_qlt_bf,
    std::vector<float>& dk1_acc,
    std::vector<float>& dk2_acc,
    std::vector<float>& dvmem_acc
) {
    thread_local std::vector<float> scaled_buf;
    LtmBwdJob job;
    fill_ltm_bwd_job(job, ctx, BT, q_lt_bf, slot_in, i_in, j_in, w_in, d_rlt_bf, d_qlt_bf,
                     dk1_acc, dk2_acc, dvmem_acc, scaled_buf);
    const int nw = get_pool().num_workers();
    if (nw <= 0 || BT < 64) {
        job.n_participants = 1;
        job(0, 0);
        return;
    }
    job.n_participants = nw + 1;
    bool async = get_pool().submit_workers_async(&job);
    if (async) {
        job(-1, 0);
        get_pool().wait_async();
    }
}

void ensure_small_caches(OsaiQuartzTtCtx* ctx) {
    if (!ctx->small_cache_dirty) return;
    const uint32_t d_z = static_cast<uint32_t>(ctx->cfg.d_z);
    const uint32_t d_v = static_cast<uint32_t>(ctx->cfg.d_v);
    const auto& we_h = ctx->params[OQTT_PARAM_W_E].host_f32;
    std::vector<float> we_z(ctx->d_z_p, 0.0f), we_v(ctx->d_v_p, 0.0f);
    for (uint32_t i = 0; i < d_z; ++i) we_z[i] = we_h[i];
    for (uint32_t i = 0; i < d_v; ++i) we_v[i] = we_h[d_z + i];
    ctx->cached_we_z_col_f32 = upload_f32_2d(ctx->device.get(), we_z.data(), ctx->d_z_p, 1u, ctx->d_z_p, 32u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    ctx->cached_we_v_col_f32 = upload_f32_2d(ctx->device.get(), we_v.data(), ctx->d_v_p, 1u, ctx->d_v_p, 32u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    ctx->cached_we_z_row_f32 = upload_f32_2d(ctx->device.get(), we_z.data(), 1u, ctx->d_z_p, 1u, ctx->d_z_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    ctx->cached_we_v_row_f32 = upload_f32_2d(ctx->device.get(), we_v.data(), 1u, ctx->d_v_p, 1u, ctx->d_v_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);

    const auto& wp_h = ctx->params[OQTT_PARAM_W_POP].host_f32;
    ctx->cached_w_pop_col_f32 = upload_f32_2d(ctx->device.get(), wp_h.data(), d_z, 1u, ctx->d_z_p, 32u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    ctx->cached_w_pop_row_f32 = upload_f32_2d(ctx->device.get(), wp_h.data(), 1u, d_z, 1u, ctx->d_z_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);

    const int ns = ctx->cfg.n_scales;
    const auto& smix = ctx->params[OQTT_PARAM_SCALE_MIX].host_f32;
    ctx->cached_smix_bf16.resize(static_cast<size_t>(ns));
    ctx->cached_smix_f32.resize(static_cast<size_t>(ns));
    for (int s = 0; s < ns; ++s) {
        std::vector<float> mr(ctx->d_mem_p, 0.0f);
        for (int d = 0; d < ctx->cfg.d_mem; ++d) mr[d] = smix[static_cast<size_t>(s) * ctx->cfg.d_mem + d];
        ctx->cached_smix_bf16[s] = upload_bf16_2d(ctx->device.get(), mr.data(), 1u, ctx->d_mem_p, 1u, ctx->d_mem_p, tt_m::Layout::TILE);
        ctx->cached_smix_f32[s] = upload_f32_2d(ctx->device.get(), mr.data(), 1u, ctx->d_mem_p, 1u, ctx->d_mem_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
    }
    ctx->small_cache_dirty = false;
}

void ensure_bt_caches(OsaiQuartzTtCtx* ctx, int BT, uint32_t BT_p) {
    if (ctx->cached_bt_p == BT_p && !ctx->cached_phase_full.empty()) return;
    std::vector<float> bt_mask_v(BT_p, 0.0f);
    for (int bt = 0; bt < BT; ++bt) bt_mask_v[bt] = 1.0f;
    ctx->cached_bt_mask_col = upload_f32_2d(ctx->device.get(), bt_mask_v.data(), BT_p, 1u, BT_p, 1u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);

    const uint32_t d_ph = static_cast<uint32_t>(ctx->cfg.d_phase);
    ctx->cached_phase_full.resize(static_cast<size_t>(ctx->cfg.k_max));
    for (int k = 0; k < ctx->cfg.k_max; ++k) {
        std::vector<bfloat16> ph_row(d_ph);
        for (uint32_t i = 0; i < d_ph; ++i) ph_row[i] = bfloat16(clock_phase_val(static_cast<int>(i), static_cast<int>(d_ph), k, ctx->cfg.k_max));
        std::vector<bfloat16> ph_full(static_cast<size_t>(BT_p) * d_ph);
        for (uint32_t r = 0; r < BT_p; ++r) {
            std::memcpy(ph_full.data() + static_cast<size_t>(r) * d_ph, ph_row.data(), d_ph * sizeof(bfloat16));
        }
        ctx->cached_phase_full[k] = upload_bf16_vec_2d(ctx->device.get(), std::move(ph_full), BT_p, d_ph, tt_m::Layout::TILE);
    }
    ctx->cached_bt_p = BT_p;
}

void ltm_cpu_bwd(
    OsaiQuartzTtCtx* ctx,
    int BT,
    const float* q_lt,
    const int32_t* slot_in,
    const uint16_t* i_in,
    const uint16_t* j_in,
    const float* w_in,
    const float* d_rlt_raw,
    float* d_qlt_out,
    std::vector<float>& dk1_acc,
    std::vector<float>& dk2_acc,
    std::vector<float>& dvmem_acc
) {
    const int H = ctx->cfg.h_lt;
    const int G = ctx->cfg.ltm_grid;
    const int dpk = ctx->d_pk_h;
    const int dv = ctx->d_v_lt;
    const int top_m = ctx->cfg.ltm_top_m;
    const int d_k_head = 2 * dpk;
    const int d_k_tot = H * d_k_head;
    const int d_v_tot = H * dv;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dpk));
    const int64_t slots_h = static_cast<int64_t>(G) * G;

    const float* k1 = ctx->params[OQTT_PARAM_LTM_K1].host_f32.data();
    const float* k2 = ctx->params[OQTT_PARAM_LTM_K2].host_f32.data();
    const float* vmem = ctx->params[OQTT_PARAM_LTM_VMEM].host_f32.data();

    // Parallel per-head (zero atomic contention across heads!)
    parallel_for_range(H, 2, [&](int h) {
        const float* k1_h = k1 + static_cast<size_t>(h) * G * dpk;
        const float* k2_h = k2 + static_cast<size_t>(h) * G * dpk;
        const float* v_h = vmem + static_cast<size_t>(h) * static_cast<size_t>(slots_h) * dv;
        float* dk1_h = dk1_acc.data() + static_cast<size_t>(h) * G * dpk;
        float* dk2_h = dk2_acc.data() + static_cast<size_t>(h) * G * dpk;
        float* dv_h = dvmem_acc.data() + static_cast<size_t>(h) * static_cast<size_t>(slots_h) * dv;

        for (int bt = 0; bt < BT; ++bt) {
            const size_t mb = (static_cast<size_t>(bt) * H + h) * top_m;
            const float* q_row = q_lt + static_cast<size_t>(bt) * d_k_tot + h * d_k_head;
            const float* dr_row = d_rlt_raw + static_cast<size_t>(bt) * d_v_tot + h * dv;
            float* dq_row = d_qlt_out + static_cast<size_t>(bt) * d_k_tot + h * d_k_head;

            float dw[kMaxLtmTopM];
            float dot_wdw = 0.0f;
            for (int a = 0; a < top_m; ++a) {
                const int sl = slot_in[mb + a];
                const float wa = w_in[mb + a];
                const float* v_r = v_h + static_cast<size_t>(sl) * dv;
                float p = 0.0f;
                for (int d = 0; d < dv; ++d) p += dr_row[d] * v_r[d];
                dw[a] = p;
                dot_wdw += wa * p;
            }
            for (int d = 0; d < d_k_head; ++d) dq_row[d] = 0.0f;
            for (int a = 0; a < top_m; ++a) {
                const int sl = slot_in[mb + a];
                const int ii = static_cast<int>(i_in[mb + a]);
                const int jj = static_cast<int>(j_in[mb + a]);
                const float wa = w_in[mb + a];
                const float scaled = wa * (dw[a] - dot_wdw) * inv_sqrt;
                float* dv_r = dv_h + static_cast<size_t>(sl) * dv;
                for (int d = 0; d < dv; ++d) dv_r[d] += wa * dr_row[d];
                const float* k1_r = k1_h + static_cast<size_t>(ii) * dpk;
                const float* k2_r = k2_h + static_cast<size_t>(jj) * dpk;
                float* dk1_r = dk1_h + static_cast<size_t>(ii) * dpk;
                float* dk2_r = dk2_h + static_cast<size_t>(jj) * dpk;
                for (int d = 0; d < dpk; ++d) {
                    dq_row[d] += scaled * k1_r[d];
                    dq_row[dpk + d] += scaled * k2_r[d];
                    dk1_r[d] += scaled * q_row[d];
                    dk2_r[d] += scaled * q_row[dpk + d];
                }
            }
        }
    });
}

// 100% On-device Product-Key Sparse Top-m LTM Forward (ttnn::matmul + ttnn::topk + ttnn::embedding)
void ltm_device_fwd(
    OsaiQuartzTtCtx* ctx,
    int BT,
    uint32_t BT_p,
    const ttnn::Tensor& q_lt_bf16,
    TickCache& tk
) {
    ensure_ltm_views(ctx);
    const uint32_t H = static_cast<uint32_t>(ctx->cfg.h_lt);
    const uint32_t G = static_cast<uint32_t>(ctx->cfg.ltm_grid);
    const uint32_t G_p = ctx->g_pad;
    const uint32_t dpk = static_cast<uint32_t>(ctx->d_pk_h);
    const uint32_t dpk_p = ctx->d_pk_h_p;
    const uint32_t dv = static_cast<uint32_t>(ctx->d_v_lt);
    const uint32_t dv_p = ctx->d_v_lt_p;
    const uint32_t cw = static_cast<uint32_t>(ctx->cand_w);
    const uint32_t top_m = static_cast<uint32_t>(ctx->cfg.ltm_top_m);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dpk));
    const auto ccfg = make_hifi4_fp32_cfg();

    // Split q_lt [BT_p, H*2*dpk] -> q1, q2 each [1, H, BT_p, dpk_p]
    std::vector<ttnn::Tensor> q1_heads, q2_heads;
    q1_heads.reserve(H);
    q2_heads.reserve(H);
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t c0 = h * 2u * dpk;
        ttnn::Tensor q1h = slice_2d(q_lt_bf16, 0u, c0, BT_p, c0 + dpk);
        ttnn::Tensor q2h = slice_2d(q_lt_bf16, 0u, c0 + dpk, BT_p, c0 + 2u * dpk);
        if (dpk_p != dpk) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pad_q = {{0u, 0u}, {0u, dpk_p - dpk}};
            q1h = ttnn::pad(q1h, pad_q, 0.0f, true, dram_mem());
            q2h = ttnn::pad(q2h, pad_q, 0.0f, true, dram_mem());
        }
        q1_heads.push_back(ttnn::reshape(q1h, tt_m::Shape({1u, 1u, BT_p, dpk_p}), dram_mem()));
        q2_heads.push_back(ttnn::reshape(q2h, tt_m::Shape({1u, 1u, BT_p, dpk_p}), dram_mem()));
    }
    ttnn::Tensor q1_4d = (H > 1u) ? ttnn::concat(q1_heads, 1, dram_mem()) : q1_heads[0];
    ttnn::Tensor q2_4d = (H > 1u) ? ttnn::concat(q2_heads, 1, dram_mem()) : q2_heads[0];

    // Batched scoring on Tensix: [1, H, BT_p, dpk_p] @ [1, H, dpk_p, G_p] -> [1, H, BT_p, G_p]
    ttnn::Tensor s1 = ttnn::matmul(q1_4d, ctx->ltm_k1_b_f32, false, false, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
    ttnn::Tensor s2 = ttnn::matmul(q2_4d, ctx->ltm_k2_b_f32, false, false, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
    s1 = ttnn::multiply(s1, inv_sqrt, std::nullopt, dram_mem());
    s2 = ttnn::multiply(s2, inv_sqrt, std::nullopt, dram_mem());
    if (G_p != G) {
        ttnn::Tensor mask_row = slice_2d(ctx->ltm_col_mask_bf16, 0u, 0u, 1u, G_p);
        s1 = ttnn::add(s1, mask_row, std::nullopt, dram_mem());
        s2 = ttnn::add(s2, mask_row, std::nullopt, dram_mem());
    }

    // ttnn::topk on dim=-1 for cand_w
    auto tk1 = ttnn::topk(s1, cw, -1, /*largest=*/true, /*sorted=*/true, dram_mem(), std::nullopt, std::nullopt, std::nullopt, /*stable=*/true);
    auto tk2 = ttnn::topk(s2, cw, -1, /*largest=*/true, /*sorted=*/true, dram_mem(), std::nullopt, std::nullopt, std::nullopt, /*stable=*/true);

    // Download tiny [H, BT, cand_w] values & uint16 indices (for cw=8, H=4, BT=16384 -> ~1 MB each)
    // to compute exact deterministic tie-broken top-m global slot indices, then gather V_mem via ttnn::embedding!
    std::vector<float> v1_h = download_to_f32_vec(tk1[0]);
    std::vector<float> v2_h = download_to_f32_vec(tk2[0]);
    ttnn::Tensor i1_rm = ttnn::to_layout(tk1[1], tt_m::Layout::ROW_MAJOR, std::nullopt, dram_mem());
    ttnn::Tensor i2_rm = ttnn::to_layout(tk2[1], tt_m::Layout::ROW_MAJOR, std::nullopt, dram_mem());
    std::vector<uint16_t> i1_h = i1_rm.to_vector<uint16_t>();
    std::vector<uint16_t> i2_h = i2_rm.to_vector<uint16_t>();

    const uint32_t stride_cw = tk1[0].padded_shape()[3];
    const uint32_t stride_i = i1_rm.padded_shape()[3];
    const uint32_t H_BT_p = H * BT_p;
    const uint32_t m_rows = H_BT_p * top_m;

    std::vector<uint32_t> slot_g(m_rows, 0u);
    std::vector<uint32_t> gi_g(m_rows, 0u);
    std::vector<uint32_t> gj_g(m_rows, 0u);
    std::vector<bfloat16> w_bf(static_cast<size_t>(H_BT_p) * ctx->top_m_p, bfloat16(0.0f));
    const uint32_t slots_h = G * G;

    parallel_for_range(static_cast<int>(H), 2, [&](int h_i) {
        const uint32_t h = static_cast<uint32_t>(h_i);
        for (int bt = 0; bt < BT; ++bt) {
            const size_t row_off = (static_cast<size_t>(h) * BT_p + static_cast<uint32_t>(bt));
            const size_t off_v = row_off * stride_cw;
            const size_t off_i = row_off * stride_i;
            uint8_t used[256]{};
            float sel_sc[kMaxLtmTopM];
            int sel_sl[kMaxLtmTopM], sel_ii[kMaxLtmTopM], sel_jj[kMaxLtmTopM];
            for (uint32_t a = 0; a < top_m; ++a) {
                float bsc = -FLT_MAX;
                int bsl = 0x7fffffff, bp = 0, bca = 0, bcb = 0;
                for (uint32_t ca = 0; ca < cw; ++ca) {
                    for (uint32_t cb = 0; cb < cw; ++cb) {
                        const int p = static_cast<int>(ca * cw + cb);
                        if (used[p]) continue;
                        const float sc = v1_h[off_v + ca] + v2_h[off_v + cb];
                        const int ii = static_cast<int>(i1_h[off_i + ca]);
                        const int jj = static_cast<int>(i2_h[off_i + cb]);
                        const int sl = ii * static_cast<int>(G) + jj;
                        if (better_pair(sc, sl, bsc, bsl)) {
                            bsc = sc; bsl = sl; bp = p; bca = static_cast<int>(ca); bcb = static_cast<int>(cb);
                        }
                    }
                }
                used[bp] = 1u;
                sel_sc[a] = bsc;
                sel_sl[a] = bsl;
                sel_ii[a] = static_cast<int>(i1_h[off_i + bca]);
                sel_jj[a] = static_cast<int>(i2_h[off_i + bcb]);
            }
            float max_s = -FLT_MAX;
            for (uint32_t a = 0; a < top_m; ++a) max_s = std::max(max_s, sel_sc[a]);
            float sum_e = 0.0f;
            float wl[kMaxLtmTopM];
            for (uint32_t a = 0; a < top_m; ++a) {
                wl[a] = std::exp(sel_sc[a] - max_s);
                sum_e += wl[a];
            }
            const float inv_e = 1.0f / sum_e;
            const size_t mb = row_off * top_m;
            const size_t wb = row_off * ctx->top_m_p;
            for (uint32_t a = 0; a < top_m; ++a) {
                wl[a] *= inv_e;
                slot_g[mb + a] = h * slots_h + static_cast<uint32_t>(sel_sl[a]);
                gi_g[mb + a] = h * G + static_cast<uint32_t>(sel_ii[a]);
                gj_g[mb + a] = h * G + static_cast<uint32_t>(sel_jj[a]);
                w_bf[wb + a] = bfloat16(wl[a]);
            }
        }
    });

    tk.ltm_slot_u32 = upload_u32_shape(ctx->device.get(), std::move(slot_g), tt_m::Shape({1u, m_rows}));
    tk.ltm_i_u32 = upload_u32_shape(ctx->device.get(), std::move(gi_g), tt_m::Shape({1u, m_rows}));
    tk.ltm_j_u32 = upload_u32_shape(ctx->device.get(), std::move(gj_g), tt_m::Shape({1u, m_rows}));
    ttnn::Tensor w_rm = ttnn::Tensor::from_vector(
        std::move(w_bf),
        make_spec(tt_m::Shape({H_BT_p, ctx->top_m_p}), tt_m::DataType::BFLOAT16, tt_m::Layout::ROW_MAJOR),
        ctx->device.get()
    );
    tk.ltm_w_bf16 = ttnn::to_layout(w_rm, tt_m::Layout::TILE, tt_m::DataType::BFLOAT16, dram_mem());

    // On-device V_mem gather via ttnn::embedding!
    ttnn::Tensor v_gath = ttnn::embedding(
        tk.ltm_slot_u32, ctx->ltm_vmem_rm_4d, std::nullopt,
        tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()
    ); // [1, H_BT_p * top_m, dv_p]
    ttnn::Tensor v_4d = ttnn::reshape(v_gath, tt_m::Shape({H, BT_p, top_m, dv_p}), dram_mem());
    ttnn::Tensor w_sel = slice_2d(tk.ltm_w_bf16, 0u, 0u, H_BT_p, top_m);
    ttnn::Tensor w_4d = ttnn::reshape(w_sel, tt_m::Shape({H, BT_p, top_m, 1u}), dram_mem());
    ttnn::Tensor r_3d = ttnn::sum(ttnn::multiply(v_4d, w_4d, std::nullopt, dram_mem()), 2, /*keepdim=*/false, dram_mem(), ccfg); // [H, BT_p, dv_p]

    std::vector<ttnn::Tensor> r_heads;
    r_heads.reserve(H);
    for (uint32_t h = 0; h < H; ++h) {
        ttnn::Tensor rh = ttnn::reshape(
            ttnn::slice(r_3d, ttsl::SmallVector<uint32_t>{h, 0u, 0u}, ttsl::SmallVector<uint32_t>{h + 1u, BT_p, dv}, ttsl::SmallVector<uint32_t>{1u, 1u, 1u}, dram_mem()),
            tt_m::Shape({BT_p, dv}), dram_mem()
        );
        r_heads.push_back(rh);
    }
    tk.r_lt_raw = (H > 1u) ? ttnn::concat(r_heads, 1, dram_mem()) : r_heads[0];
    if (ctx->d_v_p != static_cast<uint32_t>(ctx->cfg.d_v)) {
        ttsl::SmallVector<std::array<uint32_t, 2>> pad_v = {{0u, 0u}, {0u, ctx->d_v_p - static_cast<uint32_t>(ctx->cfg.d_v)}};
        tk.r_lt_raw = ttnn::pad(tk.r_lt_raw, pad_v, 0.0f, true, dram_mem());
    }
}

void ltm_device_bwd(
    OsaiQuartzTtCtx* ctx,
    uint32_t BT_p,
    const TickCache& tk,
    const ttnn::Tensor& d_rlt_bf16,
    ttnn::Tensor& d_qlt_out_bf16
) {
    const uint32_t H = static_cast<uint32_t>(ctx->cfg.h_lt);
    const uint32_t G = static_cast<uint32_t>(ctx->cfg.ltm_grid);
    const uint32_t dpk = static_cast<uint32_t>(ctx->d_pk_h);
    const uint32_t dpk_p = ctx->d_pk_h_p;
    const uint32_t dv = static_cast<uint32_t>(ctx->d_v_lt);
    const uint32_t dv_p = ctx->d_v_lt_p;
    const uint32_t top_m = static_cast<uint32_t>(ctx->cfg.ltm_top_m);
    const uint32_t H_BT_p = H * BT_p;
    const uint32_t m_rows = H_BT_p * top_m;
    const uint32_t slots_h = G * G;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dpk));
    const auto ccfg = make_hifi4_fp32_cfg();

    // Split d_rlt [BT_p, H*dv] -> [H, BT_p, 1, dv_p]
    std::vector<ttnn::Tensor> dr_heads, q1_heads, q2_heads;
    for (uint32_t h = 0; h < H; ++h) {
        ttnn::Tensor drh = slice_2d(d_rlt_bf16, 0u, h * dv, BT_p, (h + 1u) * dv);
        if (dv_p != dv) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, dv_p - dv}};
            drh = ttnn::pad(drh, pd, 0.0f, true, dram_mem());
        }
        dr_heads.push_back(ttnn::reshape(drh, tt_m::Shape({1u, BT_p, 1u, dv_p}), dram_mem()));

        const uint32_t c0 = h * 2u * dpk;
        ttnn::Tensor q1h = slice_2d(tk.q_lt, 0u, c0, BT_p, c0 + dpk);
        ttnn::Tensor q2h = slice_2d(tk.q_lt, 0u, c0 + dpk, BT_p, c0 + 2u * dpk);
        if (dpk_p != dpk) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, dpk_p - dpk}};
            q1h = ttnn::pad(q1h, pd, 0.0f, true, dram_mem());
            q2h = ttnn::pad(q2h, pd, 0.0f, true, dram_mem());
        }
        q1_heads.push_back(ttnn::reshape(q1h, tt_m::Shape({1u, BT_p, 1u, dpk_p}), dram_mem()));
        q2_heads.push_back(ttnn::reshape(q2h, tt_m::Shape({1u, BT_p, 1u, dpk_p}), dram_mem()));
    }
    ttnn::Tensor dr_4d = (H > 1u) ? ttnn::concat(dr_heads, 0, dram_mem()) : dr_heads[0];
    ttnn::Tensor q1_4d = (H > 1u) ? ttnn::concat(q1_heads, 0, dram_mem()) : q1_heads[0];
    ttnn::Tensor q2_4d = (H > 1u) ? ttnn::concat(q2_heads, 0, dram_mem()) : q2_heads[0];

    ttnn::Tensor w_sel = slice_2d(tk.ltm_w_bf16, 0u, 0u, H_BT_p, top_m);
    ttnn::Tensor w_4d = ttnn::reshape(w_sel, tt_m::Shape({H, BT_p, top_m, 1u}), dram_mem());

    // Gather V_mem, K1, K2 via ttnn::embedding
    ttnn::Tensor v_gath = ttnn::reshape(
        ttnn::embedding(tk.ltm_slot_u32, ctx->ltm_vmem_rm_4d, std::nullopt, tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()),
        tt_m::Shape({H, BT_p, top_m, dv_p}), dram_mem()
    );
    ttnn::Tensor k1_gath = ttnn::reshape(
        ttnn::embedding(tk.ltm_i_u32, ctx->ltm_k1_rm_4d, std::nullopt, tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()),
        tt_m::Shape({H, BT_p, top_m, dpk_p}), dram_mem()
    );
    ttnn::Tensor k2_gath = ttnn::reshape(
        ttnn::embedding(tk.ltm_j_u32, ctx->ltm_k2_rm_4d, std::nullopt, tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()),
        tt_m::Shape({H, BT_p, top_m, dpk_p}), dram_mem()
    );

    // dw = sum_d (dr * v_gath), dot_wdw = sum_m (w * dw), scaled = w * (dw - dot_wdw) * inv_sqrt
    ttnn::Tensor dw = ttnn::sum(
        ttnn::multiply(ttnn::typecast(dr_4d, tt_m::DataType::FLOAT32, dram_mem()), ttnn::typecast(v_gath, tt_m::DataType::FLOAT32, dram_mem()), std::nullopt, dram_mem()),
        -1, /*keepdim=*/true, dram_mem(), ccfg
    ); // [H, BT_p, top_m, 1]
    ttnn::Tensor w_f32 = ttnn::typecast(w_4d, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor dot_wdw = ttnn::sum(ttnn::multiply(w_f32, dw, std::nullopt, dram_mem()), 2, /*keepdim=*/true, dram_mem(), ccfg);
    ttnn::Tensor scaled_f32 = ttnn::multiply(
        ttnn::multiply(w_f32, ttnn::subtract(dw, dot_wdw, std::nullopt, dram_mem()), std::nullopt, dram_mem()),
        inv_sqrt, std::nullopt, dram_mem()
    );
    ttnn::Tensor scaled_bf16 = ttnn::typecast(scaled_f32, tt_m::DataType::BFLOAT16, dram_mem());

    // Sparse scatter-add into dV_mem, dK1, dK2 via ttnn::embedding_bw!
    const uint32_t m_pad = pad32(m_rows);
    auto pad_idx = [&](const ttnn::Tensor& idx_2d) {
        ttnn::Tensor idx_1d = idx_2d;
        if (m_pad != m_rows) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pi = {{0u, 0u}, {0u, m_pad - m_rows}};
            idx_1d = ttnn::pad(idx_1d, pi, 0.0f, false, dram_mem());
        }
        return ttnn::reshape(idx_1d, tt_m::Shape({1u, 1u, 1u, m_pad}), dram_mem());
    };
    auto pad_dy = [&](const ttnn::Tensor& dy_4d, uint32_t d_col) {
        ttnn::Tensor dy2 = ttnn::reshape(dy_4d, tt_m::Shape({m_rows, d_col}), dram_mem());
        if (m_pad != m_rows) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pdy = {{0u, m_pad - m_rows}, {0u, 0u}};
            dy2 = ttnn::pad(dy2, pdy, 0.0f, true, dram_mem());
        }
        return ttnn::reshape(dy2, tt_m::Shape({1u, 1u, m_pad, d_col}), dram_mem());
    };
    auto accum_emb_bw = [&](ParamTensor& p, const ttnn::Tensor& idx_4d, const ttnn::Tensor& dy_4d, uint32_t n_rows, uint32_t d_col) {
        ttnn::Tensor w_dummy = ttnn::empty(tt_m::Shape({1u, 1u, n_rows, d_col}), tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), dram_mem());
        ttnn::Tensor dy_bf = ensure_dtype_tile(dy_4d, tt_m::DataType::BFLOAT16);
        ttnn::Tensor dw_4d = ttnn::typecast(ttnn::embedding_bw(idx_4d, w_dummy, dy_bf, tt_m::DataType::BFLOAT16, dram_mem()), tt_m::DataType::FLOAT32, dram_mem());
        ttnn::Tensor dw_2d = ttnn::reshape(dw_4d, tt_m::Shape({n_rows, d_col}), dram_mem());
        if (static_cast<uint32_t>(p.rows_pad) != n_rows) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pr = {{0u, static_cast<uint32_t>(p.rows_pad) - n_rows}, {0u, 0u}};
            dw_2d = ttnn::pad(dw_2d, pr, 0.0f, true, dram_mem());
        }
        p.grad = ttnn::add(p.grad, dw_2d, std::nullopt, dram_mem());
    };

    ttnn::Tensor dv_src = ttnn::multiply(w_4d, dr_4d, std::nullopt, dram_mem());
    ttnn::Tensor dk1_src = ttnn::multiply(scaled_bf16, q1_4d, std::nullopt, dram_mem());
    ttnn::Tensor dk2_src = ttnn::multiply(scaled_bf16, q2_4d, std::nullopt, dram_mem());
    accum_emb_bw(ctx->params[OQTT_PARAM_LTM_VMEM], pad_idx(tk.ltm_slot_u32), pad_dy(dv_src, dv_p), H * slots_h, dv_p);
    accum_emb_bw(ctx->params[OQTT_PARAM_LTM_K1], pad_idx(tk.ltm_i_u32), pad_dy(dk1_src, dpk_p), H * G, dpk_p);
    accum_emb_bw(ctx->params[OQTT_PARAM_LTM_K2], pad_idx(tk.ltm_j_u32), pad_dy(dk2_src, dpk_p), H * G, dpk_p);

    // d_q1 = sum_m (scaled * k1_gath), d_q2 = sum_m (scaled * k2_gath)
    ttnn::Tensor dq1_3d = ttnn::sum(ttnn::multiply(scaled_bf16, k1_gath, std::nullopt, dram_mem()), 2, false, dram_mem(), ccfg);
    ttnn::Tensor dq2_3d = ttnn::sum(ttnn::multiply(scaled_bf16, k2_gath, std::nullopt, dram_mem()), 2, false, dram_mem(), ccfg);
    std::vector<ttnn::Tensor> dq_parts;
    dq_parts.reserve(2u * H);
    for (uint32_t h = 0; h < H; ++h) {
        dq_parts.push_back(ttnn::reshape(
            ttnn::slice(dq1_3d, ttsl::SmallVector<uint32_t>{h, 0u, 0u}, ttsl::SmallVector<uint32_t>{h + 1u, BT_p, dpk}, ttsl::SmallVector<uint32_t>{1u, 1u, 1u}, dram_mem()),
            tt_m::Shape({BT_p, dpk}), dram_mem()
        ));
        dq_parts.push_back(ttnn::reshape(
            ttnn::slice(dq2_3d, ttsl::SmallVector<uint32_t>{h, 0u, 0u}, ttsl::SmallVector<uint32_t>{h + 1u, BT_p, dpk}, ttsl::SmallVector<uint32_t>{1u, 1u, 1u}, dram_mem()),
            tt_m::Shape({BT_p, dpk}), dram_mem()
        ));
    }
    d_qlt_out_bf16 = ttnn::concat(dq_parts, 1, dram_mem());
    if (ctx->d_k_p != static_cast<uint32_t>(ctx->cfg.d_k)) {
        ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, ctx->d_k_p - static_cast<uint32_t>(ctx->cfg.d_k)}};
        d_qlt_out_bf16 = ttnn::pad(d_qlt_out_bf16, pd, 0.0f, true, dram_mem());
    }
}

void build_phase_tensors(OsaiQuartzTtCtx* ctx) {
    const int k_max = ctx->cfg.k_max;
    const int d_ph = ctx->cfg.d_phase;
    const uint32_t d_ph_p = pad32(static_cast<uint32_t>(d_ph));
    ctx->phase_dev.clear();
    ctx->phase_dev.reserve(static_cast<size_t>(k_max));
    for (int k = 0; k < k_max; ++k) {
        std::vector<float> buf(d_ph_p, 0.0f);
        for (int i = 0; i < d_ph; ++i) buf[i] = clock_phase_val(i, d_ph, k, k_max);
        ctx->phase_dev.push_back(upload_f32_2d(ctx->device.get(), buf.data(), 1u, d_ph_p, 1u, d_ph_p, tt_m::DataType::FLOAT32, tt_m::Layout::TILE));
    }
}

// Compute dot(w_e, [z_hat, r_ep, phase]) + b_e -> sigmoid -> [BT_p, 1] FP32 TILE
ttnn::Tensor compute_effort_fwd(
    OsaiQuartzTtCtx* ctx,
    uint32_t BT_p,
    int k,
    const ttnn::Tensor& z_hat_bf16,
    const ttnn::Tensor& r_ep_bf16
) {
    ensure_small_caches(ctx);
    const uint32_t d_z = static_cast<uint32_t>(ctx->cfg.d_z);
    const uint32_t d_v = static_cast<uint32_t>(ctx->cfg.d_v);
    const uint32_t d_ph = static_cast<uint32_t>(ctx->cfg.d_phase);
    const auto& we_h = ctx->params[OQTT_PARAM_W_E].host_f32;
    float phase_bias = ctx->params[OQTT_PARAM_B_E].host_f32[0];
    for (uint32_t i = 0; i < d_ph; ++i) {
        phase_bias += we_h[d_z + d_v + i] * clock_phase_val(static_cast<int>(i), static_cast<int>(d_ph), k, ctx->cfg.k_max);
    }
    const auto ccfg = make_hifi4_fp32_cfg();
    ttnn::Tensor zh_f = ttnn::typecast(z_hat_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor re_f = ttnn::typecast(r_ep_bf16, tt_m::DataType::FLOAT32, dram_mem());
    ttnn::Tensor dot_z = ttnn::matmul(zh_f, ctx->cached_we_z_col_f32, false, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg);
    ttnn::Tensor dot_v = ttnn::matmul(re_f, ctx->cached_we_v_col_f32, false, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg);
    ttnn::Tensor logit = ttnn::add(ttnn::add(dot_z, dot_v, std::nullopt, dram_mem()), phase_bias, std::nullopt, dram_mem());
    ttnn::Tensor logit_c0 = slice_2d(logit, 0u, 0u, BT_p, 1u);
    return ttnn::sigmoid(logit_c0, static_cast<int>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_mem());
}

// Pack [z_hat, r_ep, effort * r_lt_raw, phase, 0...0] into [BT_p, d_inp_p] BF16 TILE
ttnn::Tensor pack_ode_inp_dev(
    OsaiQuartzTtCtx* ctx,
    uint32_t BT_p,
    int k,
    const ttnn::Tensor& z_hat_bf16,
    const ttnn::Tensor& r_ep_bf16,
    const ttnn::Tensor& r_lt_raw_bf16,
    const ttnn::Tensor& effort_f32_col
) {
    const uint32_t d_z = static_cast<uint32_t>(ctx->cfg.d_z);
    const uint32_t d_v = static_cast<uint32_t>(ctx->cfg.d_v);
    const uint32_t d_inp = static_cast<uint32_t>(ctx->d_inp);

    ttnn::Tensor eff_bf16 = ttnn::typecast(effort_f32_col, tt_m::DataType::BFLOAT16, dram_mem());
    ttnn::Tensor r_lt_gated = ttnn::multiply(r_lt_raw_bf16, eff_bf16, std::nullopt, dram_mem());

    ttnn::Tensor z_s = (ctx->d_z_p == d_z) ? z_hat_bf16 : slice_2d(z_hat_bf16, 0u, 0u, BT_p, d_z);
    ttnn::Tensor re_s = (ctx->d_v_p == d_v) ? r_ep_bf16 : slice_2d(r_ep_bf16, 0u, 0u, BT_p, d_v);
    ttnn::Tensor rl_s = (ctx->d_v_p == d_v) ? r_lt_gated : slice_2d(r_lt_gated, 0u, 0u, BT_p, d_v);

    ttnn::Tensor packed = ttnn::concat({z_s, re_s, rl_s, ctx->cached_phase_full[k]}, 1, dram_mem());
    if (ctx->d_inp_p != d_inp) {
        ttsl::SmallVector<std::array<uint32_t, 2>> pad_c = {{0u, 0u}, {0u, ctx->d_inp_p - d_inp}};
        packed = ttnn::pad(packed, pad_c, 0.0f, true, dram_mem());
    }
    return packed;
}

// Helper for streaming 1-token inference on device (BF16 HiFi4, padded M=32 row 0)
ttnn::Tensor infer_linear_1tok(OsaiQuartzTtCtx* ctx, const std::vector<float>& x_vec, int w_pid, int b_pid) {
    const ParamTensor& w = ctx->params[w_pid];
    std::vector<float> x_pad(static_cast<size_t>(32) * w.cols_pad, 0.0f);
    for (int i = 0; i < std::min(static_cast<int>(x_vec.size()), w.log_cols); ++i) {
        x_pad[i] = x_vec[i];
    }
    ttnn::Tensor x_t = upload_bf16_2d(ctx->device.get(), x_pad.data(), 32u, static_cast<uint32_t>(w.cols_pad), 32u, static_cast<uint32_t>(w.cols_pad));
    return linear_fwd(ctx, x_t, w_pid, b_pid, /*force_bf16=*/true);
}

std::vector<float> take_row0_f32(const ttnn::Tensor& t, int n_cols) {
    std::vector<float> full = download_to_f32_vec(t);
    std::vector<float> out(static_cast<size_t>(n_cols), 0.0f);
    const size_t avail = std::min(static_cast<size_t>(n_cols), full.size());
    std::memcpy(out.data(), full.data(), avail * sizeof(float));
    return out;
}

// Run 1-token encoding + push (K_t, V_t) to streaming tape, update inf_z_cur.
int infer_encode_token(OsaiQuartzTtCtx* ctx, uint32_t token_in, int* out_t) {
    const OsaiQuartzTtConfig& c = ctx->cfg;
    if (ctx->infer_len >= c.max_seq_len) {
        set_error("infer_encode_token", "infer_len >= max_seq_len");
        return -10;
    }
    if (token_in >= static_cast<uint32_t>(c.vocab_size)) {
        set_error("infer_encode_token", "token_in out of vocab range");
        return -11;
    }
    const int t = ctx->infer_len;

    // Fetch embedding row 0 via ttnn::embedding on device
    std::vector<uint32_t> tok_buf(32u, 0u);
    tok_buf[0] = token_in;
    ttnn::Tensor tok_t = upload_u32_shape(ctx->device.get(), std::move(tok_buf), tt_m::Shape({1u, 32u}));
    ttnn::Tensor w_emb_rm = ttnn::reshape(ensure_rm_bf16(slice_2d(ctx->params[OQTT_PARAM_EMBED].w_bf16, 0u, 0u, static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p)),
                                          tt_m::Shape({1u, 1u, static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p}), dram_mem());
    ttnn::Tensor e_t = ttnn::reshape(
        ttnn::embedding(tok_t, w_emb_rm, std::nullopt, tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()),
        tt_m::Shape({32u, ctx->d_mem_p}), dram_mem()
    );
    std::vector<float> e_vec = take_row0_f32(e_t, c.d_mem);

    // Exact FP32 EchoBinder 1-token step
    const auto& lams_logit = ctx->params[OQTT_PARAM_LOGIT_LAMBDA].host_f32;
    const auto& smix = ctx->params[OQTT_PARAM_SCALE_MIX].host_f32;
    std::vector<float> bind_in(static_cast<size_t>(2) * c.d_mem, 0.0f);
    for (int d = 0; d < c.d_mem; ++d) {
        const float et = e_vec[d];
        float ct = 0.0f;
        for (int s = 0; s < c.n_scales; ++s) {
            const float lam = sigmoid_f32(lams_logit[s]);
            const float u = lam * ctx->inf_echo_state[static_cast<size_t>(s) * c.d_mem + d] + (1.0f - lam) * et;
            ctx->inf_echo_state[static_cast<size_t>(s) * c.d_mem + d] = u;
            ct += smix[static_cast<size_t>(s) * c.d_mem + d] * u;
        }
        bind_in[d] = et;
        bind_in[c.d_mem + d] = ct;
    }

    ttnn::Tensor u_pre = infer_linear_1tok(ctx, bind_in, OQTT_PARAM_W_BIND, OQTT_PARAM_B_BIND);
    ttnn::Tensor u_t = ttnn::tanh(u_pre, dram_mem(), std::nullopt, false);
    ttnn::Tensor kt = linear_fwd(ctx, u_t, OQTT_PARAM_W_K, -1, true);
    ttnn::Tensor vt = linear_fwd(ctx, u_t, OQTT_PARAM_W_V, -1, true);
    ctx->inf_z_cur = linear_fwd(ctx, u_t, OQTT_PARAM_W_SEED, -1, true);

    std::vector<float> k_vec = take_row0_f32(kt, c.d_k);
    std::vector<float> v_vec = take_row0_f32(vt, c.d_v);
    std::memcpy(ctx->inf_tape_k.data() + static_cast<size_t>(t) * c.d_k, k_vec.data(), static_cast<size_t>(c.d_k) * sizeof(float));
    std::memcpy(ctx->inf_tape_v.data() + static_cast<size_t>(t) * c.d_v, v_vec.data(), static_cast<size_t>(c.d_v) * sizeof(float));

    ctx->infer_len += 1;
    *out_t = t;
    return 0;
}

void infer_one_tick(
    OsaiQuartzTtCtx* ctx,
    int k,
    int t,
    float* out_effort,
    float* out_settle,
    float* out_hazard,
    std::vector<float>* out_z_next
) {
    const OsaiQuartzTtConfig& c = ctx->cfg;
    std::vector<float> z_in_vec = take_row0_f32(ctx->inf_z_cur, c.d_z);
    auto [z_hat_t, _inv_rms] = rms_norm_fwd(ctx->inf_z_cur, c.d_z, c.rms_eps);
    std::vector<float> z_hat_vec = take_row0_f32(z_hat_t, c.d_z);

    ttnn::Tensor q_ep_t = linear_fwd(ctx, z_hat_t, OQTT_PARAM_W_QEP, -1, true);
    std::vector<float> q_ep_vec = take_row0_f32(q_ep_t, c.d_k);

    // Exact episodic read over t+1 tape entries
    const auto& ld = ctx->params[OQTT_PARAM_LOG_DECAY].host_f32;
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(ctx->d_k_h_ep));
    std::vector<float> r_ep_vec(static_cast<size_t>(c.d_v), 0.0f);
    for (int h = 0; h < c.h_ep; ++h) {
        const float decay = std::exp(ld[h]);
        const float* qr = q_ep_vec.data() + h * ctx->d_k_h_ep;
        float m_i = -FLT_MAX;
        std::vector<float> sc(static_cast<size_t>(t + 1));
        for (int j = 0; j <= t; ++j) {
            const float* kr = ctx->inf_tape_k.data() + static_cast<size_t>(j) * c.d_k + h * ctx->d_k_h_ep;
            float dot = 0.0f;
            for (int d = 0; d < ctx->d_k_h_ep; ++d) dot += qr[d] * kr[d];
            float s = dot * inv_sqrt_dk - decay * static_cast<float>(t - j);
            sc[j] = s;
            m_i = std::max(m_i, s);
        }
        float sum_e = 0.0f;
        for (int j = 0; j <= t; ++j) { sc[j] = std::exp(sc[j] - m_i); sum_e += sc[j]; }
        const float inv_l = 1.0f / sum_e;
        float* orow = r_ep_vec.data() + h * ctx->d_v_h_ep;
        for (int j = 0; j <= t; ++j) {
            const float w = sc[j] * inv_l;
            const float* vr = ctx->inf_tape_v.data() + static_cast<size_t>(j) * c.d_v + h * ctx->d_v_h_ep;
            for (int d = 0; d < ctx->d_v_h_ep; ++d) orow[d] += w * vr[d];
        }
    }

    // Effort gate
    const auto& we = ctx->params[OQTT_PARAM_W_E].host_f32;
    const float be = ctx->params[OQTT_PARAM_B_E].host_f32[0];
    float eff_logit = be;
    for (int i = 0; i < c.d_z; ++i) eff_logit += we[i] * z_hat_vec[i];
    for (int i = 0; i < c.d_v; ++i) eff_logit += we[c.d_z + i] * r_ep_vec[i];
    for (int i = 0; i < c.d_phase; ++i) eff_logit += we[c.d_z + c.d_v + i] * clock_phase_val(i, c.d_phase, k, c.k_max);
    const float effort = sigmoid_f32(eff_logit);

    // Sparse LTM read
    ttnn::Tensor q_lt_t = linear_fwd(ctx, z_hat_t, OQTT_PARAM_W_QLT, -1, true);
    std::vector<float> q_lt_vec = take_row0_f32(q_lt_t, c.d_k);
    if (ctx->host_params_dirty || ctx->ltm_views_dirty) {
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_K1);
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_K2);
        refresh_host_shadow_if_needed(ctx, OQTT_PARAM_LTM_VMEM);
        ctx->host_params_dirty = false;
    }
    std::vector<float> r_lt_vec(static_cast<size_t>(c.d_v), 0.0f);
    ltm_cpu_fwd(ctx, 1, q_lt_vec.data(), r_lt_vec.data(), nullptr, nullptr, nullptr, nullptr);

    // Pack ODE input & run linear projections on Blackhole Tensix cores in BF16 HiFi4
    std::vector<float> inp_vec(static_cast<size_t>(ctx->d_inp), 0.0f);
    for (int i = 0; i < c.d_z; ++i) inp_vec[i] = z_hat_vec[i];
    for (int i = 0; i < c.d_v; ++i) inp_vec[c.d_z + i] = r_ep_vec[i];
    for (int i = 0; i < c.d_v; ++i) inp_vec[c.d_z + c.d_v + i] = effort * r_lt_vec[i];
    for (int i = 0; i < c.d_phase; ++i) inp_vec[c.d_z + 2 * c.d_v + i] = clock_phase_val(i, c.d_phase, k, c.k_max);

    std::vector<float> inp_pad_32(static_cast<size_t>(32) * ctx->d_inp_p, 0.0f);
    std::memcpy(inp_pad_32.data(), inp_vec.data(), static_cast<size_t>(ctx->d_inp) * sizeof(float));
    ttnn::Tensor inp_t = upload_bf16_2d(ctx->device.get(), inp_pad_32.data(), 32u, ctx->d_inp_p, 32u, ctx->d_inp_p);

    ttnn::Tensor cand_pre_t;
    if (c.d_ode == 0) {
        cand_pre_t = linear_fwd(ctx, inp_t, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1, true);
    } else {
        ttnn::Tensor h_pre_t = linear_fwd(ctx, inp_t, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1, true);
        ttnn::Tensor h_t = ttnn::silu(h_pre_t, dram_mem());
        cand_pre_t = linear_fwd(ctx, h_t, OQTT_PARAM_W_C2, OQTT_PARAM_B_C2, true);
    }
    ttnn::Tensor gate_pre_t = linear_fwd(ctx, inp_t, OQTT_PARAM_W_G, OQTT_PARAM_B_G, true);

    std::vector<float> cpre = take_row0_f32(cand_pre_t, c.d_z);
    std::vector<float> gpre = take_row0_f32(gate_pre_t, c.d_z);
    const auto& w_pop = ctx->params[OQTT_PARAM_W_POP].host_f32;
    const float gamma = std::exp(ctx->params[OQTT_PARAM_LOG_GAMMA].host_f32[0]);
    const float b_pop = ctx->params[OQTT_PARAM_B_POP].host_f32[0];

    std::vector<float> zn_pad(static_cast<size_t>(32) * ctx->d_z_p, 0.0f);
    double dz_sq = 0.0, z_sq = 0.0, pop_dot = 0.0;
    for (int d = 0; d < c.d_z; ++d) {
        const float zi = z_in_vec[d];
        const float cv = std::tanh(cpre[d]);
        const float gv = sigmoid_f32(gpre[d]);
        const float dz = gv * (cv - zi);
        const float zn = zi + dz;
        zn_pad[d] = zn;
        dz_sq += static_cast<double>(dz) * dz;
        z_sq += static_cast<double>(zi) * zi;
        pop_dot += static_cast<double>(w_pop[d]) * zn;
    }
    const float settle = static_cast<float>(std::sqrt(dz_sq) / (std::sqrt(z_sq) + static_cast<double>(c.settle_eps)));
    const float hazard = sigmoid_f32(static_cast<float>(pop_dot) - gamma * settle + b_pop);
    ctx->inf_z_cur = upload_bf16_2d(ctx->device.get(), zn_pad.data(), 32u, ctx->d_z_p, 32u, ctx->d_z_p);

    if (out_effort) *out_effort = effort;
    if (out_settle) *out_settle = settle;
    if (out_hazard) *out_hazard = hazard;
    if (out_z_next) out_z_next->assign(zn_pad.begin(), zn_pad.begin() + c.d_z);
}

void infer_readout(OsaiQuartzTtCtx* ctx, float* host_logits_out, uint32_t* out_best_tok) {
    const OsaiQuartzTtConfig& c = ctx->cfg;
    auto [z_out_hat, _inv] = rms_norm_fwd(ctx->inf_z_cur, c.d_z, c.rms_eps);
    const int w_out_pid = c.tie_embed ? OQTT_PARAM_EMBED : OQTT_PARAM_W_OUT;
    ttnn::Tensor logits_t = linear_fwd(ctx, z_out_hat, w_out_pid, OQTT_PARAM_B_OUT, true);
    std::vector<float> logits = take_row0_f32(logits_t, c.vocab_size);
    if (host_logits_out) {
        std::memcpy(host_logits_out, logits.data(), static_cast<size_t>(c.vocab_size) * sizeof(float));
    }
    if (out_best_tok) {
        uint32_t best = 0u;
        float bv = logits[0];
        for (int v = 1; v < c.vocab_size; ++v) {
            if (logits[v] > bv) { bv = logits[v]; best = static_cast<uint32_t>(v); }
        }
        *out_best_tok = best;
    }
}

void recompute_tracked_dram(OsaiQuartzTtCtx* ctx) {
    uint64_t bytes = 0;
    auto add_t = [&](const ttnn::Tensor& t) {
        if (tensor_ready(t)) bytes += tensor_bytes(t);
    };
    for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (!p.allocated) continue;
        add_t(p.f32); add_t(p.grad); add_t(p.m); add_t(p.v);
        if (p.needs_gemm_copy) {
            add_t(p.w_bf16);
            if (ctx->cfg.precision != OSAI_QUARTZ_TT_PREC_BF16) add_t(p.w_gemm);
        }
    }
    add_t(ctx->act_e); add_t(ctx->act_bind_in); add_t(ctx->act_u);
    add_t(ctx->act_tape_k); add_t(ctx->act_tape_v); add_t(ctx->act_z0);
    for (const auto& t : ctx->act_s_all) add_t(t);
    for (const auto& tk : ctx->ticks) {
        add_t(tk.z_in); add_t(tk.z_hat); add_t(tk.inv_rms_z);
        add_t(tk.q_ep); add_t(tk.r_ep); add_t(tk.ep_probs);
        add_t(tk.effort); add_t(tk.q_lt); add_t(tk.r_lt_raw);
        add_t(tk.inp_pad); add_t(tk.ode_h_pre);
        add_t(tk.cand); add_t(tk.gate); add_t(tk.dz); add_t(tk.z_next);
        add_t(tk.dz_norm); add_t(tk.z_norm); add_t(tk.settle); add_t(tk.hazard);
        add_t(tk.z_out_hat); add_t(tk.inv_rms_out);
        add_t(tk.logits); add_t(tk.probs_out);
        add_t(tk.ce); add_t(tk.pred);
    }
    ctx->tracked_dram_bytes = bytes;
}

}  // namespace

extern "C" {

const char* osai_quartz_tt_last_error(void) {
    return g_last_error.c_str();
}

OsaiQuartzTtCtx* osai_quartz_tt_create(const OsaiQuartzTtConfig* cfg, int* out_err) {
    clear_error();
    if (out_err) *out_err = 0;
    if (!cfg) {
        if (out_err) *out_err = -1;
        set_error("osai_quartz_tt_create", "null cfg");
        return nullptr;
    }
    if (cfg->vocab_size <= 0 || cfg->d_mem <= 0 || cfg->n_scales <= 0 || cfg->n_scales > kMaxEchoScales ||
        cfg->d_k <= 0 || cfg->d_v <= 0 || cfg->d_z <= 0 || cfg->d_ode < 0 ||
        cfg->d_phase < 2 || cfg->h_ep <= 0 || cfg->h_lt <= 0 ||
        cfg->ltm_grid <= 0 || cfg->ltm_top_m <= 0 || cfg->ltm_top_m > kMaxLtmTopM ||
        cfg->k_max <= 0 || cfg->k_max > kMaxKMax || cfg->max_batch <= 0 || cfg->max_seq_len <= 0) {
        if (out_err) *out_err = -2;
        set_error("osai_quartz_tt_create", "invalid config dimensions");
        return nullptr;
    }
    if ((cfg->d_k % cfg->h_ep) != 0 || (cfg->d_v % cfg->h_ep) != 0) {
        if (out_err) *out_err = -3;
        set_error("osai_quartz_tt_create", "d_k/d_v not divisible by h_ep");
        return nullptr;
    }
    if ((cfg->d_k % (2 * cfg->h_lt)) != 0 || (cfg->d_v % cfg->h_lt) != 0) {
        if (out_err) *out_err = -4;
        set_error("osai_quartz_tt_create", "d_k/d_v not divisible by (2*)h_lt");
        return nullptr;
    }

    try {
        ensure_runtime_env();
        auto ctx = std::make_unique<OsaiQuartzTtCtx>();
        ctx->cfg = *cfg;
        ctx->ltm_mode = parse_ltm_mode();
        ctx->d_k_h_ep = cfg->d_k / cfg->h_ep;
        ctx->d_v_h_ep = cfg->d_v / cfg->h_ep;
        ctx->d_pk_h = cfg->d_k / (2 * cfg->h_lt);
        ctx->d_v_lt = cfg->d_v / cfg->h_lt;
        ctx->d_eff_in = cfg->d_z + cfg->d_v + cfg->d_phase;
        ctx->d_inp = cfg->d_z + 2 * cfg->d_v + cfg->d_phase;
        ctx->d_inp_pad = pad32_i(ctx->d_inp);
        ctx->cand_w = cfg->ltm_cand_w > 0 ? cfg->ltm_cand_w : (cfg->ltm_top_m >= 8 ? cfg->ltm_top_m : 4);
        if (ctx->cand_w > cfg->ltm_grid) ctx->cand_w = cfg->ltm_grid;
        if (ctx->cand_w > kMaxLtmTopM) ctx->cand_w = kMaxLtmTopM;
        ctx->max_bt = cfg->max_batch * cfg->max_seq_len;

        ctx->d_mem_p = pad32(static_cast<uint32_t>(cfg->d_mem));
        ctx->d_k_p = pad32(static_cast<uint32_t>(cfg->d_k));
        ctx->d_v_p = pad32(static_cast<uint32_t>(cfg->d_v));
        ctx->d_z_p = pad32(static_cast<uint32_t>(cfg->d_z));
        ctx->d_ode_p = cfg->d_ode > 0 ? pad32(static_cast<uint32_t>(cfg->d_ode)) : 0u;
        ctx->d_inp_p = pad32(static_cast<uint32_t>(ctx->d_inp));
        ctx->d_v_pad_vocab = pad32(static_cast<uint32_t>(cfg->vocab_size));
        ctx->g_pad = pad32(static_cast<uint32_t>(cfg->ltm_grid));
        ctx->cand_w_p = pad32(static_cast<uint32_t>(ctx->cand_w));
        ctx->top_m_p = pad32(static_cast<uint32_t>(cfg->ltm_top_m));
        ctx->cand_sq_p = pad32(static_cast<uint32_t>(ctx->cand_w * ctx->cand_w));
        ctx->d_k_h_ep_p = pad32(static_cast<uint32_t>(ctx->d_k_h_ep));
        ctx->d_v_h_ep_p = pad32(static_cast<uint32_t>(ctx->d_v_h_ep));
        ctx->d_pk_h_p = pad32(static_cast<uint32_t>(ctx->d_pk_h));
        ctx->d_v_lt_p = pad32(static_cast<uint32_t>(ctx->d_v_lt));
        ctx->max_bt_p = pad32(static_cast<uint32_t>(ctx->max_bt));
        ctx->max_t_p = pad32(static_cast<uint32_t>(cfg->max_seq_len));

        const uint64_t saved_logits_bytes =
            static_cast<uint64_t>(cfg->k_max) * ctx->max_bt_p * ctx->d_v_pad_vocab * 2ull;
        ctx->save_logits_for_bwd = (saved_logits_bytes <= kMaxSavedLogitsBytes);

        ctx->device = tt_d::MeshDevice::create_unit_mesh(
            cfg->device_id,
            kDefaultL1SmallBytes,
            kDefaultTraceRegionBytes,
            /*num_command_queues=*/1,
            tt_m::DispatchCoreConfig{}
        );
        if (!ctx->device) {
            if (out_err) *out_err = -5;
            set_error("osai_quartz_tt_create", "MeshDevice::create_unit_mesh returned null");
            return nullptr;
        }

        // Initialize all 27 parameter tensors matching osai_quartz_tt.h / osai_quartz.cu verbatim.
        init_param_meta(ctx.get(), OQTT_PARAM_EMBED, cfg->vocab_size, cfg->d_mem, ctx->d_mem_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LOGIT_LAMBDA, 1, cfg->n_scales, cfg->n_scales, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_SCALE_MIX, cfg->n_scales, cfg->d_mem, ctx->d_mem_p, false, false);
        init_param_meta(ctx.get(), OQTT_PARAM_W_BIND, cfg->d_mem, 2 * cfg->d_mem, 2 * ctx->d_mem_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_B_BIND, 1, cfg->d_mem, ctx->d_mem_p, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_K, cfg->d_k, cfg->d_mem, ctx->d_mem_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_V, cfg->d_v, cfg->d_mem, ctx->d_mem_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_SEED, cfg->d_z, cfg->d_mem, ctx->d_mem_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LOG_DECAY, 1, cfg->h_ep, cfg->h_ep, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LTM_K1, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LTM_K2, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LTM_VMEM, cfg->h_lt * cfg->ltm_grid * cfg->ltm_grid, ctx->d_v_lt, ctx->d_v_lt_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_QEP, cfg->d_k, cfg->d_z, ctx->d_z_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_QLT, cfg->d_k, cfg->d_z, ctx->d_z_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_E, 1, ctx->d_eff_in, ctx->d_eff_in, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_B_E, 1, 1, 1, false, false, true);
        if (cfg->d_ode == 0) {
            init_param_meta(ctx.get(), OQTT_PARAM_W_C1, cfg->d_z, ctx->d_inp, ctx->d_inp_p, true, true);
            init_param_meta(ctx.get(), OQTT_PARAM_B_C1, 1, cfg->d_z, ctx->d_z_p, false, false, true);
            init_param_meta(ctx.get(), OQTT_PARAM_W_C2, 0, 0, 0, false, false);
            init_param_meta(ctx.get(), OQTT_PARAM_B_C2, 0, 0, 0, false, false);
        } else {
            init_param_meta(ctx.get(), OQTT_PARAM_W_C1, cfg->d_ode, ctx->d_inp, ctx->d_inp_p, true, true);
            init_param_meta(ctx.get(), OQTT_PARAM_B_C1, 1, cfg->d_ode, ctx->d_ode_p, false, false, true);
            init_param_meta(ctx.get(), OQTT_PARAM_W_C2, cfg->d_z, cfg->d_ode, ctx->d_ode_p, true, true);
            init_param_meta(ctx.get(), OQTT_PARAM_B_C2, 1, cfg->d_z, ctx->d_z_p, false, false, true);
        }
        init_param_meta(ctx.get(), OQTT_PARAM_W_G, cfg->d_z, ctx->d_inp, ctx->d_inp_p, true, true);
        init_param_meta(ctx.get(), OQTT_PARAM_B_G, 1, cfg->d_z, ctx->d_z_p, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_W_POP, 1, cfg->d_z, ctx->d_z_p, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_LOG_GAMMA, 1, 1, 1, false, false, true);
        init_param_meta(ctx.get(), OQTT_PARAM_B_POP, 1, 1, 1, false, false, true);
        if (!cfg->tie_embed) {
            init_param_meta(ctx.get(), OQTT_PARAM_W_OUT, cfg->vocab_size, cfg->d_z, ctx->d_z_p, true, true);
        } else {
            init_param_meta(ctx.get(), OQTT_PARAM_W_OUT, 0, 0, 0, false, false);
        }
        init_param_meta(ctx.get(), OQTT_PARAM_B_OUT, 1, cfg->vocab_size, ctx->d_v_pad_vocab, false, false, true);

        ctx->ticks.resize(static_cast<size_t>(cfg->k_max));
        ctx->h_ticks.resize(static_cast<size_t>(cfg->k_max));
        build_phase_tensors(ctx.get());

        // Allocate streaming 1-token inference state
        ctx->inf_echo_state.assign(static_cast<size_t>(cfg->n_scales) * cfg->d_mem, 0.0f);
        ctx->inf_tape_k.assign(static_cast<size_t>(cfg->max_seq_len) * cfg->d_k, 0.0f);
        ctx->inf_tape_v.assign(static_cast<size_t>(cfg->max_seq_len) * cfg->d_v, 0.0f);
        ctx->inf_z_cur = zeros_tile(ctx->device.get(), tt_m::Shape({32u, ctx->d_z_p}), tt_m::DataType::BFLOAT16);

        return ctx.release();
    } catch (const std::exception& e) {
        if (out_err) *out_err = -100;
        set_error("osai_quartz_tt_create", e.what());
        return nullptr;
    } catch (...) {
        if (out_err) *out_err = -101;
        set_error("osai_quartz_tt_create", "unknown exception");
        return nullptr;
    }
}

void osai_quartz_tt_destroy(OsaiQuartzTtCtx* ctx) {
    if (!ctx) return;
    try {
        if (ctx->device) {
            tt_d::Finish(ctx->device->mesh_command_queue());
        }
        delete ctx;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_destroy", e.what());
        delete ctx;
    } catch (...) {
        delete ctx;
    }
}

int osai_quartz_tt_device_info(const OsaiQuartzTtCtx* ctx, OsaiQuartzTtDeviceInfo* out_info) {
    clear_error();
    if (!ctx || !ctx->device || !out_info) return -1;
    try {
        std::memset(out_info, 0, sizeof(*out_info));
        auto* dev = ctx->device.get();
        const char* arch_name = "Tenstorrent Device";
        switch (dev->arch()) {
            case tt::ARCH::BLACKHOLE:   arch_name = "Tenstorrent Blackhole (p150a)"; break;
            case tt::ARCH::WORMHOLE_B0: arch_name = "Tenstorrent Wormhole B0"; break;
            default: break;
        }
        std::snprintf(out_info->name, sizeof(out_info->name), "%s", arch_name);
        auto g = dev->compute_with_storage_grid_size();
        out_info->grid_x = static_cast<int32_t>(g.x);
        out_info->grid_y = static_cast<int32_t>(g.y);
        out_info->tensix_cores = static_cast<int32_t>(g.x * g.y);
        out_info->num_dram_channels = dev->num_dram_channels();
        out_info->ai_clock_mhz = dev->get_clock_rate_mhz();
        uint64_t per_ch = static_cast<uint64_t>(dev->dram_size_per_channel());
        out_info->dram_gb = static_cast<double>(per_ch * static_cast<uint64_t>(out_info->num_dram_channels)) /
                            (1024.0 * 1024.0 * 1024.0);
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_device_info", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_device_info", "unknown exception");
        return -3;
    }
}

uint64_t osai_quartz_tt_dram_bytes(const OsaiQuartzTtCtx* ctx) {
    if (!ctx) return 0u;
    return ctx->tracked_dram_bytes;
}

int osai_quartz_tt_sync(OsaiQuartzTtCtx* ctx) {
    clear_error();
    if (!ctx || !ctx->device) return -1;
    try {
        tt_d::Finish(ctx->device->mesh_command_queue());
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_sync", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_sync", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_param_len(const OsaiQuartzTtCtx* ctx, int param_id, size_t* out_len) {
    if (!ctx || !out_len || param_id < 0 || param_id >= OQTT_PARAM_COUNT) return -1;
    *out_len = ctx->params[param_id].log_len;
    return 0;
}

int osai_quartz_tt_set_param_f32(OsaiQuartzTtCtx* ctx, int param_id, const float* host_src, size_t n) {
    clear_error();
    if (!ctx || param_id < 0 || param_id >= OQTT_PARAM_COUNT) return -1;
    ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    if (!host_src) return -1;
    try {
        p.host_f32.assign(host_src, host_src + n);
        p.f32 = upload_f32_2d(
            ctx->device.get(), host_src,
            static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols),
            static_cast<uint32_t>(p.rows_pad), static_cast<uint32_t>(p.cols_pad),
            tt_m::DataType::FLOAT32, tt_m::Layout::TILE
        );
        sync_param_working_copy(ctx, param_id);
        if (param_id == OQTT_PARAM_LOGIT_LAMBDA) ctx->echo_mats_dirty = true;
        if (param_id == OQTT_PARAM_LOG_DECAY) ctx->ep_mask_dirty = true;
        if (param_id == OQTT_PARAM_W_E || param_id == OQTT_PARAM_W_POP || param_id == OQTT_PARAM_SCALE_MIX) {
            ctx->small_cache_dirty = true;
        }
        if (param_id == OQTT_PARAM_LTM_K1 || param_id == OQTT_PARAM_LTM_K2 || param_id == OQTT_PARAM_LTM_VMEM) {
            ctx->ltm_views_dirty = true;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_set_param_f32", e.what());
        return -3;
    } catch (...) {
        set_error("osai_quartz_tt_set_param_f32", "unknown exception");
        return -4;
    }
}

int osai_quartz_tt_get_param_f32(OsaiQuartzTtCtx* ctx, int param_id, float* host_dst, size_t n) {
    clear_error();
    if (!ctx || param_id < 0 || param_id >= OQTT_PARAM_COUNT) return -1;
    ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    if (!host_dst) return -1;
    try {
        std::vector<float> out = download_f32_2d_unpad(
            p.f32, static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.cols_pad)
        );
        std::memcpy(host_dst, out.data(), n * sizeof(float));
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_get_param_f32", e.what());
        return -3;
    } catch (...) {
        set_error("osai_quartz_tt_get_param_f32", "unknown exception");
        return -4;
    }
}

int osai_quartz_tt_get_grad_f32(OsaiQuartzTtCtx* ctx, int param_id, float* host_dst, size_t n) {
    clear_error();
    if (!ctx || param_id < 0 || param_id >= OQTT_PARAM_COUNT) return -1;
    ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    if (!host_dst) return -1;
    try {
        std::vector<float> out = download_f32_2d_unpad(
            p.grad, static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.cols_pad)
        );
        std::memcpy(host_dst, out.data(), n * sizeof(float));
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_get_grad_f32", e.what());
        return -3;
    } catch (...) {
        set_error("osai_quartz_tt_get_grad_f32", "unknown exception");
        return -4;
    }
}

int osai_quartz_tt_set_metabolic(OsaiQuartzTtCtx* ctx, float beta_tick, float beta_effort) {
    if (!ctx) return -1;
    ctx->cfg.beta_tick = beta_tick;
    ctx->cfg.beta_effort = beta_effort;
    return 0;
}

int osai_quartz_tt_set_precision(OsaiQuartzTtCtx* ctx, int precision, int math_fidelity) {
    clear_error();
    if (!ctx) return -1;
    if (precision < OSAI_QUARTZ_TT_PREC_BF16 || precision > OSAI_QUARTZ_TT_PREC_BFP4) return -2;
    if (math_fidelity < OSAI_QUARTZ_TT_FID_LOFI || math_fidelity > OSAI_QUARTZ_TT_FID_HIFI4) return -2;
    try {
        ctx->cfg.precision = precision;
        ctx->cfg.math_fidelity = math_fidelity;
        for (int i = 0; i < OQTT_PARAM_COUNT; ++i) sync_param_working_copy(ctx, i);
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_set_precision", e.what());
        return -3;
    } catch (...) {
        set_error("osai_quartz_tt_set_precision", "unknown exception");
        return -4;
    }
}

int osai_quartz_tt_sync_working_weights(OsaiQuartzTtCtx* ctx) {
    clear_error();
    if (!ctx) return -1;
    try {
        for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
            sync_param_working_copy(ctx, i);
            if (ctx->params[i].is_scalar_or_small) refresh_host_shadow_if_needed(ctx, i);
        }
        ctx->echo_mats_dirty = true;
        ctx->ep_mask_dirty = true;
        ctx->ltm_views_dirty = true;
        ctx->host_params_dirty = true;
        ctx->small_cache_dirty = true;
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_sync_working_weights", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_sync_working_weights", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_get_diagnostics(OsaiQuartzTtCtx* ctx, OsaiQuartzTtDiagnostics* out_diag) {
    clear_error();
    if (!ctx || !out_diag) return -1;
    try {
        std::memset(out_diag, 0, sizeof(*out_diag));
        out_diag->gamma = std::exp(ctx->params[OQTT_PARAM_LOG_GAMMA].host_f32[0]);
        out_diag->n_scales = ctx->cfg.n_scales;
        out_diag->h_ep = ctx->cfg.h_ep;
        const int ns = std::min(ctx->cfg.n_scales, 16);
        for (int s = 0; s < ns; ++s) {
            out_diag->lambdas[s] = sigmoid_f32(ctx->params[OQTT_PARAM_LOGIT_LAMBDA].host_f32[s]);
        }
        const int hd = std::min(ctx->cfg.h_ep, 32);
        for (int h = 0; h < hd; ++h) {
            out_diag->decays[h] = std::exp(ctx->params[OQTT_PARAM_LOG_DECAY].host_f32[h]);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_get_diagnostics", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_get_diagnostics", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_get_metrics(OsaiQuartzTtCtx* ctx, OsaiQuartzTtMetrics* out_metrics) {
    if (!ctx || !out_metrics) return -1;
    *out_metrics = ctx->last_metrics;
    out_metrics->grad_norm = ctx->last_grad_norm;
    return 0;
}

int osai_quartz_tt_get_grad_norm(OsaiQuartzTtCtx* ctx, float* out_norm) {
    if (!ctx || !out_norm) return -1;
    *out_norm = ctx->last_grad_norm;
    return 0;
}

int osai_quartz_tt_get_last_tick_stats(
    OsaiQuartzTtCtx* ctx,
    float* host_z_next_k,
    float* host_effort_k,
    float* host_settle_k,
    float* host_hazard_k,
    float* host_p_pop_k,
    float* host_ce_k,
    int max_bt
) {
    clear_error();
    if (!ctx || max_bt <= 0) return -1;
    try {
        const int k_max = ctx->cfg.k_max;
        const int copy_bt = std::min(max_bt, ctx->last_bt);
        for (int k = 0; k < k_max; ++k) {
            const auto& ht = ctx->h_ticks[static_cast<size_t>(k)];
            const size_t dst_off = static_cast<size_t>(k) * static_cast<size_t>(max_bt);
            if (host_effort_k && !ht.effort.empty()) {
                std::memset(host_effort_k + dst_off, 0, static_cast<size_t>(max_bt) * sizeof(float));
                std::memcpy(host_effort_k + dst_off, ht.effort.data(), static_cast<size_t>(copy_bt) * sizeof(float));
            }
            if (host_settle_k && !ht.settle.empty()) {
                std::memset(host_settle_k + dst_off, 0, static_cast<size_t>(max_bt) * sizeof(float));
                std::memcpy(host_settle_k + dst_off, ht.settle.data(), static_cast<size_t>(copy_bt) * sizeof(float));
            }
            if (host_hazard_k && !ht.hazard.empty()) {
                std::memset(host_hazard_k + dst_off, 0, static_cast<size_t>(max_bt) * sizeof(float));
                std::memcpy(host_hazard_k + dst_off, ht.hazard.data(), static_cast<size_t>(copy_bt) * sizeof(float));
            }
            if (host_p_pop_k && !ht.p_pop.empty()) {
                std::memset(host_p_pop_k + dst_off, 0, static_cast<size_t>(max_bt) * sizeof(float));
                std::memcpy(host_p_pop_k + dst_off, ht.p_pop.data(), static_cast<size_t>(copy_bt) * sizeof(float));
            }
            if (host_ce_k && !ht.ce.empty()) {
                std::memset(host_ce_k + dst_off, 0, static_cast<size_t>(max_bt) * sizeof(float));
                std::memcpy(host_ce_k + dst_off, ht.ce.data(), static_cast<size_t>(copy_bt) * sizeof(float));
            }
            if (host_z_next_k && tensor_ready(ctx->ticks[k].z_next)) {
                std::vector<float> z_k = download_f32_2d_unpad(
                    ctx->ticks[k].z_next, static_cast<uint32_t>(copy_bt), static_cast<uint32_t>(ctx->cfg.d_z), ctx->d_z_p
                );
                float* dst_z = host_z_next_k + dst_off * static_cast<size_t>(ctx->cfg.d_z);
                std::memset(dst_z, 0, static_cast<size_t>(max_bt) * ctx->cfg.d_z * sizeof(float));
                std::memcpy(dst_z, z_k.data(), z_k.size() * sizeof(float));
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_get_last_tick_stats", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_get_last_tick_stats", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_zero_grad(OsaiQuartzTtCtx* ctx) {
    clear_error();
    if (!ctx || !ctx->device) return -1;
    try {
        for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
            ParamTensor& p = ctx->params[i];
            if (!p.allocated) continue;
            p.grad = zeros_tile(
                ctx->device.get(),
                tt_m::Shape({static_cast<uint32_t>(p.rows_pad), static_cast<uint32_t>(p.cols_pad)}),
                tt_m::DataType::FLOAT32
            );
        }
        ctx->last_grad_norm = 0.0f;
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_zero_grad", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_zero_grad", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_upload_batch(
    OsaiQuartzTtCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
) {
    clear_error();
    if (!ctx || !host_inputs || !host_targets) return -1;
    if (batch_size <= 0 || batch_size > ctx->cfg.max_batch ||
        seq_len <= 0 || seq_len > ctx->cfg.max_seq_len) return -2;
    try {
        const int bt = batch_size * seq_len;
        const uint32_t bt_p = pad32(static_cast<uint32_t>(bt));
        const uint32_t V = static_cast<uint32_t>(ctx->cfg.vocab_size);
        ctx->last_b = batch_size;
        ctx->last_t = seq_len;
        ctx->last_bt = bt;
        ctx->last_bt_p = bt_p;

        ctx->h_inputs.assign(host_inputs, host_inputs + bt);
        ctx->h_targets.assign(host_targets, host_targets + bt);
        ctx->h_safe_targets.assign(bt_p, 0u);
        ctx->h_tgt_valid.assign(bt_p, 0.0f);

        std::vector<uint32_t> inp_pad(bt_p, 0u);
        std::vector<bfloat16> neg_mask(bt_p, bfloat16(0.0f));
        std::vector<float> valid_tile(static_cast<size_t>(bt_p) * 32u, 0.0f);
        int act = 0;
        for (int i = 0; i < bt; ++i) {
            if (host_inputs[i] >= V) return -3;
            inp_pad[i] = host_inputs[i];
            const uint32_t tgt = host_targets[i];
            if (tgt != OSAI_QUARTZ_TT_IGNORE_TARGET && tgt < V) {
                ctx->h_safe_targets[i] = tgt;
                ctx->h_tgt_valid[i] = 1.0f;
                neg_mask[i] = bfloat16(-1.0f);
                valid_tile[static_cast<size_t>(i) * 32u] = 1.0f;
                ++act;
            }
        }
        ctx->last_active_tokens = act;

        std::vector<uint32_t> inp_pad2 = inp_pad;
        ctx->d_inputs_u32_1d = upload_u32_shape(ctx->device.get(), std::move(inp_pad), tt_m::Shape({1u, bt_p}));
        ctx->d_inputs_u32_4d = upload_u32_shape(ctx->device.get(), std::move(inp_pad2), tt_m::Shape({1u, 1u, 1u, bt_p}));
        ctx->d_tgt_col_u32 = upload_u32_shape(ctx->device.get(), ctx->h_safe_targets, tt_m::Shape({bt_p, 1u}));
        ctx->d_tgt_valid_f32 = upload_f32_2d(ctx->device.get(), valid_tile.data(), bt_p, 32u, bt_p, 32u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
        ctx->d_tgt_neg_mask = ttnn::Tensor::from_vector(
            std::move(neg_mask),
            make_spec(tt_m::Shape({bt_p, 1u}), tt_m::DataType::BFLOAT16, tt_m::Layout::ROW_MAJOR),
            ctx->device.get()
        );
        // Pre-build one-hot target [BT_p, V_pad] BF16 TILE once per batch for zero-ROW_MAJOR CE fwd+bwd!
        const uint64_t oh_bytes = static_cast<uint64_t>(bt_p) * ctx->d_v_pad_vocab * 2ull;
        ctx->use_oh_ce = (oh_bytes <= 256ull * 1024ull * 1024ull);
        if (ctx->use_oh_ce) {
            std::vector<bfloat16> oh(static_cast<size_t>(bt_p) * ctx->d_v_pad_vocab, bfloat16(0.0f));
            for (int i = 0; i < bt; ++i) {
                const uint32_t tgt = host_targets[i];
                if (tgt != OSAI_QUARTZ_TT_IGNORE_TARGET && tgt < V) {
                    oh[static_cast<size_t>(i) * ctx->d_v_pad_vocab + tgt] = bfloat16(1.0f);
                }
            }
            ctx->d_tgt_oh_bf16 = upload_bf16_vec_2d(ctx->device.get(), std::move(oh), bt_p, ctx->d_v_pad_vocab, tt_m::Layout::TILE);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_upload_batch", e.what());
        return -4;
    } catch (...) {
        set_error("osai_quartz_tt_upload_batch", "unknown exception");
        return -5;
    }
}

int osai_quartz_tt_forward(OsaiQuartzTtCtx* ctx, int B, int T, int compute_loss) {
    clear_error();
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    try {
        const OsaiQuartzTtConfig& c = ctx->cfg;
        const int BT = B * T;
        const uint32_t B_u = static_cast<uint32_t>(B);
        const uint32_t T_u = static_cast<uint32_t>(T);
        const uint32_t T_p = pad32(T_u);
        const uint32_t BT_p = pad32(static_cast<uint32_t>(BT));
        const uint32_t H_ep = static_cast<uint32_t>(c.h_ep);
        const uint32_t d_k_h = static_cast<uint32_t>(ctx->d_k_h_ep);
        const uint32_t d_v_h = static_cast<uint32_t>(ctx->d_v_h_ep);
        const uint32_t d_k_h_p = ctx->d_k_h_ep_p;
        const uint32_t d_v_h_p = ctx->d_v_h_ep_p;
        const auto ccfg_ep = make_compute_cfg(math_fidelity_from_cfg(c.math_fidelity), /*fp32_acc=*/true, false, true);
        const auto ccfg_hifi4 = make_hifi4_fp32_cfg();

        ctx->last_b = B;
        ctx->last_t = T;
        ctx->last_bt = BT;
        ctx->last_bt_p = BT_p;

        const bool tr = (std::getenv("OQTT_TRACE") != nullptr);
        const bool prof = (std::getenv("OQTT_PROFILE") != nullptr);
        auto tlog = [&](const char* msg) { if (tr) { std::fprintf(stderr, "[OQTT-FWD] %s\n", msg); std::fflush(stderr); } };
        double p_emb=0,p_echo=0,p_ep=0,p_eff=0,p_ltm_d=0,p_ltm_c=0,p_ode=0,p_ce=0,p_surv=0;
        auto now_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto pt = [&](double& acc, double t0) {
            if (prof) { tt_d::Finish(ctx->device->mesh_command_queue()); acc += now_ms() - t0; }
        };
        double t_s = prof ? now_ms() : 0.0;

        // 1. Embedding + EchoBinder scan -> Frozen EpisodicTape (K, V) + z0
        tlog("embed");
        ttnn::Tensor emb_w_rm = ttnn::reshape(
            ensure_rm_bf16(slice_2d(ctx->params[OQTT_PARAM_EMBED].w_bf16, 0u, 0u, static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p)),
            tt_m::Shape({1u, 1u, static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p}), dram_mem()
        );
        ttnn::Tensor e_3d = ttnn::embedding(
            ctx->d_inputs_u32_1d, emb_w_rm, std::nullopt,
            tt_m::Layout::TILE, ttnn::prim::EmbeddingsType::GENERIC, tt_m::DataType::BFLOAT16, dram_mem()
        );
        ctx->act_e = ttnn::reshape(e_3d, tt_m::Shape({BT_p, ctx->d_mem_p}), dram_mem());
        pt(p_emb, t_s); if (prof) t_s = now_ms();
        tlog("echo");

        // Pre-build small parameter & BT-shape caches once per update/shape
        ensure_small_caches(ctx);
        ensure_bt_caches(ctx, BT, BT_p);

        // EchoBinder multi-timescale causal scan:
        // Exact analytical identity S_s[b, T, D] = M_s[T, T] @ E[b, T, D] on Tensix cores!
        const int ns = c.n_scales;
        const auto& smix = ctx->params[OQTT_PARAM_SCALE_MIX].host_f32;
        ctx->act_s_all.resize(static_cast<size_t>(ns));
        ttnn::Tensor c_acc_bf16;
        if (T <= 1024) {
            ensure_echo_mats(ctx, T);
            // Slice [B, T, d_mem_p] with T padded to T_p
            ttnn::Tensor e_btd;
            if (static_cast<uint32_t>(BT) == B_u * T_u && T_u == T_p) {
                e_btd = ttnn::reshape(slice_2d(ctx->act_e, 0u, 0u, B_u * T_u, ctx->d_mem_p), tt_m::Shape({1u, B_u, T_p, ctx->d_mem_p}), dram_mem());
            } else {
                std::vector<ttnn::Tensor> batches;
                batches.reserve(B_u);
                for (uint32_t b = 0; b < B_u; ++b) {
                    ttnn::Tensor eb = slice_2d(ctx->act_e, b * T_u, 0u, (b + 1u) * T_u, ctx->d_mem_p);
                    if (T_p != T_u) {
                        ttsl::SmallVector<std::array<uint32_t, 2>> pt = {{0u, T_p - T_u}, {0u, 0u}};
                        eb = ttnn::pad(eb, pt, 0.0f, true, dram_mem());
                    }
                    batches.push_back(ttnn::reshape(eb, tt_m::Shape({1u, 1u, T_p, ctx->d_mem_p}), dram_mem()));
                }
                e_btd = (B_u > 1u) ? ttnn::concat(batches, 1, dram_mem()) : batches[0];
            }
            for (int s = 0; s < ns; ++s) {
                ttnn::Tensor Ms = ttnn::reshape(ctx->echo_M[s], tt_m::Shape({1u, 1u, T_p, T_p}), dram_mem());
                ttnn::Tensor Ss_4d = ttnn::matmul(Ms, e_btd, false, false, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi4);
                ctx->act_s_all[s] = Ss_4d; // [1, B, T_p, d_mem_p] BF16 TILE

                // Flatten [B, T, d_mem_p] (unpadded T -> BT_p) and apply scale_mix[s, :]
                ttnn::Tensor Ss_2d;
                if (T_u == T_p && B_u * T_u == BT_p) {
                    Ss_2d = ttnn::reshape(Ss_4d, tt_m::Shape({BT_p, ctx->d_mem_p}), dram_mem());
                } else {
                    std::vector<ttnn::Tensor> sb;
                    sb.reserve(B_u);
                    for (uint32_t b = 0; b < B_u; ++b) {
                        sb.push_back(ttnn::reshape(slice_4d(Ss_4d, 0u, b, 0u, 0u, 1u, b + 1u, T_u, ctx->d_mem_p), tt_m::Shape({T_u, ctx->d_mem_p}), dram_mem()));
                    }
                    Ss_2d = (B_u > 1u) ? ttnn::concat(sb, 0, dram_mem()) : sb[0];
                    if (BT_p != static_cast<uint32_t>(BT)) {
                        ttsl::SmallVector<std::array<uint32_t, 2>> pb = {{0u, BT_p - static_cast<uint32_t>(BT)}, {0u, 0u}};
                        Ss_2d = ttnn::pad(Ss_2d, pb, 0.0f, true, dram_mem());
                    }
                }
                ttnn::Tensor term = ttnn::multiply(Ss_2d, ctx->cached_smix_bf16[s], std::nullopt, dram_mem());
                c_acc_bf16 = (s == 0) ? term : ttnn::add(c_acc_bf16, term, std::nullopt, dram_mem());
            }
        } else {
            // Host fallback for very long T > 1024
            std::vector<float> e_h = download_f32_2d_unpad(ctx->act_e, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_mem), ctx->d_mem_p);
            const auto& ll = ctx->params[OQTT_PARAM_LOGIT_LAMBDA].host_f32;
            std::vector<float> c_h(static_cast<size_t>(BT) * c.d_mem, 0.0f);
            parallel_for_range(B, 2, [&](int b) {
                for (int d = 0; d < c.d_mem; ++d) {
                    float st[kMaxEchoScales]{};
                    for (int t = 0; t < T; ++t) {
                        const size_t bt = static_cast<size_t>(b) * T + t;
                        const float et = e_h[bt * c.d_mem + d];
                        float ct = 0.0f;
                        for (int s = 0; s < ns; ++s) {
                            const float lam = sigmoid_f32(ll[s]);
                            st[s] = lam * st[s] + (1.0f - lam) * et;
                            ct += smix[static_cast<size_t>(s) * c.d_mem + d] * st[s];
                        }
                        c_h[bt * c.d_mem + d] = ct;
                    }
                }
            });
            c_acc_bf16 = upload_bf16_2d(ctx->device.get(), c_h.data(), static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_mem), BT_p, ctx->d_mem_p);
        }

        // bind_in = [e, c] -> W_bind + b_bind -> tanh -> W_k, W_v, W_seed
        ctx->act_bind_in = ttnn::concat({ctx->act_e, c_acc_bf16}, 1, dram_mem());
        ttnn::Tensor u_pre = linear_fwd(ctx, ctx->act_bind_in, OQTT_PARAM_W_BIND, OQTT_PARAM_B_BIND);
        ctx->act_u = ttnn::tanh(u_pre, dram_mem(), std::nullopt, false);
        ctx->act_tape_k = linear_fwd(ctx, ctx->act_u, OQTT_PARAM_W_K, -1);
        ctx->act_tape_v = linear_fwd(ctx, ctx->act_u, OQTT_PARAM_W_V, -1);
        ctx->act_z0 = linear_fwd(ctx, ctx->act_u, OQTT_PARAM_W_SEED, -1);

        // Pre-reshape frozen Episodic Tape (K, V) ONCE across all K_max ticks!
        ensure_episodic_masks(ctx, T);
        auto split_kv_to_4d = [&](const ttnn::Tensor& x, uint32_t dh, uint32_t dh_p) {
            std::vector<ttnn::Tensor> b_list;
            b_list.reserve(B_u);
            for (uint32_t b = 0; b < B_u; ++b) {
                ttnn::Tensor xb = slice_2d(x, b * T_u, 0u, (b + 1u) * T_u, H_ep * dh);
                if (T_p != T_u) {
                    ttsl::SmallVector<std::array<uint32_t, 2>> pt = {{0u, T_p - T_u}, {0u, 0u}};
                    xb = ttnn::pad(xb, pt, 0.0f, true, dram_mem());
                }
                std::vector<ttnn::Tensor> h_list;
                h_list.reserve(H_ep);
                for (uint32_t h = 0; h < H_ep; ++h) {
                    ttnn::Tensor xh = slice_2d(xb, 0u, h * dh, T_p, (h + 1u) * dh);
                    if (dh_p != dh) {
                        ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, dh_p - dh}};
                        xh = ttnn::pad(xh, pd, 0.0f, true, dram_mem());
                    }
                    h_list.push_back(ttnn::reshape(xh, tt_m::Shape({1u, 1u, T_p, dh_p}), dram_mem()));
                }
                b_list.push_back((H_ep > 1u) ? ttnn::concat(h_list, 1, dram_mem()) : h_list[0]);
            }
            return (B_u > 1u) ? ttnn::concat(b_list, 0, dram_mem()) : b_list[0];
        };

        // Fast path when T == T_p && dh == dh_p (true for TinyStories B=32, T=512, H_ep=4, d_k_h=64!)
        auto fast_to_bhtd = [&](const ttnn::Tensor& x, uint32_t dh, uint32_t dh_p) {
            if (T_u == T_p && dh == dh_p && BT_p == B_u * T_u) {
                ttnn::Tensor x4 = ttnn::reshape(x, tt_m::Shape({B_u, T_u, H_ep, dh}), dram_mem());
                return ttnn::transpose(x4, 1, 2, dram_mem());
            }
            return split_kv_to_4d(x, dh, dh_p);
        };
        auto fast_from_bhtd = [&](const ttnn::Tensor& x4, uint32_t dh, uint32_t dh_p) {
            if (T_u == T_p && dh == dh_p && BT_p == B_u * T_u) {
                ttnn::Tensor xt = ttnn::transpose(x4, 1, 2, dram_mem());
                return ttnn::reshape(xt, tt_m::Shape({BT_p, H_ep * dh}), dram_mem());
            }
            std::vector<ttnn::Tensor> b_list;
            b_list.reserve(B_u);
            for (uint32_t b = 0; b < B_u; ++b) {
                std::vector<ttnn::Tensor> h_list;
                h_list.reserve(H_ep);
                for (uint32_t h = 0; h < H_ep; ++h) {
                    ttnn::Tensor xh = ttnn::reshape(slice_4d(x4, b, h, 0u, 0u, b + 1u, h + 1u, T_u, dh), tt_m::Shape({T_u, dh}), dram_mem());
                    h_list.push_back(xh);
                }
                b_list.push_back((H_ep > 1u) ? ttnn::concat(h_list, 1, dram_mem()) : h_list[0]);
            }
            ttnn::Tensor out = (B_u > 1u) ? ttnn::concat(b_list, 0, dram_mem()) : b_list[0];
            if (BT_p != static_cast<uint32_t>(BT) || pad32(H_ep * dh) != H_ep * dh) {
                ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, BT_p - static_cast<uint32_t>(BT)}, {0u, pad32(H_ep * dh) - H_ep * dh}};
                out = ttnn::pad(out, pd, 0.0f, true, dram_mem());
            }
            return out;
        };

        const float ep_scale = 1.0f / std::sqrt(static_cast<float>(ctx->d_k_h_ep));
        ttnn::Tensor k_ep_4d = fast_to_bhtd(ctx->act_tape_k, d_k_h, d_k_h_p);
        ttnn::Tensor v_ep_4d = fast_to_bhtd(ctx->act_tape_v, d_v_h, d_v_h_p);
        const auto ep_dt = gemm_dtype_from_prec(c.precision);
        ttnn::Tensor k_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? k_ep_4d : ttnn::typecast(k_ep_4d, ep_dt, dram_mem());
        ttnn::Tensor v_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? v_ep_4d : ttnn::typecast(v_ep_4d, ep_dt, dram_mem());

        const int w_out_pid = c.tie_embed ? OQTT_PARAM_EMBED : OQTT_PARAM_W_OUT;
        const float gamma = std::exp(ctx->params[OQTT_PARAM_LOG_GAMMA].host_f32[0]);
        const float b_pop = ctx->params[OQTT_PARAM_B_POP].host_f32[0];
        const ttnn::Tensor& w_pop_col = ctx->cached_w_pop_col_f32;

        // 2. K_max recurrent latent thought ticks over the single frozen tape
        const bool use_async_overlap = (ctx->ltm_mode != LtmMode::Device) && !prof &&
                                       (BT >= 64) && (get_pool().num_workers() > 0) &&
                                       (std::getenv("OSAI_QUARTZ_TT_NO_OVERLAP") == nullptr);
        pt(p_echo, t_s);
        for (int k = 0; k < c.k_max; ++k) {
            if (tr) { std::fprintf(stderr, "[OQTT-FWD] tick %d start\n", k); std::fflush(stderr); }
            if (prof) t_s = now_ms();
            TickCache& tk = ctx->ticks[static_cast<size_t>(k)];
            tk.z_in = (k == 0) ? ctx->act_z0 : ctx->ticks[static_cast<size_t>(k - 1)].z_next;
            auto [zh, irms] = rms_norm_fwd(tk.z_in, c.d_z, c.rms_eps);
            tk.z_hat = std::move(zh);
            tk.inv_rms_z = std::move(irms);

            // Issue q_lt FIRST so CPU LTM runs in parallel with Blackhole EpisodicTape + EffortGate!
            LtmFwdJob ltm_fwd_job;
            std::vector<bfloat16> r_lt_bf_async;
            AsyncPoolGuard ltm_fwd_guard;
            if (use_async_overlap) {
                tlog("ltm_async_start");
                tk.q_lt = linear_fwd(ctx, tk.z_hat, OQTT_PARAM_W_QLT, -1);
                ensure_ltm_views(ctx);
                tk.h_q_lt_bf16 = download_bf16_2d_unpad(tk.q_lt, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_k), ctx->d_k_p);
                const size_t hm = static_cast<size_t>(BT) * c.h_lt * c.ltm_top_m;
                tk.h_ltm_slot.resize(hm);
                tk.h_ltm_i.resize(hm);
                tk.h_ltm_j.resize(hm);
                tk.h_ltm_w.resize(hm);
                r_lt_bf_async.resize(static_cast<size_t>(BT_p) * ctx->d_v_p);
                if (static_cast<uint32_t>(BT) < BT_p) {
                    std::memset(r_lt_bf_async.data() + static_cast<size_t>(BT) * ctx->d_v_p, 0,
                                static_cast<size_t>(BT_p - static_cast<uint32_t>(BT)) * ctx->d_v_p * sizeof(bfloat16));
                }
                fill_ltm_fwd_job(ltm_fwd_job, ctx, BT, tk.h_q_lt_bf16.data(), nullptr, r_lt_bf_async.data(), nullptr,
                                 tk.h_ltm_slot.data(), tk.h_ltm_i.data(), tk.h_ltm_j.data(), tk.h_ltm_w.data());
                ltm_fwd_guard.pool = &get_pool();
                ltm_fwd_guard.active = get_pool().submit_workers_async(&ltm_fwd_job);
            }

            tlog("ep");
            // Multi-head episodic tape read (overlaps with CPU LTM!)
            tk.q_ep = linear_fwd(ctx, tk.z_hat, OQTT_PARAM_W_QEP, -1);
            ttnn::Tensor q_ep_4d = fast_to_bhtd(tk.q_ep, d_k_h, d_k_h_p);
            ttnn::Tensor q_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? q_ep_4d : ttnn::typecast(q_ep_4d, ep_dt, dram_mem());
            ttnn::Tensor scores = ttnn::matmul(q_ep_g, k_ep_g, false, true, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ep);
            ttnn::Tensor sc_masked = ttnn::add(ttnn::multiply(scores, ep_scale, std::nullopt, dram_mem()), ctx->ep_decay_bias_bf16, std::nullopt, dram_mem());
            tk.ep_probs = ttnn::softmax(sc_masked, -1, dram_mem(), ccfg_hifi4, /*numeric_stable=*/true);
            ttnn::Tensor p_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? tk.ep_probs : ttnn::typecast(tk.ep_probs, ep_dt, dram_mem());
            ttnn::Tensor r_ep_4d = ttnn::matmul(p_ep_g, v_ep_g, false, false, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ep);
            tk.r_ep = fast_from_bhtd(r_ep_4d, d_v_h, d_v_h_p);
            pt(p_ep, t_s); if (prof) t_s = now_ms();
            tlog("effort");

            // Effort gate (also overlaps with CPU LTM!)
            tk.effort = compute_effort_fwd(ctx, BT_p, k, tk.z_hat, tk.r_ep);
            pt(p_eff, t_s); if (prof) t_s = now_ms();
            tlog("ltm");

            // Join async LTM or run synchronous fallback / device mode
            if (use_async_overlap) {
                ltm_fwd_guard.wait();
                tk.r_lt_raw = upload_bf16_vec_2d(ctx->device.get(), std::move(r_lt_bf_async), BT_p, ctx->d_v_p, tt_m::Layout::TILE);
            } else {
                tk.q_lt = linear_fwd(ctx, tk.z_hat, OQTT_PARAM_W_QLT, -1);
                if (ctx->ltm_mode == LtmMode::Device) {
                    ltm_device_fwd(ctx, BT, BT_p, tk.q_lt, tk);
                    pt(p_ltm_d, t_s);
                } else {
                    ensure_ltm_views(ctx);
                    tk.h_q_lt_bf16 = download_bf16_2d_unpad(tk.q_lt, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_k), ctx->d_k_p);
                    pt(p_ltm_d, t_s); if (prof) t_s = now_ms();
                    const size_t hm = static_cast<size_t>(BT) * c.h_lt * c.ltm_top_m;
                    tk.h_ltm_slot.resize(hm);
                    tk.h_ltm_i.resize(hm);
                    tk.h_ltm_j.resize(hm);
                    tk.h_ltm_w.resize(hm);
                    std::vector<bfloat16> r_lt_bf(static_cast<size_t>(BT_p) * ctx->d_v_p, bfloat16(0.0f));
                    ltm_cpu_fwd_impl(ctx, BT, tk.h_q_lt_bf16.data(), nullptr, r_lt_bf.data(), nullptr, tk.h_ltm_slot.data(), tk.h_ltm_i.data(), tk.h_ltm_j.data(), tk.h_ltm_w.data());
                    if (prof) { p_ltm_c += now_ms() - t_s; t_s = now_ms(); }
                    tk.r_lt_raw = upload_bf16_vec_2d(ctx->device.get(), std::move(r_lt_bf), BT_p, ctx->d_v_p, tt_m::Layout::TILE);
                    pt(p_ltm_d, t_s);
                }
            }
            if (prof) t_s = now_ms();
            tlog("pack");

            // Pack padded ODE input [z_hat, r_ep, effort*r_lt_raw, phase, 0...0]
            tk.inp_pad = pack_ode_inp_dev(ctx, BT_p, k, tk.z_hat, tk.r_ep, tk.r_lt_raw, tk.effort);
            tlog("ode");

            // Contractive ODE candidate & gate
            ttnn::Tensor cand_pre;
            if (c.d_ode == 0) {
                cand_pre = linear_fwd(ctx, tk.inp_pad, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1);
            } else {
                tk.ode_h_pre = linear_fwd(ctx, tk.inp_pad, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1);
                ttnn::Tensor h_act = ttnn::silu(tk.ode_h_pre, dram_mem());
                cand_pre = linear_fwd(ctx, h_act, OQTT_PARAM_W_C2, OQTT_PARAM_B_C2);
            }
            ttnn::Tensor gate_pre = linear_fwd(ctx, tk.inp_pad, OQTT_PARAM_W_G, OQTT_PARAM_B_G);

            // ODE + Integrate-and-Fire Pop Gate
            ttnn::Tensor cand_t = ttnn::tanh(cand_pre, dram_mem(), std::nullopt, false);
            ttnn::Tensor gate_t = ttnn::sigmoid(gate_pre, static_cast<int>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_mem());
            ttnn::Tensor dz_t = ttnn::multiply(gate_t, ttnn::subtract(cand_t, tk.z_in, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor z_next_t = ttnn::add(tk.z_in, dz_t, std::nullopt, dram_mem());

            ttnn::Tensor dz_f = ttnn::typecast(dz_t, tt_m::DataType::FLOAT32, dram_mem());
            ttnn::Tensor zi_f = ttnn::typecast(tk.z_in, tt_m::DataType::FLOAT32, dram_mem());
            ttnn::Tensor zn_f = ttnn::typecast(z_next_t, tt_m::DataType::FLOAT32, dram_mem());
            ttnn::Tensor dz_n = ttnn::sqrt(ttnn::sum(ttnn::square(dz_f, dram_mem()), -1, true, dram_mem(), ccfg_hifi4), false, dram_mem());
            ttnn::Tensor z_n = ttnn::sqrt(ttnn::sum(ttnn::square(zi_f, dram_mem()), -1, true, dram_mem(), ccfg_hifi4), false, dram_mem());
            ttnn::Tensor settle_t = ttnn::divide(dz_n, ttnn::add(z_n, c.settle_eps, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor pop_dot_32 = ttnn::matmul(zn_f, w_pop_col, false, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg_hifi4);
            ttnn::Tensor pop_dot = slice_2d(pop_dot_32, 0u, 0u, BT_p, 1u);
            ttnn::Tensor pop_logit = ttnn::add(ttnn::subtract(pop_dot, ttnn::multiply(settle_t, gamma, std::nullopt, dram_mem()), std::nullopt, dram_mem()), b_pop, std::nullopt, dram_mem());
            ttnn::Tensor hazard_t = ttnn::sigmoid(pop_logit, static_cast<int>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_mem());

            tk.cand = std::move(cand_t);
            tk.gate = std::move(gate_t);
            tk.dz = std::move(dz_t);
            tk.z_next = std::move(z_next_t);
            tk.dz_norm = std::move(dz_n);
            tk.z_norm = std::move(z_n);
            tk.settle = std::move(settle_t);
            tk.hazard = std::move(hazard_t);

            // Discrete readout RMSNorm + logits
            auto [zo_h, zo_ir] = rms_norm_fwd(tk.z_next, c.d_z, c.rms_eps);
            tk.z_out_hat = std::move(zo_h);
            tk.inv_rms_out = std::move(zo_ir);
            ttnn::Tensor logits_k = linear_fwd(ctx, tk.z_out_hat, w_out_pid, OQTT_PARAM_B_OUT);
            if (ctx->d_v_pad_vocab != static_cast<uint32_t>(c.vocab_size)) {
                ttnn::Tensor l_valid = slice_2d(logits_k, 0u, 0u, BT_p, static_cast<uint32_t>(c.vocab_size));
                ttsl::SmallVector<std::array<uint32_t, 2>> pv = {{0u, 0u}, {0u, ctx->d_v_pad_vocab - static_cast<uint32_t>(c.vocab_size)}};
                logits_k = ttnn::pad(l_valid, pv, kNegInf, true, dram_mem());
            }

            if (compute_loss) {
                pt(p_ode, t_s); if (prof) t_s = now_ms();
                tlog("ce");
                // Single TILE softmax (eliminates redundant FP32 softmax + 192 ROW_MAJOR layout conversions!)
                ttnn::Tensor probs_k = ttnn::softmax(logits_k, -1, dram_mem(), ccfg_hifi4, /*numeric_stable=*/true);
                if (ctx->use_oh_ce && c.vocab_size <= 65535) {
                    ttnn::Tensor p_tgt_bf = ttnn::sum(ttnn::multiply(probs_k, ctx->d_tgt_oh_bf16, std::nullopt, dram_mem()), -1, true, dram_mem(), ccfg_hifi4);
                    ttnn::Tensor p_tgt_f = ttnn::maximum(ttnn::typecast(p_tgt_bf, tt_m::DataType::FLOAT32, dram_mem()), 1e-30f, std::nullopt, dram_mem());
                    tk.ce = ttnn::multiply(ttnn::log(p_tgt_f, false, dram_mem()), -1.0f, std::nullopt, dram_mem());
                    tlog("ce_argmax");
                    // Fast native TILE topk(k=1) for pred (fallback avoids ROW_MAJOR conversion!)
                    auto tk_p = ttnn::topk(probs_k, 1u, -1, true, false, dram_mem());
                    tk.pred = tk_p[1];
                } else {
                    ttnn::Tensor l_f32 = ttnn::typecast(logits_k, tt_m::DataType::FLOAT32, dram_mem());
                    ttnn::Tensor max_l = ttnn::max(l_f32, -1, true, dram_mem());
                    ttnn::Tensor ex = ttnn::exp(ttnn::subtract(l_f32, max_l, std::nullopt, dram_mem()), false, dram_mem());
                    ttnn::Tensor sum_e = ttnn::sum(ex, -1, true, dram_mem(), ccfg_hifi4);
                    ttnn::Tensor lse = ttnn::add(max_l, ttnn::log(sum_e, false, dram_mem()), std::nullopt, dram_mem());
                    tlog("ce_gather");
                    constexpr uint32_t kCeChunkRows = 1024u;
                    std::vector<ttnn::Tensor> tgt_l_parts;
                    std::vector<ttnn::Tensor> pred_parts;
                    for (uint32_t r0 = 0u; r0 < BT_p; r0 += kCeChunkRows) {
                        const uint32_t r1 = std::min(r0 + kCeChunkRows, BT_p);
                        ttnn::Tensor l_rm_c = ensure_rm_bf16(slice_2d(logits_k, r0, 0u, r1, static_cast<uint32_t>(c.vocab_size)));
                        ttnn::Tensor tgt_c = slice_2d(ctx->d_tgt_col_u32, r0, 0u, r1, 1u);
                        tgt_l_parts.push_back(ttnn::gather(l_rm_c, 1, tgt_c, dram_mem()));
                        pred_parts.push_back(ttnn::argmax(l_rm_c, -1, false, std::nullopt, dram_mem()));
                    }
                    ttnn::Tensor tgt_l_rm = (tgt_l_parts.size() > 1u) ? ttnn::concat(tgt_l_parts, 0, dram_mem()) : tgt_l_parts[0];
                    ttnn::Tensor tgt_l_f32 = ttnn::to_layout(ttnn::typecast(tgt_l_rm, tt_m::DataType::FLOAT32, dram_mem()), tt_m::Layout::TILE, tt_m::DataType::FLOAT32, dram_mem());
                    tk.ce = ttnn::subtract(lse, tgt_l_f32, std::nullopt, dram_mem());
                    tlog("ce_argmax");
                    tk.pred = (pred_parts.size() > 1u) ? ttnn::concat(pred_parts, 0, dram_mem()) : pred_parts[0];
                }
                if (ctx->save_logits_for_bwd) {
                    tk.probs_out = std::move(probs_k);
                }
                pt(p_ce, t_s);
            }
            if (ctx->save_logits_for_bwd && !compute_loss) {
                tk.logits = std::move(logits_k);
            }
        }
        tlog("survival");
        if (prof) t_s = now_ms();

        // 3. Survival recursion + exact FP64 metrics (batched D2H: 2 transfers instead of 30!)
        if (compute_loss) {
            std::vector<HostTickStats>& ht_all = ctx->h_ticks;
            const int K = c.k_max;
            std::vector<ttnn::Tensor> surv_rows;
            surv_rows.reserve(static_cast<size_t>(K));
            std::vector<ttnn::Tensor> pred_rows;
            pred_rows.reserve(static_cast<size_t>(K));
            bool all_pred_u16 = true;
            for (int k = 0; k < K; ++k) {
                const TickCache& tk = ctx->ticks[static_cast<size_t>(k)];
                ttnn::Tensor e_rm = ttnn::to_layout(tk.effort, tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem());
                ttnn::Tensor s_rm = ttnn::to_layout(tk.settle, tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem());
                ttnn::Tensor h_rm = ttnn::to_layout(tk.hazard, tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem());
                ttnn::Tensor c_rm = ttnn::to_layout(tk.ce, tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem());
                surv_rows.push_back(ttnn::concat({e_rm, s_rm, h_rm, c_rm}, 1, dram_mem()));
                if (tk.pred.dtype() != tt_m::DataType::UINT16) all_pred_u16 = false;
            }
            tlog("surv_dl_batched");
            ttnn::Tensor surv_cat = (surv_rows.size() > 1u) ? ttnn::concat(surv_rows, 0, dram_mem()) : surv_rows[0];
            std::vector<float> surv_h = surv_cat.to_vector<float>();
            if (surv_h.size() < static_cast<size_t>(K) * BT_p * 4u) {
                throw std::runtime_error("batched survival scalar tensor smaller than K*BT_p*4");
            }
            for (int k = 0; k < K; ++k) {
                HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                ht.effort.resize(BT_p);
                ht.settle.resize(BT_p);
                ht.hazard.resize(BT_p);
                ht.ce.resize(BT_p);
                const float* base = surv_h.data() + static_cast<size_t>(k) * BT_p * 4u;
                for (uint32_t bt = 0; bt < BT_p; ++bt) {
                    ht.effort[bt] = base[bt * 4u + 0u];
                    ht.settle[bt] = base[bt * 4u + 1u];
                    ht.hazard[bt] = base[bt * 4u + 2u];
                    ht.ce[bt]     = base[bt * 4u + 3u];
                }
            }
            tlog("surv_dl_pred");
            if (all_pred_u16) {
                for (int k = 0; k < K; ++k) {
                    const ttnn::Tensor& pr = ctx->ticks[static_cast<size_t>(k)].pred;
                    ttnn::Tensor prm = (pr.layout() == tt_m::Layout::ROW_MAJOR)
                                           ? pr
                                           : ttnn::to_layout(pr, tt_m::Layout::ROW_MAJOR, std::nullopt, dram_mem());
                    pred_rows.push_back(ttnn::reshape(prm, tt_m::Shape({BT_p, prm.padded_shape()[prm.padded_shape().rank() - 1]}), dram_mem()));
                }
                ttnn::Tensor pred_cat = (pred_rows.size() > 1u) ? ttnn::concat(pred_rows, 0, dram_mem()) : pred_rows[0];
                std::vector<uint16_t> p16 = pred_cat.to_vector<uint16_t>();
                const uint32_t stride_p = pred_cat.padded_shape()[1];
                for (int k = 0; k < K; ++k) {
                    HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                    ht.pred.assign(BT_p, 0u);
                    const uint16_t* pbase = p16.data() + static_cast<size_t>(k) * BT_p * stride_p;
                    for (int bt = 0; bt < BT; ++bt) {
                        ht.pred[bt] = static_cast<uint32_t>(pbase[static_cast<size_t>(bt) * stride_p]);
                    }
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    const TickCache& tk = ctx->ticks[static_cast<size_t>(k)];
                    HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                    if (tk.pred.dtype() == tt_m::DataType::UINT16) {
                        ttnn::Tensor prm = (tk.pred.layout() == tt_m::Layout::ROW_MAJOR)
                                               ? tk.pred
                                               : ttnn::to_layout(tk.pred, tt_m::Layout::ROW_MAJOR, std::nullopt, dram_mem());
                        std::vector<uint16_t> p16 = prm.to_vector<uint16_t>();
                        const uint32_t stride_p = prm.padded_shape()[prm.padded_shape().rank() - 1];
                        ht.pred.assign(BT_p, 0u);
                        for (int bt = 0; bt < BT; ++bt) ht.pred[bt] = static_cast<uint32_t>(p16[static_cast<size_t>(bt) * stride_p]);
                    } else {
                        ht.pred = tk.pred.to_vector<uint32_t>();
                    }
                }
            }
            for (int k = 0; k < K; ++k) {
                HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                ht.survival.assign(BT_p, 0.0f);
                ht.p_pop.assign(BT_p, 0.0f);
                ht.d_effort_loss.assign(BT_p, 0.0f);
                ht.d_h.assign(BT_p, 0.0f);
            }
            double l_loss = 0.0, l_ce = 0.0, l_ticks = 0.0, l_eff = 0.0, l_set = 0.0, l_corr = 0.0, l_act = 0.0;
            for (int bt = 0; bt < BT; ++bt) {
                float s = 1.0f;
                for (int k = 0; k < K; ++k) {
                    HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                    ht.survival[bt] = s;
                    const float hk = ht.hazard[bt];
                    if (k + 1 < K) {
                        ht.p_pop[bt] = s * hk;
                        s = s * (1.0f - hk);
                    } else {
                        ht.p_pop[bt] = s;
                    }
                }
                const uint32_t tgt = ctx->h_targets[bt];
                if (tgt != OSAI_QUARTZ_TT_IGNORE_TARGET && tgt < static_cast<uint32_t>(c.vocab_size)) {
                    l_act += 1.0;
                    double ce_pos = 0.0, tk_pos = 0.0, ef_pos = 0.0, st_pos = 0.0;
                    int pop_k = K - 1;
                    bool popped = false;
                    for (int k = 0; k < K; ++k) {
                        HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                        const double surv_k = ht.survival[bt];
                        const double ppop_k = ht.p_pop[bt];
                        ce_pos += ppop_k * ht.ce[bt];
                        tk_pos += ppop_k * static_cast<double>(k + 1);
                        ef_pos += surv_k * ht.effort[bt];
                        st_pos += ppop_k * ht.settle[bt];
                        if (!popped) {
                            const float s_next = (k + 1 < K) ? ht_all[k + 1].survival[bt] : 0.0f;
                            if (1.0f - s_next >= c.pop_threshold) {
                                pop_k = k;
                                popped = true;
                            }
                        }
                        ht.d_effort_loss[bt] = c.beta_effort * ht.survival[bt];
                    }
                    if (ht_all[pop_k].pred[bt] == tgt) l_corr += 1.0;
                    l_ce += ce_pos;
                    l_ticks += tk_pos;
                    l_eff += ef_pos;
                    l_set += st_pos;
                    l_loss += ce_pos + static_cast<double>(c.beta_tick) * tk_pos + static_cast<double>(c.beta_effort) * ef_pos;

                    const float d_p_last = ht_all[K - 1].ce[bt] + c.beta_tick * static_cast<float>(K);
                    const float d_s_last = c.beta_effort * ht_all[K - 1].effort[bt];
                    float d_s_carry = d_p_last + d_s_last;
                    ht_all[K - 1].d_h[bt] = 0.0f;
                    for (int k = K - 2; k >= 0; --k) {
                        HostTickStats& ht = ht_all[static_cast<size_t>(k)];
                        const float d_pk = ht.ce[bt] + c.beta_tick * static_cast<float>(k + 1);
                        const float d_sk = c.beta_effort * ht.effort[bt];
                        const float hk = ht.hazard[bt];
                        ht.d_h[bt] = (d_pk - d_s_carry) * ht.survival[bt];
                        d_s_carry = d_sk + d_pk * hk + d_s_carry * (1.0f - hk);
                    }
                }
            }
            OsaiQuartzTtMetrics m{};
            m.active_tokens = static_cast<uint64_t>(l_act + 0.5);
            if (l_act > 0.0) {
                m.loss = l_loss / l_act;
                m.ce_loss = l_ce / l_act;
                m.mean_ticks = l_ticks / l_act;
                m.mean_effort = l_eff / l_act;
                m.mean_settle = l_set / l_act;
                m.accuracy = l_corr / l_act;
            }
            m.grad_norm = ctx->last_grad_norm;
            ctx->last_metrics = m;
        }
        if (prof) {
            p_surv = now_ms() - t_s;
            std::fprintf(stderr, "[PROF-FWD] emb=%.1f echo=%.1f ep=%.1f eff=%.1f ltm_xfer=%.1f ltm_cpu=%.1f ode+wout=%.1f ce=%.1f surv=%.1f ms\n",
                         p_emb, p_echo, p_ep, p_eff, p_ltm_d, p_ltm_c, p_ode, p_ce, p_surv);
        }
        recompute_tracked_dram(ctx);
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_forward", e.what());
        return -10;
    } catch (...) {
        set_error("osai_quartz_tt_forward", "unknown exception");
        return -11;
    }
}

int osai_quartz_tt_backward(OsaiQuartzTtCtx* ctx, int B, int T, float loss_scale_override) {
    clear_error();
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    try {
        const OsaiQuartzTtConfig& c = ctx->cfg;
        const int BT = B * T;
        const uint32_t B_u = static_cast<uint32_t>(B);
        const uint32_t T_u = static_cast<uint32_t>(T);
        const uint32_t T_p = pad32(T_u);
        const uint32_t BT_p = pad32(static_cast<uint32_t>(BT));
        const uint32_t H_ep = static_cast<uint32_t>(c.h_ep);
        const uint32_t d_k_h = static_cast<uint32_t>(ctx->d_k_h_ep);
        const uint32_t d_v_h = static_cast<uint32_t>(ctx->d_v_h_ep);
        const uint32_t d_k_h_p = ctx->d_k_h_ep_p;
        const uint32_t d_v_h_p = ctx->d_v_h_ep_p;
        const uint32_t V = static_cast<uint32_t>(c.vocab_size);
        const auto ccfg_ep = make_compute_cfg(math_fidelity_from_cfg(c.math_fidelity), true, false, true);
        const auto ccfg_hifi4 = make_hifi4_fp32_cfg();

        float loss_scale = loss_scale_override;
        if (loss_scale <= 0.0f) {
            if (ctx->last_active_tokens <= 0) return 0;
            loss_scale = 1.0f / static_cast<float>(ctx->last_active_tokens);
        }

        const int w_out_pid = c.tie_embed ? OQTT_PARAM_EMBED : OQTT_PARAM_W_OUT;
        const float ep_scale = 1.0f / std::sqrt(static_cast<float>(ctx->d_k_h_ep));
        const float gamma = std::exp(ctx->params[OQTT_PARAM_LOG_GAMMA].host_f32[0]);
        const auto& w_pop_h = ctx->params[OQTT_PARAM_W_POP].host_f32;
        const auto& we_h = ctx->params[OQTT_PARAM_W_E].host_f32;

        // Pre-format frozen tape K, V in [B, H_ep, T_p, dh_p] ONCE
        auto to_bhtd = [&](const ttnn::Tensor& x, uint32_t dh, uint32_t dh_p) {
            if (T_u == T_p && dh == dh_p && BT_p == B_u * T_u) {
                return ttnn::transpose(ttnn::reshape(x, tt_m::Shape({B_u, T_u, H_ep, dh}), dram_mem()), 1, 2, dram_mem());
            }
            std::vector<ttnn::Tensor> b_list;
            for (uint32_t b = 0; b < B_u; ++b) {
                ttnn::Tensor xb = slice_2d(x, b * T_u, 0u, (b + 1u) * T_u, H_ep * dh);
                if (T_p != T_u) {
                    ttsl::SmallVector<std::array<uint32_t, 2>> pt = {{0u, T_p - T_u}, {0u, 0u}};
                    xb = ttnn::pad(xb, pt, 0.0f, true, dram_mem());
                }
                std::vector<ttnn::Tensor> h_list;
                for (uint32_t h = 0; h < H_ep; ++h) {
                    ttnn::Tensor xh = slice_2d(xb, 0u, h * dh, T_p, (h + 1u) * dh);
                    if (dh_p != dh) {
                        ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, dh_p - dh}};
                        xh = ttnn::pad(xh, pd, 0.0f, true, dram_mem());
                    }
                    h_list.push_back(ttnn::reshape(xh, tt_m::Shape({1u, 1u, T_p, dh_p}), dram_mem()));
                }
                b_list.push_back((H_ep > 1u) ? ttnn::concat(h_list, 1, dram_mem()) : h_list[0]);
            }
            return (B_u > 1u) ? ttnn::concat(b_list, 0, dram_mem()) : b_list[0];
        };
        auto from_bhtd = [&](const ttnn::Tensor& x4, uint32_t dh, uint32_t dh_p) {
            if (T_u == T_p && dh == dh_p && BT_p == B_u * T_u) {
                return ttnn::reshape(ttnn::transpose(x4, 1, 2, dram_mem()), tt_m::Shape({BT_p, H_ep * dh}), dram_mem());
            }
            std::vector<ttnn::Tensor> b_list;
            for (uint32_t b = 0; b < B_u; ++b) {
                std::vector<ttnn::Tensor> h_list;
                for (uint32_t h = 0; h < H_ep; ++h) {
                    h_list.push_back(ttnn::reshape(slice_4d(x4, b, h, 0u, 0u, b + 1u, h + 1u, T_u, dh), tt_m::Shape({T_u, dh}), dram_mem()));
                }
                b_list.push_back((H_ep > 1u) ? ttnn::concat(h_list, 1, dram_mem()) : h_list[0]);
            }
            ttnn::Tensor out = (B_u > 1u) ? ttnn::concat(b_list, 0, dram_mem()) : b_list[0];
            if (BT_p != static_cast<uint32_t>(BT) || pad32(H_ep * dh) != H_ep * dh) {
                ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, BT_p - static_cast<uint32_t>(BT)}, {0u, pad32(H_ep * dh) - H_ep * dh}};
                out = ttnn::pad(out, pd, 0.0f, true, dram_mem());
            }
            return out;
        };

        const auto ep_dt = gemm_dtype_from_prec(c.precision);
        ttnn::Tensor k_ep_4d = to_bhtd(ctx->act_tape_k, d_k_h, d_k_h_p);
        ttnn::Tensor v_ep_4d = to_bhtd(ctx->act_tape_v, d_v_h, d_v_h_p);
        ttnn::Tensor k_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? k_ep_4d : ttnn::typecast(k_ep_4d, ep_dt, dram_mem());
        ttnn::Tensor v_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? v_ep_4d : ttnn::typecast(v_ep_4d, ep_dt, dram_mem());

        ttnn::Tensor dk_ep_4d_acc = zeros_tile(ctx->device.get(), tt_m::Shape({B_u, H_ep, T_p, d_k_h_p}), tt_m::DataType::FLOAT32);
        ttnn::Tensor dv_ep_4d_acc = zeros_tile(ctx->device.get(), tt_m::Shape({B_u, H_ep, T_p, d_v_h_p}), tt_m::DataType::FLOAT32);
        ttnn::Tensor d_z_carry = zeros_tile(ctx->device.get(), tt_m::Shape({BT_p, ctx->d_z_p}), tt_m::DataType::BFLOAT16);
        ttnn::Tensor d_w_pop_acc, d_we_z_acc, d_we_v_acc, d_ep_logits_acc;
        std::vector<ttnn::Tensor> d_eff_sum_list;
        std::vector<int> d_eff_sum_ks;
        d_eff_sum_list.reserve(static_cast<size_t>(c.k_max));
        d_eff_sum_ks.reserve(static_cast<size_t>(c.k_max));

        // Host accumulators for tiny scalar/1D grads + optional hybrid LTM grads
        std::vector<double> d_w_pop_h(static_cast<size_t>(c.d_z), 0.0);
        double d_log_gamma_h = 0.0, d_b_pop_h = 0.0;
        std::vector<double> d_w_e_h(static_cast<size_t>(ctx->d_eff_in), 0.0);
        double d_b_e_h = 0.0;
        std::vector<double> d_log_decay_h(static_cast<size_t>(c.h_ep), 0.0);
        const auto& log_decay_vals = ctx->params[OQTT_PARAM_LOG_DECAY].host_f32;

        std::vector<float> dk1_h_acc, dk2_h_acc, dvmem_h_acc;
        if (ctx->ltm_mode != LtmMode::Device) {
            dk1_h_acc.assign(ctx->params[OQTT_PARAM_LTM_K1].log_len, 0.0f);
            dk2_h_acc.assign(ctx->params[OQTT_PARAM_LTM_K2].log_len, 0.0f);
            dvmem_h_acc.assign(ctx->params[OQTT_PARAM_LTM_VMEM].log_len, 0.0f);
        }

        ensure_small_caches(ctx);
        ensure_bt_caches(ctx, BT, BT_p);
        const ttnn::Tensor& w_pop_row_f32 = ctx->cached_w_pop_row_f32;
        const ttnn::Tensor& we_z_row_f32 = ctx->cached_we_z_row_f32;
        const ttnn::Tensor& we_v_row_f32 = ctx->cached_we_v_row_f32;

        const bool prof = (std::getenv("OQTT_PROFILE") != nullptr);
        auto now_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        double t_bwd0 = prof ? now_ms() : 0.0, b_ce=0, b_ode=0, b_ltm_x=0, b_ltm_c=0, b_ep=0;
        auto bt_pt = [&](double& acc, double t0) {
            if (prof) { tt_d::Finish(ctx->device->mesh_command_queue()); acc += now_ms() - t0; }
        };
        double t_bs = prof ? now_ms() : 0.0;
        for (int k = c.k_max - 1; k >= 0; --k) {
            if (prof) t_bs = now_ms();
            const TickCache& tk = ctx->ticks[static_cast<size_t>(k)];
            const HostTickStats& ht = ctx->h_ticks[static_cast<size_t>(k)];

            // 1. CE backward -> d_logits = (loss_scale * p_pop * valid) * (probs - one_hot(tgt))
            ttnn::Tensor probs_k = tk.probs_out;
            if (!tensor_ready(probs_k)) {
                ttnn::Tensor logits_k = linear_fwd(ctx, tk.z_out_hat, w_out_pid, OQTT_PARAM_B_OUT);
                if (ctx->d_v_pad_vocab != V) {
                    ttnn::Tensor lv = slice_2d(logits_k, 0u, 0u, BT_p, V);
                    ttsl::SmallVector<std::array<uint32_t, 2>> pv = {{0u, 0u}, {0u, ctx->d_v_pad_vocab - V}};
                    logits_k = ttnn::pad(lv, pv, kNegInf, true, dram_mem());
                }
                probs_k = ttnn::softmax(logits_k, -1, dram_mem(), ccfg_hifi4, /*numeric_stable=*/true);
            }
            ttnn::Tensor p_minus_oh;
            if (ctx->use_oh_ce) {
                // Zero ROW_MAJOR conversion, zero chunking: 100% TILE subtract!
                p_minus_oh = ttnn::subtract(probs_k, ctx->d_tgt_oh_bf16, std::nullopt, dram_mem());
            } else {
                constexpr uint32_t kScatChunkRows = 1024u;
                std::vector<ttnn::Tensor> p_parts;
                for (uint32_t r0 = 0u; r0 < BT_p; r0 += kScatChunkRows) {
                    const uint32_t r1 = std::min(r0 + kScatChunkRows, BT_p);
                    ttnn::Tensor pr_c = ensure_rm_bf16(slice_2d(probs_k, r0, 0u, r1, V));
                    ttnn::Tensor tgt_c = slice_2d(ctx->d_tgt_col_u32, r0, 0u, r1, 1u);
                    ttnn::Tensor nm_c = slice_2d(ctx->d_tgt_neg_mask, r0, 0u, r1, 1u);
                    ttnn::Tensor pm_c = ttnn::scatter_add(pr_c, 1, tgt_c, nm_c, dram_mem());
                    p_parts.push_back(ttnn::to_layout(pm_c, tt_m::Layout::TILE, tt_m::DataType::BFLOAT16, dram_mem()));
                }
                p_minus_oh = (p_parts.size() > 1u) ? ttnn::concat(p_parts, 0, dram_mem()) : p_parts[0];
                if (ctx->d_v_pad_vocab != V) {
                    ttsl::SmallVector<std::array<uint32_t, 2>> pv = {{0u, 0u}, {0u, ctx->d_v_pad_vocab - V}};
                    p_minus_oh = ttnn::pad(p_minus_oh, pv, 0.0f, true, dram_mem());
                }
            }
            std::vector<bfloat16> d_ce_vec(BT_p, bfloat16(0.0f));
            for (int bt = 0; bt < BT; ++bt) {
                d_ce_vec[bt] = bfloat16(loss_scale * ht.p_pop[bt] * ctx->h_tgt_valid[bt]);
            }
            ttnn::Tensor d_ce_col = ttnn::to_layout(
                ttnn::Tensor::from_vector(std::move(d_ce_vec), make_spec(tt_m::Shape({BT_p, 1u}), tt_m::DataType::BFLOAT16, tt_m::Layout::ROW_MAJOR), ctx->device.get()),
                tt_m::Layout::TILE, tt_m::DataType::BFLOAT16, dram_mem()
            );
            ttnn::Tensor d_logits_k = ttnn::multiply(p_minus_oh, d_ce_col, std::nullopt, dram_mem());

            ttnn::Tensor d_z_out_hat;
            linear_bwd_accum(ctx, d_logits_k, tk.z_out_hat, w_out_pid, OQTT_PARAM_B_OUT, d_z_out_hat, false);

            // RMSNorm readout backward into d_z_carry
            d_z_carry = rms_norm_bwd_accum(tk.z_next, tk.inv_rms_out, d_z_out_hat, d_z_carry, c.d_z);
            bt_pt(b_ce, t_bs); if (prof) t_bs = now_ms();

            // 2. ODE + Fire backward
            std::vector<float> d_pop_logit_v(BT_p, 0.0f);
            std::vector<float> d_scale_dz_v(BT_p, 0.0f);
            std::vector<float> d_scale_z_v(BT_p, 0.0f);
            std::vector<float> d_eff_loss_v(BT_p, 0.0f);
            for (int bt = 0; bt < BT; ++bt) {
                const float h = ht.hazard[bt];
                const float dh = ht.d_h[bt] * loss_scale;
                const float dpl = (dh != 0.0f) ? (dh * h * (1.0f - h)) : 0.0f;
                const float set_v = ht.settle[bt];
                d_pop_logit_v[bt] = dpl;
                d_log_gamma_h += static_cast<double>(dpl) * (-gamma * set_v);
                d_b_pop_h += static_cast<double>(dpl);
                d_eff_loss_v[bt] = ht.d_effort_loss[bt] * loss_scale;
            }
            ttnn::Tensor dpl_col = upload_f32_2d(ctx->device.get(), d_pop_logit_v.data(), BT_p, 1u, BT_p, 1u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
            ttnn::Tensor dpl_bf = ttnn::typecast(dpl_col, tt_m::DataType::BFLOAT16, dram_mem());
            // d_w_pop += sum_bt dpl * z_next (FP32 acc in sum, single readback after k loop!)
            ttnn::Tensor dw_pop_k = ttnn::sum(ttnn::multiply(tk.z_next, dpl_bf, std::nullopt, dram_mem()), 0, true, dram_mem(), ccfg_hifi4);
            d_w_pop_acc = (k == c.k_max - 1) ? dw_pop_k : ttnn::add(d_w_pop_acc, dw_pop_k, std::nullopt, dram_mem());

            // [BT_p, 1] scalar math stays FP32; [BT_p, d_z/d_ode] elementwise ops run in native BF16 (2-3x less DRAM traffic!)
            ttnn::Tensor denom = ttnn::add(tk.z_norm, c.settle_eps, std::nullopt, dram_mem());
            ttnn::Tensor d_settle = ttnn::multiply(dpl_col, -gamma, std::nullopt, dram_mem());
            ttnn::Tensor eps_safe_dz = ttnn::maximum(tk.dz_norm, 1e-30f, std::nullopt, dram_mem());
            ttnn::Tensor eps_safe_z = ttnn::maximum(tk.z_norm, 1e-30f, std::nullopt, dram_mem());
            ttnn::Tensor scale_dz = ttnn::multiply(
                ttnn::divide(d_settle, ttnn::multiply(denom, eps_safe_dz, std::nullopt, dram_mem()), std::nullopt, dram_mem()),
                ttnn::gtz(tk.dz_norm, dram_mem()), std::nullopt, dram_mem()
            );
            ttnn::Tensor scale_z = ttnn::multiply(
                ttnn::divide(ttnn::multiply(ttnn::multiply(d_settle, -1.0f, std::nullopt, dram_mem()), tk.settle, std::nullopt, dram_mem()),
                             ttnn::multiply(denom, eps_safe_z, std::nullopt, dram_mem()), std::nullopt, dram_mem()),
                ttnn::gtz(tk.z_norm, dram_mem()), std::nullopt, dram_mem()
            );
            ttnn::Tensor scale_dz_bf = ttnn::typecast(scale_dz, tt_m::DataType::BFLOAT16, dram_mem());
            ttnn::Tensor scale_z_bf = ttnn::typecast(scale_z, tt_m::DataType::BFLOAT16, dram_mem());
            ttnn::Tensor w_pop_row_bf = ttnn::typecast(w_pop_row_f32, tt_m::DataType::BFLOAT16, dram_mem());

            ttnn::Tensor dzn_tot = ttnn::add(d_z_carry, ttnn::multiply(dpl_bf, w_pop_row_bf, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor d_dz_d = ttnn::add(dzn_tot, ttnn::multiply(scale_dz_bf, tk.dz, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor d_cand = ttnn::multiply(d_dz_d, tk.gate, std::nullopt, dram_mem());
            ttnn::Tensor d_gate = ttnn::multiply(d_dz_d, ttnn::subtract(tk.cand, tk.z_in, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor d_z_in_bf16 = ttnn::subtract(ttnn::add(dzn_tot, ttnn::multiply(scale_z_bf, tk.z_in, std::nullopt, dram_mem()), std::nullopt, dram_mem()), d_cand, std::nullopt, dram_mem());

            ttnn::Tensor one_m_c2 = ttnn::add(ttnn::multiply(ttnn::square(tk.cand, dram_mem()), -1.0f, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem());
            ttnn::Tensor g_one_m_g = ttnn::multiply(tk.gate, ttnn::add(ttnn::multiply(tk.gate, -1.0f, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor d_cand_pre = ttnn::multiply(d_cand, one_m_c2, std::nullopt, dram_mem());
            ttnn::Tensor d_gate_pre = ttnn::multiply(d_gate, g_one_m_g, std::nullopt, dram_mem());

            // 3. Gate backward -> d_inp_pad
            ttnn::Tensor d_inp_pad;
            linear_bwd_accum(ctx, d_gate_pre, tk.inp_pad, OQTT_PARAM_W_G, OQTT_PARAM_B_G, d_inp_pad, false);

            // 4. Candidate backward -> accumulate into d_inp_pad
            if (c.d_ode == 0) {
                linear_bwd_accum(ctx, d_cand_pre, tk.inp_pad, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1, d_inp_pad, true);
            } else {
                ttnn::Tensor h_act = ttnn::silu(tk.ode_h_pre, dram_mem());
                ttnn::Tensor d_h_act;
                linear_bwd_accum(ctx, d_cand_pre, h_act, OQTT_PARAM_W_C2, OQTT_PARAM_B_C2, d_h_act, false);
                // Native BF16 silu backward: d_h_pre = d_h_act * s * (1 + x * (1 - s))
                ttnn::Tensor s_bf = ttnn::sigmoid(tk.ode_h_pre, static_cast<int>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_mem());
                ttnn::Tensor one_m_s = ttnn::add(ttnn::multiply(s_bf, -1.0f, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem());
                ttnn::Tensor dsilu = ttnn::multiply(s_bf, ttnn::add(ttnn::multiply(tk.ode_h_pre, one_m_s, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem()), std::nullopt, dram_mem());
                ttnn::Tensor d_h_pre = ttnn::multiply(d_h_act, dsilu, std::nullopt, dram_mem());
                linear_bwd_accum(ctx, d_h_pre, tk.inp_pad, OQTT_PARAM_W_C1, OQTT_PARAM_B_C1, d_inp_pad, true);
            }

            // 5. Unpack d_inp_pad + effort gate backward
            const uint32_t d_z = static_cast<uint32_t>(c.d_z);
            const uint32_t d_v = static_cast<uint32_t>(c.d_v);
            ttnn::Tensor di_z = slice_2d(d_inp_pad, 0u, 0u, BT_p, d_z);
            ttnn::Tensor di_re = slice_2d(d_inp_pad, 0u, d_z, BT_p, d_z + d_v);
            ttnn::Tensor di_rl = slice_2d(d_inp_pad, 0u, d_z + d_v, BT_p, d_z + 2u * d_v);
            if (ctx->d_z_p != d_z) di_z = ttnn::pad(di_z, ttsl::SmallVector<std::array<uint32_t, 2>>{{0u, 0u}, {0u, ctx->d_z_p - d_z}}, 0.0f, true, dram_mem());
            if (ctx->d_v_p != d_v) {
                di_re = ttnn::pad(di_re, ttsl::SmallVector<std::array<uint32_t, 2>>{{0u, 0u}, {0u, ctx->d_v_p - d_v}}, 0.0f, true, dram_mem());
                di_rl = ttnn::pad(di_rl, ttsl::SmallVector<std::array<uint32_t, 2>>{{0u, 0u}, {0u, ctx->d_v_p - d_v}}, 0.0f, true, dram_mem());
            }

            ttnn::Tensor de_dot_bf = ttnn::sum(ttnn::multiply(di_rl, tk.r_lt_raw, std::nullopt, dram_mem()), -1, true, dram_mem(), ccfg_hifi4);
            ttnn::Tensor de_dot = ttnn::typecast(de_dot_bf, tt_m::DataType::FLOAT32, dram_mem());
            ttnn::Tensor d_eff_loss_col = upload_f32_2d(ctx->device.get(), d_eff_loss_v.data(), BT_p, 1u, BT_p, 1u, tt_m::DataType::FLOAT32, tt_m::Layout::TILE);
            ttnn::Tensor d_eff_tot = ttnn::add(d_eff_loss_col, de_dot, std::nullopt, dram_mem());
            ttnn::Tensor one_m_eff = ttnn::add(ttnn::multiply(tk.effort, -1.0f, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem());
            // d_eff_loss is already 0 for ignored/pad rows; de_dot is 0 for pad rows [BT..BT_p) via cached BT mask
            ttnn::Tensor d_eff_logit = ttnn::multiply(ttnn::multiply(d_eff_tot, ttnn::multiply(tk.effort, one_m_eff, std::nullopt, dram_mem()), std::nullopt, dram_mem()), ctx->cached_bt_mask_col, std::nullopt, dram_mem());
            ttnn::Tensor d_eff_logit_bf = ttnn::typecast(d_eff_logit, tt_m::DataType::BFLOAT16, dram_mem());
            ttnn::Tensor eff_bf = ttnn::typecast(tk.effort, tt_m::DataType::BFLOAT16, dram_mem());

            ttnn::Tensor d_rlt_raw_bf16 = ttnn::multiply(di_rl, eff_bf, std::nullopt, dram_mem());
            // Accumulate d_eff_sum / d_w_e / d_w_pop / d_log_decay on-device -> ZERO per-tick pipeline flushes!
            ttnn::Tensor d_we_z = ttnn::sum(ttnn::multiply(tk.z_hat, d_eff_logit_bf, std::nullopt, dram_mem()), 0, true, dram_mem(), ccfg_hifi4);
            ttnn::Tensor d_we_v = ttnn::sum(ttnn::multiply(tk.r_ep, d_eff_logit_bf, std::nullopt, dram_mem()), 0, true, dram_mem(), ccfg_hifi4);
            ttnn::Tensor d_eff_sum_t = ttnn::sum(d_eff_logit, 0, true, dram_mem(), ccfg_hifi4);
            d_we_z_acc = (k == c.k_max - 1) ? d_we_z : ttnn::add(d_we_z_acc, d_we_z, std::nullopt, dram_mem());
            d_we_v_acc = (k == c.k_max - 1) ? d_we_v : ttnn::add(d_we_v_acc, d_we_v, std::nullopt, dram_mem());
            d_eff_sum_list.push_back(ttnn::to_layout(ttnn::reshape(d_eff_sum_t, tt_m::Shape({1u, 1u}), dram_mem()), tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem()));
            d_eff_sum_ks.push_back(k);

            ttnn::Tensor we_z_row_bf = ttnn::typecast(we_z_row_f32, tt_m::DataType::BFLOAT16, dram_mem());
            ttnn::Tensor we_v_row_bf = ttnn::typecast(we_v_row_f32, tt_m::DataType::BFLOAT16, dram_mem());
            ttnn::Tensor d_zhat = ttnn::add(di_z, ttnn::multiply(d_eff_logit_bf, we_z_row_bf, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor d_rep = ttnn::add(di_re, ttnn::multiply(d_eff_logit_bf, we_v_row_bf, std::nullopt, dram_mem()), std::nullopt, dram_mem());

            // 6. Sparse LTM backward overlapped with 7. Episodic tape backward!
            bt_pt(b_ode, t_bs); if (prof) t_bs = now_ms();
            const bool use_bwd_overlap = (ctx->ltm_mode != LtmMode::Device) && !prof &&
                                         (BT >= 64) && (get_pool().num_workers() > 0) &&
                                         (std::getenv("OSAI_QUARTZ_TT_NO_OVERLAP") == nullptr);
            ttnn::Tensor d_qlt_bf16;
            LtmBwdJob ltm_bwd_job;
            std::vector<bfloat16> drlt_bf_async, dqlt_bf_async;
            std::vector<float> scaled_buf_async;
            AsyncPoolGuard ltm_bwd_guard;

            if (use_bwd_overlap) {
                drlt_bf_async = download_bf16_2d_unpad(d_rlt_raw_bf16, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_v), ctx->d_v_p);
                dqlt_bf_async.assign(static_cast<size_t>(BT_p) * ctx->d_k_p, bfloat16(0.0f));
                fill_ltm_bwd_job(ltm_bwd_job, ctx, BT, tk.h_q_lt_bf16.data(), tk.h_ltm_slot.data(), tk.h_ltm_i.data(), tk.h_ltm_j.data(), tk.h_ltm_w.data(),
                                 drlt_bf_async.data(), dqlt_bf_async.data(), dk1_h_acc, dk2_h_acc, dvmem_h_acc, scaled_buf_async);
                ltm_bwd_job.n_participants = get_pool().num_workers();
                ltm_bwd_guard.pool = &get_pool();
                ltm_bwd_guard.active = get_pool().submit_workers_async(&ltm_bwd_job);
            } else if (ctx->ltm_mode == LtmMode::Device) {
                ltm_device_bwd(ctx, BT_p, tk, d_rlt_raw_bf16, d_qlt_bf16);
                bt_pt(b_ltm_x, t_bs);
                linear_bwd_accum(ctx, d_qlt_bf16, tk.z_hat, OQTT_PARAM_W_QLT, -1, d_zhat, true);
            } else {
                std::vector<bfloat16> drlt_bf = download_bf16_2d_unpad(d_rlt_raw_bf16, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_v), ctx->d_v_p);
                bt_pt(b_ltm_x, t_bs); if (prof) t_bs = now_ms();
                std::vector<bfloat16> dqlt_bf(static_cast<size_t>(BT_p) * ctx->d_k_p, bfloat16(0.0f));
                ltm_cpu_bwd_bf16(ctx, BT, tk.h_q_lt_bf16.data(), tk.h_ltm_slot.data(), tk.h_ltm_i.data(), tk.h_ltm_j.data(), tk.h_ltm_w.data(), drlt_bf.data(), dqlt_bf.data(), dk1_h_acc, dk2_h_acc, dvmem_h_acc);
                if (prof) { b_ltm_c += now_ms() - t_bs; t_bs = now_ms(); }
                d_qlt_bf16 = upload_bf16_vec_2d(ctx->device.get(), std::move(dqlt_bf), BT_p, ctx->d_k_p, tt_m::Layout::TILE);
                bt_pt(b_ltm_x, t_bs);
                linear_bwd_accum(ctx, d_qlt_bf16, tk.z_hat, OQTT_PARAM_W_QLT, -1, d_zhat, true);
            }
            if (prof) t_bs = now_ms();

            // 7. Episodic tape read backward (overlaps 100% with CPU LTM backward!)
            ttnn::Tensor q_ep_4d = to_bhtd(tk.q_ep, d_k_h, d_k_h_p);
            ttnn::Tensor dr_ep_4d = to_bhtd(d_rep, d_v_h, d_v_h_p);
            ttnn::Tensor p_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? tk.ep_probs : ttnn::typecast(tk.ep_probs, ep_dt, dram_mem());
            ttnn::Tensor dr_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? dr_ep_4d : ttnn::typecast(dr_ep_4d, ep_dt, dram_mem());

            // dV += P^T @ dR
            ttnn::Tensor dv_k = ttnn::matmul(p_ep_g, dr_ep_g, true, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg_ep);
            dv_ep_4d_acc = ttnn::add(dv_ep_4d_acc, dv_k, std::nullopt, dram_mem());

            // dP = dR @ V^T
            ttnn::Tensor dp_bf16 = ttnn::matmul(dr_ep_g, v_ep_g, false, true, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ep);

            // Softmax backward in BFLOAT16 (FP32 acc inside sum/matmul -> 2x less DRAM bandwidth!)
            ttnn::Tensor row_dot = ttnn::sum(ttnn::multiply(dp_bf16, tk.ep_probs, std::nullopt, dram_mem()), -1, true, dram_mem(), ccfg_hifi4);
            ttnn::Tensor d_logits_bf16 = ttnn::multiply(tk.ep_probs, ttnn::subtract(dp_bf16, row_dot, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            // Accumulate d_logits across ticks -> ONE multiply by dist_mask + ONE reduction after loop!
            d_ep_logits_acc = (k == c.k_max - 1) ? d_logits_bf16 : ttnn::add(d_ep_logits_acc, d_logits_bf16, std::nullopt, dram_mem());

            // dS_scaled = d_logits * inv_sqrt_dk
            ttnn::Tensor ds_scaled_bf16 = ttnn::multiply(d_logits_bf16, ep_scale, std::nullopt, dram_mem());
            ttnn::Tensor ds_g = (ep_dt == tt_m::DataType::BFLOAT16) ? ds_scaled_bf16 : ttnn::typecast(ds_scaled_bf16, ep_dt, dram_mem());
            ttnn::Tensor q_ep_g = (ep_dt == tt_m::DataType::BFLOAT16) ? q_ep_4d : ttnn::typecast(q_ep_4d, ep_dt, dram_mem());
            ttnn::Tensor dq_ep_4d = ttnn::matmul(ds_g, k_ep_g, false, false, dram_mem(), tt_m::DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ep);
            ttnn::Tensor dk_k = ttnn::matmul(ds_g, q_ep_g, true, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg_ep);
            dk_ep_4d_acc = ttnn::add(dk_ep_4d_acc, dk_k, std::nullopt, dram_mem());

            ttnn::Tensor d_qep_bf16 = from_bhtd(dq_ep_4d, d_k_h, d_k_h_p);
            linear_bwd_accum(ctx, d_qep_bf16, tk.z_hat, OQTT_PARAM_W_QEP, -1, d_zhat, true);

            if (use_bwd_overlap) {
                ltm_bwd_guard.wait();
                d_qlt_bf16 = upload_bf16_vec_2d(ctx->device.get(), std::move(dqlt_bf_async), BT_p, ctx->d_k_p, tt_m::Layout::TILE);
                linear_bwd_accum(ctx, d_qlt_bf16, tk.z_hat, OQTT_PARAM_W_QLT, -1, d_zhat, true);
            }

            // 8. RMSNorm z_in backward -> carry to tick k-1
            d_z_carry = rms_norm_bwd_accum(tk.z_in, tk.inv_rms_z, d_zhat, d_z_in_bf16, c.d_z);
            bt_pt(b_ep, t_bs);
        }
        if (prof) {
            std::fprintf(stderr, "[PROF-BWD] ticks_ce=%.1f ode+eff=%.1f ltm_xfer=%.1f ltm_cpu=%.1f ep+q=%.1f (total_so_far=%.1f ms)\n",
                         b_ce, b_ode, b_ltm_x, b_ltm_c, b_ep, now_ms() - t_bwd0);
        }
        double t_tail = prof ? now_ms() : 0.0;

        // Read back batched on-device accumulators (1 sync each instead of 30 per-tick syncs!)
        if (tensor_ready(d_w_pop_acc)) {
            std::vector<float> v = download_to_f32_vec(d_w_pop_acc);
            for (int d = 0; d < c.d_z; ++d) d_w_pop_h[d] += v[d];
        }
        if (tensor_ready(d_we_z_acc)) {
            std::vector<float> v = download_to_f32_vec(d_we_z_acc);
            for (int i = 0; i < c.d_z; ++i) d_w_e_h[i] += v[i];
        }
        if (tensor_ready(d_we_v_acc)) {
            std::vector<float> v = download_to_f32_vec(d_we_v_acc);
            for (int i = 0; i < c.d_v; ++i) d_w_e_h[c.d_z + i] += v[i];
        }
        if (!d_eff_sum_list.empty()) {
            ttnn::Tensor es_cat = (d_eff_sum_list.size() > 1u) ? ttnn::concat(d_eff_sum_list, 1, dram_mem()) : d_eff_sum_list[0];
            std::vector<float> es_h = es_cat.to_vector<float>();
            for (size_t idx = 0; idx < d_eff_sum_ks.size() && idx < es_h.size(); ++idx) {
                const float d_eff_sum = es_h[idx];
                const int k_idx = d_eff_sum_ks[idx];
                d_b_e_h += static_cast<double>(d_eff_sum);
                for (int i = 0; i < c.d_phase; ++i) {
                    d_w_e_h[c.d_z + c.d_v + i] += static_cast<double>(d_eff_sum) * clock_phase_val(i, c.d_phase, k_idx, c.k_max);
                }
            }
        }
        if (tensor_ready(d_ep_logits_acc)) {
            ttnn::Tensor ds_dist = ttnn::multiply(ttnn::typecast(d_ep_logits_acc, tt_m::DataType::FLOAT32, dram_mem()), ctx->ep_dist_mask_f32, std::nullopt, dram_mem());
            ttnn::Tensor ds_h_sum = ttnn::sum(ds_dist, ttsl::SmallVector<int>{0, 2, 3}, false, dram_mem(), ccfg_hifi4);
            std::vector<float> ds_hh = download_to_f32_vec(ds_h_sum);
            for (int h = 0; h < c.h_ep; ++h) {
                d_log_decay_h[h] += static_cast<double>(ds_hh[h]) * std::exp(static_cast<double>(log_decay_vals[h]));
            }
        }

        // Accumulate host-side tiny scalar/1D grads + hybrid LTM grads into device FP32 grads
        auto add_host_grad = [&](int pid, const double* d_src, size_t n) {
            ParamTensor& p = ctx->params[pid];
            std::vector<float> cur = download_f32_2d_unpad(p.grad, static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.cols_pad));
            for (size_t i = 0; i < n; ++i) cur[i] += static_cast<float>(d_src[i]);
            p.grad = upload_f32_2d(ctx->device.get(), cur.data(), static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.rows_pad), static_cast<uint32_t>(p.cols_pad));
        };
        add_host_grad(OQTT_PARAM_W_POP, d_w_pop_h.data(), static_cast<size_t>(c.d_z));
        add_host_grad(OQTT_PARAM_LOG_GAMMA, &d_log_gamma_h, 1u);
        add_host_grad(OQTT_PARAM_B_POP, &d_b_pop_h, 1u);
        add_host_grad(OQTT_PARAM_W_E, d_w_e_h.data(), static_cast<size_t>(ctx->d_eff_in));
        add_host_grad(OQTT_PARAM_B_E, &d_b_e_h, 1u);
        add_host_grad(OQTT_PARAM_LOG_DECAY, d_log_decay_h.data(), static_cast<size_t>(c.h_ep));

        if (ctx->ltm_mode != LtmMode::Device) {
            auto add_host_f32_grad = [&](int pid, const std::vector<float>& d_src) {
                ParamTensor& p = ctx->params[pid];
                ttnn::Tensor dg = upload_f32_2d(ctx->device.get(), d_src.data(), static_cast<uint32_t>(p.rows), static_cast<uint32_t>(p.log_cols), static_cast<uint32_t>(p.rows_pad), static_cast<uint32_t>(p.cols_pad));
                p.grad = ttnn::add(p.grad, dg, std::nullopt, dram_mem());
            };
            add_host_f32_grad(OQTT_PARAM_LTM_K1, dk1_h_acc);
            add_host_f32_grad(OQTT_PARAM_LTM_K2, dk2_h_acc);
            add_host_f32_grad(OQTT_PARAM_LTM_VMEM, dvmem_h_acc);
        }

        // Backpropagate frozen tape dK, dV + frontier seed d_z0 into EchoBinder once!
        ttnn::Tensor d_tape_k_bf16 = ttnn::typecast(from_bhtd(dk_ep_4d_acc, d_k_h, d_k_h_p), tt_m::DataType::BFLOAT16, dram_mem());
        ttnn::Tensor d_tape_v_bf16 = ttnn::typecast(from_bhtd(dv_ep_4d_acc, d_v_h, d_v_h_p), tt_m::DataType::BFLOAT16, dram_mem());
        ttnn::Tensor d_u;
        linear_bwd_accum(ctx, d_tape_k_bf16, ctx->act_u, OQTT_PARAM_W_K, -1, d_u, false);
        linear_bwd_accum(ctx, d_tape_v_bf16, ctx->act_u, OQTT_PARAM_W_V, -1, d_u, true);
        linear_bwd_accum(ctx, d_z_carry, ctx->act_u, OQTT_PARAM_W_SEED, -1, d_u, true);

        // tanh backward: d_u_pre = d_u * (1 - u^2)
        ttnn::Tensor u_f = ttnn::typecast(ctx->act_u, tt_m::DataType::FLOAT32, dram_mem());
        ttnn::Tensor one_m_u2 = ttnn::add(ttnn::multiply(ttnn::square(u_f, dram_mem()), -1.0f, std::nullopt, dram_mem()), 1.0f, std::nullopt, dram_mem());
        ttnn::Tensor d_u_pre = ttnn::typecast(ttnn::multiply(ttnn::typecast(d_u, tt_m::DataType::FLOAT32, dram_mem()), one_m_u2, std::nullopt, dram_mem()), tt_m::DataType::BFLOAT16, dram_mem());

        ttnn::Tensor d_bind_in;
        linear_bwd_accum(ctx, d_u_pre, ctx->act_bind_in, OQTT_PARAM_W_BIND, OQTT_PARAM_B_BIND, d_bind_in, false);

        ttnn::Tensor d_e_direct = slice_2d(d_bind_in, 0u, 0u, BT_p, static_cast<uint32_t>(c.d_mem));
        ttnn::Tensor d_c = slice_2d(d_bind_in, 0u, static_cast<uint32_t>(c.d_mem), BT_p, static_cast<uint32_t>(2 * c.d_mem));
        if (ctx->d_mem_p != static_cast<uint32_t>(c.d_mem)) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pd = {{0u, 0u}, {0u, ctx->d_mem_p - static_cast<uint32_t>(c.d_mem)}};
            d_e_direct = ttnn::pad(d_e_direct, pd, 0.0f, true, dram_mem());
            d_c = ttnn::pad(d_c, pd, 0.0f, true, dram_mem());
        }

        ttnn::Tensor d_e_tot_f32 = ttnn::typecast(d_e_direct, tt_m::DataType::FLOAT32, dram_mem());
        const int ns = c.n_scales;
        const auto& smix = ctx->params[OQTT_PARAM_SCALE_MIX].host_f32;
        const auto& ll = ctx->params[OQTT_PARAM_LOGIT_LAMBDA].host_f32;

        if (T <= 1024) {
            // Exact analytical matrix EchoBinder backward on Tensix!
            ttnn::Tensor e_btd, dc_btd;
            if (static_cast<uint32_t>(BT) == B_u * T_u && T_u == T_p) {
                e_btd = ttnn::reshape(slice_2d(ctx->act_e, 0u, 0u, B_u * T_u, ctx->d_mem_p), tt_m::Shape({1u, B_u, T_p, ctx->d_mem_p}), dram_mem());
                dc_btd = ttnn::reshape(slice_2d(d_c, 0u, 0u, B_u * T_u, ctx->d_mem_p), tt_m::Shape({1u, B_u, T_p, ctx->d_mem_p}), dram_mem());
            } else {
                std::vector<ttnn::Tensor> eb_l, dcb_l;
                for (uint32_t b = 0; b < B_u; ++b) {
                    ttnn::Tensor eb = slice_2d(ctx->act_e, b * T_u, 0u, (b + 1u) * T_u, ctx->d_mem_p);
                    ttnn::Tensor dcb = slice_2d(d_c, b * T_u, 0u, (b + 1u) * T_u, ctx->d_mem_p);
                    if (T_p != T_u) {
                        ttsl::SmallVector<std::array<uint32_t, 2>> pt = {{0u, T_p - T_u}, {0u, 0u}};
                        eb = ttnn::pad(eb, pt, 0.0f, true, dram_mem());
                        dcb = ttnn::pad(dcb, pt, 0.0f, true, dram_mem());
                    }
                    eb_l.push_back(ttnn::reshape(eb, tt_m::Shape({1u, 1u, T_p, ctx->d_mem_p}), dram_mem()));
                    dcb_l.push_back(ttnn::reshape(dcb, tt_m::Shape({1u, 1u, T_p, ctx->d_mem_p}), dram_mem()));
                }
                e_btd = (B_u > 1u) ? ttnn::concat(eb_l, 1, dram_mem()) : eb_l[0];
                dc_btd = (B_u > 1u) ? ttnn::concat(dcb_l, 1, dram_mem()) : dcb_l[0];
            }

            ttnn::Tensor dc_btd_f32 = ttnn::typecast(dc_btd, tt_m::DataType::FLOAT32, dram_mem());
            std::vector<float> d_smix_h(static_cast<size_t>(ns) * c.d_mem, 0.0f);
            std::vector<double> d_ll_h(static_cast<size_t>(ns), 0.0);
            ttnn::Tensor d_e_echo_4d = zeros_tile(ctx->device.get(), tt_m::Shape({1u, B_u, T_p, ctx->d_mem_p}), tt_m::DataType::FLOAT32);
            std::vector<ttnn::Tensor> dm_s_list;
            std::vector<ttnn::Tensor> dlam_list;
            dm_s_list.reserve(static_cast<size_t>(ns));
            dlam_list.reserve(static_cast<size_t>(ns));

            for (int s = 0; s < ns; ++s) {
                ttnn::Tensor Ss_f32 = ttnn::typecast(ctx->act_s_all[s], tt_m::DataType::FLOAT32, dram_mem());
                // d_scale_mix[s, :] = sum_{b, t} dc * S_s (batched readback after loop!)
                ttnn::Tensor dm_s = ttnn::sum(ttnn::multiply(dc_btd_f32, Ss_f32, std::nullopt, dram_mem()), ttsl::SmallVector<int>{0, 1, 2}, false, dram_mem(), ccfg_hifi4);
                dm_s_list.push_back(ttnn::to_layout(ttnn::reshape(dm_s, tt_m::Shape({1u, ctx->d_mem_p}), dram_mem()), tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem()));

                // dS_s = dc * mix[s, :] (using cached FP32 tensor!)
                ttnn::Tensor dS_f32 = ttnn::multiply(dc_btd_f32, ctx->cached_smix_f32[s], std::nullopt, dram_mem());
                ttnn::Tensor dS_bf16 = ttnn::typecast(dS_f32, tt_m::DataType::BFLOAT16, dram_mem());

                // dE += M_s^T @ dS_s
                ttnn::Tensor Ms = ttnn::reshape(ctx->echo_M[s], tt_m::Shape({1u, 1u, T_p, T_p}), dram_mem());
                ttnn::Tensor de_s = ttnn::matmul(Ms, dS_bf16, true, false, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg_hifi4);
                d_e_echo_4d = ttnn::add(d_e_echo_4d, de_s, std::nullopt, dram_mem());

                // dM_s = sum_b (dS_s @ E^T), d_lam_s = sum_{t,j} dM_s * (dM_s/dlam_s)
                ttnn::Tensor dM_all = ttnn::matmul(dS_bf16, e_btd, false, true, dram_mem(), tt_m::DataType::FLOAT32, std::nullopt, std::nullopt, ccfg_hifi4);
                ttnn::Tensor dM_sum = ttnn::sum(dM_all, ttsl::SmallVector<int>{0, 1}, false, dram_mem(), ccfg_hifi4); // [T_p, T_p]
                ttnn::Tensor dlam_t = ttnn::sum(ttnn::multiply(dM_sum, ctx->echo_dM[s], std::nullopt, dram_mem()), ttsl::SmallVector<int>{0, 1}, false, dram_mem(), ccfg_hifi4);
                dlam_list.push_back(ttnn::to_layout(ttnn::reshape(dlam_t, tt_m::Shape({1u, 1u}), dram_mem()), tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem()));
            }
            ttnn::Tensor dm_cat = (dm_s_list.size() > 1u) ? ttnn::concat(dm_s_list, 0, dram_mem()) : dm_s_list[0];
            std::vector<float> dm_all_h = dm_cat.to_vector<float>();
            for (int s = 0; s < ns; ++s) {
                for (int d = 0; d < c.d_mem; ++d) {
                    d_smix_h[static_cast<size_t>(s) * c.d_mem + d] = dm_all_h[static_cast<size_t>(s) * ctx->d_mem_p + d];
                }
            }
            ttnn::Tensor dlam_cat = (dlam_list.size() > 1u) ? ttnn::concat(dlam_list, 1, dram_mem()) : dlam_list[0];
            std::vector<float> dlam_all_h = dlam_cat.to_vector<float>();
            for (int s = 0; s < ns; ++s) {
                const double lam = sigmoid_f64(static_cast<double>(ll[s]));
                d_ll_h[s] = static_cast<double>(dlam_all_h[s]) * lam * (1.0 - lam);
            }

            // Accumulate d_scale_mix & d_logit_lambda
            ParamTensor& p_smix = ctx->params[OQTT_PARAM_SCALE_MIX];
            std::vector<float> cur_sm = download_f32_2d_unpad(p_smix.grad, static_cast<uint32_t>(ns), static_cast<uint32_t>(c.d_mem), static_cast<uint32_t>(p_smix.cols_pad));
            for (size_t i = 0; i < cur_sm.size(); ++i) cur_sm[i] += d_smix_h[i];
            p_smix.grad = upload_f32_2d(ctx->device.get(), cur_sm.data(), static_cast<uint32_t>(ns), static_cast<uint32_t>(c.d_mem), static_cast<uint32_t>(p_smix.rows_pad), static_cast<uint32_t>(p_smix.cols_pad));
            add_host_grad(OQTT_PARAM_LOGIT_LAMBDA, d_ll_h.data(), static_cast<size_t>(ns));

            // Flatten d_e_echo_4d [1, B, T_p, d_mem_p] -> [BT_p, d_mem_p]
            ttnn::Tensor d_e_echo_2d;
            if (static_cast<uint32_t>(BT) == B_u * T_u && T_u == T_p && BT_p == B_u * T_u) {
                d_e_echo_2d = ttnn::reshape(d_e_echo_4d, tt_m::Shape({BT_p, ctx->d_mem_p}), dram_mem());
            } else {
                std::vector<ttnn::Tensor> db_l;
                for (uint32_t b = 0; b < B_u; ++b) {
                    db_l.push_back(ttnn::reshape(slice_4d(d_e_echo_4d, 0u, b, 0u, 0u, 1u, b + 1u, T_u, ctx->d_mem_p), tt_m::Shape({T_u, ctx->d_mem_p}), dram_mem()));
                }
                d_e_echo_2d = (B_u > 1u) ? ttnn::concat(db_l, 0, dram_mem()) : db_l[0];
                if (BT_p != static_cast<uint32_t>(BT)) {
                    ttsl::SmallVector<std::array<uint32_t, 2>> pb = {{0u, BT_p - static_cast<uint32_t>(BT)}, {0u, 0u}};
                    d_e_echo_2d = ttnn::pad(d_e_echo_2d, pb, 0.0f, true, dram_mem());
                }
            }
            d_e_tot_f32 = ttnn::add(d_e_tot_f32, d_e_echo_2d, std::nullopt, dram_mem());
        } else {
            // Host fallback for very long T > 1024
            std::vector<float> e_h = download_f32_2d_unpad(ctx->act_e, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_mem), ctx->d_mem_p);
            std::vector<float> dc_h = download_f32_2d_unpad(d_c, static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_mem), ctx->d_mem_p);
            std::vector<float> de_h(static_cast<size_t>(BT) * c.d_mem, 0.0f);
            std::vector<float> d_smix_h(static_cast<size_t>(ns) * c.d_mem, 0.0f);
            std::vector<double> d_ll_h(static_cast<size_t>(ns), 0.0);
            for (int b = 0; b < B; ++b) {
                for (int d = 0; d < c.d_mem; ++d) {
                    std::vector<float> st_all(static_cast<size_t>(T) * ns, 0.0f);
                    for (int s = 0; s < ns; ++s) {
                        const float lam = sigmoid_f32(ll[s]);
                        float st = 0.0f;
                        for (int t = 0; t < T; ++t) {
                            const size_t bt = static_cast<size_t>(b) * T + t;
                            st = lam * st + (1.0f - lam) * e_h[bt * c.d_mem + d];
                            st_all[static_cast<size_t>(t) * ns + s] = st;
                        }
                        const float one_m = 1.0f - lam;
                        const float mix = smix[static_cast<size_t>(s) * c.d_mem + d];
                        float ds_carry = 0.0f, d_lam = 0.0f, d_mix = 0.0f;
                        for (int t = T - 1; t >= 0; --t) {
                            const size_t bt = static_cast<size_t>(b) * T + t;
                            const float et = e_h[bt * c.d_mem + d];
                            const float dc_t = dc_h[bt * c.d_mem + d];
                            const float sv = st_all[static_cast<size_t>(t) * ns + s];
                            const float sp = (t > 0) ? st_all[static_cast<size_t>(t - 1) * ns + s] : 0.0f;
                            d_mix += dc_t * sv;
                            const float ds_tot = ds_carry + dc_t * mix;
                            d_lam += ds_tot * (sp - et);
                            de_h[bt * c.d_mem + d] += ds_tot * one_m;
                            ds_carry = ds_tot * lam;
                        }
                        d_smix_h[static_cast<size_t>(s) * c.d_mem + d] += d_mix;
                        d_ll_h[s] += static_cast<double>(d_lam) * lam * one_m;
                    }
                }
            }
            ParamTensor& p_smix = ctx->params[OQTT_PARAM_SCALE_MIX];
            std::vector<float> cur_sm = download_f32_2d_unpad(p_smix.grad, static_cast<uint32_t>(ns), static_cast<uint32_t>(c.d_mem), static_cast<uint32_t>(p_smix.cols_pad));
            for (size_t i = 0; i < cur_sm.size(); ++i) cur_sm[i] += d_smix_h[i];
            p_smix.grad = upload_f32_2d(ctx->device.get(), cur_sm.data(), static_cast<uint32_t>(ns), static_cast<uint32_t>(c.d_mem), static_cast<uint32_t>(p_smix.rows_pad), static_cast<uint32_t>(p_smix.cols_pad));
            add_host_grad(OQTT_PARAM_LOGIT_LAMBDA, d_ll_h.data(), static_cast<size_t>(ns));
            d_e_tot_f32 = ttnn::add(d_e_tot_f32, upload_f32_2d(ctx->device.get(), de_h.data(), static_cast<uint32_t>(BT), static_cast<uint32_t>(c.d_mem), BT_p, ctx->d_mem_p), std::nullopt, dram_mem());
        }

        // Mask padded BT rows before embedding_bw
        d_e_tot_f32 = mask_bt_rows(d_e_tot_f32, static_cast<uint32_t>(BT), BT_p, ctx->d_mem_p);
        ttnn::Tensor d_e_bf16 = ttnn::typecast(d_e_tot_f32, tt_m::DataType::BFLOAT16, dram_mem());
        ttnn::Tensor dy_4d = ttnn::reshape(d_e_bf16, tt_m::Shape({1u, 1u, BT_p, ctx->d_mem_p}), dram_mem());
        ttnn::Tensor w_dummy = ttnn::empty(
            tt_m::Shape({1u, 1u, static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p}),
            tt_m::DataType::BFLOAT16, tt_m::Layout::TILE, ctx->device.get(), dram_mem()
        );
        ttnn::Tensor demb_4d = ttnn::typecast(
            ttnn::embedding_bw(ctx->d_inputs_u32_4d, w_dummy, dy_4d, tt_m::DataType::BFLOAT16, dram_mem()),
            tt_m::DataType::FLOAT32, dram_mem()
        );
        ttnn::Tensor demb_2d = ttnn::reshape(demb_4d, tt_m::Shape({static_cast<uint32_t>(c.vocab_size), ctx->d_mem_p}), dram_mem());
        if (static_cast<uint32_t>(ctx->params[OQTT_PARAM_EMBED].rows_pad) != static_cast<uint32_t>(c.vocab_size)) {
            ttsl::SmallVector<std::array<uint32_t, 2>> pr = {{0u, static_cast<uint32_t>(ctx->params[OQTT_PARAM_EMBED].rows_pad) - static_cast<uint32_t>(c.vocab_size)}, {0u, 0u}};
            demb_2d = ttnn::pad(demb_2d, pr, 0.0f, true, dram_mem());
        }
        ctx->params[OQTT_PARAM_EMBED].grad = ttnn::add(ctx->params[OQTT_PARAM_EMBED].grad, demb_2d, std::nullopt, dram_mem());
        if (prof) {
            tt_d::Finish(ctx->device->mesh_command_queue());
            std::fprintf(stderr, "[PROF-BWD] tail_echo_emb=%.1f ms | BWD_TOTAL=%.1f ms\n", now_ms() - t_tail, now_ms() - t_bwd0);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_backward", e.what());
        return -10;
    } catch (...) {
        set_error("osai_quartz_tt_backward", "unknown exception");
        return -11;
    }
}

int osai_quartz_tt_adamw_step(
    OsaiQuartzTtCtx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm
) {
    clear_error();
    if (!ctx || !ctx->device) return -1;
    try {
        ctx->step_count += 1;
        const double t_d = static_cast<double>(ctx->step_count);
        const float inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), t_d)));
        const float inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), t_d)));
        const auto ccfg = make_hifi4_fp32_cfg();

        // 1. Global FP64 L2 gradient norm across all allocated params (single batched sync!)
        double sq_sum = 0.0;
        std::vector<ttnn::Tensor> norm_terms;
        norm_terms.reserve(OQTT_PARAM_COUNT);
        for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
            ParamTensor& p = ctx->params[i];
            if (!p.allocated) continue;
            ttnn::Tensor g_sq = ttnn::sum(ttnn::square(p.grad, dram_mem()), ttsl::SmallVector<int>{0, 1}, true, dram_mem(), ccfg);
            norm_terms.push_back(ttnn::to_layout(ttnn::reshape(g_sq, tt_m::Shape({1u, 1u}), dram_mem()), tt_m::Layout::ROW_MAJOR, tt_m::DataType::FLOAT32, dram_mem()));
        }
        if (!norm_terms.empty()) {
            ttnn::Tensor norm_cat = (norm_terms.size() > 1u) ? ttnn::concat(norm_terms, 1, dram_mem()) : norm_terms[0];
            std::vector<float> sv = norm_cat.to_vector<float>();
            for (size_t j = 0; j < norm_terms.size() && j < sv.size(); ++j) {
                sq_sum += static_cast<double>(sv[j]);
            }
        }
        const double gnorm = std::sqrt(sq_sum >= 0.0 ? sq_sum : 0.0);
        ctx->last_grad_norm = static_cast<float>(gnorm);
        ctx->last_metrics.grad_norm = ctx->last_grad_norm;
        const float clip = (max_grad_norm > 0.0f && gnorm > static_cast<double>(max_grad_norm))
                               ? static_cast<float>(static_cast<double>(max_grad_norm) / gnorm)
                               : 1.0f;

        // 2. Decoupled FP32-master AdamW update on device + working weight sync
        for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
            ParamTensor& p = ctx->params[i];
            if (!p.allocated) continue;
            const float wd = p.apply_wd ? weight_decay : 0.0f;
            ttnn::Tensor g = (clip == 1.0f) ? p.grad : ttnn::multiply(p.grad, clip, std::nullopt, dram_mem());
            p.m = ttnn::add(ttnn::multiply(p.m, beta1, std::nullopt, dram_mem()), ttnn::multiply(g, 1.0f - beta1, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            p.v = ttnn::add(ttnn::multiply(p.v, beta2, std::nullopt, dram_mem()), ttnn::multiply(ttnn::square(g, dram_mem()), 1.0f - beta2, std::nullopt, dram_mem()), std::nullopt, dram_mem());
            ttnn::Tensor m_hat = ttnn::multiply(p.m, inv_bc1, std::nullopt, dram_mem());
            ttnn::Tensor v_hat = ttnn::multiply(p.v, inv_bc2, std::nullopt, dram_mem());
            ttnn::Tensor denom = ttnn::add(ttnn::sqrt(v_hat, false, dram_mem()), eps, std::nullopt, dram_mem());
            ttnn::Tensor step_t = ttnn::multiply(ttnn::divide(m_hat, denom, std::nullopt, dram_mem()), lr, std::nullopt, dram_mem());
            ttnn::Tensor w_dec = (wd != 0.0f) ? ttnn::multiply(p.f32, 1.0f - lr * wd, std::nullopt, dram_mem()) : p.f32;
            p.f32 = ttnn::subtract(w_dec, step_t, std::nullopt, dram_mem());

            sync_param_working_copy(ctx, i);
            if (p.is_scalar_or_small) {
                refresh_host_shadow_if_needed(ctx, i);
            }
        }
        ctx->echo_mats_dirty = true;
        ctx->ep_mask_dirty = true;
        ctx->ltm_views_dirty = true;
        ctx->host_params_dirty = true;
        ctx->small_cache_dirty = true;
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_adamw_step", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_adamw_step", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_infer_reset(OsaiQuartzTtCtx* ctx) {
    clear_error();
    if (!ctx) return -1;
    try {
        ctx->infer_len = 0;
        std::fill(ctx->inf_echo_state.begin(), ctx->inf_echo_state.end(), 0.0f);
        std::fill(ctx->inf_tape_k.begin(), ctx->inf_tape_k.end(), 0.0f);
        std::fill(ctx->inf_tape_v.begin(), ctx->inf_tape_v.end(), 0.0f);
        ctx->inf_z_cur = zeros_tile(ctx->device.get(), tt_m::Shape({32u, ctx->d_z_p}), tt_m::DataType::BFLOAT16);
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_infer_reset", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_infer_reset", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_infer_step(
    OsaiQuartzTtCtx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzTtPopResult* out_res,
    float* host_out_logits
) {
    clear_error();
    if (!ctx || !out_res || max_infer_ticks <= 0) return -1;
    try {
        int t = 0;
        int rc = infer_encode_token(ctx, token_in, &t);
        if (rc != 0) return rc;

        float survival = 1.0f;
        float effort_sum = 0.0f;
        float last_settle = 0.0f;
        float last_hazard = 0.0f;
        int ticks_used = 0;

        for (int k = 0; k < max_infer_ticks; ++k) {
            float ef = 0.0f, st = 0.0f, hz = 0.0f;
            infer_one_tick(ctx, k, t, &ef, &st, &hz, nullptr);
            effort_sum += ef;
            last_settle = st;
            last_hazard = hz;
            survival *= (1.0f - hz);
            ticks_used = k + 1;
            if (1.0f - survival >= ctx->cfg.pop_threshold) break;
        }
        uint32_t best_tok = 0u;
        infer_readout(ctx, host_out_logits, &best_tok);
        out_res->token = best_tok;
        out_res->ticks_used = ticks_used;
        out_res->mean_effort = effort_sum / static_cast<float>(ticks_used);
        out_res->final_settle = last_settle;
        out_res->final_hazard = last_hazard;
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_infer_step", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_infer_step", "unknown exception");
        return -3;
    }
}

int osai_quartz_tt_infer_step_trace(
    OsaiQuartzTtCtx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,
    float* host_effort,
    float* host_settle,
    float* host_hazard,
    float* host_logits
) {
    clear_error();
    if (!ctx || n_ticks <= 0) return -1;
    try {
        int t = 0;
        int rc = infer_encode_token(ctx, token_in, &t);
        if (rc != 0) return rc;

        const OsaiQuartzTtConfig& c = ctx->cfg;
        std::vector<float> z_tmp;
        for (int k = 0; k < n_ticks; ++k) {
            float ef = 0.0f, st = 0.0f, hz = 0.0f;
            infer_one_tick(ctx, k, t, &ef, &st, &hz, host_z_next ? &z_tmp : nullptr);
            if (host_effort) host_effort[k] = ef;
            if (host_settle) host_settle[k] = st;
            if (host_hazard) host_hazard[k] = hz;
            if (host_z_next) {
                std::memcpy(host_z_next + static_cast<size_t>(k) * c.d_z, z_tmp.data(), static_cast<size_t>(c.d_z) * sizeof(float));
            }
            if (host_logits) {
                uint32_t dummy = 0u;
                infer_readout(ctx, host_logits + static_cast<size_t>(k) * c.vocab_size, &dummy);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_error("osai_quartz_tt_infer_step_trace", e.what());
        return -2;
    } catch (...) {
        set_error("osai_quartz_tt_infer_step_trace", "unknown exception");
        return -3;
    }
}

}  // extern "C"
