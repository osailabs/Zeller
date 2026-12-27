#include "osai_dist.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>
#endif

namespace {

/* ---------------------------------------------------------------------------
 * Lock-Free Atomic Flag Spinlock (zero std::mutex / std::lock_guard)
 * --------------------------------------------------------------------------- */
struct AtomicFlagGuard {
    std::atomic_flag& flag;
    explicit AtomicFlagGuard(std::atomic_flag& f) : flag(f) {
        while (flag.test_and_set(std::memory_order_acquire)) {
#if defined(_WIN32)
            YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }
    ~AtomicFlagGuard() {
        flag.clear(std::memory_order_release);
    }
    AtomicFlagGuard(const AtomicFlagGuard&) = delete;
    AtomicFlagGuard& operator=(const AtomicFlagGuard&) = delete;
};

constexpr int kMaxCachedDevices = 64;
constexpr int kScaleBlockThreads = 256;
constexpr size_t kScaleMaxGridBlocks = (1u << 24); /* Single-wave up to 64 GB, grid-stride safe beyond */

/* ---------------------------------------------------------------------------
 * Dynamic Library Loader Helper (Linux dlopen/dlsym, Windows LoadLibraryA)
 * --------------------------------------------------------------------------- */
#if defined(_WIN32)
using DynLibHandle = HMODULE;
inline DynLibHandle dyn_open(const char* name) {
    return LoadLibraryA(name);
}
template <typename FnPtr>
inline bool dyn_sym(DynLibHandle lib, const char* name, FnPtr* out) {
    FARPROC raw = GetProcAddress(lib, name);
    if (!raw) {
        *out = nullptr;
        return false;
    }
    std::memcpy(out, &raw, sizeof(FnPtr));
    return true;
}
#else
using DynLibHandle = void*;
inline DynLibHandle dyn_open(const char* name) {
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
}
template <typename FnPtr>
inline bool dyn_sym(DynLibHandle lib, const char* name, FnPtr* out) {
    void* raw = dlsym(lib, name);
    if (!raw) {
        *out = nullptr;
        return false;
    }
    std::memcpy(out, &raw, sizeof(FnPtr));
    return true;
}
#endif

/* ---------------------------------------------------------------------------
 * Local NCCL 2.x C ABI (zero #include <nccl.h>, zero link dependency)
 * --------------------------------------------------------------------------- */
struct ncclComm;
using ncclComm_t = ncclComm*;
using ncclResult_t = int;

constexpr ncclResult_t kNcclSuccess = 0;

struct ncclUniqueId {
    char internal[128];
};
static_assert(sizeof(ncclUniqueId) == 128, "ncclUniqueId must be 128 bytes");

enum ncclDataType_t {
    ncclInt8 = 0,
    ncclUint8 = 1,
    ncclInt32 = 2,
    ncclUint32 = 3,
    ncclInt64 = 4,
    ncclUint64 = 5,
    ncclFloat16 = 6,
    ncclFloat32 = 7,
    ncclFloat64 = 8,
    ncclBfloat16 = 9
};

enum ncclRedOp_t {
    ncclSum = 0,
    ncclProd = 1,
    ncclMax = 2,
    ncclMin = 3,
    ncclAvg = 4
};

struct NcclTable {
    DynLibHandle handle;
    bool supports_avg;
    ncclResult_t (*get_version)(int* version);
    const char* (*get_error_string)(ncclResult_t result);
    ncclResult_t (*get_unique_id)(ncclUniqueId* unique_id);
    ncclResult_t (*comm_init_rank)(ncclComm_t* comm, int nranks, ncclUniqueId comm_id, int rank);
    ncclResult_t (*comm_destroy)(ncclComm_t comm);
    ncclResult_t (*all_reduce)(
        const void* sendbuff,
        void* recvbuff,
        size_t count,
        ncclDataType_t datatype,
        ncclRedOp_t op,
        ncclComm_t comm,
        cudaStream_t stream
    );
    ncclResult_t (*broadcast)(
        const void* sendbuff,
        void* recvbuff,
        size_t count,
        ncclDataType_t datatype,
        int root,
        ncclComm_t comm,
        cudaStream_t stream
    );
    ncclResult_t (*all_gather)(
        const void* sendbuff,
        void* recvbuff,
        size_t sendcount,
        ncclDataType_t datatype,
        ncclComm_t comm,
        cudaStream_t stream
    );
    ncclResult_t (*reduce_scatter)(
        const void* sendbuff,
        void* recvbuff,
        size_t recvcount,
        ncclDataType_t datatype,
        ncclRedOp_t op,
        ncclComm_t comm,
        cudaStream_t stream
    );
    ncclResult_t (*group_start)(void);
    ncclResult_t (*group_end)(void);
};

#if !defined(_WIN32)
std::atomic_flag g_nccl_lock = ATOMIC_FLAG_INIT;
std::atomic<int> g_nccl_state{0}; /* 0=uninit, 1=ready, -1=unavailable */
#endif
NcclTable g_nccl{};

#if !defined(_WIN32)
inline const char* nccl_err_str(ncclResult_t rc) {
    if (g_nccl.get_error_string) {
        const char* s = g_nccl.get_error_string(rc);
        if (s) return s;
    }
    return "unknown NCCL error";
}

inline bool ensure_nccl_loaded() {
    const int fast = g_nccl_state.load(std::memory_order_acquire);
    if (fast == 1) return true;
    if (fast < 0) return false;

    AtomicFlagGuard guard(g_nccl_lock);
    const int state = g_nccl_state.load(std::memory_order_relaxed);
    if (state == 1) return true;
    if (state < 0) return false;

    DynLibHandle lib = dyn_open("libnccl.so.2");
    if (!lib) {
        lib = dyn_open("libnccl.so");
    }
    if (!lib) {
        std::fprintf(stderr, "[osai_dist] dlopen(libnccl.so.2 / libnccl.so) failed: %s\n", dlerror());
        g_nccl_state.store(-1, std::memory_order_release);
        return false;
    }

    NcclTable t{};
    t.handle = lib;
    (void)dyn_sym(lib, "ncclGetVersion", &t.get_version);
    (void)dyn_sym(lib, "ncclGetErrorString", &t.get_error_string);

    const bool ok =
        dyn_sym(lib, "ncclGetUniqueId", &t.get_unique_id) &&
        dyn_sym(lib, "ncclCommInitRank", &t.comm_init_rank) &&
        dyn_sym(lib, "ncclCommDestroy", &t.comm_destroy) &&
        dyn_sym(lib, "ncclAllReduce", &t.all_reduce) &&
        dyn_sym(lib, "ncclBroadcast", &t.broadcast) &&
        dyn_sym(lib, "ncclAllGather", &t.all_gather) &&
        dyn_sym(lib, "ncclReduceScatter", &t.reduce_scatter) &&
        dyn_sym(lib, "ncclGroupStart", &t.group_start) &&
        dyn_sym(lib, "ncclGroupEnd", &t.group_end);

    if (!ok) {
        std::fprintf(stderr, "[osai_dist] Failed to resolve required NCCL 2.x symbols\n");
        g_nccl_state.store(-1, std::memory_order_release);
        return false;
    }

    int ver = 0;
    if (t.get_version && t.get_version(&ver) == kNcclSuccess && ver >= 21000) {
        t.supports_avg = true;
    } else {
        t.supports_avg = false;
    }

    g_nccl = t;
    g_nccl_state.store(1, std::memory_order_release);
    return true;
}

/* ---------------------------------------------------------------------------
 * Rendezvous File Coordination (atomic .tmp + rename, 30s poll on ranks 1..N)
 * --------------------------------------------------------------------------- */
inline bool write_all_fd(int fd, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < bytes) {
        const ssize_t n = write(fd, p + written, bytes - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        written += static_cast<size_t>(n);
    }
    return true;
}

inline bool read_all_fd(int fd, void* data, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t total = 0;
    while (total < bytes) {
        const ssize_t n = read(fd, p + total, bytes - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        total += static_cast<size_t>(n);
    }
    return true;
}

inline uint64_t monotonic_ns() {
    struct timespec ts{};
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

inline bool rendezvous_exchange_uid(int rank, const char* path, ncclUniqueId* uid_out) {
    if (!path || path[0] == '\0' || !uid_out) return false;

    if (rank == 0) {
        const ncclResult_t rc = g_nccl.get_unique_id(uid_out);
        if (rc != kNcclSuccess) {
            std::fprintf(stderr, "[osai_dist] ncclGetUniqueId failed: %s (%d)\n", nccl_err_str(rc), rc);
            return false;
        }

        char tmp_path[4096];
        const int n = std::snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(tmp_path)) {
            std::fprintf(stderr, "[osai_dist] rendezvous path too long: %s\n", path);
            return false;
        }
        const int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            std::fprintf(stderr, "[osai_dist] open(%s) failed: %s\n", tmp_path, std::strerror(errno));
            return false;
        }

        const bool wrote = write_all_fd(fd, uid_out->internal, sizeof(uid_out->internal));
        const int sync_rc = wrote ? fsync(fd) : -1;
        const int close_rc = close(fd);
        if (!wrote || sync_rc != 0 || close_rc != 0) {
            std::fprintf(stderr, "[osai_dist] write/fsync/close(%s) failed: %s\n", tmp_path, std::strerror(errno));
            (void)unlink(tmp_path);
            return false;
        }

        if (rename(tmp_path, path) != 0) {
            std::fprintf(stderr, "[osai_dist] rename(%s -> %s) failed: %s\n", tmp_path, path, std::strerror(errno));
            (void)unlink(tmp_path);
            return false;
        }
        return true;
    }

    const uint64_t deadline_ns = monotonic_ns() + 30ULL * 1000000000ULL;
    struct timespec sleep_ts{};
    sleep_ts.tv_sec = 0;
    sleep_ts.tv_nsec = 10 * 1000 * 1000; /* 10 ms */

    while (monotonic_ns() < deadline_ns) {
        const int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            struct stat st{};
            bool ok = false;
            if (fstat(fd, &st) == 0 && st.st_size == static_cast<off_t>(sizeof(uid_out->internal))) {
                ok = read_all_fd(fd, uid_out->internal, sizeof(uid_out->internal));
            }
            (void)close(fd);
            if (ok) return true;
        }
        (void)nanosleep(&sleep_ts, nullptr);
    }

    std::fprintf(stderr, "[osai_dist] rank %d timed out waiting for rendezvous file %s (30s)\n", rank, path);
    return false;
}
#endif /* !defined(_WIN32) */

/* ---------------------------------------------------------------------------
 * Local NVML C ABI (zero #include <nvml.h>, zero link dependency)
 * --------------------------------------------------------------------------- */
using nvmlReturn_t = int;
struct nvmlDevice_st;
using nvmlDevice_t = nvmlDevice_st*;

constexpr nvmlReturn_t kNvmlSuccess = 0;

enum nvmlTemperatureSensors_t {
    kNvmlTemperatureGpu = 0
};

enum nvmlClockType_t {
    kNvmlClockGraphics = 0,
    kNvmlClockSm = 1,
    kNvmlClockMem = 2,
    kNvmlClockVideo = 3
};

enum nvmlMemoryErrorType_t {
    kNvmlMemoryErrorCorrected = 0,
    kNvmlMemoryErrorUncorrected = 1
};

enum nvmlEccCounterType_t {
    kNvmlVolatileEcc = 0,
    kNvmlAggregateEcc = 1
};

struct nvmlUtilization_t {
    unsigned int gpu;
    unsigned int memory;
};

struct nvmlMemory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct NvmlTable {
    DynLibHandle handle;
    nvmlReturn_t (*init_v2)(void);
    nvmlReturn_t (*device_get_handle_by_index_v2)(unsigned int index, nvmlDevice_t* device);
    nvmlReturn_t (*device_get_power_usage)(nvmlDevice_t device, unsigned int* power);
    nvmlReturn_t (*device_get_temperature)(nvmlDevice_t device, nvmlTemperatureSensors_t sensor_type, unsigned int* temp);
    nvmlReturn_t (*device_get_clock_info)(nvmlDevice_t device, nvmlClockType_t type, unsigned int* clock);
    nvmlReturn_t (*device_get_utilization_rates)(nvmlDevice_t device, nvmlUtilization_t* utilization);
    nvmlReturn_t (*device_get_memory_info)(nvmlDevice_t device, nvmlMemory_t* memory);
    nvmlReturn_t (*device_get_throttle_reasons)(nvmlDevice_t device, unsigned long long* reasons);
    nvmlReturn_t (*device_get_total_ecc_errors)(
        nvmlDevice_t device,
        nvmlMemoryErrorType_t error_type,
        nvmlEccCounterType_t counter_type,
        unsigned long long* ecc_counts
    );
};

std::atomic_flag g_nvml_lock = ATOMIC_FLAG_INIT;
std::atomic<int> g_nvml_state{0}; /* 0=uninit, 1=ready, -1=unavailable */
NvmlTable g_nvml{};
std::atomic<nvmlDevice_t> g_nvml_devices[kMaxCachedDevices]{};

inline bool ensure_nvml_ready() {
    const int fast = g_nvml_state.load(std::memory_order_acquire);
    if (fast == 1) return true;
    if (fast < 0) return false;

    AtomicFlagGuard guard(g_nvml_lock);
    const int state = g_nvml_state.load(std::memory_order_relaxed);
    if (state == 1) return true;
    if (state < 0) return false;

#if defined(_WIN32)
    DynLibHandle lib = dyn_open("nvml.dll");
    if (!lib) {
        lib = dyn_open("C:\\Windows\\System32\\nvml.dll");
    }
#else
    DynLibHandle lib = dyn_open("libnvidia-ml.so.1");
    if (!lib) {
        lib = dyn_open("libnvidia-ml.so");
    }
#endif
    if (!lib) {
        g_nvml_state.store(-1, std::memory_order_release);
        return false;
    }

    NvmlTable t{};
    t.handle = lib;
    const bool has_core =
        dyn_sym(lib, "nvmlInit_v2", &t.init_v2) &&
        dyn_sym(lib, "nvmlDeviceGetHandleByIndex_v2", &t.device_get_handle_by_index_v2);
    if (!has_core) {
        g_nvml_state.store(-1, std::memory_order_release);
        return false;
    }

    /* Individual metric queries are resolved best-effort so older drivers still report partial telemetry. */
    (void)dyn_sym(lib, "nvmlDeviceGetPowerUsage", &t.device_get_power_usage);
    (void)dyn_sym(lib, "nvmlDeviceGetTemperature", &t.device_get_temperature);
    (void)dyn_sym(lib, "nvmlDeviceGetClockInfo", &t.device_get_clock_info);
    (void)dyn_sym(lib, "nvmlDeviceGetUtilizationRates", &t.device_get_utilization_rates);
    (void)dyn_sym(lib, "nvmlDeviceGetMemoryInfo", &t.device_get_memory_info);
    (void)dyn_sym(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", &t.device_get_throttle_reasons);
    (void)dyn_sym(lib, "nvmlDeviceGetTotalEccErrors", &t.device_get_total_ecc_errors);

    if (t.init_v2() != kNvmlSuccess) {
        g_nvml_state.store(-1, std::memory_order_release);
        return false;
    }

    g_nvml = t;
    g_nvml_state.store(1, std::memory_order_release);
    return true;
}

inline nvmlDevice_t get_nvml_device_handle(int device_id) {
    if (device_id < 0) return nullptr;
    if (device_id < kMaxCachedDevices) {
        nvmlDevice_t cached = g_nvml_devices[device_id].load(std::memory_order_acquire);
        if (cached) return cached;
    }
    nvmlDevice_t handle = nullptr;
    if (g_nvml.device_get_handle_by_index_v2(static_cast<unsigned int>(device_id), &handle) != kNvmlSuccess || !handle) {
        return nullptr;
    }
    if (device_id < kMaxCachedDevices) {
        g_nvml_devices[device_id].store(handle, std::memory_order_release);
    }
    return handle;
}

/* ---------------------------------------------------------------------------
 * Vectorized Device-Side Scale Kernels (uint4 8xBF16 & float4 4xFP32)
 * Zero stack frame, zero spills, full HBM saturation + head/tail alignment.
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ uint4 scale_bf16x8(uint4 raw, float scale) {
    __nv_bfloat162 p[4];
    std::memcpy(p, &raw, sizeof(raw));
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(p[k]);
        p[k] = __float22bfloat162_rn(make_float2(f.x * scale, f.y * scale));
    }
    uint4 out;
    std::memcpy(&out, p, sizeof(out));
    return out;
}

__global__ void scale_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ ptr,
    size_t head_elems,
    size_t vec_count,
    size_t tail_elems,
    float scale
) {
    if (blockIdx.x == 0) {
        if (threadIdx.x < head_elems) {
            const float v = __bfloat162float(ptr[threadIdx.x]);
            ptr[threadIdx.x] = __float2bfloat16_rn(v * scale);
        } else if (threadIdx.x >= 8u && threadIdx.x < 8u + tail_elems) {
            const size_t idx = head_elems + (vec_count << 3) + static_cast<size_t>(threadIdx.x - 8u);
            const float v = __bfloat162float(ptr[idx]);
            ptr[idx] = __float2bfloat16_rn(v * scale);
        }
    }

    if (vec_count == 0) return;

    uint4* __restrict__ vec = reinterpret_cast<uint4*>(ptr + head_elems);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < vec_count; i += stride) {
        vec[i] = scale_bf16x8(vec[i], scale);
    }
}

__global__ void scale_bf16_byte_scalar_kernel(
    uint8_t* __restrict__ raw_bytes,
    size_t elem_count,
    float scale
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < elem_count; i += stride) {
        __nv_bfloat16 b;
        std::memcpy(&b, raw_bytes + (i << 1), sizeof(b));
        const float v = __bfloat162float(b);
        b = __float2bfloat16_rn(v * scale);
        std::memcpy(raw_bytes + (i << 1), &b, sizeof(b));
    }
}

__device__ __forceinline__ float4 scale_f32x4(float4 v, float scale) {
    return make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
}

__global__ void scale_f32_vec4_kernel(
    float* __restrict__ ptr,
    size_t head_elems,
    size_t vec_count,
    size_t tail_elems,
    float scale
) {
    if (blockIdx.x == 0) {
        if (threadIdx.x < head_elems) {
            ptr[threadIdx.x] *= scale;
        } else if (threadIdx.x >= 4u && threadIdx.x < 4u + tail_elems) {
            const size_t idx = head_elems + (vec_count << 2) + static_cast<size_t>(threadIdx.x - 4u);
            ptr[idx] *= scale;
        }
    }

    if (vec_count == 0) return;

    float4* __restrict__ vec = reinterpret_cast<float4*>(ptr + head_elems);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < vec_count; i += stride) {
        vec[i] = scale_f32x4(vec[i], scale);
    }
}

__global__ void scale_f32_byte_scalar_kernel(
    uint8_t* __restrict__ raw_bytes,
    size_t elem_count,
    float scale
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < elem_count; i += stride) {
        float v = 0.0f;
        std::memcpy(&v, raw_bytes + (i << 2), sizeof(v));
        v *= scale;
        std::memcpy(raw_bytes + (i << 2), &v, sizeof(v));
    }
}

inline int choose_grid_blocks(size_t work_items) {
    size_t blocks = (work_items + kScaleBlockThreads - 1u) / kScaleBlockThreads;
    if (blocks == 0) blocks = 1;
    if (blocks > kScaleMaxGridBlocks) blocks = kScaleMaxGridBlocks;
    return static_cast<int>(blocks);
}

inline int map_nccl_err(ncclResult_t rc) {
    return (rc == kNcclSuccess) ? 0 : (10000 + rc);
}

} /* namespace */

/* ---------------------------------------------------------------------------
 * Opaque Distributed Context Definition
 * --------------------------------------------------------------------------- */
struct OsaiDistCtx {
    int rank;
    int local_rank;
    int world_size;
    int has_nccl;
    cudaStream_t comm_stream;
    cudaStream_t copy_stream;
    cudaEvent_t ev_compute_ready;
    cudaEvent_t ev_comm_done;
    cudaEvent_t ev_copy_done;
    cudaEvent_t ev_copy_ready;
    ncclComm_t nccl_comm;
};

namespace {

void destroy_ctx_resources(OsaiDistCtx* dctx) {
    if (!dctx) return;

    int prev_dev = -1;
    const bool got_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    const bool switched = got_prev && (prev_dev != dctx->local_rank);
    if (switched) {
        (void)cudaSetDevice(dctx->local_rank);
    }

    if (dctx->has_nccl && dctx->nccl_comm && g_nccl.comm_destroy) {
        (void)g_nccl.comm_destroy(dctx->nccl_comm);
        dctx->nccl_comm = nullptr;
        dctx->has_nccl = 0;
    }
    if (dctx->ev_compute_ready) {
        (void)cudaEventDestroy(dctx->ev_compute_ready);
        dctx->ev_compute_ready = nullptr;
    }
    if (dctx->ev_comm_done) {
        (void)cudaEventDestroy(dctx->ev_comm_done);
        dctx->ev_comm_done = nullptr;
    }
    if (dctx->ev_copy_done) {
        (void)cudaEventDestroy(dctx->ev_copy_done);
        dctx->ev_copy_done = nullptr;
    }
    if (dctx->ev_copy_ready) {
        (void)cudaEventDestroy(dctx->ev_copy_ready);
        dctx->ev_copy_ready = nullptr;
    }
    if (dctx->comm_stream) {
        (void)cudaStreamDestroy(dctx->comm_stream);
        dctx->comm_stream = nullptr;
    }
    if (dctx->copy_stream) {
        (void)cudaStreamDestroy(dctx->copy_stream);
        dctx->copy_stream = nullptr;
    }

    if (switched) {
        (void)cudaSetDevice(prev_dev);
    }
}

} /* namespace */

/* ---------------------------------------------------------------------------
 * Public C-ABI Implementation
 * --------------------------------------------------------------------------- */
extern "C" {

OsaiDistCtx* osai_dist_init(
    int rank,
    int local_rank,
    int world_size,
    const char* rendezvous_file
) {
    if (local_rank < 0) return nullptr;

    const bool multi_rank = (world_size > 1);
    if (multi_rank) {
        if (rank < 0 || rank >= world_size) return nullptr;
        if (!rendezvous_file || rendezvous_file[0] == '\0') return nullptr;
    }

    const cudaError_t dev_rc = cudaSetDevice(local_rank);
    if (dev_rc != cudaSuccess) {
        std::fprintf(stderr, "[osai_dist] cudaSetDevice(%d) failed: %s\n", local_rank, cudaGetErrorString(dev_rc));
        return nullptr;
    }

    OsaiDistCtx* dctx = new (std::nothrow) OsaiDistCtx{};
    if (!dctx) return nullptr;

    dctx->rank = multi_rank ? rank : 0;
    dctx->local_rank = local_rank;
    dctx->world_size = multi_rank ? world_size : 1;
    dctx->has_nccl = 0;

    if (cudaStreamCreateWithFlags(&dctx->comm_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&dctx->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&dctx->ev_compute_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dctx->ev_comm_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dctx->ev_copy_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dctx->ev_copy_ready, cudaEventDisableTiming) != cudaSuccess) {
        std::fprintf(stderr, "[osai_dist] Failed to create async streams/events on device %d\n", local_rank);
        destroy_ctx_resources(dctx);
        delete dctx;
        return nullptr;
    }

    if (multi_rank) {
#if defined(_WIN32)
        std::fprintf(stderr, "[osai_dist] Multi-rank NCCL is not supported on Windows\n");
        destroy_ctx_resources(dctx);
        delete dctx;
        return nullptr;
#else
        if (!ensure_nccl_loaded()) {
            destroy_ctx_resources(dctx);
            delete dctx;
            return nullptr;
        }
        ncclUniqueId uid{};
        if (!rendezvous_exchange_uid(dctx->rank, rendezvous_file, &uid)) {
            destroy_ctx_resources(dctx);
            delete dctx;
            return nullptr;
        }
        const ncclResult_t nrc = g_nccl.comm_init_rank(&dctx->nccl_comm, dctx->world_size, uid, dctx->rank);
        if (nrc != kNcclSuccess || !dctx->nccl_comm) {
            std::fprintf(stderr, "[osai_dist] ncclCommInitRank failed on rank %d: %s (%d)\n", dctx->rank, nccl_err_str(nrc), nrc);
            destroy_ctx_resources(dctx);
            delete dctx;
            return nullptr;
        }
        dctx->has_nccl = 1;
#endif
    }

    return dctx;
}

void osai_dist_destroy(OsaiDistCtx* dctx) {
    if (!dctx) return;
    destroy_ctx_resources(dctx);
    delete dctx;
}

int osai_dist_rank(const OsaiDistCtx* dctx) {
    return dctx ? dctx->rank : -1;
}

int osai_dist_local_rank(const OsaiDistCtx* dctx) {
    return dctx ? dctx->local_rank : -1;
}

int osai_dist_world_size(const OsaiDistCtx* dctx) {
    return dctx ? dctx->world_size : 0;
}

int osai_dist_has_nccl(const OsaiDistCtx* dctx) {
    return dctx ? dctx->has_nccl : 0;
}

void* osai_dist_get_comm_stream(OsaiDistCtx* dctx) {
    return dctx ? static_cast<void*>(dctx->comm_stream) : nullptr;
}

void* osai_dist_get_copy_stream(OsaiDistCtx* dctx) {
    return dctx ? static_cast<void*>(dctx->copy_stream) : nullptr;
}

int osai_dist_record_compute_ready(OsaiDistCtx* dctx, void* compute_stream) {
    if (!dctx) return -1;
    return static_cast<int>(cudaEventRecord(dctx->ev_compute_ready, static_cast<cudaStream_t>(compute_stream)));
}

int osai_dist_comm_wait_compute(OsaiDistCtx* dctx) {
    if (!dctx) return -1;
    return static_cast<int>(cudaStreamWaitEvent(dctx->comm_stream, dctx->ev_compute_ready, 0));
}

int osai_dist_record_comm_done(OsaiDistCtx* dctx) {
    if (!dctx) return -1;
    return static_cast<int>(cudaEventRecord(dctx->ev_comm_done, dctx->comm_stream));
}

int osai_dist_compute_wait_comm(OsaiDistCtx* dctx, void* compute_stream) {
    if (!dctx) return -1;
    return static_cast<int>(cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), dctx->ev_comm_done, 0));
}

int osai_dist_async_h2d(OsaiDistCtx* dctx, void* dst_dev, const void* src_pinned, size_t bytes) {
    if (!dctx) return -1;
    if (bytes == 0) return 0;
    if (!dst_dev || !src_pinned) return -1;

    const cudaError_t rc = cudaMemcpyAsync(dst_dev, src_pinned, bytes, cudaMemcpyHostToDevice, dctx->copy_stream);
    if (rc != cudaSuccess) return static_cast<int>(rc);
    return static_cast<int>(cudaEventRecord(dctx->ev_copy_done, dctx->copy_stream));
}

int osai_dist_async_d2h(OsaiDistCtx* dctx, void* dst_pinned, const void* src_dev, size_t bytes) {
    if (!dctx) return -1;
    if (bytes == 0) return 0;
    if (!dst_pinned || !src_dev) return -1;

    const cudaError_t rc = cudaMemcpyAsync(dst_pinned, src_dev, bytes, cudaMemcpyDeviceToHost, dctx->copy_stream);
    if (rc != cudaSuccess) return static_cast<int>(rc);
    return static_cast<int>(cudaEventRecord(dctx->ev_copy_done, dctx->copy_stream));
}

int osai_dist_compute_wait_copy(OsaiDistCtx* dctx, void* compute_stream) {
    if (!dctx) return -1;
    return static_cast<int>(cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), dctx->ev_copy_done, 0));
}

int osai_dist_copy_wait_compute(OsaiDistCtx* dctx, void* compute_stream) {
    if (!dctx) return -1;
    const cudaError_t rc = cudaEventRecord(dctx->ev_copy_ready, static_cast<cudaStream_t>(compute_stream));
    if (rc != cudaSuccess) return static_cast<int>(rc);
    return static_cast<int>(cudaStreamWaitEvent(dctx->copy_stream, dctx->ev_copy_ready, 0));
}

int osai_dist_sync_copy(OsaiDistCtx* dctx) {
    if (!dctx) return -1;
    return static_cast<int>(cudaStreamSynchronize(dctx->copy_stream));
}

int osai_dist_allreduce_bf16(OsaiDistCtx* dctx, void* buf_bf16, size_t elem_count, int average, void* stream_override) {
    if (!dctx) return -1;
    if (elem_count == 0) return 0;
    if (!buf_bf16) return -1;
    if (dctx->world_size <= 1) return 0;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.all_reduce) return -2;

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const bool use_avg = (average != 0) && g_nccl.supports_avg;
    const ncclRedOp_t op = use_avg ? ncclAvg : ncclSum;

    const ncclResult_t nrc = g_nccl.all_reduce(buf_bf16, buf_bf16, elem_count, ncclBfloat16, op, dctx->nccl_comm, stream);
    if (nrc != kNcclSuccess) return map_nccl_err(nrc);

    if (average != 0 && !use_avg) {
        const float inv_world = 1.0f / static_cast<float>(dctx->world_size);
        return osai_dist_scale_bf16(static_cast<void*>(stream), buf_bf16, elem_count, inv_world);
    }
    return 0;
}

int osai_dist_allreduce_f32(OsaiDistCtx* dctx, float* buf_f32, size_t elem_count, int average, void* stream_override) {
    if (!dctx) return -1;
    if (elem_count == 0) return 0;
    if (!buf_f32) return -1;
    if (dctx->world_size <= 1) return 0;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.all_reduce) return -2;

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const bool use_avg = (average != 0) && g_nccl.supports_avg;
    const ncclRedOp_t op = use_avg ? ncclAvg : ncclSum;

    const ncclResult_t nrc = g_nccl.all_reduce(buf_f32, buf_f32, elem_count, ncclFloat32, op, dctx->nccl_comm, stream);
    if (nrc != kNcclSuccess) return map_nccl_err(nrc);

    if (average != 0 && !use_avg) {
        const float inv_world = 1.0f / static_cast<float>(dctx->world_size);
        return osai_dist_scale_f32(static_cast<void*>(stream), buf_f32, elem_count, inv_world);
    }
    return 0;
}

int osai_dist_broadcast_bytes(OsaiDistCtx* dctx, void* buf, size_t bytes, int root_rank, void* stream_override) {
    if (!dctx) return -1;
    if (bytes == 0) return 0;
    if (!buf) return -1;
    if (dctx->world_size <= 1) return 0;
    if (root_rank < 0 || root_rank >= dctx->world_size) return -1;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.broadcast) return -2;

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const ncclResult_t nrc = g_nccl.broadcast(buf, buf, bytes, ncclUint8, root_rank, dctx->nccl_comm, stream);
    return map_nccl_err(nrc);
}

int osai_dist_allgather_bf16(OsaiDistCtx* dctx, const void* send_bf16, void* recv_bf16, size_t send_count, void* stream_override) {
    if (!dctx) return -1;
    if (send_count == 0) return 0;
    if (!send_bf16 || !recv_bf16) return -1;
    if (dctx->world_size <= 1) return 0;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.all_gather) return -2;

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const ncclResult_t nrc = g_nccl.all_gather(send_bf16, recv_bf16, send_count, ncclBfloat16, dctx->nccl_comm, stream);
    return map_nccl_err(nrc);
}

int osai_dist_reducescatter_bf16(
    OsaiDistCtx* dctx,
    const void* send_bf16,
    void* recv_bf16,
    size_t recv_count,
    int average,
    void* stream_override
) {
    if (!dctx) return -1;
    if (recv_count == 0) return 0;
    if (!send_bf16 || !recv_bf16) return -1;
    if (dctx->world_size <= 1) return 0;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.reduce_scatter) return -2;

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const bool use_avg = (average != 0) && g_nccl.supports_avg;
    const ncclRedOp_t op = use_avg ? ncclAvg : ncclSum;

    const ncclResult_t nrc = g_nccl.reduce_scatter(send_bf16, recv_bf16, recv_count, ncclBfloat16, op, dctx->nccl_comm, stream);
    if (nrc != kNcclSuccess) return map_nccl_err(nrc);

    if (average != 0 && !use_avg) {
        const float inv_world = 1.0f / static_cast<float>(dctx->world_size);
        return osai_dist_scale_bf16(static_cast<void*>(stream), recv_bf16, recv_count, inv_world);
    }
    return 0;
}

int osai_dist_allreduce_bucketed_bf16(
    OsaiDistCtx* dctx,
    void* buf_bf16,
    size_t total_elems,
    size_t bucket_elems,
    int average,
    void* stream_override
) {
    if (!dctx) return -1;
    if (total_elems == 0) return 0;
    if (!buf_bf16) return -1;
    if (dctx->world_size <= 1) return 0;
    if (!dctx->has_nccl || !dctx->nccl_comm || !g_nccl.all_reduce || !g_nccl.group_start || !g_nccl.group_end) {
        return -2;
    }

    if (bucket_elems == 0 || bucket_elems >= total_elems) {
        return osai_dist_allreduce_bf16(dctx, buf_bf16, total_elems, average, stream_override);
    }

    cudaStream_t stream = stream_override ? static_cast<cudaStream_t>(stream_override) : dctx->comm_stream;
    const bool use_avg = (average != 0) && g_nccl.supports_avg;
    const ncclRedOp_t op = use_avg ? ncclAvg : ncclSum;

    ncclResult_t nrc = g_nccl.group_start();
    if (nrc != kNcclSuccess) return map_nccl_err(nrc);

    uint16_t* base = static_cast<uint16_t*>(buf_bf16);
    for (size_t offset = 0; offset < total_elems; offset += bucket_elems) {
        const size_t remaining = total_elems - offset;
        const size_t chunk = (remaining < bucket_elems) ? remaining : bucket_elems;
        nrc = g_nccl.all_reduce(base + offset, base + offset, chunk, ncclBfloat16, op, dctx->nccl_comm, stream);
        if (nrc != kNcclSuccess) {
            (void)g_nccl.group_end();
            return map_nccl_err(nrc);
        }
    }

    nrc = g_nccl.group_end();
    if (nrc != kNcclSuccess) return map_nccl_err(nrc);

    if (average != 0 && !use_avg) {
        const float inv_world = 1.0f / static_cast<float>(dctx->world_size);
        return osai_dist_scale_bf16(static_cast<void*>(stream), buf_bf16, total_elems, inv_world);
    }
    return 0;
}

int osai_dist_scale_bf16(void* stream, void* buf_bf16, size_t elem_count, float scale) {
    if (elem_count == 0) return 0;
    if (!buf_bf16) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(buf_bf16);

    if ((addr & 1u) != 0u) {
        const int blocks = choose_grid_blocks(elem_count);
        scale_bf16_byte_scalar_kernel<<<blocks, kScaleBlockThreads, 0, s>>>(
            static_cast<uint8_t*>(buf_bf16), elem_count, scale
        );
        return static_cast<int>(cudaGetLastError());
    }

    size_t head_elems = (8u - ((addr >> 1) & 7u)) & 7u;
    if (head_elems > elem_count) head_elems = elem_count;
    const size_t rem = elem_count - head_elems;
    const size_t vec_count = rem >> 3;
    const size_t tail_elems = rem & 7u;

    const int blocks = choose_grid_blocks(vec_count);
    scale_bf16_vec8_kernel<<<blocks, kScaleBlockThreads, 0, s>>>(
        static_cast<__nv_bfloat16*>(buf_bf16), head_elems, vec_count, tail_elems, scale
    );
    return static_cast<int>(cudaGetLastError());
}

int osai_dist_scale_f32(void* stream, float* buf_f32, size_t elem_count, float scale) {
    if (elem_count == 0) return 0;
    if (!buf_f32) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(buf_f32);

    if ((addr & 3u) != 0u) {
        const int blocks = choose_grid_blocks(elem_count);
        scale_f32_byte_scalar_kernel<<<blocks, kScaleBlockThreads, 0, s>>>(
            reinterpret_cast<uint8_t*>(buf_f32), elem_count, scale
        );
        return static_cast<int>(cudaGetLastError());
    }

    size_t head_elems = (4u - ((addr >> 2) & 3u)) & 3u;
    if (head_elems > elem_count) head_elems = elem_count;
    const size_t rem = elem_count - head_elems;
    const size_t vec_count = rem >> 2;
    const size_t tail_elems = rem & 3u;

    const int blocks = choose_grid_blocks(vec_count);
    scale_f32_vec4_kernel<<<blocks, kScaleBlockThreads, 0, s>>>(
        buf_f32, head_elems, vec_count, tail_elems, scale
    );
    return static_cast<int>(cudaGetLastError());
}

int osai_nvml_sample(int device_id, OsaiNvmlSample* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    out->device_id = device_id;

    if (device_id < 0 || !ensure_nvml_ready()) {
        return -1;
    }

    nvmlDevice_t dev = get_nvml_device_handle(device_id);
    if (!dev) {
        return -1;
    }

    int ok_count = 0;

    if (g_nvml.device_get_power_usage) {
        unsigned int mw = 0;
        if (g_nvml.device_get_power_usage(dev, &mw) == kNvmlSuccess) {
            out->power_watts = static_cast<float>(mw) * 0.001f;
            ++ok_count;
        }
    }

    if (g_nvml.device_get_temperature) {
        unsigned int temp = 0;
        if (g_nvml.device_get_temperature(dev, kNvmlTemperatureGpu, &temp) == kNvmlSuccess) {
            out->temp_c = static_cast<float>(temp);
            ++ok_count;
        }
    }

    if (g_nvml.device_get_clock_info) {
        unsigned int sm_mhz = 0;
        if (g_nvml.device_get_clock_info(dev, kNvmlClockSm, &sm_mhz) == kNvmlSuccess) {
            out->sm_clock_mhz = static_cast<uint32_t>(sm_mhz);
            ++ok_count;
        }
        unsigned int mem_mhz = 0;
        if (g_nvml.device_get_clock_info(dev, kNvmlClockMem, &mem_mhz) == kNvmlSuccess) {
            out->mem_clock_mhz = static_cast<uint32_t>(mem_mhz);
            ++ok_count;
        }
    }

    if (g_nvml.device_get_utilization_rates) {
        nvmlUtilization_t util{};
        if (g_nvml.device_get_utilization_rates(dev, &util) == kNvmlSuccess) {
            out->gpu_util_pct = static_cast<uint32_t>(util.gpu);
            out->mem_util_pct = static_cast<uint32_t>(util.memory);
            ++ok_count;
        }
    }

    if (g_nvml.device_get_memory_info) {
        nvmlMemory_t mem{};
        if (g_nvml.device_get_memory_info(dev, &mem) == kNvmlSuccess) {
            out->mem_used_bytes = static_cast<uint64_t>(mem.used);
            out->mem_total_bytes = static_cast<uint64_t>(mem.total);
            ++ok_count;
        }
    }

    if (g_nvml.device_get_throttle_reasons) {
        unsigned long long reasons = 0;
        if (g_nvml.device_get_throttle_reasons(dev, &reasons) == kNvmlSuccess) {
            out->throttle_reasons = static_cast<uint64_t>(reasons);
            ++ok_count;
        }
    }

    if (g_nvml.device_get_total_ecc_errors) {
        unsigned long long ecc = 0;
        if (g_nvml.device_get_total_ecc_errors(dev, kNvmlMemoryErrorUncorrected, kNvmlAggregateEcc, &ecc) == kNvmlSuccess ||
            g_nvml.device_get_total_ecc_errors(dev, kNvmlMemoryErrorUncorrected, kNvmlVolatileEcc, &ecc) == kNvmlSuccess) {
            out->ecc_uncorrected = static_cast<uint64_t>(ecc);
            ++ok_count;
        }
    }

    if (ok_count > 0) {
        out->valid = 1;
        return 0;
    }
    return -1;
}

} /* extern "C" */
