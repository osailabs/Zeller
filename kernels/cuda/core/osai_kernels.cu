#include "osai_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

struct OsaiCudaCtx {
    int device_id;
    cudaStream_t stream;
    cublasLtHandle_t lt_handle;
    void* lt_workspace;
    size_t lt_workspace_bytes;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    int has_graph;
    cudaEvent_t ev_start;
    cudaEvent_t ev_stop;
};

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "[OSAI-CUDA] %s failed: %s (%s:%d)\n",                \
                         #expr, cudaGetErrorString(_err), __FILE__, __LINE__);         \
            return (int)_err;                                                          \
        }                                                                              \
    } while (0)

#define LT_CHECK(expr)                                                                 \
    do {                                                                               \
        cublasStatus_t _st = (expr);                                                   \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                            \
            std::fprintf(stderr, "[OSAI-cuBLASLt] %s failed: status=%d (%s:%d)\n",     \
                         #expr, (int)_st, __FILE__, __LINE__);                         \
            return (int)_st;                                                           \
        }                                                                              \
    } while (0)

/* ---------------------------------------------------------------------------
 * Fast deterministic GPU hash PRNG (xxhash32-style for stochastic rounding)
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ uint32_t philox_hash(uint32_t x, uint32_t seed) {
    uint32_t h = x ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ __nv_bfloat16 fp32_to_bf16_sr(float val, uint32_t rand_u32) {
    uint32_t bits = __float_as_uint(val);
    /* Skip stochastic rounding for NaN/Inf */
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return __float2bfloat16_rn(val);
    }
    uint32_t r16 = rand_u32 & 0x0000ffffu;
    bits += r16;
    uint16_t hi = (uint16_t)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &hi, sizeof(hi));
    return out;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

/* ---------------------------------------------------------------------------
 * Lifecycle, Memory, Graphs & Events
 * --------------------------------------------------------------------------- */
extern "C" int osai_cuda_set_device(int device_id) {
    CUDA_CHECK(cudaSetDevice(device_id));
    return 0;
}

extern "C" int osai_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

extern "C" OsaiCudaCtx* osai_cuda_init(int device_id, void* cublas_workspace, size_t workspace_bytes) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    OsaiCudaCtx* ctx = new OsaiCudaCtx();
    std::memset(ctx, 0, sizeof(OsaiCudaCtx));
    ctx->device_id = device_id;
    ctx->lt_workspace = cublas_workspace;
    ctx->lt_workspace_bytes = workspace_bytes;
    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    if (cublasLtCreate(&ctx->lt_handle) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return nullptr;
    }
    cudaEventCreate(&ctx->ev_start);
    cudaEventCreate(&ctx->ev_stop);
    return ctx;
}

extern "C" void osai_cuda_destroy(OsaiCudaCtx* ctx) {
    if (!ctx) return;
    osai_cuda_graph_destroy(ctx);
    cudaEventDestroy(ctx->ev_start);
    cudaEventDestroy(ctx->ev_stop);
    cublasLtDestroy(ctx->lt_handle);
    cudaStreamDestroy(ctx->stream);
    delete ctx;
}

extern "C" void* osai_cuda_get_stream(OsaiCudaCtx* ctx) {
    return ctx ? (void*)ctx->stream : nullptr;
}

extern "C" void* osai_cuda_get_lt_handle(OsaiCudaCtx* ctx) {
    return ctx ? (void*)ctx->lt_handle : nullptr;
}

extern "C" void* osai_cuda_get_lt_workspace(OsaiCudaCtx* ctx) {
    return ctx ? ctx->lt_workspace : nullptr;
}

extern "C" size_t osai_cuda_get_lt_workspace_bytes(OsaiCudaCtx* ctx) {
    return ctx ? ctx->lt_workspace_bytes : 0;
}

extern "C" void osai_cuda_device_info(
    int device_id, char* name_buf, size_t name_cap,
    int* sm_major, int* sm_minor, int* sm_count, double* total_vram_gb
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
        if (name_buf && name_cap > 0) {
            std::snprintf(name_buf, name_cap, "%s", prop.name);
        }
        if (sm_major) *sm_major = prop.major;
        if (sm_minor) *sm_minor = prop.minor;
        if (sm_count) *sm_count = prop.multiProcessorCount;
        if (total_vram_gb) *total_vram_gb = (double)prop.totalGlobalMem / 1e9;
    }
}

extern "C" void* osai_cuda_malloc(size_t bytes) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

extern "C" void osai_cuda_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

extern "C" void* osai_cuda_malloc_host_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    return ptr;
}

extern "C" void osai_cuda_free_host_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

extern "C" int osai_cuda_memset_zero(OsaiCudaCtx* ctx, void* dst, size_t bytes) {
    CUDA_CHECK(cudaMemsetAsync(dst, 0, bytes, ctx->stream));
    return 0;
}

extern "C" int osai_cuda_memcpy_h2d_async(OsaiCudaCtx* ctx, void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx->stream));
    return 0;
}

extern "C" int osai_cuda_memcpy_d2h_async(OsaiCudaCtx* ctx, void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ctx->stream));
    return 0;
}

extern "C" int osai_cuda_sync(OsaiCudaCtx* ctx) {
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return 0;
}

extern "C" int osai_cuda_graph_begin(OsaiCudaCtx* ctx) {
    osai_cuda_graph_destroy(ctx);
    CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeGlobal));
    return 0;
}

extern "C" int osai_cuda_graph_end(OsaiCudaCtx* ctx) {
    CUDA_CHECK(cudaStreamEndCapture(ctx->stream, &ctx->graph));
    CUDA_CHECK(cudaGraphInstantiate(&ctx->graph_exec, ctx->graph, 0));
    ctx->has_graph = 1;
    return 0;
}

extern "C" int osai_cuda_graph_launch(OsaiCudaCtx* ctx) {
    if (!ctx->has_graph) return -1;
    CUDA_CHECK(cudaGraphLaunch(ctx->graph_exec, ctx->stream));
    return 0;
}

extern "C" void osai_cuda_graph_destroy(OsaiCudaCtx* ctx) {
    if (!ctx || !ctx->has_graph) return;
    cudaGraphExecDestroy(ctx->graph_exec);
    cudaGraphDestroy(ctx->graph);
    ctx->graph_exec = nullptr;
    ctx->graph = nullptr;
    ctx->has_graph = 0;
}

extern "C" int osai_cuda_timer_start(OsaiCudaCtx* ctx) {
    CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    return 0;
}

extern "C" float osai_cuda_timer_stop_ms(OsaiCudaCtx* ctx) {
    cudaEventRecord(ctx->ev_stop, ctx->stream);
    cudaEventSynchronize(ctx->ev_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop);
    return ms;
}

/* ---------------------------------------------------------------------------
 * Deterministic Init Kernels
 * --------------------------------------------------------------------------- */
__global__ void k_init_bf16_normal(__nv_bfloat16* dst, size_t n, float std_dev, uint64_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t h1 = philox_hash((uint32_t)(idx ^ (seed & 0xffffffffu)), (uint32_t)(seed >> 32) ^ 0x9e3779b9u);
    uint32_t h2 = philox_hash((uint32_t)(idx + 0x517cc1b7u), h1 ^ 0x6a09e667u);
    float u1 = fmaxf(1e-7f, (float)(h1 & 0x00ffffffu) / 16777216.0f);
    float u2 = (float)(h2 & 0x00ffffffu) / 16777216.0f;
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
    dst[idx] = __float2bfloat16_rn(z * std_dev);
}

extern "C" int osai_init_bf16_normal(OsaiCudaCtx* ctx, void* dst, size_t n, float std_dev, uint64_t seed) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_init_bf16_normal<<<blocks, threads, 0, ctx->stream>>>((__nv_bfloat16*)dst, n, std_dev, seed);
    return 0;
}

__global__ void k_init_bf16_const(__nv_bfloat16* dst, size_t n, __nv_bfloat16 val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = val;
}

extern "C" int osai_init_bf16_const(OsaiCudaCtx* ctx, void* dst, size_t n, float val) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_init_bf16_const<<<blocks, threads, 0, ctx->stream>>>((__nv_bfloat16*)dst, n, __float2bfloat16_rn(val));
    return 0;
}

__global__ void k_init_u32_tokens(uint32_t* dst, size_t n, uint32_t vocab_size, uint64_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t h = philox_hash((uint32_t)idx, (uint32_t)(seed ^ (seed >> 32)));
        dst[idx] = h % vocab_size;
    }
}

extern "C" int osai_init_u32_synthetic_tokens(OsaiCudaCtx* ctx, uint32_t* dst, size_t n, uint32_t vocab_size, uint64_t seed) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_init_u32_tokens<<<blocks, threads, 0, ctx->stream>>>(dst, n, vocab_size, seed);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Lock-Free 128-Slot LRU cuBLASLt BF16 GEMM Plan Cache (Zero std::mutex!)
 * Eliminates ~1,000-6,700 per-step cublasLtMatmulAlgoGetHeuristic host queries.
 * --------------------------------------------------------------------------- */
namespace {
struct Bf16GemmKey {
    int dev_id;
    int trans_a;
    int trans_b;
    int M;
    int N;
    int K;
    size_t ws_bytes;
    int align16;
    bool operator==(const Bf16GemmKey& o) const {
        return dev_id == o.dev_id && trans_a == o.trans_a && trans_b == o.trans_b &&
               M == o.M && N == o.N && K == o.K && ws_bytes == o.ws_bytes && align16 == o.align16;
    }
};
struct Bf16GemmPlan {
    bool valid = false;
    Bf16GemmKey key{};
    uint64_t last_used = 0;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
};
constexpr int kBf16PlanSlots = 128;
struct Bf16PlanCache {
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    uint64_t tick = 0;
    Bf16GemmPlan slots[kBf16PlanSlots];
};
Bf16PlanCache g_bf16_plan_cache;

void destroy_bf16_plan(Bf16GemmPlan& p) {
    if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
    if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
    if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
    if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
    p = Bf16GemmPlan{};
}
} // namespace

/* ---------------------------------------------------------------------------
 * cuBLASLt BF16 & FP8 E4M3 Tensor Core GEMM (Zero Runtime Workspace Alloc!)
 * Row-Major C[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]
 * Via column-major transpose identity: C^T[N, M] = op(B)^T @ op(A)^T
 * --------------------------------------------------------------------------- */
extern "C" int osai_gemm_bf16(
    OsaiCudaCtx* ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    const void* A,
    const void* B,
    float beta,
    void* C
) {
    const int align16 = (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B) | reinterpret_cast<uintptr_t>(C)) & 15u) == 0u) ? 1 : 0;
    const Bf16GemmKey key{ctx->device_id, trans_a, trans_b, M, N, K, ctx->lt_workspace_bytes, align16};

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    while (g_bf16_plan_cache.lock.test_and_set(std::memory_order_acquire)) {}
    int hit = -1;
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < kBf16PlanSlots; ++i) {
        if (g_bf16_plan_cache.slots[i].valid && g_bf16_plan_cache.slots[i].key == key) {
            hit = i;
            break;
        }
        if (!g_bf16_plan_cache.slots[i].valid) {
            victim = i;
            oldest = 0;
        } else if (g_bf16_plan_cache.slots[i].last_used < oldest) {
            oldest = g_bf16_plan_cache.slots[i].last_used;
            victim = i;
        }
    }
    if (hit >= 0) {
        Bf16GemmPlan& p = g_bf16_plan_cache.slots[hit];
        p.last_used = ++g_bf16_plan_cache.tick;
        op_desc = p.op_desc;
        a_desc = p.a_desc;
        b_desc = p.b_desc;
        c_desc = p.c_desc;
        algo = p.algo;
        has_algo = p.has_algo;
        g_bf16_plan_cache.lock.clear(std::memory_order_release);
    } else {
        g_bf16_plan_cache.lock.clear(std::memory_order_release);

        cublasLtMatmulPreference_t pref = nullptr;
        LT_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_a_cm = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b_cm = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_cm, sizeof(op_a_cm)));
        LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_cm, sizeof(op_b_cm)));

        int rows_b = trans_b ? K : N;
        int cols_b = trans_b ? N : K;
        int rows_a = trans_a ? M : K;
        int cols_a = trans_a ? K : M;

        LT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, rows_b, cols_b, rows_b));
        LT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, rows_a, cols_a, rows_a));
        LT_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N));

        LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->lt_workspace_bytes, sizeof(ctx->lt_workspace_bytes)
        ));
        if (!align16) {
            uint32_t min_al = 2u;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &min_al, sizeof(min_al));
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &min_al, sizeof(min_al));
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &min_al, sizeof(min_al));
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &min_al, sizeof(min_al));
        }

        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        LT_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx->lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned
        ));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned > 0) {
            algo = heur.algo;
            has_algo = true;
        }

        while (g_bf16_plan_cache.lock.test_and_set(std::memory_order_acquire)) {}
        if (g_bf16_plan_cache.slots[victim].valid) {
            destroy_bf16_plan(g_bf16_plan_cache.slots[victim]);
        }
        Bf16GemmPlan& slot = g_bf16_plan_cache.slots[victim];
        slot.valid = true;
        slot.key = key;
        slot.last_used = ++g_bf16_plan_cache.tick;
        slot.op_desc = op_desc;
        slot.a_desc = a_desc;
        slot.b_desc = b_desc;
        slot.c_desc = c_desc;
        slot.algo = algo;
        slot.has_algo = has_algo;
        g_bf16_plan_cache.lock.clear(std::memory_order_release);
    }

    cublasStatus_t st = cublasLtMatmul(
        ctx->lt_handle,
        op_desc,
        &alpha,
        B, a_desc,
        A, b_desc,
        &beta,
        C, c_desc,
        C, c_desc,
        has_algo ? &algo : nullptr,
        ctx->lt_workspace,
        ctx->lt_workspace_bytes,
        ctx->stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-cuBLASLt] GEMM failed st=%d ta=%d tb=%d M=%d N=%d K=%d has_algo=%d A=%p B=%p C=%p ws=%p(%zu)\n",
                     (int)st, trans_a, trans_b, M, N, K, (int)has_algo, A, B, C, ctx->lt_workspace, ctx->lt_workspace_bytes);
    }
    LT_CHECK(st);
    return 0;
}

/* Fast GPU Dynamic Tensor Absmax + BF16 -> FP8 E4M3 Quantization */
__global__ void k_absmax_bf16(const __nv_bfloat16* x, size_t n, float* out_max) {
    float local_max = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0f) {
            /* Positive float IEEE754 ordering matches uint32 ordering! */
            atomicMax((int*)out_max, __float_as_int(v));
        }
    }
}

__global__ void k_bf16_to_fp8_e4m3(const __nv_bfloat16* src, __nv_fp8_e4m3* dst, size_t n, const float* absmax_ptr, float* scale_out) {
    float amax = fmaxf(*absmax_ptr, 1e-12f);
    float inv_scale = 448.0f / amax;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale_out = amax / 448.0f;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = __bfloat162float(src[i]) * inv_scale;
        v = fminf(448.0f, fmaxf(-448.0f, v));
        dst[i] = __nv_fp8_e4m3(v);
    }
}

extern "C" int osai_gemm_fp8_nt(
    OsaiCudaCtx* ctx,
    int M, int N, int K,
    float alpha,
    const void* A_bf16,
    const void* B_bf16,
    float beta,
    void* C_bf16,
    void* scratch_a_fp8,
    void* scratch_b_fp8,
    float* scratch_scales_f32
) {
    /* Hopper/Blackwell cuBLASLt FP8 requires dimensions divisible by 16; fallback cleanly otherwise. */
    if ((M & 15) != 0 || (N & 15) != 0 || (K & 15) != 0) {
        return osai_gemm_bf16(ctx, 0, 1, M, N, K, alpha, A_bf16, B_bf16, beta, C_bf16);
    }
    /* scratch_scales_f32 layout: [0]=amax_a, [1]=amax_b, [2]=scale_a, [3]=scale_b */
    CUDA_CHECK(cudaMemsetAsync(scratch_scales_f32, 0, 4 * sizeof(float), ctx->stream));
    size_t n_a = (size_t)M * K;
    size_t n_b = (size_t)N * K;
    int blocks_a = (int)fmin((double)((n_a + 255) / 256), 512.0);
    int blocks_b = (int)fmin((double)((n_b + 255) / 256), 512.0);
    k_absmax_bf16<<<blocks_a, 256, 0, ctx->stream>>>((const __nv_bfloat16*)A_bf16, n_a, &scratch_scales_f32[0]);
    k_absmax_bf16<<<blocks_b, 256, 0, ctx->stream>>>((const __nv_bfloat16*)B_bf16, n_b, &scratch_scales_f32[1]);
    k_bf16_to_fp8_e4m3<<<blocks_a, 256, 0, ctx->stream>>>((const __nv_bfloat16*)A_bf16, (__nv_fp8_e4m3*)scratch_a_fp8, n_a, &scratch_scales_f32[0], &scratch_scales_f32[2]);
    k_bf16_to_fp8_e4m3<<<blocks_b, 256, 0, ctx->stream>>>((const __nv_bfloat16*)B_bf16, (__nv_fp8_e4m3*)scratch_b_fp8, n_b, &scratch_scales_f32[1], &scratch_scales_f32[3]);

    /* Row-major C[M,N] = A[M,K] @ B[N,K]^T -> col-major C^T[N,M] = B_cm^T[N,K] @ A_cm[K,M] (TN layout!) */
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    LT_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    int8_t fast_accum = 1;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));

    const void* scale_b_ptr = &scratch_scales_f32[3];
    const void* scale_a_ptr = &scratch_scales_f32[2];
    LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr)));

    LT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K));
    LT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K));
    LT_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N));

    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->lt_workspace_bytes, sizeof(ctx->lt_workspace_bytes)
    ));

    cublasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        ctx->lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned
    );
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
        st = cublasLtMatmul(
            ctx->lt_handle, op_desc, &alpha,
            scratch_b_fp8, a_desc,
            scratch_a_fp8, b_desc,
            &beta,
            C_bf16, c_desc,
            C_bf16, c_desc,
            &heur.algo,
            ctx->lt_workspace,
            ctx->lt_workspace_bytes,
            ctx->stream
        );
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        return osai_gemm_bf16(ctx, 0, 1, M, N, K, alpha, A_bf16, B_bf16, beta, C_bf16);
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Embedding Forward & Backward
 * --------------------------------------------------------------------------- */
__global__ void k_embed_fwd(const uint32_t* tok_ids, const __nv_bfloat16* w, __nv_bfloat16* out, int BT, int D) {
    int row = blockIdx.x;
    if (row >= BT) return;
    uint32_t tid = tok_ids[row];
    const __nv_bfloat16* src = w + (size_t)tid * D;
    __nv_bfloat16* dst = out + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

extern "C" int osai_embed_fwd(OsaiCudaCtx* ctx, const uint32_t* tok_ids, const void* w_emb, void* out, int BT, int D) {
    int threads = D >= 512 ? 256 : 128;
    k_embed_fwd<<<BT, threads, 0, ctx->stream>>>(tok_ids, (const __nv_bfloat16*)w_emb, (__nv_bfloat16*)out, BT, D);
    return 0;
}

__global__ void k_embed_bwd(const uint32_t* tok_ids, const __nv_bfloat16* dout, __nv_bfloat16* dw, int BT, int D) {
    int row = blockIdx.x;
    if (row >= BT) return;
    uint32_t tid = tok_ids[row];
    const __nv_bfloat16* g = dout + (size_t)row * D;
    __nv_bfloat16* dst = dw + (size_t)tid * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&dst[d], g[d]);
    }
}

extern "C" int osai_embed_bwd(OsaiCudaCtx* ctx, const uint32_t* tok_ids, const void* dout, void* dw_emb, int BT, int D) {
    int threads = D >= 512 ? 256 : 128;
    k_embed_bwd<<<BT, threads, 0, ctx->stream>>>(tok_ids, (const __nv_bfloat16*)dout, (__nv_bfloat16*)dw_emb, BT, D);
    return 0;
}

/* ---------------------------------------------------------------------------
 * RMSNorm Forward & Backward (Single-Pass Warp-Shuffle FP32 Accum)
 * --------------------------------------------------------------------------- */
__global__ void k_rmsnorm_fwd(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, float* rstd_out, int BT, int D, float eps) {
    int row = blockIdx.x;
    if (row >= BT) return;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rstd = smem[0];
    if (threadIdx.x == 0) rstd_out[row] = rstd;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * rstd * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

extern "C" int osai_rmsnorm_fwd(OsaiCudaCtx* ctx, const void* x, const void* w, void* y, float* rstd, int BT, int D, float eps) {
    int threads = D >= 1024 ? 256 : 128;
    k_rmsnorm_fwd<<<BT, threads, 0, ctx->stream>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, rstd, BT, D, eps);
    return 0;
}

__global__ void k_rmsnorm_bwd(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const float* rstd_buf,
    const __nv_bfloat16* dy, __nv_bfloat16* dx, float* dw_f32, int BT, int D
) {
    int row = blockIdx.x;
    if (row >= BT) return;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    const __nv_bfloat16* dyr = dy + (size_t)row * D;
    __nv_bfloat16* dxr = dx + (size_t)row * D;
    float rstd = rstd_buf[row];

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = __bfloat162float(xr[d]);
        float wv = __bfloat162float(w[d]);
        float dyv = __bfloat162float(dyr[d]);
        dot += (dyv * wv) * (xv * rstd);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean_dot = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = __bfloat162float(xr[d]);
        float wv = __bfloat162float(w[d]);
        float dyv = __bfloat162float(dyr[d]);
        float xn = xv * rstd;
        float g = (dyv * wv - xn * mean_dot) * rstd;
        dxr[d] = __float2bfloat16_rn(g);
        atomicAdd(&dw_f32[d], dyv * xn);
    }
}

extern "C" int osai_rmsnorm_bwd(
    OsaiCudaCtx* ctx, const void* x, const void* w, const float* rstd,
    const void* dy, void* dx, float* dw_f32, int BT, int D
) {
    int threads = D >= 1024 ? 256 : 128;
    k_rmsnorm_bwd<<<BT, threads, 0, ctx->stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, rstd,
        (const __nv_bfloat16*)dy, (__nv_bfloat16*)dx, dw_f32, BT, D
    );
    return 0;
}

__global__ void k_f32_to_bf16_add(const float* src, __nv_bfloat16* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + src[i]);
}

extern "C" int osai_f32_to_bf16_add(OsaiCudaCtx* ctx, const float* src_f32, void* dst_bf16, size_t n) {
    int blocks = (int)((n + 255) / 256);
    k_f32_to_bf16_add<<<blocks, 256, 0, ctx->stream>>>(src_f32, (__nv_bfloat16*)dst_bf16, n);
    return 0;
}

__global__ void k_f32_to_bf16_copy(const float* src, __nv_bfloat16* dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" int osai_f32_to_bf16_copy(OsaiCudaCtx* ctx, const float* src_f32, void* dst_bf16, size_t n) {
    int blocks = (int)((n + 255) / 256);
    k_f32_to_bf16_copy<<<blocks, 256, 0, ctx->stream>>>(src_f32, (__nv_bfloat16*)dst_bf16, n);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Fused Packed QKV Split + Rotary Embedding (RoPE) Forward & Backward
 * Shared-memory cached cos/sin (20x fewer powf/sincosf calls!) + vectorized V copy.
 * --------------------------------------------------------------------------- */
__global__ void k_qkv_split_rope_fwd(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int B, int T, int H, int Hkv, int Dh, float rope_theta
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    const int bt = blockIdx.x;
    if (bt >= B * T) return;
    const int b = bt / T;
    const int t = bt % T;
    const int half = Dh >> 1;
    const float inv_dh = -2.0f / (float)Dh;
    const float log2_theta = log2f(rope_theta);

    if (threadIdx.x < half) {
        const float inv_freq = exp2f(log2_theta * ((float)threadIdx.x * inv_dh));
        const float ang = (float)t * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);
        s_cos[threadIdx.x] = c;
        s_sin[threadIdx.x] = s;
    }
    __syncthreads();

    const int q_dim = H * Dh;
    const int kv_dim = Hkv * Dh;
    const int total_dim = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv + (size_t)bt * total_dim;

    const int total_q_pairs = H * half;
    const int total_k_pairs = Hkv * half;
    for (int idx = threadIdx.x; idx < total_q_pairs; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = s_cos[d];
        const float s = s_sin[d];
        const float x0 = __bfloat162float(row[h * Dh + d]);
        const float x1 = __bfloat162float(row[h * Dh + d + half]);
        const size_t out_off = (((size_t)b * H + h) * T + t) * Dh;
        Q[out_off + d] = __float2bfloat16_rn(x0 * c - x1 * s);
        Q[out_off + d + half] = __float2bfloat16_rn(x0 * s + x1 * c);
    }

    for (int idx = threadIdx.x; idx < total_k_pairs; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = s_cos[d];
        const float s = s_sin[d];
        const float k0 = __bfloat162float(row[q_dim + h * Dh + d]);
        const float k1 = __bfloat162float(row[q_dim + h * Dh + d + half]);
        const size_t out_off = (((size_t)b * Hkv + h) * T + t) * Dh;
        K[out_off + d] = __float2bfloat16_rn(k0 * c - k1 * s);
        K[out_off + d + half] = __float2bfloat16_rn(k0 * s + k1 * c);
        V[out_off + d] = row[q_dim + kv_dim + h * Dh + d];
        V[out_off + d + half] = row[q_dim + kv_dim + h * Dh + d + half];
    }
}

extern "C" int osai_qkv_split_rope_fwd(
    OsaiCudaCtx* ctx, const void* qkv, void* Q, void* K, void* V,
    int B, int T, int H, int Hkv, int Dh, float rope_theta
) {
    k_qkv_split_rope_fwd<<<B * T, 256, 0, ctx->stream>>>(
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)Q, (__nv_bfloat16*)K, (__nv_bfloat16*)V,
        B, T, H, Hkv, Dh, rope_theta
    );
    return 0;
}

__global__ void k_qkv_merge_rope_bwd(
    const __nv_bfloat16* __restrict__ dQ,
    const __nv_bfloat16* __restrict__ dK,
    const __nv_bfloat16* __restrict__ dV,
    __nv_bfloat16* __restrict__ dqkv,
    int B, int T, int H, int Hkv, int Dh, float rope_theta
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];
    const int bt = blockIdx.x;
    if (bt >= B * T) return;
    const int b = bt / T;
    const int t = bt % T;
    const int half = Dh >> 1;
    const float inv_dh = -2.0f / (float)Dh;
    const float log2_theta = log2f(rope_theta);

    if (threadIdx.x < half) {
        const float inv_freq = exp2f(log2_theta * ((float)threadIdx.x * inv_dh));
        const float ang = (float)t * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);
        s_cos[threadIdx.x] = c;
        s_sin[threadIdx.x] = s;
    }
    __syncthreads();

    const int q_dim = H * Dh;
    const int kv_dim = Hkv * Dh;
    const int total_dim = q_dim + 2 * kv_dim;
    __nv_bfloat16* row = dqkv + (size_t)bt * total_dim;

    const int total_q_pairs = H * half;
    const int total_k_pairs = Hkv * half;
    for (int idx = threadIdx.x; idx < total_q_pairs; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = s_cos[d];
        const float s = s_sin[d];
        const size_t in_off = (((size_t)b * H + h) * T + t) * Dh;
        const float g0 = __bfloat162float(dQ[in_off + d]);
        const float g1 = __bfloat162float(dQ[in_off + d + half]);
        row[h * Dh + d] = __float2bfloat16_rn(g0 * c + g1 * s);
        row[h * Dh + d + half] = __float2bfloat16_rn(-g0 * s + g1 * c);
    }

    for (int idx = threadIdx.x; idx < total_k_pairs; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = s_cos[d];
        const float s = s_sin[d];
        const size_t in_off = (((size_t)b * Hkv + h) * T + t) * Dh;
        const float g0 = __bfloat162float(dK[in_off + d]);
        const float g1 = __bfloat162float(dK[in_off + d + half]);
        row[q_dim + h * Dh + d] = __float2bfloat16_rn(g0 * c + g1 * s);
        row[q_dim + h * Dh + d + half] = __float2bfloat16_rn(-g0 * s + g1 * c);
        row[q_dim + kv_dim + h * Dh + d] = dV[in_off + d];
        row[q_dim + kv_dim + h * Dh + d + half] = dV[in_off + d + half];
    }
}

extern "C" int osai_qkv_merge_rope_bwd(
    OsaiCudaCtx* ctx, const void* dQ, const void* dK, const void* dV,
    void* dqkv, int B, int T, int H, int Hkv, int Dh, float rope_theta
) {
    k_qkv_merge_rope_bwd<<<B * T, 256, 0, ctx->stream>>>(
        (const __nv_bfloat16*)dQ, (const __nv_bfloat16*)dK, (const __nv_bfloat16*)dV,
        (__nv_bfloat16*)dqkv, B, T, H, Hkv, Dh, rope_theta
    );
    return 0;
}

/* ---------------------------------------------------------------------------
 * Tiled Shared-Memory Causal GQA FlashAttention (Online Softmax, Zero T^2 HBM!)
 * Each block handles (b, h, q_tile) with 4 warps = 128 threads; each warp handles 1 query row
 * per iteration across K/V shared-memory tiles of size BK=32 (fits Dh <= 128 easily!).
 * --------------------------------------------------------------------------- */
template <int DH>
__global__ void k_flash_attn_gqa_fwd(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O_bthd,
    float* __restrict__ lse_out,
    int B, int T, int H, int Hkv
) {
    constexpr int BK = 32;
    constexpr int BQ = 4; /* 4 warps per block = 4 query rows */
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int gqa_ratio = H / Hkv;
    int hkv = h / gqa_ratio;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_pos = q_tile * BQ + warp;

    __shared__ __nv_bfloat16 sK[BK][DH];
    __shared__ __nv_bfloat16 sV[BK][DH];

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * T * DH;

    constexpr int ELEMS = DH / 32;
    float q_reg[ELEMS];
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        q_reg[e] = (q_pos < T) ? __bfloat162float(q_head[(size_t)q_pos * DH + lane + e * 32]) : 0.0f;
        acc[e] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale = rsqrtf((float)DH);

    int max_k_tile = min(T, (q_tile + 1) * BQ);
    for (int k0 = 0; k0 < max_k_tile; k0 += BK) {
        int tid = threadIdx.x;
        for (int idx = tid; idx < BK * DH; idx += blockDim.x) {
            int kr = idx / DH;
            int kc = idx % DH;
            int g_k = k0 + kr;
            sK[kr][kc] = (g_k < T) ? k_head[(size_t)g_k * DH + kc] : __float2bfloat16_rn(0.0f);
            sV[kr][kc] = (g_k < T) ? v_head[(size_t)g_k * DH + kc] : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

        if (q_pos < T) {
            int k_lim = min(BK, q_pos - k0 + 1);
            for (int kr = 0; kr < k_lim; ++kr) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot += q_reg[e] * __bfloat162float(sK[kr][lane + e * 32]);
                }
                dot = warp_reduce_sum(dot) * scale;
                float m_new = fmaxf(m_i, dot);
                float alpha_m = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha_m + p;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    acc[e] = acc[e] * alpha_m + p * __bfloat162float(sV[kr][lane + e * 32]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_pos < T) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
        __nv_bfloat16* out_row = O_bthd + (((size_t)b * T + q_pos) * H + h) * DH;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_row[lane + e * 32] = __float2bfloat16_rn(acc[e] * inv_l);
        }
        if (lane == 0) {
            lse_out[((size_t)b * H + h) * T + q_pos] = m_i + logf(fmaxf(l_i, 1e-12f));
        }
    }
}

extern "C" int osai_flash_attn_gqa_fwd(
    OsaiCudaCtx* ctx, const void* Q, const void* K, const void* V,
    void* O_bthd, float* lse, int B, int T, int H, int Hkv, int Dh
) {
    dim3 grid((T + 3) / 4, B * H);
    if (Dh == 64) {
        k_flash_attn_gqa_fwd<64><<<grid, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (__nv_bfloat16*)O_bthd, lse, B, T, H, Hkv
        );
    } else if (Dh == 128) {
        k_flash_attn_gqa_fwd<128><<<grid, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (__nv_bfloat16*)O_bthd, lse, B, T, H, Hkv
        );
    } else {
        return -1;
    }
    return 0;
}

/* FlashAttention Backward:
 * Pass 1: dQ per Q-row (zero atomics!)
 * Pass 2: dK, dV per K-tile across causal Q >= k_pos (accumulated in registers across all GQA query heads -> zero atomics!)
 */
template <int DH>
__global__ void k_flash_attn_gqa_bwd_dq(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dQ,
    int B, int T, int H, int Hkv
) {
    constexpr int BK = 32;
    constexpr int BQ = 4;
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int hkv = h / (H / Hkv);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_pos = q_tile * BQ + warp;

    __shared__ __nv_bfloat16 sK[BK][DH];
    __shared__ __nv_bfloat16 sV[BK][DH];

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * T * DH;

    constexpr int ELEMS = DH / 32;
    float q_reg[ELEMS], do_reg[ELEMS], dq_acc[ELEMS];
    float D_val = 0.0f;
    float lse = 0.0f;
    if (q_pos < T) {
        const __nv_bfloat16* o_row = O_bthd + (((size_t)b * T + q_pos) * H + h) * DH;
        const __nv_bfloat16* do_row = dO_bthd + (((size_t)b * T + q_pos) * H + h) * DH;
        lse = lse_buf[((size_t)b * H + h) * T + q_pos];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[e] = __bfloat162float(q_head[(size_t)q_pos * DH + lane + e * 32]);
            do_reg[e] = __bfloat162float(do_row[lane + e * 32]);
            D_val += do_reg[e] * __bfloat162float(o_row[lane + e * 32]);
            dq_acc[e] = 0.0f;
        }
        D_val = warp_reduce_sum(D_val);
    } else {
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { q_reg[e] = 0.0f; do_reg[e] = 0.0f; dq_acc[e] = 0.0f; }
    }

    const float scale = rsqrtf((float)DH);
    int max_k_tile = min(T, (q_tile + 1) * BQ);
    for (int k0 = 0; k0 < max_k_tile; k0 += BK) {
        for (int idx = threadIdx.x; idx < BK * DH; idx += blockDim.x) {
            int kr = idx / DH;
            int kc = idx % DH;
            int g_k = k0 + kr;
            sK[kr][kc] = (g_k < T) ? k_head[(size_t)g_k * DH + kc] : __float2bfloat16_rn(0.0f);
            sV[kr][kc] = (g_k < T) ? v_head[(size_t)g_k * DH + kc] : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

        if (q_pos < T) {
            int k_lim = min(BK, q_pos - k0 + 1);
            for (int kr = 0; kr < k_lim; ++kr) {
                float qk = 0.0f;
                float dp = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    qk += q_reg[e] * __bfloat162float(sK[kr][lane + e * 32]);
                    dp += do_reg[e] * __bfloat162float(sV[kr][lane + e * 32]);
                }
                qk = warp_reduce_sum(qk) * scale;
                dp = warp_reduce_sum(dp);
                float p = expf(qk - lse);
                float ds = p * (dp - D_val) * scale;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dq_acc[e] += ds * __bfloat162float(sK[kr][lane + e * 32]);
                }
            }
        }
        __syncthreads();
    }

    if (q_pos < T) {
        __nv_bfloat16* dq_row = dQ + (((size_t)b * H + h) * T + q_pos) * DH;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            dq_row[lane + e * 32] = __float2bfloat16_rn(dq_acc[e]);
        }
    }
}

template <int DH>
__global__ void k_flash_attn_gqa_bwd_dkdv(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int B, int T, int H, int Hkv
) {
    constexpr int BQ = 32;
    constexpr int BK = 4;
    int k_tile = blockIdx.x;
    int bhkv = blockIdx.y;
    int b = bhkv / Hkv;
    int hkv = bhkv % Hkv;
    int gqa_ratio = H / Hkv;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k_pos = k_tile * BK + warp;

    __shared__ __nv_bfloat16 sQ[BQ][DH];
    __shared__ __nv_bfloat16 sdO[BQ][DH];
    __shared__ float sLSE[BQ];
    __shared__ float sD[BQ];

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * T * DH;

    constexpr int ELEMS = DH / 32;
    float k_reg[ELEMS], v_reg[ELEMS], dk_acc[ELEMS], dv_acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        k_reg[e] = (k_pos < T) ? __bfloat162float(k_head[(size_t)k_pos * DH + lane + e * 32]) : 0.0f;
        v_reg[e] = (k_pos < T) ? __bfloat162float(v_head[(size_t)k_pos * DH + lane + e * 32]) : 0.0f;
        dk_acc[e] = 0.0f;
        dv_acc[e] = 0.0f;
    }
    const float scale = rsqrtf((float)DH);
    int q_start = (k_tile * BK / BQ) * BQ;

    for (int gh = 0; gh < gqa_ratio; ++gh) {
        int h = hkv * gqa_ratio + gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * T * DH;

        for (int q0 = q_start; q0 < T; q0 += BQ) {
            for (int idx = threadIdx.x; idx < BQ * DH; idx += blockDim.x) {
                int qr = idx / DH;
                int qc = idx % DH;
                int g_q = q0 + qr;
                if (g_q < T) {
                    sQ[qr][qc] = q_head[(size_t)g_q * DH + qc];
                    sdO[qr][qc] = dO_bthd[(((size_t)b * T + g_q) * H + h) * DH + qc];
                } else {
                    sQ[qr][qc] = __float2bfloat16_rn(0.0f);
                    sdO[qr][qc] = __float2bfloat16_rn(0.0f);
                }
            }
            /* Compute sLSE and sD for the 32 query rows in this tile */
            for (int qr = warp; qr < BQ; qr += 4) {
                int g_q = q0 + qr;
                float dv = 0.0f;
                if (g_q < T) {
                    const __nv_bfloat16* o_row = O_bthd + (((size_t)b * T + g_q) * H + h) * DH;
                    const __nv_bfloat16* do_row = dO_bthd + (((size_t)b * T + g_q) * H + h) * DH;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        dv += __bfloat162float(do_row[lane + e * 32]) * __bfloat162float(o_row[lane + e * 32]);
                    }
                    dv = warp_reduce_sum(dv);
                    if (lane == 0) {
                        sD[qr] = dv;
                        sLSE[qr] = lse_buf[((size_t)b * H + h) * T + g_q];
                    }
                } else if (lane == 0) {
                    sD[qr] = 0.0f;
                    sLSE[qr] = 0.0f;
                }
            }
            __syncthreads();

            if (k_pos < T) {
                int qr_beg = max(0, k_pos - q0);
                int qr_end = min(BQ, T - q0);
                for (int qr = qr_beg; qr < qr_end; ++qr) {
                    float qk = 0.0f;
                    float dp = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        qk += __bfloat162float(sQ[qr][lane + e * 32]) * k_reg[e];
                        dp += __bfloat162float(sdO[qr][lane + e * 32]) * v_reg[e];
                    }
                    qk = warp_reduce_sum(qk) * scale;
                    dp = warp_reduce_sum(dp);
                    float p = expf(qk - sLSE[qr]);
                    float ds = p * (dp - sD[qr]) * scale;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        dv_acc[e] += p * __bfloat162float(sdO[qr][lane + e * 32]);
                        dk_acc[e] += ds * __bfloat162float(sQ[qr][lane + e * 32]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (k_pos < T) {
        size_t off = (((size_t)b * Hkv + hkv) * T + k_pos) * DH;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            dK[off + lane + e * 32] = __float2bfloat16_rn(dk_acc[e]);
            dV[off + lane + e * 32] = __float2bfloat16_rn(dv_acc[e]);
        }
    }
}

extern "C" int osai_flash_attn_gqa_bwd(
    OsaiCudaCtx* ctx, const void* Q, const void* K, const void* V,
    const void* O_bthd, const float* lse, const void* dO_bthd,
    void* dQ, void* dK, void* dV, int B, int T, int H, int Hkv, int Dh
) {
    dim3 grid_q((T + 3) / 4, B * H);
    dim3 grid_k((T + 3) / 4, B * Hkv);
    if (Dh == 64) {
        k_flash_attn_gqa_bwd_dq<64><<<grid_q, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd, (__nv_bfloat16*)dQ,
            B, T, H, Hkv
        );
        k_flash_attn_gqa_bwd_dkdv<64><<<grid_k, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd, (__nv_bfloat16*)dK, (__nv_bfloat16*)dV,
            B, T, H, Hkv
        );
    } else if (Dh == 128) {
        k_flash_attn_gqa_bwd_dq<128><<<grid_q, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd, (__nv_bfloat16*)dQ,
            B, T, H, Hkv
        );
        k_flash_attn_gqa_bwd_dkdv<128><<<grid_k, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd, (__nv_bfloat16*)dK, (__nv_bfloat16*)dV,
            B, T, H, Hkv
        );
    } else {
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Fused SwiGLU / Model1 SoftSwiGLU (4*tanh(g/4)*sig(g) * 25*tanh(u/25))
 * --------------------------------------------------------------------------- */
__global__ void k_swiglu_fwd(const __nv_bfloat16* gu, __nv_bfloat16* out, int BT, int FF, int use_softcap) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)BT * FF;
    if (idx >= total) return;
    size_t row = idx / FF;
    size_t col = idx % FF;
    float g = __bfloat162float(gu[row * (2 * (size_t)FF) + col]);
    float u = __bfloat162float(gu[row * (2 * (size_t)FF) + FF + col]);
    float sig = 1.0f / (1.0f + expf(-g));
    float y;
    if (use_softcap) {
        float gc = 4.0f * tanhf(g * 0.25f);
        float uc = 25.0f * tanhf(u * 0.04f);
        y = (gc * sig) * uc;
    } else {
        y = (g * sig) * u;
    }
    out[idx] = __float2bfloat16_rn(y);
}

extern "C" int osai_swiglu_fwd(OsaiCudaCtx* ctx, const void* gu, void* out, int BT, int FF, int use_softcap) {
    size_t total = (size_t)BT * FF;
    int blocks = (int)((total + 255) / 256);
    k_swiglu_fwd<<<blocks, 256, 0, ctx->stream>>>((const __nv_bfloat16*)gu, (__nv_bfloat16*)out, BT, FF, use_softcap);
    return 0;
}

__global__ void k_swiglu_bwd(const __nv_bfloat16* gu, const __nv_bfloat16* dout, __nv_bfloat16* dgu, int BT, int FF, int use_softcap) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)BT * FF;
    if (idx >= total) return;
    size_t row = idx / FF;
    size_t col = idx % FF;
    size_t base = row * (2 * (size_t)FF);
    float g = __bfloat162float(gu[base + col]);
    float u = __bfloat162float(gu[base + FF + col]);
    float dy = __bfloat162float(dout[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    float dg, du;
    if (use_softcap) {
        float tg = tanhf(g * 0.25f);
        float gc = 4.0f * tg;
        float dgc = 1.0f - tg * tg;
        float tu = tanhf(u * 0.04f);
        float uc = 25.0f * tu;
        float duc = 1.0f - tu * tu;
        float gsig = gc * sig;
        du = dy * gsig * duc;
        dg = dy * uc * (dgc * sig + gsig * (1.0f - sig));
    } else {
        float gsig = g * sig;
        du = dy * gsig;
        dg = dy * u * (sig + gsig * (1.0f - sig));
    }
    dgu[base + col] = __float2bfloat16_rn(dg);
    dgu[base + FF + col] = __float2bfloat16_rn(du);
}

extern "C" int osai_swiglu_bwd(OsaiCudaCtx* ctx, const void* gu, const void* dout, void* dgu, int BT, int FF, int use_softcap) {
    size_t total = (size_t)BT * FF;
    int blocks = (int)((total + 255) / 256);
    k_swiglu_bwd<<<blocks, 256, 0, ctx->stream>>>((const __nv_bfloat16*)gu, (const __nv_bfloat16*)dout, (__nv_bfloat16*)dgu, BT, FF, use_softcap);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Vectorized Residual Add
 * --------------------------------------------------------------------------- */
__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

extern "C" int osai_add_bf16(OsaiCudaCtx* ctx, const void* a, const void* b, void* y, size_t n) {
    int blocks = (int)((n + 255) / 256);
    k_add_bf16<<<blocks, 256, 0, ctx->stream>>>((const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)y, n);
    return 0;
}

extern "C" int osai_add_inplace_bf16(OsaiCudaCtx* ctx, void* dst, const void* src, size_t n) {
    return osai_add_bf16(ctx, dst, src, dst, n);
}

/* ---------------------------------------------------------------------------
 * Fused Online-Softmax Cross-Entropy + Softcap + In-Place dLogits (Zero Softmax Buffer!)
 * --------------------------------------------------------------------------- */
__global__ void k_fused_ce_fwd_bwd(
    __nv_bfloat16* logits, const uint32_t* targets, float* loss_accum, int BT, int V, float softcap
) {
    int row = blockIdx.x;
    if (row >= BT) return;
    __nv_bfloat16* row_ptr = logits + (size_t)row * V;
    int tgt = (int)targets[row];
    float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    /* Pass 1: online (max, sum_exp) in FP32 */
    float m_local = -1e30f;
    float s_local = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float x = __bfloat162float(row_ptr[v]);
        if (softcap > 0.0f) x = softcap * tanhf(x * inv_sc);
        if (x > m_local) {
            s_local = s_local * expf(m_local - x) + 1.0f;
            m_local = x;
        } else {
            s_local += expf(x - m_local);
        }
    }

    __shared__ float s_m[32];
    __shared__ float s_s[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m_local, offset);
        float os = __shfl_xor_sync(0xffffffffu, s_local, offset);
        float nm = fmaxf(m_local, om);
        s_local = s_local * expf(m_local - nm) + os * expf(om - nm);
        m_local = nm;
    }
    if (lane == 0) { s_m[warp] = m_local; s_s[warp] = s_local; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
        float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, offset);
            float os = __shfl_xor_sync(0xffffffffu, bs, offset);
            float nm = fmaxf(bm, om);
            bs = bs * expf(bm - nm) + os * expf(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            s_m[0] = bm;
            s_s[0] = bm + logf(fmaxf(bs, 1e-12f)); /* full logsumexp */
        }
    }
    __syncthreads();
    float lse = s_s[0];
    float inv_bt = 1.0f / (float)BT;

    /* Pass 2: compute exact loss contribution + overwrite logits with dLogits in-place! */
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float raw = __bfloat162float(row_ptr[v]);
        float x = raw;
        float dcap = 1.0f;
        if (softcap > 0.0f) {
            float t = tanhf(raw * inv_sc);
            x = softcap * t;
            dcap = 1.0f - t * t;
        }
        float p = expf(x - lse);
        if (v == tgt) {
            atomicAdd(loss_accum, (lse - x) * inv_bt);
        }
        float dl = (p - (v == tgt ? 1.0f : 0.0f)) * inv_bt * dcap;
        row_ptr[v] = __float2bfloat16_rn(dl);
    }
}

extern "C" int osai_fused_ce_fwd_bwd(
    OsaiCudaCtx* ctx, void* logits_bf16, const uint32_t* targets, float* loss_out_f32,
    int BT, int V, float softcap
) {
    CUDA_CHECK(cudaMemsetAsync(loss_out_f32, 0, sizeof(float), ctx->stream));
    k_fused_ce_fwd_bwd<<<BT, 256, 0, ctx->stream>>>((__nv_bfloat16*)logits_bf16, targets, loss_out_f32, BT, V, softcap);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Zero-Host-Sync Device-Side Grad Norm Clipping + Stochastic-BF16 Cautious AdamW
 * --------------------------------------------------------------------------- */
__global__ void k_accum_grad_norm_sq(const __nv_bfloat16* __restrict__ g, float* __restrict__ norm_sq, size_t n) {
    float s = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)g) & 15u) == 0u && n >= 8u) {
        const size_t n8 = n >> 3;
        const uint4* g4 = reinterpret_cast<const uint4*>(g);
        for (size_t i = idx; i < n8; i += stride) {
            uint4 raw = __ldg(g4 + i);
            __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
            __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
            float2 f0 = __bfloat1622float2(p0);
            float2 f1 = __bfloat1622float2(p1);
            float2 f2 = __bfloat1622float2(p2);
            float2 f3 = __bfloat1622float2(p3);
            s = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, s));
            s = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, s));
            s = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, s));
            s = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, s));
        }
        const size_t tail0 = n8 << 3;
        for (size_t i = tail0 + idx; i < n; i += stride) {
            float v = __bfloat162float(g[i]);
            s = fmaf(v, v, s);
        }
    } else {
        for (size_t i = idx; i < n; i += stride) {
            float v = __bfloat162float(g[i]);
            s = fmaf(v, v, s);
        }
    }
    s = warp_reduce_sum(s);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(norm_sq, v);
    }
}

extern "C" int osai_accum_grad_norm_sq(OsaiCudaCtx* ctx, const void* grad_bf16, float* norm_sq_f32, size_t n) {
    if (n == 0u) return 0;
    const size_t units = ((((uintptr_t)grad_bf16) & 15u) == 0u && n >= 8u) ? ((n + 7u) >> 3) : n;
    size_t blocks_sz = (units + 255u) / 256u;
    int blocks = (int)(blocks_sz < 2048u ? blocks_sz : 2048u);
    if (blocks < 1) blocks = 1;
    k_accum_grad_norm_sq<<<blocks, 256, 0, ctx->stream>>>((const __nv_bfloat16*)grad_bf16, norm_sq_f32, n);
    return 0;
}

__global__ void k_compute_clip_scale(const float* norm_sq, float* clip_scale, float max_norm) {
    float gn = sqrtf(fmaxf(*norm_sq, 0.0f));
    *clip_scale = (max_norm > 0.0f && gn > max_norm) ? (max_norm / (gn + 1e-6f)) : 1.0f;
}

extern "C" int osai_compute_clip_scale(OsaiCudaCtx* ctx, const float* norm_sq_f32, float* clip_scale_f32, float max_norm) {
    k_compute_clip_scale<<<1, 1, 0, ctx->stream>>>(norm_sq_f32, clip_scale_f32, max_norm);
    return 0;
}

__global__ void k_inc_u32_dev(uint32_t* counter) {
    *counter += 1u;
}

extern "C" int osai_inc_u32_dev(OsaiCudaCtx* ctx, uint32_t* counter_dev) {
    k_inc_u32_dev<<<1, 1, 0, ctx->stream>>>(counter_dev);
    return 0;
}

__global__ void k_stochastic_bf16_adamw(
    __nv_bfloat16* w, const __nv_bfloat16* g, __nv_bfloat16* m, __nv_bfloat16* v,
    const float* clip_scale_dev, const uint32_t* step_counter_dev, size_t n,
    float lr, float beta1, float beta2, float eps, float wd, uint32_t param_salt
) {
    float cscale = clip_scale_dev ? *clip_scale_dev : 1.0f;
    uint32_t step_idx = step_counter_dev ? (*step_counter_dev) : 1u;
    if (step_idx == 0u) step_idx = 1u;
    float inv_bc1 = 1.0f / fmaxf(1.0f - powf(beta1, (float)step_idx), 1e-6f);
    float inv_bc2 = 1.0f / fmaxf(1.0f - powf(beta2, (float)step_idx), 1e-6f);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;
    for (size_t i = idx; i < n; i += stride) {
        float wv = __bfloat162float(w[i]);
        float gv = __bfloat162float(g[i]) * cscale;
        float mv = beta1 * __bfloat162float(m[i]) + (1.0f - beta1) * gv;
        float vv = beta2 * __bfloat162float(v[i]) + (1.0f - beta2) * gv * gv;
        float m_hat = mv * inv_bc1;
        float v_hat = vv * inv_bc2;
        float upd = m_hat / (sqrtf(fmaxf(v_hat, 0.0f)) + eps);
        /* Cautious weight decay: only decay when update aligns with weight sign */
        float wd_mask = (upd * wv > 0.0f) ? 1.0f : 0.0f;
        float w_new = wv - lr * (upd + wd * wd_mask * wv);
        uint32_t r = philox_hash((uint32_t)i, seed_base);
        w[i] = fp32_to_bf16_sr(w_new, r);
        m[i] = __float2bfloat16_rn(mv);
        v[i] = __float2bfloat16_rn(vv);
    }
}

extern "C" int osai_stochastic_bf16_adamw_step(
    OsaiCudaCtx* ctx, void* weight_bf16, const void* grad_bf16, void* m_bf16, void* v_bf16,
    const float* clip_scale_dev, const uint32_t* step_counter_dev, size_t n,
    float lr, float beta1, float beta2, float eps, float wd, uint32_t param_salt
) {
    int blocks = (int)fmin((double)((n + 255) / 256), 1024.0);
    k_stochastic_bf16_adamw<<<blocks, 256, 0, ctx->stream>>>(
        (__nv_bfloat16*)weight_bf16, (const __nv_bfloat16*)grad_bf16,
        (__nv_bfloat16*)m_bf16, (__nv_bfloat16*)v_bf16,
        clip_scale_dev, step_counter_dev, n, lr, beta1, beta2, eps, wd, param_salt
    );
    return 0;
}

extern "C" int osai_bf16_l2_checksum(OsaiCudaCtx* ctx, const void* ptr, size_t n, float* out_sum_sq_f32) {
    CUDA_CHECK(cudaMemsetAsync(out_sum_sq_f32, 0, sizeof(float), ctx->stream));
    return osai_accum_grad_norm_sq(ctx, ptr, out_sum_sq_f32, n);
}
