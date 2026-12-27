#ifndef OSAI_DIST_H
#define OSAI_DIST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsaiDistCtx OsaiDistCtx;

typedef struct OsaiNvmlSample {
    int32_t valid;              /* 1 if NVML query succeeded, 0 otherwise */
    int32_t device_id;
    float power_watts;
    float temp_c;
    uint32_t sm_clock_mhz;
    uint32_t mem_clock_mhz;
    uint32_t gpu_util_pct;
    uint32_t mem_util_pct;
    uint64_t mem_used_bytes;
    uint64_t mem_total_bytes;
    uint64_t throttle_reasons;
    uint64_t ecc_uncorrected;
} OsaiNvmlSample;

/* Initialize distributed context + dedicated comm_stream and async copy_stream on `local_rank`.
 *   - If `world_size <= 1`: succeeds immediately with zero NCCL requirement (single-rank mode,
 *     still creates comm_stream, copy_stream, and sync events for async data/checkpoint overlap!).
 *   - If `world_size > 1`: dynamically loads libnccl.so.2 (or libnccl.so), coordinates ncclUniqueId
 *     via `rendezvous_file` (rank 0 writes atomically via .tmp+rename; ranks 1..N poll up to 30s),
 *     and calls ncclCommInitRank. Returns NULL on failure. */
OsaiDistCtx* osai_dist_init(
    int rank,
    int local_rank,
    int world_size,
    const char* rendezvous_file
);

void osai_dist_destroy(OsaiDistCtx* dctx);

int osai_dist_rank(const OsaiDistCtx* dctx);
int osai_dist_local_rank(const OsaiDistCtx* dctx);
int osai_dist_world_size(const OsaiDistCtx* dctx);
int osai_dist_has_nccl(const OsaiDistCtx* dctx);

/* Dedicated async streams (cast to void* matching cudaStream_t) */
void* osai_dist_get_comm_stream(OsaiDistCtx* dctx);
void* osai_dist_get_copy_stream(OsaiDistCtx* dctx);

/* Zero-host-sync cross-stream CUDA event dependencies */
int osai_dist_record_compute_ready(OsaiDistCtx* dctx, void* compute_stream);
int osai_dist_comm_wait_compute(OsaiDistCtx* dctx);
int osai_dist_record_comm_done(OsaiDistCtx* dctx);
int osai_dist_compute_wait_comm(OsaiDistCtx* dctx, void* compute_stream);

/* Async H2D / D2H on dedicated copy_stream with event sync to compute_stream */
int osai_dist_async_h2d(OsaiDistCtx* dctx, void* dst_dev, const void* src_pinned, size_t bytes);
int osai_dist_async_d2h(OsaiDistCtx* dctx, void* dst_pinned, const void* src_dev, size_t bytes);
int osai_dist_compute_wait_copy(OsaiDistCtx* dctx, void* compute_stream);
int osai_dist_copy_wait_compute(OsaiDistCtx* dctx, void* compute_stream);
int osai_dist_sync_copy(OsaiDistCtx* dctx);

/* Collective ops (all no-ops returning 0 when world_size <= 1):
 *   - average != 0 divides by world_size (using ncclAvg if supported, else ncclSum + vectorized BF16/FP32 scale kernel!).
 *   - All run on dctx->comm_stream (or `stream_override` if non-NULL). */
int osai_dist_allreduce_bf16(OsaiDistCtx* dctx, void* buf_bf16, size_t elem_count, int average, void* stream_override);
int osai_dist_allreduce_f32(OsaiDistCtx* dctx, float* buf_f32, size_t elem_count, int average, void* stream_override);
int osai_dist_broadcast_bytes(OsaiDistCtx* dctx, void* buf, size_t bytes, int root_rank, void* stream_override);
int osai_dist_allgather_bf16(OsaiDistCtx* dctx, const void* send_bf16, void* recv_bf16, size_t send_count, void* stream_override);
int osai_dist_reducescatter_bf16(OsaiDistCtx* dctx, const void* send_bf16, void* recv_bf16, size_t recv_count, int average, void* stream_override);

/* Chunked overlapped AllReduce over a large contiguous gradient slab (splits into `bucket_elems`
 * chunks inside ncclGroupStart/ncclGroupEnd on comm_stream for optimal NVLink/IB pipelining). */
int osai_dist_allreduce_bucketed_bf16(
    OsaiDistCtx* dctx,
    void* buf_bf16,
    size_t total_elems,
    size_t bucket_elems,
    int average,
    void* stream_override
);

/* Vectorized device-side scale kernels (used for post-sum averaging & gradient scaling) */
int osai_dist_scale_bf16(void* stream, void* buf_bf16, size_t elem_count, float scale);
int osai_dist_scale_f32(void* stream, float* buf_f32, size_t elem_count, float scale);

/* Zero-Python live NVML telemetry via runtime dlopen("libnvidia-ml.so.1").
 * Safe to call repeatedly (~50 us, caches nvmlInit_v2 & device handles lock-free). */
int osai_nvml_sample(int device_id, OsaiNvmlSample* out);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_DIST_H */
