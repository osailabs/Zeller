#ifndef ZELLER_LOADER_H
#define ZELLER_LOADER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ZellerLoader ZellerLoader;

/*
 * Status codes returned by zeller_loader_next_batch:
 *   0 - success
 *   1 - invalid argument (null pointer or overlapping output buffers)
 *   2 - prefetcher stopped or encountered an I/O error
 *   3 - internal panic caught at the FFI boundary
 */

/*
 * Create a streaming token-shard prefetcher backed by a dedicated background OS
 * thread and a pre-allocated ring buffer of `ring_depth` 128-byte-aligned slots.
 *
 * Each entry in `shard_paths` may be either:
 *   - a path to a raw little-endian uint32_t token `.bin` shard file, or
 *   - a path to a directory, which is scanned (sorted lexicographically) for
 *     `*.bin` shard files.
 *
 * If `ring_depth` is 0, it defaults to 8.
 * Returns NULL on invalid arguments, missing/unreadable/undersized shards, or
 * allocation/thread-spawn failure.
 */
ZellerLoader* zeller_loader_create(
    const char* const* shard_paths,
    size_t num_shards,
    size_t batch,
    size_t seq,
    size_t ring_depth,
    uint64_t seed
);

/*
 * Copy one ready batch (`batch * seq` uint32_t elements into each of
 * `out_input_ids` and `out_target_ids`) from the ring buffer and wake the
 * background prefetcher.
 *
 * For each sequence row `b` in `[0, batch)` and position `t` in `[0, seq)`:
 *   out_input_ids[b * seq + t]  = tokens[offset_b + t]
 *   out_target_ids[b * seq + t] = tokens[offset_b + t + 1]
 *
 * Returns 0 on success, non-zero on error/null/stopped.
 */
int zeller_loader_next_batch(
    ZellerLoader* loader,
    uint32_t* out_input_ids,
    uint32_t* out_target_ids
);

/*
 * Snapshot loader counters into any non-NULL output pointers.
 * If `loader` is NULL, writes 0 to any non-NULL output pointers.
 */
void zeller_loader_stats(
    const ZellerLoader* loader,
    uint64_t* batches_served,
    uint64_t* tokens_served,
    uint64_t* stall_ns
);

/*
 * Signal the background prefetcher to stop, join its thread cleanly, and free
 * all loader resources. Passing NULL is a safe no-op.
 */
void zeller_loader_destroy(ZellerLoader* loader);

#ifdef __cplusplus
}
#endif

#endif /* ZELLER_LOADER_H */
