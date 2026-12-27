//! Direct Zero-Overhead C-ABI Bindings from Zig to Zeller's Rust Async Token-Shard Loader.
//! Matches `loaders/rust/include/zeller_loader.h` verbatim.

pub const ZellerLoader = opaque {};

pub extern "C" fn zeller_loader_create(
    shard_paths: [*]const [*:0]const u8,
    num_shards: usize,
    batch: usize,
    seq: usize,
    ring_depth: usize,
    seed: u64,
) ?*ZellerLoader;

pub extern "C" fn zeller_loader_create_sharded(
    shard_paths: [*]const [*:0]const u8,
    num_shards: usize,
    batch: usize,
    seq: usize,
    ring_depth: usize,
    seed: u64,
    rank: usize,
    world_size: usize,
    start_batch: u64,
) ?*ZellerLoader;

pub extern "C" fn zeller_loader_next_batch(
    loader: *ZellerLoader,
    out_input_ids: [*]u32,
    out_target_ids: [*]u32,
) c_int;

pub extern "C" fn zeller_loader_stats(
    loader: *const ZellerLoader,
    batches_served: ?*u64,
    tokens_served: ?*u64,
    stall_ns: ?*u64,
) void;

pub extern "C" fn zeller_loader_destroy(loader: ?*ZellerLoader) void;
