//! Zero-Python async token-shard prefetcher and ring-buffer data loader for Zeller.
//!
//! Reads raw little-endian `u32` token `.bin` shard files (or scans directories
//! for `*.bin` files) on a dedicated background OS thread and continuously fills
//! a pre-allocated ring buffer of 128-byte-aligned `(input_ids, target_ids)` slots
//! using a deterministic `xorshift64*` shard/window sampler.

use std::alloc::{self, Layout};
use std::collections::VecDeque;
use std::ffi::CStr;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::mem;
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const DEFAULT_RING_DEPTH: usize = 8;
const SLOT_ALIGNMENT: usize = 128;
const MAX_OPEN_FILES: usize = 64;

const STATUS_OK: c_int = 0;
const STATUS_INVALID_ARG: c_int = 1;
const STATUS_STOPPED_OR_ERROR: c_int = 2;
const STATUS_PANIC: c_int = 3;

/// Heap buffer of `u32` elements aligned to 128 bytes.
struct AlignedU32Buf {
    ptr: NonNull<u32>,
    len: usize,
    layout: Layout,
}

impl AlignedU32Buf {
    fn new_zeroed(len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "aligned buffer length must be non-zero",
            ));
        }
        let byte_len = len
            .checked_mul(mem::size_of::<u32>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "buffer size overflow"))?;
        let layout = Layout::from_size_align(byte_len, SLOT_ALIGNMENT).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "invalid aligned buffer layout")
        })?;
        // SAFETY: `layout.size() > 0` because `len > 0` and `size_of::<u32>() == 4`.
        let raw = unsafe { alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<u32>()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                "failed to allocate 128-byte-aligned slot buffer",
            )
        })?;
        Ok(Self { ptr, len, layout })
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized `u32` elements for `&self`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` initialized `u32` elements.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[cfg(test)]
    #[inline]
    fn as_ptr(&self) -> *const u32 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedU32Buf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
        unsafe {
            alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout);
        }
    }
}

// SAFETY: `AlignedU32Buf` exclusively owns its heap allocation, identical to `Box<[u32]>`.
unsafe impl Send for AlignedU32Buf {}
// SAFETY: Shared references only expose immutable `&[u32]` access.
unsafe impl Sync for AlignedU32Buf {}

/// A single pre-allocated ring-buffer slot containing 128-byte-aligned inputs and targets.
#[repr(C, align(128))]
struct Slot {
    inputs: AlignedU32Buf,
    targets: AlignedU32Buf,
}

impl Slot {
    fn new(tokens_per_batch: usize) -> io::Result<Self> {
        Ok(Self {
            inputs: AlignedU32Buf::new_zeroed(tokens_per_batch)?,
            targets: AlignedU32Buf::new_zeroed(tokens_per_batch)?,
        })
    }
}

/// Deterministic `xorshift64*` PRNG with splitmix64 seed conditioning.
#[derive(Clone, Debug)]
struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self {
            state: if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Unbiased Lemire range reduction in `[0, upper)`.
    #[inline]
    fn next_u64_bound(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        if upper == 1 {
            return 0;
        }
        let mut x = self.next_u64();
        let mut m = u128::from(x) * u128::from(upper);
        let mut l = m as u64;
        if l < upper {
            let t = upper.wrapping_neg() % upper;
            while l < t {
                x = self.next_u64();
                m = u128::from(x) * u128::from(upper);
                l = m as u64;
            }
        }
        (m >> 64) as u64
    }

    #[inline]
    fn next_usize_bound(&mut self, upper: usize) -> usize {
        self.next_u64_bound(upper as u64) as usize
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize_bound(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Debug)]
struct ShardMeta {
    path: PathBuf,
    num_windows: u64,
}

/// Epoch-wrapping deterministic shard and window sampler.
struct ShardSampler {
    rng: XorShift64Star,
    window_counts: Vec<u64>,
    shard_order: Vec<usize>,
    shard_cursor: usize,
}

impl ShardSampler {
    fn new(shards: &[ShardMeta], seed: u64) -> Self {
        let mut rng = XorShift64Star::new(seed);
        let window_counts = shards.iter().map(|s| s.num_windows).collect();
        let mut shard_order: Vec<usize> = (0..shards.len()).collect();
        rng.shuffle(&mut shard_order);
        Self {
            rng,
            window_counts,
            shard_order,
            shard_cursor: 0,
        }
    }

    #[inline]
    fn next_window(&mut self) -> (usize, u64) {
        if self.shard_cursor >= self.shard_order.len() {
            self.rng.shuffle(&mut self.shard_order);
            self.shard_cursor = 0;
        }
        let shard_idx = self.shard_order[self.shard_cursor];
        self.shard_cursor += 1;
        let offset = self.rng.next_u64_bound(self.window_counts[shard_idx]);
        (shard_idx, offset)
    }

    #[inline]
    fn skip_windows(&mut self, count: u64) {
        for _ in 0..count {
            let _ = self.next_window();
        }
    }
}

struct CachedFile {
    shard_idx: usize,
    file: File,
    last_used: u64,
}

/// Small bounded open-file LRU cache so arbitrarily many shards stay under OS fd limits.
struct ShardFileCache {
    paths: Vec<PathBuf>,
    entries: Vec<CachedFile>,
    clock: u64,
}

impl ShardFileCache {
    fn new(shards: &[ShardMeta]) -> Self {
        let cap = shards.len().min(MAX_OPEN_FILES);
        Self {
            paths: shards.iter().map(|s| s.path.clone()).collect(),
            entries: Vec::with_capacity(cap),
            clock: 0,
        }
    }

    fn read_exact_at(&mut self, shard_idx: usize, byte_offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;

        let pos = if let Some(existing) = self.entries.iter().position(|e| e.shard_idx == shard_idx) {
            existing
        } else {
            let file = File::open(&self.paths[shard_idx])?;
            if self.entries.len() >= MAX_OPEN_FILES {
                let lru_idx = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.entries.swap_remove(lru_idx);
            }
            self.entries.push(CachedFile {
                shard_idx,
                file,
                last_used: tick,
            });
            self.entries.len() - 1
        };

        let entry = &mut self.entries[pos];
        entry.last_used = tick;
        entry.file.seek(SeekFrom::Start(byte_offset))?;
        entry.file.read_exact(buf)
    }
}

struct RingState {
    ready: VecDeque<Slot>,
    free: VecDeque<Slot>,
    stop: bool,
    error: Option<String>,
}

struct Shared {
    state: Mutex<RingState>,
    not_empty: Condvar,
    not_full: Condvar,
    batches_served: AtomicU64,
    stall_ns: AtomicU64,
}

/// Opaque loader handle exposed across the C ABI.
pub struct ZellerLoader {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    tokens_per_batch: usize,
    batch_byte_len: usize,
}

fn expand_shard_paths(inputs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let mut resolved = Vec::new();
    for path in inputs {
        let meta = fs::metadata(path)?;
        if meta.is_dir() {
            let mut dir_shards = Vec::new();
            for entry in fs::read_dir(path)? {
                let entry_path = entry?.path();
                if entry_path.is_file()
                    && entry_path.extension().and_then(|e| e.to_str()) == Some("bin")
                {
                    dir_shards.push(entry_path);
                }
            }
            if dir_shards.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("directory contains no .bin shards: {}", path.display()),
                ));
            }
            dir_shards.sort();
            resolved.extend(dir_shards);
        } else if meta.is_file() {
            resolved.push(path.clone());
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("shard path is neither a file nor directory: {}", path.display()),
            ));
        }
    }
    if resolved.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no shard files provided",
        ));
    }
    Ok(resolved)
}

fn validate_shards(paths: Vec<PathBuf>, seq: usize) -> io::Result<Vec<ShardMeta>> {
    let min_tokens = (seq as u64)
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seq overflow"))?;
    let mut shards = Vec::with_capacity(paths.len());
    for path in paths {
        let len_bytes = fs::metadata(&path)?.len();
        if len_bytes % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "shard byte length ({len_bytes}) is not a multiple of 4: {}",
                    path.display()
                ),
            ));
        }
        let num_tokens = len_bytes / 4;
        if num_tokens < min_tokens {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "shard has {num_tokens} tokens, need at least {min_tokens}: {}",
                    path.display()
                ),
            ));
        }
        shards.push(ShardMeta {
            path,
            num_windows: num_tokens - (seq as u64),
        });
    }
    Ok(shards)
}

fn fill_slot(
    sampler: &mut ShardSampler,
    file_cache: &mut ShardFileCache,
    scratch: &mut [u8],
    slot: &mut Slot,
    batch: usize,
    seq: usize,
    skip_before: u64,
    skip_after: u64,
) -> io::Result<()> {
    let inputs = slot.inputs.as_mut_slice();
    let targets = slot.targets.as_mut_slice();
    debug_assert_eq!(scratch.len(), (seq + 1) * 4);

    if skip_before > 0 {
        sampler.skip_windows(skip_before);
    }

    for b in 0..batch {
        let (shard_idx, token_offset) = sampler.next_window();
        let byte_offset = token_offset
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "token offset overflow"))?;
        file_cache.read_exact_at(shard_idx, byte_offset, scratch)?;

        let row_start = b * seq;
        let input_row = &mut inputs[row_start..row_start + seq];
        let target_row = &mut targets[row_start..row_start + seq];

        let mut prev = u32::from_le_bytes([scratch[0], scratch[1], scratch[2], scratch[3]]);
        for t in 0..seq {
            let off = (t + 1) * 4;
            let next = u32::from_le_bytes([
                scratch[off],
                scratch[off + 1],
                scratch[off + 2],
                scratch[off + 3],
            ]);
            input_row[t] = prev;
            target_row[t] = next;
            prev = next;
        }
    }

    if skip_after > 0 {
        sampler.skip_windows(skip_after);
    }
    Ok(())
}

fn prefetch_loop(
    shared: Arc<Shared>,
    mut sampler: ShardSampler,
    mut file_cache: ShardFileCache,
    batch: usize,
    seq: usize,
    scratch_bytes: usize,
    skip_before: u64,
    skip_after: u64,
) {
    let mut scratch = vec![0u8; scratch_bytes];
    loop {
        let mut slot = {
            let mut state = match shared.state.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            while !state.stop && state.free.is_empty() {
                state = match shared.not_full.wait(state) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            if state.stop {
                return;
            }
            match state.free.pop_front() {
                Some(s) => s,
                None => continue,
            }
        };

        let result = fill_slot(
            &mut sampler,
            &mut file_cache,
            &mut scratch,
            &mut slot,
            batch,
            seq,
            skip_before,
            skip_after,
        );

        let mut state = match shared.state.lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        match result {
            Ok(()) => {
                if state.stop {
                    state.free.push_back(slot);
                    return;
                }
                state.ready.push_back(slot);
                shared.not_empty.notify_one();
            }
            Err(err) => {
                state.free.push_back(slot);
                state.error = Some(err.to_string());
                state.stop = true;
                shared.not_empty.notify_all();
                return;
            }
        }
    }
}

impl ZellerLoader {
    fn create_sharded(
        input_paths: &[PathBuf],
        batch: usize,
        seq: usize,
        ring_depth: usize,
        seed: u64,
        rank: usize,
        world_size: usize,
        start_batch: u64,
    ) -> io::Result<Self> {
        if batch == 0 || seq == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "batch and seq must be non-zero",
            ));
        }
        if world_size == 0 || rank >= world_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid distributed rank or world_size",
            ));
        }
        let batch_u64 = u64::try_from(batch)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "batch overflow"))?;
        let rank_u64 = u64::try_from(rank)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "rank overflow"))?;
        let world_u64 = u64::try_from(world_size)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "world_size overflow"))?;
        let global_windows_per_batch = world_u64
            .checked_mul(batch_u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "global batch overflow"))?;
        let init_skip_windows = start_batch
            .checked_mul(global_windows_per_batch)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "start_batch skip overflow"))?;
        let skip_before = rank_u64
            .checked_mul(batch_u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "rank skip overflow"))?;
        let skip_after = (world_u64 - 1 - rank_u64)
            .checked_mul(batch_u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "tail skip overflow"))?;

        let tokens_per_batch = batch
            .checked_mul(seq)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch * seq overflow"))?;
        let batch_byte_len = tokens_per_batch
            .checked_mul(mem::size_of::<u32>())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch byte size overflow"))?;
        let scratch_bytes = seq
            .checked_add(1)
            .and_then(|n| n.checked_mul(mem::size_of::<u32>()))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "sequence size overflow"))?;

        let effective_depth = if ring_depth == 0 {
            DEFAULT_RING_DEPTH
        } else {
            ring_depth
        };

        let resolved = expand_shard_paths(input_paths)?;
        let shards = validate_shards(resolved, seq)?;

        let mut free = VecDeque::with_capacity(effective_depth);
        for _ in 0..effective_depth {
            free.push_back(Slot::new(tokens_per_batch)?);
        }
        let ready = VecDeque::with_capacity(effective_depth);

        let shared = Arc::new(Shared {
            state: Mutex::new(RingState {
                ready,
                free,
                stop: false,
                error: None,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            batches_served: AtomicU64::new(0),
            stall_ns: AtomicU64::new(0),
        });

        let mut sampler = ShardSampler::new(&shards, seed);
        if init_skip_windows > 0 {
            sampler.skip_windows(init_skip_windows);
        }
        let file_cache = ShardFileCache::new(&shards);
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("zeller-prefetch".to_string())
            .spawn(move || {
                prefetch_loop(
                    worker_shared,
                    sampler,
                    file_cache,
                    batch,
                    seq,
                    scratch_bytes,
                    skip_before,
                    skip_after,
                )
            })?;

        Ok(Self {
            shared,
            worker: Some(worker),
            tokens_per_batch,
            batch_byte_len,
        })
    }

    fn take_ready_slot(&self) -> Option<Slot> {
        let mut state = self.shared.state.lock().ok()?;
        if state.ready.is_empty() && !state.stop {
            let wait_start = Instant::now();
            while state.ready.is_empty() && !state.stop {
                state = self.shared.not_empty.wait(state).ok()?;
            }
            let elapsed = wait_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.shared.stall_ns.fetch_add(elapsed, Ordering::Relaxed);
        }
        state.ready.pop_front()
    }

    fn return_free_slot(&self, slot: Slot) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.free.push_back(slot);
            self.shared.not_full.notify_one();
        }
    }

    fn shutdown(&mut self) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.stop = true;
            self.shared.not_full.notify_all();
            self.shared.not_empty.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ZellerLoader {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn cstr_to_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(OsStr::from_bytes(cstr.to_bytes())))
    }
    #[cfg(not(unix))]
    {
        cstr.to_str().ok().map(PathBuf::from)
    }
}

fn collect_paths(shard_paths: *const *const c_char, num_shards: usize) -> Option<Vec<PathBuf>> {
    if shard_paths.is_null() || num_shards == 0 {
        return None;
    }
    let mut paths = Vec::with_capacity(num_shards);
    for i in 0..num_shards {
        // SAFETY: Caller guarantees `shard_paths` points to `num_shards` valid pointers.
        let c_ptr = unsafe { *shard_paths.add(i) };
        paths.push(cstr_to_path(c_ptr)?);
    }
    Some(paths)
}

#[inline]
fn buffers_overlap(a: *const u32, b: *const u32, byte_len: usize) -> Option<bool> {
    let a_start = a as usize;
    let b_start = b as usize;
    let a_end = a_start.checked_add(byte_len)?;
    let b_end = b_start.checked_add(byte_len)?;
    Some(a_start < b_end && b_start < a_end)
}

/// Create a streaming token-shard prefetcher backed by a background OS thread
/// and a ring buffer of `ring_depth` 128-byte-aligned slots.
///
/// # Safety
/// - `shard_paths` must point to a readable array of `num_shards` non-null,
///   NUL-terminated C string paths.
/// - The returned pointer (if non-null) must be freed exactly once via
///   [`zeller_loader_destroy`].
#[no_mangle]
pub extern "C" fn zeller_loader_create(
    shard_paths: *const *const c_char,
    num_shards: usize,
    batch: usize,
    seq: usize,
    ring_depth: usize,
    seed: u64,
) -> *mut ZellerLoader {
    zeller_loader_create_sharded(shard_paths, num_shards, batch, seq, ring_depth, seed, 0, 1, 0)
}

/// Create a deterministic multi-rank sharded & fast-forward resumable streaming
/// token-shard prefetcher.
///
/// # Safety
/// - `shard_paths` must point to a readable array of `num_shards` non-null,
///   NUL-terminated C string paths.
/// - The returned pointer (if non-null) must be freed exactly once via
///   [`zeller_loader_destroy`].
#[no_mangle]
pub extern "C" fn zeller_loader_create_sharded(
    shard_paths: *const *const c_char,
    num_shards: usize,
    batch: usize,
    seq: usize,
    ring_depth: usize,
    seed: u64,
    rank: usize,
    world_size: usize,
    start_batch: u64,
) -> *mut ZellerLoader {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let paths = collect_paths(shard_paths, num_shards)?;
        match ZellerLoader::create_sharded(
            &paths,
            batch,
            seq,
            ring_depth,
            seed,
            rank,
            world_size,
            start_batch,
        ) {
            Ok(loader) => Some(Box::into_raw(Box::new(loader))),
            Err(_) => None,
        }
    }));
    match result {
        Ok(Some(ptr)) => ptr,
        Ok(None) | Err(_) => ptr::null_mut(),
    }
}

/// Copy one ready batch (`batch * seq` `u32` tokens each) from the ring buffer
/// into `out_input_ids` and `out_target_ids`, waking the background prefetcher.
///
/// Returns `0` on success, or non-zero on error/null/stopped.
///
/// # Safety
/// - `loader`, if non-null, must be a live pointer returned by [`zeller_loader_create`].
/// - `out_input_ids` and `out_target_ids` must each point to non-overlapping writable
///   memory of at least `batch * seq` `uint32_t` elements.
#[no_mangle]
pub extern "C" fn zeller_loader_next_batch(
    loader: *mut ZellerLoader,
    out_input_ids: *mut u32,
    out_target_ids: *mut u32,
) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if loader.is_null() || out_input_ids.is_null() || out_target_ids.is_null() {
            return STATUS_INVALID_ARG;
        }
        // SAFETY: Caller guarantees `loader` is valid and live for the duration of this call.
        let loader_ref = unsafe { &*loader };
        match buffers_overlap(out_input_ids, out_target_ids, loader_ref.batch_byte_len) {
            Some(false) => {}
            Some(true) | None => return STATUS_INVALID_ARG,
        }

        let slot = match loader_ref.take_ready_slot() {
            Some(s) => s,
            None => return STATUS_STOPPED_OR_ERROR,
        };

        // SAFETY: `slot` buffers hold exactly `batch_byte_len` readable bytes,
        // `out_input_ids` and `out_target_ids` are non-null, non-overlapping, and
        // caller guarantees capacity for `batch_byte_len` bytes each.
        unsafe {
            ptr::copy_nonoverlapping(
                slot.inputs.as_slice().as_ptr().cast::<u8>(),
                out_input_ids.cast::<u8>(),
                loader_ref.batch_byte_len,
            );
            ptr::copy_nonoverlapping(
                slot.targets.as_slice().as_ptr().cast::<u8>(),
                out_target_ids.cast::<u8>(),
                loader_ref.batch_byte_len,
            );
        }

        loader_ref.return_free_slot(slot);
        loader_ref.shared.batches_served.fetch_add(1, Ordering::Release);
        STATUS_OK
    }));

    result.unwrap_or(STATUS_PANIC)
}

/// Snapshot loader counters into any non-null output pointers.
///
/// # Safety
/// - `loader`, if non-null, must be a live pointer returned by [`zeller_loader_create`].
/// - Each non-null output pointer must be valid and writable for a `uint64_t`.
#[no_mangle]
pub extern "C" fn zeller_loader_stats(
    loader: *const ZellerLoader,
    batches_served: *mut u64,
    tokens_served: *mut u64,
    stall_ns: *mut u64,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if loader.is_null() {
            unsafe {
                if !batches_served.is_null() {
                    *batches_served = 0;
                }
                if !tokens_served.is_null() {
                    *tokens_served = 0;
                }
                if !stall_ns.is_null() {
                    *stall_ns = 0;
                }
            }
            return;
        }
        // SAFETY: Caller guarantees `loader` is valid and live for the duration of this call.
        let loader_ref = unsafe { &*loader };
        let batches = loader_ref.shared.batches_served.load(Ordering::Acquire);
        let tokens = batches.saturating_mul(loader_ref.tokens_per_batch as u64);
        let stall = loader_ref.shared.stall_ns.load(Ordering::Relaxed);
        unsafe {
            if !batches_served.is_null() {
                *batches_served = batches;
            }
            if !tokens_served.is_null() {
                *tokens_served = tokens;
            }
            if !stall_ns.is_null() {
                *stall_ns = stall;
            }
        }
    }));
}

/// Signal the background prefetcher to stop, join its thread cleanly, and free
/// all loader resources. Passing NULL is a safe no-op.
///
/// # Safety
/// - `loader`, if non-null, must have been returned by [`zeller_loader_create`]
///   and must not be used after this call.
#[no_mangle]
pub extern "C" fn zeller_loader_destroy(loader: *mut ZellerLoader) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if loader.is_null() {
            return;
        }
        // SAFETY: Caller transfers exclusive ownership back to free the Box and join the thread.
        let mut boxed = unsafe { Box::from_raw(loader) };
        boxed.shutdown();
        drop(boxed);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "zeller_loader_test_{}_{}_{}",
                label,
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("failed to create temp test dir");
            Self { path }
        }

        fn write_shard(&self, name: &str, tokens: &[u32]) -> PathBuf {
            let file_path = self.path.join(name);
            let mut f = File::create(&file_path).expect("failed to create shard file");
            let mut bytes = Vec::with_capacity(tokens.len() * 4);
            for &tok in tokens {
                bytes.extend_from_slice(&tok.to_le_bytes());
            }
            f.write_all(&bytes).expect("failed to write shard tokens");
            file_path
        }

        fn write_raw(&self, name: &str, raw: &[u8]) -> PathBuf {
            let file_path = self.path.join(name);
            fs::write(&file_path, raw).expect("failed to write raw file");
            file_path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn path_to_cstring(p: &std::path::Path) -> CString {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            CString::new(p.as_os_str().as_bytes()).expect("path contains interior NUL")
        }
        #[cfg(not(unix))]
        {
            CString::new(p.to_str().expect("non-utf8 path")).expect("path contains interior NUL")
        }
    }

    fn create_loader_c(
        paths: &[PathBuf],
        batch: usize,
        seq: usize,
        ring_depth: usize,
        seed: u64,
    ) -> *mut ZellerLoader {
        let cstrings: Vec<CString> = paths.iter().map(|p| path_to_cstring(p)).collect();
        let ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();
        zeller_loader_create(ptrs.as_ptr(), ptrs.len(), batch, seq, ring_depth, seed)
    }

    #[test]
    fn aligned_slots_are_128_byte_aligned() {
        for tokens in [1usize, 3, 17, 32, 129, 256] {
            let slot = Slot::new(tokens).expect("slot allocation failed");
            assert_eq!(slot.inputs.as_ptr() as usize % SLOT_ALIGNMENT, 0);
            assert_eq!(slot.targets.as_ptr() as usize % SLOT_ALIGNMENT, 0);
            assert_eq!(slot.inputs.as_slice().len(), tokens);
            assert_eq!(slot.targets.as_slice().len(), tokens);
        }
    }

    #[test]
    fn next_token_alignment_across_batches() {
        let tmp = TempDir::new("alignment");
        let tokens: Vec<u32> = (0..1024).collect();
        let shard = tmp.write_shard("shard_00.bin", &tokens);

        let batch = 4;
        let seq = 16;
        let n_tokens = batch * seq;
        let num_batches = 24;

        let loader = create_loader_c(&[shard], batch, seq, 4, 42);
        assert!(!loader.is_null());

        let mut inputs = vec![0u32; n_tokens];
        let mut targets = vec![0u32; n_tokens];
        for _ in 0..num_batches {
            let rc = zeller_loader_next_batch(loader, inputs.as_mut_ptr(), targets.as_mut_ptr());
            assert_eq!(rc, STATUS_OK);
            for b in 0..batch {
                let row = b * seq;
                for t in 0..seq {
                    let idx = row + t;
                    assert_eq!(targets[idx], inputs[idx] + 1);
                    if t + 1 < seq {
                        assert_eq!(targets[idx], inputs[idx + 1]);
                    }
                }
            }
        }

        let mut batches_served = 0u64;
        let mut tokens_served = 0u64;
        let mut stall_ns = 0u64;
        zeller_loader_stats(loader, &mut batches_served, &mut tokens_served, &mut stall_ns);
        assert_eq!(batches_served, num_batches as u64);
        assert_eq!(tokens_served, (num_batches * n_tokens) as u64);

        zeller_loader_destroy(loader);
    }

    #[test]
    fn multi_shard_reading_directory_scan_and_seed_determinism() {
        let tmp = TempDir::new("multishard");
        let s0: Vec<u32> = (10_000..10_200).collect();
        let s1: Vec<u32> = (20_000..20_200).collect();
        let s2: Vec<u32> = (30_000..30_200).collect();
        let p0 = tmp.write_shard("a_shard.bin", &s0);
        let p1 = tmp.write_shard("b_shard.bin", &s1);
        let p2 = tmp.write_shard("c_shard.bin", &s2);
        // Non-.bin files in the directory must be ignored cleanly.
        tmp.write_raw("README.txt", b"not a shard");

        let batch = 4;
        let seq = 12;
        let n_tokens = batch * seq;
        let num_batches = 16;
        let seed_a = 0xDEAD_BEEF_1234_5678u64;
        let seed_b = 0xCAFE_BABE_8765_4321u64;

        let loader_files = create_loader_c(&[p0.clone(), p1.clone(), p2.clone()], batch, seq, 6, seed_a);
        let loader_dir = create_loader_c(&[tmp.path.clone()], batch, seq, 6, seed_a);
        let loader_other_seed = create_loader_c(&[p0, p1, p2], batch, seq, 6, seed_b);
        assert!(!loader_files.is_null());
        assert!(!loader_dir.is_null());
        assert!(!loader_other_seed.is_null());

        let mut in_a = vec![0u32; n_tokens];
        let mut tgt_a = vec![0u32; n_tokens];
        let mut in_b = vec![0u32; n_tokens];
        let mut tgt_b = vec![0u32; n_tokens];
        let mut in_c = vec![0u32; n_tokens];
        let mut tgt_c = vec![0u32; n_tokens];

        let mut saw_shard = [false; 3];
        let mut any_seed_diff = false;

        for _ in 0..num_batches {
            assert_eq!(zeller_loader_next_batch(loader_files, in_a.as_mut_ptr(), tgt_a.as_mut_ptr()), 0);
            assert_eq!(zeller_loader_next_batch(loader_dir, in_b.as_mut_ptr(), tgt_b.as_mut_ptr()), 0);
            assert_eq!(
                zeller_loader_next_batch(loader_other_seed, in_c.as_mut_ptr(), tgt_c.as_mut_ptr()),
                0
            );

            // Explicit sorted paths and directory scan with same seed must match bit-for-bit.
            assert_eq!(in_a, in_b);
            assert_eq!(tgt_a, tgt_b);
            if in_a != in_c {
                any_seed_diff = true;
            }

            for b in 0..batch {
                let row = b * seq;
                let first = in_a[row];
                let bucket = if (10_000..10_200).contains(&first) {
                    saw_shard[0] = true;
                    10_000..10_200
                } else if (20_000..20_200).contains(&first) {
                    saw_shard[1] = true;
                    20_000..20_200
                } else if (30_000..30_200).contains(&first) {
                    saw_shard[2] = true;
                    30_000..30_200
                } else {
                    panic!("unexpected token value {first}");
                };
                for t in 0..seq {
                    let idx = row + t;
                    assert!(bucket.contains(&in_a[idx]));
                    assert!(bucket.contains(&tgt_a[idx]));
                    assert_eq!(tgt_a[idx], in_a[idx] + 1);
                }
            }
        }

        assert_eq!(saw_shard, [true, true, true], "expected all 3 shards to be sampled");
        assert!(any_seed_diff, "different seeds should produce different batches");

        zeller_loader_destroy(loader_files);
        zeller_loader_destroy(loader_dir);
        zeller_loader_destroy(loader_other_seed);
    }

    #[test]
    fn sustained_ring_buffer_prefetch_and_clean_shutdown() {
        let tmp = TempDir::new("sustained");
        let s0: Vec<u32> = (0..2048).collect();
        let s1: Vec<u32> = (100_000..102_048).collect();
        let p0 = tmp.write_shard("s0.bin", &s0);
        let p1 = tmp.write_shard("s1.bin", &s1);

        let batch = 8;
        let seq = 32;
        let n_tokens = batch * seq;
        let num_batches = 100;

        let loader = create_loader_c(&[p0, p1], batch, seq, 8, 999);
        assert!(!loader.is_null());

        let mut inputs = vec![0u32; n_tokens];
        let mut targets = vec![0u32; n_tokens];
        for _ in 0..num_batches {
            let rc = zeller_loader_next_batch(loader, inputs.as_mut_ptr(), targets.as_mut_ptr());
            assert_eq!(rc, STATUS_OK);
            for b in 0..batch {
                let row = b * seq;
                for t in 0..seq {
                    let idx = row + t;
                    assert_eq!(targets[idx], inputs[idx] + 1);
                    if t + 1 < seq {
                        assert_eq!(targets[idx], inputs[idx + 1]);
                    }
                }
            }
        }

        let mut batches_served = 0u64;
        let mut tokens_served = 0u64;
        let mut stall_ns = u64::MAX;
        zeller_loader_stats(loader, &mut batches_served, &mut tokens_served, &mut stall_ns);
        assert_eq!(batches_served, num_batches as u64);
        assert_eq!(tokens_served, (num_batches * n_tokens) as u64);
        assert_ne!(stall_ns, u64::MAX);

        zeller_loader_destroy(loader);
    }

    #[test]
    fn edge_cases_and_invalid_inputs() {
        let tmp = TempDir::new("edges");
        let empty_dir = tmp.path.join("empty");
        fs::create_dir_all(&empty_dir).expect("create empty dir");

        // Null / zero / invalid arguments return NULL.
        assert!(zeller_loader_create(ptr::null(), 1, 2, 4, 4, 0).is_null());
        let p_valid = tmp.write_shard("min.bin", &[10, 11, 12, 13, 14]);
        assert!(create_loader_c(&[p_valid.clone()], 0, 4, 4, 0).is_null());
        assert!(create_loader_c(&[p_valid.clone()], 2, 0, 4, 0).is_null());
        assert!(create_loader_c(&[], 2, 4, 4, 0).is_null());
        assert!(create_loader_c(&[empty_dir], 2, 4, 4, 0).is_null());

        // Undersized shard (len == seq, needs seq + 1) and misaligned shard fail cleanly.
        assert!(create_loader_c(&[p_valid.clone()], 2, 5, 4, 0).is_null());
        let bad_bytes = tmp.write_raw("bad.bin", &[1, 2, 3, 4, 5]);
        assert!(create_loader_c(&[bad_bytes], 1, 1, 2, 0).is_null());
        assert!(create_loader_c(&[tmp.path.join("does_not_exist.bin")], 1, 1, 2, 0).is_null());

        // Null stats & destroy are safe no-ops / zeroed.
        let mut b = 77u64;
        let mut t = 88u64;
        let mut s = 99u64;
        zeller_loader_stats(ptr::null(), &mut b, &mut t, &mut s);
        assert_eq!((b, t, s), (0, 0, 0));
        zeller_loader_destroy(ptr::null_mut());

        // Null and overlapping output buffers fail safely.
        let loader = create_loader_c(&[p_valid], 2, 4, 0, 0);
        assert!(!loader.is_null());
        let mut buf = vec![0u32; 16];
        assert_ne!(zeller_loader_next_batch(ptr::null_mut(), buf.as_mut_ptr(), buf[8..].as_mut_ptr()), 0);
        assert_ne!(zeller_loader_next_batch(loader, ptr::null_mut(), buf.as_mut_ptr()), 0);
        assert_ne!(zeller_loader_next_batch(loader, buf.as_mut_ptr(), ptr::null_mut()), 0);
        // Exact overlap
        assert_ne!(zeller_loader_next_batch(loader, buf.as_mut_ptr(), buf.as_mut_ptr()), 0);
        // Partial overlap
        let ptr_a = buf.as_mut_ptr();
        let ptr_b = unsafe { ptr_a.add(4) };
        assert_ne!(zeller_loader_next_batch(loader, ptr_a, ptr_b), 0);

        // Minimum valid shard (num_tokens == seq + 1 == 5) wraps cleanly with ring_depth=0 -> 8 and seed=0.
        let mut inputs = vec![0u32; 8];
        let mut targets = vec![0u32; 8];
        for _ in 0..10 {
            assert_eq!(zeller_loader_next_batch(loader, inputs.as_mut_ptr(), targets.as_mut_ptr()), 0);
            assert_eq!(inputs, vec![10, 11, 12, 13, 10, 11, 12, 13]);
            assert_eq!(targets, vec![11, 12, 13, 14, 11, 12, 13, 14]);
        }

        // Partial null pointers in stats.
        let mut only_batches = 0u64;
        zeller_loader_stats(loader, &mut only_batches, ptr::null_mut(), ptr::null_mut());
        assert_eq!(only_batches, 10);

        zeller_loader_destroy(loader);

        // Also test seq == 1 edge case.
        let p_seq1 = tmp.write_shard("seq1.bin", &[50, 51]);
        let loader_seq1 = create_loader_c(&[p_seq1], 3, 1, 2, 0);
        assert!(!loader_seq1.is_null());
        let mut in1 = vec![0u32; 3];
        let mut tgt1 = vec![0u32; 3];
        assert_eq!(zeller_loader_next_batch(loader_seq1, in1.as_mut_ptr(), tgt1.as_mut_ptr()), 0);
        assert_eq!(in1, vec![50, 50, 50]);
        assert_eq!(tgt1, vec![51, 51, 51]);
        zeller_loader_destroy(loader_seq1);
    }

    fn create_loader_sharded_c(
        paths: &[PathBuf],
        batch: usize,
        seq: usize,
        ring_depth: usize,
        seed: u64,
        rank: usize,
        world_size: usize,
        start_batch: u64,
    ) -> *mut ZellerLoader {
        let cstrings: Vec<CString> = paths.iter().map(|p| path_to_cstring(p)).collect();
        let ptrs: Vec<*const c_char> = cstrings.iter().map(|c| c.as_ptr()).collect();
        zeller_loader_create_sharded(
            ptrs.as_ptr(),
            ptrs.len(),
            batch,
            seq,
            ring_depth,
            seed,
            rank,
            world_size,
            start_batch,
        )
    }

    #[test]
    fn multi_rank_sharding_and_fast_forward_resume_determinism() {
        let tmp = TempDir::new("sharded_resume");
        let s0: Vec<u32> = (1_000..1_512).collect();
        let s1: Vec<u32> = (2_000..2_512).collect();
        let s2: Vec<u32> = (3_000..3_512).collect();
        let p0 = tmp.write_shard("s0.bin", &s0);
        let p1 = tmp.write_shard("s1.bin", &s1);
        let p2 = tmp.write_shard("s2.bin", &s2);
        let shards = [p0, p1, p2];

        // Invalid distributed arguments fail cleanly with NULL.
        assert!(create_loader_sharded_c(&shards, 3, 8, 4, 77, 0, 0, 0).is_null());
        assert!(create_loader_sharded_c(&shards, 3, 8, 4, 77, 2, 2, 0).is_null());
        assert!(create_loader_sharded_c(&shards, 3, 8, 4, 77, 0, 2, u64::MAX).is_null());

        let local_b = 3;
        let world = 2;
        let global_b = local_b * world;
        let seq = 16;
        let seed = 0x1337_C0DE_ABCD_9876u64;

        let l_global = create_loader_sharded_c(&shards, global_b, seq, 4, seed, 0, 1, 0);
        let l_r0 = create_loader_sharded_c(&shards, local_b, seq, 4, seed, 0, world, 0);
        let l_r1 = create_loader_sharded_c(&shards, local_b, seq, 4, seed, 1, world, 0);
        assert!(!l_global.is_null() && !l_r0.is_null() && !l_r1.is_null());

        let resume_at: usize = 7;
        let total_steps: usize = 16;
        let l_r1_resumed =
            create_loader_sharded_c(&shards, local_b, seq, 4, seed, 1, world, resume_at as u64);
        assert!(!l_r1_resumed.is_null());

        let mut g_in = vec![0u32; global_b * seq];
        let mut g_tgt = vec![0u32; global_b * seq];
        let mut r0_in = vec![0u32; local_b * seq];
        let mut r0_tgt = vec![0u32; local_b * seq];
        let mut r1_in = vec![0u32; local_b * seq];
        let mut r1_tgt = vec![0u32; local_b * seq];
        let mut res_in = vec![0u32; local_b * seq];
        let mut res_tgt = vec![0u32; local_b * seq];

        let half = local_b * seq;
        for step in 0..total_steps {
            assert_eq!(zeller_loader_next_batch(l_global, g_in.as_mut_ptr(), g_tgt.as_mut_ptr()), 0);
            assert_eq!(zeller_loader_next_batch(l_r0, r0_in.as_mut_ptr(), r0_tgt.as_mut_ptr()), 0);
            assert_eq!(zeller_loader_next_batch(l_r1, r1_in.as_mut_ptr(), r1_tgt.as_mut_ptr()), 0);

            // Rank 0 + Rank 1 partition the global stream bit-for-bit.
            assert_eq!(&r0_in[..], &g_in[0..half]);
            assert_eq!(&r0_tgt[..], &g_tgt[0..half]);
            assert_eq!(&r1_in[..], &g_in[half..2 * half]);
            assert_eq!(&r1_tgt[..], &g_tgt[half..2 * half]);

            if step >= resume_at {
                assert_eq!(
                    zeller_loader_next_batch(l_r1_resumed, res_in.as_mut_ptr(), res_tgt.as_mut_ptr()),
                    0
                );
                assert_eq!(res_in, r1_in, "resumed rank-1 inputs diverged at step {step}");
                assert_eq!(res_tgt, r1_tgt, "resumed rank-1 targets diverged at step {step}");
            }
        }

        zeller_loader_destroy(l_global);
        zeller_loader_destroy(l_r0);
        zeller_loader_destroy(l_r1);
        zeller_loader_destroy(l_r1_resumed);
    }
}
