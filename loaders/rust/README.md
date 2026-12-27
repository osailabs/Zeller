<img src="../../docs/assets/zeller-lockup.svg" alt="Zeller" width="260">

# Zeller token loader

The optional Rust loader prefetches token batches for [Zeller](../../README.md). A background thread reads shards into a ring buffer while the Zig trainer runs the current step.

## Use with Zeller

From the repository root, build with Cargo available and point Zeller at your shard directory.

```bash
CARGO="$(command -v cargo)" bash scripts/build_cuda.sh
./zig-out/bin/zeller --data-dir /path/to/shards --seq 1024
```

Each `.bin` shard contains little-endian `u32` token IDs. A sequence of length `N` needs at least `N + 1` tokens per shard because targets are shifted by one token.

## Test the loader

From this directory, run `cargo test --locked`. The loader tests run without a GPU.

[C API](./include/zeller_loader.h) · [Zig bindings](../../src/hal/loader.zig) · [Apache 2.0 license](../../LICENSE)
