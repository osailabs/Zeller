# Zeller Architecture

Zeller separates pure-Zig planning and model orchestration from accelerator-specific kernel backends and data loaders so every layer can be tested, swapped, or ported cleanly across NVIDIA Hopper/Blackwell and Tenstorrent Blackhole.

## Layering

1. **Pure-Zig Core (`src/core/`):** Zero GPU or framework imports — runs natively under `zig build test` on any OS.
   - `arena.zig`: Deterministic `256-byte` TMA-aligned `SlabPlanner` (permanent weights/grads/states/activations) and scoped `ScratchPlanner` (liveness-interval aliasing across layer temporaries, logits, quantization scratch, and optimizer workspaces).
   - `config.zig`: Model presets (`tiny_parity`, `rung0`, `frontier350m`, `frontier350m_loop3`, `frontier1b`, `frontier1b_loop3`), precision modes (`bf16`, `fp8`, `blockfp4`, `mxfp4`, `nvfp4`), and exact `6N + 12·L_eff·H·d_h·S` FLOP accounting.
   - `safetensors.zig`: Zero-copy `mmap` `.safetensors` reader for exact weight/token parity audits.
2. **Model Engine (`src/model/`):**
   - `transformer.zig`: Single-slab Looped & Standard GQA Transformer trainer with `--fused-bwd-opt 1` (1-layer shared `dW` scratchpad + immediate L2-hot optimizer update) and whole-step CUDA Graph capture.
3. **Hardware & Loader HAL (`src/hal/`):**
   - `cuda.zig`: Zero-overhead `extern "C"` declarations matching `kernels/cuda/include/*.h`.
   - `loader.zig`: Zero-overhead `extern "C"` declarations matching `loaders/rust/include/zeller_loader.h`.
4. **Native Accelerator Kernels (`kernels/`):**
   - `kernels/cuda/include/`: Stable C-ABI headers (`void* stream`, `void* lt_handle`, zero `std::mutex` / `libstdc++` ABI leakage).
   - `kernels/cuda/core/`: CUDA context, BF16 `cuBLASLt` GEMMs, smem-cached RoPE, and 128-bit `uint4` fused Add+RMSNorm, SoftSwiGLU, L2-hot online CE, and Philox-SR AdamW.
   - `kernels/cuda/attention/`: Inline PTX `mma.sync.aligned.m16n8k16` + `cp.async` + Split-GQA FlashAttention-2.
   - `kernels/cuda/precision/`: Delayed-scaling 3-GEMM FP8 E4M3 (`osai_fp8_fast.cu`) and low-precision FP4 engines (`BlockFP4`, `MXFP4` `VEC32_UE8M0`, `NVFP4` `VEC16_UE4M3` with Random Hadamard Transform & Philox Stochastic Rounding).
   - `kernels/cuda/optim/`: Native PolarExpress NorMuon & `1×128` block quantizers.
   - `kernels/tt/`: Roadmap for Tenstorrent Blackhole (`p150a`) native C++ `tt-metalium` HAL.
5. **Async Data Loaders (`loaders/`):**
   - `loaders/rust/`: Pure-`std` Rust 128-byte-aligned ring-buffer `.bin` shard prefetcher (`0.000 ms` steady-state stall on H200).
