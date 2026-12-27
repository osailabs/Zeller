# Zeller Architecture

Zeller separates pure-Zig planning and model orchestration from accelerator-specific kernel backends and data loaders so every layer can be tested, swapped, or ported cleanly across NVIDIA Hopper/Blackwell and Tenstorrent Blackhole.

## Layering

1. **Pure-Zig Core (`src/core/`):** Zero GPU or framework imports — runs natively under `zig build test` on any OS.
   - `arena.zig`: Deterministic `256-byte` TMA-aligned `SlabPlanner` (permanent weights/grads/states/activations) and scoped `ScratchPlanner` (liveness-interval aliasing across layer temporaries, CCE chunks, MoE permuted buffers, quantization scratch, and optimizer workspaces).
   - `config.zig`: Dense, Looped, and Sparse Top-K MoE presets (`tiny_parity`, `tiny_moe_parity`, `rung0`, `frontier350m`, `frontier350m_loop3`, `frontier1b`, `frontier1b_loop3`, `frontier_moe_32e8`, `frontier_moe_32e8_loop3`), precision modes (`bf16`, `fp8`, `blockfp4`, `mxfp4`, `nvfp4`), and exact `6N + 12·L_eff·H·d_h·S` FLOP accounting.
   - `safetensors.zig` & `safetensors_writer.zig`: Zero-copy `mmap` `.safetensors` reader and atomic temp-sync-rename HuggingFace `.safetensors` checkpoint writer.
2. **Model Engine (`src/model/`):**
   - `transformer.zig`: Single-slab Dense, Looped, and Sparse Top-K MoE GQA Transformer trainer with Cut-Cross-Entropy (`--cce 1`), `--fused-bwd-opt 1` (1-layer shared `dW` scratchpad + immediate L2-hot optimizer update), forward-only validation eval (`evalLossStep`), and whole-step CUDA Graph capture.
   - `inkling2.zig`: Native zero-Python 48-effective-layer `Inkling-2-3.76B-Grafted` trainer & 4-domain Wave-2 evaluator (`save_acts=full`, 3-GEMM FP8/BF16 Hopper WGMMA MoE with zero standalone `gather`, Hopper WGMMA Flash-RPB-Sink + 64-partition `d_rel_proj`, aligned strided `V_stride=201024` CCE + optional Goldilocks weighting, 2-call contiguous global grad norm, whole-microbatch CUDA Graph capture, dual-file `.safetensors` load/save).
   - `tt_trainer.zig`: Pure-Zig zero-Python 4-layer GQA + RMSNorm + SoftSwiGLU Transformer trainer running live on Tenstorrent Blackhole (`p150a`) via `libosai_tt.so`, with CPU FP32 finite-difference verification and atomic `.safetensors` export.
3. **Hardware & Loader HAL (`src/hal/`):**
   - `cuda.zig`: Zero-overhead `extern "C"` declarations matching `kernels/cuda/include/*.h`.
   - `tt.zig`: Zero-overhead `extern "C"` declarations matching `kernels/tt/include/osai_tt.h` (Tenstorrent Blackhole `p150a`).
   - `loader.zig`: Zero-overhead `extern "C"` declarations matching `loaders/rust/include/zeller_loader.h`.
4. **Native Accelerator Kernels (`kernels/`):**
   - `kernels/cuda/include/`: Stable C-ABI headers (`void* stream`, `void* lt_handle`, zero `std::mutex` / `libstdc++` ABI leakage).
   - `kernels/cuda/core/`: CUDA context (`uint4` vectorized grad-norm), BF16 `cuBLASLt` GEMMs, 1-pass `rstd=NULL` RMSNorm & 128-bit fast ops (`osai_fast_ops.cu`), Chunked Cut-Cross-Entropy (`osai_cce.cu`), Hopper `sm_90a` WGMMA (`HGMMA`/`QGMMA`) + Blackwell `mma.sync` 3-GEMM FP8/BF16 Grouped-GEMM Top-K MoE with fused `gather_fwd` & `gather_bwd_dw` (`osai_moe.cu`), generic `BlockAttnRes`/`ShortConv4`/`Engram` (`osai_arch.cu`), and Inkling-2 `HAS_WEIGHTS` `BAR` / `MessageGate` / `SITU` / `PLE` / Aligned Goldilocks-CCE (`osai_inkling_ops.cu`).
   - `kernels/cuda/attention/`: Inline PTX FlashAttention-2 (`osai_wmma_attn.cu`) and native Hopper `sm_90a` `HGMMA` + Blackwell `mma.sync` zero-HBM fused `r@rel_proj` Flash-RPB-Sink with 64-partition `REDG.E.ADD.F32x2` `d_rel_proj` + persistent `ShortConv`/`L2Clip` (`osai_rpb_attn.cu`).
   - `kernels/cuda/precision/`: Delayed-scaling 3-GEMM FP8 E4M3 (`osai_fp8_fast.cu`) and low-precision FP4 engines (`BlockFP4`, `MXFP4` `VEC32_UE8M0`, `NVFP4` `VEC16_UE4M3` with Random Hadamard Transform, Philox Stochastic Rounding, and 2D weight scaling).
   - `kernels/cuda/optim/`: 2D-tiled zero-tiling PolarExpress NorMuon (`osai_normuon_step_fast`, 3 pure Tensor-Core `C != D` GEMMs/iter + 2D parallel `apply_trans_2d` + lock-free 128-slot LRU plan cache) & `1×128` block quantizers.
   - `kernels/tt/`: Live zero-Python Tenstorrent Blackhole (`p150a`) C++20 `tt-metalium` / `_ttnncpp.so` HAL (`libosai_tt.so`) with full forward + backward + mixed-dtype AdamW training ops, Metal Trace capture/replay, and bare-metal custom RISC-V + SFPU/FPU Tensix kernels (`osai_tt_metal_add_bf16`, `osai_tt_metal_softcap_bf16`).
5. **Async Data Loaders & Shard Tools (`loaders/`, `scripts/`):**
   - `loaders/rust/`: Pure-`std` Rust 128-byte-aligned ring-buffer `.bin` shard prefetcher (`0.000 ms` steady-state stall on H200).
   - `scripts/prepare_shards.py`: Streaming HuggingFace / local `.parquet` / `.jsonl` tokenizer & sharded little-endian `uint32` `.bin` + SHA-256 `manifest.json` builder.
