<picture>
  <source media="(max-width: 640px)" srcset="./docs/assets/zeller-social.png">
  <img src="./docs/assets/zeller-banner.png" width="100%" alt="Zeller — Native training engine in Zig">
</picture>

# Zeller

[![Zig build](https://img.shields.io/badge/Zig-201C21?style=flat-square&logo=zig&logoColor=FFAF28)](./build.zig)
[![CUDA kernels](https://img.shields.io/badge/CUDA-201C21?style=flat-square&logo=nvidia&logoColor=76B900)](./src/cuda/)
[![Apache 2.0 license](https://img.shields.io/badge/Apache_2.0-201C21?style=flat-square&logo=apache&logoColor=FFFFFF)](./LICENSE)
[![OSAI Labs on Hugging Face](https://img.shields.io/badge/OSAI_Labs-201C21?style=flat-square&logo=huggingface&logoColor=FFCD44)](https://huggingface.co/OSAILABS)

Zeller is a transformer training engine written in Zig by [OSAI Labs](https://huggingface.co/OSAILABS). It plans GPU memory before the first step and runs native CUDA/PTX kernels without Python in the training loop.

The CUDA backend targets NVIDIA H200 (`sm_90a`) and Blackwell (`sm_120a`). An optional [Rust loader](./rust_loader/) prefetches token batches. TT-Metalium support for Tenstorrent Blackhole (`p150a`) is on the roadmap.

[Quick start](#quick-start) · [Benchmarks](./bench/parity_and_bench.py) · [ReiShI](https://github.com/osailabs/ReiShI) · [Brand assets](./docs/assets/)

## Why Bypass ML Frameworks?

Standard ML frameworks bake in silent structural assumptions that bottleneck frontier architecture & compute-multiplier research:

1. **Zero-Allocation Static Single-Slab HBM Planner (`src/arena.zig`):**
   - Replaces dynamic `CUDACachingAllocator` + autograd `TensorImpl` heap churn with ONE contiguous `128-byte` TMA-aligned `cudaMalloc` slab computed deterministically before Step 0.
   - **Liveness-Interval Scratchpad Aliasing (`ScratchPlanner`):** Forward, backward, FP8 quantization, and head temporaries across all layers & loop passes alias onto the exact same physical HBM bytes (zero runtime `cudaMalloc`/`cudaFree`, 30–50% lower peak VRAM).
2. **In-Place Layer-Wise Backward + Immediate Optimizer Update (`--fused-bwd-opt 1`):**
   - Breaks PyTorch's *"materialize all `L` layer gradients in HBM, then run a separate optimizer pass"* assumption.
   - Uses a **single shared 1-layer `dW` scratchpad** (`L×` smaller gradient HBM!) and applies `Stochastic-BF16 Cautious AdamW` to each layer immediately while `W` and `dW` are still hot in L2 cache.
3. **Whole-Step CUDA Graph Capture (`--cuda-graph 1`, Zero Host Sync):**
   - Captures Forward + Online-Softmax Cross-Entropy + Full Backward + On-Device Step Counter + On-Device Grad-Norm Clipping + Stochastic-BF16 AdamW into ONE static CUDA Graph (`~2 µs` total CPU overhead per step).
4. **Native `cuBLASLt` `BF16` & `FP8 E4M3` + Custom CUDA/PTX Kernels (`src/cuda/osai_kernels.cu`):**
   - Direct C-ABI (`extern "C"`) calls from Zig to Hopper/Blackwell Tensor Core GEMMs, tiled shared-memory causal GQA FlashAttention (forward + zero-atomic backward), fused `Model1` SoftSwiGLU, fused online-softmax CE+softcap, and Philox-SR BF16 AdamW.
5. **Zero-Copy `mmap` Safetensors (`src/safetensors.zig`) & Multi-Backend Roadmap:**
   - Directly loads `model1-recipe` / HuggingFace `.safetensors` checkpoints for bit-tight PyTorch parity verification (`cos_sim > 0.9999`), with clean HAL hooks for Rust async shard streaming and C-ABI `tt-metalium` on Tenstorrent Blackhole `p150a`.

## Quick Start

```bash
# Pure CPU unit tests (arena aliasing, FLOP physics, safetensors mmap) — zero GPU required
zig build test

# Build native ReleaseFast Zig + CUDA binary (auto-detects sm_90a / sm_120a)
bash build_cuda.sh

# Run whole-step CUDA-Graphed BF16 & FP8 benchmarks
./zig-out/bin/zeller --preset frontier350m --batch 8 --seq 1024 --steps 40 --precision bf16 --cuda-graph 1
./zig-out/bin/zeller --preset frontier350m --batch 8 --seq 1024 --steps 40 --precision fp8 --cuda-graph 1 --fused-bwd-opt 1
```

## About Zeller

Zeller takes its name from Zeller’s bolete and Zig. The mushroom’s gold rim forms the top stroke of the **Z** in our [logo](./docs/assets/).

[OSAI Labs](https://github.com/osailabs) develops Zeller under the [Apache 2.0 license](./LICENSE).
