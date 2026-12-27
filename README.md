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
   - Replaces dynamic `CUDACachingAllocator` + autograd `TensorImpl` heap churn with ONE contiguous `256-byte` Hopper/TMA-aligned `cudaMalloc` slab computed deterministically before Step 0.
   - **Liveness-Interval Scratchpad Aliasing (`ScratchPlanner`):** Forward, backward, 3-GEMM FP8 quantization, NorMuon Newton-Schulz, and LM-head logit temporaries alias onto the exact same physical HBM bytes (zero runtime `cudaMalloc`/`cudaFree`, `20%–44%` scratch savings, `20%–30%` lower total VRAM than `torch.compile`).
2. **In-Place Layer-Wise Backward + Immediate Optimizer Update (`--fused-bwd-opt 1`):**
   - Breaks PyTorch's *"materialize all `L` layer gradients in HBM, then run a separate optimizer pass"* assumption.
   - Uses a **single shared 1-layer `dW` scratchpad** (`L×` smaller gradient HBM!) and applies `Stochastic-BF16 Cautious AdamW` or `PolarExpress NorMuon` immediately while `W` and `dW` are hot in L2 cache.
3. **Whole-Step CUDA Graph Capture (`--cuda-graph 1`, Zero Host Sync):**
   - Captures Forward + Online-Softmax Cross-Entropy + Full Backward + On-Device Step Counter + On-Device Grad-Norm Clipping + Optimizer into ONE static CUDA Graph (`~2 µs` total CPU overhead per step, zero steady-state FP8 bootstrap launches).
4. **Native PTX + `cuBLASLt` Hopper/Blackwell Kernels (`src/cuda/`):**
   - Inline PTX `mma.sync.aligned.m16n8k16` + `cp.async` + `ex2.approx.ftz.f32` + Split-GQA `red.relaxed.gpu.global.add.noftz.bf16x2` FlashAttention-2 (`osai_wmma_attn.cu`), 128-bit `uint4` fused Add+RMSNorm / persistent RMSNorm backward / SoftSwiGLU / L2-hot online CE (`osai_fast_ops.cu`), 3-GEMM delayed-scaling FP8 E4M3 with single-read dual-output `64×64` diagonal-swizzled `dY` quant-transpose (`osai_fp8_fast.cu`), and native PolarExpress NorMuon (`osai_normuon.cu`).
5. **Zero-Copy `mmap` Safetensors (`src/safetensors.zig`) & Rust Async Shard Prefetcher (`rust_loader/`):**
   - Directly loads `.safetensors` checkpoints for bit-tight PyTorch FP32 parity verification, paired with a zero-Python pure-`std` Rust 128-byte-aligned ring-buffer token loader (`0.000 ms` steady-state stall on H200).

## Verified H200 (`sm_90a`) Benchmarks & Parity (v0.3.1)

Measured on a clean `NVIDIA H200 NVL (141 GB HBM3e)` against identical-math PyTorch (`bench/parity_and_bench.py`, exact `6N + 12·L_eff·H·d_h·S` FLOP accounting, 30 timed steps after 5 warmup):

| Track (Model, Batch × Seq) | `PyTorch Eager` | `PyTorch torch.compile` | `Zeller v0.3.1 BF16` | **`Zeller v0.3.1 FP8 (3-GEMM)`** | Zeller vs `torch.compile` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`frontier350m`** (`405M`, `24L`, `16×1024`) | `265.4 ms` (`14.5%` MFU, `57.0 GB`) | `93.66 ms` (`41.18%` MFU, `16.99 GB`) | `100.04 ms` (`38.56%` MFU, `12.48 GB`) | **`88.91 ms`** (**`43.38%`** BF16-eq MFU, `184.3k tok/s`, **`12.48 GB`**) | **`1.053×` faster · `-26.6%` VRAM** |
| **`frontier350m_loop3`** (`32L` Looped, `16×1024`) | `340.1 ms` (`14.47%` MFU, `69.15 GB`) | `119.40 ms` (`41.21%` MFU, `20.58 GB`) | `130.16 ms` (`37.80%` MFU, `14.70 GB`) | **`113.75 ms`** (**`43.25%`** BF16-eq MFU, `144.0k tok/s`, **`14.70 GB`**) | **`1.050×` faster · `-28.6%` VRAM** |
| **`frontier1b`** (`1.35B`, `24L`, `8×1024`) | `289.4 ms` (`22.62%` MFU, `54.18 GB`) | `133.78 ms` (`48.93%` MFU, `21.47 GB`) | `146.65 ms` (`44.64%` MFU, `17.17 GB`) | **`116.57 ms`** (**`56.16%`** BF16-eq MFU, `70.3k tok/s`, **`17.17 GB`**) | **`1.148×` faster · `-20.0%` VRAM** |

- **Bit-tight PyTorch FP32 parity (`tiny_parity`, 6 looped layers, `B=2, T=64`):** `loss = 7.301492` vs FP32 `7.301551` (**`rel_diff = 8.06e-6`** — `8.4×` closer to FP32 than PyTorch BF16's `7.302046`), `grad_norm = 15.697383` vs FP32 `15.697166` (**`rel_diff = 1.38e-5`**), `w0_l2_sq_after` `rel_diff = 1.61e-5`.
- **PolarExpress NorMuon (`--optimizer normuon --fused-bwd-opt 1`):** `120.06 ms/step` in FP8 on `frontier350m` using only **`11.96 GB` VRAM** (`-29.6%` vs `torch.compile` AdamW, zero `v` state!).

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
