<picture>
  <source media="(max-width: 640px)" srcset="./docs/assets/zeller-social.png">
  <img src="./docs/assets/zeller-banner.png" width="100%" alt="Zeller — Native training engine in Zig">
</picture>

# Zeller

[![Zig build](https://img.shields.io/badge/Zig-201C21?style=flat-square&logo=zig&logoColor=FFAF28)](./build.zig)
[![CUDA kernels](https://img.shields.io/badge/CUDA-201C21?style=flat-square&logo=nvidia&logoColor=76B900)](./kernels/cuda/)
[![Apache 2.0 license](https://img.shields.io/badge/Apache_2.0-201C21?style=flat-square&logo=apache&logoColor=FFFFFF)](./LICENSE)
[![OSAI Labs on Hugging Face](https://img.shields.io/badge/OSAI_Labs-201C21?style=flat-square&logo=huggingface&logoColor=FFCD44)](https://huggingface.co/OSAILABS)

Zeller is a transformer training engine written in Zig by [OSAI Labs](https://huggingface.co/OSAILABS). It plans GPU memory before the first step and runs native CUDA/PTX kernels without Python in the training loop.

The CUDA backend targets NVIDIA Hopper (`sm_90a`, H200/H100) and Blackwell (`sm_100a`/`sm_120a`, B200/RTX 50-series) across BF16, FP8 E4M3, and FP4 (`BlockFP4`, `MXFP4`, `NVFP4`). An optional [Rust loader](./loaders/rust/) prefetches token batches. Native C++ [TT-Metalium](./kernels/tt/) support for Tenstorrent Blackhole (`p150a`) is on the roadmap.

[Quick start](#quick-start) · [Architecture](./docs/architecture.md) · [Benchmarks](./bench/parity_and_bench.py) · [ReiShI](https://github.com/osailabs/ReiShI) · [Brand assets](./docs/assets/)

## Why Bypass ML Frameworks?

Standard ML frameworks bake in silent structural assumptions that bottleneck frontier architecture & compute-multiplier research:

1. **Zero-Allocation Static Single-Slab HBM Planner (`src/core/arena.zig`):**
   - Replaces dynamic `CUDACachingAllocator` + autograd `TensorImpl` heap churn with ONE contiguous `256-byte` Hopper/TMA-aligned `cudaMalloc` slab computed deterministically before Step 0.
   - **Liveness-Interval Scratchpad Aliasing (`ScratchPlanner`):** Forward, backward, 3-GEMM FP8/FP4 quantization, NorMuon Newton-Schulz, and LM-head logit temporaries alias onto the exact same physical HBM bytes (zero runtime `cudaMalloc`/`cudaFree`, `20%–44%` scratch savings, `20%–30%` lower total VRAM than `torch.compile`).
2. **In-Place Layer-Wise Backward + Immediate Optimizer Update (`--fused-bwd-opt 1`):**
   - Breaks PyTorch's *"materialize all `L` layer gradients in HBM, then run a separate optimizer pass"* assumption.
   - Uses a **single shared 1-layer `dW` scratchpad** (`L×` smaller gradient HBM!) and applies `Stochastic-BF16 Cautious AdamW` or `PolarExpress NorMuon` immediately while `W` and `dW` are hot in L2 cache.
3. **Whole-Step CUDA Graph Capture (`--cuda-graph 1`, Zero Host Sync):**
   - Captures Forward + Online-Softmax Cross-Entropy + Full Backward + On-Device Step Counter + On-Device Grad-Norm Clipping + Optimizer into ONE static CUDA Graph (`~2 µs` total CPU overhead per step, zero steady-state FP8 bootstrap launches).
4. **Native PTX + `cuBLASLt` Hopper/Blackwell Kernels (`kernels/cuda/`):**
   - Inline PTX `mma.sync.aligned.m16n8k16` + `cp.async` + `ex2.approx.ftz.f32` + Split-GQA `red.relaxed.gpu.global.add.noftz.bf16x2` FlashAttention-2 (`kernels/cuda/attention/osai_wmma_attn.cu`), 128-bit `uint4` fused Add+RMSNorm / persistent RMSNorm backward / SoftSwiGLU / L2-hot online CE (`kernels/cuda/core/osai_fast_ops.cu`), 3-GEMM delayed-scaling FP8 E4M3 (`kernels/cuda/precision/osai_fp8_fast.cu`), and native PolarExpress NorMuon (`kernels/cuda/optim/osai_normuon.cu`).
5. **Zero-Copy `mmap` Safetensors (`src/core/safetensors.zig`) & Rust Async Shard Prefetcher (`loaders/rust/`):**
   - Directly loads `.safetensors` checkpoints for bit-tight PyTorch FP32 parity verification, paired with a zero-Python pure-`std` Rust 128-byte-aligned ring-buffer token loader (`0.000 ms` steady-state stall on H200).

## Verified Benchmarks & Parity (v0.4)

### NVIDIA H200 NVL (`sm_90a`, 141 GB HBM3e) — vs `PyTorch torch.compile`

Measured on a clean `NVIDIA H200 NVL` against identical-math PyTorch (`bench/parity_and_bench.py`, exact `6N + 12·L_eff·H·d_h·S` FLOP accounting, 30 timed steps after 5 warmup, `--fused-bwd-opt 1 --cuda-graph 1`):

| Track (`Batch × Seq`) | `PyTorch Eager` | `PyTorch torch.compile` | `Zeller v0.4 BF16` | **`Zeller v0.4 FP8 (3-GEMM)`** | Zeller vs `torch.compile` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`frontier350m`** (`405M`, `24L`, `16×1024`) | `265.4 ms` (`14.5%` MFU, `57.0 GB`) | `93.66 ms` (`41.18%` MFU, `16.99 GB`) | `96.25 ms` (`40.07%` MFU, `12.48 GB`) | **`84.83 ms`** (**`45.47%`** BF16-eq MFU, `193.1k tok/s`, **`12.48 GB`**) | **`1.104×` faster · `-26.6%` VRAM** |
| **`frontier350m_loop3`** (`32L` Looped, `16×1024`) | `340.1 ms` (`14.47%` MFU, `69.15 GB`) | `119.40 ms` (`41.21%` MFU, `20.58 GB`) | `125.49 ms` (`39.21%` MFU, `14.70 GB`) | **`109.10 ms`** (**`45.10%`** BF16-eq MFU, `150.2k tok/s`, **`14.70 GB`**) | **`1.094×` faster · `-28.6%` VRAM** |
| **`frontier1b`** (`1.35B`, `24L`, `8×1024`) | `289.4 ms` (`22.62%` MFU, `54.18 GB`) | `133.78 ms` (`48.93%` MFU, `21.47 GB`) | `137.43 ms` (`47.63%` MFU, `17.17 GB`) | **`106.68 ms`** (**`61.36%`** BF16-eq MFU, `606.9 TF`, `76.8k tok/s`, **`17.17 GB`**) | **`1.254×` faster · `-20.0%` VRAM** |

### Native Blackwell FP4 (`sm_120a`, RTX 5070, CUDA 13.3) — `osai_fp4.cu`

End-to-end quantized GEMM (`BF16 → packed E2M1 + 128×4 swizzled scales → cuBLASLt CUDA_R_4F_E2M1 Tensor Cores → BF16`):

| Shape (`M × N × K`) | `BF16 cuBLASLt` | `FP8 osai_fp8_fast` | **`MXFP4` e2e (native)** | **`NVFP4` e2e (native)** | `NVFP4` GEMM-only |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`16384 × 5632 × 1024`** (`350m w_gu`) | `3.232 ms` (`58.5 TF`) | `1.150 ms` (`164.3 TF`) | **`0.743 ms` (`254.4 TF`, `4.35×`)** | **`0.707 ms` (`267.2 TF`, `4.57×`)** | `0.504 ms` (`374.9 TF`, `6.41×`) |
| **`4096 × 4096 × 4096`** | `2.372 ms` (`57.9 TF`) | `0.863 ms` (`159.3 TF`) | **`0.593 ms` (`231.9 TF`, `4.00×`)** | **`0.661 ms` (`208.0 TF`, `3.59×`)** | `0.320 ms` (`430.0 TF`, `7.42×`) |

- **5-Precision Parity (`tiny_parity`, 6 looped layers, `B=2, T=64`):**
  - **BF16:** `loss = 7.301493` vs FP32 `7.301551` (**`rel_diff = 7.93e-6`** — `8.6×` closer to FP32 than PyTorch BF16's `7.302046`); `grad_norm = 15.697383` vs FP32 `15.697166` (**`rel_diff = 1.38e-5`**).
  - **FP4 (`bench/test_fp4_parity.py --mode parity-zeller`):** `BlockFP4` (`2.93%` gn diff), `MXFP4` (`1.05%` gn diff), `NVFP4` (`0.094%` gn diff), `NVFP4 + RHT + SR` (`2.13%` gn diff) — **all PASS**; native Blackwell `MXFP4` matches emulated reference with **`0 / 92,274,688` differing elements (`cos = 1.000000`)**.
- **PolarExpress NorMuon (`--optimizer normuon --fused-bwd-opt 1`):** `120.06 ms/step` in FP8 on `frontier350m` using only **`11.96 GB` VRAM** (`-29.6%` vs `torch.compile` AdamW, zero `v` state).

## Repository Layout

```text
zeller/
├── src/
│   ├── main.zig              # CLI entrypoint & benchmark harness
│   ├── core/                 # Pure-Zig CPU-testable arena, config, safetensors mmap
│   ├── model/                # Static-slab Transformer & Looped-Transformer trainers
│   └── hal/                  # Direct C-ABI bindings (CUDA, Rust loader)
├── kernels/
│   ├── cuda/
│   │   ├── include/          # Public C-ABI headers
│   │   ├── core/             # Context, BF16 GEMM, RoPE, 128-bit fused norm/SwiGLU/CE/AdamW
│   │   ├── attention/        # Inline PTX mma.sync + cp.async + Split-GQA FlashAttention-2
│   │   ├── precision/        # 3-GEMM delayed-scaling FP8 E4M3 & FP4 (BlockFP4/MXFP4/NVFP4)
│   │   └── optim/            # PolarExpress NorMuon & 1x128 block quantizers
│   └── tt/                   # Tenstorrent Blackhole (p150a) tt-metalium C++ HAL roadmap
├── loaders/rust/             # Pure-std Rust 128B-aligned async token-shard prefetcher
├── scripts/build_cuda.sh     # Parallel NVCC + Cargo + Zig ReleaseFast build script
├── bench/                    # PyTorch FP32/BF16 parity & MFU showdown suites
└── docs/                     # Architecture guide & brand assets
```

## Quick Start

```bash
# Pure CPU unit tests (arena aliasing, FLOP physics, safetensors mmap) — zero GPU required
zig build test

# Build native ReleaseFast Zig + CUDA (+ Rust loader) binary (auto-detects sm_90a / sm_100a / sm_120a)
bash scripts/build_cuda.sh

# Run whole-step CUDA-Graphed BF16, FP8, and FP4 (NVFP4 / MXFP4 / BlockFP4) training
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision bf16 --fused-bwd-opt 1
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision fp8 --fused-bwd-opt 1
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision nvfp4 --rht 1 --sr 1 --fp4-2d-weights 1 --fused-bwd-opt 1
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision mxfp4 --rht 1 --sr 1 --fused-bwd-opt 1
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision blockfp4 --sr 1 --fused-bwd-opt 1
```

## About Zeller

Zeller takes its name from Zeller’s bolete and Zig. The mushroom’s gold rim forms the top stroke of the **Z** in our [logo](./docs/assets/).

[OSAI Labs](https://github.com/osailabs) develops Zeller under the [Apache 2.0 license](./LICENSE).
