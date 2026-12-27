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

The CUDA backend targets NVIDIA Hopper (`sm_90a`, H200/H100) and Blackwell (`sm_100a`/`sm_120a`, B200/RTX 50-series) across BF16, FP8 E4M3, and FP4 (`BlockFP4`, `MXFP4`, `NVFP4`), with Aligned Cut-Cross-Entropy (CCE), Hopper WGMMA (`HGMMA`/`QGMMA`) 3-GEMM FP8 Sparse Top-K MoE, Hopper WGMMA Flash-RPB-Sink Attention, full native `Inkling-2-3.76B-Grafted` training, and 2D-tiled PolarExpress NorMuon. An optional [Rust loader](./loaders/rust/) prefetches token batches. Native zero-Python Zig + C++20 [TT-Metalium](./kernels/tt/) training and benchmarking on Tenstorrent Blackhole (`p150a`) are live and verified on hardware.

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
4. **Native PTX / Hopper WGMMA + `cuBLASLt` Hopper/Blackwell Kernels (`kernels/cuda/`):**
   - Native Hopper `sm_90a` Warp-Group `HGMMA`/`QGMMA` kernels (`osai_rpb_attn.cu` Flash-RPB-Sink + 64-partition `d_rel_proj` + `REDG.E.ADD.F32x2`; `osai_moe.cu` 3-GEMM FP8 Grouped MoE + fused gather-quant), inline PTX `mma.sync.aligned.m16n8k16` FlashAttention-2 (`osai_wmma_attn.cu`), 128-bit `uint4` 1-pass `rstd=NULL` RMSNorm / `HAS_WEIGHTS` `BlockAttnRes` / `MessageGate` / `SITU` / Aligned Strided CCE (`osai_fast_ops.cu`, `osai_inkling_ops.cu`, `osai_cce.cu`, `osai_arch.cu`), 3-GEMM delayed-scaling FP8 E4M3 (`osai_fp8_fast.cu`), native Blackwell/Hopper FP4 (`osai_fp4.cu`), and 2D-tiled PolarExpress NorMuon (`osai_normuon.cu`).
5. **Native Tenstorrent Blackhole (`p150a`) Zero-Python Zig Trainer & C++20 `tt-metalium` HAL (`kernels/tt/`, `src/hal/tt.zig`, `src/model/tt_trainer.zig`):**
   - Zero-Python `libosai_tt.so` + `build/zeller_tt_train` (`ldd` verified zero `libpython`) running end-to-end 4-layer GQA + RMSNorm + SoftSwiGLU Transformer training directly from pure Zig on all 110 Tensix cores, plus Metal Trace replay (`0.048 µs/op`) and bare-metal custom RISC-V + SFPU/FPU Tensix kernels (`454.1 GB/s`, 88.7% of Blackhole's 512 GB/s GDDR6 peak).
6. **Pure-Zig Atomic `.safetensors` Checkpointing (`src/core/safetensors{,_writer}.zig`) & Rust Async Shard Prefetcher (`loaders/rust/`):**
   - Zero-copy `mmap` loading + atomic temp-sync-rename HuggingFace `.safetensors` saving (including full 822-tensor `Inkling-2-3.76B-Grafted` dual-file checkpoints), paired with `scripts/prepare_shards.py` and a pure-`std` Rust 128-byte-aligned ring-buffer token loader (`0.000 ms` steady-state stall across 2,107 batches on H200).

## Verified Benchmarks & Parity (v0.6)

### Native Zero-Python `Inkling-2-3.76B-Grafted` on NVIDIA H200 NVL (`sm_90a`, 141 GB HBM3e)

Full 48-effective-layer 3-pass Looped Sparse MoE (`32E/Top-8`, `BlockAttnRes`, `MessageAttnRes`, 4× `MessageGate`, Hybrid SWA/Full `Flash-RPB-Sink`, `L2Clip`, Static/Dynamic `ShortConv`, `O_gate`, interleaved `SITU`, `SharedSwiGLUHub`, `MultiScaleEngram`, `PLE`, `X0`, `Backout`, `V=200,058` softcapped CCE, `18.573 GFLOPs/tok`, `32,768 tok/step`, `ldd` `ZERO_PYTHON_VERIFIED`):

| Optimization Stage (`B=16 × ga=2 × T=1024`, FP8 + NorMuon) | Step Time | Throughput | **MFU (BF16-eq)** | Speedup | Wave-2 Step-0 NLL / BPB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v0.6 Baseline** (`B=8×ga=4`, minimal acts, unaligned CCE) | `4,486 ms` | `7.30k tok/s` | `13.7%` | `1.00×` | `1.9419 / 0.8036` |
| **Round 1** (`V_stride=201024` CCE + Fused RPB + WGMMA MoE + `save_acts=full` + CUDA Graph) | `2,785 ms` | `11.77k tok/s` | `22.1%` | `1.61×` | `1.9421 / 0.8038` |
| **Round 2** (64-part `d_rel_proj` `REDG.F32x2` + 1-pass `rstd=NULL` RMSNorm + `HAS_WEIGHTS` BAR + fused gather+FP8 fwd) | `2,378 ms` | `13.78k tok/s` | `25.9%` | `1.89×` | `1.9420 / 0.8037` |
| **Round 3a** (Fused `gather+FP8 bwd_dw` + `PREFETCH=2` + 2-call grad-norm + 2D NorMuon + SWA `ar0` norm reuse) | `2,253 ms` | `14.54k tok/s` | `27.3%` | `1.99×` | `1.9420 / 0.8037` |
| **Round 3b** (**`+ Native Hopper sm_90a HGMMA Flash-RPB-Sink Fwd + Bwd dQ + Bwd dKdV`**) | **`2,171 ms`** | **`15.09k tok/s`** | **`28.3%`** | **`2.07×`** | **`1.9420 / 0.8037`** *(0.0000 vs PyTorch)* |

- **99.95% GPU Busy Efficiency (`2,169.9 ms` GPU busy / `2,171 ms` CUDA-Graphed wallclock, `1.1 ms` host overhead across ~15,000 kernels; `0` calls to standalone `k_moe_gather_vec8` in fwd or bwd).**
- **10M-Token Wave-2 CPT Verified (`EXP-0092`, 305 steps):** `mean_nll 1.9419 → 1.7113` (`mean_bpb 0.8036 → 0.7069`, `-96.7 mBPB`), `0.0000` Step-0 parity vs PyTorch `1.9420`.

### Dense & Looped Transformers on NVIDIA H200 NVL (`sm_90a`) — vs `PyTorch torch.compile`

Measured on a clean `NVIDIA H200 NVL` against identical-math PyTorch (`bench/parity_and_bench.py`, exact `6N + 12·L_eff·H·d_h·S` FLOP accounting, 30 timed steps after 5 warmup, `--cce 1 --fused-bwd-opt 1 --cuda-graph 1`):

| Track (`Batch × Seq`, Vocab) | `PyTorch Eager` | `PyTorch torch.compile` | `Zeller v0.5 BF16` | **`Zeller v0.5 FP8 + CCE`** | Zeller vs `torch.compile` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`frontier350m`** (`405M`, `24L`, `16×1024`, `65K`) | `265.4 ms` (`14.5%` MFU, `57.0 GB`) | `93.66 ms` (`41.18%` MFU, `16.99 GB`) | `96.25 ms` (`40.07%` MFU, `12.48 GB`) | **`85.12 ms`** (**`45.31%`** BF16-eq MFU, `192.5k tok/s`, **`11.01 GB`**) | **`1.100×` faster · `-35.2%` VRAM** |
| **`frontier350m_loop3`** (`32L` Looped, `16×1024`, `65K`) | `340.1 ms` (`14.47%` MFU, `69.15 GB`) | `119.40 ms` (`41.21%` MFU, `20.58 GB`) | `125.49 ms` (`39.21%` MFU, `14.70 GB`) | **`108.26 ms`** (**`45.45%`** BF16-eq MFU, `151.3k tok/s`, **`13.18 GB`**) | **`1.103×` faster · `-36.0%` VRAM** |
| **`frontier1b`** (`1.35B`, `24L`, `8×1024`, `65K`) | `289.4 ms` (`22.62%` MFU, `54.18 GB`) | `133.78 ms` (`48.93%` MFU, `21.47 GB`) | `137.43 ms` (`47.63%` MFU, `17.17 GB`) | **`106.11 ms`** (**`61.69%`** BF16-eq MFU, **`610.1 TF`**, `77.2k tok/s`, **`16.59 GB`**) | **`1.261×` faster · `-22.7%` VRAM** |
| **`frontier350m` (`200K` OSAILABS vocab, `16×1024`)** | — | — | — | **`117.06 ms`** (`44.64%` MFU, **`13.06 GB`** vs `18.34 GB` legacy) | **`-5.28 GB` saved via CCE (`0` marginal logit VRAM)** |
| **`frontier_moe_32e8`** (`982M/311M`, `32E/Top-8`, `8×1024`) | — | — | `88.33 ms` (`92.7k tok/s`, **`8.25 GB`**) | **`88.36 ms`** (`191.6 TF`, **`8.36 GB`** — zero host sync in 1 CUDA Graph) | Dynamic Top-K routing + CCE + Fused-Bwd-Opt |

### Real-Data `M_FLOP` Compute-Multiplier Ablation (`OSAILABS/model1-openai-math-primer-v1`, 200K Vocab)

Matched 300-step (`4.92M` real math tokens, `rung0` 18L Looped, real `200,064`-vocab `OSAILABS` tokenizer, deterministic `--val-dir` held-out evaluation, Rust loader stall `0.000 ms`):

| Arm (`300` steps) | `val_loss` (`s=0 → s=300`) | Iso-Loss Step vs BF16 | **Est. `M_FLOP`** | Step (ms, H200) | Slab (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FP8 + Fused NorMuon`** (`osai_normuon_step_fast`) | **`12.7020 → 3.1790`** | **`~212`** | **`~1.41×`** | **`88.52`** | **`7,861`** |
| **`BF16 + NorMuon`** | `12.7016 → 3.2033` | `219.5` | **`1.37×`** | `96.15` | `7,701` (`-144 MB`) |
| **`NVFP4 (+RHT+SR+2DW) + NorMuon`** | **`12.7179 → 3.2548`** | **`234.6`** | **`1.28×`** | `157.0` *(H200 emu)* | `7,893` |
| **`MXFP4 (+RHT+SR+2DW) + NorMuon`** | **`12.7070 → 3.2720`** | **`238.3`** | **`1.26×`** | `141.2` *(H200 emu)* | `7,893` |
| `FP8 + AdamW` | `12.7020 → 3.3923` | `283.0` | `1.06×` | **`80.92`** | `8,005` |
| `BlockFP4 (+SR) + AdamW` | `12.6955 → 3.4184` | `294.0` | `1.02×` | `127.7` *(H200 emu)* | `8,037` |
| `BF16 + AdamW` *(Control)* | `12.7016 → 3.4357` | `300.0` | `1.00×` | `84.10` | `7,845` |

### Native Blackwell FP4 (`sm_120a`, RTX 5070, CUDA 13.3) — `osai_fp4.cu` & `osai_moe.cu`

End-to-end quantized GEMM (`BF16 → packed E2M1 + 128×4 swizzled scales → cuBLASLt CUDA_R_4F_E2M1 Tensor Cores → BF16`):

| Shape (`M × N × K`) | `BF16 cuBLASLt` | `FP8 osai_fp8_fast` | **`MXFP4` e2e (native)** | **`NVFP4` e2e (native)** | `NVFP4` GEMM-only |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`16384 × 5632 × 1024`** (`350m w_gu`) | `3.232 ms` (`58.5 TF`) | `1.150 ms` (`164.3 TF`) | **`0.743 ms` (`254.4 TF`, `4.35×`)** | **`0.707 ms` (`267.2 TF`, `4.57×`)** | `0.504 ms` (`374.9 TF`, `6.41×`) |
| **`4096 × 4096 × 4096`** | `2.372 ms` (`57.9 TF`) | `0.863 ms` (`159.3 TF`) | **`0.593 ms` (`231.9 TF`, `4.00×`)** | **`0.661 ms` (`208.0 TF`, `3.59×`)** | `0.320 ms` (`430.0 TF`, `7.42×`) |

- **Sparse Top-K MoE PTX Grouped GEMM (`osai_moe.cu`, `BT=4096, D=1024, FF_exp=512, E=32, K=8`, RTX 5070):** `W_down fwd` `50.71 TF` (**98.0%** of static uniform cuBLAS), `W_gu bwd_dw` `56.96 TF` (**95.6%** of static cuBLAS), single captured CUDA Graph replayed across shifting distributions (including `16/32` empty experts flipping sides) with all 5 fwd+bwd tensors `cos >= 0.9999914` vs FP64.

### Native Tenstorrent Blackhole `p150a` (`11×10` = `110` Tensix Cores, 32 GB GDDR6) — `kernels/tt/`

Zero-Python C++20 `libosai_tt.so` (`13/13` live hardware parity checks PASS):

| Benchmark (`p150a`, 1350 MHz) | Precision / Kernel | Throughput / Latency | Parity (`PCC`) |
| :--- | :--- | :---: | :---: |
| **`4096³` GEMM** | `BF16 HiFi2` / `BFP8_B HiFi2` | **`143.3 TF`** / **`143.7 TF`** | `0.999999` / `0.999984` |
| **`4096³` GEMM** | `BFP8_B LoFi` / **`BFP4_B LoFi`** | **`219.7 TF`** / **`220.7 TF`** | `0.999984` / `0.990548` |
| **Bare-metal `tt-metalium` custom Tensix** | `add_bf16` (FPU) / `softcap_bf16` (SFPU) | **`454.1 GB/s`** (88.7% peak) / **`427.5 GB/s`** | `0.999999` / `0.999998` |
| **Zero-Python Host Dispatch** | Direct `tt-metalium` / **Metal Trace** | **`1.24 µs/op`** / **`0.048 µs/op`** | `1.000000` (`MaxAbs=0`) |

- **Bit-Tight Parity Summary (`tiny_parity`, 6 looped layers):**
  - **BF16 + CCE (8 chunks):** `loss = 7.488138` vs PyTorch FP32 `7.488005` (`abs_diff = 1.33e-4`), `grad_norm = 11.203329` vs FP32 `11.200015` (`rel_diff = 2.95e-4`, `3e-6` agreement between `--cce 0` and `--cce 1 --cce-chunk 32`).
  - **FP4 (`bench/test_fp4_parity.py --mode parity-zeller`):** `BlockFP4` (`2.93%`), `MXFP4` (`1.05%`), `NVFP4` (`0.094%`), `NVFP4 + RHT + SR` (`2.13%`) — all PASS; native Blackwell `MXFP4` has `0 / 92,274,688` diff vs emulated.

## Repository Layout

```text
zeller/
├── src/
│   ├── main.zig              # CLI entrypoint, val-eval, checkpointing & benchmark harness
│   ├── core/                 # Pure-Zig CPU-testable arena, config, safetensors reader & atomic writer
│   ├── model/                # Static-slab Dense/Looped/MoE, Inkling-2-3.76B-Grafted & Blackhole TT trainers
│   └── hal/                  # Direct C-ABI bindings (CUDA, Tenstorrent p150a, Rust loader)
├── kernels/
│   ├── cuda/
│   │   ├── include/          # Public C-ABI headers (zero std::mutex)
│   │   ├── core/             # Context, BF16 GEMM, 128B fast ops, CCE, WGMMA/FP8 MoE, BAR/ShortConv/Engram/Inkling ops
│   │   ├── attention/        # Inline PTX FlashAttention-2 & Hopper sm_90a HGMMA Flash-RPB-Sink
│   │   ├── precision/        # 3-GEMM delayed-scaling FP8 E4M3 & FP4 (BlockFP4/MXFP4/NVFP4)
│   │   └── optim/            # 2D-tiled zero-tiling PolarExpress NorMuon & 1x128 block quantizers
│   └── tt/                   # Live zero-Python Tenstorrent Blackhole (p150a) C++20 tt-metalium HAL & trainer ops
├── loaders/rust/             # Pure-std Rust 128B-aligned async token-shard prefetcher
├── scripts/
│   ├── build_cuda.sh         # Parallel NVCC + Cargo + Zig ReleaseFast build script
│   ├── build_tt.sh           # Tenstorrent Blackhole p150a libosai_tt.so + bench build script
│   └── prepare_shards.py     # HF / local parquet / jsonl -> raw u32 .bin shard generator
├── bench/                    # PyTorch FP32/BF16/FP4 parity & MFU showdown suites
└── docs/                     # Architecture guide & brand assets
```

## Quick Start

```bash
# Pure CPU unit tests (arena aliasing, FLOP/MoE physics, safetensors R/W, TT ABI) — zero GPU required
zig build test

# Build native ReleaseFast Zig + CUDA (+ Rust loader) binary (auto-detects sm_90a / sm_100a / sm_120a)
bash scripts/build_cuda.sh

# Run whole-step CUDA-Graphed BF16, FP8, FP4, NorMuon, and Sparse Top-K MoE training
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision fp8 --cce 1 --fused-bwd-opt 1
./zig-out/bin/zeller --preset frontier350m --batch 16 --seq 1024 --steps 30 --precision nvfp4 --rht 1 --sr 1 --fp4-2d-weights 1 --optimizer normuon
./zig-out/bin/zeller --preset frontier_moe_32e8 --batch 8 --seq 1024 --steps 25 --precision fp8 --cce 1 --fused-bwd-opt 1

# Run native zero-Python Inkling-2-3.76B-Grafted CPT & 4-domain Wave-2 eval on H200 (28.3% MFU, 15.09k tok/s)
./zig-out/bin/zeller --inkling2-dir ~/checkpoints/inkling2-3.6b-osai-graft-v1 --data-dir ~/zeller_data/wave2_10m_goldilocks_iclm --batch 16 --grad-accum 2 --seq 1024 --steps 305 --precision fp8 --optimizer normuon --save-acts full --cce-chunk 2048 --cuda-graph 1

# Build, benchmark & train natively from pure Zig on Tenstorrent Blackhole (p150a) (inside tt-metalium container)
bash scripts/build_tt.sh && ./build/zeller_tt_bench && ./build/zeller_tt_train --parity-check --steps 20
```

## About Zeller

Zeller takes its name from Zeller’s bolete and Zig. The mushroom’s gold rim forms the top stroke of the **Z** in our [logo](./docs/assets/).

[OSAI Labs](https://github.com/osailabs) develops Zeller under the [Apache 2.0 license](./LICENSE).
