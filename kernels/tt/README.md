# Tenstorrent Blackhole (`p150a`) Native C++ `tt-metalium` Backend

Zero-Python native Tenstorrent Blackhole (`p150a`) HAL for Zeller, compiled into a standalone C-ABI shared library (`libosai_tt.so`, 168 KB, zero `libpython` dependency) directly against `libtt_metal.so` and `_ttnncpp.so` and bound from Zig (`src/hal/tt.zig`).

## Files
- `include/osai_tt.h`: Pure C ABI (opaque `OsaiTtCtx*` / `OsaiTtTensor*`, lifecycle & device telemetry, Metal Trace capture/replay, `BF16` / `BFP8_B` / `BFP4_B` / `F32` tiled tensors with DRAM interleaved, DRAM width-sharded, and L1 interleaved placement, Transformer ops, SGD/AdamW steps, and direct custom `tt-metalium` Tensix kernels).
- `core/osai_tt.cpp`: Native C++20 implementation with exception-safe `extern "C"` boundary, auto-configured `TT_METAL_RUNTIME_ROOT` (via `dladdr` on `libtt_metal.so`), and two embedded bare-metal `tt-metalium` custom Tensix kernels bypassing `ttnn` op dispatch completely:
  - `osai_tt_metal_softcap_bf16`: Explicit RISC-V reader/writer (`TensorAccessor`, 4-tile batched L1 circular buffers) + Blackhole SFPU `softcap_tile(beta, 1/beta)` across all 110 Tensix cores.
  - `osai_tt_metal_add_bf16`: Explicit dual-input RISC-V reader/writer + Tensix FPU `add_tiles` across all 110 Tensix cores.
- `bench_tt.cpp`: Standalone C++ verification & benchmark suite linking only against `libosai_tt.so`.
- `../../src/hal/tt.zig`: Zig `0.14.1` `extern "C"` bindings, typed `Status`/`DType`/`MathFidelity`/`MemLayout` enums, `check(rc)` helper, and ABI unit tests.
- `../../scripts/build_tt.sh`: Build script (LF endings) compiling `build/libosai_tt.so` and `build/zeller_tt_bench` via `clang++` 20.1.8 (`-std=c++20 -O3 -fPIC`).

## Architecture Note (Wheel Headers)
The `ttnn-0.1.dev1` wheel in `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc` ships full native C++ shared libraries (`libtt_metal.so`, `_ttnncpp.so`, `libtt-umd.so`, `libtt_stl.so`) and device kernel headers + SFPI (`riscv-tt-elf-g++`), but strips host `.hpp` headers. `scripts/build_tt.sh` automatically uses a cached sparse header checkout at the matching commit (`c6b3887cf0af65ed112e61e57a856debda329219`) plus header-only deps (`fmt` 11.1.4, `reflect` v1.2.6, `enchantum`, `nlohmann/json` v3.11.3, `tt-logger` v1.1.8, `spdlog` v1.15.2, `tt-umd`, `tracy`).

## Build & Run
Inside the `tt-metalium` Docker container (with `/dev/tenstorrent` and `/dev/hugepages-1G` mounted):
```bash
bash scripts/build_tt.sh
./build/zeller_tt_bench
```

Locally verify Zig bindings (no GPU/TT device needed):
```bash
zig test src/hal/tt.zig
```

## Live Blackhole `p150a` Verification & Benchmarks
Measured on `devbox` (`ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc`, firmware `19.18.0`, KMD `2.13.0`):
- **Device:** Tenstorrent Blackhole (`p150a`)
- **Tensix Grid:** `11x10` (110 compute cores)
- **DRAM:** `31.88 GiB` across `8` GDDR6 channels
- **AI Clock:** `1350 MHz`
- **Cold Init Time:** `244.9 ms`
- **Result:** `0 failure(s)` (13/13 checks passed)

### 1. Numerical Parity vs CPU FP32 Reference
| Kernel / Op | PCC | Threshold | MaxAbs | Status |
| :--- | ---: | ---: | ---: | :---: |
| `tt-metalium softcap_bf16` (`1024x1024`) | `0.999998` | `>= 0.9999` | `0.084408` | PASS |
| `tt-metalium add_bf16` (`1024x1024`) | `0.999999` | `>= 0.9999` | `0.017578` | PASS |
| `matmul BF16 HiFi4` (`256x512x256`) | `0.999999` | `>= 0.9990` | `0.004015` | PASS |
| `matmul BFP8_B HiFi2` (`256x512x256`) | `0.999984` | `>= 0.9950` | `0.016238` | PASS |
| `matmul BFP4_B LoFi` (`256x512x256`) | `0.990548` | `>= 0.9700` | `0.452094` | PASS |
| `rmsnorm_fwd BF16` (`128x1024`) | `0.999999` | `>= 0.9990` | `0.010790` | PASS |
| `swiglu_fwd BF16` (`128x1024`) | `0.999997` | `>= 0.9990` | `0.099255` | PASS |
| `soft_swiglu_fwd BF16` (`128x1024`) | `0.999993` | `>= 0.9980` | `0.128252` | PASS |
| `sdpa_causal_fwd BF16` (`1x4x128x64`) | `0.999857` | `>= 0.9990` | `0.015361` | PASS |
| 1-layer block (`RMSNorm+SoftSwiGLU+Res`) | `0.999994` | `>= 0.9990` | `0.005950` | PASS |
| On-device `SGD` step (`W -= lr*dW`) | `0.999999` | `>= 0.9999` | `0.001099` | PASS |
| On-device `AdamW` step (`step=1`) | `0.999998` | `>= 0.9990` | `0.002057` | PASS |
| Metal Trace replay `add_bf16` verify | `1.000000` | `>= 0.9999` | `0.000000` | PASS |

### 2. GEMM Throughput (Eager vs 10-op Amortized Metal Trace Replay)
| Shape (`M x K x N`) | DType | Fidelity | Eager (`us`) | Eager (`TFLOPS`) | Trace (`us`) | Trace (`TFLOPS`) | Host (`us/op`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `1024x1024x1024` | `BF16` | `HiFi2` | 43.6 | 49.25 | 44.3 | 48.48 | 7.4 |
| `1024x1024x1024` | `BFP8_B` | `HiFi2` | 38.6 | 55.64 | 39.3 | 54.61 | 7.3 |
| `1024x1024x1024` | `BFP8_B` | `LoFi` | 38.4 | 55.91 | 38.7 | 55.49 | 16.8 |
| `1024x1024x1024` | `BFP4_B` | `LoFi` | 35.8 | 59.91 | 36.6 | 58.63 | 7.1 |
| `2048x2048x2048` | `BF16` | `HiFi2` | 165.8 | 103.62 | 166.8 | 103.01 | 7.4 |
| `2048x2048x2048` | `BFP8_B` | `HiFi2` | 162.2 | 105.95 | 163.0 | 105.40 | 7.5 |
| `2048x2048x2048` | `BFP8_B` | `LoFi` | 118.1 | 145.48 | 118.3 | 145.21 | 17.8 |
| `2048x2048x2048` | `BFP4_B` | `LoFi` | 115.0 | 149.34 | 115.8 | 148.36 | 7.3 |
| `4096x4096x4096` | `BF16` | `HiFi2` | 959.5 | **143.25** | 962.3 | 142.83 | 7.9 |
| `4096x4096x4096` | `BFP8_B` | `HiFi2` | 957.8 | **143.50** | 956.8 | 143.65 | 7.7 |
| `4096x4096x4096` | `BFP8_B` | `LoFi` | 625.6 | **219.69** | 626.0 | 219.56 | 7.6 |
| `4096x4096x4096` | `BFP4_B` | `LoFi` | 622.6 | **220.74** | 623.2 | 220.53 | 7.4 |
| `1024x1024x2816` | `BF16` | `HiFi2` | 78.5 | 75.28 | 79.3 | 74.52 | 7.2 |
| `1024x1024x2816` | `BFP8_B` | `HiFi2` | 76.6 | 77.11 | 77.4 | 76.32 | 7.4 |
| `1024x1024x2816` | `BFP8_B` | `LoFi` | 60.9 | 96.93 | 61.7 | 95.67 | 7.4 |
| `1024x1024x2816` | `BFP4_B` | `LoFi` | 60.3 | 97.86 | 60.8 | 97.06 | 7.2 |
| `32x2304x6560` | `BF16` | `HiFi2` | 65.2 | 14.83 | 66.4 | 14.57 | 7.5 |
| `32x2304x6560` | `BFP8_B` | `HiFi2` | 56.0 | 17.29 | 57.1 | 16.93 | 7.4 |
| `32x2304x6560` | `BFP8_B` | `LoFi` | 56.0 | 17.27 | 57.0 | 16.98 | 14.9 |
| `32x2304x6560` | `BFP4_B` | `LoFi` | 55.6 | 17.40 | 56.7 | 17.06 | 7.2 |

### 3. Direct Custom `tt-metalium` Tensix Kernel Bandwidth (`4096x4096` BF16)
| Kernel | Traffic | Eager (`us`) | Eager (`GB/s`) | Trace (`us`) | Trace (`GB/s`) | Host (`us/op`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `softcap_bf16` (SFPU `softcap_tile`) | 64 MB RW | 157.0 | 427.5 | 157.8 | 425.3 | 6.7 |
| `add_bf16` (FPU `add_tiles`) | 96 MB RW | 221.7 | **454.1** | 221.9 | **453.7** | 6.1 |

### 4. Zero-Python Host Dispatch Latency (`64x64` BF16, 200 ops)
| Dispatch Path | Latency |
| :--- | ---: |
| Direct `tt-metalium` `softcap_bf16` enqueue | **1.24 us/op** |
| Direct `tt-metalium` `add_bf16` enqueue | **1.38 us/op** |
| `ttnn-cpp` `add` enqueue | 19.58 us/op |
| Metal Trace replay (10 `add_bf16` ops/replay) | **0.48 us/replay** host (`0.048 us/op`), **2.04 us/op** device+host |
