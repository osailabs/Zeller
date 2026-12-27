# Tenstorrent Blackhole (`p150a`) Native C++ `tt-metalium` Backend (Roadmap)

This directory will house Zeller's zero-Python Tenstorrent Blackhole (`p150a`) HAL built directly against the C++ `libtt_metal.so` / `_ttnncpp.so` / `tt-llk` headers — bypassing Python `ttnn` dispatch overhead with the same clean C-ABI boundary used by `kernels/cuda/include/`.

## Planned Components
- `include/osai_tt.h`: C-ABI device, DRAM-sharded buffer, and command-queue interface for `src/hal/tt.zig`.
- `core/`: Persistent DRAM-sharded BF16 / BFP8 / BFP4 linear & tile-program dispatch.
- `attention/`: Native Tensix FlashAttention & sliding-window GQA kernels.
