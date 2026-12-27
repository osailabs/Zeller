# Zeller Architecture

Zeller separates pure-Zig planning and model orchestration from accelerator-specific kernel backends and data loaders so every layer can be tested, swapped, or ported cleanly across NVIDIA Hopper/Blackwell and Tenstorrent Blackhole.

## Layering

1. **Pure-Zig Core (`src/core/`):** Zero GPU or framework imports — runs natively under `zig build test` on any OS.
   - `arena.zig`: Deterministic `256-byte` TMA-aligned `SlabPlanner` (permanent weights/grads/states/activations) and scoped `ScratchPlanner` (liveness-interval aliasing across layer temporaries, CCE chunks, MoE permuted buffers, quantization scratch, and optimizer workspaces).
   - `config.zig`: Dense, Looped, and Sparse Top-K MoE presets (`tiny_parity`, `tiny_moe_parity`, `rung0`, `frontier350m`, `frontier350m_loop3`, `frontier1b`, `frontier1b_loop3`, `frontier_moe_32e8`, `frontier_moe_32e8_loop3`), precision modes (`bf16`, `fp8`, `blockfp4`, `mxfp4`, `nvfp4`), and exact `6N + 12·L_eff·H·d_h·S` FLOP accounting.
   - `arch_spec.zig`: Declarative JSON frontier Architecture DSL (`docs/examples/frontier_arch.json`) + zero-GPU static TMA-256B slab & Roofline physics dry-run planner (`--dry-run-plan`, `analyzeRoofline`, `toModelConfig`).
   - `safetensors.zig` & `safetensors_writer.zig`: Zero-copy `mmap` `.safetensors` reader and atomic temp-sync-rename HuggingFace `.safetensors` checkpoint writer.
   - `tokenizer.zig`: Zero-dependency pure-Zig HuggingFace `tokenizer.json` BPE engine (streaming RFC 8259 cursor, `o200k_base`/`cl100k_base`/`gpt2`, exact GPT-2 `ByteLevel`, v0.20+ array-pair & legacy merges, `added_tokens`, Inkling-2/ChatML/Llama-3 chat formatting; 100% bit-for-bit token parity on real 200K `Inkling-2`, `4.93×` faster load than HF `tokenizers`).
2. **Native Serving (`src/serve/`):**
   - `openai_http.zig`: Pure-Zig threaded HTTP/1.1 OpenAI-compatible server (`GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`) with per-token logprobs, stop sequences, request batching, and zero external web dependencies.
3. **Model Engine (`src/model/`):**
   - `transformer.zig`: Single-slab Dense, Looped, and Sparse Top-K MoE GQA Transformer trainer with Cut-Cross-Entropy (`--cce 1`), `--fused-bwd-opt 1`, Blackwell/Hopper FP4 Grouped MoE (`osai_moe_fp4.cu`), mid-run `--fp4-cooldown-frac` BF16 cooldown, multi-GPU bucketed gradient AllReduce, atomic optimizer checkpointing, forward-only validation eval, and whole-step CUDA Graph capture.
   - `inkling2.zig`: Native zero-Python 48-effective-layer `Inkling-2-3.76B-Grafted` trainer & 4-domain Wave-2 evaluator (`save_acts=full`, 3-GEMM FP8/BF16 Hopper WGMMA MoE, Hopper WGMMA Flash-RPB-Sink, aligned strided CCE + Goldilocks weighting, CUDA Graph capture, atomic resumable checkpointing, live NVML, multi-shard Rust streaming).
   - `inkling2_infer.zig`: Single-slab zero-Python 48-effective-layer `Inkling-2-3.76B-Grafted` inference engine (`Inkling2InferEngine`) with 48 KV caches, 48×4 rolling 3-token static/dynamic `ShortConv` histories, 5-slot `MultiScaleEngramBank` histories, Split-K zero-HBM Fused-RPB + Attention-Sink FlashDecoding, optional `--weight-fp8 1` W8A16 FP8 decode GEMV, CUDA-Graphed forward + dynamic per-request sampling, and built-in prefill-vs-decode parity auditing (`cos = 0.99998515` BF16 / `0.99974739` W8A16 FP8).
   - `infer.zig`: Single-slab zero-Python batched KV-cache inference engine (`ZellerInferEngine`) for Dense, Looped, and Sparse Top-K MoE models with BF16 or FP8 E4M3FN KV-cache (`--kv-fp8 1`), W8A16 FP8 decode GEMV (`--weight-fp8 1`), GPU speculative verification (`--spec-verify`), GPU Top-K/Top-P + Philox sampling, and CUDA-Graphed decode.
   - `tt_trainer.zig` & `tt_infer.zig`: Pure-Zig zero-Python Standard & Looped GQA Transformer trainer (`build/zeller_tt_train`) and DRAM-sharded `BF16`/`BFP8_B`/`BFP4_B` KV-cache + Metal-Trace decode engine (`build/zeller_tt_infer`) running live on Tenstorrent Blackhole (`p150a`).
4. **Hardware & Loader HAL (`src/hal/`):**
   - `cuda.zig`, `dist.zig`, `infer.zig`, `infer_fast.zig`, `inkling_infer.zig`: Zero-overhead `extern "C"` declarations matching `kernels/cuda/include/*.h`.
   - `tt.zig`, `tt_infer.zig`: Zero-overhead `extern "C"` declarations matching `kernels/tt/include/osai_tt{,_infer}.h` (Tenstorrent Blackhole `p150a`).
   - `loader.zig`: Zero-overhead `extern "C"` declarations matching `loaders/rust/include/zeller_loader.h` (`zeller_loader_create_sharded`).
5. **Native Accelerator Kernels (`kernels/`):**
   - `kernels/cuda/include/`: Stable C-ABI headers (`void* stream`, `void* lt_handle`, zero `std::mutex`, zero `libstdc++` ABI coupling).
   - `kernels/cuda/core/`: CUDA context (`osai_cuda_set_device`, `uint4` vectorized grad-norm), BF16 `cuBLASLt` GEMMs, 1-pass `rstd=NULL` RMSNorm & 128-bit fast ops (`osai_fast_ops.cu`), Chunked Cut-Cross-Entropy (`osai_cce.cu`), Hopper `sm_90a` WGMMA (`HGMMA`/`QGMMA`) + Blackwell `mma.sync` 3-GEMM FP8/BF16 Grouped-GEMM Top-K MoE (`osai_moe.cu`), generic `BlockAttnRes`/`ShortConv4`/`Engram` (`osai_arch.cu`), and Inkling-2 `HAS_WEIGHTS` `BAR` / `MessageGate` / `SITU` / `PLE` / Aligned Goldilocks-CCE (`osai_inkling_ops.cu`).
   - `kernels/cuda/attention/`: Inline PTX FlashAttention-2 (`osai_wmma_attn.cu`), Hopper `sm_90a` `HGMMA` + Blackwell `mma.sync` zero-HBM fused-rel Flash-RPB-Sink (`osai_rpb_attn.cu`), Split-K BF16 FlashDecoding + GPU Top-P sampler (`osai_decode_attn.cu`), Split-K FP8 E4M3FN KV-cache FlashDecoding + W8A16 FP8 GEMV + GPU Speculative Verification (`osai_infer_fast.cu`), and Inkling-2 stateful ShortConv/L2Clip/Engram + Split-K Fused-RPB-Sink FlashDecoding (`osai_inkling_infer.cu`).
   - `kernels/cuda/precision/`: Delayed-scaling 3-GEMM FP8 E4M3 (`osai_fp8_fast.cu`), dense FP4 (`osai_fp4.cu`: `BlockFP4`/`MXFP4`/`NVFP4` + RHT/SR/2DW), and native Blackwell `OMMA.SF.16864` / Hopper 4-bit Grouped Sparse MoE (`osai_moe_fp4.cu`).
   - `kernels/cuda/distributed/`: Runtime `dlopen` NCCL 2.x collectives, dedicated `comm_stream`/`copy_stream` zero-host-sync CUDA event sync, `580.7 GB/s` vectorized scaling, and dynamic `dlopen`/`LoadLibraryA` live NVML telemetry (`osai_dist.cu`).
   - `kernels/cuda/optim/`: 2D-tiled zero-tiling PolarExpress NorMuon (`osai_normuon_step_fast`) & `1×128` block quantizers.
   - `kernels/tt/`: Live zero-Python Tenstorrent Blackhole (`p150a`) C++20 `tt-metalium` / `_ttnncpp.so` training (`libosai_tt.so`, 4 custom bare-metal Tensix kernels) and DRAM-sharded `BF16`/`BFP8_B`/`BFP4_B` KV-cache + Metal-Trace inference (`libosai_tt_infer.so`) HALs.
6. **Async Data Loaders & Launchers (`loaders/`, `scripts/`):**
   - `loaders/rust/`: Pure-`std` Rust 128-byte-aligned multi-rank sharded & zero-I/O fast-forward resumable `.bin` shard prefetcher (`zeller_loader_create_sharded`).
   - `scripts/build_cuda.sh`, `scripts/build_tt.sh`, `scripts/build_tt_infer.sh`, `scripts/zeller_run.sh`: Native zero-Python build & SPMD multi-GPU launchers.
   - `scripts/prepare_shards.py`: Streaming HuggingFace / local `.parquet` / `.jsonl` tokenizer & sharded little-endian `uint32` `.bin` + SHA-256 `manifest.json` builder.
