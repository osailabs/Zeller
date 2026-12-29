#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${CUDA_HOME}/bin/nvcc"
ZIG="${ZIG:-$HOME/.local/bin/zig}"
if ! command -v "$ZIG" >/dev/null 2>&1; then
  ZIG="$(command -v zig)"
fi

# Auto-detect GPU SM architecture (sm_90a on H200/H100, sm_100a on B200, sm_120a on RTX 50-series Blackwell)
if [[ -z "${CUDA_ARCH:-}" ]]; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  if [[ "$CAP" == "90" ]]; then
    CUDA_ARCH="sm_90a"
  elif [[ "$CAP" == "120" ]]; then
    CUDA_ARCH="sm_120a"
  elif [[ "$CAP" == "100" ]]; then
    CUDA_ARCH="sm_100a"
  else
    CUDA_ARCH="sm_${CAP}"
  fi
fi

echo "[Zeller] Compiling native CUDA/PTX/FP8/FP4/NorMuon kernels (arch=${CUDA_ARCH}, cuda=${CUDA_HOME})..."
mkdir -p build
NVCC_FLAGS=(-O3 --use_fast_math -std=c++17 -gencode "arch=compute_${CUDA_ARCH#sm_},code=${CUDA_ARCH}" -Xcompiler -fPIC -Ikernels/cuda/include -I"${CUDA_HOME}/include")

PIDS=()
SRCS=()
OBJS=()
compile_cu() {
  local src="$1"
  local obj="$2"
  "$NVCC" "${NVCC_FLAGS[@]}" -c "$src" -o "$obj" &
  PIDS+=("$!")
  SRCS+=("$src")
  OBJS+=("$obj")
}

compile_cu kernels/cuda/core/osai_kernels.cu build/osai_kernels.o
compile_cu kernels/cuda/attention/osai_wmma_attn.cu build/osai_wmma_attn.o
compile_cu kernels/cuda/optim/osai_normuon.cu build/osai_normuon.o
compile_cu kernels/cuda/core/osai_fast_ops.cu build/osai_fast_ops.o
compile_cu kernels/cuda/precision/osai_fp8_fast.cu build/osai_fp8_fast.o
compile_cu kernels/cuda/precision/osai_fp4.cu build/osai_fp4.o
compile_cu kernels/cuda/core/osai_cce.cu build/osai_cce.o
compile_cu kernels/cuda/core/osai_moe.cu build/osai_moe.o
compile_cu kernels/cuda/core/osai_arch.cu build/osai_arch.o
compile_cu kernels/cuda/core/osai_inkling_ops.cu build/osai_inkling_ops.o
compile_cu kernels/cuda/attention/osai_rpb_attn.cu build/osai_rpb_attn.o
compile_cu kernels/cuda/distributed/osai_dist.cu build/osai_dist.o
compile_cu kernels/cuda/attention/osai_decode_attn.cu build/osai_decode_attn.o
compile_cu kernels/cuda/precision/osai_moe_fp4.cu build/osai_moe_fp4.o
compile_cu kernels/cuda/precision/osai_sub1x_bwd.cu build/osai_sub1x_bwd.o
compile_cu kernels/cuda/attention/osai_inkling_infer.cu build/osai_inkling_infer.o
compile_cu kernels/cuda/attention/osai_infer_fast.cu build/osai_infer_fast.o

COMPILE_FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[Zeller] Error: failed to compile ${SRCS[$i]} -> ${OBJS[$i]}" >&2
    COMPILE_FAIL=1
  fi
done
if [[ "$COMPILE_FAIL" -ne 0 ]]; then
  echo "[Zeller] Aborting link because one or more CUDA compilation units failed." >&2
  exit 1
fi

RUST_FLAG="-Drust_loader=false"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
if [[ -d loaders/rust ]] && command -v "$CARGO" >/dev/null 2>&1; then
  echo "[Zeller] Building Rust async token-shard prefetcher (${CARGO})..."
  (cd loaders/rust && "$CARGO" build --release)
  RUST_FLAG="-Drust_loader=true"
fi

echo "[Zeller] Linking ReleaseFast Zig + CUDA (+ Rust) binary via ${ZIG}..."
"$ZIG" build -Doptimize=ReleaseFast -Dcuda=true "${RUST_FLAG}" -Dcuda_home="${CUDA_HOME}" -Dcuda_obj="build/osai_kernels.o"

echo "[Zeller] Built successfully: ${REPO_ROOT}/zig-out/bin/zeller"
