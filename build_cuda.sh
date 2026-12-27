#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${CUDA_HOME}/bin/nvcc"
ZIG="${ZIG:-$HOME/.local/bin/zig}"
if ! command -v "$ZIG" >/dev/null 2>&1; then
  ZIG="$(command -v zig)"
fi

# Auto-detect GPU SM architecture (sm_90a on H200/H100, sm_120a on Blackwell)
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

echo "[Zeller] Compiling native CUDA/cuBLASLt kernels (arch=${CUDA_ARCH}, cuda=${CUDA_HOME})..."
mkdir -p build
"$NVCC" -O3 --use_fast_math -std=c++17 \
  -gencode "arch=compute_${CUDA_ARCH#sm_},code=${CUDA_ARCH}" \
  -Xcompiler -fPIC \
  -I"${CUDA_HOME}/include" \
  -c src/cuda/osai_kernels.cu -o build/osai_kernels.o

echo "[Zeller] Linking ReleaseFast Zig + CUDA binary via ${ZIG}..."
"$ZIG" build -Doptimize=ReleaseFast -Dcuda=true -Dcuda_home="${CUDA_HOME}" -Dcuda_obj="build/osai_kernels.o"

echo "[Zeller] Built successfully: ${SCRIPT_DIR}/zig-out/bin/zeller"
