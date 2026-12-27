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
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_kernels.cu -o build/osai_kernels.o &
PID1=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/attention/osai_wmma_attn.cu -o build/osai_wmma_attn.o &
PID2=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/optim/osai_normuon.cu -o build/osai_normuon.o &
PID3=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_fast_ops.cu -o build/osai_fast_ops.o &
PID4=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/precision/osai_fp8_fast.cu -o build/osai_fp8_fast.o &
PID5=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/precision/osai_fp4.cu -o build/osai_fp4.o &
PID6=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_cce.cu -o build/osai_cce.o &
PID7=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_moe.cu -o build/osai_moe.o &
PID8=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_arch.cu -o build/osai_arch.o &
PID9=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/core/osai_inkling_ops.cu -o build/osai_inkling_ops.o &
PID10=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/attention/osai_rpb_attn.cu -o build/osai_rpb_attn.o &
PID11=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/distributed/osai_dist.cu -o build/osai_dist.o &
PID12=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/attention/osai_decode_attn.cu -o build/osai_decode_attn.o &
PID13=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/precision/osai_moe_fp4.cu -o build/osai_moe_fp4.o &
PID14=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/attention/osai_inkling_infer.cu -o build/osai_inkling_infer.o &
PID15=$!
"$NVCC" "${NVCC_FLAGS[@]}" -c kernels/cuda/attention/osai_infer_fast.cu -o build/osai_infer_fast.o &
PID16=$!
wait "$PID1" "$PID2" "$PID3" "$PID4" "$PID5" "$PID6" "$PID7" "$PID8" "$PID9" "$PID10" "$PID11" "$PID12" "$PID13" "$PID14" "$PID15" "$PID16"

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
