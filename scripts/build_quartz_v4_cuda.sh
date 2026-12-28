#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CUDA_HOME="${CUDA_HOME:-/home/cameron/cuda-env}"
if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  CUDA_HOME="/usr/local/cuda"
fi
NVCC="${CUDA_HOME}/bin/nvcc"
ZIG="${ZIG:-/home/cameron/.local/bin/zig}"
if [[ ! -x "$ZIG" ]]; then
  ZIG="$(command -v zig)"
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  if [[ "$CAP" == "120" ]]; then
    CUDA_ARCH="sm_120a"
  elif [[ "$CAP" == "100" ]]; then
    CUDA_ARCH="sm_100a"
  elif [[ "$CAP" == "90" ]]; then
    CUDA_ARCH="sm_90a"
  else
    CUDA_ARCH="sm_${CAP}"
  fi
fi

STAGE_DIR="$(mktemp -d /tmp/quartz_v4_build.XXXXXX)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

mkdir -p "${REPO_ROOT}/build"

echo "[Quartz v0.4] Compiling kernels/cuda/quartz/osai_quartz_v4.cu (arch=${CUDA_ARCH}, cuda=${CUDA_HOME})..."
"$NVCC" -O3 -std=c++17 \
  -gencode "arch=compute_${CUDA_ARCH#sm_},code=${CUDA_ARCH}" \
  -Xcompiler -fPIC \
  -Xptxas=-v \
  -I"${REPO_ROOT}/kernels/cuda/quartz" \
  -I"${CUDA_HOME}/include" \
  -c "${REPO_ROOT}/kernels/cuda/quartz/osai_quartz_v4.cu" \
  -o "${STAGE_DIR}/osai_quartz_v4.o" \
  2>&1 | tee "${STAGE_DIR}/ptxas.log"

if grep -E '([1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads|[1-9][0-9]* bytes stack frame)' "${STAGE_DIR}/ptxas.log"; then
  echo "[Quartz v0.4] ERROR: register spills or local stack frame detected!" >&2
  exit 1
fi
echo "[Quartz v0.4] ZERO_SPILLS_VERIFIED"

echo "[Quartz v0.4] Building standalone ReleaseFast Zig binary (ZERO libpython)..."
ZIG_GLOBAL_CACHE_DIR="${STAGE_DIR}/zig-global-cache" \
ZIG_LOCAL_CACHE_DIR="${STAGE_DIR}/zig-local-cache" \
"$ZIG" build-exe \
  "${REPO_ROOT}/src/quartz/cuda_engine_v4.zig" \
  "${STAGE_DIR}/osai_quartz_v4.o" \
  -target x86_64-linux-gnu \
  -O ReleaseFast \
  -lc -lstdc++ -lm -lcudart -lcublasLt \
  -L"${CUDA_HOME}/targets/x86_64-linux/lib" \
  -L"${CUDA_HOME}/lib" \
  -rpath "${CUDA_HOME}/targets/x86_64-linux/lib" \
  -rpath "${CUDA_HOME}/lib" \
  -I"${REPO_ROOT}/kernels/cuda/quartz" \
  -femit-bin="${STAGE_DIR}/quartz_v4_train"

install -m 0755 "${STAGE_DIR}/quartz_v4_train" "${REPO_ROOT}/build/quartz_v4_train"

if ldd "${REPO_ROOT}/build/quartz_v4_train" | grep -i libpython; then
  echo "[Quartz v0.4] ERROR: libpython linkage detected!" >&2
  exit 1
fi
echo "[Quartz v0.4] ZERO_LIBPYTHON_VERIFIED"
echo "[Quartz v0.4] Built successfully: ${REPO_ROOT}/build/quartz_v4_train"
