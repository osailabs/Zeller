#!/usr/bin/env bash
set -euo pipefail

# Build Zeller's zero-Python native Tenstorrent Blackhole (p150a) shared library
# (build/libosai_tt.so) and live verification/benchmark binary (build/zeller_tt_bench).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Auto-detect Tenstorrent runtime SDK root
TT_METAL_ROOT="${TT_METAL_ROOT:-/opt/venv/lib/python3.10/site-packages/ttnn}"
if [[ ! -d "${TT_METAL_ROOT}/build/lib" ]]; then
  echo "[Zeller-TT] ERROR: Tenstorrent SDK not found at ${TT_METAL_ROOT}/build/lib" >&2
  echo "[Zeller-TT] Run inside tt-metalium container or set TT_METAL_ROOT." >&2
  exit 1
fi

TT_LIB_DIR="${TT_METAL_ROOT}/build/lib"
TT_LIBS_DIR="$(cd "${TT_METAL_ROOT}/.." && pwd)/ttnn.libs"
TT_METAL_COMMIT="${TT_METAL_COMMIT:-c6b3887cf0af65ed112e61e57a856debda329219}"

# Header root (the Python wheel strips host .hpp headers, so use cached sparse checkout)
WORK_CACHE="${TT_BUILD_CACHE:-/home/user/zeller_tt_build}"
TT_HEADERS="${TT_METAL_HEADERS:-${WORK_CACHE}/tt-metal-src}"
TT_DEPS="${TT_DEPS_DIR:-${WORK_CACHE}/deps}"

if [[ ! -d "${TT_HEADERS}/tt_metal/api/tt-metalium" ]]; then
  echo "[Zeller-TT] Fetching matching tt-metal C++ headers (${TT_METAL_COMMIT}) -> ${TT_HEADERS}..."
  mkdir -p "${TT_HEADERS}"
  git -C "${TT_HEADERS}" init -q
  git -C "${TT_HEADERS}" remote add origin https://github.com/tenstorrent/tt-metal.git 2>/dev/null || true
  git -C "${TT_HEADERS}" fetch -q --depth 1 --filter=blob:none origin "${TT_METAL_COMMIT}"
  git -C "${TT_HEADERS}" sparse-checkout init --cone
  git -C "${TT_HEADERS}" sparse-checkout set \
    tt_metal/api tt_metal/hostdevcommon/api tt_metal/third_party tt_stl \
    ttnn/api ttnn/core ttnn/cpp/ttnn/operations
  git -C "${TT_HEADERS}" checkout -q FETCH_HEAD
fi

fetch_dep() {
  local name="$1" url="$2" ref="$3"
  if [[ ! -d "${TT_DEPS}/${name}" ]]; then
    echo "[Zeller-TT] Fetching header-only dep ${name} (${ref})..."
    mkdir -p "${TT_DEPS}/${name}"
    git -C "${TT_DEPS}/${name}" init -q
    git -C "${TT_DEPS}/${name}" remote add origin "${url}"
    git -C "${TT_DEPS}/${name}" fetch -q --depth 1 origin "${ref}"
    git -C "${TT_DEPS}/${name}" checkout -q FETCH_HEAD
  fi
}

mkdir -p "${TT_DEPS}"
fetch_dep fmt           https://github.com/fmtlib/fmt.git              11.1.4
fetch_dep reflect       https://github.com/boost-ext/reflect.git       v1.2.6
fetch_dep enchantum     https://github.com/ZXShady/enchantum.git       8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e
fetch_dep nlohmann_json https://github.com/nlohmann/json.git           v3.11.3
fetch_dep tt-logger     https://github.com/tenstorrent/tt-logger.git   v1.1.8
fetch_dep spdlog        https://github.com/gabime/spdlog.git           v1.15.2
fetch_dep umd           https://github.com/tenstorrent/tt-umd.git      4d4139a3c2d82ad54425866ba1b88e684bd3c868
fetch_dep tracy         https://github.com/tenstorrent-metal/tracy.git a8a542194048195ca9c35725d7ebede33ccb028e

CXX="${CXX:-clang++}"
mkdir -p build

INCLUDES=(
  -Ikernels/tt/include
  -I"${TT_HEADERS}/tt_metal/api"
  -I"${TT_HEADERS}/tt_metal/api/tt-metalium"
  -I"${TT_HEADERS}/tt_metal/hostdevcommon/api"
  -I"${TT_HEADERS}/tt_stl"
  -I"${TT_HEADERS}/ttnn/api"
  -I"${TT_HEADERS}/ttnn/cpp"
  -I"${TT_DEPS}/fmt/include"
  -I"${TT_DEPS}/reflect"
  -I"${TT_DEPS}/enchantum/enchantum/include"
  -I"${TT_DEPS}/nlohmann_json/include"
  -I"${TT_DEPS}/tt-logger/include"
  -I"${TT_DEPS}/spdlog/include"
  -I"${TT_DEPS}/umd/tt-umd/api"
  -I"${TT_DEPS}/tracy/public"
)

CXXFLAGS=(
  -std=c++20 -O3 -fPIC
  -DNTEST
  -DFMT_HEADER_ONLY
  -DSPDLOG_FMT_EXTERNAL
  -DTT_METALIUM_SUPPRESS_DEPRECATED_HEADER_WARNINGS
  -Wno-deprecated-declarations
  -Wno-c++11-narrowing
)

RPATH_ARGS=(-Wl,-rpath,"${TT_LIB_DIR}")
if [[ -d "${TT_LIBS_DIR}" ]]; then
  RPATH_ARGS+=(-Wl,-rpath,"${TT_LIBS_DIR}")
fi

echo "[Zeller-TT] Compiling build/libosai_tt.so (${CXX}, root=${TT_METAL_ROOT})..."
"${CXX}" "${CXXFLAGS[@]}" "${INCLUDES[@]}" \
  -shared kernels/tt/core/osai_tt.cpp \
  -o build/libosai_tt.so \
  -L"${TT_LIB_DIR}" -l:_ttnncpp.so -ltt_metal -ltt_stl -ltt-umd -ldl -lpthread \
  "${RPATH_ARGS[@]}"

echo "[Zeller-TT] Compiling build/zeller_tt_bench..."
"${CXX}" -std=c++20 -O3 -Ikernels/tt/include \
  kernels/tt/bench_tt.cpp \
  -o build/zeller_tt_bench \
  -Lbuild -losai_tt -lm -lpthread \
  -Wl,-rpath,'$ORIGIN' "${RPATH_ARGS[@]}"

echo "[Zeller-TT] Built successfully:"
ls -lh build/libosai_tt.so build/zeller_tt_bench
