#!/usr/bin/env bash
set -euo pipefail

# Build Zeller's zero-Python native Tenstorrent Blackhole (p150a) KV-cache
# autoregressive inference shared library (build/libosai_tt_infer.so) and
# standalone pure-Zig executable (build/zeller_tt_infer).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Auto-detect Tenstorrent runtime SDK root
TT_METAL_ROOT="${TT_METAL_ROOT:-/opt/venv/lib/python3.10/site-packages/ttnn}"
if [[ ! -d "${TT_METAL_ROOT}/build/lib" ]]; then
  echo "[Zeller-TT-Infer] ERROR: Tenstorrent SDK not found at ${TT_METAL_ROOT}/build/lib" >&2
  echo "[Zeller-TT-Infer] Run inside tt-metalium container or set TT_METAL_ROOT." >&2
  exit 1
fi

TT_LIB_DIR="${TT_METAL_ROOT}/build/lib"
TT_LIBS_DIR="$(cd "${TT_METAL_ROOT}/.." && pwd)/ttnn.libs"
TT_METAL_COMMIT="${TT_METAL_COMMIT:-c6b3887cf0af65ed112e61e57a856debda329219}"

# Header root (reuse cached sparse checkout from build_tt.sh)
WORK_CACHE="${TT_BUILD_CACHE:-/home/user/zeller_tt_build}"
TT_HEADERS="${TT_METAL_HEADERS:-${WORK_CACHE}/tt-metal-src}"
TT_DEPS="${TT_DEPS_DIR:-${WORK_CACHE}/deps}"

if [[ ! -d "${TT_HEADERS}/tt_metal/api/tt-metalium" ]]; then
  echo "[Zeller-TT-Infer] Fetching matching tt-metal C++ headers (${TT_METAL_COMMIT}) -> ${TT_HEADERS}..."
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
    echo "[Zeller-TT-Infer] Fetching header-only dep ${name} (${ref})..."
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

echo "[Zeller-TT-Infer] Compiling build/libosai_tt_infer.so (${CXX}, root=${TT_METAL_ROOT})..."
"${CXX}" "${CXXFLAGS[@]}" "${INCLUDES[@]}" \
  -shared kernels/tt/core/osai_tt_infer.cpp \
  -o build/libosai_tt_infer.so \
  -L"${TT_LIB_DIR}" -l:_ttnncpp.so -ltt_metal -ltt_stl -ltt-umd -ldl -lpthread \
  "${RPATH_ARGS[@]}"

# Auto-detect Zig 0.14.1 compiler for the standalone pure-Zig inference binary
ZIG_BIN="${ZIG:-}"
if [[ -z "${ZIG_BIN}" ]] || [[ ! -x "${ZIG_BIN}" ]]; then
  for cand in \
    "$(command -v zig 2>/dev/null || true)" \
    "${HOME}/.local/bin/zig" \
    "/home/user/.local/bin/zig" \
    "/home/user/.local/opt/zig-x86_64-linux-0.14.1/zig" \
    "/opt/zig/zig"; do
    if [[ -n "${cand}" ]] && [[ -x "${cand}" ]]; then
      ZIG_BIN="${cand}"
      break
    fi
  done
fi

BUILT_ARTIFACTS=(build/libosai_tt_infer.so)
if [[ -n "${ZIG_BIN}" ]] && [[ -f "src/model/tt_infer.zig" ]]; then
  echo "[Zeller-TT-Infer] Compiling build/zeller_tt_infer (${ZIG_BIN} $("${ZIG_BIN}" version))..."
  ZIG_RPATH_ARGS=(-rpath '$ORIGIN' -rpath "${TT_LIB_DIR}")
  if [[ -d "${TT_LIBS_DIR}" ]]; then
    ZIG_RPATH_ARGS+=(-rpath "${TT_LIBS_DIR}")
  fi
  "${ZIG_BIN}" build-exe -O ReleaseFast \
    --dep tt_infer_hal --dep config --dep safetensors \
    -Mroot=src/model/tt_infer.zig \
    -Mtt_infer_hal=src/hal/tt_infer.zig \
    -Mconfig=src/core/config.zig \
    -Msafetensors=src/core/safetensors.zig \
    -lc -Lbuild -losai_tt_infer "${ZIG_RPATH_ARGS[@]}" \
    -femit-bin=build/zeller_tt_infer
  BUILT_ARTIFACTS+=(build/zeller_tt_infer)
else
  echo "[Zeller-TT-Infer] ERROR: Zig compiler not found (or src/model/tt_infer.zig missing)." >&2
  exit 1
fi

echo "[Zeller-TT-Infer] Built successfully:"
ls -lh "${BUILT_ARTIFACTS[@]}"
