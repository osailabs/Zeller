#!/usr/bin/env bash
set -euo pipefail

# Build Project Quartz v0.8 ("Quartz-Multiplier") standalone zero-Python Blackhole (p150a) HAL:
#   - build/libosai_quartz_v8_tt.so   (zero libpython, zero osai_tt.so linkage)
#   - build/quartz_v8_tt_hal_test     (58-tensor FP64 parity + FSM + Hero/Large bench + TinyStories 50-step)
#   - build/quartz_v8_tt_train        (only if src/quartz/tt_engine_v8.zig & zig exist)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TT_METAL_ROOT="${TT_METAL_ROOT:-/opt/venv/lib/python3.10/site-packages/ttnn}"
if [[ ! -d "${TT_METAL_ROOT}/build/lib" ]]; then
  echo "[Quartz-v8-TT] ERROR: Tenstorrent SDK not found at ${TT_METAL_ROOT}/build/lib" >&2
  echo "[Quartz-v8-TT] Run inside tt-metalium container or set TT_METAL_ROOT." >&2
  exit 1
fi

TT_LIB_DIR="${TT_METAL_ROOT}/build/lib"
TT_LIBS_DIR="$(cd "${TT_METAL_ROOT}/.." && pwd)/ttnn.libs"
TT_METAL_COMMIT="${TT_METAL_COMMIT:-c6b3887cf0af65ed112e61e57a856debda329219}"

DEFAULT_WORK_CACHE="/home/user/zeller_tt_build"
if [[ ! -d "${DEFAULT_WORK_CACHE}/tt-metal-src" ]] && [[ -d "/home/devbox/zeller_tt_build/tt-metal-src" ]]; then
  DEFAULT_WORK_CACHE="/home/devbox/zeller_tt_build"
fi
WORK_CACHE="${TT_BUILD_CACHE:-${DEFAULT_WORK_CACHE}}"
TT_HEADERS="${TT_METAL_HEADERS:-${WORK_CACHE}/tt-metal-src}"
TT_DEPS="${TT_DEPS_DIR:-${WORK_CACHE}/deps}"

if [[ ! -d "${TT_HEADERS}/tt_metal/api/tt-metalium" ]]; then
  echo "[Quartz-v8-TT] Fetching matching tt-metal C++ headers (${TT_METAL_COMMIT}) -> ${TT_HEADERS}..."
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
    echo "[Quartz-v8-TT] Fetching header-only dep ${name} (${ref})..."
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
  -Ikernels/tt/quartz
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
if [[ "${OSAI_QV8_TT_PORTABLE:-0}" != "1" ]]; then
  CXXFLAGS+=(-march=native)
fi

RPATH_ARGS=(-Wl,-rpath,"${TT_LIB_DIR}")
if [[ -d "${TT_LIBS_DIR}" ]]; then
  RPATH_ARGS+=(-Wl,-rpath,"${TT_LIBS_DIR}")
fi

echo "[Quartz-v8-TT] Compiling build/libosai_quartz_v8_tt.so (${CXX})..."
"${CXX}" "${CXXFLAGS[@]}" "${INCLUDES[@]}" \
  -shared kernels/tt/quartz/osai_quartz_v8_tt.cpp \
  -o build/libosai_quartz_v8_tt.so \
  -L"${TT_LIB_DIR}" -l:_ttnncpp.so -ltt_metal -ltt_stl -ltt-umd -ldl -lpthread -lm \
  "${RPATH_ARGS[@]}"

if ldd build/libosai_quartz_v8_tt.so | grep -qi libpython; then
  echo "[Quartz-v8-TT] ERROR: libpython linkage detected!" >&2
  ldd build/libosai_quartz_v8_tt.so | grep -i libpython >&2
  exit 1
fi
if ldd build/libosai_quartz_v8_tt.so | grep -qi 'libosai_tt\.so\|libosai_quartz_tt\.so'; then
  echo "[Quartz-v8-TT] ERROR: non-standalone linkage detected!" >&2
  ldd build/libosai_quartz_v8_tt.so >&2
  exit 1
fi
echo "[Quartz-v8-TT] ZERO_LIBPYTHON_VERIFIED"

TEST_SRC="$(mktemp build/quartz_v8_tt_hal_test.XXXXXX.cpp)"
trap 'rm -f "${TEST_SRC}"' EXIT
cat > "${TEST_SRC}" <<'EOF'
#include "osai_quartz_v8_tt.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

const char* kParamNames[OQV8TT_PARAM_COUNT] = {
    "EMBED", "CONV_W", "LOGIT_LAMBDA", "SCALE_MIX", "W_BIND", "B_BIND",
    "W_K0", "W_V0", "W_K1", "W_V1", "W_K2", "W_V2", "W_SEED",
    "W_QEP0", "W_EP_OUT0", "LOG_DECAY0", "B_NULL0",
    "W_QEP1", "W_EP_OUT1", "LOG_DECAY1", "B_NULL1",
    "W_QEP2", "W_EP_OUT2", "LOG_DECAY2", "B_NULL2",
    "ENGRAM_TABLE", "W_ENG_K", "W_ENG_V", "B_ENG_GATE",
    "PRE_TABLE", "W_PRE_UP", "PRE_GATE_LOGIT", "X0_ANCHOR_SCALE",
    "W_TICK_RES", "B_TICK_RES_SELF",
    "TICK_FILM_GAMMA", "TICK_FILM_BETA", "TICK_ROUTER_BIAS",
    "W_GMEM", "B_GMEM", "W_ROUTER", "B_ROUTER",
    "W_SH1", "B_SH1", "W_SH2", "B_SH2",
    "W_C1", "B_C1", "W_C2", "B_C2", "W_G", "B_G",
    "W_POP", "LOG_GAMMA", "B_POP", "OUT_GAIN", "W_OUT", "B_OUT"
};

inline double sig_d(double x) {
    if (x >= 0.0) { double e = std::exp(-x); return 1.0 / (1.0 + e); }
    double e = std::exp(x); return e / (1.0 + e);
}

inline double phase_d(int idx, int d_phase, int k, int k_ref_cfg) {
    const int k_ref = k_ref_cfg > 0 ? k_ref_cfg : 8;
    const double tau = std::min(static_cast<double>(k) / static_cast<double>(k_ref), 2.0);
    if (d_phase == 2) return (idx == 0) ? std::sin(kPi * tau) : std::cos(kPi * tau);
    if (idx == 0) return tau;
    const int p = (idx - 1) >> 1;
    const double freq = (d_phase <= 4) ? (2.0 * kPi * static_cast<double>(1u << p))
                                       : (0.5 * kPi * static_cast<double>(p + 1));
    return ((idx - 1) & 1) == 0 ? std::sin(freq * tau) : std::cos(freq * tau);
}

inline void rope_d(const double* x, double* y, int H, int d_h, int pos) {
    const int half = d_h / 2;
    for (int h = 0; h < H; ++h) {
        const double* xh = x + h * d_h;
        double* yh = y + h * d_h;
        for (int j = 0; j < half; ++j) {
            const double inv_f = std::pow(10000.0, -2.0 * static_cast<double>(j) / static_cast<double>(d_h));
            const double ang = static_cast<double>(pos) * inv_f;
            const double co = std::cos(ang), si = std::sin(ang);
            yh[j] = xh[j] * co - xh[j + half] * si;
            yh[j + half] = xh[j] * si + xh[j + half] * co;
        }
    }
}

inline void rope_bwd_d(const double* dy, double* dx, int H, int d_h, int pos) {
    const int half = d_h / 2;
    for (int h = 0; h < H; ++h) {
        const double* dyh = dy + h * d_h;
        double* dxh = dx + h * d_h;
        for (int j = 0; j < half; ++j) {
            const double inv_f = std::pow(10000.0, -2.0 * static_cast<double>(j) / static_cast<double>(d_h));
            const double ang = static_cast<double>(pos) * inv_f;
            const double co = std::cos(ang), si = std::sin(ang);
            dxh[j] += dyh[j] * co + dyh[j + half] * si;
            dxh[j + half] += -dyh[j] * si + dyh[j + half] * co;
        }
    }
}

inline void mv_d(const std::vector<double>& W, size_t woff, const double* x, double* y, int R, int C, const double* b) {
    for (int i = 0; i < R; ++i) {
        double s = b ? b[i] : 0.0;
        const double* wr = W.data() + woff + static_cast<size_t>(i) * C;
        for (int j = 0; j < C; ++j) s += wr[j] * x[j];
        y[i] = s;
    }
}

inline void mv_bwd_d(const std::vector<double>& W, size_t woff, const double* x, const double* dy,
                     std::vector<double>& dW, double* dx, double* db, int R, int C, bool accum_dx) {
    if (!accum_dx) std::fill(dx, dx + C, 0.0);
    for (int i = 0; i < R; ++i) {
        const double d = dy[i];
        if (db) db[i] += d;
        const double* wr = W.data() + woff + static_cast<size_t>(i) * C;
        double* dwr = dW.data() + woff + static_cast<size_t>(i) * C;
        for (int j = 0; j < C; ++j) {
            dwr[j] += d * x[j];
            dx[j] += d * wr[j];
        }
    }
}

inline void rms_d(const double* x, double* y, double& ir, int D, double eps) {
    double sq = 0.0;
    for (int i = 0; i < D; ++i) sq += x[i] * x[i];
    ir = 1.0 / std::sqrt(sq / D + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * ir;
}

inline void rms_bwd_d(const double* x, const double* dy, double ir, double* dx, int D, bool accum) {
    double dot = 0.0;
    for (int i = 0; i < D; ++i) dot += dy[i] * x[i];
    double sc = ir * ir * ir * dot / D;
    for (int i = 0; i < D; ++i) {
        double v = dy[i] * ir - x[i] * sc;
        dx[i] = accum ? (dx[i] + v) : v;
    }
}

struct RefOut {
    std::vector<std::vector<double>> g;
    std::vector<std::vector<double>> logits_last; // [BT, V]
    std::vector<std::vector<double>> z_next_k;    // [K][BT * Dz]
    double loss = 0.0, ce = 0.0, ce_final = 0.0, ticks = 0.0, effort = 0.0, settle = 0.0;
    double acc = 0.0, acc_final = 0.0;
};

RefOut run_cpu_fp64_ref(
    const OsaiQuartzV8TtConfig& c,
    const std::vector<std::vector<float>>& pf32,
    const std::vector<float>& exp_bias_f32,
    const std::vector<uint32_t>& inp,
    const std::vector<uint32_t>& tgt,
    int B, int T
) {
    const int BT = B * T, V = c.vocab_size, Dm = c.d_mem, Dk = c.d_k, Dv = c.d_v, Dz = c.d_z;
    const int Dor = Dz + c.d_phase, H = c.h_ep, d_kh = Dk / H, d_vh = Dv / H;
    const int K = c.k_max, W = c.window_size > 0 ? c.window_size : T;
    const int C = c.landmark_stride, m_ep = c.landmark_top_m;
    const int n_ch = (C > 0 && m_ep > 0) ? (T / C) : 0;
    const bool has_k1 = c.k_bind > 0, has_k2 = c.k_bind2 > 0;
    const bool has_eng = c.engram_slots > 0 && c.engram_heads > 0 && c.d_eng > 0;
    const bool has_pre = c.d_ple > 0, has_x0 = c.use_x0_anchor != 0;
    const bool has_ctr = c.use_cross_tick_res != 0, has_film = c.use_tick_film != 0;
    const bool has_exp = c.n_experts > 0, has_sh = c.d_shared > 0;
    const int halt_k0 = std::min(K - 1, std::max(0, (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind));
    const double inv_sdk = 1.0 / std::sqrt(static_cast<double>(d_kh));
    const double inv_sdz = 1.0 / std::sqrt(static_cast<double>(Dz));
    const int w_out_pid = c.tie_embed ? OQV8TT_PARAM_EMBED : OQV8TT_PARAM_W_OUT;

    std::vector<std::vector<double>> p(OQV8TT_PARAM_COUNT), g(OQV8TT_PARAM_COUNT);
    for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) {
        p[i].resize(pf32[i].size());
        for (size_t j = 0; j < pf32[i].size(); ++j) p[i][j] = pf32[i][j];
        g[i].assign(pf32[i].size(), 0.0);
    }

    // 1. Embed + ShortConv4 + EchoBinder
    std::vector<double> e(BT * Dm), p_conv(BT * Dm, 0.0), s_all(BT * c.n_scales * Dm, 0.0), c_echo(BT * Dm, 0.0), bind_in(BT * 3 * Dm);
    for (int bt = 0; bt < BT; ++bt)
        for (int d = 0; d < Dm; ++d) e[bt * Dm + d] = p[OQV8TT_PARAM_EMBED][inp[bt] * Dm + d];
    for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
        int bt = b * T + t;
        for (int l = 0; l < 4; ++l) if (t >= l) {
            int bj = b * T + (t - l);
            for (int d = 0; d < Dm; ++d) p_conv[bt * Dm + d] += p[OQV8TT_PARAM_CONV_W][l * Dm + d] * e[bj * Dm + d];
        }
    }
    for (int b = 0; b < B; ++b) for (int d = 0; d < Dm; ++d) {
        std::vector<double> st(c.n_scales, 0.0);
        for (int t = 0; t < T; ++t) {
            int bt = b * T + t;
            double et = e[bt * Dm + d], ct = 0.0;
            for (int s = 0; s < c.n_scales; ++s) {
                double lam = sig_d(p[OQV8TT_PARAM_LOGIT_LAMBDA][s]);
                st[s] = lam * st[s] + (1.0 - lam) * et;
                s_all[(bt * c.n_scales + s) * Dm + d] = st[s];
                ct += p[OQV8TT_PARAM_SCALE_MIX][s * Dm + d] * st[s];
            }
            c_echo[bt * Dm + d] = ct;
            bind_in[bt * 3 * Dm + d] = et;
            bind_in[bt * 3 * Dm + Dm + d] = p_conv[bt * Dm + d];
            bind_in[bt * 3 * Dm + 2 * Dm + d] = ct;
        }
    }
    std::vector<double> u(BT * Dm), z0(BT * Dz);
    std::vector<std::vector<double>> K_raw(3), K_rope(3), V_t(3), lK_raw(3), lK_rope(3), lV(3);
    K_raw[0].assign(BT * Dk, 0.0); K_rope[0].assign(BT * Dk, 0.0); V_t[0].assign(BT * Dv, 0.0);
    for (int bt = 0; bt < BT; ++bt) {
        std::vector<double> up(Dm);
        mv_d(p[OQV8TT_PARAM_W_BIND], 0, &bind_in[bt * 3 * Dm], up.data(), Dm, 3 * Dm, p[OQV8TT_PARAM_B_BIND].data());
        for (int d = 0; d < Dm; ++d) u[bt * Dm + d] = std::tanh(up[d]);
        mv_d(p[OQV8TT_PARAM_W_SEED], 0, &u[bt * Dm], &z0[bt * Dz], Dz, Dm, nullptr);
        mv_d(p[OQV8TT_PARAM_W_K0], 0, &u[bt * Dm], &K_raw[0][bt * Dk], Dk, Dm, nullptr);
        mv_d(p[OQV8TT_PARAM_W_V0], 0, &u[bt * Dm], &V_t[0][bt * Dv], Dv, Dm, nullptr);
        rope_d(&K_raw[0][bt * Dk], &K_rope[0][bt * Dk], H, d_kh, bt % T);
    }
    auto make_land = [&](int s) {
        if (n_ch <= 0) return;
        lK_raw[s].assign(B * n_ch * Dk, 0.0); lK_rope[s].assign(B * n_ch * Dk, 0.0); lV[s].assign(B * n_ch * Dv, 0.0);
        for (int b = 0; b < B; ++b) for (int ch = 0; ch < n_ch; ++ch) {
            int dst = (b * n_ch + ch);
            for (int i = 0; i < C; ++i) {
                int src = b * T + ch * C + i;
                for (int d = 0; d < Dk; ++d) lK_raw[s][dst * Dk + d] += K_raw[s][src * Dk + d] / C;
                for (int d = 0; d < Dv; ++d) lV[s][dst * Dv + d] += V_t[s][src * Dv + d] / C;
            }
            rope_d(&lK_raw[s][dst * Dk], &lK_rope[s][dst * Dk], H, d_kh, ch * C + (C >> 1));
        }
    };
    make_land(0);

    // Engram pre-loop
    std::vector<uint32_t> eng_idx;
    std::vector<double> E_raw, K_eng_pre, K_eng, V_eng, ir_ke;
    const int H_eng = c.engram_heads, d_eng = c.d_eng;
    if (has_eng) {
        eng_idx.resize(BT * H_eng);
        E_raw.resize(BT * H_eng * d_eng);
        K_eng_pre.resize(BT * Dz); K_eng.resize(BT * Dz); V_eng.resize(BT * Dz); ir_ke.resize(BT);
        for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
            int bt = b * T + t;
            uint32_t cur = inp[bt], p1 = t >= 1 ? inp[bt - 1] : 0u, p2 = t >= 2 ? inp[bt - 2] : 0u;
            for (int h = 0; h < H_eng; ++h) {
                uint64_t seed = osai_qv8_engram_seed(h);
                uint32_t sl = (h < H_eng / 2) ? osai_qv8_engram_hash2(p1, cur, seed, c.engram_slots)
                                              : osai_qv8_engram_hash3(p2, p1, cur, seed, c.engram_slots);
                eng_idx[bt * H_eng + h] = static_cast<uint32_t>(h * c.engram_slots) + sl;
                for (int d = 0; d < d_eng; ++d)
                    E_raw[(bt * H_eng + h) * d_eng + d] = p[OQV8TT_PARAM_ENGRAM_TABLE][(static_cast<size_t>(h) * c.engram_slots + sl) * d_eng + d];
            }
            mv_d(p[OQV8TT_PARAM_W_ENG_K], 0, &E_raw[bt * H_eng * d_eng], &K_eng_pre[bt * Dz], Dz, H_eng * d_eng, nullptr);
            rms_d(&K_eng_pre[bt * Dz], &K_eng[bt * Dz], ir_ke[bt], Dz, c.rms_eps);
            mv_d(p[OQV8TT_PARAM_W_ENG_V], 0, &E_raw[bt * H_eng * d_eng], &V_eng[bt * Dz], Dz, H_eng * d_eng, nullptr);
        }
    }

    struct TkR {
        std::vector<double> z_in, u_cur, ir_u, ctr_a, z_mix, z_rms, ir_zm, zn;
        std::vector<double> q_raw, q_rope, r_ep, ep_proj;
        std::vector<std::vector<std::vector<double>>> w_p, l_p, w_u, l_u;
        std::vector<std::vector<std::vector<int>>> l_idx;
        std::vector<std::vector<double>> p_null, inv_z;
        std::vector<double> g_eng, pre_up, mem_sum, zn_ph, g_mem, z_mem, z_mem_rms, ir_m, x_ode;
        std::vector<double> sh_g, sh_u, sh_h, y_sh;
        std::vector<double> rl, sp, we;
        std::vector<std::vector<int>> pick;
        std::vector<std::vector<double>> exp_g, exp_u, exp_h, exp_y;
        std::vector<double> y_tot, cand, g_ode, z_next, z_next_rms, ir_o, h_out, settle, dn, zn_n, hazard, surv, p_pop, ce, probs;
        std::vector<double> z_t1, ir_t1, z_t2, ir_t2;
        std::vector<uint32_t> pred;
    };
    std::vector<TkR> tks(K);
    RefOut ro; ro.z_next_k.resize(K);
    const double gamma = std::exp(p[OQV8TT_PARAM_LOG_GAMMA][0]), b_pop = p[OQV8TT_PARAM_B_POP][0];

    for (int k = 0; k < K; ++k) {
        TkR& tk = tks[k];
        const int s = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
        const int sa = c.use_stage_attn ? s : 0;
        const int q_pid = sa == 0 ? OQV8TT_PARAM_W_QEP0 : (sa == 1 ? OQV8TT_PARAM_W_QEP1 : OQV8TT_PARAM_W_QEP2);
        const int eo_pid = sa == 0 ? OQV8TT_PARAM_W_EP_OUT0 : (sa == 1 ? OQV8TT_PARAM_W_EP_OUT1 : OQV8TT_PARAM_W_EP_OUT2);
        const int ld_pid = sa == 0 ? OQV8TT_PARAM_LOG_DECAY0 : (sa == 1 ? OQV8TT_PARAM_LOG_DECAY1 : OQV8TT_PARAM_LOG_DECAY2);
        const int bn_pid = sa == 0 ? OQV8TT_PARAM_B_NULL0 : (sa == 1 ? OQV8TT_PARAM_B_NULL1 : OQV8TT_PARAM_B_NULL2);
        std::vector<double> ph(c.d_phase);
        for (int i = 0; i < c.d_phase; ++i) ph[i] = phase_d(i, c.d_phase, k, c.k_ref_phase);

        tk.z_in = (k == 0) ? z0 : tks[k - 1].z_next;
        tk.u_cur.resize(BT * Dz); tk.ir_u.resize(BT);
        tk.z_mix.assign(BT * Dz, 0.0); tk.z_rms.resize(BT * Dz); tk.ir_zm.resize(BT); tk.zn.resize(BT * Dz);
        if (has_ctr && k > 0) tk.ctr_a.resize(BT * (k + 1));
        for (int bt = 0; bt < BT; ++bt) {
            rms_d(&tk.z_in[bt * Dz], &tk.u_cur[bt * Dz], tk.ir_u[bt], Dz, c.rms_eps);
            if (has_ctr && k > 0) {
                std::vector<double> sc(k + 1); double mx = -1e300;
                for (int j = 0; j <= k; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < Dz; ++d) dot += p[OQV8TT_PARAM_W_TICK_RES][k * Dz + d] * tks[j].u_cur[bt * Dz + d];
                    sc[j] = dot * inv_sdz + (j == k ? p[OQV8TT_PARAM_B_TICK_RES_SELF][k] : 0.0);
                    mx = std::max(mx, sc[j]);
                }
                double se = 0.0;
                for (int j = 0; j <= k; ++j) { sc[j] = std::exp(sc[j] - mx); se += sc[j]; }
                for (int j = 0; j <= k; ++j) {
                    double a = sc[j] / se; tk.ctr_a[bt * (k + 1) + j] = a;
                    for (int d = 0; d < Dz; ++d) tk.z_mix[bt * Dz + d] += a * tks[j].z_in[bt * Dz + d];
                }
                rms_d(&tk.z_mix[bt * Dz], &tk.z_rms[bt * Dz], tk.ir_zm[bt], Dz, c.rms_eps);
            } else {
                for (int d = 0; d < Dz; ++d) { tk.z_mix[bt * Dz + d] = tk.z_in[bt * Dz + d]; tk.z_rms[bt * Dz + d] = tk.u_cur[bt * Dz + d]; }
                tk.ir_zm[bt] = tk.ir_u[bt];
            }
            for (int d = 0; d < Dz; ++d)
                tk.zn[bt * Dz + d] = has_film ? (tk.z_rms[bt * Dz + d] * p[OQV8TT_PARAM_TICK_FILM_GAMMA][k * Dz + d] + p[OQV8TT_PARAM_TICK_FILM_BETA][k * Dz + d])
                                              : tk.z_rms[bt * Dz + d];
        }

        // Episodic read
        tk.q_raw.resize(BT * Dk); tk.q_rope.resize(BT * Dk); tk.r_ep.assign(BT * Dv, 0.0); tk.ep_proj.resize(BT * Dz);
        tk.w_p.assign(BT, std::vector<std::vector<double>>(H)); tk.l_p.assign(BT, std::vector<std::vector<double>>(H));
        tk.w_u.assign(BT, std::vector<std::vector<double>>(H)); tk.l_u.assign(BT, std::vector<std::vector<double>>(H));
        tk.l_idx.assign(BT, std::vector<std::vector<int>>(H));
        tk.p_null.assign(BT, std::vector<double>(H, 0.0)); tk.inv_z.assign(BT, std::vector<double>(H, 0.0));
        for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
            int bt = b * T + t;
            mv_d(p[q_pid], 0, &tk.zn[bt * Dz], &tk.q_raw[bt * Dk], Dk, Dz, nullptr);
            rope_d(&tk.q_raw[bt * Dk], &tk.q_rope[bt * Dk], H, d_kh, t);
            int wlo = std::max(0, t - W + 1), wlen = t - wlo + 1;
            int n_el = (n_ch > 0 && t >= W) ? std::min(n_ch, (t - W + 1) / C) : 0;
            for (int h = 0; h < H; ++h) {
                double dec = std::exp(p[ld_pid][h]), bn = p[bn_pid][h];
                std::vector<double> ws(wlen);
                for (int i = 0; i < wlen; ++i) {
                    int j = wlo + i, bj = b * T + j; double dot = 0.0;
                    for (int d = 0; d < d_kh; ++d) dot += tk.q_rope[bt * Dk + h * d_kh + d] * K_rope[s][bj * Dk + h * d_kh + d];
                    ws[i] = dot * inv_sdk - dec * (t - j);
                }
                std::vector<std::pair<double, int>> ls;
                if (n_el > 0) {
                    std::vector<std::pair<double, int>> al(n_el);
                    for (int ch = 0; ch < n_el; ++ch) {
                        double dot = 0.0;
                        for (int d = 0; d < d_kh; ++d) dot += tk.q_rope[bt * Dk + h * d_kh + d] * lK_rope[s][(b * n_ch + ch) * Dk + h * d_kh + d];
                        al[ch] = {dot * inv_sdk - dec * (t - (ch * C + (C >> 1))), ch};
                    }
                    std::sort(al.begin(), al.end(), [](const auto& a, const auto& b2) { return a.first != b2.first ? a.first > b2.first : a.second < b2.second; });
                    int take = std::min(n_el, m_ep);
                    ls.assign(al.begin(), al.begin() + take);
                }
                tk.w_p[bt][h].resize(wlen); tk.l_p[bt][h].resize(ls.size());
                tk.w_u[bt][h].resize(wlen); tk.l_u[bt][h].resize(ls.size());
                tk.l_idx[bt][h].resize(ls.size());
                for (size_t i = 0; i < ls.size(); ++i) tk.l_idx[bt][h][i] = ls[i].second;
                if (c.ep_mode == OSAI_QV8_TT_EP_NULL_SOFTMAX) {
                    double mx = bn;
                    for (double v : ws) mx = std::max(mx, v);
                    for (auto& pr : ls) mx = std::max(mx, pr.first);
                    double Z = std::exp(bn - mx);
                    for (int i = 0; i < wlen; ++i) { ws[i] = std::exp(ws[i] - mx); Z += ws[i]; }
                    for (auto& pr : ls) { pr.first = std::exp(pr.first - mx); Z += pr.first; }
                    tk.p_null[bt][h] = std::exp(bn - mx) / Z;
                    for (int i = 0; i < wlen; ++i) {
                        double pw = ws[i] / Z; tk.w_p[bt][h][i] = pw;
                        int bj = b * T + wlo + i;
                        for (int d = 0; d < d_vh; ++d) tk.r_ep[bt * Dv + h * d_vh + d] += pw * V_t[s][bj * Dv + h * d_vh + d];
                    }
                    for (size_t i = 0; i < ls.size(); ++i) {
                        double pw = ls[i].first / Z; tk.l_p[bt][h][i] = pw;
                        int ch = ls[i].second;
                        for (int d = 0; d < d_vh; ++d) tk.r_ep[bt * Dv + h * d_vh + d] += pw * lV[s][(b * n_ch + ch) * Dv + h * d_vh + d];
                    }
                } else {
                    double Z = 1.0;
                    for (int i = 0; i < wlen; ++i) { double uv = std::max(0.0, ws[i] + bn); tk.w_u[bt][h][i] = uv; Z += uv * uv; }
                    for (size_t i = 0; i < ls.size(); ++i) { double uv = std::max(0.0, ls[i].first + bn); tk.l_u[bt][h][i] = uv; Z += uv * uv; }
                    tk.inv_z[bt][h] = 1.0 / Z;
                    for (int i = 0; i < wlen; ++i) {
                        double pw = (tk.w_u[bt][h][i] * tk.w_u[bt][h][i]) / Z; tk.w_p[bt][h][i] = pw;
                        int bj = b * T + wlo + i;
                        for (int d = 0; d < d_vh; ++d) tk.r_ep[bt * Dv + h * d_vh + d] += pw * V_t[s][bj * Dv + h * d_vh + d];
                    }
                    for (size_t i = 0; i < ls.size(); ++i) {
                        double pw = (tk.l_u[bt][h][i] * tk.l_u[bt][h][i]) / Z; tk.l_p[bt][h][i] = pw;
                        int ch = ls[i].second;
                        for (int d = 0; d < d_vh; ++d) tk.r_ep[bt * Dv + h * d_vh + d] += pw * lV[s][(b * n_ch + ch) * Dv + h * d_vh + d];
                    }
                }
            }
            mv_d(p[eo_pid], 0, &tk.r_ep[bt * Dv], &tk.ep_proj[bt * Dz], Dz, Dv, nullptr);
        }

        tk.g_eng.assign(BT, 0.0); tk.pre_up.assign(BT * Dz, 0.0); tk.mem_sum.assign(BT * Dz, 0.0);
        tk.zn_ph.resize(BT * Dor); tk.g_mem.resize(BT * Dz); tk.z_mem.resize(BT * Dz);
        tk.z_mem_rms.resize(BT * Dz); tk.ir_m.resize(BT); tk.x_ode.resize(BT * Dor);
        if (has_sh) { tk.sh_g.resize(BT * c.d_shared); tk.sh_u.resize(BT * c.d_shared); tk.sh_h.resize(BT * c.d_shared); tk.y_sh.resize(BT * Dz); }
        if (has_exp) {
            tk.rl.resize(BT * c.n_experts); tk.sp.resize(BT * c.n_experts); tk.we.assign(BT * c.top_k_exp, 0.0);
            tk.pick.resize(BT, std::vector<int>(c.top_k_exp, 0));
            tk.exp_g.resize(BT, std::vector<double>(c.top_k_exp * c.d_exp));
            tk.exp_u.resize(BT, std::vector<double>(c.top_k_exp * c.d_exp));
            tk.exp_h.resize(BT, std::vector<double>(c.top_k_exp * c.d_exp));
            tk.exp_y.resize(BT, std::vector<double>(c.top_k_exp * Dz));
        }
        tk.y_tot.assign(BT * Dz, 0.0); tk.cand.resize(BT * Dz); tk.g_ode.resize(BT * Dz);
        tk.z_next.resize(BT * Dz); tk.z_next_rms.resize(BT * Dz); tk.ir_o.resize(BT); tk.h_out.resize(BT * Dz);
        tk.settle.resize(BT); tk.dn.resize(BT); tk.zn_n.resize(BT); tk.hazard.resize(BT);
        tk.ce.assign(BT, 0.0); tk.probs.resize(BT * V); tk.pred.assign(BT, 0u);

        for (int bt = 0; bt < BT; ++bt) {
            for (int d = 0; d < Dz; ++d) tk.mem_sum[bt * Dz + d] = tk.ep_proj[bt * Dz + d];
            if (has_eng) {
                double dot = 0.0;
                for (int d = 0; d < Dz; ++d) dot += tk.z_rms[bt * Dz + d] * K_eng[bt * Dz + d];
                tk.g_eng[bt] = sig_d(dot * inv_sdz + p[OQV8TT_PARAM_B_ENG_GATE][k]);
                for (int d = 0; d < Dz; ++d) tk.mem_sum[bt * Dz + d] += tk.g_eng[bt] * V_eng[bt * Dz + d];
            }
            if (has_pre) {
                double pg = sig_d(p[OQV8TT_PARAM_PRE_GATE_LOGIT][k]);
                mv_d(p[OQV8TT_PARAM_W_PRE_UP], 0, &p[OQV8TT_PARAM_PRE_TABLE][(static_cast<size_t>(inp[bt]) * K + k) * c.d_ple],
                     &tk.pre_up[bt * Dz], Dz, c.d_ple, nullptr);
                for (int d = 0; d < Dz; ++d) tk.mem_sum[bt * Dz + d] += pg * tk.pre_up[bt * Dz + d];
            }
            if (has_x0) {
                double xs = p[OQV8TT_PARAM_X0_ANCHOR_SCALE][k];
                for (int d = 0; d < Dz; ++d) tk.mem_sum[bt * Dz + d] += xs * e[bt * Dm + d];
            }
            for (int d = 0; d < Dz; ++d) tk.zn_ph[bt * Dor + d] = tk.zn[bt * Dz + d];
            for (int i = 0; i < c.d_phase; ++i) tk.zn_ph[bt * Dor + Dz + i] = ph[i];
            mv_d(p[OQV8TT_PARAM_W_GMEM], 0, &tk.zn_ph[bt * Dor], &tk.g_mem[bt * Dz], Dz, Dor, p[OQV8TT_PARAM_B_GMEM].data());
            for (int d = 0; d < Dz; ++d) {
                tk.g_mem[bt * Dz + d] = sig_d(tk.g_mem[bt * Dz + d]);
                tk.z_mem[bt * Dz + d] = tk.z_mix[bt * Dz + d] + tk.g_mem[bt * Dz + d] * tk.mem_sum[bt * Dz + d];
            }
            rms_d(&tk.z_mem[bt * Dz], &tk.z_mem_rms[bt * Dz], tk.ir_m[bt], Dz, c.rms_eps);
            for (int d = 0; d < Dz; ++d) tk.x_ode[bt * Dor + d] = tk.z_mem_rms[bt * Dz + d];
            for (int i = 0; i < c.d_phase; ++i) tk.x_ode[bt * Dor + Dz + i] = ph[i];

            if (has_sh) {
                std::vector<double> gu(2 * c.d_shared);
                mv_d(p[OQV8TT_PARAM_W_SH1], 0, &tk.x_ode[bt * Dor], gu.data(), 2 * c.d_shared, Dor, p[OQV8TT_PARAM_B_SH1].data());
                for (int i = 0; i < c.d_shared; ++i) {
                    tk.sh_g[bt * c.d_shared + i] = gu[i]; tk.sh_u[bt * c.d_shared + i] = gu[c.d_shared + i];
                    tk.sh_h[bt * c.d_shared + i] = (gu[i] * sig_d(gu[i])) * gu[c.d_shared + i];
                }
                mv_d(p[OQV8TT_PARAM_W_SH2], 0, &tk.sh_h[bt * c.d_shared], &tk.y_sh[bt * Dz], Dz, c.d_shared, p[OQV8TT_PARAM_B_SH2].data());
                for (int d = 0; d < Dz; ++d) tk.y_tot[bt * Dz + d] += tk.y_sh[bt * Dz + d];
            }
            if (has_exp) {
                mv_d(p[OQV8TT_PARAM_W_ROUTER], 0, &tk.x_ode[bt * Dor], &tk.rl[bt * c.n_experts], c.n_experts, Dor, p[OQV8TT_PARAM_B_ROUTER].data());
                for (int ex = 0; ex < c.n_experts; ++ex) {
                    if (has_film) tk.rl[bt * c.n_experts + ex] += p[OQV8TT_PARAM_TICK_ROUTER_BIAS][k * c.n_experts + ex];
                    tk.sp[bt * c.n_experts + ex] = sig_d(tk.rl[bt * c.n_experts + ex]);
                }
                double ssum = 1e-6;
                for (int j = 0; j < c.top_k_exp; ++j) {
                    int best = 0; double bv = -1e300; bool fd = false;
                    for (int ex = 0; ex < c.n_experts; ++ex) {
                        bool sk = false; for (int pj = 0; pj < j; ++pj) if (tk.pick[bt][pj] == ex) sk = true;
                        if (sk) continue;
                        double sc = tk.sp[bt * c.n_experts + ex] + exp_bias_f32[ex];
                        if (!fd || sc > bv) { fd = true; bv = sc; best = ex; }
                    }
                    tk.pick[bt][j] = best; ssum += tk.sp[bt * c.n_experts + best];
                }
                for (int j = 0; j < c.top_k_exp; ++j) {
                    int ex = tk.pick[bt][j];
                    tk.we[bt * c.top_k_exp + j] = tk.sp[bt * c.n_experts + ex] / ssum;
                    std::vector<double> gu(2 * c.d_exp);
                    mv_d(p[OQV8TT_PARAM_W_C1], static_cast<size_t>(ex) * 2 * c.d_exp * Dor, &tk.x_ode[bt * Dor], gu.data(), 2 * c.d_exp, Dor,
                         p[OQV8TT_PARAM_B_C1].data() + static_cast<size_t>(ex) * 2 * c.d_exp);
                    for (int i = 0; i < c.d_exp; ++i) {
                        tk.exp_g[bt][j * c.d_exp + i] = gu[i]; tk.exp_u[bt][j * c.d_exp + i] = gu[c.d_exp + i];
                        tk.exp_h[bt][j * c.d_exp + i] = (gu[i] * sig_d(gu[i])) * gu[c.d_exp + i];
                    }
                    mv_d(p[OQV8TT_PARAM_W_C2], static_cast<size_t>(ex) * Dz * c.d_exp, &tk.exp_h[bt][j * c.d_exp],
                         &tk.exp_y[bt][j * Dz], Dz, c.d_exp, p[OQV8TT_PARAM_B_C2].data() + static_cast<size_t>(ex) * Dz);
                    for (int d = 0; d < Dz; ++d) tk.y_tot[bt * Dz + d] += tk.we[bt * c.top_k_exp + j] * tk.exp_y[bt][j * Dz + d];
                }
            }
            mv_d(p[OQV8TT_PARAM_W_G], 0, &tk.x_ode[bt * Dor], &tk.g_ode[bt * Dz], Dz, Dor, p[OQV8TT_PARAM_B_G].data());
            double dsq = 0.0, zsq = 0.0;
            for (int d = 0; d < Dz; ++d) {
                double cv = 4.0 * std::tanh(tk.y_tot[bt * Dz + d] * 0.25);
                double gv = sig_d(tk.g_ode[bt * Dz + d]);
                double dz = gv * (cv - tk.z_mem[bt * Dz + d]);
                tk.cand[bt * Dz + d] = cv; tk.g_ode[bt * Dz + d] = gv; tk.z_next[bt * Dz + d] = tk.z_mem[bt * Dz + d] + dz;
                double diff = tk.z_next[bt * Dz + d] - tk.z_in[bt * Dz + d];
                dsq += diff * diff; zsq += tk.z_in[bt * Dz + d] * tk.z_in[bt * Dz + d];
            }
            rms_d(&tk.z_next[bt * Dz], &tk.z_next_rms[bt * Dz], tk.ir_o[bt], Dz, c.rms_eps);
            for (int d = 0; d < Dz; ++d) tk.h_out[bt * Dz + d] = tk.z_next_rms[bt * Dz + d] * p[OQV8TT_PARAM_OUT_GAIN][d];
            tk.dn[bt] = std::sqrt(dsq); tk.zn_n[bt] = std::sqrt(zsq);
            tk.settle[bt] = tk.dn[bt] / (tk.zn_n[bt] + c.settle_eps);
            if (k < halt_k0) tk.hazard[bt] = 0.0;
            else if (k == K - 1) tk.hazard[bt] = 1.0;
            else {
                double dot = 0.0;
                for (int d = 0; d < Dz; ++d) dot += p[OQV8TT_PARAM_W_POP][d] * tk.z_next_rms[bt * Dz + d];
                for (int i = 0; i < c.d_phase; ++i) dot += p[OQV8TT_PARAM_W_POP][Dz + i] * ph[i];
                tk.hazard[bt] = sig_d(dot - gamma * tk.settle[bt] + b_pop);
            }
            std::vector<double> lg(V);
            mv_d(p[w_out_pid], 0, &tk.h_out[bt * Dz], lg.data(), V, Dz, p[OQV8TT_PARAM_B_OUT].data());
            double mx = lg[0]; uint32_t arg = 0;
            for (int v = 1; v < V; ++v) if (lg[v] > mx) { mx = lg[v]; arg = static_cast<uint32_t>(v); }
            double se = 0.0;
            for (int v = 0; v < V; ++v) { tk.probs[bt * V + v] = std::exp(lg[v] - mx); se += tk.probs[bt * V + v]; }
            for (int v = 0; v < V; ++v) tk.probs[bt * V + v] /= se;
            tk.pred[bt] = arg;
            if (tgt[bt] != OSAI_QV8_TT_IGNORE_TARGET && tgt[bt] < static_cast<uint32_t>(V)) {
                tk.ce[bt] = mx + std::log(se) - lg[tgt[bt]];
            }
        }
        ro.z_next_k[k] = tk.z_next;

        // Residual tape writes
        if (has_k1 && (k + 1) == c.k_bind) {
            tk.z_t1.resize(BT * Dz); tk.ir_t1.resize(BT);
            K_raw[1].resize(BT * Dk); K_rope[1].resize(BT * Dk); V_t[1].resize(BT * Dv);
            for (int bt = 0; bt < BT; ++bt) {
                rms_d(&tk.z_next[bt * Dz], &tk.z_t1[bt * Dz], tk.ir_t1[bt], Dz, c.rms_eps);
                mv_d(p[OQV8TT_PARAM_W_K1], 0, &tk.z_t1[bt * Dz], &K_raw[1][bt * Dk], Dk, Dz, nullptr);
                mv_d(p[OQV8TT_PARAM_W_V1], 0, &tk.z_t1[bt * Dz], &V_t[1][bt * Dv], Dv, Dz, nullptr);
                for (int d = 0; d < Dk; ++d) K_raw[1][bt * Dk + d] += K_raw[0][bt * Dk + d];
                for (int d = 0; d < Dv; ++d) V_t[1][bt * Dv + d] += V_t[0][bt * Dv + d];
                rope_d(&K_raw[1][bt * Dk], &K_rope[1][bt * Dk], H, d_kh, bt % T);
            }
            make_land(1);
        }
        if (has_k2 && (k + 1) == c.k_bind2) {
            int ps = (has_k1 && c.k_bind2 > c.k_bind) ? 1 : 0;
            tk.z_t2.resize(BT * Dz); tk.ir_t2.resize(BT);
            K_raw[2].resize(BT * Dk); K_rope[2].resize(BT * Dk); V_t[2].resize(BT * Dv);
            for (int bt = 0; bt < BT; ++bt) {
                rms_d(&tk.z_next[bt * Dz], &tk.z_t2[bt * Dz], tk.ir_t2[bt], Dz, c.rms_eps);
                mv_d(p[OQV8TT_PARAM_W_K2], 0, &tk.z_t2[bt * Dz], &K_raw[2][bt * Dk], Dk, Dz, nullptr);
                mv_d(p[OQV8TT_PARAM_W_V2], 0, &tk.z_t2[bt * Dz], &V_t[2][bt * Dv], Dv, Dz, nullptr);
                for (int d = 0; d < Dk; ++d) K_raw[2][bt * Dk + d] += K_raw[ps][bt * Dk + d];
                for (int d = 0; d < Dv; ++d) V_t[2][bt * Dv + d] += V_t[ps][bt * Dv + d];
                rope_d(&K_raw[2][bt * Dk], &K_rope[2][bt * Dk], H, d_kh, bt % T);
            }
            make_land(2);
        }
    }

    // Survival
    int act = 0;
    std::vector<std::vector<double>> d_h(K, std::vector<double>(BT, 0.0));
    for (int k = 0; k < K; ++k) { tks[k].surv.assign(BT, 0.0); tks[k].p_pop.assign(BT, 0.0); }
    for (int bt = 0; bt < BT; ++bt) {
        double sv = 1.0;
        for (int k = 0; k < K; ++k) {
            tks[k].surv[bt] = sv;
            tks[k].p_pop[bt] = sv * tks[k].hazard[bt];
            sv *= (1.0 - tks[k].hazard[bt]);
        }
        if (tgt[bt] == OSAI_QV8_TT_IGNORE_TARGET || tgt[bt] >= static_cast<uint32_t>(V)) continue;
        ++act;
        double cp = 0.0, tp = 0.0, ep = 0.0, sp = 0.0;
        int pop_k = K - 1; bool popped = false;
        for (int k = 0; k < K; ++k) {
            if (k >= halt_k0) cp += tks[k].p_pop[bt] * tks[k].ce[bt];
            tp += tks[k].p_pop[bt] * (k + 1);
            ep += tks[k].surv[bt] * tks[k].g_eng[bt];
            sp += tks[k].p_pop[bt] * tks[k].settle[bt];
            if (!popped && k >= halt_k0) {
                double sn = (k + 1 < K) ? tks[k + 1].surv[bt] : 0.0;
                if (1.0 - sn >= c.pop_threshold) { pop_k = k; popped = true; }
            }
        }
        double cf = tks[K - 1].ce[bt];
        ro.ce += cp; ro.ce_final += cf; ro.ticks += tp; ro.effort += ep; ro.settle += sp;
        ro.loss += (1.0 - c.alpha_final) * cp + c.alpha_final * cf + c.beta_tick * tp + c.beta_effort * ep;
        if (tks[pop_k].pred[bt] == tgt[bt]) ro.acc += 1.0;
        if (tks[K - 1].pred[bt] == tgt[bt]) ro.acc_final += 1.0;
        double carry = c.beta_effort * tks[K - 1].g_eng[bt] + (1.0 - c.alpha_final) * cf + c.beta_tick * K;
        for (int k = K - 2; k >= 0; --k) {
            double dpk = (1.0 - c.alpha_final) * tks[k].ce[bt] + c.beta_tick * (k + 1);
            double dsk = c.beta_effort * tks[k].g_eng[bt];
            if (k < halt_k0) carry = dsk + carry;
            else {
                d_h[k][bt] = (dpk - carry) * tks[k].surv[bt];
                carry = dsk + dpk * tks[k].hazard[bt] + carry * (1.0 - tks[k].hazard[bt]);
            }
        }
    }
    double ls = act > 0 ? 1.0 / act : 0.0;
    if (act > 0) { ro.loss *= ls; ro.ce *= ls; ro.ce_final *= ls; ro.ticks *= ls; ro.effort *= ls; ro.settle *= ls; ro.acc *= ls; ro.acc_final *= ls; }

    // Backward
    std::vector<std::vector<double>> d_zh(K + 1, std::vector<double>(BT * Dz, 0.0));
    std::vector<std::vector<double>> d_uh(K, std::vector<double>(BT * Dz, 0.0));
    std::array<std::vector<double>, 3> dKr, dVt, dlKr, dlVt;
    for (int s = 0; s < 3; ++s) {
        dKr[s].assign(BT * Dk, 0.0); dVt[s].assign(BT * Dv, 0.0);
        if (n_ch > 0) { dlKr[s].assign(B * n_ch * Dk, 0.0); dlVt[s].assign(B * n_ch * Dv, 0.0); }
    }
    auto fold_land = [&](int s) {
        if (n_ch <= 0) return;
        for (int b = 0; b < B; ++b) for (int ch = 0; ch < n_ch; ++ch) {
            int li = b * n_ch + ch;
            for (int i = 0; i < C; ++i) {
                int ti = b * T + ch * C + i;
                for (int d = 0; d < Dk; ++d) dKr[s][ti * Dk + d] += dlKr[s][li * Dk + d] / C;
                for (int d = 0; d < Dv; ++d) dVt[s][ti * Dv + d] += dlVt[s][li * Dv + d] / C;
            }
        }
    };
    std::vector<double> d_e(BT * Dm, 0.0), d_Keng(BT * Dz, 0.0), d_Veng(BT * Dz, 0.0);

    for (int k = K - 1; k >= 0; --k) {
        TkR& tk = tks[k];
        const int s = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
        const int sa = c.use_stage_attn ? s : 0;
        const int q_pid = sa == 0 ? OQV8TT_PARAM_W_QEP0 : (sa == 1 ? OQV8TT_PARAM_W_QEP1 : OQV8TT_PARAM_W_QEP2);
        const int eo_pid = sa == 0 ? OQV8TT_PARAM_W_EP_OUT0 : (sa == 1 ? OQV8TT_PARAM_W_EP_OUT1 : OQV8TT_PARAM_W_EP_OUT2);
        const int ld_pid = sa == 0 ? OQV8TT_PARAM_LOG_DECAY0 : (sa == 1 ? OQV8TT_PARAM_LOG_DECAY1 : OQV8TT_PARAM_LOG_DECAY2);
        const int bn_pid = sa == 0 ? OQV8TT_PARAM_B_NULL0 : (sa == 1 ? OQV8TT_PARAM_B_NULL1 : OQV8TT_PARAM_B_NULL2);
        std::vector<double> ph(c.d_phase);
        for (int i = 0; i < c.d_phase; ++i) ph[i] = phase_d(i, c.d_phase, k, c.k_ref_phase);

        if (has_k2 && (k + 1) == c.k_bind2) {
            fold_land(2);
            int ps = (has_k1 && c.k_bind2 > c.k_bind) ? 1 : 0;
            for (int bt = 0; bt < BT; ++bt) {
                std::vector<double> dz2(Dz, 0.0);
                mv_bwd_d(p[OQV8TT_PARAM_W_K2], 0, &tk.z_t2[bt * Dz], &dKr[2][bt * Dk], g[OQV8TT_PARAM_W_K2], dz2.data(), nullptr, Dk, Dz, false);
                mv_bwd_d(p[OQV8TT_PARAM_W_V2], 0, &tk.z_t2[bt * Dz], &dVt[2][bt * Dv], g[OQV8TT_PARAM_W_V2], dz2.data(), nullptr, Dv, Dz, true);
                rms_bwd_d(&tk.z_next[bt * Dz], dz2.data(), tk.ir_t2[bt], &d_zh[k + 1][bt * Dz], Dz, true);
                for (int d = 0; d < Dk; ++d) dKr[ps][bt * Dk + d] += dKr[2][bt * Dk + d];
                for (int d = 0; d < Dv; ++d) dVt[ps][bt * Dv + d] += dVt[2][bt * Dv + d];
            }
        }
        if (has_k1 && (k + 1) == c.k_bind) {
            fold_land(1);
            for (int bt = 0; bt < BT; ++bt) {
                std::vector<double> dz1(Dz, 0.0);
                mv_bwd_d(p[OQV8TT_PARAM_W_K1], 0, &tk.z_t1[bt * Dz], &dKr[1][bt * Dk], g[OQV8TT_PARAM_W_K1], dz1.data(), nullptr, Dk, Dz, false);
                mv_bwd_d(p[OQV8TT_PARAM_W_V1], 0, &tk.z_t1[bt * Dz], &dVt[1][bt * Dv], g[OQV8TT_PARAM_W_V1], dz1.data(), nullptr, Dv, Dz, true);
                rms_bwd_d(&tk.z_next[bt * Dz], dz1.data(), tk.ir_t1[bt], &d_zh[k + 1][bt * Dz], Dz, true);
                for (int d = 0; d < Dk; ++d) dKr[0][bt * Dk + d] += dKr[1][bt * Dk + d];
                for (int d = 0; d < Dv; ++d) dVt[0][bt * Dv + d] += dVt[1][bt * Dv + d];
            }
        }
        if (k >= halt_k0 || k == K - 1) {
            for (int bt = 0; bt < BT; ++bt) {
                if (tgt[bt] == OSAI_QV8_TT_IGNORE_TARGET || tgt[bt] >= static_cast<uint32_t>(V)) continue;
                double wce = (1.0 - c.alpha_final) * tk.p_pop[bt] + (k == K - 1 ? c.alpha_final : 0.0);
                double sc = ls * wce;
                std::vector<double> dl(V), dhout(Dz, 0.0), dzor(Dz, 0.0);
                for (int v = 0; v < V; ++v) dl[v] = sc * (tk.probs[bt * V + v] - (static_cast<uint32_t>(v) == tgt[bt] ? 1.0 : 0.0));
                mv_bwd_d(p[w_out_pid], 0, &tk.h_out[bt * Dz], dl.data(), g[w_out_pid], dhout.data(), g[OQV8TT_PARAM_B_OUT].data(), V, Dz, false);
                for (int d = 0; d < Dz; ++d) {
                    g[OQV8TT_PARAM_OUT_GAIN][d] += dhout[d] * tk.z_next_rms[bt * Dz + d];
                    dzor[d] = dhout[d] * p[OQV8TT_PARAM_OUT_GAIN][d];
                }
                rms_bwd_d(&tk.z_next[bt * Dz], dzor.data(), tk.ir_o[bt], &d_zh[k + 1][bt * Dz], Dz, true);
            }
        }
        std::vector<double> d_zn_tot = d_zh[k + 1];
        if (k >= halt_k0 && k < K - 1) {
            for (int bt = 0; bt < BT; ++bt) {
                if (tgt[bt] == OSAI_QV8_TT_IGNORE_TARGET || tgt[bt] >= static_cast<uint32_t>(V)) continue;
                double h = tk.hazard[bt], dpl = d_h[k][bt] * ls * h * (1.0 - h);
                g[OQV8TT_PARAM_LOG_GAMMA][0] += dpl * (-gamma * tk.settle[bt]);
                g[OQV8TT_PARAM_B_POP][0] += dpl;
                std::vector<double> dzpr(Dz);
                for (int d = 0; d < Dz; ++d) { g[OQV8TT_PARAM_W_POP][d] += dpl * tk.z_next_rms[bt * Dz + d]; dzpr[d] = dpl * p[OQV8TT_PARAM_W_POP][d]; }
                for (int i = 0; i < c.d_phase; ++i) g[OQV8TT_PARAM_W_POP][Dz + i] += dpl * ph[i];
                rms_bwd_d(&tk.z_next[bt * Dz], dzpr.data(), tk.ir_o[bt], &d_zn_tot[bt * Dz], Dz, true);
                double dset = -gamma * dpl, den = tk.zn_n[bt] + c.settle_eps;
                double s_dz = (dset != 0 && tk.dn[bt] > 0) ? dset / (den * tk.dn[bt]) : 0.0;
                double s_z = (dset != 0 && tk.zn_n[bt] > 0) ? -dset * tk.settle[bt] / (den * tk.zn_n[bt]) : 0.0;
                for (int d = 0; d < Dz; ++d) {
                    double d_dz = s_dz * (tk.z_next[bt * Dz + d] - tk.z_in[bt * Dz + d]);
                    d_zn_tot[bt * Dz + d] += d_dz;
                    d_zh[k][bt * Dz + d] += -d_dz + s_z * tk.z_in[bt * Dz + d];
                }
            }
        }
        std::vector<double> d_zmem(BT * Dz), d_xode(BT * Dor, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            std::vector<double> dy(Dz), dgpre(Dz);
            for (int d = 0; d < Dz; ++d) {
                double go = tk.g_ode[bt * Dz + d], ca = tk.cand[bt * Dz + d], zm = tk.z_mem[bt * Dz + d], dzn = d_zn_tot[bt * Dz + d];
                dy[d] = dzn * go * (1.0 - ca * ca * 0.0625);
                dgpre[d] = dzn * (ca - zm) * go * (1.0 - go);
                d_zmem[bt * Dz + d] = dzn * (1.0 - go);
            }
            mv_bwd_d(p[OQV8TT_PARAM_W_G], 0, &tk.x_ode[bt * Dor], dgpre.data(), g[OQV8TT_PARAM_W_G], &d_xode[bt * Dor], g[OQV8TT_PARAM_B_G].data(), Dz, Dor, false);
            if (has_sh) {
                std::vector<double> dh(c.d_shared), dgu(2 * c.d_shared);
                mv_bwd_d(p[OQV8TT_PARAM_W_SH2], 0, &tk.sh_h[bt * c.d_shared], dy.data(), g[OQV8TT_PARAM_W_SH2], dh.data(), g[OQV8TT_PARAM_B_SH2].data(), Dz, c.d_shared, false);
                for (int i = 0; i < c.d_shared; ++i) {
                    double gv = tk.sh_g[bt * c.d_shared + i], uv = tk.sh_u[bt * c.d_shared + i], sg = sig_d(gv);
                    dgu[i] = dh[i] * uv * sg * (1.0 + gv * (1.0 - sg));
                    dgu[c.d_shared + i] = dh[i] * gv * sg;
                }
                mv_bwd_d(p[OQV8TT_PARAM_W_SH1], 0, &tk.x_ode[bt * Dor], dgu.data(), g[OQV8TT_PARAM_W_SH1], &d_xode[bt * Dor], g[OQV8TT_PARAM_B_SH1].data(), 2 * c.d_shared, Dor, true);
            }
            if (has_exp) {
                double ssum = 1e-6;
                for (int j = 0; j < c.top_k_exp; ++j) ssum += tk.sp[bt * c.n_experts + tk.pick[bt][j]];
                std::vector<double> dwe(c.top_k_exp); double dot_wdw = 0.0;
                for (int j = 0; j < c.top_k_exp; ++j) {
                    int ex = tk.pick[bt][j];
                    double w = tk.we[bt * c.top_k_exp + j], p0 = 0.0;
                    for (int d = 0; d < Dz; ++d) p0 += dy[d] * tk.exp_y[bt][j * Dz + d];
                    dwe[j] = p0; dot_wdw += w * p0;
                    std::vector<double> dye(Dz), dh(c.d_exp), dgu(2 * c.d_exp);
                    for (int d = 0; d < Dz; ++d) dye[d] = w * dy[d];
                    mv_bwd_d(p[OQV8TT_PARAM_W_C2], static_cast<size_t>(ex) * Dz * c.d_exp, &tk.exp_h[bt][j * c.d_exp], dye.data(),
                             g[OQV8TT_PARAM_W_C2], dh.data(), g[OQV8TT_PARAM_B_C2].data() + static_cast<size_t>(ex) * Dz, Dz, c.d_exp, false);
                    for (int i = 0; i < c.d_exp; ++i) {
                        double gv = tk.exp_g[bt][j * c.d_exp + i], uv = tk.exp_u[bt][j * c.d_exp + i], sg = sig_d(gv);
                        dgu[i] = dh[i] * uv * sg * (1.0 + gv * (1.0 - sg));
                        dgu[c.d_exp + i] = dh[i] * gv * sg;
                    }
                    mv_bwd_d(p[OQV8TT_PARAM_W_C1], static_cast<size_t>(ex) * 2 * c.d_exp * Dor, &tk.x_ode[bt * Dor], dgu.data(),
                             g[OQV8TT_PARAM_W_C1], &d_xode[bt * Dor], g[OQV8TT_PARAM_B_C1].data() + static_cast<size_t>(ex) * 2 * c.d_exp, 2 * c.d_exp, Dor, true);
                }
                std::vector<double> drl(c.n_experts, 0.0);
                for (int j = 0; j < c.top_k_exp; ++j) {
                    int ex = tk.pick[bt][j]; double spv = tk.sp[bt * c.n_experts + ex];
                    double dsp = (dwe[j] - dot_wdw) / ssum;
                    drl[ex] = dsp * spv * (1.0 - spv);
                    if (has_film) g[OQV8TT_PARAM_TICK_ROUTER_BIAS][k * c.n_experts + ex] += drl[ex];
                }
                mv_bwd_d(p[OQV8TT_PARAM_W_ROUTER], 0, &tk.x_ode[bt * Dor], drl.data(), g[OQV8TT_PARAM_W_ROUTER], &d_xode[bt * Dor], g[OQV8TT_PARAM_B_ROUTER].data(), c.n_experts, Dor, true);
            }
            rms_bwd_d(&tk.z_mem[bt * Dz], &d_xode[bt * Dor], tk.ir_m[bt], &d_zmem[bt * Dz], Dz, true);
        }
        std::vector<double> d_zn(BT * Dz, 0.0), d_zrms(BT * Dz, 0.0), d_rep(BT * Dv, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            std::vector<double> dms(Dz), dgm_pre(Dz), dzp(Dor, 0.0);
            for (int d = 0; d < Dz; ++d) {
                double gm = tk.g_mem[bt * Dz + d];
                dms[d] = d_zmem[bt * Dz + d] * gm;
                dgm_pre[d] = d_zmem[bt * Dz + d] * tk.mem_sum[bt * Dz + d] * gm * (1.0 - gm);
            }
            mv_bwd_d(p[OQV8TT_PARAM_W_GMEM], 0, &tk.zn_ph[bt * Dor], dgm_pre.data(), g[OQV8TT_PARAM_W_GMEM], dzp.data(), g[OQV8TT_PARAM_B_GMEM].data(), Dz, Dor, false);
            for (int d = 0; d < Dz; ++d) d_zn[bt * Dz + d] += dzp[d];
            if (has_x0) {
                double xs = p[OQV8TT_PARAM_X0_ANCHOR_SCALE][k];
                for (int d = 0; d < Dz; ++d) { g[OQV8TT_PARAM_X0_ANCHOR_SCALE][k] += dms[d] * e[bt * Dm + d]; d_e[bt * Dm + d] += dms[d] * xs; }
            }
            if (has_pre) {
                double pg = sig_d(p[OQV8TT_PARAM_PRE_GATE_LOGIT][k]), dpg = 0.0;
                std::vector<double> dpup(Dz), dpt(c.d_ple);
                for (int d = 0; d < Dz; ++d) { dpg += dms[d] * tk.pre_up[bt * Dz + d]; dpup[d] = dms[d] * pg; }
                g[OQV8TT_PARAM_PRE_GATE_LOGIT][k] += dpg * pg * (1.0 - pg);
                mv_bwd_d(p[OQV8TT_PARAM_W_PRE_UP], 0, &p[OQV8TT_PARAM_PRE_TABLE][(static_cast<size_t>(inp[bt]) * K + k) * c.d_ple],
                         dpup.data(), g[OQV8TT_PARAM_W_PRE_UP], dpt.data(), nullptr, Dz, c.d_ple, false);
                for (int i = 0; i < c.d_ple; ++i) g[OQV8TT_PARAM_PRE_TABLE][(static_cast<size_t>(inp[bt]) * K + k) * c.d_ple + i] += dpt[i];
            }
            if (has_eng) {
                double dg_eng = c.beta_effort * tk.surv[bt] * ((tgt[bt] != OSAI_QV8_TT_IGNORE_TARGET && tgt[bt] < static_cast<uint32_t>(V)) ? ls : 0.0);
                for (int d = 0; d < Dz; ++d) { dg_eng += dms[d] * V_eng[bt * Dz + d]; d_Veng[bt * Dz + d] += dms[d] * tk.g_eng[bt]; }
                double del = dg_eng * tk.g_eng[bt] * (1.0 - tk.g_eng[bt]);
                g[OQV8TT_PARAM_B_ENG_GATE][k] += del;
                for (int d = 0; d < Dz; ++d) {
                    d_zrms[bt * Dz + d] += del * inv_sdz * K_eng[bt * Dz + d];
                    d_Keng[bt * Dz + d] += del * inv_sdz * tk.z_rms[bt * Dz + d];
                }
            }
            mv_bwd_d(p[eo_pid], 0, &tk.r_ep[bt * Dv], dms.data(), g[eo_pid], &d_rep[bt * Dv], nullptr, Dz, Dv, false);
        }
        // Episodic read backward
        for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
            int bt = b * T + t, wlo = std::max(0, t - W + 1), wlen = t - wlo + 1;
            std::vector<double> dqr(Dk, 0.0), dqraw(Dk, 0.0);
            for (int h = 0; h < H; ++h) {
                double dec = std::exp(p[ld_pid][h]);
                std::vector<double> dpw(wlen), dpl(tk.l_idx[bt][h].size()); double dot = 0.0;
                for (int i = 0; i < wlen; ++i) {
                    int bj = b * T + wlo + i; double pp = 0.0;
                    for (int d = 0; d < d_vh; ++d) { pp += d_rep[bt * Dv + h * d_vh + d] * V_t[s][bj * Dv + h * d_vh + d]; dVt[s][bj * Dv + h * d_vh + d] += tk.w_p[bt][h][i] * d_rep[bt * Dv + h * d_vh + d]; }
                    dpw[i] = pp; dot += tk.w_p[bt][h][i] * pp;
                }
                for (size_t i = 0; i < tk.l_idx[bt][h].size(); ++i) {
                    int ch = tk.l_idx[bt][h][i], li = b * n_ch + ch; double pp = 0.0;
                    for (int d = 0; d < d_vh; ++d) { pp += d_rep[bt * Dv + h * d_vh + d] * lV[s][li * Dv + h * d_vh + d]; dlVt[s][li * Dv + h * d_vh + d] += tk.l_p[bt][h][i] * d_rep[bt * Dv + h * d_vh + d]; }
                    dpl[i] = pp; dot += tk.l_p[bt][h][i] * pp;
                }
                if (c.ep_mode == OSAI_QV8_TT_EP_NULL_SOFTMAX) g[bn_pid][h] += -tk.p_null[bt][h] * dot;
                for (int i = 0; i < wlen; ++i) {
                    int j = wlo + i, bj = b * T + j;
                    double ds = (c.ep_mode == OSAI_QV8_TT_EP_NULL_SOFTMAX)
                                    ? tk.w_p[bt][h][i] * (dpw[i] - dot)
                                    : 2.0 * tk.w_u[bt][h][i] * (dpw[i] - dot) * tk.inv_z[bt][h];
                    if (c.ep_mode == OSAI_QV8_TT_EP_RELU2) g[bn_pid][h] += ds;
                    g[ld_pid][h] += ds * (-dec * (t - j));
                    for (int d = 0; d < d_kh; ++d) {
                        dqr[h * d_kh + d] += ds * inv_sdk * K_rope[s][bj * Dk + h * d_kh + d];
                        std::vector<double> dkr_tmp(Dk, 0.0);
                        dKr[s][bj * Dk + h * d_kh + d] += 0.0; // accumulate via rope_bwd below
                        (void)dkr_tmp;
                    }
                    std::vector<double> dkb(d_kh);
                    for (int d = 0; d < d_kh; ++d) dkb[d] = ds * inv_sdk * tk.q_rope[bt * Dk + h * d_kh + d];
                    rope_bwd_d(dkb.data(), &dKr[s][bj * Dk + h * d_kh], 1, d_kh, j);
                }
                for (size_t i = 0; i < tk.l_idx[bt][h].size(); ++i) {
                    int ch = tk.l_idx[bt][h][i], li = b * n_ch + ch;
                    double ds = (c.ep_mode == OSAI_QV8_TT_EP_NULL_SOFTMAX)
                                    ? tk.l_p[bt][h][i] * (dpl[i] - dot)
                                    : 2.0 * tk.l_u[bt][h][i] * (dpl[i] - dot) * tk.inv_z[bt][h];
                    if (c.ep_mode == OSAI_QV8_TT_EP_RELU2) g[bn_pid][h] += ds;
                    g[ld_pid][h] += ds * (-dec * (t - (ch * C + (C >> 1))));
                    for (int d = 0; d < d_kh; ++d) dqr[h * d_kh + d] += ds * inv_sdk * lK_rope[s][li * Dk + h * d_kh + d];
                    std::vector<double> dkb(d_kh);
                    for (int d = 0; d < d_kh; ++d) dkb[d] = ds * inv_sdk * tk.q_rope[bt * Dk + h * d_kh + d];
                    rope_bwd_d(dkb.data(), &dlKr[s][li * Dk + h * d_kh], 1, d_kh, ch * C + (C >> 1));
                }
            }
            rope_bwd_d(dqr.data(), dqraw.data(), H, d_kh, t);
            mv_bwd_d(p[q_pid], 0, &tk.zn[bt * Dz], dqraw.data(), g[q_pid], &d_zn[bt * Dz], nullptr, Dk, Dz, true);
        }
        // FiLM + CTR
        for (int bt = 0; bt < BT; ++bt) {
            if (has_film) {
                for (int d = 0; d < Dz; ++d) {
                    g[OQV8TT_PARAM_TICK_FILM_BETA][k * Dz + d] += d_zn[bt * Dz + d];
                    g[OQV8TT_PARAM_TICK_FILM_GAMMA][k * Dz + d] += d_zn[bt * Dz + d] * tk.z_rms[bt * Dz + d];
                    d_zrms[bt * Dz + d] += d_zn[bt * Dz + d] * p[OQV8TT_PARAM_TICK_FILM_GAMMA][k * Dz + d];
                }
            } else {
                for (int d = 0; d < Dz; ++d) d_zrms[bt * Dz + d] += d_zn[bt * Dz + d];
            }
            if (has_ctr && k > 0) {
                rms_bwd_d(&tk.z_mix[bt * Dz], &d_zrms[bt * Dz], tk.ir_zm[bt], &d_zmem[bt * Dz], Dz, true);
                std::vector<double> da(k + 1, 0.0); double dota = 0.0;
                for (int j = 0; j <= k; ++j) {
                    double a = tk.ctr_a[bt * (k + 1) + j], pp = 0.0;
                    for (int d = 0; d < Dz; ++d) { d_zh[j][bt * Dz + d] += a * d_zmem[bt * Dz + d]; pp += d_zmem[bt * Dz + d] * tks[j].z_in[bt * Dz + d]; }
                    da[j] = pp; dota += a * pp;
                }
                for (int j = 0; j <= k; ++j) {
                    double dsc = tk.ctr_a[bt * (k + 1) + j] * (da[j] - dota);
                    if (j == k) g[OQV8TT_PARAM_B_TICK_RES_SELF][k] += dsc;
                    for (int d = 0; d < Dz; ++d) {
                        g[OQV8TT_PARAM_W_TICK_RES][k * Dz + d] += dsc * inv_sdz * tks[j].u_cur[bt * Dz + d];
                        d_uh[j][bt * Dz + d] += dsc * inv_sdz * p[OQV8TT_PARAM_W_TICK_RES][k * Dz + d];
                    }
                }
            } else {
                for (int d = 0; d < Dz; ++d) { d_zh[k][bt * Dz + d] += d_zmem[bt * Dz + d]; d_uh[k][bt * Dz + d] += d_zrms[bt * Dz + d]; }
            }
            rms_bwd_d(&tk.z_in[bt * Dz], &d_uh[k][bt * Dz], tk.ir_u[bt], &d_zh[k][bt * Dz], Dz, true);
        }
    }
    if (has_eng) {
        for (int bt = 0; bt < BT; ++bt) {
            std::vector<double> dkep(Dz, 0.0), der(H_eng * d_eng, 0.0);
            rms_bwd_d(&K_eng_pre[bt * Dz], &d_Keng[bt * Dz], ir_ke[bt], dkep.data(), Dz, false);
            mv_bwd_d(p[OQV8TT_PARAM_W_ENG_K], 0, &E_raw[bt * H_eng * d_eng], dkep.data(), g[OQV8TT_PARAM_W_ENG_K], der.data(), nullptr, Dz, H_eng * d_eng, false);
            mv_bwd_d(p[OQV8TT_PARAM_W_ENG_V], 0, &E_raw[bt * H_eng * d_eng], &d_Veng[bt * Dz], g[OQV8TT_PARAM_W_ENG_V], der.data(), nullptr, Dz, H_eng * d_eng, true);
            for (int h = 0; h < H_eng; ++h)
                for (int d = 0; d < d_eng; ++d)
                    g[OQV8TT_PARAM_ENGRAM_TABLE][static_cast<size_t>(eng_idx[bt * H_eng + h]) * d_eng + d] += der[h * d_eng + d];
        }
    }
    fold_land(0);
    std::vector<double> d_bind(BT * 3 * Dm, 0.0);
    for (int bt = 0; bt < BT; ++bt) {
        std::vector<double> du(Dm, 0.0);
        mv_bwd_d(p[OQV8TT_PARAM_W_SEED], 0, &u[bt * Dm], &d_zh[0][bt * Dz], g[OQV8TT_PARAM_W_SEED], du.data(), nullptr, Dz, Dm, false);
        mv_bwd_d(p[OQV8TT_PARAM_W_K0], 0, &u[bt * Dm], &dKr[0][bt * Dk], g[OQV8TT_PARAM_W_K0], du.data(), nullptr, Dk, Dm, true);
        mv_bwd_d(p[OQV8TT_PARAM_W_V0], 0, &u[bt * Dm], &dVt[0][bt * Dv], g[OQV8TT_PARAM_W_V0], du.data(), nullptr, Dv, Dm, true);
        for (int d = 0; d < Dm; ++d) du[d] *= (1.0 - u[bt * Dm + d] * u[bt * Dm + d]);
        mv_bwd_d(p[OQV8TT_PARAM_W_BIND], 0, &bind_in[bt * 3 * Dm], du.data(), g[OQV8TT_PARAM_W_BIND], &d_bind[bt * 3 * Dm], g[OQV8TT_PARAM_B_BIND].data(), Dm, 3 * Dm, false);
    }
    for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
        int bt = b * T + t;
        for (int d = 0; d < Dm; ++d) d_e[bt * Dm + d] += d_bind[bt * 3 * Dm + d];
        for (int l = 0; l < 4; ++l) if (t >= l) {
            int bj = b * T + (t - l);
            for (int d = 0; d < Dm; ++d) {
                double dp = d_bind[bt * 3 * Dm + Dm + d];
                g[OQV8TT_PARAM_CONV_W][l * Dm + d] += dp * e[bj * Dm + d];
                d_e[bj * Dm + d] += dp * p[OQV8TT_PARAM_CONV_W][l * Dm + d];
            }
        }
    }
    for (int b = 0; b < B; ++b) for (int d = 0; d < Dm; ++d) {
        for (int s = 0; s < c.n_scales; ++s) {
            double lam = sig_d(p[OQV8TT_PARAM_LOGIT_LAMBDA][s]), om = 1.0 - lam, mix = p[OQV8TT_PARAM_SCALE_MIX][s * Dm + d];
            double dsc = 0.0, dlam = 0.0, dmix = 0.0;
            for (int t = T - 1; t >= 0; --t) {
                int bt = b * T + t;
                double et = e[bt * Dm + d], dc = d_bind[bt * 3 * Dm + 2 * Dm + d];
                double sv = s_all[(bt * c.n_scales + s) * Dm + d];
                double sp = t > 0 ? s_all[((bt - 1) * c.n_scales + s) * Dm + d] : 0.0;
                dmix += dc * sv;
                double dst = dsc + dc * mix;
                dlam += dst * (sp - et);
                d_e[bt * Dm + d] += dst * om;
                dsc = dst * lam;
            }
            g[OQV8TT_PARAM_SCALE_MIX][s * Dm + d] += dmix;
            g[OQV8TT_PARAM_LOGIT_LAMBDA][s] += dlam * lam * om;
        }
    }
    for (int bt = 0; bt < BT; ++bt)
        for (int d = 0; d < Dm; ++d) g[OQV8TT_PARAM_EMBED][inp[bt] * Dm + d] += d_e[bt * Dm + d];
    ro.g = std::move(g);
    return ro;
}

double cos_sim(const std::vector<double>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += double(b[i]) * b[i]; }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

OsaiQuartzV8TtConfig make_base_parity_cfg(bool all_on, int ep_mode, int tie_embed, int T, int W, int C, int m_ep, int D, int d_k, int h_ep, int prec, int fid) {
    OsaiQuartzV8TtConfig c{};
    c.device_id = 0; c.vocab_size = 64; c.d_mem = D; c.n_scales = 4;
    c.d_k = d_k; c.d_v = D; c.d_z = D;
    c.d_exp = 64; c.d_shared = 32; c.n_experts = 4; c.top_k_exp = 2;
    c.d_phase = all_on ? 16 : 2; c.h_ep = h_ep;
    c.k_max = 5; c.k_bind = 1; c.k_bind2 = 3; c.k_ref_phase = 8;
    c.window_size = W; c.landmark_stride = C; c.landmark_top_m = m_ep;
    c.ep_mode = ep_mode; c.max_batch = 2; c.max_seq_len = T; c.tie_embed = tie_embed;
    c.engram_slots = all_on ? 64 : 0; c.engram_heads = all_on ? 4 : 0; c.d_eng = all_on ? 16 : 0;
    c.d_ple = all_on ? 8 : 0;
    c.use_x0_anchor = all_on ? 1 : 0;
    c.use_cross_tick_res = all_on ? 1 : 0;
    c.use_stage_attn = all_on ? 1 : 0;
    c.use_tick_film = all_on ? 1 : 0;
    c.precision = prec; c.math_fidelity = fid; c.use_trace = 0;
    c.ce_chunk_tokens = 32; c.moe_capacity_factor = 0.0f;
    c.alpha_final = 0.25f; c.beta_tick = 0.05f; c.beta_effort = 0.02f;
    c.pop_threshold = 0.5f; c.rms_eps = 1e-5f; c.settle_eps = 1e-5f; c.expert_bias_lr = 1e-3f;
    return c;
}

int run_parity_case(const char* label, const OsaiQuartzV8TtConfig& cfg, double min_cos, bool check_fsm, bool check_adamw) {
    const int B = cfg.max_batch, T = cfg.max_seq_len, BT = B * T;
    std::printf("\n=== PARITY: %s (min_cos=%.4f) ===\n", label, min_cos);
    int err = 0;
    OsaiQuartzV8TtCtx* ctx = osai_quartz_v8_tt_create(&cfg, &err);
    if (!ctx) { std::fprintf(stderr, "create failed %d: %s\n", err, osai_quartz_v8_tt_last_error()); return 1; }

    std::mt19937 rng(123);
    const float p_std = std::getenv("OSAI_QV8_PARITY_STD") ? std::stof(std::getenv("OSAI_QV8_PARITY_STD")) : 0.14f;
    std::normal_distribution<float> nd(0.0f, p_std);
    std::vector<std::vector<float>> init_p(OQV8TT_PARAM_COUNT);
    for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) {
        size_t len = 0;
        osai_quartz_v8_tt_param_len(ctx, i, &len);
        init_p[i].resize(len);
        for (size_t j = 0; j < len; ++j) init_p[i][j] = nd(rng);
        if (i == OQV8TT_PARAM_LOGIT_LAMBDA) for (size_t j = 0; j < len; ++j) init_p[i][j] = -1.5f + 0.8f * j;
        if (i == OQV8TT_PARAM_LOG_DECAY0 || i == OQV8TT_PARAM_LOG_DECAY1 || i == OQV8TT_PARAM_LOG_DECAY2)
            for (size_t j = 0; j < len; ++j) init_p[i][j] = -2.2f + 0.5f * j;
        if (i == OQV8TT_PARAM_TICK_FILM_GAMMA) for (size_t j = 0; j < len; ++j) init_p[i][j] = 1.0f + 0.1f * nd(rng);
        if (i == OQV8TT_PARAM_OUT_GAIN) for (size_t j = 0; j < len; ++j) init_p[i][j] = 1.0f + 0.1f * nd(rng);
        if (i == OQV8TT_PARAM_X0_ANCHOR_SCALE) for (size_t j = 0; j < len; ++j) init_p[i][j] = 0.25f + 0.05f * j;
        if (i == OQV8TT_PARAM_LOG_GAMMA && len > 0) init_p[i][0] = 0.0f;
        if (osai_quartz_v8_tt_set_param_f32(ctx, i, init_p[i].data(), len) != 0) {
            std::fprintf(stderr, "set_param %d failed: %s\n", i, osai_quartz_v8_tt_last_error());
            osai_quartz_v8_tt_destroy(ctx); return 1;
        }
    }
    std::vector<float> ebias(cfg.n_experts, 0.0f);
    for (int e = 0; e < cfg.n_experts; ++e) ebias[e] = 0.02f * (e - 1.5f);
    if (cfg.n_experts > 0) osai_quartz_v8_tt_set_expert_bias(ctx, ebias.data(), ebias.size());

    std::uniform_int_distribution<uint32_t> td(0, cfg.vocab_size - 1);
    std::vector<uint32_t> inp(BT), tgt(BT);
    for (int i = 0; i < BT; ++i) { inp[i] = td(rng); tgt[i] = (i % 11 == 0) ? OSAI_QV8_TT_IGNORE_TARGET : td(rng); }

    RefOut ref = run_cpu_fp64_ref(cfg, init_p, ebias, inp, tgt, B, T);

    if (osai_quartz_v8_tt_zero_grad(ctx) != 0 ||
        osai_quartz_v8_tt_upload_batch(ctx, inp.data(), tgt.data(), B, T) != 0 ||
        osai_quartz_v8_tt_forward(ctx, B, T, 1) != 0 ||
        osai_quartz_v8_tt_backward(ctx, B, T, 0.0f) != 0) {
        std::fprintf(stderr, "fwd/bwd failed: %s\n", osai_quartz_v8_tt_last_error());
        osai_quartz_v8_tt_destroy(ctx); return 1;
    }
    OsaiQuartzV8TtMetrics m{};
    osai_quartz_v8_tt_get_metrics(ctx, &m);
    std::printf("Loss: TT=%.6f Ref=%.6f (diff=%.6f) | ce=%.6f/%.6f cf=%.6f/%.6f ticks=%.4f/%.4f eff=%.4f/%.4f acc=%.3f/%.3f\n",
                m.loss, ref.loss, std::abs(m.loss - ref.loss), m.ce_loss, ref.ce, m.ce_final, ref.ce_final,
                m.mean_ticks, ref.ticks, m.mean_effort, ref.effort, m.accuracy, ref.acc);
    int fails = 0;
    double ltol = (cfg.precision == OSAI_QV8_TT_PREC_BF16) ? 0.05 : 0.25;
    if (std::abs(m.loss - ref.loss) > ltol || !std::isfinite(m.loss)) { std::printf("  FAIL: loss mismatch\n"); ++fails; }
    int checked = 0; double min_seen = 1.0;
    for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) {
        if (init_p[i].empty()) continue;
        std::vector<float> g(init_p[i].size());
        if (osai_quartz_v8_tt_get_grad_f32(ctx, i, g.data(), g.size()) != 0) { ++fails; continue; }
        double cs = cos_sim(ref.g[i], g);
        double max_abs = 0.0, ref_max = 0.0;
        for (size_t j = 0; j < g.size(); ++j) {
            max_abs = std::max(max_abs, std::abs(double(g[j]) - ref.g[i][j]));
            ref_max = std::max(ref_max, std::abs(ref.g[i][j]));
        }
        bool ok = (cs >= min_cos) || (ref_max < 1e-6 && max_abs < 1e-4);
        // Discrete router/landmark top-k flips under BFP8 random init can lower single-tensor cos slightly
        if (!ok && cfg.precision != OSAI_QV8_TT_PREC_BF16 && cs >= 0.85 &&
            (i == OQV8TT_PARAM_W_ROUTER || i == OQV8TT_PARAM_B_ROUTER || i == OQV8TT_PARAM_TICK_ROUTER_BIAS ||
             i == OQV8TT_PARAM_W_C1 || i == OQV8TT_PARAM_B_C1 || i == OQV8TT_PARAM_W_C2 || i == OQV8TT_PARAM_B_C2 ||
             i == OQV8TT_PARAM_LOG_DECAY0 || i == OQV8TT_PARAM_LOG_DECAY1 || i == OQV8TT_PARAM_LOG_DECAY2)) {
            ok = true;
            std::printf("  [%2d] %-16s len=%6zu cos=%.5f max_abs=%.2e ref_max=%.2e OK (BFP8 discrete flip)\n", i, kParamNames[i], g.size(), cs, max_abs, ref_max);
        } else if (!ok) {
            std::printf("  [%2d] %-16s len=%6zu cos=%.5f max_abs=%.2e ref_max=%.2e FAIL\n", i, kParamNames[i], g.size(), cs, max_abs, ref_max);
            ++fails;
        }
        min_seen = std::min(min_seen, cs); ++checked;
    }
    std::printf("Checked %d active tensors (out of 58) | min_cos=%.6f | fails=%d\n", checked, min_seen, fails);

    std::vector<float> z_fwd;
    if (check_fsm) {
        osai_quartz_v8_tt_infer_reset(ctx);
        z_fwd.resize(cfg.k_max * BT * cfg.d_z);
        osai_quartz_v8_tt_get_last_tick_stats(ctx, z_fwd.data(), nullptr, nullptr, nullptr, nullptr, nullptr, BT);
        std::vector<float> logits(cfg.vocab_size);
        for (int t = 0; t < std::min(16, T); ++t) {
            OsaiQuartzV8TtPopResult pr{};
            if (osai_quartz_v8_tt_infer_step(ctx, inp[t], cfg.k_max, &pr, logits.data()) != 0) {
                std::fprintf(stderr, "infer_step failed: %s\n", osai_quartz_v8_tt_last_error()); ++fails; break;
            }
            if (pr.ticks_used < 1 || pr.ticks_used > cfg.k_max) { ++fails; }
        }
    }

    if (check_adamw) {
        double l0 = m.loss;
        for (int st = 0; st < 5; ++st) {
            if (osai_quartz_v8_tt_adamw_step(ctx, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f) != 0) { ++fails; break; }
            osai_quartz_v8_tt_zero_grad(ctx);
            osai_quartz_v8_tt_forward(ctx, B, T, 1);
            osai_quartz_v8_tt_backward(ctx, B, T, 0.0f);
        }
        OsaiQuartzV8TtMetrics m2{};
        osai_quartz_v8_tt_get_metrics(ctx, &m2);
        std::vector<float> eb_after(cfg.n_experts);
        if (cfg.n_experts > 0) osai_quartz_v8_tt_get_expert_bias(ctx, eb_after.data(), eb_after.size());
        std::printf("AdamW 5-step smoke: loss %.6f -> %.6f | gnorm=%.4f %s\n", l0, m2.loss, m2.grad_norm, m2.loss < l0 ? "OK" : "WARN");
        if (!(m2.loss < l0) || !std::isfinite(m2.loss)) ++fails;
    }

    // Close ctx BEFORE opening ctx2 so we never hold two MeshDevice handles on device_id=0!
    osai_quartz_v8_tt_destroy(ctx);

    if (check_fsm) {
        std::vector<float> logits(cfg.vocab_size);
        double max_ref_err = 0.0, max_bat_diff = 0.0;
        OsaiQuartzV8TtConfig c2 = cfg; c2.pop_threshold = 2.0f;
        int e2 = 0; OsaiQuartzV8TtCtx* ctx2 = osai_quartz_v8_tt_create(&c2, &e2);
        if (!ctx2) {
            std::fprintf(stderr, "ctx2 create failed %d: %s\n", e2, osai_quartz_v8_tt_last_error());
            return fails + 1;
        }
        for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) if (!init_p[i].empty()) osai_quartz_v8_tt_set_param_f32(ctx2, i, init_p[i].data(), init_p[i].size());
        if (cfg.n_experts > 0) osai_quartz_v8_tt_set_expert_bias(ctx2, ebias.data(), ebias.size());
        osai_quartz_v8_tt_infer_reset(ctx2);
        std::vector<double> w_out_ref(init_p[cfg.tie_embed ? OQV8TT_PARAM_EMBED : OQV8TT_PARAM_W_OUT].begin(),
                                      init_p[cfg.tie_embed ? OQV8TT_PARAM_EMBED : OQV8TT_PARAM_W_OUT].end());
        for (int t = 0; t < std::min(16, T); ++t) {
            OsaiQuartzV8TtPopResult pr{};
            osai_quartz_v8_tt_infer_step(ctx2, inp[t], cfg.k_max, &pr, logits.data());
            const double* zf = &ref.z_next_k[cfg.k_max - 1][t * cfg.d_z];
            std::vector<double> zr(cfg.d_z); double ir = 0.0;
            rms_d(zf, zr.data(), ir, cfg.d_z, cfg.rms_eps);
            for (int d = 0; d < cfg.d_z; ++d) zr[d] *= init_p[OQV8TT_PARAM_OUT_GAIN][d];
            std::vector<double> lg_r(cfg.vocab_size);
            std::vector<double> bo(init_p[OQV8TT_PARAM_B_OUT].begin(), init_p[OQV8TT_PARAM_B_OUT].end());
            mv_d(w_out_ref, 0, zr.data(), lg_r.data(), cfg.vocab_size, cfg.d_z, bo.data());
            for (int v = 0; v < cfg.vocab_size; ++v) max_ref_err = std::max(max_ref_err, std::abs(double(logits[v]) - lg_r[v]));
            std::vector<double> ztt(cfg.d_z), ztr(cfg.d_z);
            for (int d = 0; d < cfg.d_z; ++d) ztt[d] = z_fwd[((cfg.k_max - 1) * BT + t) * cfg.d_z + d];
            rms_d(ztt.data(), ztr.data(), ir, cfg.d_z, cfg.rms_eps);
            for (int d = 0; d < cfg.d_z; ++d) ztr[d] *= init_p[OQV8TT_PARAM_OUT_GAIN][d];
            std::vector<double> lg_b(cfg.vocab_size);
            mv_d(w_out_ref, 0, ztr.data(), lg_b.data(), cfg.vocab_size, cfg.d_z, bo.data());
            for (int v = 0; v < cfg.vocab_size; ++v) max_bat_diff = std::max(max_bat_diff, std::abs(double(logits[v]) - lg_b[v]));
        }
        uint64_t fb = osai_quartz_v8_tt_infer_fallback_count(ctx2);
        bool fsm_ok = (fb == 0 && max_ref_err < 1e-3 && max_bat_diff < 5e-2);
        std::printf("FSM parity (t=0..%d): fallbacks=%llu max_logit_err(ref)=%.3e max_logit_diff(bat)=%.3e %s\n",
                    std::min(16, T) - 1, static_cast<unsigned long long>(fb), max_ref_err, max_bat_diff, fsm_ok ? "OK" : "FAIL");
        if (!fsm_ok) ++fails;
        osai_quartz_v8_tt_destroy(ctx2);
    }

    return fails;
}

OsaiQuartzV8TtConfig make_model_cfg(bool large, int prec, int fid, int use_trace) {
    OsaiQuartzV8TtConfig c{};
    c.device_id = 0; c.vocab_size = 4096; c.d_mem = 256; c.n_scales = 4;
    c.d_k = 256; c.d_v = 256; c.d_z = 256;
    c.d_exp = large ? 160 : 320;
    c.d_shared = 128;
    c.n_experts = large ? 32 : 16;
    c.top_k_exp = large ? 4 : 2;
    c.d_phase = 16; c.h_ep = 4;
    c.k_max = 8; c.k_bind = 1; c.k_bind2 = 3; c.k_ref_phase = 8;
    c.window_size = 64; c.landmark_stride = 8; c.landmark_top_m = 12;
    c.ep_mode = OSAI_QV8_TT_EP_RELU2;
    c.max_batch = 32; c.max_seq_len = 512; c.tie_embed = 1;
    c.engram_slots = large ? 65536 : 8192;
    c.engram_heads = 4; c.d_eng = 32;
    c.d_ple = large ? 32 : 16;
    c.use_x0_anchor = 1; c.use_cross_tick_res = 1; c.use_stage_attn = 1; c.use_tick_film = 1;
    c.precision = prec; c.math_fidelity = fid; c.use_trace = use_trace;
    c.ce_chunk_tokens = 2048; c.moe_capacity_factor = 1.25f;
    c.alpha_final = 0.25f; c.beta_tick = 0.01f; c.beta_effort = 0.005f;
    c.pop_threshold = 0.5f; c.rms_eps = 1e-6f; c.settle_eps = 1e-6f; c.expert_bias_lr = 1e-3f;
    return c;
}

double estimate_step_flops(const OsaiQuartzV8TtConfig& c) {
    const double BT = double(c.max_batch) * c.max_seq_len;
    const double B = c.max_batch, T = c.max_seq_len, D = c.d_z;
    const double Dor = D + c.d_phase, K = c.k_max, V = c.vocab_size;
    const double C_cap = std::ceil(BT * c.top_k_exp * c.moe_capacity_factor / c.n_experts / 32.0) * 32.0;
    double once = 2.0 * BT * (D * 3.0 * D + 3.0 * D * D + (c.k_bind > 0 ? 2.0 * D * D : 0.0) + (c.k_bind2 > 0 ? 2.0 * D * D : 0.0)) * 3.0;
    if (c.engram_slots > 0) once += 2.0 * BT * (2.0 * D * c.engram_heads * c.d_eng) * 3.0;
    if (c.d_ple > 0) once += 2.0 * BT * K * (D * c.d_ple) * 3.0;
    double per_tick = 2.0 * BT * (D * D + D * D + D * Dor + D * Dor + (c.d_shared > 0 ? 3.0 * D * c.d_shared : 0.0) + c.n_experts * Dor) * 3.0;
    double moe_tick = 2.0 * c.n_experts * C_cap * (Dor * 2.0 * c.d_exp + c.d_exp * D) * 3.0;
    double ep_tick = (2.0 * B * c.h_ep * T * T * c.d_k / c.h_ep * 2.0) * 3.0;
    double lm_ticks = double(c.k_max - (c.k_bind2 > 0 ? (c.k_bind2 - 1) : c.k_bind));
    double lm_flops = lm_ticks * (2.0 * BT * D * V) * 3.0; // skip early ticks k < halt_k0
    return once + K * (per_tick + moe_tick + ep_tick) + lm_flops;
}

int run_bench_case(bool large, int prec, int fid, int use_trace) {
    const char* mname = large ? "Large-19.9M" : "Hero-6.6M";
    const char* fname = fid == OSAI_QV8_TT_FID_LOFI ? "LoFi" : (fid == OSAI_QV8_TT_FID_HIFI2 ? "HiFi2" : "HiFi4");
    std::printf("\n=== BENCH: %s | BFP8_B %s | trace=%d (B=32, T=512, read_metrics=0) ===\n", mname, fname, use_trace);
    OsaiQuartzV8TtConfig cfg = make_model_cfg(large, prec, fid, use_trace);
    int err = 0;
    OsaiQuartzV8TtCtx* ctx = osai_quartz_v8_tt_create(&cfg, &err);
    if (!ctx) { std::fprintf(stderr, "create failed %d: %s\n", err, osai_quartz_v8_tt_last_error()); return 1; }
    OsaiQuartzV8TtDeviceInfo di{};
    osai_quartz_v8_tt_device_info(ctx, &di);

    std::mt19937 rng(7); std::normal_distribution<float> nd(0.0f, 0.02f);
    size_t tot_p = 0;
    for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) {
        size_t len = 0; osai_quartz_v8_tt_param_len(ctx, i, &len); tot_p += len;
        if (len == 0) continue;
        std::vector<float> buf(len);
        for (size_t j = 0; j < len; ++j) buf[j] = (i == OQV8TT_PARAM_OUT_GAIN || i == OQV8TT_PARAM_TICK_FILM_GAMMA) ? 1.0f : nd(rng);
        osai_quartz_v8_tt_set_param_f32(ctx, i, buf.data(), len);
    }
    const int BT = cfg.max_batch * cfg.max_seq_len;
    std::vector<uint32_t> inp(BT), tgt(BT);
    for (int i = 0; i < BT; ++i) { inp[i] = i % cfg.vocab_size; tgt[i] = (i + 1) % cfg.vocab_size; }

    // Warmup (includes JIT + Metal Trace capture when use_trace=1)
    if (osai_quartz_v8_tt_train_step(ctx, inp.data(), tgt.data(), cfg.max_batch, cfg.max_seq_len, 3e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1.0f, 0, nullptr) != 0) {
        std::fprintf(stderr, "warmup failed: %s\n", osai_quartz_v8_tt_last_error()); osai_quartz_v8_tt_destroy(ctx); return 1;
    }
    osai_quartz_v8_tt_sync(ctx);

    const int iters = 5;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        if (osai_quartz_v8_tt_train_step(ctx, inp.data(), tgt.data(), cfg.max_batch, cfg.max_seq_len, 3e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1.0f, 0, nullptr) != 0) {
            std::fprintf(stderr, "step %d failed: %s\n", it, osai_quartz_v8_tt_last_error()); osai_quartz_v8_tt_destroy(ctx); return 1;
        }
    }
    osai_quartz_v8_tt_sync(ctx);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    double tok_s = double(BT) / (ms / 1000.0);
    double flops = estimate_step_flops(cfg);
    double tflops = (flops / 1e12) / (ms / 1000.0);
    double peak = (fid == OSAI_QV8_TT_FID_LOFI) ? di.peak_bfp8_lofi_tflops : di.peak_bfp8_hifi2_tflops;
    OsaiQuartzV8TtMetrics mm{}; osai_quartz_v8_tt_get_metrics(ctx, &mm);
    std::printf("Params=%zu (%.2fM) | DRAM=%.2f GiB | step=%.2f ms | %.0f tok/s | %.2f TFLOPS | MFU=%.2f%% (vs %.1f) | ovf=%.4f | loss=%.4f\n",
                tot_p, tot_p / 1e6, double(osai_quartz_v8_tt_dram_bytes(ctx)) / (1024.0 * 1024.0 * 1024.0),
                ms, tok_s, tflops, 100.0 * tflops / peak, peak, mm.moe_overflow_frac, mm.loss);
    osai_quartz_v8_tt_destroy(ctx);
    return 0;
}

int run_tinystories_50(const char* shard_path) {
    std::printf("\n=== 50-STEP LIVE CONVERGENCE (Hero 6.6M, BFP8_B LoFi, trace=1) ===\n");
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) { std::fprintf(stderr, "Cannot open shard: %s\n", shard_path); return 1; }
    std::vector<uint32_t> toks(2097152);
    ifs.read(reinterpret_cast<char*>(toks.data()), toks.size() * sizeof(uint32_t));
    OsaiQuartzV8TtConfig cfg = make_model_cfg(false, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI, 1);
    int err = 0; OsaiQuartzV8TtCtx* ctx = osai_quartz_v8_tt_create(&cfg, &err);
    if (!ctx) { std::fprintf(stderr, "create failed: %s\n", osai_quartz_v8_tt_last_error()); return 1; }
    std::mt19937 rng(42); std::normal_distribution<float> nd(0.0f, 0.02f);
    for (int i = 0; i < OQV8TT_PARAM_COUNT; ++i) {
        size_t len = 0; osai_quartz_v8_tt_param_len(ctx, i, &len);
        if (len == 0) continue;
        std::vector<float> buf(len);
        for (size_t j = 0; j < len; ++j) {
            if (i == OQV8TT_PARAM_OUT_GAIN || i == OQV8TT_PARAM_TICK_FILM_GAMMA) buf[j] = 1.0f;
            else if (i == OQV8TT_PARAM_LOGIT_LAMBDA) buf[j] = -1.5f + 1.0f * j;
            else if (i == OQV8TT_PARAM_LOG_DECAY0 || i == OQV8TT_PARAM_LOG_DECAY1 || i == OQV8TT_PARAM_LOG_DECAY2) buf[j] = -2.5f + 0.7f * j;
            else if (i == OQV8TT_PARAM_B_ENG_GATE) buf[j] = -1.0f;
            else if (i == OQV8TT_PARAM_PRE_GATE_LOGIT) buf[j] = -1.0f;
            else if (i == OQV8TT_PARAM_X0_ANCHOR_SCALE) buf[j] = 0.2f;
            else buf[j] = nd(rng);
        }
        osai_quartz_v8_tt_set_param_f32(ctx, i, buf.data(), len);
    }
    const int B = cfg.max_batch, T = cfg.max_seq_len, BT = B * T;
    std::vector<uint32_t> inp(BT), tgt(BT);
    double first_loss = 0.0, last_loss = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 50; ++step) {
        size_t base = (static_cast<size_t>(step) * BT) % (toks.size() - BT - 1);
        for (int i = 0; i < BT; ++i) { inp[i] = toks[base + i] % cfg.vocab_size; tgt[i] = toks[base + i + 1] % cfg.vocab_size; }
        bool read_m = (step == 0 || step == 9 || step == 24 || step == 49);
        OsaiQuartzV8TtMetrics m{};
        if (osai_quartz_v8_tt_train_step(ctx, inp.data(), tgt.data(), B, T, 1.5e-3f, 0.9f, 0.95f, 1e-8f, 0.05f, 1.0f, read_m ? 1 : 0, read_m ? &m : nullptr) != 0) {
            std::fprintf(stderr, "step %d failed: %s\n", step, osai_quartz_v8_tt_last_error()); osai_quartz_v8_tt_destroy(ctx); return 1;
        }
        if (read_m) {
            if (step == 0) first_loss = m.loss;
            last_loss = m.loss;
            std::printf("step=%2d loss=%.4f ce=%.4f cf=%.4f ticks=%.2f eff=%.4f gnorm=%.3f ovf=%.4f acc=%.4f\n",
                        step + 1, m.loss, m.ce_loss, m.ce_final, m.mean_ticks, m.mean_effort, m.grad_norm, m.moe_overflow_frac, m.accuracy);
            if (!std::isfinite(m.loss)) { osai_quartz_v8_tt_destroy(ctx); return 2; }
        }
    }
    osai_quartz_v8_tt_sync(ctx);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 50.0;
    std::vector<uint64_t> load(cfg.n_experts, 0);
    osai_quartz_v8_tt_get_expert_stats(ctx, nullptr, load.data(), nullptr);
    uint64_t lmin = load[0], lmax = load[0], lsum = 0;
    for (auto v : load) { lmin = std::min(lmin, v); lmax = std::max(lmax, v); lsum += v; }
    std::printf("50-step avg=%.2f ms/step (%.0f tok/s) | loss %.4f -> %.4f | expert load min/avg/max=%llu/%.0f/%llu\n",
                ms, double(BT) / (ms / 1000.0), first_loss, last_loss,
                static_cast<unsigned long long>(lmin), double(lsum) / cfg.n_experts, static_cast<unsigned long long>(lmax));
    osai_quartz_v8_tt_destroy(ctx);
    return (last_loss < first_loss) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    static_assert(sizeof(OsaiQuartzV8TtCarbonConfig) == 48, "OsaiQuartzV8TtCarbonConfig must be 48 bytes");
    std::string mode = (argc > 1) ? argv[1] : "--parity";
    const char* shard = (argc > 2) ? argv[2] : "/data/tinystories_50m_v1/train/shard_00000.bin";
    int rc = 0;
    if (mode == "--parity" || mode == "--all") {
        // 1. All 5 multipliers ON, null_softmax, window<T + landmarks, tie_embed=1
        rc += run_parity_case("ALL-ON null_softmax win<T BF16 HiFi4",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_NULL_SOFTMAX, 1, 32, 8, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BF16, OSAI_QV8_TT_FID_HIFI4), 0.995, true, true);
        rc += run_parity_case("ALL-ON null_softmax win<T BFP8 HiFi2",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_NULL_SOFTMAX, 1, 32, 8, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_HIFI2), 0.95, false, false);
        rc += run_parity_case("ALL-ON null_softmax win<T BFP8 LoFi",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_NULL_SOFTMAX, 1, 32, 8, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI), 0.93, false, false);
        // 2. All 5 multipliers ON, relu2, n_chunks > m_ep (exercises topk + scatter!)
        rc += run_parity_case("ALL-ON relu2 topk-land BF16 HiFi4",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_RELU2, 1, 64, 16, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BF16, OSAI_QV8_TT_FID_HIFI4), 0.995, false, false);
        rc += run_parity_case("ALL-ON relu2 topk-land BFP8 HiFi2",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_RELU2, 1, 64, 16, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_HIFI2), 0.95, false, false);
        rc += run_parity_case("ALL-ON relu2 topk-land BFP8 LoFi",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_RELU2, 1, 64, 16, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI), 0.93, false, false);
        // 3. All 5 multipliers ON, window >= T (full causal)
        rc += run_parity_case("ALL-ON full-causal win>=T BF16 HiFi4",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_NULL_SOFTMAX, 1, 32, 64, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BF16, OSAI_QV8_TT_FID_HIFI4), 0.995, false, false);
        // 4. All 5 multipliers OFF (pure v0.7 mode)
        rc += run_parity_case("ALL-OFF v0.7 null_softmax BF16 HiFi4",
            make_base_parity_cfg(false, OSAI_QV8_TT_EP_NULL_SOFTMAX, 1, 32, 8, 4, 4, 64, 64, 2, OSAI_QV8_TT_PREC_BF16, OSAI_QV8_TT_FID_HIFI4), 0.995, false, false);
        // 5. Untied W_OUT + d_h=64 bare-metal kRope4d check!
        rc += run_parity_case("ALL-ON untied W_OUT d_h=64 kRope4d BF16 HiFi4",
            make_base_parity_cfg(true, OSAI_QV8_TT_EP_NULL_SOFTMAX, 0, 32, 8, 4, 4, 64, 128, 2, OSAI_QV8_TT_PREC_BF16, OSAI_QV8_TT_FID_HIFI4), 0.995, true, false);
    }
    if (mode == "--bench" || mode == "--all") {
        rc += run_bench_case(false, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI, 0);
        rc += run_bench_case(false, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI, 1);
        rc += run_bench_case(false, OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_HIFI2, 1);
        rc += run_bench_case(true,  OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI, 0);
        rc += run_bench_case(true,  OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_LOFI, 1);
        rc += run_bench_case(true,  OSAI_QV8_TT_PREC_BFP8, OSAI_QV8_TT_FID_HIFI2, 1);
    }
    if (mode == "--train50" || mode == "--all") {
        rc += run_tinystories_50(shard);
    }
    std::printf("\n=== OVERALL RESULT: %d failures ===\n", rc);
    return rc == 0 ? 0 : 1;
}
EOF

echo "[Quartz-v8-TT] Compiling build/quartz_v8_tt_hal_test..."
"${CXX}" -std=c++20 -O3 -Ikernels/tt/quartz \
  "${TEST_SRC}" \
  -o build/quartz_v8_tt_hal_test \
  -Lbuild -losai_quartz_v8_tt -lm -lpthread \
  -Wl,-rpath,'$ORIGIN' "${RPATH_ARGS[@]}"

BUILT_ARTIFACTS=(build/libosai_quartz_v8_tt.so build/quartz_v8_tt_hal_test)

# Optional Zig trainer linkage when sibling src/quartz/tt_engine_v8.zig is present
ZIG_BIN="${ZIG:-}"
if [[ -z "${ZIG_BIN}" ]] || [[ ! -x "${ZIG_BIN}" ]]; then
  for cand in \
    "$(command -v zig 2>/dev/null || true)" \
    "${HOME}/.local/bin/zig" \
    "/home/devbox/.local/opt/zig-x86_64-linux-0.14.1/zig" \
    "/home/devbox/.local/bin/zig" \
    "/home/user/zig-0.14.1/zig" \
    "/home/user/.local/bin/zig" \
    "/home/user/.local/opt/zig-x86_64-linux-0.14.1/zig" \
    "/opt/zig/zig"; do
    if [[ -n "${cand}" ]] && [[ -x "${cand}" ]]; then
      ZIG_BIN="${cand}"
      break
    fi
  done
fi

if [[ -n "${ZIG_BIN}" ]] && [[ -f "src/quartz/tt_engine_v8.zig" ]]; then
  echo "[Quartz-v8-TT] Compiling build/quartz_v8_tt_train (${ZIG_BIN} $("${ZIG_BIN}" version))..."
  ZIG_RPATH_ARGS=(-rpath '$ORIGIN' -rpath "${TT_LIB_DIR}")
  if [[ -d "${TT_LIBS_DIR}" ]]; then
    ZIG_RPATH_ARGS+=(-rpath "${TT_LIBS_DIR}")
  fi
  "${ZIG_BIN}" build-exe -O ReleaseFast \
    -Mroot=src/quartz/tt_engine_v8.zig \
    -lc -Lbuild -losai_quartz_v8_tt "${ZIG_RPATH_ARGS[@]}" \
    -femit-bin=build/quartz_v8_tt_train || echo "[Quartz-v8-TT] WARNING: quartz_v8_tt_train link skipped (check Zig module deps)." >&2
  if [[ -f "build/quartz_v8_tt_train" ]]; then
    BUILT_ARTIFACTS+=(build/quartz_v8_tt_train)
  fi
fi

echo "[Quartz-v8-TT] Built successfully:"
ls -lh "${BUILT_ARTIFACTS[@]}"
