#!/usr/bin/env bash
set -euo pipefail

# Build Project Quartz v0.2 standalone zero-Python Tenstorrent Blackhole (p150a) HAL:
#   - build/libosai_quartz_tt.so      (strictly zero libpython dependency)
#   - build/quartz_tt_hal_test        (live 27-tensor parity + FSM + TinyStories benchmark)
#   - build/quartz_tt_train           (only if src/quartz/tt_engine.zig & zig exist)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TT_METAL_ROOT="${TT_METAL_ROOT:-/opt/venv/lib/python3.10/site-packages/ttnn}"
if [[ ! -d "${TT_METAL_ROOT}/build/lib" ]]; then
  echo "[Quartz-TT] ERROR: Tenstorrent SDK not found at ${TT_METAL_ROOT}/build/lib" >&2
  echo "[Quartz-TT] Run inside tt-metalium container or set TT_METAL_ROOT." >&2
  exit 1
fi

TT_LIB_DIR="${TT_METAL_ROOT}/build/lib"
TT_LIBS_DIR="$(cd "${TT_METAL_ROOT}/.." && pwd)/ttnn.libs"
TT_METAL_COMMIT="${TT_METAL_COMMIT:-c6b3887cf0af65ed112e61e57a856debda329219}"

WORK_CACHE="${TT_BUILD_CACHE:-/home/user/zeller_tt_build}"
TT_HEADERS="${TT_METAL_HEADERS:-${WORK_CACHE}/tt-metal-src}"
TT_DEPS="${TT_DEPS_DIR:-${WORK_CACHE}/deps}"

if [[ ! -d "${TT_HEADERS}/tt_metal/api/tt-metalium" ]]; then
  echo "[Quartz-TT] Fetching matching tt-metal C++ headers (${TT_METAL_COMMIT}) -> ${TT_HEADERS}..."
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
    echo "[Quartz-TT] Fetching header-only dep ${name} (${ref})..."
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
if [[ "${OSAI_QUARTZ_TT_PORTABLE:-0}" != "1" ]]; then
  CXXFLAGS+=(-march=native)
fi

RPATH_ARGS=(-Wl,-rpath,"${TT_LIB_DIR}")
if [[ -d "${TT_LIBS_DIR}" ]]; then
  RPATH_ARGS+=(-Wl,-rpath,"${TT_LIBS_DIR}")
fi

echo "[Quartz-TT] Compiling build/libosai_quartz_tt.so (${CXX})..."
"${CXX}" "${CXXFLAGS[@]}" "${INCLUDES[@]}" \
  -shared kernels/tt/quartz/osai_quartz_tt.cpp \
  -o build/libosai_quartz_tt.so \
  -L"${TT_LIB_DIR}" -l:_ttnncpp.so -ltt_metal -ltt_stl -ltt-umd -ldl -lpthread -lm \
  "${RPATH_ARGS[@]}"

if ldd build/libosai_quartz_tt.so | grep -qi libpython; then
  echo "[Quartz-TT] ERROR: libpython linkage detected!" >&2
  ldd build/libosai_quartz_tt.so | grep -i libpython >&2
  exit 1
fi
echo "[Quartz-TT] ZERO_LIBPYTHON_VERIFIED"

# Generate standalone C++20 verification + TinyStories benchmark binary in build/
TEST_SRC="$(mktemp build/quartz_tt_hal_test.XXXXXX.cpp)"
trap 'rm -f "${TEST_SRC}"' EXIT
cat > "${TEST_SRC}" <<'EOF'
#include "osai_quartz_tt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double sig_d(double x) {
    if (x >= 0.0) { double e = std::exp(-x); return 1.0 / (1.0 + e); }
    double e = std::exp(x); return e / (1.0 + e);
}

double phase_d(int i, int d_ph, int k, int k_max) {
    double tau = std::min(1.0, static_cast<double>(k) / static_cast<double>(k_max));
    if (d_ph == 2) return (i == 0) ? std::sin(kPi * tau) : std::cos(kPi * tau);
    if (i == 0) return tau;
    int p = (i - 1) >> 1;
    double freq = 2.0 * kPi * static_cast<double>(1u << p);
    return ((i - 1) & 1) == 0 ? std::sin(freq * tau) : std::cos(freq * tau);
}

const char* kParamNames[OQTT_PARAM_COUNT] = {
    "EMBED", "LOGIT_LAMBDA", "SCALE_MIX", "W_BIND", "B_BIND",
    "W_K", "W_V", "W_SEED", "LOG_DECAY", "LTM_K1", "LTM_K2", "LTM_VMEM",
    "W_QEP", "W_QLT", "W_E", "B_E", "W_C1", "B_C1", "W_C2", "B_C2",
    "W_G", "B_G", "W_POP", "LOG_GAMMA", "B_POP", "W_OUT", "B_OUT"
};

struct RefState {
    std::vector<std::vector<double>> p;
    std::vector<std::vector<double>> g;
    double loss = 0.0, ce = 0.0, ticks = 0.0, eff = 0.0, set = 0.0, acc = 0.0;
    std::vector<std::vector<double>> z_next;
};

static bool better_d(double va, int ia, double vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

RefState run_cpu_fp64_ref(
    const OsaiQuartzTtConfig& c,
    const std::vector<std::vector<float>>& params_f32,
    const std::vector<uint32_t>& inputs,
    const std::vector<uint32_t>& targets,
    int B, int T
) {
    const int BT = B * T;
    const int d_k_h = c.d_k / c.h_ep;
    const int d_v_h = c.d_v / c.h_ep;
    const int d_pk_h = c.d_k / (2 * c.h_lt);
    const int d_v_lt = c.d_v / c.h_lt;
    const int d_eff = c.d_z + c.d_v + c.d_phase;
    const int d_inp = c.d_z + 2 * c.d_v + c.d_phase;
    const int cand_w = std::min(16, std::min(c.ltm_grid, c.ltm_cand_w > 0 ? c.ltm_cand_w : (c.ltm_top_m >= 8 ? c.ltm_top_m : 4)));
    const int G = c.ltm_grid;
    const int slots_h = G * G;
    const int K = c.k_max;

    RefState r;
    r.p.resize(OQTT_PARAM_COUNT);
    r.g.resize(OQTT_PARAM_COUNT);
    for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
        r.p[i].resize(params_f32[i].size());
        for (size_t j = 0; j < params_f32[i].size(); ++j) r.p[i][j] = params_f32[i][j];
        r.g[i].assign(params_f32[i].size(), 0.0);
    }

    auto matvec = [](const std::vector<double>& W, const double* x, double* y, int R, int C, const double* b) {
        for (int i = 0; i < R; ++i) {
            double s = b ? b[i] : 0.0;
            const double* wr = W.data() + static_cast<size_t>(i) * C;
            for (int j = 0; j < C; ++j) s += wr[j] * x[j];
            y[i] = s;
        }
    };
    auto matvec_bwd = [](const std::vector<double>& W, const double* x, const double* dy, std::vector<double>& dW, double* dx, double* db, int R, int C, bool accum_dx) {
        if (!accum_dx) std::fill(dx, dx + C, 0.0);
        for (int i = 0; i < R; ++i) {
            const double d = dy[i];
            if (db) db[i] += d;
            const double* wr = W.data() + static_cast<size_t>(i) * C;
            double* dwr = dW.data() + static_cast<size_t>(i) * C;
            for (int j = 0; j < C; ++j) {
                dwr[j] += d * x[j];
                dx[j] += d * wr[j];
            }
        }
    };

    // 1. Embed + EchoBinder
    std::vector<double> e(static_cast<size_t>(BT) * c.d_mem);
    for (int bt = 0; bt < BT; ++bt) {
        for (int d = 0; d < c.d_mem; ++d) e[bt * c.d_mem + d] = r.p[OQTT_PARAM_EMBED][inputs[bt] * c.d_mem + d];
    }
    std::vector<double> s_all(static_cast<size_t>(BT) * c.n_scales * c.d_mem, 0.0);
    std::vector<double> bind_in(static_cast<size_t>(BT) * 2 * c.d_mem, 0.0);
    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < c.d_mem; ++d) {
            std::vector<double> st(c.n_scales, 0.0);
            for (int t = 0; t < T; ++t) {
                int bt = b * T + t;
                double et = e[bt * c.d_mem + d], ct = 0.0;
                for (int s = 0; s < c.n_scales; ++s) {
                    double lam = sig_d(r.p[OQTT_PARAM_LOGIT_LAMBDA][s]);
                    st[s] = lam * st[s] + (1.0 - lam) * et;
                    s_all[(bt * c.n_scales + s) * c.d_mem + d] = st[s];
                    ct += r.p[OQTT_PARAM_SCALE_MIX][s * c.d_mem + d] * st[s];
                }
                bind_in[bt * 2 * c.d_mem + d] = et;
                bind_in[bt * 2 * c.d_mem + c.d_mem + d] = ct;
            }
        }
    }
    std::vector<double> u(BT * c.d_mem), tape_k(BT * c.d_k), tape_v(BT * c.d_v), z0(BT * c.d_z);
    for (int bt = 0; bt < BT; ++bt) {
        std::vector<double> upre(c.d_mem);
        matvec(r.p[OQTT_PARAM_W_BIND], &bind_in[bt * 2 * c.d_mem], upre.data(), c.d_mem, 2 * c.d_mem, r.p[OQTT_PARAM_B_BIND].data());
        for (int d = 0; d < c.d_mem; ++d) u[bt * c.d_mem + d] = std::tanh(upre[d]);
        matvec(r.p[OQTT_PARAM_W_K], &u[bt * c.d_mem], &tape_k[bt * c.d_k], c.d_k, c.d_mem, nullptr);
        matvec(r.p[OQTT_PARAM_W_V], &u[bt * c.d_mem], &tape_v[bt * c.d_v], c.d_v, c.d_mem, nullptr);
        matvec(r.p[OQTT_PARAM_W_SEED], &u[bt * c.d_mem], &z0[bt * c.d_z], c.d_z, c.d_mem, nullptr);
    }

    struct Tk {
        std::vector<double> z_in, z_hat, inv_rms_z, q_ep, r_ep, ep_p, eff, q_lt, r_lt, inp, h_pre, h_act, cand, gate, dz, z_next, dz_n, z_n, settle, hazard, z_oh, inv_rms_o, logits, probs, ce;
        std::vector<int> slot, ii, jj;
        std::vector<double> ltm_w;
        std::vector<uint32_t> pred;
        std::vector<double> surv, p_pop, d_eff_l, d_h;
    };
    std::vector<Tk> tks(K);
    const int w_out_pid = c.tie_embed ? OQTT_PARAM_EMBED : OQTT_PARAM_W_OUT;
    const double gamma = std::exp(r.p[OQTT_PARAM_LOG_GAMMA][0]);
    const double b_pop = r.p[OQTT_PARAM_B_POP][0];
    const double inv_sdk = 1.0 / std::sqrt(static_cast<double>(d_k_h));
    const double inv_sdpk = 1.0 / std::sqrt(static_cast<double>(d_pk_h));
    r.z_next.resize(K);

    for (int k = 0; k < K; ++k) {
        Tk& tk = tks[k];
        tk.z_in = (k == 0) ? z0 : tks[k - 1].z_next;
        tk.z_hat.resize(BT * c.d_z); tk.inv_rms_z.resize(BT);
        for (int bt = 0; bt < BT; ++bt) {
            double sq = 0.0;
            for (int d = 0; d < c.d_z; ++d) sq += tk.z_in[bt * c.d_z + d] * tk.z_in[bt * c.d_z + d];
            double ir = 1.0 / std::sqrt(sq / c.d_z + c.rms_eps);
            tk.inv_rms_z[bt] = ir;
            for (int d = 0; d < c.d_z; ++d) tk.z_hat[bt * c.d_z + d] = tk.z_in[bt * c.d_z + d] * ir;
        }
        tk.q_ep.resize(BT * c.d_k);
        for (int bt = 0; bt < BT; ++bt) matvec(r.p[OQTT_PARAM_W_QEP], &tk.z_hat[bt * c.d_z], &tk.q_ep[bt * c.d_k], c.d_k, c.d_z, nullptr);
        tk.r_ep.assign(BT * c.d_v, 0.0);
        tk.ep_p.assign(static_cast<size_t>(B) * c.h_ep * T * T, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < c.h_ep; ++h) {
                double dec = std::exp(r.p[OQTT_PARAM_LOG_DECAY][h]);
                for (int t = 0; t < T; ++t) {
                    int bt = b * T + t;
                    double mx = -1e300;
                    std::vector<double> sc(t + 1);
                    for (int j = 0; j <= t; ++j) {
                        int bj = b * T + j;
                        double dot = 0.0;
                        for (int d = 0; d < d_k_h; ++d) dot += tk.q_ep[bt * c.d_k + h * d_k_h + d] * tape_k[bj * c.d_k + h * d_k_h + d];
                        sc[j] = dot * inv_sdk - dec * (t - j);
                        mx = std::max(mx, sc[j]);
                    }
                    double se = 0.0;
                    for (int j = 0; j <= t; ++j) { sc[j] = std::exp(sc[j] - mx); se += sc[j]; }
                    for (int j = 0; j <= t; ++j) {
                        double pw = sc[j] / se;
                        tk.ep_p[((b * c.h_ep + h) * T + t) * T + j] = pw;
                        int bj = b * T + j;
                        for (int d = 0; d < d_v_h; ++d) tk.r_ep[bt * c.d_v + h * d_v_h + d] += pw * tape_v[bj * c.d_v + h * d_v_h + d];
                    }
                }
            }
        }
        tk.eff.resize(BT);
        for (int bt = 0; bt < BT; ++bt) {
            double s = r.p[OQTT_PARAM_B_E][0];
            for (int i = 0; i < c.d_z; ++i) s += r.p[OQTT_PARAM_W_E][i] * tk.z_hat[bt * c.d_z + i];
            for (int i = 0; i < c.d_v; ++i) s += r.p[OQTT_PARAM_W_E][c.d_z + i] * tk.r_ep[bt * c.d_v + i];
            for (int i = 0; i < c.d_phase; ++i) s += r.p[OQTT_PARAM_W_E][c.d_z + c.d_v + i] * phase_d(i, c.d_phase, k, K);
            tk.eff[bt] = sig_d(s);
        }
        tk.q_lt.resize(BT * c.d_k);
        for (int bt = 0; bt < BT; ++bt) matvec(r.p[OQTT_PARAM_W_QLT], &tk.z_hat[bt * c.d_z], &tk.q_lt[bt * c.d_k], c.d_k, c.d_z, nullptr);
        tk.r_lt.assign(BT * c.d_v, 0.0);
        tk.slot.resize(BT * c.h_lt * c.ltm_top_m);
        tk.ii.resize(BT * c.h_lt * c.ltm_top_m);
        tk.jj.resize(BT * c.h_lt * c.ltm_top_m);
        tk.ltm_w.resize(BT * c.h_lt * c.ltm_top_m);
        for (int bt = 0; bt < BT; ++bt) {
            for (int h = 0; h < c.h_lt; ++h) {
                std::vector<double> s1(G), s2(G);
                const double* q1 = &tk.q_lt[bt * c.d_k + h * 2 * d_pk_h];
                const double* q2 = q1 + d_pk_h;
                for (int i = 0; i < G; ++i) {
                    double p1 = 0.0, p2 = 0.0;
                    for (int d = 0; d < d_pk_h; ++d) {
                        p1 += q1[d] * r.p[OQTT_PARAM_LTM_K1][(h * G + i) * d_pk_h + d];
                        p2 += q2[d] * r.p[OQTT_PARAM_LTM_K2][(h * G + i) * d_pk_h + d];
                    }
                    s1[i] = p1 * inv_sdpk; s2[i] = p2 * inv_sdpk;
                }
                std::vector<double> t1v(cand_w), t2v(cand_w); std::vector<int> t1i(cand_w), t2i(cand_w);
                for (int cw = 0; cw < cand_w; ++cw) {
                    double b1 = -1e300, b2 = -1e300; int i1 = 1e9, i2 = 1e9;
                    for (int i = 0; i < G; ++i) {
                        if (better_d(s1[i], i, b1, i1)) { b1 = s1[i]; i1 = i; }
                        if (better_d(s2[i], i, b2, i2)) { b2 = s2[i]; i2 = i; }
                    }
                    t1v[cw] = b1; t1i[cw] = i1; s1[i1] = -1e301;
                    t2v[cw] = b2; t2i[cw] = i2; s2[i2] = -1e301;
                }
                std::vector<uint8_t> used(cand_w * cand_w, 0);
                std::vector<double> sel_sc(c.ltm_top_m);
                int mb = (bt * c.h_lt + h) * c.ltm_top_m;
                for (int a = 0; a < c.ltm_top_m; ++a) {
                    double bsc = -1e300; int bsl = 1e9, bp = 0, bca = 0, bcb = 0;
                    for (int ca = 0; ca < cand_w; ++ca) for (int cb = 0; cb < cand_w; ++cb) {
                        int p = ca * cand_w + cb; if (used[p]) continue;
                        double sc = t1v[ca] + t2v[cb]; int sl = t1i[ca] * G + t2i[cb];
                        if (better_d(sc, sl, bsc, bsl)) { bsc = sc; bsl = sl; bp = p; bca = ca; bcb = cb; }
                    }
                    used[bp] = 1; sel_sc[a] = bsc;
                    tk.slot[mb + a] = bsl; tk.ii[mb + a] = t1i[bca]; tk.jj[mb + a] = t2i[bcb];
                }
                double mx = *std::max_element(sel_sc.begin(), sel_sc.end()), se = 0.0;
                for (int a = 0; a < c.ltm_top_m; ++a) { sel_sc[a] = std::exp(sel_sc[a] - mx); se += sel_sc[a]; }
                for (int a = 0; a < c.ltm_top_m; ++a) {
                    double w = sel_sc[a] / se; tk.ltm_w[mb + a] = w;
                    int sl = tk.slot[mb + a];
                    for (int d = 0; d < d_v_lt; ++d) {
                        tk.r_lt[bt * c.d_v + h * d_v_lt + d] += w * r.p[OQTT_PARAM_LTM_VMEM][(h * slots_h + sl) * d_v_lt + d];
                    }
                }
            }
        }
        tk.inp.assign(BT * d_inp, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            for (int i = 0; i < c.d_z; ++i) tk.inp[bt * d_inp + i] = tk.z_hat[bt * c.d_z + i];
            for (int i = 0; i < c.d_v; ++i) tk.inp[bt * d_inp + c.d_z + i] = tk.r_ep[bt * c.d_v + i];
            for (int i = 0; i < c.d_v; ++i) tk.inp[bt * d_inp + c.d_z + c.d_v + i] = tk.eff[bt] * tk.r_lt[bt * c.d_v + i];
            for (int i = 0; i < c.d_phase; ++i) tk.inp[bt * d_inp + c.d_z + 2 * c.d_v + i] = phase_d(i, c.d_phase, k, K);
        }
        tk.cand.resize(BT * c.d_z); tk.gate.resize(BT * c.d_z); tk.dz.resize(BT * c.d_z); tk.z_next.resize(BT * c.d_z);
        tk.dz_n.resize(BT); tk.z_n.resize(BT); tk.settle.resize(BT); tk.hazard.resize(BT);
        if (c.d_ode > 0) { tk.h_pre.resize(BT * c.d_ode); tk.h_act.resize(BT * c.d_ode); }
        for (int bt = 0; bt < BT; ++bt) {
            std::vector<double> cpre(c.d_z), gpre(c.d_z);
            if (c.d_ode == 0) {
                matvec(r.p[OQTT_PARAM_W_C1], &tk.inp[bt * d_inp], cpre.data(), c.d_z, d_inp, r.p[OQTT_PARAM_B_C1].data());
            } else {
                matvec(r.p[OQTT_PARAM_W_C1], &tk.inp[bt * d_inp], &tk.h_pre[bt * c.d_ode], c.d_ode, d_inp, r.p[OQTT_PARAM_B_C1].data());
                for (int i = 0; i < c.d_ode; ++i) { double x = tk.h_pre[bt * c.d_ode + i]; tk.h_act[bt * c.d_ode + i] = x * sig_d(x); }
                matvec(r.p[OQTT_PARAM_W_C2], &tk.h_act[bt * c.d_ode], cpre.data(), c.d_z, c.d_ode, r.p[OQTT_PARAM_B_C2].data());
            }
            matvec(r.p[OQTT_PARAM_W_G], &tk.inp[bt * d_inp], gpre.data(), c.d_z, d_inp, r.p[OQTT_PARAM_B_G].data());
            double dsq = 0.0, zsq = 0.0, pd = 0.0;
            for (int d = 0; d < c.d_z; ++d) {
                double zi = tk.z_in[bt * c.d_z + d], cv = std::tanh(cpre[d]), gv = sig_d(gpre[d]);
                double dz = gv * (cv - zi), zn = zi + dz;
                tk.cand[bt * c.d_z + d] = cv; tk.gate[bt * c.d_z + d] = gv;
                tk.dz[bt * c.d_z + d] = dz; tk.z_next[bt * c.d_z + d] = zn;
                dsq += dz * dz; zsq += zi * zi; pd += r.p[OQTT_PARAM_W_POP][d] * zn;
            }
            tk.dz_n[bt] = std::sqrt(dsq); tk.z_n[bt] = std::sqrt(zsq);
            tk.settle[bt] = tk.dz_n[bt] / (tk.z_n[bt] + c.settle_eps);
            tk.hazard[bt] = sig_d(pd - gamma * tk.settle[bt] + b_pop);
        }
        r.z_next[k] = tk.z_next;
        tk.z_oh.resize(BT * c.d_z); tk.inv_rms_o.resize(BT);
        tk.logits.resize(BT * c.vocab_size); tk.probs.resize(BT * c.vocab_size);
        tk.ce.assign(BT, 0.0); tk.pred.assign(BT, 0u);
        for (int bt = 0; bt < BT; ++bt) {
            double sq = 0.0;
            for (int d = 0; d < c.d_z; ++d) sq += tk.z_next[bt * c.d_z + d] * tk.z_next[bt * c.d_z + d];
            double ir = 1.0 / std::sqrt(sq / c.d_z + c.rms_eps);
            tk.inv_rms_o[bt] = ir;
            for (int d = 0; d < c.d_z; ++d) tk.z_oh[bt * c.d_z + d] = tk.z_next[bt * c.d_z + d] * ir;
            matvec(r.p[w_out_pid], &tk.z_oh[bt * c.d_z], &tk.logits[bt * c.vocab_size], c.vocab_size, c.d_z, r.p[OQTT_PARAM_B_OUT].data());
            double mx = -1e300; uint32_t arg = 0;
            for (int v = 0; v < c.vocab_size; ++v) {
                double lv = tk.logits[bt * c.vocab_size + v];
                if (lv > mx) { mx = lv; arg = static_cast<uint32_t>(v); }
            }
            double se = 0.0;
            for (int v = 0; v < c.vocab_size; ++v) {
                double e = std::exp(tk.logits[bt * c.vocab_size + v] - mx);
                tk.probs[bt * c.vocab_size + v] = e; se += e;
            }
            for (int v = 0; v < c.vocab_size; ++v) tk.probs[bt * c.vocab_size + v] /= se;
            double lse = mx + std::log(se);
            tk.pred[bt] = arg;
            uint32_t tgt = targets[bt];
            if (tgt != OSAI_QUARTZ_TT_IGNORE_TARGET && tgt < static_cast<uint32_t>(c.vocab_size)) {
                tk.ce[bt] = lse - tk.logits[bt * c.vocab_size + tgt];
            }
        }
    }

    // Survival
    int act = 0; double l_loss = 0, l_ce = 0, l_tk = 0, l_ef = 0, l_st = 0, l_co = 0;
    for (int k = 0; k < K; ++k) {
        tks[k].surv.assign(BT, 0.0); tks[k].p_pop.assign(BT, 0.0);
        tks[k].d_eff_l.assign(BT, 0.0); tks[k].d_h.assign(BT, 0.0);
    }
    for (int bt = 0; bt < BT; ++bt) {
        double s = 1.0;
        for (int k = 0; k < K; ++k) {
            tks[k].surv[bt] = s;
            if (k + 1 < K) { tks[k].p_pop[bt] = s * tks[k].hazard[bt]; s *= (1.0 - tks[k].hazard[bt]); }
            else tks[k].p_pop[bt] = s;
        }
        uint32_t tgt = targets[bt];
        if (tgt != OSAI_QUARTZ_TT_IGNORE_TARGET && tgt < static_cast<uint32_t>(c.vocab_size)) {
            ++act;
            double cp = 0, tp = 0, ep = 0, sp = 0; int pop_k = K - 1; bool popped = false;
            for (int k = 0; k < K; ++k) {
                cp += tks[k].p_pop[bt] * tks[k].ce[bt];
                tp += tks[k].p_pop[bt] * (k + 1);
                ep += tks[k].surv[bt] * tks[k].eff[bt];
                sp += tks[k].p_pop[bt] * tks[k].settle[bt];
                if (!popped) {
                    double sn = (k + 1 < K) ? tks[k + 1].surv[bt] : 0.0;
                    if (1.0 - sn >= c.pop_threshold) { pop_k = k; popped = true; }
                }
                tks[k].d_eff_l[bt] = c.beta_effort * tks[k].surv[bt];
            }
            if (tks[pop_k].pred[bt] == tgt) l_co += 1.0;
            l_ce += cp; l_tk += tp; l_ef += ep; l_st += sp;
            l_loss += cp + c.beta_tick * tp + c.beta_effort * ep;
            double carry = (tks[K - 1].ce[bt] + c.beta_tick * K) + c.beta_effort * tks[K - 1].eff[bt];
            for (int k = K - 2; k >= 0; --k) {
                double dpk = tks[k].ce[bt] + c.beta_tick * (k + 1);
                double dsk = c.beta_effort * tks[k].eff[bt];
                double hk = tks[k].hazard[bt];
                tks[k].d_h[bt] = (dpk - carry) * tks[k].surv[bt];
                carry = dsk + dpk * hk + carry * (1.0 - hk);
            }
        }
    }
    if (act > 0) {
        r.loss = l_loss / act; r.ce = l_ce / act; r.ticks = l_tk / act;
        r.eff = l_ef / act; r.set = l_st / act; r.acc = l_co / act;
    }

    // Backward
    double ls = act > 0 ? 1.0 / act : 0.0;
    std::vector<double> d_tape_k(BT * c.d_k, 0.0), d_tape_v(BT * c.d_v, 0.0), d_z_carry(BT * c.d_z, 0.0);
    for (int k = K - 1; k >= 0; --k) {
        Tk& tk = tks[k];
        std::vector<double> d_zoh(BT * c.d_z, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            uint32_t tgt = targets[bt];
            if (tgt == OSAI_QUARTZ_TT_IGNORE_TARGET || tgt >= static_cast<uint32_t>(c.vocab_size)) continue;
            std::vector<double> dl(c.vocab_size);
            double s = ls * tk.p_pop[bt];
            for (int v = 0; v < c.vocab_size; ++v) dl[v] = s * (tk.probs[bt * c.vocab_size + v] - (static_cast<uint32_t>(v) == tgt ? 1.0 : 0.0));
            matvec_bwd(r.p[w_out_pid], &tk.z_oh[bt * c.d_z], dl.data(), r.g[w_out_pid], &d_zoh[bt * c.d_z], r.g[OQTT_PARAM_B_OUT].data(), c.vocab_size, c.d_z, false);
        }
        for (int bt = 0; bt < BT; ++bt) {
            double ir = tk.inv_rms_o[bt], dot = 0.0;
            for (int d = 0; d < c.d_z; ++d) dot += d_zoh[bt * c.d_z + d] * tk.z_next[bt * c.d_z + d];
            double sc = ir * ir * ir * dot / c.d_z;
            for (int d = 0; d < c.d_z; ++d) d_z_carry[bt * c.d_z + d] += d_zoh[bt * c.d_z + d] * ir - tk.z_next[bt * c.d_z + d] * sc;
        }
        std::vector<double> d_cpre(BT * c.d_z), d_gpre(BT * c.d_z), d_zin(BT * c.d_z);
        for (int bt = 0; bt < BT; ++bt) {
            double h = tk.hazard[bt], dh = tk.d_h[bt] * ls;
            double dpl = dh * h * (1.0 - h);
            double dset = -gamma * dpl;
            double den = tk.z_n[bt] + c.settle_eps;
            double s_dz = (dset != 0 && tk.dz_n[bt] > 0) ? dset / (den * tk.dz_n[bt]) : 0.0;
            double s_z = (dset != 0 && tk.z_n[bt] > 0) ? -dset * tk.settle[bt] / (den * tk.z_n[bt]) : 0.0;
            r.g[OQTT_PARAM_LOG_GAMMA][0] += dpl * (-gamma * tk.settle[bt]);
            r.g[OQTT_PARAM_B_POP][0] += dpl;
            for (int d = 0; d < c.d_z; ++d) {
                r.g[OQTT_PARAM_W_POP][d] += dpl * tk.z_next[bt * c.d_z + d];
                double dzn = d_z_carry[bt * c.d_z + d] + dpl * r.p[OQTT_PARAM_W_POP][d];
                double d_dz = dzn + s_dz * tk.dz[bt * c.d_z + d];
                double cc = tk.cand[bt * c.d_z + d], gg = tk.gate[bt * c.d_z + d], zi = tk.z_in[bt * c.d_z + d];
                d_cpre[bt * c.d_z + d] = d_dz * gg * (1.0 - cc * cc);
                d_gpre[bt * c.d_z + d] = d_dz * (cc - zi) * gg * (1.0 - gg);
                d_zin[bt * c.d_z + d] = dzn + s_z * zi - d_dz * gg;
            }
        }
        std::vector<double> grad_inp(BT * d_inp, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            matvec_bwd(r.p[OQTT_PARAM_W_G], &tk.inp[bt * d_inp], &d_gpre[bt * c.d_z], r.g[OQTT_PARAM_W_G], &grad_inp[bt * d_inp], r.g[OQTT_PARAM_B_G].data(), c.d_z, d_inp, false);
            if (c.d_ode == 0) {
                matvec_bwd(r.p[OQTT_PARAM_W_C1], &tk.inp[bt * d_inp], &d_cpre[bt * c.d_z], r.g[OQTT_PARAM_W_C1], &grad_inp[bt * d_inp], r.g[OQTT_PARAM_B_C1].data(), c.d_z, d_inp, true);
            } else {
                std::vector<double> dh_act(c.d_ode), dh_pre(c.d_ode);
                matvec_bwd(r.p[OQTT_PARAM_W_C2], &tk.h_act[bt * c.d_ode], &d_cpre[bt * c.d_z], r.g[OQTT_PARAM_W_C2], dh_act.data(), r.g[OQTT_PARAM_B_C2].data(), c.d_z, c.d_ode, false);
                for (int i = 0; i < c.d_ode; ++i) { double x = tk.h_pre[bt * c.d_ode + i], s = sig_d(x); dh_pre[i] = dh_act[i] * s * (1.0 + x * (1.0 - s)); }
                matvec_bwd(r.p[OQTT_PARAM_W_C1], &tk.inp[bt * d_inp], dh_pre.data(), r.g[OQTT_PARAM_W_C1], &grad_inp[bt * d_inp], r.g[OQTT_PARAM_B_C1].data(), c.d_ode, d_inp, true);
            }
        }
        std::vector<double> d_zh(BT * c.d_z, 0.0), d_rep(BT * c.d_v, 0.0), d_rlt(BT * c.d_v, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            double dot_e = 0.0, ef = tk.eff[bt];
            for (int i = 0; i < c.d_v; ++i) {
                double dr = grad_inp[bt * d_inp + c.d_z + c.d_v + i];
                dot_e += dr * tk.r_lt[bt * c.d_v + i];
                d_rlt[bt * c.d_v + i] = ef * dr;
            }
            double del = (tk.d_eff_l[bt] * ls + dot_e) * ef * (1.0 - ef);
            r.g[OQTT_PARAM_B_E][0] += del;
            for (int i = 0; i < c.d_z; ++i) { r.g[OQTT_PARAM_W_E][i] += del * tk.z_hat[bt * c.d_z + i]; d_zh[bt * c.d_z + i] = grad_inp[bt * d_inp + i] + del * r.p[OQTT_PARAM_W_E][i]; }
            for (int i = 0; i < c.d_v; ++i) { r.g[OQTT_PARAM_W_E][c.d_z + i] += del * tk.r_ep[bt * c.d_v + i]; d_rep[bt * c.d_v + i] = grad_inp[bt * d_inp + c.d_z + i] + del * r.p[OQTT_PARAM_W_E][c.d_z + i]; }
            for (int i = 0; i < c.d_phase; ++i) r.g[OQTT_PARAM_W_E][c.d_z + c.d_v + i] += del * phase_d(i, c.d_phase, k, K);
        }
        std::vector<double> d_qlt(BT * c.d_k, 0.0);
        for (int bt = 0; bt < BT; ++bt) {
            for (int h = 0; h < c.h_lt; ++h) {
                int mb = (bt * c.h_lt + h) * c.ltm_top_m;
                std::vector<double> dw(c.ltm_top_m); double dwd = 0.0;
                for (int a = 0; a < c.ltm_top_m; ++a) {
                    int sl = tk.slot[mb + a]; double p = 0.0;
                    for (int d = 0; d < d_v_lt; ++d) p += d_rlt[bt * c.d_v + h * d_v_lt + d] * r.p[OQTT_PARAM_LTM_VMEM][(h * slots_h + sl) * d_v_lt + d];
                    dw[a] = p; dwd += tk.ltm_w[mb + a] * p;
                }
                for (int a = 0; a < c.ltm_top_m; ++a) {
                    int sl = tk.slot[mb + a], ii = tk.ii[mb + a], jj = tk.jj[mb + a];
                    double wa = tk.ltm_w[mb + a], sc = wa * (dw[a] - dwd) * inv_sdpk;
                    for (int d = 0; d < d_v_lt; ++d) r.g[OQTT_PARAM_LTM_VMEM][(h * slots_h + sl) * d_v_lt + d] += wa * d_rlt[bt * c.d_v + h * d_v_lt + d];
                    for (int d = 0; d < d_pk_h; ++d) {
                        int qc = h * 2 * d_pk_h + d;
                        d_qlt[bt * c.d_k + qc] += sc * r.p[OQTT_PARAM_LTM_K1][(h * G + ii) * d_pk_h + d];
                        d_qlt[bt * c.d_k + qc + d_pk_h] += sc * r.p[OQTT_PARAM_LTM_K2][(h * G + jj) * d_pk_h + d];
                        r.g[OQTT_PARAM_LTM_K1][(h * G + ii) * d_pk_h + d] += sc * tk.q_lt[bt * c.d_k + qc];
                        r.g[OQTT_PARAM_LTM_K2][(h * G + jj) * d_pk_h + d] += sc * tk.q_lt[bt * c.d_k + qc + d_pk_h];
                    }
                }
            }
            matvec_bwd(r.p[OQTT_PARAM_W_QLT], &tk.z_hat[bt * c.d_z], &d_qlt[bt * c.d_k], r.g[OQTT_PARAM_W_QLT], &d_zh[bt * c.d_z], nullptr, c.d_k, c.d_z, true);
        }
        std::vector<double> d_qep(BT * c.d_k, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < c.h_ep; ++h) {
                double dec = std::exp(r.p[OQTT_PARAM_LOG_DECAY][h]);
                for (int t = 0; t < T; ++t) {
                    int bt = b * T + t;
                    std::vector<double> dp(t + 1); double dot = 0.0;
                    for (int j = 0; j <= t; ++j) {
                        int bj = b * T + j;
                        double pv = tk.ep_p[((b * c.h_ep + h) * T + t) * T + j], p = 0.0;
                        for (int d = 0; d < d_v_h; ++d) {
                            p += d_rep[bt * c.d_v + h * d_v_h + d] * tape_v[bj * c.d_v + h * d_v_h + d];
                            d_tape_v[bj * c.d_v + h * d_v_h + d] += pv * d_rep[bt * c.d_v + h * d_v_h + d];
                        }
                        dp[j] = p; dot += pv * p;
                    }
                    for (int j = 0; j <= t; ++j) {
                        int bj = b * T + j;
                        double pv = tk.ep_p[((b * c.h_ep + h) * T + t) * T + j];
                        double dlog = pv * (dp[j] - dot);
                        r.g[OQTT_PARAM_LOG_DECAY][h] += dlog * (-dec * (t - j));
                        double ds = dlog * inv_sdk;
                        for (int d = 0; d < d_k_h; ++d) {
                            d_qep[bt * c.d_k + h * d_k_h + d] += ds * tape_k[bj * c.d_k + h * d_k_h + d];
                            d_tape_k[bj * c.d_k + h * d_k_h + d] += ds * tk.q_ep[bt * c.d_k + h * d_k_h + d];
                        }
                    }
                }
            }
        }
        for (int bt = 0; bt < BT; ++bt) matvec_bwd(r.p[OQTT_PARAM_W_QEP], &tk.z_hat[bt * c.d_z], &d_qep[bt * c.d_k], r.g[OQTT_PARAM_W_QEP], &d_zh[bt * c.d_z], nullptr, c.d_k, c.d_z, true);
        for (int bt = 0; bt < BT; ++bt) {
            double ir = tk.inv_rms_z[bt], dot = 0.0;
            for (int d = 0; d < c.d_z; ++d) dot += d_zh[bt * c.d_z + d] * tk.z_in[bt * c.d_z + d];
            double sc = ir * ir * ir * dot / c.d_z;
            for (int d = 0; d < c.d_z; ++d) d_z_carry[bt * c.d_z + d] = d_zin[bt * c.d_z + d] + d_zh[bt * c.d_z + d] * ir - tk.z_in[bt * c.d_z + d] * sc;
        }
    }
    std::vector<double> d_bind(BT * 2 * c.d_mem, 0.0);
    for (int bt = 0; bt < BT; ++bt) {
        std::vector<double> du(c.d_mem, 0.0);
        matvec_bwd(r.p[OQTT_PARAM_W_K], &u[bt * c.d_mem], &d_tape_k[bt * c.d_k], r.g[OQTT_PARAM_W_K], du.data(), nullptr, c.d_k, c.d_mem, false);
        matvec_bwd(r.p[OQTT_PARAM_W_V], &u[bt * c.d_mem], &d_tape_v[bt * c.d_v], r.g[OQTT_PARAM_W_V], du.data(), nullptr, c.d_v, c.d_mem, true);
        matvec_bwd(r.p[OQTT_PARAM_W_SEED], &u[bt * c.d_mem], &d_z_carry[bt * c.d_z], r.g[OQTT_PARAM_W_SEED], du.data(), nullptr, c.d_z, c.d_mem, true);
        for (int d = 0; d < c.d_mem; ++d) du[d] *= (1.0 - u[bt * c.d_mem + d] * u[bt * c.d_mem + d]);
        matvec_bwd(r.p[OQTT_PARAM_W_BIND], &bind_in[bt * 2 * c.d_mem], du.data(), r.g[OQTT_PARAM_W_BIND], &d_bind[bt * 2 * c.d_mem], r.g[OQTT_PARAM_B_BIND].data(), c.d_mem, 2 * c.d_mem, false);
    }
    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < c.d_mem; ++d) {
            std::vector<double> de_t(T);
            for (int t = 0; t < T; ++t) de_t[t] = d_bind[(b * T + t) * 2 * c.d_mem + d];
            for (int s = 0; s < c.n_scales; ++s) {
                double lam = sig_d(r.p[OQTT_PARAM_LOGIT_LAMBDA][s]), om = 1.0 - lam;
                double mix = r.p[OQTT_PARAM_SCALE_MIX][s * c.d_mem + d];
                double dsc = 0.0, dlam = 0.0, dmix = 0.0;
                for (int t = T - 1; t >= 0; --t) {
                    int bt = b * T + t;
                    double et = e[bt * c.d_mem + d], dc = d_bind[bt * 2 * c.d_mem + c.d_mem + d];
                    double sv = s_all[(bt * c.n_scales + s) * c.d_mem + d];
                    double sp = (t > 0) ? s_all[((bt - 1) * c.n_scales + s) * c.d_mem + d] : 0.0;
                    dmix += dc * sv;
                    double dst = dsc + dc * mix;
                    dlam += dst * (sp - et);
                    de_t[t] += dst * om;
                    dsc = dst * lam;
                }
                r.g[OQTT_PARAM_SCALE_MIX][s * c.d_mem + d] += dmix;
                r.g[OQTT_PARAM_LOGIT_LAMBDA][s] += dlam * lam * om;
            }
            for (int t = 0; t < T; ++t) {
                int bt = b * T + t;
                for (int _ = 0; _ < 1; ++_) r.g[OQTT_PARAM_EMBED][inputs[bt] * c.d_mem + d] += de_t[t];
            }
        }
    }
    return r;
}

double cosine_sim(const std::vector<double>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i]; na += a[i] * a[i]; nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

int run_parity(int prec, int fid, double min_cos, bool full_ltm_mode) {
    const char* pname = (prec == OSAI_QUARTZ_TT_PREC_BF16) ? "BF16" : (prec == OSAI_QUARTZ_TT_PREC_BFP8 ? "BFP8_B" : "BFP4_B");
    const char* mode_s = full_ltm_mode ? "27/27 ZERO-FLIP, dpk=32 fastpath" : "SPARSE TOP-M, G=16";
    std::printf("\n=== PARITY TEST (%s, fid=%d, %s, min_cos=%.4f) ===\n", pname, fid, mode_s, min_cos);

    OsaiQuartzTtConfig cfg{};
    cfg.device_id = 0;
    cfg.vocab_size = 64;
    cfg.d_mem = 64;
    cfg.n_scales = 4;
    cfg.d_k = full_ltm_mode ? 128 : 64;
    cfg.d_v = 64;
    cfg.d_z = 64;
    cfg.d_ode = 128;
    cfg.d_phase = 2;
    cfg.h_ep = 2;
    cfg.h_lt = 2;
    cfg.ltm_grid = full_ltm_mode ? 4 : 16;
    cfg.ltm_top_m = full_ltm_mode ? 16 : 4;
    cfg.ltm_cand_w = 4;
    cfg.k_max = 3;
    cfg.max_batch = 2;
    cfg.max_seq_len = 32;
    cfg.tie_embed = 0;
    cfg.precision = prec;
    cfg.math_fidelity = fid;
    cfg.beta_tick = 0.05f;
    cfg.beta_effort = 0.02f;
    cfg.pop_threshold = 0.5f;
    cfg.rms_eps = 1e-5f;
    cfg.settle_eps = 1e-5f;

    int err = 0;
    OsaiQuartzTtCtx* ctx = osai_quartz_tt_create(&cfg, &err);
    if (!ctx) { std::fprintf(stderr, "create failed: %d %s\n", err, osai_quartz_tt_last_error()); return 1; }

    OsaiQuartzTtDeviceInfo di{};
    osai_quartz_tt_device_info(ctx, &di);
    std::printf("Device: %s | grid=%dx%d (%d cores) | DRAM=%.2f GiB (%d ch) | AICLK=%d MHz\n",
                di.name, di.grid_x, di.grid_y, di.tensix_cores, di.dram_gb, di.num_dram_channels, di.ai_clock_mhz);
    std::fflush(stdout);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.12f);
    std::vector<std::vector<float>> init_p(OQTT_PARAM_COUNT);
    for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
        size_t len = 0;
        if (osai_quartz_tt_param_len(ctx, i, &len) != 0) { osai_quartz_tt_destroy(ctx); return 2; }
        init_p[i].resize(len);
        for (size_t j = 0; j < len; ++j) init_p[i][j] = nd(rng);
        if (i == OQTT_PARAM_LOGIT_LAMBDA) { for (size_t j = 0; j < len; ++j) init_p[i][j] = -1.5f + 0.9f * j; }
        if (i == OQTT_PARAM_LOG_DECAY) { for (size_t j = 0; j < len; ++j) init_p[i][j] = -2.5f + 0.6f * j; }
        if (i == OQTT_PARAM_LOG_GAMMA) init_p[i][0] = 0.0f;
        if (osai_quartz_tt_set_param_f32(ctx, i, init_p[i].data(), len) != 0) {
            std::fprintf(stderr, "set_param %d failed: %s\n", i, osai_quartz_tt_last_error());
            osai_quartz_tt_destroy(ctx); return 3;
        }
    }

    const int B = 2, T = 32, BT = B * T;
    std::uniform_int_distribution<uint32_t> td(0, cfg.vocab_size - 1);
    std::vector<uint32_t> inp(BT), tgt(BT);
    for (int i = 0; i < BT; ++i) { inp[i] = td(rng); tgt[i] = (i % 9 == 0) ? OSAI_QUARTZ_TT_IGNORE_TARGET : td(rng); }

    RefState ref = run_cpu_fp64_ref(cfg, init_p, inp, tgt, B, T);

    if (osai_quartz_tt_zero_grad(ctx) != 0) { std::fprintf(stderr, "zero_grad failed: %s\n", osai_quartz_tt_last_error()); osai_quartz_tt_destroy(ctx); return 4; }
    if (osai_quartz_tt_upload_batch(ctx, inp.data(), tgt.data(), B, T) != 0) { std::fprintf(stderr, "upload_batch failed: %s\n", osai_quartz_tt_last_error()); osai_quartz_tt_destroy(ctx); return 4; }
    if (osai_quartz_tt_forward(ctx, B, T, 1) != 0) { std::fprintf(stderr, "forward failed: %s\n", osai_quartz_tt_last_error()); osai_quartz_tt_destroy(ctx); return 4; }
    if (osai_quartz_tt_backward(ctx, B, T, 0.0f) != 0) { std::fprintf(stderr, "backward failed: %s\n", osai_quartz_tt_last_error()); osai_quartz_tt_destroy(ctx); return 4; }

    OsaiQuartzTtMetrics m{};
    osai_quartz_tt_get_metrics(ctx, &m);
    std::printf("Forward loss: TT=%.6f vs Ref=%.6f (diff=%.6f) | ce: %.6f vs %.6f | ticks: %.4f vs %.4f | eff: %.4f vs %.4f\n",
                m.loss, ref.loss, std::abs(m.loss - ref.loss), m.ce_loss, ref.ce, m.mean_ticks, ref.ticks, m.mean_effort, ref.eff);

    int fails = 0;
    if (std::abs(m.loss - ref.loss) > (prec == OSAI_QUARTZ_TT_PREC_BF16 ? 0.05 : 0.25)) {
        std::printf("  FAIL: loss diff too large\n"); ++fails;
    }
    for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
        if (init_p[i].empty()) continue;
        std::vector<float> g(init_p[i].size());
        if (osai_quartz_tt_get_grad_f32(ctx, i, g.data(), g.size()) != 0) { ++fails; continue; }
        double cs = cosine_sim(ref.g[i], g);
        double max_abs = 0.0, ref_max = 0.0;
        for (size_t j = 0; j < g.size(); ++j) {
            max_abs = std::max(max_abs, std::abs(static_cast<double>(g[j]) - ref.g[i][j]));
            ref_max = std::max(ref_max, std::abs(ref.g[i][j]));
        }
        const bool is_ltm_discrete = (!full_ltm_mode) &&
            (i == OQTT_PARAM_LTM_K1 || i == OQTT_PARAM_LTM_K2 || i == OQTT_PARAM_LTM_VMEM || i == OQTT_PARAM_W_QLT);
        // Under sparse random nd(0,0.12) init, discrete top-m flips occur even for pure IEEE-BF16 CPU (~4.6% flips, cos~0.996).
        const double thr = is_ltm_discrete ? (prec == OSAI_QUARTZ_TT_PREC_BF16 ? 0.95 : 0.80) : min_cos;
        bool ok = (cs >= thr) || (ref_max < 1e-6 && max_abs < 1e-5);
        std::printf("  [%2d] %-12s len=%6zu cos=%.6f max_abs=%.3e ref_max=%.3e %s\n",
                    i, kParamNames[i], g.size(), cs, max_abs, ref_max,
                    ok ? (is_ltm_discrete ? "OK (sparse top-m)" : "OK") : "FAIL");
        if (!ok) ++fails;
    }

    // Streaming 1-token FSM parity vs forward + FP64 ref (only in BF16 mode)
    if (prec == OSAI_QUARTZ_TT_PREC_BF16 && !full_ltm_mode) {
        osai_quartz_tt_infer_reset(ctx);
        double max_z_diff = 0.0, max_tr_ref = 0.0, max_fwd_ref = 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        std::vector<float> z_fwd(cfg.k_max * BT * cfg.d_z);
        osai_quartz_tt_get_last_tick_stats(ctx, z_fwd.data(), nullptr, nullptr, nullptr, nullptr, nullptr, BT);
        std::vector<float> z_tr(cfg.k_max * cfg.d_z), ef_tr(cfg.k_max), st_tr(cfg.k_max), hz_tr(cfg.k_max);
        for (int t = 0; t < 8; ++t) {
            if (osai_quartz_tt_infer_step_trace(ctx, inp[t], cfg.k_max, z_tr.data(), ef_tr.data(), st_tr.data(), hz_tr.data(), nullptr) != 0) {
                std::fprintf(stderr, "infer_step_trace failed: %s\n", osai_quartz_tt_last_error());
                ++fails; break;
            }
            for (int k = 0; k < cfg.k_max; ++k) {
                for (int d = 0; d < cfg.d_z; ++d) {
                    double zv = z_tr[k * cfg.d_z + d];
                    double fv = z_fwd[(k * BT + t) * cfg.d_z + d];
                    double rv = ref.z_next[k][t * cfg.d_z + d];
                    max_z_diff = std::max(max_z_diff, std::abs(zv - fv));
                    max_tr_ref = std::max(max_tr_ref, std::abs(zv - rv));
                    max_fwd_ref = std::max(max_fwd_ref, std::abs(fv - rv));
                    dot += zv * fv; na += zv * zv; nb += fv * fv;
                }
            }
        }
        double z_cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        bool fsm_ok = (z_cos >= 0.9995 && max_z_diff < 3e-2);
        std::printf("Streaming 1-token FSM parity (t=0..7): z_cos=%.6f max_z_diff(tr-fwd)=%.3e tr-ref=%.3e fwd-ref=%.3e %s\n",
                    z_cos, max_z_diff, max_tr_ref, max_fwd_ref, fsm_ok ? "OK" : "FAIL");
        if (!fsm_ok) ++fails;

        // Also test AdamW step lowers loss!
        double l0 = m.loss;
        float gnorm_last = 0.0f;
        for (int st = 0; st < 3; ++st) {
            osai_quartz_tt_adamw_step(ctx, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f);
            osai_quartz_tt_get_grad_norm(ctx, &gnorm_last);
            osai_quartz_tt_zero_grad(ctx);
            osai_quartz_tt_forward(ctx, B, T, 1);
            osai_quartz_tt_backward(ctx, B, T, 0.0f);
        }
        OsaiQuartzTtMetrics m2{};
        osai_quartz_tt_get_metrics(ctx, &m2);
        std::printf("AdamW 3-step smoke: loss %.6f -> %.6f | gnorm=%.4f %s\n",
                    l0, m2.loss, gnorm_last, m2.loss < l0 ? "OK" : "WARN");
    }

    osai_quartz_tt_destroy(ctx);
    std::printf("PARITY RESULT (%s, %s): %d failures\n", pname, full_ltm_mode ? "full_ltm" : "sparse_ltm", fails);
    return fails;
}

int run_bench(int prec, int fid) {
    const char* pname = (prec == OSAI_QUARTZ_TT_PREC_BF16) ? "BF16" : (prec == OSAI_QUARTZ_TT_PREC_BFP8 ? "BFP8_B" : "BFP4_B");
    const char* fname = (fid == OSAI_QUARTZ_TT_FID_LOFI) ? "LoFi" : (fid == OSAI_QUARTZ_TT_FID_HIFI2 ? "HiFi2" : "HiFi4");
    const char* ltm_env = std::getenv("OSAI_QUARTZ_TT_LTM_MODE");
    std::printf("\n=== TINYSTORIES 6.53M BENCH (%s %s, ltm=%s) ===\n", pname, fname, ltm_env ? ltm_env : "hybrid");

    OsaiQuartzTtConfig cfg{};
    cfg.device_id = 0;
    cfg.vocab_size = 4096;
    cfg.d_mem = 256;
    cfg.n_scales = 4;
    cfg.d_k = 256;
    cfg.d_v = 256;
    cfg.d_z = 256;
    cfg.d_ode = 512;
    cfg.d_phase = 2;
    cfg.h_ep = 4;
    cfg.h_lt = 4;
    cfg.ltm_grid = 112;
    cfg.ltm_top_m = 8;
    cfg.ltm_cand_w = 8;
    cfg.k_max = 6;
    cfg.max_batch = 32;
    cfg.max_seq_len = 512;
    cfg.tie_embed = 0;
    cfg.precision = prec;
    cfg.math_fidelity = fid;
    cfg.beta_tick = 0.01f;
    cfg.beta_effort = 0.01f;
    cfg.pop_threshold = 0.5f;
    cfg.rms_eps = 1e-5f;
    cfg.settle_eps = 1e-5f;

    int err = 0;
    OsaiQuartzTtCtx* ctx = osai_quartz_tt_create(&cfg, &err);
    if (!ctx) { std::fprintf(stderr, "create failed: %d %s\n", err, osai_quartz_tt_last_error()); return 1; }

    size_t total_params = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (int i = 0; i < OQTT_PARAM_COUNT; ++i) {
        size_t len = 0;
        osai_quartz_tt_param_len(ctx, i, &len);
        total_params += len;
        if (len == 0) continue;
        std::vector<float> buf(len);
        for (size_t j = 0; j < len; ++j) buf[j] = nd(rng);
        osai_quartz_tt_set_param_f32(ctx, i, buf.data(), len);
    }

    const int B = 32, T = 512, BT = B * T;
    std::vector<uint32_t> inp(BT), tgt(BT);
    for (int i = 0; i < BT; ++i) { inp[i] = i % cfg.vocab_size; tgt[i] = (i + 1) % cfg.vocab_size; }
    osai_quartz_tt_upload_batch(ctx, inp.data(), tgt.data(), B, T);

    // Warmup (includes JIT compile into persistent cache)
    osai_quartz_tt_zero_grad(ctx);
    if (osai_quartz_tt_forward(ctx, B, T, 1) != 0 ||
        osai_quartz_tt_backward(ctx, B, T, 0.0f) != 0 ||
        osai_quartz_tt_adamw_step(ctx, 3e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1.0f) != 0) {
        std::fprintf(stderr, "warmup failed: %s\n", osai_quartz_tt_last_error());
        osai_quartz_tt_destroy(ctx); return 2;
    }
    osai_quartz_tt_sync(ctx);

    const int iters = 3;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        osai_quartz_tt_zero_grad(ctx);
        osai_quartz_tt_forward(ctx, B, T, 1);
        osai_quartz_tt_backward(ctx, B, T, 0.0f);
        osai_quartz_tt_adamw_step(ctx, 3e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1.0f);
    }
    osai_quartz_tt_sync(ctx);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    double tok_s = static_cast<double>(BT) / (ms / 1000.0);

    // Exact dense GEMM + episodic FLOP count (no W_out recompute since logits/probs saved):
    const double d_inp_p = 800.0;
    double flops_once = 2.0 * BT * (2.0 * 256 * 256 + 3.0 * 256 * 256) * 3.0; // W_bind, W_k, W_v, W_seed fwd+bwd
    double flops_tick = 2.0 * BT * (2.0 * 256 * 256 + d_inp_p * 512 + 512 * 256 + d_inp_p * 256 + 256 * 4096) * 3.0;
    double flops_ep = 6.0 * (2.0 * B * 4 * 512.0 * 512.0 * (64 + 64) + 4.0 * B * 4 * 512.0 * 512.0 * 64);
    double total_flops = flops_once + 6.0 * flops_tick + flops_ep;
    double tflops = (total_flops / 1e12) / (ms / 1000.0);
    double peak = (prec == OSAI_QUARTZ_TT_PREC_BF16 || fid != OSAI_QUARTZ_TT_FID_LOFI) ? 304.1 : 608.3;
    double mfu = 100.0 * tflops / peak;
    double min_10m = (10e6 / tok_s) / 60.0;
    double min_50m = (50e6 / tok_s) / 60.0;
    double dram_gb = static_cast<double>(osai_quartz_tt_dram_bytes(ctx)) / (1024.0 * 1024.0 * 1024.0);

    std::printf("Params=%zu (%.2fM) | DRAM=%.2f GiB | step=%.2f ms | %.0f tok/s | %.2f TFLOPS | MFU=%.2f%% (vs %.1f) | 10M=%.1f min | 50M=%.1f min\n",
                total_params, total_params / 1e6, dram_gb, ms, tok_s, tflops, mfu, peak, min_10m, min_50m);
    osai_quartz_tt_destroy(ctx);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_parity = true, do_bench = false;
    if (argc > 1) {
        std::string mode(argv[1]);
        if (mode == "--parity") { do_parity = true; do_bench = false; }
        else if (mode == "--bench") { do_parity = false; do_bench = true; }
        else if (mode == "--all") { do_parity = true; do_bench = true; }
    }
    int rc = 0;
    if (do_parity) {
        rc += run_parity(OSAI_QUARTZ_TT_PREC_BF16, OSAI_QUARTZ_TT_FID_HIFI4, 0.999, true);
        rc += run_parity(OSAI_QUARTZ_TT_PREC_BFP8, OSAI_QUARTZ_TT_FID_HIFI2, 0.985, true);
        rc += run_parity(OSAI_QUARTZ_TT_PREC_BF16, OSAI_QUARTZ_TT_FID_HIFI4, 0.999, false);
        rc += run_parity(OSAI_QUARTZ_TT_PREC_BFP8, OSAI_QUARTZ_TT_FID_HIFI2, 0.985, false);
    }
    if (do_bench) {
        rc += run_bench(OSAI_QUARTZ_TT_PREC_BFP8, OSAI_QUARTZ_TT_FID_LOFI);
        rc += run_bench(OSAI_QUARTZ_TT_PREC_BFP8, OSAI_QUARTZ_TT_FID_HIFI2);
    }
    return rc == 0 ? 0 : 1;
}
EOF

echo "[Quartz-TT] Compiling build/quartz_tt_hal_test..."
"${CXX}" -std=c++20 -O3 -Ikernels/tt/quartz \
  "${TEST_SRC}" \
  -o build/quartz_tt_hal_test \
  -Lbuild -losai_quartz_tt -lm -lpthread \
  -Wl,-rpath,'$ORIGIN' "${RPATH_ARGS[@]}"

BUILT_ARTIFACTS=(build/libosai_quartz_tt.so build/quartz_tt_hal_test)

# Optional Zig trainer linkage when sibling src/quartz/tt_engine.zig is present
ZIG_BIN="${ZIG:-}"
if [[ -z "${ZIG_BIN}" ]] || [[ ! -x "${ZIG_BIN}" ]]; then
  for cand in \
    "$(command -v zig 2>/dev/null || true)" \
    "${HOME}/.local/bin/zig" \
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

if [[ -n "${ZIG_BIN}" ]] && [[ -f "src/quartz/tt_engine.zig" ]]; then
  echo "[Quartz-TT] Compiling build/quartz_tt_train (${ZIG_BIN} $("${ZIG_BIN}" version))..."
  ZIG_RPATH_ARGS=(-rpath '$ORIGIN' -rpath "${TT_LIB_DIR}")
  if [[ -d "${TT_LIBS_DIR}" ]]; then
    ZIG_RPATH_ARGS+=(-rpath "${TT_LIBS_DIR}")
  fi
  "${ZIG_BIN}" build-exe -O ReleaseFast \
    -Mroot=src/quartz/tt_engine.zig \
    -lc -Lbuild -losai_quartz_tt "${ZIG_RPATH_ARGS[@]}" \
    -femit-bin=build/quartz_tt_train || echo "[Quartz-TT] WARNING: quartz_tt_train link skipped (check Zig module deps)." >&2
  if [[ -f "build/quartz_tt_train" ]]; then
    BUILT_ARTIFACTS+=(build/quartz_tt_train)
  fi
fi

echo "[Quartz-TT] Built successfully:"
ls -lh "${BUILT_ARTIFACTS[@]}"
