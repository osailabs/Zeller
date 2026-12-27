// Live Tenstorrent Blackhole (p150a) zero-Python verification & benchmark suite for Zeller.
// Links ONLY against libosai_tt.so via the pure C ABI (osai_tt.h).

#include "osai_tt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<uint16_t> make_bf16_uniform(size_t n, float scale, uint64_t seed) {
    std::vector<uint16_t> out(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        double u = static_cast<double>(splitmix64(&s) >> 11) * (1.0 / 9007199254740992.0);
        float v = static_cast<float>((u * 2.0 - 1.0) * scale);
        out[i] = f32_to_bf16_rn(v);
    }
    return out;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

struct Metrics {
    double pcc = 0.0;
    double max_abs = 0.0;
};

Metrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m{};
    if (ref.size() != got.size() || ref.empty()) return m;
    double n = static_cast<double>(ref.size());
    double mean_r = 0.0, mean_g = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mean_r += ref[i];
        mean_g += got[i];
        double diff = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        if (diff > m.max_abs) m.max_abs = diff;
    }
    mean_r /= n;
    mean_g /= n;
    double num = 0.0, dr = 0.0, dg = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i] - mean_r;
        double b = got[i] - mean_g;
        num += a * b;
        dr += a * a;
        dg += b * b;
    }
    if (dr == 0.0 && dg == 0.0) {
        m.pcc = (m.max_abs == 0.0) ? 1.0 : 0.0;
    } else if (dr == 0.0 || dg == 0.0) {
        m.pcc = 0.0;
    } else {
        m.pcc = num / std::sqrt(dr * dg);
    }
    return m;
}

std::vector<float> cpu_matmul(const std::vector<float>& A, const std::vector<float>& B, uint32_t M, uint32_t K, uint32_t N) {
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t k = 0; k < K; ++k) {
            float a = A[static_cast<size_t>(i) * K + k];
            for (uint32_t j = 0; j < N; ++j) {
                C[static_cast<size_t>(i) * N + j] += a * B[static_cast<size_t>(k) * N + j];
            }
        }
    }
    return C;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& x, const std::vector<float>& w, uint32_t M, uint32_t D, float eps) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < M; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) {
            double v = x[static_cast<size_t>(r) * D + c];
            ss += v * v;
        }
        double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
        for (uint32_t c = 0; c < D; ++c) {
            y[static_cast<size_t>(r) * D + c] = static_cast<float>(x[static_cast<size_t>(r) * D + c] * inv * w[c]);
        }
    }
    return y;
}

std::vector<float> cpu_swiglu(const std::vector<float>& gate, const std::vector<float>& up, bool softcap) {
    std::vector<float> y(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i];
        float u = up[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        if (softcap) {
            float gc = 4.0f * std::tanh(g * 0.25f);
            float uc = 25.0f * std::tanh(u * 0.04f);
            y[i] = (gc * sig) * uc;
        } else {
            y[i] = (g * sig) * u;
        }
    }
    return y;
}

std::vector<float> cpu_sdpa_causal(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    uint32_t B, uint32_t H, uint32_t T, uint32_t Dh,
    float scale
) {
    std::vector<float> o(q.size(), 0.0f);
    std::vector<float> scores(T);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < H; ++h) {
            size_t base = (static_cast<size_t>(b) * H + h) * T * Dh;
            for (uint32_t i = 0; i < T; ++i) {
                float mx = -1e30f;
                for (uint32_t j = 0; j <= i; ++j) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < Dh; ++d) {
                        dot += q[base + i * Dh + d] * k[base + j * Dh + d];
                    }
                    scores[j] = dot * scale;
                    if (scores[j] > mx) mx = scores[j];
                }
                double sum = 0.0;
                for (uint32_t j = 0; j <= i; ++j) {
                    scores[j] = std::exp(scores[j] - mx);
                    sum += scores[j];
                }
                float inv = static_cast<float>(1.0 / sum);
                for (uint32_t d = 0; d < Dh; ++d) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j <= i; ++j) {
                        acc += (scores[j] * inv) * v[base + j * Dh + d];
                    }
                    o[base + i * Dh + d] = acc;
                }
            }
        }
    }
    return o;
}

const char* dtype_name(int dt) {
    switch (dt) {
        case OSAI_TT_BF16:   return "BF16";
        case OSAI_TT_BFP8_B: return "BFP8_B";
        case OSAI_TT_BFP4_B: return "BFP4_B";
        default:             return "OTHER";
    }
}

bool check_rc(int rc, const char* what) {
    if (rc != OSAI_TT_OK) {
        std::fprintf(stderr, "FAIL: %s returned %d (%s)\n", what, rc, osai_tt_last_error());
        return false;
    }
    return true;
}

int g_failures = 0;

void report_parity(const char* name, Metrics m, double min_pcc) {
    bool ok = m.pcc >= min_pcc;
    std::printf("  [%-4s] %-36s PCC=%.6f (min %.4f)  MaxAbs=%.6f\n",
                ok ? "PASS" : "FAIL", name, m.pcc, min_pcc, m.max_abs);
    if (!ok) g_failures++;
}

}  // namespace

int main() {
    std::printf("=== Zeller Native Zero-Python Tenstorrent Blackhole Verification & Benchmark ===\n");

    auto t_init0 = Clock::now();
    OsaiTtCtx* ctx = osai_tt_init(/*device_id=*/0, OSAI_TT_DEFAULT_L1_SMALL_BYTES, OSAI_TT_DEFAULT_TRACE_REGION_BYTES);
    auto t_init1 = Clock::now();
    if (!ctx) {
        std::fprintf(stderr, "FATAL: osai_tt_init failed: %s\n", osai_tt_last_error());
        return 1;
    }

    char name[128]{};
    int gx = 0, gy = 0, nch = 0, mhz = 0;
    double dram_gb = 0.0;
    osai_tt_device_info(ctx, name, sizeof(name), &gx, &gy, &dram_gb, &nch);
    osai_tt_ai_clock_mhz(ctx, &mhz);
    std::printf("Device      : %s\n", name);
    std::printf("Tensix Grid : %dx%d (%d compute cores)\n", gx, gy, gx * gy);
    std::printf("DRAM        : %.2f GiB across %d GDDR6 channels\n", dram_gb, nch);
    std::printf("AI Clock    : %d MHz\n", mhz);
    std::printf("Init Time   : %.1f ms\n\n", elapsed_us(t_init0, t_init1) / 1000.0);

    // -------------------------------------------------------------------------
    // 1. Numerical Parity Checks vs CPU FP32 Reference
    // -------------------------------------------------------------------------
    std::printf("--- [1] Numerical Parity vs CPU FP32 Reference ---\n");

    // 1a. Direct native tt-metalium custom Tensix SFPU kernel: softcap(x, 30.0)
    {
        uint32_t shape[2] = {1024, 1024};
        size_t n = 1024 * 1024;
        auto hx = make_bf16_uniform(n, 40.0f, 11);
        auto hxf = bf16_vec_to_f32(hx);
        std::vector<float> href(n);
        const float beta = 30.0f;
        for (size_t i = 0; i < n; ++i) href[i] = beta * std::tanh(hxf[i] / beta);

        OsaiTtTensor* dx = osai_tt_tensor_create_from_bf16(ctx, hx.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dx && dy && check_rc(osai_tt_metal_softcap_bf16(ctx, dx, dy, beta), "osai_tt_metal_softcap_bf16") &&
            check_rc(osai_tt_sync(ctx), "sync softcap")) {
            std::vector<uint16_t> hy(n);
            check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), n), "download softcap");
            report_parity("tt-metalium softcap_bf16 (1024x1024)", compute_metrics(href, bf16_vec_to_f32(hy)), 0.9999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dx);
        osai_tt_tensor_destroy(dy);
    }

    // 1b. Direct native tt-metalium custom Tensix FPU kernel: add_bf16
    {
        uint32_t shape[2] = {1024, 1024};
        size_t n = 1024 * 1024;
        auto ha = make_bf16_uniform(n, 4.0f, 21);
        auto hb = make_bf16_uniform(n, 4.0f, 22);
        auto haf = bf16_vec_to_f32(ha);
        auto hbf = bf16_vec_to_f32(hb);
        std::vector<float> href(n);
        for (size_t i = 0; i < n; ++i) href[i] = haf[i] + hbf[i];

        OsaiTtTensor* da = osai_tt_tensor_create_from_bf16(ctx, ha.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* db = osai_tt_tensor_create_from_bf16(ctx, hb.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dc = osai_tt_tensor_create_empty(ctx, shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (da && db && dc && check_rc(osai_tt_metal_add_bf16(ctx, da, db, dc), "osai_tt_metal_add_bf16") &&
            check_rc(osai_tt_sync(ctx), "sync metal_add")) {
            std::vector<uint16_t> hc(n);
            check_rc(osai_tt_tensor_download_bf16(ctx, dc, hc.data(), n), "download metal_add");
            report_parity("tt-metalium add_bf16 (1024x1024)", compute_metrics(href, bf16_vec_to_f32(hc)), 0.9999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(da);
        osai_tt_tensor_destroy(db);
        osai_tt_tensor_destroy(dc);
    }

    // 1b2. Direct native tt-metalium fused SFPU kernel: silu_mul_bf16 (silu(gate) * up)
    {
        uint32_t shape[2] = {1024, 1024};
        size_t n = 1024 * 1024;
        auto hg = make_bf16_uniform(n, 4.0f, 23);
        auto hu = make_bf16_uniform(n, 4.0f, 24);
        auto href = cpu_swiglu(bf16_vec_to_f32(hg), bf16_vec_to_f32(hu), false);

        OsaiTtTensor* dg = osai_tt_tensor_create_from_bf16(ctx, hg.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* du = osai_tt_tensor_create_from_bf16(ctx, hu.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dg && du && dy && check_rc(osai_tt_metal_silu_mul_bf16(ctx, dg, du, dy), "osai_tt_metal_silu_mul_bf16") &&
            check_rc(osai_tt_sync(ctx), "sync metal_silu_mul")) {
            std::vector<uint16_t> hy(n);
            check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), n), "download metal_silu_mul");
            report_parity("tt-metalium silu_mul_bf16 (1024x1024)", compute_metrics(href, bf16_vec_to_f32(hy)), 0.9999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dg);
        osai_tt_tensor_destroy(du);
        osai_tt_tensor_destroy(dy);
    }

    // 1b3. Direct native tt-metalium fused row-wise RMSNorm kernel: rmsnorm_bf16
    {
        struct RmsCase { uint32_t B, T, D; bool is_3d; const char* label; };
        RmsCase cases[] = {
            {1,  128,  1024, false, "tt-metalium rmsnorm_bf16 (128x1024)"},
            {2,  128,  1024, true,  "tt-metalium rmsnorm_bf16 (2x128x1024)"},
            {1, 4096,  4096, false, "tt-metalium rmsnorm_bf16 (4096x4096)"},
            {1,   64,  5120, false, "tt-metalium rmsnorm fb (64x5120)"},
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto& c = cases[ci];
            const uint32_t M = c.B * c.T;
            const size_t n = static_cast<size_t>(M) * c.D;
            auto hx = make_bf16_uniform(n, 2.5f, 25 + ci * 2);
            auto hw = make_bf16_uniform(c.D, 1.5f, 26 + ci * 2);
            auto href = cpu_rmsnorm(bf16_vec_to_f32(hx), bf16_vec_to_f32(hw), M, c.D, 1e-6f);

            uint32_t sx2[2] = {M, c.D};
            uint32_t sx3[3] = {c.B, c.T, c.D};
            uint32_t sw[1] = {c.D};
            OsaiTtTensor* dx = osai_tt_tensor_create_from_bf16(
                ctx, hx.data(), c.is_3d ? sx3 : sx2, c.is_3d ? 3 : 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* dw = osai_tt_tensor_create_from_bf16(ctx, hw.data(), sw, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* dy = osai_tt_tensor_create_empty(
                ctx, c.is_3d ? sx3 : sx2, c.is_3d ? 3 : 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            if (dx && dw && dy && check_rc(osai_tt_metal_rmsnorm_bf16(ctx, dx, dw, dy, 1e-6f), c.label) &&
                check_rc(osai_tt_sync(ctx), "sync metal_rmsnorm")) {
                std::vector<uint16_t> hy(n);
                check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), n), "download metal_rmsnorm");
                report_parity(c.label, compute_metrics(href, bf16_vec_to_f32(hy)), 0.9999);
            } else {
                g_failures++;
            }
            osai_tt_tensor_destroy(dx);
            osai_tt_tensor_destroy(dw);
            osai_tt_tensor_destroy(dy);
        }
    }

    // 1b4. Device sum_sq_f32 & scale_inplace parity
    {
        uint32_t s[2] = {128, 256};
        size_t n = 128 * 256;
        auto hx = make_bf16_uniform(n, 1.5f, 29);
        auto hxf = bf16_vec_to_f32(hx);
        double ref_sq = 0.0;
        std::vector<float> scaled_ref(n);
        for (size_t i = 0; i < n; ++i) {
            ref_sq += static_cast<double>(hxf[i]) * static_cast<double>(hxf[i]);
            scaled_ref[i] = hxf[i] * 0.375f;
        }
        OsaiTtTensor* dx = osai_tt_tensor_create_from_bf16(ctx, hx.data(), s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        float got_sq = 0.0f;
        if (dx && check_rc(osai_tt_sum_sq_f32(ctx, dx, &got_sq), "sum_sq_f32") &&
            check_rc(osai_tt_scale_inplace(ctx, dx, 0.375f), "scale_inplace") &&
            check_rc(osai_tt_sync(ctx), "sync scale")) {
            double rel_err = std::fabs(static_cast<double>(got_sq) - ref_sq) / std::max(1.0, ref_sq);
            bool ok_sq = rel_err < 1e-3;
            std::printf("  [%-4s] %-36s ref=%.3f got=%.3f rel=%.6f\n",
                        ok_sq ? "PASS" : "FAIL", "osai_tt_sum_sq_f32 (128x256)", ref_sq, got_sq, rel_err);
            if (!ok_sq) g_failures++;
            std::vector<uint16_t> hy(n);
            check_rc(osai_tt_tensor_download_bf16(ctx, dx, hy.data(), n), "dl scale");
            report_parity("osai_tt_scale_inplace (128x256)", compute_metrics(scaled_ref, bf16_vec_to_f32(hy)), 0.9999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dx);
    }

    // 1c. Matmul parity: BF16, BFP8_B, BFP4_B
    {
        uint32_t M = 256, K = 512, N = 256;
        uint32_t sa[2] = {M, K}, sb[2] = {K, N}, sc[2] = {M, N};
        auto ha = make_bf16_uniform(M * K, 0.25f, 31);
        auto hb = make_bf16_uniform(K * N, 0.25f, 32);
        auto href = cpu_matmul(bf16_vec_to_f32(ha), bf16_vec_to_f32(hb), M, K, N);

        struct Case { int dt; int mf; double min_pcc; const char* label; };
        Case cases[] = {
            {OSAI_TT_BF16,   OSAI_TT_HIFI4, 0.999, "matmul BF16   HiFi4 (256x512x256)"},
            {OSAI_TT_BFP8_B, OSAI_TT_HIFI2, 0.995, "matmul BFP8_B HiFi2 (256x512x256)"},
            {OSAI_TT_BFP4_B, OSAI_TT_LOFI,  0.970, "matmul BFP4_B LoFi  (256x512x256)"},
        };
        for (const auto& c : cases) {
            OsaiTtTensor* da = osai_tt_tensor_create_from_bf16(ctx, ha.data(), sa, 2, c.dt, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* db = osai_tt_tensor_create_from_bf16(ctx, hb.data(), sb, 2, c.dt, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* dc = osai_tt_tensor_create_empty(ctx, sc, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            if (da && db && dc && check_rc(osai_tt_matmul(ctx, da, db, dc, 0, 0, c.mf), c.label) &&
                check_rc(osai_tt_sync(ctx), "sync matmul")) {
                std::vector<uint16_t> hc(M * N);
                check_rc(osai_tt_tensor_download_bf16(ctx, dc, hc.data(), M * N), "download matmul");
                report_parity(c.label, compute_metrics(href, bf16_vec_to_f32(hc)), c.min_pcc);
            } else {
                g_failures++;
            }
            osai_tt_tensor_destroy(da);
            osai_tt_tensor_destroy(db);
            osai_tt_tensor_destroy(dc);
        }
    }

    // 1d. RMSNorm parity
    {
        uint32_t M = 128, D = 1024;
        uint32_t sx[2] = {M, D}, sw[1] = {D};
        auto hx = make_bf16_uniform(M * D, 2.0f, 41);
        auto hw = make_bf16_uniform(D, 1.5f, 42);
        auto href = cpu_rmsnorm(bf16_vec_to_f32(hx), bf16_vec_to_f32(hw), M, D, 1e-6f);

        OsaiTtTensor* dx = osai_tt_tensor_create_from_bf16(ctx, hx.data(), sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dw = osai_tt_tensor_create_from_bf16(ctx, hw.data(), sw, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dx && dw && dy && check_rc(osai_tt_rmsnorm_fwd(ctx, dx, dw, dy, 1e-6f), "rmsnorm") &&
            check_rc(osai_tt_sync(ctx), "sync rmsnorm")) {
            std::vector<uint16_t> hy(M * D);
            check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), M * D), "download rmsnorm");
            report_parity("rmsnorm_fwd BF16 (128x1024)", compute_metrics(href, bf16_vec_to_f32(hy)), 0.999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dx);
        osai_tt_tensor_destroy(dw);
        osai_tt_tensor_destroy(dy);
    }

    // 1e. SwiGLU & Model-1 SoftSwiGLU parity
    {
        uint32_t s[2] = {128, 1024};
        size_t n = 128 * 1024;
        auto hg = make_bf16_uniform(n, 3.0f, 51);
        auto hu = make_bf16_uniform(n, 6.0f, 52);
        auto hgf = bf16_vec_to_f32(hg);
        auto huf = bf16_vec_to_f32(hu);
        auto href_std = cpu_swiglu(hgf, huf, false);
        auto href_sc  = cpu_swiglu(hgf, huf, true);

        OsaiTtTensor* dg = osai_tt_tensor_create_from_bf16(ctx, hg.data(), s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* du = osai_tt_tensor_create_from_bf16(ctx, hu.data(), s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dg && du && dy) {
            if (check_rc(osai_tt_swiglu_fwd(ctx, dg, du, dy, 0), "swiglu") && check_rc(osai_tt_sync(ctx), "sync swiglu")) {
                std::vector<uint16_t> hy(n);
                check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), n), "dl swiglu");
                report_parity("swiglu_fwd BF16 (128x1024)", compute_metrics(href_std, bf16_vec_to_f32(hy)), 0.999);
            } else {
                g_failures++;
            }
            if (check_rc(osai_tt_swiglu_fwd(ctx, dg, du, dy, 1), "soft_swiglu") && check_rc(osai_tt_sync(ctx), "sync soft_swiglu")) {
                std::vector<uint16_t> hy(n);
                check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), n), "dl soft_swiglu");
                report_parity("soft_swiglu_fwd BF16 (128x1024)", compute_metrics(href_sc, bf16_vec_to_f32(hy)), 0.998);
            } else {
                g_failures++;
            }
        }
        osai_tt_tensor_destroy(dg);
        osai_tt_tensor_destroy(du);
        osai_tt_tensor_destroy(dy);
    }

    // 1f. Causal SDPA parity
    {
        uint32_t B = 1, H = 4, T = 128, Dh = 64;
        uint32_t s[4] = {B, H, T, Dh};
        size_t n = static_cast<size_t>(B) * H * T * Dh;
        float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        auto hq = make_bf16_uniform(n, 0.8f, 61);
        auto hk = make_bf16_uniform(n, 0.8f, 62);
        auto hv = make_bf16_uniform(n, 0.8f, 63);
        auto href = cpu_sdpa_causal(bf16_vec_to_f32(hq), bf16_vec_to_f32(hk), bf16_vec_to_f32(hv), B, H, T, Dh, scale);

        OsaiTtTensor* dq = osai_tt_tensor_create_from_bf16(ctx, hq.data(), s, 4, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dk = osai_tt_tensor_create_from_bf16(ctx, hk.data(), s, 4, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dv = osai_tt_tensor_create_from_bf16(ctx, hv.data(), s, 4, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* do_ = osai_tt_tensor_create_empty(ctx, s, 4, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dq && dk && dv && do_ &&
            check_rc(osai_tt_sdpa_causal_fwd(ctx, dq, dk, dv, do_, scale), "sdpa") &&
            check_rc(osai_tt_sync(ctx), "sync sdpa")) {
            std::vector<uint16_t> ho(n);
            check_rc(osai_tt_tensor_download_bf16(ctx, do_, ho.data(), n), "dl sdpa");
            report_parity("sdpa_causal_fwd BF16 (1x4x128x64)", compute_metrics(href, bf16_vec_to_f32(ho)), 0.999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dq);
        osai_tt_tensor_destroy(dk);
        osai_tt_tensor_destroy(dv);
        osai_tt_tensor_destroy(do_);
    }

    // 1g. Full 1-Layer Zero-Python Transformer Block + On-Device Weight Update Step
    {
        uint32_t M = 64, D = 256, FF = 512;
        uint32_t sx[2] = {M, D}, sw1[1] = {D}, sw_dd[2] = {D, D}, sw_df[2] = {D, FF}, sw_fd[2] = {FF, D}, sg[2] = {M, FF};
        auto hx = make_bf16_uniform(M * D, 0.5f, 71);
        auto hwn1 = make_bf16_uniform(D, 1.0f, 72);
        auto hwn2 = make_bf16_uniform(D, 1.0f, 73);
        auto hwg = make_bf16_uniform(D * FF, 0.1f, 74);
        auto hwu = make_bf16_uniform(D * FF, 0.1f, 75);
        auto hwd = make_bf16_uniform(FF * D, 0.1f, 76);
        auto hgrad = make_bf16_uniform(D * D, 0.1f, 77);
        auto hw_test = make_bf16_uniform(D * D, 0.5f, 78);

        // CPU ref for FFN-block residual path: y = x + down(swiglu(gate(rmsnorm(x)), up(rmsnorm(x))))
        auto x_f = bf16_vec_to_f32(hx);
        auto xn = cpu_rmsnorm(x_f, bf16_vec_to_f32(hwn1), M, D, 1e-6f);
        auto g_f = cpu_matmul(xn, bf16_vec_to_f32(hwg), M, D, FF);
        auto u_f = cpu_matmul(xn, bf16_vec_to_f32(hwu), M, D, FF);
        auto a_f = cpu_swiglu(g_f, u_f, true);
        auto d_f = cpu_matmul(a_f, bf16_vec_to_f32(hwd), M, FF, D);
        std::vector<float> yref(M * D);
        for (size_t i = 0; i < yref.size(); ++i) yref[i] = x_f[i] + d_f[i];

        // CPU ref for SGD step: w -= 0.01 * grad
        auto wt_f = bf16_vec_to_f32(hw_test);
        auto gr_f = bf16_vec_to_f32(hgrad);
        std::vector<float> sgd_ref(D * D);
        for (size_t i = 0; i < sgd_ref.size(); ++i) sgd_ref[i] = wt_f[i] - 0.01f * gr_f[i];

        OsaiTtTensor* dx = osai_tt_tensor_create_from_bf16(ctx, hx.data(), sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwn1 = osai_tt_tensor_create_from_bf16(ctx, hwn1.data(), sw1, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwn2 = osai_tt_tensor_create_from_bf16(ctx, hwn2.data(), sw1, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwg = osai_tt_tensor_create_from_bf16(ctx, hwg.data(), sw_df, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwu = osai_tt_tensor_create_from_bf16(ctx, hwu.data(), sw_df, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwd = osai_tt_tensor_create_from_bf16(ctx, hwd.data(), sw_fd, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dxn = osai_tt_tensor_create_empty(ctx, sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dg = osai_tt_tensor_create_empty(ctx, sg, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* du = osai_tt_tensor_create_empty(ctx, sg, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* da = osai_tt_tensor_create_empty(ctx, sg, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dd = osai_tt_tensor_create_empty(ctx, sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, sx, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dwt = osai_tt_tensor_create_from_bf16(ctx, hw_test.data(), sw_dd, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dgr = osai_tt_tensor_create_from_bf16(ctx, hgrad.data(), sw_dd, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);

        int rc = 0;
        rc |= osai_tt_rmsnorm_fwd(ctx, dx, dwn1, dxn, 1e-6f);
        rc |= osai_tt_matmul(ctx, dxn, dwg, dg, 0, 0, OSAI_TT_HIFI4);
        rc |= osai_tt_matmul(ctx, dxn, dwu, du, 0, 0, OSAI_TT_HIFI4);
        rc |= osai_tt_swiglu_fwd(ctx, dg, du, da, 1);
        rc |= osai_tt_matmul(ctx, da, dwd, dd, 0, 0, OSAI_TT_HIFI4);
        rc |= osai_tt_add(ctx, dx, dd, dy);
        rc |= osai_tt_sgd_step(ctx, dwt, dgr, 0.01f);
        rc |= osai_tt_sync(ctx);
        if (check_rc(rc, "transformer_block+sgd")) {
            std::vector<uint16_t> hy(M * D), hwt_out(D * D);
            check_rc(osai_tt_tensor_download_bf16(ctx, dy, hy.data(), M * D), "dl block");
            check_rc(osai_tt_tensor_download_bf16(ctx, dwt, hwt_out.data(), D * D), "dl sgd");
            report_parity("1-layer block (RMSNorm+SoftSwiGLU)", compute_metrics(yref, bf16_vec_to_f32(hy)), 0.999);
            report_parity("on-device SGD step (W -= lr*dW)", compute_metrics(sgd_ref, bf16_vec_to_f32(hwt_out)), 0.9999);
        } else {
            g_failures++;
        }
        // Also verify AdamW executes cleanly and lowers weight in gradient direction
        auto hz = std::vector<uint16_t>(D * D, 0);
        OsaiTtTensor* dm = osai_tt_tensor_create_from_bf16(ctx, hz.data(), sw_dd, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dv = osai_tt_tensor_create_from_bf16(ctx, hz.data(), sw_dd, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        if (dm && dv && check_rc(osai_tt_adamw_step(ctx, dwt, dgr, dm, dv, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 1), "adamw_step") &&
            check_rc(osai_tt_sync(ctx), "sync adamw")) {
            std::vector<uint16_t> hw_a(D * D);
            check_rc(osai_tt_tensor_download_bf16(ctx, dwt, hw_a.data(), D * D), "dl adamw");
            // CPU AdamW ref (starting from sgd_ref)
            std::vector<float> adam_ref(D * D);
            const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
            float bc1 = 1.0f - b1, bc2 = 1.0f - b2;
            for (size_t i = 0; i < adam_ref.size(); ++i) {
                float w0 = sgd_ref[i] * (1.0f - lr * wd);
                float g = gr_f[i];
                float m1 = (1.0f - b1) * g;
                float v1 = (1.0f - b2) * g * g;
                adam_ref[i] = w0 - (lr / bc1) * m1 / (std::sqrt(v1) / std::sqrt(bc2) + eps);
            }
            report_parity("on-device AdamW step (step=1)", compute_metrics(adam_ref, bf16_vec_to_f32(hw_a)), 0.999);
        } else {
            g_failures++;
        }
        osai_tt_tensor_destroy(dx);
        osai_tt_tensor_destroy(dwn1);
        osai_tt_tensor_destroy(dwn2);
        osai_tt_tensor_destroy(dwg);
        osai_tt_tensor_destroy(dwu);
        osai_tt_tensor_destroy(dwd);
        osai_tt_tensor_destroy(dxn);
        osai_tt_tensor_destroy(dg);
        osai_tt_tensor_destroy(du);
        osai_tt_tensor_destroy(da);
        osai_tt_tensor_destroy(dd);
        osai_tt_tensor_destroy(dy);
        osai_tt_tensor_destroy(dwt);
        osai_tt_tensor_destroy(dgr);
        osai_tt_tensor_destroy(dm);
        osai_tt_tensor_destroy(dv);
    }

    // -------------------------------------------------------------------------
    // 2. GEMM Throughput & Latency Benchmarks (Eager vs Metal Trace Replay)
    // -------------------------------------------------------------------------
    std::printf("\n--- [2] GEMM Throughput (Eager vs Metal Trace 10-op Amortized) ---\n");
    std::printf("  %-18s %-7s %-6s | %9s %8s | %9s %8s | %9s\n",
                "Shape (MxKxN)", "DType", "Fid", "Eager us", "TFLOPS", "Trace us", "TFLOPS", "Host us/op");
    std::printf("  -----------------------------------------------------------------------------------------------\n");

    struct GemmSpec { uint32_t M, K, N; int iters; };
    GemmSpec shapes[] = {
        {1024, 1024, 1024, 50},
        {2048, 2048, 2048, 40},
        {4096, 4096, 4096, 20},
        {1024, 1024, 2816, 40},
        {32,   2304, 6560, 100},
    };
    struct DTypeCfg { int dt; int mf; const char* mf_name; };
    DTypeCfg dt_cfgs[] = {
        {OSAI_TT_BF16,   OSAI_TT_HIFI2, "HiFi2"},
        {OSAI_TT_BFP8_B, OSAI_TT_HIFI2, "HiFi2"},
        {OSAI_TT_BFP8_B, OSAI_TT_LOFI,  "LoFi"},
        {OSAI_TT_BFP4_B, OSAI_TT_LOFI,  "LoFi"},
    };

    for (const auto& s : shapes) {
        double flops = 2.0 * static_cast<double>(s.M) * static_cast<double>(s.K) * static_cast<double>(s.N);
        auto ha = make_bf16_uniform(static_cast<size_t>(s.M) * s.K, 0.25f, 101);
        auto hb = make_bf16_uniform(static_cast<size_t>(s.K) * s.N, 0.25f, 102);
        uint32_t sa[2] = {s.M, s.K}, sb[2] = {s.K, s.N}, sc[2] = {s.M, s.N};

        for (const auto& dc : dt_cfgs) {
            OsaiTtTensor* da = osai_tt_tensor_create_from_bf16(ctx, ha.data(), sa, 2, dc.dt, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* db = osai_tt_tensor_create_from_bf16(ctx, hb.data(), sb, 2, dc.dt, OSAI_TT_MEM_DRAM_INTERLEAVED);
            OsaiTtTensor* out = osai_tt_tensor_create_empty(ctx, sc, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            if (!da || !db || !out) {
                std::printf("  %-18s %-7s %-6s | ALLOC FAILED: %s\n", "", dtype_name(dc.dt), dc.mf_name, osai_tt_last_error());
                osai_tt_tensor_destroy(da);
                osai_tt_tensor_destroy(db);
                osai_tt_tensor_destroy(out);
                continue;
            }
            // Warmup (compile kernels into program cache)
            int wrc = 0;
            for (int i = 0; i < 3; ++i) wrc |= osai_tt_matmul(ctx, da, db, out, 0, 0, dc.mf);
            wrc |= osai_tt_sync(ctx);
            if (wrc != 0) {
                std::printf("  %4ux%-4ux%-4u %-7s %-6s | OP FAILED: %s\n",
                            s.M, s.K, s.N, dtype_name(dc.dt), dc.mf_name, osai_tt_last_error());
                osai_tt_tensor_destroy(da);
                osai_tt_tensor_destroy(db);
                osai_tt_tensor_destroy(out);
                continue;
            }

            // Eager timing (dispatch + finish) + pure host enqueue latency
            auto t_enq0 = Clock::now();
            for (int i = 0; i < s.iters; ++i) {
                osai_tt_matmul(ctx, da, db, out, 0, 0, dc.mf);
            }
            auto t_enq1 = Clock::now();
            osai_tt_sync(ctx);
            auto t_eag1 = Clock::now();
            double host_enq_us = elapsed_us(t_enq0, t_enq1) / s.iters;
            double eager_us = elapsed_us(t_enq0, t_eag1) / s.iters;
            double eager_tflops = (flops / (eager_us * 1e-6)) / 1e12;

            // Metal Trace capture & replay (10 ops inside one trace to amortize launch prologue)
            constexpr int kTraceOps = 10;
            int trace_replays = std::max(2, s.iters / kTraceOps);
            uint32_t tid = 0;
            double trace_us = 0.0, trace_tflops = 0.0;
            if (osai_tt_trace_begin(ctx, &tid) == OSAI_TT_OK) {
                int trc = 0;
                for (int j = 0; j < kTraceOps; ++j) {
                    trc |= osai_tt_matmul(ctx, da, db, out, 0, 0, dc.mf);
                }
                int erc = osai_tt_trace_end(ctx, tid);
                if (trc == OSAI_TT_OK && erc == OSAI_TT_OK) {
                    osai_tt_trace_replay(ctx, tid, 1);
                    auto tr0 = Clock::now();
                    for (int i = 0; i < trace_replays; ++i) {
                        osai_tt_trace_replay(ctx, tid, 0);
                    }
                    osai_tt_sync(ctx);
                    auto tr1 = Clock::now();
                    trace_us = elapsed_us(tr0, tr1) / (trace_replays * kTraceOps);
                    trace_tflops = (flops / (trace_us * 1e-6)) / 1e12;
                }
                osai_tt_trace_release(ctx, tid);
            }

            char shp_str[32];
            std::snprintf(shp_str, sizeof(shp_str), "%ux%ux%u", s.M, s.K, s.N);
            std::printf("  %-18s %-7s %-6s | %9.1f %8.2f | %9.1f %8.2f | %9.1f\n",
                        shp_str, dtype_name(dc.dt), dc.mf_name,
                        eager_us, eager_tflops, trace_us, trace_tflops, host_enq_us);

            osai_tt_tensor_destroy(da);
            osai_tt_tensor_destroy(db);
            osai_tt_tensor_destroy(out);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Direct Custom tt-metalium Tensix Kernel Bandwidth (Eager vs Metal Trace)
    // -------------------------------------------------------------------------
    std::printf("\n--- [3] Direct Native tt-metalium Custom Tensix Kernel Bandwidth ---\n");
    {
        uint32_t shape[2] = {4096, 4096};  // 16M BF16 elements = 32 MiB per tensor
        size_t n = 4096ULL * 4096ULL;
        const double bytes_rw_softcap = static_cast<double>(n) * 2.0 * 2.0;  // 1 read + 1 write BF16
        const double bytes_rw_add     = static_cast<double>(n) * 2.0 * 3.0;  // 2 read + 1 write BF16
        auto ha = make_bf16_uniform(n, 20.0f, 201);
        auto hb = make_bf16_uniform(n, 20.0f, 202);
        OsaiTtTensor* da = osai_tt_tensor_create_from_bf16(ctx, ha.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* db = osai_tt_tensor_create_from_bf16(ctx, hb.data(), shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dy = osai_tt_tensor_create_empty(ctx, shape, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        const int iters = 50;
        constexpr int kTraceOps = 10;

        if (da && db && dy) {
            // Softcap SFPU kernel (warmed up before trace capture)
            if (check_rc(osai_tt_metal_softcap_bf16(ctx, da, dy, 30.0f), "warmup softcap") &&
                check_rc(osai_tt_sync(ctx), "sync warmup softcap")) {
                auto e0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_metal_softcap_bf16(ctx, da, dy, 30.0f);
                auto e_enq = Clock::now();
                osai_tt_sync(ctx);
                auto e1 = Clock::now();
                double eager_us = elapsed_us(e0, e1) / iters;
                double host_us = elapsed_us(e0, e_enq) / iters;
                double eager_gbps = (bytes_rw_softcap / (eager_us * 1e-6)) / 1e9;

                uint32_t tid = 0;
                double trace_us = 0.0, trace_gbps = 0.0;
                bool trace_ok = false;
                if (check_rc(osai_tt_trace_begin(ctx, &tid), "trace_begin softcap")) {
                    int trc = 0;
                    for (int j = 0; j < kTraceOps; ++j) trc |= osai_tt_metal_softcap_bf16(ctx, da, dy, 30.0f);
                    int erc = osai_tt_trace_end(ctx, tid);
                    if (check_rc(trc, "trace record softcap") && check_rc(erc, "trace_end softcap")) {
                        if (check_rc(osai_tt_trace_replay(ctx, tid, 1), "trace warmup softcap")) {
                            auto t0 = Clock::now();
                            for (int i = 0; i < iters / kTraceOps; ++i) osai_tt_trace_replay(ctx, tid, 0);
                            osai_tt_sync(ctx);
                            auto t1 = Clock::now();
                            trace_us = elapsed_us(t0, t1) / iters;
                            trace_gbps = (bytes_rw_softcap / (trace_us * 1e-6)) / 1e9;
                            trace_ok = true;
                        }
                    }
                    osai_tt_trace_release(ctx, tid);
                }
                if (trace_ok) {
                    std::printf("  softcap_bf16 (4096x4096, 64 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace %7.1f us (%6.1f GB/s) | Host %5.1f us/op\n",
                                eager_us, eager_gbps, trace_us, trace_gbps, host_us);
                } else {
                    std::printf("  softcap_bf16 (4096x4096, 64 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace FAILED | Host %5.1f us/op\n",
                                eager_us, eager_gbps, host_us);
                    g_failures++;
                }
            } else {
                g_failures++;
            }

            // Add FPU kernel (warmed up before trace capture)
            if (check_rc(osai_tt_metal_add_bf16(ctx, da, db, dy), "warmup metal_add") &&
                check_rc(osai_tt_sync(ctx), "sync warmup metal_add")) {
                auto e0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_metal_add_bf16(ctx, da, db, dy);
                auto e_enq = Clock::now();
                osai_tt_sync(ctx);
                auto e1 = Clock::now();
                double eager_us = elapsed_us(e0, e1) / iters;
                double host_us = elapsed_us(e0, e_enq) / iters;
                double eager_gbps = (bytes_rw_add / (eager_us * 1e-6)) / 1e9;

                uint32_t tid = 0;
                double trace_us = 0.0, trace_gbps = 0.0;
                bool trace_ok = false;
                if (check_rc(osai_tt_trace_begin(ctx, &tid), "trace_begin metal_add")) {
                    int trc = 0;
                    for (int j = 0; j < kTraceOps; ++j) trc |= osai_tt_metal_add_bf16(ctx, da, db, dy);
                    int erc = osai_tt_trace_end(ctx, tid);
                    if (check_rc(trc, "trace record metal_add") && check_rc(erc, "trace_end metal_add")) {
                        if (check_rc(osai_tt_trace_replay(ctx, tid, 1), "trace warmup metal_add")) {
                            auto t0 = Clock::now();
                            for (int i = 0; i < iters / kTraceOps; ++i) osai_tt_trace_replay(ctx, tid, 0);
                            osai_tt_sync(ctx);
                            auto t1 = Clock::now();
                            trace_us = elapsed_us(t0, t1) / iters;
                            trace_gbps = (bytes_rw_add / (trace_us * 1e-6)) / 1e9;
                            trace_ok = true;
                        }
                    }
                    osai_tt_trace_release(ctx, tid);
                }
                if (trace_ok) {
                    std::printf("  add_bf16     (4096x4096, 96 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace %7.1f us (%6.1f GB/s) | Host %5.1f us/op\n",
                                eager_us, eager_gbps, trace_us, trace_gbps, host_us);
                } else {
                    std::printf("  add_bf16     (4096x4096, 96 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace FAILED | Host %5.1f us/op\n",
                                eager_us, eager_gbps, host_us);
                    g_failures++;
                }
            } else {
                g_failures++;
            }

            // SiLU*Mul fused SFPU kernel vs ttnn::silu + ttnn::multiply
            const double bytes_rw_silu_mul = bytes_rw_add;  // 2 read (gate, up) + 1 write (out) = 96 MB
            if (check_rc(osai_tt_metal_silu_mul_bf16(ctx, da, db, dy), "warmup metal_silu_mul") &&
                check_rc(osai_tt_swiglu_fwd(ctx, da, db, dy, 0), "warmup ttnn_silu_mul") &&
                check_rc(osai_tt_sync(ctx), "sync warmup silu_mul")) {
                auto e0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_metal_silu_mul_bf16(ctx, da, db, dy);
                auto e_enq = Clock::now();
                osai_tt_sync(ctx);
                auto e1 = Clock::now();
                double eager_us = elapsed_us(e0, e1) / iters;
                double host_us = elapsed_us(e0, e_enq) / iters;
                double eager_gbps = (bytes_rw_silu_mul / (eager_us * 1e-6)) / 1e9;

                auto b0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_swiglu_fwd(ctx, da, db, dy, 0);
                osai_tt_sync(ctx);
                auto b1 = Clock::now();
                double ttnn_us = elapsed_us(b0, b1) / iters;

                uint32_t tid = 0;
                double trace_us = 0.0, trace_gbps = 0.0;
                bool trace_ok = false;
                if (check_rc(osai_tt_trace_begin(ctx, &tid), "trace_begin metal_silu_mul")) {
                    int trc = 0;
                    for (int j = 0; j < kTraceOps; ++j) trc |= osai_tt_metal_silu_mul_bf16(ctx, da, db, dy);
                    int erc = osai_tt_trace_end(ctx, tid);
                    if (check_rc(trc, "trace record metal_silu_mul") && check_rc(erc, "trace_end metal_silu_mul")) {
                        if (check_rc(osai_tt_trace_replay(ctx, tid, 1), "trace warmup metal_silu_mul")) {
                            auto t0 = Clock::now();
                            for (int i = 0; i < iters / kTraceOps; ++i) osai_tt_trace_replay(ctx, tid, 0);
                            osai_tt_sync(ctx);
                            auto t1 = Clock::now();
                            trace_us = elapsed_us(t0, t1) / iters;
                            trace_gbps = (bytes_rw_silu_mul / (trace_us * 1e-6)) / 1e9;
                            trace_ok = true;
                        }
                    }
                    osai_tt_trace_release(ctx, tid);
                }
                if (trace_ok) {
                    std::printf("  silu_mul_bf16(4096x4096, 96 MB RW) : Eager %7.1f us (%6.1f GB/s, %4.1f%%) | Trace %7.1f us (%6.1f GB/s) | vs ttnn %7.1f us (%.2fx) | Host %5.1f us/op\n",
                                eager_us, eager_gbps, 100.0 * eager_gbps / 512.0, trace_us, trace_gbps, ttnn_us, ttnn_us / eager_us, host_us);
                } else {
                    std::printf("  silu_mul_bf16(4096x4096, 96 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace FAILED\n",
                                eager_us, eager_gbps);
                    g_failures++;
                }
            } else {
                g_failures++;
            }

            // RMSNorm fused L1-resident kernel vs ttnn::rms_norm (4096x4096, 64 MB RW)
            uint32_t sw_rms[1] = {4096};
            auto hw_rms = make_bf16_uniform(4096, 1.0f, 203);
            OsaiTtTensor* dw_rms = osai_tt_tensor_create_from_bf16(ctx, hw_rms.data(), sw_rms, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            if (dw_rms && check_rc(osai_tt_metal_rmsnorm_bf16(ctx, da, dw_rms, dy, 1e-6f), "warmup metal_rmsnorm") &&
                check_rc(osai_tt_rmsnorm_fwd(ctx, da, dw_rms, dy, 1e-6f), "warmup ttnn_rmsnorm") &&
                check_rc(osai_tt_sync(ctx), "sync warmup rmsnorm")) {
                const double bytes_rw_rms = static_cast<double>(n) * 2.0 * 2.0;  // 1 read (x) + 1 write (out) = 64 MB (+ 8KB w)
                auto e0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_metal_rmsnorm_bf16(ctx, da, dw_rms, dy, 1e-6f);
                auto e_enq = Clock::now();
                osai_tt_sync(ctx);
                auto e1 = Clock::now();
                double eager_us = elapsed_us(e0, e1) / iters;
                double host_us = elapsed_us(e0, e_enq) / iters;
                double eager_gbps = (bytes_rw_rms / (eager_us * 1e-6)) / 1e9;

                auto b0 = Clock::now();
                for (int i = 0; i < iters; ++i) osai_tt_rmsnorm_fwd(ctx, da, dw_rms, dy, 1e-6f);
                osai_tt_sync(ctx);
                auto b1 = Clock::now();
                double ttnn_us = elapsed_us(b0, b1) / iters;

                uint32_t tid = 0;
                double trace_us = 0.0, trace_gbps = 0.0;
                bool trace_ok = false;
                if (check_rc(osai_tt_trace_begin(ctx, &tid), "trace_begin metal_rmsnorm")) {
                    int trc = 0;
                    for (int j = 0; j < kTraceOps; ++j) trc |= osai_tt_metal_rmsnorm_bf16(ctx, da, dw_rms, dy, 1e-6f);
                    int erc = osai_tt_trace_end(ctx, tid);
                    if (check_rc(trc, "trace record metal_rmsnorm") && check_rc(erc, "trace_end metal_rmsnorm")) {
                        if (check_rc(osai_tt_trace_replay(ctx, tid, 1), "trace warmup metal_rmsnorm")) {
                            auto t0 = Clock::now();
                            for (int i = 0; i < iters / kTraceOps; ++i) osai_tt_trace_replay(ctx, tid, 0);
                            osai_tt_sync(ctx);
                            auto t1 = Clock::now();
                            trace_us = elapsed_us(t0, t1) / iters;
                            trace_gbps = (bytes_rw_rms / (trace_us * 1e-6)) / 1e9;
                            trace_ok = true;
                        }
                    }
                    osai_tt_trace_release(ctx, tid);
                }
                if (trace_ok) {
                    std::printf("  rmsnorm_bf16 (4096x4096, 64 MB RW) : Eager %7.1f us (%6.1f GB/s, %4.1f%%) | Trace %7.1f us (%6.1f GB/s) | vs ttnn %7.1f us (%.2fx) | Host %5.1f us/op\n",
                                eager_us, eager_gbps, 100.0 * eager_gbps / 512.0, trace_us, trace_gbps, ttnn_us, ttnn_us / eager_us, host_us);
                } else {
                    std::printf("  rmsnorm_bf16 (4096x4096, 64 MB RW) : Eager %7.1f us (%6.1f GB/s) | Trace FAILED\n",
                                eager_us, eager_gbps);
                    g_failures++;
                }
            } else {
                g_failures++;
            }
            osai_tt_tensor_destroy(dw_rms);
        }
        osai_tt_tensor_destroy(da);
        osai_tt_tensor_destroy(db);
        osai_tt_tensor_destroy(dy);
    }

    // -------------------------------------------------------------------------
    // 4. Pure Host Dispatch Latency (200 back-to-back tiny ops)
    // -------------------------------------------------------------------------
    std::printf("\n--- [4] Zero-Python Host Dispatch Latency (64x64 BF16, 200 ops) ---\n");
    {
        uint32_t s[2] = {64, 64};
        auto h = make_bf16_uniform(64 * 64, 1.0f, 301);
        OsaiTtTensor* da = osai_tt_tensor_create_from_bf16(ctx, h.data(), s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* db = osai_tt_tensor_create_from_bf16(ctx, h.data(), s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        OsaiTtTensor* dc = osai_tt_tensor_create_empty(ctx, s, 2, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
        const int n_ops = 200;
        if (da && db && dc) {
            check_rc(osai_tt_metal_add_bf16(ctx, da, db, dc), "warmup tiny metal_add");
            check_rc(osai_tt_metal_softcap_bf16(ctx, da, dc, 30.0f), "warmup tiny metal_softcap");
            check_rc(osai_tt_metal_silu_mul_bf16(ctx, da, db, dc), "warmup tiny metal_silu_mul");
            uint32_t sw_t[1] = {64};
            auto hw_t = make_bf16_uniform(64, 1.0f, 302);
            OsaiTtTensor* dw_t = osai_tt_tensor_create_from_bf16(ctx, hw_t.data(), sw_t, 1, OSAI_TT_BF16, OSAI_TT_MEM_DRAM_INTERLEAVED);
            if (dw_t) {
                check_rc(osai_tt_metal_rmsnorm_bf16(ctx, da, dw_t, dc, 1e-6f), "warmup tiny metal_rmsnorm");
                check_rc(osai_tt_rmsnorm_fwd(ctx, da, dw_t, dc, 1e-6f), "warmup tiny ttnn_rmsnorm");
            }
            check_rc(osai_tt_swiglu_fwd(ctx, da, db, dc, 0), "warmup tiny ttnn_silu_mul");
            check_rc(osai_tt_add(ctx, da, db, dc), "warmup tiny ttnn_add");
            check_rc(osai_tt_sync(ctx), "sync warmup tiny");

            auto t0 = Clock::now();
            for (int i = 0; i < n_ops; ++i) osai_tt_metal_add_bf16(ctx, da, db, dc);
            auto t1 = Clock::now();
            osai_tt_sync(ctx);
            std::printf("  tt-metalium add_bf16 dispatch      : %.2f us/op (host enqueue)\n", elapsed_us(t0, t1) / n_ops);

            auto ts0 = Clock::now();
            for (int i = 0; i < n_ops; ++i) osai_tt_metal_softcap_bf16(ctx, da, dc, 30.0f);
            auto ts1 = Clock::now();
            osai_tt_sync(ctx);
            std::printf("  tt-metalium softcap_bf16 dispatch  : %.2f us/op (host enqueue)\n", elapsed_us(ts0, ts1) / n_ops);

            auto tsm0 = Clock::now();
            for (int i = 0; i < n_ops; ++i) osai_tt_metal_silu_mul_bf16(ctx, da, db, dc);
            auto tsm1 = Clock::now();
            osai_tt_sync(ctx);
            std::printf("  tt-metalium silu_mul_bf16 dispatch : %.2f us/op (host enqueue)\n", elapsed_us(tsm0, tsm1) / n_ops);

            if (dw_t) {
                auto trn0 = Clock::now();
                for (int i = 0; i < n_ops; ++i) osai_tt_metal_rmsnorm_bf16(ctx, da, dw_t, dc, 1e-6f);
                auto trn1 = Clock::now();
                osai_tt_sync(ctx);
                std::printf("  tt-metalium rmsnorm_bf16 dispatch  : %.2f us/op (host enqueue)\n", elapsed_us(trn0, trn1) / n_ops);

                auto trb0 = Clock::now();
                for (int i = 0; i < n_ops; ++i) osai_tt_rmsnorm_fwd(ctx, da, dw_t, dc, 1e-6f);
                auto trb1 = Clock::now();
                osai_tt_sync(ctx);
                std::printf("  ttnn-cpp rms_norm dispatch         : %.2f us/op (host enqueue)\n", elapsed_us(trb0, trb1) / n_ops);
                osai_tt_tensor_destroy(dw_t);
            }

            auto tsb0 = Clock::now();
            for (int i = 0; i < n_ops; ++i) osai_tt_swiglu_fwd(ctx, da, db, dc, 0);
            auto tsb1 = Clock::now();
            osai_tt_sync(ctx);
            std::printf("  ttnn-cpp silu+mul dispatch         : %.2f us/op (host enqueue)\n", elapsed_us(tsb0, tsb1) / n_ops);

            auto t2 = Clock::now();
            for (int i = 0; i < n_ops; ++i) osai_tt_add(ctx, da, db, dc);
            auto t3 = Clock::now();
            osai_tt_sync(ctx);
            std::printf("  ttnn-cpp add dispatch              : %.2f us/op (host enqueue)\n", elapsed_us(t2, t3) / n_ops);

            uint32_t tid = 0;
            if (check_rc(osai_tt_trace_begin(ctx, &tid), "trace_begin tiny")) {
                int trc = 0;
                for (int i = 0; i < 10; ++i) trc |= osai_tt_metal_add_bf16(ctx, da, db, dc);
                int erc = osai_tt_trace_end(ctx, tid);
                if (check_rc(trc, "trace record tiny") && check_rc(erc, "trace_end tiny")) {
                    check_rc(osai_tt_trace_replay(ctx, tid, 1), "trace warmup tiny");
                    auto tr0 = Clock::now();
                    for (int i = 0; i < 20; ++i) osai_tt_trace_replay(ctx, tid, 0);
                    auto tr1 = Clock::now();
                    osai_tt_sync(ctx);
                    auto tr2 = Clock::now();
                    std::printf("  Metal Trace replay (10 ops)       : %.2f us/replay host enqueue | %.2f us/op device+host\n",
                                elapsed_us(tr0, tr1) / 20.0, elapsed_us(tr0, tr2) / 200.0);
                    // Verify trace output actually computed a + b!
                    std::vector<uint16_t> hc(64 * 64);
                    auto hf = bf16_vec_to_f32(h);
                    std::vector<float> href(hf.size());
                    for (size_t i = 0; i < hf.size(); ++i) href[i] = hf[i] + hf[i];
                    check_rc(osai_tt_tensor_download_bf16(ctx, dc, hc.data(), hc.size()), "dl trace tiny");
                    report_parity("Metal Trace replay add_bf16 verify", compute_metrics(href, bf16_vec_to_f32(hc)), 0.9999);
                } else {
                    g_failures++;
                }
                osai_tt_trace_release(ctx, tid);
            } else {
                g_failures++;
            }
        }
        osai_tt_tensor_destroy(da);
        osai_tt_tensor_destroy(db);
        osai_tt_tensor_destroy(dc);
    }

    osai_tt_destroy(ctx);
    std::printf("\n=== Summary: %d failure(s) ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
