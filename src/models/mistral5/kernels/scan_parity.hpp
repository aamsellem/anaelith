// src/models/mistral5/kernels/scan_parity.hpp - bitwise prompt state and readout over repeated ring turns.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <algorithm>
#include <cstring>
#include <tuple>

namespace basalt::models::mistral5::kernel_test {

inline bool test_scan_bits() {
    constexpr int R = 129;
    Rng rng(87);
    const auto data = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = (rng.unit() - 0.5f) * scale;
        return dev(v);
    };
    const uint64_t outputs[] = {0x921ecac5861ad011ull, 0x428d7b34e39a056cull, 0xa977fb72d9c8b655ull, 0x06ce4ed0568c1fe6ull};
    const uint64_t states[] = {0xd6cb66eb876d07f5ull, 0x0363adaf6a93edd0ull, 0xbbf3f2d2b58798caull, 0x498f8d4f71a0edbdull};
    bool ok = true;
    for (int n = 1; n <= 4; ++n) {
        GdpShape g;
        g.n = n;
        const int lab = g.heads * (1 + n + g.rec_n()), cols = g.out_cols();
        const size_t count = (size_t) cols * kGdpK;
        float* conv = data((size_t) R * g.conv_cols(), 0.125f);
        float* ab = data((size_t) R * lab, 1.f);
        float* state = data(count, 0.0625f);
        float* split = zeros<float>(count);
        cudaMemcpy(split, state, count * sizeof(float), cudaMemcpyDeviceToDevice);
        float* out = zeros<float>((size_t) R * cols);
        gdp_gram(conv, g.conv_cols(), ab, lab, R, g, nullptr);
        gdp_scan_prompt(conv, g.conv_cols(), ab, lab, state, state, R, g, out, nullptr);
        const auto y = host(out, (size_t) R * cols), s = host(state, count);
        const auto hy = fnv1a64(y.data(), y.size() * sizeof(float)), hs = fnv1a64(s.data(), s.size() * sizeof(float));
        ok &= hy == outputs[n - 1] && hs == states[n - 1];
        // Exercise both sides of the first ring wrap, including a separate destination for the state.
        for (int cut : {7, 8, 9, 63}) {
            cudaMemset(out, 0xff, y.size() * sizeof(float));
            gdp_scan_prompt(conv, g.conv_cols(), ab, lab, split, state, cut, g, out, nullptr);
            gdp_scan_prompt(conv + cut * g.conv_cols(), g.conv_cols(), ab + cut * lab, lab, state, state, R - cut, g,
                            out + cut * cols, nullptr);
            ok &= host(out, y.size()) == y && host(state, count) == s;
        }
        cudaFree(split);
        cudaFree(conv), cudaFree(ab), cudaFree(state), cudaFree(out);
    }
    return ok;
}

// gdp_scan_tc against gdp_gram and gdp_scan_prompt on a strided slice: strips of several sizes, both block shapes, the tails
// around its 64-row floor (under it, the same kernels and the same bits), and the state in place.
inline bool test_scan_tc(bool bench, int heads) {
    GdpShape g;
    g.heads = heads;
    const int64_t cc = g.conv_cols(), ld = cc + g.out_cols(), lab = (int64_t) g.heads * (1 + g.n + g.rec_n());
    const size_t count = (size_t) g.out_cols() * kGdpK, strip = 4ull * g.heads * 21264u;   // 64 rows' blocks
    const auto inputs = [&](int rows, float*& conv, float*& ab, float*& state) {
        std::vector<float> x = seeded_uniform((size_t) rows * ld, -1.f, 1.f, 91), a = seeded_uniform((size_t) rows * lab, 0.f, 1.f, 92);
        for (int r = 0; r < rows; ++r) {
            for (int v = 0; v < g.heads * (1 + g.n); ++v) {   // each q and k a unit vector
                float* p = &x[(size_t) r * ld + (size_t) v * kGdpK];
                float ss = 0.f;
                for (int c = 0; c < kGdpK; ++c) ss += p[c] * p[c];
                for (int c = 0; c < kGdpK; ++c) p[c] /= std::sqrt(ss);
            }
            for (int h = 0; h < g.heads; ++h) {   // decays near 1, a few that forget everything
                float& d = a[(size_t) r * lab + h];
                d = (r * 7 + h) % 211 == 3 ? 0.f : 0.85f + 0.149f * d;
            }
        }
        conv = dev(x), ab = dev(a), state = dev(seeded_uniform(count, -0.03f, 0.03f, 93));
    };
    const auto apart = [](const std::vector<float>& a, const std::vector<float>& b) {   // relative RMS
        double d = 0, n = 0;
        for (size_t i = 0; i < a.size(); ++i) d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), n += (double) a[i] * a[i];
        return std::sqrt(d / n);
    };
    bool ok = true;
    for (const auto& [rows, vtile, strips] : {std::tuple{63, 32, 8}, {64, 16, 1}, {65, 32, 8}, {1073, 16, 1}, {1073, 32, 5}, {1088, 32, 17}}) {
        float *conv, *ab, *state;
        inputs(rows, conv, ab, state);
        float *raw = zeros<float>((size_t) rows * lab), *sr = zeros<float>(count), *st = zeros<float>(count);
        cudaMemcpy(raw, ab, (size_t) rows * lab * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(st, state, count * 4, cudaMemcpyDeviceToDevice);
        const size_t cells = (size_t) rows * g.out_cols();
        float *yr = zeros<float>(cells), *yt = zeros<float>(cells);
        auto* scratch = zeros<uint8_t>(strip * strips);
        gdp_gram(conv, ld, ab, lab, rows, g, nullptr);
        gdp_scan_prompt(conv, ld, ab, lab, state, sr, rows, g, yr, nullptr);
        gdp_scan_tc(conv, ld, raw, lab, st, st, rows, g, yt, nullptr, scratch, strip * strips, nullptr, nullptr, vtile);
        const double ey = apart(host(yr, cells), host(yt, cells)), es = apart(host(sr, count), host(st, count));
        std::printf("gdp_scan_tc %d rows, %d values a block: output %.2e, state %.2e from gdp_scan_prompt\n", rows, vtile, ey, es);
        ok &= rows < 64 ? ey == 0 && es == 0 : ey < 5e-3 && es < 5e-3;   // (a NaN fails)
        cudaFree(scratch);
        for (float* p : {conv, ab, state, raw, sr, st, yr, yt}) cudaFree(p);
    }
    // q and k straight from the projection: the bits of gdp_conv_prompt and the scan after it, whatever the strips, with the
    // history under the output and the blocks after it as a session lays them
    for (const auto& [rows, strips] : {std::pair{64, 2}, {201, 2}, {1073, 5}, {1088, 17}}) {
        const std::vector<float> x = seeded_uniform((size_t) rows * ld, -1.f, 1.f, 94), a = seeded_uniform((size_t) rows * lab, -2.f, 2.f, 95);
        float *w = dev(seeded_uniform((size_t) cc * 4, -0.5f, 0.5f, 96)), *al = dev(seeded_uniform(g.heads, -4.f, -2.f, 97));
        float* dt = dev(seeded_uniform(g.heads, -1.f, 1.f, 98));
        const auto past = seeded_uniform((size_t) 3 * cc, -1.f, 1.f, 99), s0 = seeded_uniform(count, -0.03f, 0.03f, 93);
        const size_t cells = (size_t) rows * g.out_cols();
        std::vector<float> y[2], s[2], p[2];
        for (int raw = 0; raw < 2; ++raw) {
            float *proj = dev(x), *ab = dev(a), *st = dev(s0), *cst = dev(past);
            float* out = zeros<float>(std::max((size_t) g.history_floats(rows), cells + strip * strips / sizeof(float)));
            void* scratch = out + cells;
            ok &= gdp_scan_tc_takes(rows, g, w, scratch, strip * strips);
            gdp_conv_prompt(proj, ld, w, cst, rows, g, out, ab, lab, al, dt, nullptr, raw != 0);
            gdp_scan_tc(proj, ld, ab, lab, st, st, rows, g, out, nullptr, scratch, strip * strips, raw ? w : nullptr, out);
            y[raw] = host(out, cells), s[raw] = host(st, count), p[raw] = host(cst, past.size());
            for (float* d : {proj, ab, st, cst, out}) cudaFree(d);
        }
        const auto same = [](const std::vector<float>& u, const std::vector<float>& v) { return std::memcmp(u.data(), v.data(), u.size() * 4) == 0; };
        const bool eq = same(y[0], y[1]) && same(s[0], s[1]) && same(p[0], p[1]) && std::isfinite(y[1][0]);
        if (!eq) std::printf("gdp_scan_tc from the projection, %d rows: output %.2e, state %.2e apart\n", rows, apart(y[0], y[1]), apart(s[0], s[1]));
        ok &= eq;
        for (float* d : {w, al, dt}) cudaFree(d);
    }
    if (bench) {
        constexpr int rows = 8192;
        float *conv, *ab, *state;
        inputs(rows, conv, ab, state);
        float* out = zeros<float>((size_t) rows * g.out_cols());
        const size_t room = 33ull << 20;
        auto* scratch = zeros<uint8_t>(room);
        const auto tc = [&](int v) { return time_us([&] { gdp_scan_tc(conv, ld, ab, lab, state, state, rows, g, out, nullptr, scratch, room, nullptr, nullptr, v); }, 10); };
        const double t16 = tc(16), t32 = tc(32);
        const double fp32 = time_us([&] {
            gdp_gram(conv, ld, ab, lab, rows, g, nullptr);
            gdp_scan_prompt(conv, ld, ab, lab, state, state, rows, g, out, nullptr);
        }, 10);
        float *w = dev(seeded_uniform((size_t) cc * 4, -0.5f, 0.5f, 96)), *zero = zeros<float>((size_t) 3 * cc), *hist = zeros<float>(g.history_floats(rows));
        float *al = zeros<float>(g.heads), *dt = zeros<float>(g.heads);
        for (const bool raw : {false, true})
            std::printf("bench %d rows x %d heads: gdp_conv_prompt and gdp_scan_tc %s: %.0f us\n", rows, g.heads, raw ? "from the projection" : "apart", time_us([&] {
                gdp_conv_prompt(conv, ld, w, zero, rows, g, hist, ab, lab, al, dt, nullptr, raw);
                gdp_scan_tc(conv, ld, ab, lab, state, state, rows, g, out, nullptr, scratch, room, raw ? w : nullptr, hist);
            }, 10));
        for (float* d : {w, zero, hist, al, dt}) cudaFree(d);
        std::printf("bench %d rows x %d heads: gdp_gram and gdp_scan_prompt %.0f us, gdp_scan_tc %.0f (16 values a block), %.0f (32)\n", rows,
                    g.heads, fp32, t16, t32);
        cudaFree(scratch);
        for (float* p : {conv, ab, state, out}) cudaFree(p);
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
