// tests/models/ergo/ergo_pack_check.cpp - the card's forward pass on a real Ergo pack's first blocks against the CPU
// reference on the same pack (its gguf section and its experts, one expert at a time): each position's hidden row after
// those blocks, relative RMS distance and cosine. The card holds `card_mib` MiB of experts; the CPU computes the rest.
//
//     ergo_pack_check PACK BLOCKS CARD_MIB TOKEN,TOKEN,... [STEPS]
//
// STEPS: then that many more positions on the card alone (no reference), timed: the span's warm step time.
#include "ergo_reference.hpp"
#include "models/ergo/forward.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace ergo = basalt::models::ergo;

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: ergo_pack_check PACK BLOCKS CARD_MIB TOKEN,TOKEN,... [STEPS]\n");
        return 2;
    }
    std::string err;
    ergo::Pack pack;
    if (!ergo::open_pack(argv[1], pack, err)) {
        std::fprintf(stderr, "ergo_pack_check: %s\n", err.c_str());
        return 1;
    }
    const int blocks = std::atoi(argv[2]);
    const basalt::core::ModelFile::Section* sec = pack.file.find("gguf");
    basalt::GgufFile gf(argv[1], sec->offset, sec->bytes);
    ergo_ref::Reference ref(gf, pack.geo, blocks, &pack);
    ergo::Forward fwd;
    ergo::Placement pl;
    pl.card_bytes = (int64_t) std::atoll(argv[3]) << 20;
    const auto t0 = std::chrono::steady_clock::now();
    if (!fwd.load(pack, {0, blocks, true, false}, 4096, err, pl)) {
        std::fprintf(stderr, "ergo_pack_check: %s\n", err.c_str());
        return 1;
    }
    std::printf("loaded %d blocks: %.2f GiB on the card, %lld experts there, %lld on the CPU, %.1f s\n", blocks,
                fwd.device_bytes() / 1073741824.0, (long long) fwd.card_experts(), (long long) fwd.host_experts(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::stringstream ss(argv[4]);
    int pos = 0, bad = 0;
    for (std::string t; std::getline(ss, t, ',');) {
        const int32_t tok = std::atoi(t.c_str());
        std::vector<float> x;
        const auto a = std::chrono::steady_clock::now();
        if (!fwd.step(tok, pos, x, nullptr, err)) {
            std::fprintf(stderr, "ergo_pack_check: %s\n", err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        const std::vector<double> r = ref.step(tok);
        double num = 0, den = 0, dot = 0, nx = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            num += (x[i] - r[i]) * (x[i] - r[i]);
            den += r[i] * r[i];
            dot += x[i] * r[i];
            nx += (double) x[i] * x[i];
        }
        const double rel = std::sqrt(num / den), cs = dot / std::sqrt(den * nx);
        bad += !(rel < 0.05 && cs > 0.998);
        int flip = -1, same = 0, total = 0;   // the first block whose chosen experts differ from the reference's
        for (int l = pack.geo.n_dense; l < blocks; ++l) {
            std::vector<int> a(fwd.picks(l).begin(), fwd.picks(l).end()), b = ref.picked(l);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b && flip < 0) flip = l;
            for (int e : a) same += std::binary_search(b.begin(), b.end(), e);
            total += (int) a.size();
        }
        std::printf("    routing: %d/%d picks the same, first block that differs %d\n", same, total, flip);
        std::printf("pos %d token %d: rel RMS %.4f cos %.6f  (card step %.1f ms)\n", pos, tok, rel, cs, ms);
        ++pos;
    }
    std::printf("%s ergo pack check: %d blocks, %d positions\n", bad ? "FAIL" : "ok  ", blocks, pos);
    const int steps = argc == 6 ? std::atoi(argv[5]) : 0;
    if (steps > 0) {
        std::vector<double> ms;
        for (int i = 0; i < steps; ++i, ++pos) {
            std::vector<float> x;
            const auto a = std::chrono::steady_clock::now();
            if (!fwd.step((int32_t) (1000 + 37 * i), pos, x, nullptr, err)) {
                std::fprintf(stderr, "ergo_pack_check: %s\n", err.c_str());
                return 1;
            }
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(ms.begin(), ms.end());
        double sum = 0;
        for (double v : ms) sum += v;
        std::printf("speed: %d blocks, %d steps: median %.1f ms, mean %.1f ms, min %.1f ms per token\n", blocks, steps,
                    ms[ms.size() / 2], sum / ms.size(), ms.front());
    }
    return bad ? 1 : 0;
}
