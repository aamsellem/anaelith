// tests/models/ergo/ergo_forward_parity.cpp - the card's forward pass (models/ergo/forward.hpp) against the CPU reference
// (ergo_reference.hpp) on the tiny Ergo model (tools/convert/ergo_tiny_gguf.py and its pack), position by position past
// the window: each position's top token, the KL divergence of its distribution, the logits' relative RMS distance. Then
// the same model cut in two spans (blocks [0, 2) with the embedding, [2, 4) with the head), the hidden row handed from
// one to the other as two nodes would: bitwise the whole pass's logits.
//
//     ergo_forward_parity TINY.gguf TINY.basalt
#include "ergo_reference.hpp"
#include "models/ergo/forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ergo = basalt::models::ergo;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: ergo_forward_parity TINY.gguf TINY.basalt\n");
        return 2;
    }
    std::string err;
    basalt::GgufFile gf(argv[1]);
    ergo::Geometry g;
    ergo::Pack pack;
    if (!ergo_ref::geometry_of(gf, g, err) || !ergo::open_pack(argv[2], pack, err)) {
        std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
        return 1;
    }
    ergo_ref::Reference ref(gf, g);
    ergo::Forward whole, first, second;
    const int cut = g.n_layers / 2;
    if (!whole.load(pack, {}, 64, err) || !first.load(pack, {0, cut, true, false}, 64, err) ||
        !second.load(pack, {cut, -1, false, true}, 64, err)) {
        std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
        return 1;
    }
    const int32_t toks[] = {2, 40, 77, 101, 5, 200, 33, 64, 9, 150, 151, 152};
    int agree = 0, n = 0, split_bad = 0;
    double kl_sum = 0, worst_rel = 0;
    for (int32_t t : toks) {
        std::vector<double> rl;
        ref.step(t, &rl);
        std::vector<float> x, x2, gl, sl;
        if (!whole.step(t, n, x, &gl, err) || !first.step(t, n, x2, nullptr, err) || !second.step(t, n, x2, &sl, err)) {
            std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
            return 1;
        }
        if (std::memcmp(gl.data(), sl.data(), gl.size() * 4) != 0) ++split_bad;
        const size_t V = rl.size();
        const size_t tr = (size_t) (std::max_element(rl.begin(), rl.end()) - rl.begin());
        const size_t tg = (size_t) (std::max_element(gl.begin(), gl.end()) - gl.begin());
        agree += tr == tg;
        double mr = *std::max_element(rl.begin(), rl.end()), mg = *std::max_element(gl.begin(), gl.end());
        double zr = 0, zg = 0, num = 0, den = 0;
        for (size_t i = 0; i < V; ++i) {
            zr += std::exp(rl[i] - mr);
            zg += std::exp(gl[i] - mg);
            num += (gl[i] - rl[i]) * (gl[i] - rl[i]);
            den += rl[i] * rl[i];
        }
        double kl = 0;
        for (size_t i = 0; i < V; ++i) {
            const double pr = std::exp(rl[i] - mr) / zr, pg = std::exp(gl[i] - mg) / zg;
            kl += pr * (std::log(pr) - std::log(pg));
        }
        kl_sum += kl;
        worst_rel = std::max(worst_rel, std::sqrt(num / den));
        std::printf("pos %2d token %3d  ref top %3zu  card top %3zu  KL %.2e\n", n, t, tr, tg, kl);
        ++n;
    }
    const bool ok = agree == n && kl_sum / n < 1e-3 && worst_rel < 0.05 && split_bad == 0;
    std::printf("%s ergo forward vs reference: top-1 %d/%d, mean KL %.2e, worst logits rel RMS %.3g; two spans %s\n",
                ok ? "ok  " : "FAIL", agree, n, kl_sum / n, worst_rel, split_bad ? "DIFFER" : "bitwise the whole pass");
    std::printf("card bytes: whole %.1f MiB\n", whole.device_bytes() / 1048576.0);
    return ok ? 0 : 1;
}
