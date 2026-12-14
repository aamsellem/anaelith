// tests/models/ergo/ergo_forward_parity.cpp - the card's forward pass (models/ergo/forward.hpp) against the CPU reference
// (ergo_reference.hpp) on the tiny Ergo model (tools/convert/ergo_tiny_gguf.py and its pack), position by position past
// the window: each position's top token, the KL divergence of its distribution, the logits' relative RMS distance. Then
// the same model cut in two spans (blocks [0, 2) with the embedding, [2, 4) with the head), the hidden row handed from
// one to the other as two nodes would: bitwise the whole pass's logits. Then the experts placed off the card (all of them,
// and all but the two most used of a block), the CPU computing those: against the reference as the card's are.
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
    ergo::Forward whole, first, second, host_all, host_some;
    ergo::Placement none, some;
    none.card_bytes = 0;
    none.threads = 4;
    some.card_bytes = (int64_t) 3 * 2 * pack.experts[1].blob_bytes + 3 * 4096;   // two experts a routed block
    some.threads = 4;
    const int cut = g.n_layers / 2;
    if (!whole.load(pack, {}, 64, err) || !first.load(pack, {0, cut, true, false}, 64, err) ||
        !second.load(pack, {cut, -1, false, true}, 64, err) || !host_all.load(pack, {}, 64, err, none) ||
        !host_some.load(pack, {}, 64, err, some)) {
        std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
        return 1;
    }
    const int32_t toks[] = {2, 40, 77, 101, 5, 200, 33, 64, 9, 150, 151, 152};
    int agree = 0, n = 0, split_bad = 0, host_agree = 0;
    double kl_sum = 0, worst_rel = 0, host_kl = 0;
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
        for (ergo::Forward* f : {&host_all, &host_some}) {
            std::vector<float> hx, hl;
            if (!f->step(t, n, hx, &hl, err)) {
                std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
                return 1;
            }
            const double mr = *std::max_element(rl.begin(), rl.end()), mh = *std::max_element(hl.begin(), hl.end());
            double zr = 0, zh = 0, kl = 0;
            for (size_t i = 0; i < V; ++i) zr += std::exp(rl[i] - mr), zh += std::exp(hl[i] - mh);
            for (size_t i = 0; i < V; ++i) {
                const double pr = std::exp(rl[i] - mr) / zr, ph = std::exp(hl[i] - mh) / zh;
                kl += pr * (std::log(pr) - std::log(ph));
            }
            host_kl += kl;
            host_agree += std::max_element(rl.begin(), rl.end()) - rl.begin() == std::max_element(hl.begin(), hl.end()) - hl.begin();
        }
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
    // the same 12 tokens read as prompt chunks of 5 (rows through each block together), on the card alone and with
    // the CPU taking most experts: the last row's logits against the one-token pass's
    int chunk_bad = 0;
    for (ergo::Placement* pl : {(ergo::Placement*) nullptr, &some}) {
        ergo::Forward cf;
        if (!cf.load(pack, {}, 64, err, pl ? *pl : ergo::Placement{})) {
            std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> cx, cl, wl;
        for (int c0 = 0; c0 < 12; c0 += 5) {
            const int rows = std::min(5, 12 - c0);
            if (!cf.prefill(toks + c0, rows, c0, cx, c0 + rows == 12 ? &cl : nullptr, err)) {
                std::fprintf(stderr, "ergo_forward_parity: %s\n", err.c_str());
                return 1;
            }
        }
        ergo::Forward one;
        one.load(pack, {}, 64, err, pl ? *pl : ergo::Placement{});
        std::vector<float> ox;
        for (int t = 0; t < 12; ++t) one.step(toks[t], t, ox, t == 11 ? &wl : nullptr, err);
        double num = 0, den = 0;
        for (size_t i = 0; i < wl.size(); ++i) num += (cl[i] - wl[i]) * (cl[i] - wl[i]), den += wl[i] * wl[i];
        const bool same_top = std::max_element(cl.begin(), cl.end()) - cl.begin() == std::max_element(wl.begin(), wl.end()) - wl.begin();
        std::printf("prompt in chunks of 5 (%s): last row's logits rel RMS %.2e against one token a step, top-1 %s\n",
                    pl ? "CPU experts" : "card", std::sqrt(num / den), same_top ? "same" : "DIFFERS");
        chunk_bad += !(same_top && std::sqrt(num / den) < 0.02);
    }
    const bool ok = chunk_bad == 0 && agree == n && kl_sum / n < 1e-3 && worst_rel < 0.05 && split_bad == 0 &&
                    host_agree >= 2 * n - 2 && host_kl / (2 * n) < 1e-3;   // the CPU's Q8_K rounding may flip a near tie
    std::printf("experts off the card (all; all but two a block: %lld on the card, %lld on the CPU): top-1 %d/%d, mean KL %.2e\n",
                (long long) host_some.card_experts(), (long long) host_some.host_experts(), host_agree, 2 * n,
                host_kl / (2 * n));
    std::printf("%s ergo forward vs reference: top-1 %d/%d, mean KL %.2e, worst logits rel RMS %.3g; two spans %s\n",
                ok ? "ok  " : "FAIL", agree, n, kl_sum / n, worst_rel, split_bad ? "DIFFER" : "bitwise the whole pass");
    std::printf("card bytes: whole %.1f MiB\n", whole.device_bytes() / 1048576.0);
    return ok ? 0 : 1;
}
