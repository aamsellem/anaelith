// tests/models/ergo/ergo_reference_main.cpp - the CPU reference (ergo_reference.hpp) over a GGUF: each position's logits
// for a token list, to compare with another implementation's on the same file.
//
//     ergo_reference FILE.gguf 2,40,77,... OUT.f32      writes [tokens][vocab] FP32 logits, prints each position's top token
#include "ergo_reference.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: ergo_reference FILE.gguf TOKEN,TOKEN,... OUT.f32\n");
        return 2;
    }
    basalt::GgufFile f(argv[1]);
    ergo_ref::Geometry g;
    std::string err;
    if (!ergo_ref::geometry_of(f, g, err)) {
        std::fprintf(stderr, "ergo_reference: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> toks;
    std::stringstream ss(argv[2]);
    for (std::string t; std::getline(ss, t, ',');) toks.push_back(std::atoi(t.c_str()));
    ergo_ref::Reference ref(f, g);
    FILE* out = std::fopen(argv[3], "wb");
    if (!out) return 1;
    for (size_t i = 0; i < toks.size(); ++i) {
        std::vector<double> logits;
        ref.step(toks[i], &logits);
        std::vector<float> lf(logits.begin(), logits.end());
        std::fwrite(lf.data(), 4, lf.size(), out);
        const size_t top = (size_t) (std::max_element(lf.begin(), lf.end()) - lf.begin());
        std::printf("pos %zu token %d top %zu logit %.5f experts(l1)", i, toks[i], top, lf[top]);
        for (int e : ref.picked(1)) std::printf(" %d", e);
        std::printf("\n");
    }
    std::fclose(out);
    return 0;
}
