// tests/models/ergo/ergo_cpu_bench.cpp - the CPU's routed experts as a decode token meets them: per block, 8 experts of
// one token's input on the HostExperts thread pool, real blobs mapped from a pack. A working set of the first E experts of
// blocks [A, B) stays small enough to sit in RAM, read once to warm it; the timed tokens pick 8 of them at random.
//
//     ergo_cpu_bench PACK A B E TOKENS THREADS [K]    prints µs per expert and GB/s of expert bytes (K: the CPU's experts a
//                                                 block, 8 by default; a decode gives it 4 to 5 when the card holds some)
#include "models/ergo/host_experts.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace ergo = basalt::models::ergo;

int main(int argc, char** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: ergo_cpu_bench PACK A B E TOKENS THREADS\n");
        return 2;
    }
    std::string err;
    ergo::Pack p;
    if (!ergo::open_pack(argv[1], p, err)) {
        std::fprintf(stderr, "ergo_cpu_bench: %s\n", err.c_str());
        return 1;
    }
    const int a = std::atoi(argv[2]), b = std::atoi(argv[3]), E = std::atoi(argv[4]), T = std::atoi(argv[5]);
    ergo::HostExperts h;
    if (!h.open(p, a, b, std::atoi(argv[6]), err)) {
        std::fprintf(stderr, "ergo_cpu_bench: %s\n", err.c_str());
        return 1;
    }
    const int n = p.geo.n_embd, k = 8;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n), y((size_t) k * n);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids((size_t) k);
    const int kc = argc == 8 ? std::atoi(argv[7]) : 8;
    bool host[8];
    for (int j = 0; j < 8; ++j) host[j] = j < kc;
    uint64_t bytes = 0;
    for (int l = a; l < b; ++l)   // warm the working set: every expert once
        for (int e0 = 0; e0 < E; e0 += k) {
            for (int j = 0; j < k; ++j) ids[(size_t) j] = (e0 + j) % E;
            h.run(l, ids.data(), host, k, x.data(), y.data());
        }
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t)
        for (int l = a; l < b; ++l) {
            std::vector<int> pool((size_t) E);
            for (int e = 0; e < E; ++e) pool[(size_t) e] = e;
            for (int j = 0; j < k; ++j) {
                std::uniform_int_distribution<int> u(j, E - 1);
                std::swap(pool[(size_t) j], pool[(size_t) u(rng)]);
                ids[(size_t) j] = pool[(size_t) j];
            }
            h.run(l, ids.data(), host, k, x.data(), y.data());
            bytes += (uint64_t) kc * p.experts[(size_t) l].blob_bytes;
        }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double experts = (double) T * (b - a) * kc;
    std::printf("ergo_cpu_bench: %d tokens x %d blocks x %d experts: %.1f us per expert, %.1f GB/s, %.2f ms per block\n", T,
                b - a, kc, s * 1e6 / experts, bytes / s / 1e9, s * 1e3 / ((double) T * (b - a)));
    return 0;
}
