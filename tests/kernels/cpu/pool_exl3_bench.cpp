// tests/kernels/cpu/pool_exl3_bench.cpp - the expert pool on a layer's few off-card EXL3 experts, as a window sends them:
// batches of N experts (N = 1..4) of 1 or 2 tokens over an arena past the caches, one batch every GAP us, a pause every
// 19 layers (a two-node run's other half). Prints each setting's ms a layer and the pool's rate.
//   pool_exl3_bench [workers ...]
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    constexpr int H = 1536, FF = 7168, kLayers = 19, kWindows = 60;
    const int type = cpu::kExl3TypeBase + 6;   // 3.0 bpw
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, H, FF, f, err)) { std::printf("native_fmt: %s\n", err.c_str()); return 1; }
    cpu::native_fmt_gateless(f, 16.f);
    const int n_exp = 400;
    std::vector<uint8_t> arena((size_t) n_exp * f.bytes);
    std::mt19937_64 rng(5);
    for (size_t i = 0; i + 8 <= arena.size(); i += 8) { const uint64_t v = rng(); std::memcpy(arena.data() + i, &v, 8); }
    // the scale vectors: +-1 in fp16
    for (int e = 0; e < n_exp; ++e) {
        uint16_t* v = (uint16_t*) (arena.data() + (size_t) (e + 1) * f.bytes - f.tail);
        for (size_t i = 0; i < f.tail / 2; ++i) v[i] = rng() & 1 ? 0x3c00 : 0xbc00;
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> x(8, std::vector<float>(H));
    for (auto& r : x) for (float& v : r) v = nd(rng);
    std::vector<std::vector<float>> out(32, std::vector<float>(H));
    std::vector<int> workers;
    for (int i = 1; i < argc; ++i) workers.push_back(std::atoi(argv[i]));
    if (workers.empty()) workers = {7, 11, 15, 19, 23};
    for (const int w : workers) {
        cpu::ExpertPool pool(w, cpu::PoolAffinity::Auto);
        std::printf("%2d workers:", w);
        double all_b = 0, all_s = 0;
        for (const int nb : {1, 2, 3, 4}) {
            double sum = 0, worst = 0; int at = 0;
            for (int win = 0; win < kWindows; ++win) {
                for (int l = 0; l < kLayers; ++l) {
                    cpu::ExpertJobMulti j[4];
                    for (int e = 0; e < nb; ++e) {
                        j[e].blob = arena.data() + (size_t) (at = (at + 37) % n_exp) * f.bytes;
                        j[e].nt = 1 + (e & 1);
                        for (int t = 0; t < j[e].nt; ++t) j[e].nact[t] = x[(size_t) (e * 2 + t)].data(), j[e].out[t] = out[(size_t) (e * 2 + t)].data();
                    }
                    const auto t0 = Clock::now();
                    pool.run_split_multi_native(f, j, nb, true);
                    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                    if (win > 2) sum += s, worst = std::max(worst, s);
                    const auto until = Clock::now() + std::chrono::microseconds(400);
                    while (Clock::now() < until) {}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(12));
            }
            const int n = (kWindows - 3) * kLayers;
            std::printf("  %d: %.3f ms %4.1f GB/s", nb, sum * 1e3 / n, nb * (double) f.bytes * n / sum / 1e9);
            all_b += nb * (double) f.bytes * n, all_s += sum;
        }
        uint64_t h = 1469598103934665603ull;   // the outputs' bits, for a comparison between builds
        for (int e = 0; e < 40; ++e) {
            cpu::ExpertJobMulti j[4];
            for (int k = 0; k < 4; ++k) {
                j[k].blob = arena.data() + (size_t) (4 * e + k) * f.bytes;
                j[k].nt = 1 + (k & 3);
                for (int t = 0; t < j[k].nt; ++t) j[k].nact[t] = x[(size_t) (k + t)].data(), j[k].out[t] = out[(size_t) (k * 4 + t)].data();
            }
            pool.run_split_multi_native(f, j, 4, true);
            for (int k = 0; k < 4; ++k)
                for (int t = 0; t < j[k].nt; ++t)
                    for (int i = 0; i < H; ++i) { uint32_t b; std::memcpy(&b, &j[k].out[t][i], 4); h = (h ^ b) * 1099511628211ull; }
        }
        std::printf("  | all %.1f GB/s  outputs %016llx\n", all_b / all_s / 1e9, (unsigned long long) h);
        std::fflush(stdout);
    }
    return 0;
}
