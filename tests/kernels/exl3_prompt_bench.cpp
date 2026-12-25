// tests/kernels/exl3_prompt_bench.cpp - one prompt layer of Mistral 5 Flash's EXL3 experts (512 of 1,536 -> 7,168, 10 a row), random trellis
// bits: prefill::exl3::experts against the products of matrices rebuilt whole (exl3_dequant_*_mxfp8_batch, moe_mxfp8::run). Prints both
// times and both distances from an FP32 result on the host; fails when the first way is further from it. Exit 77 without a GPU.
//
//     build/exl3_prompt_bench [rows] [k2: twice the bits a weight] [experts a batch] [skew: 1 even, 2 or 3 as a router spreads its rows]
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/exl3_experts.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {
double from_f16(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const double v = e ? std::ldexp(1024 + f, e - 25) : std::ldexp(f, -24);
    return h >> 15 ? -v : v;
}
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) std::printf("out of memory\n"), std::exit(1);
    cudaMemset(p, 0, n * sizeof(T));
    return (T*) p;
}
template <class T>
T* dev(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
double ms(const std::function<void()>& f) {
    double best = 1e9;
    for (int i = 0; i < 6; ++i) {
        cudaDeviceSynchronize();
        const auto t = std::chrono::steady_clock::now();
        f();
        cudaDeviceSynchronize();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
}  // namespace

int main(int argc, char** argv) {
    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < 1) return 77;
    const int R = argc > 1 ? std::atoi(argv[1]) : 8192, k2 = argc > 2 ? std::atoi(argv[2]) : 6, B = argc > 3 ? std::atoi(argv[3]) : 32;
    const double skew = argc > 4 ? std::atof(argv[4]) : 2.5;
    const int NE = 512, LT = 1536, F = 7168, KU = 10, type = bk::cpu::kExl3TypeBase + k2;
    const int64_t P = (int64_t) R * KU;
    const float cap = 16.0f;
    bk::NativeExpertLayout L = bk::exl3_expert_layout(type, type, LT, F);
    bk::native_expert_gateless(L, cap);
    std::mt19937 rng(3);
    std::vector<uint8_t> h(L.bytes);
    for (auto& b : h) b = (uint8_t) rng();
    // [suh_up svh_up 0 0 suh_down svh_down]: scales of either sign near one, the up's outputs about one in RMS
    for (size_t i = 0, at = L.bytes - bk::cpu::exl3_vec_bytes(LT, F); i < 3 * (size_t) (LT + F); ++i) {
        const bool up_out = i >= (size_t) LT && i < (size_t) (LT + F);
        const uint16_t v = (uint16_t) ((up_out ? 0x2800 : 0x3c00) - (rng() & 0x1ff) + ((rng() & 1) << 15));
        h[at + 2 * i] = (uint8_t) v, h[at + 2 * i + 1] = (uint8_t) (v >> 8);
    }
    std::vector<const void*> tab(NE);
    for (int e = 0; e < NE; ++e) tab[e] = e < 256 ? (const void*) dev(h) : tab[e - 256];   // more places than the L2 holds
    const void* const* dtab = dev(tab);
    // the pairs by expert; expert 0's few first ones are checked against the host
    std::uniform_real_distribution<double> uni(0., 1.);
    std::vector<int32_t> ids(P), bounds(NE + 1, 0), tok(P), dst(P);
    for (auto& i : ids) i = (int32_t) ((int) (std::pow(uni(rng), skew) * NE) * 181 % NE);   // 181: the busy ones apart
    for (int32_t i : ids) ++bounds[i + 1];
    for (int e = 0; e < NE; ++e) bounds[e + 1] += bounds[e];
    std::vector<int32_t> at(bounds.begin(), bounds.end() - 1);
    for (int64_t p = 0; p < P; ++p) tok[at[ids[p]]] = (int32_t) (p / KU), dst[at[ids[p]]++] = (int32_t) p;
    std::vector<float> x((size_t) R * LT);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const int32_t *db = dev(bounds), *dt = dev(tok), *dd = dev(dst);
    const float* lat = dev(x);
    auto* blk = dev<int32_t>(NE + 1);
    auto* w = dev<uint8_t>((size_t) B * bk::exl3_mxfp8_matrix_bytes(F, LT) + 256);
    auto *act = dev<uint8_t>(mx::act_bytes(P, LT)), *hid = dev<uint8_t>(mx::act_bytes(P, F));
    auto* out = dev<float>((size_t) P * LT);
    cudaStream_t st = nullptr;
    const auto whole = [&] {   // each matrix rebuilt in MXFP8, then the grouped products
        mx::quantize_tokens(lat, R, LT, LT, act, st);
        for (int e = 0; e < NE; e += B) {
            const int nb = std::min(B, NE - e);
            mx::plan_blocks(db + e, nb, blk, st);
            bk::exl3_dequant_gu_mxfp8_batch(L, dtab + e, db + e, w, nb, st);
            mx::Product u;
            u.base = w, u.stride = bk::exl3_mxfp8_matrix_bytes(F, LT), u.w_rows = F, u.w_cols = LT, u.n = nb;
            u.act = act, u.act_rows = R, u.bounds = db + e, u.blk_off = blk, u.blocks = mx::max_blocks(P, nb);
            u.ids = dt, u.relu2_act = hid, u.relu2_rows = P, u.relu2_cap = cap;
            mx::run(u, st);
            bk::exl3_dequant_down_mxfp8_batch(L, dtab + e, db + e, w, nb, st);
            u.w_rows = LT, u.w_cols = F, u.act = hid, u.act_rows = P, u.ids = nullptr, u.relu2_act = nullptr;
            u.dst_ids = dd, u.dst = out, u.ld_dst = LT;
            mx::run(u, st);
        }
    };
    const auto rows = [&] {
        for (int e = 0; e < NE; e += B) {
            basalt::prefill::exl3::Batch b;
            b.L = &L, b.n = std::min(B, NE - e), b.blobs = dtab + e, b.bounds = db + e, b.blk = blk, b.tok = dt, b.dst_ids = dd;
            b.lat = lat, b.out = out, b.pairs = P, b.in = act, b.hidden = hid;
            basalt::prefill::exl3::experts(b, st);
        }
    };
    // pairs of the least and the most used expert in FP32 on the host
    std::vector<float> up((size_t) F * LT), dn(up.size());
    {
        auto* f16 = dev<uint16_t>(up.size());
        std::vector<uint16_t> t(up.size());
        bk::exl3_dequant_gu_f16(L, tab[0], f16, st), cudaMemcpy(t.data(), f16, t.size() * 2, cudaMemcpyDeviceToHost);
        std::transform(t.begin(), t.end(), up.begin(), [](uint16_t v) { return (float) from_f16(v); });
        bk::exl3_dequant_down_f16(L, tab[0], f16, st), cudaMemcpy(t.data(), f16, t.size() * 2, cudaMemcpyDeviceToHost);
        std::transform(t.begin(), t.end(), dn.begin(), [](uint16_t v) { return (float) from_f16(v); });
        cudaFree(f16);
    }
    std::vector<int> probe;
    int few = 0, most = 0;
    for (int e = 0; e < NE; ++e) {
        const auto n = [&](int j) { return bounds[j + 1] - bounds[j]; };
        if (n(e) > 0 && (n(few) == 0 || n(e) < n(few))) few = e;
        if (n(e) > n(most)) most = e;
    }
    for (int e : {few, most})
        for (int p = std::max(bounds[e], bounds[e + 1] - 12); p < bounds[e + 1]; ++p) probe.push_back(p);
    std::vector<float> ref(probe.size() * LT), hh((size_t) F);
    for (size_t k = 0; k < probe.size(); ++k) {
        const float* v = x.data() + (size_t) tok[probe[k]] * LT;
        for (int r = 0; r < F; ++r) {
            float y = 0;
            for (int c = 0; c < LT; ++c) y += up[(size_t) r * LT + c] * v[c];
            const float t = std::max(cap * std::tanh(y / cap), 0.f);
            hh[r] = t * t;
        }
        for (int r = 0; r < LT; ++r) {
            float y = 0;
            for (int c = 0; c < F; ++c) y += dn[(size_t) r * F + c] * hh[c];
            ref[k * LT + r] = y;
        }
    }
    const auto apart = [&] {
        std::vector<float> got((size_t) P * LT);
        cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost);
        double d = 0, r = 0;
        for (size_t k = 0; k < probe.size(); ++k)
            for (int c = 0; c < LT; ++c) {
                const double t = ref[k * LT + c], o = got[(size_t) dst[probe[k]] * LT + c];
                d += (o - t) * (o - t), r += t * t;
            }
        return std::sqrt(d / r);
    };
    const double t_whole = ms(whole), e_whole = apart();
    cudaMemset(out, 0, (size_t) P * LT * 4);
    const double t_rows = ms(rows), e_rows = apart();
    std::printf("%d rows, %g bits a weight, %d experts a batch, skew %g: a layer in %.2f ms with the matrices rebuilt, %.2f with exl3::experts; from the FP32 "
                "result %.4f and %.4f (relative RMS)\n", R, k2 / 2., B, skew, t_whole, t_rows, e_whole, e_rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return std::printf("CUDA: %s\n", cudaGetErrorString(e)), 1;
    return e_rows < 1.15 * e_whole ? 0 : 1;
}
