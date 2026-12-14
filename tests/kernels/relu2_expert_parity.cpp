// tests/kernels/relu2_expert_parity.cpp - gate-less ReLU^2 experts (native_fmt_relu2) on the CPU tier at Ergo's expert
// geometry (hidden 8192, FF 4096): IQ2_XXS up with IQ2_XXS or Q2_K down.
//
//     build/relu2_expert_parity            the checks (CPU only)
//     build/relu2_expert_parity --bench    the checks, then a single-thread microbench line per pair
//     build/relu2_expert_parity --gpu      also the card's grouped experts (native_expert_grouped, relu2 layout)
//
// (1) Each token's rows are bitwise ggml's single-token dot (then relu^2 for the up rows) at every token count 1..9 and
// for a row range that starts mid-tile. (2) The expert against a double reference: the weights dequantized with ggml's
// row dequantizer, the activations as the kernel sees them (Q8_K blocks dequantized), accumulated in double.
// Random bytes are valid IQ2_XXS codes once their fp16 block scale is set; Q2_K rows are ggml's rounding of normal values.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#ifdef BASALT_RELU2_GPU
#include "basalt/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int64_t H = 8192, FF = 4096;
constexpr int MT = 9;

void fill_rows(uint8_t* dst, int type, int64_t rows, int64_t cols, size_t row_bytes, std::mt19937& rng, uint16_t scale) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> byte(0, 255);
    if (ggml_get_type_traits((ggml_type) type)->from_float_ref != nullptr) {
        std::vector<float> w((size_t) cols);
        for (int64_t r = 0; r < rows; ++r) {
            const float s = 0.02f * (0.5f + (float) (r % 7) / 7.0f);
            for (auto& v : w) v = s * nd(rng);
            ggml_quantize_chunk((ggml_type) type, w.data(), dst + (size_t) r * row_bytes, 0, 1, cols);
        }
        return;
    }
    const size_t bytes = (size_t) rows * row_bytes, bs = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o < bytes; ++o) dst[o] = (uint8_t) byte(rng);
    for (size_t o = 0; o + bs <= bytes; o += bs) std::memcpy(dst + o, &scale, 2);
}

std::vector<float> dequant(int type, const uint8_t* src, int64_t n) {
    std::vector<float> out((size_t) n);
    if (type == GGML_TYPE_Q8_K) {   // no to_float: a float scale, 256 int8 values, 16 int16 sums per block
        const size_t bs = ggml_type_size(GGML_TYPE_Q8_K);
        for (int64_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = src + (size_t) b * bs;
            float d;
            std::memcpy(&d, blk, 4);
            for (int i = 0; i < 256; ++i) out[(size_t) (b * 256 + i)] = d * (float) (int8_t) blk[4 + i];
        }
        return out;
    }
    ggml_get_type_traits((ggml_type) type)->to_float(src, out.data(), n);
    return out;
}

int check_pair(int up_type, int d_type, bool bench) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt_relu2(up_type, d_type, H, FF, f, err)) {
        std::printf("FAIL %s/%s: %s\n", ggml_type_name((ggml_type) up_type), ggml_type_name((ggml_type) d_type),
                    err.c_str());
        return 1;
    }
    const char* name_u = ggml_type_name((ggml_type) up_type);
    const char* name_d = ggml_type_name((ggml_type) d_type);
    if (f.up_off != 0 || f.down_off != f.up_row * (size_t) FF || f.bytes != f.down_off + f.d_row * (size_t) H) {
        std::printf("FAIL %s/%s: blob layout\n", name_u, name_d);
        return 1;
    }
    std::mt19937 rng(7 + up_type * 31 + d_type);
    std::vector<uint8_t> blob(f.bytes);
    fill_rows(blob.data(), up_type, FF, H, f.up_row, rng, (uint16_t) 0x2A00);
    fill_rows(blob.data() + f.down_off, d_type, H, FF, f.d_row, rng, (uint16_t) 0x2800);

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(MT, std::vector<uint8_t>(f.act_bytes)), hq(MT, std::vector<uint8_t>(f.h_bytes));
    std::vector<std::vector<float>> ff(MT, std::vector<float>(FF)), out(MT, std::vector<float>(H));
    const void* a[MT];
    const void* hp[MT];
    float* ffp[MT];
    float* outp[MT];
    std::vector<float> x(H);
    for (int t = 0; t < MT; ++t) {
        for (auto& v : x) v = nd(rng) * (t == 4 ? 30.f : 1.f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        a[t] = act[t].data();
        ffp[t] = ff[t].data();
        outp[t] = out[t].data();
    }
    int bad = 0;
    // (1) the up rows at nt = 9 against each token alone through ggml's dot, then relu^2
    cpu::native_gu_rows(f, blob.data(), a, MT, ffp, 0, (int) FF);
    const ggml_vec_dot_t dot_u = ggml_get_type_traits_cpu((ggml_type) up_type)->vec_dot;
    const ggml_vec_dot_t dot_d = ggml_get_type_traits_cpu((ggml_type) d_type)->vec_dot;
    for (int t = 0; t < MT; ++t)
        for (int64_t r = 0; r < FF; ++r) {
            float u = 0.f;
            dot_u((int) H, &u, 0, blob.data() + (size_t) r * f.up_row, 0, a[t], 0, 1);
            u = u > 0.f ? u : 0.f;
            const float v = u * u;
            if (std::memcmp(&ff[t][(size_t) r], &v, 4) != 0) ++bad;
        }
    // every token count and a mid-tile range give the same bits
    std::vector<std::vector<float>> ff2(MT, std::vector<float>(FF));
    float* ff2p[MT];
    for (int t = 0; t < MT; ++t) ff2p[t] = ff2[t].data();
    for (int nt = 1; nt <= MT; ++nt) {
        cpu::native_gu_rows(f, blob.data(), a, nt, ff2p, 37, (int) FF);
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(ff2[t].data() + 37, ff[t].data() + 37, (size_t) (FF - 37) * 4) != 0) ++bad;
    }
    for (int t = 0; t < MT; ++t) {
        cpu::native_quant_h(f, ff[t].data(), hq[t].data());
        hp[t] = hq[t].data();
    }
    cpu::native_down_rows(f, blob.data(), hp, MT, outp, 0, (int) H);
    for (int nt = 1; nt <= MT; ++nt) {
        std::vector<float> o1(H);
        float* o1p[1] = {o1.data()};
        cpu::native_down_rows(f, blob.data(), hp + (nt - 1), 1, o1p, 0, (int) H);
        if (std::memcmp(o1.data(), out[(size_t) nt - 1].data(), (size_t) H * 4) != 0) ++bad;
        float s = 0.f;
        dot_d((int) FF, &s, 0, blob.data() + f.down_off + 5 * f.d_row, 0, hp[nt - 1], 0, 1);
        if (s != out[(size_t) nt - 1][5]) ++bad;
    }
    // (2) the double reference on token 0 and token 4 (the large one)
    double max_abs = 0, max_ref = 0;
    for (int t : {0, 4}) {
        const std::vector<float> xa = dequant(f.gu_act, act[(size_t) t].data(), H);
        std::vector<double> h((size_t) FF);
        for (int64_t r = 0; r < FF; ++r) {
            const std::vector<float> w = dequant(up_type, blob.data() + (size_t) r * f.up_row, H);
            double u = 0;
            for (int64_t c = 0; c < H; ++c) u += (double) w[(size_t) c] * xa[(size_t) c];
            u = u > 0 ? u : 0;
            h[(size_t) r] = u * u;
        }
        const std::vector<float> ha = dequant(f.d_act, hq[(size_t) t].data(), FF);
        for (int64_t r = 0; r < H; r += 97) {
            const std::vector<float> w = dequant(d_type, blob.data() + f.down_off + (size_t) r * f.d_row, FF);
            double o = 0;
            for (int64_t c = 0; c < FF; ++c) o += (double) w[(size_t) c] * ha[(size_t) c];
            max_abs = std::max(max_abs, std::fabs(o - out[(size_t) t][(size_t) r]));
            max_ref = std::max(max_ref, std::fabs(o));
        }
        double ff_abs = 0, ff_ref = 0;
        for (int64_t r = 0; r < FF; ++r) {
            ff_abs = std::max(ff_abs, std::fabs(h[(size_t) r] - ff[(size_t) t][(size_t) r]));
            ff_ref = std::max(ff_ref, std::fabs(h[(size_t) r]));
        }
        if (ff_abs > 1e-4 * ff_ref + 1e-6) ++bad;
    }
    if (max_abs > 1e-4 * max_ref + 1e-6) ++bad;
    std::printf("%s %s/%s relu2 @%lldx%lld: bitwise vs ggml dot at nt 1..%d, down max abs %.3g (max |ref| %.3g)\n",
                bad ? "FAIL" : "ok  ", name_u, name_d, (long long) H, (long long) FF, MT, max_abs, max_ref);
    if (bench) {
        const int reps = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            cpu::native_gu_rows(f, blob.data(), a, 1, ffp, 0, (int) FF);
            cpu::native_quant_h(f, ff[0].data(), hq[0].data());
            cpu::native_down_rows(f, blob.data(), hp, 1, outp, 0, (int) H);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::printf("     bench %s/%s 1 token, 1 thread: %.1f us per expert, %.2f GB/s of weights\n", name_u, name_d, us,
                    (double) f.bytes / us * 1e-3);
    }
    return bad ? 1 : 0;
}

#ifdef BASALT_RELU2_GPU
// (3) The card's grouped experts on the same blobs: two experts, three tokens (one 30 times larger, so h passes the fp16
// range of a q8_1 block), every (token, expert) entry. Each entry's row against the CPU tier's (q8_1 against Q8_K
// activations: rounding only), finite, and bitwise the same alone as in the full call.
int check_gpu(int up_type, int d_type) {
    namespace kg = basalt::kernels;
    const kg::NativeExpertLayout L = kg::native_expert_layout_relu2(up_type, d_type, H, FF);
    cpu::NativeFmt f;
    std::string err;
    cpu::native_fmt_relu2(up_type, d_type, H, FF, f, err);
    if (L.bytes != f.bytes) {
        std::printf("FAIL gpu layout %zu bytes, cpu %zu\n", L.bytes, f.bytes);
        return 1;
    }
    std::mt19937 rng(91 + up_type + d_type);
    constexpr int NB = 2, NT = 3;
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    std::vector<std::vector<uint8_t>> blobs(NB, std::vector<uint8_t>(f.bytes));
    uint8_t* dblobs = nullptr;
    cudaMalloc(&dblobs, slot * NB + 4096);
    for (int b = 0; b < NB; ++b) {
        fill_rows(blobs[b].data(), up_type, FF, H, f.up_row, rng, (uint16_t) 0x2A00);
        fill_rows(blobs[b].data() + f.down_off, d_type, H, FF, f.d_row, rng, (uint16_t) 0x2800);
        cudaMemcpy(dblobs + slot * b, blobs[b].data(), f.bytes, cudaMemcpyHostToDevice);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (int t = 0; t < NT; ++t)
        for (int64_t c = 0; c < H; ++c) x[(size_t) (t * H + c)] = nd(rng) * (t == 1 ? 30.f : 1.f);
    float* dx = nullptr;
    void* xq = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&xq, (size_t) NT * H / 32 * 36);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    kg::quantize_q8_1_rows(dx, NT, H, xq, s);
    // entries (token, expert): every pair, grouped by expert
    auto run = [&](const std::vector<std::pair<int, int>>& ent, std::vector<float>& rows) {
        const int n = (int) ent.size();
        std::vector<unsigned long long> gptr;
        std::vector<int32_t> start{0}, dst(n), tok(n);
        int e = 0;
        for (int b = 0; b < NB; ++b) {
            bool any = false;
            for (int i = 0; i < n; ++i)
                if (ent[(size_t) i].second == b) {
                    dst[e] = i;
                    tok[e] = ent[(size_t) i].first;
                    ++e;
                    any = true;
                }
            if (any) {
                gptr.push_back((unsigned long long) (dblobs + slot * b));
                start.push_back(e);
            }
        }
        const int ng = (int) gptr.size();
        unsigned long long* dptr;
        int32_t *dstart, *dng, *ddst, *dtok;
        float* dout;
        void* scr;
        cudaMalloc(&dptr, 8 * ng);
        cudaMalloc(&dstart, 4 * (ng + 1));
        cudaMalloc(&dng, 4);
        cudaMalloc(&ddst, 4 * n);
        cudaMalloc(&dtok, 4 * n);
        cudaMalloc(&dout, (size_t) n * H * 4);
        cudaMalloc(&scr, kg::native_expert_scratch_bytes(L, n));
        cudaMemcpy(dptr, gptr.data(), 8 * ng, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, start.data(), 4 * (ng + 1), cudaMemcpyHostToDevice);
        cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), 4 * n, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), 4 * n, cudaMemcpyHostToDevice);
        kg::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, ng, n, xq, scr, dout, s);
        cudaStreamSynchronize(s);
        rows.resize((size_t) n * H);
        cudaMemcpy(rows.data(), dout, rows.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dng); cudaFree(ddst); cudaFree(dtok); cudaFree(dout); cudaFree(scr);
    };
    std::vector<std::pair<int, int>> all;
    for (int t = 0; t < NT; ++t)
        for (int b = 0; b < NB; ++b) all.push_back({t, b});
    std::vector<float> got;
    run(all, got);
    int bad = cudaGetLastError() != cudaSuccess;
    double worst = 0;
    std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes);
    std::vector<float> ffv(FF), outv(H);
    for (size_t i = 0; i < all.size(); ++i) {
        const auto [t, b] = all[i];
        cpu::native_quant_act(f, x.data() + (size_t) t * H, act.data());
        const void* a[1] = {act.data()};
        float* fp[1] = {ffv.data()};
        cpu::native_gu_rows(f, blobs[(size_t) b].data(), a, 1, fp, 0, (int) FF);
        cpu::native_quant_h(f, ffv.data(), hq.data());
        const void* hp[1] = {hq.data()};
        float* op[1] = {outv.data()};
        cpu::native_down_rows(f, blobs[(size_t) b].data(), hp, 1, op, 0, (int) H);
        double num = 0, den = 0;
        for (int64_t c = 0; c < H; ++c) {
            const float g = got[i * H + (size_t) c];
            if (!std::isfinite(g)) ++bad;
            num += ((double) g - outv[(size_t) c]) * ((double) g - outv[(size_t) c]);
            den += (double) outv[(size_t) c] * outv[(size_t) c];
        }
        worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        std::vector<float> alone;
        run({all[i]}, alone);
        if (std::memcmp(alone.data(), got.data() + i * H, (size_t) H * 4) != 0) ++bad;
    }
    if (worst > 0.05) ++bad;
    std::printf("%s gpu %s/%s relu2: %zu entries vs cpu tier rel RMS %.3g (worst), finite, window-independent\n",
                bad ? "FAIL" : "ok  ", ggml_type_name((ggml_type) up_type), ggml_type_name((ggml_type) d_type),
                all.size(), worst);
    cudaFree(dblobs); cudaFree(dx); cudaFree(xq);
    cudaStreamDestroy(s);
    return bad ? 1 : 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int rc = 0;
    rc |= check_pair(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, bench);
    rc |= check_pair(GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K, bench);
#ifdef BASALT_RELU2_GPU
    if (argc > 1 && std::string(argv[1]) == "--gpu") {
        rc |= check_gpu(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS);
        rc |= check_gpu(GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K);
    }
#endif
    return rc;
}
