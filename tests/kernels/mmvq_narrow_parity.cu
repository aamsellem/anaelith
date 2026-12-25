// tests/kernels/mmvq_narrow_parity.cu - MXFP8 matrices kept in 6, 5 and 4 bits a weight (native_narrow_*, synthetic, GPU, no model):
//
//   native_narrow_pack    every weight is the nearest code of its block's scale, and no scale of a host search over eight has a
//                         smaller squared error; the error it reports is the matrix's
//   native_narrow_widen   E4M3 rows of the same weights
//   native_narrow_mmvq    the bits of native_mxfp8_mmvq on the widened matrix, 1 to 40 columns; with the fused squared ReLU, the
//                         bits of native_mxfp8_mmvq_relu2_q8_1, 1 to 16
//
//     build/mmvq_narrow_parity [--bench]    --bench: microseconds with L2 cold at Mistral 5 Flash's shapes, beside MXFP8's
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace bk = basalt::kernels;
int failures = 0;
cudaStream_t st = nullptr;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "mmvq_narrow_parity: %s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}
void check(bool ok, const char* what, int bits, int rows, int cols) {
    std::printf("  %d bits [%5d x %5d] %-60s %s\n", bits, rows, cols, what, ok ? "PASS" : "FAIL");
    failures += !ok;
}
double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8.0 + m, e - 10);
    return b & 0x80 ? -v : v;
}
std::vector<double> values(const std::vector<uint8_t>& mx8) {
    std::vector<double> v;
    for (size_t g = 0; g < mx8.size(); g += 132)
        for (int k = 0; k < 128; ++k) v.push_back(e4m3(mx8[g + 4 + k]) * std::ldexp(1.0, mx8[g + k / 32] - 127));
    return v;
}
// Rows of normal weights with a few large ones, rounded to E4M3 as the converters do.
std::vector<uint8_t> matrix(int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 0.02);
    std::vector<uint8_t> out((size_t) rows * cols / 128 * 132);
    for (size_t g = 0; g < out.size(); g += 132)
        for (int b = 0; b < 4; ++b) {
            double x[32], top = 0;
            for (double& v : x) v = nd(rng) * (rng() % 40 == 0 ? 6 : 1) * (rng() % 97 == 0 ? 0 : 1), top = std::max(top, std::fabs(v));
            const int se = std::ilogb(top) - 7;
            out[g + b] = (uint8_t) (se + 127);
            for (int i = 0; i < 32; ++i) {
                uint8_t best = 0;
                double e = 1e9;
                for (int c = 0; c < 127; ++c)
                    if (const double d = std::fabs(std::fabs(x[i]) - std::ldexp(e4m3((uint8_t) c), se)); d < e) e = d, best = (uint8_t) c;
                out[g + 4 + 32 * b + i] = best | (x[i] < 0 ? 0x80 : 0);
            }
        }
    return out;
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "clear");
    return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

void parity(int bits, int rows, int cols, uint32_t seed) {
    const auto mx8 = matrix(rows, cols, seed);
    const size_t nb = bk::native_narrow_bytes(bits, cols, rows), qrow = (size_t) cols / 32 * 36;
    uint8_t *d8 = dev<uint8_t>(mx8.size()), *dn = dev<uint8_t>(nb), *dw = dev<uint8_t>(mx8.size()), *dq = dev<uint8_t>(qrow * 40);
    ck(cudaMemcpy(d8, mx8.data(), mx8.size(), cudaMemcpyHostToDevice), "upload");
    double* derr = dev<double>(2);
    bk::native_narrow_pack(bits, d8, false, dn, cols, rows, derr, st);
    bk::native_narrow_widen(bits, dn, dw, false, cols, rows, st);
    ck(cudaDeviceSynchronize(), "pack");
    const auto want = values(mx8), got = values(host(dw, mx8.size()));
    const auto err = host(derr, 2);
    const int M = bits - 3;
    std::vector<double> grid;
    for (int c = 0; c < 4 << M; ++c) grid.push_back(c >> M ? std::ldexp((1 << M) + (c & ((1 << M) - 1)), (c >> M) - 1 - M) : std::ldexp(c, -M));
    double se = 0, sq = 0;
    bool least = true;
    for (size_t b = 0; b < want.size(); b += 32) {
        double e = 0, top = 0, best = 1e300;
        for (int i = 0; i < 32; ++i) e += (want[b + i] - got[b + i]) * (want[b + i] - got[b + i]), sq += want[b + i] * want[b + i], top = std::max(top, std::fabs(want[b + i]));
        for (int k = std::ilogb(top) - 5; k < std::ilogb(top) + 3; ++k) {
            double s = 0;
            for (int i = 0; i < 32; ++i) {
                double n = 1e300;
                for (double v : grid) n = std::min(n, std::fabs(std::fabs(want[b + i]) - std::ldexp(v, k)));
                s += n * n;
            }
            best = std::min(best, s);
        }
        se += e;
        least &= e <= best * (1 + 1e-6) + 1e-30;
    }
    char what[96];
    std::snprintf(what, sizeof what, "pack: least squared error a block (relative %.4f)", std::sqrt(se / sq));
    check(least, what, bits, rows, cols);
    check(std::fabs(err[0] - se) < 1e-6 * se && std::fabs(err[1] - sq) < 1e-6 * sq, "pack: the error it reports", bits, rows, cols);

    // the same weights from BF16 rows (E4M3's are BF16's) pack to the same bytes, and widen to the same values
    std::vector<uint16_t> b16(want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        const float f = (float) want[i];
        uint32_t u;
        std::memcpy(&u, &f, 4);
        b16[i] = (uint16_t) (u >> 16);
    }
    uint16_t* db = dev<uint16_t>(b16.size());
    uint8_t* dn2 = dev<uint8_t>(nb);
    ck(cudaMemcpy(db, b16.data(), b16.size() * 2, cudaMemcpyHostToDevice), "upload");
    bk::native_narrow_pack(bits, db, true, dn2, cols, rows, nullptr, st);
    bk::native_narrow_widen(bits, dn, db, true, cols, rows, st);
    ck(cudaDeviceSynchronize(), "pack bf16");
    const auto wide = host(db, b16.size());
    bool alike = host(dn, nb) == host(dn2, nb);
    for (size_t i = 0; i < wide.size(); ++i) {
        const uint32_t u = (uint32_t) wide[i] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        alike &= (double) f == got[i];
    }
    check(alike, "BF16 rows: the same pack, the same weights back", bits, rows, cols);
    cudaFree(db), cudaFree(dn2);

    std::mt19937 rng(seed + 1);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) cols * 40);
    for (float& v : x) v = nd(rng);
    float *dx = dev<float>(x.size()), *y0 = dev<float>((size_t) rows * 40), *y1 = dev<float>((size_t) rows * 40);
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "upload");
    bk::native_quantize_q8_1(dx, dq, cols, 40, st);
    bool same = true, fused = true;
    for (int T : {1, 2, 4, 5, 8, 9, 16, 17, 24, 25, 32, 33, 40}) {
        bk::native_mxfp8_mmvq(dw, dq, y0, cols, rows, T, st);
        bk::native_narrow_mmvq(bits, dn, dq, y1, cols, rows, T, st);
        ck(cudaDeviceSynchronize(), "product");
        same &= std::memcmp(host(y0, (size_t) rows * T).data(), host(y1, (size_t) rows * T).data(), (size_t) rows * T * 4) == 0;
        if (T > 16 || rows % 32) continue;
        bk::native_mxfp8_mmvq_relu2_q8_1(dw, dq, y0, cols, rows, T, 30.0f, st);
        bk::native_narrow_mmvq_relu2_q8_1(bits, dn, dq, y1, cols, rows, T, 30.0f, st);
        ck(cudaDeviceSynchronize(), "fused product");
        const size_t n = (size_t) rows / 32 * 9 * T;
        fused &= std::memcmp(host(y0, n).data(), host(y1, n).data(), n * 4) == 0;
    }
    check(same, "native_narrow_mmvq: the widened matrix's bits, 1..40 columns", bits, rows, cols);
    check(fused, "with the fused squared ReLU: the same, 1..16 columns", bits, rows, cols);
    for (void* p : {(void*) d8, (void*) dn, (void*) dw, (void*) dq, (void*) derr, (void*) dx, (void*) y0, (void*) y1}) cudaFree(p);
}

template <class F>
double cold_us(F&& call) {
    static uint8_t* flush = dev<uint8_t>((size_t) 256 << 20);
    static int turn = 0;
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    std::vector<float> t;
    for (int i = 0; i < 15; ++i) {
        cudaMemsetAsync(flush, ++turn, (size_t) 256 << 20, st);
        cudaEventRecord(a, st);
        call();
        cudaEventRecord(b, st);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(ms * 1e3f);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void bench() {
    struct S { int rows, cols; const char* name; };
    for (S s : {S{30720, 5632, "gdp in"}, S{8704, 5632, "sdsa qkv"}, S{5632, 8192, "sdsa out"}, S{5632, 2560, "gdp out"}, S{7168, 5632, "shared up"},
                S{5632, 7168, "shared down"}, S{22528, 5632, "mlp up"}, S{5632, 22528, "mlp down"}, S{131072, 5632, "head"}}) {
        const size_t b8 = (size_t) s.rows * s.cols / 128 * 132;
        uint8_t *w = dev<uint8_t>(b8), *q = dev<uint8_t>((size_t) s.cols / 32 * 36 * 32);
        float* y = dev<float>((size_t) s.rows * 32);
        for (int T : {1, 4, 5, 8, 16, 17, 24}) {
            std::printf("  bench %-11s [%6d x %5d] T=%-2d us:", s.name, s.rows, s.cols, T);
            for (int bits : {8, 6, 5, 4}) {
                const double us = cold_us([&] {
                    if (bits == 8) bk::native_mxfp8_mmvq(w, q, y, s.cols, s.rows, T, st);
                    else bk::native_narrow_mmvq(bits, w, q, y, s.cols, s.rows, T, st);
                });
                const double gb = (bits == 8 ? (double) b8 : (double) bk::native_narrow_bytes(bits, s.cols, s.rows)) / us * 1e-3;
                std::printf("  %d bits %7.1f (%4.0f GB/s)", bits, us, gb);
            }
            std::printf("\n");
        }
        cudaFree(w), cudaFree(q), cudaFree(y);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return std::printf("mmvq_narrow_parity: no CUDA device\n"), 77;
    ck(cudaStreamCreate(&st), "stream");
    for (int bits : {6, 5, 4}) {
        parity(bits, 512, 5632, 1);
        parity(bits, 1024, 2560, 2);
        parity(bits, 64, 1024, 3);
        parity(bits, 16, 128, 4);
        parity(bits, 128, 7168, 5);
    }
    std::printf("mmvq_narrow_parity: %s\n", failures ? "FAIL" : "PASS");
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) bench();
    return failures ? 1 : 0;
}
