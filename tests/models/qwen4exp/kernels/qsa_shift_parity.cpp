// tests/models/qwen4exp/kernels/qsa_shift_parity.cpp - a stretch of a conversation moved to other positions against a host reference
// (GPU, no model): the INT8 cells, their keys turned and rounded again, and the pooled indexer rows.
//
//   1. lifted without a turn and set down elsewhere, cells and rows are the same bytes, through a page table with strides;
//   2. a turned key's codes and scale are the host's for the same dequantized values (a code at a rounding edge may be one off), its
//      other values and V are untouched, and a turn there and back stays within a rounding step or two;
//   3. the pooled rows of cells at new places, from the cells' kept keys or, by whole blocks, the old rows turned, are the ones the
//      indexer's own append writes there;
//   4. keys made of the pooled rows (cells whose own were not kept) pool to the same rows.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_shift.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
void want(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}
}  // namespace

int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, P = (int) s.page_size, mul = 3, pages = 256, cells = pages * P;
    const double base = 1e7;
    std::mt19937 rng(5);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[(size_t) i] = ((i * 5 + 3) % pages) * mul;   // pages apart, not in order
    const size_t rows = (size_t) cells * mul * H;
    std::vector<int8_t> kq(rows * 256), vq(rows * 256);
    std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    for (auto& x : kq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : vq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : ks) x = k::f16_from_f32(0.001f + (float) (rng() % 1000) * 1e-5f);
    for (auto& x : vs) x = k::f16_from_f32(0.001f + (float) (rng() % 1000) * 1e-5f);
    const k::QsaShiftPools p{up(kq), up(vq), up(ks), up(vs), up(table)};
    const auto row_of = [&](int64_t c, int h) { return ((size_t) table[(size_t) (c / P)] * H + h) * P + (size_t) (c % P); };
    uint8_t* hop = up(std::vector<uint8_t>((size_t) cells * (size_t) k::qsa_shift_cell_bytes(s)));

    // 1 and 2: 300 cells from 401 to 90, turned or not
    for (const bool turned : {false, true}) {
        const int64_t from = 401, to = 90, n = 300;
        const k::QsaTurn turn = k::qsa_turn(to - from, base);
        const auto k0 = down(p.k_q, kq.size()), v0 = down(p.v_q, vq.size());
        const auto s0 = down(p.k_scale, ks.size()), w0 = down(p.v_scale, vs.size());
        k::qsa_cells_lift(p, from, n, turned ? &turn : nullptr, s, hop, nullptr);
        k::qsa_cells_drop(p, to, n, s, hop, nullptr);
        ck(cudaDeviceSynchronize(), "move");
        const auto k1 = down(p.k_q, kq.size()), v1 = down(p.v_q, vq.size());
        const auto s1 = down(p.k_scale, ks.size()), w1 = down(p.v_scale, vs.size());
        long rest = 0, codes = 0, off = 0, scales = 0;
        std::vector<uint8_t> written(rows, 0);
        for (int64_t i = 0; i < n; ++i)
            for (int h = 0; h < H; ++h) {
                const size_t a = row_of(from + i, h), b = row_of(to + i, h);
                written[b] = 1;
                rest += std::memcmp(&k0[a * 256 + 64], &k1[b * 256 + 64], 192) != 0 || std::memcmp(&v0[a * 256], &v1[b * 256], 256) != 0;
                rest += std::memcmp(&s0[a * 4 + 1], &s1[b * 4 + 1], 6) != 0 || std::memcmp(&w0[a * 4], &w1[b * 4], 8) != 0;
                if (!turned) {
                    rest += std::memcmp(&k0[a * 256], &k1[b * 256], 64) != 0 || s0[a * 4] != s1[b * 4];
                    continue;
                }
                float x[64], y[64], m = 0.f;
                for (int d = 0; d < 64; ++d) x[d] = (float) k0[a * 256 + (size_t) d] * k::f32_from_f16(s0[a * 4]);
                for (int d = 0; d < 32; ++d) {
                    const double an = (double) (to - from) * std::pow(base, -2.0 * d / 64), co = std::cos(an), si = std::sin(an);
                    y[d] = (float) (x[d] * co - x[d + 32] * si), y[d + 32] = (float) (x[d] * si + x[d + 32] * co);
                }
                for (float v : y) m = std::max(m, std::fabs(v));
                const float sc = k::f32_from_f16(k::f16_from_f32(m / 127.0f)), got = k::f32_from_f16(s1[b * 4]);
                scales += std::fabs(got - sc) > 0.0011f * sc;   // one step of an fp16
                for (int d = 0; d < 64; ++d) {
                    const int q = std::clamp((int) std::nearbyint(y[d] / got), -127, 127), g = k1[b * 256 + (size_t) d];
                    off += std::abs(q - g) == 1, codes += std::abs(q - g) > 1;
                }
            }
        for (size_t r = 0; r < rows; ++r)
            if (!written[r]) rest += std::memcmp(&k0[r * 256], &k1[r * 256], 256) != 0 || std::memcmp(&v0[r * 256], &v1[r * 256], 256) != 0;
        want(rest == 0, turned ? "a turned move changed what does not turn" : "a plain move is not the same bytes");
        want(codes == 0 && scales == 0 && off < n * H * 64 / 1000, "turned keys differ from the host's");
        if (turned) {   // there and back
            const k::QsaTurn back = k::qsa_turn(from - to, base);
            k::qsa_cells_lift(p, to, n, &back, s, hop, nullptr);
            k::qsa_cells_drop(p, from, n, s, hop, nullptr);
            ck(cudaDeviceSynchronize(), "back");
            const auto k2 = down(p.k_q, kq.size());
            const auto s2 = down(p.k_scale, ks.size());
            double worst = 0;
            for (int64_t i = 0; i < n; ++i)
                for (int h = 0; h < H; ++h) {
                    const size_t a = row_of(from + i, h);
                    const float sa = k::f32_from_f16(s0[a * 4]), sb = k::f32_from_f16(s2[a * 4]);
                    for (int d = 0; d < 64; ++d)
                        worst = std::max(worst, std::fabs((double) k0[a * 256 + (size_t) d] * sa - (double) k2[a * 256 + (size_t) d] * sb) / sa);
                }
            want(worst < 3.0, "a key turned there and back is far from itself");
        }
    }

    // 3 and 4: pooled rows, `stride` floats apart, against the ones the indexer's append writes
    const int R = 4, D = 128, n = 300;
    const int64_t stride = 3 * D, cap = 2048;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> raw((size_t) n * D), gamma((size_t) D);
    for (int c = 0; c < n; ++c) for (int d = 0; d < D; ++d) raw[(size_t) (c * D + d)] = nd(rng) * (c % 9 == 0 ? 6.f : 1.f);
    for (auto& x : gamma) x = 0.2f + (float) (rng() % 100) * 0.01f;
    const float *dr = up(raw), *dg = up(gamma);
    float *tail = up(std::vector<float>((size_t) 3 * D)), *dead = up(std::vector<float>((size_t) D));
    int32_t* block_pos = up(std::vector<int32_t>(1));
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    const auto appended = [&](int64_t p0) {   // the rows of the n cells read at p0
        float* rows = up(std::vector<float>((size_t) ((cap / R + 2) * stride), 0.f));
        k::native_qsa_indexer_append_batch(dr, n, p0, 0, dg, k::qsa_rms_eps(), {tail, dead, rows, stride, block_pos}, s, cap, k::RopeScaling{}, st);
        ck(cudaStreamSynchronize(st), "append");
        return rows;
    };
    // the worst cosine between two rows' values over blocks [r0, r1), and the worst difference of their lengths
    const auto apart = [&](const float* x, const float* y, int64_t r0, int64_t r1, double& cosine, double& length) {
        cosine = 1, length = 0;
        for (int64_t r = r0; r < r1; ++r) {
            const auto u = down(x + r * stride, D), v = down(y + r * stride, D);
            double ab = 0, aa = 0, bb = 0;
            for (int d = 0; d < D; ++d) ab += u[(size_t) d] * v[(size_t) d], aa += u[(size_t) d] * u[(size_t) d], bb += v[(size_t) d] * v[(size_t) d];
            cosine = std::min(cosine, ab / std::sqrt(aa * bb)), length = std::max(length, std::fabs(std::sqrt(aa / bb) - 1));
        }
    };
    uint8_t* keys = nullptr;
    ck(cudaHostAlloc(&keys, (size_t) (n * k::kIdxKeyBytes), 0), "pinned");
    k::idx_keys_save(dr, n, keys, st);
    const int64_t was = 401;
    const float* old = appended(was);
    double c = 0, l = 0;
    for (const int64_t to : {401, 90, 91, 92, 93, 1000}) {
        const float* ref = appended(to);
        float* got = up(std::vector<float>((size_t) ((cap / R + 2) * stride), 0.f));
        const int64_t r0 = (to + R - 1) / R, r1 = (to + n) / R;
        k::idx_rows_pool(keys, to, to + n, dg, k::qsa_rms_eps(), base, to / R, r1 - to / R, got, stride, st);
        ck(cudaStreamSynchronize(st), "pool");
        apart(got, ref, r0, r1, c, l);
        if (c < 0.9998 || l > 3e-3) std::fprintf(stderr, "rows pooled from keys at %lld: cosine %.6f, length off by %.2g\n", (long long) to, c, l);
        want(c >= 0.9998 && l <= 3e-3, "rows pooled from the kept keys are the append's");
        if ((to - was) % R) continue;
        const k::QsaTurn turn = k::qsa_turn(to - was, base);   // by whole blocks: the old rows turned
        float* hop2 = up(std::vector<float>((size_t) ((r1 - r0) * D)));
        k::qsa_rows_lift(old, stride, r0 + (was - to) / R, r1 - r0, &turn, hop2, st);
        k::qsa_rows_drop(got, stride, r0, r1 - r0, hop2, st);
        ck(cudaStreamSynchronize(st), "turn");
        apart(got, ref, r0, r1, c, l);
        want(c >= 0.9998 && l <= 3e-3, "rows turned by whole blocks are the append's");
    }
    // keys made of the rows give the rows back
    k::idx_keys_of_rows(old, stride, dg, base, was + 3, n - 4, keys, st);
    float* again = up(std::vector<float>((size_t) ((cap / R + 2) * stride), 0.f));
    k::idx_rows_pool(keys, was + 3, was + n - 1, dg, k::qsa_rms_eps(), base, (was + 3) / R, (n - 4) / R, again, stride, st);
    ck(cudaStreamSynchronize(st), "keys of rows");
    apart(again, old, (was + 3) / R, (was + 3) / R + (n - 4) / R, c, l);
    want(c >= 0.9998 && l <= 3e-3, "keys made of pooled rows pool to them again");

    // rows down through the stride, their neighbours untouched
    std::vector<float> pooled((size_t) (64 * stride));
    for (auto& x : pooled) x = nd(rng);
    float *d2 = up(pooled), *out = up(std::vector<float>((size_t) 9 * D));
    k::qsa_rows_lift(d2, stride, 3, 9, nullptr, out, nullptr);
    k::qsa_rows_drop(d2, stride, 40, 9, out, nullptr);
    ck(cudaDeviceSynchronize(), "rows");
    auto expect = pooled;
    for (int b = 0; b < 9; ++b) std::copy_n(&pooled[(size_t) ((3 + b) * stride)], D, &expect[(size_t) ((40 + b) * stride)]);
    want(down(d2, pooled.size()) == expect, "rows set down as they are");

    std::printf("qsa_shift_parity: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail != 0;
}
