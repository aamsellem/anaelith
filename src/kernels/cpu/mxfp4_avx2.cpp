// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}


// ---- anaelith: sparse W_down over the column-major layout (mxfp4_permute_down_colmajor) in AVX2 ----
// The AVX-512 rows' algorithm (mxfp4_avx512.cpp) on 256-bit lanes, for hosts without AVX-512 (the Olares One's Core
// Ultra 9 275HX): a group's active columns accumulate per row in FP32, w * h for each column in order, then the group's
// sum takes the row's E8M0 half-scale. Every output lane runs the same fused multiply-adds in the same order as the
// AVX-512 rows, so the result is bit for bit the same. With 16 YMM registers a 64-row block runs in passes of RP rows
// (RP / 8 registers a token for the group sums; the rows' sums live in L1 between groups).
namespace sparse256 {
constexpr int kMaxN = 16384;
constexpr int kMaxGroups = kMaxN / 32;

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            for (int q = 0; q < 4; ++q)
                mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }
    return n_active;
}

// One active group of a 64-row block into the strip's sums `acc[t]` (its rows from the block's first), RP rows a pass: the
// pass's group sums stay in registers (NT * RP / 8 of them), its columns' 32 bytes are in L1 after the first pass.
template <int NT, int RP>
inline void group_64(const uint8_t* cols, const uint8_t* sc, size_t col_stride, uint32_t mask0, const float* const* fg,
                     float* const* acc) {
    static_assert(RP == 16 || RP == 32 || RP == 64, "a pass is 16, 32 or 64 rows");
    constexpr int V = RP / 8;
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int p = 0; p < 64; p += RP) {
        // rows p ..: the low nibbles of a column's bytes p.. for the first 32 rows, the high ones of bytes p - 32.. after
        const int b0 = p & 31, hi_half = p >= 32;
        __m256 g[NT][V];
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t)
#pragma GCC unroll 8
            for (int v = 0; v < V; ++v) g[t][v] = _mm256_setzero_ps();
        for (uint32_t mask = mask0; mask; mask &= mask - 1) {
            const int j = std::countr_zero(mask);
            const uint8_t* cp = cols + (size_t) j * col_stride;
            __m128i wq[V / 2];
            if constexpr (RP == 64) {
                const __m128i q0 = _mm_loadu_si128((const __m128i*) cp), q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                wq[0] = _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b));
                wq[1] = _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b));
                wq[2] = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b));
                wq[3] = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b));
            } else {
#pragma GCC unroll 2
                for (int k = 0; k < V / 2; ++k) {
                    const __m128i q = _mm_loadu_si128((const __m128i*) (cp + b0 + 16 * k));
                    wq[k] = _mm_shuffle_epi8(values, _mm_and_si128(hi_half ? _mm_srli_epi16(q, 4) : q, m4b));
                }
            }
#pragma GCC unroll 8
            for (int v = 0; v < V; ++v) {
                const __m256 wv = cvt8(wq[v >> 1], v & 1);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) g[t][v] = _mm256_fmadd_ps(wv, _mm256_broadcast_ss(fg[t] + j), g[t][v]);
            }
        }
#pragma GCC unroll 8
        for (int v = 0; v < V; ++v) {
            const __m256 s = e8m0_half_8(sc + p + 8 * v);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                float* a = acc[t] + p + 8 * v;
                _mm256_store_ps(a, _mm256_fmadd_ps(g[t][v], s, _mm256_load_ps(a)));
            }
        }
    }
}

// The active groups run outside a strip of rows whose sums stay in L1, so each cache line of an active column (64 bytes:
// 128 rows) comes from memory once for every token and pass (upstream's #3896 does the same in its AVX-512 rows).
template <int NT, int RP>
void rows(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    constexpr int kStrip = 384;   // rows: NT * 1.5 KiB of sums, 3 lines of a column
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = active_groups<NT>(ff, n_groups, masks, active_cg);
    alignas(64) float strip[NT][kStrip];

    constexpr int kPfAhead = 2;
    for (int s0 = r0; s0 < r1; s0 += kStrip) {
        const int s1 = s0 + kStrip < r1 ? s0 + kStrip : r1, n = s1 - s0;
        const size_t ch0 = (size_t) (s0 >> 6) * 32u, bytes = (size_t) n / 2;
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < n; r += 8) _mm256_store_ps(strip[t] + r, _mm256_setzero_ps());
        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            for (int r = 0; r < n; r += 64) _mm_prefetch((const char*) (pg + (size_t) (s0 + r)), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0;
            for (uint32_t pm = masks[idx]; pm; pm &= pm - 1) {
                const uint8_t* pc = pcols + (size_t) std::countr_zero(pm) * col_stride;
                for (size_t b = 0; b < bytes; b += 64) _mm_prefetch((const char*) (pc + b), _MM_HINT_T0);
                _mm_prefetch((const char*) (pc + bytes - 1), _MM_HINT_T0);   // a strip that is not line-aligned
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);
        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const uint8_t* g_ptr = w + (size_t) active_cg[ai] * group_bytes;
            const float* fg[NT];
            for (int t = 0; t < NT; ++t) fg[t] = ff[t] + active_cg[ai] * 32;
            for (int r = 0; r < n; r += 64) {
                float* acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = strip[t] + r;
                group_64<NT, RP>(g_ptr + (size_t) n_embd + ch0 + (size_t) (r >> 1), g_ptr + (size_t) (s0 + r), col_stride,
                                 masks[ai], fg, acc);
            }
        }
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < n; r += 8) _mm256_storeu_ps(out[t] + s0 + r, _mm256_load_ps(strip[t] + r));
    }
}
}  // namespace sparse256

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kSparseMaxT = 4;   // wider passes spill their sums and visit more columns that only one token needs
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        switch (k) {   // the group sums of a pass: at most 12 YMM registers
            case 1: sparse256::rows<1, 64>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 2: sparse256::rows<2, 32>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            case 3: sparse256::rows<3, 32>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            default: sparse256::rows<4, 16>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
