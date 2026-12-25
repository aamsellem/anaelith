// src/prefill/exl3_experts.cu - see include/basalt/prefill/exl3_experts.hpp.
// A CTA runs tiles of BT pairs by 128 outputs of one expert, 128 inputs a stage. The producer warp brings a stage's activation codes (TMA) and
// its 64 trellis tiles (bulk copies: 6 KiB at 3 bits a weight, where the codes are 16); four decoder warps turn those into E4M3 codes beside
// them; the consumer warps, 16 pairs each, run the stage before meanwhile.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES). The products' schedule is
// mx8_dense.cu's (NInfer's TMA ring: a producer warp, a two-stage mbarrier ring, the whole K in registers).
#include "basalt/prefill/exl3_experts.hpp"

#include "../kernels/cuda/exl3_common.cuh"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "mx8_tiles.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace basalt::prefill::exl3 {
namespace {
namespace bk = basalt::kernels;
namespace ft = basalt::kernels::fp8_tma;
namespace mx = basalt::prefill::mxfp8;

constexpr int kH = 128;   // a Hadamard block

void ck(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "prefill exl3 experts: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- the trellis' values as E4M3 codes -------------------------------------------------------------------------------------------------

// A codebook value v lies in [-3.46, 3.46]: v 2^7 fills E4M3 up to its largest code, so every block's scale is 2^-7 (UE8M0 120).
constexpr unsigned kCodeScale = 0x78787878u;
constexpr int kDecoders = 4;   // warps

// Decoder warp `d`'s share of a 128 x 128 block: trellis tiles [output 16s][input 16s] at `tiles`, its codes [output][input] at `codes`, rows
// swizzled as TMA's.
template <int K2>
__device__ __forceinline__ void decode_stage(const unsigned char* tiles, unsigned char* codes, const bk::LaneWin<K2>& win, int d, int lane) {
    using Win = bk::LaneWin<K2>;
    const int g = lane >> 2, q = lane & 3;
    // fp16(fma(1024 + S, k_inv, k_bias)) as kernels::mul1 has it, both constants times 2^7
    const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x3aee), __ushort_as_half((unsigned short) 0x3aee));
    const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xe531), __ushort_as_half((unsigned short) 0xe531));
    constexpr int U = 4;   // tiles side by side: a warp alone would wait for each step of one tile
#pragma unroll 1
    for (int j0 = d; j0 < 64; j0 += U * kDecoders) {
        uint32_t w[U][Win::NW], st[U][8], p[U][4];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int i = 0; i < Win::NW; ++i)
                w[u][i] = reinterpret_cast<const uint32_t*>(tiles)[(j0 + u * kDecoders) * bk::tile_words<K2, 0>() + win.idx[i]];
#pragma unroll
        for (int u = 0; u < U; ++u) win.states(w[u], st[u]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u) st[u][i] *= bk::cpu::kExl3Mul1;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u) st[u][i] = __dp4a(st[u][i], 0x01010101u, 0x6400u);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u) p[u][i] = __byte_perm(st[u][2 * i], st[u][2 * i + 1], 0x5410);
#pragma unroll
        for (int i = 0; i < 4; ++i)   // outputs g and g + 8 of inputs 2 q and 2 q + 8, each with the input after it
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int j = j0 + u * kDecoders;
                const __half2 v = __hfma2(*(const __half2*) &p[u][i], k_inv, k_bias);
                *reinterpret_cast<uint16_t*>(codes + mx::sw(16 * (j >> 3) + g + 8 * (i >> 1), 16 * (j & 7) + 2 * q + 8 * (i & 1))) =
                    (uint16_t) __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(v), __NV_SATFINITE, __NV_E4M3);
            }
    }
}

// ---- the rows' transforms ---------------------------------------------------------------------------------------------------------------

// The up's inputs: row r of the planes is H (lat[tok[r]] * suh) of its expert, each block of 128 values by a warp.
__global__ void inputs_kernel(const float* __restrict__ lat, const int32_t* __restrict__ tok, const void* const* __restrict__ blobs,
                              const int32_t* __restrict__ bounds, int n, size_t suh_off, int cols, uint8_t* __restrict__ codes,
                              uint8_t* __restrict__ scales) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = cols / kH;
    const int end = bounds[n];
    int j = 0;
    for (int r = bounds[0] + (int) blockIdx.x; r < end; r += gridDim.x) {
        while (r >= bounds[j + 1]) ++j;
        const __half2* suh = (const __half2*) ((const uint8_t*) blobs[j] + suh_off);
        const float* x = lat + (int64_t) tok[r] * cols;
#pragma unroll 1
        for (int b = warp; b < nb; b += blockDim.x / 32) {
            const float4 v4 = *reinterpret_cast<const float4*>(x + b * kH + 4 * lane);
            const uint2 s2 = *reinterpret_cast<const uint2*>(suh + (b * kH + 4 * lane) / 2);
            const __half2 sa = *reinterpret_cast<const __half2*>(&s2.x), sb = *reinterpret_cast<const __half2*>(&s2.y);
            const float a0 = v4.x * __low2float(sa), a1 = v4.y * __high2float(sa), a2 = v4.z * __low2float(sb), a3 = v4.w * __high2float(sb);
            const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
            float v[4] = {b0 + b2, b1 + b3, b0 - b2, b1 - b3};
#pragma unroll
            for (int h = 1; h < 32; h <<= 1)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[i], h);
                    v[i] = lane & h ? o - v[i] : v[i] + o;
                }
            float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
            for (int m = 4; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            float inv;
            const uint8_t sc = mx::block_scale(amax, inv);
            const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
            const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<uint32_t*>(codes + (int64_t) r * cols + b * kH + 4 * lane) = (uint32_t) p0 | (uint32_t) p1 << 16;
            if ((lane & 7) == 0) scales[(int64_t) r * (cols / 32) + 4 * b + (lane >> 3)] = sc;
        }
    }
}

// ---- the products -----------------------------------------------------------------------------------------------------------------------

constexpr int BR = 128, BK = 128, ST = 2;   // a tile's outputs (one Hadamard block) and inputs a stage; stages
constexpr int kWgt = BR * BK;
constexpr int kBox = 32;                   // pairs a TMA box
// The tile at a rate: as many pairs as the shared memory one CTA may opt into holds beside the trellis (192 up to 4 bits a weight).
template <int K2>
struct Tile {
    static constexpr int kTrellis = 64 * 4 * bk::tile_words<K2, 0>();   // a stage's
    static constexpr int BT = std::min(192, (99 * 1024 / ST - 32 - kWgt - kTrellis) / BK / kBox * kBox);
    static constexpr int WT = BT / 16, NT = 32 * (WT + kDecoders + 1);  // consumer warps: 16 pairs each, all of the outputs
    static constexpr int kAct = BT * BK;
    static constexpr int SMEM = ST * (kAct + kWgt + kTrellis + 3 * 8);
    static_assert(kAct % 1024 == 0 && BT % kBox == 0 && SMEM <= 99 * 1024);
};
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, unsigned bytes, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(ft::smem_addr(dst)), "l"(src), "r"(bytes), "r"(ft::smem_addr(barrier))
                 : "memory");
}

struct GemmArgs {
    mx::TmaDesc act;                 // [pairs][cols] codes
    const uint8_t* a_scale;          // [pairs][cols / 32]
    const void* const* blobs;
    const int32_t *bounds, *blk, *dst_ids;
    size_t w_off, svh_off, next_off; // in a blob: the trellis, the outputs' scales, for an up its down's input scales
    int n, w_rows, k_tiles;
    float cap, inv_cap;
    uint8_t *out_codes, *out_scales; // an up's planes, w_rows values a row
    float* dst;                      // a down's rows
};

// The butterflies over the 128 outputs a warp holds: output 8 j + 2 q + e of tokens g and g + 8 (h) in v[j][2 h + e].
__device__ __forceinline__ void hadamard(float (&v)[16][4], int q) {
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float a = v[j][2 * h], b = v[j][2 * h + 1];
            v[j][2 * h] = a + b, v[j][2 * h + 1] = a - b;
        }
#pragma unroll
    for (int s = 1; s < 4; s <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float o = __shfl_xor_sync(0xffffffffu, v[j][i], s);
                v[j][i] = q & s ? o - v[j][i] : v[j][i] + o;
            }
#pragma unroll
    for (int s = 1; s < 16; s <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & s))
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = v[j][i], b = v[j + s][i];
                    v[j][i] = a + b, v[j + s][i] = a - b;
                }
}
// v times its output's scale (128 fp16 at `s`) and `by`
__device__ __forceinline__ void scale_outputs(float (&v)[16][4], const __half2* s, float by, int q) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(s + 4 * j + q));
        const __half2 c = *reinterpret_cast<const __half2*>(&w);
        const float c0 = __low2float(c) * by, c1 = __high2float(c) * by;
        v[j][0] *= c0, v[j][1] *= c1, v[j][2] *= c0, v[j][3] *= c1;
    }
}

template <int K2, bool UP>
__global__ void __launch_bounds__(Tile<K2>::NT, 1) gemm_kernel(const __grid_constant__ GemmArgs p) {
    using C = Tile<K2>;
    constexpr int BT = C::BT, WT = C::WT, kAct = C::kAct;
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char *wt = raw, *act = wt + ST * kWgt, *tr = act + ST * kAct;
    auto* loaded = reinterpret_cast<std::uint64_t*>(tr + ST * C::kTrellis);   // the producer's copies are in
    auto *full = loaded + ST, *empty = full + ST;                             // the codes are decoded; the consumers are done
    const int row_tiles = p.w_rows / BR, tiles = p.blk[p.n] * row_tiles;
    // tile b: its expert (expert after expert, an expert's token tiles fastest), first output, first token and the token after its last
    const auto tile = [&](int b, int& e, int& row0, int& tok0, int& end) {
        int lo = 0, hi = p.n;   // the last expert whose tiles start at b or before it (it has some)
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (p.blk[mid] * row_tiles <= b) lo = mid;
            else hi = mid;
        }
        const int nb = p.blk[lo + 1] - p.blk[lo], in = b - p.blk[lo] * row_tiles;
        e = lo;
        row0 = in / nb * BR;
        tok0 = p.bounds[lo] + in % nb * BT;
        end = p.bounds[lo + 1];
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            ft::cta_mbarrier_init(loaded + s, 1);
            ft::cta_mbarrier_init(full + s, kDecoders);
            ft::cta_mbarrier_init(empty + s, WT);
        }
        ft::cta_mbarrier_fence_init();
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    if (warp == WT + kDecoders) {   // the producer warp: its first lane's copies, and the trellis two stages on called to the L2 by all of it
        constexpr int kBand = C::kTrellis / 8, kLines = (kBand + 127) / 128;
        const size_t band = (size_t) p.k_tiles * kBand;   // bytes of 16 outputs' trellis
        const auto trellis = [&](int e, int row0) { return (const uint8_t*) p.blobs[e] + p.w_off + row0 / 16 * band; };
        int n = 0;
        for (int b = blockIdx.x; b < tiles; b += gridDim.x) {
            int e, row0, tok0, end;
            tile(b, e, row0, tok0, end);
            const uint8_t *w = trellis(e, row0), *next = nullptr;
            const int boxes = min((end - tok0 + kBox - 1) / kBox, BT / kBox);   // of the pairs that are the expert's
            if (b + (int) gridDim.x < tiles) {
                tile(b + gridDim.x, e, row0, end, end);
                next = trellis(e, row0);
            }
            for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                const int st = n % ST;
                ft::cta_mbarrier_wait(empty + st, 1u ^ ((n / ST) & 1u));
                if (lane == 0) {
                    ft::cta_mbarrier_arrive_expect_tx(loaded + st, boxes * kBox * BK + C::kTrellis);
                    for (int i = 0; i < boxes; ++i)
                        ft::tma_load_2d(act + st * kAct + i * kBox * BK, reinterpret_cast<const CUtensorMap*>(&p.act), kt * BK, tok0 + i * kBox, loaded + st);
#pragma unroll
                    for (int r = 0; r < 8; ++r) bulk_copy(tr + st * C::kTrellis + r * kBand, w + r * band + kt * kBand, kBand, loaded + st);
                }
                const int ahead = kt + ST;
                const uint8_t* to = ahead < p.k_tiles ? w + ahead * kBand : next ? next + (ahead - p.k_tiles) * kBand : nullptr;
                for (int i = lane; to && i < 8 * kLines; i += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(to + (i >> 3) * 128 + (i & 7) * band));
            }
        }
        return;
    }
    if (warp >= WT) {   // a decoder: a share of every stage
        const bk::LaneWin<K2> win(lane);
        int stages = 0;
        for (int b = blockIdx.x; b < tiles; b += gridDim.x) stages += p.k_tiles;
        for (int n = 0; n < stages; ++n) {
            const int st = n % ST;
            ft::cta_mbarrier_wait(loaded + st, (n / ST) & 1u);
            decode_stage<K2>(tr + st * C::kTrellis, wt + st * kWgt, win, warp - WT, lane);
            ft::cta_fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) ft::cta_mbarrier_arrive(full + st);
        }
        return;
    }
    const int am = lane >> 3, a_row = 16 * warp + (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3), b_col = (am & 1) * 16;   // ldmatrix's four: two output tiles, 16 bytes and 16
    const int sf_tok = 16 * warp + (((lane & 1) << 3) | g);                   // the token whose scales this thread hands the mma
    int n = 0;
    for (int b = blockIdx.x; b < tiles; b += gridDim.x) {
        int e, row0, tok0, end;
        tile(b, e, row0, tok0, end);
        if (tok0 + 16 * warp >= end) {   // none of this warp's tokens is the expert's: it only gives the stages back
            for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                ft::cta_mbarrier_wait(full + n % ST, (n / ST) & 1u);
                __syncwarp();
                if (lane == 0) ft::cta_mbarrier_arrive(empty + n % ST);
            }
            continue;
        }
        const unsigned* sa = reinterpret_cast<const unsigned*>(p.a_scale) + (int64_t) (tok0 + sf_tok) * p.k_tiles;
        const bool sa_live = tok0 + sf_tok < end;
        unsigned sf_next = sa_live ? __ldg(sa) : 0u;
        float acc[16][4] = {};
        for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
            const int st = n % ST;
            const unsigned sf = sf_next;
            if (kt + 1 < p.k_tiles) sf_next = sa_live ? __ldg(sa + kt + 1) : 0u;
            ft::cta_mbarrier_wait(loaded + st, (n / ST) & 1u);   // (the activations are the producer's)
            ft::cta_mbarrier_wait(full + st, (n / ST) & 1u);
            const unsigned char *as = act + st * kAct, *ws = wt + st * kWgt;
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                unsigned af[4], bf[8][4];
                ft::ldmatrix_x4(af[0], af[1], af[2], af[3], ft::smem_addr(as + mx::sw(a_row, 32 * ks + a_col)));
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    ft::ldmatrix_x4(bf[j][0], bf[j][1], bf[j][2], bf[j][3], ft::smem_addr(ws + mx::sw(16 * j + b_row, 32 * ks + b_col)));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    mx::mma_mx(acc[2 * j], af, bf[j][0], bf[j][1], sf, kCodeScale, (unsigned short) ks);
                    mx::mma_mx(acc[2 * j + 1], af, bf[j][2], bf[j][3], sf, kCodeScale, (unsigned short) ks);
                }
            }
            ft::cta_fence_reads_before_refill();   // the stage's reads are ordered before the producer's refill
            __syncwarp();
            if (lane == 0) ft::cta_mbarrier_arrive(empty + st);
        }
        const uint8_t* blob = (const uint8_t*) p.blobs[e];
        const auto vec = [&](size_t off) { return (const __half2*) (blob + off) + row0 / 2; };
        hadamard(acc, q);
        scale_outputs(acc, vec(p.svh_off), 0.0078125f, q);
        const int tk0 = tok0 + 16 * warp + g;
        if constexpr (UP) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) {   // moe_mxfp8's squared ReLU
                    const float c = fmaxf(p.cap * mx::fast_tanh(acc[j][i] * p.inv_cap), 0.0f);
                    acc[j][i] = c * c;
                }
            scale_outputs(acc, vec(p.next_off), 1.0f, q);
            hadamard(acc, q);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tk0 + 8 * h;
                const bool live = tk < end;
                unsigned scales = 0;
#pragma unroll
                for (int hb = 0; hb < 4; ++hb) {   // four blocks of 32 values
                    float amax = 0.0f;
#pragma unroll
                    for (int r = 0; r < 4; ++r) amax = fmaxf(amax, fmaxf(fabsf(acc[4 * hb + r][2 * h]), fabsf(acc[4 * hb + r][2 * h + 1])));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    float inv;
                    scales |= (unsigned) mx::block_scale(amax, inv) << (8 * hb);
                    unsigned pp[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        pp[r] = (unsigned) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(acc[4 * hb + r][2 * h] * inv, acc[4 * hb + r][2 * h + 1] * inv),
                                                                               __NV_SATFINITE, __NV_E4M3);
                    // 4 lanes x 4 pairs transposed: a lane stores 8 bytes in a row
                    const bool odd = (q & 1) != 0, high = (q & 2) != 0;
                    const unsigned y01 = __shfl_xor_sync(0xffffffffu, odd ? pp[0] : pp[1], 1), y23 = __shfl_xor_sync(0xffffffffu, odd ? pp[2] : pp[3], 1);
                    const unsigned r01 = odd ? y01 | pp[1] << 16 : pp[0] | y01 << 16, r23 = odd ? y23 | pp[3] << 16 : pp[2] | y23 << 16;
                    const unsigned got = __shfl_xor_sync(0xffffffffu, high ? r01 : r23, 2);
                    if (live) *reinterpret_cast<uint2*>(p.out_codes + (int64_t) tk * p.w_rows + row0 + 32 * hb + 8 * q) = high ? make_uint2(got, r23) : make_uint2(r01, got);
                }
                if (live && q == 0) *reinterpret_cast<unsigned*>(p.out_scales + (int64_t) tk * (p.w_rows / 32) + row0 / 32) = scales;
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tk0 + 8 * h;
                float* to = p.dst + (int64_t) (tk < end ? p.dst_ids[tk] : 0) * p.w_rows + row0;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {   // a pair of lanes trades halves: 16 bytes in a row a lane
                    const bool odd = (q & 1) != 0;
                    const float *v0 = acc[j] + 2 * h, *v1 = acc[j + 1] + 2 * h, *send = odd ? v0 : v1;
                    const float x = __shfl_xor_sync(0xffffffffu, send[0], 1), y = __shfl_xor_sync(0xffffffffu, send[1], 1);
                    if (tk < end) *reinterpret_cast<float4*>(to + (j + odd) * 8 + 4 * (q >> 1)) = odd ? make_float4(x, y, v1[0], v1[1]) : make_float4(v0[0], v0[1], x, y);
                }
            }
        }
    }
}

__global__ void tiles_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk, int BT) {
    __shared__ int32_t s[1024];
    const int j = threadIdx.x;
    s[j] = j < n ? (bounds[j + 1] - bounds[j] + BT - 1) / BT : 0;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? s[j - o] : 0;
        __syncthreads();
        s[j] += v;
        __syncthreads();
    }
    if (j < n) blk[j + 1] = s[j];
    if (j == 0) blk[0] = 0;
}

template <int K2, bool UP>
void launch(const GemmArgs& p, cudaStream_t st) {
    static std::atomic<uint64_t> raised{0};   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !(raised.load(std::memory_order_acquire) & 1ull << dev)) {
        cudaFuncSetAttribute(gemm_kernel<K2, UP>, cudaFuncAttributeMaxDynamicSharedMemorySize, Tile<K2>::SMEM);
        ck("shared-memory opt-in");
        if (dev >= 0 && dev < 64) raised.fetch_or(1ull << dev, std::memory_order_release);
    }
    gemm_kernel<K2, UP><<<(unsigned) mx::sm_count(), Tile<K2>::NT, Tile<K2>::SMEM, st>>>(p);
}

// The products of one side's matrices, trellis of `type` at w_off in each blob, with the rows `act` of `cols` values.
template <bool UP>
void product(const Batch& b, int type, size_t w_off, const void* act, int cols, int w_rows, size_t svh_off, size_t next_off, cudaStream_t st) {
    GemmArgs p{};
    p.a_scale = static_cast<const uint8_t*>(act) + mx::scale_off(b.pairs, cols);
    p.blobs = b.blobs;
    p.bounds = b.bounds, p.blk = b.blk, p.dst_ids = b.dst_ids;
    p.w_off = w_off, p.svh_off = svh_off, p.next_off = next_off;
    p.n = b.n, p.w_rows = w_rows, p.k_tiles = cols / BK;
    p.cap = b.L->relu2_cap, p.inv_cap = 1.0f / p.cap;
    p.out_codes = static_cast<uint8_t*>(b.hidden), p.out_scales = p.out_codes + mx::scale_off(b.pairs, w_rows);
    p.dst = b.out;
    mx::tmap(&p.act, act, b.pairs, cols, cols, BK, kBox, CU_TENSOR_MAP_SWIZZLE_128B);
    int p2 = 1;
    while (p2 < b.n) p2 <<= 1;
    switch (bk::cpu::exl3_k2(type)) {
#define X(K2)                                                                                       \
    case K2:                                                                                        \
        tiles_kernel<<<1, p2, 0, st>>>(b.bounds, b.n, b.blk, Tile<K2>::BT);                         \
        launch<K2, UP>(p, st);                                                                      \
        break;
        X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#undef X
        default: basalt::log::error("basalt", "prefill exl3 experts: type %d", type); std::exit(1);
    }
    ck(UP ? "up products" : "down products");
}

}  // namespace

bool takes(const kernels::NativeExpertLayout& L) {
    return bk::cpu::exl3_supported(L.gu_type) && bk::cpu::exl3_supported(L.d_type) && !bk::cpu::stq_pair_supported(L.gu_type) &&
           !bk::cpu::stq_pair_supported(L.d_type) && L.relu2_cap > 0.0f && L.n_embd % kH == 0 && L.n_ff % kH == 0;
}

void experts(const Batch& b, void* stream) {
    if (b.n <= 0 || b.pairs <= 0) return;
    const kernels::NativeExpertLayout& L = *b.L;
    if (!takes(L) || b.n > 1024 || b.pairs >= (int64_t) 1 << 24) {
        basalt::log::error("basalt", "prefill exl3 experts: %d of [%lld x %lld], types %d and %d, %lld pairs", b.n, (long long) L.n_ff, (long long) L.n_embd,
                           L.gu_type, L.d_type, (long long) b.pairs);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int E = (int) L.n_embd, F = (int) L.n_ff;
    // the six fp16 vectors at the blob's end: the up's suh [E] and svh [F], as many zeros, the down's suh [F] and svh [E]
    const size_t vec = L.bytes - bk::cpu::exl3_vec_bytes(E, F), down = vec + 4 * (size_t) (E + F);
    auto* in = static_cast<uint8_t*>(b.in);
    inputs_kernel<<<(unsigned) (2 * mx::sm_count()), 32 * std::min(E / kH, 12), 0, st>>>(b.lat, b.tok, b.blobs, b.bounds, b.n, vec, E, in,
                                                                                         in + mx::scale_off(b.pairs, E));
    ck("inputs");
    product<true>(b, L.gu_type, L.up_off, b.in, E, F, vec + 2 * (size_t) E, down, st);
    product<false>(b, L.d_type, L.down_off, b.hidden, F, E, down + 2 * (size_t) F, 0, st);
}

}  // namespace basalt::prefill::exl3
