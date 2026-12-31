// src/models/qwen4exp/kernels/qsa_shift.cu - see include/basalt/models/qwen4exp/kernels/qsa_shift.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_shift.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kGroup = 64, kHalf = 32, kIdx = 128;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

void check_shape(const QsaShapes& s) {
    if (s.head_dim != 256 || s.n_rot != kGroup || s.idx_dim != kIdx || s.idx_block != 4 || s.page_size <= 0)
        basalt::throw_invalid("qsa_shift: another geometry than 256-wide heads, 64 rotated values and 128-wide pooled rows");
}

// One block a cell and head, 64 threads: the group of the 64 rotated keys, a value a thread, then the head's other bytes, two words a
// thread. A head's part of the scratch: K 256 bytes, V 256, four K scales, four V scales.
__global__ void __launch_bounds__(64) cells_lift_kernel(QsaShiftPools p, long long from, int turns, QsaTurn turn, int heads, int page_size,
                                                        uint8_t* __restrict__ packed) {
    const int t = threadIdx.x, h = blockIdx.x;
    const long long i = blockIdx.y, cell = from + i;
    const long long row = ((long long) p.page_table[cell / page_size] * heads + h) * page_size + cell % page_size;
    const int8_t* k = p.k_q + row * 256;
    const uint32_t* kw = reinterpret_cast<const uint32_t*>(k);
    const uint32_t* vw = reinterpret_cast<const uint32_t*>(p.v_q + row * 256);
    uint8_t* out = packed + (i * heads + h) * (512 + 16);
    uint32_t* ow = reinterpret_cast<uint32_t*>(out);
    uint16_t* os = reinterpret_cast<uint16_t*>(out + 512);
    if (t >= 16) ow[t] = kw[t];
    ow[64 + t] = vw[t];
    if (t >= 1 && t < 4) os[t] = p.k_scale[row * 4 + t];
    if (t < 4) os[4 + t] = p.v_scale[row * 4 + t];
    if (!turns) {
        if (t < 16) ow[t] = kw[t];
        if (t == 0) os[0] = p.k_scale[row * 4];
        return;
    }
    __shared__ float x[64], warp_max[2];
    const float sc = f32_from_f16(p.k_scale[row * 4]);
    x[t] = isfinite(sc) ? (float) k[t] * sc : 0.0f;
    __syncthreads();
    const int pair = t & 31;
    const float a = x[pair], b = x[pair + kHalf];
    const float y = q8_1_finite(t < kHalf ? a * turn.c[pair] - b * turn.s[pair] : a * turn.s[pair] + b * turn.c[pair]);
    float m = fabsf(y);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (pair == 0) warp_max[t >> 5] = m;
    __syncthreads();
    // rounded as every writer of the cache does (kv_q8.cu)
    const q8_group gs = q8_group_quant(fmaxf(warp_max[0], warp_max[1]));
    int q = 0;
    if (gs.sf > 0.0f) {
        q = __float2int_rn(__fdiv_rn(y, gs.sf));
        q = q < -gs.qcap ? -gs.qcap : (q > gs.qcap ? gs.qcap : q);
    }
    reinterpret_cast<int8_t*>(out)[t] = (int8_t) q;
    if (t == 0) os[0] = gs.sbits;
}

__global__ void __launch_bounds__(64) cells_drop_kernel(QsaShiftPools p, long long to, int heads, int page_size, const uint8_t* __restrict__ packed) {
    const int t = threadIdx.x, h = blockIdx.x;
    const long long i = blockIdx.y, cell = to + i;
    const long long row = ((long long) p.page_table[cell / page_size] * heads + h) * page_size + cell % page_size;
    const uint8_t* in = packed + (i * heads + h) * (512 + 16);
    reinterpret_cast<uint32_t*>(p.k_q + row * 256)[t] = reinterpret_cast<const uint32_t*>(in)[t];
    reinterpret_cast<uint32_t*>(p.v_q + row * 256)[t] = reinterpret_cast<const uint32_t*>(in)[64 + t];
    if (t < 4) {
        p.k_scale[row * 4 + t] = reinterpret_cast<const uint16_t*>(in + 512)[t];
        p.v_scale[row * 4 + t] = reinterpret_cast<const uint16_t*>(in + 512)[4 + t];
    }
}

__device__ __forceinline__ float turned(const float* y, const QsaTurn& r, int d) {
    if (d >= kGroup) return y[d];
    const int pair = d & 31;
    return d < kHalf ? y[pair] * r.c[pair] - y[pair + kHalf] * r.s[pair] : y[pair] * r.s[pair] + y[pair + kHalf] * r.c[pair];
}

// One block a row, a thread a value.
__global__ void __launch_bounds__(kIdx) rows_lift_kernel(const float* __restrict__ pooled, long long stride, long long row, int mixed, QsaRowMix mix,
                                                         float* __restrict__ out) {
    const int d = threadIdx.x;
    float* o = out + (size_t) blockIdx.x * kIdx;
    const float* y = pooled + (size_t) (row + blockIdx.x + (mixed ? mix.first : 0)) * stride;
    if (!mixed) {
        o[d] = y[d];
        return;
    }
    const float ya = turned(y, mix.a, d);
    if (mix.wb == 0.0f) {
        o[d] = ya;
        return;
    }
    // as long as the two rows are on average: a row's length is its layer's, whatever its cells
    __shared__ float part[3][4];
    const float yb = turned(y + stride, mix.b, d), u = mix.wa * ya + mix.wb * yb;
    float s[3] = {ya * ya, yb * yb, u * u};
    for (int j = 0; j < 3; ++j) {
        for (int k = 16; k > 0; k >>= 1) s[j] += __shfl_xor_sync(0xffffffffu, s[j], k);
        if ((d & 31) == 0) part[j][d >> 5] = s[j];
    }
    __syncthreads();
    float n[3];
    for (int j = 0; j < 3; ++j) n[j] = sqrtf(part[j][0] + part[j][1] + part[j][2] + part[j][3]);
    const float want = (mix.wa * n[0] + mix.wb * n[1]) / (mix.wa + mix.wb);
    o[d] = n[2] > 0.0f ? u * (want / n[2]) : ya;
}

__global__ void __launch_bounds__(kIdx) rows_drop_kernel(float* __restrict__ pooled, long long stride, long long row, const float* __restrict__ in) {
    const int d = threadIdx.x;
    pooled[(size_t) (row + blockIdx.x) * stride + d] = in[(size_t) blockIdx.x * kIdx + d];
}

int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

}  // namespace

QsaTurn qsa_turn(int64_t delta, double freq_base) {
    QsaTurn t;
    for (int i = 0; i < kHalf; ++i) {
        const double a = (double) delta * std::pow(freq_base, -2.0 * i / kGroup);
        t.c[i] = (float) std::cos(a), t.s[i] = (float) std::sin(a);
    }
    return t;
}

// New block b holds the old cells block * b - delta on: the rows from floor((block * b - delta) / block) = b + first.
QsaRowMix qsa_row_mix(int64_t delta, int64_t block, double freq_base) {
    QsaRowMix m;
    m.first = floor_div(-delta, block);
    const int64_t into = -delta - m.first * block;   // the first old row's cells left of the new block
    m.wa = (float) (block - into) / (float) block, m.wb = (float) into / (float) block;
    m.a = qsa_turn(-m.first * block, freq_base), m.b = qsa_turn(-(m.first + 1) * block, freq_base);
    return m;
}

void qsa_cells_lift(const QsaShiftPools& p, int64_t from, int64_t n, const QsaTurn* turn, const QsaShapes& s, void* packed, void* stream) {
    if (n <= 0) return;
    check_shape(s);
    cells_lift_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) n), 64, 0, (cudaStream_t) stream>>>(
        p, from, turn != nullptr, turn ? *turn : QsaTurn{}, (int) s.n_head_kv, (int) s.page_size, static_cast<uint8_t*>(packed));
    check("qsa_cells_lift");
}

void qsa_cells_drop(const QsaShiftPools& p, int64_t to, int64_t n, const QsaShapes& s, const void* packed, void* stream) {
    if (n <= 0) return;
    check_shape(s);
    cells_drop_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) n), 64, 0, (cudaStream_t) stream>>>(
        p, to, (int) s.n_head_kv, (int) s.page_size, static_cast<const uint8_t*>(packed));
    check("qsa_cells_drop");
}

void qsa_rows_lift(const float* pooled, int64_t stride, int64_t row, int64_t n, const QsaRowMix* mix, float* out, void* stream) {
    if (n <= 0) return;
    rows_lift_kernel<<<(unsigned) n, kIdx, 0, (cudaStream_t) stream>>>(pooled, stride, row, mix != nullptr, mix ? *mix : QsaRowMix{}, out);
    check("qsa_rows_lift");
}

void qsa_rows_drop(float* pooled, int64_t stride, int64_t row, int64_t n, const float* in, void* stream) {
    if (n <= 0) return;
    rows_drop_kernel<<<(unsigned) n, kIdx, 0, (cudaStream_t) stream>>>(pooled, stride, row, in);
    check("qsa_rows_drop");
}

}  // namespace basalt::kernels
