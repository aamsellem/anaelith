// src/models/qwen4exp/kernels/qsa_shift.cu - see include/basalt/models/qwen4exp/kernels/qsa_shift.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_shift.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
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

// One block a row, a thread a value.
__global__ void __launch_bounds__(kIdx) rows_lift_kernel(const float* __restrict__ pooled, long long stride, long long row, int turns, QsaTurn turn,
                                                         float* __restrict__ out) {
    const int d = threadIdx.x, pair = d & 31;
    const float* y = pooled + (size_t) (row + blockIdx.x) * stride;
    float v = y[d];
    if (turns && d < kGroup) v = d < kHalf ? y[pair] * turn.c[pair] - y[pair + kHalf] * turn.s[pair] : y[pair] * turn.s[pair] + y[pair + kHalf] * turn.c[pair];
    out[(size_t) blockIdx.x * kIdx + d] = v;
}

__global__ void __launch_bounds__(kIdx) rows_drop_kernel(float* __restrict__ pooled, long long stride, long long row, const float* __restrict__ in) {
    const int d = threadIdx.x;
    pooled[(size_t) (row + blockIdx.x) * stride + d] = in[(size_t) blockIdx.x * kIdx + d];
}

// A cell's key into its record, a warp a cell: four codes a thread, written as words (the record may lie across the bus).
__device__ __forceinline__ void key_store(const float (&x)[4], uint8_t* rec, int lane) {
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const q8_group gs = q8_group_quant(m);
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = gs.sf > 0.0f ? __float2int_rn(__fdiv_rn(x[i], gs.sf)) : 0;
        q = q < -gs.qcap ? -gs.qcap : (q > gs.qcap ? gs.qcap : q);
        w |= ((uint32_t) q & 0xffu) << (8 * i);
    }
    reinterpret_cast<uint32_t*>(rec)[lane] = w;
    if (lane == 0) reinterpret_cast<uint32_t*>(rec)[32] = gs.sbits;
}

__global__ void __launch_bounds__(256) keys_save_kernel(const float* __restrict__ raw, long long n, uint8_t* __restrict__ out) {
    const long long c = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (c >= n) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(raw + c * kIdx)[lane];
    const float x[4] = {q8_1_finite(v.x), q8_1_finite(v.y), q8_1_finite(v.z), q8_1_finite(v.w)};
    key_store(x, out + c * kIdxKeyBytes, lane);
}

// The angle a pooled row at `pos` has for a pair, as the indexer's append computes it.
__device__ __forceinline__ void row_angle(long long pos, float theta_scale, int pair, float& c, float& s) {
    rope_scaled_angle((float) pos * powf(theta_scale, (float) pair), 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, pair, c, s);
}

__global__ void __launch_bounds__(256) keys_of_rows_kernel(const float* __restrict__ pooled, long long stride, const float* __restrict__ gamma,
                                                           float theta_scale, long long cell, long long n, uint8_t* __restrict__ out) {
    const long long i = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= n) return;
    const int lane = threadIdx.x & 31;
    const long long row = (cell + i) / 4;
    const float* y = pooled + (size_t) row * stride;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane * 4 + j;
        float v = y[d];
        if (d < kGroup) {   // turned back
            const int pair = d & 31;
            float c, s;
            row_angle(row * 4, theta_scale, pair, c, s);
            v = d < kHalf ? y[pair] * c + y[pair + kHalf] * s : y[pair + kHalf] * c - y[pair] * s;
        }
        x[j] = gamma[d] != 0.0f ? q8_1_finite(v / gamma[d]) : 0.0f;
    }
    key_store(x, out + i * kIdxKeyBytes, lane);
}

// One block a row (native_qsa_indexer_body.inc, append_blocks): the mean of the cells' keys, RMS-normed, times gamma, turned to the first
// cell's position.
__global__ void __launch_bounds__(kIdx) rows_pool_kernel(const uint8_t* __restrict__ keys, long long lo, long long hi, const float* __restrict__ gamma,
                                                         float eps, float theta_scale, long long row, float* __restrict__ pooled, long long stride) {
    const long long r = row + blockIdx.x;
    const int d = threadIdx.x;
    float sum = 0.0f;
    int cells = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long c = r * 4 + j;
        if (c < lo || c >= hi) continue;
        const uint8_t* rec = keys + (size_t) (c - lo) * kIdxKeyBytes;
        sum += (float) reinterpret_cast<const int8_t*>(rec)[d] * f32_from_f16(*reinterpret_cast<const uint16_t*>(rec + kIdx));
        ++cells;
    }
    if (cells == 0) return;
    __shared__ float values[kIdx], part[4];
    const float mean = sum / (float) cells;
    float sq = mean * mean;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((d & 31) == 0) part[d >> 5] = sq;
    __syncthreads();
    values[d] = rsqrtf((part[0] + part[1] + part[2] + part[3]) / kIdx + eps) * mean * gamma[d];
    __syncthreads();
    float y = values[d];
    if (d < kGroup) {
        const int pair = d & 31;
        float c, s;
        row_angle(r * 4, theta_scale, pair, c, s);
        y = d < kHalf ? values[pair] * c - values[pair + kHalf] * s : values[pair] * s + values[pair + kHalf] * c;
    }
    pooled[(size_t) r * stride + d] = y;
}

}  // namespace

QsaTurn qsa_turn(int64_t delta, double freq_base) {
    QsaTurn t;
    for (int i = 0; i < kHalf; ++i) {
        const double a = (double) delta * std::pow(freq_base, -2.0 * i / kGroup);
        t.c[i] = (float) std::cos(a), t.s[i] = (float) std::sin(a);
    }
    return t;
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

void qsa_rows_lift(const float* pooled, int64_t stride, int64_t row, int64_t n, const QsaTurn* turn, float* out, void* stream) {
    if (n <= 0) return;
    rows_lift_kernel<<<(unsigned) n, kIdx, 0, (cudaStream_t) stream>>>(pooled, stride, row, turn != nullptr, turn ? *turn : QsaTurn{}, out);
    check("qsa_rows_lift");
}

void qsa_rows_drop(float* pooled, int64_t stride, int64_t row, int64_t n, const float* in, void* stream) {
    if (n <= 0) return;
    rows_drop_kernel<<<(unsigned) n, kIdx, 0, (cudaStream_t) stream>>>(pooled, stride, row, in);
    check("qsa_rows_drop");
}

namespace {
float theta_scale_of(double freq_base) { return powf((float) freq_base, -2.0f / kGroup); }   // as native_qsa_indexer_append_batch
}  // namespace

void idx_keys_save(const float* raw, int64_t n, uint8_t* out, void* stream) {
    if (n <= 0) return;
    keys_save_kernel<<<(unsigned) ((n + 7) / 8), 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    check("idx_keys_save");
}

void idx_keys_of_rows(const float* pooled, int64_t stride, const float* gamma, double freq_base, int64_t cell, int64_t n, uint8_t* out, void* stream) {
    if (n <= 0) return;
    keys_of_rows_kernel<<<(unsigned) ((n + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, stride, gamma, theta_scale_of(freq_base), cell, n, out);
    check("idx_keys_of_rows");
}

void idx_rows_pool(const uint8_t* keys, int64_t lo, int64_t hi, const float* gamma, float eps, double freq_base, int64_t row, int64_t n,
                   float* pooled, int64_t stride, void* stream) {
    if (n <= 0 || hi <= lo) return;
    rows_pool_kernel<<<(unsigned) n, kIdx, 0, (cudaStream_t) stream>>>(keys, lo, hi, gamma, eps, theta_scale_of(freq_base), row, pooled, stride);
    check("idx_rows_pool");
}

}  // namespace basalt::kernels
