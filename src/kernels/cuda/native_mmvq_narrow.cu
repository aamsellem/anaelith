// src/kernels/cuda/native_mmvq_narrow.cu - MXFP8 matrices kept in 6, 5 or 4 bits a weight (anaelith; see
// include/basalt/kernels/native_mmvq.hpp), against the Q8_1 activations of every other native_mmvq type.
//
// A row is n_in / 128 groups of 4 scale bytes, then four 16-byte planes (a nibble a weight), then for 5 and 6 bits four
// planes of the bits left (4 and 8 bytes). The codes are E2M3 (6), E2M2 (5) and E2M1 (4): each value is an E4M3 value too,
// so a narrow matrix widens to MXFP8 exactly and its product has the bits of native_mxfp8_mmvq on the widened matrix
// (native_mmvq_mx.cu's tree). Lane t of a row's fragment reads its 8 weights (4 t .. 4 t + 3 and 16 more) in one nibble
// word: of its pair j, the first weight in bits 4 j .. 4 j + 3, the second 16 bits up. The extra bits lie the same way: the
// signs of the pairs' first weights in bits 0..3 and of their second in 4..7, then (6 bits) the last mantissa bits. Shifted
// into place a code's exponent and mantissa are the f16 2^-14 times its value (an exponent of 0 is f16's subnormal), and
// the stored scale has that 2^14 in it.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"
#include "native_mmvq_mx_epilogue.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMx8Group = 132;
constexpr int kScaleUp = 14;   // the f16 operands' 2^-14
__host__ __device__ constexpr int group_bytes(int bits) { return 4 + 16 * bits; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t place(uint32_t w, int up) { return up >= 0 ? w << up : w >> -up; }

/// The f16 pairs of a lane's 8 weights of block u of a row (a[j] pair j), and the block's scale.
template <int BITS, int WPB>
__device__ __forceinline__ float narrow_weights(const uint8_t* row, int u, int t, uint32_t (&a)[4]) {
    const uint8_t* grp = row + (int64_t) (u >> 2) * group_bytes(BITS);
    const uint8_t* at = grp + 4 + 16 * (u & 3) + 4 * t;
    uint32_t w;
    if constexpr (WPB >= 16) asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(w) : "l"(at));
    else w = __ldg(reinterpret_cast<const uint32_t*>(at));
    if constexpr (BITS == 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = (place(w, 9 - 4 * j) & 0x0E000E00u) | (place(w, 12 - 4 * j) & 0x80008000u);
    } else {
        const uint8_t* more = grp + 68 + (u & 3) * 4 * (BITS - 4) + (BITS - 4) * t;
        uint32_t s, m = 0;
        if constexpr (BITS == 5) {
            s = __ldg(more);
        } else {
            const uint32_t x = __ldg(reinterpret_cast<const uint16_t*>(more));
            s = x & 0xFFu;
            m = x >> 8;
            m |= m << 12;
        }
        s |= s << 12;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = (place(w, 8 - 4 * j) & 0x0F000F00u) | (place(s, 15 - j) & 0x80008000u);
            if constexpr (BITS == 6) a[j] |= place(m, 7 - j) & 0x00800080u;
        }
    }
    return mxmma::ue8m0_f32(__ldg(grp + (u & 3)));
}
#endif

/// mx_mmvq_stage's plain case on narrow rows: rows [row0, row0 + 16) of W times columns [col0, col0 + 8 CT) of X into
/// y_base + (col0 + col) * ld + row.
template <int BITS, int CT, int WPB>
__device__ __forceinline__ void narrow_stage(const uint8_t* __restrict__ W, const uint32_t* X, float* __restrict__ y_base,
                                             int n_in, int ncols, int64_t ld, int row0, int col0, int tid, float* s_part) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kChains = 32 / WPB;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = (int64_t) (n_in / 128) * group_bytes(BITS), xw = (int64_t) nb * 9;
    const uint8_t* wra = W + (int64_t) (row0 + g) * rb;
    const uint8_t* wrb = wra + 8 * rb;
    const uint32_t *xg[CT], *x0[CT], *x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? X + cg * xw : nullptr;
        x0[ct] = c0 < ncols ? X + c0 * xw : nullptr;
        x1[ct] = c0 + 1 < ncols ? X + (c0 + 1) * xw : nullptr;
    }
    float acc[CT][kChains][4] = {};
    constexpr float kZero[4] = {};
#pragma unroll 4
    for (int m = 0; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t pa[4], pb[4];
        const float dwa = narrow_weights<BITS, WPB>(wra, u, t, pa), dwb = narrow_weights<BITS, WPB>(wrb, u, t, pb);
        const uint32_t a0[4] = {pa[0], pb[0], pa[1], pb[1]}, a1[4] = {pa[2], pb[2], pa[3], pb[3]};
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;
            const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u, q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            float c[4];
            uint32_t b00, b01, b10, b11;
            mxmma::s8x4_half2(q0, b00, b01);
            mxmma::s8x4_half2(q1, b10, b11);
            mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
            mxmma::mma_f16_k16(c, a1, b10, b11, c);
            acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
            acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
            acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
            acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int at = (2 * t + (q & 1)) * 16 + 8 * (q >> 1) + g;
            float v;
            if constexpr (WPB == 8) v = __fadd_rn(__fadd_rn(acc[ct][0][q], acc[ct][2][q]), __fadd_rn(acc[ct][1][q], acc[ct][3][q]));
            else v = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            s_part[at * (WPB + 1) + wp_hi * 8 + wp_lo] = v;
        }
        __syncthreads();
        if (tid < 128 && col0 + 8 * ct + (tid >> 4) < ncols) {
            const float* p = s_part + tid * (WPB + 1);
            float z[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) z[w] = p[w];
                else z[w] = __fadd_rn(p[w], p[8 + w]);
            }
            const float r0 = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
            const float r1 = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
            y_base[(int64_t) (col0 + 8 * ct + (tid >> 4)) * ld + row0 + (tid & 15)] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) W; (void) X; (void) y_base; (void) n_in; (void) ncols; (void) ld; (void) row0; (void) col0; (void) tid; (void) s_part;
    __trap();
#endif
}

template <int BITS, int CT, int WPB>
__global__ void __launch_bounds__(32 * WPB) narrow_kernel(const uint8_t* __restrict__ W, const uint32_t* X, float* __restrict__ Y,
                                                          int n_in, int n_out, int ncols) {
    __shared__ float s_part[128 * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    narrow_stage<BITS, CT, WPB>(W, X, Y, n_in, ncols, n_out, (int) blockIdx.x * 16, (int) blockIdx.y * 8 * CT, (int) threadIdx.x, s_part);
}

// mx_mmvq_relu2_q8_1_kernel on narrow rows: 32 rows a block as two groups of 16, their outputs in shared memory, then the
// clamped ReLU^2 into q8_1 codes, a warp a column.
template <int BITS, int CT, int WPB>
__global__ void __launch_bounds__(64 * WPB) narrow_relu2_kernel(const uint8_t* __restrict__ W, const uint32_t* X, uint8_t* q_out,
                                                                int n_in, int n_out, int ncols, float cap) {
    constexpr int kR = 32, kG = 32 * WPB;
    __shared__ float s_part[2][128 * (WPB + 1)];
    __shared__ float s_y[kMxEpiMaxCols * kR];
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x, h = tid / kG;
    const int64_t rb = (int64_t) (n_in / 128) * group_bytes(BITS);
    narrow_stage<BITS, CT, WPB>(W + ((int64_t) blockIdx.x * kR + 16 * h) * rb, X, s_y + 16 * h, n_in, ncols, kR, 0, 0, tid - h * kG, s_part[h]);
    __syncthreads();
    const int c = tid >> 5, lane = tid & 31;
    if (c < ncols) mx_epi::relu2_q8_1_warp(s_y[c * kR + lane], cap, q_out + ((int64_t) c * (n_out / 32) + blockIdx.x) * 36, lane);
}

/// |x| in units of 2^-M rounded to E2M<M> (nearest, ties to even), as its code.
template <int M>
__device__ __forceinline__ uint32_t e2m_code(float a) {
    constexpr int kMax = (4 << M) - 1;
    const float unit = (float) (1 << M);
    const int e = a < 2.0f ? 0 : a < 4.0f ? 1 : 2;   // the step doubles from 2 and from 4
    const int q = (int) rintf(fminf(a, 8.0f) * unit / (float) (1 << e));
    return (uint32_t) min(q + (e << M), kMax);   // a value rounded up to the next power of two is that power's code
}
template <int M>
__device__ __forceinline__ float e2m_value(uint32_t code) {
    const int e = (int) (code >> M), m = (int) (code & ((1u << M) - 1u));
    return e == 0 ? (float) m / (1 << M) : (float) ((1 << M) + m) / (1 << M) * (float) (1 << (e - 1));
}

// A block of 32 weights a warp: of the scales from the one that holds the largest weight down (two more, which clip it), the one
// with the least squared error.
template <int BITS, bool BF16>
__global__ void narrow_pack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t blocks, double* err) {
    constexpr int M = BITS - 3;
    const int64_t id = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (id >= blocks) return;
    const int lane = threadIdx.x & 31, u = (int) (id & 3);   // the groups of a matrix follow one another, here and there
    uint8_t* d = dst + (id >> 2) * group_bytes(BITS);
    float x;   // |weight| 2^(127 - scale)
    uint32_t sign;
    int scale = 127;
    if constexpr (BF16) {
        const uint32_t c = reinterpret_cast<const uint16_t*>(src)[id * 32 + lane];
        x = __uint_as_float((c & 0x7FFFu) << 16);
        sign = c >> 15;
    } else {
        const uint8_t* s = src + (id >> 2) * kMx8Group;
        const uint32_t c = s[4 + 32 * u + lane];
        const int e = (c >> 3) & 15, m = c & 7;
        scale = s[u];
        x = scale == 255 ? 0.0f : e == 0 ? ldexpf((float) m, -9) : ldexpf((float) (8 + m), e - 10);
        sign = c >> 7;
    }
    float top = x;
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const float most = e2m_value<M>((4u << M) - 1u);
    int k0 = 0;
    if (top > 0.0f) {
        k0 = ilogbf(top) - 2;
        if (top > ldexpf(most, k0)) ++k0;
    }
    int best = k0;
    float least = INFINITY;
    for (int k = k0; k > k0 - 3; --k) {
        const float e = ldexpf(e2m_value<M>(e2m_code<M>(ldexpf(x, -k))), k) - x;
        float sum = e * e;
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (sum < least) least = sum, best = k;
    }
    const uint32_t code = e2m_code<M>(ldexpf(x, -best));
    if (err) {   // the squared error and the squares, in the weights' own scale
        float sq = x * x;
#pragma unroll
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) {
            const double w = ldexp(1.0, 2 * (scale - 127));
            atomicAdd(err, (double) least * w);
            atomicAdd(err + 1, (double) sq * w);
        }
    }
    // lane t's word: weights 4 t .. 4 t + 3 (pairs 0 and 1) and 16 more (pairs 2 and 3)
    const int t = (lane & 15) >> 2, j = ((lane >> 1) & 1) + 2 * (lane >> 4), second = lane & 1;
    const uint32_t nib = BITS == 4 ? code | sign << 3 : code >> (BITS == 6);
    uint32_t w = nib << (4 * j + 16 * second), more = 0;
    if (BITS >= 5) more = sign << (j + 4 * second);
    if (BITS == 6) more |= (code & 1u) << (8 + j + 4 * second);
    // the 8 weights of a t gather on the lane of the first
    const auto gather = [](uint32_t v) {
        v |= __shfl_xor_sync(0xffffffffu, v, 1);
        v |= __shfl_xor_sync(0xffffffffu, v, 2);
        return v | __shfl_xor_sync(0xffffffffu, v, 16);
    };
    w = gather(w);
    more = gather(more);
    if (lane < 16 && (lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(d + 4 + 16 * u + 4 * t) = w;
        if (BITS == 5) d[68 + 4 * u + t] = (uint8_t) more;
        if (BITS == 6) *reinterpret_cast<uint16_t*>(d + 68 + 8 * u + 2 * t) = (uint16_t) more;
    }
    if (lane == 0) d[u] = (uint8_t) (top > 0.0f ? min(max(scale + best, 1) + kScaleUp, 254) : 127);
}

template <int BITS, bool BF16>
__global__ void narrow_widen_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t blocks) {
    constexpr int M = BITS - 3;
    pdl_wait();
    const int64_t id = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (id >= blocks) return;
    const int lane = threadIdx.x & 31, u = (int) (id & 3);
    const uint8_t* s = src + (id >> 2) * group_bytes(BITS);
    const int t = lane >> 2 & 3, j = ((lane >> 1) & 1) + 2 * (lane >> 4), second = lane & 1;
    const uint32_t nib = *reinterpret_cast<const uint32_t*>(s + 4 + 16 * u + 4 * t) >> (4 * j + 16 * second) & 15u;
    uint32_t code = nib, sign;
    if (BITS == 4) {
        sign = nib >> 3;
        code = nib & 7u;
    } else if (BITS == 5) {
        sign = s[68 + 4 * u + t] >> (j + 4 * second) & 1u;
    } else {
        const uint32_t more = *reinterpret_cast<const uint16_t*>(s + 68 + 8 * u + 2 * t);
        sign = more >> (j + 4 * second) & 1u;
        code = nib << 1 | (more >> (8 + j + 4 * second) & 1u);
    }
    if constexpr (BF16) {   // at most four bits of mantissa: exact
        const float v = ldexpf(e2m_value<M>(code), (int) s[u] - kScaleUp - 127);
        reinterpret_cast<uint16_t*>(dst)[id * 32 + lane] = (uint16_t) (__float_as_uint(v) >> 16 | sign << 15);
        return;
    }
    uint8_t* d = dst + (id >> 2) * kMx8Group;
    uint32_t e = code >> M, m = code & ((1u << M) - 1u), out;
    if (e == 0) {   // m 2^-M, a normal E4M3 value
        const int top = m ? 31 - __clz((int) m) : 0;
        out = m ? (uint32_t) (7 + top - M) << 3 | ((m << (3 - top)) & 7u) : 0u;
    } else {
        out = (6u + e) << 3 | m << (3 - M);
    }
    const uint32_t byte = out | sign << 7;
    uint32_t w = byte << (8 * (lane & 3));
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(d + 4 + 32 * u + lane) = w;
    if (lane == 0) d[u] = (uint8_t) (s[u] - kScaleUp);
}

void checked(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + " launch: " + cudaGetErrorString(e));
}
void check_shape(const char* what, int bits, int n_in, int n_out, int out_mult, const void* w) {
    if (bits < 4 || bits > 6 || n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % out_mult != 0 || !w || (reinterpret_cast<uintptr_t>(w) & 3) != 0)
        throw std::invalid_argument(std::string(what) + ": 4 to 6 bits, n_in a multiple of 128, n_out of " + std::to_string(out_mult) + ", aligned weights");
}

template <int BITS>
void mmvq(const uint8_t* w, const uint32_t* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / 16), (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    // 17 to 24 columns (a copy window of --spec 16) on tiles of their own: one pass over the weights, 16 warps' bursts
    if (ncols > 16 && ncols <= 24)
        launch_pdl(narrow_kernel<BITS, 3, 16>, dim3((unsigned) (n_out / 16)), dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    else if (ct == 4 && (BITS == 6 || n_in > 6144)) launch_pdl(narrow_kernel<BITS, 4, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    else if (ct == 4) launch_pdl(narrow_kernel<BITS, 4, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    else if (n_in < 1536) {
        if (ct == 1) launch_pdl(narrow_kernel<BITS, 1, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        else launch_pdl(narrow_kernel<BITS, 2, 8>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (ct == 1) launch_pdl(narrow_kernel<BITS, 1, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    else launch_pdl(narrow_kernel<BITS, 2, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
}

template <int BITS>
void mmvq_relu2(const uint8_t* w, const uint32_t* x, uint8_t* q, int n_in, int n_out, int ncols, float cap, cudaStream_t s) {
    const dim3 grid((unsigned) (n_out / 32));
    if (ncols <= 8) launch_pdl(narrow_relu2_kernel<BITS, 1, 16>, grid, dim3(1024), 0, s, w, x, q, n_in, n_out, ncols, cap);
    else launch_pdl(narrow_relu2_kernel<BITS, 2, 16>, grid, dim3(1024), 0, s, w, x, q, n_in, n_out, ncols, cap);
}

}  // namespace

std::size_t native_narrow_bytes(int bits, int n_in, int n_out) { return (std::size_t) n_out * (std::size_t) (n_in / 128) * (std::size_t) group_bytes(bits); }

void native_narrow_pack(int bits, const void* weights, bool bf16, void* narrow, int n_in, int n_out, double* err, void* stream) {
    check_shape("native_narrow_pack", bits, n_in, n_out, 1, weights);
    const auto* s = static_cast<const uint8_t*>(weights);
    auto* d = static_cast<uint8_t*>(narrow);
    const int64_t blocks = (int64_t) n_out * (n_in / 32);
    const auto st = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) ((blocks + 7) / 8);
#define PACK(B) (bf16 ? narrow_pack_kernel<B, true><<<grid, 256, 0, st>>>(s, d, blocks, err) : narrow_pack_kernel<B, false><<<grid, 256, 0, st>>>(s, d, blocks, err))
    if (bits == 4) PACK(4);
    else if (bits == 5) PACK(5);
    else PACK(6);
#undef PACK
    checked("native_narrow_pack");
}

void native_narrow_widen(int bits, const void* narrow, void* weights, bool bf16, int n_in, int n_out, void* stream) {
    check_shape("native_narrow_widen", bits, n_in, n_out, 1, narrow);
    const auto* s = static_cast<const uint8_t*>(narrow);
    auto* d = static_cast<uint8_t*>(weights);
    const int64_t blocks = (int64_t) n_out * (n_in / 32);
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) ((blocks + 7) / 8));
#define WIDEN(B) (bf16 ? launch_pdl(narrow_widen_kernel<B, true>, grid, dim3(256), 0, st, s, d, blocks) : launch_pdl(narrow_widen_kernel<B, false>, grid, dim3(256), 0, st, s, d, blocks))
    if (bits == 4) WIDEN(4);
    else if (bits == 5) WIDEN(5);
    else WIDEN(6);
#undef WIDEN
    checked("native_narrow_widen");
}

void native_narrow_mmvq(int bits, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    check_shape("native_narrow_mmvq", bits, n_in, n_out, 16, weights);
    if (ncols <= 0 || !x_q8_1 || !y) throw std::invalid_argument("native_narrow_mmvq: no columns or no rows");
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (bits == 4) mmvq<4>(w, x, y, n_in, n_out, ncols, s);
    else if (bits == 5) mmvq<5>(w, x, y, n_in, n_out, ncols, s);
    else mmvq<6>(w, x, y, n_in, n_out, ncols, s);
    checked("native_narrow_mmvq");
}

void native_narrow_mmvq_relu2_q8_1(int bits, const void* weights, const void* x_q8_1, void* q_out, int n_in, int n_out, int ncols, float cap,
                                   void* stream) {
    check_shape("native_narrow_mmvq_relu2_q8_1", bits, n_in, n_out, 32, weights);
    if (ncols < 1 || ncols > kMxEpiMaxCols || !x_q8_1 || !q_out || q_out == x_q8_1 || (reinterpret_cast<uintptr_t>(q_out) & 7) != 0)
        throw std::invalid_argument("native_narrow_mmvq_relu2_q8_1: 1 to 16 columns into a buffer of their own");
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    auto* q = static_cast<uint8_t*>(q_out);
    const auto s = static_cast<cudaStream_t>(stream);
    if (bits == 4) mmvq_relu2<4>(w, x, q, n_in, n_out, ncols, cap, s);
    else if (bits == 5) mmvq_relu2<5>(w, x, q, n_in, n_out, ncols, cap, s);
    else mmvq_relu2<6>(w, x, q, n_in, n_out, ncols, cap, s);
    checked("native_narrow_mmvq_relu2_q8_1");
}

}  // namespace basalt::kernels
