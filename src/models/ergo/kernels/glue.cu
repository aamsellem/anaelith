// src/models/ergo/kernels/glue.cu - see include/basalt/models/ergo/kernels.hpp.
#include "basalt/models/ergo/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::ergo {
namespace {

constexpr int kThreads = 256;

// The block's sum of v (every thread gets it).
__device__ float block_sum(float v) {
    __shared__ float red[kThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w];
        total = s;
    }
    __syncthreads();
    const float t = total;
    __syncthreads();
    return t;
}

__device__ float block_max(float v) {
    __shared__ float red[kThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s = fmaxf(s, red[w]);
        total = s;
    }
    __syncthreads();
    const float t = total;
    __syncthreads();
    return t;
}

// one block per head of q|k|v
__global__ void __launch_bounds__(kThreads) qk_norm_rope_kernel(const float* __restrict__ qkv, const float* __restrict__ qn,
                                                                const float* __restrict__ kn, int n_head, int n_kv, int hd,
                                                                float eps, int rope, float base, long long pos, long long cell,
                                                                float* __restrict__ q, __half* __restrict__ kc,
                                                                __half* __restrict__ vc) {
    const int h = blockIdx.x;
    const float* src = qkv + (long long) h * hd;
    if (h >= n_head + n_kv) {   // v: stored as it is
        const int vh = h - n_head - n_kv;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) vc[(cell * n_kv + vh) * hd + i] = __float2half_rn(src[i]);
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += src[i] * src[i];
    const float r = rsqrtf(block_sum(ss) / (float) hd + eps);
    const float* w = h < n_head ? qn : kn;
    for (int p = threadIdx.x; p < hd / 2; p += blockDim.x) {
        float x0 = src[2 * p] * r * w[2 * p], x1 = src[2 * p + 1] * r * w[2 * p + 1];
        if (rope) {
            const float th = (float) ((double) pos * pow((double) base, -2.0 * p / hd));
            float sn, cs;
            sincosf(th, &sn, &cs);
            const float a = x0 * cs - x1 * sn, b = x0 * sn + x1 * cs;
            x0 = a;
            x1 = b;
        }
        if (h < n_head) {
            q[(long long) h * hd + 2 * p] = x0;
            q[(long long) h * hd + 2 * p + 1] = x1;
        } else {
            const long long o = (cell * n_kv + (h - n_head)) * hd + 2 * p;
            kc[o] = __float2half_rn(x0);
            kc[o + 1] = __float2half_rn(x1);
        }
    }
}

__global__ void __launch_bounds__(kThreads) post_norm_residual_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                                                      const float* __restrict__ resid, float eps, int n,
                                                                      float* __restrict__ x) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += y[i] * y[i];
    const float r = rsqrtf(block_sum(ss) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = y[i] * r * w[i] + x[i] * resid[i];
}

__global__ void __launch_bounds__(kThreads) relu2_scaled_kernel(const float* __restrict__ u, int n, float* __restrict__ h) {
    const float* ur = u + (long long) blockIdx.x * n;
    float* hr = h + (long long) blockIdx.x * n;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = fmaxf(ur[i], 0.0f);
        m = fmaxf(m, v * v);
    }
    m = block_max(m);
    int k = 0;
    while (k < 126 && ldexpf(m, -k) * 32.0f > 32768.0f) ++k;
    const float s = ldexpf(1.0f, -k);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = fmaxf(ur[i], 0.0f);
        hr[i] = __fmul_rn(__fmul_rn(v, v), s);
    }
}

__global__ void __launch_bounds__(kThreads) moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                                               const int32_t* __restrict__ ids, int k,
                                                               const float* __restrict__ pen, const float* __restrict__ sh,
                                                               const float* __restrict__ sh_w, float eps, int n,
                                                               float* __restrict__ ffn) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += sh[i] * sh[i];
    float r = rsqrtf(block_sum(ss) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) ffn[i] = sh[i] * r * sh_w[i];
    for (int j = 0; j < k; ++j) {
        const float* yj = y + (long long) j * n;
        const float* pj = pen + (long long) ids[j] * n;
        ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += yj[i] * yj[i];
        r = rsqrtf(block_sum(ss) / (float) n + eps) * w[j];
        for (int i = threadIdx.x; i < n; i += blockDim.x) ffn[i] += yj[i] * r * pj[i];
    }
}

__global__ void copy_flagged_kernel(const float* __restrict__ src, const uint8_t* __restrict__ flag, int n,
                                    float* __restrict__ dst) {
    if (!flag[blockIdx.x]) return;
    const long long o = (long long) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[o + i] = src[o + i];
}

__global__ void fill_kernel(float* x, long long n, float v) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
        x[i] = v;
}

}  // namespace

void qk_norm_rope(const float* qkv, const float* q_norm, const float* k_norm, int n_head, int n_kv, int hd, float eps,
                  bool rope, float base, int64_t pos, int64_t cell, float* q, uint16_t* k_cache, uint16_t* v_cache,
                  void* stream) {
    qk_norm_rope_kernel<<<n_head + 2 * n_kv, 64, 0, (cudaStream_t) stream>>>(
        qkv, q_norm, k_norm, n_head, n_kv, hd, eps, rope ? 1 : 0, base, (long long) pos, (long long) cell, q,
        (__half*) k_cache, (__half*) v_cache);
}

void post_norm_residual(const float* y, const float* w, const float* resid, float eps, int n, float* x, void* stream) {
    post_norm_residual_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(y, w, resid, eps, n, x);
}

void relu2_scaled(const float* u, int rows, int n, float* h, void* stream) {
    relu2_scaled_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(u, n, h);
}

void moe_combine(const float* y, const float* w, const int32_t* ids, int k, const float* pen, const float* sh,
                 const float* sh_w, float eps, int n, float* ffn, void* stream) {
    moe_combine_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(y, w, ids, k, pen, sh, sh_w, eps, n, ffn);
}

void copy_flagged_rows(const float* src, const uint8_t* flag, int rows, int n, float* dst, void* stream) {
    if (rows > 0) copy_flagged_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(src, flag, n, dst);
}

void fill_f32(float* x, int64_t n, float v, void* stream) {
    fill_kernel<<<(unsigned) ((n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024), 256, 0, (cudaStream_t) stream>>>(
        x, (long long) n, v);
}

}  // namespace basalt::models::ergo
