// src/models/deepseek41/ops.cu - small device helpers for the DeepSeek layer loop.
#include "models/deepseek41/ops.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/deepseek41/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};

__global__ void k_add(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_wsum(const float* rows, const float* w, int n_rows, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < n_rows; ++k) s += w[k] * rows[(size_t) k * n + i];
    out[i] = s;
}

__global__ void k_wsum_ptrs(RowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[k][i] : 0.f;   // all loads in flight before the sum
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[k] * v[k];
    out[i] = add ? s + add[i] : s;
}

__global__ void k_wsum_window(WindowRowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[t * n_rows + k][i] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

__global__ void k_copy_words(const int* src, int* dst, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

template <int N>
struct PutWords {
    int w[N];
};

template <int N>
__global__ void k_put_words(const PutWords<N> s, int* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

constexpr int kScatterPairs = 85;   // (i, lo, hi) triples a PutWords<256> launch carries

__global__ void k_scatter_u64(const PutWords<kPutWords> s, unsigned long long* tab, int n) {
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        tab[s.w[3 * j]] = (unsigned long long) (uint32_t) s.w[3 * j + 1] | ((unsigned long long) (uint32_t) s.w[3 * j + 2] << 32);
}

constexpr int kPlanMaxEnt = 512, kPlanMaxExpert = 1024;

__global__ void __launch_bounds__(256) k_dev_expert_plan(const int32_t* __restrict__ ids, int n_ent, int K,
                                                         const unsigned long long* __restrict__ tab, int n_expert,
                                                         unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups,
                                                         int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int gid[kPlanMaxExpert];
    __shared__ int ent_e[kPlanMaxEnt], ent_g[kPlanMaxEnt], cnt[kPlanMaxEnt];
    __shared__ unsigned long long ent_p[kPlanMaxEnt];
    for (int i = threadIdx.x; i < n_expert; i += blockDim.x) gid[i] = -1;
    for (int r = threadIdx.x; r < n_ent; r += blockDim.x) {
        const int e = ids[r];
        ent_e[r] = e;
        ent_p[r] = (e >= 0 && e < n_expert) ? tab[e] : 0ull;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int r = 0; r < n_ent; ++r) {
        if (!ent_p[r]) {
            ent_g[r] = -1;
            continue;
        }
        int g = gid[ent_e[r]];
        if (g < 0) {
            g = ng++;
            gid[ent_e[r]] = g;
            grp_ptr[g] = ent_p[r];
            cnt[g] = 0;
        }
        ent_g[r] = g;
        ++cnt[g];
    }
    int s = 0;
    for (int g = 0; g < ng; ++g) {
        grp_start[g] = s;
        const int c = cnt[g];
        cnt[g] = s;
        s += c;
    }
    grp_start[ng] = s;
    *n_groups = ng;
    for (int r = 0; r < n_ent; ++r) {
        const int g = ent_g[r];
        if (g < 0) continue;
        const int j = cnt[g]++;
        ent_dst[j] = r;
        ent_tok[j] = r / K;
    }
}

__global__ void k_copy_rows(const float4* __restrict__ src, float4* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_stage_rows_q8_1(const float* __restrict__ x, float* __restrict__ dst_host,
                                  Q81Block* __restrict__ dst_q8, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    dst_host[i] = xi;
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    const int ib = i >> 5, iqs = i & 31;
    dst_q8[ib].qs[iqs] = q;
    if (iqs == 0) dst_q8[ib].ds = kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void broadcast_streams_block(const float4* __restrict__ src, float4* __restrict__ dst,
                                                        int n4, int bx, int tx, int bdim, int t) {
    const int i = bx * bdim + tx;
    if (i >= n4) return;
    const float4 v = src[(size_t) t * n4 + i];
    float4* row = dst + (size_t) t * kHcMult * n4;
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) row[(size_t) s * n4 + i] = v;
}

__global__ void k_broadcast_streams(const float4* __restrict__ src, float4* __restrict__ dst, int n4) {
    broadcast_streams_block(src, dst, n4, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.y);
}

constexpr int kArgmaxBlocks = 64;
constexpr int kArgmaxBatch = 8;
struct ArgmaxWs {
    float val[kArgmaxBlocks];
    int idx[kArgmaxBlocks];
    unsigned done;
};

// First largest value wins on ties (lowest index), as a sequential scan with a strict > does.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Each block scans a strided slice of one row; the last block to finish reduces the block results.
__device__ __forceinline__ void argmax_row_stage(const float* x, int n, int* out, ArgmaxWs* ws, int bx, int gdx,
                                                 int tx, int bdx) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ bool last;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = bx * bdx + tx; i < n; i += gdx * bdx)
        if (better(x[i], i, bv, bi)) bv = x[i], bi = i;
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((tx & 31) == 0) sv[tx >> 5] = bv, si[tx >> 5] = bi;
    __syncthreads();
    if (tx < 32) {
        const int nw = bdx >> 5;
        bv = tx < nw ? sv[tx] : -INFINITY;
        bi = tx < nw ? si[tx] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (tx == 0) {
            ws->val[bx] = bv;
            ws->idx[bx] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gdx - 1) == (unsigned) (gdx - 1);
        }
    }
    __syncthreads();
    if (!last || tx >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = tx; b < gdx; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int*) &ws->idx[b];
        if (better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (tx == 0) *out = bi == 0x7fffffff ? 0 : bi;
}

__global__ void k_argmax(const float* x, int n, int* out, ArgmaxWs* ws) {
    argmax_row_stage(x, n, out, ws, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, (int) blockDim.x);
}

__global__ void k_argmax_rows(const float* x, int n, int* out, ArgmaxWs* ws) {
    const int r = (int) blockIdx.y;
    argmax_row_stage(x + (size_t) r * n, n, out + r, ws + r, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x,
                     (int) blockDim.x);
}

}  // namespace

size_t argmax_workspace_bytes() { return (size_t) kArgmaxBatch * sizeof(ArgmaxWs); }

void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream) {
    k_argmax<<<kArgmaxBlocks, 256, 0, (cudaStream_t) stream>>>(x, n, out, (ArgmaxWs*) ws);
}

void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* add) {
    k_wsum_window<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream) {
    if (n_rows <= 0) return;
    if (n_rows == 1) {
        argmax_index(x, n, out, ws, stream);
        return;
    }
    for (int r0 = 0; r0 < n_rows; r0 += kArgmaxBatch) {
        const int nr = std::min(kArgmaxBatch, n_rows - r0);
        k_argmax_rows<<<dim3(kArgmaxBlocks, (unsigned) nr), 256, 0, (cudaStream_t) stream>>>(
            x + (size_t) r0 * n, n, out + r0, (ArgmaxWs*) ws);
    }
}

void copy_words(const void* src, void* dst, int n_words, void* stream) {
    kernels::launch_pdl(k_copy_words, dim3(1), dim3(64), 0, (cudaStream_t) stream, (const int*) src, (int*) dst,
                        n_words);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= kPutWords) {
        PutWords<kPutWords> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        k_put_words<kPutWords><<<1, kPutWords, 0, (cudaStream_t) stream>>>(s, (int*) dst, n_words);
        return;
    }
    if (n_words <= kPutWordsMid) {
        PutWords<kPutWordsMid> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        k_put_words<kPutWordsMid><<<1, 1024, 0, (cudaStream_t) stream>>>(s, (int*) dst, n_words);
        return;
    }
    for (int w0 = 0; w0 < n_words; w0 += kPutWordsWide) {
        const int n = std::min(kPutWordsWide, n_words - w0);
        PutWords<kPutWordsWide> s;
        std::memcpy(s.w, (const int*) src + w0, (size_t) n * 4);
        k_put_words<kPutWordsWide><<<1, 1024, 0, (cudaStream_t) stream>>>(s, (int*) dst + w0, n);
    }
}

void scatter_u64(const uint32_t* pairs, int n, unsigned long long* tab, void* stream) {
    for (int j0 = 0; j0 < n; j0 += kScatterPairs) {
        const int m = std::min(kScatterPairs, n - j0);
        PutWords<kPutWords> s{};
        std::memcpy(s.w, pairs + 3 * j0, (size_t) m * 12);
        k_scatter_u64<<<1, 128, 0, (cudaStream_t) stream>>>(s, tab, m);
    }
}

void dev_expert_plan(const int32_t* ids, int n_ent, int K, const unsigned long long* tab, int n_expert,
                     unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                     int32_t* ent_tok, void* stream) {
    k_dev_expert_plan<<<1, 256, 0, (cudaStream_t) stream>>>(ids, n_ent, K, tab, n_expert, grp_ptr, grp_start, n_groups,
                                                            ent_dst, ent_tok);
}

void copy_rows(const float* src, float* dst, int n, void* stream) {
    const int n4 = n / 4;
    k_copy_rows<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(src),
                                                                      reinterpret_cast<float4*>(dst), n4);
}

void stage_rows_q8_1(const float* x, float* dst_host, void* dst_q8_1, int n_tokens, int n_embd, void* stream) {
    const int n = n_tokens * n_embd;
    if (n <= 0) return;
    k_stage_rows_q8_1<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dst_host,
                                                                          static_cast<Q81Block*>(dst_q8_1), n);
}

void broadcast_streams(const float* src, float* dst, int n_tokens, int n_embd, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int n4 = n_embd / 4;
    k_broadcast_streams<<<dim3((n4 + 255) / 256, (unsigned) n_tokens), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), n4);
}

void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream,
                           const float* add) {
    k_wsum_ptrs<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream) {
    k_wsum<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out);
}

void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    rms_norm_rows(x, w, n_tokens, n, eps, out, stream);
}

void add_inplace(float* out, const float* a, int n, void* stream) { add(out, a, out, n, stream); }

void add(const float* a, const float* b, float* out, int n, void* stream) {
    k_add<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(a, b, out, n);
}

}  // namespace basalt::models::deepseek41
