// src/kernels/cuda/kv_select.cu - sparse reads of a streamed K/V cache (kv_select.hpp).
#include "basalt/kernels/kv_select.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int HD = 256;
constexpr int kRowGroup = 4;   // window rows whose queries sit in shared memory at once

__device__ __forceinline__ float far_k(const KvFar& f, int64_t row, int d) {
    if (f.q8.k) return (float) f.q8.k[row * HD + d] * __half2float(__ushort_as_half(f.q8.ks[row * (HD / 64) + d / 64]));
    return __half2float(__ushort_as_half(f.k[row * HD + d]));
}

// the first cell of the window's local span (block-aligned from `at`), the cells before it in scored blocks
__device__ __forceinline__ int64_t local_start(int64_t p, int64_t at, const KvSelect& s) {
    const int64_t l = p - s.local;
    if (l <= at) return at;
    return at + (l - at) / s.block * s.block;
}
__device__ __forceinline__ int64_t cand_blocks(int64_t p, int64_t at, const KvSelect& s) {
    return min((local_start(p, at, s) - at) / s.block, s.max_blocks);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void index_update_kernel(KvFar far, KvSelect s, int n_kv, int64_t pos_host, int T, const int32_t* pos_dev) {
    const int64_t p = pos_dev ? (int64_t) pos_dev[0] : pos_host;
    const int64_t hi = p + T, at = far.at;
    if (hi <= at) return;
    const int64_t lo = p > at ? p : at;
    const int64_t b = (lo - at) / s.block + blockIdx.x;
    const int64_t c0 = at + b * s.block;
    if (c0 >= hi || b >= s.max_blocks) return;
    const int64_t c1 = min(c0 + (int64_t) s.block, hi);
    const int h = blockIdx.y, d = threadIdx.x;
    float mn = INFINITY, mx = -INFINITY;
    for (int64_t c = c0; c < c1; ++c) {
        const float v = far_k(far, (c - at) * n_kv + h, d);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const size_t o = ((size_t) b * n_kv + h) * HD + d;
    s.kmin[o] = __half_as_ushort(__float2half_rd(mn));
    s.kmax[o] = __half_as_ushort(__float2half_ru(mx));
}

// per window row and KV head, each far block's score: the best over the group's heads of q . mid + alpha |q| . rad
__global__ void score_kernel(const float* __restrict__ q, int T, int n_head, int n_kv, int64_t at, KvSelect s,
                             const int32_t* pos_dev) {
    extern __shared__ float qs[];   // [kRowGroup * G][HD]
    const int h = blockIdx.y, G = n_head / n_kv;
    const int64_t nb = cand_blocks((int64_t) pos_dev[0], at, s);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int t0 = 0; t0 < T; t0 += kRowGroup) {
        const int nr = min(kRowGroup, T - t0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < nr * G * HD; idx += blockDim.x) {
            const int v = idx / HD, d = idx - v * HD, i = v / G, g = v - i * G;
            qs[idx] = q[((size_t) (t0 + i) * n_head + h * G + g) * HD + d];
        }
        __syncthreads();
        for (int64_t b = (int64_t) blockIdx.x * nw + warp; b < s.max_blocks; b += (int64_t) gridDim.x * nw) {
            if (t0 == 0 && h == 0 && lane == 0) s.flag[b] = 0xffffffffu;
            float best[kRowGroup];
#pragma unroll
            for (int i = 0; i < kRowGroup; ++i) best[i] = -INFINITY;
            if (b < nb) {
                const size_t o = ((size_t) b * n_kv + h) * HD + lane * 8;
                const uint4 mnw = *reinterpret_cast<const uint4*>(s.kmin + o), mxw = *reinterpret_cast<const uint4*>(s.kmax + o);
                const __half* mnh = reinterpret_cast<const __half*>(&mnw);
                const __half* mxh = reinterpret_cast<const __half*>(&mxw);
                float mid[8], rad[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float lo = __half2float(mnh[e]), up = __half2float(mxh[e]);
                    mid[e] = 0.5f * (lo + up);
                    rad[e] = 0.5f * (up - lo) * s.alpha;
                }
                for (int v = 0; v < nr * G; ++v) {
                    const float4* qv = reinterpret_cast<const float4*>(qs + v * HD + lane * 8);
                    const float4 x = qv[0], y = qv[1];
                    const float qq[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc += qq[e] * mid[e] + fabsf(qq[e]) * rad[e];
                    acc = warp_sum(acc);
                    const int i = v / G;
#pragma unroll
                    for (int k = 0; k < kRowGroup; ++k)
                        if (k == i) best[k] = fmaxf(best[k], acc);
                }
            }
            if (lane == 0)
                for (int i = 0; i < nr; ++i) s.score[((size_t) (t0 + i) * n_kv + h) * s.max_blocks + b] = best[i];
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// A block's key: its score, or just under its predecessor's when that is higher (BasinKV's successor co-fetch: a line
// whose key tokens end one block and whose value tokens start the next keeps both).
__device__ __forceinline__ uint32_t block_key(const float* sc, int64_t b) {
    const float own = sc[b];
    if (b == 0) return order_key(own);
    const float prev = nextafterf(sc[b - 1], -INFINITY);
    return order_key(fmaxf(own, prev));
}

// per KV head: its `blocks` best scored blocks flagged (ties broken by arrival)
__global__ void topk_kernel(KvSelect s, int n_kv, int64_t at, const int32_t* pos_dev) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    const int64_t nb = cand_blocks((int64_t) pos_dev[0], at, s);
    const int k = s.blocks;
    if (nb <= k) {
        for (int64_t b = tid; b < nb; b += nt) atomicMin(&s.flag[b], (uint32_t) t);
        return;
    }
    const float* sc = s.score + ((size_t) t * n_kv + h) * s.max_blocks;
    __shared__ int cnt, ties;
    uint32_t prefix = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = prefix | (1u << bit);
        if (tid == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int64_t b = tid; b < nb; b += nt) c += block_key(sc, b) >= cand;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if ((tid & 31) == 0 && c) atomicAdd(&cnt, c);
        __syncthreads();
        if (cnt >= k) prefix = cand;
        __syncthreads();
    }
    if (tid == 0) {
        cnt = 0;
        ties = 0;
    }
    __syncthreads();
    int c = 0;
    for (int64_t b = tid; b < nb; b += nt) c += block_key(sc, b) > prefix;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((tid & 31) == 0 && c) atomicAdd(&cnt, c);
    __syncthreads();
    const int need = k - cnt;
    for (int64_t b = tid; b < nb; b += nt) {
        const uint32_t key = block_key(sc, b);
        if (key > prefix || (key == prefix && atomicAdd(&ties, 1) < need)) atomicMin(&s.flag[b], (uint32_t) t);
    }
}

// the kept blocks into s.list, row 0's first, then row 1's new ones, ... up to s.list_cap; their count and the window's
// first cell in the compact view
__global__ void list_kernel(KvSelect s, int T, int64_t at, const int32_t* pos_dev) {
    __shared__ int part[1024];
    __shared__ int filled;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int64_t p = (int64_t) pos_dev[0];
    const int64_t loc0 = local_start(p, at, s);
    const int64_t nb = cand_blocks(p, at, s);
    const int64_t per = (nb + nt - 1) / nt, b0 = tid * per, b1 = min(b0 + per, nb);
    if (tid == 0) filled = 0;
    for (int t = 0; t < T; ++t) {
        __syncthreads();
        const int base = filled;
        if (base >= s.list_cap) break;
        int c = 0;
        for (int64_t b = b0; b < b1; ++b) c += s.flag[b] == (uint32_t) t;
        part[tid] = c;
        __syncthreads();
        for (int o = 1; o < nt; o <<= 1) {   // inclusive scan
            const int v = tid >= o ? part[tid - o] : 0;
            __syncthreads();
            part[tid] += v;
            __syncthreads();
        }
        int w = base + part[tid] - c;
        for (int64_t b = b0; b < b1 && w < s.list_cap; ++b)
            if (s.flag[b] == (uint32_t) t) s.list[w++] = (int32_t) b;
        __syncthreads();
        if (tid == nt - 1) filled = min(base + part[nt - 1], s.list_cap);
    }
    __syncthreads();
    if (tid == 0) {
        const int64_t count = filled;
        s.pos_eff[0] = (int32_t) (at + count * s.block + (p - loc0));
        s.pos_eff[1] = 0;
        s.pos_eff[2] = (int32_t) count;
    }
}

// compact row r: kept block r / block's cell r % block, then the local cells from the local start on
__global__ void gather_kernel(KvFar far, KvSelect s, int n_kv, int T, const int32_t* pos_dev) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + warp;
    const int64_t at = far.at, p = (int64_t) pos_dev[0];
    const int64_t loc0 = local_start(p, at, s);
    const int64_t nsel = (int64_t) s.pos_eff[2] * s.block, hi = p + T, nloc = hi > loc0 ? hi - loc0 : 0;
    if (r >= nsel + nloc || r >= s.compact_rows) return;
    const int64_t c = r < nsel ? at + (int64_t) s.list[r / s.block] * s.block + r % s.block : loc0 + (r - nsel);
    const int64_t src = (c - at) * n_kv, dst = r * n_kv;
    const KvFar& o = s.compact;
    if (far.q8.k) {
        const int n16 = n_kv * HD / 16;
        const uint4* ks = reinterpret_cast<const uint4*>(far.q8.k + src * HD);
        const uint4* vs = reinterpret_cast<const uint4*>(far.q8.v + src * HD);
        uint4* kd = reinterpret_cast<uint4*>(o.q8.k + dst * HD);
        uint4* vd = reinterpret_cast<uint4*>(o.q8.v + dst * HD);
        for (int i = lane; i < n16; i += 32) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
        const int ns = n_kv * (HD / 64);
        for (int i = lane; i < ns; i += 32) {
            o.q8.ks[dst * (HD / 64) + i] = far.q8.ks[src * (HD / 64) + i];
            o.q8.vs[dst * (HD / 64) + i] = far.q8.vs[src * (HD / 64) + i];
        }
    } else {
        const int n16 = n_kv * HD * 2 / 16;
        const uint4* ks = reinterpret_cast<const uint4*>(far.k + src * HD);
        const uint4* vs = reinterpret_cast<const uint4*>(far.v + src * HD);
        uint4* kd = reinterpret_cast<uint4*>(o.k + dst * HD);
        uint4* vd = reinterpret_cast<uint4*>(o.v + dst * HD);
        for (int i = lane; i < n16; i += 32) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    }
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void kv_index_update(const KvFar& far, const KvSelect& s, int n_kv, int64_t pos, int T, const int32_t* pos_dev, int max_touch,
                     void* stream) {
    if (!s.on() || far.at == INT64_MAX || T <= 0 || max_touch <= 0) return;
    index_update_kernel<<<dim3((unsigned) max_touch, (unsigned) n_kv), HD, 0, (cudaStream_t) stream>>>(far, s, n_kv, pos, T, pos_dev);
    check("kv_index_update");
}

void kv_select_gather(const float* q, int T, int n_head, int n_kv, const KvFar& far, const KvSelect& s, const int32_t* pos_dev,
                      void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (!s.on() || n_kv < 1 || n_head % n_kv || T < 1) {
        basalt::log::error("basalt", "kv_select_gather: invalid arguments");
        std::exit(1);
    }
    const int G = n_head / n_kv;
    const size_t smem = (size_t) kRowGroup * G * HD * sizeof(float);
    if (smem > 48 * 1024 || T > s.max_rows) {
        basalt::log::error("basalt", "kv_select_gather: %d query heads per KV head or %d rows is too many", G, T);
        std::exit(1);
    }
    const int nw = 8;
    const unsigned gx = (unsigned) std::max<int64_t>(1, std::min<int64_t>((s.max_blocks + nw - 1) / nw, 96));
    score_kernel<<<dim3(gx, (unsigned) n_kv), nw * 32, smem, st>>>(q, T, n_head, n_kv, far.at, s, pos_dev);
    topk_kernel<<<dim3((unsigned) n_kv, (unsigned) T), 1024, 0, st>>>(s, n_kv, far.at, pos_dev);
    list_kernel<<<1, 1024, 0, st>>>(s, T, far.at, pos_dev);
    gather_kernel<<<(unsigned) ((s.compact_rows + 3) / 4), 128, 0, st>>>(far, s, n_kv, T, pos_dev);
    check("kv_select_gather");
}

}  // namespace basalt::kernels
