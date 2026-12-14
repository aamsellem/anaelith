// include/basalt/models/ergo/kernels.hpp - Ergo's own glue kernels; the products, the router, the experts and the
// attention are the shared ones. Rows are fp32 and contiguous; every pointer is device memory.
#pragma once

#include <cstdint>

namespace basalt::models::ergo {

/// One token's fused q|k|v row (n_head + 2 n_kv heads of hd) after the projection: each q and k head RMS-normed (eps)
/// and scaled by q_norm / k_norm, rotated by `pos` in adjacent pairs when `rope` (theta = pos base^(-2i/hd)); q written
/// to `q` [n_head][hd], k and v rounded to fp16 into cache cell `cell` ([cell][n_kv][hd] each).
void qk_norm_rope(const float* qkv, const float* q_norm, const float* k_norm, int n_head, int n_kv, int hd, float eps,
                  bool rope, float base, int64_t pos, int64_t cell, float* q, uint16_t* k_cache, uint16_t* v_cache,
                  void* stream);

/// x = rmsnorm(y) * w + x * resid (n values, one row): a branch's post norm and the scaled residual.
void post_norm_residual(const float* y, const float* w, const float* resid, float eps, int n, float* x, void* stream);

/// h = relu(u)^2 times the power of two 2^-k (the least k with 32 max h <= 2^15) for each of `rows` rows of n values:
/// in the range of a q8_1 block's fp16 scale and sum. The scale is left in h: an RMS norm follows every use.
void relu2_scaled(const float* u, int rows, int n, float* h, void* stream);

/// One token's feed-forward output: ffn = sum_j w[j] rmsnorm(y[j]) * pen[ids[j]] + rmsnorm(sh) * sh_w, over the k
/// routed rows y [k][n] (the experts' outputs), their weights and ids, the per-expert norm rows pen [n_expert][n], and
/// the shared expert's output sh with its norm weight.
void moe_combine(const float* y, const float* w, const int32_t* ids, int k, const float* pen, const float* sh,
                 const float* sh_w, float eps, int n, float* ffn, void* stream);

/// Rows i of `src` into `dst` (n floats each) where flag[i] is set: the CPU's expert rows beside the card's.
void copy_flagged_rows(const float* src, const uint8_t* flag, int rows, int n, float* dst, void* stream);

/// The `pad` routed experts past `n` a router pads to: bias -1e30 so they are never chosen.
void fill_f32(float* x, int64_t n, float v, void* stream);

}  // namespace basalt::models::ergo
