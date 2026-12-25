// include/basalt/prefill/exl3_experts.hpp - a prompt chunk's gateless EXL3 experts (Mistral 5 Flash: mul1 codebook, h = max(c tanh(u / c), 0)^2)
// on the FP8 tensor cores without their Hadamard transforms ever touching a weight.
//
// An EXL3 matrix is W = diag(svh) (H T H / 128) diag(suh) on every 128 x 128 block, T the trellis' codebook values. Rebuilding W costs
// fourteen butterflies a weight whatever the rows, and three times its trellis' bytes to write and read back; here T goes from the trellis to
// the tensor cores inside the product, rounded to E4M3, and the transforms move to the rows: x H-transformed a block of 128 at a time (with suh) before its product, the output with svh after it. An
// up's epilogue does its own output's, the squared ReLU and the down's input's in registers.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::exl3 {

/// Whether `experts` takes a layer: EXL3 types with the mul1 codebook, gateless, both widths a multiple of 128.
bool takes(const kernels::NativeExpertLayout& L);
/// A batch of experts of a layer. Device pointers but L; blobs and planes 16-byte aligned.
struct Batch {
    const kernels::NativeExpertLayout* L = nullptr;
    int n = 0;                             ///< experts (<= 1024)
    const void* const* blobs = nullptr;    ///< [n]; an expert without rows is not read
    const int32_t* bounds = nullptr;       ///< [n + 1]: expert j's pairs are rows bounds[j] to bounds[j + 1]
    int32_t* blk = nullptr;                ///< [n + 1] scratch: the token tiles before each
    const int32_t *tok = nullptr, *dst_ids = nullptr;   ///< [pairs]: a pair's row of `lat` and its row of `out`
    const float* lat = nullptr;            ///< [rows][n_embd]
    float* out = nullptr;                  ///< [][n_embd]
    int64_t pairs = 0;                     ///< the planes' rows: at least bounds[n]
    void *in = nullptr, *hidden = nullptr; ///< scratch planes, act_bytes(pairs, n_embd) and act_bytes(pairs, n_ff) (moe_mxfp8.hpp); a pair's own rows
};
/// The batch's pairs through their experts into `out`: five launches, nothing read back.
void experts(const Batch& b, void* stream);

}  // namespace basalt::prefill::exl3
