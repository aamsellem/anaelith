// src/prefill/mx8_tiles.cuh - what the MXFP8 products on TMA tiles share (mx8_dense.cu, exl3_experts.cu): the tensor maps, the block-scaled
// mma and the 128-byte swizzle of its fragments.
#pragma once

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::mxfp8 {
namespace {

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// moe_mxfp8's mma: byte `bid` of each thread's scale word scales k32 step bid
__device__ __forceinline__ void mma_mx(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa,
                                       unsigned sfb, unsigned short bid) {
    constexpr unsigned short tid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"(tid), "r"(sfb),
                   "h"(bid), "h"(tid));
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
// A [rows][pitch] byte matrix (`width` bytes of each row addressed) as a map with boxes of box_w bytes x box_rows.
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t width, int64_t pitch, int box_w, int box_rows,
          CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) width, (cuuint64_t) rows}, str[1] = {(cuuint64_t) pitch};
    const cuuint32_t box[2] = {(cuuint32_t) box_w, (cuuint32_t) box_rows}, es[2] = {1, 1};
    const CUresult cr = f == nullptr
                            ? CUDA_ERROR_NOT_FOUND
                            : f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill mxfp8 dense: tensor map for a [%lld x %lld] matrix (err=%d base=%p)",
                           (long long) rows, (long long) width, (int) cr, base);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}
int sm_count() {
    static std::atomic<int> n[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const int d = dev >= 0 && dev < 64 ? dev : 0;
    int v = n[d].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n[d].store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace
}  // namespace basalt::prefill::mxfp8
