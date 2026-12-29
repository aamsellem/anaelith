// src/models/mistral5/prompt_products.cpp - the prompt path's products (prompt.hpp).
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace mmq = basalt::prefill::mmq;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::lora(const LoraPair& l, const void* planes, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    if (l.b == nullptr) return;
    mx8_planes(l.a, planes, rows, m_.lora_rows(), st);
    lora_add(m_.lora_rows(), (int) l.a.rows, l.b, l.parts, y, ld_y, rows, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st, bool add) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    if (add) lora(g.add_in, xa + rows * g.in.K, rows, proj, g.in.rows, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

// A matrix kept in fewer bits as the same weights in MXFP8, in the prompt's scratch until the next one; any other as it is.
Mx8 PromptPath::wide(const Mx8& m, cudaStream_t st) {
    if (m.bits == 8) return m;
    bk::native_narrow_widen(m.bits, m.w, wide_, false, (int) m.K, (int) m.rows, st);
    bk::pdl_state().plain = std::max(bk::pdl_state().plain, 1);   // the product may read its weights before it waits
    return {wide_, m.rows, m.K};
}
const uint16_t* PromptPath::wide(const Bf16& m, cudaStream_t st) {
    if (m.bits == 16) return m.w;
    bk::native_narrow_widen(m.bits, m.w, wide_, true, (int) m.K, (int) m.rows, st);
    bk::pdl_state().plain = std::max(bk::pdl_state().plain, 1);
    return reinterpret_cast<const uint16_t*>(wide_);
}

void PromptPath::mx8_planes(const Mx8& narrow, const void* planes, int rows, float* y, cudaStream_t st) {
    const Mx8 m = wide(narrow, st);
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& narrow_up, const Mx8& narrow_down, int rows, float* y, cudaStream_t st) {
    const Mx8 up = wide(narrow_up, st);
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const Mx8 down = wide(narrow_down, st);
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    uint16_t* in = beside() && y == w_->routed ? out_act_ : act_;   // the shared MLP's update is live by then, its input is not
    bk::f32_to_bf16_bulk(x, in, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, in, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

// A layer of experts in a GGUF's types on MMQ: the pairs sorted by expert, each pair's latent row gathered as q8_1, then by
// slices of whole experts (kMmqSlice pairs at most, cut from the bounds read back): the up product into the slice's FP32
// hidden rows, the squared ReLU with the model's clamp, the rows as q8_1 for the down type, the down product to each
// pair's row of `out` (row r * k + slot). A pair's result is its own row against its expert's matrix whatever the slice.
void PromptPath::experts_mmq(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    const int64_t P = (int64_t) rows * g.n_used;
    const bk::NativeExpertLayout& L = m_.expert_layout(l);
    bk::moe_sort(ids, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    mmq::quantize(lat_f32_, eb_.tok, mq_a_, L.up_type, LT, LT, P, st);
    if (cudaMemcpyAsync(mq_bounds_h_, eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt experts: reading the bounds failed");
    // the slices, and each one's bounds from its first pair (the down product's rows are the slice's)
    struct Slice {
        int e0, e1, at;
        int64_t b0, rows, most;
    };
    std::vector<Slice> slices;
    int32_t* rel = mq_rel_h_ + (size_t) (mq_n_++ % 4) * (2 * NE + 2);
    int at = 0;
    for (int e0 = 0; e0 < NE;) {
        int e1 = e0 + 1;
        while (e1 < NE && mq_bounds_h_[e1 + 1] - mq_bounds_h_[e0] <= kMmqSlice) ++e1;
        Slice sl{e0, e1, at, mq_bounds_h_[e0], mq_bounds_h_[e1] - mq_bounds_h_[e0], 0};
        for (int e = e0; e <= e1; ++e) rel[at++] = mq_bounds_h_[e] - mq_bounds_h_[e0];
        for (int e = e0; e < e1; ++e) sl.most = std::max<int64_t>(sl.most, mq_bounds_h_[e + 1] - mq_bounds_h_[e]);
        if (sl.rows > kMmqSlice) throw std::runtime_error("mistral5 prompt experts: an expert with more pairs than a slice holds");
        if (sl.rows > 0) slices.push_back(sl);
        e0 = e1;
    }
    cudaMemcpyAsync(mq_rel_, rel, (size_t) at * 4, cudaMemcpyHostToDevice, st);
    mmq::Context& ctx = *static_cast<mmq::Context*>(mmq_);
    for (const Slice& sl : slices) {
        mmq::Product up;
        up.type = L.up_type;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = sl.e1 - sl.e0;
        up.w_ptrs = up_ptrs_ + (size_t) l * NE + sl.e0;
        up.xq = mq_a_;
        up.bounds = eb_.bounds + sl.e0;          // the pairs' rows of mq_a_
        up.ids = mq_ident_;                      // pair p's hidden row: p - b0
        up.total_rows = P;
        up.max_rows = sl.most;
        up.dst = mq_h_ - (ptrdiff_t) sl.b0 * F;
        up.ld_dst = F;
        ctx.run(up, st);
        relu2(mq_h_, mq_h_, sl.rows * F, g.clamp, st);
        mmq::quantize(mq_h_, nullptr, mq_h8_, L.d_type, F, F, sl.rows, st);
        mmq::Product dn;
        dn.type = L.d_type;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.n = up.n;
        dn.w_ptrs = dn_ptrs_ + (size_t) l * NE + sl.e0;
        dn.xq = mq_h8_;
        dn.bounds = mq_rel_ + sl.at;
        dn.ids = eb_.dst + sl.b0;
        dn.total_rows = sl.rows;
        dn.max_rows = sl.most;
        dn.dst = out;
        dn.ld_dst = LT;
        ctx.run(dn, st);
    }
}

bool PromptPath::exl3_layer(int l) const { return bk::cpu::exl3_supported(m_.expert_layout(l).up_type); }
bool PromptPath::mmq_layers() const {
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (!exl3_layer(l) && m_.expert_layout(l).up_type != kTypeMxfp4) return true;
    return false;
}
bool PromptPath::exl3_layers() const {
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (exl3_layer(l)) return true;
    return false;
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (exl3_layer(l)) exl3_rows(lat, rows, st);
    else if (!lat_ready) quantize_latent(lat, rows, st);
    if (mark) mark(12);
    lat_f32_ = lat;   // anaelith: MMQ layers read the float rows they gather
    if (staging_ && routed_) {
        ask(lat, ids, rows, st);
        return experts_routed(l, rows, out, st);
    }
    if (ring_) return experts_exl3(l, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    if (mark) mark(13);
    const auto next = [&] {
        std::string err;
        if (l + 1 < g.n_moe && !issue(l + 1, rows, st, err)) throw std::runtime_error(err);
    };
    // anaelith: MMQ layers wait on the host while they run (bounds and tables read back), so the next layer's copies go
    // out before them, into the other half of the staging, or they would start only once this layer is done
    const bool host_paced = !exl3_layer(l) && m_.expert_layout(l).up_type != kTypeMxfp4 && banks_ == 2;
    if (staging_ && !hold_ && host_paced) next();
    const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
    if (exl3_layer(l))
        experts_exl3(l, ids, rows, out, st);
    else if (m_.expert_layout(l).up_type != kTypeMxfp4)
        experts_mmq(l, ids, rows, out, st);
    else
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (!host_paced) next();
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
