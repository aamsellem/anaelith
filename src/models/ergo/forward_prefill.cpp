// src/models/ergo/forward_prefill.cpp - Forward::prefill: a prompt chunk through each block at once (see forward.hpp).
#include "models/ergo/forward.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/models/ergo/kernels.hpp"
#include "models/ergo/host_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::ergo {

// the products take at most 8 columns a launch: a chunk's rows go through in groups of 8, the weights read once a group
void Forward::mmvq_cols(int type, const void* w, const float* x, int n_in, int n_out, int cols, float* y) {
    for (int c0 = 0; c0 < cols; c0 += 8) {
        const int m = std::min(8, cols - c0);
        kernels::native_quantize_q8_1(x + (size_t) c0 * n_in, cxq_, n_in, m, stream_);
        kernels::native_mmvq(type, w, cxq_, y + (size_t) c0 * n_out, n_in, n_out, m, stream_);
    }
}

bool Forward::chunk_buffers(int rows, std::string& err) {
    if (chunk_cap_ > 0) return true;   // sized once: a wider chunk goes through in pieces of chunk_cap_ rows
    const int n = g_.n_embd, hd = g_.head_dim, nh = g_.n_head, nkv = g_.n_kv, k = g_.n_used;
    const int ff = std::max({g_.n_ff, g_.n_ff_shexp, g_.n_ff_exp});
    // the rows the card has room for beside the experts, a margin left for the products' own workspaces
    const uint64_t per_row = 4ull * (6 * n + (nh + 2 * nkv) * hd + 2 * nh * hd + 2 * ff + 2 * k * n + 256 + 2 * k) +
                             (uint64_t) std::max(n, std::max(ff, nh * hd)) / 32 * 36 + (uint64_t) k * (3ull * g_.n_ff_exp * 4 + 64);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const uint64_t margin = 320ull << 20;
    const int fit = free_b > margin ? (int) std::min<uint64_t>((free_b - margin) / per_row, 4096) : 0;
    if (fit < std::min(rows, 8)) {
        err = "ergo: no room on the card for a prompt chunk (" + std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    rows = std::min(rows, fit);
    const uint64_t R = (uint64_t) rows, E = R * k;
    chunk_alloc_ = true;
    cx_ = (float*) dev(R * n * 4);
    ca_ = (float*) dev(R * n * 4);
    cqkv_ = (float*) dev(R * (nh + 2 * nkv) * hd * 4);
    cq_ = (float*) dev(R * nh * hd * 4);
    catt_ = (float*) dev(R * nh * hd * 4);
    co_ = (float*) dev(R * n * 4);
    cu_ = (float*) dev(R * ff * 4);
    ch_ = (float*) dev(R * ff * 4);
    cy_ = (float*) dev(E * n * 4);
    cyh_ = (float*) dev(E * n * 4);
    csh_ = (float*) dev(R * n * 4);
    cffn_ = (float*) dev(R * n * 4);
    crlog_ = (float*) dev(R * 256 * 4);
    cwts_ = (float*) dev(E * 4);
    cxq_ = dev((uint64_t) std::max(n, std::max(ff, nh * hd)) / 32 * 36 * R);   // q8_1: 36 bytes a 32 values
    size_t es = 0;
    for (const Layer& L : layers_)
        if (L.n_pad) es = std::max(es, kernels::native_expert_scratch_bytes(L.L, (int64_t) E));
    cscr_ = es ? dev(es) : nullptr;
    ctok_in_ = (int32_t*) dev(R * 4);
    cids_ = (int32_t*) dev(E * 4);
    cstart_ = (int32_t*) dev((E + 2) * 4);
    cng_ = (int32_t*) dev(4);
    cdst_ = (int32_t*) dev(E * 4);
    cetok_ = (int32_t*) dev(E * 4);
    cgptr_ = (unsigned long long*) dev(E * 8);
    cflag_ = (uint8_t*) dev(E);
    if (!cx_ || !cxq_ || !cgptr_ || !cflag_ || cudaMallocHost((void**) &ch_a_, R * n * 4) != cudaSuccess ||
        cudaMallocHost((void**) &ch_y_, E * n * 4) != cudaSuccess || cudaMallocHost((void**) &ch_ids_, E * 4) != cudaSuccess ||
        cudaMallocHost((void**) &ch_flag_, E) != cudaSuccess) {
        err = "ergo: no room for a prompt chunk of " + std::to_string(rows) + " rows";
        return false;
    }
    chunk_alloc_ = false;
    chunk_cap_ = rows;
    return true;
}

void Forward::end_prompt() {
    if (chunk_cap_ == 0 && chunk_allocs_.empty()) return;
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    for (void* p : chunk_allocs_) cudaFree(p);
    chunk_allocs_.clear();
    for (void* p : {(void*) ch_a_, (void*) ch_y_, (void*) ch_ids_, (void*) ch_flag_})
        if (p) cudaFreeHost(p);
    ch_a_ = ch_y_ = nullptr;
    ch_ids_ = nullptr;
    ch_flag_ = nullptr;
    chunk_cap_ = 0;
}

bool Forward::prefill(const int32_t* tokens, int rows, int64_t pos0, std::vector<float>& x, std::vector<float>* logits,
                      std::string& err) {
    if (!chunk_buffers(rows, err)) return false;
    if (rows > chunk_cap_) {   // in pieces the card has room for
        const int n = g_.n_embd;
        std::vector<float> all, part;
        for (int r0 = 0; r0 < rows; r0 += chunk_cap_) {
            const int m = std::min(chunk_cap_, rows - r0);
            if (!span_.embed) part.assign(x.begin() + (size_t) r0 * n, x.begin() + (size_t) (r0 + m) * n);
            if (!prefill(tokens ? tokens + r0 : nullptr, m, pos0 + r0, part, r0 + m == rows ? logits : nullptr, err))
                return false;
            all.insert(all.end(), part.begin(), part.end());
        }
        x.swap(all);
        return true;
    }
    const int n = g_.n_embd, hd = g_.head_dim, nh = g_.n_head, nkv = g_.n_kv, k = g_.n_used;
    cudaStream_t s = (cudaStream_t) stream_;
    if (pos0 + rows > context_) {
        err = "ergo: the chunk passes the context";
        return false;
    }
    if (!chunk_buffers(rows, err)) return false;
    if (span_.embed) {
        cudaMemcpyAsync(ctok_in_, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(embd_t_, embd_, kernels::iq_row_bytes(embd_t_, n), ctok_in_, rows, n, cx_, s);
    } else {
        cudaMemcpyAsync(cx_, x.data(), (size_t) rows * n * 4, cudaMemcpyHostToDevice, s);
    }
    const int qkv_rows = (nh + 2 * nkv) * hd;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& L = layers_[i];
        const int l = span_.first + (int) i;
        const bool swa = g_.swa[(size_t) l];
        kernels::rms_norm_rows(cx_, L.attn_norm, rows, n, g_.rms_eps, ca_, s);
        mmvq_cols(L.qkv_t, L.qkv, ca_, n, qkv_rows, rows, cqkv_);
        for (int t = 0; t < rows; ++t) {   // each row's keys land before its own attention reads them
            const int64_t p = pos0 + t;
            qk_norm_rope(cqkv_ + (size_t) t * qkv_rows, L.qn, L.kn, nh, nkv, hd, g_.rms_eps, swa, g_.rope_base, p, p % L.cap,
                         cq_ + (size_t) t * nh * hd, L.kc, L.vc, s);
            kernels::gqa_window_attn(cq_ + (size_t) t * nh * hd, L.kc, L.vc, nh, nkv, hd, p, 1, p + 1, swa ? g_.window : p + 1,
                                     L.cap, attn_scratch_, attn_cells_, catt_ + (size_t) t * nh * hd, s);
        }
        mmvq_cols(L.o_t, L.o, catt_, nh * hd, n, rows, co_);
        for (int t = 0; t < rows; ++t)
            post_norm_residual(co_ + (size_t) t * n, L.post_attn, L.attn_rs, g_.rms_eps, n, cx_ + (size_t) t * n, s);
        kernels::rms_norm_rows(cx_, L.ffn_norm, rows, n, g_.rms_eps, ca_, s);
        if (g_.dense(l)) {
            mmvq_cols(L.up_t, L.up, ca_, n, g_.n_ff, rows, cu_);
            relu2_scaled(cu_, rows, g_.n_ff, ch_, s);
            mmvq_cols(L.down_t, L.down, ch_, g_.n_ff, n, rows, cffn_);
        } else {
            kernels::RouterArgs ra;
            ra.n_expert = L.n_pad;
            ra.n_embd = n;
            ra.k = k;
            ra.weight_scale = g_.weights_scale;
            ra.gate = kernels::RouterGate::Sigmoid;
            kernels::router_bf16(ca_, L.router, L.bias, rows, ra, crlog_, cids_, cwts_, s);
            if (host_) {   // the chunk's choices and inputs to the host; the CPU works while the card runs its share
                cudaMemcpyAsync(ch_ids_, cids_, (size_t) rows * k * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(ch_a_, ca_, (size_t) rows * n * 4, cudaMemcpyDeviceToHost, s);
                cudaEventRecord((cudaEvent_t) ready_, s);
            }
            kernels::moe_plan(cids_, rows, k, L.n_pad, L.blobs, cgptr_, cstart_, cng_, cdst_, cetok_, s);
            kernels::quantize_q8_1_rows(ca_, rows, n, cxq_, s);
            kernels::native_expert_grouped(L.L, cgptr_, cstart_, cng_, cdst_, cetok_, (int64_t) rows * k, (int64_t) rows * k,
                                           cxq_, cscr_, cy_, s);
            mmvq_cols(L.sh_up_t, L.sh_up, ca_, n, g_.n_ff_shexp, rows, cu_);
            relu2_scaled(cu_, rows, g_.n_ff_shexp, ch_, s);
            mmvq_cols(L.sh_down_t, L.sh_down, ch_, g_.n_ff_shexp, n, rows, csh_);
            if (host_) {
                cudaEventSynchronize((cudaEvent_t) ready_);
                bool any = false;
                std::vector<char> host((size_t) rows * k);
                for (int e = 0; e < rows * k; ++e) {
                    host[(size_t) e] = !L.on_card[(size_t) ch_ids_[e]];
                    ch_flag_[e] = (uint8_t) host[(size_t) e];
                    any |= host[(size_t) e] != 0;
                }
                if (any) {
                    host_->run_rows(l, rows, ch_ids_, reinterpret_cast<const bool*>(host.data()), k, ch_a_, ch_y_);
                    cudaMemcpyAsync(cyh_, ch_y_, (size_t) rows * k * n * 4, cudaMemcpyHostToDevice, s);
                    cudaMemcpyAsync(cflag_, ch_flag_, (size_t) rows * k, cudaMemcpyHostToDevice, s);
                    copy_flagged_rows(cyh_, cflag_, rows * k, n, cy_, s);
                }
            }
            for (int t = 0; t < rows; ++t)
                moe_combine(cy_ + (size_t) t * k * n, cwts_ + (size_t) t * k, cids_ + (size_t) t * k, k, L.pen,
                            csh_ + (size_t) t * n, L.sh_w, g_.rms_eps, n, cffn_ + (size_t) t * n, s);
        }
        for (int t = 0; t < rows; ++t)
            post_norm_residual(cffn_ + (size_t) t * n, L.post_ffw, L.ffn_rs, g_.rms_eps, n, cx_ + (size_t) t * n, s);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("ergo prefill: ") + cudaGetErrorString(e);
            return false;
        }
    }
    x.resize((size_t) rows * n);
    cudaMemcpyAsync(x.data(), cx_, (size_t) rows * n * 4, cudaMemcpyDeviceToHost, s);
    if (span_.head && logits) {
        kernels::rms_norm_rows(cx_ + (size_t) (rows - 1) * n, out_norm_, 1, n, g_.rms_eps, a_, s);
        mmvq(head_t_, head_, a_, n, g_.n_vocab, logits_);
        logits->resize((size_t) g_.n_vocab);
        cudaMemcpyAsync(logits->data(), logits_, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, s);
    }
    cudaStreamSynchronize(s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("ergo prefill: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::models::ergo
