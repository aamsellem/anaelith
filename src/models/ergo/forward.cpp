// src/models/ergo/forward.cpp - see the header.
#include "models/ergo/forward.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/models/ergo/kernels.hpp"
#include "models/ergo/host_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>

namespace basalt::models::ergo {
namespace {

constexpr int kQkvAlign = 256;

bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

Forward::Forward() = default;

Forward::~Forward() {
    if (stream_) cudaStreamSynchronize((cudaStream_t) stream_);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : {(void*) host_y_, (void*) host_a_, (void*) host_ids_, (void*) ch_a_, (void*) ch_y_, (void*) ch_ids_,
                    (void*) ch_flag_})
        if (p) cudaFreeHost(p);
    if (ready_) cudaEventDestroy((cudaEvent_t) ready_);
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
}

void* Forward::dev(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, (bytes + kQkvAlign - 1) / kQkvAlign * kQkvAlign + kQkvAlign) != cudaSuccess) return nullptr;
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

bool Forward::read(const Pack& p, uint64_t offset, uint64_t bytes, void* dst, std::string& err) {
    std::ifstream f(p.file.path(), std::ios::binary);
    std::vector<char> buf(bytes);
    if (!f.seekg((std::streamoff) offset) || !f.read(buf.data(), (std::streamsize) bytes)) {
        err = "ergo: reading " + std::to_string(bytes) + " bytes of " + p.file.path() + " failed";
        return false;
    }
    if (cudaMemcpy(dst, buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "ergo: copy to the card failed";
        return false;
    }
    return true;
}

const void* Forward::tensor(const Pack& p, const std::string& name, int* type, std::string& err) {
    const TensorRef* t = p.find(name);
    if (!t) {
        err = "ergo: the pack has no " + name;
        return nullptr;
    }
    void* d = dev(t->bytes);
    if (!d) {
        err = "ergo: no room on the card for " + name;
        return nullptr;
    }
    if (type) *type = t->type;
    return read(p, t->offset, t->bytes, d, err) ? d : nullptr;
}

bool Forward::load(const Pack& p, const Span& span, int64_t context, std::string& err, const Placement& place) {
    g_ = p.geo;
    span_ = span;
    if (span_.end < 0) span_.end = g_.n_layers;
    context_ = context;
    cudaStream_t s;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        err = "ergo: no stream";
        return false;
    }
    stream_ = s;
    const int n = g_.n_embd, hd = g_.head_dim, nh = g_.n_head, nkv = g_.n_kv;
    auto f32 = [&](const std::string& name) { return (const float*) tensor(p, name, nullptr, err); };
    if (span_.embed && !(embd_ = tensor(p, "token_embd.weight", &embd_t_, err))) return false;
    if (span_.head && (!(out_norm_ = f32("output_norm.weight")) || !(head_ = tensor(p, "output.weight", &head_t_, err))))
        return false;
    int max_ff = std::max(g_.n_ff_shexp, g_.n_ff_exp);
    int routed = 0;
    for (int l = span_.first; l < span_.end; ++l) routed += !g_.dense(l);
    const int64_t per_block = place.card_bytes < 0 || routed == 0 ? -1 : place.card_bytes / routed;
    bool any_host = false;
    for (int l = span_.first; l < span_.end; ++l) {
        Layer L;
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!(L.qkv = tensor(p, b + "attn_qkv.weight", &L.qkv_t, err)) || !(L.o = tensor(p, b + "attn_output.weight", &L.o_t, err)) ||
            !(L.attn_norm = f32(b + "attn_norm.weight")) || !(L.post_attn = f32(b + "post_attention_norm.weight")) ||
            !(L.attn_rs = f32(b + "attn_resid_scale.weight")) || !(L.ffn_norm = f32(b + "ffn_norm.weight")) ||
            !(L.post_ffw = f32(b + "post_ffw_norm.weight")) || !(L.ffn_rs = f32(b + "ffn_resid_scale.weight")) ||
            !(L.qn = f32(b + "attn_q_norm.weight")) || !(L.kn = f32(b + "attn_k_norm.weight")))
            return false;
        // a window layer's ring: its window and one more position, in whole 32-cell chunks (the attention reads a chunk's
        // cells with one wrap at most)
        L.cap = g_.swa[(size_t) l] ? std::min<int64_t>((g_.window + 1 + 31) / 32 * 32, context) : context;
        L.kc = (uint16_t*) dev((uint64_t) L.cap * nkv * hd * 2);
        L.vc = (uint16_t*) dev((uint64_t) L.cap * nkv * hd * 2);
        if (!L.kc || !L.vc) {
            err = "ergo: no room on the card for the caches";
            return false;
        }
        if (g_.dense(l)) {
            if (!(L.up = tensor(p, b + "ffn_up.weight", &L.up_t, err)) || !(L.down = tensor(p, b + "ffn_down.weight", &L.down_t, err)))
                return false;
            max_ff = std::max(max_ff, g_.n_ff);
        } else {
            const int ne = g_.n_expert[(size_t) l];
            L.n_pad = (ne + 31) / 32 * 32;
            const TensorRef* rt = p.find(b + "ffn_gate_inp.weight");
            if (!rt || rt->type != 30) {
                err = "ergo: " + b + "ffn_gate_inp.weight must be BF16";
                return false;
            }
            auto* router = (uint16_t*) dev((uint64_t) L.n_pad * n * 2);
            auto* bias = (float*) dev((uint64_t) L.n_pad * 4);
            if (!router || !bias) return false;
            cudaMemset(router, 0, (size_t) L.n_pad * n * 2);
            fill_f32(bias, L.n_pad, -1e30f, stream_);
            cudaStreamSynchronize(s);
            if (!read(p, rt->offset, rt->bytes, router, err) || !read(p, p.find(b + "exp_probs_b.bias")->offset, (uint64_t) ne * 4, bias, err))
                return false;
            L.router = router;
            L.bias = bias;
            if (!(L.pen = f32(b + "ffn_post_exp_norm.weight")) || !(L.sh_w = f32(b + "ffn_post_shexp_norm.weight")) ||
                !(L.sh_up = tensor(p, b + "ffn_up_shexp.weight", &L.sh_up_t, err)) ||
                !(L.sh_down = tensor(p, b + "ffn_down_shexp.weight", &L.sh_down_t, err)))
                return false;
            const ExpertLayer& E = p.experts[(size_t) l];
            if (E.n_expert != ne) {
                err = "ergo: this pack holds no experts for block " + std::to_string(l) + " (a node's pack of other blocks)";
                return false;
            }
            L.L = kernels::native_expert_layout_relu2(E.up_type, E.d_type, n, g_.n_ff_exp);
            if (L.L.bytes != E.blob_bytes || !kernels::native_expert_supported(E.up_type, E.d_type, n, g_.n_ff_exp)) {
                err = "ergo: layer " + std::to_string(l) + "'s experts are not a layout the card runs";
                return false;
            }
            const uint64_t stride = kernels::native_expert_stride(E.up_type, E.blob_bytes);
            const int on = per_block < 0 ? ne : (int) std::min<int64_t>(ne, per_block / (int64_t) stride);
            std::vector<int> order;
            if ((size_t) l < place.order.size()) order = place.order[(size_t) l];
            for (int e = 0; e < ne; ++e)
                if (std::find(order.begin(), order.end(), e) == order.end()) order.push_back(e);
            auto* blobs = on ? (uint8_t*) dev(stride * on) : nullptr;
            L.blobs = (unsigned long long*) dev((uint64_t) L.n_pad * 8);
            if ((on && !blobs) || !L.blobs) {
                err = "ergo: no room on the card for layer " + std::to_string(l) + "'s experts";
                return false;
            }
            std::vector<unsigned long long> tab((size_t) L.n_pad, 0);
            L.on_card.assign((size_t) ne, false);
            for (int i = 0; i < on; ++i) {
                const int e = order[(size_t) i];
                if (!read(p, p.experts_range.offset + E.offset + (uint64_t) e * E.blob_bytes, E.blob_bytes, blobs + stride * i, err))
                    return false;
                tab[(size_t) e] = (unsigned long long) (blobs + stride * i);
                L.on_card[(size_t) e] = true;
            }
            card_experts_ += on;
            host_experts_ += ne - on;
            any_host |= on < ne;
            cudaMemcpy(L.blobs, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice);
        }
        layers_.push_back(L);
    }
    if (any_host) {
        host_ = std::make_unique<HostExperts>();
        if (!host_->open(p, span_.first, span_.end, place.threads, err, place.spin_us)) return false;
        if (place.lock_bytes > 0) {   // each block's share of the lock, its most used CPU experts first
            uint64_t host_bytes = 0;
            for (size_t i = 0; i < layers_.size(); ++i)
                for (size_t e = 0; e < layers_[i].on_card.size(); ++e)
                    if (!layers_[i].on_card[e]) host_bytes += p.experts[(size_t) span_.first + i].blob_bytes;
            for (size_t i = 0; i < layers_.size(); ++i) {
                const int l = span_.first + (int) i;
                if (layers_[i].on_card.empty()) continue;
                const ExpertLayer& E = p.experts[(size_t) l];
                uint64_t mine = 0;
                for (bool c : layers_[i].on_card) mine += c ? 0 : E.blob_bytes;
                const uint64_t share = (uint64_t) ((double) place.lock_bytes * (double) mine / (double) host_bytes);
                std::vector<int> order;
                if ((size_t) l < place.order.size()) order = place.order[(size_t) l];
                for (int e = 0; e < E.n_expert; ++e)
                    if (std::find(order.begin(), order.end(), e) == order.end()) order.push_back(e);
                uint64_t done = 0;
                for (int e : order) {
                    if (done + E.blob_bytes > share) break;
                    if (layers_[i].on_card[(size_t) e]) continue;
                    const uint64_t got = host_->lock(l, e);
                    if (got == 0) {
                        err = "ergo: the system refused to lock more than " + std::to_string(locked_ >> 20) +
                              " MiB of experts (the memory-lock limit)";
                        return false;
                    }
                    done += got;
                }
                locked_ += done;
            }
        }
    }
    if (cudaMallocHost((void**) &host_y_, (size_t) g_.n_used * n * 4) != cudaSuccess ||
        cudaMallocHost((void**) &host_a_, (size_t) n * 4) != cudaSuccess ||
        cudaMallocHost((void**) &host_ids_, (size_t) g_.n_used * 4) != cudaSuccess ||
        cudaEventCreateWithFlags((cudaEvent_t*) &ready_, cudaEventDisableTiming) != cudaSuccess) {
        err = "ergo: no page-locked host rows";
        return false;
    }
    picks_.assign(layers_.size(), {});
    counts_.assign(layers_.size(), {});
    for (size_t i = 0; i < layers_.size(); ++i) counts_[i].assign((size_t) g_.n_expert[(size_t) span_.first + i], 0);
    const int k = g_.n_used, qkv_rows = (nh + 2 * nkv) * hd;
    const int widest = std::max({n, qkv_rows, nh * hd, max_ff});
    x_ = (float*) dev((uint64_t) n * 4);
    a_ = (float*) dev((uint64_t) n * 4);
    qkv_ = (float*) dev((uint64_t) qkv_rows * 4);
    q_ = (float*) dev((uint64_t) nh * hd * 4);
    att_ = (float*) dev((uint64_t) nh * hd * 4);
    o_ = (float*) dev((uint64_t) n * 4);
    u_ = (float*) dev((uint64_t) widest * 4);
    h_ = (float*) dev((uint64_t) widest * 4);
    y_ = (float*) dev((uint64_t) k * n * 4);
    sh_ = (float*) dev((uint64_t) n * 4);
    ffn_ = (float*) dev((uint64_t) n * 4);
    rlog_ = (float*) dev(256 * 4);
    wts_ = (float*) dev((uint64_t) k * 4);
    logits_ = span_.head ? (float*) dev((uint64_t) g_.n_vocab * 4) : nullptr;
    attn_cells_ = context;
    attn_scratch_ = (float*) dev(kernels::gqa_decode_scratch_floats(context, 1, nh, hd) * 4);
    xq_ = dev(kernels::native_q8_1_bytes(widest, 1));
    size_t es = 0;
    for (const Layer& L : layers_)
        if (L.n_pad) es = std::max(es, kernels::native_expert_scratch_bytes(L.L, k));
    exp_scratch_ = es ? dev(es) : nullptr;
    tok_ = (int32_t*) dev(4);
    ids_ = (int32_t*) dev((uint64_t) k * 4);
    start_ = (int32_t*) dev((uint64_t) (k + 2) * 4);
    ngroups_ = (int32_t*) dev(4);
    dst_ = (int32_t*) dev((uint64_t) k * 4);
    etok_ = (int32_t*) dev((uint64_t) k * 4);
    gptr_ = (unsigned long long*) dev((uint64_t) k * 8);
    if (!x_ || !attn_scratch_ || !xq_ || !gptr_ || (span_.head && !logits_)) {
        err = "ergo: no room on the card for the work rows";
        return false;
    }
    return cuda_ok("ergo load", err);
}

void Forward::mmvq(int type, const void* w, const float* x, int n_in, int n_out, float* y) {
    kernels::native_quantize_q8_1(x, xq_, n_in, 1, stream_);
    kernels::native_mmvq(type, w, xq_, y, n_in, n_out, 1, stream_);
}

int64_t Forward::cpu_picks() const {
    int64_t n = 0;
    for (size_t i = 0; i < counts_.size(); ++i)
        for (size_t e = 0; e < counts_[i].size(); ++e)
            if (!layers_[i].on_card.empty() && !layers_[i].on_card[e]) n += counts_[i][e];
    return n;
}

std::vector<std::vector<int>> Forward::hot_order() const {
    std::vector<std::vector<int>> out((size_t) span_.first);
    for (const std::vector<uint32_t>& c : counts_) {
        std::vector<int> o((size_t) c.size());
        for (size_t e = 0; e < o.size(); ++e) o[e] = (int) e;
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return c[(size_t) a] > c[(size_t) b]; });
        out.push_back(std::move(o));
    }
    return out;
}

bool Forward::step(int32_t token, int64_t pos, std::vector<float>& x, std::vector<float>* logits, std::string& err) {
    const int n = g_.n_embd, hd = g_.head_dim, nh = g_.n_head, nkv = g_.n_kv, k = g_.n_used;
    cudaStream_t s = (cudaStream_t) stream_;
    if (pos >= context_) {
        err = "ergo: position past the context";
        return false;
    }
    if (span_.embed) {
        cudaMemcpyAsync(tok_, &token, 4, cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(embd_t_, embd_, kernels::iq_row_bytes(embd_t_, n), tok_, 1, n, x_, s);
    } else {
        cudaMemcpyAsync(x_, x.data(), (size_t) n * 4, cudaMemcpyHostToDevice, s);
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& L = layers_[i];
        const int l = span_.first + (int) i;
        const bool swa = g_.swa[(size_t) l];
        kernels::rms_norm_rows(x_, L.attn_norm, 1, n, g_.rms_eps, a_, s);
        mmvq(L.qkv_t, L.qkv, a_, n, (nh + 2 * nkv) * hd, qkv_);
        qk_norm_rope(qkv_, L.qn, L.kn, nh, nkv, hd, g_.rms_eps, swa, g_.rope_base, pos, pos % L.cap, q_, L.kc, L.vc, s);
        kernels::gqa_window_attn(q_, L.kc, L.vc, nh, nkv, hd, pos, 1, pos + 1, swa ? g_.window : pos + 1, L.cap,
                                 attn_scratch_, attn_cells_, att_, s);
        mmvq(L.o_t, L.o, att_, nh * hd, n, o_);
        post_norm_residual(o_, L.post_attn, L.attn_rs, g_.rms_eps, n, x_, s);
        kernels::rms_norm_rows(x_, L.ffn_norm, 1, n, g_.rms_eps, a_, s);
        if (g_.dense(l)) {
            mmvq(L.up_t, L.up, a_, n, g_.n_ff, u_);
            relu2_scaled(u_, 1, g_.n_ff, h_, s);
            mmvq(L.down_t, L.down, h_, g_.n_ff, n, ffn_);
        } else {
            kernels::RouterArgs ra;
            ra.n_expert = L.n_pad;
            ra.n_embd = n;
            ra.k = k;
            ra.weight_scale = g_.weights_scale;
            ra.gate = kernels::RouterGate::Sigmoid;
            kernels::router_bf16(a_, L.router, L.bias, 1, ra, rlog_, ids_, wts_, s);
            if (host_) {   // the choices and the input to the host now: the CPU works while the card runs its share
                cudaMemcpyAsync(host_ids_, ids_, (size_t) k * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(host_a_, a_, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
                cudaEventRecord((cudaEvent_t) ready_, s);
            }
            kernels::moe_plan(ids_, 1, k, L.n_pad, L.blobs, gptr_, start_, ngroups_, dst_, etok_, s);
            kernels::native_quantize_q8_1(a_, xq_, n, 1, s);
            kernels::native_expert_grouped(L.L, gptr_, start_, ngroups_, dst_, etok_, k, k, xq_, exp_scratch_, y_, s);
            mmvq(L.sh_up_t, L.sh_up, a_, n, g_.n_ff_shexp, u_);
            relu2_scaled(u_, 1, g_.n_ff_shexp, h_, s);
            mmvq(L.sh_down_t, L.sh_down, h_, g_.n_ff_shexp, n, sh_);
            if (host_) {   // the chosen experts the card does not hold: the CPU's rows into their slots
                cudaEventSynchronize((cudaEvent_t) ready_);
                picks_[i].assign(host_ids_, host_ids_ + k);
                bool host[64];
                bool any = false;
                for (int j = 0; j < k; ++j) {
                    ++counts_[i][(size_t) host_ids_[j]];
                    any |= (host[j] = !L.on_card[(size_t) host_ids_[j]]);
                }
                if (any) {
                    host_->run(l, host_ids_, host, k, host_a_, host_y_);
                    for (int j = 0; j < k; ++j)
                        if (host[j])
                            cudaMemcpyAsync(y_ + (size_t) j * n, host_y_ + (size_t) j * n, (size_t) n * 4,
                                            cudaMemcpyHostToDevice, s);
                }
            }
            moe_combine(y_, wts_, ids_, k, L.pen, sh_, L.sh_w, g_.rms_eps, n, ffn_, s);
        }
        post_norm_residual(ffn_, L.post_ffw, L.ffn_rs, g_.rms_eps, n, x_, s);
        if (!cuda_ok("ergo layer", err)) return false;
    }
    x.resize((size_t) n);
    cudaMemcpyAsync(x.data(), x_, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    if (span_.head && logits) {
        kernels::rms_norm_rows(x_, out_norm_, 1, n, g_.rms_eps, a_, s);
        mmvq(head_t_, head_, a_, n, g_.n_vocab, logits_);
        logits->resize((size_t) g_.n_vocab);
        cudaMemcpyAsync(logits->data(), logits_, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, s);
    }
    cudaStreamSynchronize(s);
    return cuda_ok("ergo step", err);
}

}  // namespace basalt::models::ergo
