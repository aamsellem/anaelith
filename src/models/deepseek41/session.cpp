// src/models/deepseek41/session.cpp - the DeepSeek-V4.1 layer loop for one token at a time.
//
// Per layer: Engram (on its layers), hyper-connection mixes and collapse, attention, expansion, the FFN's mixes and
// collapse, router, routed and shared experts, expansion. Prefill runs the same path token by token.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/session.hpp"
#include "basalt/ggml/ggml.h"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/duo_trace.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/route_phases.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_clock.hpp"
#include "models/deepseek41/node_frames.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"

namespace basalt::models::deepseek41 {
namespace {

// ---- a two-node run: its frames are in node_frames.hpp
constexpr int kPredK = 16;   // the widest guess a row gets (kernels::RouterArgs::k's bound)
constexpr int kNodeWindowPrompt = 48;   // a two-node master reads a prompt this short through decode windows

constexpr int kLendTierTokens = 4096;   // a prompt this long reads without the VRAM tier, in larger chunks
constexpr int kStepTailTokens = 48;     // a short prompt/tail below this runs decode windows beside the tier instead of lending it
constexpr int kStqStepTailTokens = 128; // STQ/EXL3 packs use a wider decode-window tail threshold to avoid lending the VRAM tier

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

constexpr int kMaxWindow = kMaxT;   // rows one session's decode window verifies

// The window rows every session's windows share on one card (DsModel::window_rows): windows run one at a time, each to
// its end, so the layers' rows, the router's and the head's live once a card, sized for a batch window, and a session
// keeps only what lives with its conversation (its logits and drafter rows: fixed regions of the pool).
struct WindowRows {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
          *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *blogits = nullptr, *lp_buf = nullptr;
    int32_t *ids = nullptr, *am_dev = nullptr;
    void *am_ws = nullptr, *q8 = nullptr, *vhead_scratch = nullptr;
    std::vector<float*> ekv;
    std::vector<void*> eq8;
    // host, on the first card's: the split hand-off's staging and the drafter's feature rows on their way to it
    float *h_handoff = nullptr, *h_coef = nullptr, *h_feat = nullptr, *h_dfeat = nullptr;
    ~WindowRows() {
        core::OnDevice here(dev);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        dev_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool host(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMallocHost(&v, count * sizeof(*p)) != cudaSuccess) return false;
        host_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
};

class Session final : public model::BatchSession {
public:
    explicit Session(DsModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        link_print();
        if (node_ == 1 && node_pipe_n_ > 0) {
            std::string cal;
            for (int b = 0; b < 10; ++b)
                if (pipe_cal_[b][0] > 0) cal += " " + std::to_string(b) + ":" + std::to_string(pipe_cal_[b][1]) + "/" + std::to_string(pipe_cal_[b][0]);
            basalt::log::info("basalt node", "two-part windows by tenth of the first draft's confidence, skipped/sent:%s", cal.c_str());
        }
        if (lprof_) {
            lprof_collect();
            lprof_print();
            for (cudaEvent_t e : lp_ev_) cudaEventDestroy(e);
        }
        if (node_ == 1 && chain_sent_ > 0)
            basalt::log::info("basalt node", "windows run ahead: %llu sent, %llu held, %llu dropped", (unsigned long long) chain_sent_,
                              (unsigned long long) chain_held_, (unsigned long long) chain_dropped_);
        if (node_ == 1 && node_batches_ > 0)
            basalt::log::info("basalt node", "windows of several conversations: %llu, %.2f conversations each",
                              (unsigned long long) node_batches_, (double) node_batch_convs_ / (double) node_batches_);
        if (node_ == 1 && node_drawn_rows_ > 0)
            basalt::log::info("basalt node", "drawn drafts sent with their proposals: %llu", (unsigned long long) node_drawn_rows_);
        if (node_ == 1 && node_pipe_n_ + node_whole_n_ > 0)
            basalt::log::info("basalt node", "windows of drafts: %llu sent in two parts, %.2f ms each (%llu with the second part skipped, "
                              "%.2f ms each), %llu sent whole, %.2f ms each", (unsigned long long) node_pipe_n_,
                              node_pipe_n_ ? node_pipe_ms_ / (double) node_pipe_n_ : 0.0, (unsigned long long) node_pipe_skip_,
                              node_pipe_skip_ ? node_pipe_skip_ms_ / (double) node_pipe_skip_ : 0.0, (unsigned long long) node_whole_n_,
                              node_whole_n_ ? node_whole_ms_ / (double) node_whole_n_ : 0.0);
        for (int c = clo_; c < chi_; ++c) {
            set_card(c);
            if (drafter_ && c == drafter_card_ && stream_) drafter_->after_staging(stream_);
            if (stream_) cudaStreamSynchronize(stream_);
            if (mix_st_) cudaStreamSynchronize(mix_st_);
            if (eng_st_) cudaStreamSynchronize(eng_st_);
            if (row_st_) cudaStreamSynchronize(row_st_);
        }
        set_card(clo_);
        for (auto& reads : eread_)   // reads still out land in eraw_ before it goes
            for (ngram::PleReader::Ticket& t : reads) finish_read(t);
        vis_.reset();
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        prefill_.reset();
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            op_[(size_t) c].reset();
        }
        for (int c = clo_; c < chi_; ++c) free_card(c);
        for (float* h : erow_h_) cudaFreeHost(h);
        if (h_next_) cudaFreeHost(h_next_);
        if (h_emb4_) cudaFreeHost(h_emb4_);
        if (h_drawn_) cudaFreeHost(h_drawn_);
        if (h_typ_q_) cudaFreeHost(h_typ_q_);
        if (h_typ_p_) cudaFreeHost(h_typ_p_);
    }

    // One card's streams, graphs and buffers, freed with that card current: a graph belongs to the context of the
    // card whose layer it replays, and a buffer to the device it was allocated on.
    void free_card(int c) {
        set_card(c);
        for (void* p : allocs_) cudaFree(p);
        allocs_.clear();
        for (cudaGraphExec_t e : head_g_)
            if (e) cudaGraphExecDestroy(e);
        head_g_.clear();
        for (cudaGraphExec_t e : tail_g_)
            if (e) cudaGraphExecDestroy(e);
        tail_g_.clear();
        for (cudaEvent_t e : mix_ev_)
            if (e) cudaEventDestroy(e);
        if (mix_st_) cudaStreamDestroy(mix_st_);
        for (cudaEvent_t& e : eng_ev_)
            if (e) cudaEventDestroy(e);
        eng_ev_.clear();
        if (eng_go_) cudaEventDestroy(eng_go_);
        if (eng_st_) cudaStreamDestroy(eng_st_);
        if (feat_ev_) cudaEventDestroy(feat_ev_);
        if (feat_xfer_ev_) cudaEventDestroy(feat_xfer_ev_);
        for (cudaEvent_t e : row_ev_)
            if (e) cudaEventDestroy(e);
        if (row_st_) cudaStreamDestroy(row_st_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        split_ = nc_ > 1;
        xcut_ = m_.split_at();
        head_ = m_.head_card();
        drafter_card_ = split_ ? m_.drafter_card() : 0;   // init_drafter lets an explicit --drafter-device override it
        node_ = m_.node_role();   // a two-node run: this process holds one card, the loops below run over [clo_, chi_)
        clo_ = m_.live_lo();
        chi_ = node_ ? m_.live_hi() : nc_;
        if (node_) node_id_ = m_.node_next_session();
        if (const char* lp = std::getenv("BASALT_LAYER_PROF"); lp != nullptr && std::atoi(lp) > 0) lprof_ = true;
        {   // windows run ahead: on unless BASALT_NODE_CHAIN=0 (--node-chain off)
            const char* nc = std::getenv("BASALT_NODE_CHAIN");
            chain_.on = m_.node_role() == 1 && (nc == nullptr || std::atoi(nc) > 0);
        }
        if (node_ == 1) {
            const char* e = std::getenv("BASALT_NODE_EARLY");
            node_early_ = e != nullptr && *e ? std::atoi(e) : -1;
            const char* pw = std::getenv("BASALT_NODE_PROMPT");
            node_prompt_windows_ = pw != nullptr && std::string(pw) == "windows";
            const char* pp = std::getenv("BASALT_NODE_PIPE");
            node_pipe_ = pp != nullptr ? std::clamp(std::atoi(pp), 0, 2) : 0;
            if (const char* pb = std::getenv("BASALT_NODE_PIPE_BIAS"); pb != nullptr && std::atof(pb) > 0.0) pipe_bias_ = (float) std::atof(pb);
        } else if (node_ == 2) {
            if (const char* ty = std::getenv("BASALT_NODE_TYPICAL"); ty != nullptr && std::atof(ty) > 0.0) {
                typical_ = (float) std::atof(ty);
                basalt::log::warn("basalt node", "BASALT_NODE_TYPICAL=%.3f: sampled windows keep a draft the model gives that chance or more (a trial: the reply "
                                  "no longer has the model's distribution)", (double) typical_);
            }
            if (const char* tr = std::getenv("BASALT_NODE_TRACE"); tr != nullptr && *tr && node_trace_file() == nullptr)
                node_trace_file() = std::fopen(tr, "w");
            const char* g = std::getenv("BASALT_NODE_GUESS");
            pred_mode_ = g == nullptr ? 0 : std::string(g) == "handoff" ? 1 : std::string(g) == "early" ? 2 : 0;
            const char* k = std::getenv("BASALT_NODE_GUESS_K");
            const char* b = std::getenv("BASALT_NODE_PREFETCH");
            pred_budget_ = b != nullptr ? std::max(0, std::atoi(b)) : 0;
            pred_k_ = k != nullptr ? std::atoi(k) : 0;   // (the pack's own count once the geometry is read, below)
        }
        if (node_ != 2) route_phases_init();   // a worker routes with the prior each window's frame names
        cs_[(size_t) 0].dev = m_.card_device(0);
        if (split_) {
            cs_[(size_t) 1].dev = m_.card_device(1);
            int can = 0;
            cudaDeviceCanAccessPeer(&can, cs_[(size_t) 0].dev, cs_[(size_t) 1].dev);
            peer_ = can != 0;
        }
        dump_dir_ = m_.diag_dump();
        const EngramInfo& en = m_.pack().engram;
        constexpr int W = kMaxWindow;
        const size_t cols = (size_t) en.hash.n_cols() * 256;
        eids_.resize((size_t) en.hash.n_cols() * W);
        erows_.resize(eids_.size());
        eraw_.assign(en.layers.size(), std::vector<uint8_t>(eids_.size() * en.row_bytes));
        eread_.resize(en.layers.size());
        efirst_ = (size_t) (std::min_element(en.layers.begin(), en.layers.end()) - en.layers.begin());
        for (size_t k = 0; k < en.layers.size(); ++k) {   // the dequantized rows: one host piece both cards read
            float* h = nullptr;
            if (cudaHostAlloc((void**) &h, cols * W * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                err = "out of host memory for the Engram rows";
                return false;
            }
            erow_h_.push_back(h);
        }
        if (cudaHostAlloc((void**) &h_next_, (size_t) W * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_emb4_, (size_t) kHcMult * (size_t) g_.n_embd * W * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "out of pinned host memory for the session";
            return false;
        }
        // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
        // builds card 1's, and the session is back on card 0 when they are done.
        if (!init_drafter(err)) return false;   // first: the cards' regions hold its feature rows
        for (int c = clo_; c < chi_; ++c) {
            set_card(c);
            if (!init_card(c, err)) return false;
        }
        set_card(clo_);
        if (drafter_) {
            for (int c = clo_; c < chi_; ++c) {
                set_card(c);
                if (cudaEventCreateWithFlags(&feat_ev_, cudaEventDisableTiming) != cudaSuccess ||
                    (split_ && cudaEventCreateWithFlags(&feat_xfer_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                    err = "out of memory for the drafter's feature rows";
                    return false;
                }
            }
            set_card(clo_);
        }
        // the shared host rows (on the first card's WindowRows): the drafter's features on their way to it, and the split's
        // hand-off staging, each made once
        WindowRows& wr = *rows_[(size_t) clo_];
        if (drafter_ && !wr.h_dfeat && !wr.host(wr.h_dfeat, (size_t) drafter_->feature_floats() * kDsparkWindow)) {
            err = "out of memory for the drafter's feature rows";
            return false;
        }
        if (split_ && !wr.h_handoff &&
            (!wr.host(wr.h_handoff, (size_t) m_.batch_rows() * kHcMult * g_.n_embd) || !wr.host(wr.h_coef, (size_t) m_.batch_rows() * kHcCoef) ||
             (drafter_ && !wr.host(wr.h_feat, feat_layers_.size() * m_.batch_rows() * g_.n_embd)))) {
            err = "out of pinned memory for the split hand-off";
            return false;
        }
        h_dfeat_ = wr.h_dfeat;
        h_handoff_ = wr.h_handoff;
        h_coef_ = wr.h_coef;
        h_feat_ = wr.h_feat;
        return true;
    }

    // One card's streams, events, decode rows, Engram pieces, graphs and layer state, on that card's device.
    bool init_card(int card, std::string& err) {
        // the layer's chain runs ahead of the mixes branch, one step below the attention's branches, which hold the chain
        // up on the compressor's layers (graph nodes keep their stream's priority)
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, greatest < least ? greatest + 1 : greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&mix_st_, cudaStreamNonBlocking, least) != cudaSuccess) {
            err = "cannot create a CUDA stream";
            return false;
        }
        for (cudaEvent_t& e : mix_ev_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create a CUDA event";
                return false;
            }
        const size_t n = (size_t) g_.n_embd;
        head_g_.assign((size_t) g_.n_layers * 2 * kMaxWindow * 2, nullptr);   // [lossy][T - 1][layer][with previous tail]
        tail_g_.assign((size_t) g_.n_layers * kMaxWindow, nullptr);
        constexpr int W = kMaxWindow;
        // the session's own rows that live with its conversation, in the card's region of it: the logits on the head card,
        // the drafter's feature rows on every card whose target layers tap them
        const uint64_t logits_b = card == head_ ? ((uint64_t) g_.n_vocab * W * sizeof(float) + 255) & ~(uint64_t) 255 : 0;
        const uint64_t head_q8_b = card == head_ ? ((uint64_t) kernels::native_q8_1_bytes((int) n, W) + 255) & ~(uint64_t) 255 : 0;
        const uint64_t dfeat_b = drafter_ ? (uint64_t) drafter_->feature_floats() * kDsparkWindow * sizeof(float) : 0;
        op_[card] = make_kernel_ops(m_, err, card, logits_b + head_q8_b + dfeat_b);
        ops_ = op_[card].get();
        if (!ops_) return false;
        if (logits_b) logits_ = (float*) ops_->fixed_extra();
        if (head_q8_b) head_q8_ = (uint8_t*) ops_->fixed_extra() + logits_b;
        if (dfeat_b) dfeat_ = (float*) ((uint8_t*) ops_->fixed_extra() + logits_b + head_q8_b);
        const EngramInfo& en = m_.pack().engram;
        const size_t cols = (size_t) en.hash.n_cols() * 256;
        // the card's window rows, made by the first session on it
        std::shared_ptr<void>& shared = m_.window_rows(card);
        if (!shared) {
            auto w = std::make_shared<WindowRows>();
            w->dev = cs_[(size_t) card].dev;
            const int B = m_.batch_rows();
            bool ok = w->buf(w->x, 4 * n * B) && w->buf(w->x2, 4 * n * B) && w->buf(w->cur, n * B) && w->buf(w->normed, n * B) &&
                      w->buf(w->attn_out, n * B) && w->buf(w->moe_out, n * B) && w->buf(w->sh_out, n * B) &&
                      w->buf(w->ffn_sum, n * B) && w->buf(w->coef_a, kHcCoef * B) && w->buf(w->coef_f[0], kHcCoef * B) &&
                      w->buf(w->coef_f[1], kHcCoef * B) && w->buf(w->hc_ws, hc_mixes_workspace_floats(B)) &&
                      w->buf(w->rlogits, (size_t) g_.n_expert * B) && w->buf(w->rw, (size_t) 8 * B) && w->buf(w->ids, (size_t) 8 * B);
            if (card == head_) {   // the head and its draws stand on the card that runs the last layer
                ok = ok && w->buf(w->blogits, (size_t) g_.n_vocab * B) &&
                     w->buf(w->lp_buf, kernels::row_logprobs_scratch_floats(W, (int) g_.n_vocab) + (size_t) W * (kernels::kLogprobStride + 1)) &&
                     w->buf(w->am_dev, (size_t) W);
                uint8_t* ws = nullptr;
                ok = ok && w->buf(ws, argmax_workspace_bytes()) && cudaMemset(ws, 0, argmax_workspace_bytes()) == cudaSuccess;
                w->am_ws = ws;
                uint8_t* vhs = nullptr;
                ok = ok && w->buf(vhs, kernels::q6k_vhead_scratch_bytes()) &&
                     cudaMemset(vhs, 0, kernels::q6k_vhead_scratch_bytes()) == cudaSuccess;
                w->vhead_scratch = vhs;
            }
            for (size_t k = 0; ok && k < en.layers.size(); ++k) {   // a segment's Engram rows at a time (at most W)
                float* kv = nullptr;
                uint8_t* q = nullptr;
                ok = w->buf(kv, 5 * n * W) && w->buf(q, kernels::native_q8_1_bytes((int) cols, W));
                w->ekv.push_back(kv);
                w->eq8.push_back(q);
            }
            uint8_t* q8 = nullptr;
            ok = ok && w->buf(q8, std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), B), 1 << 16));
            w->q8 = q8;
            if (!ok) {
                err = "out of device memory for the window rows";
                return false;
            }
            shared = w;
        }
        rows_[(size_t) card] = std::static_pointer_cast<WindowRows>(shared);
        const WindowRows& wr = *rows_[(size_t) card];
        x_ = wr.x;
        x2_ = wr.x2;
        cur_ = wr.cur;
        normed_ = wr.normed;
        attn_out_ = wr.attn_out;
        moe_out_ = wr.moe_out;
        sh_out_ = wr.sh_out;
        ffn_sum_ = wr.ffn_sum;
        coef_a_ = wr.coef_a;
        coef_f_[0] = wr.coef_f[0];
        coef_f_[1] = wr.coef_f[1];
        hc_ws_ = wr.hc_ws;
        rlogits_ = wr.rlogits;
        rw_ = wr.rw;
        ids_ = wr.ids;
        q8_ = wr.q8;
        bool ok = true;
        if (card == head_) {
            blogits_ = wr.blogits;
            lp_buf_ = wr.lp_buf;
            am_dev_ = wr.am_dev;
            am_ws_ = wr.am_ws;
            vhead_scratch_ = wr.vhead_scratch;
        }
        for (size_t k = 0; ok && k < en.layers.size(); ++k) {
            float* d = nullptr;
            ok = cudaHostGetDevicePointer((void**) &d, erow_h_[k], 0) == cudaSuccess;
            erow_d_.push_back(d);
            ekv_.push_back(wr.ekv[k]);
            eq8_.push_back(wr.eq8[k]);
            eng_ev_.push_back(nullptr);
            ok = ok && cudaEventCreateWithFlags(&eng_ev_.back(), cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&eng_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&eng_go_, cudaEventDisableTiming) == cudaSuccess &&
             cudaStreamCreateWithFlags(&row_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&row_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&row_ev_[1], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        return true;
    }

    // The shared drafter, once, on its card (where its stages read the target rows): the split's own choice from the
    // model, or the device --drafter-device names when it gives one.
    bool init_drafter(std::string& err) {
        if (!m_.tiers().draft || m_.pack().dspark.empty()) return true;
        if (node_ == 2) return true;   // a two-node worker drafts nothing: the master holds the drafter, its card keeps the room
        if (m_.tiers().drafter_device >= 0) {
            drafter_dev_ = m_.tiers().drafter_device;
            drafter_card_ = split_ && drafter_dev_ == cs_[(size_t) 1].dev   ? 1
                          : split_ && drafter_dev_ == cs_[(size_t) 0].dev   ? 0
                                                                            : head_;   // beside neither card: the head's rows
        } else {
            drafter_dev_ = m_.card_device(drafter_card_);
        }
        core::OnDevice here(drafter_dev_);
        drafter_ = m_.shared_drafter().lock();
        if (!drafter_) {
            // the ranking that says which experts each stage keeps ships beside the expert profiles
            drafter_ = DsparkDrafter::create(m_, drafter_dev_, dspark_ranking_path(m_.tiers().profile_dir), m_.tiers().draft_experts,
                                             m_.sessions(), err);
            if (!drafter_) return false;
            m_.shared_drafter() = drafter_;
            basalt::log::info("basalt deepseek41", "drafter on GPU %d: %.2f GiB, %s, windows of at most %d tokens (--spec 0: off)", drafter_dev_,
                              (double) drafter_->device_bytes() / (1ull << 30), drafter_->kept().c_str(),
                              std::min(max_window(), kDsparkBlock + 1));
        }
        dwin_ = drafter_->open_window();
        if (dwin_ < 0) {
            err = "deepseek41: more sessions than the drafter has windows";
            return false;
        }
        for (int il = 0; il < g_.n_layers; ++il)
            if (const int slot = drafter_->feature_slot(il); slot >= 0) {
                feat_last_ = il;
                if (feat_layers_.size() <= (size_t) slot) feat_layers_.resize((size_t) slot + 1, -1);
                feat_layers_[(size_t) slot] = il;
                if (feat_first_on_[(size_t) m_.card_of(il)] < 0)
                    feat_first_on_[(size_t) m_.card_of(il)] = il;   // the taps cross the cut once per window, at the first
            }
        return true;
    }

    // A device buffer of the card that is current, freed with it.
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        allocs_.push_back(v);
        p = (P*) v;
        return true;
    }

    int max_window() const override { return std::clamp(m_.tiers().spec, 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
        holding_ = false;   // drafts a batch left unread are another round's
        last_drawn_.drawn = false;
        const int cap = std::min(max_window() - 1, kDsparkBlock);
        if (cap < 1) return {model::Status::Error, "deepseek41: drafting requires a decode window of at least 2"};
        DsparkDrawMeta dm{};
        const bool use_drawn = has_sampling_ && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts;
        if (use_drawn) {
            dm.pos = pos;
            dm.seed = sampling_.seed;
            dm.top_k = sampling_.top_k;
            dm.min_keep = sampling_.min_keep;
            dm.temperature = sampling_.temperature;
            dm.top_p = sampling_.top_p;
            dm.min_p = sampling_.min_p;
        }
        std::string err;
        if (std::FILE* df = duo_trace_file()) {   // the block the drafter makes without the window before's rows
            const int gap = feat_n_ > 0 ? (int) std::clamp<int64_t>(pos - feat_pos0_, 0, feat_n_) : 0;
            DsparkDraft sd;
            if (gap > 0 && drafter_->draft_begin(dwin_, anchor, pos, cap, err, nullptr, gap) && drafter_->draft_end(sd, err))
                duo_block('S', sd, gap, df);
            err.clear();
        }
        if (!flush_features(pos, err) ||
            !drafter_->draft_begin(dwin_, anchor, pos, std::clamp(n, 1, cap), err, use_drawn ? &dm : nullptr))
            return {model::Status::Error, err};
        const int c_end = split_ && split_pipe_overlap_ ? 1 : chi_;
        for (int c = clo_; c < c_end; ++c) {   // the compressor commits the drafter does not read run beside it (on their cards)
            ToCard there(*this, c);
            op_[(size_t) c]->commit_window(pos, stream_);
            op_[(size_t) c]->end_window();   // what is still queued runs while it drafts
        }
        prepare_row0(anchor, pos);
        return {};
    }

    // All sessions share the model's drafter: flush every slot's features, overlap each slot's window commit and row-0
    // prefetch, and run the drafter in batched GPU passes. Each session's draft_end returns the drafts stored in held_.
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) override {
        if (count <= 0) return {};
        if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
        std::vector<Session*> ss((size_t) count);
        DsparkDrafter* d0 = nullptr;
        for (int i = 0; i < count; ++i) {
            Session* s = dynamic_cast<Session*>(peers[i]);
            if (s == nullptr) return {model::Status::Error, "deepseek41: a draft batch of sessions of another model"};
            if (!s->drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
            if (i == 0) d0 = s->drafter_.get();
            ss[(size_t) i] = s;
        }
        bool shared_drafter = d0 != nullptr;
        for (int i = 1; i < count && shared_drafter; ++i) shared_drafter = ss[(size_t) i]->drafter_.get() == d0;
        if (!shared_drafter) {
            for (int i = 0; i < count; ++i) {
                if (model::Result r = ss[(size_t) i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
                std::string err;
                if (!ss[(size_t) i]->drafter_->draft_end(ss[(size_t) i]->held_, err)) return {model::Status::Error, err};
                ss[(size_t) i]->holding_ = true;
            }
            return {};
        }
        std::vector<DsparkBatchItem> items((size_t) count);
        std::vector<DsparkDrawMeta> dms((size_t) count);
        std::vector<DsparkDraft> drafts((size_t) count);
        std::string err;
        for (int i = 0; i < count; ++i) {
            Session* s = ss[(size_t) i];
            s->holding_ = false;
            s->last_drawn_.drawn = false;
            const int cap = std::min(s->max_window() - 1, kDsparkBlock);
            if (cap < 1) return {model::Status::Error, "deepseek41: drafting requires a decode window of at least 2"};
            const bool use_drawn =
                s->has_sampling_ && !s->sampling_.greedy && s->sampling_.temperature > 0.0f && s->sampling_.draw_drafts;
            if (use_drawn) {
                DsparkDrawMeta& dm = dms[(size_t) i];
                dm.pos = pos[i];
                dm.seed = s->sampling_.seed;
                dm.top_k = s->sampling_.top_k;
                dm.min_keep = s->sampling_.min_keep;
                dm.temperature = s->sampling_.temperature;
                dm.top_p = s->sampling_.top_p;
                dm.min_p = s->sampling_.min_p;
            }
            if (!s->flush_features(pos[i], err)) return {model::Status::Error, err};
            DsparkBatchItem& it = items[(size_t) i];
            it.window = s->dwin_;
            it.anchor = anchors[i];
            it.pos = pos[i];
            it.n_out = std::clamp(n[i], 1, cap);
            it.draw = use_drawn ? &dms[(size_t) i] : nullptr;
        }
        for (int i = 0; i < count; ++i) {
            Session* s = ss[(size_t) i];
            const int c_end = s->split_ && s->split_pipe_overlap_ ? 1 : s->chi_;
            for (int c = 0; c < c_end; ++c) {
                ToCard there(*s, c);
                s->op_[(size_t) c]->commit_window(pos[i], s->stream_);
                s->op_[(size_t) c]->end_window();
            }
            s->prepare_row0(anchors[i], pos[i]);
        }
        if (!d0->draft_batch(items.data(), count, drafts.data(), err)) return {model::Status::Error, err};
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i]->held_ = drafts[(size_t) i];
            ss[(size_t) i]->holding_ = true;
        }
        return {};
    }

    // (BASALT_DUO_TRACE) a block's record: its drafts, stated chances and each step's best logits
    void duo_block(char tag, const DsparkDraft& d, int gap, std::FILE* df) {
        DuoBlockRec br{};
        br.pos = d.pos;
        br.anchor = d.anchor;
        br.n = d.n;
        br.drawn = d.drawn ? 1 : 0;
        br.gap = gap;
        for (int i = 0; i < d.n && i < 8; ++i) {
            br.token[i] = d.token[i];
            br.conf[i] = d.conf[i];
        }
        std::fputc(tag, df);
        std::fwrite(&br, sizeof br, 1, df);
        const float* cols = drafter_->trace_cols();
        for (int i = 0; i < d.n; ++i) {
            DuoTop top{};
            if (cols != nullptr) duo_top(cols + (size_t) i * (size_t) g_.n_vocab, g_.n_vocab, top);
            std::fwrite(&top, sizeof top, 1, df);
        }
        std::fflush(df);
    }

    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
        std::string err;
        DsparkDraft d;
        if (holding_) {
            d = held_;
            holding_ = false;
        } else if (!drafter_->draft_end(d, err)) {
            return {model::Status::Error, err};
        }
        last_drawn_ = d;
        if (std::FILE* df = duo_trace_file()) duo_block('D', d, 0, df);
        n = std::min(max_n, d.n);
        std::copy(d.token, d.token + n, ids);
        std::copy(d.conf, d.conf + n, conf);
        return {};
    }

    // The lossy routing flags apply to decode windows only, solo and batched alike: prompts route as the model does (each
    // card's own tier carries its layers' held tables). Set for one window, cleared on every way out.
    struct LossyWindow {
        Session& s;
        int lo, hi, was;
        LossyWindow(Session& s, int lo, int hi) : s(s), lo(lo), hi(hi), was(s.card_) { set(true); }
        explicit LossyWindow(Session& s) : LossyWindow(s, s.clo_, s.chi_) {}
        ~LossyWindow() { set(false); }
        void set(bool on) {
            for (int c = lo; c < hi; ++c) {
                s.set_card(c);
                std::string e;
                core::ExpertTier* t = on && s.op_[(size_t) c] ? s.op_[(size_t) c]->expert_tier(e) : nullptr;
                s.lossy_ = t && t->route_lossy() ? t : nullptr;
            }
            s.set_card(was);
        }
    };

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (node_ == 1) return node_decode(r);
        LossyWindow lossy(*this);
        in_prompt_ = false;
        if (r.n_tokens < 1) return {model::Status::Error, "deepseek41: empty decode window"};
        if (r.row_tokens) {
            if (r.n_tokens > kMaxWindow) return {model::Status::Error, "deepseek41: the decode window is too long"};
            std::string err;
            if (!prepare_draw(r, err)) return {model::Status::Error, err};
            if (!step(r.tokens, r.n_tokens, r.pos, true, r.row_tokens, r.logits, err)) return {model::Status::Error, err};
            return {};
        }
        for (int i = 0; i < r.n_tokens; ++i) {
            const bool last = i + 1 == r.n_tokens;
            std::string err;
            if (last && !prepare_draw(r, err)) return {model::Status::Error, err};
            if (!step(r.tokens + i, 1, r.pos + i, last, last ? r.next_token : nullptr, last ? r.logits : nullptr, err))
                return {model::Status::Error, err};
        }
        return {};
    }

    // (a two-node master) A read through decode windows, kMaxWindow rows a round trip: the short reads and tails.
    bool node_window_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                            const std::function<bool()>& stop, std::string& err) {
        int32_t sink[kMaxWindow];
        for (int i = 0; i < n;) {
            model::DecodeRequest q;
            q.tokens = tokens + i;
            q.n_tokens = std::min(kMaxWindow, n - i);
            q.pos = pos + i;
            q.row_tokens = sink;
            if (const model::Result a = node_window(q); !a.ok()) {
                err = a.message;
                return false;
            }
            i += q.n_tokens;
            if (progress) progress(i);
            if (stop && stop()) break;
        }
        return true;
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        // a two-node master reads a short prompt through its windows (opening the chunks' path on both nodes takes about
        // as long as six windows), and any prompt with BASALT_NODE_PROMPT=windows; the others take the chunks' path below
        // on both nodes (node_prompt_open)
        rp_track_.read_from(r.pos);
        if (node_ == 1 && (node_prompt_windows_ || std::max(r.total_tokens, r.n_tokens) <= kNodeWindowPrompt)) {
            in_prompt_ = r.more;
            std::string err;
            if (!node_window_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            return {};
        }
        if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(r.pos);
        settle_tier();
        {
            std::string fe;
            if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
        }
        if (!in_prompt_ || r.pos == 0) {
            forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
            reopen_plan_ = 0;
        }
        in_prompt_ = r.more;
        if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
            std::string err;
            const int batched = r.n_tokens;
            // a read closed between chunks for the windows reopens for its remaining tokens, so a short
            // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
            const int prev_plan = reopen_plan_;
            const int plan_tokens = prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more);
            reopen_plan_ = 0;
            // two nodes, a read between other conversations' windows: the tier stays (borrow_for_between)
            static const bool keep_between = [] {
                const char* e = std::getenv("BASALT_BETWEEN_TIER");
                return !(e != nullptr && std::string(e) == "lend");
            }();
            bool keep = node_ != 0 && keep_between && r.between && plan_tokens >= kLendTierTokens;
            // a final short tail after a yield boundary runs decode windows on the whole tier
            // instead of reopening a prompt workspace just for a handful of tokens
            const int step_tail = m_.prompt_dims().stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
            if (node_ != 2 && !prefill_ && !r.more && r.n_tokens < step_tail && std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
                if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
                if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                    in_prompt_ = false;
                    return {model::Status::Error, err};
                }
                return {};
            }
            {
                static const bool lend_log = [] { const char* e = std::getenv("BASALT_STQ_PROF"); return e && e[0] == '1'; }();
                if (lend_log)
                    basalt::log::info("basalt stq", "read of %d tokens (total %d, plan %d, more %d): short %d, prefill held %d", r.n_tokens,
                                      r.total_tokens, plan_tokens, r.more ? 1 : 0, plan_tokens <= prefillp::kShortPrompt ? 1 : 0, prefill_ ? 1 : 0);
                if (plan_tokens > prefillp::kShortPrompt) release_short_prompt();
                open_prompt_path(plan_tokens);
                if (plan_tokens >= kLendTierTokens && !keep) lend_tiers();
                // the caches take their memory before the prompt workspaces do
                if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
                if (keep && !prefill_ && !borrow_for_between(std::min(std::max(r.n_tokens, prefillp::kMinChunk), prefillp::kGridChunk))) {
                    if (lend_log) basalt::log::info("basalt stq", "a read between windows could not borrow its room: the tier is lent");
                    prefill_.reset();
                    keep = false;
                    between_kept_ = false;
                    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
                    lend_tiers();
                }
                if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                    // a long context's caches left no room: a short prompt/tail runs decode windows
                    // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                    if (r.n_tokens < step_tail && node_ != 2) {
                        if (short_prompt_) {
                            short_prompt_ = false;
                            if (!r.more) in_prompt_ = false;
                        } else {
                            close_prompt_path(/*reset_prompt=*/!r.more);
                        }
                        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                            in_prompt_ = false;
                            return {model::Status::Error, err};
                        }
                        return {};
                    }
                    if (short_prompt_ && plan_tokens <= prefillp::kShortPrompt && borrow_for_short_read(plan_tokens)) err.clear();
                }
                if (!prefill_) {
                    if (lend_log) basalt::log::info("basalt stq", "the read's workspaces did not fit beside the tier (%s): the tier is lent", err.c_str());
                    err.clear();
                    short_prompt_ = false;
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                }
                if (split_) prefill_->open_split_shares(plan_tokens);
                prefill_->progress = r.progress;
                prefill_->live = r.live;
                prefill_->stop = r.stop;
                tap_features();
                if (node_ == 2) {   // a two-node worker: ready for the master's chunks, each answered, until the read's end frame
                    prefill_->set_node_link(node_plink_);
                    const NodePromptReady ready{prefill_->chunk_cap(), 0};
                    std::string le;
                    if (!node_plink_ || !node_plink_->send(kNodePromptReady, &ready, sizeof ready, le)) {
                        node_pbroken_ = true;
                        return prompt_failed("node link: " + le);
                    }
                    node_ready_sent_ = true;
                    if (!prefill_->run_node(hist_, err)) {
                        node_pbroken_ = prefill_->node_broken();
                        return prompt_failed(err);
                    }
                } else {
                    // a two-node master: the worker opens its side first and says its largest chunk
                    if (node_ == 1 && !node_prompt_open(r, err)) return prompt_failed(err);
                    bool ran = prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r.next_tokens, r.next_n);
                    if (node_ == 1) {
                        std::string fe;
                        if (!prefill_->finish_node(fe) && ran) {
                            ran = false;
                            err = fe;
                        }
                        // the worker left the read when it said a chunk failed (or the link broke); else the end frame
                        const bool left = !ran && (err.rfind("worker: ", 0) == 0 || err.rfind("node link: ", 0) == 0);
                        if (!left && !node_prompt_close(fe) && ran) {
                            ran = false;
                            err = fe;
                        }
                    }
                    if (!ran) return prompt_failed(err);
                }
                kv_valid_ = (int64_t) hist_.size();
                if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
                if (!r.more) {
                    close_prompt_path();
                } else if (r.between && between_kept_) {   // the windows run beside the kept workspaces (borrow_for_between)
                    reopen_plan_ = plan_tokens;
                } else if (r.between) {   // the windows run on the whole tier between the chunks
                    reopen_plan_ = plan_tokens;
                    close_prompt_path(/*reset_prompt=*/false);
                }
            }
            return {};
        }
        // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
        if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
        {
            std::string err;
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
        }
        return {};
    }

    model::Result prepare() override {
        std::string e;
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
        return {};
    }

    // A two-node master's state holds both halves: the worker's crosses the link on a save and goes back on a restore, so
    // the server keeps a checkpoint or a parked conversation whole. The worker itself keeps none.
    size_t node_worker_turn_bytes() const { return op_[0] ? op_[0]->turn_bytes_of(xcut_, g_.n_layers) : 0; }
    size_t running_bytes() const override {
        if (node_ == 2) return 0;
        size_t n = 0;
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
        if (node_ == 1) n += node_worker_turn_bytes();
        return n;
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (node_ == 2) return {model::Status::NotImplemented, "a two-node worker keeps no checkpoints: its half is the master's to keep"};
        if (!ops_) return {model::Status::NotImplemented, "no state yet"};
        if (save) {
            if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, kSkippedRows};
            sync_rewind(pos);
        }
        op_[(size_t) 0]->turn_regions(s.regions);
        s.stream = stream_on(0);
        if (node_ == 1) {   // the worker's half rides the checkpoint's host bytes: read off the link on a save
            s.head.resize(node_worker_turn_bytes());
            std::string err;
            if (save && !node_turn_save(pos, s.head, err)) return {model::Status::Error, err};
            return {};
        }
        if (split_) {   // the head card's pieces follow the others in the checkpoint's bytes, moved on their own card
            op_[(size_t) head_]->turn_regions(s.peer_regions);
            s.peer_stream = stream_on(head_);
            s.peer_device = cs_[(size_t) head_].dev;
        }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t* head) override {
        if (!ops_) return {model::Status::Error, "no state yet"};
        if (pos > kv_valid_) return {model::Status::Error, "deepseek41: cannot restore running state past valid KV cells"};
        if (node_ == 1) {   // the worker's half goes back to it
            std::string err;
            if (!node_turn_restore(pos, head, node_worker_turn_bytes(), err)) return {model::Status::Error, err};
        }
        for (int c = clo_; c < chi_; ++c) op_[(size_t) c]->turn_restored();
        whole_from_ = 0;
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        if (drafter_) drafter_->forget_from(dwin_, pos);
        return {};
    }

    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        std::string e;
        core::ExpertTier* t[2] = {nullptr, nullptr};
        for (int c = clo_; c < chi_; ++c) {
            t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
        }
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        release_short_prompt();
        expert_slots = 0;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (low) {
                t[c]->lend_all();
            } else {
                if (!t[c]->reclaim(e)) return {model::Status::Error, e};
                t[c]->grow();
            }
            expert_slots += t[c]->gpu_slots();
        }
        return {};
    }

    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        std::string e;
        core::ExpertTier* t[2] = {nullptr, nullptr};
        for (int c = clo_; c < chi_; ++c) {
            t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
        }
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        release_short_prompt();
        expert_slots = 0;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->replan(mib, e)) return {model::Status::Error, e};
            expert_slots += t[c]->gpu_slots();
        }
        return {};
    }

    // a read of a few thousand tokens streams every expert over the bus
    int64_t disk_min_tokens() const override { return 2048; }

    ExpertCounts expert_counts() const override {
        std::string e;
        ExpertCounts n;
        for (int c = clo_; c < chi_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            n.hits += t->hits();
            n.lookups += t->lookups();
            n.offloaded += t->offloaded();
            n.files += t->file_lookups();
        }
        return n;
    }

    std::vector<CardExperts> experts_by_card() const override {
        std::string e;
        std::vector<CardExperts> out;
        for (int c = clo_; c < chi_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            for (const core::ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
        }
        return out;
    }

    double off_card_expert_share() const override {
        const int64_t total = (int64_t) g_.n_layers * (int64_t) g_.n_expert;
        if (total <= 0) return 0.0;
        std::string e;
        int64_t on_card = 0;
        for (int c = clo_; c < chi_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t != nullptr) on_card += t->gpu_slots();
        }
        return std::clamp((double) (total - on_card) / (double) total, 0.0, 1.0);
    }

    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        std::string e;
        bool any = false;
        std::vector<uint8_t> pair_home;
        std::vector<uint32_t> lookups;
        for (int c = clo_; c < chi_; ++c) {
            core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            std::vector<uint8_t> c_home;
            std::vector<uint32_t> c_look;
            t->expert_pairs(c_home, c_look);
            pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
            lookups.insert(lookups.end(), c_look.begin(), c_look.end());
            any = true;
        }
        total = (int64_t) pair_home.size();
        core::expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
        return any;
    }

    std::string info_words() const override {
        std::string e;
        const std::string kv = m_.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
        int64_t slots = 0, primary = 0, ram_mib = 0;
        program::ExpertSpill spill{};
        bool any = false;
        for (int c = clo_; c < chi_; ++c) {
            core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            slots += (int64_t) t->gpu_slots();
            primary += (int64_t) t->slots();
            ram_mib += t->ram_bytes() >> 20;
            spill.experts += t->spill().experts;
            spill.total += t->spill().total;
            spill.bytes += t->spill().bytes;
            any = true;
        }
        // the caches grow with the conversation: a whole context's bytes beyond what the load reported
        const std::string room = m_.context_room() > 0
            ? " " + core::kv_room_word(core::LoadProgress::cuda(0), m_.context_room(), m_.context()) : std::string();
        return (any ? "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
                          " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill)
                    : kv) + room;
    }

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->cache_bytes(positions);
        if (node_ == 1 && op_[0]) n += op_[0]->cache_bytes_of(xcut_, g_.n_layers, positions);
        return n;
    }

    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (node_ == 2) return {model::Status::NotImplemented, "a two-node worker keeps no cells: its caches are the master's to keep"};
        if (!ops_) return {model::Status::Error, "no state yet"};
        std::string e;
        std::vector<core::ConversationKv> part;
        if (!op_[(size_t) 0]->save_cache(stream_on(0), positions, kv, e)) return {model::Status::Error, e};
        if (node_ == 1) {   // the worker's caches follow this node's, in the layers' order
            if (!node_cells_save(positions, kv, e)) return {model::Status::Error, e};
            return {};
        }
        if (split_) {   // each card saves its own caches, in the global layer order the two lists keep together
            if (!op_[(size_t) head_]->save_cache(stream_on(head_), positions, part, e)) return {model::Status::Error, e};
            kv.insert(kv.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
        }
        return {};
    }

    // The tokens below `positions` come back with them, so the n-gram history is the caller's `tokens`.
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (node_ == 2) return {model::Status::NotImplemented, "a two-node worker keeps no cells: its caches are the master's to keep"};
        if (!ops_) return {model::Status::Error, "no state yet"};
        std::string e;
        if (!ensure_positions(positions, e)) return {model::Status::Error, e};
        if (!op_[(size_t) 0]->restore_cache(stream_on(0), kv, e)) return {model::Status::Error, e};
        if (node_ == 1) {
            size_t n0 = 0;   // this node's caches come first
            for (int il = 0; il < g_.n_layers; ++il)
                if (m_.card_of(il) == 0 && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) ++n0;
            if (!node_cells_restore(positions, kv, std::min(n0, kv.size()), e)) return {model::Status::Error, e};
        } else if (split_) {
            size_t n0 = 0;
            for (int il = 0; il < g_.n_layers; ++il)
                if (m_.card_of(il) == 0 && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) ++n0;
            const size_t at = std::min(n0, kv.size());
            const std::vector<core::ConversationKv> head_kv(kv.begin() + (ptrdiff_t) at, kv.end());
            if (!op_[(size_t) head_]->restore_cache(stream_on(head_), head_kv, e)) return {model::Status::Error, e};
        }
        kv_valid_ = positions;
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        has_sampling_ = false;
        if (drafter_) drafter_->reset(dwin_);
        return {};
    }

    model::Result set_history(const int32_t* tokens, int64_t n) override {
        if (prefill_) prefill_->cancel_ahead();
        hist_.assign(tokens, tokens + n);
        return {};
    }

    void end_prompt() override {
        in_prompt_ = false;
        reopen_plan_ = 0;
        last_drawn_.drawn = false;
        has_sampling_ = false;
        if (prefill_) {
            prefill_->cancel_ahead();
            close_prompt_path();
        }
    }

    model::Result set_logit_bias(const float* bias) override {
        if (node_ == 1) {   // the draws are the worker's: the bias goes to it, when there is one or was one
            const bool was = bias_on_;
            bias_on_ = bias != nullptr;
            if (!was && !bias_on_) return {};
            NodeDraw h{};
            h.session = node_id_;
            h.op = kNodeDrawBias;
            h.has_bias = bias_on_ ? 1 : 0;
            NodeDrawReply rep{};
            std::string ne;
            std::vector<platform::LinkPart> parts;
            if (bias_on_) parts.push_back({bias, (size_t) g_.n_vocab * sizeof(float)});
            if (!node_draw_ask(h, parts, rep, nullptr, 0, ne)) return {model::Status::Error, ne};
            return {};
        }
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, e};
        return {};
    }

    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (node_ == 1) {   // the logits and the draws live on the worker
            NodeDraw h{};
            h.session = node_id_;
            h.op = kNodeDrawResample;
            h.row = row;
            h.has_mask = allow_mask ? 1 : 0;
            h.has_bias = bias ? 1 : 0;
            std::vector<platform::LinkPart> parts;
            if (allow_mask) parts.push_back({allow_mask, (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t)});
            if (bias) parts.push_back({bias, (size_t) g_.n_vocab * sizeof(float)});
            NodeDrawReply rep{};
            std::string ne;
            if (!node_draw_ask(h, parts, rep, nullptr, 0, ne)) return {model::Status::Error, ne};
            token = rep.token;
            return {};
        }
        ToCard hc(*this, head_);   // the logits and draws live with the head card
        const cudaStream_t st = stream_;
        ensure_exact_head(st);
        std::string e;
        if (allow_mask && !device_mask(d_mask_, allow_mask, e)) return {model::Status::Error, e};
        if (bias && !device_bias(d_resample_bias_, bias, e)) return {model::Status::Error, e};
        kernels::SamplerParams sp = sampling_;
        sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask ? d_mask_ : nullptr;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        kernels::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                               history_len_, sp, am_dev_, st);
        if (cudaMemcpyAsync(h_next_, am_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "the masked draw failed"};
        token = *h_next_;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n <= 0 || row0 < 0 || row0 + n > kMaxWindow) return {model::Status::Error, "row_logprobs: rows out of range"};
        if (node_ == 1) {
            NodeDraw h{};
            h.session = node_id_;
            h.op = kNodeDrawLogprobs;
            h.row = row0;
            h.n = n;
            h.top = top;
            NodeDrawReply rep{};
            std::string ne;
            if (!node_draw_ask(h, {{picks, (size_t) n * sizeof(int32_t)}}, rep, out, (size_t) n * kernels::kLogprobStride, ne))
                return {model::Status::Error, ne};
            return {};
        }
        ToCard hc(*this, head_);   // the head rows stand with the head card
        const cudaStream_t st = stream_;
        ensure_exact_head(st);
        float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kMaxWindow, (int) g_.n_vocab);
        int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kMaxWindow * kernels::kLogprobStride);
        if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
            return {model::Status::Error, "row_logprobs: the picks copy failed"};
        kernels::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, (int) g_.n_vocab, d_picks, top, d_out, lp_buf_, st);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                            st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "row_logprobs: the kernel failed"};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (node_ == 1) {
            NodeDraw h{};
            h.session = node_id_;
            h.op = kNodeDrawLogits;
            h.row = row;
            NodeDrawReply rep{};
            std::string ne;
            if (!node_draw_ask(h, {}, rep, out, (size_t) g_.n_vocab, ne)) return {model::Status::Error, ne};
            return {};
        }
        ToCard hc(*this, head_);
        const cudaStream_t st = stream_;
        ensure_exact_head(st);
        cudaStreamSynchronize(st);
        if (basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "the head logits copy failed"};
        return {};
    }

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) override {
        std::string err;
        core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
        core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
        if (!image_) {   // this slot's image buffers, filled per request
            image_ = t0 ? m_.prompt_host().take_image() : nullptr;
            if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
        }
        vision::Image& img = image_->picture;
        if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
        // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
        // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
        const auto above_floor = [&] {
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
            return !t0 || free_b >= t0->free_floor();
        };
        const auto lend = [&] {
            if (!t0) return false;
            cudaStreamSynchronize(stream_on(0));
            t0->lend_all();
            return true;
        };
        if (!vis_) {
            release_short_prompt();
            cudaStreamSynchronize(stream_on(0));
            vis_borrowed_ = true;
            if (t0) t0->shrink();
            vision::Mmproj mp;
            if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
            vis_ = std::make_unique<VisionEncoder>();
            bool loaded = vis_->init(mp, m_.vision_blas(), err);
            if (!loaded && lend()) {
                vis_ = std::make_unique<VisionEncoder>();
                err.clear();
                loaded = vis_->init(mp, m_.vision_blas(), err);
            }
            if (!loaded) { images_done(); return {model::Status::Error, err}; }
            vis_merge_ = mp.hp().merge;
            vis_min_pixels_ = mp.hp().min_pixels;
        }
        const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
        bool room = vis_->reserve(pl, err) && above_floor();
        if (!room && lend()) {
            err.clear();
            room = vis_->reserve(pl, err) && above_floor();
        }
        if (!room) {
            if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
            images_done();
            return {model::Status::Error, err};
        }
        std::vector<float>& patches = image_->patches;
        image_patches(img, pl, patches);
        if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
        n_rows = pl.n_tokens();
        return {};
    }

    void images_done() override {
        if (image_) {   // the picture's decode and patch rows leave with the request
            std::vector<uint8_t>().swap(image_->picture.rgb);
            std::vector<float>().swap(image_->patches);
        }
        if (!vis_borrowed_) return;
        vis_borrowed_ = false;
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        vis_.reset();
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
                if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
                t->grow();
            }
        }
    }

    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override {
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(pos);
        settle_tier();
        std::string err;
        if (n_rows > prefillp::kShortPrompt) release_short_prompt();
        if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
        in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
        open_prompt_path(n_rows);
        if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
        if (!prefill_ && !make_prefill_fit(n_rows, err) && !(short_prompt_ && borrow_for_short_read(n_rows))) {
            err.clear();
            short_prompt_ = false;
            lend_tiers();
            if (!make_prefill_fit(n_rows, err)) return prompt_no_room(err);
        }
        if (split_) prefill_->open_split_shares(n_rows);
        tap_features();
        if (node_ == 1) {   // a two-node master: the worker opens its side of the read, as for text
            model::PrefillRequest pr;
            pr.n_tokens = n_rows;
            pr.total_tokens = n_rows;
            pr.pos = pos;
            pr.rows_after = -1;
            // the worker closes its side after the picture, as this node does below: its tier takes back the memory it
            // lent the read (left open, the windows that follow ran with no expert on its card)
            pr.more = false;
            if (!node_prompt_open(pr, err)) return prompt_failed(err);
        }
        bool ran = prefill_->run_embeddings(rows, n_rows, pos, hist_, err);
        if (node_ == 1) {
            std::string fe;
            if (!prefill_->finish_node(fe) && ran) {
                ran = false;
                err = fe;
            }
            const bool left = !ran && (err.rfind("worker: ", 0) == 0 || err.rfind("node link: ", 0) == 0);
            if (!left && !node_prompt_close(fe) && ran) {
                ran = false;
                err = fe;
            }
        }
        if (!ran) return prompt_failed(err);
        kv_valid_ = (int64_t) hist_.size();
        close_prompt_path(/*reset_prompt=*/false);
        return {};
    }

    // ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
    model::Result kv_back(int64_t positions) override {
        if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
        std::string e;
        if (ensure_positions(positions, e)) return {};
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
        return {model::Status::Error, e};
    }
    void kv_trim(int64_t positions) override {
        const int64_t keep = std::max<int64_t>(0, positions);
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            op_[(size_t) c]->trim_to(keep);
        }
        kv_valid_ = std::min(kv_valid_, keep);
        if ((int64_t) hist_.size() > keep) {
            hist_.resize((size_t) keep);
            if (keep < whole_from_) whole_from_ = 0;
            feat_n_ = 0;
            staged_ = false;
            last_drawn_.drawn = false;
            if (drafter_) drafter_->forget_from(dwin_, keep);
        }
    }
    std::string kv_pool_line() const override {
        char line[200];
        const core::KvPool& p = m_.kv_pool(0).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                      (double) p.budget() / 1048576.0, (double) kv_bytes() / 1048576.0);
        return line;
    }
    // Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
    uint64_t kv_room_wanted(int64_t) override {
        uint64_t want = 0;
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            size_t free_b = 0, total_b = 0;
            if (t && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
        }
        return want;
    }
    // Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the tiers' closed slots
    // open again.
    void kv_room_take() override {
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            if (!t || t->closed_wanted(0) == 0) continue;
            cudaDeviceSynchronize();
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow();
        }
    }
    int64_t kv_bytes() const override {
        uint64_t n = 0;
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->kv_backing();
        return (int64_t) n;
    }
    // A slot's prompt reads in chunks of the canonical grid. The prompt path shares the expert tier, the CPU pool and the
    // second cards' shares with the windows, so every chunk reads on the serving thread and the windows run between chunks.
    // While no other slot is decoding, keep the wider kHomeChunk grid (8192) so solo reads on slots >= 1 do not stream
    // RAM experts twice as often while still honouring BYIELD boundaries.
    int prefill_window_rows() const override { return prefillp::kGridChunk; }
    int prefill_alone_rows() const override { return prefillp::kHomeChunk; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches, window ring and compressor state (its layer ops),
    // its Engram reads and history, its drafter rows, logits and draws; the attention (with the compressor and the
    // indexer) and the Engram run per segment over its own state, as its solo window of that many rows would, the rest
    // over every row. The host places the experts layer by layer, so the forward runs directly every window
    // (batch_captured false). A batch window holds DsModel::batch_rows() rows, a segment at most a session's own window (kMaxT).
    int batch_rows() const override { return m_.batch_rows(); }
    // a window's cost a row is its missed experts' (the CPU's and the bus's), which wider windows share: with routed_experts()
    // the engine fits a single-window cost model (DraftCost) and prices each draft row against it instead of splitting rounds
    bool measured_rounds() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    void set_split_pipeline_overlap(bool on) override { split_pipe_overlap_ = on; }

protected:
    const char* batch_name() const override { return "deepseek41"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits and draws live on the head card: the driver syncs this stream at the window's end
    // and queues every session's take and draw on it, so with a split it is that card's stream, not the leader's card-0 one.
    cudaStream_t batch_stream() const override { return stream_on(head_); }
    bool batch_captured() const override { return false; }
    bool batch_stage0_capable() const override {
        if (node_ == 1) return true;   // a two-node master: stage 0 here, stage 1 on the worker
        return split_ && (!drafter_ || drafter_card_ == 0) && cs_[0].dev != cs_[(size_t) head_].dev;
    }
    cudaStream_t batch_stream_stage0() const override { return stream_on(0); }
    cudaStream_t batch_stream_stage1() const override { return stream_on(node_ == 1 ? 0 : head_); }
    // a decode window with tensor dumps runs in turn
    bool batch_ready() const override {
        std::string e;
        if (!dump_dir_.empty()) return false;
        for (int c = clo_; c < chi_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (!t || !op_[(size_t) c]->graph_capable()) return false;
        }
        return true;
    }
    // What step() does before the layers, on this session's stream: the draw, the drafter's rows of the last window, the
    // history, the positions staged (the last window's compressor commit), the rows' embeddings and their Engram reads.
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override {
        end_kept_read();
        const int T = r.n_tokens;
        if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
            err = "a batch window of " + std::to_string(T) + " rows without row picks";
            return false;
        }
        if (!prepare_draw(r, err)) return false;
        err_.clear();
        if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/false)) {
            err = err_.empty() ? "deepseek41: the batch window failed" : err_;
            return false;
        }
        return true;
    }
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override {
        if (node_ == 1 && !pipe_chain_) m_.node_enter(this);
        if (chain_.pending) node_chain_drop();   // (a window run ahead that the server did not ask for)
        end_kept_read();
        const int T = r.n_tokens;
        if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
            err = "a batch window of " + std::to_string(T) + " rows without row picks";
            return false;
        }
        core::OnDevice on0(cs_[0].dev);
        err_.clear();
        if (node_ == 1) {
            // a two-node master draws nothing itself (prepare_draw is the worker's), but its drafter draws its drafts from the
            // request's sampling (draft_begin), for the worker's sampler to keep them by their proposals
            if (r.sampling != nullptr) {
                sampling_ = *r.sampling;
            } else {
                sampling_ = kernels::SamplerParams{};
                sampling_.greedy = true;
            }
            has_sampling_ = true;
        }
        if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/true)) {
            err = err_.empty() ? "deepseek41: the batch window failed" : err_;
            return false;
        }
        return true;
    }
    bool batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) override {
        if (node_ == 1) return true;   // the worker's, when the window reaches it
        core::OnDevice on1(cs_[(size_t) head_].dev);
        if (r.pos == 0) op_[(size_t) head_]->reset();
        if (!prepare_draw(r, err)) return false;
        std::string se;
        if (!op_[(size_t) head_]->stage_token(r.pos, r.n_tokens, stream_on(head_), se)) {
            err = se.empty() ? "deepseek41: stage 1 token staging failed" : se;
            return false;
        }
        if (cudaStreamSynchronize(stream_on(head_)) != cudaSuccess) {
            err = "the stage-1 staged rows did not land";
            return false;
        }
        return true;
    }
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override {
        const size_t row = (size_t) kHcMult * g_.n_embd;
        ToCard c0(*this, 0);   // the rows feed layer 0, which the first card runs: with a split they ride its stream
        const cudaStream_t st = split_ ? stream_ : (cudaStream_t) v.stream;
        for (int i = 0; i < v.n; ++i) {
            const Session* s = static_cast<const Session*>(v.ss[i]);
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            if (cudaMemcpyAsync(x_ + (size_t) sg.row0 * row, s->h_emb4_, (size_t) sg.rows * row * sizeof(float), cudaMemcpyHostToDevice,
                                st) != cudaSuccess) {
                err = "the embeddings' copy failed";
                return false;
            }
        }
        return true;
    }
    bool batch_forward(const model::BatchView& v, std::string& err) override {
        err_.clear();
        LossyWindow lossy(*this);
        if (batch_layers(v)) return true;
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override {
        err_.clear();
        LossyWindow lossy(*this, 0, 1);
        if (batch_layers_stage0(v)) return node_ != 1 || node_send(v, err);   // a two-node master: the rows leave for the worker
        err = err_.empty() ? "deepseek41: stage 0 failed" : err_;
        return false;
    }
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override {
        err_.clear();
        if (node_ == 1) return node_recv(v, err);   // the worker ran it: its picks
        LossyWindow lossy(*this, head_, head_ + 1);
        if (batch_layers_stage1(v)) return true;
        err = err_.empty() ? "deepseek41: stage 1 failed" : err_;
        return false;
    }
    // segment i's head rows into its logits, as its solo window leaves them (every row of a verify window), and its
    // drafter rows' bookkeeping
    void batch_take(const model::BatchView& v, int i) override {
        if (node_ == 1) {   // the head rows are the worker's: this end keeps the window's place for the drafter
            if (drafter_) {
                feat_pos0_ = v.reqs[i].pos;
                feat_n_ = v.reqs[i].n_tokens;
            }
            head_screened_ = false;
            head_screened_t_ = 0;
            return;
        }
        ToCard hc(*this, head_);   // the head rows stand with the head card
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const Session* lead = static_cast<const Session*>(v.ss[0]);
        const int h = v.head[i];
        const size_t V = (size_t) g_.n_vocab;
        if (drafter_) {
            feat_pos0_ = r.pos;
            feat_n_ = r.n_tokens;
        }
        if (h == 0) {
            head_screened_ = false;
            head_screened_t_ = 0;
            return;
        }
        const float* src = lead->blogits_ + (size_t) (sg.row0 + sg.rows - h) * V;
        cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
        head_screened_ = lead->batch_head_screened_;
        head_screened_t_ = h;
        if (head_screened_) {
            const size_t xrow = kernels::native_q8_1_bytes(g_.n_embd, 1);
            const uint8_t* qsrc = (const uint8_t*) lead->q8_ + (size_t) (sg.row0 + sg.rows - h) * xrow;
            cudaMemcpyAsync(head_q8_, qsrc, (size_t) h * xrow, cudaMemcpyDeviceToDevice, v.stream);
        }
        if (r.logits) cudaMemcpyAsync(r.logits, logits_, (size_t) (r.n_tokens > 1 ? h : 1) * V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
    // its draws, as step() draws a window's (every row) or one token's
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        if (node_ == 1) return h_next_;   // the worker's draws, as node_recv left them
        ToCard hc(*this, head_);   // the sampler reads the head card's logits
        const int h = v.head[i];
        void* st = v.stream;
        if (h > 1) {
            if (draw_kernel_) {
                if (sampling_.n_drawn > 0 &&
                    cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, (cudaStream_t) st) !=
                        cudaSuccess) {
                    err = "the drawn drafts upload failed";
                    return nullptr;
                }
                typ_n_ = 0;
                // the rows that may keep a draft by its chance: the request's thinking block (until its closing tag is among
                // the window's tokens), or every row under the worker's BASALT_NODE_TYPICAL
                typ_p_ = typical_ > 0.0f ? typical_ : sampling_.think_close_id >= 0 && !typ_closed_ ? sampling_.think_accept : 0.0f;
                int typ_rows = 0;
                if (typ_p_ > 0.0f && node_ == 2 && (int) node_tok_.size() == h) {
                    typ_rows = h - 1;
                    if (typical_ <= 0.0f)
                        for (int t = 0; t < h; ++t)
                            if (node_tok_[(size_t) t] == sampling_.think_close_id) {
                                typ_rows = std::min(typ_rows, t);
                                break;
                            }
                }
                if (typ_rows > 0 && typ_buffers()) {
                    for (int t = 0; t < typ_rows; ++t) h_typ_q_[t] = node_tok_[(size_t) t + 1];
                    cudaMemcpyAsync(d_typ_q_, h_typ_q_, (size_t) typ_rows * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) st);
                    kernels::sample_tokens_probe(logits_, h, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_,
                                                 d_typ_q_, typ_rows, d_typ_p_, st);
                    cudaMemcpyAsync(h_typ_p_, d_typ_p_, (size_t) typ_rows * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) st);
                    typ_n_ = typ_rows;
                } else {
                    kernels::sample_tokens(logits_, h, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
                }
            } else {
                argmax_rows(logits_, h, g_.n_vocab, am_dev_, am_ws_, st);
            }
        } else if (draw_kernel_) {
            kernels::SamplerParams sp = sampling_;
            sp.n_drawn = 0;
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, am_dev_, st);
        } else {
            argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
        }
        if (cudaMemcpyAsync(h_next_, am_dev_, (size_t) h * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
            err = "the picks' copy failed";
            return nullptr;
        }
        return h_next_;
    }
    bool typ_buffers() {
        if (d_typ_q_ != nullptr) return true;
        void *a = nullptr, *b = nullptr;
        if (cudaMalloc(&a, kMaxWindow * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&b, kMaxWindow * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc((void**) &h_typ_q_, kMaxWindow * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_typ_p_, kMaxWindow * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            typical_ = 0.0f;
            return false;
        }
        allocs_.push_back(a);
        allocs_.push_back(b);
        d_typ_q_ = (int32_t*) a;
        d_typ_p_ = (float*) b;
        return true;
    }
    // The batch leaves its leader on the head card, where its last layers ran: end every batch back on the first,
    // where the engine is served.
    bool batch_end(std::optional<cudaError_t> synced) override {
        const bool ok = synced == cudaSuccess;
        set_card(clo_);   // the first card this process holds (a two-node worker's is card 1)
        return ok;
    }

    // ---- a two-node run (docs/architecture/two-node.md): this process runs one card of the split, the other node the other.
    // The master runs the split pipeline's stage 0 and the worker its stage 1; what crosses is the hand-off's staging
    // (hand_off_out leaves it, hand_off_in reads it) with the window's tokens, and the head's picks back.

    // One window: stage 0 here, stage 1 on the worker.
    model::Result node_window(const model::DecodeRequest& q) {
        model::ModelSession* self = this;
        const auto t0 = std::chrono::steady_clock::now();
        const model::Result a = decode_batch_stage0(&self, &q, 1);
        node_stage0_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!a.ok()) return a;
        if (node_chain_try(q)) {   // a window run ahead left behind this one, whose answer is read here
            const model::Result f = node_finish(q);
            mstash_.swap(mstash_new_);
            mstash_n_ = drafter_ ? q.n_tokens : 0;
            return f;
        }
        return decode_batch_stage1(&self, &q, 1);
    }
    // ---- the head's rows from the master (node_frames.hpp, NodeDraw)
    // (master) One request about the last window's rows and its answer: `floats` floats into `out` when it carries some.
    // A window run ahead has put its own rows in the worker's head: it is dropped first, and the worker answers from the
    // rows it set aside when that window began.
    bool node_draw_ask(NodeDraw h, const std::vector<platform::LinkPart>& payload, NodeDrawReply& rep, float* out, size_t floats, std::string& err) {
        m_.node_enter(this);
        if (h.op != kNodeDrawBias && chain_.pending) {
            node_chain_drop();
            h.prev = 1;
        }
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        std::vector<platform::LinkPart> parts;
        parts.push_back({&h, sizeof h});
        parts.insert(parts.end(), payload.begin(), payload.end());
        platform::LinkFrame f;
        if (!link->send_parts(kNodeDraw, parts.data(), parts.size(), err) || !link->recv_head(f, err)) {
            err = "node link: " + err;
            return false;
        }
        if (f.type == kNodeError) {
            std::string why((size_t) f.bytes, ' ');
            if (f.bytes != 0 && !link->recv_body(why.data(), why.size(), err)) return false;
            err = "worker: " + why;
            return false;
        }
        if (f.type != kNodeDrawReply || f.bytes < sizeof rep || !link->recv_body(&rep, sizeof rep, err) || rep.floats != floats ||
            f.bytes != sizeof rep + floats * sizeof(float) || (floats != 0 && !link->recv_body(out, floats * sizeof(float), err))) {
            err = "node link: not the worker's answer to a request about the head's rows";
            return false;
        }
        return true;
    }

public:
    // (worker) The head's inputs, the sampling and the histories of the window before a chained one, set aside as the
    // chained window begins: a draw the master asks for on that window's rows is made from them.
    void node_prev_stash(int T) {
        node_prev_ran_ = false;
        if (T < 1 || T > kMaxWindow || head_q8_ == nullptr) return;
        ToCard hc(*this, head_);
        core::OnDevice here(cs_[(size_t) head_].dev);
        const size_t xrow = kernels::native_q8_1_bytes((int) g_.n_embd, 1);
        if (node_prev_q8_ == nullptr) {
            void *a = nullptr, *b = nullptr;
            if (cudaMalloc(&a, (size_t) kMaxWindow * xrow) != cudaSuccess || cudaMalloc(&b, (size_t) kHistoryCap * kMaxWindow * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                if (a) cudaFree(a);
                return;
            }
            allocs_.push_back(a);
            allocs_.push_back(b);
            node_prev_q8_ = a;
            node_prev_hist_ = (int32_t*) b;
        }
        bool ok = cudaMemcpyAsync(node_prev_q8_, head_q8_, (size_t) T * xrow, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
        if (ok && history_len_ > 0 && d_hist_ != nullptr)
            ok = cudaMemcpyAsync(node_prev_hist_, d_hist_, (size_t) T * (size_t) history_len_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
        ok = ok && cudaStreamSynchronize(stream_) == cudaSuccess;
        node_prev_sp_ = sampling_;
        node_prev_hist_len_ = history_len_;
        node_prev_T_ = T;
        node_prev_ran_ = ok;
    }
    // (worker) The head's rows put back as they stood for that window: its exact logits and what its draws read.
    bool node_prev_restore() {
        if (!node_prev_ran_) return true;
        node_prev_ran_ = false;
        ToCard hc(*this, head_);
        core::OnDevice here(cs_[(size_t) head_].dev);
        const DevTensor* head = m_.tensor("output.weight");
        if (head == nullptr) return false;
        kernels::native_mmvq(head->type, head->ptr, node_prev_q8_, logits_, g_.n_embd, g_.n_vocab, node_prev_T_, stream_);
        head_screened_ = false;
        sampling_ = node_prev_sp_;
        history_len_ = node_prev_hist_len_;
        if (history_len_ > 0 && d_hist_ != nullptr &&
            cudaMemcpyAsync(d_hist_, node_prev_hist_, (size_t) node_prev_T_ * (size_t) history_len_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return false;
        return true;
    }
    // (worker) A request about the head's rows, its header read. False: the link is out of step. True with `err`: refused,
    // the frame read whole. On success the answer has been sent.
    bool node_draw(platform::NodeLink& link, const NodeDraw& h, uint64_t bytes, std::string& err) {
        const size_t V = (size_t) g_.n_vocab, mask_b = ((V + 31u) / 32u) * sizeof(uint32_t), bias_b = V * sizeof(float);
        const size_t picks_b = h.op == kNodeDrawLogprobs && h.n > 0 && h.n <= kMaxWindow ? (size_t) h.n * sizeof(int32_t) : 0;
        const size_t want = sizeof h + (h.has_mask ? mask_b : 0) + (h.has_bias ? bias_b : 0) + picks_b;
        std::string le;
        if (bytes != want || (h.op == kNodeDrawLogprobs && picks_b == 0)) return false;
        node_draw_mask_.resize(h.has_mask ? mask_b / sizeof(uint32_t) : 0);
        node_draw_bias_.resize(h.has_bias ? V : 0);
        int32_t picks[kMaxWindow] = {};
        if ((h.has_mask && !link.recv_body(node_draw_mask_.data(), mask_b, le)) || (h.has_bias && !link.recv_body(node_draw_bias_.data(), bias_b, le)) ||
            (picks_b != 0 && !link.recv_body(picks, picks_b, le)))
            return false;
        const auto reply = [&](const NodeDrawReply& rep, const float* f) {
            const platform::LinkPart parts[2] = {{&rep, sizeof rep}, {f, (size_t) rep.floats * sizeof(float)}};
            if (link.send_parts(kNodeDrawReply, parts, 2, le)) return true;
            err = "node link: " + le;
            return false;
        };
        if (h.op == kNodeDrawBias) {
            const model::Result r = set_logit_bias(h.has_bias ? node_draw_bias_.data() : nullptr);
            if (!r.ok()) { err = r.message; return true; }
            return reply(NodeDrawReply{}, nullptr);
        }
        if (h.row < 0 || h.row >= kMaxWindow) { err = "deepseek41: a draw on a row this worker does not hold"; return true; }
        if (h.prev != 0 && !node_prev_restore()) { err = "deepseek41: the rows of the window before could not be put back"; return true; }
        if (h.op == kNodeDrawResample) {
            int32_t token = -1;
            const model::Result r = resample_row(h.row, h.has_mask ? node_draw_mask_.data() : nullptr, h.has_bias ? node_draw_bias_.data() : nullptr, token);
            if (!r.ok()) { err = r.message; return true; }
            return reply(NodeDrawReply{token, 0, 0}, nullptr);
        }
        if (h.op == kNodeDrawLogits) {
            node_draw_out_.resize(V);
            const model::Result r = copy_logits(h.row, node_draw_out_.data());
            if (!r.ok()) { err = r.message; return true; }
            return reply(NodeDrawReply{0, 0, (uint64_t) V}, node_draw_out_.data());
        }
        if (h.op == kNodeDrawLogprobs) {
            node_draw_out_.resize((size_t) h.n * kernels::kLogprobStride);
            const model::Result r = row_logprobs(h.row, h.n, picks, h.top, node_draw_out_.data());
            if (!r.ok()) { err = r.message; return true; }
            return reply(NodeDrawReply{0, 0, (uint64_t) node_draw_out_.size()}, node_draw_out_.data());
        }
        err = "deepseek41: a request about the head's rows this worker does not know";
        return true;
    }

private:
    // ---- a conversation's state on two nodes (node_frames.hpp, NodeState)
    // (master) One state request and its answer's header; the answer's payload stays on the link for the caller.
    bool node_state_ask(int32_t op, int64_t pos, const std::vector<platform::LinkPart>& payload, NodeStateReply& rep, platform::NodeLink*& link,
                        std::string& err) {
        m_.node_enter(this);
        if (chain_.pending) node_chain_drop();   // (a window run ahead would answer first)
        link = m_.node_link(err);
        if (!link) return false;
        const NodeState h{node_id_, op, pos};
        std::vector<platform::LinkPart> parts;
        parts.push_back({&h, sizeof h});
        parts.insert(parts.end(), payload.begin(), payload.end());
        platform::LinkFrame f;
        if (!link->send_parts(kNodeState, parts.data(), parts.size(), err) || !link->recv_head(f, err)) {
            err = "node link: " + err;
            return false;
        }
        if (f.type == kNodeError) {
            std::string why((size_t) f.bytes, ' ');
            if (f.bytes != 0 && !link->recv_body(why.data(), why.size(), err)) return false;
            err = "worker: " + why;
            return false;
        }
        if (f.type != kNodeStateReply || f.bytes < sizeof rep || !link->recv_body(&rep, sizeof rep, err)) {
            err = "node link: not the worker's answer to a state request";
            return false;
        }
        return true;
    }
    bool node_turn_save(int64_t pos, std::vector<uint8_t>& head, std::string& err) {
        NodeStateReply rep{};
        platform::NodeLink* link = nullptr;
        if (!node_state_ask(kNodeTurnSave, pos, {}, rep, link, err)) return false;
        if (rep.bytes != head.size() || (rep.bytes != 0 && !link->recv_body(head.data(), head.size(), err))) {
            err = "node link: the worker's running state has another size than this node counts";
            return false;
        }
        return true;
    }
    bool node_turn_restore(int64_t pos, const uint8_t* head, size_t bytes, std::string& err) {
        NodeStateReply rep{};
        platform::NodeLink* link = nullptr;
        return node_state_ask(kNodeTurnRestore, pos, {{head, bytes}}, rep, link, err);
    }
    bool node_cells_save(int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) {
        NodeStateReply rep{};
        platform::NodeLink* link = nullptr;
        if (!node_state_ask(kNodeCellsSave, positions, {}, rep, link, err)) return false;
        for (int i = 0; i < rep.n; ++i) {
            core::ConversationKv k;
            if (!node_cell_recv(*link, k, err)) return false;
            kv.push_back(std::move(k));
        }
        return true;
    }
    bool node_cells_restore(int64_t positions, const std::vector<core::ConversationKv>& kv, size_t from, std::string& err) {
        const NodeStateReply pre{(int32_t) (kv.size() - from), 0, 0};
        std::vector<NodeCell> meta;
        meta.reserve(kv.size() - from);
        std::vector<platform::LinkPart> parts;
        parts.push_back({&pre, sizeof pre});
        for (size_t i = from; i < kv.size(); ++i) node_cell_parts(kv[i], meta, parts);
        NodeStateReply rep{};
        platform::NodeLink* link = nullptr;
        return node_state_ask(kNodeCellsRestore, positions, parts, rep, link, err);
    }
    // One cache as the parts of a frame (its fields, its latents, its index keys), and read back off the link.
    static void node_cell_parts(const core::ConversationKv& k, std::vector<NodeCell>& meta, std::vector<platform::LinkPart>& parts) {
        meta.push_back(NodeCell{k.format, 0, k.cells, k.page_size, (uint64_t) k.k.size(), (uint64_t) k.v.size()});
        parts.push_back({&meta.back(), sizeof(NodeCell)});
        const auto add = [&](const core::ConversationBuffer& b) {
            b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) {
                parts.push_back({p, n});
                return true;
            });
        };
        add(k.k);
        add(k.v);
    }
    static bool node_cell_recv(platform::NodeLink& link, core::ConversationKv& k, std::string& err) {
        NodeCell c{};
        if (!link.recv_body(&c, sizeof c, err)) return false;
        k.format = c.format;
        k.cells = c.cells;
        k.page_size = c.page_size;
        k.k.resize_for_overwrite((size_t) c.k_bytes);
        k.v.resize_for_overwrite((size_t) c.v_bytes);
        const auto take = [&](core::ConversationBuffer& b) {
            return b.visit(0, b.size(), [&](uint8_t* p, size_t n, size_t) { return link.recv_body(p, n, err); });
        };
        if (!take(k.k) || !take(k.v)) {
            if (err.empty()) err = "a cache's bytes did not arrive";
            return false;
        }
        return true;
    }

public:
    // (worker) A state request, its header read: this node's half of a save or of a restore. False: the link is out of
    // step. True with `err`: refused, the frame read whole. On success the answer has been sent.
    bool node_state(platform::NodeLink& link, const NodeState& h, uint64_t bytes, std::string& err) {
        const size_t payload = (size_t) bytes - sizeof h;
        LayerOps* op = op_[(size_t) head_].get();
        const cudaStream_t st = stream_on(head_);
        core::OnDevice here(cs_[(size_t) head_].dev);
        std::string le;
        const auto reply = [&](const NodeStateReply& rep, const std::vector<platform::LinkPart>& more) {
            std::vector<platform::LinkPart> parts;
            parts.push_back({&rep, sizeof rep});
            parts.insert(parts.end(), more.begin(), more.end());
            if (link.send_parts(kNodeStateReply, parts.data(), parts.size(), le)) return true;
            err = "node link: " + le;
            return false;
        };
        const auto drain = [&](size_t n) {   // a refused request's payload leaves the link
            std::vector<uint8_t> sink(std::min<size_t>(n, 1u << 20));
            while (n > 0) {
                const size_t take = std::min(n, sink.size());
                if (!link.recv_body(sink.data(), take, le)) return false;
                n -= take;
            }
            return true;
        };
        if (h.op == kNodeTurnSave || h.op == kNodeTurnRestore) {
            std::vector<core::DeviceRegion> regions;
            op->turn_regions(regions);
            size_t total = 0;
            for (const core::DeviceRegion& r : regions) total += r.bytes;
            node_state_buf_.resize(total);
            if (h.op == kNodeTurnSave) {
                if (payload != 0) return false;
                sync_rewind(h.pos);
                if (cudaStreamSynchronize(st) != cudaSuccess) { err = "deepseek41: the worker's stream failed before a state save"; return true; }
                size_t at = 0;
                for (const core::DeviceRegion& r : regions) {
                    if (basalt::core::device_copy(node_state_buf_.data() + at, r.dev, r.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "deepseek41: reading the worker's running state failed";
                        return true;
                    }
                    at += r.bytes;
                }
                return reply(NodeStateReply{0, 0, (uint64_t) total}, {{node_state_buf_.data(), total}});
            }
            if (payload != total) {
                if (!drain(payload)) return false;
                err = "deepseek41: a running state of another size than this worker's";
                return true;
            }
            if (total != 0 && !link.recv_body(node_state_buf_.data(), total, le)) return false;
            if (cudaStreamSynchronize(st) != cudaSuccess) { err = "deepseek41: the worker's stream failed before a state restore"; return true; }
            size_t at = 0;
            for (const core::DeviceRegion& r : regions) {
                if (basalt::core::device_copy(r.dev, node_state_buf_.data() + at, r.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "deepseek41: writing the worker's running state failed";
                    return true;
                }
                at += r.bytes;
            }
            op->turn_restored();
            node_state_restored(h.pos);
            return reply(NodeStateReply{}, {});
        }
        if (h.op == kNodeCellsSave) {
            if (payload != 0) return false;
            std::vector<core::ConversationKv> kv;
            std::string e;
            if (!op->save_cache(st, h.pos, kv, e)) { err = e.empty() ? "deepseek41: the worker's caches could not be read" : e; return true; }
            std::vector<NodeCell> meta;
            meta.reserve(kv.size());
            std::vector<platform::LinkPart> parts;
            for (const core::ConversationKv& k : kv) node_cell_parts(k, meta, parts);
            return reply(NodeStateReply{(int32_t) kv.size(), 0, 0}, parts);
        }
        if (h.op == kNodeCellsRestore) {
            NodeStateReply pre{};
            if (payload < sizeof pre || !link.recv_body(&pre, sizeof pre, le) || pre.n < 0 || pre.n > g_.n_layers) return false;
            std::vector<core::ConversationKv> kv((size_t) pre.n);
            for (core::ConversationKv& k : kv)
                if (!node_cell_recv(link, k, le)) return false;
            std::string e;
            if (!ensure_positions(h.pos, e) || !op->restore_cache(st, kv, e)) {
                err = e.empty() ? "deepseek41: the worker's caches could not be written" : e;
                return true;
            }
            kv_valid_ = h.pos;
            node_state_restored(h.pos);
            return reply(NodeStateReply{}, {});
        }
        if (!drain(payload)) return false;
        err = "deepseek41: a state request this worker does not know";
        return true;
    }
    // (worker) After a restore: the session stands at `pos` of a sequence whose tokens only the master holds.
    void node_state_restored(int64_t pos) {
        whole_from_ = 0;
        hist_.resize((size_t) pos, 0);
        if (kv_valid_ < pos) kv_valid_ = pos;
        feat_n_ = 0;
        staged_ = false;
        in_prompt_ = false;
        last_drawn_.drawn = false;
        has_sampling_ = false;
        node_last_pick_ = -1;
        node_last_end_ = -1;
        node_last_full_ = false;
    }

private:
    // One conversation's window answered, as decode_batch_stage1 does it on a master: the picks where the request wants them.
    model::Result node_finish(const model::DecodeRequest& q) {
        std::string err;
        platform::NodeLink* link = m_.node_link(err);
        const int head = q.row_tokens ? q.n_tokens : 1;
        bool skipped = false;
        if (!link || node_recv_one(*link, q.n_tokens, head, h_next_, node_feat_, skipped, err) <= 0 || skipped)
            return {model::Status::Error, "deepseek41: " + (err.empty() ? std::string("the worker skipped a window") : err)};
        if (drafter_) {
            feat_pos0_ = q.pos;
            feat_n_ = q.n_tokens;
        }
        head_screened_ = false;
        head_screened_t_ = 0;
        set_card(clo_);
        if (q.row_tokens) std::copy(h_next_, h_next_ + head, q.row_tokens);
        if (q.next_token) *q.next_token = h_next_[head - 1];
        return {};
    }
    // The tokens that followed the most recent earlier copy of the context's end, when kChainMatch tokens or more of that
    // end stand there too (the longest such copy, the latest of the longest).
    static int chain_propose(const int32_t* ctx, int n, int32_t* out, int max_k) {
        constexpr int kLongest = 64;
        int best = 0, at = -1;
        for (int j = n - 2; j >= kChainMatch - 1 && best < kLongest; --j) {
            if (ctx[j] != ctx[n - 1]) continue;
            int L = 1;
            while (L < kLongest && j - L >= 0 && ctx[j - L] == ctx[n - 1 - L]) ++L;
            if (L > best) {
                best = L;
                at = j;
            }
        }
        if (best < kChainMatch) return 0;
        int k = 0;
        while (k < max_k && at + 1 + k < n) {
            out[k] = ctx[at + 1 + k];
            ++k;
        }
        return k;
    }
    bool chain_same_sampling(const kernels::SamplerParams* sp) const {
        if ((sp != nullptr) != chain_.has_sp) return false;
        if (!sp) return true;
        const kernels::SamplerParams& a = *sp;
        const kernels::SamplerParams& b = chain_.sp;
        return a.counter == b.counter && a.seed == b.seed && a.greedy == b.greedy && a.temperature == b.temperature && a.top_k == b.top_k &&
               a.top_p == b.top_p && a.min_p == b.min_p && a.min_keep == b.min_keep && a.tfs_z == b.tfs_z && a.typical_p == b.typical_p &&
               a.top_a == b.top_a && a.xtc_prob == b.xtc_prob && a.xtc_thresh == b.xtc_thresh && a.dyna_low == b.dyna_low &&
               a.dyna_high == b.dyna_high && a.smooth_factor == b.smooth_factor && a.penalty_last_n == b.penalty_last_n &&
               a.penalty_repeat == b.penalty_repeat && a.penalty_freq == b.penalty_freq && a.penalty_present == b.penalty_present &&
               a.think_temperature == b.think_temperature && a.draw_drafts == b.draw_drafts;
    }
    // After window `r` left for the worker: the window that would follow it, run on this node and sent chained, when `r`
    // repeats earlier text. hist_ holds the conversation up to `r`'s last row.
    bool node_chain_try(const model::DecodeRequest& r) {
        // (while this conversation is alone at work: a window run ahead leaves its answer on the link, which another
        // session's frames share, and another session's next use of the link drops it - model.hpp, node_enter)
        if (!chain_.on || !m_.node_alone(this) || chain_.pending || node_pipe_ != 0 || !r.row_tokens || r.n_tokens < kChainRows || r.logits ||
            (r.history != nullptr && r.history_len > 0) || !dump_dir_.empty())
            return false;
        const kernels::SamplerParams* sp = r.sampling;
        if (sp && (sp->think_temperature >= 0.0f || sp->row_offsets || sp->logit_bias || sp->allow_mask)) return false;
        const int n = (int) hist_.size();
        if ((int64_t) n != r.pos + r.n_tokens || r.pos + r.n_tokens + kMaxWindow > m_.context()) return false;
        if (chain_wait_ > 0) {
            --chain_wait_;
            return false;
        }
        int32_t out[kMaxWindow];
        const int k = chain_propose(hist_.data(), n, out, kMaxWindow);
        if (k < kChainRows) return false;
        chain_.T = k;
        chain_.pos = r.pos + r.n_tokens;
        std::copy(out, out + k, chain_.tok);
        chain_.has_sp = sp != nullptr;
        if (sp) {
            chain_.sp = *sp;
            chain_.sp.counter += (uint64_t) r.n_tokens;   // every row of `r` kept: its draws are spent
        }
        model::DecodeRequest b;
        b.tokens = chain_.tok;
        b.n_tokens = k;
        b.pos = chain_.pos;
        b.row_tokens = chain_.rows;
        b.sampling = sp ? &chain_.sp : nullptr;
        if (drafter_) {   // `r`'s target rows on this card, before the window run ahead writes its own there
            const size_t ff = (size_t) drafter_->feature_floats();
            mstash_new_.resize((size_t) r.n_tokens * ff);
            core::OnDevice here(cs_[0].dev);
            if (cudaMemcpyAsync(mstash_new_.data(), dfeat_on(0), mstash_new_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_on(0)) != cudaSuccess ||
                cudaStreamSynchronize(stream_on(0)) != cudaSuccess)
                return false;
        }
        if (!op_[0]->spec_save(stream_on(0))) return false;
        op_[0]->spec_hold(true);
        model::ModelSession* self = this;
        pipe_chain_ = true;
        const model::Result rb = decode_batch_stage0(&self, &b, 1);
        pipe_chain_ = false;
        if (!rb.ok()) {   // nothing left for the worker (or the link broke, which the next read reports)
            op_[0]->spec_restore(stream_on(0));
            op_[0]->spec_hold(false);
            hist_.resize((size_t) n);
            return false;
        }
        chain_.pending = true;
        m_.node_chain_own(this, [this] { node_chain_drop(); });
        ++chain_sent_;
        return true;
    }
    // The window run ahead is not the one asked for: its answer leaves the link, and this node's state is put back.
    void node_chain_drop() {
        if (!chain_.pending) return;
        chain_.pending = false;
        m_.node_chain_release(this);
        std::string e;
        bool sk = false;
        if (platform::NodeLink* link = m_.node_link(e)) node_recv_one(*link, chain_.T, chain_.T, chain_picks_, chain_feat_, sk, e);
        op_[0]->spec_restore(stream_on(0));
        op_[0]->spec_hold(false);
        chain_missed();
    }
    void chain_missed() {
        ++chain_dropped_;
        chain_miss_streak_ = std::min(chain_miss_streak_ + 1, 4);
        chain_wait_ = 1 << chain_miss_streak_;
    }
    // The server asks for window `r` while a window run ahead is out. True: `r` was that window (or its first rows, or its
    // rows up to where the model leaves the drafts) and `res` is its answer. False: it was dropped, `r` runs as asked.
    bool node_chain_take(const model::DecodeRequest& r, model::Result& res) {
        const int Tb = chain_.T;
        const int64_t pb = chain_.pos;
        int m = 0;
        if (r.row_tokens && r.pos == pb && !r.logits && !(r.history != nullptr && r.history_len > 0) && chain_same_sampling(r.sampling))
            while (m < std::min(r.n_tokens, Tb) && r.tokens[m] == chain_.tok[m]) ++m;
        if (m < 1) {
            node_chain_drop();
            return false;
        }
        chain_.pending = false;   // taken: every draft of the window before it was kept, so what it took as kept stands
        m_.node_chain_release(this);
        const int T = r.n_tokens;
        const bool whole = T <= m;
        hist_.resize((size_t) r.pos);
        hist_.insert(hist_.end(), r.tokens, r.tokens + T);
        kv_valid_ = (int64_t) hist_.size();
        in_prompt_ = false;
        // the window after it leaves before this one's answer is read: this node's stage runs while the worker's does
        const bool ahead = whole && node_chain_try(r);   // (its reserve handed the drafter the rows of the window before `r`)
        std::string err;
        bool skipped = false;
        platform::NodeLink* link = m_.node_link(err);
        if (!link || node_recv_one(*link, Tb, Tb, chain_picks_, chain_feat_, skipped, err) <= 0) {
            res = {model::Status::Error, "deepseek41: " + err};
            return true;
        }
        // usable when the worker ran it and the server's rows end inside the rows it ran, or the model leaves them there
        if (skipped || (!whole && chain_picks_[m - 1] == r.tokens[m])) {
            if (chain_.pending) node_chain_drop();
            else chain_missed();
            op_[0]->spec_hold(false);
            return false;
        }
        if (!chain_.pending) {
            op_[0]->spec_hold(false);
            if (!flush_features(r.pos, err)) {   // the window before's target rows, before this one's take their place
                res = {model::Status::Error, err};
                return true;
            }
        }
        node_feat_.swap(chain_feat_);
        if (drafter_) {
            feat_pos0_ = pb;
            feat_n_ = std::min(T, m);
        }
        if (ahead) {   // this node's rows of `r` were kept before the next window's took their place on the card
            mstash_.swap(mstash_new_);
            mstash_n_ = drafter_ ? T : 0;
        } else {
            mstash_n_ = 0;   // (they still stand on the card)
        }
        staged_ = false;
        head_screened_ = false;
        head_screened_t_ = 0;
        for (int i = 0; i < T; ++i) r.row_tokens[i] = i < m ? chain_picks_[i] : -1;
        if (r.next_token) *r.next_token = chain_picks_[std::min(T, m) - 1];
        ++chain_held_;
        chain_miss_streak_ = 0;
        res = {};
        return true;
    }
    // A window of drafts in two parts. Row 0's input is a kept token, so its row is kept whatever comes back: it leaves
    // first, as a window of its own, and the worker runs it while this node runs the drafts' rows (a second window, one
    // position on, held apart until the next window's start says how many of its rows stay). The worker runs the second
    // part only when its pick for row 0 is the first draft; otherwise none of those rows can be kept and it answers at
    // once. The picks and the drafter's target rows come back as one window's.
    model::Result node_pipe(const model::DecodeRequest& r) {
        model::ModelSession* self = this;
        const auto t0 = std::chrono::steady_clock::now();
        model::DecodeRequest a = r, b = r;
        a.n_tokens = 1;
        a.row_tokens = &pipe_pick_;
        a.next_token = nullptr;
        b.tokens = r.tokens + 1;
        b.n_tokens = r.n_tokens - 1;
        b.pos = r.pos + 1;
        b.row_tokens = r.row_tokens + 1;
        if (r.history != nullptr && r.history_len > 0) b.history = r.history + r.history_len;
        kernels::SamplerParams spb;
        if (r.sampling) {
            spb = *r.sampling;
            spb.counter += 1;   // row 0's draw is the first part's
            b.sampling = &spb;
        }
        if (const model::Result ra = decode_batch_stage0(&self, &a, 1); !ra.ok()) return ra;
        pipe_pending_ = true;
        pipe_chain_ = true;
        op_[0]->tentative(true);
        const model::Result rb = decode_batch_stage0(&self, &b, 1);
        op_[0]->tentative(false);
        pipe_chain_ = false;
        node_stage0_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!rb.ok()) {   // the first part's answer is on its way: read, so the link stays in step
            std::string e;
            bool sk = false;
            if (platform::NodeLink* link = m_.node_link(e)) node_recv_one(*link, 1, 1, &pipe_pick_, pipe_feat_, sk, e);
            pipe_pending_ = false;
            return rb;
        }
        const model::Result r1 = decode_batch_stage1(&self, &b, 1);
        if (!r1.ok()) return r1;
        r.row_tokens[0] = pipe_pick_;
        if (drafter_) {   // batch_take left the second part's place: the rows are the whole window's
            feat_pos0_ = r.pos;
            feat_n_ = r.n_tokens;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        node_pipe_ms_ += ms;
        if (pipe_skipped_last_) {
            ++node_pipe_skip_;
            node_pipe_skip_ms_ += ms;
        }
        if (pipe_conf_ >= 0.0f) {
            const int bk = std::clamp((int) (pipe_conf_ * 10.0f), 0, 9);
            ++pipe_cal_[bk][0];
            pipe_cal_[bk][1] += pipe_skipped_last_ ? 1 : 0;
        }
        return {};
    }
    model::Result node_decode(const model::DecodeRequest& r) {
        in_prompt_ = false;
        if (r.n_tokens < 1) return {model::Status::Error, "deepseek41: empty decode window"};
        if (r.logits) return {model::Status::NotImplemented, "deepseek41: a two-node run does not carry the logits yet"};
        m_.node_enter(this);
        if (chain_.pending) {   // a window run ahead: this request is it, or it is dropped
            model::Result res;
            if (r.row_tokens && r.n_tokens <= kMaxWindow) {
                if (node_chain_take(r, res)) return res;
            } else {
                node_chain_drop();
            }
        }
        if (r.row_tokens) {
            if (r.n_tokens > kMaxWindow) return {model::Status::Error, "deepseek41: the decode window is too long"};
            const kernels::SamplerParams* sp = r.sampling;
            const bool drawn = last_drawn_.drawn && r.drawn_drafts && sp && !sp->greedy && sp->temperature > 0.0f && sp->draw_drafts;
            if (node_pipe_ && r.n_tokens >= 2 && !drawn && !(sp && (sp->think_temperature >= 0.0f || sp->row_offsets))) {
                // The drafter's confidence in the first draft, when the window carries its drafts: sending the window in
                // two parts costs a second window's fixed time on both nodes and saves the drafts' rows on the worker
                // when the first draft is refused, so it pays when that is likely enough for the window's length.
                pipe_conf_ = last_drawn_.n > 0 && last_drawn_.token[0] == r.tokens[1] ? last_drawn_.conf[0] : -1.0f;
                static constexpr float kRefuse[kMaxWindow + 1] = {1.0f, 1.0f, 0.48f, 0.24f, 0.12f, 0.08f, 0.055f, 0.055f, 0.055f};
                if (node_pipe_ == 1 || (pipe_conf_ >= 0.0f && 1.0f - pipe_conf_ > kRefuse[r.n_tokens] * pipe_bias_)) return node_pipe(r);
            }
            const auto t0 = std::chrono::steady_clock::now();
            const model::Result a = node_window(r);
            if (r.n_tokens >= 2) {
                node_whole_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ++node_whole_n_;
            }
            return a;
        }
        for (int i = 0; i < r.n_tokens; ++i) {   // as decode_window: a token a step, the pick after the last
            model::DecodeRequest q = r;
            q.tokens = r.tokens + i;
            q.n_tokens = 1;
            q.pos = r.pos + i;
            if (i + 1 < r.n_tokens) q.next_token = nullptr;
            if (const model::Result a = node_window(q); !a.ok()) return a;
        }
        return {};
    }
    // ---- a two-node prompt read (node_frames.hpp)
    // The drafter's target layers the worker runs, in slot order.
    bool node_taps(int32_t& n_taps, int32_t* tap_layer, std::string& err) {
        n_taps = 0;
        std::fill(tap_layer, tap_layer + kNodeTaps, -1);
        if (!drafter_) return true;
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
            if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == head_) {
                if (n_taps == kNodeTaps) {
                    err = "deepseek41: more of the drafter's target layers on the worker than a frame names";
                    return false;
                }
                tap_layer[n_taps++] = feat_layers_[sl];
            }
        return true;
    }
    // (master) The worker opens its side of the read and says the most rows its chunks take.
    bool node_prompt_open(const model::PrefillRequest& r, std::string& err) {
        m_.node_enter(this);
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        NodePrompt h{};
        h.session = node_id_;
        h.n_tokens = r.n_tokens;
        h.total_tokens = r.total_tokens;
        h.more = r.more ? 1 : 0;
        h.between = r.between ? 1 : 0;
        h.pos = r.pos;
        h.rows_after = r.rows_after;
        if (!node_taps(h.n_taps, h.tap_layer, err)) return false;
        std::string le;
        platform::LinkFrame f;
        if (!link->send(kNodePrompt, &h, sizeof h, le) || !link->recv_head(f, le)) {
            err = "node link: " + le;
            return false;
        }
        if (f.type == kNodeError) {
            std::string why((size_t) f.bytes, ' ');
            if (f.bytes != 0 && !link->recv_body(why.data(), why.size(), le)) why = le;
            err = "worker: " + why;
            return false;
        }
        NodePromptReady ready{};
        if (f.type != kNodePromptReady || f.bytes != sizeof ready || !link->recv_body(&ready, sizeof ready, le) || ready.cap < 1) {
            err = "node link: not the worker's answer to a read" + (le.empty() ? std::string() : ": " + le);
            return false;
        }
        prefill_->set_node_link(link);
        prefill_->set_node_cap(ready.cap);
        return true;
    }
    // (master) The read's end: the worker closes its side as this node does.
    bool node_prompt_close(std::string& err) {
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        std::string le;
        platform::LinkFrame f;
        if (!link->send(kNodePromptEnd, nullptr, 0, le) || !link->recv_head(f, le)) {
            err = "node link: " + le;
            return false;
        }
        if (f.type == kNodePromptDone && f.bytes == 0) return true;
        std::string why((size_t) f.bytes, ' ');
        if (f.bytes != 0 && !link->recv_body(why.data(), why.size(), le)) why = le;
        err = f.type == kNodeError ? "worker: " + why : "node link: not the worker's answer to a read's end";
        return false;
    }

public:
    // (worker) A read the master opened: this node's side of it, through prefill_chunk as any read. False: the link is
    // out of step (or gone) and closes; an error the master was told leaves it open.
    bool node_prompt(platform::NodeLink& link, const NodePrompt& h, std::string& err) {
        const size_t n = (size_t) g_.n_embd;
        set_card(clo_);
        node_n_taps_ = std::clamp(h.n_taps, 0, kNodeTaps);
        std::copy_n(h.tap_layer, kNodeTaps, node_tap_);
        node_tap_rows_ = 0;
        std::string why;
        if (node_n_taps_ > 0 && node_pfeat_ == nullptr) {   // [tap][kDsparkWindow][n_embd] on this card, and its host copy
            core::OnDevice here(cs_[(size_t) head_].dev);
            void* d = nullptr;
            const size_t fb = (size_t) kNodeTaps * kDsparkWindow * n * sizeof(float);
            if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hpfeat_, fb, cudaHostAllocDefault) != cudaSuccess)
                why = "out of memory for the drafter's target rows";
            else
                node_pfeat_ = (float*) d;
        }
        model::Result res{model::Status::Error, why};
        node_ready_sent_ = false;
        node_pbroken_ = false;
        if (why.empty()) {
            model::PrefillRequest r;
            r.n_tokens = h.n_tokens;
            r.pos = h.pos;
            r.rows_after = h.rows_after;
            r.total_tokens = h.total_tokens;
            r.more = h.more != 0;
            r.between = h.between != 0;
            node_plink_ = &link;
            res = prefill_chunk(r);
            node_plink_ = nullptr;
        }
        std::string le;
        if (node_pbroken_) {
            err = res.message;
            return false;
        }
        if (res.ok()) {
            if (link.send(kNodePromptDone, nullptr, 0, le)) return true;
            err = "node link: " + le;
            return false;
        }
        basalt::log::warn("basalt node", "worker: a prompt read failed: %s", res.message.c_str());
        // before the ready frame the error answers the read's request; after it a chunk's answer carried it already
        if (!node_ready_sent_ && !link.send(kNodeError, res.message.data(), res.message.size(), le)) {
            err = "node link: " + le;
            return false;
        }
        return true;
    }

private:
    // The master's end of a window: after stage 0, its rows (the hand-off's staging) and what the head card needs.
    bool node_send(const model::BatchView& v, std::string& err) {
        if (v.n != 1) return node_send_batch(v, err);
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        const model::DecodeRequest& r = v.reqs[0];
        const size_t n = (size_t) g_.n_embd, T = (size_t) r.n_tokens;
        NodeWin h{};
        h.session = node_id_;
        h.T = r.n_tokens;
        h.head = v.head[0];
        h.want_rows = r.row_tokens ? 1 : 0;
        h.hist_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
        h.has_sampling = r.sampling ? 1 : 0;
        h.pos = r.pos;
        h.chain = pipe_chain_ ? 1 : 0;
        h.rprior = rp_win_;   // < 0: the worker's own --route-prior
        std::fill(std::begin(h.tap_layer), std::end(h.tap_layer), -1);
        if (drafter_)
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
                if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == head_) {
                    if (h.n_taps == kNodeTaps) {
                        err = "deepseek41: more of the drafter's target layers on the worker than a window frame names";
                        return false;
                    }
                    h.tap_layer[h.n_taps++] = feat_layers_[sl];
                }
        // the drafts this node's drafter drew for the window's rows, as prepare_draw pairs them on one machine
        DrawnPack drawn{};
        const kernels::SamplerParams* sp = r.sampling;
        if (r.drawn_drafts && r.row_tokens && r.n_tokens > 1 && sp != nullptr && !sp->greedy && sp->temperature > 0.0f && sp->draw_drafts &&
            last_drawn_.drawn && last_drawn_.pos == r.pos && last_drawn_.anchor == r.tokens[0]) {
            const int lim = std::min(r.n_tokens - 1, std::min(last_drawn_.n, kDsparkBlock));
            while (h.n_drawn < lim && last_drawn_.token[h.n_drawn] == r.tokens[1 + h.n_drawn]) ++h.n_drawn;
            for (int i = 0; i < h.n_drawn; ++i) {
                drawn.ids[i] = last_drawn_.token[i];
                std::memcpy(drawn.q_ids + (size_t) i * kDsparkQMax, last_drawn_.q_ids[i], (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(drawn.q_p + (size_t) i * kDsparkQMax, last_drawn_.q_p[i], (size_t) kDsparkQMax * sizeof(float));
            }
        }
        last_drawn_.drawn = false;   // single-use, as on one machine
        if (h.n_drawn > 0 && node_drawn_rows_ == 0)
            basalt::log::info("basalt node", "sampled windows: the drafter's drawn drafts go to the worker with their proposals");
        node_drawn_rows_ += (uint64_t) h.n_drawn;
        const platform::LinkPart parts[7] = {{&h, sizeof h},
                                             {r.tokens, T * sizeof(int32_t)},
                                             {r.sampling, r.sampling ? sizeof(kernels::SamplerParams) : 0},
                                             {r.history, T * (size_t) h.hist_len * sizeof(int32_t)},
                                             {h_handoff_, T * kHcMult * n * sizeof(float)},
                                             {h_coef_, T * kHcCoef * sizeof(float)},
                                             {&drawn, h.n_drawn > 0 ? sizeof drawn : 0}};
        node_t0_ = std::chrono::steady_clock::now();
        if (link->send_parts(kNodeWindow, parts, 7, err)) return true;
        err = "node link: " + err;
        return false;
    }
    struct DrawnPack;   // (below, with the sampler's state)
    // A conversation's header in a frame of several, and its drawn drafts (as node_send's for one).
    bool node_head(const model::DecodeRequest& r, int head, NodeWin& h, DrawnPack& drawn, std::string& err) {
        h = NodeWin{};
        h.session = node_id_;
        h.T = r.n_tokens;
        h.head = head;
        h.want_rows = r.row_tokens ? 1 : 0;
        h.hist_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
        h.has_sampling = r.sampling ? 1 : 0;
        h.pos = r.pos;
        h.rprior = rp_win_;   // < 0: the worker's own --route-prior
        std::fill(std::begin(h.tap_layer), std::end(h.tap_layer), -1);
        if (drafter_)
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
                if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == head_) {
                    if (h.n_taps == kNodeTaps) {
                        err = "deepseek41: more of the drafter's target layers on the worker than a window frame names";
                        return false;
                    }
                    h.tap_layer[h.n_taps++] = feat_layers_[sl];
                }
        const kernels::SamplerParams* sp = r.sampling;
        if (r.drawn_drafts && r.row_tokens && r.n_tokens > 1 && sp != nullptr && !sp->greedy && sp->temperature > 0.0f && sp->draw_drafts &&
            last_drawn_.drawn && last_drawn_.pos == r.pos && last_drawn_.anchor == r.tokens[0]) {
            const int lim = std::min(r.n_tokens - 1, std::min(last_drawn_.n, kDsparkBlock));
            while (h.n_drawn < lim && last_drawn_.token[h.n_drawn] == r.tokens[1 + h.n_drawn]) ++h.n_drawn;
            for (int i = 0; i < h.n_drawn; ++i) {
                drawn.ids[i] = last_drawn_.token[i];
                std::memcpy(drawn.q_ids + (size_t) i * kDsparkQMax, last_drawn_.q_ids[i], (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(drawn.q_p + (size_t) i * kDsparkQMax, last_drawn_.q_p[i], (size_t) kDsparkQMax * sizeof(float));
            }
        }
        last_drawn_.drawn = false;
        node_drawn_rows_ += (uint64_t) h.n_drawn;
        return true;
    }
    // Several conversations' windows, which stage 0 ran side by side: one frame, the hand-off of every row at its end.
    bool node_send_batch(const model::BatchView& v, std::string& err) {
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        const size_t n = (size_t) g_.n_embd, R = (size_t) v.w.rows;
        const NodeBatch hb{v.n, v.w.rows};
        std::vector<NodeWin> hs((size_t) v.n);
        std::vector<DrawnPack> dr((size_t) v.n);
        std::vector<platform::LinkPart> parts;
        parts.push_back({&hb, sizeof hb});
        for (int i = 0; i < v.n; ++i)
            if (!static_cast<Session*>(v.ss[i])->node_head(v.reqs[i], v.head[i], hs[(size_t) i], dr[(size_t) i], err)) return false;
        parts.push_back({hs.data(), hs.size() * sizeof(NodeWin)});
        for (int i = 0; i < v.n; ++i) {
            const model::DecodeRequest& r = v.reqs[i];
            const NodeWin& h = hs[(size_t) i];
            parts.push_back({r.tokens, (size_t) h.T * sizeof(int32_t)});
            if (h.has_sampling) parts.push_back({r.sampling, sizeof(kernels::SamplerParams)});
            if (h.hist_len > 0) parts.push_back({r.history, (size_t) h.T * (size_t) h.hist_len * sizeof(int32_t)});
            if (h.n_drawn > 0) parts.push_back({&dr[(size_t) i], sizeof(DrawnPack)});
        }
        parts.push_back({h_handoff_, R * kHcMult * n * sizeof(float)});
        parts.push_back({h_coef_, R * kHcCoef * sizeof(float)});
        node_t0_ = std::chrono::steady_clock::now();
        if (link->send_parts(kNodeBatch, parts.data(), parts.size(), err)) return true;
        err = "node link: " + err;
        return false;
    }
    // ... and their answer: each conversation's picks where its batch_draw hands them out, and its target rows.
    bool node_recv_batch(const model::BatchView& v, std::string& err) {
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        platform::LinkFrame f;
        if (!link->recv_head(f, err)) {
            err = "node link: " + err;
            return false;
        }
        if (f.type == kNodeError) {
            std::string why((size_t) f.bytes, ' ');
            if (f.bytes != 0 && !link->recv_body(why.data(), why.size(), err)) return false;
            err = "worker: " + why;
            return false;
        }
        const size_t n = (size_t) g_.n_embd, taps = drafter_ ? node_taps_held() : 0;
        size_t heads = 0, rows = 0;
        for (int i = 0; i < v.n; ++i) {
            heads += (size_t) v.head[i];
            rows += (size_t) v.reqs[i].n_tokens;
        }
        NodeWinReply rep{};
        if (f.type != kNodeBatchReply || f.bytes != sizeof rep + heads * sizeof(int32_t) + taps * rows * n * sizeof(float) ||
            !link->recv_body(&rep, sizeof rep, err) || (size_t) rep.head != heads) {
            err = "node link: a window answer of another shape";
            return false;
        }
        for (int i = 0; i < v.n; ++i)
            if (v.head[i] > 0 && !link->recv_body(static_cast<Session*>(v.ss[i])->h_next_, (size_t) v.head[i] * sizeof(int32_t), err)) {
                err = "node link: " + err;
                return false;
            }
        for (int i = 0; i < v.n; ++i) {
            std::vector<float>& feat = static_cast<Session*>(v.ss[i])->node_feat_;
            feat.resize(taps * (size_t) v.reqs[i].n_tokens * n);
            if (!feat.empty() && !link->recv_body(feat.data(), feat.size() * sizeof(float), err)) {
                err = "node link: " + err;
                return false;
            }
        }
        ++node_windows_;
        ++node_batches_;
        node_batch_convs_ += (uint64_t) v.n;
        node_worker_ms_ += rep.worker_ms;
        node_start_ms_ += rep.start_ms;
        node_prof_sum_[0] += rep.recv_ms;
        node_prof_sum_[1] += rep.layers_ms;
        node_prof_sum_[2] += rep.tail_ms;
        node_trip_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - node_t0_).count();
        node_rows_ += (uint64_t) rows;
        return true;
    }
    // One window's answer off the link: 1 its picks and target rows read (or `skipped`: a chained window the worker did not
    // run, its picks -1), 0 the worker refused the window (err; the link stays in step), -1 the link broke.
    int node_recv_one(platform::NodeLink& link, int T, int head, int32_t* picks, std::vector<float>& feat, bool& skipped, std::string& err) {
        platform::LinkFrame f;
        if (!link.recv_head(f, err)) {
            err = "node link: " + err;
            return -1;
        }
        if (f.type == kNodeError) {
            std::string why((size_t) f.bytes, ' ');
            if (f.bytes != 0 && !link.recv_body(why.data(), why.size(), err)) return -1;
            err = "worker: " + why;
            return 0;
        }
        NodeWinReply rep{};
        const size_t feat_floats = (drafter_ ? node_taps_held() : 0) * (size_t) T * (size_t) g_.n_embd;
        if (f.type != kNodeWindowReply || f.bytes < sizeof rep || !link.recv_body(&rep, sizeof rep, err) || rep.head != head) {
            err = "node link: a window answer of another shape";
            return -1;
        }
        skipped = rep.skipped != 0;
        const size_t on_link = skipped ? 0 : feat_floats;
        feat.assign(feat_floats, 0.0f);
        if (f.bytes != sizeof rep + (size_t) rep.head * sizeof(int32_t) + on_link * sizeof(float) ||
            (rep.head > 0 && !link.recv_body(picks, (size_t) rep.head * sizeof(int32_t), err)) ||
            (on_link > 0 && !link.recv_body(feat.data(), on_link * sizeof(float), err))) {
            err = "node link: a window answer of another shape";
            return -1;
        }
        ++node_windows_;
        node_worker_ms_ += rep.worker_ms;
        node_start_ms_ += rep.start_ms;
        node_prof_sum_[0] += rep.recv_ms;
        node_prof_sum_[1] += rep.layers_ms;
        node_prof_sum_[2] += rep.tail_ms;
        node_trip_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - node_t0_).count();
        if (!skipped) node_rows_ += (uint64_t) T;
        return 1;
    }
    // ... and its answer: the picks, where batch_draw hands them out. A window sent in two parts: the first part's answer
    // comes first, and the target rows of both stand as one window's.
    bool node_recv(const model::BatchView& v, std::string& err) {
        if (v.n != 1) return node_recv_batch(v, err);
        platform::NodeLink* link = m_.node_link(err);
        if (!link) return false;
        const model::DecodeRequest& r = v.reqs[0];
        const bool two = pipe_pending_;
        pipe_pending_ = false;
        int first = 1;
        std::string e1;
        bool skip1 = false, skipped = false;
        if (two && (first = node_recv_one(*link, 1, 1, &pipe_pick_, pipe_feat_, skip1, e1)) < 0) {
            err = e1;
            return false;
        }
        const int got = node_recv_one(*link, r.n_tokens, v.head[0], h_next_, node_feat_, skipped, err);
        if (got < 0) return false;
        if (first == 0) err = e1;
        if (first == 0 || got == 0) return false;
        if (two) {
            const size_t n = (size_t) g_.n_embd, taps = drafter_ ? node_taps_held() : 0, Tb = (size_t) r.n_tokens;
            pipe_merge_.resize(taps * (Tb + 1) * n);
            for (size_t k = 0; k < taps; ++k) {
                std::copy_n(pipe_feat_.data() + k * n, n, pipe_merge_.data() + k * (Tb + 1) * n);
                std::copy_n(node_feat_.data() + k * Tb * n, Tb * n, pipe_merge_.data() + (k * (Tb + 1) + 1) * n);
            }
            node_feat_.swap(pipe_merge_);
            ++node_pipe_n_;
            pipe_skipped_last_ = skipped;
        }
        return true;
    }

public:
    // The worker's end of a window, the frame's header read: the rest of it into this session's staging, then stage 1
    // (the head card's part of the window's start, its layers, the head, the draws). `picks` gets the head's rows.
    bool node_stage1(platform::NodeLink& link, const NodeWin& h, uint64_t bytes, std::vector<int32_t>& picks, std::vector<float>& feats,
                     std::string& err) {
        const auto wr0 = std::chrono::steady_clock::now();
        const size_t n = (size_t) g_.n_embd, T = (size_t) h.T;
        const size_t want = sizeof h + T * sizeof(int32_t) + (h.has_sampling ? sizeof(kernels::SamplerParams) : 0) +
                            T * (size_t) h.hist_len * sizeof(int32_t) + T * kHcMult * n * sizeof(float) + T * kHcCoef * sizeof(float) +
                            (h.n_drawn > 0 ? sizeof(DrawnPack) : 0);
        if (h.T < 1 || h.T > kMaxWindow || h.T > m_.batch_rows() || h.hist_len < 0 || h.hist_len > kHistoryCap || bytes != want ||
            h.n_drawn < 0 || h.n_drawn > kDsparkBlock || (h.n_drawn > 0 && h.n_drawn >= h.T)) {
            err = "a window of another shape than this worker's";
            return false;   // (the caller closes the link: the stream is out of step)
        }
        node_tok_.resize(T);
        node_hist_.resize(T * (size_t) h.hist_len);
        rp_win_ = std::isfinite(h.rprior) && h.rprior <= 16.0f ? h.rprior : -1.0f;   // the master's prior for the window
        end_kept_read();
        kernels::SamplerParams sp{};
        std::string le;
        if (!link.recv_body(node_tok_.data(), T * sizeof(int32_t), le) || (h.has_sampling && !link.recv_body(&sp, sizeof sp, le)) ||
            (!node_hist_.empty() && !link.recv_body(node_hist_.data(), node_hist_.size() * sizeof(int32_t), le)) ||
            !link.recv_body(h_handoff_, T * kHcMult * n * sizeof(float), le) || !link.recv_body(h_coef_, T * kHcCoef * sizeof(float), le)) {
            err = "node link: " + le;
            return false;
        }
        last_drawn_.drawn = false;
        if (h.n_drawn > 0) {   // the master's drawn drafts stand as this session's drafter's: prepare_draw pairs them with the rows
            DrawnPack dp{};
            if (!link.recv_body(&dp, sizeof dp, le)) {
                err = "node link: " + le;
                return false;
            }
            if (node_drawn_rows_ == 0)
                basalt::log::info("basalt node", "worker: sampled windows keep the master's drawn drafts by their proposals");
            node_drawn_rows_ += (uint64_t) h.n_drawn;
            last_drawn_.n = h.n_drawn;
            last_drawn_.drawn = true;
            last_drawn_.pos = h.pos;
            last_drawn_.anchor = node_tok_[0];
            for (int i = 0; i < h.n_drawn; ++i) {
                last_drawn_.token[i] = dp.ids[i];
                std::memcpy(last_drawn_.q_ids[i], dp.q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(last_drawn_.q_p[i], dp.q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
            }
        }
        const auto wr1 = std::chrono::steady_clock::now();
        if (h.chain != 0 && (h.pos != node_last_end_ || node_tok_[0] != node_last_pick_ || !node_last_full_)) {
            // the second part of a window whose first draft the pick before it refused: none of its rows can be kept
            node_skipped_ = true;
            node_prev_ran_ = false;   // (the head still holds the rows of the window before)
            picks.assign((size_t) std::max(h.head, 0), -1);
            feats.clear();
            node_last_start_ms_ = 0;
            node_prof_[0] = std::chrono::duration<float, std::milli>(wr1 - wr0).count();
            node_prof_[1] = node_prof_[2] = 0;
            return true;
        }
        node_skipped_ = false;
        // a window run ahead takes the head's rows: the ones of the window before it are set aside for a draw on them
        if (h.chain != 0) node_prev_stash(node_last_T_);
        else node_prev_ran_ = false;
        node_last_pick_ = -1;
        node_last_end_ = -1;
        node_last_full_ = false;
        struct Tentative {   // a chained window of one row is held apart like a longer one's rows
            LayerOps* op;
            ~Tentative() { op->tentative(false); }
        } tentative{op_[(size_t) head_].get()};
        tentative.op->tentative(h.chain != 0);
        if (std::FILE* tf = node_trace_file()) {
            std::fflush(tf);   // the window before, whole
            std::fprintf(tf, "W %lld %d", (long long) h.pos, h.T);
            for (int32_t t : node_tok_) std::fprintf(tf, " %d", (int) t);
            std::fputc('\n', tf);
        }
        const DsparkDraft duo_drawn = last_drawn_;   // (BASALT_DUO_TRACE) the master's drawn drafts, before the draw takes them
        // the thinking block's end, for think_accept: a closing tag among a window's tokens ends it until a window says
        // otherwise (another pass, without the setting) or the conversation goes back before it
        if (!(h.has_sampling && sp.think_accept > 0.0f)) {
            typ_closed_ = false;
            typ_closed_pos_ = -1;
        } else {
            if (typ_closed_pos_ >= 0) {   // a tag stood at that position in a window: kept when the text went past it
                typ_closed_ = h.pos > typ_closed_pos_;
                if (!typ_closed_) typ_closed_pos_ = -1;
            }
            if (!typ_closed_ && sp.think_close_id >= 0)
                for (int t = 0; t < h.T; ++t)
                    if (node_tok_[(size_t) t] == sp.think_close_id) {
                        typ_closed_pos_ = h.pos + t;
                        break;
                    }
        }
        sp.drafts = nullptr;   // device rows of the master's: not carried
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        sp.n_drawn = 0;
        sp.logit_bias = nullptr;
        node_n_taps_ = std::clamp(h.n_taps, 0, kNodeTaps);
        std::copy_n(h.tap_layer, kNodeTaps, node_tap_);
        if (node_n_taps_ > 0 && node_dfeat_ == nullptr) {   // [tap][row][n_embd] on this card, and its host copy
            core::OnDevice here(cs_[(size_t) head_].dev);
            void* d = nullptr;
            const size_t fb = (size_t) kNodeTaps * (size_t) node_tap_cap() * n * sizeof(float);
            if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hfeat_, fb, cudaHostAllocDefault) != cudaSuccess) {
                err = "out of memory for the drafter's target rows";
                return true;
            }
            node_dfeat_ = (float*) d;
        }
        int32_t rows[kMaxWindow] = {}, next = 0;
        model::DecodeRequest r;
        r.tokens = node_tok_.data();
        r.n_tokens = h.T;
        r.pos = h.pos;
        r.row_tokens = h.want_rows ? rows : nullptr;
        r.next_token = !h.want_rows && h.head > 0 ? &next : nullptr;
        r.sampling = h.has_sampling ? &sp : nullptr;
        r.history = node_hist_.empty() ? nullptr : node_hist_.data();
        r.history_len = h.hist_len;
        r.drawn_drafts = h.n_drawn > 0;
        err_.clear();
        in_prompt_ = false;
        const auto ws0 = std::chrono::steady_clock::now();
        // this card's part of a window's start (batch_prologue's, without card 0's rows): the history and the Engram reads
        if (!prefillp::may_resume(h.pos, (int64_t) hist_.size(), whole_from_)) { err = kSkippedRows; return true; }
        if (h.pos > 0 && (int64_t) hist_.size() < h.pos) { err = "positions must be consecutive from 0 (the session keeps one sequence)"; return true; }
        if (h.pos == 0) whole_from_ = 0;
        if (!batch_reserve_stage1(r, err)) return true;   // (an error for the master, the link stays in step)
        fused_ = true;
        staged_ = false;
        hist_.resize((size_t) h.pos);
        hist_.insert(hist_.end(), node_tok_.begin(), node_tok_.end());
        kv_valid_ = (int64_t) hist_.size();
        if (!m_.pack().engram.layers.empty()) {
            engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, true);
            engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, false);
        }
        node_last_start_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - ws0).count();
        model::BatchWindow w;
        if (!w.build(&r, 1, batch_rows(), batch_context(), err)) return true;
        model::BatchSession* self = this;
        const int head = h.head;
        const cudaStream_t st1 = batch_stream_stage1();
        const model::BatchView v1{w, &self, &r, &head, 1, st1};
        const auto wl0 = std::chrono::steady_clock::now();
        if (!batch_forward_stage1(v1, err)) {
            cudaStreamSynchronize(st1);
            batch_end(std::nullopt);
            if (err.empty()) err = "deepseek41: stage 1 failed";
            return true;
        }
        const auto wl1 = std::chrono::steady_clock::now();
        batch_take(v1, 0);
        std::vector<float> duo_rows;   // (BASALT_DUO_TRACE) the head rows' logits, before the draw
        if (duo_trace_file() != nullptr && head > 0) {
            duo_rows.resize((size_t) head * (size_t) g_.n_vocab);
            cudaMemcpyAsync(duo_rows.data(), logits_, duo_rows.size() * sizeof(float), cudaMemcpyDeviceToHost, st1);
        }
        const int32_t* p = head > 0 ? batch_draw(v1, 0, err) : nullptr;
        if (node_n_taps_ > 0)   // the taps' rows, behind the window on its stream
            cudaMemcpyAsync(node_hfeat_, node_dfeat_, (size_t) node_n_taps_ * (size_t) node_tap_cap() * n * sizeof(float), cudaMemcpyDeviceToHost, st1);
        const cudaError_t synced = cudaStreamSynchronize(st1);
        if (!batch_end(synced) || synced != cudaSuccess || (head > 0 && p == nullptr)) {
            if (err.empty()) err = "deepseek41: the worker's window failed";
            return true;
        }
        const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<float, std::milli>(b - a).count();
        };
        node_prof_[0] = ms(wr0, wr1);
        node_prof_[1] = ms(wl0, wl1);
        node_prof_[2] = ms(wl1, std::chrono::steady_clock::now());
        if (typ_n_ > 0 && head == h.T) {   // (the trial) a draft the row did not draw is kept when the model gives it the chance asked
            ++typ_windows_;
            for (int t = 0; t < typ_n_; ++t) {
                ++typ_rows_;
                if (p[t] == node_tok_[(size_t) t + 1]) continue;
                // the closing tag is never kept by its chance: where the thinking ends is the model's own draw
                if (!(h_typ_p_[t] >= typ_p_) || (typical_ <= 0.0f && node_tok_[(size_t) t + 1] == sp.think_close_id)) break;
                h_next_[t] = node_tok_[(size_t) t + 1];
                ++typ_forced_;
                typ_nll_ += -std::log(std::max((double) h_typ_p_[t], 1e-9));
            }
            if (typ_windows_ % 250 == 0)
                basalt::log::info("basalt node", "typical: %llu windows, %llu draft rows looked at, %llu kept by the chance alone (their -log p summed: %.1f)",
                                  (unsigned long long) typ_windows_, (unsigned long long) typ_rows_, (unsigned long long) typ_forced_, typ_nll_);
        }
        typ_n_ = 0;
        picks.assign(p, p + head);
        if (std::FILE* df = duo_trace_file(); df != nullptr && head > 0) {
            DuoWinRec wr{};
            wr.pos = h.pos;
            wr.T = h.T;
            wr.head = head;
            wr.n_drawn = duo_drawn.drawn && h.n_drawn > 0 ? std::min(duo_drawn.n, kDsparkBlock) : 0;
            wr.greedy = !h.has_sampling || sp.greedy ? 1 : 0;
            wr.top_k = sp.top_k;
            wr.chain = h.chain;
            wr.temperature = sp.temperature;
            wr.top_p = sp.top_p;
            wr.min_p = sp.min_p;
            wr.think_temperature = sp.think_temperature;
            wr.seed = sp.seed;
            wr.counter = sp.counter;
            std::fputc('T', df);
            std::fwrite(&wr, sizeof wr, 1, df);
            std::fwrite(node_tok_.data(), sizeof(int32_t), (size_t) h.T, df);
            std::fwrite(p, sizeof(int32_t), (size_t) head, df);
            if (wr.n_drawn > 0) {
                std::fwrite(duo_drawn.token, sizeof(int32_t), kDsparkBlock, df);
                std::fwrite(duo_drawn.q_ids, sizeof(int32_t), (size_t) kDsparkBlock * kDsparkQMax, df);
                std::fwrite(duo_drawn.q_p, sizeof(float), (size_t) kDsparkBlock * kDsparkQMax, df);
            }
            for (int i = 0; i < head; ++i) {
                DuoTop top;
                duo_top(duo_rows.data() + (size_t) i * (size_t) g_.n_vocab, g_.n_vocab, top);
                std::fwrite(&top, sizeof top, 1, df);
            }
            std::fflush(df);
        }
        if (head > 0) {
            node_last_pick_ = p[head - 1];
            node_last_end_ = h.pos + h.T;
            node_last_T_ = h.T;
            node_last_full_ = head == h.T;   // a chained window after this one runs only when every draft here was kept
            for (int i = 0; node_last_full_ && i + 1 < h.T; ++i) node_last_full_ = p[i] == node_tok_[(size_t) i + 1];
        }
        feats.clear();   // [tap][row][n_embd], the rows of this window only
        for (int k = 0; k < node_n_taps_; ++k)
            feats.insert(feats.end(), node_hfeat_ + (size_t) k * (size_t) node_tap_cap() * n, node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + T) * n);
        return true;
    }
    // (worker) One conversation's parts of a frame of several, into this session: its tokens, sampling, histories and the
    // master's drawn drafts. False when the link broke.
    bool node_read_parts(platform::NodeLink& link, const NodeWin& h, std::string& le) {
        const size_t T = (size_t) h.T;
        node_tok_.resize(T);
        node_hist_.resize(T * (size_t) h.hist_len);
        node_sp_ = kernels::SamplerParams{};
        if (!link.recv_body(node_tok_.data(), T * sizeof(int32_t), le) || (h.has_sampling && !link.recv_body(&node_sp_, sizeof node_sp_, le)) ||
            (!node_hist_.empty() && !link.recv_body(node_hist_.data(), node_hist_.size() * sizeof(int32_t), le)))
            return false;
        node_sp_.drafts = nullptr;   // device rows of the master's: not carried
        node_sp_.q_ids = nullptr;
        node_sp_.q_p = nullptr;
        node_sp_.q_n = 0;
        node_sp_.n_drawn = 0;
        node_sp_.logit_bias = nullptr;
        last_drawn_.drawn = false;
        if (h.n_drawn > 0) {
            DrawnPack dp{};
            if (!link.recv_body(&dp, sizeof dp, le)) return false;
            last_drawn_.n = h.n_drawn;
            last_drawn_.drawn = true;
            last_drawn_.pos = h.pos;
            last_drawn_.anchor = node_tok_[0];
            for (int i = 0; i < h.n_drawn; ++i) {
                last_drawn_.token[i] = dp.ids[i];
                std::memcpy(last_drawn_.q_ids[i], dp.q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(last_drawn_.q_p[i], dp.q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
            }
        }
        return true;
    }
    // (worker) This conversation's side of a window's start, as node_stage1's for one: its request, the history, the Engram
    // reads, the head card's staging. False with `err` when the window is refused.
    bool node_begin(const NodeWin& h, model::DecodeRequest& r, int32_t* next, std::string& err) {
        rp_win_ = std::isfinite(h.rprior) && h.rprior <= 16.0f ? h.rprior : -1.0f;   // the master's prior for the window
        end_kept_read();
        r = model::DecodeRequest{};
        r.tokens = node_tok_.data();
        r.n_tokens = h.T;
        r.pos = h.pos;
        r.row_tokens = h.want_rows ? node_rows_out_ : nullptr;
        r.next_token = !h.want_rows && h.head > 0 ? next : nullptr;
        r.sampling = h.has_sampling ? &node_sp_ : nullptr;
        r.history = node_hist_.empty() ? nullptr : node_hist_.data();
        r.history_len = h.hist_len;
        r.drawn_drafts = h.n_drawn > 0;
        err_.clear();
        in_prompt_ = false;
        node_skipped_ = false;
        node_last_pick_ = -1;
        node_last_end_ = -1;
        node_last_full_ = false;
        if (!prefillp::may_resume(h.pos, (int64_t) hist_.size(), whole_from_)) { err = kSkippedRows; return false; }
        if (h.pos > 0 && (int64_t) hist_.size() < h.pos) { err = "positions must be consecutive from 0 (the session keeps one sequence)"; return false; }
        if (h.pos == 0) whole_from_ = 0;
        if (!batch_reserve_stage1(r, err)) {
            if (err.empty()) err = "deepseek41: stage 1 could not start";
            return false;
        }
        fused_ = true;
        staged_ = false;
        hist_.resize((size_t) h.pos);
        hist_.insert(hist_.end(), node_tok_.begin(), node_tok_.end());
        kv_valid_ = (int64_t) hist_.size();
        if (!m_.pack().engram.layers.empty()) {
            engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, true);
            engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, false);
        }
        return true;
    }
    // (worker) A frame of several conversations, its headers read: called on the first one's session, which leads the batch
    // window as it does on one machine. `ss` are the conversations' sessions in the frame's order. False when the link is
    // out of step; true with `err` set when the window is refused (the frame was read whole).
    bool node_stage1_batch(platform::NodeLink& link, const NodeBatch& hb, const std::vector<NodeWin>& hs, uint64_t bytes,
                           const std::vector<Session*>& ss, std::vector<int32_t>& picks, std::vector<float>& feats, std::string& err) {
        const auto wr0 = std::chrono::steady_clock::now();
        const size_t n = (size_t) g_.n_embd, N = hs.size();
        size_t want = sizeof hb + N * sizeof(NodeWin), rows = 0;
        bool shape = hb.rows >= 1 && hb.rows <= m_.batch_rows();
        for (const NodeWin& h : hs) {
            shape = shape && h.T >= 1 && h.T <= kMaxWindow && h.hist_len >= 0 && h.hist_len <= kHistoryCap && h.chain == 0 && h.head >= 0 &&
                    h.head <= h.T && h.n_drawn >= 0 && h.n_drawn <= kDsparkBlock && (h.n_drawn == 0 || h.n_drawn < h.T);
            if (!shape) break;
            want += (size_t) h.T * sizeof(int32_t) + (h.has_sampling ? sizeof(kernels::SamplerParams) : 0) +
                    (size_t) h.T * (size_t) h.hist_len * sizeof(int32_t) + (h.n_drawn > 0 ? sizeof(DrawnPack) : 0);
            rows += (size_t) h.T;
        }
        want += rows * kHcMult * n * sizeof(float) + rows * kHcCoef * sizeof(float);
        if (!shape || rows != (size_t) hb.rows || bytes != want) {
            err = "a window of several conversations of another shape than this worker's";
            return false;
        }
        std::string le;
        for (size_t i = 0; i < N; ++i)
            if (!ss[i]->node_read_parts(link, hs[i], le)) {
                err = "node link: " + le;
                return false;
            }
        if (!link.recv_body(h_handoff_, rows * kHcMult * n * sizeof(float), le) || !link.recv_body(h_coef_, rows * kHcCoef * sizeof(float), le)) {
            err = "node link: " + le;
            return false;
        }
        const auto wr1 = std::chrono::steady_clock::now();
        node_n_taps_ = std::clamp(hs[0].n_taps, 0, kNodeTaps);
        std::copy_n(hs[0].tap_layer, kNodeTaps, node_tap_);
        if (node_n_taps_ > 0 && node_dfeat_ == nullptr) {
            core::OnDevice here(cs_[(size_t) head_].dev);
            void* d = nullptr;
            const size_t fb = (size_t) kNodeTaps * (size_t) node_tap_cap() * n * sizeof(float);
            if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hfeat_, fb, cudaHostAllocDefault) != cudaSuccess) {
                err = "out of memory for the drafter's target rows";
                return true;
            }
            node_dfeat_ = (float*) d;
        }
        const auto ws0 = std::chrono::steady_clock::now();
        std::vector<model::DecodeRequest> reqs(N);
        std::vector<int32_t> nexts(N, 0);
        std::vector<int> heads(N);
        std::vector<model::BatchSession*> bs(N);
        for (size_t i = 0; i < N; ++i) {
            if (!ss[i]->node_begin(hs[i], reqs[i], &nexts[i], err)) return true;
            heads[i] = hs[i].head;
            bs[i] = ss[i];
        }
        for (size_t i = 1; i < N; ++i)
            if (cudaStreamSynchronize(ss[i]->batch_stream_stage1()) != cudaSuccess) {
                err = "deepseek41: a conversation's stage-1 stream failed";
                return true;
            }
        node_last_start_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - ws0).count();
        model::BatchWindow w;
        if (!w.build(reqs.data(), (int) N, batch_rows(), batch_context(), err)) return true;
        const cudaStream_t st1 = batch_stream_stage1();
        const model::BatchView v1{w, bs.data(), reqs.data(), heads.data(), (int) N, st1};
        const auto wl0 = std::chrono::steady_clock::now();
        if (!batch_forward_stage1(v1, err)) {
            cudaStreamSynchronize(st1);
            batch_end(std::nullopt);
            if (err.empty()) err = "deepseek41: stage 1 failed";
            return true;
        }
        const auto wl1 = std::chrono::steady_clock::now();
        std::vector<const int32_t*> p(N, nullptr);
        for (size_t i = 0; i < N; ++i) {
            ss[i]->batch_take(v1, (int) i);
            if (heads[i] > 0 && (p[i] = ss[i]->batch_draw(v1, (int) i, err)) == nullptr) {
                cudaStreamSynchronize(st1);
                batch_end(std::nullopt);
                if (err.empty()) err = "deepseek41: the worker's draws failed";
                return true;
            }
        }
        if (node_n_taps_ > 0)
            cudaMemcpyAsync(node_hfeat_, node_dfeat_, (size_t) node_n_taps_ * (size_t) node_tap_cap() * n * sizeof(float), cudaMemcpyDeviceToHost, st1);
        const cudaError_t synced = cudaStreamSynchronize(st1);
        if (!batch_end(synced) || synced != cudaSuccess) {
            if (err.empty()) err = "deepseek41: the worker's window failed";
            return true;
        }
        const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<float, std::milli>(b - a).count();
        };
        node_prof_[0] = ms(wr0, wr1);
        node_prof_[1] = ms(wl0, wl1);
        node_prof_[2] = ms(wl1, std::chrono::steady_clock::now());
        picks.clear();
        feats.clear();
        for (size_t i = 0; i < N; ++i) {
            picks.insert(picks.end(), p[i], p[i] + heads[i]);
            if (heads[i] > 0) {
                ss[i]->node_last_pick_ = p[i][heads[i] - 1];
                ss[i]->node_last_end_ = hs[i].pos + hs[i].T;
            }
        }
        for (size_t i = 0; i < N; ++i) {   // each conversation's target rows, [tap][row][n_embd]
            const size_t r0 = (size_t) w.segs[i].row0, T = (size_t) hs[i].T;
            for (int k = 0; k < node_n_taps_; ++k)
                feats.insert(feats.end(), node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + r0) * n,
                             node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + r0 + T) * n);
        }
        return true;
    }
    float node_start_ms() const { return node_last_start_ms_; }
    bool node_skipped() const { return node_skipped_; }
    const float* node_prof() const { return node_prof_; }
    int node_tap_cap() const { return std::max(kMaxWindow, m_.batch_rows()); }   // rows a tap holds: a batch window's
    size_t node_taps_held() const {
        size_t t = 0;
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) t += feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == head_;
        return t;
    }

public:
private:
    // The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
    // the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
    // which it gives back before the next prompt allocates them again.
    // The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
    // the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
    bool make_prefill_fit(int tokens, std::string& err) {
        // one session at a time keeps a short read's workspaces (the tier plans for one set): the holder's go first
        void*& holder = m_.short_prompt_holder();
        if (holder && holder != this) static_cast<Session*>(holder)->release_prompt_for_other();
        const prefillp::Dims d = m_.prompt_dims();
        // what every card holds is what the chunk gets: a split sizes to the tighter card
        uint64_t free_b = ~0ull, total_b = 0;
        std::string why;
        for (int c = clo_; c < chi_; ++c) {
            uint64_t f = 0;
            if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
                err = "deepseek41: cannot read the free device memory: " + why;
                return false;
            }
            free_b = std::min(free_b, f);
        }
        // the reserve stays free through the read: the chunk halves to fit above it
        std::string te;
        uint64_t floor_b = 0;
        for (int c = clo_; c < chi_; ++c)
            if (const core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) floor_b = std::max(floor_b, tier->free_floor());
        const bool beside = short_prompt_;
        const uint64_t margin = std::max(beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
        // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
        // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
        // reads it without lending the VRAM expert tier
        int plan_t = beside ? prefillp::kShortChunk : tokens;   // the token count the standing plan was made for
        // BASALT_PROMPT_CHUNK=N: no chunk larger than N (a measurement: what a larger chunk is worth)
        static const int chunk_most = [] {
            const char* e = std::getenv("BASALT_PROMPT_CHUNK");
            const int v = e ? std::atoi(e) : 0;
            return v >= prefillp::kMinChunk ? std::min(v, prefillp::kMaxChunk) : prefillp::kMaxChunk;
        }();
        prefillp::Fit fit = prefillp::plan_chunk(d, free_b, margin, plan_t, chunk_most);
        if (beside && !fit.chunk && tokens < plan_t) {
            plan_t = tokens;
            fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
        }
        if (!fit.chunk) {
            err = "deepseek41: " + fit.error;
            return false;
        }
        for (int cap = fit.chunk; cap >= prefillp::kMinChunk; cap /= 2) {
            std::string e;
            LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
            void* sts[2] = {stream_on(0), stream_on(head_)};
            PrefillNode pn;
            if (node_) {
                pn.role = node_;
                pn.session = node_id_;
                pn.link = node_ == 1 ? m_.node_link(e) : node_plink_;
                pn.answered = [this](int T, int64_t pos0, int rows, const std::vector<float>& feats, std::string& ferr) {
                    // (master) the worker ran the chunk: its drafter target rows of the chunk's last rows, as a chunk hands them
                    if (!drafter_ || rows <= 0) return true;
                    node_feat_ = feats;
                    staged_ = false;
                    feat_pos0_ = pos0 + T - rows;
                    feat_n_ = rows;
                    tap_rows_ = 0;
                    return flush_features(pos0 + T, ferr);
                };
                pn.answer = [this](int, int64_t, int& rows, std::vector<float>& feats, std::string& ferr) {
                    // (worker) the rows the taps took from the chunk, [tap][rows][n_embd]
                    rows = node_tap_rows_;
                    node_tap_rows_ = 0;
                    feats.clear();
                    if (rows <= 0 || node_n_taps_ <= 0 || node_pfeat_ == nullptr) {
                        rows = 0;
                        return true;
                    }
                    const size_t n = (size_t) g_.n_embd, per = (size_t) kDsparkWindow * n;
                    core::OnDevice here(cs_[(size_t) head_].dev);
                    if (cudaMemcpyAsync(node_hpfeat_, node_pfeat_, (size_t) node_n_taps_ * per * sizeof(float), cudaMemcpyDeviceToHost, stream_on(head_)) != cudaSuccess ||
                        cudaStreamSynchronize(stream_on(head_)) != cudaSuccess) {
                        ferr = "deepseek41: cannot read the drafter's target rows";
                        return false;
                    }
                    for (int k = 0; k < node_n_taps_; ++k)
                        feats.insert(feats.end(), node_hpfeat_ + (size_t) k * per, node_hpfeat_ + (size_t) k * per + (size_t) rows * n);
                    return true;
                };
            }
            prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, e, pn) : make_prefill(m_, *op_[0], stream_on(0), cap, e);
            const uint64_t after = prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap) + margin;
            bool fits = prefill_ != nullptr;
            for (int c = clo_; fits && c < chi_; ++c) {
                uint64_t f = 0;
                std::string w;
                fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
            }
            if (fits) {
                cudaGetLastError();   // a larger size that did not fit left its error behind
                if (short_prompt_) holder = this;
                if (tokens >= prefillp::kGridChunk)
                    basalt::log::info("basalt deepseek41", "prompt of %d tokens: chunks of %d (%llu MiB free on the tightest card)", tokens, cap,
                                      (unsigned long long) (free_b >> 20));
                return true;
            }
            prefill_.reset();
            if (!e.empty()) err = e;
        }
        if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
        return false;
    }

    // --route-prior-tools / --route-prior-answer (adapter.cpp): the marks a reply's phases start at, from the pack's vocabulary
    void route_phases_init() {
        const char* ea = std::getenv("BASALT_ROUTE_PRIOR_ANSWER");
        const char* et = std::getenv("BASALT_ROUTE_PRIOR_TOOLS");
        if (!(ea && *ea) && !(et && *et)) return;
        std::vector<uint8_t> vj;
        std::string e;
        if (!m_.pack().file.read("tokenizer/vocab.json", vj, e)) {
            basalt::log::warn("basalt deepseek41", "--route-prior-tools/-answer off: the pack's vocabulary cannot be read (%s)", e.c_str());
            return;
        }
        rph_ = routeph::read_config(std::string_view((const char*) vj.data(), vj.size()), g_.n_vocab, ea, et);
        static bool told = false;
        if (!rph_.on()) {
            if (!told) basalt::log::warn("basalt deepseek41", "--route-prior-tools/-answer off: the vocabulary has no </think> or DSML marker");
            told = true;
            return;
        }
        if (!told)
            basalt::log::info("basalt deepseek41", "route-prior by phase: answer %g, tool calls %g (marks %d %d %d; < 0: --route-prior's)",
                              (double) rph_.answer, (double) rph_.tools, rph_.think_open, rph_.think_close, rph_.dsml);
        told = true;
    }
    // The window at `pos` (its first token `anchor`): where this conversation's reply stands, and the prior its rows take
    void route_phase_at(int64_t pos, int32_t anchor) {
        if (!rph_.on()) return;
        rp_track_.at_window(rph_, hist_.data(), (int64_t) hist_.size(), pos, anchor);
        rp_win_ = rp_track_.prior(rph_);
    }
    // A read between other conversations' windows keeps the VRAM tier (BASALT_BETWEEN_TIER=lend: lent whole, as before):
    // it borrows the room a chunk of `chunk` tokens needs from the tier's copies (ExpertTier::lend), and its workspaces
    // stay until its last chunk, so the windows between its chunks find the tier as they left it. Lending the whole tier
    // for each chunk made those windows run on an empty tier (2.8 tokens/s beside a 108K-token read on two Olares Ones).
    bool borrow_for_between(int chunk) {
        const prefillp::Dims d = m_.prompt_dims();
        const uint64_t need = prefillp::chunk_bytes(d, chunk, chunk) + prefillp::kMargin;
        std::string te;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* tc = op_[(size_t) c]->expert_tier(te);
            if (!tc || !tc->partial_lend() || !tc->lend(need)) return false;
        }
        std::string e2;
        if (!make_prefill_fit(chunk, e2)) return false;
        between_kept_ = true;
        m_.short_prompt_holder() = this;   // another session's read takes them back first (release_prompt_for_other)
        static bool told = false;
        if (!told)
            basalt::log::info("basalt deepseek41", "a read between other conversations' windows keeps the VRAM tier: %llu MiB of its copies lent, chunks of %d",
                              (unsigned long long) (need >> 20), chunk);
        told = true;
        return true;
    }
    // Another session needs the prompt workspaces: this one's go, a short read's or a read's kept between windows.
    void release_prompt_for_other() {
        if (between_kept_) {
            close_prompt_path(/*reset_prompt=*/false);
            return;
        }
        release_short_prompt();
    }
    // This conversation decodes again: a read kept open between windows ended without its last chunk (it gave way).
    void end_kept_read() {
        if (between_kept_) close_prompt_path(/*reset_prompt=*/false);
    }

    // Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
    void lend_tiers() {
        std::string te;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) t->lend_all();
        }
    }
    bool ensure_positions(int64_t positions, std::string& err) {
        for (int c = clo_; c < chi_; ++c)
            if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
        return true;
    }

    // A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
    // nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
    // for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
    model::Result prompt_failed(const std::string& err, model::Status status = model::Status::Error) {
        in_prompt_ = false;
        reopen_plan_ = 0;
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        short_prompt_ = false;
        if (between_kept_ && m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        between_kept_ = false;
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            if (!t) continue;
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow();
        }
        return {status, err};
    }
    // The caches' positions or the prompt workspaces found no room: refused, as kv_back refuses a short pool.
    model::Result prompt_no_room(const std::string& err) { return prompt_failed(err, model::Status::Refused); }
    model::Result positions_failed(const std::string& err) {
        for (int c = clo_; c < chi_; ++c)
            if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
        return prompt_failed(err);
    }

    // A short read whose workspaces do not fit beside the tier borrows only the room they need from each card's copies
    // (ExpertTier::lend, the arena in segments): the other copies keep their experts, the read uses them in place of
    // copying every expert over the bus, and the windows after it find them still there. Lending the whole tier made a
    // 300-token turn of an agent read 1.84 s instead of 1.17 on two Olares Ones, the answer after it 78 tokens/s instead
    // of 106. True when the workspaces were made.
    bool borrow_for_short_read(int tokens) {
        const prefillp::Dims d = m_.prompt_dims();
        const uint64_t need = prefillp::chunk_bytes(d, prefillp::kShortChunk, prefillp::kShortChunk) + prefillp::kShortMargin;
        std::string te;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* tc = op_[(size_t) c]->expert_tier(te);
            if (!tc || !tc->partial_lend() || !tc->lend(need)) return false;
        }
        std::string e2;
        if (!make_prefill_fit(tokens, e2)) return false;
        static const bool log_on = [] { const char* e = std::getenv("BASALT_STQ_PROF"); return e && e[0] == '1'; }();
        if (log_on) basalt::log::info("basalt stq", "a short read borrowed %llu MiB of the tier's copies", (unsigned long long) (need >> 20));
        return true;
    }

    void open_prompt_path(int n_tokens) {
        std::string e;
        // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
        core::ExpertTier* t = ops_->expert_tier(e);
        if (!t || prefill_) return;
        short_prompt_ = n_tokens <= prefillp::kShortPrompt;   // its workspaces fit beside the copies
        // A short read's workspaces fit beside the copies the tier planned, not beside the extra slots it took since the
        // last read: those go back first, a short read too. (Without it a short read after a long one found 0.4 GiB free
        // of the 1.2 its workspaces need, lent the whole tier and copied every expert over the bus.)
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->shrink();
        }
    }
    void settle_tier() {
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
        }
    }
    // A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
    // again (core::ExpertTier::forget_use; the slots keep their experts).
    void forget_tier_use() {
        std::string e;
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
        }
    }
    void release_short_prompt() {
        if (m_.short_prompt_holder() == this && !between_kept_) m_.short_prompt_holder() = nullptr;
        if (!short_prompt_) return;
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        short_prompt_ = false;
    }
    // A short read's workspaces stay for the next one: the tier planned for them.
    void close_prompt_path(bool reset_prompt = true) {
        if (reset_prompt) in_prompt_ = false;
        if (between_kept_) {
            between_kept_ = false;
            if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        }
        std::string e;
        core::ExpertTier* t = ops_->expert_tier(e);
        if (!t) return;
        if (short_prompt_) {
            if (prefill_) prefill_->close_split_shares();
            return;
        }
        for (int c = clo_; c < chi_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
            if (!tc) continue;
            if (!tc->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            tc->grow();
        }
    }

    // A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
    // taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
    // the card whose layer tapped, where the resolver stands for that card's rows).
    void tap_features() {
        if (node_ == 2) {   // a two-node worker: the master's drafter target layers it runs, the chunk's last rows of each
            prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
                if (node_pfeat_ == nullptr || T <= 0) return;
                const size_t n = (size_t) g_.n_embd;
                for (int k = 0; k < node_n_taps_; ++k) {
                    if (node_tap_[k] != il) continue;
                    node_tap_rows_ = std::min(T, kDsparkWindow);
                    dspark_hc_mean(x + (size_t) (T - node_tap_rows_) * kHcMult * n, node_tap_rows_, (int) n,
                                   node_pfeat_ + (size_t) k * kDsparkWindow * n, (int) n, st);
                }
            };
            prefill_->chunk_done = nullptr;
            return;
        }
        if (!drafter_) return;
        prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
            const int card = m_.card_of(il);
            if (il == feat_first_on_[(size_t) card] && card == drafter_card_) drafter_->after_staging(st);
            const int slot = drafter_->feature_slot(il);
            if (slot < 0) return;
            tap_rows_ = std::min(T, kDsparkWindow);
            const size_t n = (size_t) g_.n_embd;
            dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                           dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
        };
        prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
            staged_ = false;
            feat_pos0_ = pos0 + T - tap_rows_;
            feat_n_ = tap_rows_;
            tap_rows_ = 0;
            return flush_features(pos0 + T, err);
        };
    }

    // The features of the last rows before `upto` (the accepted ones) go to the drafter: on a single card holding the
    // drafter, project directly from device memory without a host roundtrip; otherwise read each card's slots to host.
    bool flush_features(int64_t upto, std::string& err) {
        if (!drafter_ || !feat_n_) return true;
        const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
        feat_n_ = 0;
        const int stashed = mstash_n_;   // (this window's rows of this node, when a window run ahead has overwritten the card's)
        mstash_n_ = 0;
        if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
            staged_ = false;
            if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
            if (!err.empty()) return false;
        }
        if (!q) return true;
        if (!split_ && drafter_->device() == cs_[0].dev) {
            return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_, stream_, err);
        }
        const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
        if (!split_) {
            if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                    cudaSuccess ||
                core::window_sync::host_sync(stream_) != cudaSuccess) {
                err = "deepseek41: cannot read the drafter's features";
                return false;
            }
            return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
        }
        for (int c = clo_; c < chi_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            const float* src = dfeat_on(c);
            const cudaStream_t st = stream_on(c);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
                if (stashed > 0) {   // a window run ahead has written the card's rows since: the copy kept of this window's
                    for (int r = 0; r < q && r < stashed; ++r)
                        std::copy_n(mstash_.data() + (size_t) r * ff + sl * n, n, h_dfeat_ + (size_t) r * ff + sl * n);
                    continue;
                }
                for (int r = 0; r < q; ++r)
                    if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                        n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                        err = "deepseek41: cannot read the drafter's features";
                        return false;
                    }
            }
            if (core::window_sync::host_sync(st) != cudaSuccess) {
                err = "deepseek41: cannot read the drafter's features";
                return false;
            }
        }
        if (node_ == 1) {   // a two-node run: the head card's target rows came back with the window's picks ([tap][row][n_embd])
            size_t k = 0;
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != head_) continue;
                const size_t rows_held = node_feat_.size() / n / std::max<size_t>(1, node_taps_held());
                for (int r = 0; r < q && (size_t) r < rows_held; ++r)
                    std::copy_n(node_feat_.data() + (k * rows_held + (size_t) r) * n, n, h_dfeat_ + (size_t) r * ff + sl * n);
                ++k;
            }
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { err = "out of device memory for a logit bias"; return false; }
            allocs_.push_back(v);
            dev = (float*) v;
        }
        // on the sampling stream, so the draw that reads it is ordered after the upload
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the logit bias upload failed"; return false; }
        return true;
    }

    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
        ToCard hc(*this, head_);   // the mask rides the head card's stream into its draw
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { err = "out of device memory for a grammar mask"; return false; }
            allocs_.push_back(v);
            dev = (uint32_t*) v;
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the grammar mask upload failed"; return false; }
        return true;
    }

    // How the next pick is drawn: the shared sampler when the request samples, biases or penalizes, else the argmax.
    bool prepare_draw(const model::DecodeRequest& r, std::string& err) {
        history_len_ = 0;
        draw_kernel_ = false;
        if (r.sampling != nullptr) {
            sampling_ = *r.sampling;
        } else {
            sampling_ = kernels::SamplerParams{};
            sampling_.greedy = true;
        }
        has_sampling_ = true;
        sampling_.n_drawn = 0;
        sampling_.drafts = nullptr;
        sampling_.q_ids = nullptr;
        sampling_.q_p = nullptr;
        sampling_.q_n = 0;
        sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;
        const int src_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
        history_len_ = std::min(src_len, kHistoryCap);
        draw_kernel_ = !sampling_.greedy || bias_on_ || history_len_ > 0;
        ToCard hc(*this, head_);   // the sampler, its wide workspace and the penalties stand with the head card
        const bool narrow = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
        if (!sampling_.greedy && !narrow && !kernels::sampler_wide_reserve(g_.n_vocab, stream_)) {
            err = "out of device memory for the sampler";
            return false;
        }
        int drawn_n = 0;
        const bool have_drawn = last_drawn_.drawn && r.tokens != nullptr && last_drawn_.pos == r.pos &&
                                last_drawn_.anchor == r.tokens[0];
        last_drawn_.drawn = false;   // single-use: never pair an older proposal with a later window
        if (r.drawn_drafts && r.row_tokens && r.n_tokens > 1 && !sampling_.greedy &&
            sampling_.temperature > 0.0f && sampling_.draw_drafts && have_drawn) {
            const int lim = std::min(r.n_tokens - 1, std::min(last_drawn_.n, kDsparkBlock));
            while (drawn_n < lim && last_drawn_.token[drawn_n] == r.tokens[1 + drawn_n]) ++drawn_n;
        }
        if (drawn_n > 0) {
            if (h_drawn_ == nullptr) {
                if (cudaHostAlloc((void**) &h_drawn_, sizeof(DrawnPack), cudaHostAllocPortable) != cudaSuccess) {
                    err = "out of pinned host memory for drawn drafts";
                    return false;
                }
                std::memset(h_drawn_, 0, sizeof(DrawnPack));
            }
            if (d_drawn_ == nullptr) {
                void* v = nullptr;
                if (cudaMalloc(&v, sizeof(DrawnPack)) != cudaSuccess) {
                    err = "out of device memory for drawn drafts";
                    return false;
                }
                allocs_.push_back(v);
                d_drawn_ = static_cast<DrawnPack*>(v);
            }
            for (int i = 0; i < drawn_n; ++i) {
                h_drawn_->ids[i] = last_drawn_.token[i];
                std::memcpy(h_drawn_->q_ids + (size_t) i * kDsparkQMax, last_drawn_.q_ids[i],
                            (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(h_drawn_->q_p + (size_t) i * kDsparkQMax, last_drawn_.q_p[i],
                            (size_t) kDsparkQMax * sizeof(float));
            }
            sampling_.drafts = d_drawn_->ids;
            sampling_.q_ids = d_drawn_->q_ids;
            sampling_.q_p = d_drawn_->q_p;
            sampling_.q_n = kDsparkQMax;
            sampling_.n_drawn = drawn_n;
        }
        if (history_len_ > 0) {
            const int n_rows = r.row_tokens ? r.n_tokens : 1;
            const int first_row = r.row_tokens ? 0 : std::max(0, r.n_tokens - 1);
            if (n_rows < 1 || n_rows > kMaxWindow) {
                err = "deepseek41: penalty history rows out of range";
                return false;
            }
            if (d_hist_ == nullptr) {
                void* v = nullptr;
                if (cudaMalloc(&v, (size_t) kHistoryCap * kMaxWindow * sizeof(int32_t)) != cudaSuccess) {
                    err = "out of device memory for the penalties";
                    return false;
                }
                allocs_.push_back(v);
                d_hist_ = (int32_t*) v;
            }
            const int32_t* src = r.history + (size_t) first_row * (size_t) src_len + (size_t) (src_len - history_len_);
            const size_t row_bytes = (size_t) history_len_ * sizeof(int32_t);
            const cudaError_t ce =
                src_len == history_len_
                    ? cudaMemcpyAsync(d_hist_, src, (size_t) n_rows * row_bytes, cudaMemcpyHostToDevice, stream_)
                    : cudaMemcpy2DAsync(d_hist_, row_bytes, src, (size_t) src_len * sizeof(int32_t), row_bytes,
                                        (size_t) n_rows, cudaMemcpyHostToDevice, stream_);
            if (ce != cudaSuccess) {
                err = "the penalty history upload failed";
                return false;
            }
        }
        return true;
    }

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }

    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }

    // dev -> file `<dir>/<name>.<layer>.<pos>.bin` for the parity comparison
    void dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes) {
        if (dump_dir_.empty()) return;
        std::vector<char> h(bytes);
        cudaStreamSynchronize(stream_);
        basalt::core::device_copy(h.data(), dev, bytes, cudaMemcpyDefault);   // device or mapped host memory
        const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." + std::to_string(pos) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data(), 1, bytes, f);
            std::fclose(f);
        }
    }




    bool engram_at(int il) const {
        for (int l : m_.pack().engram.layers)
            if (l == il) return true;
        return false;
    }
    // The Engram projection of layer `il` runs behind the previous layer's head (graphs only); not behind layer 0's,
    // which starts right after the rows were asked for, and never across a split cut where layer il - 1 ran on card 0
    // and its tail was already flushed before hand-off.
    bool engram_ahead(int il) const { return fused_ && il > 1 && !(split_ && il == xcut_) && engram_at(il); }

    // The n_gram - 1 tokens before position `pos`, oldest first; hist_ holds every position below it.
    void engram_prev(int64_t pos, int32_t* prev) const {
        const int np = m_.pack().engram.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos - np + j;
            prev[j] = q >= 0 ? hist_[(size_t) q] : 0;
        }
    }

    // Asks for the rows of the `n` tokens at window rows from.. (positions pos..) with read `slot` (0: row 0, from
    // prepare_row0; 1: the window's others) on the first Engram layer (`first`), whose rows are read soonest, or on the
    // others.
    void engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first) {
        const EngramInfo& en = m_.pack().engram;
        const size_t cols = (size_t) en.hash.n_cols();
        int32_t prev[8] = {0};
        engram_prev(pos, prev);
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if ((k == efirst_) != first) continue;
            ngram::PleReader::Ticket& t = eread_[k][(size_t) slot];
            finish_read(t);   // a failed window's read lands before its rows are asked for again
            engram_hash(en.hash, (int) k, tokens, n, pos, pos == 0 ? nullptr : prev, eids_.data());
            std::copy(eids_.begin(), eids_.begin() + (ptrdiff_t) (cols * n), erows_.begin());
            t = m_.engram_reader().issue(erows_.data(), cols * n, eraw_[k].data() + (size_t) from * cols * en.row_bytes);
        }
    }

    // A read whose rows no window takes ends before eraw_ is filled again.
    void finish_read(ngram::PleReader::Ticket& t) {
        if (!t.id) return;
        std::string e;
        m_.engram_reader().collect(t, e);
        t = {};
    }

    // Layer k's Engram rows of the window's `T` rows: both reads landed, dequantized into the mapped rows.
    bool engram_rows_of(size_t k, int T, std::string& err) {
        const EngramInfo& en = m_.pack().engram;
        for (ngram::PleReader::Ticket& t : eread_[k]) {
            if (t.id && !m_.engram_reader().collect(t, err)) return false;
            t = {};
        }
        for (int r = 0; r < en.hash.n_cols() * T; ++r)
            engram_row_f32(en.type, en.row_values, eraw_[k].data() + (size_t) r * en.row_bytes, erow_h_[k] + (size_t) r * 256);
        return true;
    }
    // Their projection by layer il's Engram matrix into `ekv`: the mapped rows `erow` and its scratch `q8`, all on the
    // card current (in a batch, resolved from the session that owns this layer's rows).
    bool engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv) {
        const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
        if (!kvw) return false;
        const int n_cols = m_.pack().engram.hash.n_cols();
        dense_f32(*kvw, erow, q8, ekv, n_cols * 256, (int) (5 * g_.n_embd), T, s);
        return true;
    }

    // Row 0 of the window after the drafts is `token` at `pos`: its embedding and its Engram reads are made while the
    // drafter runs, for the window that starts there (take_row0).
    void prepare_row0(int32_t token, int64_t pos) {
        drop_row0();
        if ((int64_t) hist_.size() < pos) return;
        const size_t n = (size_t) g_.n_embd;
        std::string e;
        if (!m_.embedding_row(token, h_emb4_, e)) return;   // the window reads it again and reports why
        for (int s = 1; s < kHcMult; ++s) std::copy(h_emb4_, h_emb4_ + n, h_emb4_ + (size_t) s * n);
        if (!m_.pack().engram.layers.empty()) {
            engram_issue(&token, 1, pos, 0, 0, true);
            engram_issue(&token, 1, pos, 0, 0, false);
        }
        engram_prev(pos, row0_prev_);
        row0_token_ = token;
        row0_pos_ = pos;
        row0_ = true;
    }

    // Whether prepare_row0 made row 0 of a window of `token` at `pos`: the same token after the same n-gram tokens.
    bool take_row0(int32_t token, int64_t pos) {
        const int np = m_.pack().engram.hash.n_gram - 1;
        int32_t prev[8] = {0};
        engram_prev(pos, prev);
        if (row0_ && token == row0_token_ && pos == row0_pos_ && std::equal(prev, prev + np, row0_prev_)) {
            row0_ = false;
            return true;
        }
        drop_row0();
        return false;
    }
    void drop_row0() {
        row0_ = false;
        for (auto& reads : eread_) finish_read(reads[0]);
    }

    // The layer's work up to the router and the expert inputs' copy to the host, optionally behind the previous
    // layer's tail. Everything here is capturable: positions are read from device memory.
    bool enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T = 1) {
        const size_t n = (size_t) g_.n_embd;
        if (with_prev_tail && !enqueue_tail(il - 1, pos, st, T)) return false;
        if (with_prev_tail && engram_ahead(il)) {
            const std::vector<int>& el = m_.pack().engram.layers;
            for (size_t k = 0; k < el.size(); ++k) {
                if (el[k] != il) continue;
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
            }
        }
        if (drafter_) {
            const int slot = drafter_->feature_slot(il);
            if (slot >= 0) dspark_hc_mean(x_, T, (int) n, dfeat_ + (size_t) slot * n, drafter_->feature_floats(), st);
        }
        const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
        float* coef_f = coef_f_[il & 1];
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        if (lossy_) {   // a decode window with the lossy routing flags: the experts the GPUs hold
            ra.held = lossy_->held_tabs(il - m_.tier_lo((int) m_.card_of(il)));   // the card's tier knows its layers from 0
            ra.prior = lossy_->route_prior();
            // with the phases on, always the device row (the head graphs keep what they were captured with)
            ra.prior_rows = rph_.on() ? lossy_->prior_rows() : nullptr;
        }

        // each sublayer's mixes run beside its collapse: only its expansion reads them (captured after the collapse, so a
        // graph launch starts the collapse's branch first)
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
        if (pre_prev) {
            hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
        } else {
            // the collapse of layer 0 is stream 0 of each row (kernels: a graph's copy nodes start late)
            for (int t = 0; t < T; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
            rms_norm(cur_, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, normed_, st);
        }
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
        hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), T, hca,
                 hc_ws_, coef_a_, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
        dump("hc_attn_pre", il, pos, cur_, n * sizeof(float));
        if (T == 1 ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
                   : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
            return false;
        dump("attn_out", il, pos, attn_out_, n * sizeof(float));
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
        hc_post(attn_out_, x_, coef_a_, kHcCoef, T, (int) n, x2_, st);
        dump("hc_attn_post", il, pos, x2_, 4 * n * sizeof(float));

        // FFN sublayer (the collapse uses the attention sublayer's pre-mix: single-pass mHC); its mixes are read by the
        // next layer, so they join at the end of the head
        DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
        hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), T, hca,
                 hc_ws_, coef_f, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
        hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
        dump("hc_ffn_pre", il, pos, cur_, n * sizeof(float));
        // the routed experts' rows go out beside the router; the ids follow both
        DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
        DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
        ops_->stage_rows(T, normed_, row_st_);
        DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
        router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), T, ra, rlogits_, ids_, rw_, st);
        if (lossy_ && lossy_->route_tail_skip() > 0)
            kernels::route_tail_skip(ids_, rw_, ra.held, T * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                     lossy_->route_counts(), st);
        dump("ffn_moe_logits", il, pos, rlogits_, (size_t) g_.n_expert * sizeof(float));
        dump("ffn_moe_topk", il, pos, ids_, (size_t) g_.n_used * sizeof(int32_t));
        dump("ffn_moe_weights_scaled", il, pos, rw_, (size_t) g_.n_used * sizeof(float));
        DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
        ops_->stage_ids(T, ids_, st);
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
        // it needs no routing: it runs while the host finds the routed experts' places
        if (!fused_) return true;
        return T == 1 ? ops_->shared_expert(il, normed_, sh_out_, st, err_) : ops_->shared_expert_window(il, T, normed_, sh_out_, st, err_);
    }

    // Shared expert and its sum with the routed result (unless the head and the experts' call already did both), expansion into
    // the next layer's input.
    bool enqueue_tail(int il, int64_t pos, void* st, int T = 1) {
        const size_t n = (size_t) g_.n_embd;
        dump("ffn_moe_out", il, pos, moe_out_, n * sizeof(float));
        if (!fused_) {
            if (!ops_->shared_expert(il, normed_, sh_out_, st, err_)) return false;
            dump("ffn_shexp", il, pos, sh_out_, n * sizeof(float));
            add(moe_out_, sh_out_, ffn_sum_, (int) n, st);
        }
        hc_post(ffn_sum_, x2_, coef_f_[il & 1], kHcCoef, T, (int) n, x_, st);
        dump("l_out", il, pos, x_, 4 * n * sizeof(float));
        return true;
    }

    // Captures `body` once into a graph and launches it; later calls launch the instance.
    template <class F>
    bool run_graph(cudaGraphExec_t& exec, F&& body) {
        if (!exec) {
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess)
                return fail("cannot begin a graph capture");
            const bool ok = body();
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
            if (!ok || ce != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                return ok ? fail(std::string("graph capture: ") + cudaGetErrorString(ce)) : false;
            }
            const cudaError_t ci = cudaGraphInstantiateWithFlags(&exec, g, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(g);
            if (ci != cudaSuccess) return fail(std::string("graph instantiate: ") + cudaGetErrorString(ci));
        }
        DS_CUDA(core::window_sync::timed_graph_launch(exec, stream_));
        return true;
    }

    int graph_row(int T) const { return T - 1; }

    bool run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T = 1) {
        const size_t lossy = lossy_ ? (size_t) g_.n_layers * 2 * kMaxWindow : 0;
        return run_graph(head_g_[lossy + (((size_t) graph_row(T) * g_.n_layers) + il) * 2 + (with_prev_tail ? 1 : 0)],
                         [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T); });
    }
    bool run_tail(int il, int64_t pos, int T = 1) {
        return run_graph(tail_g_[(size_t) graph_row(T) * g_.n_layers + il], [&]() { return enqueue_tail(il, pos, stream_, T); });
    }

    // Feeds a short prompt or tail through decode windows without lending the VRAM expert tier.
    // Uses kMaxWindow-sized windows when CUDA graphs are available; falls back to 1 token when dumping or without graphs.
    bool step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                            const std::function<bool()>& stop, std::string& err) {
        if (node_ == 1) return node_window_tokens(tokens, n, pos, progress, stop, err);   // (two nodes: through the worker)
        const bool can_win = dump_dir_.empty() && op_[0] && op_[0]->graph_capable() &&
                             (!split_ || (op_[(size_t) head_] && op_[(size_t) head_]->graph_capable()));
        const int wmax = can_win ? kMaxWindow : 1;
        for (int i = 0; i < n;) {
            const int w = std::min(wmax, n - i);
            if (!step(tokens + i, w, pos + i, false, nullptr, nullptr, err)) return false;
            i += w;
            if (progress) progress(i);
            if (stop && stop()) break;
        }
        return true;
    }

    bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
        err_.clear();
        bool ok = flush_features(pos, err_) && step_impl(tokens, T, pos, want_out, next, logits_out);
        if (ok && drafter_) {
            feat_pos0_ = pos;
            feat_n_ = T;
        }
        if (!ok) err = err_.empty() ? "deepseek41: step failed" : err_;
        return ok;
    }

    // Rows of a window past `pos` were not accepted: the compressor state keeps only the ones before it. A later position
    // than `pos` drops out of the n-gram history.
    void sync_rewind(int64_t pos) {
        if (chain_.pending) node_chain_drop();
        last_drawn_.drawn = false;
        if (pos == 0) {
            whole_from_ = 0;
            kv_valid_ = 0;
            has_sampling_ = false;
        }
        if (prefill_ && (pos == 0 || (int64_t) hist_.size() > pos)) prefill_->cancel_ahead();
        for (int c = clo_; c < chi_; ++c) {   // the window bookkeeping runs on the card whose caches it commits
            ToCard there(*this, c);
            if (!op_[(size_t) c]) continue;
            op_[(size_t) c]->commit_window(pos, stream_);
            if (pos == 0) op_[(size_t) c]->trim_positions();
        }
        if (pos == 0 && drafter_) drafter_->reset(dwin_);
        if (pos > 0 && (int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    }



    // A window's start before its layers, as step_impl's: the history, the positions staged, the rows' embeddings in the four
    // streams (h_emb4_; row 0's may have been made while the drafter ran) and their Engram reads.
    bool batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only) {
        const size_t n = (size_t) g_.n_embd;
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
        if (pos > 0 && (int64_t) hist_.size() < pos)
            return fail("positions must be consecutive from 0 (the session keeps one sequence)");
        const int c_end = card0_only ? 1 : chi_;
        if (pos == 0) {
            whole_from_ = 0;
            for (int c = 0; c < c_end; ++c) op_[(size_t) c]->reset();
            if (drafter_) drafter_->reset(dwin_);
        }
        {
            // the driver waits for the batch stream only, the head card's: with a split the first card's staged rows
            // and the last window's queued compressions must be read on that card's stream here instead
            std::string se;
            for (int c = 0; c < c_end; ++c) {
                if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
                if (split_ && core::window_sync::host_sync(stream_on(c)) != cudaSuccess) return fail("the staged rows did not land");
            }
        }
        fused_ = true;
        staged_ = false;
        const int from = take_row0(tokens[0], pos) ? 1 : 0;
        for (int t = from; t < T; ++t) {
            float* row = h_emb4_ + (size_t) t * kHcMult * n;
            std::string e;
            if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
            for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
        }
        hist_.resize((size_t) pos);
        hist_.insert(hist_.end(), tokens, tokens + T);
        kv_valid_ = (int64_t) hist_.size();
        route_phase_at(pos, tokens[0]);
        if (!m_.pack().engram.layers.empty() && from < T) {
            engram_issue(tokens + from, T - from, pos + from, from, 1, true);
            engram_issue(tokens + from, T - from, pos + from, from, 1, false);
        }
        return true;
    }

    // Runs layers [il_lo, il_hi) of a batch window on the card that owns them. When `allow_cross_stage` is true
    // (serial batch_layers), handles the mid-cut hand-off and cross-card drafter staging inline; when false
    // (2-stage split pipeline), stage 0 and stage 1 run on separate threads without touching the other card.
    bool batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        void* st = stream_;
        const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
        const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
        const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
        const EngramInfo& en = m_.pack().engram;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        std::string err;
        if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router on this card's stream
        // each conversation's rows route with its own prior when one names it (--route-prior-tools / -answer, or the
        // master's frame on a worker); else every row takes the tier's, as before
        bool rows_prior = false;
        if (lossy_) {
            for (int i = 0; i < v.n; ++i) rows_prior |= seg(i)->rp_win_ >= 0.0f;
            if (rows_prior) {
                rp_rows_.resize((size_t) R);
                for (int i = 0; i < v.n; ++i)
                    std::fill_n(rp_rows_.begin() + (long) row0(i), rows(i), seg(i)->rp_win_ >= 0.0f ? seg(i)->rp_win_ : lossy_->route_prior());
                rows_prior = lossy_->publish_priors(rp_rows_.data(), R, stream_) != nullptr;
            }
        }
        const int32_t* wpos[2] = {nullptr, nullptr};
        const bool lp = lprof_ && node_ != 0 && v.n == 1;
        if (lp) {
            lprof_collect();
            lp_R_ = R;
            lp_layers_ = il_hi - il_lo;
        }
        for (int il = il_lo; il < il_hi; ++il) {
            if (lp) lprof_mark(il - il_lo, 0);
            const bool expand = il > 0 && !(split_ && il == xcut_);   // the previous layer's expansion into x_, on its own card
            if (allow_cross_stage && split_ && il == xcut_) {   // card 0's part ends here: its last expansion lands on card 0, then the rows cross
                hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, st);
                if (!hand_off_rows(R)) return false;
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));   // the last staging has read the head's rows
                set_card(head_);
                st = stream_;
                if (lossy_) lossy_->publish_held(stream_);
                if (lossy_ && rows_prior) rows_prior = lossy_->publish_priors(rp_rows_.data(), R, stream_) != nullptr;
                if (drafter_ && drafter_card_ == head_)
                    for (int i = 0; i < v.n; ++i)
                        if (!carry_feature_slots(*seg(i), rows(i), 0, head_)) return false;
            }
            const size_t card = m_.card_of(il);   // the follower sessions' rows on the card that runs this layer
            if (expand) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                EngramArgs ea;
                ea.n_embd = (int) n;
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                    if (!s->engram_project_of(il, rows(i), st, s->erow_d_on(k, (int) card), s->eq8_on(k, (int) card),
                                             s->ekv_on(k, (int) card)))
                        return fail("layer " + std::to_string(il) + " has no Engram tensors");
                    engram_apply(s->ekv_on(k, (int) card), (const float*) gw->ptr, nullptr, rows(i), ea, x_ + row0(i) * kHcMult * n, st);
                }
            }
            if (drafter_) {
                // the batch's first taps on this card's rows wait for the last staging to have read them, and for the
                // last window's taps to have crossed the cut
                if (il == feat_first_on_[(size_t) card]) {
                    if (card == (size_t) drafter_card_) drafter_->after_staging(stream_);
                    else if (split_ && allow_cross_stage) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
                }
                if (const int slot = drafter_->feature_slot(il); slot >= 0)
                    for (int i = 0; i < v.n; ++i)
                        dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on((int) card) + (size_t) slot * n, drafter_->feature_floats(), st);
            }
            if (node_ == 1 && il == node_early_ && v.n == 1 && R <= kMaxWindow && node_early_open()) {
                // a two-node master: the rows as they stand here, for the worker's guess of its experts
                for (int i = 0; i < v.n; ++i)
                    dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, pred_x_ + row0(i) * n, (int) n, st);
                DS_CUDA(cudaMemcpyAsync(pred_hx_, pred_x_, (size_t) R * n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                DS_CUDA(cudaEventRecord(pred_ev_, stream_));
            }
            if (node_ == 2 && il == xcut_ && pred_mode_ == 1 && R <= kMaxWindow && node_pred_open()) {
                // a two-node worker guessing from the hand-off itself (a measure: no lead over the window)
                for (int i = 0; i < v.n; ++i)
                    dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, pred_x_ + row0(i) * n, (int) n, st);
                if (!node_predict(R, stream_)) return fail("the worker's guess of its experts failed");
            }
            const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
            float* coef_f = coef_f_[il & 1];
            DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
            if (pre_prev) {
                hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
            } else {
                for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
                rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
            }
            if (lp) lprof_mark(il - il_lo, 1);
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
            hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), R, hca, hc_ws_,
                     coef_a_, mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
            if (!wpos[card]) {   // the rows' positions on this card, once a window
                int32_t p[kMaxRows];
                for (int i = 0; i < v.n; ++i)
                    for (int t = 0; t < rows(i); ++t) p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t);
                wpos[card] = op_[card]->window_positions(p, R, st);
            }
            {
                LayerOps* segs[kMaxRows];
                int r0[kMaxRows], nr[kMaxRows];
                for (int i = 0; i < v.n; ++i) {
                    segs[i] = seg(i)->op_[card].get();
                    r0[i] = (int) row0(i);
                    nr[i] = rows(i);
                }
                if (!op_[card]->attention_rows(il, v.n, segs, r0, nr, R, wpos[card], normed_, attn_out_, st, err_)) return false;
            }
            if (lp) lprof_mark(il - il_lo, 2);
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
            hc_post(attn_out_, x_, coef_a_, kHcCoef, R, (int) n, x2_, st);
            if (lp) lprof_mark(il - il_lo, 3);
            DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
            hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), R, hca, hc_ws_, coef_f,
                     mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
            hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
            DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
            DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
            ops_->stage_rows(R, normed_, row_st_);
            DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
            if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
                ra.held = lossy_->held_tabs(il - m_.tier_lo((int) m_.card_of(il)));   // the card's tier knows its layers from 0
                ra.prior = lossy_->route_prior();
                ra.prior_rows = rows_prior ? lossy_->prior_rows() : nullptr;
            }
            router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
            if (lossy_ && lossy_->route_tail_skip() > 0)
                kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                         lossy_->route_counts(), st);
            DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
            ops_->stage_ids(R, ids_, st);
            if (lp) lprof_mark(il - il_lo, 4);
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
            if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
            if (lp) lprof_mark(il - il_lo, 5);
            if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(v.reqs[0].pos, R);
            if (drafter_ && il == feat_last_) {
                // every target row is in the sessions' feature rows: the drafter stages one session's beside the window (it
                // holds one staging); the others' go in when they next draft (inject), as a window that could not stage
                Session* s = seg(v.n - 1);
                // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the last
                // staging that still reads the drafter's rows. In split-pipeline mode card 1 never touches card 0's
                // drafter; flush_features() injects every session's taps cleanly on card 0 during draft_batch().
                const bool crossed = allow_cross_stage && split_ && drafter_card_ == 0 && card == 1;
                if (crossed) {
                    drafter_->after_staging(stream_on(drafter_card_));
                    if (!carry_feature_slots(*s, rows(v.n - 1), 1, 0)) return false;
                }
                if (card == (size_t) drafter_card_ || crossed) {
                    ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                    std::string se;
                    DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
                    s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1), s->dfeat_on(drafter_card_), s->feat_ev_on(drafter_card_), se);
                    if (!se.empty()) return fail(se);
                }
            }
            if (node_ == 2 && node_dfeat_ != nullptr)   // a two-node worker: the drafter's target rows it runs, for the master
                for (int k = 0; k < node_n_taps_; ++k)
                    if (node_tap_[k] == il)
                        for (int i = 0; i < v.n; ++i)
                            dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n,
                                           node_dfeat_ + ((size_t) k * (size_t) node_tap_cap() + row0(i)) * n, (int) n, st);
            if (!ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_)) return false;
            if (lp) {
                lprof_mark(il - il_lo, 6);
                if (il + 1 == il_hi) lp_pending_ = true;
            }
            if (node_ == 1 && il == node_early_ && v.n == 1 && R <= kMaxWindow && pred_hx_ != nullptr) {
                DS_CUDA(cudaEventSynchronize(pred_ev_));   // behind this layer's router on the stream: reached already
                std::string le;
                platform::NodeLink* link = m_.node_link(le);
                const NodeEarly eh{node_id_, R, il, 0};
                const platform::LinkPart parts[2] = {{&eh, sizeof eh}, {pred_hx_, (size_t) R * n * sizeof(float)}};
                if (!link || !link->send_parts(kNodeEarly, parts, 2, le)) return fail("node link: " + le);
            }
        }
        return true;
    }

    // ---- a two-node run's guess of a window's experts ahead of the window
    // The master's rows for it (their mean over the hc streams, [row][n_embd]) on its card and on the host.
    bool node_early_open() {
        if (pred_hx_ != nullptr) return true;
        if (node_early_ < 0) return false;
        const size_t fb = (size_t) kMaxWindow * (size_t) g_.n_embd * sizeof(float);
        void* d = nullptr;
        if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &pred_hx_, fb, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&pred_ev_, cudaEventDisableTiming) != cudaSuccess) {
            node_early_ = -1;
            return false;
        }
        pred_x_ = (float*) d;
        return true;
    }
    // The worker's: the rows, and each of its layers' guessed ids ([layer][row][kPredK]) on its card and on the host.
    bool node_pred_open() {
        if (pred_ids_ != nullptr) return true;
        if (pred_mode_ == 0) return false;
        const size_t fb = (size_t) kMaxWindow * (size_t) g_.n_embd * sizeof(float);
        const size_t ib = (size_t) (g_.n_layers - xcut_) * kMaxWindow * kPredK * sizeof(int32_t);
        void *d = nullptr, *di = nullptr, *dw = nullptr, *dn = nullptr, *dl = nullptr;
        // (rows of its own for the norm and the logits: a window's workspaces are the window's)
        if (cudaMalloc(&d, fb) != cudaSuccess || cudaMalloc(&di, ib) != cudaSuccess || cudaMalloc(&dn, fb) != cudaSuccess ||
            cudaMalloc(&dl, (size_t) kMaxWindow * (size_t) g_.n_expert * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dw, (size_t) kMaxWindow * kPredK * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc((void**) &pred_hids_, ib, cudaHostAllocDefault) != cudaSuccess) {
            pred_mode_ = 0;
            return false;
        }
        pred_x_ = (float*) d;
        pred_ids_ = (int32_t*) di;
        pred_w_ = (float*) dw;
        pred_n_ = (float*) dn;
        pred_l_ = (float*) dl;
        return true;
    }
    // Each of this node's layers' routers over the T rows in pred_x_, as if the rows reached the layer unchanged: the
    // experts it names are the guess (the tier stamps them and, with a budget, copies those the card lacks now).
    bool node_predict(int T, cudaStream_t st) {
        const int n = g_.n_embd, K = pred_k_ > 0 ? std::min(pred_k_, kPredK) : g_.n_used;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = n;
        ra.k = K;
        ra.weight_scale = g_.weight_scale;
        const size_t per = (size_t) kMaxWindow * kPredK;
        for (int il = xcut_; il < g_.n_layers; ++il) {
            rms_norm(pred_x_, wf(il, "ffn_norm.weight"), T, n, g_.rms_eps, pred_n_, st);
            router(pred_n_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), T, ra, pred_l_, pred_ids_ + (size_t) (il - xcut_) * per,
                   pred_w_, st);
        }
        if (cudaMemcpyAsync(pred_hids_, pred_ids_, (size_t) (g_.n_layers - xcut_) * per * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            return false;
        ops_->predict_round();
        int left = pred_budget_;
        for (int il = xcut_; il < g_.n_layers; ++il)
            left -= ops_->predict_experts(il, pred_hids_ + (size_t) (il - xcut_) * per, T * K, left);
        ++node_guesses_;
        return true;
    }

public:
    // (worker) An early frame of the master's: its rows at one of its first layers, read from the link.
    bool node_early(platform::NodeLink& link, const NodeEarly& h, uint64_t bytes, std::string& err) {
        const size_t n = (size_t) g_.n_embd;
        if (h.T < 1 || h.T > kMaxWindow || bytes != sizeof h + (size_t) h.T * n * sizeof(float)) {
            err = "an early frame of another shape than this worker's";
            return false;
        }
        node_early_rows_.resize((size_t) h.T * n);
        if (!link.recv_body(node_early_rows_.data(), node_early_rows_.size() * sizeof(float), err)) return false;
        if (pred_mode_ != 2 || !node_pred_open()) return true;   // not asked for: read and dropped
        set_card(clo_);
        core::OnDevice here(cs_[(size_t) head_].dev);
        if (cudaMemcpyAsync(pred_x_, node_early_rows_.data(), node_early_rows_.size() * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            !node_predict(h.T, stream_))
            err = "the worker's guess of its experts failed";
        return err.empty();
    }

private:
    bool run_head_logits(const float* normed, void* xq, float* out, int ncols, bool want_exact, void* st) {
        const DevTensor* head = m_.tensor("output.weight");
        const int n = g_.n_embd, V = g_.n_vocab;
        kernels::native_quantize_q8_1(normed, xq, n, ncols, st);
        const void* vp = m_.head_vproxy();
        if (!want_exact && vp && vhead_scratch_ && head->type == 14 && kernels::q6k_vhead_supported(n, V, 1)) {
            const size_t xrow = kernels::native_q8_1_bytes(n, 1);
            for (int c = 0; c < ncols; c += 8) {
                const int nc = std::min(8, ncols - c);
                kernels::q6k_vhead(vp, head->ptr, (const uint8_t*) xq + (size_t) c * xrow, out + (size_t) c * V, n, V,
                                   nc, vhead_scratch_, st);
            }
            return true;
        }
        kernels::native_mmvq(head->type, head->ptr, xq, out, n, V, ncols, st);
        return false;
    }

    void ensure_exact_head(cudaStream_t st) {
        if (!head_screened_ || head_screened_t_ <= 0) return;
        const DevTensor* head = m_.tensor("output.weight");
        kernels::native_mmvq(head->type, head->ptr, head_q8_, logits_, g_.n_embd, g_.n_vocab, head_screened_t_, st);
        head_screened_ = false;
    }

    bool needs_exact_head() const {
        if (bias_on_ || !dump_dir_.empty()) return true;
        if (!draw_kernel_) return false;
        if (sampling_.logit_bias != nullptr) return true;
        if (history_len_ > 0 && sampling_.penalty_last_n > 0 &&
            (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f || sampling_.penalty_present != 0.0f))
            return true;
        if (sampling_.greedy || sampling_.temperature <= 0.0f) return false;
        return kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) > kernels::kSamplerNarrowMax;
    }

    bool batch_want_exact(const model::BatchView& v) const {
        if (!dump_dir_.empty()) return true;
        for (int i = 0; i < v.n; ++i) {
            if (v.reqs[i].logits != nullptr) return true;
            if (static_cast<const Session*>(v.ss[i])->needs_exact_head()) return true;
        }
        return false;
    }

    // A batch window's layers and head on this session's scratch: every row through the mixes, norms, router, experts and
    // head; each segment's attention through its own session's layer ops (its caches, ring and compressor state, the same
    // calls as its solo window of that many rows), its Engram rows and drafter rows into its own buffers.
    bool batch_layers(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(0);
        if (!batch_layers_range(v, 0, g_.n_layers, /*allow_cross_stage=*/true)) return false;
        void* st = stream_;
        hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
        batch_head_screened_ = run_head_logits(normed_, q8_, blogits_, R, batch_want_exact(v), st);
        for (int c = clo_; c < chi_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        return true;   // the leader stays on the head card, where its take and draw are served from
    }

    // Split-pipeline stage 0 (card 0 only): layers [0, xcut_), last expansion, hand-off out, and card 0 tier pump.
    bool batch_layers_stage0(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(0);
        if (!batch_layers_range(v, 0, xcut_, /*allow_cross_stage=*/false)) return false;
        hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, stream_);
        if (!hand_off_out(R)) return false;
        op_[0]->end_window();
        return true;
    }

    // Split-pipeline stage 1 (card 1 only): hand-off in, layers [xcut_, L), head, and card 1 tier pump.
    bool batch_layers_stage1(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(head_);
        if (!hand_off_in(R)) return false;
        if (!batch_layers_range(v, xcut_, g_.n_layers, /*allow_cross_stage=*/false)) return false;
        void* st = stream_;
        hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
        batch_head_screened_ = run_head_logits(normed_, q8_, blogits_, R, batch_want_exact(v), st);
        op_[(size_t) head_]->end_window();
        return true;   // the leader stays on the head card, where its take and draw are served from
    }

    // `T` rows at pos..; with T > 1 every row's pick lands in next[T] and the rows stay until a later call drops those past it.
    bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out) {
        const size_t n = (size_t) g_.n_embd;
        struct EndOnFirst {   // every entry point is served from the first card: the window ends where it began
            Session& s;
            ~EndOnFirst() { s.set_card(0); }
        } end_on_first{*this};
        set_card(0);
        void* st = stream_;
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
        if (T > 1 && !dump_dir_.empty()) return fail("deepseek41: a decode window cannot run with tensor dumps");
        if (pos > 0 && (int64_t) hist_.size() < pos)
            return fail("positions must be consecutive from 0 (the session keeps one sequence)");
        if (pos == 0) {
            whole_from_ = 0;
            for (int c = clo_; c < chi_; ++c) op_[(size_t) c]->reset();
            if (drafter_) drafter_->reset(dwin_);
        }
        {
            std::string se;
            for (int c = clo_; c < chi_; ++c)
                if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
        }
        if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router, on each card's stream
        if (split_ && cs_[(size_t) head_].lossy) cs_[(size_t) head_].lossy->publish_held(cs_[(size_t) head_].stream);
        if (rph_.on() && lossy_) {   // the window's prior, every row (--route-prior-tools / -answer)
            if (pos <= (int64_t) hist_.size()) route_phase_at(pos, tokens[0]);
            rp_rows_.assign((size_t) T, rp_win_ >= 0.0f ? rp_win_ : lossy_->route_prior());
            lossy_->publish_priors(rp_rows_.data(), T, stream_);
            if (split_ && cs_[(size_t) head_].lossy) cs_[(size_t) head_].lossy->publish_priors(rp_rows_.data(), T, cs_[(size_t) head_].stream);
        }
        const bool graphs =
            dump_dir_.empty() && op_[(size_t) 0]->graph_capable() && (!split_ || op_[(size_t) head_]->graph_capable());
        fused_ = graphs;

        // embeddings, each repeated into the four streams; row 0's may have been made while the drafter ran
        const int from = take_row0(tokens[0], pos) ? 1 : 0;
        for (int t = from; t < T; ++t) {
            float* row = h_emb4_ + (size_t) t * kHcMult * n;
            std::string e;
            if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
            for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
        }
        DS_CUDA(cudaMemcpyAsync(x_, h_emb4_, n * kHcMult * T * sizeof(float), cudaMemcpyHostToDevice, stream_));
        hist_.resize((size_t) pos);   // a position before the end drops the rejected rows of a window
        hist_.insert(hist_.end(), tokens, tokens + T);
        kv_valid_ = (int64_t) hist_.size();
        dump("hc_init", -1, pos, x_, 4 * n * sizeof(float));

        // Engram rows of the window's rows not asked for with the drafts, requested now so the SSD reads overlap layer 0:
        // the first Engram layer's before layer 0's head; the others' once it is launched, since a request right after
        // another waits while the reader hands out that one's reads.
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        const auto engram_ask = [&](bool first) {
            if (!en.layers.empty() && from < T) engram_issue(tokens + from, T - from, pos + from, from, 1, first);
        };
        engram_ask(true);

        const int32_t token = tokens[0];
        bool tail_pending = false;
        std::string err;

        // A layer's rows are dequantized into mapped memory that its projection reads, so no copy waits behind the
        // expert copies. The projection of an Engram layer past layer 1 runs one layer ahead, behind that layer's head,
        // while its experts run; the Engram layer's head then only adds the result.
        const auto engram_rows = [&](size_t k) { return engram_rows_of(k, T, err); };
        const auto engram_project = [&](size_t k, int il, void* s) { return engram_project_of(il, T, s, erow_d_[k], eq8_[k], ekv_[k]); };

        for (int il = 0; il < g_.n_layers; ++il) {
            const int card_run = m_.card_of(il);   // the card current runs this layer
            if (split_ && il == xcut_) {   // the window crosses to the head card: its last tail, the rows, the taps
                if (tail_pending) {
                    if (!run_tail(il - 1, pos, T)) return false;
                    tail_pending = false;
                }
                if (!hand_off_rows(T)) return false;
                // the drafter's rows on the head card must not change while one stage still reads them
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
                set_card(head_);
                st = stream_;
                if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
            }

            // the window's first taps on this card's rows wait for the last staging to have read them, and for the
            // last window's taps to have crossed the cut
            if (drafter_ && il == feat_first_on_[(size_t) card_run]) {
                if (card_run == drafter_card_) drafter_->after_staging(stream_);
                else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
            }

            // Engram
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                if (engram_ahead(il)) {
                    DS_CUDA(cudaStreamWaitEvent(stream_, eng_ev_[k], 0));
                    continue;
                }
                if (tail_pending) {
                    if (!run_tail(il - 1, pos, T)) return false;
                    tail_pending = false;
                }
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!engram_rows(k)) return fail(err);
                dump("engram_rows", il, pos, erow_d_[k], (size_t) n_cols * T * 256 * sizeof(float));
                if (!gw || !engram_project(k, il, st)) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                dump("engram_kv", il, pos, ekv_[k], 5 * n * sizeof(float));
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
                dump("engram_out", il, pos, x_, 4 * n * sizeof(float));
            }

            // the later Engram layers' reads and the tier's bookkeeping (promotions that land) run while the first head does
            if (!graphs) {
                if (!enqueue_head(il, pos, token, st, false)) return false;
                if (il == 0) engram_ask(false);
                if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
                if (!ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_)) return false;
                if (!enqueue_tail(il, pos, st)) return false;
            } else {
                if (!run_head(il, pos, token, tail_pending, T)) return false;
                if (il == 0) engram_ask(false);
                if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
                tail_pending = true;
                if (drafter_ && il == feat_last_) {   // every target row of the window is in the drafter's rows: their latents are made beside it
                    // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the
                    // last staging that still reads the drafter's rows
                    const bool crossed = split_ && drafter_card_ == 0 && card_run == 1;
                    if (crossed) {
                        drafter_->after_staging(stream_on(drafter_card_));
                        if (!carry_feature_slots(*this, T, 1, 0)) return false;
                    }
                    if (card_run == drafter_card_ || crossed) {
                        ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                        std::string se;
                        DS_CUDA(cudaEventRecord(feat_ev_, stream_));
                        staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
                        if (!se.empty()) return fail(se);
                    }
                }
                {
                    ToCard ahead(*this, m_.card_of(il + 1));   // the projection's rows, scratch and wait stand on the card that runs the layer
                    for (size_t k = 0; k < en.layers.size(); ++k) {
                        if (en.layers[k] != il + 1 || !engram_ahead(il + 1)) continue;
                        if (!engram_rows(k)) return fail(err);
                        DS_CUDA(cudaEventRecord(eng_go_, stream_));
                        DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                        if (!engram_project(k, il + 1, eng_st_)) return fail("layer " + std::to_string(il + 1) + " has no Engram tensors");
                        DS_CUDA(cudaEventRecord(eng_ev_[k], eng_st_));
                    }
                }
                if (T == 1 ? !ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                           : !ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_))
                    return false;
            }
        }
        if (tail_pending && !run_tail(g_.n_layers - 1, pos, T)) return false;
        if (!want_out && !next && !logits_out) {
            head_screened_ = false;
            head_screened_t_ = 0;
            for (int c = clo_; c < chi_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
            for (int c = clo_; c < chi_; ++c) DS_CUDA(core::window_sync::host_sync(stream_on(c)));
            return true;
        }

        // head: collapse with the last FFN's pre-mix, norm, Q6_K output matrix (two-stage vhead when supported)
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, T, (int) n, cur_, st);
        dump("hc_out", -1, pos, cur_, n * sizeof(float));
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, T, (int) n, g_.rms_eps, normed_, st);
        dump("result_norm", -1, pos, normed_, n * sizeof(float));
        const bool want_exact = logits_out != nullptr || needs_exact_head();
        head_screened_ = run_head_logits(normed_, head_q8_, logits_, T, want_exact, st);
        head_screened_t_ = T;
        for (int c = clo_; c < chi_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        if (T > 1) {
            if (draw_kernel_) {
                if (sampling_.n_drawn > 0)
                    DS_CUDA(cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, stream_));
                kernels::sample_tokens(logits_, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            } else {
                argmax_rows(logits_, T, g_.n_vocab, am_dev_, am_ws_, st);
            }
            DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            if (logits_out) DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            DS_CUDA(core::window_sync::host_sync(stream_));
            std::copy(h_next_, h_next_ + T, next);
            return true;
        }
        if (next) {
            if (draw_kernel_)
                kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            else
                argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
            DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
        if (logits_out)
            DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        DS_CUDA(core::window_sync::host_sync(stream_));
        if (next) *next = *h_next_;
        return true;
    }

    // ---- gpu-mode split: the current card's state stands in the members, the other card's in its CardState (the
    // hy4flash session's pattern). cs_[c] holds card c's state while another card is current; while its own card is,
    // it keeps a stale duplicate and must not be read: use the resolvers below. set_card rotates the two and makes its
    // device current; without a split it does nothing at all.
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr, mix_st = nullptr, row_st = nullptr, eng_st = nullptr;
        cudaEvent_t mix_ev[4] = {}, row_ev[2] = {}, eng_go = nullptr, feat_ev = nullptr, feat_xfer_ev = nullptr;
        std::vector<cudaEvent_t> eng_ev;
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
              *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr},
              *hc_ws = nullptr, *rlogits = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        void* q8 = nullptr;
        std::vector<float*> erow_d, ekv;
        std::vector<void*> eq8;
        std::vector<cudaGraphExec_t> head_g, tail_g;
        float* dfeat = nullptr;
        core::ExpertTier* lossy = nullptr;
        std::vector<void*> allocs;
        LayerOps* ops = nullptr;
    };

    void set_card(int to) {
        if (!split_) return;
        if (to == card_) { cudaSetDevice(cs_[(size_t) to].dev); return; }
        CardState& k = cs_[(size_t) card_];
        CardState& g = cs_[(size_t) to];
#define CARRY(f)               \
        do {                   \
            std::swap(f##_, k.f); \
            std::swap(f##_, g.f); \
        } while (0)
        CARRY(stream); CARRY(mix_st); CARRY(row_st); CARRY(eng_st);
        CARRY(eng_go); CARRY(feat_ev); CARRY(feat_xfer_ev);
        for (int q = 0; q < 4; ++q) { std::swap(mix_ev_[q], k.mix_ev[q]); std::swap(mix_ev_[q], g.mix_ev[q]); }
        for (int q = 0; q < 2; ++q) { std::swap(row_ev_[q], k.row_ev[q]); std::swap(row_ev_[q], g.row_ev[q]); }
        for (int q = 0; q < 2; ++q) { std::swap(coef_f_[q], k.coef_f[q]); std::swap(coef_f_[q], g.coef_f[q]); }
        CARRY(x); CARRY(x2); CARRY(cur); CARRY(normed); CARRY(attn_out); CARRY(moe_out); CARRY(sh_out);
        CARRY(ffn_sum); CARRY(coef_a); CARRY(hc_ws); CARRY(rlogits); CARRY(rw); CARRY(ids); CARRY(q8);
        CARRY(dfeat); CARRY(lossy); CARRY(ops);
        CARRY(eng_ev); CARRY(allocs); CARRY(erow_d); CARRY(ekv); CARRY(eq8); CARRY(head_g); CARRY(tail_g);
#undef CARRY
        card_ = to;
        cudaSetDevice(cs_[(size_t) to].dev);
    }

    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };

    // One card's pieces, live or stored: never cs_[card_] itself.
    cudaStream_t stream_on(int c) const { return !split_ || c == card_ ? stream_ : cs_[(size_t) c].stream; }
    float* dfeat_on(int c) const { return !split_ || c == card_ ? dfeat_ : cs_[(size_t) c].dfeat; }
    cudaEvent_t feat_ev_on(int c) const { return !split_ || c == card_ ? feat_ev_ : cs_[(size_t) c].feat_ev; }
    cudaEvent_t feat_xfer_ev_on(int c) const {
        return !split_ || c == card_ ? feat_xfer_ev_ : cs_[(size_t) c].feat_xfer_ev;
    }
    float* ekv_on(size_t k, int c) const { return !split_ || c == card_ ? ekv_[k] : cs_[(size_t) c].ekv[k]; }
    float* erow_d_on(size_t k, int c) const { return !split_ || c == card_ ? erow_d_[k] : cs_[(size_t) c].erow_d[k]; }
    void* eq8_on(size_t k, int c) const { return !split_ || c == card_ ? eq8_[k] : cs_[(size_t) c].eq8[k]; }

    // The window's R rows and the last FFN's pre-mix cross to the head card, which runs the cut layer on: card 0's
    // part of the window is its last, so the copy waits for nothing but its own stream. Over the peer link where the
    // cards reach each other's memory, as a plain copy where both stand on one device (--diag-gpu-same), or through
    // pinned staging. Call it with card 0 current, before switching to the head card.
    // Card-0 half of a split hand-off (called with card 0 current): drains card 0's stream and, when there is no
    // peer link, stages x_ and coef_f_ into pinned host memory before stage 1 reads them on card 1.
    bool hand_off_out(int R) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        const CardState& o = cs_[(size_t) head_];
        if (node_ || (!peer_ && cs_[0].dev != o.dev)) {   // (a two-node run: the staging is what crosses the link)
            if (cudaMemcpyAsync(h_handoff_, x_, xb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaMemcpyAsync(h_coef_, coef_f_[pf], czb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("the rows' copy to the hand-off staging failed");
        }
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("the hand-off found card 0 still working");
        return true;
    }

    // Card-1 half of a split hand-off (called with card 1 / head_ current): pulls card 0's finished rows over the
    // peer link or from pinned host staging onto card 1's own stream without touching card 0's stream.
    bool hand_off_in(int R) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        const CardState& c0 = cs_[0];
        const int dst_dev = cs_[(size_t) head_].dev;
        if (node_) {   // a two-node run: the rows the link left in the staging
            if (cudaMemcpyAsync(x_, h_handoff_, xb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(coef_f_[pf], h_coef_, czb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("the rows' copy from the hand-off staging failed");
        } else if (peer_) {
            if (cudaMemcpyPeerAsync(x_, dst_dev, c0.x, c0.dev, xb, stream_) != cudaSuccess ||
                cudaMemcpyPeerAsync(coef_f_[pf], dst_dev, c0.coef_f[pf], c0.dev, czb, stream_) != cudaSuccess)
                return fail("the rows' copy over the card link failed");
        } else if (c0.dev == dst_dev) {
            if (cudaMemcpyAsync(x_, c0.x, xb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(coef_f_[pf], c0.coef_f[pf], czb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("the rows' copy across the cut failed");
        } else {
            if (cudaMemcpyAsync(x_, h_handoff_, xb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(coef_f_[pf], h_coef_, czb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("the rows' copy from the hand-off staging failed");
        }
        return true;
    }

    bool hand_off_rows(int R) {
        if (!hand_off_out(R)) return false;
        CardState& o = cs_[(size_t) head_];
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        if (peer_) {
            if (cudaMemcpyPeerAsync(o.x, o.dev, x_, cs_[(size_t) 0].dev, xb, o.stream) != cudaSuccess ||
                cudaMemcpyPeerAsync(o.coef_f[pf], o.dev, coef_f_[pf], cs_[(size_t) 0].dev, czb, o.stream) != cudaSuccess)
                return fail("the rows' copy over the card link failed");
        } else if (cs_[(size_t) 0].dev == o.dev) {
            if (cudaMemcpyAsync(o.x, x_, xb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess ||
                cudaMemcpyAsync(o.coef_f[pf], coef_f_[pf], czb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess)
                return fail("the rows' copy across the cut failed");
        } else {
            core::OnDevice there(o.dev);
            if (cudaMemcpyAsync(o.x, h_handoff_, xb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess ||
                cudaMemcpyAsync(o.coef_f[pf], h_coef_, czb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess)
                return fail("the rows' copy from the hand-off staging failed");
        }
        return true;
    }

    // The window's feature rows tapped on `src_card`, into the session's rows on `dst_card` so the drafter reads a whole
    // row set beside the window. The window's work stands on the calling streams — a session's own in its solo window,
    // the leader's in a batch — so the ordering events and the copies are the caller's, the rows the session's. With a
    // card link (or both cards on one device) the rows cross on the destination's own stream: it waits on an event of
    // the source's, where that stream's taps are its last, and records its own on return, where the next window's taps
    // on the source's rows wait. Without one, pinned staging carries them, drained whole before the destination reads
    // them; no feature row is ever host-synchronised on the link path. The staging is shared, so one session crosses.
    bool carry_feature_slots(Session& s, int T, int src_card, int dst_card) {
        if (!split_ || !drafter_) return true;
        const size_t n = (size_t) g_.n_embd;
        const size_t ff = (size_t) drafter_->feature_floats();
        bool any = false;
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
            if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == src_card) { any = true; break; }
        if (!any) return true;
        const int src_dev = cs_[(size_t) src_card].dev, dst_dev = cs_[(size_t) dst_card].dev;
        const cudaStream_t src_st = stream_on(src_card), dst_st = stream_on(dst_card);
        if (peer_ || src_dev == dst_dev) {
            if (cudaEventRecord(feat_xfer_ev_on(src_card), src_st) != cudaSuccess ||
                cudaStreamWaitEvent(dst_st, feat_xfer_ev_on(src_card), 0) != cudaSuccess)
                return fail("cannot order the feature rows across the cut");
            core::OnDevice here(dst_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r) {
                    const float* src = s.dfeat_on(src_card) + (size_t) r * ff + sl * n;
                    float* dst = s.dfeat_on(dst_card) + (size_t) r * ff + sl * n;
                    const cudaError_t ce =
                        peer_ ? cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), dst_st)
                              : cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, dst_st);
                    if (ce != cudaSuccess) return fail("the feature rows' copy across the cut failed");
                }
            }
            if (cudaEventRecord(feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess)
                return fail("cannot order the feature rows across the cut");
            return true;
        }
        {
            core::OnDevice here(src_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r)
                    if (cudaMemcpyAsync(h_feat_ + ((size_t) sl * kMaxWindow + r) * n, s.dfeat_on(src_card) + (size_t) r * ff + sl * n,
                                        n * sizeof(float), cudaMemcpyDeviceToHost, src_st) != cudaSuccess)
                        return fail("cannot read the feature rows across the cut");
            }
            if (core::window_sync::host_sync(src_st) != cudaSuccess)
                return fail("cannot read the feature rows across the cut");
        }
        {
            core::OnDevice here(dst_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r)
                    if (cudaMemcpyAsync(s.dfeat_on(dst_card) + (size_t) r * ff + sl * n,
                                        h_feat_ + ((size_t) sl * kMaxWindow + r) * n, n * sizeof(float),
                                        cudaMemcpyHostToDevice, dst_st) != cudaSuccess)
                        return fail("cannot write the feature rows across the cut");
            }
            if (core::window_sync::host_sync(dst_st) != cudaSuccess)
                return fail("cannot write the feature rows across the cut");
        }
        return true;
    }

    DsModel& m_;
    const Geometry& g_;
    std::vector<cudaGraphExec_t> head_g_, tail_g_;
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    static constexpr int kHistoryCap = 4096;
    struct DrawnPack {
        int32_t ids[kDsparkBlock];
        int32_t q_ids[kDsparkBlock * kDsparkQMax];
        float q_p[kDsparkBlock * kDsparkQMax];
    };
    kernels::SamplerParams sampling_{};
    bool has_sampling_ = false, draw_kernel_ = false, bias_on_ = false;
    int history_len_ = 0;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int32_t* d_hist_ = nullptr;
    DrawnPack* h_drawn_ = nullptr;   // pinned staging for drawn drafts (per session, uploaded to head_ on sample stream)
    // BASALT_NODE_TYPICAL=P on a two-node worker (a trial, LOSSY: the reply no longer has the model's distribution): a
    // sampled window keeps a draft the row did not draw when the model gives that draft a chance of at least P.
    float typical_ = 0.0f;
    int32_t *d_typ_q_ = nullptr, *h_typ_q_ = nullptr;   // the window's drafts, row by row
    float *d_typ_p_ = nullptr, *h_typ_p_ = nullptr;     // each row's chance of its draft
    int typ_n_ = 0;                                     // rows probed in the window being drawn
    uint64_t typ_forced_ = 0, typ_rows_ = 0, typ_windows_ = 0;
    routeph::Config rph_;            // --route-prior-tools / -answer and the vocabulary's marks (route_phases_init)
    routeph::Tracker rp_track_;      // where this conversation's reply stands
    float rp_win_ = -1.0f;           // the prior this conversation's rows route with in the window (< 0: the tier's)
    std::vector<float> rp_rows_;     // a window's rows' priors, host (ExpertTier::publish_priors)
    bool between_kept_ = false;      // a read between other conversations' windows holds its workspaces (borrow_for_between)
    double typ_nll_ = 0.0;        // the kept-by-chance drafts' -log p, summed: what the reply's distribution moved by
    float typ_p_ = 0.0f;          // the chance asked of the window being drawn
    bool typ_closed_ = false;     // the request's closing tag has been among a window's tokens: the answer is drawn exactly
    int64_t typ_closed_pos_ = -1;
    DrawnPack* d_drawn_ = nullptr;   // head_-card device copy of DrawnPack (freed with head_ allocs_)
    cudaStream_t stream_ = nullptr;
    cudaStream_t mix_st_ = nullptr;   // the hyper-connection mixes, a branch of the head
    cudaEvent_t mix_ev_[4] = {};      // its fork and join points: attention sublayer, FFN sublayer
    cudaStream_t row_st_ = nullptr;   // the routed experts' rows, a branch beside the router
    cudaEvent_t row_ev_[2] = {};      // its fork and join
    LayerOps* ops_ = nullptr;         // the layer state of the card that is current
    std::unique_ptr<LayerOps> op_[2]; // one per card, bound to its device and tier
    int nc_ = 1;                      // the cards the run divides its layers over
    int card_ = 0;                    // the card the members stand for (always 0 without a split)
    int xcut_ = 0;                    // the first layer the head card runs
    int head_ = 0;                    // the card that runs the last layer, the head and the draws
    bool split_ = false;
    bool peer_ = false;               // the cards can copy to each other's memory directly
    bool split_pipe_overlap_ = false; // another microbatch's stage 1 is concurrently active on card 1
    CardState cs_[2];
    float* h_handoff_ = nullptr;      // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_coef_ = nullptr;
    float* h_feat_ = nullptr;         // the feature rows a stage waits for, per slot and row
    std::unique_ptr<Prefill> prefill_;
    bool short_prompt_ = false;   // prefill_ is a short read's and stays between reads
    bool in_prompt_ = false;      // a multi-chunk prompt is in flight (more chunks follow)
    int reopen_plan_ = 0;         // a read closed between its chunks for the windows: the tokens its path was planned for
    std::unique_ptr<VisionEncoder> vis_;
    int vis_merge_ = 3, vis_min_pixels_ = 0;
    bool vis_borrowed_ = false;
    std::vector<void*> allocs_;
    std::vector<int32_t> hist_;
    std::string dump_dir_, err_;
    int64_t whole_from_ = 0;   ///< the first position to save at or go back to, after a read that left rows short (prefillp::whole_from)
    int64_t kv_valid_ = 0;     ///< upper bound on valid KV cells in VRAM (zeroed by kv_trim(0) so stale checkpoints cannot mount past it)
    static constexpr const char* kSkippedRows = "deepseek41: that position's rows were left short by a prompt read: state is saved or resumed only at a read's stop";
    float *x_ = nullptr, *x2_ = nullptr, *cur_ = nullptr, *normed_ = nullptr, *attn_out_ = nullptr, *moe_out_ = nullptr,
          *sh_out_ = nullptr, *ffn_sum_ = nullptr, *coef_a_ = nullptr, *coef_f_[2] = {nullptr, nullptr},
          *hc_ws_ = nullptr, *rlogits_ = nullptr, *rw_ = nullptr, *logits_ = nullptr;
    float* blogits_ = nullptr;  // a batch window's logits (the card's WindowRows), which each segment's take copies out
    void* vhead_scratch_ = nullptr;   // shared on head_ card (WindowRows): two-stage Q6_K head histogram/thresholds
    void* head_q8_ = nullptr;         // this session's quantized head inputs (head_ card), for lazy exact fallback
    bool head_screened_ = false;      // logits_ came from q6k_vhead (exact near top, approximate elsewhere)
    bool batch_head_screened_ = false;
    int head_screened_t_ = 0;
    std::shared_ptr<WindowRows> rows_[2];   // [card] the window rows every session shares there
    float* lp_buf_ = nullptr;   // row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    // per Engram layer: its dequantized rows (mapped host memory) as the host and the kernels see them, the projection's
    // q8_1 scratch and result; the stream a projection one layer ahead runs on, its start and its end per layer
    std::vector<float*> erow_h_, erow_d_, ekv_;
    std::vector<void*> eq8_;
    cudaStream_t eng_st_ = nullptr;
    cudaEvent_t eng_go_ = nullptr;
    std::vector<cudaEvent_t> eng_ev_;
    // per Engram layer: a window's rows as read from the table ([row][column]) and the two reads that fill them
    // (engram_issue); one read's table rows; the slot of the first Engram layer
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<std::array<ngram::PleReader::Ticket, 2>> eread_;
    std::vector<int32_t> eids_;
    std::vector<uint32_t> erows_;
    size_t efirst_ = 0;
    // row 0 of the next window, made while the drafter runs (prepare_row0): its token, position and n-gram tokens
    bool row0_ = false;
    int32_t row0_token_ = 0;
    int64_t row0_pos_ = 0;
    int32_t row0_prev_[8] = {};
    int32_t* ids_ = nullptr;
    int32_t *am_dev_ = nullptr, *h_next_ = nullptr;
    void* am_ws_ = nullptr;
    float* h_emb4_ = nullptr;   // a window's embeddings in the four streams, pinned
    bool fused_ = false;
    void* q8_ = nullptr;
    // the drafter and the main model's side of its feature hand-off
    std::shared_ptr<DsparkDrafter> drafter_;
    int dwin_ = 0;               // this session's window in the drafter
    DsparkDraft held_;           // the drafts of a draft_batch, which draft_end returns
    DsparkDraft last_drawn_{};   // last completed draft block (token + proposal distribution for drawn_drafts)
    bool holding_ = false;
    PromptHost::Image* image_ = nullptr;   ///< this slot's image buffers, filled per request
    float* dfeat_ = nullptr;     // [rows][target layers][n_embd]
    float* h_dfeat_ = nullptr;
    int64_t feat_pos0_ = 0;      // the first position of the rows in dfeat_ that await the drafter, and how many
    int feat_n_ = 0;
    bool staged_ = false;        // those rows' latents were made beside their window (DsparkDrafter::stage)
    int feat_last_ = -1;               // the drafter's last target layer
    int feat_first_on_[2] = {-1, -1};        // its first target layer on each card: where that card's taps begin
    std::vector<int> feat_layers_;   // the target layer behind each feature slot (-1: none)
    int drafter_dev_ = -1;           // the device the shared drafter runs on
    int drafter_card_ = 0;           // the card whose rows its stages read (the head card, or card 0 of a split)
    cudaEvent_t feat_ev_ = nullptr;          // the last target layer's rows are in dfeat_
    cudaEvent_t feat_xfer_ev_ = nullptr;     // this card's feature rows crossed the cut (order only, never host-synced)
    int tap_rows_ = 0;           // the rows the running prompt chunk leaves in dfeat_
    // a two-node run: 0 none, 1 master, 2 worker; the cards this process holds are [clo_, chi_)
    int node_ = 0, clo_ = 0, chi_ = 1, node_id_ = 0;
    std::vector<int32_t> node_tok_, node_hist_;   // (worker) a window's tokens and penalty histories off the link
    std::vector<float> node_feat_;                // (master) the head card's target rows of the last window, [tap][row][n_embd]
    // a two-node prompt read: (worker) the link of the read under way, whether its ready frame left, whether the link broke;
    // the taps' rows of a chunk [tap][kDsparkWindow][n_embd] on the card and on the host, and how many the last chunk gave
    platform::NodeLink* node_plink_ = nullptr;
    bool node_ready_sent_ = false, node_pbroken_ = false, node_prompt_windows_ = false;
    float *node_pfeat_ = nullptr, *node_hpfeat_ = nullptr;
    int node_tap_rows_ = 0;
    float *node_dfeat_ = nullptr, *node_hfeat_ = nullptr;   // (worker) the same on its card, [tap][kMaxWindow][n_embd], and on the host
    int node_n_taps_ = 0, node_tap_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float node_last_start_ms_ = 0, node_prof_[3] = {0, 0, 0};
    // the guess of a window's experts ahead of it: (master) the layer whose rows go to the worker early (-1: none);
    // (worker) 0 no guess, 1 from the hand-off (a measure), 2 from the early frame; the experts a row is guessed
    // (BASALT_NODE_GUESS_K), and the copies a guess may start (BASALT_NODE_PREFETCH; 0: the guess is only scored)
    int node_early_ = -1, pred_mode_ = 0, pred_k_ = 0, pred_budget_ = 0;
    float *pred_x_ = nullptr, *pred_hx_ = nullptr, *pred_w_ = nullptr, *pred_n_ = nullptr, *pred_l_ = nullptr;
    int32_t *pred_ids_ = nullptr, *pred_hids_ = nullptr;
    cudaEvent_t pred_ev_ = nullptr;
    std::vector<float> node_early_rows_;
    uint64_t node_guesses_ = 0;
    double node_prof_sum_[3] = {0, 0, 0}, node_stage0_ms_ = 0;
    uint64_t node_windows_ = 0, node_rows_ = 0;
    // a window sent in two parts (BASALT_NODE_PIPE): its first row, whose input is a kept token, leaves for the worker
    // while this node runs the drafts' rows; the worker runs those only when its pick for the first row is the first draft.
    // (master) on; the first part's answer is still on the link; the frame being sent is the second part; the first
    // part's pick and target rows; the windows sent so and those whose second part the worker skipped.
    // (worker) the last window's last pick and the position after it; whether the last frame was skipped.
    int node_pipe_ = 0;   // 0 off, 1 every window of drafts, 2 by the drafter's confidence in the first draft
    float pipe_conf_ = -1.0f, pipe_bias_ = 1.0f;
    uint32_t pipe_cal_[10][2] = {};   // by tenth of that confidence: the windows sent in two parts, and those skipped
    bool pipe_pending_ = false, pipe_chain_ = false, node_skipped_ = false, pipe_skipped_last_ = false;
    int32_t pipe_pick_ = -1, node_last_pick_ = -1;
    int64_t node_last_end_ = -1;
    std::vector<float> pipe_feat_, pipe_merge_;
    uint64_t node_pipe_n_ = 0, node_pipe_skip_ = 0;
    uint64_t node_drawn_rows_ = 0;   // (master) the drawn drafts sent with their proposals
    std::vector<uint8_t> node_state_buf_;   // (worker) its running state between the card and the link
    // Chained windows (BASALT_NODE_CHAIN=1; one conversation). When a window of drafts repeats earlier text (its end stands
    // kChainMatch tokens or more earlier in the conversation), the tokens that followed that text are the likely next window:
    // the master runs its stage of that window and sends it, chained, behind the first, while the worker runs the first.
    // The worker runs a chained window only when every draft of the window before it was kept and its last pick is the
    // chained window's first token. When the server then asks for that very window, its answer is on its way (and the one
    // after it leaves first); when it asks for anything else, the window run ahead is dropped and this node's state put back.
    struct Chain {
        bool on = false, pending = false, has_sp = false;
        int64_t pos = 0;
        int T = 0;
        int32_t tok[kMaxWindow] = {}, rows[kMaxWindow] = {};
        kernels::SamplerParams sp{};
    } chain_;
    int32_t chain_picks_[kMaxWindow] = {};
    std::vector<float> chain_feat_;
    // this node's target rows of a window ([row][feature floats], as its layers left them on the card), kept on the host
    // before a window run ahead writes its own over them: `mstash_new_` of the window a chained one was just launched
    // behind, `mstash_` of the window whose rows flush_features hands the drafter next (`mstash_n_` rows; 0: read the card)
    std::vector<float> mstash_, mstash_new_;
    int mstash_n_ = 0;
    uint64_t chain_sent_ = 0, chain_held_ = 0, chain_dropped_ = 0;
    // after windows run ahead for nothing, the next ones wait: 2, 4, 8 then 16 windows of drafts, until one is held again
    int chain_miss_streak_ = 0, chain_wait_ = 0;
    bool node_last_full_ = false;   // (worker) every draft of the last window was kept
    int node_last_T_ = 0;           // (worker) the rows of the last window
    // (worker) the head's rows of the window before a chained one (node_prev_stash)
    void* node_prev_q8_ = nullptr;
    int32_t* node_prev_hist_ = nullptr;
    kernels::SamplerParams node_prev_sp_{};
    int node_prev_hist_len_ = 0, node_prev_T_ = 0;
    bool node_prev_ran_ = false;
    std::vector<uint32_t> node_draw_mask_;
    std::vector<float> node_draw_bias_, node_draw_out_;
    static constexpr int kChainMatch = 16, kChainRows = 4;
    uint64_t node_batches_ = 0, node_batch_convs_ = 0;   // (master) the frames of several conversations, and those in them
    kernels::SamplerParams node_sp_{};                   // (worker) a conversation's sampling off a frame of several
    int32_t node_rows_out_[kMaxWindow] = {};             // (worker) and where its request's row picks land
    // BASALT_LAYER_PROF=1 (a measure): where a batch window's time goes on this card's stream, by part of a layer, for
    // windows of one row and of more. Seven timed events a layer; read at the next window's start.
    bool lprof_ = false, lp_pending_ = false;
    std::vector<cudaEvent_t> lp_ev_;
    int lp_R_ = 0, lp_layers_ = 0;
    double lp_sum_[2][6] = {{0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}}, lp_rows_[2] = {0, 0};
    uint64_t lp_n_[2] = {0, 0};
    void lprof_mark(int layer, int k) {
        const size_t i = (size_t) layer * 7 + (size_t) k;
        while (lp_ev_.size() <= i) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            lp_ev_.push_back(e);
        }
        cudaEventRecord(lp_ev_[i], stream_);
    }
    void link_print() const {
        if (node_ == 1 && node_windows_ > 0)
            basalt::log::info("basalt node", "link: %llu windows, %.2f rows a window, %.2f ms this node's stage and send, %.2f ms a round trip of "
                              "which %.2f ms the worker's window (frame read %.2f, start %.2f, layers and head launched %.2f, takes, draws and "
                              "wait %.2f)", (unsigned long long) node_windows_, (double) node_rows_ / (double) node_windows_,
                              node_stage0_ms_ / (double) node_windows_, node_trip_ms_ / (double) node_windows_,
                              node_worker_ms_ / (double) node_windows_, node_prof_sum_[0] / (double) node_windows_,
                              node_start_ms_ / (double) node_windows_, node_prof_sum_[1] / (double) node_windows_,
                              node_prof_sum_[2] / (double) node_windows_);
    }
    void lprof_print() const {   // BASALT_LAYER_PROF: also every 500 windows, as a run may end without the session's teardown
        for (int b = 0; b < 2; ++b)
            if (lp_n_[b] > 0)
                basalt::log::info("basalt node", "layer profile, windows of %s: %llu windows, %.2f rows; ms a window: expansion and norm "
                                      "%.2f, attention %.2f, its mix %.2f, router %.2f, shared expert %.2f, routed experts %.2f",
                                      b ? "several rows" : "one row", (unsigned long long) lp_n_[b], lp_rows_[b] / (double) lp_n_[b],
                                      lp_sum_[b][0] / (double) lp_n_[b], lp_sum_[b][1] / (double) lp_n_[b], lp_sum_[b][2] / (double) lp_n_[b],
                                      lp_sum_[b][3] / (double) lp_n_[b], lp_sum_[b][4] / (double) lp_n_[b], lp_sum_[b][5] / (double) lp_n_[b]);
    }
    void lprof_collect() {
        if (!lp_pending_) return;
        lp_pending_ = false;
        const int b = lp_R_ > 1 ? 1 : 0;
        cudaEventSynchronize(lp_ev_[(size_t) (lp_layers_ - 1) * 7 + 6]);
        for (int l = 0; l < lp_layers_; ++l)
            for (int k = 0; k < 6; ++k) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, lp_ev_[(size_t) l * 7 + k], lp_ev_[(size_t) l * 7 + k + 1]) == cudaSuccess) lp_sum_[b][k] += ms;
            }
        ++lp_n_[b];
        lp_rows_[b] += lp_R_;
        if (lp_n_[b] % 500 == 0) { lprof_print(); link_print(); }
    }
    double node_pipe_ms_ = 0, node_pipe_skip_ms_ = 0, node_whole_ms_ = 0;
    uint64_t node_whole_n_ = 0;
    double node_worker_ms_ = 0, node_start_ms_ = 0, node_trip_ms_ = 0;
    std::chrono::steady_clock::time_point node_t0_{};
};

}  // namespace

// ---- a two-node run: the link (docs/architecture/two-node.md)

std::string DsModel::node_hello(const char* role) const {
    const size_t slash = path_.find_last_of("/\\");
    uint64_t size = 0;
    if (FILE* f = std::fopen(path_.c_str(), "rb")) {
        if (fseeko(f, 0, SEEK_END) == 0) size = (uint64_t) ftello(f);
        std::fclose(f);
    }
    // BASALT_NODE_PACK_ID: a name both nodes give in place of their pack file's, for two packs that differ only in the other
    // node's layers (the STQ packs share their trunk, drafter and layers 0 to 23: a master may keep one and a worker run the
    // other, and the pair is the worker's pack)
    const char* id = std::getenv("BASALT_NODE_PACK_ID");
    const std::string pack = id != nullptr && *id ? std::string(id)
                                                  : (slash == std::string::npos ? path_ : path_.substr(slash + 1)) + ":" + std::to_string(size);
    return std::string("basalt node 1 deepseek41 ") + role + " pack=" + pack + " layers=" + std::to_string(pack_.geo.n_layers) + " cut=" + std::to_string(cut_) + " n_embd=" +
           std::to_string(pack_.geo.n_embd) + " rows=" + std::to_string(batch_rows()) + " context=" + std::to_string(context());
}

platform::NodeLink* DsModel::node_link(std::string& err) const {
    if (node_link_) return node_link_.get();
    const char* peer = std::getenv("BASALT_NODE_PEER");
    std::string host;
    int port = 0;
    if (!platform::parse_host_port(peer != nullptr ? peer : "10.0.0.2:8092", host, port)) {
        err = "deepseek41: BASALT_NODE_PEER is HOST:PORT, the worker's address";
        return nullptr;
    }
    platform::LinkOptions lo;
    lo.spin_us = 200;
    lo.timeout_ms = 600000;   // a window on the worker may wait for experts off its disk
    lo.idle_ping_ms = 60000;   // between requests: a relay on the way (an Olares app's exposed port) drops a link quiet for 15 minutes
    std::string hello, lerr;
    const auto t0 = std::chrono::steady_clock::now();
    for (int tries = 0;; ++tries) {   // the worker listens once its own load is done
        node_link_ = platform::NodeLink::connect(host, port, lo, node_hello("master"), hello, lerr);
        if (node_link_) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(30)) {
            err = "deepseek41: no worker at " + host + ":" + std::to_string(port) + " after 30 minutes: " + lerr;
            return nullptr;
        }
        if (tries % 15 == 0) basalt::log::info("basalt node", "waiting for the worker at %s:%d (%s)", host.c_str(), port, lerr.c_str());
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    if (hello != node_hello("worker")) {
        err = "deepseek41: the worker at " + host + ":" + std::to_string(port) + " does not hold this run's other half: it says '" + hello +
              "', expected '" + node_hello("worker") + "'";
        node_link_.reset();
        return nullptr;
    }
    basalt::log::info("basalt node", "master: layers 0-%d here, %d-%d and the head on %s:%d", cut_ - 1, cut_, pack_.geo.n_layers - 1, host.c_str(), port);
    return node_link_.get();
}

int DsModel::node_serve(std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (node_role_ != 2) return -1;
    const char* at = std::getenv("BASALT_NODE_LISTEN");
    std::string host, lerr;
    int port = 0;
    if (!platform::parse_host_port(at != nullptr ? at : "0.0.0.0:8092", host, port)) {
        basalt::log::error("basalt node", "BASALT_NODE_LISTEN is ADDR:PORT");
        return 2;
    }
    std::unique_ptr<platform::NodeListener> listener = platform::NodeListener::open(host, port, lerr);
    if (!listener) {
        basalt::log::error("basalt node", "worker: %s", lerr.c_str());
        return 1;
    }
    platform::LinkOptions lo;
    lo.spin_us = 200;
    lo.timeout_ms = 0;   // a master may sit idle between requests for as long as it likes
    basalt::log::info("basalt node", "worker: layers %d-%d and the head", cut_, pack_.geo.n_layers - 1);
    std::printf("INFO node worker ready on %s:%d\n", host.c_str(), listener->port());
    std::fflush(stdout);
    std::vector<int32_t> picks;
    std::vector<float> feats;
    // A master that comes back (its engine started again after its link dropped, or a relay closed an idle link) finds
    // this worker free: while it waits between frames, a new connection on the listener takes the link over.
    lo.wake_fd = listener->fd();
    for (;;) {
        std::string hello;
        std::unique_ptr<platform::NodeLink> link = listener->accept(lo, node_hello("worker"), hello, lerr);
        if (!link) {
            basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
            continue;
        }
        if (hello != node_hello("master")) {
            basalt::log::warn("basalt node", "worker: %s holds another run's half (%s), not served", link->peer().c_str(), hello.c_str());
            continue;
        }
        basalt::log::info("basalt node", "worker: serving %s", link->peer().c_str());
        uint64_t windows = 0;
        const int64_t gw0 = core::window_clock::side_gpu_wait.load(), sc0 = core::window_clock::side_cpu.load();
        double busy_ms = 0;
        for (;;) {
            platform::LinkFrame f;
            if (!link->recv_head(f, lerr)) {
                basalt::log::warn("basalt node", "worker: %s (after %llu windows)", lerr.c_str(), (unsigned long long) windows);
                break;
            }
            if (f.type == kNodeBye) break;
            if (f.type == kNodeEarly) {   // the rows of the window to come, as an early layer of the master's has them
                NodeEarly eh{};
                std::string perr;
                if (f.bytes < sizeof eh || !link->recv_body(&eh, sizeof eh, lerr) || eh.session < 0 || eh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) eh.session].get())->node_early(*link, eh, f.bytes, perr)) {
                    basalt::log::error("basalt node", "worker: an early frame failed (%s), closing", perr.empty() ? lerr.c_str() : perr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodePrompt) {   // a prompt read: this node's side of it, until its end frame
                NodePrompt ph{};
                std::string perr;
                if (f.bytes != sizeof ph || !link->recv_body(&ph, sizeof ph, lerr) || ph.session < 0 || ph.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) ph.session].get())->node_prompt(*link, ph, perr)) {
                    basalt::log::error("basalt node", "worker: a prompt read broke the link (%s), closing", perr.empty() ? lerr.c_str() : perr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeDraw) {   // a draw or a read on the head's rows
                NodeDraw dh{};
                std::string serr;
                if (f.bytes < sizeof dh || !link->recv_body(&dh, sizeof dh, lerr) || dh.session < 0 || dh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) dh.session].get())->node_draw(*link, dh, f.bytes, serr)) {
                    basalt::log::error("basalt node", "worker: a request about the head's rows broke the link (%s), closing", serr.empty() ? lerr.c_str() : serr.c_str());
                    break;
                }
                if (!serr.empty() && !link->send(kNodeError, serr.data(), serr.size(), lerr)) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeState) {   // a conversation's state, this node's half
                NodeState sh{};
                std::string serr;
                if (f.bytes < sizeof sh || !link->recv_body(&sh, sizeof sh, lerr) || sh.session < 0 || sh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) sh.session].get())->node_state(*link, sh, f.bytes, serr)) {
                    basalt::log::error("basalt node", "worker: a state request broke the link (%s), closing", serr.empty() ? lerr.c_str() : serr.c_str());
                    break;
                }
                if (!serr.empty() && !link->send(kNodeError, serr.data(), serr.size(), lerr)) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeBatch) {   // several conversations' windows side by side
                NodeBatch hb{};
                std::vector<NodeWin> hs;
                std::vector<Session*> ss;
                bool ok = f.bytes >= sizeof hb && link->recv_body(&hb, sizeof hb, lerr) && hb.n >= 2 && hb.n <= (int) sessions.size() &&
                          f.bytes >= sizeof hb + (size_t) hb.n * sizeof(NodeWin);
                if (ok) {
                    hs.resize((size_t) hb.n);
                    ok = link->recv_body(hs.data(), hs.size() * sizeof(NodeWin), lerr);
                }
                for (size_t i = 0; ok && i < hs.size(); ++i) {
                    ok = hs[i].session >= 0 && hs[i].session < (int) sessions.size();
                    Session* s = ok ? static_cast<Session*>(sessions[(size_t) hs[i].session].get()) : nullptr;
                    ok = ok && std::find(ss.begin(), ss.end(), s) == ss.end();
                    ss.push_back(s);
                }
                const auto w0 = std::chrono::steady_clock::now();
                std::string err;
                picks.clear();
                if (!ok || !ss[0]->node_stage1_batch(*link, hb, hs, f.bytes, ss, picks, feats, err)) {
                    basalt::log::error("basalt node", "worker: %s, closing", !ok ? "a frame of several conversations that is not this run's" : err.c_str());
                    break;
                }
                bool sent = false;
                if (!err.empty()) {
                    sent = link->send(kNodeError, err.data(), err.size(), lerr);
                } else {
                    const NodeWinReply rep{(int32_t) picks.size(), 0, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - w0).count(),
                                           ss[0]->node_start_ms(), ss[0]->node_prof()[0], ss[0]->node_prof()[1], ss[0]->node_prof()[2], 0.0f};
                    const platform::LinkPart parts[3] = {{&rep, sizeof rep},
                                                         {picks.data(), picks.size() * sizeof(int32_t)},
                                                         {feats.data(), feats.size() * sizeof(float)}};
                    sent = link->send_parts(kNodeBatchReply, parts, 3, lerr);
                }
                if (!sent) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                ++windows;
                busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                continue;
            }
            NodeWin h{};
            if (f.type != kNodeWindow || f.bytes < sizeof h || !link->recv_body(&h, sizeof h, lerr) || h.session < 0 ||
                h.session >= (int) sessions.size()) {
                basalt::log::error("basalt node", "worker: a frame that is not a window of this run, closing");
                break;
            }
            const auto w0 = std::chrono::steady_clock::now();
            std::string err;
            picks.clear();
            if (!static_cast<Session*>(sessions[(size_t) h.session].get())->node_stage1(*link, h, f.bytes, picks, feats, err)) {
                basalt::log::error("basalt node", "worker: %s, closing", err.c_str());
                break;
            }
            bool sent = false;
            if (!err.empty()) {
                sent = link->send(kNodeError, err.data(), err.size(), lerr);
            } else {
                const Session* ws = static_cast<Session*>(sessions[(size_t) h.session].get());
                const NodeWinReply rep{(int32_t) picks.size(), ws->node_skipped() ? 1 : 0, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - w0).count(),
                                       ws->node_start_ms(), ws->node_prof()[0], ws->node_prof()[1], ws->node_prof()[2], 0.0f};
                const platform::LinkPart parts[3] = {{&rep, sizeof rep},
                                                     {picks.data(), picks.size() * sizeof(int32_t)},
                                                     {feats.data(), feats.size() * sizeof(float)}};
                sent = link->send_parts(kNodeWindowReply, parts, 3, lerr);
            }
            if (!sent) {
                basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                break;
            }
            ++windows;
            busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        }
        if (windows > 0)
            basalt::log::info("basalt node", "worker: %llu windows, %.2f ms each of which %.2f ms waiting for the card and %.2f ms the host's "
                              "share of the CPU experts and its launches", (unsigned long long) windows, busy_ms / (double) windows,
                              (double) (core::window_clock::side_gpu_wait.load() - gw0) / 1e6 / (double) windows,
                              (double) (core::window_clock::side_cpu.load() - sc0) / 1e6 / (double) windows);
        if (const uint64_t pings = link->counts().pings_in; pings > 0)
            basalt::log::info("basalt node", "worker: the master kept the link alive through its quiet spells with %llu pings", (unsigned long long) pings);
        if (shared_tier_[1].tier) shared_tier_[1].tier->report("node");   // this card's expert tier over the master's stay
    }
}

std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::deepseek41
