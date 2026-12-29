// src/models/deepseek41/session_decode.cpp - Session drafting and decode windows, row resampling, logprobs, device bias and mask, and the draw prepare.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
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
model::Result Session::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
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
void Session::duo_block(char tag, const DsparkDraft& d, int gap, std::FILE* df) {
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

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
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

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (node_ == 1) return node_decode(r);
    LossyWindow lossy(*this);
    in_prompt_ = false;
    if (r.n_tokens < 1) return {model::Status::Error, "deepseek41: empty decode window"};
    if (!prefillp::may_decode(r.pos, whole_from_)) return {model::Status::Error, kSkippedRows};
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

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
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
    ensure_exact_head(stream_);
    std::string e;
    kernels::SamplerParams sp = sampling_;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    sp.q_ids = nullptr;
    sp.q_p = nullptr;
    sp.q_n = 0;
    if (!draws_.redraw(head_rows(), row, sp, allow_mask, bias, false, am_dev_, h_next_, e)) return {model::Status::Error, e};
    token = *h_next_;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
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
    ensure_exact_head(stream_);
    float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kMaxWindow, (int) g_.n_vocab);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kMaxWindow * kernels::kLogprobStride);
    switch (draws_.logprobs(head_rows(), row0, n, picks, top, lp_buf_, d_out, d_picks, out)) {
        case core::HeadDraws::Logprobs::picks: return {model::Status::Error, "row_logprobs: the picks copy failed"};
        case core::HeadDraws::Logprobs::rows: return {model::Status::Error, "row_logprobs: the kernel failed"};
        case core::HeadDraws::Logprobs::ok: break;
    }
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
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

// How the next pick is drawn: the shared sampler when the request samples, biases or penalizes, else the argmax.
bool Session::prepare_draw(const model::DecodeRequest& r, std::string& err) {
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
    sampling_.logit_bias = draws_.bias();
    const int src_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
    history_len_ = std::min(src_len, kHistoryCap);
    draw_kernel_ = !sampling_.greedy || draws_.bias_on() || node_bias_ || history_len_ > 0;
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

bool Session::fail(const std::string& s) {
    err_ = s;
    return false;
}

const float* Session::wf(int layer, const char* suffix) {
    const DevTensor* t = m_.tensor(layer, suffix);
    return t ? (const float*) t->ptr : nullptr;
}

// dev -> file `<dir>/<name>.<layer>.<pos>.bin` for the parity comparison
void Session::dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes) {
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

bool Session::engram_at(int il) const {
    for (int l : m_.pack().engram.layers)
        if (l == il) return true;
    return false;
}

// The n_gram - 1 tokens before position `pos`, oldest first; hist_ holds every position below it.
void Session::engram_prev(int64_t pos, int32_t* prev) const {
    const int np = m_.pack().engram.hash.n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos - np + j;
        prev[j] = q >= 0 ? hist_[(size_t) q] : 0;
    }
}

bool Session::run_head_logits(const float* normed, void* xq, float* out, int ncols, bool want_exact, void* st) {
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

void Session::ensure_exact_head(cudaStream_t st) {
    if (!head_screened_ || head_screened_t_ <= 0) return;
    const DevTensor* head = m_.tensor("output.weight");
    kernels::native_mmvq(head->type, head->ptr, head_q8_, logits_, g_.n_embd, g_.n_vocab, head_screened_t_, st);
    head_screened_ = false;
}

bool Session::needs_exact_head() const {
    if (draws_.bias_on() || !dump_dir_.empty()) return true;
    if (!draw_kernel_) return false;
    if (sampling_.logit_bias != nullptr) return true;
    if (history_len_ > 0 && sampling_.penalty_last_n > 0 &&
        (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f || sampling_.penalty_present != 0.0f))
        return true;
    if (sampling_.greedy || sampling_.temperature <= 0.0f) return false;
    return kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) > kernels::kSamplerNarrowMax;
}

bool Session::batch_want_exact(const model::BatchView& v) const {
    if (!dump_dir_.empty()) return true;
    for (int i = 0; i < v.n; ++i) {
        if (v.reqs[i].logits != nullptr) return true;
        if (static_cast<const Session*>(v.ss[i])->needs_exact_head()) return true;
    }
    return false;
}

}  // namespace basalt::models::deepseek41
