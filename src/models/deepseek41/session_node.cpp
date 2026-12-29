// src/models/deepseek41/session_node.cpp - Session on a two-node master: a decode window's two ends of the link (docs/architecture/two-node.md).
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// ---- a two-node run (docs/architecture/two-node.md): this process runs one card of the split, the other node the other.
// The master runs the split pipeline's stage 0 and the worker its stage 1; what crosses is the hand-off's staging
// (hand_off_out leaves it, hand_off_in reads it) with the window's tokens, and the head's picks back.

// One window: stage 0 here, stage 1 on the worker.
model::Result Session::node_window(const model::DecodeRequest& q) {
    model::ModelSession* self = this;
    const auto t0 = std::chrono::steady_clock::now();
    const model::Result a = decode_batch_stage0(&self, &q, 1);
    node_stage0_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!a.ok()) return a;
    if (node_chain_try(q)) {   // a window run ahead left behind this one, whose answer is read here
        const model::Result f = node_finish(q);
        mstash_.swap(mstash_new_);
        mstash_n_ = drafter_ ? q.n_tokens : 0;
        if (f.ok()) kv_valid_ = q.pos + q.n_tokens;
        return f;
    }
    const model::Result b = decode_batch_stage1(&self, &q, 1);
    if (b.ok()) kv_valid_ = q.pos + q.n_tokens;   // (batch_end's count may be the one of a window run ahead that did not leave)
    return b;
}

// One conversation's window answered, as decode_batch_stage1 does it on a master: the picks where the request wants them.
model::Result Session::node_finish(const model::DecodeRequest& q) {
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

model::Result Session::node_decode(const model::DecodeRequest& r) {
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

// The master's end of a window: after stage 0, its rows (the hand-off's staging) and what the head card needs.
bool Session::node_send(const model::BatchView& v, std::string& err) {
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
    h.adapter = m_.adapters() ? m_.adapters()->id(adapter_) : 0;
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
                                         {hand_x_, T * kHcMult * n * sizeof(float)},
                                         {hand_coef_, T * kHcCoef * sizeof(float)},
                                         {&drawn, h.n_drawn > 0 ? sizeof drawn : 0}};
    node_t0_ = std::chrono::steady_clock::now();
    if (link->send_parts(kNodeWindow, parts, 7, err)) return true;
    err = "node link: " + err;
    return false;
}

// A conversation's header in a frame of several, and its drawn drafts (as node_send's for one).
bool Session::node_head(const model::DecodeRequest& r, int head, NodeWin& h, DrawnPack& drawn, std::string& err) {
    h = NodeWin{};
    h.session = node_id_;
    h.T = r.n_tokens;
    h.head = head;
    h.want_rows = r.row_tokens ? 1 : 0;
    h.hist_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
    h.has_sampling = r.sampling ? 1 : 0;
    h.pos = r.pos;
    h.rprior = rp_win_;   // < 0: the worker's own --route-prior
    h.adapter = m_.adapters() ? m_.adapters()->id(adapter_) : 0;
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
bool Session::node_send_batch(const model::BatchView& v, std::string& err) {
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
    parts.push_back({hand_x_, R * kHcMult * n * sizeof(float)});
    parts.push_back({hand_coef_, R * kHcCoef * sizeof(float)});
    node_t0_ = std::chrono::steady_clock::now();
    if (link->send_parts(kNodeBatch, parts.data(), parts.size(), err)) return true;
    err = "node link: " + err;
    return false;
}

// ... and their answer: each conversation's picks where its batch_draw hands them out, and its target rows.
bool Session::node_recv_batch(const model::BatchView& v, std::string& err) {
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
int Session::node_recv_one(platform::NodeLink& link, int T, int head, int32_t* picks, std::vector<float>& feat, bool& skipped, std::string& err) {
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
bool Session::node_recv(const model::BatchView& v, std::string& err) {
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

void Session::lprof_mark(int layer, int k) {
    const size_t i = (size_t) layer * 7 + (size_t) k;
    while (lp_ev_.size() <= i) {
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        lp_ev_.push_back(e);
    }
    cudaEventRecord(lp_ev_[i], stream_);
}

void Session::link_print() const {
    if (node_ == 1 && node_windows_ > 0)
        basalt::log::info("basalt node", "link: %llu windows, %.2f rows a window, %.2f ms this node's stage and send, %.2f ms a round trip of "
                          "which %.2f ms the worker's window (frame read %.2f, start %.2f, layers and head launched %.2f, takes, draws and "
                          "wait %.2f)", (unsigned long long) node_windows_, (double) node_rows_ / (double) node_windows_,
                          node_stage0_ms_ / (double) node_windows_, node_trip_ms_ / (double) node_windows_,
                          node_worker_ms_ / (double) node_windows_, node_prof_sum_[0] / (double) node_windows_,
                          node_start_ms_ / (double) node_windows_, node_prof_sum_[1] / (double) node_windows_,
                          node_prof_sum_[2] / (double) node_windows_);
}

void Session::lprof_print() const {   // BASALT_LAYER_PROF: also every 500 windows, as a run may end without the session's teardown
    for (int b = 0; b < 2; ++b)
        if (lp_n_[b] > 0)
            basalt::log::info("basalt node", "layer profile, windows of %s: %llu windows, %.2f rows; ms a window: expansion and norm "
                                  "%.2f, attention %.2f, its mix %.2f, router %.2f, shared expert %.2f, routed experts %.2f",
                                  b ? "several rows" : "one row", (unsigned long long) lp_n_[b], lp_rows_[b] / (double) lp_n_[b],
                                  lp_sum_[b][0] / (double) lp_n_[b], lp_sum_[b][1] / (double) lp_n_[b], lp_sum_[b][2] / (double) lp_n_[b],
                                  lp_sum_[b][3] / (double) lp_n_[b], lp_sum_[b][4] / (double) lp_n_[b], lp_sum_[b][5] / (double) lp_n_[b]);
}

void Session::lprof_collect() {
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

}  // namespace basalt::models::deepseek41
