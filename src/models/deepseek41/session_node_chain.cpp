// src/models/deepseek41/session_node_chain.cpp - Session on a two-node master: windows run ahead of the worker's answer (--node-chain) and windows in two parts (--node-pipe).
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// The tokens that followed the most recent earlier copy of the context's end, when kChainMatch tokens or more of that
// end stand there too (the longest such copy, the latest of the longest).
int Session::chain_propose(const int32_t* ctx, int n, int32_t* out, int max_k) {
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

bool Session::chain_same_sampling(const kernels::SamplerParams* sp) const {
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
bool Session::node_chain_try(const model::DecodeRequest& r) {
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
void Session::node_chain_drop() {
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

// The server asks for window `r` while a window run ahead is out. True: `r` was that window (or its first rows, or its
// rows up to where the model leaves the drafts) and `res` is its answer. False: it was dropped, `r` runs as asked.
bool Session::node_chain_take(const model::DecodeRequest& r, model::Result& res) {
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
    kv_valid_ = std::min(kv_valid_, r.pos);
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
    kv_valid_ = r.pos + std::min(T, m);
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
model::Result Session::node_pipe(const model::DecodeRequest& r) {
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

}  // namespace basalt::models::deepseek41
