// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (master()) return node_decode(r);
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += w_.R) {
        const int n = std::min(w_.R, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const bool no_modifiers =
            draws_.bias() == nullptr &&
            (r.sampling == nullptr ||
             (r.sampling->logit_bias == nullptr && r.sampling->allow_mask == nullptr &&
              r.sampling->top_ids == nullptr &&
              (r.sampling->penalty_last_n == 0 ||
               (r.sampling->penalty_repeat == 1.0f && r.sampling->penalty_freq == 0.0f &&
                r.sampling->penalty_present == 0.0f))));
        const bool want_greedy_only =
            want && !(last && r.logits) && no_modifiers &&
            (r.history == nullptr || r.history_len == 0) &&
            (r.sampling == nullptr ||
             ((r.sampling->greedy || r.sampling->temperature <= 0.0f) && r.sampling->think_temperature <= 0.0f));
        // mx_vhead guarantees exact logits only on rows within Delta of the global top-64; require exact full-vocab
        // MMVQ whenever logits are returned or modifiers/masks/penalties apply.
        // (request_prefill sets draw_drafts on every unseeded request; greedy and top_k <= 64 remain exact.)
        const bool vhead_safe =
            (want && !(last && r.logits) && no_modifiers && r.sampling != nullptr &&
             r.sampling->top_k > 0 && r.sampling->top_k <= bk::kSamplerNarrowMax);
        // The whole vocabulary under a min_p floor (Mistral's own sampling): the draw reads the kept rows only, and kVheadFloor
        // rescores every one of them. The list filters and the reshaped temperatures keep the whole head.
        const auto floored = [&](const bk::SamplerParams& s) {
            return bk::sampler_list_len(s.top_k, g_.n_vocab) == g_.n_vocab && s.top_p >= 1.0f && s.min_p >= kVheadMinP &&
                   !s.greedy && s.temperature > 0.0f && s.think_temperature < 0.0f && s.tfs_z <= 0.0f &&
                   (s.typical_p <= 0.0f || s.typical_p >= 1.0f) && s.top_a <= 0.0f && s.xtc_prob <= 0.0f &&
                   s.dyna_low == s.dyna_high && s.smooth_factor <= 0.0f;
        };
        const bool vhead_can = !master() && m_.vproxy() && bk::mx_vhead_supported(g_.n_embd, g_.n_vocab, head);
        const int vhead = !vhead_can ? kVheadNone
                          : want_greedy_only ? kVheadFloor
                          : vhead_safe ? kVheadTop
                          : want && !(last && r.logits) && no_modifiers && r.sampling != nullptr && floored(*r.sampling) ? kVheadFloor
                                                                                                                       : kVheadNone;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err, vhead)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        bool compact = false;
        const int32_t* p = draw(r, t0, head, stream_, err, &compact);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (compact && std::any_of(p, p + head, [](int32_t id) { return id < 0; })) {
            p = draw(r, t0, head, stream_, err, nullptr);
            if (!p || core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: the pick failed"};
        }
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) {
        const NodeCall c{index_, kNodeCallBias, bias != nullptr, 0, 0, 0, 0};
        const platform::LinkPart p{bias, bias ? (size_t) g_.n_vocab * 4 : 0};
        return node_call(c, &p, 1, nullptr, 0, nullptr, nullptr);
    }
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) {
        const NodeCall c{index_, kNodeCallResample, row, allow_mask != nullptr, bias != nullptr, 0, 0};
        const platform::LinkPart p[2] = {{allow_mask, allow_mask ? ((size_t) g_.n_vocab + 31) / 32 * 4 : 0},
                                         {bias, bias ? (size_t) g_.n_vocab * 4 : 0}};
        return node_call(c, p, 2, nullptr, 0, &token, nullptr);
    }
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    if (!ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) {
        if (n < 1) return {model::Status::Error, "mistral5: no rows"};
        const NodeCall c{index_, kNodeCallLogprobs, row0, n, top, 0, 0};
        const platform::LinkPart p{picks, (size_t) n * 4};
        return node_call(c, &p, 1, out, (uint64_t) n * bk::kLogprobStride * 4, nullptr, nullptr);
    }
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + w_.R, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) {
        const NodeCall c{index_, kNodeCallLogits, row, 0, 0, 0, 0};
        return node_call(c, nullptr, 0, out, (uint64_t) g_.n_vocab * 4, nullptr, nullptr);
    }
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    hist_.assign(tokens, tokens + n);
    if (master()) {
        const NodeCall c{index_, kNodeCallHistory, 0, 0, 0, 0, n};
        const platform::LinkPart p{tokens, (size_t) n * 4};
        return node_call(c, &p, 1, nullptr, 0, nullptr, nullptr);
    }
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = m_.tier();
    return core::tier_map({&t, 1}, total, homes, routed);
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (windows_beside()) return {model::Status::Error, "mistral5: a prompt read is open"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    if (master()) {   // the worker's card too
        const NodeCall c{index_, kNodeCallLowMemory, low ? 1 : 0, 0, 0, 0, 0};
        int64_t theirs = 0;
        if (model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, &theirs); !r.ok()) return r;
        expert_slots += theirs;
    }
    return {};
}

}  // namespace basalt::models::mistral5
