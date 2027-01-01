// src/models/mistral5/session_node_prompt.cpp - a prompt read on two nodes (node.hpp): the master's pieces and the worker's, each node a
// piece ahead of or behind the other.
#include "models/mistral5/node_answers.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <future>
#include <utility>

namespace basalt::models::mistral5 {

// A prompt read (tokens, or a picture's rows `embeds` on the host): this node's blocks a piece at a time, each piece's
// streams sent before the next one runs, so the worker runs a piece while this node runs the next. With room for several
// conversations a read comes in several calls: while the next one goes on from this one's end the read stays open on both nodes
// (pf_ahead_), its last pieces on the worker, and anything else asked of the link closes it first (read_closed). Beside
// windows of other conversations a read runs another way (session_node_read.cpp).
model::Result Session::node_prefill(const int32_t* tokens, const float* embeds, int n_tokens, int64_t pos, const model::PrefillRequest* r) {
    if (r && r->windows) return node_prefill_beside(tokens, embeds, n_tokens, pos, r);
    if (stale_ && pos > 0) return stale();
    if (n_tokens < 1) return {model::Status::Error, "mistral5: an empty read"};
    if (pos + n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_tokens); !b.ok()) return b;
    std::string err;
    Mistral5Model::NodePair& pair = m_.node_pair();
    const bool goes_on = pair.ahead == this && pf_ahead_.end == pos && tokens && n_tokens <= pf_ahead_.rest;
    platform::NodeLink* l = goes_on ? m_.node_link(err) : link(err);
    if (!l) return {model::Status::Error, err};
    if (goes_on) {
        pf_ahead_.rest -= n_tokens;
    } else {
        if (pair.reader)
            if (std::string e; !pair.reader->read_settled(e)) basalt::log::warn("basalt node", "a read given up: %s", e.c_str());
        pf_ahead_ = {};
        pf_ahead_.pos = pos;
        if (pair_h_ && tokens && r && r->more) pf_ahead_.rest = (int) std::clamp<int64_t>(r->rows_after, 0, m_.context() - pos - n_tokens);
        const int all = n_tokens + pf_ahead_.rest;
        const NodePrefill h{index_, all, tokens == nullptr, 0, pos};
        const platform::LinkPart open[2] = {{&h, sizeof h}, {tokens, tokens ? (size_t) all * 4 : 0}};
        if (!l->send_parts(kNodePrefill, open, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
        if (model::Result a = read_ack(*l); !a.ok()) return a;
    }
    const int rest = pf_ahead_.rest;   // the tokens the read was opened for behind this call's
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};   // (a read open until here is closed by the next call)
    pair.ahead = nullptr;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    if (!goes_on) prompt_->judge_routed();   // (the worker judges its own half, at the opening frame)
    int done = 0, owed = std::exchange(pf_ahead_.owed, 0);   // `owed`: the pieces whose answers are still to be read
    bool windows = false, halted = false;
    model::Result res;
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r && r->stop ? &r->stop : nullptr;
    const auto halt = [&] {   // the read is no longer wanted: neither the piece the worker runs nor the one behind it
        const int32_t session = index_;
        if (std::exchange(halted, true) || owed == 0) return;
        if (!l->send(kNodeStop, &session, sizeof session, err) && res.ok()) res = {model::Status::Error, "mistral5: the link: " + err};
    };
    const auto answer = [&]() -> model::Result {   // the next answer due; a stop asked for meanwhile goes to the worker
        uint16_t type = 0;
        while (stop_ && !halted && !l->ready(20, type))
            if ((*stop_)()) halt();
        return read_ack(*l);
    };
    const auto sent = [&]() -> bool {   // the piece before has left
        const std::string e = node_send_.valid() ? node_send_.get() : std::exchange(node_send_err_, {});
        if (!e.empty()) res = {model::Status::Error, "mistral5: the link: " + e};
        return e.empty();
    };
    // A piece crosses while this node runs the next one, and the worker takes it in while it runs the one before (cut_rows waits for
    // the rows' buffer on both sides). The worker answers a piece once it has the next one, so two answers are out at most.
    for (int t0 = 0; t0 < n_tokens && res.ok();) {
        if (stop_ && (*stop_)()) {
            halt();
            break;
        }
        const int64_t at = pos + t0;
        int n = std::min(PromptPath::kMaxChunk, n_tokens - t0);
        const auto t_run = std::chrono::steady_clock::now();
        if (t0 > 0 && !settle(at, err)) {
            res = {model::Status::Error, "mistral5: " + err};
            break;
        }
        node_at_ = at;
        prompt_->more(n_tokens + rest - t0 - n > chunk_from());
        if (!prefill_step(tokens ? tokens + t0 : nullptr, embeds ? embeds + (size_t) t0 * E : nullptr, n, at, windows, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            res = {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the prompt failed") : err)};
            break;
        }
        if (n == 0) {   // stopped inside the pass: its rows are not in
            halt();
            break;
        }
        const double run_ms = ms_since(t_run);
        const auto t_wait = std::chrono::steady_clock::now();
        if (!sent()) break;
        for (; owed > 1 && res.ok(); --owed) res = answer();
        if (!res.ok() || halted) break;
        const double wait_ms = ms_since(t_wait);
        const auto send = [l, st = NodeStep{index_, n, at, node_bytes_, 0}, rows = m_.node_rows(), bytes = (size_t) n * kStreams * E * node_bytes_]() -> std::string {
            const auto t = std::chrono::steady_clock::now();
            const platform::LinkPart parts[2] = {{&st, sizeof st}, {rows, bytes}};
            std::string e;
            if (!l->send_parts(kNodeStep, parts, 2, e)) return e.empty() ? "a piece was not sent" : e;
            if (st.rows > kRows) basalt::log::info("basalt node", "prompt piece at %lld: sent in %.0f ms", (long long) st.pos0, ms_since(t));
            return {};
        };
        ++owed;
        if (n > kRows) node_send_ = std::async(std::launch::async, send);
        else node_send_err_ = send();
        if (n > kRows)
            basalt::log::info("basalt node", "prompt piece: %d rows at %lld: run %.0f ms, the worker waited for %.0f", n, (long long) at, run_ms, wait_ms);
        if (tokens) hist_.insert(hist_.end(), tokens + t0, tokens + t0 + n);
        else hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
        done = t0;
        if (r && r->progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == n_tokens)) r->progress(t0);
    }
    head_rows_ = 0;
    pf_ahead_.owed = owed;
    pf_ahead_.end = pos + done;
    if (rest > 0 && res.ok() && !halted && done == n_tokens) {   // its next part goes on from here
        pair.ahead = this;
        stale_ = false;
        prof_prompt_log(" (master)");
        return {};
    }
    const model::Result first = res;   // what went wrong first; the read is closed on both nodes whatever it was
    if (!sent()) return res;
    const bool whole = first.ok() && !halted && done == n_tokens;
    const NodeStep end{index_, halted ? 0 : (int) (pf_ahead_.end - pf_ahead_.pos), pf_ahead_.pos, 0, whole};
    if (!l->send(kNodePrefillEnd, &end, sizeof end, err)) return {model::Status::Error, "mistral5: the link: " + err};
    for (owed = std::exchange(pf_ahead_.owed, 0) + 1; owed > 0; --owed)
        if (model::Result a = answer(); !a.ok() && res.ok()) res = a;
    if (!first.ok()) return first;
    if (!res.ok()) return res;
    if (whole) stale_ = false;
    prof_prompt_log(" (master)");
    return {};
}

// A read left open for its next part ends at the rows it has, on both nodes.
bool Session::read_closed(std::string& err) {
    Mistral5Model::NodePair& pair = m_.node_pair();
    if (pair.ahead != this) return true;
    pair.ahead = nullptr;
    const int owed = std::exchange(pf_ahead_.owed, 0);
    std::string e = node_send_.valid() ? node_send_.get() : std::exchange(node_send_err_, {});
    platform::NodeLink* l = e.empty() ? m_.node_link(e) : nullptr;
    const NodeStep end{index_, (int) (pf_ahead_.end - pf_ahead_.pos), pf_ahead_.pos, 0, 1};
    if (l && l->send(kNodePrefillEnd, &end, sizeof end, e))
        for (int i = 0; i <= owed && e.empty(); ++i)
            if (const model::Result a = read_ack(*l); !a.ok()) e = a.message;
    if (e.empty()) return true;
    stale_ = true;
    err = e.rfind("mistral5: ", 0) == 0 ? e : "mistral5: " + e;
    return false;
}

// A piece of a read (its rows in m_.node_rows()) through this node's blocks.
model::Result Session::node_step(int64_t pos0, int rows, int bytes) {
    node_at_ = pos0;
    node_bytes_ = bytes;
    std::string e;
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = &pf_stop_fn_;
    bool ok = pos0 == pf_pos_ || settle(pos0, e);
    for (int done = 0; ok && done < rows;) {
        const int64_t at = pos0 + done;
        int n = rows - done;
        if (done > 0 && !settle(at, e)) {
            ok = false;
            break;
        }
        const int32_t* tk = pf_tokens_.empty() ? nullptr : pf_tokens_.data() + (at - pf_pos_);
        prompt_->more(pf_pos_ + pf_n_ - (at + n) > chunk_from());
        ok = prefill_step(tk, nullptr, n, at, pf_windows_, e);
        if (!ok || n == 0) break;   // (no rows: stopped)
        if (tk) hist_.insert(hist_.end(), tk, tk + n);
        else hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        done += n;
    }
    if (ok && cudaStreamSynchronize(stream_) != cudaSuccess) {
        ok = false;
        e = "the prompt failed";
    }
    return ok ? model::Result{} : model::Result{model::Status::Error, "mistral5: " + e};
}

// The answer of the piece that ran beside the link, if one did.
bool Session::node_step_answer(platform::NodeLink& l, std::string& err) {
    if (!pf_run_.valid()) return true;
    uint16_t type = 0;
    while (pf_run_.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready)   // (a stop that came is read as a frame after it)
        if (!pf_stop_ && l.ready(0, type) && type == kNodeStop) pf_stop_ = true;
    const model::Result res = pf_run_.get();
    pf_failed_ = !res.ok();
    return send_ack(l, res, 0, err);
}

// The frames of a read on the worker.
bool Session::node_prompt_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err) {
    const size_t rest = (size_t) f.bytes - sizeof(int32_t);   // the session's index was read
    const int E = g_.n_embd;
    const auto body = [&](void* dst, size_t bytes) { return bytes == 0 || l.recv_body(dst, bytes, err); };
    switch (f.type) {
    case kNodePrefill: {
        NodePrefill h{};
        const size_t hb = sizeof h - 4;
        if (rest < hb || !body((char*) &h + 4, hb)) return false;
        if (h.n_tokens < 1 || rest != hb + (h.pic ? 0 : (size_t) h.n_tokens * 4)) {
            err = "a malformed read";
            return false;
        }
        pf_tokens_.assign(h.pic ? 0 : (size_t) h.n_tokens, 0);
        if (!body(pf_tokens_.data(), pf_tokens_.size() * 4)) return false;
        pf_pos_ = h.pos;
        pf_n_ = h.n_tokens;
        pf_windows_ = pf_failed_ = false;
        pf_stop_ = false;
        m_.node_pair().open = nullptr;   // (a read beside windows, given up)
        model::Result res;
        std::string e;
        if (stale_ && h.pos > 0) res = stale();
        else if (h.pos + h.n_tokens > m_.context()) res = {model::Status::Refused, "mistral5: the prompt runs past the context"};
        else res = ensured(h.pos + h.n_tokens);
        if (res.ok()) {
            stale_ = true;
            prompt_->judge_routed();
            if (!settle(h.pos, e)) res = {model::Status::Error, "mistral5: " + e};
            hist_.resize((size_t) std::min<int64_t>(h.pos, (int64_t) hist_.size()));
            if (!h.pic) m_.draft_ctx(pf_tokens_.data(), h.n_tokens, -1, stream_);
            feat_begin(h.pos, h.pic ? fd_.cap + 1 : h.n_tokens);   // a picture's rows are not dumped
        }
        if (!send_ack(l, res, 0, err)) return false;
        // the prompt path opens and its first experts come in while the master runs the first piece
        const int first = std::min(PromptPath::kMaxChunk, h.n_tokens);
        if (res.ok() && !in_windows(h.n_tokens)) {
            try {
                if (!prompt_->begin(stream_, first, pf_windows_, e, 0, 0, /*routed_only=*/h.n_tokens <= chunk_from())) pf_failed_ = true;
                else if (prompt_->routed()) prompt_->warm(first);
                else if (!pf_windows_) prompt_->start(stream_);
            } catch (const std::exception& x) {
                pf_failed_ = true, e = x.what();
            }
            if (pf_failed_) basalt::log::warn("basalt node", "worker: the prompt path did not open: %s", e.c_str());
        }
        return true;
    }
    case kNodeStep: {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest < hb || !body((char*) &h + 4, hb)) return false;
        const size_t want = (size_t) std::max(h.rows, 0) * kStreams * E * (size_t) std::max(h.bytes, 0);
        if (h.rows < 1 || h.rows > PromptPath::kMaxChunk || h.pos0 < pf_pos_ || h.pos0 + h.rows > pf_pos_ + pf_n_ ||
            (h.bytes != 2 && h.bytes != 4) || rest != hb + want || want > m_.node_rows_bytes()) {
            err = "a malformed piece of a read";
            return false;
        }
        // the buffer is free once the piece in hand has its rows on the card; this one crosses while that one runs
        if (pf_run_.valid()) {
            pf_in_.get_future().wait();
            cudaEventSynchronize(pf_in_ev_);
        }
        const auto t_in = std::chrono::steady_clock::now();
        if (!body(m_.node_rows(), want)) return false;
        const double in_ms = ms_since(t_in);
        if (!node_step_answer(l, err)) return false;
        if (pf_failed_) return send_ack(l, stale(), 0, err);
        if (pf_stop_) return send_ack(l, {}, 0, err);   // its rows are not run, and the read ends without them
        pf_in_ = std::promise<void>();
        pf_in_end_ = h.pos0 + h.rows;
        if (h.rows > kRows && (pf_in_ev_ || cudaEventCreateWithFlags(&pf_in_ev_, cudaEventDisableTiming) == cudaSuccess)) {
            pf_run_ = std::async(std::launch::async, [this, h, in_ms] {
                cudaSetDevice(m_.device());
                const auto t = std::chrono::steady_clock::now();
                model::Result res;
                try {
                    res = node_step(h.pos0, h.rows, h.bytes);
                } catch (const std::exception& x) {   // answered as a failure: the link's thread waits for this piece's rows
                    res = {model::Status::Error, std::string("mistral5: ") + x.what()};
                }
                if (pf_in_end_ >= 0) pf_in_end_ = -1, pf_in_.set_value();   // it failed before its rows were in
                basalt::log::info("basalt node", "prompt piece: %d rows at %lld: received in %.0f ms, run %.0f", h.rows, (long long) h.pos0, in_ms, ms_since(t));
                return res;
            });
            return true;   // answered with the next frame
        }
        pf_in_end_ = -1;
        const auto t0 = std::chrono::steady_clock::now();
        const model::Result res = node_step(h.pos0, h.rows, h.bytes);
        pf_failed_ = !res.ok();
        return send_ack(l, res, ms_since(t0), err);
    }
    case kNodeStop:   // of the piece that runs; nothing when it was done
        pf_stop_ = true;
        return true;
    case kNodePrefillEnd: {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        if (!node_step_answer(l, err)) return false;
        head_rows_ = 0;
        model::Result res;
        if (pf_failed_) res = stale();
        else if (cudaStreamSynchronize(stream_) != cudaSuccess) res = {model::Status::Error, "mistral5: the prompt failed"};
        else if (h.whole && !pf_stop_) stale_ = false;   // (a stop that came behind the end may have cut the last piece)
        feat_end(pf_tokens_.empty() ? nullptr : pf_tokens_.data(), res.ok() ? h.rows : -1);
        prof_prompt_log("");
        pf_tokens_.clear();
        return send_ack(l, res, 0, err);
    }
    default: return false;
    }
}

}  // namespace basalt::models::mistral5
