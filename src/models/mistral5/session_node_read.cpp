// src/models/mistral5/session_node_read.cpp - a prompt read on two nodes (node.hpp, docs/architecture/two-node.md): the master
// runs its blocks a piece at a time and sends each piece's streams, the worker runs them on its own. A long piece takes seconds
// on each node, so beside other conversations both stop between two blocks of a pass for the windows that wait: the prompt's
// tables point into the expert tier, so these windows read the experts where the pass left them and move none.
#include "models/mistral5/node.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/log.hpp"

#include <chrono>

namespace basalt::models::mistral5 {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// The worker's stop for windows: the drafts of a window follow its answer at once, the next window comes after the master's
// blocks; that one is waited for only while the stops take under this share of the read's own time.
constexpr int kNextFrameUs = 3000, kNextWindowUs = 60000;
constexpr double kWindowShare = 0.5;

bool send_ack(platform::NodeLink& link, const model::Result& r, double ms, std::string& err) {
    const NodeAck a{(int32_t) r.status, (int32_t) r.message.size(), (float) ms, 0.f};
    const platform::LinkPart parts[2] = {{&a, sizeof a}, {r.message.data(), r.message.size()}};
    return link.send_parts(kNodeAck, parts, 2, err);
}

}  // namespace

// An answer with a status and its message (kNodeAck), its header read.
bool recv_ack(platform::NodeLink& link, const platform::LinkFrame& f, model::Result& r, std::string& err) {
    NodeAck a{};
    if (f.bytes < sizeof a || !link.recv_body(&a, sizeof a, err)) {
        if (err.empty()) err = "a short answer";
        return false;
    }
    r.status = (model::Status) a.status;
    r.message.assign((size_t) a.msg_bytes, '\0');
    return a.msg_bytes <= 0 || link.recv_body(r.message.data(), r.message.size(), err);
}

Session::Beside::Beside(Session& s, bool on) : s_(s), on_(on) {
    if (on_ && s_.m_.node_pair().beside++ == 0) s_.m_.experts()->hold(s_.prompt_->began());
}

Session::Beside::~Beside() {
    if (on_ && --s_.m_.node_pair().beside == 0) s_.m_.experts()->hold(false);
}

bool Session::windows_beside() const { return m_.node_pair().beside > 0; }

// ---- the stops inside a pass

// Whether this pass stops for windows: so it runs block by block.
bool Session::pauses() const {
    if (m_.slots() < 2 || prompt_->routed()) return false;
    return master() ? windows_ != nullptr : worker() && m_.node_pair().open == this;
}

bool Session::pause(std::string& err) {
    // the card has caught up with the launches, so what a window writes (the common rows, its scratch) is no longer read
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the prompt failed";
        return false;
    }
    if (worker()) return serve_beside(err);
    const Beside on(*this);
    if ((*windows_)()) return true;
    err = "a window beside the read failed";
    return false;
}

// The worker: the other conversations' frames that have come, then the pass goes on. A frame that is not a window's (another
// read) waits for the pass's end.
bool Session::serve_beside(std::string& err) {
    Mistral5Model::NodePair& p = m_.node_pair();
    if (p.left || !p.link->readable(0)) return true;
    const Beside on(*this);
    const auto t0 = Clock::now();
    const double read_ms = std::chrono::duration<double, std::milli>(t0 - p.served).count();
    for (int wait = 0; p.link->readable(wait);) {
        platform::LinkFrame f;
        int32_t index = 0;
        if (!p.link->recv_head(f, err) || f.type == kNodeBye || f.bytes < sizeof index || !p.link->recv_body(&index, sizeof index, err) ||
            index < 0 || index >= (int32_t) p.sessions->size()) {
            if (err.empty()) err = "the link closed inside a read";
            return false;
        }
        Session* const s = static_cast<Session*>((*p.sessions)[(size_t) index].get());
        if (s == this || (f.type != kNodeDecode && f.type != kNodeDraftBegin && f.type != kNodeDraftEnd && f.type != kNodeCall)) {
            p.left = true;
            p.left_head = f;
            p.left_index = index;
            break;
        }
        if (!s->node_frame(*p.link, f, err)) return false;
        wait = f.type != kNodeDraftEnd ? kNextFrameUs : ms_since(t0) < kWindowShare * read_ms ? kNextWindowUs : 0;
    }
    p.served = Clock::now();
    return p.drafts_out(err);
}

// ---- the master's side

// The answer to the piece the worker is on; the other conversations' windows meanwhile.
model::Result Session::read_answer(platform::NodeLink& l) {
    std::deque<model::Result>& acks = m_.node_pair().acks;
    std::string err;
    while (acks.empty()) {
        if (windows_ && !l.readable(500)) {
            const Beside on(*this);
            if (!(*windows_)()) return {model::Status::Error, "mistral5: a window beside the read failed"};
            continue;
        }
        platform::LinkFrame f;
        model::Result r;
        if (!wait_frame(l, kNodeAck, f, err) || !recv_ack(l, f, r, err)) return {model::Status::Error, "mistral5: the link: " + err};
        acks.push_back(std::move(r));
    }
    model::Result r = std::move(acks.front());
    acks.pop_front();
    return r;
}

// The last piece of this session's read, left on the worker when prefill_chunk returned (`more`), is answered.
bool Session::read_settled(std::string& err) {
    Mistral5Model::NodePair& p = m_.node_pair();
    if (p.reader != this) return true;
    p.reader = nullptr;
    std::string e;
    platform::NodeLink* l = m_.node_link(e);
    const model::Result r = l ? read_answer(*l) : model::Result{model::Status::Error, "mistral5: " + e};
    if (r.ok()) return true;
    stale_ = true;
    err = r.message;
    return false;
}

void Session::end_prompt() {
    if (!read_more_) return;
    read_more_ = false;
    const NodeCall c{index_, kNodeCallReadOver, 0, 0, 0, 0, 0};
    std::string err;
    platform::NodeLink* l = m_.node_link(err);
    const platform::LinkPart part{&c, sizeof c};
    if (l) (void) l->send_parts(kNodeCall, &part, 1, err);
}

// A prompt read (tokens, or a picture's rows `embeds` on the host): this node's blocks a piece at a time, each piece's
// streams sent before the next one runs, so the worker runs a piece while this node runs the next. With several conversations a
// read comes in several calls (`more`): the last piece of one stays on the worker while the next call's first runs here.
model::Result Session::node_prefill(const int32_t* tokens, const float* embeds, int n_tokens, int64_t pos, const model::PrefillRequest* r) {
    if (stale_ && pos > 0) return stale();
    if (n_tokens < 1) return {model::Status::Error, "mistral5: an empty read"};
    if (pos + n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_tokens); !b.ok()) return b;
    std::string err;
    if (Session* s = m_.chain_owner()) s->chain_drop();
    platform::NodeLink* l = m_.node_link(err);
    if (!l) return {model::Status::Error, "mistral5: " + err};
    Mistral5Model::NodePair& p = m_.node_pair();
    struct Windows {
        const std::function<bool()>*& w;
        ~Windows() { w = nullptr; }
    } windows_scope{windows_};
    windows_ = r ? r->windows : nullptr;
    bool pending = p.reader == this && p.reader_end == pos;   // the piece before this call's
    if (p.reader && !pending)
        if (std::string e; !p.reader->read_settled(e)) basalt::log::warn("basalt node", "a read given up: %s", e.c_str());
    p.reader = nullptr;
    const bool more = pair_h_ != nullptr && r && r->more;
    read_more_ = more;
    bool opened = false;
    const auto open = [&]() -> model::Result {
        opened = true;
        const NodePrefill h{index_, n_tokens, tokens == nullptr, 0, pos};
        const platform::LinkPart parts[2] = {{&h, sizeof h}, {tokens, tokens ? (size_t) n_tokens * 4 : 0}};
        if (!l->send_parts(kNodePrefill, parts, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
        model::Result a = read_answer(*l);
        if (a.ok()) worker_backed_ = std::max<int64_t>(worker_backed_, pos + n_tokens);
        return a;
    };
    if (!pending)
        if (model::Result a = open(); !a.ok()) return a;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < n_tokens;) {
        if (r && r->stop && r->stop()) break;
        const int64_t at = pos + t0;
        int n = std::min(PromptPath::kMaxChunk, n_tokens - t0);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        node_at_ = at;
        if (!prefill_step(tokens ? tokens + t0 : nullptr, embeds ? embeds + (size_t) t0 * E : nullptr, n, at, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
        if (pending)
            if (model::Result a = read_answer(*l); !a.ok()) return a;
        pending = false;
        if (!opened)
            if (model::Result a = open(); !a.ok()) return a;
        const NodeStep st{index_, n, at, t0 + n == n_tokens, more};
        const platform::LinkPart parts[2] = {{&st, sizeof st}, {m_.node_rows(), (size_t) n * kStreams * E * 4}};
        if (!l->send_parts(kNodeStep, parts, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
        pending = true;
        if (tokens) hist_.insert(hist_.end(), tokens + t0, tokens + t0 + n);
        else hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
        done = t0;
        if (r && r->progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == n_tokens)) r->progress(t0);
    }
    head_rows_ = 0;
    if (done == n_tokens && more) {   // answered at the next call, or by this session's next frame (link)
        p.reader = this;
        p.reader_end = pos + n_tokens;
        stale_ = false;
        return {};
    }
    if (pending)
        if (model::Result a = read_answer(*l); !a.ok()) return a;
    if (done < n_tokens) {   // stopped
        if (!opened) return {};
        const NodeStep end{index_, done, pos, 1, 0};
        if (!l->send(kNodePrefillEnd, &end, sizeof end, err)) return {model::Status::Error, "mistral5: the link: " + err};
        if (model::Result a = read_answer(*l); !a.ok()) return a;
    }
    if (done == n_tokens) stale_ = false;
    if (prof_rows_ > 0) {
        basalt::log::info("basalt mistral5", "prompt prof (master): %lld rows: gdp %.0f ms, attention %.0f, mlp %.0f, experts %.0f, shared %.0f",
                          (long long) prof_rows_, prof_ms_[0], prof_ms_[1], prof_ms_[2], prof_ms_[3], prof_ms_[4]);
        prof_rows_ = 0;
        std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
    }
    return {};
}

// ---- the worker's side: a read's frames, their session's index read

bool Session::node_read_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err) {
    const size_t rest = (size_t) f.bytes - sizeof(int32_t);
    const int E = g_.n_embd;
    Mistral5Model::NodePair& p = m_.node_pair();
    const auto body = [&](void* dst, size_t bytes) { return bytes == 0 || l.recv_body(dst, bytes, err); };
    // the read is over, whole or not: the session goes on from its end
    const auto finish = [&](int rows, bool ok) {
        head_rows_ = 0;
        if (ok && rows == pf_n_) stale_ = false;
        feat_end(pf_tokens_.empty() ? nullptr : pf_tokens_.data(), ok ? rows : -1);
        if (prof_rows_ > 0) {
            basalt::log::info("basalt mistral5", "prompt prof: %lld rows: gdp %.0f ms, attention %.0f, mlp %.0f, experts %.0f, shared %.0f",
                              (long long) prof_rows_, prof_ms_[0], prof_ms_[1], prof_ms_[2], prof_ms_[3], prof_ms_[4]);
            prof_rows_ = 0;
            std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
        }
        pf_tokens_.clear();
    };
    if (f.type == kNodePrefill) {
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
        pf_windows_ = false;
        model::Result res;
        std::string e;
        if (stale_ && h.pos > 0) res = stale();
        else if (h.pos + h.n_tokens > m_.context()) res = {model::Status::Refused, "mistral5: the prompt runs past the context"};
        else res = ensured(h.pos + h.n_tokens);
        if (res.ok()) {
            stale_ = true;
            if (!settle(h.pos, e)) res = {model::Status::Error, "mistral5: " + e};
            hist_.resize((size_t) std::min<int64_t>(h.pos, (int64_t) hist_.size()));
            if (!h.pic) m_.draft_ctx(pf_tokens_.data(), h.n_tokens, -1, stream_);
            feat_begin(h.pos, h.pic ? fd_.cap + 1 : h.n_tokens);   // a picture's rows are not dumped
        }
        p.open = res.ok() ? this : nullptr;
        p.served = Clock::now();
        return send_ack(l, res, 0, err);
    }
    if (f.type == kNodePrefillEnd) {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        p.open = nullptr;
        model::Result res;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) res = {model::Status::Error, "mistral5: the prompt failed"};
        finish(h.rows, res.ok());
        return send_ack(l, res, 0, err);
    }
    NodeStep h{};
    const size_t hb = sizeof h - 4;
    if (rest < hb || !body((char*) &h + 4, hb)) return false;
    if (h.rows < 1 || h.rows > PromptPath::kMaxChunk || h.pos0 < pf_pos_ || h.pos0 + h.rows > pf_pos_ + pf_n_ ||
        rest != hb + (size_t) h.rows * kStreams * E * 4) {
        err = "a malformed piece of a read";
        return false;
    }
    if (!body(m_.node_rows(), (size_t) h.rows * kStreams * E * 4)) return false;
    const auto t0 = Clock::now();
    node_at_ = h.pos0;
    std::string e;
    bool ok = h.pos0 == pf_pos_ || settle(h.pos0, e);
    for (int done = 0; ok && done < h.rows;) {
        const int64_t at = h.pos0 + done;
        int n = h.rows - done;
        if (done > 0 && !settle(at, e)) {
            ok = false;
            break;
        }
        const int32_t* tk = pf_tokens_.empty() ? nullptr : pf_tokens_.data() + (at - pf_pos_);
        ok = prefill_step(tk, nullptr, n, at, pf_windows_, e);
        if (!ok) break;
        if (tk) hist_.insert(hist_.end(), tk, tk + n);
        else hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        done += n;
    }
    if (ok && cudaStreamSynchronize(stream_) != cudaSuccess) {
        ok = false;
        e = "the prompt failed";
    }
    if (h.last) finish(pf_n_, ok);
    if (!ok || (h.last && !h.more)) p.open = nullptr;
    const model::Result res = ok ? model::Result{} : model::Result{model::Status::Error, "mistral5: " + e};
    return send_ack(l, res, ms_since(t0), err);
}

}  // namespace basalt::models::mistral5
