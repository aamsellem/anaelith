// src/models/mistral5/session_node_pair.cpp - two conversations at once on two nodes (docs/architecture/two-node.md, "Two
// conversations"): the server's split pipeline (program/serve/batch_round.cpp) over the link. A window's stage 0 is the
// master's blocks, on the serving thread; its stage 1 is the exchange with the worker (the frame out, the picks back), on
// the pipeline's thread, while the serving thread runs the other conversation's stage 0. The worker runs its frames in order,
// but for the drafts after a window: asked for before the other conversation's window leaves, they are made beside it.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/node_answers.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/log.hpp"

namespace basalt::models::mistral5 {

model::Result Session::decode_batch_stage0(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) {
    if (!pair_h_) return model::BatchSession::decode_batch_stage0(peers, reqs, n);
    if (n != 1 || peers[0] != this || reqs[0].n_tokens < 1 || reqs[0].n_tokens > kRows)
        return {model::Status::Error, "mistral5: a two-node window is one conversation's, of at most " + std::to_string(kRows) + " rows"};
    drop_ahead(__func__);   // left by a conversation that ran alone until now, as an open read: nothing else is on the link
    if (Session* s = m_.node_pair().ahead)
        if (std::string e; !s->read_closed(e)) {
            if (s == this) return {model::Status::Error, e};
            basalt::log::warn("basalt node", "a read left open: %s", e.c_str());
        }
    (void) m_.lone_window(nullptr);
    cut_h_ = pair_h_;
    const model::Result r = node_front(reqs[0]);
    cut_h_ = nullptr;
    if (r.ok()) ++m_.node_pair().staged;
    return r;
}

model::Result Session::decode_batch_stage1(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) {
    if (!pair_h_) return model::BatchSession::decode_batch_stage1(peers, reqs, n);
    struct Out {   // answered or failed: nothing waits for this window's reads any more
        std::atomic<int>& n;
        ~Out() { --n; }
    } out{m_.node_pair().staged};
    const std::lock_guard<std::recursive_mutex> turn(m_.link_mu());
    std::string err;
    platform::NodeLink* l = m_.node_link(err);
    if (!l || !node_send(*l, reqs[0], pair_h_, err)) {
        owed_all(nullptr, err);
        return {model::Status::Error, "mistral5: the link: " + err};
    }
    owed_all(l, err);   // the drafts asked for before this window answer before it
    return node_recv_window(*l, reqs[0], false);
}

// The rows each window keeps, known here before the conversation's next call: the experts' recency learns them while the
// other conversation's window runs.
model::Result Session::decode_kept(model::ModelSession* const* peers, const int* kept, int n) {
    for (int i = 0; pair_h_ && i < n; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        if (s->win_rows_ > 0 && !s->chain_.pending) m_.experts()->settle_rows(s->win_row0_, std::min(kept[i], s->win_rows_), s);
    }
    return {};
}

// ---- the drafter, on the master

// Asked for with the other conversation's window past its stage 0, the drafts are not waited for: the worker makes them beside
// that window, whose reader reads them first.
model::Result Session::node_draft_begin(int32_t anchor, int64_t pos, int n) {
    const std::lock_guard<std::recursive_mutex> turn(m_.link_mu());
    draft_sent_ = false;
    if (m_.drafts() == 0) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    draft_ahead_ = pair_h_ && m_.node_pair().staged.load() > 0;
    const NodeDraft d{index_, anchor, n, draft_ahead_, pos};
    if (!l->send(kNodeDraftBegin, &d, sizeof d, err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (draft_ahead_) {
        const NodeDraft e{index_, 0, kMaxDrafts, 1, 0};
        if (!l->send(kNodeDraftEnd, &e, sizeof e, err)) return {model::Status::Error, "mistral5: the link: " + err};
        const std::lock_guard<std::mutex> lk(m_.node_pair().mu);
        owed_ = {};
        m_.node_pair().owed.push_back(this);
    }
    draft_sent_ = true;
    return {};
}

model::Result Session::node_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (m_.drafts() == 0) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (!draft_sent_) return {};
    draft_sent_ = false;
    std::string err;
    if (draft_ahead_) {
        std::unique_lock<std::mutex> lk(m_.node_pair().mu);
        m_.node_pair().cv.wait(lk, [&] { return owed_.ready; });
    } else {
        const std::lock_guard<std::recursive_mutex> turn(m_.link_mu());
        platform::NodeLink* l = link(err);
        if (!l) return {model::Status::Error, err};
        const NodeDraft d{index_, 0, max_n, 0, 0};
        if (!l->send(kNodeDraftEnd, &d, sizeof d, err)) return {model::Status::Error, "mistral5: the link: " + err};
        owed_ = {};
        owed_read(*l);
    }
    if (!owed_.res.ok()) return owed_.res;
    n = std::min(owed_.n, max_n);
    std::copy(owed_.ids, owed_.ids + n, ids);
    std::copy(owed_.conf, owed_.conf + n, conf);
    return {};
}

// A chain's answer off the link.
void Session::owed_read(platform::NodeLink& l) {
    std::string err;
    platform::LinkFrame f;
    NodeDraftReply rep{};
    const auto broken = [&](const std::string& e) { owed_.res = {model::Status::Error, "mistral5: " + e}; };
    read_meanwhile(l);
    if (!wait_frame(l, kNodeDraftReply, f, err, &m_.node_pair().acks) || f.bytes < sizeof rep || !l.recv_body(&rep, sizeof rep, err)) return broken("the link: " + err);
    if (rep.n < 0 || rep.n > kMaxDrafts || f.bytes != sizeof rep + (size_t) rep.n * 8) return broken("a malformed draft answer");
    if (rep.n > 0 && (!l.recv_body(owed_.ids, (size_t) rep.n * 4, err) || !l.recv_body(owed_.conf, (size_t) rep.n * 4, err)))
        return broken("the link: " + err);
    owed_.n = rep.n;
    if (rep.status != (int32_t) model::Status::Ok) owed_.res = {(model::Status) rep.status, "mistral5: the worker's drafter failed"};
}

// Every chain asked for ahead: its answer read (`l` null: failed with `err`) and handed to the serving thread.
void Session::owed_all(platform::NodeLink* l, const std::string& err) {
    Mistral5Model::NodePair& p = m_.node_pair();
    std::vector<Session*> of;
    {
        const std::lock_guard<std::mutex> lk(p.mu);
        of.swap(p.owed);
    }
    for (Session* s : of) {
        if (l) s->owed_read(*l);
        else s->owed_.res = {model::Status::Error, "mistral5: the link: " + err};
        const std::lock_guard<std::mutex> lk(p.mu);
        s->owed_.ready = true;
        p.cv.notify_all();
    }
}

// ---- the drafter beside a window, on the worker

bool Mistral5Model::NodePair::init(size_t row_bytes, std::string& err) {
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreateWithFlags(&settled, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&join, cudaEventDisableTiming) == cudaSuccess &&
        cudaHostAlloc((void**) &rows, row_bytes, cudaHostAllocDefault) == cudaSuccess)
        return true;
    err = "cannot create the drafter's stream";
    return false;
}

Mistral5Model::NodePair::~NodePair() {
    if (drafts.joinable()) drafts.join();
    for (cudaEvent_t e : {settled, fork, join})
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : {stream, side})
        if (s) cudaStreamDestroy(s);
    if (rows) cudaFreeHost(rows);
}

bool Mistral5Model::NodePair::drafts_out(std::string& err) {
    if (drafts.joinable()) drafts.join();
    if (drafts_err.empty()) return true;
    err = drafts_err;
    drafts_err.clear();
    return false;
}

bool Session::drafts_beside() const {
    return m_.node_pair().stream != nullptr && m_.mtp_experts() != nullptr && !m_.experts()->draft_ram_step0();
}

// The chain on the pair's streams, after this conversation's rows settled on the common one: the next window there reads and
// writes nothing of it.
model::Result Session::draft_beside(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    Mistral5Model::NodePair& p = m_.node_pair();
    cudaEventRecord(p.settled, stream_);
    struct Swap {
        Session& s;
        Mistral5Model::NodePair& p;
        Swap(Session& a, Mistral5Model::NodePair& b) : s(a), p(b) { flip(); }
        ~Swap() { flip(); }
        void flip() { std::swap(s.stream_, p.stream), std::swap(s.side_, p.side), std::swap(s.fork_ev_, p.fork), std::swap(s.join_ev_, p.join); }
    } on(*this, p);
    cudaStreamWaitEvent(stream_, p.settled, 0);
    return draft_launch(anchor, pos, n, true);
}

// A chain's drafts to the master. A chain made beside a window is waited for on its own stream, by a thread of its own.
bool Session::draft_reply(platform::NodeLink& l, int max_n, std::string& err) {
    int32_t ids[kMaxDrafts] = {};
    float conf[kMaxDrafts] = {};
    int n = 0;
    model::Result res = draft_status_;
    if (res.ok()) res = draft_end(ids, conf, max_n, n, DraftNeed{});
    if (!res.ok()) n = 0;
    draft_status_ = {};
    const NodeDraftReply rep{(int32_t) res.status, n};
    const platform::LinkPart parts[3] = {{&rep, sizeof rep}, {ids, (size_t) n * 4}, {conf, (size_t) n * 4}};
    return l.send_parts(kNodeDraftReply, parts, 3, err);
}

}  // namespace basalt::models::mistral5
