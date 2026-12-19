// src/models/mistral5/session_node.cpp - Mistral 5 on two nodes (node.hpp, docs/architecture/two-node.md): the model's
// slice and link, the master session's calls through the link, and the worker's loop that runs them on its blocks.
#include "models/mistral5/node.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace basalt::models::mistral5 {

namespace {

// The MoE layer a two-node run cuts before when BASALT_NODE_CUT does not say: the worker also holds the head and the MTP
// block (whose experts all sit on its card), so the master takes one MoE layer more than half.
int default_cut(int n_moe) { return n_moe / 2 + 1; }

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

model::Result status_of(int32_t status, std::string msg) {
    model::Result r;
    r.status = (model::Status) status;
    r.message = std::move(msg);
    return r;
}

// The next frame, which must be of type `want`: the worker's error text otherwise (false, `err`).
bool wait_frame(platform::NodeLink& link, uint16_t want, platform::LinkFrame& f, std::string& err) {
    if (!link.recv_head(f, err)) return false;
    if (f.type == want) return true;
    if (f.type == kNodeError) {
        std::string t((size_t) f.bytes, '\0');
        if (f.bytes > 0 && !link.recv_body(t.data(), (size_t) f.bytes, err)) return false;
        err = "the worker: " + t;
        return false;
    }
    err = "the worker answered with a frame of type " + std::to_string(f.type) + " where " + std::to_string(want) + " was due";
    return false;
}

// An answer with a status and its message (kNodeAck): the status's result, or an Error when the link failed.
model::Result read_ack(platform::NodeLink& link, double* ms = nullptr) {
    platform::LinkFrame f;
    std::string err;
    NodeAck a{};
    if (!wait_frame(link, kNodeAck, f, err) || f.bytes < sizeof a || !link.recv_body(&a, sizeof a, err))
        return {model::Status::Error, "mistral5: the link: " + (err.empty() ? std::string("a short answer") : err)};
    std::string msg((size_t) a.msg_bytes, '\0');
    if (a.msg_bytes > 0 && !link.recv_body(msg.data(), msg.size(), err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (ms) *ms = a.ms;
    return status_of(a.status, msg);
}

bool send_ack(platform::NodeLink& link, const model::Result& r, double ms, std::string& err) {
    const NodeAck a{(int32_t) r.status, (int32_t) r.message.size(), (float) ms, 0.f};
    const platform::LinkPart parts[2] = {{&a, sizeof a}, {r.message.data(), r.message.size()}};
    return link.send_parts(kNodeAck, parts, 2, err);
}

}  // namespace

// ---- the model's side

// This node's blocks (geometry.hpp): BASALT_NODE_ROLE master or worker, BASALT_NODE_CUT the first MoE layer of the
// worker. The geometry keeps this node's blocks only, their MoE layers renumbered from 0 (the MTP block's experts last on
// the worker), and the experts' layout its layers'.
bool Mistral5Model::node_slice(std::string& err) {
    const char* role = std::getenv("BASALT_NODE_ROLE");
    if (role == nullptr || *role == '\0') return true;
    const std::string r = role;
    node_role_ = r == "master" ? 1 : r == "worker" ? 2 : 0;
    if (node_role_ == 0) {
        err = "BASALT_NODE_ROLE=" + r + ": master or worker";
        return false;
    }
    Geometry& g = pack_.geo;
    full_blocks_ = (int) g.blocks.size();
    full_moe_ = g.n_moe;
    const char* c = std::getenv("BASALT_NODE_CUT");
    cut_moe_ = c != nullptr && *c ? std::atoi(c) : default_cut(full_moe_);
    if (cut_moe_ < 1 || cut_moe_ >= full_moe_) {
        err = "BASALT_NODE_CUT=" + std::to_string(cut_moe_) + ": a MoE layer from 1 to " + std::to_string(full_moe_ - 1);
        return false;
    }
    cut_block_ = -1;
    for (int i = 0; i < full_blocks_ && cut_block_ < 0; ++i)
        if (g.blocks[(size_t) i].moe == cut_moe_) cut_block_ = i;
    if (cut_block_ < 1) {
        err = "the cut's MoE layer has no block";
        return false;
    }
    std::vector<Block> local;
    if (node_role_ == 1) {
        local.assign(g.blocks.begin(), g.blocks.begin() + cut_block_);
        pack_.experts.resize((size_t) cut_moe_);   // the MTP block's experts are the worker's
    } else {
        local.assign(g.blocks.begin() + cut_block_, g.blocks.end());
        for (Block& b : local)
            if (b.moe >= 0) b.moe -= cut_moe_;
        pack_.experts.erase(pack_.experts.begin(), pack_.experts.begin() + cut_moe_);
    }
    g.blocks = std::move(local);
    g.n_moe = node_role_ == 1 ? cut_moe_ : full_moe_ - cut_moe_;
    return true;
}

std::string Mistral5Model::node_hello(const char* role) const {
    const size_t slash = path_.find_last_of('/');
    uint64_t size = 0;
    if (FILE* f = std::fopen(path_.c_str(), "rb")) {
        if (fseeko(f, 0, SEEK_END) == 0) size = (uint64_t) ftello(f);
        std::fclose(f);
    }
    // BASALT_NODE_PACK_ID: one name for two node packs (Flash's: each holds its own half), in place of the file's
    const char* id = std::getenv("BASALT_NODE_PACK_ID");
    const std::string pack = id != nullptr && *id ? std::string(id)
                                                  : (slash == std::string::npos ? path_ : path_.substr(slash + 1)) + ":" + std::to_string(size);
    return std::string("basalt node 1 mistral5 ") + role + " pack=" + pack + " blocks=" + std::to_string(full_blocks_) +
           " cut=" + std::to_string(cut_moe_) + " n_embd=" + std::to_string(pack_.geo.n_embd) + " context=" + std::to_string(ctx_) +
           " drafts=" + std::to_string(drafts_) + " lookup=" + std::to_string(lookup_rows_);
}

platform::NodeLink* Mistral5Model::node_link(std::string& err) const {
    if (node_link_) return node_link_.get();
    const char* peer = std::getenv("BASALT_NODE_PEER");
    std::string host;
    int port = 0;
    if (!platform::parse_host_port(peer != nullptr && *peer ? peer : "10.0.0.2:8092", host, port)) {
        err = "BASALT_NODE_PEER is HOST:PORT, the worker's address";
        return nullptr;
    }
    platform::LinkOptions lo;
    lo.spin_us = 200;
    lo.timeout_ms = 600000;
    lo.idle_ping_ms = 60000;   // between requests: a relay on the way (an Olares app's exposed port) drops a quiet link
    std::string hello, lerr;
    const auto t0 = std::chrono::steady_clock::now();
    for (int tries = 0;; ++tries) {   // the worker listens once its own load is done
        node_link_ = platform::NodeLink::connect(host, port, lo, node_hello("master"), hello, lerr);
        if (node_link_) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(30)) {
            err = "no worker at " + host + ":" + std::to_string(port) + " after 30 minutes: " + lerr;
            return nullptr;
        }
        if (tries % 15 == 0) basalt::log::info("basalt node", "waiting for the worker at %s:%d (%s)", host.c_str(), port, lerr.c_str());
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    if (hello != node_hello("worker")) {
        err = "the worker at " + host + ":" + std::to_string(port) + " does not hold this run's other half: it says '" + hello +
              "', expected '" + node_hello("worker") + "'";
        node_link_.reset();
        return nullptr;
    }
    basalt::log::info("basalt node", "master: blocks 0-%d here, %d-%d, the head and the drafter on %s:%d", cut_block_ - 1, cut_block_,
                      full_blocks_ - 1, host.c_str(), port);
    return node_link_.get();
}

int Mistral5Model::node_serve(std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (node_role_ != 2) return -1;
    const char* at = std::getenv("BASALT_NODE_LISTEN");
    std::string host, lerr;
    int port = 0;
    if (!platform::parse_host_port(at != nullptr && *at ? at : "0.0.0.0:8092", host, port)) {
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
    lo.wake_fd = listener->fd();   // a master that comes back takes the link over
    std::printf("INFO node worker ready on %s:%d\n", host.c_str(), listener->port());
    std::fflush(stdout);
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
        uint64_t frames = 0;
        for (;;) {
            platform::LinkFrame f;
            if (!link->recv_head(f, lerr)) {
                basalt::log::warn("basalt node", "worker: %s (after %llu frames)", lerr.c_str(), (unsigned long long) frames);
                break;
            }
            if (f.type == kNodeBye) break;
            int32_t index = 0;   // every frame's payload starts with its session's index
            std::string err;
            if (f.bytes < sizeof index || !link->recv_body(&index, sizeof index, lerr) || index < 0 || index >= (int) sessions.size()) {
                basalt::log::error("basalt node", "worker: a frame that is not this run's, closing");
                break;
            }
            if (!static_cast<Session*>(sessions[(size_t) index].get())->node_frame(*link, f, err)) {
                basalt::log::error("basalt node", "worker: %s, closing", err.c_str());
                break;
            }
            ++frames;
        }
        if (tier_) tier_->report("node");
        if (experts_) experts_->report_layers();
    }
}

// ---- the master's session: its calls through the link

platform::NodeLink* Session::link(std::string& err) {
    platform::NodeLink* l = m_.node_link(err);
    if (!l) err = "mistral5: " + err;
    return l;
}

// A window: this node's blocks over its rows (their streams to the page-locked rows), then the worker's blocks, head and
// draw over the link. The window's rows on this side settle as the worker's do: by the next call's position.
model::Result Session::node_decode(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const auto t0c = std::chrono::steady_clock::now();
    node_at_ = r.pos;
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!forward(r.tokens + t0, n, r.pos + t0, 0, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    front_ms_ += ms_since(t0c);
    const int E = g_.n_embd;
    const NodeDecode h{0, r.n_tokens, r.pos, r.row_tokens != nullptr, r.next_token != nullptr, r.logits != nullptr, r.sampling != nullptr,
                       r.history != nullptr ? r.history_len : 0, 0};
    const auto t1 = std::chrono::steady_clock::now();
    const platform::LinkPart parts[5] = {
        {&h, sizeof h},
        {r.tokens, (size_t) r.n_tokens * 4},
        {r.sampling, r.sampling ? sizeof(kernels::SamplerParams) : 0},
        {r.history, r.history ? (size_t) r.n_tokens * r.history_len * 4 : 0},
        {m_.node_rows(), (size_t) r.n_tokens * kStreams * E * 4}};
    platform::LinkFrame f;
    NodeDecodeReply rep{};
    if (!l->send_parts(kNodeDecode, parts, 5, err) || !wait_frame(*l, kNodeDecodeReply, f, err) || f.bytes < sizeof rep ||
        !l->recv_body(&rep, sizeof rep, err))
        return {model::Status::Error, "mistral5: the link: " + err};
    if (rep.status != (int32_t) model::Status::Ok) {
        std::string msg((size_t) rep.msg_bytes, '\0');
        if (rep.msg_bytes > 0 && !l->recv_body(msg.data(), msg.size(), err)) return {model::Status::Error, "mistral5: the link: " + err};
        // the worker left its state as it was: so does this side (a window writes no kept state, its rows settle later)
        win_rows_ = 0;
        win_pos_ = r.pos;
        stale_ = false;
        return status_of(rep.status, msg);
    }
    std::vector<int32_t> picks((size_t) rep.n_picks);
    if (!l->recv_body(picks.data(), picks.size() * 4, err) ||
        (rep.has_logits && !l->recv_body(r.logits, (size_t) g_.n_vocab * 4, err)))
        return {model::Status::Error, "mistral5: the link: " + err};
    link_ms_ += ms_since(t1) - rep.worker_ms;
    worker_ms_ += rep.worker_ms;
    ++node_windows_;
    if (r.row_tokens) std::copy(picks.begin(), picks.end(), r.row_tokens);
    if (r.next_token && !picks.empty()) *r.next_token = picks.back();
    head_rows_ = r.row_tokens ? r.n_tokens : 1;
    stale_ = false;
    if (node_windows_ % 2000 == 0)
        basalt::log::info("basalt node", "master: %llu windows, %.2f ms each here, %.2f ms on the worker, %.2f ms on the link",
                          (unsigned long long) node_windows_, front_ms_ / (double) node_windows_, worker_ms_ / (double) node_windows_,
                          link_ms_ / (double) node_windows_);
    return {};
}

// A prompt read (tokens, or a picture's rows `embeds` on the host): this node's blocks a piece at a time, each piece's
// streams sent before the next one runs, so the worker runs a piece while this node runs the next.
model::Result Session::node_prefill(const int32_t* tokens, const float* embeds, int n_tokens, int64_t pos, const model::PrefillRequest* r) {
    if (stale_ && pos > 0) return stale();
    if (n_tokens < 1) return {model::Status::Error, "mistral5: an empty read"};
    if (pos + n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_tokens); !b.ok()) return b;
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    const NodePrefill h{0, n_tokens, tokens == nullptr, 0, pos};
    const platform::LinkPart open[2] = {{&h, sizeof h}, {tokens, tokens ? (size_t) n_tokens * 4 : 0}};
    if (!l->send_parts(kNodePrefill, open, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (model::Result a = read_ack(*l); !a.ok()) return a;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    int done = 0;
    bool windows = false, pending = false;
    const auto wait = [&]() -> model::Result {
        pending = false;
        return read_ack(*l);
    };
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
            if (model::Result a = wait(); !a.ok()) return a;
        const NodeStep st{0, n, at};
        const platform::LinkPart parts[2] = {{&st, sizeof st}, {m_.node_rows(), (size_t) n * kStreams * E * 4}};
        if (!l->send_parts(kNodeStep, parts, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
        pending = true;
        if (tokens) hist_.insert(hist_.end(), tokens + t0, tokens + t0 + n);
        else hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
        done = t0;
        if (r && r->progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == n_tokens)) r->progress(t0);
    }
    if (pending)
        if (model::Result a = wait(); !a.ok()) return a;
    const NodeStep end{0, done, pos};
    if (!l->send(kNodePrefillEnd, &end, sizeof end, err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (model::Result a = read_ack(*l); !a.ok()) return a;
    head_rows_ = 0;
    if (done == n_tokens) stale_ = false;
    if (prof_rows_ > 0) {
        basalt::log::info("basalt mistral5", "prompt prof (master): %lld rows: gdp %.0f ms, attention %.0f, mlp %.0f, experts %.0f, shared %.0f",
                          (long long) prof_rows_, prof_ms_[0], prof_ms_[1], prof_ms_[2], prof_ms_[3], prof_ms_[4]);
        prof_rows_ = 0;
        std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
    }
    return {};
}

// One of the head's or the cells' calls: the reply's floats to `out` (at most `out_n`), its token and value when given.
model::Result Session::node_call(const NodeCall& c, const platform::LinkPart* payload, size_t n_payload, void* out, uint64_t out_bytes,
                                 int32_t* token, int64_t* value, bool answer, std::vector<uint8_t>* out_vec) {
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    std::vector<platform::LinkPart> parts;
    parts.push_back({&c, sizeof c});
    for (size_t i = 0; i < n_payload; ++i) parts.push_back(payload[i]);
    if (!l->send_parts(kNodeCall, parts.data(), parts.size(), err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (!answer) return {};
    platform::LinkFrame f;
    NodeCallReply rep{};
    if (!wait_frame(*l, kNodeCallReply, f, err) || f.bytes < sizeof rep || !l->recv_body(&rep, sizeof rep, err))
        return {model::Status::Error, "mistral5: the link: " + err};
    if (out_vec) {
        out_vec->resize((size_t) rep.bytes);
        out = out_vec->data();
        out_bytes = rep.bytes;
    }
    if (rep.bytes > out_bytes) return {model::Status::Error, "mistral5: the worker answered more bytes than asked"};
    if (rep.bytes > 0 && !l->recv_body(out, (size_t) rep.bytes, err)) return {model::Status::Error, "mistral5: the link: " + err};
    std::string msg((size_t) rep.msg_bytes, '\0');
    if (rep.msg_bytes > 0 && !l->recv_body(msg.data(), msg.size(), err)) return {model::Status::Error, "mistral5: the link: " + err};
    if (token) *token = rep.token;
    if (value) *value = rep.value;
    return status_of(rep.status, msg);
}

model::Result Session::node_draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_sent_ = false;
    if (m_.drafts() == 0) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    const NodeDraft d{0, anchor, n, 0, pos};
    if (!l->send(kNodeDraftBegin, &d, sizeof d, err)) return {model::Status::Error, "mistral5: the link: " + err};
    draft_sent_ = true;
    return {};
}

model::Result Session::node_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (m_.drafts() == 0) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (!draft_sent_) return {};
    draft_sent_ = false;
    std::string err;
    platform::NodeLink* l = link(err);
    if (!l) return {model::Status::Error, err};
    const NodeDraft d{0, 0, max_n, 0, 0};
    platform::LinkFrame f;
    NodeDraftReply rep{};
    if (!l->send(kNodeDraftEnd, &d, sizeof d, err) || !wait_frame(*l, kNodeDraftReply, f, err) || f.bytes < sizeof rep ||
        !l->recv_body(&rep, sizeof rep, err))
        return {model::Status::Error, "mistral5: the link: " + err};
    if (rep.n < 0 || rep.n > max_n || f.bytes != sizeof rep + (size_t) rep.n * 8) return {model::Status::Error, "mistral5: a malformed draft answer"};
    if (rep.n > 0 && (!l->recv_body(ids, (size_t) rep.n * 4, err) || !l->recv_body(conf, (size_t) rep.n * 4, err)))
        return {model::Status::Error, "mistral5: the link: " + err};
    n = rep.n;
    return status_of(rep.status, rep.status == (int32_t) model::Status::Ok ? "" : "mistral5: the worker's drafter failed");
}

// ---- the worker's session: the master's frames run on this node's blocks

bool Session::node_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err) {
    const size_t rest = (size_t) f.bytes - sizeof(int32_t);   // the session's index was read
    const int E = g_.n_embd, V = g_.n_vocab;
    const auto body = [&](void* dst, size_t bytes) { return bytes == 0 || l.recv_body(dst, bytes, err); };
    switch (f.type) {
    case kNodeDecode: {
        NodeDecode h{};
        const size_t hb = sizeof h - 4;
        if (rest < hb || !body((char*) &h + 4, hb)) return false;
        const size_t want = hb + (size_t) h.n_tokens * 4 + (h.has_sampling ? sizeof(kernels::SamplerParams) : 0) +
                            (size_t) h.n_tokens * h.hist_len * 4 + (size_t) h.n_tokens * kStreams * E * 4;
        if (h.n_tokens < 1 || h.n_tokens > PromptPath::kMaxChunk || h.hist_len < 0 || rest != want) {
            err = "a malformed window";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> tokens((size_t) h.n_tokens), hist((size_t) h.n_tokens * h.hist_len), picks((size_t) h.n_tokens);
        kernels::SamplerParams sp;
        if (!body(tokens.data(), tokens.size() * 4) || (h.has_sampling && !body(&sp, sizeof sp)) || !body(hist.data(), hist.size() * 4) ||
            !body(m_.node_rows(), (size_t) h.n_tokens * kStreams * E * 4))
            return false;
        // the master's device pointers mean nothing here: what a draw reads of the device is this session's own
        sp.row_offsets = nullptr, sp.logit_bias = nullptr, sp.allow_mask = nullptr, sp.top_ids = nullptr, sp.drafts = nullptr;
        sp.q_ids = nullptr, sp.q_p = nullptr, sp.n_drawn = 0, sp.draw_drafts = false;
        std::vector<float> logits(h.want_logits ? (size_t) V : 0);
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = tokens.data();
        r.n_tokens = h.n_tokens;
        r.pos = h.pos;
        r.next_token = h.want_next ? &next : nullptr;
        r.row_tokens = h.want_rows ? picks.data() : nullptr;
        r.logits = h.want_logits ? logits.data() : nullptr;
        r.sampling = h.has_sampling ? &sp : nullptr;
        r.history = h.hist_len > 0 ? hist.data() : nullptr;
        r.history_len = h.hist_len;
        node_at_ = h.pos;
        const model::Result res = decode_window(r);
        NodeDecodeReply rep{};
        rep.status = (int32_t) res.status;
        rep.worker_ms = (float) ms_since(t0);
        if (!res.ok()) {
            rep.msg_bytes = (int32_t) res.message.size();
            const platform::LinkPart parts[2] = {{&rep, sizeof rep}, {res.message.data(), res.message.size()}};
            return l.send_parts(kNodeDecodeReply, parts, 2, err);
        }
        if (!h.want_rows) picks.assign(h.want_next ? 1 : 0, next);
        rep.n_picks = (int32_t) picks.size();
        rep.has_logits = h.want_logits;
        const platform::LinkPart parts[3] = {{&rep, sizeof rep}, {picks.data(), picks.size() * 4}, {logits.data(), logits.size() * 4}};
        return l.send_parts(kNodeDecodeReply, parts, 3, err);
    }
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
        return send_ack(l, res, 0, err);
    }
    case kNodeStep: {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest < hb || !body((char*) &h + 4, hb)) return false;
        if (h.rows < 1 || h.rows > PromptPath::kMaxChunk || h.pos0 < pf_pos_ || h.pos0 + h.rows > pf_pos_ + pf_n_ ||
            rest != hb + (size_t) h.rows * kStreams * E * 4) {
            err = "a malformed piece of a read";
            return false;
        }
        if (!body(m_.node_rows(), (size_t) h.rows * kStreams * E * 4)) return false;
        const auto t0 = std::chrono::steady_clock::now();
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
        const model::Result res = ok ? model::Result{} : model::Result{model::Status::Error, "mistral5: " + e};
        return send_ack(l, res, ms_since(t0), err);
    }
    case kNodePrefillEnd: {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        head_rows_ = 0;
        model::Result res;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) res = {model::Status::Error, "mistral5: the prompt failed"};
        else if (h.rows == pf_n_) stale_ = false;
        feat_end(pf_tokens_.empty() ? nullptr : pf_tokens_.data(), res.ok() ? h.rows : -1);
        if (prof_rows_ > 0) {
            basalt::log::info("basalt mistral5", "prompt prof: %lld rows: gdp %.0f ms, attention %.0f, mlp %.0f, experts %.0f, shared %.0f",
                              (long long) prof_rows_, prof_ms_[0], prof_ms_[1], prof_ms_[2], prof_ms_[3], prof_ms_[4]);
            prof_rows_ = 0;
            std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
        }
        pf_tokens_.clear();
        return send_ack(l, res, 0, err);
    }
    case kNodeDraftBegin: {
        NodeDraft h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        draft_status_ = draft_begin(h.anchor, h.pos, h.n);
        return true;
    }
    case kNodeDraftEnd: {
        NodeDraft h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        const int max_n = std::clamp(h.n, 0, kMaxDrafts);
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
    case kNodeCall: {
        NodeCall c{};
        const size_t hb = sizeof c - 4;
        if (rest < hb || !body((char*) &c + 4, hb)) return false;
        const size_t more = rest - hb;
        std::vector<uint8_t> payload(more);
        if (!body(payload.data(), more)) return false;
        model::Result res;
        std::vector<float> out;
        std::vector<uint8_t> raw;   // a state's or the cells' bytes
        int32_t token = -1;
        int64_t value = 0;
        const size_t mask_words = ((size_t) V + 31) / 32;
        switch (c.op) {
        case kNodeCallBias:
            res = more == (c.a ? (size_t) V * 4 : 0) ? set_logit_bias(c.a ? (const float*) payload.data() : nullptr)
                                                       : model::Result{model::Status::Error, "mistral5: a malformed bias"};
            break;
        case kNodeCallResample: {
            const size_t need = (c.b ? mask_words * 4 : 0) + (c.c ? (size_t) V * 4 : 0);
            if (more != need) {
                res = {model::Status::Error, "mistral5: a malformed redraw"};
                break;
            }
            const uint32_t* mask = c.b ? (const uint32_t*) payload.data() : nullptr;
            const float* bias = c.c ? (const float*) (payload.data() + (c.b ? mask_words * 4 : 0)) : nullptr;
            res = resample_row(c.a, mask, bias, token);
            break;
        }
        case kNodeCallLogprobs:
            if (c.b < 1 || more != (size_t) c.b * 4) {
                res = {model::Status::Error, "mistral5: a malformed log-probability call"};
                break;
            }
            out.resize((size_t) c.b * kernels::kLogprobStride);
            res = row_logprobs(c.a, c.b, (const int32_t*) payload.data(), c.c, out.data());
            break;
        case kNodeCallLogits:
            out.resize((size_t) V);
            res = copy_logits(c.a, out.data());
            break;
        case kNodeCallHistory:
            res = set_history((const int32_t*) payload.data(), (int64_t) (more / 4));
            break;
        case kNodeCallKvBack: res = kv_back(c.pos); break;
        case kNodeCallKvTrim: kv_trim(c.pos); return true;   // no answer
        case kNodeCallLowMemory: res = set_low_memory(c.a != 0, value); break;
        case kNodeCallRunningBytes: value = (int64_t) running_bytes(); break;
        case kNodeCallRunningSave:
        case kNodeCallRunningRestore: {
            core::RunningState st;
            const bool save = c.op == kNodeCallRunningSave;
            res = running_state(c.pos, save, st);
            if (!res.ok()) break;
            if (!save && more != st.regions_bytes()) {
                res = {model::Status::Error, "mistral5: a running state of another size"};
                break;
            }
            if (save) raw.resize(st.regions_bytes());
            size_t at = 0;
            for (const core::DeviceRegion& rg : st.regions) {
                if (save) cudaMemcpyAsync(raw.data() + at, rg.dev, rg.bytes, cudaMemcpyDeviceToHost, stream_);
                else cudaMemcpyAsync(rg.dev, payload.data() + at, rg.bytes, cudaMemcpyHostToDevice, stream_);
                at += rg.bytes;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                res = {model::Status::Error, "mistral5: copying the running state failed"};
                raw.clear();
                break;
            }
            if (!save) res = running_restored(c.pos, nullptr);
            break;
        }
        case kNodeCallCellsSave: {
            std::vector<core::ConversationKv> kv;
            res = save_cells(kv, c.pos);
            if (!res.ok()) break;
            raw.resize(kv[0].k.size());
            if (!kv[0].k.visit(0, raw.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    std::memcpy(raw.data() + at, p, n);
                    return true;
                }))
                res = {model::Status::Error, "mistral5: reading the cells failed"};
            break;
        }
        case kNodeCallCellsRestore: {
            core::ConversationKv k;
            k.format = 0x4d35;
            k.page_size = 1;
            k.cells = c.pos;
            k.head_dim = c.pos > 0 ? (int64_t) (more / (size_t) c.pos) : 0;
            k.k.resize_for_overwrite(more);
            (void) k.k.visit(0, more, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, payload.data() + at, n);
                return true;
            });
            res = restore_local(k, c.pos);
            break;
        }
        default: err = "a call this worker does not know"; return false;
        }
        if (!res.ok()) out.clear(), raw.clear();
        const uint64_t bytes = out.size() * 4 + raw.size();
        const NodeCallReply rep{(int32_t) res.status, token, value, bytes, (int32_t) res.message.size(), 0};
        const platform::LinkPart parts[4] = {{&rep, sizeof rep}, {out.data(), out.size() * 4}, {raw.data(), raw.size()},
                                             {res.message.data(), res.message.size()}};
        return l.send_parts(kNodeCallReply, parts, 4, err);
    }
    default: err = "a frame of type " + std::to_string(f.type) + " this worker does not know"; return false;
    }
}

}  // namespace basalt::models::mistral5
