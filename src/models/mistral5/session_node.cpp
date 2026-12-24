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
    return "basalt node " + std::to_string(kNodeProtocol) + " mistral5 " + role + " pack=" + pack + " blocks=" + std::to_string(full_blocks_) +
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
        for (auto& s : sessions) static_cast<Session*>(s.get())->node_opened();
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

void Session::drop_ahead(const char* by) {
    if (!chain_.pending) return;
    if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", by);
    chain_drop();
}

platform::NodeLink* Session::link(std::string& err) {
    drop_ahead(__func__);   // anything else the server asks: the window run ahead goes
    platform::NodeLink* l = m_.node_link(err);
    if (!l) err = "mistral5: " + err;
    return l;
}

// A window: this node's blocks over its rows (their streams to the page-locked rows), then the worker's blocks, head and
// draw over the link. The window's rows on this side settle as the worker's do: by the next call's position.
model::Result Session::node_decode(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (chain_.pending) {   // a window run ahead is out: its answer when it is this one (dropped otherwise)
        model::Result res;
        if (chain_take(r, res)) return res;
    }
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
    const platform::LinkPart parts[5] = {
        {&h, sizeof h},
        {r.tokens, (size_t) r.n_tokens * 4},
        {r.sampling, r.sampling ? sizeof(kernels::SamplerParams) : 0},
        {r.history, r.history ? (size_t) r.n_tokens * r.history_len * 4 : 0},
        {m_.node_rows(), (size_t) r.n_tokens * kStreams * E * 4}};
    if (!l->send_parts(kNodeDecode, parts, 5, err)) return {model::Status::Error, "mistral5: the link: " + err};
    chain_try(r);   // the window after it, when it copies earlier text, leaves before this one's answer is read
    return node_recv_window(*l, r, false);
}

// A window's answer: its picks into r (the first r.n_tokens of them: a window run ahead may hold more rows than the
// server asks for), its logits when asked.
model::Result Session::node_recv_window(platform::NodeLink& l, const model::DecodeRequest& r, bool chained) {
    const auto t1 = std::chrono::steady_clock::now();
    std::string err;
    platform::LinkFrame f;
    NodeDecodeReply rep{};
    if (!wait_frame(l, kNodeDecodeReply, f, err) || f.bytes < sizeof rep || !l.recv_body(&rep, sizeof rep, err))
        return {model::Status::Error, "mistral5: the link: " + err};
    if (rep.status != (int32_t) model::Status::Ok) {
        std::string msg((size_t) rep.msg_bytes, '\0');
        if (rep.msg_bytes > 0 && !l.recv_body(msg.data(), msg.size(), err)) return {model::Status::Error, "mistral5: the link: " + err};
        if (chained) return {model::Status::Error, "mistral5: the worker skipped a window it was to run"};
        if (chain_.pending) chain_drop();   // (the worker skips the window run ahead of a failed one)
        // the worker left its state as it was: so does this side (a window writes no kept state, its rows settle later)
        win_rows_ = 0;
        win_pos_ = r.pos;
        stale_ = false;
        return status_of(rep.status, msg);
    }
    std::vector<int32_t> picks((size_t) rep.n_picks);
    if (!l.recv_body(picks.data(), picks.size() * 4, err) ||
        (rep.has_logits && !l.recv_body(r.logits, (size_t) g_.n_vocab * 4, err)))
        return {model::Status::Error, "mistral5: the link: " + err};
    link_ms_ += ms_since(t1) - rep.worker_ms;
    worker_ms_ += rep.worker_ms;
    ++node_windows_;
    const int n = std::min<int>((int) picks.size(), r.row_tokens ? r.n_tokens : (int) picks.size());
    if (r.row_tokens) std::copy(picks.begin(), picks.begin() + n, r.row_tokens);
    if (r.next_token && n > 0) *r.next_token = picks[(size_t) n - 1];
    head_rows_ = r.row_tokens ? r.n_tokens : 1;
    stale_ = false;
    if (node_windows_ % 2000 == 0)
        basalt::log::info("basalt node", "master: %llu windows, %.2f ms each here, %.2f ms on the worker, %.2f ms on the link; "
                          "run ahead %llu, taken %llu, dropped %llu; not run ahead: shape %llu, sampling %llu, state %llu, "
                          "waiting %llu, no copy %llu",
                          (unsigned long long) node_windows_, front_ms_ / (double) node_windows_, worker_ms_ / (double) node_windows_,
                          link_ms_ / (double) node_windows_, (unsigned long long) chain_sent_, (unsigned long long) chain_held_,
                          (unsigned long long) chain_dropped_, (unsigned long long) chain_why_[0], (unsigned long long) chain_why_[1],
                          (unsigned long long) chain_why_[2], (unsigned long long) chain_why_[3], (unsigned long long) chain_why_[4]);
    return {};
}

// ---- --node-chain

// The tokens that followed the most recent earlier copy of the context's end, when kChainMatch tokens or more of that end
// stand there too (the longest such copy, the latest of the longest).
int Session::chain_propose(const int32_t* ctx, int n, int32_t* out, int max_k) const {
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

// After window `r` left for the worker (its rows recorded here, not settled): when it repeats earlier text, the window
// that would follow, run here on the state `r` leaves when all its rows stay, and sent chained.
bool Session::chain_try(const model::DecodeRequest& r) {
    if (!chain_.on || chain_.pending) return false;
    if (!r.row_tokens || r.logits || (r.history != nullptr && r.history_len > 0) || r.n_tokens < kChainRows || r.n_tokens > kRows)
        return ++chain_why_[0], false;
    const kernels::SamplerParams* sp = r.sampling;
    if (sp && (sp->think_temperature >= 0.0f || sp->row_offsets || sp->logit_bias || sp->allow_mask)) return ++chain_why_[1], false;
    const int n = (int) hist_.size();
    const int64_t p = r.pos + r.n_tokens;
    const int most = std::min(kRows, m_.lookup_rows());
    if ((int64_t) n != p || win_pos_ != r.pos || win_rows_ != r.n_tokens || p + most > m_.context()) return ++chain_why_[2], false;
    if (chain_wait_ > 0) {
        --chain_wait_;
        return ++chain_why_[3], false;
    }
    int32_t out[kRows];
    const int k = chain_propose(hist_.data(), n, out, most);
    if (k < kChainRows) return ++chain_why_[4], false;
    if (!ensured(p + k).ok()) return false;
    std::string err;
    platform::NodeLink* l = m_.node_link(err);
    if (!l) return false;
    const size_t conv_floats = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols();
    if (!chain_gs_ && (cudaMalloc((void**) &chain_gs_, gs_floats_ * 4) != cudaSuccess ||
                       cudaMalloc((void**) &chain_gconv_, conv_floats * 4) != cudaSuccess)) {
        cudaGetLastError();
        basalt::log::warn("basalt node", "--node-chain: no room for the kept state's copy: off");
        chain_.on = false;
        return false;
    }
    // the kept state before `r` settles, and its tokens to run again if the worker skips the window run ahead
    cudaMemcpyAsync(chain_gs_, gs_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(chain_gconv_, gconv_, conv_floats * 4, cudaMemcpyDeviceToDevice, stream_);
    chain_.w_pos = r.pos;
    chain_.w_tok.assign(r.tokens, r.tokens + r.n_tokens);
    const auto t0 = std::chrono::steady_clock::now();
    node_at_ = p;   // the streams' rows are counted from the window's position (cut_rows)
    if (!settle(p, err) || !forward(out, k, p, 0, nullptr, err) || cudaStreamSynchronize(stream_) != cudaSuccess) {
        basalt::log::warn("basalt node", "--node-chain: a window run ahead failed (%s): off", err.c_str());
        chain_.on = false;
        if (!chain_restore(err)) stale_ = true;
        return false;
    }
    front_ms_ += ms_since(t0);
    hist_.insert(hist_.end(), out, out + k);
    chain_.T = k;
    chain_.pos = p;
    std::copy(out, out + k, chain_.tok);
    chain_.has_sp = sp != nullptr;
    if (sp) {
        chain_.sp = *sp;
        chain_.sp.counter += (uint64_t) r.n_tokens;   // every row of `r` kept: its draws are spent
    }
    const NodeDecode h{0, k, p, 1, r.next_token != nullptr, 0, sp != nullptr, 0, 1};
    const platform::LinkPart parts[5] = {
        {&h, sizeof h},
        {chain_.tok, (size_t) k * 4},
        {&chain_.sp, sp ? sizeof(kernels::SamplerParams) : 0},
        {nullptr, 0},
        {m_.node_rows(), (size_t) k * kStreams * g_.n_embd * 4}};
    if (!l->send_parts(kNodeDecode, parts, 5, err)) {
        basalt::log::warn("basalt node", "--node-chain: the link: %s", err.c_str());
        chain_.on = false;
        return false;
    }
    chain_.pending = true;
    ++chain_sent_;
    return true;
}

// The kept state the window before the one run ahead found, and that window's rows recorded again (the worker skipped
// the one run ahead, so it still holds them unsettled too).
bool Session::chain_restore(std::string& err) {
    const size_t conv_floats = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols();
    cudaMemcpyAsync(gs_, chain_gs_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(gconv_, chain_gconv_, conv_floats * 4, cudaMemcpyDeviceToDevice, stream_);
    hist_.resize((size_t) chain_.w_pos);
    win_rows_ = 0;
    win_pos_ = chain_.w_pos;
    const int n = (int) chain_.w_tok.size();
    node_at_ = chain_.w_pos;
    if (!forward(chain_.w_tok.data(), n, chain_.w_pos, 0, nullptr, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    hist_.insert(hist_.end(), chain_.w_tok.begin(), chain_.w_tok.end());
    return true;
}

// The window run ahead is not the one asked for: its answer leaves the link, and the two nodes' states are put back.
void Session::chain_drop() {
    if (!chain_.pending) return;
    chain_.pending = false;
    ++chain_dropped_;
    chain_missed();
    std::string err;
    platform::NodeLink* l = m_.node_link(err);
    platform::LinkFrame f;
    NodeDecodeReply rep{};
    bool ran = false;
    if (l && wait_frame(*l, kNodeDecodeReply, f, err) && f.bytes >= sizeof rep && l->recv_body(&rep, sizeof rep, err)) {
        char sink[4096];
        for (size_t left = (size_t) f.bytes - sizeof rep; l && left > 0;) {   // its picks and any text: not wanted
            const size_t n = std::min(left, sizeof sink);
            if (!l->recv_body(sink, n, err)) l = nullptr;
            left -= n;
        }
        ran = rep.status == (int32_t) model::Status::Ok;
    } else {
        l = nullptr;
    }
    if (!l) {
        basalt::log::warn("basalt node", "--node-chain: reading a dropped window: %s", err.c_str());
        stale_ = true;
        return;
    }
    if (ran) {   // every row of the window before stayed (the worker's test): this node keeps them, both drop the window
        const NodeChainDrop d{0, 0, chain_.pos};
        const platform::LinkPart part{&d, sizeof d};
        if (!l->send_parts(kNodeChainDrop, &part, 1, err)) stale_ = true;
        win_rows_ = 0;
        win_pos_ = chain_.pos;
        hist_.resize((size_t) chain_.pos);
        return;
    }
    if (!chain_restore(err)) {
        basalt::log::warn("basalt node", "--node-chain: putting the state back: %s", err.c_str());
        stale_ = true;
    }
}

// The server asks for window `r` while a window run ahead is out. True: `r` is that window or its first rows, and `res`
// is its answer. False: it was dropped, and `r` runs as asked.
bool Session::chain_take(const model::DecodeRequest& r, model::Result& res) {
    bool same = r.row_tokens && r.pos == chain_.pos && !r.logits && !(r.history != nullptr && r.history_len > 0) &&
                r.n_tokens <= chain_.T && chain_same_sampling(r.sampling);
    int at = 0;
    while (same && at < r.n_tokens && r.tokens[at] == chain_.tok[at]) ++at;
    same = same && at == r.n_tokens;
    if (!same) {
        if (chain_dropped_ < 6)
            basalt::log::info("basalt node", "--node-chain: dropped: asked pos %lld rows %d (run ahead pos %lld rows %d), rows %d, "
                              "sampling %d/%d same %d, tokens alike %d: asked %d %d %d, ahead %d %d %d",
                              (long long) r.pos, r.n_tokens, (long long) chain_.pos, chain_.T, r.row_tokens != nullptr,
                              r.sampling != nullptr, chain_.has_sp, (int) chain_same_sampling(r.sampling), at, r.tokens[0],
                              r.n_tokens > 1 ? r.tokens[1] : -1, r.n_tokens > 2 ? r.tokens[2] : -1, chain_.tok[0], chain_.tok[1],
                              chain_.tok[2]);
        chain_drop();
        return false;
    }
    chain_.pending = false;
    ++chain_held_;
    chain_miss_streak_ = 0;
    hist_.resize((size_t) (r.pos + r.n_tokens));   // the server's window: the first rows of the one run ahead
    std::string err;
    platform::NodeLink* l = m_.node_link(err);
    if (!l) {
        res = {model::Status::Error, "mistral5: " + err};
        return true;
    }
    stale_ = true;
    // BASALT_CHAIN_VERIFY=1 (a check, slow): each window taken is run again as asked and the picks compared (logged)
    static const bool verify = [] { const char* e = std::getenv("BASALT_CHAIN_VERIFY"); return e && *e == '1'; }();
    if (!verify) chain_try(r);   // the window after it leaves before this one's answer is read
    res = node_recv_window(*l, r, true);
    if (verify && res.ok() && r.row_tokens) {   // debug: the same window run as asked, its picks against the chained ones
        std::vector<int32_t> got(r.row_tokens, r.row_tokens + r.n_tokens);
        const NodeChainDrop d{0, 0, chain_.pos};
        const platform::LinkPart part{&d, sizeof d};
        if (!l->send_parts(kNodeChainDrop, &part, 1, err)) return true;
        win_rows_ = 0;
        win_pos_ = chain_.pos;
        hist_.resize((size_t) chain_.pos);
        const bool was = chain_.on;
        chain_.on = false;
        res = node_decode(r);
        chain_.on = was;
        int bad = -1;
        for (int i = 0; i < r.n_tokens && bad < 0; ++i)
            if (got[(size_t) i] != r.row_tokens[i]) bad = i;
        static int logged = 0;
        if (bad >= 0 && logged++ < 20)
            basalt::log::info("basalt node", "--node-chain verify: pos %lld rows %d: row %d differs: chained %d, as asked %d",
                              (long long) r.pos, r.n_tokens, bad, got[(size_t) bad], r.row_tokens[bad]);
    }
    return true;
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
    prompt_->judge_routed();   // (the worker judges its own half, at the opening frame)
    int done = 0, sent_at = 0, sent_rows = 0;   // the piece the worker runs
    bool windows = false, pending = false, halted = false;
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r && r->stop ? &r->stop : nullptr;
    // the answer of the piece the worker runs; a stop asked for meanwhile reaches it there, and the piece does not count
    const auto wait = [&]() -> model::Result {
        pending = false;
        uint16_t type = 0;
        while (stop_ && sent_rows > kRows && !halted && !l->ready(20, type)) {
            if (!(*stop_)()) continue;
            const int32_t session = 0;
            halted = true;
            done = sent_at;
            if (!l->send(kNodeStop, &session, sizeof session, err)) return {model::Status::Error, "mistral5: the link: " + err};
        }
        return read_ack(*l);
    };
    // a failure on this node: the worker's answer leaves the link first
    const auto failed = [&](std::string why) -> model::Result {
        if (pending) (void) wait();
        return {model::Status::Error, "mistral5: " + why};
    };
    for (int t0 = 0; t0 < n_tokens;) {
        if (r && r->stop && r->stop()) break;
        const int64_t at = pos + t0;
        int n = std::min(PromptPath::kMaxChunk, n_tokens - t0);
        if (t0 > 0 && !settle(at, err)) return failed(err);
        node_at_ = at;
        const auto t_run = std::chrono::steady_clock::now();
        if (!prefill_step(tokens ? tokens + t0 : nullptr, embeds ? embeds + (size_t) t0 * E : nullptr, n, at, windows, err)) return failed(err);
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return failed("the prompt failed");
        const double run_ms = ms_since(t_run);
        const auto t_wait = std::chrono::steady_clock::now();
        if (pending)
            if (model::Result a = wait(); !a.ok()) return a;
        if (halted) break;
        const double wait_ms = ms_since(t_wait);
        const auto t_send = std::chrono::steady_clock::now();
        const NodeStep st{0, n, at};
        const platform::LinkPart parts[2] = {{&st, sizeof st}, {m_.node_rows(), (size_t) n * kStreams * E * 4}};
        if (!l->send_parts(kNodeStep, parts, 2, err)) return {model::Status::Error, "mistral5: the link: " + err};
        if (n > kRows)
            basalt::log::info("basalt node", "prompt piece: %d rows at %lld: run %.0f ms, the worker waited for %.0f, sent in %.0f", n,
                              (long long) at, run_ms, wait_ms, ms_since(t_send));
        pending = true, sent_at = t0, sent_rows = n;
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
    prof_prompt_log(" (master)");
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
        if (h.chained) {   // a window run ahead: only after every draft of the window before stayed and its last pick is
                           // this window's first token (the master's state stands there), else skipped, nothing changed
            bool ok = h.want_rows && last_pos_ >= 0 && last_pos_ + (int64_t) last_tok_.size() == h.pos &&
                      last_picks_.size() == last_tok_.size() && !last_picks_.empty();
            for (size_t i = 0; ok && i + 1 < last_tok_.size(); ++i) ok = last_picks_[i] == last_tok_[i + 1];
            if (!ok || last_picks_.back() != tokens[0]) {
                last_pos_ = -1;
                NodeDecodeReply rep{};
                rep.status = kNodeChainSkipped;
                const platform::LinkPart part{&rep, sizeof rep};
                return l.send_parts(kNodeDecodeReply, &part, 1, err);
            }
        }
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
            last_pos_ = -1;
            rep.msg_bytes = (int32_t) res.message.size();
            const platform::LinkPart parts[2] = {{&rep, sizeof rep}, {res.message.data(), res.message.size()}};
            return l.send_parts(kNodeDecodeReply, parts, 2, err);
        }
        if (h.want_rows) {   // what a chained window must follow
            last_pos_ = h.pos;
            last_tok_ = tokens;
            last_picks_ = picks;
        } else {
            last_pos_ = -1;
        }
        if (!h.want_rows) picks.assign(h.want_next ? 1 : 0, next);
        rep.n_picks = (int32_t) picks.size();
        rep.has_logits = h.want_logits;
        const platform::LinkPart parts[3] = {{&rep, sizeof rep}, {picks.data(), picks.size() * 4}, {logits.data(), logits.size() * 4}};
        return l.send_parts(kNodeDecodeReply, parts, 3, err);
    }
    case kNodeChainDrop: {   // the master drops the window run ahead it chained: its rows here go (every row before stayed)
        NodeChainDrop d{};
        const size_t hb = sizeof d - 4;
        if (rest != hb || !body((char*) &d + 4, hb)) {
            err = "a malformed drop";
            return false;
        }
        const int64_t pos = d.pos;
        if (win_rows_ > 0 && win_pos_ == pos) {
            win_rows_ = 0;
            hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
        }
        last_pos_ = -1;
        return true;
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
            prompt_->judge_routed();
            if (!settle(h.pos, e)) res = {model::Status::Error, "mistral5: " + e};
            hist_.resize((size_t) std::min<int64_t>(h.pos, (int64_t) hist_.size()));
            if (!h.pic) m_.draft_ctx(pf_tokens_.data(), h.n_tokens, -1, stream_);
            feat_begin(h.pos, h.pic ? fd_.cap + 1 : h.n_tokens);   // a picture's rows are not dumped
        }
        if (!send_ack(l, res, 0, err)) return false;
        // the master runs its blocks first: this node's prompt path opens meanwhile (a failure shows at the first piece)
        if (res.ok() && !in_windows(h.n_tokens)) {
            const auto t0 = std::chrono::steady_clock::now();
            const int n = std::min(PromptPath::kMaxChunk, h.n_tokens);
            if (!prompt_->begin(stream_, n, pf_windows_, e, h.n_tokens <= chunk_from()))
                basalt::log::warn("basalt node", "the prompt path did not open ahead of the rows: %s", e.c_str());
            else
                basalt::log::info("basalt node", "prompt path open in %.0f ms, ahead of the rows", ms_since(t0)), prompt_->warm(n);
        }
        return true;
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
        const auto t_in = std::chrono::steady_clock::now();
        if (!body(m_.node_rows(), (size_t) h.rows * kStreams * E * 4)) return false;
        const double in_ms = ms_since(t_in);
        const auto t0 = std::chrono::steady_clock::now();
        node_at_ = h.pos0;
        std::string e;
        bool ok = h.pos0 == pf_pos_ || settle(h.pos0, e);
        // the master sends nothing while a piece runs, but a stop
        const std::function<bool()> stop = [&l] {
            uint16_t type = 0;
            return l.ready(0, type) && type == kNodeStop;
        };
        struct StopScope {
            const std::function<bool()>*& p;
            ~StopScope() { p = nullptr; }
        } stop_scope{stop_};
        stop_ = &stop;
        for (int done = 0; ok && done < h.rows;) {
            const int64_t at = h.pos0 + done;
            int n = h.rows - done;
            if (done > 0 && !settle(at, e)) {
                ok = false;
                break;
            }
            const int32_t* tk = pf_tokens_.empty() ? nullptr : pf_tokens_.data() + (at - pf_pos_);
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
        const model::Result res = ok ? model::Result{} : model::Result{model::Status::Error, "mistral5: " + e};
        if (h.rows > kRows)
            basalt::log::info("basalt node", "prompt piece: %d rows at %lld: received in %.0f ms, run %.0f", h.rows, (long long) h.pos0, in_ms, ms_since(t0));
        return send_ack(l, res, ms_since(t0), err);
    }
    case kNodeStop: return true;   // seen by the piece it was for, or that piece was done
    case kNodePrefillEnd: {
        NodeStep h{};
        const size_t hb = sizeof h - 4;
        if (rest != hb || !body((char*) &h + 4, hb)) return false;
        head_rows_ = 0;
        model::Result res;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) res = {model::Status::Error, "mistral5: the prompt failed"};
        else if (h.rows == pf_n_) stale_ = false;
        feat_end(pf_tokens_.empty() ? nullptr : pf_tokens_.data(), res.ok() ? h.rows : -1);
        prof_prompt_log("");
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
        case kNodeCallRunningBytes: value = (int64_t) running_bytes(), token = (int32_t) cs_; break;
        case kNodeCallHold: hold_prompt(c.a != 0); return true;   // no answer
        case kNodeCallLost: cells_lost(); return true;            // no answer
        case kNodeCallCellsMove: {
            std::vector<NodeMove> m(c.a > 0 && more == (size_t) c.a * sizeof(NodeMove) ? (size_t) c.a : 0);
            if (!m.empty()) std::memcpy(m.data(), payload.data(), more);
            if (!node_moves_ok(m.data(), m.size(), m_.context())) {
                res = {model::Status::Error, "mistral5: malformed moves"};
                break;
            }
            std::vector<CellMove> moves;
            for (const NodeMove& x : m) moves.push_back({x.from, x.to, x.n});
            res = move_cells(moves);
            break;
        }
        case kNodeCallCellsOut:
            if (c.a < 1 || c.pos < 0 || c.pos > m_.context() - c.a) {
                res = {model::Status::Error, "mistral5: cells outside the context"};
                break;
            }
            raw.resize((size_t) c.a * (size_t) cs_);
            res = cells_out(c.pos, c.a, raw.data());
            break;
        case kNodeCallCellsIn:
            if (c.a < 1 || c.pos < 0 || c.pos > m_.context() - c.a || more != (size_t) c.a * (size_t) cs_) {
                res = {model::Status::Error, "mistral5: cells of another size"};
                break;
            }
            res = cells_in(c.pos, c.a, payload.data());
            break;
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
