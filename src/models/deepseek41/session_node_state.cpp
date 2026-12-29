// src/models/deepseek41/session_node_state.cpp - Session on a two-node master: the worker's half of a conversation's state, of the head's rows and of a prompt read.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// (a two-node master) A read through decode windows, kMaxWindow rows a round trip: the short reads and tails.
bool Session::node_window_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                        const std::function<bool()>& stop, std::string& err) {
    struct Reading {   // prefill_chunk let the read go on from here: its windows are not a reply's (batch_prologue)
        bool& on;
        ~Reading() { on = false; }
    } reading{node_reading_ = true};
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

// ---- the head's rows from the master (node_frames.hpp, NodeDraw)
// (master) One request about the last window's rows and its answer: `floats` floats into `out` when it carries some.
// A window run ahead has put its own rows in the worker's head: it is dropped first, and the worker answers from the
// rows it set aside when that window began.
bool Session::node_draw_ask(NodeDraw h, const std::vector<platform::LinkPart>& payload, NodeDrawReply& rep, float* out, size_t floats, std::string& err) {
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

// ---- a conversation's state on two nodes (node_frames.hpp, NodeState)
// (master) One state request and its answer's header; the answer's payload stays on the link for the caller.
bool Session::node_state_ask(int32_t op, int64_t pos, const std::vector<platform::LinkPart>& payload, NodeStateReply& rep, platform::NodeLink*& link,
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

bool Session::node_turn_save(int64_t pos, std::vector<uint8_t>& head, std::string& err) {
    NodeStateReply rep{};
    platform::NodeLink* link = nullptr;
    if (!node_state_ask(kNodeTurnSave, pos, {}, rep, link, err)) return false;
    if (rep.bytes != head.size() || (rep.bytes != 0 && !link->recv_body(head.data(), head.size(), err))) {
        err = "node link: the worker's running state has another size than this node counts";
        return false;
    }
    return true;
}

bool Session::node_cells_save(int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) {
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

bool Session::node_cells_restore(int64_t positions, const std::vector<core::ConversationKv>& kv, size_t from, std::string& err) {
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
void Session::node_cell_parts(const core::ConversationKv& k, std::vector<NodeCell>& meta, std::vector<platform::LinkPart>& parts) {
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

bool Session::node_cell_recv(platform::NodeLink& link, core::ConversationKv& k, std::string& err) {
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

// ---- a two-node prompt read (node_frames.hpp)
// The drafter's target layers the worker runs, in slot order.
bool Session::node_taps(int32_t& n_taps, int32_t* tap_layer, std::string& err) {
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

// This node's side of the reads of this session's workspaces (prefill.hpp).
PrefillNode Session::node_side(std::string& err) {
    PrefillNode pn;
    if (!node_) return pn;
    pn.role = node_;
    pn.session = node_id_;
    pn.link = node_ == 1 ? m_.node_link(err) : node_plink_;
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
    return pn;
}

// (master) The worker opens its side of the read and says the most rows its chunks take.
bool Session::node_prompt_open(const model::PrefillRequest& r, std::string& err) {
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
    h.adapter = m_.adapters() ? m_.adapters()->id(adapter_) : 0;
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
bool Session::node_prompt_close(std::string& err) {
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

// ---- a two-node run's guess of a window's experts ahead of the window
// The master's rows for it (their mean over the hc streams, [row][n_embd]) on its card and on the host.
bool Session::node_early_open() {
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

}  // namespace basalt::models::deepseek41
