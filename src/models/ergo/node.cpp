// src/models/ergo/node.cpp - see the header.
#include "models/ergo/node.hpp"

#include <cstring>

namespace basalt::models::ergo {
namespace {

// frame types
constexpr uint16_t kStep = 1;    // master -> worker: int64 pos, int32 want_logits, n_embd floats
constexpr uint16_t kPick = 2;    // worker -> master: int32 pick, then n_vocab floats when asked
constexpr uint16_t kBye = 3;     // master -> worker: the run is over
constexpr uint16_t kChunk = 4;   // master -> worker: int64 pos0, int32 rows, int32 want_logits, rows x n_embd floats

platform::LinkOptions link_options() {
    platform::LinkOptions o;
    o.timeout_ms = 0;   // a worker waits for its master's next step as long as it takes
    return o;
}

}  // namespace

std::string node_hello(const Geometry& g, int cut) {
    return "ergo cut " + std::to_string(cut) + " blocks " + std::to_string(g.n_layers) + " embd " +
           std::to_string(g.n_embd) + " vocab " + std::to_string(g.n_vocab);
}

bool NodeMaster::open(const Pack& p, int cut, int64_t context, const Placement& place, const std::string& host, int port,
                      std::string& err) {
    if (!fwd_.load(p, {0, cut, true, false}, context, err, place)) return false;
    std::string peer;
    const std::string hello = node_hello(p.geo, cut);
    link_ = platform::NodeLink::connect(host, port, link_options(), hello, peer, err);
    if (!link_) return false;
    if (peer != hello) {
        err = "ergo: the worker says '" + peer + "', this master '" + hello + "'";
        return false;
    }
    return true;
}

NodeMaster::~NodeMaster() {
    std::string err;
    if (link_) link_->send(kBye, nullptr, 0, err);
}

bool NodeMaster::step(int32_t token, int64_t pos, int32_t& top, std::vector<float>* logits, std::string& err) {
    if (!fwd_.step(token, pos, x_, nullptr, err)) return false;
    const int32_t want = logits != nullptr;
    const platform::LinkPart parts[3] = {{&pos, 8}, {&want, 4}, {x_.data(), x_.size() * 4}};
    if (!link_->send_parts(kStep, parts, 3, err)) return false;
    platform::LinkFrame f;
    if (!link_->recv_head(f, err)) return false;
    if (f.type != kPick || f.bytes < 4) {
        err = "ergo: the worker answered a step with frame " + std::to_string(f.type);
        return false;
    }
    if (!link_->recv_body(&top, 4, err)) return false;
    if (f.bytes > 4) {
        std::vector<float> tmp;
        std::vector<float>& dst = logits ? *logits : tmp;
        dst.resize((f.bytes - 4) / 4);
        if (!link_->recv_body(dst.data(), f.bytes - 4, err)) return false;
    }
    return true;
}

bool NodeMaster::prefill(const int32_t* tokens, int rows, int64_t pos0, int32_t& top, std::vector<float>* logits,
                         std::string& err) {
    if (!fwd_.prefill(tokens, rows, pos0, x_, nullptr, err)) return false;
    const int32_t r = rows, want = logits != nullptr;
    const platform::LinkPart parts[4] = {{&pos0, 8}, {&r, 4}, {&want, 4}, {x_.data(), x_.size() * 4}};
    if (!link_->send_parts(kChunk, parts, 4, err)) return false;
    platform::LinkFrame f;
    if (!link_->recv_head(f, err)) return false;
    if (f.type != kPick || f.bytes < 4) {
        err = "ergo: the worker answered a chunk with frame " + std::to_string(f.type);
        return false;
    }
    if (!link_->recv_body(&top, 4, err)) return false;
    if (f.bytes > 4) {
        std::vector<float> tmp;
        std::vector<float>& dst = logits ? *logits : tmp;
        dst.resize((f.bytes - 4) / 4);
        if (!link_->recv_body(dst.data(), f.bytes - 4, err)) return false;
    }
    return true;
}

bool NodeWorker::open(const Pack& p, int cut, int64_t context, const Placement& place, std::string& err) {
    g_ = p.geo;
    cut_ = cut;
    return fwd_.load(p, {cut, -1, false, true}, context, err, place);
}

bool NodeWorker::serve(platform::NodeListener& listener, std::string& err) {
    std::string peer;
    const std::string hello = node_hello(g_, cut_);
    std::unique_ptr<platform::NodeLink> link = listener.accept(link_options(), hello, peer, err);
    if (!link) return false;
    if (peer != hello) {
        err = "ergo: the master says '" + peer + "', this worker '" + hello + "'";
        return false;
    }
    std::vector<float> x((size_t) g_.n_embd), logits;
    for (;;) {
        platform::LinkFrame f;
        if (!link->recv_head(f, err)) return false;
        if (f.type == kBye) return true;
        if (f.type == kChunk) {
            int64_t pos0 = 0;
            int32_t rows = 0, want = 0;
            if (!link->recv_body(&pos0, 8, err) || !link->recv_body(&rows, 4, err) || !link->recv_body(&want, 4, err)) return false;
            std::vector<float> xs((size_t) rows * g_.n_embd);
            if (f.bytes != 16 + xs.size() * 4) {
                err = "ergo: a chunk frame of " + std::to_string(f.bytes) + " bytes";
                return false;
            }
            if (!link->recv_body(xs.data(), xs.size() * 4, err) || !fwd_.prefill(nullptr, rows, pos0, xs, &logits, err))
                return false;
            int32_t top = 0;
            for (size_t i = 1; i < logits.size(); ++i)
                if (logits[i] > logits[(size_t) top]) top = (int32_t) i;
            const platform::LinkPart parts[2] = {{&top, 4}, {logits.data(), want ? logits.size() * 4 : 0}};
            if (!link->send_parts(kPick, parts, want ? 2 : 1, err)) return false;
            continue;
        }
        fwd_.end_prompt();   // a step after a prompt's chunks: their buffers go back
        if (f.type != kStep || f.bytes != 12 + x.size() * 4) {
            err = "ergo: frame " + std::to_string(f.type) + " of " + std::to_string(f.bytes) + " bytes is no step";
            return false;
        }
        int64_t pos = 0;
        int32_t want = 0;
        if (!link->recv_body(&pos, 8, err) || !link->recv_body(&want, 4, err) ||
            !link->recv_body(x.data(), x.size() * 4, err) || !fwd_.step(0, pos, x, &logits, err))
            return false;
        int32_t top = 0;
        for (size_t i = 1; i < logits.size(); ++i)
            if (logits[i] > logits[(size_t) top]) top = (int32_t) i;
        const platform::LinkPart parts[2] = {{&top, 4}, {logits.data(), want ? logits.size() * 4 : 0}};
        if (!link->send_parts(kPick, parts, want ? 2 : 1, err)) return false;
        ++steps_;
    }
}

}  // namespace basalt::models::ergo
