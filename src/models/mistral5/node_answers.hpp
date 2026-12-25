// src/models/mistral5/node_answers.hpp - the answers of a node's frames (node.hpp), as session_node.cpp and session_node_prompt.cpp read
// and write them.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/node_link.hpp"
#include "models/mistral5/node.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <string>
#include <utility>

namespace basalt::models::mistral5 {

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline model::Result status_of(int32_t status, std::string msg) {
    model::Result r;
    r.status = (model::Status) status;
    r.message = std::move(msg);
    return r;
}

// An answer with a status and its message (kNodeAck), its header read.
inline bool recv_ack(platform::NodeLink& link, const platform::LinkFrame& f, model::Result& r, std::string& err) {
    NodeAck a{};
    if (f.bytes < sizeof a || !link.recv_body(&a, sizeof a, err)) {
        if (err.empty()) err = "a short answer";
        return false;
    }
    std::string msg((size_t) std::max(a.msg_bytes, 0), '\0');
    if (!msg.empty() && !link.recv_body(msg.data(), msg.size(), err)) return false;
    r = status_of(a.status, std::move(msg));
    return true;
}

// The next frame, which must be of type `want`: the worker's error text otherwise (false, `err`). `acks` takes the answers to another
// conversation's read met on the way.
inline bool wait_frame(platform::NodeLink& link, uint16_t want, platform::LinkFrame& f, std::string& err, std::deque<model::Result>* acks = nullptr) {
    for (;;) {
        if (!link.recv_head(f, err)) return false;
        if (f.type == want) return true;
        if (f.type != kNodeAck || !acks) break;
        model::Result r;
        if (!recv_ack(link, f, r, err)) return false;
        acks->push_back(std::move(r));
    }
    if (f.type == kNodeError) {
        std::string t((size_t) f.bytes, '\0');
        if (f.bytes > 0 && !link.recv_body(t.data(), (size_t) f.bytes, err)) return false;
        err = "the worker: " + t;
        return false;
    }
    err = "the worker answered with a frame of type " + std::to_string(f.type) + " where " + std::to_string(want) + " was due";
    return false;
}

// A kNodeAck: its status, or an Error when the link failed.
inline model::Result read_ack(platform::NodeLink& link) {
    platform::LinkFrame f;
    std::string err;
    model::Result r;
    if (!wait_frame(link, kNodeAck, f, err) || !recv_ack(link, f, r, err)) return {model::Status::Error, "mistral5: the link: " + err};
    return r;
}

inline bool send_ack(platform::NodeLink& link, const model::Result& r, double ms, std::string& err) {
    const NodeAck a{(int32_t) r.status, (int32_t) r.message.size(), (float) ms, 0.f};
    const platform::LinkPart parts[2] = {{&a, sizeof a}, {r.message.data(), r.message.size()}};
    return link.send_parts(kNodeAck, parts, 2, err);
}

}  // namespace basalt::models::mistral5
