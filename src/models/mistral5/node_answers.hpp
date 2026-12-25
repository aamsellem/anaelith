// src/models/mistral5/node_answers.hpp - the answers of a node's frames (node.hpp), as session_node.cpp and session_node_prompt.cpp read
// and write them.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/node_link.hpp"
#include "models/mistral5/node.hpp"

#include <chrono>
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

// The next frame, which must be of type `want`: the worker's error text otherwise (false, `err`).
inline bool wait_frame(platform::NodeLink& link, uint16_t want, platform::LinkFrame& f, std::string& err) {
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
inline model::Result read_ack(platform::NodeLink& link, double* ms = nullptr) {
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

inline bool send_ack(platform::NodeLink& link, const model::Result& r, double ms, std::string& err) {
    const NodeAck a{(int32_t) r.status, (int32_t) r.message.size(), (float) ms, 0.f};
    const platform::LinkPart parts[2] = {{&a, sizeof a}, {r.message.data(), r.message.size()}};
    return link.send_parts(kNodeAck, parts, 2, err);
}

}  // namespace basalt::models::mistral5
