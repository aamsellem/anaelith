// src/models/qwen4exp/serve/node_stage.cpp - see node_stage.hpp.
#include "node_stage.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstring>

namespace basalt::models::qwen4exp::serve {

namespace {

using basalt::platform::LinkFrame;
using basalt::platform::LinkPart;
using basalt::platform::NodeLink;

// The frames. A request names its answer; kError answers any of them with the reason as text.
enum : uint16_t {
    kRun = 1,        // WireRun, tokens[T], hist[rows * len], hand[T * handoff floats]   -> kRunReply
    kRunReply,       // WireRunReply, out[T], top[T * kTopIds] when has_top, rows[T * hc * n_embd]
    kCommit,         // WireCommit                                                       (no answer)
    kWaitCommit,     //                                                                  -> kAck
    kAck,
    kError,          // text
    kLogitBias,      // n_vocab floats, or none to clear                                 -> kAck
    kWideSampler,    //                                                                  -> kAck
    kResample,       // WireResample, its allow mask words and n_vocab bias floats if said -> kResampleReply
    kResampleReply,  // int32 token
    kLogprobs,       // WireLogprobs, picks[n]                                           -> kLogprobsReply
    kLogprobsReply,  // n * kLogprobStride floats
    kLogits,         // int32 row                                                        -> kLogitsReply
    kLogitsReply,    // n_vocab floats
    kZero,           //                                                                  -> kAck
    kBye,            //                                                                  (no answer)
    kPromptBegin,    // WirePrompt (pos0, the part's tokens)                             -> kAck
    kPromptChunk,    // WirePrompt, tokens[T] (int64), rows[T * hc * n_embd]             -> kPromptRows, read later
    kPromptRows,     // WirePrompt, rows[T * hc * n_embd]
    kPromptEnd,      //                                                                  -> kAck
    kStateSize,      //                                                                  -> kStateSizeReply
    kStateSizeReply, // uint64 bytes
    kStateSave,      //                                                                  -> kStateBytes
    kStateBytes,     // the stage's running state
    kStateRestore,   // WireState, the running state                                     -> kAck
    kSlot,           // int32: the slot the messages after it are about                  (no answer)
};

// kernels::SamplerParams without its device pointers. Drawn drafts are not carried (their lists are device rows).
struct WireSampling {
    int32_t top_k, min_keep, penalty_last_n, greedy;
    float top_p, min_p, temperature, tfs_z, typical_p, top_a, xtc_prob, xtc_thresh, dyna_low, dyna_high, dyna_exp, smooth_factor,
        smooth_curve, penalty_repeat, penalty_freq, penalty_present;
    uint64_t seed, counter;
};
struct WireRun {
    int32_t T, hist_rows, hist_len, rope_off;
    int64_t pos0;
    WireSampling s;
};
struct WireRunReply {
    int32_t T, has_top;
    float worker_ms, pad;   // the worker's own time in the window: the rest of a round trip is the link's and the copies'
};
struct WirePrompt {
    int64_t T, pos0;
    int32_t single_chunk, pad;
};
struct WireCommit {
    int32_t n_keep, parts;
};
struct WireResample {
    int32_t t, parts;   // parts: 1 an allow mask follows, 2 a bias follows (both: the mask first)
    int64_t pos0;
};
struct WireLogprobs {
    int32_t t0, n, top, bounded;
};
struct WireState {
    int64_t pos;
    int32_t ple_prev[2];
};

WireSampling to_wire(const basalt::kernels::SamplerParams& p) {
    WireSampling w{};
    w.top_k = p.top_k; w.min_keep = p.min_keep; w.penalty_last_n = p.penalty_last_n; w.greedy = p.greedy ? 1 : 0;
    w.top_p = p.top_p; w.min_p = p.min_p; w.temperature = p.temperature; w.tfs_z = p.tfs_z; w.typical_p = p.typical_p;
    w.top_a = p.top_a; w.xtc_prob = p.xtc_prob; w.xtc_thresh = p.xtc_thresh; w.dyna_low = p.dyna_low; w.dyna_high = p.dyna_high;
    w.dyna_exp = p.dyna_exp; w.smooth_factor = p.smooth_factor; w.smooth_curve = p.smooth_curve;
    w.penalty_repeat = p.penalty_repeat; w.penalty_freq = p.penalty_freq; w.penalty_present = p.penalty_present;
    w.seed = p.seed; w.counter = p.counter;
    return w;
}
basalt::kernels::SamplerParams from_wire(const WireSampling& w) {
    basalt::kernels::SamplerParams p;
    p.top_k = w.top_k; p.min_keep = w.min_keep; p.penalty_last_n = w.penalty_last_n; p.greedy = w.greedy != 0;
    p.top_p = w.top_p; p.min_p = w.min_p; p.temperature = w.temperature; p.tfs_z = w.tfs_z; p.typical_p = w.typical_p;
    p.top_a = w.top_a; p.xtc_prob = w.xtc_prob; p.xtc_thresh = w.xtc_thresh; p.dyna_low = w.dyna_low; p.dyna_high = w.dyna_high;
    p.dyna_exp = w.dyna_exp; p.smooth_factor = w.smooth_factor; p.smooth_curve = w.smooth_curve;
    p.penalty_repeat = w.penalty_repeat; p.penalty_freq = w.penalty_freq; p.penalty_present = w.penalty_present;
    p.seed = w.seed; p.counter = w.counter;
    return p;
}

size_t hand_floats(const NodeShape& s) { return (size_t) (s.hc * s.n_embd + s.n_embd + s.hc); }
size_t row_floats(const NodeShape& s) { return (size_t) (s.hc * s.n_embd); }

using Clock = std::chrono::steady_clock;

// The rest of a frame that will not be used, read off the link so the next header is where it is expected.
bool drain(NodeLink& link, uint64_t bytes, std::string& err) {
    char sink[65536];
    while (bytes > 0) {
        const size_t n = (size_t) std::min<uint64_t>(bytes, sizeof sink);
        if (!link.recv_body(sink, n, err)) return false;
        bytes -= n;
    }
    return true;
}


}  // namespace

std::string node_hello(const char* role, const NodeShape& s) {
    return std::string("basalt node 1 ") + role + " pack=" + s.pack + " layers=" + std::to_string(s.n_layers) + " cut=" + std::to_string(s.cut) +
           " hc=" + std::to_string(s.hc) + " n_embd=" + std::to_string(s.n_embd) + " vocab=" + std::to_string(s.n_vocab) +
           " rows=" + std::to_string(s.max_t) + " context=" + std::to_string(s.ctx) + " slots=" + std::to_string(s.slots);
}

// ---- the master's end

NodeMaster::~NodeMaster() {
    if (link_) {
        const Stats s = stats();
        if (s.windows > 0)
            basalt::log::info("basalt node", "link: %llu windows, %.2f ms a round trip of which %.2f ms the worker's window; %.1f MiB up, %.1f MiB down; "
                              "%.2f rows a window, %.2f kept, %.0f%% of the windows kept whole",
                              (unsigned long long) s.windows, s.ms / (double) s.windows, s.worker_ms / (double) s.windows,
                              (double) s.bytes_up / 1048576.0, (double) s.bytes_down / 1048576.0, (double) s.rows / (double) s.windows,
                              (double) s.kept / (double) s.windows, 100.0 * (double) s.whole / (double) s.windows);
        std::string e;
        (void) link_->send(kBye, nullptr, 0, e);
    }
    if (rows_host_ != nullptr) cudaFreeHost(rows_host_);
    if (rows_dev_ != nullptr) cudaFree(rows_dev_);
    if (prows_host_ != nullptr) cudaFreeHost(prows_host_);
    if (prows_dev_ != nullptr) cudaFree(prows_dev_);
    if (state_host_ != nullptr) cudaFreeHost(state_host_);
    if (state_dev_ != nullptr) cudaFree(state_dev_);
}

bool NodeMaster::open(std::unique_ptr<NodeLink> link, const NodeShape& shape, const float* hand_host, std::string& err) {
    const size_t bytes = (size_t) shape.max_t * row_floats(shape) * sizeof(float);
    if (!link || hand_host == nullptr || bytes == 0) {
        err = "node master: no link, no hand-off buffer or no rows";
        return false;
    }
    if (cudaHostAlloc((void**) &rows_host_, bytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc((void**) &rows_dev_, bytes) != cudaSuccess ||
        cudaMemset(rows_dev_, 0, bytes) != cudaSuccess) {
        err = "node master: no memory for the worker's rows (" + std::to_string(bytes >> 20) + " MiB page-locked and as much on the card)";
        return false;
    }
    shape_ = shape;
    hand_host_ = hand_host;
    top_.assign((size_t) shape.max_t * basalt::core::Verifier::kTopIds, -1);
    link_ = std::move(link);
    return true;
}

void NodeMaster::set_history(const int32_t* host_rows, int rows, int len) {
    hist_rows_ = host_rows != nullptr && rows > 0 && len > 0 ? rows : 0;
    hist_len_ = hist_rows_ > 0 ? len : 0;
    if (hist_rows_ > 0) hist_.assign(host_rows, host_rows + (size_t) rows * (size_t) len);
}

NodeMaster::Stats NodeMaster::stats() const {
    Stats s = stats_;
    if (link_) {
        const basalt::platform::LinkCounts n = link_->counts();
        s.bytes_up = n.bytes_out;
        s.bytes_down = n.bytes_in;
    }
    return s;
}

// One request and its answer's header. An answer of kError is the worker's reason; any other type is a stream out of step.
// Told ahead of the first message about another slot; no answer: a slot the worker cannot take is the error of that
// message's answer.
bool NodeMaster::tell_slot(std::string& err) {
    if (slot_ == told_slot_) return true;
    const int32_t b = slot_;
    if (!link_ || !link_->send(kSlot, &b, sizeof b, err)) {
        err = "node link: " + err;
        return false;
    }
    told_slot_ = slot_;
    top_valid_ = false;
    return true;
}

bool NodeMaster::ask(uint16_t type, const LinkPart* parts, size_t n, uint16_t want, LinkFrame& f, std::string& err) {
    if (!link_) {
        err = "node master: the link is closed";
        return false;
    }
    if (!tell_slot(err)) return false;
    if (!link_->send_parts(type, parts, n, err) || !link_->recv_head(f, err)) {
        err = "node link: " + err;
        return false;
    }
    if (f.type == kError) {
        std::string why((size_t) f.bytes, '\0');
        if (f.bytes != 0 && !link_->recv_body(why.data(), why.size(), err)) return false;
        err = "worker: " + why;
        return false;
    }
    if (f.type != want) {
        err = "node link: answer " + std::to_string(f.type) + " where " + std::to_string(want) + " was due";
        link_.reset();   // nothing after it can be trusted
        return false;
    }
    return true;
}

bool NodeMaster::ack(uint16_t type, const LinkPart* parts, size_t n, std::string& err) {
    LinkFrame f;
    if (!ask(type, parts, n, kAck, f, err)) return false;
    if (f.bytes != 0) {
        err = "node link: an acknowledgement with a payload";
        link_.reset();
        return false;
    }
    return true;
}

bool NodeMaster::run(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err) {
    if (T < 1 || T > shape_.max_t) {
        err = "node master: window size out of range";
        return false;
    }
    if (sampling_.n_drawn > 0 || sampling_.drafts != nullptr) {
        err = "a two-node run does not carry drawn drafts: leave draw_drafts off";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    WireRun h{};
    h.T = T;
    h.hist_rows = hist_rows_ > 0 ? std::min(hist_rows_, T) : 0;
    h.hist_len = h.hist_rows > 0 ? hist_len_ : 0;
    h.rope_off = rope_off_;
    h.pos0 = pos0;
    h.s = to_wire(sampling_);
    const LinkPart parts[4] = {{&h, sizeof h},
                               {tokens, (size_t) T * sizeof(int32_t)},
                               {hist_.data(), (size_t) h.hist_rows * (size_t) h.hist_len * sizeof(int32_t)},
                               {hand_host_, (size_t) T * hand_floats(shape_) * sizeof(float)}};
    hist_rows_ = 0;   // a window's rows are its own: the caller stages the next window's
    LinkFrame f;
    if (!ask(kRun, parts, 4, kRunReply, f, err)) return false;
    WireRunReply r{};
    const size_t rows_bytes = (size_t) T * row_floats(shape_) * sizeof(float);
    const size_t top_bytes = (size_t) T * basalt::core::Verifier::kTopIds * sizeof(int32_t);
    if (f.bytes < sizeof r || !link_->recv_body(&r, sizeof r, err)) {
        err = "node link: a short window answer";
        link_.reset();
        return false;
    }
    if (r.T != T || f.bytes != sizeof r + (size_t) T * sizeof(int32_t) + (r.has_top ? top_bytes : 0) + rows_bytes) {
        err = "node link: a window answer of another size";
        link_.reset();
        return false;
    }
    top_valid_ = r.has_top != 0;
    if (!link_->recv_body(out, (size_t) T * sizeof(int32_t), err) || (top_valid_ && !link_->recv_body(top_.data(), top_bytes, err)) ||
        !link_->recv_body(rows_host_, rows_bytes, err)) {
        err = "node link: " + err;
        return false;
    }
    if (basalt::core::device_copy(rows_dev_, rows_host_, rows_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "node master: the worker's rows could not be staged";
        return false;
    }
    ++stats_.windows;
    stats_.rows += (uint64_t) T;
    last_t_ = T;
    stats_.ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats_.worker_ms += r.worker_ms;
    return true;
}

bool NodeMaster::commit(int n_keep, int parts, std::string& err) {
    if (!link_) {
        err = "node master: the link is closed";
        return false;
    }
    const WireCommit c{n_keep, parts};
    if (last_t_ > 0) {   // (a window's first commit: a commit in parts says the same count again)
        stats_.kept += (uint64_t) std::max(n_keep, 0);
        if (n_keep >= last_t_) ++stats_.whole;
        last_t_ = 0;
    }
    if (link_->send(kCommit, &c, sizeof c, err)) return true;
    err = "node link: " + err;
    return false;
}

bool NodeMaster::wait_commit(std::string& err) { return ack(kWaitCommit, nullptr, 0, err); }

bool NodeMaster::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    const LinkPart p{bias.data(), bias.size() * sizeof(float)};
    return ack(kLogitBias, &p, bias.empty() ? 0 : 1, err);
}

bool NodeMaster::reserve_wide_sampler(std::string& err) { return ack(kWideSampler, nullptr, 0, err); }

bool NodeMaster::resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& token,
                              std::string& err) {
    const size_t want_words = ((size_t) shape_.n_vocab + 31u) / 32u;
    if (allow_mask != nullptr && n_words != want_words) {
        err = "resample_row: a mask of another vocabulary";
        return false;
    }
    const WireResample q{t, (allow_mask != nullptr ? 1 : 0) | (bias != nullptr ? 2 : 0), pos0};
    LinkPart parts[3] = {{&q, sizeof q}};
    size_t n = 1;
    if (allow_mask != nullptr) parts[n++] = {allow_mask, want_words * sizeof(uint32_t)};
    if (bias != nullptr) parts[n++] = {bias, (size_t) shape_.n_vocab * sizeof(float)};
    LinkFrame f;
    if (!ask(kResample, parts, n, kResampleReply, f, err)) return false;
    if (f.bytes != sizeof token || !link_->recv_body(&token, sizeof token, err)) {
        err = "node link: a resample answer of another size";
        link_.reset();
        return false;
    }
    return true;
}

bool NodeMaster::row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded) {
    if (n <= 0 || picks == nullptr || host == nullptr) return false;
    const WireLogprobs q{t0, n, top, bounded ? 1 : 0};
    const LinkPart parts[2] = {{&q, sizeof q}, {picks, (size_t) n * sizeof(int32_t)}};
    const size_t bytes = (size_t) n * basalt::kernels::kLogprobStride * sizeof(float);
    LinkFrame f;
    std::string err;
    if (!ask(kLogprobs, parts, 2, kLogprobsReply, f, err)) return false;
    if (f.bytes != bytes || !link_->recv_body(host, bytes, err)) {
        link_.reset();
        return false;
    }
    return true;
}

bool NodeMaster::copy_logits(int t, float* host) {
    if (host == nullptr) return false;
    const int32_t row = t;
    const LinkPart p{&row, sizeof row};
    const size_t bytes = (size_t) shape_.n_vocab * sizeof(float);
    LinkFrame f;
    std::string err;
    if (!ask(kLogits, &p, 1, kLogitsReply, f, err)) return false;
    if (f.bytes != bytes || !link_->recv_body(host, bytes, err)) {
        link_.reset();
        return false;
    }
    return true;
}

bool NodeMaster::zero(std::string& err) {
    top_valid_ = false;
    return ack(kZero, nullptr, 0, err);
}

bool NodeMaster::prompt_begin(int64_t pos0, int64_t n_tokens, std::string& err) {
    const WirePrompt q{n_tokens, pos0, 0, 0};
    const LinkPart p{&q, sizeof q};
    if (!ack(kPromptBegin, &p, 1, err)) return false;
    prompt_open_ = true;
    return true;
}

bool NodeMaster::prompt_send(const int64_t* tokens, int64_t T, int64_t pos0, const float* rows, bool single_chunk, std::string& err) {
    if (!link_ || chunk_out_) {
        err = !link_ ? "node master: the link is closed" : "node master: a prompt chunk is still out";
        return false;
    }
    const WirePrompt q{T, pos0, single_chunk ? 1 : 0, 0};
    const LinkPart parts[3] = {{&q, sizeof q}, {tokens, (size_t) T * sizeof(int64_t)}, {rows, (size_t) T * row_floats(shape_) * sizeof(float)}};
    if (!link_->send_parts(kPromptChunk, parts, 3, err)) {
        err = "node link: " + err;
        return false;
    }
    chunk_out_ = true;
    chunk_T_ = T;
    chunk_p0_ = pos0;
    return true;
}

bool NodeMaster::prompt_wait(std::string& err) {
    if (!chunk_out_) return true;
    chunk_out_ = false;
    if (!link_) {
        err = "node master: the link is closed";
        return false;
    }
    LinkFrame f;
    if (!link_->recv_head(f, err)) {
        err = "node link: " + err;
        return false;
    }
    if (f.type == kError) {
        std::string why((size_t) f.bytes, '\0');
        if (f.bytes != 0 && !link_->recv_body(why.data(), why.size(), err)) return false;
        err = "worker: " + why;
        return false;
    }
    WirePrompt r{};
    const size_t bytes = (size_t) chunk_T_ * row_floats(shape_) * sizeof(float);
    if (f.type != kPromptRows || f.bytes != sizeof r + bytes || !link_->recv_body(&r, sizeof r, err) || r.T != chunk_T_ || r.pos0 != chunk_p0_) {
        err = "node link: a prompt chunk's answer that is not the one due";
        link_.reset();
        return false;
    }
    if (chunk_T_ > prows_cap_) {   // the rows' landing, sized to the largest chunk so far
        if (prows_host_ != nullptr) cudaFreeHost(prows_host_);
        if (prows_dev_ != nullptr) cudaFree(prows_dev_);
        prows_host_ = prows_dev_ = nullptr;
        prows_cap_ = 0;
        if (cudaHostAlloc((void**) &prows_host_, bytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc((void**) &prows_dev_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (!drain(*link_, bytes, err)) link_.reset();
            err = "node master: no memory for a prompt chunk's rows (" + std::to_string(bytes >> 20) + " MiB page-locked and as much on the card)";
            return false;
        }
        prows_cap_ = chunk_T_;
    }
    if (!link_->recv_body(prows_host_, bytes, err)) {
        err = "node link: " + err;
        return false;
    }
    if (basalt::core::device_copy(prows_dev_, prows_host_, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "node master: a prompt chunk's rows could not be staged";
        return false;
    }
    return !prompt_rows || prompt_rows(prows_dev_, chunk_T_, chunk_p0_, err);
}

bool NodeMaster::prompt_end(std::string& err) {
    if (!prompt_open_) return true;
    prompt_open_ = false;
    return prompt_wait(err) && ack(kPromptEnd, nullptr, 0, err);
}

bool NodeMaster::state_open(std::string& err) {
    LinkFrame f;
    uint64_t bytes = 0;
    if (!ask(kStateSize, nullptr, 0, kStateSizeReply, f, err)) return false;
    if (f.bytes != sizeof bytes || !link_->recv_body(&bytes, sizeof bytes, err)) {
        err = "node link: a state size of another size";
        link_.reset();
        return false;
    }
    if (bytes == 0) return true;   // a worker that keeps none: no checkpoint on either node
    if (cudaHostAlloc((void**) &state_host_, bytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc((void**) &state_dev_, bytes) != cudaSuccess ||
        cudaMemset(state_dev_, 0, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "node master: no memory for the worker's running state (" + std::to_string(bytes >> 20) + " MiB page-locked and as much on the card)";
        return false;
    }
    state_bytes_ = (size_t) bytes;
    return true;
}

bool NodeMaster::state_save(std::string& err) {
    if (state_bytes_ == 0) {
        err = "node master: the worker keeps no running state";
        return false;
    }
    LinkFrame f;
    if (!ask(kStateSave, nullptr, 0, kStateBytes, f, err)) return false;
    if (f.bytes != state_bytes_ || !link_->recv_body(state_host_, state_bytes_, err)) {
        err = "node link: a running state of another size";
        link_.reset();
        return false;
    }
    if (basalt::core::device_copy(state_dev_, state_host_, state_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "node master: the worker's running state could not be staged";
        return false;
    }
    return true;
}

bool NodeMaster::state_restore(int64_t pos, const int32_t* ple_prev, std::string& err) {
    if (state_bytes_ == 0) {
        err = "node master: the worker keeps no running state";
        return false;
    }
    if (basalt::core::device_copy(state_host_, state_dev_, state_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "node master: the worker's running state could not be read back";
        return false;
    }
    const WireState q{pos, {ple_prev[0], ple_prev[1]}};
    const LinkPart parts[2] = {{&q, sizeof q}, {state_host_, state_bytes_}};
    top_valid_ = false;
    return ack(kStateRestore, parts, 2, err);
}

// ---- the worker's end

namespace {

bool reply_error(NodeLink& link, const std::string& why, std::string& err) { return link.send(kError, why.data(), why.size(), err); }

}  // namespace

int node_worker_serve(NodeLink& link, NodeWorker& w) {
    using basalt::core::Verifier;
    const size_t hf = hand_floats(w.shape), rf = row_floats(w.shape), nv = (size_t) w.shape.n_vocab;
    const size_t rows_cap = (size_t) w.shape.max_t * rf * sizeof(float);
    float* rows_host = nullptr;
    if (cudaHostAlloc((void**) &rows_host, rows_cap, cudaHostAllocDefault) != cudaSuccess) {
        basalt::log::error("basalt node", "no page-locked memory for the windows' rows (%zu MiB)", rows_cap >> 20);
        return 1;
    }
    float* chunk_in = nullptr;
    float* chunk_out = nullptr;
    int64_t chunk_cap = 0;
    std::vector<int64_t> ptokens;
    const size_t state_bytes = w.state_bytes ? w.state_bytes() : 0;
    uint8_t* state_host = nullptr;   // the stage's running state on its way out or in
    if (state_bytes != 0 && cudaHostAlloc((void**) &state_host, state_bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaFreeHost(rows_host);
        basalt::log::error("basalt node", "no page-locked memory for the running state (%zu MiB)", state_bytes >> 20);
        return 1;
    }
    struct Free {
        float*& a;
        float*& b;
        float*& c;
        uint8_t*& d;
        ~Free() {
            cudaFreeHost(a);
            if (b != nullptr) cudaFreeHost(b);
            if (c != nullptr) cudaFreeHost(c);
            if (d != nullptr) cudaFreeHost(d);
        }
    } free_rows{rows_host, chunk_in, chunk_out, state_host};
    std::vector<int32_t> tokens((size_t) w.shape.max_t), out((size_t) w.shape.max_t), hist, picks;
    std::vector<float> floats;
    std::vector<uint32_t> mask;
    std::string sticky;   // a commit that failed: it had no answer of its own, so the next answer carries it
    uint64_t windows = 0;
    basalt::log::info("basalt node", "worker: serving %s", link.peer().c_str());
    for (;;) {
        LinkFrame f;
        std::string err, lerr;
        if (!link.recv_head(f, lerr)) {
            basalt::log::error("basalt node", "worker: %s after %llu windows", lerr.c_str(), (unsigned long long) windows);
            return 1;
        }
        bool sent = true;
        switch (f.type) {
        case kBye:
            basalt::log::info("basalt node", "worker: the master said goodbye after %llu windows", (unsigned long long) windows);
            return 0;
        case kRun: {
            WireRun h{};
            if (f.bytes < sizeof h || !link.recv_body(&h, sizeof h, lerr)) {
                basalt::log::error("basalt node", "worker: a short window request");
                return 1;
            }
            const size_t hist_n = h.hist_rows > 0 && h.hist_len > 0 ? (size_t) h.hist_rows * (size_t) h.hist_len : 0;
            const bool sized = h.T >= 1 && h.T <= w.shape.max_t && hist_n <= (size_t) w.hist_slots &&
                               f.bytes == sizeof h + (size_t) h.T * sizeof(int32_t) + hist_n * sizeof(int32_t) + (size_t) h.T * hf * sizeof(float);
            if (!sized) {
                if (!drain(link, f.bytes - sizeof h, lerr)) return 1;
                sent = reply_error(link, "a window request of another size than this worker's", lerr);
                break;
            }
            hist.resize(hist_n);
            if (!link.recv_body(tokens.data(), (size_t) h.T * sizeof(int32_t), lerr) || (hist_n && !link.recv_body(hist.data(), hist_n * sizeof(int32_t), lerr)) ||
                !link.recv_body(w.hand_host, (size_t) h.T * hf * sizeof(float), lerr)) {
                basalt::log::error("basalt node", "worker: %s", lerr.c_str());
                return 1;
            }
            const Clock::time_point w0 = Clock::now();
            bool ok = sticky.empty();
            if (!ok) err = sticky;
            if (ok && hist_n && basalt::core::device_copy(w.d_hist, hist.data(), hist_n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
                err = "the penalty histories could not be staged";
            }
            if (ok) {
                w.ver->set_sampling(from_wire(h.s));
                w.ver->set_history(hist_n ? w.d_hist : nullptr, hist_n ? h.hist_len : 0);
                w.ver->set_solo_rope_offset(h.rope_off);
                ok = (!w.begin || w.begin(err)) && w.ver->run(h.T, tokens.data(), h.pos0, w.pool, w.pool_user, out.data(), err) && (!w.end || w.end(err));
            }
            const size_t rows_bytes = (size_t) h.T * rf * sizeof(float);
            if (ok && basalt::core::device_copy(rows_host, w.ver->final_R_all(), rows_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                ok = false;
                err = "the window's rows could not be read back";
            }
            if (!ok) {
                sent = reply_error(link, err, lerr);
                break;
            }
            const int32_t* top = w.ver->top_ids();
            const WireRunReply r{h.T, top != nullptr ? 1 : 0, std::chrono::duration<float, std::milli>(Clock::now() - w0).count(), 0.0f};
            const LinkPart parts[4] = {{&r, sizeof r},
                                       {out.data(), (size_t) h.T * sizeof(int32_t)},
                                       {top, top != nullptr ? (size_t) h.T * Verifier::kTopIds * sizeof(int32_t) : 0},
                                       {rows_host, rows_bytes}};
            sent = link.send_parts(kRunReply, parts, 4, lerr);
            ++windows;
            break;
        }
        case kSlot: {
            int32_t b = -1;
            if (f.bytes != sizeof b || !link.recv_body(&b, sizeof b, lerr)) {
                basalt::log::error("basalt node", "worker: a slot message of another size");
                return 1;
            }
            std::string se;
            if (b < 0 || b >= w.shape.slots) sticky = "slot " + std::to_string(b) + " of " + std::to_string(w.shape.slots);
            else if (w.slot && !w.slot(b, se) && sticky.empty()) sticky = se;
            break;
        }
        case kCommit: {
            WireCommit c{};
            if (f.bytes != sizeof c || !link.recv_body(&c, sizeof c, lerr)) {
                basalt::log::error("basalt node", "worker: a commit of another size");
                return 1;
            }
            if (sticky.empty() && !w.ver->commit(c.n_keep, err, c.parts)) sticky = err.empty() ? "the commit failed" : err;
            break;
        }
        case kWaitCommit:
        case kWideSampler:
        case kZero: {
            if (!drain(link, f.bytes, lerr)) return 1;
            bool ok = sticky.empty();
            if (!ok) err = sticky;
            if (ok && f.type == kWaitCommit) ok = w.ver->wait_commit(err);
            if (ok && f.type == kWideSampler) ok = w.ver->reserve_wide_sampler(err);
            if (f.type == kZero) {   // a new sequence: what an old one left behind does not outlive it
                std::string werr;
                ok = w.ver->wait_commit(werr) && w.zero && w.zero(err);
                if (!ok && err.empty()) err = werr.empty() ? "the session could not be cleared" : werr;
                sticky.clear();
            }
            sent = ok ? link.send(kAck, nullptr, 0, lerr) : reply_error(link, err, lerr);
            break;
        }
        case kLogitBias: {
            if (f.bytes != 0 && f.bytes != nv * sizeof(float)) {
                if (!drain(link, f.bytes, lerr)) return 1;
                sent = reply_error(link, "a logit bias of another vocabulary", lerr);
                break;
            }
            floats.resize((size_t) f.bytes / sizeof(float));
            if (f.bytes != 0 && !link.recv_body(floats.data(), (size_t) f.bytes, lerr)) return 1;
            // the verifier holds no request bias since upstream b5aa211d8 (each slot's HeadDraws on the master):
            // a two-node Qwen4 takes no logit_bias
            sent = floats.empty() ? link.send(kAck, nullptr, 0, lerr)
                                  : reply_error(link, "a two-node Qwen4 takes no logit_bias", lerr);
            break;
        }
        case kResample: {
            WireResample q{};
            const size_t words = (nv + 31u) / 32u;
            if (f.bytes < sizeof q || !link.recv_body(&q, sizeof q, lerr)) {
                basalt::log::error("basalt node", "worker: a short resample");
                return 1;
            }
            const bool has_mask = (q.parts & 1) != 0, has_bias = (q.parts & 2) != 0;
            if (f.bytes != sizeof q + (has_mask ? words * sizeof(uint32_t) : 0) + (has_bias ? nv * sizeof(float) : 0)) {
                basalt::log::error("basalt node", "worker: a resample of another size");
                return 1;
            }
            mask.resize(has_mask ? words : 0);
            if (has_mask && !link.recv_body(mask.data(), words * sizeof(uint32_t), lerr)) return 1;
            floats.resize(has_bias ? nv : 0);
            if (has_bias && !link.recv_body(floats.data(), nv * sizeof(float), lerr)) return 1;
            int32_t token = -1;
            sent = w.ver->resample_row(q.t, q.pos0, has_mask ? mask.data() : nullptr, has_mask ? words : 0,
                                       has_bias ? floats.data() : nullptr, token, err)
                       ? link.send(kResampleReply, &token, sizeof token, lerr)
                       : reply_error(link, err, lerr);
            break;
        }
        case kLogprobs: {
            WireLogprobs q{};
            if (f.bytes < sizeof q || !link.recv_body(&q, sizeof q, lerr)) {
                basalt::log::error("basalt node", "worker: a short logprobs request");
                return 1;
            }
            if (q.n < 1 || q.n > w.shape.max_t || f.bytes != sizeof q + (size_t) q.n * sizeof(int32_t)) {
                if (!drain(link, f.bytes - sizeof q, lerr)) return 1;
                sent = reply_error(link, "a logprobs request of another size", lerr);
                break;
            }
            picks.resize((size_t) q.n);
            if (!link.recv_body(picks.data(), (size_t) q.n * sizeof(int32_t), lerr)) return 1;
            floats.assign((size_t) q.n * basalt::kernels::kLogprobStride, 0.0f);
            sent = w.ver->row_logprobs(q.t0, q.n, picks.data(), q.top, floats.data(), q.bounded != 0)
                       ? link.send(kLogprobsReply, floats.data(), floats.size() * sizeof(float), lerr)
                       : reply_error(link, "the rows' log probabilities could not be read", lerr);
            break;
        }
        case kLogits: {
            int32_t row = 0;
            if (f.bytes != sizeof row || !link.recv_body(&row, sizeof row, lerr)) {
                basalt::log::error("basalt node", "worker: a logits request of another size");
                return 1;
            }
            floats.assign(nv, 0.0f);
            sent = w.ver->copy_logits(row, floats.data()) ? link.send(kLogitsReply, floats.data(), nv * sizeof(float), lerr)
                                                          : reply_error(link, "the row's logits could not be read", lerr);
            break;
        }
        case kPromptBegin: {
            WirePrompt q{};
            if (f.bytes != sizeof q || !link.recv_body(&q, sizeof q, lerr)) {
                basalt::log::error("basalt node", "worker: a prompt start of another size");
                return 1;
            }
            const bool ok = sticky.empty() ? (w.prompt_begin && w.prompt_begin(q.pos0, q.T, err)) : (err = sticky, false);
            sent = ok ? link.send(kAck, nullptr, 0, lerr) : reply_error(link, err.empty() ? "the prompt path could not start" : err, lerr);
            break;
        }
        case kPromptChunk: {
            WirePrompt q{};
            if (f.bytes < sizeof q || !link.recv_body(&q, sizeof q, lerr)) {
                basalt::log::error("basalt node", "worker: a short prompt chunk");
                return 1;
            }
            const size_t bytes = q.T > 0 ? (size_t) q.T * rf * sizeof(float) : 0;
            if (q.T < 1 || f.bytes != sizeof q + (size_t) q.T * sizeof(int64_t) + bytes) {
                if (!drain(link, f.bytes - sizeof q, lerr)) return 1;
                sent = reply_error(link, "a prompt chunk of another size than this worker's", lerr);
                break;
            }
            if (q.T > chunk_cap) {   // the chunk's rows in and out, page-locked, sized to the largest chunk so far
                if (chunk_in != nullptr) cudaFreeHost(chunk_in);
                if (chunk_out != nullptr) cudaFreeHost(chunk_out);
                chunk_in = chunk_out = nullptr;
                chunk_cap = 0;
                if (cudaHostAlloc((void**) &chunk_in, bytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc((void**) &chunk_out, bytes, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (!drain(link, f.bytes - sizeof q, lerr)) return 1;
                    sent = reply_error(link, "no page-locked memory for a prompt chunk's rows", lerr);
                    break;
                }
                chunk_cap = q.T;
            }
            ptokens.resize((size_t) q.T);
            if (!link.recv_body(ptokens.data(), (size_t) q.T * sizeof(int64_t), lerr) || !link.recv_body(chunk_in, bytes, lerr)) {
                basalt::log::error("basalt node", "worker: %s", lerr.c_str());
                return 1;
            }
            const bool ok = sticky.empty() ? (w.prompt_chunk && w.prompt_chunk(ptokens.data(), q.T, q.pos0, chunk_in, q.single_chunk != 0, chunk_out, err))
                                           : (err = sticky, false);
            if (!ok) {
                sent = reply_error(link, err.empty() ? "the prompt chunk could not be read" : err, lerr);
                break;
            }
            const LinkPart parts[2] = {{&q, sizeof q}, {chunk_out, bytes}};
            sent = link.send_parts(kPromptRows, parts, 2, lerr);
            break;
        }
        case kPromptEnd: {
            if (!drain(link, f.bytes, lerr)) return 1;
            const bool ok = sticky.empty() ? (w.prompt_end && w.prompt_end(err)) : (err = sticky, false);
            sent = ok ? link.send(kAck, nullptr, 0, lerr) : reply_error(link, err.empty() ? "the prompt path could not finish" : err, lerr);
            break;
        }
        case kStateSize: {
            if (!drain(link, f.bytes, lerr)) return 1;
            const uint64_t bytes = state_bytes;
            sent = link.send(kStateSizeReply, &bytes, sizeof bytes, lerr);
            break;
        }
        case kStateSave: {
            if (!drain(link, f.bytes, lerr)) return 1;
            const bool ok = sticky.empty() ? (state_bytes != 0 && w.state_save && w.state_save(state_host, err)) : (err = sticky, false);
            sent = ok ? link.send(kStateBytes, state_host, state_bytes, lerr)
                      : reply_error(link, err.empty() ? "this worker keeps no running state" : err, lerr);
            break;
        }
        case kStateRestore: {
            WireState q{};
            if (state_bytes == 0 || f.bytes != sizeof q + state_bytes) {
                if (!drain(link, f.bytes, lerr)) return 1;
                sent = reply_error(link, "a running state of another size than this worker's", lerr);
                break;
            }
            if (!link.recv_body(&q, sizeof q, lerr) || !link.recv_body(state_host, state_bytes, lerr)) {
                basalt::log::error("basalt node", "worker: %s", lerr.c_str());
                return 1;
            }
            // a sequence that restarts: what the one before it left behind does not outlive it
            std::string werr;
            (void) w.ver->wait_commit(werr);
            sticky.clear();
            const bool ok = w.state_restore && w.state_restore(state_host, q.pos, q.ple_prev, err);
            sent = ok ? link.send(kAck, nullptr, 0, lerr) : reply_error(link, err.empty() ? "the running state could not be restored" : err, lerr);
            break;
        }
        default:
            basalt::log::error("basalt node", "worker: a frame of type %u it does not know", (unsigned) f.type);
            return 1;
        }
        if (!sent) {
            basalt::log::error("basalt node", "worker: %s", lerr.c_str());
            return 1;
        }
    }
}

}  // namespace basalt::models::qwen4exp::serve
