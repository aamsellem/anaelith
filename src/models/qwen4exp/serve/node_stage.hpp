// src/models/qwen4exp/serve/node_stage.hpp - a layer split whose two stages are two processes on two machines
// (docs/architecture/two-node.md).
//
// The master runs the first stage and everything that drives a request: the embeddings, layers [0, cut), the drafter
// and the server. The worker runs layers [cut, n), the head and the sampling. In one process the first stage's
// verifier calls the second's (`Verifier::set_next`); here it calls a `NodeMaster` (`Verifier::set_remote`), which
// asks the same things of the worker over a `platform::NodeLink`, and the worker's `node_worker_serve` answers them
// with its own verifier.
//
// A window is one round trip. Up go its tokens, its sampling and penalty rows and the hand-off the first stage wrote
// (per row the residual, the last layer's pending write and its inject: Verifier::handoff_floats). Down come the
// head's picks, the kept lists of a sampled window and each row's residual after the last layer, which the drafter on
// the master reads. A commit is a message with no answer: the worker runs every message in order, and a commit that
// fails there is the error of the next answer.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/platform/node_link.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// What the two ends must agree on before a window crosses: said by each in its hello and compared whole.
struct NodeShape {
    std::string pack;        ///< the pack's file name and size
    int64_t n_layers = 0;
    int64_t cut = 0;         ///< the worker's first layer
    int64_t hc = 0, n_embd = 0, n_vocab = 0;
    int max_t = 0;           ///< the rows of the widest window
    int64_t ctx = 0;         ///< the context both sessions are sized to
    int slots = 1;           ///< the conversations each node keeps (--max-running): the same slot numbers on both
};
/// One end's hello. `role` is "master" or "worker"; a master expects exactly the worker's words for its own shape.
std::string node_hello(const char* role, const NodeShape& s);

/// The master's end: the worker as the chain's later stages (core::StageRemote).
class NodeMaster final : public basalt::core::StageRemote {
public:
    NodeMaster() = default;
    ~NodeMaster() override;
    NodeMaster(const NodeMaster&) = delete;
    NodeMaster& operator=(const NodeMaster&) = delete;

    /// Takes the link and makes the buffers the worker's rows land in: page-locked memory, then `max_t` rows of
    /// (hc, n_embd) floats on the current device, which `final_R_all` names. `hand_host` is the host side of the
    /// first stage's hand-off buffer (the one whose device alias its verifier writes).
    bool open(std::unique_ptr<basalt::platform::NodeLink> link, const NodeShape& shape, const float* hand_host, std::string& err);
    bool on() const { return link_ != nullptr; }

    /// The next window's penalty histories as the host holds them: `rows` rows of `len` ids (kernels::penalty_rows);
    /// 0 rows: none. They ride with the window.
    void set_history(const int32_t* host_rows, int rows, int len);
    /// The slot (conversation) the calls that follow are about: its windows, its prompt, its zero, its running state.
    /// The worker is told when it changes, ahead of the next message, and works on its own session of that number.
    void set_slot(int b) { slot_ = b; }
    /// The worker's session back to an empty sequence.
    bool zero(std::string& err);
    /// A prompt part read through the prompt path (prefill::Prefill's tail_send / tail_wait): `prompt_begin` before its
    /// first chunk, `prompt_send` a chunk's tokens and rows, `prompt_wait` the worker's read of the chunk sent before,
    /// whose rows after the last layer are handed to `prompt_rows` on this process's card (the drafter's K/V of the
    /// chunk). `prompt_end` once the whole prompt is read, when the worker gives its prompt buffers back.
    bool prompt_begin(int64_t pos0, int64_t n_tokens, std::string& err);
    bool prompt_send(const int64_t* tokens, int64_t T, int64_t pos0, const float* rows, bool single_chunk, std::string& err);
    bool prompt_wait(std::string& err);
    bool prompt_end(std::string& err);
    std::function<bool(const float* rows, int64_t T, int64_t pos0, std::string& err)> prompt_rows;
    /// The worker's half of the session's running state (its layers' recurrent rows and indexer tails), kept on this
    /// process's card so a checkpoint holds both halves: `state_open` asks its size and makes the buffer `state_dev`
    /// names, `state_save` fills it from the worker as the sequence stands, `state_restore` sends it back for a
    /// sequence that restarts at `pos` (`ple_prev`: the two tokens before it).
    bool state_open(std::string& err);
    size_t state_bytes() const { return state_bytes_; }
    void* state_dev() const { return state_dev_; }
    bool state_save(std::string& err);
    bool state_restore(int64_t pos, const int32_t* ple_prev, std::string& err);
    /// The link's part of the windows so far, for a stats line: round trips, the time spent in them, bytes each way.
    /// `whole`: the windows whose every row was kept (what an overlap of two windows would have to guess), of `rows`
    /// rows run and `kept` kept.
    struct Stats { uint64_t windows = 0, whole = 0, rows = 0, kept = 0; double ms = 0, worker_ms = 0; uint64_t bytes_up = 0, bytes_down = 0; };
    Stats stats() const;

    // core::StageRemote
    int64_t vocab() const override { return shape_.n_vocab; }
    void set_sampling(const basalt::kernels::SamplerParams& sp) override { sampling_ = sp; }
    void set_solo_rope_offset(int32_t offset) override { rope_off_ = offset; }
    bool run(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err) override;
    bool commit(int n_keep, int parts, std::string& err) override;
    bool wait_commit(std::string& err) override;
    bool set_logit_bias(const std::vector<float>& bias, std::string& err) override;
    bool reserve_wide_sampler(std::string& err) override;
    bool resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& token,
                      std::string& err) override;
    bool row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded) override;
    bool copy_logits(int t, float* host) override;
    const int32_t* top_ids() const override { return top_valid_ ? top_.data() : nullptr; }
    float draft_prob(int) const override { return 0.0f; }   // the probe is not carried: no caller sets it
    const float* final_R_all() const override { return rows_dev_; }

private:
    bool ask(uint16_t type, const basalt::platform::LinkPart* parts, size_t n, uint16_t want, basalt::platform::LinkFrame& f, std::string& err);
    bool ack(uint16_t type, const basalt::platform::LinkPart* parts, size_t n, std::string& err);
    bool tell_slot(std::string& err);
    int slot_ = 0, told_slot_ = 0;

    std::unique_ptr<basalt::platform::NodeLink> link_;
    NodeShape shape_;
    const float* hand_host_ = nullptr;
    float* rows_host_ = nullptr;   // page-locked: the worker's final rows as they arrive
    float* rows_dev_ = nullptr;    // on this process's card: the same, where the drafter reads them
    basalt::kernels::SamplerParams sampling_;
    int32_t rope_off_ = 0;
    int last_t_ = 0;   // the rows of the window a commit follows
    std::vector<int32_t> hist_;
    int hist_rows_ = 0, hist_len_ = 0;
    std::vector<int32_t> top_;
    bool top_valid_ = false;
    Stats stats_;
    bool prompt_open_ = false, chunk_out_ = false;
    int64_t chunk_T_ = 0, chunk_p0_ = 0;
    float* prows_host_ = nullptr;   // page-locked, then on the card: a prompt chunk's rows back from the worker
    float* prows_dev_ = nullptr;
    int64_t prows_cap_ = 0;
    uint8_t* state_host_ = nullptr;   // page-locked, then on the card: the worker's running state
    uint8_t* state_dev_ = nullptr;
    size_t state_bytes_ = 0;
};

/// What the worker's loop drives: its one stage's verifier and what a window needs beside it.
struct NodeWorker {
    basalt::core::Verifier* ver = nullptr;
    basalt::core::PoolMultiFn pool = nullptr;   ///< the windows' CPU expert pool, as the server passes it to `run`
    void* pool_user = nullptr;
    float* hand_host = nullptr;                 ///< the host side of the stage's hand-in buffer
    int32_t* d_hist = nullptr;                  ///< the penalty histories on the device, `hist_slots` ids
    int64_t hist_slots = 0;
    NodeShape shape;
    std::function<bool(int slot, std::string&)> slot;   ///< the slot the messages that follow are about
    std::function<bool(std::string&)> zero;     ///< the session back to an empty sequence
    std::function<bool(std::string&)> begin;    ///< before a window: what the server does before one
    std::function<bool(std::string&)> end;      ///< after a window: what the server checks after one (the pool's failure)
    /// A prompt part: before its first chunk; one chunk through this stage's layers, its rows after the last layer
    /// written to `out` (T x hc x n_embd floats, page-locked); once the prompt is read.
    std::function<bool(int64_t pos0, int64_t n_tokens, std::string&)> prompt_begin;
    std::function<bool(const int64_t* tokens, int64_t T, int64_t pos0, const float* rows, bool single_chunk, float* out, std::string&)> prompt_chunk;
    std::function<bool(std::string&)> prompt_end;
    /// The stage's running state: its size, its bytes into `dst` (page-locked) once the last commit has landed, and
    /// `src` back into the session for a sequence that restarts at `pos`.
    std::function<size_t()> state_bytes;
    std::function<bool(uint8_t* dst, std::string&)> state_save;
    std::function<bool(const uint8_t* src, int64_t pos, const int32_t* ple_prev, std::string&)> state_restore;
};
/// Serves one master until it says goodbye or the link closes. 0 after a goodbye, 1 with the reason logged.
int node_worker_serve(basalt::platform::NodeLink& link, NodeWorker& w);

}  // namespace basalt::models::qwen4exp::serve
