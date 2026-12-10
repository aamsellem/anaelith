// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::platform {
class NodeLink;
}

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;

/// A two-node run's side of a prompt read (node_frames.hpp): the object runs one card's layers and the chunks cross the
/// link in place of the cards' hand-off. The master sends each chunk's rows once its layers are done and takes the
/// chunk's answer before it sends the next, so its layers of a chunk run while the worker runs the chunk before.
struct PrefillNode {
    int role = 0;                        ///< 0: not a two-node run; 1: the master (card 0); 2: the worker (card 1)
    platform::NodeLink* link = nullptr;
    int session = 0;
    int cap = 0;                         ///< (master) the most rows a chunk may have on the worker; 0: this object's own
    /// (master) A chunk's answer is in: the worker's drafter target rows of its last `rows` rows, [tap][rows][n_embd].
    std::function<bool(int T, int64_t pos0, int rows, const std::vector<float>& feats, std::string& err)> answered;
    /// (worker) A chunk has run: the rows to answer with.
    std::function<bool(int T, int64_t pos0, int& rows, std::vector<float>& feats, std::string& err)> answer;
};

class Prefill {
public:
    virtual ~Prefill() = default;
    /// Optional: called after each chunk with the tokens of the current run read so far.
    std::function<void(int)> progress;
    /// Optional: called from a driver thread as each layer of a chunk finishes on the GPU, with an estimate of the
    /// tokens of the current run read so far (the chunk's start plus its length times the share of layers done).
    std::function<void(int)> live;
    /// Optional: asked after each chunk; true ends the read there, and the state is good for nothing.
    std::function<bool()> stop;
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens) { (void) total_tokens; }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
    /// (a two-node master) After run, failed or not: the last chunk's answer is taken, so the link is in step again.
    virtual bool finish_node(std::string& err) { (void) err; return true; }
    /// (a two-node worker) In place of run: the master's chunks of one read, each answered, until the read's end frame
    /// (read here; the caller answers it). False with `err`: a chunk failed and the master was told, or, with
    /// node_broken(), the link is out of step and must close.
    virtual bool run_node(std::vector<int32_t>& hist, std::string& err) { (void) hist; err = "deepseek41: not a two-node read"; return false; }
    virtual bool node_broken() const { return false; }
    /// (two nodes) The link of the reads to come (a worker's changes with each master), the worker's largest chunk for the
    /// master's chunks to fit, and the most rows a chunk of this object's own takes.
    virtual void set_node_link(platform::NodeLink* link) { (void) link; }
    virtual void set_node_cap(int cap) { (void) cap; }
    virtual int chunk_cap() const { return 0; }
};

/// `ops` and `stream` (a cudaStream_t) outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err);

/// With gpu-mode split: the layers below `model.split_at()` run on `ops[0]` and `stream[0]`, the rest on `ops[1]` and
/// `stream[1]` (cudaStream_t); the chunks' state crosses the cut through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err, const PrefillNode& node = {});

}  // namespace basalt::models::deepseek41
