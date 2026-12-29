// src/models/deepseek41/node_frames.hpp - the frames of a two-node run (platform::NodeLink): the master (card 0 of the layer
// split, the drafter and the server) asks, the worker (card 1, the head and the sampling) answers; kNodeError answers any
// request with text. One answer per request keeps the stream in step.
//   kNodeWindow -> kNodeWindowReply        a decode window: the hand-off's rows out, the picks and the drafter's target rows back
//   kNodeEarly  (no answer)                a window's rows as an early layer of the master has them, for the worker's guess
//   kNodePrompt -> kNodePromptReady        a prompt read starts: the worker opens its prompt path and says its largest chunk
//   kNodeChunk  -> kNodeChunkAck           one chunk of it: the hand-off's rows; the worker's target rows of its last rows back
//   kNodePromptEnd -> kNodePromptDone      the read ends: the worker closes its prompt path as the master does
#pragma once

#include <cstdint>

namespace basalt::models::deepseek41 {

enum : uint16_t {
    kNodeWindow = 1,
    kNodeWindowReply,
    kNodeError,
    kNodeBye,
    kNodeEarly,
    kNodePrompt,
    kNodePromptReady,
    kNodeChunk,
    kNodeChunkAck,
    kNodePromptEnd,
    kNodePromptDone,
    kNodeBatch,        // a window of several conversations: NodeBatch, each one's NodeWin, each one's parts, the hand-off
    kNodeBatchReply,   // NodeWinReply (head: every pick), each conversation's picks, then each one's target rows
    kNodeState,        // a conversation's state, the worker's half: NodeState and, on a restore, the bytes
    kNodeStateReply,   // NodeStateReply and, on a save, the bytes
    kNodeDraw,         // a draw or a read on the head's rows of the last window: NodeDraw, then a mask, a bias or picks
    kNodeDrawReply     // NodeDrawReply, then the floats it announces
};

constexpr int kNodeTaps = 8;

struct NodeEarly {
    int32_t session, T, layer, pad;
};
struct NodeWin {
    int32_t session, T, head, want_rows, hist_len, has_sampling;
    int64_t pos;
    /// The drafter's target layers the worker runs, in slot order (-1: none): their rows come back with the picks.
    int32_t n_taps, tap_layer[kNodeTaps];
    /// 1: the window continues the one before it on its drafts (a window sent in two parts, its first row ahead): the
    /// worker runs it only when its last pick is this window's first token, and answers `skipped` otherwise.
    int32_t chain;
    /// The drafts the master's drafter drew for rows 0 .. n_drawn-1 (speculative sampling): their ids and proposals follow
    /// the frame's other parts, and the worker's sampler keeps each by min(1, p/q) instead of comparing it with its own draw.
    int32_t n_drawn;
    /// The prior the window's routers take on the worker (the master's --route-prior-tools / -answer by the reply's phase);
    /// below 0 the worker's own --route-prior.
    float rprior;
    /// The adapter the conversation runs with (adapter::Bank::id; 0: the base model): both nodes load the same --adapter files.
    uint64_t adapter;
};
/// A window of several conversations, as the split pipeline's stage 0 ran them side by side: `n` NodeWin follow, then each
/// conversation's own parts in a window frame's order (tokens, sampling, histories, drawn drafts), then the hand-off of all
/// `rows` rows in the batch window's row order.
struct NodeBatch {
    int32_t n, rows;
};
/// A conversation's state lives on both nodes; the server keeps it whole on the master. A checkpoint's running state (the
/// windows' rings, the compressors' carried rows) and a parked conversation's caches each cross the link: up on a save,
/// back on a restore. `pos`: the position of a running state, the positions of the caches.
struct NodeState {
    int32_t session, op;   // op: kNodeTurnSave, kNodeTurnRestore, kNodeCellsSave, kNodeCellsRestore
    int64_t pos;
};
enum : int32_t { kNodeTurnSave = 1, kNodeTurnRestore, kNodeCellsSave, kNodeCellsRestore };
struct NodeStateReply {
    int32_t n, pad;    // the caches that follow (a cells save); a cells restore's payload starts with one too
    uint64_t bytes;    // the running state's bytes that follow (a turn save)
};
/// One cache of a parked conversation: its entry's fields, then its latents (`k_bytes`) and its index keys (`v_bytes`).
struct NodeCell {
    int32_t format, pad;
    int64_t cells, page_size;
    uint64_t k_bytes, v_bytes;
};
/// The head, its logits and its draws live on the worker. What the server asks of a window's rows after the window (a pick
/// drawn again under a grammar's mask, a row's logits, the picks' log probabilities) and the request's logit bias cross as
/// one frame. `prev`: the row belongs to the window before a window run ahead, whose rows the worker may hold in its place.
struct NodeDraw {
    int32_t session, op;   // op: kNodeDrawResample, kNodeDrawLogits, kNodeDrawLogprobs, kNodeDrawBias
    int32_t row, n, top;   // the row (or the first of `n`), the log probabilities kept a row
    int32_t has_mask, has_bias, prev;
};
enum : int32_t { kNodeDrawResample = 1, kNodeDrawLogits, kNodeDrawLogprobs, kNodeDrawBias };
struct NodeDrawReply {
    int32_t token, pad;
    uint64_t floats;   // the floats that follow: a row's logits, or the rows' log probabilities
};
struct NodeWinReply {
    int32_t head, skipped;   // skipped: a chained window whose first token the pick before it refused; no rows follow
    float worker_ms, start_ms;   // the worker's time in the window, and the part before its layers (its side of the window's start)
    float recv_ms, layers_ms, tail_ms, pad2;   // reading the frame; its layers and head, as launched; the takes, the draws and the wait
};
/// A prompt read's request, as the server made it (model::PrefillRequest), and the drafter's target layers the worker runs.
struct NodePrompt {
    int32_t session, n_tokens, total_tokens, more, between, n_taps;
    int64_t pos, rows_after;
    uint64_t adapter;   // as a window's
    int32_t tap_layer[kNodeTaps];
};
struct NodePromptReady {
    int32_t cap, pad;   // the most rows a chunk may have on the worker
};
/// A chunk: T tokens at pos0, of which the first `cut` stop at the skip layer's compressor, through `n_run` layers; the
/// next chunk's first tokens follow the chunk's (the Engram reads start a chunk ahead), then the rows when the worker
/// runs any layer of it: [T][4][n_embd] and the last FFN's pre-mix [T][kHcCoef].
struct NodeChunk {
    int32_t session, T, cut, n_run, next_T, has_rows;
    int64_t pos0;
    /// The read's skip position (prefillp::far_below, absolute; before the chunk or below 0 too) and whether each layer past
    /// the skip layer starts a window later than the one before it (the stairs): the worker cuts its layers' rows alike.
    int64_t cut_abs;
    /// `far`: the chunk's first rows, which stop at the worker's first layer's compressor, cross as one collapsed row each
    /// ([far][n_embd], what that layer's norm reads) in place of their four streams and pre-mix; the rows after them
    /// cross whole ([T - far][4][n_embd] and their pre-mix).
    int32_t stairs, far;
    /// 1: the chunk's rows are a picture's (input embeddings, their tokens -1): the worker's layers take no Engram rows for
    /// them and route them with the picture bias, as the master's did.
    int32_t pic, pad;
};
/// ... and its answer: the worker's time, and the drafter's target rows of the chunk's last `rows` rows, [tap][rows][n_embd].
struct NodeChunkAck {
    int32_t T, rows, taps, pad;
    int64_t pos0;
    float ms, pad2;
};

}  // namespace basalt::models::deepseek41
