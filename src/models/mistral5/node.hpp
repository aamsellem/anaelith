// src/models/mistral5/node.hpp - the frames of a Mistral 5 run on two nodes (docs/architecture/two-node.md): the master
// holds the embedding and the blocks before the cut and drives the server; the worker holds the blocks from the cut,
// the head, the sampling and the MTP drafter. What crosses is the residual streams where the cut stands, [rows][kStreams]
// [n_embd] floats, the window's tokens and sampling, and the picks back. The worker's session mirrors the master's calls:
// every call of the master's session that changes a conversation's state is a frame, and the worker runs the same session
// code on its blocks with the streams in place of the embedding.
//   kNodeDecode -> kNodeDecodeReply   a decode window: NodeDecode, tokens, [sampling], [histories], the streams
//   kNodePrefill -> kNodeAck          a prompt read opens: NodePrefill, its tokens (none for a picture)
//   kNodeStep -> kNodeAck             a piece of it: NodeStep, the streams of its rows. The worker receives a piece while it runs
//                                     the one before, and answers that one then: the master is two answers behind at most
//   kNodePrefillEnd -> kNodeAck       the read ends: NodeStep (rows: the tokens read; whole: the conversation goes on from them)
//   kNodeReadOpen, Step, End          the same read beside other conversations' windows: a piece is answered once it has run
//   kNodeDraftBegin                   the drafter's chain: NodeDraft (no answer)
//   kNodeDraftEnd -> kNodeDraftReply  its drafts: NodeDraft (n: the most wanted) -> NodeDraftReply, ids, confidences
//   kNodeCall -> kNodeCallReply       the head's other calls and the cells': NodeCall, its payload -> NodeCallReply, floats
//   kNodeChainDrop                    a window run ahead is dropped: the worker's rows of it go (no answer)
//   kNodeStop                         the read in hand is no longer wanted: the worker leaves the piece it runs at the next few blocks and
//                                     answers it as any other (no answer of its own; nothing to do when the piece was done)
// A prompt that changed in its middle (docs/architecture/changed-prompts.md) moves, saves and puts back cells on both nodes: the worker's
// first, and what fails on either leaves the conversation unknown on both (kNodeCallLost), so nothing goes on from half of it.
// kNodeError answers any request with text; kNodeAck and kNodeCallReply carry a model::Status and its message.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

enum : uint16_t {
    kNodeError = 1,
    kNodeBye,
    kNodeDecode,
    kNodeDecodeReply,
    kNodePrefill,
    kNodeStep,
    kNodePrefillEnd,
    kNodeAck,
    kNodeDraftBegin,
    kNodeDraftEnd,
    kNodeDraftReply,
    kNodeCall,
    kNodeCallReply,
    kNodeChainDrop,   // a window run ahead that the server did not ask for: int64 its position (no answer)
    kNodeStop,        // int32 the session (no answer)
    kNodeReadOpen,    // a read beside other conversations' windows (session_node_read.cpp): NodePrefill, its tokens -> kNodeAck
    kNodeReadStep,    // a piece of it: NodeReadStep, its streams -> kNodeAck, once the piece has run
    kNodeReadEnd,     // it stops before its last piece: NodeReadStep -> kNodeAck
};
/// The frames' version, in both hellos: nodes of different builds refuse each other. 2: conversations changed in their middle, kNodeStop.
/// 3: a prompt's pieces in BF16, one on its way while the one before runs.
/// 4: two conversations at once. 5: low-rank additions, by conversation.
inline constexpr int kNodeProtocol = 5;

struct NodeDecode {
    int32_t session, n_tokens;
    int64_t pos;
    int32_t want_rows, want_next, want_logits, has_sampling;
    int32_t hist_len, chained;   // chained: a window run ahead (--node-chain), run only when it follows the window before
};
struct NodeChainDrop {
    int32_t session, pad;
    int64_t pos;   // the dropped window's position
};
/// A chained window's answer when the worker did not run it (the window before it left a draft or did not end on its
/// first token): NodeDecodeReply::status, no picks.
inline constexpr int32_t kNodeChainSkipped = -77;
struct NodeDecodeReply {
    int32_t status, n_picks;   // the picks that follow (row_tokens, else the next token), then n_vocab logits when asked
    int32_t has_logits, msg_bytes;   // a refusal's or an error's text follows instead
    float worker_ms, pad;
};
struct NodePrefill {
    int32_t session, n_tokens, pic, pad;
    int64_t pos;
};
struct NodeStep {
    int32_t session, rows;
    int64_t pos0;
    int32_t bytes;   // of a value of its streams: 4 (floats), or 2 (BF16, a prompt chunk's)
    int32_t whole;   // kNodePrefillEnd: the conversation goes on from these rows, fewer than the read was opened for
};
struct NodeReadStep {
    int32_t session, rows;
    int64_t pos0;
    int32_t last, more;   // last: the read ends with this piece (no kNodeReadEnd); more: another part of the prompt follows it
    int32_t bytes, pad;   // as NodeStep's
};
struct NodeAck {
    int32_t status, msg_bytes;   // the message follows
    float ms, pad;
};
struct NodeDraft {
    int32_t session, anchor, n, ahead;   // ahead: another conversation's window follows, the drafts are made beside it
    int64_t pos;
};
struct NodeDraftReply {
    int32_t status, n;   // n ids, then n confidences
};
enum : int32_t {
    kNodeCallBias = 1,   // a: has a bias (n_vocab floats follow)
    kNodeCallResample,   // a: row, b: has a mask ((n_vocab + 31) / 32 words follow), c: has a bias (n_vocab floats after it)
    kNodeCallLogprobs,   // a: row0, b: n, c: top; n picks follow -> n * kLogprobStride floats
    kNodeCallLogits,     // a: row -> n_vocab floats
    kNodeCallHistory,    // pos: n tokens follow
    kNodeCallKvBack,     // pos: positions
    kNodeCallKvTrim,     // pos: positions (no answer)
    kNodeCallLowMemory,  // a: low -> the reply's value: the expert slots
    kNodeCallRunningBytes,    // -> value: the worker's running state's bytes, token: a position's cells' bytes
    kNodeCallRunningSave,     // pos -> the running state's bytes
    kNodeCallRunningRestore,  // pos, the running state's bytes follow
    kNodeCallCellsSave,       // pos: positions -> their cells' bytes
    kNodeCallCellsRestore,    // pos: positions, their cells' bytes follow
    kNodeCallCellsMove,       // a: moves, that many NodeMove follow (Refused: nothing was touched)
    kNodeCallCellsOut,        // pos, a: positions -> their cells' bytes
    kNodeCallCellsIn,         // pos, a: positions, their cells' bytes follow
    kNodeCallHold,            // a: the prompt path stays open between short reads (no answer)
    kNodeCallLost,            // the conversation's cells are half moved: nothing goes on from them until a state is restored (no answer)
    kNodeCallReadOver,        // the read whose last piece said `more` does not go on now (no answer)
    kNodeCallLora,            // a: the conversation's next windows and reads run with the low-rank additions (no answer)
};
struct NodeMove {
    int64_t from, to, n;
};
/// Whether `moves` are stretches of a context, in order and apart at both ends (what core::cells_move takes).
inline bool node_moves_ok(const NodeMove* moves, size_t count, int64_t context) {
    int64_t from = 0, to = 0;
    for (size_t i = 0; i < count; ++i) {
        const NodeMove& m = moves[i];
        if (m.n < 1 || m.n > context || m.from < from || m.to < to || m.from > context - m.n || m.to > context - m.n) return false;
        from = m.from + m.n, to = m.to + m.n;
    }
    return count > 0;
}
struct NodeCall {
    int32_t session, op, a, b, c, pad;
    int64_t pos;
};
struct NodeCallReply {
    int32_t status, token;      // a resample's pick
    int64_t value;              // the low-memory call's expert slots
    uint64_t bytes;             // the bytes that follow (floats, or a state's bytes)
    int32_t msg_bytes, pad;     // then the message
};

}  // namespace basalt::models::mistral5
