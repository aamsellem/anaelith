// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include <algorithm>
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/node.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions
/// The canonical prompt grid with other slots running (prefill_window_rows): a read's chunks end at multiples of it, the
/// prompt path's widest chunk (PromptPath::kMaxChunk), so a prompt's chunks are the same alone and beside other slots.
constexpr int kGridRows = 16384;

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    bool prompt = false;
    // Only a prompt chunk owns the prompt products. Wide verification always uses decode kernels.
    bool prompt_rows(int rows) const { return prompt && rows > kRows; }
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float* go = nullptr;                                        // [R][gdp out]
    float* lt = nullptr;                                        // a window's rows between a low-rank addition's two factors
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    void* xp = nullptr;                                         // xq repacked for a batch window's products (a batch window of more than kRows rows)
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    void* latq = nullptr;                                       // a window's codes of the latent projections' inputs, when those are narrow
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    void* top_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
};

struct PromptBuffers;
/// Count a prompt chunk's scratch either disjoint for tier placement, or shared as allocated.
uint64_t prompt_work_bytes(const Geometry& g, int R, int64_t context, bool share);
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers& bufs);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    void* screen = nullptr;     // the head screen's scratch
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<uint64_t, core::CapturedGraph> graphs;
    std::set<uint64_t> direct;
    int pending = 0;
    cudaStream_t on = nullptr;  // the stream the pending chain runs on
};

/// What every session's work shares (they run on one stream, one call at a time): a session window's scratch,
/// the drafter's chain scratch, the log probabilities' scratch; and the batch window's: the forward's rows, the head's logits
/// of every row, the pinned staging of the rows' tokens and positions, the graphs by composition.
struct BatchScratch {
    Work solo;
    Drafts draft;                 // its scratch only: each session keeps its io, its picks' log probabilities and its graphs
    float* lp = nullptr;          // row_logprobs' scratch for a session window
    Work w;
    float* logits = nullptr;      // [rows][V]
    int32_t* io_h = nullptr;      // pinned [kStage][2][rows]
    /// The slots' drafts in one chain (draft_batch), a row a slot, on w and the logits: each step's positions, tokens and
    /// picks [2 kMaxDrafts + 1][slots] (and their pinned staging), the first step's states, the block's rows, the picks' log
    /// probabilities [kMaxDrafts][slots][kLogprobStride].
    struct {
        int32_t *io = nullptr, *io_h = nullptr;
        float *hin = nullptr, *cat = nullptr, *x = nullptr, *res = nullptr, *lp = nullptr, *lp_scr = nullptr;
    } dr;
    cudaEvent_t stage_ev[kStage] = {};
    const uint8_t** row_kv = nullptr;     // device [sparse attention layers + the MTP block][kBatchCap]: each row's cache
    const uint8_t** row_kv_h = nullptr;   // pinned [kStage][...]: its staging
    GdpSeg* gseg = nullptr;               // device [kWindowSegsMax]: the segments' DeltaProduct buffers
    GdpSeg* gseg_h = nullptr;             // pinned [kStage][kWindowSegsMax]
    uint64_t* draw_ids = nullptr;         // device [2][kBatchCap]: each slot's draw seed, then its draw index (batch_draw_all)
    int32_t* picks = nullptr;             // device [kBatchCap]: the picks of that call
    int32_t* picks_h = nullptr;           // pinned [kBatchCap]
    kernels::SamplerParams rows_p[kBatchCap];   // the slots' settings batch_draw_together found for this window
    uint64_t stage_n = 0;
    std::vector<void*> bufs;
    model::BatchShared shared;
    ~BatchScratch();
};
/// The shared scratch, the batch window's of `rows` rows for `context` positions (rows 0: none).
bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp, std::string& err);

class Session final : public model::BatchSession {
public:
    explicit Session(Mistral5Model& m, int index = 0) : m_(m), g_(m.geo()), index_(index) {}
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return w_.R; }
    int max_lookup_window() const override {
        // anaelith: a two-node master settles a window by its last kRows block (node_decode), so its windows stay within
        // one block, as the --spec copies did before upstream's 32-row lookups
        if (master()) return std::max(max_window(), std::min(kRows, m_.lookup_rows()));
        return m_.solo_windows() && m_.drafts() >= kMtpDrafts ? w_.R : max_window();
    }
    int window_limit(int64_t pos) const override {
        // Use only already mapped KV pages for extra lookup rows. Crossing a page belongs to the normal reservation.
        return max_lookup_window() > max_window() && pk_.growth(pos + w_.R) != 0 ? max_window() : 0;
    }
    // a short prompt reads as windows of kRows rows beside other requests (the rows of a session window)
    int prompt_fold_window() const override { return kRows; }
    int prompt_fold_rows() const override { return kRows; }
    bool prompt_fold_with_company() const override { return true; }
    int64_t prompt_fold_read_limit() const override { return chunk_from(); }
    bool prompt_fold_headless() const override { return true; }
    bool document_checkpoints() const override { return m_.solo_windows(); }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    // the rounds shaped by what they measured: a draft row runs where the round's cost model says it pays (the drafter's
    // history follows every kept row, drafted or not)
    bool measured_rounds() const override { return true; }
    // a batch window runs its launches directly: its composition (each slot's rows and keys' bound) rarely repeats, and a
    // graph's capture and instantiation cost more than the launches it saves
    bool batch_captured() const override { return false; }

    // session_state.cpp: the cells from the model's KV pool, the conversation's state for checkpoints and swaps
    model::Result kv_back(int64_t positions) override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    // two nodes: the worker's card is the short one, and a long read there runs in chunks half as wide beside another slot's
    // state (Flash: 29K tokens in 35 s against 22)
    bool prompt_room_pays(int64_t tokens) const override { return pair_h_ != nullptr && tokens >= 4096; }
    void kv_trim(int64_t positions) override;
    void kv_room_take() override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    size_t running_bytes() const override;
    // anaelith graft (an experiment, tools only): the kept DeltaProduct states [layers][heads][V][K] and their size, the cells of
    // [pos, pos + n) between the card and the host, and a probe that carries two more states through every prompt scan
    int64_t first_user_turn(const int32_t* ids, int64_t n) const override { return std::find(ids, ids + n, 3) - ids; }
    int64_t last_user_turn(const int64_t* ids, int64_t n, int64_t from) const override {
        for (int64_t i = n - 2; i > from; --i)
            if (ids[i] == 3) return i;   // [INST]
        return -1;
    }
    // [INST] [/INST] [AVAILABLE_TOOLS] [TOOL_RESULTS] [TOOL_CALLS] [SYSTEM_PROMPT]
    bool opens_message(int32_t t) const override { return t == 3 || t == 4 || t == 5 || t == 7 || t == 9 || t == 17; }
    bool splices_cells() const override { return !worker(); }   // (a worker's cells move as its master says)
    int splice_few() const override { return dear_reads() ? windows_to() : 320; }   // 320: a routed read of fewer costs no more
    int splice_run_up() const override { return 192; }
    // Flash on two Olares Ones: 350 tokens in 1.9 s, 1,400 in 3.2, 5,000 in 5.5 (routed reads, both halves), 40,000 in 31; row by row 50
    // tokens in 0.6 s and 363 in 2.5, the states and cells that cross the link with them
    double splice_read_rate() const override { return dear_reads() ? 1.35 : 7.0; }
    SpliceCosts splice_costs() const override { return dear_reads() ? SpliceCosts{1.7, 0.3, 0.0065} : SpliceCosts{}; }
    size_t splice_bytes(int64_t n) const override { return (size_t) n * (size_t) (cs_ + (master() ? worker_cells_ : 0)); }
    model::Result cells_out(int64_t pos, int64_t n, uint8_t* host) override;
    model::Result move_cells(const std::vector<CellMove>& moves) override;
    void hold_prompt(bool on) override;
    // the low-rank additions (BASALT_LORA): this conversation's next windows and reads with or without them
    bool has_cvec() const override { return m_.lora(); }
    bool cvec_default() const override { return m_.lora_default(); }
    model::Result set_cvec(bool on) override;
    bool disk_identity_extra(std::string& out) const override {
        if (m_.lora()) out = "lora " + m_.lora_id();
        return true;
    }
    model::Result cells_in(int64_t pos, int64_t n, const uint8_t* host) override;
    size_t graft_state_floats() const { return gs_floats_; }
    bool graft_state(float* host, bool to_host);
    bool graft_cells(uint8_t* host, int64_t pos, int64_t n, bool to_host);
    size_t graft_cell_bytes() const { return (size_t) cs_; }
    bool graft_probe(const float* p0, const float* p1);   // null: off
    bool graft_probe_read(float* p0, float* p1);
    void graft_capture(std::vector<float>* q) { graft_q_ = q; }   // null: off; [layer, rows, rows x (heads x dim)] a layer and window
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    // two nodes: the worker holds about as many cells again
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * (size_t) cs_ * (m_.node_role() == 1 ? 2 : 1); }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    int batch_rows() const override { return m_.batch_rows(); }

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// The slots' drafts in one chain, a row a slot (the window kernels: each row's picks are its own chain's).
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// With other slots: a read's chunks on the grid, each read on the serving thread between their rounds (never beside
    /// them: the prompt path lends the expert tier the windows read, and gives it back before the next round).
    /// On two nodes the windows run inside a piece, so it is as wide there: a narrower one copies in as many experts for fewer rows.
    int prefill_window_rows() const override { return m_.slots() > 1 ? kGridRows : 0; }
    /// Alone it is cut as a read of one conversation would be: the pieces overlap across the calls, and a new chat waits for one.
    int prefill_alone_min_rows() const override { return master() ? 4096 : 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;

    // session_node_pair.cpp: two conversations on two nodes: one's window runs on the master while the worker runs the
    // other's. Stage 0 is the master's blocks, stage 1 the exchange with the worker (on the server's second thread); the
    // drafter is the worker's, so a window's drafts are made before the other's frame leaves.
    bool split_pipeline_capable() const override { return pair_h_ != nullptr; }
    bool split_pipeline_draft_on_stage1() const override { return true; }
    bool split_pipeline_drafts_ahead() const override { return pair_h_ != nullptr; }
    model::Result decode_batch_stage0(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) override;
    model::Result decode_batch_stage1(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n) override;
    model::Result decode_kept(model::ModelSession* const* peers, const int* kept, int n) override;

    // session_node_read.cpp: the read whose last piece said `more` does not go on now
    void end_prompt() override;

    // session_node.cpp: a worker runs the master's frame `f` (its session index read) and answers it; false: the link is
    // broken (`err`)
    bool node_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err);
    /// A master has just connected: what the one before asked to last is over.
    void node_opened() { lora_on_ = false, hold_prompt_ = false, last_pos_ = -1, draft_status_ = {}; }

protected:
    // session_batch.cpp: the batch driver's hooks (model/batch_driver.hpp)
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    bool batch_draw_rows(const model::BatchView& v);
    bool batch_end(std::optional<cudaError_t> synced) override;

private:
    friend class PromptPath;
    /// A batch window's segment: its session's rows [row0, row0 + rows) at pos, its keys' bound.
    /// sdsa's `state` for each segment's MTP cache (a batch of drafts); -1: the caller's cache `c` for every row.
    static constexpr int kMtpState = -2;
    struct Seg {
        Session* s;
        int row0, rows;
        int64_t pos, keys;
    };
    const SdsaCache& seg_cache(const Seg& sg, int state) const;
    void stage_row_kv(int slot, bool mtp);
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool settle(int64_t pos, std::string& err);
    /// The cells of `positions` positions backed (and the state with the first): false with `err`, `refused` when the
    /// pool or the card is short (nothing changed).
    bool ensure(int64_t positions, bool& refused, std::string& err);
    model::Result ensured(int64_t positions);
    int64_t keys_of(int64_t last) const;
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    /// `vhead`: the head in its two stages, exact on the rows a list of at most kSamplerNarrowMax reads (kVheadTop), or on
    /// those a greedy pick or a min_p of kVheadMinP or more keeps (kVheadFloor); kVheadNone: the whole head.
    static constexpr int kVheadNone = 0, kVheadTop = 1, kVheadFloor = 2;
    static constexpr float kVheadMinP = 0.005f;
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead = kVheadNone);
    /// The last window's logits exact on every row: the whole head again over the rows' states after a two-stage one.
    bool ensure_exact_logits(std::string& err);
    bool check(std::string& err);
    /// When x is null the previous kernel wrote the input codes to w.xq or the prompt's input planes.
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y);
    void lora(Work& w, const LoraPair& l, int rows, float* y, int64_t ld_y);
    void undo(const BlockWeights& b, int rows, float* y);
    void latent(Work& w, const Bf16& m, const float* x, int rows, float* y);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    void body(Work& w, int rows, int head, int64_t keys, bool window, int only_block = -1, int vhead = kVheadNone, int64_t prompt_end = 0);
    // `xq`: the input's q8_1 codes are in w.xq already (a window's stream_step wrote them)
    void gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out, bool xq = false, int state = -1, int64_t prompt_end = 0);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only, bool xq = false, int state = -1);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm = nullptr);
    ::basalt::kernels::RouterArgs router_args(const Work& w, const MoeWeights& mw, int rows) const;
    const int32_t* moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids);
    int chunk_from() const;
    int windows_to() const;   // the rows up to which a read always runs in windows
    bool in_windows(int rows) const;
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    bool prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err);
    bool prompt_end(std::string& err);
    void window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq = false);
    void glu(Work& w, float* h, int64_t n);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                        bool* compact = nullptr);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    void draft_chain(int n, int64_t keys);
    /// The checks before a chain of `n` drafts at `pos` (its state settled to pos): the drafts it can make (0: none).
    model::Result draft_ready(int64_t pos, int& n);
    void draft_rows(int rows, int n, int64_t keys);

    // session_node.cpp: the master's calls through the link
    bool master() const { return m_.node_role() == 1; }
    bool worker() const { return m_.node_role() == 2; }
    /// A model as large as Flash over two machines: every read copies in the experts off both cards, one machine after the other.
    bool dear_reads() const { return master() && g_.n_embd > 4096; }
    platform::NodeLink* link(std::string& err);
    /// Before anything that is not a window: one run ahead goes (--node-chain).
    void drop_ahead(const char* by);
    /// The conversation's cells are half moved: nothing goes on from them, here and on the other node, until a state is restored.
    void cells_lost();
    /// This node's half of a window: the checks, the settling, the blocks, its streams on the host.
    model::Result node_front(const model::DecodeRequest& r);
    bool node_send(platform::NodeLink& l, const model::DecodeRequest& r, const float* rows, std::string& err);
    static constexpr int64_t kBackAhead = 256;
    model::Result node_decode(const model::DecodeRequest& r);
    model::Result node_recv_window(platform::NodeLink& l, const model::DecodeRequest& r, bool chained);
    // --node-chain (a master, one conversation): when a window repeats earlier text, the window that would follow runs on
    // this node and leaves behind it, so the worker does not wait for this node while text is copied. This node keeps
    // the state the window before it had (its kept DeltaProduct states and convolutions, its tokens to run again) and puts
    // it back when the worker skips the window run ahead; the worker runs it only when it follows the window before.
    struct Chain {
        bool on = false, pending = false, has_sp = false;
        int T = 0;
        int64_t pos = 0, w_pos = 0;
        int32_t tok[kRows] = {};
        std::vector<int32_t> w_tok;
        kernels::SamplerParams sp;
    } chain_;
    float *chain_gs_ = nullptr, *chain_gconv_ = nullptr;
    bool chain_lone_ = false;   // the window in hand follows enough of this conversation's own (lone_window)
    int chain_wait_ = 0, chain_miss_streak_ = 0;
    uint64_t chain_sent_ = 0, chain_held_ = 0, chain_dropped_ = 0;
    uint64_t chain_why_[5] = {};   // windows not run ahead: shape, sampling, state, waiting after misses, no copy found
    static constexpr int kChainMatch = 16, kChainRows = 4;
    int chain_propose(const int32_t* ctx, int n, int32_t* out, int max_k) const;
    bool chain_same_sampling(const kernels::SamplerParams* sp) const;
    bool chain_try(const model::DecodeRequest& r);
    bool chain_take(const model::DecodeRequest& r, model::Result& res);
    void chain_drop();
    bool chain_restore(std::string& err);
    void chain_set(bool pending) {
        chain_.pending = pending;
        m_.chain_owner() = pending ? this : nullptr;
    }
    void chain_missed() {
        chain_miss_streak_ = std::min(chain_miss_streak_ + 1, 4);
        chain_wait_ = 1 << chain_miss_streak_;
    }
    // a worker: its last window, which a chained one must follow
    std::vector<int32_t> last_tok_, last_picks_;
    int64_t last_pos_ = -1;
    model::Result node_prefill(const int32_t* tokens, const float* embeds, int n_tokens, int64_t pos, const model::PrefillRequest* r);
    /// `out`: the reply's bytes (at most `out_bytes`; `out_vec` instead: as many as come).
    model::Result node_call(const NodeCall& c, const platform::LinkPart* payload, size_t n_payload, void* out, uint64_t out_bytes,
                            int32_t* token, int64_t* value, bool answer = true, std::vector<uint8_t>* out_vec = nullptr);
    int64_t worker_running_ = -1;   // the worker's running state's bytes and those of a position's cells there (asked once)
    int64_t worker_cells_ = 0;
    int64_t worker_running_bytes();
    model::Result restore_local(const core::ConversationKv& k, int64_t positions);
    model::Result node_draft_begin(int32_t anchor, int64_t pos, int n);
    model::Result node_draft_end(int32_t* ids, float* conf, int max_n, int& n);
    /// Drafts asked for ahead of the other conversation's window: read off the link by whoever reads it next.
    struct Owed {
        bool ready = false;
        int n = 0;
        int32_t ids[kMaxDrafts] = {};
        float conf[kMaxDrafts] = {};
        model::Result res;
    } owed_;
    bool draft_ahead_ = false;
    void owed_read(platform::NodeLink& l);
    void owed_all(platform::NodeLink* l, const std::string& err);
    /// A worker: whether its drafter can run beside a window (its experts and its buffers are all its own), its chain on the
    /// pair's stream, and a chain's answer.
    bool drafts_beside() const;
    model::Result draft_beside(int32_t anchor, int64_t pos, int n);
    model::Result draft_launch(int32_t anchor, int64_t pos, int n, bool beside);
    bool draft_reply(platform::NodeLink& l, int max_n, std::string& err);
    // session_node_read.cpp: a read on two nodes, and the other conversations' windows inside its passes
    /// In scope: a window of a conversation runs with another's read open (its experts held in place, its path kept).
    class Beside {
    public:
        explicit Beside(Session& s, bool on = true);
        ~Beside();
        Beside(const Beside&) = delete;
        Beside& operator=(const Beside&) = delete;

    private:
        Session& s_;
        const bool on_;
    };
    bool windows_beside() const;
    void piece_log(const char* who, int rows, int64_t at, double run_ms, double wait_ms);
    bool pauses() const;
    bool pause(std::string& err);
    bool serve_beside(std::string& err);
    model::Result read_answer(platform::NodeLink& l);
    model::Result node_prefill_beside(const int32_t* tokens, const float* embeds, int n_tokens, int64_t pos, const model::PrefillRequest* r);
    bool read_settled(std::string& err);
    bool node_read_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err);
    const std::function<bool()>* windows_ = nullptr;   // the server's, while node_prefill runs
    double beside_ms_ = 0, beside_sync_ms_ = 0;        // a piece: the time in its stops for windows, and waiting for the card before them
    int beside_n_ = 0, beside_on_ = 0;                 // its stops, and the blocks launched inside a window's wait
    void read_meanwhile(platform::NodeLink& l);
    bool read_more_ = false;                           // the worker keeps this session's read open
    /// The streams of a node's rows at the cut go through m_.node_rows(), its row 0 at position node_at_: a master's
    /// forward writes them there, a worker's reads them from there in place of the embedding.
    void cut_rows(Work& w, int rows, int64_t pos0, bool out);

    // session_feat.cpp: BASALT_FEAT_DUMP, a block drafter's training rows written as a worker reads a prompt
    struct FeatDump {
        std::vector<int> blocks;        // this node's blocks whose mixer input is a feature; the final state is the last
        int n_feat = 0, dim = 0, cap = 0;
        uint16_t* proj = nullptr;       // device [n_feat][dim][n_embd] BF16 (null: the features whole)
        float* top = nullptr;           // device: a slice of the draft head's logits
        int32_t *pick = nullptr, *pick_h = nullptr;
        float* host = nullptr;          // pinned [n_feat][cap][dim]
        FILE* file = nullptr;
        bool on = false;                // a read is open and fits
        int64_t pos0 = 0, records = 0, tokens = 0, skipped = 0;
        int rows = 0;
    } fd_;
    int feat_row0_ = 0;                 // the open read's row of the next body call's first row
    bool feat_open(std::string& err);
    void feat_begin(int64_t pos0, int rows);
    void feat_capture(Work& w, int feat, const float* x, int row0, int rows);
    void feat_final(Work& w, const float* hn, int row0, int rows);
    void feat_end(const int32_t* tokens, int done);

    Mistral5Model& m_;
    const Geometry& g_;
    const int index_;                  // among the model's sessions: names it to the other node
    float *pair_h_ = nullptr;          // pinned [kRows][kStreams][n_embd]: a window's streams while two conversations run
    float *cut_h_ = nullptr;           // where cut_rows puts them (null: the model's node_rows)
    int64_t worker_backed_ = 0;        // the positions the worker said it backs
    int64_t node_at_ = 0;
    int node_bytes_ = 4;   // of a value of the rows at the cut: 2 while a prompt chunk's cross
    bool draft_sent_ = false;
    model::Result draft_status_;
    std::vector<int32_t> pf_tokens_;   // a worker's read: its tokens, first position, count, whether it runs in windows
    int64_t pf_pos_ = 0;
    std::future<std::string> node_send_;   // a master: the piece of a read on its way to the worker, and what went wrong with it
    std::string node_send_err_;
    // a worker: the piece that runs while the next one is received. pf_in_ is set once its last rows' copy to the card is launched
    // (pf_in_ev_ after it), pf_in_end_ the position after them until then
    std::future<model::Result> pf_run_;
    std::atomic<bool> pf_stop_{false};   // the master no longer wants the read (kNodeStop)
    const std::function<bool()> pf_stop_fn_ = [this] { return pf_stop_.load(); };
    static constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass
    cudaEvent_t stop_ev_[2] = {};
    bool halted_ = false;                  // the last lone chunk stopped on its way
    std::promise<void> pf_in_;
    cudaEvent_t pf_in_ev_ = nullptr;
    int64_t pf_in_end_ = -1;
    bool pf_failed_ = false;
    model::Result node_step(int64_t pos0, int rows, int bytes);   // session_node_prompt.cpp, as the two below and node_prefill
    bool node_prompt_frame(platform::NodeLink& l, const platform::LinkFrame& f, std::string& err);
    /// A master: a read alone left open for its next part: where it started and ends now, the tokens it was opened for behind that, the
    /// pieces the worker has not answered.
    struct Ahead {
        int64_t pos = 0, end = 0;
        int rest = 0, owed = 0;
    } pf_ahead_;
    bool read_closed(std::string& err);
    bool node_step_answer(platform::NodeLink& l, std::string& err);
    int pf_n_ = 0;
    bool pf_windows_ = false;
    double front_ms_ = 0, worker_ms_ = 0, link_ms_ = 0;
    // BASALT_PROMPT_PROF=1: a prompt chunk's time by part (GDP mixer, sparse attention, dense MLP, routed experts, shared
    // expert), measured with events around each, logged at the read's end
    // gdp's products in, attention, mlp, experts, shared, head, gdp's recurrence, gdp's gate and out; a prompt's also: the
    // streams' reads and writes, gdp's convolution, attention's products and keys, its selection, the router and the
    // latent rows, the wait for the experts' copies
    double prof_ms_[14] = {};
    bool prof_prompt_ = false;   // inside a profiled prompt chunk
    uint64_t prof_windows_ = 0;
    static bool window_prof();   // BASALT_WINDOW_PROF=1: a decode window's time by part, logged every 500 windows
    void window_prof_log();
    void prof_prompt_log(const char* who);
    int64_t prof_rows_ = 0;
    cudaEvent_t prof_ev_[2] = {};
    void prof_mark(int part);   // the time since the last mark to `part` (-1: only the mark)
    uint64_t node_windows_ = 0;
    cudaStream_t stream_ = nullptr;
    // a window's routed experts run beside the block's mixer and shared expert: forked to side_ after the block's
    // reads, joined before their merge
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work w_;                                  // a window's (the shared BatchScratch::solo)
    core::PooledKv pk_;                       // the cells and the state, from the model's KV pool
    int64_t backed_ = 0;                      // the positions backed
    int64_t cs_ = 0;                          // the cell stride
    uint8_t* cells_ = nullptr;                // the cells' range: position p's at cells_ + p * cs_
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][record stride][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    float* graft_p_[2] = {};   // device: the probe's states (graft_probe)
    std::vector<float>* graft_q_ = nullptr;
    bool hold_prompt_ = false;
    bool lora_on_ = m_.node_role() == 0 && m_.lora_default();   // BASALT_LORA: with the additions, or the pack as it is where that is an ablated one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    std::set<uint64_t> nocapture_;   // shapes whose graph found no device memory: they run direct
    float* logits_ = nullptr;                // [w_.R][V]
    bool head_exact_ = true;                 // false when mx_vhead ran: the exact head runs when the logits are read
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [w_.R][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the previous state, immediately before tap_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    bool win_inplace_ = false;   // the window's one row updated the kept states in place: settle has nothing to copy
    int win_row0_ = 0;                       // its first row in the window it shared with other sessions
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP caches hold earlier positions, h_last_ holds this row
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    const std::function<bool()>* stop_ = nullptr;   // the read in hand's stop test (prefill_chunk only)
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    PromptPath* prompt_ = nullptr;
    std::vector<Seg> segs_;                  // the leader's, while a batch window is staged and run
    bool any_head_ = false;
};

}  // namespace basalt::models::mistral5
