// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into two alternating staging buffers. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "basalt/core/ahead_reads.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/routed_split.hpp"

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// A prompt can borrow the tail of the expert arena. Only the allocations outside it need freeing.
struct PromptBuffers {
    std::vector<void*> owned;
    uint8_t* base = nullptr;
    size_t left = 0;
    void* take(size_t bytes, bool& ok);
};

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 2, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent]. The buffers hold max_pairs pairs (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false, bool down_sectors = false);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;
    /// The widest chunk when the experts are in a GGUF's types (Flash's IQ3_XXS and Q3_K): their products run on MMQ, which
    /// decodes an expert's weights once a launch whatever its rows, so a chunk is wide (an expert then has some 160 rows
    /// to its decode) and its experts run in slices of kMmqSlice pairs, the FP32 hidden rows of one slice at a time.
    static constexpr int kMmqChunk = 8192;
    static constexpr int kMmqSlice = 16384;

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes the placement holds for it (the rest is borrowed while prompts are read; a routed read keeps its choices'
    /// few hundred KiB once it has run).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The pack's kinds of expert layers beside MXFP4: EXL3 (fp16 decode buffers) and GGUF types (MMQ buffers).
    using Kinds = PromptKinds;   // the pack's kinds of expert layers beside MXFP4 (model.hpp)
    static Kinds kinds(const Mistral5Model& m);
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows, Kinds k);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context, Kinds k);

    /// A profile's marks inside the experts (BASALT_PROMPT_PROF): called with a part's index once its kernels are launched.
    std::function<void(int)> mark;
    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Already begun with buffers that wide, it only picks between a routed read
    /// and a pass; after decode windows (windows_ran()) it opens again.
    /// On a memory shortage, restore the tier and set windows for the rest of this read; also where a read that only pays as a routed
    /// one (`routed_only`) cannot be one.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err, bool routed_only = false);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// A short last piece of a read, of at most kTailRides rows, rides in the read's last pass as one more chunk with a stream
    /// of its own, sized to it (a chunk of the pass limit would be a whole sweep of the staging for a few rows). `rows` is that
    /// piece (0: none); set before begin() so that it lends the room, and before the read's passes are planned.
    static constexpr int kTailRides = 4096;
    void ride(int rows) { ride_ = mmq_layers() || exl3_layers() ? 0 : std::min(rows, kTailRides); }   // (those: one of the pass's chunks)
    int tail_ride() const { return ride_; }
    /// The chunks a pass takes: pass_cap() of the full width and, when begin() had room for it, the short one.
    int pass_slots() const { return pass_cap() + (tail_streams_ ? 1 : 0); }
    /// The most rows the short last chunk of a pass holds (0: there is no stream for it).
    int tail_stream_rows() const { return tail_streams_ ? tail_rows_ : 0; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    /// Restore borrowed expert storage and publish the tables after a prompt, image or KV allocation.
    /// `later`: the experts come back window by window (ExpertTier::refill).
    bool restore_tier(cudaStream_t st, std::string& err, bool later = false);
    bool began() const { return began_; }
    /// Decode windows ran while the path was open: they can move the tier's copies, which its tables point at.
    void windows_ran() { aged_ = began_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Prepare the staging buffers for a pass.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores. Null x uses input_planes().
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// A GDP read leaves both products' inputs in xa, each rounded from the same normed value.
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st, bool add);
    /// y += a low-rank addition of the rows whose codes are in `planes` (Session::lora).
    void lora(const LoraPair& l, const void* planes, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The planes mx8 read last: of an update's product (`out`), or of any other.
    const void* last_planes(bool out) const { return out ? out_act_ : act_; }
    /// A preceding kernel can write the next product's MXFP8 activation planes directly.
    void* input_planes() { return out_act_; }
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs as two BF16 terms, `x` [2][rows][n_embd]: the rounded
    /// values, then what the rounding lost (StreamRead::out_bf16 and out_bf16_lo). The latent projection reads the first
    /// (lat [rows][n_latent] = x . lat_down^T), the router's scores both (two products, near-FP32), then its choice (ids,
    /// rw) as kernels::router_select makes it.
    void route(const uint16_t* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// Round the latent rows `lat` [rows][n_latent] to MXFP8 input planes and run MoE layer `l` for choices `ids` [rows][k] into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    /// More rows of the same read follow the step in hand: a ring goes on with the next pass's first experts meanwhile.
    void more(bool m) { ring_more_ = m; }
    /// The CPU's rows of a routed read into `out` (after experts(), before the rows are combined). Nothing otherwise.
    void cpu_merge(float* out, cudaStream_t st);
    /// A routed read whose experts' rows have room of their own: ask() sends a layer's choices to the host in the place of
    /// experts(), the block's mixer and shared MLP are launched, and experts_routed() then computes the experts, so the card works
    /// while the link and the pool do.
    bool beside() const { return routed_ && ex_own_; }
    void ask(const float* lat, const int32_t* ids, int rows, cudaStream_t st);
    void experts_routed(int l, int rows, float* out, cudaStream_t st);
    // A routed read: at most a chunk of rows, every expert off the card in RAM, no second card. Copying in all of them costs the
    // same for any read, and most take a few rows of a short one. So each layer's choices come back to the host first: the
    // experts with the most rows are copied in, the CPU pool computes the others from their RAM copies as it does a window's,
    // split so that the link and the pool end together. The staging holds what one layer copies in and the tier keeps its
    // copies. A read goes this way when the measured link, pool and card say it takes less than copying all of them in
    // (routed_split.hpp), so a fast link keeps it to short reads or to none.
    // EXL3 experts (Flash) are streamed (experts_streamed): decoding an expert costs the card about what the link takes to bring it, so a
    // layer's experts are put in the order they arrive - on the card, over the link, off the drive - and each kEx3Batch of them is decoded
    // and multiplied once it is there, while the link and the pool go on. The pool reads the float rows as they are. An expert only the
    // pack holds is read around the file cache, always for the card (the pool would fault it in a page at a time).
    int routed_stage(int rows) const;           // the experts a staging half holds then: the layer in hand and the copies ahead share the two
    int routed_most() const { return exl3_layers() ? 6144 : kMaxChunk; }   // the widest routed read: its page-locked rows (EXL3: 6 KB each, twice)
    /// Whether a read of `rows` rows pays as a routed one.
    bool routed_pays(int rows);
    /// Before a read: its pieces are judged by what is measured and off the card now.
    void judge_routed() { judged_rows_ = -1; }
    /// The path is open for a streamed read whose rows are still to come (another node computes them): the first layer's likeliest experts
    /// are brought meanwhile.
    void warm(int rows);
    bool routed() const { return routed_; }
    /// Pack paired-head SDSA indexer key and query panels into dead w_->go scratch (zero extra VRAM).
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);

    /// The weights of a latent projection for bf16() and route(): the matrix's own, or widened into the scratch wide() has.
    const uint16_t* wide(const Bf16& m, cudaStream_t st);

private:
    Mx8 wide(const Mx8& m, cudaStream_t st);
    void mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                 bool accumulate, cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int l, int rows);
    size_t staging_bytes() const { return 2 * (size_t) stage_n_ * m_.stage_slot() + 4096; }
    cudaError_t alloc_all();
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    PromptBuffers bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    // Conversion scratch before the routed output, before the mixer update and beside the scan output.
    uint16_t *route_act_ = nullptr, *act_ = nullptr, *out_act_ = nullptr;
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    uint8_t* wide_ = nullptr;           // a matrix kept in fewer bits, in MXFP8 for its product
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool ready = false;       // already staged for the next use of this layer
        int file = -1;            // anaelith: only the pack holds it: its place in ahead_'s order
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    core::AheadReads ahead_;                         // the pack's experts, read ahead of issue() pass after pass
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // experts in a GGUF's types (expert_layout's not MXFP4): MMQ products on q8_1 rows. The latent rows as FP32 (latent()),
    // their q8_1 copies gathered by pair, the hidden rows FP32 then q8_1, the pairs' identity for the up product's rows.
    void* mmq_ = nullptr;   // prefill::mmq::Context
    const float* lat_f32_ = nullptr;
    void *mq_a_ = nullptr, *mq_h8_ = nullptr;
    float* mq_h_ = nullptr;
    int32_t* mq_ident_ = nullptr;
    int32_t* mq_rel_ = nullptr;      // device [2 n_expert + 2]: each slice's bounds from its first pair
    int32_t* mq_bounds_h_ = nullptr; // pinned [n_expert + 1]: a layer's bounds, read back to cut the slices
    int32_t* mq_rel_h_ = nullptr;    // pinned [kStage][2 n_expert + 2]
    uint64_t mq_n_ = 0;
    /// A layer whose experts are a GGUF's types (MMQ), or EXL3 (their own grouped kernels, a chunk read in calls of whole experts).
    bool exl3_layer(int l) const;
    bool mmq_layers() const;
    bool exl3_layers() const;
    void experts_mmq(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);
    void experts_exl3(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);
    void ring_wait(int l, int b, cudaStream_t st);   // batch b of layer l is in for the work on `st` from here on
    void ring_read(int l, int b, cudaStream_t st);   // its experts have been read by the work on `st` so far
    // EXL3 (prefill/exl3_experts.hpp): kEx3Batch experts at a time; the pairs' input planes, the latent rows
    static constexpr int kEx3Batch = 32;
    uint8_t* x3_a_ = nullptr;
    float* x3_l_ = nullptr;
    static uint64_t ex3_bytes(int64_t rows, int64_t pairs, int64_t LT);
    void exl3_rows(const float* lat, int rows, cudaStream_t st);
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    float* tail_streams_ = nullptr;     // the short last chunk's streams [tail_rows_][kStreams][E] and its rows [2][rows_]
    int32_t* tail_io_ = nullptr;
    int tail_rows_ = 0;
    int ride_ = 0;                      // the rows of the read's short last piece (ride())
    bool hold_ = false, first_pending_ = false;
    // ---- a ring (prompt_ring.cpp): a pack whose expert layers are all EXL3 runs them kEx3Batch at a time, so the staging need not
    // hold whole layers. Its slots serve the experts off the card in the order a pass reads them, batch after batch, pass after
    // pass: a batch is copied in as soon as the products are launched that read the experts its slots held, so the link runs
    // while the dense blocks do, and the room two layers took goes to wider chunks and to the copies the tier keeps.
    static constexpr int kRingMost = 320;           // slots
    struct RingBatch {
        int first = 0, n = 0;                       // its experts in ring_x_
        uint64_t end = 0;                           // the pass's slots taken up to its last one
        cudaEvent_t in = nullptr, read = nullptr;   // its copies are in; its experts have been read
    };
    bool ring_ = false, ring_more_ = false;
    int ring_n_ = 0;                                // slots
    uint64_t ring_pass_n_ = 0;                      // the slots a pass takes, rounded up to whole turns of the ring
    std::vector<Staged> ring_x_;
    std::vector<RingBatch> ring_b_;                 // [n_moe * batches a layer], in the order of a pass
    uint64_t ring_in_ = 0, ring_out_ = 0;           // batches copied in and read since the path was opened, over every pass
    uint64_t ring_end_ = 0;                         // the batches at the end of the pass in hand
    static int ring_most();                         // kRingMost, or BASALT_PROMPT_RING (0: whole layers)
    bool ring_layers() const;                       // the pack and the tier allow it
    bool ring_cut() const { return ring_ && ring_out_ % ring_b_.size() != 0; }   // the last pass failed on the way: its batches are out of step
    void ring_open();
    void ring_start(cudaStream_t st);
    void ring_pump(cudaStream_t st, uint64_t until);
    void ring_close();
    // the copies in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    std::vector<const Staged*> from_pack_;           // a layer's, for the issue in hand
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
    // ---- a routed read (routed_pays())
    bool routed_fits() const;
    bool routed_open(cudaStream_t st);
    bool pool_room(size_t rows, cudaStream_t st);
    void routed_close();
    int stage_of(int off) const;
    bool routed_ = false;
    // While the card works up to a layer's choices the link has nothing to carry: the experts that layer's rows are the likeliest to choose,
    // from the reads before, cross then (send_ahead). The staging's slots are shared out layer by layer: those of the layer in hand and of
    // the copies ahead of the next one never meet.
    void send_ahead(int l, int rows, bool idle = false);
    static int ahead_most();                        // copies ahead of a layer at most (BASALT_ROUTED_AHEAD, 0: none)
    std::vector<int> next_, next_at_;               // the experts sent ahead for layer next_layer_ and their slots
    int next_layer_ = -1;
    double next_until_ = 0;                         // when their copies are expected to end, on the host's clock in ms
    std::vector<int> free_;                         // the slots neither the layer in hand nor the copies ahead hold
    cudaEvent_t asked_ = nullptr;                   // the choices are with the host;
    cudaEvent_t there_ = nullptr, own_in_ = nullptr;   // the copies sent ahead and the tables are in; the layer's own copies are
    std::vector<std::pair<uint8_t*, const uint8_t*>> own_loose_;   // the layer's copies from memory that is not page-locked
    uint64_t r_ahead_ = 0, r_hit_ = 0;
    int cpu_n_ = 0;                                 // pairs the pool computes for the layer in hand
    bool cpu_pending_ = false;
    std::future<double> cpu_fut_;                   // the pool's milliseconds
    std::vector<const uint8_t*> off_host_;          // [n_moe * n_expert] RAM copy of an expert off the card, else null
    std::vector<uint8_t> off_pin_;                  // [n_moe * n_expert] page-locked
    std::vector<int64_t> off_file_;                 // [n_moe * n_expert] its place in the pack where only the pack holds it, else -1
    void experts_streamed(int l, int rows, float* out, cudaStream_t st);
    void exl3_batch(int l, int e0, int nb, int rows, float* out, cudaStream_t st);   // experts [e0, e0 + nb) of the layer's table and sort
    struct Filed {
        int e;
        size_t read;   // its index in ahead_
    };
    std::vector<Filed> own_file_, next_file_;       // the layer's chosen experts only the pack holds; the next layer's likely ones
    std::vector<int> line_;                         // the layer's experts in the order they are computed
    std::vector<const uint8_t*> line_at_;           // and their addresses
    std::vector<cudaEvent_t> come_;                 // [batch] its experts are there
    cudaStream_t drive_ = nullptr;                  // the copies of what the drive brought, beside those sent ahead on copy_
    std::vector<const uint8_t*> filed_;             // a layer's experts only the pack holds, else null
    uint64_t r_file_ = 0, r_file_ahead_ = 0;
    std::vector<const void*> up_h_, dn_h_;          // the tables as begin() wrote them
    int32_t* ids_h_ = nullptr;                      // pinned [3][kMaxChunk * n_used] the choices, then the card's first and last pairs
    int32_t* dst_h_ = nullptr;                      // pinned [rows * n_used] the pair of each of the pool's rows
    float* lat_h_ = nullptr;                        // pinned [rows][n_latent]
    float* ex_own_ = nullptr;                       // [rows_ * n_used][n_latent] the experts' rows beside the mixer's scratch
    float* cpu_out_ = nullptr;                      // pinned [cpu_cap_][n_latent]
    const void** tab_h_ = nullptr;                  // pinned [2][n_expert] a layer's tables with its staged experts
    int32_t* ids_d_ = nullptr;                      // [2][kMaxChunk * n_used] the card's pairs
    uint8_t* acts_ = nullptr;                       // [rows][act_stride_]
    size_t act_stride_ = 0, cpu_cap_ = 0;
    std::vector<int32_t> cnt_, chosen_, job_of_, order_, at_;
    std::vector<char> quant_;
    std::vector<basalt::kernels::cpu::ExpertJobMulti> jobs_;
    double copy_ms_ = 0;                            // measured: the link's time an expert,
    double job_ms_ = 0, units_ = 0;                 // the pool's a full job (0 before its first batch),
    double card_ms_ = 0, card_rows_ = 0;            // and the card's a layer until its choices are back, over as many rows
    double pass_ms_ = 0;                            // the least a row and layer took in a pass: the card's part is not longer
    cudaEvent_t pass_ev_[2] = {nullptr, nullptr};   // around a pass's layers,
    int pass_rows_ = 0, timed_rows_ = 0;            // its rows so far, and all of them once the second is recorded
    RoutedChoices choices_;
    int judged_rows_ = -1;                          // routed_pays()'s last answer
    bool judged_ = false;
    size_t judged_pool_ = 0;                        // the most rows a layer is expected to leave the pool then
    bool aged_ = false;                             // windows_ran()
    uint64_t kept_loan_ = 0;                        // the bytes at the loan's front the open buffers left alone
    bool small_ = false;                            // the path was opened for a routed read: a pass opens it again
    uint64_t r_layers_ = 0, r_copies_ = 0, r_cpu_ = 0, r_off_ = 0;
};

}  // namespace basalt::models::mistral5
