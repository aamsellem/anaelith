// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier, or read ahead from the pack file, into one or two staging
// buffers (EXL3 experts: through a ring). The squared ReLU of the MLPs and the routed experts runs in the up product's epilogue, which writes the down
// product's MXFP8 rows. The path's buffers and the staging are borrowed from the tier's copies while prompts are read
// (ExpertTier::lend) and given back when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "basalt/core/ahead_reads.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/prompt_file_ring.hpp"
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
/// [n_latent] (or, with `rw`, weighted scatter-add directly into out [rows][n_latent]). The buffers hold max_pairs pairs
/// (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false, bool down_sectors = false,
                     const float* rw = nullptr);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static_assert(kMaxChunk == kRoutedRows, "a routed read's host room is sized for a whole chunk");
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;
    /// The widest chunk when the experts are in a GGUF's types (Flash's IQ3_XXS and Q3_K): their products run on MMQ, which
    /// decodes an expert's weights once a launch whatever its rows, so a chunk is wide (an expert then has some 160 rows
    /// to its decode) and its experts run in slices of kMmqSlice pairs, the FP32 hidden rows of one slice at a time.
    static constexpr int kMmqChunk = 8192;
    static constexpr int kMmqSlice = 16384;
    static constexpr uint64_t kStageRoom = 32ull << 20;   // beside the staging's own bytes: its zeroed page and the allocation's granule
    static constexpr uint64_t kMargin = 256ull << 20;     // beside the path's own bytes: the products' launch scratch

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes the placement holds for it (the rest is borrowed while prompts are read; the routed reads'
    /// choices keep a few hundred KiB).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The pack's kinds of expert layers beside MXFP4: EXL3 (their input planes) and GGUF types (MMQ buffers).
    using Kinds = PromptKinds;   // (model.hpp)
    static Kinds kinds(const Mistral5Model& m);
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows, Kinds k = {});
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context, Kinds k = {});

    /// A profile's marks inside the experts (BASALT_PROMPT_PROF): called with a part's index once its kernels are launched.
    std::function<void(int)> mark;
    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Already begun with buffers that wide, it only picks between a routed read
    /// and a pass; after decode windows (windows_ran()) it opens again. A group of pictures asks for pass_chunks streams of that width.
    /// On a memory shortage, restore the tier and set windows for the rest of this read; also where a read that only pays as a routed
    /// one (`routed_only`) cannot be one.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err, int pass_chunks = 0, bool routed_only = false);
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err, bool routed_only) { return begin(st, rows, windows, err, 0, routed_only); }
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const { return kPassChunks; }
    /// A short last piece of a read, of at most kTailRides rows, rides in the read's last pass as one more chunk with a stream
    /// of its own, sized to it (a chunk of the pass limit would be a whole sweep of the staging for a few rows). `rows` is that
    /// piece (0: none); set before begin() so that it lends the room, and before the read's passes are planned.
    static constexpr int kTailRides = 4096;
    void ride(int rows) { ride_ = mmq_layers() || exl3_layers() ? 0 : std::min(rows, kTailRides); }   // (those: one of the pass's chunks)
    int tail_ride() const { return ride_; }
    /// The rows a read still brings, this call's and later ones': begin() opens buffers and a pass for those too, so that a first
    /// call of few chunks does not leave the read with a pass of as few. 0: only the rows begin() is given.
    void expect(int rows) { expect_ = rows; }
    /// The rows worth handing over in one call: a pass of full chunks, as many as the last read found room for. One chunk when every
    /// expert is on the card.
    int pass_rows() const;
    /// Decode windows ran while the path was open: they can move the tier's copies the open tables point at, so begin() opens anew.
    void windows_ran() { aged_ = began_; }
    /// The chunks a pass takes: pass_cap() of the full width and, when begin() had room for it, the short one.
    int pass_slots() const { return pass_cap() + (tail_streams_ ? 1 : 0); }
    /// The most rows the short last chunk of a pass holds (0: there is no stream for it).
    int tail_stream_rows() const { return tail_streams_ ? tail_rows_ : 0; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err, bool defer_peer = false);
    /// Restore borrowed expert storage and publish the tables after a prompt, image or KV allocation.
    /// A nested loan restores only the arena mapped when that specific operation began.
    /// `later`: the experts come back window by window (ExpertTier::refill).
    bool restore_tier(cudaStream_t st, std::string& err, int64_t boundary = -1, bool defer_peer = false, bool later = false);
    bool began() const { return began_; }
    /// True when the prompt chunk owns separate expert output and hidden-plane buffers beside the mixer's projection. A routed read
    /// has its choices and activations back on the host before its experts run, so none of them run beside the mixer.
    bool own_scan_bufs() const { return own_scan_bufs_ && inp_alias_ && !routed_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    /// Device-byte shortfall for opening prompt buffers and contiguous staging for `tokens` rows against
    /// `free_bytes` of available VRAM, after reserving `kv_grow_bytes` of new KV backing; 0 when the prompt fits.
    uint64_t room_shortfall(int64_t tokens, uint64_t free_bytes, uint64_t kv_grow_bytes = 0) const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Prepare the staging buffers for a pass.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores. Null x uses input_planes(); `planes`: where x is
    /// rounded to, in place of the path's own choice.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes = nullptr);
    /// A GDP read leaves both products' inputs in xa, each rounded from the same normed value. `add`: with the fine-tune's addition.
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st, bool add = false);
    /// y += a low-rank addition of the rows whose codes are in `planes` (Session::lora).
    void lora(const LoraPair& l, const void* planes, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The planes mx8 read last: of an update's product (`out`), or of any other.
    const void* last_planes(bool out) const { return out ? out_act_ : act_; }
    /// A preceding kernel can write the next product's MXFP8 activation planes directly.
    void* input_planes() { return out_act_; }
    void* hidden_planes() { return eb_.xq_h; }   ///< an MLP's or the experts' hidden rows; free before the up product
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs split into BF16 hi + lo planes (`x_hi`, `x_lo`
    /// [rows][n_embd], emitted directly by stream_step): lat [rows][n_latent] = x_hi . lat_down^T; the router's scores
    /// from x_hi + x_lo (two products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
               const basalt::kernels::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
               float* lat, cudaStream_t st);
    /// Quantize the routed experts' latent rows `lat` [rows][n_latent] into route_act_ before the mixer reuses w.proj.
    void quantize_latent(const float* lat, int rows, cudaStream_t st);
    /// Round the latent rows `lat` [rows][n_latent] to MXFP8 input planes (skipped when `lat_ready` is true) and run MoE
    /// layer `l` for choices `ids` [rows][k] into `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging
    /// is free for the next layer using that bank.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready = false);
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
    int routed_most() const { return exl3_layers() ? 6144 : kMaxChunk; }   // the widest routed read: its page-locked rows (EXL3: 6 KB each)
    /// Whether a read of `rows` rows pays as a routed one.
    bool routed_pays(int rows);
    /// Before a read: its pieces are judged by what is measured and off the card now.
    void judge_routed() { judged_rows_ = -1; }
    /// The path is open for a streamed read whose rows are still to come (another node computes them): the first layer's likeliest experts
    /// are brought meanwhile.
    void warm(int rows);
    /// The start's last step, after every buffer it cannot do without: the routed reads' host room. It stays, as the experts in RAM do,
    /// until the model is unloaded. Where the system refuses it every read is a pass. False when the card no longer answers after it.
    /// (EXL3 experts' reads open theirs with the first one: their experts fill the RAM.)
    bool start_routed(std::string& err);
    bool routed() const { return routed_; }
    /// Pack paired-head SDSA indexer key and query panels into dead w_->go scratch (zero extra VRAM).
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);
    void set_kv_pass(int64_t end_pos) {
        kv_pass_end_ = end_pos;
        kv_pass_layer_ = -1;
        kv_pass_staged_ = 0;
    }
    void set_kv_chunk(int64_t end_pos) { kv_chunk_end_ = end_pos; }
    int64_t kv_pass_end() const { return kv_pass_end_; }
    int64_t kv_chunk_end() const { return kv_chunk_end_; }

    /// Begin staging `[0, chunk_rows)` of a contiguous host-VMM KV layer asynchronously on `kv_copy_` after `st`
    /// finishes writing new rows; across chunks of one layer's pass, extends `[kv_pass_staged_, chunk_rows)` into a
    /// `pass_rows`-sized buffer. Returns null if VRAM cannot spare `pass_rows` above `free_floor()`.
    uint8_t* stage_kv_begin(int layer, const uint8_t* src, int64_t chunk_rows, int64_t pass_rows, size_t row_bytes,
                            cudaStream_t st);
    /// Wait on `st` for any copy launched by the matching `stage_kv_begin()` call before reading staged KV.
    void stage_kv_wait(cudaStream_t st);
    /// Scratch buffer for the chunk-16 tensor-core GDP prompt scan, or null when unavailable.
    void* gdp_tc_scratch() const { return gdp_tc_scr_; }
    size_t gdp_tc_bytes() const { return gdp_tc_bytes_; }
    void note_gdp_tc(bool used) { ++(used ? gdp_tc_calls_ : gdp_tc_fallbacks_); }

    /// The weights of a latent projection for bf16() and route(): the matrix's own, or widened into the scratch wide() has.
    const uint16_t* wide(const Bf16& m, cudaStream_t st);

private:
    Mx8 wide(const Mx8& m, cudaStream_t st);
    static constexpr uint64_t kBlasWorkspace = 32ull << 20;
    static constexpr int kScanStripRows = 1024;   // from here on the scan's output leaves room behind it for kGdpTcMinChunks of its blocks
    bool alloc_gdp_tc_buf(bool protect, uint64_t loan_pool, uint64_t margin, uint64_t& untouched, std::string& err);
    void log_gdp_tc_summary();
    void mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                 bool accumulate, cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    bool issue(int l, int rows, cudaStream_t st, std::string& err);
    size_t staging_bytes() const { return banks_ * (size_t) stage_n_ * m_.stage_slot() + 4096; }
    cudaError_t alloc_all();
    bool alloc_scan_fork(bool protect, uint64_t loan_pool, uint64_t margin, uint64_t& untouched, std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;
    uint64_t layout_savings(int rows) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    PromptBuffers bufs_;
    int banks_ = 2;
    int64_t boundary_ = -1;   // mapped expert arena before a prompt inside an external loan
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    uint64_t kept_loan_ = 0;            // the bytes at the loan's front the open buffers left alone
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
    cudaStream_t kv_copy_ = nullptr;
    cudaEvent_t kv_src_ready_ = nullptr, kv_copied_ = nullptr;
    uint8_t* kv_stage_ = nullptr;
    size_t kv_stage_cap_ = 0;
    bool kv_stage_loan_ = false;   // the tier owns this slice until end() gives back the loan
    int64_t kv_pass_end_ = 0, kv_chunk_end_ = 0, kv_pass_staged_ = 0;
    int kv_pass_layer_ = -1;
    bool kv_copy_pending_ = false;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool ready = false;       // already staged for the next use of this layer
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
        bool file = false;        // only the pack file holds it, `at` this offset (`host` is its mapping): read ahead through file_ring_
        uint64_t at = 0;
        int filed = -1;           // a ring's: its place in ahead_'s order when only the pack holds it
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
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // ---- the experts only the pack file holds (prompt_files.cpp); nothing of it is allocated without any
    struct FileCopies;
    void open_files();
    void close_files();
    void read_files(int l);
    bool copy_files(int l, cudaStream_t st, std::string& err);
    PromptFileRing file_ring_;
    void* file_pin_ = nullptr;                       // the ring's page-locked banks
    std::vector<cudaEvent_t> file_done_;             // [bank] its copies to the staging landed
    bool file_asked_ = false;                        // open_files() ran
    bool file_on_ = false;                           // the open staging has such experts and the ring to read them through
    // ---- the experts only the pack holds, for the EXL3 paths: read ahead of a ring's batches pass after pass, or as a streamed read chooses them
    core::AheadReads ahead_;
    // experts in a GGUF's types (expert_layout's not MXFP4): MMQ products on q8_1 rows. The latent rows as FP32,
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
    bool open_mmq(std::string& err);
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
    int expect_ = 0;                    // the rows the read still brings (expect())
    int asked_ = 1;                     // the chunks the open pass was asked to hold; it holds pass_cap()
    bool rode_ = false;                 // whether the open pass was asked for the short last piece's stream too
    bool aged_ = false;                 // windows_ran()
    int room_rows_ = kPassChunks * kMaxChunk;   // pass_rows()
    uint64_t tier_epoch_ = 0;           // ExpertTier::backing_epoch() when up_ptrs_/dn_ptrs_/ram_ were built
    bool hold_ = false, first_pending_ = false;
    bool inp_alias_ = false, own_scan_bufs_ = false;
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
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    std::vector<void*> peer_ping_;                   // 4-byte per-direct-peer device word keeping peer memory clocks awake
    std::chrono::steady_clock::time_point last_peer_ping_{};
    bool ping_direct_peers(std::string& err);
    void* gdp_tc_scr_ = nullptr;
    size_t gdp_tc_bytes_ = 0;
    uint64_t gdp_tc_calls_ = 0, gdp_tc_fallbacks_ = 0;
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
    // ---- a routed read (routed_pays())
    /// Why no read of this start can be a routed one; null when one can.
    const char* routed_unfit() const;
    bool routed_fits() const { return routed_unfit() == nullptr; }
    void routed_measure();
    bool routed_pins_left(uint64_t& left) const;
    double held_copy_ms() const;
    bool routed_open(cudaStream_t st);
    bool pool_room(size_t rows, cudaStream_t st);
    void routed_close();
    void routed_end();
    bool take_open(cudaStream_t st, int rows, bool routed_only);
    bool write_tables(cudaStream_t st);
    int stage_of(int off) const;
    struct PoolPair {
        int pair, expert;      // [row * n_used + choice]
        const uint8_t* blob;   // the expert in RAM
    };
    void pool_turn();
    void pool_pair(const PoolPair& p);
    std::vector<PoolPair> late_;                    // pairs past kRoutedPoolRows: cpu_merge() runs them in turns
    const basalt::kernels::cpu::NativeFmt* late_f_ = nullptr;
    std::vector<std::pair<uint8_t*, const uint8_t*>> held_;   // a layer's copies from memory that is not page-locked
    void asked(int l, int rows);
    void pool_start(int l, int rows, int left, int mine);
    // While the card works up to a layer's choices the link has nothing to carry: the experts that layer's rows are the likeliest to choose,
    // from the reads before, cross then (send_ahead). The staging's slots are shared out layer by layer: those of the layer in hand and of
    // the copies ahead of the next one never meet.
    void send_ahead(int l, int rows, bool idle = false);
    static int ahead_most();                        // copies ahead of a layer at most (BASALT_ROUTED_AHEAD, 0: none)
    std::vector<int> next_, next_at_;               // the experts sent ahead for layer next_layer_ and their slots
    int next_layer_ = -1;
    double next_until_ = 0;                         // when their copies are expected to end, on the host's clock in ms
    std::vector<int> free_;                         // the slots neither the layer in hand nor the copies ahead hold
    cudaEvent_t chosen_in_ = nullptr;               // the choices are with the host;
    cudaEvent_t there_ = nullptr, own_in_ = nullptr;   // the copies sent ahead and the tables are in; the layer's own copies are
    // EXL3: the streamed read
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
    bool routed_ = false;
    int cpu_n_ = 0;                                 // pairs the pool computes for the layer in hand
    bool cpu_pending_ = false;
    std::future<double> cpu_fut_;                   // the pool's milliseconds
    std::vector<const uint8_t*> off_host_;          // [n_moe * n_expert] RAM copy of an expert off the card, else null
    std::vector<uint8_t> off_pin_;                  // [n_moe * n_expert] page-locked
    std::vector<int64_t> off_file_;                 // [n_moe * n_expert] its place in the pack where only the pack holds it, else -1
    std::vector<const void*> up_h_, dn_h_;          // the tables as begin() wrote them
    int32_t* ids_h_ = nullptr;                      // pinned [3][routed_most() * n_used] the choices, then the card's first and last pairs
    int32_t* dst_h_ = nullptr;                      // pinned [rows * n_used] the pair of each of the pool's rows
    float* lat_h_ = nullptr;                        // pinned [rows][n_latent]
    float* ex_own_ = nullptr;                       // [rows_ * n_used][n_latent] the experts' rows beside the mixer's scratch
    float* cpu_out_ = nullptr;                      // pinned [cpu_cap_][n_latent]: kRoutedPoolRows, or as many as an EXL3 read needed
    const void** tab_h_ = nullptr;                  // pinned [2][n_expert] a layer's tables with its staged experts
    int32_t* ids_d_ = nullptr;                      // [2][routed_most() * n_used] the card's pairs
    uint8_t* acts_ = nullptr;                       // [rows][act_stride_]
    size_t act_stride_ = 0, cpu_cap_ = 0;
    std::vector<int32_t> cnt_, chosen_, job_of_, order_, at_;
    std::vector<char> quant_;
    std::vector<basalt::kernels::cpu::ExpertJobMulti> jobs_;
    LinkTimes copy_ms_;                             // measured: the link's time an expert (-1: the probe failed), at the start and by each routed layer,
    cudaEvent_t link_ev_[2] = {nullptr, nullptr};   // around that layer's copies,
    int link_timed_ = 0;                            // so many of them,
    bool link_locked_ = true;                       // from page-locked memory or not,
    bool all_locked_ = true;                        // the driver page-locked every layer that has an expert off the card,
    double job_ms_ = 0, units_ = 0;                 // the pool's a full job (0 before its first batch; units_: those of its turn),
    double card_ms_ = 0, card_rows_ = 0;            // and the card's a layer until its choices are back, over as many rows
    double pass_ms_ = 0;                            // the least a row and layer took in a pass: the card's part is not longer
    cudaEvent_t pass_ev_[2] = {nullptr, nullptr};   // around a pass's layers,
    bool pass_timed_ = false;                       // whether the first is recorded,
    int pass_rows_ = 0, timed_rows_ = 0;            // its rows so far, and all of them once the second is
    double pass_copy_ms_ = 0;                       // the link's time an expert in a pass (copy_ms_ is a routed read's), from page-locked memory,
    cudaEvent_t pass_link_ev_[2] = {nullptr, nullptr};   // around the copies of one of its layers,
    int pass_link_timed_ = 0, pass_staged_ = 0;     // so many of them, and those of the last pass that was timed
    RoutedChoices choices_;
    int judged_rows_ = -1;                          // routed_pays()'s last answer
    bool judged_ = false;
    size_t judged_pool_ = 0;                        // the most rows a layer is expected to leave the pool then
    bool small_ = false;                            // the path was opened for a routed read: a pass opens it again
    uint64_t r_layers_ = 0, r_copies_ = 0, r_cpu_ = 0, r_off_ = 0;
    uint64_t r_ahead_ = 0, r_hit_ = 0, r_file_ = 0, r_file_ahead_ = 0;
};

}  // namespace basalt::models::mistral5
