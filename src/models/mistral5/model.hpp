// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), or split between two cards
// in --gpu-mode tensor, the token embedding in mapped host memory, the routed experts (MXFP4 as released) where
// core::ExpertTier (one card, peer) or TpExpertStore (tensor) places them.
#pragma once

#include "basalt/adapter/bank.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/node_link.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/narrow.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"
#include "models/mistral5/vision.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

// A single session can use a wider verification window. Batch windows keep the per-slot record stride.
constexpr int kSoloRows = 2 * kRows;
// The logits below a row's best that mx_vhead scores exactly for a min_p list without a top_k: min_p down to exp(-7), 0.0009.
constexpr float kVheadDepth = 7.0f;
static_assert(kSoloRows <= 32);

constexpr int64_t kDefaultContext = 32768;
constexpr int kMaxSecondCards = 5;   // --gpu-mode peer: the experts' blocks of layers on up to five cards beside the main one
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMtpDrafts = 3;   // the MTP block's trained depth: the drafts of a window by default
constexpr int kMaxDrafts = 6;   // anaelith: the chain's longest (BASALT_MTP_DRAFTS: the block run on its own state past its depth)
// a subset draft head's spare rows (spec::DraftCtx), of which a prompt may take kDraftCtxPromptRows; the target's picks
// are given rows kDraftCtxMin at a time
constexpr int64_t kDraftCtxRows = 512, kDraftCtxPromptRows = 384, kDraftCtxMin = 4;

/// An MXFP8 matrix (type 46) [rows][K] on the card, or the same kept in fewer bits (narrow.hpp).
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    bool paired = false;
    int bits = 8;
    uint64_t bytes() const { return (uint64_t) rows * (uint64_t) (K / 128) * (bits == 8 ? 132 : 4 + 16 * (uint64_t) bits); }
};
/// A BF16 matrix [rows][K] on the card, or (bits 4 to 6) the same kept as an Mx8 is.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
    int bits = 16;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

/// A low-rank addition to a matrix (lora.hpp): its first factor in MXFP8 ([kLoraCols] rows, the parts' first, read by the matrix's own products),
/// its second in BF16. No first factor: none.
struct LoraPair {
    Mx8 a;
    const uint16_t* b = nullptr;
    LoraParts parts;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    LoraPair add_in, add_out;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    LoraPair add_in, add_out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
    /// The pack's ablation of this block (BASALT_LORA's `undo`): the directions taken out of every update it writes, and the factor that
    /// puts them back for a conversation that wants the original model. Null: none.
    const float* undo = nullptr;
    float undo_c = 0.f;
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

/// The refusal of --adapter with --gpu-mode tensor, whose pair holds the projections in halves.
inline constexpr const char* kNoAdapters = "--adapter: this model's --gpu-mode tensor takes no adapter";

struct Sizing;
class TierExperts;
class MtpExperts;
class PromptPath;
/// The pack's kinds of expert layers beside MXFP4 (anaelith): EXL3 (fp16 decode buffers) and GGUF types (MMQ buffers).
struct PromptKinds {
    bool exl3 = false, mmq = false;
    uint64_t wide = 0;   ///< the largest matrix kept in fewer bits, in MXFP8 (0: none)
};
class TpPromptPath;
struct BatchScratch;
class Session;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    int fd() const { return fd_; }   ///< the pack's descriptor, for positional reads through the file cache
    /// The adapters served beside the weights; null: none.
    const adapter::Bank* adapters() const { return pack_.geo.adapter_rank > 0 ? &bank_ : nullptr; }
    const Geometry& geo() const { return pack_.geo; }
    /// A card's share of the geometry: geo() on one card or peer; in --gpu-mode tensor the DeltaProduct heads, the attention
    /// heads and the MLP width halved.
    const Geometry& local_geo() const { return local_geo_; }
    bool tp2() const { return tp2_; }

    // `rank`: the card of a --gpu-mode tensor pair (0 the main card); one card and peer use rank 0 only.
    const std::vector<BlockWeights>& blocks(int rank = 0) const { return blocks_[rank]; }
    const MtpWeights* mtp(int rank = 0) const { return mtp_ ? &mtp_w_[rank] : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head(int rank = 0) const { return head_[rank]; }
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head(int rank = 0) const { return dmap_[rank] ? dhead_[rank] : head_[rank]; }
    const int32_t* draft_map(int rank = 0) const { return dmap_[rank]; }
    const uint8_t* head_screen(int rank = 0) const { return head_screen_[rank]; }
    /// The main head's 2-bit verify proxy (mx_vhead; null: none).
    const uint8_t* vproxy(int rank = 0) const { return vproxy_[rank]; }
    /// mx_vhead's scratch on one card, which the slots' windows share (the tensor pair's sessions hold their own).
    void* vhead_scratch() const { return vhead_scr_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout(int rank = 0) const { return readout_[rank]; }
    const float* output_norm(int rank = 0) const { return output_norm_[rank]; }
    KvFmt kv_fmt() const { return kv_; }
    bool kv_host_vmm() const { return kv_host_vmm_; }
    uint64_t kv_host_bytes() const { return kv_host_bytes_; }   ///< every slot's cells in host memory at the full context
    int device(int rank = 0) const { return rank == 0 ? device_ : dev1_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    int lookup_rows() const { return lookup_rows_; }   ///< the rows of a prompt-lookup window at most (0: --spec below 2)
    core::ExpertTier* tier() const { return tier_.get(); }
    /// Expert layer l's blob layout for the native kernels (gateless, squared ReLU): MXFP4 as released, or a GGUF's types.
    const kernels::NativeExpertLayout& expert_layout(int l) const {
        return (size_t) l < layouts_.size() ? layouts_[(size_t) l] : mtp_layout_;
    }
    /// Expert layer l's device table of blobs (0: not on the card): the tier's, or the drafter's own (mtp_experts.hpp).
    const unsigned long long* expert_tab(int l) const;
    MtpExperts* mtp_experts() const { return mtp_ex_.get(); }
    /// BASALT_ROUTE_PRIOR (opt-in, changes the output): a decode window's routers pick as if each expert the card holds
    /// had this much more (on the logit for Flash, on the score for Nano). BASALT_DRAFT_PRIOR: the same for the drafter's
    /// own expert set (mtp_experts.hpp), which changes only the drafts (default 0: measured level on Flash).
    float route_prior() const { return route_prior_; }
    /// BASALT_PROMPT_PRIOR (opt-in, changes the output): the same lean in a prompt's routed reads. A pass routes as the model does.
    float prompt_prior() const { return prompt_prior_; }
    float draft_prior() const { return draft_prior_; }
    /// Every trunk expert layer is MXFP4: the prompt path's W4A8 products run them. Otherwise a prompt is read in windows.
    bool prompt_experts() const { return prompt_experts_; }
    TierExperts* experts() const { return experts_.get(); }
    /// --gpu-mode tensor: the experts split between the pair's cards and RAM (null otherwise).
    TpExpertStore* tp_experts() const { return tp_experts_.get(); }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    /// Whether short reads beside a peer stay on the decode windows up to kPromptChunkFromPeer rows (pass_plan.hpp). Decided once,
    /// from the placement the start ends with: experts that move later do not change which path a read takes.
    bool prompt_peer_windows() const { return prompt_peer_windows_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }
    /// The slots a start runs (--max-running): each a session; with more than one, their windows batch.
    int slots() const { return slots_; }
    /// The rows of a batch window (every running slot's draft window side by side, at least a session window's kRows, at
    /// most kBatchCap); 0 with one slot. The experts' hand-off (TierExperts) and the peer's take this many rows.
    int batch_rows() const { return batch_rows_; }
    /// Every window is one conversation's (one slot, or two nodes): the kernels of a session window apply.
    bool solo_windows() const { return batch_rows_ == 0; }
    /// The rows a window of any kind holds at most: the hand-off's size.
    int window_rows() const { return batch_rows_ ? batch_rows_ : verify_rows_; }
    /// The rows of a session's verification window (kSoloRows for a single slot drafting kMtpDrafts, else kRows).
    int verify_rows() const { return verify_rows_; }
    /// What every session shares: one stream (so a slot's work never runs beside another's on the shared buffers), the
    /// prompt path, the batch window's scratch and graphs. Made with the first session.
    cudaStream_t stream(int rank = 0) const { return stream_[rank]; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side(int rank = 0) const { return side_[rank]; }
    cudaEvent_t fork_ev(int rank = 0) const { return fork_ev_[rank]; }
    cudaEvent_t join_ev(int rank = 0) const { return join_ev_[rank]; }
    PromptPath& prompt() const { return *prompt_; }
    /// --gpu-mode tensor: the pair's prompt path (prompt() is not made).
    TpPromptPath& tp_prompt() const { return *tp_prompt_; }
    BatchScratch& batch(int rank = 0) const { return *batch_[rank]; }
    uint64_t batch_round_gen() const { return batch_round_gen_; }
    void bump_batch_round_gen() { ++batch_round_gen_; }
    bool shared_init(std::string& err);
    /// The sessions' KV pool: one conversation of the whole context's cells and every slot's state (continuous.md). In
    /// --gpu-mode tensor each card of the pair has its own, of the same cells.
    core::SharedKvPool& kv_pool(int rank = 0) const { return kv_pool_[rank]; }
    int reserve_mib() const { return reserve_mib_; }
    /// The RAM the expert tier could take when it was sized (core::ram_tier_room); 0 without a reading of the free RAM.
    uint64_t tier_ram_room() const { return tier_ram_room_; }
    // Unified memory can raise the initial floor above the configured VRAM reserve without a loan.
    bool vram_loan() const { return tier_->above_start_floor(); }
    /// Soft device-byte reserve KV growth tries to leave free for a prompt chunk: a full-width chunk's buffers and the
    /// staging of the experts off the card, less what the open prompt path already holds; 0 when the card holds only
    /// copies, which a prompt borrows instead. KV growth drops this down to free_floor() before refusing a conversation.
    uint64_t prompt_room() const;
    void register_session(Session* s);
    void unregister_session(Session* s);
    std::mutex& sessions_mu() const { return sessions_mu_; }
    bool claim_idle_kv(Session* s);
    bool reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                         bool count_reservoir = false);
    uint64_t idle_kept_bytes(const Session* except = nullptr, const Session* except2 = nullptr) const;

    // --gpu-mode tensor: the pair's link, the second card's thread, the launch gate and the exchanges' sync pairs (decode
    // window, the routed latent beside it, the drafter, the prompt).
    basalt::kernels::TpLink tp_link() const { return tp_link_; }
    TpWorker& tp_worker() const { return *tp_worker_; }
    TpLaunchGate& tp_gate() const { return tp_gate_; }
    basalt::kernels::TpSync& tp_dec(int rank) { return tp_dec_[rank]; }
    basalt::kernels::TpSync& tp_lat(int rank) { return tp_lat_[rank]; }
    basalt::kernels::TpSync& tp_mtp(int rank) { return tp_mtp_[rank]; }
    basalt::kernels::TpSync& tp_pf(int rank) { return tp_pf_[rank]; }
    const basalt::kernels::TpSync& tp_dec(int rank) const { return tp_dec_[rank]; }
    void tp_abort_all();
    bool tp_timed_out_any() const;
    bool tp_recover_all(int wait_ms, std::string& err);
    void tp_recover_or_exit(int wait_ms);

    // anaelith: a run on two nodes (node.hpp, docs/architecture/two-node.md). The geometry is this node's blocks only:
    // the master's from 0 to the cut, the worker's from the cut to the end (their MoE layers counted from 0, the MTP
    // block's last), so the caches, the states and the expert tier hold this node's layers alone.
    /// 0 one machine, 1 the master (the embedding, the blocks before the cut, the server), 2 the worker (the blocks from
    /// the cut, the head, the sampling, the drafter).
    int node_role() const { return node_role_; }
    /// The master's link to the worker, opened at its first use (it waits for the worker's load); null with `err`.
    platform::NodeLink* node_link(std::string& err) const;
    /// Held for an exchange on the link (a window's frame to its answer, a call and its reply): with two conversations the
    /// serving thread and the one that waits for the other conversation's window both use it.
    std::recursive_mutex& link_mu() const { return link_mu_; }
    /// Two conversations at once (session_node_pair.cpp). The master: `staged` windows are past stage 0 and not yet answered,
    /// `owed` sessions' drafts were asked for ahead of the next window and are not read. The worker: the thread that answers a
    /// chain of drafts made beside a window, on a stream of their own.
    struct NodePair {
        std::atomic<int> staged{0};
        std::mutex mu;
        std::condition_variable cv;
        std::vector<Session*> owed;
        std::thread drafts;
        std::string drafts_err;
        // A read beside other conversations (session_node_read.cpp). The master: the session whose last piece the worker has not
        // answered, where that piece ends, and the answers met while another frame was waited for.
        Session* reader = nullptr;
        Session* ahead = nullptr;   // the session whose read alone stays open for its next part (session_node_prompt.cpp)
        int64_t reader_end = 0;
        std::deque<model::Result> acks;
        // The worker: its sessions and link, the session whose read is open, and a frame met inside a pass that waits for its end.
        const std::vector<std::unique_ptr<model::ModelSession>>* sessions = nullptr;
        platform::NodeLink* link = nullptr;
        const Session* open = nullptr;
        bool left = false;
        platform::LinkFrame left_head;
        int32_t left_index = 0;
        std::chrono::steady_clock::time_point served;   // the end of the last stop for windows
        /// Windows run with a prompt path open under them (Session::Beside): nothing of the expert tier moves.
        int beside = 0;
        /// The master, inside a stop of a read: launches the read's next block (false: none now). A window that waits for the worker
        /// calls it, so that the card goes on reading meanwhile.
        std::function<bool()> read_on;
        cudaStream_t stream = nullptr, side = nullptr;
        cudaEvent_t settled = nullptr, fork = nullptr, join = nullptr;
        float* rows = nullptr;   // pinned [kRows][kStreams][n_embd]: a window's streams, beside a read that has the common ones
        bool init(size_t row_bytes, std::string& err);
        /// The drafts made beside a window have been answered (false: their answer did not leave).
        bool drafts_out(std::string& err);
        ~NodePair();
    };
    NodePair& node_pair() const { return node_pair_; }
    /// The conversation whose window run ahead (--node-chain) is unanswered (null: none). Set on the serving thread, only
    /// while one conversation runs.
    Session*& chain_owner() const { return chain_owner_; }
    /// A lone window of `s` (null: windows of two conversations in flight): true once its last kLoneWindows were all its own,
    /// so that it may run ahead.
    bool lone_window(const Session* s) const {
        lone_n_ = s != nullptr && s == lone_ ? lone_n_ + 1 : 0;
        lone_ = s;
        return slots_ == 1 || lone_n_ >= kLoneWindows;
    }
    /// The worker's loop: serves one master at a time, in place of the server. -1 on a master or one machine.
    int node_serve(std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// Page-locked room for the streams where the cut stands: a prompt piece of PromptPath::kMaxChunk rows in BF16, or a window's
    /// floats.
    uint8_t* node_rows() const { return node_rows_; }
    size_t node_rows_bytes() const { return node_rows_bytes_; }
    /// The bytes of the largest matrix kept in fewer bits once it is MXFP8 again: a prompt's scratch.
    uint64_t wide_bytes() const { return wide_; }
    /// BASALT_LORA=FILE (tools/convert/mistral5_lora.py): low-rank additions to the mixers' projections, switched per conversation
    /// (Session::set_adapter: the engine's unnamed adapter, lora_key(), is the model with them; 0 the model without).
    /// lora_default: a request that does not say (BASALT_LORA_DEFAULT=on|off, on).
    bool lora() const { return !lora_id_.empty(); }
    uint64_t lora_key() const { return lora_key_; }
    bool lora_default() const { return lora_default_; }
    const std::string& lora_id() const { return lora_id_; }
    float* lora_rows() const { return lora_rows_; }   ///< [PromptPath::kMaxChunk][kLoraCols]: a prompt chunk's rows between the two factors

private:
    struct KSplitJob {
        uint64_t stage_off = 0;
        void* dst0 = nullptr;
        void* dst1 = nullptr;
        int64_t rows = 0;
        uint64_t row_bytes = 0;
    };

    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes, int rank = 0);
    void* dense_buf(uint64_t bytes);
    bool pack_paired_downs(int rank, std::string& err);
    bool load_lora(const char* path, std::string& err);
    bool draft_vocab(std::string& err);
    bool open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err);

    std::string node_hello(const char* role) const;
    bool node_slice(std::string& err);

    // model_tp2.cpp: --gpu-mode tensor
    model::Result plan_tp2(const model::LoadRequest& req, core::LoadPlan& reads, int file);
    model::Result attach_tp2(std::vector<std::unique_ptr<model::ModelSession>>& sessions);
    bool shared_init_tp2(std::string& err);
    void draft_ctx_tp2(const int32_t* prompt, int64_t n, int32_t pick);
    bool small_rep_tp2(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, const float*& p0,
                       const float*& p1, std::string& err);
    bool small_split_tp2(const std::string& name, const std::vector<uint64_t>& sec_floats, core::LoadPlan& reads, int file,
                         const float*& p0, const float*& p1, std::string& err);
    bool ports_rep_tp2(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p0, Ports& p1,
                       std::string& err);
    bool mx8_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m0, Mx8& m1,
                     std::string& err);
    bool mx8_rows_tp2(const std::string& name, int64_t full_rows, int64_t K, const std::vector<int64_t>& sec_rows,
                      core::LoadPlan& reads, int file, Mx8& m0, Mx8& m1, std::string& err);
    bool mx8_qkv_tp2(const std::string& name, int64_t q_rows, int64_t kv_rows, int64_t K, core::LoadPlan& reads, int file,
                     Mx8& m0, Mx8& m1, std::string& err);
    bool mx8_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file, Mx8& m0,
                        Mx8& m1, std::string& err);
    bool bf16_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m0, Bf16& m1,
                      std::string& err);
    bool bf16_rows_tp2(const std::string& name, int64_t full_rows, int64_t K, const std::vector<int64_t>& sec_rows,
                       core::LoadPlan& reads, int file, Bf16& m0, Bf16& m1, std::string& err);
    bool bf16_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file, Bf16& m0,
                         Bf16& m1, std::string& err);
    bool sdsa_tp2(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w0, SdsaWeights& w1, std::string& err);
    bool moe_tp2(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w0, MoeWeights& w1,
                 std::string& err);
    bool draft_vocab_tp2(std::string& err);
    bool upload_ksplit_tp2(std::string& err);

    Pack pack_;
    adapter::Bank bank_;
    Geometry local_geo_;
    model::ModelDesc desc_;
    Narrow narrow_;
    uint64_t wide_ = 0;   // the largest narrow matrix in MXFP8
    std::string lora_id_;
    uint64_t lora_key_ = 0;
    bool lora_default_ = true;
    float* lora_rows_ = nullptr;
    int node_role_ = 0;
    int cut_moe_ = 0, cut_block_ = 0, full_blocks_ = 0, full_moe_ = 0;
    std::string path_;
    mutable std::unique_ptr<platform::NodeLink> node_link_;
    uint8_t* node_rows_ = nullptr;
    size_t node_rows_bytes_ = 0;
    mutable std::recursive_mutex link_mu_;
    mutable NodePair node_pair_;
    static constexpr int kLoneWindows = 8;
    mutable Session* chain_owner_ = nullptr;
    mutable const Session* lone_ = nullptr;   // the conversation of the last window, and its windows in a row
    mutable int lone_n_ = 0;
    model::LoadRequest flags_;
    bool tp2_ = false;
    int dev1_ = -1;
    basalt::kernels::TpLink tp_link_ = basalt::kernels::TpLink::P2P;
    std::unique_ptr<TpWorker> tp_worker_;
    mutable TpLaunchGate tp_gate_;
    basalt::kernels::TpSync tp_dec_[2];
    basalt::kernels::TpSync tp_lat_[2];
    basalt::kernels::TpSync tp_mtp_[2];
    basalt::kernels::TpSync tp_pf_[2];
    std::vector<uint8_t> kshard_stage_;   // the K-split products' rows read whole, then split between the cards
    std::vector<KSplitJob> ksplit_jobs_;
    uint64_t head_file_off_ = 0;
    std::vector<BlockWeights> blocks_[2];
    MtpWeights mtp_w_[2];
    bool mtp_ = false;
    bool kv_host_vmm_ = false;
    int drafts_ = 0;
    int lookup_rows_ = 0;
    std::vector<void*> dev_[2];
    uint8_t* dense_arena_ = nullptr;
    uint64_t dense_arena_bytes_ = 0;
    uint64_t dense_at_ = 0;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_[2];
    Mx8 dhead_[2];
    int32_t* dmap_[2] = {};
    uint8_t* head_screen_[2] = {};       // the draft head's 2-bit copy (mx_screen)
    uint8_t* vproxy_[2] = {};            // the main head's 2-bit verify proxy (mx_vhead)
    void* vhead_scr_ = nullptr;          // its scratch on one card
    spec::DraftCtx dctx_;                // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_[2] = {};          // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;       // page-locked: their copy's source
    uint8_t* dctx_row_host_ = nullptr;   // tensor mode over the host link: the spare rows read from the file
    std::vector<int32_t> dvocab_init_ids_;   // tensor mode over the host link: the draft head's tokens for attach
    std::mutex dctx_mu_;
    const float* readout_[2] = {};
    const float* output_norm_[2] = {};
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    bool prompt_peer_windows_ = false;
    uint64_t prompt_reserve_bytes_ = 0, tier_ram_room_ = 0, kv_host_bytes_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    std::vector<kernels::NativeExpertLayout> layouts_;
    kernels::NativeExpertLayout mtp_layout_{};
    std::unique_ptr<MtpExperts> mtp_ex_;
    ExpertLayer mtp_layer_{};
    int mtp_slots_ = 0;   // the drafter's experts outside the tier: its slots on the card (0: in the tier)
    float route_prior_ = 0.f, draft_prior_ = 0.f, prompt_prior_ = 0.f;
    bool prompt_experts_ = true;
    std::unique_ptr<TierExperts> experts_;
    std::unique_ptr<TpExpertStore> tp_experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0, verify_rows_ = kRows;
    cudaStream_t stream_[2] = {}, side_[2] = {};
    cudaEvent_t fork_ev_[2] = {}, join_ev_[2] = {};
    std::unique_ptr<PromptPath> prompt_;
    std::unique_ptr<TpPromptPath> tp_prompt_;
    std::unique_ptr<BatchScratch> batch_[2];
    uint64_t batch_round_gen_ = 0;
    mutable core::SharedKvPool kv_pool_[2];
    mutable std::mutex sessions_mu_;
    std::vector<Session*> sessions_;
};

/// A K/V format by the name --kv gives it.
constexpr const char* kv_name(KvFmt kv) { return kv == KvFmt::Fp8 ? "fp8" : "int8"; }
/// --draft-vocab FILE (empty: the shipped list; `none`: the whole head), set while the flags are read.
std::string& draft_vocab_file();
/// --diag-tensor-link p2p|host (empty: p2p when the cards reach each other), set while the flags are read.
std::string& tensor_link_mode();
/// A session over `model` (its `index` among the model's sessions names it to the other node); null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err, int index = 0);
/// The device bytes of a position's cells (every cache's, side by side) and of a slot's own state and graphs.
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t slot_bytes(const Geometry& g, bool mtp, int rows);
/// This process is one node of a two-node run (BASALT_NODE_ROLE): its slots' windows never share a batch window.
bool node_run();
/// The MTP drafts of a window: --spec less the anchor, at most the pack's depth; anaelith: BASALT_MTP_DRAFTS=N (1..kMaxDrafts)
/// in place of the depth, the same on both nodes of a two-node run.
int mtp_draft_count(int spec, int depth);
/// The tier's budget for shared scratch for `rows` batch rows (0: none). Count scores and attention separately
/// for placement; scratch_bytes and batch_init reuse the same storage for the two phases.
/// Without `need_lp` no row_logprobs scratch, without `need_draft_screen` / `need_draft_logits` no drafter head screen or
/// logits (a tensor-mode card that never reads them).
uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp = true,
                     bool need_draft_screen = true, bool need_draft_logits = true);

/// --gpu-mode tensor: a card's bytes of a session's fixed region (its DeltaProduct states and records, its window's final
/// states and picks, its drafter's own rows) for windows of `rows` rows.
uint64_t tp_slot_bytes(const Geometry& local, bool mtp, int rows);

/// The device bytes batch_init takes (the sessions' shared scratch) for `rows` batch rows.
uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp);

/// What the start sizes beside the experts' tier for a context: the slots, the rows of a batch window, the KV pool's cells
/// and budget, and `need`, the bytes the tier keeps free beside its copies (cells, the slots' state room, the shared scratch
/// and the kernel modules' room). One function sizes the start and its dry run.
struct Sizing {
    int slots = 1, batch_rows = 0, verify_rows = kRows;
    uint64_t cells = 0, pool = 0, need = 0, lendable = 0;
    uint64_t kv_per_token = 0, kv_host_bytes = 0;
    uint64_t slot = 0, prompt_room = 0;
    bool fill_prompt_room = false;   // copies beside the homes fill the idle prompt room
};
int verify_window_rows(const model::LoadRequest& req, int drafts);
Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b,
                  PromptKinds kinds = {});   // anaelith: EXL3 and MMQ layers' prompt buffers
/// The main card bytes each tier arrangement leaves free (core::ExpertTier::Reserve).
core::ExpertTier::Reserve tier_reserve(const Sizing& sizing);
/// Card bytes of the verify head's 2-bit copy and scratch on one card, 0 when the start skips them: the head's shape has no
/// such kernel, or beside them the `free` bytes the weights leave would not hold the reserve, the context and the fewest
/// expert slots the tier opens with (or the `expert_cache` the user gave).
uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve);
/// The MTP head's draft-vocabulary token list (--draft-vocab FILE, else the shipped one; none or no list: empty, the whole
/// head), cut to a multiple of 16, with the list's `path` and a `note` on a list skipped. A non-empty return is the error.
std::string read_draft_ids(int n_vocab, std::vector<int32_t>& ids, std::string& path, std::string& note);
/// The device bytes the MTP head takes beside the weights: the draft head's rows, their map and the spare rows' staging
/// (`ids` tokens in the list, 0 for the whole head, which takes no rows of its own) and the 2-bit copy of its rows.
uint64_t draft_head_bytes(const Geometry& g, size_t ids);
/// The dry run (--gpu-plan's memory section): the main card's start and, in gpu-mode peer, the experts' blocks on the others.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
/// Sum of 256-byte-aligned dense tensor bytes packed into the main card's single dense weight arena; those kept in fewer
/// bits (`narrow`) at that size, and without the head, its norm and the readout for a master node (`head` false).
uint64_t dense_weight_bytes(const Pack& pack, bool mtp, std::string& missing, const Narrow* narrow = nullptr, bool head = true);

}  // namespace basalt::models::mistral5
