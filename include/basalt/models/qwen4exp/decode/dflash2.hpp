// include/basalt/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (a Q8_0 head screens its
// rows through a 2-bit copy and scores the near-best ones exactly, q80_screen_topk; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw logits stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Weights are the checkpoint's BF16 (window gemm); the head is the target's own.  One ring set per session (a batch slot
// or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, Dflash2Config& out, std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` ring sets (weights, rings, scratch, and the draft
    /// head: over `draft_vocab`'s rows when vocab_mode asks for it and the pack has the list, else the 2-bit copy of a
    /// Q8_0 head of `head_bytes`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes, const FileRange& draft_vocab = FileRange());
    /// The draft-path matrices rounded to E4M3 at load (default; --exp df2_f8=0 keeps the checkpoint's BF16).
    static bool f8_on();
    /// The draft head's rows: 0 the target's whole head, screened through its 2-bit copy (default); 2 the draft
    /// vocabulary's base rows and the context rows; 1 its whole list and the context rows (--exp df2_vocab=N).
    static int vocab_mode();
    /// The rows of `draft_vocab` a draft head of `mode` scores (0: none, the whole head), context rows not counted.
    static int64_t subset_rows(const FileRange& draft_vocab, int mode);
    /// Reads the section's weights to the current device and allocates `sessions` ring sets.
    bool load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions, std::string& err);
    /// The pack's draft vocabulary (mtp/draft_vocab: token ids, the base rows first), for a head over that subset
    /// (see vocab_mode); set before bind.
    void set_draft_vocab(const FileRange& r) { draft_vocab_ = r; }
    static constexpr int kCtxRows = 4096;
    /// Tokens the text holds (a request's prompt): those the subset head lacks take a context row at the next draft, so
    /// the drafter can propose them again.  Any thread.
    void note_tokens(const int64_t* ids, int64_t n);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    bool on() const { return w_ != nullptr; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    // a draft-path matrix: E4M3 codes with a scale per row, rounded at load from the section's BF16 rows (f8_on), or those rows
    struct Mat { const uint8_t* w = nullptr; const float* rs = nullptr; bool f8 = false; };
    struct Layer {
        Mat mq, mk, mv, mo, mgate, mup, mdown, mconv_a, mconv_f;
        const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
        const uint16_t *conv_a = nullptr, *conv_f = nullptr;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    void gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void gemm(const Mat* m, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void prof_mark(int stage, cudaStream_t s);
    void* dev(size_t bytes, bool& ok);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    const uint16_t *fc_ = nullptr, *sel_h_ = nullptr, *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    cudaStream_t own_ = nullptr;   // lane 1's stream
    void* act_ = nullptr;
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *bh_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    void* hq_ = nullptr;
    void *screen_ = nullptr, *screen_scr_ = nullptr;   // the head's 2-bit copy and its scratch (a Q8_0 head)
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    // the head over a token subset: its rows copied from the target's head, and each row's token id
    FileRange draft_vocab_;
    uint8_t* dhead_ = nullptr;
    int32_t* dvmap_ = nullptr;
    int64_t n_sub_ = 0, n_rows_ = 0, rb_ = 0;
    // context rows after the subset's: a ring of kCtxRows head rows for tokens the subset lacks that the text holds (each
    // window's own pick, a prompt's tokens); a free row repeats the subset's first token
    std::vector<uint8_t> in_sub_;    // token id -> 1 when a row holds it
    std::vector<int32_t> x_ids_;     // context row -> its token, -1 free
    int64_t x_next_ = 0, x_added_ = 0;
    int32_t* h_x_ = nullptr;         // pinned: a context row's token id on its way to the device
    std::mutex x_mu_;
    std::vector<int32_t> x_pend_;    // noted tokens waiting for the next draft
    void ctx_add(const int32_t* t, int64_t n, cudaStream_t s);
    // --exp df2_prof=1: the draft's stages timed with a sync after each (slows the draft; for study)
    bool prof_ = false;
    static constexpr int kProf = 8;
    double prof_ms_[kProf] = {};
    std::chrono::steady_clock::time_point prof_t_;
    uint64_t f8_bytes_ = 0;
};

}  // namespace basalt::core
