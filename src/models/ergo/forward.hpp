// src/models/ergo/forward.hpp - Ergo's forward pass on one card, one token a step: every weight of a block range on the
// card (the routed experts too), fp16 K/V caches (a ring of the window on window layers), the shared products
// (native GGUF matvecs, the BF16 router, the grouped native experts with the ReLU^2 layout, windowed attention) and the
// model's glue kernels. The parity anchor the engine's placements are checked against.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "models/ergo/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

/// Which part of the model one card runs: blocks [first, end), and the embedding before them and the head after them.
struct Span {
    int first = 0, end = -1;   ///< end -1: every block
    bool embed = true, head = true;
};

/// Where a span's routed experts live: the card holds `card_bytes` of them (-1: all), each block's most used first
/// (`order[l]`, empty: index order), the budget shared evenly between the span's routed blocks; the others are computed
/// by the CPU from the pack's file-backed mapping (host_experts.hpp) on `threads` workers (0: the cores less two).
struct Placement {
    int64_t card_bytes = -1;
    std::vector<std::vector<int>> order;
    int threads = 0;
    int spin_us = 1000;   ///< how long the CPU's workers wait for the next block's phase before they sleep
    /// Bytes of the CPU's experts to lock in RAM, the most used first (each block its share of the span's CPU
    /// experts' bytes): they are then never read from the disk again. 0: none, every CPU expert stays pageable.
    int64_t lock_bytes = 0;
};

class HostExperts;

class Forward {
public:
    Forward();
    ~Forward();
    /// Places the span's weights on the current card with caches for `context` positions.
    bool load(const Pack& p, const Span& span, int64_t context, std::string& err, const Placement& place = {});
    /// The routed experts the card holds and those the CPU computes.
    int64_t card_experts() const { return card_experts_; }
    int64_t host_experts() const { return host_experts_; }
    uint64_t locked_bytes() const { return locked_; }
    /// One token at `pos` (positions in order from 0): from `token` when the span embeds, else from the hidden row `x`
    /// (host, n_embd floats); leaves the hidden row in `x` and, when the span ends in the head, the logits in `logits`.
    bool step(int32_t token, int64_t pos, std::vector<float>& x, std::vector<float>* logits, std::string& err);
    /// Per routed block of the span, its experts most chosen first, from every step so far (spans with experts off the
    /// card count them): the order a later load's Placement takes.
    std::vector<std::vector<int>> hot_order() const;
    /// The chosen experts the CPU computed, summed over every step so far (those of blocks with experts off the card).
    int64_t cpu_picks() const;
    /// Block l's chosen experts at the last step (in slot order), when the span has experts off the card.
    const std::vector<int32_t>& picks(int l) const { return picks_[(size_t) (l - span_.first)]; }
    /// A prompt chunk: `rows` tokens at positions pos0.. (in order after every earlier position) through the span's
    /// blocks together, each routed expert read once for the chunk. From `tokens` when the span embeds, else from the
    /// hidden rows `x` ([rows][n_embd]); leaves the rows in `x` and, when the span ends in the head, the last row's
    /// logits in `logits`. Each row gives what `step` gives it, to the rounding of the products' column counts.
    bool prefill(const int32_t* tokens, int rows, int64_t pos0, std::vector<float>& x, std::vector<float>* logits,
                 std::string& err);
    /// The prompt is read: its chunk buffers go back to the card, so the decode's products have their room again.
    void end_prompt();
    /// Bytes the span placed on the card.
    uint64_t device_bytes() const { return bytes_; }

private:
    struct Layer {
        const void *qkv = nullptr, *o = nullptr, *up = nullptr, *down = nullptr, *sh_up = nullptr, *sh_down = nullptr;
        int qkv_t = 0, o_t = 0, up_t = 0, down_t = 0, sh_up_t = 0, sh_down_t = 0;
        const float *attn_norm = nullptr, *post_attn = nullptr, *attn_rs = nullptr, *ffn_norm = nullptr;
        const float *post_ffw = nullptr, *ffn_rs = nullptr, *qn = nullptr, *kn = nullptr, *bias = nullptr;
        const float *pen = nullptr, *sh_w = nullptr;
        const uint16_t* router = nullptr;
        int n_pad = 0;
        kernels::NativeExpertLayout L;
        unsigned long long* blobs = nullptr;
        std::vector<bool> on_card;   ///< per expert
        uint16_t *kc = nullptr, *vc = nullptr;
        int64_t cap = 0;
    };
    void* dev(uint64_t bytes);
    const void* tensor(const Pack& p, const std::string& name, int* type, std::string& err);
    bool read(const Pack& p, uint64_t offset, uint64_t bytes, void* dst, std::string& err);
    void mmvq(int type, const void* w, const float* x, int n_in, int n_out, float* y);
    void mmvq_cols(int type, const void* w, const float* x, int n_in, int n_out, int cols, float* y);
    bool chunk_buffers(int rows, std::string& err);
    // a prompt chunk's rows (forward_prefill.cpp), sized for chunk_cap_ rows on first use
    int chunk_cap_ = 0;
    bool chunk_alloc_ = false;          ///< dev() files its allocations under chunk_allocs_
    std::vector<void*> chunk_allocs_;
    float *cx_ = nullptr, *ca_ = nullptr, *cqkv_ = nullptr, *cq_ = nullptr, *catt_ = nullptr, *co_ = nullptr;
    float *cu_ = nullptr, *ch_ = nullptr, *cy_ = nullptr, *cyh_ = nullptr, *csh_ = nullptr, *cffn_ = nullptr;
    float *crlog_ = nullptr, *cwts_ = nullptr;
    void *cxq_ = nullptr, *cscr_ = nullptr;
    int32_t *ctok_in_ = nullptr, *cids_ = nullptr, *cstart_ = nullptr, *cng_ = nullptr, *cdst_ = nullptr, *cetok_ = nullptr;
    unsigned long long* cgptr_ = nullptr;
    uint8_t* cflag_ = nullptr;
    float *ch_a_ = nullptr, *ch_y_ = nullptr;   ///< page-locked: the chunk's inputs and the CPU's rows
    int32_t* ch_ids_ = nullptr;
    uint8_t* ch_flag_ = nullptr;

    std::unique_ptr<HostExperts> host_;
    float *host_y_ = nullptr, *host_a_ = nullptr;   ///< page-locked: the copies run beside the card's work
    int32_t* host_ids_ = nullptr;
    void* ready_ = nullptr;                          ///< event: the router's choices and input are on the host
    std::vector<std::vector<uint32_t>> counts_;      ///< per block and expert: the steps that chose it
    std::vector<std::vector<int32_t>> picks_;
    int64_t card_experts_ = 0, host_experts_ = 0;
    uint64_t locked_ = 0;
    Geometry g_;
    Span span_;
    std::vector<Layer> layers_;
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    const void* embd_ = nullptr;
    const void* head_ = nullptr;
    const float* out_norm_ = nullptr;
    int embd_t_ = 0, head_t_ = 0;
    int64_t context_ = 0;
    void* stream_ = nullptr;
    // work rows
    float *x_ = nullptr, *a_ = nullptr, *qkv_ = nullptr, *q_ = nullptr, *att_ = nullptr, *o_ = nullptr, *u_ = nullptr;
    float *h_ = nullptr, *y_ = nullptr, *sh_ = nullptr, *ffn_ = nullptr, *rlog_ = nullptr, *wts_ = nullptr, *logits_ = nullptr;
    float* attn_scratch_ = nullptr;
    int64_t attn_cells_ = 0;
    void *xq_ = nullptr, *exp_scratch_ = nullptr;
    int32_t *tok_ = nullptr, *ids_ = nullptr, *start_ = nullptr, *ngroups_ = nullptr, *dst_ = nullptr, *etok_ = nullptr;
    unsigned long long* gptr_ = nullptr;
};

}  // namespace basalt::models::ergo
