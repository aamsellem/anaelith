// include/basalt/kernels/kv_select.hpp - sparse reads of a streamed K/V cache (block selection, after OasisKV/BasinKV).
//
// A cache streamed from page-locked host memory (KvFar) keeps its first `at` cells on the card.  Without selection a decode
// window reads every far cell over the bus.  With it, each far block of `block` cells has a box on the card (per KV head
// and dimension the min and max of K), a window scores the blocks against its queries (q . mid + alpha |q| . rad, the
// best over the group's heads and a few of its rows), keeps the `blocks` best per KV head, and copies their cells and the
// newest `local` cells into a small VRAM buffer the attention reads in place of the far cells.  The cells on the card
// (below `at`) are read in full as before.  Prompt chunks still read every cell.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Kept blocks the window may hold, per KV head and kept block budget: each row of a window picks its own best blocks
/// (rows read the far cells as their own single-row windows would), and their union fills this many at most, the first
/// row's picks first.
constexpr int kKvSelectUnion = 2;

struct KvSelect {
    int block = 32;            ///< cells per scored block
    int blocks = 0;            ///< blocks each row keeps per KV head (0: off)
    int local = 1024;          ///< the newest cells, always read
    float alpha = 0.25f;       ///< the box radius weight (1: the exact Quest bound, 0: the box middle)
    int max_rows = 0;          ///< window rows the score scratch holds
    int64_t max_blocks = 0;    ///< far blocks the index holds
    uint16_t* kmin = nullptr;  ///< per layer, fp16 [max_blocks][n_kv][256]
    uint16_t* kmax = nullptr;
    float* score = nullptr;    ///< per session scratch: [max_rows][n_kv][max_blocks]
    uint32_t* flag = nullptr;  ///< [max_blocks]: the first row that keeps the block (~0: none)
    int32_t* list = nullptr;   ///< [list_cap]: the kept blocks
    int32_t* pos_eff = nullptr;///< [4]: the window's first cell in the attention's view, 0, the kept blocks
    KvFar compact;             ///< the VRAM rows the attention reads from `at` on (same layout as the far buffers)
    int64_t compact_rows = 0;
    int list_cap = 0;
    bool on() const { return blocks > 0 && kmin != nullptr; }
};

inline int kv_select_list_cap(int n_kv, int blocks) { return n_kv * blocks * kKvSelectUnion; }
/// Rows the compact buffer needs.
inline int64_t kv_select_compact_rows(int n_kv, int blocks, int block, int local, int max_window) {
    return (int64_t) kv_select_list_cap(n_kv, blocks) * block + local + block + max_window;
}
/// Far blocks for a cache of `max_context` cells with `at` of them on the card.
inline int64_t kv_select_max_blocks(int64_t max_context, int64_t at, int block) {
    return max_context > at ? (max_context - at + block - 1) / block : 0;
}

/// The boxes of the blocks cells [pos, pos + T) touch, from the far cells below pos + T (pos from `pos_dev` when set; only
/// the cells from `far.at` on count).  `max_touch`: the blocks one call may touch (at least T / block + 2).
void kv_index_update(const KvFar& far, const KvSelect& s, int n_kv, int64_t pos, int T, const int32_t* pos_dev, int max_touch,
                     void* stream);
/// Scores the far blocks below the window's newest `local` cells against each row of q ([T][n_head][256], the attention's
/// rows; the best over the row's heads of a KV group), keeps each row's best per KV head, and copies their cells and the cells from the local start through the window's last into
/// s.compact.  s.pos_eff then holds the window's first cell in that view.  Runs from device positions only (a captured window).
void kv_select_gather(const float* q, int T, int n_head, int n_kv, const KvFar& far, const KvSelect& s, const int32_t* pos_dev,
                      void* stream);

}  // namespace basalt::kernels
