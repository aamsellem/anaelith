// src/models/deepseek41/duo_trace.hpp - BASALT_DUO_TRACE=FILE: an oracle trace of a two-node run, for offline studies of
// the drafter against the model (tools/duo_oracle.py reads it). Each node writes its own file of binary records:
//   'D' (master)  a drafter block: its anchor, drafts, stated chances and each step's best logits
//   'S' (master)  the block the drafter would have made without the rows of the window before it (a window run ahead)
//   'T' (worker)  a window: its tokens, the sampling, the picks and each head row's best logits
// A run with the trace on is slower (whole rows of logits cross to the host): it measures what is kept, not time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

constexpr int kDuoTraceTop = 64;

inline std::FILE* duo_trace_file() {
    static std::FILE* const f = [] {
        const char* p = std::getenv("BASALT_DUO_TRACE");
        return p != nullptr && *p ? std::fopen(p, "wb") : nullptr;
    }();
    return f;
}

struct DuoTop {
    float logz = 0.0f;                 ///< log of the sum of exp over the whole row
    int32_t ids[kDuoTraceTop];         ///< the best logits' tokens, best first
    float logit[kDuoTraceTop];
};

/// A row's best kDuoTraceTop logits and its log partition.
inline void duo_top(const float* row, int V, DuoTop& o) {
    using E = std::pair<float, int32_t>;
    std::priority_queue<E, std::vector<E>, std::greater<E>> heap;
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) {
        const float v = row[i];
        if (!(v > -INFINITY)) continue;
        mx = std::max(mx, v);
        if ((int) heap.size() < kDuoTraceTop) heap.push({v, i});
        else if (v > heap.top().first) {
            heap.pop();
            heap.push({v, i});
        }
    }
    double sum = 0.0;
    for (int i = 0; i < V; ++i)
        if (row[i] > -INFINITY) sum += std::exp((double) row[i] - (double) mx);
    o.logz = (float) ((double) mx + std::log(std::max(sum, 1e-300)));
    int n = (int) heap.size();
    for (int i = n; i < kDuoTraceTop; ++i) {
        o.ids[i] = -1;
        o.logit[i] = -INFINITY;
    }
    while (n > 0) {
        --n;
        o.ids[n] = heap.top().second;
        o.logit[n] = heap.top().first;
        heap.pop();
    }
}

#pragma pack(push, 1)
struct DuoBlockRec {       // 'D' and 'S', then n DuoTop
    int64_t pos;           ///< the anchor's position
    int32_t anchor;
    int32_t n;             ///< drafts made
    int32_t drawn;         ///< 1 when the drafts were drawn from the proposal
    int32_t gap;           ///< 'S': the rows before the anchor the drafter did not have
    int32_t token[8];
    float conf[8];
};
struct DuoWinRec {         // 'T', then T tokens, head picks, [5 drafts, 5 x 64 ids, 5 x 64 chances when n_drawn > 0], head DuoTop
    int64_t pos;
    int32_t T, head, n_drawn, greedy, top_k, chain;
    float temperature, top_p, min_p, think_temperature;
    uint64_t seed, counter;
};
#pragma pack(pop)

}  // namespace basalt::models::deepseek41
