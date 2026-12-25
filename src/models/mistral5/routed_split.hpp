// src/models/mistral5/routed_split.hpp - which experts of a routed read go over the link, and whether such a read pays (no GPU
// types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

struct RoutedSplit {
    int copies = 0;          ///< the first experts of the order are copied in
    int pool_rows = 0;       ///< the rows of the others, the CPU pool's
    double pool_units = 0;   ///< their work, in full jobs
};

/// The work of `rows` rows of one expert in full jobs of `job_rows` rows. A job reads the expert's weights once: half its cost is
/// that read, half goes with its rows.
inline double routed_units(int rows, int job_rows) {
    return 0.5 * ((rows + job_rows - 1) / job_rows) + 0.5 * rows / job_rows;
}

/// `order`: the off-card experts a layer's rows chose, the most rows first; `rows[e]`: the rows of expert e. Experts are copied in from
/// the front, at most `room`, until one more copy (`copy_ms` each) would end after the pool's work on the others (`job_ms` a full job).
/// `busy_ms`: the link still carries earlier copies that long.
inline RoutedSplit routed_split(const std::vector<int>& order, const std::vector<int>& rows, int room, int job_rows, double copy_ms,
                                double job_ms, double busy_ms = 0) {
    RoutedSplit s;
    for (int e : order) s.pool_rows += rows[(size_t) e], s.pool_units += routed_units(rows[(size_t) e], job_rows);
    room = std::min(room, (int) order.size());
    while (s.copies < room && busy_ms + (s.copies + 1) * copy_ms <= s.pool_units * job_ms) {
        const int n = rows[(size_t) order[(size_t) s.copies++]];
        s.pool_rows -= n, s.pool_units -= routed_units(n, job_rows);
    }
    return s;
}

/// What a layer of a routed read is expected to need of the link and the pool, from the choices of the reads before: the rows
/// that chose each expert, older reads at half the weight of the next. Before a layer's first read all experts are as likely.
class RoutedChoices {
public:
    void open(int layers, int experts, int used) {
        experts_ = experts, even_ = (double) used / experts;
        chosen_.assign((size_t) layers * experts, 0.f);
        rows_.assign((size_t) layers, 0.);
    }

    /// Layer `l` of a read of `rows` rows: `chosen[e]` of them chose expert e.
    void saw(int l, const std::vector<int>& chosen, int rows) {
        float* c = chosen_.data() + (size_t) l * experts_;
        for (int e = 0; e < experts_; ++e) c[e] = 0.5f * c[e] + (float) chosen[(size_t) e];
        rows_[(size_t) l] = 0.5 * rows_[(size_t) l] + rows;
    }

    /// The split of layer `l` a read of `rows` rows is expected to get; `off[e]`: expert e is off the card. The `ahead` likeliest are
    /// on the card by then (likely()).
    RoutedSplit expect(int l, const uint8_t* off, int rows, int room, int job_rows, double copy_ms, double job_ms, int ahead = 0) {
        const float* c = chosen_.data() + (size_t) l * experts_;
        const double each = rows / (rows_[(size_t) l] + kEvenRows);
        expected_.assign((size_t) experts_, 0);
        order_.clear();
        double rare = 0;   // experts expected in less than one row: as many of them get one as that adds up to
        for (int e = 0; e < experts_; ++e) {
            if (!off[e]) continue;
            const double n = each * (c[e] + kEvenRows * even_);
            if (n < 1 && (rare += n) < 1) continue;
            if (n < 1) rare -= 1;
            expected_[(size_t) e] = std::max(1, (int) std::lround(n));
            order_.push_back(e);
        }
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return expected_[(size_t) a] > expected_[(size_t) b]; });
        order_.erase(order_.begin(), order_.begin() + std::min((size_t) std::max(0, ahead), order_.size()));
        return routed_split(order_, expected_, room, job_rows, copy_ms, job_ms);
    }

    /// The rows of a read of `rows` that are expected to choose expert `e` of layer `l`.
    double expected(int l, int e, int rows) const {
        const double* n = &rows_[(size_t) l];
        return *n > 0 ? chosen_[(size_t) l * experts_ + e] / *n * rows : 0;
    }

    /// The `n` experts off the card that layer `l`'s next rows are the likeliest to choose, from the reads before (none before the first),
    /// into `out`; those that fewer than one row in two reads chose are left out.
    void likely(int l, const uint8_t* const* off, int n, std::vector<int>& out) {
        out.clear();
        if (n <= 0 || rows_[(size_t) l] <= 0) return;
        const float* c = chosen_.data() + (size_t) l * experts_;
        for (int e = 0; e < experts_; ++e)
            if (off[e] && c[e] >= 0.5f) out.push_back(e);
        const auto more = [c](int a, int b) { return c[a] != c[b] ? c[a] > c[b] : a < b; };
        if ((int) out.size() > n) {
            std::nth_element(out.begin(), out.begin() + n, out.end(), more);
            out.resize((size_t) n);
        }
    }

private:
    static constexpr double kEvenRows = 64;   // the rows' worth of even choices beside the seen ones: a short read misses most experts
    int experts_ = 0;
    double even_ = 0;
    std::vector<float> chosen_;   // [layer * experts + e]
    std::vector<double> rows_;    // [layer]
    std::vector<int> expected_, order_;
};

/// Whether a routed read is expected to take less than a pass that copies every off-card expert in. All in milliseconds, summed over
/// the layers: `split`, the link and the pool side by side; `card`, the card's work until the choices are back, or its upper bound
/// from a pass (negative: neither yet, then taken as long as the split); `copies`, a pass's copies, which the card's work of a pass
/// can hide behind but not shorten. On a link fast enough that the card's own work outlasts the copies this is never true.
inline bool routed_pays(double split, double card, double copies) { return split + (card < 0 ? split : card) < copies; }

}  // namespace basalt::models::mistral5
