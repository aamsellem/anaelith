// src/models/qwen4exp/serve/indexer_keys.hpp - the indexer keys of a slot's cells, in RAM. The card keeps one pooled row a block of four
// cells; when cells move by a part of a block, no row holds the new block's four. So with changed prompts joined (BASALT_SPLICE) a prompt read
// leaves each cell's own key here, 132 bytes a cell and layer, and a move pools them again at the new places: the rows a read there would write.
// A cell without one (a reply's, a restored conversation's) gets its old row's at its first such move, and keeps it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

constexpr int64_t kKeyCells = 4096;   ///< cells a block of keys holds

/// Keys of up to kKeyCells cells: [layer][kKeyCells][record], page-locked. Written once, then read only.
struct KeyBlock {
    uint8_t* data = nullptr;
    std::function<void(uint8_t*)> back;
    ~KeyBlock() { if (data && back) back(data); }
    KeyBlock() = default;
    KeyBlock(const KeyBlock&) = delete;
    KeyBlock& operator=(const KeyBlock&) = delete;
};

/// Cells [a, b) of the slot: cell a's key is the block's number `at`.
struct KeyRun {
    int64_t a = 0, b = 0, at = 0;
    std::shared_ptr<const KeyBlock> block;
};

/// A slot's runs, in order and apart.
class KeyRuns {
public:
    bool empty() const { return v_.empty(); }
    const std::vector<KeyRun>& all() const { return v_; }
    void clear() { v_.clear(); }
    /// Cells [a, b) are read again, or hold another text.
    void cut(int64_t a, int64_t b = INT64_MAX) {
        if (v_.empty() || v_.back().b <= a || a >= b) return;
        std::vector<KeyRun> out;
        for (KeyRun& r : v_) {
            if (r.b <= a || r.a >= b) {
                out.push_back(std::move(r));
                continue;
            }
            if (r.a < a) out.push_back({r.a, a, r.at, r.block});
            if (r.b > b) out.push_back({b, r.b, r.at + (b - r.a), r.block});
        }
        v_ = std::move(out);
    }
    /// The ones of cells [a, b), clipped to them.
    std::vector<KeyRun> of(int64_t a, int64_t b) const {
        std::vector<KeyRun> out;
        for (const KeyRun& r : v_)
            if (r.b > a && r.a < b) out.push_back({std::max(a, r.a), std::min(b, r.b), r.at + std::max<int64_t>(0, a - r.a), r.block});
        return out;
    }
    /// Cells [a, b) have the keys of `list`, and no others.
    void set(int64_t a, int64_t b, const std::vector<KeyRun>& list) {
        cut(a, b);
        v_.insert(v_.end(), list.begin(), list.end());
        std::sort(v_.begin(), v_.end(), [](const KeyRun& x, const KeyRun& y) { return x.a < y.a; });
    }
private:
    std::vector<KeyRun> v_;
};

/// The parts of [a, b) that `runs` (in order, inside it) leave out.
inline std::vector<std::pair<int64_t, int64_t>> without_keys(int64_t a, int64_t b, const std::vector<KeyRun>& runs) {
    std::vector<std::pair<int64_t, int64_t>> out;
    for (const KeyRun& r : runs) {
        if (r.a > a) out.push_back({a, r.a});
        a = std::max(a, r.b);
    }
    if (b > a) out.push_back({a, b});
    return out;
}

/// The blocks' memory, taken as conversations grow and kept for the next ones; at most `most` bytes.
class KeyPool {
public:
    /// `take(bytes)` page-locked memory or null, `release` gives it back.
    void open(size_t block, size_t most, std::function<uint8_t*(size_t)> take, std::function<void(uint8_t*)> release) {
        block_ = block, most_ = most, take_ = std::move(take), free_->release = std::move(release);
    }
    bool on() const { return block_ > 0; }
    size_t held() const { return held_; }
    /// Room for the keys of cells [a, a + n), as runs whose keys are still to be written: short reads share a block. Empty: the bound is
    /// reached, or the machine has no memory for it.
    std::vector<KeyRun> room(int64_t a, int64_t n) {
        const std::lock_guard<std::mutex> lk(mu_);
        std::vector<KeyRun> out;
        for (const int64_t end = a + n; a < end;) {
            if (!open_ || used_ == kKeyCells) {
                open_ = block();
                used_ = 0;
                if (!open_) return {};
            }
            const int64_t k = std::min(end - a, kKeyCells - used_);
            out.push_back({a, a + k, used_, open_});
            a += k, used_ += k;
        }
        return out;
    }
private:
    // The free list outlives the pool as long as a block does.
    struct Free {
        std::mutex mu;
        std::vector<uint8_t*> list;
        std::function<void(uint8_t*)> release;
        ~Free() {
            for (uint8_t* p : list) release(p);
        }
    };
    std::shared_ptr<KeyBlock> block() {
        uint8_t* p = nullptr;
        {
            const std::lock_guard<std::mutex> lk(free_->mu);
            if (!free_->list.empty()) p = free_->list.back(), free_->list.pop_back();
        }
        if (!p) {
            if (held_ + block_ > most_ || !(p = take_(block_))) return nullptr;
            held_ += block_;
        }
        auto k = std::make_shared<KeyBlock>();
        k->data = p;
        k->back = [f = free_](uint8_t* q) {
            const std::lock_guard<std::mutex> lk(f->mu);
            f->list.push_back(q);
        };
        return k;
    }
    std::mutex mu_;
    size_t block_ = 0, most_ = 0, held_ = 0;
    std::shared_ptr<Free> free_ = std::make_shared<Free>();
    std::shared_ptr<KeyBlock> open_;   ///< the block being filled, `used_` cells of it taken
    int64_t used_ = 0;
    std::function<uint8_t*(size_t)> take_;
};

}  // namespace basalt::models::qwen4exp::serve
