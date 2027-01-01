// src/core/expert_tier_early.cpp - a start that answers before its experts are all in RAM (ExpertTierSpec::early).
//
// The start's pass reads the experts the card takes copies of, the most routed ones, which serve most of what a token asks for. The
// start is over then, and the rest of the RAM tier is read behind it. Each expert has a state here: what reads its bytes calls need()
// first, and one that is not there yet is read at once by whoever asks. An expert is read and turned by one thread only, and its state
// says so before anyone else looks at it.
#include "expert_tier_early.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace basalt::core {
namespace { constexpr int kBand = 32; }   // ranks read together behind the start

void ExpertTier::Early::halt() {
    stop.store(true);
    for (std::thread& t : readers) t.join();
    readers.clear();
}

ExpertTier::Early::~Early() {
    halt();
    if (direct >= 0) platform::close_fd(direct);
}

bool ExpertTier::landed() const { return !early_ || early_->all.load(std::memory_order_acquire); }

// The caller holds the expert (Early::kReading). A drive that cannot give a model's bytes ends the process, as it ends a start.
void ExpertTier::read_early(int layer, int e, uint8_t* buf) const {
    constexpr uint64_t kPage = 4096;
    Early& y = *early_;
    const uint64_t off = blob_off_at(layer, e), n = blob_bytes_at(layer, e), a0 = off - off % kPage, a1 = (off + n + kPage - 1) / kPage * kPage;
    uint8_t* const to = ram_ptr(layer, e);
    uint64_t got = 0;
    while (y.direct >= 0 && got < off + n - a0) {
        const int64_t r = platform::pread(y.direct, buf + got, (size_t) (a1 - a0 - got), a0 + got);
        if (r <= 0) break;
        got += (uint64_t) r;
    }
    if (got >= off + n - a0) std::memcpy(to, buf + (off - a0), (size_t) n);
    else if (!platform::pread_all(s_.fd, to, n, off)) {
        basalt::log::error(s_.area.c_str(), "expert %d of layer %d cannot be read from the model's file: the engine ends", e, layer);
        std::_Exit(1);
    }
    if (permuted_at_land_) kernels::cpu::mxfp4_permute_down_colmajor(to + fmt_[(size_t) layer].down_off, s_.n_embd, s_.n_ff);
    early_landed(layer, e);
}

void ExpertTier::early_landed(int layer, int e) const {
    std::atomic<uint8_t>& s = early_->state[(size_t) layer * n_expert_ + e];
    s.store(Early::kThere, std::memory_order_release);
    s.notify_all();
}

void ExpertTier::need(int layer, const int32_t* experts, int n) const {
    if (landed()) return;
    Early& y = *early_;
    const auto at = [&](int i) -> std::atomic<uint8_t>& { return y.state[(size_t) layer * n_expert_ + experts[i]]; };
    std::vector<int32_t> mine;
    for (int i = 0; i < n; ++i) {
        uint8_t none = Early::kAbsent;
        if (at(i).load(std::memory_order_acquire) == Early::kAbsent && at(i).compare_exchange_strong(none, Early::kReading)) mine.push_back(experts[i]);
    }
    if (!mine.empty()) {
        y.asked.fetch_add((int64_t) mine.size(), std::memory_order_relaxed);
        std::atomic<size_t> next{0};
        const auto work = [&] {
            uint8_t* buf = (uint8_t*) platform::alloc_aligned((size_t) y.buffer, 4096);
            if (buf == nullptr) { basalt::log::error(s_.area.c_str(), "no RAM to read an expert"); std::_Exit(1); }
            for (size_t i; (i = next.fetch_add(1)) < mine.size();) read_early(layer, mine[i], buf);
            platform::free_aligned(buf);
        };
        std::vector<std::thread> others;
        for (size_t t = 1; t < std::min<size_t>(mine.size(), 8); ++t) others.emplace_back(work);
        work();
        for (std::thread& t : others) t.join();
    }
    for (int i = 0; i < n; ++i)
        while (at(i).load(std::memory_order_acquire) != Early::kThere) at(i).wait(Early::kReading, std::memory_order_acquire);
}

void ExpertTier::await_landed() const {
    if (!landed()) early_->all.wait(false, std::memory_order_acquire);
}

// The rest of the tier, in the file's order, from the start's end on.
void ExpertTier::read_rest() {
    if (!early_ || !early_->readers.empty()) return;
    Early& y = *early_;
    y.direct = platform::open_unbuffered(s_.fd);
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) y.buffer = std::max(y.buffer, blob_bytes_at(l, e) + 2 * 4096);
    // the more routed ones first, in bands of ranks, each in the file's order: a token soon finds nearly all it asks for
    std::vector<int32_t> band((size_t) n_layers_ * n_expert_);
    for (int l = 0; l < n_layers_; ++l)
        for (int r = 0; r < n_expert_; ++r) band[(size_t) l * n_expert_ + ranked(l, r)] = (int32_t) std::max<int64_t>(0, r - base_n(l)) / kBand;
    const auto key = [&](const std::pair<int32_t, int32_t>& x) { return std::make_pair(band[(size_t) x.first * n_expert_ + x.second], blob_off_at(x.first, x.second)); };
    std::sort(y.rest.begin(), y.rest.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
    y.t0 = std::chrono::steady_clock::now();
    constexpr int kReaders = 4;   // as many as leave a visit's own reads a short queue at the drive
    y.running.store(kReaders);
    for (int t = 0; t < kReaders; ++t)
        y.readers.emplace_back([this, &y] {
            uint8_t* buf = (uint8_t*) platform::alloc_aligned((size_t) y.buffer, 4096);
            uint64_t bytes = 0;
            for (size_t i; buf != nullptr && !y.stop.load(std::memory_order_relaxed) && (i = y.next.fetch_add(1)) < y.rest.size();) {
                const auto [l, e] = y.rest[i];
                std::atomic<uint8_t>& s = y.state[(size_t) l * n_expert_ + e];
                uint8_t none = Early::kAbsent;
                if (s.compare_exchange_strong(none, Early::kReading)) read_early(l, e, buf), bytes += blob_bytes_at(l, e);
            }
            platform::free_aligned(buf);
            y.read.fetch_add(bytes);
            if (y.running.fetch_sub(1) != 1 || y.stop.load()) return;
            for (const auto& [l, e] : y.rest) need(l, &e, 1);   // one that a visit is reading right now, or that no buffer was there for
            y.all.store(true, std::memory_order_release);
            y.all.notify_all();
            basalt::log::info(s_.area.c_str(), "RAM expert tier whole: %.1f GiB read behind the start in %.1f s (%lld experts were asked for before)",
                              (double) y.read.load() / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - y.t0).count(),
                              (long long) y.asked.load());
        });
}

}  // namespace basalt::core
