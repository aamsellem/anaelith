// src/core/expert_tier_early.hpp - what a start that answers early knows of each expert (expert_tier_early.cpp).
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

struct ExpertTier::Early {
    enum : uint8_t { kAbsent, kReading, kThere };
    std::unique_ptr<std::atomic<uint8_t>[]> state;    ///< [layer * n_expert + e]
    std::vector<std::pair<int32_t, int32_t>> rest;    ///< the experts read behind the start
    std::atomic<size_t> next{0};
    std::atomic<bool> all{false}, stop{false};
    std::atomic<int> running{0};                      ///< readers at work
    std::atomic<int64_t> asked{0};
    std::atomic<uint64_t> read{0};
    uint64_t buffer = 0;
    int direct = -1;
    std::chrono::steady_clock::time_point t0{};
    std::vector<std::thread> readers;
    void halt();   ///< ends the readers: before anything they use goes
    ~Early();
};

}  // namespace basalt::core
