// src/core/expert_source_ahead.hpp - a RAM copy of every expert filled beside the plan (FileExpertSource::read_ahead).
#pragma once

#include "basalt/core/expert_source.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

struct FileExpertSource::Ahead {
    FileExpertSource src;                 ///< the experts' section: where each one lies
    RamAllocation arena;
    std::vector<uint64_t> offsets;        ///< [layer * n_expert + expert] its place in the arena: all of them, in order
    uint64_t bytes = 0;                   ///< of the experts alone; the arena goes on after them
    platform::PassingHostBytes passing;   ///< what has landed, until a plan takes the arena
    std::atomic<bool> stop{false};
    std::future<std::string> done;
    std::string why;                      ///< of a read that failed
    double seconds = 0;
    /// Waits for the last expert; the reason of a failure, or empty.
    const std::string& wait();
    /// The arena given back: a plan wants another one.
    void arena_drop();
    ~Ahead();
};

}  // namespace basalt::core
