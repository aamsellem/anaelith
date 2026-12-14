// src/models/ergo/host_experts.hpp - the routed experts a card does not hold, computed by the CPU from the pack's
// experts section mapped read-only (file-backed pages: under memory pressure the kernel drops them and reads them again
// instead of stalling the machine). A token's chosen experts run on a fixed set of threads: each expert's up rows
// split between them, then its down rows (the CPU tier's ReLU^2 rows, cpu::native_fmt_relu2).
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/ergo/pack.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::ergo {

class HostExperts {
public:
    ~HostExperts();
    /// Maps the experts of blocks [first, end) and starts `threads` workers (0: the machine's cores less two), which
    /// spin up to `spin_us` microseconds for the next phase before they sleep.
    bool open(const Pack& p, int first, int end, int threads, std::string& err, int spin_us = 1000);
    /// Block l's experts ids[j] for the slots where `host[j]`, on the input row `a` (n_embd floats): row j of `y`
    /// ([k][n_embd]) for each such slot.
    void run(int l, const int32_t* ids, const bool* host, int k, const float* a, float* y);
    /// The same for `rows` tokens at once (a prompt chunk): ids, host [rows][k], a [rows][n_embd], y [rows * k][n_embd].
    /// The tokens that chose one expert go through it together, so its rows are read once for the chunk.
    void run_rows(int l, int rows, const int32_t* ids, const bool* host, int k, const float* a, float* y);
    /// Locks block l's expert e in RAM (its mapped pages read now and kept: no fault, no disk read on a later use).
    /// The bytes locked; 0 when the system refuses (the lock limit).
    uint64_t lock(int l, int e);
    /// The blob of block l's expert e in the mapping.
    const uint8_t* blob(int l, int e) const;

private:
    struct Job {   ///< one expert and the (token, slot) entries that chose it
        const kernels::cpu::NativeFmt* f = nullptr;
        const uint8_t* blob = nullptr;
        int e0 = 0, ne = 0;   ///< its entries in ent_
    };
    void work(int w);
    void phase(int ph);

    std::optional<platform::MappedFile> map_;
    uint64_t base_ = 0;   ///< file offset the mapping starts at
    std::vector<ExpertLayer> layers_;
    std::vector<kernels::cpu::NativeFmt> fmt_;
    int first_ = 0;
    // the round in flight
    std::vector<Job> jobs_;
    std::vector<uint8_t> act_;   ///< [rows][act stride]: each token's input quantized once
    size_t act_stride_ = 0;
    std::vector<int> ent_tok_;   ///< per entry: its token
    std::vector<float*> ent_y_;  ///< per entry: its output row
    std::vector<std::vector<float>> ff_;
    std::vector<std::vector<uint8_t>> hq_;
    int ph_ = 0, parts_ = 1, spin_us_ = 1000;
    std::atomic<int> next_{0}, arrived_{0};
    std::atomic<uint64_t> round_{0};   ///< bumped (under mu_) to start a phase
    bool quit_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;
};

}  // namespace basalt::models::ergo
