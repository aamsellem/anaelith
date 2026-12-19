// src/models/mistral5/mtp_experts.hpp - the MTP block's routed experts outside the expert tier (Mistral 5 Flash on two
// nodes): `slots` of them on the card, the others nowhere. A draft only has to be likely, and the drafter's layer already
// skips an expert that is off the card, so its experts need no home in RAM (Flash's take 5.6 GiB, which the worker's
// trunk needs). Which ones the card holds follows the drafter: its router's picks are counted on the card, and the
// hottest experts it lacks replace the coldest it holds, read from the pack file between draft chains (the way the
// DeepSeek drafter's experts follow the text).
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {

class MtpExperts {
public:
    ~MtpExperts();
    /// `fd`, `off`: the pack and the MTP layer's first blob (n_expert blobs of `blob` bytes, `stride` apart); `slots` on
    /// the card, the first experts until the drafter's picks say otherwise. False with `err`.
    bool open(int fd, uint64_t off, uint64_t blob, uint64_t stride, int n_expert, int slots, std::string& err);
    /// The device table the layer's experts are read through: a slot's address, 0 for an expert off the card.
    const unsigned long long* tab() const { return tab_; }
    /// The device counts the drafter's router adds its picks to (count_picks).
    int* hist() const { return hist_; }
    /// The device table of the experts on the card ([n]: 0 held, -1 not), for the drafter's router prior.
    const int32_t* held() const { return held_; }
    /// Between draft chains, on the drafter's stream: the experts read in since the last call take their slots.
    void apply(cudaStream_t st);
    /// After a chain (its stream synced): every kPeriod chains the counts are read and the next swaps start.
    void after_chain(cudaStream_t st);

private:
    static constexpr int kPeriod = 16;   // chains between reads of the counts
    static constexpr int kSwaps = 8;     // experts a period brings in at most
    int fd_ = -1, n_ = 0, slots_ = 0;
    uint64_t off_ = 0, blob_ = 0, stride_ = 0;
    uint8_t* dev_ = nullptr;                 // slots x blob
    unsigned long long* tab_ = nullptr;      // [n] device
    unsigned long long* tab_h_ = nullptr;    // [n] pinned, written then copied whole
    int* hist_ = nullptr;                    // [n] device
    int* hist_h_ = nullptr;                  // [n] pinned
    int32_t *held_ = nullptr, *held_h_ = nullptr;   // [n] device and pinned, written with the table
    std::vector<float> heat_;                // decayed counts
    std::vector<int> slot_of_, in_slot_;     // expert -> slot (-1), slot -> expert
    uint8_t* load_h_ = nullptr;              // kSwaps x blob pinned: the experts being read
    std::vector<std::pair<int, int>> want_;  // (expert, slot) of the read in flight
    std::thread loader_;
    std::atomic<bool> loaded_{false};
    bool failed_ = false;
    int chains_ = 0;
    uint64_t swaps_ = 0;
};

/// hist[ids[i]] += 1 for i < n (the drafter's picks), on `stream`.
void count_picks(const int32_t* ids, int n, int* hist, void* stream);

}  // namespace basalt::models::mistral5
