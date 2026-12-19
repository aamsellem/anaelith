// src/models/mistral5/mtp_experts.cpp - the MTP block's experts on the card, following the drafter (mtp_experts.hpp).
#include "models/mistral5/mtp_experts.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace basalt::models::mistral5 {

MtpExperts::~MtpExperts() {
    if (loader_.joinable()) loader_.join();
    if (dev_) cudaFree(dev_);
    if (tab_) cudaFree(tab_);
    if (hist_) cudaFree(hist_);
    if (held_) cudaFree(held_);
    if (held_h_) cudaFreeHost(held_h_);
    if (tab_h_) cudaFreeHost(tab_h_);
    if (hist_h_) cudaFreeHost(hist_h_);
    if (load_h_) cudaFreeHost(load_h_);
    if (swaps_ > 0) basalt::log::info("basalt mistral5", "the drafter's experts: %llu brought onto the card as it drafted", (unsigned long long) swaps_);
}

bool MtpExperts::open(int fd, uint64_t off, uint64_t blob, uint64_t stride, int n_expert, int slots, std::string& err) {
    fd_ = fd, off_ = off, blob_ = blob, stride_ = stride, n_ = n_expert, slots_ = std::min(slots, n_expert);
    const uint64_t slot = (blob + 255) / 256 * 256;
    if (cudaMalloc((void**) &dev_, (size_t) slots_ * slot) != cudaSuccess || cudaMalloc((void**) &tab_, (size_t) n_ * 8) != cudaSuccess ||
        cudaMalloc((void**) &hist_, (size_t) n_ * 4) != cudaSuccess || cudaMalloc((void**) &held_, (size_t) n_ * 4) != cudaSuccess ||
        cudaHostAlloc((void**) &held_h_, (size_t) n_ * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &tab_h_, (size_t) n_ * 8, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &hist_h_, (size_t) n_ * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &load_h_, (size_t) std::max(kSwaps, 1) * blob, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "no room for the drafter's " + std::to_string(slots_) + " experts on the card";
        return false;
    }
    blob_ = blob;
    stride_ = stride;
    heat_.assign((size_t) n_, 0.f);
    slot_of_.assign((size_t) n_, -1);
    in_slot_.assign((size_t) slots_, -1);
    std::memset(tab_h_, 0, (size_t) n_ * 8);
    // the first experts, read now (the drafter's picks move the set from the first chains on)
    for (int s = 0; s < slots_; s += kSwaps) {
        const int m = std::min(kSwaps, slots_ - s);
        for (int j = 0; j < m; ++j)
            if (!platform::pread_all(fd_, load_h_ + (size_t) j * blob_, blob_, off_ + (uint64_t) (s + j) * stride_)) {
                err = "cannot read the drafter's experts from the pack";
                return false;
            }
        for (int j = 0; j < m; ++j) {
            uint8_t* d = dev_ + (size_t) (s + j) * slot;
            if (cudaMemcpy(d, load_h_ + (size_t) j * blob_, blob_, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "cannot copy the drafter's experts to the card";
                return false;
            }
            slot_of_[(size_t) (s + j)] = s + j;
            in_slot_[(size_t) (s + j)] = s + j;
            tab_h_[s + j] = (unsigned long long) (uintptr_t) d;
        }
    }
    for (int e = 0; e < n_; ++e) held_h_[e] = slot_of_[(size_t) e] >= 0 ? 0 : -1;
    if (cudaMemcpy(tab_, tab_h_, (size_t) n_ * 8, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemset(hist_, 0, (size_t) n_ * 4) != cudaSuccess ||
        cudaMemcpy(held_, held_h_, (size_t) n_ * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cannot write the drafter's expert table";
        return false;
    }
    basalt::log::info("basalt mistral5", "the drafter's experts: %d of %d on the card (%.2f GiB), none in RAM, following its picks",
                      slots_, n_, (double) slots_ * (double) slot / (double) (1ull << 30));
    return true;
}

void MtpExperts::apply(cudaStream_t st) {
    if (!loaded_.load(std::memory_order_acquire)) return;
    if (loader_.joinable()) loader_.join();
    loaded_.store(false, std::memory_order_relaxed);
    if (failed_) return;
    const uint64_t slot = (blob_ + 255) / 256 * 256;
    // the table first (the leaving experts off it, no draft reads a slot being written), then the blobs, then the table
    // with the arriving ones: all on the drafter's stream, between chains
    for (const auto& [e, s] : want_) {
        const int old = in_slot_[(size_t) s];
        if (old >= 0) {
            tab_h_[old] = 0;
            slot_of_[(size_t) old] = -1;
        }
    }
    cudaMemcpyAsync(tab_, tab_h_, (size_t) n_ * 8, cudaMemcpyHostToDevice, st);
    for (size_t j = 0; j < want_.size(); ++j) {
        const auto [e, s] = want_[j];
        cudaMemcpyAsync(dev_ + (size_t) s * slot, load_h_ + j * blob_, blob_, cudaMemcpyHostToDevice, st);
        in_slot_[(size_t) s] = e;
        slot_of_[(size_t) e] = s;
        tab_h_[e] = (unsigned long long) (uintptr_t) (dev_ + (size_t) s * slot);
    }
    cudaMemcpyAsync(tab_, tab_h_, (size_t) n_ * 8, cudaMemcpyHostToDevice, st);
    for (int e = 0; e < n_; ++e) held_h_[e] = slot_of_[(size_t) e] >= 0 ? 0 : -1;
    cudaMemcpyAsync(held_, held_h_, (size_t) n_ * 4, cudaMemcpyHostToDevice, st);
    // the pinned table and blobs are read by the copies above: the next read waits for them (after_chain syncs)
    swaps_ += want_.size();
    want_.clear();
}

void MtpExperts::after_chain(cudaStream_t st) {
    if (++chains_ % kPeriod != 0 || loader_.joinable() || !want_.empty()) return;
    if (cudaMemcpyAsync(hist_h_, hist_, (size_t) n_ * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemsetAsync(hist_, 0, (size_t) n_ * 4, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    for (int e = 0; e < n_; ++e) heat_[(size_t) e] = 0.5f * heat_[(size_t) e] + (float) hist_h_[e];
    // the hottest experts off the card against the coldest on it, a pair while the first beats the second twice over
    std::vector<int> off, on;
    for (int e = 0; e < n_; ++e) (slot_of_[(size_t) e] < 0 ? off : on).push_back(e);
    std::sort(off.begin(), off.end(), [&](int a, int b) { return heat_[(size_t) a] > heat_[(size_t) b]; });
    std::sort(on.begin(), on.end(), [&](int a, int b) { return heat_[(size_t) a] < heat_[(size_t) b]; });
    for (size_t j = 0; j < (size_t) kSwaps && j < off.size() && j < on.size(); ++j) {
        if (heat_[(size_t) off[j]] < 2.f * heat_[(size_t) on[j]] + 1.f) break;
        want_.push_back({off[j], slot_of_[(size_t) on[j]]});
    }
    if (want_.empty()) return;
    loader_ = std::thread([this] {
        for (size_t j = 0; j < want_.size(); ++j)
            if (!platform::pread_all(fd_, load_h_ + j * blob_, blob_, off_ + (uint64_t) want_[j].first * stride_)) {
                failed_ = true;
                basalt::log::warn("basalt mistral5", "the drafter's experts: a read from the pack failed; the set stays as it is");
                break;
            }
        loaded_.store(true, std::memory_order_release);
    });
}

}  // namespace basalt::models::mistral5
