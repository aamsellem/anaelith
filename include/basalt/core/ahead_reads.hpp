// include/basalt/core/ahead_reads.hpp - a file's blobs read ahead in a known cyclic order into a page-locked ring.
//
// A long prompt copies the experts only the pack holds to the card layer by layer, pass after pass, in the same order.
// Through the mapped file each is faulted in a page at a time on the launching thread, and stays in the file cache.
// Here reader threads keep the ring ahead of the copies with whole direct reads (platform::open_unbuffered), so the drive
// runs while the card computes and nothing reaches the file cache.
#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class AheadReads {
public:
    struct Blob {
        uint64_t off = 0, bytes = 0;
    };
    AheadReads() = default;
    ~AheadReads();
    AheadReads(const AheadReads&) = delete;
    AheadReads& operator=(const AheadReads&) = delete;

    /// Starts reading `order` from its first blob, over and over. False (nothing started) where the file cannot be read
    /// around the file cache or the ring cannot be pinned. The ring stays allocated for the next start.
    bool start(int fd, std::vector<Blob> order);
    bool running() const { return !readers_.empty(); }
    /// Blob `i` of the order, waiting for its read; the ones before it that were not taken are let go. The bytes hold until
    /// `release_after`'s work on `st` has run. Null when a read failed.
    const uint8_t* take(size_t i);
    /// Whether take(i) would return at once: blob `i` and the ones before it still to be taken are read.
    bool ready(size_t i);
    /// Gives the last taken blob's place back once the work already on `st` is done.
    bool release_after(cudaStream_t st);
    /// Joins the readers. Every stream given to release_after has to be done.
    void stop();

private:
    static constexpr int kSlots = 64, kReaders = 4;
    static constexpr uint64_t kPage = 4096;
    struct Slot {
        AheadReads* owner = nullptr;
        bool loaded = false, released = true;
        uint32_t skip = 0;
    };
    void run();
    uint8_t* at(int s) const { return ring_ + (size_t) s * slot_bytes_; }

    std::vector<Blob> order_;
    std::vector<std::thread> readers_;
    std::mutex mu_;
    std::condition_variable cv_;
    Slot slots_[kSlots];
    uint8_t* ring_ = nullptr;
    size_t slot_bytes_ = 0;
    uint64_t next_read_ = 0, next_take_ = 0, taken_ = 0;
    int fd_ = -1;
    bool quit_ = false, failed_ = false;
};

}  // namespace basalt::core
