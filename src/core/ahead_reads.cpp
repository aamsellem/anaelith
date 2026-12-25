// src/core/ahead_reads.cpp - see include/basalt/core/ahead_reads.hpp.
#include "basalt/core/ahead_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <utility>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace basalt::core {

AheadReads::~AheadReads() {
    stop();
    if (ring_) cudaFreeHost(ring_);
}

#if defined(_WIN32)
bool AheadReads::start(int, std::vector<Blob>) { return false; }
bool AheadReads::open(int, uint64_t) { return false; }
bool AheadReads::begin(int, uint64_t) { return false; }
void AheadReads::run() {}
#else
bool AheadReads::start(int fd, std::vector<Blob> order) {
    stop();
    if (order.empty()) return false;
    uint64_t most = 0;
    for (const Blob& b : order) most = std::max(most, b.bytes);
    order_ = std::move(order);
    cyclic_ = true;
    return begin(fd, most);
}

bool AheadReads::open(int fd, uint64_t most) {
    stop();
    order_.clear();
    cyclic_ = false;
    return begin(fd, most);
}

bool AheadReads::begin(int fd, uint64_t most) {
    const size_t need = (size_t) ((most + kPage - 1) / kPage * kPage + 2 * kPage);
    if (need > slot_bytes_) {
        if (ring_) cudaFreeHost(ring_);
        ring_ = nullptr;
        slot_bytes_ = 0;
        void* p = nullptr;
        if (cudaHostAlloc(&p, need * kSlots, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ring_ = (uint8_t*) p;
        slot_bytes_ = need;
    }
    fd_ = platform::open_unbuffered(fd);
    if (fd_ < 0) return false;
    for (Slot& s : slots_) s = Slot{this, false, true, 0};
    next_read_ = next_take_ = taken_ = 0;
    quit_ = failed_ = false;
    for (int i = 0; i < kReaders; ++i) readers_.emplace_back([this] { run(); });
    return true;
}

void AheadReads::run() {
    for (;;) {
        Slot* s = nullptr;
        Blob b;
        uint8_t* to = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return quit_ || failed_ || (slots_[next_read_ % kSlots].released && (cyclic_ || next_read_ < order_.size())); });
            if (quit_ || failed_) return;
            const uint64_t n = next_read_++;
            s = &slots_[n % kSlots];
            b = order_[(size_t) (n % order_.size())];
            s->loaded = s->released = false;
            s->skip = (uint32_t) (b.off % kPage);
            to = at((int) (n % kSlots));
        }
        const uint64_t lo = b.off - s->skip, want = s->skip + b.bytes, len = (want + kPage - 1) / kPage * kPage;
        uint64_t got = 0;
        while (got < want) {   // the file's last page may end short of `len`
            const ssize_t r = pread(fd_, to + got, (size_t) (len - got), (off_t) (lo + got));
            if (r <= 0) break;
            got += (uint64_t) r;
            if (got % kPage) break;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            s->loaded = true;
            if (got < want) failed_ = true;
        }
        cv_.notify_all();
    }
}
#endif

size_t AheadReads::queue(const Blob& b) {
    size_t i = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        i = order_.size();
        order_.push_back(b);
    }
    cv_.notify_all();
    return i;
}

size_t AheadReads::waiting() {
    std::lock_guard<std::mutex> lk(mu_);
    return order_.size() - (size_t) next_take_;
}

const uint8_t* AheadReads::take(size_t i) {
    if (!running()) return nullptr;
    std::unique_lock<std::mutex> lk(mu_);
    if (i >= order_.size()) return nullptr;
    for (;;) {
        const uint64_t n = next_take_;
        Slot& s = slots_[n % kSlots];
        cv_.wait(lk, [&] { return failed_ || (next_read_ > n && s.loaded); });
        if (failed_) return nullptr;
        ++next_take_;
        if (n % order_.size() == i) {
            taken_ = n;
            return at((int) (n % kSlots)) + s.skip;
        }
        s.released = true;   // not needed this time
        cv_.notify_all();
    }
}

bool AheadReads::ready(size_t i) {
    if (!running() || i >= order_.size()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint64_t n = next_take_;; ++n) {
        if (failed_) return true;   // take() reports it
        if (n >= next_read_ || n >= next_take_ + kSlots || !slots_[n % kSlots].loaded) return false;
        if (n % order_.size() == i) return true;
    }
}

bool AheadReads::release_after(cudaStream_t st) {
    return cudaLaunchHostFunc(st, [](void* p) {
        Slot* s = static_cast<Slot*>(p);
        AheadReads* o = s->owner;
        {
            std::lock_guard<std::mutex> lk(o->mu_);
            s->released = true;
        }
        o->cv_.notify_all();
    }, &slots_[taken_ % kSlots]) == cudaSuccess;
}

void AheadReads::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    for (std::thread& t : readers_) t.join();
    readers_.clear();
#if !defined(_WIN32)
    if (fd_ >= 0) close(fd_);
#endif
    fd_ = -1;
}

}  // namespace basalt::core
