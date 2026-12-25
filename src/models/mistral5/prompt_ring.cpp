// src/models/mistral5/prompt_ring.cpp - the prompt path's ring (PromptPath::ring_layers): EXL3 experts off the card copied in a
// batch at a time, in the order the products read them, through slots reused as soon as they have been read.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {

int PromptPath::ring_most() {
    static const int n = [] {
        const char* v = std::getenv("BASALT_PROMPT_RING");
        const int k = v && *v ? std::atoi(v) : kRingMost;
        return k <= 0 ? 0 : std::clamp(k / 2 * 2, 2 * kEx3Batch, 1024);
    }();
    return n;
}

bool PromptPath::ring_layers() const {
    if (ring_most() == 0 || !m_.tier()->peers().empty()) return false;
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (!exl3_layer(l)) return false;
    return true;
}

// The batches' places in the pass. A pass's slots are counted in whole turns of the ring, so an expert has the same slot in every one.
void PromptPath::ring_open() {
    int at = 0;
    for (RingBatch& b : ring_b_) {
        b.first = at;
        b.end = (uint64_t) (at += b.n);
        if (cudaEventCreateWithFlags(&b.in, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&b.read, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("mistral5 prompt: cannot create the ring's events");
    }
    ring_pass_n_ = ((uint64_t) at + ring_n_ - 1) / ring_n_ * ring_n_;
    ring_in_ = ring_out_ = ring_end_ = 0;
}

void PromptPath::ring_close() {
    for (RingBatch& b : ring_b_)
        for (cudaEvent_t e : {b.in, b.read})
            if (e) cudaEventDestroy(e);
    ring_b_.clear();
    ring_x_.clear();
    ring_ = ring_more_ = false;
}

// Copy in the batches whose slots are free: those whose last holders' decode is launched (the copy stream waits for it). Up to batch
// `until` (counted over every pass) at any price; past it only while nothing has to be waited for on the host (an expert the drive
// has not read yet), to the end of the pass, or into the next one when more rows follow.
void PromptPath::ring_pump(cudaStream_t, uint64_t until) {
    const uint64_t N = ring_b_.size(), slot = m_.stage_slot();
    const auto end_of = [&](uint64_t i) { return i / N * ring_pass_n_ + ring_b_[(size_t) (i % N)].end; };
    const uint64_t last = std::max(until, ring_end_ + (ring_more_ ? N : 0));
    while (ring_in_ < last) {
        RingBatch& b = ring_b_[(size_t) (ring_in_ % N)];
        const uint64_t end = end_of(ring_in_);
        if (b.n > 0 && end > (uint64_t) ring_n_) {   // the slots' last holders: read by a batch already launched
            const uint64_t freed = end - ring_n_, done = ring_out_ > 0 ? end_of(ring_out_ - 1) : 0;
            // (a turn's unused slots at a pass's end count as read with the pass)
            const uint64_t have = ring_out_ > 0 && ring_out_ % N == 0 ? ring_out_ / N * ring_pass_n_ : done;
            if (freed > have) {
                if (ring_in_ < until) throw std::runtime_error("mistral5 prompt: a batch of experts wider than the ring");
                return;
            }
            uint64_t by = ring_out_ - 1;   // the first launched batch that covers them
            while (by > 0 && end_of(by - 1) >= freed) --by;
            cudaStreamWaitEvent(copy_, ring_b_[(size_t) (by % N)].read, 0);
        }
        if (ring_in_ >= until && ahead_.running()) {
            int file = -1;   // the batch's last expert from the drive
            for (int i = b.first; i < b.first + b.n; ++i) file = std::max(file, ring_x_[(size_t) i].file);
            if (file >= 0 && !ahead_.ready((size_t) file)) return;
        }
        for (int i = b.first; i < b.first + b.n; ++i) {
            const Staged& x = ring_x_[(size_t) i];
            uint8_t* to = staging_ + (size_t) x.k * slot;
            if (x.file >= 0 && ahead_.running()) continue;
            if (x.batch) {
                batch_dst_.push_back(to);
                batch_src_.push_back(x.host);
                batch_len_.push_back(x.bytes);
            } else {
                cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
            }
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        for (int i = b.first; i < b.first + b.n; ++i) {   // after the RAM's: those cross while the drive's last ones land
            const Staged& x = ring_x_[(size_t) i];
            if (x.file < 0 || !ahead_.running()) continue;
            const uint8_t* from = ahead_.take((size_t) x.file);
            if (!from || cudaMemcpyAsync(staging_ + (size_t) x.k * slot, from, x.bytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess ||
                !ahead_.release_after(copy_))
                throw std::runtime_error("mistral5 prompt: an expert could not be read from the pack");
        }
        if (b.n > 0) cudaEventRecord(b.in, copy_);
        ++ring_in_;
    }
}

void PromptPath::ring_start(cudaStream_t st) {
    ring_end_ = (ring_out_ / ring_b_.size() + 1) * ring_b_.size();
    ring_pump(st, ring_out_);
}

void PromptPath::ring_wait(int l, int b, cudaStream_t st) {
    const size_t at = (size_t) l * (ring_b_.size() / (size_t) m_.geo().n_moe) + (size_t) b;
    if (at != (size_t) (ring_out_ % ring_b_.size())) throw std::runtime_error("mistral5 prompt: the ring's batches out of order");
    if (ring_in_ <= ring_out_) ring_pump(st, ring_out_ + 1);
    if (ring_b_[at].n > 0) cudaStreamWaitEvent(st, ring_b_[at].in, 0);
}

void PromptPath::ring_read(int l, int b, cudaStream_t st) {
    const size_t at = (size_t) l * (ring_b_.size() / (size_t) m_.geo().n_moe) + (size_t) b;
    cudaEventRecord(ring_b_[at].read, st);
    ++ring_out_;
    ring_pump(st, ring_out_);
}

}  // namespace basalt::models::mistral5
