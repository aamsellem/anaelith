// src/models/ergo/host_experts.cpp - see the header.
#include "models/ergo/host_experts.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::models::ergo {

namespace cpu = kernels::cpu;

HostExperts::~HostExperts() {
    {
        std::lock_guard<std::mutex> g(mu_);
        quit_ = true;
        ++round_;
    }
    cv_.notify_all();
    for (std::thread& t : threads_) t.join();
}

bool HostExperts::open(const Pack& p, int first, int end, int threads, std::string& err, int spin_us) {
    spin_us_ = spin_us;
    const Geometry& g = p.geo;
    first_ = first;
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int l = std::max(first, g.n_dense); l < end; ++l) {
        const ExpertLayer& E = p.experts[(size_t) l];
        lo = std::min(lo, E.offset);
        hi = std::max(hi, E.offset + E.blob_bytes * (uint64_t) E.n_expert);
    }
    layers_.assign(p.experts.begin() + first, p.experts.begin() + end);
    fmt_.resize(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i)
        if (layers_[i].n_expert &&
            !cpu::native_fmt_relu2(layers_[i].up_type, layers_[i].d_type, g.n_embd, g.n_ff_exp, fmt_[i], err))
            return false;
    if (hi == 0) return true;   // no routed block in the range
    platform::MapOptions o;
    o.offset = p.experts_range.offset + lo;
    o.bytes = hi - lo;
    map_ = platform::MappedFile::open_ro(p.file.path(), &err, o);
    if (!map_) return false;
    base_ = lo;
    act_.resize(cpu::kNativeActBytes);
    if (threads <= 0) threads = std::max(1, (int) std::thread::hardware_concurrency() - 2);
    parts_ = threads + 1;
    for (int w = 0; w < threads; ++w) threads_.emplace_back([this, w] { work(w); });
    return true;
}

uint64_t HostExperts::lock(int l, int e) {
    const ExpertLayer& E = layers_[(size_t) (l - first_)];
    const platform::LockResult r = platform::lock_view(const_cast<uint8_t*>(blob(l, e)), E.blob_bytes);
    return r.ok ? r.locked_bytes : 0;
}

const uint8_t* HostExperts::blob(int l, int e) const {
    const ExpertLayer& E = layers_[(size_t) (l - first_)];
    return map_->data() + (E.offset - base_) + (uint64_t) e * E.blob_bytes;
}

// one phase of the round: its tasks (an expert's part of rows) taken in turn by every thread, this one included
void HostExperts::phase(int ph) {
    const int tasks = (int) jobs_.size() * parts_;
    for (int t; (t = next_.fetch_add(1)) < tasks;) {
        const Job& j = jobs_[(size_t) (t / parts_)];
        const int part = t % parts_, jx = t / parts_;
        const int rows = ph == 0 ? (int) j.f->n_ff : (int) j.f->n_embd;
        const int r0 = (int) ((int64_t) rows * part / parts_), r1 = (int) ((int64_t) rows * (part + 1) / parts_);
        if (ph == 0) {
            const void* a[1] = {act_.data()};
            float* ff[1] = {ff_[(size_t) jx].data()};
            cpu::native_gu_rows(*j.f, j.blob, a, 1, ff, r0, r1);
        } else {
            const void* h[1] = {hq_[(size_t) jx].data()};
            float* y[1] = {j.y};
            cpu::native_down_rows(*j.f, j.blob, h, 1, y, r0, r1);
        }
    }
}

void HostExperts::work(int) {
    uint64_t seen = 0;
    for (;;) {
        // a short spin first: the next block's phase usually starts within a millisecond (the card's attention), and a
        // worker that slept in the kernel meanwhile wakes on a core that left its fast state
        const auto spin0 = std::chrono::steady_clock::now();
        while (round_.load(std::memory_order_acquire) == seen &&
               std::chrono::steady_clock::now() - spin0 < std::chrono::microseconds(spin_us_))
            std::this_thread::yield();
        int ph;
        {
            std::unique_lock<std::mutex> g(mu_);
            cv_.wait(g, [&] { return round_.load() != seen; });
            seen = round_.load();
            if (quit_) return;
            ph = ph_;
        }
        phase(ph);
        arrived_.fetch_add(1);
    }
}

void HostExperts::run(int l, const int32_t* ids, const bool* host, int k, const float* a, float* y) {
    const cpu::NativeFmt& f = fmt_[(size_t) (l - first_)];
    jobs_.clear();
    for (int j = 0; j < k; ++j)
        if (host[j]) jobs_.push_back({&f, blob(l, ids[j]), y + (size_t) j * f.n_embd});
    if (jobs_.empty()) return;
    if (ff_.size() < jobs_.size()) {
        ff_.resize(jobs_.size());
        hq_.resize(jobs_.size());
    }
    for (size_t i = 0; i < jobs_.size(); ++i) {
        ff_[i].resize((size_t) f.n_ff);
        hq_[i].resize(cpu::kNativeHBytes);
    }
    cpu::native_quant_act(f, a, act_.data());
    for (int ph = 0; ph < 2; ++ph) {
        next_ = 0;
        arrived_ = 0;
        {
            std::lock_guard<std::mutex> g(mu_);
            ph_ = ph;
            ++round_;
        }
        cv_.notify_all();
        phase(ph);
        // every worker has finished this phase before the next one starts: none is left behind holding an old task
        while (arrived_.load() < (int) threads_.size()) std::this_thread::yield();
        if (ph == 0)
            for (size_t i = 0; i < jobs_.size(); ++i) cpu::native_quant_h(f, ff_[i].data(), hq_[i].data());
    }
}

}  // namespace basalt::models::ergo
