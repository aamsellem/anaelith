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
    std::vector<const void*> in;
    std::vector<float*> out;
    for (int t; (t = next_.fetch_add(1)) < tasks;) {
        const Job& j = jobs_[(size_t) (t / parts_)];
        const int part = t % parts_;
        const int rows = ph == 0 ? (int) j.f->n_ff : (int) j.f->n_embd;
        const int r0 = (int) ((int64_t) rows * part / parts_), r1 = (int) ((int64_t) rows * (part + 1) / parts_);
        in.resize((size_t) j.ne);
        out.resize((size_t) j.ne);
        for (int x = 0; x < j.ne; ++x) {
            const int en = j.e0 + x;
            if (ph == 0) {
                in[(size_t) x] = act_.data() + (size_t) ent_tok_[(size_t) en] * act_stride_;
                out[(size_t) x] = ff_[(size_t) en].data();
            } else {
                in[(size_t) x] = hq_[(size_t) en].data();
                out[(size_t) x] = ent_y_[(size_t) en];
            }
        }
        if (ph == 0) cpu::native_gu_rows(*j.f, j.blob, in.data(), j.ne, out.data(), r0, r1);
        else cpu::native_down_rows(*j.f, j.blob, in.data(), j.ne, out.data(), r0, r1);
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
    run_rows(l, 1, ids, host, k, a, y);
}

void HostExperts::run_rows(int l, int rows, const int32_t* ids, const bool* host, int k, const float* a, float* y) {
    const cpu::NativeFmt& f = fmt_[(size_t) (l - first_)];
    jobs_.clear();
    ent_tok_.clear();
    ent_y_.clear();
    // the entries grouped by expert, in the order the experts first appear
    std::vector<std::pair<int, int>> order;   // (expert, entry)
    for (int i = 0; i < rows * k; ++i)
        if (host[i]) order.push_back({ids[i], i});
    if (order.empty()) return;
    std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& z) { return x.first < z.first; });
    for (size_t i = 0; i < order.size(); ++i) {
        if (i == 0 || order[i].first != order[i - 1].first)
            jobs_.push_back({&f, blob(l, order[i].first), (int) ent_tok_.size(), 0});
        ++jobs_.back().ne;
        ent_tok_.push_back(order[i].second / k);
        ent_y_.push_back(y + (size_t) order[i].second * f.n_embd);
    }
    const size_t ents = ent_tok_.size();
    if (ff_.size() < ents) {
        ff_.resize(ents);
        hq_.resize(ents);
    }
    for (size_t i = 0; i < ents; ++i) {
        ff_[i].resize((size_t) f.n_ff);
        hq_[i].resize(cpu::kNativeHBytes);
    }
    act_stride_ = (f.act_bytes + 63) / 64 * 64;
    if (act_.size() < (size_t) rows * act_stride_) act_.resize((size_t) rows * act_stride_);
    std::vector<bool> used((size_t) rows, false);
    for (size_t i = 0; i < ents; ++i) used[(size_t) ent_tok_[i]] = true;
    for (int t = 0; t < rows; ++t)
        if (used[(size_t) t]) cpu::native_quant_act(f, a + (size_t) t * f.n_embd, act_.data() + (size_t) t * act_stride_);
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
            for (size_t i = 0; i < ents; ++i) cpu::native_quant_h(f, ff_[i].data(), hq_[i].data());
    }
}

}  // namespace basalt::models::ergo
