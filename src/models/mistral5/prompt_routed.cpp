// src/models/mistral5/prompt_routed.cpp - the prompt path's routed read (PromptPath::routed_pays): a layer's choices back to the
// host, the experts with the most rows over the link, the others by the CPU pool.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int PromptPath::routed_stage() {
    static const int n = [] {
        const char* v = std::getenv("BASALT_ROUTED_STAGE");
        return v && *v ? std::clamp(std::atoi(v), 32, 512) : 192;
    }();
    return n;
}

int PromptPath::ahead_most() {
    static const int n = [] {
        const char* v = std::getenv("BASALT_ROUTED_AHEAD");
        return v && *v ? std::max(0, std::atoi(v)) : 176;
    }();
    return n;
}

int PromptPath::stage_of(int off) const { return routed_ ? std::min(off, routed_stage()) : off; }

// The experts off the card are read from RAM by the pool and by the link alike, so all of them must be there (none in the mapped file).
bool PromptPath::routed_fits() const {
    const core::ExpertTier* tier = m_.tier();
    if (!tier || !tier->pool() || !tier->peers().empty()) return false;
    if (mmq_layers() || exl3_layers()) return false;   // anaelith: their products take a pass of their own
    static const bool on = [] { const char* v = std::getenv("BASALT_PROMPT_ROUTED"); return !v || *v != '0'; }();
    if (!on) return false;
    const Geometry& g = m_.geo();
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e)
            if (const core::ExpertTier::Source s = tier->locate(l, e); !s.dev && !s.pinned) return false;
    return true;
}

bool PromptPath::routed_pays(int rows) {
    if (rows == judged_rows_) return judged_;
    judged_rows_ = rows, judged_ = false, judged_pool_ = 0;
    if (rows < 1 || rows > kMaxChunk || copy_ms_ <= 0 || !routed_fits()) return false;
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    if (timed_rows_ > 0) {
        float ms = 0;
        if (cudaEventQuery(pass_ev_[1]) != cudaSuccess || cudaEventElapsedTime(&ms, pass_ev_[0], pass_ev_[1]) != cudaSuccess) {
            cudaGetLastError();
        } else if (ms > 0) {
            const double each = (double) ms / timed_rows_ / g.n_moe;
            pass_ms_ = pass_ms_ > 0 ? std::min(pass_ms_, each) : each;
        }
        timed_rows_ = 0;
    }
    if (card_rows_ <= 0) {   // no routed read yet: what the pool's batches took so far, a job an expert's weights read once
        const bk::cpu::ExpertPool* pool = tier->pool();
        const double ms = pool->ms_multi_gu + pool->ms_multi_down;
        if (pool->multi_bytes <= 0 || ms <= 0) return false;
        job_ms_ = (double) m_.pack().experts[0].blob_bytes * ms / (double) pool->multi_bytes;
    }
    std::vector<uint8_t> off((size_t) g.n_expert);
    double split = 0, copies = 0;
    for (int l = 0; l < g.n_moe; ++l) {
        int n = 0;
        for (int e = 0; e < g.n_expert; ++e) n += off[(size_t) e] = tier->locate(l, e).dev == nullptr;
        const int ahead = l > 0 && card_rows_ > 0 ? std::min({ahead_most(), (int) (card_ms_ / card_rows_ * rows / copy_ms_), std::min(n, routed_stage())}) : 0;
        const RoutedSplit s = choices_.expect(l, off.data(), rows, 2 * std::min(n, routed_stage()) - ahead, bk::cpu::MAXT, copy_ms_, job_ms_, ahead);
        split += std::max(s.copies * copy_ms_, s.pool_units * job_ms_);
        copies += n * copy_ms_;
        judged_pool_ = std::max(judged_pool_, (size_t) s.pool_rows);
    }
    // a few rows cost more each than many: a pass's time bounds the reads longer than the routed ones before
    // anaelith: a pass of a short read is nearly all copies, so its time says nothing of the card's work, and a chat of short prompts
    // alone never took this way: until a routed read is timed, the card's work a row is at most kCardRowMs (an RTX 5090 Laptop: 0.0034)
    constexpr double kCardRowMs = 0.01;
    double card = card_rows_ > 0 ? card_ms_ / card_rows_ : pass_ms_ > 0 ? std::min(pass_ms_, kCardRowMs) : -1;
    if (pass_ms_ > 0 && rows > card_rows_) card = std::min(card, pass_ms_);
    if (card > 0) card *= (double) rows * g.n_moe;
    return judged_ = mistral5::routed_pays(split, card, copies);
}

void PromptPath::routed_close() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    for (void* p : {(void*) ids_h_, (void*) dst_h_, (void*) lat_h_, (void*) cpu_out_, (void*) tab_h_})
        if (p) cudaFreeHost(p);
    if (ids_d_) cudaFree(ids_d_);
    if (own_out_) cudaEventDestroy(own_out_);
    if (next_in_) cudaEventDestroy(next_in_);
    own_out_ = next_in_ = nullptr;
    if (acts_) platform::free_aligned(acts_);
    ids_h_ = dst_h_ = ids_d_ = nullptr;
    lat_h_ = cpu_out_ = nullptr;
    tab_h_ = nullptr;
    acts_ = nullptr;
    cpu_cap_ = 0;
}

// Page-locked room for `rows` of the pool's rows, or the room there was. The card reads the rows before in place, so they are done
// first.
bool PromptPath::pool_room(size_t rows, cudaStream_t st) {
    if (rows <= cpu_cap_) return true;
    float* more = nullptr;
    const size_t cap = std::max(rows * 3 / 2, (size_t) 4096);
    if (cudaHostAlloc((void**) &more, cap * m_.geo().n_latent * 4, cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cudaStreamSynchronize(st);
    if (cpu_out_) cudaFreeHost(cpu_out_);
    cpu_out_ = more;
    cpu_cap_ = cap;
    return true;
}

// Opened once at the widest routed read, so nothing of it moves under a stream. Without room for it the reads stay passes.
bool PromptPath::routed_open(cudaStream_t st) {
    if (acts_ && pool_room(judged_pool_, st)) return true;
    const auto refuse = [&] {
        cudaStreamSynchronize(st);
        routed_close();
        copy_ms_ = 0;   // routed_pays() says no from now on
        judged_ = false;
        basalt::log::warn("basalt mistral5", "prompt path: no page-locked room for routed reads, every read copies all off-card experts in");
        return false;
    };
    if (acts_) return refuse();
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const size_t R = kMaxChunk, P = R * g.n_used;
    act_stride_ = 0;
    for (int l = 0; l < g.n_moe; ++l) act_stride_ = std::max(act_stride_, (tier->fmt(l).act_bytes + 63) & ~(size_t) 63);
    const auto pin = [](void* p, size_t n) { return cudaHostAlloc((void**) p, n, cudaHostAllocMapped) == cudaSuccess; };
    if (!pin(&ids_h_, P * 4) || !pin(&dst_h_, P * 4) || !pin(&lat_h_, R * g.n_latent * 4) ||
        !pin(&tab_h_, (size_t) 2 * g.n_expert * sizeof(void*)) || cudaMalloc((void**) &ids_d_, P * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&own_out_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&next_in_, cudaEventDisableTiming) != cudaSuccess ||
        !(acts_ = (uint8_t*) platform::alloc_aligned(R * act_stride_, 64))) {
        cudaGetLastError();
        return refuse();
    }
    if (!pool_room(judged_pool_, st)) return refuse();
    cnt_.assign((size_t) g.n_expert, 0);
    chosen_.assign((size_t) g.n_expert, 0);
    job_of_.assign((size_t) g.n_expert, -1);
    quant_.assign(R, 0);
    return true;
}

void PromptPath::experts_routed(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes;
    core::ExpertTier* tier = m_.tier();
    const uint64_t slot = m_.stage_slot();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const auto t0 = std::chrono::steady_clock::now();
    cudaMemcpyAsync(ids_h_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(lat_h_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices did not come back");
    if (l == 0) card_ms_ *= 0.5, card_rows_ *= 0.5;   // older reads count half as much as the next
    card_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / g.n_moe;
    card_rows_ += (double) rows / g.n_moe;
    std::fill(chosen_.begin(), chosen_.end(), 0);
    for (int i = 0; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < NE) ++chosen_[(size_t) e];
    choices_.saw(l, chosen_, rows);
    int off = 0;
    for (int e = 0; e < NE; ++e) off += cnt_[(size_t) e] = host[e] ? chosen_[(size_t) e] : 0;
    // the experts sent ahead for this layer are the card's; those no row chose only took a slot
    if (next_layer_ != l && !next_.empty()) {   // a read that stopped on its way left them
        if (cudaStreamSynchronize(copy_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the copies sent ahead failed");
        next_.clear(), next_at_.clear();
    }
    int hits = 0;
    for (const int e : next_)
        if (cnt_[(size_t) e] > 0) cnt_[(size_t) e] = 0, ++hits;
    r_ahead_ += next_.size(), r_hit_ += (uint64_t) hits;
    free_.clear();
    for (int k = 2 * stage_n_; k-- > 0;)
        if (std::find(next_at_.begin(), next_at_.end(), k) == next_at_.end()) free_.push_back(k);
    const int room = (int) free_.size();
    const double busy = hits > 0 ? std::max(0.0, next_until_ - now_ms()) : 0;
    order_.clear();
    for (int e = 0; e < NE; ++e)
        if (cnt_[(size_t) e] > 0) order_.push_back(e);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return cnt_[(size_t) a] > cnt_[(size_t) b]; });
    RoutedSplit split = routed_split(order_, cnt_, room, bk::cpu::MAXT, copy_ms_, job_ms_, busy);
    if (!pool_room((size_t) split.pool_rows, st))   // no room for the pool's rows: the link takes experts until they fit
        while ((size_t) split.pool_rows > cpu_cap_ && split.copies < std::min(room, (int) order_.size())) {
            const int c = cnt_[(size_t) order_[(size_t) split.copies++]];
            split.pool_rows -= c, split.pool_units -= routed_units(c, bk::cpu::MAXT);
        }
    if ((size_t) split.pool_rows > cpu_cap_) throw std::runtime_error("mistral5 prompt: no page-locked room for the pool's rows");
    const int copies = split.copies, left = split.pool_rows;
    units_ = split.pool_units;
    std::copy(up_h_.begin() + (size_t) l * NE, up_h_.begin() + (size_t) (l + 1) * NE, tab_h_);
    std::copy(dn_h_.begin() + (size_t) l * NE, dn_h_.begin() + (size_t) (l + 1) * NE, tab_h_ + NE);
    const size_t down_off = (size_t) ((const uint8_t*) dn_h_[(size_t) l * NE] - (const uint8_t*) up_h_[(size_t) l * NE]);
    for (size_t i = 0; i < next_.size(); ++i) {
        uint8_t* at = staging_ + (size_t) next_at_[i] * slot;
        tab_h_[next_[i]] = at, tab_h_[NE + next_[i]] = at + down_off;
    }
    for (int k = 0; k < copies; ++k) {
        const int e = order_[(size_t) k];
        uint8_t* to = staging_ + (size_t) free_.back() * slot;
        free_.pop_back();
        if (off_pin_[(size_t) l * NE + e]) {
            batch_dst_.push_back(to);
            batch_src_.push_back(host[e]);
            batch_len_.push_back(bytes);
        } else {
            cudaMemcpyAsync(to, host[e], bytes, cudaMemcpyHostToDevice, st);
        }
        tab_h_[e] = to, tab_h_[NE + e] = to + down_off;
        cnt_[(size_t) e] = 0;   // the card's
    }
    flush_copies(cudaMemcpyHostToDevice, st);
    const bool wait_ahead = !next_.empty();   // chosen or not: their slots go to the next layer
    next_until_ = std::max(next_until_, now_ms()) + copies * copy_ms_;
    if (wait_ahead) cudaStreamWaitEvent(st, next_in_, 0);   // before the next ones are recorded on it
    send_ahead(l + 1, rows, st);
    // the pool's share: jobs of up to MAXT rows an expert
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    std::fill(quant_.begin(), quant_.begin() + rows, 0);
    cpu_n_ = 0;
    if (left > 0)
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || cnt_[(size_t) e] == 0) continue;
            int& j = job_of_[(size_t) e];
            if (j < 0 || jobs_[(size_t) j].nt == bk::cpu::MAXT) {
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = host[e];
            }
            bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            const int r = i / g.n_used;
            job.nact[job.nt] = acts_ + (size_t) r * act_stride_;
            job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * LT;
            dst_h_[cpu_n_++] = i;
            quant_[(size_t) r] = 1;
            ids_h_[i] = -1;   // the card leaves the pair out
        }
    if (cpu_n_ > 0) {
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool, rows, LT] {
            const auto t = std::chrono::steady_clock::now();
            for (int r = 0; r < rows; ++r)
                if (quant_[(size_t) r]) bk::cpu::native_quant_act(*f, lat_h_ + (size_t) r * LT, acts_ + (size_t) r * act_stride_);
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        });
        cpu_pending_ = true;
    }
    cudaMemcpyAsync(ids_d_, ids_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) (dn_ptrs_ + (size_t) l * NE), tab_h_ + NE, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, st);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids_d_, rows,
                    (int64_t) rows * g.n_used, out, st, tier->sparse_down(), tier->fmt(l).down_sectors);
    ++r_layers_, r_copies_ += (uint64_t) copies, r_cpu_ += (uint64_t) cpu_n_, r_off_ += (uint64_t) off;
}

// Layer `l`'s likeliest experts over the link behind the copies `st` has in hand, into the slots left free.
void PromptPath::send_ahead(int l, int rows, cudaStream_t st) {
    next_.clear(), next_at_.clear();
    next_layer_ = l;
    const Geometry& g = m_.geo();
    if (l >= g.n_moe || ahead_most() <= 0 || copy_ms_ <= 0) return;
    // what the link carries until that layer's choices are back, and what the layer would copy in anyway: half its share
    const double card = card_rows_ > 0 ? card_ms_ / card_rows_ * rows : 0;
    static const double share = [] { const char* v = std::getenv("BASALT_ROUTED_SHARE"); return v && *v ? std::atof(v) : 1.25; }();
    const int n = std::min({ahead_most(), (int) free_.size(), (int) (share * card / copy_ms_)});
    const uint8_t* const* host = off_host_.data() + (size_t) l * g.n_expert;
    choices_.likely(l, host, n, next_);
    next_.erase(std::remove_if(next_.begin(), next_.end(), [&](int e) { return !off_pin_[(size_t) l * g.n_expert + e]; }), next_.end());
    if (next_.empty()) return;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes, slot = m_.stage_slot();
    cudaEventRecord(own_out_, st);
    cudaStreamWaitEvent(copy_, own_out_, 0);
    for (const int e : next_) {
        next_at_.push_back(free_.back());
        free_.pop_back();
        batch_dst_.push_back(staging_ + (size_t) next_at_.back() * slot);
        batch_src_.push_back(host[e]);
        batch_len_.push_back(bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(next_in_, copy_);
    next_until_ += (double) next_.size() * copy_ms_;
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    const double ms = cpu_fut_.get();
    if (units_ >= 32) job_ms_ = 0.75 * job_ms_ + 0.25 * ms / units_;
    bk::scatter_rows_f32(cpu_out_, out, dst_h_, cpu_n_, m_.geo().n_latent, st);   // both page-locked: the card reads them in place
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
