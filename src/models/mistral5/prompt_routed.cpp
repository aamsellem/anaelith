// src/models/mistral5/prompt_routed.cpp - the prompt path's routed read (PromptPath::routed_pays): a layer's choices back to the
// host, the experts with the most rows over the link, the others by the CPU pool.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

// The pool's rows to their activation codes, a block of rows a job.
struct QuantRows {
    static constexpr int kBlock = 64;
    const bk::cpu::NativeFmt* f;
    const float* x;
    uint8_t* to;
    size_t stride;
    const char* wanted;
    int rows, width;
    void block(int b) const {
        for (int r = b * kBlock, end = std::min(rows, r + kBlock); r < end; ++r)
            if (wanted[r]) bk::cpu::native_quant_act(*f, x + (size_t) r * width, to + (size_t) r * stride);
    }
    int blocks() const { return (rows + kBlock - 1) / kBlock; }
};

void quant_rows(bk::cpu::ExpertPool& pool, QuantRows q) {
    if (q.blocks() > 2) {
        pool.idle_start([](void* c, int b, int, const std::atomic<bool>&) { static_cast<const QuantRows*>(c)->block(b); }, &q, q.blocks());
        if (pool.idle_finish(&q)) return;
    }
    for (int b = 0; b < q.blocks(); ++b) q.block(b);
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int PromptPath::routed_stage(int rows) const {
    static const int n = [] {
        const char* v = std::getenv("BASALT_ROUTED_STAGE");
        return v && *v ? std::clamp(std::atoi(v), 32, 512) : 0;
    }();
    if (n > 0) return n;
    return exl3_layers() ? std::clamp(112 + rows / 16, 112, 224) : std::clamp(44 + rows / 48, 48, 192);   // EXL3: most rows' experts are off the card
}

int PromptPath::ahead_most() {
    static const int n = [] {
        const char* v = std::getenv("BASALT_ROUTED_AHEAD");
        return v && *v ? std::max(0, std::atoi(v)) : 176;
    }();
    return n;
}

int PromptPath::stage_of(int off) const { return routed_ ? std::min(off, routed_stage(rows_)) : ring_ ? std::min(off, ring_most() / 2) : off; }

// The experts off the card are read from RAM by the pool and by the link alike, so all of them must be there (none in the mapped file).
bool PromptPath::routed_fits() const {
    const core::ExpertTier* tier = m_.tier();
    if (!tier || !tier->pool() || !tier->peers().empty()) return false;
    if (mmq_layers()) return false;   // anaelith: their products take a pass of their own
    const bool filed = exl3_layers() && tier->file_fd() >= 0;   // streamed: the pack's own experts are read when chosen
    static const bool on = [] { const char* v = std::getenv("BASALT_PROMPT_ROUTED"); return !v || *v != '0'; }();
    if (!on) return false;
    const Geometry& g = m_.geo();
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e)
            if (const core::ExpertTier::Source s = tier->locate(l, e); !s.dev && !s.pinned && !(filed && tier->file_offset(l, e) >= 0)) return false;
    return true;
}

bool PromptPath::routed_pays(int rows) {
    if (rows == judged_rows_) return judged_;
    judged_rows_ = rows, judged_ = false, judged_pool_ = 0;
    if (rows < 1 || rows > routed_most() || copy_ms_ <= 0 || !routed_fits()) return false;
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
        const bool none = pool->multi_bytes <= 0 || ms <= 0;
        if (none && !exl3_layers()) return false;
        job_ms_ = (double) m_.pack().experts[0].blob_bytes * (none ? 5e-8 : ms / (double) pool->multi_bytes);   // (20 GB/s: EXL3 on 23 cores)
    }
    std::vector<uint8_t> off((size_t) g.n_expert);
    double split = 0, copies = 0;
    const int room_rows = began_ ? rows_ : (rows + kMinChunk - 1) / kMinChunk * kMinChunk;   // the staging is sized to the buffers' rows
    for (int l = 0; l < g.n_moe; ++l) {
        int n = 0;
        for (int e = 0; e < g.n_expert; ++e) n += off[(size_t) e] = tier->locate(l, e).dev == nullptr;
        const int ahead = l > 0 && card_rows_ > 0 ? std::min({ahead_most(), (int) (card_ms_ / card_rows_ * rows / copy_ms_), std::min(n, routed_stage(room_rows))}) : 0;
        const RoutedSplit s = choices_.expect(l, off.data(), rows, 2 * std::min(n, routed_stage(room_rows)) - ahead, bk::cpu::MAXT, copy_ms_, job_ms_, ahead);
        split += std::max(s.copies * copy_ms_, s.pool_units * job_ms_);
        copies += n * copy_ms_;
        judged_pool_ = std::max(judged_pool_, (size_t) s.pool_rows);
    }
    // streamed, the card works beside the link and the pool; a pass brings every expert, those the tier gives up for its room too
    if (exl3_layers()) return judged_ = split < copies;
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
    for (cudaEvent_t* e : {&asked_, &there_, &own_in_}) {
        if (*e) cudaEventDestroy(*e);
        *e = nullptr;
    }
    for (cudaEvent_t e : come_) cudaEventDestroy(e);
    come_.clear();
    if (drive_) cudaStreamDestroy(drive_);
    drive_ = nullptr;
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
    const size_t R = (size_t) routed_most(), P = R * g.n_used;
    const bool floats = exl3_layers();   // the pool reads lat_h_ itself
    act_stride_ = 0;
    for (int l = 0; l < g.n_moe; ++l) act_stride_ = std::max(act_stride_, (tier->fmt(l).act_bytes + 63) & ~(size_t) 63);
    const auto pin = [](void* p, size_t n) { return cudaHostAlloc((void**) p, n, cudaHostAllocMapped) == cudaSuccess; };
    if (!pin(&ids_h_, 3 * P * 4) || !pin(&dst_h_, P * 4) || !pin(&lat_h_, R * g.n_latent * 4) ||
        !pin(&tab_h_, (size_t) 2 * g.n_expert * sizeof(void*)) || cudaMalloc((void**) &ids_d_, 2 * P * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&asked_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&own_in_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&there_, cudaEventDisableTiming) != cudaSuccess ||
        !(acts_ = (uint8_t*) platform::alloc_aligned(floats ? 64 : R * act_stride_, 64))) {
        cudaGetLastError();
        return refuse();
    }
    if (floats) {
        come_.assign((size_t) (g.n_expert + kEx3Batch - 1) / kEx3Batch, nullptr);
        for (cudaEvent_t& e : come_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return cudaGetLastError(), refuse();
        if (cudaStreamCreateWithFlags(&drive_, cudaStreamNonBlocking) != cudaSuccess) return cudaGetLastError(), refuse();
        line_at_.assign((size_t) g.n_expert, nullptr);
        filed_.assign((size_t) g.n_expert, nullptr);
    }
    if (!pool_room(judged_pool_, st)) return refuse();
    cnt_.assign((size_t) g.n_expert, 0);
    chosen_.assign((size_t) g.n_expert, 0);
    job_of_.assign((size_t) g.n_expert, -1);
    at_.assign((size_t) g.n_expert + 1, 0);
    quant_.assign(R, 0);
    return true;
}

// A layer's choices and latent rows on their way to the host.
void PromptPath::ask(const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (beside() && exl3_layers()) exl3_rows(lat, rows, st);
    else if (beside()) mx::quantize_tokens(lat, rows, g.n_latent, g.n_latent, route_act_, st);
    cudaMemcpyAsync(ids_h_, ids, (size_t) rows * g.n_used * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(lat_h_, lat, (size_t) rows * g.n_latent * 4, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(asked_, st);
}

void PromptPath::experts_routed(int l, int rows, float* out, cudaStream_t st) {
    if (exl3_layers()) return experts_streamed(l, rows, out, st);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes;
    core::ExpertTier* tier = m_.tier();
    const uint64_t slot = m_.stage_slot();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaEventSynchronize(asked_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices did not come back");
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
    // each chosen expert's place: 0 on the card by now, 1 behind this layer's own copies, 2 the pool's
    std::fill(at_.begin(), at_.end(), 0);
    for (size_t k = 0; k < order_.size(); ++k) at_[(size_t) order_[k]] = (int) k < copies ? 1 : 2;
    for (int k = 0; k < copies; ++k) {
        const int e = order_[(size_t) k];
        uint8_t* to = staging_ + (size_t) free_.back() * slot;
        free_.pop_back();
        if (off_pin_[(size_t) l * NE + e]) {
            batch_dst_.push_back(to);
            batch_src_.push_back(host[e]);
            batch_len_.push_back(bytes);
        } else {
            own_loose_.push_back({to, host[e]});
        }
        tab_h_[e] = to, tab_h_[NE + e] = to + down_off;
    }
    // Beside the mixer the pairs whose experts are there already go before the copies: two runs of the products, each with the ids of its
    // own pairs. The pairs and the layer's tables go up before the copies the link is about to take, which would hold them up.
    const bool two = beside() && copies > 0;
    const size_t P = (size_t) routed_most() * g.n_used;
    int32_t *first_h = ids_h_ + P, *last_h = ids_h_ + 2 * P, *first_d = ids_d_, *last_d = ids_d_ + P;
    for (int i = 0; i < n; ++i) {
        const int e = ids_h_[i], at = e >= 0 && e < NE ? at_[(size_t) e] : 2;
        first_h[i] = at == 0 || (!two && at == 1) ? e : -1;
        last_h[i] = at == 1 ? e : -1;
    }
    const auto up = [&](void* to, const void* from, size_t len) { cudaMemcpyAsync(to, from, len, cudaMemcpyHostToDevice, copy_); };
    up(first_d, first_h, (size_t) n * 4);
    if (two) up(last_d, last_h, (size_t) n * 4);
    up((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*));
    up((void*) (dn_ptrs_ + (size_t) l * NE), tab_h_ + NE, (size_t) NE * sizeof(void*));
    if (two) {
        cudaEventRecord(there_, copy_);   // the copies sent ahead for this layer went before
        cudaStreamWaitEvent(st, there_, 0);
    }
    const auto products = [&](const int32_t* pairs) {
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, pairs, rows,
                        (int64_t) rows * g.n_used, out, st, tier->sparse_down(), tier->fmt(l).down_sectors);
    };
    for (const auto& [to, from] : own_loose_) up(to, from, bytes);
    own_loose_.clear();
    flush_copies(cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(own_in_, copy_);
    next_until_ = std::max(next_until_, now_ms()) + copies * copy_ms_;
    send_ahead(l + 1, rows);
    // the pool's share: jobs of up to MAXT rows an expert
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    std::fill(quant_.begin(), quant_.begin() + rows, 0);
    cpu_n_ = 0;
    if (left > 0)
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || at_[(size_t) e] != 2) continue;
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
        }
    if (cpu_n_ > 0) {
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool, rows, LT] {
            const auto t = std::chrono::steady_clock::now();
            quant_rows(*pool, {f, lat_h_, acts_, act_stride_, quant_.data(), rows, LT});
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        });
        cpu_pending_ = true;
    }
    if (two) products(first_d);
    cudaStreamWaitEvent(st, own_in_, 0);
    products(two ? last_d : first_d);
    ++r_layers_, r_copies_ += (uint64_t) copies, r_cpu_ += (uint64_t) cpu_n_, r_off_ += (uint64_t) off;
}

// An EXL3 layer: its experts in line - those on the card, the link's, the drive's - and the line computed a batch at a time as it comes.
void PromptPath::experts_streamed(int l, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes, slot = m_.stage_slot();
    core::ExpertTier* tier = m_.tier();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const int64_t* filed = off_file_.data() + (size_t) l * NE;
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaEventSynchronize(asked_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices did not come back");
    if (l == 0) card_ms_ *= 0.5, card_rows_ *= 0.5;   // older reads count half as much as the next
    card_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / g.n_moe;
    card_rows_ += (double) rows / g.n_moe;
    std::fill(chosen_.begin(), chosen_.end(), 0);
    for (int i = 0; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < NE) ++chosen_[(size_t) e];
    choices_.saw(l, chosen_, rows);
    if (next_layer_ != l && (!next_.empty() || !next_file_.empty())) {   // a read that stopped on its way left them
        if (cudaStreamSynchronize(copy_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the copies sent ahead failed");
        next_.clear(), next_at_.clear(), next_file_.clear();
    }
    int off = 0;
    line_.clear();
    const auto join = [&](int e, const uint8_t* at) {
        line_at_[line_.size()] = at;
        line_.push_back(e);
        cnt_[(size_t) e] = 0;
    };
    for (int e = 0; e < NE; ++e) {
        off += cnt_[(size_t) e] = host[e] ? chosen_[(size_t) e] : 0;
        if (!host[e] && chosen_[(size_t) e] > 0) join(e, (const uint8_t*) up_h_[(size_t) l * NE + e]);
    }
    int hits = 0;
    for (size_t i = 0; i < next_.size(); ++i)
        if (cnt_[(size_t) next_[i]] > 0) join(next_[i], staging_ + (size_t) next_at_[i] * slot), ++hits;
    r_ahead_ += next_.size(), r_hit_ += (uint64_t) hits;
    const int there = (int) line_.size();
    // the drive's: read ahead for this layer or from now on, as many as the ring takes (the pool faults any other in)
    own_file_.clear();
    for (const Filed& f : next_file_)
        if (cnt_[(size_t) f.e] > 0) own_file_.push_back(f), cnt_[(size_t) f.e] = 0;
    next_file_.clear();
    if (ahead_.running())
        for (int e = 0; e < NE; ++e)
            if (cnt_[(size_t) e] > 0 && filed[e] >= 0 && ahead_.waiting() < (size_t) core::AheadReads::most_queued())
                own_file_.push_back({e, ahead_.queue({(uint64_t) filed[e], bytes})}), cnt_[(size_t) e] = 0;
    r_file_ += own_file_.size();
    free_.clear();
    for (int k = 2 * stage_n_; k-- > 0;)
        if (std::find(next_at_.begin(), next_at_.end(), k) == next_at_.end()) free_.push_back(k);
    while (own_file_.size() > free_.size()) cnt_[(size_t) own_file_.back().e] = chosen_[(size_t) own_file_.back().e], own_file_.pop_back();
    order_.clear();
    for (int e = 0; e < NE; ++e)
        if (cnt_[(size_t) e] > 0) order_.push_back(e);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return cnt_[(size_t) a] > cnt_[(size_t) b]; });
    const int room = (int) (free_.size() - own_file_.size());
    RoutedSplit split = routed_split(order_, cnt_, room, bk::cpu::MAXT, copy_ms_, job_ms_, std::max(0.0, next_until_ - now_ms()));
    if (!pool_room((size_t) split.pool_rows, st))   // no room for the pool's rows: the link takes experts until they fit
        while ((size_t) split.pool_rows > cpu_cap_ && split.copies < std::min(room, (int) order_.size())) {
            const int c = cnt_[(size_t) order_[(size_t) split.copies++]];
            split.pool_rows -= c, split.pool_units -= routed_units(c, bk::cpu::MAXT);
        }
    if ((size_t) split.pool_rows > cpu_cap_) throw std::runtime_error("mistral5 prompt: no page-locked room for the pool's rows");
    units_ = split.pool_units;
    const auto place = [&] {
        uint8_t* to = staging_ + (size_t) free_.back() * slot;
        free_.pop_back();
        return to;
    };
    for (int k = 0; k < split.copies; ++k) join(order_[(size_t) k], place());
    const int linked = (int) line_.size();
    for (const Filed& f : own_file_) join(f.e, place());
    const int all = (int) line_.size(), batches = (all + kEx3Batch - 1) / kEx3Batch;
    // the pairs by their expert's place in line, and the line's addresses: before the copies, which would hold them up
    std::fill(at_.begin(), at_.end(), -1);
    for (int v = 0; v < all; ++v) at_[(size_t) line_[(size_t) v]] = v, tab_h_[v] = line_at_[(size_t) v];
    for (int v = all; v < NE; ++v) tab_h_[v] = staging_;   // no pair reads them
    int32_t* const pairs = ids_h_ + (size_t) routed_most() * g.n_used;
    for (int i = 0; i < n; ++i) {
        const int e = ids_h_[i];
        pairs[i] = e >= 0 && e < NE ? at_[(size_t) e] : -1;
    }
    cudaMemcpyAsync(ids_d_, pairs, (size_t) n * 4, cudaMemcpyHostToDevice, copy_);
    cudaMemcpyAsync((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(there_, copy_);   // the copies sent ahead for this layer went before
    // the link's, an event behind each batch that waits for nothing else
    const int first = there / kEx3Batch, full = linked == all ? batches : linked / kEx3Batch;   // batches [0, full) need no read of the drive
    for (int b = first; b * kEx3Batch < linked; ++b) {
        for (int v = std::max(there, b * kEx3Batch); v < std::min(linked, (b + 1) * kEx3Batch); ++v) {
            const int e = line_[(size_t) v];
            if (off_pin_[(size_t) l * NE + e]) {
                batch_dst_.push_back((void*) line_at_[(size_t) v]);
                batch_src_.push_back(host[e]);
                batch_len_.push_back(bytes);
            } else {
                cudaMemcpyAsync((void*) line_at_[(size_t) v], host[e], bytes, cudaMemcpyHostToDevice, copy_);
            }
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(come_[(size_t) b], copy_);
    }
    next_until_ = std::max(next_until_, now_ms()) + split.copies * copy_ms_;
    // the pool's share: jobs of up to MAXT rows an expert
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    cpu_n_ = 0;
    if (split.pool_rows > 0)
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || at_[(size_t) e] >= 0) continue;
            int& j = job_of_[(size_t) e];
            if (j < 0 || jobs_[(size_t) j].nt == bk::cpu::MAXT) {
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = host[e];
            }
            bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            job.nact[job.nt] = lat_h_ + (size_t) (i / g.n_used) * LT;
            job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * LT;
            dst_h_[cpu_n_++] = i;
        }
    if (cpu_n_ > 0) {
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool] {
            const auto t = std::chrono::steady_clock::now();
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        });
        cpu_pending_ = true;
    }
    // the card's: the line sorted, then its batches
    cudaStreamWaitEvent(st, there_, 0);
    bk::moe_sort(ids_d_, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    const auto run = [&](int b) {
        if (b * kEx3Batch < linked && (b + 1) * kEx3Batch > there && linked > there) cudaStreamWaitEvent(st, come_[(size_t) b], 0);
        exl3_batch(l, b * kEx3Batch, std::min(kEx3Batch, all - b * kEx3Batch), rows, out, st);
    };
    for (int b = 0; b < full; ++b) run(b);
    send_ahead(l + 1, rows);
    for (int b = full, v = linked; b < batches; ++b) {
        for (; v < std::min(all, (b + 1) * kEx3Batch); ++v) {
            const uint8_t* from = ahead_.take(own_file_[(size_t) (v - linked)].read);
            if (!from || cudaMemcpyAsync((void*) line_at_[(size_t) v], from, bytes, cudaMemcpyHostToDevice, drive_) != cudaSuccess || !ahead_.release_after(drive_))
                throw std::runtime_error("mistral5 prompt: an expert could not be read from the pack");
        }
        cudaEventRecord(own_in_, drive_);
        cudaStreamWaitEvent(st, own_in_, 0);
        run(b);
    }
    ++r_layers_, r_copies_ += (uint64_t) split.copies, r_cpu_ += (uint64_t) cpu_n_, r_off_ += (uint64_t) off;
}

void PromptPath::warm(int rows) {
    if (!began_ || !routed_ || !exl3_layers() || next_layer_ >= 0) return;
    free_.clear();
    for (int k = 2 * stage_n_; k-- > 0;) free_.push_back(k);
    next_until_ = now_ms();
    send_ahead(0, rows, true);
}

// Layer `l`'s likeliest experts over the link behind the copies in hand, into the slots left free. `idle`: nothing else needs the link for
// longer than they take.
void PromptPath::send_ahead(int l, int rows, bool idle) {
    next_.clear(), next_at_.clear(), next_file_.clear();
    next_layer_ = l;
    const Geometry& g = m_.geo();
    if (l >= g.n_moe || ahead_most() <= 0 || copy_ms_ <= 0) return;
    // what the link carries until that layer's choices are back, and what the layer would copy in anyway: half its share
    const double card = card_rows_ > 0 ? card_ms_ / card_rows_ * rows : 0;
    static const double share = [] { const char* v = std::getenv("BASALT_ROUTED_SHARE"); return v && *v ? std::atof(v) : 1.25; }();
    const int n = idle ? std::min(stage_n_, (int) free_.size()) : std::min({ahead_most(), (int) free_.size(), (int) (share * card / copy_ms_)});
    const uint8_t* const* host = off_host_.data() + (size_t) l * g.n_expert;
    if (exl3_layers() && ahead_.running()) {   // the drive reads the likely ones that only the pack holds; they take their places once chosen
        for (int e = 0; e < g.n_expert; ++e) filed_[(size_t) e] = off_file_[(size_t) l * g.n_expert + e] >= 0 ? host[e] : nullptr;
        choices_.likely(l, filed_.data(), core::AheadReads::most_queued() / 2, next_);
        for (const int e : next_)
            if (choices_.expected(l, e, rows) >= 1.0 && ahead_.waiting() < (size_t) core::AheadReads::most_queued())
                next_file_.push_back({e, ahead_.queue({(uint64_t) off_file_[(size_t) l * g.n_expert + e], m_.pack().experts[(size_t) l].blob_bytes})});
        r_file_ahead_ += next_file_.size();
    }
    choices_.likely(l, host, n, next_);
    next_.erase(std::remove_if(next_.begin(), next_.end(), [&](int e) { return !off_pin_[(size_t) l * g.n_expert + e]; }), next_.end());
    if (next_.empty()) return;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes, slot = m_.stage_slot();
    for (const int e : next_) {
        next_at_.push_back(free_.back());
        free_.pop_back();
        batch_dst_.push_back(staging_ + (size_t) next_at_.back() * slot);
        batch_src_.push_back(host[e]);
        batch_len_.push_back(bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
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
