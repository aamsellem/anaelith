// src/models/mistral5/prompt_routed.cpp - the prompt path's routed read (PromptPath::routed_pays): a layer's choices back to the
// host, the experts with the most rows over the link, the others by the CPU pool.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/queued_copy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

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

int PromptPath::stage_of(int off) const {
    return routed_ ? std::min(off, routed_stage(rows_)) : ring_ ? std::min(off, ring_most() / 2) : off;
}

// What the driver still backs for the routed reads' pins, where it tells. Host K/V is page-locked as conversations grow, so its cells come first.
bool PromptPath::routed_pins_left(uint64_t& left) const {
    const bool told = core::host_pin_left(left);
    left -= std::min(left, m_.kv_host_bytes());
    return told;
}

// Whether the experts left the RAM for the routed reads' room (the dry run counts it by the same rule), and the link such a read splits
// its experts by. A card that shares the host's memory opens none: its KV and buffers grow in what the experts leave.
void PromptPath::routed_measure() {
    const Geometry& g = m_.geo();
    if (!m_.tier()) return;
    if (const char* why = m_.tier()->all_on_main() ? "the start holds every expert on the card" : routed_unfit()) {
        basalt::log::info("basalt mistral5", "prompt path: no routed reads (%s), every read copies all off-card experts in", why);
        return;
    }
    all_locked_ = true;
    if (!exl3_layers()) {   // (EXL3 experts fill the RAM themselves: their reads open the room they need with the first one)
        const RoutedRoom room = routed_room(g.n_expert, g.n_used, g.n_latent);
        const uint64_t ram = m_.tier_ram_room(), taken = m_.tier()->ram_bytes();
        if (!routed_room_opens(ram, taken, room)) {
            basalt::log::info("basalt mistral5",
                              "prompt path: routed reads need %llu MiB of RAM and the experts leave %llu, every read copies all off-card experts in",
                              (unsigned long long) ((room.pinned() + room.pageable + (1 << 20) - 1) >> 20),
                              (unsigned long long) ((ram > taken ? ram - taken : 0) >> 20));
            return;
        }
        for (int l = 0; l < g.n_moe; ++l)
            for (int e = 0; e < g.n_expert && all_locked_; ++e) all_locked_ = m_.tier()->locate(l, e).dev || m_.tier()->pinned_blob(l, e);
        const uint64_t need = routed_pin_need(room, core::kLinkProbeBytes);
        uint64_t left = 0;
        const bool told = routed_pins_left(left);
        if (!routed_room_backed(all_locked_, told, left, need)) {
            if (told)
                basalt::log::info("basalt mistral5",
                                  "prompt path: no routed reads (they page-lock %llu MiB, %llu MiB are left for that), every read copies all off-card experts in",
                                  (unsigned long long) (need >> 20), (unsigned long long) (left >> 20));
            else
                basalt::log::info("basalt mistral5", "prompt path: no routed reads (the driver did not page-lock every layer and does not tell what it "
                                  "still backs), every read copies all off-card experts in");
            return;
        }
    }
    const double gbps = core::probe_h2d_gbps();
    if (gbps > 0 && cudaEventCreate(&pass_ev_[0]) == cudaSuccess && cudaEventCreate(&pass_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&link_ev_[0]) == cudaSuccess && cudaEventCreate(&link_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&pass_link_ev_[0]) == cudaSuccess && cudaEventCreate(&pass_link_ev_[1]) == cudaSuccess) {
        copy_ms_.probed((double) m_.pack().experts[0].blob_bytes / (gbps * 1e6), all_locked_ || exl3_layers() ? 0 : held_copy_ms());
        pass_copy_ms_ = copy_ms_.locked;
        choices_.open(g.n_moe, g.n_expert, g.n_used);
    } else {
        cudaGetLastError();
        copy_ms_.probed(-1, 0);
        basalt::log::warn("basalt mistral5", "prompt path: the link was not measured, every read copies all off-card experts in");
    }
}

// The link's time an expert from a layer the driver did not page-lock, by the host's clock, which such a copy holds; 0 when it cannot be taken.
double PromptPath::held_copy_ms() const {
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const size_t bytes = m_.pack().experts[0].blob_bytes;
    constexpr size_t kRounds = 3, kCopies = 16;
    std::vector<const uint8_t*> from;
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert && from.size() < kRounds * kCopies; ++e)
            if (!tier->locate(l, e).dev && !tier->pinned_blob(l, e)) from.push_back(tier->ram_blob(l, e));
    void* to = nullptr;
    bool ok = !from.empty() && cudaMalloc(&to, bytes) == cudaSuccess;
    double best = 0;
    // other experts every round, as the CPU's cache keeps the last ones; a disturbed round only takes longer
    for (size_t at = 0; at < from.size() && ok; at += kCopies) {
        const size_t n = std::min(kCopies, from.size() - at);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = at; i < at + n; ++i) ok = ok && cudaMemcpy(to, from[i], bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (double) n;
        if (ok && (best == 0 || ms < best)) best = ms;
    }
    if (to) cudaFree(to);
    if (!ok) cudaGetLastError();
    return ok ? best : 0;
}

bool PromptPath::start_routed(std::string& err) {
    if (copy_ms_.locked == 0 || exl3_layers()) return true;   // no room, nothing was pinned for them
    const bool probed = copy_ms_.locked > 0;   // else its pins may already have been the ones past what the driver backs: on to the check
    const RoutedRoom room = routed_room(m_.geo().n_expert, m_.geo().n_used, m_.geo().n_latent);
    uint64_t left = 0;   // what the driver still backs, where it tells: a room the start can do without does not go past it
    const bool told = routed_pins_left(left), backed = routed_room_backed(all_locked_, told, left, room.pinned());
    if (probed && backed && routed_open(nullptr)) {
        basalt::log::info("basalt mistral5", "prompt path: routed reads hold %llu MiB of the %llu MiB of RAM the experts left",
                          (unsigned long long) ((room.pinned() + room.pageable) >> 20),
                          (unsigned long long) ((m_.tier_ram_room() - m_.tier()->ram_bytes()) >> 20));
    } else if (probed) {
        cudaGetLastError();
        routed_close();
        basalt::log::warn("basalt mistral5", "prompt path: no page-locked room for routed reads, every read copies all off-card experts in");
        if (!backed) return true;   // nothing was pinned for it
    }
    // as after the tier's pins: past what the driver backs the card stops answering for good, so the start ends here, not a request
    std::string dead;
    if (core::devices_allocate({-1}, dead)) return true;
    if (acts_) {   // the room goes back first, reads do without it
        routed_close();
        if (core::devices_allocate({-1}, dead)) {
            basalt::log::warn("basalt mistral5", "prompt path: the card could not allocate beside the routed reads' room, every read copies all off-card experts in");
            return true;
        }
    }
    err = "the device cannot allocate after pinning the routed reads' room (" + dead + "); pin less with a smaller --resident-budget-gib";
    return false;
}

// The experts off the card are read from RAM by the pool and by the link alike, so all of them must be there (none in the mapped file);
// a layer the driver did not page-lock is one too (experts_routed). The split follows measured times and with it which experts the CPU
// rounds, so a start whose text has to repeat reads in passes. A streamed read (EXL3) takes the experts only the pack holds from it as
// they are chosen.
const char* PromptPath::routed_unfit() const {
    const core::ExpertTier* tier = m_.tier();
    if (core::current_device_unified_memory()) return "the card shares the host's memory";
    if (!tier || !tier->pool()) return "no CPU pool";
    if (!tier->peers().empty()) return "a second card holds experts";
    if (mmq_layers()) return "experts in a GGUF's types take a pass of their own";
    static const bool on = [] { const char* v = std::getenv("BASALT_PROMPT_ROUTED"); return !v || *v != '0'; }();
    if (!on) return "BASALT_PROMPT_ROUTED=0";
    const bool filed = exl3_layers() && tier->file_fd() >= 0;
    if (tier->visit_reads() && !filed) return "decode windows read experts from the file";   // they move the RAM copies
    if (m_.flags().reproducible || m_.flags().diag_tier_frozen) return "the text has to repeat";
    if (m_.vram_loan()) return "the prompt's buffers are lent out";   // the staging is one layer's then, a routed read copies into two
    const Geometry& g = m_.geo();
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e)
            if (!tier->locate(l, e).dev && !tier->ram_blob(l, e) && !(filed && tier->file_offset(l, e) >= 0)) return "not every expert off the card is in RAM";
    return nullptr;
}

bool PromptPath::routed_pays(int rows) {
    if (rows == judged_rows_) return judged_;
    judged_rows_ = rows, judged_ = false, judged_pool_ = 0;
    const bool streamed = exl3_layers();
    if (rows < 1 || rows > routed_most() || copy_ms_.locked <= 0 || (!acts_ && !streamed) || !routed_fits()) return false;   // acts_: the room is open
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
    if (pass_link_timed_ > 0) {
        float ms = 0;
        if (cudaEventQuery(pass_link_ev_[1]) != cudaSuccess || cudaEventElapsedTime(&ms, pass_link_ev_[0], pass_link_ev_[1]) != cudaSuccess)
            cudaGetLastError();
        else if (ms > 0)
            pass_copy_ms_ = routed_retimed(pass_copy_ms_, ms, pass_link_timed_), pass_staged_ = pass_link_timed_;
        pass_link_timed_ = 0;
    }
    if (card_rows_ <= 0) {   // no routed read yet: what the pool's batches took so far, a job an expert's weights read once
        const bk::cpu::ExpertPool* pool = tier->pool();
        const double ms = pool->ms_multi_gu + pool->ms_multi_down;
        const bool none = pool->multi_bytes <= 0 || ms <= 0;
        if (none && !streamed) return false;
        job_ms_ = (double) m_.pack().experts[0].blob_bytes * (none ? 5e-8 : ms / (double) pool->multi_bytes);   // (20 GB/s: EXL3 on 23 cores)
    }
    std::vector<uint8_t> off((size_t) g.n_expert);
    double split = 0, copies = 0;
    const int room_rows = began_ ? rows_ : (rows + kMinChunk - 1) / kMinChunk * kMinChunk;   // the staging is sized to the buffers' rows
    for (int l = 0; l < g.n_moe; ++l) {
        int n = 0;
        bool locked = true;   // the driver page-locks whole layers
        for (int e = 0; e < g.n_expert; ++e)
            if ((off[(size_t) e] = tier->locate(l, e).dev == nullptr)) ++n, locked = tier->pinned_blob(l, e) != nullptr;
        const double copy_ms = copy_ms_.of(locked || streamed);
        const int half = std::min(n, routed_stage(room_rows));
        const int ahead = l > 0 && card_rows_ > 0 && (locked || streamed) ? std::min({ahead_most(), (int) (card_ms_ / card_rows_ * rows / copy_ms), half}) : 0;
        const RoutedSplit s = choices_.expect(l, off.data(), rows, 2 * half - ahead, bk::cpu::MAXT, copy_ms, job_ms_, ahead);
        split += streamed ? std::max(s.copies * copy_ms, s.pool_units * job_ms_) : routed_layer_ms(s, copy_ms, job_ms_);
        copies += pass_layer_ms(n, pass_staged_, locked ? pass_copy_ms_ : 0, copy_ms);
        judged_pool_ = std::max(judged_pool_, (size_t) s.pool_rows);
    }
    // streamed, the card works beside the link and the pool; a pass brings every expert, those the tier gives up for its room too
    if (streamed) return judged_ = split < copies;
    // a few rows cost more each than many: a pass's time bounds the reads longer than the routed ones before
    // anaelith: a pass of a short read is nearly all copies, so its time says nothing of the card's work, and a chat of short prompts
    // alone never took this way: until a routed read is timed, the card's work a row is at most kCardRowMs (an RTX 5090 Laptop: 0.0034)
    constexpr double kCardRowMs = 0.01;
    double card = card_rows_ > 0 ? card_ms_ / card_rows_ : pass_ms_ > 0 ? std::min(pass_ms_, kCardRowMs) : -1;
    if (pass_ms_ > 0 && rows > card_rows_) card = std::min(card, pass_ms_);
    if (card > 0) card *= (double) rows * g.n_moe;
    judged_ = mistral5::routed_pays(split, card, copies);
    // Only routed reads measure the pool and the card's part. One that another load held up would keep every later read out, so what
    // they measured fades a little with each read they refuse, and one is tried again.
    if (!judged_ && card_rows_ > 0) job_ms_ *= 0.99, card_ms_ *= 0.99;
    return judged_;
}

// The experts' tables as begin() wrote them, to the card.
bool PromptPath::write_tables(cudaStream_t st) {
    return cudaMemcpyAsync((void*) up_ptrs_, up_h_.data(), up_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaMemcpyAsync((void*) dn_ptrs_, dn_h_.data(), dn_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    std::vector<void*> dst;   // off the lists first: a refused copy throws, and nothing of them may come with a later read
    decltype(batch_src_) src;
    decltype(batch_len_) len;
    dst.swap(batch_dst_), src.swap(batch_src_), len.swap(batch_len_);
    if (ok && core::memcpy_batch_async(dst, src, len, st)) return;
    ok = false;
    for (size_t i = 0; i < dst.size(); ++i) queue_copy(dst[i], src[i], len[i], kind, st, "an expert's weights");
}

// Open buffers wide enough for the read serve it both ways, but for a staging opened for a routed read alone; a pass when it was asked for as
// many chunks (it may hold fewer, for want of room), or inside an external loan or through a ring, where every pass is one chunk. False: begin() opens anew.
bool PromptPath::take_open(cudaStream_t st, int rows, bool routed_only) {
    const bool pass = !staging_ || (!small_ && (boundary_ >= 0 || ring_ || pass_serves(rows, rows_, pass_cap(), asked_, ride_, rode_)));
    const bool routed = staging_ && !ring_ && chunk_by_chunk(rows, rows_, pass_slots(), pass) && routed_pays(std::min(rows, rows_)) && routed_open(st);
    if (!routed && (!pass || routed_only)) return false;
    // the layers of a routed read before wrote their own entries: a pass reads its tables again
    if (routed_ && !routed && !write_tables(st)) return false;
    routed_ = routed;
    return true;
}

void PromptPath::routed_end() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    if (r_layers_) {
        char held[64] = "";
        if (!all_locked_ && !exl3_layers()) std::snprintf(held, sizeof held, ", %.3f from memory that is not page-locked", copy_ms_.held);
        basalt::log::info("basalt mistral5", "prompt path: a routed read, %.0f experts a layer copied in, the pool computed %.0f of the %.0f pairs "
                          "off the card (%.3f ms a copy%s, %.3f ms a job, %.1f us a row until the choices are back), %.0f sent ahead, %.0f of them chosen, "
                          "%.0f read from the pack (%.0f read ahead)",
                          (double) r_copies_ / r_layers_, (double) r_cpu_ / r_layers_, (double) r_off_ / r_layers_, copy_ms_.locked, held, job_ms_,
                          card_rows_ > 0 ? 1e3 * card_ms_ / card_rows_ : 0., (double) r_ahead_ / r_layers_, (double) r_hit_ / r_layers_,
                          (double) r_file_ / r_layers_, (double) r_file_ahead_ / r_layers_);
    }
    r_layers_ = r_copies_ = r_cpu_ = r_off_ = r_ahead_ = r_hit_ = r_file_ = r_file_ahead_ = 0;
    routed_ = false;
}

void PromptPath::routed_close() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    for (void* p : {(void*) ids_h_, (void*) dst_h_, (void*) lat_h_, (void*) cpu_out_, (void*) tab_h_})
        if (p) cudaFreeHost(p);
    if (ids_d_) cudaFree(ids_d_);
    for (cudaEvent_t* e : {&chosen_in_, &there_, &own_in_}) {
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
    if (cpu_out_) {
        cudaStreamSynchronize(st);
        cudaFreeHost(cpu_out_);
    }
    cpu_out_ = more;
    cpu_cap_ = cap;
    return true;
}

// The room of routed_room(), whole at once: nothing of it grows or moves under a stream. EXL3 reads' rows are wider and fewer: their room is
// opened by the first of them and the pool's grows with what a read is expected to leave it. Without it the reads stay passes.
bool PromptPath::routed_open(cudaStream_t st) {
    const bool streamed = exl3_layers();
    if (acts_) {
        if (streamed) (void) pool_room(judged_pool_, st);   // what does not fit goes in turns (cpu_merge)
        return true;
    }
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const size_t R = (size_t) routed_most(), P = R * g.n_used;
    const RoutedRoom room = routed_room(g.n_expert, g.n_used, g.n_latent);
    act_stride_ = routed_act_stride(g.n_latent);
    for (int l = 0; l < g.n_moe; ++l) act_stride_ = std::max(act_stride_, (tier->fmt(l).act_bytes + 63) & ~(size_t) 63);
    const auto pin = [](void* p, size_t n) { return cudaHostAlloc((void**) p, n, cudaHostAllocMapped) == cudaSuccess; };
    const auto event = [](cudaEvent_t* e) { return cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess; };
    bool ok = pin(&ids_h_, 3 * P * 4) && pin(&dst_h_, P * 4) && pin(&lat_h_, R * g.n_latent * 4) && pin(&tab_h_, room.table) &&
              cudaMalloc((void**) &ids_d_, 2 * P * 4) == cudaSuccess && event(&chosen_in_) && event(&there_) && event(&own_in_);
    if (ok && streamed) {   // the pool reads lat_h_ itself
        come_.assign((size_t) (g.n_expert + kEx3Batch - 1) / kEx3Batch, nullptr);
        for (cudaEvent_t& e : come_) ok = ok && event(&e);
        ok = ok && cudaStreamCreateWithFlags(&drive_, cudaStreamNonBlocking) == cudaSuccess && pool_room(judged_pool_, st);
        line_at_.assign((size_t) g.n_expert, nullptr);
        filed_.assign((size_t) g.n_expert, nullptr);
    } else if (ok) {
        ok = pin(&cpu_out_, room.pool);
        cpu_cap_ = ok ? (size_t) kRoutedPoolRows : 0;
    }
    ok = ok && (acts_ = (uint8_t*) platform::alloc_aligned(streamed ? 64 : R * act_stride_, 64));
    if (!ok) {
        if (!streamed) return false;   // start_routed() says so
        cudaGetLastError();
        cudaStreamSynchronize(st);
        routed_close();
        copy_ms_.probed(-1, 0);   // routed_pays() says no from now on
        judged_ = false;
        basalt::log::warn("basalt mistral5", "prompt path: no page-locked room for routed reads, every read copies all off-card experts in");
        return false;
    }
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
    else if (beside()) quantize_latent(lat, rows, st);
    queue_copy(ids_h_, ids, (size_t) rows * g.n_used * 4, cudaMemcpyDeviceToHost, st, "a layer's choices");
    queue_copy(lat_h_, lat, (size_t) rows * g.n_latent * 4, cudaMemcpyDeviceToHost, st, "a layer's activations");
    if (cudaEventRecord(chosen_in_, st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices were not asked for");
}

// They are back: what the card and the link took until then, and which experts the rows chose.
void PromptPath::asked(int l, int rows) {
    const Geometry& g = m_.geo();
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaEventSynchronize(chosen_in_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices did not come back");
    if (link_timed_ > 0) {   // the copies of the routed layer before: a link that was held up when it was probed does not stay slow
        float ms = 0;
        if (cudaEventElapsedTime(&ms, link_ev_[0], link_ev_[1]) != cudaSuccess) cudaGetLastError();
        else if (double& now = copy_ms_.of(link_locked_); ms > 0) now = routed_retimed(now, ms, link_timed_);
        link_timed_ = 0;
    }
    if (l == 0) card_ms_ *= 0.5, card_rows_ *= 0.5;   // older reads count half as much as the next
    card_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / g.n_moe;
    card_rows_ += (double) rows / g.n_moe;
    std::fill(chosen_.begin(), chosen_.end(), 0);
    for (int i = 0, n = rows * g.n_used; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < g.n_expert) ++chosen_[(size_t) e];
    choices_.saw(l, chosen_, rows);
    if (next_layer_ != l && (!next_.empty() || !next_file_.empty())) {   // a read that stopped on its way left them
        if (cudaStreamSynchronize(copy_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the copies sent ahead failed");
        next_.clear(), next_at_.clear(), next_file_.clear();
    }
}

void PromptPath::experts_routed(int l, int rows, float* out, cudaStream_t st) {
    if (exl3_layers()) return experts_streamed(l, rows, out, st);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes;
    core::ExpertTier* tier = m_.tier();
    const uint64_t slot = m_.stage_slot();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    asked(l, rows);
    int off = 0;
    for (int e = 0; e < NE; ++e) off += cnt_[(size_t) e] = host[e] ? chosen_[(size_t) e] : 0;
    // the experts sent ahead for this layer are the card's; those no row chose only took a slot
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
    const bool locked = order_.empty() || off_pin_[(size_t) l * NE + order_[0]];   // the driver page-locks whole layers
    double& copy_ms = copy_ms_.of(locked);
    const RoutedSplit split = routed_split(order_, cnt_, room, bk::cpu::MAXT, copy_ms, job_ms_, busy);
    const int copies = split.copies;
    held_.clear();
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
        if (locked) {
            batch_dst_.push_back(to);
            batch_src_.push_back(host[e]);
            batch_len_.push_back(bytes);
        } else {
            held_.push_back({to, host[e]});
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
    const auto up = [&](void* to, const void* from, size_t len, const char* what) { queue_copy(to, from, len, cudaMemcpyHostToDevice, copy_, what); };
    up(first_d, first_h, (size_t) n * 4, "the card's share of the choices");
    if (two) up(last_d, last_h, (size_t) n * 4, "the card's share of the choices");
    up((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*), "a layer's expert table");
    up((void*) (dn_ptrs_ + (size_t) l * NE), tab_h_ + NE, (size_t) NE * sizeof(void*), "a layer's expert table");
    if (two) {
        cudaEventRecord(there_, copy_);   // the copies sent ahead for this layer went before
        cudaStreamWaitEvent(st, there_, 0);
    }
    const auto products = [&](const int32_t* pairs) {
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, pairs, rows,
                        (int64_t) rows * g.n_used, out, st, tier->fmt(l).sparse_down, tier->fmt(l).down_sectors);
    };
    const auto link = [&] {   // the layer's own copies, timed, and behind them the likely ones of the next
        const bool begun = copies > 0 && (!locked || batch_dst_.size() == (size_t) copies) && cudaEventRecord(link_ev_[0], copy_) == cudaSuccess;
        for (const auto& [to, from] : held_) up(to, from, bytes, "an expert's weights");
        flush_copies(cudaMemcpyHostToDevice, copy_);
        if (begun && cudaEventRecord(link_ev_[1], copy_) == cudaSuccess) link_timed_ = copies, link_locked_ = locked;
        cudaEventRecord(own_in_, copy_);
        next_until_ = std::max(next_until_, now_ms()) + copies * copy_ms;
        send_ahead(l + 1, rows);
    };
    // a copy from memory that is not page-locked holds the host: the pool is at work beside it
    if (locked) link();
    pool_start(l, rows, split.pool_rows, 2);
    if (!locked) link();
    if (two) products(first_d);
    cudaStreamWaitEvent(st, own_in_, 0);
    products(two ? last_d : first_d);
    ++r_layers_, r_copies_ += (uint64_t) copies, r_cpu_ += (uint64_t) cpu_n_ + late_.size(), r_off_ += (uint64_t) off;
}

// The pool's share of layer `l`, the pairs whose expert has `mine` in at_: jobs of up to MAXT rows an expert, the rows past its room in
// turns (cpu_merge).
void PromptPath::pool_start(int l, int rows, int left, int mine) {
    const Geometry& g = m_.geo();
    const uint8_t* const* host = off_host_.data() + (size_t) l * g.n_expert;
    std::fill(quant_.begin(), quant_.begin() + rows, 0);
    pool_turn();
    late_.clear();
    if (left > 0)
        for (int i = 0, n = rows * g.n_used; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= g.n_expert || at_[(size_t) e] != mine) continue;
            if ((size_t) cpu_n_ < cpu_cap_) pool_pair({i, e, host[e]});
            else late_.push_back({i, e, host[e]});
            quant_[(size_t) (i / g.n_used)] = 1;
        }
    if (!late_.empty() && cpu_cap_ == 0) throw std::runtime_error("mistral5 prompt: no page-locked room for the pool's rows");
    units_ = routed_turn_units(jobs_.size(), cpu_n_, bk::cpu::MAXT);
    if (cpu_n_ == 0) return;
    const bk::cpu::NativeFmt* f = late_f_ = &m_.tier()->fmt(l);
    bk::cpu::ExpertPool* pool = m_.tier()->pool();
    // (a system out of threads runs it when the merge asks for it; EXL3 experts read the float rows as they are)
    cpu_fut_ = std::async(std::launch::async | std::launch::deferred, [this, f, pool, rows, LT = g.n_latent, floats = exl3_layers()] {
        const auto t = std::chrono::steady_clock::now();
        if (!floats) quant_rows(*pool, {f, lat_h_, acts_, act_stride_, quant_.data(), rows, LT});
        pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    });
    cpu_pending_ = true;
}

// An EXL3 layer: its experts in line - those on the card, the link's, the drive's - and the line computed a batch at a time as it comes.
void PromptPath::experts_streamed(int l, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes, slot = m_.stage_slot();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const int64_t* filed = off_file_.data() + (size_t) l * NE;
    asked(l, rows);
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
    RoutedSplit split = routed_split(order_, cnt_, room, bk::cpu::MAXT, copy_ms_.locked, job_ms_, std::max(0.0, next_until_ - now_ms()));
    if (!pool_room((size_t) split.pool_rows, st))   // no room for the pool's rows: the link takes experts until they fit
        while ((size_t) split.pool_rows > cpu_cap_ && split.copies < std::min(room, (int) order_.size())) {
            const int c = cnt_[(size_t) order_[(size_t) split.copies++]];
            split.pool_rows -= c, split.pool_units -= routed_units(c, bk::cpu::MAXT);
        }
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
    queue_copy(ids_d_, pairs, (size_t) n * 4, cudaMemcpyHostToDevice, copy_, "the card's share of the choices");
    queue_copy((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, copy_, "a layer's expert table");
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
                queue_copy((void*) line_at_[(size_t) v], host[e], bytes, cudaMemcpyHostToDevice, copy_, "an expert's weights");
            }
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(come_[(size_t) b], copy_);
    }
    next_until_ = std::max(next_until_, now_ms()) + split.copies * copy_ms_.locked;
    pool_start(l, rows, split.pool_rows, -1);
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
    ++r_layers_, r_copies_ += (uint64_t) split.copies, r_cpu_ += (uint64_t) cpu_n_ + late_.size(), r_off_ += (uint64_t) off;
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
    if (l >= g.n_moe || ahead_most() <= 0 || copy_ms_.locked <= 0) return;
    // what the link carries until that layer's choices are back, and what the layer would copy in anyway: half its share
    const double card = card_rows_ > 0 ? card_ms_ / card_rows_ * rows : 0;
    static const double share = [] { const char* v = std::getenv("BASALT_ROUTED_SHARE"); return v && *v ? std::atof(v) : 1.25; }();
    const int n = idle ? std::min(stage_n_, (int) free_.size()) : std::min({ahead_most(), (int) free_.size(), (int) (share * card / copy_ms_.locked)});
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
    next_until_ += (double) next_.size() * copy_ms_.locked;
}

void PromptPath::pool_turn() {
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    cpu_n_ = 0;
}

// One (row, expert) pair into the jobs of the turn in hand, up to MAXT rows of an expert a job.
void PromptPath::pool_pair(const PoolPair& p) {
    int& j = job_of_[(size_t) p.expert];
    if (j < 0 || jobs_[(size_t) j].nt == bk::cpu::MAXT) {
        j = (int) jobs_.size();
        jobs_.emplace_back();
        jobs_.back().blob = p.blob;
    }
    bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
    const size_t row = (size_t) (p.pair / m_.geo().n_used);
    if (exl3_layers()) job.nact[job.nt] = lat_h_ + row * m_.geo().n_latent;
    else job.nact[job.nt] = acts_ + row * act_stride_;
    job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * m_.geo().n_latent;
    dst_h_[cpu_n_++] = p.pair;
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    const double ms = cpu_fut_.get();
    if (units_ > 0) job_ms_ = routed_retimed(job_ms_, ms, units_);
    bk::scatter_rows_f32(cpu_out_, out, dst_h_, cpu_n_, m_.geo().n_latent, st);   // both page-locked: the card reads them in place
    for (size_t at = 0; at < late_.size();) {
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the pool's rows did not reach the card");
        pool_turn();
        while (at < late_.size() && (size_t) cpu_n_ < cpu_cap_) pool_pair(late_[at++]);
        m_.tier()->pool()->run_split_multi_native(*late_f_, jobs_.data(), (int) jobs_.size());
        bk::scatter_rows_f32(cpu_out_, out, dst_h_, cpu_n_, m_.geo().n_latent, st);
    }
    late_.clear();
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
