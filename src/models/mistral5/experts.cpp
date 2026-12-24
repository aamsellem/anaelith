// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
// A new window wakes the thread. Keep polling for device writes, but less often after a quiet second.
constexpr std::chrono::milliseconds kIdleAfter{1000}, kIdleNap{20};
// Step-0 RAM fallback pays off when the drafter has most experts off-card and the card's attention and shared MLP hide
// most of the host round-trip. Larger cards finish the GPU side sooner and expose the CPU wait.
constexpr int kDraftRamMaxSms = 96;
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int sm_count = 0, mtp_on_card = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    ResidencyState residency;            // on-card count, all_on_card flag, and [layer * n_expert + e] mask
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    int32_t *d_held = nullptr, *h_held = nullptr;   // [layer][n_expert]: 0 on the card, -1 off it (a router's prior)
    std::vector<uint64_t> lay_look, lay_miss;       // [layer] the learned windows' lookups and those off the card
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // Keep each layer's router output 16-byte aligned. A pending read uses its own window's row count.
    size_t log_stride(int rows) const { return (size_t) ((rows * k + 3) & ~3); }
    size_t log_bytes(int rows) const { return learn_layers * log_stride(rows) * sizeof(int32_t); }
    // A window's choices on the host until they are learned. Two nodes run two conversations' windows in turn, so a window can
    // start before the one before it settled (its session says which rows it keeps at its own next call): that log waits one
    // window more in the second place.
    struct Log {
        cudaEvent_t done = nullptr;
        int32_t* h = nullptr;
        int rows = 0;                    // 0: free
        std::vector<uint8_t> kept;       // [rows_cap] the rows the window's sessions kept (0 until they settle)
        const void* owner = nullptr;     // the window's session, when it said so
        bool settled = false;
        uint64_t n = 0;
    } logs[2];
    uint64_t log_n = 0;
    bool held = false;
    int32_t* d_log = nullptr;
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    int layers_per_event = 1;
    std::vector<cudaEvent_t> done_ev;    // after the last merge in each group
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    void report_layers() {
        if (lay_look.empty() || lay_look[0] == 0) return;   // where the card's copies are missed: the layers' shares for layer_weights
        std::string by;
        for (size_t l = 0; l < lay_look.size(); ++l)
            by += (l ? " " : "") + std::to_string((int) (1000.0 * (double) lay_miss[l] / (double) std::max<uint64_t>(lay_look[l], 1)));
        basalt::log::info("basalt mistral5", "experts off the card by layer, per mille of its lookups: %s", by.c_str());
        std::fill(lay_look.begin(), lay_look.end(), 0);
        std::fill(lay_miss.begin(), lay_miss.end(), 0);
    }

    ~Impl() {
        report_layers();
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_held) cudaFree(d_held);
        if (h_held) cudaFreeHost(h_held);
        for (Log& g : logs) {
            if (g.done) cudaEventDestroy(g.done);
            if (g.h) cudaFreeHost(g.h);
        }
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (peer_only || e < 0 || e >= n_expert || residency.on_card[base + e] || on_peer[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (nj > 0) {
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            const auto nap = now - busy < kIdleAfter ? kNap : kIdleNap;
            nap_cv.wait_for(lk, nap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err, bool window = false) {
        const auto& res = tier->residency_table();
        const bool incremental = window && tables && same_backing();
        if (incremental && res == seen_res) return true;
        bool changed = !tables;
        size_t next_on_card = residency.begin_refresh(incremental);
        tables = false;   // a failed rebuild or upload must force a full write on retry
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (incremental && res[base + e] == seen_res[base + e]) continue;
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!s.peer && !(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    residency.fail();
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
                h_tab[base + e] = t;
                h_held[base + e] = t != 0 ? 0 : -1;
                const uint8_t on = t != 0 ? 1 : 0;
                residency.update_entry(base + e, on, incremental, next_on_card);
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) {
            residency.fail();
            return false;
        }
        if (changed) {
            // With no peers the ring table stays all ones after the full upload.
            const size_t words = (incremental && tier->peers().empty() ? 1 : 2) * tab_n();
            cudaMemcpyAsync(d_held, h_held, tab_n() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);   // anaelith: the held table
            const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, words * sizeof(unsigned long long),
                                                    cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                residency.fail();
                return false;
            }
        }
        if (incremental) seen_res = res;
        else remember();
        residency.commit(tab_n(), next_on_card);
        mtp_on_card = 0;
        if (n_layers == learn_layers + 1) {
            const size_t base = (size_t) learn_layers * n_expert;
            for (int e = 0; e < n_expert; ++e) mtp_on_card += residency.on_card[base + e] != 0;
        }
        tables = true;
        return true;
    }

    // The copies the window before carried land and the tables take them.
    bool ready(cudaStream_t stream, std::string& err, bool window = false) {
        tier->settle();
        if (!place(stream, err, window)) return false;
        if (window) {   // what the prompt before borrowed comes back while the windows run
            static const int n = [] { const char* v = std::getenv("BASALT_REFILL"); return v && *v ? std::max(1, std::atoi(v)) : 32; }();
            tier->refill(n, n_layers > learn_layers ? learn_layers : -1);
        }
        return true;
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_failed = tier->tier_failed();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Between windows, when RAM and the peer cards have stayed put, only a changed primary slot index
    // needs a new lookup. Lending, reclaiming or resizing slots can change their addresses at the same
    // index, so those paths call prompt_begin for a full rebuild.
    bool same_backing() const {
        if (tier->tier_failed() != seen_failed || tier->ram_table() != seen_ram) return false;
        const auto& ps = tier->peers();
        if (ps.size() != seen_peer.size()) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i]->residency() != seen_peer[i]) return false;
        return true;
    }

    Log* newest() {
        Log* g = logs[0].rows > 0 ? &logs[0] : nullptr;
        return logs[1].rows > 0 && (!g || logs[1].n > g->n) ? &logs[1] : g;
    }

    // The pending windows' choices through the tier's lookups and promotions (their copies wait for the next window's
    // merges, issue_copies). `owner`: the session whose window runs now; another session's last window that has not settled
    // stays for the next call.
    bool learn(std::string& err, const void* owner = nullptr) {
        Log* const last = newest();
        if (!last) return true;
        Log& other = logs[last == &logs[0] ? 1 : 0];
        if (!learn(other, err)) return false;
        return (owner && last->owner && last->owner != owner && !last->settled) || learn(*last, err);
    }

    bool learn(Log& log, std::string& err) {
        const int log_rows = log.rows;
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log.done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        const bool refill = tier->reads_open();
        tier->begin_token(log_rows);
        for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
            const int32_t* ids = log.h + (size_t) l * log_stride(log_rows);
            int nu = 0;
            if (lay_look.empty()) lay_look.assign((size_t) n_layers, 0), lay_miss.assign((size_t) n_layers, 0);
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                ++lay_look[(size_t) l];
                lay_miss[(size_t) l] += e < n_expert && !residency.on_card[(size_t) l * n_expert + e];
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            // With the RAM tier refilling from the file, this layer's lookup can overwrite a victim's RAM slot in place.
            // The window in flight may still read that slot through its tables (the doorbell's pool), so wait for its
            // merge on this layer first. A layer the window has not reached yet keeps the rest overlapped.
            if (refill) {
                if (const cudaError_t ce = core::window_sync::host_sync(done_ev[(size_t) (l / layers_per_event)]); ce != cudaSuccess) {
                    err = std::string("merge fence: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            tier->stamps_of(l, uniq.data(), nu, before.data());
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq.data(), nu, lk, err)) return false;
            tier->promote(l, lk);
            tier->stamp_rows(l, ids, log_rows, k, log.kept.data(), uniq.data(), nu, before.data());
        }
        log.rows = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.learn_layers = g.n_moe;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess)
        (void) cudaDeviceGetAttribute(&p.sm_count, cudaDevAttrMultiProcessorCount, dev);
    p.quant.assign((size_t) rows_cap, 0);
    for (Impl::Log& g : p.logs) g.kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.residency.reset(tab_n);
    p.on_peer.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&p.d_held, tab_n * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_held, tab_n * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.logs[0].done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.logs[1].done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, p.n_layers * p.log_stride(rows_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.logs[0].h, p.log_bytes(rows_cap), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.logs[1].h, p.log_bytes(rows_cap), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    // RAM promotions can wait for several merges, saving external event nodes in the graph.
    // Keep the peer refill and doorbell order unchanged, with a release at every layer.
    p.learn_layers = g.n_moe;
    p.layers_per_event = tier.peers().empty() ? 4 : 1;
    p.done_ev.assign((size_t) ((p.learn_layers + p.layers_per_event - 1) / p.layers_per_event), nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
bool TierExperts::all_on_card() const { return impl_->residency.all_on_card; }
bool TierExperts::draft_ram_step0() const {
    const Impl& p = *impl_;
    if (!p.off || p.residency.all_on_card || p.tier->peer() != nullptr) return false;
    if (p.n_layers != p.learn_layers + 1 || p.n_expert <= 0) return false;
    if (p.sm_count <= 0 || p.sm_count > kDraftRamMaxSms) return false;
    static const bool off = [] { const char* v = std::getenv("BASALT_DRAFT_RAM"); return v && *v == '0'; }();   // anaelith: a switch
    if (off) return false;
    return p.mtp_on_card * 4 < p.n_expert * 3;
}
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }
const int32_t* TierExperts::held(int l) const { return impl_->d_held + (size_t) l * impl_->n_expert; }
void TierExperts::report_layers() { impl_->report_layers(); }

int32_t* TierExperts::choices(int l, int rows) const {
    // Keep the drafter beyond the entire verification log, regardless of the preceding window's width.
    const Impl& p = *impl_;
    return p.d_log + (size_t) l * p.log_stride(l < p.learn_layers ? rows : p.rows_cap);
}

bool TierExperts::begin_window(cudaStream_t stream, std::string& err, bool draft) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    if (p.held) return true;
    // The drafter uses the final layer. Only earlier layers promote experts, within their own
    // slots. With its table still current, leave those copies in flight until the next window.
    if (draft && p.tables && p.tier->peers().empty() && !p.tier->tier_failed() && p.same_backing() &&
        p.n_layers == p.learn_layers + 1) {
        const auto& res = p.tier->residency_table();
        if (res.size() == p.seen_res.size() && res.size() == p.tab_n() &&
            std::equal(res.end() - p.n_expert, res.end(), p.seen_res.end() - p.n_expert))
            return true;
    }
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(choices(l, rows), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(choices(l, rows), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
              p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    if (l >= p.learn_layers) return;   // draft experts do not participate in promotions
    if ((l + 1) % p.layers_per_event && l + 1 < p.learn_layers) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    const cudaEvent_t done = p.done_ev[(size_t) (l / p.layers_per_event)];
    if (const cudaError_t ce = cudaEventRecordWithFlags(done, stream,
                                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies(const void* owner) {
    Impl& p = *impl_;
    if (!p.off || p.held) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    if (std::string err; !p.learn(err, owner)) p.fail(err);
    for (int l = 0; l < p.learn_layers; ++l)
        p.tier->issue_after(l, p.done_ev[(size_t) (l / p.layers_per_event)]);
}

void TierExperts::end_window(int rows, cudaStream_t stream, const void* owner) {
    Impl& p = *impl_;
    if (!p.off || p.held) return;
    Impl::Log& log = p.logs[p.logs[0].rows > 0 ? 1 : 0];   // issue_copies left one free
    log.rows = rows;
    log.owner = owner;
    log.settled = false;
    log.n = ++p.log_n;
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(log.kept.begin(), log.kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(log.h, p.d_log, p.log_bytes(rows), cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(log.done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::hold(bool on) { impl_->held = on; }

void TierExperts::settle_rows(int row0, int kept, const void* owner) {
    Impl& p = *impl_;
    Impl::Log* g = p.off ? p.newest() : nullptr;
    if (g && owner && g->owner != owner) g = &p.logs[g == &p.logs[0] ? 1 : 0];
    if (!g || g->rows <= 0 || (owner && g->owner != owner)) return;
    for (int r = row0; r < row0 + kept && r < g->rows; ++r) g->kept[(size_t) r] = 1;
    g->settled = true;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    if (!p.ready(stream, err) || !p.learn(err)) return false;
    // the lookups may have moved RAM slots (refills from the file): the tables the prompt reads must follow them
    return !p.tier->reads_open() || p.ready(stream, err);
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
