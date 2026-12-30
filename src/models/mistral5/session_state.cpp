// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/decode_copies_state.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
#include "basalt/core/cells_move.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err, bool* host_pressure) {
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
    refused = false;
    if (host_pressure) *host_pressure = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    struct IdleGuard {
        Session& s;
        bool armed = false;
        ~IdleGuard() {
            if (armed && s.backed_ == 0 && s.pk_.backed() > 0) s.pk_.trim(0, s.m_.kv_pool());
        }
    } idle_guard{*this, m_.claim_idle_kv(this)};
    if (m_.kv_host_vmm()) {
        const auto host_fits = [&] {
            const uint64_t need = pk_.host_growth(positions);
            if (need == 0) return true;
            bool known = false;
            const uint64_t avail = platform::ram_budget(&known, true);
            return !known || need <= avail;
        };
        if (!host_fits()) {
            m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false);
            if (!host_fits()) {
                refused = true;
                if (host_pressure) *host_pressure = true;
                err = "--kv-resident host: not enough pinned RAM to back " + std::to_string(positions) + " positions";
                return false;
            }
        }
    }
    core::SharedKvPool& pool = m_.kv_pool();
    const auto pool_short_for = [&] {
        const std::lock_guard<std::mutex> lk(pool.mu);
        return pk_.growth(positions) > pool.pool.free();
    };
    if (pool_short_for()) {
        m_.reclaim_idle_kv(this, pk_.growth(positions), 0, 0, false);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    if (windows_beside() && prompt_->began()) {   // the tier stays as the open read found it: what the card has free, or nothing
        std::string e;
        bool short_pool = false;
        if (pk_.back(positions, pool, stream_, short_pool, e, 0)) {
            backed_ = positions;
            return true;
        }
        refused = true;
        err = "the caches cannot grow to " + std::to_string(positions) + " positions beside a read: " + e;
        return false;
    }
    // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
    // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
    // than refusing the conversation (what the cells leave, the tier takes back via restore_tier).
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t shrinkable_ext = kv_ensure_shrinkable_ext(tier->frozen(), !has_homes && tier->partial_lend(), tier->mapped_ext());
        const uint64_t keep_free =
            kv_ensure_keep_free(tier->free_floor(), prompt_room, st, m_.experts()->copy_bytes(), shrinkable_ext);
        if (pk_.back(positions, pool, stream_, short_pool, e, keep_free)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        // Host RAM exhaustion cannot be relieved by shrinking/lending VRAM experts or swapping slots to RAM.
        if (m_.kv_host_vmm() && pk_.host_out_of_memory()) {
            if (m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false)) continue;
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            if (host_pressure) *host_pressure = true;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (host RAM full): " + e;
            return false;
        }
        // Reclaim empty idle-kept slot state first, then return optional decode copies before disturbing the tier.
        if (m_.reclaim_idle_kv(this, 0, pk_.growth(positions), keep_free, true)) continue;
        if (m_.experts()->copy_bytes()) {
            if (!m_.experts()->release_copies(stream_, err)) return false;
            continue;
        }
        // When elastic ext_ holds part of the prompt reserve, try dropping only the leftover soft prompt slack before
        // shrinking and reloading the whole ext_ arena (still shrinking if free_floor itself is short).
        if (has_homes && shrinkable_ext > 0 && st.keep_prompt && prompt_room > shrinkable_ext) {
            st.keep_prompt = false;
            continue;
        }
        const KvEnsureStep step = kv_ensure_next_step(st, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            continue;
        }
        if (step == KvEnsureStep::Refuse) {
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(pk_.growth(positions) + (st.keep_prompt ? prompt_room : 0))) {
            st.lent = true;
            st.attempt = 2;
        } else {
            std::string r;
            if (st.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            st.lent = true;
            st.attempt = 3;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    idle_guard.armed = false;
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false, host_pressure = false;
    std::string err;
    if (ensure(positions, refused, err, &host_pressure)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err, host_pressure};
}

model::Result Session::kv_back(int64_t positions) {
    // a window run ahead stays out: backing is all this asks, and the worker backs a window's positions as it runs it
    if (chain_.pending) return ensured(positions);
    if (model::Result r = ensured(positions); !r.ok() || !master()) return r;
    if (positions <= worker_backed_) return {};
    // the worker backs a stretch ahead, so that a round asks it nothing (its answer would wait behind the other conversation's window)
    for (const int64_t ahead : {kBackAhead, (int64_t) 0}) {
        const int64_t to = std::min<int64_t>(m_.context(), positions + ahead);
        const NodeCall c{index_, kNodeCallKvBack, 0, 0, 0, 0, to};
        const model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr);
        if (r.ok()) worker_backed_ = to;
        if (r.status != model::Status::Refused || to == positions) return r;
    }
    return {};
}

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return 0;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex) return 0;
        const auto net_grow = [](uint64_t g, uint64_t held) { return g > held ? g - held : 0; };
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1]) return 0;
        // Held reservoir floor pages serve growth without allocating new device VRAM.
        const uint64_t grow0 = positions > backed_ ? net_grow(pk_.growth(positions), m_.kv_pool(0).reservoir.free_bytes()) : 0;
        const uint64_t grow1 = positions > backed_ ? net_grow(r1_.pk.growth(positions), m_.kv_pool(1).reservoir.free_bytes()) : 0;
        const uint64_t after0 = fr[0] > grow0 ? fr[0] - grow0 : 0;
        const uint64_t after1 = fr[1] > grow1 ? fr[1] - grow1 : 0;
        if (const uint64_t closed = ex->closed_wanted(after0, after1); closed > 0) return closed;
        if (!ex->frozen()) {
            const uint64_t fl = ex->free_floor();
            uint64_t need = 0;
            if (grow0 > 0 && fr[0] < fl + grow0) need = std::max(need, fl + grow0 - fr[0]);
            if (grow1 > 0 && fr[1] < fl + grow1) need = std::max(need, fl + grow1 - fr[1]);
            if (need > 0) return need;
        }
        return 0;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t after = avail > grow ? avail - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && avail < t->free_floor() + grow) return t->free_floor() + grow - avail;
    return 0;
}

uint64_t Session::prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                        const ModelSession* const* idle, int n_idle) {
    if (prompt_tokens <= 0 || m_.tp2() || prompt_->began() || m_.vram_loan()) return 0;
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    uint64_t idle_vram = 0, idle_pool = 0;
    const bool have_idle = idle != nullptr && n_idle > 0;
    if (have_idle) {
        for (int i = 0; i < n_idle; ++i) {
            const auto* other = dynamic_cast<const Session*>(idle[i]);
            if (!other || &other->m_ != &m_ || other == this) continue;
            idle_vram += other->pk_.device_backing();
            idle_pool += other->pk_.pool_held();
        }
        if (idle_vram == 0 && idle_pool == 0) return 0;
    }
    // Park unripe idle slots losslessly before ensure() hits KV pool refusal.
    if (grow > 0) {
        core::SharedKvPool& pool = m_.kv_pool();
        uint64_t pool_free = 0;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_free = pool.pool.free();
        }
        const uint64_t avail_pool = pool_free + m_.idle_kept_bytes(this);
        if (grow > avail_pool && (!have_idle || idle_pool > 0)) return grow - avail_pool;
    }
    // Short prompts run through decode windows rather than PromptPath::begin().
    if (prompt_tokens <= chunk_from()) return 0;
    if (have_idle && idle_vram == 0) return 0;
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t res_free = m_.kv_pool().reservoir.free_bytes();
    const uint64_t net_grow = grow > res_free ? grow - res_free : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t shortfall = prompt_->room_shortfall(prompt_tokens, avail, net_grow);
    if (shortfall == 0) return 0;
    // With a held KV floor, parking idle KV frees driver VRAM only above the floor (or offsets net_grow via the floor).
    const core::KvReservoir& r = m_.kv_pool().reservoir;
    if (r.active() && r.floor_bytes() > 0 && r.owned_bytes() <= r.floor_bytes() && net_grow == 0) return 0;
    return shortfall;
}

uint64_t Session::release_idle_kv_locked() {
    if (!idle_kept_) return 0;
    const uint64_t had = pk_.backing();
    pk_.trim(0, m_.kv_pool());
    idle_kept_ = false;
    backed_ = 0;
    const uint64_t freed = had > pk_.backing() ? had - pk_.backing() : 0;
    if (freed > 0 && m_.experts()) m_.experts()->rearm_copies();
    return freed;
}

void Session::kv_trim(int64_t positions) {
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (master() && (backed_ > positions || worker_backed_ > positions)) {   // the worker's cells too (no answer)
        worker_backed_ = std::min(worker_backed_, positions);
        const NodeCall c{index_, kNodeCallKvTrim, 0, 0, 0, 0, positions};
        (void) node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false);
    }
    if (m_.vram_loan()) {
        if (positions == 0) stale_ = false;
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    const uint64_t had = pk_.backing();
    // (two nodes: a conversation that leaves gives a long read of the other's all its room, prompt_room_wanted)
    if (m_.node_role() == 0 && idle_kv_keep_on_trim(positions, m_.slots(), pk_.usable(), m_.vram_loan())) {
        {
            const std::lock_guard<std::mutex> lk(m_.sessions_mu());
            // Keep fixed state and the first cell granule mapped for immediate slot reuse;
            // excess cell granules return now, and reclaim_idle_kv() releases the rest on pressure.
            pk_.trim(1, m_.kv_pool());
            backed_ = 0;
            idle_kept_ = pk_.backed() > 0;
            stale_ = false;
        }
        if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
        return;
    }
    if (positions == 0) {
        const std::lock_guard<std::mutex> lk(m_.sessions_mu());
        idle_kept_ = false;
    }
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
    if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
}

bool Session::evict_graphs(int64_t keep_keys) {
    const core::OnDevice on(m_.device());
    bool removed = false;
    if (keep_keys < 0) {
        removed = !graphs_.empty() || !ds_.graphs.empty();
        graphs_.clear();
        ds_.graphs.clear();
    } else {
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if (single_window_graph_keys(it->first) != keep_keys) {
                it = graphs_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if (draft_graph_keys(it->first) != keep_keys) {
                it = ds_.graphs.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
    }
    if (keep_keys < 0 || removed) {
        nocapture_.clear();
        ds_nocapture_.clear();
    }
    if (removed) (void) cudaDeviceGraphMemTrim(m_.device());
    return removed;
}

void Session::kv_room_take() {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex || ex->closed_wanted(0, 0) == 0) return;
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1] || (fr[0] <= ex->free_floor() && fr[1] <= ex->free_floor())) return;
        m_.tp_worker().run_pair(
            [&] { const core::OnDevice on(m_.device(0)); cudaDeviceSynchronize(); },
            [&] { cudaDeviceSynchronize(); });
        const uint64_t before = ex->gpu_bytes(-1);
        std::string r, e;
        if (!ex->reclaim(m_.tp_worker(), r, true)) {
            basalt::log::warn("basalt mistral5", "the tensor pair's expert copies stay closed: %s", r.c_str());
        } else if (ex->gpu_bytes(-1) != before) {
            if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e))
                basalt::log::warn("basalt mistral5", "the tensor pair's expert tables after a reclaim: %s", e.c_str());
            else
                m_.tp_worker().run_pair(
                    [&] { const core::OnDevice on(m_.device(0)); cudaStreamSynchronize(stream_); },
                    [&] { cudaStreamSynchronize(r1_.stream); });
        }
        return;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts()) return;
    if (t->closed_wanted(0) == 0) {
        m_.experts()->rearm_copies();
        return;
    }
    m_.reclaim_idle_kv(nullptr, UINT64_MAX, 0, 0, false);
    const core::OnDevice on(m_.device());
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
    if (m_.tp2()) {
        const core::KvPool& p0 = m_.kv_pool(0).pool;
        const core::KvPool& p1 = m_.kv_pool(1).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f/%.0f of %.0f/%.0f MiB free, this slot backs %.0f/%.0f MiB",
                      (double) p0.free() / 1048576.0, (double) p1.free() / 1048576.0,
                      (double) p0.budget() / 1048576.0, (double) p1.budget() / 1048576.0,
                      (double) pk_.backing() / 1048576.0, (double) r1_.pk.backing() / 1048576.0);
        return line;
    }
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pk_.empty()) return -1;
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    int first = pk_.fits_after(positions, m_.kv_pool(), other->pk_);
    if (!m_.tp2()) {
        if (first == 0) {
            const uint64_t reclaimable = m_.idle_kept_bytes(this, other);
            if (reclaimable > 0) {
                const std::lock_guard<std::mutex> lk(m_.kv_pool().mu);
                const uint64_t need = positions > pk_.backed() ? pk_.growth(positions) : 0;
                if (idle_kv_fits_after(m_.kv_pool().pool.free(), other->pk_.pool_held(), reclaimable, need)) first = 1;
            }
        }
        return first;
    }
    if (first == 0) return first;
    if (r1_.pk.empty()) return -1;
    return kv_pair_fits_after(first, r1_.pk.fits_after(positions, m_.kv_pool(1), other->r1_.pk));
}

// The cells and the state are all on the main card (a peer card holds experts only; a tensor pair holds the same cells on
// each card), so the INFO cards= line and basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's
// cached conversation too, which basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    if (m_.tp2()) return {{m_.device(0), pk_.backing()}, {m_.device(1), r1_.pk.backing()}};
    return {{m_.device(), pk_.backing()}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    if (m_.tp2()) {
        std::vector<CardKv> out;
        if (const uint64_t h0 = m_.kv_pool(0).reservoir.free_bytes(); h0 > 0) out.push_back({m_.device(0), h0});
        if (const uint64_t h1 = m_.kv_pool(1).reservoir.free_bytes(); h1 > 0) out.push_back({m_.device(1), h1});
        return out;
    }
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
// two nodes: the master's state is its own regions; the worker's (its blocks' states, the drafter's last row) travels in
// the checkpoint's head, read off the link on a save and sent back on a restore
int64_t Session::worker_running_bytes() {
    if (worker_running_ < 0) {
        const NodeCall c{index_, kNodeCallRunningBytes, 0, 0, 0, 0, 0};
        int64_t v = -1;
        int32_t cells = 0;
        if (node_call(c, nullptr, 0, nullptr, 0, &cells, &v).ok()) worker_running_ = v, worker_cells_ = cells;
    }
    return worker_running_;
}

size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t one = gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0) + (master() && worker_running_ > 0 ? (size_t) worker_running_ : 0);
    return m_.tp2() ? 4 + 2 * one : one;   // a tensor pair: its 4-byte head, then each card's half of the heads
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) {
        const int64_t wb = worker_running_bytes();
        if (wb < 0) return {model::Status::Error, "mistral5: the worker did not say its running state's size"};
        if (save) {
            const NodeCall c{index_, kNodeCallRunningSave, 0, 0, 0, 0, pos};
            std::vector<uint8_t> head;
            if (model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, true, &head); !r.ok()) return r;
            if ((int64_t) head.size() != wb) return {model::Status::Error, "mistral5: the worker's running state changed size"};
            st.head = std::move(head);
        } else {
            st.head.assign((size_t) wb, 0);   // the restore's head is the saved one: its size places the regions after it
        }
    }
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    running_view(st);
    return {};
}

// The caller has settled the window or completed a whole prompt pass on this stream.
void Session::running_view(core::RunningState& st) const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, conv});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    if (m_.tp2()) {
        st.head = {'T', 'P', '2', 1};
        st.peer_regions.push_back({r1_.gs, gs_floats_ * 4});
        st.peer_regions.push_back({r1_.gconv, conv});
        if (m_.mtp()) st.peer_regions.push_back({r1_.h_last, (size_t) g_.n_embd * 4});
        st.peer_stream = r1_.stream;
        st.peer_device = m_.device(1);
    }
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    if (master()) {
        if (!head || worker_running_ < 0) return {model::Status::Error, "mistral5: a checkpoint without the worker's half"};
        const NodeCall c{index_, kNodeCallRunningRestore, 0, 0, 0, 0, pos};
        const platform::LinkPart p{head, (size_t) worker_running_};
        if (model::Result r = node_call(c, &p, 1, nullptr, 0, nullptr, nullptr); !r.ok()) return r;
    }
    // (a spliced prompt, and a read at rest given up, go on from a state past the last read: the cells behind that read are still in place)
    if (pos > (m_.tp2() ? cells_valid_ : backed_)) return {model::Status::Error, "mistral5: restored checkpoint past valid cells"};
    if (m_.tp2() && (!head || head[0] != 'T' || head[1] != 'P' || head[2] != '2' || head[3] != 1))
        return {model::Status::Error, "mistral5: the checkpoint is not a tensor pair's running state"};
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    head_full_ = true;
    stale_ = false;
    return {};
}

// An FP8 row and an int8 row have the same bytes: nothing in a conversation's file tells which its cells hold. A file
// without words is from before there were any, and may be of either format.
bool Session::disk_identity_extra(std::string& out) const {
    out = std::string("kv ") + kv_name(m_.kv_fmt());
    if (m_.lora()) out += " lora " + m_.lora_id();
    return true;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Match save_park_cells()'s buffer layout.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context()) {
        if (!kv_layers_.empty()) {
            for (int64_t stride : kv_layer_cs_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) stride);
            if (idx_cells_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) idx_cs_);
        } else {
            core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) cs_);
            if (master() && worker_cells_ > 0)   // two nodes: the worker's image
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) worker_cells_);
        }
    }
    return sizes;
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    auto save_one = [&](uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = stride;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, pool);
        if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                core::map_copy_target(p, n);
                return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }))
            return {model::Status::Error, std::string("mistral5: reading the ") + what + " failed"};
        kv.push_back(std::move(k));
        return {};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (model::Result r = save_one(kv_layers_[i], kv_layer_cs_[i], "cells"); !r.ok()) return r;
        if (idx_cells_)
            if (model::Result r = save_one(idx_cells_, idx_cs_, "indexer cells"); !r.ok()) return r;
        return {};
    }
    if (model::Result r = save_one(cells_, cs_, "cells"); !r.ok() || !master()) return r;
    // two nodes: the worker's cells, a second image
    const NodeCall c{index_, kNodeCallCellsSave, 0, 0, 0, 0, positions};
    std::vector<uint8_t> raw;
    if (model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, true, &raw); !r.ok()) return r;
    core::ConversationKv w;
    w.format = kCellFormat + 1;
    w.page_size = 1;
    w.cells = positions;
    w.head_dim = positions > 0 ? (int64_t) (raw.size() / (size_t) positions) : 0;
    w.k.resize_for_overwrite(raw.size(), pool);
    if (!w.k.visit(0, raw.size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, raw.data() + at, n);
            return true;
        }))
        return {model::Status::Error, "mistral5: keeping the worker's cells failed"};
    kv.push_back(std::move(w));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (master()) {
        if (kv.size() != 2 || kv[1].format != kCellFormat + 1 || kv[1].cells != positions)
            return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (model::Result r = restore_local(kv[0], positions); !r.ok()) return r;
        std::vector<platform::LinkPart> parts;
        (void) kv[1].k.visit(0, kv[1].k.size(), [&](const uint8_t* p, size_t n, size_t) {
            parts.push_back({p, n});
            return true;
        });
        const NodeCall c{index_, kNodeCallCellsRestore, 0, 0, 0, 0, positions};
        return node_call(c, parts.data(), parts.size(), nullptr, 0, nullptr, nullptr);
    }
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    if (kv.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    auto check_one = [&](size_t idx, int64_t stride) {
        return kv[idx].format == kCellFormat && kv[idx].cells == positions && kv[idx].head_dim == stride &&
               kv[idx].k.size() >= (size_t) positions * (size_t) stride;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!check_one(i, kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !check_one(kv_layers_.size(), idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!check_one(0, cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
    }
    cells_valid_ = 0;
    auto load_one = [&](size_t idx, uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
        if (!kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
                if (core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                if (!m_.tp2() || ptr != cells_) return true;
                bool ok1 = false;
                m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
                return ok1;
            }))
            return {model::Status::Error, std::string("mistral5: writing the ") + what + " back failed"};
        return {};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (model::Result r = load_one(i, kv_layers_[i], kv_layer_cs_[i], "cells"); !r.ok()) return r;
        if (idx_cells_)
            if (model::Result r = load_one(kv_layers_.size(), idx_cells_, idx_cs_, "indexer cells"); !r.ok()) return r;
        cells_valid_ = positions;
        return {};
    }
    if (model::Result r = load_one(0, cells_, cs_, "cells"); !r.ok()) return r;
    cells_valid_ = positions;
    return {};
}

// A node's own image of a parked conversation back into its cells.
model::Result Session::restore_local(const core::ConversationKv& k, int64_t positions) {
    if (k.format != kCellFormat || k.cells != positions || k.head_dim != cs_ || k.k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!k.k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2() || !kv_layers_.empty()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !src->kv_layers_.empty() ||
        positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_ || !cells_ || !src->cells_ || !pk_.usable() || !src->pk_.usable())
        return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    const auto& src = static_cast<const Session&>(from);
    const core::OnDevice on(m_.device());
    std::string err;
    core::CellCopyPlan plan;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), side_);
    plan.add_stream(m_.device(), src.stream_);
    plan.add_stream(m_.device(), src.side_);
    if (positions > 0)
        plan.contiguous(cells_, src.cells_, (size_t) positions * (size_t) cs_, m_.device(), stream_, src.stream_);
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "mistral5: " + err};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}

// anaelith graft (tools only): the kept states, the cells and the scan probe, in and out.
bool Session::graft_state(float* host, bool to_host) {
    std::string err;
    if (!settle(win_pos_ + win_rows_, err)) return false;
    cudaStreamSynchronize(stream_);
    return cudaMemcpy(to_host ? host : gs_, to_host ? gs_ : host, gs_floats_ * 4, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess;
}

bool Session::graft_cells(uint8_t* host, int64_t pos, int64_t n, bool to_host) {
    if (!to_host && !ensured(pos + n).ok()) return false;
    cudaStreamSynchronize(stream_);
    uint8_t* const d = cells_ + (size_t) pos * (size_t) cs_;
    // a granule at a time: the range is mapped in pieces, which one copy may not cross
    const size_t total = (size_t) n * (size_t) cs_, step = 2u << 20;
    const size_t first = (size_t) d % step ? step - (size_t) d % step : step;
    for (size_t at = 0, k = std::min(first, total); at < total; at += k, k = std::min(step, total - at))
        if (cudaMemcpy(to_host ? host + at : d + at, to_host ? d + at : host + at, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    return true;
}

void Session::hold_prompt(bool on) {
    if (on == hold_prompt_) return;
    hold_prompt_ = on;
    if (!master()) return;
    drop_ahead(__func__);
    const NodeCall c{index_, kNodeCallHold, on, 0, 0, 0, 0};
    (void) node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false);
}

void Session::set_adapter(uint64_t id) {
    if (m_.lora()) return set_lora(id == m_.lora_key());
    adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase;
}

void Session::set_lora(bool on) {
    if (on == lora_on_ || !m_.lora()) return;
    drop_ahead(__func__);
    lora_on_ = on;
    if (!master()) return;
    const NodeCall c{index_, kNodeCallLora, on, 0, 0, 0, 0};
    // no answer is waited for: what did not leave shows at the next frame, on the same link
    if (const model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false); !r.ok()) {
        stale_ = true;
        basalt::log::error("basalt node", "%s", r.message.c_str());
    }
}

void Session::cells_lost() {
    if (m_.node_role() == 0) return;   // one machine: the server drops the conversation itself
    stale_ = true;
    if (!master()) return;
    const NodeCall c{index_, kNodeCallLost, 0, 0, 0, 0, 0};
    (void) node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false);
}

// The cells of a stretch: this node's, then the worker's behind them (splice_bytes).
model::Result Session::cells_out(int64_t pos, int64_t n, uint8_t* host) {
    drop_ahead(__func__);
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (pos < 0 || pos + n > backed_ || !graft_cells(host, pos, n, true)) return {model::Status::Error, "mistral5: cannot copy the cells out"};
    if (!master()) return {};
    if (worker_running_bytes() < 0 || worker_cells_ <= 0) return {model::Status::Error, "mistral5: the worker did not say its cells' size"};
    const NodeCall c{index_, kNodeCallCellsOut, (int32_t) n, 0, 0, 0, pos};
    return node_call(c, nullptr, 0, host + (size_t) n * (size_t) cs_, (uint64_t) n * (uint64_t) worker_cells_, nullptr, nullptr);
}

// On two nodes the worker's go first, once this node has the room: refused there, nothing has moved anywhere.
model::Result Session::move_cells(const std::vector<CellMove>& moves) {
    if (moves.empty()) return {};
    drop_ahead(__func__);
    if (model::Result r = ensured(moves.back().to + moves.back().n); !r.ok()) return r;
    if (master()) {
        if (worker_running_bytes() < 0) return {model::Status::Refused, "mistral5: the worker did not say its cells' size"};
        std::vector<NodeMove> there;
        for (const CellMove& m : moves) there.push_back({m.from, m.to, m.n});
        const NodeCall c{index_, kNodeCallCellsMove, (int32_t) there.size(), 0, 0, 0, 0};
        const platform::LinkPart p{there.data(), there.size() * sizeof(NodeMove)};
        if (model::Result r = node_call(c, &p, 1, nullptr, 0, nullptr, nullptr); !r.ok()) {
            if (r.status != model::Status::Refused) cells_lost();
            return r;
        }
    }
    const core::CellsMoved r = core::cells_move(cells_, (size_t) cs_, moves, stream_);
    if (r == core::CellsMoved::Refused && !master()) return {model::Status::Refused, "mistral5: no room to move the cells"};
    if (r != core::CellsMoved::Done) {   // (a master refused here has moved the worker's)
        cells_lost();
        return {model::Status::Error, "mistral5: cannot move the cells"};
    }
    return {};
}

model::Result Session::cells_in(int64_t pos, int64_t n, const uint8_t* host) {
    drop_ahead(__func__);
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (model::Result r = ensured(pos + n); !r.ok()) return r;
    if (!graft_cells(const_cast<uint8_t*>(host), pos, n, false)) {
        cells_lost();
        return {model::Status::Error, "mistral5: cannot copy the cells in"};
    }
    if (!master()) return {};
    if (worker_cells_ <= 0) return {model::Status::Error, "mistral5: the worker did not say its cells' size"};
    const NodeCall c{index_, kNodeCallCellsIn, (int32_t) n, 0, 0, 0, pos};
    const platform::LinkPart p{host + (size_t) n * (size_t) cs_, (size_t) n * (size_t) worker_cells_};
    model::Result r = node_call(c, &p, 1, nullptr, 0, nullptr, nullptr);
    if (!r.ok()) cells_lost();
    return r;
}

bool Session::graft_probe(const float* p0, const float* p1) {
    const float* const p[2] = {p0, p1};
    cudaStreamSynchronize(stream_);
    for (int i = 0; i < 2; ++i) {
        if (!p[i]) {
            if (graft_p_[i]) cudaFree(graft_p_[i]);
            graft_p_[i] = nullptr;
            continue;
        }
        if (!graft_p_[i] && cudaMalloc((void**) &graft_p_[i], gs_floats_ * 4) != cudaSuccess) return false;
        if (cudaMemcpy(graft_p_[i], p[i], gs_floats_ * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    return true;
}

bool Session::graft_probe_read(float* p0, float* p1) {
    cudaStreamSynchronize(stream_);
    return graft_p_[0] && graft_p_[1] && cudaMemcpy(p0, graft_p_[0], gs_floats_ * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(p1, graft_p_[1], gs_floats_ * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// ---- the model's side: its sessions, and the room an idle one keeps

void Mistral5Model::register_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_.push_back(s);
}

void Mistral5Model::unregister_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    s->clear_idle_kept();
    sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
}

bool Mistral5Model::claim_idle_kv(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    if (!s->idle_kept()) return false;
    s->clear_idle_kept();
    return true;
}

uint64_t Mistral5Model::idle_kept_bytes(const Session* except, const Session* except2) const {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    uint64_t total = 0;
    for (const Session* s : sessions_) {
        if (s == except || s == except2) continue;
        total += s->idle_kept_pool_bytes();
    }
    return total;
}

bool Mistral5Model::reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                                    bool count_reservoir) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    bool freed_any = false;
    const auto satisfied = [&] {
        if (need_pool == UINT64_MAX) return false;
        if (need_pool > 0) {
            const std::lock_guard<std::mutex> plk(kv_pool_[0].mu);
            if (kv_pool_[0].pool.free() < need_pool) return false;
        }
        if (need_vram > 0 || keep_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!idle_kv_vram_satisfied(need_vram, keep_free, (uint64_t) free_b, kv_pool_[0].reservoir.free_bytes(),
                                        count_reservoir))
                return false;
        }
        return true;
    };
    for (Session* s : sessions_) {
        if (s == except || !s->idle_kept()) continue;
        if (idle_kv_stop_for_reservoir_floor(count_reservoir, need_pool, need_vram, keep_free,
                                              kv_pool_[0].reservoir.active(), kv_pool_[0].reservoir.owned_pages(),
                                              kv_pool_[0].reservoir.floor_pages()))
            break;
        if (satisfied()) break;
        if (s->release_idle_kv_locked() > 0) freed_any = true;
    }
    return freed_any;
}

}  // namespace basalt::models::mistral5
