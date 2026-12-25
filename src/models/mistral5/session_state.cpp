// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/cells_move.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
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
        const uint64_t keep_free = kv_ensure_keep_free(tier->free_floor(), prompt_room, st);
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
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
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
    if (prompt_->began()) return 0;
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    const uint64_t after = free_b > grow ? free_b - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && free_b < t->free_floor() + grow) return t->free_floor() + grow - free_b;
    return 0;
}

void Session::kv_trim(int64_t positions) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    positions = std::max<int64_t>(positions, 0);
    if (master() && (backed_ > positions || worker_backed_ > positions)) {   // the worker's cells too (no answer)
        worker_backed_ = std::min(worker_backed_, positions);
        const NodeCall c{index_, kNodeCallKvTrim, 0, 0, 0, 0, positions};
        (void) node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false);
    }
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

void Session::kv_room_take() {
    if (prompt_->began()) return;
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts() || t->closed_wanted(0) == 0) return;
    const core::OnDevice on(m_.device());
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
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
    return pk_.fits_after(positions, m_.kv_pool(), other->pk_);
}

// The cells and the state are all on the main card (a second card holds experts only), so the INFO cards= line and
// basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's cached conversation too, which
// basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const { return {{m_.device(), pk_.backing()}}; }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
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
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0) + (master() && worker_running_ > 0 ? (size_t) worker_running_ : 0);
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
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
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
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    if (master()) {   // the worker's cells: a second image
        const NodeCall c{index_, kNodeCallCellsSave, 0, 0, 0, 0, positions};
        std::vector<uint8_t> raw;
        if (model::Result r = node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, true, &raw); !r.ok()) return r;
        core::ConversationKv w;
        w.format = kCellFormat + 1;
        w.page_size = 1;
        w.cells = positions;
        w.head_dim = positions > 0 ? (int64_t) (raw.size() / (size_t) positions) : 0;
        w.k.resize_for_overwrite(raw.size());
        if (!w.k.visit(0, raw.size(), [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, raw.data() + at, n);
                return true;
            }))
            return {model::Status::Error, "mistral5: keeping the worker's cells failed"};
        kv.push_back(std::move(w));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != (master() ? 2u : 1u)) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = restore_local(kv[0], positions); !r.ok() || !master()) return r;
    if (kv[1].format != kCellFormat + 1 || kv[1].cells != positions) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    std::vector<platform::LinkPart> parts;
    (void) kv[1].k.visit(0, kv[1].k.size(), [&](const uint8_t* p, size_t n, size_t) {
        parts.push_back({p, n});
        return true;
    });
    const NodeCall c{index_, kNodeCallCellsRestore, 0, 0, 0, 0, positions};
    return node_call(c, parts.data(), parts.size(), nullptr, 0, nullptr, nullptr);
}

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

model::Result Session::set_cvec(bool on) {
    if (on == lora_on_ || !m_.lora()) return {};
    drop_ahead(__func__);
    lora_on_ = on;
    if (!master()) return {};
    const NodeCall c{index_, kNodeCallLora, on, 0, 0, 0, 0};
    return node_call(c, nullptr, 0, nullptr, 0, nullptr, nullptr, false);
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

}  // namespace basalt::models::mistral5
