// src/models/qwen4exp/serve/slot_splice.cpp - a slot's conversation changed in its middle (session_request_splice.cpp): the cells
// behind the change move to their new positions on the card, and what a read in the middle would spoil past its end stays.
//
// A QSA layer holds a cell's K and V (its key rotated by its position) and, for each block of four cells, a pooled row the
// attention chooses blocks by; kernels/qsa_shift.hpp moves both. The row of the block a position stands in is a spare while it
// stands there (the sequence's first key), written by a restore and by a read's last complete block. In the middle of a conversation that row is a
// later cell's: it is put aside before and back once the position has left it (keep_*).
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_shift.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;
using basalt::kernels::QsaRowMix;
using basalt::kernels::QsaTurn;

namespace {
constexpr int64_t kHopCells = 2048;   ///< cells of one layer moved at a time
constexpr int64_t kBand = 64;         ///< cells kept past a read's end: a window's rows may reach there

basalt::kernels::QsaShiftPools pools_of(const basalt::core::QsaState& st) {
    return {st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table};
}
}  // namespace

// One card, INT8 cells in its memory, no MTP draft layer (its cells are its own), no rope scaling.
bool Engine::splices_cells() const {
    if (!stages.empty() || tp.active || multi_gpu || o.node_on() || draft_cells() || dm_on || g.n_qsa_layers() == 0 || ss.qsa_alloc == 0) return false;
    const basalt::core::QsaState& st = ss.qsa_states[ss.qsa_ord0];
    return st.kv_int8 && !st.kv_rot && !st.kv_hybrid && !st.kv_q4 && !st.kv_k8v5 && st.kv_mode == 0 && st.kv_disk == nullptr &&
           g.idx_key_dim == 128 && basalt::kernels::rope_scaling().type == basalt::kernels::RopeScalingType::None;
}

basalt::kernels::QsaShapes Engine::splice_shapes() const {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head_kv = g.n_head_kv, s.head_dim = g.head_dim, s.idx_dim = g.idx_key_dim;
    return s;
}

// Every stream idle: the slot's cells may be read and written.
bool Engine::slot_still(int b, const char* what, std::string& e) {
    solo_leave(e);
    return e.empty() && slot_kv_usable_all(b, e) && pipe_land(e) && commit_settle(e) && ver.wait_commit(e) && cards_idle(what, e);
}

namespace {
struct Scratch {   // device memory for one hop
    void* p = nullptr;
    explicit Scratch(size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr, (void) cudaGetLastError();
    }
    ~Scratch() { if (p) cudaFree(p); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};
}  // namespace

Result Engine::slot_move_cells(int b, const std::vector<basalt::model::ModelSession::CellMove>& moves) {
    if (moves.empty()) return {};
    std::string e;
    if (!slot_still(b, "moving cells", e)) return {Status::Error, e};
    if (const Result r = slot_kv_back(b, moves.back().to + moves.back().n); !r.ok()) return r;
    // no page of the changed part stays shared with another slot: the reads that follow write there, and a restore gives shared pages up
    if (const Result r = privatize_slot(b, std::min(moves.front().from, moves.front().to)); !r.ok()) return r;
    const basalt::kernels::QsaShapes s = splice_shapes();
    const int64_t R = s.idx_block, cell = basalt::kernels::qsa_shift_cell_bytes(s), row = s.idx_dim * 4;
    const Scratch hop((size_t) std::max(kHopCells * cell, kHopCells * row));
    if (!hop.p) return {Status::Refused, "qwen4exp: no room to move the cells"};
    basalt::core::SessionState& u = slot_state(b);
    const double base = basalt::kernels::rope_scaling().freq_base;
    static const int blend = [] {   // for measurements: 1 the two old rows weigh the same, 2 the nearer one alone
        const char* v = std::getenv("BASALT_SPLICE_ROWS");
        return v && *v ? std::atoi(v) : 0;
    }();
    const auto one = [&](const basalt::model::ModelSession::CellMove& m) {
        const int64_t delta = m.to - m.from;
        const QsaTurn turn = basalt::kernels::qsa_turn(delta, base);
        QsaRowMix mix = basalt::kernels::qsa_row_mix(delta, R, base);
        if (blend == 1 && mix.wb > 0) mix.wa = mix.wb = 0.5f;
        if (blend == 2 && mix.wb > 0) (mix.wa >= mix.wb ? mix.wb : mix.wa) = 0.0f;
        if (mix.wa == 0.0f) ++mix.first, mix.a = mix.b, mix.wa = 1.0f, mix.wb = 0.0f;
        const auto each = [&](int64_t n, const auto& piece) {   // the pieces in the order that overwrites none still to move
            for (int64_t at = 0; at < n; at += kHopCells) {
                const int64_t k = std::min(kHopCells, n - at);
                piece(delta < 0 ? at : n - at - k, k);
            }
        };
        const int64_t r0 = m.to / R, r1 = (m.to + m.n) / R;   // the last block is the next read's to finish
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            each(m.n, [&](int64_t at, int64_t k) {
                basalt::kernels::qsa_cells_lift(pools_of(st), m.from + at, k, &turn, s, hop.p, main_cs);
                basalt::kernels::qsa_cells_drop(pools_of(st), m.to + at, k, s, hop.p, main_cs);
            });
            each(r1 - r0, [&](int64_t at, int64_t k) {
                basalt::kernels::qsa_rows_lift(st.idx_pooled, st.idx_pooled_stride, r0 + at, k, &mix, (float*) hop.p, main_cs);
                basalt::kernels::qsa_rows_drop(st.idx_pooled, st.idx_pooled_stride, r0 + at, k, (const float*) hop.p, main_cs);
            });
        }
    };
    // the ones that go up, from the last; the ones that go down, from the first (core/cells_move.hpp)
    for (size_t i = moves.size(); i-- > 0;)
        if (moves[i].to > moves[i].from) one(moves[i]);
    for (const auto& m : moves)
        if (m.to < m.from) one(m);
    if (cudaStreamSynchronize(main_stream) != cudaSuccess)
        return {Status::Error, std::string("qwen4exp: moving the cells: ") + cudaGetErrorString(cudaGetLastError())};
    return {};
}

// A stretch's bytes on the host: a layer's cells, then the pooled rows of the blocks that end inside it.
size_t Engine::slot_splice_bytes(int64_t n) const {
    const basalt::kernels::QsaShapes s = splice_shapes();
    return (size_t) ss.qsa_alloc * (size_t) (n * basalt::kernels::qsa_shift_cell_bytes(s) + (n / s.idx_block + 1) * s.idx_dim * 4);
}

Result Engine::slot_host_cells(int b, int64_t pos, int64_t n, uint8_t* host, bool to_host) {
    std::string e;
    if (!slot_still(b, "copying cells", e)) return {Status::Error, e};
    const basalt::kernels::QsaShapes s = splice_shapes();
    const int64_t cell = basalt::kernels::qsa_shift_cell_bytes(s), row = s.idx_dim * 4, r0 = pos / s.idx_block, rows = (pos + n) / s.idx_block - r0;
    const Scratch hop((size_t) std::max(std::min(n, kHopCells) * cell, std::min(rows, kHopCells) * row));
    if (!hop.p) return {Status::Error, "qwen4exp: no room to copy the cells"};
    const size_t stride = slot_splice_bytes(n) / (size_t) ss.qsa_alloc;
    basalt::core::SessionState& u = slot_state(b);
    bool ok = true;
    const auto copy = [&](uint8_t* at, int64_t bytes) {
        ok = ok && cudaMemcpyAsync(to_host ? at : hop.p, to_host ? hop.p : at, (size_t) bytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,
                                   main_stream) == cudaSuccess;
    };
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        uint8_t* const at = host + (size_t) j * stride;
        for (int64_t i = 0; ok && i < n; i += kHopCells) {
            const int64_t k = std::min(kHopCells, n - i);
            if (to_host) basalt::kernels::qsa_cells_lift(pools_of(st), pos + i, k, nullptr, s, hop.p, main_cs);
            copy(at + i * cell, k * cell);
            if (!to_host) basalt::kernels::qsa_cells_drop(pools_of(st), pos + i, k, s, hop.p, main_cs);
        }
        for (int64_t i = 0; ok && i < rows; i += kHopCells) {
            const int64_t k = std::min(kHopCells, rows - i);
            if (to_host) basalt::kernels::qsa_rows_lift(st.idx_pooled, st.idx_pooled_stride, r0 + i, k, nullptr, (float*) hop.p, main_cs);
            copy(at + n * cell + i * row, k * row);
            if (!to_host) basalt::kernels::qsa_rows_drop(st.idx_pooled, st.idx_pooled_stride, r0 + i, k, (const float*) hop.p, main_cs);
        }
    }
    ok = cudaStreamSynchronize(main_stream) == cudaSuccess && ok;
    if (!ok) return {Status::Error, std::string("qwen4exp: copying the cells: ") + cudaGetErrorString(cudaGetLastError())};
    return {};
}

// The state just restored was made after `from` tokens and stands after `to`: the raw indexer keys of the block being filled lie by
// their place in it. Of the last four cells the state holds three: the one that ended a block is stood for by the cell before it.
Result Engine::slot_shift_state(int b, int64_t from, int64_t to) {
    std::string e;
    const int64_t R = basalt::kernels::qsa_real_shapes().idx_block, D = g.idx_key_dim, open = to % R;
    if (from % R == open || open == 0) return {};
    if (!slot_still(b, "shifting the state", e)) return {Status::Error, e};
    basalt::core::SessionState& u = slot_state(b);
    std::vector<float> old((size_t) ((R - 1) * D)), now(old.size(), 0.0f);
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        if (cudaMemcpy(old.data(), st.idx_tail, old.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {Status::Error, "qwen4exp: reading the indexer's tail failed"};
        for (int64_t i = 0; i < open; ++i) {
            const int64_t c = from - open + i;
            if (c < 0) continue;
            const int64_t at = c % R == R - 1 ? R - 2 : c % R;
            std::copy_n(old.data() + at * D, D, now.data() + i * D);
        }
        if (cudaMemcpy(st.idx_tail, now.data(), now.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "qwen4exp: writing the indexer's tail failed"};
    }
    return {};
}

// ---- reads in the middle of a conversation
Engine::KeptCells* Engine::kept(int b) {
    return b >= 0 && (size_t) b < kept_.size() && kept_[(size_t) b].end > 0 ? &kept_[(size_t) b] : nullptr;
}

Result Engine::keep_cells(int b, int64_t end) {
    if (kept_.size() <= (size_t) b) kept_.resize((size_t) b + 1);
    KeptCells& k = kept_[(size_t) b];
    if (end <= 0) {
        Result r;
        if (k.end > 0) r = keep_leave(b);
        if (k.dev) cudaFree(k.dev);
        k = {};
        return r;
    }
    if (!k.dev) {
        const basalt::kernels::QsaShapes s = splice_shapes();
        const int64_t bytes = ss.qsa_alloc * (kBand * basalt::kernels::qsa_shift_cell_bytes(s) + 2 * s.idx_dim * 4);
        if (cudaMalloc(&k.dev, (size_t) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            k = {};
            return {Status::Refused, "qwen4exp: no room to keep the cells past a read"};
        }
    }
    k.end = end, k.row = -1;
    return {};
}

// The row put aside: two of them, the one of the block the position stands in and the one of the block a read ends in.
void Engine::keep_row(int b, int64_t row, int which, bool back) {
    KeptCells& k = kept_[(size_t) b];
    basalt::core::SessionState& u = slot_state(b);
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        float* const at = static_cast<float*>(k.dev) + (2 * j + which) * g.idx_key_dim;
        if (back) basalt::kernels::qsa_rows_drop(st.idx_pooled, st.idx_pooled_stride, row, 1, at, main_cs);
        else basalt::kernels::qsa_rows_lift(st.idx_pooled, st.idx_pooled_stride, row, 1, nullptr, at, main_cs);
    }
}

void Engine::keep_band(int b, int64_t pos, bool back) {
    KeptCells& k = kept_[(size_t) b];
    const int64_t n = std::min(kBand, k.end - pos);
    const basalt::kernels::QsaShapes s = splice_shapes();
    const int64_t bytes = kBand * basalt::kernels::qsa_shift_cell_bytes(s);
    uint8_t* const at = static_cast<uint8_t*>(k.dev) + ss.qsa_alloc * 2 * s.idx_dim * 4;
    basalt::core::SessionState& u = slot_state(b);
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::kernels::QsaShiftPools p = pools_of(u.qsa_states[u.qsa_ord0 + j]);
        if (back) basalt::kernels::qsa_cells_drop(p, pos, n, s, at + j * bytes, main_cs);
        else basalt::kernels::qsa_cells_lift(p, pos, n, nullptr, s, at + j * bytes, main_cs);
    }
}

Result Engine::keep_done() {
    if (cudaStreamSynchronize(main_stream) == cudaSuccess) return {};
    return {Status::Error, std::string("qwen4exp: keeping the cells past a read: ") + cudaGetErrorString(cudaGetLastError())};
}

// The position goes elsewhere: the block it stood in has its row again.
Result Engine::keep_leave(int b) {
    KeptCells* const k = kept(b);
    if (!k || k->row < 0) return {};
    std::string e;
    if (!slot_still(b, "keeping cells", e)) return {Status::Error, e};
    keep_row(b, std::exchange(k->row, -1), 0, true);
    return keep_done();
}

// A restore puts the position at `pos`, whose block's row it is about to overwrite.
Result Engine::keep_arrive(int b, int64_t pos) {
    KeptCells* const k = kept(b);
    if (!k) return {};
    if (const Result r = privatize_slot(b, pos); !r.ok()) return r;   // (a restore would give up shared pages past it)
    if (pos >= k->end) return {};
    std::string e;
    if (!slot_still(b, "keeping cells", e)) return {Status::Error, e};
    k->row = pos / basalt::kernels::qsa_real_shapes().idx_block;
    keep_row(b, k->row, 0, false);
    return keep_done();
}

// Before a read of [pos, end), and after it (`done`: where it stopped, `end` unless it was given up).
Result Engine::keep_before(int b, int64_t pos, int64_t end, bool may_stop) {
    KeptCells* const k = kept(b);
    if (!k || end >= k->end) return {};
    std::string e;
    if (!slot_still(b, "keeping cells", e)) return {Status::Error, e};
    const int64_t R = basalt::kernels::qsa_real_shapes().idx_block;
    if (end / R != k->row) keep_row(b, end / R, 1, false);
    keep_band(b, end, false);
    k->rows.clear();
    if (may_stop && end / R > pos / R) {   // a read given up leaves the spare row where it stopped
        const basalt::core::SessionState& u = slot_state(b);
        const int64_t n = end / R - pos / R, row = g.idx_key_dim * 4;
        k->rows.resize((size_t) (u.qsa_alloc * n * row));
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2DAsync(k->rows.data() + (size_t) (j * n * row), (size_t) row, st.idx_pooled + (size_t) (pos / R) * st.idx_pooled_stride,
                                  (size_t) st.idx_pooled_stride * 4, (size_t) row, (size_t) n, cudaMemcpyDeviceToHost, main_stream) != cudaSuccess)
                return {Status::Error, "qwen4exp: keeping the pooled rows failed"};
        }
    }
    return keep_done();
}

Result Engine::keep_after(int b, int64_t pos, int64_t end, int64_t done) {
    KeptCells* const k = kept(b);
    if (!k) return {};
    const int64_t R = basalt::kernels::qsa_real_shapes().idx_block;
    if (end >= k->end) {
        if (done / R > k->row) k->row = -1;   // the read finished the block it began in
        return {};
    }
    std::string e;
    if (!slot_still(b, "keeping cells", e)) return {Status::Error, e};
    keep_band(b, end, true);
    if (done < end) {
        // The rows from where it stopped on are the old ones again, but for the one its position stands in
        const basalt::core::SessionState& u = slot_state(b);
        const int64_t first = pos / R, n = end / R - first, from = done / R, row = g.idx_key_dim * 4;
        for (int64_t j = 0; !k->rows.empty() && from < end / R && j < u.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2DAsync(st.idx_pooled + (size_t) from * st.idx_pooled_stride, (size_t) st.idx_pooled_stride * 4,
                                  k->rows.data() + (size_t) ((j * n + from - first) * row), (size_t) row, (size_t) row, (size_t) (end / R - from),
                                  cudaMemcpyHostToDevice, main_stream) != cudaSuccess)
                return {Status::Error, "qwen4exp: putting the pooled rows back failed"};
        }
        if (end / R != k->row) keep_row(b, end / R, 1, true);
        if (from > first) k->row = -1;
        return keep_done();
    }
    if (end / R != k->row) {   // the spare row stays while the position does
        k->row = end / R;
        basalt::core::SessionState& u = slot_state(b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            float* const at = static_cast<float*>(k->dev) + 2 * j * g.idx_key_dim;
            if (cudaMemcpyAsync(at, at + g.idx_key_dim, (size_t) g.idx_key_dim * 4, cudaMemcpyDeviceToDevice, main_stream) != cudaSuccess)
                return {Status::Error, "qwen4exp: keeping a pooled row failed"};
        }
    }
    return keep_done();
}

// A read from position 0 inside a conversation that stays: a new sequence's running state, the cells as they are.
Result Engine::slot_zero_running(int b) {
    std::string e;
    if (const Result r = privatize_slot(b, 0); !r.ok()) return r;
    // (a solo window at position 0 asks for this with its session bound, and stays so)
    if (!slot_kv_usable_all(b, e) || !pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || !cards_idle("zeroing", e)) return {Status::Error, e};
    if (ver.fold_on() && !ver.fold_zero_check(b, e)) return {Status::Error, e};
    basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return {Status::Error, e};
    bool ok = cudaMemsetAsync(u.gdn_state, 0, z.gdn, main_stream) == cudaSuccess;
    if (u.ple_hist) ok = cudaMemsetAsync(u.ple_hist, 0, z.ple, main_stream) == cudaSuccess && ok;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        ok = ok && cudaMemsetAsync(st.idx_tail, 0, z.tail, main_stream) == cudaSuccess && cudaMemsetAsync(st.idx_dead, 0, z.dead, main_stream) == cudaSuccess;
    }
    ok = cudaStreamSynchronize(main_stream) == cudaSuccess && ok;
    u.ple_prev[0] = u.ple_prev[1] = -1, u.ple_token = -1;
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) solo_bound_->ple_prev[0] = solo_bound_->ple_prev[1] = -1, solo_bound_->ple_token = -1;
    ver.fold_zeroed(b, ok);
    if (!ok) return {Status::Error, std::string("zeroing slot ") + std::to_string(b) + "'s running state: " + cudaGetErrorString(cudaGetLastError())};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
