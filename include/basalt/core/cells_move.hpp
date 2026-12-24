// include/basalt/core/cells_move.hpp - a cache's cells (position p's `cs` bytes at base + p * cs, mapped in pages) moved to other positions on
// the card, or between the card and the host: a stretch of a conversation whose place in the prompt changed.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

constexpr size_t kCellsPage = 2u << 20;   ///< one copy stays inside a page of this size at both ends (the pool's smallest mapping)

/// Refused: nothing was touched. Broken: some cells are moved.
enum class CellsMoved { Done, Refused, Broken };

/// Moves of (from, to, n) positions, in order in both and apart; the caller has backed every position.
template <class Move>
CellsMoved cells_move(uint8_t* base, size_t cs, const std::vector<Move>& moves, cudaStream_t st) {
    uint8_t* hop = nullptr;
    if (cudaMalloc((void**) &hop, kCellsPage) != cudaSuccess) {
        (void) cudaGetLastError();   // the read that follows looks at it
        return CellsMoved::Refused;
    }
    bool ok = true;
    // through the hop buffer: a short move overlaps itself
    const auto piece = [&](uint8_t* to, const uint8_t* from, size_t n) {
        ok = ok && cudaMemcpyAsync(hop, from, n, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
             cudaMemcpyAsync(to, hop, n, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    };
    const auto one = [&](const Move& m) {
        const uint8_t* from = base + (size_t) m.from * cs;
        uint8_t* to = base + (size_t) m.to * cs;
        size_t left = (size_t) m.n * cs;
        if (m.to < m.from) {   // towards the start: from the front
            while (left && ok) {
                const size_t n = std::min({left, kCellsPage - (size_t) from % kCellsPage, kCellsPage - (size_t) to % kCellsPage});
                piece(to, from, n), from += n, to += n, left -= n;
            }
        } else if (m.to > m.from) {
            from += left, to += left;
            while (left && ok) {
                const size_t a = (size_t) from % kCellsPage, b = (size_t) to % kCellsPage;
                const size_t n = std::min({left, a ? a : kCellsPage, b ? b : kCellsPage});
                from -= n, to -= n, left -= n, piece(to, from, n);
            }
        }
    };
    // the ones that go up, from the last; the ones that go down, from the first: none lands on cells still to move
    for (size_t i = moves.size(); i-- > 0;)
        if (moves[i].to > moves[i].from) one(moves[i]);
    for (const Move& m : moves)
        if (m.to < m.from) one(m);
    ok = cudaStreamSynchronize(st) == cudaSuccess && ok;
    cudaFree(hop);
    if (!ok) (void) cudaGetLastError();
    return ok ? CellsMoved::Done : CellsMoved::Broken;
}

/// The cells of [pos, pos + n) to or from `host`.
inline bool cells_host(uint8_t* base, size_t cs, int64_t pos, int64_t n, uint8_t* host, bool to_host) {
    uint8_t* d = base + (size_t) pos * cs;
    for (size_t left = (size_t) n * cs; left > 0;) {
        const size_t k = std::min(left, kCellsPage - (size_t) d % kCellsPage);
        if (cudaMemcpy(to_host ? host : d, to_host ? d : host, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        d += k, host += k, left -= k;
    }
    return true;
}

}  // namespace basalt::core
