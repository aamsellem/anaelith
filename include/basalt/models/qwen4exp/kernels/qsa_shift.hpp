// include/basalt/models/qwen4exp/kernels/qsa_shift.hpp - a conversation's stretch at another place of its session: a QSA layer's INT8
// K/V cells and its pooled indexer rows, lifted into a packed scratch and set down at their new positions.
//
// A key is rotated by its cell's position, so one that moves by `delta` turns by delta's angle and is rounded again (its first 64
// values, the rotated ones; the others and the values V move as they are). A pooled row stands for four cells and is rotated by its
// first one's position. Moved by whole blocks it turns too. By a part of a block no row holds the new block's four cells: the row
// is made of the two that hold them, each turned to the new place and weighed by the cells it brings (QsaRowMix). Rows only choose
// the blocks the attention reads; it reads the cells themselves.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The angles a key turns by when its position moves by `delta`: float64 on the host, as the rope tables are built.
struct QsaTurn {
    float c[32], s[32];
};
QsaTurn qsa_turn(int64_t delta, double freq_base);

/// The INT8 pools of a QSA layer: cell c in physical page table[c / page_size].
struct QsaShiftPools {
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    const int32_t* page_table = nullptr;
};

/// The bytes of one cell in the scratch.
inline int64_t qsa_shift_cell_bytes(const QsaShapes& s) { return s.n_head_kv * (2 * s.head_dim + 2 * (s.head_dim / 64) * 2); }

/// Cells [from, from + n) into `packed`, their keys turned by `turn` (null: as they are).
void qsa_cells_lift(const QsaShiftPools& p, int64_t from, int64_t n, const QsaTurn* turn, const QsaShapes& s, void* packed, void* stream);
/// Packed cells down at [to, to + n).
void qsa_cells_drop(const QsaShiftPools& p, int64_t to, int64_t n, const QsaShapes& s, const void* packed, void* stream);

/// The old rows a new pooled row is made of: row b + first, turned by `a` and weighed wa, and the one after it, by `b` and wb (0: none).
struct QsaRowMix {
    int64_t first = 0;
    float wa = 1.0f, wb = 0.0f;
    QsaTurn a, b;
};
/// The mix for cells that move by `delta` (idx_block 4 cells a row).
QsaRowMix qsa_row_mix(int64_t delta, int64_t block, double freq_base);

/// The rows of the new blocks [row, row + n) made of the pooled rows by `mix` (null: those rows as they are), idx_dim floats each.
void qsa_rows_lift(const float* pooled, int64_t stride, int64_t row, int64_t n, const QsaRowMix* mix, float* out, void* stream);
void qsa_rows_drop(float* pooled, int64_t stride, int64_t row, int64_t n, const float* in, void* stream);

}  // namespace basalt::kernels
