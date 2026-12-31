// include/basalt/models/qwen4exp/kernels/qsa_shift.hpp - a conversation's stretch at another place of its session: a QSA layer's INT8
// K/V cells and its pooled indexer rows, lifted into a packed scratch and set down at their new positions.
//
// A key is rotated by its cell's position, so one that moves by `delta` turns by delta's angle and is rounded again (its first 64
// values, the rotated ones; the others and the values V move as they are). A pooled row stands for a block of four cells and is
// rotated by the first one's position: moved by whole blocks it turns too. Moved by a part of a block no row holds the new block's
// cells, so the rows are pooled again from the cells' own keys, kept outside the card (serve/indexer_keys.hpp).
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

/// Pooled rows [row, row + n), idx_dim floats each, turned by `turn` (null: as they are); and rows down.
void qsa_rows_lift(const float* pooled, int64_t stride, int64_t row, int64_t n, const QsaTurn* turn, float* out, void* stream);
void qsa_rows_drop(float* pooled, int64_t stride, int64_t row, int64_t n, const float* in, void* stream);

/// A cell's indexer key as it is kept: idx_dim (128) int8 codes, then their fp16 scale and two bytes of nothing.
constexpr int64_t kIdxKeyBytes = 132;
/// The raw keys of n cells (k_proj's rows, [n][idx_dim]) into `out`, device-visible memory.
void idx_keys_save(const float* raw, int64_t n, uint8_t* out, void* stream);
/// Keys for cells [cell, cell + n) out of the pooled rows of their blocks: each cell gets its block's mean, but for the length its norm took.
/// `gamma`: the indexer's k_norm weights.
void idx_keys_of_rows(const float* pooled, int64_t stride, const float* gamma, double freq_base, int64_t cell, int64_t n, uint8_t* out, void* stream);
/// The pooled rows [row, row + n) from the keys of cells [lo, hi) (keys[0] is cell lo's), as the indexer's append writes them; a block that
/// begins or ends outside is pooled from the cells it has.
void idx_rows_pool(const uint8_t* keys, int64_t lo, int64_t hi, const float* gamma, float eps, double freq_base, int64_t row, int64_t n,
                   float* pooled, int64_t stride, void* stream);

}  // namespace basalt::kernels
