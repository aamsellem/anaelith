// src/models/ergo/pack.hpp - the Ergo .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the tensor
// table, the experts layout (tools/convert/ergo_gguf.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::ergo {

inline constexpr const char* kArch = "ergo";

/// What the release's metadata says. Layers below n_dense are dense (an up/down MLP of width n_ff), the others route
/// n_used of their own n_expert[l] gate-less experts and add one shared expert. Window layers attend to the last
/// `window` positions with rotary positions; the others attend everywhere with no rotary positions.
struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0, n_dense = 0;
    int n_head = 0, n_kv = 0, head_dim = 0, window = 0;
    int n_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    float rms_eps = 1e-6f, rope_base = 1e6f, weights_scale = 1.f;
    bool weights_norm = false;
    int64_t context_length = 0;
    std::vector<int> n_expert;   ///< per layer (0 for a dense layer)
    std::vector<bool> swa;       ///< per layer: a window layer

    bool dense(int l) const { return l < n_dense; }
    int max_expert() const;
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

/// One MoE layer's experts in the experts section: n_expert blobs of blob_bytes, [up rows | down rows].
struct ExpertLayer {
    int up_type = 0, d_type = 0, n_expert = 0;
    uint64_t offset = 0, blob_bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;   ///< per layer (zeros for a dense layer)
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// The geometry from a pack's meta.gguf_kv; false with `err` when it is incomplete or one this engine does not run.
bool read_geometry(const core::Json& kv, Geometry& g, std::string& err);
/// The experts.layout text ("layer up_type d_type offset blob_bytes n_expert" lines) against the geometry; a routed
/// block it does not list holds no experts in this pack (n_expert 0: a node's pack of a two-node run).
bool read_layout(const std::string& text, const Geometry& g, std::vector<ExpertLayer>& out, std::string& err);
/// Opens the pack and fills `p`. False with `err` when it is not an Ergo pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::ergo
