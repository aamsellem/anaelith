// tests/models/ergo/ergo_reference.hpp - Ergo's forward pass on the CPU, the plain way: every weight dequantized to
// float by ggml's row dequantizers, every sum in double. The parity anchor for the engine's kernels; its semantics are
// llama.cpp's (src/models/ergo.cpp and build_moe_ffn of the Ergo PRs): sandwich norms with residual scales, rotary
// positions (adjacent pairs) on window layers only, a sigmoid router whose bias picks the experts but not their
// weights, a per-expert RMS norm times its own row of ffn_post_exp_norm, and ReLU^2 everywhere.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "models/ergo/pack.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ergo_ref {

using basalt::models::ergo::Geometry;

/// A model whose tensors are read from a GGUF (the release's names), dequantized on first use.
class Reference {
public:
    /// `kv`: the geometry (read from the same GGUF's metadata by geometry_of). `layers`: how many to run (0: all).
    /// `pack` (optional): the routed experts are read from its experts section (the GGUF then needs none), one
    /// expert at a time, and the embedding a row at a time: the release's size fits in RAM that way.
    Reference(const basalt::GgufFile& f, const Geometry& g, int layers = 0,
              const basalt::models::ergo::Pack* pack = nullptr);

    /// Runs one token at position `pos` (positions in order from 0) and returns the hidden state after the last layer
    /// run (and fills `logits` when every layer ran and `logits` is not null).
    std::vector<double> step(int32_t token, std::vector<double>* logits = nullptr);

    /// Layer l's routing of the last token: the experts picked and their weights (after norm and scale).
    const std::vector<int>& picked(int l) const { return picked_[(size_t) l]; }
    const std::vector<double>& weights(int l) const { return weight_[(size_t) l]; }

private:
    const std::vector<float>& w(const std::string& name);
    std::vector<double> matvec(const std::string& name, const std::vector<double>& x, int64_t rows_from = 0,
                               int64_t rows = -1);
    std::vector<double> expert(const std::string& name, int e, const std::vector<double>& x);
    std::vector<double> norm(const std::vector<double>& x, const std::string& weight, int64_t row = 0);
    std::vector<double> ffn_relu2(const std::string& up, const std::string& down, const std::vector<double>& x);

    std::vector<float> rows(const basalt::TensorInfo& t, int64_t row0, int64_t n_rows);
    const basalt::GgufFile& f_;
    const basalt::models::ergo::Pack* pack_ = nullptr;
    Geometry g_;
    int layers_;
    int64_t pos_ = 0;
    std::map<std::string, std::vector<float>> cache_;
    std::vector<std::vector<double>> k_, v_;   ///< per layer: [pos][n_kv * head_dim]
    std::vector<std::vector<int>> picked_;
    std::vector<std::vector<double>> weight_;
};

/// The geometry from a GGUF's own metadata (the converter copies it into the pack unchanged).
bool geometry_of(const basalt::GgufFile& f, Geometry& g, std::string& err);

}  // namespace ergo_ref
