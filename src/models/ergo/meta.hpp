// src/models/ergo/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can check
// it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "models/ergo/pack.hpp"

#include <algorithm>
#include <string>

namespace basalt::models::ergo {

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v && v->is_num() ? v->u : 0;
}

/// The largest routed expert count of any layer (ergo.layer_expert_counts, else expert_count as one number or a list).
inline int64_t max_experts(const GgufFile& g) {
    const MetaValue* v = g.get("ergo.layer_expert_counts");
    if (!v) v = g.get("ergo.expert_count");
    if (!v) return 0;
    if (v->type != MetaType::ARRAY) return (int64_t) v->u;
    int64_t m = 0;
    for (const MetaValue& x : v->items) m = std::max(m, (int64_t) x.u);
    return m;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                          "attention.sliding_window", "expert_feed_forward_length", "expert_used_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    if (max_experts(g) == 0) return "missing ergo.expert_count";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = max_experts(g);
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::ergo
