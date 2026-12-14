// src/models/ergo/pack.cpp - reads the Ergo pack's meta section and experts layout.
#include "models/ergo/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::models::ergo {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

int Geometry::max_expert() const { return n_expert.empty() ? 0 : *std::max_element(n_expert.begin(), n_expert.end()); }

bool read_geometry(const Json& kv, Geometry& g, std::string& err) {
    std::string missing;
    auto k = [&](const char* s) {
        const Json* j = kv.get(std::string(kArch) + "." + s);
        if (!j && missing.empty()) missing = std::string(kArch) + "." + s;
        return j;
    };
    auto num = [&](const char* s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_dense = (int) num("leading_dense_block_count");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_ff_shexp = (int) num("expert_shared_feed_forward_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.rope_base = (float) num("rope.freq_base");
    g.weights_scale = (float) num_or(kv.get("ergo.expert_weights_scale"), 1.0);
    if (const Json* j = kv.get("ergo.expert_weights_norm")) g.weights_norm = j->b;
    g.context_length = (int64_t) num("context_length");
    g.swa = bools(k("attention.sliding_window_pattern"));
    const Json* counts = kv.get("ergo.layer_expert_counts");
    g.n_expert = ints(counts ? counts : k("expert_count"));
    if (g.n_expert.size() == 1 && g.n_layers > 1) g.n_expert.assign((size_t) g.n_layers, g.n_expert[0]);
    if (const Json* t = kv.get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (const Json* gate = kv.get("ergo.expert_gating_func"); gate && gate->is_number() && gate->num() != 2) {
        err = "ergo: expert_gating_func " + std::to_string((int) gate->num()) + " (this engine runs the sigmoid, 2)";
        return false;
    }
    if (!missing.empty()) {
        err = "meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || (int) g.n_expert.size() != g.n_layers || g.n_vocab <= 0 ||
        g.n_embd <= 0 || g.n_embd % 256 || g.window <= 0 || g.n_dense < 0 || g.n_dense > g.n_layers) {
        err = "meta.gguf_kv's ergo geometry is incomplete";
        return false;
    }
    if (g.n_kv < 1 || g.n_head % g.n_kv || g.head_dim % 32 || g.n_ff_exp % 256 || g.n_ff_shexp % 256 || g.n_ff % 256) {
        err = "an Ergo layout this engine does not run (whole key heads per query head, widths of 256s)";
        return false;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const int n = g.n_expert[(size_t) l];
        if (g.dense(l) ? n != 0 : (n < g.n_used || n > 256)) {
            err = "ergo: layer " + std::to_string(l) + " has " + std::to_string(n) + " experts (dense layers none, " +
                  "routed layers " + std::to_string(g.n_used) + " to 256)";
            return false;
        }
    }
    return true;
}

bool read_layout(const std::string& text, const Geometry& g, std::vector<ExpertLayer>& out, std::string& err) {
    out.assign((size_t) g.n_layers, ExpertLayer{});
    std::vector<bool> seen((size_t) g.n_layers, false);
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, ut, dt, n;
        unsigned long long off, by;
        if (!(ls >> l >> ut >> dt >> off >> by >> n) || l < 0 || l >= g.n_layers || seen[(size_t) l] || g.dense((int) l) ||
            n != g.n_expert[(size_t) l] || by == 0) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        out[(size_t) l] = {(int) ut, (int) dt, (int) n, off, by};
        seen[(size_t) l] = true;
    }
    // a pack made for one node of a two-node run holds the experts of its blocks only (tools/convert/ergo_span_pack.py):
    // a block it does not list reads as holding none, and a span that runs it is refused at load
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != kArch) {
        err = path + ": not an ergo pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    if (!read_geometry(*kv, p.geo, err)) {
        err = path + ": " + err;
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    return read_layout(std::string(text.begin(), text.end()), p.geo, p.experts, err);
}

}  // namespace basalt::models::ergo
