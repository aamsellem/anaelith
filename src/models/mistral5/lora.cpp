// src/models/mistral5/lora.cpp - low-rank additions to the mixers' projections (BASALT_LORA=FILE, anaelith): a fine-tune that
// changes only the attentions' wq, wk, wv and wo runs beside the pack's own weights, whatever bits those are kept in, and a
// conversation has it or not (Session::set_adapter: it is the engine's unnamed adapter, id 0 the model without it). The file is tools/convert/mistral5_lora.py's: safetensors, with
//   blk.<sublayer>.{in,out}.a   U8, MXFP8 rows [parts x kLoraRank][width] (in: the parts of wq, wk and wv, in this order)
//   blk.<sublayer>.{in,out}.b   BF16 [outputs][kLoraRank], the parts' outputs one after another
// or, for a pack that already has such a change (an ablation W' = W - s D D^T W of every matrix that writes to the residual streams):
//   blk.<sublayer>.undo         F32 [width][kDirs] D, metadata `strength` s: without the change, each update y gets y + s / (1 - s) D D^T y
// A node of a two-node run reads its own blocks'.
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace basalt::models::mistral5 {

bool Mistral5Model::load_lora(const char* path, std::string& err) {
    const auto bad = [&](const std::string& why) {
        err = "BASALT_LORA " + std::string(path) + ": " + why;
        return false;
    };
    const std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path, "rb"), std::fclose);
    if (!f) return bad("cannot open");
    uint64_t head = 0;
    if (std::fread(&head, 8, 1, f.get()) != 1 || head < 2 || head > (16u << 20)) return bad("not a safetensors file");
    std::string text((size_t) head, '\0');
    core::Json j;
    if (std::fread(text.data(), 1, text.size(), f.get()) != text.size() || !core::parse_json(text.data(), text.size(), j, err))
        return bad("a broken header " + err);
    const core::Json* meta = j.get("__metadata__");
    const auto word = [&](const char* k) {
        const core::Json* m = meta ? meta->get(k) : nullptr;
        return m && m->is_string() ? m->s : std::string();
    };
    if (word("format") != "mistral5-lora 1" || word("id").empty()) return bad("not written by tools/convert/mistral5_lora.py");
    std::vector<uint8_t> host;
    uint64_t bytes = 0;
    int found = 0;
    // `room`: the bytes on the card, zeros past the file's
    const auto read = [&](const std::string& name, uint64_t want, uint64_t room) -> void* {
        const core::Json* t = j.get(name);
        const core::Json* at = t ? t->get("data_offsets") : nullptr;
        if (!at || at->items.size() != 2 || at->items[1].u64() - at->items[0].u64() != want) {
            (void) bad(name + " is not " + std::to_string(want) + " bytes");
            return nullptr;
        }
        host.assign((size_t) room, 0);
        void* p = nullptr;
        if (fseeko(f.get(), (off_t) (8 + head + at->items[0].u64()), SEEK_SET) != 0 || std::fread(host.data(), 1, (size_t) want, f.get()) != want)
            (void) bad("cannot read " + name);
        else if (!(p = device_buf(room)))
            (void) bad("out of device memory loading " + name);
        else if (cudaMemcpy(p, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            (void) bad("cannot copy " + name), p = nullptr;
        else
            bytes += room;
        return p;
    };
    const auto pair = [&](const std::string& name, int64_t K, const LoraParts& parts, LoraPair& l) {
        if (!j.get(name + ".a")) return true;   // this projection is the model's own
        const uint64_t row = (uint64_t) (K / 128) * 132, bb = (uint64_t) parts.ends[parts.n - 1] * kLoraRank * 2;
        const void* a = read(name + ".a", (uint64_t) parts.n * kLoraRank * row, kLoraCols * row);
        const void* b = a ? read(name + ".b", bb, bb) : nullptr;
        if (!b) return false;
        l.a = {static_cast<const uint8_t*>(a), kLoraCols, K};
        l.b = static_cast<const uint16_t*>(b);
        l.parts = parts;
        ++found;
        return true;
    };
    const Geometry& g = pack_.geo;
    const GdpShape& s = g.gdp;
    const int q = s.heads * kGdpK, k = s.heads * s.n * kGdpK, v = s.heads * s.n * kGdpV, sq = g.n_head * g.head_dim;
    if (q + k + v != (int) s.conv_cols()) return bad("a DeltaProduct of another layout");
    for (BlockWeights& w : blocks_[0]) {
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        if (w.b.kind == Kind::Gdp) {
            if (!pair(b + "in", g.n_embd, {3, {q, q + k, q + k + v}}, w.gdp.add_in) || !pair(b + "out", s.out_cols(), {1, {g.n_embd}}, w.gdp.add_out)) return false;
        } else if (w.b.kind == Kind::Sdsa) {
            if (!pair(b + "in", g.n_embd, {3, {sq, sq + g.head_dim, sq + 2 * g.head_dim}}, w.sdsa.add_in) ||
                !pair(b + "out", sq, {1, {g.n_embd}}, w.sdsa.add_out))
                return false;
        }
    }
    if (const std::string sw = word("strength"); !sw.empty()) {   // y = W' x has 1 - s of the original's part along D
        const float s1 = (float) std::atof(sw.c_str());
        if (!(s1 > 0.f) || s1 == 1.f) return bad("a strength of " + sw + " cannot be put back");
        for (BlockWeights& w : blocks_[0]) {
            const std::string name = "blk." + std::to_string(w.b.layer) + ".undo";
            if (!j.get(name)) continue;
            const uint64_t n = (uint64_t) g.n_embd * kDirs * 4;
            if (!(w.undo = static_cast<const float*>(read(name, n, n)))) return false;
            w.undo_c = s1 / (1.f - s1);
            ++found;
        }
    }
    if (found == 0) return bad("nothing for this model's blocks");
    bool adds = false;
    for (const BlockWeights& w : blocks_[0]) adds = adds || w.gdp.add_in.b || w.gdp.add_out.b || w.sdsa.add_in.b || w.sdsa.add_out.b;
    if (adds && !(lora_rows_ = static_cast<float*>(device_buf((uint64_t) PromptPath::kMaxChunk * kLoraCols * 4)))) return bad("out of device memory");
    if (const char* d = std::getenv("BASALT_LORA_DEFAULT"); d != nullptr && *d) {
        if (std::strcmp(d, "on") != 0 && std::strcmp(d, "off") != 0) return bad("BASALT_LORA_DEFAULT is on or off");
        lora_default_ = std::strcmp(d, "on") == 0;
    }
    lora_id_ = word("id");
    lora_key_ = 1469598103934665603ull;   // FNV-1a of the id, never 0
    for (const char c : lora_id_) lora_key_ = (lora_key_ ^ (uint8_t) c) * 1099511628211ull;
    lora_key_ |= 1;
    weight_bytes_ += bytes;
    basalt::log::info("basalt mistral5", "low-rank changes: %s (%s), %d matrices or blocks here, %.0f MiB; a request that does not say runs %s them",
                      word("name").c_str(), lora_id_.c_str(), found, (double) bytes / (1 << 20), lora_default_ ? "with" : "without");
    return true;
}

}  // namespace basalt::models::mistral5
