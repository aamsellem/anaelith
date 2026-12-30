// DeepSeek-V4.1-Flash adapter: registers the architecture, validates and describes the file from its
// `deepseek41.*` metadata, and loads the pack into a DsModel.
#include "models/deepseek41/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/program/options.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/platform/node_link.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kNodeCut = 20;   // a two-node run's cut: the last layer whose compressed rows the layers above read
constexpr float kRoutePriorBare = 0.1f;   // --route-prior alone: on the biased score, which runs about 0.5 to 3

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "deepseek41"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // the routing order of the experts, and the drafter's ranking of each stage's experts (one for every pack)
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key == "deepseek41-40x384") return {key + ".prof", dspark_ranking_file()};
        return {dspark_ranking_file()};
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<DsModel>(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        // the Engram table; its row geometry comes from the pack's meta.engram
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 256, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "deepseek"}; }

    // <｜DSML｜ calls>, <｜DSML｜ invoke name="N">, <｜DSML｜ parameter name="P" string="true|false">
    program::grammar::ToolForm tool_form() const override {
        const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        program::grammar::ToolForm f;
        f.call_open = "<" + dsml + " calls>\n";
        f.call_close = "\n</" + dsml + " calls>";
        f.fn_open = "<" + dsml + " invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</" + dsml + " invoke>";
        f.fn_close_empty = "\n" + f.fn_close;   // the template's call with no parameter: ">\n\n</invoke>"
        f.param_open = "<" + dsml + " parameter name=\"";
        f.param_mid_text = "\" string=\"true\">";
        f.param_mid_value = "\" string=\"false\">";
        f.param_close = "</" + dsml + " parameter>\n";
        f.text_end = "</" + dsml + " parameter>";
        f.calls_share_block = true;
        f.trigger = "<" + dsml + " calls>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"joyai-llm", pretok_joyai}; }
    // GGUF-converted packs may name the same split `deepseek-v3` or `deepseek3`
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"deepseek-v3", pretok_joyai}, {"deepseek3", pretok_joyai}};
    }

    /// Peer: the second cards hold experts, each a contiguous block of layers. Split: the layers divide between two cards.
    int max_slots() const override { return kMaxRows; }   // one row each of a batch window
    // the compressed caches always back from each card's pool (--kv-pool full|N holds a floor of it)
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a prompt reads on the serving thread with the windows between its chunks (Session::prefill_beside_rows)
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }   // peer/split; peer_ada: prefill_ffn.cu builds for sm_89
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { DsModel::plan_memory(ask, out); }


    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int& code) const override {
        using model::Flag;
        const std::string v = value.text != nullptr ? value.text : "";
        switch (row.id) {
        case Flag::ple_row_cache: o.engram_cache_rows = value.number; break;
        case Flag::draft_experts: o.draft_experts = (int) value.number; break;
        // anaelith: a long prompt's stops every N fresh tokens (request_prefill.cpp)
        case Flag::prompt_cache_every: o.prompt_cache_stride = value.number; break;
        // anaelith: a two-node run (docs/architecture/two-node.md). The model and its sessions read the run from the
        // environment (BASALT_NODE_ROLE, _CUT, _PEER, _LISTEN, _CHAIN, _PIPE), which a flag sets over.
        case Flag::node_role: ::setenv("BASALT_NODE_ROLE", v.c_str(), 1); break;
        // anaelith: a decode window's prior by where the reply stands, read by the sessions (Session::route_phases)
        case Flag::route_prior_tools:
        case Flag::route_prior_answer: {
            char* end = nullptr;
            const double x = std::strtod(v.c_str(), &end);
            if (v.empty() || end == v.c_str() || *end != '\0' || !(x >= 0.0 && x <= 16.0)) {
                basalt::log::error("basalt deepseek41", "%s %s: a number in [0, 16]", row.name, v.c_str());
                code = 2;
            }
            ::setenv(row.id == Flag::route_prior_tools ? "BASALT_ROUTE_PRIOR_TOOLS" : "BASALT_ROUTE_PRIOR_ANSWER", v.c_str(), 1);
            break;
        }
        case Flag::node_peer:
        case Flag::node_listen: {
            const bool peer = row.id == Flag::node_peer;
            std::string host;
            int port = 0;
            if (!platform::parse_host_port(v, host, port)) {
                basalt::log::error("basalt deepseek41", "%s %s: %s", row.name, v.c_str(),
                                   peer ? "HOST:PORT, the worker's address" : "ADDR:PORT, where the worker listens");
                code = 2;
            }
            ::setenv(peer ? "BASALT_NODE_PEER" : "BASALT_NODE_LISTEN", v.c_str(), 1);
            break;
        }
        case Flag::node_cut:
            if (value.number != kNodeCut) {
                basalt::log::error("basalt deepseek41", "--node-cut %lld: a two-node run of this model cuts before layer %d (the "
                                   "layers above read that layer's compressed rows)", (long long) value.number, kNodeCut);
                code = 2;
            }
            ::setenv("BASALT_NODE_CUT", std::to_string(value.number).c_str(), 1);
            break;
        case Flag::node_chain: ::setenv("BASALT_NODE_CHAIN", v == "on" ? "1" : "0", 1); break;
        case Flag::node_pipe: ::setenv("BASALT_NODE_PIPE", v == "on" ? "1" : v == "auto" ? "2" : "0", 1); break;
        default: return false;
        }
        return true;
    }

    model::KvFormats kv_formats() const override { return {{"fp8"}, {"fp16"}}; }

    // A context the pack refuses is refused with the flags, before anything loads; the memory check needs the card.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        CacheFormat fmt = CacheFormat::Fp8;
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt deepseek41")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        // a long prompt keeps a checkpoint near its end and one every 131,072 tokens (request_prefill.cpp)
        if (o.prompt_cache_stride < 0) o.prompt_cache_stride = 131072;
        (void) ctxp::cache_format(o.kv, fmt);   // the list took the name
        if (o.ple_io != "direct" && o.ple_io != "ram") {
            basalt::log::error("basalt deepseek41", "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
            return 2;
        }
        if (o.engram_cache_rows < 0 || o.engram_cache_rows > UINT32_MAX) {
            basalt::log::error("basalt deepseek41", "--ple-row-cache must fit an unsigned 32-bit row count");
            return 2;
        }
        if (const char* role = std::getenv("BASALT_NODE_ROLE"); role != nullptr && *role) {
            const std::string r = role;
            if (r != "master" && r != "worker") {
                basalt::log::error("basalt deepseek41", "BASALT_NODE_ROLE=%s: master or worker", role);
                return 2;
            }
            ::setenv("BASALT_NODE_CUT", std::to_string(kNodeCut).c_str(), 0);
        }
        if (o.draft_experts < 0 || o.draft_experts > 128 || o.draft_experts % 32 != 0) {
            basalt::log::error("basalt deepseek41", "--draft-experts %d: 32, 64, 96 or 128, or 0 for all", o.draft_experts);
            return 2;
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err, true);
        const bool drafter = opened && file.find("dspark/gguf") != nullptr;
        // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
        // a token file drafts in its place
        if (!o.spec_given) {
            o.spec = drafter ? (o.suffix_draft > 0 ? kMaxT : kDsparkBlock + 1) : (o.suffix_draft > 0 ? kMaxT : 0);
            if (opened && !drafter)
                basalt::log::info("basalt deepseek41", "no dspark/gguf section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt deepseek41", "--spec %d off: the pack has no dspark/gguf section", o.spec);
            o.spec = 0;
        }
        const bool meta = opened && file.load_meta(err);
        const core::Json* kv = meta ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* geo = meta ? file.meta().get("geometry") : nullptr;
        const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
        if (const std::optional<int> c = model::finish_route_flags(o, used ? (int) used->num() : 0, kRoutePriorBare, "basalt deepseek41"))
            return c;
        if (!meta) return std::nullopt;
        const core::Json* native = kv ? kv->get("deepseek41.context_length") : nullptr;
        const ctxp::Plan p = ctxp::plan_context(o.max_context, native ? (int64_t) native->u64() : 0, UINT64_MAX, {}, fmt);
        if (p.error.empty()) return std::nullopt;
        basalt::log::error("basalt deepseek41", "%s", p.error.c_str());
        return 2;
    }

    // The disk tier's records count positional cells; this model's caches keep compressed rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, "<\xef\xbd\x9cUser\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>", "", "", ""};   // its User token opens no reply
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::deepseek41
