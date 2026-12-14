// Ergo adapter: registers the architecture, validates and describes the file from its `ergo.*` metadata, makes its
// ErgoModel (one card, or a two-node run's master or worker), and gives the server the model's token names, chat forms
// and tokenizer.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/platform/node_link.hpp"
#include "basalt/program/options.hpp"
#include "models/ergo/meta.hpp"
#include "models/ergo/model.hpp"

#include <cstdlib>

namespace basalt::models::ergo {
namespace {

// A SentencePiece tokenizer by scores (tokenizer/scores.json) with no pre-tokenizer: a span between special tokens is
// one piece.
void pretok_ergo(const char*, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size > 0) ends.push_back(size);
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "ergo"}; }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<ErgoModel>(); }
    // a two-node run (model.hpp): the flags set the environment the model reads, which works alone too
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions&,
                    int& code) const override {
        using model::Flag;
        const std::string v = value.text != nullptr ? value.text : "";
        switch (row.id) {
        case Flag::node_role: ::setenv("BASALT_NODE_ROLE", v.c_str(), 1); break;
        case Flag::node_peer:
        case Flag::node_listen: {
            const bool peer = row.id == Flag::node_peer;
            std::string host;
            int port = 0;
            if (!platform::parse_host_port(v, host, port)) {
                basalt::log::error("basalt ergo", "%s %s: %s", row.name, v.c_str(),
                                   peer ? "HOST:PORT, the worker's address" : "ADDR:PORT, where the worker listens");
                code = 2;
            }
            ::setenv(peer ? "BASALT_NODE_PEER" : "BASALT_NODE_LISTEN", v.c_str(), 1);
            break;
        }
        case Flag::node_cut: ::setenv("BASALT_NODE_CUT", std::to_string(value.number).c_str(), 1); break;
        default: return false;
        }
        return true;
    }
    // A call: <ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>, the arguments in the tool schema's order.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<ctrl3>";
        f.fn_mid = "{\"name\":{name},\"arguments\":";
        f.fn_close = "}";
        f.call_close = "<ctrl4>";
        f.json_args = true;
        f.trigger = "<ctrl3>";
        return f;
    }
    // A reply's thinking: <ctrl1> ... <ctrl2>, then the answer.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<ctrl1>";
        f.think_close = "<ctrl2>";
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "ergo";
        p.split = pretok_ergo;
        p.scored = true;
        return p;
    }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    int max_slots() const override { return 1; }
    // <ctrl100> ends a turn and <eos> the text; a turn opens with its role word, not with a token of its own.
    model::TokenNames token_names() const override { return {{"<ctrl100>", "<eos>"}, "", "", "", "", ""}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::ergo
