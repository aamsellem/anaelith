// Ergo adapter: registers the architecture, validates and describes the file from its `ergo.*` metadata, and gives
// the server the model's token names, chat forms and pre-tokenizer.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/options.hpp"
#include "models/ergo/meta.hpp"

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
