// tests/models/ergo/ergo_pack_test.cpp - the Ergo pack's geometry and experts layout as the loader reads them: the
// release's shape passes, and each malformed or unsupported piece is refused with a reason.
#include "models/ergo/pack.hpp"

#include <cstdio>
#include <string>

using basalt::core::Json;
namespace ergo = basalt::models::ergo;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

std::string kv_json(const std::string& counts, const std::string& swa, const std::string& extra = "") {
    return "{\"ergo.block_count\":4,\"ergo.embedding_length\":256,\"ergo.feed_forward_length\":512,"
           "\"ergo.leading_dense_block_count\":1,\"ergo.attention.head_count\":4,\"ergo.attention.head_count_kv\":1,"
           "\"ergo.attention.key_length\":64,\"ergo.attention.sliding_window\":64,\"ergo.expert_used_count\":2,"
           "\"ergo.expert_feed_forward_length\":256,\"ergo.expert_shared_feed_forward_length\":512,"
           "\"ergo.attention.layer_norm_rms_epsilon\":1e-12,\"ergo.rope.freq_base\":1000000.0,"
           "\"ergo.expert_weights_scale\":2.828427,\"ergo.expert_weights_norm\":true,\"ergo.expert_gating_func\":2,"
           "\"ergo.context_length\":4096,\"tokenizer.ggml.tokens\":[\"a\",\"b\",\"c\"],"
           "\"ergo.layer_expert_counts\":" + counts + ",\"ergo.attention.sliding_window_pattern\":" + swa + extra + "}";
}

bool geometry(const std::string& text, ergo::Geometry& g, std::string& err) {
    Json kv;
    if (!basalt::core::parse_json(text.data(), text.size(), kv, err)) return false;
    return ergo::read_geometry(kv, g, err);
}

}  // namespace

int main() {
    std::string err;
    ergo::Geometry g;
    const std::string good = kv_json("[0,4,3,8]", "[true,true,true,false]");
    check(geometry(good, g, err), err.c_str());
    check(g.n_layers == 4 && g.n_dense == 1 && g.n_head == 4 && g.n_kv == 1 && g.head_dim == 64, "shape");
    check(g.n_expert[1] == 4 && g.n_expert[3] == 8 && g.max_expert() == 8 && g.n_vocab == 3, "experts and vocab");
    check(g.swa[0] && !g.swa[3] && g.weights_norm && g.weights_scale > 2.82f && g.weights_scale < 2.83f, "flags");

    ergo::Geometry bad;
    check(!geometry(kv_json("[0,4,3]", "[true,true,true,false]"), bad, err), "three counts for four layers");
    check(!geometry(kv_json("[2,4,3,8]", "[true,true,true,false]"), bad, err), "experts on the dense layer");
    check(!geometry(kv_json("[0,1,3,8]", "[true,true,true,false]"), bad, err), "fewer experts than used");
    std::string softmax = good;
    softmax.replace(softmax.find("\"ergo.expert_gating_func\":2"), 27, "\"ergo.expert_gating_func\":1");
    check(!geometry(softmax, bad, err) && err.find("sigmoid") != std::string::npos, "softmax gating refused");

    std::vector<ergo::ExpertLayer> L;
    const std::string layout = "# experts ergo v1\n1 16 16 0 100 4\n2 16 10 400 90 3\n3 16 16 670 100 8\n";
    check(ergo::read_layout(layout, g, L, err), err.c_str());
    check(L[2].d_type == 10 && L[2].n_expert == 3 && L[3].offset == 670 && L[0].n_expert == 0, "layout lines");
    check(ergo::read_layout("1 16 16 0 100 4\n2 16 10 400 90 3\n", g, L, err) && L[3].n_expert == 0,
          "a block a node's pack leaves out holds no experts");
    check(!ergo::read_layout(layout + "0 16 16 0 100 0\n", g, L, err), "experts for the dense layer");
    check(!ergo::read_layout("1 16 16 0 100 5\n2 16 10 400 90 3\n3 16 16 670 100 8\n", g, L, err), "a count off");
    std::printf("ergo_pack_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
