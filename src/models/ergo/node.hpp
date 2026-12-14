// src/models/ergo/node.hpp - Ergo over two machines: the master runs the embedding and blocks [0, cut), the worker blocks
// [cut, end) and the head, each on its own card with its own pack (the worker's may hold its blocks' experts only,
// tools/convert/ergo_span_pack.py). A step is one round trip on a NodeLink: the master's hidden row out, the worker's
// pick (and, when asked, its logits) back. The cut is a Forward span boundary, so the pair gives the one-card pass's
// bits.
#pragma once

#include "basalt/platform/node_link.hpp"
#include "models/ergo/forward.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

/// The hello both ends exchange and compare: the architecture, the cut, the shape.
std::string node_hello(const Geometry& g, int cut);

class NodeMaster {
public:
    ~NodeMaster();   ///< tells the worker the run is over
    /// Loads blocks [0, cut) and the embedding, then connects to the worker at host:port.
    bool open(const Pack& p, int cut, int64_t context, const Placement& place, const std::string& host, int port,
              std::string& err);
    /// A prompt chunk of `rows` tokens at pos0..: through both spans at once, one hop for the chunk's rows; the
    /// worker's pick after the last row into `top`, that row's logits into `logits` when given.
    bool prefill(const int32_t* tokens, int rows, int64_t pos0, int32_t& top, std::vector<float>* logits, std::string& err);
    /// One token at `pos`: the worker's pick into `top`, its logits into `logits` when given.
    bool step(int32_t token, int64_t pos, int32_t& top, std::vector<float>* logits, std::string& err);
    Forward& forward() { return fwd_; }

private:
    Forward fwd_;
    std::unique_ptr<platform::NodeLink> link_;
    std::vector<float> x_;
    std::vector<uint8_t> in_;
};

class NodeWorker {
public:
    /// Loads blocks [cut, end) and the head.
    bool open(const Pack& p, int cut, int64_t context, const Placement& place, std::string& err);
    /// Waits for a master on `listener` and runs its steps until it hangs up (true) or a step fails (false).
    bool serve(platform::NodeListener& listener, std::string& err);
    int steps() const { return steps_; }   ///< steps served
    Forward& forward() { return fwd_; }

private:
    Forward fwd_;
    Geometry g_;
    int cut_ = 0, steps_ = 0;
};

}  // namespace basalt::models::ergo
