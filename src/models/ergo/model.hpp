// src/models/ergo/model.hpp - Ergo as the engine serves it: the model a start makes (ErgoModel) and its one session.
//
// Three runs, from BASALT_NODE_ROLE (the --node-role flag sets it):
//   (none)   one card holds every block (Forward over the whole model);
//   master   blocks [0, cut) and the embedding here, the rest on a worker reached at BASALT_NODE_PEER (NodeMaster);
//   worker   blocks [cut, end) and the head (NodeWorker): node_serve() serves one master after another, listening on
//            BASALT_NODE_LISTEN, in place of the engine's commands.
// The cut is BASALT_NODE_CUT (default 25), the same on both. Where each node's routed experts go is the environment's
// (Placement): BASALT_ERGO_CARD_MIB on the card, BASALT_ERGO_LOCK_MIB of the CPU's locked in RAM, BASALT_ERGO_ORDER a
// hot-order file ("layer expert expert ..." lines, most used first), BASALT_ERGO_SPIN_US the CPU workers' spin,
// BASALT_ERGO_THREADS their count; BASALT_ERGO_CHUNK the rows of a prompt chunk (default 128).
//
// The session runs one row a window, greedy from the worker's pick, or drawn on the host from the row's logits when the
// request samples. Its caches only go forward: a read at position 0 starts a conversation again, and one that goes back
// at most kRewind positions finds the window layers' rings whole (each keeps 544 cells for a 512-position window); any
// other position is refused. The server resumes only a conversation that the next prompt continues (no running state,
// so no checkpoints), which keeps it within that.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/node_link.hpp"
#include "models/ergo/node.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

class ErgoModel final : public model::LoadedModel {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    int node_serve(std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    model::ModelDesc desc_;
    Pack pack_;
    int role_ = 0;   ///< 0 one card, 1 master, 2 worker
    int cut_ = 25;
    int64_t context_ = 0;
    std::unique_ptr<Forward> whole_;
    std::unique_ptr<NodeMaster> master_;
    std::unique_ptr<NodeWorker> worker_;
};

/// The environment's placement of a node's routed experts (model.hpp); `role` 1 master, 2 worker, 0 one card.
Placement placement_from_env(int role);

}  // namespace basalt::models::ergo
