// src/models/deepseek41/session_node_serve.cpp - DsModel on two nodes: the hello, the link and the worker's serve loop (docs/architecture/two-node.md).
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// ---- a two-node run: the link (docs/architecture/two-node.md)

std::string DsModel::node_hello(const char* role) const {
    const size_t slash = path_.find_last_of("/\\");
    uint64_t size = 0;
    if (FILE* f = std::fopen(path_.c_str(), "rb")) {
        if (fseeko(f, 0, SEEK_END) == 0) size = (uint64_t) ftello(f);
        std::fclose(f);
    }
    // BASALT_NODE_PACK_ID: a name both nodes give in place of their pack file's, for two packs that differ only in the other
    // node's layers (the STQ packs share their trunk, drafter and layers 0 to 23: a master may keep one and a worker run the
    // other, and the pair is the worker's pack)
    const char* id = std::getenv("BASALT_NODE_PACK_ID");
    const std::string pack = id != nullptr && *id ? std::string(id)
                                                  : (slash == std::string::npos ? path_ : path_.substr(slash + 1)) + ":" + std::to_string(size);
    return std::string("basalt node 1 deepseek41 ") + role + " pack=" + pack + " layers=" + std::to_string(pack_.geo.n_layers) + " cut=" + std::to_string(cut_) + " n_embd=" +
           std::to_string(pack_.geo.n_embd) + " rows=" + std::to_string(batch_rows()) + " context=" + std::to_string(context());
}

platform::NodeLink* DsModel::node_link(std::string& err) const {
    if (node_link_) return node_link_.get();
    const char* peer = std::getenv("BASALT_NODE_PEER");
    std::string host;
    int port = 0;
    if (!platform::parse_host_port(peer != nullptr ? peer : "10.0.0.2:8092", host, port)) {
        err = "deepseek41: BASALT_NODE_PEER is HOST:PORT, the worker's address";
        return nullptr;
    }
    platform::LinkOptions lo;
    lo.spin_us = 200;
    lo.timeout_ms = 600000;   // a window on the worker may wait for experts off its disk
    lo.idle_ping_ms = 60000;   // between requests: a relay on the way (an Olares app's exposed port) drops a link quiet for 15 minutes
    std::string hello, lerr;
    const auto t0 = std::chrono::steady_clock::now();
    for (int tries = 0;; ++tries) {   // the worker listens once its own load is done
        node_link_ = platform::NodeLink::connect(host, port, lo, node_hello("master"), hello, lerr);
        if (node_link_) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(30)) {
            err = "deepseek41: no worker at " + host + ":" + std::to_string(port) + " after 30 minutes: " + lerr;
            return nullptr;
        }
        if (tries % 15 == 0) basalt::log::info("basalt node", "waiting for the worker at %s:%d (%s)", host.c_str(), port, lerr.c_str());
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    if (hello != node_hello("worker")) {
        err = "deepseek41: the worker at " + host + ":" + std::to_string(port) + " does not hold this run's other half: it says '" + hello +
              "', expected '" + node_hello("worker") + "'";
        node_link_.reset();
        return nullptr;
    }
    basalt::log::info("basalt node", "master: layers 0-%d here, %d-%d and the head on %s:%d", cut_ - 1, cut_, pack_.geo.n_layers - 1, host.c_str(), port);
    return node_link_.get();
}

int DsModel::node_serve(std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (node_role_ != 2) return -1;
    const char* at = std::getenv("BASALT_NODE_LISTEN");
    std::string host, lerr;
    int port = 0;
    if (!platform::parse_host_port(at != nullptr ? at : "0.0.0.0:8092", host, port)) {
        basalt::log::error("basalt node", "BASALT_NODE_LISTEN is ADDR:PORT");
        return 2;
    }
    std::unique_ptr<platform::NodeListener> listener = platform::NodeListener::open(host, port, lerr);
    if (!listener) {
        basalt::log::error("basalt node", "worker: %s", lerr.c_str());
        return 1;
    }
    platform::LinkOptions lo;
    lo.spin_us = 200;
    lo.timeout_ms = 0;   // a master may sit idle between requests for as long as it likes
    basalt::log::info("basalt node", "worker: layers %d-%d and the head", cut_, pack_.geo.n_layers - 1);
    std::printf("INFO node worker ready on %s:%d\n", host.c_str(), listener->port());
    std::fflush(stdout);
    std::vector<int32_t> picks;
    std::vector<float> feats;
    // A master that comes back (its engine started again after its link dropped, or a relay closed an idle link) finds
    // this worker free: while it waits between frames, a new connection on the listener takes the link over.
    lo.wake_fd = listener->fd();
    for (;;) {
        std::string hello;
        std::unique_ptr<platform::NodeLink> link = listener->accept(lo, node_hello("worker"), hello, lerr);
        if (!link) {
            basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
            continue;
        }
        if (hello != node_hello("master")) {
            basalt::log::warn("basalt node", "worker: %s holds another run's half (%s), not served", link->peer().c_str(), hello.c_str());
            continue;
        }
        basalt::log::info("basalt node", "worker: serving %s", link->peer().c_str());
        uint64_t windows = 0;
        const int64_t gw0 = core::window_clock::side_gpu_wait.load(), sc0 = core::window_clock::side_cpu.load();
        double busy_ms = 0;
        for (;;) {
            platform::LinkFrame f;
            if (!link->recv_head(f, lerr)) {
                basalt::log::warn("basalt node", "worker: %s (after %llu windows)", lerr.c_str(), (unsigned long long) windows);
                break;
            }
            if (f.type == kNodeBye) break;
            if (f.type == kNodeEarly) {   // the rows of the window to come, as an early layer of the master's has them
                NodeEarly eh{};
                std::string perr;
                if (f.bytes < sizeof eh || !link->recv_body(&eh, sizeof eh, lerr) || eh.session < 0 || eh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) eh.session].get())->node_early(*link, eh, f.bytes, perr)) {
                    basalt::log::error("basalt node", "worker: an early frame failed (%s), closing", perr.empty() ? lerr.c_str() : perr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodePrompt) {   // a prompt read: this node's side of it, until its end frame
                NodePrompt ph{};
                std::string perr;
                if (f.bytes != sizeof ph || !link->recv_body(&ph, sizeof ph, lerr) || ph.session < 0 || ph.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) ph.session].get())->node_prompt(*link, ph, perr)) {
                    basalt::log::error("basalt node", "worker: a prompt read broke the link (%s), closing", perr.empty() ? lerr.c_str() : perr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeDraw) {   // a draw or a read on the head's rows
                NodeDraw dh{};
                std::string serr;
                if (f.bytes < sizeof dh || !link->recv_body(&dh, sizeof dh, lerr) || dh.session < 0 || dh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) dh.session].get())->node_draw(*link, dh, f.bytes, serr)) {
                    basalt::log::error("basalt node", "worker: a request about the head's rows broke the link (%s), closing", serr.empty() ? lerr.c_str() : serr.c_str());
                    break;
                }
                if (!serr.empty() && !link->send(kNodeError, serr.data(), serr.size(), lerr)) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeState) {   // a conversation's state, this node's half
                NodeState sh{};
                std::string serr;
                if (f.bytes < sizeof sh || !link->recv_body(&sh, sizeof sh, lerr) || sh.session < 0 || sh.session >= (int) sessions.size() ||
                    !static_cast<Session*>(sessions[(size_t) sh.session].get())->node_state(*link, sh, f.bytes, serr)) {
                    basalt::log::error("basalt node", "worker: a state request broke the link (%s), closing", serr.empty() ? lerr.c_str() : serr.c_str());
                    break;
                }
                if (!serr.empty() && !link->send(kNodeError, serr.data(), serr.size(), lerr)) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                continue;
            }
            if (f.type == kNodeBatch) {   // several conversations' windows side by side
                NodeBatch hb{};
                std::vector<NodeWin> hs;
                std::vector<Session*> ss;
                bool ok = f.bytes >= sizeof hb && link->recv_body(&hb, sizeof hb, lerr) && hb.n >= 2 && hb.n <= (int) sessions.size() &&
                          f.bytes >= sizeof hb + (size_t) hb.n * sizeof(NodeWin);
                if (ok) {
                    hs.resize((size_t) hb.n);
                    ok = link->recv_body(hs.data(), hs.size() * sizeof(NodeWin), lerr);
                }
                for (size_t i = 0; ok && i < hs.size(); ++i) {
                    ok = hs[i].session >= 0 && hs[i].session < (int) sessions.size();
                    Session* s = ok ? static_cast<Session*>(sessions[(size_t) hs[i].session].get()) : nullptr;
                    ok = ok && std::find(ss.begin(), ss.end(), s) == ss.end();
                    ss.push_back(s);
                }
                const auto w0 = std::chrono::steady_clock::now();
                std::string err;
                picks.clear();
                if (!ok || !ss[0]->node_stage1_batch(*link, hb, hs, f.bytes, ss, picks, feats, err)) {
                    basalt::log::error("basalt node", "worker: %s, closing", !ok ? "a frame of several conversations that is not this run's" : err.c_str());
                    break;
                }
                bool sent = false;
                if (!err.empty()) {
                    sent = link->send(kNodeError, err.data(), err.size(), lerr);
                } else {
                    const NodeWinReply rep{(int32_t) picks.size(), 0, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - w0).count(),
                                           ss[0]->node_start_ms(), ss[0]->node_prof()[0], ss[0]->node_prof()[1], ss[0]->node_prof()[2], 0.0f};
                    const platform::LinkPart parts[3] = {{&rep, sizeof rep},
                                                         {picks.data(), picks.size() * sizeof(int32_t)},
                                                         {feats.data(), feats.size() * sizeof(float)}};
                    sent = link->send_parts(kNodeBatchReply, parts, 3, lerr);
                }
                if (!sent) {
                    basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                    break;
                }
                ++windows;
                busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                continue;
            }
            NodeWin h{};
            if (f.type != kNodeWindow || f.bytes < sizeof h || !link->recv_body(&h, sizeof h, lerr) || h.session < 0 ||
                h.session >= (int) sessions.size()) {
                basalt::log::error("basalt node", "worker: a frame that is not a window of this run, closing");
                break;
            }
            const auto w0 = std::chrono::steady_clock::now();
            std::string err;
            picks.clear();
            if (!static_cast<Session*>(sessions[(size_t) h.session].get())->node_stage1(*link, h, f.bytes, picks, feats, err)) {
                basalt::log::error("basalt node", "worker: %s, closing", err.c_str());
                break;
            }
            bool sent = false;
            if (!err.empty()) {
                sent = link->send(kNodeError, err.data(), err.size(), lerr);
            } else {
                const Session* ws = static_cast<Session*>(sessions[(size_t) h.session].get());
                const NodeWinReply rep{(int32_t) picks.size(), ws->node_skipped() ? 1 : 0, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - w0).count(),
                                       ws->node_start_ms(), ws->node_prof()[0], ws->node_prof()[1], ws->node_prof()[2], 0.0f};
                const platform::LinkPart parts[3] = {{&rep, sizeof rep},
                                                     {picks.data(), picks.size() * sizeof(int32_t)},
                                                     {feats.data(), feats.size() * sizeof(float)}};
                sent = link->send_parts(kNodeWindowReply, parts, 3, lerr);
            }
            if (!sent) {
                basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
                break;
            }
            ++windows;
            busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        }
        if (windows > 0)
            basalt::log::info("basalt node", "worker: %llu windows, %.2f ms each of which %.2f ms waiting for the card and %.2f ms the host's "
                              "share of the CPU experts and its launches", (unsigned long long) windows, busy_ms / (double) windows,
                              (double) (core::window_clock::side_gpu_wait.load() - gw0) / 1e6 / (double) windows,
                              (double) (core::window_clock::side_cpu.load() - sc0) / 1e6 / (double) windows);
        if (const uint64_t pings = link->counts().pings_in; pings > 0)
            basalt::log::info("basalt node", "worker: the master kept the link alive through its quiet spells with %llu pings", (unsigned long long) pings);
        if (shared_tier_[1].tier) shared_tier_[1].tier->report("node");   // this card's expert tier over the master's stay
    }
}

}  // namespace basalt::models::deepseek41
