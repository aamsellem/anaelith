// src/models/qwen4exp/serve/node_engine.cpp - the engine's side of a two-node run (node_stage.hpp,
// docs/architecture/two-node.md): the hand-off buffer and the link at start, and the worker's serving.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/platform/file.hpp"
#include "engine.hpp"
#include "prompt_read.hpp"
#include "basalt/core/device_copy.hpp"

#include <chrono>
#include <cstring>
#include <thread>

namespace basalt::models::qwen4exp::serve {

namespace {
// A pack's name for the hello: its file name and size, which two nodes that hold the same pack agree on whatever
// directory each keeps it in.
std::string pack_words(const std::string& path) {
    uint64_t bytes = 0;
    (void) basalt::platform::file_size(path, bytes);
    const size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos ? path : path.substr(slash + 1)) + ":" + std::to_string(bytes);
}
}  // namespace

// Before the verifier's init: its stage and hand-off buffer (one window's rows, page-locked and mapped, which the
// stage's graph writes or reads through the device alias), and on the master the link to the worker, which the
// verifier then takes as the chain's later stages.
int Engine::node_open() {
    const size_t hb = (size_t) basalt::kernels::kVerifyMaxT * (size_t) basalt::core::Verifier::handoff_floats(g) * sizeof(float);
    float* hh = nullptr;
    float* hd = nullptr;
    if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &hd, hh, 0) != cudaSuccess) {
        basalt::log::error("basalt node", "the hand-off allocation failed (%zu MiB page-locked)", hb >> 20);
        return 1;
    }
    std::memset(hh, 0, hb);
    hand_hosts.push_back(hh);
    node_hand = hh;
    node_shape.pack = pack_words(o.model);
    node_shape.n_layers = g.n_layers;
    node_shape.cut = o.node_cut;
    node_shape.hc = g.hc;
    node_shape.n_embd = g.n_embd;
    node_shape.n_vocab = n_vocab;
    // the widest window that crosses the link: a solo window's (the slots take turns), whatever the batch windows' rows
    node_shape.max_t = basalt::kernels::verify_window_rows(std::min(o.batch, 1), o.spec);
    node_shape.ctx = o.max_context;
    node_shape.slots = std::max(1, o.batch);
    if (o.node_worker()) {
        ver.set_stage(o.node_cut, -1, hd, nullptr);
        ver.set_hand_from_link(true);
        basalt::log::info("basalt node", "worker: layers %lld-%lld and the head", (long long) o.node_cut, (long long) g.n_layers - 1);
        return 0;
    }
    ver.set_stage(0, o.node_cut, nullptr, hd);
    std::string host, hello, lerr;
    int port = 0;
    (void) basalt::platform::parse_host_port(o.node_peer, host, port);   // checked at start
    basalt::platform::LinkOptions lo;
    lo.spin_us = o.node_spin_us;
    lo.timeout_ms = 600000;   // a window on the worker may wait for experts off its disk; a dead one closes the link
    lo.idle_ping_ms = 60000;   // between requests: a relay on the way (an Olares app's exposed port) drops a link quiet for 15 minutes
    // --node-back: the worker's answers come back on a connection it opens here once this one's is accepted
    std::unique_ptr<basalt::platform::NodeListener> back;
    if (!o.node_back.empty()) {
        std::string bh;
        int bp = 0;
        (void) basalt::platform::parse_host_port(o.node_back, bh, bp);   // checked at start
        back = basalt::platform::NodeListener::open(bh, bp, lerr);
        if (!back) {
            basalt::log::error("basalt node", "master: %s", lerr.c_str());
            return 1;
        }
    }
    // the worker listens once its own load is done, which may be after this one's: ask until it answers
    std::unique_ptr<basalt::platform::NodeLink> link;
    const auto t0 = std::chrono::steady_clock::now();
    for (int tries = 0; !link; ++tries) {
        link = basalt::platform::NodeLink::connect(host, port, lo, node_hello("master", node_shape), hello, lerr);
        if (link) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(30)) {
            basalt::log::error("basalt node", "no worker at %s after 30 minutes: %s", o.node_peer.c_str(), lerr.c_str());
            return 1;
        }
        if (tries % 15 == 0) basalt::log::info("basalt node", "waiting for the worker at %s (%s)", o.node_peer.c_str(), lerr.c_str());
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    const std::string want = node_hello("worker", node_shape);
    if (hello != want) {
        basalt::log::error("basalt node", "the worker at %s does not hold this run's other half:\n  it says   %s\n  expected  %s", o.node_peer.c_str(),
                           hello.c_str(), want.c_str());
        return 1;
    }
    if (back) {
        std::string back_hello;
        basalt::platform::LinkOptions li = lo;
        li.idle_ping_ms = 0;   // this end only reads this connection: the worker keeps it alive from its side
        std::unique_ptr<basalt::platform::NodeLink> in = back->accept(li, node_hello("master", node_shape), back_hello, lerr);
        if (!in || back_hello != want) {
            basalt::log::error("basalt node", "no return connection from the worker on %s: %s", o.node_back.c_str(),
                               in ? ("it says " + back_hello).c_str() : lerr.c_str());
            return 1;
        }
        link = basalt::platform::pair_links(std::move(link), std::move(in));
    }
    if (!node_.open(std::move(link), node_shape, hh, lerr)) {
        basalt::log::error("basalt node", "%s", lerr.c_str());
        return 1;
    }
    if (!node_.state_open(lerr)) {
        basalt::log::error("basalt node", "%s", lerr.c_str());
        return 1;
    }
    ver.set_remote(&node_);
    basalt::log::info("basalt node", "master: layers 0-%lld here, %lld-%lld and the head on %s, one round trip per window", (long long) o.node_cut - 1,
                      (long long) o.node_cut, (long long) g.n_layers - 1, o.node_peer.c_str());
    return 0;
}

// The worker's serving: one master at a time, and the next one after a master that left, so a master can restart
// without the worker loading its half again.
int Engine::node_serve() {
    std::string host, lerr;
    int port = 0;
    (void) basalt::platform::parse_host_port(o.node_listen, host, port);   // checked at start
    std::unique_ptr<basalt::platform::NodeListener> listener = basalt::platform::NodeListener::open(host, port, lerr);
    if (!listener) {
        basalt::log::error("basalt node", "worker: %s", lerr.c_str());
        return 1;
    }
    basalt::platform::LinkOptions lo;
    lo.spin_us = o.node_spin_us;
    lo.timeout_ms = 0;   // a master may sit idle between requests for as long as it likes
    NodeWorker w;
    w.ver = &ver;
    w.pool = win_pool_fn;
    w.pool_user = win_pool_user;
    w.hand_host = node_hand;
    w.d_hist = d_hist;
    w.hist_slots = (int64_t) kHistSlots;
    w.shape = node_shape;
    node_slot_ = 0;
    w.slot = [this](int b, std::string& e) {
        if (b != node_slot_ && solo_bound_ != nullptr) solo_leave(e);   // the next window binds the other slot's session
        node_slot_ = b;
        return true;
    };
    w.zero = [this](std::string& e) {
        const basalt::model::Result r = zero_slot(node_slot_);
        if (!r.ok()) e = r.message;
        return r.ok();
    };
    // what the server does before a solo window (Engine::solo_window): the round's adaptive swaps, a prompt's loan
    // coming back, the pool's counters
    w.begin = [this](std::string& e) {
        // slot 0's windows run on the engine's own session, as one conversation's always did; another slot's on its view
        if (node_slot_ > 0 && !solo_enter(node_slot_, 0)) {
            e = "worker: slot " + std::to_string(node_slot_) + "'s windows could not start";
            return false;
        }
        if (!round_begin(1, e) || !finish_loan_return(!ver.loan_cpu_misses(), e)) return false;
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        return true;
    };
    // a prompt part through the prompt path, as Engine::slot_read prepares one and read_finish ends it
    w.prompt_begin = [this](int64_t, int64_t n_tokens, std::string& e) {
        solo_leave(e);
        if (!finish_loan_return(true, e)) return false;
        apply_pending(true);
        if (!xq_drain()) {
            e = "an adaptive refill failed";
            return false;
        }
        const size_t s = (size_t) node_slot_;
        make_view(rviews[s], node_slot_);
        sp.set_session(rviews[s]);
        PromptRead rd(*this, &rviews[s], nullptr, 0, node_slot_);
        loan_part_complete_ = false;
        return rd.lend(n_tokens, e);
    };
    w.prompt_chunk = [this](const int64_t* tokens, int64_t T, int64_t p0, const float* rows, bool single, float* out, std::string& e) {
        const size_t bytes = (size_t) T * (size_t) (g.hc * g.n_embd) * sizeof(float);
        sp.on_chunk = [out, bytes](const float* R, int64_t, int64_t, std::string& ce) {
            if (basalt::core::device_copy(out, R, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) return true;
            ce = "the chunk's rows could not be read back";
            return false;
        };
        const bool ok = sp.run_handed(tokens, T, p0, rows, single, e);
        sp.on_chunk = nullptr;
        return ok;
    };
    w.prompt_end = [this](std::string& e) {
        loan_part_complete_ = true;
        std::vector<uint32_t> hist;
        int64_t hist_tokens = 0;
        return read_finish(node_slot_, hist, hist_tokens, e);
    };
    // the stage's running state for the master's checkpoints (slot_running_state, slot_running_restored: one stage's part)
    w.state_bytes = [this]() -> size_t {
        std::vector<basalt::core::DeviceRegion> r;
        std::string e;
        return stage_regions(0, node_slot_, r, e) ? basalt::core::RunningState::sum(r) : 0;
    };
    w.state_save = [this](uint8_t* dst, std::string& e) {
        solo_leave(e);
        std::vector<basalt::core::DeviceRegion> r;
        if (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("running state", e) || !stage_regions(0, node_slot_, r, e)) return false;
        size_t at = 0;
        for (const basalt::core::DeviceRegion& x : r) {
            if (x.bytes != 0 && basalt::core::device_copy(dst, x.dev, x.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();   // the failure is this message's: a window after it must not find it latched
                e = "the running state could not be read back (slot " + std::to_string(node_slot_) + ", region " + std::to_string(at) +
                    " of " + std::to_string(r.size()) + ", " + std::to_string(x.bytes) + " bytes)";
                return false;
            }
            dst += x.bytes;
            ++at;
        }
        return true;
    };
    w.state_restore = [this](const uint8_t* src, int64_t pos, const int32_t* ple_prev, std::string& e) {
        solo_leave(e);
        std::vector<basalt::core::DeviceRegion> r;
        if (!commit_settle(e) || !cards_idle("running state", e) || !stage_regions(0, node_slot_, r, e)) return false;
        for (const basalt::core::DeviceRegion& x : r) {
            if (x.bytes != 0 && basalt::core::device_copy(x.dev, src, x.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                e = "the running state could not be written";
                return false;
            }
            src += x.bytes;
        }
        uint8_t head[kHeadBytes] = {};   // no picture: the two tokens before the position
        std::memcpy(head, ple_prev, 2 * sizeof(int32_t));
        const basalt::model::Result rr = slot_running_restored(node_slot_, pos, head);
        if (!rr.ok()) e = rr.message;
        return rr.ok();
    };
    w.end = [this](std::string& e) {
        if (!drive.d.failed) return true;
        e = drive.d.fail != nullptr && *drive.d.fail != '\0' ? drive.d.fail : "the CPU expert pool failed";
        return false;
    };
    const std::string mine = node_hello("worker", node_shape), want = node_hello("master", node_shape);
    std::printf("INFO node worker ready on %s:%d\n", host.c_str(), listener->port());
    std::fflush(stdout);
    // a master that comes back finds this worker free: between frames, a new connection on the listener takes the link
    lo.wake_fd = listener->fd();
    for (;;) {
        std::string hello;
        std::unique_ptr<basalt::platform::NodeLink> link = listener->accept(lo, mine, hello, lerr);
        if (!link) {
            basalt::log::warn("basalt node", "worker: %s", lerr.c_str());
            continue;
        }
        if (hello != want) {   // the master compares too and says why it stops; this end only declines to serve it
            basalt::log::warn("basalt node", "worker: %s holds another run's half (%s), not served", link->peer().c_str(), hello.c_str());
            continue;
        }
        if (!o.node_back.empty()) {   // the answers go back on a connection this end opens to the master
            std::string bh, back_hello;
            int bp = 0;
            (void) basalt::platform::parse_host_port(o.node_back, bh, bp);   // checked at start
            basalt::platform::LinkOptions bo = lo;
            bo.timeout_ms = 600000;   // its sends wait for the master as the master waits for this end; a refused connect fails at once
            bo.idle_ping_ms = 60000;   // the return connection crosses the master's relay, which drops it when quiet as well
            std::unique_ptr<basalt::platform::NodeLink> out;
            for (int tries = 0; tries < 15 && !out; ++tries) {
                out = basalt::platform::NodeLink::connect(bh, bp, bo, mine, back_hello, lerr);
                if (!out) std::this_thread::sleep_for(std::chrono::seconds(2));
            }
            if (!out || back_hello != want) {
                basalt::log::warn("basalt node", "worker: no return connection to %s (%s), not served", o.node_back.c_str(),
                                  out ? back_hello.c_str() : lerr.c_str());
                continue;
            }
            link = basalt::platform::pair_links(std::move(out), std::move(link));
        }
        (void) node_worker_serve(*link, w);
    }
}

}  // namespace basalt::models::qwen4exp::serve
