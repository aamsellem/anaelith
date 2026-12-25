// include/basalt/platform/node_link.hpp - one ordered stream of framed messages between two machines.
//
// A two-node run (docs/architecture/two-node.md) has a master and a worker that each hold part of a model. What
// crosses between them is a short list of things, once per decode window or prompt chunk: the rows that leave the
// master's last layer, the drafter's feature rows, the tokens the worker's head drew. Each is a frame: a fixed
// header (type, sequence number, payload size) and a payload the receiver reads straight into the buffer it will
// use, which for row data is page-locked memory a CUDA copy reads next.
//
// The transport is TCP today. A window pays one round trip, so what matters is the wait for the answer, not the
// bandwidth: `spin_us` keeps a receive polling the socket for that long before it sleeps, which takes the
// scheduler's wake-up out of the round trip at the price of one busy core while a reply is due. The class hides the
// transport so an RDMA one (Soft-RoCE over a Thunderbolt link, say) can take its place behind the same calls.
//
// Linux only: the calls exist everywhere so a call site keeps one spelling, and elsewhere they fail with a message.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::platform {

/// How a link waits and what it asks of the socket.
struct LinkOptions {
    int spin_us = 0;           ///< a receive polls without sleeping for this long before it blocks; 0 blocks at once
    int timeout_ms = 30000;    ///< a connect, an accept or a receive that waits longer fails; 0 waits for ever
    int buffer_bytes = 0;      ///< the socket's send and receive buffers; 0 leaves the system's
    /// A descriptor (a listener's) that, readable while a receive waits for a frame's header, ends that wait: a node
    /// that serves one peer at a time hands its link over to the one that connects next. -1: none.
    int wake_fd = -1;
    /// A link that has sent nothing for this long sends a ping, a frame of the link's own that the other end's receive
    /// skips: a relay on the way that drops a quiet connection keeps this one (an Olares app's exposed port goes
    /// through envoy and the cluster's IPVS, which forgets a connection after 15 minutes without a packet, and the next
    /// frame then finds the link closed). Sent from a thread of the link's own; 0: none.
    int idle_ping_ms = 0;
};

/// A frame's header as the receiver sees it.
struct LinkFrame {
    uint16_t type = 0;     ///< the caller's: the link does not read it
    uint64_t seq = 0;      ///< counts this direction's frames from 0; a gap is an error on receive
    uint64_t bytes = 0;    ///< the payload that follows
};

/// One piece of a payload to send; a frame's payload is its parts in order, with no copy to join them.
struct LinkPart {
    const void* data = nullptr;
    size_t bytes = 0;
};

/// The frames a link has carried, for a report.
struct LinkCounts {
    uint64_t frames_out = 0, bytes_out = 0, frames_in = 0, bytes_in = 0;
    uint64_t pings_out = 0, pings_in = 0;   ///< the idle pings (LinkOptions::idle_ping_ms), in none of the above
};

/// One end of a link. Not thread-safe: one thread sends and one receives at a time (they may be two threads). The
/// pings of `idle_ping_ms` leave from a thread of the link's own, which takes turns with the sender frame by frame.
class NodeLink {
public:
    virtual ~NodeLink() = default;

    /// Opens a link to a listening node. `hello` is this side's word (a role and what it holds); `peer_hello`
    /// returns the other side's, which the caller compares: the link only checks that both speak its own version.
    static std::unique_ptr<NodeLink> connect(const std::string& host, int port, const LinkOptions& opt, const std::string& hello,
                                             std::string& peer_hello, std::string& err);

    /// Sends one frame whose payload is `parts` in order. False with `err` when the peer is gone or the write fails.
    virtual bool send_parts(uint16_t type, const LinkPart* parts, size_t n_parts, std::string& err) = 0;
    /// One frame with a payload in one piece (or none: `bytes` 0).
    bool send(uint16_t type, const void* data, size_t bytes, std::string& err) {
        const LinkPart p{data, bytes};
        return send_parts(type, &p, bytes ? 1 : 0, err);
    }

    /// Waits for the next frame's header. The payload stays in the socket until `recv_body` takes all of it.
    virtual bool recv_head(LinkFrame& f, std::string& err) = 0;
    /// Between frames: waits up to `wait_ms` (0: looks) for the next frame's header without taking it, its type in `type`. True too when
    /// the link has ended or is out of step (`type` 0): recv_head then says why. Idle pings are skipped.
    virtual bool ready(int wait_ms, uint16_t& type) = 0;
    /// Reads `bytes` of the current frame's payload into `dst`; the calls for one frame must add up to its size.
    virtual bool recv_body(void* dst, size_t bytes, std::string& err) = 0;
    /// Whether a frame (or the link's end) is there for recv_head, waiting for it at most `wait_us`; pings met on the way are
    /// taken off. Between frames only.
    virtual bool readable(int wait_us) = 0;
    /// A whole frame into a vector, for the small ones.
    bool recv(LinkFrame& f, std::vector<uint8_t>& payload, std::string& err);

    virtual LinkCounts counts() const = 0;
    /// The peer as "address:port", for a log line.
    virtual std::string peer() const = 0;
};

/// A listening socket that hands out links.
class NodeListener {
public:
    virtual ~NodeListener() = default;
    /// `bind` is an address of this machine ("0.0.0.0", or one interface's so the link stays on it); `port` 0 lets
    /// the system pick one, which `port()` then names.
    static std::unique_ptr<NodeListener> open(const std::string& bind, int port, std::string& err);
    virtual int port() const = 0;
    /// The listening descriptor, readable when a node is waiting to be accepted (LinkOptions::wake_fd); -1 if none.
    virtual int fd() const { return -1; }
    /// Waits for one node and exchanges hellos with it, as `NodeLink::connect` does from the other end.
    virtual std::unique_ptr<NodeLink> accept(const LinkOptions& opt, const std::string& hello, std::string& peer_hello,
                                             std::string& err) = 0;
};

/// One link made of two: frames leave on `out` and arrive on `in`, each direction on its own connection opened by
/// the side that sends on it. A node that sits behind a relay it cannot configure (an Olares app's exposed port, a
/// pod network with a smaller MTU) then only ever receives a stream that was opened towards it: the bulk of each
/// direction lands on the relay of the node it goes to, and what flows back on each connection is acknowledgements.
/// `peer` and `counts` describe both. Null when either is.
std::unique_ptr<NodeLink> pair_links(std::unique_ptr<NodeLink> out, std::unique_ptr<NodeLink> in);

/// "host:port" into its two halves ("[::1]:8092" for an IPv6 literal). False when there is no port or it is not one.
bool parse_host_port(const std::string& s, std::string& host, int& port);

}  // namespace basalt::platform
