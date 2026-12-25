// tests/platform/node_link_test.cpp - two ends of a node link on the loopback interface. CPU only, no model.
//
// What a two-node run leans on: a frame arrives whole and in order whatever its size and however its payload was cut
// into parts, the receiver can read a payload in pieces into its own buffers, both ends learn the other's hello, and
// a peer that goes away or stays silent is an error with a reason rather than a hang.
#include "basalt/platform/node_link.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
using basalt::platform::LinkFrame;
using basalt::platform::LinkOptions;
using basalt::platform::LinkPart;
using basalt::platform::NodeLink;
using basalt::platform::NodeListener;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("node_link %-62s -> %s%s\n", what.c_str(), ok ? "ok" : "FAILED", ok ? "" : "   <-- WRONG");
    failures |= !ok;
}

// A payload any byte of which says where it sits, so a frame that arrives shifted or mixed with another fails.
std::vector<uint8_t> pattern(size_t n, uint32_t salt) {
    std::vector<uint8_t> v(n);
    uint32_t x = salt * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = (uint8_t) (x >> 24);
    }
    return v;
}

struct Pair {
    std::unique_ptr<NodeLink> master, worker;
    std::string master_saw, worker_saw, err;
};

Pair open_pair(const LinkOptions& opt) {
    Pair p;
    std::string lerr;
    std::unique_ptr<NodeListener> l = NodeListener::open("127.0.0.1", 0, lerr);
    if (!l) {
        p.err = lerr;
        return p;
    }
    std::string werr;
    std::thread t([&] { p.worker = l->accept(opt, "worker layers 20..39", p.worker_saw, werr); });
    p.master = NodeLink::connect("127.0.0.1", l->port(), opt, "master layers 0..19", p.master_saw, p.err);
    t.join();
    if (!p.worker && p.err.empty()) p.err = werr;
    return p;
}
}  // namespace

int main() {
    using basalt::platform::parse_host_port;
    {
        std::string h;
        int port = 0;
        check(parse_host_port("10.0.0.2:8092", h, port) && h == "10.0.0.2" && port == 8092, "host:port");
        check(parse_host_port("[fe80::1]:9", h, port) && h == "fe80::1" && port == 9, "[v6]:port");
        check(!parse_host_port("10.0.0.2", h, port) && !parse_host_port("host:", h, port) && !parse_host_port("host:0", h, port) &&
                  !parse_host_port("host:70000", h, port) && !parse_host_port("fe80::1:9", h, port) && !parse_host_port(":80", h, port),
              "no port, an empty one, 0, one past 65535, a bare v6, no host: refused");
    }
#if defined(_WIN32)
    std::printf("node_link: links are Linux only, nothing more to check here\n");
    return failures;
#else
    for (const int spin : {0, 200}) {
        LinkOptions opt;
        opt.spin_us = spin;
        opt.timeout_ms = 5000;
        Pair p = open_pair(opt);
        const std::string tag = spin ? " (spinning)" : " (blocking)";
        check(p.master && p.worker, "a pair opens" + tag + (p.err.empty() ? "" : ": " + p.err));
        if (!p.master || !p.worker) continue;
        check(p.master_saw == "worker layers 20..39" && p.worker_saw == "master layers 0..19", "each end reads the other's hello" + tag);

        // sizes around nothing, a header, a socket buffer and well past one; the worker echoes each frame back
        const size_t sizes[] = {0, 1, 23, 24, 4096, 65536 + 7, (size_t) 3 << 20, (size_t) 20 << 20};
        std::string werr;
        std::thread echo([&] {
            std::vector<uint8_t> buf;
            for (size_t i = 0; i < std::size(sizes); ++i) {
                LinkFrame f;
                if (!p.worker->recv(f, buf, werr) || !p.worker->send((uint16_t) (f.type + 1), buf.data(), buf.size(), werr)) return;
            }
        });
        bool all = true;
        std::string err;
        for (size_t i = 0; i < std::size(sizes) && all; ++i) {
            const std::vector<uint8_t> out = pattern(sizes[i], (uint32_t) i);
            // the payload leaves as three parts (one of them empty when it is short): the frame must not show the cuts
            const size_t a = out.size() / 3, b = out.size() / 2;
            const LinkPart parts[] = {{out.data(), a}, {out.data() + a, b - a}, {out.data() + b, out.size() - b}};
            all = p.master->send_parts((uint16_t) (10 + i), parts, 3, err);
            LinkFrame f;
            all = all && p.master->recv_head(f, err) && f.type == 11 + i && f.seq == i && f.bytes == out.size();
            // and comes back in two reads, as a receiver filling two buffers of its own does
            std::vector<uint8_t> in(out.size());
            const size_t half = in.size() / 2;
            all = all && (half == 0 || p.master->recv_body(in.data(), half, err)) &&
                  (in.size() == half || p.master->recv_body(in.data() + half, in.size() - half, err)) && in == out;
        }
        echo.join();
        check(all && werr.empty(), "frames of 0 bytes to 20 MiB come back whole and in order" + tag + (err.empty() ? "" : ": " + err) +
                                       (werr.empty() ? "" : ": " + werr));
        const basalt::platform::LinkCounts n = p.master->counts();
        check(n.frames_out == std::size(sizes) && n.frames_in == std::size(sizes) && n.bytes_out == n.bytes_in && n.bytes_out > ((size_t) 23 << 20),
              "the counts say what crossed" + tag);

        {   // a frame's payload has to be read before the next header
            std::string e1, e2;
            const uint8_t four[4] = {1, 2, 3, 4};
            LinkFrame f;
            uint8_t got[4] = {};
            const bool sent = p.worker->send(7, four, sizeof four, e1) && p.master->recv_head(f, e1);
            const bool refused = sent && !p.master->recv_head(f, e2) && !e2.empty();
            const bool over = sent && !p.master->recv_body(got, 5, e2);
            check(refused && over && p.master->recv_body(got, 4, e1) && std::memcmp(got, four, 4) == 0,
                  "a payload left unread, or asked for past its end, is refused" + tag);
        }
        {
            std::string e;
            check(!p.master->send(0xff00, nullptr, 0, e) && !e.empty(), "the link's own frame types are refused to a caller" + tag);
        }
        {   // silence: a receive gives up after the timeout and says so
            LinkOptions quick = opt;
            quick.timeout_ms = 150;
            Pair q = open_pair(quick);
            LinkFrame f;
            std::string e;
            check(q.master && q.worker && !q.master->recv_head(f, e) && e.find("no data") != std::string::npos, "a silent peer is a timeout" + tag);
        }
        {   // the worker goes away: the master's receive ends with the reason, at once
            p.worker.reset();
            LinkFrame f;
            std::string e;
            check(!p.master->recv_head(f, e) && e.find("gone") != std::string::npos, "a peer that left is named as gone" + tag);
        }
    }
    {   // two connections as one link (--node-back): the master sends on its own and reads what the worker opened
        LinkOptions opt;
        opt.timeout_ms = 5000;
        Pair fwd = open_pair(opt), back = open_pair(opt);   // fwd: master -> worker; back: opened by the worker
        check(fwd.master && fwd.worker && back.master && back.worker, "two pairs open" + (fwd.err + back.err));
        if (fwd.master && fwd.worker && back.master && back.worker) {
            // the master sends on fwd and receives on back (opened from the worker's side: back.master is the worker's out)
            std::unique_ptr<NodeLink> master = basalt::platform::pair_links(std::move(fwd.master), std::move(back.worker));
            std::unique_ptr<NodeLink> worker = basalt::platform::pair_links(std::move(back.master), std::move(fwd.worker));
            check(master && worker && !basalt::platform::pair_links(nullptr, nullptr), "pair_links joins two and refuses a missing one");
            const size_t sizes[] = {0, 7, 65536 + 3, (size_t) 5 << 20};
            std::string werr;
            std::thread echo([&] {
                std::vector<uint8_t> buf;
                for (size_t i = 0; i < std::size(sizes); ++i) {
                    LinkFrame f;
                    if (!worker->recv(f, buf, werr) || !worker->send((uint16_t) (f.type + 1), buf.data(), buf.size(), werr)) return;
                }
            });
            bool all = true;
            std::string err;
            for (size_t i = 0; i < std::size(sizes) && all; ++i) {
                const std::vector<uint8_t> out = pattern(sizes[i], (uint32_t) (100 + i));
                LinkFrame f;
                std::vector<uint8_t> got;
                all = master->send((uint16_t) (10 + i), out.data(), out.size(), err) && master->recv(f, got, err) && f.type == 11 + i &&
                      f.seq == i && got == out;
            }
            echo.join();
            const basalt::platform::LinkCounts n = master->counts();
            check(all && werr.empty(), "frames go out on one connection and come back whole on the other" + (err.empty() ? "" : ": " + err) + werr);
            check(n.frames_out == std::size(sizes) && n.frames_in == std::size(sizes) && n.bytes_out == n.bytes_in,
                  "the joined link counts what left on one and arrived on the other");
            check(master->peer().find("back from") != std::string::npos, "its peer names both connections");
        }
    }
    {   // nobody listening: connect fails with the address in the message
        std::string lerr, e, saw;
        std::unique_ptr<NodeListener> l = NodeListener::open("127.0.0.1", 0, lerr);
        const int port = l ? l->port() : 1;
        l.reset();
        LinkOptions opt;
        opt.timeout_ms = 2000;
        check(!NodeLink::connect("127.0.0.1", port, opt, "", saw, e) && e.find("127.0.0.1") != std::string::npos, "no listener: connect fails and names the address");
    }
    {   // a worker that serves one master at a time: a master that connects while the first one is quiet takes the link
        std::string lerr, werr, saw, e;
        std::unique_ptr<NodeListener> l = NodeListener::open("127.0.0.1", 0, lerr);
        LinkOptions wopt;
        wopt.timeout_ms = 0;   // the worker waits for ever between frames, as a real one does
        wopt.wake_fd = l ? l->fd() : -1;
        std::unique_ptr<NodeLink> first_w, second_w, first_m, second_m;
        std::string wsaw;   // each thread its own: the two ends' hellos land at once
        std::thread t([&] { first_w = l->accept(wopt, "worker", wsaw, werr); });
        first_m = NodeLink::connect("127.0.0.1", l->port(), LinkOptions{}, "master", saw, e);
        t.join();
        bool ended = false;
        std::string why;
        std::thread waiter([&] {
            LinkFrame f;
            ended = !first_w->recv_head(f, why);
        });
        std::string saw2, e2;
        std::thread t2([&] { second_m = NodeLink::connect("127.0.0.1", l->port(), LinkOptions{}, "master", saw2, e2); });
        waiter.join();   // the first link's wait ends because a node is waiting on the listener
        std::string saw3;
        second_w = l->accept(wopt, "worker", saw3, werr);
        t2.join();
        const uint8_t two[2] = {5, 6};
        LinkFrame f;
        uint8_t got[2] = {};
        const bool moved = second_m && second_w && second_m->send(9, two, 2, e) && second_w->recv_head(f, e) && second_w->recv_body(got, 2, e) &&
                           got[0] == 5 && got[1] == 6;
        check(l && ended && why.find("another node connected") != std::string::npos && moved,
              "a master that reconnects takes over a worker waiting on a quiet link");
    }
    {   // a quiet master pings; a worker waiting between frames skips the pings and reads the next frame in its place
        std::string lerr, werr, saw, e;
        std::unique_ptr<NodeListener> l = NodeListener::open("127.0.0.1", 0, lerr);
        LinkOptions wopt;
        wopt.timeout_ms = 0;
        wopt.wake_fd = l ? l->fd() : -1;
        LinkOptions mopt;
        mopt.timeout_ms = 5000;
        mopt.idle_ping_ms = 40;
        std::unique_ptr<NodeLink> w, m;
        std::string wsaw;
        std::thread t([&] { w = l->accept(wopt, "worker", wsaw, werr); });
        m = NodeLink::connect("127.0.0.1", l->port(), mopt, "master", saw, e);
        t.join();
        LinkFrame f;
        uint8_t got[3] = {};
        bool read = false;
        std::thread reader([&] { read = w->recv_head(f, werr) && f.type == 7 && f.seq == 0 && f.bytes == 3 && w->recv_body(got, 3, werr); });
        std::this_thread::sleep_for(std::chrono::milliseconds(400));   // ten periods of quiet
        const uint8_t three[3] = {1, 2, 3};
        const bool sent = m && m->send(7, three, 3, e);
        reader.join();
        const auto mc = m->counts(), wc = w->counts();
        check(sent && read && got[2] == 3 && mc.pings_out >= 3 && wc.pings_in == mc.pings_out && wc.frames_in == 1 && mc.frames_out == 1,
              "a quiet link pings (" + std::to_string(mc.pings_out) + "), the reader skips them, frames keep their order" + e + werr);
        // the pings and the sender take turns: frames sent while the pinger runs arrive whole and in order
        bool all = true;
        std::thread r2([&] {
            for (int i = 0; i < 200 && all; ++i) {
                LinkFrame g;
                uint32_t v = 0;
                all = w->recv_head(g, werr) && g.bytes == 4 && w->recv_body(&v, 4, werr) && v == (uint32_t) i;
            }
        });
        for (uint32_t i = 0; i < 200; ++i) {
            if (!m->send(8, &i, 4, e)) break;
            if (i % 20 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(50));   // quiet long enough for pings in between
        }
        r2.join();
        check(all && werr.empty() && m->counts().pings_out > mc.pings_out, "frames and pings interleave without mixing");
        {
            // looking for a frame: pings are not one, and what is there stays for recv_head
            const bool none = !w->readable(300000);
            const uint8_t one = 9;
            const bool there = m->send(10, &one, 1, e) && w->readable(1000000) && w->readable(0);
            LinkFrame g2;
            uint8_t v = 0;
            check(none && there && w->recv_head(g2, werr) && g2.type == 10 && w->recv_body(&v, 1, werr) && v == 9 && !w->readable(0),
                  "a node that looks for a frame passes over the pings");
        }
        // a look at what comes: a ping is nothing, a frame is named and stays, the link's end is a thing to read
        uint16_t type = 9;
        const uint64_t before = m->counts().pings_out;
        const bool quiet = !w->ready(200, type) && type == 0 && m->counts().pings_out > before;
        const uint8_t one = 42;
        const auto t0 = std::chrono::steady_clock::now();
        const bool named = m->send(11, &one, 1, e) && w->ready(5000, type) && type == 11 && w->ready(0, type) && type == 11 &&
                           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2);
        LinkFrame g;
        uint8_t back = 0;
        const bool taken = w->recv_head(g, werr) && g.type == 11 && g.bytes == 1 && w->recv_body(&back, 1, werr) && back == 42;
        check(quiet && named && taken, "a look between frames: pings pass, a frame is named and stays to be read");
        m.reset();
        while (w->ready(1000, type) && type != 0) (void) w->recv_head(g, werr);
        check(type == 0 && !w->recv_head(g, werr), "a look at an ended link returns at once, and the read says why");
    }
    return failures;
#endif
}
