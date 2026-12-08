// src/program/link_main.cpp - basalt-link: what the link between two nodes costs, measured with the engine's own
// transport (include/basalt/platform/node_link.hpp), before a model is split over it.
//
//   basalt-link serve [--bind ADDR] [--port 8092] [--spin-us N] [--once]      on the worker
//   basalt-link probe HOST:PORT [--spin-us N] [--rounds N] [--json]           on the master
//
// A two-node decode window is one round trip: rows up, a few tokens down, and the wait for the answer is time no
// card computes. A prompt chunk is a large one-way payload, where the bandwidth decides. The probe times both shapes:
// round trips from 64 bytes to 1 MiB up with a 64-byte answer, and 16 MiB each way. `--spin-us` is the receive
// polling both ends would run with (the worker's waits are inside every round trip, so give `serve` the same value).
#include "basalt/platform/node_link.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
using namespace basalt::platform;

constexpr uint16_t kEcho = 1;    // payload: u64 answer size, then filler; answered by kReply of that size
constexpr uint16_t kReply = 2;
constexpr uint16_t kBye = 3;
constexpr uint64_t kReplyMax = 256ull << 20;

int usage() {
    std::fprintf(stderr,
                 "basalt-link serve [--bind ADDR] [--port 8092] [--spin-us N] [--once]\n"
                 "basalt-link probe HOST:PORT [--spin-us N] [--rounds N] [--json]\n"
                 "  serve     answers a probe; --once ends after the first one\n"
                 "  probe     times round trips and one-way payloads over the link\n"
                 "  --spin-us a receive polls the socket this long before it sleeps (0: sleeps at once)\n");
    return 2;
}

bool int_arg(const char* s, int lo, int hi, int& out) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi) return false;
    out = (int) v;
    return true;
}

int serve(const std::string& bind, int port, const LinkOptions& opt, bool once) {
    std::string err;
    std::unique_ptr<NodeListener> l = NodeListener::open(bind, port, err);
    if (!l) {
        std::fprintf(stderr, "basalt-link: %s\n", err.c_str());
        return 1;
    }
    std::printf("basalt-link: listening on %s:%d, spin %d us\n", bind.c_str(), l->port(), opt.spin_us);
    std::fflush(stdout);
    std::vector<uint8_t> in, out;
    LinkOptions wait = opt;
    wait.timeout_ms = 0;   // a worker waits for its master as long as it takes
    for (;;) {
        std::string hello;
        std::unique_ptr<NodeLink> link = l->accept(wait, "basalt-link serve", hello, err);
        if (!link) {
            std::fprintf(stderr, "basalt-link: %s\n", err.c_str());
            if (once) return 1;
            continue;
        }
        std::printf("basalt-link: %s connected (%s)\n", link->peer().c_str(), hello.c_str());
        std::fflush(stdout);
        for (;;) {
            LinkFrame f;
            if (!link->recv(f, in, err)) {
                std::printf("basalt-link: %s\n", err.c_str());
                break;
            }
            if (f.type == kBye) break;
            uint64_t want = 0;
            if (f.type != kEcho || in.size() < sizeof want) {
                std::printf("basalt-link: a frame that is not a probe's, closing\n");
                break;
            }
            std::memcpy(&want, in.data(), sizeof want);
            if (want > kReplyMax) want = kReplyMax;
            if (out.size() < want) out.resize((size_t) want, 0x5a);
            if (!link->send(kReply, out.data(), (size_t) want, err)) {
                std::printf("basalt-link: %s\n", err.c_str());
                break;
            }
        }
        const LinkCounts n = link->counts();
        std::printf("basalt-link: done with %s, %llu frames in, %.1f MiB in, %.1f MiB out\n", link->peer().c_str(), (unsigned long long) n.frames_in,
                    (double) n.bytes_in / 1048576.0, (double) n.bytes_out / 1048576.0);
        std::fflush(stdout);
        if (once) return 0;
    }
}

struct Shape {
    const char* name;
    size_t up, down;
    int rounds;   // at --rounds 1000; the large ones run fewer
};

struct Timed {
    Shape shape;
    int rounds = 0;
    double min_us = 0, p50_us = 0, p99_us = 0, mib_s = 0;
};

std::string size_word(size_t b) {
    char buf[32];
    if (b >= 1048576) std::snprintf(buf, sizeof buf, "%zu MiB", b >> 20);
    else if (b >= 1024) std::snprintf(buf, sizeof buf, "%zu KiB", b >> 10);
    else std::snprintf(buf, sizeof buf, "%zu B", b);
    return buf;
}

int probe(const std::string& target, const LinkOptions& opt, int rounds, bool json) {
    std::string host, err, hello;
    int port = 0;
    if (!parse_host_port(target, host, port)) {
        std::fprintf(stderr, "basalt-link: expected HOST:PORT, got %s\n", target.c_str());
        return 2;
    }
    std::unique_ptr<NodeLink> link = NodeLink::connect(host, port, opt, "basalt-link probe", hello, err);
    if (!link) {
        std::fprintf(stderr, "basalt-link: %s\n", err.c_str());
        return 1;
    }
    const Shape shapes[] = {
        {"ping", 64, 64, 1000},           {"window", (size_t) 16 << 10, 64, 1000},  {"window", (size_t) 64 << 10, 64, 1000},
        {"window", (size_t) 256 << 10, 64, 500}, {"window", (size_t) 1 << 20, 64, 250},    {"chunk up", (size_t) 16 << 20, 64, 30},
        {"chunk down", 64, (size_t) 16 << 20, 30},
    };
    std::vector<Timed> rows;
    std::vector<uint8_t> out((size_t) 16 << 20, 0xa5), in;
    using Clock = std::chrono::steady_clock;
    for (const Shape& s : shapes) {
        const int n = std::max(5, (int) ((int64_t) s.rounds * rounds / 1000));
        const int warm = std::max(2, n / 20);
        std::vector<double> us;
        us.reserve((size_t) n);
        const uint64_t want = s.down;
        std::memcpy(out.data(), &want, sizeof want);
        for (int i = 0; i < n + warm; ++i) {
            const Clock::time_point t0 = Clock::now();
            LinkFrame f;
            if (!link->send(kEcho, out.data(), s.up, err) || !link->recv(f, in, err) || f.type != kReply || f.bytes != s.down) {
                std::fprintf(stderr, "basalt-link: %s\n", err.empty() ? "an answer that is not the one asked for" : err.c_str());
                return 1;
            }
            if (i >= warm) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(us.begin(), us.end());
        Timed t;
        t.shape = s;
        t.rounds = n;
        t.min_us = us.front();
        t.p50_us = us[us.size() / 2];
        t.p99_us = us[std::min(us.size() - 1, us.size() * 99 / 100)];
        t.mib_s = (double) (s.up + s.down) / 1048576.0 / (t.p50_us / 1e6);
        rows.push_back(t);
    }
    link->send(kBye, nullptr, 0, err);
    if (json) {
        std::printf("{\"peer\":\"%s\",\"spin_us\":%d,\"shapes\":[", link->peer().c_str(), opt.spin_us);
        for (size_t i = 0; i < rows.size(); ++i)
            std::printf("%s{\"name\":\"%s\",\"up\":%zu,\"down\":%zu,\"rounds\":%d,\"min_us\":%.1f,\"p50_us\":%.1f,\"p99_us\":%.1f,\"mib_s\":%.1f}", i ? "," : "",
                        rows[i].shape.name, rows[i].shape.up, rows[i].shape.down, rows[i].rounds, rows[i].min_us, rows[i].p50_us, rows[i].p99_us, rows[i].mib_s);
        std::printf("]}\n");
        return 0;
    }
    std::printf("link to %s (%s), spin %d us\n", link->peer().c_str(), hello.c_str(), opt.spin_us);
    std::printf("%-11s %9s %9s %7s %10s %10s %10s %9s\n", "shape", "up", "down", "rounds", "min", "p50", "p99", "MiB/s");
    for (const Timed& t : rows)
        std::printf("%-11s %9s %9s %7d %7.0f us %7.0f us %7.0f us %9.1f\n", t.shape.name, size_word(t.shape.up).c_str(), size_word(t.shape.down).c_str(),
                    t.rounds, t.min_us, t.p50_us, t.p99_us, t.mib_s);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    std::string bind = "0.0.0.0", target;
    int port = 8092, rounds = 1000;
    bool once = false, json = false;
    LinkOptions opt;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--bind" && has) bind = argv[++i];
        else if (a == "--port" && has) {
            if (!int_arg(argv[++i], 1, 65535, port)) return usage();
        } else if (a == "--spin-us" && has) {
            if (!int_arg(argv[++i], 0, 1000000, opt.spin_us)) return usage();
        } else if (a == "--rounds" && has) {
            if (!int_arg(argv[++i], 10, 1000000, rounds)) return usage();
        } else if (a == "--once") once = true;
        else if (a == "--json") json = true;
        else if (!a.empty() && a[0] != '-' && target.empty()) target = a;
        else return usage();
    }
    if (cmd == "serve" && target.empty()) return serve(bind, port, opt, once);
    if (cmd == "probe" && !target.empty()) return probe(target, opt, rounds, json);
    return usage();
}
