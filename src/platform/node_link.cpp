// src/platform/node_link.cpp - see include/basalt/platform/node_link.hpp.
#include "basalt/platform/node_link.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace basalt::platform {

bool NodeLink::recv(LinkFrame& f, std::vector<uint8_t>& payload, std::string& err) {
    if (!recv_head(f, err)) return false;
    payload.resize((size_t) f.bytes);
    return f.bytes == 0 || recv_body(payload.data(), payload.size(), err);
}

namespace {
class PairLink final : public NodeLink {
public:
    PairLink(std::unique_ptr<NodeLink> out, std::unique_ptr<NodeLink> in) : out_(std::move(out)), in_(std::move(in)) {}
    bool send_parts(uint16_t type, const LinkPart* parts, size_t n_parts, std::string& err) override {
        return out_->send_parts(type, parts, n_parts, err);
    }
    bool recv_head(LinkFrame& f, std::string& err) override { return in_->recv_head(f, err); }
    bool ready(int wait_ms, uint16_t& type) override { return in_->ready(wait_ms, type); }
    bool recv_body(void* dst, size_t bytes, std::string& err) override { return in_->recv_body(dst, bytes, err); }
    bool readable(int wait_us) override { return in_->readable(wait_us); }
    LinkCounts counts() const override {
        const LinkCounts o = out_->counts(), i = in_->counts();
        return {o.frames_out, o.bytes_out, i.frames_in, i.bytes_in, o.pings_out, i.pings_in};
    }
    std::string peer() const override { return out_->peer() + " (back from " + in_->peer() + ")"; }

private:
    std::unique_ptr<NodeLink> out_, in_;
};
}  // namespace

std::unique_ptr<NodeLink> pair_links(std::unique_ptr<NodeLink> out, std::unique_ptr<NodeLink> in) {
    if (!out || !in) return nullptr;
    return std::make_unique<PairLink>(std::move(out), std::move(in));
}

bool parse_host_port(const std::string& s, std::string& host, int& port) {
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon + 1 >= s.size()) return false;
    std::string h = s.substr(0, colon);
    if (h.size() >= 2 && h.front() == '[' && h.back() == ']') h = h.substr(1, h.size() - 2);
    else if (h.find(':') != std::string::npos) return false;   // a bare IPv6 address has no port to split off
    long p = 0;
    for (size_t i = colon + 1; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        p = p * 10 + (s[i] - '0');
        if (p > 65535) return false;
    }
    if (h.empty() || p <= 0) return false;
    host = h;
    port = (int) p;
    return true;
}

#if defined(_WIN32)

namespace {
const char* const kUnsupported = "node links are built for Linux only";
}
std::unique_ptr<NodeLink> NodeLink::connect(const std::string&, int, const LinkOptions&, const std::string&, std::string&, std::string& err) {
    err = kUnsupported;
    return nullptr;
}
std::unique_ptr<NodeListener> NodeListener::open(const std::string&, int, std::string& err) {
    err = kUnsupported;
    return nullptr;
}

#else

namespace {

static_assert(std::endian::native == std::endian::little, "the link's header is written as the machine holds it");

constexpr uint32_t kMagic = 0x4b4c4e42;       // "BNLK"
constexpr uint16_t kVersion = 2;              // 2: pings (a version 1 end would read one as a stream out of step)
constexpr uint16_t kHello = 0xffff;           // the link's own frames; a caller's types stay below 0xff00
constexpr uint16_t kPing = 0xfffe;            // sent when the link has been quiet (LinkOptions::idle_ping_ms); skipped on receive
constexpr uint64_t kHelloSeq = ~0ull;
constexpr uint64_t kPingSeq = ~0ull - 1;      // a ping counts in neither direction's sequence
constexpr uint64_t kHelloMax = 64 * 1024;
constexpr uint64_t kPayloadMax = 1ull << 36;   // 64 GiB: a size past it is a stream out of step, not a frame

struct WireHead {
    uint32_t magic;
    uint16_t version;
    uint16_t type;
    uint64_t seq;
    uint64_t bytes;
};
static_assert(sizeof(WireHead) == 24);

using Clock = std::chrono::steady_clock;

int64_t us_since(Clock::time_point t0) { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count(); }

void relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

std::string sys_error(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

std::string name_of(const sockaddr_storage& a) {
    char host[INET6_ADDRSTRLEN] = "?";
    int port = 0;
    if (a.ss_family == AF_INET) {
        const sockaddr_in& v4 = reinterpret_cast<const sockaddr_in&>(a);
        inet_ntop(AF_INET, &v4.sin_addr, host, sizeof host);
        port = ntohs(v4.sin_port);
        return std::string(host) + ":" + std::to_string(port);
    }
    if (a.ss_family == AF_INET6) {
        const sockaddr_in6& v6 = reinterpret_cast<const sockaddr_in6&>(a);
        inet_ntop(AF_INET6, &v6.sin6_addr, host, sizeof host);
        port = ntohs(v6.sin6_port);
        return "[" + std::string(host) + "]:" + std::to_string(port);
    }
    return host;
}

class TcpLink final : public NodeLink {
public:
    TcpLink(int fd, const LinkOptions& opt) : fd_(fd), opt_(opt) {
        const int one = 1;
        setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);   // a window's rows leave when they are written
        setsockopt(fd_, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
        if (opt_.buffer_bytes > 0) {
            setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &opt_.buffer_bytes, sizeof opt_.buffer_bytes);
            setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &opt_.buffer_bytes, sizeof opt_.buffer_bytes);
        }
        if (opt_.timeout_ms > 0) {
            const timeval tv{opt_.timeout_ms / 1000, (opt_.timeout_ms % 1000) * 1000};
            setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        }
        sockaddr_storage a{};
        socklen_t len = sizeof a;
        if (getpeername(fd_, reinterpret_cast<sockaddr*>(&a), &len) == 0) peer_ = name_of(a);
    }
    ~TcpLink() override {
        if (pinger_.joinable()) {
            {
                std::lock_guard<std::mutex> g(stop_mu_);
                stop_ = true;
            }
            stop_cv_.notify_all();
            pinger_.join();
        }
        if (fd_ >= 0) ::close(fd_);
    }

    // After the hellos: the thread that keeps a quiet link alive, if the options ask for one.
    void start_pings() {
        if (opt_.idle_ping_ms <= 0) return;
        last_send_ms_ = now_ms();
        pinger_ = std::thread([this] { ping_loop(); });
    }

    // Both ends say hello first and read the other's after: the two small frames cross in the socket buffers.
    bool greet(const std::string& hello, std::string& peer_hello, std::string& err) {
        if (hello.size() > kHelloMax) {
            err = "the link's hello is longer than 64 KiB";
            return false;
        }
        const LinkPart p{hello.data(), hello.size()};
        if (!write_frame(kHello, kHelloSeq, &p, hello.empty() ? 0 : 1, err)) return false;
        WireHead h{};
        if (!read_exact(&h, sizeof h, err)) return false;
        if (h.magic != kMagic) {
            err = "the peer at " + peer_ + " is not a node link";
            return false;
        }
        if (h.version != kVersion) {
            err = "the peer at " + peer_ + " speaks link version " + std::to_string(h.version) + ", this build " + std::to_string(kVersion);
            return false;
        }
        if (h.type != kHello || h.bytes > kHelloMax) {
            err = "the peer at " + peer_ + " did not start with a hello";
            return false;
        }
        peer_hello.resize((size_t) h.bytes);
        return h.bytes == 0 || read_exact(peer_hello.data(), peer_hello.size(), err);
    }

    bool send_parts(uint16_t type, const LinkPart* parts, size_t n_parts, std::string& err) override {
        if (type >= 0xff00) {
            err = "frame types from 0xff00 are the link's own";
            return false;
        }
        std::lock_guard<std::mutex> g(send_mu_);
        if (!write_frame(type, seq_out_, parts, n_parts, err)) return false;
        ++seq_out_;
        last_send_ms_ = now_ms();
        return true;
    }

    bool recv_head(LinkFrame& f, std::string& err) override {
        if (body_left_ != 0) {
            err = "the last frame's payload was not read whole";
            return false;
        }
        for (;;) {
            if (opt_.wake_fd >= 0) {   // between frames: a node waiting on the listener takes this link's place
                pollfd pf[2] = {{fd_, POLLIN, 0}, {opt_.wake_fd, POLLIN, 0}};
                for (;;) {
                    const int r = ::poll(pf, 2, -1);
                    if (r < 0 && errno == EINTR) continue;
                    if (r < 0) {
                        err = sys_error("the link's wait failed");
                        return false;
                    }
                    if (pf[0].revents) break;   // a frame, or the link's end: read as always
                    if (pf[1].revents & POLLIN) {
                        err = "another node connected while " + peer_ + " was quiet: the link passes to it";
                        return false;
                    }
                }
            }
            WireHead h{};
            if (!read_exact(&h, sizeof h, err)) return false;
            if (h.magic != kMagic || h.version != kVersion || h.bytes > kPayloadMax) {
                err = "the stream from " + peer_ + " is out of step (a header that is not one)";
                return false;
            }
            if (h.type == kPing && h.seq == kPingSeq && h.bytes == 0) {   // the other end kept a quiet link alive
                ++n_.pings_in;
                continue;
            }
            if (h.seq != seq_in_) {
                err = "the stream from " + peer_ + " is out of step (frame " + std::to_string(h.seq) + " where " + std::to_string(seq_in_) + " was due)";
                return false;
            }
            ++seq_in_;
            ++n_.frames_in;
            body_left_ = h.bytes;
            f.type = h.type;
            f.seq = h.seq;
            f.bytes = h.bytes;
            return true;
        }
    }

    bool ready(int wait_ms, uint16_t& type) override {
        type = 0;
        const Clock::time_point t0 = Clock::now();
        for (;;) {
            WireHead h{};
            const ssize_t r = body_left_ == 0 ? ::recv(fd_, &h, sizeof h, MSG_PEEK | MSG_DONTWAIT) : 0;
            if (r == 0 || (r < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) return true;
            const bool whole = r == (ssize_t) sizeof h;
            if (whole && h.type == kPing && h.seq == kPingSeq && h.bytes == 0) {
                std::string e;
                if (!read_exact(&h, sizeof h, e)) return true;
                ++n_.pings_in;
                continue;
            }
            if (whole) {
                type = h.magic == kMagic && h.version == kVersion ? h.type : 0;
                return true;
            }
            const int64_t left = wait_ms - us_since(t0) / 1000;
            if (left <= 0) return false;
            pollfd pf{fd_, POLLIN, 0};
            if (r > 0) std::this_thread::sleep_for(std::chrono::microseconds(50));   // a header cut in two: poll would not wait for its rest
            else (void) ::poll(&pf, 1, (int) left);
        }
    }

    bool recv_body(void* dst, size_t bytes, std::string& err) override {
        if (bytes > body_left_) {
            err = "more was asked of a frame than its payload holds";
            return false;
        }
        if (!read_exact(dst, bytes, err)) return false;
        body_left_ -= bytes;
        n_.bytes_in += bytes;
        return true;
    }

    bool readable(int wait_us) override {
        const auto t0 = Clock::now();
        for (;;) {
            WireHead h{};
            const ssize_t r = ::recv(fd_, &h, sizeof h, MSG_DONTWAIT | MSG_PEEK);
            if (r == (ssize_t) sizeof h && h.magic == kMagic && h.type == kPing && h.seq == kPingSeq && h.bytes == 0) {
                (void) !::recv(fd_, &h, sizeof h, 0);
                ++n_.pings_in;
                continue;
            }
            if (r == (ssize_t) sizeof h || r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return true;
            const int64_t left = wait_us - us_since(t0);
            if (left <= 0) return false;
            if (left < 2000) {
                relax();
                continue;
            }
            pollfd pf{fd_, POLLIN, 0};
            (void) ::poll(&pf, 1, (int) (left / 1000 - 1));
        }
    }

    LinkCounts counts() const override {
        LinkCounts c = n_;
        c.pings_out = pings_.load();
        return c;
    }
    std::string peer() const override { return peer_; }

private:
    bool write_frame(uint16_t type, uint64_t seq, const LinkPart* parts, size_t n_parts, std::string& err) {
        WireHead h{kMagic, kVersion, type, seq, 0};
        std::vector<iovec> iov;
        iov.reserve(n_parts + 1);
        iov.push_back({&h, sizeof h});
        for (size_t i = 0; i < n_parts; ++i) {
            if (parts[i].bytes == 0) continue;
            h.bytes += parts[i].bytes;
            iov.push_back({const_cast<void*>(parts[i].data), parts[i].bytes});
        }
        size_t at = 0;
        while (at < iov.size()) {
            msghdr m{};
            m.msg_iov = iov.data() + at;
            m.msg_iovlen = std::min<size_t>(iov.size() - at, 64);
            const ssize_t w = ::sendmsg(fd_, &m, MSG_NOSIGNAL);
            if (w < 0) {
                if (errno == EINTR) continue;
                err = errno == EAGAIN || errno == EWOULDBLOCK ? "the peer at " + peer_ + " took no data in " + std::to_string(opt_.timeout_ms) + " ms"
                    : errno == EPIPE || errno == ECONNRESET   ? "the peer at " + peer_ + " is gone (the link closed)"
                                                              : sys_error("the link's write failed");
                return false;
            }
            size_t left = (size_t) w;
            while (left > 0 && at < iov.size()) {
                if (left >= iov[at].iov_len) {
                    left -= iov[at].iov_len;
                    ++at;
                } else {
                    iov[at].iov_base = static_cast<char*>(iov[at].iov_base) + left;
                    iov[at].iov_len -= left;
                    left = 0;
                }
            }
        }
        if (type != kHello && type != kPing) {
            ++n_.frames_out;
            n_.bytes_out += h.bytes;
        }
        return true;
    }

    // Reads `n` bytes. With nothing in the socket it polls without sleeping for `spin_us`, then blocks: the first
    // takes the scheduler's wake-up out of a round trip, the second keeps an idle link from holding a core.
    bool read_exact(void* dst, size_t n, std::string& err) {
        char* p = static_cast<char*>(dst);
        bool waiting = false;
        Clock::time_point t0;
        while (n > 0) {
            const ssize_t r = ::recv(fd_, p, n, MSG_DONTWAIT);
            if (r > 0) {
                p += r;
                n -= (size_t) r;
                waiting = false;
                continue;
            }
            if (r == 0) {
                err = "the peer at " + peer_ + " is gone (the link closed)";
                return false;
            }
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                err = errno == ECONNRESET ? "the peer at " + peer_ + " is gone (the link closed)" : sys_error("the link's read failed");
                return false;
            }
            if (!waiting) {
                waiting = true;
                t0 = Clock::now();
            }
            const int64_t waited = us_since(t0);
            if (waited < opt_.spin_us) {
                relax();
                continue;
            }
            if (opt_.timeout_ms > 0 && waited >= (int64_t) opt_.timeout_ms * 1000) {
                err = "no data from the peer at " + peer_ + " in " + std::to_string(opt_.timeout_ms) + " ms";
                return false;
            }
            pollfd pf{fd_, POLLIN, 0};
            const int wait_ms = opt_.timeout_ms > 0 ? (int) std::max<int64_t>(1, opt_.timeout_ms - waited / 1000) : -1;
            if (::poll(&pf, 1, wait_ms) < 0 && errno != EINTR) {
                err = sys_error("the link's wait failed");
                return false;
            }
        }
        return true;
    }

    static int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }

    // Wakes a few times per period; when nothing has left for `idle_ping_ms`, sends a ping between two of the sender's
    // frames. A ping that fails ends the thread: the link is gone, and the sender's next frame says so.
    void ping_loop() {
        const int64_t period = opt_.idle_ping_ms;
        const auto step = std::chrono::milliseconds(std::max<int64_t>(10, std::min<int64_t>(period / 4, 5000)));
        std::unique_lock<std::mutex> lk(stop_mu_);
        while (!stop_cv_.wait_for(lk, step, [this] { return stop_; })) {
            if (now_ms() - last_send_ms_.load() < period) continue;
            std::lock_guard<std::mutex> g(send_mu_);
            if (now_ms() - last_send_ms_.load() < period) continue;   // the sender went first
            std::string perr;
            if (!write_frame(kPing, kPingSeq, nullptr, 0, perr)) return;
            ++pings_;
            last_send_ms_ = now_ms();
        }
    }

    int fd_ = -1;
    LinkOptions opt_;
    std::string peer_ = "?";
    uint64_t seq_out_ = 0, seq_in_ = 0, body_left_ = 0;
    LinkCounts n_;
    std::mutex send_mu_;                    // one frame at a time on the socket: the sender's and the pinger's
    std::atomic<int64_t> last_send_ms_{0};
    std::atomic<uint64_t> pings_{0};
    std::thread pinger_;
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_ = false;
};

// Waits until `fd` is readable (an accept) or writable (a connect), up to the timeout. 1 ready, 0 timed out, -1 error.
int wait_fd(int fd, short events, int timeout_ms) {
    pollfd pf{fd, events, 0};
    for (;;) {
        const int r = ::poll(&pf, 1, timeout_ms > 0 ? timeout_ms : -1);
        if (r < 0 && errno == EINTR) continue;
        return r < 0 ? -1 : r == 0 ? 0 : 1;
    }
}

class TcpListener final : public NodeListener {
public:
    TcpListener(int fd, int port) : fd_(fd), port_(port) {}
    ~TcpListener() override {
        if (fd_ >= 0) ::close(fd_);
    }
    int port() const override { return port_; }
    int fd() const override { return fd_; }
    std::unique_ptr<NodeLink> accept(const LinkOptions& opt, const std::string& hello, std::string& peer_hello, std::string& err) override {
        const int ready = wait_fd(fd_, POLLIN, opt.timeout_ms);
        if (ready <= 0) {
            err = ready == 0 ? "no node connected in " + std::to_string(opt.timeout_ms) + " ms" : sys_error("the listener's wait failed");
            return nullptr;
        }
        const int fd = ::accept(fd_, nullptr, nullptr);
        if (fd < 0) {
            err = sys_error("accepting a node failed");
            return nullptr;
        }
        auto link = std::make_unique<TcpLink>(fd, opt);
        if (!link->greet(hello, peer_hello, err)) return nullptr;
        link->start_pings();
        return link;
    }

private:
    int fd_ = -1;
    int port_ = 0;
};

struct AddrList {
    addrinfo* head = nullptr;
    ~AddrList() {
        if (head) freeaddrinfo(head);
    }
};

bool resolve(const std::string& host, int port, bool passive, AddrList& out, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = passive ? AI_PASSIVE : 0;
    const std::string service = std::to_string(port);
    const int rc = getaddrinfo(host.empty() ? nullptr : host.c_str(), service.c_str(), &hints, &out.head);
    if (rc != 0) {
        err = "no address for " + host + ": " + gai_strerror(rc);
        return false;
    }
    return true;
}

}  // namespace

std::unique_ptr<NodeLink> NodeLink::connect(const std::string& host, int port, const LinkOptions& opt, const std::string& hello,
                                            std::string& peer_hello, std::string& err) {
    AddrList addrs;
    if (!resolve(host, port, false, addrs, err)) return nullptr;
    std::string last = "no address for " + host;
    for (const addrinfo* a = addrs.head; a != nullptr; a = a->ai_next) {
        const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) {
            last = sys_error("opening a socket failed");
            continue;
        }
        const int flags = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);   // so the connect can time out
        int rc = ::connect(fd, a->ai_addr, a->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            const int ready = wait_fd(fd, POLLOUT, opt.timeout_ms);
            int so_err = 0;
            socklen_t len = sizeof so_err;
            if (ready == 1 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) rc = 0;
            else errno = ready == 0 ? ETIMEDOUT : so_err ? so_err : errno;
        }
        if (rc < 0) {
            last = "connecting to " + host + ":" + std::to_string(port) + " failed: " + std::strerror(errno);
            ::close(fd);
            continue;
        }
        fcntl(fd, F_SETFL, flags);
        auto link = std::make_unique<TcpLink>(fd, opt);
        if (!link->greet(hello, peer_hello, err)) return nullptr;
        link->start_pings();
        return link;
    }
    err = last;
    return nullptr;
}

std::unique_ptr<NodeListener> NodeListener::open(const std::string& bind, int port, std::string& err) {
    AddrList addrs;
    if (!resolve(bind, port, true, addrs, err)) return nullptr;
    std::string last = "no address to listen on";
    for (const addrinfo* a = addrs.head; a != nullptr; a = a->ai_next) {
        const int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) {
            last = sys_error("opening a socket failed");
            continue;
        }
        const int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_storage got{};
        socklen_t len = sizeof got;
        if (::bind(fd, a->ai_addr, a->ai_addrlen) < 0 || ::listen(fd, 4) < 0 || getsockname(fd, reinterpret_cast<sockaddr*>(&got), &len) < 0) {
            last = "listening on " + (bind.empty() ? std::string("*") : bind) + ":" + std::to_string(port) + " failed: " + std::strerror(errno);
            ::close(fd);
            continue;
        }
        const int bound = got.ss_family == AF_INET6 ? ntohs(reinterpret_cast<const sockaddr_in6&>(got).sin6_port)
                                                    : ntohs(reinterpret_cast<const sockaddr_in&>(got).sin_port);
        return std::make_unique<TcpListener>(fd, bound);
    }
    err = last;
    return nullptr;
}

#endif

}  // namespace basalt::platform
