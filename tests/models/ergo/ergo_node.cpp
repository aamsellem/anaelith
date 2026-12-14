// tests/models/ergo/ergo_node.cpp - Ergo over two nodes (models/ergo/node.hpp), by hand or on one machine.
//
//   ergo_node --loopback TINY.gguf TINY.basalt
//       the tiny model cut in two, the worker on a thread behind a real socket on 127.0.0.1: each position's logits
//       bitwise the one-card pass's, and its top token the reference's (a ctest)
//   ergo_node --worker PACK CUT PORT CARD_MIB [ORDER [LOCK_MIB]]
//   ergo_node --master PACK CUT HOST:PORT CARD_MIB TOKEN,TOKEN,... STEPS [ORDER] [LOGITS.f32]
//       the two halves on two machines: the master reads the prompt, then STEPS greedy tokens, timed. ORDER: each
//       block's experts most chosen first, read at start when the file exists (the card's experts), written at the end
//       from this run's router counts. LOGITS: every position's logits (prompt, then the steps), [positions][vocab] FP32.
//   ergo_node --master-gated PACK CUT HOST:PORT CARD_MIB TOKEN,TOKEN,... STEPS ROUNDS GATE_DIR ORDER [LOCK_MIB]
//       the prompt, then ROUNDS rounds of STEPS greedy tokens, round k starting once GATE_DIR/go<k> exists and
//       leaving GATE_DIR/done<k> when it ends: an outside script reads the disks' and the processes' counters at the
//       rounds' edges.
#include "ergo_reference.hpp"
#include "models/ergo/node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace ergo = basalt::models::ergo;
using basalt::platform::NodeListener;

namespace {

int fail(const std::string& err) {
    std::fprintf(stderr, "ergo_node: %s\n", err.c_str());
    return 1;
}

std::vector<std::vector<int>> read_order(const std::string& path) {
    std::vector<std::vector<int>> o;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        int l, e;
        if (!(ls >> l)) continue;
        if ((int) o.size() <= l) o.resize((size_t) l + 1);
        while (ls >> e) o[(size_t) l].push_back(e);
    }
    return o;
}

void write_order(const std::string& path, const std::vector<std::vector<int>>& o) {
    std::ofstream out(path);
    for (size_t l = 0; l < o.size(); ++l) {
        if (o[l].empty()) continue;
        out << l;
        for (int e : o[l]) out << ' ' << e;
        out << '\n';
    }
}

int loopback(const char* gguf, const char* pack_path) {
    std::string err;
    basalt::GgufFile gf(gguf);
    ergo::Geometry g;
    ergo::Pack pack;
    if (!ergo_ref::geometry_of(gf, g, err) || !ergo::open_pack(pack_path, pack, err)) return fail(err);
    const int cut = g.n_layers / 2;
    ergo::Forward whole;
    ergo::NodeWorker worker;
    if (!whole.load(pack, {}, 64, err) || !worker.open(pack, cut, 64, {}, err)) return fail(err);
    auto listener = NodeListener::open("127.0.0.1", 0, err);
    if (!listener) return fail(err);
    std::string werr;
    bool wok = false;
    std::thread wt([&] { wok = worker.serve(*listener, werr); });
    int bad = 0, agree = 0, n = 0;
    {
        ergo::NodeMaster master;
        if (!master.open(pack, cut, 64, {}, "127.0.0.1", listener->port(), err)) {
            wt.detach();
            return fail(err);
        }
        ergo_ref::Reference ref(gf, g);
        for (int32_t t : {2, 40, 77, 101, 5, 200, 33, 64, 9, 150, 151, 152}) {
            std::vector<float> x, wl, ml;
            std::vector<double> rl;
            int32_t top = -1;
            if (!whole.step(t, n, x, &wl, err) || !master.step(t, n, top, &ml, err)) return fail(err);
            ref.step(t, &rl);
            bad += ml.size() != wl.size() || std::memcmp(ml.data(), wl.data(), wl.size() * 4) != 0;
            const int32_t rtop = (int32_t) (std::max_element(rl.begin(), rl.end()) - rl.begin());
            agree += top == rtop;
            ++n;
        }
    }
    wt.join();
    if (!wok) return fail("worker: " + werr);
    std::printf("%s ergo two nodes over loopback: %d positions, logits bitwise the one-card pass's (%d differ), top-1 "
                "%d/%d with the reference\n", bad == 0 && agree == n ? "ok  " : "FAIL", n, bad, agree, n);
    return bad == 0 && agree == n ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    // leading flags: --write-order (the ORDER file is rewritten from the run's router counts; read-only otherwise),
    // --spin-us N (the CPU workers' wait before they sleep)
    bool write = false;
    int spin_us = 1000, chunk = 0;
    bool serve_many = false;
    while (argc > 1 && (std::string(argv[1]) == "--write-order" || std::string(argv[1]) == "--spin-us" ||
                        std::string(argv[1]) == "--chunk" || std::string(argv[1]) == "--serve-many")) {
        if (std::string(argv[1]) == "--serve-many") {
            serve_many = true;
            --argc, ++argv;
        } else if (std::string(argv[1]) == "--chunk" && argc > 2) {   // the master reads the prompt in chunks of N tokens
            chunk = std::atoi(argv[2]);
            argc -= 2, argv += 2;
        } else if (std::string(argv[1]) == "--write-order") {
            write = true;
            --argc, ++argv;
        } else if (argc > 2) {
            spin_us = std::atoi(argv[2]);
            argc -= 2, argv += 2;
        } else {
            break;
        }
    }
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--loopback" && argc == 4) return loopback(argv[2], argv[3]);
    std::string err;
    ergo::Pack pack;
    if ((mode == "--worker" && argc >= 6) || (mode == "--master" && argc >= 8)) {
        if (!ergo::open_pack(argv[2], pack, err)) return fail(err);
        const int cut = std::atoi(argv[3]);
        ergo::Placement place;
        place.card_bytes = (int64_t) std::atoll(argv[5]) << 20;
        place.spin_us = spin_us;
        const std::string order = mode == "--worker" ? (argc > 6 ? argv[6] : "") : (argc > 8 ? argv[8] : "");
        if (mode == "--worker" && argc > 7) place.lock_bytes = (int64_t) std::atoll(argv[7]) << 20;
        if (!order.empty()) place.order = read_order(order);
        const auto t0 = std::chrono::steady_clock::now();
        if (mode == "--worker") {
            ergo::NodeWorker w;
            if (!w.open(pack, cut, 8192, place, err)) return fail(err);
            std::printf("worker: blocks %d.., %.2f GiB on the card (%lld experts), %lld on the CPU (%.2f GiB locked), "
                        "loaded in %.1f s\n", cut, w.forward().device_bytes() / 1073741824.0,
                        (long long) w.forward().card_experts(), (long long) w.forward().host_experts(),
                        w.forward().locked_bytes() / 1073741824.0,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
            auto l = NodeListener::open("0.0.0.0", std::atoi(argv[4]), err);
            if (!l) return fail(err);
            do {   // one master after another (--serve-many), else the first one only
                if (!w.serve(*l, err)) return fail(err);
            } while (serve_many);
            std::printf("worker: %.1f experts a token on the CPU\n", (double) w.forward().cpu_picks() / std::max(1, w.steps()));
            if (write && !order.empty()) write_order(order, w.forward().hot_order());
            return 0;
        }
        std::string host;
        int port = 0;
        if (!basalt::platform::parse_host_port(argv[4], host, port)) return fail("HOST:PORT");
        ergo::NodeMaster m;
        if (!m.open(pack, cut, 8192, place, host, port, err)) return fail(err);
        std::printf("master: blocks 0..%d, %.2f GiB on the card (%lld experts), %lld on the CPU, loaded in %.1f s\n", cut - 1,
                    m.forward().device_bytes() / 1073741824.0, (long long) m.forward().card_experts(),
                    (long long) m.forward().host_experts(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::vector<int32_t> toks;
        std::stringstream ss(argv[6]);
        for (std::string t; std::getline(ss, t, ',');) toks.push_back(std::atoi(t.c_str()));
        const int steps = std::atoi(argv[7]);
        FILE* lf = argc > 9 ? std::fopen(argv[9], "wb") : nullptr;
        int64_t pos = 0;
        int32_t top = 0;
        std::vector<float> logits;
        const auto p0 = std::chrono::steady_clock::now();
        if (chunk > 0) {   // the prompt in chunks; the logits file gets the last prompt row's, then the steps'
            for (size_t c0 = 0; c0 < toks.size(); c0 += (size_t) chunk) {
                const int rows = (int) std::min(toks.size() - c0, (size_t) chunk);
                const bool last = c0 + (size_t) rows == toks.size();
                if (!m.prefill(toks.data() + c0, rows, pos, top, last && lf ? &logits : nullptr, err)) return fail(err);
                pos += rows;
            }
            if (lf) std::fwrite(logits.data(), 4, logits.size(), lf);
            m.forward().end_prompt();
        } else {
            for (int32_t t : toks) {
                if (!m.step(t, pos++, top, lf ? &logits : nullptr, err)) return fail(err);
                if (lf) std::fwrite(logits.data(), 4, logits.size(), lf);
            }
        }
        const double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
        std::vector<double> ms;
        std::printf("generated:");
        for (int i = 0; i < steps; ++i) {
            const auto a = std::chrono::steady_clock::now();
            const int32_t in = top;
            if (!m.step(in, pos++, top, lf ? &logits : nullptr, err)) return fail(err);
            if (lf) std::fwrite(logits.data(), 4, logits.size(), lf);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            std::printf(" %d", top);
        }
        if (lf) std::fclose(lf);
        double sum = 0;
        for (double v : ms) sum += v;
        std::printf("\nprompt %zu tokens in %.2f s (%.2f t/s); decode %d tokens, mean %.1f ms = %.2f t/s\n", toks.size(),
                    prompt_s, toks.size() / prompt_s, steps, steps ? sum / steps : 0.0, steps ? 1000.0 * steps / sum : 0.0);
        if (write && !order.empty()) write_order(order, m.forward().hot_order());
        return 0;
    }
    if (mode == "--master-gated" && argc >= 11) {
        if (!ergo::open_pack(argv[2], pack, err)) return fail(err);
        ergo::Placement place;
        place.card_bytes = (int64_t) std::atoll(argv[5]) << 20;
        place.spin_us = spin_us;
        place.order = read_order(argv[10]);
        if (argc > 11) place.lock_bytes = (int64_t) std::atoll(argv[11]) << 20;
        std::string host;
        int port = 0;
        if (!basalt::platform::parse_host_port(argv[4], host, port)) return fail("HOST:PORT");
        ergo::NodeMaster m;
        if (!m.open(pack, std::atoi(argv[3]), 8192, place, host, port, err)) return fail(err);
        std::printf("master pid %d ready, %.2f GiB of CPU experts locked\n", (int) getpid(),
                    m.forward().locked_bytes() / 1073741824.0);
        std::fflush(stdout);
        std::vector<int32_t> toks;
        std::stringstream ss(argv[6]);
        for (std::string t; std::getline(ss, t, ',');) toks.push_back(std::atoi(t.c_str()));
        int64_t pos = 0;
        int32_t top = 0;
        for (int32_t t : toks)
            if (!m.step(t, pos++, top, nullptr, err)) return fail(err);
        const int steps = std::atoi(argv[7]), rounds = std::atoi(argv[8]);
        const std::string dir = argv[9];
        for (int r = 0; r < rounds; ++r) {
            std::printf("round %d waiting\n", r);
            std::fflush(stdout);
            while (!std::ifstream(dir + "/go" + std::to_string(r))) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const int64_t picks0 = m.forward().cpu_picks();
            const auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; ++i)
                if (!m.step(top, pos++, top, nullptr, err)) return fail(err);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            std::printf("master: %.1f experts a token on the CPU\n", (double) (m.forward().cpu_picks() - picks0) / steps);
            std::ofstream(dir + "/done" + std::to_string(r)) << s;
            std::printf("round %d: %d tokens in %.2f s = %.2f t/s\n", r, steps, s, steps / s);
            std::fflush(stdout);
        }
        return 0;
    }
    std::fprintf(stderr, "usage: see tests/models/ergo/ergo_node.cpp\n");
    return 2;
}
