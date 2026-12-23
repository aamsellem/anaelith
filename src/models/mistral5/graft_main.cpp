// src/models/mistral5/graft_main.cpp - an experiment: documents read apart, each from the same root, then joined without reading
// them again. The sparse attention's cells of a document are copied behind the others' (they hold no position), and the
// DeltaProduct states are joined by one of several rules. Commands, one a line on stdin (IDS: token ids, spaces between):
//   ROOT IDS            a new conversation of these tokens: its state is every document's start
//   DOC NAME IDS        the document read alone after the root; its cells, its last state and its transition kept in RAM
//   FULL NAMES N IDS    root, the documents in order and the question IDS read one after the other; N greedy tokens
//   ASK MODE NAMES N IDS   root and the documents joined, then the question; MODE:
//        kv     the root's state (the documents only in the attention's cells)
//        last   the last document's state
//        exact  the states composed: S = S A_d + (E_d - R A_d), d in order
//        state  exact's state without the documents' cells
//   NAMES: a,b,c  ("-": none)
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt;
using basalt::models::mistral5::Session;

namespace {
constexpr int kV = models::mistral5::kGdpV, kK = models::mistral5::kGdpK;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void die(const std::string& w) {
    std::printf("ERROR %s\n", w.c_str());
    std::fflush(stdout);
    std::_Exit(1);
}
void need(const model::Result& e, const char* what) {
    if (!e.ok()) die(std::string(what) + ": " + e.message);
}

struct Doc {
    int64_t n = 0;
    int head = 0;                      // its header's tokens (HDOC)
    std::vector<int32_t> ids;
    std::vector<uint8_t> cells, end;   // its cells; the running state after it
    std::vector<float> E, A;           // its last DeltaProduct states; its transition [blocks = layers * heads][K][K]
};

std::vector<uint8_t> save(Session& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    if (!rs.head.empty()) std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) die("copy out: " + err);
    return bytes;
}
void restore(Session& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, false, rs), "running_state (restore)");
    std::string err;
    if (rs.bytes() != bytes.size() || !core::running_copy_in(rs, bytes.data(), err)) die("copy in: " + err);
    need(s.running_restored(pos, bytes.data()), "running_restored");
}
void read_tokens(Session& s, const std::vector<int32_t>& t, int64_t pos) {
    if (t.empty()) return;
    model::PrefillRequest p;
    p.tokens = t.data(), p.n_tokens = (int) t.size(), p.total_tokens = (int) t.size(), p.pos = pos;
    need(s.prefill_chunk(p), "prefill");
}
std::vector<int32_t> greedy(Session& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        if (next == 2) break;
        tok = next;
    }
    return out;
}
// S <- (S - R) A + E for every head: a document read from R ended at E = R A + B.
void compose(std::vector<float>& S, const std::vector<float>& R, const Doc& d) {
    const int blocks = (int) (S.size() / (kV * kK));
    std::vector<std::thread> th;
    const int T = 16;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            std::vector<float> row(kK);
            for (int b = t; b < blocks; b += T) {
                float* s = S.data() + (size_t) b * kV * kK;
                const float *r = R.data() + (size_t) b * kV * kK, *e = d.E.data() + (size_t) b * kV * kK, *a = d.A.data() + (size_t) b * kK * kK;
                for (int v = 0; v < kV; ++v) {
                    std::fill(row.begin(), row.end(), 0.f);
                    for (int i = 0; i < kK; ++i) {
                        const float x = s[v * kK + i] - r[v * kK + i];
                        if (x == 0.f) continue;
                        const float* ai = a + (size_t) i * kK;
                        for (int k = 0; k < kK; ++k) row[(size_t) k] += x * ai[k];
                    }
                    for (int k = 0; k < kK; ++k) s[v * kK + k] = row[(size_t) k] + e[v * kK + k];
                }
            }
        });
    for (auto& x : th) x.join();
}
double norm(const std::vector<float>& v) {
    double n = 0;
    for (float x : v) n += (double) x * x;
    return std::sqrt(n);
}
std::vector<std::string> names_of(const std::string& s) {
    std::vector<std::string> v;
    if (s == "-") return v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');) v.push_back(x);
    return v;
}
void say(const char* cmd, const std::string& mode, int64_t read, double join_ms, double read_ms, const std::vector<int32_t>& ids) {
    std::printf("%s %s read=%lld join_ms=%.1f read_ms=%.1f ids", cmd, mode.c_str(), (long long) read, join_ms, read_ms);
    for (int32_t i : ids) std::printf(" %d", i);
    std::printf("\n");
    std::fflush(stdout);
}
// The question read over the joined cells with its queries kept; the passages its rows look at most in the last sparse attention
// layer; then those passages' text read again behind the question, each under its document's header, and the answer.
constexpr int kPassage = 48;
void spot(Session& s, const std::map<std::string, Doc>& docs, const std::vector<std::string>& list, const std::vector<int32_t>& ids,
          int64_t at, int64_t r0, int want, int topk, const std::string& what, double jm,
          const std::vector<uint8_t>* alone = nullptr) {   // alone: the root's state, to answer from the passages without the joined cells
    std::vector<int32_t> part[3];
    for (int i = 0, p = 0; i < (int) ids.size(); ++i) {
        if (ids[(size_t) i] < 0) ++p;
        else if (p < 3) part[p].push_back(ids[(size_t) i]);
    }
    const auto t1 = Clock::now();
    std::vector<float> qs;
    s.graft_capture(&qs);
    for (size_t i = 0; i < part[0].size(); i += 16)   // the window path, whose queries are kept
        read_tokens(s, std::vector<int32_t>(part[0].begin() + (long) i, part[0].begin() + (long) std::min(part[0].size(), i + 16)), at + (int64_t) i);
    s.graft_capture(nullptr);
    at += (int64_t) part[0].size();
    const double qm = ms_since(t1);
    const auto t2 = Clock::now();
    constexpr int kH = 16, kD = 256;
    int last = 0;
    std::vector<const float*> rows;
    for (size_t p = 0; p < qs.size();) {
        const int l = (int) qs[p], n = (int) qs[p + 1];
        last = std::max(last, l);
        p += 2 + (size_t) n * kH * kD;
    }
    for (size_t p = 0; p < qs.size();) {
        const int l = (int) qs[p], n = (int) qs[p + 1];
        for (int r = 0; r < n && l == last; ++r) rows.push_back(qs.data() + p + 2 + (size_t) r * kH * kD);
        p += 2 + (size_t) n * kH * kD;
    }
    const int skip = std::min<int>(8, (int) rows.size() / 2), Q = (int) rows.size() - skip;   // the question's header left out
    const size_t off = (size_t) last * (528 + 144);
    float e4[256];
    for (int c = 0; c < 256; ++c) {
        const int ex = (c >> 3) & 15, m = c & 7;
        const float v = ex == 0 ? std::ldexp(m / 8.f, -6) : std::ldexp(1.f + m / 8.f, ex - 7);
        e4[c] = (c & 127) == 127 ? 0.f : c >> 7 ? -v : v;
    }
    struct Piece { const Doc* d; int64_t from, n; };   // a passage: its document, its first token and its tokens
    std::vector<Piece> pieces;
    for (const std::string& n : list) {
        const Doc& d = docs.at(n);
        for (int64_t p = 0; p < d.n; p += kPassage) pieces.push_back({&d, p, std::min<int64_t>(kPassage, d.n - p)});
    }
    // the heads' softmax over every position: each piece's best row and its sum, a head and question row at a time
    const int P = (int) pieces.size(), T = 24, HQ = Q * kH;
    std::vector<float> best((size_t) P * HQ);
    std::vector<std::vector<float>> peak((size_t) T, std::vector<float>((size_t) HQ, -1e30f));
    const auto run = [&](const auto& fn) {
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t) th.emplace_back([&, t] { fn(t); });
        for (auto& x : th) x.join();
    };
    std::vector<float> qv((size_t) HQ * kD);
    for (int q = 0; q < Q; ++q)
        for (int h = 0; h < kH; ++h)
            for (int d = 0; d < kD; ++d) qv[((size_t) q * kH + h) * kD + d] = rows[(size_t) (q + skip)][h * kD + d] / 16.f;
    std::vector<float> logit((size_t) P * HQ);   // log sum exp of a piece's dots, against its own peak
    run([&](int t) {
        std::vector<float> k((size_t) kD), dots((size_t) kPassage);
        std::vector<float> keys((size_t) kPassage * kD);
        for (int p = (int) ((int64_t) P * t / T); p < (int) ((int64_t) P * (t + 1) / T); ++p) {
            const Piece& pc = pieces[(size_t) p];
            for (int64_t i = 0; i < pc.n; ++i) {
                const uint8_t* c = pc.d->cells.data() + (size_t) (pc.from + i) * s.graft_cell_bytes() + off;
                float sc[2];
                std::memcpy(sc, c + 512, 8);
                float* o = keys.data() + (size_t) i * kD;
                for (int d = 0; d < kD; ++d) o[d] = e4[c[d]] * sc[d >> 7];
            }
            for (int hq = 0; hq < HQ; ++hq) {
                const float* v = qv.data() + (size_t) hq * kD;
                float m = -1e30f;
                for (int64_t i = 0; i < pc.n; ++i) {
                    const float* o = keys.data() + (size_t) i * kD;
                    float x = 0.f;
#pragma GCC ivdep
                    for (int d = 0; d < kD; ++d) x += v[d] * o[d];
                    dots[(size_t) i] = x, m = std::max(m, x);
                }
                float sum = 0.f;
                for (int64_t i = 0; i < pc.n; ++i) sum += std::exp(dots[(size_t) i] - m);
                logit[(size_t) p * HQ + hq] = m + std::log(sum);
                peak[(size_t) t][(size_t) hq] = std::max(peak[(size_t) t][(size_t) hq], m + std::log(sum));
            }
        }
    });
    std::vector<float> top((size_t) HQ, -1e30f);
    for (const auto& v : peak)
        for (int i = 0; i < HQ; ++i) top[(size_t) i] = std::max(top[(size_t) i], v[(size_t) i]);
    // a head's score of a piece: its best question row, against that head's best piece
    std::vector<std::pair<float, int>> order((size_t) P);
    std::vector<double> z((size_t) HQ, 0.0);
    for (int p = 0; p < P; ++p)
        for (int i = 0; i < HQ; ++i) z[(size_t) i] += std::exp((double) logit[(size_t) p * HQ + i] - top[(size_t) i]);
    std::vector<float> hmax((size_t) kH, 0.f), hp((size_t) P * kH, 0.f);
    for (int p = 0; p < P; ++p)
        for (int i = 0; i < HQ; ++i) {
            const float w = (float) (std::exp((double) logit[(size_t) p * HQ + i] - top[(size_t) i]) / z[(size_t) i]);
            float& o = hp[(size_t) p * kH + i % kH];
            o = std::max(o, w), hmax[(size_t) (i % kH)] = std::max(hmax[(size_t) (i % kH)], w);
        }
    for (int p = 0; p < P; ++p) {
        float x = 0.f;
        for (int h = 0; h < kH; ++h) x += hp[(size_t) p * kH + h] / (hmax[(size_t) h] + 1e-9f);
        order[(size_t) p] = {-x, p};
    }
    std::sort(order.begin(), order.end());
    std::vector<int> keep;
    for (int i = 0; i < std::min(topk, P); ++i)
        for (int p = order[(size_t) i].second - 1; p <= order[(size_t) i].second + 1; ++p)
            if (p >= 0 && p < P && pieces[(size_t) p].d == pieces[(size_t) order[(size_t) i].second].d) keep.push_back(p);
    std::sort(keep.begin(), keep.end());
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    const double fm = ms_since(t2);
    std::vector<int32_t> re = part[1];
    const Doc* cur = nullptr;
    int prev = -2;
    for (int p : keep) {
        const Piece& pc = pieces[(size_t) p];
        if (pc.d != cur || p != prev + 1) re.insert(re.end(), pc.d->ids.begin(), pc.d->ids.begin() + pc.d->head);
        re.insert(re.end(), pc.d->ids.begin() + pc.from, pc.d->ids.begin() + pc.from + pc.n);
        cur = pc.d, prev = p;
    }
    re.insert(re.end(), part[2].begin(), part[2].end());
    if (alone) restore(s, *alone, r0), at = r0, re.insert(re.begin(), part[0].begin(), part[0].end());
    const auto t3 = Clock::now();
    const std::vector<int32_t> lead(re.begin(), re.end() - 1);
    read_tokens(s, lead, at);
    const double rm = ms_since(t3);
    std::printf("PICK question_ms=%.1f find_ms=%.1f reread=%zu reread_ms=%.1f pieces", qm, fm, re.size(), rm);
    for (int i = 0; i < std::min(topk, P); ++i) {
        const Piece& pc = pieces[(size_t) order[(size_t) i].second];
        for (size_t n = 0; n < list.size(); ++n)
            if (&docs.at(list[n]) == pc.d) std::printf(" %zu:%lld", n, (long long) pc.from);
    }
    std::printf("\n");
    say("ASK", "spot-" + what, at + (int64_t) re.size(), jm, qm + fm + rm, greedy(s, re.back(), at + (int64_t) lead.size(), want));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 77;
    const std::unique_ptr<model::ModelAdapter> a = models::mistral5::make_adapter();
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = argc > 2 ? std::atoll(argv[2]) : 262144;
    req.sessions = 1;
    req.kv = "fp8";
    req.draft = false, req.spec = 0;
    model::Started started;
    need(a->start(req, started), "start");
    Session& s = *dynamic_cast<Session*>(started.sessions.front().get());
    need(s.prepare(), "prepare");
    const size_t cs = s.graft_cell_bytes(), nf = s.graft_state_floats();
    const int blocks = (int) (nf / (kV * kK));
    std::printf("READY cell=%zu state_floats=%zu blocks=%d\n", cs, nf, blocks);
    std::fflush(stdout);
    std::vector<int32_t> root;
    std::vector<uint8_t> root_state, root_cells;
    std::vector<float> R(nf);
    std::map<std::string, Doc> docs;
    int64_t r0 = 0;
    std::string cap, layout;
    std::vector<uint8_t> seq_state;
    int64_t seq_at = 0;
    std::vector<std::string> tape;
    std::map<std::string, std::vector<uint8_t>> before;
    std::vector<float> qs;
    for (std::string line; std::getline(std::cin, line);) {
        std::stringstream in(line);
        std::string cmd, mode, names, name;
        int want = 0;
        in >> cmd;
        if (cmd.empty()) continue;
        if (cmd == "QUIT") break;
        int head = 0, topk = 0;
        if (cmd == "DOC") in >> name;
        if (cmd == "HDOC") in >> name >> head, cmd = "DOC";       // HDOC NAME HEAD IDS: the same, no transition probe
        const bool light = head > 0;
        if (cmd == "SPOT") in >> mode >> names >> want >> topk;    // SPOT MODE NAMES N K  QUESTION -1 INTRO -1 TAIL
        if (cmd == "FULL") in >> names >> want;
        if (cmd == "ASK") in >> mode >> names >> want;
        std::vector<int32_t> ids;
        for (int32_t x; in >> x;) ids.push_back(x);
        if (cmd == "CAP") {   // CAP FILE: the next question's queries, and (once) DUMP FILE NAMES: the joined cells
            in.clear(), in.str(line), in >> cmd >> cap;
        } else if (cmd == "DUMP") {
            in.clear(), in.str(line), in >> cmd >> name >> names;
            FILE* f = std::fopen(name.c_str(), "wb");
            if (!f) die("cannot write " + name);
            std::fwrite(root_cells.data(), 1, root_cells.size(), f);
            for (const std::string& n : names_of(names)) std::fwrite(docs.at(n).cells.data(), 1, docs.at(n).cells.size(), f);
            std::fclose(f);
        } else if (cmd == "ROOT") {
            s.kv_trim(0);
            read_tokens(s, ids, 0);
            root = ids, r0 = (int64_t) ids.size();
            root_state = save(s, r0);
            if (!s.graft_state(R.data(), true)) die("state");
            root_cells.resize((size_t) r0 * cs);
            if (!s.graft_cells(root_cells.data(), 0, r0, true)) die("cells");
            docs.clear();
            std::printf("ROOT n=%lld |R|=%.3f\n", (long long) r0, norm(R));
        } else if (cmd == "DOC") {
            Doc d;
            d.n = (int64_t) ids.size();
            d.head = head, d.ids = ids;
            restore(s, root_state, r0);
            // two probes: R plus the identity's first and last V rows in every head; their ends minus E are A's rows
            std::vector<float> p0 = R, p1 = R;
            constexpr float kUnit = 1.f;
            for (int b = 0; b < blocks; ++b)
                for (int v = 0; v < kV; ++v) p0[((size_t) b * kV + v) * kK + v] += kUnit, p1[((size_t) b * kV + v) * kK + kV + v] += kUnit;
            if (!light && !s.graft_probe(p0.data(), p1.data())) die("probe");
            const auto t0 = Clock::now();
            read_tokens(s, ids, r0);
            d.end = save(s, r0 + d.n);
            const double rd = ms_since(t0);
            d.E.resize(nf);
            if (light) {
                d.E.clear();
                d.cells.resize((size_t) d.n * cs);
                if (!s.graft_cells(d.cells.data(), r0, d.n, true)) die("cells");
                std::printf("DOC %s n=%lld read_ms=%.1f\n", name.c_str(), (long long) d.n, rd);
                docs[name] = std::move(d);
                layout.clear();
                continue;
            }
            if (!s.graft_state(d.E.data(), true) || !s.graft_probe_read(p0.data(), p1.data()) || !s.graft_probe(nullptr, nullptr)) die("state");
            d.A.resize((size_t) blocks * kK * kK);
            for (int b = 0; b < blocks; ++b)
                for (int v = 0; v < kV; ++v)
                    for (int k = 0; k < kK; ++k) {
                        const size_t at = ((size_t) b * kV + v) * kK + k;
                        d.A[((size_t) b * kK + v) * kK + k] = (p0[at] - d.E[at]) / kUnit;
                        d.A[((size_t) b * kK + kV + v) * kK + k] = (p1[at] - d.E[at]) / kUnit;
                    }
            d.cells.resize((size_t) d.n * cs);
            if (!s.graft_cells(d.cells.data(), r0, d.n, true)) die("cells");
            // what of a state before the document is left after it: |A| against the identity's
            std::vector<double> left((size_t) blocks);
            for (int b = 0; b < blocks; ++b) {
                double x = 0;
                for (int i = 0; i < kK * kK; ++i) x += (double) d.A[(size_t) b * kK * kK + i] * d.A[(size_t) b * kK * kK + i];
                left[(size_t) b] = std::sqrt(x / kK);
            }
            std::sort(left.begin(), left.end());
            std::printf("DOC %s n=%lld read_ms=%.1f |E|=%.3f left median=%.4f p90=%.4f max=%.4f\n", name.c_str(), (long long) d.n, rd, norm(d.E),
                        left[left.size() / 2], left[left.size() * 9 / 10], left.back());
            docs[name] = std::move(d);
        } else if (cmd == "SEQ") {
            in.clear(), in.str(line), in >> cmd >> names;
            restore(s, root_state, r0);
            const auto t0 = Clock::now();
            std::vector<int32_t> all;
            for (const std::string& n : names_of(names)) all.insert(all.end(), docs.at(n).ids.begin(), docs.at(n).ids.end());
            read_tokens(s, all, r0);
            seq_at = r0 + (int64_t) all.size();
            seq_state = save(s, seq_at);
            layout = "seq";
            std::printf("SEQ n=%zu read_ms=%.1f\n", all.size(), ms_since(t0));
        } else if (cmd == "TEXT") {   // TEXT NAME IDS: a document's tokens, not read
            in.clear(), in.str(line), in >> cmd >> name;
            ids.clear();
            for (int32_t x; in >> x;) ids.push_back(x);
            Doc d;
            d.n = (int64_t) ids.size(), d.ids = ids;
            docs[name] = std::move(d);
        } else if (cmd == "TAPE") {   // TAPE NAMES: the documents one after the other, the state before each kept
            in.clear(), in.str(line), in >> cmd >> names;
            restore(s, root_state, r0);
            tape = names_of(names), before.clear();
            const auto t0 = Clock::now();
            int64_t at = r0;
            for (const std::string& n : tape) {
                before[n] = save(s, at);
                read_tokens(s, docs.at(n).ids, at);
                at += docs.at(n).n;
            }
            seq_at = at, seq_state = save(s, at), layout = "seq";
            std::printf("TAPE n=%lld read_ms=%.1f\n", (long long) (at - r0), ms_since(t0));
        } else if (cmd == "SPLICE") {   // SPLICE OLD NEW: OLD's place read again as NEW ("-": cut), the rows after it moved, the last state kept
            std::string old, fresh;
            in.clear(), in.str(line), in >> cmd >> old >> fresh;
            const auto t0 = Clock::now();
            int64_t p = r0;
            size_t k = 0;
            while (k < tape.size() && tape[k] != old) p += docs.at(tape[k++]).n;
            if (k == tape.size()) die("not on the tape: " + old);
            const int64_t on = docs.at(old).n, nn = fresh == "-" ? 0 : docs.at(fresh).n, after = seq_at - p - on;
            std::vector<uint8_t> tail((size_t) after * cs);
            if (!s.graft_cells(tail.data(), p + on, after, true)) die("cells out");
            const double om = ms_since(t0);
            const auto t1 = Clock::now();
            if (nn) {
                restore(s, before.at(old), p);
                read_tokens(s, docs.at(fresh).ids, p);
                std::string err;
                (void) save(s, p + nn);
                before[fresh] = before.at(old), tape[k] = fresh;
            } else {
                tape.erase(tape.begin() + (long) k);
            }
            const double rm = ms_since(t1);
            const auto t2 = Clock::now();
            if (!s.graft_cells(tail.data(), p + nn, after, false)) die("cells in");
            seq_at = p + nn + after;
            restore(s, seq_state, seq_at);
            std::printf("SPLICE %s %s kept=%lld read=%lld out_ms=%.1f read_ms=%.1f in_ms=%.1f\n", old.c_str(), fresh.c_str(), (long long) after,
                        (long long) nn, om, rm, ms_since(t2));
        } else if (cmd == "FULL") {
            layout.clear();
            restore(s, root_state, r0);
            std::vector<int32_t> all;
            const auto t0 = Clock::now();
            // the documents' own tokens again, kept by the caller in IDS after a -1 a document: IDS holds everything to read
            for (int32_t x : ids) all.push_back(x);
            const std::vector<int32_t> lead(all.begin(), all.end() - 1);
            read_tokens(s, lead, r0);
            const double rd = ms_since(t0);
            say("FULL", names, (int64_t) all.size(), 0, rd, greedy(s, all.back(), r0 + (int64_t) lead.size(), want));
        } else if (cmd == "ASK" || cmd == "SPOT") {
            const auto t0 = Clock::now();
            const std::vector<std::string> list = mode == "seq" ? std::vector<std::string>() : names_of(names);
            const bool same = mode == "seq" ? layout == "seq" : layout == names && mode != "state";
            if (mode == "seq" && !same) die("SEQ first");
            std::vector<float> S = R;
            int64_t at = r0;
            const std::vector<uint8_t>* run = &root_state;
            for (const std::string& n : list) {
                auto it = docs.find(n);
                if (it == docs.end()) die("no document " + n);
                const Doc& d = it->second;
                if (mode != "state") {
                    if (!same && !s.graft_cells(const_cast<uint8_t*>(d.cells.data()), at, d.n, false)) die("cells in");
                    at += d.n;
                }
                if (mode == "exact" || mode == "state") compose(S, R, d);
                if (mode != "kv") run = &d.end;   // its convolution history: the question's first tokens follow it
            }
            if (mode == "seq") run = &seq_state, at = seq_at;
            layout = mode == "seq" ? "seq" : mode == "state" ? "" : names;
            restore(s, *run, at);
            if (cmd == "SPOT") {
                const double jm = ms_since(t0);
                spot(s, docs, list, ids, at, r0, want, topk, mode + " " + names, jm, mode == "alone" ? &root_state : nullptr);
                if (mode == "alone") layout.clear();
                continue;
            }
            if ((mode == "exact" || mode == "state") && !list.empty() && !s.graft_state(S.data(), false)) die("state in");
            const double jm = ms_since(t0);
            const auto t1 = Clock::now();
            const std::vector<int32_t> lead(ids.begin(), ids.end() - 1);
            if (!cap.empty()) qs.clear(), s.graft_capture(&qs);
            read_tokens(s, lead, at);
            const double rd = ms_since(t1);
            if (!cap.empty()) {   // the last token's window too
                int32_t next = -1;
                const int32_t t = ids.back();
                model::DecodeRequest r;
                r.tokens = &t, r.n_tokens = 1, r.pos = at + (int64_t) lead.size(), r.next_token = &next;
                need(s.decode_window(r), "decode");
                s.graft_capture(nullptr);
                FILE* f = std::fopen(cap.c_str(), "wb");
                if (!f) die("cannot write " + cap);
                std::fwrite(qs.data(), 4, qs.size(), f);
                std::fclose(f);
                cap.clear();
                say("CAP", mode + " " + names, at + (int64_t) ids.size(), jm, rd, {next});
                continue;
            }
            say("ASK", mode + " " + names, at + (int64_t) ids.size(), jm, rd, greedy(s, ids.back(), at + (int64_t) lead.size(), want));
        }
        std::fflush(stdout);
    }
    return 0;
}
