// tests/program/splice_plan_test.cpp - the stretches a changed prompt keeps of the conversation held, and when keeping them is worth it.
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/splice_plan.hpp"

#include <chrono>
#include <cstdio>

using namespace basalt::program;
namespace {
using V = std::vector<int32_t>;
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    g_fail += !ok;
}
V run(int32_t from, int n) {
    V v;
    uint32_t x = (uint32_t) from * 2654435761u + 7u;
    for (int i = 0; i < n; ++i) x = x * 1664525u + 1013904223u, v.push_back((int32_t) (x >> 14) + 10);
    return v;
}
V join(std::initializer_list<V> parts) {
    V v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}
int64_t total(const std::vector<SpliceKeep>& p) {
    int64_t n = 0;
    for (const auto& k : p) n += k.len;
    return n;
}
bool sound(const V& held, const V& next, const std::vector<SpliceKeep>& p) {
    int64_t f = 0, t = 0;
    for (const auto& k : p) {
        if (k.from < f || k.to < t) return false;
        for (int64_t i = 0; i < k.len; ++i)
            if (held[(size_t) (k.from + i)] != next[(size_t) (k.to + i)]) return false;
        f = k.from + k.len, t = k.to + k.len;
    }
    return true;
}
double ms(const V& a, const V& b, int64_t prefix, int64_t least) {
    const auto t = std::chrono::steady_clock::now();
    const auto p = splice_plan(a, b, prefix, least);
    const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    return sound(a, b, p) ? d : 1e9;
}
}  // namespace

int run_splice_plan_test() {
    const V root = run(1, 500), a = run(2, 3000), b = run(3, 2500), c = run(4, 1800), x = run(5, 700), end = run(6, 40);
    const auto eq = [](const SpliceKeep& k, int64_t f, int64_t t, int64_t n) { return k.from == f && k.to == t && k.len == n; };
    {
        const auto p = splice_plan(join({root, a, b, c}), join({root, x, x, b, c, end}), 500, 512);
        check(p.size() == 1 && eq(p[0], 3500, 1900, 4300), "a replaced stretch: what follows is kept whole");
    }
    {
        const auto p = splice_plan(join({root, a, b, c}), join({root, b, x, c, end}), 500, 512);
        check(p.size() == 2 && eq(p[0], 3500, 500, 2500) && eq(p[1], 6000, 3700, 1800), "a cut and an addition: two stretches");
    }
    {
        V n = join({root, a, b, c, end});
        n[1700] += 1;
        const auto p = splice_plan(join({root, a, b, c}), n, 1700, 512);
        check(p.size() == 1 && eq(p[0], 1701, 1701, 6099), "one token changed: the match goes back to it");
    }
    check(splice_plan(join({root, a}), join({root, b, end}), 500, 512).empty(), "nothing in common");
    check(splice_plan(join({root, a, b}), join({root, a, b, end}), 6000, 512).empty(), "the same prompt: nothing past the prefix");
    {
        const auto p = splice_plan(join({root, a, b}), join({root, b, a, end}), 500, 512);
        check(p.size() == 1 && eq(p[0], 500, 3000, 3000), "stretches swapped: the longer one is kept");
    }
    check(splice_plan(join({root, a, x}), join({root, x, end}), 500, 1024).empty(), "a short stretch is read again");
    {   // a file refreshed near the start whose new part was already written in a late message
        const V pre = run(10, 5000), was = run(11, 600), post = run(12, 4000), hist = run(13, 60000), now = run(14, 2500), tail = run(15, 3000);
        const V h = join({root, pre, was, post, hist, now, tail}), n = join({root, pre, now, post, hist, now, tail, end});
        const auto p = splice_plan(h, n, 5500, 2048);
        check(sound(h, n, p) && total(p) >= 69000, "a passage that comes back late does not cost the history");
    }
    {   // costs: repeated text, look-alike records, a million tokens
        V r1 = run(20, 10), r2 = run(21, 10);
        const V rec = run(22, 160);
        for (int i = 0; i < 1200; ++i) r1 = join({r1, rec, run(100 + i, 3)}), r2 = join({r2, rec, run(5000 + i, 3)});
        check(ms(r1, r2, 0, 1024) < 2000, "look-alike records end in time");
        const V ones(200000, 7);
        check(ms(join({run(30, 10), ones}), join({run(31, 10), ones, end}), 0, 1024) < 2000, "a run of one token ends in time");
        const V big = run(40, 1000000);
        V big2 = join({big, end});
        big2[20] += 1;
        check(ms(big, big2, 20, 2048) < 2000, "a million tokens end in time");
    }
    // ---- the decision
    SpliceRules r;
    r.least = 2048, r.gain = 1.0;
    const auto opens = [](int32_t t) { return t == 3; };
    const V sys = run(50, 200), day1 = run(51, 12), day2 = run(52, 12), tools = run(53, 3000), hist = run(54, 90000), q1 = run(55, 60), a1 = run(56, 500), q2 = run(57, 50);
    const V m{3};
    const V held = join({sys, day1, tools, m, hist, m, q1, a1});
    const int64_t turn = (int64_t) (sys.size() + day1.size() + tools.size() + 1 + hist.size());
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, hist, m, q1, a1, m, q2}), {{turn, 0}}, 0, r, opens);
        check(d.ok && d.end_from == (int64_t) held.size() && d.plan.size() == 1 && d.stale == 12 + 0, "a clock moved: the whole rest stays, its own state at the end");
    }
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, hist, m, q2}), {{turn, 0}}, 0, r, opens);
        check(d.ok && d.end_from == turn && d.end == turn, "another question: the state from before the old one");
    }
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, hist, m, q2}), {}, 0, r, opens);
        check(d.ok && d.made && d.end == turn + 1 && d.end_from != (int64_t) held.size(), "no state inside the stretch: one is made, never the one that read the old question");
    }
    {
        const auto d = splice_decide(held, join({sys, day1, tools, m, hist, m, q2}), {{212, 0}}, 212, r, opens);
        check(!d.ok, "only the end differs: a read from the last shared state");
    }
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, run(60, 400)}), {{turn, 0}}, 0, r, opens);
        check(!d.ok, "a short chat with the same tools: no gain");
    }
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, hist, m, q2}), {{turn, 80000}}, 0, r, opens);
        check(!d.ok && d.stale > 80000, "a memory that read too much that is gone is not kept");
    }
    {
        const V h2 = join({sys, day1, tools, m, hist, m, x}), n2 = join({sys, day2, tools, m, hist, m, run(95, 700), m, q2});
        const auto far = splice_decide(h2, n2, {{40000, 0}}, 0, r, opens), near = splice_decide(h2, n2, {{turn - 3000, 0}}, 0, r, opens);
        check(far.ok && far.made && far.end >= turn - 1, "a state far back in the last stretch: one is made at its end");
        check(near.ok && !near.made && near.end_from == turn - 3000, "a state close to its end: the read goes on from it");
    }
    {   // an agent's turn: the clock moves, a run of short messages stays, one more old result is cleared behind it
        SpliceRules f = r;
        f.few = 320, f.run_up = 192;
        const V stubs = run(96, 1400), gone = run(97, 3000), stub = run(98, 40);
        const V h2 = join({sys, day1, m, stubs, m, gone, m, hist, m, q1}), n2 = join({sys, day2, m, stubs, m, stub, m, hist, m, q1, a1});
        const auto one = splice_decide(h2, n2, {}, 0, r, opens), two = splice_decide(h2, n2, {{(int64_t) (sys.size() + day1.size() + 1 + stubs.size() - 20), 1}}, 0, f, opens);
        check(one.ok && one.plan.size() == 1 && two.ok && two.plan.size() == 2, "a short stretch stays where a state at its end makes two short reads beat one over it");
        check(two.cost < one.cost - 0.1, "and the turn costs less");
        const int64_t stubs_end = (int64_t) (sys.size() + day1.size() + 1 + stubs.size());
        const auto far = splice_decide(h2, n2, {{stubs_end - 1300, 1}}, 0, f, opens), seam = splice_decide(h2, n2, {{stubs_end - 1300, 1, true}}, 0, f, opens);
        check(far.ok && far.plan.size() == 1, "a state far back in the short stretch is read on from at its own price, so the stretch goes");
        check(seam.ok && seam.plan.size() == 2, "a seam that far back does not serve: the run-up does");
        check(f.serves(4096, false, false) && !f.serves(4097, false, true) && f.serves(192, true, false) && !f.serves(193, true, false) && f.serves(4096, true, true),
              "how far before a change a state serves");
    }
    {   // a model over two machines: opening a read takes seconds, a few rows none of them
        SpliceRules one = splice_rules(192, 0, 7000.0, 320), two = splice_rules(192, 0, 1350.0, 256, 1.7, 0.3, 0.0065);
        one.least = two.least = 2048, one.gain = two.gain = 1.0;
        check(!one.dear() && one.a_read == 0.25 && one.few_read == 0.03 && one.few_row == 0.0011 && one.head == 512 && one.end_up == 512 && one.near == 4096,
              "one machine's rules stay as they were");
        SpliceRules deep = splice_rules(192, 0, 1500.0, 320, 4.0, 0.3, 0.0065);   // dearer still: every off-card expert crosses for any read
        deep.least = 2048, deep.gain = 1.0;
        const SpliceRules wide = splice_rules(192, 0, 1350.0, 1600, 1.7, 0.3, 0.0065);
        check(wide.head == 512 && wide.end_up == 512 && wide.near == 1600, "where more rows go one by one, the reads made for a state are as long as one machine's");
        check(two.dear() && two.head == 256 && two.end_up == 256 && two.near == 256 && two.read(100) < 1.0 && two.read(257) > 1.8, "dear reads: those made for a state go row by row");
        const V log = run(110, 40000), res = run(111, 900), res2 = run(112, 700), mid = run(113, 3000), late = run(114, 900), late2 = run(115, 800);
        const V h2 = join({sys, day1, m, log, m, q1, a1}), n2 = join({sys, day2, m, log, m, q1, a1, m, q2});
        const auto clock = splice_decide(h2, n2, {}, 0, two, opens);
        check(clock.ok && !clock.made && clock.end_from == (int64_t) h2.size() && clock.cost < 3.0 && clock.saved > 20.0, "a clock moved: one short read in place of 40,000 tokens");
        const V h3 = join({sys, m, log, m, res, m, mid, m, late, m, log, m, q1}), n3 = join({sys, m, log, m, res2, m, mid, m, late2, m, log, m, q1, a1, m, q2});
        const std::vector<SpliceState> st{{(int64_t) sys.size(), 0}};
        const auto apart = splice_decide(h3, n3, st, (int64_t) sys.size(), one, opens), over = splice_decide(h3, n3, st, (int64_t) sys.size(), deep, opens);
        check(apart.ok && apart.plan.size() == 3 && over.ok && over.plan.size() == 2, "two changes close by: two reads where they are cheap, one over what lies between where they are not");
        const V h4 = join({sys, day1, m, log, m, q1, a1}), n4 = join({sys, day2, m, log, m, q2});
        const std::vector<SpliceState> back{{(int64_t) (sys.size() + day1.size() + 1 + log.size()) - 2500, 0}};
        const auto on = splice_decide(h4, n4, back, 0, one, opens), made = splice_decide(h4, n4, back, 0, deep, opens);
        check(on.ok && !on.made && made.ok && made.made, "a state 2,500 tokens before the end: read on from it, or one made at the end by a few rows");
    }
    {   // a window layer's ring holds the tokens before it as they were
        SpliceRules w = r;
        w.window = 2048;
        const V h2 = join({sys, tools, m, hist, day1, run(70, 1500)});
        const auto d = splice_decide(h2, join({sys, tools, m, hist, day2, run(70, 1500), m, q2}), {{(int64_t) h2.size() - 1500, 0}}, 3000, w, opens);
        check(!d.ok || d.made, "a ring that still holds the replaced tokens is not used");
    }
    {
        const auto d = splice_decide(held, join({sys, tools, day1, run(80, 60000), run(81, 60000), m, hist, m, q2}), {{turn, 0}}, 0, r, opens);
        check(!d.ok, "a prompt that is mostly new is read");
    }
    {
        const auto d = splice_decide(held, join({sys, day2, tools, m, hist, m, q2}), {{turn, 0}}, 0, r, opens);
        check(d.changes.size() == 1 && d.changes[0].a == 200 && d.changes[0].b == 212 && d.changes[0].c == 200 && d.changes[0].d == 212, "the changed place is named");
        check(!d.takes_part((int64_t) held.size(), false), "the same conversation, changed");
    }
    {
        std::vector<SpliceChange> c;
        const V p = join({sys, day1, tools, V{41, 42}, run(90, 50)}), q = join({sys, day2, tools, V{43}, run(90, 50)});
        check(splice_runs(p.data(), (int64_t) p.size(), q.data(), (int64_t) q.size(), c) == false, "changes far apart in a long system prompt are not compared");
        const V p2 = join({sys, day1, x, V{41, 42}, run(90, 50)}), q2 = join({sys, day2, x, V{43}, run(90, 50)});
        c.clear();
        check(splice_runs(p2.data(), (int64_t) p2.size(), q2.data(), (int64_t) q2.size(), c) && c.size() == 2 && c[0].a == 200 && c[0].b == 212 && c[1].b - c[1].a == 2 &&
                  c[1].d - c[1].c == 1, "two changed places are told apart");
        c.clear();
        check(splice_runs(p2.data(), 600, p2.data(), 600, c) && c.empty(), "the same tokens: no change");
    }
    check(basalt::program::conv_cache::rung_victim({50, 100, 110, 160}) == 1 && basalt::program::conv_cache::rung_victim({10, 100, 200}) == 0,
          "too many rungs: the one between the closest neighbours goes");
    struct Case {
        const char *before, *change, *after;
        bool clock;
    };
    for (const Case& c : std::initializer_list<Case>{
             {"Today is Wednesday, December ", "24", "th 2026, 8:03 AM UTC", true},
             {"Today is ", "Wednes", "day, December 24th 2026", true},
             {"Now: 2026-12-24 08:03:", "41", "", true},
             {"Date: 2026-12-", "24", "", true},
             {"{\"date\":\"2026-12-", "24", "\",\"n\":3}", true},
             {"ver; cch=", "9f2c1", ";", true},
             {"ver; cch=", "abcde", ";", true},
             {"session 7b1e", "44aa-beef", "", true},
             {"at 8:0", "3", " AM", true},
             {"at 8:03", " AM", " UTC", true},
             {"Date: Dec ", "24", ", 2026", true},
             {"ts 17665", "62", "1234", true},
             {"Date: Thu ", "", "Dec 24 2026", true},
             {"Always answer in ", "3", " sentences", false},
             {"Always answer in", " 3", " sentences", false},
             {"\"limit\": 10", "0", ",", false},
             {"temperature ", "0.7", "", false},
             {"Please", " add", " tests", false},
             {"You", " may", " browse", false},
             {"it is", " bad", " to", false},
             {"must", " be", " brief", false},
             {"max ", "10", " min", false},
             {"Answer in ", "French", "", false},
             {"use 3-", "5", " words", false},
             {"limit ", "20000", " tokens", false},
         })
        check(splice_clock_text(std::string(c.before) + c.change + c.after, std::string(c.before).size(), std::string(c.before).size() + std::string(c.change).size()) == c.clock,
              c.change);
    return g_fail ? 1 : 0;
}
