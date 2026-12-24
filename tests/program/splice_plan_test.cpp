// tests/program/splice_plan_test.cpp - the stretches a changed prompt keeps of the conversation held.
#include "basalt/program/splice_plan.hpp"

#include <cstdio>

using namespace basalt::program;
namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    g_fail += !ok;
}
std::vector<int32_t> run(int32_t from, int n) {
    std::vector<int32_t> v;
    uint32_t x = (uint32_t) from * 2654435761u + 7u;
    for (int i = 0; i < n; ++i) x = x * 1664525u + 1013904223u, v.push_back((int32_t) (x >> 14));
    return v;
}
std::vector<int32_t> join(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}
}  // namespace

int run_splice_plan_test() {
    const auto root = run(1, 500), a = run(2, 3000), b = run(3, 2500), c = run(4, 1800), x = run(5, 700), end = run(6, 40);
    const auto eq = [](const SpliceKeep& k, int64_t f, int64_t t, int64_t n) { return k.from == f && k.to == t && k.len == n; };
    {   // a stretch replaced by a longer one
        const auto p = splice_plan(join({root, a, b, c}), join({root, x, x, b, c, end}), 500, 512);
        check(p.size() == 1 && eq(p[0], 3500, 1900, 4300), "a replaced stretch: what follows is kept whole");
    }
    {   // a stretch cut out, another added before the last
        const auto p = splice_plan(join({root, a, b, c}), join({root, b, x, c, end}), 500, 512);
        check(p.size() == 2 && eq(p[0], 3500, 500, 2500) && eq(p[1], 6000, 3700, 1800), "a cut and an addition: two stretches");
    }
    {   // one token changed near the start
        auto n = join({root, a, b, end});
        n[510] += 1;
        const auto p = splice_plan(join({root, a, b}), n, 510, 512);
        check(p.size() == 1 && eq(p[0], 511, 511, 5489), "one token changed: the match goes back to it");
    }
    check(splice_plan(join({root, a}), join({root, x, end}), 500, 512).empty(), "nothing in common");
    check(splice_plan(join({root, a}), join({root, a}), 3500, 512).empty(), "the same prompt: nothing past the prefix");
    {   // the order is kept: a stretch moved before an earlier one is not used twice
        const auto p = splice_plan(join({root, a, b}), join({root, b, a, end}), 500, 512);
        check(p.size() == 1 && eq(p[0], 3500, 500, 2500), "stretches swapped: the first one found is kept");
    }
    {   // short matches are left out
        const auto s = run(9, 300);
        check(splice_plan(join({root, a, s, b}), join({root, x, s, end}), 500, 512).empty(), "a short stretch is read again");
    }
    {   // the prompt's last token is always read
        const auto p = splice_plan(join({root, a, b}), join({root, x, b}), 500, 512);
        check(p.size() == 1 && eq(p[0], 3500, 1200, 2499), "the last token is left to the request");
    }
    {   // what a held conversation is worth to a changed prompt
        check(splice_worth(join({root, a, b, c}), join({root, x, x, b, c, end}), 512) == 4800, "the shared start and the kept stretch");
        check(splice_worth(join({root, a}), join({root, x, end}), 512) == 500, "another conversation: the shared start alone");
    }
    return g_fail ? 1 : 0;
}
