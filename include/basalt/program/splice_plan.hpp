// include/basalt/program/splice_plan.hpp - which stretches of a conversation the next prompt still holds, wherever they moved to:
// a prompt that changed in its middle (a date, a tool's result dropped or replaced, a file sent again) keeps the rest.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace basalt::program {

/// `len` tokens at `from` in the conversation held, at `to` in the new prompt.
struct SpliceKeep {
    int64_t from = 0, to = 0, len = 0;
};

/// The stretches of `held` past `prefix` (the tokens both start with) that `next` holds too, in both orders, each of at least
/// `least` tokens. Greedy from the start of `next`: the longest match of the ones that begin there. `next`'s last token is left out
/// (a request always reads it).
inline std::vector<SpliceKeep> splice_plan(const std::vector<int32_t>& held, const std::vector<int32_t>& next, int64_t prefix, int64_t least) {
    constexpr int64_t kGram = 32;
    std::vector<SpliceKeep> out;
    const int64_t H = (int64_t) held.size(), N = (int64_t) next.size() - 1;
    least = std::max(least, 2 * kGram);
    if (H - prefix < least || N - prefix < least) return out;
    const auto hash = [](const int32_t* t) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t i = 0; i < kGram; ++i) h = (h ^ (uint32_t) t[i]) * 1099511628211ull;
        return h;
    };
    std::unordered_map<uint64_t, std::vector<int64_t>> at;   // every kGram-th gram of the held tokens
    at.reserve((size_t) (H - prefix) / kGram + 1);
    for (int64_t p = prefix; p + kGram <= H; p += kGram) {
        auto& v = at[hash(held.data() + p)];
        if (v.size() < 64) v.push_back(p);
    }
    int64_t from = prefix, to = prefix;   // what the plan covers so far, in each
    for (int64_t i = prefix; i + kGram <= N;) {
        const auto it = at.find(hash(next.data() + i));
        SpliceKeep best;
        if (it != at.end())
            for (const int64_t p : it->second) {
                if (p < from) continue;
                int64_t a = 0, b = 0;   // back to where the plan stands, on to the first difference
                while (i - a > to && p - a > from && next[(size_t) (i - a - 1)] == held[(size_t) (p - a - 1)]) ++a;
                while (i + b < N && p + b < H && next[(size_t) (i + b)] == held[(size_t) (p + b)]) ++b;
                if (a + b > best.len) best = {p - a, i - a, a + b};
            }
        if (best.len >= least) {
            out.push_back(best);
            from = best.from + best.len, to = best.to + best.len, i = to;
        } else {
            i += 1;
        }
    }
    return out;
}

/// The tokens of `next` that `held` holds once the changes between them are read: the start both share and the stretches past it.
inline int64_t splice_worth(const std::vector<int32_t>& held, const std::vector<int32_t>& next, int64_t least) {
    const int64_t m = (int64_t) std::min(held.size(), next.size());
    const int64_t prefix = std::mismatch(held.begin(), held.begin() + m, next.begin()).first - held.begin();
    int64_t sum = prefix;
    for (const SpliceKeep& k : splice_plan(held, next, prefix, least)) sum += k.len;
    return sum;
}

/// Tokens a kept stretch has at least (BASALT_SPLICE; 0: changed prompts are read again from the change).
inline int64_t splice_least() {
    static const int64_t least = [] {
        const char* e = std::getenv("BASALT_SPLICE");
        return e ? (int64_t) std::atoll(e) : (int64_t) 0;
    }();
    return least;
}

}  // namespace basalt::program
