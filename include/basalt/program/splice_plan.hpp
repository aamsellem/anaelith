// include/basalt/program/splice_plan.hpp - which stretches of a conversation the next prompt still holds, wherever they moved to, and
// whether keeping them beats a read: a prompt that changed in its middle (a date, a tool's result dropped or replaced, a file sent
// again) keeps the rest. Token arithmetic alone: the serving side (session_request_splice.cpp) carries a decision out.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace basalt::program {

/// `len` tokens at `from` in the conversation held, at `to` in the new prompt.
struct SpliceKeep {
    int64_t from = 0, to = 0, len = 0;
};

/// The stretches of `held` past `prefix` (the tokens both start with) that `next` holds too, in both orders, each of at least `least`
/// tokens: the chain that keeps the most. A passage written early and quoted late does not cost what lies between. `next`'s last
/// token is left out (a request always reads it). Anchors are grams of the held tokens seen at most kRare times; a gram inside
/// repeated text is reached from a rarer one beside it.
inline std::vector<SpliceKeep> splice_plan(const std::vector<int32_t>& held, const std::vector<int32_t>& next, int64_t prefix, int64_t least) {
    constexpr int64_t kGram = 32;
    constexpr size_t kRare = 8, kMatches = 2000;
    std::vector<SpliceKeep> found, out;
    const int64_t H = (int64_t) held.size(), N = (int64_t) next.size() - 1;
    least = std::max(least, 2 * kGram);
    if (H - prefix < least || N - prefix < least) return out;
    // a polynomial hash that rolls along `next`: one multiplication a token
    constexpr uint64_t kBase = 0x9e3779b97f4a7c15ull | 1;
    uint64_t top = 1;
    for (int64_t i = 1; i < kGram; ++i) top *= kBase;
    const auto hash = [&](const int32_t* t) {
        uint64_t h = 0;
        for (int64_t i = 0; i < kGram; ++i) h = h * kBase + (uint32_t) t[i] + 1;
        return h;
    };
    struct Seen { int64_t p[kRare]; uint32_t n = 0; };
    std::unordered_map<uint64_t, Seen> at;   // every kGram-th gram of the held tokens
    at.reserve((size_t) (H - prefix) / kGram + 1);
    for (int64_t p = prefix; p + kGram <= H; p += kGram) {
        Seen& s = at[hash(held.data() + p)];
        if (s.n < kRare) s.p[s.n] = p;
        ++s.n;
    }
    std::unordered_map<int64_t, int64_t> walked;   // a diagonal (held - next) and how far along `next` it was compared
    uint64_t h = hash(next.data() + prefix);
    for (int64_t i = prefix; i + kGram <= N && found.size() < kMatches; ++i) {
        if (i > prefix) h = (h - ((uint32_t) next[(size_t) (i - 1)] + 1) * top) * kBase + (uint32_t) next[(size_t) (i + kGram - 1)] + 1;
        const auto it = at.find(h);
        if (it == at.end() || it->second.n > kRare) continue;
        for (uint32_t c = 0; c < it->second.n; ++c) {
            const int64_t p = it->second.p[c];
            const auto [d, fresh] = walked.try_emplace(p - i, -1);
            if (!fresh && d->second >= i) continue;
            int64_t a = 0, b = 0;
            while (i - a > prefix && p - a > prefix && next[(size_t) (i - a - 1)] == held[(size_t) (p - a - 1)]) ++a;
            while (i + b < N && p + b < H && next[(size_t) (i + b)] == held[(size_t) (p + b)]) ++b;
            d->second = i + b;
            if (a + b >= least) found.push_back({p - a, i - a, a + b});
        }
    }
    std::sort(found.begin(), found.end(), [](const SpliceKeep& x, const SpliceKeep& y) { return x.to != y.to ? x.to < y.to : x.from < y.from; });
    // kept[i]: the most tokens of a chain that ends with match i, cut at its start where it overlaps the one before
    const size_t M = found.size();
    std::vector<int64_t> kept(M), len(M);
    std::vector<int64_t> before(M, -1);
    int64_t best = -1;
    for (size_t i = 0; i < M; ++i) {
        kept[i] = len[i] = found[i].len;
        for (size_t j = 0; j < i; ++j) {
            const SpliceKeep &x = found[j], &y = found[i];
            const int64_t cut = std::max<int64_t>({0, x.from + x.len - y.from, x.to + x.len - y.to});
            if (x.from >= y.from || y.len - cut < least) continue;
            if (kept[j] + y.len - cut > kept[i]) kept[i] = kept[j] + y.len - cut, len[i] = y.len - cut, before[i] = (int64_t) j;
        }
        if (best < 0 || kept[i] > kept[(size_t) best]) best = (int64_t) i;
    }
    for (int64_t i = best; i >= 0; i = before[(size_t) i]) {
        const int64_t c = found[(size_t) i].len - len[(size_t) i];
        out.push_back({found[(size_t) i].from + c, found[(size_t) i].to + c, len[(size_t) i]});
    }
    std::reverse(out.begin(), out.end());
    return out;
}

/// What a splice may do and costs on a model (ModelSession's splice_* words) and as set (splice_rules).
struct SpliceRules {
    int64_t least = 0;         ///< tokens a kept stretch has at least; 0: off
    int64_t run_up = 512;      ///< tokens read again before a change, from another place's state
    int64_t run_out = 128;     ///< tokens read again past a change inside a long message
    int64_t whole = 6144;      ///< a changed message up to this long is read again whole
    int64_t window = 0;        ///< tokens a running state holds as they were (a window layer's ring): a state is good that far past a change
    double rate = 7000.0;      ///< prompt tokens a second
    double a_read = 0.25;      ///< seconds a read of its own costs beside its tokens
    double gain = 1.0;         ///< seconds a splice saves at least
    int64_t head = 512;        ///< tokens read again from the start for a state, where the conversation has none before a change
    double stale = 0.5;        ///< the replaced tokens the state may have read, over the prompt's: past it the prompt is read whole
};

/// A running state of the held conversation: after `at` tokens; `stale` tokens it has read since left the conversation.
struct SpliceState {
    int64_t at = 0;
    int64_t stale = 0;
};

/// A changed place: held[a, b) became next[c, d).
struct SpliceChange {
    int64_t a = 0, b = 0, c = 0, d = 0;
};

struct SpliceDecision {
    std::vector<SpliceKeep> plan;   ///< the stretches kept; with `in_place` the first is the shared start past `resume`
    bool in_place = false;
    int64_t prefix = 0, resume = 0;
    int64_t end = 0;                ///< the prompt's tokens the session holds once it is done
    int64_t end_from = 0;           ///< the held position whose state goes there
    int64_t kept = 0, dropped = 0;  ///< held tokens kept without a read past `resume`; held tokens the prompt no longer has
    bool made = false;              ///< no state of the held conversation serves there: one is made from the run_up tokens before `end`
    int64_t stale = 0;              ///< of the state at the end
    double cost = 0, saved = 0;     ///< seconds, about
    std::vector<SpliceChange> changes;   ///< up to `end`
    std::string why;                ///< why not
    bool ok = false;
    /// Whether the prompt takes a part of a conversation that goes on elsewhere, rather than being that conversation changed.
    bool takes_part(int64_t held) const { return dropped > std::max<int64_t>(16384, held / 4); }
};

/// Whether and how `next` is joined from `held`, read from `resume` on otherwise. `states` are the held conversation's checkpoints,
/// `opens(token)` whether a token opens a message.
template <class Opens>
SpliceDecision splice_decide(const std::vector<int32_t>& held, const std::vector<int32_t>& next, const std::vector<SpliceState>& states,
                             int64_t resume, const SpliceRules& r, Opens&& opens) {
    SpliceDecision d;
    const int64_t L = (int64_t) held.size(), n = (int64_t) next.size();
    if (r.least <= 0 || L < r.least || n < r.least) return d;
    d.prefix = std::mismatch(held.begin(), held.begin() + std::min(L, n), next.begin()).first - held.begin();
    d.resume = resume;
    if (d.prefix >= std::min(L, n - 1)) return d;   // one continues the other
    if ((double) (n - resume) / r.rate < r.gain) return d;
    std::vector<SpliceKeep>& plan = d.plan;
    plan = splice_plan(held, next, d.prefix, r.least);
    if (plan.empty()) return d;   // a prompt that only leaves the conversation: read from the last state both share
    const std::vector<SpliceKeep> same = plan;   // before what is read again for its surroundings
    // what both start with, past the last checkpoint: its cells are in place, only the running state at its end is missing
    d.in_place = d.prefix - resume >= std::max(r.least, 2 * r.head);
    if (d.in_place) plan.insert(plan.begin(), SpliceKeep{resume, resume, d.prefix - resume});
    // The tokens behind a change were read with the old text beside them. A changed message is read again whole, from the token that
    // opens it to the one that opens the next; a long one (a system prompt with its tools) for run_out tokens past the change.
    for (size_t i = d.in_place ? 1 : 0; i < plan.size(); ++i) {
        SpliceKeep& k = plan[i];
        const int64_t reach = std::min(r.whole, k.len);
        int64_t out = std::min(r.run_out, k.len / 2), open = 0;
        while (open < reach && !opens(next[(size_t) (k.to + open)])) ++open;
        const int64_t gap = i > 0 ? k.to - (plan[i - 1].to + plan[i - 1].len) : k.to - d.prefix;
        if (i > 0) {
            SpliceKeep& b = plan[i - 1];
            const int64_t room = std::min(r.whole, b.len);
            int64_t back = 0;   // the changed message's first token, back from where the stretch before ends
            while (back < room && !opens(next[(size_t) (b.to + b.len - 1 - back)])) ++back;
            if (open < reach && back < room && back + 1 + gap + open <= r.whole) out = open, b.len -= back + 1;
        } else if (open < reach && gap + open <= r.whole) {
            out = open;
        }
        k.from += out, k.to += out, k.len -= out;
    }
    const int64_t small = std::max(2 * r.run_out, r.window);
    plan.erase(std::remove_if(plan.begin() + (d.in_place ? 1 : 0), plan.end(), [&](const SpliceKeep& k) { return k.len < small; }), plan.end());
    // The state at the end: one the held conversation had inside the last stretch, so it has read nothing that followed; its own last
    // state where the stretch reaches its end. What lies past it is read as any prompt is.
    const size_t first = d.in_place ? 1 : 0;
    bool set = false;
    while (plan.size() > first && !set) {
        SpliceKeep& k = plan.back();
        const int64_t floor = k.from + std::max(r.window, r.least / 2);
        SpliceState at{-1, 0};
        for (const SpliceState& s : states) {
            if (s.at >= floor && s.at <= k.from + k.len && s.at > at.at) at = s;
            if (k.from + k.len == L && s.stale > d.stale) d.stale = s.stale;   // the last state has read what every checkpoint has
        }
        if (k.from + k.len == L && L >= floor) at = {L, d.stale};
        set = at.at >= 0;
        if (!set && k.len >= std::max(r.least, 4 * r.run_up)) {   // a change before the stretch and one close behind it
            at = {k.from + k.len, 0};
            for (const SpliceState& s : states) at.stale = std::max(at.stale, s.stale);
            set = d.made = true;
        }
        if (set) k.len = at.at - k.from, d.end = k.to + k.len, d.end_from = at.at, d.stale = at.stale;
        else plan.pop_back();
    }
    if (!set) {
        plan.clear(), d.why = "no state inside a kept stretch";
        return d;
    }
    int64_t still = d.prefix;   // the held tokens up to end_from that the prompt holds too
    for (const SpliceKeep& k : same) still += std::clamp<int64_t>(d.end_from - k.from, 0, k.len);
    for (const SpliceKeep& k : plan) d.kept += k.len;
    int64_t a = d.prefix, c = d.prefix;
    for (const SpliceKeep& k : same) {
        if (k.from >= d.end_from) break;
        d.changes.push_back({a, k.from, c, k.to});
        a = k.from + k.len, c = k.to + k.len;
    }
    d.dropped = L - d.prefix;
    for (const SpliceKeep& k : same) d.dropped -= k.len;
    d.stale += std::max<int64_t>(0, d.end_from - still);
    // each change costs a read of its own: only where that beats one long read
    d.cost = 0.03 + 0.05 * (double) d.kept / 200000.0;
    if (d.in_place && resume == 0) d.cost += r.a_read + (double) r.head / r.rate;
    for (size_t i = 0; i < plan.size(); ++i) {
        const int64_t gap = i > 0 ? plan[i].to - (plan[i - 1].to + plan[i - 1].len) + r.run_up : d.in_place ? 0 : plan[i].to - resume;
        if (gap > 0) d.cost += r.a_read + (double) gap / r.rate;
    }
    if (d.made) d.cost += r.a_read + (double) r.run_up / r.rate;
    d.saved = (double) (d.end - resume) / r.rate - d.cost;
    if (d.saved < r.gain || d.saved < 0.2 * (double) (d.end - resume) / r.rate) d.why = "a read is as quick";
    else if ((double) d.stale > r.stale * (double) n) d.why = "the memory has read too much that is gone";
    else if ((double) (d.end - still) > r.stale * (double) n) d.why = "too much of the prompt is new to the memory";
    else d.ok = true;
    return d;
}

/// The runs of tokens that differ between a[0..na) and b[0..nb), as changes at (a0, b0) on: a longest common subsequence, so at most
/// kMost tokens a side past the shared ends (false: longer).
inline bool splice_runs(const int32_t* a, int64_t na, const int32_t* b, int64_t nb, std::vector<SpliceChange>& out) {
    constexpr int64_t kMost = 1500;
    int64_t at = 0;
    while (at < na && at < nb && a[at] == b[at]) ++at;
    while (na > at && nb > at && a[na - 1] == b[nb - 1]) --na, --nb;
    const int64_t x = na - at, y = nb - at;
    if (x > kMost || y > kMost) return false;
    std::vector<uint16_t> len((size_t) ((x + 1) * (y + 1)), 0);   // [i][j]: the longest common subsequence of a[i..] and b[j..]
    const auto L = [&](int64_t i, int64_t j) -> uint16_t& { return len[(size_t) (i * (y + 1) + j)]; };
    for (int64_t i = x; i-- > 0;)
        for (int64_t j = y; j-- > 0;) L(i, j) = a[at + i] == b[at + j] ? (uint16_t) (L(i + 1, j + 1) + 1) : std::max(L(i + 1, j), L(i, j + 1));
    for (int64_t i = 0, j = 0; i < x || j < y;) {
        if (i < x && j < y && a[at + i] == b[at + j]) {
            ++i, ++j;
            continue;
        }
        SpliceChange c{at + i, 0, at + j, 0};
        while ((i < x || j < y) && !(i < x && j < y && a[at + i] == b[at + j])) {
            if (j >= y || (i < x && L(i + 1, j) >= L(i, j + 1))) ++i;
            else ++j;
        }
        c.b = at + i, c.d = at + j;
        out.push_back(c);
    }
    return true;
}

/// Whether a changed place in a system prompt is a clock's or an identifier's: digits, what stands between them, the words of a date, and
/// words that hold digits or only hexadecimal letters. Anything else is an instruction, which everything after it was read under.
inline bool splice_clock_text(std::string_view text) {
    static constexpr std::string_view kWords[] = {
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb", "mar",
        "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "mon", "tue", "wed", "thu", "fri", "sat", "sun", "am", "pm", "utc", "gmt", "z", "t", "st", "nd", "rd", "th", "h", "min", "s", "ms"};
    // a cut inside a word ("Wednes|day") leaves a piece of one: a piece of a listed word is as good
    for (size_t i = 0; i < text.size();) {
        const auto word = [&](char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (unsigned char) ch >= 0x80; };
        if (!word(text[i])) {
            ++i;
            continue;
        }
        std::string w;
        bool digit = false, hex = true;
        for (; i < text.size() && word(text[i]); ++i) {
            const char ch = text[i] >= 'A' && text[i] <= 'Z' ? (char) (text[i] + 32) : text[i];
            digit = digit || (ch >= '0' && ch <= '9');
            hex = hex && ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
            w += ch;
        }
        if (digit || (hex && w.size() >= 2)) continue;
        bool listed = false;
        for (const std::string_view k : kWords) listed = listed || k == w || (w.size() >= 3 && k.find(w) != std::string_view::npos);
        if (!listed) return false;
    }
    return true;
}

/// The rules as set by the environment: BASALT_SPLICE=N keeps stretches of N tokens or more (0: changed prompts are read again from the
/// change); the others are for measurements.
inline SpliceRules splice_rules(int64_t run_up, int64_t window, double rate) {
    static const auto num = [](const char* name, double or_else) {
        const char* e = std::getenv(name);
        return e && *e ? std::atof(e) : or_else;
    };
    static const SpliceRules set = [] {
        SpliceRules r;
        r.least = (int64_t) num("BASALT_SPLICE", 0), r.run_up = (int64_t) num("BASALT_SPLICE_UP", 0);
        r.run_out = (int64_t) num("BASALT_SPLICE_OUT", 128), r.whole = (int64_t) num("BASALT_SPLICE_WHOLE", 6144);
        r.gain = num("BASALT_SPLICE_GAIN", 1.0), r.stale = num("BASALT_SPLICE_STALE", 0.5);
        return r;
    }();
    SpliceRules r = set;
    if (r.run_up <= 0) r.run_up = run_up;
    r.window = window, r.rate = rate;
    return r;
}

}  // namespace basalt::program
