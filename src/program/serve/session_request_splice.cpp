// src/program/serve/session_request_splice.cpp - a prompt that changed in its middle, without reading again what follows the change.
// The live conversation holds, past the first difference, long stretches the new prompt holds too (splice_plan). A model whose
// long memory has no positions (ModelSession::splices_cells) keeps their cells: they are set aside, the changed tokens are read in
// their place from the closest running state before them, and the stretches' cells go back behind them. The running state at
// the end is the one the conversation had there. The cells and that state were computed with the old text before them, so a reply can
// differ from the one a whole read gives; BASALT_SPLICE=N turns it on for stretches of N tokens or more.
#include "session_runtime.hpp"

#include "basalt/program/splice_plan.hpp"

namespace basalt::program::serve {

bool SessionRuntime::can_splice() const { return splice_least() > 0 && sessions_[0]->splices_cells(); }

int64_t SessionRequest::user_turn_at() const {
    if (splice_least() <= 0) return -1;
    return rt_.session().last_user_turn(ids.data(), n, read_from);
}

bool SessionRequest::splice_live() {
    const int64_t least = splice_least();
    basalt::model::ModelSession& s = rt_.session();
    if (least <= 0 || !s.splices_cells() || geni || ppl != nullptr || !runtime_.req_imgs.empty() || !runtime_.live_imgs.empty()) return false;
    const auto t0 = Clock::now();
    const std::vector<int32_t> held = runtime_.live;
    const int64_t L = (int64_t) held.size();
    const int64_t prefix = std::mismatch(held.begin(), held.begin() + std::min<int64_t>(L, n), ids32.begin()).first - held.begin();
    std::vector<SpliceKeep> plan = splice_plan(held, ids32, prefix, least);
    // what both start with, past the last checkpoint: its cells are in place, only the running state at its end is missing
    const bool in_place = std::min<int64_t>(prefix, n - 1) - resume >= least;
    if (in_place) plan.insert(plan.begin(), SpliceKeep{resume, resume, std::min<int64_t>(prefix, n - 1) - resume});
    // the tokens right behind a change were read with the old text beside them: they are read again too
    static const int64_t run_out = [] { const char* e = std::getenv("BASALT_SPLICE_OUT"); return e ? (int64_t) std::atoll(e) : (int64_t) 128; }();
    static const int64_t set_up = [] { const char* e = std::getenv("BASALT_SPLICE_UP"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    const int64_t run_up = set_up > 0 ? set_up : (int64_t) s.splice_run_up();
    const bool travels = s.splice_state_travels();
    // a changed message is read again whole, from the token that opens it to the one that opens the next, unless it is a long one
    // (a system prompt with its tools): then run_out tokens past the change
    static const int64_t whole = [] { const char* e = std::getenv("BASALT_SPLICE_WHOLE"); return e ? (int64_t) std::atoll(e) : (int64_t) 6144; }();
    for (size_t i = in_place ? 1 : 0; i < plan.size(); ++i) {
        SpliceKeep& k = plan[i];
        int64_t d = std::min(run_out, k.len / 2), open = 0;   // the next message's first token, from the stretch's start
        while (open < std::min(whole, k.len) && !s.opens_message(ids32[(size_t) (k.to + open)])) ++open;
        const bool next = open < std::min(whole, k.len);
        const int64_t gap = i > 0 ? k.to - (plan[i - 1].to + plan[i - 1].len) : k.to - prefix;
        int64_t back = 0;   // the changed message's first token, back from where the stretch before ends
        if (i > 0) {
            SpliceKeep& b = plan[i - 1];
            while (back < std::min(whole, b.len) && !s.opens_message(ids32[(size_t) (b.to + b.len - 1 - back)])) ++back;
            back = back < std::min(whole, b.len) ? back + 1 : -1;
            if (next && back > 0 && back + gap + open <= whole) d = open, b.len -= back;
        } else if (next && gap + open <= whole) {
            d = open;
        }
        k.from += d, k.to += d, k.len -= d;
    }
    plan.erase(std::remove_if(plan.begin() + (in_place ? 1 : 0), plan.end(), [&](const SpliceKeep& k) { return k.len < 2 * run_out; }), plan.end());
    // the state at the end of the last stretch: a checkpoint near its end; else the conversation's own where the stretch reaches its
    // end, or nearly (the state then remembers a little more than the prompt holds); else the last checkpoint inside it
    constexpr int64_t kNear = 4096;
    std::vector<ConvCheckpoint>& checks = runtime_.checks;
    const auto last_check = [&](int64_t lo, int64_t hi) {   // the latest checkpoint of held[0..p), lo <= p <= hi
        const ConvCheckpoint* best = nullptr;
        for (const ConvCheckpoint& c : checks)
            if (const int64_t p = (int64_t) c.ids.size(); p >= lo && p <= hi && (!best || p > (int64_t) best->ids.size())) best = &c;
        return best;
    };
    int64_t end = 0;   // the new conversation's tokens once spliced
    const ConvCheckpoint* at_end = nullptr;
    while (!plan.empty()) {
        const SpliceKeep k = plan.back();
        end = k.to + k.len;
        at_end = last_check(k.from, k.from + k.len);
        if (L == k.from + k.len || (L - (k.from + k.len) <= kNear && !(at_end && k.from + k.len - (int64_t) at_end->ids.size() <= kNear))) {
            at_end = nullptr;
            break;
        }
        if (at_end) {
            end = k.to + ((int64_t) at_end->ids.size() - k.from);
            if (end - k.to >= least) break;
        }
        plan.pop_back(), at_end = nullptr;
    }
    int64_t kept = 0;
    for (const SpliceKeep& k : plan) kept += k.len;
    if (plan.empty() || kept < least) return false;
    // each change costs a read of its own: only where that beats one long read (a quarter of a second a read, and its tokens)
    const double rate = 1000.0 * s.splice_read_rate();
    double cost = 0.05 * (double) kept / 200000.0;
    for (size_t i = 0; i < plan.size(); ++i) {
        const int64_t gap = i > 0 ? plan[i].to - (plan[i - 1].to + plan[i - 1].len) + run_up : in_place ? 0 : plan[i].to - resume;
        if (gap > 0) cost += 0.25 + (double) gap / rate;
    }
    if (!travels) cost += 0.25 + (double) run_up / rate;
    if (cost > 0.8 * (double) (end - resume) / rate) {
        basalt::log::info("basalt serve", "splice: %zu pieces would take about %.1f s, a whole read %.1f s: read whole", plan.size(), cost, (double) (end - resume) / rate);
        return false;
    }
    // A state set down at `p` that is not its own place: the session's tokens are the prompt's from here on.
    const auto set_state = [&](const basalt::core::CheckpointBytes& state, int64_t p) {
        (void) s.set_history(ids32.data(), p);
        return rt_.restore_running_from(state, p);
    };
    const auto fail = [&](const std::string& why) {   // the cells are half moved: the prompt is read from its start
        basalt::log::warn("basalt serve", "splice: %s; reading the prompt from the start", why.c_str());
        runtime_.live.clear(), checks.clear();
        resume = 0;
        return false;
    };
    basalt::core::CheckpointBytes tail;
    if (!at_end)
        if (const auto r = rt_.save_running_now(tail, L); !r.ok()) return false;
    const int64_t last_at = at_end ? (int64_t) at_end->ids.size() : L;   // where that state stood
    basalt::core::CheckpointBytes last = at_end ? at_end->state_a : std::move(tail);
    std::vector<ConvCheckpoint> kept_checks;   // the ones before the change as they are, those inside a stretch at their new place
    // the stretches go to their new places first; the changed tokens are then read into the gaps
    std::vector<basalt::model::ModelSession::CellMove> moves;
    for (const SpliceKeep& k : plan) moves.push_back({k.from, k.to, k.len});
    if (const auto r = s.move_cells(moves); !r.ok()) return fail(r.message);
    const auto t1 = Clock::now();
    struct Hold {   // one prompt path for all the short reads
        basalt::model::ModelSession& s;
        explicit Hold(basalt::model::ModelSession& x) : s(x) { s.hold_prompt(true); }
        ~Hold() { s.hold_prompt(false); }
    };
    int64_t read = 0, again = 0;
    {
        const Hold hold(s);
        const auto read_at = [&](int64_t a, int64_t b) {
            basalt::model::PrefillRequest p;
            p.tokens = ids32.data() + a, p.n_tokens = (int) (b - a), p.total_tokens = p.n_tokens, p.pos = a;
            return s.prefill_chunk(p);
        };
        int64_t from = resume;   // where the state stands
        if (in_place) {
            // nothing is read before the first change: its state comes with it below
        } else if (from > 0) {
            const ConvCheckpoint* c = last_check(from, from);
            if (!c || !checkpoint_mount(*c)) return fail("the checkpoint before the change does not mount");
        }   // from 0 the first read clears the state
        runtime_.conversations->limit_reuse(prefix);
        for (size_t i = in_place ? 1 : 0; i < plan.size(); ++i) {
            const SpliceKeep& k = plan[i];
            if (i > 0) {   // a change past a stretch: from the closest state before it, over at most kNear tokens read again
                const SpliceKeep& b = plan[i - 1];
                const ConvCheckpoint* c = last_check(b.from, b.from + b.len);
                const int64_t stop = b.to + b.len;
                int64_t p = c ? b.to + ((int64_t) c->ids.size() - b.from) : 0;
                const bool near = c && stop - p <= kNear;
                const bool here = near && (travels || p == (int64_t) c->ids.size());
                if (!here) p = std::max(travels ? b.to : (int64_t) 0, stop - run_up);   // another place's state, brought here by the run_up tokens before the change
                if (!travels && !here && p < 2 * run_up) p = 0;                          // near the start: from it
                if (p > 0)
                    if (const auto r = set_state(c && (travels || here) ? c->state_a : last, p); !r.ok()) return fail(r.message);
                // those tokens' own cells stay the ones their first read left
                std::vector<uint8_t> own(stop > p ? s.splice_bytes(stop - p) : 0);
                if (stop > p)
                    if (const auto r = s.cells_out(p, stop - p, own.data()); !r.ok()) return fail(r.message);
                if (const auto r = read_at(p, k.to); !r.ok()) return fail(r.message);
                if (stop > p)
                    if (const auto r = s.cells_in(p, stop - p, own.data()); !r.ok()) return fail(r.message);
                again += stop - p, read += k.to - stop;
                continue;
            }
            if (k.to > from) {
                if (const auto r = read_at(from, k.to); !r.ok()) return fail(r.message);
                read += k.to - from;
            }
        }
    }
    if (travels || last_at == end) {
        if (const auto r = set_state(last, end); !r.ok()) return fail(r.message);
    } else {   // the end's own state, from the run_up tokens before it
        const int64_t p = end < 3 * run_up ? 0 : end - run_up;
        std::vector<uint8_t> own(s.splice_bytes(end - p));
        if (const auto r = s.cells_out(p, end - p, own.data()); !r.ok()) return fail(r.message);
        if (p > 0)
            if (const auto r = set_state(last, p); !r.ok()) return fail(r.message);
        basalt::model::PrefillRequest q;
        q.tokens = ids32.data() + p, q.n_tokens = (int) (end - p), q.total_tokens = q.n_tokens, q.pos = p;
        if (const auto r = s.prefill_chunk(q); !r.ok()) return fail(r.message);
        if (const auto r = s.cells_in(p, end - p, own.data()); !r.ok()) return fail(r.message);
        if (const auto r = rt_.save_running_now(last, end); !r.ok()) return fail(r.message);
        again += end - p;
    }
    const auto t2 = Clock::now();
    for (ConvCheckpoint& c : checks) {
        const int64_t p = (int64_t) c.ids.size();
        int64_t q = p <= prefix ? p : -1;
        for (const SpliceKeep& k : plan)
            if (p > k.from && p <= k.from + k.len) q = k.to + (p - k.from);
        if (q < 1 || q > end || (!travels && q != p)) continue;
        c.ids.assign(ids32.begin(), ids32.begin() + q);
        kept_checks.push_back(std::move(c));
    }
    checks = std::move(kept_checks);
    if (!last_check(end, end)) {   // the next question starts from here again
        ConvCheckpoint c;
        c.source = ConvCheckpoint::kTurnEnd, c.ids.assign(ids32.begin(), ids32.begin() + end), c.state_a = last, c.used = ++runtime_.check_clock;
        checks.push_back(std::move(c));
    }
    runtime_.live.assign(ids32.begin(), ids32.begin() + end);
    basalt::log::info("basalt serve", "splice: the prompt left the conversation at token %lld of %lld; %lld tokens kept without a read in %zu piece%s, "
                      "%lld read in their place, %lld before the changes read again, %.0f ms (cells moved in %.0f, reads %.0f)",
                      (long long) prefix, (long long) L, (long long) kept, plan.size(), plan.size() == 1 ? "" : "s", (long long) read, (long long) again,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), std::chrono::duration<double, std::milli>(t1 - t0).count(),
                      std::chrono::duration<double, std::milli>(t2 - t1).count());
    resume = end, from_live = true;
    return true;
}

}  // namespace basalt::program::serve
