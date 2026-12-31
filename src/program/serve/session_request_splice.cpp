// src/program/serve/session_request_splice.cpp - a prompt that changed in its middle, without reading again what follows the change.
// The live conversation holds, past the first difference, long stretches the new prompt holds too (splice_plan.hpp decides). A model
// whose long memory has no positions (ModelSession::splices_cells) keeps their cells: they move to their new places on the card, the
// changed tokens are read into the gaps, and the running state at the end is the one the conversation had there. The kept cells and
// that state were computed with the old text before them, so a reply can differ from the one a whole read gives; a checkpoint made
// this way says so (ConversationCheckpoint::stale), and a system prompt's never serves another chat. BASALT_SPLICE=N turns it on for
// stretches of N tokens or more.
#include "session_runtime.hpp"

#include "basalt/program/splice_plan.hpp"

namespace basalt::program::serve {

// The disk tier's files do not tell a spliced conversation from one read whole: with it on, none is made.
bool SessionRuntime::can_splice() const { return sessions_[0]->splices_cells() && !disk.enabled() && splice_rules_of().least > 0; }

SpliceRules SessionRuntime::splice_rules_of() const {
    const basalt::model::ModelSession& s = *sessions_[0];
    const basalt::model::ModelSession::SpliceCosts c = s.splice_costs();
    SpliceRules r = splice_rules(s.splice_run_up(), s.splice_window(), 1000.0 * s.splice_read_rate(), s.splice_few(), c.open, c.few_open, c.few_row);
    if (!r.dear()) r.near = s.splice_near();
    return r;
}

SpliceDecision SessionRuntime::splice_of(const std::vector<int32_t>& held, const std::vector<ConvCheckpoint>& chain, const std::vector<int32_t>& prompt,
                                         int64_t resume, int64_t held_stale) const {
    if (!can_splice()) return {};
    std::vector<SpliceState> states{{(int64_t) held.size(), held_stale}};
    for (const ConvCheckpoint& c : chain)
        if (c.imgs.empty() && c.ids.size() <= held.size()) states.push_back({(int64_t) c.ids.size(), c.stale, c.seam});
    const basalt::model::ModelSession& s = *sessions_[0];
    SpliceDecision d = splice_decide(held, prompt, states, resume, splice_rules_of(), [&](int32_t t) { return s.opens_message(t); });
    // What follows a system prompt was read under it: a clock or an identifier may change there, an instruction or a tool may not.
    if (d.ok) {
        const int64_t nh = s.first_user_turn(held.data(), (int64_t) held.size()), np = s.first_user_turn(prompt.data(), (int64_t) prompt.size());
        std::vector<SpliceChange> runs;
        bool clock = d.prefix >= nh && d.prefix >= np;
        if (!clock && splice_runs(held.data(), nh, prompt.data(), np, runs)) {
            clock = true;
            const auto stamp = [&](const std::vector<int32_t>& t, int64_t a, int64_t b, int64_t end) {   // t[a, b) in its line
                int64_t lo = a, hi = b;
                while (lo > 0 && a - lo < 48 && token_bytes(t[(size_t) lo - 1]).find('\n') == std::string_view::npos) --lo;
                while (hi < end && hi - b < 48 && token_bytes(t[(size_t) hi]).find('\n') == std::string_view::npos) ++hi;
                std::string line;
                size_t x = 0, y = 0;
                for (int64_t i = lo; i <= hi; ++i) {
                    if (i == a) x = line.size();
                    if (i == b) y = line.size();
                    if (i < hi) line += token_bytes(t[(size_t) i]);
                }
                return splice_clock_text(line, x, y);
            };
            for (const SpliceChange& c : runs)
                clock = clock && c.b - c.a <= 96 && c.d - c.c <= 96 && stamp(held, c.a, c.b, nh) && stamp(prompt, c.c, c.d, np);
        }
        if (!clock) d.ok = false, d.why = "the system prompt changed";
    }
    return d;
}

int64_t SessionRequest::user_turn_at() const {
    if (!rt_.can_splice()) return -1;
    const int64_t at = rt_.session().last_user_turn(ids.data(), n, read_from);
    // where the first one opens every chat of this system prompt begins: no turn end of this one (root_at keeps a long one)
    if (at >= 0 && at == rt_.session().first_user_turn(ids32.data(), n)) return -1;
    // where opening a read is dear a stop between two long parts costs more than a state made there later
    if (const SpliceRules rules = rt_.splice_rules_of(); rules.dear() && at - read_from > rules.few && n - at > rules.few) return -1;
    return at;
}

bool SessionRequest::splice_live(bool parked_one) {
    basalt::model::ModelSession& s = rt_.session();
    if (!rt_.can_splice() || geni || ppl != nullptr || !runtime_.req_imgs.empty() || !runtime_.live_imgs.empty() || want_adapter != runtime_.adapter_cached) return false;
    set_adapter(want_adapter);   // the changed tokens are read with it too, before restore() sets it
    const auto t0 = Clock::now();
    const std::vector<int32_t> held = runtime_.live;
    const int64_t L = (int64_t) held.size();
    const SpliceDecision d = rt_.splice_of(held, runtime_.checks, ids32, resume, runtime_.live_stale);
    if (!d.ok) {
        if (!d.why.empty())
            basalt::log::info("basalt serve", "splice: not this prompt (%s): it left the conversation at token %lld of %lld, %.1f s at most to save",
                              d.why.c_str(), (long long) d.prefix, (long long) L, d.saved);
        return false;
    }
    const std::vector<SpliceKeep>& plan = d.plan;
    const SpliceRules rules = rt_.splice_rules_of();
    // a conversation of which this prompt takes a part goes on elsewhere: it is parked first
    // and so is one whose joining takes long: a stop on the way leaves its cells half moved
    const bool part = d.takes_part(L, runtime_.conversations->enabled()), lengthy = d.cost > 3.0;
    if (!parked_one && (part || lengthy) && !runtime_.park_current(0, 1)) return false;   // 1: its checkpoints are copied, not handed over
    bool kept = false;
    if (part || lengthy) runtime_.conversations->each_live(want_adapter, [&](const std::vector<int32_t>& h, const std::vector<ImgKey>& imgs) { kept = kept || (imgs.empty() && h == held); });
    if (!parked_one && part && !kept) return false;
    const bool may_stop = lengthy && kept;   // with no copy anywhere it runs to its end and keeps the conversation
    int64_t to_read = 0;
    for (size_t i = 0; i < plan.size(); ++i) to_read += i > 0 ? plan[i].to - (plan[i - 1].to + plan[i - 1].len) + rules.run_up : d.in_place ? 0 : plan[i].to - resume;
    if (!rt_.pool_yield_read(rt_.active_slot(), to_read)) return false;   // the read's buffers: idle conversations leave the card first
    std::vector<ConvCheckpoint>& checks = runtime_.checks;
    const auto check_at = [&](int64_t lo, int64_t hi) {   // the latest checkpoint of held[0..p), lo <= p <= hi
        const ConvCheckpoint* best = nullptr;
        for (const ConvCheckpoint& c : checks)
            if (const int64_t p = (int64_t) c.ids.size(); c.imgs.empty() && p >= lo && p <= hi && (!best || p > (int64_t) best->ids.size())) best = &c;
        return best;
    };
    basalt::core::CheckpointBytes last;   // the state that ends up at d.end
    if (d.made) {
        // made below, once the changes are read
    } else if (d.end_from == L) {
        if (const auto r = rt_.save_running_now(last, L); !r.ok()) return false;
    } else if (const ConvCheckpoint* c = check_at(d.end_from, d.end_from)) {
        last = c->state_a;
    } else {
        return false;
    }
    const auto fail = [&](const std::string& why) {   // the cells past `resume` are half moved: what both conversations share stays
        checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) { return (int64_t) c.ids.size() > resume; }), checks.end());
        if (resume > 0 && !check_at(resume, resume)) resume = 0;
        if (resume == 0) checks.clear();
        runtime_.live.clear();   // no park takes the half-moved cells
        from_live = false;
        basalt::log::warn("basalt serve", "splice: %s; reading the prompt from token %lld", why.c_str(), (long long) resume);
        return false;
    };
    // The state made at `from` set down at `p`: the session's tokens are the prompt's from here on.
    const auto set_state = [&](const basalt::core::CheckpointBytes& state, int64_t from, int64_t p) {
        if (from <= 0 || p <= 0 || state.size() == 0) return basalt::model::Result{basalt::model::Status::Error, "no state to set down"};
        (void) s.set_history(ids32.data(), p);
        const int64_t W = rules.window;
        basalt::core::CheckpointBytes wide;
        const int64_t has = std::min(from, W), wants = std::min(p, W);
        if (has != wants) {   // a ring not full at one of the two: its latest places, zeros before them, which add nothing
            const size_t cell = state.size() / (size_t) has, same = (size_t) std::min(has, wants) * cell;
            wide.resize((size_t) wants * cell);
            std::memset(wide.data(), 0, wide.size() - same);
            std::memcpy(wide.data() + (wide.size() - same), state.data() + (state.size() - same), same);
        }
        if (const auto r = rt_.restore_running_from(has != wants ? wide : state, p); !r.ok()) return r;
        return s.shift_state(from, p);
    };
    // beside decoding slots a read goes chunk by chunk on the model's grid, their windows with it (read_to)
    const auto read_at = [&](int64_t a, int64_t b) {
        const auto bad = [](const char* why) { return basalt::model::Result{basalt::model::Status::Error, why}; };
        while (a < b) {
            const int64_t grid = rt_.batch_running() ? (int64_t) s.prefill_window_rows() : 0;
            const int64_t e = grid > 0 ? std::min(b, (a / grid + 1) * grid) : b;
            basalt::model::PrefillRequest p;
            p.tokens = ids32.data() + a, p.n_tokens = (int) (e - a), p.total_tokens = p.n_tokens, p.pos = a;
            p.progress = [](int) { basalt::core::progress_beat(); };
            p.live = [](int) { basalt::core::progress_beat(); };
            if (may_stop) p.stop = [this] { return runtime_.halted(); };
            p.others = p.between = grid > 0;
            const bool beside = grid > 0 && e - a >= s.prefill_beside_rows();
            bool failed = false;
            const auto r = beside ? read_beside(p, failed) : s.prefill_chunk(p);
            if (failed) splice_broke = true;
            if (failed) return bad("a window beside the read failed");
            if (!r.ok()) return r;
            if (may_stop && runtime_.halted()) return bad("stopped");
            if (grid > 0 && !beside && rt_.read_window_ready() && !rt_.next_batch_window()) {
                splice_broke = true;
                return bad("a window between two reads failed");
            }
            a = e;
        }
        return basalt::model::Result{};
    };
    // the state before the first change comes from what both conversations share
    basalt::core::CheckpointBytes prev;   // the latest state that has read this prompt's text alone, and where it stood
    int64_t prev_at = 0;
    if (resume > 0) {
        const ConvCheckpoint* c = check_at(resume, resume);
        if (!c) return false;
        prev = c->state_a, prev_at = resume;
    }
    // the stretches go to their new places first; the changed tokens are then read into the gaps
    std::vector<basalt::model::ModelSession::CellMove> moves;
    for (const SpliceKeep& k : plan) moves.push_back({k.from, k.to, k.len});
    struct Kept {   // the cells behind the reads below stay
        basalt::model::ModelSession& s;
        ~Kept() { (void) s.keep_cells(0); }
    } kept_cells{s};
    if (!s.keep_cells(d.end).ok()) return false;
    if (const auto r = s.move_cells(moves); !r.ok()) return r.status == basalt::model::Status::Refused ? false : fail(r.message);
    runtime_.conversations->limit_reuse(d.prefix);
    const auto t1 = Clock::now();
    int64_t read = 0, again = 0;
    {
        struct Hold {   // one prompt path for all the short reads
            basalt::model::ModelSession& s;
            explicit Hold(basalt::model::ModelSession& x) : s(x) { s.hold_prompt(true); }
            ~Hold() { s.hold_prompt(false); }
        } const hold(s);
        // the first change opens inside those first tokens: they are read once, with it
        const bool from_start = resume == 0 && d.in_place && plan[0].to + plan[0].len < rules.head;
        if (resume == 0 && d.in_place && !from_start) {   // no state before the change: one from the conversation's first tokens, whose cells come out the same
            if (const auto r = read_at(0, rules.head); !r.ok()) return fail(r.message);
            if (const auto r = rt_.save_running_now(prev, rules.head); !r.ok()) return fail(r.message);
            prev_at = rules.head, again += rules.head;
        }
        for (size_t i = d.in_place ? 1 : 0; i < plan.size(); ++i) {
            const SpliceKeep& k = plan[i];
            int64_t stop = resume, p = resume;   // the gap's first token, and where the reading starts
            const bool zero = i == 1 && from_start;
            if (i > 0) {
                // a change past a stretch: from a state the conversation had inside it, close before its end, else from the latest one
                // that has read this prompt, brought here by the run_up tokens before the change
                const SpliceKeep& b = plan[i - 1];
                const bool own = i == 1 && d.in_place;   // the shared start: every state in it is this prompt's
                stop = b.to + b.len;
                const ConvCheckpoint* c = nullptr;
                const int64_t lo = b.from + (own ? 0 : std::max<int64_t>(rules.window, 1)), hi = b.from + b.len;
                for (const ConvCheckpoint& x : checks)
                    if (const int64_t at = (int64_t) x.ids.size(); !zero && x.imgs.empty() && at >= lo && at <= hi && rules.serves(hi - at, x.seam, own) &&
                                                                   (!c || at > (int64_t) c->ids.size() || (at == (int64_t) c->ids.size() && c->seam))) c = &x;
                p = zero ? 0 : c ? b.to + ((int64_t) c->ids.size() - b.from) : std::max<int64_t>(b.to, stop - rules.run_up);
                if (!zero && !c && own && p < prev_at) p = prev_at;   // the state from the start is this prompt's own at its place
                if (!zero)   // from 0 the first read clears the state
                    if (const auto r = set_state(c ? c->state_a : prev, c ? (int64_t) c->ids.size() : prev_at, p); !r.ok()) return fail(r.message);
            } else if (resume > 0) {
                if (const auto r = set_state(prev, prev_at, resume); !r.ok()) return fail(r.message);
            }   // from 0 the first read clears the state
            if (k.to == p) continue;
            // the run-up's own cells stay the ones their first read left, with the one before it (a drafter's row writes there)
            const int64_t keep_from = std::max<int64_t>(0, p - 1);
            std::vector<uint8_t> own_cells(stop > p && !zero ? s.splice_bytes(stop - keep_from) : 0);
            if (!own_cells.empty())
                if (const auto r = s.cells_out(keep_from, stop - keep_from, own_cells.data()); !r.ok()) return fail(r.message);
            if (const auto r = read_at(p, k.to); !r.ok()) return fail(r.message);
            if (const auto r = rt_.save_running_now(prev, k.to); !r.ok()) return fail(r.message);
            prev_at = k.to;
            if (!own_cells.empty())
                if (const auto r = s.cells_in(keep_from, stop - keep_from, own_cells.data()); !r.ok()) return fail(r.message);
            again += stop - p, read += k.to - stop;
        }
    }
    if (d.made) {   // from the latest state that has read this prompt alone, over the last tokens before the end
        const int64_t p = d.end - rules.end_up;
        std::vector<uint8_t> own_cells(s.splice_bytes(rules.end_up + 1));
        if (const auto r = s.cells_out(p - 1, rules.end_up + 1, own_cells.data()); !r.ok()) return fail(r.message);
        if (const auto r = set_state(prev, prev_at, p); !r.ok()) return fail(r.message);
        if (const auto r = read_at(p, d.end); !r.ok()) return fail(r.message);
        if (const auto r = rt_.save_running_now(last, d.end); !r.ok()) return fail(r.message);
        if (const auto r = s.cells_in(p - 1, rules.end_up + 1, own_cells.data()); !r.ok()) return fail(r.message);
        again += rules.end_up;
    }
    if (const auto r = set_state(last, d.made ? d.end : d.end_from, d.end); !r.ok()) return fail(r.message);
    if (rules.window > 0 && !d.made && d.end_from != d.end)
        if (const auto r = rt_.save_running_now(last, d.end); !r.ok()) return fail(r.message);
    // The checkpoints of the shared start stay as they are. One inside a stretch goes along when a user's turn opened before it: one
    // that only holds the system prompt would serve other chats, which read theirs once instead.
    std::vector<ConvCheckpoint> kept_checks;
    int seams = 0;   // the two latest places a change was behind, and this one's
    for (size_t i = checks.size(); i-- > 0;)
        if (checks[i].seam && ++seams > 1) checks.erase(checks.begin() + (std::ptrdiff_t) i);
    for (ConvCheckpoint& c : checks) {
        const int64_t p = (int64_t) c.ids.size();
        int64_t q = p <= d.prefix ? p : -1;
        if (q < 0)
            for (const SpliceKeep& k : plan)
                if (p > k.from + rules.window && p <= k.from + k.len && (rules.window == 0 || k.to == k.from)) q = k.to + (p - k.from);
        if (q < 1 || q >= d.end) continue;
        if (p > d.prefix) {
            if (c.settle) continue;   // how far a read at rest came no longer holds
            if (c.source == ConvCheckpoint::kRoot || s.last_user_turn(ids.data(), q, -1) < 0) continue;
            c.stale = std::max<int64_t>(1, std::max(c.stale, d.stale));
        }
        c.ids.assign(ids32.begin(), ids32.begin() + q);
        kept_checks.push_back(std::move(c));
    }
    if (prev_at > resume && prev_at < d.end && prev_at > d.prefix && s.last_user_turn(ids.data(), prev_at, -1) >= 0 &&
        std::none_of(kept_checks.begin(), kept_checks.end(), [&](const ConvCheckpoint& c) { return (int64_t) c.ids.size() == prev_at; })) {
        ConvCheckpoint c;
        c.source = ConvCheckpoint::kPeriodic, c.seam = true, c.ids.assign(ids32.begin(), ids32.begin() + prev_at), c.state_a = std::move(prev);
        c.stale = std::max<int64_t>(1, d.stale), c.used = ++runtime_.check_clock;
        kept_checks.push_back(std::move(c));
    }
    checks = std::move(kept_checks);
    if (s.last_user_turn(ids.data(), d.end, -1) >= 0) {   // the next question starts from here again
        ConvCheckpoint c;
        c.source = ConvCheckpoint::kTurnEnd, c.ids.assign(ids32.begin(), ids32.begin() + d.end), c.state_a = std::move(last);
        c.stale = std::max<int64_t>(1, d.stale), c.used = ++runtime_.check_clock;
        checks.push_back(std::move(c));
    }
    runtime_.live.assign(ids32.begin(), ids32.begin() + d.end);
    runtime_.live_stale = std::max<int64_t>(1, d.stale);
    spliced_read = read + again;
    rt_.splice_repeats_ = rt_.splice_place_ >= 0 && std::abs(rt_.splice_place_ - d.prefix) <= 64 ? rt_.splice_repeats_ + 1 : 0;
    rt_.splice_place_ = d.prefix, rt_.settle_failed_ = false, rt_.settle_tokens_ = 0, rt_.settle_ms_ = 0, rt_.settle_rate_ = 0;
    basalt::log::info("basalt serve", "splice: the prompt left the conversation at token %lld of %lld; %lld tokens kept without a read in %zu piece%s, "
                      "%lld read in their place, %lld before the changes read again, %lld gone from the conversation since its last whole read, "
                      "%.0f ms (cells moved in %.0f)",
                      (long long) d.prefix, (long long) L, (long long) d.kept, plan.size(), plan.size() == 1 ? "" : "s", (long long) read,
                      (long long) again, (long long) d.stale, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      std::chrono::duration<double, std::milli>(t1 - t0).count());
    resume = d.end, from_live = true;
    return true;
}

}  // namespace basalt::program::serve
