// src/program/serve/session_settle.cpp - a spliced conversation read again at rest. A prompt that changed in its middle is answered from
// the memory it left (session_request_splice.cpp): cells and states computed with the old text before them. While no request waits,
// the conversation is read again in place from its last state that is a whole read's, a piece at a time, each piece's cells over the old
// ones: at the end nothing of the old text is left in the memory, and its checkpoints are a whole read's. A piece reads no cell past
// itself, so a request that comes in between finds every cell either old or new, with the conversation's own state at its end.
// BASALT_SPLICE_REST=0 turns it off, =S waits S seconds after a request (2).
#include "session_runtime.hpp"

namespace basalt::program::serve {

namespace {
double rest_after() {
    static const double s = [] {
        const char* e = std::getenv("BASALT_SPLICE_REST");
        return e && *e ? std::atof(e) : 2.0;
    }();
    return s;
}
}  // namespace

std::vector<ConvCheckpoint>& SessionRuntime::idle_checks(int b) { return idle_is_live(b) ? checks : bs[(size_t) b].checks; }

int SessionRuntime::settle_slot() {
    for (int b = 0; b < (int) bs.size(); ++b) {
        const std::vector<int32_t>* ids = idle_ids(b);
        if (!ids || bs[(size_t) b].swapped || bs[(size_t) b].partial || !idle_imgs(b).empty()) continue;
        if (idle_stale(b) > 0) return b;
        for (const ConvCheckpoint& c : idle_checks(b))
            if (c.stale > 0 && c.ids.size() <= ids->size()) return b;
    }
    return -1;
}

int SessionRuntime::settle_due_ms() {
    if (rest_after() <= 0 || !can_splice() || settle_failed_ || settle_slot() < 0) return -1;
    // the same place changed at request after request (a clock): the read would start over at each, so it waits for a longer rest
    const double wait = splice_repeats_ >= 2 ? std::max(30.0, rest_after()) : rest_after();
    const double left = wait - std::chrono::duration<double>(Clock::now() - request_ended_).count();
    return left > 0 ? (int) (1000.0 * left) + 1 : 0;
}

bool SessionRuntime::settle_idle() {
    const int b = settle_slot();
    if (b < 0) return false;
    const int was = active_slot();
    set_active(b);
    const bool ok = settle_piece(b);
    set_active(was);
    if (!ok) settle_failed_ = true;   // tried again after the next splice
    return ok;
}

bool SessionRuntime::settle_piece(int b) {
    const std::vector<int32_t> ids = *idle_ids(b);
    std::vector<ConvCheckpoint>& chain = idle_checks(b);
    basalt::model::ModelSession& s = session();
    const int64_t L = (int64_t) ids.size();
    const auto t0 = Clock::now();
    ckd_finish();
    // checkpoints a request left aside in slot 0's own chain are not on this conversation's way: the spliced ones go
    if (b == 0 && &chain != &checks)
        checks.erase(std::remove_if(checks.begin(), checks.end(), [](const ConvCheckpoint& c) { return c.stale > 0; }), checks.end());
    // a read that gave way in slot 0 left a second copy of this chain there: its spliced ones go, they are made again in `checks`
    if (b == 0 && &chain == &checks && bs[0].cached) {
        auto& twin = bs[0].checks;
        twin.erase(std::remove_if(twin.begin(), twin.end(), [](const ConvCheckpoint& c) { return c.stale > 0; }), twin.end());
    }
    chain.erase(std::remove_if(chain.begin(), chain.end(), [](const ConvCheckpoint& c) { return c.seam; }), chain.end());   // not worth a stop
    int64_t from = 0, stop = L, due = L + 1;
    const ConvCheckpoint* exact = nullptr;
    for (const ConvCheckpoint& c : chain)
        if (c.stale > 0) due = std::min(due, (int64_t) c.ids.size());
    for (const ConvCheckpoint& c : chain) {   // the last exact one with none spliced before it
        const int64_t p = (int64_t) c.ids.size();
        if (p <= L && p < due && c.stale == 0 && c.imgs.empty() && p > from) from = p, exact = &c;
    }
    for (const ConvCheckpoint& c : chain)   // each spliced checkpoint is made again at its place
        if (const int64_t p = (int64_t) c.ids.size(); c.stale > 0 && p > from) stop = std::min(stop, p);
    int64_t piece = std::max<int64_t>(2048, (int64_t) (splice_rate() / 2048.0) * 2048);   // about a second's read
    if (std::chrono::duration<double>(Clock::now() - request_ended_).count() > 10.0) piece *= 2;   // a long rest: larger pieces read quicker
    if (splice_rules_of().dear()) piece = std::max<int64_t>(piece, 16384);   // a pass's worth: its opening is spread, and a request stops it inside
    if (s.splice_window() > 0 && settle_rate_ > 0)   // a model whose chunk does not stop: about half a second, slower as it goes deeper
        piece = std::clamp<int64_t>((int64_t) (0.5 * settle_rate_ / 512.0) * 512, 512, piece);
    stop = std::min(stop, (from / piece + 1) * piece);
    const auto say = [&](const std::string& why) {
        log::warn("basalt serve", "at rest: the spliced conversation of %lld tokens is not read again: %s", (long long) L, why.c_str());
        return false;
    };
    basalt::core::CheckpointBytes end, here;
    if (const auto r = save_running_now(end, L); !r.ok()) return say(r.message);
    // whatever happens past this point, the conversation's own state goes back to its end
    const auto put_back = [&] {
        (void) s.set_history(ids.data(), L);
        const auto r = restore_running_from(end, L);
        s.hold_drafter(false);
        if (r.ok()) return true;
        log::warn("basalt serve", "at rest: the conversation's state did not go back (%s): it is dropped", r.message.c_str());
        (void) s.set_history(ids.data(), 0);
        if (b == 0 && slot0_solo()) live.clear(), live_ok = false;
        bs[(size_t) b].cached = false;
        chain.clear();
        return false;
    };
    if (!pool_yield_read(b, stop - from)) return say("no room for the read");
    struct Adapted {   // read with the conversation's own adapter; the session rests on the base model
        basalt::model::ModelSession& s;
        ~Adapted() { s.set_adapter(0); }
    } adapted{s};
    s.set_adapter(idle_is_live(b) ? adapter_cached : bs[(size_t) b].adapter);
    s.hold_drafter(true);   // its memory is of the same tokens
    struct Kept {   // what lies behind the piece stays
        basalt::model::ModelSession& s;
        ~Kept() { (void) s.keep_cells(0); }
    } kept_cells{s};
    if (const auto r = s.keep_cells(L); !r.ok()) return s.hold_drafter(false), say(r.message);
    if (exact) {
        (void) s.set_history(ids.data(), from);
        if (const auto r = restore_running_from(exact->state_a, from); !r.ok()) return put_back(), say(r.message);
    }
    basalt::model::PrefillRequest p;
    p.tokens = ids.data() + from, p.n_tokens = (int) (stop - from), p.total_tokens = p.n_tokens, p.pos = from;
    bool stopped = false;
    p.stop = [&] { return stopped = stopped || line_waiting(); };
    p.progress = [](int) { basalt::core::progress_beat(); };
    p.live = [](int) { basalt::core::progress_beat(); };
    const auto t1 = Clock::now();
    const auto r = s.prefill_chunk(p);
    if (r.ok() && !stopped) settle_rate_ = (double) (stop - from) / std::max(1e-3, std::chrono::duration<double>(Clock::now() - t1).count());
    s.end_prompt();
    conversations->limit_reuse(from);   // the cells past it are no longer the ones a parked image left
    if (!r.ok()) return put_back(), say(r.message);
    if (stopped) return put_back();   // a request came: this piece is read again later
    if (const auto e = save_running_now(here, stop); !e.ok()) return put_back(), say(e.message);
    settle_tokens_ += stop - from, settle_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    bool at_check = false;
    for (ConvCheckpoint& c : chain)
        if ((int64_t) c.ids.size() == stop) c.state_a = here, c.stale = 0, at_check = true;
    // the mark of where this read stands moves on, so what is read stays read; a request in between leaves it in the chain
    chain.erase(std::remove_if(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) { return c.settle; }), chain.end());
    if (stop == L) {   // the session stands at its end, all of it read
        s.hold_drafter(false);
        if (idle_is_live(b)) live_stale = 0;
        bs[(size_t) b].stale = 0;
        log::info("basalt serve", "at rest: the spliced conversation of %lld tokens was read again (%lld tokens in %.1f s): its memory is a whole read's",
                  (long long) L, (long long) settle_tokens_, settle_ms_ / 1000.0);
        settle_tokens_ = 0, settle_ms_ = 0, settle_rate_ = 0;
        return true;
    }
    if (!at_check) {
        ConvCheckpoint c;
        c.source = ConvCheckpoint::kPeriodic, c.settle = true, c.ids.assign(ids.begin(), ids.begin() + stop), c.state_a = std::move(here), c.used = ++check_clock;
        chain.push_back(std::move(c));
    }
    return put_back();
}

}  // namespace basalt::program::serve
