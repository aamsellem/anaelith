// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>

namespace basalt::models::mistral5 {

namespace {
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err) {
    const int E = g_.n_embd;
    const bool tail = in_windows(rows);
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err, rows <= chunk_from())) return false;
    // two nodes: the experts a pass borrowed room from go back before a tail of several windows, not after it (a pass that follows would
    // open the path again in any case)
    if (tail && m_.node_role() != 0 && prompt_->began() && !prompt_->routed() && (worker() ? pf_pos_ + pf_n_ - pos0 : rows) > 2 * kRows &&
        !prompt_->end(stream_, err))
        return false;
    if (windows || tail) {
        prompt_->windows_ran();
        rows = std::min(kRows, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    if (prompt_->routed()) rows = std::min(rows, R);   // a chunk at a time: nothing is copied in for more than one
    const int S = pass_chunks(rows, R, prompt_->pass_cap(), prompt_->tail_stream_rows(), kRows);   // (a window-sized tail uses the window kernels)
    rows = std::min(rows, S * R);
    const bool stops = pauses();   // two nodes: other conversations' windows between the blocks
    const bool by_block = S > 1 || stops;   // several chunks share a layer's experts; body() looks for a stop inside a lone chunk (two nodes)
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), at(s), stream_);
            if (worker()) {   // the master's streams at the cut
                cut_rows(w, n_of(s), at(s), false);
            } else if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n_of(s) * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else {
                embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            }
        }
        prompt_->start(stream_);
        if (fd_.on) feat_row0_ = (int) (pos0 - fd_.pos0);
        halted_ = false;
        if (!by_block) body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, kVheadNone, pos0 + rows);
        bool stopped = halted_;
        int bi = 0;   // the next block to launch
        const int blocks = (int) m_.blocks().size();
        const auto block = [&] {
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                if (fd_.on) feat_row0_ = (int) (at(s) - fd_.pos0);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, kVheadNone, at(s) + n_of(s));
            }
            ++bi;
        };
        std::exception_ptr thrown;   // by a block launched inside a window's wait
        struct ReadOn {
            std::function<bool()>& f;
            ~ReadOn() { f = nullptr; }
        } read_on{m_.node_pair().read_on};
        if (stops && master())
            read_on.f = [&] {   // one block at a time: the window that comes next waits for it on the stream
                if (thrown || bi >= blocks || cudaStreamQuery(stream_) != cudaSuccess) return false;
                try {
                    block();
                } catch (...) {
                    thrown = std::current_exception();
                    return false;
                }
                ++beside_on_;
                return true;
            };
        while (by_block && bi < blocks) {
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            if (stops && bi > 0) {
                const bool ok = pause(err);
                if (thrown) std::rethrow_exception(thrown);
                if (!ok) {
                    prompt_->hold(false);
                    return false;
                }
                if (bi >= blocks) break;
            }
            block();
        }
        prompt_->hold(false);
        if (stopped) {   // the next layers' copies may still be on their way to the staging: close the path
            prompt_->use(0);
            rows = 0;
            return m_.node_role() != 0 ? prompt_->end(stream_, err) : prompt_end(err);
        }
        if (master()) {   // the streams at the cut, on their way to the worker
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                cut_rows(w, n_of(s), at(s), true);
            }
            prompt_->use(0);
            win_pos_ = pos0 + rows;
            win_rows_ = 0;
            return check(err);
        }
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (by_block) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
                if (fd_.on) feat_final(w, w.hn, (int) (p0 - fd_.pos0), n);
            }
            if (!m_.mtp()) continue;
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        prompt_->hold(false);
        prompt_->windows_ran();   // the next read opens the path again: what failed (the pack's reads) may have stayed failed in it
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
// BASALT_PROMPT_KEEP=1 (a feature dump's runs: prompt after prompt, a token decoded between them): the path stays open,
// its buffers and the tier's lend with it, so a read does not pay the lend and the refill of the read before.
bool Session::prompt_end(std::string& err) {
    static const bool keep = [] {
        const char* e = std::getenv("BASALT_PROMPT_KEEP");
        return e != nullptr && *e == '1';
    }();
    return keep || hold_prompt_ || windows_beside() || prompt_->end(stream_, err);
}

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    static const int kCopiedFrom = [] { const char* e = std::getenv("BASALT_CHUNK_FROM"); return e ? std::max(2 * kRows, std::atoi(e)) : 320; }();
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// Whether a read of `rows` rows runs in windows: a routed read copies in only what its rows choose, so where one pays it takes
// about what `from` rows take in windows.
bool Session::in_windows(int rows) const {
    return rows <= windows_to() || (rows <= chunk_from() && !prompt_->routed_pays(rows));
}

// (on two nodes the windows of a read overlap, one node's beside the other's, and a routed read's halves do not: it has to be longer;
// both nodes answer the same, or the worker opens its prompt path for a read the master sends in windows)
int Session::windows_to() const {
    static const int set = [] { const char* e = std::getenv("BASALT_ROUTED_FROM"); return e && *e ? std::atoi(e) : 0; }();
    return std::min(set > 0 ? set : m_.node_role() != 0 && g_.n_embd > 4096 ? 256 : 96, chunk_from());
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    if (prompt_room_pays(tokens)) {   // what the other slots back here, and as much again on the worker
        const std::lock_guard<std::mutex> lk(m_.kv_pool().mu);
        const core::KvPool& p = m_.kv_pool().pool;
        const uint64_t all = p.budget() - p.free();
        if (all > pk_.backing()) return all - pk_.backing();
    }
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) return node_prefill(r.tokens, nullptr, r.n_tokens, r.pos, &r);
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    feat_begin(r.pos, r.n_tokens);                    // BASALT_FEAT_DUMP on one machine
    int done = 0;
    bool windows = false;
    prompt_->judge_routed();
    // a short last piece past the window tail rides in the read's last pass as one more chunk (PromptPath::ride)
    const int last = r.n_tokens % PromptPath::kMaxChunk;
    prompt_->ride(r.n_tokens > last && last > 2 * kRows && last <= PromptPath::kTailRides ? last : 0);
    const int windowed = prompt_->tail_ride() > 0 ? 2 * kRows : chunk_from();   // a last piece of at most so many rows
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= windowed ? left - tail : left;
        // the short last piece rides in the last pass, so it is not spread as a chunk of its own
        const int rem = bulk % PromptPath::kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= prompt_->tail_ride() ? rem : 0;
        const int chunks = (bulk - ride + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk + (passes_left == 1 ? ride : 0));
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        prompt_->more(r.n_tokens - t0 - n > chunk_from());
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err)) return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    feat_end(r.tokens, done);
    prof_prompt_log("");
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends (copies) or
    // grown ext slots it shrinks (homes) for the encode and restores after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const bool borrow = tier && free_b < tier->free_floor() + room;
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (tier->partial_lend()) {
            if (!tier->lend(room))
                return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                                  " MiB)"};
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        if (status != cudaSuccess || free_b < tier->free_floor() + room) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB, " + std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (chain_.pending) {   // --node-chain: a window run ahead goes before anything else
        if (chain_dropped_ < 4) basalt::log::info("basalt node", "--node-chain: dropped by %s", __func__);
        chain_drop();
    }
    if (master()) return node_prefill(nullptr, rows, n_rows, pos, nullptr);
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    prompt_->judge_routed();
    prompt_->ride(0);   // a picture's rows are chunks of their own
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
