// src/models/deepseek41/session_node_worker.cpp - Session on a two-node worker: a window's, a prompt's and a state request's end of the link.
#include "models/deepseek41/session_internal.hpp"

#include <cmath>

namespace basalt::models::deepseek41 {

// (worker) The head's inputs, the sampling and the histories of the window before a chained one, set aside as the
// chained window begins: a draw the master asks for on that window's rows is made from them.
void Session::node_prev_stash(int T) {
    node_prev_ran_ = false;
    if (T < 1 || T > kMaxWindow || head_q8_ == nullptr) return;
    ToCard hc(*this, head_);
    core::OnDevice here(cs_[(size_t) head_].dev);
    const size_t xrow = kernels::native_q8_1_bytes((int) g_.n_embd, 1);
    if (node_prev_q8_ == nullptr) {
        void *a = nullptr, *b = nullptr;
        if (cudaMalloc(&a, (size_t) kMaxWindow * xrow) != cudaSuccess || cudaMalloc(&b, (size_t) kHistoryCap * kMaxWindow * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            if (a) cudaFree(a);
            return;
        }
        allocs_.push_back(a);
        allocs_.push_back(b);
        node_prev_q8_ = a;
        node_prev_hist_ = (int32_t*) b;
    }
    bool ok = cudaMemcpyAsync(node_prev_q8_, head_q8_, (size_t) T * xrow, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    if (ok && history_len_ > 0 && d_hist_ != nullptr)
        ok = cudaMemcpyAsync(node_prev_hist_, d_hist_, (size_t) T * (size_t) history_len_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(stream_) == cudaSuccess;
    node_prev_sp_ = sampling_;
    node_prev_hist_len_ = history_len_;
    node_prev_T_ = T;
    node_prev_ran_ = ok;
}

// (worker) The head's rows put back as they stood for that window: its exact logits and what its draws read.
bool Session::node_prev_restore() {
    if (!node_prev_ran_) return true;
    node_prev_ran_ = false;
    ToCard hc(*this, head_);
    core::OnDevice here(cs_[(size_t) head_].dev);
    const DevTensor* head = m_.tensor("output.weight");
    if (head == nullptr) return false;
    kernels::native_mmvq(head->type, head->ptr, node_prev_q8_, logits_, g_.n_embd, g_.n_vocab, node_prev_T_, stream_);
    head_screened_ = false;
    sampling_ = node_prev_sp_;
    history_len_ = node_prev_hist_len_;
    if (history_len_ > 0 && d_hist_ != nullptr &&
        cudaMemcpyAsync(d_hist_, node_prev_hist_, (size_t) node_prev_T_ * (size_t) history_len_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return false;
    return true;
}

// (worker) A request about the head's rows, its header read. False: the link is out of step. True with `err`: refused,
// the frame read whole. On success the answer has been sent.
bool Session::node_draw(platform::NodeLink& link, const NodeDraw& h, uint64_t bytes, std::string& err) {
    const size_t V = (size_t) g_.n_vocab, mask_b = ((V + 31u) / 32u) * sizeof(uint32_t), bias_b = V * sizeof(float);
    const size_t picks_b = h.op == kNodeDrawLogprobs && h.n > 0 && h.n <= kMaxWindow ? (size_t) h.n * sizeof(int32_t) : 0;
    const size_t want = sizeof h + (h.has_mask ? mask_b : 0) + (h.has_bias ? bias_b : 0) + picks_b;
    std::string le;
    if (bytes != want || (h.op == kNodeDrawLogprobs && picks_b == 0)) return false;
    node_draw_mask_.resize(h.has_mask ? mask_b / sizeof(uint32_t) : 0);
    node_draw_bias_.resize(h.has_bias ? V : 0);
    int32_t picks[kMaxWindow] = {};
    if ((h.has_mask && !link.recv_body(node_draw_mask_.data(), mask_b, le)) || (h.has_bias && !link.recv_body(node_draw_bias_.data(), bias_b, le)) ||
        (picks_b != 0 && !link.recv_body(picks, picks_b, le)))
        return false;
    const auto reply = [&](const NodeDrawReply& rep, const float* f) {
        const platform::LinkPart parts[2] = {{&rep, sizeof rep}, {f, (size_t) rep.floats * sizeof(float)}};
        if (link.send_parts(kNodeDrawReply, parts, 2, le)) return true;
        err = "node link: " + le;
        return false;
    };
    if (h.op == kNodeDrawBias) {
        const model::Result r = set_logit_bias(h.has_bias ? node_draw_bias_.data() : nullptr);
        if (!r.ok()) { err = r.message; return true; }
        return reply(NodeDrawReply{}, nullptr);
    }
    if (h.row < 0 || h.row >= kMaxWindow) { err = "deepseek41: a draw on a row this worker does not hold"; return true; }
    if (h.prev != 0 && !node_prev_restore()) { err = "deepseek41: the rows of the window before could not be put back"; return true; }
    if (h.op == kNodeDrawResample) {
        int32_t token = -1;
        const model::Result r = resample_row(h.row, h.has_mask ? node_draw_mask_.data() : nullptr, h.has_bias ? node_draw_bias_.data() : nullptr, token);
        if (!r.ok()) { err = r.message; return true; }
        return reply(NodeDrawReply{token, 0, 0}, nullptr);
    }
    if (h.op == kNodeDrawLogits) {
        node_draw_out_.resize(V);
        const model::Result r = copy_logits(h.row, node_draw_out_.data());
        if (!r.ok()) { err = r.message; return true; }
        return reply(NodeDrawReply{0, 0, (uint64_t) V}, node_draw_out_.data());
    }
    if (h.op == kNodeDrawLogprobs) {
        node_draw_out_.resize((size_t) h.n * kernels::kLogprobStride);
        const model::Result r = row_logprobs(h.row, h.n, picks, h.top, node_draw_out_.data());
        if (!r.ok()) { err = r.message; return true; }
        return reply(NodeDrawReply{0, 0, (uint64_t) node_draw_out_.size()}, node_draw_out_.data());
    }
    err = "deepseek41: a request about the head's rows this worker does not know";
    return true;
}

// (worker) A state request, its header read: this node's half of a save or of a restore. False: the link is out of
// step. True with `err`: refused, the frame read whole. On success the answer has been sent.
bool Session::node_state(platform::NodeLink& link, const NodeState& h, uint64_t bytes, std::string& err) {
    const size_t payload = (size_t) bytes - sizeof h;
    LayerOps* op = op_[(size_t) head_].get();
    const cudaStream_t st = stream_on(head_);
    core::OnDevice here(cs_[(size_t) head_].dev);
    std::string le;
    const auto reply = [&](const NodeStateReply& rep, const std::vector<platform::LinkPart>& more) {
        std::vector<platform::LinkPart> parts;
        parts.push_back({&rep, sizeof rep});
        parts.insert(parts.end(), more.begin(), more.end());
        if (link.send_parts(kNodeStateReply, parts.data(), parts.size(), le)) return true;
        err = "node link: " + le;
        return false;
    };
    const auto drain = [&](size_t n) {   // a refused request's payload leaves the link
        std::vector<uint8_t> sink(std::min<size_t>(n, 1u << 20));
        while (n > 0) {
            const size_t take = std::min(n, sink.size());
            if (!link.recv_body(sink.data(), take, le)) return false;
            n -= take;
        }
        return true;
    };
    if (h.op == kNodeTurnSave || h.op == kNodeTurnRestore) {
        std::vector<core::DeviceRegion> regions;
        op->turn_regions(regions);
        size_t total = 0;
        for (const core::DeviceRegion& r : regions) total += r.bytes;
        node_state_buf_.resize(total);
        if (h.op == kNodeTurnSave) {
            if (payload != 0) return false;
            sync_rewind(h.pos);
            if (cudaStreamSynchronize(st) != cudaSuccess) { err = "deepseek41: the worker's stream failed before a state save"; return true; }
            size_t at = 0;
            for (const core::DeviceRegion& r : regions) {
                if (basalt::core::device_copy(node_state_buf_.data() + at, r.dev, r.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "deepseek41: reading the worker's running state failed";
                    return true;
                }
                at += r.bytes;
            }
            return reply(NodeStateReply{0, 0, (uint64_t) total}, {{node_state_buf_.data(), total}});
        }
        if (payload != total) {
            if (!drain(payload)) return false;
            err = "deepseek41: a running state of another size than this worker's";
            return true;
        }
        if (total != 0 && !link.recv_body(node_state_buf_.data(), total, le)) return false;
        if (cudaStreamSynchronize(st) != cudaSuccess) { err = "deepseek41: the worker's stream failed before a state restore"; return true; }
        size_t at = 0;
        for (const core::DeviceRegion& r : regions) {
            if (basalt::core::device_copy(r.dev, node_state_buf_.data() + at, r.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "deepseek41: writing the worker's running state failed";
                return true;
            }
            at += r.bytes;
        }
        op->turn_restored();
        node_state_restored(h.pos);
        return reply(NodeStateReply{}, {});
    }
    if (h.op == kNodeCellsSave) {
        if (payload != 0) return false;
        std::vector<core::ConversationKv> kv;
        std::string e;
        if (!op->save_cache(st, h.pos, kv, e)) { err = e.empty() ? "deepseek41: the worker's caches could not be read" : e; return true; }
        std::vector<NodeCell> meta;
        meta.reserve(kv.size());
        std::vector<platform::LinkPart> parts;
        for (const core::ConversationKv& k : kv) node_cell_parts(k, meta, parts);
        return reply(NodeStateReply{(int32_t) kv.size(), 0, 0}, parts);
    }
    if (h.op == kNodeCellsRestore) {
        NodeStateReply pre{};
        if (payload < sizeof pre || !link.recv_body(&pre, sizeof pre, le) || pre.n < 0 || pre.n > g_.n_layers) return false;
        std::vector<core::ConversationKv> kv((size_t) pre.n);
        for (core::ConversationKv& k : kv)
            if (!node_cell_recv(link, k, le)) return false;
        std::string e;
        if (!ensure_positions(h.pos, e) || !op->restore_cache(st, kv, e)) {
            err = e.empty() ? "deepseek41: the worker's caches could not be written" : e;
            return true;
        }
        kv_valid_ = h.pos;
        node_state_restored(h.pos);
        return reply(NodeStateReply{}, {});
    }
    if (!drain(payload)) return false;
    err = "deepseek41: a state request this worker does not know";
    return true;
}

// (worker) The adapter of the master's conversation. False with `err`: this node did not load it.
bool Session::node_take_adapter(uint64_t id, std::string& err) {
    if (id != 0 && (m_.adapters() == nullptr || m_.adapters()->by_id(id) < 0)) {
        err = "deepseek41: this worker did not load the adapter of the master's request (--adapter names the same files on both nodes)";
        return false;
    }
    set_adapter(id);
    return true;
}

// (worker) After a restore: the session stands at `pos` of a sequence whose tokens only the master holds.
void Session::node_state_restored(int64_t pos) {
    whole_from_ = 0;
    hist_.resize((size_t) pos, 0);
    kv_valid_ = pos;
    feat_n_ = 0;
    staged_ = false;
    in_prompt_ = false;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    node_last_pick_ = -1;
    node_last_end_ = -1;
    node_last_full_ = false;
}

// (worker) A read the master opened: this node's side of it, through prefill_chunk as any read. False: the link is
// out of step (or gone) and closes; an error the master was told leaves it open.
bool Session::node_prompt(platform::NodeLink& link, const NodePrompt& h, std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    set_card(clo_);
    node_n_taps_ = std::clamp(h.n_taps, 0, kNodeTaps);
    std::copy_n(h.tap_layer, kNodeTaps, node_tap_);
    node_tap_rows_ = 0;
    std::string why;
    if (node_n_taps_ > 0 && node_pfeat_ == nullptr) {   // [tap][kDsparkWindow][n_embd] on this card, and its host copy
        core::OnDevice here(cs_[(size_t) head_].dev);
        void* d = nullptr;
        const size_t fb = (size_t) kNodeTaps * kDsparkWindow * n * sizeof(float);
        if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hpfeat_, fb, cudaHostAllocDefault) != cudaSuccess)
            why = "out of memory for the drafter's target rows";
        else
            node_pfeat_ = (float*) d;
    }
    if (why.empty()) (void) node_take_adapter(h.adapter, why);
    model::Result res{model::Status::Error, why};
    node_ready_sent_ = false;
    node_pbroken_ = false;
    if (why.empty()) {
        model::PrefillRequest r;
        r.n_tokens = h.n_tokens;
        r.pos = h.pos;
        r.rows_after = h.rows_after;
        r.total_tokens = h.total_tokens;
        r.more = h.more != 0;
        r.between = h.between != 0;
        node_plink_ = &link;
        res = prefill_chunk(r);
        node_plink_ = nullptr;
    }
    std::string le;
    if (node_pbroken_) {
        err = res.message;
        return false;
    }
    if (res.ok()) {
        if (link.send(kNodePromptDone, nullptr, 0, le)) return true;
        err = "node link: " + le;
        return false;
    }
    basalt::log::warn("basalt node", "worker: a prompt read failed: %s", res.message.c_str());
    // before the ready frame the error answers the read's request; after it a chunk's answer carried it already
    if (!node_ready_sent_ && !link.send(kNodeError, res.message.data(), res.message.size(), le)) {
        err = "node link: " + le;
        return false;
    }
    return true;
}

// The worker's end of a window, the frame's header read: the rest of it into this session's staging, then stage 1
// (the head card's part of the window's start, its layers, the head, the draws). `picks` gets the head's rows.
bool Session::node_stage1(platform::NodeLink& link, const NodeWin& h, uint64_t bytes, std::vector<int32_t>& picks, std::vector<float>& feats,
                 std::string& err) {
    const auto wr0 = std::chrono::steady_clock::now();
    const size_t n = (size_t) g_.n_embd, T = (size_t) h.T;
    const size_t want = sizeof h + T * sizeof(int32_t) + (h.has_sampling ? sizeof(kernels::SamplerParams) : 0) +
                        T * (size_t) h.hist_len * sizeof(int32_t) + T * kHcMult * n * sizeof(float) + T * kHcCoef * sizeof(float) +
                        (h.n_drawn > 0 ? sizeof(DrawnPack) : 0);
    if (h.T < 1 || h.T > kMaxWindow || h.T > m_.batch_rows() || h.hist_len < 0 || h.hist_len > kHistoryCap || bytes != want ||
        h.n_drawn < 0 || h.n_drawn > kDsparkBlock || (h.n_drawn > 0 && h.n_drawn >= h.T)) {
        err = "a window of another shape than this worker's";
        return false;   // (the caller closes the link: the stream is out of step)
    }
    node_tok_.resize(T);
    node_hist_.resize(T * (size_t) h.hist_len);
    rp_win_ = std::isfinite(h.rprior) && h.rprior <= 16.0f ? h.rprior : -1.0f;   // the master's prior for the window
    end_kept_read();
    kernels::SamplerParams sp{};
    std::string le;
    if (!link.recv_body(node_tok_.data(), T * sizeof(int32_t), le) || (h.has_sampling && !link.recv_body(&sp, sizeof sp, le)) ||
        (!node_hist_.empty() && !link.recv_body(node_hist_.data(), node_hist_.size() * sizeof(int32_t), le)) ||
        !link.recv_body(hand_x_, T * kHcMult * n * sizeof(float), le) || !link.recv_body(hand_coef_, T * kHcCoef * sizeof(float), le)) {
        err = "node link: " + le;
        return false;
    }
    last_drawn_.drawn = false;
    if (h.n_drawn > 0) {   // the master's drawn drafts stand as this session's drafter's: prepare_draw pairs them with the rows
        DrawnPack dp{};
        if (!link.recv_body(&dp, sizeof dp, le)) {
            err = "node link: " + le;
            return false;
        }
        if (node_drawn_rows_ == 0)
            basalt::log::info("basalt node", "worker: sampled windows keep the master's drawn drafts by their proposals");
        node_drawn_rows_ += (uint64_t) h.n_drawn;
        last_drawn_.n = h.n_drawn;
        last_drawn_.drawn = true;
        last_drawn_.pos = h.pos;
        last_drawn_.anchor = node_tok_[0];
        for (int i = 0; i < h.n_drawn; ++i) {
            last_drawn_.token[i] = dp.ids[i];
            std::memcpy(last_drawn_.q_ids[i], dp.q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(last_drawn_.q_p[i], dp.q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
        }
    }
    const auto wr1 = std::chrono::steady_clock::now();
    if (h.chain != 0 && (h.pos != node_last_end_ || node_tok_[0] != node_last_pick_ || !node_last_full_)) {
        // the second part of a window whose first draft the pick before it refused: none of its rows can be kept
        node_skipped_ = true;
        node_prev_ran_ = false;   // (the head still holds the rows of the window before)
        picks.assign((size_t) std::max(h.head, 0), -1);
        feats.clear();
        node_last_start_ms_ = 0;
        node_prof_[0] = std::chrono::duration<float, std::milli>(wr1 - wr0).count();
        node_prof_[1] = node_prof_[2] = 0;
        return true;
    }
    node_skipped_ = false;
    // a window run ahead takes the head's rows: the ones of the window before it are set aside for a draw on them
    if (h.chain != 0) node_prev_stash(node_last_T_);
    else node_prev_ran_ = false;
    node_last_pick_ = -1;
    node_last_end_ = -1;
    node_last_full_ = false;
    struct Tentative {   // a chained window of one row is held apart like a longer one's rows
        LayerOps* op;
        ~Tentative() { op->tentative(false); }
    } tentative{op_[(size_t) head_].get()};
    tentative.op->tentative(h.chain != 0);
    if (std::FILE* tf = node_trace_file()) {
        std::fflush(tf);   // the window before, whole
        std::fprintf(tf, "W %lld %d", (long long) h.pos, h.T);
        for (int32_t t : node_tok_) std::fprintf(tf, " %d", (int) t);
        std::fputc('\n', tf);
    }
    const DsparkDraft duo_drawn = last_drawn_;   // (BASALT_DUO_TRACE) the master's drawn drafts, before the draw takes them
    // the thinking block's end, for think_accept: a closing tag among a window's tokens ends it until a window says
    // otherwise (another pass, without the setting) or the conversation goes back before it
    if (!(h.has_sampling && sp.think_accept > 0.0f)) {
        typ_closed_ = false;
        typ_closed_pos_ = -1;
    } else {
        if (typ_closed_pos_ >= 0) {   // a tag stood at that position in a window: kept when the text went past it
            typ_closed_ = h.pos > typ_closed_pos_;
            if (!typ_closed_) typ_closed_pos_ = -1;
        }
        if (!typ_closed_ && sp.think_close_id >= 0)
            for (int t = 0; t < h.T; ++t)
                if (node_tok_[(size_t) t] == sp.think_close_id) {
                    typ_closed_pos_ = h.pos + t;
                    break;
                }
    }
    sp.drafts = nullptr;   // device rows of the master's: not carried
    sp.q_ids = nullptr;
    sp.q_p = nullptr;
    sp.q_n = 0;
    sp.n_drawn = 0;
    sp.logit_bias = nullptr;
    node_n_taps_ = std::clamp(h.n_taps, 0, kNodeTaps);
    std::copy_n(h.tap_layer, kNodeTaps, node_tap_);
    if (node_n_taps_ > 0 && node_dfeat_ == nullptr) {   // [tap][row][n_embd] on this card, and its host copy
        core::OnDevice here(cs_[(size_t) head_].dev);
        void* d = nullptr;
        const size_t fb = (size_t) kNodeTaps * (size_t) node_tap_cap() * n * sizeof(float);
        if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hfeat_, fb, cudaHostAllocDefault) != cudaSuccess) {
            err = "out of memory for the drafter's target rows";
            return true;
        }
        node_dfeat_ = (float*) d;
    }
    int32_t rows[kMaxWindow] = {}, next = 0;
    model::DecodeRequest r;
    r.tokens = node_tok_.data();
    r.n_tokens = h.T;
    r.pos = h.pos;
    r.row_tokens = h.want_rows ? rows : nullptr;
    r.next_token = !h.want_rows && h.head > 0 ? &next : nullptr;
    r.sampling = h.has_sampling ? &sp : nullptr;
    r.history = node_hist_.empty() ? nullptr : node_hist_.data();
    r.history_len = h.hist_len;
    r.drawn_drafts = h.n_drawn > 0;
    err_.clear();
    in_prompt_ = false;
    const auto ws0 = std::chrono::steady_clock::now();
    if (!node_take_adapter(h.adapter, err)) return true;
    // this card's part of a window's start (batch_prologue's, without card 0's rows): the history and the Engram reads
    if (!node_may_run(h.pos)) { err = kSkippedRows; return true; }
    if (h.pos > 0 && (int64_t) hist_.size() < h.pos) { err = "positions must be consecutive from 0 (the session keeps one sequence)"; return true; }
    if (h.pos == 0) whole_from_ = 0;
    if (!batch_reserve_stage1(r, err)) return true;   // (an error for the master, the link stays in step)
    fused_ = true;
    staged_ = false;
    hist_.resize((size_t) h.pos);
    hist_.insert(hist_.end(), node_tok_.begin(), node_tok_.end());
    kv_valid_ = std::min(kv_valid_, h.pos);
    if (!m_.pack().engram.layers.empty()) {
        engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, true);
        engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, false);
    }
    node_last_start_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - ws0).count();
    model::BatchWindow w;
    if (!w.build(&r, 1, batch_rows(), batch_context(), err)) return true;
    model::BatchSession* self = this;
    const int head = h.head;
    const cudaStream_t st1 = batch_stream_stage1();
    const model::BatchView v1{w, &self, &r, &head, 1, st1};
    const auto wl0 = std::chrono::steady_clock::now();
    if (!batch_forward_stage1(v1, err)) {
        cudaStreamSynchronize(st1);
        batch_end(std::nullopt);
        if (err.empty()) err = "deepseek41: stage 1 failed";
        return true;
    }
    const auto wl1 = std::chrono::steady_clock::now();
    batch_take(v1, 0);
    std::vector<float> duo_rows;   // (BASALT_DUO_TRACE) the head rows' logits, before the draw
    if (duo_trace_file() != nullptr && head > 0) {
        duo_rows.resize((size_t) head * (size_t) g_.n_vocab);
        cudaMemcpyAsync(duo_rows.data(), logits_, duo_rows.size() * sizeof(float), cudaMemcpyDeviceToHost, st1);
    }
    const int32_t* p = head > 0 ? batch_draw(v1, 0, err) : nullptr;
    if (node_n_taps_ > 0)   // the taps' rows, behind the window on its stream
        cudaMemcpyAsync(node_hfeat_, node_dfeat_, (size_t) node_n_taps_ * (size_t) node_tap_cap() * n * sizeof(float), cudaMemcpyDeviceToHost, st1);
    const cudaError_t synced = cudaStreamSynchronize(st1);
    if (!batch_end(synced) || synced != cudaSuccess || (head > 0 && p == nullptr)) {
        if (err.empty()) err = "deepseek41: the worker's window failed";
        return true;
    }
    kv_valid_ = h.pos + h.T;
    const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };
    node_prof_[0] = ms(wr0, wr1);
    node_prof_[1] = ms(wl0, wl1);
    node_prof_[2] = ms(wl1, std::chrono::steady_clock::now());
    if (typ_n_ > 0 && head == h.T) {   // (the trial) a draft the row did not draw is kept when the model gives it the chance asked
        ++typ_windows_;
        for (int t = 0; t < typ_n_; ++t) {
            ++typ_rows_;
            if (p[t] == node_tok_[(size_t) t + 1]) continue;
            // the closing tag is never kept by its chance: where the thinking ends is the model's own draw
            if (!(h_typ_p_[t] >= typ_p_) || (typical_ <= 0.0f && node_tok_[(size_t) t + 1] == sp.think_close_id)) break;
            h_next_[t] = node_tok_[(size_t) t + 1];
            ++typ_forced_;
            typ_nll_ += -std::log(std::max((double) h_typ_p_[t], 1e-9));
        }
        if (typ_windows_ % 250 == 0)
            basalt::log::info("basalt node", "typical: %llu windows, %llu draft rows looked at, %llu kept by the chance alone (their -log p summed: %.1f)",
                              (unsigned long long) typ_windows_, (unsigned long long) typ_rows_, (unsigned long long) typ_forced_, typ_nll_);
    }
    typ_n_ = 0;
    picks.assign(p, p + head);
    if (std::FILE* df = duo_trace_file(); df != nullptr && head > 0) {
        DuoWinRec wr{};
        wr.pos = h.pos;
        wr.T = h.T;
        wr.head = head;
        wr.n_drawn = duo_drawn.drawn && h.n_drawn > 0 ? std::min(duo_drawn.n, kDsparkBlock) : 0;
        wr.greedy = !h.has_sampling || sp.greedy ? 1 : 0;
        wr.top_k = sp.top_k;
        wr.chain = h.chain;
        wr.temperature = sp.temperature;
        wr.top_p = sp.top_p;
        wr.min_p = sp.min_p;
        wr.think_temperature = sp.think_temperature;
        wr.seed = sp.seed;
        wr.counter = sp.counter;
        std::fputc('T', df);
        std::fwrite(&wr, sizeof wr, 1, df);
        std::fwrite(node_tok_.data(), sizeof(int32_t), (size_t) h.T, df);
        std::fwrite(p, sizeof(int32_t), (size_t) head, df);
        if (wr.n_drawn > 0) {
            std::fwrite(duo_drawn.token, sizeof(int32_t), kDsparkBlock, df);
            std::fwrite(duo_drawn.q_ids, sizeof(int32_t), (size_t) kDsparkBlock * kDsparkQMax, df);
            std::fwrite(duo_drawn.q_p, sizeof(float), (size_t) kDsparkBlock * kDsparkQMax, df);
        }
        for (int i = 0; i < head; ++i) {
            DuoTop top;
            duo_top(duo_rows.data() + (size_t) i * (size_t) g_.n_vocab, g_.n_vocab, top);
            std::fwrite(&top, sizeof top, 1, df);
        }
        std::fflush(df);
    }
    if (head > 0) {
        node_last_pick_ = p[head - 1];
        node_last_end_ = h.pos + h.T;
        node_last_T_ = h.T;
        node_last_full_ = head == h.T;   // a chained window after this one runs only when every draft here was kept
        for (int i = 0; node_last_full_ && i + 1 < h.T; ++i) node_last_full_ = p[i] == node_tok_[(size_t) i + 1];
    }
    feats.clear();   // [tap][row][n_embd], the rows of this window only
    for (int k = 0; k < node_n_taps_; ++k)
        feats.insert(feats.end(), node_hfeat_ + (size_t) k * (size_t) node_tap_cap() * n, node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + T) * n);
    return true;
}

// (worker) One conversation's parts of a frame of several, into this session: its tokens, sampling, histories and the
// master's drawn drafts. False when the link broke.
bool Session::node_read_parts(platform::NodeLink& link, const NodeWin& h, std::string& le) {
    const size_t T = (size_t) h.T;
    node_tok_.resize(T);
    node_hist_.resize(T * (size_t) h.hist_len);
    node_sp_ = kernels::SamplerParams{};
    if (!link.recv_body(node_tok_.data(), T * sizeof(int32_t), le) || (h.has_sampling && !link.recv_body(&node_sp_, sizeof node_sp_, le)) ||
        (!node_hist_.empty() && !link.recv_body(node_hist_.data(), node_hist_.size() * sizeof(int32_t), le)))
        return false;
    node_sp_.drafts = nullptr;   // device rows of the master's: not carried
    node_sp_.q_ids = nullptr;
    node_sp_.q_p = nullptr;
    node_sp_.q_n = 0;
    node_sp_.n_drawn = 0;
    node_sp_.logit_bias = nullptr;
    last_drawn_.drawn = false;
    if (h.n_drawn > 0) {
        DrawnPack dp{};
        if (!link.recv_body(&dp, sizeof dp, le)) return false;
        last_drawn_.n = h.n_drawn;
        last_drawn_.drawn = true;
        last_drawn_.pos = h.pos;
        last_drawn_.anchor = node_tok_[0];
        for (int i = 0; i < h.n_drawn; ++i) {
            last_drawn_.token[i] = dp.ids[i];
            std::memcpy(last_drawn_.q_ids[i], dp.q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(last_drawn_.q_p[i], dp.q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
        }
    }
    return true;
}

// (worker) This conversation's side of a window's start, as node_stage1's for one: its request, the history, the Engram
// reads, the head card's staging. False with `err` when the window is refused.
bool Session::node_begin(const NodeWin& h, model::DecodeRequest& r, int32_t* next, std::string& err) {
    rp_win_ = std::isfinite(h.rprior) && h.rprior <= 16.0f ? h.rprior : -1.0f;   // the master's prior for the window
    end_kept_read();
    r = model::DecodeRequest{};
    r.tokens = node_tok_.data();
    r.n_tokens = h.T;
    r.pos = h.pos;
    r.row_tokens = h.want_rows ? node_rows_out_ : nullptr;
    r.next_token = !h.want_rows && h.head > 0 ? next : nullptr;
    r.sampling = h.has_sampling ? &node_sp_ : nullptr;
    r.history = node_hist_.empty() ? nullptr : node_hist_.data();
    r.history_len = h.hist_len;
    r.drawn_drafts = h.n_drawn > 0;
    err_.clear();
    in_prompt_ = false;
    node_skipped_ = false;
    node_last_pick_ = -1;
    node_last_end_ = -1;
    node_last_full_ = false;
    if (!node_take_adapter(h.adapter, err)) return false;
    if (!node_may_run(h.pos)) { err = kSkippedRows; return false; }
    if (h.pos > 0 && (int64_t) hist_.size() < h.pos) { err = "positions must be consecutive from 0 (the session keeps one sequence)"; return false; }
    if (h.pos == 0) whole_from_ = 0;
    if (!batch_reserve_stage1(r, err)) {
        if (err.empty()) err = "deepseek41: stage 1 could not start";
        return false;
    }
    fused_ = true;
    staged_ = false;
    hist_.resize((size_t) h.pos);
    hist_.insert(hist_.end(), node_tok_.begin(), node_tok_.end());
    kv_valid_ = std::min(kv_valid_, h.pos);
    if (!m_.pack().engram.layers.empty()) {
        engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, true);
        engram_issue(node_tok_.data(), h.T, h.pos, 0, 1, false);
    }
    return true;
}

// (worker) A frame of several conversations, its headers read: called on the first one's session, which leads the batch
// window as it does on one machine. `ss` are the conversations' sessions in the frame's order. False when the link is
// out of step; true with `err` set when the window is refused (the frame was read whole).
bool Session::node_stage1_batch(platform::NodeLink& link, const NodeBatch& hb, const std::vector<NodeWin>& hs, uint64_t bytes,
                       const std::vector<Session*>& ss, std::vector<int32_t>& picks, std::vector<float>& feats, std::string& err) {
    const auto wr0 = std::chrono::steady_clock::now();
    const size_t n = (size_t) g_.n_embd, N = hs.size();
    size_t want = sizeof hb + N * sizeof(NodeWin), rows = 0;
    bool shape = hb.rows >= 1 && hb.rows <= m_.batch_rows();
    for (const NodeWin& h : hs) {
        shape = shape && h.T >= 1 && h.T <= kMaxWindow && h.hist_len >= 0 && h.hist_len <= kHistoryCap && h.chain == 0 && h.head >= 0 &&
                h.head <= h.T && h.n_drawn >= 0 && h.n_drawn <= kDsparkBlock && (h.n_drawn == 0 || h.n_drawn < h.T);
        if (!shape) break;
        want += (size_t) h.T * sizeof(int32_t) + (h.has_sampling ? sizeof(kernels::SamplerParams) : 0) +
                (size_t) h.T * (size_t) h.hist_len * sizeof(int32_t) + (h.n_drawn > 0 ? sizeof(DrawnPack) : 0);
        rows += (size_t) h.T;
    }
    want += rows * kHcMult * n * sizeof(float) + rows * kHcCoef * sizeof(float);
    if (!shape || rows != (size_t) hb.rows || bytes != want) {
        err = "a window of several conversations of another shape than this worker's";
        return false;
    }
    std::string le;
    for (size_t i = 0; i < N; ++i)
        if (!ss[i]->node_read_parts(link, hs[i], le)) {
            err = "node link: " + le;
            return false;
        }
    if (!link.recv_body(hand_x_, rows * kHcMult * n * sizeof(float), le) || !link.recv_body(hand_coef_, rows * kHcCoef * sizeof(float), le)) {
        err = "node link: " + le;
        return false;
    }
    const auto wr1 = std::chrono::steady_clock::now();
    node_n_taps_ = std::clamp(hs[0].n_taps, 0, kNodeTaps);
    std::copy_n(hs[0].tap_layer, kNodeTaps, node_tap_);
    if (node_n_taps_ > 0 && node_dfeat_ == nullptr) {
        core::OnDevice here(cs_[(size_t) head_].dev);
        void* d = nullptr;
        const size_t fb = (size_t) kNodeTaps * (size_t) node_tap_cap() * n * sizeof(float);
        if (cudaMalloc(&d, fb) != cudaSuccess || cudaHostAlloc((void**) &node_hfeat_, fb, cudaHostAllocDefault) != cudaSuccess) {
            err = "out of memory for the drafter's target rows";
            return true;
        }
        node_dfeat_ = (float*) d;
    }
    const auto ws0 = std::chrono::steady_clock::now();
    std::vector<model::DecodeRequest> reqs(N);
    std::vector<int32_t> nexts(N, 0);
    std::vector<int> heads(N);
    std::vector<model::BatchSession*> bs(N);
    for (size_t i = 0; i < N; ++i) {
        if (!ss[i]->node_begin(hs[i], reqs[i], &nexts[i], err)) return true;
        heads[i] = hs[i].head;
        bs[i] = ss[i];
    }
    for (size_t i = 1; i < N; ++i)
        if (cudaStreamSynchronize(ss[i]->batch_stream_stage1()) != cudaSuccess) {
            err = "deepseek41: a conversation's stage-1 stream failed";
            return true;
        }
    node_last_start_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - ws0).count();
    model::BatchWindow w;
    if (!w.build(reqs.data(), (int) N, batch_rows(), batch_context(), err)) return true;
    const cudaStream_t st1 = batch_stream_stage1();
    const model::BatchView v1{w, bs.data(), reqs.data(), heads.data(), (int) N, st1};
    const auto wl0 = std::chrono::steady_clock::now();
    if (!batch_forward_stage1(v1, err)) {
        cudaStreamSynchronize(st1);
        batch_end(std::nullopt);
        if (err.empty()) err = "deepseek41: stage 1 failed";
        return true;
    }
    const auto wl1 = std::chrono::steady_clock::now();
    std::vector<const int32_t*> p(N, nullptr);
    for (size_t i = 0; i < N; ++i) {
        ss[i]->batch_take(v1, (int) i);
        if (heads[i] > 0 && (p[i] = ss[i]->batch_draw(v1, (int) i, err)) == nullptr) {
            cudaStreamSynchronize(st1);
            batch_end(std::nullopt);
            if (err.empty()) err = "deepseek41: the worker's draws failed";
            return true;
        }
    }
    if (node_n_taps_ > 0)
        cudaMemcpyAsync(node_hfeat_, node_dfeat_, (size_t) node_n_taps_ * (size_t) node_tap_cap() * n * sizeof(float), cudaMemcpyDeviceToHost, st1);
    const cudaError_t synced = cudaStreamSynchronize(st1);
    if (!batch_end(synced) || synced != cudaSuccess) {
        if (err.empty()) err = "deepseek41: the worker's window failed";
        return true;
    }
    const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };
    node_prof_[0] = ms(wr0, wr1);
    node_prof_[1] = ms(wl0, wl1);
    node_prof_[2] = ms(wl1, std::chrono::steady_clock::now());
    picks.clear();
    feats.clear();
    for (size_t i = 0; i < N; ++i) {
        ss[i]->kv_valid_ = hs[i].pos + hs[i].T;
        picks.insert(picks.end(), p[i], p[i] + heads[i]);
        if (heads[i] > 0) {
            ss[i]->node_last_pick_ = p[i][heads[i] - 1];
            ss[i]->node_last_end_ = hs[i].pos + hs[i].T;
        }
    }
    for (size_t i = 0; i < N; ++i) {   // each conversation's target rows, [tap][row][n_embd]
        const size_t r0 = (size_t) w.segs[i].row0, T = (size_t) hs[i].T;
        for (int k = 0; k < node_n_taps_; ++k)
            feats.insert(feats.end(), node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + r0) * n,
                         node_hfeat_ + ((size_t) k * (size_t) node_tap_cap() + r0 + T) * n);
    }
    return true;
}

// The worker's: the rows, and each of its layers' guessed ids ([layer][row][kPredK]) on its card and on the host.
bool Session::node_pred_open() {
    if (pred_ids_ != nullptr) return true;
    if (pred_mode_ == 0) return false;
    const size_t fb = (size_t) kMaxWindow * (size_t) g_.n_embd * sizeof(float);
    const size_t ib = (size_t) (g_.n_layers - xcut_) * kMaxWindow * kPredK * sizeof(int32_t);
    void *d = nullptr, *di = nullptr, *dw = nullptr, *dn = nullptr, *dl = nullptr;
    // (rows of its own for the norm and the logits: a window's workspaces are the window's)
    if (cudaMalloc(&d, fb) != cudaSuccess || cudaMalloc(&di, ib) != cudaSuccess || cudaMalloc(&dn, fb) != cudaSuccess ||
        cudaMalloc(&dl, (size_t) kMaxWindow * (size_t) g_.n_expert * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dw, (size_t) kMaxWindow * kPredK * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc((void**) &pred_hids_, ib, cudaHostAllocDefault) != cudaSuccess) {
        pred_mode_ = 0;
        return false;
    }
    pred_x_ = (float*) d;
    pred_ids_ = (int32_t*) di;
    pred_w_ = (float*) dw;
    pred_n_ = (float*) dn;
    pred_l_ = (float*) dl;
    return true;
}

// Each of this node's layers' routers over the T rows in pred_x_, as if the rows reached the layer unchanged: the
// experts it names are the guess (the tier stamps them and, with a budget, copies those the card lacks now).
bool Session::node_predict(int T, cudaStream_t st) {
    const int n = g_.n_embd, K = pred_k_ > 0 ? std::min(pred_k_, kPredK) : g_.n_used;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = n;
    ra.k = K;
    ra.weight_scale = g_.weight_scale;
    const size_t per = (size_t) kMaxWindow * kPredK;
    for (int il = xcut_; il < g_.n_layers; ++il) {
        rms_norm(pred_x_, wf(il, "ffn_norm.weight"), T, n, g_.rms_eps, pred_n_, st);
        route_tokens(m_, il, pred_n_, wf(il, "exp_probs_b.bias"), T, ra, pred_l_, pred_ids_ + (size_t) (il - xcut_) * per, pred_w_, st);
    }
    if (cudaMemcpyAsync(pred_hids_, pred_ids_, (size_t) (g_.n_layers - xcut_) * per * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        return false;
    ops_->predict_round();
    int left = pred_budget_;
    for (int il = xcut_; il < g_.n_layers; ++il)
        left -= ops_->predict_experts(il, pred_hids_ + (size_t) (il - xcut_) * per, T * K, left);
    ++node_guesses_;
    return true;
}

// (worker) An early frame of the master's: its rows at one of its first layers, read from the link.
bool Session::node_early(platform::NodeLink& link, const NodeEarly& h, uint64_t bytes, std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    if (h.T < 1 || h.T > kMaxWindow || bytes != sizeof h + (size_t) h.T * n * sizeof(float)) {
        err = "an early frame of another shape than this worker's";
        return false;
    }
    node_early_rows_.resize((size_t) h.T * n);
    if (!link.recv_body(node_early_rows_.data(), node_early_rows_.size() * sizeof(float), err)) return false;
    if (pred_mode_ != 2 || !node_pred_open()) return true;   // not asked for: read and dropped
    set_card(clo_);
    core::OnDevice here(cs_[(size_t) head_].dev);
    if (cudaMemcpyAsync(pred_x_, node_early_rows_.data(), node_early_rows_.size() * sizeof(float), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        !node_predict(h.T, stream_))
        err = "the worker's guess of its experts failed";
    return err.empty();
}

}  // namespace basalt::models::deepseek41
