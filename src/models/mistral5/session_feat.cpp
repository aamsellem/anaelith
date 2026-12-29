// src/models/mistral5/session_feat.cpp - BASALT_FEAT_DUMP (a two-node worker, or one machine): the rows a block drafter is trained on,
// written as a prompt is read. For every position of a read: its token, the token the model's draft head picks after it,
// and the features: the mixer input of the blocks BASALT_FEAT_BLOCKS names (this node's block indices, "0,14") and the
// final normed state. With BASALT_FEAT_PROJ (a file of n_feat matrices [dim][n_embd] BF16, a PCA fitted on a first
// dump) each feature is its projection, stored int8 with a scale a row; without it the features are whole, FP16.
//   record: 'FEA1', rows, pos0 (int64), n_feat, dim, dtype (0 FP16, 1 int8 + FP32 scale a row), tokens [rows] int32,
//           picks [rows] int32, then for each feature its rows (int8: the rows' scales first)
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
constexpr int kTopSlice = 256;   // rows of the draft head's logits at a time

uint16_t f16(float f) {   // round to nearest even; the features are far from the format's ends
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((man + 0x0fffu + ((man >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    const uint32_t h = sign | ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    return (uint16_t) (h + (rem > 0x1000u || (rem == 0x1000u && (h & 1u))));
}
}  // namespace

bool Session::feat_open(std::string& err) {
    const char* path = std::getenv("BASALT_FEAT_DUMP");
    if (path == nullptr || *path == '\0' || master()) return true;   // a worker's, or one machine's
    const int E = g_.n_embd;
    fd_.blocks.clear();
    if (const char* b = std::getenv("BASALT_FEAT_BLOCKS"); b != nullptr)
        for (const char* p = b; *p;) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            if (v < 0 || v >= (long) m_.blocks().size() || m_.blocks()[(size_t) v].b.kind == Kind::Mlp) {
                err = "BASALT_FEAT_BLOCKS: block " + std::to_string(v) + " is not a mixer block of this node";
                return false;
            }
            fd_.blocks.push_back((int) v);
            p = *end == ',' ? end + 1 : end;
        }
    fd_.n_feat = (int) fd_.blocks.size() + 1;
    fd_.dim = E;
    if (const char* pj = std::getenv("BASALT_FEAT_PROJ"); pj != nullptr && *pj) {
        FILE* f = std::fopen(pj, "rb");
        int32_t head[3] = {};   // n_feat, dim, n_embd
        if (!f || std::fread(head, 4, 3, f) != 3 || head[0] != fd_.n_feat || head[2] != E || head[1] < 16 || head[1] > E) {
            if (f) std::fclose(f);
            err = std::string("BASALT_FEAT_PROJ ") + pj + ": not the projections of these features";
            return false;
        }
        fd_.dim = head[1];
        const size_t n = (size_t) fd_.n_feat * fd_.dim * E;
        std::vector<uint16_t> w(n);
        bool ok = std::fread(w.data(), 2, n, f) == n;
        std::fclose(f);
        fd_.proj = ok ? (uint16_t*) alloc(n * 2, ok) : nullptr;
        if (!ok || cudaMemcpy(fd_.proj, w.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "BASALT_FEAT_PROJ: cannot load the projections";
            return false;
        }
    }
    fd_.cap = fd_.proj ? 8192 : 4096;
    bool ok = true;
    fd_.top = (float*) alloc((size_t) kTopSlice * m_.draft_head().rows * 4, ok);
    fd_.pick = (int32_t*) alloc((size_t) fd_.cap * 4, ok);
    void* h = nullptr;
    const size_t fb = (size_t) fd_.n_feat * fd_.cap * fd_.dim * 4;
    if (!ok || cudaHostAlloc(&h, fb + (size_t) fd_.cap * 4, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "BASALT_FEAT_DUMP: no room for the features' staging (" + std::to_string(fb >> 20) + " MiB page-locked)";
        return false;
    }
    pinned_.push_back(h);
    fd_.host = (float*) h;
    fd_.pick_h = (int32_t*) ((uint8_t*) h + fb);
    fd_.file = std::fopen(path, "ab");
    if (!fd_.file) {
        err = std::string("BASALT_FEAT_DUMP: cannot open ") + path;
        return false;
    }
    basalt::log::info("basalt mistral5", "feature dump: %d features of %d values a position (%s) to %s, reads of up to %d rows",
                      fd_.n_feat, fd_.dim, fd_.proj ? "projected, int8" : "whole, FP16", path, fd_.cap);
    return true;
}

// Feature `feat` of the rows [row0, row0 + rows) of the open read: x [rows][n_embd] on the card, projected when asked,
// to the staging. w.upd is free where this is called (after a stream step that took the pending write).
void Session::feat_capture(Work& w, int feat, const float* x, int row0, int rows) {
    if (!fd_.on || row0 < 0 || row0 + rows > fd_.rows) return;
    const int E = g_.n_embd;
    const float* src = x;
    if (fd_.proj) {
        bf16(w, fd_.proj + (size_t) feat * fd_.dim * E, fd_.dim, E, x, rows, w.upd, fd_.dim);
        src = w.upd;
    }
    cudaMemcpyAsync(fd_.host + ((size_t) feat * fd_.cap + row0) * fd_.dim, src, (size_t) rows * fd_.dim * 4, cudaMemcpyDeviceToHost, stream_);
}

// The final states hn of those rows: the last feature, and the draft head's pick after each row.
void Session::feat_final(Work& w, const float* hn, int row0, int rows) {
    if (!fd_.on || row0 < 0 || row0 + rows > fd_.rows) return;
    const int E = g_.n_embd;
    const Mx8& head = m_.draft_head();
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int r0 = 0; r0 < rows; r0 += kTopSlice) {
        const int n = std::min(kTopSlice, rows - r0);
        // a slice of at most kRows rows would take the window kernels, whose scratch is the window's: the prompt path's
        // products take any count once its buffers are open, the window kernels otherwise
        if (prompt_->began() && n <= prompt_->chunk_rows()) prompt_->mx8(head, hn + (size_t) r0 * E, n, fd_.top, stream_);
        else
            for (int i = 0; i < n; i += kRows) {
                const int k = std::min(kRows, n - i);
                bk::native_quantize_q8_1(hn + (size_t) (r0 + i) * E, w_.xq, E, k, stream_);
                if (head.bits != 8) bk::native_narrow_mmvq(head.bits, head.w, w_.xq, fd_.top + (size_t) i * head.rows, E, (int) head.rows, k, stream_);
                else bk::native_mxfp8_mmvq(head.w, w_.xq, fd_.top + (size_t) i * head.rows, E, (int) head.rows, k, stream_);
            }
        bk::sample_tokens(fd_.top, n, (int) head.rows, nullptr, 0, greedy, fd_.pick + row0 + r0, stream_);
    }
    cudaMemcpyAsync(fd_.pick_h + row0, fd_.pick + row0, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_);
    feat_capture(w, fd_.n_feat - 1, hn, row0, rows);
}

void Session::feat_begin(int64_t pos0, int rows) {
    fd_.on = fd_.file != nullptr && rows <= fd_.cap;
    fd_.pos0 = pos0;
    fd_.rows = rows;
    if (fd_.file && !fd_.on) ++fd_.skipped;
}

// The read ended with `done` of its rows in (the stream synced): its record.
void Session::feat_end(const int32_t* tokens, int done) {
    if (!fd_.on) return;
    fd_.on = false;
    if (done != fd_.rows || tokens == nullptr) return;   // a picture's rows, or a read cut short
    const int rows = fd_.rows, dim = fd_.dim;
    const int32_t head[2] = {0x31414546, rows};
    const int32_t tail[3] = {fd_.n_feat, dim, fd_.proj ? 1 : 0};
    std::fwrite(head, 4, 2, fd_.file);
    std::fwrite(&fd_.pos0, 8, 1, fd_.file);
    std::fwrite(tail, 4, 3, fd_.file);
    std::fwrite(tokens, 4, (size_t) rows, fd_.file);
    // the picks are rows of the draft head: their tokens through its map as it stands (a request's own tokens take rows)
    std::vector<int32_t> map((size_t) (m_.draft_map() ? m_.draft_head().rows : 0)), picks((size_t) rows);
    if (!map.empty() && cudaMemcpy(map.data(), m_.draft_map(), map.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    for (int r = 0; r < rows; ++r) {
        const int32_t p = fd_.pick_h[r];
        picks[(size_t) r] = map.empty() ? p : p >= 0 && (size_t) p < map.size() ? map[(size_t) p] : -1;
    }
    std::fwrite(picks.data(), 4, (size_t) rows, fd_.file);
    std::vector<uint8_t> out((size_t) rows * dim * 2);
    std::vector<float> scales((size_t) rows);
    for (int f = 0; f < fd_.n_feat; ++f) {
        const float* x = fd_.host + (size_t) f * fd_.cap * dim;
        if (fd_.proj) {
            auto* q = reinterpret_cast<int8_t*>(out.data());
            for (int r = 0; r < rows; ++r) {
                const float* xr = x + (size_t) r * dim;
                float mx = 0.f;
                for (int i = 0; i < dim; ++i) mx = std::max(mx, std::fabs(xr[i]));
                const float s = mx > 0.f ? mx / 127.f : 1.f;
                scales[(size_t) r] = s;
                for (int i = 0; i < dim; ++i) q[(size_t) r * dim + i] = (int8_t) std::lrintf(xr[i] / s);
            }
            std::fwrite(scales.data(), 4, (size_t) rows, fd_.file);
            std::fwrite(q, 1, (size_t) rows * dim, fd_.file);
        } else {
            auto* q = reinterpret_cast<uint16_t*>(out.data());
            for (size_t i = 0; i < (size_t) rows * dim; ++i) q[i] = f16(x[i]);
            std::fwrite(q, 2, (size_t) rows * dim, fd_.file);
        }
    }
    std::fflush(fd_.file);
    fd_.tokens += rows;
    if (++fd_.records % 200 == 0)
        basalt::log::info("basalt mistral5", "feature dump: %lld reads, %lld positions (%lld reads over %d rows left out)",
                          (long long) fd_.records, (long long) fd_.tokens, (long long) fd_.skipped, fd_.cap);
}

// ---- BASALT_WINDOW_PROF, BASALT_PROMPT_PROF: a window's or a prompt read's time by part

bool Session::window_prof() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_WINDOW_PROF");
        return e != nullptr && *e == '1';
    }();
    return on;
}

// Every 500 profiled windows: a window's time by part (launched direct and synced at each mark, so longer than a graph's).
void Session::window_prof_log() {
    if (++prof_windows_ % 500 != 0) return;
    const double n = 500.0;
    basalt::log::info("basalt mistral5", "window prof: %.2f rows a window: gdp in %.2f ms, recurrence %.2f, gate and out %.2f, attention %.2f, "
                      "mlp %.2f, experts %.2f, shared %.2f, head %.2f", (double) prof_rows_ / n, prof_ms_[0] / n, prof_ms_[6] / n,
                      prof_ms_[7] / n, prof_ms_[1] / n, prof_ms_[2] / n, prof_ms_[3] / n, prof_ms_[4] / n, prof_ms_[5] / n);
    prof_rows_ = 0;
    std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
}

void Session::prof_mark(int part) {
    if (!prof_ev_[0]) {
        cudaEventCreate(&prof_ev_[0]);
        cudaEventCreate(&prof_ev_[1]);
    }
    cudaEventRecord(prof_ev_[1], stream_);
    if (part >= 0) {
        cudaEventSynchronize(prof_ev_[1]);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, prof_ev_[0], prof_ev_[1]);
        prof_ms_[part] += ms;
    }
    std::swap(prof_ev_[0], prof_ev_[1]);
}

// BASALT_PROMPT_PROF: a read's time by part, synced at each mark.
void Session::prof_prompt_log(const char* who) {
    prof_prompt_ = false;
    if (prof_rows_ <= 0) return;
    const double* p = prof_ms_;
    basalt::log::info("basalt mistral5", "prompt prof%s: %lld rows: streams %.0f ms, gdp in %.0f, conv %.0f, recurrence %.0f, gate and out %.0f, "
                      "attention keys %.0f, selection %.0f, attention %.0f, mlp %.0f, experts %.0f, shared %.0f, router %.0f, copies %.0f", who, (long long) prof_rows_,
                      p[8], p[0], p[9], p[6], p[7], p[10], p[11], p[1], p[2], p[3], p[4], p[12], p[13]);
    prof_rows_ = 0;
    std::fill(std::begin(prof_ms_), std::end(prof_ms_), 0.0);
}

}  // namespace basalt::models::mistral5
