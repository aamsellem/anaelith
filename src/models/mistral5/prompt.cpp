// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include <cstdlib>
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    free_all();
    routed_close();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, pass_ev_[0], pass_ev_[1]})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
    if (mq_bounds_h_) cudaFreeHost(mq_bounds_h_);
    if (mq_rel_h_) cudaFreeHost(mq_rel_h_);
    delete static_cast<mmq::Context*>(mmq_);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (mmq_layers()) {   // a GGUF's expert types: their prompt products on MMQ, its tiles ready before the first read
        const Geometry& g = m_.geo();
        if (!mmq::built()) {
            err = "experts in a GGUF's types need the MMQ prompt path, which this build lacks";
            return false;
        }
        for (int l = 0; l < g.n_moe; ++l) {
            const bk::NativeExpertLayout& L = m_.expert_layout(l);
            if (exl3_layer(l) || L.up_type == kTypeMxfp4) continue;
            if (!mmq::fits(L.up_type, g.n_ff_exp) || !mmq::fits(L.d_type, g.n_latent)) {
                err = "MMQ has no tile for expert layer " + std::to_string(l) + "'s types";
                return false;
            }
            mmq::load(L.up_type, g.n_ff_exp, true);
            mmq::load(L.d_type, g.n_latent, true);
        }
        mmq_ = new mmq::Context();
        if (cudaHostAlloc((void**) &mq_bounds_h_, (size_t) (g.n_expert + 1) * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &mq_rel_h_, (size_t) 4 * (2 * g.n_expert + 2) * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the prompt's expert bounds";
            return false;
        }
    }
    if (routed_fits() && !m_.tier()->all_on_main()) {   // the link a routed read splits its experts by
        const double gbps = core::probe_h2d_gbps();
        if (gbps > 0 && cudaEventCreate(&pass_ev_[0]) == cudaSuccess && cudaEventCreate(&pass_ev_[1]) == cudaSuccess) {
            copy_ms_ = (double) m_.pack().experts[0].blob_bytes / (gbps * 1e6);
            choices_.open(m_.geo().n_moe, m_.geo().n_expert, m_.geo().n_used);
        } else {
            cudaGetLastError();
            basalt::log::warn("basalt mistral5", "prompt path: the link was not measured, short reads copy every off-card expert in");
        }
    }
    return open_bounce(err);
}

// The pack's kinds of expert layers beside MXFP4 (anaelith: Flash's EXL3 and GGUF types).
PromptPath::Kinds PromptPath::kinds(const Mistral5Model& m) {
    Kinds k;
    for (int l = 0; l < m.geo().n_moe; ++l) {
        const int t = m.expert_layout(l).up_type;
        if (bk::cpu::exl3_supported(t)) k.exl3 = true;
        else if (t != kTypeMxfp4) k.mmq = true;
    }
    k.wide = m.wide_bytes();
    return k;
}

// Placement budget before sharing buffers (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows, Kinds k) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    uint64_t sum = prompt_work_bytes(g, rows, context, false);
    sum += input_bytes(g, R, false);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    if (k.mmq) sum += (uint64_t) R * g.n_embd * 2;   // anaelith: the fp16 rows the MMQ products read
    if (k.exl3) sum += ex3_bytes(R, P, LT);
    sum += k.wide;
    if (k.mmq)
        sum += mmq::q8_bytes(P, LT) + (uint64_t) kMmqSlice * g.n_ff_exp * 4 + mmq::q8_bytes(kMmqSlice, g.n_ff_exp) + (uint64_t) P * 4 +
               (uint64_t) (2 * g.n_expert + 2) * 4 + 5 * 256;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context, Kinds k) {
    return buffer_bytes(g, context, kHomeChunk, k) + kMargin;
}

uint64_t PromptPath::ex3_bytes(int64_t rows, int64_t pairs, int64_t LT) {
    return mx::act_bytes(pairs, LT) + (uint64_t) rows * LT * 4 + 2 * 256;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows, kinds(m_)); }

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    // When both fit in the loan, put work at the deep end. The first layers have many
    // copies there and we can read them before work starts. On a smaller loan take staging first.
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool deep = stage_n_ > 0 && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), true);
    bool ok = true;
    if (stage_n_ > 0 && !deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_);
    if (ok && deep) staging_ = (uint8_t*) bufs_.take(bytes, ok);
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    // Keep the tier budget. Products run in order, so the router can borrow the routed
    // output. Once the experts have been combined, the latent, indexer and key products
    // can use the update if the normalized latent lives separately in xr. The products
    // writing the update use xa beyond the scan output (attention has finished reading xa).
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    if (ok && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
        input_bytes(g, R, true) <= 2 * half) {
        route_act_ = reinterpret_cast<uint16_t*>(w_->routed);
        act_ = reinterpret_cast<uint16_t*>(w_->upd);
        out_act_ = reinterpret_cast<uint16_t*>(w_->xa) + R * g.n_embd;
    } else {
        route_act_ = act_ = out_act_ = (uint16_t*) a(input_bytes(g, R, true));
    }
    // a routed read's experts run beside the mixer when the products' inputs are apart
    static const bool beside_on = [] { const char* v = std::getenv("BASALT_ROUTED_BESIDE"); return !v || *v != '0'; }();
    if (beside_on && routed_ && route_act_ != out_act_) ex_own_ = (float*) a((size_t) P * LT * 4);
    if (ex_own_) w_->ex_rows = ex_own_;
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (exl3_layers()) {
        x3_a_ = (uint8_t*) a(mx::act_bytes(P, LT));
        x3_l_ = (float*) a((size_t) R * LT * 4);
    }
    wide_ = m_.wide_bytes() > 0 ? (uint8_t*) a(m_.wide_bytes()) : nullptr;
    if (mmq_layers()) {
        mq_a_ = a(mmq::q8_bytes(P, LT));
        mq_h_ = (float*) a((size_t) kMmqSlice * g.n_ff_exp * 4);
        mq_h8_ = a(mmq::q8_bytes(kMmqSlice, g.n_ff_exp));
        mq_ident_ = (int32_t*) a((size_t) P * 4);
        mq_rel_ = (int32_t*) a((size_t) (2 * g.n_expert + 2) * 4);
        if (ok) {
            std::vector<int32_t> id((size_t) P);
            for (int64_t i = 0; i < P; ++i) id[(size_t) i] = (int32_t) i;
            ok = cudaMemcpy(mq_ident_, id.data(), (size_t) P * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return staging_ ? cudaMemsetAsync(staging_, 0, bytes, copy_) : cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    if (drive_) cudaStreamSynchronize(drive_);
    next_.clear(), next_at_.clear(), next_file_.clear();
    next_layer_ = -1;
    ring_close();
    ahead_.stop();
    from_pack_.clear();
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_ = nullptr;
    ex_own_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err, bool routed_only) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    if (!began_ && mmq_layers()) fit_ = kMmqChunk;   // MMQ experts: FP32 hidden rows, narrower chunks
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && !aged_ && !ring_cut() && rows_ >= want) {   // the open buffers serve both ways, but for a staging opened for a routed read alone
        // narrower chunks than the read: each takes a pass of its own (one chunk a pass) or a routed read of its own
        const bool routed = staging_ && !ring_ && (rows <= rows_ || pass_cap() == 1) && routed_pays(std::min(rows, rows_)) && routed_open(st);
        if (routed || (!small_ && !routed_only)) {
            if (routed_ && !routed) {   // the layers of the routed read before wrote their own entries: a pass reads its tables again
                cudaMemcpyAsync((void*) up_ptrs_, up_h_.data(), up_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync((void*) dn_ptrs_, dn_h_.data(), dn_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    err = "cannot write the prompt's expert tables";
                    return false;
                }
            }
            routed_ = routed;
            return true;
        }
    }
    if (began_ && !end(st, err)) return false;
    const auto t_open = std::chrono::steady_clock::now();
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends. MMQ
    // and EXL3 layers' chunks are narrow (kMmqChunk): the chunks of a pass share each layer's copies, so the tier lends the room
    // for a pass of the read's chunks too (up to 16, a node's piece)
    // (of the chunks the piece takes at the width it ends up with: a narrower chunk makes a pass of more of them)
    ring_ = ring_layers();   // (a chunk a pass, as wide as the card allows: each expert is copied in once for all its rows)
    bool shared_pass = !ring_ && (mmq_layers() || exl3_layers());
    // When the card is short, a smaller pass comes before a narrower chunk: a narrower chunk decodes and multiplies every
    // expert again, a smaller pass only copies the experts off the card once more.
    const auto mmq_pass = [&] { return shared_pass ? std::min({kMaxPass, 16, (std::max(rows, 1) + rows_ - 1) / rows_}) : 1; };
    int pass_k = mmq_pass();
    const auto pass_room = [&] { return pass_k > 1 ? (uint64_t) (pass_k - 1) * rows_ * pass_row_bytes(g) : 0; };
    const auto apart = [&] { return routed_ ? (uint64_t) rows_ * g.n_used * g.n_latent * 4 : 0; };   // the experts' rows of a routed read
    uint64_t own = work_bytes(rows_) + kMargin + pass_room();
    const auto savings = [&] {
        const uint64_t budget = prompt_work_bytes(g, rows_, m_.context(), false) + input_bytes(g, rows_, false);
        const uint64_t used = prompt_work_bytes(g, rows_, m_.context(), true) + input_bytes(g, rows_, true);
        return budget > used ? budget - used : 0;
    };
    const bool ring_pack = ring_;
    const auto way = [&](bool routed) {   // the room asked for: a ring's is what the buffers take as they are laid out
        routed_ = routed;
        ring_ = ring_pack && !routed;
        if (!ring_pack) return;
        shared_pass = routed, pass_k = 1;   // (neither has a pass of several chunks; a routed read asks for its need alone)
        own = work_bytes(rows_) + kMargin - (ring_ ? savings() : 0);
    };
    const int staged_layers = tier->peers().empty() ? 4 : 2;
    int most = most_off();
    off_host_.assign((size_t) NL * NE, nullptr);
    off_pin_.assign((size_t) NL * NE, 0);
    off_file_.assign((size_t) NL * NE, -1);
    way(most > 0 && rows <= rows_ && routed_pays(rows) && routed_open(st));
    if (routed_only && !routed_) return fallback();
    bool shrunk = false;
    // (MMQ and EXL3 layers size their pass in `own` above, pass_room, and take the short last piece as one of its chunks)
    // the full-width chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them) and the
    // stream of the short last piece when the read has one to ride (ride()): that piece is not one of the pass limit's chunks.
    // The piece's stream is sized in steps of kMinChunk like every other buffer, so a kernel that reads the padding of its last
    // tile stays inside it.
    int tail_rows = most > 0 && !routed_ && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = rows % rows_;
        return std::max(1, (rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = most > 0 && !shared_pass && !ring_ ? std::min(pass_limit(), (rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = most > 0 && !shared_pass && !ring_ ? ((uint64_t) (std::min(pass_limit(), whole()) - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + apart() + extra + 2 * (uint64_t) stage_of(most) * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += tier->lent_bytes();
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend()) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        if (std::getenv("BASALT_PROMPT_DEBUG"))
            basalt::log::info("basalt mistral5", "prompt path debug: round %d rows %d need %llu MiB avail %llu MiB most %d own %llu extra %llu lent %llu",
                              round, rows_, (unsigned long long) (need >> 20), (unsigned long long) (avail >> 20), most,
                              (unsigned long long) (own >> 20), (unsigned long long) (extra >> 20), (unsigned long long) (tier->lent_bytes() >> 20));
        // The launch margin stays outside the buffers. Keep displaced copies there too,
        // subject to the untouched range after the actual allocations.
        // anaelith: the staging is one allocation, so the loan has to hold it whole: a short prompt's loan (what the card
        // misses) can be smaller than the staging while the loan and the room beside it each miss part of it
        const uint64_t stage_b = 2 * (uint64_t) stage_of(most) * slot + 4096;
        // (MMQ and EXL3 packs size their loans with their passes, which already hold the staging: unchanged)
        // (a ring's buffers are large pieces: the loan holds all of them, what is free beside it stays the margin)
        const uint64_t beside = avail > tier->lent_bytes() ? avail - tier->lent_bytes() : 0;
        const uint64_t ask = ring_ ? need + (beside > kMargin ? beside - kMargin : 0) : shared_pass ? need : std::max(need, avail + stage_b);
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(ask, true, ring_ ? 0 : savings() + kMargin, ring_ ? 0 : staged_layers);
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (!lent && pass_k > 2) {   // a smaller pass first (MMQ and EXL3 layers)
            pass_k = std::max(2, pass_k / 2);
            own = work_bytes(rows_) + kMargin + pass_room();
            round = -1;
            continue;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && routed_) {   // no room even for this: the read takes the way of a longer one
            if (routed_only) return fallback();
            way(false);
            round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            pass_k = mmq_pass();
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin + pass_room() - (ring_ ? savings() : 0);
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && !ring_ && (rows_ < want || pass_k > 1 || rows > rows_)) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take. (MMQ and EXL3 layers asked for their pass's room above.)
        const uint64_t held = tier->free_floor() + own - pass_room() - (shared_pass ? 0 : savings()) + 2 * (uint64_t) most * slot +
                              (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    bufs_.base = tier->lent_data();
    // If sharing saves the entire loan, the allocations fit outside it. Protect even its last slot.
    const uint64_t loan = tier->lent_bytes();
    bool protect = loan && !ring_ && loan <= savings();
    bufs_.left = protect ? 0 : loan;
    small_ = routed_;   // neither its staging nor its tables hold what a pass needs
    stage_n_ = stage_of(most);
    cudaError_t status = alloc_all();
    if (status == cudaErrorMemoryAllocation && protect) {
        // anaelith: the sharing's savings cover the loan but the buffers did not fit beside it (a short prompt: its small
        // loan and the room left outside it are both under the buffers and the staging): take them from the loan instead
        cudaGetLastError();
        free_all();
        protect = false;
        bufs_.base = tier->lent_data();
        bufs_.left = loan;
        stage_n_ = stage_of(most);
        status = alloc_all();
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const uint64_t untouched = protect ? loan : bufs_.left;
    kept_loan_ = untouched;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    std::vector<core::AheadReads::Blob> filed;
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    ring_ = ring_ && staging_;
    if (ring_) {
        ring_n_ = 2 * stage_n_;
        ring_b_.resize((size_t) NL * ((NE + kEx3Batch - 1) / kEx3Batch));
    }
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        const int occupied = l < 2 ? 0 : (int) ram_[(size_t) l - 2].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                off_host_[(size_t) l * NE + e] = tier->host_blob(l, e);
                off_pin_[(size_t) l * NE + e] = tier->pinned_blob(l, e) != nullptr;
                off_file_[(size_t) l * NE + e] = off_host_[(size_t) l * NE + e] ? tier->file_offset(l, e) : -1;
                if (routed_) dev = staging_;   // no pair reads the entry before the layer that stages it writes it
            }
            if (!dev) {
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (const int64_t off = x.host ? tier->file_offset(l, e) : -1; off >= 0) {
                    x.file = (int) filed.size();
                    filed.push_back({(uint64_t) off, x.bytes});
                }
                if (ring_) {
                    x.k = (int) (ring_x_.size() % (size_t) ring_n_);
                    dev = staging_ + (size_t) x.k * slot;
                    ring_x_.push_back(x);
                    ++ring_b_[(size_t) l * ((NE + kEx3Batch - 1) / kEx3Batch) + e / kEx3Batch].n;
                    up[(size_t) l * NE + e] = dev;
                    dn[(size_t) l * NE + e] = dev + m_.expert_layout(l).down_off;
                    continue;
                }
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                // Layers 0 and 1 start at the front of each staging half. Store displaced
                // copies for layers 2 and 3 at the back, clear of the first layer in that half.
                const uint8_t* save = nullptr;
                if (l < staged_layers && x.host && tail > occupied) {
                    const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                    const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                    // The initial clear has already consumed any slot overlapping staging.
                    if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                }
                x.k = save && l >= 2 ? --tail : k++;
                uint8_t* to = staging_ + ((size_t) (l & 1) * stage_n_ + x.k) * slot;
                dev = to;
                if (save) {
                    if (cudaMemcpyAsync(to, save, x.bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) {
                        free_all();
                        err = "cannot stage a displaced expert";
                        return false;
                    }
                    x.ready = true;
                    ++ready;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + m_.expert_layout(l).down_off;   // its types' layout
        }
    }
    if (ready) {
        basalt::log::info("basalt mistral5", "prompt path: %d first-pass experts staged on the card", ready);
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            free_all();
            err = "cannot finish staging displaced experts";
            return false;
        }
    }
    static const bool ahead_on = [] { const char* v = std::getenv("BASALT_PROMPT_AHEAD"); return !v || *v != '0'; }();
    const size_t filed_n = filed.size();
    if (routed_ && std::any_of(off_file_.begin(), off_file_.end(), [](int64_t o) { return o >= 0; }) &&
        !ahead_.open(tier->file_fd(), m_.stage_slot()))   // (a layer's experts may be larger than the first one's)
        basalt::log::warn("basalt mistral5", "prompt path: the pack is not read around the file cache: its experts come through it");
    if (ahead_on && !filed.empty() && ahead_.start(tier->file_fd(), filed))
        basalt::log::info("basalt mistral5", "prompt path: %zu experts a pass read ahead from the pack", filed.size());
    if (reused)
        basalt::log::info("basalt mistral5", "prompt path: reading %d experts from the unused %llu MiB of the loan", reused,
                          (unsigned long long) (untouched >> 20));
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    if ((routed_ || ring_) && cudaStreamSynchronize(copy_) != cudaSuccess) {   // the staging is cleared on the copy stream, filled on `st`
        free_all();
        err = "cannot clear the prompt's staging";
        return false;
    }
    up_h_ = std::move(up), dn_h_ = std::move(dn);
    if (ring_) {
        ring_open();
        basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows, %zu experts off the card a pass (%zu in the pack's file) through a ring of %d, "
                          "open in %.0f ms", rows_, ring_x_.size(), filed_n, ring_n_,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open).count());
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = aged_ = false;
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    if (r_layers_)
        basalt::log::info("basalt mistral5", "prompt path: a routed read, %.0f experts a layer copied in, the pool computed %.0f of the %.0f pairs "
                          "off the card (%.3f ms a copy, %.3f ms a job, %.1f us a row until the choices are back), %.0f sent ahead, %.0f of them chosen, %.0f read from the pack (%.0f read ahead)",
                          (double) r_copies_ / r_layers_, (double) r_cpu_ / r_layers_, (double) r_off_ / r_layers_, copy_ms_, job_ms_,
                          card_rows_ > 0 ? 1e3 * card_ms_ / card_rows_ : 0., (double) r_ahead_ / r_layers_, (double) r_hit_ / r_layers_, (double) r_file_ / r_layers_, (double) r_file_ahead_ / r_layers_);
    r_layers_ = r_copies_ = r_cpu_ = r_off_ = r_ahead_ = r_hit_ = r_file_ = r_file_ahead_ = 0;
    routed_ = false;
    cudaStreamSynchronize(st);
    free_all();
    static const bool later = [] { const char* v = std::getenv("BASALT_REFILL"); return !v || *v != '0'; }();
    return restore_tier(st, err, later);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, bool later) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room, std::exchange(kept_loan_, 0), later)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l, int rows) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.file >= 0 && ahead_.running()) {
            from_pack_.push_back(&x);
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (const Staged* x : from_pack_) {   // after the RAM's: those cross while the drive's last ones land
        const uint8_t* from = ahead_.take((size_t) x->file);
        if (!from || cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x->k) * slot, from, x->bytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess ||
            !ahead_.release_after(copy_))
            throw std::runtime_error("mistral5 prompt: an expert could not be read from the pack");
    }
    from_pack_.clear();
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (ring_) return ring_start(st);   // the pass's first experts cross beside its first blocks
    first_pending_ = staging_ && m_.geo().n_moe > 0 && !routed_;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
    pass_rows_ = timed_rows_ = 0;
    if (pass_ev_[1]) cudaEventRecord(pass_ev_[0], st);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    void* planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::lora(const LoraPair& l, const void* planes, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    if (l.b == nullptr) return;
    mx8_planes(l.a, planes, rows, m_.lora_rows(), st);
    lora_add(m_.lora_rows(), (int) l.a.rows, l.b, l.parts, y, ld_y, rows, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st, bool add) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    if (add) lora(g.add_in, xa + rows * g.in.K, rows, proj, g.in.rows, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

// A matrix kept in fewer bits as the same weights in MXFP8, in the prompt's scratch until the next one; any other as it is.
Mx8 PromptPath::wide(const Mx8& m, cudaStream_t st) {
    if (m.bits == 8) return m;
    bk::native_narrow_widen(m.bits, m.w, wide_, false, (int) m.K, (int) m.rows, st);
    bk::pdl_state().plain = std::max(bk::pdl_state().plain, 1);   // the product may read its weights before it waits
    return {wide_, m.rows, m.K};
}
const uint16_t* PromptPath::wide(const Bf16& m, cudaStream_t st) {
    if (m.bits == 16) return m.w;
    bk::native_narrow_widen(m.bits, m.w, wide_, true, (int) m.K, (int) m.rows, st);
    bk::pdl_state().plain = std::max(bk::pdl_state().plain, 1);
    return reinterpret_cast<const uint16_t*>(wide_);
}

void PromptPath::mx8_planes(const Mx8& narrow, const void* planes, int rows, float* y, cudaStream_t st) {
    const Mx8 m = wide(narrow, st);
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& narrow_up, const Mx8& narrow_down, int rows, float* y, cudaStream_t st) {
    const Mx8 up = wide(narrow_up, st);
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const Mx8 down = wide(narrow_down, st);
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    uint16_t* in = beside() && y == w_->routed ? out_act_ : act_;   // the shared MLP's update is live by then, its input is not
    bk::f32_to_bf16_bulk(x, in, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, in, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        issue(0, rows);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x + n, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

// A layer of experts in a GGUF's types on MMQ: the pairs sorted by expert, each pair's latent row gathered as q8_1, then by
// slices of whole experts (kMmqSlice pairs at most, cut from the bounds read back): the up product into the slice's FP32
// hidden rows, the squared ReLU with the model's clamp, the rows as q8_1 for the down type, the down product to each
// pair's row of `out` (row r * k + slot). A pair's result is its own row against its expert's matrix whatever the slice.
void PromptPath::experts_mmq(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    const int64_t P = (int64_t) rows * g.n_used;
    const bk::NativeExpertLayout& L = m_.expert_layout(l);
    bk::moe_sort(ids, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    mmq::quantize(lat_f32_, eb_.tok, mq_a_, L.up_type, LT, LT, P, st);
    if (cudaMemcpyAsync(mq_bounds_h_, eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt experts: reading the bounds failed");
    // the slices, and each one's bounds from its first pair (the down product's rows are the slice's)
    struct Slice {
        int e0, e1, at;
        int64_t b0, rows, most;
    };
    std::vector<Slice> slices;
    int32_t* rel = mq_rel_h_ + (size_t) (mq_n_++ % 4) * (2 * NE + 2);
    int at = 0;
    for (int e0 = 0; e0 < NE;) {
        int e1 = e0 + 1;
        while (e1 < NE && mq_bounds_h_[e1 + 1] - mq_bounds_h_[e0] <= kMmqSlice) ++e1;
        Slice sl{e0, e1, at, mq_bounds_h_[e0], mq_bounds_h_[e1] - mq_bounds_h_[e0], 0};
        for (int e = e0; e <= e1; ++e) rel[at++] = mq_bounds_h_[e] - mq_bounds_h_[e0];
        for (int e = e0; e < e1; ++e) sl.most = std::max<int64_t>(sl.most, mq_bounds_h_[e + 1] - mq_bounds_h_[e]);
        if (sl.rows > kMmqSlice) throw std::runtime_error("mistral5 prompt experts: an expert with more pairs than a slice holds");
        if (sl.rows > 0) slices.push_back(sl);
        e0 = e1;
    }
    cudaMemcpyAsync(mq_rel_, rel, (size_t) at * 4, cudaMemcpyHostToDevice, st);
    mmq::Context& ctx = *static_cast<mmq::Context*>(mmq_);
    for (const Slice& sl : slices) {
        mmq::Product up;
        up.type = L.up_type;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = sl.e1 - sl.e0;
        up.w_ptrs = up_ptrs_ + (size_t) l * NE + sl.e0;
        up.xq = mq_a_;
        up.bounds = eb_.bounds + sl.e0;          // the pairs' rows of mq_a_
        up.ids = mq_ident_;                      // pair p's hidden row: p - b0
        up.total_rows = P;
        up.max_rows = sl.most;
        up.dst = mq_h_ - (ptrdiff_t) sl.b0 * F;
        up.ld_dst = F;
        ctx.run(up, st);
        relu2(mq_h_, mq_h_, sl.rows * F, g.clamp, st);
        mmq::quantize(mq_h_, nullptr, mq_h8_, L.d_type, F, F, sl.rows, st);
        mmq::Product dn;
        dn.type = L.d_type;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.n = up.n;
        dn.w_ptrs = dn_ptrs_ + (size_t) l * NE + sl.e0;
        dn.xq = mq_h8_;
        dn.bounds = mq_rel_ + sl.at;
        dn.ids = eb_.dst + sl.b0;
        dn.total_rows = sl.rows;
        dn.max_rows = sl.most;
        dn.dst = out;
        dn.ld_dst = LT;
        ctx.run(dn, st);
    }
}

bool PromptPath::exl3_layer(int l) const { return bk::cpu::exl3_supported(m_.expert_layout(l).up_type); }
bool PromptPath::mmq_layers() const {
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (!exl3_layer(l) && m_.expert_layout(l).up_type != kTypeMxfp4) return true;
    return false;
}
bool PromptPath::exl3_layers() const {
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (exl3_layer(l)) return true;
    return false;
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent;
    if (exl3_layer(l)) exl3_rows(lat, rows, st);
    else mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    if (mark) mark(12);
    lat_f32_ = lat;   // anaelith: MMQ layers read the float rows they gather
    if (staging_ && routed_) {
        ask(lat, ids, rows, st);
        return experts_routed(l, rows, out, st);
    }
    if (ring_) return experts_exl3(l, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    if (mark) mark(13);
    // anaelith: MMQ layers wait on the host while they run (bounds and tables read back), so the next layer's copies go
    // out before them, into the other half of the staging, or they would start only once this layer is done
    const bool host_paced = !exl3_layer(l) && m_.expert_layout(l).up_type != kTypeMxfp4;
    if (staging_ && !hold_ && host_paced && l + 1 < g.n_moe) issue(l + 1, rows);
    const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
    if (exl3_layer(l))
        experts_exl3(l, ids, rows, out, st);
    else if (m_.expert_layout(l).up_type != kTypeMxfp4)
        experts_mmq(l, ids, rows, out, st);
    else
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_ev_[1]) {
        cudaEventRecord(pass_ev_[1], st);
        timed_rows_ = pass_rows_;
    }
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l & 1], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (!host_paced && l + 1 < g.n_moe) issue(l + 1, rows);
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
