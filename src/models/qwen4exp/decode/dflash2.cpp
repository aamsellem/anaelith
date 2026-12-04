// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    if (v == nullptr || !v->is_number()) { ok = false; return 0; }
    return (int) v->i64();
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// E4M3 (1 sign, 4 exponent with bias 7, 3 mantissa bits; subnormals; 448 the largest): the positive codes' values in
// code order, which is value order.
struct E4m3 {
    float v[127];
    E4m3() {
        for (int c = 0; c < 127; ++c) {
            const int e = c >> 3, m = c & 7;
            v[c] = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
        }
    }
    // the code nearest to a >= 0 (ties to the even code), saturating
    uint8_t nearest(float a) const {
        if (!(a > 0.0f)) return 0;
        if (a >= v[126]) return 126;
        int lo = 0, hi = 126;   // v[lo] <= a < v[hi]
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (v[mid] <= a) lo = mid; else hi = mid;
        }
        const float dl = a - v[lo], dh = v[hi] - a;
        return (uint8_t) (dl < dh ? lo : dh < dl ? hi : (lo & 1) ? hi : lo);
    }
};

// BF16 rows [rows][K] to E4M3 codes with scale amax / 448 per row
void rows_to_e4m3(const uint16_t* src, int64_t rows, int64_t K, uint8_t* codes, float* scales) {
    static const E4m3 tab;
    const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([=] {
            for (int64_t r = t; r < rows; r += nt) {
                const uint16_t* x = src + r * K;
                float amax = 0.0f;
                for (int64_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(x[k])));
                const float sc = amax > 0.0f ? amax / 448.0f : 1.0f, inv = 1.0f / sc;
                scales[r] = sc;
                uint8_t* c = codes + r * K;
                for (int64_t k = 0; k < K; ++k) {
                    const float f = bf16_to_f32(x[k]);
                    c[k] = (uint8_t) (tab.nearest(std::fabs(f) * inv) | (f < 0.0f ? 0x80 : 0));
                }
            }
        });
    for (auto& x : th) x.join();
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, Dflash2Config& c, std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    for (const Json& x : t->items) c.targets.push_back((int) x.i64());
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    for (int l : c.targets)
        if (l < 0 || l + 1 >= g.n_layers) { err = "dflash2: a target layer outside the model"; return false; }
    return true;
}

Dflash2Drafter::~Dflash2Drafter() {
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_x_) cudaFreeHost(h_x_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    return p;
}

bool Dflash2Drafter::f8_on() { return exp_flag("df2_f8", 1) != 0; }
int Dflash2Drafter::vocab_mode() { return (int) exp_flag("df2_vocab", 0); }

int64_t Dflash2Drafter::subset_rows(const FileRange& dv, int mode) {
    if (mode <= 0 || dv.empty() || !dv.exists()) return 0;
    const uint64_t bytes = dv.size();
    if (bytes < 4 || bytes % 4 != 0) return 0;
    if (mode == 1) return (int64_t) (bytes / 4);
    std::vector<int32_t> ids((size_t) (bytes / 4));
    std::string e;
    if (!read_range_at(dv, 0, ids.data(), bytes, e)) return 0;
    // the base rows: the leading ids up to the first descent
    for (size_t i = 1; i < ids.size(); ++i)
        if (ids[i] < ids[i - 1]) return (int64_t) i;
    return (int64_t) ids.size();
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes, const FileRange& draft_vocab) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) sessions * c.layers * 2 * cap * c.n_kv * c.head_dim * 2;
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * g.n_embd * (4 + 2);
    uint64_t weights = section_bytes;
    if (f8_on()) {   // the draft-path matrices leave as BF16 (k and v stay for the context) and come back as codes
        const uint64_t N = (uint64_t) g.n_embd, AQ = (uint64_t) c.n_head * c.head_dim, KV = (uint64_t) c.n_kv * c.head_dim;
        const uint64_t groups = N / (uint64_t) c.conv_group, ff = (uint64_t) c.ff;
        const uint64_t gone = (2 * AQ * N + 3 * ff * N + 8 * groups * N) * (uint64_t) c.layers;
        const uint64_t codes = gone + 2 * KV * N * (uint64_t) c.layers;
        if (weights > 2 * gone) weights = weights - 2 * gone + codes + (64ull << 10) * (uint64_t) c.layers;
    }
    const int64_t rows = subset_rows(draft_vocab, vocab_mode());
    uint64_t head = rows > 0 ? (uint64_t) (rows + kCtxRows) * ((uint64_t) g.n_embd / 32 * 34 + 4) : 0;
    if (rows <= 0 && kernels::q80_screen_supported((int) g.n_embd)) {   // rows of a Q8_0 head (the most a head of these bytes holds)
        const int64_t hr = (int64_t) (head_bytes / ((uint64_t) g.n_embd / 32 * 34));
        head = kernels::q80_screen_bytes((int) g.n_embd, hr) + kernels::q80_screen_topk_scratch_bytes(hr, c.block);
    }
    return weights + head + rings + taps + (64ull << 20);
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions, std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, c_, err)) return false;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    // the section's bytes, as they are, to the device
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    const bool f8 = f8_on();
    prof_ = exp_flag("df2_prof", 0) != 0;
    // the section whole on the device; with the draft-path matrices rounded to E4M3, only the tensors kept in BF16
    w_ = (uint8_t*) dev(f8 ? 16 : section.bytes, ok);
    if (!ok || (!f8 && cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "dflash2: the weights do not fit on the device";
        return false;
    }
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        const Json* t = tens->get(name);
        const Json* o = t ? t->get("offset") : nullptr;
        const Json* b = t ? t->get("bytes") : nullptr;
        if (o == nullptr || b == nullptr || b->u64() != (uint64_t) elems * 2 || o->u64() + b->u64() > section.bytes) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        off = o->u64();
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        if (!f8) return (const uint16_t*) (w_ + off);
        void* d = dev((size_t) elems * 2, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return (const uint16_t*) d;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    // a draft-path matrix [rows][K]: the section's BF16 rows, or their E4M3 rounding with a scale per row
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        if (!find(name, rows * K, off)) return m;
        if (!f8) { m.w = w_ + off; return m; }
        std::vector<uint8_t> codes((size_t) (rows * K));
        std::vector<float> sc((size_t) rows);
        rows_to_e4m3((const uint16_t*) (host.data() + off), rows, K, codes.data(), sc.data());
        uint8_t* dc = (uint8_t*) dev(codes.size(), ok);
        float* ds = (float*) dev(sc.size() * 4, ok);
        if (!ok || cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return m;
        }
        f8_bytes_ += codes.size() + sc.size() * 4;
        m.w = dc;
        m.rs = ds;
        m.f8 = true;
        return m;
    };
    const int groups = (int) (N / c_.conv_group);
    fc_ = bf("fc.weight", N * N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = bf("candidate_selector.hidden_projection.weight", (int64_t) c_.rank * N);
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
        succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        // the context's key and value projections stay BF16 (a commit takes more rows than an E4M3 product does)
        D.k = bf(p + "self_attn.k_proj.weight", KV * N);
        D.v = bf(p + "self_attn.v_proj.weight", KV * N);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
        if (!err.empty()) break;
        D.mq = mat(p + "self_attn.q_proj.weight", AQ, N);
        D.mk = mat(p + "self_attn.k_proj.weight", KV, N);
        D.mv = mat(p + "self_attn.v_proj.weight", KV, N);
        D.mo = mat(p + "self_attn.o_proj.weight", N, AQ);
        D.mgate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
        D.mup = mat(p + "mlp.up_proj.weight", c_.ff, N);
        D.mdown = mat(p + "mlp.down_proj.weight", N, c_.ff);
        D.mconv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        D.mconv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
    }
    if (f8 && err.empty())
        basalt::log::info("basalt dflash2", "draft-path weights in E4M3 with a scale per row (%.1f MiB, rounded at load)",
                          (double) f8_bytes_ / 1048576.0);
    if (!err.empty()) return false;
    host.clear();
    host.shrink_to_fit();
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.window + 64;
    rings_.assign((size_t) sessions, std::vector<Ring>((size_t) c_.layers));
    for (auto& rs : rings_)
        for (Ring& r : rs) {
            r.k = (uint16_t*) dev((size_t) cap_ * KV * 2, ok);
            r.v = (uint16_t*) dev((size_t) cap_ * KV * 2, ok);
        }
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) B * N * 4, ok);
    pos3_ = (int32_t*) dev((size_t) B * 3 * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) B * N * 4, ok);
    bh_ = (float*) dev((size_t) B * N * 4, ok);
    dyn_ = (float*) dev((size_t) B * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) B * AQ * 4, ok);
    qo_ = (float*) dev((size_t) B * AQ * 4, ok);
    ao_ = (float*) dev((size_t) B * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) B * N * 4, ok);
    g_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    h_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, B, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) B * c_.rank * 4, ok);
    hq_ = dev((size_t) B * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) B * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev(64 * 4, ok);
    picks_ = (int32_t*) dev(64 * 4, ok);
    ids_ = (int32_t*) dev(64 * 4, ok);
    conf_ = (float*) dev(64 * 4, ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, 64 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cudaMemset(picks_, 0, 64 * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T) {
        wg::Call cl;
        cl.fmt = wg::Format::Bf16;
        cl.K = K;
        cl.n = 0;
        for (int64_t r : rows) cl.m[cl.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(cl, p, t);
        const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
        need_p = std::max(need_p, p * gr);
        need_t = std::max(need_t, t * gr);
    };
    need(N * NT, {N}, R);
    need(N, {KV, KV}, R);
    need(N, {4LL * groups}, B);
    need(N, {AQ, KV, KV}, B);
    need(AQ, {N}, B);
    need(N, {c_.ff, c_.ff}, B);
    need(c_.ff, {N}, B);
    need(N, {c_.rank}, B);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) B, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) B * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || head->planes() || !kernels::native_mmvq_supported(head->type())) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    const int sub = vocab_mode();
    const uint64_t dv_bytes = sub > 0 && !draft_vocab_.empty() && draft_vocab_.exists() ? draft_vocab_.size() : 0;
    if (dv_bytes >= 4 && dv_bytes % 4 == 0) {
        std::vector<int32_t> ids((size_t) (dv_bytes / 4));
        if (!read_range_at(draft_vocab_, 0, ids.data(), dv_bytes, err)) return false;
        int64_t n_base = (int64_t) ids.size();
        for (size_t i = 1; i < ids.size(); ++i)
            if (ids[i] < ids[i - 1]) { n_base = (int64_t) i; break; }
        for (int32_t id : ids)
            if (id < 0 || id >= n_vocab) { err = "dflash2: the draft vocabulary holds an id outside the vocabulary"; return false; }
        n_sub_ = sub >= 2 ? n_base : (int64_t) ids.size();
        n_rows_ = n_sub_ + kCtxRows;
        rb_ = (int64_t) head->row_bytes();
        // the map row -> token: the subset, then the context rows (free ones repeat the first token)
        std::vector<int32_t> map((size_t) n_rows_, ids[0]);
        std::copy(ids.begin(), ids.begin() + n_sub_, map.begin());
        in_sub_.assign((size_t) n_vocab, 0);
        for (int64_t i = 0; i < n_sub_; ++i) in_sub_[(size_t) ids[(size_t) i]] = 1;
        x_ids_.assign((size_t) kCtxRows, -1);
        dvmap_ = (int32_t*) dev((size_t) n_rows_ * 4, ok);
        dhead_ = (uint8_t*) dev((size_t) (n_rows_ * rb_) + 4096, ok);
        if (!ok || cudaHostAlloc((void**) &h_x_, (size_t) kCtxRows * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaMemcpy(dvmap_, map.data(), (size_t) n_rows_ * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the draft head does not fit";
            return false;
        }
        kernels::gather_rows((const uint8_t*) head->weights(), rb_, dvmap_, n_rows_, dhead_, nullptr);
        cudaDeviceSynchronize();
        basalt::log::info("basalt dflash2", "draft head over %lld of %lld tokens and %d context rows (%.1f MiB)",
                          (long long) n_sub_, (long long) n_vocab, kCtxRows, (double) (n_rows_ * rb_) / 1048576.0);
    } else if (head->type() == kGgmlQ8_0 && kernels::q80_screen_supported((int) n_embd_)) {   // screened through a 2-bit copy
        screen_ = dev(kernels::q80_screen_bytes((int) n_embd_, n_vocab), ok);
        screen_scr_ = dev(kernels::q80_screen_topk_scratch_bytes(n_vocab, B), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's 2-bit copy"; return false; }
        kernels::q80_screen_pack(head->weights(), (int) n_embd_, n_vocab, screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: the head's 2-bit copy failed"; return false; }
        return true;
    }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = wg::Format::Bf16;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i) cl.m[i] = {(const uint8_t*) w[i], rows[i], nullptr, y[i], rows[i]};
    wg::gemm(cl, act, T, ws, s);
}

void Dflash2Drafter::gemm(const Mat* m, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
                          const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = m[0].f8 ? wg::Format::F8 : wg::Format::Bf16;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i) {
        cl.m[i] = {m[i].w, rows[i], nullptr, y[i], rows[i]};
        cl.m[i].row_scales = m[i].rs;
    }
    wg::gemm(cl, act, T, ws, s);
}

// --exp df2_prof=1: the time since the last mark goes to `stage`, the stream run to its end first
void Dflash2Drafter::prof_mark(int stage, cudaStream_t s) {
    if (!prof_) return;
    cudaStreamSynchronize(s);
    const auto now = std::chrono::steady_clock::now();
    if (stage >= 0) prof_ms_[stage] += std::chrono::duration<double, std::milli>(now - prof_t_).count();
    prof_t_ = now;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const uint16_t* w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const uint16_t* w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(w, r, y, 2, N, ln.act, n, ln.ws, s);
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(nullptr, ln.kb, ln.vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k,
                                 rg.v, pos, s, c_.head_dim, false, cap_);
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const uint16_t* w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, T, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const uint16_t* w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(w, r, y, 2, N, ln.act, T, ln.ws, s);
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) row0[i] * KV, ln.vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

void Dflash2Drafter::note_tokens(const int64_t* ids, int64_t n) {
    if (dhead_ == nullptr || n <= 0) return;
    std::lock_guard<std::mutex> lk(x_mu_);
    // the last kCtxRows tokens the rows lack (ctx_add takes them in once each)
    for (int64_t i = n - 1; i >= 0 && (int64_t) x_pend_.size() < kCtxRows; --i) {
        const int64_t t = ids[i];
        if (t >= 0 && t < n_vocab_ && !in_sub_[(size_t) t]) x_pend_.push_back((int32_t) t);
    }
}

// Tokens into context rows, the oldest rows first: the ids go to the map, the head's rows after them
void Dflash2Drafter::ctx_add(const int32_t* t, int64_t n, cudaStream_t s) {
    int64_t a = -1, cnt = 0;   // the run of ring slots written
    auto flush = [&] {
        if (cnt <= 0) return;
        cudaMemcpyAsync(dvmap_ + n_sub_ + a, h_x_ + a, (size_t) cnt * 4, cudaMemcpyHostToDevice, s);
        kernels::gather_rows((const uint8_t*) head_->weights(), rb_, dvmap_ + n_sub_ + a, cnt, dhead_ + (n_sub_ + a) * rb_, s);
        cnt = 0;
    };
    for (int64_t i = 0; i < n; ++i) {
        const int32_t id = t[i];
        if (id < 0 || id >= n_vocab_ || in_sub_[(size_t) id]) continue;
        const int64_t slot = x_next_ % kCtxRows;
        ++x_next_;
        ++x_added_;
        if (x_ids_[(size_t) slot] >= 0) in_sub_[(size_t) x_ids_[(size_t) slot]] = 0;
        x_ids_[(size_t) slot] = id;
        in_sub_[(size_t) id] = 1;
        h_x_[slot] = id;
        if (cnt > 0 && slot != a + cnt) flush();
        if (cnt == 0) a = slot;
        ++cnt;
    }
    flush();
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    cudaMemcpyAsync(tok_, h_meta_, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(pos3_, h_meta_ + 1, (size_t) B * 3 * 4, cudaMemcpyHostToDevice, s);
    if (dhead_ != nullptr) {   // the rows the subset lacks: the prompts noted since the last draft, and this window's pick
        std::vector<int32_t> pend;
        {
            std::lock_guard<std::mutex> lk(x_mu_);
            pend.swap(x_pend_);
        }
        if (!pend.empty() || (anchor >= 0 && anchor < n_vocab_ && !in_sub_[(size_t) anchor])) {
            std::lock_guard<std::mutex> lk(x_mu_);   // note_tokens reads in_sub_
            if (!pend.empty()) ctx_add(pend.data(), (int64_t) pend.size(), s);
            ctx_add(&anchor, 1, s);
        }
    }
    prof_mark(-1, s);
    native_embed()->gather_dev(tok_, B, x_, s);
    prof_mark(0, s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        // attention, between the convolution's two halves
        wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
        {
            const Mat w[1] = {D.mconv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_a, bh_, B, N, c_.conv_group, s, &segs);
        wg::pack(bh_, N, N, B, act_, s);
        prof_mark(1, s);
        {
            const Mat w[3] = {D.mq, D.mk, D.mv};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, B, lane_[0].ws, s);
        }
        prof_mark(2, s);
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3_, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, ao_, s, true);
        wg::pack(ao_, AQ, AQ, B, act_, s);
        prof_mark(3, s);
        {
            const Mat w[1] = {D.mo};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
        kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
        prof_mark(4, s);
        // the MLP, likewise
        wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
        {
            const Mat w[1] = {D.mconv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_f, bh_, B, N, c_.conv_group, s, &segs);
        wg::pack(bh_, N, N, B, act_, s);
        {
            const Mat w[2] = {D.mgate, D.mup};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, B, lane_[0].ws, s);
        }
        kernels::swiglu_scaled(g_, u_, nullptr, nullptr, h_, B, c_.ff, c_.ff, s);
        wg::pack(h_, c_.ff, c_.ff, B, act_, s);
        {
            const Mat w[1] = {D.mdown};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, act_, B, lane_[0].ws, s);
        }
        kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
        kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
        prof_mark(5, s);
    }
    // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
    if (dhead_ != nullptr) {   // the head over the draft vocabulary's rows: a candidate's row, then its token id
        kernels::native_mmvq(head_->type(), dhead_, hq_, logits_, (int) N, (int) n_rows_, D1, s);
        prof_mark(6, s);
        kernels::row_logprobs(logits_, D1, (int) n_rows_, picks_, c_.top_k, lp_, lp_scr_, s);
        kernels::row_logprobs_remap(lp_, D1, c_.top_k, dvmap_, s);
    } else if (screen_ != nullptr) {
        kernels::q80_screen_topk(screen_, head_->weights(), hq_, (int) N, n_vocab_, D1, c_.top_k, screen_scr_, lp_,
                                 kernels::kLogprobStride, s);
        prof_mark(6, s);
    } else {
        kernels::native_mmvq(head_->type(), head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, D1, s);
        prof_mark(6, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const uint16_t* w[1] = {sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s);
    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    prof_mark(7, s);
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    if (rounds % 256 == 0) {
        if (prof_) {
            const double n = (double) rounds;
            basalt::log::info("basalt dflash2", "draft stages, ms a draft over %lld: embed %.3f | conv+norm %.3f | qkv %.3f | attn %.3f | "
                              "out %.3f | mlp %.3f | head %.3f | pick %.3f | all %.3f",
                              (long long) rounds, prof_ms_[0] / n, prof_ms_[1] / n, prof_ms_[2] / n, prof_ms_[3] / n, prof_ms_[4] / n,
                              prof_ms_[5] / n, prof_ms_[6] / n, prof_ms_[7] / n, ms_draft / n);
        } else {
            basalt::log::info("basalt dflash2", "draft launch %.3f ms a draft over %lld, %lld context rows taken", ms_draft / (double) rounds,
                              (long long) rounds, (long long) x_added_);
        }
    }
    return true;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    cudaStreamSynchronize(s);
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

}  // namespace basalt::core
