// src/models/ergo/model.cpp - see the header.
#include "models/ergo/model.hpp"

#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

namespace basalt::models::ergo {
namespace {

constexpr int64_t kRewind = 32;   // the rings' cells past the window (544 - 512), less one
constexpr int kDefaultCut = 25;

int64_t env_i64(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return v != nullptr && *v ? std::atoll(v) : fallback;
}

std::vector<std::vector<int>> read_order(const std::string& path) {
    std::vector<std::vector<int>> o;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        int l, e;
        if (!(ls >> l) || l < 0) continue;
        if ((int) o.size() <= l) o.resize((size_t) l + 1);
        while (ls >> e) o[(size_t) l].push_back(e);
    }
    return o;
}

bool greedy(const kernels::SamplerParams* s) {
    return s == nullptr || (s->temperature <= 0.f && s->think_temperature <= 0.f);
}

// A draw from a row's logits on the host: the penalties over the history, the temperature, top_k, min_p and top_p, then
// one uniform draw (seed, draw index).
int32_t draw_host(std::vector<float> l, const kernels::SamplerParams& s, const int32_t* hist, int hist_len, uint64_t draw) {
    const int n = (int) l.size();
    if (s.penalty_last_n != 0 && hist != nullptr && hist_len > 0 &&
        (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f)) {
        const int span = s.penalty_last_n < 0 ? hist_len : std::min(hist_len, s.penalty_last_n);
        std::vector<std::pair<int32_t, int>> counts;
        for (int i = hist_len - span; i < hist_len; ++i) {
            const int32_t t = hist[i];
            if (t < 0 || t >= n) continue;
            auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) { return c.first == t; });
            if (it == counts.end()) counts.push_back({t, 1});
            else ++it->second;
        }
        for (const auto& [t, c] : counts) {
            float& v = l[(size_t) t];
            v = v > 0 ? v / s.penalty_repeat : v * s.penalty_repeat;
            v -= (float) c * s.penalty_freq + s.penalty_present;
        }
    }
    const float temp = s.temperature > 0.f ? s.temperature : s.think_temperature;
    std::vector<int32_t> idx((size_t) n);
    std::iota(idx.begin(), idx.end(), 0);
    const int k = s.top_k <= 0 || s.top_k > n ? n : s.top_k;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return l[(size_t) a] > l[(size_t) b]; });
    idx.resize((size_t) k);
    std::vector<double> p((size_t) k);
    const double top = l[(size_t) idx[0]];
    for (int i = 0; i < k; ++i) p[(size_t) i] = std::exp((l[(size_t) idx[(size_t) i]] - top) / temp);
    int keep = k;
    if (s.min_p > 0.f)
        for (int i = 1; i < keep; ++i)
            if (p[(size_t) i] < s.min_p * p[0]) { keep = i; break; }
    if (s.top_p < 1.f) {
        double total = 0, cum = 0;
        for (int i = 0; i < keep; ++i) total += p[(size_t) i];
        for (int i = 0; i < keep; ++i) {
            cum += p[(size_t) i];
            if (cum >= s.top_p * total && i + 1 >= std::max(1, s.min_keep)) { keep = i + 1; break; }
        }
    }
    double total = 0;
    for (int i = 0; i < keep; ++i) total += p[(size_t) i];
    std::mt19937_64 rng(s.seed * 0x9E3779B97F4A7C15ull + draw + 1);
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    for (int i = 0; i < keep; ++i) {
        u -= p[(size_t) i];
        if (u <= 0) return idx[(size_t) i];
    }
    return idx[(size_t) keep - 1];
}

class Session final : public model::ModelSession {
public:
    Session(Forward* whole, NodeMaster* master) : whole_(whole), master_(master) {
        chunk_ = (int) std::max<int64_t>(1, env_i64("BASALT_ERGO_CHUNK", 128));
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens != 1) return {model::Status::Error, "ergo: a window of one row (no drafter)"};
        if (model::Result a = at(r.pos); !a.ok()) return a;
        close_prompt();
        const bool sampled = !greedy(r.sampling);
        const bool want = sampled || r.logits != nullptr || !bias_.empty();
        int32_t top = 0;
        std::string err;
        bool ok;
        if (master_ != nullptr) {
            ok = master_->step(r.tokens[0], r.pos, top, want ? &logits_ : nullptr, err);
        } else {
            ok = whole_->step(r.tokens[0], r.pos, x_, &logits_, err);
            if (ok) top = (int32_t) (std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        }
        if (!ok) return {model::Status::Error, err};
        next_ = r.pos + 1;
        have_logits_ = want || master_ == nullptr;
        if (r.sampling) last_sampling_ = *r.sampling;
        sampled_ = sampled;
        last_hist_ = r.history;
        last_hist_len_ = r.history_len;
        last_pos_ = r.pos;
        const int32_t pick = bias_.empty() && !sampled ? top : pick_row(bias_.empty() ? nullptr : bias_.data(), nullptr);
        if (r.next_token) *r.next_token = pick;
        if (r.row_tokens) r.row_tokens[0] = pick;
        if (r.logits) std::memcpy(r.logits, logits_.data(), logits_.size() * sizeof(float));
        return {};
    }

    // a request's logit bias (n_vocab floats; null clears it): the windows then fetch the logits and pick on the host
    model::Result set_logit_bias(const float* bias) override {
        if (bias == nullptr) {
            bias_.clear();
            return {};
        }
        bias_.resize((size_t) n_vocab_);
        if (cudaMemcpy(bias_.data(), bias, bias_.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            bias_.clear();
            return {model::Status::Error, "ergo: the logit bias could not be read"};
        }
        return {};
    }

    // the last window's row drawn again under a mask (bit 0 bans) and a bias (null: the session's), from its logits
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row != 0 || !have_logits_) return {model::Status::NotImplemented, "ergo: the last window kept no logits"};
        std::vector<float> b;
        if (bias != nullptr) {
            b.resize((size_t) n_vocab_);
            if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
                return {model::Status::Error, "ergo: the bias could not be read"};
        }
        token = pick_row(bias != nullptr ? b.data() : bias_.empty() ? nullptr : bias_.data(), allow_mask);
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_images > 0) return {model::Status::Error, "ergo: no pictures"};
        if (model::Result a = at(r.pos); !a.ok()) return a;
        std::string err;
        for (int off = 0; off < r.n_tokens; off += chunk_) {
            const int rows = std::min(chunk_, r.n_tokens - off);
            int32_t top = 0;
            prompt_open_ = true;
            const bool ok = master_ != nullptr ? master_->prefill(r.tokens + off, rows, r.pos + off, top, nullptr, err)
                                               : whole_->prefill(r.tokens + off, rows, r.pos + off, x_, nullptr, err);
            if (!ok) return {model::Status::Error, err};
            next_ = r.pos + off + rows;
            if (r.progress) r.progress(off + rows);
            if (r.stop && off + rows < r.n_tokens && r.stop()) break;
        }
        have_logits_ = false;
        if (!r.more) close_prompt();
        return {};
    }

    void end_prompt() override { close_prompt(); }

    model::Result copy_logits(int row, float* out) override {
        if (row != 0 || !have_logits_) return {model::Status::NotImplemented, "ergo: the last window kept no logits"};
        std::memcpy(out, logits_.data(), logits_.size() * sizeof(float));
        return {};
    }

    void set_vocab(int n) { n_vocab_ = n; }

private:
    // the last window's pick from its logits under a bias and a mask: greedy, or drawn as the window's request asked
    int32_t pick_row(const float* bias, const uint32_t* mask) const {
        std::vector<float> l = logits_;
        for (size_t i = 0; i < l.size(); ++i) {
            if (bias != nullptr) l[i] += bias[i];
            if (mask != nullptr && !((mask[i >> 5] >> (i & 31)) & 1u)) l[i] = -INFINITY;
        }
        if (sampled_)
            return draw_host(std::move(l), last_sampling_, last_hist_, last_hist_len_,
                             last_sampling_.counter + (uint64_t) last_pos_);
        return (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
    }
    // the caches go forward only: a read from 0, the next position, or a few back (the rings keep kRewind spare cells)
    model::Result at(int64_t pos) {
        if (pos == next_ || pos == 0 || (pos < next_ && next_ - pos <= kRewind)) return {};
        char msg[160];
        std::snprintf(msg, sizeof msg, "ergo: a read at position %lld after %lld: the window layers' rings do not go back "
                      "that far", (long long) pos, (long long) next_);
        return {model::Status::Error, msg};
    }
    void close_prompt() {
        if (!prompt_open_) return;
        (master_ != nullptr ? master_->forward() : *whole_).end_prompt();
        prompt_open_ = false;
    }

    Forward* whole_ = nullptr;
    NodeMaster* master_ = nullptr;
    int chunk_ = 128;
    int64_t next_ = 0;
    bool prompt_open_ = false;
    bool have_logits_ = false;
    bool sampled_ = false;
    int n_vocab_ = 0;
    kernels::SamplerParams last_sampling_;
    const int32_t* last_hist_ = nullptr;
    int last_hist_len_ = 0;
    int64_t last_pos_ = 0;
    std::vector<float> x_, logits_, bias_;
};

}  // namespace

Placement placement_from_env(int role) {
    Placement place;
    // the settings measured on two Olares Ones (cut 25): 13 GiB of experts on the master's card (14 leaves no room for a
    // prompt chunk at context 12288), 11 on the worker's
    const int64_t card = env_i64("BASALT_ERGO_CARD_MIB", role == 1 ? 13312 : role == 2 ? 11264 : -1);
    place.card_bytes = card < 0 ? -1 : card << 20;
    place.lock_bytes = std::max<int64_t>(0, env_i64("BASALT_ERGO_LOCK_MIB", 0)) << 20;
    place.spin_us = (int) env_i64("BASALT_ERGO_SPIN_US", 1000);
    place.threads = (int) env_i64("BASALT_ERGO_THREADS", 0);
    if (const char* o = std::getenv("BASALT_ERGO_ORDER"); o != nullptr && *o) place.order = read_order(o);
    return place;
}

model::Result ErgoModel::plan(const model::LoadRequest& req, core::LoadPlan&,
                              std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (req.paths.empty() || !open_pack(req.paths[0], pack_, err))
        return {model::Status::Error, err.empty() ? "ergo: no pack" : err};
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.max_expert();
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    const char* role = std::getenv("BASALT_NODE_ROLE");
    const std::string r = role != nullptr ? role : "";
    role_ = r == "master" ? 1 : r == "worker" ? 2 : 0;
    if (!r.empty() && role_ == 0) return {model::Status::Error, "ergo: BASALT_NODE_ROLE=" + r + ": master or worker"};
    cut_ = (int) env_i64("BASALT_NODE_CUT", kDefaultCut);
    if (role_ != 0 && (cut_ <= g.n_dense || cut_ >= g.n_layers))
        return {model::Status::Error, "ergo: the cut " + std::to_string(cut_) + " is not a routed block past the first"};
    context_ = req.max_context > 0 ? req.max_context : 8192;
    const Placement place = placement_from_env(role_);
    basalt::log::info("basalt ergo", "%s, context %lld, %lld MiB of experts on the card, %lld MiB locked, %zu blocks ordered",
                      role_ == 1 ? ("master of blocks 0-" + std::to_string(cut_ - 1)).c_str()
                      : role_ == 2 ? ("worker of blocks " + std::to_string(cut_) + "-" + std::to_string(g.n_layers - 1)).c_str()
                                   : "one card", (long long) context_, (long long) (place.card_bytes >> 20),
                      (long long) (place.lock_bytes >> 20), place.order.size());
    bool ok;
    if (role_ == 1) {
        const char* peer = std::getenv("BASALT_NODE_PEER");
        std::string host;
        int port = 0;
        if (!platform::parse_host_port(peer != nullptr && *peer ? peer : "10.0.0.1:28950", host, port))
            return {model::Status::Error, "ergo: BASALT_NODE_PEER is HOST:PORT, the worker's address"};
        master_ = std::make_unique<NodeMaster>();
        ok = master_->open(pack_, cut_, context_, place, host, port, err);
    } else if (role_ == 2) {
        worker_ = std::make_unique<NodeWorker>();
        ok = worker_->open(pack_, cut_, context_, place, err);
    } else {
        whole_ = std::make_unique<Forward>();
        ok = whole_->load(pack_, {}, context_, err, place);
    }
    if (!ok) return {model::Status::Error, err};
    Forward& f = role_ == 1 ? master_->forward() : role_ == 2 ? worker_->forward() : *whole_;
    basalt::log::info("basalt ergo", "%.2f GiB on the card (%lld experts), %lld experts on the CPU (%.2f GiB locked)",
                      f.device_bytes() / 1073741824.0, (long long) f.card_experts(), (long long) f.host_experts(),
                      f.locked_bytes() / 1073741824.0);
    return {};
}

model::Result ErgoModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    auto s = std::make_unique<Session>(whole_.get(), master_.get());
    s->set_vocab(pack_.geo.n_vocab);
    sessions.push_back(std::move(s));
    return {};
}

int ErgoModel::node_serve(std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (role_ != 2) return -1;
    const char* at = std::getenv("BASALT_NODE_LISTEN");
    std::string host, err;
    int port = 0;
    if (!platform::parse_host_port(at != nullptr && *at ? at : "0.0.0.0:28950", host, port)) {
        basalt::log::error("basalt node", "BASALT_NODE_LISTEN is ADDR:PORT");
        return 2;
    }
    std::unique_ptr<platform::NodeListener> listener = platform::NodeListener::open(host, port, err);
    if (!listener) {
        basalt::log::error("basalt node", "worker: %s", err.c_str());
        return 1;
    }
    std::printf("INFO node worker ready on %s:%d\n", host.c_str(), listener->port());
    std::fflush(stdout);
    for (;;) {   // one master after another: a master that goes away leaves the worker to the next one
        const int before = worker_->steps();
        if (!worker_->serve(*listener, err)) basalt::log::warn("basalt node", "worker: %s", err.c_str());
        basalt::log::info("basalt node", "worker: a master left after %d steps", worker_->steps() - before);
    }
}

}  // namespace basalt::models::ergo
