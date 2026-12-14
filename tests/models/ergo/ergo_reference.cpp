// tests/models/ergo/ergo_reference.cpp - see the header.
#include "ergo_reference.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ergo_ref {
namespace {

using basalt::MetaType;
using basalt::MetaValue;
using basalt::core::Json;

Json to_json(const MetaValue& v) {
    Json j;
    switch (v.type) {
    case MetaType::STRING:
        j.type = Json::Type::String;
        j.s = v.s;
        break;
    case MetaType::BOOL:
        j.type = Json::Type::Bool;
        j.b = v.u != 0;
        break;
    case MetaType::F32:
    case MetaType::F64:
        j.type = Json::Type::Float;
        j.f = v.f;
        break;
    case MetaType::ARRAY:
        j.type = Json::Type::Array;
        j.count = v.count;
        for (size_t i = 0; i < v.items.size() && i < Json::kJsonArrayKeep; ++i) j.items.push_back(to_json(v.items[i]));
        break;
    default: {
        j.type = Json::Type::Int;
        const double d = v.num();
        j.neg = d < 0;
        j.u = (uint64_t) std::fabs(d);
    }
    }
    return j;
}

double rms_scale(const std::vector<double>& x, size_t from, size_t n, double eps) {
    double s = 0;
    for (size_t i = from; i < from + n; ++i) s += x[i] * x[i];
    return 1.0 / std::sqrt(s / (double) n + eps);
}

}  // namespace

bool geometry_of(const basalt::GgufFile& f, Geometry& g, std::string& err) {
    Json kv;
    kv.type = Json::Type::Object;
    for (const auto& [k, v] : f.metadata()) kv.members.emplace(k, to_json(v));
    return basalt::models::ergo::read_geometry(kv, g, err);
}

Reference::Reference(const basalt::GgufFile& f, const Geometry& g, int layers, const basalt::models::ergo::Pack* pack)
    : f_(f), pack_(pack), g_(g), layers_(layers > 0 ? layers : g.n_layers) {
    k_.resize((size_t) g.n_layers);
    v_.resize((size_t) g.n_layers);
    picked_.resize((size_t) g.n_layers);
    weight_.resize((size_t) g.n_layers);
}

const std::vector<float>& Reference::w(const std::string& name) {
    auto it = cache_.find(name);
    if (it != cache_.end()) return it->second;
    const basalt::TensorInfo* t = f_.find(name);
    if (!t) throw std::runtime_error("ergo reference: no tensor " + name);
    std::vector<float> out(t->elements());
    const auto* tr = ggml_get_type_traits((ggml_type) t->type);
    const uint8_t* src = f_.tensor_data(*t);
    if (t->type == 0) {
        std::memcpy(out.data(), src, out.size() * 4);
    } else if (t->type == 30) {   // BF16: the high half of an FP32 (the extracted ggml has no BF16 row dequantizer)
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t h;
            std::memcpy(&h, src + 2 * i, 2);
            const uint32_t b = (uint32_t) h << 16;
            std::memcpy(&out[i], &b, 4);
        }
    } else if (tr == nullptr || tr->to_float == nullptr) {
        throw std::runtime_error("ergo reference: no dequantizer for " + name);
    } else {
        tr->to_float(src, out.data(), (int64_t) out.size());
    }
    return cache_.emplace(name, std::move(out)).first->second;
}

std::vector<float> Reference::rows(const basalt::TensorInfo& t, int64_t row0, int64_t n_rows) {
    const int64_t n = (int64_t) t.shape[0];
    const size_t rb = ggml_row_size((ggml_type) t.type, n);
    std::vector<float> out((size_t) (n * n_rows));
    ggml_get_type_traits((ggml_type) t.type)->to_float(f_.tensor_data(t) + (size_t) row0 * rb, out.data(), n * n_rows);
    return out;
}

std::vector<double> Reference::matvec(const std::string& name, const std::vector<double>& x, int64_t from, int64_t rows) {
    const std::vector<float>& m = w(name);
    const int64_t n = (int64_t) x.size();
    if (rows < 0) rows = (int64_t) m.size() / n - from;
    std::vector<double> y((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = m.data() + (size_t) (from + r) * (size_t) n;
        double s = 0;
        for (int64_t c = 0; c < n; ++c) s += (double) row[c] * x[(size_t) c];
        y[(size_t) r] = s;
    }
    return y;
}

std::vector<double> Reference::norm(const std::vector<double>& x, const std::string& weight, int64_t row) {
    const std::vector<float>& wt = w(weight);
    const double s = rms_scale(x, 0, x.size(), g_.rms_eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s * (double) wt[(size_t) row * x.size() + i];
    return y;
}

std::vector<double> Reference::ffn_relu2(const std::string& up, const std::string& down, const std::vector<double>& x) {
    std::vector<double> h = matvec(up, x);
    for (double& v : h) v = v > 0 ? v * v : 0;
    return matvec(down, h);
}

std::vector<double> Reference::expert(const std::string& prefix, int e, const std::vector<double>& x) {
    const int64_t ff = g_.n_ff_exp, n = g_.n_embd;
    if (pack_) {   // the pack's blob [up rows | down rows], dequantized for this call only
        const int l = std::stoi(prefix.substr(4));
        const basalt::models::ergo::ExpertLayer& E = pack_->experts[(size_t) l];
        std::vector<uint8_t> blob(E.blob_bytes);
        FILE* fp = std::fopen(pack_->file.path().c_str(), "rb");
        if (!fp || std::fseek(fp, (long) (pack_->experts_range.offset + E.offset + (uint64_t) e * E.blob_bytes), SEEK_SET) ||
            std::fread(blob.data(), 1, blob.size(), fp) != blob.size())
            throw std::runtime_error("ergo reference: reading an expert failed");
        std::fclose(fp);
        const size_t up_bytes = ggml_row_size((ggml_type) E.up_type, n) * (size_t) ff;
        std::vector<float> up((size_t) (ff * n)), down((size_t) (n * ff));
        ggml_get_type_traits((ggml_type) E.up_type)->to_float(blob.data(), up.data(), ff * n);
        ggml_get_type_traits((ggml_type) E.d_type)->to_float(blob.data() + up_bytes, down.data(), n * ff);
        std::vector<double> h((size_t) ff), y((size_t) n);
        for (int64_t r = 0; r < ff; ++r) {
            double u = 0;
            for (int64_t c = 0; c < n; ++c) u += (double) up[(size_t) (r * n + c)] * x[(size_t) c];
            h[(size_t) r] = u > 0 ? u * u : 0;
        }
        for (int64_t r = 0; r < n; ++r) {
            double v = 0;
            for (int64_t c = 0; c < ff; ++c) v += (double) down[(size_t) (r * ff + c)] * h[(size_t) c];
            y[(size_t) r] = v;
        }
        return y;
    }
    std::vector<double> h = matvec(prefix + "ffn_up_exps.weight", x, (int64_t) e * ff, ff);
    for (double& v : h) v = v > 0 ? v * v : 0;
    return matvec(prefix + "ffn_down_exps.weight", h, (int64_t) e * n, n);
}

std::vector<double> Reference::step(int32_t token, std::vector<double>* logits) {
    const int n = g_.n_embd, hd = g_.head_dim, nh = g_.n_head, nkv = g_.n_kv;
    const std::vector<float> emb = rows(*f_.find("token_embd.weight"), token, 1);
    std::vector<double> x((size_t) n);
    for (int i = 0; i < n; ++i) x[(size_t) i] = emb[(size_t) i];
    const int64_t pos = pos_++;
    for (int l = 0; l < layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // attention
        const std::vector<double> a = norm(x, p + "attn_norm.weight");
        std::vector<double> qkv = matvec(p + "attn_qkv.weight", a);
        const std::vector<float>& qn = w(p + "attn_q_norm.weight");
        const std::vector<float>& kn = w(p + "attn_k_norm.weight");
        for (int h = 0; h < nh + nkv; ++h) {
            const size_t o = (size_t) h * hd;
            const double s = rms_scale(qkv, o, (size_t) hd, g_.rms_eps);
            const std::vector<float>& nw = h < nh ? qn : kn;
            for (int i = 0; i < hd; ++i) qkv[o + i] *= s * nw[(size_t) i];
            if (g_.swa[(size_t) l]) {   // rotary positions on window layers only, adjacent pairs
                for (int i = 0; i < hd / 2; ++i) {
                    const double th = (double) pos * std::pow((double) g_.rope_base, -2.0 * i / hd);
                    const double x0 = qkv[o + 2 * i], x1 = qkv[o + 2 * i + 1];
                    qkv[o + 2 * i] = x0 * std::cos(th) - x1 * std::sin(th);
                    qkv[o + 2 * i + 1] = x0 * std::sin(th) + x1 * std::cos(th);
                }
            }
        }
        std::vector<double>& K = k_[(size_t) l];
        std::vector<double>& V = v_[(size_t) l];
        K.insert(K.end(), qkv.begin() + (size_t) nh * hd, qkv.begin() + (size_t) (nh + nkv) * hd);
        V.insert(V.end(), qkv.begin() + (size_t) (nh + nkv) * hd, qkv.begin() + (size_t) (nh + 2 * nkv) * hd);
        const int64_t first = g_.swa[(size_t) l] ? std::max<int64_t>(0, pos - g_.window + 1) : 0;
        std::vector<double> att((size_t) nh * hd, 0.0);
        for (int h = 0; h < nh; ++h) {
            const int kh = h / (nh / nkv);
            std::vector<double> sc;
            for (int64_t t = first; t <= pos; ++t) {
                double d = 0;
                for (int i = 0; i < hd; ++i) d += qkv[(size_t) h * hd + i] * K[(size_t) (t * nkv + kh) * hd + i];
                sc.push_back(d / std::sqrt((double) hd));
            }
            const double mx = *std::max_element(sc.begin(), sc.end());
            double sum = 0;
            for (double& s : sc) sum += (s = std::exp(s - mx));
            for (int64_t t = first; t <= pos; ++t)
                for (int i = 0; i < hd; ++i)
                    att[(size_t) h * hd + i] += sc[(size_t) (t - first)] / sum * V[(size_t) (t * nkv + kh) * hd + i];
        }
        const std::vector<double> o = norm(matvec(p + "attn_output.weight", att), p + "post_attention_norm.weight");
        const std::vector<float>& ars = w(p + "attn_resid_scale.weight");
        std::vector<double> hres((size_t) n);
        for (int i = 0; i < n; ++i) hres[(size_t) i] = o[(size_t) i] + x[(size_t) i] * ars[(size_t) i];
        // feed-forward
        const std::vector<double> fin = norm(hres, p + "ffn_norm.weight");
        std::vector<double> ffn;
        if (g_.dense(l)) {
            ffn = ffn_relu2(p + "ffn_up.weight", p + "ffn_down.weight", fin);
        } else {
            const int ne = g_.n_expert[(size_t) l];
            const std::vector<double> logit = matvec(p + "ffn_gate_inp.weight", fin);
            const std::vector<float>& bias = w(p + "exp_probs_b.bias");
            std::vector<double> prob((size_t) ne), sel((size_t) ne);
            for (int e = 0; e < ne; ++e) {
                prob[(size_t) e] = 1.0 / (1.0 + std::exp(-logit[(size_t) e]));
                sel[(size_t) e] = prob[(size_t) e] + bias[(size_t) e];
            }
            std::vector<int> idx((size_t) ne);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + g_.n_used, idx.end(),
                              [&](int a, int b) { return sel[(size_t) a] > sel[(size_t) b]; });
            idx.resize((size_t) g_.n_used);
            std::vector<double> wt((size_t) g_.n_used);
            double total = 0;
            for (int k = 0; k < g_.n_used; ++k) total += (wt[(size_t) k] = prob[(size_t) idx[(size_t) k]]);
            for (double& v : wt) {
                if (g_.weights_norm) v /= std::max(total, 6.103515625e-5);
                v *= g_.weights_scale;
            }
            picked_[(size_t) l] = idx;
            weight_[(size_t) l] = wt;
            ffn.assign((size_t) n, 0.0);
            for (int k = 0; k < g_.n_used; ++k) {
                const std::vector<double> y = norm(expert(p, idx[(size_t) k], fin), p + "ffn_post_exp_norm.weight",
                                                   idx[(size_t) k]);
                for (int i = 0; i < n; ++i) ffn[(size_t) i] += wt[(size_t) k] * y[(size_t) i];
            }
            const std::vector<double> sh = norm(ffn_relu2(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", fin),
                                                p + "ffn_post_shexp_norm.weight");
            for (int i = 0; i < n; ++i) ffn[(size_t) i] += sh[(size_t) i];
        }
        const std::vector<double> fo = norm(ffn, p + "post_ffw_norm.weight");
        const std::vector<float>& frs = w(p + "ffn_resid_scale.weight");
        for (int i = 0; i < n; ++i) x[(size_t) i] = fo[(size_t) i] + hres[(size_t) i] * frs[(size_t) i];
    }
    if (logits && layers_ == g_.n_layers) *logits = matvec("output.weight", norm(x, "output_norm.weight"));
    return x;
}

}  // namespace ergo_ref
