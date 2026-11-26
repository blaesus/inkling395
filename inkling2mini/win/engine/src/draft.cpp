#include "draft.h"
#include "json.h"
#include "quant.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace ink {

namespace {

constexpr int kRank = kDRank;
constexpr float kEps = 1e-6f;
constexpr double kTheta = 1e6;
constexpr const bool * kLocal = kDLocal;

std::string read_all(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    INK_CHECK(f.good(), "draft: cannot read " + p.string());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// x * rsqrt(mean(x^2) + eps) * w, w BF16
void rms(const float * x, float * out, int n, const uint16_t * w) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
    const float k = 1.0f / std::sqrt(float(s / n) + kEps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * k * bf16_to_f32(w[i]);
}

// neox RoPE on one head at pos: pairs (i, i + 64), angle pos * theta^(-i / 64)
void rope(float * x, int pos) {
    constexpr int H = kHeadDim / 2;
    for (int i = 0; i < H; ++i) {
        const double ang = double(pos) * std::pow(kTheta, -double(i) / H);
        const float c = float(std::cos(ang)), s = float(std::sin(ang));
        const float a = x[i], b = x[i + H];
        x[i] = a * c - b * s;
        x[i + H] = b * c + a * s;
    }
}

} // namespace

DraftFile::DraftFile(const std::string & path) {
    namespace fs = std::filesystem;
    const fs::path cfgp = fs::path(path).parent_path() / "config.json";
    if (fs::exists(cfgp)) {
        const Json cfg = Json::parse(read_all(cfgp));
        const Json & d = cfg["mtp_config"];
        INK_CHECK(d["num_hidden_layers"].integer() == kDLayers && d["hidden_size"].integer() == kEmbd &&
                  d["num_attention_heads"].integer() == kHeads && d["num_key_value_heads"].integer() == kHeadsKv &&
                  d["head_dim"].integer() == kHeadDim && d["intermediate_size"].integer() == kDFf &&
                  d["block_size"].integer() == kDraftBlock && d["markov_rank"].integer() == kRank &&
                  d["sliding_window_size"].integer() == kDWindow && d["rope_theta"].number() == kTheta &&
                  d["markov_head_type"].string() == "rnn_hidden", "draft: mtp_config differs from what is built");
        const Json & ids = d["target_layer_ids"];
        INK_CHECK(ids.arr.size() == 4 && ids[0].integer() == kDraftTapVisits[0] && ids[1].integer() == kDraftTapVisits[1] &&
                  ids[2].integer() == kDraftTapVisits[2] && ids[3].integer() == kVisits, "draft: target_layer_ids");
        const Json & loc = d["local_layer_ids"];
        INK_CHECK(loc.arr.size() == 2 && loc[0].integer() == 0 && loc[1].integer() == 2, "draft: local_layer_ids");
    }
    file_ = read_all(path);
    INK_CHECK(file_.size() >= 8, "draft: file too short");
    uint64_t hlen;
    std::memcpy(&hlen, file_.data(), 8);
    INK_CHECK(8 + hlen <= file_.size(), "draft: header runs past the file");
    const Json hdr = Json::parse(file_.data() + 8, file_.data() + 8 + hlen);
    const uint8_t * data0 = reinterpret_cast<const uint8_t *>(file_.data()) + 8 + hlen;
    for (const auto & [name, j] : hdr.obj) {
        if (name == "__metadata__") continue;
        INK_CHECK(j["dtype"].string() == "BF16", "draft: " + name + " is not BF16");
        std::vector<int64_t> shape;
        int64_t n = 1;
        for (const Json & d : j["shape"].arr) { shape.push_back(d.integer()); n *= d.integer(); }
        const uint64_t b = uint64_t(j["data_offsets"][0].integer()), e = uint64_t(j["data_offsets"][1].integer());
        INK_CHECK(e - b == uint64_t(n) * 2 && 8 + hlen + e <= file_.size(), "draft: " + name + " size");
        INK_CHECK(b % 2 == 0, "draft: " + name + " misaligned");
        t_[name] = {shape, reinterpret_cast<const uint16_t *>(data0 + b)};
    }
    const uint16_t * fuse = get("fuse_weight", {kDLayers + 1, kDraftTaps});
    for (int r = 0; r <= kDLayers; ++r) {
        float mx = -1e30f, s = 0;
        for (int tp = 0; tp < kDraftTaps; ++tp) mx = std::max(mx, bf16_to_f32(fuse[r * kDraftTaps + tp]));
        for (int tp = 0; tp < kDraftTaps; ++tp) s += alpha[r][tp] = std::exp(bf16_to_f32(fuse[r * kDraftTaps + tp]) - mx);
        for (int tp = 0; tp < kDraftTaps; ++tp) alpha[r][tp] /= s;
    }
}

const uint16_t * DraftFile::get(const std::string & name, std::initializer_list<int64_t> shape) const {
    auto it = t_.find(name);
    INK_CHECK(it != t_.end(), "draft: missing tensor " + name);
    INK_CHECK(it->second.first == std::vector<int64_t>(shape), "draft: " + name + " shape");
    return it->second.second;
}

struct CpuDraft::Impl {
    const Model & m;
    ThreadPool & pool;
    int max_ctx;
    DraftFile f;

    const uint16_t * get(const std::string & name, std::initializer_list<int64_t> shape) { return f.get(name, shape); }

    struct L {
        const uint16_t *dflare_norm, *in_norm, *post_norm, *q, *k, *v, *kc, *vc, *o, *qn, *kn, *kcn, *gate, *up, *down;
    } layer[kDLayers];
    const uint16_t *norm, *mask, *mk_norm, *ho_w, *ho_b, *w1, *rnn_w, *rnn_b;
    float alpha[kDLayers + 1][kDraftTaps];
    std::vector<float> kctx[kDLayers], vctx[kDLayers];   // [max_ctx][kKvDim], RoPE'd K
    std::vector<float> last_taps;
    std::vector<float> dbg_h;
    std::vector<std::vector<float>> dbg_logits = std::vector<std::vector<float>>(kDraftBlock - 1);

    // y[r] = W[r] . x for a BF16 [rows][n] matrix
    void mv(const uint16_t * w, const float * x, float * y, int n, int rows) {
        pool.parallel_for(rows, [&](int64_t r) {
            y[r] = dot_row(GGML_BF16, reinterpret_cast<const uint8_t *>(w + size_t(r) * n), x, n);
        }, 16);
    }

    void mix(const float * taps, int row, const uint16_t * w, float * out) {
        std::vector<float> s(kEmbd, 0.0f);
        for (int tp = 0; tp < kDraftTaps; ++tp)
            for (int i = 0; i < kEmbd; ++i) s[i] += alpha[row][tp] * taps[tp * kEmbd + i];
        rms(s.data(), out, kEmbd, w);
    }

    Impl(const Model & m_, const std::string & path, int ctx, ThreadPool & p) : m(m_), pool(p), max_ctx(ctx), f(path) {
        for (int l = 0; l < kDLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            L & x = layer[l];
            x.dflare_norm = get(p + "dflare_norm.weight", {kEmbd});
            x.in_norm = get(p + "input_layernorm.weight", {kEmbd});
            x.post_norm = get(p + "post_attention_layernorm.weight", {kEmbd});
            x.q = get(p + "self_attn.q_proj.weight", {kQDim, kEmbd});
            x.k = get(p + "self_attn.k_proj.weight", {kKvDim, kEmbd});
            x.v = get(p + "self_attn.v_proj.weight", {kKvDim, kEmbd});
            x.kc = get(p + "self_attn.k_proj_ctx.weight", {kKvDim, kEmbd});
            x.vc = get(p + "self_attn.v_proj_ctx.weight", {kKvDim, kEmbd});
            x.o = get(p + "self_attn.o_proj.weight", {kEmbd, kQDim});
            x.qn = get(p + "self_attn.q_norm.weight", {kHeadDim});
            x.kn = get(p + "self_attn.k_norm.weight", {kHeadDim});
            x.kcn = get(p + "self_attn.k_norm_ctx.weight", {kHeadDim});
            x.gate = get(p + "mlp.gate_proj.weight", {kDFf, kEmbd});
            x.up = get(p + "mlp.up_proj.weight", {kDFf, kEmbd});
            x.down = get(p + "mlp.down_proj.weight", {kEmbd, kDFf});
            kctx[l].assign(size_t(max_ctx) * kKvDim, 0.0f);
            vctx[l].assign(size_t(max_ctx) * kKvDim, 0.0f);
        }
        norm = get("norm.weight", {kEmbd});
        mask = get("mask_embed", {kEmbd});
        mk_norm = get("markov_head.dflare_norm.weight", {kEmbd});
        ho_w = get("markov_head.hidden_out.weight", {kEmbd, kRank});
        ho_b = get("markov_head.hidden_out.bias", {kEmbd});
        w1 = get("markov_head.markov_w1.weight", {kVocabPadded, kRank});
        rnn_w = get("markov_head.rnn_proj.weight", {3 * kRank, 2 * kRank + 2 * kEmbd});
        rnn_b = get("markov_head.rnn_proj.bias", {3 * kRank});
        std::memcpy(alpha, f.alpha, sizeof alpha);
        INK_CHECK(m.output.type() == GGML_BF16 || m.output.type() == GGML_Q8_0, "draft: output head type");
    }

    void commit(int pos, const float * taps) {
        INK_CHECK(pos >= 0 && pos < max_ctx, "draft: position out of range");
        last_taps.assign(taps, taps + kDraftTaps * kEmbd);
        std::vector<float> c(kEmbd);
        for (int l = 0; l < kDLayers; ++l) {
            mix(taps, l, layer[l].dflare_norm, c.data());
            float * k = kctx[l].data() + size_t(pos) * kKvDim;
            float * v = vctx[l].data() + size_t(pos) * kKvDim;
            mv(layer[l].kc, c.data(), k, kEmbd, kKvDim);
            mv(layer[l].vc, c.data(), v, kEmbd, kKvDim);
            for (int h = 0; h < kHeadsKv; ++h) {
                rms(k + h * kHeadDim, k + h * kHeadDim, kHeadDim, layer[l].kcn);
                rope(k + h * kHeadDim, pos);
            }
        }
    }

    std::vector<int> draft(int anchor, int P) {
        INK_CHECK(!last_taps.empty(), "draft: nothing committed");
        INK_CHECK(P >= 1 && P + kDraftBlock <= max_ctx, "draft: block out of range");
        constexpr int B = kDraftBlock;
        std::vector<float> res(size_t(B) * kEmbd), x(size_t(B) * kEmbd), tmp(size_t(B) * kEmbd);
        // the anchor: the target's normalised embedding; then the masks
        dequant_row(m.tok_embd.type(), m.tok_embd.data() + size_t(anchor) * m.tok_embd.row_bytes(), res.data(), kEmbd);
        {
            double s = 0;
            for (int i = 0; i < kEmbd; ++i) s += double(res[i]) * res[i];
            const float k = 1.0f / std::sqrt(float(s / kEmbd) + m.hp.rms_eps);
            const float * g = reinterpret_cast<const float *>(m.tok_norm.data());
            for (int i = 0; i < kEmbd; ++i) res[i] = res[i] * k * g[i];
        }
        for (int r = 1; r < B; ++r) for (int i = 0; i < kEmbd; ++i) res[size_t(r) * kEmbd + i] = bf16_to_f32(mask[i]);

        std::vector<float> q(size_t(B) * kQDim), kb(size_t(B) * kKvDim), vb(size_t(B) * kKvDim), att(size_t(B) * kQDim);
        std::vector<float> g(kDFf), u(kDFf);
        for (int l = 0; l < kDLayers; ++l) {
            const L & w = layer[l];
            for (int r = 0; r < B; ++r) rms(&res[size_t(r) * kEmbd], &x[size_t(r) * kEmbd], kEmbd, w.in_norm);
            for (int r = 0; r < B; ++r) {
                mv(w.q, &x[size_t(r) * kEmbd], &q[size_t(r) * kQDim], kEmbd, kQDim);
                mv(w.k, &x[size_t(r) * kEmbd], &kb[size_t(r) * kKvDim], kEmbd, kKvDim);
                mv(w.v, &x[size_t(r) * kEmbd], &vb[size_t(r) * kKvDim], kEmbd, kKvDim);
                for (int h = 0; h < kHeads; ++h) {
                    float * qh = &q[size_t(r) * kQDim + h * kHeadDim];
                    rms(qh, qh, kHeadDim, w.qn);
                    rope(qh, P + r);
                }
                for (int h = 0; h < kHeadsKv; ++h) {
                    float * kh = &kb[size_t(r) * kKvDim + h * kHeadDim];
                    rms(kh, kh, kHeadDim, w.kn);
                    rope(kh, P + r);
                }
            }
            // keys: committed positions lo..P-1 from the context cache, then the block's own 8, all visible to
            // every row (bidirectional); local layers keep the last 1024 + 8 keys
            const int lo = kLocal[l] ? std::max(0, P + B - (kDWindow + B)) : 0;
            const int nctx = P - lo;
            const float scale = 1.0f / std::sqrt(float(kHeadDim));
            pool.parallel_for(int64_t(B) * kHeads, [&](int64_t rh) {
                const int r = int(rh / kHeads), h = int(rh % kHeads), hk = h / (kHeads / kHeadsKv);
                const float * qh = &q[size_t(r) * kQDim + h * kHeadDim];
                std::vector<float> s(size_t(nctx + B));
                float mx = -1e30f;
                for (int j = 0; j < nctx + B; ++j) {
                    const float * kk = j < nctx ? &kctx[l][size_t(lo + j) * kKvDim + hk * kHeadDim]
                                                : &kb[size_t(j - nctx) * kKvDim + hk * kHeadDim];
                    float d = 0;
                    for (int i = 0; i < kHeadDim; ++i) d += qh[i] * kk[i];
                    s[j] = d * scale;
                    mx = std::max(mx, s[j]);
                }
                double tot = 0;
                for (float & e : s) { e = std::exp(e - mx); tot += e; }
                float * o = &att[size_t(r) * kQDim + h * kHeadDim];
                std::fill(o, o + kHeadDim, 0.0f);
                for (int j = 0; j < nctx + B; ++j) {
                    const float * vv = j < nctx ? &vctx[l][size_t(lo + j) * kKvDim + hk * kHeadDim]
                                                : &vb[size_t(j - nctx) * kKvDim + hk * kHeadDim];
                    const float p = float(s[j] / tot);
                    for (int i = 0; i < kHeadDim; ++i) o[i] += p * vv[i];
                }
            }, 1);
            for (int r = 0; r < B; ++r) {
                mv(w.o, &att[size_t(r) * kQDim], &tmp[size_t(r) * kEmbd], kQDim, kEmbd);
                for (int i = 0; i < kEmbd; ++i) res[size_t(r) * kEmbd + i] += tmp[size_t(r) * kEmbd + i];
                rms(&res[size_t(r) * kEmbd], &x[size_t(r) * kEmbd], kEmbd, w.post_norm);
                mv(w.gate, &x[size_t(r) * kEmbd], g.data(), kEmbd, kDFf);
                mv(w.up, &x[size_t(r) * kEmbd], u.data(), kEmbd, kDFf);
                for (int i = 0; i < kDFf; ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
                mv(w.down, g.data(), &tmp[size_t(r) * kEmbd], kDFf, kEmbd);
                for (int i = 0; i < kEmbd; ++i) res[size_t(r) * kEmbd + i] += tmp[size_t(r) * kEmbd + i];
            }
        }
        std::vector<float> h(size_t(B) * kEmbd);
        for (int r = 0; r < B; ++r) rms(&res[size_t(r) * kEmbd], &h[size_t(r) * kEmbd], kEmbd, norm);
        dbg_h = h;

        // the recurrent head: step i reads mask row i + 1, the previous token (the anchor first), its state, and
        // f_rnn from the last committed token's features; logits = softcap(head(h + hidden_out(tanh(out))))
        std::vector<float> f(kEmbd);
        mix(last_taps.data(), kDLayers, mk_norm, f.data());
        std::vector<float> state(kRank, 0.0f), in(2 * kRank + 2 * kEmbd), raw(3 * kRank), lat(kRank), hu(kEmbd);
        std::vector<float> logits(kVocab);
        const size_t orb = m.output.row_bytes();
        const uint32_t ot = m.output.type();
        std::vector<int> out;
        int prev = anchor;
        for (int i = 0; i < B - 1; ++i) {
            const float * hr = &h[size_t(i + 1) * kEmbd];
            std::copy(state.begin(), state.end(), in.begin());
            for (int c = 0; c < kRank; ++c) in[kRank + c] = bf16_to_f32(w1[size_t(prev) * kRank + c]);
            std::copy(hr, hr + kEmbd, in.begin() + 2 * kRank);
            std::copy(f.begin(), f.end(), in.begin() + 2 * kRank + kEmbd);
            mv(rnn_w, in.data(), raw.data(), 2 * kRank + 2 * kEmbd, 3 * kRank);
            for (int c = 0; c < 3 * kRank; ++c) raw[c] += bf16_to_f32(rnn_b[c]);
            for (int c = 0; c < kRank; ++c) {
                const float gt = 1.0f / (1.0f + std::exp(-raw[c]));
                const float cand = std::tanh(raw[kRank + c]);
                lat[c] = std::tanh(raw[2 * kRank + c]);
                state[c] = gt * state[c] + (1.0f - gt) * cand;
            }
            mv(ho_w, lat.data(), hu.data(), kRank, kEmbd);
            for (int c = 0; c < kEmbd; ++c) hu[c] += bf16_to_f32(ho_b[c]) + hr[c];
            pool.parallel_for(kVocab, [&](int64_t r) {
                logits[r] = dot_row(ot, m.output.data() + size_t(r) * orb, hu.data(), kEmbd);
            }, 256);
            // the softcap is monotonic, so the argmax is the raw logits' (ties to the lower id)
            prev = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            dbg_logits[i] = logits;
            out.push_back(prev);
        }
        return out;
    }
};

CpuDraft::CpuDraft(const Model & target, const std::string & path, int max_ctx, ThreadPool & pool)
    : impl_(std::make_unique<Impl>(target, path, max_ctx, pool)) {}
CpuDraft::~CpuDraft() = default;
void CpuDraft::commit(int pos, const float * taps) { impl_->commit(pos, taps); }
std::vector<int> CpuDraft::draft(int anchor, int anchor_pos) { return impl_->draft(anchor, anchor_pos); }
const std::vector<float> & CpuDraft::last_hidden() const { return impl_->dbg_h; }
const std::vector<float> & CpuDraft::last_logits(int step) const { return impl_->dbg_logits[size_t(step)]; }

} // namespace ink
