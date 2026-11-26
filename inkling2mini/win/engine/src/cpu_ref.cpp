#include "cpu_ref.h"
#include "quant.h"

#include <cmath>

namespace ink {

namespace {

const float * f32(const W & w) { return reinterpret_cast<const float *>(w.data()); }

// ggml_rms_norm: the mean square summed in double, then x / sqrt(mean + eps)
void rms_norm(const float * x, float * out, int n, float eps, const float * gamma = nullptr) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += double(x[i]) * double(x[i]);
    const float scale = 1.0f / std::sqrt(float(s / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * (gamma ? gamma[i] : 1.0f);
}

// x * min(1, t / |x|) = t * x / max(|x|, t), after an optional per-channel scale
void clip(float * x, int n, float threshold, const float * scale = nullptr) {
    if (scale) for (int i = 0; i < n; ++i) x[i] *= scale[i];
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += double(x[i]) * double(x[i]);
    const float k = threshold / std::max(float(std::sqrt(s)), threshold);
    for (int i = 0; i < n; ++i) x[i] *= k;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

} // namespace

CpuRef::CpuRef(const Model & m, int max_ctx, ThreadPool & pool) : m_(m), pool_(pool), max_ctx_(max_ctx) {
    k_.resize(kVisits);
    v_.resize(kVisits);
    conv_.resize(kVisits);
    for (const Visit & v : Model::schedule()) {
        slot_swa_[v.slot] = m.layers[v.layer].swa;
        const size_t rows = slot_swa_[v.slot] ? kWindow : size_t(max_ctx);
        k_[v.slot].assign(rows * kKvDim, 0);
        v_[v.slot].assign(rows * kKvDim, 0);
        conv_[v.slot].assign(size_t(kConvChannels) * (kConv - 1), 0.0f);
    }
}

void CpuRef::reset() {
    pos_ = 0;
    for (auto & c : conv_) std::fill(c.begin(), c.end(), 0.0f);
}

void CpuRef::matvec(const W & w, const float * x, float * y, int n_in, int n_out, size_t byte_offset) {
    const size_t rb = ggml_row_bytes(w.type(), n_in);
    const uint8_t * base = w.data() + byte_offset;
    const uint32_t type = w.type();
    pool_.parallel_for(n_out, [&](int64_t r) { y[r] = dot_row(type, base + size_t(r) * rb, x, n_in); }, 16);
}

// attention over depth: softmax(states . q / sqrt(n)) . states, over the rms-normalised states
CpuRef::Vec CpuRef::mix(const std::vector<const Vec *> & states, const float * queries, int n_queries) {
    const int ns = int(states.size());
    std::vector<Vec> normed(ns, Vec(kEmbd));
    for (int s = 0; s < ns; ++s) rms_norm(states[s]->data(), normed[s].data(), kEmbd, 1e-6f);
    Vec out(size_t(n_queries) * kEmbd, 0.0f);
    const float scale = 1.0f / std::sqrt(float(kEmbd));
    for (int q = 0; q < n_queries; ++q) {
        const float * qv = queries + size_t(q) * kEmbd;
        std::vector<float> score(ns);
        float mx = -INFINITY;
        for (int s = 0; s < ns; ++s) {
            float d = 0.0f;
            for (int i = 0; i < kEmbd; ++i) d += normed[s][i] * qv[i];
            score[s] = d * scale;
            mx = std::max(mx, score[s]);
        }
        double sum = 0.0;
        for (int s = 0; s < ns; ++s) { score[s] = std::exp(score[s] - mx); sum += score[s]; }
        for (int s = 0; s < ns; ++s) {
            const float p = float(score[s] / sum);
            for (int i = 0; i < kEmbd; ++i) out[size_t(q) * kEmbd + i] += p * normed[s][i];
        }
    }
    return out;
}

// (1 - forget) * cur + gain * msg, both gated on [norm(cur); norm(msg)] through a rank-64 bottleneck
CpuRef::Vec CpuRef::control(const Vec & cur, const Vec & msg, const Layer & L, int c) {
    Vec gate(2 * kEmbd);
    rms_norm(cur.data(), gate.data(), kEmbd, 1e-6f);
    rms_norm(msg.data(), gate.data() + kEmbd, kEmbd, 1e-6f);
    Vec low(kGateRank), gain(kEmbd), forget(kEmbd);
    matvec(L.ctrl_down[c], gate.data(), low.data(), 2 * kEmbd, kGateRank);
    matvec(L.ctrl_gain[c], low.data(), gain.data(), kGateRank, kEmbd);
    matvec(L.ctrl_forget[c], low.data(), forget.data(), kGateRank, kEmbd);
    Vec out(kEmbd);
    for (int i = 0; i < kEmbd; ++i) {
        const float f = std::tanh(forget[i]), g = std::tanh(gain[i]);
        out[i] = (cur[i] - f * cur[i]) + g * msg[i];
    }
    return out;
}

// causal short convolution over [history(3), cur] with a residual, scaled by 1/sqrt(taps + 1); dynamic taps
// (one per head and lag, lag 0 = this token) are added for the K and V of full-attention layers
CpuRef::Vec CpuRef::convolve(const Vec & cur, const W & w, const float * dyn, int n_dyn_heads, int slot, int offset) {
    const int n = int(cur.size());
    const float * wt = f32(w);
    float * hist = conv_[slot].data() + size_t(offset) * (kConv - 1);
    Vec out(n);
    const float scale = 1.0f / std::sqrt(float((dyn ? 2 : 1) * kConv + 1));
    const int per_head = dyn ? n / n_dyn_heads : 0;
    for (int c = 0; c < n; ++c) {
        float win[kConv];
        for (int k = 0; k < kConv - 1; ++k) win[k] = hist[c * (kConv - 1) + k];
        win[kConv - 1] = cur[c];
        float s = 0.0f;
        for (int k = 0; k < kConv; ++k) s += win[k] * wt[c * kConv + k];
        if (dyn) {
            const int h = c / per_head;
            for (int lag = 0; lag < kConv; ++lag) s += win[kConv - 1 - lag] * dyn[h * kConv + lag];
        }
        out[c] = (cur[c] + s) * scale;
        for (int k = 0; k < kConv - 1; ++k) hist[c * (kConv - 1) + k] = win[k + 1];
    }
    return out;
}

CpuRef::Vec CpuRef::moe(const Layer & L, const Vec & x, const Trace & tr, int vi) {
    Vec logits(kExperts);
    matvec(L.gate_inp, x.data(), logits.data(), kEmbd, kExperts);
    float probs[kExperts], sel[kExperts];
    for (int e = 0; e < kExperts; ++e) {
        probs[e] = sigmoid(logits[e]);
        sel[e] = probs[e] + (L.exp_probs_b ? f32(L.exp_probs_b)[e] : 0.0f);
    }
    // top 8 by the biased score, ties to the lower index
    int ids[kExpertsUsed];
    bool taken[kExperts] = {};
    for (int k = 0; k < kExpertsUsed; ++k) {
        int best = -1;
        for (int e = 0; e < kExperts; ++e) if (!taken[e] && (best < 0 || sel[e] > sel[best])) best = e;
        taken[best] = true;
        ids[k] = best;
    }
    float wsum = 0.0f;
    for (int k = 0; k < kExpertsUsed; ++k) wsum += probs[ids[k]];
    wsum += 1e-20f;
    if (tr) {
        float f[kExpertsUsed];
        for (int k = 0; k < kExpertsUsed; ++k) f[k] = float(ids[k]);
        tr("moe_ids", vi, f, kExpertsUsed);
    }

    Vec out(kEmbd, 0.0f);
    const size_t gu_bytes = ggml_row_bytes(L.gate_up_exps.type(), kEmbd) * 2 * kFf;
    const size_t dn_bytes = ggml_row_bytes(L.down_exps.type(), kFf) * kEmbd;
    Vec gu(2 * kFf), act(kFf), y(kEmbd);
    const float beta = m_.hp.situ_beta, lb = m_.hp.situ_lin_beta;
    for (int k = 0; k < kExpertsUsed; ++k) {
        const int e = ids[k];
        const float wk = probs[e] / wsum * m_.hp.route_scale;
        matvec(L.gate_up_exps, x.data(), gu.data(), kEmbd, 2 * kFf, size_t(e) * gu_bytes);
        if (!L.gate_up_exps.t->gscale.empty()) for (float & v : gu) v *= L.gate_up_exps.t->gscale[size_t(e)];   // NVFP4
        for (int i = 0; i < kFf; ++i) {
            const float g = gu[i], u = gu[kFf + i];
            act[i] = beta * std::tanh(g / beta) * sigmoid(g) * (lb * std::tanh(u / lb));
        }
        matvec(L.down_exps, act.data(), y.data(), kFf, kEmbd, size_t(e) * dn_bytes);
        if (!L.down_exps.t->gscale.empty()) for (float & v : y) v *= L.down_exps.t->gscale[size_t(e)];
        for (int i = 0; i < kEmbd; ++i) out[i] += y[i] * wk;
    }
    return out;
}

CpuRef::Vec CpuRef::layer(const Visit & vis, int ip, const Vec & cur, std::vector<Vec> & blocks, const Vec * msgs,
                          const Trace & tr, int vi) {
    const Layer & L = m_.layers[vis.layer];
    const int slot = vis.slot;
    const bool swa = L.swa;
    const HParams & hp = m_.hp;
    if (tr) tr("visit_in", vi, cur.data(), kEmbd);

    // attention inputs: one mix for SWA layers, one each for q, k, v in full-attention layers
    Vec in[3] = {cur, cur, cur};
    if (L.attn_res_query) {
        std::vector<const Vec *> st;
        for (const Vec & b : blocks) st.push_back(&b);
        st.push_back(&cur);
        const int nq = swa ? 1 : 3;
        Vec mixed = mix(st, f32(L.attn_res_query), nq);
        for (int j = 0; j < 3; ++j) {
            const int q = swa ? 0 : j;
            in[j].assign(mixed.begin() + size_t(q) * kEmbd, mixed.begin() + size_t(q + 1) * kEmbd);
        }
    }
    if (msgs) {
        for (int j = 0; j < 3; ++j) in[j] = control(in[j], msgs[j], L, j);
    }
    if (swa) {
        for (int j = 0; j < 3; ++j) rms_norm(in[j].data(), in[j].data(), kEmbd, hp.rms_eps, f32(L.attn_norm));
    } else {
        rms_norm(in[0].data(), in[0].data(), kEmbd, hp.rms_eps, f32(L.q_inp_norm));
        rms_norm(in[1].data(), in[1].data(), kEmbd, hp.rms_eps, f32(L.k_inp_norm));
        rms_norm(in[2].data(), in[2].data(), kEmbd, hp.rms_eps, f32(L.v_inp_norm));
    }
    if (tr) tr("attn_in_q", vi, in[0].data(), kEmbd);

    Vec q(kQDim), kraw(kKvDim), vraw(kKvDim), r(kRel * kHeads), sinks(kHeads), gate(kQDim);
    matvec(L.wq, in[0].data(), q.data(), kEmbd, kQDim);
    matvec(L.wk, in[1].data(), kraw.data(), kEmbd, kKvDim);
    matvec(L.wv, in[2].data(), vraw.data(), kEmbd, kKvDim);
    matvec(L.wrel, in[0].data(), r.data(), kEmbd, kRel * kHeads);
    matvec(L.wsink, in[0].data(), sinks.data(), kEmbd, kHeads);
    matvec(L.wgate, in[0].data(), gate.data(), kEmbd, kQDim);
    float dk[kConv * kHeadsKv], dv[kConv * kHeadsKv];
    if (!swa) {
        matvec(L.k_conv_proj, in[1].data(), dk, kEmbd, kConv * kHeadsKv);
        matvec(L.v_conv_proj, in[2].data(), dv, kEmbd, kConv * kHeadsKv);
    }
    Vec k = convolve(kraw, L.k_conv, swa ? nullptr : dk, kHeadsKv, slot, kConvOffK);
    Vec v = convolve(vraw, L.v_conv, swa ? nullptr : dv, kHeadsKv, slot, kConvOffV);

    for (int h = 0; h < kHeads; ++h) {
        clip(q.data() + h * kHeadDim, kHeadDim, hp.qk_clip, f32(L.q_clip) + h * kHeadDim);
        clip(r.data() + h * kRel, kRel, hp.rel_clip, f32(L.rel_clip) + h * kRel);
    }
    for (int h = 0; h < kHeadsKv; ++h) {
        clip(k.data() + h * kHeadDim, kHeadDim, hp.qk_clip);
        rms_norm(v.data() + h * kHeadDim, v.data() + h * kHeadDim, kHeadDim, hp.rms_eps);
    }
    if (!swa) {
        // log-scaled positions: 1 + alpha * log(max(1, (pos + 1) / floor))
        const float tau = hp.log_alpha * std::log(std::max(1.0f, float(pos_ + 1) / hp.log_floor)) + 1.0f;
        for (float & x : q) x *= tau;
        for (float & x : r) x *= tau;
    }
    if (tr) {
        tr("q", vi, q.data(), kQDim);
        tr("k", vi, k.data(), kKvDim);
        tr("v", vi, v.data(), kKvDim);
        tr("r", vi, r.data(), kRel * kHeads);
    }

    // store K and V at this position (f16)
    const size_t row = swa ? size_t(pos_ % kWindow) : size_t(pos_);
    INK_CHECK(swa || pos_ < max_ctx_, "cpu_ref: context full");
    for (int i = 0; i < kKvDim; ++i) {
        k_[slot][row * kKvDim + i] = f32_to_f16(k[i]);
        v_[slot][row * kKvDim + i] = f32_to_f16(v[i]);
    }

    // attention with the relative bias: s_j = q.k_j / sqrt(d) + table[dist] - sink, and a zero sink logit
    const int lo = swa ? std::max(0, pos_ - (kWindow - 1)) : 0;
    const int n_kv = pos_ - lo + 1;
    const float * relb = f32(L.rel_bias);
    Vec attn(kQDim);
    const float kq_scale = 1.0f / std::sqrt(float(kHeadDim));
    pool_.parallel_for(kHeads, [&](int64_t h) {
        const int g = int(h) / (kHeads / kHeadsKv);
        const float * qh = q.data() + h * kHeadDim;
        const float * rh = r.data() + h * kRel;
        std::vector<float> s(n_kv);
        float mx = 0.0f;   // the sink logit
        for (int j = 0; j < n_kv; ++j) {
            const int p = lo + j;
            const size_t kr = swa ? size_t(p % kWindow) : size_t(p);
            const uint16_t * kj = k_[slot].data() + kr * kKvDim + g * kHeadDim;
            float d = 0.0f;
            for (int i = 0; i < kHeadDim; ++i) d += qh[i] * f16_to_f32(kj[i]);
            const int dist = pos_ - p;
            float b = 0.0f;
            if (dist < kExtent) {
                for (int i = 0; i < kRel; ++i) b += relb[dist * kRel + i] * rh[i];
            }
            s[j] = d * kq_scale + (b - sinks[h]);
            mx = std::max(mx, s[j]);
        }
        double sum = std::exp(0.0f - mx);
        for (int j = 0; j < n_kv; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        float o[kHeadDim] = {};
        for (int j = 0; j < n_kv; ++j) {
            const int p = lo + j;
            const size_t vr = swa ? size_t(p % kWindow) : size_t(p);
            const uint16_t * vj = v_[slot].data() + vr * kKvDim + g * kHeadDim;
            for (int i = 0; i < kHeadDim; ++i) o[i] += s[j] * f16_to_f32(vj[i]);
        }
        for (int i = 0; i < kHeadDim; ++i) attn[h * kHeadDim + i] = float(o[i] / sum);
    });
    for (int i = 0; i < kQDim; ++i) attn[i] *= sigmoid(gate[i]);
    if (tr) tr("attn", vi, attn.data(), kQDim);

    Vec o(kEmbd);
    matvec(L.wo, attn.data(), o.data(), kQDim, kEmbd);
    o = convolve(o, L.attn_post_conv, nullptr, 0, slot, kConvOffAttn);
    if (tr) tr("attn_out", vi, o.data(), kEmbd);

    // the first layer of a block starts a new residual stream; the old one joins the blocks
    Vec h;
    if (ip % kBlock == 0) {
        blocks.push_back(cur);
        h = o;
    } else {
        h.resize(kEmbd);
        for (int i = 0; i < kEmbd; ++i) h[i] = cur[i] + o[i];
    }
    const Vec ffn_inp = h;

    std::vector<const Vec *> st;
    for (const Vec & b : blocks) st.push_back(&b);
    st.push_back(&ffn_inp);
    Vec x = mix(st, f32(L.ffn_res_query), 1);
    if (msgs) x = control(x, msgs[3], L, 3);
    rms_norm(x.data(), x.data(), kEmbd, hp.rms_eps, f32(L.ffn_norm));
    if (tr) tr("ffn_in", vi, x.data(), kEmbd);

    Vec y = moe(L, x, tr, vi);
    y = convolve(y, L.ffn_post_conv, nullptr, 0, slot, kConvOffFfn);
    if (tr) tr("ffn_out", vi, y.data(), kEmbd);
    for (int i = 0; i < kEmbd; ++i) y[i] += ffn_inp[i];
    if (tr) tr("l_out", vi, y.data(), kEmbd);
    return y;
}

void CpuRef::step(int token, std::vector<float> & logits, const Trace & tr) {
    INK_CHECK(token >= 0 && token < kVocab, "cpu_ref: token out of range");
    Vec x(kEmbd);
    dequant_row(m_.tok_embd.type(), m_.tok_embd.data() + size_t(token) * m_.tok_embd.row_bytes(), x.data(), kEmbd);
    rms_norm(x.data(), x.data(), kEmbd, m_.hp.rms_eps, f32(m_.tok_norm));
    if (tr) tr("embd", -1, x.data(), kEmbd);

    const std::vector<Visit> sched = Model::schedule();
    std::vector<Vec> blocks;
    Vec prelude;
    std::vector<Vec> prelude_blocks;
    Vec bank_out;
    std::vector<Vec> bank;
    for (size_t vi = 0; vi < sched.size(); ++vi) {
        const Visit & v = sched[vi];
        const bool core = v.layer >= kLoopStart && v.layer < kLoopEnd;
        if (core && v.layer == kLoopStart) {
            if (v.pass == 0) {
                prelude = x;
                prelude_blocks = blocks;
            } else {
                // the previous pass's bank: its blocks after the first core block, and its output
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = x;
                x = prelude;
                blocks = prelude_blocks;
            }
        }
        if (core && v.pass > 0) {
            std::vector<const Vec *> st;
            for (const Vec & b : bank) st.push_back(&b);
            st.push_back(&bank_out);
            const Vec m = mix(st, f32(m_.layers[v.layer].msg_query), kCtrl);
            Vec msgs[kCtrl];
            for (int c = 0; c < kCtrl; ++c) msgs[c].assign(m.begin() + size_t(c) * kEmbd, m.begin() + size_t(c + 1) * kEmbd);
            x = layer(v, v.layer, x, blocks, msgs, tr, int(vi));
        } else {
            x = layer(v, v.layer, x, blocks, nullptr, tr, int(vi));
        }
    }

    std::vector<const Vec *> st;
    for (const Vec & b : blocks) st.push_back(&b);
    st.push_back(&x);
    Vec h = mix(st, f32(m_.output_res_query), 1);
    rms_norm(h.data(), h.data(), kEmbd, m_.hp.rms_eps, f32(m_.output_norm));
    if (tr) tr("result_norm", -1, h.data(), kEmbd);
    logits.resize(kVocab);
    matvec(m_.output, h.data(), logits.data(), kEmbd, kVocab);
    const float cap = m_.hp.logit_softcap;
    for (float & l : logits) l = cap * std::tanh(l / cap);
    ++pos_;
}

} // namespace ink
