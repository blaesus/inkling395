// The official checkpoint (thinkingmachines/Inkling-2-Mini: config.json, hf_quant_config.json, tokenizer.json and
// model-00001-of-00001.safetensors), imported as the GGUF llama.cpp's converter (conversion/inkling2.py, b12774)
// would write from it, minus the requantisation:
//   - the same names, shapes and keys, so Model binds it as it binds the GGUF;
//   - dense matrices and the (un)embedding stay BF16 and are used in place from the map;
//   - small tensors the converter forces to F32 (norms, convolutions, clips, queries, router, controllers) are
//     widened to F32, which is exact;
//   - the experts keep their formats, NVFP4 (20 layers) and MXFP8 (4), repacked into blocks with their scale
//     first (gguf.h), with w13's interleaved gate/up rows put back as gate rows then up rows.
// The converter's transforms, each applied here: attn_queries.i feeds layer i + 1; static conv taps are flipped and
// transposed; rel_logits_proj is transposed; the loop's message queries are stacked [q[2i], kv[2i], kv[2i+1],
// q[2i+1]]; the router bias is exp_probs_b. Vision and the MTP drafter are not read.
#include "gguf.h"
#include "common.h"
#include "json.h"
#include "quant.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace ink {

namespace {

std::string read_text(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    INK_CHECK(f.good(), "official: cannot read " + p.string());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t * data = nullptr;
    size_t nbytes = 0;
    int64_t numel() const { int64_t n = 1; for (int64_t d : shape) n *= d; return n; }
};

size_t dtype_bytes(const std::string & d) {
    if (d == "F32") return 4;
    if (d == "BF16") return 2;
    if (d == "U8" || d == "F8_E4M3") return 1;
    fail("official: unsupported safetensors dtype " + d);
}

} // namespace

// nearest E2M1 code to x (ties to the even code), saturating at +-6
uint8_t to_e2m1(float x) {
    static const float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const float a = std::fabs(x);
    int best = 0;
    float bd = a;
    for (int k = 1; k < 8; ++k) {
        const float dk = std::fabs(a - mag[k]);
        if (dk < bd || (dk == bd && (k & 1) == 0)) { bd = dk; best = k; }
    }
    return uint8_t(best | (x < 0 ? 8 : 0));
}

std::unique_ptr<Gguf> load_official(const std::string & dir_s, const OfficialOptions & opt) {
    const bool nvfp4_as_mxfp4 = opt.nvfp4_as_mxfp4;
    namespace fs = std::filesystem;
    const fs::path dir(dir_s);
    std::unique_ptr<Gguf> g(new Gguf());

    // ------------------------------------------------------------ config
    const Json cfg_all = Json::parse(read_text(dir / "config.json"));
    INK_CHECK(cfg_all["model_type"].string() == "inkling2_loop", "official: not an inkling2_loop checkpoint");
    const Json & c = cfg_all["text_config"];
    for (const char * k : {"q_bias", "o_bias"}) INK_CHECK(!c[k].boolean(), std::string("official: unsupported ") + k);
    INK_CHECK(c["use_value_norm_no_gamma"].boolean() && c["attn_res_normalize_values"].boolean(), "official: norm flags");
    INK_CHECK(c["n_shared_experts"].integer() == 0, "official: shared experts");
    const Json & loop = c["loop_config"];
    INK_CHECK(!loop["is_varloop"].boolean(), "official: a varying loop is not supported");

    const int n_layers = int(c["num_hidden_layers"].integer());
    const std::string a = "inkling2_loop.";
    auto & kv = g->kv_;
    auto u = [](int64_t v) { return GgufValue(uint64_t(v)); };
    kv["general.architecture"] = std::string("inkling2_loop");
    kv[a + "block_count"] = u(n_layers);
    kv[a + "embedding_length"] = u(c["hidden_size"].integer());
    kv[a + "expert_count"] = u(c["n_routed_experts"].integer());
    kv[a + "expert_used_count"] = u(c["num_experts_per_tok"].integer());
    kv[a + "expert_feed_forward_length"] = u(c["intermediate_size"].integer());
    kv[a + "attention.key_length"] = u(c["head_dim"].integer());
    kv[a + "attention.value_length"] = u(c["head_dim"].integer());
    kv[a + "vocab_size"] = u(c["vocab_size"].integer());
    kv[a + "vocab_size_unpadded"] = u(c["unpadded_vocab_size"].integer());
    kv[a + "attention.sliding_window"] = u(c["sliding_window_size"].integer());
    kv[a + "attention.relative_length"] = u(c["d_rel"].integer());
    kv[a + "attention.relative_extent"] = u(c["rel_extent"].integer());
    kv[a + "shortconv.l_cache"] = u(c["sconv_kernel_size"].integer());
    kv[a + "attn_res.block_size"] = u(c["n_layers_per_attn_res_block"].integer());
    kv[a + "loop.start"] = u(loop["core_start"].integer());
    kv[a + "loop.end"] = u(loop["core_end"].integer());
    kv[a + "loop.count"] = u(loop["num_passes"].integer());
    kv[a + "loop.gate_rank"] = u(loop["gate_rank"].integer());
    kv[a + "loop.varying"] = false;
    std::vector<bool> swa(n_layers, false);
    for (const Json & id : c["local_layer_ids"].arr) swa.at(size_t(id.integer())) = true;
    std::vector<int64_t> heads, heads_kv;
    for (int il = 0; il < n_layers; ++il) {
        heads.push_back(c[swa[il] ? "swa_num_attention_heads" : "num_attention_heads"].integer());
        heads_kv.push_back(c[swa[il] ? "swa_num_key_value_heads" : "num_key_value_heads"].integer());
    }
    kv[a + "attention.head_count"] = heads;
    kv[a + "attention.head_count_kv"] = heads_kv;
    kv[a + "attention.sliding_window_pattern"] = swa;
    kv[a + "attention.layer_norm_rms_epsilon"] = c["rms_norm_eps"].number();
    kv[a + "attention.qk_clip"] = c["qk_l2_clip_threshold"].number();
    kv[a + "attention.relative_clip"] = c["rel_l2_clip_threshold"].number();
    kv[a + "attention.log_scale_floor"] = c["log_scaling_n_floor"].number();
    kv[a + "attention.log_scale_alpha"] = c["log_scaling_alpha"].number();
    kv[a + "activation.situ_beta"] = c["mlp_gate_softcap"].number();
    kv[a + "activation.situ_linear_beta"] = c["mlp_up_softcap"].number();
    kv[a + "expert_weights_scale"] = c["route_scale"].number();
    kv[a + "final_logit_softcapping"] = c["final_logit_softcapping"].number();
    kv["tokenizer.ggml.eos_token_id"] = u(cfg_all["eos_token_id"].integer());

    // ------------------------------------------------------------ vocabulary (tokenizer.json, for decoding)
    {
        const Json tj = Json::parse(read_text(dir / "tokenizer.json"));
        INK_CHECK(tj["model"]["type"].string() == "BPE", "official: tokenizer is not BPE");
        const int64_t n_vocab = c["unpadded_vocab_size"].integer();
        std::vector<std::string> tokens(static_cast<size_t>(n_vocab));
        std::vector<int64_t> types(size_t(n_vocab), 1);
        for (const auto & [piece, id] : tj["model"]["vocab"].obj) tokens.at(size_t(id.integer())) = piece;
        for (const Json & t : tj["added_tokens"].arr) {
            const size_t id = size_t(t["id"].integer());
            tokens.at(id) = t["content"].string();
            types.at(id) = t["special"].boolean() ? 3 : 4;
        }
        kv["tokenizer.ggml.model"] = std::string("gpt2");
        kv["tokenizer.ggml.tokens"] = tokens;
        kv["tokenizer.ggml.token_type"] = types;
    }

    // ------------------------------------------------------------ the quantisation schemes, by tensor
    std::map<std::string, std::string> scheme;
    {
        const Json q = Json::parse(read_text(dir / "hf_quant_config.json"));
        for (const Json & grp : q["model"]["parameter_groups"].arr) {
            for (const Json & t : grp["tensors"].arr) scheme[t.string()] = grp["weight_transform"].string();
        }
    }

    // ------------------------------------------------------------ the safetensors file
    const fs::path file = dir / "model-00001-of-00001.safetensors";
    g->map(file.string());
    INK_CHECK(g->size_ >= 8, "official: safetensors file too short");
    uint64_t hlen;
    std::memcpy(&hlen, g->base_, 8);
    INK_CHECK(8 + hlen <= g->size_, "official: safetensors header runs past the file");
    const Json hdr = Json::parse(reinterpret_cast<const char *>(g->base_ + 8), reinterpret_cast<const char *>(g->base_ + 8 + hlen));
    const uint8_t * data0 = g->base_ + 8 + hlen;
    std::map<std::string, StTensor> st;
    for (const auto & [name, t] : hdr.obj) {
        if (name == "__metadata__") continue;
        StTensor s;
        s.dtype = t["dtype"].string();
        for (const Json & d : t["shape"].arr) s.shape.push_back(d.integer());
        const uint64_t b = uint64_t(t["data_offsets"][0].integer()), e = uint64_t(t["data_offsets"][1].integer());
        INK_CHECK(e >= b && 8 + hlen + e <= g->size_, "official: tensor " + name + " runs past the file");
        s.data = data0 + b;
        s.nbytes = size_t(e - b);
        INK_CHECK(s.nbytes == size_t(s.numel()) * dtype_bytes(s.dtype), "official: tensor " + name + " size");
        st[name] = s;
    }
    auto get = [&](const std::string & name) -> const StTensor & {
        auto it = st.find("model.llm." + name);
        INK_CHECK(it != st.end(), "official: missing tensor model.llm." + name);
        return it->second;
    };
    auto has = [&](const std::string & name) { return st.count("model.llm." + name) != 0; };
    auto shape_is = [](const StTensor & s, std::initializer_list<int64_t> sh) {
        return s.shape == std::vector<int64_t>(sh);
    };

    // ------------------------------------------------------------ building the tensors
    auto & tensors = g->tensors_;
    tensors.reserve(1024);
    auto push = [&](const std::string & gname, uint32_t type, std::initializer_list<int64_t> ne, const uint8_t * data) -> GgufTensor & {
        INK_CHECK(tensors.size() < tensors.capacity(), "official: tensor table full");   // references stay valid
        GgufTensor t;
        t.name = gname;
        t.type = type;
        int d = 0;
        for (int64_t n : ne) t.ne[d++] = n;
        t.n_dims = d;
        t.nbytes = ggml_row_bytes(type, t.ne[0]) * size_t(t.ne[1] * t.ne[2] * t.ne[3]);
        t.data = data;
        tensors.push_back(std::move(t));
        return tensors.back();
    };
    auto own = [&](size_t bytes) -> uint8_t * {
        g->owned_.emplace_back(bytes);
        return g->owned_.back().data();
    };
    auto value = [](const StTensor & s, int64_t i) -> float {
        if (s.dtype == "F32") { float f; std::memcpy(&f, s.data + 4 * i, 4); return f; }
        INK_CHECK(s.dtype == "BF16", "official: expected F32 or BF16");
        return bf16_to_f32(rd16(s.data + 2 * i));
    };
    // F32 copy, element i of the result taken from element src(i) of s
    auto f32_from = [&](const std::string & gname, const StTensor & s, std::initializer_list<int64_t> ne,
                        const std::function<int64_t(int64_t)> & src) {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        INK_CHECK(n == s.numel(), "official: " + gname + " element count");
        float * out = reinterpret_cast<float *>(own(size_t(n) * 4));
        for (int64_t i = 0; i < n; ++i) out[i] = value(s, src ? src(i) : i);
        push(gname, GGML_F32, ne, reinterpret_cast<const uint8_t *>(out));
    };
    auto f32 = [&](const std::string & gname, const std::string & sname, std::initializer_list<int64_t> ne) {
        f32_from(gname, get(sname), ne, nullptr);
    };
    // a small tensor kept as stored: BF16 in place (exact, half the bytes of F32), anything else as F32
    auto small = [&](const std::string & gname, const std::string & sname, std::initializer_list<int64_t> ne) {
        const StTensor & s = get(sname);
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        if (s.dtype != "BF16") { f32_from(gname, s, ne, nullptr); return; }
        INK_CHECK(n == s.numel(), "official: " + gname + " element count");
        push(gname, GGML_BF16, ne, s.data);
    };
    ThreadPool qpool;
    double q8_sig = 0, q8_err = 0;   // --dense-q8: energy of the BF16 weights and of the requantisation error
    // a BF16 matrix [rows][cols], used in place: ne = {cols, rows}; with --dense-q8 (q8 true) requantised to Q8_0
    auto bf16 = [&](const std::string & gname, const std::string & sname, int64_t rows, int64_t cols, bool q8 = true) {
        const StTensor & s = get(sname);
        INK_CHECK(s.dtype == "BF16" && s.shape == std::vector<int64_t>({rows, cols}), "official: " + sname + " shape/type");
        if (!opt.dense_q8 || !q8 || cols % 32) { push(gname, GGML_BF16, {cols, rows}, s.data); return; }
        const size_t rb = size_t(cols / 32) * 34;
        uint8_t * out = own(size_t(rows) * rb);
        std::vector<double> sig(static_cast<size_t>(rows)), err(static_cast<size_t>(rows));
        qpool.parallel_for(rows, [&](int64_t r) {
            double es = 0, ee = 0;
            for (int64_t b = 0; b < cols / 32; ++b) {
                float v[32], amax = 0;
                for (int i = 0; i < 32; ++i) {
                    v[i] = bf16_to_f32(rd16(s.data + 2 * (size_t(r) * cols + b * 32 + i)));
                    amax = std::max(amax, std::fabs(v[i]));
                }
                // the f16-rounded scale is what the kernels use, so the quants are rounded against it
                const uint16_t dh = f32_to_f16(amax / 127.0f);
                const float d = f16_to_f32(dh);
                uint8_t * blk = out + size_t(r) * rb + b * 34;
                std::memcpy(blk, &dh, 2);
                for (int i = 0; i < 32; ++i) {
                    const int q = d > 0 ? int(std::clamp(std::nearbyint(v[i] / d), -127.0f, 127.0f)) : 0;
                    blk[2 + i] = uint8_t(int8_t(q));
                    const double y = double(d) * q;
                    es += double(v[i]) * v[i];
                    ee += (v[i] - y) * (v[i] - y);
                }
            }
            sig[size_t(r)] = es;
            err[size_t(r)] = ee;
        }, 64);
        for (int64_t r = 0; r < rows; ++r) { q8_sig += sig[size_t(r)]; q8_err += err[size_t(r)]; }
        push(gname, GGML_Q8_0, {cols, rows}, out);
    };

    const int64_t E = c["n_routed_experts"].integer(), H = c["hidden_size"].integer(), F = c["intermediate_size"].integer();
    ThreadPool pool;
    double mx_sig = 0, mx_err = 0;   // --nvfp4-as-mxfp4: energy of the NVFP4 weights and of the requantisation error
    // an expert tensor: logical [E][rows][cols], w13 rows stored interleaved (gate r at 2r, up r at 2r + 1)
    auto experts = [&](const std::string & gname, const std::string & sname, bool w13) {
        const int64_t rows = w13 ? 2 * F : H, cols = w13 ? H : F;
        const std::string full = "model.llm." + sname;
        INK_CHECK(scheme.count(full), "official: " + full + " has no hf_quant_config.json scheme");
        const std::string & sc = scheme[full];
        const StTensor & w = get(sname);
        const StTensor & s = get(sname + "_scale");
        auto src_row = [&](int64_t r) { return w13 ? (r < F ? 2 * r : 2 * (r - F) + 1) : r; };
        if (sc == "nvfp4_nearest") {
            INK_CHECK(w.dtype == "U8" && shape_is(w, {E, rows, cols / 2}), "official: " + sname + " NVFP4 shape");
            INK_CHECK(s.dtype == "F8_E4M3" && shape_is(s, {E, rows, cols / 16}), "official: " + sname + "_scale shape");
            const StTensor & am = get(sname + "_amax");
            const StTensor & den = get(sname + "_outer_scale_denominator");
            INK_CHECK(am.dtype == "F32" && shape_is(am, {E}) && den.dtype == "F32" && shape_is(den, {1}), "official: " + sname + " global scale");
            const float d = value(den, 0);
            INK_CHECK(std::isfinite(d) && d > 0, "official: " + sname + " denominator");
            const size_t rb = ggml_row_bytes(INK_NVFP4, cols);
            uint8_t * out = own(size_t(E * rows) * rb);
            std::atomic<bool> bad{false};
            pool.parallel_for(E * rows, [&](int64_t er) {
                const int64_t e = er / rows, r = er % rows, sr = e * rows + src_row(r);
                const uint8_t * q = w.data + size_t(sr) * size_t(cols / 2);
                const uint8_t * sb = s.data + size_t(sr) * size_t(cols / 16);
                uint8_t * o = out + size_t(er) * rb;
                for (int64_t b = 0; b < cols / 16; ++b) {
                    if ((sb[b] & 0x7f) == 0x7f) bad = true;
                    o[b * 9] = sb[b];
                    std::memcpy(o + b * 9 + 1, q + b * 8, 8);
                }
            }, 256);
            INK_CHECK(!bad, "official: " + sname + "_scale has an E4M3 NaN");
            std::vector<float> gs(static_cast<size_t>(E));
            for (int64_t e = 0; e < E; ++e) {
                const float am_e = value(am, e);
                INK_CHECK(std::isfinite(am_e) && am_e >= 0, "official: " + sname + "_amax");
                gs[size_t(e)] = am_e / d;
            }
            if (!nvfp4_as_mxfp4) {
                GgufTensor & t = push(gname, INK_NVFP4, {cols, rows, E}, out);
                t.gscale = gs;
            } else {
                // OCP MX: per 32, shared exponent floor(log2(amax)) - 2 (E2M1's emax), values to the nearest E2M1
                const size_t rb4 = ggml_row_bytes(INK_MXFP4, cols);
                uint8_t * out4 = own(size_t(E * rows) * rb4);
                std::vector<double> sig(static_cast<size_t>(E * rows)), err(static_cast<size_t>(E * rows));
                pool.parallel_for(E * rows, [&](int64_t er) {
                    const uint8_t * src = out + size_t(er) * rb;
                    uint8_t * o = out4 + size_t(er) * rb4;
                    const float g = gs[size_t(er / rows)];
                    double es = 0, ee = 0;
                    for (int64_t b = 0; b < cols / 32; ++b) {
                        float v[32], amax = 0;
                        for (int h = 0; h < 2; ++h) {
                            const uint8_t * blk = src + (2 * b + h) * 9;
                            const float sc = e4m3_to_f32(blk[0]) * g;
                            for (int i = 0; i < 8; ++i) {
                                v[h * 16 + 2 * i] = kE2m1Values[blk[1 + i] & 15] * sc;
                                v[h * 16 + 2 * i + 1] = kE2m1Values[blk[1 + i] >> 4] * sc;
                            }
                        }
                        for (float x : v) amax = std::max(amax, std::fabs(x));
                        int sexp = amax > 0 ? int(std::floor(std::log2(amax))) - 2 : -127;
                        sexp = std::clamp(sexp, -127, 127);
                        const float X = std::ldexp(1.0f, sexp);
                        o[b * 17] = uint8_t(sexp + 127);
                        for (int i = 0; i < 16; ++i) {
                            const uint8_t lo = to_e2m1(v[2 * i] / X), hi = to_e2m1(v[2 * i + 1] / X);
                            o[b * 17 + 1 + i] = uint8_t(lo | (hi << 4));
                            for (int k = 0; k < 2; ++k) {
                                const float x = v[2 * i + k], y = kE2m1Values[k ? hi : lo] * X;
                                es += double(x) * x;
                                ee += double(x - y) * (x - y);
                            }
                        }
                    }
                    sig[size_t(er)] = es;
                    err[size_t(er)] = ee;
                }, 256);
                for (size_t i = 0; i < sig.size(); ++i) { mx_sig += sig[i]; mx_err += err[i]; }
                g->owned_.erase(g->owned_.end() - 2);   // the NVFP4 repack (out); moving the rest keeps out4 valid
                push(gname, INK_MXFP4, {cols, rows, E}, out4);
            }
        } else if (sc == "mxfp8_nearest") {
            INK_CHECK(w.dtype == "F8_E4M3" && shape_is(w, {E, rows, cols}), "official: " + sname + " MXFP8 shape");
            INK_CHECK(s.dtype == "U8" && shape_is(s, {E, rows, cols / 32}), "official: " + sname + "_scale shape");
            INK_CHECK(!has(sname + "_amax"), "official: MXFP8 " + sname + " has an amax");
            const size_t rb = ggml_row_bytes(INK_MXFP8, cols);
            uint8_t * out = own(size_t(E * rows) * rb);
            std::atomic<bool> bad{false};
            pool.parallel_for(E * rows, [&](int64_t er) {
                const int64_t e = er / rows, r = er % rows, sr = e * rows + src_row(r);
                const uint8_t * q = w.data + size_t(sr) * size_t(cols);
                const uint8_t * sb = s.data + size_t(sr) * size_t(cols / 32);
                uint8_t * o = out + size_t(er) * rb;
                for (int64_t b = 0; b < cols / 32; ++b) {
                    if (sb[b] == 255) bad = true;
                    o[b * 33] = sb[b];
                    std::memcpy(o + b * 33 + 1, q + b * 32, 32);
                    for (int i = 0; i < 32; ++i) if ((q[b * 32 + i] & 0x7f) == 0x7f) bad = true;
                }
            }, 256);
            INK_CHECK(!bad, "official: " + sname + " has a NaN (E4M3 weight or E8M0 scale)");
            push(gname, INK_MXFP8, {cols, rows, E}, out);
        } else {
            fail("official: " + full + ": unsupported scheme " + sc);
        }
    };

    const int64_t Q = c["num_attention_heads"].integer() * c["head_dim"].integer();
    const int64_t KV = c["num_key_value_heads"].integer() * c["head_dim"].integer();
    const int64_t nh = c["num_attention_heads"].integer(), hd = c["head_dim"].integer();
    const int64_t R = c["d_rel"].integer(), X = c["rel_extent"].integer(), K = c["sconv_kernel_size"].integer();
    const int64_t V = c["vocab_size"].integer(), G = loop["gate_rank"].integer();
    const int64_t core0 = loop["core_start"].integer(), core1 = loop["core_end"].integer();

    bf16("token_embd.weight", "embed.weight", V, H, false);   // a row a token: nothing to gain
    f32("token_embd_norm.weight", "embed_norm.weight", {H});
    bf16("output.weight", "unembed.weight", V, H);
    f32("output_norm.weight", "norm.weight", {H});
    f32("output_res_query.weight", "attn_res.output_query", {H});

    for (int il = 0; il < n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const std::string l = "layers." + std::to_string(il) + ".";
        bf16(b + "attn_q.weight", l + "attn.wq_du.weight", Q, H);
        bf16(b + "attn_k.weight", l + "attn.wk_dv.weight", KV, H);
        bf16(b + "attn_v.weight", l + "attn.wv_dv.weight", KV, H);
        bf16(b + "attn_output.weight", l + "attn.wo_ud.weight", H, Q);
        bf16(b + "attn_gate.weight", l + "attn.gate_attn.weight", Q, H);
        bf16(b + "attn_rel.weight", l + "attn.wr_du.weight", R * nh, H);
        bf16(b + "attn_sink_proj.weight", l + "attn.attn_sink_proj.weight", nh, H);
        f32(b + "attn_q_clip.weight", l + "attn.q_l2_clip.scale", {hd, nh});
        f32(b + "attn_rel_clip.weight", l + "attn.rel_l2_clip.scale", {R, nh});
        // rel_logits_proj.proj [R][X] -> [X][R]
        f32_from(b + "attn_rel_bias.weight", get(l + "attn.rel_logits_proj.proj"), {R, X},
                 [&](int64_t i) { const int64_t d = i / R, k = i % R; return k * X + d; });
        f32(b + "attn_post_conv.weight", l + "attn_sconv.weight", {K, H});
        f32(b + "ffn_post_conv.weight", l + "mlp_sconv.weight", {K, H});
        if (swa[il]) {
            f32(b + "attn_k_conv.weight", l + "attn.k_sconv.weight", {K, KV});
            f32(b + "attn_v_conv.weight", l + "attn.v_sconv.weight", {K, KV});
            f32(b + "attn_norm.weight", l + "attn_norm.weight", {H});
        } else {
            // static_w [K][C], flipped along K and transposed: out[c][t] = static_w[K - 1 - t][c]
            for (const char * kvn : {"k", "v"}) {
                const StTensor & sw = get(l + "attn." + kvn + "_sconv.static_w");
                INK_CHECK(shape_is(sw, {K, KV}), "official: static_w shape");
                f32_from(b + "attn_" + kvn + "_conv.weight", sw, {K, KV},
                         [&](int64_t i) { const int64_t ch = i / K, t = i % K; return (K - 1 - t) * KV + ch; });
                bf16(b + "attn_" + kvn + "_conv_proj.weight", l + "attn." + kvn + "_sconv.weight_proj", K * c["num_key_value_heads"].integer(), H);
            }
            f32(b + "attn_q_inp_norm.weight", l + "q_input_norm.weight", {H});
            f32(b + "attn_k_inp_norm.weight", l + "k_input_norm.weight", {H});
            f32(b + "attn_v_inp_norm.weight", l + "v_input_norm.weight", {H});
        }
        if (il > 0) {
            const StTensor & aq = get("attn_res.attn_queries." + std::to_string(il - 1));
            if (aq.shape.size() == 1) f32_from(b + "attn_res_query.weight", aq, {H}, nullptr);
            else f32_from(b + "attn_res_query.weight", aq, {H, aq.shape[0]}, nullptr);
        }
        f32(b + "ffn_res_query.weight", "attn_res.mlp_queries." + std::to_string(il), {H});
        f32(b + "ffn_norm.weight", l + "mlp_norm.weight", {H});
        small(b + "ffn_gate_inp.weight", l + "mlp.gate.weight", {H, E});
        f32(b + "exp_probs_b.bias", l + "mlp.gate.bias", {E});
        experts(b + "ffn_gate_up_exps.weight", l + "mlp.experts.w13_weight", true);
        experts(b + "ffn_down_exps.weight", l + "mlp.experts.w2_weight", false);
        if (il >= core0 && il < core1) {
            static const char * names[4][2] = {{"q", "attn"}, {"k", "k"}, {"v", "v"}, {"ffn", "mlp"}};
            for (const auto & n : names) {
                const std::string gn = b + "loop_" + n[0] + "_ctrl_", sn = l + "controllers." + n[1] + ".";
                small(gn + "down.weight", sn + "down_weight", {2 * H, G});
                small(gn + "gain.weight", sn + "gain_weight", {G, H});
                small(gn + "forget.weight", sn + "forget_weight", {G, H});
            }
            // the four message queries of core layer core0 + i: [q[2i], kv[2i], kv[2i+1], q[2i+1]]
            const StTensor & q = get("middle_cycle_cross_pass_queries");
            const StTensor & kq = get("middle_cycle_cross_pass_kv_queries");
            INK_CHECK(shape_is(q, {2 * (core1 - core0), H}) && shape_is(kq, {2 * (core1 - core0), H}), "official: cross-pass queries");
            const int64_t i = il - core0;
            const StTensor * srcs[4] = {&q, &kq, &kq, &q};
            const int64_t rows[4] = {2 * i, 2 * i, 2 * i + 1, 2 * i + 1};
            float * out = reinterpret_cast<float *>(own(size_t(4 * H) * 4));
            for (int j = 0; j < 4; ++j) for (int64_t h = 0; h < H; ++h) out[j * H + h] = value(*srcs[j], rows[j] * H + h);
            push(b + "loop_msg_query.weight", GGML_F32, {H, 4}, reinterpret_cast<const uint8_t *>(out));
        }
    }
    if (nvfp4_as_mxfp4) {
        std::fprintf(stderr, "official: NVFP4 experts requantised to MXFP4, SQNR of the added error %.2f dB\n",
                     10.0 * std::log10(mx_sig / std::max(mx_err, 1e-300)));
    }
    if (opt.dense_q8) {
        std::fprintf(stderr, "official: BF16 attention and output requantised to Q8_0, SQNR of the added error %.2f dB\n",
                     10.0 * std::log10(q8_sig / std::max(q8_err, 1e-300)));
    }
    for (size_t i = 0; i < tensors.size(); ++i) g->index_[tensors[i].name] = i;
    return g;
}

} // namespace ink
