#include "model.h"
#include "common.h"

#include <filesystem>

namespace ink {

namespace {

std::string blk(int il, const char * name) { return "blk." + std::to_string(il) + "." + name; }

W bind(const Gguf & g, const std::string & name, std::initializer_list<int64_t> ne, std::initializer_list<uint32_t> types) {
    const GgufTensor & t = g.get(name);
    int d = 0;
    for (int64_t n : ne) {
        INK_CHECK(t.ne[d] == n, "model: tensor " + name + " dimension " + std::to_string(d) + " is " +
                                std::to_string(t.ne[d]) + ", expected " + std::to_string(n));
        ++d;
    }
    for (; d < 4; ++d) INK_CHECK(t.ne[d] == 1, "model: tensor " + name + " has an unexpected dimension");
    bool ok = false;
    for (uint32_t ty : types) ok |= t.type == ty;
    INK_CHECK(ok, "model: tensor " + name + " has type " + ggml_type_name(t.type));
    return W{&t};
}

W bind_opt(const Gguf & g, const std::string & name, std::initializer_list<int64_t> ne, std::initializer_list<uint32_t> types) {
    return g.find(name) ? bind(g, name, ne, types) : W{};
}

// matrices: the GGUF's quants, or the official checkpoint's BF16 (dense) and NVFP4 / MXFP8 (experts)
constexpr std::initializer_list<uint32_t> kQuant = {GGML_Q8_0, GGML_IQ4_NL, GGML_BF16};
constexpr std::initializer_list<uint32_t> kExpert = {GGML_Q8_0, GGML_IQ4_NL, INK_NVFP4, INK_MXFP8, INK_MXFP4};
constexpr std::initializer_list<uint32_t> kTable = {GGML_Q8_0, GGML_BF16};
constexpr std::initializer_list<uint32_t> kF32   = {GGML_F32};
constexpr std::initializer_list<uint32_t> kSmall = {GGML_F32, GGML_BF16};   // the official file's BF16 kept as is

} // namespace

std::vector<Visit> Model::schedule() {
    std::vector<Visit> v;
    for (int il = 0; il < kLoopStart; ++il) v.push_back({il, il, 0});
    for (int pass = 0; pass < kPasses; ++pass) {
        for (int ip = kLoopStart; ip < kLoopEnd; ++ip) {
            const int slot = pass == 0 ? ip : kLayers + (pass - 1) * kLoopLen + (ip - kLoopStart);
            v.push_back({ip, slot, pass});
        }
    }
    for (int il = kLoopEnd; il < kLayers; ++il) v.push_back({il, il, 0});
    return v;
}

Model::Model(const std::string & path, const OfficialOptions & o)
    : gguf_(std::filesystem::is_directory(path) ? load_official(path, o) : std::make_unique<Gguf>(path)) {
    INK_CHECK((!o.nvfp4_as_mxfp4 && !o.dense_q8) || std::filesystem::is_directory(path),
              "model: --nvfp4-as-mxfp4 and --dense-q8 need the official checkpoint");
    const Gguf & g = *gguf_;
    const std::string a = "inkling2_loop.";
    INK_CHECK(g.str("general.architecture") == "inkling2_loop", "model: not an inkling2_loop file");

    auto expect = [&](const std::string & key, int64_t v) {
        INK_CHECK(g.i64(a + key) == v, "model: " + key + " is " + std::to_string(g.i64(a + key)) +
                                       ", this engine is built for " + std::to_string(v));
    };
    expect("block_count", kLayers);
    expect("embedding_length", kEmbd);
    expect("expert_count", kExperts);
    expect("expert_used_count", kExpertsUsed);
    expect("expert_feed_forward_length", kFf);
    expect("attention.key_length", kHeadDim);
    expect("attention.value_length", kHeadDim);
    expect("vocab_size", kVocabPadded);
    expect("vocab_size_unpadded", kVocab);
    expect("attention.sliding_window", kWindow);
    expect("attention.relative_length", kRel);
    expect("attention.relative_extent", kExtent);
    expect("shortconv.l_cache", kConv);
    expect("attn_res.block_size", kBlock);
    expect("loop.start", kLoopStart);
    expect("loop.end", kLoopEnd);
    expect("loop.count", kPasses);
    expect("loop.gate_rank", kGateRank);
    INK_CHECK(!g.has(a + "loop.varying") || !g.boolean(a + "loop.varying"), "model: a varying loop is not supported");
    for (int64_t h : g.arr_i64(a + "attention.head_count")) INK_CHECK(h == kHeads, "model: head count");
    for (int64_t h : g.arr_i64(a + "attention.head_count_kv")) INK_CHECK(h == kHeadsKv, "model: kv head count");

    hp.rms_eps       = float(g.f64(a + "attention.layer_norm_rms_epsilon"));
    hp.qk_clip       = float(g.f64(a + "attention.qk_clip"));
    hp.rel_clip      = float(g.f64(a + "attention.relative_clip"));
    hp.log_floor     = float(g.f64(a + "attention.log_scale_floor"));
    hp.log_alpha     = float(g.f64(a + "attention.log_scale_alpha"));
    hp.situ_beta     = float(g.f64(a + "activation.situ_beta"));
    hp.situ_lin_beta = float(g.f64(a + "activation.situ_linear_beta"));
    hp.route_scale   = float(g.f64(a + "expert_weights_scale"));
    hp.logit_softcap = float(g.f64(a + "final_logit_softcapping"));
    hp.eos           = uint32_t(g.u64("tokenizer.ggml.eos_token_id"));
    const std::vector<bool> pattern = g.arr_bool(a + "attention.sliding_window_pattern");
    INK_CHECK(pattern.size() == kLayers, "model: sliding window pattern length");
    for (int il = 0; il < kLayers; ++il) hp.swa[il] = pattern[il];
    // the loop core must start and end on block boundaries, as llama.cpp checks
    static_assert(kLoopStart % kBlock == 0 && kLoopEnd % kBlock == 0);

    tok_embd         = bind(g, "token_embd.weight", {kEmbd, kVocabPadded}, kTable);
    tok_norm         = bind(g, "token_embd_norm.weight", {kEmbd}, kF32);
    output           = bind(g, "output.weight", {kEmbd, kVocabPadded}, kTable);
    output_norm      = bind(g, "output_norm.weight", {kEmbd}, kF32);
    output_res_query = bind(g, "output_res_query.weight", {kEmbd}, kF32);

    for (int il = 0; il < kLayers; ++il) {
        Layer & L = layers[il];
        L.swa = hp.swa[il];
        L.wq       = bind(g, blk(il, "attn_q.weight"), {kEmbd, kQDim}, kQuant);
        L.wk       = bind(g, blk(il, "attn_k.weight"), {kEmbd, kKvDim}, kQuant);
        L.wv       = bind(g, blk(il, "attn_v.weight"), {kEmbd, kKvDim}, kQuant);
        L.wo       = bind(g, blk(il, "attn_output.weight"), {kQDim, kEmbd}, kQuant);
        L.wgate    = bind(g, blk(il, "attn_gate.weight"), {kEmbd, kQDim}, kQuant);
        L.wrel     = bind(g, blk(il, "attn_rel.weight"), {kEmbd, kRel * kHeads}, kQuant);
        L.wsink    = bind(g, blk(il, "attn_sink_proj.weight"), {kEmbd, kHeads}, kQuant);
        L.q_clip   = bind(g, blk(il, "attn_q_clip.weight"), {kHeadDim, kHeads}, kF32);
        L.rel_clip = bind(g, blk(il, "attn_rel_clip.weight"), {kRel, kHeads}, kF32);
        L.rel_bias = bind(g, blk(il, "attn_rel_bias.weight"), {kRel, kExtent}, kF32);
        L.k_conv   = bind(g, blk(il, "attn_k_conv.weight"), {kConv, kKvDim}, kF32);
        L.v_conv   = bind(g, blk(il, "attn_v_conv.weight"), {kConv, kKvDim}, kF32);
        L.attn_post_conv = bind(g, blk(il, "attn_post_conv.weight"), {kConv, kEmbd}, kF32);
        L.ffn_post_conv  = bind(g, blk(il, "ffn_post_conv.weight"), {kConv, kEmbd}, kF32);
        if (L.swa) {
            L.attn_norm = bind(g, blk(il, "attn_norm.weight"), {kEmbd}, kF32);
        } else {
            L.q_inp_norm  = bind(g, blk(il, "attn_q_inp_norm.weight"), {kEmbd}, kF32);
            L.k_inp_norm  = bind(g, blk(il, "attn_k_inp_norm.weight"), {kEmbd}, kF32);
            L.v_inp_norm  = bind(g, blk(il, "attn_v_inp_norm.weight"), {kEmbd}, kF32);
            L.k_conv_proj = bind(g, blk(il, "attn_k_conv_proj.weight"), {kEmbd, kConv * kHeadsKv}, kQuant);
            L.v_conv_proj = bind(g, blk(il, "attn_v_conv_proj.weight"), {kEmbd, kConv * kHeadsKv}, kQuant);
        }
        if (il > 0) {
            if (L.swa) L.attn_res_query = bind(g, blk(il, "attn_res_query.weight"), {kEmbd}, kF32);
            else       L.attn_res_query = bind(g, blk(il, "attn_res_query.weight"), {kEmbd, 3}, kF32);
        } else {
            INK_CHECK(!g.find(blk(il, "attn_res_query.weight")), "model: layer 0 has an attention-residual query");
        }
        L.ffn_res_query = bind(g, blk(il, "ffn_res_query.weight"), {kEmbd}, kF32);
        L.ffn_norm      = bind(g, blk(il, "ffn_norm.weight"), {kEmbd}, kF32);
        L.gate_inp      = bind(g, blk(il, "ffn_gate_inp.weight"), {kEmbd, kExperts}, kSmall);
        L.exp_probs_b   = bind_opt(g, blk(il, "exp_probs_b.bias"), {kExperts}, kF32);
        L.gate_up_exps  = bind(g, blk(il, "ffn_gate_up_exps.weight"), {kEmbd, 2 * kFf, kExperts}, kExpert);
        L.down_exps     = bind(g, blk(il, "ffn_down_exps.weight"), {kFf, kEmbd, kExperts}, kExpert);

        if (il >= kLoopStart && il < kLoopEnd) {
            static const char * names[kCtrl] = {"q", "k", "v", "ffn"};
            L.msg_query = bind(g, blk(il, "loop_msg_query.weight"), {kEmbd, kCtrl}, kF32);
            for (int c = 0; c < kCtrl; ++c) {
                const std::string n = std::string("loop_") + names[c] + "_ctrl_";
                L.ctrl_down[c]   = bind(g, blk(il, (n + "down.weight").c_str()), {2 * kEmbd, kGateRank}, kSmall);
                L.ctrl_gain[c]   = bind(g, blk(il, (n + "gain.weight").c_str()), {kGateRank, kEmbd}, kSmall);
                L.ctrl_forget[c] = bind(g, blk(il, (n + "forget.weight").c_str()), {kGateRank, kEmbd}, kSmall);
            }
        }
    }
}

} // namespace ink
