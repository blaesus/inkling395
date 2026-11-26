// Inkling 2 Mini as this engine sees it: the hyperparameters from the GGUF, every tensor bound by role,
// and the visit schedule that unrolls the loop. Everything here is specialised to inkling2_loop; a file of
// another architecture or with other shapes is refused, not guessed at.
#pragma once

#include "gguf.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace ink {

// The shapes this engine is written for. Model::load checks every one against the file.
constexpr int kEmbd        = 2304;
constexpr int kLayers      = 24;          // physical layers
constexpr int kHeads       = 24;
constexpr int kHeadsKv     = 8;
constexpr int kHeadDim     = 128;
constexpr int kQDim        = kHeads * kHeadDim;      // 3072
constexpr int kKvDim       = kHeadsKv * kHeadDim;    // 1024
constexpr int kRel         = 16;          // relative-position features per head
constexpr int kExtent      = 1024;        // relative-bias table rows (full and SWA layers alike)
constexpr int kWindow      = 1024;        // sliding window
constexpr int kConv        = 4;           // short-convolution taps
constexpr int kExperts     = 128;
constexpr int kExpertsUsed = 8;
constexpr int kFf          = 1152;        // expert intermediate size
constexpr int kVocabPadded = 201024;
constexpr int kVocab       = 200058;
constexpr int kBlock       = 6;           // layers per attention-residual block
constexpr int kLoopStart   = 6;
constexpr int kLoopEnd     = 18;
constexpr int kLoopLen     = kLoopEnd - kLoopStart;  // 12
constexpr int kPasses      = 3;
constexpr int kGateRank    = 64;
constexpr int kVisits      = kLayers + (kPasses - 1) * kLoopLen;   // 48 layer visits, each with its own caches
constexpr int kCtrl        = 4;           // loop controllers: q, k, v, ffn

// the convolution history of a visit: K, V, attention output and FFN output channels, kConv - 1 steps each
constexpr int kConvOffK    = 0;
constexpr int kConvOffV    = kKvDim;
constexpr int kConvOffAttn = 2 * kKvDim;
constexpr int kConvOffFfn  = 2 * kKvDim + kEmbd;
constexpr int kConvChannels = 2 * kKvDim + 2 * kEmbd;   // 6656
// what the official drafter (mtp.safetensors) reads of the target: the inputs of visits 5, 23, 41, then the
// final-norm output
constexpr int kDraftTaps = 4;
constexpr int kDraftTapVisits[kDraftTaps - 1] = {5, 23, 41};

struct HParams {
    float rms_eps        = 1e-6f;
    float qk_clip        = 0;
    float rel_clip       = 0;
    float log_floor      = 0;
    float log_alpha      = 0;
    float situ_beta      = 0;
    float situ_lin_beta  = 0;
    float route_scale    = 0;
    float logit_softcap  = 0;
    uint32_t eos         = 0;
    std::array<bool, kLayers> swa{};
};

// one tensor of the file, by role
struct W {
    const GgufTensor * t = nullptr;
    explicit operator bool() const { return t != nullptr; }
    uint32_t type() const { return t->type; }
    const uint8_t * data() const { return t->data; }
    size_t row_bytes() const { return t->row_bytes(); }
};

struct Layer {
    bool swa = true;
    // attention
    W wq, wk, wv, wo, wgate, wrel, wsink;
    W q_clip, rel_clip, rel_bias;              // [128,24], [16,24], [16,1024] f32
    W k_conv, v_conv, attn_post_conv, ffn_post_conv;
    W attn_norm;                               // SWA layers
    W q_inp_norm, k_inp_norm, v_inp_norm;      // full-attention layers
    W k_conv_proj, v_conv_proj;                // full-attention layers: input-dependent taps
    W attn_res_query;                          // [2304, 1 or 3], absent in layer 0
    W ffn_res_query;
    // MoE
    W ffn_norm, gate_inp, exp_probs_b, gate_up_exps, down_exps;
    // loop controllers, core layers only
    W msg_query;                               // [2304, 4]
    std::array<W, kCtrl> ctrl_down, ctrl_gain, ctrl_forget;
};

// One step of the unrolled schedule: physical layer, cache slot, pass.
struct Visit {
    int layer;      // physical layer 0..23
    int slot;       // cache slot 0..47
    int pass;       // 0 outside the core
};

class Model {
public:
    // a GGUF file, or the official checkpoint's directory (optionally with its NVFP4 experts requantised to MXFP4)
    explicit Model(const std::string & path, const OfficialOptions & o = {});

    const Gguf & file() const { return *gguf_; }
    HParams hp;
    W tok_embd, tok_norm, output, output_norm, output_res_query;
    std::array<Layer, kLayers> layers;

    // the schedule: prelude 0..5, then the core 6..17 three times, then the coda 18..23
    static std::vector<Visit> schedule();

private:
    std::unique_ptr<Gguf> gguf_;
};

} // namespace ink
