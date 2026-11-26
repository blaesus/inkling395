// The official drafter (mtp.safetensors), on the CPU: vLLM / SGLang call it DSpark. A three-layer dense
// transformer runs once over a block of 8 rows, the anchor token's embedding then 7 mask embeddings, attending
// bidirectionally to itself and to context K/V made from the target's features of every committed token; a small
// recurrent head then picks the 7 drafts left to right, each conditioned on the one before. Written from vLLM's
// vllm/models/inkling2/nvidia/dspark.py and ops/dspark.py (commit abb8194d); f32 math, without the reference's
// bf16 rounding of intermediates. docs/model.md has the equations.
#pragma once

#include "common.h"
#include "model.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ink {

constexpr int kDraftBlock = 8;                              // anchor + 7 masks; 7 drafts a step

// mtp.safetensors read whole (every tensor BF16), with its config.json checked against what is built here
class DraftFile {
public:
    explicit DraftFile(const std::string & path);
    // a tensor's data, its shape checked
    const uint16_t * get(const std::string & name, std::initializer_list<int64_t> shape) const;
    float alpha[4][kDraftTaps];   // softmax of fuse_weight: a row a consumer (layers 0..2, then the recurrent head)

private:
    std::string file_;
    std::map<std::string, std::pair<std::vector<int64_t>, const uint16_t *>> t_;
};

// the drafter's sizes
constexpr int kDLayers = 3;
constexpr int kDFf = 9216;
constexpr int kDWindow = 1024;   // local layers see the block and the 1024 positions before it
constexpr int kDRank = 256;
constexpr bool kDLocal[kDLayers] = {true, false, true};

class CpuDraft {
public:
    // target: the model whose embedding and output head the drafter shares; path: mtp.safetensors (config.json
    // beside it is checked against the shapes assumed here)
    CpuDraft(const Model & target, const std::string & path, int max_ctx, ThreadPool & pool);
    ~CpuDraft();
    // the target's features of the committed token at pos: taps[t * kEmbd ...], t = visit 5, 23, 41 inputs and
    // the final-norm output. Positions are committed in order; a later commit at a position overwrites it.
    void commit(int pos, const float * taps);
    // the 7 tokens drafted to follow anchor, which is to be fed at anchor_pos (the last committed position + 1)
    std::vector<int> draft(int anchor, int anchor_pos);
    // of the last draft (for --draft-compare): the block's final hidden rows [8][kEmbd], and each step's logits
    const std::vector<float> & last_hidden() const;
    const std::vector<float> & last_logits(int step) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
