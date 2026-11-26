// The GPU engine: the same forward pass as cpu_ref, on the Radeon 8060S through Vulkan compute.
#pragma once

#include "cpu_ref.h"
#include "model.h"

#include <memory>

namespace ink {

class Engine {
public:
    // profile: GPU timestamps at every stage, summed per kernel group; report() prints them
    // draft: the official drafter's weights (mtp.safetensors), to run it on the GPU (draft())
    // rewind: positions beyond the window that the windowed layers' rings keep, so that restore can go back
    // that far (each costs 160 KB)
    Engine(const Model & m, int max_ctx, bool profile = false, const std::string & draft = "", int rewind = 0);
    int position() const;      // the next position
    int max_context() const;
    bool has_draft() const;
    // the state beside the KV caches (the convolution histories, 3.8 MB) at the current position. Restoring one
    // goes back to its position, the KV past it dropped, as long as the windowed rings still hold what it needs
    // (can_restore: no more than kChunk + rewind positions back).
    struct Snapshot { int pos = -1; std::vector<uint8_t> conv; };
    void snapshot(Snapshot & s);
    bool can_restore(const Snapshot & s) const;
    void restore(const Snapshot & s);
    void report();
    ~Engine();
    void reset();
    // run token at the next position; logits gets kVocab values. With a trace, every intermediate the
    // CPU reference names is read back after the step (slow; for --check only).
    void step(int token, std::vector<float> & logits, const Trace & trace = {});
    // step split in two, so the host can work while the GPU runs: submit starts token at the next position,
    // wait blocks until it is done and fills logits. Nothing else may be called in between.
    void submit(int token);
    void wait(std::vector<float> & logits);
    // the drafter's features of a token at pos: [kDraftTaps][kEmbd], the visit 5, 23, 41 inputs, then the
    // final-norm output
    using Taps = std::function<void(int pos, const float * taps)>;
    // run a prompt at the next positions, in chunks (batched matmuls); logits gets the last token's, and taps
    // (if given) every token's features
    void prefill(const std::vector<int> & tokens, std::vector<float> & logits, const Taps & taps = {});
    // speculative decoding's verify pass: tokens (1 to 8: the last committed token's successor, then drafts)
    // at the next positions as one block. argmax[i] is the greedy token after tokens[i]. The position does not
    // move until accept, which must come before anything else.
    void verify(const std::vector<int> & tokens, std::vector<int> & argmax);
    // keep the first k tokens of the last verify (1 <= k <= its count): the position moves by k and the
    // convolution histories go back to after token k - 1; taps (if given) gets each kept token's features
    void accept(int k, const Taps & taps = {});
    // the last verify's logits of row i, kVocab values (until the next verify)
    const float * verify_logits(int row) const;
    // the drafter (loaded at construction): the width - 1 tokens it proposes after anchor, which is to go at the
    // next position. Its context comes from every prefilled or accepted token.
    void draft(int anchor, int width, std::vector<int> & drafts);
    // after draft (for --draft-compare): the block's final hidden rows [8][kEmbd]
    void draft_hidden(std::vector<float> & h);
    // after a prefill: the last chunk's layer outputs (l_out) and expert ids (moe_ids), per visit and row
    using Trace2 = std::function<void(const char * name, int visit, int row, const float * data, int n)>;
    void prefill_debug(const Trace2 & tr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
