// The GPU engine: the same forward pass as cpu_ref, on the Radeon 8060S through Vulkan compute.
#pragma once

#include "cpu_ref.h"
#include "model.h"

#include <memory>

namespace ink {

class Engine {
public:
    // profile: GPU timestamps at every stage, summed per kernel group; report() prints them
    Engine(const Model & m, int max_ctx, bool profile = false);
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
    // run a prompt at the next positions, in chunks (batched matmuls); logits gets the last token's
    void prefill(const std::vector<int> & tokens, std::vector<float> & logits);
    // after a prefill: the last chunk's layer outputs (l_out) and expert ids (moe_ids), per visit and row
    using Trace2 = std::function<void(const char * name, int visit, int row, const float * data, int n)>;
    void prefill_debug(const Trace2 & tr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
