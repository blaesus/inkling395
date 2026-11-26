// The GPU engine: the same forward pass as cpu_ref, on the Radeon 8060S through Vulkan compute.
#pragma once

#include "cpu_ref.h"
#include "model.h"

#include <memory>

namespace ink {

class Engine {
public:
    Engine(const Model & m, int max_ctx);
    ~Engine();
    void reset();
    // run token at the next position; logits gets kVocab values. With a trace, every intermediate the
    // CPU reference names is read back after the step (slow; for --check only).
    void step(int token, std::vector<float> & logits, const Trace & trace = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ink
