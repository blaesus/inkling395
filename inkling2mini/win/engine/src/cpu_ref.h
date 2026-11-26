// The CPU reference: Inkling 2 Mini's forward pass written directly from the model's math, one token at a
// time, f32 activations against weights dequantised per block, an f16 KV cache. It is slow (it reads 4 GB a
// token on the CPU) and exists to check the GPU engine op by op, and itself against llama.cpp.
#pragma once

#include "common.h"
#include "model.h"

#include <functional>

namespace ink {

// called with every named intermediate: (name, visit index or -1, data, element count)
using Trace = std::function<void(const char *, int, const float *, int)>;

class CpuRef {
public:
    CpuRef(const Model & m, int max_ctx, ThreadPool & pool);

    void reset();
    int pos() const { return pos_; }
    // run token at the next position; logits gets kVocab values (softcapped, unpadded)
    void step(int token, std::vector<float> & logits, const Trace & trace = {});

private:
    using Vec = std::vector<float>;

    void matvec(const W & w, const float * x, float * y, int n_in, int n_out, size_t byte_offset = 0);
    Vec mix(const std::vector<const Vec *> & states, const float * queries, int n_queries);
    Vec control(const Vec & cur, const Vec & msg, const Layer & L, int c);
    Vec convolve(const Vec & cur, const W & w, const float * dyn, int n_dyn_heads, int slot, int offset);
    Vec layer(const Visit & v, int ip, const Vec & cur, std::vector<Vec> & blocks, const Vec * msgs, const Trace & tr, int vi);
    Vec moe(const Layer & L, const Vec & x, const Trace & tr, int vi);

    const Model & m_;
    ThreadPool & pool_;
    int max_ctx_;
    int pos_ = 0;
    // per cache slot
    std::vector<std::vector<uint16_t>> k_, v_;     // full: [max_ctx][kKvDim]; SWA: ring [kWindow][kKvDim]
    std::vector<std::vector<float>> conv_;        // [kConvChannels][kConv - 1]
    std::array<bool, kVisits> slot_swa_{};
};

} // namespace ink
