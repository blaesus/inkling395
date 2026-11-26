// The prompt step: the host writes the chunk's first position, its token count and its tokens before each submit.
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PStep { uint pos0; uint n; uint pad0; uint pad1; uint tokens[]; };

// 1 + alpha * log(max(1, (pos + 1) / floor)), as the host computes it for decode
float tau_at(uint pos, float alpha, float floor_) {
    return alpha * log(max(1.0, float(pos + 1u) / floor_)) + 1.0;
}
