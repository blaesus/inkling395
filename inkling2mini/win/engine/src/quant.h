// The weight formats of the file, dequantised exactly as ggml defines them:
//   Q8_0   block of 32: f16 d, int8 q[32];             w[i] = d * q[i]
//   IQ4_NL block of 32: f16 d, uint8 qs[16];           w[i] = d * kv[qs[i] & 15], w[i + 16] = d * kv[qs[i] >> 4]
//   F32    plain
// The CPU reference dots a row against f32 activations in f32, block by block.
#pragma once

#include "common.h"
#include "gguf.h"

namespace ink {

inline constexpr int8_t kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// dequantise one row of n elements to f32
inline void dequant_row(uint32_t type, const uint8_t * row, float * out, int64_t n) {
    switch (type) {
        case GGML_F32:
            std::memcpy(out, row, size_t(n) * 4);
            return;
        case GGML_Q8_0:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 34;
                const float d = f16_to_f32(rd16(blk));
                const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * float(q[i]);
            }
            return;
        case GGML_IQ4_NL:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 18;
                const float d = f16_to_f32(rd16(blk));
                const uint8_t * qs = blk + 2;
                for (int i = 0; i < 16; ++i) {
                    out[b * 32 + i]      = d * float(kIq4nlValues[qs[i] & 15]);
                    out[b * 32 + i + 16] = d * float(kIq4nlValues[qs[i] >> 4]);
                }
            }
            return;
        default:
            fail("dequant_row: unsupported type");
    }
}

// dot of one row with x, f32 accumulation per block, then summed in f32
inline float dot_row(uint32_t type, const uint8_t * row, const float * x, int64_t n) {
    float acc = 0.0f;
    switch (type) {
        case GGML_F32: {
            const float * w = reinterpret_cast<const float *>(row);
            for (int64_t i = 0; i < n; ++i) acc += w[i] * x[i];
            return acc;
        }
        case GGML_Q8_0:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 34;
                const float d = f16_to_f32(rd16(blk));
                const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2);
                const float * xb = x + b * 32;
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += float(q[i]) * xb[i];
                acc += d * s;
            }
            return acc;
        case GGML_IQ4_NL:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 18;
                const float d = f16_to_f32(rd16(blk));
                const uint8_t * qs = blk + 2;
                const float * xb = x + b * 32;
                float s = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    s += float(kIq4nlValues[qs[i] & 15]) * xb[i];
                    s += float(kIq4nlValues[qs[i] >> 4]) * xb[i + 16];
                }
                acc += d * s;
            }
            return acc;
        default:
            fail("dot_row: unsupported type");
    }
}

} // namespace ink
