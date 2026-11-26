// The weight formats of the file, dequantised exactly as ggml defines them:
//   Q8_0   block of 32: f16 d, int8 q[32];             w[i] = d * q[i]
//   IQ4_NL block of 32: f16 d, uint8 qs[16];           w[i] = d * kv[qs[i] & 15], w[i + 16] = d * kv[qs[i] >> 4]
//   F32    plain
//   BF16   plain, the top half of an f32
//   NVFP4  block of 16 (load_official's repack): E4M3 scale, uint8 qs[8]; w[2i] = s * e2m1[qs[i] & 15],
//          w[2i+1] = s * e2m1[qs[i] >> 4], all times the tensor's per-expert gscale, which the caller applies
//   MXFP8  block of 32: E8M0 scale x, E4M3 q[32]; w[i] = 2^(x - 127) * e4m3(q[i])
//   MXFP4  block of 32: E8M0 scale x, uint8 qs[16]; w[2i] = 2^(x - 127) * e2m1[qs[i] & 15], w[2i+1] the high nibble
// The CPU reference dots a row against f32 activations in f32, block by block.
#pragma once

#include "common.h"
#include "gguf.h"

#include <array>
#include <cmath>

namespace ink {

inline constexpr int8_t kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline uint16_t rd16(const uint8_t * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

inline constexpr float kE2m1Values[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

inline float bf16_to_f32(uint16_t h) { const uint32_t b = uint32_t(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }

// OCP E4M3 (FN): no infinities, 0x7f/0xff are NaN (load_official refuses those)
inline float e4m3_to_f32(uint8_t c) {
    const int e = (c & 0x7f) >> 3, m = c & 7;
    const float v = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return c & 0x80 ? -v : v;
}

inline const float * e4m3_table() {
    static const auto t = [] { std::array<float, 256> a{}; for (int c = 0; c < 256; ++c) a[c] = e4m3_to_f32(uint8_t(c)); return a; }();
    return t.data();
}

inline float e8m0_to_f32(uint8_t x) { return std::ldexp(1.0f, int(x) - 127); }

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
        case GGML_BF16:
            for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(rd16(row + 2 * i));
            return;
        case INK_NVFP4:
            for (int64_t b = 0; b < n / 16; ++b) {
                const uint8_t * blk = row + b * 9;
                const float d = e4m3_to_f32(blk[0]);
                for (int i = 0; i < 8; ++i) {
                    out[b * 16 + 2 * i]     = d * kE2m1Values[blk[1 + i] & 15];
                    out[b * 16 + 2 * i + 1] = d * kE2m1Values[blk[1 + i] >> 4];
                }
            }
            return;
        case INK_MXFP8:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 33;
                const float d = e8m0_to_f32(blk[0]);
                const float * e4 = e4m3_table();
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * e4[blk[1 + i]];
            }
            return;
        case INK_MXFP4:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 17;
                const float d = e8m0_to_f32(blk[0]);
                for (int i = 0; i < 16; ++i) {
                    out[b * 32 + 2 * i]     = d * kE2m1Values[blk[1 + i] & 15];
                    out[b * 32 + 2 * i + 1] = d * kE2m1Values[blk[1 + i] >> 4];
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
        case GGML_BF16:
            for (int64_t i = 0; i < n; ++i) acc += bf16_to_f32(rd16(row + 2 * i)) * x[i];
            return acc;
        case INK_NVFP4:
            for (int64_t b = 0; b < n / 16; ++b) {
                const uint8_t * blk = row + b * 9;
                const float * xb = x + b * 16;
                float s = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    s += kE2m1Values[blk[1 + i] & 15] * xb[2 * i];
                    s += kE2m1Values[blk[1 + i] >> 4] * xb[2 * i + 1];
                }
                acc += e4m3_to_f32(blk[0]) * s;
            }
            return acc;
        case INK_MXFP8:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 33;
                const float * xb = x + b * 32;
                float s = 0.0f;
                const float * e4 = e4m3_table();
                for (int i = 0; i < 32; ++i) s += e4[blk[1 + i]] * xb[i];
                acc += e8m0_to_f32(blk[0]) * s;
            }
            return acc;
        case INK_MXFP4:
            for (int64_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = row + b * 17;
                const float * xb = x + b * 32;
                float s = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    s += kE2m1Values[blk[1 + i] & 15] * xb[2 * i];
                    s += kE2m1Values[blk[1 + i] >> 4] * xb[2 * i + 1];
                }
                acc += e8m0_to_f32(blk[0]) * s;
            }
            return acc;
        default:
            fail("dot_row: unsupported type");
    }
}

} // namespace ink
