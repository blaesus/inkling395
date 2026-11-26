// Shared declarations. Every kernel takes the same push block: up to 12 device addresses, 8 uints, 8 floats.
// What each slot means is written at the top of each kernel.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer F32C { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer H16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer H16V4 { f16vec4 v[]; };

// the per-step inputs the host writes before each submit
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Step { uint token; uint pos; float tau; uint pad; };

layout(push_constant, scalar) uniform PC {
    uint64_t a[12];
    uint u[8];
    float f[8];
} pc;

float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }

// tanh without the overflow of exp(2x) at large |x|
float tanh_s(float x) {
    float t = exp(-2.0 * abs(x));
    return sign(x) * (1.0 - t) / (1.0 + t);
}

// the official checkpoint's formats (gguf.h): BF16 halves of a word, OCP E4M3 (FN), E8M0, E2M1
float bf16_lo(uint w) { return uintBitsToFloat(w << 16); }
float bf16_hi(uint w) { return uintBitsToFloat(w & 0xffff0000u); }
float e4m3_to_f32(uint c) {
    const uint e = (c >> 3) & 15u, m = c & 7u;
    const float v = e == 0u ? float(m) * exp2(-9.0) : (1.0 + float(m) / 8.0) * exp2(float(e) - 7.0);
    return (c & 128u) != 0u ? -v : v;
}
float e8m0_to_f32(uint x) { return exp2(float(x) - 127.0); }
const float kE2m1[16] = float[16](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0);
// byte i of the buffer at addr (4-byte aligned)
uint byte_at(uint64_t addr, uint i) { return (U32(addr).v[i >> 2] >> ((i & 3u) * 8u)) & 255u; }

