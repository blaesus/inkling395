// A GGUF v3 reader over a read-only memory map. Tensor data is used in place; nothing is copied.
// The same object also holds the official safetensors checkpoint, imported by load_official (official.cpp) under
// GGUF names, shapes and keys, so the model binding does not care which file it came from.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace ink {

enum GgmlType : uint32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q8_0   = 8,
    GGML_IQ4_NL = 20,
    GGML_BF16   = 30,
    // the official checkpoint's expert formats, repacked by load_official into blocks with the scale first:
    INK_NVFP4   = 0x1000,   // 16 E2M1 values: E4M3 scale byte, 8 bytes (element 2i low nibble, 2i+1 high);
                            // times the tensor's per-expert global scale (gscale)
    INK_MXFP8   = 0x1001,   // 32 E4M3 values: E8M0 scale byte (2^(s-127)), 32 bytes
    INK_MXFP4   = 0x1002,   // 32 E2M1 values: E8M0 scale byte, 16 bytes (element 2i low nibble, 2i+1 high);
                            // only from --nvfp4-as-mxfp4, AMD's NVFP4 -> MXFP4 requantisation at load
};

const char * ggml_type_name(uint32_t t);
// bytes of one row of ne0 elements, or 0 for a type this engine does not read
size_t ggml_row_bytes(uint32_t type, int64_t ne0);

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    uint64_t offset = 0;        // from the start of the file
    size_t nbytes = 0;
    const uint8_t * data = nullptr;
    std::vector<float> gscale;  // INK_NVFP4: per-expert global scale (amax / denominator), one a ne[2]

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    size_t row_bytes() const { return ggml_row_bytes(type, ne[0]); }
};

using GgufValue = std::variant<uint64_t, int64_t, double, bool, std::string,
                               std::vector<uint64_t>, std::vector<int64_t>, std::vector<double>,
                               std::vector<bool>, std::vector<std::string>>;

class Gguf {
public:
    explicit Gguf(const std::string & path);
    // the official checkpoint directory (config.json, model-*.safetensors), imported; see official.cpp
    friend std::unique_ptr<Gguf> load_official(const std::string & dir, const struct OfficialOptions & o);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf & operator=(const Gguf &) = delete;

    const GgufTensor * find(const std::string & name) const;
    const GgufTensor & get(const std::string & name) const;   // throws if missing
    const std::vector<GgufTensor> & tensors() const { return tensors_; }

    bool has(const std::string & key) const { return kv_.count(key) != 0; }
    uint64_t u64(const std::string & key) const;
    int64_t  i64(const std::string & key) const { return int64_t(u64(key)); }
    double   f64(const std::string & key) const;
    bool     boolean(const std::string & key) const;
    const std::string & str(const std::string & key) const;
    std::vector<int64_t> arr_i64(const std::string & key) const;
    std::vector<bool> arr_bool(const std::string & key) const;
    const std::vector<std::string> & arr_str(const std::string & key) const;
    std::vector<double> arr_f64(const std::string & key) const;

    const uint8_t * base() const { return base_; }
    size_t size() const { return size_; }

private:
    Gguf() = default;
    void map(const std::string & path);
    const GgufValue & value(const std::string & key) const;

    std::map<std::string, GgufValue> kv_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
    const uint8_t * base_ = nullptr;
    size_t size_ = 0;
    void * file_ = nullptr;
    void * mapping_ = nullptr;
    std::vector<std::vector<uint8_t>> owned_;   // imported tensors that could not be used in place
};

// how the official checkpoint is imported; the defaults keep every weight exactly as published
struct OfficialOptions {
    bool nvfp4_as_mxfp4 = false;   // NVFP4 experts requantised to MXFP4 (AMD's ROCm-blog recipe)
    bool dense_q8 = false;         // BF16 attention projections and output head requantised to Q8_0
};
std::unique_ptr<Gguf> load_official(const std::string & dir, const OfficialOptions & o);

} // namespace ink
