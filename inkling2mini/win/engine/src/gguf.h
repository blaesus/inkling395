// A GGUF v3 reader over a read-only memory map. Tensor data is used in place; nothing is copied.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace ink {

enum GgmlType : uint32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q8_0   = 8,
    GGML_IQ4_NL = 20,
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

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    size_t row_bytes() const { return ggml_row_bytes(type, ne[0]); }
};

using GgufValue = std::variant<uint64_t, int64_t, double, bool, std::string,
                               std::vector<uint64_t>, std::vector<int64_t>, std::vector<double>,
                               std::vector<bool>, std::vector<std::string>>;

class Gguf {
public:
    explicit Gguf(const std::string & path);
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
    const GgufValue & value(const std::string & key) const;

    std::map<std::string, GgufValue> kv_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
    const uint8_t * base_ = nullptr;
    size_t size_ = 0;
    void * file_ = nullptr;
    void * mapping_ = nullptr;
};

} // namespace ink
