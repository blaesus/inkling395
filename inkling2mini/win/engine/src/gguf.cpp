#include "gguf.h"
#include "common.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink {

const char * ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:    return "F32";
        case GGML_F16:    return "F16";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_BF16:   return "BF16";
        case INK_NVFP4:   return "NVFP4";
        case INK_MXFP8:   return "MXFP8";
        case INK_MXFP4:   return "MXFP4";
        default:          return "?";
    }
}

size_t ggml_row_bytes(uint32_t type, int64_t ne0) {
    switch (type) {
        case GGML_F32:    return size_t(ne0) * 4;
        case GGML_F16:    return size_t(ne0) * 2;
        case GGML_Q8_0:   return ne0 % 32 ? 0 : size_t(ne0 / 32) * 34;
        case GGML_IQ4_NL: return ne0 % 32 ? 0 : size_t(ne0 / 32) * 18;
        case GGML_BF16:   return size_t(ne0) * 2;
        case INK_NVFP4:   return ne0 % 16 ? 0 : size_t(ne0 / 16) * 9;
        case INK_MXFP8:   return ne0 % 32 ? 0 : size_t(ne0 / 32) * 33;
        case INK_MXFP4:   return ne0 % 32 ? 0 : size_t(ne0 / 32) * 17;
        default:          return 0;
    }
}

namespace {

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;

    void need(size_t n) const { INK_CHECK(size_t(end - p) >= n, "gguf: truncated header"); }
    template <class T> T take() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string string() {
        const uint64_t n = take<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char *>(p), n);
        p += n;
        return s;
    }
};

enum : uint32_t { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 };

// one scalar of type t, widened
template <class F> void scalar(Cursor & c, uint32_t t, F && out) {
    switch (t) {
        case T_U8:  out(uint64_t(c.take<uint8_t>()));  break;
        case T_I8:  out(int64_t(c.take<int8_t>()));    break;
        case T_U16: out(uint64_t(c.take<uint16_t>())); break;
        case T_I16: out(int64_t(c.take<int16_t>()));   break;
        case T_U32: out(uint64_t(c.take<uint32_t>())); break;
        case T_I32: out(int64_t(c.take<int32_t>()));   break;
        case T_F32: out(double(c.take<float>()));      break;
        case T_BOOL: out(bool(c.take<uint8_t>()));     break;
        case T_U64: out(c.take<uint64_t>());           break;
        case T_I64: out(c.take<int64_t>());            break;
        case T_F64: out(c.take<double>());             break;
        default: fail("gguf: unknown scalar type " + std::to_string(t));
    }
}

GgufValue read_value(Cursor & c, uint32_t t) {
    if (t == T_STR) return c.string();
    if (t != T_ARR) {
        GgufValue v;
        scalar(c, t, [&](auto x) { v = x; });
        return v;
    }
    const uint32_t et = c.take<uint32_t>();
    const uint64_t n = c.take<uint64_t>();
    if (et == T_STR) {
        std::vector<std::string> a;
        a.reserve(n);
        for (uint64_t i = 0; i < n; ++i) a.push_back(c.string());
        return a;
    }
    if (et == T_BOOL) {
        std::vector<bool> a(n);
        for (uint64_t i = 0; i < n; ++i) a[i] = c.take<uint8_t>() != 0;
        return a;
    }
    if (et == T_F32 || et == T_F64) {
        std::vector<double> a(n);
        for (uint64_t i = 0; i < n; ++i) a[i] = et == T_F32 ? double(c.take<float>()) : c.take<double>();
        return a;
    }
    if (et == T_I8 || et == T_I16 || et == T_I32 || et == T_I64) {
        std::vector<int64_t> a(n);
        for (uint64_t i = 0; i < n; ++i) scalar(c, et, [&](auto x) { a[i] = int64_t(x); });
        return a;
    }
    std::vector<uint64_t> a(n);
    for (uint64_t i = 0; i < n; ++i) scalar(c, et, [&](auto x) { a[i] = uint64_t(x); });
    return a;
}

} // namespace

Gguf::Gguf(const std::string & path) {
    map(path);
    Cursor c{base_, base_ + size_};
    c.need(4);
    INK_CHECK(std::memcmp(c.p, "GGUF", 4) == 0, "gguf: bad magic in " + path);
    c.p += 4;
    const uint32_t version = c.take<uint32_t>();
    INK_CHECK(version == 3, "gguf: only version 3 is read");
    const uint64_t n_tensors = c.take<uint64_t>();
    const uint64_t n_kv = c.take<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.string();
        const uint32_t t = c.take<uint32_t>();
        kv_[key] = read_value(c, t);
    }
    tensors_.resize(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor & t = tensors_[i];
        t.name = c.string();
        t.n_dims = int(c.take<uint32_t>());
        INK_CHECK(t.n_dims >= 1 && t.n_dims <= 4, "gguf: bad dimension count for " + t.name);
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = int64_t(c.take<uint64_t>());
        t.type = c.take<uint32_t>();
        t.offset = c.take<uint64_t>();
    }
    const uint64_t align = has("general.alignment") ? u64("general.alignment") : 32;
    const uint64_t header = uint64_t(c.p - base_);
    const uint64_t data_start = (header + align - 1) / align * align;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        GgufTensor & t = tensors_[i];
        const size_t rb = ggml_row_bytes(t.type, t.ne[0]);
        INK_CHECK(rb != 0, "gguf: tensor " + t.name + " has unsupported type " + std::to_string(t.type));
        t.nbytes = rb * size_t(t.ne[1] * t.ne[2] * t.ne[3]);
        t.offset += data_start;
        INK_CHECK(t.offset + t.nbytes <= size_, "gguf: tensor " + t.name + " runs past the end of the file");
        t.data = base_ + t.offset;
        index_[t.name] = i;
    }
}

void Gguf::map(const std::string & path) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    INK_CHECK(f != INVALID_HANDLE_VALUE, "gguf: cannot open " + path);
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    INK_CHECK(m != nullptr, "gguf: cannot map " + path);
    base_ = static_cast<const uint8_t *>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    INK_CHECK(base_ != nullptr, "gguf: cannot map view of " + path);
    size_ = size_t(sz.QuadPart);
    file_ = f;
    mapping_ = m;
#else
    int fd = open(path.c_str(), O_RDONLY);
    INK_CHECK(fd >= 0, "gguf: cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    size_ = size_t(st.st_size);
    void * p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    INK_CHECK(p != MAP_FAILED, "gguf: cannot map " + path);
    base_ = static_cast<const uint8_t *>(p);
    file_ = reinterpret_cast<void *>(intptr_t(fd));
#endif
}

Gguf::~Gguf() {
#ifdef _WIN32
    if (base_) UnmapViewOfFile(base_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
#else
    if (base_) munmap(const_cast<uint8_t *>(base_), size_);
    if (file_) close(int(reinterpret_cast<intptr_t>(file_)));
#endif
}

const GgufTensor * Gguf::find(const std::string & name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor & Gguf::get(const std::string & name) const {
    const GgufTensor * t = find(name);
    INK_CHECK(t != nullptr, "gguf: missing tensor " + name);
    return *t;
}

const GgufValue & Gguf::value(const std::string & key) const {
    auto it = kv_.find(key);
    INK_CHECK(it != kv_.end(), "gguf: missing key " + key);
    return it->second;
}

uint64_t Gguf::u64(const std::string & key) const {
    const GgufValue & v = value(key);
    if (auto p = std::get_if<uint64_t>(&v)) return *p;
    if (auto p = std::get_if<int64_t>(&v)) return uint64_t(*p);
    if (auto p = std::get_if<bool>(&v)) return *p;
    fail("gguf: key " + key + " is not an integer");
}

double Gguf::f64(const std::string & key) const {
    const GgufValue & v = value(key);
    if (auto p = std::get_if<double>(&v)) return *p;
    if (auto p = std::get_if<uint64_t>(&v)) return double(*p);
    if (auto p = std::get_if<int64_t>(&v)) return double(*p);
    fail("gguf: key " + key + " is not a number");
}

bool Gguf::boolean(const std::string & key) const {
    const GgufValue & v = value(key);
    if (auto p = std::get_if<bool>(&v)) return *p;
    return u64(key) != 0;
}

const std::string & Gguf::str(const std::string & key) const {
    const GgufValue & v = value(key);
    auto p = std::get_if<std::string>(&v);
    INK_CHECK(p != nullptr, "gguf: key " + key + " is not a string");
    return *p;
}

std::vector<int64_t> Gguf::arr_i64(const std::string & key) const {
    const GgufValue & v = value(key);
    if (auto p = std::get_if<std::vector<int64_t>>(&v)) return *p;
    if (auto p = std::get_if<std::vector<uint64_t>>(&v)) return std::vector<int64_t>(p->begin(), p->end());
    fail("gguf: key " + key + " is not an integer array");
}

std::vector<bool> Gguf::arr_bool(const std::string & key) const {
    const GgufValue & v = value(key);
    auto p = std::get_if<std::vector<bool>>(&v);
    INK_CHECK(p != nullptr, "gguf: key " + key + " is not a bool array");
    return *p;
}

const std::vector<std::string> & Gguf::arr_str(const std::string & key) const {
    const GgufValue & v = value(key);
    auto p = std::get_if<std::vector<std::string>>(&v);
    INK_CHECK(p != nullptr, "gguf: key " + key + " is not a string array");
    return *p;
}

std::vector<double> Gguf::arr_f64(const std::string & key) const {
    const GgufValue & v = value(key);
    if (auto p = std::get_if<std::vector<double>>(&v)) return *p;
    fail("gguf: key " + key + " is not a float array");
}

} // namespace ink
