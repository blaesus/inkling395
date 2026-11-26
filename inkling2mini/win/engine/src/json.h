// A small JSON reader for the checkpoint's metadata: the safetensors header, config.json and hf_quant_config.json.
// Objects, arrays, strings (with \u escapes as UTF-8), numbers as double, true/false/null. Nothing is written.
#pragma once

#include "common.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ink {

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool has(const std::string & k) const { return kind == Obj && obj.count(k) != 0; }
    const Json & operator[](const std::string & k) const {
        INK_CHECK(kind == Obj, "json: not an object, looking up " + k);
        auto it = obj.find(k);
        INK_CHECK(it != obj.end(), "json: missing key " + k);
        return it->second;
    }
    const Json & operator[](size_t i) const {
        INK_CHECK(kind == Arr && i < arr.size(), "json: index out of range");
        return arr[i];
    }
    double number() const { INK_CHECK(kind == Num, "json: not a number"); return num; }
    int64_t integer() const { return int64_t(number()); }
    bool boolean() const { INK_CHECK(kind == Bool, "json: not a boolean"); return b; }
    const std::string & string() const { INK_CHECK(kind == Str, "json: not a string"); return str; }

    static Json parse(const char * p, const char * end) {
        Parser ps{p, end};
        Json j = ps.value();
        ps.ws();
        INK_CHECK(ps.p == ps.end, "json: trailing characters");
        return j;
    }
    static Json parse(const std::string & s) { return parse(s.data(), s.data() + s.size()); }

private:
    struct Parser {
        const char * p;
        const char * end;
        void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
        char peek() { ws(); INK_CHECK(p < end, "json: unexpected end"); return *p; }
        void expect(char c) { INK_CHECK(peek() == c, std::string("json: expected ") + c); ++p; }
        bool lit(const char * s) {
            const size_t n = std::strlen(s);
            if (size_t(end - p) >= n && std::memcmp(p, s, n) == 0) { p += n; return true; }
            return false;
        }
        static void utf8(std::string & out, uint32_t cp) {
            if (cp < 0x80) out += char(cp);
            else if (cp < 0x800) { out += char(0xc0 | (cp >> 6)); out += char(0x80 | (cp & 0x3f)); }
            else if (cp < 0x10000) { out += char(0xe0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3f)); out += char(0x80 | (cp & 0x3f)); }
            else { out += char(0xf0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3f)); out += char(0x80 | ((cp >> 6) & 0x3f)); out += char(0x80 | (cp & 0x3f)); }
        }
        uint32_t hex4() {
            INK_CHECK(end - p >= 4, "json: short \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                const char c = *p++;
                v <<= 4;
                if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
                else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
                else fail("json: bad \\u escape");
            }
            return v;
        }
        std::string string() {
            expect('"');
            std::string s;
            while (true) {
                INK_CHECK(p < end, "json: unterminated string");
                const char c = *p++;
                if (c == '"') break;
                if (c != '\\') { s += c; continue; }
                INK_CHECK(p < end, "json: unterminated escape");
                const char e = *p++;
                switch (e) {
                    case '"': s += '"'; break;
                    case '\\': s += '\\'; break;
                    case '/': s += '/'; break;
                    case 'b': s += '\b'; break;
                    case 'f': s += '\f'; break;
                    case 'n': s += '\n'; break;
                    case 'r': s += '\r'; break;
                    case 't': s += '\t'; break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xd800 && cp < 0xdc00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            const uint32_t lo = hex4();
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        }
                        utf8(s, cp);
                        break;
                    }
                    default: fail("json: bad escape");
                }
            }
            return s;
        }
        Json value() {
            Json j;
            const char c = peek();
            if (c == '{') {
                ++p;
                j.kind = Obj;
                if (peek() == '}') { ++p; return j; }
                while (true) {
                    std::string k = string();
                    expect(':');
                    j.obj[k] = value();
                    if (peek() == ',') { ++p; continue; }
                    expect('}');
                    return j;
                }
            }
            if (c == '[') {
                ++p;
                j.kind = Arr;
                if (peek() == ']') { ++p; return j; }
                while (true) {
                    j.arr.push_back(value());
                    if (peek() == ',') { ++p; continue; }
                    expect(']');
                    return j;
                }
            }
            if (c == '"') { j.kind = Str; j.str = string(); return j; }
            if (lit("true")) { j.kind = Bool; j.b = true; return j; }
            if (lit("false")) { j.kind = Bool; j.b = false; return j; }
            if (lit("null")) return j;
            const char * s = p;
            while (p < end && (std::strchr("+-.eE", *p) || (*p >= '0' && *p <= '9'))) ++p;
            INK_CHECK(p > s, "json: unexpected character");
            j.kind = Num;
            j.num = std::strtod(std::string(s, p).c_str(), nullptr);
            return j;
        }
    };
};

} // namespace ink
