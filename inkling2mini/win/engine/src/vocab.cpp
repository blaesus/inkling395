#include "vocab.h"
#include "common.h"

namespace ink {

Vocab::Vocab(const Gguf & g) {
    INK_CHECK(g.str("tokenizer.ggml.model") == "gpt2", "vocab: not a byte-level BPE vocabulary");
    tokens_ = g.arr_str("tokenizer.ggml.tokens");
    types_ = g.arr_i64("tokenizer.ggml.token_type");
    INK_CHECK(types_.size() == tokens_.size(), "vocab: token types do not match tokens");
    // GPT-2's bytes_to_unicode: printable bytes map to themselves, the other 68 to 256 + n
    for (int & b : byte_of_) b = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const int cp = printable ? b : 256 + n++;
        byte_of_[cp] = b;
    }
}

std::string Vocab::piece(int id) const {
    if (id < 0 || id >= size()) return "";
    const std::string & s = tokens_[id];
    if (types_[id] == 3 || types_[id] == 4) return s;   // control and user-defined tokens are literal text
    std::string out;
    // walk UTF-8 code points
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        int cp, len;
        if (c < 0x80)      { cp = c;        len = 1; }
        else if (c < 0xE0) { cp = c & 0x1F; len = 2; }
        else if (c < 0xF0) { cp = c & 0x0F; len = 3; }
        else               { cp = c & 0x07; len = 4; }
        for (int k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        i += len;
        if (cp < 0x180 && byte_of_[cp] >= 0) out.push_back(char(byte_of_[cp]));
        else out += "?";
    }
    return out;
}

std::string Vocab::decode(const std::vector<int> & ids) const {
    std::string out;
    for (int id : ids) out += piece(id);
    return out;
}

} // namespace ink
