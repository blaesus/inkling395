// The vocabulary from the GGUF: byte-level BPE (GPT-2 style), so a token's string is its bytes spelled in
// GPT-2's byte-to-unicode alphabet. Decoding maps it back. Encoding (the pre-tokenizer and the merges) is
// not written yet; prompts come in as token ids.
#pragma once

#include "gguf.h"

#include <string>
#include <vector>

namespace ink {

class Vocab {
public:
    explicit Vocab(const Gguf & g);
    int size() const { return int(tokens_.size()); }
    // the token's bytes; a control token (e.g. <|im_end|>) is returned as its own text
    std::string piece(int id) const;
    std::string decode(const std::vector<int> & ids) const;
    bool is_control(int id) const { return id >= 0 && id < size() && types_[id] == 3; }

private:
    std::vector<std::string> tokens_;
    std::vector<int64_t> types_;
    int byte_of_[0x180];   // GPT-2 alphabet code point -> byte, -1 if not in the alphabet
};

} // namespace ink
