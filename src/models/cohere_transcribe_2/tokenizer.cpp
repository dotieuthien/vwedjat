// Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// The decoder prompt and the text of tokens, as the model's processor and the decoder of its
// tokenizer.json give them ("▁" is a space, <0xNN> a byte).

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <algorithm>
#include <stdexcept>

namespace vwedjat::cohere_transcribe_2 {

namespace {

const std::string kSpaceMark  = "\xE2\x96\x81"; // ▁
const std::string kReplacement = "\xEF\xBF\xBD"; // U+FFFD

// <0xNN> -> NN, or -1
int byte_of(const std::string & piece) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>') return -1;
    return std::stoi(piece.substr(3, 2), nullptr, 16);
}

// Length of the UTF-8 character that starts at s[i], 0 when it is not a whole, valid one
size_t utf8_char(const std::string & s, size_t i) {
    const auto at = [&](size_t k) { return uint8_t(s[k]); };
    const uint8_t c = at(i);
    const size_t n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (n == 0 || i + n > s.size()) return 0;
    for (size_t k = 1; k < n; ++k) {
        if ((at(i + k) & 0xC0) != 0x80) return 0;
    }
    // overlong forms, surrogates and values past U+10FFFF
    if ((c == 0xE0 && at(i + 1) < 0xA0) || (c == 0xED && at(i + 1) > 0x9F) || (c == 0xF0 && at(i + 1) < 0x90) ||
        (c == 0xF4 && at(i + 1) > 0x8F)) {
        return 0;
    }
    return n;
}

// The text of a run of byte tokens: as it is when all of it is UTF-8, else a U+FFFD per byte
std::string bytes_to_text(const std::string & bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const size_t n = utf8_char(bytes, i);
        if (n == 0) {
            std::string out;
            for (size_t k = 0; k < bytes.size(); ++k) out += kReplacement;
            return out;
        }
        i += n;
    }
    return bytes;
}

int32_t special_id(const Shared & s, const std::string & name) {
    const auto it = s.token_ids.find(name);
    if (it == s.token_ids.end()) throw std::runtime_error("cohere-transcribe-2: the tokenizer has no token " + name);
    return it->second;
}

} // namespace

std::vector<int32_t> prompt(const Shared & s, const std::string & language) {
    if (!language.empty() && std::find(s.languages.begin(), s.languages.end(), language) == s.languages.end()) {
        std::string known;
        for (const std::string & l : s.languages) known += (known.empty() ? "" : ", ") + l;
        throw std::runtime_error("cohere-transcribe-2: language '" + language + "' is not supported; the model takes " + known);
    }
    return {int32_t(s.p.start_id),
            special_id(s, "<|startofcontext|>"),
            special_id(s, "<|startoftranscript|>"),
            special_id(s, "<|pnc|>"),
            special_id(s, "<|verbatim|>"),
            special_id(s, language.empty() ? "<|unklang|>" : "<|" + language + "|>")};
}

int32_t find_language(const Shared & s, const std::string & asked) {
    std::string code = asked.substr(0, asked.find_first_of("-_"));
    for (char & c : code) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    const auto it = std::find(s.languages.begin(), s.languages.end(), code);
    return it == s.languages.end() ? -1 : int32_t(it - s.languages.begin());
}

std::string Detokenizer::put(const std::string & text) {
    std::string out;
    for (const char c : text) {
        if (c == ' ' || (c >= '\t' && c <= '\r')) {
            if (started_) space_ += c;
            continue;
        }
        out += space_;
        out += c;
        space_.clear();
        started_ = true;
    }
    return out;
}

std::string Detokenizer::add(const Shared & s, int32_t token) {
    if (token < 0 || size_t(token) >= s.vocab.size()) {
        throw std::logic_error("cohere-transcribe-2: token " + std::to_string(token) + " outside the vocabulary of " +
                               std::to_string(s.vocab.size()));
    }
    if (s.special[size_t(token)]) return "";
    const std::string & piece = s.vocab[size_t(token)];
    if (const int byte = byte_of(piece); byte >= 0) {
        bytes_ += char(byte);
        return "";
    }
    std::string text = bytes_to_text(bytes_);
    bytes_.clear();
    for (size_t i = 0; i < piece.size();) {
        if (piece.compare(i, kSpaceMark.size(), kSpaceMark) == 0) {
            text += ' ';
            i += kSpaceMark.size();
        } else {
            text += piece[i++];
        }
    }
    return put(text);
}

std::string Detokenizer::finish() {
    const std::string text = bytes_to_text(bytes_);
    bytes_.clear();
    return put(text);
}

} // namespace vwedjat::cohere_transcribe_2
