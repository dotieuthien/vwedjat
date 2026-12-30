// Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Text frontend: Qwen2's byte-level BPE with CosyVoice3's special tokens, and the LLM input.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

namespace {

struct CodepointRange {
    uint32_t first, last;
};

#include "models/cosyvoice_3_tts_streaming/unicode_ranges.inc"

template <size_t N>
bool in(const CodepointRange (&ranges)[N], uint32_t cp) {
    const auto it = std::upper_bound(std::begin(ranges), std::end(ranges), cp,
                                     [](uint32_t c, const CodepointRange & r) { return c < r.first; });
    return it != std::begin(ranges) && cp <= std::prev(it)->last;
}

bool is_letter(uint32_t cp) { return in(kLetters, cp); }
bool is_number(uint32_t cp) { return in(kNumbers, cp); }
bool is_space(uint32_t cp) { // Unicode White_Space
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

// UTF-8 -> code points, with the byte offset of each (and one past the end)
void decode(const std::string & s, std::vector<uint32_t> & cps, std::vector<size_t> & at) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        if (n == 0 || i + size_t(n) > s.size()) throw std::runtime_error("cosyvoice-3-tts-streaming: text is not valid UTF-8");
        uint32_t cp = n == 1 ? c : c & (0x7F >> n);
        for (int k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + size_t(k)]) & 0x3F);
        cps.push_back(cp);
        at.push_back(i);
        i += size_t(n);
    }
    at.push_back(s.size());
}

std::string encode(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xC0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += char(0xE0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xF0 | (cp >> 18));
        out += char(0x80 | ((cp >> 12) & 0x3F));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    }
    return out;
}

// GPT-2's byte -> printable character map: the alphabet of byte-level BPE tokens
const std::vector<std::string> & byte_chars() {
    static const std::vector<std::string> table = [] {
        std::vector<std::string> t(256);
        uint32_t extra = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            t[b] = encode(printable ? b : extra++);
        }
        return t;
    }();
    return table;
}

// Qwen2's pre-tokenizer: the pieces its regex finds, as [begin, end) code point indices.
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pre_tokenize(const std::vector<uint32_t> & c) {
    const size_t n = c.size();
    auto other = [&](size_t i) { return i < n && !is_space(c[i]) && !is_letter(c[i]) && !is_number(c[i]); };
    auto lower = [](uint32_t cp) { return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp; };
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < n;) {
        size_t j = i;
        if (c[i] == '\'' && i + 1 < n) {
            const uint32_t a = lower(c[i + 1]), b = i + 2 < n ? lower(c[i + 2]) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j = i + 3;
        }
        if (j == i) {
            const size_t k = is_letter(c[i]) ? i : (!is_newline(c[i]) && !is_number(c[i]) && i + 1 < n && is_letter(c[i + 1])) ? i + 1 : n;
            if (k < n) {
                for (j = k; j < n && is_letter(c[j]); ++j) {}
            }
        }
        if (j == i && is_number(c[i])) j = i + 1;
        if (j == i) {
            const size_t k = c[i] == ' ' && other(i + 1) ? i + 1 : other(i) ? i : n;
            if (k < n) {
                for (j = k; other(j); ++j) {}
                while (j < n && is_newline(c[j])) ++j;
            }
        }
        if (j == i && is_space(c[i])) {
            size_t end = i;
            while (end < n && is_space(c[end])) ++end;
            size_t last_nl = n;
            for (size_t k = i; k < end; ++k) {
                if (is_newline(c[k])) last_nl = k;
            }
            if (last_nl < n) j = last_nl + 1;                       // \s*[\r\n]+
            else if (end == n || end - i > 1) j = end == n ? end : end - 1; // \s+(?!\S)
            else j = end;                                            // \s+
        }
        if (j == i) j = i + 1;
        out.push_back({i, j});
        i = j;
    }
    return out;
}

} // namespace

std::vector<int32_t> Frontend::bpe(const std::string & piece) const {
    const Vocab & v = s_.vocab;
    std::vector<std::string> word;
    for (unsigned char b : piece) word.push_back(byte_chars()[b]);
    while (word.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            const auto it = v.merges.find(word[i] + " " + word[i + 1]);
            if (it != v.merges.end() && it->second < best) {
                best = it->second;
                at   = i;
            }
        }
        if (best == INT_MAX) break;
        const std::string a = word[at], b = word[at + 1];
        std::vector<std::string> merged;
        for (size_t i = 0; i < word.size(); ++i) {
            if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                merged.push_back(a + b);
                ++i;
            } else {
                merged.push_back(word[i]);
            }
        }
        word.swap(merged);
    }
    std::vector<int32_t> ids;
    for (const std::string & t : word) {
        const auto it = v.ids.find(t);
        if (it == v.ids.end()) throw std::runtime_error("cosyvoice-3-tts-streaming: BPE token '" + t + "' is not in the vocabulary");
        ids.push_back(it->second);
    }
    return ids;
}

// TODO: NFC normalization of the text, as Qwen2's tokenizer does first
std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    std::vector<int32_t> out;
    auto plain = [&](const std::string & s) {
        std::vector<uint32_t> cps;
        std::vector<size_t>   at;
        decode(s, cps, at);
        for (const auto & [b, e] : pre_tokenize(cps)) {
            const std::vector<int32_t> ids = bpe(s.substr(at[b], at[e] - at[b]));
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };
    size_t start = 0, i = 0;
    while (i < text.size()) {
        const std::pair<std::string, int32_t> * hit = nullptr;
        for (const auto & sp : s_.vocab.specials) { // longest first
            if (text.compare(i, sp.first.size(), sp.first) == 0) {
                hit = &sp;
                break;
            }
        }
        if (!hit) {
            ++i;
            continue;
        }
        plain(text.substr(start, i - start));
        out.push_back(hit->second);
        i += hit->first.size();
        start = i;
    }
    plain(text.substr(start));
    return out;
}

std::vector<int32_t> Frontend::llm_input(const std::string & text, const Speaker & speaker) const {
    const Params & p = s_.p;
    const std::vector<int32_t> tts = tokenize(text);
    if (tts.empty()) throw std::runtime_error("cosyvoice-3-tts-streaming: no text to speak");
    std::vector<int32_t> in = {int32_t(tts.size()), LlmInput::speech(p, int32_t(p.sos_id))};
    in.insert(in.end(), speaker.prompt_text.begin(), speaker.prompt_text.end());
    in.insert(in.end(), tts.begin(), tts.end());
    in.push_back(LlmInput::speech(p, int32_t(p.task_id)));
    for (int32_t t : speaker.speech_tokens) in.push_back(LlmInput::speech(p, t));
    return in;
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
