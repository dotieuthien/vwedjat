// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.

// The segments of a text for ZeroTTS: the punctuation the model was not trained to voice
// is rewritten, the text is cut into pieces of at most about 15 s of speech, and every
// piece gets the punctuation of an utterance.
//
// The rules below are regular expressions in the training code, over code points. They
// are matched by hand, each comment giving its expression.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include "layers/tokenizer/unicode.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::zerotts_tts_streaming {

using layers::unicode::decode_utf8;
using layers::unicode::encode_utf8;

namespace {

// \s and \w of the regular expressions: Python's
bool is_space(char32_t c) { return layers::unicode::is_python_space(c); }
bool is_word(char32_t c) { return layers::unicode::is_python_word(c); }

// 15 s of speech at about 15 characters a second
constexpr size_t kMaxChars = 225;

std::u32string strip(const std::u32string & s) {
    size_t b = 0, e = s.size();
    while (b < e && is_space(s[b])) ++b;
    while (e > b && is_space(s[e - 1])) --e;
    return s.substr(b, e - b);
}

bool one_of(char32_t c, const char32_t * set) {
    for (; *set != 0; ++set) {
        if (*set == c) return true;
    }
    return false;
}

// (\r?\n[ \t]*)+ at `i`: the position after it, or `i` when there is no line feed
size_t skip_line_breaks(const std::u32string & s, size_t i) {
    for (;;) {
        size_t j = i;
        if (j + 1 < s.size() && s[j] == U'\r' && s[j + 1] == U'\n') ++j;
        if (j >= s.size() || s[j] != U'\n') return i;
        ++j;
        while (j < s.size() && (s[j] == U' ' || s[j] == U'\t')) ++j;
        i = j;
    }
}

// The breaks of written text the model has no voice for: ';' becomes ',', and a line
// break becomes the end of a sentence, unless the line already ends with punctuation.
std::u32string normalize_punctuation(std::u32string text) {
    if (text.empty()) return text;
    std::replace(text.begin(), text.end(), U';', U',');

    // (.?)[ \t]*(?:\r?\n[ \t]*)+ with '.' any code point but a line feed. The code
    // point before the break is kept and decides what the break becomes; at the start of
    // the text there is none, and the break is dropped.
    static const char32_t kEndsClause[] = U".!?\u2026,;:\u2014\u2013-\"')]}";
    const size_t   n = text.size();
    std::u32string out;
    out.reserve(n + 16);
    for (size_t i = 0; i < n;) {
        if (text[i] == U'\n') { // nothing before it
            i = skip_line_breaks(text, i);
            continue;
        }
        size_t j = i + 1;
        while (j < n && (text[j] == U' ' || text[j] == U'\t')) ++j;
        const size_t end = skip_line_breaks(text, j);
        out.push_back(text[i]);
        if (end != j) {
            if (!one_of(text[i], kEndsClause)) out.push_back(U'.');
            out.push_back(U' ');
            i = end;
        } else {
            ++i;
        }
    }
    return strip(out);
}

// re.split of (?<=[<marks>])\s+ : the pieces between the whitespace runs that follow a mark
std::vector<std::u32string> split_after(const std::u32string & s, const char32_t * marks) {
    std::vector<std::u32string> pieces;
    size_t start = 0;
    for (size_t i = 1; i < s.size();) {
        if (is_space(s[i]) && one_of(s[i - 1], marks)) {
            size_t j = i + 1;
            while (j < s.size() && is_space(s[j])) ++j;
            pieces.push_back(s.substr(start, i - start));
            start = j;
            i     = j + 1;
        } else {
            ++i;
        }
    }
    pieces.push_back(s.substr(start));
    return pieces;
}

// Joins pieces with one space into chunks of at most `max_chars`, filling each as far
// as it goes. A piece longer than that is a chunk of its own.
std::vector<std::u32string> pack_pieces(const std::vector<std::u32string> & pieces, size_t max_chars) {
    std::vector<std::u32string> chunks;
    std::u32string current;
    bool           open = false;
    for (const std::u32string & piece : pieces) {
        if (open && current.size() + 1 + piece.size() > max_chars) {
            chunks.push_back(current);
            current.clear();
            open = false;
        }
        if (open) current.push_back(U' ');
        current += piece;
        open = true;
    }
    if (open) chunks.push_back(current);
    return chunks;
}

void split_by_chars(const std::u32string & text, size_t max_chars, std::vector<std::u32string> & out) {
    for (size_t i = 0; i < text.size(); i += max_chars) out.push_back(text.substr(i, max_chars));
}

void split_by_words(const std::u32string & text, size_t max_chars, std::vector<std::u32string> & out) {
    std::vector<std::u32string> words;
    for (size_t i = 0; i < text.size();) {
        if (is_space(text[i])) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < text.size() && !is_space(text[j])) ++j;
        words.push_back(text.substr(i, j - i));
        i = j;
    }
    for (const std::u32string & piece : pack_pieces(words, max_chars)) {
        if (piece.size() <= max_chars) out.push_back(piece);
        else split_by_chars(piece, max_chars, out); // one word too long: cut anywhere
    }
}

// Cuts `text` until no piece is longer than `max_chars`, at the least disruptive place
// there is: after commas, then between words, then anywhere.
void atomize(const std::u32string & unstripped, size_t max_chars, std::vector<std::u32string> & out) {
    const std::u32string text = strip(unstripped);
    if (text.empty()) return;
    if (text.size() <= max_chars) {
        out.push_back(text);
        return;
    }
    std::vector<std::u32string> parts;
    for (const std::u32string & part : split_after(text, U",")) {
        std::u32string p = strip(part);
        if (!p.empty()) parts.push_back(std::move(p));
    }
    if (parts.size() > 1) {
        // a part has no comma followed by whitespace left, so this goes one level deep
        for (const std::u32string & part : parts) atomize(part, max_chars, out);
    } else if (text.find(U' ') != std::u32string::npos) {
        split_by_words(text, max_chars, out);
    } else {
        split_by_chars(text, max_chars, out);
    }
}

// Chunks of at most `max_chars` code points, of whole sentences where they fit.
std::vector<std::u32string> chunk_text(const std::u32string & unstripped, size_t max_chars) {
    // The training code also cuts at blank lines here. normalize_punctuation() leaves no
    // line feed, so there is none.
    const std::u32string text = strip(unstripped);
    std::vector<std::u32string> atoms;
    if (text.empty()) return atoms;
    for (const std::u32string & sentence : split_after(text, U".!?\u2026")) atomize(sentence, max_chars, atoms);
    return pack_pieces(atoms, max_chars);
}

// The punctuation of one utterance. A chunk can end anywhere and hold marks the model
// reads as a stop or drops: inside, every mark but - / . , : ? @ ! " ' % becomes a comma
// pause; at the end, a '.', '!' or '?' is kept, and anything else becomes '.'.
std::u32string clean_segment_punctuation(const std::u32string & unstripped) {
    const std::u32string text = strip(unstripped);
    if (text.empty()) return text;

    // [^\w]+$ : what follows the last letter or digit
    size_t core_end = text.size();
    while (core_end > 0 && !is_word(text[core_end - 1])) --core_end;
    const char32_t last = text.back();
    const char32_t end  = core_end < text.size() && (last == U'.' || last == U'!' || last == U'?') ? last : U'.';

    // [^\w\s\-/.,:?@!"'%] -> ',' and then \s*(?:,\s*)+ -> ", " : a run of whitespace and
    // commas that has a comma is one pause
    const auto pause = [&](size_t k) { return !is_word(text[k]) && !is_space(text[k]) && !one_of(text[k], U"-/.:?@!\"'%"); };
    std::u32string core;
    core.reserve(core_end + 8);
    for (size_t i = 0; i < core_end;) {
        if (!is_space(text[i]) && !pause(i)) {
            core.push_back(text[i]);
            ++i;
            continue;
        }
        size_t j         = i;
        bool   has_comma = false;
        for (; j < core_end && (is_space(text[j]) || pause(j)); ++j) has_comma = has_comma || !is_space(text[j]);
        if (has_comma) core += U", ";
        else core.append(text, i, j - i);
        i = j;
    }
    size_t b = 0, e = core.size();
    while (b < e && (core[b] == U' ' || core[b] == U',')) ++b;
    while (e > b && (core[e - 1] == U' ' || core[e - 1] == U',')) --e;
    if (b == e) return std::u32string();
    core = core.substr(b, e - b);
    core.push_back(end);
    return core;
}

} // namespace

std::vector<std::string> split_segments(const std::string & text) {
    // TODO: read out Vietnamese numbers, dates, units and abbreviations here, before the punctuation rules
    std::vector<std::string> out;
    for (const std::u32string & chunk : chunk_text(normalize_punctuation(decode_utf8(text)), kMaxChars)) {
        const std::u32string segment = clean_segment_punctuation(chunk);
        if (!segment.empty()) out.push_back(encode_utf8(segment));
    }
    return out;
}

} // namespace vwedjat::zerotts_tts_streaming
