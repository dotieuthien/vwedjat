// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.

// Text front end of ZeroTTS: text -> segments -> BPE ids.
//
//   segments()  the punctuation the model was not trained to voice is rewritten, the text
//               is cut into pieces of at most about 15 s of speech, and every piece gets
//               the punctuation of an utterance
//   encode()    NFC, whitespace runs to one space, then the checkpoint's tokenizer: a
//               Hugging Face tokenizers BPE whose pieces are the whitespace runs, every
//               punctuation mark, every digit, and the words between them
//
// A wrong id does not fail, it makes the model speak worse: both steps give what the
// training code gives, code point for code point, on every Unicode text. The character
// classes are therefore tables (unicode_data.inc), not <cctype> or <regex>.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vwedjat::zerotts_tts_streaming {

using nlohmann::json;

namespace {

#include "models/zerotts_tts_streaming/unicode_data.inc"

//
// UTF-8
//

constexpr char32_t kReplacement = 0xFFFD;

// The code points of `s`. A byte that does not start a well-formed sequence (a stray or
// missing continuation byte, an overlong form, a surrogate, a value past U+10FFFF)
// becomes U+FFFD, one for each such byte, and decoding goes on at the next byte.
std::u32string decode_utf8(const std::string & s) {
    std::u32string out;
    out.reserve(s.size());
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const uint32_t b0 = uint8_t(s[i]);
        if (b0 < 0x80) {
            out.push_back(char32_t(b0));
            ++i;
            continue;
        }
        // the length of the sequence and the range of its second byte, which is what
        // excludes the overlong forms, the surrogates and the values past U+10FFFF
        size_t   len = 0;
        uint32_t lo = 0x80, hi = 0xBF, code = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            len  = 2;
            code = b0 & 0x1F;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            len  = 3;
            code = b0 & 0x0F;
            if (b0 == 0xE0) lo = 0xA0;
            if (b0 == 0xED) hi = 0x9F;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            len  = 4;
            code = b0 & 0x07;
            if (b0 == 0xF0) lo = 0x90;
            if (b0 == 0xF4) hi = 0x8F;
        }
        bool ok = len != 0 && i + len <= n;
        for (size_t k = 1; ok && k < len; ++k) {
            const uint32_t b = uint8_t(s[i + k]);
            ok = k == 1 ? (b >= lo && b <= hi) : (b >= 0x80 && b <= 0xBF);
            code = (code << 6) | (b & 0x3F);
        }
        if (ok) {
            out.push_back(char32_t(code));
            i += len;
        } else {
            out.push_back(kReplacement);
            ++i;
        }
    }
    return out;
}

void append_utf8(std::string & out, char32_t c) {
    if (c < 0x80) {
        out.push_back(char(c));
    } else if (c < 0x800) {
        out.push_back(char(0xC0 | (c >> 6)));
        out.push_back(char(0x80 | (c & 0x3F)));
    } else if (c < 0x10000) {
        out.push_back(char(0xE0 | (c >> 12)));
        out.push_back(char(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(char(0x80 | (c & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (c >> 18)));
        out.push_back(char(0x80 | ((c >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(char(0x80 | (c & 0x3F)));
    }
}

std::string encode_utf8(const std::u32string & s) {
    std::string out;
    out.reserve(s.size());
    for (const char32_t c : s) append_utf8(out, c);
    return out;
}

//
// character classes
//

template <size_t N>
bool contains(const CodeRange (&table)[N], char32_t c) {
    const CodeRange * it = std::upper_bound(std::begin(table), std::end(table), uint32_t(c),
                                            [](uint32_t code, const CodeRange & r) { return code < r.first; });
    return it != std::begin(table) && uint32_t(c) <= (it - 1)->last;
}

// \s and \w of the regular expressions the segment rules and the whitespace rule of the
// training code are written with
bool is_space(char32_t c) { return contains(kSpace, c); }
bool is_word(char32_t c) { return c == U'_' || contains(kAlnum, c); }

//
// NFC (Unicode Standard Annex #15)
//

uint32_t combining_class(char32_t c) {
    if (c < kCombining[0].first) return 0;
    const CombiningRange * it = std::upper_bound(std::begin(kCombining), std::end(kCombining), uint32_t(c),
                                                 [](uint32_t code, const CombiningRange & r) { return code < r.first; });
    return uint32_t(c) <= (it - 1)->last ? (it - 1)->ccc : 0;
}

// Hangul syllables are composed and decomposed by arithmetic (The Unicode Standard, 3.12)
constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

// the full canonical decomposition of `c`, appended to `out`
void decompose(char32_t c, std::u32string & out) {
    const uint32_t code = uint32_t(c);
    if (code < 0xC0) { // the first code point that decomposes
        out.push_back(c);
        return;
    }
    if (code >= kSBase && code < kSBase + kSCount) {
        const uint32_t s = code - kSBase;
        out.push_back(char32_t(kLBase + s / kNCount));
        out.push_back(char32_t(kVBase + (s % kNCount) / kTCount));
        if (s % kTCount != 0) out.push_back(char32_t(kTBase + s % kTCount));
        return;
    }
    const Decomposition * it = std::lower_bound(std::begin(kDecomposition), std::end(kDecomposition), code,
                                                [](const Decomposition & d, uint32_t v) { return d.code < v; });
    if (it == std::end(kDecomposition) || it->code != code) {
        out.push_back(c);
        return;
    }
    decompose(char32_t(it->first), out);
    if (it->second != 0) decompose(char32_t(it->second), out);
}

// the primary composite of the pair, or 0
char32_t compose(char32_t a, char32_t b) {
    const uint32_t first = uint32_t(a), second = uint32_t(b);
    if (first >= kLBase && first < kLBase + kLCount && second >= kVBase && second < kVBase + kVCount) {
        return char32_t(kSBase + ((first - kLBase) * kVCount + (second - kVBase)) * kTCount);
    }
    if (first >= kSBase && first < kSBase + kSCount && (first - kSBase) % kTCount == 0 && second > kTBase &&
        second < kTBase + kTCount) {
        return char32_t(first + (second - kTBase));
    }
    const Composition * it =
        std::lower_bound(std::begin(kComposition), std::end(kComposition), std::make_pair(first, second),
                         [](const Composition & p, const std::pair<uint32_t, uint32_t> & v) {
                             return p.first != v.first ? p.first < v.first : p.second < v.second;
                         });
    if (it == std::end(kComposition) || it->first != first || it->second != second) return 0;
    return char32_t(it->code);
}

std::u32string to_nfc(const std::u32string & in) {
    // Below U+0300 nothing combines: every code point is a starter that no later one of
    // them composes with, so the text is in NFC already.
    if (std::all_of(in.begin(), in.end(), [](char32_t c) { return c < 0x300; })) return in;

    struct Mark { char32_t c; uint32_t ccc; };
    std::u32string decomposed;
    decomposed.reserve(in.size() + in.size() / 2);
    for (const char32_t c : in) decompose(c, decomposed);
    std::vector<Mark> marks(decomposed.size());
    for (size_t i = 0; i < marks.size(); ++i) marks[i] = {decomposed[i], combining_class(decomposed[i])};

    // canonical order: every run of non-starters sorted by class, equal classes keeping their order
    for (size_t i = 0; i < marks.size();) {
        if (marks[i].ccc == 0) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < marks.size() && marks[j].ccc != 0) ++j;
        std::stable_sort(marks.begin() + std::ptrdiff_t(i), marks.begin() + std::ptrdiff_t(j),
                         [](const Mark & a, const Mark & b) { return a.ccc < b.ccc; });
        i = j;
    }

    // Composition: a code point joins the last starter unless something stands between
    // them that blocks it, which in canonical order is the code point just before it
    // having a class that is not lower.
    std::u32string out;
    out.reserve(marks.size());
    bool     have_starter = false;
    size_t   starter      = 0;
    uint32_t last_ccc     = 0;
    for (const Mark & m : marks) {
        if (have_starter) {
            const bool adjacent = out.size() - 1 == starter;
            if (adjacent || last_ccc < m.ccc) {
                const char32_t composite = compose(out[starter], m.c);
                if (composite != 0) {
                    out[starter] = composite;
                    continue;
                }
            }
        }
        if (m.ccc == 0) {
            have_starter = true;
            starter      = out.size();
        }
        out.push_back(m.c);
        last_ccc = m.ccc;
    }
    return out;
}

//
// segments
//
// The rules below are regular expressions in the training code, over code points. They
// are matched by hand, each comment giving its expression.
//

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

//
// tokenizer.json
//

[[noreturn]] void refuse(const std::string & what) {
    throw std::runtime_error("zerotts-tts-streaming: tokenizer.json: " + what);
}

// the value of a key; null when the file leaves it out, which is how the library reads one
const json & member(const json & object, const char * key) {
    static const json null;
    const auto it = object.find(key);
    return it == object.end() ? null : *it;
}

void expect(const json & object, const std::string & path, const char * key, const json & want) {
    const json & got = member(object, key);
    if (got != want) refuse(path + key + " is " + got.dump() + ", this code implements " + want.dump());
}

// `path` is not a std::string: GCC takes a reference returned by a function that was given
// a temporary for one that may dangle
const json & expect_object(const json & object, const char * path, const char * key) {
    const json & got = member(object, key);
    if (!got.is_object()) refuse(std::string(path) + key + " is " + got.dump() + ", not an object");
    return got;
}

// ids the weights were trained with: a vocabulary that has them elsewhere belongs to other weights
struct SpecialId { const char * token; int32_t id; };
constexpr SpecialId kSpecialIds[] = {
    {"<pad>", 0}, {"<bos>", kBos}, {"<eot>", kEot}, {"<soa>", kSoa}, {"<slot>", kSlot}, {"<eoa>", kEoa}, {"<en>", 6}, {"<vi>", 7},
};

} // namespace

struct Frontend::Tokenizer {
    struct Merge { uint32_t rank; int32_t id; };
    struct AddedToken { std::u32string content; int32_t id; };

    std::unordered_map<char32_t, int32_t> chars;  // the tokens of one code point
    std::unordered_map<uint64_t, Merge>   merges; // by pair_key()
    std::vector<AddedToken>               added;  // found in the text before anything else
    int32_t                               unk = 0;

    static uint64_t pair_key(int32_t left, int32_t right) { return (uint64_t(uint32_t(left)) << 32) | uint32_t(right); }

    const Merge * merge_of(int32_t left, int32_t right) const {
        const auto it = merges.find(pair_key(left, right));
        return it == merges.end() ? nullptr : &it->second;
    }

    explicit Tokenizer(const std::string & tokenizer_json);
    void encode_word(const char32_t * word, size_t n, std::vector<int32_t> & ids) const;
    void encode_text(const char32_t * text, size_t n, std::vector<int32_t> & ids) const;
};

// Everything that changes the ids is checked: a tokenizer.json with another normalizer,
// other pieces or another model would load and give ids the weights were not trained on.
Frontend::Tokenizer::Tokenizer(const std::string & tokenizer_json) {
    json root;
    try {
        root = json::parse(tokenizer_json);
    } catch (const json::exception & e) {
        refuse(e.what());
    }
    if (!root.is_object()) refuse("the document is " + std::string(root.type_name()) + ", not an object");

    // these would cut, pad or wrap the ids
    for (const char * key : {"truncation", "padding", "post_processor"}) expect(root, "", key, nullptr);
    expect(root, "", "normalizer",
           json::parse(R"({"type":"Sequence","normalizers":[{"type":"NFC"},)"
                       R"({"type":"Replace","pattern":{"Regex":"\\s+"},"content":" "}]})"));
    expect(root, "", "pre_tokenizer",
           json::parse(R"({"type":"Sequence","pretokenizers":[)"
                       R"({"type":"Split","pattern":{"Regex":"\\s+"},"behavior":"Isolated","invert":false},)"
                       R"({"type":"Punctuation","behavior":"Isolated"},{"type":"Digits","individual_digits":true}]})"));

    const json & model = expect_object(root, "", "model");
    expect(model, "model.", "type", "BPE");
    expect(model, "model.", "unk_token", "<unk>");
    for (const char * key : {"dropout", "continuing_subword_prefix", "end_of_word_suffix"}) expect(model, "model.", key, nullptr);
    for (const char * key : {"fuse_unk", "byte_fallback", "ignore_merges"}) {
        if (model.contains(key)) expect(model, "model.", key, false);
    }
    for (const auto & item : model.items()) {
        static const char * const kKnown[] = {"type", "dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix",
                                              "fuse_unk", "byte_fallback", "ignore_merges", "vocab", "merges"};
        const std::string & key = item.key();
        if (std::none_of(std::begin(kKnown), std::end(kKnown), [&](const char * known) { return key == known; })) {
            refuse("model." + key + " is " + item.value().dump() + ", an option this code does not implement");
        }
    }

    std::unordered_map<std::string, int32_t> vocab;
    const json & vocab_json = expect_object(model, "model.", "vocab");
    vocab.reserve(vocab_json.size());
    for (const auto & item : vocab_json.items()) {
        const json & id = item.value();
        if (!id.is_number_integer() || id.get<int64_t>() < 0 || id.get<int64_t>() > INT32_MAX) {
            refuse("model.vocab: the id of '" + item.key() + "' is " + id.dump() + ", not an id");
        }
        vocab[item.key()] = id.get<int32_t>();
        const std::u32string token = decode_utf8(item.key());
        if (token.size() == 1) chars[token[0]] = id.get<int32_t>();
    }
    const auto id_of = [&](const std::string & token, const std::string & where) {
        const auto it = vocab.find(token);
        if (it == vocab.end()) refuse(where + " '" + token + "' is not in model.vocab");
        return it->second;
    };
    for (const SpecialId & special : kSpecialIds) {
        const int32_t id = id_of(special.token, "the special token");
        if (id != special.id) {
            refuse("model.vocab: '" + std::string(special.token) + "' has id " + std::to_string(id) + ", the weights need " +
                   std::to_string(special.id));
        }
    }
    unk = id_of("<unk>", "model.unk_token");

    // A merge is a pair of tokens: ["a", "b"], or "a b" in older files.
    const json & merges_json = member(model, "merges");
    if (!merges_json.is_array()) refuse(std::string("model.merges is ") + merges_json.type_name() + ", not an array");
    merges.reserve(merges_json.size());
    uint32_t rank = 0;
    for (size_t i = 0; i < merges_json.size(); ++i) {
        const json & m     = merges_json[i];
        const std::string where = "model.merges[" + std::to_string(i) + "]";
        std::string  left, right;
        if (m.is_array() && m.size() == 2 && m[0].is_string() && m[1].is_string()) {
            left  = m[0].get<std::string>();
            right = m[1].get<std::string>();
        } else if (m.is_string()) {
            const std::string line = m.get<std::string>();
            if (line.rfind("#version", 0) == 0) continue; // the header of a merges.txt
            const size_t space = line.find(' ');
            if (space == std::string::npos || line.find(' ', space + 1) != std::string::npos) {
                refuse(where + " is " + m.dump() + ", not two tokens with a space between them");
            }
            left  = line.substr(0, space);
            right = line.substr(space + 1);
        } else {
            refuse(where + " is " + m.dump() + ", not a pair of tokens");
        }
        const int32_t a = id_of(left, where + ": the token"), b = id_of(right, where + ": the token");
        // a pair listed twice keeps its last rank, as in the library
        merges[pair_key(a, b)] = Merge{rank, id_of(left + right, where + ": the merged token")};
        ++rank;
    }

    // Added tokens are cut out of the text as it comes, before the normalizer. One that
    // is matched after it, or with the whitespace around it, is another search.
    const json & added_json = member(root, "added_tokens");
    if (!added_json.is_null() && !added_json.is_array()) {
        refuse(std::string("added_tokens is ") + added_json.type_name() + ", not an array");
    }
    for (size_t i = 0; i < added_json.size(); ++i) {
        const json &      t    = added_json[i];
        const std::string path = "added_tokens[" + std::to_string(i) + "].";
        if (!t.is_object()) refuse("added_tokens[" + std::to_string(i) + "] is " + t.dump() + ", not an object");
        for (const char * key : {"single_word", "lstrip", "rstrip", "normalized"}) expect(t, path, key, false);
        const json & content = member(t, "content");
        if (!content.is_string() || content.get<std::string>().empty()) refuse(path + "content is " + content.dump() + ", not a token");
        const int32_t id = id_of(content.get<std::string>(), path + "content");
        if (member(t, "id") != json(id)) {
            refuse(path + "id is " + member(t, "id").dump() + ", model.vocab has '" + content.get<std::string>() + "' at " +
                   std::to_string(id));
        }
        added.push_back({decode_utf8(content.get<std::string>()), id});
    }
}

// The BPE of one word: its code points, then the merges by rank, the leftmost first.
// This is the library's queue, entry for entry: a queued pair whose symbols have
// changed is still merged when the pair now there gives the same token, which a plain
// "lowest rank first" loop would do later, or not at all.
void Frontend::Tokenizer::encode_word(const char32_t * word, size_t n, std::vector<int32_t> & ids) const {
    struct Symbol { int32_t id; int prev, next; bool merged; };
    struct Candidate { uint32_t rank; int pos; int32_t id; };
    struct After {
        bool operator()(const Candidate & a, const Candidate & b) const { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; }
    };

    std::vector<Symbol> symbols(n);
    for (size_t i = 0; i < n; ++i) {
        const auto it = chars.find(word[i]);
        // every unknown code point is an <unk> of its own
        symbols[i] = {it == chars.end() ? unk : it->second, int(i) - 1, i + 1 < n ? int(i) + 1 : -1, false};
    }
    std::priority_queue<Candidate, std::vector<Candidate>, After> queue;
    for (size_t i = 0; i + 1 < n; ++i) {
        if (const Merge * m = merge_of(symbols[i].id, symbols[i + 1].id)) queue.push({m->rank, int(i), m->id});
    }
    while (!queue.empty()) {
        const Candidate top = queue.top();
        queue.pop();
        Symbol & left = symbols[size_t(top.pos)];
        if (left.merged || left.next < 0) continue;
        const Symbol  right = symbols[size_t(left.next)];
        const Merge * now   = merge_of(left.id, right.id);
        if (now == nullptr || now->id != top.id) continue;

        symbols[size_t(left.next)].merged = true;
        left.id   = top.id;
        left.next = right.next;
        if (left.next >= 0) symbols[size_t(left.next)].prev = top.pos;
        if (left.prev >= 0) {
            if (const Merge * m = merge_of(symbols[size_t(left.prev)].id, left.id)) queue.push({m->rank, left.prev, m->id});
        }
        if (left.next >= 0) {
            if (const Merge * m = merge_of(left.id, symbols[size_t(left.next)].id)) queue.push({m->rank, top.pos, m->id});
        }
    }
    for (const Symbol & s : symbols) {
        if (!s.merged) ids.push_back(s.id);
    }
}

// The pieces of normalized text without added tokens: a space, a punctuation mark and a
// digit are each one, and what is between them is a word.
void Frontend::Tokenizer::encode_text(const char32_t * text, size_t n, std::vector<int32_t> & ids) const {
    size_t word = 0;
    for (size_t i = 0; i <= n; ++i) {
        if (i < n && text[i] != U' ' && !contains(kPunctuation, text[i]) && !contains(kNumeric, text[i])) continue;
        if (i > word) encode_word(text + word, i - word, ids);
        if (i < n) encode_word(text + i, 1, ids);
        word = i + 1;
    }
}

Frontend::Frontend(const std::string & tokenizer_json) : tok_(std::make_unique<Tokenizer>(tokenizer_json)) {}

Frontend::~Frontend() = default;

std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    // A segment has no '<' or '>' left, so its ids hold no <eot> but the one added here.
    std::vector<int32_t> ids;
    for (const std::string & segment : segments(text)) {
        ids.push_back(kBos);
        const std::vector<int32_t> body = encode(segment);
        ids.insert(ids.end(), body.begin(), body.end());
        ids.push_back(kEot);
    }
    return ids;
}

std::string Frontend::nfc(const std::string & text) {
    return encode_utf8(to_nfc(decode_utf8(text)));
}

std::vector<std::string> Frontend::segments(const std::string & text) {
    // TODO: read out Vietnamese numbers, dates, units and abbreviations here, before the punctuation rules
    std::vector<std::string> out;
    for (const std::u32string & chunk : chunk_text(normalize_punctuation(decode_utf8(text)), kMaxChars)) {
        const std::u32string segment = clean_segment_punctuation(chunk);
        if (!segment.empty()) out.push_back(encode_utf8(segment));
    }
    return out;
}

std::vector<int32_t> Frontend::encode(const std::string & segment) const {
    // The training code normalizes the whole text before the tokenizer sees it: NFC, then
    // every whitespace run to one space. The tokenizer's own normalizer finds nothing
    // left to do (its whitespace is a subset of this one), so U+0020 is the only
    // whitespace its pieces can have.
    const std::u32string nfc_text = to_nfc(decode_utf8(segment));
    std::u32string       text;
    text.reserve(nfc_text.size());
    for (size_t i = 0; i < nfc_text.size();) {
        if (!is_space(nfc_text[i])) {
            text.push_back(nfc_text[i++]);
            continue;
        }
        while (i < nfc_text.size() && is_space(nfc_text[i])) ++i;
        text.push_back(U' ');
    }

    std::vector<int32_t> ids;
    ids.reserve(text.size());
    size_t rest = 0; // the text since the last added token
    for (size_t i = 0; i < text.size();) {
        // the leftmost added token, and the longest of those that start there
        const Tokenizer::AddedToken * found = nullptr;
        for (const Tokenizer::AddedToken & t : tok_->added) {
            if (text.compare(i, t.content.size(), t.content) == 0 && (found == nullptr || t.content.size() > found->content.size())) {
                found = &t;
            }
        }
        if (found == nullptr) {
            ++i;
            continue;
        }
        tok_->encode_text(text.data() + rest, i - rest, ids);
        ids.push_back(found->id);
        i += found->content.size();
        rest = i;
    }
    tok_->encode_text(text.data() + rest, text.size() - rest, ids);
    return ids;
}

} // namespace vwedjat::zerotts_tts_streaming
