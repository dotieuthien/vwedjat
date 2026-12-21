// UTF-8, NFC (Unicode Standard Annex #15) and the character classes of unicode.hpp. The
// tables are unicode_data.cpp.

#include "layers/tokenizer/unicode.hpp"

#include "layers/tokenizer/unicode_data.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::layers::unicode {
namespace {

constexpr char32_t kReplacement = 0xFFFD;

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

bool contains(const Table<CodeRange> & table, char32_t c) {
    const CodeRange * it = std::upper_bound(std::begin(table), std::end(table), uint32_t(c),
                                            [](uint32_t code, const CodeRange & r) { return code < r.first; });
    return it != std::begin(table) && uint32_t(c) <= (it - 1)->last;
}

char32_t map_case(const Table<CaseRun> & table, char32_t c) {
    const CaseRun * it = std::upper_bound(std::begin(table), std::end(table), uint32_t(c),
                                          [](uint32_t code, const CaseRun & r) { return code < r.first; });
    if (it == std::begin(table)) return c;
    const CaseRun & r = *(it - 1);
    if (uint32_t(c) > r.last || (uint32_t(c) - r.first) % r.step != 0) return c;
    return char32_t(int64_t(c) + r.delta);
}

//
// NFC (Unicode Standard Annex #15)
//

uint32_t combining_class(char32_t c) {
    if (c < kCombining.begin()->first) return 0;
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

} // namespace

//
// UTF-8
//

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

std::string encode_utf8(const std::u32string & s) {
    std::string out;
    out.reserve(s.size());
    for (const char32_t c : s) append_utf8(out, c);
    return out;
}

//
// character classes
//

bool is_python_space(char32_t c) { return contains(kPythonSpace, c); }
bool is_python_word(char32_t c) { return c == U'_' || contains(kPythonAlnum, c); }
bool is_python_upper(char32_t c) { return contains(kPythonUpper, c); }
bool is_python_lower(char32_t c) { return contains(kPythonLower, c); }
char32_t to_lower(char32_t c) { return map_case(kToLower, c); }
char32_t to_upper(char32_t c) { return map_case(kToUpper, c); }
bool is_tokenizers_punctuation(char32_t c) { return contains(kTokenizersPunctuation, c); }
bool is_tokenizers_digit(char32_t c) { return contains(kTokenizersDigit, c); }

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

} // namespace vwedjat::layers::unicode
