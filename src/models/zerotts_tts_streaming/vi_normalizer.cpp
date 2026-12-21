// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The number rules and the abbreviation list (vi_abbreviations.txt) come there from
// soe-vinorm, Copyright (c) 2025 Vinh Dang, MIT: see LICENSE.soe-vinorm.

// Vietnamese text normalization for ZeroTTS: the written forms the model was not trained
// to voice become the words a speaker says. Dates, clock times, versions, fractions,
// degrees, percentages, numbers with their separators and signs, small sums, acronyms of
// a list, and '@'. URLs and e-mail addresses are left as they are, and so is everything
// else: money, units, ranges, Roman numerals without a cue word.
//
// The rules are one regular expression in the training code's package, an alternation
// whose first alternative that matches at a position wins. They are matched by hand here,
// in that order, each comment giving its expression; where an expression can match in
// several ways, the ways are tried in the order a backtracking matcher tries them.
// \d is 0 to 9 here. In the package it is every decimal digit of Unicode, and a number
// written in another script is then read as nothing: here it stays as written.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include "layers/tokenizer/unicode.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// vi_abbreviations.txt, embedded by cmake/embed.cmake
extern const unsigned char vwedjat_zerotts_vi_abbreviations[];
extern const std::size_t   vwedjat_zerotts_vi_abbreviations_size;

namespace vwedjat::zerotts_tts_streaming {

using layers::unicode::decode_utf8;
using layers::unicode::encode_utf8;
using layers::unicode::to_lower;
using layers::unicode::to_nfc;
using layers::unicode::to_upper;

namespace {

using S = std::u32string;
constexpr size_t npos = S::npos;

bool is_digit(char32_t c) { return c >= U'0' && c <= U'9'; }
bool is_space(char32_t c) { return layers::unicode::is_python_space(c); }
bool is_word(char32_t c) { return layers::unicode::is_python_word(c); }             // \w
bool is_alnum(char32_t c) { return c != U'_' && layers::unicode::is_python_word(c); } // str.isalnum()

bool one_of(char32_t c, const char32_t * set) {
    for (; *set != 0; ++set) {
        if (*set == c) return true;
    }
    return false;
}

// The letter classes of the expressions, as they are written there: the range at the end
// of each holds the precomposed letters of both cases, which alternate in Unicode.
bool vn_upper(char32_t c) {
    // A-Z, 22 capitals with an accent of Latin-1 and Latin Extended, U+1EA0 to U+1EF8
    static const char32_t kAccented[] =
        U"\u00c0\u00c1\u00c2\u00c3\u00c8\u00c9\u00ca\u00cc\u00cd\u00d2\u00d3"
        U"\u00d4\u00d5\u00d9\u00da\u00dd\u0102\u0110\u0128\u0168\u01a0\u01af";
    return (c >= U'A' && c <= U'Z') || one_of(c, kAccented) || (c >= 0x1EA0 && c <= 0x1EF8);
}
bool vn_lower(char32_t c) {
    // a-z, their 22 small letters, U+1EA1 to U+1EF9
    static const char32_t kAccented[] =
        U"\u00e0\u00e1\u00e2\u00e3\u00e8\u00e9\u00ea\u00ec\u00ed\u00f2\u00f3"
        U"\u00f4\u00f5\u00f9\u00fa\u00fd\u0103\u0111\u0129\u0169\u01a1\u01b0";
    return (c >= U'a' && c <= U'z') || one_of(c, kAccented) || (c >= 0x1EA1 && c <= 0x1EF9);
}

S strip(const S & s) {
    size_t b = 0, e = s.size();
    while (b < e && is_space(s[b])) ++b;
    while (e > b && is_space(s[e - 1])) --e;
    return s.substr(b, e - b);
}

S rstrip(const S & s) {
    size_t e = s.size();
    while (e > 0 && is_space(s[e - 1])) --e;
    return s.substr(0, e);
}

bool ends_with(const S & s, const S & tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

void replace_all(S & s, const S & from, const S & to) {
    for (size_t at = s.find(from); at != npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

S lowered(const S & s) {
    S out = s;
    for (char32_t & c : out) c = to_lower(c);
    return out;
}

//
// numbers
//

const char32_t * digit_word(char32_t c) {
    static const char32_t * const kWords[10] = {U"kh\u00f4ng", U"m\u1ed9t", U"hai", U"ba", U"b\u1ed1n", U"n\u0103m", U"s\u00e1u", U"b\u1ea3y", U"t\u00e1m", U"ch\u00edn"};
    if (is_digit(c)) return kWords[c - U'0'];
    return c == U',' ? U"ph\u1ea9y" : nullptr;
}

S word_of(char32_t c) {
    const char32_t * word = digit_word(c);
    return word ? S(word) : S(1, c);
}

// the characters one by one: "2024" -> "hai khong hai bon"
S expand_digit(const S & digits) {
    S out;
    for (const char32_t c : digits) {
        if (c == U' ') continue;
        if (!out.empty()) out.push_back(U' ');
        if (const char32_t * word = digit_word(c)) out += word;
        else out.push_back(c);
    }
    return out;
}

struct TooLarge {};

// One group of three digits and its scale: "250" at scale 1 -> "hai tram nam muoi nghin".
// A group of zeros is silent. A comma can stand where a digit does, in a number with
// several of them, and is read as the decimal comma.
S speak_chunk(const S & chunk, size_t scale_index) {
    static const char32_t * const kUnitSingle[3] = {U"", U"m\u01b0\u01a1i", U"tr\u0103m"};
    static const char32_t * const kUnitTriple[7] = {U"", U"ngh\u00ecn", U"tri\u1ec7u", U"t\u1ef7", U"ngh\u00ecn t\u1ef7", U"tri\u1ec7u t\u1ef7", U"t\u1ef7 t\u1ef7"};
    if (chunk == U"000") return S();

    const int n = int(chunk.size());
    S result;
    for (int pos = n - 1; pos >= 0; --pos) {
        const char32_t c = chunk[size_t(pos)];
        if (pos == n - 1 && c == U'0' && n > 1) {
            // a last zero: "hai muoi", not "hai muoi khong"
        } else if (pos == n - 2 && (c == U'1' || c == U'0')) {
            const char32_t next = chunk[size_t(pos) + 1];
            if (pos == 0 && c == U'0') {
            } else if (c == U'1') {
                result = next != U'0' ? S(U"m\u01b0\u1eddi ") + word_of(next) : S(U"m\u01b0\u1eddi");
            } else {
                result = next != U'0' ? S(U"linh ") + word_of(next) : S();
            }
        } else {
            result = word_of(c) + U" " + kUnitSingle[n - pos - 1] + (result.empty() ? S() : U" " + result);
        }
    }
    if (scale_index >= 7) throw TooLarge{};
    return strip(strip(result) + U" " + kUnitTriple[scale_index]);
}

// [-+]?[0-9.,]+ at `i`: its end, or npos
size_t signed_run(const S & s, size_t i) {
    size_t q = i;
    const auto in_run = [&](size_t k) { return k < s.size() && (is_digit(s[k]) || s[k] == U'.' || s[k] == U','); };
    if (q < s.size() && (s[q] == U'-' || s[q] == U'+') && in_run(q + 1)) ++q;
    if (!in_run(q)) return npos;
    while (in_run(q)) ++q;
    return q;
}

// An integer, a decimal or a small sum, spoken: the sign, '.' between groups of thousands,
// ',' as the decimal comma, '.' as a decimal point when at most two digits follow it, and
// the operators between numbers. A number too large for the scales is read digit by digit.
S expand_number(S number) {
    try {
        if (number.empty()) throw TooLarge{};
        S sign;
        if (number[0] == U'-' || number[0] == U'+') {
            sign = number[0] == U'+' ? U"c\u1ed9ng" : U"tr\u1eeb";
            number.erase(0, 1);
        }
        while (number.size() > 1 && number[0] == U'0' && is_digit(number[1])) number.erase(0, 1);
        number = strip(number);

        // more than one number, or something beside it: each number is spoken, then the
        // operators between them
        std::vector<S> runs;
        for (size_t i = 0; i < number.size();) {
            const size_t e = signed_run(number, i);
            if (e == npos) {
                ++i;
                continue;
            }
            runs.push_back(number.substr(i, e - i));
            i = e;
        }
        if (runs.size() > 1 || (!runs.empty() && runs[0] != number)) {
            // \s*([-+]?[0-9.,]+)\s* -> " <spoken> "
            S out;
            for (size_t i = 0; i < number.size();) {
                size_t q = i;
                while (q < number.size() && is_space(number[q])) ++q;
                const size_t e = signed_run(number, q);
                if (e == npos) {
                    out.push_back(number[i]);
                    ++i;
                    continue;
                }
                out += U" " + expand_number(number.substr(q, e - q)) + U" ";
                i = e;
                while (i < number.size() && is_space(number[i])) ++i;
            }
            out = strip(out);
            S spoken;
            for (const char32_t c : out) {
                switch (c) {
                case U'+': spoken += U"c\u1ed9ng"; break;
                case U'-': spoken += U"tr\u1eeb"; break;
                case U'*': spoken += U"nh\u00e2n"; break;
                case U'/': spoken += U"chia"; break;
                case U'^': spoken += U"m\u0169"; break;
                default:   spoken.push_back(c);
                }
            }
            return spoken;
        }

        S kept;
        for (const char32_t c : number) {
            if (is_digit(c) || c == U'.' || c == U',') kept.push_back(c);
        }
        number = kept;
        const auto without = [](const S & s, char32_t drop) {
            S out;
            for (const char32_t c : s) {
                if (c != drop) out.push_back(c);
            }
            return out;
        };

        S decimal;
        const size_t dot = number.find(U'.');
        if (std::count(number.begin(), number.end(), U',') == 1) {
            number = without(number, U'.');
            const size_t comma = number.find(U',');
            decimal = U"ph\u1ea9y " + expand_digit(number.substr(comma + 1));
            number  = number.substr(0, comma);
        } else if (std::count(number.begin(), number.end(), U'.') == 1 && number.size() - dot <= 3) {
            number = without(number, U',');
            const size_t point = number.find(U'.');
            decimal = U"ch\u1ea5m " + expand_digit(number.substr(point + 1));
            number  = number.substr(0, point);
        } else {
            number = without(number, U'.');
        }

        // groups of three from the right, a shorter one first
        std::vector<S> chunks;
        const size_t lead = number.size() % 3;
        if (lead != 0) chunks.push_back(number.substr(0, lead));
        for (size_t i = lead; i + 3 <= number.size(); i += 3) chunks.push_back(number.substr(i, 3));

        S body;
        for (size_t i = 0; i < chunks.size(); ++i) {
            const S spoken = speak_chunk(chunks[i], chunks.size() - i - 1);
            if (spoken.empty()) continue;
            if (!body.empty()) body.push_back(U' ');
            body += spoken;
        }
        // 15 "muoi lam", 21 "hai muoi mot" with its own tone, 24 "hai muoi tu", 104 "linh tu"
        replace_all(body, U"m\u01b0\u1eddi n\u0103m", U"m\u01b0\u1eddi l\u0103m");
        replace_all(body, U"m\u01b0\u01a1i n\u0103m", U"m\u01b0\u01a1i l\u0103m");
        replace_all(body, U"m\u01b0\u01a1i b\u1ed1n", U"m\u01b0\u01a1i t\u01b0");
        replace_all(body, U"m\u01b0\u01a1i m\u1ed9t", U"m\u01b0\u01a1i m\u1ed1t");
        replace_all(body, U"linh b\u1ed1n", U"linh t\u01b0");
        return strip(sign + U" " + body + U" " + decimal);
    } catch (const TooLarge &) {
        return expand_digit(number);
    }
}

// the fourth month is "thang tu", not "thang bon"
S month_word(const S & value) {
    size_t b = 0;
    while (b < value.size() && value[b] == U'0') ++b;
    return value.substr(b) == U"4" ? S(U"t\u01b0") : expand_number(value);
}

S speak_time(const S & h, const S * m, const S * s) {
    S out = expand_number(h) + U" gi\u1edd";
    // a whole hour drops its minutes, unless the seconds are written
    if (m != nullptr && (s != nullptr || m->find_first_not_of(U'0') != npos)) out += U" " + expand_number(*m) + U" ph\u00fat";
    if (s != nullptr) out += U" " + expand_number(*s) + U" gi\u00e2y";
    return out;
}

S upper(const S & s) {
    S out = s;
    for (char32_t & c : out) c = to_upper(c);
    return out;
}

S join(const std::vector<S> & parts, const S & with) {
    S out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += with;
        out += parts[i];
    }
    return out;
}

std::vector<S> split(const S & s, char32_t at) {
    std::vector<S> parts;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == at) {
            parts.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return parts;
}

//
// CamelCase
//

// A space where an acronym is glued to a word: "ChatGPT" -> "Chat GPT", "TTSModel" ->
// "TTS Model". Only a run of two or more capitals is split off, so "MacBook" and "iPhone"
// stay whole.
S split_camel_case(const S & text) {
    using layers::unicode::is_python_lower;
    using layers::unicode::is_python_upper;
    S out;
    for (size_t start = 0; start < text.size();) {
        size_t end = start;
        const bool space = is_space(text[start]);
        while (end < text.size() && is_space(text[end]) == space) ++end;
        const S token = text.substr(start, end - start);
        start = end;
        if (space || !std::any_of(token.begin(), token.end(), is_python_upper) || !std::any_of(token.begin(), token.end(), is_python_lower)) {
            out += token;
            continue;
        }
        size_t lower_run = 0;
        for (size_t i = 0; i < token.size(); ++i) {
            const char32_t c = token[i];
            if (is_python_upper(c) && i > 0) {
                size_t run = 0; // capitals from here
                while (i + run < token.size() && is_python_upper(token[i + run])) ++run;
                const bool next_lower = i + 1 < token.size() && is_python_lower(token[i + 1]);
                if (lower_run >= 2 && run >= 2) out.push_back(U' ');
                else if (is_python_upper(token[i - 1]) && next_lower) out.push_back(U' ');
            }
            lower_run = is_python_lower(c) ? lower_run + 1 : 0;
            out.push_back(c);
        }
    }
    return out;
}

//
// URLs and e-mail addresses
//

// One character of a case-insensitive expression against a lowercase ASCII letter of it,
// as Python folds: the lowercase, and the two letters it adds for 'i' and 's'.
bool same_letter(char32_t c, char32_t pattern) {
    return c == pattern || to_lower(c) == pattern || (pattern == U'i' && c == 0x0131) || (pattern == U's' && c == 0x017F);
}

// `word` (lowercase) at `i`, whatever the case: its end, or npos
size_t match_word(const S & s, size_t i, const char32_t * word) {
    for (; *word != 0; ++word, ++i) {
        if (i >= s.size() || !same_letter(s[i], *word)) return npos;
    }
    return i;
}

bool word_boundary(const S & s, size_t i) {
    const bool before = i > 0 && is_word(s[i - 1]);
    const bool after  = i < s.size() && is_word(s[i]);
    return before != after;
}

// The end of a URL or an e-mail address that starts at `i`, or npos:
//   (?:https?|ftp)://\S+ | www\.\S+ | [\w.+-]+@[\w-]+(?:\.[\w-]+)+
//   | \b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|vn|io|edu|gov|info|dev|ai)\b(?:/\S*)?
size_t match_protected(const S & s, size_t i) {
    const size_t n = s.size();
    const auto non_space = [&](size_t q) {
        while (q < n && !is_space(s[q])) ++q;
        return q;
    };
    const auto label = [&](size_t q) { // [\w-]+
        while (q < n && (is_word(s[q]) || s[q] == U'-')) ++q;
        return q;
    };
    const auto starts = [&](size_t q, const char32_t * text) {
        for (; *text != 0; ++text, ++q) {
            if (q >= n || s[q] != *text) return false;
        }
        return true;
    };

    size_t q = match_word(s, i, U"http");
    if (q != npos) {
        if (q < n && same_letter(s[q], U's') && starts(q + 1, U"://")) q += 4;
        else if (starts(q, U"://")) q += 3;
        else q = npos;
    }
    if (q == npos) {
        q = match_word(s, i, U"ftp");
        if (q != npos) q = starts(q, U"://") ? q + 3 : npos;
    }
    if (q != npos && non_space(q) > q) return non_space(q);

    q = match_word(s, i, U"www");
    if (q != npos && q < n && s[q] == U'.' && non_space(q + 1) > q + 1) return non_space(q + 1);

    // an address: the name runs up to the '@', the host has a dot
    q = i;
    while (q < n && (is_word(s[q]) || one_of(s[q], U".+-"))) ++q;
    if (q > i && q < n && s[q] == U'@') {
        size_t host = label(q + 1);
        if (host > q + 1) {
            size_t groups = 0;
            while (host < n && s[host] == U'.' && label(host + 1) > host + 1) {
                host = label(host + 1);
                ++groups;
            }
            if (groups > 0) return host;
        }
    }

    // a host name with a known ending: the last label that starts with one
    if (!word_boundary(s, i)) return npos;
    q = label(i);
    if (q == i) return npos;
    std::vector<size_t> dots; // where a label could be the ending instead
    dots.push_back(q);
    while (q < n && s[q] == U'.' && label(q + 1) > q + 1) {
        q = label(q + 1);
        dots.push_back(q);
    }
    static const char32_t * const kEndings[] = {U"com", U"net", U"org", U"vn", U"io", U"edu", U"gov", U"info", U"dev", U"ai"};
    for (size_t k = dots.size(); k-- > 0;) {
        const size_t dot = dots[k];
        if (dot >= n || s[dot] != U'.') continue;
        for (const char32_t * ending : kEndings) {
            const size_t end = match_word(s, dot + 1, ending);
            if (end == npos || !word_boundary(s, end)) continue;
            return end < n && s[end] == U'/' ? non_space(end) : end;
        }
    }
    return npos;
}

//
// the written forms
//

enum class Form {
    TimeHms, Date, MonthYear, DayMonth, TimeHm, TimeHgm, TimeH, Version, BareVersion, Fraction, Degree, Percent, Number, Prefix,
    Pair, Code, Abbreviation, At,
};

struct Match {
    Form   form = Form::At;
    size_t end  = 0;
    S      a, b, c, d; // the groups of the form, in the order of its expression
    size_t cue = 0;    // DayMonth: which cue word
};

// (?i:ngay|mung|mong|hom|sang|trua|chieu|toi|dem|tu|den|va|hoac), with their accents: the
// words that make "D/M" a day and a month and not a fraction
const char32_t * const kDateCues[13] = {U"ng\u00e0y", U"m\u00f9ng", U"m\u1ed3ng", U"h\u00f4m", U"s\u00e1ng", U"tr\u01b0a", U"chi\u1ec1u",
                                         U"t\u1ed1i",  U"\u0111\u00eam",  U"t\u1eeb",   U"\u0111\u1ebfn", U"v\u00e0",   U"ho\u1eb7c"};
constexpr size_t kCueAnd = 11, kCueOr = 12; // "va", "hoac": they only join two dates

class Scanner {
public:
    explicit Scanner(const S & s, const std::unordered_map<S, S> & readings) : s_(s), n_(s.size()), readings_(readings) {}

    // every form of the text spoken
    S run() const {
        S out;
        for (size_t i = 0; i < n_;) {
            Match m;
            if (!match(i, m)) {
                out.push_back(s_[i]);
                ++i;
                continue;
            }
            out += replacement(i, m);
            i = m.end;
        }
        return out;
    }

private:
    struct Ends {
        size_t e[4];
        int    n = 0;
        void   add(size_t end) { e[n++] = end; }
    };

    char32_t at(size_t i) const { return i < n_ ? s_[i] : char32_t(0); }
    char32_t before(size_t i) const { return i > 0 ? s_[i - 1] : char32_t(0); }
    bool     digit(size_t i) const { return is_digit(at(i)); }
    S        text(size_t b, size_t e) const { return s_.substr(b, e - b); }
    size_t   digits(size_t i) const {
        while (digit(i)) ++i;
        return i;
    }
    size_t spaces(size_t i) const {
        while (i < n_ && is_space(s_[i])) ++i;
        return i;
    }

    // the ways each of these can match at `i`, in a backtracking matcher's order
    Ends hour(size_t i) const { // [01]?\d|2[0-3]
        Ends ends;
        const char32_t c0 = at(i), c1 = at(i + 1);
        if ((c0 == U'0' || c0 == U'1') && is_digit(c1)) ends.add(i + 2);
        if (is_digit(c0)) ends.add(i + 1);
        if (c0 == U'2' && c1 >= U'0' && c1 <= U'3') ends.add(i + 2);
        return ends;
    }
    Ends minute(size_t i) const { // [0-5]?\d
        Ends ends;
        const char32_t c0 = at(i);
        if (c0 >= U'0' && c0 <= U'5' && digit(i + 1)) ends.add(i + 2);
        if (is_digit(c0)) ends.add(i + 1);
        return ends;
    }
    Ends day(size_t i) const { // 0?[1-9]|[12]\d|3[01]
        Ends ends;
        const char32_t c0 = at(i), c1 = at(i + 1);
        if (c0 == U'0' && c1 >= U'1' && c1 <= U'9') ends.add(i + 2);
        if (c0 >= U'1' && c0 <= U'9') ends.add(i + 1);
        if ((c0 == U'1' || c0 == U'2') && is_digit(c1)) ends.add(i + 2);
        if (c0 == U'3' && (c1 == U'0' || c1 == U'1')) ends.add(i + 2);
        return ends;
    }
    Ends month(size_t i) const { // 0?[1-9]|1[0-2]
        Ends ends;
        const char32_t c0 = at(i), c1 = at(i + 1);
        if (c0 == U'0' && c1 >= U'1' && c1 <= U'9') ends.add(i + 2);
        if (c0 >= U'1' && c0 <= U'9') ends.add(i + 1);
        if (c0 == U'1' && c1 >= U'0' && c1 <= U'2') ends.add(i + 2);
        return ends;
    }
    // (?![\d/-])(?!\.\d): what may not follow a date
    bool date_ends(size_t e) const { return !digit(e) && at(e) != U'/' && at(e) != U'-' && !(at(e) == U'.' && digit(e + 1)); }
    // (?!\w|\.\d|,\d): what may not follow a version
    bool version_ends(size_t e) const { return !is_word(at(e)) && !((at(e) == U'.' || at(e) == U',') && digit(e + 1)); }
    // [-+]?\d[\d.,]* at `i`: its end, or npos
    size_t operand(size_t i) const {
        if ((at(i) == U'-' || at(i) == U'+') && digit(i + 1)) ++i;
        if (!digit(i)) return npos;
        while (digit(i) || at(i) == U'.' || at(i) == U',') ++i;
        return i;
    }

    bool match(size_t i, Match & m) const {
        return time_hms(i, m) || date(i, m) || month_year(i, m) || day_month(i, m) || time_hm(i, m) || time_hgm(i, m) || time_h(i, m) ||
               version(i, m) || bare_version(i, m) || fraction(i, m) || degree(i, m) || percent(i, m) || number(i, m) || prefix(i, m) ||
               pair(i, m) || code(i, m) || abbreviation(i, m) || at_sign(i, m);
    }

    // (?<![\d:])([01]?\d|2[0-3])[:hg]([0-5]?\d)[:mp]([0-5]?\d)(?![\d:])
    bool time_hms(size_t i, Match & m) const {
        if (is_digit(before(i)) || before(i) == U':') return false;
        const Ends hours = hour(i);
        for (int a = 0; a < hours.n; ++a) {
            const size_t e1 = hours.e[a];
            if (!one_of(at(e1), U":hg")) continue;
            const Ends minutes = minute(e1 + 1);
            for (int b = 0; b < minutes.n; ++b) {
                const size_t e2 = minutes.e[b];
                if (!one_of(at(e2), U":mp")) continue;
                const Ends seconds = minute(e2 + 1);
                for (int c = 0; c < seconds.n; ++c) {
                    const size_t e3 = seconds.e[c];
                    if (digit(e3) || at(e3) == U':') continue;
                    m = Match{Form::TimeHms, e3, text(i, e1), text(e1 + 1, e2), text(e2 + 1, e3), S(), 0};
                    return true;
                }
            }
        }
        return false;
    }

    // (?<![\d/.\-])(0?[1-9]|[12]\d|3[01])([/.\-])(0?[1-9]|1[0-2])\2([12]\d{3})(?![\d/-])(?!\.\d)
    bool date(size_t i, Match & m) const {
        if (is_digit(before(i)) || one_of(before(i), U"/.-")) return false;
        const Ends days = day(i);
        for (int a = 0; a < days.n; ++a) {
            const size_t   e1  = days.e[a];
            const char32_t sep = at(e1);
            if (!one_of(sep, U"/.-")) continue;
            const Ends months = month(e1 + 1);
            for (int b = 0; b < months.n; ++b) {
                const size_t e2 = months.e[b];
                if (at(e2) != sep) continue;
                const size_t y = e2 + 1;
                if (!(at(y) == U'1' || at(y) == U'2') || digits(y + 1) < y + 4) continue;
                if (!date_ends(y + 4)) continue;
                m = Match{Form::Date, y + 4, text(i, e1), text(e1 + 1, e2), text(y, y + 4), S(), 0};
                return true;
            }
        }
        return false;
    }

    // (?<![\d/.\-])(0?[1-9]|1[0-2])[/\-](1\d{3}|20\d{2}|21\d{2})(?![\d/-])(?!\.\d)
    bool month_year(size_t i, Match & m) const {
        if (is_digit(before(i)) || one_of(before(i), U"/.-")) return false;
        const Ends months = month(i);
        for (int a = 0; a < months.n; ++a) {
            const size_t e1 = months.e[a];
            if (at(e1) != U'/' && at(e1) != U'-') continue;
            const size_t y = e1 + 1;
            if (digits(y) < y + 4) continue;
            if (!(at(y) == U'1' || (at(y) == U'2' && (at(y + 1) == U'0' || at(y + 1) == U'1')))) continue;
            if (!date_ends(y + 4)) continue;
            m = Match{Form::MonthYear, y + 4, text(i, e1), text(y, y + 4), S(), S(), 0};
            return true;
        }
        return false;
    }

    // (?<=\b)(?i:<cue>)(\s+)(0?[1-9]|[12]\d|3[01])[/\-](0?[1-9]|1[0-2])(?![\d/-])(?!\.\d)
    bool day_month(size_t i, Match & m) const {
        if (!word_boundary(s_, i)) return false;
        for (size_t cue = 0; cue < 13; ++cue) {
            const size_t e0 = match_word(s_, i, kDateCues[cue]);
            if (e0 == npos) continue;
            const size_t gap = spaces(e0);
            if (gap == e0) continue;
            const Ends days = day(gap);
            for (int a = 0; a < days.n; ++a) {
                const size_t e1 = days.e[a];
                if (at(e1) != U'/' && at(e1) != U'-') continue;
                const Ends months = month(e1 + 1);
                for (int b = 0; b < months.n; ++b) {
                    const size_t e2 = months.e[b];
                    if (!date_ends(e2)) continue;
                    m = Match{Form::DayMonth, e2, text(i, e0), text(e0, gap), text(gap, e1), text(e1 + 1, e2), cue};
                    return true;
                }
            }
        }
        return false;
    }

    // (?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])
    bool time_hm(size_t i, Match & m) const {
        if (is_digit(before(i)) || before(i) == U':') return false;
        const Ends hours = hour(i);
        for (int a = 0; a < hours.n; ++a) {
            const size_t e1 = hours.e[a];
            if (at(e1) != U':' || !(at(e1 + 1) >= U'0' && at(e1 + 1) <= U'5') || !digit(e1 + 2)) continue;
            if (digit(e1 + 3) || at(e1 + 3) == U':') continue;
            m = Match{Form::TimeHm, e1 + 3, text(i, e1), text(e1 + 1, e1 + 3), S(), S(), 0};
            return true;
        }
        return false;
    }

    // (?<![\d:])([01]?\d|2[0-3])[hg]([0-5]\d)(?![\dhg])
    bool time_hgm(size_t i, Match & m) const {
        if (is_digit(before(i)) || before(i) == U':') return false;
        const Ends hours = hour(i);
        for (int a = 0; a < hours.n; ++a) {
            const size_t e1 = hours.e[a];
            if (!one_of(at(e1), U"hg") || !(at(e1 + 1) >= U'0' && at(e1 + 1) <= U'5') || !digit(e1 + 2)) continue;
            if (digit(e1 + 3) || one_of(at(e1 + 3), U"hg")) continue;
            m = Match{Form::TimeHgm, e1 + 3, text(i, e1), text(e1 + 1, e1 + 3), S(), S(), 0};
            return true;
        }
        return false;
    }

    // (?<![\d:])([01]?\d|2[0-3])[hg](?![\w])
    bool time_h(size_t i, Match & m) const {
        if (is_digit(before(i)) || before(i) == U':') return false;
        const Ends hours = hour(i);
        for (int a = 0; a < hours.n; ++a) {
            const size_t e1 = hours.e[a];
            if (!one_of(at(e1), U"hg") || is_word(at(e1 + 1))) continue;
            m = Match{Form::TimeH, e1 + 1, text(i, e1), S(), S(), S(), 0};
            return true;
        }
        return false;
    }

    // (?<![\w.])([vV])(\d+(?:\.\d+)+)(?!\w|\.\d|,\d)
    // A shorter match ends before a digit or before ".<digit>", which may not follow: the
    // longest one is the only one.
    bool version(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.') return false;
        if (at(i) != U'v' && at(i) != U'V') return false;
        size_t e = digits(i + 1);
        if (e == i + 1) return false;
        size_t groups = 0;
        while (at(e) == U'.' && digit(e + 1)) {
            e = digits(e + 1);
            ++groups;
        }
        if (groups < 1 || !version_ends(e)) return false;
        m = Match{Form::Version, e, text(i, i + 1), text(i + 1, e), S(), S(), 0};
        return true;
    }

    // (?<![\w.,])(\d+(?:\.\d+){2,})(?!\w|\.\d|,\d)
    bool bare_version(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.' || before(i) == U',') return false;
        size_t e = digits(i);
        if (e == i) return false;
        size_t groups = 0;
        while (at(e) == U'.' && digit(e + 1)) {
            e = digits(e + 1);
            ++groups;
        }
        if (groups < 2 || !version_ends(e)) return false;
        m = Match{Form::BareVersion, e, text(i, e), S(), S(), S(), 0};
        return true;
    }

    // (?<![\w/.,])(\d+)\s*/\s*(\d+)(?![\w/,])(?!\.\d)
    bool fraction(size_t i, Match & m) const {
        if (is_word(before(i)) || one_of(before(i), U"/.,")) return false;
        const size_t e1 = digits(i);
        if (e1 == i) return false;
        const size_t slash = spaces(e1);
        if (at(slash) != U'/') return false;
        const size_t b  = spaces(slash + 1);
        const size_t e2 = digits(b);
        if (e2 == b) return false;
        if (is_word(at(e2)) || at(e2) == U'/' || at(e2) == U',' || (at(e2) == U'.' && digit(e2 + 1))) return false;
        m = Match{Form::Fraction, e2, text(i, e1), text(b, e2), S(), S(), 0};
        return true;
    }

    // (?<![\w.,])(-?\d[\d.,]*)\s*\u00b0\s*([CF])?(?![<lowercase>])
    // The unit, then no unit, then one space fewer: after a space the last test passes.
    bool degree(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.' || before(i) == U',') return false;
        size_t e1 = i;
        if (at(e1) == U'-') ++e1;
        if (!digit(e1)) return false;
        while (digit(e1) || at(e1) == U'.' || at(e1) == U',') ++e1;
        const size_t sign = spaces(e1);
        if (at(sign) != 0x00B0) return false;
        const size_t unit = spaces(sign + 1);
        if ((at(unit) == U'C' || at(unit) == U'F') && !vn_lower(at(unit + 1))) {
            m = Match{Form::Degree, unit + 1, text(i, e1), text(unit, unit + 1), S(), S(), 0};
            return true;
        }
        size_t end = unit;
        if (vn_lower(at(end))) {
            if (unit == sign + 1) return false;
            end = unit - 1;
        }
        m = Match{Form::Degree, end, text(i, e1), S(), S(), S(), 0};
        return true;
    }

    // (?<![\w.,])([-+]?\d[\d.,]*?)\s*%(?!\w)
    bool percent(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.' || before(i) == U',') return false;
        const size_t e1 = operand(i);
        if (e1 == npos) return false;
        const size_t sign = spaces(e1);
        if (at(sign) != U'%' || is_word(at(sign + 1))) return false;
        m = Match{Form::Percent, sign + 1, text(i, e1), S(), S(), S(), 0};
        return true;
    }

    // (?<![\w.,])([-+]?\d[\d.,]*(?:\s*[*^+]\s*<n>|\s+[-/]\s+<n>|[*^]\s*<n>)*)(?![.,]?\d)
    // with <n> the same [-+]?\d[\d.,]*. What follows the last number is never a digit, a
    // '.' or a ',', so the longest match always stands.
    bool number(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.' || before(i) == U',') return false;
        size_t e = operand(i);
        if (e == npos) return false;
        for (;;) {
            size_t next = npos;
            const size_t op = spaces(e);
            if (one_of(at(op), U"*^+")) next = operand(spaces(op + 1));
            if (next == npos && op > e && (at(op) == U'-' || at(op) == U'/')) {
                const size_t rhs = spaces(op + 1);
                if (rhs > op + 1) next = operand(rhs);
            }
            if (next == npos) break;
            e = next;
        }
        m = Match{Form::Number, e, text(i, e), S(), S(), S(), 0};
        return true;
    }

    // (?<![\w.])(TP|TX|TT|KP|[QPH])\.(?=\s+[<uppercase>])
    bool prefix(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.') return false;
        static const char32_t * const kPrefixes[] = {U"TP", U"TX", U"TT", U"KP", U"Q", U"P", U"H"};
        for (const char32_t * prefix : kPrefixes) {
            size_t e = i;
            const char32_t * p = prefix;
            for (; *p != 0 && at(e) == *p; ++p, ++e) {}
            if (*p != 0 || at(e) != U'.') continue;
            const size_t name = spaces(e + 1);
            if (name == e + 1 || !vn_upper(at(name))) continue;
            m = Match{Form::Prefix, e + 1, text(i, e), S(), S(), S(), 0};
            return true;
        }
        return false;
    }

    // (?<![\w/])([<uppercase>]{1,6}/[<uppercase>]{1,6})(?![\w/])
    bool pair(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'/') return false;
        size_t e1 = i;
        while (vn_upper(at(e1))) ++e1;
        if (e1 == i || e1 - i > 6 || at(e1) != U'/') return false;
        size_t e2 = e1 + 1;
        while (vn_upper(at(e2))) ++e2;
        if (e2 == e1 + 1 || e2 - e1 - 1 > 6 || is_word(at(e2)) || at(e2) == U'/') return false;
        m = Match{Form::Pair, e2, text(i, e2), S(), S(), S(), 0};
        return true;
    }

    // (?<![\w-])([<uppercase>]{1,4})-?(\d{1,6})(?![\w-])
    bool code(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'-') return false;
        size_t e1 = i;
        while (vn_upper(at(e1))) ++e1;
        if (e1 == i || e1 - i > 4) return false;
        const size_t d  = at(e1) == U'-' ? e1 + 1 : e1;
        const size_t e2 = digits(d);
        if (e2 == d || e2 - d > 6 || is_word(at(e2)) || at(e2) == U'-') return false;
        m = Match{Form::Code, e2, text(i, e1), text(d, e2), S(), S(), 0};
        return true;
    }

    // (?<![\w.])([<uppercase>][<uppercase>\d]+(?:\.[<uppercase>][<uppercase>\d]*)*)(?![<lowercase>\d])
    // The ends are tried from the longest: within the last dotted part down to its first
    // letter, then the part before it. "ABCd" is so the acronym "AB".
    bool abbreviation(size_t i, Match & m) const {
        if (is_word(before(i)) || before(i) == U'.') return false;
        if (!vn_upper(at(i))) return false;
        const auto letters = [&](size_t q) {
            while (vn_upper(at(q)) || digit(q)) ++q;
            return q;
        };
        std::vector<std::pair<size_t, size_t>> parts; // of each part, its shortest and its longest end
        size_t e = letters(i + 1);
        if (e == i + 1) return false;
        parts.push_back({i + 2, e});
        while (at(e) == U'.' && vn_upper(at(e + 1))) {
            const size_t shortest = e + 2;
            e = letters(shortest);
            parts.push_back({shortest, e});
        }
        for (size_t k = parts.size(); k-- > 0;) {
            for (size_t end = parts[k].second;; --end) {
                if (!vn_lower(at(end)) && !digit(end)) {
                    m = Match{Form::Abbreviation, end, text(i, end), S(), S(), S(), 0};
                    return true;
                }
                if (end == parts[k].first) break;
            }
        }
        return false;
    }

    bool at_sign(size_t i, Match & m) const {
        if (at(i) != U'@') return false;
        m = Match{Form::At, i + 1, S(), S(), S(), S(), 0};
        return true;
    }

    // The reading of an acronym in the list, or nothing: as it is written, without its
    // dots and hyphens, or part by part when every part of two letters or more is listed.
    std::optional<S> reading(const S & token) const {
        S bare;
        for (const char32_t c : token) {
            if (c != U'.' && c != U'-') bare.push_back(c);
        }
        for (const S * key : {&token, static_cast<const S *>(&bare)}) {
            const auto it = readings_.find(*key);
            if (it != readings_.end()) return it->second;
        }
        std::vector<S> parts;
        for (size_t b = 0; b <= token.size();) {
            size_t e = b;
            while (e < token.size() && token[e] != U'.' && token[e] != U'-') ++e;
            if (e > b) parts.push_back(token.substr(b, e - b));
            b = e + 1;
        }
        if (parts.size() < 2) return std::nullopt;
        std::vector<S> spoken;
        for (const S & part : parts) {
            const auto it = part.size() >= 2 ? readings_.find(part) : readings_.end();
            if (it == readings_.end()) return std::nullopt;
            spoken.push_back(it->second);
        }
        return join(spoken, U" ");
    }

    // the `width` characters before `i`, in lowercase
    S window(size_t i, size_t width) const { return lowered(s_.substr(i > width ? i - width : 0, std::min(i, width))); }

    S spoken(size_t start, const Match & m) const {
        switch (m.form) {
        case Form::TimeHms: return speak_time(m.a, &m.b, &m.c);
        case Form::Date:    return expand_number(m.a) + U" th\u00e1ng " + month_word(m.b) + U" n\u0103m " + expand_number(m.c);
        case Form::MonthYear: {
            // "thang" only when the text does not say it just before
            const bool said = ends_with(rstrip(window(start, 8)), U"th\u00e1ng");
            return (said ? S() : S(U"th\u00e1ng ")) + month_word(m.a) + U" n\u0103m " + expand_number(m.b);
        }
        case Form::DayMonth: {
            if (m.cue == kCueAnd || m.cue == kCueOr) {
                // these only join: a real cue has to stand before, or "3 va 4/5" is a sum
                const S    near  = window(start, 40);
                bool       found = false;
                for (size_t p = 0; p < near.size() && !found; ++p) {
                    if (!word_boundary(near, p)) continue;
                    for (const char32_t * cue : kDateCues) {
                        const S word(cue);
                        found = found || (near.compare(p, word.size(), word) == 0 && word_boundary(near, p + word.size()));
                    }
                }
                if (!found) return text(start, m.end);
            }
            return m.a + m.b + expand_number(m.c) + U" th\u00e1ng " + month_word(m.d);
        }
        case Form::TimeHm:
        case Form::TimeHgm: return speak_time(m.a, &m.b, nullptr);
        case Form::TimeH:   return speak_time(m.a, nullptr, nullptr);
        case Form::Version:
        case Form::BareVersion: {
            const S & number = m.form == Form::Version ? m.b : m.a;
            const std::vector<S> groups = split(number, U'.');
            if (m.form == Form::BareVersion) {
                // ^\d{1,3}(?:\.\d{3})+$ : groups of thousands, a number and not a version
                bool thousands = groups[0].size() <= 3;
                for (size_t k = 1; k < groups.size(); ++k) thousands = thousands && groups[k].size() == 3;
                if (thousands) return expand_number(number);
            }
            std::vector<S> spoken;
            for (const S & group : groups) spoken.push_back(expand_number(group));
            return (m.form == Form::Version ? m.a + U" " : S()) + join(spoken, U" ch\u1ea5m ");
        }
        case Form::Fraction: return expand_number(m.a) + U" tr\u00ean " + expand_number(m.b);
        case Form::Percent: {
            S number = m.a;
            while (!number.empty() && (number.back() == U'.' || number.back() == U',')) number.pop_back();
            return expand_number(number) + U" ph\u1ea7n tr\u0103m";
        }
        case Form::Number: {
            // the '.' or ',' that ends a sentence was taken with the number
            S      raw = m.a, suffix;
            size_t cut = raw.size();
            while (cut > 0 && (raw[cut - 1] == U'.' || raw[cut - 1] == U',' || is_space(raw[cut - 1]))) --cut;
            suffix = raw.substr(cut);
            raw    = raw.substr(0, cut);
            if (raw.empty()) return m.a;
            // A long run of digits is a phone or an account number, not a quantity.
            const size_t first = raw[0] == U'-' || raw[0] == U'+' ? 1 : 0;
            if (first < raw.size() && std::all_of(raw.begin() + std::ptrdiff_t(first), raw.end(), is_digit)) {
                size_t signs = 0;
                while (signs < raw.size() && (raw[signs] == U'-' || raw[signs] == U'+')) ++signs;
                if (raw.size() - signs > 8) return m.a;
            }
            // digit, letter, digit ("1m65") is one written form: half of it spoken is worse
            if (is_word(at(m.end)) && !is_digit(at(m.end)) && at(m.end) != U'_' && digit(m.end + 1)) return m.a;
            return expand_number(raw) + suffix;
        }
        case Form::Prefix: {
            const std::optional<S> full = reading(m.a);
            return full && !full->empty() ? *full : m.a;
        }
        case Form::Pair: return m.a;
        case Form::Code: {
            // an identifier: the digits one by one, never a quantity
            S out = upper(m.a) + U" ";
            for (size_t k = 0; k < m.b.size(); ++k) {
                if (k > 0) out.push_back(U' ');
                out.push_back(m.b[k]);
            }
            return out;
        }
        case Form::Degree: return expand_number(m.a) + U" \u0111\u1ed9" + (m.b == U"C" ? U" x\u00ea" : m.b == U"F" ? U" \u00e9p" : U"");
        case Form::Abbreviation: {
            // a Roman numeral after a word that counts is a number
            static const std::pair<const char32_t *, const char32_t *> kRoman[] = {
                {U"I", U"m\u1ed9t"}, {U"II", U"hai"},  {U"III", U"ba"},   {U"IV", U"b\u1ed1n"}, {U"V", U"n\u0103m"},
                {U"VI", U"s\u00e1u"}, {U"VII", U"b\u1ea3y"}, {U"VIII", U"t\u00e1m"}, {U"IX", U"ch\u00edn"}, {U"X", U"m\u01b0\u1eddi"}};
            static const char32_t * const kRomanCues[] = {U"qu\u00fd", U"th\u1ee9", U"kh\u00f3a", U"k\u1ef3", U"\u0111\u1ee3t", U"lo\u1ea1i", U"ch\u01b0\u01a1ng", U"ph\u1ea7n", U"th\u1ebf k\u1ef7"};
            for (const auto & roman : kRoman) {
                if (m.a != roman.first) continue;
                const S near = rstrip(window(start, 12));
                for (const char32_t * cue : kRomanCues) {
                    if (ends_with(near, cue)) return roman.second;
                }
            }
            const std::optional<S> full = reading(m.a);
            if (!full) return m.a;
            // said in full just before, with the acronym in brackets after it: a gloss
            const size_t width = full->size() + 4;
            const S      near  = s_.substr(start > width ? start - width : 0, std::min(start, width));
            if (ends_with(rstrip(near), U"(") && lowered(near).find(lowered(*full)) != npos) return upper(m.a);
            return full->empty() ? m.a : *full;
        }
        case Form::At: return U"a c\u00f2ng";
        }
        return text(start, m.end);
    }

    // The spoken form as a word of its own: a space where the written one touched a letter
    // or a digit ("1.250.000d"), when it changed at all.
    S replacement(size_t start, const Match & m) const {
        S out = spoken(start, m);
        if (out == text(start, m.end)) return out;
        if (is_alnum(before(start)) && !(!out.empty() && is_space(out.front()))) out.insert(out.begin(), U' ');
        if (is_alnum(at(m.end)) && !(!out.empty() && is_space(out.back()))) out.push_back(U' ');
        return out;
    }

    const S &                         s_;
    const size_t                      n_;
    const std::unordered_map<S, S> &  readings_;
};

} // namespace

struct ViNormalizer::Readings {
    std::unordered_map<S, S> of; // an acronym's first reading
};

ViNormalizer::ViNormalizer()
    : ViNormalizer(std::string(reinterpret_cast<const char *>(vwedjat_zerotts_vi_abbreviations), vwedjat_zerotts_vi_abbreviations_size)) {}

ViNormalizer::ViNormalizer(const std::string & abbreviations) : readings_(std::make_unique<Readings>()) {
    const S text = decode_utf8(abbreviations);
    for (size_t b = 0; b < text.size();) {
        size_t e = b;
        while (e < text.size() && text[e] != U'\n' && text[e] != U'\r') ++e;
        const S line = strip(text.substr(b, e - b));
        b = e + 1;
        const size_t colon = line.find(U':');
        if (line.empty() || line[0] == U'#' || colon == npos) continue;
        const size_t comma = line.find(U',', colon + 1);
        // a list twice in the file keeps its first reading
        readings_->of.emplace(line.substr(0, colon), line.substr(colon + 1, comma == npos ? npos : comma - colon - 1));
    }
}

ViNormalizer::~ViNormalizer() = default;

std::string ViNormalizer::normalize(const std::string & utf8) const {
    const S given = decode_utf8(utf8);
    if (std::all_of(given.begin(), given.end(), is_space)) return utf8;

    // NFC first: the list and the letter classes are precomposed
    const S text = to_nfc(given);
    S out;
    const auto speak = [&](size_t b, size_t e) {
        // CamelCase first: "GPT" of "ChatGPT" is an acronym only once it stands alone
        const S piece = split_camel_case(text.substr(b, e - b));
        out += Scanner(piece, readings_->of).run();
    };
    size_t last = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t end = match_protected(text, i);
        if (end == npos) {
            ++i;
            continue;
        }
        speak(last, i);
        out += text.substr(i, end - i);
        last = i = end;
    }
    speak(last, text.size());

    // a spoken form leaves two spaces where a compact one was: [ \t]{2,} -> " "
    S squeezed;
    for (size_t i = 0; i < out.size();) {
        size_t e = i;
        while (e < out.size() && (out[e] == U' ' || out[e] == U'\t')) ++e;
        if (e - i >= 2) {
            squeezed.push_back(U' ');
            i = e;
        } else {
            squeezed.push_back(out[i]);
            ++i;
        }
    }
    return encode_utf8(squeezed);
}

} // namespace vwedjat::zerotts_tts_streaming
