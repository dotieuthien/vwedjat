// Copyright The HuggingFace Inc. team.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#include "layers/bpe_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <queue>
#include <stdexcept>

namespace vwedjat::layers {

namespace {

using json = nlohmann::json;

// The one way of cutting text into pieces that encode_text() implements, as the file must
// spell it.
const char * const kSplitRegex =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// ByteLevel text shows a byte as one code point: 0x21-0x7E, 0xA1-0xAC and 0xAE-0xFF as the
// code point of the same number, every other byte as U+0100 + n in increasing order.
// The byte of a code point, -1 when it stands for none.
int byte_of(uint32_t cp) {
    static const std::vector<int> table = [] {
        std::vector<int> t(0x100 + 68, -1);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool own = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            t[size_t(own ? b : 0x100 + n++)] = b;
        }
        return t;
    }();
    return cp < table.size() ? table[cp] : -1;
}

// The bytes of a vocabulary key (UTF-8 of ByteLevel code points); false when a character
// of it stands for no byte.
bool bytes_of(const std::string & key, std::string & out) {
    out.clear();
    for (size_t i = 0; i < key.size();) {
        const uint8_t c = uint8_t(key[i]);
        uint32_t cp;
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < key.size()) {
            cp = uint32_t(c & 0x1F) << 6 | uint32_t(uint8_t(key[i + 1]) & 0x3F);
            i += 2;
        } else {
            return false; // three bytes and more: past every ByteLevel code point
        }
        const int b = byte_of(cp);
        if (b < 0) return false;
        out.push_back(char(b));
    }
    return true;
}

bool is_upper(char c)  { return c >= 'A' && c <= 'Z'; }
bool is_lower(char c)  { return c >= 'a' && c <= 'z'; }
bool is_letter(char c) { return is_upper(c) || is_lower(c); }
bool is_digit(char c)  { return c >= '0' && c <= '9'; }
bool is_break(char c)  { return c == '\r' || c == '\n'; }
bool is_space(char c)  { return c == ' ' || (c >= '\t' && c <= '\r'); } // \s: space, tab, LF, VT, FF, CR

// Bytes of the piece that starts s[i], i < n: the first of the regex's alternatives that
// matches there, for ASCII text. Every ASCII character starts one of them.
size_t piece_length(const char * s, size_t i, size_t n) {
    // [^\r\n L N]? Lu* Ll+   then   [^\r\n L N]? Lu+ Ll*
    {
        size_t j = i;
        if (!is_break(s[j]) && !is_letter(s[j]) && !is_digit(s[j])) ++j;
        size_t u = j;
        while (u < n && is_upper(s[u])) ++u;
        size_t l = u;
        while (l < n && is_lower(s[l])) ++l;
        if (l > u) return l - i;
        if (u > j) return u - i;
        // without the character in front neither matches either: it is no letter
    }
    if (is_digit(s[i])) return 1;
    // " "? [^\s L N]+ [\r\n/]*
    {
        size_t j = i;
        if (s[j] == ' ') ++j;
        size_t k = j;
        while (k < n && !is_space(s[k]) && !is_letter(s[k]) && !is_digit(s[k])) ++k;
        if (k > j) {
            while (k < n && (is_break(s[k]) || s[k] == '/')) ++k;
            return k - i;
        }
    }
    // white space is left, a run to `end`
    size_t end = i;
    while (end < n && is_space(s[end])) ++end;
    size_t last = end; // past the run's last line break
    while (last > i && !is_break(s[last - 1])) --last;
    if (last > i) return last - i;              // \s* [\r\n]+
    if (end == n || end - i == 1) return end - i; // \s+ (?!\S) at the end of the text; \s+
    return end - i - 1;                         // \s+ (?!\S): the last one goes with what follows
}

uint64_t pair_key(int32_t left, int32_t right) {
    return uint64_t(uint32_t(left)) << 32 | uint32_t(right);
}

} // namespace

BpeTokenizer BpeTokenizer::load(const std::string & tokenizer_json) {
    const std::string & path = tokenizer_json;
    auto refuse = [&](const std::string & why) { throw std::runtime_error(path + ": " + why); };

    std::ifstream in(path, std::ios::binary);
    if (!in) refuse("cannot open the tokenizer file");
    json doc;
    try {
        doc = json::parse(in);
    } catch (const json::exception & e) {
        refuse(e.what());
    }

    BpeTokenizer tok;
    tok.path_ = path;
    try {
        const json & model = doc.at("model");
        if (model.value("type", "") != "BPE") refuse("model.type = " + model.value("type", "") + "; only BPE is implemented");
        if (doc.contains("normalizer") && !doc["normalizer"].is_null()) refuse("normalizer is set; text is taken as it is");
        if (model.contains("dropout") && !model["dropout"].is_null()) refuse("model.dropout is set");
        for (const char * key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
            if (model.contains(key) && !model[key].is_null() && model[key] != "") refuse(std::string("model.") + key + " is set");
        }
        if (model.value("byte_fallback", false)) refuse("model.byte_fallback is true");
        if (!model.value("ignore_merges", false)) refuse("model.ignore_merges is false; only true is implemented");

        const json & pre = doc.at("pre_tokenizer");
        const bool sequence = pre.value("type", "") == "Sequence" && pre.contains("pretokenizers") &&
                              pre["pretokenizers"].size() == 2;
        if (!sequence) refuse("pre_tokenizer is not a Sequence of Split and ByteLevel");
        const json & split = pre["pretokenizers"][0], & byte_level = pre["pretokenizers"][1];
        if (split.value("type", "") != "Split" || byte_level.value("type", "") != "ByteLevel") {
            refuse("pre_tokenizer is not a Sequence of Split and ByteLevel");
        }
        if (!split.contains("pattern") || split["pattern"].value("Regex", "") != kSplitRegex) {
            refuse("pre_tokenizer Split pattern.Regex is not the one implemented: " + std::string(kSplitRegex));
        }
        if (split.value("behavior", "") != "Isolated") refuse("pre_tokenizer Split behavior = " + split.value("behavior", "") + "; only Isolated");
        if (split.value("invert", false)) refuse("pre_tokenizer Split invert is true");
        if (byte_level.value("add_prefix_space", true)) refuse("pre_tokenizer ByteLevel add_prefix_space is true");
        if (byte_level.value("use_regex", true)) refuse("pre_tokenizer ByteLevel use_regex is true");
        if (doc.at("decoder").value("type", "") != "ByteLevel") refuse("decoder.type is not ByteLevel");

        // ids: the vocabulary's, and the added tokens', which a file may also keep outside it.
        // Every id up to the largest must be given, so none can be past the number of entries.
        const json & vocab = model.at("vocab");
        const json added = doc.value("added_tokens", json::array());
        const size_t most = vocab.size() + added.size();
        auto id_of = [&](const json & value, const std::string & what) {
            const bool whole = value.is_number_integer() || value.is_number_unsigned();
            if (!whole || value.get<int64_t>() < 0 || uint64_t(value.get<int64_t>()) >= most) {
                refuse(what + " has id " + value.dump() + ", expected a whole number from 0 to " + std::to_string(most - 1));
            }
            return size_t(value.get<int64_t>());
        };
        size_t n = 0;
        for (const auto & [key, id] : vocab.items()) n = std::max(n, id_of(id, "model.vocab key '" + key + "'") + 1);
        for (const json & a : added) {
            n = std::max(n, id_of(a.at("id"), "added token '" + a.at("content").get<std::string>() + "'") + 1);
        }
        tok.tokens_.resize(n);
        tok.special_.assign(n, false);
        std::vector<bool> seen(n, false), is_added(n, false);

        for (const json & a : added) {
            const std::string text = a.at("content").get<std::string>();
            const size_t      id   = a.at("id").get<size_t>();
            for (const char * key : {"normalized", "lstrip", "rstrip", "single_word"}) {
                if (a.value(key, false)) refuse("added token '" + text + "' has " + key + " true");
            }
            if (text.empty() || seen[id] || tok.added_.count(text)) refuse("added token '" + text + "' is empty or given twice");
            tok.tokens_[id]  = text;
            tok.special_[id] = a.value("special", false);
            seen[id] = is_added[id] = true;
            tok.added_[text] = int32_t(id);
            tok.added_max_   = std::max(tok.added_max_, text.size());
            tok.added_first_[uint8_t(text[0])] = true;
        }
        std::string bytes;
        for (const auto & [key, value] : vocab.items()) {
            const size_t id = value.get<size_t>();
            if (is_added[id]) continue; // the vocabulary repeats the added tokens
            if (seen[id]) refuse("model.vocab gives id " + std::to_string(id) + " twice");
            if (!bytes_of(key, bytes)) refuse("model.vocab key '" + key + "' is not ByteLevel text");
            tok.tokens_[id] = bytes;
            tok.ids_[bytes] = int32_t(id);
            seen[id]        = true;
        }
        for (size_t id = 0; id < n; ++id) {
            if (!seen[id]) refuse("model.vocab has no token with id " + std::to_string(id) + " of " + std::to_string(n));
        }
        for (int b = 0; b < 256; ++b) {
            const auto it = tok.ids_.find(std::string(1, char(b)));
            if (it == tok.ids_.end()) refuse("model.vocab has no token for the byte " + std::to_string(b));
            tok.byte_ids_[b] = it->second;
        }

        // a merge is "left right" or ["left", "right"]; a pair given twice keeps its last place
        uint32_t rank = 0;
        std::string left, right;
        for (const json & m : model.at("merges")) {
            std::string l, r;
            if (m.is_string()) {
                const std::string text  = m.get<std::string>();
                const size_t      space = text.find(' ');
                if (space == std::string::npos) refuse("model.merges: '" + text + "' is not a pair");
                l = text.substr(0, space);
                r = text.substr(space + 1);
            } else {
                l = m.at(0).get<std::string>();
                r = m.at(1).get<std::string>();
            }
            if (!bytes_of(l, left) || !bytes_of(r, right)) refuse("model.merges: '" + l + " " + r + "' is not ByteLevel text");
            const auto a = tok.ids_.find(left), b = tok.ids_.find(right), ab = tok.ids_.find(left + right);
            if (a == tok.ids_.end() || b == tok.ids_.end() || ab == tok.ids_.end()) {
                refuse("model.merges: '" + l + " " + r + "' joins or gives a token that model.vocab does not have");
            }
            tok.merges_[pair_key(a->second, b->second)] = {rank++, ab->second};
        }
    } catch (const json::exception & e) {
        refuse(e.what());
    }
    return tok;
}

void BpeTokenizer::check_id(int32_t id) const {
    if (id < 0 || size_t(id) >= tokens_.size()) {
        throw std::runtime_error(path_ + ": token id " + std::to_string(id) + " is out of range: the vocabulary has " +
                                 std::to_string(tokens_.size()) + " tokens");
    }
}

const std::string & BpeTokenizer::token_bytes(int32_t id) const {
    check_id(id);
    return tokens_[size_t(id)];
}

int32_t BpeTokenizer::token_id(const std::string & added_token) const {
    const auto it = added_.find(added_token);
    return it == added_.end() ? -1 : it->second;
}

bool BpeTokenizer::is_special(int32_t id) const {
    return id >= 0 && size_t(id) < special_.size() && special_[size_t(id)];
}

std::string BpeTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (const int32_t id : ids) out += token_bytes(id);
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string & text) const {
    for (size_t i = 0; i < text.size(); ++i) {
        if (uint8_t(text[i]) >= 0x80) {
            // TODO: the Unicode classes of the split (letters, marks, numbers, white space) for non-ASCII text
            throw std::runtime_error(path_ + ": byte " + std::to_string(uint8_t(text[i])) + " at offset " + std::to_string(i) +
                                     ": non-ASCII text is not implemented");
        }
    }
    std::vector<int32_t> out;
    // the added tokens come out first, leftmost and then longest; the text between them is
    // split on its own
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        int32_t id  = -1;
        size_t  len = 0;
        if (added_first_[uint8_t(text[i])]) {
            for (len = std::min(added_max_, text.size() - i); len > 0; --len) {
                const auto it = added_.find(text.substr(i, len));
                if (it != added_.end()) {
                    id = it->second;
                    break;
                }
            }
        }
        if (id < 0) {
            ++i;
            continue;
        }
        encode_text(text.data() + start, i - start, out);
        out.push_back(id);
        i += len;
        start = i;
    }
    encode_text(text.data() + start, text.size() - start, out);
    return out;
}

void BpeTokenizer::encode_text(const char * text, size_t n, std::vector<int32_t> & out) const {
    for (size_t i = 0; i < n;) {
        const size_t len = piece_length(text, i, n);
        encode_piece(text + i, len, out);
        i += len;
    }
}

// A piece that is a vocabulary entry is that token (ignore_merges). Otherwise its bytes,
// joined two by two: of the pairs that have a merge, the one of lowest rank first, the
// leftmost of those; a pair made by a join is considered from then on.
void BpeTokenizer::encode_piece(const char * piece, size_t n, std::vector<int32_t> & out) const {
    const auto whole = ids_.find(std::string(piece, n));
    if (whole != ids_.end()) {
        out.push_back(whole->second);
        return;
    }

    struct Symbol {
        int32_t id;
        int     prev, next; // -1 at the ends
        bool    live;
    };
    struct Candidate {
        uint32_t rank;
        int      pos; // of the left symbol
        int32_t  id;  // the token the pair gave when it was queued
        bool operator<(const Candidate & o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    std::vector<Symbol> sym(n);
    for (size_t i = 0; i < n; ++i) sym[i] = {byte_ids_[uint8_t(piece[i])], int(i) - 1, i + 1 < n ? int(i) + 1 : -1, true};
    std::priority_queue<Candidate> queue;
    auto consider = [&](int pos) {
        const auto it = merges_.find(pair_key(sym[size_t(pos)].id, sym[size_t(sym[size_t(pos)].next)].id));
        if (it != merges_.end()) queue.push({it->second.rank, pos, it->second.id});
    };
    for (size_t i = 0; i + 1 < n; ++i) consider(int(i));

    while (!queue.empty()) {
        const Candidate top = queue.top();
        queue.pop();
        Symbol & left = sym[size_t(top.pos)];
        if (!left.live || left.next < 0) continue;
        Symbol & right = sym[size_t(left.next)];
        // A candidate queued before one of its symbols was joined to another: it still counts
        // when the pair now at its place gives the same token, as in the reference.
        const auto it = merges_.find(pair_key(left.id, right.id));
        if (it == merges_.end() || it->second.id != top.id) continue;

        left.id    = top.id;
        left.next  = right.next;
        right.live = false;
        if (left.next >= 0) sym[size_t(left.next)].prev = top.pos;
        if (left.prev >= 0) consider(left.prev);
        if (left.next >= 0) consider(top.pos);
    }
    for (const Symbol & s : sym) {
        if (s.live) out.push_back(s.id);
    }
}

} // namespace vwedjat::layers
