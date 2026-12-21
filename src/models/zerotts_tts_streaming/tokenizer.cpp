// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.

// The ZeroTTS tokenizer: a segment -> BPE ids. NFC, whitespace runs to one space, then the
// checkpoint's tokenizer: a Hugging Face tokenizers BPE whose pieces are the whitespace
// runs, every punctuation mark, every digit, and the words between them.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include "layers/tokenizer/unicode.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vwedjat::zerotts_tts_streaming {

using layers::unicode::decode_utf8;
using layers::unicode::encode_utf8;
using layers::unicode::is_python_space;
using layers::unicode::is_tokenizers_digit;
using layers::unicode::is_tokenizers_punctuation;
using layers::unicode::to_nfc;
using nlohmann::json;

namespace {

[[noreturn]] void refuse(const std::string & what) {
    throw std::runtime_error("tokenizer.json: " + what);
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

struct Tokenizer::Bpe {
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

    explicit Bpe(const std::string & tokenizer_json);
    void encode_word(const char32_t * word, size_t n, std::vector<int32_t> & ids) const;
    void encode_text(const char32_t * text, size_t n, std::vector<int32_t> & ids) const;
};

// Everything that changes the ids is checked: a tokenizer.json with another normalizer,
// other pieces or another model would load and give ids the weights were not trained on.
Tokenizer::Bpe::Bpe(const std::string & tokenizer_json) {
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
void Tokenizer::Bpe::encode_word(const char32_t * word, size_t n, std::vector<int32_t> & ids) const {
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
void Tokenizer::Bpe::encode_text(const char32_t * text, size_t n, std::vector<int32_t> & ids) const {
    size_t word = 0;
    for (size_t i = 0; i <= n; ++i) {
        if (i < n && text[i] != U' ' && !is_tokenizers_punctuation(text[i]) && !is_tokenizers_digit(text[i])) continue;
        if (i > word) encode_word(text + word, i - word, ids);
        if (i < n) encode_word(text + i, 1, ids);
        word = i + 1;
    }
}

Tokenizer::Tokenizer(const std::string & tokenizer_json) : bpe_(std::make_unique<Bpe>(tokenizer_json)) {}

Tokenizer::~Tokenizer() = default;

std::vector<int32_t> Tokenizer::tokenize(const std::string & text) const {
    // A segment has no '<' or '>' left, so its ids hold no <eot> but the one added here.
    std::vector<int32_t> ids;
    for (const std::string & segment : split_segments(text)) {
        ids.push_back(kBos);
        const std::vector<int32_t> body = encode(segment);
        ids.insert(ids.end(), body.begin(), body.end());
        ids.push_back(kEot);
    }
    return ids;
}

std::string Tokenizer::nfc(const std::string & text) {
    return encode_utf8(to_nfc(decode_utf8(text)));
}

std::vector<int32_t> Tokenizer::encode(const std::string & segment) const {
    // The training code normalizes the whole text before the tokenizer sees it: NFC, then
    // every whitespace run to one space. The tokenizer's own normalizer finds nothing
    // left to do (its whitespace is a subset of this one), so U+0020 is the only
    // whitespace its pieces can have.
    const std::u32string nfc_text = to_nfc(decode_utf8(segment));
    std::u32string       text;
    text.reserve(nfc_text.size());
    for (size_t i = 0; i < nfc_text.size();) {
        if (!is_python_space(nfc_text[i])) {
            text.push_back(nfc_text[i++]);
            continue;
        }
        while (i < nfc_text.size() && is_python_space(nfc_text[i])) ++i;
        text.push_back(U' ');
    }

    std::vector<int32_t> ids;
    ids.reserve(text.size());
    size_t rest = 0; // the text since the last added token
    for (size_t i = 0; i < text.size();) {
        // the leftmost added token, and the longest of those that start there
        const Bpe::AddedToken * found = nullptr;
        for (const Bpe::AddedToken & t : bpe_->added) {
            if (text.compare(i, t.content.size(), t.content) == 0 && (found == nullptr || t.content.size() > found->content.size())) {
                found = &t;
            }
        }
        if (found == nullptr) {
            ++i;
            continue;
        }
        bpe_->encode_text(text.data() + rest, i - rest, ids);
        ids.push_back(found->id);
        i += found->content.size();
        rest = i;
    }
    bpe_->encode_text(text.data() + rest, text.size() - rest, ids);
    return ids;
}

} // namespace vwedjat::zerotts_tts_streaming
