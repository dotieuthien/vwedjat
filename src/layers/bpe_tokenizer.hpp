// Copyright The HuggingFace Inc. team.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Byte-level BPE as a Hugging Face tokenizer.json describes it: added tokens cut out of the
// text, the rest split into pieces by a regular expression, each piece a vocabulary entry or
// its bytes merged by rank. The one layout written is the one the checkpoints here use;
// load() refuses the others.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vwedjat::layers {

class BpeTokenizer {
public:
    // std::runtime_error, naming the file and the key, for a file that cannot be read or
    // that asks for something not implemented here.
    static BpeTokenizer load(const std::string & tokenizer_json);

    size_t vocab_size() const { return tokens_.size(); } // added tokens included

    // Ids of `text`; nothing is added in front or behind. An added token written in the
    // text becomes its id. std::runtime_error for a byte >= 0x80: the split is written for
    // ASCII only.
    std::vector<int32_t> encode(const std::string & text) const;

    // The tokens' bytes in a row, added tokens as their text. Any ids in range: the bytes of
    // a token need not be whole UTF-8 characters. std::runtime_error for an id out of range.
    std::string decode(const std::vector<int32_t> & ids) const;

    const std::string & token_bytes(int32_t id) const;               // what decode({id}) returns
    int32_t             token_id(const std::string & added_token) const; // -1 when there is none
    bool                is_special(int32_t id) const;

private:
    struct Merge {
        uint32_t rank; // its place in the file: the lowest is applied first
        int32_t  id;   // of the two tokens joined
    };

    void encode_text(const char * text, size_t n, std::vector<int32_t> & out) const;
    void encode_piece(const char * piece, size_t n, std::vector<int32_t> & out) const;
    void check_id(int32_t id) const;

    std::string                              path_;
    std::vector<std::string>                 tokens_;  // id -> bytes
    std::vector<bool>                        special_;
    std::unordered_map<std::string, int32_t> ids_;     // bytes -> id, the added tokens left out
    std::unordered_map<std::string, int32_t> added_;   // an added token's text -> id
    size_t                                   added_max_ = 0;      // bytes of the longest added token
    bool                                     added_first_[256] = {}; // bytes an added token starts with
    std::unordered_map<uint64_t, Merge>      merges_;  // left id << 32 | right id
    int32_t                                  byte_ids_[256] = {};
};

} // namespace vwedjat::layers
