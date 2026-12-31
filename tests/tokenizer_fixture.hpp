// A small Hugging Face tokenizer.json for tests: byte-level BPE in the layout
// layers::BpeTokenizer reads.

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tokenizer_fixture {

// A token's bytes as a JSON string of ByteLevel text: bytes 0x21-0x7E, 0xA1-0xAC and
// 0xAE-0xFF are the code points of the same number, the others U+0100 + n in increasing order.
inline std::string byte_level_json(const std::string & bytes) {
    static const std::vector<int> code = [] {
        std::vector<int> c(256);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool own = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            c[size_t(b)] = own ? b : 0x100 + n++;
        }
        return c;
    }();
    std::string out = "\"";
    for (const char ch : bytes) {
        const int cp = code[uint8_t(ch)];
        if (cp == '"' || cp == '\\') {
            out += '\\';
            out += char(cp);
        } else if (cp < 0x80) {
            out += char(cp);
        } else { // two UTF-8 bytes: every code point here is below U+0800
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        }
    }
    return out + "\"";
}

struct Variant {
    std::string model_type    = "BPE";
    std::string normalizer    = "null";
    bool        use_regex     = false;
    bool        ignore_merges = true;
    std::string vocab_extra;                // JSON put behind the vocabulary's entries: , "zz": 269
    std::string unk_id        = "0";        // the id of <unk> among the added tokens, as the file spells it
    std::vector<std::string> more_special;  // special tokens behind the vocabulary: ids 269, 270, ...
};

// Ids 0-2: <unk>, <s>, </s>. Ids 3-258: the 256 bytes. Then the entries the merges build
// (he, ll, hell) and entries no merge builds, which only a piece of exactly those bytes gets.
inline std::string write_tokenizer(const std::filesystem::path & path, const Variant & v = {}) {
    const std::vector<std::string> extra = {"he", "ll", "hell", " hello", " b", " US", "12", " !!\n", " \n\n", "  "};
    std::string vocab = R"("<unk>": 0, "<s>": 1, "</s>": 2)";
    for (int b = 0; b < 256; ++b) vocab += ", " + byte_level_json(std::string(1, char(b))) + ": " + std::to_string(3 + b);
    for (size_t i = 0; i < extra.size(); ++i) vocab += ", " + byte_level_json(extra[i]) + ": " + std::to_string(259 + i);

    auto added = [](int id, const char * text) {
        return std::string(R"({"id": )") + std::to_string(id) + R"(, "content": ")" + text +
               R"(", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})";
    };
    const std::string regex =
        R"([^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+)"
        R"(|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*)"
        R"(|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)";
    auto added_as = [](const std::string & id, const std::string & text) {
        return R"({"id": )" + id + R"(, "content": ")" + text +
               R"(", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})";
    };
    std::string more;
    for (size_t i = 0; i < v.more_special.size(); ++i) {
        more += ", " + added_as(std::to_string(259 + extra.size() + i), v.more_special[i]);
    }
    std::ofstream(path, std::ios::binary)
        << R"({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [)"
        << added_as(v.unk_id, "<unk>") << ", " << added(1, "<s>") << ", " << added(2, "</s>") << more << "],\n"
        << R"("normalizer": )" << v.normalizer << ",\n"
        << R"("pre_tokenizer": {"type": "Sequence", "pretokenizers": [)"
        << R"({"type": "Split", "pattern": {"Regex": ")" << regex << R"("}, "behavior": "Isolated", "invert": false}, )"
        << R"({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": )"
        << (v.use_regex ? "true" : "false") << "}]},\n"
        << R"("post_processor": null, )"
        << R"("decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},)" << "\n"
        << R"("model": {"type": ")" << v.model_type << R"(", "dropout": null, "unk_token": null, )"
        << R"("continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, )"
        << R"("ignore_merges": )" << (v.ignore_merges ? "true" : "false") << ",\n"
        << R"("vocab": {)" << vocab << v.vocab_extra << "},\n"
        << R"("merges": [["h", "e"], ["l", "l"], ["he", "ll"]]}})" << "\n";
    return path.string();
}

} // namespace tokenizer_fixture
