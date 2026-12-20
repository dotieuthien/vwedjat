// The text front end of ZeroTTS: NFC, the tokenizer and the segments. With the real
// tokenizer, against cases made with the reference:
//   VWEDJAT_TEST_ZEROTTS_TOKENIZER=<tokenizer.json>        (zeroweight-ai/ZeroTTS-GGUF)
//   VWEDJAT_TEST_ZEROTTS_TOKENIZER_CASES=<cases.jsonl>
// A line of the cases file is a JSON object with "text" and one of
//   "ids"       the ids of the reference's tokenizer: Hugging Face tokenizers' encode() of the text in
//               NFC with its runs of whitespace (Python's \s) replaced by one space
//   "segments"  the reference's segments: clean_segment_punctuation() of every chunk of
//               chunk_text(normalize_punctuation(text), max_chunk_sec=15.0), the empty ones dropped
//   "nfc"       unicodedata.normalize("NFC", text)

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include "zerotts_fixture.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::zerotts_tts_streaming;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1);                                                         \
        }                                                                          \
    } while (0)

using Ids = std::vector<int32_t>;
using Strings = std::vector<std::string>;

static const char * const kTokenizer = zerotts_fixture::kTokenizer;

static void test_nfc() {
    // e + dot below + circumflex, in both orders -> U+1EC7
    CHECK(Frontend::nfc("e\xcc\xa3\xcc\x82") == "\xe1\xbb\x87");
    CHECK(Frontend::nfc("e\xcc\x82\xcc\xa3") == "\xe1\xbb\x87");
    CHECK(Frontend::nfc("Vi\xe1\xbb\x87t Nam, ok!") == "Vi\xe1\xbb\x87t Nam, ok!"); // composed text is unchanged
    CHECK(Frontend::nfc("\xe1\x84\x80\xe1\x85\xa1") == "\xea\xb0\x80");               // Hangul jamo -> a syllable
    CHECK(Frontend::nfc("\xe2\x84\xab") == "\xc3\x85");                                // ANGSTROM SIGN -> U+00C5
    CHECK(Frontend::nfc("a\xcc\x81\xcc\x81") == "\xc3\xa1\xcc\x81");                   // the second accent stays
    CHECK(Frontend::nfc("") == "");
    // bytes that are not UTF-8 become U+FFFD, one each
    CHECK(Frontend::nfc("a\xff" "b") == "a\xef\xbf\xbd" "b");
    CHECK(Frontend::nfc("\xe1\xbb") == "\xef\xbf\xbd\xef\xbf\xbd");
}

static void test_tokenizer() {
    const Frontend f(kTokenizer);
    CHECK(f.encode("abc") == (Ids{17}));
    CHECK(f.encode("bcab") == (Ids{18, 16}));     // a+b merges before b+c
    CHECK(f.encode("abcabc") == (Ids{17, 17}));
    CHECK(f.encode("cab.ab") == (Ids{15, 16, 10, 16}));
    // a run of whitespace is one space token; a digit and a punctuation mark are pieces of their own
    CHECK(f.encode("a  b\t12.") == (Ids{13, 9, 14, 9, 11, 12, 10}));
    CHECK(f.encode("a\xc2\xa0\xe3\x80\x80" "b") == (Ids{13, 9, 14})); // NO-BREAK SPACE, IDEOGRAPHIC SPACE
    CHECK(f.encode(" a ") == (Ids{9, 13, 9}));
    CHECK(f.encode("x") == (Ids{8}));              // not in the vocabulary: <unk>
    CHECK(f.encode("e\xcc\xa3\xcc\x82") == (Ids{19})); // decomposed input
    CHECK(f.encode("ab<bos>c") == (Ids{16, 1, 15})); // a special token written out
    CHECK(f.encode("").empty());

    // every segment between <bos> and <eot>
    CHECK(f.tokenize("abc. ab") == (Ids{kBos, 17, 10, 9, 16, 10, kEot})); // one segment, its end punctuated
    CHECK(f.tokenize(std::string(300, 'a')).size() == (225 + 1 + 2) + (75 + 1 + 2)); // two segments: 225 and 75 letters, a dot each
    CHECK(f.tokenize("   ").empty());

    // a tokenizer that is not the one implemented is refused, with the field
    auto refused = [](const std::string & from, const std::string & to, const std::string & needle) {
        std::string json = kTokenizer;
        const size_t at = json.find(from);
        CHECK(at != std::string::npos);
        json.replace(at, from.size(), to);
        try {
            Frontend bad(json);
        } catch (const std::runtime_error & e) {
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    CHECK(refused("\"type\": \"BPE\"", "\"type\": \"WordPiece\"", "WordPiece"));
    CHECK(refused("\"individual_digits\": true", "\"individual_digits\": false", "individual_digits"));
    CHECK(refused("\"fuse_unk\": false", "\"fuse_unk\": true", "fuse_unk"));
    CHECK(refused("\"<slot>\": 4", "\"<slot>\": 40", "<slot>"));
    CHECK(refused("{\"type\": \"NFC\"}", "{\"type\": \"NFKC\"}", "NFKC"));
    bool threw = false;
    try {
        Frontend bad("not json");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
}

static void test_segments() {
    // a semicolon is a comma; a line break ends a sentence unless the line already ends in punctuation
    CHECK(Frontend::segments("Xin ch\xc3\xa0o;  b\xe1\xba\xa1n\nT\xc3\xb4i") == (Strings{"Xin ch\xc3\xa0o, b\xe1\xba\xa1n. T\xc3\xb4i."}));
    CHECK(Frontend::segments("a\n\nb.\nc") == (Strings{"a. b. c."}));
    // inside a segment, marks other than - / . : ? ! \" ' % become a comma; the end is . ! or ?
    CHECK(Frontend::segments("Hello \"world\" (ok) \xe2\x80\x94 yes, yes") == (Strings{"Hello \"world\", ok, yes, yes."}));
    CHECK(Frontend::segments("no end") == (Strings{"no end."}));
    CHECK(Frontend::segments("wait...") == (Strings{"wait."}));
    CHECK(Frontend::segments("really?!") == (Strings{"really!"}));
    CHECK(Frontend::segments(" ;;, ").empty());
    CHECK(Frontend::segments("").empty());

    // at most 225 characters a segment (15 s at 15 characters a second): cut at the
    // sentences, then at the commas, then at the words, then anywhere
    auto lengths = [](const Strings & segments) {
        std::vector<size_t> n;
        for (const std::string & s : segments) n.push_back(s.size());
        return n;
    };
    std::string sentences, commas;
    for (int i = 0; i < 5; ++i) sentences += std::string(i ? " " : "") + "The quick brown fox jumps over the lazy dog, twice a day.";
    CHECK(lengths(Frontend::segments(sentences)) == (std::vector<size_t>{3 * 57 + 2, 2 * 57 + 1}));
    for (int i = 0; i < 30; ++i) commas += "one, two, ";
    CHECK(lengths(Frontend::segments(commas)) == (std::vector<size_t>{224, 74}));
    CHECK(lengths(Frontend::segments(std::string(500, 'x'))) == (std::vector<size_t>{226, 226, 51}));
}

static void test_cases(const char * tokenizer_path, const char * cases_path) {
    std::ifstream tok_file(tokenizer_path, std::ios::binary);
    CHECK(tok_file);
    const std::string tokenizer_json((std::istreambuf_iterator<char>(tok_file)), std::istreambuf_iterator<char>());
    const Frontend f(tokenizer_json);

    std::ifstream cases(cases_path);
    CHECK(cases);
    size_t n_ids = 0, n_segments = 0, n_nfc = 0, failed = 0;
    for (std::string line; std::getline(cases, line);) {
        if (line.empty()) continue;
        const nlohmann::json c = nlohmann::json::parse(line);
        const std::string text = c.at("text").get<std::string>();
        bool ok = true;
        if (c.contains("ids")) {
            ++n_ids;
            ok = f.encode(text) == c.at("ids").get<Ids>();
        } else if (c.contains("segments")) {
            ++n_segments;
            ok = Frontend::segments(text) == c.at("segments").get<Strings>();
        } else {
            ++n_nfc;
            ok = Frontend::nfc(text) == c.at("nfc").get<std::string>();
        }
        if (!ok && ++failed <= 5) std::fprintf(stderr, "zerotts frontend: differs from the reference: %s\n", line.c_str());
    }
    std::printf("zerotts frontend: %zu encode, %zu segments, %zu NFC cases; %zu differ from the reference\n", n_ids, n_segments,
                n_nfc, failed);
    std::fflush(stdout);
    CHECK(n_ids + n_segments + n_nfc > 0 && failed == 0);
}

int main() {
    test_nfc();
    test_tokenizer();
    test_segments();
    const char * tokenizer = std::getenv("VWEDJAT_TEST_ZEROTTS_TOKENIZER");
    const char * cases     = std::getenv("VWEDJAT_TEST_ZEROTTS_TOKENIZER_CASES");
    if (tokenizer && cases) {
        test_cases(tokenizer, cases);
    } else {
        std::printf("zerotts frontend: reference cases skipped (VWEDJAT_TEST_ZEROTTS_TOKENIZER, _TOKENIZER_CASES)\n");
    }
    std::printf("test_zerotts_frontend: ok\n");
    return 0;
}
