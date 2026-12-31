// BpeTokenizer: a small tokenizer.json written here, and with
// VWEDJAT_TEST_VOICECHAT_TOKENIZER=<the tokenizer.json of nvidia/NVIDIA-Nemotron-Nano-9B-v2>
// the ids Hugging Face tokenizers gives for the same texts.

#include "layers/bpe_tokenizer.hpp"

#include "tokenizer_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using vwedjat::layers::BpeTokenizer;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// `fn` throws an exception whose message contains `needle`
static void check_throws(const char * line, const std::string & needle, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return;
        std::fprintf(stderr, "%s: threw \"%s\", expected it to mention \"%s\"\n", line, e.what(), needle.c_str());
        std::exit(1);
    }
    std::fprintf(stderr, "%s: did not throw (expected \"%s\")\n", line, needle.c_str());
    std::exit(1);
}
#define STR2(x) #x
#define STR(x) STR2(x)
#define CHECK_THROWS(needle, ...) check_throws(__FILE__ ":" STR(__LINE__), needle, [&] { __VA_ARGS__; })

using tokenizer_fixture::Variant;
using tokenizer_fixture::write_tokenizer;

static std::vector<int32_t> bytes(const std::string & text) {
    std::vector<int32_t> ids;
    for (const char c : text) ids.push_back(3 + uint8_t(c));
    return ids;
}

static std::vector<int32_t> join(std::vector<int32_t> a, const std::vector<int32_t> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static void test_synthetic(const fs::path & dir) {
    const BpeTokenizer tok = BpeTokenizer::load(write_tokenizer(dir / "tokenizer.json"));
    CHECK(tok.vocab_size() == 269);
    CHECK(tok.encode("hello") == (std::vector<int32_t>{261, 3 + 'o'}));     // merges by rank
    CHECK(tok.encode(" hello") == (std::vector<int32_t>{262}));             // a whole piece in the vocabulary
    CHECK(tok.encode("a<s>b") == (std::vector<int32_t>{3 + 'a', 1, 3 + 'b'}));
    CHECK(tok.encode("").empty());
    CHECK(tok.decode({262, 1, 261}) == " hello<s>hell");
    CHECK(tok.token_bytes(262) == " hello" && tok.token_id("</s>") == 2 && tok.token_id("nope") == -1);
    CHECK(tok.is_special(1) && !tok.is_special(261));
    CHECK_THROWS("non-ASCII", tok.encode("caf\xc3\xa9"));
    CHECK_THROWS("out of range", tok.decode({269}));
    CHECK_THROWS("out of range", tok.decode({-1}));
    CHECK_THROWS("out of range", tok.token_bytes(269));

    // Where the text is cut into pieces: an entry no merge builds is the id of a piece of
    // exactly its bytes, and bytes anywhere else.
    CHECK(tok.encode("a  b") == (std::vector<int32_t>{3 + 'a', 3 + ' ', 263}));   // the last space of a run goes with the word
    CHECK(tok.encode("a   b") == (std::vector<int32_t>{3 + 'a', 268, 263}));      // the spaces before it are a piece
    CHECK(tok.encode("a  ") == (std::vector<int32_t>{3 + 'a', 268}));             // all of them at the end of the text
    CHECK(tok.encode("a US") == (std::vector<int32_t>{3 + 'a', 264}));            // capitals without a small letter after
    CHECK(tok.encode("aUSb") == join({3 + 'a'}, bytes("USb")));                   // "USb" is one piece: capitals, then small letters
    CHECK(tok.encode("12") == bytes("12"));                                       // a piece per digit: never the entry "12"
    CHECK(tok.encode("a !!\nb") == (std::vector<int32_t>{3 + 'a', 266, 3 + 'b'})); // signs take the line ends after them
    CHECK(tok.encode("a \n\n b") == (std::vector<int32_t>{3 + 'a', 267, 263}));   // white space up to its last line end
    CHECK(tok.encode("hello hello") == (std::vector<int32_t>{261, 3 + 'o', 262}));
    CHECK(tok.encode("<s><s></s>") == (std::vector<int32_t>{1, 1, 2}));
    CHECK(tok.encode("<s") == bytes("<s"));                                       // not an added token
    CHECK(tok.decode(tok.encode("a \n\n b !!\n 12 hello")) == "a \n\n b !!\n 12 hello");

    // 100 KB at once, as a long list of tools in a prompt is: the same ids as piece by piece,
    // in a time that grows with the length (a pass over the text per merge would take minutes
    // on the second text, which is one piece of 25,000 merges).
    {
        std::string words, run;
        for (int i = 0; i < 16667; ++i) words += " hello";
        for (int i = 0; i < 25000; ++i) run += "hell";
        const auto start = std::chrono::steady_clock::now();
        const auto word_ids = tok.encode(words);
        const auto run_ids  = tok.encode(run);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        CHECK(word_ids == std::vector<int32_t>(16667, 262));
        CHECK(run_ids == std::vector<int32_t>(25000, 261));
        CHECK(tok.decode(run_ids) == run);
        std::printf("test_bpe_tokenizer: 200 KB encoded in %.3f s\n", seconds);
        CHECK(seconds < 5.0); // 0.1 s in a debug build on a busy machine
    }

    // what the code does not implement is refused, with the key
    auto refuses = [&](const char * needle, const Variant & v) {
        const std::string path = write_tokenizer(dir / "tokenizer_refused.json", v);
        CHECK_THROWS(needle, BpeTokenizer::load(path));
        CHECK_THROWS("tokenizer_refused.json", BpeTokenizer::load(path)); // and the file
    };
    Variant v;
    v.model_type = "WordPiece";
    refuses("model.type", v);
    v = {};
    v.normalizer = R"({"type": "NFC"})";
    refuses("normalizer", v);
    v = {};
    v.use_regex = true;
    refuses("use_regex", v);
    v = {};
    v.ignore_merges = false;
    refuses("ignore_merges", v);
    // an id is a place in the vocabulary: anything else is refused with its key and value
    v = {};
    v.vocab_extra = R"(, "zz": -1)";
    refuses("model.vocab key 'zz' has id -1", v);
    v.vocab_extra = R"(, "zz": -2)";
    refuses("model.vocab key 'zz' has id -2", v);
    v.vocab_extra = R"(, "zz": 1000000000000)";
    refuses("model.vocab key 'zz' has id 1000000000000", v);
    v.vocab_extra = R"(, "zz": 263.7)";
    refuses("model.vocab key 'zz' has id 263.7", v);
    v.vocab_extra = R"(, "zz": "269")";
    refuses("model.vocab key 'zz' has id \"269\"", v);
    v = {};
    v.unk_id = "-1";
    refuses("added token '<unk>' has id -1", v);
    v = {};
    v.more_special = {"<SPECIAL_12>"}; // a token the vocabulary does not list is a token all the same
    {
        const BpeTokenizer more = BpeTokenizer::load(write_tokenizer(dir / "tokenizer_more.json", v));
        CHECK(more.vocab_size() == 270 && more.token_id("<SPECIAL_12>") == 269 && more.is_special(269));
    }
    CHECK_THROWS("no_such_tokenizer.json", BpeTokenizer::load((dir / "no_such_tokenizer.json").string()));
    {
        const fs::path broken = dir / "tokenizer_broken.json";
        std::ofstream(broken) << "{\"model\": ";
        CHECK_THROWS("tokenizer_broken.json", BpeTokenizer::load(broken.string()));
    }
}

static void test_real(const char * path) {
    const BpeTokenizer tok = BpeTokenizer::load(path);
    CHECK(tok.vocab_size() == 131072);
    // Hugging Face tokenizers 1.0.1, add_special_tokens=False
    const std::vector<std::pair<std::string, std::vector<int32_t>>> cases = {
        {"You are a helpful assistant.", {4568, 1584, 1261, 20351, 27089, 1046}},
        {"Hello world", {22177, 4304}},
        {" leading space", {8924, 5702}},
        {"trailing space ", {31795, 10409, 5702, 1032}},
        {"two  spaces and\ttab", {33078, 1032, 18971, 1321, 1009, 8710}},
        {"line one\nline two\r\n\r\nend", {2839, 1925, 1010, 2839, 2295, 1013, 1010, 1013, 1010, 1474}},
        {"Price: $1,234.56 on 2026-12-26!", {13931, 1058, 1659, 1049, 1044, 1050, 1051, 1052, 1046, 1053, 1054, 1408, 1032,
                                             1050, 1048, 1050, 1054, 1045, 1049, 1050, 1045, 1050, 1054, 1033}},
        {"<TOOL_RESPONSE>[{\"temperature\": 21.5, \"unit\": \"celsius\"}]</TOOL_RESPONSE>",
         {1060, 9197, 8568, 10389, 8504, 107284, 110391, 19227, 113824, 2811, 1032, 1050, 1049, 1046, 1053, 1044, 1429, 8979,
          2811, 1429, 1099, 79092, 1034, 27028, 1885, 9197, 8568, 10389, 8504, 107284, 1062}},
        {"<AVAILABLE_TOOLS>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Hanoi\"}}]</AVAILABLE_TOOLS>",
         {78014, 129856, 17367, 35423, 8568, 1083, 110391, 19227, 2391, 12592, 1689, 1095, 45629, 8011, 61906, 90610, 29363,
          12592, 1072, 3112, 1105, 128202, 103324, 1065, 129856, 17367, 35423, 8568, 1083, 1062}},
        {"camelCase HTTPServer iPhone USA", {32587, 1299, 11139, 23733, 11473, 1623, 16742, 8152}},
        {"a<s>b</s>c<SPECIAL_12>d", {1097, 1, 1098, 2, 1099, 12, 1100}},
        {"", {}},
        {"don't can't it's", {21797, 2405, 1710, 2405, 1494, 1681}},
        {"x/y/z path/to/file.txt\n", {1120, 66491, 44147, 3549, 35466, 55998, 13477, 1010}},
        {"   ", {1293}},
    };
    for (const auto & [text, ids] : cases) {
        if (tok.encode(text) != ids) {
            std::fprintf(stderr, "\"%s\" gives", text.c_str());
            for (const int32_t id : tok.encode(text)) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
        }
        CHECK(tok.encode(text) == ids);
        CHECK(tok.decode(ids) == text);
    }
    CHECK(tok.token_id("<SPECIAL_12>") == 12 && tok.token_id("<s>") == 1 && tok.token_id("</s>") == 2);
    CHECK(tok.token_id("<SPECIAL_20>") == 20 && tok.token_id("<SPECIAL_22>") == 22);
    CHECK(tok.is_special(12) && !tok.is_special(1000));
    CHECK(tok.token_bytes(1009) == "\t" && tok.token_bytes(5000) == " \xe0\xa4\xb0"); // bytes, not ByteLevel text
    CHECK(tok.decode({131071}) == "\xe5\x90\x8e\xe6\xb1\x89\xe4\xb9\xa6");            // three CJK characters
    // 70 KB of text: piece by piece the same ids
    std::string long_text;
    for (int i = 0; i < 5000; ++i) long_text += " leading space";
    const auto long_ids = tok.encode(long_text);
    CHECK(long_ids.size() == 10000 && long_ids[0] == 8924 && long_ids[9999] == 5702);
    std::printf("test_bpe_tokenizer: %s gives the reference ids\n", path);
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    test_synthetic(dir);
    if (const char * path = std::getenv("VWEDJAT_TEST_VOICECHAT_TOKENIZER")) {
        test_real(path);
    } else {
        std::printf("skipped the LLM's tokenizer (set VWEDJAT_TEST_VOICECHAT_TOKENIZER)\n");
    }
    std::printf("test_bpe_tokenizer: ok\n");
    return 0;
}
