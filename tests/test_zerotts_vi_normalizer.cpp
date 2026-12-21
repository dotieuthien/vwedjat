// The Vietnamese normalizer of ZeroTTS, against the reference's: a line of a cases file
// is a JSON object with "text" and "norm", what the reference's normalize_vi_text() gives
// for it.
//   argv[1]                                    the cases of the reference's own tests
//   VWEDJAT_TEST_ZEROTTS_VI_NORMALIZER_CASES   more of them, made with the reference

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace vwedjat;
using namespace vwedjat::zerotts_tts_streaming;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1);                                                         \
        }                                                                          \
    } while (0)

static size_t test_cases(const ViNormalizer & normalizer, const char * path) {
    std::ifstream cases(path);
    CHECK(cases);
    size_t n = 0, failed = 0;
    for (std::string line; std::getline(cases, line);) {
        if (line.empty()) continue;
        const nlohmann::json c = nlohmann::json::parse(line);
        const std::string text = c.at("text").get<std::string>(), want = c.at("norm").get<std::string>();
        const std::string got = normalizer.normalize(text);
        ++n;
        if (got != want && ++failed <= 20) {
            std::fprintf(stderr, "zerotts vi normalizer: %s\n  reference: %s\n  here:      %s\n", nlohmann::json(text).dump().c_str(),
                         nlohmann::json(want).dump().c_str(), nlohmann::json(got).dump().c_str());
        }
    }
    std::printf("zerotts vi normalizer: %zu cases of %s; %zu differ from the reference\n", n, path, failed);
    std::fflush(stdout);
    CHECK(n > 0 && failed == 0);
    return n;
}

int main(int argc, char ** argv) {
    const ViNormalizer normalizer;

    // nothing to say: the text as it came
    CHECK(normalizer.normalize("") == "");
    CHECK(normalizer.normalize(" \n") == " \n");
    CHECK(normalizer.normalize("Xin ch\xc3\xa0o") == "Xin ch\xc3\xa0o");
    // addresses are not read out
    CHECK(normalizer.normalize("https://example.com/v1.2?x=3") == "https://example.com/v1.2?x=3");
    CHECK(normalizer.normalize("a.b@c-d.vn") == "a.b@c-d.vn");
    // a list of the caller's own, and a list that does not know the acronym
    CHECK(ViNormalizer("XYZ:x y z,other\n# a comment\nXYZ:later\n").normalize("XYZ") == "x y z");
    CHECK(ViNormalizer("").normalize("XYZ") == "XYZ");

    CHECK(argc > 1);
    CHECK(test_cases(normalizer, argv[1]) > 100);
    if (const char * more = std::getenv("VWEDJAT_TEST_ZEROTTS_VI_NORMALIZER_CASES")) {
        test_cases(normalizer, more);
    } else {
        std::printf("zerotts vi normalizer: more reference cases skipped (VWEDJAT_TEST_ZEROTTS_VI_NORMALIZER_CASES)\n");
    }
    std::printf("test_zerotts_vi_normalizer: ok\n");
    return 0;
}
