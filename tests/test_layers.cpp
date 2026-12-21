// Blocks shared by models (src/layers/), against values from their reference.

#include <vwedjat/model.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"
#include "layers/codec/moss.hpp"
#include "layers/tokenizer/unicode.hpp"

#include "moss_codec_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::layers;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// max |a - b| / max |b|
static double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double diff = 0, scale = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff  = std::max(diff, double(std::fabs(a[i] - b[i])));
        scale = std::max(scale, double(std::fabs(b[i])));
    }
    return diff / scale;
}

static void test_mel_filter_bank() {
    // librosa.filters.mel(sr=16000, n_fft=16, n_mels=4, htk=..., norm=..., dtype=np.float32):
    // 4 filters of 9 bins each, the layout mel_filter_bank returns
    const std::vector<float> slaney = {
        0, 0.00060509576f, 0, 0, 0, 0, 0, 0, 0,
        0, 0.000735213573f, 0.000335861492f, 0, 0, 0, 0, 0, 0,
        0, 0, 0.000467264035f, 0.000425715203f, 9.68099994e-05f, 0, 0, 0, 0,
        0, 0, 0, 0.000122674988f, 0.000299228821f, 0.000284318347f, 0.000189545564f, 9.47727822e-05f, 0,
    };
    const std::vector<float> htk = {
        0, 0.287192225f, 0, 0, 0, 0, 0, 0, 0,
        0, 0.712807775f, 0.377933115f, 0, 0, 0, 0, 0, 0,
        0, 0, 0.622066915f, 0.747706056f, 0.267099112f, 0, 0, 0, 0,
        0, 0, 0, 0.252293915f, 0.732900858f, 0.871017873f, 0.580678582f, 0.290339291f, 0,
    };
    const auto a = mel_filter_bank(9, 4, 0.0, 8000.0, 16000.0, MelNorm::Slaney, MelScale::Slaney);
    const auto b = mel_filter_bank(9, 4, 0.0, 8000.0, 16000.0, MelNorm::None, MelScale::Htk);
    std::printf("mel_filter_bank: slaney %.2e, htk %.2e relative to librosa\n", rel_diff(a, slaney), rel_diff(b, htk));
    CHECK(rel_diff(a, slaney) < 1e-6);
    CHECK(rel_diff(b, htk) < 1e-6);

    // the scales invert each other; slaney is linear below 1 kHz
    for (MelScale s : {MelScale::Htk, MelScale::Kaldi, MelScale::Slaney}) {
        for (double hz : {0.0, 440.0, 1000.0, 7999.0}) CHECK(std::fabs(mel_to_hertz(hertz_to_mel(hz, s), s) - hz) < 1e-6);
    }
    CHECK(std::fabs(hertz_to_mel(600.0, MelScale::Slaney) - 9.0) < 1e-12);
}

//
// MOSS audio tokenizer decoder, with small random weights
//

constexpr int kCodebooks = 3, kCodebookSize = 8;

// without: a key to leave out
static std::string write_codec_gguf(const std::filesystem::path & dir, const char * name = "moss_codec.gguf",
                                    float rope_base = 10000.0f, float norm_eps = 1e-5f, const char * without = nullptr) {
    ggml_init_params params = {4 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    gguf_context * g = gguf_init_empty();
    moss_codec_fixture::set_keys(g, "test.", kCodebookSize, rope_base, norm_eps);
    if (without) CHECK(gguf_remove_key(g, without) >= 0);
    moss_codec_fixture::add_tensors(g, ctx, kCodebooks, kCodebookSize);
    const std::string path = (dir / name).string();
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, double(std::fabs(a[i] - b[i])));
    return diff;
}

static void test_unicode() {
    using namespace vwedjat::layers::unicode;
    // UTF-8 both ways, on 1 to 4 bytes
    const std::string text = "a\xc3\xa9\xe1\xbb\x87\xf0\x9f\x98\x80";
    CHECK(decode_utf8(text) == U"a\u00e9\u1ec7\U0001f600");
    CHECK(encode_utf8(decode_utf8(text)) == text);
    // what is not UTF-8 is U+FFFD, one a byte: a stray byte, a sequence cut short, an
    // overlong form, a surrogate
    CHECK(decode_utf8("a\xff" "b") == U"a\ufffd" U"b");
    CHECK(decode_utf8("\xe1\xbb") == U"\ufffd\ufffd");
    CHECK(decode_utf8("\xc0\xaf") == U"\ufffd\ufffd");
    CHECK(decode_utf8("\xed\xa0\x80") == U"\ufffd\ufffd\ufffd");

    // NFC: marks in either order compose, composed text is unchanged, Hangul jamo are
    // computed, a singleton is replaced, a second accent of the same class stays
    CHECK(to_nfc(U"e\u0323\u0302") == U"\u1ec7" && to_nfc(U"e\u0302\u0323") == U"\u1ec7");
    CHECK(to_nfc(U"Vi\u1ec7t Nam, ok!") == U"Vi\u1ec7t Nam, ok!");
    CHECK(to_nfc(U"\u1100\u1161") == U"\uac00" && to_nfc(U"\u1100\u1161\u11a8") == U"\uac01");
    CHECK(to_nfc(U"\u212b") == U"\u00c5");
    CHECK(to_nfc(U"a\u0301\u0301") == U"\u00e1\u0301");
    CHECK(to_nfc(U"").empty());

    // Python's classes: U+00A0 and U+3000 are spaces and U+200B is not; '_' is a word
    // character with the letters and digits of every script
    CHECK(is_python_space(U' ') && is_python_space(U'\n') && is_python_space(U'\u00a0') && is_python_space(U'\u3000'));
    CHECK(!is_python_space(U'\u200b') && !is_python_space(U'a'));
    CHECK(is_python_word(U'_') && is_python_word(U'a') && is_python_word(U'7') && is_python_word(U'\u1ec7') && is_python_word(U'\u00b2'));
    CHECK(!is_python_word(U'-') && !is_python_word(U' ') && !is_python_word(U'.'));

    // case as Python's str has it, for the precomposed letters of Vietnamese too; a digit has none
    CHECK(is_python_upper(U'A') && is_python_upper(U'\u1ea0') && !is_python_upper(U'a') && !is_python_upper(U'1'));
    CHECK(is_python_lower(U'a') && is_python_lower(U'\u1ea1') && !is_python_lower(U'A') && !is_python_lower(U'1'));
    CHECK(to_lower(U'A') == U'a' && to_lower(U'\u1ea0') == U'\u1ea1' && to_lower(U'\u0110') == U'\u0111');
    CHECK(to_lower(U'a') == U'a' && to_lower(U'1') == U'1');
    // as re.IGNORECASE folds: one code point, where str.lower() gives two for U+0130
    CHECK(to_lower(U'\u0130') == U'i' && to_lower(U'\u212a') == U'k');
    // an uppercase of two code points is left: the letter itself
    CHECK(to_upper(U'a') == U'A' && to_upper(U'\u1ea1') == U'\u1ea0' && to_upper(U'\u00df') == U'\u00df');

    // the tokenizers library's: every ASCII mark is punctuation, '$' and '+' too, which
    // are symbols to Unicode; a digit of any script and a superscript are digits
    CHECK(is_tokenizers_punctuation(U'.') && is_tokenizers_punctuation(U'$') && is_tokenizers_punctuation(U'+') &&
          is_tokenizers_punctuation(U'\u00a1'));
    CHECK(!is_tokenizers_punctuation(U'a') && !is_tokenizers_punctuation(U' ') && !is_tokenizers_punctuation(U'7'));
    CHECK(is_tokenizers_digit(U'0') && is_tokenizers_digit(U'9') && is_tokenizers_digit(U'\u0660') && is_tokenizers_digit(U'\u00b2'));
    CHECK(!is_tokenizers_digit(U'a') && !is_tokenizers_digit(U'.'));
}

static void test_moss_codec(const std::filesystem::path & dir) {
    init_backends();
    ggml_backend_dev_t cpu = find_device("CPU");
    const auto ml = ModelLoader::open(write_codec_gguf(dir));
    const MossCodecParams p = MossCodecParams::load(*ml, "test.", kCodebooks);
    CHECK(p.stages.size() == 2 && p.stages[0].context == 5 && p.stages[1].context == 7);
    CHECK(p.tokens_per_frame(0) == 2 && p.tokens_per_frame(1) == 4);
    const MossCodecWeights w = MossCodecWeights::declare(*ml, p);
    const auto weights = ml->load(cpu);

    const int n_frames = 40, S = moss_codec_fixture::kFrameSamples;
    std::vector<int32_t> codes(size_t(n_frames) * kCodebooks);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = int32_t((i * 7 + i / 5) % kCodebookSize);
    auto frames = [&](const std::vector<int32_t> & all, int first, int n) {
        return std::vector<int32_t>(all.begin() + first * kCodebooks, all.begin() + (first + n) * kCodebooks);
    };

    // the whole stream at once
    GraphRunner gr_whole(cpu), gr_chunked(cpu); // a runner each, as two stages would have
    MossCodecDecoder whole(p, w, gr_whole, 1, n_frames);
    const std::vector<float> ref = whole.decode(0, codes);
    CHECK(ref.size() == size_t(n_frames * S));
    double peak = 0;
    for (float x : ref) peak = std::max(peak, double(std::fabs(x)));
    CHECK(peak > 1e-3 && std::isfinite(peak));

    // The same stream in chunks: the same samples. The caches are rings a few tokens
    // longer than the attention context, so 40 frames go around them several times.
    MossCodecDecoder chunked(p, w, gr_chunked, 2, 4);
    auto in_chunks = [&](int slot, const std::vector<int32_t> & all, const std::vector<int> & sizes) {
        std::vector<float> pcm;
        int first = 0;
        for (size_t i = 0; first < n_frames; ++i) {
            const int n = std::min(sizes[i % sizes.size()], n_frames - first);
            const std::vector<float> part = chunked.decode(slot, frames(all, first, n));
            CHECK(part.size() == size_t(n * S));
            pcm.insert(pcm.end(), part.begin(), part.end());
            first += n;
        }
        return pcm;
    };
    const double d1 = max_diff(in_chunks(0, codes, {1}), ref);
    chunked.reset_slot(0);
    const double d2 = max_diff(in_chunks(0, codes, {1, 2, 4, 3}), ref);
    std::printf("moss_codec: chunks of 1 frame %.2e, of 1, 2, 4, 3 frames %.2e from the whole stream (peak %.2f)\n", d1, d2, peak);
    CHECK(d1 < 1e-5 * peak && d2 < 1e-5 * peak);

    // without a reset the slot continues its stream: other samples
    CHECK(max_diff(in_chunks(0, codes, {4}), ref) > 1e-3 * peak);
    chunked.reset_slot(0);

    // two streams, a chunk of each in turn: each as alone
    std::vector<int32_t> other(codes.size());
    for (size_t i = 0; i < other.size(); ++i) other[i] = int32_t((i * 3 + 1) % kCodebookSize);
    const std::vector<float> ref_other = whole.decode(0, other); // `whole` has decoded 40 frames: not a new stream
    whole.reset_slot(0);
    const std::vector<float> ref_other_new = whole.decode(0, other);
    CHECK(max_diff(ref_other, ref_other_new) > 1e-3 * peak);
    std::vector<float> pcm_a, pcm_b;
    for (int first = 0; first < n_frames; first += 4) {
        const std::vector<float> a = chunked.decode(0, frames(codes, first, 4)), b = chunked.decode(1, frames(other, first, 4));
        pcm_a.insert(pcm_a.end(), a.begin(), a.end());
        pcm_b.insert(pcm_b.end(), b.begin(), b.end());
    }
    CHECK(max_diff(pcm_a, ref) < 1e-5 * peak && max_diff(pcm_b, ref_other_new) < 1e-5 * peak);

    // Causal, with a bounded context: another code in frame 20 leaves the samples before
    // it as they were, changes those of frame 20, and no longer reaches frame 30 (the
    // three layers together see 4 + 4 tokens of 2 a frame and 6 of 4 a frame back).
    std::vector<int32_t> changed = codes;
    changed[size_t(20 * kCodebooks)] = (changed[size_t(20 * kCodebooks)] + 1) % kCodebookSize;
    whole.reset_slot(0);
    const std::vector<float> out = whole.decode(0, changed);
    auto span_diff = [&](int first, int last) {
        double diff = 0;
        for (int i = first * S; i < last * S; ++i) diff = std::max(diff, double(std::fabs(out[size_t(i)] - ref[size_t(i)])));
        return diff;
    };
    CHECK(span_diff(0, 20) == 0.0);
    CHECK(span_diff(20, 21) > 1e-3 * peak);
    CHECK(span_diff(30, n_frames) == 0.0);

    // what decode() refuses
    auto throws = [](const auto & fn) {
        try {
            fn();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    CHECK(throws([&] { chunked.decode(0, {}); }));
    CHECK(throws([&] { chunked.decode(0, {1, 2}); }));                        // not whole frames
    CHECK(throws([&] { chunked.decode(0, frames(codes, 0, 5)); }));           // more than its chunk
    CHECK(throws([&] { chunked.decode(0, {0, 0, int32_t(kCodebookSize)}); })); // no such code
    CHECK(throws([&] { chunked.decode(2, frames(codes, 0, 1)); }));           // no such slot

    // Chunks of several slots in one call: each slot's samples are those of its stream
    // decoded alone, whatever the other chunks of the call are and however long. Slot 0
    // takes the stream in chunks of 1, 2, 4, 3 frames beside slot 1's chunks of 4, 1, 3, 2
    // of another stream, then alone, then with the two the other way round.
    {
        GraphRunner gr_two(cpu);
        MossCodecDecoder two(p, w, gr_two, 3, 4);
        const std::vector<int> a_sizes = {1, 2, 4, 3}, b_sizes = {4, 1, 3, 2};
        std::vector<float> pcm_one, pcm_two;
        int a_first = 0, b_first = 0;
        for (size_t i = 0; a_first < n_frames || b_first < n_frames; ++i) {
            const int na = std::min(a_sizes[i % a_sizes.size()], n_frames - a_first);
            const int nb = std::min(b_sizes[i % b_sizes.size()], n_frames - b_first);
            const std::vector<int32_t> ca = frames(codes, a_first, na), cb = frames(other, b_first, nb);
            std::vector<MossCodecDecoder::Chunk> chunks;
            if (i % 3 == 2) { // slot 1 first
                if (nb > 0) chunks.push_back({1, &cb});
                if (na > 0) chunks.push_back({0, &ca});
            } else {
                if (na > 0) chunks.push_back({0, &ca});
                if (nb > 0 && i % 3 == 0) chunks.push_back({1, &cb}); // i % 3 == 1: slot 0 alone
            }
            const std::vector<std::vector<float>> out_chunks = two.decode(chunks);
            CHECK(out_chunks.size() == chunks.size());
            for (size_t j = 0; j < chunks.size(); ++j) {
                std::vector<float> & into = chunks[j].slot == 0 ? pcm_one : pcm_two;
                CHECK(out_chunks[j].size() == chunks[j].codes->size() / kCodebooks * size_t(S));
                into.insert(into.end(), out_chunks[j].begin(), out_chunks[j].end());
                (chunks[j].slot == 0 ? a_first : b_first) += int(chunks[j].codes->size() / kCodebooks);
            }
        }
        const double da = max_diff(pcm_one, ref), db = max_diff(pcm_two, ref_other_new);
        std::printf("moss_codec: two slots a call, %.2e and %.2e from each stream alone\n", da, db);
        CHECK(da < 1e-5 * peak && db < 1e-5 * peak);

        // a slot once a call; no chunk, no samples
        const std::vector<int32_t> one = frames(codes, 0, 1);
        CHECK(throws([&] { two.decode({{2, &one}, {2, &one}}); }));
        CHECK(two.decode(std::vector<MossCodecDecoder::Chunk>{}).empty());
    }

    // The positions' rotation and the layer norms' epsilon are the file's: with other
    // values the same weights decode to other samples, and without them nothing loads.
    auto decoded = [&](const char * name, float rope_base, float norm_eps) {
        const auto other = ModelLoader::open(write_codec_gguf(dir, name, rope_base, norm_eps));
        const MossCodecParams po = MossCodecParams::load(*other, "test.", kCodebooks);
        CHECK(po.stages[0].rope_base == rope_base && po.stages[1].norm_eps == norm_eps);
        const MossCodecWeights wo = MossCodecWeights::declare(*other, po);
        const auto held = other->load(cpu);
        GraphRunner gr(cpu);
        MossCodecDecoder decoder(po, wo, gr, 1, n_frames);
        return decoder.decode(0, codes);
    };
    CHECK(max_diff(decoded("moss_codec_same.gguf", 10000.0f, 1e-5f), ref) == 0.0);
    CHECK(max_diff(decoded("moss_codec_rope.gguf", 100.0f, 1e-5f), ref) > 1e-3 * peak);
    CHECK(max_diff(decoded("moss_codec_eps.gguf", 10000.0f, 1e-1f), ref) > 1e-3 * peak);
    auto refused = [&](float rope_base, float norm_eps, const char * without) {
        const auto other = ModelLoader::open(write_codec_gguf(dir, "moss_codec_bad.gguf", rope_base, norm_eps, without));
        return throws([&] { MossCodecParams::load(*other, "test.", kCodebooks); });
    };
    CHECK(refused(10000.0f, 1e-5f, "test.codec.stage.1.rope.freq_base"));
    CHECK(refused(10000.0f, 1e-5f, "test.codec.stage.0.attention.layer_norm_epsilon"));
    CHECK(refused(0.0f, 1e-5f, nullptr));
    CHECK(refused(10000.0f, 0.0f, nullptr));
}

int main(int argc, char ** argv) {
    test_mel_filter_bank();
    test_unicode();
    test_moss_codec(argc > 1 ? argv[1] : ".");
    std::printf("test_layers: ok\n");
    return 0;
}
