// NemotronLabs VoiceChat. What needs no checkpoint always runs. The rest is skipped unless
//
//     VWEDJAT_TEST_VOICECHAT=<folder of nvidia/NVIDIA-NemotronLabs-VoiceChat-11B, with the
//                             tokenizer.json of nvidia/NVIDIA-Nemotron-Nano-9B-v2 in it>
//
// names the published checkpoint: every weight the model uses (41 GiB) is then read once,
// into the CPU's memory or onto the device VWEDJAT_TEST_VOICECHAT_DEVICE names. With
//
//     VWEDJAT_TEST_VOICECHAT_DUMPS=<folder of the reference's dump cases>
//
// each network is also compared with what the reference implementation computed on the
// same weights and input (docs/development.md says where the dumps come from), and
//
//     VWEDJAT_TEST_VOICECHAT_ONLY=<features, encoder, llm, transcript, tts, codec, chain or stages>
//
// leaves out the other comparisons (chain: a conversation from the recording to the agent's
// samples), and VWEDJAT_TEST_VOICECHAT_WAV_OUT=<folder> keeps what the agent says in them.

#include <vwedjat/client.hpp>
#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/fastconformer.hpp"
#include "layers/mel.hpp"
#include "layers/nemo_features.hpp"
#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include "tokenizer_fixture.hpp"
#include "voicechat_dumps.hpp"
#include "voicechat_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;
namespace vc = vwedjat::nemotronlabs_voicechat_s2s_streaming;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// the largest difference over the largest value
static double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size() && !a.empty());
    double diff = 0, peak = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(double(a[i]) - double(b[i])));
        peak = std::max(peak, std::fabs(double(b[i])));
    }
    return diff / peak;
}

// Largest difference over the largest value. Each bound is about three times what was
// measured (the measured value beside it): on the CPU, and on an H100 where a GPU has its own.
constexpr double kMelTolerance        = 1.5e-4; // 4.5e-5; the mel frames are computed on the CPU
constexpr double kEncoderTolerance    = 1e-5;   // 3.1e-6
constexpr double kEncoderToleranceGpu = 3.5e-4; // 1.1e-4, a stream alone in its calls
constexpr double kEncoderBatchedGpu   = 5e-2;   // 1.7e-2, a stream in a call of two against alone: TF32 products
constexpr double kEncoderWholeSignal  = 1e-1;   // 3.4e-2, as far as the reference's two passes are apart
constexpr double kLlmProjection       = 2e-6;   // 6.2e-7, on the CPU and alone in a call on a GPU alike
constexpr double kLlmInput            = 1.2e-6; // 3.8e-7
constexpr double kLlmHidden           = 1e-5;   // 3.3e-6, the blocks' outputs and the final norm's
constexpr double kLlmLogits           = 2e-6;   // 6.7e-7, the two largest of each head
constexpr double kLlmBatched          = 2.5e-6; // 7.9e-7, a conversation among 8 in a call against alone
constexpr double kLlmBatchedGpu       = 7e-3;   // 2.2e-3: TF32 products from 4 columns on
// The LLM's matrices in BF16 (tools/convert/voicechat_to_bf16.py). A GPU reads the other operand
// of their products as bfloat16 from 2 columns on, so a conversation alone in a call keeps the
// bounds above; the CPU reads it so at any number of columns.
constexpr double kLlmBatchedBf16      = 2.5e-2; // 7.3e-3, a conversation among 8 in a call against alone (7.2e-3 on an H100)
constexpr double kLlmHiddenBf16Cpu    = 2.5e-2; // 7.5e-3, the blocks' outputs and the final norm's
constexpr double kLlmLogitsBf16Cpu    = 1e-2;   // 2.7e-3
// The attention caches in BF16 too (--parts all): a position reads the keys and values of the
// ones before it rounded, so a conversation alone in a call on a GPU has bounds of its own.
constexpr double kLlmHiddenBf16CacheGpu = 3e-3;   // 1.0e-3 on an H100
constexpr double kLlmLogitsBf16CacheGpu = 1.5e-3; // 4.9e-4
// The speech generator against the reference: its embedding of every text token, the voice
// prompt's input to the backbone and output of it, and of a frame those two, the mixture's
// logits of every pass and the latents drawn in them.
struct TtsTolerance {
    double table, voice, in, hidden, logits, latent;
};
constexpr TtsTolerance kTts = {2.5e-6, 1e-6, 1e-6, 1e-5, 2e-5, 8e-6}; // 7.4e-7, 2.8e-7, 2.8e-7, 2.9e-6, 6.4e-6, 2.6e-6
// On a GPU the table's graphs, thousands of columns each, and two conversations in a call are TF32 products.
constexpr TtsTolerance kTtsGpu = {1.2e-3, 2e-4, 7e-4, 3e-4, 2.5e-3, 1e-3}; // 4.0e-4, 5.5e-5, 2.3e-4, 8.6e-5, 7.1e-4, 3.4e-4
// The backbone's matrices rounded to BF16 and its attention cache in BF16 (--parts all): the
// table is not the backbone's, the rest is, and a frame far from the reference is one of few
// (the output of 5 of 6 cases is within 1.1e-3).
constexpr TtsTolerance kTtsBf16 = {1.2e-3, 9e-4, 7e-4, 5e-2, 4e-2, 2.5e-2}; // 4.0e-4, 2.9e-4, 2.3e-4, 1.3e-2, 1.2e-2, 8.8e-3 on an H100;
                                                                           // 7.4e-7, 3.0e-4, 2.8e-7, 1.7e-2, 1.3e-2, 2.4e-3 on the CPU
// The codec's samples, a frame of codes a call, against the reference's stream and against its
// decode of the whole signal 8 samples earlier: of the recording's peak, on the CPU and on a
// GPU (its products are not TF32). The reference's two decodes are 1.0e-5 from each other.
constexpr double kCodec = 4e-5; // 1.4e-5 on the CPU, 1.1e-5 on an H100
// A code may differ from the reference's where its two nearest codebook rows are this close:
// the reference's own margins move by 3.4e-3 between its CPU and GPU runs.
constexpr double kCodeMargin          = 1e-2;
// Of 100 frames computed on the reference's codes of the frame before, how many may have such a code.
constexpr size_t kCodeFrames     = 5;
constexpr size_t kCodeFramesBf16 = 40; // 14: 17 of 125 frames on an H100, 19 of 133 on the CPU
// The encoder's frames of the engine's own mel frames against the reference's of its own. A
// computed Hann window in place of the stored one puts them 1.5e-2 away and changes no token
// of the 10 s cases: this bound is what notices.
constexpr double kChainEncoder    = 3e-5;   // 8.8e-6 on the CPU
constexpr double kChainEncoderGpu = 3.5e-4; // 1.1e-4 on an H100

// Each value rounded to bfloat16 (the upper 16 bits of a float, to nearest, ties to even).
static std::vector<float> as_bf16(std::vector<float> v) {
    for (float & x : v) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        const uint32_t low = bits & 0xFFFFu;
        bits >>= 16;
        if (low > 0x8000u || (low == 0x8000u && (bits & 1u))) ++bits;
        bits <<= 16;
        std::memcpy(&x, &bits, sizeof bits);
    }
    return v;
}

static size_t differing(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

// What `fn` throws as a std::runtime_error, "" when it does not throw.
static std::string runtime_error_of(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::runtime_error & e) {
        return e.what();
    }
    return "";
}

// What `fn` throws as a std::logic_error, "" when it does not throw.
static std::string logic_error_of(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::logic_error & e) {
        return e.what();
    }
    return "";
}

static bool contains(const std::string & text, const std::string & part) { return text.find(part) != std::string::npos; }

// A weight's floats.
static std::vector<float> host(const ggml_tensor * t) {
    CHECK(t->type == GGML_TYPE_F32);
    std::vector<float> v(size_t(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

// `n` rows of `width` floats from row `first` on.
static std::vector<float> rows(const std::vector<float> & v, size_t width, size_t first, size_t n) {
    CHECK((first + n) * width <= v.size());
    return std::vector<float>(v.begin() + std::ptrdiff_t(first * width), v.begin() + std::ptrdiff_t((first + n) * width));
}

// What the framework's spans of a name have timed so far: calls, and seconds in all.
struct Timed {
    uint64_t calls   = 0;
    double   seconds = 0;
    // Mean milliseconds a call since `before`.
    double ms_since(const Timed & before) const { return calls > before.calls ? 1e3 * (seconds - before.seconds) / double(calls - before.calls) : 0.0; }
};
static Timed timed(const std::string & span) {
    Timed t;
    for (const metrics::Sample & sample : metrics::snapshot()) {
        if (sample.name != "vwedjat_model_span_seconds") continue;
        for (const auto & [key, value] : sample.labels) {
            if (key != "span" || value != span) continue;
            for (const uint64_t count : sample.counts) t.calls += count;
            t.seconds += sample.sum;
        }
    }
    return t;
}

// The largest difference over the largest value, of rows compared one by one.
struct Worst {
    double diff = 0, peak = 0;
    void add(const float * got, const float * want, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            diff = std::max(diff, std::fabs(double(got[i]) - double(want[i])));
            peak = std::max(peak, std::fabs(double(want[i])));
        }
    }
    double rel() const { return peak > 0 ? diff / peak : diff; }
};

// The front end takes the window a checkpoint stores in place of the one it computes.
static void test_mel_window() {
    const layers::NemoFeaturesParams p  = voicechat_fixture::mel_params();
    const std::vector<float>    fb = layers::mel_filter_bank(p.n_fft / 2 + 1, p.n_mels, 0.0, 8000.0, double(p.sample_rate),
                                                             layers::MelNorm::Slaney, layers::MelScale::Slaney);
    std::vector<float> tone(p.sample_rate); // 1 s at 1 kHz
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = 0.3f * std::sin(2.0f * 3.14159265358979323846f * 1000.0f * float(i) / float(p.sample_rate));

    auto frames = [&](const std::vector<float> * window) {
        const layers::NemoFeatures mel("test", p, fb, window);
        std::vector<float> out;
        CHECK(mel.compute(tone.data(), tone.size(), /*pad_left =*/ true, out) == int(tone.size() / p.hop_length) + 1);
        return out;
    };
    const std::vector<float> computed = frames(nullptr);
    const std::vector<float> hann     = voicechat_fixture::symmetric_hann(p.win_length);
    CHECK(differing(frames(&hann), computed) == 0);
    const std::vector<float> ones(p.win_length, 1.0f);
    CHECK(rel_diff(frames(&ones), computed) > 1e-2); // a rectangular window leaks the tone into every bin

    const std::vector<float> wrong(p.win_length - 1, 1.0f);
    const std::string refused = runtime_error_of([&] { layers::NemoFeatures("test", p, fb, &wrong); });
    CHECK(contains(refused, "test") && contains(refused, std::to_string(p.win_length - 1)) && contains(refused, std::to_string(p.win_length)));
}

// The subsampling of a float32 checkpoint is computed in float32: a change of the mel frames
// too small for a half reaches the encoder's frames. Kernels a converter stored as halves
// keep half-precision columns, as their checkpoints were compared with their references.
static void test_encoder_float32() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    const layers::FastConformerParams p = voicechat_fixture::tiny_encoder_params();
    auto moved = [&](ggml_type conv_type) {
        voicechat_fixture::RandomWeights rw(cpu, 1);
        const layers::FastConformerWeights w = voicechat_fixture::tiny_encoder(rw, p, conv_type);
        rw.allocate();
        GraphRunner gr(cpu);
        layers::FastConformer encoder(vc::kName, p, w, layers::FastConformerHead{}, gr, 1, 1);
        auto frame = [&](float value) {
            const std::vector<float> mel(size_t(p.chunk_mel()) * p.n_mels, value);
            std::vector<float> out;
            encoder.reset_slot(0);
            encoder.forward({layers::FastConformerInput{0, mel.data(), 0, -1, false}}, out);
            CHECK(out.size() == p.n_embd);
            return out;
        };
        // halves are 2^-10 apart at 1: both signals are 1 to them
        return rel_diff(frame(1.0f + 1.0f / 8192.0f), frame(1.0f));
    };
    const double f32 = moved(GGML_TYPE_F32), f16 = moved(GGML_TYPE_F16);
    std::printf("tiny encoder, mel + 2^-13: frames move by %.1e with float32 kernels, %.1e with halves\n", f32, f16);
    CHECK(f32 > 1e-6);
    CHECK(f16 == 0.0);
}

// Streams that share calls of the encoder, from different points and in slots that are not
// neighbours, get the frames they get alone; a slot used again repeats its stream bit for bit.
static void test_encoder_slots() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    const layers::FastConformerParams p = voicechat_fixture::tiny_encoder_params();
    voicechat_fixture::RandomWeights rw(cpu, 2);
    const layers::FastConformerWeights w = voicechat_fixture::tiny_encoder(rw, p);
    rw.allocate();
    const size_t n_mels = p.n_mels, d = p.n_embd, step = size_t(p.chunk_frames()) * n_mels, pad = size_t(p.first_pad()) * n_mels;
    const size_t n_chunks = 2 * size_t(p.left_context) + 3; // the attention cache goes round twice

    // a stream as the encoder reads it: first_pad() zero frames, then its mel frames
    std::mt19937 rng(3);
    auto stream = [&] {
        std::vector<float> mel(pad + (size_t(p.first_chunk_mel()) + (n_chunks - 1) * size_t(p.chunk_frames())) * n_mels, 0.0f);
        for (size_t i = pad; i < mel.size(); ++i) mel[i] = float(rng() >> 8) / 8388608.0f - 1.0f;
        return mel;
    };
    const std::vector<float> a = stream(), b = stream();
    auto item = [&](int slot, const std::vector<float> & mel, size_t chunk) {
        return layers::FastConformerInput{slot, mel.data() + chunk * step, int(std::min(chunk, size_t(p.left_context))), -1, chunk == 0};
    };

    GraphRunner gr(cpu);
    layers::FastConformer encoder(vc::kName, p, w, layers::FastConformerHead{}, gr, 3, 2);
    auto alone = [&](int slot, const std::vector<float> & mel) {
        std::vector<float> frames, out;
        encoder.reset_slot(slot);
        for (size_t chunk = 0; chunk < n_chunks; ++chunk) {
            encoder.forward({item(slot, mel, chunk)}, out);
            frames.insert(frames.end(), out.begin(), out.end());
        }
        return frames;
    };
    const std::vector<float> a_alone = alone(0, a), b_alone = alone(2, b);
    CHECK(a_alone.size() == n_chunks * d);
    CHECK(rel_diff(a_alone, b_alone) > 1e-2); // the streams do differ

    // b starts two calls after a: first and later chunks, and caches of different depths, in one call
    const size_t late = 2;
    std::vector<float> a_beside, b_beside, out;
    encoder.reset_slot(0);
    encoder.reset_slot(2);
    for (size_t call = 0; call < n_chunks + late; ++call) {
        std::vector<layers::FastConformerInput> items;
        if (call < n_chunks) items.push_back(item(0, a, call));
        if (call >= late) items.push_back(item(2, b, call - late));
        encoder.forward(items, out);
        CHECK(out.size() == items.size() * d);
        if (call < n_chunks) a_beside.insert(a_beside.end(), out.begin(), out.begin() + std::ptrdiff_t(d));
        if (call >= late) b_beside.insert(b_beside.end(), out.end() - std::ptrdiff_t(d), out.end());
    }
    CHECK(rel_diff(a_beside, a_alone) < 1e-5);
    CHECK(rel_diff(b_beside, b_alone) < 1e-5);

    // slot 0 has held b's caches by now
    alone(0, b);
    CHECK(alone(0, a) == a_alone);
}

// A conversation for the LLM: prompt tokens, then encoder frames. It is fed its own tokens back.
struct Talk {
    std::vector<int32_t> prompt;
    std::vector<float>   enc; // a frame after the other
    size_t               positions = 0;
};

// What the LLM gave a conversation so far.
struct Heard {
    std::vector<int32_t> text, func; // a position each, the prompt's too
    std::vector<float>   out;        // the first tap of every position

    bool operator==(const Heard & o) const { return text == o.text && func == o.func && out == o.out; }
};

// The conversation's next position: the tokens before it are PAD at its start and behind a prompt position.
static vc::LlmInput next_input(const vc::Params & p, const Talk & t, const Heard & h, int slot) {
    const size_t at = h.text.size();
    const bool after_frame = at > t.prompt.size();
    vc::LlmInput in;
    in.slot      = slot;
    in.text_prev = after_frame ? h.text.back() : p.pad_id;
    in.func_prev = after_frame ? h.func.back() : p.pad_id;
    if (at < t.prompt.size()) in.prompt = t.prompt[at];
    else                      in.enc = t.enc.data() + (at - t.prompt.size()) * p.enc.n_embd;
    return in;
}

// A conversation of prompt tokens, then frames of fixed-seed values.
static Talk random_talk(const vc::Params & p, std::mt19937 & rng, std::vector<int32_t> prompt, size_t frames) {
    Talk t;
    t.prompt    = std::move(prompt);
    t.positions = t.prompt.size() + frames;
    t.enc.resize(frames * p.enc.n_embd);
    for (float & x : t.enc) x = float(rng() >> 8) / 8388608.0f - 1.0f;
    return t;
}

// The conversations in their slots, reset first: every one with positions left is in the call's
// batch, from the call it starts at. The LLM keeps one tap.
static std::vector<Heard> converse(vc::VoiceChatLlm & llm, const vc::Params & p, const std::vector<const Talk *> & talks,
                                   const std::vector<int> & slots, const std::vector<size_t> & first) {
    const size_t d = p.llm_embd;
    std::vector<Heard> heard(talks.size());
    for (const int slot : slots) llm.reset_slot(slot);
    for (size_t call = 0;; ++call) {
        std::vector<vc::LlmInput> items;
        std::vector<size_t> who;
        for (size_t i = 0; i < talks.size(); ++i) {
            if (call < first[i] || heard[i].text.size() == talks[i]->positions) continue;
            items.push_back(next_input(p, *talks[i], heard[i], slots[i]));
            who.push_back(i);
        }
        if (items.empty()) break;
        std::vector<vc::LlmOutput> out;
        llm.step(items, out);
        CHECK(out.size() == items.size() && llm.tap(0).size() == items.size() * d);
        for (size_t k = 0; k < who.size(); ++k) {
            Heard & h = heard[who[k]];
            h.text.push_back(out[k].text);
            h.func.push_back(out[k].func);
            h.out.insert(h.out.end(), llm.tap(0).begin() + std::ptrdiff_t(k * d), llm.tap(0).begin() + std::ptrdiff_t((k + 1) * d));
        }
    }
    return heard;
}

// Conversations that share the LLM's calls from different positions get what they get alone; a
// slot used again repeats its conversation bit for bit; a conversation past the positions the
// LLM keeps, and ids from outside, are refused before anything is written.
static void test_llm_slots() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 5);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t d = p.llm_embd;

    std::mt19937 rng(6);
    const Talk a = random_talk(p, rng, {5, 9}, 4), b = random_talk(p, rng, {}, 8), c = random_talk(p, rng, {17}, 7);

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 3, 8);
    llm.set_taps({int(p.llm_layers)}, false);
    auto run = [&](const std::vector<const Talk *> & talks, const std::vector<int> & slots, const std::vector<size_t> & first) {
        return converse(llm, p, talks, slots, first);
    };

    const Heard alone = run({&a}, {0}, {0})[0];
    CHECK(alone.text.size() == 6 && llm.positions(0) == 6);

    // b starts two calls before a, in another slot
    const std::vector<Heard> shared = run({&b, &a}, {0, 2}, {0, 2});
    CHECK(llm.positions(0) == 8 && llm.positions(2) == 6);
    CHECK(shared[1].text == alone.text && shared[1].func == alone.func);
    CHECK(rel_diff(shared[1].out, alone.out) < 1e-5);
    CHECK(rel_diff(std::vector<float>(shared[0].out.begin(), shared[0].out.begin() + std::ptrdiff_t(6 * d)), alone.out) > 1e-2); // b is another conversation

    // slot 0 is full: refused, alone and in a call with a slot that has room, which stays where it was
    const vc::LlmInput ninth{0, b.enc.data(), -1, p.pad_id, p.pad_id}, seventh{2, a.enc.data(), -1, p.pad_id, p.pad_id};
    std::vector<vc::LlmOutput> out;
    const std::string full = runtime_error_of([&] { llm.step({ninth}, out); });
    CHECK(contains(full, "slot 0") && contains(full, "8"));
    CHECK(!runtime_error_of([&] { llm.step({seventh, ninth}, out); }).empty());
    CHECK(llm.positions(0) == 8 && llm.positions(2) == 6);

    // slot 2 held a, then holds c: the same calls again give the same floats
    run({&c}, {2}, {0});
    CHECK(run({&b, &a}, {0, 2}, {0, 2}) == shared);

    // Ids from outside, a frame that is no number, a full slot: the call is refused whole. a's
    // conversation goes on in slot 1 between calls that name it first, and ends as it does alone.
    const float * frame = a.enc.data();
    const int32_t pad = p.pad_id, past = int32_t(p.llm_vocab);
    std::vector<float> no_number(a.enc.begin(), a.enc.begin() + std::ptrdiff_t(p.enc.n_embd)), unbounded = no_number;
    no_number[1] = std::numeric_limits<float>::quiet_NaN();
    unbounded[2] = -std::numeric_limits<float>::infinity();
    Heard between;
    llm.reset_slot(1);
    while (between.text.size() < a.positions) {
        const vc::LlmInput mine = next_input(p, a, between, 1);
        CHECK(!runtime_error_of([&] { llm.step({mine, ninth}, out); }).empty());
        CHECK(contains(logic_error_of([&] { llm.step({mine, {3, frame, -1, pad, pad}}, out); }), "slot 3"));
        CHECK(contains(logic_error_of([&] { llm.step({mine, mine}, out); }), "slot 1"));
        CHECK(contains(logic_error_of([&] { llm.step({mine, {2, frame, -1, past, pad}}, out); }), std::to_string(past)));
        CHECK(contains(logic_error_of([&] { llm.step({mine, {2, frame, -1, pad, -1}}, out); }), "-1"));
        CHECK(contains(logic_error_of([&] { llm.step({mine, {2, nullptr, past, pad, pad}}, out); }), std::to_string(past)));
        CHECK(!logic_error_of([&] { llm.step({mine, {2, nullptr, -1, pad, pad}}, out); }).empty()); // neither a frame nor a prompt token
        CHECK(contains(runtime_error_of([&] { llm.step({mine, {2, no_number.data(), -1, pad, pad}}, out); }), "slot 2"));
        CHECK(contains(runtime_error_of([&] { llm.step({mine, {2, unbounded.data(), -1, pad, pad}}, out); }), "slot 2"));
        llm.step({mine}, out);
        between.text.push_back(out[0].text);
        between.func.push_back(out[0].func);
        between.out.insert(between.out.end(), llm.tap(0).begin(), llm.tap(0).end());
    }
    CHECK(between == alone);
    CHECK(llm.positions(0) == 8 && llm.positions(2) == 6);
    CHECK(!logic_error_of([&] { llm.step({}, out); }).empty());
}

// A conversation whose frames overflow float32 leaves no number in the slot's state. The next
// conversation in the slot is what it is in a slot nothing has used. Not in a debug build:
// there ggml's rms_norm asserts on the overflow.
#ifdef NDEBUG
static void test_llm_slot_after_overflow() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 5);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
    rw.allocate();
    const vc::Params & p = m.p;

    std::mt19937 rng(6);
    const Talk a = random_talk(p, rng, {5, 9}, 4);
    // every value as large as a float gets, with the signs of the projection's first row: their sum is none
    Talk huge = random_talk(p, rng, {}, 8);
    const std::vector<float> proj_w = host(m.proj_w);
    for (size_t i = 0; i < huge.enc.size(); ++i) {
        huge.enc[i] = std::copysign(std::numeric_limits<float>::max(), proj_w[i % p.enc.n_embd]);
    }

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 1, 8);
    llm.set_taps({int(p.llm_layers)}, false);
    const Heard clean = converse(llm, p, {&a}, {0}, {0})[0];
    const Heard lost  = converse(llm, p, {&huge}, {0}, {0})[0];
    size_t numbers = 0;
    for (const float x : lost.out) numbers += std::isfinite(x);
    std::printf("tiny LLM, frames that overflow: %zu of %zu output values are numbers\n", numbers, lost.out.size());
    CHECK(numbers < lost.out.size()); // or the state it left would be numbers too, and this would show nothing
    CHECK(converse(llm, p, {&a}, {0}, {0})[0] == clean);
}
#endif

// A conversation that outgrows the positions a graph reads goes on in the next size, the last
// one cut to what a slot holds, and a short one that shares its calls across the change gets
// what it gets alone. With no memory for a second graph every change of shape builds one
// again, and no float changes.
static void test_llm_graphs() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 15);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
    rw.allocate();
    const vc::Params & p = m.p;

    std::mt19937 rng(16);
    const Talk longer = random_talk(p, rng, {3}, 71), shorter = random_talk(p, rng, {5, 9}, 4);
    // the short one's 6 positions are calls 61 to 66; the long one has more than 64 from call 64 on
    const std::vector<const Talk *> both = {&longer, &shorter};
    const std::vector<size_t> starts = {0, 61};

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 2, 72);
    llm.set_taps({int(p.llm_layers)}, false);
    const Heard long_alone = converse(llm, p, {&longer}, {0}, {0})[0], short_alone = converse(llm, p, {&shorter}, {1}, {0})[0];
    CHECK(long_alone.text.size() == 72 && llm.positions(0) == 72);
    const std::vector<Heard> shared = converse(llm, p, both, {0, 1}, starts);
    CHECK(shared[0].text == long_alone.text && shared[0].func == long_alone.func && rel_diff(shared[0].out, long_alone.out) < 1e-5);
    CHECK(shared[1].text == short_alone.text && shared[1].func == short_alone.func && rel_diff(shared[1].out, short_alone.out) < 1e-5);
    CHECK(llm.graphs() == 4); // of 1 and of 2 conversations, reading 64 and 72 positions

    GraphRunner tight_gr(cpu);
    vc::VoiceChatLlm tight(p, m.w, m.proj_w, m.proj_b, tight_gr, 2, 72, /*graph_bytes =*/ 0);
    tight.set_taps({int(p.llm_layers)}, false);
    CHECK(converse(tight, p, {&longer}, {0}, {0})[0] == long_alone);
    CHECK(converse(tight, p, both, {0, 1}, starts) == shared);
    CHECK(tight.graphs() == 1);
}

// The weight of a product and the embedding table can be BF16: the published file keeps
// bfloat16 values in float32 tensors, and half the bytes hold them all. ggml rounds the other
// operand of such a product to bfloat16 on the CPU (1e-3 a block here), so the outputs are
// compared with a bound, and over positions whose tokens are given: a token that this
// rounding changes in a model of random weights would change every position after it.
// Another type, and a BF16 tensor the graph adds or scales, is refused when the LLM is built:
// its graph would hold an operation that no backend runs.
static void test_llm_weight_types() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw_f32(cpu, 21), rw_bf16(cpu, 21);
    rw_f32.keep_bf16_values();
    rw_bf16.keep_bf16_values();
    const voicechat_fixture::TinyLlm full = voicechat_fixture::tiny_llm(rw_f32, "M-*M-*", 32, GGML_TYPE_F32);
    const voicechat_fixture::TinyLlm half = voicechat_fixture::tiny_llm(rw_bf16, "M-*M-*", 32, GGML_TYPE_BF16);
    rw_f32.allocate();
    rw_bf16.allocate();
    const vc::Params & p = full.p;
    CHECK(ggml_nbytes(half.w.lm_head) * 2 == ggml_nbytes(full.w.lm_head) && half.w.norm_f->type == GGML_TYPE_F32);

    std::mt19937 rng(22);
    const Talk talk = random_talk(p, rng, {3, 7, 5, 9, 4}, 1); // the frame's tokens before are PAD behind a prompt
    GraphRunner gr_f32(cpu), gr_bf16(cpu);
    vc::VoiceChatLlm of_f32(p, full.w, full.proj_w, full.proj_b, gr_f32, 1, 32), of_bf16(p, half.w, half.proj_w, half.proj_b, gr_bf16, 1, 32);
    of_f32.set_taps({int(p.llm_layers)}, false);
    of_bf16.set_taps({int(p.llm_layers)}, false);
    const Heard a = converse(of_f32, p, {&talk}, {0}, {0})[0], b = converse(of_bf16, p, {&talk}, {0}, {0})[0];
    std::printf("tiny LLM, BF16 matrices against the same values in F32, %zu positions: output %.1e\n", a.text.size(), rel_diff(b.out, a.out));
    CHECK(a.text.size() == 6 && rel_diff(b.out, a.out) < 2e-2);
    CHECK(rel_diff(b.out, a.out) > 0.0); // the rounding is there: not the same graph twice

    {
        voicechat_fixture::RandomWeights rw(cpu, 23);
        const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw, "M-*M-*", 32, GGML_TYPE_F16);
        ggml_set_name(m.w.layers[1].up, "stt_model.llm.layers.1.mixer.up_proj.weight");
        rw.allocate();
        GraphRunner gr(cpu);
        const std::string refused = runtime_error_of([&] { vc::VoiceChatLlm(m.p, m.w, m.proj_w, m.proj_b, gr, 1, 32); });
        CHECK(contains(refused, "f16") && contains(refused, "f32 or bf16"));
    }
    {
        voicechat_fixture::RandomWeights rw(cpu, 23);
        voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
        m.w.layers[0].norm = rw.uniform({int64_t(m.p.llm_embd)}, 0.2f, 1.0f, GGML_TYPE_BF16);
        ggml_set_name(m.w.layers[0].norm, "stt_model.llm.layers.0.norm.weight");
        rw.allocate();
        GraphRunner gr(cpu);
        const std::string refused = runtime_error_of([&] { vc::VoiceChatLlm(m.p, m.w, m.proj_w, m.proj_b, gr, 1, 32); });
        CHECK(contains(refused, "stt_model.llm.layers.0.norm.weight") && contains(refused, "is bf16") && contains(refused, "expected f32"));
        CHECK(!contains(refused, "f32 or bf16"));
    }
}

// The tensors of a checkpoint that can be BF16 are the weights of the products of the LLM and of
// the speech generator's backbone, and the LLM's embedding table: by name, so that a file with
// another tensor in BF16 is refused when it is opened.
static void test_bf16_weight_names() {
    for (const char * name : {"stt_model.embed_tokens.weight", "stt_model.lm_head.weight", "stt_model.function_head.weight",
                              "stt_model.llm.layers.0.mixer.in_proj.weight", "stt_model.llm.layers.55.mixer.down_proj.weight",
                              "stt_model.llm.layers.14.mixer.q_proj.weight", "tts_model.tts_model.backbone.layers.0.self_attn.k_proj.weight",
                              "tts_model.tts_model.backbone.layers.27.mlp.gate_proj.weight"}) {
        CHECK(vc::bf16_weight(name));
    }
    for (const char * name : {"stt_model.llm.layers.0.norm.weight", "stt_model.llm.layers.0.mixer.conv1d.weight",
                              "stt_model.llm.layers.0.mixer.A_log", "stt_model.llm.norm_f.weight", "stt_model.perception.proj.weight",
                              "stt_model.perception.encoder.layers.0.self_attn.linear_q.weight",
                              "stt_model.perception.encoder.layers.0.self_attn.pos_bias_u",
                              "tts_model.tts_model.backbone.layers.0.self_attn.q_norm.weight", "tts_model.tts_model.backbone.norm.weight",
                              "tts_model.tts_model.embed_subword.backbone.encoder.layers.0.self_attn.q_proj.weight",
                              "tts_model.tts_model.mog_head.mlp_stack.0.mlp.gate_proj.weight",
                              "tts_model.tts_model.gated_fusion_audio_text.audio_proj.weight", "tts_model.audio_codec.x.weight",
                              "stt_model.llm.layers.x.mixer.in_proj.weight", "stt_model.llm.layers.0.mixer.in_proj.weight.more", ""}) {
        CHECK(!vc::bf16_weight(name));
    }
}

// The input of block 0 is the sum of three channels, each times its weight: the text token
// before, the projected frame (at a prompt position the prompt token's embedding), and the
// tool token before.
static void test_llm_input() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 9);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw, "-");
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t d = p.llm_embd, n_enc = p.enc.n_embd;
    CHECK(p.text_weight != p.audio_weight && p.audio_weight != p.func_weight && p.text_weight != p.func_weight);
    const std::vector<float> embed = host(m.w.embed), proj_w = host(m.proj_w), proj_b = host(m.proj_b);

    std::vector<float> frame(n_enc);
    std::mt19937 rng(10);
    for (float & x : frame) x = float(rng() >> 8) / 8388608.0f - 1.0f;
    std::vector<float> projected(d);
    for (size_t i = 0; i < d; ++i) {
        double sum = proj_b[i];
        for (size_t j = 0; j < n_enc; ++j) sum += double(proj_w[i * n_enc + j]) * double(frame[j]);
        projected[i] = float(sum);
    }
    auto input = [&](int32_t text, const float * audio, int32_t func) {
        std::vector<float> x(d);
        for (size_t i = 0; i < d; ++i) {
            x[i] = float(double(embed[size_t(text) * d + i]) * double(p.text_weight) + double(audio[i]) * double(p.audio_weight) +
                         double(embed[size_t(func) * d + i]) * double(p.func_weight));
        }
        return x;
    };

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 1, 2);
    llm.set_taps({-2, -1}, false);
    llm.reset_slot(0);
    std::vector<vc::LlmOutput> out;
    llm.step({{0, nullptr, 9, p.pad_id, p.pad_id}}, out); // a prompt position
    const double prompt = rel_diff(llm.tap(1), input(p.pad_id, embed.data() + 9 * d, p.pad_id));
    llm.step({{0, frame.data(), -1, 5, 7}}, out);
    const double projection = rel_diff(llm.tap(0), projected), audio = rel_diff(llm.tap(1), input(5, projected.data(), 7));
    std::printf("tiny LLM, the input of block 0 against its definition: %.1e at a prompt position, %.1e at a frame (projection %.1e)\n",
                prompt, audio, projection);
    CHECK(prompt < 1e-6 && audio < 1e-6 && projection < 1e-6);
}

// A prompt given in slices of several positions a graph leaves the conversation where a
// position a call leaves it, whatever another slot does between the slices.
static void test_llm_prefill() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 11);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t d = p.llm_embd, frames = 4;

    std::mt19937 rng(12);
    const Talk a = random_talk(p, rng, {5, 9, 30, 4, 17, 21, 8}, frames), b = random_talk(p, rng, {11}, 5);

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 2, 12);
    llm.set_taps({int(p.llm_layers)}, false);
    auto step = [&](const Talk & t, Heard & h, int slot) {
        std::vector<vc::LlmOutput> out;
        llm.step({next_input(p, t, h, slot)}, out);
        h.text.push_back(out[0].text);
        h.func.push_back(out[0].func);
        h.out.insert(h.out.end(), llm.tap(0).begin(), llm.tap(0).end());
    };
    // what follows the prompt positions of a conversation that was heard position by position
    auto after_prompt = [&](const Talk & t, const Heard & h) {
        Heard tail;
        tail.text.assign(h.text.begin() + std::ptrdiff_t(t.prompt.size()), h.text.end());
        tail.func.assign(h.func.begin() + std::ptrdiff_t(t.prompt.size()), h.func.end());
        tail.out.assign(h.out.begin() + std::ptrdiff_t(t.prompt.size() * d), h.out.end());
        return tail;
    };

    Heard stepped, other_alone;
    llm.reset_slot(0);
    while (stepped.text.size() < a.positions) step(a, stepped, 0);
    llm.reset_slot(1);
    while (other_alone.text.size() < b.positions) step(b, other_alone, 1);

    // the prompt in slices of 3, 3 and 1, the other slot a position further after each
    llm.reset_slot(0);
    llm.reset_slot(1);
    Heard sliced, other;
    sliced.text.assign(a.prompt.size(), p.pad_id); // nothing is predicted at a prompt position
    sliced.func.assign(a.prompt.size(), p.pad_id);
    sliced.out.assign(a.prompt.size() * d, 0.0f);
    size_t done = 0;
    for (const int n : {3, 3, 1}) {
        llm.prefill(0, a.prompt.data() + done, n);
        done += size_t(n);
        CHECK(llm.positions(0) == int(done));
        step(b, other, 1);
    }
    while (sliced.text.size() < a.positions) step(a, sliced, 0);
    while (other.text.size() < b.positions) step(b, other, 1);
    const Heard want = after_prompt(a, stepped), got = after_prompt(a, sliced);
    const double diff = rel_diff(got.out, want.out);
    std::printf("tiny LLM, 7 prompt positions in slices of 3, 3, 1 against a position a call: the 4 frames after them %.1e\n", diff);
    CHECK(got.text == want.text && got.func == want.func && diff < 1e-5);
    CHECK(other == other_alone);

    // Refused before anything is written: the other conversation goes on in its slot between
    // slices no slot can take, and ends as it does alone.
    const int32_t tokens[3] = {5, 9, int32_t(p.llm_vocab)};
    const std::vector<int32_t> many(13, 5);
    CHECK(llm.positions(0) == 11);
    CHECK(contains(logic_error_of([&] { llm.prefill(2, tokens, 1); }), "slot 2"));
    const std::string full = runtime_error_of([&] { llm.prefill(0, tokens, 2); }); // 11 + 2 of 12
    CHECK(contains(full, "slot 0") && contains(full, "11") && contains(full, "12"));
    llm.reset_slot(1);
    Heard again;
    while (again.text.size() < b.positions) {
        const std::string at = std::to_string(again.text.size());
        CHECK(!logic_error_of([&] { llm.prefill(1, tokens, 0); }).empty());
        CHECK(contains(logic_error_of([&] { llm.prefill(1, tokens, 3); }), std::to_string(p.llm_vocab))); // its last token is none
        const std::string over = runtime_error_of([&] { llm.prefill(1, many.data(), 12 - int(again.text.size()) + 1); });
        CHECK(contains(over, "slot 1") && contains(over, at) && contains(over, "12"));
        step(b, again, 1);
    }
    CHECK(again == other_alone);
}

// A Mamba-2 block against its definition, written out in doubles: what pins, without a
// checkpoint, which group's B and C a head reads (head h reads group h / (heads / groups)).
static void test_llm_mamba_definition() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 7);
    const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw, "M");
    rw.allocate();
    const vc::Params & p = m.p;
    const vc::LlmLayer & L = m.w.layers.at(0);
    const size_t d = p.llm_embd, inner = p.mamba_inner, xbc = p.mamba_xbc, heads = p.mamba_heads, groups = p.mamba_groups;
    const size_t taps = p.mamba_conv, head_dim = inner / heads, state = (xbc - inner) / (2 * groups);
    const std::vector<float> norm = host(L.norm), in_proj = host(L.in_proj), conv_w = host(L.conv_w), conv_b = host(L.conv_b);
    const std::vector<float> a_log = host(L.a_log), skip = host(L.d), dt_bias = host(L.dt_bias), inner_norm = host(L.inner_norm);
    const std::vector<float> out_proj = host(L.out_proj);

    auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    // v / sqrt(mean(v^2) + eps), over [from, from + n)
    auto rms = [&](std::vector<double> & v, size_t from, size_t n) {
        double sum = 0;
        for (size_t i = from; i < from + n; ++i) sum += v[i] * v[i];
        const double scale = 1.0 / std::sqrt(sum / double(n) + double(p.llm_norm_eps));
        for (size_t i = from; i < from + n; ++i) v[i] *= scale;
    };
    std::vector<double> past(xbc * taps, 0.0);           // the conv's last inputs a channel, oldest first
    std::vector<double> ssm(heads * head_dim * state, 0.0);
    auto block = [&](const float * in) {
        std::vector<double> h(in, in + d);
        rms(h, 0, d);
        for (size_t i = 0; i < d; ++i) h[i] *= norm[i];
        std::vector<double> zx(inner + xbc + heads, 0.0); // the gate, the conv's input, a step size a head
        for (size_t r = 0; r < zx.size(); ++r) {
            for (size_t i = 0; i < d; ++i) zx[r] += double(in_proj[r * d + i]) * h[i];
        }
        std::vector<double> u(xbc); // x, then B and C a group
        for (size_t c = 0; c < xbc; ++c) {
            for (size_t k = 0; k + 1 < taps; ++k) past[c * taps + k] = past[c * taps + k + 1];
            past[c * taps + taps - 1] = zx[inner + c];
            double sum = conv_b[c];
            for (size_t k = 0; k < taps; ++k) sum += double(conv_w[c * taps + k]) * past[c * taps + k];
            u[c] = silu(sum);
        }
        std::vector<double> y(inner);
        for (size_t hd = 0; hd < heads; ++hd) {
            const double dt    = std::log1p(std::exp(zx[inner + xbc + hd] + double(dt_bias[hd])));
            const double decay = std::exp(-dt * std::exp(double(a_log[hd])));
            const size_t g     = hd / (heads / groups);
            for (size_t i = 0; i < head_dim; ++i) {
                const double x = u[hd * head_dim + i];
                double sum = 0;
                for (size_t n = 0; n < state; ++n) {
                    double & s = ssm[(hd * head_dim + i) * state + n];
                    s = s * decay + dt * x * u[inner + g * state + n];
                    sum += s * u[inner + (groups + g) * state + n];
                }
                y[hd * head_dim + i] = (sum + x * double(skip[hd])) * silu(zx[hd * head_dim + i]);
            }
        }
        for (size_t g = 0; g < groups; ++g) rms(y, g * (inner / groups), inner / groups);
        std::vector<float> out(d);
        for (size_t i = 0; i < d; ++i) {
            double sum = in[i];
            for (size_t j = 0; j < inner; ++j) sum += double(out_proj[i * inner + j]) * y[j] * double(inner_norm[j]);
            out[i] = float(sum);
        }
        return out;
    };

    GraphRunner gr(cpu);
    vc::VoiceChatLlm llm(p, m.w, m.proj_w, m.proj_b, gr, 1, 6);
    llm.set_taps({-1, 0}, false);
    llm.reset_slot(0);
    std::mt19937 rng(8);
    Worst worst;
    for (int32_t t = 0; t < 6; ++t) {
        std::vector<float> frame(p.enc.n_embd);
        for (float & x : frame) x = float(rng() >> 8) / 8388608.0f - 1.0f;
        std::vector<vc::LlmOutput> out;
        llm.step({{0, frame.data(), -1, (7 * t + 3) % int32_t(p.llm_vocab), (5 * t + 1) % int32_t(p.llm_vocab)}}, out);
        const std::vector<float> want = block(llm.tap(0).data());
        worst.add(llm.tap(1).data(), want.data(), d);
    }
    std::printf("tiny LLM, a Mamba-2 block against its definition, 6 positions: %.1e\n", worst.rel());
    CHECK(worst.peak > 0.1 && worst.rel() < 1e-5);
}

// Two streams in the transcript decoder's calls, in different slots and from different calls
// on, add the tokens each adds alone, and a slot used again repeats its stream. The decoder
// gives every token it emits; the shared one shows the same tokens with or without that list.
static void test_transcript_slots() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 13);
    const voicechat_fixture::TinyRnnt m = voicechat_fixture::tiny_rnnt(rw);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t n_enc = p.enc.n_embd, frames = 24, late = 3;

    std::mt19937 rng(14);
    auto stream = [&] {
        std::vector<float> x(frames * n_enc);
        for (float & v : x) v = 2.0f * (float(rng() >> 8) / 8388608.0f - 1.0f);
        return x;
    };
    const std::vector<float> a = stream(), b = stream();

    GraphRunner gr(cpu);
    vc::VoiceChatTranscript transcript(p, m.w, m.vocab, gr, 3);
    using Added = std::vector<std::vector<int32_t>>; // the tokens a frame added
    auto alone = [&](const std::vector<float> & x, int slot) {
        transcript.reset_slot(slot);
        Added added;
        for (size_t t = 0; t < frames; ++t) {
            const auto got = transcript.step({{slot, x.data() + t * n_enc}});
            CHECK(got.size() == 1);
            added.push_back(got[0]);
        }
        return added;
    };
    const Added a_alone = alone(a, 0), b_alone = alone(b, 0);
    size_t n_a = 0, n_b = 0, most = 0;
    for (const auto & tokens : a_alone) { n_a += tokens.size(); most = std::max(most, tokens.size()); }
    for (const auto & tokens : b_alone) n_b += tokens.size();
    CHECK(n_a > 4 && n_b > 4 && a_alone != b_alone && most <= p.rnnt.max_symbols);
    CHECK(most > 1); // a frame can add several tokens

    // b in slot 2 from the start, a in slot 1 from the third call on
    transcript.reset_slot(1);
    transcript.reset_slot(2);
    Added a_beside, b_beside;
    for (size_t call = 0; call < frames + late; ++call) {
        std::vector<vc::TranscriptInput> items;
        if (call < frames) items.push_back({2, b.data() + call * n_enc});
        if (call >= late) items.push_back({1, a.data() + (call - late) * n_enc});
        const auto got = transcript.step(items);
        CHECK(got.size() == items.size());
        if (call < frames) b_beside.push_back(got[0]);
        if (call >= late) a_beside.push_back(got.back());
    }
    CHECK(a_beside == a_alone && b_beside == b_alone);
    CHECK(alone(a, 2) == a_alone); // the slot held b

    // the text of a stream: a space where a word starts, none before the first
    std::string text, want;
    transcript.reset_slot(0);
    for (size_t t = 0; t < frames; ++t) {
        const auto got = transcript.step({{0, a.data() + t * n_enc}});
        text += transcript.text(0, got[0]);
        for (const int32_t token : got[0]) {
            CHECK(token >= 0 && size_t(token) < m.vocab.size()); // never blank
            const std::string & piece = m.vocab[size_t(token)];
            const bool word = piece.compare(0, 3, "\xE2\x96\x81") == 0;
            if (word && !want.empty()) want += ' ';
            want += word ? piece.substr(3) : piece;
        }
    }
    CHECK(text == want && text.find(' ') != std::string::npos && text.find("\xE2") == std::string::npos);

    CHECK(contains(logic_error_of([&] { transcript.step({{3, a.data()}}); }), "slot 3"));
    CHECK(contains(logic_error_of([&] { transcript.reset_slot(3); }), "slot 3"));
    CHECK(contains(logic_error_of([&] { transcript.reset_slot(-1); }), "slot -1"));
    CHECK(contains(logic_error_of([&] { transcript.text(3, {}); }), "slot 3"));
    CHECK(contains(logic_error_of([&] { transcript.step({{1, a.data()}, {1, b.data()}}); }), "slot 1"));
    CHECK(!logic_error_of([&] { transcript.step({{0, nullptr}}); }).empty());
    CHECK(!logic_error_of([&] { transcript.step({}); }).empty());

    // the shared decoder: the list of what it emitted does not change what it shows
    std::vector<float> projected(frames * p.rnnt.joint_dim);
    {
        const std::vector<float> w = host(m.w.joint_enc_w), bias = host(m.w.joint_enc_b);
        for (size_t t = 0; t < frames; ++t) {
            for (size_t i = 0; i < p.rnnt.joint_dim; ++i) {
                double sum = bias[i];
                for (size_t j = 0; j < n_enc; ++j) sum += double(w[i * n_enc + j]) * double(a[t * n_enc + j]);
                projected[t * p.rnnt.joint_dim + i] = float(sum);
            }
        }
    }
    GraphRunner gr_shown(cpu), gr_both(cpu);
    layers::RnntDecoder shown_only("test", p.rnnt, m.w, m.vocab, gr_shown, 1), both("test", p.rnnt, m.w, m.vocab, gr_both, 1);
    std::vector<std::vector<int32_t>> emitted;
    const auto shown = shown_only.greedy({{0, projected.data()}}, int(frames));
    CHECK(both.greedy({{0, projected.data()}}, int(frames), &emitted) == shown);
    CHECK(emitted.size() == 1 && emitted[0].size() > shown[0].size()); // punctuation it does not show
    std::vector<int32_t> every;
    for (const auto & tokens : a_alone) every.insert(every.end(), tokens.begin(), tokens.end());
    CHECK(emitted[0] == every); // and the transcript is what the search emitted
}

// What the speech generator made of a conversation's text tokens.
struct Said {
    std::vector<int32_t> codes;  // n_codebooks a frame
    std::vector<float>   hidden; // the backbone's output with the text and without: 2 * tts_embd a frame
    bool operator==(const Said & o) const { return codes == o.codes && hidden == o.hidden; }
};

// The conversations (a text token a frame) in their slots, reset first with their seeds: every one
// with frames left is in the call's batch, from the call it starts at. The taps are on.
static std::vector<Said> speak(vc::VoiceChatTts & tts, const vc::Params & p, const std::vector<const std::vector<int32_t> *> & talks,
                               const std::vector<int> & slots, const std::vector<size_t> & first, const vc::TtsSampling & sampling,
                               const std::vector<uint64_t> & seeds) {
    const size_t d = p.tts_embd, n_cb = p.n_codebooks, components = p.mog_predictions, latent = p.latent;
    const size_t passes = tts.pass_codebooks().size();
    std::vector<Said> said(talks.size());
    for (size_t i = 0; i < slots.size(); ++i) tts.reset_slot(slots[i], seeds[i]);
    for (size_t call = 0;; ++call) {
        std::vector<vc::TtsInput> items;
        std::vector<size_t>       who;
        for (size_t i = 0; i < talks.size(); ++i) {
            const size_t at = said[i].codes.size() / n_cb;
            if (call < first[i] || at == talks[i]->size()) continue;
            vc::TtsInput item;
            item.slot = slots[i];
            item.text = (*talks[i])[at];
            items.push_back(item);
            who.push_back(i);
        }
        if (items.empty()) break;
        std::vector<int32_t> codes;
        tts.step(items, sampling, codes);
        CHECK(codes.size() == items.size() * n_cb && tts.tap_hidden().size() == items.size() * 2 * d);
        CHECK(tts.tap_in().size() == items.size() * 2 * d && tts.tap_logits().size() == items.size() * passes * components);
        CHECK(tts.tap_z().size() == items.size() * passes * latent);
        for (size_t k = 0; k < who.size(); ++k) {
            Said & to = said[who[k]];
            to.codes.insert(to.codes.end(), codes.begin() + std::ptrdiff_t(k * n_cb), codes.begin() + std::ptrdiff_t((k + 1) * n_cb));
            to.hidden.insert(to.hidden.end(), tts.tap_hidden().begin() + std::ptrdiff_t(k * 2 * d),
                             tts.tap_hidden().begin() + std::ptrdiff_t((k + 1) * 2 * d));
        }
    }
    return said;
}

static void test_tts_slots() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 11);
    const voicechat_fixture::TinyTts m = voicechat_fixture::tiny_tts(rw);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t d = p.tts_embd, n_cb = p.n_codebooks, vocab = p.llm_vocab, components = p.mog_predictions, latent = p.latent;
    const int32_t eos = p.eos_id, pad = p.pad_id;

    GraphRunner gr(cpu);
    vc::VoiceChatTts tts(p, m.w, m.tables, gr, 3, 8);
    tts.set_taps(true);
    CHECK(tts.pass_codebooks() == (std::vector<int>{1, 1, 1}));
    const size_t passes = tts.pass_codebooks().size();
    vc::TtsSampling greedy;
    greedy.guidance = p.guidance_scale;
    greedy.top_k    = 1;

    // the subword table: a row a token, the padding token's last
    const std::vector<float> table = tts.subword_table();
    CHECK(table.size() == (vocab + 1) * d);
    const std::vector<float> cont = host(m.w.cont_emb), special = host(m.w.special_emb);
    auto kind = [&](size_t id) { // what a token's flags add to its row
        const size_t c = size_t(m.tables.is_continuation[std::min(id, size_t(m.tables.subword_pad))]);
        const size_t f = size_t(m.tables.special_flags[std::min(id, size_t(m.tables.bos_eos_pad))]);
        std::vector<float> v(d);
        for (size_t i = 0; i < d; ++i) v[i] = cont[c * d + i] + special[f * d + i];
        return v;
    };
    auto characters = [&](size_t id) { // its row without them
        std::vector<float>       v = rows(table, d, id, 1);
        const std::vector<float> k = kind(id);
        for (size_t i = 0; i < d; ++i) v[i] -= k[i];
        return v;
    };
    for (const size_t id : {size_t(0), size_t(1), size_t(2)}) CHECK(rows(table, d, id, 1) == kind(id)); // no character of the alphabet
    CHECK(rel_diff(characters(3), characters(11)) < 1e-5);     // "<pad>" reads as "ad": the other characters are dropped
    CHECK(rel_diff(characters(9), characters(11)) > 1e-2);     // "ab" is another token
    CHECK(rel_diff(characters(vocab), characters(4)) > 1e-2);  // the padding token has a character of its own

    // a conversation is a text token a frame; every one with frames left is in the call's batch, from the call it starts at
    const std::vector<int32_t> a = {pad, 1, 9, 10, eos, pad}, b = {pad, pad, 1, 11, 4, 5, eos, pad}, c = {1, 6, 7, 8, eos, pad, pad};
    auto run = [&](const std::vector<const std::vector<int32_t> *> & talks, const std::vector<int> & slots, const std::vector<size_t> & first,
                   const vc::TtsSampling & sampling, const std::vector<uint64_t> & seeds) {
        return speak(tts, p, talks, slots, first, sampling, seeds);
    };

    const Said alone = run({&a}, {0}, {0}, greedy, {0})[0];
    CHECK(alone.codes.size() == a.size() * n_cb && tts.positions(0) == 6);
    for (const int32_t code : alone.codes) CHECK(code >= 0 && code < int32_t(p.codebook_size));

    // b starts two calls before a, in another slot
    const std::vector<Said> shared = run({&b, &a}, {0, 2}, {0, 2}, greedy, {0, 0});
    CHECK(tts.positions(0) == 8 && tts.positions(2) == 6);
    CHECK(shared[1].codes == alone.codes);
    CHECK(rel_diff(shared[1].hidden, alone.hidden) < 1e-5);
    CHECK(rel_diff(rows(shared[0].hidden, 2 * d, 0, 6), alone.hidden) > 1e-2); // b is another conversation

    // slot 0 is full: refused, alone and in a call with a slot that has room, which stays where it was
    auto frame = [](int slot, int32_t text) {
        vc::TtsInput item;
        item.slot = slot;
        item.text = text;
        return item;
    };
    std::vector<int32_t> out;
    const std::string full = runtime_error_of([&] { tts.step({frame(0, pad)}, greedy, out); });
    CHECK(contains(full, "slot 0") && contains(full, "8"));
    CHECK(!runtime_error_of([&] { tts.step({frame(2, pad), frame(0, pad)}, greedy, out); }).empty());
    CHECK(tts.positions(0) == 8 && tts.positions(2) == 6);

    // slot 2 held a, then holds c: the same calls again give the same floats
    run({&c}, {2}, {0}, greedy, {0});
    CHECK(run({&b, &a}, {0, 2}, {0, 2}, greedy, {0, 0}) == shared);

    // The codes of the frame before are the slot's own unless they are given: none before the
    // first frame, and a frame of silence whatever they were when the text token ends a turn.
    {
        const std::vector<int32_t> none(n_cb, m.tables.code_pad), other = {7, 0, 4};
        const std::vector<int32_t> silence(m.tables.silence_codes.begin(), m.tables.silence_codes.end());
        auto input_of = [&](int32_t text, const int32_t * prev) {
            tts.reset_slot(1, 0);
            vc::TtsInput item = frame(1, text);
            item.prev_codes   = prev;
            tts.step({item}, greedy, out);
            return tts.tap_in();
        };
        CHECK(input_of(pad, nullptr) == input_of(pad, none.data()));
        CHECK(input_of(pad, other.data()) != input_of(pad, none.data()));
        CHECK(input_of(eos, other.data()) == input_of(eos, silence.data()));
        CHECK(input_of(pad, other.data()) != input_of(pad, silence.data()));

        tts.reset_slot(1, 0);
        for (size_t f = 0; f < a.size(); ++f) { // given its own codes, a conversation is what it is without
            vc::TtsInput item = frame(1, a[f]);
            if (f) item.prev_codes = alone.codes.data() + (f - 1) * n_cb;
            tts.step({item}, greedy, out);
            CHECK(out == std::vector<int32_t>(alone.codes.begin() + std::ptrdiff_t(f * n_cb), alone.codes.begin() + std::ptrdiff_t((f + 1) * n_cb)));
            CHECK(tts.tap_hidden() == rows(alone.hidden, 2 * d, f, 1));
        }
    }

    // sampling: a slot's draws follow its seed, and draws that are given take their place
    vc::TtsSampling sampled;
    sampled.guidance    = p.guidance_scale;
    sampled.top_p       = p.top_p;
    sampled.noise_scale = p.noise_scale;
    const std::vector<Said> seeded = run({&b, &b, &b}, {0, 1, 2}, {0, 0, 0}, sampled, {7, 7, 8});
    CHECK(seeded[0].codes == seeded[1].codes && seeded[0].codes != seeded[2].codes);
    std::mt19937 rng(12);
    std::vector<float> uniform(passes * components), normal(passes * latent);
    for (float & x : uniform) x = float(rng() >> 8) / 16777216.0f;
    for (float & x : normal) x = 3.0f * (float(rng() >> 8) / 8388608.0f - 1.0f);
    auto drawn = [&](int slot, uint64_t seed, const std::vector<float> & gauss) {
        tts.reset_slot(slot, seed);
        vc::TtsInput item = frame(slot, pad);
        item.uniform      = uniform.data();
        item.normal       = gauss.data();
        tts.step({item}, sampled, out);
        return tts.tap_z();
    };
    std::vector<float> opposite = normal;
    for (float & x : opposite) x = -x;
    CHECK(drawn(0, 7, normal) == drawn(1, 8, normal));
    CHECK(drawn(0, 7, normal) != drawn(0, 7, opposite));

    // Ids from outside, sampling no call can use, a full slot: the call is refused whole. a's
    // conversation goes on in slot 1 between calls that name it first, and ends as it does
    // alone, with the draws it has alone.
    const int32_t past = int32_t(vocab);
    const float   inf  = std::numeric_limits<float>::infinity();
    const std::vector<int32_t> control = {0, 9, 0}, negative = {0, 0, -2}; // 8 is "no code"; 9 is no row of a codebook
    const std::vector<std::function<void(vc::TtsSampling &)>> changes = {
        [](vc::TtsSampling & t) { t.top_k = 5; },
        [](vc::TtsSampling & t) { t.top_k = -1; },
        [](vc::TtsSampling & t) { t.top_p = 0.0f; },
        [](vc::TtsSampling & t) { t.top_p = 1.5f; },
        [](vc::TtsSampling & t) { t.guidance = -0.5f; },
        [](vc::TtsSampling & t) { t.noise_scale = -1.0f; },
        [inf](vc::TtsSampling & t) { t.guidance = inf; },
        [](vc::TtsSampling & t) { t.guidance = std::numeric_limits<float>::quiet_NaN(); },
        [inf](vc::TtsSampling & t) { t.noise_scale = inf; },
    };
    const Said uninterrupted = run({&a}, {1}, {0}, sampled, {5})[0];
    run({&b}, {2}, {0}, greedy, {0}); // slot 2 is full
    tts.reset_slot(0, 0);
    tts.reset_slot(1, 5);
    Said between;
    for (size_t f = 0; f < a.size(); ++f) {
        const vc::TtsInput mine = frame(1, a[f]);
        CHECK(!runtime_error_of([&] { tts.step({mine, frame(2, pad)}, greedy, out); }).empty());
        CHECK(contains(logic_error_of([&] { tts.step({mine, frame(3, pad)}, greedy, out); }), "slot 3"));
        CHECK(contains(logic_error_of([&] { tts.step({mine, mine}, greedy, out); }), "slot 1"));
        CHECK(contains(logic_error_of([&] { tts.step({mine, frame(0, past)}, greedy, out); }), std::to_string(past)));
        CHECK(contains(logic_error_of([&] { tts.step({mine, frame(0, -1)}, greedy, out); }), "-1"));
        vc::TtsInput item = frame(0, pad);
        item.prev_codes   = control.data();
        CHECK(contains(logic_error_of([&] { tts.step({mine, item}, greedy, out); }), "9"));
        item.prev_codes = negative.data();
        CHECK(contains(logic_error_of([&] { tts.step({mine, item}, greedy, out); }), "-2"));
        item.prev_codes = nullptr;
        item.uniform    = uniform.data(); // the uniform draws without the normal ones
        CHECK(!logic_error_of([&] { tts.step({mine, item}, sampled, out); }).empty());
        for (const auto & change : changes) {
            vc::TtsSampling bad = sampled;
            change(bad);
            CHECK(!logic_error_of([&] { tts.step({mine}, bad, out); }).empty());
        }
        tts.step({mine}, sampled, out);
        between.codes.insert(between.codes.end(), out.begin(), out.end());
        between.hidden.insert(between.hidden.end(), tts.tap_hidden().begin(), tts.tap_hidden().end());
    }
    CHECK(between == uninterrupted && uninterrupted.codes != alone.codes);
    CHECK(tts.positions(0) == 0 && tts.positions(2) == 8);
    CHECK(contains(logic_error_of([&] { tts.reset_slot(3, 0); }), "slot 3"));
    CHECK(!logic_error_of([&] { tts.step({}, greedy, out); }).empty());

    // A guidance so large that the mixture's logits are no numbers: the call fails and says for
    // which slot, and the slot holds a conversation again once it is reset.
    {
        vc::TtsSampling huge = greedy;
        huge.guidance        = std::numeric_limits<float>::max();
        tts.reset_slot(1, 0);
        CHECK(contains(runtime_error_of([&] { tts.step({frame(1, a[0])}, huge, out); }), "slot 1"));
        CHECK(run({&a}, {1}, {0}, greedy, {0})[0] == alone);
    }

    // the backbone's attention window is not implemented: a conversation that could pass it is refused
    GraphRunner other(cpu);
    const std::string window = logic_error_of([&] { vc::VoiceChatTts(p, m.w, m.tables, other, 1, 62); });
    CHECK(contains(window, "62") && contains(window, "64"));
}

// The attention caches of both networks can be BF16 (Params::kv_cache_type), and the matrices
// of the speech generator's backbone too. What a position stores is then rounded, and ggml
// rounds the other operand of a product with a BF16 weight on the CPU, so the outputs are
// compared with a bound, over positions that depend on no token or code computed before.
static void test_bf16_caches_and_backbone() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    {
        voicechat_fixture::RandomWeights rw(cpu, 24);
        const voicechat_fixture::TinyLlm m = voicechat_fixture::tiny_llm(rw);
        rw.allocate();
        vc::Params half = m.p;
        half.kv_cache_type = GGML_TYPE_BF16;
        std::mt19937 rng(25);
        const Talk talk = random_talk(m.p, rng, {3, 7, 5, 9, 4}, 1); // the frame's tokens before are PAD behind a prompt
        GraphRunner gr_f32(cpu), gr_bf16(cpu);
        vc::VoiceChatLlm of_f32(m.p, m.w, m.proj_w, m.proj_b, gr_f32, 1, 32), of_bf16(half, m.w, m.proj_w, m.proj_b, gr_bf16, 1, 32);
        of_f32.set_taps({int(m.p.llm_layers)}, false);
        of_bf16.set_taps({int(m.p.llm_layers)}, false);
        const Heard a = converse(of_f32, m.p, {&talk}, {0}, {0})[0], b = converse(of_bf16, half, {&talk}, {0}, {0})[0];
        std::printf("tiny LLM, a BF16 attention cache against F32, %zu positions: output %.1e\n", a.text.size(), rel_diff(b.out, a.out));
        CHECK(rel_diff(b.out, a.out) > 0.0 && rel_diff(b.out, a.out) < 2e-2);
    }

    vc::TtsSampling greedy;
    greedy.top_k = 1;
    const std::vector<int32_t> one = {9}; // a frame: it reads the voice prompt's positions and its own
    auto first_frame = [&](const voicechat_fixture::TinyTts & m, const vc::Params & p) {
        GraphRunner gr(cpu);
        vc::VoiceChatTts tts(p, m.w, m.tables, gr, 1, 8);
        tts.set_taps(true);
        vc::TtsSampling sampling = greedy;
        sampling.guidance = p.guidance_scale;
        return speak(tts, p, {&one}, {0}, {0}, sampling, {0})[0].hidden;
    };
    {
        voicechat_fixture::RandomWeights rw_f32(cpu, 26), rw_bf16(cpu, 26);
        rw_f32.keep_bf16_values();
        rw_bf16.keep_bf16_values();
        const voicechat_fixture::TinyTts full = voicechat_fixture::tiny_tts(rw_f32, 64, nullptr, GGML_TYPE_F32);
        const voicechat_fixture::TinyTts half = voicechat_fixture::tiny_tts(rw_bf16, 64, nullptr, GGML_TYPE_BF16);
        rw_f32.allocate();
        rw_bf16.allocate();
        CHECK(half.w.layers[0].gate->type == GGML_TYPE_BF16 && half.w.sub_layer.gate->type == GGML_TYPE_F32);
        const std::vector<float> a = first_frame(full, full.p), b = first_frame(half, half.p);
        std::printf("tiny speech generator, a BF16 backbone against the same values in F32: hidden %.1e\n", rel_diff(b, a));
        CHECK(rel_diff(b, a) > 0.0 && rel_diff(b, a) < 2e-2);

        vc::Params cached = full.p;
        cached.kv_cache_type = GGML_TYPE_BF16;
        const std::vector<float> c = first_frame(full, cached);
        std::printf("tiny speech generator, a BF16 attention cache against F32: hidden %.1e\n", rel_diff(c, a));
        CHECK(rel_diff(c, a) > 0.0 && rel_diff(c, a) < 2e-2);
    }
    {
        voicechat_fixture::RandomWeights rw(cpu, 27);
        const voicechat_fixture::TinyTts m = voicechat_fixture::tiny_tts(rw, 64, nullptr, GGML_TYPE_F16);
        rw.allocate();
        GraphRunner gr(cpu);
        const std::string refused = runtime_error_of([&] { vc::VoiceChatTts(m.p, m.w, m.tables, gr, 1, 8); });
        CHECK(contains(refused, "f16") && contains(refused, "f32 or bf16"));
    }
    {
        voicechat_fixture::RandomWeights rw(cpu, 27);
        voicechat_fixture::TinyTts m = voicechat_fixture::tiny_tts(rw);
        m.w.layers[1].q_norm = rw.uniform({int64_t(m.p.tts_head_dim)}, 0.2f, 0.0f, GGML_TYPE_BF16);
        ggml_set_name(m.w.layers[1].q_norm, "tts_model.tts_model.backbone.layers.1.self_attn.q_norm.weight");
        rw.allocate();
        GraphRunner gr(cpu);
        const std::string refused = runtime_error_of([&] { vc::VoiceChatTts(m.p, m.w, m.tables, gr, 1, 8); });
        CHECK(contains(refused, "backbone.layers.1.self_attn.q_norm.weight") && contains(refused, "is bf16") && contains(refused, "expected f32"));
    }
}

// As test_llm_graphs, for the speech generator's frame graphs: the voice prompt's positions count.
static void test_tts_graphs() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 17);
    const voicechat_fixture::TinyTts m = voicechat_fixture::tiny_tts(rw, /*window =*/ 80);
    rw.allocate();
    const vc::Params & p = m.p;
    CHECK(p.voice_positions == 3);

    std::mt19937 rng(18);
    std::vector<int32_t> longer(72), shorter = {p.pad_id, 1, 9, 10, p.eos_id, p.pad_id};
    for (int32_t & token : longer) token = int32_t(rng() % p.llm_vocab);
    // the short one's 6 frames are calls 58 to 63; the long one's frame is past 64 positions from call 61 on
    const std::vector<const std::vector<int32_t> *> both = {&longer, &shorter};
    const std::vector<size_t> starts = {0, 58};
    vc::TtsSampling greedy;
    greedy.guidance = p.guidance_scale;
    greedy.top_k    = 1;

    GraphRunner gr(cpu);
    vc::VoiceChatTts tts(p, m.w, m.tables, gr, 2, 72);
    tts.set_taps(true);
    const Said long_alone = speak(tts, p, {&longer}, {0}, {0}, greedy, {0})[0], short_alone = speak(tts, p, {&shorter}, {1}, {0}, greedy, {0})[0];
    CHECK(tts.positions(0) == 72);
    const std::vector<Said> shared = speak(tts, p, both, {0, 1}, starts, greedy, {0, 0});
    CHECK(shared[0].codes == long_alone.codes && rel_diff(shared[0].hidden, long_alone.hidden) < 1e-5);
    CHECK(shared[1].codes == short_alone.codes && rel_diff(shared[1].hidden, short_alone.hidden) < 1e-5);
    CHECK(tts.graphs() == 4); // of 1 and of 2 conversations, reading 64 and 75 positions

    GraphRunner tight_gr(cpu);
    vc::VoiceChatTts tight(p, m.w, m.tables, tight_gr, 2, 72, /*graph_bytes =*/ 0);
    tight.set_taps(true);
    CHECK(speak(tight, p, {&longer}, {0}, {0}, greedy, {0})[0] == long_alone);
    CHECK(speak(tight, p, both, {0, 1}, starts, greedy, {0, 0}) == shared);
    CHECK(tight.graphs() == 1);
}

// The voice prompt is behind every conversation. Slot 0 has the prompt's keys and values as its
// own frames left them, the other slots and a slot that is reset as they are written for a new
// conversation: the first frame is the same everywhere, and another one behind another voice.
static void test_tts_voice() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 19);
    const voicechat_fixture::TinyTts m = voicechat_fixture::tiny_tts(rw, /*window =*/ 80);
    vc::TtsWeights other_voice = m.w;
    other_voice.voice = rw.uniform({int64_t(m.p.tts_embd), int64_t(m.p.voice_positions)}, 1.0f);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t d = p.tts_embd;
    vc::TtsSampling greedy;
    greedy.guidance = p.guidance_scale;
    greedy.top_k    = 1;
    auto first_frame = [&](vc::VoiceChatTts & tts, int slot) { // the backbone's output, with the text and without
        vc::TtsInput item;
        item.slot = slot;
        item.text = 9;
        std::vector<int32_t> codes;
        tts.step({item}, greedy, codes);
        return tts.tap_hidden();
    };

    // rows of 75 positions: the prompt's 3 are read out of the start of a longer row
    GraphRunner gr(cpu);
    vc::VoiceChatTts tts(p, m.w, m.tables, gr, 3, 72);
    tts.set_taps(true);
    const std::vector<float> computed = first_frame(tts, 0), written = first_frame(tts, 2);
    CHECK(computed.size() == 2 * d && written == computed);
    tts.reset_slot(0, 0);
    CHECK(tts.positions(0) == 0 && first_frame(tts, 0) == computed);

    GraphRunner other_gr(cpu);
    vc::VoiceChatTts other(p, other_voice, m.tables, other_gr, 3, 72);
    other.set_taps(true);
    const std::vector<float> behind_other = first_frame(other, 2);
    for (const size_t row : {size_t(0), size_t(1)}) CHECK(rel_diff(rows(behind_other, d, row, 1), rows(computed, d, row, 1)) > 1e-2);
}

template <class T>
static void write_values(const fs::path & file, const std::vector<T> & values) {
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), std::streamsize(values.size() * sizeof(T)));
    CHECK(out.good());
}

// The reader of the reference's dump cases, on a case written here.
static void test_dump_case(const fs::path & scratch) {
    const fs::path dir = scratch / "voicechat_dump_case";
    fs::remove_all(dir);
    fs::create_directories(dir);
    auto manifest = [&](int force_bos_position) {
        std::ofstream(dir / "manifest.json")
            << R"({"prompt_len": 2, "positions": 6, "wav": "/somewhere/user.wav", "force_bos_position": )" << force_bos_position
            << R"(, "tensors": [{"name": "x", "dtype": "f32", "shape": [2, 3], "file": "x.bin"},)"
            << R"( {"name": "text_tokens", "dtype": "i64", "shape": [6], "file": "text_tokens.bin"}]})";
    };
    const std::vector<float>   x      = {0.5f, -1.0f, 2.0f, 3.0f, 4.5f, -6.0f};
    const std::vector<int64_t> tokens = {12, 12, 12, 12, 12, 7};
    manifest(4);
    write_values(dir / "x.bin", x);
    write_values(dir / "text_tokens.bin", tokens);

    const DumpCase c(dir);
    CHECK(c.prompt_len == 2 && c.positions == 6 && c.force_bos_position == 4);
    CHECK(c.wav == "/somewhere/user.wav" && c.from_case.empty());
    CHECK(c.f32("x") == x && c.i64("text_tokens") == tokens);
    CHECK(c.shape("x") == (std::vector<int64_t>{2, 3}) && c.shape("text_tokens") == (std::vector<int64_t>{6}));
    CHECK(c.forced_bos() == 4); // no BOS among the tokens before position 4: the turn was started from outside

    // a waveform written and read back: 16 bits a sample
    const std::vector<float> samples = {0.0f, 0.25f, -0.5f, 1.0f, -1.0f, 1.5f, 3e-5f};
    write_wav_mono(dir / "said.wav", samples, 22050);
    const std::vector<float> back = read_wav_mono(dir / "said.wav", 22050);
    CHECK(back.size() == samples.size());
    for (size_t i = 0; i < samples.size(); ++i) CHECK(std::fabs(back[i] - std::max(-1.0f, std::min(1.0f, samples[i]))) < 4e-5f);
    CHECK(contains(runtime_error_of([&] { read_wav_mono(dir / "said.wav", 16000); }), "22050"));
    CHECK(contains(runtime_error_of([&] { write_wav_mono(dir / "no_such_folder" / "said.wav", samples, 22050); }), "no_such_folder"));

    const std::string missing = runtime_error_of([&] { c.f32("y"); });
    CHECK(contains(missing, "manifest.json") && contains(missing, "y"));
    const std::string other = runtime_error_of([&] { c.f32("text_tokens"); });
    CHECK(contains(other, "text_tokens.bin") && contains(other, "i64") && contains(other, "f32"));
    CHECK(contains(runtime_error_of([&] { c.i64("x"); }), "x.bin"));
    CHECK(contains(runtime_error_of([&] { c.shape("y"); }), "manifest.json"));

    write_values(dir / "x.bin", std::vector<float>(x.begin(), x.begin() + 5)); // a float short
    const std::string truncated = runtime_error_of([&] { c.f32("x"); });
    CHECK(contains(truncated, "x.bin") && contains(truncated, "20") && contains(truncated, "24"));

    // the agent had already started a turn: the reference leaves the position alone
    write_values(dir / "text_tokens.bin", std::vector<int64_t>{12, 12, DumpCase::kBosId, 5, 12, 7});
    CHECK(DumpCase(dir).forced_bos() == -1);
    write_values(dir / "text_tokens.bin", tokens);
    manifest(-1);
    CHECK(DumpCase(dir).forced_bos() == -1);

    // a case of the speech generator alone names the case its tokens come from, and no audio
    auto generator = [&](const char * top_p_or_k) {
        std::ofstream(dir / "manifest.json")
            << R"({"prompt_len": 0, "positions": 6, "from_case": "turn_taking_10s", "settings": {"speech_generation": )"
            << R"({"guidance_scale": 0.2, "noise_scale": 0.001, "top_p_or_k": )" << top_p_or_k << R"(}}, "tensors": []})";
    };
    generator("0.95");
    const DumpCase sampled(dir);
    CHECK(sampled.wav.empty() && sampled.from_case == "turn_taking_10s" && sampled.force_bos_position == -1);
    CHECK(sampled.guidance_scale == 0.2 && sampled.noise_scale == 0.001 && sampled.top_p == 0.95 && sampled.top_k == 0);
    CHECK(!sampled.has("x") && c.has("x"));
    // an integer is a number of components, a float a probability: 1 and 1.0 are not the same sampling
    generator("1");
    CHECK(DumpCase(dir).top_k == 1 && DumpCase(dir).top_p == 0);
    generator("1.0");
    CHECK(DumpCase(dir).top_k == 0 && DumpCase(dir).top_p == 1);

    fs::remove(dir / "manifest.json");
    CHECK(contains(runtime_error_of([&] { DumpCase missing_manifest(dir); }), "manifest.json"));
    fs::remove_all(dir);
}

// The message of the std::runtime_error that loading `dir` on the CPU throws, "" when it loads.
static std::string load_error(const std::string & dir) {
    try {
        auto ml = ModelLoader::open(dir);
        vc::Shared s;
        std::unique_ptr<Weights> weights;
        vc::load(*ml, find_device("CPU"), s, weights);
    } catch (const std::runtime_error & e) {
        return e.what();
    }
    return "";
}

// Every tensor of the file is declared with the shape the hparams imply, and the hparams
// are those of the published model.
static void test_checkpoint(const ModelLoader & ml, const vc::Shared & s, const Weights & weights) {
    CHECK(ml.tensors().size() == 1632);
    CHECK(s.p.llm_layers == 56);
    CHECK(s.p.llm_pattern == "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-");
    CHECK(s.p.llm_embd == 4480 && s.p.llm_vocab == 131072 && s.p.mamba_heads == 128 && s.p.mamba_inner == 10240);
    CHECK(s.p.mamba_conv == 4 && s.p.mamba_xbc == 12288 && s.p.llm_ff == 15680 && s.p.attn_q == 5120 && s.p.attn_kv == 1024);
    CHECK(s.p.enc.left_context == 70 && s.p.enc.right_context == 0 && s.p.enc.chunk_mel() == 17 && s.p.enc.first_chunk_mel() == 1);
    CHECK(s.p.enc.chunk_frames() * s.p.mel.hop_length == 1280 && s.p.codec_samples_per_token == 1764);
    CHECK(s.p.pad_id == 12 && s.p.bos_id == 1 && s.p.eos_id == 2);
    CHECK(s.p.text_weight == 1.0f && s.p.audio_weight == 1.0f && s.p.func_weight == 2.0f);
    CHECK(s.p.call_start_id == 20 && s.p.call_end_id == 21 && s.p.response_end_id == 22);
    CHECK(s.rnnt_vocab.size() == 1024 && s.p.rnnt.blank_id == 1024 && s.p.rnnt.vocab_size == 1025);
    CHECK(s.silence_codes.size() == 31 && s.control_codes == (std::vector<int64_t>{1026, 1025, 1024}));
    CHECK(s.special_flags.size() == 131072 && s.is_continuation.size() == 131073);
    CHECK(s.p.voice == "Aria" && s.p.voice_positions == 37);
    CHECK(s.tokenizer && s.tokenizer->vocab_size() == 131072);
    CHECK(s.llm.layers.size() == 56 && s.tts.layers.size() == 28 && s.codec.codebooks.size() == 31);
    // 41.3 GiB in the file, 23.7 with the LLM's matrices in BF16; the codec's encoder (0.4 GiB) is not loaded
    const bool bf16 = s.llm.embed->type == GGML_TYPE_BF16;
    CHECK(bf16 ? weights.bytes() > 22ull << 30 && weights.bytes() < 24ull << 30 : weights.bytes() > 40ull << 30);
    std::printf("loaded %zu tensors, %.1f GiB on %s, the LLM's matrices %s\n", weights.count(), double(weights.bytes()) / double(1ull << 30),
                ggml_backend_dev_name(weights.device()), ggml_type_name(s.llm.embed->type));

    // The file holds this part of the model as bfloat16 values written as F32: the stored
    // filterbank and window are the ones the engine computes, rounded to 8 bits of mantissa
    // (2.8e-3 and 1.9e-3 of the peak away). The model was trained on the rounded ones.
    const auto fb = layers::mel_filter_bank(257, 128, 0.0, 8000.0, 16000.0, layers::MelNorm::Slaney, layers::MelScale::Slaney);
    std::vector<float> hann(400);
    const double pi = std::acos(-1.0);
    for (size_t i = 0; i < hann.size(); ++i) hann[i] = float(0.5 - 0.5 * std::cos(2.0 * pi * double(i) / 399.0)); // symmetric
    CHECK(s.mel_window.size() == hann.size());
    std::printf("stored mel filterbank against the computed one: relative difference %.1e, %zu values differ once it is rounded\n",
                rel_diff(s.mel_fb, fb), differing(s.mel_fb, as_bf16(fb)));
    std::printf("stored window against a symmetric Hann: relative difference %.1e, %zu values differ once it is rounded\n",
                rel_diff(s.mel_window, hann), differing(s.mel_window, as_bf16(hann)));
    CHECK(rel_diff(s.mel_fb, fb) > 1e-3 && rel_diff(s.mel_fb, fb) < 4e-3);
    CHECK(differing(s.mel_fb, as_bf16(fb)) == 0);
    CHECK(differing(s.mel_window, as_bf16(hann)) == 0);
}

// The checkpoint does not hold the LLM's tokenizer: without the file, or with another
// model's, loading says so before it reads 41 GiB.
static void test_tokenizer_refusals(const std::string & dir, const fs::path & scratch) {
    const fs::path links = scratch / "voicechat_links";
    fs::remove_all(links);
    fs::create_directories(links);
    for (const auto & entry : fs::directory_iterator(dir)) {
        const fs::path name = entry.path().filename();
        if (name == "config.json" || name.extension() == ".safetensors") fs::create_symlink(fs::absolute(entry.path()), links / name);
    }

    const std::string missing = load_error(links.string());
    std::printf("without tokenizer.json: %s\n", missing.c_str());
    CHECK(missing.find("missing tokenizer.json") != std::string::npos);
    CHECK(missing.find("NVIDIA-Nemotron-Nano-9B-v2") != std::string::npos);

    tokenizer_fixture::write_tokenizer(links / "tokenizer.json");
    const std::string wrong = load_error(links.string());
    std::printf("with another tokenizer: %s\n", wrong.c_str());
    CHECK(wrong.find("269") != std::string::npos && wrong.find("131072") != std::string::npos);
    fs::remove_all(links);
}

// A GPU rounds what it multiplies in other ways than the CPU (AGENTS.md, "Pitfalls"): its bounds are its own.
static bool on_gpu(const vc::Shared & s) { return ggml_backend_dev_type(s.device) == GGML_BACKEND_DEVICE_TYPE_GPU; }
// A checkpoint of tools/convert/voicechat_to_bf16.py --parts all: its bounds are its own on any device.
static bool bf16_caches(const vc::Shared & s) { return s.p.kv_cache_type == GGML_TYPE_BF16; }
static bool tts_rounded(const vc::Shared & s) { return bf16_caches(s) || s.tts.layers[0].q->type == GGML_TYPE_BF16; }
static const TtsTolerance & tts_tolerance(const vc::Shared & s) { return tts_rounded(s) ? kTtsBf16 : on_gpu(s) ? kTtsGpu : kTts; }
// Whether a code may differ from the reference's where its two nearest rows are `margin` apart.
// With the backbone rounded, the mixture's logits are far enough from the reference's to change
// which component a frame takes now and then, and with it every code of the frame: no margin
// says where, and the test bounds how many frames have one (kCodeFramesBf16).
static bool code_may_differ(const vc::Shared & s, float margin) { return tts_rounded(s) || margin < kCodeMargin; }

// The user's audio -> mel frames, with the window the checkpoint stores.
static void test_features_parity(const vc::Shared & s, const fs::path & dumps) {
    const vc::Params & p = s.p;
    const DumpCase c(dumps / "turn_taking_10s"); // every whole case has the same audio
    const std::vector<float> wav  = read_wav_mono(c.wav, p.mel.sample_rate);
    const std::vector<float> want = c.f32("mel");
    CHECK(c.shape("mel") == (std::vector<int64_t>{int64_t(wav.size() / p.mel.hop_length) + 1, p.mel.n_mels}));

    auto frames = [&](const std::vector<float> * window) {
        const layers::NemoFeatures mel(vc::kName, p.mel, s.mel_fb, window);
        std::vector<float> out;
        CHECK(size_t(mel.compute(wav.data(), wav.size(), /*pad_left =*/ true, out)) * p.mel.n_mels == want.size());
        return out;
    };
    // The reference zeroes the frames past the signal's length, and the one before them reads
    // padding a live stream never has: the frames before those are compared.
    const size_t n = want.size() / p.mel.n_mels - 2;
    const double stored   = rel_diff(rows(frames(&s.mel_window), p.mel.n_mels, 0, n), rows(want, p.mel.n_mels, 0, n));
    const double computed = rel_diff(rows(frames(nullptr), p.mel.n_mels, 0, n), rows(want, p.mel.n_mels, 0, n));
    std::printf("mel, %zu frames against the reference: %.1e with the stored window, %.1e with a computed Hann\n", n, stored, computed);
    CHECK(stored < kMelTolerance);
    CHECK(computed > 10 * stored);
}

// Mel frames -> an encoder frame every 80 ms, a chunk a call as a live stream gives them:
// against the reference's own streaming steps on the same mel frames (case encoder_stream).
// Its pass over a whole signal, which gave the other cases their `enc`, pads the signal's
// start in another way: the two differ by 3.4e-2 in the reference itself.
static void test_encoder_parity(const vc::Shared & s, const fs::path & dumps) {
    const vc::Params & p = s.p;
    const DumpCase c(dumps / "turn_taking_10s"), live(dumps / "encoder_stream");
    CHECK(live.from_case == "turn_taking_10s");
    const std::vector<float> mel   = c.f32("mel");
    const std::vector<float> want  = live.f32("enc_stream");
    const std::vector<float> whole = c.f32("enc");
    CHECK(whole.size() == want.size());
    const size_t n_mels = p.enc.n_mels, d = p.enc.n_embd, step = size_t(p.enc.chunk_frames()) * n_mels;
    const size_t n_chunks = want.size() / d;
    CHECK(p.enc.chunk_enc() == 1 && mel.size() == (size_t(p.enc.first_chunk_mel()) + (n_chunks - 1) * size_t(p.enc.chunk_frames())) * n_mels);

    // a stream as the encoder reads it: first_pad() zero frames, then its mel frames
    auto stream = [&](const std::vector<float> & frames) {
        std::vector<float> out(size_t(p.enc.first_pad()) * n_mels, 0.0f);
        out.insert(out.end(), frames.begin(), frames.end());
        return out;
    };
    std::vector<float> reversed;
    for (size_t f = mel.size() / n_mels; f-- > 0;) reversed.insert(reversed.end(), mel.begin() + std::ptrdiff_t(f * n_mels), mel.begin() + std::ptrdiff_t((f + 1) * n_mels));
    const std::vector<float> user = stream(mel), other = stream(reversed);

    GraphRunner gr(s.device);
    layers::FastConformer encoder(vc::kName, p.enc, s.enc, layers::FastConformerHead{}, gr, 2, 2);
    CHECK(size_t(encoder.out_dim()) == d);
    auto item = [&](int slot, const std::vector<float> & frames, size_t chunk) {
        return layers::FastConformerInput{slot, frames.data() + chunk * step, int(std::min(chunk, size_t(p.enc.left_context))), -1, chunk == 0};
    };

    std::vector<float> alone, out;
    encoder.reset_slot(0);
    for (size_t chunk = 0; chunk < n_chunks; ++chunk) {
        encoder.forward({item(0, user, chunk)}, out);
        CHECK(out.size() == d);
        alone.insert(alone.end(), out.begin(), out.end());
    }
    // The whole-signal pass's last two frames read the zero padding at the end of its signal.
    const size_t n = n_chunks - 2;
    const double steps  = rel_diff(alone, want);
    const double passed = rel_diff(rows(alone, d, 0, n), rows(whole, d, 0, n));
    std::printf("encoder, %zu frames against the reference's streaming steps: %.1e; %zu against its whole-signal pass: %.1e\n",
                n_chunks, steps, n, passed);
    CHECK(steps < (on_gpu(s) ? kEncoderToleranceGpu : kEncoderTolerance));
    CHECK(passed < kEncoderWholeSignal);

    // the same stream beside another one, in the same calls
    std::vector<float> beside;
    encoder.reset_slot(0);
    encoder.reset_slot(1);
    for (size_t chunk = 0; chunk < n_chunks; ++chunk) {
        encoder.forward({item(0, other, chunk), item(1, user, chunk)}, out);
        CHECK(out.size() == 2 * d);
        beside.insert(beside.end(), out.begin() + std::ptrdiff_t(d), out.end());
    }
    const double mixed = rel_diff(beside, alone);
    std::printf("encoder, the stream beside another one against alone: %.1e\n", mixed);
    CHECK(mixed < (on_gpu(s) ? kEncoderBatchedGpu : 1e-5));
}

// The position `pos` of a dumped conversation, with the tokens the reference had before it.
static vc::LlmInput dumped_input(const vc::Params & p, const DumpCase & c, const std::vector<int64_t> & text, const std::vector<int64_t> & func,
                                 const std::vector<int64_t> & prompt, const std::vector<float> & enc, size_t pos, int slot) {
    vc::LlmInput in;
    in.slot      = slot;
    in.text_prev = pos == 0 ? p.pad_id : int32_t(text[pos - 1]);
    in.func_prev = pos == 0 ? p.pad_id : int32_t(func[pos - 1]);
    if (int64_t(pos) == c.forced_bos()) in.text_prev = p.bos_id;
    if (pos < prompt.size()) in.prompt = int32_t(prompt[pos]);
    else                     in.enc = enc.data() + (pos - prompt.size()) * p.enc.n_embd;
    return in;
}

// The two largest of n floats, the first of equal ones first.
static void top2(const float * v, size_t n, float values[2], int64_t ids[2]) {
    ids[0] = ids[1] = -1;
    for (size_t i = 0; i < n; ++i) {
        if (ids[0] < 0 || v[i] > values[0]) {
            values[1] = values[0];
            ids[1]    = ids[0];
            values[0] = v[i];
            ids[0]    = int64_t(i);
        } else if (ids[1] < 0 || v[i] > values[1]) {
            values[1] = v[i];
            ids[1]    = int64_t(i);
        }
    }
}

// What the LLM gave a dumped conversation alone in its calls, fed the reference's tokens.
struct LlmRun {
    std::string          name;
    std::vector<int32_t> text, func;
    std::vector<float>   out; // after the final norm, a position after the other
};

// The LLM, a position a step, each fed what the reference had at that position: its projection of
// the frame, the input and the output of its blocks, both heads' logits and its tokens.
static LlmRun test_llm_parity(const vc::Shared & s, const fs::path & dumps, const std::string & name) {
    const vc::Params & p = s.p;
    const DumpCase c(dumps / name);
    const size_t d = p.llm_embd, n_enc = p.enc.n_embd, vocab = p.llm_vocab;
    const size_t positions = size_t(c.positions), prompt_len = size_t(c.prompt_len);
    const std::vector<int64_t> text = c.i64("text_tokens"), func = c.i64("func_tokens");
    const std::vector<int64_t> prompt = prompt_len ? c.i64("prompt_tokens") : std::vector<int64_t>();
    const std::vector<float>   enc = c.f32("enc"), audio_emb = c.f32("audio_emb");
    CHECK(text.size() == positions && func.size() == positions && prompt.size() == prompt_len);
    CHECK(enc.size() == (positions - prompt_len) * n_enc && audio_emb.size() == (positions - prompt_len) * d);

    // taps: the projected frame, the input of block 0, the blocks the dump has, the final norm
    const std::vector<int> blocks = {-2, -1, 0, 1, 7, 15, 55, int(p.llm_layers)};
    std::vector<std::vector<float>> want;
    for (const int b : blocks) {
        want.push_back(b == -2 ? audio_emb : c.f32(b == -1 ? "llm_in" : b == int(p.llm_layers) ? "llm_out" : "llm_hidden_" + std::to_string(b)));
        CHECK(b == -2 || want.back().size() == positions * d);
    }
    const char * heads[2] = {"text", "func"};
    std::vector<float>   top_values[2];
    std::vector<int64_t> top_ids[2];
    for (int h = 0; h < 2; ++h) {
        top_values[h] = c.f32(std::string(heads[h]) + "_logits_top2_values");
        top_ids[h]    = c.i64(std::string(heads[h]) + "_logits_top2_ids");
        CHECK(top_values[h].size() == 2 * positions && top_ids[h].size() == 2 * positions);
    }

    GraphRunner gr(s.device);
    vc::VoiceChatLlm llm(p, s.llm, s.proj_w, s.proj_b, gr, 1, int(positions));
    llm.set_taps(blocks, true);
    llm.reset_slot(0);
    std::vector<Worst> worst(blocks.size());
    Worst logits[2];
    size_t near_ties = 0, wrong = 0, second_ids = 0;
    LlmRun run;
    run.name = name;
    for (size_t pos = 0; pos < positions; ++pos) {
        std::vector<vc::LlmOutput> out;
        llm.step({dumped_input(p, c, text, func, prompt, enc, pos, 0)}, out);
        CHECK(out.size() == 1 && llm.text_logits().size() == vocab && llm.func_logits().size() == vocab);

        for (size_t t = 0; t < blocks.size(); ++t) {
            CHECK(llm.tap(t).size() == d);
            if (blocks[t] == -2) {
                if (pos >= prompt_len) worst[t].add(llm.tap(t).data(), want[t].data() + (pos - prompt_len) * d, d);
            } else {
                worst[t].add(llm.tap(t).data(), want[t].data() + pos * d, d);
            }
        }
        run.text.push_back(out[0].text);
        run.func.push_back(out[0].func);
        run.out.insert(run.out.end(), llm.tap(blocks.size() - 1).begin(), llm.tap(blocks.size() - 1).end());
        const int32_t got[2]  = {out[0].text, out[0].func};
        const int64_t told[2] = {text[pos], func[pos]};
        for (int h = 0; h < 2; ++h) {
            float   values[2];
            int64_t ids[2];
            top2(h == 0 ? llm.text_logits().data() : llm.func_logits().data(), vocab, values, ids);
            CHECK(ids[0] == got[h]);
            const float * ref = top_values[h].data() + 2 * pos;
            logits[h].add(values, ref, 2);
            second_ids += ids[1] != top_ids[h][2 * pos + 1];
            // a token may differ only where the reference's own two best are a near tie
            if (pos >= prompt_len && got[h] != told[h]) {
                std::printf("llm, %s: %s token %d at position %zu, the reference's %lld led by %.1e\n", name.c_str(), heads[h], int(got[h]),
                            pos, static_cast<long long>(told[h]), double(ref[0] - ref[1]));
                ++(double(ref[0] - ref[1]) < 1e-3 ? near_ties : wrong);
            }
        }
    }
    std::printf("llm, %s, %zu positions against the reference: projection %.1e, input %.1e, blocks 0: %.1e, 1: %.1e, 7: %.1e, 15: %.1e, 55: %.1e, "
                "output %.1e, logits %.1e (text) %.1e (tool); %zu tokens differ at near ties, %zu second-best ids differ\n",
                name.c_str(), positions, worst[0].rel(), worst[1].rel(), worst[2].rel(), worst[3].rel(), worst[4].rel(), worst[5].rel(),
                worst[6].rel(), worst[7].rel(), logits[0].rel(), logits[1].rel(), near_ties, second_ids);
    CHECK(wrong == 0);
    CHECK(worst[0].rel() < kLlmProjection && worst[1].rel() < kLlmInput);
    const bool   rounded = !on_gpu(s) && s.llm.embed->type == GGML_TYPE_BF16;
    const bool   cached = on_gpu(s) && bf16_caches(s);
    const double hidden = rounded ? kLlmHiddenBf16Cpu : cached ? kLlmHiddenBf16CacheGpu : kLlmHidden;
    const double logit  = rounded ? kLlmLogitsBf16Cpu : cached ? kLlmLogitsBf16CacheGpu : kLlmLogits;
    for (size_t t = 2; t < blocks.size(); ++t) CHECK(worst[t].rel() < hidden);
    CHECK(logits[0].rel() < logit && logits[1].rel() < logit);
    return run;
}

// The user's words: the encoder's frames a position a call give the tokens the reference's
// decoder gave at that position.
static void test_transcript_parity(const vc::Shared & s, const fs::path & dumps, const std::string & name) {
    const vc::Params & p = s.p;
    const DumpCase c(dumps / name);
    const size_t positions = size_t(c.positions), prompt_len = size_t(c.prompt_len), n_enc = p.enc.n_embd;
    const std::vector<float>   enc = c.f32("rnnt_enc");
    const std::vector<int64_t> lens = c.i64("rnnt_tokens_lens"), want = c.i64("rnnt_tokens");
    CHECK(enc.size() == positions * n_enc && lens.size() == positions);
    // The reference decodes no frame at a prompt position and the engine is not called there:
    // the same only while those positions add nothing.
    for (size_t pos = 0; pos < prompt_len; ++pos) CHECK(lens[pos] == 0);

    GraphRunner gr(s.device);
    vc::VoiceChatTranscript transcript(p, s.rnnt, s.rnnt_vocab, gr, 1);
    transcript.reset_slot(0);
    std::vector<int64_t> got;
    std::string text;
    size_t wrong_counts = 0, calls_with_tokens = 0;
    for (size_t pos = prompt_len; pos < positions; ++pos) {
        const auto added = transcript.step({{0, enc.data() + pos * n_enc}});
        CHECK(added.size() == 1);
        wrong_counts += int64_t(added[0].size()) != lens[pos];
        calls_with_tokens += !added[0].empty();
        got.insert(got.end(), added[0].begin(), added[0].end());
        text += transcript.text(0, added[0]);
    }
    std::printf("transcript, %s: %zu tokens in %zu of %zu calls, \"%s\"\n", name.c_str(), got.size(), calls_with_tokens,
                positions - prompt_len, text.c_str());
    CHECK(got == want && wrong_counts == 0);
    CHECK(text == c.rnnt_text);
}

// The LLM on its own: the prompt prefilled in slices, then every frame stepped with the tokens
// the LLM itself gave the frame before. It takes the turns the reference took.
static void test_llm_free_running(const vc::Shared & s, const fs::path & dumps, const std::string & name, const std::vector<size_t> & turns) {
    const vc::Params & p = s.p;
    const DumpCase c(dumps / name);
    const size_t positions = size_t(c.positions), prompt_len = size_t(c.prompt_len), slice = 16;
    const std::vector<int64_t> text = c.i64("text_tokens"), func = c.i64("func_tokens");
    const std::vector<float>   enc = c.f32("enc");
    const char * heads[2] = {"text", "func"};
    std::vector<float> top_values[2];
    for (int h = 0; h < 2; ++h) top_values[h] = c.f32(std::string(heads[h]) + "_logits_top2_values");

    GraphRunner gr(s.device);
    vc::VoiceChatLlm llm(p, s.llm, s.proj_w, s.proj_b, gr, 1, int(positions));
    llm.reset_slot(0);
    if (prompt_len) {
        const std::vector<int64_t> recorded = c.i64("prompt_tokens");
        const std::vector<int32_t> prompt(recorded.begin(), recorded.end());
        for (size_t at = 0; at < prompt_len; at += slice) llm.prefill(0, prompt.data() + at, int(std::min(slice, prompt_len - at)));
    }
    CHECK(llm.positions(0) == int(prompt_len));
    std::vector<int32_t> own_text(prompt_len, p.pad_id), own_func(prompt_len, p.pad_id);
    size_t near_ties = 0, wrong = 0;
    for (size_t pos = prompt_len; pos < positions; ++pos) {
        vc::LlmInput in;
        in.enc       = enc.data() + (pos - prompt_len) * p.enc.n_embd;
        in.text_prev = pos == 0 ? p.pad_id : own_text[pos - 1];
        in.func_prev = pos == 0 ? p.pad_id : own_func[pos - 1];
        if (int64_t(pos) == c.forced_bos()) in.text_prev = p.bos_id;
        std::vector<vc::LlmOutput> out;
        llm.step({in}, out);
        own_text.push_back(out[0].text);
        own_func.push_back(out[0].func);
        const int32_t got[2]  = {out[0].text, out[0].func};
        const int64_t told[2] = {text[pos], func[pos]};
        for (int h = 0; h < 2; ++h) {
            if (got[h] == told[h]) continue;
            const float * ref = top_values[h].data() + 2 * pos;
            std::printf("llm on its own, %s: %s token %d at position %zu, the reference's %lld led by %.1e\n", name.c_str(), heads[h],
                        int(got[h]), pos, static_cast<long long>(told[h]), double(ref[0] - ref[1]));
            ++(double(ref[0] - ref[1]) < 1e-3 ? near_ties : wrong);
        }
    }
    std::vector<size_t> starts;
    for (size_t pos = 0; pos < positions; ++pos) {
        if (own_text[pos] == p.bos_id) starts.push_back(pos);
    }
    std::printf("llm on its own, %s: %zu prompt positions in slices of %zu, %zu frames, %zu tokens differ at near ties, the agent starts at",
                name.c_str(), prompt_len, slice, positions - prompt_len, near_ties);
    for (const size_t pos : starts) std::printf(" %zu", pos);
    std::printf("\n");
    CHECK(wrong == 0);
    CHECK(starts == turns);
}

// Eight conversations in the LLM's calls, each from a later call on than the one before and
// in a slot of its own: each gets the tokens it gets alone, and its output within what the
// device's products of several columns cost.
static void test_llm_batched(const vc::Shared & s, const fs::path & dumps, const std::vector<LlmRun> & alone) {
    const vc::Params & p = s.p;
    const size_t d = p.llm_embd, n = 8, apart = 3;
    struct Case {
        DumpCase             c;
        std::vector<int64_t> text, func, prompt;
        std::vector<float>   enc;
    };
    std::vector<Case> cases;
    size_t longest = 0;
    for (const LlmRun & run : alone) {
        Case x{DumpCase(dumps / run.name), {}, {}, {}, {}};
        x.text = x.c.i64("text_tokens");
        x.func = x.c.i64("func_tokens");
        if (x.c.prompt_len) x.prompt = x.c.i64("prompt_tokens");
        x.enc = x.c.f32("enc");
        CHECK(run.text.size() == size_t(x.c.positions) && run.out.size() == run.text.size() * d);
        longest = std::max(longest, run.text.size());
        cases.push_back(std::move(x));
    }

    GraphRunner gr(s.device);
    vc::VoiceChatLlm llm(p, s.llm, s.proj_w, s.proj_b, gr, int(n), int(longest));
    llm.set_taps({int(p.llm_layers)}, false);
    for (size_t i = 0; i < n; ++i) llm.reset_slot(int(i));
    Worst  worst;
    size_t tokens = 0, positions = 0, largest = 0, full_calls = 0;
    for (size_t call = 0;; ++call) {
        std::vector<vc::LlmInput> items;
        std::vector<size_t> who, at;
        for (size_t i = 0; i < n; ++i) { // conversation i: case i % cases, slot 3 i + 1 (mod 8), from call 3 i on
            const Case & x = cases[i % cases.size()];
            if (call < i * apart || call - i * apart >= size_t(x.c.positions)) continue;
            items.push_back(dumped_input(p, x.c, x.text, x.func, x.prompt, x.enc, call - i * apart, int((3 * i + 1) % n)));
            who.push_back(i);
            at.push_back(call - i * apart);
        }
        if (items.empty()) break;
        largest = std::max(largest, items.size());
        full_calls += items.size() == n;
        std::vector<vc::LlmOutput> out;
        llm.step(items, out);
        for (size_t k = 0; k < who.size(); ++k) {
            const LlmRun & run = alone[who[k] % cases.size()];
            worst.add(llm.tap(0).data() + k * d, run.out.data() + at[k] * d, d);
            const bool differ[2] = {out[k].text != run.text[at[k]], out[k].func != run.func[at[k]]};
            for (int h = 0; h < 2; ++h) {
                if (!differ[h]) continue;
                std::printf("llm, conversation %zu of %zu (%s) at position %zu: %s token %d, alone %d\n", who[k], n, run.name.c_str(), at[k],
                            h == 0 ? "text" : "tool", int(h == 0 ? out[k].text : out[k].func), int(h == 0 ? run.text[at[k]] : run.func[at[k]]));
                ++tokens;
            }
            ++positions;
        }
    }
    std::printf("llm, %zu conversations in shared calls (%zu calls of all %zu) against each alone: output %.1e, %zu of %zu tokens differ\n", n,
                full_calls, largest, worst.rel(), tokens, 2 * positions);
    CHECK(largest == n && full_calls > 50 && worst.peak > 1e-3);
    const bool bf16 = s.llm.embed->type == GGML_TYPE_BF16;
    CHECK(worst.rel() < (bf16 ? kLlmBatchedBf16 : on_gpu(s) ? kLlmBatchedGpu : kLlmBatched));
    CHECK(tokens == 0);
}

// The speech generator's embedding of every text token, against the reference's.
static void test_subword_table(const vc::VoiceChatTts & tts, const vc::Shared & s, const fs::path & dumps) {
    const DumpCase c(dumps / "subword_table");
    const size_t d = s.p.tts_embd, n = size_t(s.p.llm_vocab) + 1;
    CHECK(c.shape("subword_table") == (std::vector<int64_t>{int64_t(n), int64_t(d)}));
    const std::vector<float>   want = c.f32("subword_table");
    const std::vector<float> & got  = tts.subword_table();
    CHECK(got.size() == want.size());
    Worst  worst;
    size_t token = 0;
    for (size_t id = 0; id < n; ++id) {
        const double before = worst.diff;
        worst.add(got.data() + id * d, want.data() + id * d, d);
        if (worst.diff > before) token = id;
    }
    std::printf("subword table: %zu rows, %.1e of the largest value apart (most at token %zu)\n", n, worst.rel(), token);
    CHECK(worst.rel() < tts_tolerance(s).table);
}

// The codec's decoder by its definition, over the whole signal in doubles: every convolution
// padded with zeros on its left, the frames overlapped and added, and each sample divided by
// the squared windows that cover it.
static std::vector<float> codec_definition(const voicechat_fixture::TinyCodec & m, const std::vector<std::vector<int32_t>> & frames) {
    const vc::Params & p = m.p;
    const double pi = 3.14159265358979323846;
    size_t T = frames.size(), in = p.latent;
    std::vector<double> x(in * T, 0.0); // [t][channel]
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < p.n_codebooks; ++c) {
            const std::vector<float> rows = host(m.w.codebooks[c].mus);
            for (size_t i = 0; i < in; ++i) x[t * in + i] += rows[size_t(frames[t][c]) * in + i];
        }
    }
    for (size_t stage = 0; stage < 3; ++stage) {
        const vc::CodecStage & S = m.w.stages[stage];
        const size_t r = p.codec_rates[2 - stage], c = size_t(p.codec_hidden) * p.codec_mult[2 - stage], K = p.codec_kernel;
        const std::vector<float> up = host(S.up); // [input][output][step]
        std::vector<double> y(c * T * r, 0.0);
        for (size_t t = 0; t < T; ++t) {
            for (size_t i = 0; i < in; ++i) {
                for (size_t o = 0; o < c; ++o) {
                    for (size_t j = 0; j < r; ++j) y[(t * r + j) * c + o] += x[t * in + i] * up[j + r * (o + c * i)];
                }
            }
        }
        x  = y;
        T *= r;
        in = c;
        for (const vc::CodecBlock & B : S.blocks) {
            const std::vector<float> dw_w = host(B.dw_w), dw_b = host(B.dw_b), norm_w = host(B.norm_w), norm_b = host(B.norm_b);
            const std::vector<float> pw1_w = host(B.pw1_w), pw1_b = host(B.pw1_b), pw2_w = host(B.pw2_w), pw2_b = host(B.pw2_b);
            std::vector<double> next = x;
            for (size_t t = 0; t < T; ++t) {
                std::vector<double> v(c);
                double mean = 0;
                for (size_t o = 0; o < c; ++o) {
                    v[o] = dw_b[o];
                    for (size_t k = 0; k < K; ++k) {
                        if (t + k >= K - 1) v[o] += double(dw_w[k + K * o]) * x[(t + k - (K - 1)) * c + o];
                    }
                    mean += v[o] / double(c);
                }
                double var = 0;
                for (size_t o = 0; o < c; ++o) var += (v[o] - mean) * (v[o] - mean) / double(c);
                for (size_t o = 0; o < c; ++o) v[o] = (v[o] - mean) / std::sqrt(var + 1e-6) * norm_w[o] + norm_b[o];
                std::vector<double> h(4 * c);
                for (size_t q = 0; q < 4 * c; ++q) {
                    h[q] = pw1_b[q];
                    for (size_t o = 0; o < c; ++o) h[q] += double(pw1_w[o + c * q]) * v[o];
                    h[q] = 0.5 * h[q] * (1.0 + std::erf(h[q] / std::sqrt(2.0)));
                }
                for (size_t o = 0; o < c; ++o) {
                    double z = pw2_b[o];
                    for (size_t q = 0; q < 4 * c; ++q) z += double(pw2_w[q + 4 * c * o]) * h[q];
                    next[t * c + o] += z;
                }
            }
            x = next;
        }
    }
    // magnitudes and phases -> a frame of n_fft samples each
    const size_t N = p.codec_n_fft, bins = N / 2 + 1, hop = p.codec_hop, pad = (N - hop) / 2;
    const std::vector<float> out_w = host(m.w.out);
    std::vector<double> window(N), sum((T - 1) * hop + N, 0.0), squares(sum.size(), 0.0);
    for (size_t n = 0; n < N; ++n) window[n] = 0.5 - 0.5 * std::cos(2.0 * pi * double(n) / double(N));
    for (size_t t = 0; t < T; ++t) {
        std::vector<double> real(bins), imag(bins, 0.0);
        for (size_t k = 0; k < bins; ++k) {
            double mag = 0, phase = 0;
            for (size_t o = 0; o < in; ++o) {
                mag   += double(out_w[o + in * k]) * x[t * in + o];
                phase += double(out_w[o + in * (bins + k)]) * x[t * in + o];
            }
            mag     = 100.0 * std::exp(-std::log1p(std::exp(std::log(100.0) - mag)));
            real[k] = mag * std::cos(phase);
            if (k > 0 && k + 1 < bins) imag[k] = mag * std::sin(phase);
        }
        for (size_t n = 0; n < N; ++n) {
            double v = real[0] + (n % 2 ? -real[bins - 1] : real[bins - 1]);
            for (size_t k = 1; k + 1 < bins; ++k) {
                const double angle = 2.0 * pi * double(k * n) / double(N);
                v += 2.0 * (real[k] * std::cos(angle) - imag[k] * std::sin(angle));
            }
            v = std::max(-window[n], std::min(window[n], v / double(N)));
            sum[t * hop + n]     += v * window[n];
            squares[t * hop + n] += window[n] * window[n];
        }
    }
    std::vector<float> wav(T * hop);
    for (size_t i = 0; i < wav.size(); ++i) wav[i] = float(sum[i + pad] / squares[i + pad]);
    return wav;
}

// Conversations share the codec's calls and its slots.
static void test_codec_slots() {
    const ggml_backend_dev_t cpu = find_device("CPU");
    voicechat_fixture::RandomWeights rw(cpu, 61);
    const voicechat_fixture::TinyCodec m = voicechat_fixture::tiny_codec(rw);
    rw.allocate();
    const vc::Params & p = m.p;
    const size_t per = p.codec_samples_per_token;
    GraphRunner gr(cpu);
    vc::VoiceChatCodec codec(p, m.w, m.silence_codes, m.control_codes, gr, 3);

    using Frames = std::vector<std::vector<int32_t>>;
    const Frames a = {{0, 1}, {3, 2}, {1, 1}, {2, 0}, {3, 3}, {0, 2}, {1, 3}}, b = {{2, 2}, {1, 0}, {3, 1}, {0, 3}, {2, 1}};
    auto alone = [&](int slot, const Frames & frames) {
        codec.reset_slot(slot);
        std::vector<float> wav;
        for (const auto & frame : frames) codec.decode({{slot, frame.data()}}, wav);
        return wav;
    };
    const std::vector<float> a_alone = alone(0, a), b_alone = alone(0, b);
    CHECK(a_alone.size() == a.size() * per && b_alone.size() == b.size() * per); // a frame's samples a call, appended

    // The stream is the decode of the whole signal, late by what the overlapping frames of the
    // spectrum need: equal from the first sample all of whose frames the whole signal has.
    {
        const std::vector<float> whole = codec_definition(m, a);
        const size_t delay = size_t(codec.delay_samples()), first = p.codec_n_fft - p.codec_hop - (p.codec_n_fft - p.codec_hop) / 2;
        CHECK(delay == 2 && whole.size() == a_alone.size());
        Worst late, on_time;
        late.add(a_alone.data() + delay + first, whole.data() + first, whole.size() - delay - first);
        on_time.add(a_alone.data() + first, whole.data() + first, whole.size() - first);
        std::printf("tiny codec, %zu frames a call against its definition over the whole signal: %.1e of the peak %zu samples late, %.1e on time\n",
                    a.size(), late.rel(), delay, on_time.rel());
        CHECK(late.rel() < 1e-5 && on_time.rel() > 1e-2);
    }

    // b from the first call in slot 0, a from the third in slot 2: each is what it is alone
    {
        codec.reset_slot(0);
        codec.reset_slot(2);
        std::vector<float> a_shared, b_shared, wav;
        for (size_t call = 0; call < a.size() + 2; ++call) {
            std::vector<vc::CodecInput> items;
            if (call < b.size()) items.push_back({0, b[call].data()});
            if (call >= 2) items.push_back({2, a[call - 2].data()});
            wav.clear();
            codec.decode(items, wav);
            CHECK(wav.size() == items.size() * per);
            size_t at = 0;
            if (call < b.size()) b_shared.insert(b_shared.end(), wav.begin(), wav.begin() + std::ptrdiff_t(per)), at = per;
            if (call >= 2) a_shared.insert(a_shared.end(), wav.begin() + std::ptrdiff_t(at), wav.begin() + std::ptrdiff_t(at + per));
        }
        CHECK(rel_diff(a_shared, a_alone) < 1e-6 && rel_diff(b_shared, b_alone) < 1e-6);
        CHECK(rel_diff(std::vector<float>(a_alone.begin(), a_alone.begin() + std::ptrdiff_t(b_alone.size())), b_alone) > 1e-2);
    }

    // a slot used again: nothing of the conversation before, and without the reset it goes on
    CHECK(alone(1, b) == b_alone);
    CHECK(alone(1, a) == a_alone);
    {
        std::vector<float> on;
        for (const auto & frame : a) codec.decode({{1, frame.data()}}, on);
        CHECK(on != a_alone);
    }

    // a control code is the codebook's silence code
    {
        const std::vector<int32_t> control = {4, 6}, silence = {1, 3}, half = {5, 2}, half_silence = {1, 2};
        CHECK(alone(0, {control}) == alone(1, {silence}));
        CHECK(alone(0, {half}) == alone(1, {half_silence}));
        CHECK(alone(0, {control}) != alone(1, {half}));
    }

    // ids from outside, and a refused call writes nothing
    {
        std::vector<float> wav;
        const std::vector<int32_t> past = {0, 7}, negative = {-1, 0};
        codec.reset_slot(1);
        for (size_t f = 0; f < 3; ++f) codec.decode({{1, a[f].data()}}, wav);
        const size_t before = wav.size();
        CHECK(contains(logic_error_of([&] { codec.decode({{1, a[3].data()}, {2, past.data()}}, wav); }), "7"));
        CHECK(contains(logic_error_of([&] { codec.decode({{1, a[3].data()}, {2, negative.data()}}, wav); }), "-1"));
        CHECK(contains(logic_error_of([&] { codec.decode({{1, a[3].data()}, {3, a[3].data()}}, wav); }), "slot 3"));
        CHECK(contains(logic_error_of([&] { codec.decode({{1, a[3].data()}, {-1, a[3].data()}}, wav); }), "slot -1"));
        CHECK(contains(logic_error_of([&] { codec.decode({{1, a[3].data()}, {1, a[4].data()}}, wav); }), "slot 1"));
        CHECK(!logic_error_of([&] { codec.decode({{1, a[3].data()}, {2, nullptr}}, wav); }).empty());
        CHECK(!logic_error_of([&] { codec.decode({}, wav); }).empty());
        CHECK(!logic_error_of([&] { codec.decode({{0, a[0].data()}, {1, a[3].data()}, {2, a[0].data()}, {0, a[0].data()}}, wav); }).empty());
        CHECK(contains(logic_error_of([&] { codec.reset_slot(3); }), "slot 3"));
        CHECK(wav.size() == before);
        for (size_t f = 3; f < a.size(); ++f) codec.decode({{1, a[f].data()}}, wav);
        CHECK(wav == a_alone);
    }

    // a codec whose stream would not give a frame's samples a frame is refused
    {
        vc::Params odd = p;
        odd.codec_hop = 1;
        odd.codec_samples_per_token = 12;
        GraphRunner other(cpu);
        CHECK(contains(logic_error_of([&] { vc::VoiceChatCodec(odd, m.w, m.silence_codes, m.control_codes, other, 1); }), "hop"));
    }
}

// A recorded case of the codec: the codes of every frame, the reference's stream of them and
// its decode of them all at once.
struct CodecCase {
    CodecCase(const fs::path & dir, const vc::Params & p) : c(dir) {
        const size_t n_cb = p.n_codebooks;
        if (!c.has("wav_stream")) {
            std::fprintf(stderr, "%s has no wav_stream: add it with the reference's tts_only.py --wav-stream\n", dir.string().c_str());
            std::exit(1);
        }
        const std::vector<int64_t> in = c.i64("codec_in");
        codes.assign(in.begin(), in.end());
        frames = codes.size() / n_cb;
        stream = c.f32("wav_stream");
        whole  = c.f32("wav");
        CHECK(codes.size() == frames * n_cb && frames > 0);
        CHECK(stream.size() == frames * p.codec_samples_per_token && whole.size() == stream.size());
        for (const float v : whole) peak = std::max(peak, std::fabs(double(v)));
    }
    DumpCase             c;
    size_t               frames = 0;
    std::vector<int32_t> codes;
    std::vector<float>   stream, whole;
    double               peak = 0;
};

// The largest difference of `got` from the case's stream and, from sample 16 on, from its
// whole-signal decode `delay` samples earlier, over the case's peak.
static std::pair<double, double> codec_diff(const CodecCase & t, const std::vector<float> & got, size_t delay) {
    CHECK(got.size() == t.stream.size());
    double stream = 0, whole = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        stream = std::max(stream, std::fabs(double(got[i]) - double(t.stream[i])));
        if (i >= 16) whole = std::max(whole, std::fabs(double(got[i]) - double(t.whole[i - delay])));
    }
    return {stream / t.peak, whole / t.peak};
}

// A case's codes, a frame a call, give the reference's samples.
static std::vector<float> test_codec_parity(vc::VoiceChatCodec & codec, const vc::Shared & s, const fs::path & dumps, const std::string & name) {
    const CodecCase t(dumps / name, s.p);
    const size_t n_cb = s.p.n_codebooks;
    CHECK(codec.delay_samples() == 8);
    codec.reset_slot(0);
    std::vector<float> wav;
    codec.decode({{0, t.codes.data()}}, wav); // builds the graph: not timed
    const Timed before = timed("codec");
    for (size_t f = 1; f < t.frames; ++f) codec.decode({{0, t.codes.data() + f * n_cb}}, wav);
    const double ms = timed("codec").ms_since(before);
    const auto [stream, whole] = codec_diff(t, wav, 8);
    std::printf("codec, %s: %zu frames (peak %.2f), a frame a call: %.1e of the peak from the reference's stream, %.1e from its "
                "whole-signal decode 8 samples earlier; %.1f ms a call\n", name.c_str(), t.frames, t.peak, stream, whole, ms);
    CHECK(stream < kCodec && whole < kCodec);
    return wav;
}

// The cases in one codec, each from a later call than the one before: each is what the
// reference's stream of it is.
static void test_codec_shared(vc::VoiceChatCodec & codec, const vc::Shared & s, const fs::path & dumps, const std::vector<std::string> & names,
                              const std::vector<std::vector<float>> & alone) {
    const size_t n_cb = s.p.n_codebooks, per = s.p.codec_samples_per_token;
    std::vector<CodecCase> cases;
    for (const std::string & name : names) cases.emplace_back(dumps / name, s.p);
    std::vector<std::vector<float>> got(cases.size());
    for (size_t k = 0; k < cases.size(); ++k) codec.reset_slot(int(k));
    Timed all_before, all_after; // around the calls that hold every case, but the first of them
    for (size_t call = 0;; ++call) {
        std::vector<vc::CodecInput> items;
        std::vector<size_t>         who;
        bool                        waiting = false;
        for (size_t k = 0; k < cases.size(); ++k) {
            const size_t at = got[k].size() / per;
            if (at == cases[k].frames) continue;
            if (call < 5 * k) {
                waiting = true;
                continue;
            }
            items.push_back({int(k), cases[k].codes.data() + at * n_cb});
            who.push_back(k);
        }
        if (items.empty() && !waiting) break;
        if (items.empty()) continue;
        std::vector<float> wav;
        codec.decode(items, wav);
        CHECK(wav.size() == items.size() * per);
        for (size_t i = 0; i < who.size(); ++i) {
            got[who[i]].insert(got[who[i]].end(), wav.begin() + std::ptrdiff_t(i * per), wav.begin() + std::ptrdiff_t((i + 1) * per));
        }
        if (items.size() == cases.size()) {
            all_after = timed("codec");
            if (all_before.calls == 0) all_before = all_after;
        }
    }
    double worst = 0, apart = 0;
    for (size_t k = 0; k < cases.size(); ++k) {
        worst = std::max(worst, codec_diff(cases[k], got[k], 8).first);
        Worst from_alone;
        from_alone.add(got[k].data(), alone[k].data(), alone[k].size());
        apart = std::max(apart, from_alone.diff / cases[k].peak);
    }
    std::printf("codec, %zu cases in shared calls: %.1e of the peak from the reference's streams, %.1e from each alone; %.1f ms a call of "
                "all %zu\n", cases.size(), worst, apart, all_after.ms_since(all_before), cases.size());
    CHECK(worst < kCodec && apart < kCodec);
}

// A case of the speech generator: what the reference recorded of every frame.
struct TtsCase {
    TtsCase(const fs::path & dir, const vc::Params & p, size_t passes) : c(dir) {
        const size_t d = p.tts_embd, n_cb = p.n_codebooks;
        frames  = size_t(c.shape("codes")[0]);
        text    = c.i64("tts_text_token");
        codes   = c.i64("codes");
        margins = c.f32("code_margins");
        in      = c.f32("tts_in");
        hidden  = c.f32("tts_hidden_last");
        logits  = c.f32("mog_logits");
        z       = c.f32("tts_z");
        CHECK(text.size() == frames && codes.size() == frames * n_cb && margins.size() == frames * n_cb);
        CHECK(in.size() == frames * 2 * d && hidden.size() == frames * 2 * d);
        CHECK(logits.size() == frames * passes * p.mog_predictions && z.size() == frames * passes * p.latent);
        // the sampling the case was made with is the one compared
        CHECK(float(c.guidance_scale) == p.guidance_scale);
        sampling.guidance = p.guidance_scale;
        if (c.has("mog_uniform")) {
            uniform = c.f32("mog_uniform");
            normal  = c.f32("mog_normal");
            CHECK(uniform.size() == frames * passes * p.mog_predictions && normal.size() == frames * passes * p.latent);
            CHECK(c.top_k == 0 && float(c.top_p) == p.top_p && float(c.noise_scale) == p.noise_scale);
            sampling.top_p       = p.top_p;
            sampling.noise_scale = p.noise_scale;
        } else {
            CHECK(c.top_k == 1 && c.noise_scale == 0);
            sampling.top_k = 1;
        }
    }

    // Frame f of the case for a slot, on the reference's codes of the frame before or on the slot's own.
    vc::TtsInput input(int slot, size_t f, bool teacher_forced, size_t passes, const vc::Params & p) {
        vc::TtsInput item;
        item.slot = slot;
        item.text = int32_t(text[f]);
        if (teacher_forced && f) {
            prev.assign(codes.begin() + std::ptrdiff_t((f - 1) * p.n_codebooks), codes.begin() + std::ptrdiff_t(f * p.n_codebooks));
            item.prev_codes = prev.data();
        }
        if (!uniform.empty()) {
            item.uniform = uniform.data() + f * passes * p.mog_predictions;
            item.normal  = normal.data() + f * passes * p.latent;
        }
        return item;
    }

    DumpCase             c;
    size_t               frames = 0;
    std::vector<int64_t> text, codes;
    std::vector<float>   margins, in, hidden, logits, z, uniform, normal;
    vc::TtsSampling      sampling;
    std::vector<int32_t> prev;
};

// What item `k` of the speech generator's last call computed, against frame f of a case. A
// code that differs must be a near tie of the reference's; what follows it in the frame comes
// from another residual and is not compared. With `other_component` the pass that gave that
// code may have taken another component of the mixture: its latent is not compared either.
// Returns the first codebook that differs, or how many there are.
struct TtsWorst {
    Worst in, hidden, logits, z;
    bool  within(const TtsTolerance & t) const { return in.rel() < t.in && hidden.rel() < t.hidden && logits.rel() < t.logits && z.rel() < t.latent; }
};
static size_t compare_frame(const vc::VoiceChatTts & tts, const vc::Params & p, const TtsCase & t, size_t f, size_t k,
                            const std::vector<int32_t> & codes, TtsWorst & worst, bool other_component = false) {
    const size_t d = p.tts_embd, n_cb = p.n_codebooks, components = p.mog_predictions, latent = p.latent;
    const std::vector<int> & pass_codebooks = tts.pass_codebooks();
    const size_t passes = pass_codebooks.size();
    worst.in.add(tts.tap_in().data() + k * 2 * d, t.in.data() + f * 2 * d, 2 * d);
    worst.hidden.add(tts.tap_hidden().data() + k * 2 * d, t.hidden.data() + f * 2 * d, 2 * d);
    size_t other = 0;
    while (other < n_cb && codes[k * n_cb + other] == t.codes[f * n_cb + other]) ++other;
    // the passes up to the one that filled that codebook had the reference's codes before them
    size_t compared = 0;
    for (size_t filled = 0; compared < passes && filled <= other; ++compared) filled += size_t(pass_codebooks[compared]);
    worst.logits.add(tts.tap_logits().data() + k * passes * components, t.logits.data() + f * passes * components, compared * components);
    const size_t drawn = other < n_cb && other_component ? compared - 1 : compared;
    if (drawn) worst.z.add(tts.tap_z().data() + k * passes * latent, t.z.data() + f * passes * latent, drawn * latent);
    return other;
}

// A whole conversation a frame a call, each frame on the reference's codes of the frame before.
static void test_tts_parity(vc::VoiceChatTts & tts, const vc::Shared & s, const fs::path & dumps, const std::string & name) {
    const vc::Params & p = s.p;
    const size_t d = p.tts_embd, n_cb = p.n_codebooks, V = p.voice_positions, passes = tts.pass_codebooks().size();
    TtsCase t(dumps / name, p, passes);

    // the voice prompt, as the reference's warm-up has it
    {
        const std::vector<int64_t> code = t.c.i64("tts_init_code"), ids = t.c.i64("tts_init_subword_ids"), mask = t.c.i64("tts_init_subword_mask");
        CHECK(V >= 2 && code.size() == V * n_cb && ids.size() == V && mask.size() == V);
        for (size_t q = 0; q < V; ++q) {
            CHECK(ids[q] == (q + 1 == V ? p.eos_id : p.pad_id));
            CHECK(mask[q] == (q + 2 >= V ? 1 : 0)); // the text side is a token's whole embedding at the last two positions only
        }
        for (size_t cb = 0; cb < n_cb; ++cb) {
            CHECK(code[(V - 2) * n_cb + cb] == s.silence_codes[cb]);  // what the last position's audio side embeds
            CHECK(code[(V - 1) * n_cb + cb] == s.control_codes[2]);
        }
        CHECK(differing(t.c.f32("tts_init_audio_prompt_latent"), host(s.tts.voice)) == 0);
        const std::vector<float> want_in = t.c.f32("tts_init_in"), want_hidden = t.c.f32("tts_init_hidden");
        CHECK(tts.voice_in().size() == 2 * V * d && want_in.size() == 2 * V * d && want_hidden.size() == 2 * V * d);
        const double in = rel_diff(tts.voice_in(), want_in), hidden = rel_diff(tts.voice_hidden(), want_hidden);
        std::printf("%s: the voice prompt's %zu positions: input %.1e, output %.1e of the largest value apart\n", name.c_str(), V, in, hidden);
        CHECK(in < tts_tolerance(s).voice && hidden < tts_tolerance(s).voice);
    }

    tts.set_taps(true);
    tts.reset_slot(0, 0);
    TtsWorst worst;
    size_t   near_ties = 0;
    std::vector<int32_t> codes;
    for (size_t f = 0; f < t.frames; ++f) {
        tts.step({t.input(0, f, /*teacher_forced =*/ true, passes, p)}, t.sampling, codes);
        CHECK(codes.size() == n_cb);
        const size_t other = compare_frame(tts, p, t, f, 0, codes, worst, tts_rounded(s));
        if (other == n_cb) continue;
        const float margin = t.margins[f * n_cb + other];
        std::printf("%s: frame %zu, codebook %zu: code %d, the reference's %lld between two rows %.1e apart\n", name.c_str(), f, other,
                    codes[other], static_cast<long long>(t.codes[f * n_cb + other]), double(margin));
        CHECK(code_may_differ(s, margin));
        ++near_ties;
    }
    std::printf("%s: %zu frames (%s): input %.1e, output %.1e, mixture logits %.1e, latents %.1e of the largest value apart; "
                "%zu frames with a code that is not the reference's\n",
                name.c_str(), t.frames, t.sampling.top_k ? "the most likely component, no noise" : "sampled with the recorded draws",
                worst.in.rel(), worst.hidden.rel(), worst.logits.rel(), worst.z.rel(), near_ties);
    CHECK(worst.within(tts_tolerance(s)));
    CHECK(near_ties * 100 <= (tts_rounded(s) ? kCodeFramesBf16 : kCodeFrames) * t.frames);
}

// Two conversations in a call, the second from call 20 on, each on its own codes and with its
// recorded draws: a conversation computes what the reference did for as long as its codes are
// the reference's, and its codes leave them at a near tie.
static void test_tts_two(vc::VoiceChatTts & tts, const vc::Shared & s, const fs::path & dumps) {
    const vc::Params & p = s.p;
    const size_t n_cb = p.n_codebooks, passes = tts.pass_codebooks().size();
    const char * names[2] = {"prompt_10s_sampled", "greeting_10s_sampled"};
    TtsCase cases[2] = {TtsCase(dumps / names[0], p, passes), TtsCase(dumps / names[1], p, passes)};
    CHECK(cases[1].frames <= cases[0].frames); // the shorter one starts late
    const size_t first[2] = {0, 20};

    // every conversation with frames left is in the call, from the call it starts at
    auto run = [&](const std::vector<size_t> & who) {
        struct Talk {
            std::vector<int32_t> codes;
            size_t               followed = 0; // frames whose codes were the reference's
            bool                 left = false;
            TtsWorst             worst;
        };
        std::vector<Talk> talks(who.size());
        for (size_t i = 0; i < who.size(); ++i) tts.reset_slot(int(who[i]), 0);
        tts.set_taps(true);
        for (size_t call = 0;; ++call) {
            std::vector<vc::TtsInput> items;
            std::vector<size_t>       in_call;
            bool                      waiting = false; // one has not started yet
            for (size_t i = 0; i < who.size(); ++i) {
                TtsCase &    t  = cases[who[i]];
                const size_t at = talks[i].codes.size() / n_cb;
                if (at == t.frames) continue;
                if (call < first[who[i]]) {
                    waiting = true;
                    continue;
                }
                items.push_back(t.input(int(who[i]), at, /*teacher_forced =*/ false, passes, p));
                in_call.push_back(i);
            }
            if (items.empty() && waiting) continue;
            if (items.empty()) break;
            std::vector<int32_t> codes;
            tts.step(items, cases[0].sampling, codes);
            for (size_t k = 0; k < in_call.size(); ++k) {
                Talk &          talk = talks[in_call[k]];
                const TtsCase & t    = cases[who[in_call[k]]];
                const size_t    f    = talk.codes.size() / n_cb;
                talk.codes.insert(talk.codes.end(), codes.begin() + std::ptrdiff_t(k * n_cb), codes.begin() + std::ptrdiff_t((k + 1) * n_cb));
                if (talk.left) continue;
                const size_t other = compare_frame(tts, p, t, f, k, codes, talk.worst, tts_rounded(s));
                if (other == n_cb) {
                    ++talk.followed;
                    continue;
                }
                talk.left = true;
                const float margin = t.margins[f * n_cb + other];
                std::printf("%s, %zu in a call: its codes leave the reference's at frame %zu, codebook %zu, between two rows %.1e apart\n",
                            names[who[in_call[k]]], who.size(), f, other, double(margin));
                CHECK(code_may_differ(s, margin));
            }
        }
        for (size_t i = 0; i < who.size(); ++i) CHECK(talks[i].codes.size() == cases[who[i]].frames * n_cb);
        return talks;
    };
    CHECK(cases[0].sampling.top_p == cases[1].sampling.top_p && cases[0].sampling.noise_scale == cases[1].sampling.noise_scale);
    const auto alone0 = run({0}), alone1 = run({1}), both = run({0, 1});
    const decltype(&alone0[0]) alone[2] = {&alone0[0], &alone1[0]};
    for (size_t i = 0; i < 2; ++i) {
        const auto & talk = both[i];
        size_t same = 0; // frames whose codes are the conversation's alone
        while (same < cases[i].frames && std::equal(talk.codes.begin() + std::ptrdiff_t(same * n_cb), talk.codes.begin() + std::ptrdiff_t((same + 1) * n_cb),
                                                   alone[i]->codes.begin() + std::ptrdiff_t(same * n_cb))) {
            ++same;
        }
        std::printf("%s of %zu frames: the reference's codes for %zu frames alone and %zu in a call of two (input %.1e, output %.1e, "
                    "mixture logits %.1e, latents %.1e of the largest value apart there); the codes it has alone for %zu\n",
                    names[i], cases[i].frames, alone[i]->followed, talk.followed, talk.worst.in.rel(), talk.worst.hidden.rel(),
                    talk.worst.logits.rel(), talk.worst.z.rel(), same);
        CHECK(alone[i]->worst.within(tts_tolerance(s)) && talk.worst.within(tts_tolerance(s)));
        CHECK(talk.followed > 0 && alone[i]->followed > 0);
    }
}

// A conversation end to end, a frame after the other: the user's audio -> mel frames -> the
// encoder's frame -> the LLM's text and tool token and the transcript's tokens -> the frame's
// audio codes -> its samples. Nothing the reference computed is fed in: only the audio, the
// prompt's tokens and the position a turn is forced at. The case's encoder frames are its
// streaming steps, as the engine's are.
//
// The agent speaks twice, in a slot each, on the same text tokens: on the most likely
// component without noise (the case's own codes), and with the checkpoint's sampling on the
// draws of the case's `_sampled` twin (that one's codes: there the agent is heard). The codes
// of a frame are computed from those of the frame before, so a near tie that falls the other
// way changes every frame after it: a voice's codes must be the reference's up to such a
// frame, and its samples up to there.
static void test_frame_chain(vc::VoiceChatTts & tts, vc::VoiceChatCodec & codec, const vc::Shared & s, const fs::path & dumps,
                             const std::string & name, const char * wav_out) {
    const vc::Params & p = s.p;
    const size_t n_mels = p.enc.n_mels, d = p.enc.n_embd, n_cb = p.n_codebooks, per = p.codec_samples_per_token;
    const size_t passes = tts.pass_codebooks().size();
    const char * kinds[2] = {"most likely component, no noise", "sampled on the twin's draws"};
    TtsCase   spoken[2] = {TtsCase(dumps / name, p, passes), TtsCase(dumps / (name + "_sampled"), p, passes)};
    CodecCase heard[2]  = {CodecCase(dumps / name, p), CodecCase(dumps / (name + "_sampled"), p)};
    const DumpCase & c = spoken[0].c;
    CHECK(spoken[1].c.from_case == name && spoken[0].sampling.top_k == 1 && spoken[1].sampling.top_k == 0);
    const size_t positions = size_t(c.positions), P = size_t(c.prompt_len);
    // The reference's last mel frames read what follows the end of the recording, which a
    // stream never has: the conversation is run for the frames before those.
    const size_t frames = positions - P - 2;
    const int64_t forced = c.forced_bos();
    const std::vector<int64_t> want_tokens[2] = {c.i64("text_tokens"), c.i64("func_tokens")};
    const std::vector<int64_t> want_user = c.i64("rnnt_tokens"), user_lens = c.i64("rnnt_tokens_lens");
    const std::vector<float>   want_enc = c.f32("enc");
    const char * heads[2] = {"text", "func"};
    std::vector<float> top_values[2];
    for (int h = 0; h < 2; ++h) top_values[h] = c.f32(std::string(heads[h]) + "_logits_top2_values");
    CHECK(want_enc.size() == (positions - P) * d && user_lens.size() == positions);
    for (int v = 0; v < 2; ++v) CHECK(spoken[v].frames == positions - 1 && heard[v].frames == positions - P);

    // the user's audio as the encoder reads a stream: first_pad() zero frames, then its mel frames
    const std::vector<float> wav = read_wav_mono(c.wav, p.mel.sample_rate);
    const layers::NemoFeatures mel(vc::kName, p.mel, s.mel_fb, &s.mel_window);
    std::vector<float>       user(size_t(p.enc.first_pad()) * n_mels, 0.0f);
    const size_t n_mel = size_t(mel.compute(wav.data(), wav.size(), /*pad_left =*/ true, user));
    const size_t chunk = size_t(p.enc.chunk_frames()) * n_mels;
    CHECK(p.enc.chunk_enc() == 1 && n_mel >= size_t(p.enc.first_chunk_mel()) + (frames - 1) * size_t(p.enc.chunk_frames()));

    GraphRunner encoder_gr(s.device), llm_gr(s.device), transcript_gr(s.device);
    layers::FastConformer   encoder(vc::kName, p.enc, s.enc, layers::FastConformerHead{}, encoder_gr, 1, 1);
    vc::VoiceChatLlm        llm(p, s.llm, s.proj_w, s.proj_b, llm_gr, 1, int(positions));
    vc::VoiceChatTranscript transcript(p, s.rnnt, s.rnnt_vocab, transcript_gr, 1);
    encoder.reset_slot(0);
    llm.reset_slot(0);
    transcript.reset_slot(0);
    tts.set_taps(false);
    for (int v = 0; v < 2; ++v) {
        tts.reset_slot(v, 0);
        codec.reset_slot(v);
    }

    struct Voice {
        std::vector<int32_t> codes;        // a step after the other
        std::vector<float>   samples;
        size_t               followed = 0; // steps whose codes were the reference's, from the first on
        bool                 left = false;
    };
    Voice  voices[2];
    size_t step = 0; // of the speech generator: a position after the first
    bool   text_left = false;
    // A step of both voices on the position's text token.
    auto speak = [&](int32_t token) {
        for (int v = 0; v < 2; ++v) {
            TtsCase &    t    = spoken[v];
            vc::TtsInput item = t.input(v, step, /*teacher_forced =*/ false, passes, p);
            item.text = token;
            std::vector<int32_t> codes;
            tts.step({item}, t.sampling, codes);
            CHECK(codes.size() == n_cb);
            voices[v].codes.insert(voices[v].codes.end(), codes.begin(), codes.end());
            if (voices[v].left) continue;
            if (text_left) { // a text token of a near tie went the other way: the codes are of another sentence from here
                voices[v].left = true;
                continue;
            }
            CHECK(int64_t(token) == t.text[step]);
            size_t other = 0;
            while (other < n_cb && codes[other] == t.codes[step * n_cb + other]) ++other;
            if (other == n_cb) {
                ++voices[v].followed;
                continue;
            }
            voices[v].left = true;
            const float margin = t.margins[step * n_cb + other];
            std::printf("chain, %s (%s): the codes leave the reference's at step %zu of %zu, codebook %zu, between two rows %.1e apart\n",
                        name.c_str(), kinds[v], step, P + frames - 1, other, double(margin));
            CHECK(code_may_differ(s, margin));
        }
        ++step;
    };

    // The prompt in slices; the reference's loop steps the speech generator at its positions
    // too, on the token it records there.
    const size_t slice = 16;
    if (P) {
        const std::vector<int64_t> recorded = c.i64("prompt_tokens");
        const std::vector<int32_t> prompt(recorded.begin(), recorded.end());
        CHECK(prompt.size() == P);
        for (size_t at = 0; at < P; at += slice) llm.prefill(0, prompt.data() + at, int(std::min(slice, P - at)));
    }
    CHECK(llm.positions(0) == int(P));
    std::vector<int32_t> tokens[2] = {std::vector<int32_t>(P, p.pad_id), std::vector<int32_t>(P, p.pad_id)};
    for (size_t pos = 1; pos < P; ++pos) speak(p.pad_id);

    const char * networks[5] = {"encoder", "llm", "transcript", "tts", "codec"};
    Timed        warm[5], end[5]; // the first frames build the graphs
    const std::vector<int32_t> nothing(n_cb, 0); // what the reference decodes before the first step's codes
    std::vector<int32_t>       user_tokens;
    std::string                user_text;
    std::vector<float>         frame;
    Worst  enc_worst;
    size_t near_ties = 0, wrong = 0;
    for (size_t f = 0; f < frames; ++f) {
        const size_t pos = P + f;
        encoder.forward({layers::FastConformerInput{0, user.data() + f * chunk, int(std::min(f, size_t(p.enc.left_context))), -1, f == 0}}, frame);
        CHECK(frame.size() == d);
        enc_worst.add(frame.data(), want_enc.data() + f * d, d);

        vc::LlmInput in;
        in.enc       = frame.data();
        in.text_prev = pos == 0 ? p.pad_id : tokens[0][pos - 1];
        in.func_prev = pos == 0 ? p.pad_id : tokens[1][pos - 1];
        if (int64_t(pos) == forced) in.text_prev = p.bos_id;
        std::vector<vc::LlmOutput> out;
        llm.step({in}, out);
        CHECK(out.size() == 1);
        const int32_t got[2] = {out[0].text, out[0].func};
        for (int h = 0; h < 2; ++h) {
            tokens[h].push_back(got[h]);
            if (int64_t(got[h]) == want_tokens[h][pos]) continue;
            const float * ref = top_values[h].data() + 2 * pos;
            std::printf("chain, %s: %s token %d at position %zu, the reference's %lld led by %.1e\n", name.c_str(), heads[h], int(got[h]), pos,
                        static_cast<long long>(want_tokens[h][pos]), double(ref[0] - ref[1]));
            ++(double(ref[0] - ref[1]) < 1e-3 ? near_ties : wrong);
            text_left = text_left || h == 0;
        }

        const auto added = transcript.step({{0, frame.data()}});
        CHECK(added.size() == 1);
        user_tokens.insert(user_tokens.end(), added[0].begin(), added[0].end());
        user_text += transcript.text(0, added[0]);

        if (pos) speak(got[0]);
        std::vector<vc::CodecInput> items;
        for (int v = 0; v < 2; ++v) items.push_back({v, pos ? voices[v].codes.data() + (step - 1) * n_cb : nothing.data()});
        std::vector<float> samples;
        codec.decode(items, samples);
        CHECK(samples.size() == 2 * per);
        for (int v = 0; v < 2; ++v) {
            voices[v].samples.insert(voices[v].samples.end(), samples.begin() + std::ptrdiff_t(size_t(v) * per),
                                     samples.begin() + std::ptrdiff_t(size_t(v + 1) * per));
        }
        for (int n = 0; n < 5; ++n) (f == 7 ? warm : end)[n] = timed(networks[n]);
    }

    // the user's words up to the last frame run
    size_t n_user = 0;
    for (size_t pos = P; pos < P + frames; ++pos) n_user += size_t(user_lens[pos]);
    CHECK(n_user <= want_user.size() && user_tokens.size() == n_user);
    for (size_t i = 0; i < n_user; ++i) CHECK(int64_t(user_tokens[i]) == want_user[i]);

    std::printf("chain, %s: %zu prompt positions and %zu frames from the audio alone: the encoder's frames %.1e from the reference's, "
                "%zu text and tool tokens differ at near ties, the user's %zu tokens \"%s\"\n",
                name.c_str(), P, frames, enc_worst.rel(), near_ties, n_user, user_text.c_str());
    CHECK(wrong == 0);
    CHECK(enc_worst.rel() < (on_gpu(s) ? kChainEncoderGpu : kChainEncoder));

    for (int v = 0; v < 2; ++v) {
        const Voice & voice = voices[v];
        CHECK(voice.codes.size() == step * n_cb && voice.samples.size() == frames * per);
        // the frames of samples decoded from the reference's codes: step s is heard in the frame of position s + 1
        const size_t same = voice.left ? (voice.followed + 1 > P ? voice.followed + 1 - P : 0) : frames;
        double worst = 0, loudest = 0;
        for (size_t f = 0; f < same; ++f) {
            const int32_t * decoded = f + P ? voice.codes.data() + (f + P - 1) * n_cb : nothing.data();
            CHECK(std::equal(decoded, decoded + n_cb, heard[v].codes.begin() + std::ptrdiff_t(f * n_cb)));
        }
        for (size_t i = 0; i < same * per; ++i) worst = std::max(worst, std::fabs(double(voice.samples[i]) - double(heard[v].stream[i])));
        for (const float x : voice.samples) loudest = std::max(loudest, std::fabs(double(x)));
        std::printf("chain, %s (%s): the reference's codes for %zu of %zu steps, its samples for %zu of %zu frames within %.1e of its peak "
                    "(%.2f; the chain's %.2f)\n",
                    name.c_str(), kinds[v], voice.followed, step, same, frames, worst / heard[v].peak, heard[v].peak, loudest);
        CHECK(worst / heard[v].peak < kCodec);
        CHECK(voice.followed > 0);
        if (wav_out) {
            const fs::path file = fs::path(wav_out) / (name + (v ? "_sampled" : "") + ".wav");
            write_wav_mono(file, voice.samples, uint32_t(p.out_sample_rate));
            std::printf("chain, %s (%s): written to %s\n", name.c_str(), kinds[v], file.string().c_str());
        }
    }
    // a frame is 80 ms: what a conversation alone asks of each network, the codec with both voices in a call
    std::printf("chain, %s: calls a second after the first 8 frames:", name.c_str());
    for (int n = 0; n < 5; ++n) {
        const double ms = end[n].ms_since(warm[n]);
        std::printf(" %s %.0f%s", networks[n], ms > 0 ? 1e3 / ms : 0.0, n == 3 ? " (two a frame here)" : n == 4 ? " (two voices a call)" : "");
    }
    std::printf("\n");
}

//
// stages: a small model through the pipeline
//

// The stages of the registered model over networks of the test's own: small random weights, or
// the checkpoint's as the tests below load it.
class Stages : public Model {
public:
    explicit Stages(uint32_t max_positions = 48)
        : rw_(std::make_unique<voicechat_fixture::RandomWeights>(find_device("CPU"), 31, 1024)), tiny_(std::make_unique<vc::Shared>()),
          s_(tiny_.get()) {
        voicechat_fixture::tiny_shared(*rw_, find_device("CPU"), max_positions, *tiny_);
        rw_->allocate();
    }
    explicit Stages(const vc::Shared & s) : s_(&s) {}

    const char * arch() const override { return vc::kName; }
    Task         task() const override { return Task::S2S; }
    uint32_t     sample_rate() const override { return s_->p.mel.sample_rate; }
    std::string  describe() const override { return "the test's networks"; }
    ModelCapabilities capabilities() const override { return {Capability::RealtimeConversation}; }
    PipelineConfig    pipeline_config() const override { return vc::pipeline_config(*s_); }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        return vc::create_model_runner(*s_, stage);
    }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override { return vc::create_scheduler(*s_, stage); }

    const vc::Shared & shared() const { return *s_; }
    vc::Shared &       tiny() { return *tiny_; } // the random weights' tables, for a test that changes them
    StageConfig        stage(const std::string & name) const {
        for (const StageConfig & stage : pipeline_config().stages) {
            if (stage.name == name) return stage;
        }
        throw std::logic_error("no stage " + name);
    }

private:
    std::unique_ptr<voicechat_fixture::RandomWeights> rw_;
    std::unique_ptr<vc::Shared>                       tiny_;
    const vc::Shared *                                s_;
};

// A user's audio that no two seeds give alike: two tones in bands of their own that come and
// go at a pace of their own, over a little noise.
static std::vector<float> user_audio(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> noise(-0.01f, 0.01f);
    const float  pi = 3.14159265f;
    const float  low = pi * float(17 + 40 * seed % 200) / 256.0f, high = pi * float(60 + 55 * seed % 190) / 256.0f;
    const size_t pace = 2000 + 700 * size_t(seed);
    std::vector<float> wav(n);
    for (size_t i = 0; i < n; ++i) {
        const bool on = (i / pace) % 2 == seed % 2;
        wav[i] = (on ? 0.5f : 0.02f) * std::sin(low * float(i)) + (on ? 0.02f : 0.3f) * std::sin(high * float(i)) + noise(rng);
    }
    return wav;
}

struct Spoken {
    std::vector<float> pcm;
    std::string        text;
    std::string        error;
    int64_t            audio_done = -1; // the most the pipeline said before the request ended
};

// What the stages have to give for a conversation: the networks called a frame after the other
// on the mel frames of the whole signal, as the reference's loop does.
static Spoken converse_directly(const vc::Shared & s, const std::vector<float> & wav, int max_slots,
                                std::vector<int32_t> * text_tokens = nullptr) {
    const vc::Params & p = s.p;
    const size_t n_mels = p.enc.n_mels, n_cb = p.n_codebooks;
    const size_t frames = wav.size() / size_t(p.frame_samples()), chunk = size_t(p.enc.chunk_frames()) * n_mels;
    const layers::NemoFeatures mel(vc::kName, p.mel, s.mel_fb, &s.mel_window);
    std::vector<float>    user(size_t(p.enc.first_pad()) * n_mels, 0.0f);
    mel.compute(wav.data(), wav.size(), /*pad_left =*/ true, user);

    GraphRunner encoder_gr(s.device), llm_gr(s.device), tts_gr(s.device), codec_gr(s.device);
    layers::FastConformer encoder(vc::kName, p.enc, s.enc, layers::FastConformerHead{}, encoder_gr, max_slots, max_slots);
    vc::VoiceChatLlm      llm(p, s.llm, s.proj_w, s.proj_b, llm_gr, max_slots, int(p.max_positions));
    vc::VoiceChatTts      tts(p, s.tts, s.tables, tts_gr, max_slots, int(p.max_positions));
    vc::VoiceChatCodec    codec(p, s.codec, s.silence_codes, s.control_codes, codec_gr, max_slots);
    encoder.reset_slot(0);
    llm.reset_slot(0);
    tts.reset_slot(0, vc::kSeed);
    codec.reset_slot(0);
    vc::TtsSampling sampling;
    sampling.guidance    = p.guidance_scale;
    sampling.top_p       = p.top_p;
    sampling.noise_scale = p.noise_scale;

    Spoken        out;
    vc::LlmOutput said{p.pad_id, p.pad_id};
    bool          spoken = false;
    for (size_t f = 0; f < frames; ++f) {
        std::vector<float> frame;
        encoder.forward({layers::FastConformerInput{0, user.data() + f * chunk, int(std::min(f, size_t(p.enc.left_context))), -1, f == 0}},
                        frame);
        std::vector<vc::LlmOutput> now;
        llm.step({vc::LlmInput{0, frame.data(), -1, said.text, said.func}}, now);
        said = now[0];
        if (text_tokens) text_tokens->push_back(said.text);
        std::vector<int32_t> codes(n_cb, 0); // of the first position
        if (f > 0) {
            vc::TtsInput item;
            item.text = said.text;
            tts.step({item}, sampling, codes);
        }
        codec.decode({vc::CodecInput{0, codes.data()}}, out.pcm);
        if (said.text == p.bos_id) {
            if (spoken) out.text += '\n';
        } else if (said.text != p.pad_id && said.text != p.eos_id) {
            out.text += s.tables.token_bytes[size_t(said.text)];
            spoken = true;
        }
    }
    return out;
}

// Streams `pcm` into a session in pieces that do not line up with frames.
static void append(Client & client, const std::string & id, const std::vector<float> & pcm, size_t piece = 1000) {
    for (size_t i = 0; i < pcm.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(pcm.begin() + std::ptrdiff_t(i), pcm.begin() + std::ptrdiff_t(std::min(pcm.size(), i + piece)));
        client.append_session(id, std::move(chunk));
    }
}

static Spoken receive(Client & client, const std::string & id) {
    Spoken out;
    for (;;) {
        StreamItem item = client.recv(id);
        out.pcm.insert(out.pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
        out.text += item.data.text;
        if (!item.done) out.audio_done = std::max(out.audio_done, item.audio_done);
        if (item.done) {
            out.error = item.error;
            return out;
        }
    }
}

static std::string session(Client & client) {
    OmniRequest request;
    request.report_progress = true;
    return client.open_session(request);
}

// A conversation through the four stages is the networks called directly: on audio that comes
// in pieces of any size, for two users at once, and for a user who takes over a slot.
static void test_stages_conversation() {
    Stages model;
    const vc::Params & p = model.shared().p;
    const int    slots = model.stage("thinker").params.max_slots;
    const size_t frame = size_t(p.frame_samples()), per = p.codec_samples_per_token, frames = 12;
    const std::vector<float> a = user_audio(frames * frame, 1), b = user_audio(frames * frame, 2);
    const Spoken want_a = converse_directly(model.shared(), a, slots), want_b = converse_directly(model.shared(), b, slots);
    CHECK(want_a.pcm.size() == frames * per && want_a.pcm != want_b.pcm);
    CHECK(!want_a.text.empty()); // the agent of these weights speaks: the text below is not vacuous

    PipelineRunner runner(model);
    runner.start();
    Client client(runner);
    {
        // a tail shorter than a frame is dropped
        std::vector<float> with_tail = a;
        with_tail.resize(a.size() + 700, 0.25f);
        const std::string id = session(client);
        append(client, id, with_tail);
        client.close_session(id);
        const Spoken got = receive(client, id);
        CHECK(got.error.empty());
        CHECK(got.pcm == want_a.pcm);
        CHECK(got.text == want_a.text);
        CHECK(got.audio_done == int64_t(frames * frame));
    }
    {
        const std::string ia = session(client), ib = session(client);
        for (size_t i = 0; i < a.size(); i += 1500) {
            const size_t end = std::min(a.size(), i + 1500);
            StagePayload pa, pb;
            pa.pcm.assign(a.begin() + std::ptrdiff_t(i), a.begin() + std::ptrdiff_t(end));
            pb.pcm.assign(b.begin() + std::ptrdiff_t(i), b.begin() + std::ptrdiff_t(end));
            client.append_session(ia, std::move(pa));
            client.append_session(ib, std::move(pb));
        }
        client.close_session(ia);
        client.close_session(ib);
        const Spoken got_a = receive(client, ia), got_b = receive(client, ib);
        CHECK(got_a.error.empty() && got_b.error.empty());
        CHECK(got_a.pcm == want_a.pcm && got_a.text == want_a.text);
        CHECK(got_b.pcm == want_b.pcm && got_b.text == want_b.text);
    }
    // more conversations than slots, one after the other: each starts from nothing in a slot another used
    for (int n = 0; n < slots + 1; ++n) {
        const std::string id = session(client);
        append(client, id, n % 2 ? a : b, frame);
        client.close_session(id);
        const Spoken got = receive(client, id);
        const Spoken & want = n % 2 ? want_a : want_b;
        CHECK(got.error.empty() && got.pcm == want.pcm && got.text == want.text);
    }
    runner.stop();
}

static ScheduleBatch one_item(RequestId id, int slot, int64_t n_units, Phase phase = Phase::Prefill) {
    ScheduleBatch batch;
    batch.items.push_back({id, slot, phase, 0, n_units});
    return batch;
}

// What each runner does with a frame, called as its stage calls it.
static void test_stage_runners() {
    Stages model;
    const vc::Shared & s = model.shared();
    const vc::Params & p = s.p;
    const size_t n_cb = p.n_codebooks, per = p.codec_samples_per_token, frame = size_t(p.frame_samples());

    // perception: a frame of samples is a frame of the encoder, less is nothing, more is refused
    {
        const auto runner = model.create_model_runner(model.stage("perception"));
        StagePayload in;
        in.pcm = user_audio(frame, 3);
        auto out = runner->run_batch(one_item(1, 0, int64_t(frame)), {in});
        CHECK(out.size() == 1 && out[0].id == 1 && !out[0].finished && out[0].data.features.size() == p.enc.n_embd);
        in.pcm.resize(frame - 1);
        out = runner->run_batch(one_item(1, 0, int64_t(frame) - 1), {in});
        CHECK(out.size() == 1 && !out[0].finished && out[0].data.empty());
        in.pcm.resize(frame + 1);
        CHECK(contains(logic_error_of([&] { runner->run_batch(one_item(1, 0, int64_t(frame) + 1), {in}); }), "samples for one frame"));
        out = runner->run_batch(one_item(1, 0, 1, Phase::Decode), {StagePayload{}});
        CHECK(out.size() == 1 && out[0].finished && out[0].data.empty());
    }
    // thinker: the frame's size is checked before the LLM reads it
    {
        const auto runner = model.create_model_runner(model.stage("thinker"));
        StagePayload in;
        in.features.assign(p.enc.n_embd, 0.1f);
        const auto out = runner->run_batch(one_item(1, 0, int64_t(p.enc.n_embd)), {in});
        CHECK(out.size() == 1 && out[0].data.tokens.size() == 1 && out[0].data.tokens[0] >= 0 && out[0].data.tokens[0] < int32_t(p.llm_vocab));
        in.features.resize(p.enc.n_embd - 1);
        CHECK(contains(logic_error_of([&] { runner->run_batch(one_item(1, 0, int64_t(p.enc.n_embd) - 1), {in}); }), "floats for one encoder frame"));
    }
    // talker: a conversation's first position gets no codes of the speech generator, the second
    // its first step; a new request in the slot starts over
    {
        GraphRunner      gr(s.device);
        vc::VoiceChatTts tts(p, s.tts, s.tables, gr, model.stage("talker").params.max_slots, int(p.max_positions));
        vc::TtsSampling  sampling;
        sampling.guidance    = p.guidance_scale;
        sampling.top_p       = p.top_p;
        sampling.noise_scale = p.noise_scale;
        tts.reset_slot(0, vc::kSeed);
        vc::TtsInput item;
        item.text = 6;
        std::vector<int32_t> first_step;
        tts.step({item}, sampling, first_step);

        const auto runner = model.create_model_runner(model.stage("talker"));
        for (const RequestId id : {RequestId(1), RequestId(2)}) {
            StagePayload in;
            in.tokens = {5};
            auto out = runner->run_batch(one_item(id, 0, 1), {in});
            std::vector<int32_t> no_codes(1 + n_cb, 0);
            no_codes[0] = 5;
            CHECK(out.size() == 1 && out[0].data.tokens == no_codes);
            in.tokens = {6};
            out = runner->run_batch(one_item(id, 0, 1), {in});
            CHECK(out.size() == 1 && out[0].data.tokens.size() == 1 + n_cb && out[0].data.tokens[0] == 6);
            CHECK(std::vector<int32_t>(out[0].data.tokens.begin() + 1, out[0].data.tokens.end()) == first_step);
        }
        StagePayload two;
        two.tokens = {5, 6};
        CHECK(contains(logic_error_of([&] { runner->run_batch(one_item(2, 0, 2), {two}); }), "text tokens for one frame"));
    }
    // code2wav: a frame's samples, how much of the user's audio is through, and the token's text.
    // The tokens that give a turn are no text, a turn after the first starts a line, and a
    // character split over two tokens waits for its last byte.
    {
        model.tiny().tables.token_bytes[4] = "\xC3";
        model.tiny().tables.token_bytes[5] = "\xA9 ";
        const auto runner = model.create_model_runner(model.stage("code2wav"));
        const int32_t     tokens[] = {p.bos_id, 9, 4, 5, p.eos_id, p.pad_id, p.bos_id, 10};
        const std::string texts[]  = {"", "ab", "", "\xC3\xA9 ", "", "", "\n", "cab"};
        for (size_t f = 0; f < 8; ++f) {
            StagePayload in;
            in.tokens.assign(1 + n_cb, 0);
            in.tokens[0] = tokens[f];
            const auto out = runner->run_batch(one_item(7, 1, int64_t(1 + n_cb)), {in});
            CHECK(out.size() == 1 && !out[0].finished && out[0].data.pcm.size() == per);
            CHECK(out[0].data.text == texts[f]);
            CHECK(out[0].audio_done == int64_t((f + 1) * frame));
        }
        StagePayload in;
        in.tokens.assign(1 + n_cb, 0);
        in.tokens[0] = 9;
        auto out = runner->run_batch(one_item(8, 1, int64_t(1 + n_cb)), {in}); // another request in the slot
        CHECK(out[0].data.text == "ab" && out[0].audio_done == int64_t(frame));
        in.tokens[0] = int32_t(p.llm_vocab);
        CHECK(contains(logic_error_of([&] { runner->run_batch(one_item(8, 1, int64_t(1 + n_cb)), {in}); }), "text token"));
        in.tokens.resize(n_cb);
        CHECK(contains(logic_error_of([&] { runner->run_batch(one_item(8, 1, int64_t(n_cb)), {in}); }), "tokens for one frame"));
    }
}

// A conversation has max_positions frames. The frame after fails its batch, so the scheduler
// runs it alone: the other conversations do not end with it.
static void test_stages_limit() {
    Stages model(/*max_positions =*/ 3);
    const vc::Params & p = model.shared().p;
    const StageConfig  thinker = model.stage("thinker");
    const int64_t      unit = thinker.params.chunk;
    {
        const auto sched = model.create_scheduler(thinker);
        const RequestId full = sched->submit(), other = sched->submit();
        ScheduleBatch batch;
        for (int f = 0; f < 2; ++f) { // two frames of the first alone
            sched->push_input(full, unit);
            CHECK(sched->next_batch(batch) && batch.items.size() == 1);
            sched->commit(batch);
        }
        sched->push_input(full, unit); // its third and last with the other's first
        sched->push_input(other, unit);
        CHECK(sched->next_batch(batch) && batch.items.size() == 2);
        sched->commit(batch);
        sched->push_input(full, unit); // one too many
        sched->push_input(other, unit);
        bool alone = false;
        for (int step = 0; step < 2; ++step) {
            CHECK(sched->next_batch(batch) && batch.items.size() == 1);
            alone = alone || batch.items[0].id == full;
            if (batch.items[0].id == full) sched->cancel(full); // as the stage does when the runner refuses the batch
            sched->commit(batch);
        }
        CHECK(alone);
        CHECK(sched->find(other) && sched->find(other)->n_past == 2 * unit);
    }

    const size_t frame = size_t(p.frame_samples());
    const std::vector<float> a = user_audio(5 * frame, 4), b = user_audio(3 * frame, 5);
    const Spoken want_b = converse_directly(model.shared(), b, thinker.params.max_slots);
    PipelineRunner runner(model);
    runner.start();
    Client client(runner);
    const std::string ia = session(client), ib = session(client);
    for (size_t f = 0; f < 5; ++f) {
        StagePayload pa, pb;
        pa.pcm.assign(a.begin() + std::ptrdiff_t(f * frame), a.begin() + std::ptrdiff_t((f + 1) * frame));
        client.append_session(ia, std::move(pa));
        if (f >= 3) continue;
        pb.pcm.assign(b.begin() + std::ptrdiff_t(f * frame), b.begin() + std::ptrdiff_t((f + 1) * frame));
        client.append_session(ib, std::move(pb));
    }
    client.close_session(ia);
    client.close_session(ib);
    const Spoken got_a = receive(client, ia), got_b = receive(client, ib);
    CHECK(contains(got_a.error, "its 3 frames") && got_a.pcm.size() <= 3 * size_t(p.codec_samples_per_token));
    CHECK(got_b.error.empty() && got_b.pcm == want_b.pcm && got_b.text == want_b.text);
    runner.stop();
}

// The stages on the checkpoint: a recording through the pipeline gives what the networks called
// directly give, and the agent's text tokens are those of the reference's own loop over the
// encoder's streaming steps.
static void test_stages_checkpoint(const vc::Shared & s, const fs::path & dumps, const char * wav_out) {
    const std::string name = "turn_taking_10s_steps"; // no system prompt and no turn started from outside: what the stages run
    const DumpCase c(dumps / name);
    CHECK(c.prompt_len == 0 && c.forced_bos() < 0);
    const vc::Params & p = s.p;
    std::vector<float> wav = read_wav_mono(c.wav, p.mel.sample_rate);
    // the reference's last frames read past the end of the recording, which a stream never has
    const size_t frames = std::min(size_t(c.positions) - 2, wav.size() / size_t(p.frame_samples()));
    wav.resize(frames * size_t(p.frame_samples()));

    std::vector<int32_t> tokens;
    const Spoken want = converse_directly(s, wav, 1, &tokens);
    const std::vector<int64_t> reference = c.i64("text_tokens");
    size_t differ = 0;
    for (size_t f = 0; f < frames; ++f) differ += int64_t(tokens[f]) != reference[f];

    Stages model(s);
    Spoken got;
    {
        TaskEngineArgs args;
        args.s2s.max_slots = 1; // a slot is a conversation of the longest length: one is what this part needs of the device
        PipelineRunner runner(model, args);
        runner.start();
        Client client(runner);
        const std::string id = session(client);
        append(client, id, wav, 4000);
        client.close_session(id);
        got = receive(client, id);
        runner.stop();
    }
    std::printf("stages, %s: %zu frames through the pipeline, %zu samples at %u Hz, the agent's text \"%s\"; %zu of its text tokens differ "
                "from the reference's\n",
                name.c_str(), frames, got.pcm.size(), p.out_sample_rate, got.text.c_str(), differ);
    CHECK(got.error.empty());
    CHECK(got.pcm.size() == frames * p.codec_samples_per_token && got.pcm == want.pcm);
    CHECK(got.text == want.text && !got.text.empty());
    CHECK(got.audio_done == int64_t(wav.size()));
    CHECK(differ == 0);
    if (wav_out) {
        const fs::path file = fs::path(wav_out) / ("stages_" + name + ".wav");
        write_wav_mono(file, got.pcm, p.out_sample_rate);
        std::printf("stages, %s: written to %s\n", name.c_str(), file.string().c_str());
    }

    // Three users at once, each a while after the one before, so that a call holds conversations
    // of different lengths. On a GPU, where a call of several rounds its products otherwise than
    // a call of one: the words stay, the samples need not (audio codes are near ties). On the
    // CPU the small model's pipeline test is exact for this.
    if (!on_gpu(s)) return;
    const size_t users = 3, piece = 4000, apart = 5; // pieces of 250 ms, a user 1.25 s after the other
    TaskEngineArgs args;
    args.s2s.max_slots = int(users);
    PipelineRunner runner(model, args);
    runner.start();
    Client client(runner);
    std::vector<std::string> ids;
    for (size_t u = 0; u < users; ++u) ids.push_back(session(client));
    const size_t pieces = (wav.size() + piece - 1) / piece;
    for (size_t step = 0; step < pieces + (users - 1) * apart; ++step) {
        for (size_t u = 0; u < users; ++u) {
            if (step < u * apart || step - u * apart >= pieces) continue;
            const size_t from = (step - u * apart) * piece;
            StagePayload chunk;
            chunk.pcm.assign(wav.begin() + std::ptrdiff_t(from), wav.begin() + std::ptrdiff_t(std::min(wav.size(), from + piece)));
            client.append_session(ids[u], std::move(chunk));
        }
    }
    for (const std::string & id : ids) client.close_session(id);
    for (size_t u = 0; u < users; ++u) {
        const Spoken user = receive(client, ids[u]);
        size_t other = 0;
        double worst = 0.0, peak = 0.0;
        for (size_t i = 0; i < std::min(user.pcm.size(), got.pcm.size()); ++i) {
            other += user.pcm[i] != got.pcm[i];
            worst = std::max(worst, double(std::fabs(user.pcm[i] - got.pcm[i])));
            peak  = std::max(peak, double(std::fabs(got.pcm[i])));
        }
        std::printf("stages, %s, user %zu of %zu at once: %zu samples, %zu differ from the one alone (the largest by %.1e of its peak), "
                    "the text %s\n",
                    name.c_str(), u + 1, users, user.pcm.size(), other, peak > 0.0 ? worst / peak : 0.0,
                    user.text == got.text ? "the same" : ("\"" + user.text + "\"").c_str());
        CHECK(user.error.empty());
        CHECK(user.pcm.size() == got.pcm.size());
        CHECK(user.text == got.text);
        CHECK(user.audio_done == int64_t(wav.size()));
        if (wav_out) write_wav_mono(fs::path(wav_out) / ("stages_" + name + "_user" + std::to_string(u + 1) + "_of_3.wav"), user.pcm, p.out_sample_rate);
    }
    runner.stop();
}

int main(int argc, char ** argv) {
    CHECK(argc > 1); // a folder to write in
    const fs::path scratch = argv[1];
    test_mel_window();
    test_encoder_float32();
    test_encoder_slots();
    test_llm_input();
    test_llm_slots();
#ifdef NDEBUG
    test_llm_slot_after_overflow();
#endif
    test_llm_graphs();
    test_llm_weight_types();
    test_bf16_weight_names();
    test_llm_prefill();
    test_llm_mamba_definition();
    test_transcript_slots();
    test_tts_slots();
    test_tts_graphs();
    test_bf16_caches_and_backbone();
    test_tts_voice();
    test_codec_slots();
    test_stage_runners();
    test_stages_conversation();
    test_stages_limit();
    test_dump_case(scratch);

    const char * dir = std::getenv("VWEDJAT_TEST_VOICECHAT");
    if (!dir) {
        std::printf("the checkpoint's tests: skipped (set VWEDJAT_TEST_VOICECHAT to the checkpoint's folder)\n");
        std::printf("test_nemotronlabs_voicechat: ok\n");
        return 0;
    }
    test_tokenizer_refusals(dir, scratch);

    const char * device_name = std::getenv("VWEDJAT_TEST_VOICECHAT_DEVICE");
    auto ml = ModelLoader::open(dir);
    vc::Shared s;
    std::unique_ptr<Weights> weights;
    vc::load(*ml, find_device(device_name ? device_name : "CPU"), s, weights); // refuses a tensor left over, missing or of another shape
    test_checkpoint(*ml, s, *weights);

    const char * dumps = std::getenv("VWEDJAT_TEST_VOICECHAT_DUMPS");
    if (!dumps) {
        std::printf("the comparison with the reference: skipped (set VWEDJAT_TEST_VOICECHAT_DUMPS to the folder of its dump cases)\n");
    } else {
        CHECK(s.p.bos_id == DumpCase::kBosId);
        const char * only = std::getenv("VWEDJAT_TEST_VOICECHAT_ONLY");
        auto wanted = [&](const char * network) { return !only || std::strcmp(only, network) == 0; };
        if (only) {
            bool known = false;
            for (const char * network : {"features", "encoder", "llm", "transcript", "tts", "codec", "chain", "stages"}) {
                known = known || wanted(network);
            }
            CHECK(known);
            std::printf("only the comparisons of %s (VWEDJAT_TEST_VOICECHAT_ONLY)\n", only);
        }
        if (wanted("features")) test_features_parity(s, dumps);
        if (wanted("encoder")) test_encoder_parity(s, dumps);
        if (wanted("llm")) {
            std::vector<LlmRun> alone;
            for (const char * name : {"turn_taking_10s", "prompt_10s", "greeting_10s"}) alone.push_back(test_llm_parity(s, dumps, name));
            test_llm_batched(s, dumps, alone);
            test_llm_free_running(s, dumps, "prompt_10s", {36, 113});  // frames 28 and 105 after the 8 prompt positions
            test_llm_free_running(s, dumps, "greeting_10s", {106});    // after the forced start at 31, which is fed, not predicted
        }
        if (wanted("transcript")) {
            for (const char * name : {"turn_taking_10s", "prompt_10s"}) test_transcript_parity(s, dumps, name);
        }
        // The speech generator computes its table of every text token when it is made: one for the tests that speak.
        std::unique_ptr<GraphRunner>      tts_gr;
        std::unique_ptr<vc::VoiceChatTts> speech;
        if (wanted("tts") || wanted("chain")) {
            tts_gr = std::make_unique<GraphRunner>(s.device);
            speech = std::make_unique<vc::VoiceChatTts>(s.p, s.tts, vc::tts_tables(s), *tts_gr, 2, 160); // the longest case has 133 frames
            CHECK(speech->pass_codebooks() == (std::vector<int>{1, 1, 3, 4, 22}));
        }
        if (wanted("tts")) {
            vc::VoiceChatTts & tts = *speech;
            test_subword_table(tts, s, dumps);
            for (const char * name : {"turn_taking_10s", "prompt_10s", "greeting_10s", "turn_taking_10s_sampled", "prompt_10s_sampled",
                                      "greeting_10s_sampled"}) {
                test_tts_parity(tts, s, dumps, name);
            }
            test_tts_two(tts, s, dumps);
        }
        if (wanted("codec")) {
            const std::vector<std::string> names = {"turn_taking_10s", "turn_taking_10s_sampled", "prompt_10s_sampled", "greeting_10s_sampled"};
            GraphRunner        gr(s.device);
            vc::VoiceChatCodec codec(s.p, s.codec, s.silence_codes, s.control_codes, gr, int(names.size()));
            std::vector<std::vector<float>> alone;
            for (const std::string & name : names) alone.push_back(test_codec_parity(codec, s, dumps, name));
            test_codec_shared(codec, s, dumps, names, alone);
        }
        if (wanted("chain")) {
            GraphRunner        gr(s.device);
            vc::VoiceChatCodec codec(s.p, s.codec, s.silence_codes, s.control_codes, gr, 2);
            const char * wav_out = std::getenv("VWEDJAT_TEST_VOICECHAT_WAV_OUT"); // a folder: what the agent says, to listen to
            for (const char * name : {"turn_taking_10s_steps", "prompt_10s_steps", "greeting_10s_steps"}) {
                test_frame_chain(*speech, codec, s, dumps, name, wav_out);
            }
        }
        speech.reset(); // its caches, before the stages take theirs
        tts_gr.reset();
        if (wanted("stages")) test_stages_checkpoint(s, dumps, std::getenv("VWEDJAT_TEST_VOICECHAT_WAV_OUT"));
    }
    std::printf("test_nemotronlabs_voicechat: ok\n");
    return 0;
}
