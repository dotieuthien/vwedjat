// CosyVoice3. Without a checkpoint: the tokenizer on a made-up vocabulary, and a small random
// Qwen2 on the CPU, whose tokens must not depend on how a prompt is split into prefill
// chunks or on the other requests of a batch. With the official weights converted to F32 by
// tools/convert/cosyvoice3_convert.py --dtype f32 --speaker "default|<prompt wav>|<transcript>"
// (from https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512; the reference voice is the
// CosyVoice repository's asset/zero_shot_prompt.wav, "希望你以后能够做的比我还好呦。"):
//   VWEDJAT_TEST_COSYVOICE3=<the folder or .gguf>
//   VWEDJAT_TEST_COSYVOICE3_DEVICE=<device of `vwedjat devices`> (default: the first GPU; a
//                                   CPU runs it too, in a few minutes)
//   - the tokenizer gives the reference's ids
//   - LLM: greedy decoding gives the reference's tokens, and teacher-forced steps its argmax
//     and, within a tolerance, its logits (CosyVoice3LM.inference with argmax for sampling)
//   - flow, HiFT, streaming: the mel and F0 of the reference within a tolerance, and its
//     streaming chunks with the same energy. HiFT's source adds F0 up into a phase of
//     thousands of radians, so the slightest change upstream moves the waveform: PCM is
//     compared by energy, not sample by sample.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::cosyvoice_3_tts_streaming;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static ggml_backend_dev_t cpu_device() {
    init_backends();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu);
    return cpu;
}

// Random weights for the LLM of `p`, on the CPU.
class RandomLlm {
public:
    explicit RandomLlm(const Params & p) {
        s.p      = p;
        s.device = cpu_device();
        ggml_init_params ip = {ggml_tensor_overhead() * (16 * p.n_layer + 16), nullptr, true};
        ctx_ = ggml_init(ip);
        const int64_t d = p.n_embd, kv = int64_t(p.head_dim()) * p.n_head_kv, ff = p.n_ff;
        auto t = [&](std::vector<int64_t> shape) {
            ggml_tensor * x = ggml_new_tensor(ctx_, GGML_TYPE_F32, int(shape.size()), shape.data());
            tensors_.push_back(x);
            return x;
        };
        s.llm.embed_text   = t({d, p.n_text_vocab});
        s.llm.embed_speech = t({d, p.n_speech_embd});
        for (uint32_t i = 0; i < p.n_layer; ++i) {
            LlmLayer L;
            L.attn_norm = t({d});
            L.wq = t({d, d});  L.bq = t({d});
            L.wk = t({d, kv}); L.bk = t({kv});
            L.wv = t({d, kv}); L.bv = t({kv});
            L.wo = t({d, d});
            L.ffn_norm = t({d});
            L.w_gate = t({d, ff}); L.w_up = t({d, ff}); L.w_down = t({ff, d});
            s.llm.layers.push_back(L);
        }
        s.llm.norm = t({d});
        s.llm.head = t({d, p.n_speech_embd});
        buf_ = ggml_backend_alloc_ctx_tensors(ctx_, ggml_backend_dev_init(s.device, nullptr));
        CHECK(buf_);
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (ggml_tensor * x : tensors_) {
            std::vector<float> v(size_t(ggml_nelements(x)));
            const bool norm = x->ne[1] == 1 && x->ne[0] == d && (x == s.llm.norm || is_norm(x));
            for (float & e : v) e = norm ? 1.0f + 0.1f * normal(rng) : normal(rng) / std::sqrt(float(x->ne[0]));
            ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
        }
    }
    ~RandomLlm() {
        ggml_backend_buffer_free(buf_);
        ggml_free(ctx_);
    }

    Shared s;

private:
    bool is_norm(const ggml_tensor * x) const {
        for (const LlmLayer & L : s.llm.layers) if (x == L.attn_norm || x == L.ffn_norm) return true;
        return false;
    }
    ggml_context *             ctx_ = nullptr;
    ggml_backend_buffer_t      buf_ = nullptr;
    std::vector<ggml_tensor *> tensors_;
};

static Params small_params() {
    Params p;
    p.n_layer = 2;
    p.n_embd = 64;
    p.n_head = 4;
    p.n_head_kv = 2;
    p.n_ff = 96;
    p.n_text_vocab = 100;
    p.rope_theta = 10000.0f;
    p.rms_norm_eps = 1e-6f;
    p.speech_vocab_size = 60;
    p.n_speech_embd = 64;
    p.sos_id = 60;
    p.task_id = 62;
    p.end_of_prompt_id = 99;
    p.min_token_text_ratio = 2.0f;
    p.max_token_text_ratio = 6.0f;
    p.top_p = 0.8f;
    p.top_k = 25;
    p.win_size = 10;
    p.tau_r = 0.1f;
    return p;
}

// One request's steps: prefill chunks of the given sizes, then decode steps until the end.
struct Script {
    int                  slot;
    std::vector<int32_t> units;
    std::vector<int>     chunks;
};

struct Result {
    std::vector<int32_t> tokens;
    std::vector<float>   prompt_logits; // after the last prefill chunk
};

// Runs the requests together: each step batches every request's next prefill chunk or
// decode step, as the omni scheduler does (decode items first).
static std::vector<Result> run(Llm & llm, int32_t speech_vocab, const std::vector<Script> & scripts) {
    struct State { size_t chunk = 0, used = 0; bool done = false; };
    std::vector<State> st(scripts.size());
    std::vector<Result> out(scripts.size());
    for (int step = 0; step < 1000; ++step) {
        ScheduleBatch batch;
        std::vector<StagePayload> inputs;
        std::vector<size_t> who;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t r = 0; r < scripts.size(); ++r) {
                if (st[r].done) continue;
                const bool prefill = st[r].chunk < scripts[r].chunks.size();
                if (prefill != (pass == 1)) continue;
                StagePayload in;
                if (prefill) {
                    const int n = scripts[r].chunks[st[r].chunk];
                    in.tokens.assign(scripts[r].units.begin() + std::ptrdiff_t(st[r].used),
                                     scripts[r].units.begin() + std::ptrdiff_t(st[r].used + size_t(n)));
                    batch.items.push_back({RequestId(r), scripts[r].slot, Phase::Prefill, int64_t(st[r].used), n});
                    st[r].used += size_t(n);
                    st[r].chunk++;
                } else {
                    batch.items.push_back({RequestId(r), scripts[r].slot, Phase::Decode, 0, 1});
                }
                inputs.push_back(std::move(in));
                who.push_back(r);
            }
        }
        if (batch.items.empty()) return out;
        const std::vector<int32_t> got = llm.forward(batch, inputs);
        CHECK(got.size() == batch.items.size());
        for (size_t i = 0; i < got.size(); ++i) {
            const size_t r = who[i];
            if (batch.items[i].phase == Phase::Prefill) {
                CHECK(got[i] == -1);
                if (st[r].chunk == scripts[r].chunks.size()) out[r].prompt_logits = llm.logits(scripts[r].slot);
            } else if (got[i] == Llm::kEnd) {
                st[r].done = true;
            } else {
                CHECK(got[i] >= 0 && got[i] < speech_vocab);
                out[r].tokens.push_back(got[i]);
            }
        }
    }
    CHECK(false);
    return out;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size() && !a.empty());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
    return m;
}

static void test_small_llm() {
    const Params p = small_params();
    RandomLlm model(p);
    GraphRunner gr(model.s.device, 1);
    Llm llm(model.s, gr, 4);
    const int32_t V = int32_t(p.speech_vocab_size);
    llm.set_greedy(true);

    // header (3 text tokens to speak), sos, 8 text tokens, task_id, 4 prompt speech tokens
    const std::vector<int32_t> a = {3, LlmInput::speech(p, 60), 5, 17, 42, 99, 7, 8, 9, 10, LlmInput::speech(p, 62),
                                    LlmInput::speech(p, 1), LlmInput::speech(p, 2), LlmInput::speech(p, 3), LlmInput::speech(p, 4)};
    const std::vector<int32_t> b = {2, LlmInput::speech(p, 60), 11, 12, 99, 13, LlmInput::speech(p, 62)};

    const Result whole = run(llm, V, {{0, a, {int(a.size())}}})[0];
    CHECK(!whole.tokens.empty());
    CHECK(whole.tokens.size() <= 18); // max_len = 3 * 6

    // the same prompt in chunks, in another slot whose previous request is reset
    llm.reset_slot(1);
    const Result chunked = run(llm, V, {{1, a, {1, 5, 4, 5}}})[0];
    CHECK(max_diff(whole.prompt_logits, chunked.prompt_logits) < 1e-4);
    CHECK(chunked.tokens == whole.tokens);

    // b alone, then a and b batched: b prefills while a decodes
    llm.reset_slot(2);
    const Result b_alone = run(llm, V, {{2, b, {int(b.size())}}})[0];
    llm.reset_slot(0);
    llm.reset_slot(3);
    const std::vector<Result> both = run(llm, V, {{0, a, {int(a.size())}}, {3, b, {2, 2, 3}}});
    CHECK(both[0].tokens == whole.tokens);
    CHECK(both[1].tokens == b_alone.tokens);
    CHECK(max_diff(both[1].prompt_logits, b_alone.prompt_logits) < 1e-4);

    // a prompt longer than the context fails the request
    llm.reset_slot(0);
    std::vector<int32_t> big(size_t(Llm::kMaxContext) + 2, 5);
    big[0] = 1;
    bool threw = false;
    try {
        run(llm, V, {{0, big, {int(big.size())}}});
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);

    // sampling: the same seed gives the same tokens
    llm.set_greedy(false);
    llm.reset_slot(0);
    llm.seed(0, 42);
    const Result s1 = run(llm, V, {{0, a, {int(a.size())}}})[0];
    llm.reset_slot(0);
    llm.seed(0, 42);
    const Result s2 = run(llm, V, {{0, a, {int(a.size())}}})[0];
    CHECK(s1.tokens == s2.tokens);
}

// A made-up byte-level vocabulary: every byte, the merges given, two special tokens.
static void test_tokenizer() {
    Shared s;
    // GPT-2's byte -> character map, as the frontend applies it
    std::vector<std::string> chars(256);
    for (int b = 0, extra = 256; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const int cp = printable ? b : extra++;
        chars[size_t(b)] = cp < 0x80 ? std::string(1, char(cp))
                                     : std::string{char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))};
    }
    auto add = [&](const std::string & t) {
        s.vocab.ids.emplace(t, int32_t(s.vocab.tokens.size()));
        s.vocab.tokens.push_back(t);
    };
    for (const std::string & c : chars) add(c);
    const std::string sp = chars[' '], nl = chars['\n'];
    for (const std::string & m : {std::string("a b"), std::string("b c"), sp + " " + sp, nl + " " + nl, std::string("1 2"), std::string("I '")}) {
        s.vocab.merges.emplace(m, int32_t(s.vocab.merges.size()));
        const auto cut = m.find(' ');
        if (!s.vocab.ids.count(m.substr(0, cut) + m.substr(cut + 1))) add(m.substr(0, cut) + m.substr(cut + 1));
    }
    add("<|endofprompt|>");
    add("<|end");
    s.vocab.specials = {{"<|endofprompt|>", s.vocab.ids["<|endofprompt|>"]}, {"<|end", s.vocab.ids["<|end"]}};
    const Frontend fe(s);
    auto id = [&](const std::string & t) { return s.vocab.ids.at(t); };
    auto ch = [&](char c) { return id(chars[size_t(static_cast<unsigned char>(c))]); };

    // merges by rank: "a b" first
    CHECK((fe.tokenize("abc") == std::vector<int32_t>{id("ab"), ch('c')}));
    // special tokens whole, the longest first
    CHECK((fe.tokenize("a<|endofprompt|>b<|end") == std::vector<int32_t>{ch('a'), id("<|endofprompt|>"), ch('b'), id("<|end")}));
    // pre-tokenizer pieces, which merges do not cross: "a", " ", " b" (\s+(?!\S) leaves the
    // last space to the word); "\n\n" whole; digits one by one; the contraction apart
    CHECK((fe.tokenize("a  b") == std::vector<int32_t>{ch('a'), ch(' '), ch(' '), ch('b')}));
    CHECK((fe.tokenize("a   ") == std::vector<int32_t>{ch('a'), id(sp + sp), ch(' ')}));
    CHECK((fe.tokenize("a\n\nb") == std::vector<int32_t>{ch('a'), id(nl + nl), ch('b')}));
    CHECK((fe.tokenize("123") == std::vector<int32_t>{ch('1'), ch('2'), ch('3')}));
    CHECK((fe.tokenize("I'm") == std::vector<int32_t>{ch('I'), ch('\''), ch('m')}));
    // the LLM input: header, sos, prompt text, text, task_id, the prompt's speech tokens
    s.p = small_params();
    Speaker voice;
    voice.prompt_text   = {7, 8};
    voice.speech_tokens = {3, 4};
    CHECK((fe.llm_input("ab", voice) ==
           std::vector<int32_t>{1, LlmInput::speech(s.p, 60), 7, 8, id("ab"), LlmInput::speech(s.p, 62),
                                LlmInput::speech(s.p, 3), LlmInput::speech(s.p, 4)}));
}

//
// official checkpoint
//

// "You are a helpful assistant.<|endofprompt|>" + "Hello, this is a short test of the speech
// token model.", tokenized as CosyVoice3's frontend does, in LlmInput units (no prompt speech)
static const std::vector<int32_t> kUnits = {13, 158497, 2610, 525, 264, 10950, 17847, 13, 151646, 9707, 11, 419,
                                            374, 264, 2805, 1273, 315, 279, 8806, 3950, 1614, 13, 158499};

static std::vector<int32_t> reference_greedy() {
    std::vector<int32_t> t = {2532, 4590, 5095, 2151, 2124, 6261, 5856, 5863, 5863};
    t.resize(260, 3676); // then the same token up to max_len = 13 * 20
    return t;
}

// a sequence the reference sampled (ras_sampling, seed 0), fed back one token at a time
static const std::vector<int32_t> kForced = {
    4638, 4818, 2070, 5640, 4930, 5658, 5901, 5865, 3678, 1491, 1492, 1563, 495,  1950, 6540,
    5616, 4971, 1356, 2082, 6318, 6324, 5847, 5054, 5051, 5057, 5903, 5870, 6356, 2274, 330,
    654,  2892, 4590, 6283, 6526, 6543, 4917, 4860, 4971, 570,  682,  2271, 2187, 4642, 5153,
    1217, 498,  2031, 3759, 4860, 4944, 251,  494,  4106, 1424, 166,  2837, 5057, 655,  709};
// argmax of the logits before each of kForced
static const std::vector<int32_t> kForcedArgmax = {
    2532, 4590, 2151, 4230, 5397, 5656, 6144, 5863, 3676, 1489, 1489, 1492, 510,  1788, 6534,
    4971, 4887, 3543, 2055, 6399, 4134, 5955, 5054, 5054, 5054, 5891, 6356, 6356, 4377, 330,
    654,  5079, 4593, 5553, 6283, 5322, 4755, 4860, 2757, 654,  654,  4374, 4374, 4384, 5396,
    1217, 498,  1950, 5919, 4863, 4944, 494,  503,  6271, 2144, 655,  2837, 5027, 655,  708};
// the reference's four largest logits at some of those steps
struct TopLogits { int step; std::pair<int, float> top[4]; };
static const TopLogits kTop[] = {
    {0,  {{2532, 7.3850f}, {2451, 7.2917f}, {2535, 7.2395f}, {4722, 7.0879f}}},
    {1,  {{4590, 8.9542f}, {4509, 8.6049f}, {4510, 7.9956f}, {4591, 7.7429f}}},
    {10, {{1489, 12.6026f}, {1492, 12.2707f}, {1462, 11.9758f}, {1491, 11.9741f}}},
    {30, {{654, 16.6184f}, {681, 16.5565f}, {708, 16.2111f}, {663, 15.8501f}}},
    {59, {{708, 16.4871f}, {709, 15.9277f}, {2652, 15.4472f}, {2895, 15.2868f}}},
};

// texts and the ids CosyVoice3Tokenizer gives them
static const std::pair<const char *, std::vector<int32_t>> kTokenized[] = {
    {"You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
     {2610, 525, 264, 10950, 17847, 13, 151646, 99658, 99317, 56568, 23031, 33447, 26232, 99521, 99190, 9370, 56006,
      35946, 97706, 52801, 119024, 1773}},
    {"Xin chào! Hôm nay trời đẹp quá, 25°C.\n\nNew  line   and 'quotes' I'm we've [breath] 1234 x²",
     {55, 258, 139548, 0, 143958, 308, 352, 130868, 128501, 128459, 11, 220, 17, 20, 30937, 382, 3564, 220, 1555, 256,
      323, 364, 53282, 6, 358, 2776, 582, 3003, 220, 151647, 220, 16, 17, 18, 19, 856, 29456}},
    {"  leading spaces, tabs\tand trailing   ", {220, 6388, 12621, 11, 22398, 52477, 27748, 262}},
};

static void test_checkpoint_frontend(const Shared & s) {
    const Frontend fe(s);
    for (const auto & [text, ids] : kTokenized) CHECK(fe.tokenize(text) == ids);
    // the default voice is the reference prompt: its text tokens are the first text's
    CHECK(!s.speakers.empty());
    CHECK(s.speakers[0].prompt_text == kTokenized[0].second);
    CHECK(s.speakers[0].speech_tokens.size() == 87);
}

// The reference on kForced in the default voice: the flow's mel (finalize, 120 frames),
// mean over the bins of every 12th frame; HiFT's F0 of that mel at the same frames; the
// streaming loop's chunks and the RMS of each 0.2 s of its PCM.
static const float kMelMeans[] = {-5.6129f, -3.4311f, -5.0678f, -4.1494f, -3.0014f,
                                  -5.6812f, -4.6579f, -7.5945f, -4.2230f, -5.5810f};
static const float kF0[] = {192.23f, 315.45f, 207.24f, 381.66f, 249.37f, 0.68f, 291.75f, 1.19f, 200.90f, 229.04f};
static const size_t kChunks[] = {32640, 24960};
static const float kSegmentRms[] = {0.11768f, 0.12000f, 0.06119f, 0.04887f, 0.05206f, 0.08172f,
                                    0.12257f, 0.03815f, 0.05056f, 0.02932f, 0.02535f, 0.02625f};

static void test_checkpoint_vocoder(const Shared & s, GraphRunner & gr) {
    const Params & p = s.p;
    Flow flow(s, gr);
    HiFT hift(s, gr);
    const std::vector<float> mel = flow.inference(s.speakers[0], kForced, true);

    // A call that is not the last starts past the prompt's prefix, whose keys and values the
    // first such call caches and the next reads: the mel of a call over every frame
    CHECK(flow.prefix_frames(s.speakers[0]) == 150); // 87 prompt tokens, 3 of lookahead, chunks of 50 frames
    flow.set_prefix_cache(false);
    const std::vector<float> uncached = flow.inference(s.speakers[0], kForced, false);
    flow.set_prefix_cache(true);
    double prefix_err = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const std::vector<float> part = flow.inference(s.speakers[0], kForced, false);
        CHECK(part.size() == uncached.size());
        for (size_t i = 0; i < part.size() && i < uncached.size(); ++i) prefix_err = std::max(prefix_err, double(std::fabs(part[i] - uncached[i])));
    }
    std::printf("flow from the prompt's prefix on: within %.2e of a call over every frame\n", prefix_err);
    // Mel values up to ~10. Measured 1.4e-3 on the CPU, evenly over the frames: the same sums in
    // another order, ten steps of 22 blocks deep. 0.13 on Metal, whose matrix kernels round to
    // F16, and 0.27 on CUDA (an L4, F16 weights).
    const bool on_cpu = ggml_backend_dev_type(s.device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    CHECK(prefix_err < (on_cpu ? 1e-2 : 0.3));
    const int64_t T = int64_t(mel.size() / p.n_mel);
    CHECK(T == int64_t(kForced.size() * p.token_mel_ratio));
    double mel_err = 0, f0_err = 0;
    const std::vector<float> f0 = hift.f0(mel, T, true);
    CHECK(int64_t(f0.size()) == T);
    for (int k = 0; k < 10; ++k) {
        double mean = 0;
        for (uint32_t b = 0; b < p.n_mel; ++b) mean += mel[size_t(12 * k) * p.n_mel + b];
        mel_err = std::max(mel_err, std::fabs(mean / p.n_mel - kMelMeans[k]));
        // relative, with a floor of 50 Hz: unvoiced frames have an F0 near 0
        f0_err  = std::max(f0_err, std::fabs(double(f0[size_t(12 * k)]) - kF0[k]) / (kF0[k] + 50.0));
    }
    // one sample per frame of F0 and mel against HiFT's PCM: 480 samples a frame
    const std::vector<float> whole = hift.decode(mel, f0, true);
    CHECK(whole.size() == size_t(T * hift.samples_per_frame()));
    // From a frame or a sample on, over that and its context only: the same F0 and samples
    double window_err = 0;
    for (int64_t from : {int64_t(40), int64_t(97)}) {
        const std::vector<float> tail = hift.f0(mel, T, true, from);
        CHECK(int64_t(tail.size()) == T - from);
        for (size_t i = 0; i < tail.size(); ++i) {
            window_err = std::max(window_err, std::fabs(double(tail[i]) - f0[size_t(from) + i]) / (f0[size_t(from) + i] + 50.0));
        }
        const int64_t sample = from * hift.samples_per_frame() + 123;
        const std::vector<float> pcm = hift.decode(mel, f0, true, sample);
        CHECK(pcm.size() == whole.size() - size_t(sample));
        for (size_t i = 0; i < pcm.size(); ++i) window_err = std::max(window_err, std::fabs(double(pcm[i]) - whole[size_t(sample) + i]));
    }
    std::printf("HiFT over %lld frames of context: within %.2e of a call over every frame\n",
                (long long)hift.context_frames(), window_err);
    // Measured 0 on the CPU and Metal, F32 and F16 weights; 6.1e-3 on CUDA (an L4, F16 weights),
    // whose matrix products may take other kernels for the shorter call. The farthest frames
    // of the context weigh little: 27 frames instead of 30 move the CPU's samples by 1.5e-7,
    // just past the bound, and 29 by nothing.
    const bool cuda = std::string(ggml_backend_dev_name(s.device)).rfind("CUDA", 0) == 0;
    CHECK(window_err < (cuda ? 2e-2 : 1e-7));

    // streaming, one token at a time as the LLM gives them
    Token2Wav t2w(s, gr);
    t2w.reset_slot(0, s.speakers[0]);
    std::vector<size_t> chunks;
    std::vector<float>  pcm;
    for (size_t i = 0; i <= kForced.size(); ++i) {
        const std::vector<float> out = t2w.push(0, {i < kForced.size() ? kForced[i] : Token2Wav::kEndOfSpeech});
        if (out.empty()) continue;
        chunks.push_back(out.size());
        pcm.insert(pcm.end(), out.begin(), out.end());
    }
    CHECK(chunks == std::vector<size_t>(std::begin(kChunks), std::end(kChunks)));
    double rms_err = 0;
    for (size_t k = 0; k < std::size(kSegmentRms); ++k) {
        double e = 0;
        for (size_t i = 0; i < 4800; ++i) e += double(pcm[k * 4800 + i]) * pcm[k * 4800 + i];
        rms_err = std::max(rms_err, std::fabs(std::sqrt(e / 4800) - kSegmentRms[k]) / kSegmentRms[k]);
    }

    // A backlog: the tokens come while the vocoder is busy. One flow call takes them in whole
    // chunks of the DiT's mask, so the audio is that of the same tokens one at a time.
    std::vector<int32_t> twice(std::begin(kForced), std::end(kForced));
    twice.insert(twice.end(), std::begin(kForced), std::end(kForced));
    const auto stream = [&](int slot, const std::vector<std::vector<int32_t>> & pushes) {
        t2w.reset_slot(slot, s.speakers[0]);
        std::vector<std::vector<float>> out;
        for (const auto & tokens : pushes) out.push_back(t2w.push(slot, tokens));
        return out;
    };
    std::vector<std::vector<int32_t>> one_by_one;
    for (int32_t t : twice) one_by_one.push_back({t});
    one_by_one.push_back({Token2Wav::kEndOfSpeech});
    std::vector<float> slow, merged;
    size_t slow_first = 0, slow_streamed = 0; // the samples of its first call, and of all but the last
    for (const auto & out : stream(1, one_by_one)) {
        if (slow_first == 0) slow_first = out.size();
        slow_streamed = slow.size();
        slow.insert(slow.end(), out.begin(), out.end());
    }
    const auto backlog = stream(2, {twice, {Token2Wav::kEndOfSpeech}});
    CHECK(backlog[0].size() > slow_first); // more than the first hop in one call
    for (const auto & out : backlog) merged.insert(merged.end(), out.begin(), out.end());
    CHECK(merged.size() == slow.size());
    // Compared where both streams' frames are chunk-causal. Past that, one at a time gets its
    // last tokens from the final call, with full attention, and the energy moves by up to ~20%.
    double merged_err = 0;
    for (size_t k = 0; k + 4800 <= slow_streamed; k += 4800) {
        double e1 = 0, e2 = 0;
        for (size_t i = k; i < k + 4800; ++i) e1 += double(slow[i]) * slow[i], e2 += double(merged[i]) * merged[i];
        merged_err = std::max(merged_err, std::fabs(std::sqrt(e2 / e1) - 1.0));
    }
    CHECK(merged_err < 0.1);

    std::printf("vocoder: mel means within %.3f, F0 within %.1f%%, chunk energy within %.1f%% (%.1f%% in one hop)\n",
                mel_err, 100 * f0_err, 100 * rms_err, 100 * merged_err);
    // Measured on the CPU: 0.000, 0.0%, 1.4%. On Metal 0.010, 3.5%, 5.2%: its matrix kernels
    // round both operands to F16, the mel moves by ~0.6% and F0, which follows the mel
    // closely, by up to 8 Hz. On CUDA (a T4, F16 weights) 0.041, 3.5%, 4.7%.
    CHECK(mel_err < 0.05);
    CHECK(f0_err < 0.06);
    CHECK(rms_err < 0.15);
}

static const char * checkpoint_device() {
    init_backends();
    if (const char * name = std::getenv("VWEDJAT_TEST_COSYVOICE3_DEVICE")) {
        find_device(name); // an unknown name throws
        return name;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) return ggml_backend_dev_name(dev);
    }
    return nullptr;
}

static void test_checkpoint() {
    const char * path = std::getenv("VWEDJAT_TEST_COSYVOICE3");
    if (!path) {
        std::printf("skipped the checkpoint tests (VWEDJAT_TEST_COSYVOICE3 not set)\n");
        return;
    }
    const char * device = checkpoint_device();
    if (!device) {
        std::printf("skipped the checkpoint tests (no GPU; VWEDJAT_TEST_COSYVOICE3_DEVICE=CPU runs them)\n");
        return;
    }
    auto ml = ModelLoader::open(path);
    Shared s;
    std::unique_ptr<Weights> weights;
    load(*ml, find_device(device), s, weights);
    GraphRunner gr(s.device);
    Llm llm(s, gr, 2);
    const int32_t V = int32_t(s.p.speech_vocab_size);

    // greedy: the reference's tokens, to the last one
    llm.set_greedy(true);
    const Result greedy = run(llm, V, {{0, kUnits, {int(kUnits.size())}}})[0];
    CHECK(greedy.tokens == reference_greedy());

    // teacher forcing: the prompt, then kForced as the prompt's speech tokens, one per step
    std::vector<int32_t> units = kUnits;
    for (int32_t t : kForced) units.push_back(LlmInput::speech(s.p, t));
    llm.reset_slot(1);
    double worst = 0;
    size_t step = 0, used = 0;
    std::vector<int> chunks = {int(kUnits.size())};
    chunks.resize(1 + kForced.size(), 1);
    for (int n : chunks) {
        ScheduleBatch batch;
        batch.items.push_back({1, 1, Phase::Prefill, int64_t(used), n});
        StagePayload in;
        in.tokens.assign(units.begin() + std::ptrdiff_t(used), units.begin() + std::ptrdiff_t(used + size_t(n)));
        used += size_t(n);
        llm.forward(batch, {in});
        if (step >= kForcedArgmax.size()) break;
        const std::vector<float> & logits = llm.logits(1);
        const auto best = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        CHECK(best == kForcedArgmax[step]);
        for (const TopLogits & t : kTop) {
            if (size_t(t.step) != step) continue;
            for (const auto & [id, value] : t.top) worst = std::max(worst, double(std::fabs(logits[size_t(id)] - value)));
        }
        ++step;
    }
    CHECK(step == kForcedArgmax.size());
    std::printf("checkpoint on %s: %zu greedy tokens match, logits within %.2e\n", device, greedy.tokens.size(), worst);
    // Logits are ~16 with a spread of 3-5. F32 weights: measured 3.7e-3 on the CPU and 4.8e-3
    // on Metal, the same with an F32 KV cache: summation order, not the cache's F16. F16
    // weights: 7.8e-3 on Metal, 1.3e-2 on CUDA (a T4) and 2.3e-2 (an L4), whose F16 matrix
    // products round the activations to F16 as well.
    const bool f16 = s.llm.layers.front().wq->type != GGML_TYPE_F32;
    CHECK(worst < (f16 ? 3e-2 : 1e-2));

    test_checkpoint_frontend(s);
    test_checkpoint_vocoder(s, gr);
}

int main() {
    test_tokenizer();
    test_small_llm();
    test_checkpoint();
    std::printf("test_cosyvoice3: ok\n");
    return 0;
}
