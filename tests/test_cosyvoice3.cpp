// CosyVoice3 speech-token LLM. Without a checkpoint: a small random Qwen2 on the CPU, whose
// tokens must not depend on how a prompt is split into prefill chunks or on the other
// requests of a batch. With the official weights converted to F32 by
// tools/convert/cosyvoice3_convert.py --dtype f32 (from
// https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512):
//   VWEDJAT_TEST_COSYVOICE3=<the folder or .gguf>
//   VWEDJAT_TEST_COSYVOICE3_DEVICE=<device of `vwedjat devices`> (default: the first GPU; a
//                                   CPU runs it too, in about a minute)
// greedy decoding gives the reference's tokens, and teacher-forced steps its argmax and,
// within a tolerance, its logits. The reference is CosyVoice3LM.inference with argmax
// in place of sampling, run on the same checkpoint.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    // F32 weights; logits are ~16 with a spread of 3-5. Measured 3.7e-3 on the CPU and 4.8e-3
    // on Metal, the same with an F32 KV cache: summation order, not the cache's F16.
    CHECK(worst < 1e-2);
}

int main() {
    test_small_llm();
    test_checkpoint();
    std::printf("test_cosyvoice3: ok\n");
    return 0;
}
