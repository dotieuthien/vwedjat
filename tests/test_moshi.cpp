// Moshi (moshi-s2s-streaming). Without a checkpoint: the delays between the LM's token
// streams, the text of its tokens and how a token is picked. With one, each stage and
// the whole pipeline, greedy, against moshi-ggml run on the same weights and audio:
//
//   VWEDJAT_TEST_MOSHI=<GGUF from tools/convert/moshi_to_gguf.py>
//   VWEDJAT_TEST_MOSHI_REF=<folder>, made with moshi-ggml from GGUFs of the same weights
//   (LM.gguf from its export_gguf.py, MIMI.gguf from its export_mimi_gguf.py):
//     input.f32       mono 24 kHz float32 PCM, whole 1920-sample frames
//     user_codes.txt  moshi-ggml --encode MIMI.gguf < input.f32
//     lm_codes.txt    moshi-ggml LM.gguf < user_codes.txt
//     out.f32         moshi-ggml --audio LM.gguf MIMI.gguf TOKENIZER.model < input.f32 2> /dev/null
//     text.txt        cut -d' ' -f1 lm_codes.txt | moshi-ggml --text TOKENIZER.model
//                     (--audio prints the same text to stderr, mixed with ggml's logs)
//   VWEDJAT_TEST_DEVICE=<device, e.g. CPU>   (default: the first GPU, else the CPU)
//   VWEDJAT_TEST_MOSHI_SAFETENSORS=<folder of kyutai's files and a config.json>: its weights
//     against the GGUF's (the same bytes for the same type, else within a Q8_0 step), then
//     the test above on it (on a GPU: its BF16 LM need not give the Q8_0 reference's codes)
//
// On the CPU, codes and text tokens must match exactly and PCM within kPcmTolerance. On
// a GPU, codes and tokens are only reported, and the decoder's PCM is held to
// kGpuPcmTolerance. On both, the pipeline must give what the stages give one after another.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace vwedjat;
namespace fs = std::filesystem;
using moshi_s2s_streaming::FrameAligner;
using moshi_s2s_streaming::pick_token;
using moshi_s2s_streaming::sample_token;
using moshi_s2s_streaming::Vocab;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

using Tokens = std::vector<int32_t>;

// moshi-ggml (CPU only) and vwedjat run the same ggml ops in the same order
constexpr float kPcmTolerance = 1e-5f;
// Mimi's decoder on a GPU against moshi-ggml on the CPU, from the same tokens
// (6.5e-4 on an RTX 3090)
constexpr float kGpuPcmTolerance = 5e-3f;

constexpr int32_t kTextInit = 32000, kAudioInit = 2048;

static Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens & p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// U[t]: the user's codes of frame t; G[t]: the LM's raw output at step t
static Tokens user_codes(int t) {
    Tokens u;
    for (int k = 0; k < 8; ++k) u.push_back(100 * t + k);
    return u;
}
static Tokens generated(int t) {
    Tokens g{1000 + t};
    for (int k = 0; k < 8; ++k) g.push_back(10 * t + k);
    return g;
}

static void test_frame_aligner() {
    FrameAligner a(8, kTextInit, kAudioInit);
    const Tokens init7(7, kAudioInit);

    // step 0 reads initial tokens only and outputs nothing
    CHECK(a.input(user_codes(0)) == concat({{kTextInit}, Tokens(16, kAudioInit)}));
    CHECK(a.commit(generated(0)).empty());
    CHECK(a.position() == 1);

    // step 1: text and codebook 0 of G[0] and U[1]; codebooks 1.. still initial
    const Tokens g0 = generated(0), g1 = generated(1), g2 = generated(2);
    const Tokens u1 = user_codes(1), u2 = user_codes(2);
    CHECK(a.input(u1) == concat({{g0[0], g0[1]}, init7, {u1[0]}, init7}));
    // output frame 0: text and codebook 0 from G[0], codebooks 1.. from G[1]
    CHECK(a.commit(g1) == concat({{g0[0], g0[1]}, Tokens(g1.begin() + 2, g1.end())}));

    // step 2: every codebook of the raw G[1] (not the aligned frame), U[2][0], U[1][1..]
    CHECK(a.input(u2) == concat({g1, {u2[0]}, Tokens(u1.begin() + 1, u1.end())}));
    CHECK(a.commit(g2) == concat({{g1[0], g1[1]}, Tokens(g2.begin() + 2, g2.end())}));

    // N frames give N - 1 output frames, none holding an initial token
    a.reset();
    CHECK(a.position() == 0);
    bool invalid = false;
    try { a.input(Tokens(8, kAudioInit)); } catch (const std::runtime_error &) { invalid = true; }
    CHECK(invalid);
    int outputs = 0;
    for (int t = 0; t < 10; ++t) {
        a.input(user_codes(t));
        const Tokens out = a.commit(generated(t));
        if (out.empty()) continue;
        ++outputs;
        CHECK(out.size() == 9);
        CHECK(out[0] != kTextInit);
        for (size_t k = 1; k < out.size(); ++k) CHECK(out[k] != kAudioInit);
    }
    CHECK(outputs == 9);

    // reset starts over from initial tokens
    a.reset();
    CHECK(a.input(user_codes(5)) == concat({{kTextInit}, Tokens(16, kAudioInit)}));

    bool threw = false;
    try { a.input(Tokens(7, 0)); } catch (const std::logic_error &) { threw = true; }
    CHECK(threw);
}

static void test_vocab() {
    const Vocab v({"<unk>", "\xe2\x96\x81hello", "\xe2\x96\x81wor\xe2\x96\x81ld", "<pad>", "!"});
    CHECK(v.piece(0).empty() && v.piece(3).empty()); // padding
    CHECK(v.piece(1) == " hello");
    CHECK(v.piece(2) == " wor ld");
    CHECK(v.piece(4) == "!");
    for (int32_t bad : {-1, 5}) {
        bool threw = false;
        try { v.piece(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
    }
}

// On VWEDJAT_TEST_DEVICE (default: the first GPU, else the CPU). The logits live on the
// device, as the LM's do: a graph whose only inputs are host inputs runs on the CPU.
static void test_sampling_graph() {
    const char * device = std::getenv("VWEDJAT_TEST_DEVICE");
    GraphRunner gr(find_device(device ? device : ""), 2);
    std::printf("sampling graph on %s\n", ggml_backend_dev_name(gr.device()));
    ggml_backend_buffer_type_t on_device = ggml_backend_dev_buffer_type(gr.device());
    const auto sample_batch = [&](const std::vector<float> & logits, float temp, int k, const float * draw, int n) {
        moshi_s2s_streaming::StateBuffer held(1);
        auto * x = ggml_new_tensor_2d(held.ctx(), GGML_TYPE_F32, int64_t(logits.size()) / n, n);
        held.allocate(gr.device(), "the test logits");
        ggml_backend_tensor_set(x, logits.data(), 0, ggml_nbytes(x));

        auto * ctx = gr.begin();
        auto * u = draw ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n) : nullptr;
        if (u) ggml_set_input(u);
        auto * token = sample_token(ctx, x, u, temp, k);
        CHECK(token->type == GGML_TYPE_I32 && ggml_is_vector(token) && token->ne[0] == n);
        ggml_set_output(token);
        auto * gf = gr.graph(token);
        gr.alloc(gf);
        int top_k_ops = 0;
        // every op ran on the device, none fell back to the CPU
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            CHECK(node->buffer && ggml_backend_buffer_get_type(node->buffer) == on_device);
            if (node->op == GGML_OP_TOP_K) ++top_k_ops;
        }
        CHECK(top_k_ops == (draw && temp > 0 && k >= 2 ? 1 : 0));
        if (u && u->buffer) ggml_backend_tensor_set(u, draw, 0, ggml_nbytes(u));
        gr.compute(gf);
        std::vector<int32_t> ids(n);
        ggml_backend_tensor_get(token, ids.data(), 0, ggml_nbytes(token));
        return ids;
    };
    const auto sample = [&](const std::vector<float> & logits, float temp, int k, const float * draw) {
        return sample_batch(logits, temp, k, draw, 1).front();
    };

    const std::vector<float> logits{2, -1, 3, 1};
    const float zero = 0, mid = 0.8f, last = std::nextafter(1.0f, 0.0f);
    CHECK(sample(logits, 1, 3, nullptr) == 2);
    CHECK(sample(logits, 1, 1, &last) == 2);
    CHECK(sample(logits, 0, 3, &last) == 2);
    CHECK(sample(logits, 1, 2, &zero) == 2);
    CHECK(sample(logits, 1, 2, &mid) == 0);
    CHECK(sample(logits, 0.5f, 2, &mid) == 2);
    CHECK(sample(logits, 1, 3, &last) == 3);
    CHECK(sample(logits, 1, 100, &last) == 1);

    // Different vocab orders and draws must both follow their own row.
    const std::vector<float> pair{2, -1, 3, 1, 1, 3, -1, 2};
    const float draws[] = {zero, mid};
    CHECK(sample_batch(pair, 1, 2, draws, 2) == std::vector<int32_t>({2, 3}));
    CHECK(sample_batch(pair, 1, 2, nullptr, 2) == std::vector<int32_t>({2, 1}));

    // At an exact CDF boundary the next interval wins, regardless of tie ordering.
    const float half = 0.5f;
    CHECK(sample({0, 0}, 1, 2, &zero) != sample({0, 0}, 1, 2, &half));

    // Exercise both head settings with unique logits and the same RNG stream.
    std::vector<float> audio(2048);
    for (int i = 0; i < 2048; ++i) audio[i] = float((i * 37) % 2048) / 256;
    for (int k : {25, 250}) {
        const float temp = k == 25 ? 0.7f : 0.8f;
        std::vector<float> both(audio);
        both.insert(both.end(), audio.rbegin(), audio.rend());
        const auto sampled = sample_batch(both, temp, k, draws, 2);
        CHECK(sampled[0] == sample(audio, temp, k, &zero));
        CHECK(sampled[1] == sample(std::vector<float>(audio.rbegin(), audio.rend()), temp, k, &mid));
        std::mt19937_64 host(7), graph(7);
        for (int i = 0; i < 16; ++i) {
            const float u = float(graph() >> 40) * 0x1.0p-24f;
            CHECK(sample(audio, temp, k, &u) == pick_token(audio.data(), int(audio.size()), temp, k, &host));
        }
    }
}

// Count and total seconds of a span recorded under model "moshi-test".
struct SpanTotal {
    uint64_t n   = 0;
    double   sum = 0;
};
static SpanTotal span_total(const std::string & span) {
    SpanTotal t;
    for (const metrics::Sample & s : metrics::snapshot()) {
        if (s.name != "vwedjat_model_span_seconds") continue;
        bool model = false, name = false;
        for (const auto & [k, v] : s.labels) {
            model |= k == "model" && v == "moshi-test";
            name  |= k == "span" && v == span;
        }
        if (!model || !name) continue;
        for (uint64_t c : s.counts) t.n += c;
        t.sum += s.sum;
    }
    return t;
}

static const char * const kPhases[] = {"build", "alloc", "upload", "compute", "read"};

// Tiny LM with all eight codebooks. Nonzero attention exercises cache writes
// between codebooks and across frames, including a wrap of the temporal ring.
static void test_lm_frame() {
    using namespace moshi_s2s_streaming;
    Shared s;
    auto & p = s.p;
    p.dim = p.dep_dim = 8;
    p.n_heads = p.dep_heads = 1;
    p.n_layers = p.dep_layers = 1;
    p.context = 2;
    p.dep_q = 8;
    p.n_q = 16;
    p.card = 11;
    p.text_card = 13;
    s.device = find_device("CPU");
    GraphRunner gr(s.device, 2);
    StateBuffer weights(128);
    std::vector<ggml_tensor *> tensors;
    auto matrix = [&](int rows, int cols) {
        auto * t = ggml_new_tensor_2d(weights.ctx(), GGML_TYPE_F32, rows, cols);
        tensors.push_back(t);
        return t;
    };
    auto layer = [&]() {
        return LayerWeights{matrix(8, 1), matrix(8, 24), matrix(8, 8), matrix(8, 1), matrix(8, 16), matrix(8, 8)};
    };
    auto & w = s.lm;
    w.text_emb = matrix(8, 14);
    w.text_linear = matrix(8, 13);
    w.out_norm = matrix(8, 1);
    for (uint32_t i = 0; i < p.n_q; ++i) w.emb.push_back(matrix(8, 12));
    w.layers.push_back(layer());
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        w.steps.push_back({matrix(8, 8), matrix(8, 11), matrix(8, i ? 12 : 14), {layer()}});
    }
    weights.allocate(s.device, "test LM");
    std::mt19937_64 init(17);
    for (auto * t : tensors) {
        std::vector<float> data(size_t(ggml_nelements(t)));
        for (float & v : data) v = float(int(init() % 101) - 50) / 100;
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }

    const std::vector<int32_t> best{8, 2, 0, 7, 0, 9, 3, 10, 7};
    const std::vector<std::vector<int32_t>> sampled{
        {8, 10, 6, 1, 7, 1, 9, 2, 6},
        {11, 2, 0, 9, 6, 5, 10, 2, 9},
        {0, 2, 5, 10, 6, 2, 3, 8, 4},
    };
    metrics::set_thread_labels("moshi-test", "lm");
    const SpanTotal step0 = span_total("moshi_lm");
    std::vector<SpanTotal> phase0;
    for (const char * phase : kPhases) phase0.push_back(span_total(phase));
    for (bool greedy : {true, false}) {
        s.sampling.greedy = greedy;
        Lm lm(s, gr, 1);
        std::mt19937_64 rng(43), expected(43);
        std::vector<int32_t> input(size_t(p.n_inputs()), 0);
        for (int pos = 0; pos < 3; ++pos) {
            auto frame = lm.step(0, pos, input, rng);
            CHECK(frame == (greedy ? best : sampled[size_t(pos)]));
            if (!greedy) expected.discard(p.n_outputs());
            CHECK(rng == expected);
            std::copy(frame.begin(), frame.end(), input.begin());
        }
    }
    // Every step timed each of its phases once, within the step's own span.
    const SpanTotal step1 = span_total("moshi_lm");
    CHECK(step1.n - step0.n == 6);
    double phases = 0;
    for (size_t i = 0; i < std::size(kPhases); ++i) {
        const SpanTotal t = span_total(kPhases[i]);
        CHECK(t.n - phase0[i].n == 6);
        phases += t.sum - phase0[i].sum;
    }
    CHECK(phases <= step1.sum - step0.sum);

    // Compare staggered and reordered batches to independent steps.
    // The context is two positions, so each long stream wraps several times.
    for (bool greedy : {true, false}) {
        s.sampling.greedy = greedy;
        Lm lm(s, gr, 4), reference(s, gr, 4);
        std::vector<std::mt19937_64> rng, serial;
        for (int i = 0; i < 4; ++i) rng.emplace_back(43 + i);
        serial = rng;
        int pos[4] = {};
        for (const auto & group : std::vector<std::vector<int>>{{0}, {0, 1}, {3, 2, 1, 0}, {0, 1, 2, 3}, {1, 0}, {0, 3}}) {
            std::vector<Lm::Input> rows;
            std::vector<Tokens> want(4);
            for (int slot : group) {
                Tokens tokens(p.n_inputs(), (pos[slot] + slot) % 10);
                want[slot] = reference.step(slot, pos[slot], tokens, serial[slot]);
                rows.push_back({{slot, pos[slot]++}, tokens, &rng[slot]});
            }
            const auto before = span_total("compute").n;
            const auto got = lm.step_batch(rows);
            CHECK(span_total("compute").n == before + 1);
            for (size_t b = 0; b < rows.size(); ++b) CHECK(got[b] == want[rows[b].row.slot]);
            CHECK(rng == serial);
        }
    }

    // Kyutai's checkpoint packs the DepFormer attention of every step into one matrix
    // per layer: the same values, read through each step's rows, give the same frames.
    {
        Shared packed = s;
        StateBuffer packed_weights(4);
        const int64_t dep = p.dep_dim, n = p.dep_q;
        ggml_tensor * in_proj  = ggml_new_tensor_2d(packed_weights.ctx(), GGML_TYPE_F32, dep, n * 3 * dep);
        ggml_tensor * out_proj = ggml_new_tensor_2d(packed_weights.ctx(), GGML_TYPE_F32, dep, n * dep);
        packed_weights.allocate(s.device, "packed DepFormer attention");
        for (int64_t i = 0; i < n; ++i) {
            LayerWeights & l = packed.lm.steps[size_t(i)].layers[0];
            for (auto [from, to, row] : {std::tuple{l.in_proj, in_proj, i * 3 * dep}, std::tuple{l.out_proj, out_proj, i * dep}}) {
                std::vector<float> data(size_t(ggml_nelements(from)));
                ggml_backend_tensor_get(from, data.data(), 0, ggml_nbytes(from));
                ggml_backend_tensor_set(to, data.data(), size_t(row) * to->nb[1], ggml_nbytes(from));
            }
            l.in_proj = in_proj;
            l.out_proj = out_proj;
            l.in_row = i * 3 * dep;
            l.out_row = i * dep;
        }
        packed.sampling.greedy = true;
        Lm lm(packed, gr, 1);
        std::mt19937_64 rng(43);
        CHECK(lm.step(0, 0, std::vector<int32_t>(size_t(p.n_inputs()), 0), rng) == best);
    }

    metrics::set_thread_labels("", "");
}

// Simulate a full 3000-position ring and a new session in the same graph.
// Zero queries give uniform attention, so overwriting one value has a known mean.
static void test_attention_wrap() {
    using namespace moshi_s2s_streaming;
    const char * name = std::getenv("VWEDJAT_TEST_DEVICE");
    auto device = find_device(name ? name : "");
    GraphRunner gr(device, 2);
    StateBuffer buffer(2);
    auto cache = KvCache::create(buffer.ctx(), 1, 2, 1, 3000, 2);
    buffer.allocate(device, "attention test");
    std::vector<float> values(2 * 3000 * 2, 1.0f);
    ggml_backend_tensor_set(cache.v[0], values.data(), 0, values.size() * sizeof(float));
    auto * ctx = gr.begin();
    GraphInputs in;
    auto * qkv = ggml_reshape_2d(ctx, in.f32(ctx, {0, 0, 0, 0, 7, 9, 0, 0, 0, 0, 3001, 6001}), 6, 2);
    AttentionBatch batch(ctx, in, cache, {{1, 0}, {0, 3000}}, /*rope=*/true);
    auto * out = attention(ctx, qkv, cache, 0, batch);
    ggml_set_output(out);
    auto * gf = gr.graph(out);
    int writes = 0, softmax = 0, products = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const auto op = ggml_graph_node(gf, i)->op;
        writes += op == GGML_OP_SET_ROWS;
        softmax += op == GGML_OP_SOFT_MAX;
        products += op == GGML_OP_MUL_MAT;
    }
    CHECK(writes == 2 && softmax == 1 && products == 2);
    gr.alloc(gf);
    in.upload();
    gr.compute(gf);
    float result[4];
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    CHECK(result[0] == 7 && result[1] == 9);
    CHECK(std::fabs(result[2] - 2) < 1e-4 && std::fabs(result[3] - 3) < 1e-4);
}

static void test_pick_token() {
    const std::vector<float> l{0.0f, 5.0f, 4.0f, 5.0f, -1.0f};
    const int n = int(l.size());
    std::mt19937_64 rng(1);
    // greedy: the first maximum
    CHECK(pick_token(l.data(), n, 0.8f, 3, nullptr) == 1);
    CHECK(pick_token(l.data(), n, 0.0f, 3, &rng) == 1);
    CHECK(pick_token(l.data(), n, 0.8f, 1, &rng) == 1);

    // top-k 3 keeps ids 1, 3 (5.0) and 2 (4.0), with weights e^(l / temp)
    const auto freq = [&](float temp, int top_k) {
        std::vector<int> count(size_t(n), 0);
        const int draws = 40000;
        for (int i = 0; i < draws; ++i) ++count[size_t(pick_token(l.data(), n, temp, top_k, &rng))];
        std::vector<double> f;
        for (int c : count) f.push_back(double(c) / draws);
        return f;
    };
    const auto near = [](double a, double b) { return std::fabs(a - b) < 0.01; };
    std::vector<double> f = freq(1.0f, 3);
    const double e = std::exp(-1.0); // weight of 4.0 against 5.0
    CHECK(f[0] == 0 && f[4] == 0);
    CHECK(near(f[1], 1 / (2 + e)) && near(f[3], 1 / (2 + e)) && near(f[2], e / (2 + e)));
    f = freq(0.5f, 3); // a lower temperature sharpens: 4.0 against 5.0 weighs e^-2
    CHECK(near(f[2], std::exp(-2.0) / (2 + std::exp(-2.0))));
    f = freq(1.0f, 100); // top_k above n: every id
    CHECK(f[0] > 0 && f[4] > 0);

    // the same seed, the same draws
    std::mt19937_64 a(7), b(7);
    for (int i = 0; i < 100; ++i) CHECK(pick_token(l.data(), n, 1.0f, 5, &a) == pick_token(l.data(), n, 1.0f, 5, &b));

    bool threw = false;
    try { pick_token(l.data(), 0, 1.0f, 5, &rng); } catch (const std::logic_error &) { threw = true; }
    CHECK(threw);
}

// set_sampling refuses a model that is not Moshi
static void test_set_sampling() {
    struct Other : Model {
        const char *   arch() const override { return "other"; }
        Task           task() const override { return Task::ASR; }
        uint32_t       sample_rate() const override { return 16000; }
        std::string    describe() const override { return {}; }
        PipelineConfig pipeline_config() const override { return {}; }
        ModelCapabilities capabilities() const override { return {}; }
        std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override { return nullptr; }
        std::unique_ptr<Scheduler> create_scheduler(const StageConfig &) const override { return nullptr; }
    } other;
    bool threw = false;
    try { moshi_s2s_streaming::set_sampling(other, {}); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
}

//
// with a checkpoint
//

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static std::vector<float> read_f32(const std::string & path) {
    const std::string bytes = read_file(path);
    std::vector<float> out(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.begin() + std::ptrdiff_t(out.size() * sizeof(float)), reinterpret_cast<char *>(out.data()));
    return out;
}

static std::vector<Tokens> read_rows(const std::string & path) {
    std::istringstream in(read_file(path));
    std::vector<Tokens> rows;
    for (std::string line; std::getline(in, line);) {
        std::istringstream row(line);
        Tokens t;
        for (int32_t v; row >> v;) t.push_back(v);
        rows.push_back(t);
    }
    return rows;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// Prints how many frames agree, so a run on another backend shows how far it drifts.
static bool same_rows(const char * what, const std::vector<Tokens> & got, const std::vector<Tokens> & want) {
    CHECK(got.size() == want.size());
    size_t equal = 0, first = got.size();
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i]) ++equal;
        else if (first == got.size()) first = i;
    }
    std::printf("%s: %zu/%zu frames equal", what, equal, got.size());
    if (first < got.size()) std::printf(", the first difference at frame %zu", first);
    std::printf("\n");
    return equal == got.size();
}

static std::vector<StagePayload> token_chunks(const std::vector<Tokens> & rows) {
    std::vector<StagePayload> out(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) out[i].tokens = rows[i];
    return out;
}

// Runs one stage's model runner over `chunks`, one item of one stream per batch.
static std::vector<StagePayload> run_stage(const Model & model, const std::string & name, const std::vector<StagePayload> & chunks) {
    for (const StageConfig & stage : model.pipeline_config().stages) {
        if (stage.name != name) continue;
        const auto runner = model.create_model_runner(stage);
        std::vector<StagePayload> out;
        int64_t pos = 0;
        for (const StagePayload & chunk : chunks) {
            ScheduleBatch batch;
            batch.items.push_back({7, 0, Phase::Prefill, pos, chunk.n_units()});
            pos += chunk.n_units();
            const auto result = runner->run_batch(batch, {chunk});
            CHECK(result.size() == 1 && result[0].id == 7 && !result[0].finished);
            out.push_back(result[0].data);
        }
        return out;
    }
    throw std::runtime_error("no stage " + name);
}

struct Speech {
    std::vector<float> pcm;
    std::string        text;
};

// Streams `pcm` into a session in pieces that do not line up with frames.
static void append(Client & client, const std::string & id, const std::vector<float> & pcm, size_t piece = 1000) {
    for (size_t i = 0; i < pcm.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(pcm.begin() + std::ptrdiff_t(i), pcm.begin() + std::ptrdiff_t(std::min(pcm.size(), i + piece)));
        client.append_session(id, chunk);
    }
}

static Speech receive(Client & client, const std::string & id) {
    Speech out;
    for (;;) {
        const StreamItem item = client.recv(id);
        if (!item.error.empty()) {
            std::fprintf(stderr, "error: %s\n", item.error.c_str());
            CHECK(false);
        }
        out.pcm.insert(out.pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
        out.text += item.data.text;
        if (item.done) return out;
    }
}

// Runs the three stages one after another, each on the previous one's output.
static Speech run_chain(const Model & model, const std::vector<StagePayload> & pcm_chunks) {
    const auto codes   = run_stage(model, "mimi_encoder", pcm_chunks);
    const auto aligned = run_stage(model, "lm", codes);
    CHECK(aligned[0].empty());
    Speech out;
    for (const StagePayload & s : run_stage(model, "mimi_decoder", std::vector<StagePayload>(aligned.begin() + 1, aligned.end()))) {
        out.pcm.insert(out.pcm.end(), s.pcm.begin(), s.pcm.end());
        out.text += s.text;
    }
    return out;
}

// A SentencePiece model as protobuf: a trainer spec, then each piece with a score and a type.
static std::string sentencepiece_model(const std::vector<std::string> & pieces) {
    auto delimited = [](int field, const std::string & bytes) {
        CHECK(bytes.size() < 128);
        return std::string{char(field << 3 | 2), char(bytes.size())} + bytes;
    };
    std::string out = delimited(2, std::string("\x08\x01", 2)); // trainer_spec {model_type: 1}
    for (const std::string & piece : pieces) {
        const std::string score("\x15\x00\x00\x80\xbf", 5); // -1.0f
        out += delimited(1, delimited(1, piece) + score + std::string("\x18\x01", 2));
    }
    return out + delimited(3, ""); // normalizer_spec
}

static void write_file(const fs::path & path, const std::string & bytes) {
    std::ofstream(path, std::ios::binary) << bytes;
}

static void test_sentencepiece(const fs::path & dir) {
    using moshi_s2s_streaming::read_sentencepiece_pieces;
    fs::create_directories(dir);
    const std::vector<std::string> pieces{"<unk>", "\xe2\x96\x81hi", "!", "<pad>"};
    const std::string model = sentencepiece_model(pieces);
    write_file(dir / "ok.model", model);
    CHECK(read_sentencepiece_pieces((dir / "ok.model").string()) == pieces);

    const auto refused = [&](const std::string & name, const std::string & bytes, const std::string & message) {
        write_file(dir / name, bytes);
        try {
            read_sentencepiece_pieces((dir / name).string());
        } catch (const std::runtime_error & e) {
            const std::string what = e.what();
            return what.find(name) != std::string::npos && what.find(message) != std::string::npos;
        }
        return false;
    };
    CHECK(refused("cut.model", model.substr(0, model.size() - 4), "past the end"));
    CHECK(refused("empty.model", "", "no pieces"));
    CHECK(refused("nopiece.model", std::string("\x0a\x02\x18\x01", 4), "without a piece"));
    CHECK(refused("group.model", std::string("\x0b", 1), "wire type 3"));
}

// kyutai's config.json for a Moshi of the GGUF test checkpoint's sizes (test_models)
static std::string kyutai_config(const std::string & change = {}) {
    std::string config = R"({"dim": 256, "text_card": 4, "existing_text_padding_id": 3, "n_q": 16, "dep_q": 8,
        "card": 2048, "num_heads": 4, "num_layers": 2, "hidden_scale": 4.125, "causal": true, "layer_scale": null,
        "context": 3000, "max_period": 10000, "gating": "silu", "norm": "rms_norm_f32", "positional_embedding": "rope",
        "depformer_dim": 128, "depformer_dim_feedforward": 528, "depformer_num_heads": 4, "depformer_num_layers": 1,
        "depformer_multi_linear": true, "depformer_context": 8, "depformer_gating": "silu", "depformer_pos_emb": "none",
        "depformer_weights_per_step": true, "delays": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        "model_type": "moshi", "tokenizer_name": "tok.model")";
    return config + change + "}";
}

static fs::path write_kyutai_dir(const fs::path & dir, const std::string & config) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << config;
    write_file(dir / "tok.model", sentencepiece_model({"<unk>", "\xe2\x96\x81hi", "!", "<pad>"}));
    const std::string header = R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    std::string file;
    for (int i = 0; i < 8; ++i) file += char((header.size() >> (8 * i)) & 0xff);
    write_file(dir / "model.safetensors", file + header + std::string(4, '\0'));
    return dir;
}

static void test_kyutai_config(const fs::path & dir) {
    using namespace moshi_s2s_streaming;
    LoadOptions header_only;
    header_only.weights = false;

    const fs::path ok = write_kyutai_dir(dir / "kyutai", kyutai_config());
    const auto ml = ModelLoader::open(ok.string());
    const Params p = load_params(*ml);
    // the GGUF's moshi.* keys of the same model
    CHECK(p.dim == 256 && p.text_card == 4 && p.card == 2048 && p.n_q == 16 && p.dep_q == 8);
    CHECK(p.n_layers == 2 && p.n_heads == 4 && p.context == 3000 && p.ffn_dim == 704);
    CHECK(p.dep_dim == 128 && p.dep_layers == 1 && p.dep_heads == 4 && p.dep_ffn_dim == 352 && p.acoustic_delay == 1);
    CHECK(load_pieces(*ml).size() == 4);
    const auto model = load_model(ok.string(), header_only);
    CHECK(std::string(model->arch()) == "moshi-s2s-streaming" && model->capabilities().supports(Capability::RealtimeConversation));

    const auto refused = [&](const std::string & name, const std::string & config, const std::string & message) {
        const fs::path folder = write_kyutai_dir(dir / name, config);
        try {
            load_model(folder.string(), header_only);
        } catch (const std::runtime_error & e) {
            const std::string what = e.what();
            if (what.find(message) == std::string::npos) std::fprintf(stderr, "%s: %s\n", name.c_str(), e.what());
            return what.find(message) != std::string::npos;
        }
        return false;
    };
    CHECK(refused("kyutai_gating", kyutai_config(R"(, "gating": "none")"), "config gating is none"));
    CHECK(refused("kyutai_norm", kyutai_config(R"(, "norm": "layer_norm")"), "config norm is layer_norm"));
    CHECK(refused("kyutai_delays", kyutai_config(R"(, "delays": [0, 0, 2, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 2])"),
                  "acoustic_delay 2"));
    CHECK(refused("kyutai_delay", kyutai_config(R"(, "delays": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0])"),
                  "config delays.16 is 0, expected 1"));
    CHECK(refused("kyutai_short", kyutai_config(R"(, "delays": [0, 0, 1])"), "config delays has 3 entries"));
    CHECK(refused("kyutai_vocab", kyutai_config(R"(, "text_card": 5)"), "4 tokenizer pieces"));
    CHECK(refused("kyutai_tokenizer", kyutai_config(R"(, "tokenizer_name": "missing.model")"), "missing.model"));
    // transformers' Moshi has the same model_type, other keys and weights: not this model
    CHECK(refused("transformers", R"({"model_type": "moshi", "hidden_size": 4096})", "no model"));
}

// The weights of a model folder (kyutai's names) against the GGUF's: the LM's in the same
// type byte for byte (the DepFormer's packed attention through each step's rows), else within
// a Q8_0 step; Mimi's, relaid and computed here, against the converter's.
static void test_safetensors_weights(const std::string & gguf, const std::string & folder) {
    using namespace moshi_s2s_streaming;
    const auto a = ModelLoader::open(gguf), b = ModelLoader::open(folder);
    const Params pa = load_params(*a), pb = load_params(*b);
    CHECK(pa.dim == pb.dim && pa.text_card == pb.text_card && pa.card == pb.card && pa.n_q == pb.n_q && pa.dep_q == pb.dep_q);
    CHECK(pa.n_layers == pb.n_layers && pa.n_heads == pb.n_heads && pa.context == pb.context && pa.ffn_dim == pb.ffn_dim);
    CHECK(pa.dep_dim == pb.dep_dim && pa.dep_layers == pb.dep_layers && pa.dep_heads == pb.dep_heads);
    CHECK(pa.dep_ffn_dim == pb.dep_ffn_dim && pa.acoustic_delay == pb.acoustic_delay);
    CHECK(load_pieces(*a) == load_pieces(*b));

    const LmWeights la = LmWeights::declare(*a, pa), lb = LmWeights::declare(*b, pb);
    const MimiWeights ma = MimiWeights::declare(*a), mb = MimiWeights::declare(*b);
    const auto cpu = find_device("CPU");
    const auto wa = a->load(cpu), wb = b->load(cpu);

    // the values of rows first .. first + n of t
    const auto values = [](const ggml_tensor * t, int64_t first, int64_t n) {
        std::vector<uint8_t> raw(size_t(n) * t->nb[1]);
        ggml_backend_tensor_get(t, raw.data(), size_t(first) * t->nb[1], raw.size());
        std::vector<float> out(size_t(n * t->ne[0]));
        if (t->type == GGML_TYPE_F32) std::memcpy(out.data(), raw.data(), raw.size());
        else ggml_get_type_traits(t->type)->to_float(raw.data(), out.data(), int64_t(out.size()));
        return std::make_pair(raw, out);
    };
    size_t exact = 0, close = 0;
    float worst = 0;
    std::string worst_name;
    // tolerance: relative to the largest value, as a quantization step is
    const auto compare = [&](const std::string & name, const ggml_tensor * x, const ggml_tensor * y, int64_t y_row, float tolerance) {
        const int64_t n = x->ne[1] * x->ne[2] * x->ne[3];
        CHECK(x->ne[0] == y->ne[0]);
        const auto [rx, vx] = values(x, 0, n);
        const auto [ry, vy] = values(y, y_row, n);
        if (x->type == y->type && rx == ry) {
            ++exact;
            return;
        }
        float scale = 0, diff = 0;
        for (size_t i = 0; i < vx.size(); ++i) {
            scale = std::max(scale, std::fabs(vx[i]));
            diff = std::max(diff, std::fabs(vx[i] - vy[i]));
        }
        const float rel = scale > 0 ? diff / scale : diff;
        if (rel > worst) worst = rel, worst_name = name;
        if (rel > tolerance) std::fprintf(stderr, "%s: max |gguf - safetensors| %g of max |gguf| %g\n", name.c_str(), double(diff), double(scale));
        CHECK(rel <= tolerance);
        ++close;
    };
    const float lm_tolerance = la.text_emb->type == lb.text_emb->type ? 0.0f : 1.0f / 64;
    const auto layer = [&](const std::string & name, const LayerWeights & x, const LayerWeights & y) {
        compare(name + "norm1", x.norm1, y.norm1, 0, 0.0f);
        compare(name + "in_proj", x.in_proj, y.in_proj, y.in_row, lm_tolerance);
        compare(name + "out_proj", x.out_proj, y.out_proj, y.out_row, lm_tolerance);
        compare(name + "norm2", x.norm2, y.norm2, 0, 0.0f);
        compare(name + "ff_in", x.ff_in, y.ff_in, 0, lm_tolerance);
        compare(name + "ff_out", x.ff_out, y.ff_out, 0, lm_tolerance);
    };
    compare("text_emb", la.text_emb, lb.text_emb, 0, lm_tolerance);
    compare("text_linear", la.text_linear, lb.text_linear, 0, lm_tolerance);
    compare("out_norm", la.out_norm, lb.out_norm, 0, 0.0f);
    for (size_t i = 0; i < la.emb.size(); ++i) compare("emb." + std::to_string(i), la.emb[i], lb.emb[i], 0, lm_tolerance);
    for (size_t i = 0; i < la.layers.size(); ++i) layer("layers." + std::to_string(i) + ".", la.layers[i], lb.layers[i]);
    for (size_t i = 0; i < la.steps.size(); ++i) {
        const std::string step = "steps." + std::to_string(i) + ".";
        compare(step + "linear_in", la.steps[i].linear_in, lb.steps[i].linear_in, 0, lm_tolerance);
        compare(step + "linear_out", la.steps[i].linear_out, lb.steps[i].linear_out, 0, lm_tolerance);
        compare(step + "emb", la.steps[i].emb, lb.steps[i].emb, 0, lm_tolerance);
        for (size_t j = 0; j < la.steps[i].layers.size(); ++j) {
            layer(step + "layers." + std::to_string(j) + ".", la.steps[i].layers[j], lb.steps[i].layers[j]);
        }
    }
    CHECK(ma.tensors.size() == mb.tensors.size());
    for (const auto & [name, x] : ma.tensors) compare("mimi." + name, x, mb.get(name), 0, 1e-6f);
    std::printf("weights: %zu tensors the same, %zu within tolerance (worst %s, %g of its largest value)\n", exact, close,
                worst_name.c_str(), double(worst));
}

// batch_exact: a row computes the same alone as beside another (not BF16 weights on CUDA)
static void test_checkpoint(const std::string & path, const std::string & ref, bool batch_exact = true) {
    LoadOptions opts;
    const char * dev_name = std::getenv("VWEDJAT_TEST_DEVICE");
    if (dev_name) opts.device = dev_name;
    const bool on_cpu = ggml_backend_dev_type(find_device(dev_name ? dev_name : "")) == GGML_BACKEND_DEVICE_TYPE_CPU;
    const auto model = load_model(path, opts);
    moshi_s2s_streaming::Sampling greedy;
    greedy.greedy = true; // as moshi-ggml decodes
    moshi_s2s_streaming::set_sampling(*model, greedy);
    CHECK(std::string(model->arch()) == "moshi-s2s-streaming");
    std::printf("%s\n", model->describe().c_str());

    const std::vector<float> input = read_f32(ref + "/input.f32");
    const std::vector<Tokens> user = read_rows(ref + "/user_codes.txt"), lm = read_rows(ref + "/lm_codes.txt");
    const std::vector<float> out_ref = read_f32(ref + "/out.f32");
    const std::string text_ref = read_file(ref + "/text.txt");
    const size_t frames = input.size() / 1920;
    CHECK(frames >= 2 && input.size() == frames * 1920);
    CHECK(user.size() == frames && lm.size() == frames - 1);

    // Each stage reads the reference's input, so a difference in one stage does not
    // hide how the next one does.
    bool same = true;

    // Each Mimi frame times each phase once.
    metrics::set_thread_labels("moshi-test", "mimi");
    const auto phase_counts = [] {
        std::vector<uint64_t> n;
        for (const char * phase : kPhases) n.push_back(span_total(phase).n);
        return n;
    };
    const auto check_phases = [&](const std::vector<uint64_t> & before, size_t steps) {
        const std::vector<uint64_t> after = phase_counts();
        for (size_t i = 0; i < after.size(); ++i) CHECK(after[i] - before[i] == steps);
    };

    // mimi_encoder: one frame -> the user's 8 codes
    std::vector<StagePayload> chunks(frames);
    for (size_t f = 0; f < frames; ++f) chunks[f].pcm.assign(input.begin() + std::ptrdiff_t(f * 1920), input.begin() + std::ptrdiff_t((f + 1) * 1920));
    std::vector<Tokens> codes;
    std::vector<uint64_t> before = phase_counts();
    for (const StagePayload & c : run_stage(*model, "mimi_encoder", chunks)) codes.push_back(c.tokens);
    check_phases(before, frames);
    same &= same_rows("mimi_encoder codes", codes, user);

    // lm: nothing at the first frame, then each aligned frame
    const auto aligned = run_stage(*model, "lm", token_chunks(user));
    CHECK(aligned[0].empty());
    std::vector<Tokens> lm_out;
    for (size_t f = 1; f < frames; ++f) lm_out.push_back(aligned[f].tokens);
    same &= same_rows("lm tokens", lm_out, lm);

    // mimi_decoder: aligned frame -> PCM and text
    before = phase_counts();
    const auto speech = run_stage(*model, "mimi_decoder", token_chunks(lm));
    check_phases(before, lm.size());
    metrics::set_thread_labels("", "");
    Speech direct;
    for (const StagePayload & s : speech) {
        CHECK(s.pcm.size() == 1920);
        direct.pcm.insert(direct.pcm.end(), s.pcm.begin(), s.pcm.end());
        direct.text += s.text;
    }
    const float diff = max_abs_diff(direct.pcm, out_ref);
    std::printf("mimi_decoder PCM: max |vwedjat - moshi-ggml| = %g over %zu samples\n", double(diff), direct.pcm.size());
    CHECK(direct.text == text_ref);

    Speech chained;
    if (on_cpu) {
        CHECK(same && diff <= kPcmTolerance);
        chained = direct; // every stage gave the reference's output for the reference's input
    } else {
        // A GPU's kernels round differently (its Q8_0 matmuls quantize the activations
        // their own way), which flips a code wherever two are nearly tied: in Mimi's
        // quantizer, and in the LM, which reads its own tokens back, so every frame after
        // a flip differs. Only the decoder, which has no feedback, is held to a tolerance.
        CHECK(diff <= kGpuPcmTolerance);
        chained = run_chain(*model, chunks);
    }

    // Stagger the sessions and alternate row order. Check one graph per
    // nonempty stage batch, including a flush item alongside a live row.
    if (on_cpu) {
        const auto cfg = model->pipeline_config();
        auto encoder = model->create_model_runner(cfg.stages[0]);
        auto language = model->create_model_runner(cfg.stages[1]);
        auto decoder = model->create_model_runner(cfg.stages[2]);
        metrics::set_thread_labels("moshi-test", "batch");
        for (size_t t = 0; t < std::min<size_t>(frames, 5); ++t) {
            ScheduleBatch batch;
            std::vector<StagePayload> audio;
            for (int slot : {int(t % 2), int(1 - t % 2)}) {
                if (t == 0 && slot == 1) continue;
                size_t i = t - slot;
                batch.items.push_back({slot, slot, Phase::Prefill, int64_t(i * 1920), 1920});
                audio.push_back(chunks[i]);
            }
            const auto count = span_total("compute").n;
            const auto enc = encoder->run_batch(batch, audio);
            std::vector<StagePayload> ids;
            for (size_t b = 0; b < batch.items.size(); ++b) {
                auto & item = batch.items[b];
                CHECK(enc[b].data.tokens == user[item.pos / 1920]);
                item.pos = item.pos / 1920 * 8;
                item.n_units = 8;
                ids.push_back(enc[b].data);
            }
            const auto generated = language->run_batch(batch, ids);
            CHECK(span_total("compute").n == count + 2);
            ScheduleBatch ready;
            std::vector<StagePayload> aligned_frames;
            for (size_t b = 0; b < batch.items.size(); ++b) {
                const auto & item = batch.items[b];
                if (!item.pos) {
                    CHECK(generated[b].data.empty());
                    continue;
                }
                const auto i = item.pos / 8 - 1;
                // Masked padding to a longer row changes the float reduction, so a
                // staggered row need not give the reference's greedy tokens. The
                // decoder reads the reference's frame to stay comparable.
                CHECK(generated[b].data.tokens.size() == lm[i].size());
                ready.items.push_back({item.id, item.slot, Phase::Prefill, i * 9, 9});
                StagePayload reference;
                reference.tokens = lm[i];
                aligned_frames.push_back(reference);
            }
            if (ready.empty()) continue;
            const auto dec = decoder->run_batch(ready, aligned_frames);
            CHECK(span_total("compute").n == count + 3);
            for (size_t b = 0; b < ready.items.size(); ++b) {
                const auto i = ready.items[b].pos / 9;
                CHECK(dec[b].data.text == speech[i].text);
                CHECK(max_abs_diff(dec[b].data.pcm, speech[i].pcm) <= kPcmTolerance);
            }
        }
        ScheduleBatch mixed;
        mixed.items = {{1, 1, Phase::Decode, 1920, 1}, {2, 0, Phase::Prefill, 0, 1920}};
        const auto count = span_total("compute").n;
        const auto result = encoder->run_batch(mixed, {{}, chunks[0]});
        CHECK(result[0].finished && result[0].data.empty());
        CHECK(result[1].id == 2 && result[1].data.tokens == user[0]);
        CHECK(span_total("compute").n == count + 1);
        metrics::set_thread_labels("", "");
    }

    // The pipeline: the same, from audio streamed in pieces that do not line up with
    // frames; a tail shorter than a frame is dropped.
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);
    {
        const std::string id = client.open_session();
        std::vector<float> with_tail = input;
        with_tail.resize(input.size() + 700, 0.25f);
        append(client, id, with_tail);
        client.close_session(id);
        const Speech s = receive(client, id);
        CHECK(s.pcm == chained.pcm);
        CHECK(s.text == chained.text);
    }
    // Two streams at once, the second different, keep their state apart; a third
    // stream then takes a slot one of them used and starts from scratch.
    {
        std::vector<float> other(input.rbegin(), input.rend());
        const std::string a = client.open_session(), b = client.open_session();
        for (size_t i = 0; i < input.size(); i += 1500) {
            const size_t end = std::min(input.size(), i + 1500);
            StagePayload pa, pb;
            pa.pcm.assign(input.begin() + std::ptrdiff_t(i), input.begin() + std::ptrdiff_t(end));
            pb.pcm.assign(other.begin() + std::ptrdiff_t(i), other.begin() + std::ptrdiff_t(end));
            client.append_session(a, pa);
            client.append_session(b, pb);
        }
        client.close_session(a);
        client.close_session(b);
        const Speech sa = receive(client, a);
        const Speech sb = receive(client, b);
        if (batch_exact) {
            CHECK(sa.pcm == chained.pcm && sa.text == chained.text);
        } else {
            CHECK(sa.pcm.size() == chained.pcm.size());
        }
        CHECK(sb.pcm.size() == chained.pcm.size() && sb.pcm != chained.pcm); // B is another stream

        const std::string c = client.open_session();
        append(client, c, input, 1920);
        client.close_session(c);
        const Speech sc = receive(client, c);
        CHECK(sc.pcm == chained.pcm && sc.text == chained.text);
    }
    runner.stop();
}

int main(int argc, char ** argv) {
    const fs::path dir = fs::path(argc > 1 ? argv[1] : ".") / "moshi";
    test_frame_aligner();
    test_vocab();
    test_pick_token();
    test_sampling_graph();
    test_lm_frame();
    test_attention_wrap();
    test_set_sampling();
    test_sentencepiece(dir);
    test_kyutai_config(dir);

    const char * path = std::getenv("VWEDJAT_TEST_MOSHI");
    const char * ref  = std::getenv("VWEDJAT_TEST_MOSHI_REF");
    const char * folder = std::getenv("VWEDJAT_TEST_MOSHI_SAFETENSORS");
    if (!path || !ref) {
        std::printf("checkpoint test skipped (set VWEDJAT_TEST_MOSHI and VWEDJAT_TEST_MOSHI_REF)\n");
        return 0;
    }
    init_backends();
    try {
        if (folder) test_safetensors_weights(path, folder);
        test_checkpoint(path, ref);
        // kyutai's LM is BF16, whose CUDA matmuls pick another kernel for two rows than for one
        if (folder) test_checkpoint(folder, ref, /*batch_exact =*/ false);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
