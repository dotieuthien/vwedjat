// ZeroTTS. With a small random checkpoint: the backbone's caches (a segment restarted,
// two slots interleaved, several slots a pass), the tts_engine stage, and text to PCM
// through the three stages. With the real one, the frames of the
// reference for the same ids, voice and draws:
//   VWEDJAT_TEST_ZEROTTS=<zerotts.f32.gguf>           (written by tools/convert/zerotts_to_gguf.py)
//   VWEDJAT_TEST_ZEROTTS_VOICE=<voice.bin>            (n_voice_queries * d_model floats)
//   VWEDJAT_TEST_ZEROTTS_IDS=<ids.txt>                (BPE ids with <bos> and <eot>, separated by spaces)
//   VWEDJAT_TEST_ZEROTTS_FRAMES=<frames.json>         (the reference's frames for these, seed 1234)
//   VWEDJAT_TEST_ZEROTTS_PCM=<frames.pcm>             (optional: those frames decoded by the reference
//                                                      codec, mono float32)
//   VWEDJAT_TEST_DEVICE=<device, e.g. CPU>            (default: the CPU)
// On the CPU the codes must be the reference's exactly, which float weights give
// (quantized weights are expected to draw some codes differently), and the codec's
// samples the reference's within 1e-4 of the peak. A GPU rounds otherwise (AGENTS.md,
// "CUDA rounds otherwise than the CPU"): there the hidden state must be within 2e-3 of the
// CPU's, at most 3% of the draws may differ when every frame starts from the reference's
// (8% with 4 or more slots a pass, which CUDA computes on tensor cores in TF32), and the
// codec's samples must be within 1e-2 of the peak.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include "moss_codec_fixture.hpp"
#include "zerotts_fixture.hpp"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::zerotts_tts_streaming;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1);                                                         \
        }                                                                          \
    } while (0)

//
// a small checkpoint with the real one's keys and tensor names
//

constexpr int kD = 16, kLayers = 2, kFf = 32, kLocalFf = 24, kCodebooks = 3, kCodebookSize = 8, kQueries = 2;
constexpr int kVocab = zerotts_fixture::kVocab;
constexpr int32_t kSilence[kCodebooks] = {5, 0, 7};

struct TinyGguf {
    ggml_context * ctx;
    gguf_context * g;
    uint32_t       seed = 1;

    float next() { // in [-1, 1)
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / float(1 << 23) - 1.0f;
    }
    void add(const std::string & name, std::vector<int64_t> shape, float scale, float offset = 0.0f) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, int(shape.size()), shape.data());
        ggml_set_name(t, name.c_str());
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = offset + scale * next();
        gguf_add_tensor(g, t);
    }
    void norm(const std::string & name) {
        add(name + ".weight", {kD}, 0.1f, 1.0f);
        add(name + ".bias", {kD}, 0.1f);
    }
    void attn(const std::string & prefix) {
        for (const char * m : {"_q", "_k", "_v", "_o"}) add(prefix + m + ".weight", {kD, kD}, 0.5f);
    }
    void ffn(const std::string & layer, int ff) {
        add(layer + ".ffn_up.weight", {kD, ff}, 0.5f);
        add(layer + ".ffn_up.bias", {ff}, 0.1f);
        add(layer + ".ffn_down.weight", {ff, kD}, 0.5f);
        add(layer + ".ffn_down.bias", {kD}, 0.1f);
    }
};

// `full`: with what our converter adds to the backbone, `tokenizer` being its tokenizer.json
static std::string write_tiny_gguf(const fs::path & dir, bool full, const char * tokenizer = zerotts_fixture::kTokenizer) {
    ggml_init_params params = {8 << 20, nullptr, false};
    TinyGguf t{ggml_init(params), gguf_init_empty()};
    gguf_set_val_str (t.g, "general.architecture", "zerotts");
    gguf_set_val_u32 (t.g, "zerotts.d_model", kD);
    gguf_set_val_u32 (t.g, "zerotts.n_heads", 2);
    gguf_set_val_u32 (t.g, "zerotts.n_layers", kLayers);
    gguf_set_val_u32 (t.g, "zerotts.d_ff", kFf);
    gguf_set_val_u32 (t.g, "zerotts.local_n_layers", 1);
    gguf_set_val_u32 (t.g, "zerotts.local_n_heads", 4);
    gguf_set_val_u32 (t.g, "zerotts.local_d_ff", kLocalFf);
    gguf_set_val_u32 (t.g, "zerotts.n_depth", kCodebooks + 1);
    gguf_set_val_u32 (t.g, "zerotts.num_codebooks", kCodebooks);
    gguf_set_val_u32 (t.g, "zerotts.codebook_size", kCodebookSize);
    gguf_set_val_u32 (t.g, "zerotts.vocab_size", kVocab);
    gguf_set_val_u32 (t.g, "zerotts.n_voice_queries", kQueries);
    gguf_set_val_bool(t.g, "zerotts.cross_qk_norm", true);
    gguf_set_val_f32 (t.g, "zerotts.rope_theta", 10000.0f);
    gguf_set_val_f32 (t.g, "zerotts.layer_norm_eps", 1e-5f);
    gguf_set_val_f32 (t.g, "zerotts.qk_norm_eps", 1e-6f);

    t.add("text_embed.weight", {kD, kVocab}, 1.0f);
    t.add("text_mask_embed", {kD}, 1.0f);
    t.norm("text_ln_f");
    t.norm("ln_f");
    t.add("local.depth_embed", {kD, kCodebooks + 1, 1}, 1.0f); // PyTorch [1, n_depth, d_model]
    t.norm("local.ln_f");
    for (int i = 0; i < kLayers; ++i) {
        const std::string txt = "txt." + std::to_string(i), dec = "dec." + std::to_string(i);
        t.norm(txt + ".norm_attn");
        t.attn(txt + ".attn");
        t.norm(txt + ".norm_ffn");
        t.ffn(txt, kFf);
        t.norm(dec + ".norm_self");
        t.attn(dec + ".self");
        t.norm(dec + ".norm_cross");
        t.norm(dec + ".norm_context");
        t.attn(dec + ".cross");
        t.norm(dec + ".norm_ffn");
        t.ffn(dec, kFf);
    }
    t.norm("loc.0.norm_attn");
    t.attn("loc.0.attn");
    t.norm("loc.0.norm_ffn");
    t.ffn("loc.0", kLocalFf);
    for (int k = 0; k < kCodebooks; ++k) {
        t.add("audio_embed." + std::to_string(k) + ".weight", {kD, kCodebookSize + 1}, 1.0f);
        t.add("audio_head." + std::to_string(k) + ".weight", {kD, kCodebookSize}, 1.0f);
    }
    if (full) {
        moss_codec_fixture::set_keys(t.g, "zerotts.", kCodebookSize);
        moss_codec_fixture::add_tensors(t.g, t.ctx, kCodebooks, kCodebookSize);
        gguf_set_val_str(t.g, "tokenizer.huggingface.json", tokenizer);
        const char * voices[] = {"one", "two"};
        gguf_set_arr_str(t.g, "zerotts.voices", voices, 2);
        t.add("voices.one", {kD, kQueries}, 1.0f);
        t.add("voices.two", {kD, kQueries}, 1.0f);
        ggml_tensor * silence = ggml_new_tensor_1d(t.ctx, GGML_TYPE_F32, kCodebooks);
        ggml_set_name(silence, "silence_frame");
        for (int k = 0; k < kCodebooks; ++k) ((float *) silence->data)[k] = float(kSilence[k]);
        gguf_add_tensor(t.g, silence);
    }

    const bool other_tokenizer = std::string(tokenizer) != zerotts_fixture::kTokenizer;
    const std::string path =
        (dir / (!full ? "zerotts_tiny_backbone.gguf" : other_tokenizer ? "zerotts_tiny_tokenizer.gguf" : "zerotts_tiny.gguf")).string();
    CHECK(gguf_write_to_file(t.g, path.c_str(), false));
    gguf_free(t.g);
    ggml_free(t.ctx);
    return path;
}

//
// the backbone
//

struct Loaded {
    Shared                   s;
    std::unique_ptr<Weights> weights;
};

// a checkpoint as the model loads it
static std::unique_ptr<Loaded> load_checkpoint(const std::string & path, ggml_backend_dev_t device) {
    auto ml = ModelLoader::open(path);
    auto l  = std::make_unique<Loaded>();
    load(*ml, device, l->s, l->weights);
    return l;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, double(std::fabs(a[i] - b[i])));
    return diff;
}

// The frames of a segment, with the reference's loop: <eoa> not before frame 4, and the
// frame it is drawn with is the last one. `max_frames` cuts a segment that does not end.
static std::vector<std::vector<int32_t>> generate(Backbone & backbone, int slot, const Params & p, const std::vector<int32_t> & ids,
                                                  const std::vector<float> & voice, uint32_t seed, int max_frames) {
    Rng rng{seed};
    std::vector<std::vector<int32_t>> frames;
    std::vector<float> audio_u(p.num_codebooks);
    backbone.begin(slot, ids, voice.data());
    for (int t = 0; t < max_frames; ++t) {
        const float ctrl_u = rng.next();
        for (float & u : audio_u) u = rng.next();
        std::vector<int32_t> codes(p.num_codebooks);
        const bool eoa = backbone.frame(slot, t < 4, Sampling{}, ctrl_u, audio_u.data(), codes.data());
        for (int32_t c : codes) CHECK(c >= 0 && uint32_t(c) < p.codebook_size);
        frames.push_back(codes);
        if (eoa) break;
        backbone.advance(slot, codes.data());
        CHECK(backbone.n_frames(slot) == t + 1);
    }
    return frames;
}

static void test_backbone(const std::string & path) {
    ggml_backend_dev_t cpu = find_device("CPU");
    auto l = load_checkpoint(path, cpu);
    const Params & p = l->s.p;
    CHECK(p.d_model == kD && p.n_depth == kCodebooks + 1 && p.cross_qk_norm);

    std::vector<float> voice_a(size_t(kD) * kQueries), voice_b(voice_a.size());
    for (size_t i = 0; i < voice_a.size(); ++i) {
        voice_a[i] = std::sin(0.37f * float(i));
        voice_b[i] = std::cos(0.91f * float(i));
    }
    const std::vector<int32_t> text_a = {kBos, 9, 10, 11, 12, 13, kEot}, text_b = {kBos, 14, 15, 9, kEot};

    GraphRunner gr(cpu);
    Backbone backbone(l->s, gr, 2);
    const auto ref = generate(backbone, 0, p, text_a, voice_a, 7, 12);
    CHECK(ref.size() >= 5); // <eoa> is not drawn before frame 4
    const std::vector<float> h_ref = backbone.hidden(0);

    // the same segment again in the slot it ran in, and in another slot: the same frames
    CHECK(generate(backbone, 0, p, text_a, voice_a, 7, 12) == ref);
    CHECK(generate(backbone, 1, p, text_a, voice_a, 7, 12) == ref);

    // the text and the voice both reach the hidden state that predicts frame 0
    auto first_hidden = [&](const std::vector<int32_t> & text, const std::vector<float> & voice) {
        backbone.begin(0, text, voice.data());
        return backbone.hidden(0);
    };
    const std::vector<float> h_a = first_hidden(text_a, voice_a);
    CHECK(h_a.size() == size_t(kD));
    CHECK(first_hidden(text_a, voice_a) == h_a);
    CHECK(first_hidden(text_b, voice_a) != h_a);
    CHECK(first_hidden(text_a, voice_b) != h_a);

    // Segments of several slots begun together, their texts through the text encoder in
    // one pass: each slot's hidden state as when it begins alone, whatever the other
    // segments are, however long, and in whichever order.
    {
        const std::vector<float> h_b = first_hidden(text_b, voice_b);
        const std::vector<int32_t> text_c = {kBos, 9, kEot};
        const std::vector<float> h_c = first_hidden(text_c, voice_a);
        backbone.begin({{0, &text_a, voice_a.data()}, {1, &text_b, voice_b.data()}});
        CHECK(max_abs_diff(backbone.hidden(0), h_a) < 1e-5 && max_abs_diff(backbone.hidden(1), h_b) < 1e-5);
        backbone.begin({{1, &text_c, voice_a.data()}, {0, &text_b, voice_b.data()}});
        CHECK(max_abs_diff(backbone.hidden(1), h_c) < 1e-5 && max_abs_diff(backbone.hidden(0), h_b) < 1e-5);
        bool refused = false; // a slot once
        try {
            backbone.begin({{0, &text_a, voice_a.data()}, {0, &text_b, voice_b.data()}});
        } catch (const std::logic_error &) {
            refused = true;
        }
        CHECK(refused);
        backbone.begin(std::vector<Backbone::Segment>{});                                                     // none: nothing
    }

    // A step takes a range of slots. A slot between two that step rides along, and its own
    // segment goes on as if it had not; slots that are not as far as each other, with
    // texts that are not as long, step together to what each gives alone.
    {
        GraphRunner gr3(cpu);
        Backbone three(l->s, gr3, 3);
        const std::vector<int32_t> text_c = {kBos, 9, kEot};
        std::vector<float> draws(p.num_codebooks, 0.5f);
        struct Alone {
            std::vector<int32_t> frame0, frame1;
            std::vector<float>   h0, h1, h2; // at <soa>, after a frame, after two
        };
        auto alone = [&](int slot, const std::vector<int32_t> & text, const std::vector<float> & voice) {
            Alone a;
            a.frame0.resize(p.num_codebooks);
            a.frame1.resize(p.num_codebooks);
            three.begin(slot, text, voice.data());
            a.h0 = three.hidden(slot);
            three.frame(slot, true, Sampling{}, 0.5f, draws.data(), a.frame0.data());
            three.advance(slot, a.frame0.data());
            a.h1 = three.hidden(slot);
            three.frame(slot, true, Sampling{}, 0.5f, draws.data(), a.frame1.data());
            three.advance(slot, a.frame1.data());
            a.h2 = three.hidden(slot);
            return a;
        };
        const Alone a0 = alone(0, text_a, voice_a), a1 = alone(1, text_b, voice_b), a2 = alone(2, text_c, voice_a);

        for (int pass = 0; pass < 2; ++pass) {
            three.begin(1, text_b, voice_b.data());
            three.advance(1, a1.frame0.data());
            CHECK(three.hidden(1) == a1.h1);
            three.begin({{0, &text_a, voice_a.data()}, {2, &text_c, voice_a.data()}}); // slot 1 between them, in its segment
            CHECK(max_abs_diff(three.hidden(0), a0.h0) < 1e-5 && max_abs_diff(three.hidden(2), a2.h0) < 1e-5);
            if (pass == 0) {
                three.advance({{2, a2.frame0.data()}, {0, a0.frame0.data()}});
                CHECK(max_abs_diff(three.hidden(0), a0.h1) < 1e-5 && max_abs_diff(three.hidden(2), a2.h1) < 1e-5);
                three.advance(1, a1.frame1.data());
                CHECK(three.hidden(1) == a1.h2); // nothing of the steps it rode along with
            } else {
                three.advance({{0, a0.frame0.data()}, {1, a1.frame1.data()}, {2, a2.frame0.data()}}); // slot 1 a position further
                CHECK(max_abs_diff(three.hidden(0), a0.h1) < 1e-5 && max_abs_diff(three.hidden(2), a2.h1) < 1e-5);
                CHECK(max_abs_diff(three.hidden(1), a1.h2) < 1e-5);
            }
        }
    }

    // A voice of the checkpoint by its index: what its latents give, the first time (run,
    // and kept) and after (copied), alone and beside other segments, at <soa> and at the
    // position after a frame, which attends to the voice's positions.
    {
        const std::vector<float> & one = l->s.voices.at(0).latents, & two = l->s.voices.at(1).latents;
        CHECK(one != two);
        std::vector<float> draws(p.num_codebooks, 0.5f);
        std::vector<int32_t> frame(p.num_codebooks);
        auto after_a_frame = [&](int slot) {
            backbone.frame(slot, true, Sampling{}, 0.5f, draws.data(), frame.data());
            backbone.advance(slot, frame.data());
            return backbone.hidden(slot);
        };
        const std::vector<float> h_one = first_hidden(text_a, one), h_one_next = after_a_frame(0);
        const std::vector<float> h_two = first_hidden(text_b, two);
        for (int pass = 0; pass < 2; ++pass) { // run, then copied
            backbone.begin({{0, &text_a, nullptr, 0}});
            CHECK(backbone.hidden(0) == h_one);
            CHECK(after_a_frame(0) == h_one_next);
        }
        backbone.begin({{1, &text_a, nullptr, 0}, {0, &text_b, nullptr, 1}}); // copied beside a first use
        CHECK(max_abs_diff(backbone.hidden(1), h_one) < 1e-5 && max_abs_diff(backbone.hidden(0), h_two) < 1e-5);
        CHECK(max_abs_diff(after_a_frame(1), h_one_next) < 1e-5);
        backbone.begin({{0, &text_b, nullptr, 1}, {1, &text_a, one.data()}}); // copied beside latents
        CHECK(max_abs_diff(backbone.hidden(0), h_two) < 1e-5 && max_abs_diff(backbone.hidden(1), h_one) < 1e-5);

        // latents or a voice of the checkpoint, not both and not neither
        auto refused = [&](const Backbone::Segment & segment) {
            try {
                backbone.begin({segment});
            } catch (const std::logic_error &) {
                return true;
            }
            return false;
        };
        CHECK(refused({0, &text_a, nullptr, 2}));
        CHECK(refused({0, &text_a, one.data(), 0}));
        CHECK(refused({0, &text_a, nullptr, -1}));
    }

    // two slots a frame at a time each: every slot's frames as when it runs alone. The
    // depth decoder's cache is one for all slots, the decoder's caches are a slot's own.
    const auto ref_b = generate(backbone, 1, p, text_b, voice_b, 11, 12);
    Rng rng_a{7}, rng_b{11};
    backbone.begin(0, text_a, voice_a.data());
    backbone.begin(1, text_b, voice_b.data());
    std::vector<float> u(p.num_codebooks);
    std::vector<int32_t> codes(p.num_codebooks);
    for (size_t t = 0; t < std::max(ref.size(), ref_b.size()); ++t) {
        struct { int slot; Rng * rng; const std::vector<std::vector<int32_t>> * want; } runs[] = {{0, &rng_a, &ref}, {1, &rng_b, &ref_b}};
        for (auto & r : runs) {
            if (t >= r.want->size()) continue;
            const float ctrl_u = r.rng->next();
            for (float & x : u) x = r.rng->next();
            const bool eoa = backbone.frame(r.slot, t < 4, Sampling{}, ctrl_u, u.data(), codes.data());
            CHECK(codes == (*r.want)[t]);
            if (t + 1 < r.want->size()) {
                CHECK(!eoa);
                backbone.advance(r.slot, codes.data());
            }
        }
    }

    // The depth decoder for several slots at once: every slot's frames as when it runs
    // alone, at each width (2 slots fill a width, 3 leave a column of 4 unused).
    for (int n_slots : {2, 3}) {
        GraphRunner gr_batched(cpu);
        Backbone batched(l->s, gr_batched, 3, 4);
        struct Run { const std::vector<int32_t> * text; const std::vector<float> * voice; Rng rng; const std::vector<std::vector<int32_t>> * want; };
        std::vector<Run> runs = {{&text_a, &voice_a, Rng{7}, &ref}, {&text_b, &voice_b, Rng{11}, &ref_b}, {&text_a, &voice_a, Rng{7}, &ref}};
        runs.resize(size_t(n_slots));
        for (size_t i = 0; i < runs.size(); ++i) batched.begin(int(i), *runs[i].text, runs[i].voice->data());
        std::vector<std::vector<float>> us(runs.size(), std::vector<float>(p.num_codebooks));
        std::vector<std::vector<int32_t>> out(runs.size(), std::vector<int32_t>(p.num_codebooks));
        for (size_t t = 0;; ++t) {
            std::vector<Backbone::FrameItem> items;
            std::vector<size_t> who;
            for (size_t i = 0; i < runs.size(); ++i) {
                if (t >= runs[i].want->size()) continue; // its segment has ended: the batch goes on without it
                Backbone::FrameItem item{};
                item.slot       = int(i);
                item.forbid_eoa = t < 4;
                item.ctrl_u     = runs[i].rng.next();
                for (float & x : us[i]) x = runs[i].rng.next();
                item.audio_u = us[i].data();
                item.codes   = out[i].data();
                items.push_back(item);
                who.push_back(i);
            }
            if (items.empty()) break;
            batched.frames(items, Sampling{});
            std::vector<Backbone::StepItem> steps; // the slots that go on feed their frames back in one step
            for (size_t j = 0; j < items.size(); ++j) {
                const Run & r = runs[who[j]];
                CHECK(out[who[j]] == (*r.want)[t]);
                CHECK(items[j].eoa == (t + 1 == r.want->size() && r.want->size() < 12));
                if (t + 1 < r.want->size()) steps.push_back({int(who[j]), out[who[j]].data()});
            }
            batched.advance(steps);
            for (const Backbone::StepItem & step : steps) CHECK(batched.n_frames(step.slot) == int(t) + 1);
        }
        // a slot twice in a frame, and more slots than the backbone was built for
        std::vector<Backbone::FrameItem> twice(2);
        batched.begin(0, text_a, voice_a.data());
        for (Backbone::FrameItem & item : twice) item = Backbone::FrameItem{0, true, 0.5f, us[0].data(), out[0].data(), nullptr, false};
        bool threw = false;
        try { batched.frames(twice, Sampling{}); } catch (const std::logic_error &) { threw = true; }
        CHECK(threw);
        std::vector<Backbone::FrameItem> many(5, twice[0]);
        threw = false;
        try { batched.frames(many, Sampling{}); } catch (const std::logic_error &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { batched.advance({{0, out[0].data()}, {0, out[0].data()}}); } catch (const std::logic_error &) { threw = true; }
        CHECK(threw);
    }

    // <eoa> is never drawn while it is forbidden
    backbone.begin(0, text_a, voice_a.data());
    Rng rng{3};
    for (int t = 0; t < 40; ++t) {
        const float ctrl_u = rng.next();
        for (float & x : u) x = rng.next();
        CHECK(!backbone.frame(0, true, Sampling{}, ctrl_u, u.data(), codes.data()));
        backbone.advance(0, codes.data());
    }

    // what begin() and advance() refuse
    auto throws = [](const auto & fn) {
        try {
            fn();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    CHECK(throws([&] { backbone.begin(0, {}, voice_a.data()); }));
    CHECK(throws([&] { backbone.begin(0, std::vector<int32_t>(p.max_text + 1, 9), voice_a.data()); }));
    CHECK(throws([&] { backbone.begin(0, {kBos, int32_t(kVocab), kEot}, voice_a.data()); }));
    CHECK(throws([&] { backbone.begin(2, text_a, voice_a.data()); }));
    backbone.begin(0, text_a, voice_a.data());
    codes.assign(p.num_codebooks, int32_t(kCodebookSize));
    CHECK(throws([&] { backbone.advance(0, codes.data()); }));
}

//
// the tts_engine stage of the model
//

// how often a step of the model code has run (metrics::Span)
static uint64_t span_count(const std::string & span) {
    uint64_t n = 0;
    for (const metrics::Sample & sample : metrics::snapshot()) {
        if (sample.name != "vwedjat_model_span_seconds") continue;
        for (const auto & label : sample.labels) {
            if (label.first != "span" || label.second != span) continue;
            for (uint64_t count : sample.counts) n += count;
        }
    }
    return n;
}

// the preprocessing stage: the written forms are spoken out before the text is cut and tokenized
static void test_preprocessing_stage(const std::string & path) {
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    const PipelineConfig config = model->pipeline_config();
    const StageConfig & stage = config.stages.at(0);
    CHECK(stage.name == "preprocessing");
    const auto runner = model->create_model_runner(stage);

    const Tokenizer    tokenizer(zerotts_fixture::kTokenizer);
    const layers::ZeroTtsViNormalizer normalizer;
    const std::vector<std::string> texts = {"abc 12 cab. bca 3/4.", "abc cab."};
    CHECK(normalizer.normalize(texts[0]) != texts[0] && normalizer.normalize(texts[1]) == texts[1]);
    ScheduleBatch batch;
    std::vector<StagePayload> inputs;
    for (size_t i = 0; i < texts.size(); ++i) {
        StagePayload in;
        in.text = texts[i];
        batch.items.push_back({RequestId(200 + i), int(i), Phase::Prefill, 0, in.n_units()});
        inputs.push_back(std::move(in));
    }
    const std::vector<ModelRunnerOutput> out = runner->run_batch(batch, inputs);
    CHECK(out.size() == 2);
    CHECK(out[0].data.tokens == tokenizer.tokenize(normalizer.normalize(texts[0])));
    CHECK(out[0].data.tokens != tokenizer.tokenize(texts[0])); // the digits are words, not pieces of their own
    CHECK(out[1].data.tokens == tokenizer.tokenize(texts[1]));
}

static void test_tts_engine_stage(const std::string & path) {
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    const PipelineConfig config = model->pipeline_config();
    const StageConfig & stage = config.stages.at(1);
    CHECK(stage.name == "tts_engine");
    const auto runner = model->create_model_runner(stage);

    // two requests: one segment, and two segments
    const std::vector<std::vector<int32_t>> texts = {{kBos, 9, 10, 11, kEot}, {kBos, 12, 13, kEot, kBos, 14, 15, 9, 10, kEot}};
    ScheduleBatch batch;
    std::vector<StagePayload> inputs;
    for (size_t i = 0; i < texts.size(); ++i) {
        StagePayload in;
        in.tokens = texts[i];
        batch.items.push_back({RequestId(100 + i), int(i), Phase::Prefill, 0, in.n_units()});
        inputs.push_back(std::move(in));
    }
    const uint64_t encoded = span_count("text_encoder");
    std::vector<ModelRunnerOutput> out = runner->run_batch(batch, inputs);
    // and its first frame comes with it: a request does not wait a round for it
    CHECK(out.size() == 2 && !out[0].finished && !out[1].finished);
    CHECK(out[0].data.tokens.size() == size_t(kCodebooks) && out[1].data.tokens.size() == size_t(kCodebooks));
    // the first segment of each request is encoded in its prefill, not in a decode step:
    // the two of this batch in one pass of the text encoder
    CHECK(span_count("text_encoder") == encoded + 1);

    // decode: a frame of num_codebooks codes a step, until the last segment's <eoa>
    std::vector<int> frames(texts.size(), 1); // the one of the prefill
    std::vector<bool> finished(texts.size(), false);
    int silences = 0;
    for (int step = 0; step < 4000 && !(finished[0] && finished[1]); ++step) {
        batch.items.clear();
        for (size_t i = 0; i < texts.size(); ++i) {
            if (!finished[i]) batch.items.push_back({RequestId(100 + i), int(i), Phase::Decode, frames[i], 1});
        }
        out = runner->run_batch(batch, std::vector<StagePayload>(batch.items.size()));
        CHECK(out.size() == batch.items.size());
        for (const ModelRunnerOutput & o : out) {
            const size_t i = size_t(o.id - 100);
            const std::vector<int32_t> & codes = o.data.tokens;
            CHECK(o.data.n_units() == int64_t(codes.size()));
            if (codes.size() != size_t(kCodebooks)) {
                // the last frame of a segment that another follows, then 4 frames of silence
                CHECK(i == 1 && !o.finished && silences == 0);
                CHECK(codes.size() == size_t(5 * kCodebooks));
                for (size_t k = size_t(kCodebooks); k < codes.size(); ++k) CHECK(codes[k] == kSilence[k % kCodebooks]);
                ++silences;
            }
            ++frames[i];
            finished[i] = o.finished;
        }
    }
    CHECK(finished[0] && finished[1] && silences == 1);
    CHECK(span_count("text_encoder") == encoded + 2); // and a pass for the second segment, when the first ended
    CHECK(frames[0] >= 5);  // a segment has at least 5 frames
    CHECK(frames[1] >= 10); // two segments

    // a request with no text ends at its first step
    batch.items = {{RequestId(200), 0, Phase::Decode, 0, 1}};
    out = runner->run_batch(batch, std::vector<StagePayload>(1));
    CHECK(out.size() == 1 && out[0].finished && out[0].data.empty());
}

//
// text to PCM through the three stages
//

static void test_pipeline(const std::string & path) {
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    CHECK(model->sample_rate() == uint32_t(moss_codec_fixture::kSampleRate));
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);

    auto submit = [&](const std::string & text) {
        OmniRequest request;
        request.inputs.text = text;
        return client.submit(request);
    };
    auto receive = [&](const std::string & id) {
        std::vector<float> pcm;
        for (;;) {
            const StreamItem item = client.recv(id);
            if (!item.error.empty()) std::fprintf(stderr, "zerotts: %s\n", item.error.c_str());
            CHECK(item.error.empty());
            pcm.insert(pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
            if (item.done) return pcm;
        }
    };
    const size_t frame = size_t(moss_codec_fixture::kFrameSamples);
    auto frames_of = [&](const std::vector<float> & pcm) {
        CHECK(pcm.size() % frame == 0);
        for (float x : pcm) CHECK(std::isfinite(x));
        return pcm.size() / frame;
    };

    // two segments (300 letters): each at least 5 frames, <eoa> not being drawn before the
    // fifth, and the 4 frames of silence between them
    CHECK(frames_of(receive(submit(std::string(150, 'a') + ". " + std::string(150, 'b') + "."))) >= 5 + 4 + 5);
    // nothing to say: no audio, and the request ends
    CHECK(receive(submit("  ")).empty());
    // two requests at once, their frames decoded together
    const std::vector<std::string> ids = {submit("abc ab."), submit("cab.")};
    for (const std::string & id : ids) CHECK(frames_of(receive(id)) >= 5);
    runner.stop();
}

//
// the real checkpoint
//

static std::vector<int32_t> read_ints(const std::string & path) {
    std::ifstream file(path);
    CHECK(file);
    std::stringstream text;
    text << file.rdbuf();
    std::string s = text.str();
    for (char & c : s) {
        if (c == '[' || c == ']' || c == ',') c = ' ';
    }
    std::istringstream in(s);
    std::vector<int32_t> out;
    for (int32_t v; in >> v;) out.push_back(v);
    return out;
}

static void test_reference(const char * gguf, const char * voice_path, const char * ids_path, const char * frames_path) {
    const char * dev_name = std::getenv("VWEDJAT_TEST_DEVICE");
    ggml_backend_dev_t device = find_device(dev_name ? dev_name : "CPU");
    auto l = load_checkpoint(gguf, device);
    const Params & p = l->s.p;

    std::ifstream file(voice_path, std::ios::binary);
    CHECK(file);
    std::vector<float> voice(size_t(p.d_model) * p.n_voice_queries);
    file.read((char *) voice.data(), std::streamsize(voice.size() * sizeof(float)));
    CHECK(size_t(file.gcount()) == voice.size() * sizeof(float));

    const std::vector<int32_t> ids = read_ints(ids_path), want = read_ints(frames_path);
    CHECK(!ids.empty() && !want.empty() && want.size() % p.num_codebooks == 0);

    GraphRunner gr(device);
    Backbone backbone(l->s, gr, 1);
    const size_t K = p.num_codebooks, n_want = want.size() / K;

    // A voice of the checkpoint by its index gives what its latents give, the first time
    // (run, and kept) and after (copied): the same operations on the same device.
    for (size_t v = 0; v < l->s.voices.size(); ++v) {
        backbone.begin(0, ids, l->s.voices[v].latents.data());
        const std::vector<float> by_latents = backbone.hidden(0);
        for (int pass = 0; pass < 2; ++pass) {
            backbone.begin({{0, &ids, nullptr, int(v)}});
            CHECK(backbone.hidden(0) == by_latents);
        }
    }
    std::printf("zerotts: on %s, the %zu voices of the checkpoint by index: the hidden state of their latents\n",
                ggml_backend_dev_name(device), l->s.voices.size());

    // on another device, the CPU beside it: the hidden state after every position
    const bool on_cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    std::unique_ptr<Loaded>      cpu_weights;
    std::unique_ptr<GraphRunner> cpu_gr;
    std::unique_ptr<Backbone>      cpu_backbone;
    if (!on_cpu) {
        cpu_weights = load_checkpoint(gguf, find_device("CPU"));
        cpu_gr      = std::make_unique<GraphRunner>(find_device("CPU"));
        cpu_backbone  = std::make_unique<Backbone>(cpu_weights->s, *cpu_gr, 1);
    }
    double hidden_diff = 0;
    auto compare_hidden = [&] {
        if (!cpu_backbone) return;
        const std::vector<float> & a = backbone.hidden(0), & b = cpu_backbone->hidden(0);
        double diff = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            diff  = std::max(diff, double(std::fabs(a[i] - b[i])));
            scale = std::max(scale, double(std::fabs(b[i])));
        }
        hidden_diff = std::max(hidden_diff, diff / scale);
    };

    // The reference's frames given back frame after frame: every draw then starts from the
    // reference's own history, and a draw that differs does not change the ones after it.
    Rng rng{1234};
    std::vector<float> audio_u(K);
    std::vector<int32_t> codes(K);
    size_t forced_differ = 0;
    backbone.begin(0, ids, voice.data());
    if (cpu_backbone) cpu_backbone->begin(0, ids, voice.data());
    compare_hidden();
    for (size_t t = 0; t < n_want; ++t) {
        const float ctrl_u = rng.next();
        for (float & u : audio_u) u = rng.next();
        const int32_t * frame = want.data() + t * K;
        const bool eoa = backbone.frame(0, t < 4, Sampling{}, ctrl_u, audio_u.data(), codes.data(), frame);
        for (size_t k = 0; k < K; ++k) forced_differ += codes[k] != frame[k];
        forced_differ += eoa != (t + 1 == n_want); // the reference ends on the frame <eoa> is drawn with
        if (t + 1 < n_want) {
            backbone.advance(0, frame);
            if (cpu_backbone) cpu_backbone->advance(0, frame);
            compare_hidden();
        }
    }
    if (cpu_backbone) {
        std::printf("zerotts: on %s the hidden state is within %.1e of the CPU's (largest difference over the largest value), "
                    "over %zu positions\n", ggml_backend_dev_name(device), hidden_diff, n_want);
    }

    // The same with three slots in one pass of the depth decoder (a width of 4, one
    // column unused) and one step of the global decoder, each given the reference's
    // frames: every column draws as the one alone.
    size_t batched_differ = 0;
    {
        const int n_slots = 3;
        GraphRunner gr_batched(device);
        Backbone batched(l->s, gr_batched, n_slots, 4);
        std::vector<Rng> rngs(n_slots, Rng{1234});
        std::vector<std::vector<float>> us(n_slots, std::vector<float>(K));
        std::vector<std::vector<int32_t>> out(n_slots, std::vector<int32_t>(K));
        for (int i = 0; i < n_slots; ++i) batched.begin(i, ids, voice.data());
        for (size_t t = 0; t < n_want; ++t) {
            const int32_t * frame = want.data() + t * K;
            std::vector<Backbone::FrameItem> items(n_slots);
            for (int i = 0; i < n_slots; ++i) {
                const float ctrl_u = rngs[size_t(i)].next();
                for (float & u : us[size_t(i)]) u = rngs[size_t(i)].next();
                items[size_t(i)] = Backbone::FrameItem{i, t < 4, ctrl_u, us[size_t(i)].data(), out[size_t(i)].data(), frame, false};
            }
            batched.frames(items, Sampling{});
            std::vector<Backbone::StepItem> steps;
            for (int i = 0; i < n_slots; ++i) {
                for (size_t k = 0; k < K; ++k) batched_differ += out[size_t(i)][k] != frame[k];
                batched_differ += items[size_t(i)].eoa != (t + 1 == n_want);
                if (t + 1 < n_want) steps.push_back({i, frame});
            }
            batched.advance(steps);
        }
        std::printf("zerotts: on %s, 3 slots a pass and a step: %zu of %zu draws differ from the reference's when given its frames\n",
                    ggml_backend_dev_name(device), batched_differ, 3 * want.size());
    }

    // on its own: the same frames only if no draw differs
    const auto frames = generate(backbone, 0, p, ids, voice, 1234, int(p.max_frames));
    size_t differ = 0;
    for (size_t i = 0; i < std::min(frames.size() * K, want.size()); ++i) differ += frames[i / K][i % K] != want[i];
    std::printf("zerotts: on %s, %zu of %zu draws differ from the reference's when given its frames; on its own %zu frames "
                "(the reference: %zu), %zu codes differ\n",
                ggml_backend_dev_name(device), forced_differ, want.size(), frames.size(), n_want, differ);
    std::fflush(stdout);
    if (on_cpu) {
        CHECK(frames.size() == n_want && differ == 0 && forced_differ == 0 && batched_differ == 0);
    } else {
        // a draw near the edge of two codes falls on the other side; on its own the
        // segment is then another one from that frame on
        CHECK(hidden_diff < 2e-3);
        CHECK(forced_differ * 100 <= 3 * want.size());
        CHECK(batched_differ * 100 <= 8 * 3 * want.size()); // a width of 4
    }
}

// The reference's frames through the codec of a converted GGUF, in the chunks the
// vocoder's scheduler makes (1, 2, 4, 8, then 16 frames), against the reference codec's
// decoding of the whole stream.
static void test_reference_codec(const char * gguf, const char * frames_path, const char * pcm_path) {
    const char * dev_name = std::getenv("VWEDJAT_TEST_DEVICE");
    ggml_backend_dev_t device = find_device(dev_name ? dev_name : "CPU");
    const auto l = load_checkpoint(gguf, device);
    const Params & p = l->s.p;
    const layers::MossCodecParams & cp = l->s.codec;

    const std::vector<int32_t> codes = read_ints(frames_path);
    const size_t K = p.num_codebooks, n_frames = codes.size() / K;
    std::ifstream file(pcm_path, std::ios::binary);
    CHECK(file);
    std::vector<float> want(n_frames * cp.samples_per_frame);
    file.read((char *) want.data(), std::streamsize(want.size() * sizeof(float)));
    CHECK(size_t(file.gcount()) == want.size() * sizeof(float));

    GraphRunner gr(device);
    layers::MossCodecDecoder codec(cp, l->s.codec_weights, gr, 1, 16);
    std::vector<float> pcm;
    for (size_t first = 0, chunk = 1; first < n_frames; chunk = std::min<size_t>(16, chunk * 2)) {
        const size_t n = std::min(chunk, n_frames - first);
        const std::vector<float> part =
            codec.decode(0, std::vector<int32_t>(codes.begin() + std::ptrdiff_t(first * K), codes.begin() + std::ptrdiff_t((first + n) * K)));
        pcm.insert(pcm.end(), part.begin(), part.end());
        first += n;
    }
    CHECK(pcm.size() == want.size());
    double diff = 0, peak = 0, err = 0, power = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
        diff  = std::max(diff, double(std::fabs(pcm[i] - want[i])));
        peak  = std::max(peak, double(std::fabs(want[i])));
        err   += double(pcm[i] - want[i]) * double(pcm[i] - want[i]);
        power += double(want[i]) * double(want[i]);
    }
    std::printf("zerotts: codec, %zu frames on %s: max |difference| %.2e of a peak of %.3f, error %.1f dB below the signal\n",
                n_frames, ggml_backend_dev_name(device), diff, peak, 10.0 * std::log10(power / std::max(err, 1e-30)));
    std::fflush(stdout);
    const double tolerance = (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? 1e-4 : 1e-2) * peak;
    CHECK(diff < tolerance);

    // The same stream on two slots in one call of the codec, as a vocoder batch is
    // decoded: slot 0 in the scheduler's chunks, slot 1 in chunks of 5 frames.
    GraphRunner gr_two(device);
    layers::MossCodecDecoder two(cp, l->s.codec_weights, gr_two, 2, 16);
    std::vector<float> pcm_two[2];
    size_t first_of[2] = {0, 0};
    for (size_t chunk = 1; first_of[0] < n_frames || first_of[1] < n_frames; chunk = std::min<size_t>(16, chunk * 2)) {
        const size_t sizes[2] = {std::min(chunk, n_frames - first_of[0]), std::min<size_t>(5, n_frames - first_of[1])};
        std::vector<int32_t> part[2];
        std::vector<layers::MossCodecDecoder::Chunk> chunks;
        for (int slot = 0; slot < 2; ++slot) {
            if (sizes[slot] == 0) continue;
            part[slot].assign(codes.begin() + std::ptrdiff_t(first_of[slot] * K), codes.begin() + std::ptrdiff_t((first_of[slot] + sizes[slot]) * K));
            chunks.push_back({slot, &part[slot]});
            first_of[slot] += sizes[slot];
        }
        const std::vector<std::vector<float>> out = two.decode(chunks);
        for (size_t j = 0; j < chunks.size(); ++j) {
            pcm_two[chunks[j].slot].insert(pcm_two[chunks[j].slot].end(), out[j].begin(), out[j].end());
        }
    }
    double diff_two = 0;
    for (const std::vector<float> & got : pcm_two) {
        CHECK(got.size() == want.size());
        for (size_t i = 0; i < got.size(); ++i) diff_two = std::max(diff_two, double(std::fabs(got[i] - want[i])));
    }
    std::printf("zerotts: codec, two slots a call on %s: max |difference| %.2e\n", ggml_backend_dev_name(device), diff_two);
    std::fflush(stdout);
    CHECK(diff_two < tolerance);
}

// The limits of the stages against the device's memory: refused when they do not fit
// together, with the largest max_slots that does.
static void test_stage_memory(const std::string & path) {
    const size_t MiB = size_t(1) << 20;
    // 8 x 50 = 400 MiB, and 64 x 30 + 16 x 6 = 2016 MiB: a request of a batch takes 6 MiB more
    const std::vector<StageMemory> stages = {{"tts_engine", 8, 8, 50 * MiB, 0}, {"vocoder", 64, 16, 30 * MiB, 6 * MiB}};
    CHECK(stages[1].bytes() == 2016 * MiB);
    check_stages_fit(stages, 2416 * MiB, "GPU0");
    check_stages_fit({}, 0, "GPU0");
    std::string why;
    try {
        check_stages_fit(stages, 2415 * MiB, "GPU0");
    } catch (const std::runtime_error & e) {
        why = e.what();
    }
    auto has = [&](const char * part) { return why.find(part) != std::string::npos; };
    // sizes in the units of the device's tools: MiB below 1024 of them, GiB with a decimal from there
    CHECK(has("zerotts-tts-streaming") && has("takes 2.4 GiB on GPU0") && has("8 slots of tts_engine 400 MiB"));
    CHECK(has("64 slots of vocoder 2.0 GiB") && has("2.4 GiB are free"));
    // the same slots in both stages: 28 x (50 + 30) + 16 x 6 = 2336 MiB fits, 29 does not
    CHECK(has("--tts.engine.max_slots 28 fits"));
    // fewer slots than the batch: every one of them can be in a batch
    CHECK((StageMemory{"vocoder", 4, 16, 30 * MiB, 6 * MiB}).bytes() == 4 * 36 * MiB);

    // a slot's caches as the stages allocate them: per layer the keys and values of every
    // decoder position and text token, and of the codec's rings
    auto l = load_checkpoint(path, find_device("CPU"));
    const Params & p = l->s.p;
    CHECK(Backbone::slot_bytes(p) == size_t(p.n_layers) * 2 * p.d_model * (p.n_ctx() + p.max_text) * sizeof(float));
    const layers::MossCodecParams & cp = l->s.codec;
    size_t codec = 0;
    for (size_t s = 0; s < cp.stages.size(); ++s) {
        codec += size_t(cp.stages[s].n_layers) * 2 * cp.d_model * (cp.stages[s].context - 1 + 16 * cp.tokens_per_frame(s)) * sizeof(float);
    }
    CHECK(layers::MossCodecDecoder::slot_bytes(cp, 16) == codec && codec > 0);
    CHECK(layers::MossCodecDecoder::slot_bytes(cp, 32) > codec); // a larger chunk, a longer ring
    size_t masks = 0; // of a chunk of 16 frames: a row of the ring for each of its tokens
    for (size_t s = 0; s < cp.stages.size(); ++s) {
        const size_t tokens = 16 * cp.tokens_per_frame(s);
        masks += (cp.stages[s].context - 1 + tokens) * tokens * sizeof(float);
    }
    CHECK(layers::MossCodecDecoder::chunk_bytes(cp, 16) == masks && masks > 0);
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    init_backends();

    const std::string backbone = write_tiny_gguf(dir, false);
    const std::string full = write_tiny_gguf(dir, true);
    test_backbone(full);
    test_stage_memory(full);
    test_preprocessing_stage(full);
    test_tts_engine_stage(full);
    test_pipeline(full);

    // the published GGUF has no tokenizer, voices or codec: refused with its weights
    try {
        LoadOptions opts;
        opts.device = "CPU";
        load_model(backbone, opts);
        CHECK(!"the backbone alone loaded");
    } catch (const std::runtime_error & e) {
        CHECK(std::string(e.what()).find("backbone only") != std::string::npos);
    }
    // a tokenizer the Tokenizer does not implement is refused when the checkpoint loads,
    // with the key it is under
    try {
        LoadOptions opts;
        opts.device = "CPU";
        load_model(write_tiny_gguf(dir, true, R"({"model": {"type": "WordPiece"}})"), opts);
        CHECK(!"another tokenizer loaded");
    } catch (const std::runtime_error & e) {
        CHECK(std::string(e.what()).find("tokenizer.huggingface.json") != std::string::npos);
    }

    const char * gguf   = std::getenv("VWEDJAT_TEST_ZEROTTS");
    const char * voice  = std::getenv("VWEDJAT_TEST_ZEROTTS_VOICE");
    const char * ids    = std::getenv("VWEDJAT_TEST_ZEROTTS_IDS");
    const char * frames = std::getenv("VWEDJAT_TEST_ZEROTTS_FRAMES");
    if (gguf && voice && ids && frames) {
        if (const char * pcm = std::getenv("VWEDJAT_TEST_ZEROTTS_PCM")) test_reference_codec(gguf, frames, pcm);
        test_reference(gguf, voice, ids, frames);
    } else {
        std::printf("zerotts: reference frames skipped (VWEDJAT_TEST_ZEROTTS, _VOICE, _IDS, _FRAMES)\n");
    }
    std::printf("test_zerotts: ok\n");
    return 0;
}
