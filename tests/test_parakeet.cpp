// Parakeet TDT (offline FastConformer + TDT head): the TDT search rule, the feature
// normalization, the relative shift, the folded BatchNorm and, on a tiny checkpoint with
// random weights written here, the model itself on the CPU: an utterance in a padded batch
// against the utterance alone, the pipeline against the networks called directly, and the
// batches of the encoder's scheduler.
//
// With a real checkpoint (nvidia/parakeet-tdt-0.6b-v3):
//   VWEDJAT_TEST_PARAKEET=<the .gguf>
//   VWEDJAT_TEST_PARAKEET_SAFETENSORS=<folder with model.safetensors, config.json,
//                                      processor_config.json and tokenizer.json>
//   VWEDJAT_TEST_PARAKEET_WAV=<16 kHz mono WAV>
//   VWEDJAT_TEST_PARAKEET_DEVICE=<device of `vwedjat devices`> for the tests that run the model
// every weight of the two formats is compared, and on a GPU (the first one, or the one
// named; skipped without) the WAV is transcribed by each checkpoint given: alone and in a
// batch with shorter cuts of itself, which must give the same tokens, and through the
// pipeline, which with VWEDJAT_TEST_PARAKEET_TEXT=<expected transcript> must match it.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"
#include "models/parakeet_tdt_asr_offline/parakeet_tdt_asr_offline.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio.hpp"
#endif

#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::parakeet_tdt_asr_offline;
namespace fs = std::filesystem;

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
    return scale > 0 ? diff / scale : diff;
}

// The search moves by the predicted duration; a blank always moves, and a token that
// does not is allowed max_symbols times at a frame.
static void test_tdt_step() {
    const int32_t blank = 9;
    TdtCursor c;
    CHECK(tdt_step(c, 3, 2, blank, 10) && c.t == 2 && c.symbols == 0);  // a token of 2 frames
    CHECK(!tdt_step(c, blank, 4, blank, 10) && c.t == 6);               // a blank of 4
    CHECK(!tdt_step(c, blank, 0, blank, 10) && c.t == 7);               // a blank that stays moves on by one
    CHECK(tdt_step(c, 1, 0, blank, 3) && c.t == 7 && c.symbols == 1);   // tokens of duration 0 stay at the frame
    CHECK(tdt_step(c, 2, 0, blank, 3) && c.t == 7 && c.symbols == 2);
    CHECK(tdt_step(c, 1, 0, blank, 3) && c.t == 8 && c.symbols == 0);   // the third is emitted and the frame left
    CHECK(tdt_step(c, 1, 0, blank, 3) && c.t == 8 && c.symbols == 1);
    CHECK(!tdt_step(c, blank, 1, blank, 3) && c.t == 9 && c.symbols == 0); // moving resets the count
}

static void test_normalize() {
    // two mel bins over three frames: {1, 2, 3} and {10, 10, 13}
    std::vector<float> mel = {1, 10, 2, 10, 3, 13};
    normalize_per_feature(mel, 2);
    // mean 2, variance over n - 1 = 1; mean 11, variance 3
    const double s0 = 1.0 / (1.0 + 1e-5), s1 = 1.0 / (std::sqrt(3.0) + 1e-5);
    const std::vector<float> want = {float(-s0), float(-s1), 0.0f, float(-s1), float(s0), float(2 * s1)};
    CHECK(rel_diff(mel, want) < 1e-6);
}

// Whole utterances: key j of frame i gets the score of position i - j. With the scores of
// positions n .. -n the shift has its rows and pads nothing; it reads neither of the two
// rows a pad would have filled.
static void test_rel_shift_whole() {
    init_backends();
    const ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu);
    GraphRunner gr(cpu, 1);
    const int64_t n = 5, rows = 2 * n + 1, r = 3;
    ggml_context * ctx  = gr.begin();
    ggml_tensor *  wide = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rows, n, r);
    ggml_set_input(wide);
    ggml_tensor * out = ggml_cont(ctx, rel_shift(ctx, wide)); // a view with gaps, packed to read it back
    ggml_set_output(out);
    ggml_cgraph * gf = gr.graph(out);
    gr.alloc(gf);
    // row p of a frame's scores is position n - p
    const auto score = [&](int64_t position, int64_t i, int64_t k) { return float(position + 100 * i + 10000 * k); };
    std::vector<float> w(size_t(rows * n * r));
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t p = 0; p < rows; ++p) w[size_t((k * n + i) * rows + p)] = p == 0 || p == rows - 1 ? 1e30f : score(n - p, i, k);
        }
    }
    ggml_backend_tensor_set(wide, w.data(), 0, ggml_nbytes(wide));
    gr.compute(gf);
    CHECK(out->ne[0] == n && out->ne[1] == n && out->ne[2] == r);
    std::vector<float> b(size_t(n * n * r));
    ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) CHECK(b[size_t((k * n + i) * n + j)] == score(i - j, i, k));
        }
    }
}

// a BatchNorm with its running statistics, folded to a scale and a shift
static void test_fold_batch_norm() {
    const std::vector<float> weight = {2.0f, 1.0f, -0.5f}, bias = {1.0f, 0.0f, 0.25f};
    const std::vector<float> mean = {3.0f, -1.0f, 0.5f}, var = {4.0f, 0.25f, 9.0f};

    // without eps the numbers are exact: scale = weight / sqrt(var), shift = bias - mean * scale
    const BatchNormFold exact = fold_batch_norm(weight, bias, mean, var, 0.0f);
    CHECK((exact.scale == std::vector<float>{1.0f, 2.0f, -0.5f / 3.0f}));
    CHECK(exact.shift[0] == -2.0f && exact.shift[1] == 2.0f);

    // x * scale + shift is the norm's own formula
    const float eps = 1e-5f;
    const BatchNormFold f = fold_batch_norm(weight, bias, mean, var, eps);
    for (float x : {-2.0f, 0.0f, 0.7f, 5.0f}) {
        for (size_t j = 0; j < weight.size(); ++j) {
            const float norm = (x - mean[j]) / std::sqrt(var[j] + eps) * weight[j] + bias[j];
            CHECK(std::fabs(x * f.scale[j] + f.shift[j] - norm) < 1e-6f);
        }
    }

    // vectors of different lengths are a caller's mistake
    bool threw = false;
    try {
        fold_batch_norm(weight, bias, {3.0f, -1.0f}, var, eps);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw);
}

//
// a tiny checkpoint
//

// 2 conformer layers of 16 dims, 16 mel bins, 8 text pieces and durations 0, 1, 2; the
// front end is the real one. Weights are random but fixed.
static std::string write_tiny_gguf(const fs::path & dir) {
    const int64_t d = 16, H = 2, ff = 32, K = 3, c = 4, mels = 16, bins = 2, V = 9, D = 3, h = 8, j = 8;
    const int layers = 2;
    ggml_init_params params = {8 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    gguf_context * g   = gguf_init_empty();

    uint32_t seed = 12345;
    auto rnd = [&] { // in [-1, 1)
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / float(1 << 23) - 1.0f;
    };
    // scale: the size of the values; offset: added to each (norm weights around 1, variances above 0)
    auto add = [&](const std::string & name, std::vector<int64_t> shape, float scale, float offset = 0.0f) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, int(shape.size()), shape.data());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) static_cast<float *>(t->data)[i] = offset + scale * rnd();
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    auto norm = [&](const std::string & name) {
        add(name + ".weight", {d}, 0.2f, 1.0f);
        add(name + ".bias", {d}, 0.1f);
    };

    const char * ids[5] = {"0", "2", "3", "5", "6"};
    for (int i = 0; i < 5; ++i) {
        const bool pointwise = i == 2 || i == 4;
        const std::string pre = std::string("encoder.pre_encode.conv.") + ids[i];
        add(pre + ".weight", pointwise ? std::vector<int64_t>{1, 1, c, c} : std::vector<int64_t>{3, 3, 1, c}, 0.5f);
        add(pre + ".bias", {c}, 0.3f);
    }
    add("encoder.pre_encode.out.weight", {c * bins, d}, 0.5f);
    add("encoder.pre_encode.out.bias", {d}, 0.1f);
    for (int l = 0; l < layers; ++l) {
        const std::string pre = "encoder.layers." + std::to_string(l) + ".";
        norm(pre + "norm_feed_forward1");
        add(pre + "feed_forward1.linear1.weight", {d, ff}, 0.3f);
        add(pre + "feed_forward1.linear2.weight", {ff, d}, 0.3f);
        norm(pre + "norm_self_att");
        for (const char * m : {"linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"}) {
            add(pre + "self_attn." + m + ".weight", {d, d}, 0.4f);
        }
        add(pre + "self_attn.pos_bias_u", {d / H, H}, 0.3f);
        add(pre + "self_attn.pos_bias_v", {d / H, H}, 0.3f);
        norm(pre + "norm_conv");
        add(pre + "conv.pointwise_conv1.weight", {d, 2 * d}, 0.3f);
        add(pre + "conv.depthwise_conv.weight", {K, 1, d}, 0.5f);
        add(pre + "conv.batch_norm.weight", {d}, 0.2f, 1.0f);
        add(pre + "conv.batch_norm.bias", {d}, 0.1f);
        add(pre + "conv.batch_norm.running_mean", {d}, 0.2f);
        add(pre + "conv.batch_norm.running_var", {d}, 0.3f, 1.0f);
        add(pre + "conv.pointwise_conv2.weight", {d, d}, 0.3f);
        norm(pre + "norm_feed_forward2");
        add(pre + "feed_forward2.linear1.weight", {d, ff}, 0.3f);
        add(pre + "feed_forward2.linear2.weight", {ff, d}, 0.3f);
        norm(pre + "norm_out");
    }
    add("decoder.prediction.embed.weight", {h, V}, 1.0f);
    add("decoder.prediction.dec_rnn.lstm.ih_l0.weight", {h, 4 * h}, 0.5f);
    add("decoder.prediction.dec_rnn.lstm.hh_l0.weight", {h, 4 * h}, 0.5f);
    add("decoder.prediction.dec_rnn.lstm.ih_l0.bias", {4 * h}, 0.2f);
    add("decoder.prediction.dec_rnn.lstm.hh_l0.bias", {4 * h}, 0.2f);
    add("joint.enc.weight", {d, j}, 0.5f);
    add("joint.enc.bias", {j}, 0.2f);
    add("joint.pred.weight", {h, j}, 0.5f);
    add("joint.pred.bias", {j}, 0.2f);
    add("joint.joint_net.2.weight", {j, V + D}, 1.0f);
    add("joint.joint_net.2.bias", {V + D}, 0.2f);

    gguf_set_val_str (g, "general.architecture", "asr");
    gguf_set_val_str (g, "asr.head_type", "tdt");
    gguf_set_val_u32 (g, "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_u32 (g, "asr.preprocessor.features", uint32_t(mels));
    gguf_set_val_u32 (g, "asr.preprocessor.n_fft", 512);
    gguf_set_val_f32 (g, "asr.preprocessor.window_size", 0.025f);
    gguf_set_val_f32 (g, "asr.preprocessor.window_stride", 0.01f);
    gguf_set_val_f32 (g, "asr.preprocessor.preemph", 0.97f);
    gguf_set_val_str (g, "asr.preprocessor.normalize", "per_feature");
    gguf_set_val_u32 (g, "asr.encoder.n_layers", uint32_t(layers));
    gguf_set_val_u32 (g, "asr.encoder.d_model", uint32_t(d));
    gguf_set_val_u32 (g, "asr.encoder.n_heads", uint32_t(H));
    gguf_set_val_u32 (g, "asr.encoder.d_ff", uint32_t(ff));
    gguf_set_val_u32 (g, "asr.encoder.conv_kernel_size", uint32_t(K));
    gguf_set_val_u32 (g, "asr.encoder.subsampling_factor", 8);
    gguf_set_val_u32 (g, "asr.encoder.subsampling_conv_channels", uint32_t(c));
    gguf_set_val_u32 (g, "asr.encoder.pos_emb_max_len", 64);
    gguf_set_val_bool(g, "asr.encoder.xscaling", false);
    gguf_set_val_bool(g, "asr.encoder.use_bias", false);
    gguf_set_val_bool(g, "asr.encoder.cache_supported", false);
    gguf_set_val_str (g, "asr.encoder.conv_norm", "batch_norm");
    gguf_set_val_str (g, "asr.encoder.conv_context", "None");
    gguf_set_val_str (g, "asr.encoder.att_context_style", "regular");
    gguf_set_val_u32 (g, "asr.rnnt.vocab_size", uint32_t(V));
    gguf_set_val_u32 (g, "asr.rnnt.blank_id", uint32_t(V - 1));
    gguf_set_val_u32 (g, "asr.rnnt.pred_embed_dim", uint32_t(h));
    gguf_set_val_u32 (g, "asr.rnnt.pred_hidden", uint32_t(h));
    gguf_set_val_u32 (g, "asr.rnnt.pred_num_layers", 1);
    gguf_set_val_u32 (g, "asr.rnnt.joint_dim", uint32_t(j));
    gguf_set_val_u32 (g, "asr.rnnt.max_symbols_per_step", 3);
    const int32_t durations[] = {0, 1, 2};
    gguf_set_arr_data(g, "asr.tdt.durations", GGUF_TYPE_INT32, durations, 3);
    const char * vocab[] = {"<unk>", "<|nospeech|>", "\xE2\x96\x81the", "\xE2\x96\x81", "a", "b", ",", "\xE2\x96\x81to"};
    gguf_set_arr_str (g, "asr.tokenizer.vocab", vocab, 8);

    const std::string path = (dir / "parakeet_tiny.gguf").string();
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// a tone that drifts, with some noise: features that differ from frame to frame
static std::vector<float> test_signal(size_t n, float f0, uint32_t seed) {
    std::vector<float> pcm(n);
    double phase = 0;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        phase += 2.0 * 3.14159265358979 * (f0 + 300.0 * std::sin(double(i) / 2500.0)) / 16000.0;
        pcm[i] = 0.4f * float(std::sin(phase)) + 0.02f * (float(seed >> 8) / float(1 << 23) - 1.0f);
    }
    return pcm;
}

// The model's networks on one device, as its stage runners hold them.
struct Networks {
    Shared                       s;
    std::unique_ptr<Weights>     weights;
    std::unique_ptr<GraphRunner> gr, gr_dec;
    std::unique_ptr<Features>    features;
    std::unique_ptr<Encoder>     encoder;
    std::unique_ptr<Decoder>     decoder;

    Networks(const std::string & path, ggml_backend_dev_t device) {
        auto ml = ModelLoader::open(path);
        load(*ml, device, s, weights);
        gr       = std::make_unique<GraphRunner>(device);
        gr_dec   = std::make_unique<GraphRunner>(device, 1);
        features = std::make_unique<Features>(s);
        encoder  = std::make_unique<Encoder>(s, *gr, s.p.pos_emb_max); // the positions of every length it takes
        decoder  = std::make_unique<Decoder>(s, *gr_dec);
    }

    struct Result {
        std::vector<std::vector<float>>   enc;
        std::vector<std::vector<int32_t>> tokens;
    };
    Result run(const std::vector<const std::vector<float> *> & pcm) {
        std::vector<std::vector<float>> mel(pcm.size());
        std::vector<const std::vector<float> *> in;
        for (size_t i = 0; i < pcm.size(); ++i) {
            CHECK(features->compute(*pcm[i], mel[i]) >= 2);
            in.push_back(&mel[i]);
        }
        Result r;
        encoder->forward(in, r.enc);
        std::vector<const float *> ptr;
        std::vector<int> frames;
        for (const std::vector<float> & e : r.enc) {
            ptr.push_back(e.data());
            frames.push_back(int(e.size() / s.p.joint_dim));
        }
        r.tokens = decoder->greedy(ptr, frames);
        return r;
    }
};

// Utterances of several lengths in one batch against each alone: on the encoder's output
// and on the tokens. Returns the largest relative difference of an encoder output.
static double batch_against_alone(Networks & net, const std::vector<std::vector<float>> & pcm, size_t * n_tokens) {
    std::vector<const std::vector<float> *> all;
    for (const std::vector<float> & a : pcm) all.push_back(&a);
    const Networks::Result together = net.run(all);
    double worst = 0;
    *n_tokens = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const Networks::Result alone = net.run({&pcm[i]});
        const int64_t frames = net.s.p.enc_frames(int64_t(pcm[i].size() / net.s.p.hop_length));
        CHECK(int64_t(alone.enc[0].size()) == frames * net.s.p.joint_dim);
        CHECK(together.enc[i].size() == alone.enc[0].size());
        worst = std::max(worst, rel_diff(together.enc[i], alone.enc[0]));
        CHECK(together.tokens[i] == alone.tokens[0]);
        *n_tokens += alone.tokens[0].size();
    }
    return worst;
}

static std::string transcribe(const Model & model, const std::vector<std::vector<float>> & pcm, std::vector<std::string> * texts) {
    PipelineRunner runner(model);
    runner.start();
    Client client(runner);
    std::vector<std::string> ids;
    for (const std::vector<float> & a : pcm) { // all in flight: they meet in batches
        OmniRequest request;
        request.inputs.pcm = a;
        ids.push_back(client.submit(request));
    }
    texts->clear();
    for (const std::string & id : ids) {
        std::string text;
        for (;;) {
            const StreamItem item = client.recv(id);
            CHECK(item.error.empty());
            text += item.data.text;
            if (item.done) break;
        }
        texts->push_back(text);
    }
    runner.stop();
    return texts->front();
}

// The encoder's batches, in the order the requests were taken. Lengths are mel frames; a
// call costs as much as 480 of them (60 encoder frames) before its first.
static void test_encoder_batches(const Model & model, int64_t n_mels) {
    const PipelineConfig config = model.pipeline_config();
    CHECK(config.stages.at(1).name == "encoder");
    using Batches = std::vector<std::vector<RequestId>>;
    const auto batches = [&](const std::vector<int64_t> & frames) {
        const auto sched = stage_scheduler(model, config.stages[1]);
        for (int64_t n : frames) CHECK(sched->push_input(sched->submit(), n * n_mels, /*close =*/ true));
        Batches all;
        ScheduleBatch batch;
        while (sched->next_batch(batch)) {
            all.emplace_back();
            for (const BatchItem & item : batch.items) all.back().push_back(item.id);
            sched->commit(batch);
        }
        return all;
    };
    // 1100 and 900 are as close to the oldest: in arrival order, then 1200. 200 would lower
    // the real frames for the call's time, 4200 / (480 + 4 * 1200) to 4400 / (480 + 5 * 1200),
    // and ends the batch. The requests passed over run next, the oldest first.
    CHECK((batches({1000, 3000, 1100, 900, 200, 1200}) == Batches{{0, 2, 3, 5}, {1}, {4}}));
    // the same ratio of lengths: worth the padding only where the call's own cost dominates
    CHECK((batches({1000, 3000}) == Batches{{0}, {1}}));
    CHECK((batches({10, 30}) == Batches{{0, 1}}));
}

static void test_tiny_model(const fs::path & dir) {
    const std::string path = write_tiny_gguf(dir);
    init_backends();
    const ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu);
    Networks net(path, cpu);
    CHECK(net.s.p.durations == (std::vector<int32_t>{0, 1, 2}));
    CHECK(net.s.p.sub_bins() == 2 && net.s.p.enc_frames(100) == 13 && net.s.p.enc_frames(1) == 1);

    // "<|...|>" and "<unk>" are not text; "▁" starts a word, and the text has no space in front
    CHECK(net.decoder->detokenize({2, 4, 1, 0, 3, 5, 6, 7, 8, -1}) == "thea b, to");

    // 100, 37 and 42 mel frames. The shorter ones are 19 and 21 frames after the first
    // stride-2 stage and 10 and 11 after the second: where a length is odd, the next stage's
    // last frame reads one frame past the utterance, which each mask must have zeroed.
    const std::vector<std::vector<float>> pcm = {test_signal(16000, 300.0f, 1), test_signal(5920, 900.0f, 2),
                                                 test_signal(6720, 1500.0f, 3)};
    size_t n_tokens = 0;
    const double diff = batch_against_alone(net, pcm, &n_tokens);
    std::printf("parakeet (tiny): a padded batch against each utterance alone, relative error up to %.1e, %zu tokens\n", diff, n_tokens);
    CHECK(diff < 1e-4);
    CHECK(n_tokens > 0); // the search emitted something to compare

    // The positions projected once and kept on the device give what a call's own graph
    // computes. The utterances are 13, 5 and 6 encoder frames: an encoder that keeps none,
    // one that keeps them all, and one that keeps up to 6 frames, so that the longest
    // utterance and the batch project their own.
    {
        std::vector<std::vector<float>> mel(pcm.size());
        std::vector<const std::vector<float> *> batch;
        for (size_t i = 0; i < pcm.size(); ++i) {
            CHECK(net.features->compute(pcm[i], mel[i]) >= 2);
            batch.push_back(&mel[i]);
        }
        const auto outputs = [&](int64_t position_frames) {
            GraphRunner gr(cpu);
            Encoder     encoder(net.s, gr, position_frames);
            std::vector<std::vector<float>> all, one;
            for (size_t i : {size_t(1), size_t(2), size_t(0)}) {
                encoder.forward({&mel[i]}, one);
                all.push_back(one[0]);
            }
            encoder.forward(batch, one);
            all.insert(all.end(), one.begin(), one.end());
            return all;
        };
        const auto none = outputs(0), kept = outputs(net.s.p.pos_emb_max), some = outputs(6);
        CHECK(none.size() == 6 && none[2].size() == size_t(13) * net.s.p.joint_dim && none[0].size() == size_t(5) * net.s.p.joint_dim);
        for (size_t i = 0; i < none.size(); ++i) {
            CHECK(rel_diff(kept[i], none[i]) < 1e-6);
            CHECK(rel_diff(some[i], none[i]) < 1e-6);
        }
    }

    // the pipeline gives the text of the networks called directly; too short an utterance gives none
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    CHECK(std::string(model->arch()) == "parakeet-tdt-asr-offline");
    std::vector<std::vector<float>> requests = pcm;
    requests.push_back(std::vector<float>(200, 0.1f));
    std::vector<std::string> texts;
    transcribe(*model, requests, &texts);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const Networks::Result alone = net.run({&pcm[i]});
        CHECK(texts[i] == net.decoder->detokenize(alone.tokens[0]));
    }
    CHECK(texts.back().empty());

    test_encoder_batches(*model, net.s.p.n_mels);
}

//
// real checkpoints
//

// max |a - b|
static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

// What both formats must agree on, without running the model.
static void test_formats_agree(const char * gguf_path, const char * st_path) {
    auto gguf = ModelLoader::open(gguf_path);
    auto st   = ModelLoader::open(st_path);
    st->rename(Format::Safetensors, hf_tensor_names());

    // the positional encoding and mel filterbank NVIDIA's GGUF stores, against ours
    const TensorInfo * pe_info = gguf->find_tensor("encoder.pos_enc.pe");
    CHECK(pe_info);
    const int64_t d = pe_info->shape[0], max_len = (pe_info->shape[1] + 1) / 2;
    const std::vector<float> pe_file = gguf->read_host("encoder.pos_enc.pe", pe_info->shape);
    const std::vector<float> pe      = rel_pos_encoding(d, max_len);
    // float32 sin of position * frequency: the far rows differ by the rounding of large arguments
    std::printf("parakeet: pe max diff %.2e\n", max_diff(pe, pe_file));
    CHECK(max_diff(pe, pe_file) < 2e-3);

    const TensorInfo * fb_info = gguf->find_tensor("preprocessor.fb");
    CHECK(fb_info);
    const std::vector<float> fb = layers::mel_filter_bank(fb_info->shape[0], fb_info->shape[1], 0.0, 8000.0, 16000.0,
                                                          layers::MelNorm::Slaney, layers::MelScale::Slaney);
    const double fb_diff = max_diff(fb, gguf->read_host("preprocessor.fb", fb_info->shape));
    std::printf("parakeet: mel filterbank max diff %.2e\n", fb_diff);
    CHECK(fb_diff < 1e-7);

    CHECK(gguf->get_str_array({"asr.tokenizer.vocab", nullptr}) == st->get_str_array({nullptr, "tokenizer.json:model.vocab"}));
    CHECK(gguf->get_int_array({"asr.tdt.durations", nullptr}) == st->get_int_array({nullptr, "durations"}));

    // every weight: the GGUF's (Q8_0 / F16, dequantized) against the safetensors' (F32),
    // under the GGUF name and shape, so the renaming and the shapes are checked too
    size_t n = 0;
    for (const TensorInfo & t : gguf->tensors()) {
        if (t.name == "encoder.pos_enc.pe" || t.name == "preprocessor.fb") continue;
        const std::vector<float> want = gguf->read_host(t.name, t.shape);
        const std::vector<float> got  = st->read_host(t.name, t.shape);
        double scale = 0;
        for (float v : got) scale = std::max(scale, double(std::fabs(v)));
        // Q8_0 rounds to 1/127 of each block's largest value
        const double tol = t.type == GGML_TYPE_Q8_0 ? scale / 127.0 : t.type == GGML_TYPE_F16 ? scale * 1e-3 : 0.0;
        const double diff = max_diff(want, got);
        if (diff > tol + 1e-7) std::fprintf(stderr, "%s (%s): max diff %.3e > %.3e\n", t.name.c_str(), t.dtype.c_str(), diff, tol);
        CHECK(diff <= tol + 1e-7);
        ++n;
    }
    std::printf("parakeet: %zu weights match across GGUF and safetensors\n", n);
    // the safetensors has nothing else but the BatchNorms' training counters
    size_t counters = 0;
    for (const TensorInfo & t : st->tensors()) counters += t.name.find("num_batches_tracked") != std::string::npos ? 1 : 0;
    CHECK(n + counters == st->tensors().size());
}

// The GPU of the tests that run the model, nullptr to skip them: the device
// VWEDJAT_TEST_PARAKEET_DEVICE names, else the first GPU.
static const char * model_test_device() {
    init_backends();
    const auto is_gpu = [](ggml_backend_dev_t dev) {
        const auto type = ggml_backend_dev_type(dev);
        return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    };
    if (const char * name = std::getenv("VWEDJAT_TEST_PARAKEET_DEVICE")) {
        return is_gpu(find_device(name)) ? name : nullptr; // an unknown name throws
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (is_gpu(dev)) return ggml_backend_dev_name(dev);
    }
    return nullptr;
}

// The recording alone, in a padded batch with two shorter cuts of itself, and through the
// pipeline. Returns the pipeline's transcript of the recording.
static std::string test_checkpoint(const char * model_path, const std::vector<float> & audio, const char * device_name) {
    const ggml_backend_dev_t device = find_device(device_name);
    std::vector<std::vector<float>> pcm = {audio};
    pcm.emplace_back(audio.begin(), audio.begin() + std::ptrdiff_t(audio.size() * 2 / 3 + 777));
    pcm.emplace_back(audio.begin() + std::ptrdiff_t(audio.size() / 3), audio.end());
    std::vector<std::string> direct;
    {
        Networks net(model_path, device);
        size_t n_tokens = 0;
        const double diff = batch_against_alone(net, pcm, &n_tokens);
        std::printf("parakeet (%s): a padded batch against each utterance alone, relative error up to %.1e, %zu tokens equal\n",
                    model_path, diff, n_tokens);
        CHECK(n_tokens > 0);
        // With quantized weights ggml's CPU and CUDA products round the activations to 8 bits a
        // block: no bound holds there, and the tokens are the check. Float weights differ by rounding.
        if (!ggml_is_quantized(net.s.enc.layers.at(0).ff1_up->type)) CHECK(diff < 5e-2);
        for (const std::vector<float> & a : pcm) direct.push_back(net.decoder->detokenize(net.run({&a}).tokens[0]));
    }
    LoadOptions opts;
    opts.device = device_name;
    const auto model = load_model(model_path, opts);
    CHECK(int(model->sample_rate()) == 16000);
    std::vector<std::string> texts;
    const std::string text = transcribe(*model, pcm, &texts);
    std::printf("parakeet (%s): %s\n", model_path, text.c_str());
    CHECK(!text.empty());
    CHECK(texts == direct);
    if (const char * expected = std::getenv("VWEDJAT_TEST_PARAKEET_TEXT")) {
        if (text != expected) std::fprintf(stderr, "expected: %s\n", expected);
        CHECK(text == expected);
    }
    return text;
}

static void test_checkpoints() {
    const char * gguf = std::getenv("VWEDJAT_TEST_PARAKEET");
    const char * st   = std::getenv("VWEDJAT_TEST_PARAKEET_SAFETENSORS");
    const char * wav  = std::getenv("VWEDJAT_TEST_PARAKEET_WAV");
    if (gguf && st) {
        test_formats_agree(gguf, st);
    } else {
        std::printf("skipped the format comparison (set VWEDJAT_TEST_PARAKEET and VWEDJAT_TEST_PARAKEET_SAFETENSORS)\n");
    }
    if (!gguf && !st) {
        std::printf("skipped the Parakeet checkpoint (set VWEDJAT_TEST_PARAKEET or VWEDJAT_TEST_PARAKEET_SAFETENSORS)\n");
        return;
    }
    if (!wav) {
        std::printf("skipped the transcription (set VWEDJAT_TEST_PARAKEET_WAV)\n");
        return;
    }
#ifdef VWEDJAT_TEST_HAS_WAV
    const char * device = model_test_device();
    if (!device) {
        std::printf("skipped the tests that run the model: no GPU (they take minutes on a CPU)\n");
        return;
    }
    std::printf("the model runs on %s\n", device);
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());
    CHECK(audio.sample_rate == 16000);
    for (const char * path : {gguf, st}) {
        if (path) test_checkpoint(path, audio.samples, device);
    }
#else
    std::printf("skipped the transcription (built without the server's WAV reader)\n");
#endif
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    test_tdt_step();
    test_normalize();
    test_rel_shift_whole();
    test_fold_batch_norm();
    test_tiny_model(dir);
    test_checkpoints();
    std::printf("test_parakeet: ok\n");
    return 0;
}
