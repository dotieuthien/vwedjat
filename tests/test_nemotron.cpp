// Nemotron ASR pieces that need no checkpoint (log-mel, detokenize, an encoder with random weights), and with the
// official checkpoints of https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b:
//   VWEDJAT_TEST_NEMOTRON=<the .gguf>
//   VWEDJAT_TEST_NEMOTRON_SAFETENSORS=<folder with model.safetensors, config.json,
//                                      processor_config.json, tokenizer.json>
//   VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz mono WAV>
//   VWEDJAT_TEST_NEMOTRON_DEVICE=<device of `vwedjat devices`> for the tests that run the model
//                                 (default: the first GPU)
// The tests that run the model need a GPU, as they take minutes on a CPU: without one, or
// with a CPU named, they are skipped. They are
// a transcription through the pipeline for each checkpoint given: two streams at once
// must agree, and with VWEDJAT_TEST_NEMOTRON_TEXT=<expected transcript> match it
// exactly; streams that share encoder batches do not affect each other. For a checkpoint,
// with or without a WAV: one encoder graph for several streams against a graph per stream,
// and a request's language as the prompt of its stream. With both checkpoints: the computed positional encoding and mel filterbank
// match the ones the GGUF stores, every weight matches across the formats, and so do
// the transcripts.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"
#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::nemotron_3_5_asr_streaming;

constexpr double kPi = 3.14159265358979323846;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static Params front_end_params() {
    Params p;
    p.sample_rate    = 16000;
    p.n_mels         = 8;
    p.n_fft          = 512;
    p.hop_length     = 160;
    p.win_length     = 400;
    p.preemph        = 0.97f;
    p.log_zero_guard = 1.0f / 16777216.0f;
    return p;
}

// The same front end in double precision with a direct DFT.
static std::vector<double> reference_mel(const Params & p, const std::vector<float> & fb, const std::vector<float> & x) {
    const int n_fft = int(p.n_fft), hop = int(p.hop_length), win = int(p.win_length), n_bins = n_fft / 2 + 1;
    std::vector<double> padded(size_t(n_fft / 2), 0.0);
    for (size_t i = 0; i < x.size(); ++i) padded.push_back(x[i] - (i ? p.preemph * x[i - 1] : 0.0f));
    padded.insert(padded.end(), size_t(n_fft / 2), 0.0);
    const int n_frames = int((padded.size() - size_t(n_fft)) / size_t(hop) + 1);
    const int woff = (n_fft - win) / 2;
    std::vector<double> out;
    for (int f = 0; f < n_frames; ++f) {
        std::vector<double> power(static_cast<size_t>(n_bins));
        for (int k = 0; k < n_bins; ++k) {
            double re = 0, im = 0;
            for (int i = 0; i < win; ++i) {
                const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * i / (win - 1)));
                const double v = padded[size_t(f * hop + woff + i)] * w;
                re += v * std::cos(2.0 * kPi * k * (woff + i) / n_fft);
                im -= v * std::sin(2.0 * kPi * k * (woff + i) / n_fft);
            }
            power[size_t(k)] = re * re + im * im;
        }
        for (uint32_t m = 0; m < p.n_mels; ++m) {
            double acc = 0;
            for (int k = 0; k < n_bins; ++k) acc += fb[size_t(m) * n_bins + k] * power[size_t(k)];
            out.push_back(std::log(acc + p.log_zero_guard));
        }
    }
    return out;
}

static void test_features() {
    Shared s;
    s.p = front_end_params();
    const int n_bins = int(s.p.n_fft / 2 + 1);
    s.mel_fb.assign(size_t(n_bins) * s.p.n_mels, 0.0f);
    for (uint32_t m = 0; m < s.p.n_mels; ++m) { // triangles over bins 4m .. 4m + 40
        for (int k = 0; k < 41; ++k) s.mel_fb[size_t(m) * n_bins + 4 * m + k] = 1.0f - std::fabs(k - 20) / 20.0f;
    }
    std::vector<float> x(4000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.3f * std::sin(0.05f * i) + 0.1f * std::sin(0.31f * i + 1.0f);

    Features fe(s);
    std::vector<float> got;
    const int n = fe.compute(x.data(), x.size(), /*pad_left =*/ true, got);
    const std::vector<double> want = reference_mel(s.p, s.mel_fb, x);
    CHECK(n == int(x.size() / s.p.hop_length) + 1);
    CHECK(got.size() == want.size());
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
    CHECK(worst < 1e-3); // log domain: float FFT vs double DFT

    // without the left padding, the first frame starts at audio[0]: frame f of a call on
    // audio[hop * f0 - n_fft / 2, ...) is frame f0 + f of the whole signal
    const size_t f0 = 10, off = f0 * s.p.hop_length - s.p.n_fft / 2;
    std::vector<float> part;
    fe.compute(x.data() + off, x.size() - off, /*pad_left =*/ false, part);
    double drift = 0;
    for (size_t m = 0; m < s.p.n_mels; ++m) drift = std::max(drift, double(std::fabs(part[m] - got[f0 * s.p.n_mels + m])));
    CHECK(drift < 1e-3); // only pre-emphasis of the window's first sample differs, outside the window
}

static void test_detokenize() {
    Shared s;
    s.p.blank_id = 8;
    s.vocab = {"<unk>", "\xE2\x96\x81hello", "\xE2\x96\x81world", ".", "\xE2\x96\x81.", "<en-US>", "\xE2\x96\x81", ",",
               "\xE2\x96\x81<en>"};
    s.p.blank_id = uint32_t(s.vocab.size());
    s.p.pred_hidden = 1;
    s.p.pred_layers = 1;

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { init_backends(); cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    CHECK(cpu);
    GraphRunner gr(cpu, 1);
    Decoder dec(s, gr, 2);

    // a language tag between words leaves one space; "▁." sticks to the word; no trailing space
    CHECK(dec.detokenize(0, {5, 1, 8, 2, 4, 6}) == "hello world.");
    // the space after "." is written with the next word
    CHECK(dec.detokenize(0, {1}) == " hello");
    CHECK(dec.detokenize(0, {7}) == ",");
    // another slot starts its own stream: no leading space
    CHECK(dec.detokenize(1, {6, 2}) == "world");
    dec.reset_slot(0);
    CHECK(dec.detokenize(0, {1}) == "hello");
}

// The position scores of a frame land on the keys they are for.
// The prompt of a request's language: the checkpoint's names, case ignored, and a language
// without its region where its regions share a prompt.
static void test_language_prompt() {
    Shared s;
    s.prompt_ids = {{"en", 0}, {"en-US", 0}, {"en-GB", 1}, {"zh-CN", 4}, {"zh-ZH", 4}, {"zh-TW", 5},
                    {"ja-JA", 10}, {"ja-JP", 10}, {"vi-VN", 33}, {"auto", 101}};
    std::string why;
    const auto prompt = [&](const char * language) { // -1 and a reason when it is refused
        const std::string name = language ? language : "";
        const int32_t id = language_prompt(s, language ? &name : nullptr, why);
        if (!why.empty()) CHECK(id == -1);
        return why.empty() ? id : -1;
    };
    CHECK(prompt(nullptr) == 101 && prompt("auto") == 101);
    CHECK(prompt("en") == 0 && prompt("en-US") == 0 && prompt("EN-us") == 0 && prompt("en-GB") == 1);
    CHECK(prompt("vi") == 33 && prompt("VI") == 33 && prompt("vi-VN") == 33);
    CHECK(prompt("ja") == 10);                      // two regions, one prompt
    CHECK(prompt("zh") == -1 && !why.empty());      // two prompts: the message names the regions
    CHECK(why.find("'zh-CN'") != std::string::npos && why.find("'zh-TW'") != std::string::npos);
    for (const char * unknown : {"xx", "en-AU", "e", "", "vi-", "-VN"}) {
        CHECK(prompt(unknown) == -1 && why.find("'" + std::string(unknown) + "'") != std::string::npos);
    }

    // a checkpoint without "auto" cannot mix requests with and without a language in a batch,
    // and one without prompts has no language to take
    s.prompt_ids.erase("auto");
    CHECK(prompt(nullptr) == -1 && why.empty());
    CHECK(prompt("en") == -1 && !why.empty());
    s.prompt_ids.clear();
    CHECK(prompt(nullptr) == -1 && why.empty());
    CHECK(prompt("en") == -1 && !why.empty());
}

static void test_rel_scores() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { init_backends(); cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    CHECK(cpu);
    GraphRunner gr(cpu, 1);
    const int64_t n_frames = 3, n_keys = 8, n_pos = n_keys + n_frames - 1, r = 2;
    ggml_context * ctx = gr.begin();
    ggml_tensor *  in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_pos, n_frames, r);
    ggml_set_input(in);
    ggml_tensor * out = ggml_cont(ctx, rel_scores(ctx, in, n_keys));
    ggml_set_output(out);
    ggml_cgraph * gf = gr.graph(out);
    gr.alloc(gf);
    // row p is n_keys - 1 - p frames back
    const auto score = [](int64_t back, int64_t i, int64_t k) { return float(back + 100 * i + 1000 * k); };
    std::vector<float> a;
    for (int64_t k = 0; k < r; ++k) for (int64_t i = 0; i < n_frames; ++i) for (int64_t p = 0; p < n_pos; ++p) a.push_back(score(n_keys - 1 - p, i, k));
    ggml_backend_tensor_set(in, a.data(), 0, ggml_nbytes(in));
    gr.compute(gf);
    CHECK(out->ne[0] == n_keys && out->ne[1] == n_frames && out->ne[2] == r);
    std::vector<float> b(size_t(n_keys * n_frames * r));
    ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
    for (int64_t k = 0; k < r; ++k) for (int64_t i = 0; i < n_frames; ++i) for (int64_t key = 0; key < n_keys; ++key) {
        const int64_t frame = n_keys - n_frames + i; // the frames are the newest keys
        CHECK(b[size_t((k * n_frames + i) * n_keys + key)] == score(frame - key, i, k));
    }
    bool refused = false;
    try {
        rel_scores(ctx, in, n_keys + 1);
    } catch (const std::logic_error &) {
        refused = true;
    }
    CHECK(refused);
}

// A one-layer encoder with random weights: small enough for the CPU, and what one layer sees
// is known exactly.
struct TinyEncoder {
    Shared                      s;
    ggml_context *              ctx = nullptr;
    ggml_backend_buffer_t       buf = nullptr;
    std::unique_ptr<GraphRunner> gr;
    std::unique_ptr<Encoder>     enc;

    TinyEncoder(uint32_t left_context, uint32_t chunk, int slots) {
        Params & p = s.p;
        p.n_mels = 16; p.n_layer = 1; p.n_embd = 16; p.n_head = 2; p.n_ff = 32; p.conv_kernel = 3; p.subsampling = 8;
        p.sub_channels = 4; p.pos_emb_max = 64; p.left_context = left_context; p.right_context = chunk - 1; p.joint_dim = 8;
        s.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ctx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        std::vector<ggml_tensor *> random;
        const auto t = [&](int64_t a, int64_t b = 1, int64_t c = 1, int64_t d = 1) {
            random.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d));
            return random.back();
        };
        const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels;
        const int64_t conv[5][4] = {{3, 3, 1, c}, {3, 3, 1, c}, {1, 1, c, c}, {3, 3, 1, c}, {1, 1, c, c}};
        for (int i = 0; i < 5; ++i) {
            s.enc.sub_conv_w[i] = t(conv[i][0], conv[i][1], conv[i][2], conv[i][3]);
            s.enc.sub_conv_b[i] = t(c);
        }
        s.enc.sub_out_w = t(c * p.sub_bins(), d);
        s.enc.sub_out_b = t(d);
        ConformerLayer L;
        for (ggml_tensor ** v : {&L.ff1_norm_w, &L.ff1_norm_b, &L.att_norm_w, &L.att_norm_b, &L.conv_norm_w, &L.conv_norm_b, &L.dw_norm_w,
                                 &L.dw_norm_b, &L.ff2_norm_w, &L.ff2_norm_b, &L.out_norm_w, &L.out_norm_b}) *v = t(d);
        for (ggml_tensor ** m : {&L.q, &L.k, &L.v, &L.out, &L.pos, &L.pw2}) *m = t(d, d);
        L.ff1_up = t(d, ff); L.ff1_down = t(ff, d); L.ff2_up = t(d, ff); L.ff2_down = t(ff, d);
        L.pos_bias_u = t(d / p.n_head, p.n_head); L.pos_bias_v = t(d / p.n_head, p.n_head);
        L.pw1 = t(d, 2 * d); L.dw = t(p.conv_kernel, 1, d);
        s.enc.layers.push_back(L);
        s.dec.joint_enc_w = t(d, p.joint_dim);
        s.dec.joint_enc_b = t(p.joint_dim);
        s.enc.pos_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 2 * int64_t(p.pos_emb_max) - 1);
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(s.device));
        std::mt19937 rng(3);
        for (ggml_tensor * w : random) {
            std::vector<float> x(size_t(ggml_nelements(w)));
            for (float & v : x) v = float(rng() % 2001) / 1000.0f - 1.0f;
            ggml_backend_tensor_set(w, x.data(), 0, ggml_nbytes(w));
        }
        const std::vector<float> pe = rel_pos_encoding(d, p.pos_emb_max);
        ggml_backend_tensor_set(s.enc.pos_emb, pe.data(), 0, ggml_nbytes(s.enc.pos_emb));
        gr  = std::make_unique<GraphRunner>(s.device, 1);
        enc = std::make_unique<Encoder>(s, *gr, slots, slots);
    }
    ~TinyEncoder() {
        enc.reset();
        gr.reset();
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // chunk `chunk` of a signal, as the `done`th of its stream; the signal goes on for ever
    EncoderInput item(int slot, int signal, int chunk, int done) {
        const Params & p = s.p;
        std::vector<float> & mel = mels.emplace_back();
        for (int64_t f = 0; f < p.chunk_mel(); ++f) for (int64_t m = 0; m < p.n_mels; ++m) {
            const double t = double(chunk * p.chunk_frames() + f);
            mel.push_back(float(std::sin(0.37 * t * (1 + signal) + 0.9 * double(m)) + 0.5 * std::sin(0.011 * t * t + double(m * signal))));
        }
        return {slot, mel.data(), int(std::min<int64_t>(done * p.chunk_enc(), p.left_context)), -1, false};
    }
    std::vector<float> run(const std::vector<EncoderInput> & items) {
        std::vector<float> out;
        enc->forward(items, out);
        mels.clear();
        return out;
    }
    std::deque<std::vector<float>> mels;
};

static bool close(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double err = 0, norm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        err  += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        norm += double(a[i]) * a[i];
    }
    CHECK(norm > 0);
    return std::sqrt(err / norm) < 1e-4;
}

// The items that fill a batch up have state rows of their own.
static void test_padding_rows() {
    for (const int64_t max : {1, 4, 5, 12, 16, 100, 128}) {
        int64_t most = 0;
        for (int64_t n = 1; n <= max; ++n) {
            const int64_t B = batch_shape(n, max);
            CHECK(B >= n && B <= max);
            most = std::max(most, B - n);
            std::vector<int> slots;
            for (int64_t i = 0; i < n; ++i) slots.push_back(int(max - 1 - i));
            const std::vector<int32_t> rows = state_rows(slots, B, int(max));
            CHECK(int64_t(rows.size()) == B && std::set<int32_t>(rows.begin(), rows.end()).size() == rows.size());
            CHECK(std::equal(slots.begin(), slots.end(), rows.begin()));
            for (size_t i = slots.size(); i < rows.size(); ++i) CHECK(rows[i] >= max && rows[i] < max + max_padding(max));
        }
        CHECK(max_padding(max) == most);
    }
    CHECK(max_padding(16) == 3 && max_padding(128) == 31);
}

// What a chunk attends to: the left context before it and itself, at their distances, wherever
// the ring stands, and nothing of other streams or of the slot's last one.
static void test_encoder_window(int chunk) {
    const int window = 3; // chunks of left context
    TinyEncoder tiny(uint32_t(window * chunk), uint32_t(chunk), 8);
    const int n = 3 * (window + 1) + 2; // round the ring three times
    std::vector<std::vector<float>> alone;
    tiny.enc->reset_slot(0);
    for (int c = 0; c < n; ++c) alone.push_back(tiny.run({tiny.item(0, 1, c, c)}));

    // One chunk of the stream has other audio. It counts for the chunks that see it, and for
    // those whose convolution reads frames that saw it: all of these, and no later one.
    const int reach = window + (int(tiny.s.p.conv_kernel) - 1 + chunk - 1) / chunk;
    for (int other = 0; other < n; ++other) {
        tiny.enc->reset_slot(1, other % (window + 1)); // from any block of the ring
        for (int c = 0; c < n; ++c) {
            const std::vector<float> out = tiny.run({tiny.item(1, c == other ? 2 : 1, c, c)});
            CHECK(close(out, alone[size_t(c)]) == (c < other || c > other + reach));
        }
    }

    // A longer left context changes nothing before the shorter one is full: what is not
    // filled yet is not seen.
    TinyEncoder longer(uint32_t(4 * window * chunk), uint32_t(chunk), 1);
    longer.enc->reset_slot(0);
    for (int c = 0; c <= window + 1; ++c) CHECK(close(longer.run({longer.item(0, 1, c, c)}), alone[size_t(c)]) == (c <= window));

    // Streams at other points of their rings, in any order, in batches with a row to fill up
    // (5 streams run as 6) and with slots that had another stream before.
    std::vector<int> done(5, 0);
    for (int slot = 0; slot < 5; ++slot) tiny.enc->reset_slot(slot);
    for (int step = 0; step < 3 * n; ++step) {
        std::vector<EncoderInput> items;
        for (int i = 0; i < 5; ++i) {
            const int slot = (i * 3 + step) % 5;
            if ((step + slot) % 4 == 0 || done[size_t(slot)] == n) continue;
            if (slot == 1 && step == 9) { // cancelled: a new stream has the slot
                tiny.enc->reset_slot(slot);
                done[size_t(slot)] = 0;
            }
            items.push_back(tiny.item(slot, slot % 2 ? 1 : slot + 2, done[size_t(slot)], done[size_t(slot)]));
        }
        if (items.empty()) continue;
        std::vector<int> slots;
        for (const EncoderInput & item : items) slots.push_back(item.slot);
        const std::vector<float> out = tiny.run(items);
        const auto size = std::ptrdiff_t(out.size() / slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            int & c = done[size_t(slots[i])];
            const auto at = out.begin() + std::ptrdiff_t(i) * size;
            if (slots[i] % 2) CHECK(close({at, at + size}, alone[size_t(c)]));
            ++c;
        }
    }
    CHECK(done[1] == n && done[3] == n);

    // 13 streams run as 16, 9 as 12: three rows fill the batch up, more than the ring of a
    // slot has blocks if the left context is short.
    TinyEncoder many(uint32_t(chunk), uint32_t(chunk), 16), one(uint32_t(chunk), uint32_t(chunk), 1);
    one.enc->reset_slot(0);
    for (int c = 0; c < 6; ++c) {
        const std::vector<float> want = one.run({one.item(0, 1, c, c)});
        std::vector<EncoderInput> items;
        for (int i = 0; i < (c < 4 ? 13 : 9); ++i) items.push_back(many.item((i * 5) % 16, i % 3 ? i : 1, c, c));
        const std::vector<float> out = many.run(items);
        for (size_t i = 0; i < items.size(); i += 3) {
            const auto at = out.begin() + std::ptrdiff_t(i * want.size());
            CHECK(close({at, at + std::ptrdiff_t(want.size())}, want));
        }
    }
}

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
    // float32 sin of position * frequency: near position 0, which a streaming window
    // reaches, the two agree closely; the far rows differ by the rounding of large arguments
    std::vector<float> near_file, near;
    for (int64_t r = max_len - 1 - 256; r <= max_len - 1 + 256; ++r) {
        near_file.insert(near_file.end(), pe_file.begin() + r * d, pe_file.begin() + (r + 1) * d);
        near.insert(near.end(), pe.begin() + r * d, pe.begin() + (r + 1) * d);
    }
    std::printf("nemotron: pe max diff %.2e (positions within 256: %.2e)\n", max_diff(pe, pe_file), max_diff(near, near_file));
    CHECK(max_diff(near, near_file) < 1e-4); // the float32 ulp of a 256 argument is 1.5e-5
    CHECK(max_diff(pe, pe_file) < 2e-3);

    const TensorInfo * fb_info = gguf->find_tensor("preprocessor.fb");
    CHECK(fb_info);
    const std::vector<float> fb = layers::mel_filter_bank(fb_info->shape[0], fb_info->shape[1], 0.0, 8000.0, 16000.0,
                                                          layers::MelNorm::Slaney, layers::MelScale::Slaney);
    const double fb_diff = max_diff(fb, gguf->read_host("preprocessor.fb", fb_info->shape));
    std::printf("nemotron: mel filterbank max diff %.2e\n", fb_diff);
    CHECK(fb_diff < 1e-7);

    // vocab and language prompts
    CHECK(gguf->get_str_array({"asr.tokenizer.vocab", nullptr}) == st->get_str_array({nullptr, "tokenizer.json:model.vocab"}));
    auto prompts_gguf = gguf->get_str_int_map({"asr.rnnt.prompt_dictionary", nullptr});
    auto prompts_st   = st->get_str_int_map({nullptr, "processor_config.json:prompt_dictionary"});
    std::sort(prompts_gguf.begin(), prompts_gguf.end());
    std::sort(prompts_st.begin(), prompts_st.end());
    std::printf("nemotron: %zu / %zu language prompts\n", prompts_gguf.size(), prompts_st.size());
    for (const auto & entry : prompts_gguf) {
        CHECK(std::find(prompts_st.begin(), prompts_st.end(), entry) != prompts_st.end());
    }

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
    std::printf("nemotron: %zu weights match across GGUF and safetensors\n", n);
    CHECK(n == st->tensors().size()); // and the safetensors has nothing else
}

// The GPU of the tests that run the model, nullptr to skip them: the device
// VWEDJAT_TEST_NEMOTRON_DEVICE names, else the first GPU.
static const char * model_test_device() {
    init_backends();
    const auto is_gpu = [](ggml_backend_dev_t dev) {
        const auto type = ggml_backend_dev_type(dev);
        return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    };
    if (const char * name = std::getenv("VWEDJAT_TEST_NEMOTRON_DEVICE")) {
        return is_gpu(find_device(name)) ? name : nullptr; // an unknown name throws
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (is_gpu(dev)) return ggml_backend_dev_name(dev);
    }
    return nullptr;
}

// The transcript of `wav` through the pipeline, "" when skipped.
static std::string transcribe(const char * model_path, const char * wav, const char * device) {
#ifdef VWEDJAT_TEST_HAS_WAV
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = device;
    const auto model = load_model(model_path, opts);
    CHECK(audio.sample_rate == int(model->sample_rate()));
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);

    // two streams at once, in 160 ms pieces: separate slots must not share state
    // the first also asks how far its audio is decoded
    OmniRequest progress;
    progress.report_progress = true;
    std::string ids[2] = {client.open_session(progress), client.open_session()};
    const size_t piece = size_t(audio.sample_rate) * 160 / 1000;
    for (size_t i = 0; i < audio.samples.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(audio.samples.begin() + std::ptrdiff_t(i),
                         audio.samples.begin() + std::ptrdiff_t(std::min(audio.samples.size(), i + piece)));
        for (const auto & id : ids) client.append_session(id, chunk);
    }
    std::string text[2];
    const int64_t total = int64_t(audio.samples.size());
    int64_t done = 0, steps = 0;
    for (int k = 0; k < 2; ++k) {
        client.close_session(ids[k]);
        for (;;) {
            const StreamItem item = client.recv(ids[k]);
            CHECK(item.error.empty());
            text[k] += item.data.text;
            if (k == 0) {
                // Decoded audio only moves on, by whole encoder chunks: chunk k is complete
                // 0.256 s + k * 0.32 s into the stream (25 + 32 k mel frames of 10 ms, half an
                // FFT of 512 samples past the last one's start), and all of it at the end. The
                // zero frames the encoder adds at the end are no audio.
                CHECK(item.audio_done >= done && item.audio_done <= total);
                if (item.audio_done > done && item.audio_done < total) {
                    CHECK((item.audio_done - 4096) % 5120 == 0);
                    ++steps;
                }
                done = item.audio_done;
            } else {
                CHECK(item.audio_done == -1);
            }
            if (item.done) break;
        }
    }
    CHECK(done == total);
    CHECK(steps >= 1); // seen on its way, not only at the end
    std::printf("nemotron (%s): %s\n", model_path, text[0].c_str());
    CHECK(!text[0].empty());
    CHECK(text[0] == text[1]);
    if (const char * expected = std::getenv("VWEDJAT_TEST_NEMOTRON_TEXT")) {
        if (text[0] != expected) std::fprintf(stderr, "expected: %s\n", expected);
        CHECK(text[0] == expected);
    }
    return text[0];
#else
    (void) model_path;
    (void) wav;
    (void) device;
    std::printf("skipped the transcription (built without the server's WAV reader)\n");
    return "";
#endif
}

// With quantized weights ggml's CPU and CUDA products round the activations to 8 bits a
// block too: a last-bit difference (another batch, another call size) can become one of
// 1 / 127 of a block and move a chunk's output far (0.58 seen on CUDA for one chunk of
// one stream). No bound holds there; the transcripts of test_batches() are the check.
static bool quantized_activations(ggml_backend_dev_t device, const Shared & s) {
    const bool rounds = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ||
                        std::string(ggml_backend_dev_name(device)).rfind("CUDA", 0) == 0;
    return rounds && ggml_is_quantized(s.enc.layers.at(0).ff1_up->type);
}

// One encoder graph for several streams against a graph per stream, on the encoder's
// output: what a wrong per-stream mask or cache row changes without changing a word.
// Then the same for the decoder, on its tokens.
// Streams start at different steps, so first and later chunks, and caches of different
// depths, meet in one call.
// The speech of `wav` decodes to tokens; without it the streams are tones, which decode
// to nothing, and only the encoder is compared.
static void test_encoder_batches(const char * model_path, const char * wav, const char * device_name) {
    const ggml_backend_dev_t device = find_device(device_name);
    auto ml = ModelLoader::open(model_path);
    Shared s;
    std::unique_ptr<Weights> weights;
    load(*ml, device, s, weights);
    const Params & p = s.p;

    // a mel signal per stream: the recording from a different point, or tones that drift
    const int n_streams = 3, n_steps = 9;
    const int slots[n_streams] = {5, 0, 3}, first_step[n_streams] = {0, 0, 3};
    const size_t n_samples = size_t(n_steps + 2) * p.chunk_frames() * p.hop_length;
    std::vector<float> speech;
#ifdef VWEDJAT_TEST_HAS_WAV
    if (wav) {
        std::ifstream file(wav, std::ios::binary);
        CHECK(file);
        std::stringstream bytes;
        bytes << file.rdbuf();
        speech = decode_wav(bytes.str()).samples;
        CHECK(speech.size() >= n_samples);
    }
#else
    (void) wav;
#endif
    Features features(s);
    std::vector<std::vector<float>> mel(n_streams);
    for (int k = 0; k < n_streams; ++k) {
        std::vector<float> pcm(n_samples);
        const size_t shift = speech.empty() ? 0 : size_t(k) * (speech.size() - n_samples) / n_streams;
        for (size_t i = 0; i < pcm.size(); ++i) {
            const double t = double(i) / p.sample_rate;
            pcm[i] = !speech.empty() ? speech[shift + i]
                                     : float(0.2 * std::sin(2 * kPi * (180.0 + 70.0 * k + 40.0 * t) * t) +
                                             0.1 * std::sin(2 * kPi * (900.0 + 300.0 * k) * t + k) * std::sin(2 * kPi * (1.5 + k) * t));
        }
        features.compute(pcm.data(), pcm.size(), /*pad_left =*/ true, mel[size_t(k)]);
        mel[size_t(k)].insert(mel[size_t(k)].begin(), size_t(p.first_pad()) * p.n_mels, 0.0f); // as the runner starts a stream
    }

    const int T = int(p.chunk_enc()), joint = int(p.joint_dim);
    GraphRunner gr_batched(device), gr_single(device), gr_dec_batched(device), gr_dec_single(device);
    Encoder batched(s, gr_batched, 6, 6), single(s, gr_single, 6, 6);
    Decoder dec_batched(s, gr_dec_batched, 6), dec_single(s, gr_dec_single, 6); // both decode the single encoder's frames
    for (int k = 0; k < n_streams; ++k) {
        batched.reset_slot(slots[k]);
        single.reset_slot(slots[k]);
    }
    const auto it = s.prompt_ids.find("auto");
    const int prompt = it == s.prompt_ids.end() ? -1 : it->second;

    double worst = 0;
    size_t n_tokens = 0, n_token_diffs = 0;
    std::vector<float> got, want, frames;
    for (int step = 0; step < n_steps; ++step) {
        { // first and later chunks share a call
            std::vector<EncoderInput> items;
            for (int k = 0; k < n_streams; ++k) {
                const int chunk = step - first_step[k]; // this stream's chunk number
                if (chunk < 0) continue;
                const float * frames = mel[size_t(k)].data() + size_t(chunk) * p.chunk_frames() * p.n_mels;
                items.push_back({slots[k], frames, std::min(chunk * T, int(p.left_context)), prompt, chunk == 0});
            }
            if (items.empty()) continue;
            batched.forward(items, got);
            CHECK(got.size() == items.size() * size_t(T) * size_t(joint));
            frames.assign(got.size(), 0.0f);
            for (size_t i = 0; i < items.size(); ++i) {
                single.forward({items[i]}, want);
                std::copy(want.begin(), want.end(), frames.begin() + std::ptrdiff_t(i * want.size()));
                double err = 0, norm = 0;
                for (size_t j = 0; j < want.size(); ++j) {
                    const double diff = got[i * want.size() + j] - want[j];
                    err  += diff * diff;
                    norm += double(want[j]) * want[j];
                }
                CHECK(norm > 0);
                worst = std::max(worst, std::sqrt(err / norm));
            }

            // one decoding pass for the items against a pass per item
            std::vector<DecoderInput> dec_items;
            for (size_t i = 0; i < items.size(); ++i) dec_items.push_back({items[i].slot, frames.data() + i * size_t(T) * size_t(joint)});
            const auto tokens = dec_batched.greedy(dec_items, T);
            CHECK(tokens.size() == items.size());
            for (size_t i = 0; i < items.size(); ++i) {
                const auto alone = dec_single.greedy({dec_items[i]}, T);
                CHECK(alone.size() == 1);
                n_tokens += alone[0].size();
                if (tokens[i] != alone[0]) ++n_token_diffs;
            }
        }
    }
    // A batch of another size rounds differently: up to 6e-3 on Metal, 1.4e-2 on CUDA with
    // float weights. A wrong mask gives 3.5.
    const bool unchecked = quantized_activations(device, s);
    std::printf("nemotron (%s): encoder batches against single streams, relative error up to %.1e%s\n", model_path, worst,
                unchecked ? " (not checked: quantized activations)" : "");
    if (!unchecked) CHECK(worst < 0.2);
    std::printf("nemotron (%s): decoder batches against single streams, %zu tokens, %zu chunk(s) differ\n", model_path, n_tokens,
                n_token_diffs);
    if (!speech.empty()) CHECK(n_tokens > 0);
    CHECK(n_token_diffs == 0);
}

// The attention cache is a ring of chunks: what a stream gets must not depend on where its
// ring stands.
// Mel frames of n_chunks chunks of a stream (and the frames the last one reads past its
// end): of the recording when there is one, else of tones.
static std::vector<float> stream_mel(const Shared & s, const char * wav, int n_chunks) {
    const Params & p = s.p;
    std::vector<float> pcm(size_t(n_chunks + 2) * p.chunk_frames() * p.hop_length), mel;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const double t = double(i) / p.sample_rate;
        pcm[i] = float(0.2 * std::sin(2 * kPi * (180.0 + 40.0 * t) * t) + 0.1 * std::sin(2 * kPi * 900.0 * t) * std::sin(2 * kPi * 1.5 * t));
    }
#ifdef VWEDJAT_TEST_HAS_WAV
    if (wav) {
        std::ifstream file(wav, std::ios::binary);
        CHECK(file);
        std::stringstream bytes;
        bytes << file.rdbuf();
        const std::vector<float> speech = decode_wav(bytes.str()).samples;
        CHECK(speech.size() >= pcm.size());
        pcm.assign(speech.begin(), speech.begin() + std::ptrdiff_t(pcm.size()));
    }
#else
    (void) wav;
#endif
    Features(s).compute(pcm.data(), pcm.size(), /*pad_left =*/ true, mel);
    mel.insert(mel.begin(), size_t(p.first_pad()) * p.n_mels, 0.0f); // as the runner starts a stream
    return mel;
}

static void test_encoder_ring(const char * model_path, const char * wav, const char * device_name) {
    const ggml_backend_dev_t device = find_device(device_name);
    auto ml = ModelLoader::open(model_path);
    Shared s;
    std::unique_ptr<Weights> weights;
    load(*ml, device, s, weights);
    const Params & p = s.p;

    const int T = int(p.chunk_enc()), window = int(p.left_context) / T + 1;
    const int n_chunks = window + 3; // the ring wraps
    const std::vector<float> mel = stream_mel(s, wav, n_chunks);

    GraphRunner gr(device);
    Encoder enc(s, gr, 2, 1);
    const auto it = s.prompt_ids.find("auto");
    const int prompt = it == s.prompt_ids.end() ? -1 : it->second;
    auto step = [&](int slot, int chunk, int done, std::vector<float> & out) {
        const float * frames = mel.data() + size_t(chunk) * p.chunk_frames() * p.n_mels;
        enc.forward({{slot, frames, std::min(done * T, int(p.left_context)), prompt, done == 0}}, out);
    };
    std::vector<float> a, b;
    enc.reset_slot(0);
    enc.reset_slot(1, 1); // a block ahead
    double worst = 0;
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        step(0, chunk, chunk, a);
        step(1, chunk, chunk, b);
        double err = 0, norm = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            err  += double(a[j] - b[j]) * (a[j] - b[j]);
            norm += double(a[j]) * a[j];
        }
        CHECK(norm > 0);
        worst = std::max(worst, std::sqrt(err / norm));
    }
    // Another ring position sums the same frames in another order: up to 3e-3 on CUDA with
    // float weights. Positions that do not follow the ring give 1.0.
    const bool unchecked = quantized_activations(device, s);
    std::printf("nemotron (%s): the same stream from two ring positions, relative error up to %.1e%s\n", model_path, worst,
                unchecked ? " (not checked: quantized activations)" : "");
    if (!unchecked) CHECK(worst < 0.2);
}

static void test_encoder_first_chunk(const char * model_path, const char * wav, const char * device_name) {
    const ggml_backend_dev_t device = find_device(device_name);
    auto ml = ModelLoader::open(model_path);
    Shared s;
    std::unique_ptr<Weights> weights;
    load(*ml, device, s, weights);
    const Params & p = s.p;
    const std::vector<float> mel = stream_mel(s, wav, 1);
    GraphRunner gr(device);
    Encoder enc(s, gr, 2, 1);
    const auto it = s.prompt_ids.find("auto");
    const int prompt = it == s.prompt_ids.end() ? -1 : it->second;
    std::vector<float> one, b;

    // Nothing comes before a stream's first chunk: what stands in the zero frames in front
    // of it (all but the two the first convolution pads with) does not reach the output.
    std::vector<float> noisy(mel.begin(), mel.begin() + std::ptrdiff_t(p.chunk_mel() * p.n_mels));
    for (size_t j = 0; j < size_t(p.first_pad() - 2) * p.n_mels; ++j) noisy[j] = float(j % 7) - 3.0f;
    enc.reset_slot(0);
    enc.reset_slot(1);
    enc.forward({{0, mel.data(), 0, prompt, true}}, one);
    enc.forward({{1, noisy.data(), 0, prompt, true}}, b);
    CHECK(one == b);
}

// A request's language is the prompt of its stream. The model's own encoder runner is given
// the same chunk for six requests: names of one prompt give the same frames, another
// language gives others, and no language is "auto".
static void test_language(const char * model_path, const char * device_name) {
    LoadOptions opts;
    opts.device = device_name;
    const std::unique_ptr<Model> model = load_model(model_path, opts);
    for (const char * taken : {"auto", "en", "EN-us", "vi", "vi-VN", "ja"}) CHECK(model->check_param("language", taken).empty());
    for (const char * refused : {"zh", "xx", "en-AU", ""}) CHECK(!model->check_param("language", refused).empty());
    CHECK(model->check_param("voice", "anyone").empty()); // not a parameter it reads

    Shared s; // the hparams
    std::unique_ptr<Weights> none;
    load(*ModelLoader::open(model_path), nullptr, s, none);
    const Params & p = s.p;

    const char * const languages[] = {nullptr, "auto", "en", "EN-us", "vi", "vi-VN"};
    const size_t n = sizeof(languages) / sizeof(languages[0]);
    StageConfig encoder;
    for (const StageConfig & stage : model->pipeline_config().stages) {
        if (stage.name == "encoder") encoder = stage;
    }
    CHECK(encoder.name == "encoder");
    encoder.params.max_slots = encoder.params.max_batch_size = int(n);
    const std::unique_ptr<ModelRunner> runner = model->create_model_runner(encoder);

    StagePayload chunk; // a stream's first chunk: mel frames of no recording
    chunk.features.resize(size_t(p.first_chunk_mel()) * p.n_mels);
    for (size_t j = 0; j < chunk.features.size(); ++j) chunk.features[j] = float(-6.0 + 3.0 * std::sin(0.37 * double(j)));
    std::vector<RequestParams> params(n);
    ScheduleBatch              batch;
    for (size_t i = 0; i < n; ++i) {
        if (languages[i]) params[i]["language"] = languages[i];
        batch.items.push_back({RequestId(i), int(i), Phase::Prefill, 0, int64_t(chunk.features.size()), &params[i]});
    }
    const std::vector<ModelRunnerOutput> out = runner->run_batch(batch, std::vector<StagePayload>(n, chunk));
    CHECK(out.size() == n);
    const auto apart = [&](size_t a, size_t b) { // relative
        const std::vector<float> & x = out[a].data.features, & y = out[b].data.features;
        CHECK(x.size() == size_t(p.chunk_enc()) * p.joint_dim && y.size() == x.size());
        double err = 0, norm = 0;
        for (size_t j = 0; j < x.size(); ++j) {
            err  += double(x[j] - y[j]) * (x[j] - y[j]);
            norm += double(x[j]) * x[j];
        }
        CHECK(norm > 0);
        return std::sqrt(err / norm);
    };
    const double same = std::max({apart(0, 1), apart(2, 3), apart(4, 5)});
    const double other = std::min({apart(1, 2), apart(1, 4), apart(2, 4)});
    std::printf("nemotron (%s): frames of one chunk, names of a language %.1e apart, languages at least %.1e\n", model_path, same, other);
    CHECK(same < 1e-3 && other > 1e-2);
}

// words that differ between two texts (edit distance over words)
static size_t word_distance(const std::string & a, const std::string & b) {
    const auto words = [](const std::string & text) {
        std::vector<std::string> out;
        std::istringstream in(text);
        for (std::string word; in >> word;) out.push_back(word);
        return out;
    };
    const std::vector<std::string> x = words(a), y = words(b);
    std::vector<size_t> row(y.size() + 1);
    for (size_t j = 0; j <= y.size(); ++j) row[j] = j;
    for (size_t i = 1; i <= x.size(); ++i) {
        size_t diag = row[0];
        row[0] = i;
        for (size_t j = 1; j <= y.size(); ++j) {
            const size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (x[i - 1] == y[j - 1] ? 0 : 1)});
            diag = up;
        }
    }
    return row[y.size()];
}

// The model's three stages as one runner: what the features stage emits for an item goes
// to the encoder in the same call, and the encoder's frames to the decoder, so a test
// fixes which streams share each batch.
class Chain : public ModelRunner {
public:
    explicit Chain(const Model & model) {
        const PipelineConfig config = model.pipeline_config();
        CHECK(config.stages.size() == 3);
        for (const StageConfig & stage : config.stages) runners_.push_back(model.create_model_runner(stage));
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (const BatchItem & item : batch.items) out.push_back({item.id, {}, false});

        // the items of `from` that carry data (Prefill) or end their stream (Decode), through `runner`
        const auto pass = [&](ModelRunner & runner, std::vector<ModelRunnerOutput> from, bool flush) {
            ScheduleBatch next;
            std::vector<StagePayload> data;
            std::vector<size_t> index;
            for (size_t i = 0; i < from.size(); ++i) {
                const bool decode = flush && from[i].finished;
                if (!decode && from[i].data.empty()) continue;
                next.items.push_back({batch.items[i].id, batch.items[i].slot, decode ? Phase::Decode : Phase::Prefill, 0,
                                      decode ? 1 : from[i].data.n_units()});
                data.push_back(decode ? StagePayload{} : std::move(from[i].data));
                index.push_back(i);
            }
            std::vector<ModelRunnerOutput> to;
            for (const BatchItem & item : batch.items) to.push_back({item.id, {}, false});
            if (next.items.empty()) return to;
            std::vector<ModelRunnerOutput> got = runner.run_batch(next, data);
            CHECK(got.size() == next.items.size());
            for (size_t k = 0; k < got.size(); ++k) to[index[k]] = std::move(got[k]);
            return to;
        };

        const auto mel = runners_[0]->run_batch(batch, inputs);
        // the encoder flushes in the step its input ends; the decoder gets the flushed frames, then ends
        const auto enc  = pass(*runners_[1], mel, /*flush =*/ true);
        const auto text = pass(*runners_[2], enc, /*flush =*/ false);
        const auto end  = pass(*runners_[2], enc, /*flush =*/ true);
        for (size_t i = 0; i < out.size(); ++i) {
            out[i].data.text = text[i].data.text + (enc[i].finished ? end[i].data.text : std::string());
            out[i].finished  = enc[i].finished;
        }
        return out;
    }

private:
    std::vector<std::unique_ptr<ModelRunner>> runners_;
};

// Streams that share encoder batches. The runners are driven directly, so which streams
// are in which batch is fixed: they start at different steps (first and later chunks in
// one step, caches filled to different depths), hold different audio and sit in slots
// that are not adjacent.
//   - A stream's text does not depend on the audio of the streams in its batches: exact,
//     the graphs have the same shapes in both runs.
//   - It is the text the stream gets alone, up to a few words: a batch of another size
//     rounds differently, which with Q8 weights (activations rounded to 8 bits on the CPU
//     and on CUDA) is another word now and then.
static void test_batches(const char * model_path, const char * wav, const char * device) {
#ifdef VWEDJAT_TEST_HAS_WAV
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    Audio audio = decode_wav(bytes.str());
    audio.samples.resize(std::min(audio.samples.size(), size_t(audio.sample_rate) * 8));

    LoadOptions opts;
    opts.device = device;
    const auto model = load_model(model_path, opts);
    const StageConfig stage = model->pipeline_config().stages.at(0);
    const size_t chunk = size_t(stage.params.chunk) / 32; // the front end takes up to 32 chunks: feed one, so that the streams overlap
    CHECK(chunk * 32 == size_t(stage.params.chunk));
    CHECK(stage.params.max_slots >= 6);
    const auto make_runner = [&] { return std::make_unique<Chain>(*model); };

    struct Stream {
        int                slot;
        size_t             first_step; // the step of its first chunk
        std::vector<float> pcm;
        size_t             fed = 0;
        bool               done = false;
        std::string        text;
    };
    const auto begin = audio.samples.begin();
    const auto third = std::ptrdiff_t(audio.samples.size() / 3);
    const auto make  = [&] {
        return std::vector<Stream>{
            {5, 0, {begin, audio.samples.end()}},
            {0, 0, {begin, begin + 2 * third + 777}}, // ends on a partial chunk, before the others
            {3, 4, {begin + third, audio.samples.end()}},
            {2, 9, {begin, audio.samples.end()}},
        };
    };

    // every stream with input left is in each step's batch
    // `keep`: the runner to use, with whatever its slots hold, in place of a new one
    const auto run = [&](std::vector<Stream> streams, ModelRunner * keep = nullptr, RequestId first_id = 100) {
        const auto own = keep ? nullptr : make_runner();
        ModelRunner * runner = keep ? keep : own.get();
        size_t largest = 0;
        for (size_t step = 0;; ++step) {
            ScheduleBatch batch;
            std::vector<StagePayload> inputs;
            std::vector<Stream *> in_batch;
            for (Stream & st : streams) {
                if (st.done || step < st.first_step) continue;
                const RequestId id = first_id + st.slot;
                StagePayload input;
                if (st.fed < st.pcm.size()) {
                    const size_t n = std::min(chunk, st.pcm.size() - st.fed);
                    input.pcm.assign(st.pcm.begin() + std::ptrdiff_t(st.fed), st.pcm.begin() + std::ptrdiff_t(st.fed + n));
                    batch.items.push_back({id, st.slot, Phase::Prefill, int64_t(st.fed), int64_t(n)});
                    st.fed += n;
                } else {
                    batch.items.push_back({id, st.slot, Phase::Decode, int64_t(st.fed), 1});
                }
                inputs.push_back(std::move(input));
                in_batch.push_back(&st);
            }
            if (batch.items.empty()) break;
            largest = std::max(largest, batch.items.size());
            const auto out = runner->run_batch(batch, inputs);
            CHECK(out.size() == batch.items.size());
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(out[i].id == batch.items[i].id);
                in_batch[i]->text += out[i].data.text;
                in_batch[i]->done = out[i].finished;
            }
        }
        CHECK(largest == streams.size());
        return streams;
    };

    const std::vector<Stream> together = run(make());

    // a slot that held another request starts clean: other audio first, on the same runner
    {
        const auto runner = make_runner();
        std::vector<Stream> before = make();
        for (Stream & st : before) std::reverse(st.pcm.begin(), st.pcm.end());
        run(std::move(before), runner.get(), 100);
        const std::vector<Stream> after = run(make(), runner.get(), 200);
        for (size_t i = 0; i < after.size(); ++i) CHECK(after[i].text == together[i].text);
    }

    // other audio (the same, backwards) in stream 0, then in the other streams
    for (const bool change_first : {true, false}) {
        std::vector<Stream> changed = make();
        for (size_t i = 0; i < changed.size(); ++i) {
            if ((i == 0) == change_first) std::reverse(changed[i].pcm.begin(), changed[i].pcm.end());
        }
        changed = run(std::move(changed));
        for (size_t i = 0; i < changed.size(); ++i) {
            if ((i == 0) == change_first) {
                CHECK(changed[i].text != together[i].text); // the audio does differ
                continue;
            }
            if (changed[i].text != together[i].text) {
                std::fprintf(stderr, "stream %zu\n  %s\n  with other audio next to it: %s\n", i, together[i].text.c_str(),
                             changed[i].text.c_str());
            }
            CHECK(changed[i].text == together[i].text);
        }
    }

    size_t differing = 0;
    for (size_t i = 0; i < together.size(); ++i) {
        Stream alone = make()[i];
        alone.first_step = 0;
        const std::string want = run({alone})[0].text;
        const size_t n = word_distance(together[i].text, want);
        if (n > 0) std::printf("stream %zu, %zu word(s) differ\n  batched: %s\n  alone:   %s\n", i, n, together[i].text.c_str(), want.c_str());
        CHECK(!want.empty());
        CHECK(n <= 2);
        differing += n;
    }
    std::printf("nemotron (%s): %zu streams in shared batches, %zu word(s) differ from the streams alone\n", model_path,
                together.size(), differing);
#else
    (void) model_path;
    (void) wav;
#endif
}

// The network packets a client cuts its audio into are not the model's chunks: whatever their
// size and timing, a stream is the same stream. Through the whole pipeline, all streams at
// once, each against the first one's audio alone in one piece.
static void test_packets(const char * model_path, const char * wav, const char * device) {
#ifdef VWEDJAT_TEST_HAS_WAV
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());
    LoadOptions opts;
    opts.device = device;
    const auto model = load_model(model_path, opts);
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);
    OmniRequest progress;
    progress.report_progress = true;

    // packet_ms: 0 for random packets of 1 to 700 ms, -1 for all of the audio at once
    struct Stream {
        int                packet_ms;
        bool               stalls; // nothing for a while, then what was held back at once
        std::vector<float> pcm;
        std::string        id, text;
        size_t             sent = 0;
        int64_t            done = 0;
    };
    const auto cut = [&](size_t drop) { return std::vector<float>(audio.samples.begin(), audio.samples.end() - std::ptrdiff_t(drop)); };
    const auto run = [&](std::vector<Stream> streams) {
        std::mt19937 rng(7);
        const size_t ms = size_t(audio.sample_rate) / 1000;
        for (Stream & st : streams) st.id = client.open_session(progress);
        for (size_t step = 0, open = streams.size(); open > 0; ++step) {
            for (Stream & st : streams) {
                if (st.sent > st.pcm.size() || (st.stalls && step % 9 != 8)) continue;
                size_t n = st.packet_ms < 0 ? st.pcm.size() : ms * (st.packet_ms > 0 ? size_t(st.packet_ms) : 1 + rng() % 700);
                if (st.stalls) n *= 9;
                n = std::min(n, st.pcm.size() - st.sent);
                StagePayload packet;
                packet.pcm.assign(st.pcm.begin() + std::ptrdiff_t(st.sent), st.pcm.begin() + std::ptrdiff_t(st.sent + n));
                client.append_session(st.id, std::move(packet));
                st.sent += n;
                if (st.sent == st.pcm.size()) {
                    client.close_session(st.id);
                    ++st.sent; // past the end: closed
                    --open;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2)); // the stages run in between
        }
        for (Stream & st : streams) {
            for (;;) {
                const StreamItem item = client.recv(st.id);
                CHECK(item.error.empty());
                CHECK(item.audio_done >= st.done); // chunks in order
                st.done = item.audio_done;
                st.text += item.data.text;
                if (item.done) break;
            }
            CHECK(st.done == int64_t(st.pcm.size())); // every sample once: none lost, none twice
        }
        return streams;
    };

    // ends in the middle of a chunk, just past one, and on one: 0.256 s + k * 0.32 s
    const size_t chunk = 5120, whole = (audio.samples.size() - 4096) % chunk;
    for (const size_t drop : {whole, whole + chunk - 1, whole + chunk / 2}) {
        const std::string want = run({{-1, false, cut(drop), "", ""}})[0].text;
        CHECK(!want.empty());
        std::vector<Stream> streams;
        for (const int packet_ms : {20, 50, 100, 160, 320, 0}) {
            for (const bool stalls : {false, true}) streams.push_back({packet_ms, stalls, cut(drop), "", ""});
        }
        size_t differing = 0;
        for (const Stream & st : run(std::move(streams))) {
            const size_t n = word_distance(st.text, want);
            if (n > 0) std::printf("packets of %d ms%s, %zu word(s) differ\n  %s\n  alone: %s\n", st.packet_ms, st.stalls ? ", stalling" : "", n, st.text.c_str(), want.c_str());
            differing += n;
        }
        std::printf("nemotron (%s): 12 streams in packets of 20 to 700 ms, %zu word(s) differ from the audio in one piece\n", model_path, differing);
        CHECK(differing == 0);
    }
#else
    (void) model_path;
    (void) wav;
    (void) device;
#endif
}

static void test_checkpoints() {
    const char * gguf = std::getenv("VWEDJAT_TEST_NEMOTRON");
    const char * st   = std::getenv("VWEDJAT_TEST_NEMOTRON_SAFETENSORS");
    const char * wav  = std::getenv("VWEDJAT_TEST_NEMOTRON_WAV");
    if (gguf && st) {
        test_formats_agree(gguf, st);
    } else {
        std::printf("skipped the format comparison (set VWEDJAT_TEST_NEMOTRON and VWEDJAT_TEST_NEMOTRON_SAFETENSORS)\n");
    }
    if (!gguf && !st) return;
    const char * device = model_test_device();
    if (!device) {
        std::printf("skipped the tests that run the model: they need a GPU\n");
        return;
    }
    std::printf("the model runs on %s\n", device);
    for (const char * path : {gguf, st}) { // the float weights' outputs are held to a bound
        if (path) test_encoder_batches(path, wav, device);
    }
    test_encoder_ring(st ? st : gguf, wav, device);
    test_encoder_first_chunk(st ? st : gguf, wav, device);
    test_language(st ? st : gguf, device);
    if (!wav) {
        std::printf("skipped the transcription (set VWEDJAT_TEST_NEMOTRON_WAV)\n");
        return;
    }
    test_batches(gguf ? gguf : st, wav, device);
    if (st) test_packets(st, wav, device); // float weights: another batch does not change a word
    const std::string a = gguf ? transcribe(gguf, wav, device) : "";
    const std::string b = st ? transcribe(st, wav, device) : "";
    if (gguf && st) CHECK(a == b);
}

int main() {
    test_features();
    test_detokenize();
    test_language_prompt();
    test_rel_scores();
    test_padding_rows();
    test_encoder_window(4);
    test_encoder_window(1); // a chunk is a frame
    test_checkpoints();
    std::printf("test_nemotron: ok\n");
    return 0;
}
