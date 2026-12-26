// Nemotron ASR pieces that need no checkpoint (log-mel, detokenize), and with the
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
// with or without a WAV: one encoder graph for several streams against a graph per stream. With both checkpoints: the computed positional encoding and mel filterbank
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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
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
static void test_rel_shift() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { init_backends(); cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    CHECK(cpu);
    GraphRunner gr(cpu, 1);
    // chunks of 2 frames, 6 keys in the ring, a call of 3 chunks: 7 positions, as the
    // encoder's kv + chunk - 1, and 12 keys
    const int64_t n_pos = 7, n_frames = 6, n_keys = 12, r = 2;
    ggml_context * ctx = gr.begin();
    ggml_tensor *  in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_pos, n_frames, r);
    ggml_set_input(in);
    ggml_tensor * out = rel_shift(ctx, in, n_keys);
    ggml_set_output(out);
    ggml_cgraph * gf = gr.graph(out);
    gr.alloc(gf);
    const auto score = [](int64_t p, int64_t i, int64_t k) { return float(1 + p + 10 * i + 100 * k); };
    std::vector<float> a(size_t(n_pos * n_frames * r));
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < n_frames; ++i) {
            for (int64_t p = 0; p < n_pos; ++p) a[size_t((k * n_frames + i) * n_pos + p)] = score(p, i, k);
        }
    }
    ggml_backend_tensor_set(in, a.data(), 0, ggml_nbytes(in));
    gr.compute(gf);
    CHECK(out->ne[0] == n_keys && out->ne[1] == n_frames && out->ne[2] == r);
    std::vector<float> b(size_t(n_keys * n_frames * r));
    ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t i = 0; i < n_frames; ++i) {
            // a later frame's last positions are keys after the newest: not there
            for (int64_t p = 0; p < n_pos && p + i + 1 < n_keys; ++p) {
                CHECK(b[size_t((k * n_frames + i) * n_keys + p + i + 1)] == score(p, i, k));
            }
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

// Several chunks of a stream in one encoder call give what the chunks give one call
// each, and leave the caches the same for the calls after: slot 0 takes the stream a chunk
// at a time, slot 1 in calls of different sizes, one of them longer than the ring. Slot 2
// takes the same stream a call behind and shares slot 1's calls, at its own place in the
// stream and in its ring.
static void test_encoder_chunks(const char * model_path, const char * wav, const char * device_name) {
    const ggml_backend_dev_t device = find_device(device_name);
    auto ml = ModelLoader::open(model_path);
    Shared s;
    std::unique_ptr<Weights> weights;
    load(*ml, device, s, weights);
    const Params & p = s.p;

    const int T = int(p.chunk_enc()), window = int(p.left_context) / T + 1;
    const std::vector<int> calls = {3, 2, 5, window + 2, 1, 3}; // the first has the stream's first chunk
    int n_chunks = 0;
    for (const int n : calls) n_chunks += n;
    const std::vector<float> mel = stream_mel(s, wav, n_chunks);

    GraphRunner gr(device);
    Encoder enc(s, gr, 3, 2);
    const auto it = s.prompt_ids.find("auto");
    const int prompt = it == s.prompt_ids.end() ? -1 : it->second;
    auto input = [&](int slot, int chunk) {
        const float * frames = mel.data() + size_t(chunk) * p.chunk_frames() * p.n_mels;
        return EncoderInput{slot, frames, std::min(chunk * T, int(p.left_context)), prompt, chunk == 0};
    };
    for (int slot = 0; slot < 3; ++slot) enc.reset_slot(slot);
    std::vector<float> one, a, b;
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        enc.forward({input(0, chunk)}, one);
        a.insert(a.end(), one.begin(), one.end());
    }
    const size_t chunk_floats = size_t(T) * p.joint_dim;
    double worst = 0;
    int at[2] = {0, 0}; // the chunks slots 1 and 2 have had
    for (size_t k = 0; k < calls.size(); ++k) {
        const int n = calls[k];
        std::vector<EncoderInput> items;
        for (int j = 0; j < (k == 0 ? 1 : 2); ++j) items.push_back(input(1 + j, at[j])); // slot 2 starts a call later
        enc.forward(items, b, n);
        CHECK(b.size() == items.size() * size_t(n) * chunk_floats);
        for (size_t g = 0; g < items.size(); ++g) {
            const size_t from = size_t(at[g]) * chunk_floats, to = g * size_t(n) * chunk_floats;
            double err = 0, norm = 0;
            for (size_t j = 0; j < size_t(n) * chunk_floats; ++j) {
                err  += double(a[from + j] - b[to + j]) * (a[from + j] - b[to + j]);
                norm += double(a[from + j]) * a[from + j];
            }
            CHECK(norm > 0);
            worst = std::max(worst, std::sqrt(err / norm));
            at[g] += n;
        }
    }
    // The products of a longer call sum in another order: 1e-2 on CUDA with float weights.
    // A mask that leaves a chunk the ring's oldest block gives 0.47, one that leaves it the
    // chunks after it 1.0, the first stream's mask for the second 0.83.
    const bool unchecked = quantized_activations(device, s);
    std::printf("nemotron (%s): calls of several chunks against a chunk a call, relative error up to %.1e%s\n", model_path, worst,
                unchecked ? " (not checked: quantized activations)" : "");
    if (!unchecked) CHECK(worst < 0.2);

    auto distance = [&](const std::vector<float> & got, size_t count) { // from the first frames of `a`
        double err = 0, norm = 0;
        for (size_t j = 0; j < count; ++j) {
            err  += double(a[j] - got[j]) * (a[j] - got[j]);
            norm += double(a[j]) * a[j];
        }
        return std::sqrt(err / norm);
    };

    // A stream at its end fills a longer call with zero frames: the chunks it has come out
    // the same. Three chunks of the stream in a call of five.
    std::vector<float> ending(mel.begin(), mel.begin() + std::ptrdiff_t((p.chunk_mel() + 2 * p.chunk_frames()) * p.n_mels));
    ending.resize(size_t(p.chunk_mel() + 4 * p.chunk_frames()) * p.n_mels, 0.0f);
    enc.reset_slot(1);
    enc.forward({{1, ending.data(), 0, prompt, true}}, b, 5);
    const double filled = distance(b, 3 * chunk_floats);
    std::printf("nemotron (%s): three chunks in a call filled up to five, relative error %.1e\n", model_path, filled);
    if (!unchecked) CHECK(filled < 0.2);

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
    const size_t chunk = size_t(stage.params.chunk) / 32; // a step takes up to 32 chunks: feed one, so that the streams overlap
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
    test_encoder_chunks(st ? st : gguf, wav, device);
    if (!wav) {
        std::printf("skipped the transcription (set VWEDJAT_TEST_NEMOTRON_WAV)\n");
        return;
    }
    test_batches(gguf ? gguf : st, wav, device);
    const std::string a = gguf ? transcribe(gguf, wav, device) : "";
    const std::string b = st ? transcribe(st, wav, device) : "";
    if (gguf && st) CHECK(a == b);
}

int main() {
    test_features();
    test_detokenize();
    test_rel_shift();
    test_checkpoints();
    std::printf("test_nemotron: ok\n");
    return 0;
}
