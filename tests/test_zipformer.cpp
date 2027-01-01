// Offline Zipformer with a real checkpoint (https://huggingface.co/dotieuthien/zipformer-en):
//   VWEDJAT_TEST_ZIPFORMER_OFFLINE=<folder with config.json and model.safetensors>
//   VWEDJAT_TEST_ZIPFORMER_WAVS=<16 kHz mono WAVs of different lengths, separated by ','>
//   VWEDJAT_TEST_DEVICE=<device, e.g. CPU>   (default: the first GPU, else the CPU)
// Utterances of different lengths run in one batch (padded to the longest) must give the
// same encoder output as each alone (within the float error of the different kernel
// shapes), and the same text, in any order and with a repeated one. The fbank computed in
// the graph (the encoder stage's on CUDA) must match the C++ one.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio/audio.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace vwedjat;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1);                                                         \
        }                                                                          \
    } while (0)

#ifdef VWEDJAT_TEST_HAS_WAV
static std::vector<float> read_wav(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());
    CHECK(audio.sample_rate == 16000);
    return audio.samples;
}

// texts of the utterances `order` (indices into pcm), all in one batch of each stage, slot
// k for the k-th
static std::vector<std::string> run(ModelRunner & encoder, ModelRunner & decoder, const std::vector<std::vector<float>> & pcm,
                                    const std::vector<size_t> & order) {
    static RequestId next_id = 0;
    ScheduleBatch batch;
    std::vector<StagePayload> inputs;
    for (size_t k = 0; k < order.size(); ++k) {
        StagePayload in;
        in.pcm = pcm[order[k]];
        batch.items.push_back({next_id++, int(k), Phase::Prefill, 0, in.n_units()});
        inputs.push_back(std::move(in));
    }
    std::vector<ModelRunnerOutput> out = encoder.run_batch(batch, inputs);
    CHECK(out.size() == order.size());
    inputs.clear();
    for (size_t k = 0; k < out.size(); ++k) {
        CHECK(out[k].id == batch.items[k].id && out[k].finished && !out[k].data.features.empty());
        batch.items[k].n_units = out[k].data.n_units();
        inputs.push_back(std::move(out[k].data));
    }
    out = decoder.run_batch(batch, inputs);
    CHECK(out.size() == order.size());
    std::vector<std::string> texts;
    for (size_t k = 0; k < out.size(); ++k) {
        CHECK(out[k].id == batch.items[k].id && out[k].finished);
        texts.push_back(out[k].data.text);
    }
    return texts;
}

// The encoder output of each utterance in batches against alone: the largest difference
// relative to the largest value of the output alone. The CPU gives the same math up to
// float rounding (1e-5); GPU matmul kernels round their operands to half and pick other
// tiles for other lengths (1e-3, about 2^-11; Metal alone is ~1e-2 from the CPU alone).
static void test_encoder(const char * model_path, const std::vector<std::vector<float>> & pcm,
                         const std::vector<std::vector<size_t>> & orders) {
    namespace zo = zipformer_asr_offline;
    const char * dev_name = std::getenv("VWEDJAT_TEST_DEVICE");
    ggml_backend_dev_t dev = find_device(dev_name ? dev_name : "");
    auto ml = ModelLoader::open(model_path);
    zo::Shared s;
    std::unique_ptr<Weights> weights;
    zo::load(*ml, dev, s, weights);
    zo::Fbank fbank(s.p);
    GraphRunner gr(dev);
    zo::Encoder encoder(s, gr);
    const double tol = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? 1e-5 : 1e-3;
    auto max_diff = [](const std::vector<float> & got, const std::vector<float> & want, double & scale) {
        CHECK(got.size() == want.size());
        double diff = 0;
        scale = 0;
        for (size_t j = 0; j < want.size(); ++j) {
            diff  = std::max(diff, double(std::fabs(got[j] - want[j])));
            scale = std::max(scale, double(std::fabs(want[j])));
        }
        return diff;
    };

    std::vector<std::vector<float>> feats(pcm.size()), alone(pcm.size());
    for (size_t i = 0; i < pcm.size(); ++i) {
        const int64_t n = int64_t(pcm[i].size());
        fbank.compute(pcm[i], 0, n, 0, fbank.frames_ready(n, true), feats[i]);
        std::vector<std::vector<float>> o;
        encoder.forward({feats[i]}, o);
        alone[i] = o[0];
        CHECK(!alone[i].empty());
    }
    for (const auto & order : orders) {
        std::vector<std::vector<float>> in, out;
        for (size_t i : order) in.push_back(feats[i]);
        encoder.forward(in, out);
        CHECK(out.size() == order.size());
        for (size_t k = 0; k < order.size(); ++k) {
            double scale = 0;
            const double diff = max_diff(out[k], alone[order[k]], scale);
            std::printf("zipformer offline (%s): encoder, utterance %zu in a batch of %zu: max diff %.2e of max %.2f\n",
                        ggml_backend_dev_name(dev), order[k], order.size(), diff, scale);
            CHECK(diff <= tol * scale);
        }
    }

    // The fbank in the graph: the log-mel values of the C++ fbank (double FFT) up to the
    // float rounding of its products (~5e-4 on the CPU), and then the same encoder output
    // in one padded batch as each utterance alone from the C++ fbank.
    std::vector<const std::vector<float> *> all;
    for (const std::vector<float> & p : pcm) all.push_back(&p);
    std::vector<std::vector<float>> graph_fbank, from_pcm;
    encoder.fbank(all, graph_fbank);
    encoder.forward_pcm(all, from_pcm);
    for (size_t i = 0; i < pcm.size(); ++i) {
        double scale = 0;
        const double fb = max_diff(graph_fbank[i], feats[i], scale);
        const double diff = max_diff(from_pcm[i], alone[i], scale);
        std::printf("zipformer offline (%s): fbank in the graph, utterance %zu: max diff %.2e of the C++ fbank; "
                    "encoder from it %.2e of max %.2f\n", ggml_backend_dev_name(dev), i, fb, diff, scale);
        CHECK(fb <= 2e-3);
        CHECK(diff <= tol * scale);
    }

    // The greedy search in graphs on the device (the decoder stage's on CUDA): the tokens
    // of the search on the CPU, every utterance in one batch, over several graphs of steps.
    zo::Decoder decoder(s, int(pcm.size()));
    std::vector<int> slots, frames;
    std::vector<const float *> enc;
    for (size_t i = 0; i < pcm.size(); ++i) {
        decoder.reset_slot(int(i));
        slots.push_back(int(i));
        enc.push_back(alone[i].data());
        frames.push_back(int(alone[i].size() / s.p.joiner_dim));
        CHECK(frames.back() > zo::Decoder::kGraphSteps);
    }
    const std::vector<std::vector<int32_t>> on_cpu = decoder.greedy(slots, enc, frames);
    GraphRunner gr_dec(dev);
    const std::vector<std::vector<int32_t>> in_graph = decoder.greedy_graph(gr_dec, enc, frames);
    for (size_t i = 0; i < pcm.size(); ++i) {
        std::printf("zipformer offline (%s): greedy in graphs, utterance %zu: %zu tokens, %s the CPU search\n",
                    ggml_backend_dev_name(dev), i, in_graph[i].size(), in_graph[i] == on_cpu[i] ? "the same as" : "NOT the same as");
        CHECK(!on_cpu[i].empty() && in_graph[i] == on_cpu[i]);
    }
}

static void test_batch_matches_alone(const char * model_path, const char * wav_list) {
    std::vector<std::vector<float>> pcm;
    std::stringstream list(wav_list);
    for (std::string path; std::getline(list, path, ',');) {
        if (!path.empty()) pcm.push_back(read_wav(path));
    }
    CHECK(pcm.size() >= 2);

    std::vector<size_t> forward, backward;
    for (size_t i = 0; i < pcm.size(); ++i) {
        forward.push_back(i);
        backward.insert(backward.begin(), i);
    }
    backward.push_back(backward.front()); // the same utterance twice, in two slots
    // first without padding (the batch dimension alone), then padded
    test_encoder(model_path, pcm, {{0, 0}, forward, backward});

    LoadOptions opts;
    if (const char * dev = std::getenv("VWEDJAT_TEST_DEVICE")) opts.device = dev;
    const auto model = load_model(model_path, opts);
    CHECK(std::string(model->arch()) == "zipformer-asr-offline");
    const PipelineConfig config = model->pipeline_config();
    CHECK(config.stages.size() == 2);
    const auto encoder = model->create_model_runner(config.stages[0]);
    const auto decoder = model->create_model_runner(config.stages[1]);
    CHECK(int(pcm.size()) + 1 <= config.stages[0].params.max_batch_size);
    CHECK(int(pcm.size()) + 1 <= config.stages[1].params.max_slots);

    std::vector<std::string> alone;
    for (size_t i = 0; i < pcm.size(); ++i) {
        alone.push_back(run(*encoder, *decoder, pcm, {i})[0]);
        std::printf("zipformer offline, alone %zu (%.2f s): %s\n", i, double(pcm[i].size()) / 16000.0, alone[i].c_str());
        CHECK(!alone[i].empty());
    }

    for (const auto & order : {forward, backward}) {
        const std::vector<std::string> texts = run(*encoder, *decoder, pcm, order);
        for (size_t k = 0; k < order.size(); ++k) {
            if (texts[k] != alone[order[k]]) {
                std::fprintf(stderr, "utterance %zu in a batch of %zu: %s\nalone: %s\n", order[k], order.size(),
                             texts[k].c_str(), alone[order[k]].c_str());
            }
            CHECK(texts[k] == alone[order[k]]);
        }
    }
    std::printf("zipformer offline: %zu utterances give the same text in batches of %zu and %zu as alone\n",
                pcm.size(), forward.size(), backward.size());
}
#endif

int main() {
    const char * model = std::getenv("VWEDJAT_TEST_ZIPFORMER_OFFLINE");
    const char * wavs  = std::getenv("VWEDJAT_TEST_ZIPFORMER_WAVS");
    if (!model || !wavs) {
        std::printf("skipped (set VWEDJAT_TEST_ZIPFORMER_OFFLINE and VWEDJAT_TEST_ZIPFORMER_WAVS)\n");
        return 0;
    }
#ifdef VWEDJAT_TEST_HAS_WAV
    test_batch_matches_alone(model, wavs);
#else
    std::printf("skipped (built without the server's WAV reader)\n");
#endif
    std::printf("test_zipformer: ok\n");
    return 0;
}
