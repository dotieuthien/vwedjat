// Writes tiny checkpoints in both formats and checks that each loads into the right model.

#include <vwedjat/schedulers.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// HF-style folder: config.json + model.safetensors holding one F32 tensor of 4 values
static std::string write_safetensors_dir(const fs::path & dir, const std::string & config) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << config;

    const std::string header = R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header << std::string(16, '\0');
    return dir.string();
}

static std::string write_nemotron_gguf(const fs::path & dir) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str (g, "general.architecture", "asr");
    gguf_set_val_str (g, "asr.head_type", "rnnt");
    gguf_set_val_u32 (g, "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_u32 (g, "asr.preprocessor.features", 128);
    gguf_set_val_u32 (g, "asr.encoder.n_layers", 24);
    gguf_set_val_u32 (g, "asr.encoder.d_model", 1024);
    gguf_set_val_u32 (g, "asr.encoder.subsampling_factor", 8);
    gguf_set_val_bool(g, "asr.encoder.cache_supported", true);
    gguf_set_val_u32 (g, "asr.encoder.train_right_ctx", 1);
    gguf_set_val_u32 (g, "asr.rnnt.vocab_size", 1024);
    gguf_set_val_u32 (g, "asr.rnnt.joint_dim", 640);
    const std::string path = (dir / "nemotron.gguf").string();
    CHECK(gguf_write_to_file(g, path.c_str(), true));
    gguf_free(g);
    return path;
}

// the hparams of zeroweight-ai/ZeroTTS-GGUF, and with `full` those our converter adds
static std::string write_zerotts_gguf(const fs::path & dir, bool full) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str (g, "general.architecture", "zerotts");
    gguf_set_val_u32 (g, "zerotts.d_model", 768);
    gguf_set_val_u32 (g, "zerotts.n_heads", 12);
    gguf_set_val_u32 (g, "zerotts.n_layers", 9);
    gguf_set_val_u32 (g, "zerotts.d_ff", 3072);
    gguf_set_val_u32 (g, "zerotts.local_n_layers", 4);
    gguf_set_val_u32 (g, "zerotts.local_n_heads", 8);
    gguf_set_val_u32 (g, "zerotts.local_d_ff", 2048);
    gguf_set_val_u32 (g, "zerotts.n_depth", 17);
    gguf_set_val_u32 (g, "zerotts.num_codebooks", 16);
    gguf_set_val_u32 (g, "zerotts.codebook_size", 1024);
    gguf_set_val_u32 (g, "zerotts.vocab_size", 8192);
    gguf_set_val_u32 (g, "zerotts.n_voice_queries", 10);
    gguf_set_val_bool(g, "zerotts.cross_qk_norm", true);
    if (full) { // the codec of MOSS-Audio-Tokenizer-Nano
        auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, ("zerotts.codec." + key).c_str(), v); };
        u32("sample_rate", 48000);
        u32("frame_length", 3840);
        u32("channel_count", 2);
        u32("code_dim", 768);
        u32("rvq_dim", 512);
        u32("codebook_dim", 8);
        u32("codebook_size", 1024);
        u32("patch", 4);
        u32("stage_count", 4);
        gguf_set_val_str(g, "zerotts.codec.quantizer", "rlfq");
        struct Stage { uint32_t in, out, layers, patch; float context_s; };
        const Stage stages[] = {{192, 768, 4, 2, 10.0f}, {384, 768, 2, 2, 8.0f}, {384, 768, 2, 2, 6.0f}, {384, 240, 4, 240, 4.0f}};
        for (int s = 0; s < 4; ++s) {
            const std::string st = "stage." + std::to_string(s) + ".";
            u32(st + "input_length", stages[s].in);
            u32(st + "output_length", stages[s].out);
            u32(st + "block_count", stages[s].layers);
            u32(st + "patch", stages[s].patch);
            u32(st + "embedding_length", 256);
            u32(st + "feed_forward_length", 1024);
            u32(st + "attention.head_count", 4);
            gguf_set_val_f32(g, ("zerotts.codec." + st + "context_seconds").c_str(), stages[s].context_s);
            gguf_set_val_f32(g, ("zerotts.codec." + st + "rope.freq_base").c_str(), 10000.0f);
            gguf_set_val_f32(g, ("zerotts.codec." + st + "attention.layer_norm_epsilon").c_str(), 1e-5f);
        }
    }
    const std::string path = (dir / (full ? "zerotts.gguf" : "zerotts_backbone.gguf")).string();
    CHECK(gguf_write_to_file(g, path.c_str(), true));
    gguf_free(g);
    return path;
}

// the scheduler of each stage, by name: the model's own, <model>_<stage>_<core>
static std::vector<std::string> scheduler_names(const Model & m) {
    std::vector<std::string> names;
    for (const StageConfig & stage : m.pipeline_config().stages) names.push_back(stage_scheduler(m, stage)->name());
    return names;
}

static void check_nemotron(const Model & m) {
    CHECK(std::string(m.arch()) == "nemotron-3.5-asr-streaming");
    CHECK(m.task() == Task::ASR);
    CHECK(m.sample_rate() == 16000);
    const PipelineConfig config = m.pipeline_config();
    CHECK(config.stages.size() == 3);
    CHECK(config.stages[0].name == "features" && config.stages[0].next == "encoder");
    CHECK(config.stages[1].name == "encoder"  && config.stages[1].next == "decoder");
    CHECK(config.stages[2].name == "decoder"  && config.stages[2].next.empty());
    CHECK(config.stages[0].params.chunk == 32 * 16 * 160); // 32 chunks of (1 + 1) * 8 mel frames of 160 samples
    CHECK(config.stages[0].scheduler == SchedulerKind::Session);
    CHECK(config.stages[1].scheduler == SchedulerKind::StreamingSimple && config.stages[2].scheduler == SchedulerKind::StreamingSimple);
    CHECK(scheduler_names(m) == (std::vector<std::string>{"nemotron_features_session_scheduler",
                                                          "nemotron_encoder_streaming_simple_scheduler",
                                                          "nemotron_decoder_streaming_simple_scheduler"}));
    CHECK(m.capabilities().transcription && m.capabilities().realtime && !m.capabilities().speech);

    // the front end runs on the samples it has: an encoder chunk is complete before a whole
    // chunk of samples is in (the first one 9 mel frames, 8 * 160 + 256 samples, into the
    // stream), and waiting for the rest would delay a live stream's text
    {
        const auto front_ptr = stage_scheduler(m, config.stages[0]);
        Scheduler & front = *front_ptr;
        const RequestId id = front.submit();
        ScheduleBatch batch;
        CHECK(!front.next_batch(batch));
        front.push_input(id, 8 * 160 + 256);
        CHECK(front.next_batch(batch));
        CHECK(batch.items.size() == 1 && batch.items[0].n_units == 8 * 160 + 256);
        front.commit(batch);
        // an uploaded file moves 32 chunks a step
        const int64_t step = config.stages[0].params.chunk;
        front.push_input(id, step + 100, /*close =*/ true);
        CHECK(front.next_batch(batch));
        CHECK(batch.items.size() == 1 && batch.items[0].n_units == step);
        front.commit(batch);
        CHECK(front.next_batch(batch));
        CHECK(batch.items.size() == 1 && batch.items[0].n_units == 100);
        front.commit(batch);
    }

    // the encoder runs a stream on the frames it has: waiting for a whole chunk of them
    // would delay a live stream. Its first chunk is 9 mel frames, the others 16 more each.
    const SchedulerParams & enc = config.stages[1].params;
    const auto s_ptr = stage_scheduler(m, config.stages[1]);
    Scheduler & s = *s_ptr;
    const int64_t chunk = enc.chunk / 32, frame = chunk / 16; // a stream gives a call up to 32 chunks
    CHECK(chunk * 32 == enc.chunk && frame * 16 == chunk);
    std::vector<RequestId> ids;
    for (int i = 0; i < enc.max_batch_size + 1; ++i) {
        ids.push_back(s.submit());
        s.push_input(ids.back(), 8 * frame);
    }
    ScheduleBatch batch;
    CHECK(s.next_batch(batch));
    CHECK(int(batch.items.size()) == enc.max_batch_size); // streams share a batch, up to max_batch_size
    CHECK(batch.items[0].n_units == 8 * frame);
    s.commit(batch);
    CHECK(s.next_batch(batch)); // the one that found no place
    CHECK(batch.items.size() == 1 && batch.items[0].id == ids.back());
    s.commit(batch);

    // A round is about one call: files share 32 chunks, the same power of two each, on whole
    // chunks, and what they do not get waits for the next round. A stream with at most a chunk
    // waiting comes first and gives all it has.
    auto item = [&](RequestId id) {
        const auto it = std::find_if(batch.items.begin(), batch.items.end(), [&](const BatchItem & x) { return x.id == id; });
        CHECK(it != batch.items.end());
        return *it;
    };
    const int64_t file = (9 + 16 * 99) * frame - 8 * frame + 5 * frame; // up to 100 chunks and 5 frames, after the 8 that ran
    for (int i = 0; i < 4; ++i) s.push_input(ids[size_t(i)], file, /*close =*/ true);
    s.push_input(ids[4], 9 * frame);  // a live stream: its first chunk is whole now
    s.push_input(ids[5], 3 * frame);  // and one with no whole chunk
    CHECK(s.next_batch(batch));
    CHECK(batch.items.size() == 6);
    CHECK(batch.items[0].id == ids[4] && batch.items[0].n_units == 9 * frame);
    CHECK(batch.items[1].id == ids[5] && batch.items[1].n_units == 3 * frame);
    for (int i = 0; i < 4; ++i) {
        const BatchItem f = item(ids[size_t(i)]);
        CHECK(f.phase == Phase::Prefill && f.pos + f.n_units == (9 + 16 * 7) * frame); // 4 files, 8 chunks each
    }
    s.commit(batch);
    // two of them left: 16 chunks each
    CHECK(s.cancel(ids[2]) && s.cancel(ids[3]));
    CHECK(s.next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(item(ids[0]).pos + item(ids[0]).n_units == (9 + 16 * 23) * frame);
    CHECK(item(ids[1]).n_units == 16 * chunk);
    s.commit(batch);
    // alone: 32 chunks a round, then the 12 that are left with the frames after them, then
    // one Decode item to flush the stream
    CHECK(s.cancel(ids[1]));
    for (int i = 0; i < 2; ++i) {
        CHECK(s.next_batch(batch));
        CHECK(batch.items.size() == 1 && batch.items[0].n_units == 32 * chunk);
        s.commit(batch);
    }
    CHECK(s.next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].phase == Phase::Prefill && batch.items[0].n_units == (12 * 16 + 5) * frame);
    s.commit(batch);
    CHECK(s.next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == ids[0] && batch.items[0].phase == Phase::Decode);

    // the decoder takes 8 chunks of a stream a round: its rounds cost by their longest item
    {
        const SchedulerParams & dec = config.stages[2].params;
        const auto d_ptr = stage_scheduler(m, config.stages[2]);
        Scheduler & d = *d_ptr;
        const int64_t step = dec.chunk / 8;
        const RequestId a = d.submit(), b = d.submit();
        d.push_input(a, 20 * step);
        d.push_input(b, step);
        CHECK(d.next_batch(batch));
        CHECK(batch.items.size() == 2 && batch.items[0].id == b && batch.items[0].n_units == step);
        CHECK(batch.items[1].id == a && batch.items[1].n_units == 8 * step);
    }
    for (const StageConfig & stage : config.stages) {
        CHECK(stage.params.max_slots == SchedulerParams{}.max_slots); // the engine's limit: nothing in the model needs another
    }

    // a batch larger than a round's 32 files (--asr.engine.max_batch_size 256): the files
    // past them wait for the next round, and are the first of it
    {
        TaskEngineArgs args;
        args.asr.max_slots      = 256;
        args.asr.max_batch_size = 256;
        const StageConfig encoder = resolve_pipeline_config(m, args).stages[1];
        const auto        e_ptr   = stage_scheduler(m, encoder);
        Scheduler &       e       = *e_ptr;
        std::vector<RequestId> files;
        for (int i = 0; i < 40; ++i) {
            files.push_back(e.submit());
            e.push_input(files.back(), (9 + 16 * 9) * frame, /*close =*/ true); // 10 chunks
        }
        ScheduleBatch round;
        CHECK(e.next_batch(round));
        CHECK(round.items.size() == 32);
        for (const BatchItem & x : round.items) CHECK(x.n_units == 9 * frame); // a chunk each
        std::vector<RequestId> left;
        for (RequestId id : files) {
            if (std::none_of(round.items.begin(), round.items.end(), [&](const BatchItem & x) { return x.id == id; })) {
                left.push_back(id);
            }
        }
        CHECK(left.size() == 8);
        e.commit(round);
        CHECK(e.next_batch(round));
        CHECK(round.items.size() == 32);
        for (RequestId id : left) {
            CHECK(std::any_of(round.items.begin(), round.items.end(), [&](const BatchItem & x) { return x.id == id; }));
        }
    }

    PipelineRunner runner(m);                         // every stage gets a model runner
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";

    // the fake checkpoints have hparams but no tensors
    LoadOptions header_only;
    header_only.weights = false;

    // Nemotron, GGUF
    check_nemotron(*load_model(write_nemotron_gguf(dir), header_only));

    // Nemotron, safetensors with transformers' config.json and processor_config.json
    const std::string nemotron_st = write_safetensors_dir(dir / "nemotron_st", R"({
        "model_type": "nemotron3_5_asr", "vocab_size": 1024, "decoder_hidden_size": 640,
        "encoder_config": {"model_type": "nemotron_asr_streaming_encoder", "num_hidden_layers": 24,
                           "hidden_size": 1024, "subsampling_factor": 8, "sliding_window": 71,
                           "default_num_lookahead_tokens": 1}
    })");
    std::ofstream(fs::path(nemotron_st) / "processor_config.json") << R"({
        "feature_extractor": {"sampling_rate": 16000, "feature_size": 128, "hop_length": 160, "win_length": 400}
    })";
    check_nemotron(*load_model(nemotron_st, header_only));

    // Zipformer2, safetensors with the config.json of tools/convert/zipformer_to_safetensors.py:
    // encoder.causal picks the streaming or the offline model
    auto zipformer_config = [](bool causal) {
        return std::string(R"({
            "architecture": "zipformer2-transducer", "sample_rate": 16000,
            "fbank": {"num_mel_bins": 80},
            "encoder": {"num_encoder_layers": [2, 2, 3, 4, 3, 2], "downsampling_factor": [1, 2, 4, 8, 4, 2],
                        "feedforward_dim": [512, 768, 1024, 1536, 1024, 768], "num_heads": [4, 4, 4, 8, 4, 4],
                        "encoder_dim": [192, 256, 384, 512, 384, 256], "cnn_module_kernel": [31, 31, 15, 15, 15, 31],
                        "query_head_dim": 32, "value_head_dim": 12, "pos_head_dim": 4, "pos_dim": 48,
                        "output_downsampling_factor": 2, )") +
               (causal ? R"("causal": true, "chunk_size": 16, "left_context_frames": 128)" : R"("causal": false)") + R"(},
            "decoder": {"vocab_size": 500, "decoder_dim": 512, "context_size": 2, "blank_id": 0},
            "joiner": {"joiner_dim": 512}
        })";
    };
    auto check_zipformer = [](const Model & m, const char * arch) {
        CHECK(std::string(m.arch()) == arch);
        CHECK(m.task() == Task::ASR);
        CHECK(m.sample_rate() == 16000);
        PipelineRunner runner(m);
        return m.pipeline_config();
    };
    const PipelineConfig streaming = check_zipformer(
        *load_model(write_safetensors_dir(dir / "zipformer_streaming", zipformer_config(true)), header_only),
        "zipformer-asr-streaming");
    CHECK(streaming.stages.size() == 1);
    CHECK(scheduler_names(*load_model((dir / "zipformer_streaming").string(), header_only)) ==
          std::vector<std::string>{"zipformer_streaming_asr_session_scheduler"});
    CHECK(load_model((dir / "zipformer_streaming").string(), header_only)->capabilities().realtime);
    CHECK(streaming.stages[0].name == "asr" && streaming.stages[0].scheduler == SchedulerKind::Session);
    CHECK(streaming.stages[0].params.chunk == 32 * 160); // 2 * chunk_size fbank frames of 160 samples
    CHECK(!streaming.audio_chunking.enabled); // a stream takes its audio as it comes
    const auto offline = load_model(write_safetensors_dir(dir / "zipformer_offline", zipformer_config(false)), header_only);
    const PipelineConfig offline_config = check_zipformer(*offline, "zipformer-asr-offline");
    // the encoder on one thread, the greedy search on another
    CHECK(offline_config.stages.size() == 2);
    CHECK(offline_config.stages[0].name == "encoder" && offline_config.stages[0].next == "decoder");
    CHECK(offline_config.stages[1].name == "decoder" && offline_config.stages[1].next.empty());
    CHECK(offline_config.stages[0].scheduler == SchedulerKind::Simple && offline_config.stages[1].scheduler == SchedulerKind::Simple);
    CHECK(scheduler_names(*offline) == (std::vector<std::string>{"zipformer_offline_encoder_simple_scheduler",
                                                                 "zipformer_offline_decoder_simple_scheduler"}));
    CHECK(offline->capabilities().transcription && !offline->capabilities().realtime); // waits for whole utterances
    CHECK(offline_config.audio_chunking.enabled); // the server splits long uploads into utterances
    const SchedulerParams params = offline_config.stages[0].params;
    {
        // the offline stage batches whole requests while the batch padded to its longest fits
        const int64_t s = 16000, budget = params.max_batch_units;
        CHECK(budget == 240 * s);
        const int64_t secs[5] = {40, 80, 40, 100, 4};
        auto batch_of = [&](int64_t second) {
            const auto sched = stage_scheduler(*offline, offline_config.stages[0]);
            CHECK(std::string(sched->name()) == "zipformer_offline_encoder_simple_scheduler");
            for (int i = 0; i < 5; ++i) {
                const RequestId id = sched->submit();
                CHECK(id == i);
                // the first is still receiving: not ready
                sched->push_input(id, (i == 1 ? second : secs[i]) * s, /*close=*/i != 0);
            }
            ScheduleBatch batch;
            CHECK(sched->next_batch(batch));
            return batch;
        };
        // 80 s, then 40 s (2 x 80 = 160 s), then 100 s would make 3 x 100 = 300 s: the batch
        // ends there, the 4 s request after it waits rather than pass the 100 s one
        ScheduleBatch batch = batch_of(80);
        CHECK(batch.items.size() == 2 && batch.items[0].id == 1 && batch.items[1].id == 2);
        CHECK(batch.items[0].n_units == 80 * s && batch.items[0].pos == 0);
        // a request longer than the budget runs alone
        batch = batch_of(300);
        CHECK(batch.items.size() == 1 && batch.items[0].id == 1);
    }

    // CosyVoice3, safetensors
    auto tts = load_model(write_safetensors_dir(dir / "cosyvoice3_st", R"({
        "model_type": "cosyvoice3", "sample_rate": 24000, "token_rate": 25,
        "llm": {"n_layer": 24, "n_embd": 896, "speech_vocab_size": 6561}
    })"), header_only);
    CHECK(std::string(tts->arch()) == "cosyvoice-3-tts-streaming");
    CHECK(tts->task() == Task::TTS);
    CHECK(tts->sample_rate() == 24000);
    const PipelineConfig config = tts->pipeline_config();
    CHECK(config.stages.size() == 3);
    CHECK(config.stages[0].scheduler == SchedulerKind::Simple           && config.stages[0].next == "tts_engine");
    CHECK(config.stages[1].scheduler == SchedulerKind::Omni             && config.stages[1].next == "vocoder");
    CHECK(config.stages[2].scheduler == SchedulerKind::StreamingVocoder && config.stages[2].next.empty());
    CHECK(scheduler_names(*tts) == (std::vector<std::string>{"cosyvoice3_preprocessing_simple_scheduler",
                                                             "cosyvoice3_tts_engine_omni_scheduler",
                                                             "cosyvoice3_vocoder_streaming_vocoder_scheduler"}));
    CHECK(tts->capabilities().speech && !tts->capabilities().transcription && !tts->capabilities().realtime);
    PipelineRunner runner(*tts);

    // ZeroTTS, GGUF
    {
        const auto zero = load_model(write_zerotts_gguf(dir, true), header_only);
        CHECK(std::string(zero->arch()) == "zerotts-tts-streaming");
        CHECK(zero->task() == Task::TTS);
        CHECK(zero->sample_rate() == 48000);
        CHECK(zero->capabilities().speech && !zero->capabilities().transcription && !zero->capabilities().realtime);
        const PipelineConfig zc = zero->pipeline_config();
        CHECK(zc.stages.size() == 3);
        CHECK(zc.stages[0].name == "preprocessing" && zc.stages[0].scheduler == SchedulerKind::Simple && zc.stages[0].next == "tts_engine");
        CHECK(zc.stages[1].name == "tts_engine" && zc.stages[1].scheduler == SchedulerKind::Omni && zc.stages[1].next == "vocoder");
        CHECK(zc.stages[2].name == "vocoder" && zc.stages[2].scheduler == SchedulerKind::StreamingVocoder && zc.stages[2].next.empty());
        CHECK(scheduler_names(*zero) == (std::vector<std::string>{"zerotts_preprocessing_simple_scheduler",
                                                                  "zerotts_tts_engine_omni_scheduler",
                                                                  "zerotts_vocoder_streaming_vocoder_scheduler"}));
        PipelineRunner zero_runner(*zero);

        // the vocoder takes whole frames of 16 codes: one frame first, then as many as it
        // has decoded so far, up to 16 frames; what is left when the input ends
        const auto voc_ptr = stage_scheduler(*zero, zc.stages[2]);
        Scheduler & voc = *voc_ptr;
        const RequestId id = voc.submit();
        ScheduleBatch batch;
        CHECK(!voc.next_batch(batch));
        const int64_t frame = 16;
        voc.push_input(id, 100 * frame);
        int64_t pos = 0;
        for (int64_t frames : {1, 2, 4, 8, 16, 16, 16, 16, 16}) {
            CHECK(voc.next_batch(batch));
            CHECK(batch.items.size() == 1 && batch.items[0].pos == pos && batch.items[0].n_units == frames * frame);
            voc.commit(batch);
            pos += frames * frame;
        }
        CHECK(!voc.next_batch(batch)); // 5 frames left: less than a chunk
        voc.push_input(id, 0, /*close =*/ true);
        CHECK(voc.next_batch(batch));
        CHECK(batch.items[0].n_units == 5 * frame);
        voc.commit(batch);
        CHECK(voc.pop_done().size() == 1);

        // the published GGUF is the backbone only: it is described, and says so
        const auto backbone = load_model(write_zerotts_gguf(dir, false), header_only);
        CHECK(std::string(backbone->arch()) == "zerotts-tts-streaming");
        CHECK(backbone->describe().find("backbone only") != std::string::npos);
    }

    // unknown format
    bool threw = false;
    try { load_model((dir / "model.bin").string(), header_only); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    return 0;
}
