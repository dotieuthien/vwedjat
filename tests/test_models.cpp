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

    // Parakeet TDT: the head type tells it from Nemotron in a GGUF, model_type in transformers' config.json
    auto check_parakeet = [](const Model & m) {
        CHECK(std::string(m.arch()) == "parakeet-tdt-asr-offline");
        CHECK(m.task() == Task::ASR);
        CHECK(m.sample_rate() == 16000);
        const PipelineConfig config = m.pipeline_config();
        CHECK(config.stages.size() == 3);
        CHECK(config.stages[0].name == "features" && config.stages[0].next == "encoder");
        CHECK(config.stages[1].name == "encoder"  && config.stages[1].next == "decoder");
        CHECK(config.stages[2].name == "decoder"  && config.stages[2].next.empty());
        for (const StageConfig & stage : config.stages) CHECK(stage.scheduler == SchedulerKind::Simple);
        CHECK(scheduler_names(m) == (std::vector<std::string>{"parakeet_tdt_features_simple_scheduler",
                                                              "parakeet_tdt_encoder_simple_scheduler",
                                                              "parakeet_tdt_decoder_simple_scheduler"}));
        CHECK(m.capabilities().transcription && !m.capabilities().realtime && !m.capabilities().speech); // waits for whole utterances
        CHECK(config.audio_chunking.enabled); // the server splits long uploads into utterances
        // the front end and the search take a full batch of 30 s requests
        CHECK(config.stages[0].params.max_batch_units == 16 * 30 * 16000);
        CHECK(config.stages[2].params.max_batch_size == 64);
        CHECK(config.stages[2].params.max_batch_units == int64_t(64) * 30 * 100 * 640 / 8);
        // The encoder batches whole requests of similar length, the oldest always among them:
        // a batch is padded to its longest. Units are floats of mel frames, 100 frames a
        // second of 128 bins; a batch holds up to 240 s of padded audio.
        const int64_t s = 100 * 128;
        CHECK(config.stages[1].params.max_batch_units == 240 * s);
        // the ids of each batch in turn, sorted, until `steps` batches or nothing is ready
        const auto pick = [&](const std::vector<double> & secs, int open = -1, int steps = 1) {
            const auto sched = stage_scheduler(m, config.stages[1]);
            for (size_t i = 0; i < secs.size(); ++i) {
                const RequestId id = sched->submit();
                CHECK(id == RequestId(i));
                sched->push_input(id, int64_t(secs[i] * double(s)), /*close =*/ int(i) != open);
            }
            std::vector<std::vector<int>> batches;
            ScheduleBatch batch;
            while (int(batches.size()) < steps && sched->next_batch(batch)) {
                std::vector<int> ids;
                for (const BatchItem & item : batch.items) {
                    CHECK(item.phase == Phase::Prefill && item.pos == 0);
                    CHECK(item.n_units == int64_t(secs[size_t(item.id)] * double(s))); // a whole request
                    ids.push_back(int(item.id));
                }
                std::sort(ids.begin(), ids.end());
                batches.push_back(ids);
            }
            return batches;
        };
        using Batches = std::vector<std::vector<int>>;
        // the requests near the oldest in length; the long and the short one, passed over, run next
        CHECK((pick({10, 30, 11, 9.5, 2, 10.5}, -1, 4) == Batches{{0, 2, 3, 5}, {1}, {4}}));
        // the oldest is never passed over, and nothing of a third of its length is padded up to it
        CHECK((pick({30, 10, 10.5, 11}) == Batches{{0}}));
        // a request still receiving audio is not ready
        CHECK((pick({10, 10, 10}, 1, 2) == Batches{{0, 2}}));
        // 240 s of padded audio: 12 requests of 20 s, of 16 waiting
        CHECK(pick(std::vector<double>(16, 20.0)).at(0).size() == 12);
        // a request longer than that runs alone
        CHECK((pick({300, 300}) == Batches{{0}}));
        PipelineRunner runner(m);       // every stage gets a model runner
    };
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str (g, "general.architecture", "asr");
        gguf_set_val_str (g, "asr.head_type", "tdt");
        gguf_set_val_u32 (g, "asr.preprocessor.sample_rate", 16000);
        gguf_set_val_u32 (g, "asr.preprocessor.features", 128);
        gguf_set_val_u32 (g, "asr.encoder.n_layers", 24);
        gguf_set_val_u32 (g, "asr.encoder.d_model", 1024);
        gguf_set_val_u32 (g, "asr.encoder.subsampling_factor", 8);
        gguf_set_val_u32 (g, "asr.rnnt.vocab_size", 8193);
        gguf_set_val_u32 (g, "asr.rnnt.joint_dim", 640);
        const int32_t durations[] = {0, 1, 2, 3, 4};
        gguf_set_arr_data(g, "asr.tdt.durations", GGUF_TYPE_INT32, durations, 5);
        const std::string path = (dir / "parakeet.gguf").string();
        CHECK(gguf_write_to_file(g, path.c_str(), true));
        gguf_free(g);
        check_parakeet(*load_model(path, header_only));
    }
    const std::string parakeet_st = write_safetensors_dir(dir / "parakeet_st", R"({
        "model_type": "parakeet_tdt", "vocab_size": 8193, "decoder_hidden_size": 640, "durations": [0, 1, 2, 3, 4],
        "encoder_config": {"model_type": "parakeet_encoder", "num_hidden_layers": 24, "hidden_size": 1024,
                           "subsampling_factor": 8}
    })");
    std::ofstream(fs::path(parakeet_st) / "processor_config.json") << R"({
        "feature_extractor": {"sampling_rate": 16000, "feature_size": 128, "hop_length": 160, "win_length": 400}
    })";
    check_parakeet(*load_model(parakeet_st, header_only));

    // Cohere Transcribe 2: a folder with transformers' configs
    {
        const std::string cohere_st = write_safetensors_dir(dir / "cohere_st", R"({
            "model_type": "cohere_asr_v2", "eos_token_id": 3, "decoder_start_token_id": 13764,
            "encoder_config": {"model_type": "cohere_asr_v2_encoder", "num_hidden_layers": 24, "hidden_size": 768,
                               "subsampling_factor": 8},
            "decoder_config": {"model_type": "cohere_asr_v2_decoder", "num_hidden_layers": 4, "hidden_size": 1024,
                               "vocab_size": 16384}
        })");
        std::ofstream(fs::path(cohere_st) / "processor_config.json") << R"({
            "feature_extractor": {"sampling_rate": 16000, "feature_size": 128, "hop_length": 160, "win_length": 400}
        })";
        const auto m = load_model(cohere_st, header_only);
        CHECK(std::string(m->arch()) == "cohere-transcribe-2-asr-offline");
        CHECK(m->task() == Task::ASR);
        CHECK(m->sample_rate() == 16000);
        const PipelineConfig config = m->pipeline_config();
        CHECK(config.stages.size() == 3);
        CHECK(config.stages[0].name == "features" && config.stages[0].next == "encoder");
        CHECK(config.stages[1].name == "encoder"  && config.stages[1].next == "decoder");
        CHECK(config.stages[2].name == "decoder"  && config.stages[2].next.empty());
        CHECK(scheduler_names(*m) == (std::vector<std::string>{"cohere_transcribe_2_features_simple_scheduler",
                                                               "cohere_transcribe_2_encoder_simple_scheduler",
                                                               "cohere_transcribe_2_decoder_omni_scheduler"}));
        CHECK(m->capabilities().transcription && !m->capabilities().realtime && !m->capabilities().speech); // waits for whole utterances
        CHECK(config.audio_chunking.enabled); // the server splits long uploads into utterances
        CHECK(config.stages[0].params.max_batch_units == 16 * 30 * 16000);
        CHECK(config.stages[1].params.max_batch_units == 240 * 100 * 128); // 240 s of padded mel frames
        // The decoder's step takes a token of every request it holds and, whole, the encoder
        // frames of each new one: 30 s are 375 frames of 1024 floats.
        {
            CHECK(config.stages[2].params.max_batch_size == config.stages[2].params.max_slots);
            const auto d = stage_scheduler(*m, config.stages[2]);
            const int64_t frames = 375 * 1024;
            const RequestId a = d->submit();
            d->push_input(a, frames, /*close =*/ true);
            ScheduleBatch batch;
            CHECK(d->next_batch(batch));
            CHECK(batch.items.size() == 1 && batch.items[0].phase == Phase::Prefill && batch.items[0].n_units == frames);
            d->commit(batch);
            for (int i = 0; i < 20; ++i) d->push_input(d->submit(), frames, /*close =*/ true);
            CHECK(d->next_batch(batch));
            CHECK(batch.items.size() == 21);
            CHECK(batch.items[0].id == a && batch.items[0].phase == Phase::Decode);
            for (size_t i = 1; i < batch.items.size(); ++i) CHECK(batch.items[i].n_units == frames);
        }
        PipelineRunner runner(*m);      // every stage gets a model runner
    }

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

    // unknown format
    bool threw = false;
    try { load_model((dir / "model.bin").string(), header_only); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    return 0;
}
