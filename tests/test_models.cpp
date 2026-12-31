// Writes tiny checkpoints in both formats and checks that each loads into the right model.

#include <vwedjat/schedulers.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/pipeline.hpp>

#include <gguf.h>

#include "tokenizer_fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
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
    CHECK(m.capabilities().supports(Capability::Transcription));
    CHECK(m.capabilities().supports(Capability::RealtimeTranscription));
    CHECK(!m.capabilities().supports(Capability::Speech));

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

    // The encoder and the decoder run a stream a chunk of the model at a time, once it is
    // complete, whatever packets its audio came in. The encoder's first chunk is 9 mel frames, the
    // others 16 more each.
    const auto s_ptr = stage_scheduler(m, config.stages[1]);
    Scheduler & s = *s_ptr;
    const int64_t chunk = config.stages[1].params.chunk, frame = chunk / 16;
    CHECK(frame * 16 == chunk);
    ScheduleBatch batch;
    {
        const RequestId a = s.submit(), b = s.submit(), c = s.submit();
        s.push_input(a, 8 * frame); // a frame short: no place in a batch
        CHECK(!s.next_batch(batch));
        s.push_input(a, 3 * frame);              // the first chunk and 2 frames of the next
        s.push_input(b, (9 + 16 * 3) * frame);   // 4 chunks at once: one a step, in order
        s.push_input(c, 4 * frame, /*close =*/ true); // the end of a stream does not wait
        CHECK(s.next_batch(batch));
        CHECK(batch.items.size() == 3);
        CHECK(batch.items[0].id == a && batch.items[0].pos == 0 && batch.items[0].n_units == 9 * frame);
        CHECK(batch.items[1].id == b && batch.items[1].n_units == 9 * frame);
        CHECK(batch.items[2].id == c && batch.items[2].n_units == 4 * frame && batch.items[2].phase == Phase::Prefill);
        s.commit(batch);
        s.push_input(a, 13 * frame); // 15 of 16
        CHECK(s.next_batch(batch));
        CHECK(batch.items.size() == 2);
        CHECK(batch.items[0].id == b && batch.items[0].pos == 9 * frame && batch.items[0].n_units == chunk);
        CHECK(batch.items[1].id == c && batch.items[1].phase == Phase::Decode); // the flush, once
        CHECK(s.finish(c));
        s.commit(batch);
        s.push_input(a, frame);
        CHECK(s.next_batch(batch));
        CHECK(batch.items.size() == 2);
        CHECK(batch.items[0].id == a && batch.items[0].pos == 9 * frame && batch.items[0].n_units == chunk);
        CHECK(batch.items[1].id == b && batch.items[1].pos == (9 + 16) * frame);
        s.commit(batch);
        CHECK(s.cancel(a) && s.cancel(b));
    }
    // Overload: a stream far behind among more streams on time than a batch takes. 10 streams, 4 a
    // step: whoever is ready runs again within 3 steps, on time or not.
    {
        TaskEngineArgs args;
        args.asr.max_slots      = 16;
        args.asr.max_batch_size = 4;
        const StageConfig encoder = resolve_pipeline_config(m, args).stages[1];
        const auto        e_ptr   = stage_scheduler(m, encoder);
        Scheduler &       e       = *e_ptr;
        std::vector<RequestId> ids;
        for (int i = 0; i < 10; ++i) {
            ids.push_back(e.submit());
            e.push_input(ids.back(), 9 * frame);
        }
        e.push_input(ids[0], 100 * chunk);
        std::map<RequestId, int> last;
        for (int step = 0; step < 50; ++step) {
            CHECK(e.next_batch(batch));
            CHECK(batch.items.size() == 4);
            for (const BatchItem & item : batch.items) {
                CHECK(step - (last.count(item.id) ? last[item.id] : -1) <= 3);
                last[item.id] = step;
            }
            e.commit(batch);
            for (const BatchItem & item : batch.items) if (item.id != ids[0]) e.push_input(item.id, chunk); // on time again
        }
        for (RequestId id : ids) CHECK(last.at(id) >= 47);
    }
    // the decoder: 4 encoder frames a chunk, the first one too
    {
        const auto d_ptr = stage_scheduler(m, config.stages[2]);
        Scheduler & d = *d_ptr;
        const int64_t step = config.stages[2].params.chunk;
        const RequestId a = d.submit(), b = d.submit();
        d.push_input(a, 20 * step);
        d.push_input(b, step);
        CHECK(d.next_batch(batch));
        CHECK(batch.items.size() == 2 && batch.items[0].n_units == step && batch.items[1].n_units == step);
    }
    for (const StageConfig & stage : config.stages) {
        CHECK(stage.params.max_slots == SchedulerParams{}.max_slots); // the engine's limit: nothing in the model needs another
    }

    PipelineRunner runner(m);                         // every stage gets a model runner
}

// A safetensors file that is a header alone: the tensors' names and shapes (outermost
// first), no data. Enough for what a model decides before it reads a weight.
using HeaderTensors = std::vector<std::pair<std::string, std::vector<int64_t>>>;
// F32, but for the tensors of `halves`: those are of that 16-bit type.
static void write_safetensors_header(const fs::path & file, const HeaderTensors & tensors, const std::vector<std::string> & halves = {},
                                     const std::string & half_type = "BF16") {
    std::string header = "{";
    uint64_t offset = 0;
    for (const auto & [name, shape] : tensors) {
        const bool half = std::find(halves.begin(), halves.end(), name) != halves.end();
        uint64_t size = half ? 2 : 4;
        std::string dims;
        for (const int64_t d : shape) {
            size *= uint64_t(d);
            dims += (dims.empty() ? "" : ",") + std::to_string(d);
        }
        header += std::string(offset ? "," : "") + "\"" + name + R"(":{"dtype":")" + (half ? half_type : "F32") + R"(","shape":[)" + dims +
                  R"(],"data_offsets":[)" +
                  std::to_string(offset) + "," + std::to_string(offset + size) + "]}";
        offset += size;
    }
    header += "}";
    std::ofstream out(file, std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header;
}

// The tensors VoiceChat reads sizes from before it declares any: a Mamba-2, an MLP and an
// attention layer, `vocab` tokens (269 as the test tokenizer has), the voice's latent.
static HeaderTensors voicechat_tensors(int64_t mamba_inner = 4, int64_t vocab = 269, bool voice = true) {
    const std::string llm = "stt_model.llm.layers.";
    HeaderTensors tensors = {
        {"stt_model.embed_tokens.weight", {vocab, 4480}},
        {llm + "0.norm.weight", {4480}},
        {llm + "0.mixer.in_proj.weight", {30, 4480}},
        {llm + "0.mixer.A_log", {2}},
        {llm + "0.mixer.norm.weight", {mamba_inner}},
        {llm + "0.mixer.conv1d.weight", {mamba_inner + 16, 1, 4}},
        {llm + "1.norm.weight", {4480}},
        {llm + "1.mixer.up_proj.weight", {16, 4480}},
        {llm + "2.norm.weight", {4480}},
        {llm + "2.mixer.q_proj.weight", {256, 4480}},
        {llm + "2.mixer.k_proj.weight", {128, 4480}},
        {"tts_model.tts_model.embed_subword.embed_tokens.weight", {5, 1152}},
    };
    if (voice) tensors.push_back({"tts_model.audio_prompt_latents.Aria", {1, 3, 1152}});
    return tensors;
}

// The NemotronLabs VoiceChat folder: NeMo's config.json with the published values, after
// `from` in it became `to`, and a model.safetensors that is the header of voicechat_tensors().
static std::string write_voicechat_dir(const fs::path & dir, const std::string & from = "", const std::string & to = "") {
    std::string config = R"({
        "model": {
            "inference_speaker_name": "Aria",
            "stt": {"model": {
                "pretrained_llm": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
                "use_function_head": true, "predict_user_text": false, "use_separate_asr_head": false,
                "duplex_text_channel_weight": 1.0, "duplex_user_channel_weight": 1.0, "duplex_function_channel_weight": 2.0,
                "pad_token": "<SPECIAL_12>", "bos_token": "<s>", "eos_token": "</s>",
                "perception": {
                    "target": "nemo.collections.speechlm2.modules.perception.AudioPerceptionModule",
                    "modality_adapter": {"_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                                         "d_model": 1024},
                    "output_dim": 4480,
                    "preprocessor": {"sample_rate": 16000, "features": 128, "n_fft": 512, "window_size": 0.025,
                                     "window_stride": 0.01, "normalize": "NA", "window": "hann", "log": true,
                                     "frame_splicing": 1, "dither": 1e-05},
                    "encoder": {"n_layers": 24, "d_model": 1024, "n_heads": 8, "conv_kernel_size": 9,
                                "subsampling_factor": 8, "subsampling_conv_channels": 256, "pos_emb_max_len": 5000,
                                "xscaling": false, "ff_expansion_factor": 4, "att_context_size": [70, 0],
                                "self_attention_model": "rel_pos", "att_context_style": "chunked_limited",
                                "causal_downsampling": true, "conv_context_size": "causal",
                                "conv_norm_type": "layer_norm", "subsampling": "dw_striding", "use_bias": false,
                                "feat_in": 128, "reduction": null, "reduction_factor": 1}
                }
            }},
            "speech_generation": {"model": {
                "inference_guidance_scale": 0.2, "inference_top_p_or_k": 0.95, "inference_noise_scale": 0.001,
                "tts_config": {
                    "backbone_type": "gemma3_text",
                    "backbone_config": {"hidden_size": 1152, "num_hidden_layers": 28, "num_attention_heads": 16,
                                        "head_dim": 72, "intermediate_size": 4608, "sliding_window": 7500},
                    "cas_config": {"backbone_type": "t5gemma", "backbone_config": {"encoder": {
                        "num_hidden_layers": 1, "hidden_size": 1152, "num_attention_heads": 16, "head_dim": 72,
                        "intermediate_size": 4608}}},
                    "num_quantizers": 31, "codebook_size": 1024, "latent_size": 512, "exponent": 3.0,
                    "use_gated_fusion_for_text_audio": true, "use_bos_eos_emb": true, "use_subword_flag_emb": true,
                    "mog_head_config": {"num_layers": 3, "num_predictions": 1024, "low_rank": 64, "min_log_std": -4.0,
                                        "eps": 1e-06, "intermediate_size": 4608}
                },
                "codec_config": {"base_hidden_size": 384, "channel_mult": [1, 2, 4], "rates": [7, 7, 9], "kernel_size": 7,
                                 "num_blocks": 3, "n_fft": 16, "wav_to_token_ratio": 1764, "hop_length": 4,
                                 "num_quantizers": 31}
            }}
        },
        "data": {"target_sample_rate": 22050},
        "_rnnt_merge_info": {
            "rnnt_vocab_size": 1024,
            "decoder_config": {"prednet": {"pred_hidden": 640, "pred_rnn_layers": 2}},
            "joint_config": {"jointnet": {"joint_hidden": 640, "activation": "relu", "encoder_hidden": 1024}}
        }
    })";
    if (!from.empty()) {
        const size_t at = config.find(from);
        CHECK(at != std::string::npos && config.find(from, at + 1) == std::string::npos); // the edit names one place
        config.replace(at, from.size(), to);
    }
    write_safetensors_dir(dir, config);
    write_safetensors_header(dir / "model.safetensors", voicechat_tensors());
    return dir.string();
}

static void test_voicechat(const fs::path & dir, const LoadOptions & header_only) {
    const auto m = load_model(write_voicechat_dir(dir / "voicechat"), header_only);
    CHECK(std::string(m->arch()) == "nemotronlabs-voicechat-s2s-streaming");
    CHECK(m->task() == Task::S2S && m->sample_rate() == 16000);
    CHECK(to_strings(m->capabilities()) == std::vector<std::string>{"conversation"});
    const PipelineConfig config = m->pipeline_config();
    CHECK(config.stages.size() == 4);
    const char *  names[]  = {"perception", "thinker", "talker", "code2wav"};
    const int64_t chunks[] = {1280, 1024, 1, 1 + 31}; // one 80 ms frame in each stage's units
    for (size_t i = 0; i < 4; ++i) {
        CHECK(config.stages[i].name == names[i] && config.stages[i].next == (i < 3 ? names[i + 1] : ""));
        CHECK(config.stages[i].scheduler == SchedulerKind::Session);
        CHECK(config.stages[i].params.chunk == chunks[i] && config.stages[i].params.max_slots == 4);
        // the size of a frame does not bound how many conversations share a batch
        CHECK(config.stages[i].params.max_batch_units >= chunks[i] * config.stages[i].params.max_batch_size);
    }
    CHECK(scheduler_names(*m) == (std::vector<std::string>{
        "voicechat_perception_session_scheduler", "voicechat_thinker_session_scheduler",
        "voicechat_talker_session_scheduler", "voicechat_code2wav_session_scheduler"}));
    // loaded from the header alone, every stage says so instead of running
    for (const StageConfig & stage : config.stages) {
        std::string refused;
        try {
            m->create_model_runner(stage)->run_batch({}, {});
        } catch (const std::runtime_error & e) {
            refused = e.what();
        }
        CHECK(refused.find("loaded without weights") != std::string::npos);
    }
    CHECK(m->describe().find("6144 frames at most") != std::string::npos && m->describe().find("4 slots") != std::string::npos);
    CHECK(m->describe().find("Aria") != std::string::npos);
    PipelineRunner runner(*m);

    // a variant the code does not implement is refused when the checkpoint is opened, with its key
    auto refused = [&](const char * key, const std::string & from, const std::string & to) {
        const std::string path = write_voicechat_dir(dir / "voicechat_refused", from, to);
        std::string what;
        try { load_model(path, header_only); } catch (const std::runtime_error & e) { what = e.what(); }
        if (what.find(key) == std::string::npos || what.find("voicechat_refused") == std::string::npos) {
            std::fprintf(stderr, "%s -> %s: \"%s\", expected a refusal naming %s and the folder\n", from.c_str(), to.c_str(),
                         what.c_str(), key);
            std::exit(1);
        }
    };
    refused("pretrained_llm", R"("nvidia/NVIDIA-Nemotron-Nano-9B-v2")", R"("meta/other")");
    refused("predict_user_text", R"("predict_user_text": false)", R"("predict_user_text": true)");
    refused("use_function_head", R"("use_function_head": true)", R"("use_function_head": false)");
    refused("use_separate_asr_head", R"("use_separate_asr_head": false)", R"("use_separate_asr_head": true)");
    refused("fuse_method", R"("use_function_head": true)", R"("use_function_head": true, "fuse_method": "gated_simple")");
    refused("use_channel_embeds", R"("use_function_head": true)", R"("use_function_head": true, "use_channel_embeds": true)");
    {
        // the weight of a channel is read: one that is not a number is the loader's refusal, which names the key
        const std::string path = write_voicechat_dir(dir / "voicechat_refused", R"("duplex_function_channel_weight": 2.0)",
                                                     R"("duplex_function_channel_weight": "twice")");
        std::string what;
        try { load_model(path, header_only); } catch (const std::runtime_error & e) { what = e.what(); }
        CHECK(what.find("duplex_function_channel_weight") != std::string::npos);
    }
    {
        // The type of the attention caches is the folder's (tools/convert/voicechat_to_bf16.py
        // writes it): BF16 halves what a slot takes, and a type the caches do not have is refused.
        const char * data = R"("data": {"target_sample_rate": 22050})";
        auto kv_mib = [](const std::string & described) {
            const size_t at = described.find("K/V ");
            CHECK(at != std::string::npos);
            return std::stoul(described.substr(at + 4));
        };
        const auto half = load_model(
            write_voicechat_dir(dir / "voicechat_bf16", data, std::string(data) + R"(, "vwedjat": {"kv_cache_type": "bf16"})"), header_only);
        const unsigned long f32 = kv_mib(m->describe()), bf16 = kv_mib(half->describe());
        CHECK(f32 > 1000 && bf16 * 2 >= f32 - 1 && bf16 * 2 <= f32 + 1);
        refused("vwedjat.kv_cache_type = f16", data, std::string(data) + R"(, "vwedjat": {"kv_cache_type": "f16"})");
    }
    refused("use_bias", R"("use_bias": false)", R"("use_bias": true)");
    refused("normalize", R"("normalize": "NA")", R"("normalize": "per_feature")");
    refused("att_context_style", R"("chunked_limited")", R"("regular")");
    refused("codec_config.num_quantizers", R"("num_quantizers": 31})", R"("num_quantizers": 8})");
    refused("codec_config.n_fft", R"("n_fft": 16, "wav_to_token_ratio")", R"("n_fft": 17, "wav_to_token_ratio")");
    refused("att_context_size", R"("att_context_size": [70, 0])", R"("att_context_size": [70, 2])"); // 70 is not whole chunks of 3
    refused("jointnet.activation", R"("activation": "relu")", R"("activation": "tanh")");
    refused("cas_config", R"("backbone_type": "t5gemma")", R"("backbone_type": "bert")");
    // the speech generator's attention as written: Gemma's defaults, which the published file leaves out
    const std::string window = R"("sliding_window": 7500)";
    refused("backbone_config.rope_theta", window, window + R"(, "rope_theta": 10000.0)");
    refused("backbone_config.rope_local_base_freq", window, window + R"(, "rope_local_base_freq": 1000.0)");
    refused("backbone_config.query_pre_attn_scalar", window, window + R"(, "query_pre_attn_scalar": 72)");
    refused("backbone_config.rms_norm_eps", window, window + R"(, "rms_norm_eps": 1e-05)");
    refused("backbone_config.hidden_activation", window, window + R"(, "hidden_activation": "gelu")");
    refused("backbone_config.sliding_window_pattern", window, window + R"(, "sliding_window_pattern": 0)");
    const std::string sub_layers = R"("num_hidden_layers": 1, "hidden_size": 1152)";
    refused("encoder.rope_theta", sub_layers, sub_layers + R"(, "rope_theta": 1000000.0)");
    refused("encoder.query_pre_attn_scalar", sub_layers, sub_layers + R"(, "query_pre_attn_scalar": 72)");
    refused("encoder.rms_norm_eps", sub_layers, sub_layers + R"(, "rms_norm_eps": 1e-05)");
    refused("encoder.hidden_activation", sub_layers, sub_layers + R"(, "hidden_activation": "gelu")");
    // a token's flags are added to its projected embedding: the subword encoder is as wide as the backbone
    refused("encoder.hidden_size", sub_layers, R"("num_hidden_layers": 1, "hidden_size": 576)");
    refused("use_gated_fusion_for_text_audio", R"("use_gated_fusion_for_text_audio": true)", R"("use_gated_fusion_for_text_audio": false)");
    refused("subsampling", R"("subsampling": "dw_striding")", R"("subsampling": "striding")");
    refused("modality_adapter", R"(perception.IdentityConnector")", R"(perception.ConformerMultiLayerFeatureExtractor")");
    refused("reduction_factor", R"("reduction": null, "reduction_factor": 1)", R"("reduction": "striding", "reduction_factor": 2)");
    refused("log_zero_guard_type", R"("dither": 1e-05})", R"("dither": 1e-05, "log_zero_guard_type": "clamp"})");
    // how a frame's mixture component is drawn: an integer there is a number of components to keep
    const std::string top_p = R"("inference_top_p_or_k": 0.95)";
    refused("inference_top_p_or_k", top_p, R"("inference_top_p_or_k": 1)");
    refused("inference_top_p_or_k", top_p, R"("inference_top_p_or_k": 20)");
    refused("inference_top_p_or_k", top_p, R"("inference_top_p_or_k": 0.0)");
    refused("inference_force_speech_silence_on_eos", top_p, top_p + R"(, "inference_force_speech_silence_on_eos": false)");
    // and what only the tensors show, without their data
    refused("tts_model.audio_prompt_latents.Bob", R"("inference_speaker_name": "Aria")", R"("inference_speaker_name": "Bob")");
}

// What VoiceChat refuses from the tensors' names and shapes: when the checkpoint is opened,
// as `vwedjat inspect` opens it, and before a weight is read. The tokenizer beside the
// checkpoint is read with the weights.
static void test_voicechat_tensors(const fs::path & dir) {
    const LoadOptions cpu{"CPU", true}, header_only{"CPU", false};
    const std::string llm = "stt_model.llm.layers.";
    const fs::path folder = dir / "voicechat_tensors";
    auto message_of = [&](const HeaderTensors & tensors, const tokenizer_fixture::Variant * tokenizer, const LoadOptions & opts) {
        fs::remove_all(folder);
        write_voicechat_dir(folder);
        write_safetensors_header(folder / "model.safetensors", tensors);
        if (tokenizer) tokenizer_fixture::write_tokenizer(folder / "tokenizer.json", *tokenizer);
        std::string message;
        try { load_model(folder.string(), opts); } catch (const std::runtime_error & e) { message = e.what(); }
        return message;
    };
    auto expect = [&](const char * what, const std::string & message, const std::vector<std::string> & needles) {
        for (const std::string & needle : needles) {
            if (message.find(needle) != std::string::npos) continue;
            std::fprintf(stderr, "%s: \"%s\", expected a refusal with \"%s\"\n", what, message.c_str(), needle.c_str());
            std::exit(1);
        }
    };
    // from the header alone, and the same with the weights asked for
    auto refused = [&](const char * what, const HeaderTensors & tensors, const std::string & needle) {
        expect(what, message_of(tensors, nullptr, header_only), {needle, "voicechat_tensors"});
        expect(what, message_of(tensors, nullptr, cpu), {needle, "voicechat_tensors"});
    };
    // with the weights asked for, beside this tokenizer.json (none when null)
    auto refused_with = [&](const char * what, const HeaderTensors & tensors, const tokenizer_fixture::Variant * tokenizer,
                            const std::vector<std::string> & needles) {
        std::vector<std::string> all = needles;
        all.push_back("voicechat_tensors");
        expect(what, message_of(tensors, tokenizer, cpu), all);
    };

    refused("no LLM", {{"w", {2, 2}}}, "stt_model.llm.layers.0.norm.weight");
    refused("a layer of two kinds",
            {{llm + "0.norm.weight", {4480}}, {llm + "0.mixer.in_proj.weight", {30, 4480}}, {llm + "0.mixer.up_proj.weight", {16, 4480}}},
            "stt_model.llm.layers.0.mixer is none or several");
    refused("a layer of no kind", {{llm + "0.norm.weight", {4480}}, {llm + "0.mixer.up_proj.weight", {16, 4480}}, {llm + "1.norm.weight", {4480}}},
            "stt_model.llm.layers.1.mixer is none or several");
    refused("no voice", voicechat_tensors(4, 269, false), "no tensor tts_model.audio_prompt_latents.Aria");
    refused("Mamba-2 sizes", voicechat_tensors(5), "do not split into 2 heads"); // 5 inner channels are not 2 heads

    // A 16-bit tensor is BF16 and one of those the graphs take in BF16 (bf16_weight()): any
    // other is refused when the file is opened, before a graph could meet it.
    auto types = [&](const std::vector<std::string> & halves, const char * type) {
        fs::remove_all(folder);
        write_voicechat_dir(folder);
        write_safetensors_header(folder / "model.safetensors", voicechat_tensors(), halves, type);
        std::string message;
        try { load_model(folder.string(), header_only); } catch (const std::runtime_error & e) { message = e.what(); }
        return message;
    };
    CHECK(types({"stt_model.embed_tokens.weight", llm + "0.mixer.in_proj.weight"}, "BF16").empty());
    expect("a BF16 norm", types({llm + "0.norm.weight"}, "BF16"),
           {"tensor stt_model.llm.layers.0.norm.weight is BF16, expected F32", "voicechat_tensors"});
    CHECK(types({llm + "0.norm.weight"}, "BF16").find("or BF16") == std::string::npos);
    expect("an F16 matrix", types({llm + "0.mixer.in_proj.weight"}, "F16"),
           {"tensor stt_model.llm.layers.0.mixer.in_proj.weight is F16, expected F32 or BF16", "voicechat_tensors"});

    const tokenizer_fixture::Variant plain;
    refused_with("no tokenizer", voicechat_tensors(), nullptr, {"missing tokenizer.json", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"});
    refused_with("a tokenizer of another size", voicechat_tensors(4, 270), &plain,
                 {"has 269 tokens, the LLM's embedding table 270", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"});
    refused_with("a tokenizer without the model's tokens", voicechat_tensors(), &plain, {"has no special token <SPECIAL_12>"});
    // The ids are the checkpoint's: its embedding rows and token tables are at them. A file
    // with the right names at other ids is not the base LLM's tokenizer.
    tokenizer_fixture::Variant moved;
    moved.more_special = {"<SPECIAL_12>", "<SPECIAL_20>", "<SPECIAL_21>", "<SPECIAL_22>"}; // ids 269 to 272
    refused_with("the model's tokens at other ids", voicechat_tensors(4, 273), &moved,
                 {"<SPECIAL_12> at id 269", "at id 12", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"});
}

// A third task beside ASR and TTS: its own name, capability and engine flags.
int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    // Both live modes share a URL but must never select one another's models.
    constexpr ModelCapabilities conversation{Capability::RealtimeConversation};
    static_assert(!conversation.supports(Capability::RealtimeTranscription));
    CHECK(to_strings(conversation) == std::vector<std::string>{"conversation"});
    constexpr ModelCapabilities asr{Capability::RealtimeTranscription, Capability::Transcription};
    static_assert(!asr.supports(Capability::RealtimeConversation));
    CHECK((to_strings(asr) == std::vector<std::string>{"transcription", "realtime"}));
    CHECK(to_strings({}).empty());

    // the fake checkpoints have hparams but no tensors
    LoadOptions header_only;
    header_only.weights = false;

    // Nemotron, GGUF
    check_nemotron(*load_model(write_nemotron_gguf(dir), header_only));

    // NemotronLabs VoiceChat, NeMo's safetensors folder; the models below must still be told from it
    test_voicechat(dir, header_only);
    test_voicechat_tensors(dir);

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
    // A causal checkpoint must never fall through to the offline model.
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
    const auto causal_path = write_safetensors_dir(dir / "zipformer_causal", zipformer_config(true));
    try {
        load_model(causal_path, header_only);
        CHECK(false);
    } catch (const std::runtime_error & e) {
        CHECK(std::string(e.what()).find("no model matches") != std::string::npos);
    }
    const auto offline = load_model(write_safetensors_dir(dir / "zipformer_offline", zipformer_config(false)), header_only);
    CHECK(std::string(offline->arch()) == "zipformer-asr-offline");
    CHECK(offline->task() == Task::ASR);
    CHECK(offline->sample_rate() == 16000);
    { PipelineRunner runner(*offline); }
    const PipelineConfig offline_config = offline->pipeline_config();
    // the encoder on one thread, the greedy search on another
    CHECK(offline_config.stages.size() == 2);
    CHECK(offline_config.stages[0].name == "encoder" && offline_config.stages[0].next == "decoder");
    CHECK(offline_config.stages[1].name == "decoder" && offline_config.stages[1].next.empty());
    CHECK(offline_config.stages[0].scheduler == SchedulerKind::Simple && offline_config.stages[1].scheduler == SchedulerKind::Simple);
    CHECK(scheduler_names(*offline) == (std::vector<std::string>{"zipformer_offline_encoder_simple_scheduler",
                                                                 "zipformer_offline_decoder_simple_scheduler"}));
    CHECK(offline->capabilities().supports(Capability::Transcription));
    CHECK(!offline->capabilities().supports(Capability::RealtimeTranscription));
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
        // 80 s, the oldest ready, then the closest in length: 100 s (2 x 100 = 200 s). Then
        // 40 s would make 3 x 100 = 300 s: the batch ends there
        ScheduleBatch batch = batch_of(80);
        CHECK(batch.items.size() == 2 && batch.items[0].id == 1 && batch.items[1].id == 3);
        CHECK(batch.items[0].n_units == 80 * s && batch.items[0].pos == 0);
        // a request longer than the budget runs alone
        batch = batch_of(300);
        CHECK(batch.items.size() == 1 && batch.items[0].id == 1);
    }
    {
        // the encoder groups requests of similar length, without holding any back
        using Ids = std::vector<RequestId>;
        auto add = [](Scheduler & sched, const std::vector<int64_t> & secs) {
            for (int64_t sec : secs) CHECK(sched.push_input(sched.submit(), sec * 16000, /*close=*/true));
        };
        auto next = [](Scheduler & sched) { // the requests of the next batch, in its order
            ScheduleBatch batch;
            Clock::duration wait;
            Ids ids;
            if (sched.next_batch(batch, &wait)) {
                for (const BatchItem & item : batch.items) ids.push_back(item.id);
                sched.commit(batch);
            }
            CHECK(wait == Clock::duration::zero());
            return ids;
        };
        StageConfig stage = offline_config.stages[0];
        stage.params.max_batch_size = 16; // the policy, whatever the default limit is
        auto encoder = [&] { return stage_scheduler(*offline, stage); };

        // 10 x 10 s, 30 s, 6 x 10 s: the 16 short ones, then the long one
        auto sched = encoder();
        add(*sched, {10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 30, 10, 10, 10, 10, 10, 10});
        CHECK(next(*sched) == (Ids{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16}));
        CHECK(next(*sched) == Ids{10});
        CHECK(next(*sched).empty());

        // mixed lengths: closest to the oldest first, arrival order for equal distances
        sched = encoder();
        add(*sched, {10, 14, 8, 12, 10, 30});
        CHECK(next(*sched) == (Ids{0, 4, 2, 3, 1, 5}));

        // fairness: a long request passed over once is the oldest of the next batch, however
        // many short ones keep coming
        sched = encoder();
        add(*sched, {10, 30});
        add(*sched, std::vector<int64_t>(20, 10));
        CHECK(next(*sched) == (Ids{0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
        add(*sched, std::vector<int64_t>(16, 10));
        CHECK(next(*sched) == (Ids{1, 17, 18, 19, 20, 21, 22, 23})); // 8 x 30 s = 240 s

        // budget: padded to the longest, whether that is the oldest or one that joins it
        sched = encoder();
        add(*sched, std::vector<int64_t>(9, 30));
        CHECK(next(*sched) == (Ids{0, 1, 2, 3, 4, 5, 6, 7}));
        CHECK(next(*sched) == Ids{8});
        sched = encoder();
        add(*sched, {100, 4, 130, 90});
        CHECK(next(*sched) == (Ids{0, 3})); // 130 s would make 3 x 130 = 390 s

        // the decoder keeps SimpleScheduler's arrival order
        sched = stage_scheduler(*offline, offline_config.stages[1]);
        add(*sched, {1, 3, 1});
        CHECK(next(*sched) == (Ids{0, 1, 2}));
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
    CHECK(tts->capabilities().supports(Capability::Speech));
    CHECK(!tts->capabilities().supports(Capability::Transcription));
    CHECK(!tts->capabilities().supports(Capability::RealtimeTranscription));
    PipelineRunner runner(*tts);

    // unknown format
    bool threw = false;
    try { load_model((dir / "model.bin").string(), header_only); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    return 0;
}
