// NemotronLabs VoiceChat 11B: full-duplex speech to speech. Every 80 ms the model hears a
// frame of the user and says a frame of its own, with a text and a tool-call channel beside
// the audio.
//
// Pipeline:  perception [session] -> thinker [session] -> talker [session] -> code2wav [session]
//            PCM frame -> FastConformer frame -> LLM position (text token) -> audio codes
//            -> PCM frame and the token's text
//
// Checkpoint: the folder of https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B
// (config.json and model.safetensors as NeMo writes them, tensors under their module
// names), with the tokenizer.json of the base LLM, nvidia/NVIDIA-Nemotron-Nano-9B-v2,
// put beside them: the checkpoint does not contain it.

#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "scheduling/chunked_session.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace nemotronlabs_voicechat_s2s_streaming {
namespace {

//
// hparams: paths into NeMo's config.json. A GGUF schema comes with a converter.
//

Key hf(const char * path) { return {nullptr, path}; }

// Not NeMo's: tools/convert/voicechat_to_bf16.py writes it into the folder it makes.
const Key kKvCacheType  = hf("vwedjat.kv_cache_type");
const Key kPerception   = hf("model.stt.model.perception.target");
const Key kBaseLlm      = hf("model.stt.model.pretrained_llm");
const Key kFunctionHead = hf("model.stt.model.use_function_head");
const Key kUserText     = hf("model.stt.model.predict_user_text");
const Key kAsrHead      = hf("model.stt.model.use_separate_asr_head");
const Key kFusion       = hf("model.stt.model.fuse_method");
const Key kChannelEmbeds = hf("model.stt.model.use_channel_embeds");
const Key kTextWeight   = hf("model.stt.model.duplex_text_channel_weight");
const Key kAudioWeight  = hf("model.stt.model.duplex_user_channel_weight");
const Key kFuncWeight   = hf("model.stt.model.duplex_function_channel_weight");
const Key kPadToken     = hf("model.stt.model.pad_token");
const Key kBosToken     = hf("model.stt.model.bos_token");
const Key kEosToken     = hf("model.stt.model.eos_token");
const Key kLlmEmbd      = hf("model.stt.model.perception.output_dim");
const Key kAdapter      = hf("model.stt.model.perception.modality_adapter._target_");

const Key kSampleRate   = hf("model.stt.model.perception.preprocessor.sample_rate");
const Key kMels         = hf("model.stt.model.perception.preprocessor.features");
const Key kFft          = hf("model.stt.model.perception.preprocessor.n_fft");
const Key kWinSize      = hf("model.stt.model.perception.preprocessor.window_size");   // seconds
const Key kWinStride    = hf("model.stt.model.perception.preprocessor.window_stride"); // seconds
const Key kPreemph      = hf("model.stt.model.perception.preprocessor.preemph");
const Key kDither       = hf("model.stt.model.perception.preprocessor.dither");
const Key kLogGuard     = hf("model.stt.model.perception.preprocessor.log_zero_guard_value");
const Key kNormalize    = hf("model.stt.model.perception.preprocessor.normalize");
const Key kWindow       = hf("model.stt.model.perception.preprocessor.window");
const Key kLog          = hf("model.stt.model.perception.preprocessor.log");
const Key kSplicing     = hf("model.stt.model.perception.preprocessor.frame_splicing");
const Key kLogGuardType = hf("model.stt.model.perception.preprocessor.log_zero_guard_type");

const Key kFeatIn       = hf("model.stt.model.perception.encoder.feat_in");
const Key kLayers       = hf("model.stt.model.perception.encoder.n_layers");
const Key kEmbd         = hf("model.stt.model.perception.encoder.d_model");
const Key kHeads        = hf("model.stt.model.perception.encoder.n_heads");
const Key kFfFactor     = hf("model.stt.model.perception.encoder.ff_expansion_factor");
const Key kConvKernel   = hf("model.stt.model.perception.encoder.conv_kernel_size");
const Key kSubsampling  = hf("model.stt.model.perception.encoder.subsampling_factor");
const Key kSubChannels  = hf("model.stt.model.perception.encoder.subsampling_conv_channels");
const Key kPosEmbMax    = hf("model.stt.model.perception.encoder.pos_emb_max_len");
const Key kXScaling     = hf("model.stt.model.perception.encoder.xscaling");
const Key kContext      = hf("model.stt.model.perception.encoder.att_context_size");
const Key kLeftCtx      = hf("model.stt.model.perception.encoder.att_context_size.0");
const Key kRightCtx     = hf("model.stt.model.perception.encoder.att_context_size.1");
const Key kAttention    = hf("model.stt.model.perception.encoder.self_attention_model");
const Key kContextStyle = hf("model.stt.model.perception.encoder.att_context_style");
const Key kCausalDown   = hf("model.stt.model.perception.encoder.causal_downsampling");
const Key kConvContext  = hf("model.stt.model.perception.encoder.conv_context_size");
const Key kConvNorm     = hf("model.stt.model.perception.encoder.conv_norm_type");
const Key kSubsamplingType = hf("model.stt.model.perception.encoder.subsampling");
const Key kUseBias      = hf("model.stt.model.perception.encoder.use_bias");
const Key kReduction    = hf("model.stt.model.perception.encoder.reduction_factor");

const Key kRnntVocab    = hf("_rnnt_merge_info.rnnt_vocab_size");
const Key kRnntPieces   = hf("_rnnt_merge_info.joint_config.vocabulary");
const Key kPredHidden   = hf("_rnnt_merge_info.decoder_config.prednet.pred_hidden");
const Key kPredLayers   = hf("_rnnt_merge_info.decoder_config.prednet.pred_rnn_layers");
const Key kJointDim     = hf("_rnnt_merge_info.joint_config.jointnet.joint_hidden");
const Key kJointEnc     = hf("_rnnt_merge_info.joint_config.jointnet.encoder_hidden");
const Key kJointAct     = hf("_rnnt_merge_info.joint_config.jointnet.activation");

const Key kBackbone     = hf("model.speech_generation.model.tts_config.backbone_type");
const Key kTtsEmbd      = hf("model.speech_generation.model.tts_config.backbone_config.hidden_size");
const Key kTtsLayers    = hf("model.speech_generation.model.tts_config.backbone_config.num_hidden_layers");
const Key kTtsHeads     = hf("model.speech_generation.model.tts_config.backbone_config.num_attention_heads");
const Key kTtsHeadDim   = hf("model.speech_generation.model.tts_config.backbone_config.head_dim");
const Key kTtsFf        = hf("model.speech_generation.model.tts_config.backbone_config.intermediate_size");
const Key kTtsWindow    = hf("model.speech_generation.model.tts_config.backbone_config.sliding_window");
const Key kTtsGlobalEvery = hf("model.speech_generation.model.tts_config.backbone_config.sliding_window_pattern");
const Key kTtsRopeGlobal = hf("model.speech_generation.model.tts_config.backbone_config.rope_theta");
const Key kTtsRopeLocal = hf("model.speech_generation.model.tts_config.backbone_config.rope_local_base_freq");
const Key kTtsAttnScalar = hf("model.speech_generation.model.tts_config.backbone_config.query_pre_attn_scalar");
const Key kTtsNormEps   = hf("model.speech_generation.model.tts_config.backbone_config.rms_norm_eps");
const Key kTtsActivation = hf("model.speech_generation.model.tts_config.backbone_config.hidden_activation");
const Key kSubBackbone  = hf("model.speech_generation.model.tts_config.cas_config.backbone_type");
const Key kSubLayers    = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.num_hidden_layers");
const Key kSubEmbd      = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.hidden_size");
const Key kSubHeads     = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.num_attention_heads");
const Key kSubHeadDim   = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.head_dim");
const Key kSubFf        = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.intermediate_size");
const Key kSubRope      = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.rope_theta");
const Key kSubAttnScalar = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.query_pre_attn_scalar");
const Key kSubNormEps   = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.rms_norm_eps");
const Key kSubActivation = hf("model.speech_generation.model.tts_config.cas_config.backbone_config.encoder.hidden_activation");
const Key kCodebooks    = hf("model.speech_generation.model.tts_config.num_quantizers");
const Key kCodebookSize = hf("model.speech_generation.model.tts_config.codebook_size");
const Key kLatent       = hf("model.speech_generation.model.tts_config.latent_size");
const Key kExponent     = hf("model.speech_generation.model.tts_config.exponent");
const Key kGatedFusion  = hf("model.speech_generation.model.tts_config.use_gated_fusion_for_text_audio");
const Key kBosEosEmb    = hf("model.speech_generation.model.tts_config.use_bos_eos_emb");
const Key kSubwordFlag  = hf("model.speech_generation.model.tts_config.use_subword_flag_emb");
const Key kMogLayers    = hf("model.speech_generation.model.tts_config.mog_head_config.num_layers");
const Key kMogPredictions = hf("model.speech_generation.model.tts_config.mog_head_config.num_predictions");
const Key kMogLowRank   = hf("model.speech_generation.model.tts_config.mog_head_config.low_rank");
const Key kMogMinLogStd = hf("model.speech_generation.model.tts_config.mog_head_config.min_log_std");
const Key kMogEps       = hf("model.speech_generation.model.tts_config.mog_head_config.eps");
const Key kMogFf        = hf("model.speech_generation.model.tts_config.mog_head_config.intermediate_size");
const Key kGuidance     = hf("model.speech_generation.model.inference_guidance_scale");
const Key kTopP         = hf("model.speech_generation.model.inference_top_p_or_k");
const Key kNoise        = hf("model.speech_generation.model.inference_noise_scale");
const Key kSilenceOnEos = hf("model.speech_generation.model.inference_force_speech_silence_on_eos");
const Key kVoice        = hf("model.inference_speaker_name");

const Key kCodecHidden  = hf("model.speech_generation.model.codec_config.base_hidden_size");
const Key kCodecMult[3] = {hf("model.speech_generation.model.codec_config.channel_mult.0"),
                           hf("model.speech_generation.model.codec_config.channel_mult.1"),
                           hf("model.speech_generation.model.codec_config.channel_mult.2")};
const Key kCodecRates[3] = {hf("model.speech_generation.model.codec_config.rates.0"),
                            hf("model.speech_generation.model.codec_config.rates.1"),
                            hf("model.speech_generation.model.codec_config.rates.2")};
const Key kCodecKernel  = hf("model.speech_generation.model.codec_config.kernel_size");
const Key kCodecBlocks  = hf("model.speech_generation.model.codec_config.num_blocks");
const Key kCodecFft     = hf("model.speech_generation.model.codec_config.n_fft");
const Key kCodecHop     = hf("model.speech_generation.model.codec_config.hop_length");
const Key kCodecRatio   = hf("model.speech_generation.model.codec_config.wav_to_token_ratio");
const Key kCodecCodebooks = hf("model.speech_generation.model.codec_config.num_quantizers");
const Key kOutRate      = hf("data.target_sample_rate");

// the checkpoint's names -> the names the shared layers declare
const std::vector<ModelLoader::NameRule> kNames = {
    {R"(^stt_model\.perception\.encoder\.)", "encoder."},
    {R"(^stt_model\.rnnt_decoder\.prediction\.dec_rnn\.lstm\.(weight|bias)_(ih|hh)_l(\d+)$)", "decoder.prediction.dec_rnn.lstm.$2_l$3.$1"},
    {R"(^stt_model\.rnnt_decoder\.)", "decoder."},
    {R"(^stt_model\.rnnt_joint\.)", "joint."},
};

// the tool channel's markers, which the reference names in its code, not in config.json
const char * const kCallStart   = "<SPECIAL_20>";
const char * const kCallEnd     = "<SPECIAL_21>";
const char * const kResponseEnd = "<SPECIAL_22>";

const char * const kBaseLlmName   = "nvidia/NVIDIA-Nemotron-Nano-9B-v2";
const char * const kTokenizerFile = "tokenizer.json";

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::Safetensors &&
           ml.get_str(kPerception, "") == "nemo.collections.speechlm2.modules.perception.AudioPerceptionModule" &&
           ml.get_str(kBackbone, "") == "gemma3_text";
}

// Size `axis` (ggml order) of a tensor of the file, 0 when the file has none of that name
// or it has fewer dimensions.
uint32_t dim(const ModelLoader & ml, const std::string & name, size_t axis) {
    const TensorInfo * t = ml.find_tensor(name);
    return t && axis < t->shape.size() ? uint32_t(t->shape[axis]) : 0;
}

Params load_params(const ModelLoader & ml) {
    Params p;
    layers::NemoFeaturesParams &  mel  = p.mel;
    layers::FastConformerParams & enc  = p.enc;
    layers::RnntParams &          rnnt = p.rnnt;
    mel.sample_rate    = ml.get_u32(kSampleRate);
    mel.n_mels         = ml.get_u32(kMels);
    mel.n_fft          = ml.get_u32(kFft);
    mel.hop_length     = uint32_t(std::lround(ml.get_f32(kWinStride) * float(mel.sample_rate)));
    mel.win_length     = uint32_t(std::lround(ml.get_f32(kWinSize) * float(mel.sample_rate)));
    mel.preemph        = ml.get_f32(kPreemph, 0.97f);                  // NeMo's defaults, which the file leaves out
    mel.dither         = ml.get_f32(kDither, 0.0f);
    mel.log_zero_guard = ml.get_f32(kLogGuard, 1.0f / 16777216.0f);    // 2^-24
    mel.hann_periodic  = false;

    enc.n_mels        = mel.n_mels;
    enc.n_layer       = ml.get_u32(kLayers);
    enc.n_embd        = ml.get_u32(kEmbd);
    enc.n_head        = ml.get_u32(kHeads);
    enc.n_ff          = enc.n_embd * ml.get_u32(kFfFactor);
    enc.conv_kernel   = ml.get_u32(kConvKernel);
    enc.subsampling   = ml.get_u32(kSubsampling);
    enc.sub_channels  = ml.get_u32(kSubChannels);
    enc.pos_emb_max   = ml.get_u32(kPosEmbMax);
    enc.left_context  = ml.get_u32(kLeftCtx);
    enc.right_context = ml.get_u32(kRightCtx);
    enc.xscaling      = ml.get_bool(kXScaling);

    // the RNNT that reads the user's words from the same encoder; blank is its last id
    rnnt.n_enc       = enc.n_embd;
    rnnt.vocab_size  = ml.get_u32(kRnntVocab) + 1;
    rnnt.blank_id    = rnnt.vocab_size - 1;
    rnnt.pred_hidden = ml.get_u32(kPredHidden);
    rnnt.pred_embd   = rnnt.pred_hidden;
    rnnt.pred_layers = ml.get_u32(kPredLayers);
    rnnt.joint_dim   = ml.get_u32(kJointDim);
    rnnt.max_symbols = 10;

    p.llm_embd  = ml.get_u32(kLlmEmbd);
    p.pad_token = ml.get_str(kPadToken);
    p.bos_token = ml.get_str(kBosToken);
    p.eos_token = ml.get_str(kEosToken);
    // config.json describes the LLM by its name only: its blocks and their sizes are in the tensors
    p.llm_vocab = dim(ml, "stt_model.embed_tokens.weight", 1);
    for (;; ++p.llm_layers) {
        const std::string pre = "stt_model.llm.layers." + std::to_string(p.llm_layers) + ".";
        if (!ml.find_tensor(pre + "norm.weight")) break;
        const bool mamba     = ml.find_tensor(pre + "mixer.in_proj.weight") != nullptr;
        const bool mlp       = ml.find_tensor(pre + "mixer.up_proj.weight") != nullptr;
        const bool attention = ml.find_tensor(pre + "mixer.q_proj.weight") != nullptr;
        const char kind = int(mamba) + int(mlp) + int(attention) != 1 ? '?' : mamba ? 'M' : mlp ? '-' : '*';
        if (kind == 'M' && p.mamba_heads == 0) {
            p.mamba_heads = dim(ml, pre + "mixer.A_log", 0);
            p.mamba_inner = dim(ml, pre + "mixer.norm.weight", 0);
            p.mamba_conv  = dim(ml, pre + "mixer.conv1d.weight", 0);
            p.mamba_xbc   = dim(ml, pre + "mixer.conv1d.weight", 2);
        }
        if (kind == '-' && p.llm_ff == 0) p.llm_ff = dim(ml, pre + "mixer.up_proj.weight", 1);
        if (kind == '*' && p.attn_q == 0) {
            p.attn_q  = dim(ml, pre + "mixer.q_proj.weight", 1);
            p.attn_kv = dim(ml, pre + "mixer.k_proj.weight", 1);
        }
        p.llm_pattern += kind;
    }

    // NeMo's defaults for a config that leaves them out
    p.text_weight  = ml.get_f32(kTextWeight, 1.0f);
    p.audio_weight = ml.get_f32(kAudioWeight, 1.0f);
    p.func_weight  = ml.get_f32(kFuncWeight, 1.0f);

    p.tts_embd        = ml.get_u32(kTtsEmbd);
    p.tts_layers      = ml.get_u32(kTtsLayers);
    p.tts_heads       = ml.get_u32(kTtsHeads);
    p.tts_head_dim    = ml.get_u32(kTtsHeadDim);
    p.tts_ff          = ml.get_u32(kTtsFf);
    p.tts_window      = ml.get_u32(kTtsWindow);
    p.tts_global_every = ml.get_u32(kTtsGlobalEvery, 6);
    p.sub_embd        = ml.get_u32(kSubEmbd);
    p.sub_heads       = ml.get_u32(kSubHeads);
    p.sub_head_dim    = ml.get_u32(kSubHeadDim);
    p.sub_ff          = ml.get_u32(kSubFf);
    p.sub_chars       = dim(ml, "tts_model.tts_model.embed_subword.embed_tokens.weight", 1);
    p.n_codebooks     = ml.get_u32(kCodebooks);
    p.codebook_size   = ml.get_u32(kCodebookSize);
    p.latent          = ml.get_u32(kLatent);
    p.mog_layers      = ml.get_u32(kMogLayers);
    p.mog_predictions = ml.get_u32(kMogPredictions);
    p.mog_low_rank    = ml.get_u32(kMogLowRank);
    p.mog_ff          = ml.get_u32(kMogFf);
    p.mog_min_log_std = ml.get_f32(kMogMinLogStd);
    p.mog_eps         = ml.get_f32(kMogEps);
    p.guidance_scale  = ml.get_f32(kGuidance);
    p.top_p           = ml.get_f32(kTopP);
    p.noise_scale     = ml.get_f32(kNoise);
    p.exponent        = ml.get_f32(kExponent);
    p.voice           = ml.get_str(kVoice);
    p.voice_positions = dim(ml, "tts_model.audio_prompt_latents." + p.voice, 1);

    p.codec_hidden = ml.get_u32(kCodecHidden);
    for (int i = 0; i < 3; ++i) {
        p.codec_mult[i]  = ml.get_u32(kCodecMult[i]);
        p.codec_rates[i] = ml.get_u32(kCodecRates[i]);
    }
    p.codec_kernel            = ml.get_u32(kCodecKernel);
    p.codec_blocks            = ml.get_u32(kCodecBlocks);
    p.codec_n_fft             = ml.get_u32(kCodecFft);
    p.codec_hop               = ml.get_u32(kCodecHop);
    p.codec_samples_per_token = ml.get_u32(kCodecRatio);
    p.out_sample_rate         = ml.get_u32(kOutRate);

    const std::string cache = ml.get_str(kKvCacheType, "f32");
    if (cache == "bf16") {
        p.kv_cache_type = GGML_TYPE_BF16;
    } else if (cache != "f32") {
        throw std::runtime_error(std::string(kName) + ": " + ml.path() + ": " + kKvCacheType.hf + " = " + cache +
                                 ": only f32 and bf16 are implemented");
    }
    return p;
}

[[noreturn]] void refuse(const ModelLoader & ml, const std::string & why) {
    throw std::runtime_error(std::string(kName) + ": " + ml.path() + ": " + why);
}

// Variants of the architecture this code does not implement. Each would load and compute
// garbage, so they are refused when the checkpoint is opened, before any weight is read.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto is = [&](const Key & key, const char * want) {
        const std::string have = ml.get_str(key);
        if (have != want) refuse(ml, std::string(key.hf) + " = " + have + ": only " + want + " is implemented");
    };
    auto flag = [&](const Key & key, bool want) {
        if (ml.get_bool(key) != want) {
            refuse(ml, std::string(key.hf) + " = " + (want ? "false" : "true") + ": only " + (want ? "true" : "false") + " is implemented");
        }
    };
    auto equal = [&](const Key & key, uint32_t want, const std::string & what) {
        const uint32_t have = ml.get_u32(key);
        if (have != want) refuse(ml, std::string(key.hf) + " = " + std::to_string(have) + ", expected " + std::to_string(want) + what);
    };

    is(kBaseLlm, kBaseLlmName);
    flag(kFunctionHead, true);
    flag(kUserText, false);
    flag(kAsrHead, false);
    // The LLM's input is the weighted sum of its channels, with nothing learned added to one.
    const std::string fusion = ml.get_str(kFusion, "add");
    if (fusion != "add") refuse(ml, std::string(kFusion.hf) + " = " + fusion + ": only add is implemented");
    if (ml.get_bool(kChannelEmbeds, false)) refuse(ml, std::string(kChannelEmbeds.hf) + " = true: only false is implemented");

    is(kNormalize, "NA");
    is(kWindow, "hann");
    flag(kLog, true);
    equal(kSplicing, 1, "");
    // NeMo's default, which the published file leaves out: log(mel + guard), as NemoFeatures computes it
    const std::string guard = ml.get_str(kLogGuardType, "add");
    if (guard != "add") refuse(ml, std::string(kLogGuardType.hf) + " = " + guard + ": only add is implemented");

    is(kAttention, "rel_pos");
    is(kContextStyle, "chunked_limited");
    flag(kCausalDown, true);
    is(kConvContext, "causal");
    is(kConvNorm, "layer_norm");
    is(kSubsamplingType, "dw_striding");
    flag(kUseBias, false);
    // The encoder's frames reach the LLM's projection as they are: nothing between them, and
    // no layer of the encoder that drops frames (a factor of 1 builds none, whatever its kind).
    is(kAdapter, "nemo.collections.speechlm2.modules.perception.IdentityConnector");
    const uint32_t reduction = ml.get_u32(kReduction, 1);
    if (reduction != 1) refuse(ml, std::string(kReduction.hf) + " = " + std::to_string(reduction) + ": only 1 (no reduction) is implemented");
    equal(kFeatIn, p.mel.n_mels, ", the mel bins of " + std::string(kMels.hf));
    is(kJointAct, "relu");
    equal(kJointEnc, p.enc.n_embd, ", " + std::string(kEmbd.hf));

    is(kSubBackbone, "t5gemma");
    equal(kSubLayers, 1, " layer in the subword encoder (" + std::string(kSubBackbone.hf) + ")");
    flag(kGatedFusion, true);
    flag(kBosEosEmb, true);
    flag(kSubwordFlag, true);
    // The speech generator's two attentions are written for the values the published file
    // leaves to its libraries' defaults. A soft-cap on the scores (attn_logit_softcapping) is
    // not among them: the attention the model is run with does not apply one.
    const std::pair<const Key *, float> defaults[] = {
        {&kTtsRopeGlobal, kTtsRopeGlobalBase}, {&kTtsRopeLocal, kTtsRopeLocalBase}, {&kTtsAttnScalar, kTtsAttnScalarValue},
        {&kTtsNormEps, kTtsNormEpsValue},      {&kSubRope, kSubRopeBase},           {&kSubAttnScalar, kTtsAttnScalarValue},
        {&kSubNormEps, kTtsNormEpsValue},
    };
    for (const auto & [key, want] : defaults) {
        const float have = ml.get_f32(*key, want);
        if (have != want) refuse(ml, std::string(key->hf) + " = " + std::to_string(have) + ": only " + std::to_string(want) + " is implemented");
    }
    for (const Key * key : {&kTtsActivation, &kSubActivation}) {
        const std::string have = ml.get_str(*key, "gelu_pytorch_tanh");
        if (have != "gelu_pytorch_tanh") refuse(ml, std::string(key->hf) + " = " + have + ": only gelu_pytorch_tanh is implemented");
    }
    if (p.tts_global_every == 0) refuse(ml, std::string(kTtsGlobalEvery.hf) + " = 0: which blocks look back over the whole conversation");
    // a token's flags, as wide as the subword encoder, are added to its embedding for the backbone
    equal(kSubEmbd, p.tts_embd, ", " + std::string(kTtsEmbd.hf));
    equal(kCodecCodebooks, p.n_codebooks, ", " + std::string(kCodebooks.hf));

    const std::pair<const Key *, uint32_t> needed[] = {
        {&kSampleRate, p.mel.sample_rate}, {&kMels, p.mel.n_mels},     {&kFft, p.mel.n_fft},
        {&kWinStride, p.mel.hop_length},   {&kWinSize, p.mel.win_length}, {&kLayers, p.enc.n_layer},
        {&kEmbd, p.enc.n_embd},            {&kHeads, p.enc.n_head},    {&kFfFactor, p.enc.n_ff},
        {&kConvKernel, p.enc.conv_kernel}, {&kSubChannels, p.enc.sub_channels}, {&kPosEmbMax, p.enc.pos_emb_max},
        {&kPredHidden, p.rnnt.pred_hidden}, {&kPredLayers, p.rnnt.pred_layers}, {&kJointDim, p.rnnt.joint_dim},
        {&kLlmEmbd, p.llm_embd},           {&kTtsEmbd, p.tts_embd},    {&kTtsLayers, p.tts_layers},
        {&kTtsHeads, p.tts_heads},         {&kTtsHeadDim, p.tts_head_dim}, {&kTtsFf, p.tts_ff},
        {&kSubEmbd, p.sub_embd},           {&kSubHeads, p.sub_heads},  {&kSubHeadDim, p.sub_head_dim},
        {&kSubFf, p.sub_ff},               {&kCodebooks, p.n_codebooks}, {&kCodebookSize, p.codebook_size},
        {&kLatent, p.latent},              {&kMogLayers, p.mog_layers}, {&kMogPredictions, p.mog_predictions},
        {&kMogLowRank, p.mog_low_rank},    {&kMogFf, p.mog_ff},        {&kCodecHidden, p.codec_hidden},
        {&kCodecKernel, p.codec_kernel},   {&kCodecBlocks, p.codec_blocks}, {&kCodecFft, p.codec_n_fft},
        {&kCodecHop, p.codec_hop},         {&kOutRate, p.out_sample_rate},
    };
    for (const auto & [key, value] : needed) {
        if (value == 0) refuse(ml, std::string(key->hf) + " gives 0");
    }

    // the encoder's streaming geometry, as the shared FastConformer runs it
    const layers::FastConformerParams & enc = p.enc;
    if ((enc.subsampling & (enc.subsampling - 1)) != 0 || enc.subsampling == 0) {
        refuse(ml, std::string(kSubsampling.hf) + " = " + std::to_string(enc.subsampling) + " is not a power of 2");
    }
    if (enc.n_embd % enc.n_head != 0) {
        refuse(ml, std::string(kEmbd.hf) + " = " + std::to_string(enc.n_embd) + " is not a multiple of " + kHeads.hf + " = " +
                   std::to_string(enc.n_head));
    }
    const std::string context = std::string(kContext.hf) + " = [" + std::to_string(enc.left_context) + ", " +
                                std::to_string(enc.right_context) + "]: ";
    // zero frames in front of a stream stand for the padding of its first chunk: they must
    // come out as the frames every chunk drops
    if (enc.chunk_mel() - enc.first_chunk_mel() != int64_t(enc.drop_extra) * enc.subsampling) {
        refuse(ml, context + "a first chunk of " + std::to_string(enc.first_chunk_mel()) + " mel frames and later ones of " +
                   std::to_string(enc.chunk_mel()) + ", expected " + std::to_string(enc.drop_extra * enc.subsampling) + " apart");
    }
    if (enc.left_context == 0) refuse(ml, context + "the encoder needs a left context");
    // the attention cache is a ring of whole chunks
    if (enc.left_context % enc.chunk_enc() != 0) {
        refuse(ml, context + "the left context is not a multiple of the chunk's " + std::to_string(enc.chunk_enc()) + " frames");
    }
    const uint64_t window = uint64_t(enc.left_context) + uint64_t(enc.chunk_enc());
    if (window > enc.pos_emb_max) {
        refuse(ml, context + "an attention window of " + std::to_string(window) + " frames, " + kPosEmbMax.hf + " = " +
                   std::to_string(enc.pos_emb_max));
    }

    // The mixture's components are cut to a top p. An integer under that key is a number of
    // components to keep instead, and a 1 read as a float cannot be told from 1.0.
    if (!(p.top_p > 0.0f && p.top_p < 1.0f)) {
        refuse(ml, std::string(kTopP.hf) + " = " + std::to_string(p.top_p) + ": only a top p above 0 and under 1 is implemented");
    }
    // the codes before a frame whose text token ends a turn are always the codes of silence
    if (!ml.get_bool(kSilenceOnEos, true)) refuse(ml, std::string(kSilenceOnEos.hf) + " = false: only true is implemented");

    // The stream gives hop samples a frame of the spectrum when the frames' overlap splits
    // evenly on both sides of them, and the transform has a last bin of its own.
    if (p.codec_n_fft % 2 != 0 || p.codec_hop > p.codec_n_fft || (p.codec_n_fft - p.codec_hop) % 2 != 0) {
        refuse(ml, std::string(kCodecFft.hf) + " = " + std::to_string(p.codec_n_fft) + " with " + kCodecHop.hf + " = " +
                   std::to_string(p.codec_hop) + ": only an even transform whose frames overlap by an even number of samples is implemented");
    }
    // a code frame is as many samples as the decoder's stages and its inverse STFT make of it
    const uint64_t upsampling = uint64_t(p.codec_rates[0]) * p.codec_rates[1] * p.codec_rates[2] * p.codec_hop;
    if (upsampling != p.codec_samples_per_token) {
        refuse(ml, std::string(kCodecRatio.hf) + " = " + std::to_string(p.codec_samples_per_token) + ", the codec's rates and hop give " +
                   std::to_string(upsampling));
    }
    // full duplex: a frame heard and a frame said last the same time
    if (uint64_t(p.frame_samples()) * p.out_sample_rate != uint64_t(p.codec_samples_per_token) * p.mel.sample_rate) {
        refuse(ml, "a frame in is " + std::to_string(p.frame_samples()) + " samples at " + std::to_string(p.mel.sample_rate) +
                   " Hz, a frame out " + std::to_string(p.codec_samples_per_token) + " samples at " +
                   std::to_string(p.out_sample_rate) + " Hz (" + kOutRate.hf + "): not the same duration");
    }
}

// What the tensors must say before they are declared: Params took these from the file.
void check_tensors(const ModelLoader & ml, const Params & p) {
    if (p.llm_layers == 0) refuse(ml, "no tensor stt_model.llm.layers.0.norm.weight: the LLM is missing");
    const size_t unknown = p.llm_pattern.find('?');
    if (unknown != std::string::npos) {
        refuse(ml, "stt_model.llm.layers." + std::to_string(unknown) + ".mixer is none or several of a Mamba-2 mixer (in_proj), "
                   "an MLP (up_proj) and an attention (q_proj); the layers are " + p.llm_pattern);
    }
    const std::pair<const char *, uint32_t> needed[] = {
        {"stt_model.embed_tokens.weight", p.llm_vocab},
        {"stt_model.llm.layers.N.mixer.A_log (a Mamba-2 layer)", p.mamba_heads},
        {"stt_model.llm.layers.N.mixer.norm.weight", p.mamba_inner},
        {"stt_model.llm.layers.N.mixer.conv1d.weight", p.mamba_conv},
        {"stt_model.llm.layers.N.mixer.up_proj.weight (an MLP layer)", p.llm_ff},
        {"stt_model.llm.layers.N.mixer.q_proj.weight (an attention layer)", p.attn_q},
        {"stt_model.llm.layers.N.mixer.k_proj.weight", p.attn_kv},
        {"tts_model.tts_model.embed_subword.embed_tokens.weight", p.sub_chars},
    };
    for (const auto & [name, value] : needed) {
        if (value == 0) refuse(ml, std::string("missing tensor ") + name);
    }
    // The float types the graphs compute with. Another one would be an operation that no
    // backend runs, which ggml answers by stopping the process.
    for (const TensorInfo & t : ml.tensors()) {
        if (t.type != GGML_TYPE_F16 && t.type != GGML_TYPE_BF16) continue;
        const bool can = bf16_weight(t.name);
        if (!can || t.type != GGML_TYPE_BF16) refuse(ml, "tensor " + t.name + " is " + t.dtype + ", expected F32" + (can ? " or BF16" : ""));
    }
    if (p.voice_positions == 0) {
        refuse(ml, std::string("no tensor tts_model.audio_prompt_latents.") + p.voice + " for the voice " + kVoice.hf + " names");
    }
    // the heads the blocks are cut into
    const uint32_t state2 = p.mamba_xbc - p.mamba_inner; // B and C: groups * state each
    if (p.mamba_inner % p.mamba_heads != 0 || p.mamba_xbc <= p.mamba_inner || state2 % (2 * p.mamba_groups) != 0) {
        refuse(ml, "Mamba-2 layers of " + std::to_string(p.mamba_inner) + " inner and " + std::to_string(p.mamba_xbc) +
                   " conv channels do not split into " + std::to_string(p.mamba_heads) + " heads and " +
                   std::to_string(p.mamba_groups) + " groups");
    }
    if (p.attn_q % p.attn_head_dim != 0 || p.attn_kv % p.attn_head_dim != 0 || p.attn_q % p.attn_kv != 0) {
        refuse(ml, "attention layers of " + std::to_string(p.attn_q) + " query and " + std::to_string(p.attn_kv) +
                   " key floats do not split into heads of " + std::to_string(p.attn_head_dim));
    }
}

// The id of a special token in the base LLM's tokenizer, -1 for a name this code does not
// know the id of: <s>, </s>, and <SPECIAL_n> at n.
int32_t base_llm_id(const std::string & token) {
    if (token == "<s>") return 1;
    if (token == "</s>") return 2;
    const std::string head = "<SPECIAL_";
    if (token.size() < head.size() + 2 || token.compare(0, head.size(), head) != 0 || token.back() != '>') return -1;
    int32_t n = 0;
    for (size_t i = head.size(); i + 1 < token.size(); ++i) {
        if (token[i] < '0' || token[i] > '9' || n > 100000) return -1;
        n = n * 10 + (token[i] - '0');
    }
    return n;
}

// The LLM's tokenizer, from the file beside the checkpoint, and the ids the model speaks in.
void load_tokenizer(const ModelLoader & ml, Shared & s) {
    namespace fs = std::filesystem;
    const fs::path dir  = fs::is_directory(ml.path()) ? fs::path(ml.path()) : fs::path(ml.path()).parent_path();
    const fs::path file = dir / kTokenizerFile;
    if (!fs::exists(file)) {
        throw std::runtime_error(std::string(kName) + ": " + dir.string() + ": missing " + kTokenizerFile +
                                 "; it is the tokenizer of " + kBaseLlmName + ", which this checkpoint does not contain");
    }
    s.tokenizer = std::make_unique<layers::BpeTokenizer>(layers::BpeTokenizer::load(file.string()));
    if (s.tokenizer->vocab_size() != s.p.llm_vocab) {
        throw std::runtime_error(std::string(kName) + ": " + file.string() + " has " + std::to_string(s.tokenizer->vocab_size()) +
                                 " tokens, the LLM's embedding table " + std::to_string(s.p.llm_vocab) +
                                 ": it is not the tokenizer of " + kBaseLlmName);
    }
    // The ids are the checkpoint's: its embedding rows and its per-token tables sit at the
    // ids the base LLM's tokenizer gives these names.
    auto id_of = [&](const std::string & token, const char * what) {
        const int32_t id = s.tokenizer->token_id(token);
        if (id < 0 || !s.tokenizer->is_special(id)) {
            throw std::runtime_error(std::string(kName) + ": " + file.string() + " has no special token " + token + ", " + what);
        }
        const int32_t expected = base_llm_id(token);
        if (expected >= 0 && id != expected) {
            throw std::runtime_error(std::string(kName) + ": " + file.string() + " has " + token + " at id " + std::to_string(id) +
                                     ", the tokenizer of " + kBaseLlmName + " at id " + std::to_string(expected));
        }
        return id;
    };
    Params & p = s.p;
    p.pad_id          = id_of(p.pad_token, kPadToken.hf);
    p.bos_id          = id_of(p.bos_token, kBosToken.hf);
    p.eos_id          = id_of(p.eos_token, kEosToken.hf);
    p.call_start_id   = id_of(kCallStart, "which starts a tool call");
    p.call_end_id     = id_of(kCallEnd, "which ends a tool call");
    p.response_end_id = id_of(kResponseEnd, "which ends a tool's answer");
}

// The small integer tables: an index out of its range would read past an embedding table.
void load_tables(ModelLoader & ml, Shared & s) {
    const Params & p = s.p;
    const std::string sub = "tts_model.tts_model.embed_subword.";
    auto in_range = [&](const std::string & name, const std::vector<int64_t> & values, int64_t end) {
        for (size_t i = 0; i < values.size(); ++i) {
            if (values[i] < 0 || values[i] >= end) {
                refuse(ml, name + "[" + std::to_string(i) + "] = " + std::to_string(values[i]) + ", expected 0 .. " +
                           std::to_string(end - 1));
            }
        }
    };
    // an entry per token id, the pad entry last: the first table's takes the place of the last token
    s.special_flags   = ml.read_host_int(sub + "bos_eos_emb.special_flags", {p.llm_vocab});
    s.is_continuation = ml.read_host_int(sub + "subword_flag_emb.is_continuation", {int64_t(p.llm_vocab) + 1});
    s.bos_eos_pad     = ml.read_host_int(sub + "bos_eos_emb.pad_tensor", {1})[0];
    s.subword_pad     = ml.read_host_int(sub + "subword_flag_emb.pad_tensor", {1})[0];
    in_range(sub + "bos_eos_emb.special_flags", s.special_flags, 3);
    in_range(sub + "subword_flag_emb.is_continuation", s.is_continuation, 2);
    in_range(sub + "bos_eos_emb.pad_tensor", {s.bos_eos_pad}, int64_t(s.special_flags.size()));
    in_range(sub + "subword_flag_emb.pad_tensor", {s.subword_pad}, int64_t(s.is_continuation.size()));

    s.silence_codes = ml.read_host_int("tts_model.codec_silence_tokens", {p.n_codebooks});
    s.control_codes = ml.read_host_int("tts_model._control_codes", {3});
    in_range("tts_model.codec_silence_tokens", s.silence_codes, p.codebook_size);
    // speech BOS, EOS and PAD follow a codebook's codes
    const std::vector<int64_t> expected = {int64_t(p.codebook_size) + 2, int64_t(p.codebook_size) + 1, int64_t(p.codebook_size)};
    if (s.control_codes != expected) {
        refuse(ml, "tts_model._control_codes = [" + std::to_string(s.control_codes[0]) + ", " + std::to_string(s.control_codes[1]) +
                   ", " + std::to_string(s.control_codes[2]) + "], expected [" + std::to_string(expected[0]) + ", " +
                   std::to_string(expected[1]) + ", " + std::to_string(expected[2]) + "]");
    }
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    const Params & p = s.p;
    // before the weights: a folder without the tokenizer fails in a moment, not after 41 GiB
    load_tokenizer(ml, s);

    s.rnnt_vocab = ml.get_str_array(kRnntPieces);
    if (s.rnnt_vocab.size() + 1 != p.rnnt.vocab_size) {
        refuse(ml, std::string(kRnntPieces.hf) + " has " + std::to_string(s.rnnt_vocab.size()) + " pieces, " + kRnntVocab.hf +
                   " = " + std::to_string(p.rnnt.vocab_size - 1));
    }

    ml.rename(Format::Safetensors, kNames);
    const std::string featurizer = "stt_model.perception.preprocessor.featurizer.";
    s.mel_fb     = ml.read_host(featurizer + "fb", {int64_t(p.mel.n_fft) / 2 + 1, p.mel.n_mels});
    s.mel_window = ml.read_host(featurizer + "window", {p.mel.win_length});
    s.enc    = layers::FastConformerWeights::declare(ml, p.enc);
    s.proj_w = ml.require("stt_model.perception.proj.weight", {p.enc.n_embd, p.llm_embd});
    s.proj_b = ml.require("stt_model.perception.proj.bias", {p.llm_embd});
    s.rnnt   = layers::RnntWeights::declare(ml, p.rnnt);
    s.llm    = LlmWeights::declare(ml, p);
    s.tts    = TtsWeights::declare(ml, p);
    s.codec  = CodecWeights::declare(ml, p);
    load_tables(ml, s);
    s.tables = tts_tables(s);

    weights  = ml.load(device);
    s.device = device;
}

//
// stage runners
//

// Conversations that one loaded model serves at once, unless --s2s.engine.max_slots says
// otherwise. Every slot holds the caches of a conversation of Params::max_positions frames
// from the start (kv_bytes()).
constexpr int kMaxSlots = 4;

// Bytes of attention keys and values a slot holds: the LLM's, and the speech generator's for
// the frame with its text and without.
size_t kv_bytes(const Params & p) {
    size_t attention = 0;
    for (const char kind : p.llm_pattern) attention += kind == '*';
    const size_t llm = attention * 2 * size_t(p.attn_kv) * p.max_positions;
    const size_t tts = size_t(p.tts_layers) * 2 * 2 * size_t(p.tts_heads) * p.tts_head_dim * (size_t(p.voice_positions) + p.max_positions);
    return (llm + tts) * ggml_type_size(p.kv_cache_type);
}

[[noreturn]] void no_weights() {
    throw std::runtime_error(std::string(kName) + ": the model was loaded without weights");
}

// Items of one frame of a network: all of a batch but those that end their request.
int max_batch(const SchedulerParams & params) {
    return std::min(params.max_slots, params.max_batch_size);
}

// Each item is one frame of a conversation's PCM -> the encoder's frame of it. The mel frames
// are those of the whole signal: a frame whose window passes the samples received waits for
// the next step. A tail shorter than a frame, at the end of the stream, is dropped: no
// silence is made up.
class VoiceChatPerceptionModelRunner : public ModelRunner {
public:
    VoiceChatPerceptionModelRunner(const Shared & s, const SchedulerParams & params) : s_(s), streams_(size_t(params.max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        mel_     = std::make_unique<layers::NemoFeatures>(kName, s.p.mel, s.mel_fb, &s.mel_window);
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<layers::FastConformer>(kName, s.p.enc, s.enc, layers::FastConformerHead{}, *gr_, params.max_slots,
                                                           max_batch(params));
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) no_weights();
        const Params & p = s_.p;
        const size_t n_mels = p.enc.n_mels, d = p.enc.n_embd, step = size_t(p.enc.chunk_frames()) * n_mels;
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<layers::FastConformerInput> heard;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            Stream & st = streams_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                st = Stream{};
                st.mel.assign(size_t(p.enc.first_pad()) * n_mels, 0.0f); // what the encoder reads in front of a stream
                encoder_->reset_slot(item.slot);
            }
            const std::vector<float> & pcm = inputs[i].pcm;
            if (int64_t(pcm.size()) > p.frame_samples()) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(pcm.size()) + " samples for one frame of " +
                                       std::to_string(p.frame_samples()));
            }
            if (int64_t(pcm.size()) < p.frame_samples()) continue;
            feed(st, pcm);
            if (st.mel.size() < size_t(p.enc.chunk_mel()) * n_mels) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(st.mel.size() / n_mels) + " mel frames after frame " +
                                       std::to_string(st.frames) + " of a conversation, the encoder reads " +
                                       std::to_string(p.enc.chunk_mel()));
            }
            heard.push_back({item.slot, st.mel.data(), int(std::min<int64_t>(st.frames, p.enc.left_context)), -1, st.frames == 0});
            indices.push_back(i);
        }
        if (heard.empty()) return out;
        std::vector<float> frames;
        encoder_->forward(heard, frames);
        for (size_t b = 0; b < heard.size(); ++b) {
            out[indices[b]].data.features.assign(frames.begin() + std::ptrdiff_t(b * d), frames.begin() + std::ptrdiff_t((b + 1) * d));
            Stream & st = streams_[size_t(heard[b].slot)];
            st.mel.erase(st.mel.begin(), st.mel.begin() + std::ptrdiff_t(step)); // the next frame's start
            ++st.frames;
        }
        return out;
    }

private:
    struct Stream {
        std::vector<float> audio;          // samples the front end still needs
        int64_t            audio_base = 0; // stream index of audio[0]
        int64_t            n_mel      = 0; // mel frames computed so far
        std::vector<float> mel;            // from the next encoder frame's first on, n_mels each
        int64_t            frames     = 0; // encoder frames so far
    };

    // The mel frames whose window lies on the samples so far, appended to st.mel. The first
    // ones see n_fft / 2 zeros in front, as a centered transform of the whole signal does.
    void feed(Stream & st, const std::vector<float> & pcm) {
        const int64_t half = s_.p.mel.n_fft / 2, hop = s_.p.mel.hop_length, n_mels = s_.p.enc.n_mels;
        st.audio.insert(st.audio.end(), pcm.begin(), pcm.end());
        const int64_t end  = st.audio_base + int64_t(st.audio.size());
        const int64_t have = end >= half ? (end - half) / hop + 1 : 0;
        if (have > st.n_mel) {
            metrics::Span span("features");
            std::vector<float> frames;
            int64_t first = 0; // the mel frame frames[0] is
            if (st.n_mel * hop < half) {
                mel_->compute(st.audio.data(), st.audio.size(), /*pad_left =*/ true, frames);
            } else {
                const int64_t off = st.n_mel * hop - half - st.audio_base;
                mel_->compute(st.audio.data() + off, st.audio.size() - size_t(off), /*pad_left =*/ false, frames);
                first = st.n_mel;
            }
            const int64_t skip = st.n_mel - first;
            const int64_t take = std::min<int64_t>(int64_t(frames.size()) / n_mels - skip, have - st.n_mel);
            if (take > 0) {
                st.mel.insert(st.mel.end(), frames.begin() + skip * n_mels, frames.begin() + (skip + take) * n_mels);
                st.n_mel += take;
            }
        }
        // keep the left context of the next mel frame
        const int64_t keep = std::max<int64_t>(0, st.n_mel * hop - half);
        if (keep > st.audio_base) {
            st.audio.erase(st.audio.begin(), st.audio.begin() + (keep - st.audio_base));
            st.audio_base = keep;
        }
    }

    const Shared &                         s_;
    std::vector<Stream>                    streams_; // per slot
    std::unique_ptr<layers::NemoFeatures>  mel_;
    std::unique_ptr<GraphRunner>           gr_;
    std::unique_ptr<layers::FastConformer> encoder_;
    SlotRequests                           slots_;
};

// Each item is one encoder frame -> the agent's text token of that position. The LLM reads,
// beside the frame, its own text and tool tokens of the position before.
// TODO: the user's words (VoiceChatTranscript), tool calls and the tool channel's answers, once a
// stage can send the client more than the last stage's text.
class VoiceChatThinkerModelRunner : public ModelRunner {
public:
    VoiceChatThinkerModelRunner(const Shared & s, const SchedulerParams & params)
        : s_(s), said_(size_t(params.max_slots)) {
        if (!s.device) return;
        gr_  = std::make_unique<GraphRunner>(s.device);
        llm_ = std::make_unique<VoiceChatLlm>(s.p, s.llm, s.proj_w, s.proj_b, *gr_, params.max_slots, int(s.p.max_positions));
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!llm_) no_weights();
        const Params & p = s_.p;
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<LlmInput> rows;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            LlmOutput & said = said_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                llm_->reset_slot(item.slot);
                said = {p.pad_id, p.pad_id};
            }
            const std::vector<float> & frame = inputs[i].features;
            if (frame.size() != p.enc.n_embd) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(frame.size()) + " floats for one encoder frame of " +
                                       std::to_string(p.enc.n_embd));
            }
            // The scheduler runs this frame alone: the conversation fails, the others go on.
            if (llm_->positions(item.slot) >= int(p.max_positions)) {
                throw std::runtime_error(std::string(kName) + ": the conversation has its " + std::to_string(p.max_positions) +
                                         " frames, the longest this model takes");
            }
            rows.push_back({item.slot, frame.data(), -1, said.text, said.func});
            indices.push_back(i);
        }
        if (rows.empty()) return out;
        std::vector<LlmOutput> now;
        llm_->step(rows, now);
        for (size_t b = 0; b < rows.size(); ++b) {
            said_[size_t(rows[b].slot)] = now[b];
            out[indices[b]].data.tokens = {now[b].text};
        }
        return out;
    }

private:
    const Shared &                s_;
    std::vector<LlmOutput>        said_; // per slot: the tokens of its last position
    std::unique_ptr<GraphRunner>  gr_;
    std::unique_ptr<VoiceChatLlm> llm_;
    SlotRequests                  slots_;
};

// Each item is one text token -> that token and the audio codes of its frame.
class VoiceChatTalkerModelRunner : public ModelRunner {
public:
    VoiceChatTalkerModelRunner(const Shared & s, const SchedulerParams & params)
        : s_(s), started_(size_t(params.max_slots), false) {
        if (!s.device) return;
        gr_  = std::make_unique<GraphRunner>(s.device);
        tts_ = std::make_unique<VoiceChatTts>(s.p, s.tts, s.tables, *gr_, params.max_slots, int(s.p.max_positions));
        sampling_.guidance    = s.p.guidance_scale;
        sampling_.top_p       = s.p.top_p;
        sampling_.noise_scale = s.p.noise_scale;
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!tts_) no_weights();
        const size_t n_cb = s_.p.n_codebooks;
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<TtsInput> to_say;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            if (slots_.is_new(item.slot, item.id)) {
                tts_->reset_slot(item.slot, kSeed);
                started_.at(size_t(item.slot)) = false;
            }
            const std::vector<int32_t> & tokens = inputs[i].tokens;
            if (tokens.size() != 1) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(tokens.size()) + " text tokens for one frame");
            }
            out[i].data.tokens.assign(1 + n_cb, 0);
            out[i].data.tokens[0] = tokens[0];
            // The model speaks from its second position on: the first frame's codes are zeros,
            // and the speech generator does not see the first position's token.
            if (!started_[size_t(item.slot)]) {
                started_[size_t(item.slot)] = true;
                continue;
            }
            TtsInput frame;
            frame.slot = item.slot;
            frame.text = tokens[0];
            to_say.push_back(frame);
            indices.push_back(i);
        }
        if (to_say.empty()) return out;
        std::vector<int32_t> codes;
        tts_->step(to_say, sampling_, codes);
        for (size_t b = 0; b < to_say.size(); ++b) {
            std::copy(codes.begin() + std::ptrdiff_t(b * n_cb), codes.begin() + std::ptrdiff_t((b + 1) * n_cb),
                      out[indices[b]].data.tokens.begin() + 1);
        }
        return out;
    }

private:
    const Shared &                s_;
    std::vector<bool>             started_; // per slot: its conversation is past the first position
    TtsSampling                   sampling_;
    std::unique_ptr<GraphRunner>  gr_;
    std::unique_ptr<VoiceChatTts> tts_;
    SlotRequests                  slots_;
};

// The bytes of `text` that end no character in its middle; the rest stays in `text`. A token
// of the LLM is bytes, and a character of several can be split over two of them.
std::string take_whole_characters(std::string & text) {
    size_t end = text.size(), lead = text.size();
    for (size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const unsigned char c = static_cast<unsigned char>(text[text.size() - back]);
        if ((c & 0xC0) == 0x80) continue; // a continuation byte: its lead is further back
        lead = text.size() - back;
        break;
    }
    if (lead < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[lead]);
        const size_t length = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (lead + length > text.size()) end = lead; // its last bytes are still to come
    }
    std::string whole = text.substr(0, end);
    text.erase(0, end);
    return whole;
}

// Each item is one text token and its frame of codes -> the frame's PCM and the token's text.
class VoiceChatCode2wavModelRunner : public ModelRunner {
public:
    VoiceChatCode2wavModelRunner(const Shared & s, const SchedulerParams & params) : s_(s), streams_(size_t(params.max_slots)) {
        if (!s.device) return;
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<VoiceChatCodec>(s.p, s.codec, s.silence_codes, s.control_codes, *gr_, params.max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) no_weights();
        const Params & p = s_.p;
        const size_t n_cb = p.n_codebooks, per = p.codec_samples_per_token;
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<CodecInput> frames;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            Stream & st = streams_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                codec_->reset_slot(item.slot);
                st = Stream{};
            }
            const std::vector<int32_t> & tokens = inputs[i].tokens;
            if (tokens.size() != 1 + n_cb) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(tokens.size()) + " tokens for one frame, expected " +
                                       std::to_string(1 + n_cb));
            }
            out[i].data.text = text(st, tokens[0]);
            out[i].audio_done = ++st.frames * p.frame_samples();
            frames.push_back({item.slot, tokens.data() + 1});
            indices.push_back(i);
        }
        if (frames.empty()) return out;
        std::vector<float> samples;
        codec_->decode(frames, samples);
        for (size_t b = 0; b < frames.size(); ++b) {
            out[indices[b]].data.pcm.assign(samples.begin() + std::ptrdiff_t(b * per), samples.begin() + std::ptrdiff_t((b + 1) * per));
        }
        return out;
    }

private:
    struct Stream {
        int64_t     frames = 0;     // of the conversation, decoded so far
        std::string text;           // bytes of a character whose last are still to come
        bool        spoken = false; // the agent has said something
    };

    // What the client reads for a text token: nothing for the three that say who has the turn.
    std::string text(Stream & st, int32_t token) const {
        const Params & p = s_.p;
        if (token == p.bos_id && st.spoken) st.text += '\n'; // a line a turn
        if (token == p.pad_id || token == p.bos_id || token == p.eos_id) return take_whole_characters(st.text);
        if (token < 0 || size_t(token) >= s_.tables.token_bytes.size()) {
            throw std::logic_error(std::string(kName) + ": text token " + std::to_string(token) + " of " +
                                   std::to_string(s_.tables.token_bytes.size()));
        }
        st.text  += s_.tables.token_bytes[size_t(token)];
        st.spoken = true;
        return take_whole_characters(st.text);
    }

    const Shared &                  s_;
    std::vector<Stream>             streams_; // per slot
    std::unique_ptr<GraphRunner>    gr_;
    std::unique_ptr<VoiceChatCodec> codec_;
    SlotRequests                    slots_;
};

//
// schedulers
//

// Every stage runs one frame of a conversation a step: frame k + 1 needs the state frame k
// left in the slot. Frames of the same length share a batch, so a graph keeps its shape.
class VoiceChatFrameSessionScheduler : public SessionScheduler {
public:
    using SessionScheduler::SessionScheduler;

protected:
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
    bool    fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return chunked_session::same_length(batch, r, n) && SessionScheduler::fits(batch, r, n);
    }
};

class VoiceChatPerceptionSessionScheduler : public VoiceChatFrameSessionScheduler {
public:
    using VoiceChatFrameSessionScheduler::VoiceChatFrameSessionScheduler;
    const char * name() const override { return "voicechat_perception_session_scheduler"; }
};

// A conversation has Params::max_positions frames at most, and the runner fails the batch of
// the frame after: that frame runs in a batch of its own, so that only its conversation ends.
class VoiceChatThinkerSessionScheduler : public VoiceChatFrameSessionScheduler {
public:
    VoiceChatThinkerSessionScheduler(const SchedulerParams & params, int64_t max_positions)
        : VoiceChatFrameSessionScheduler(params), limit_(max_positions * params.chunk) {}
    const char * name() const override { return "voicechat_thinker_session_scheduler"; }

protected:
    bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        if (r.phase == Phase::Prefill && r.n_past >= limit_) return false; // only as a batch's first
        for (const BatchItem & item : batch.items) {
            if (item.phase == Phase::Prefill && item.pos >= limit_) return false;
        }
        return VoiceChatFrameSessionScheduler::fits(batch, r, n);
    }

private:
    int64_t limit_; // units of a conversation's frames
};

class VoiceChatTalkerSessionScheduler : public VoiceChatFrameSessionScheduler {
public:
    using VoiceChatFrameSessionScheduler::VoiceChatFrameSessionScheduler;
    const char * name() const override { return "voicechat_talker_session_scheduler"; }
};

class VoiceChatCode2wavSessionScheduler : public VoiceChatFrameSessionScheduler {
public:
    using VoiceChatFrameSessionScheduler::VoiceChatFrameSessionScheduler;
    const char * name() const override { return "voicechat_code2wav_session_scheduler"; }
};

//
// model
//

class VoiceChat : public Model {
public:
    VoiceChat(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return kName; }
    Task         task() const override { return Task::S2S; }
    // of the user's audio. The agent's is Params::out_sample_rate.
    // TODO: tell the server the rate of the output, once a model can have two.
    uint32_t     sample_rate() const override { return s_.p.mel.sample_rate; }
    ModelCapabilities capabilities() const override { return {Capability::RealtimeConversation}; }

    std::string describe() const override {
        const Params & p = s_.p;
        size_t mamba = 0, mlp = 0, attention = 0;
        for (const char kind : p.llm_pattern) {
            mamba     += kind == 'M';
            mlp       += kind == '-';
            attention += kind == '*';
        }
        std::string out =
            "LLM " + std::to_string(p.llm_layers) + " blocks (" + std::to_string(mamba) + " Mamba-2, " + std::to_string(mlp) +
            " MLP, " + std::to_string(attention) + " attention), d_model " + std::to_string(p.llm_embd) +
            "; encoder " + std::to_string(p.enc.n_layer) + " layers, d_model " + std::to_string(p.enc.n_embd) +
            "; TTS " + std::to_string(p.tts_layers) + " layers, d_model " + std::to_string(p.tts_embd) + ", " +
            std::to_string(p.n_codebooks) + " codebooks of " + std::to_string(p.codebook_size) +
            "; frame " + std::to_string(p.frame_samples()) + " samples in at " + std::to_string(p.mel.sample_rate) + " Hz, " +
            std::to_string(p.codec_samples_per_token) + " out at " + std::to_string(p.out_sample_rate) +
            " Hz; voice " + p.voice + "; conversations of " + std::to_string(p.max_positions) + " frames at most, K/V " +
            std::to_string(kv_bytes(p) >> 20) + " MiB per slot, " + std::to_string(kMaxSlots) + " slots; " +
            std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override { return nemotronlabs_voicechat_s2s_streaming::pipeline_config(s_); }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return nemotronlabs_voicechat_s2s_streaming::create_scheduler(s_, stage);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        return nemotronlabs_voicechat_s2s_streaming::create_model_runner(s_, stage);
    }

private:
    Shared                   s_;        // what the stages share
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

} // namespace

bool bf16_weight(const std::string & tensor) {
    for (const char * name : {"stt_model.embed_tokens.weight", "stt_model.lm_head.weight", "stt_model.function_head.weight"}) {
        if (tensor == name) return true;
    }
    // <prefix><block number>.<one of the names>
    auto of_block = [&](const std::string & prefix, std::initializer_list<const char *> names) {
        if (tensor.compare(0, prefix.size(), prefix) != 0) return false;
        size_t i = prefix.size();
        while (i < tensor.size() && tensor[i] >= '0' && tensor[i] <= '9') ++i;
        if (i == prefix.size() || i == tensor.size() || tensor[i] != '.') return false;
        const std::string rest = tensor.substr(i + 1);
        for (const char * name : names) {
            if (rest == name) return true;
        }
        return false;
    };
    return of_block("stt_model.llm.layers.",
                    {"mixer.in_proj.weight", "mixer.out_proj.weight", "mixer.up_proj.weight", "mixer.down_proj.weight", "mixer.q_proj.weight",
                     "mixer.k_proj.weight", "mixer.v_proj.weight", "mixer.o_proj.weight"}) ||
           of_block("tts_model.tts_model.backbone.layers.",
                    {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                     "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"});
}

namespace {
// the file's name, or for a weight made in memory its place in the network
std::string weight_name(const ggml_tensor * t, const std::string & place) { return t->name[0] != '\0' ? std::string(t->name) : place; }
} // namespace

void check_f32_type(const ggml_tensor * t, const std::string & place) {
    if (t->type != GGML_TYPE_F32) {
        throw std::runtime_error(std::string(kName) + ": tensor " + weight_name(t, place) + " is " + ggml_type_name(t->type) + ", expected f32");
    }
}

void check_matrix_type(ggml_tensor * t, const std::string & place, ggml_backend_dev_t device, bool table) {
    if (t->type == GGML_TYPE_F32) return;
    if (t->type != GGML_TYPE_BF16) {
        throw std::runtime_error(std::string(kName) + ": tensor " + weight_name(t, place) + " is " + ggml_type_name(t->type) +
                                 ", expected f32 or bf16");
    }
    const std::unique_ptr<ggml_context, void (*)(ggml_context *)> probe(ggml_init({ggml_tensor_overhead() * 4, nullptr, /*no_alloc =*/ true}),
                                                                         ggml_free);
    if (!probe) throw std::runtime_error(std::string(kName) + ": cannot create a ggml context to check a weight's type");
    ggml_context *      ctx = probe.get();
    const ggml_tensor * op  = table ? ggml_get_rows(ctx, t, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1))
                                    : ggml_mul_mat(ctx, t, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t->ne[0], 1));
    if (!ggml_backend_dev_supports_op(device, op)) {
        throw std::runtime_error(std::string(kName) + ": " + ggml_backend_dev_name(device) + " has no " + ggml_op_name(op->op) +
                                 " for the bf16 tensor " + weight_name(t, place));
    }
}

PipelineConfig pipeline_config(const Shared & s) {
    const Params & p = s.p;
    SchedulerParams perception, thinker, talker, code2wav;
    perception.chunk = p.frame_samples();     // units: PCM samples in, floats of an encoder frame out
    thinker.chunk    = p.enc.n_embd;          // units: those floats in, a text token out
    talker.chunk     = 1;                     // units: that token in, it and the frame's codes out
    code2wav.chunk   = 1 + int64_t(p.n_codebooks); // units: those in, PCM and text out
    for (SchedulerParams * params : {&perception, &thinker, &talker, &code2wav}) {
        params->max_slots       = kMaxSlots;
        params->max_batch_units = params->chunk * 1024; // a batch is bound by its frames (max_batch_size), not by their size
    }
    return {{
        {"perception", SchedulerKind::Session, perception, "thinker"},
        {"thinker",    SchedulerKind::Session, thinker,    "talker"},
        {"talker",     SchedulerKind::Session, talker,     "code2wav"},
        {"code2wav",   SchedulerKind::Session, code2wav,   ""},
    }};
}

std::unique_ptr<Scheduler> create_scheduler(const Shared & s, const StageConfig & stage) {
    if (stage.name == "perception") return std::make_unique<VoiceChatPerceptionSessionScheduler>(stage.params);
    if (stage.name == "thinker")    return std::make_unique<VoiceChatThinkerSessionScheduler>(stage.params, int64_t(s.p.max_positions));
    if (stage.name == "talker")     return std::make_unique<VoiceChatTalkerSessionScheduler>(stage.params);
    if (stage.name == "code2wav")   return std::make_unique<VoiceChatCode2wavSessionScheduler>(stage.params);
    throw std::invalid_argument(std::string(kName) + " has no stage " + stage.name);
}

std::unique_ptr<ModelRunner> create_model_runner(const Shared & s, const StageConfig & stage) {
    if (stage.name == "perception") return std::make_unique<VoiceChatPerceptionModelRunner>(s, stage.params);
    if (stage.name == "thinker")    return std::make_unique<VoiceChatThinkerModelRunner>(s, stage.params);
    if (stage.name == "talker")     return std::make_unique<VoiceChatTalkerModelRunner>(s, stage.params);
    if (stage.name == "code2wav")   return std::make_unique<VoiceChatCode2wavModelRunner>(s, stage.params);
    throw std::invalid_argument(std::string(kName) + " has no stage " + stage.name);
}

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    check_supported(ml, s.p);
    check_tensors(ml, s.p); // names and shapes only: `vwedjat inspect` refuses what a load would
    if (device) load_weights(ml, device, s, weights);
}

} // namespace nemotronlabs_voicechat_s2s_streaming

std::unique_ptr<Model> load_nemotronlabs_voicechat_s2s_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    namespace vc = nemotronlabs_voicechat_s2s_streaming;
    return vc::matches(ml) ? std::make_unique<vc::VoiceChat>(ml, device) : nullptr;
}

} // namespace vwedjat
