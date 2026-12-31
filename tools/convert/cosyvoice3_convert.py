# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "torchaudio", "safetensors", "numpy", "pyyaml", "gguf", "transformers",
#                 "librosa", "soundfile", "onnxruntime"]
# ///
"""Convert Fun-CosyVoice3 (FunAudioLLM/Fun-CosyVoice3-0.5B-2512) to a vwedjat checkpoint.

    uv run tools/convert/cosyvoice3_convert.py --src <snapshot folder> --out models/cosyvoice3 \
        --speaker "default|prompt.wav|What the prompt says."
    uv run tools/convert/cosyvoice3_convert.py --src <snapshot folder> --out models/cosyvoice3.gguf --speaker ...

<snapshot folder> holds llm.pt, flow.pt, hift.pt, cosyvoice3.yaml, CosyVoice-BlankEN/ (Qwen2's
tokenizer and config), campplus.onnx and speech_tokenizer_v3.onnx. The output is either

    a folder: config.json, frontend.json (tokenizer), model.safetensors, README.md
    a .gguf:  the same hparams and tokenizer (as cosyvoice3.* keys) and tensors in one file

Voices: the runtime has no speech tokenizer or speaker encoder, so each --speaker
"name|wav|transcript" is turned here into what CosyVoice3's zero-shot frontend extracts from
a prompt (its text tokens, speech tokens, mel and CAM++ embedding), stored as spk.<name>.*.
The first is the default voice.

Both hold the same tensor names; src/models/cosyvoice_3_tts_streaming/ reads both, so the
hparam keys and tensor names written here are the format's contract:

    llm.embed_text.weight     Qwen2 token embedding (text tokens)
    llm.embed_speech.weight   speech tokens + 200 special ones (sos, eos, task_id, fill, ...)
    llm.layers.N.*            Qwen2 decoder layers, transformers' names
    llm.norm.weight           final RMSNorm
    llm.head.weight           hidden -> speech logits (llm_decoder)
    flow.*                    flow.pt (token embedding, pre-lookahead), its DiT estimator as flow.dit.*
    hift.*                    hift.pt with weight norm folded into each weight
    flow.noise                the flow's starting noise, {frames, n_mel}: CausalConditionalCFM
                              draws it once (torch seed 0) and every request starts from it
    spk.<name>.prompt_text    text tokens of the instruction and the transcript (ids as F32)
    spk.<name>.speech_tokens  speech tokens of the recording (ids as F32)
    spk.<name>.mel            its 80-bin log mel, {frames, n_mel}, 2 frames per speech token
    spk.<name>.embedding      its CAM++ speaker embedding

Left out: Qwen2's text head (CosyVoice3 never predicts text) and the DiT's rotary
inv_freq (the model computes it).
"""

import argparse
import hashlib
import json
import os

import torch
import yaml

LLM_PREFIX = "llm.model.model."  # CosyVoice3LM.llm (Qwen2Encoder) .model (Qwen2ForCausalLM) .model
DROPPED = ("llm.model.lm_head.weight", "decoder.estimator.rotary_embed.inv_freq")


def load_yaml(path):
    # cosyvoice3.yaml uses hyperpyyaml tags (!new:, !ref, ...); read it as plain data
    class Loader(yaml.SafeLoader):
        pass

    def any_tag(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("!", any_tag)
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=Loader)


def fold_weight_norm(state):
    """weight = g * v / ||v||, norm over every dim but 0 (torch.nn.utils.parametrizations.weight_norm, dim=0)."""
    out = {}
    for k, v in state.items():
        if k.endswith(".parametrizations.weight.original1"):
            base = k[: -len(".parametrizations.weight.original1")]
            g = state[base + ".parametrizations.weight.original0"].double()
            vv = v.double()
            norm = vv.flatten(1).norm(dim=1).reshape(g.shape)
            out[base + ".weight"] = (g * vv / norm).float()
        elif k.endswith(".parametrizations.weight.original0"):
            continue
        else:
            out[k] = v
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hparams(cfg, qwen, llm_state):
    llm_cfg, flow_cfg, hift_cfg = cfg["llm"], cfg["flow"], cfg["hift"]
    dit = flow_cfg["decoder"]["estimator"]
    cfm = flow_cfg["decoder"]["cfm_params"]["content"]
    sampling = llm_cfg["sampling"]
    speech_vocab = int(llm_cfg["speech_token_size"])
    n_speech_embd = llm_state["speech_embedding.weight"].shape[0]
    chunk_tokens = int(cfg["chunk_size"])
    return {
        "model_type": "cosyvoice3",
        "sample_rate": int(cfg["sample_rate"]),
        "token_rate": int(cfg["token_frame_rate"]),
        "token_mel_ratio": int(cfg["token_mel_ratio"]),
        "chunk_tokens": chunk_tokens,
        "llm": {
            "n_layer": int(qwen["num_hidden_layers"]),
            "n_embd": int(qwen["hidden_size"]),
            "n_head": int(qwen["num_attention_heads"]),
            "n_head_kv": int(qwen["num_key_value_heads"]),
            "n_ff": int(qwen["intermediate_size"]),
            "n_text_vocab": int(llm_state[LLM_PREFIX + "embed_tokens.weight"].shape[0]),
            "rope_theta": float(qwen["rope_theta"]),
            "rms_norm_eps": float(qwen["rms_norm_eps"]),
            "speech_vocab_size": speech_vocab,
            # speech_embedding / llm_decoder rows: the speech tokens, then sos, eos, task_id, fill
            # and unused ones; every id from speech_vocab_size up stops generation
            "n_speech_embd": int(n_speech_embd),
            "sos_id": speech_vocab + 0,
            "task_id": speech_vocab + 2,
            "end_of_prompt_id": 151646,  # <|endofprompt|>, which every prompt must hold
            "min_token_text_ratio": 2.0,
            "max_token_text_ratio": 20.0,
        },
        "sampling": {
            "top_p": float(sampling["top_p"]),
            "top_k": int(sampling["top_k"]),
            "win_size": int(sampling["win_size"]),
            "tau_r": float(sampling["tau_r"]),
        },
        "flow": {
            "n_mel": int(flow_cfg["output_size"]),
            "spk_embed_dim": int(cfg["spk_embed_dim"]),
            "pre_lookahead_len": int(flow_cfg["pre_lookahead_len"]),
            "pre_lookahead_channels": int(flow_cfg["pre_lookahead_layer"]["channels"]),
            "dim": int(dit["dim"]),
            "depth": int(dit["depth"]),
            "n_head": int(dit["heads"]),
            "head_dim": int(dit["dim_head"]),
            "ff_mult": int(dit["ff_mult"]),
            "n_timesteps": 10,  # CausalMaskedDiffWithDiT.inference
            "cfg_rate": float(cfm["inference_cfg_rate"]),
            "sigma_min": float(cfm["sigma_min"]),
            "static_chunk_size": chunk_tokens * int(cfg["token_mel_ratio"]),
        },
        "hift": {
            "base_channels": int(hift_cfg["base_channels"]),
            "nb_harmonics": int(hift_cfg["nb_harmonics"]),
            "upsample_rates": [int(v) for v in hift_cfg["upsample_rates"]],
            "upsample_kernel_sizes": [int(v) for v in hift_cfg["upsample_kernel_sizes"]],
            "n_fft": int(hift_cfg["istft_params"]["n_fft"]),
            "hop_len": int(hift_cfg["istft_params"]["hop_len"]),
            "resblock_kernel_sizes": [int(v) for v in hift_cfg["resblock_kernel_sizes"]],
            "resblock_dilations": [int(v) for v in hift_cfg["resblock_dilation_sizes"][0]],
            "source_resblock_kernel_sizes": [int(v) for v in hift_cfg["source_resblock_kernel_sizes"]],
            "source_resblock_dilations": [int(v) for v in hift_cfg["source_resblock_dilation_sizes"][0]],
            "nsf_alpha": float(hift_cfg["nsf_alpha"]),
            "nsf_sigma": float(hift_cfg["nsf_sigma"]),
            "nsf_voiced_threshold": float(hift_cfg["nsf_voiced_threshold"]),
            "lrelu_slope": float(hift_cfg["lrelu_slope"]),
            "audio_limit": float(hift_cfg["audio_limit"]),
            "conv_pre_look_right": int(hift_cfg["conv_pre_look_right"]),
            "f0_cond_channels": int(hift_cfg["f0_predictor"]["cond_channels"]),
        },
    }


def check_dilations(cfg):
    # one dilation list for every resblock is all the C++ side reads
    for key in ("resblock_dilation_sizes", "source_resblock_dilation_sizes"):
        lists = cfg["hift"][key]
        if any(d != lists[0] for d in lists):
            raise SystemExit(f"hift.{key} = {lists}: expected the same dilations for every resblock")


def collect(src):
    llm = torch.load(os.path.join(src, "llm.pt"), map_location="cpu", weights_only=True)
    flow = torch.load(os.path.join(src, "flow.pt"), map_location="cpu", weights_only=True)
    hift = fold_weight_norm(torch.load(os.path.join(src, "hift.pt"), map_location="cpu", weights_only=True))

    tensors, unknown = {}, []
    for k, v in llm.items():
        if k in DROPPED:
            continue
        if k.startswith(LLM_PREFIX):
            tensors["llm." + k[len(LLM_PREFIX):].replace("embed_tokens.", "embed_text.")] = v
        elif k == "speech_embedding.weight":
            tensors["llm.embed_speech.weight"] = v
        elif k == "llm_decoder.weight":
            tensors["llm.head.weight"] = v
        else:
            unknown.append("llm.pt: " + k)
    for k, v in flow.items():
        if k not in DROPPED:
            tensors["flow." + k.replace("decoder.estimator.", "dit.", 1)] = v
    for k, v in hift.items():
        tensors["hift." + k] = v
    if unknown:
        raise SystemExit("tensors this converter does not know:\n  " + "\n  ".join(unknown))
    return llm, tensors


def check_names(tensors):
    # GGUF caps names at 63 bytes; the safetensors folder uses the same names
    long = [k for k in tensors if len(k.encode()) >= 64]
    if long:
        raise SystemExit("tensor names of 64 bytes or more, which GGUF cannot hold:\n  " + "\n  ".join(long))


def flow_noise():
    # CausalConditionalCFM.__init__: set_all_random_seed(0), then torch.randn([1, 80, 50 * 300])
    gen = torch.Generator().manual_seed(0)
    return torch.randn([1, 80, 50 * 300], generator=gen)[0].t().contiguous()  # {frames, n_mel}


# CosyVoice3Tokenizer adds these to Qwen2's tokenizer at run time; the ids follow the
# order (tokens Qwen2 already has keep theirs)
SPECIAL_TOKENS = [
    '<|im_start|>', '<|im_end|>', '<|endofprompt|>',
    '[breath]', '<strong>', '</strong>', '[noise]',
    '[laughter]', '[cough]', '[clucking]', '[accent]',
    '[quick_breath]',
    "<laughter>", "</laughter>",
    "[hissing]", "[sigh]", "[vocalized-noise]",
    "[lipsmack]", "[mn]", "<|endofsystem|>",
    "[AA]", "[AA0]", "[AA1]", "[AA2]", "[AE]", "[AE0]", "[AE1]", "[AE2]", "[AH]", "[AH0]", "[AH1]", "[AH2]",
    "[AO]", "[AO0]", "[AO1]", "[AO2]", "[AW]", "[AW0]", "[AW1]", "[AW2]", "[AY]", "[AY0]", "[AY1]", "[AY2]",
    "[B]", "[CH]", "[D]", "[DH]", "[EH]", "[EH0]", "[EH1]", "[EH2]", "[ER]", "[ER0]", "[ER1]", "[ER2]", "[EY]",
    "[EY0]", "[EY1]", "[EY2]", "[F]", "[G]", "[HH]", "[IH]", "[IH0]", "[IH1]", "[IH2]", "[IY]", "[IY0]", "[IY1]",
    "[IY2]", "[JH]", "[K]", "[L]", "[M]", "[N]", "[NG]", "[OW]", "[OW0]", "[OW1]", "[OW2]", "[OY]", "[OY0]",
    "[OY1]", "[OY2]", "[P]", "[R]", "[S]", "[SH]", "[T]", "[TH]", "[UH]", "[UH0]", "[UH1]", "[UH2]", "[UW]",
    "[UW0]", "[UW1]", "[UW2]", "[V]", "[W]", "[Y]", "[Z]", "[ZH]",
    "[a]", "[ai]", "[an]", "[ang]", "[ao]", "[b]", "[c]", "[ch]", "[d]", "[e]", "[ei]", "[en]", "[eng]", "[f]",
    "[g]", "[h]", "[i]", "[ian]", "[in]", "[ing]", "[iu]", "[ià]", "[iàn]", "[iàng]", "[iào]", "[iá]", "[ián]",
    "[iáng]", "[iáo]", "[iè]", "[ié]", "[iòng]", "[ióng]", "[iù]", "[iú]", "[iā]", "[iān]", "[iāng]", "[iāo]",
    "[iē]", "[iě]", "[iōng]", "[iū]", "[iǎ]", "[iǎn]", "[iǎng]", "[iǎo]", "[iǒng]", "[iǔ]", "[j]", "[k]", "[l]",
    "[m]", "[n]", "[o]", "[ong]", "[ou]", "[p]", "[q]", "[r]", "[s]", "[sh]", "[t]", "[u]", "[uang]", "[ue]",
    "[un]", "[uo]", "[uà]", "[uài]", "[uàn]", "[uàng]", "[uá]", "[uái]", "[uán]", "[uáng]", "[uè]", "[ué]", "[uì]",
    "[uí]", "[uò]", "[uó]", "[uā]", "[uāi]", "[uān]", "[uāng]", "[uē]", "[uě]", "[uī]", "[uō]", "[uǎ]", "[uǎi]",
    "[uǎn]", "[uǎng]", "[uǐ]", "[uǒ]", "[vè]", "[w]", "[x]", "[y]", "[z]", "[zh]", "[à]", "[ài]", "[àn]", "[àng]",
    "[ào]", "[á]", "[ái]", "[án]", "[áng]", "[áo]", "[è]", "[èi]", "[èn]", "[èng]", "[èr]", "[é]", "[éi]", "[én]",
    "[éng]", "[ér]", "[ì]", "[ìn]", "[ìng]", "[í]", "[ín]", "[íng]", "[ò]", "[òng]", "[òu]", "[ó]", "[óng]", "[óu]",
    "[ù]", "[ùn]", "[ú]", "[ún]", "[ā]", "[āi]", "[ān]", "[āng]", "[āo]", "[ē]", "[ēi]", "[ēn]", "[ēng]", "[ě]",
    "[ěi]", "[ěn]", "[ěng]", "[ěr]", "[ī]", "[īn]", "[īng]", "[ō]", "[ōng]", "[ōu]", "[ū]", "[ūn]", "[ǎ]", "[ǎi]",
    "[ǎn]", "[ǎng]", "[ǎo]", "[ǐ]", "[ǐn]", "[ǐng]", "[ǒ]", "[ǒng]", "[ǒu]", "[ǔ]", "[ǔn]", "[ǘ]", "[ǚ]", "[ǜ]",
]


def tokenizer(path):
    """Qwen2's tokenizer with CosyVoice3's special tokens: tokens by id, merges by rank, specials."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    tok.add_special_tokens({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
                            "additional_special_tokens": SPECIAL_TOKENS})
    n = len(tok)
    tokens = tok.convert_ids_to_tokens(list(range(n)))
    if any(t is None for t in tokens):
        raise SystemExit(f"{path}: token ids are not contiguous up to {n}")
    with open(os.path.join(path, "merges.txt"), encoding="utf-8") as f:
        merges = [line.rstrip("\n") for line in f if line.strip() and not line.startswith("#version")]
    specials = [t.content for t in tok.added_tokens_decoder.values()]
    if tok.convert_tokens_to_ids("<|endofprompt|>") != 151646:
        raise SystemExit("<|endofprompt|> is not token 151646")
    return {"tokens": tokens, "merges": merges, "specials": specials, "tokenizer": tok}


def parse_speaker(spec):
    parts = spec.split("|", 2)
    if len(parts) != 3 or not all(parts):
        raise SystemExit(f"--speaker {spec!r}: expected NAME|WAV|TRANSCRIPT")
    return parts


def load_wav(path, sr):
    import soundfile
    import torchaudio

    data, rate = soundfile.read(path, dtype="float32", always_2d=True)
    speech = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
    if rate != sr:
        if rate < 16000:
            raise SystemExit(f"{path}: {rate} Hz, expected at least 16000")
        speech = torchaudio.transforms.Resample(orig_freq=rate, new_freq=sr)(speech)
    return speech


def log_mel(speech, sr, n_fft, hop, n_mels):
    """matcha.utils.audio.mel_spectrogram: reflect padding, magnitude STFT, Slaney mel, log."""
    import librosa

    fb = torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0, fmax=None)).float()
    pad = (n_fft - hop) // 2
    y = torch.nn.functional.pad(speech.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=n_fft, window=torch.hann_window(n_fft), center=False,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    return torch.log(torch.clamp(torch.matmul(fb, spec), min=1e-5))[0]  # {n_mels, frames}


def whisper_log_mel(speech):
    """whisper.log_mel_spectrogram(n_mels=128), the speech tokenizer's input."""
    import librosa

    fb = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)).float()
    stft = torch.stft(speech[0], 400, 160, window=torch.hann_window(400), return_complex=True)
    mag = stft[..., :-1].abs() ** 2
    log_spec = torch.clamp(fb @ mag, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).unsqueeze(0)  # {1, 128, frames}


def voice(src, tok, wav, prompt_text, config):
    """CosyVoiceFrontEnd.frontend_zero_shot's prompt part."""
    import numpy as np
    import onnxruntime
    import torchaudio.compliance.kaldi as kaldi

    if not prompt_text.split("<|endofprompt|>")[0] or "<|endofprompt|>" not in prompt_text:
        raise SystemExit("--instruction must end in <|endofprompt|>")
    opt = onnxruntime.SessionOptions()
    opt.intra_op_num_threads = 1
    sessions = {f: onnxruntime.InferenceSession(os.path.join(src, f), sess_options=opt, providers=["CPUExecutionProvider"])
                for f in ("speech_tokenizer_v3.onnx", "campplus.onnx")}

    s16 = load_wav(wav, 16000)
    if s16.shape[1] > 30 * 16000:
        raise SystemExit(f"{wav}: longer than 30 s, which the speech tokenizer does not take")
    feat = whisper_log_mel(s16)
    st = sessions["speech_tokenizer_v3.onnx"]
    tokens = st.run(None, {st.get_inputs()[0].name: feat.numpy(),
                           st.get_inputs()[1].name: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()

    fb = kaldi.fbank(s16, num_mel_bins=80, dither=0, sample_frequency=16000)
    fb = fb - fb.mean(dim=0, keepdim=True)
    cp = sessions["campplus.onnx"]
    embedding = cp.run(None, {cp.get_inputs()[0].name: fb.unsqueeze(0).numpy()})[0].flatten()

    mel = log_mel(load_wav(wav, config["sample_rate"]), config["sample_rate"], 1920, 480, config["flow"]["n_mel"])
    ratio = config["token_mel_ratio"]
    n = min(mel.shape[1] // ratio, len(tokens))  # the reference trims both to 2 frames per token
    if n == 0:
        raise SystemExit(f"{wav}: too short")
    text = tok.encode(prompt_text)
    return {
        "prompt_text": torch.tensor(text, dtype=torch.float32),
        "speech_tokens": torch.tensor(tokens[:n].astype(np.int64), dtype=torch.float32),
        "mel": mel[:, : ratio * n].t().contiguous(),  # {frames, n_mel}
        "embedding": torch.from_numpy(np.asarray(embedding, dtype=np.float32)),
    }


def cast(name, t, dtype):
    t = t.detach().float().contiguous()
    # matrices and embeddings in the chosen type; norms, biases, convolution kernels and
    # what the runtime reads on the CPU (noise, voices) stay F32
    if name == "flow.noise" or name.startswith("spk."):
        return t
    if dtype == "f16" and t.dim() == 2 and t.shape[0] > 1 and t.shape[1] > 1:
        return t.half()
    return t


def flat_keys(d, prefix=""):
    """config.json nesting -> GGUF keys; an int list becomes one key per element (name.0, name.1, ...)."""
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flat_keys(v, key + ".")
        elif isinstance(v, list):
            for i, e in enumerate(v):
                yield f"{key}.{i}", e
        else:
            yield key, v


def write_folder(out, config, frontend, tensors, source):
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    with open(os.path.join(out, "frontend.json"), "w", encoding="utf-8") as f:
        json.dump(frontend, f, ensure_ascii=False)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"---\nlicense: apache-2.0\nbase_model: {source}\n---\n\n"
                f"[{source}](https://huggingface.co/{source}) converted for vwedjat by "
                "tools/convert/cosyvoice3_convert.py.\n")


def write_gguf(out, config, frontend, tensors):
    import gguf

    w = gguf.GGUFWriter(out, "cosyvoice3")  # writes general.architecture
    w.add_array("cosyvoice3.speakers", config["speakers"])
    for k, v in frontend.items():
        w.add_array("cosyvoice3.tokenizer." + k, v)
    for key, v in flat_keys({k: v for k, v in config.items() if k not in ("model_type", "speakers")}):
        key = "cosyvoice3." + key
        if isinstance(v, bool):
            w.add_bool(key, v)
        elif isinstance(v, int):
            w.add_uint32(key, v)
        elif isinstance(v, float):
            w.add_float32(key, v)
        else:
            w.add_string(key, str(v))

    for name, t in tensors.items():
        w.add_tensor(name, t.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="Fun-CosyVoice3 snapshot folder")
    p.add_argument("--out", required=True, help="output folder, or a .gguf file")
    p.add_argument("--dtype", choices=["f32", "f16"], default="f16", help="matrices and embeddings")
    p.add_argument("--source", default="FunAudioLLM/Fun-CosyVoice3-0.5B-2512", help="for the model card")
    p.add_argument("--speaker", action="append", required=True, metavar="NAME|WAV|TRANSCRIPT",
                   help="a voice: a prompt recording (at least 16 kHz, at most 30 s) and what it says; repeatable")
    p.add_argument("--instruction", default="You are a helpful assistant.<|endofprompt|>",
                   help="text before each transcript; it must end in <|endofprompt|>")
    args = p.parse_args()

    cfg = load_yaml(os.path.join(args.src, "cosyvoice3.yaml"))
    check_dilations(cfg)
    with open(os.path.join(args.src, "CosyVoice-BlankEN", "config.json"), encoding="utf-8") as f:
        qwen = json.load(f)

    llm_state, tensors = collect(args.src)
    config = hparams(cfg, qwen, llm_state)
    config["source"] = {"repo": args.source,
                        **{f: sha256(os.path.join(args.src, f)) for f in ("llm.pt", "flow.pt", "hift.pt")}}
    tensors["flow.noise"] = flow_noise()
    frontend = tokenizer(os.path.join(args.src, "CosyVoice-BlankEN"))
    if config["llm"]["n_text_vocab"] < len(frontend["tokens"]):
        raise SystemExit(f"{len(frontend['tokens'])} tokenizer tokens, the LLM has {config['llm']['n_text_vocab']}")
    config["speakers"] = []
    for spec in args.speaker:
        name, wav, text = parse_speaker(spec)
        if name in config["speakers"]:
            raise SystemExit(f"--speaker {name} given twice")
        config["speakers"].append(name)
        for k, v in voice(args.src, frontend["tokenizer"], wav, args.instruction + text, config).items():
            tensors[f"spk.{name}.{k}"] = v
    del frontend["tokenizer"]
    check_names(tensors)
    tensors = {k: cast(k, v, args.dtype) for k, v in sorted(tensors.items())}

    if args.out.endswith(".gguf"):
        config.pop("source")
        write_gguf(args.out, config, frontend, tensors)
    else:
        write_folder(args.out, config, frontend, tensors, args.source)
    n = sum(t.numel() for t in tensors.values())
    print(f"{args.out}: {len(tensors)} tensors, {n / 1e6:.1f} M parameters, {args.dtype}")


if __name__ == "__main__":
    main()
