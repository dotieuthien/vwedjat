# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf", "numpy", "safetensors", "huggingface_hub"]
# ///
"""Convert ZeroTTS to a vwedjat model folder.

    uv run tools/convert/zerotts_to_gguf.py --out models/zerotts-vi

writes

    zerotts.f32.gguf   the model in one file (zerotts.<quant>.gguf with --quant)
    README.md          model card: sources and licenses

ZeroTTS is published in parts: the backbone as GGUF (zeroweight-ai/ZeroTTS-GGUF,
gguf/zerotts-<quant>.gguf) with the tokenizer as a file of that repo, the voices in
zeroweight-ai/ZeroTTS, and its codec, MOSS-Audio-Tokenizer-Nano, as ONNX graphs there and
as safetensors in OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano. The GGUF holds

    the backbone   its keys (zerotts.*) and tensors, bytes unchanged
    the codec      keys zerotts.codec.*, tensors codec.* (float32): the decoder, with the
                   weight norm of the quantizer's projections folded in
    the tokenizer  tokenizer.huggingface.json, the repo's tokenizer.json as it is
    the voices     zerotts.voices (names, the default first) and a tensor voices.<name>
                   each; silence_frame, the codes the codec decodes to silence
    the sources    zerotts.source.{backbone,voices,codec}.{repo,file,sha256,license}

The voices are those of zeroweight-ai/ZeroTTS, which the model's own package downloads:
the copies in the GGUF repo are older, and its `maichi`, the default voice, is another
set of latents than the one published since.

--zerotts, --voices and --codec take a local folder with the published files instead of a
repo id.
Both projects' licenses apply to the output: MIT (ZeroTTS) and Apache-2.0 (the codec).
"""

import argparse
import hashlib
import json
import os

import gguf
import numpy as np
from safetensors import safe_open

ZEROTTS_REPO = "zeroweight-ai/ZeroTTS-GGUF"
VOICES_REPO = "zeroweight-ai/ZeroTTS"
VOICES_FILES = "voices/*/voice.bin"
CODEC_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
CODEC_WEIGHTS = "model-00001-of-00001.safetensors"
# of the codec's "layer_norm": its model code builds nn.LayerNorm(eps=1e-5); the config does not say
LAYER_NORM_EPS = 1e-5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(source, filename, revision):
    """The local path of a file of a folder or of a Hugging Face repo."""
    if os.path.isdir(source):
        path = os.path.join(source, filename)
        if not os.path.exists(path):
            raise SystemExit(f"{source} has no {filename}")
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source, filename, revision=revision)


def copy_backbone(reader, writer):
    """Every key and tensor of the published GGUF, as it is."""
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue  # the writer's own
        sub_type = field.types[1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), field.types[0], sub_type=sub_type)
    for t in reader.tensors:
        # a quantized tensor's data is its packed bytes; the writer works its shape out of them
        writer.add_tensor(t.name, np.ascontiguousarray(t.data), raw_dtype=t.tensor_type)


def fold_weight_norm(g, v):
    """PyTorch's weight norm of a 1x1 convolution: w = g v / |v| per output."""
    v = v.reshape(v.shape[0], -1).astype(np.float64)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (g.reshape(-1, 1).astype(np.float64) * v / norm).astype(np.float32)


def add_codec(writer, config, weights, num_codebooks):
    """The decoder of the MOSS audio tokenizer, under the names of layers/codec/moss.
    Returns how many tensors and parameters it wrote."""
    if config.get("quantizer_type") != "rlfq":
        raise SystemExit(f"codec: quantizer_type {config.get('quantizer_type')!r}, not rlfq")
    quantizer = config["quantizer_kwargs"]
    if quantizer["num_quantizers"] != num_codebooks:
        raise SystemExit(f"codec: {quantizer['num_quantizers']} codebooks, the backbone has {num_codebooks}")
    channels = config["number_channels"]
    if channels > 1 and not config.get("enable_channel_interleave", True):
        raise SystemExit("codec: channels that are not interleaved are not supported")

    # the decoder: a patch, then (transformer, patch) pairs
    modules = config["decoder_kwargs"]
    if modules[0]["module_type"] != "PatchedPretransform" or len(modules) % 2 != 1:
        raise SystemExit("codec: the decoder is not a patch followed by (transformer, patch) pairs")
    stages = []
    for s in range(len(modules) // 2):
        transformer, patch = modules[2 * s + 1], modules[2 * s + 2]
        if (transformer["module_type"] != "Transformer" or patch["module_type"] != "PatchedPretransform"
                or not transformer["causal"] or transformer["norm"] != "layer_norm" or transformer["gating"] != "none"
                or transformer["positional_embedding"] != "rope" or transformer.get("layer_scale") is None):
            raise SystemExit(f"codec stage {s}: only causal layer_norm transformers with RoPE, layer scale "
                             "and no gating, each followed by a patch")
        stages.append((transformer, patch))

    key = "zerotts.codec."
    writer.add_uint32(key + "sample_rate", config["sampling_rate"])
    writer.add_uint32(key + "frame_length", config["downsample_rate"])
    writer.add_uint32(key + "channel_count", channels)
    writer.add_uint32(key + "code_dim", config["code_dim"])
    writer.add_string(key + "quantizer", "rlfq")
    writer.add_uint32(key + "rvq_dim", quantizer["rvq_dim"])
    writer.add_uint32(key + "codebook_dim", quantizer["codebook_dim"])
    writer.add_uint32(key + "codebook_size", quantizer["codebook_size"])
    writer.add_uint32(key + "patch", modules[0]["patch_size"])
    writer.add_uint32(key + "stage_count", len(stages))
    for s, (transformer, patch) in enumerate(stages):
        stage = f"{key}stage.{s}."
        writer.add_uint32(stage + "input_length", transformer["input_dimension"])
        writer.add_uint32(stage + "output_length", transformer["output_dimension"])
        writer.add_uint32(stage + "block_count", transformer["num_layers"])
        writer.add_uint32(stage + "embedding_length", transformer["d_model"])
        writer.add_uint32(stage + "feed_forward_length", transformer["dim_feedforward"])
        writer.add_uint32(stage + "attention.head_count", transformer["num_heads"])
        writer.add_float32(stage + "context_seconds", transformer["context_duration"])
        writer.add_float32(stage + "rope.freq_base", transformer.get("max_period", 10000))
        writer.add_float32(stage + "attention.layer_norm_epsilon", LAYER_NORM_EPS)
        writer.add_uint32(stage + "patch", patch["patch_size"])

    def get(name):
        return weights.get_tensor(name).astype(np.float32)

    written = []

    def add(name, array):
        writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
        written.append(array.size)

    wn = ".parametrizations.weight.original"
    for i in range(num_codebooks):
        q = f"quantizer.quantizers.{i}."
        add(f"codec.vq.{i}.codebook.weight", get(q + "codebook.weight"))
        add(f"codec.vq.{i}.out.weight", fold_weight_norm(get(q + "out_proj" + wn + "0"), get(q + "out_proj" + wn + "1")))
        add(f"codec.vq.{i}.out.bias", get(q + "out_proj.bias"))
    add("codec.vq_out.weight", fold_weight_norm(get("quantizer.output_proj" + wn + "0"), get("quantizer.output_proj" + wn + "1")))
    add("codec.vq_out.bias", get("quantizer.output_proj.bias"))
    for s, (transformer, _) in enumerate(stages):
        src, dst = f"decoder.{2 * s + 1}.", f"codec.dec.{s}."
        add(dst + "in.weight", get(src + "input_proj.weight"))
        add(dst + "out.weight", get(src + "output_proj.weight"))
        for n in range(transformer["num_layers"]):
            layer, blk = f"{src}transformer.layers.{n}.", f"{dst}blk.{n}."
            for ours, theirs in (("attn_norm.weight", "norm1.weight"), ("attn_norm.bias", "norm1.bias"),
                                 ("ffn_norm.weight", "norm2.weight"), ("ffn_norm.bias", "norm2.bias"),
                                 ("attn_qkv.weight", "self_attn.in_proj.weight"),
                                 ("attn_output.weight", "self_attn.out_proj.weight"),
                                 ("ffn_up.weight", "ffn.0.weight"), ("ffn_down.weight", "ffn.2.weight"),
                                 ("attn_scale", "layer_scale_1.scale"), ("ffn_scale", "layer_scale_2.scale")):
                add(blk + ours, get(layer + theirs))
    return len(written), sum(written)


def add_voices(writer, source, revision, d_model, n_voice_queries):
    """The repo's voices, in the order of voices/index.json. Returns their names and the
    sha256 of their latents, voice after voice in that order: two repos publish voices of
    the same names, and the hash says which were taken."""
    with open(fetch(source, "voices/index.json", revision), encoding="utf-8") as f:
        names = [v["name"] for v in json.load(f)["voices"]]
    if not names:
        raise SystemExit("voices/index.json lists no voice")
    h = hashlib.sha256()
    for name in names:
        # voice.bin: the latents as raw float32, query after query
        latents = np.fromfile(fetch(source, f"voices/{name}/voice.bin", revision), dtype="<f4")
        if latents.size != n_voice_queries * d_model:
            raise SystemExit(f"voice {name}: {latents.size} floats, not {n_voice_queries} x {d_model}")
        h.update(latents.tobytes())
        writer.add_tensor(f"voices.{name}", latents.reshape(n_voice_queries, d_model))
    writer.add_array("zerotts.voices", names)
    return names, h.hexdigest()


def add_silence_frame(writer, source, revision, num_codebooks, codebook_size):
    silence = np.load(fetch(source, "silence_frame.npy", revision)).reshape(-1)
    if silence.size != num_codebooks or silence.min() < 0 or silence.max() >= codebook_size:
        raise SystemExit(f"silence_frame.npy: {silence.tolist()}, not {num_codebooks} codes below {codebook_size}")
    writer.add_tensor("silence_frame", silence.astype(np.float32))


def add_source(writer, part, source, published, filename, digest, license):
    """Where a part comes from. A local folder is taken to hold the published files; the
    sha256 says which."""
    record = {"repo": published if os.path.isdir(source) else source, "file": filename,
              "sha256": digest, "license": license}
    for name, value in record.items():
        writer.add_string(f"zerotts.source.{part}.{name}", value)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--quant", default="f32", help="which backbone of the repo: f32, q8_0, q4_0 (default: f32)")
    ap.add_argument("--zerotts", default=ZEROTTS_REPO, help="repo id or local folder")
    ap.add_argument("--zerotts-revision", default=None)
    ap.add_argument("--voices", default=VOICES_REPO, help="repo id or local folder with voices/")
    ap.add_argument("--voices-revision", default=None)
    ap.add_argument("--codec", default=CODEC_REPO, help="repo id or local folder")
    ap.add_argument("--codec-revision", default=None)
    args = ap.parse_args()

    backbone_file = f"gguf/zerotts-{args.quant}.gguf"
    backbone_path = fetch(args.zerotts, backbone_file, args.zerotts_revision)
    codec_path = fetch(args.codec, CODEC_WEIGHTS, args.codec_revision)
    reader = gguf.GGUFReader(backbone_path)

    def hparam(name):
        return int(reader.fields[f"zerotts.{name}"].contents())

    num_codebooks, codebook_size = hparam("num_codebooks"), hparam("codebook_size")

    with open(fetch(args.zerotts, "config.json", args.zerotts_revision), encoding="utf-8") as f:
        config = json.load(f)
    if config.get("text_format", "bpe") != "bpe":
        raise SystemExit(f"config.json: text_format {config['text_format']!r}, not bpe")
    with open(fetch(args.zerotts, "tokenizer.json", args.zerotts_revision), encoding="utf-8") as f:
        tokenizer = f.read()
    with open(fetch(args.codec, "config.json", args.codec_revision), encoding="utf-8") as f:
        codec_config = json.load(f)
    if codec_config["sampling_rate"] != config["sample_rate"]:
        raise SystemExit(f"the codec decodes to {codec_config['sampling_rate']} Hz, ZeroTTS says {config['sample_rate']}")
    if codec_config["quantizer_kwargs"]["codebook_size"] != codebook_size:
        raise SystemExit("the codec and the backbone have codebooks of different sizes")

    os.makedirs(args.out, exist_ok=True)
    name = f"zerotts.{args.quant}.gguf"
    out = os.path.join(args.out, name)
    writer = gguf.GGUFWriter(out, "zerotts")
    copy_backbone(reader, writer)
    writer.add_string("tokenizer.huggingface.json", tokenizer)
    voices, voices_digest = add_voices(writer, args.voices, args.voices_revision, hparam("d_model"), hparam("n_voice_queries"))
    add_silence_frame(writer, args.zerotts, args.zerotts_revision, num_codebooks, codebook_size)
    sources = [add_source(writer, "backbone", args.zerotts, ZEROTTS_REPO, backbone_file, sha256(backbone_path), "mit"),
               add_source(writer, "voices", args.voices, VOICES_REPO, VOICES_FILES, voices_digest, "mit"),
               add_source(writer, "codec", args.codec, CODEC_REPO, CODEC_WEIGHTS, sha256(codec_path), "apache-2.0")]
    with safe_open(codec_path, framework="np") as weights:
        codec_tensors, codec_params = add_codec(writer, codec_config, weights, num_codebooks)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # the backbone's tensors read back equal to the published file's, byte for byte
    back = {t.name: t for t in gguf.GGUFReader(out).tensors}
    for t in reader.tensors:
        b = back.get(t.name)
        if b is None or b.tensor_type != t.tensor_type or b.data.tobytes() != t.data.tobytes():
            raise SystemExit(f"{out}: {t.name} does not read back equal to {backbone_file}")

    backbone_params = sum(int(np.prod(t.shape)) for t in reader.tensors)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card(name, args.quant, sources, hparam, codec_config, voices,
                           len(reader.tensors), backbone_params, codec_tensors, codec_params))
    print(f"{args.out}: {name}, {os.path.getsize(out) / 1e6:.1f} MB, {len(reader.tensors)} backbone tensors "
          f"({backbone_params / 1e6:.1f} M parameters), {codec_tensors} codec tensors ({codec_params / 1e6:.1f} M), "
          f"voices {', '.join(voices)}; verified")


def model_card(name, quant, sources, hparam, codec_config, voices,
               backbone_tensors, backbone_params, codec_tensors, codec_params):
    backbone, voices_repo, codec = (s["repo"] for s in sources)
    rate = codec_config["sampling_rate"]
    return f"""---
license: mit
language: vi
pipeline_tag: text-to-speech
tags: [zerotts, zero-shot, streaming, moss-audio-tokenizer, gguf]
---

# ZeroTTS (Vietnamese)

Zero-shot text-to-speech for Vietnamese, with code-switched English, at {rate // 1000} kHz,
trained by ZeroWeight AI. Its codec is MOSS-Audio-Tokenizer-Nano, by the OpenMOSS team.

Original checkpoints: [{backbone}](https://huggingface.co/{backbone}) (backbone, tokenizer),
[{voices_repo}](https://huggingface.co/{voices_repo}) (voices) and [{codec}](https://huggingface.co/{codec}) (codec)

## Model

| | |
|---|---|
| Architecture | text encoder and global decoder ({hparam('n_layers')} layers each, {hparam('d_model')} wide), depth decoder ({hparam('local_n_layers')} layers); the codec's decoder |
| Parameters | {backbone_params / 1e6:.1f} M, and {codec_params / 1e6:.1f} M in the codec's decoder |
| Input | text, {hparam('vocab_size')} BPE tokens; a voice of {hparam('n_voice_queries')} latent vectors |
| Output | {hparam('num_codebooks')} codes of {hparam('codebook_size')} a frame, {rate / codec_config['downsample_rate']:g} frames a second; {rate // 1000} kHz audio, {codec_config['number_channels']} channels |
| Voices | {', '.join(f'`{v}`' for v in voices)} |

## Files

| File | |
|---|---|
| `{name}` | the backbone ({backbone_tensors} tensors, {quant}, with their original names), the codec's decoder ({codec_tensors} tensors, float32), the tokenizer and the voices |

## Notes

- The backbone's keys and tensors are the original GGUF's, unchanged.
- Of the codec, only the decoder is kept, with the weight norm of the quantizer's projections folded in.
- The GGUF records the sha256 of the original backbone and codec files and of the voices' latents (`zerotts.source.*`).

## License

MIT (ZeroTTS: the backbone, the tokenizer and the voices) and Apache-2.0 (the codec), as the
original checkpoints.
"""


if __name__ == "__main__":
    main()
