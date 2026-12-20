# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf", "numpy", "safetensors", "huggingface_hub"]
# ///
"""Put a ZeroTTS model in one GGUF that vwedjat loads.

    uv run tools/convert/zerotts_to_gguf.py --out models/zerotts/zerotts-tts-f32.gguf

ZeroTTS is published in parts: the backbone as GGUF (zeroweight-ai/ZeroTTS-GGUF,
gguf/zerotts-<quant>.gguf), the tokenizer and the voices as files of that repo, and its
codec, MOSS-Audio-Tokenizer-Nano, as ONNX graphs there and as safetensors in
OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano. The output holds

    the backbone   its keys (zerotts.*) and tensors, bytes unchanged
    the codec      keys zerotts.codec.*, tensors codec.* (float32): the decoder, with the
                   weight norm of the quantizer's projections folded in
    the tokenizer  tokenizer.huggingface.json, the repo's tokenizer.json as it is
    the voices     zerotts.voices (names, the default first) and a tensor voices.<name>
                   each; silence_frame, the codes the codec decodes to silence

--zerotts and --codec take a local folder with the same files instead of a repo id.
Both projects' licenses apply to the output: MIT (ZeroTTS) and Apache-2.0 (the codec).
"""

import argparse
import json
import os

import gguf
import numpy as np
from safetensors import safe_open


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
    """The decoder of the MOSS audio tokenizer, under the names of layers/moss_codec."""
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
                or transformer["positional_embedding"] != "rope" or transformer.get("max_period", 10000) != 10000
                or transformer.get("layer_scale") is None):
            raise SystemExit(f"codec stage {s}: only causal layer_norm transformers with RoPE of period 10000, "
                             "layer scale and no gating, each followed by a patch")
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
        writer.add_uint32(stage + "patch", patch["patch_size"])

    def get(name):
        return weights.get_tensor(name).astype(np.float32)

    def add(name, array):
        writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))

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


def add_voices(writer, source, revision, d_model, n_voice_queries, num_codebooks, codebook_size):
    """The repo's voices, in the order of voices/index.json, and its silence frame."""
    with open(fetch(source, "voices/index.json", revision), encoding="utf-8") as f:
        names = [v["name"] for v in json.load(f)["voices"]]
    if not names:
        raise SystemExit("voices/index.json lists no voice")
    for name in names:
        # voice.bin: the latents as raw float32, query after query
        latents = np.fromfile(fetch(source, f"voices/{name}/voice.bin", revision), dtype="<f4")
        if latents.size != n_voice_queries * d_model:
            raise SystemExit(f"voice {name}: {latents.size} floats, not {n_voice_queries} x {d_model}")
        writer.add_tensor(f"voices.{name}", latents.reshape(n_voice_queries, d_model))
    writer.add_array("zerotts.voices", names)

    silence = np.load(fetch(source, "silence_frame.npy", revision)).reshape(-1)
    if silence.size != num_codebooks or silence.min() < 0 or silence.max() >= codebook_size:
        raise SystemExit(f"silence_frame.npy: {silence.tolist()}, not {num_codebooks} codes below {codebook_size}")
    writer.add_tensor("silence_frame", silence.astype(np.float32))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the GGUF to write")
    ap.add_argument("--quant", default="f32", help="which backbone of the repo: f32, q8_0, q4_0 (default: f32)")
    ap.add_argument("--zerotts", default="zeroweight-ai/ZeroTTS-GGUF", help="repo id or local folder")
    ap.add_argument("--zerotts-revision", default=None)
    ap.add_argument("--codec", default="OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", help="repo id or local folder")
    ap.add_argument("--codec-revision", default=None)
    args = ap.parse_args()

    reader = gguf.GGUFReader(fetch(args.zerotts, f"gguf/zerotts-{args.quant}.gguf", args.zerotts_revision))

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

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = gguf.GGUFWriter(args.out, "zerotts")
    copy_backbone(reader, writer)
    writer.add_string("tokenizer.huggingface.json", tokenizer)
    names = add_voices(writer, args.zerotts, args.zerotts_revision, hparam("d_model"), hparam("n_voice_queries"),
                       num_codebooks, codebook_size)
    with safe_open(fetch(args.codec, "model-00001-of-00001.safetensors", args.codec_revision), framework="np") as weights:
        add_codec(writer, codec_config, weights, num_codebooks)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB, {len(reader.tensors)} backbone tensors, "
          f"voices {', '.join(names)}")


if __name__ == "__main__":
    main()
