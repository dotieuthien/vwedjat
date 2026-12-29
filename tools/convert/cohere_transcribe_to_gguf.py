# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf>=0.17", "numpy", "huggingface_hub"]
# ///
"""Convert Cohere Transcribe 2 to a GGUF for vwedjat.

    uv run tools/convert/cohere_transcribe_to_gguf.py \
        --model CohereLabs/cohere-transcribe-2.0-nano --type q8_0 --out models

writes models/cohere-transcribe-2.0-nano.q8_0.gguf: hparams, tokenizer and weights in one
file. --model takes a repo id or a local folder with the published files.

--type bf16 keeps every weight as published (bfloat16), byte for byte. q8_0 quantizes the
weights of the matrix products, and the token embedding, which is one of them; the norms,
the biases, the convolutions and the subsampling, which the model computes in float32, stay
as published.

The keys are those of src/models/cohere_transcribe_2_asr_offline, which name the values as
the repo's configs do. The tensors keep their names. Left out, as the model does not read
them: the heads that time words (aux_ctc.*), the feature extractor's filterbank and window
(computed), and the BatchNorms' training counters.

The checkpoint's license, Apache-2.0, applies to the output.
"""

import argparse
import hashlib
import json
import os
import re

import gguf
import numpy as np

ARCH = "cohere-transcribe-2"

U32, F32, BOOL, STR = "u32", "f32", "bool", "str"

# (section of the GGUF keys, file, path of the object in it, {name: type})
HPARAMS = [
    ("features.", "processor_config.json", "feature_extractor", {
        "sampling_rate": U32, "feature_size": U32, "n_fft": U32, "win_length": U32, "hop_length": U32,
        "preemphasis": F32, "max_audio_clip_s": F32}),
    ("encoder.", "config.json", "encoder_config", {
        "num_hidden_layers": U32, "hidden_size": U32, "num_attention_heads": U32, "intermediate_size": U32,
        "hidden_act": STR, "subsampling_act": STR, "conv_kernel_size": U32, "subsampling_factor": U32,
        "subsampling_conv_channels": U32, "subsampling_conv_kernel_size": U32, "subsampling_conv_stride": U32,
        "num_mel_bins": U32, "attention_bias": BOOL, "attention_output_bias": BOOL, "mlp_bias": BOOL,
        "convolution_bias": BOOL, "qk_norm": BOOL, "feed_forward_residual_scale": F32, "rms_norm_eps": F32}),
    ("encoder.", "config.json", "encoder_config.rope_parameters", {"rope_type": STR, "rope_theta": F32}),
    ("decoder.", "config.json", "decoder_config", {
        "vocab_size": U32, "num_hidden_layers": U32, "hidden_size": U32, "num_attention_heads": U32,
        "num_key_value_heads": U32, "head_dim": U32, "intermediate_size": U32, "hidden_act": STR,
        "attention_bias": BOOL, "mlp_bias": BOOL, "rms_norm_eps": F32, "encoder_hidden_size": U32}),
    ("decoder.", "config.json", "decoder_config.rope_parameters", {"rope_type": STR, "rope_theta": F32}),
    ("", "config.json", "", {"eos_token_id": U32, "decoder_start_token_id": U32, "tie_word_embeddings": BOOL}),
    ("generation.", "generation_config.json", "", {"max_length": U32}),
]

NOT_READ = re.compile(r"aux_ctc\.|preprocessor\.featurizer\.|.*\.num_batches_tracked$")

# the weights the model multiplies by in the file's type
PRODUCTS = re.compile(
    r"encoder\.layers\.\d+\.(feed_forward[12]\.(gate|up|down)_proj|self_attn\.linear_(q|k|v|out)|conv\.pointwise_conv[12])\.weight"
    r"|transf_decoder\._decoder\.(embedding\.token_embedding|encoder_bridge"
    r"|layers\.\d+\.((self|cross)_attention\.[qkvo]_proj|ffn\.(gate|up|down)_proj))\.weight")

DTYPES = {"BF16": (np.uint16, gguf.GGMLQuantizationType.BF16), "F32": (np.float32, gguf.GGMLQuantizationType.F32)}


def fetch(source, filename, revision):
    """The local path of a file of a folder or of a Hugging Face repo."""
    if os.path.isdir(source):
        path = os.path.join(source, filename)
        if not os.path.exists(path):
            raise SystemExit(f"{source} has no {filename}")
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(source, filename, revision=revision)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_safetensors(path):
    """{name: (dtype, array)}, mapped from the file; bfloat16, which numpy lacks, as uint16."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
    tensors = {}
    for name, t in header.items():
        if NOT_READ.match(name):
            continue
        if t["dtype"] not in DTYPES:
            raise SystemExit(f"{name}: {t['dtype']}, expected one of {', '.join(DTYPES)}")
        start, end = t["data_offsets"]
        tensors[name] = (t["dtype"], data[start:end].view(DTYPES[t["dtype"]][0]).reshape(t["shape"]))
    return tensors


def to_float(dtype, array):
    if dtype == "F32":
        return np.asarray(array)
    return (array.astype(np.uint32) << 16).view(np.float32)  # bfloat16 is the high half of a float32


def add_hparams(writer, read_json):
    add = {U32: writer.add_uint32, F32: writer.add_float32, BOOL: writer.add_bool, STR: writer.add_string}
    for section, filename, path, names in HPARAMS:
        values = read_json(filename)
        for part in filter(None, path.split(".")):
            values = values.get(part) or {}
        for name, kind in names.items():
            # an absent value stays absent: the model has the same defaults for both formats
            if values.get(name) is not None:
                add[kind](f"{ARCH}.{section}{name}", values[name])


def add_vocab(writer, tokenizer):
    vocab = tokenizer["model"]["vocab"]
    pieces = sorted(vocab, key=vocab.get)
    if [vocab[p] for p in pieces] != list(range(len(pieces))):
        raise SystemExit("tokenizer.json: the ids of the vocabulary are not 0, 1, 2, ...")
    writer.add_array(f"{ARCH}.tokenizer.vocab", pieces)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano", help="repo id or local folder")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--type", default="q8_0", choices=["q8_0", "bf16"], help="of the matrix products (default: q8_0)")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    def read_json(filename):
        with open(fetch(args.model, filename, args.revision), encoding="utf-8") as f:
            return json.load(f)

    model_type = read_json("config.json").get("model_type")
    if model_type != "cohere_asr_v2":
        raise SystemExit(f"{args.model}: model_type {model_type!r}, not cohere_asr_v2")
    weights = fetch(args.model, "model.safetensors", args.revision)

    name = os.path.basename(os.path.normpath(args.model))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}.{args.type}.gguf")
    writer = gguf.GGUFWriter(path, ARCH)
    writer.add_name(name)
    writer.add_license("apache-2.0")
    writer.add_string(f"{ARCH}.source.sha256", sha256(weights))  # of model.safetensors
    if args.type == "q8_0":
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    else:
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    add_hparams(writer, read_json)
    add_vocab(writer, read_json("tokenizer.json"))

    tensors = read_safetensors(weights)
    quantized = 0
    for tensor, (dtype, array) in tensors.items():
        if args.type == "q8_0" and PRODUCTS.fullmatch(tensor):
            # a 1x1 convolution's trailing dimension would make rows of one value
            rows = to_float(dtype, array).reshape(array.shape[0], -1)
            q8 = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(tensor, gguf.quants.quantize(rows, q8), raw_dtype=q8)
            quantized += 1
        elif dtype == "BF16":
            # the writer takes a type numpy lacks as bytes
            data = np.ascontiguousarray(array)
            writer.add_tensor(tensor, data.view(np.uint8), raw_dtype=DTYPES[dtype][1])
        else:
            writer.add_tensor(tensor, np.ascontiguousarray(array))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{path}: {len(tensors)} tensors, {quantized} of them q8_0, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
