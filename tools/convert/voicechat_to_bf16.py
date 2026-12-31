# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Write a NemotronLabs VoiceChat model folder that keeps part of the model in BF16.

    uv run tools/convert/voicechat_to_bf16.py \
        --model models/NVIDIA-NemotronLabs-VoiceChat-11B --out models/voicechat-11b-bf16 [--parts all]

--parts llm (the default) changes no value. The published model.safetensors keeps bfloat16
values in the float32 tensors of its LLM: the low 16 bits of every float are zero, so the
upper 16 are the whole value. The weights of the LLM's products and its embedding table are
written as BF16 and every other tensor is copied: 41.3 GiB become 23.7. A chosen tensor with
a value that bfloat16 does not hold stops the conversion.

--parts all also rounds the matrices of the speech generator's backbone to BF16 (they are
float32 values: this changes them, by up to 1 part in 256) and asks the engine to keep the
attention caches of the LLM and of that backbone in BF16 (config.json, vwedjat.kv_cache_type):
22.5 GiB, and half the cache memory of a conversation. The encoder, the layers around the
backbone and the codec stay float32.

writes

    model.safetensors  the same tensors, the chosen ones as BF16
    config.json        copied; with --parts all, vwedjat.kv_cache_type = "bf16" added
    tokenizer.json, LICENSE  copied when the folder has them
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys

import numpy as np

# The tensors the engine accepts as BF16 (bf16_weight() in the model's code): the weights of
# the products of the LLM and of the speech generator's backbone, and the LLM's embedding table.
LLM = [
    r"^stt_model\.llm\.layers\.\d+\.mixer\.(in|out|up|down|q|k|v|o)_proj\.weight$",
    r"^stt_model\.(embed_tokens|lm_head|function_head)\.weight$",
]
BACKBONE = [
    r"^tts_model\.tts_model\.backbone\.layers\.\d+\.self_attn\.(q|k|v|o)_proj\.weight$",
    r"^tts_model\.tts_model\.backbone\.layers\.\d+\.mlp\.(gate|up|down)_proj\.weight$",
]
COPIED = ["tokenizer.json", "LICENSE"]


def to_bf16(bits: np.ndarray) -> np.ndarray:
    """The upper 16 bits of float32 values, rounded to nearest, ties to even."""
    wide = bits.astype(np.uint64)
    return ((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16).astype("<u2")


def convert(src: str, dst: str, rounded: bool) -> None:
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", None)
    data = np.memmap(src, dtype=np.uint8, mode="r", offset=8 + n)
    order = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])

    def bits_of(info: dict) -> np.ndarray:
        begin, end = info["data_offsets"]
        return np.frombuffer(data[begin:end], dtype="<u4")

    out_header, plan, offset, exact, changed = {}, [], 0, 0, 0
    for name, info in order:
        begin, end = info["data_offsets"]
        lossless = any(re.search(p, name) for p in LLM)
        as_bf16 = lossless or (rounded and any(re.search(p, name) for p in BACKBONE))
        if as_bf16:
            if info["dtype"] != "F32" or len(info["shape"]) != 2:
                sys.exit(f"{src}: {name} is {info['dtype']} {info['shape']}, expected an F32 matrix")
            bits = bits_of(info)
            if lossless and (bits & 0xFFFF).any():
                sys.exit(f"{src}: {name} has float32 values that bfloat16 does not hold: BF16 would round them")
            if ((bits >> 23) & 0xFF == 0xFF).any() or ((to_bf16(bits) >> 7) & 0xFF == 0xFF).any():
                sys.exit(f"{src}: {name} has a value that is no number, or one too large for bfloat16")
            exact += lossless
            changed += not lossless
        size = (end - begin) // 2 if as_bf16 else end - begin
        out_header[name] = {
            "dtype": "BF16" if as_bf16 else info["dtype"],
            "shape": info["shape"],
            "data_offsets": [offset, offset + size],
        }
        plan.append((info, as_bf16))
        offset += size
    if exact == 0 or (rounded and changed == 0):
        sys.exit(f"{src}: it has no matrix of the LLM{' or of the speech generator' if exact else ''} under the names of the published model")
    if meta is not None:
        out_header["__metadata__"] = meta

    text = json.dumps(out_header, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for info, as_bf16 in plan:
            if as_bf16:
                to_bf16(bits_of(info)).tofile(f)
            else:
                begin, end = info["data_offsets"]
                f.write(data[begin:end])
    print(f"{dst}: {len(order)} tensors, {exact} as BF16 with no value changed" + (f", {changed} rounded to BF16" if rounded else "") +
          f": {len(data) / 2**30:.2f} GiB -> {offset / 2**30:.2f} GiB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the folder of the published checkpoint")
    ap.add_argument("--out", required=True, help="the folder to write")
    ap.add_argument("--parts", choices=["llm", "all"], default="llm",
                    help="llm: the LLM's matrices, no value changed; all: also the speech generator's backbone, rounded, and BF16 caches")
    args = ap.parse_args()
    if os.path.abspath(args.model) == os.path.abspath(args.out):
        sys.exit("--out is the folder of --model: the conversion reads the file it would write")
    os.makedirs(args.out, exist_ok=True)
    convert(os.path.join(args.model, "model.safetensors"), os.path.join(args.out, "model.safetensors"), args.parts == "all")
    with open(os.path.join(args.model, "config.json")) as f:
        config = json.load(f)
    if args.parts == "all":
        config.setdefault("vwedjat", {})["kv_cache_type"] = "bf16"
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    for name in COPIED:
        if os.path.exists(os.path.join(args.model, name)):
            shutil.copyfile(os.path.join(args.model, name), os.path.join(args.out, name))


if __name__ == "__main__":
    main()
