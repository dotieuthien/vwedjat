# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "numpy", "gguf>=0.17", "sentencepiece", "moshi"]
# ///
"""Convert Moshi (language model, Mimi codec, text tokenizer) to one GGUF for vwedjat.

    uv run tools/convert/moshi_to_gguf.py \
        --lm model.safetensors \
        --mimi tokenizer-e351c8d8-checkpoint125.safetensors \
        --tokenizer tokenizer_spm_32k_3.model \
        --out models/moshiko-q8_0.gguf

with the files of kyutai/moshiko-pytorch-bf16 (or moshika-pytorch-bf16) on Hugging Face.
The LM is Moshi 7B (2024-09) unless --config names another moshi LM config (JSON).

writes, as vwedjat's moshi-s2s-streaming reads it:

    moshi.*                LM hparams (u32)
    mimi.version = 1       the Mimi layout below
    tokenizer.ggml.tokens  SentencePiece pieces, by token id
    LM tensors             named as Candle's quantized Moshi names them; matrices in
                           --precision (Q8_0 by default), norms in F32
    mimi.* tensors         F32; conv weights as [kernel * in, out], transposed convs as
                           [in, kernel * out], codebooks with their squared norms

Tensors are written one at a time, so a 7B checkpoint is never held twice in memory.
"""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np
import torch
from safetensors import safe_open

QType = gguf.GGMLQuantizationType

# moshi/models/loaders.py _lm_kwargs: Moshi 7B, 2024-09
MOSHI_7B = {
    "dim": 4096, "text_card": 32000, "existing_text_padding_id": 3, "n_q": 16, "dep_q": 8, "card": 2048,
    "num_heads": 32, "num_layers": 32, "hidden_scale": 4.125, "causal": True, "layer_scale": None,
    "context": 3000, "max_period": 10000, "gating": "silu", "norm": "rms_norm_f32",
    "positional_embedding": "rope", "depformer_dim": 1024, "depformer_dim_feedforward": 4224,
    "depformer_num_heads": 16, "depformer_num_layers": 6, "depformer_causal": True,
    "depformer_layer_scale": None, "depformer_multi_linear": True, "depformer_context": 8,
    "depformer_max_period": 10000, "depformer_gating": "silu", "depformer_pos_emb": "none",
    "depformer_weights_per_step": True,
    "delays": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
}


def gating_hidden(dim, dim_feedforward):
    """Hidden size of moshi's ActivationGating."""
    return (21 * dim) // 8 if dim_feedforward == 4 * dim else (2 * dim_feedforward) // 3


def check_config(cfg):
    """Refuse what vwedjat's moshi-s2s-streaming does not implement."""
    dep_q = cfg["dep_q"]
    expected = {
        "n_q": 2 * dep_q, "card": 2048, "causal": True, "layer_scale": None, "positional_embedding": "rope",
        "max_period": 10000, "gating": "silu", "depformer_gating": "silu", "depformer_pos_emb": "none",
        "depformer_layer_scale": None, "depformer_weights_per_step": True, "depformer_multi_linear": True,
        "delays": [0] + ([0] + [1] * (dep_q - 1)) * 2,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"config {key} = {cfg.get(key)!r}, vwedjat supports {value!r}")
    if not str(cfg.get("norm", "")).startswith("rms_norm"):
        raise ValueError(f"config norm = {cfg.get('norm')!r}, vwedjat supports rms_norm")


def hparams(cfg):
    return {
        "dim": cfg["dim"], "text_card": cfg["text_card"], "card": cfg["card"], "n_q": cfg["n_q"],
        "dep_q": cfg["dep_q"], "num_layers": cfg["num_layers"], "num_heads": cfg["num_heads"],
        "context": cfg["context"], "ffn_dim": gating_hidden(cfg["dim"], int(cfg["hidden_scale"] * cfg["dim"])),
        "depformer_dim": cfg["depformer_dim"], "depformer_num_layers": cfg["depformer_num_layers"],
        "depformer_num_heads": cfg["depformer_num_heads"],
        "depformer_ffn_dim": gating_hidden(cfg["depformer_dim"], cfg["depformer_dim_feedforward"]),
        "acoustic_delay": 1,
    }


@contextmanager
def open_weights(path):
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            yield set(checkpoint.keys()), checkpoint.get_tensor
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("fsdp_best_state", "state_dict", "model"):
            if key in state:
                state = state[key]["model"] if key == "fsdp_best_state" else state[key]
                break
        yield set(state), state.__getitem__


def lm_tensors(keys, get, cfg, hp):
    """LM tensors by their GGUF names, including legacy packed attention."""
    used = set()

    def read(name, shape):
        if name not in keys:
            raise ValueError(f"missing Moshi weight {name}")
        used.add(name)
        value = get(name)
        if not value.is_floating_point() or tuple(value.shape) != shape:
            raise ValueError(f"{name}: expected floating-point {shape}, got {value.dtype} {tuple(value.shape)}")
        return value.detach()

    def layer(src, dst, dim, hidden, step=None):
        index = 0 if step is None else step
        count = 1 if step is None else cfg["dep_q"]
        for proj, rows, target in [("in", 3 * dim, "in_proj_weight"), ("out", dim, "out_proj.weight")]:
            prefix = src + "self_attn."
            name = f"{prefix}{proj}_projs.{index}.weight"
            if name in keys:
                weight = read(name, (rows, dim))
            else:
                name = prefix + target
                if proj == "in" and name not in keys:
                    name = prefix + "in_proj.weight"
                weight = read(name, (count * rows, dim)).narrow(0, index * rows, rows)
            yield dst + "self_attn." + target, weight
        for norm in ("norm1.alpha", "norm2.alpha"):
            yield dst + norm, read(src + norm, (1, 1, dim))
        gate = src + ("gating." if step is None else f"gating.{step}.")
        for name, shape in [("linear_in.weight", (2 * hidden, dim)), ("linear_out.weight", (dim, hidden))]:
            yield dst + "gating." + name, read(gate + name, shape)

    dim, depth = cfg["dim"], cfg["depformer_dim"]
    text, audio = cfg["text_card"], cfg["card"]
    yield "text_emb.weight", read("text_emb.weight", (text + 1, dim))
    yield "text_linear.weight", read("text_linear.weight", (text, dim))
    yield "out_norm.alpha", read("out_norm.alpha", (1, 1, dim))
    for i in range(cfg["n_q"]):
        yield f"emb.{i}.weight", read(f"emb.{i}.weight", (audio + 1, dim))
    for i in range(cfg["num_layers"]):
        prefix = f"transformer.layers.{i}."
        yield from layer(prefix, prefix, dim, hp["ffn_dim"])
    for i in range(cfg["dep_q"]):
        prefix = f"depformer.{i}."
        yield prefix + "linear_in.weight", read(f"depformer_in.{i}.weight", (depth, dim))
        yield prefix + "linear_out.weight", read(f"linears.{i}.weight", (audio, depth))
        emb = "depformer_text_emb.weight" if i == 0 else f"depformer_emb.{i - 1}.weight"
        yield prefix + "emb.weight", read(emb, ((text if i == 0 else audio) + 1, depth))
        for j in range(cfg["depformer_num_layers"]):
            yield from layer(f"depformer.layers.{j}.", prefix + f"transformer.layers.{j}.", depth, hp["depformer_ffn_dim"], i)
    if keys - used:
        raise ValueError(f"unsupported Moshi tensors: {sorted(keys - used)[:5]}")


@torch.no_grad()
def mimi_tensors(checkpoint):
    """Mimi tensors by their GGUF names (without "mimi."), F32."""
    from moshi.models.loaders import get_mimi

    model = get_mimi(checkpoint, device="cpu", num_codebooks=8)
    for name, value in model.state_dict().items():
        if ".vq.layers." in name:
            continue  # the codebooks follow below, normalized
        name = name.replace("_transformer.transformer.layers.", ".tr.")
        name = name.replace("self_attn.in_projs.0.weight", "qkv")
        name = name.replace("self_attn.out_projs.0.weight", "out")
        name = name.replace("quantizer.rvq_", "")
        name = name.replace("convtr.convtr.convtr.", "").replace("conv.conv.conv.", "")
        name = name.replace("convtr.convtr.", "").replace("conv.conv.", "")
        if value.ndim == 3:
            # vwedjat's activations are [channels, time]: channels contiguous within a sample
            if name == "upsample.weight":
                value = value[:, 0, :].T
            elif name in {f"decoder.model.{i}.weight" for i in (2, 5, 8, 11)}:
                value = value.permute(2, 1, 0).flatten(0, 1)  # [in, out, kernel] -> [kernel * out, in]
            else:
                value = value.transpose(1, 2).flatten(1)      # [out, in, kernel] -> [out, kernel * in]
        yield name, value.float().contiguous()

    # The EMA codebooks, as inference uses them, with the squared norm of each code.
    quantizer = model.quantizer
    books = [quantizer.rvq_first.vq.layers[0], *quantizer.rvq_rest.vq.layers[:7]]
    for i, layer in enumerate(books):
        table = layer._codebook.embedding.float()
        yield f"book.{i}", table.contiguous()
        yield f"norm.{i}", table.square().sum(dim=1).contiguous()


def pieces(path, text_card):
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=str(path))
    out = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    if len(out) != text_card:
        raise ValueError(f"{path}: {len(out)} pieces, the LM has text_card {text_card}")
    return out


def convert(lm, mimi, tokenizer, out, precision, cfg):
    if out.suffix != ".gguf":
        raise ValueError("expected a .gguf output")
    if out.exists():
        raise FileExistsError(out)
    check_config(cfg)
    hp = hparams(cfg)
    mimi_data = [("mimi." + name, value.numpy()) for name, value in mimi_tensors(mimi)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open_weights(lm) as (keys, get), TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "model.gguf"
        writer = gguf.GGUFWriter(path, "moshi")
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        for key, value in hp.items():
            writer.add_uint32("moshi." + key, value)
        writer.add_uint32("mimi.version", 1)
        writer.add_array("tokenizer.ggml.tokens", pieces(tokenizer, cfg["text_card"]))

        # Declare every shape first, then revisit the checkpoint one tensor at a time.
        types = {}
        for name, weight in lm_tensors(keys, get, cfg, hp):
            dtype = QType.F32 if weight.ndim != 2 else QType[precision.upper()]
            block, size = gguf.GGML_QUANT_SIZES[dtype]
            if weight.shape[-1] % block:
                raise ValueError(f"{name}: width {weight.shape[-1]} is not a multiple of {block} for {dtype.name}")
            types[name] = dtype
            writer.add_tensor_info(name, weight.shape, np.dtype("float32"), math.prod(weight.shape) // block * size,
                                   raw_dtype=dtype)
        for name, value in mimi_data:
            writer.add_tensor_info(name, value.shape, np.dtype("float32"), value.nbytes, raw_dtype=QType.F32)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for name, weight in lm_tensors(keys, get, cfg, hp):
                writer.write_tensor_data(gguf.quantize(weight.float().contiguous().numpy(), types[name]))
            for _, value in mimi_data:
                writer.write_tensor_data(value)
        finally:
            writer.close()
        path.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lm", type=Path, required=True, help="model.safetensors, or a PyTorch state dict")
    parser.add_argument("--mimi", type=Path, required=True, help="the Mimi checkpoint (.safetensors)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the SentencePiece model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=["q8_0", "f16", "f32"], default="q8_0")
    parser.add_argument("--config", type=Path, help="moshi LM config (JSON); default: Moshi 7B")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) if args.config else MOSHI_7B
    convert(args.lm, args.mimi, args.tokenizer, args.out, args.precision, cfg)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
