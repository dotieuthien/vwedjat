# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "numpy", "pyyaml", "gguf"]
# ///
"""Convert Fun-CosyVoice3 (FunAudioLLM/Fun-CosyVoice3-0.5B-2512) to a vwedjat checkpoint.

    uv run tools/convert/cosyvoice3_convert.py --src <snapshot folder> --out models/cosyvoice3
    uv run tools/convert/cosyvoice3_convert.py --src <snapshot folder> --out models/cosyvoice3.gguf

<snapshot folder> holds llm.pt, flow.pt, hift.pt, cosyvoice3.yaml and CosyVoice-BlankEN/config.json.
The output is either

    a folder: config.json, model.safetensors, README.md
    a .gguf:  the same hparams (as cosyvoice3.* keys) and tensors in one file

TODO: the tokenizer (Qwen2 BPE plus the special tokens CosyVoice3Tokenizer adds at run
time), with the frontend that reads it.

Both hold the same tensor names; src/models/cosyvoice_3_tts_streaming/ reads both, so the
hparam keys and tensor names written here are the format's contract:

    llm.embed_text.weight     Qwen2 token embedding (text tokens)
    llm.embed_speech.weight   speech tokens + 200 special ones (sos, eos, task_id, fill, ...)
    llm.layers.N.*            Qwen2 decoder layers, transformers' names
    llm.norm.weight           final RMSNorm
    llm.head.weight           hidden -> speech logits (llm_decoder)
    flow.*                    flow.pt (token embedding, pre-lookahead), its DiT estimator as flow.dit.*
    hift.*                    hift.pt with weight norm folded into each weight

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
    # GGUF caps names at 63 bytes; the safetensors folder uses the same names
    long = [k for k in tensors if len(k.encode()) >= 64]
    if long:
        raise SystemExit("tensor names of 64 bytes or more, which GGUF cannot hold:\n  " + "\n  ".join(long))
    return llm, tensors


def cast(t, dtype):
    t = t.detach().float().contiguous()
    # matrices and embeddings in the chosen type; norms, biases and convolution kernels stay F32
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


def write_folder(out, config, tensors, source):
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"---\nlicense: apache-2.0\nbase_model: {source}\n---\n\n"
                f"[{source}](https://huggingface.co/{source}) converted for vwedjat by "
                "tools/convert/cosyvoice3_convert.py.\n")


def write_gguf(out, config, tensors):
    import gguf

    w = gguf.GGUFWriter(out, "cosyvoice3")  # writes general.architecture
    for key, v in flat_keys({k: v for k, v in config.items() if k != "model_type"}):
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
    args = p.parse_args()

    cfg = load_yaml(os.path.join(args.src, "cosyvoice3.yaml"))
    check_dilations(cfg)
    with open(os.path.join(args.src, "CosyVoice-BlankEN", "config.json"), encoding="utf-8") as f:
        qwen = json.load(f)

    llm_state, tensors = collect(args.src)
    config = hparams(cfg, qwen, llm_state)
    config["source"] = {"repo": args.source,
                        **{f: sha256(os.path.join(args.src, f)) for f in ("llm.pt", "flow.pt", "hift.pt")}}
    tensors = {k: cast(v, args.dtype) for k, v in sorted(tensors.items())}

    if args.out.endswith(".gguf"):
        config.pop("source")
        write_gguf(args.out, config, tensors)
    else:
        write_folder(args.out, config, tensors, args.source)
    n = sum(t.numel() for t in tensors.values())
    print(f"{args.out}: {len(tensors)} tensors, {n / 1e6:.1f} M parameters, {args.dtype}")


if __name__ == "__main__":
    main()
