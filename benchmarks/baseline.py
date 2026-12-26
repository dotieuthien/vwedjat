# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""The WER baselines kept across runs: the text a server gave for a stream or sample sent
alone, under an identity of everything that decides that text."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Raise it when what a key or an id stands for changes, or the audio made of the same samples
# does (datasets._to_wav, Stream.chunks): files of another schema are not read.
SCHEMA = 2

# What /v1/models and /model_info may say of the model itself. The rest is left out: some
# servers put the time or a random id in every answer, and slots do not change the text.
MODEL_FIELDS = ("id", "root", "parent", "arch", "task", "revision", "checkpoint", "sha", "quantization", "dtype",
                "details", "sample_rate")


def model_identity(served: str, info: dict | None, details: dict | None, checkpoint: str | None) -> dict:
    """What tells the served model from others. `checkpoint_known`: the user or the server
    named the checkpoint; otherwise two checkpoints served under one name with the same
    description look the same, and a stored text may be the other one's."""
    out: dict = {"id": served}
    for answer in (info, details):
        cards = (answer or {}).get("data") or (answer or {}).get("models") or []  # /v1/models, vwedjat's /model_info
        card = next((m for m in cards if isinstance(m, dict) and m.get("id") == served), {})
        out.update({k: card[k] for k in MODEL_FIELDS if card.get(k) is not None})
    if checkpoint:
        out["checkpoint_id"] = checkpoint
    out["checkpoint_known"] = bool(checkpoint) or any(k in out for k in ("checkpoint", "revision", "sha"))
    return out


def key(model: dict, base_url: str, dataset: dict, language: str, path: dict) -> str:
    """The identity a baseline is stored under. The audio itself is the id of the stream or
    sample below it, within `dataset` (name, repo, revision, split, config); path: how it
    is sent (endpoint, and for realtime protocol, packet length and pace)."""
    return json.dumps(dict(model=model, base_url=base_url.rstrip("/"), dataset=dataset, language=language, path=path),
                      sort_keys=True)


class Cache:
    """{key: {stream or sample id: text}}, in a file when `path` is given. refresh: the
    texts stored under a key are dropped the first time this run asks for it."""

    def __init__(self, path: Path | None, refresh: bool = False):
        self.path, self.refresh, self.seen, self.data = path, refresh, set(), {}
        self.ignored = None  # why the file there was not used
        if path is None or not path.exists():
            return
        try:
            old = json.loads(path.read_text())
        except ValueError as e:
            raise ValueError(f"{path} is not a WER baseline cache: {e}") from None
        if not isinstance(old, dict):
            raise ValueError(f"{path} is not a WER baseline cache")
        if old.get("schema") == SCHEMA and isinstance(old.get("baselines"), dict):
            self.data = old["baselines"]
        elif "schema" in old or all(k.startswith("[") for k in old):  # another schema, or the first, which had none
            self.ignored = f"schema {old.get('schema', 1)}, this version uses {SCHEMA}"
        else:
            raise ValueError(f"{path} is not a WER baseline cache")

    def texts(self, k: str) -> dict[str, str]:
        if self.refresh and k not in self.seen:
            self.data[k] = {}
        self.seen.add(k)
        return self.data.setdefault(k, {})

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(dict(schema=SCHEMA, baselines=self.data), indent=1, ensure_ascii=False))
        os.replace(tmp, self.path)  # an interrupted run leaves the old file whole
