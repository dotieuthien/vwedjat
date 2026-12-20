# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""ASR test sets from Hugging Face, pinned to a revision, as mono WAV in memory."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class DatasetSpec:
    repo: str
    revision: str
    split: str
    config: str | None = None  # a parquet folder of the repo (LibriSpeech, FLEURS)
    language: str = "en"


# Pinned revisions, so that numbers compare across runs and with other projects' benchmarks.
DATASETS = {
    "librispeech-clean": DatasetSpec("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", "test", "clean"),
    "librispeech-other": DatasetSpec("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", "test", "other"),
    # 1000 English turns of 1-16 s, the kind a voice agent sees
    "pipecat-stt": DatasetSpec("pipecat-ai/stt-benchmark-data", "3fe50170d520c951957b86996ef082a6ab87b394", "train"),
}


@dataclass
class Sample:
    id: str
    text: str        # reference transcript
    wav: bytes       # 16-bit PCM WAV, mono, at the source rate
    seconds: float
    rate: int = 16000

    def pcm16(self) -> bytes:
        """The samples of the WAV, little-endian int16."""
        audio, _ = sf.read(io.BytesIO(self.wav), dtype="int16")
        return audio.astype("<i2").tobytes()

    def pcm16_at(self, rate: int) -> bytes:
        """The samples at `rate` (linear interpolation), little-endian int16: a speech-to-speech
        model takes 24 kHz, the sets are 16 kHz."""
        if rate == self.rate:
            return self.pcm16()
        audio, _ = sf.read(io.BytesIO(self.wav), dtype="float32")
        n = int(round(len(audio) * rate / self.rate))
        x = np.interp(np.arange(n) * (self.rate / rate), np.arange(len(audio)), audio)
        return np.round(np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def _to_wav(data: bytes) -> tuple[bytes, float, int]:
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return out.getvalue(), len(audio) / rate, int(rate)


def load(name: str, *, max_samples: int | None = None, min_seconds: float = 0.0,
         max_seconds: float = float("inf"), seed: int | None = None) -> list[Sample]:
    """The samples of a set, in its order (or shuffled with `seed`), within a duration range."""
    if name not in DATASETS:
        raise SystemExit(f"unknown dataset {name!r}; known: {', '.join(DATASETS)}")
    spec = DATASETS[name]
    from datasets import Audio, load_dataset

    if spec.config:  # only the files of this config and split, not the training sets
        ds = load_dataset(spec.repo, revision=spec.revision, split=spec.split, verification_mode="no_checks",
                          data_files={spec.split: f"{spec.config}/{spec.split}/*.parquet"})
    else:
        ds = load_dataset(spec.repo, revision=spec.revision, split=spec.split)
    ds = ds.cast_column("audio", Audio(decode=False))
    id_col = "sample_id" if "sample_id" in ds.column_names else "id"
    text_col = "transcription" if "transcription" in ds.column_names else "text"

    order = np.arange(len(ds))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    samples: list[Sample] = []
    for i in order:
        row = ds[int(i)]
        audio = row["audio"] or {}
        data = audio.get("bytes") or open(audio["path"], "rb").read()
        wav, seconds, rate = _to_wav(data)
        if not (min_seconds <= seconds <= max_seconds):
            continue
        samples.append(Sample(str(row[id_col]), str(row[text_col] or "").strip(), wav, seconds, rate))
        if max_samples is not None and len(samples) >= max_samples:
            break
    if not samples:
        raise SystemExit(f"{name}: no sample of {min_seconds}-{max_seconds} s")
    return samples
