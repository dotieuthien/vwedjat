# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""ASR test sets from Hugging Face, pinned to a revision, as mono WAV in memory."""

from __future__ import annotations

import hashlib
import io
import json
import random
import sys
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


def concat(parts: list[Sample]) -> Sample:
    """Utterances one after the other as one sample: their audio back to back, their
    transcripts joined."""
    if len(parts) == 1:
        return parts[0]
    rate = parts[0].rate
    if any(p.rate != rate for p in parts):
        raise ValueError(f"cannot join samples of {sorted({p.rate for p in parts})} Hz")
    audio = np.concatenate([sf.read(io.BytesIO(p.wav), dtype="int16")[0] for p in parts])
    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return Sample("+".join(p.id for p in parts), " ".join(p.text for p in parts), out.getvalue(), len(audio) / rate, rate)


@dataclass
class Stream:
    """Whole utterances back to back, as one live speaker sends them: their audio decoded one
    utterance at a time while it is sent (a long stream is never in memory), their
    transcripts joined."""
    id: str
    parts: list[Sample]
    rate: int

    @property
    def seconds(self) -> float:
        return sum(p.seconds for p in self.parts)

    @property
    def text(self) -> str:
        return " ".join(p.text for p in self.parts)

    def chunks(self, n_bytes: int):
        """The PCM16 of the parts as one signal, in packets of n_bytes (the last one shorter)."""
        rest = b""
        for p in self.parts:
            pcm = rest + p.pcm16()
            end = len(pcm) - len(pcm) % n_bytes
            for i in range(0, end, n_bytes):
                yield pcm[i:i + n_bytes]
            rest = pcm[end:]
        if rest:
            yield rest


def stream_id(parts: list[Sample]) -> str:
    """The first utterance, their number, and a digest of all of them in order (id, seconds,
    rate): within one revision of a dataset, the same id is the same audio. SHA-256, not
    hash(): the same in every process. The audio itself is not read."""
    text = json.dumps([[p.id, round(p.seconds, 6), p.rate] for p in parts])
    return f"{parts[0].id}~{len(parts)}~{hashlib.sha256(text.encode()).hexdigest()[:16]}"


GOLDEN = (5 ** 0.5 - 1) / 2


def streams(samples: list[Sample], n: int, seconds: float, ramp_s: float = 0.0, seed: int = 0) -> list[Stream]:
    """n streams of at least `seconds` of audio each, made of whole utterances: the set
    shuffled with `seed` into a ring, stream i starting at utterance frac(i x golden ratio)
    of it and taking the utterances that follow (round the ring again if it is shorter
    than a stream). The starts of any first n streams spread evenly over the ring, and a
    stream does not depend on n: stream i is the same audio at every level, so a
    baseline of it holds for all of them. Streams start up to ramp_s apart, so two of them
    could meet on the same utterance unless the ring leaves two longest utterances and the
    ramp between their starts: short of that, warns."""
    if not samples:
        raise SystemExit("no samples to make streams of")
    rates = {s.rate for s in samples}
    if len(rates) > 1:
        raise SystemExit(f"cannot join samples of {sorted(rates)} Hz into a stream")
    if n > len(samples):
        raise SystemExit(f"{n} streams need {n} utterances to start at, the set has {len(samples)}: lower the "
                         "concurrency or use a larger set")
    ring = list(samples)
    random.Random(f"{seed}-streams").shuffle(ring)
    m = len(ring)
    starts, taken = [], set()
    for i in range(n):  # each start depends on the streams before it only
        k = int((i * GOLDEN) % 1.0 * m)
        while k in taken:
            k = (k + 1) % m
        taken.add(k)
        starts.append(k)
    at = np.concatenate([[0.0], np.cumsum([s.seconds for s in ring])])
    total, longest = at[-1], max(s.seconds for s in ring)
    pos = np.sort(at[starts])
    closest = float(np.min(np.diff(np.concatenate([pos, [pos[0] + total]])))) if n > 1 else total
    if closest < 2 * longest + ramp_s:
        print(f"warning: {n} streams over {total:.0f} s of audio start as close as {closest:.1f} s apart, under "
              f"{2 * longest + ramp_s:.1f} s (two longest utterances and the ramp): two streams may send the same "
              "utterance at the same moment", file=sys.stderr, flush=True)
    out = []
    for start in starts:
        parts, got, k = [], 0.0, start
        while got < seconds:
            parts.append(ring[k % m])
            got += parts[-1].seconds
            k += 1
        out.append(Stream(stream_id(parts), parts, ring[0].rate))
    return out


def uniform(samples: list[Sample], target_s: float, count: int, tol: float = 0.25, seed: int = 0) -> list[Sample]:
    """`count` samples of target_s +- tol seconds, made of whole utterances: those already that
    long first, then utterances joined end to end, the least used first. The same samples,
    seed and count give the same set, and a smaller count gives its first ones."""
    rng = random.Random(f"{seed}-{target_s:g}")
    fits = lambda x: abs(x - target_s) <= tol  # noqa: E731
    out = [s for s in samples if fits(s.seconds)]
    rng.shuffle(out)
    out = out[:count]
    shorter = [s for s in samples if s.seconds < target_s - tol]
    shortest = min((s.seconds for s in shorter), default=0.0)
    uses, seen = {s.id: 0 for s in shorter}, {s.id for s in out}
    for _ in range(50 * count):
        if len(out) >= count:
            break
        parts, total = [], 0.0
        for s in sorted(shorter, key=lambda s: (uses[s.id], rng.random())):
            rest = target_s - total - s.seconds
            # take it if it ends the sample, or leaves room for another utterance
            if rest >= -tol and (rest <= tol or rest >= shortest - tol):
                parts.append(s)
                total += s.seconds
                if fits(total):
                    break
        if not fits(total) or "+".join(p.id for p in parts) in seen:
            continue
        joined = concat(parts)
        for p in parts:
            uses[p.id] += 1
        seen.add(joined.id)
        out.append(joined)
    if len(out) < count:
        raise SystemExit(f"{len(out)} samples of {target_s:g} +- {tol:g} s from {len(samples)} utterances, {count} asked")
    return out
