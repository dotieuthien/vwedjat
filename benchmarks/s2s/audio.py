# SPDX-License-Identifier: Apache-2.0
"""Prepare the caller audio before the measurement clock starts."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from benchmarks import datasets


@dataclass(frozen=True)
class Profile:
    input_rate: int = 24000
    output_rate: int = 24000
    frame_ms: int = 80
    initial_units: int = 1
    offline_offset_ms: int = 160

    @property
    def frame(self):
        return self.frame_ms / 1000

    def __post_init__(self):
        for rate in (self.input_rate, self.output_rate):
            if rate <= 0 or self.frame_ms <= 0 or rate * self.frame_ms % 1000:
                raise ValueError(f"{self.frame_ms} ms must be whole samples at {rate} Hz")
        if min(self.initial_units, self.offline_offset_ms) < 0:
            raise ValueError("initial units and offline offset must be nonnegative")


def wav64(pcm, rate):
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm, dtype="<i2"), rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def wav_info(encoded):
    raw = base64.b64decode(encoded, validate=True)
    info = sf.info(io.BytesIO(raw))
    if info.format != "WAV" or info.channels != 1 or not info.frames:
        raise ValueError("expected a nonempty mono WAV")
    return info.frames, info.samplerate


def source(a, rate):
    if a.scenario == "silence":
        return np.zeros(rate, dtype="<i2")
    if a.scenario == "tone":
        return (5000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype("<i2")
    files = (
        [a.wav]
        if a.wav
        else [io.BytesIO(s.wav) for s in datasets.load(a.dataset, max_samples=a.max_samples, seed=a.seed)]
    )
    parts = []
    for f in files:
        x, hz = sf.read(f, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if hz != rate:
            from scipy.signal import resample_poly

            g = math.gcd(rate, hz)
            x = resample_poly(x, rate // g, hz // g)
        parts.append(np.clip(x * 32768, -32768, 32767).astype("<i2"))
    pcm = np.concatenate(parts)
    if not len(pcm):
        raise ValueError("empty input audio")
    if a.scenario == "mixed":
        pcm = np.resize(pcm, max(len(pcm), rate * 2))
        for i in range(rate, len(pcm), 2 * rate):
            pcm[i : i + rate] = 0
    return pcm


def recording(pcm, rate, seconds, seed, index):
    count = round(rate * seconds)
    offset = np.random.default_rng([seed, index]).integers(len(pcm))
    # Only materialize one call, even for a large speech corpus.
    first = pcm[offset : offset + count].tobytes()
    left = count - len(first) // 2
    return first + (np.resize(pcm[:left], left).tobytes() if left else b"")
