# SPDX-License-Identifier: Apache-2.0
# Modified for vwedjat.
"""Native duplex timing over a complete session, including startup and drain."""

from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate
from math import isfinite

import numpy as np


def reply_metrics(chunks, reserve, rate):
    """Each chunk carries its arrival time, sample count and count of leading zeros."""
    first = chunks[0][0]
    playback = first + reserve
    heard = first
    audible = None
    unbuffered = first
    underrun = buffer = 0.0
    for arrival, samples, zeros in chunks:
        duration = samples / rate
        underrun += max(0.0, arrival - playback)
        playback = max(playback, arrival) + duration
        buffer = max(buffer, arrival - unbuffered)
        # Audible latency has no artificial playback reserve.
        if audible is None:
            heard = max(heard, arrival)
            if zeros < samples:
                audible = heard + zeros / rate
            heard += duration
        unbuffered += duration
    streamed = sum(samples / rate for _, samples, _ in chunks[:-1])
    return audible, {
        "audio_s": sum(samples / rate for _, samples, _ in chunks),
        "underrun_s": underrun,
        "startup_buffer_needed_s": buffer,
        "real_time_factor": (chunks[-1][0] - first) / streamed if streamed else None,
    }


def score(events, state, profile, expected, reserve):
    """Resolve media positions against actual sends, including split and grouped packets."""
    ends = list(accumulate(round(t * profile.input_rate) for t in state["_audio"]))
    frame = profile.frame_ms

    def ready(media):
        if not media:
            raise ValueError("missing sglang.media_time")
        start, duration = media["t_start_ms"], media["duration_ms"]
        if not isfinite(start + duration) or start < 0 or duration <= 0:
            raise ValueError("invalid media time")
        packet = bisect_left(ends, round((start + duration) * profile.input_rate / 1000))
        sent = state["_sent"][packet]
        if duration < frame:
            sent = max(sent, state["t_end"])
        return sent - state["audio0"]

    lags, openings, first_units, chunks = [], {}, {}, {}
    for kind, at, media, reply, samples, zeros in events:
        if kind == "sglang.unit.done":
            if media and media["duration_ms"] == 0:
                continue
            lags.append(at - ready(media))
        elif kind == "response.created":
            openings[reply] = media
        elif kind == "response.output_audio.delta":
            if not reply:
                raise ValueError("missing response_id")
            first_units.setdefault(reply, media)
            chunks.setdefault(reply, []).append((at, samples, zeros))

    if len(lags) > expected:
        raise ValueError("too many unit receipts")
    replies = []
    for reply, parts in chunks.items():
        unit = first_units[reply]
        origin = ready(unit)
        if not openings.get(reply):
            raise ValueError("missing response.created media time")
        audible, metrics = reply_metrics(parts, reserve, profile.output_rate)
        replies.append(
            {
                "response_id": reply,
                "first_audio_latency_s": None if audible is None else audible - origin,
                "units_before_first_audio": round((unit["t_start_ms"] - openings[reply]["t_start_ms"]) / frame),
                **metrics,
            }
        )
    return {
        "unit_ms": frame,
        "units_expected": expected,
        "units_done": len(lags),
        "units_missed": expected - len(lags) + sum(t > profile.frame for t in lags),
        "unit_lag_s": lags,
        "replies": replies,
    }


def quantiles(values):
    return {
        "count": len(values),
        **{f"p{p}": float(np.percentile(values, p)) if values else None for p in (50, 90, 99)},
        "max": max(values, default=None),
    }


def summarize(rows, reserve):
    if any("planned_units" not in r or (r["ok"] and not r.get("reference")) for r in rows):
        return None
    sessions = [r["reference"] for r in rows if r["ok"]]
    replies = [reply for s in sessions for reply in s["replies"]]
    expected = sum(r["planned_units"] for r in rows)
    missed = sum(r["planned_units"] for r in rows if not r["ok"]) + sum(s["units_missed"] for s in sessions)
    return {
        "units_expected": expected,
        "units_missed": missed,
        "unit_miss_rate": missed / expected if expected else None,
        "unit_lag_s": quantiles([lag for s in sessions for lag in s["unit_lag_s"]]),
        "replies": len(replies),
        "replies_with_audio_after_text": sum(r["units_before_first_audio"] > 0 for r in replies),
        "first_audio_latency_s": quantiles(
            [r["first_audio_latency_s"] for r in replies if r["first_audio_latency_s"] is not None]
        ),
        "startup_buffer_needed_s": quantiles([r["startup_buffer_needed_s"] for r in replies]),
        "playback_reserve_s": reserve,
        "replies_with_underrun": sum(r["underrun_s"] > 0 for r in replies),
        "underrun_s": sum(r["underrun_s"] for r in replies),
        # Native audio follows the caller clock. RTF belongs to individual replies.
        "real_time_factor": None,
    }
