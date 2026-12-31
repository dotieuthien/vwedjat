# SPDX-License-Identifier: Apache-2.0
"""Virtual playback. All timestamps use seconds relative to the call's audio start."""

from __future__ import annotations

import math

import numpy as np

from benchmarks.report import pcts, rising


def stats(xs):
    return {**pcts(xs), "max_s": max(xs, default=None)}


def playback(events, profile, buffer_s, start, end, windows):
    """Events are (arrival, PCM sample count). Never spend audio that arrived after end."""
    frame = profile.frame
    rate = profile.output_rate
    offset = profile.initial_units * frame
    times = np.array([t for t, _ in events if t <= end])
    counts = np.array([n for t, n in events if t <= end], dtype=np.int64)
    cumulative = counts.cumsum()
    # Start playout once, then resume immediately on new data after each stall.
    origin = cursor = None
    stalls, occupancy = [], []
    for t, count, total in zip(times, counts, cumulative):
        if origin is None:
            if total < round(buffer_s * rate):
                continue
            origin = t
            cursor = t + total / rate
        else:
            if t > max(start, cursor) + 1e-9:
                stalls.append(t - max(start, cursor))
            cursor = max(t, cursor) + count / rate
        if t >= start:
            occupancy.append(cursor - t)
    if cursor is not None and end > max(start, cursor) + 1e-9:
        stalls.append(end - max(start, cursor))

    # Fixed deadlines do not slip after a late packet. Count missing frames as late.
    misses = due = 0
    if origin is not None:
        first = max(0, math.ceil((start - origin) / frame - 1e-8))
        stop = max(first, math.ceil((end - origin) / frame - 1e-8))
        indices = np.arange(first, stop)
        available = np.searchsorted(times, origin + indices * frame + 1e-9, side="right")
        misses = int(np.sum(np.r_[0, cumulative][available] < (indices + 1) * round(rate * frame)))
        due = len(indices)

    def received(at):
        return np.r_[0, cumulative][np.searchsorted(times, at, side="right")] / rate

    # Sample the backlog on a regular clock, including periods with no output.
    ticks = np.arange(start + frame, end - 1e-9, frame)
    ticks = np.r_[ticks, end]
    lag = np.maximum(0, ticks - offset - received(ticks))
    means = [float(x.mean()) for x in np.array_split(lag, windows)] if len(lag) >= windows else []
    growth = rising(means, min_growth=frame, rel_growth=0) if means else None
    dt = end - start
    measured = times > start + 1e-9
    gaps = np.diff(times)[measured[1:]]
    jitter = np.abs(gaps - counts[:-1][measured[1:]] / rate)
    output = float(counts[measured].sum() / rate)
    expected = max(0, end - max(start, offset))
    active = max(0, end - max(start, origin)) if origin is not None else 0
    return {
        "ttfa_s": float(times[0]) if len(times) else None,
        "playback_start_s": origin,
        "output_s": output,
        "output_fps": output / frame / dt,
        "fulfillment": min(1.0, output / expected) if expected else 0.0,
        "interval": stats(gaps),
        "jitter": stats(jitter),
        "buffer": stats(occupancy),
        "longest_stall_s": max(stalls, default=0.0),
        "underruns": len(stalls),
        "underrun_s": sum(stalls),
        "underrun_ratio": sum(stalls) / active if active else None,
        "deadlines": due,
        "misses": misses,
        "miss_rate": misses / due if due else None,
        "lag": stats(lag),
        "lag_windows_s": means,
        "lag_growth": growth,
        "accumulated_lag_s": float(lag[-1] - max(0.0, start - offset - received(start))),
    }


def violations(m, a):
    issues = []
    if not m["deadlines"]:
        issues.append("no playback")
    elif m["miss_rate"] >= a.max_miss:
        issues.append("deadline miss")
    if m["underrun_ratio"] is not None and m["underrun_ratio"] >= a.max_underrun:
        issues.append("underrun")
    if m["fulfillment"] < a.min_fulfillment:
        issues.append("output deficit")
    if m["lag_growth"]:
        issues.append("growing lag")
    return issues
