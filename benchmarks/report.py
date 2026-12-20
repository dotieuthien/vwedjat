# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""One level's numbers from its requests, and the table of a sweep."""

from __future__ import annotations

import numpy as np

from benchmarks import wer

BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, float("inf"))]  # seconds of audio


def q(xs, p):
    """Percentile with linear interpolation (numpy's default); None when empty."""
    return float(np.percentile(xs, p)) if len(xs) else None


def throughput(mode: str, rows: list[dict]) -> tuple[float, float]:
    """(seconds of audio, requests) done per second of the level's measured time."""
    ok = [r for r in rows if r["ok"]]
    if mode in ("closed", "realtime", "s2s"):  # each repeat is one pass over the set: its wall clock
        reps = sorted({r["repeat"] for r in rows})
        per = [(sum(r["seconds"] for r in ok if r["repeat"] == k), sum(1 for r in ok if r["repeat"] == k),
                next(r["wall_s"] for r in rows if r["repeat"] == k)) for k in reps]
        return (float(np.mean([a / w for a, _, w in per])), float(np.mean([n / w for _, n, w in per])))
    if mode == "burst":  # the rounds, without the gaps between them
        spans = {}
        for r in rows:
            lo, hi = spans.get(r["round"], (np.inf, -np.inf))
            spans[r["round"]] = (min(lo, r["t_send"]), max(hi, r["t_done"]))
        busy = sum(hi - lo for lo, hi in spans.values())
        return (sum(r["seconds"] for r in ok) / busy, len(ok) / busy) if busy else (0.0, 0.0)
    lo, hi = rows[0]["window"] if rows else (0, 0)  # sustain: replies in the measured window
    done = [r for r in ok if lo <= r["t_done"] <= hi]
    return (sum(r["seconds"] for r in done) / (hi - lo), len(done) / (hi - lo)) if hi > lo else (0.0, 0.0)


def score_rows(rows: list[dict], refs: dict[str, str] | None, alone: dict[str, str] | None) -> None:
    """Per request: WER fields against the transcript (none without refs: s2s, whose text is
    the assistant's), and whether the text equals the one the server gave for the same
    sample alone."""
    for r in rows:
        if not r["ok"]:
            continue
        e = wer.score(refs[r["id"]], r["text"]) if refs is not None else None
        if e is not None:
            r.update(substitutions=e.substitutions, deletions=e.deletions, insertions=e.insertions, hits=e.hits,
                     wer=e.wer)
        if alone is not None and r["id"] in alone:
            r["match"] = r["text"] == alone[r["id"]]


def summarize(mode: str, concurrency: int, rows: list[dict], *, sla_s: float, max_reject: float) -> dict:
    metric = "delay_s" if mode == "sustain" else "latency_s"
    counted = [r for r in rows if not r.get("warm")]
    ok = [r for r in counted if r["ok"]]
    xs = [r[metric] for r in ok]
    rtfs = [r["rtf"] for r in ok]
    audio_per_s, req_per_s = throughput(mode, rows)
    edits = [wer.Edits(r["substitutions"], r["deletions"], r["insertions"], r["hits"]) for r in ok if "hits" in r]
    matches = [r["match"] for r in ok if "match" in r]
    level = dict(
        mode=mode, concurrency=concurrency, metric=metric,
        requests=len(counted), ok=len(ok), rejected=sum(1 for r in counted if r["rejected"]),
        failed=sum(1 for r in counted if not r["ok"] and not r["rejected"]),
        errors=sorted({r["error"] for r in counted if not r["ok"]})[:3],
        mean_s=float(np.mean(xs)) if xs else None, p50_s=q(xs, 50), p90_s=q(xs, 90), p95_s=q(xs, 95),
        p99_s=q(xs, 99), max_s=max(xs, default=None),
        rtf_mean=float(np.mean(rtfs)) if rtfs else None, rtf_p90=q(rtfs, 90), rtf_p95=q(rtfs, 95),
        rtfx=audio_per_s, requests_per_s=req_per_s,
        offered_rtfx=float(concurrency) if mode == "sustain" else None,  # N users talking = N s of audio per s
        match=float(np.mean(matches)) if matches else None,
        **wer.corpus(edits),
        by_length={f"{lo}-{hi}": dict(n=len(ys), p50_s=q(ys, 50), p90_s=q(ys, 90))
                   for lo, hi in BINS for ys in [[r[metric] for r in ok if lo <= r["seconds"] < hi]] if ys},
    )
    # streaming: the first text (send -> first delta; realtime: audio start -> first partial)
    # and the gaps between partials; realtime: protocol violations
    first = [r.get("text_ttft_s", r.get("first_text_s")) for r in ok]
    first = [x for x in first if x is not None]
    gaps = [g for r in ok for g in r.get("inter_chunk_s", [])]
    if first or gaps:
        level.update(first_text_p50_s=q(first, 50), first_text_p90_s=q(first, 90),
                     inter_chunk_p50_s=q(gaps, 50), inter_chunk_p95_s=q(gaps, 95))
    if mode == "s2s":  # the assistant's text has no reference; frame latency over the whole level
        frames = [x for r in ok for x in r.get("frame_latency_s", [])]
        audio = [r["first_audio_s"] for r in ok if r.get("first_audio_s") is not None]
        level.update(wer=None, wer_below_50=None, n_above_50=None, scored=0,
                     frame_latency_p50_s=q(frames, 50), frame_latency_p90_s=q(frames, 90),
                     frame_latency_p99_s=q(frames, 99), first_audio_p90_s=q(audio, 90))
    if mode in ("realtime", "s2s"):
        level["violations"] = sum(len(r.get("violations", [])) for r in counted)
    level["reject_rate"] = level["rejected"] / max(1, level["requests"])
    level["passed"] = (level["failed"] == 0 and level["reject_rate"] <= max_reject and not level.get("violations")
                       and level["p90_s"] is not None and level["p90_s"] <= sla_s)
    return level


def uploads(in_flight: int, rows: list[dict], window: tuple[float, float]) -> dict:
    """The files sent next to a level's live sessions: those answered while the sessions ran."""
    lo, hi = window
    done = [r for r in rows if lo <= r["t_done"] <= hi]
    ok = [r for r in done if r["ok"]]
    return dict(in_flight=in_flight, ok=len(ok), failed=len(done) - len(ok),
                rtfx=sum(r["seconds"] for r in ok) / (hi - lo) if hi > lo else 0.0)


def _f(x, fmt):
    return "-" if x is None else format(x, fmt)


def table(levels: list[dict]) -> str:
    head = ("| conc | ok/requests | failed | rejected | p50 (s) | p90 (s) | p95 (s) | p99 (s) | first output p90 (s) "
            "| RTF p90 | RTFx | req/s | WER | match | batch | pass |")
    lines = [head, "|" + "---:|" * (head.count("|") - 1)]
    for lv in levels:
        st = (lv.get("server") or {}).get("stages") or {}
        batch = ", ".join(f"{k} {v['batch_size_mean']:.1f}" for k, v in st.items() if "batch_size_mean" in v) or "-"
        lines.append(
            f"| {lv['concurrency']} | {lv['ok']}/{lv['requests']} | {lv['failed']} | {lv['rejected']} "
            f"| {_f(lv['p50_s'], '.3f')} | {_f(lv['p90_s'], '.3f')} | {_f(lv['p95_s'], '.3f')} "
            f"| {_f(lv['p99_s'], '.3f')} | {_f(lv.get('first_text_p90_s', lv.get('first_audio_p90_s')), '.3f')} "
            f"| {_f(lv['rtf_p90'], '.4f')} | {lv['rtfx']:.1f} | {lv['requests_per_s']:.2f} "
            f"| {_f(lv['wer'], '.2%')} | {_f(lv['match'], '.1%')} | {batch} | {'yes' if lv['passed'] else 'no'} |")
    return "\n".join(lines)


def _rows(head: str, lines: list[str]) -> str:
    return "\n".join([head, "|" + "---:|" * (head.count("|") - 1)] + lines)


def suite_tables(levels: list[dict], alone: dict | None) -> str:
    """The three tables of --mode suite: whole files, live sessions, live sessions next to uploads."""
    files = [lv for lv in levels if lv["table"] == "files"]
    if alone and files:
        files = [dict(alone, concurrency=1, requests=alone["ok"] + alone["failed"], match=None)] + files
    out = []
    if files:
        out += ["Whole files:", "", _rows(
            "| in flight | RTFx | latency p50 (s) | p99 (s) | WER | match | ok/requests |",
            [f"| {lv['concurrency']} | {lv['rtfx']:.1f} | {_f(lv['p50_s'], '.3f')} | {_f(lv['p99_s'], '.3f')} "
             f"| {lv['wer']:.2%} | {_f(lv['match'], '.1%')} | {lv['ok']}/{lv['requests']} |" for lv in files]), ""]

    def live(lv):
        return (f"| {_f(lv.get('first_text_p50_s'), '.3f')} | {_f(lv.get('first_text_p90_s'), '.3f')} "
                f"| {_f(lv['p50_s'], '.3f')} | {_f(lv['p90_s'], '.3f')} | {_f(lv['p99_s'], '.3f')} "
                f"| {lv['wer']:.2%} | {lv['ok']}/{lv['requests']} |")

    cols = "first text p50 (s) | p90 (s) | final text p50 (s) | p90 (s) | p99 (s) | WER | ok/requests |"
    lives = [lv for lv in levels if lv["table"] == "live"]
    if lives:
        out += ["Live sessions at the pace of speech (first text: from the start of a session; final text: from "
                "the end of its audio):", "", _rows("| sessions | " + cols, [f"| {lv['concurrency']} " + live(lv) for lv in lives]), ""]
    mixed = [lv for lv in levels if lv["table"] == "mixed"]
    if mixed:
        out += [f"{mixed[0]['concurrency']} live sessions next to whole files in flight (first text later: "
                "than the same recording without files, median):", "",
                _rows("| files in flight | files RTFx | first text later (s) | " + cols,
                      [f"| {lv['uploads']['in_flight']} | {_f(lv['uploads']['rtfx'] if lv['uploads']['in_flight'] else None, '.1f')} "
                       f"| {_f(lv.get('first_text_later_p50_s'), '+.3f')} " + live(lv) for lv in mixed]), ""]
    return "\n".join(out[:-1])
