# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""One level's numbers from its requests, and the table of a sweep."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from benchmarks import wer

BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, float("inf"))]  # seconds of audio
PCTS = (50, 90, 95, 99)  # every latency is reported at these
GATE_PCT = 95            # and passes or fails at this one
MAX_LATE_SHARE = 0.01    # realtime: past this share of packets sent late, the client is the bottleneck
TREND_WINDOWS = 6        # windows of the measured time a backlog trend is read over
MIN_FULFILLMENT = 0.99   # continuous realtime: at least this share of the audio asked for must go out
MAX_WER_DELTA = 0.01     # WER may rise at most this much (absolute) over the same audio alone
WER_SAMPLE = 16          # streams or samples per level whose WER is compared with the same audio alone
LATE_S = 0.05            # a packet whose client or server part of its lag passes this is late or blocked

# progress the server reports, by source: "events" (audio_end_ms in its events), "metrics"
# (Prometheus counters and gauges); "final-only" without either
MIN_PROGRESS_COVERAGE = 0.99  # share of the streams whose progress the server must report to verify
MIN_METRICS_COVERAGE = 0.95   # share of the measured time between the first and the last scrape of /metrics in it
FINAL_ONLY = ("only the final text of each stream shows that the server got through its audio: the backlog "
              "during the measured time was not observed")

# A level's status. INVALID: the client could not keep its own pace, so the level says
# nothing about the server; it neither passes nor fails.
PASS, FAIL, INVALID = "PASS", "FAIL", "INVALID"

# the SLAs, by name, and what each one bounds
SLAS = {"first_text": "first text", "final": "final text", "latency": "latency", "delay": "delay",
        "lag": "processing lag"}


def capacity_of(measured: dict) -> tuple:
    """(capacity, first fail, client limit) of a sweep's levels {level: summary}: the largest
    level that passes with every level below it, the first level above it that failed, and
    the first INVALID level above it, from which the client could not keep up. INVALID
    levels neither pass nor fail: they are left out of the first two."""
    lo = hi = None
    for n in sorted(measured):
        status = measured[n]["status"]
        if status == PASS:
            lo = n
        elif status == FAIL:
            hi = n
            break
    limit = next((n for n in sorted(measured) if measured[n]["status"] == INVALID and (lo is None or n > lo)), None)
    return lo, hi, limit


def next_refine(lo, hi, resolution: float):
    """The level halfway between a passing `lo` and a failing `hi`, or None once they are
    close enough: within `resolution` x lo, and one user apart at least."""
    if lo is None or hi is None or math.isinf(hi):
        return None
    whole = isinstance(lo, int) and isinstance(hi, int)
    if hi - lo <= max(1 if whole else 0, resolution * lo):
        return None
    m = (lo + hi) // 2 if whole else round((lo + hi) / 2, 3)
    return m if lo < m < hi else None


def gates(mode: str) -> list[tuple[str, str]]:
    """(SLA, level key) of the P95s a level of `mode` keeps within their SLA."""
    if mode == "realtime":
        return [("first_text", "first_text_p95_s"), ("final", "p95_s")]
    return [("delay" if mode == "sustain" else "latency", "p95_s")]


def q(xs, p):
    """Percentile with linear interpolation (numpy's default); None when empty."""
    return float(np.percentile(xs, p)) if len(xs) else None


def pcts(xs, name: str = "") -> dict:
    """{<name>_p50_s: ..., ..., <name>_p99_s: ...}; the level's own metric has no name."""
    return {f"{name + '_' if name else ''}p{p}_s": q(xs, p) for p in PCTS}


def throughput(mode: str, rows: list[dict]) -> tuple[float, float]:
    """(seconds of audio, requests) done per second of the level's measured time."""
    ok = [r for r in rows if r["ok"]]
    if rows and "window" in rows[0]:  # sustain, realtime: replies in the measured window
        lo, hi = rows[0]["window"]
        done = [r for r in ok if lo <= r["t_done"] <= hi]
        return (sum(r["seconds"] for r in done) / (hi - lo), len(done) / (hi - lo)) if hi > lo else (0.0, 0.0)
    if mode in ("closed", "realtime"):  # each repeat is one pass over the set: its wall clock
        reps = sorted({r["repeat"] for r in rows})
        per = [(sum(r["seconds"] for r in ok if r["repeat"] == k), sum(1 for r in ok if r["repeat"] == k),
                next(r["wall_s"] for r in rows if r["repeat"] == k)) for k in reps]
        return (float(np.mean([a / w for a, _, w in per])), float(np.mean([n / w for _, n, w in per])))
    if mode == "burst":  # the rounds, without the gaps between them
        busy = sum(hi - lo for lo, hi in rounds(rows).values())
        return (sum(r["seconds"] for r in ok) / busy, len(ok) / busy) if busy else (0.0, 0.0)
    return (0.0, 0.0)


def rounds(rows: list[dict]) -> dict[int, tuple[float, float]]:
    """burst: each round's first send and last reply."""
    spans: dict[int, tuple[float, float]] = {}
    for r in rows:
        lo, hi = spans.get(r["round"], (np.inf, -np.inf))
        spans[r["round"]] = (min(lo, r["t_send"]), max(hi, r["t_done"]))
    return spans


def occupancy(rows: list[dict], start: str, end: str, window: tuple[float, float],
              windows: int = TREND_WINDOWS) -> dict | None:
    """How many requests were between their `start` and `end` times during the window, exactly
    (not sampled): the time-weighted mean, the min and max, and the mean of each of `windows`
    equal parts of it."""
    lo, hi = window
    pairs = [(r[start], r[end]) for r in rows if r.get(start) is not None and r.get(end) is not None]
    if not pairs or hi <= lo:
        return None
    s_, e_ = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])

    def mean(a, b):
        return float(np.clip(np.minimum(e_, b) - np.maximum(s_, a), 0, None).sum() / (b - a))

    # the count can change only at a start or an end: read it there and at the window's start
    at = np.concatenate([[lo], s_[(s_ > lo) & (s_ < hi)], e_[(e_ > lo) & (e_ < hi)]])
    n = np.searchsorted(np.sort(s_), at, "right") - np.searchsorted(np.sort(e_), at, "right")
    edges = np.linspace(lo, hi, windows + 1)
    return dict(mean=mean(lo, hi), min=int(n.min()), max=int(n.max()),
                windows=[mean(a, b) for a, b in zip(edges, edges[1:])])


def rising(means: list[float], min_growth: float = 2.0, rel_growth: float = 0.5, share: float = 0.75) -> str | None:
    """Why a series of window means grows for good, or None. It must end above where it
    started by min_growth and by rel_growth x the start, rise from window to window in at
    least `share` of the steps, and fit a rising line: a short spike or noise around a level
    is not a trend."""
    if len(means) < 3:
        return None
    growth = means[-1] - means[0]
    steps = len(means) - 1
    rises = sum(b > a for a, b in zip(means, means[1:]))
    slope = float(np.polyfit(np.arange(len(means)), means, 1)[0])
    if growth > max(min_growth, rel_growth * means[0]) and rises >= share * steps and slope > 0:
        return f"{means[0]:.1f} -> {means[-1]:.1f} over {len(means)} windows, rising in {rises} of {steps}"
    return None


def _a(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _spread(xs) -> dict | None:
    return None if not len(xs) else dict(mean=float(np.mean(xs)), min=float(np.min(xs)), max=float(np.max(xs)))


def continuous(rows: list[dict], n: int, window: tuple[float, float], late_s: float = LATE_S,
               windows: int = TREND_WINDOWS, loop_lag=None, min_coverage: float = MIN_PROGRESS_COVERAGE,
               min_fulfillment: float = MIN_FULFILLMENT) -> dict:
    """The numbers of a continuous realtime level over its measured window, from what each
    stream sent and received (times relative to the level's start):

    offered audio/s   seconds of audio in the packets sent within the window / its length
    fulfillment       offered audio / (n x pace x window): the load asked for that went out
    active streams    offered audio of each second of the window / pace: how many streams
                      the server really got, at least, then (mean, min, max)
    packets           those due in the window: their lag (sent - due), late when its client
                      part passes late_s (the event loop was behind), blocked when its server
                      part does (the socket did not take them)
    loop lag          how late a 10 ms sleep of the client's event loop woke, P99
    processing        with audio_end_ms in the server's events: see progress()

    Nothing here is taken from the text: a partial says nothing of the audio a server has
    left to do, as speech has pauses."""
    lo, hi = window
    span = hi - lo
    streams = [r for r in rows if "_sent" in r]
    pace = rows[0].get("pace", 1.0) if rows else 1.0
    bins = np.linspace(lo, hi, max(windows, int(round(span))) + 1)
    per_bin = np.zeros(len(bins) - 1)
    parts = np.linspace(lo, hi, windows + 1)
    per_part = np.zeros(windows)
    offered = 0.0
    counted = late = blocked = 0
    lags, peaks, client, server = [], [], [], []
    for r in streams:
        sent, audio = _a(r["_sent"]), _a(r["_audio"])
        inside = (sent >= lo) & (sent < hi)
        offered += float(audio[inside].sum())
        per_bin += np.histogram(sent, bins=bins, weights=audio)[0]
        per_part += np.histogram(sent, bins=parts, weights=audio)[0]
        if len(r["_send_lags"]) == len(sent) and len(sent):
            lag = _a(r["_send_lags"])
            due = (sent - lag >= lo) & (sent - lag < hi)
            if due.any():
                c, sv = _a(r["_client_lags"])[due], _a(r["_server_lags"])[due]
                counted += int(due.sum())
                late += int((c > late_s).sum())
                blocked += int((sv > late_s).sum())
                lags.append(lag[due])
                peaks.append(float(lag[due].max()))
                client.append(c)
                server.append(sv)
    target = n * pace * span
    out = dict(
        offered_audio_s=offered, offered_audio_per_s=offered / span if span > 0 else 0.0,
        target_audio_per_s=n * pace, fulfillment=offered / target if target > 0 else None,
        effective_streams=offered / span / pace if span > 0 and pace > 0 else None,
        packets=counted, late_packets=late, blocked_packets=blocked,
        late_share=late / counted if counted else None, blocked_share=blocked / counted if counted else None,
        send_lag_p95_s=float(np.percentile(np.concatenate(lags), 95)) if lags else None,
        session_max_send_lag_p95_s=q(peaks, 95), send_lag_max_s=max(peaks, default=None),
        client_lag_p95_s=float(np.percentile(np.concatenate(client), 95)) if client else None,
        server_lag_p95_s=float(np.percentile(np.concatenate(server), 95)) if server else None)
    active = per_bin / (np.diff(bins) * pace) if pace > 0 else per_bin
    out["streams"] = dict(
        target=n,
        active_audio=dict(_spread(active) or {}, windows=list(per_part / (np.diff(parts) * pace))) if streams else None,
        websockets=occupancy(rows, "t_open", "t_close", window, windows=windows),
        sending_audio=occupancy(rows, "t_audio", "t_commit", window, windows=windows))
    # after the measured time: from the first commit to the last final text
    finals = [r["t_final"] for r in rows if r.get("t_final") is not None]
    commits = [r["t_commit"] for r in rows if r.get("t_commit") is not None]
    out["streams"]["awaiting_final"] = (occupancy(rows, "t_commit", "t_final", (min(commits), max(finals)), windows=windows)
                                        if finals and commits else None)
    if loop_lag is not None:
        t, x = _a(loop_lag[0]), _a(loop_lag[1])
        x = x[(t >= lo) & (t < hi)]
        out.update(loop_lag_p99_s=q(x, 99), loop_lag_max_s=float(x.max()) if len(x) else None)
    gaps = []
    for r in streams:
        p = _a(r.get("_partials", []))
        p = p[(p >= lo) & (p < hi)]
        gaps += list(np.diff(p))
    out.update(**pcts(gaps, "inter_chunk"), **pcts([r["handshake_s"] for r in rows if "handshake_s" in r], "handshake"))
    # the first text comes during the ramp: how many streams were sending audio then
    at = []
    for r in rows:
        if r["ok"] and r.get("first_text_s") is not None:
            tf = r["t_audio"] + r["first_text_s"]
            at.append(sum(1 for o in streams if o["t_audio"] <= tf < o.get("t_commit", np.inf)))
    out["first_text_streams"] = _spread(at)
    out["processing"] = progress(streams, n, window, pace, windows, min_coverage, min_fulfillment)
    if out["processing"]:
        p = out["processing"]
        out.update(**pcts(p.pop("_lags"), "processing_lag"), processing_lag_windows_s=p.pop("_lag_windows"),
                   stream_lag_p95_max_s=p["stream_lag_p95_max_s"])
    return out


def stream_checks(rows: list[dict], sla_final: float, min_fulfillment: float) -> list[str]:
    """What the client itself sees of each continuous stream, whatever the server reports: a
    P95 says nothing of the worst 5% of the streams, so one stream the server left behind
    must not pass with the others. No threshold of its own:

    behind    its final text shows the stream done slower than min_fulfillment of its pace:
              S s of audio took S / pace s and the wait for the final text (never less than
              the final text's SLA)
    no text   speech went in and an empty transcript came back
    no partial   all its text came with the final one, in a level where other streams got
              theirs while they spoke: for that stream the server was not streaming

    A stream that stalls and catches up before its end, or loses part of its text, is not
    seen from here: that takes the server's own progress (progress()) and the WER gate."""
    ok = [r for r in rows if r["ok"]]
    late = [r["latency_s"] for r in ok
            if r["latency_s"] > max(sla_final, r["seconds"] / r.get("pace", 1.0) * (1 / min_fulfillment - 1))]
    spoken = [r for r in ok if r.get("hits", 0) + r.get("substitutions", 0) + r.get("deletions", 0) > 0]
    empty = [r for r in spoken if not (r.get("text") or "").strip()]
    partials = [len(r.get("_partials", ())) for r in ok]
    mute = [r for r, k in zip(ok, partials) if k == 0 and (r.get("text") or "").strip()] if any(partials) else []
    out = []
    if late:
        out.append(f"{len(late)} of {len(rows)} streams fell behind: their final text took up to {max(late):.1f} s")
    if empty:
        out.append(f"{len(empty)} of {len(rows)} streams came back without any text")
    if mute:
        out.append(f"{len(mute)} of {len(rows)} streams got no text before their final one, "
                   f"{max(r['t_final'] - r['t_audio'] for r in mute):.1f} s after they began")
    return out


def text_gap(r: dict) -> float | None:
    """The longest a continuous stream went without new text, from its start to its final
    text (all of it without partials). Reported, not judged: silence looks the same."""
    if r.get("t_final") is None or r.get("t_audio") is None:
        return None
    t = [r["t_audio"]] + list(r.get("_partials", [])) + [r["t_final"]]
    return max(b - a for a, b in zip(t, t[1:]))


def progress(streams: list[dict], n: int, window: tuple[float, float], pace: float, windows: int,
             min_coverage: float = MIN_PROGRESS_COVERAGE, min_fulfillment: float = MIN_FULFILLMENT) -> dict | None:
    """What the server's own reports show of its processing over the window; None when it
    sent none. A report (audio_end_ms) says how many seconds of a stream's audio are through
    the model; between two reports nothing more is taken as done.

    A report is invalid when it is not a finite number from 0, goes back, or is past the
    audio sent by then (one packet of slack); a stream with one is not used. For the others,
    at every packet they sent in the window:

    lag         audio sent by then - audio done by then (s of audio): what waits at the
                server, the packet just sent and the part of a model's chunk still open
                included. Read at the packets, not at the reports, so a stream that gets
                no report for a while shows its lag growing all that time.

    and over the window, per stream, the audio done a second (done at its end - done at its
    start), which makes the throughput:

    observed    all reporting streams' added up: a lower bound, nothing assumed
    verified    the same with each stream counted at its pace at most (one that caught up
                does not stand in for another), only when at least min_coverage of the
                streams report and the sum reaches min_fulfillment of all n streams' audio

    status: behind when a reporting stream was done slower than min_fulfillment of its pace,
    by more than its largest step between two reports in the window, which is how finely the
    server reports (each stream is seen all along, so it counts against the server whatever
    the others show);
    verified as above; partial when too few streams report; unverified when no report can
    be used."""
    lo, hi = window
    span = hi - lo
    reporting = invalid = 0
    rates, steps, lag_p95, lag_max = [], [], [], []
    lag_t, lag_x = [], []
    seen = False
    for r in streams:
        pr = r.get("_progress") or []
        if not pr:
            continue
        seen = True
        sent, audio = _a(r["_sent"]), _a(r["_audio"])
        cum = np.cumsum(audio)
        slack = float(audio.max()) if len(audio) else 0.0
        t, x = _a([a for a, _ in pr]), _a([b for _, b in pr])
        unusable = int((~np.isfinite(t) | ~np.isfinite(x) | (x < 0)).sum())
        if unusable:
            invalid += unusable
            continue
        i = np.searchsorted(sent, t, "right") - 1
        sent_by = np.where(i >= 0, cum[np.clip(i, 0, None)], 0.0)
        # past the audio sent; then, of the rest, back below a report before it, or out of time order
        past = x > sent_by + slack + 1e-9
        xs, ts = x[~past], t[~past]
        back = (xs < np.maximum.accumulate(np.concatenate([[-np.inf], xs]))[:-1]).sum() + (np.diff(ts) < 0).sum()
        bad = int(past.sum() + back)
        if bad:
            invalid += bad
            continue
        reporting += 1

        def done_at(when):  # the last report by then; none yet: nothing done
            k = np.searchsorted(t, when, "right") - 1
            return np.where(k >= 0, x[np.clip(k, 0, None)], 0.0)

        inside = (sent >= lo) & (sent < hi)
        if inside.any():
            lag = cum[inside] - done_at(sent[inside])
            lag_t.append(sent[inside])
            lag_x.append(lag)
            lag_p95.append(float(np.percentile(lag, 95)))
            lag_max.append(float(lag.max()))
        rates.append(float(done_at(hi) - done_at(lo)) / span if span > 0 else 0.0)
        steps.append(float(np.diff(x[(t >= lo) & (t < hi)]).max(initial=0.0)))
    if not seen:
        return None
    behind = [x for x, step in zip(rates, steps) if x * span < min_fulfillment * pace * span - step - 1e-9]
    verified = sum(min(x, pace) for x in rates)
    coverage = reporting / n if n else 0.0
    enough = coverage >= min_coverage and verified >= min_fulfillment * n * pace - 1e-9
    status = ("unverified" if not reporting else "behind" if behind else "verified" if enough else "partial")
    lt, lx = (np.concatenate(lag_t), np.concatenate(lag_x)) if lag_t else (_a([]), _a([]))
    parts = np.linspace(lo, hi, windows + 1)
    return dict(
        source="events", status=status, streams_reporting=reporting, stream_coverage=coverage,
        min_coverage=min_coverage, invalid_samples=invalid,
        observed_audio_per_s=sum(rates) if reporting else None,
        verified_audio_per_s=verified if status == "verified" else None,
        processed_share=verified / (reporting * pace) if reporting and pace > 0 else None,
        streams_behind=len(behind), stream_rate_min=min(rates) / pace if rates and pace > 0 else None,
        stream_lag_p95_max_s=max(lag_p95, default=None), stream_lag_max_s=max(lag_max, default=None),
        _lags=lx, _lag_windows=[float(lx[(lt >= a) & (lt < b)].mean()) if ((lt >= a) & (lt < b)).any() else None
                                for a, b in zip(parts, parts[1:])])


def score_rows(rows: list[dict], refs: dict[str, str], alone: dict[str, str] | None) -> None:
    """Per request: WER fields against the transcript, and whether the text equals the one
    the server gave for the same sample alone."""
    for r in rows:
        if not r["ok"]:
            continue
        e = wer.score(refs[r["id"]], r["text"])
        if e is not None:
            r.update(substitutions=e.substitutions, deletions=e.deletions, insertions=e.insertions, hits=e.hits,
                     wer=e.wer)
        if alone is not None and r["id"] in alone:
            r["match"] = r["text"] == alone[r["id"]]


def summarize(mode: str, concurrency, rows: list[dict], *, sla, max_reject: float, rate: float | None = None,
              max_late_share: float = MAX_LATE_SHARE, windows: int = TREND_WINDOWS,
              min_fulfillment: float = MIN_FULFILLMENT, late_s: float = LATE_S, loop_lag=None,
              min_progress_coverage: float = MIN_PROGRESS_COVERAGE) -> dict:
    """One level. sla: seconds for every SLA, or {name: seconds} (SLAS).

    PASS: no failed request, at most max_reject rejected, each P95 of gates(mode) within its
    SLA, no backlog that keeps growing over `windows` parts of the measured time (sustain:
    requests due and not answered; realtime sessions: finals awaited; continuous: the
    processing lag, when the server reports it), and for realtime no more than
    max_late_share of the packets blocked by the server's socket; continuous realtime also
    needs min_fulfillment of the audio asked for sent, and every stream open before it starts.
    INVALID, neither passed nor failed: the client was the bottleneck (more than
    max_late_share of the packets late through its own event loop, the loop's P99 lag past
    late_s, out of open files) or a continuous level sent too little audio with no sign of
    why. Anything else wrong: FAIL. Protocol violations, retries and rejections are counted
    apart. finish() turns the reasons into the status, again after more checks."""
    if not isinstance(sla, dict):
        sla = dict.fromkeys(SLAS, float(sla))
    metric = "delay_s" if mode == "sustain" else "latency_s"
    counted = [r for r in rows if not r.get("warm")]
    ok = [r for r in counted if r["ok"]]
    xs = [r[metric] for r in ok]
    rtfs = [r["rtf"] for r in ok if "rtf" in r]
    audio_per_s, req_per_s = throughput(mode, rows)
    edits = [wer.Edits(r["substitutions"], r["deletions"], r["insertions"], r["hits"]) for r in ok if "hits" in r]
    matches = [r["match"] for r in ok if "match" in r]
    retries = [r.get("retries", 0) for r in counted]
    rejected = sum(1 for r in counted if r["rejected"])
    failed = sum(1 for r in counted if not r["ok"] and not r["rejected"] and not r.get("not_run"))
    is_continuous = bool(rows) and rows[0].get("workload") == "continuous"
    level = dict(
        mode=mode, concurrency=concurrency, metric=metric,
        requests=len(counted), ok=len(ok), rejected=rejected, failed=failed,
        error_rate=failed / max(1, len(counted)), reject_rate=rejected / max(1, len(counted)),
        retries=sum(retries), retried=sum(1 for x in retries if x),
        errors=sorted({r["error"] for r in counted if not r["ok"] and "error" in r})[:3],
        mean_s=float(np.mean(xs)) if xs else None, **pcts(xs), max_s=max(xs, default=None),
        rtf_mean=float(np.mean(rtfs)) if rtfs else None, rtf_p90=q(rtfs, 90), rtf_p95=q(rtfs, 95),
        rtfx=audio_per_s, requests_per_s=req_per_s,
        match=float(np.mean(matches)) if matches else None,
        **wer.corpus(edits),
        by_length={f"{lo}-{hi}": dict(n=len(ys), **pcts(ys))
                   for lo, hi in BINS for ys in [[r[metric] for r in ok if lo <= r["seconds"] < hi]] if ys},
    )
    timed = [r for r in counted if "t_send" in r and "t_done" in r]
    window = rows[0]["window"] if rows and "window" in rows[0] else (
        (min(r["t_send"] for r in timed), max(r["t_done"] for r in timed)) if timed else (0.0, 0.0))
    # streaming: the first text (send -> first delta; realtime: audio start -> first text) and
    # the gaps between partials
    first = [r.get("text_ttft_s", r.get("first_text_s")) for r in ok]
    first = [x for x in first if x is not None]
    gaps = [g for r in ok for g in r.get("inter_chunk_s", [])]
    if first or gaps:
        level.update(**pcts(first, "first_text"), **pcts(gaps, "inter_chunk"))
    reasons, invalid = [], []
    if mode == "realtime" and is_continuous:
        level.update(workload="continuous", violations=sum(len(r.get("violations", [])) for r in counted),
                     **continuous(rows, concurrency, window, late_s, windows, loop_lag, min_progress_coverage,
                                  min_fulfillment))
        level.update(rtfx=None, requests_per_s=None)  # processed audio is the server's to say: settle()
    elif mode == "realtime":
        packets = [r for r in counted if "packets" in r]
        # Unequal utterance lengths give each session a different number of packets.
        samples = [r["_send_lags"] for r in packets if r.get("_send_lags")]
        peaks = [r["send_lag_max_s"] for r in packets if r.get("send_lag_max_s") is not None]
        n_packets, late = sum(r["packets"] for r in packets), sum(r["late_packets"] for r in packets)
        blocked = sum(r.get("blocked_packets", 0) for r in packets)
        level.update(
            workload="sessions", violations=sum(len(r.get("violations", [])) for r in counted),
            connect_p95_s=q([r["connect_s"] for r in ok if "connect_s" in r], 95),
            packets=n_packets, late_packets=late, late_share=late / n_packets if n_packets else None,
            blocked_packets=blocked, blocked_share=blocked / n_packets if n_packets else None,
            send_lag_p95_s=float(np.percentile(np.concatenate(samples), 95, overwrite_input=True)) if samples else None,
            session_max_send_lag_p95_s=q(peaks, 95),
            send_lag_max_s=max(peaks, default=None),
            # what the sessions were doing in the window, warm-up ones too: they are there
            streams=dict(target=concurrency,
                         websockets=occupancy(rows, "t_open", "t_close", window, windows=windows),
                         sending_audio=occupancy(rows, "t_audio", "t_commit", window, windows=windows),
                         awaiting_final=occupancy(rows, "t_commit", "t_final", window, windows=windows)))
    if mode == "burst":
        spans = [hi - lo for lo, hi in rounds(counted).values()]
        level.update(**pcts(spans, "round"), round_max_s=max(spans, default=None))
    if mode == "sustain":
        lo, hi = window
        span = hi - lo
        due = [r for r in counted if "t_due" in r and lo <= r["t_due"] < hi]
        level.update(**pcts([r["latency_s"] for r in ok], "latency"),
                     **pcts([r["t_send"] - r["t_due"] for r in ok if "t_due" in r], "wait"),
                     backlog=occupancy(rows, "t_due", "t_done", window, windows=windows),
                     in_flight=occupancy(rows, "t_send", "t_done", window, windows=windows),
                     # what the users asked for in the window, whatever the server did
                     offered_rps=len(due) / span if span > 0 else 0.0,
                     offered_audio_per_s=sum(r["seconds"] for r in due) / span if span > 0 else 0.0)
        level["offered_rtfx"] = level["offered_audio_per_s"]
        edges = np.linspace(lo, hi, windows + 1)
        level["delay_p95_windows_s"] = [q([r["delay_s"] for r in ok if a <= r["t_due"] < b], 95)
                                        for a, b in zip(edges, edges[1:])]
        if rate is not None:
            level["request_rate"] = rate
    level["sla"] = {name: sla[name] for name, _ in gates(mode)}
    if level["failed"]:
        reasons.append(f"{level['failed']} failed")
    # sustainable: what waits on the server does not keep growing. Only over a level of a set
    # duration: a pass over the samples (the suite) fills and drains by design
    if mode == "sustain":
        backlog = level.get("backlog")
    elif mode == "realtime" and not is_continuous:
        backlog = (level.get("streams") or {}).get("awaiting_final")
    else:
        backlog = None
    growth = rising(backlog["windows"]) if backlog and rows and "window" in rows[0] else None
    if growth:
        what = "requests due and not answered" if mode == "sustain" else "finals awaited"
        reasons.append(f"not sustainable: {what} grew {growth}")
    if is_continuous and level.get("processing_lag_windows_s"):
        # the windows the server reported in: sparse reports leave some empty
        lag = [x for x in level["processing_lag_windows_s"] if x is not None]
        g = rising(lag, min_growth=0.5) if len(lag) >= 3 else None
        if g:
            growth = growth or g
            reasons.append(f"not sustainable: the processing lag (s of audio) grew {g}")
    level["backlog_growing"] = growth is not None
    if level["reject_rate"] > max_reject:
        reasons.append(f"{level['reject_rate']:.1%} rejected > {max_reject:.1%}")
    if mode == "realtime":
        if (level.get("late_share") or 0) > max_late_share:
            invalid.append(f"the client's event loop sent {level['late_share']:.1%} of its packets over "
                           f"{late_s * 1e3:g} ms late (> {max_late_share:.1%}): it could not keep the pace of speech")
        if (level.get("loop_lag_p99_s") or 0) > late_s:
            invalid.append(f"the client's event loop lagged {level['loop_lag_p99_s'] * 1e3:.0f} ms at P99 "
                           f"(> {late_s * 1e3:g} ms)")
        if (level.get("blocked_share") or 0) > max_late_share:
            reasons.append(f"server backpressure: its socket held {level['blocked_share']:.1%} of the packets over "
                           f"{late_s * 1e3:g} ms (> {max_late_share:.1%})")
    if is_continuous:
        _continuous_gates(level, rows, min_fulfillment, reasons, invalid)
        level["text_gap_max_s"] = max((g for r in ok if (g := text_gap(r)) is not None), default=None)
        reasons += stream_checks(counted, sla["final"], min_fulfillment)
        settle(level)
    late = []  # the latency SLAs, apart: a level past them can still keep up with its audio (sustained())
    for name, key in [] if level.get("not_run") else gates(mode):
        v = level.get(key)
        if v is None or not v <= sla[name]:  # nan too
            late.append(f"{SLAS[name]} P{GATE_PCT} {_f(v, '.3f')} > {sla[name]:g} s")
    if is_continuous and level.get("stream_lag_p95_max_s") is not None:
        lag = level["sla"]["lag"] = sla.get("lag", sla["final"])
        if not level["stream_lag_p95_max_s"] <= lag:
            late.append(f"{SLAS['lag']}: the worst stream's P{GATE_PCT} {level['stream_lag_p95_max_s']:.3f} > {lag:g} s")
    level["sla_fail_reasons"] = late
    reasons += late
    # a time before what it is measured from, or not a number, is no latency: it may not help pass
    wrong = sum(1 for r in ok for x in (r[metric], r.get("first_text_s")) if x is not None and not 0 <= x < math.inf)
    if wrong:
        reasons.append(f"{wrong} latencies are negative or not finite")
    level["fail_reasons"], level["invalid_reasons"] = reasons, invalid
    return finish(level)


def _continuous_gates(level: dict, rows: list[dict], min_fulfillment: float, reasons: list, invalid: list) -> None:
    """A continuous level: every stream open before it starts; the audio asked for sent, and
    when it was not, whose fault: the client's (INVALID), the server's (FAIL: its socket held
    the packets, or streams failed) or nobody's that the client can see (INVALID)."""
    n = level["concurrency"]
    level["min_fulfillment"] = min_fulfillment
    if any(r.get("setup_failed") for r in rows):
        bad = [r for r in rows if not r.get("not_run") and r.get("error")]
        why = "; ".join(sorted({r["error"] for r in bad})[:3])
        level["not_run"] = True
        # nothing was measured: no number stands for it
        level.update(offered_audio_s=None, offered_audio_per_s=None, fulfillment=None, effective_streams=None,
                     verification=dict(level="none", status="not-run", sources=[], note="the level was not run"))
        line = f"{len(bad)} of {n} streams did not open, so the level was not run: {why}"
        (invalid if bad and all(r.get("client_error") for r in bad) else reasons).append(
            line + (" (the client's own limit)" if bad and all(r.get("client_error") for r in bad) else ""))
        return
    f = level.get("fulfillment")
    if f is not None and not f >= min_fulfillment:
        short = (f"{f:.1%} of the audio asked for went out ({level['offered_audio_per_s']:.1f} of "
                 f"{level['target_audio_per_s']:g} s/s, about {level['effective_streams']:.1f} of {n} streams) "
                 f"< {min_fulfillment:.0%}")
        if invalid:
            invalid.append(short)
        elif level["failed"] or (level.get("blocked_packets") or 0) > 0:
            reasons.append(short + ": the server took less (failed streams or socket backpressure)")
        else:
            invalid.append(short + ", with no sign of why at the client or the server: the level says nothing")
    p = level.get("processing") or {}
    if p.get("streams_behind"):
        reasons.append(f"the server's reports show {p['streams_behind']} of the {p['streams_reporting']} streams they "
                       f"cover done slower than {min_fulfillment:.0%} of their pace (the slowest at "
                       f"{p['stream_rate_min']:.1%})")


def sustained(level: dict) -> bool | None:
    """Did the server keep up with the level's audio, whatever its latency SLAs say: True
    when its own reports verified it and nothing but those SLAs failed; False when anything
    else failed (streams failed or fell behind, a backlog grew, audio was dropped, the WER
    rose) or its reports show it behind; None when nobody can say: an INVALID level (unless
    all its audio went out and the server's reports show it behind), or no report to verify
    it (final-only, partial, unverified)."""
    if level.get("status") == INVALID:
        # a client that sent packets late says nothing of the latencies; but when all the audio
        # went out and the server's own reports show it behind, it was behind
        f = level.get("fulfillment")
        behind = (level.get("verification") or {}).get("status") == "behind"
        return False if behind and f is not None and f >= level.get("min_fulfillment", MIN_FULFILLMENT) else None
    if [r for r in level.get("fail_reasons", []) if r not in level.get("sla_fail_reasons", [])]:
        return False
    status = (level.get("verification") or {}).get("status")
    return True if status == "verified" else False if status in ("behind", "conflict") else None


def finish(level: dict) -> dict:
    """The status from the reasons: any INVALID one wins (the failures are kept, as what the
    level would have failed on), then any FAIL."""
    level["status"] = INVALID if level["invalid_reasons"] else FAIL if level["fail_reasons"] else PASS
    level["passed"] = level["status"] == PASS
    return level


def settle(level: dict, metrics: str | None = None, processed: float | None = None, doubt: str | None = None) -> None:
    """How the processing of a continuous level is verified, from the audio the server says
    it processed: its events (progress()) and its processed counter (metrics: the status
    verify_metrics() gives it, processed: its audio a second). Sets `verification` and
    `rtfx`, the verified throughput or null. status:

    verified    a source shows the audio done at the pace asked for, and nothing trustworthy
                says otherwise; with two such sources, rtfx is the lower one
    behind      a source shows the server did less
    conflict    a source verifies, but the other shows the server behind, or gives ground to
                doubt it (`doubt`), or a backlog or the processing lag kept growing: the
                better of two answers is not taken
    partial, unverified    the reports cover too little, or cannot be used
    final-only  the server reported no processed audio"""
    if level.get("not_run"):
        return
    p = level.get("processing") or {}
    sources = {k: v for k, v in (("events", p.get("status")), ("metrics", metrics)) if v is not None}
    level["rtfx"] = None
    if not sources:
        level["verification"] = dict(level="final-only", status="final-only", sources=[], note=FINAL_ONLY)
        return
    said = set(sources.values())
    against = [f"the server's {k} show it behind" for k, v in sources.items() if v == "behind"]
    if doubt:
        against.append(doubt)
    if level.get("backlog_growing"):
        against.append("its backlog kept growing")
    note = None
    if "verified" in said and against:
        status, note = "conflict", "one source shows the audio processed in time, but " + "; ".join(against)
    elif "verified" in said:
        status = "verified"
        level["rtfx"] = min(x for k, x in (("events", p.get("verified_audio_per_s")), ("metrics", processed))
                            if sources.get(k) == "verified")
    elif "behind" in said:
        status, note = "behind", "the server processed less audio than it was sent"
    else:
        status = "partial" if "partial" in said else "unverified"
        note = ("the server's reports cover too few streams or too little of the measured time to verify its "
                "processing, or cannot be trusted; " + FINAL_ONLY)
    if status != "verified" and p:
        p["verified_audio_per_s"] = None
    level["verification"] = dict(level="+".join(sources), status=status, sources=list(sources), **sources)
    if note:
        level["verification"]["note"] = note


def verify_metrics(level: dict, seen: dict | None, min_fulfillment: float = MIN_FULFILLMENT,
                   windows: int = TREND_WINDOWS, min_coverage: float = MIN_PROGRESS_COVERAGE) -> dict:
    """A continuous level, again with the server's Prometheus numbers over the window (from
    server.Monitor, for the benchmarked model only). Only its processed counter can verify
    the processing: when it is the model's (metrics_model matched), covers the window,
    reaches min_fulfillment of the audio asked for, and no other traffic shows in it (the
    model received, and processed, no more than the benchmark sent). The received counter
    is required to check for other traffic, but cannot verify processing on its own.
    A growing backlog fails the level. A zero backlog proves nothing because a server
    that drops audio or skips accounting can report the same value."""
    if level.get("workload") != "continuous" or not seen or level.get("not_run"):
        return level
    model = seen.get("metrics_model") or {}
    if model.get("status") not in ("matched", "explicit"):
        level["server_metrics"] = dict(status=model.get("status", "none"), note=model.get("note"))
        return level
    audio = seen.get("audio") or {}
    backlog = seen.get("audio_backlog") or {}
    received, processed, dropped = audio.get("received_per_s"), audio.get("processed_per_s"), audio.get("dropped_per_s")
    offered, asked, cov = level.get("offered_audio_per_s"), level.get("target_audio_per_s"), seen.get("time_coverage")
    broken = [k for k, x in (("received audio", received), ("processed audio", processed), ("dropped audio", dropped),
                             ("time coverage", cov)) if x is not None and not 0 <= x < math.inf]
    received, processed, dropped, cov = (x if x is None or 0 <= x < math.inf else None
                                         for x in (received, processed, dropped, cov))
    if not all(math.isfinite(x) for x in (backlog.get("windows") or [])):
        broken.append("audio backlog")
        backlog = {}
    if received is not None:
        level["server_received_audio_per_s"] = received  # received, not processed
    if backlog:
        level["server_audio_backlog"] = backlog
        means = backlog.get("windows") or []
        g = rising(means, min_growth=0.5) if len(means) == windows else None
        if g:
            level["backlog_growing"] = True
            level["fail_reasons"].append(f"not sustainable: the server's audio backlog (s) grew {g}")
    if dropped:
        level["server_dropped_audio_per_s"] = dropped
        level["fail_reasons"].append(f"the server dropped {dropped:.2f} s of audio a second: received by requests that "
                                     "failed or were aborted, and never processed")
    status, doubt = None, None
    notes = [f"not a finite number from 0: {', '.join(broken)}"] if broken else []
    # the server's own books over the window: received = processed + dropped + what the backlog grew by
    grew = backlog.get("last", 0.0) - backlog.get("first", 0.0) if backlog and "last" in backlog else None
    if None not in (received, processed, grew) and seen.get("span_s"):
        rest = received - processed - (dropped or 0.0) - grew / seen["span_s"]
        level["server_audio_unaccounted_per_s"] = rest
        if abs(rest) > max(0.5, 0.01 * received):
            notes.append(f"the server's audio counters do not add up: {rest:+.1f} s of audio a second is neither "
                         "processed, dropped nor backlog")
    if processed is None or not asked:
        status = "unverified" if "processed audio" in broken else None
        notes.append("no usable processed audio counter: the metrics verify no processing")
    else:
        covered = cov is not None and cov >= MIN_METRICS_COVERAGE
        share = processed / asked
        level.update(server_processed_audio_per_s=processed, server_processed_share=share)
        if not covered:
            notes.append(f"the metrics cover {_f(cov, '.0%')} of the measured time")
        for what, x in (("received", received), ("processed", processed)):
            if x is not None and offered is not None and x > offered * 1.02 + 0.5:
                notes.append(f"the model {what} {x:.1f} s/s, more than the {offered:.1f} the benchmark sent: other "
                             "traffic, or not seconds of audio")
        if received is None:
            notes.append("no received audio counter: other traffic on the model cannot be ruled out")
        if share < min_fulfillment and covered:  # other traffic could only add to it
            status = "behind"
            level["fail_reasons"].append(f"the server's metrics show {processed:.1f} s of audio done a second, "
                                         f"{share:.1%} of the {asked:g} asked for (< {min_fulfillment:.0%})")
        else:
            status = "partial" if notes else "verified"
            if share < min_fulfillment:
                doubt = (f"its processed counter shows {share:.1%} of the audio asked for over the "
                         f"{_f(cov, '.0%')} of the time it covers")
    settle(level, status, processed, doubt)
    level["server_metrics"] = dict(status=status or "no-processed-counter", label=model.get("label"), time_coverage=cov,
                                   note="; ".join(notes) or None)
    return finish(level)


def wer_sample(rows: list[dict], size: int = None) -> list[str]:
    """The ids a level's WER is checked on against the same audio alone: continuous
    streams spread evenly over the stream indices (not the first ones: a server can fail
    the streams that came last), other modes' distinct samples in an order fixed by their
    ids; all of them when there are no more than `size`. The same rows give the same ids."""
    size = WER_SAMPLE if size is None else size
    if rows and "stream" in rows[0]:
        by = sorted(rows, key=lambda r: r["stream"])
        n = len(by)
        picks = range(n) if n <= size else sorted({int((j + 0.5) * n / size) for j in range(size)})
        return [by[i]["id"] for i in picks]
    ids = sorted({r["id"] for r in rows}, key=lambda i: hashlib.sha1(i.encode()).hexdigest())
    return ids[:size]


def wer_gate(level: dict, rows: list[dict], baseline: dict, planned: list[str], max_delta: float | None) -> dict:
    """The level's WER against the same audio sent alone (baseline: {id: [Edits]}) on the
    planned sample (wer_sample()). Reports the WER of the whole level, the matched one
    (the sample's, at the level), the baseline's, their difference, and how much of the
    level the sample covers (streams or samples, reference words).

    fail       the matched WER is past the baseline's by more than max_delta (absolute)
    pass       it is not, on every planned id: verified on the sample (scope), not on the rest
    partial    it is not, but some planned ids have no baseline or no text at the level
    unverified no planned id has both
    off        max_delta None"""
    if max_delta is None:
        level["wer_gate"] = dict(status="off")
        return level
    mine = edits_by_id(rows)
    level_words = sum(e.ref_words for es in mine.values() for e in es)
    matched = [i for i in planned if i in baseline and i in mine]
    gate = dict(level_wer=wer.corpus([e for es in mine.values() for e in es])["wer"] if mine else None,
                planned=len(planned), matched_streams=len(matched), max_delta=max_delta,
                ids=len({r["id"] for r in rows}))
    if not matched:
        level["wer_gate"] = dict(gate, status="unverified", matched_wer=None, baseline_wer=None, delta=None,
                                 word_coverage=0.0 if level_words else None,
                                 note="no sampled audio has both a baseline and a text at this level")
        return finish(level)
    now_e = [e for i in matched for e in mine[i]]
    base_e = [baseline[i][0] for i in matched for _ in mine[i]]  # the alone text once per time the level sent it
    now, base = wer.corpus(now_e)["wer"], wer.corpus(base_e)["wer"]
    words = sum(e.ref_words for e in now_e)
    status = "fail" if now - base > max_delta else "pass" if len(matched) == len(planned) else "partial"
    # scope: what a pass speaks for, the whole level or the sample of it only
    level["wer_gate"] = dict(gate, status=status, matched_wer=now, baseline_wer=base, delta=now - base,
                             word_coverage=words / level_words if level_words else None,
                             stream_coverage=len(matched) / gate["ids"] if gate["ids"] else None,
                             scope="level" if len(matched) == gate["ids"] else "sample")
    if status == "fail":
        level["fail_reasons"].append(f"WER {now:.2%} against {base:.2%} for the same audio alone, on {len(matched)} "
                                     f"sampled (+{(now - base) * 100:.2f} points > {max_delta * 100:g})")
    return finish(level)


def edits_by_id(rows: list[dict]) -> dict[str, list]:
    """The scored rows' word edits, by sample or stream id (warm-up ones too: the same audio)."""
    out: dict[str, list] = {}
    for r in rows:
        if r.get("ok") and "hits" in r:
            out.setdefault(r["id"], []).append(wer.Edits(r["substitutions"], r["deletions"], r["insertions"], r["hits"]))
    return out


def jsonable(x):
    """x with inf as "inf" and nan as None, so that json.dumps(allow_nan=False) takes it."""
    if isinstance(x, float):
        return None if x != x else ("inf" if x == float("inf") else "-inf" if x == -float("inf") else x)
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return jsonable(x.item())
    return x


def uploads(in_flight: int, rows: list[dict], window: tuple[float, float]) -> dict:
    """The files sent next to a level's live sessions: those answered while the sessions ran."""
    lo, hi = window
    done = [r for r in rows if lo <= r["t_done"] <= hi]
    ok = [r for r in done if r["ok"]]
    return dict(in_flight=in_flight, ok=len(ok), failed=len(done) - len(ok),
                rtfx=sum(r["seconds"] for r in ok) / (hi - lo) if hi > lo else 0.0)


def _f(x, fmt):
    return "-" if x is None else format(x, fmt)


def config_block(cfg: dict) -> str:
    """The run's settings, before its first level."""
    width = max(len(k) for k in cfg)
    rule = "=" * 72
    return "\n".join([rule, "Benchmark configuration", rule] + [f"  {k.replace('_', ' '):<{width}}  {v}" for k, v in cfg.items()] + [rule])


def _level_name(lv: dict) -> str:
    if "request_rate" in lv:
        cap = f", at most {lv['concurrency']} in flight" if lv.get("concurrency") else ""
        return f"{lv['request_rate']:g} req/s{cap}"
    if lv.get("workload") == "continuous":
        return f"{lv['concurrency']} stream{'' if lv['concurrency'] == 1 else 's'}"
    return f"{lv['concurrency']} {'in flight' if lv['mode'] == 'closed' else 'user' if lv['concurrency'] == 1 else 'users'}"


def level_block(mode: str, n, lv: dict, uploads=None) -> str:
    """One level as a small table: counts, then each latency at every percentile, with its SLA."""
    head = (f"[{mode}{' ' + lv['profile'] if lv.get('profile') else ''}] {_level_name(lv)}"
            f"{'' if uploads is None else f', {uploads} files next to them'}: "
            f"{lv['ok']}/{lv['requests']} ok, {lv['failed']} failed, {lv['rejected']} rejected, "
            f"{lv['retries']} retries  => {lv['status']}")
    cont = lv.get("workload") == "continuous"
    primary = {"realtime": "final text (commit -> final)", "sustain": "delay (due -> reply)"}.get(mode, "latency (send -> reply)")
    rows = [("first text (ramp-up, audio -> text)" if cont else "first text (audio -> text)" if mode == "realtime"
             else "first text", "first_text", "first_text"),
            (primary, "", "final" if mode == "realtime" else "delay" if mode == "sustain" else "latency"),
            ("gap between partials", "inter_chunk", None)]
    if cont:
        rows += [("handshake (connect -> session)", "handshake", None),
                 ("processing lag (s of audio)", "processing_lag", None)]
    if mode == "burst":
        rows.append(("round (first send -> last reply)", "round", None))
    if mode == "sustain":
        rows += [("latency (send -> reply)", "latency", None), ("wait at the client", "wait", None)]
    gated = {name for name, _ in gates(mode)}
    out = [head, f"    {'metric (s)':<34}" + "".join(f"{'p' + str(p):>9}" for p in PCTS) + f"{'SLA p95':>10}"]
    for label, name, sla in rows:
        key = lambda p: f"{name + '_' if name else ''}p{p}_s"  # noqa: E731
        if lv.get(key(50)) is None:
            continue
        cell = f"{'<= ' + format(lv['sla'][sla], 'g'):>10}" if sla in gated else ""
        out.append(f"    {label:<34}" + "".join(f"{_f(lv.get(key(p)), '.3f'):>9}" for p in PCTS) + cell)
    wg = lv.get("wer_gate") or {}
    gate = (f" (gate {wg['status']}: {wg['matched_wer']:.2%} vs {wg['baseline_wer']:.2%} alone, "
            f"{wg['delta'] * 100:+.2f} points, on {wg['matched_streams']} of {wg['ids']} sampled, "
            f"{_f(wg['word_coverage'], '.1%')} of the words)" if wg.get("delta") is not None
            else f" (gate {wg['status']}" + (f": {wg['note']}" if wg.get("note") else "") + ")" if wg else "")
    if cont:
        st = lv.get("streams") or {}
        occ = lambda o: "-" if not o else f"{o['mean']:.1f} (min {_n(o['min'])}, max {_n(o['max'])})"  # noqa: E731
        v = lv.get("verification") or {}
        out.append(f"    load: {_f(lv['offered_audio_per_s'], '.1f')} s of audio a second sent of "
                   f"{lv['target_audio_per_s']:g} asked "
                   f"({_f(lv['fulfillment'], '.1%')}) | streams asked {st.get('target')}: sending audio "
                   f"{occ(st.get('active_audio'))}, WebSockets open {occ(st.get('websockets'))}, awaiting the final "
                   f"{occ(st.get('awaiting_final'))}")
        out.append(f"    packets: late at the client {_f(lv['late_share'], '.2%')}, blocked by the server "
                   f"{_f(lv['blocked_share'], '.2%')}, lag P95 {_f(lv['send_lag_p95_s'], '.4f')} s (client "
                   f"{_f(lv['client_lag_p95_s'], '.4f')}, server {_f(lv['server_lag_p95_s'], '.4f')}), worst "
                   f"{_f(lv['send_lag_max_s'], '.3f')} s | event loop lag P99 {_f(lv.get('loop_lag_p99_s'), '.4f')} s | "
                   f"first text with {occ(lv.get('first_text_streams'))} streams sending")
        p = lv.get("processing") or {}
        out.append(f"    processing: {v.get('status')}" + (f" by {v['level']}" if v.get("sources") else "")
                   + (f" (events from {_f(p.get('stream_coverage'), '.0%')} of the streams, {p.get('invalid_samples')} "
                      f"invalid reports; slowest stream {_f(p.get('stream_rate_min'), '.1%')} of its pace; lag of the "
                      f"worst stream P95 {_f(p.get('stream_lag_p95_max_s'), '.3f')}, max {_f(p.get('stream_lag_max_s'), '.3f')} s)"
                      if p else "")
                   + f" | processed: observed {_f(p.get('observed_audio_per_s'), '.1f')}, verified "
                   f"{_f(lv['rtfx'] if v.get('status') == 'verified' else None, '.1f')} s/s"
                   + (f" | server metrics {lv['server_metrics']['status']}" if lv.get("server_metrics") else "")
                   + (f" | server received {lv['server_received_audio_per_s']:.1f} s/s (received, not processed)"
                      if lv.get("server_received_audio_per_s") is not None else ""))
        if v.get("note"):
            out.append(f"      {v['note']}")
        out.append(f"    WER {lv['wer']:.2%}{gate} | {lv['violations']} protocol violations | client CPU "
                   f"{lv['client_cpu_cores']:.2f} cores")
    else:
        out.append(f"    RTFx {_f(lv['rtfx'], '.1f')} | req/s {_f(lv['requests_per_s'], '.2f')}"
                   + (f" (offered {lv['offered_rps']:.2f})" if lv.get("offered_rps") is not None else "")
                   + f" | WER {lv['wer']:.2%}{gate} | match {_f(lv['match'], '.1%')} | client CPU "
                   f"{lv['client_cpu_cores']:.2f} cores")
    if mode == "realtime" and not cont:
        st = lv.get("streams") or {}
        occ = lambda o: "-" if not o else f"{o['mean']:.1f} (min {o['min']}, max {o['max']})"  # noqa: E731
        out.append(f"    streams for {st.get('target')} users: WebSockets open {occ(st.get('websockets'))} | sending audio "
                   f"{occ(st.get('sending_audio'))} | awaiting the final {occ(st.get('awaiting_final'))}")
        out.append(f"    packets late at the client {_f(lv['late_share'], '.2%')}, blocked by the server "
                   f"{_f(lv.get('blocked_share'), '.2%')}, packet lag P95 {_f(lv['send_lag_p95_s'], '.4f')} s, "
                   f"worst lag {_f(lv['send_lag_max_s'], '.4f')} s | "
                   f"{lv['violations']} protocol violations")
    if mode == "sustain" and lv.get("backlog"):
        b, inf = lv["backlog"], lv.get("in_flight") or {}
        out.append(f"    offered {lv['offered_rps']:.2f} req/s, {lv['offered_audio_per_s']:.1f} s of audio a second; "
                   f"in flight mean {_f(inf.get('mean'), '.1f')}, max {_f(inf.get('max'), 'g')}")
        out.append(f"    backlog (due, not answered) mean {b['mean']:.1f}, max {b['max']}, by window "
                   + " ".join(f"{x:.1f}" for x in b["windows"]))
    for group, label, key, fmt in RESOURCE_COLUMNS:
        if lv.get(group):
            out.append(f"    {label}: {_f(lv[group].get(key), fmt)}")
    gauges = ((lv.get("server") or {}).get("gauges") or {})
    if gauges:
        out.append("    server: " + " | ".join(f"{name} " + ", ".join(f"{k or 'all'} {v['mean']:.1f} (max {v['max']:g})"
                                                                   for k, v in per.items()) for name, per in gauges.items()))
    if lv["invalid_reasons"]:
        out.append("    invalid: " + "; ".join(lv["invalid_reasons"]))
    if lv["fail_reasons"]:
        out.append(("    would fail: " if lv["invalid_reasons"] else "    fail: ") + "; ".join(lv["fail_reasons"]))
    return "\n".join(out)


def _n(x) -> str:
    """A count as a whole number, a measured amount with one decimal."""
    return "-" if x is None else f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


def _occ(lv, what):
    o = (lv.get("streams") or {}).get(what)
    return "-" if not o else f"{o['mean']:.1f} ({_n(o['min'])}-{_n(o['max'])})"


def _wer_cell(wg: dict) -> str:
    if not wg:
        return "-"
    if wg.get("word_coverage") is None or wg["status"] == "off":
        return wg["status"]
    return f"{wg['status']} ({wg['word_coverage']:.0%} of words)"


RESOURCE_COLUMNS = (
    ("server_process", "server CPU (cores)", "cpu_cores", ".2f"),
    ("server_process", "server CPU peak over 1 s (cores)", "cpu_cores_peak_1s", ".2f"),
    ("server_process", "server mean RSS (MiB)", "rss_mean_mib", ".1f"),
    ("server_process", "server peak RSS (MiB)", "rss_max_mib", ".1f"),
    ("gpu", "local GPU 0 mean (%)", "util_mean", ".1f"),
    ("gpu", "local GPU 0 P95 (%)", "util_p95", ".0f"),
    ("gpu", "local GPU 0 peak VRAM (MiB)", "mem_max_mib", ".1f"),
    ("gpu", "local GPU 0 mean power (W)", "power_mean_w", ".0f"),
    ("gpu", "local GPU 0 P95 power (W)", "power_p95_w", ".0f"),
    ("gpu", "local GPU 0 peak power (W)", "power_max_w", ".0f"),
)


def _batch(lv):
    st = (lv.get("server") or {}).get("stages") or {}
    return ", ".join(f"{k} {v['batch_size_mean']:.1f}" for k, v in st.items() if "batch_size_mean" in v) or "-"


def table(levels: list[dict]) -> str:
    """A sweep, a row per level in the order given; the columns depend on the mode."""
    if not levels:
        return ""
    mode, rate = levels[0]["mode"], "request_rate" in levels[0]
    g = lambda key, fmt=".3f": lambda lv: _f(lv.get(key), fmt)  # noqa: E731

    def pc(label, name=""):
        key = f"{name + '_' if name else ''}p"
        return [(f"{label} p{p} (s)" if p == PCTS[0] else f"p{p} (s)", g(f"{key}{p}_s")) for p in PCTS]

    cols = [("req/s offered" if rate else "users" if mode != "closed" else "in flight",
             lambda lv: _f(lv["request_rate"] if rate else lv["concurrency"], "g")),
            ("ok/requests", lambda lv: f"{lv['ok']}/{lv['requests']}"), ("failed", g("failed", "d")),
            ("rejected", g("rejected", "d")), ("retries", g("retries", "d"))]
    if levels[0].get("workload") == "continuous":
        cols[0] = ("streams", lambda lv: _f(lv["concurrency"], "g"))
        cols += pc("first text", "first_text") + pc("final") + [
            ("audio sent", g("fulfillment", ".1%")),
            ("sending audio", lambda lv: _occ(lv, "active_audio")),
            ("late (client)", g("late_share", ".2%")), ("blocked (server)", g("blocked_share", ".2%")),
            ("loop lag p99 (s)", g("loop_lag_p99_s", ".3f")),
            ("processing", lambda lv: (lv.get("verification") or {}).get("status", "-")),
            ("processed verified (s/s)", lambda lv: _f(lv["rtfx"] if (lv.get("verification") or {}).get("status")
                                                       == "verified" else None, ".1f"))]
    elif mode == "realtime":
        cols += pc("first text", "first_text") + pc("final") + [
            ("gap p95 (s)", g("inter_chunk_p95_s")),
            ("sending audio", lambda lv: _occ(lv, "sending_audio")),
            ("awaiting final", lambda lv: _occ(lv, "awaiting_final")),
            ("late packets", g("late_share", ".2%"))]
    elif mode == "sustain":
        cols += pc("delay") + [("wait p95 (s)", g("wait_p95_s")), ("req/s offered", g("offered_rps", ".2f")),
                               ("req/s done", g("requests_per_s", ".2f")),
                               ("in flight", lambda lv: "-" if not lv.get("in_flight") else
                                f"{lv['in_flight']['mean']:.1f} ({lv['in_flight']['min']}-{lv['in_flight']['max']})"),
                               ("backlog first -> last window", lambda lv: "-" if not lv.get("backlog") else
                                f"{lv['backlog']['windows'][0]:.1f} -> {lv['backlog']['windows'][-1]:.1f}")]
    else:
        cols += pc("latency") + ([("round p95 (s)", g("round_p95_s"))] if mode == "burst" else [])
    cols += [("RTFx", g("rtfx", ".1f")), ("WER", g("wer", ".2%")),
             ("WER gate", lambda lv: _wer_cell(lv.get("wer_gate") or {})), ("match", g("match", ".1%")),
             ("batch", _batch), ("status", lambda lv: lv["status"])]
    for group, label, key, fmt in RESOURCE_COLUMNS:
        if any(lv.get(group) for lv in levels):
            cols.append((label, lambda lv, g=group, k=key, f=fmt: _f((lv.get(g) or {}).get(k), f)))
    return _rows("| " + " | ".join(h for h, _ in cols) + " |", ["| " + " | ".join(f(lv) for _, f in cols) + " |" for lv in levels])


def _rows(head: str, lines: list[str]) -> str:
    return "\n".join([head, "|" + "---:|" * (head.count("|") - 1)] + lines)


def suite_tables(levels: list[dict], alone: dict | None) -> str:
    """The three tables of --mode suite: whole files, live sessions, live sessions next to uploads."""
    files = [lv for lv in levels if lv["table"] == "files"]
    if alone and files:
        files = [dict(alone, concurrency=1, requests=alone["ok"] + alone["failed"], match=None)] + files
    p4 = lambda lv, name="": " | ".join(_f(lv.get(f"{name + '_' if name else ''}p{p}_s"), ".3f") for p in PCTS)  # noqa: E731
    out = []
    if files:
        out += ["Whole files:", "", _rows(
            "| in flight | RTFx | latency p50 (s) | p90 (s) | p95 (s) | p99 (s) | WER | match | ok/requests |",
            [f"| {lv['concurrency']} | {lv['rtfx']:.1f} | {p4(lv)} "
             f"| {lv['wer']:.2%} | {_f(lv['match'], '.1%')} | {lv['ok']}/{lv['requests']} |" for lv in files]), ""]

    def live(lv):
        return f"| {p4(lv, 'first_text')} | {p4(lv)} | {lv['wer']:.2%} | {lv['ok']}/{lv['requests']} |"

    cols = ("first text p50 (s) | p90 (s) | p95 (s) | p99 (s) | final text p50 (s) | p90 (s) | p95 (s) | p99 (s) "
            "| WER | ok/requests |")
    lives = [lv for lv in levels if lv["table"] == "live"]
    if lives:
        out += ["Live sessions at the pace of speech (first text: from the start of the audio; final text: from "
                "its end):", "", _rows("| sessions | " + cols, [f"| {lv['concurrency']} " + live(lv) for lv in lives]), ""]
    mixed = [lv for lv in levels if lv["table"] == "mixed"]
    if mixed:
        out += [f"{mixed[0]['concurrency']} live sessions next to whole files in flight (first text later: "
                "than the same recording without files, median):", "",
                _rows("| files in flight | files RTFx | first text later (s) | " + cols,
                      [f"| {lv['uploads']['in_flight']} | {_f(lv['uploads']['rtfx'] if lv['uploads']['in_flight'] else None, '.1f')} "
                       f"| {_f(lv.get('first_text_later_p50_s'), '+.3f')} " + live(lv) for lv in mixed]), ""]
    return "\n".join(out[:-1])
