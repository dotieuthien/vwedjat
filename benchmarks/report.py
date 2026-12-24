# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""One level's numbers from its requests, and the table of a sweep."""

from __future__ import annotations

import numpy as np

from benchmarks import wer

BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 40), (40, float("inf"))]  # seconds of audio
PCTS = (50, 90, 95, 99)  # every latency is reported at these
GATE_PCT = 95            # and passes or fails at this one
MAX_LATE_SHARE = 0.01    # realtime: past this share of packets sent late, the client is the bottleneck
TREND_WINDOWS = 6        # windows of the measured time a backlog trend is read over

# A level's status. INVALID: the client could not keep its own pace, so the level says
# nothing about the server; it neither passes nor fails.
PASS, FAIL, INVALID = "PASS", "FAIL", "INVALID"

# the SLAs, by name, and what each one bounds
SLAS = {"first_text": "first text", "final": "final text", "latency": "latency", "delay": "delay"}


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
              max_late_share: float = MAX_LATE_SHARE, windows: int = TREND_WINDOWS) -> dict:
    """One level. sla: seconds for every SLA, or {name: seconds} (SLAS). A level passes with
    no failed request, at most max_reject rejected, each P95 of gates(mode) within its SLA,
    and no backlog that keeps growing (sustain: requests due and not answered; realtime:
    finals awaited) over `windows` parts of the measured time. It is INVALID, neither passed
    nor failed, when the client sent more than max_late_share of its realtime packets late.
    Protocol violations, retries and rejections are counted apart."""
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
    failed = sum(1 for r in counted if not r["ok"] and not r["rejected"])
    level = dict(
        mode=mode, concurrency=concurrency, metric=metric,
        requests=len(counted), ok=len(ok), rejected=rejected, failed=failed,
        error_rate=failed / max(1, len(counted)), reject_rate=rejected / max(1, len(counted)),
        retries=sum(retries), retried=sum(1 for x in retries if x),
        errors=sorted({r["error"] for r in counted if not r["ok"]})[:3],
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
    if mode == "realtime":
        packets = [r for r in counted if "packets" in r]
        # Unequal utterance lengths give each session a different number of packets.
        samples = [r["_send_lags"] for r in packets if r.get("_send_lags")]
        peaks = [r["send_lag_max_s"] for r in packets if r.get("send_lag_max_s") is not None]
        n_packets, late = sum(r["packets"] for r in packets), sum(r["late_packets"] for r in packets)
        level.update(
            violations=sum(len(r.get("violations", [])) for r in counted),
            connect_p95_s=q([r["connect_s"] for r in ok if "connect_s" in r], 95),
            packets=n_packets, late_packets=late, late_share=late / n_packets if n_packets else None,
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
        level.update(**pcts([r["latency_s"] for r in ok], "latency"),
                     **pcts([r["t_send"] - r["t_due"] for r in ok if "t_due" in r], "wait"),
                     backlog=occupancy(rows, "t_due", "t_done", window, windows=windows))
        lo, hi = window
        edges = np.linspace(lo, hi, windows + 1)
        level["delay_p95_windows_s"] = [q([r["delay_s"] for r in ok if a <= r["t_due"] < b], 95)
                                        for a, b in zip(edges, edges[1:])]
        if rate is None:
            level["offered_rtfx"] = float(concurrency)  # N users talking = N s of audio per s
        else:
            level["offered_rps"] = rate
    level["sla"] = {name: sla[name] for name, _ in gates(mode)}
    reasons = [f"{level['failed']} failed"] if level["failed"] else []
    # sustainable: what waits on the server does not keep growing. Only over a level of a set
    # duration: a pass over the samples (the suite) fills and drains by design
    backlog = level.get("backlog") if mode == "sustain" else (level.get("streams") or {}).get("awaiting_final")
    growth = rising(backlog["windows"]) if backlog and rows and "window" in rows[0] else None
    level["backlog_growing"] = growth is not None
    if growth:
        what = "requests due and not answered" if mode == "sustain" else "finals awaited"
        reasons.append(f"not sustainable: {what} grew {growth}")
    if level["reject_rate"] > max_reject:
        reasons.append(f"{level['reject_rate']:.1%} rejected > {max_reject:.1%}")
    for name, key in gates(mode):
        v = level.get(key)
        if v is None or v > sla[name]:
            reasons.append(f"{SLAS[name]} P{GATE_PCT} {_f(v, '.3f')} > {sla[name]:g} s")
    level["fail_reasons"] = reasons
    invalid = []
    if mode == "realtime" and (level.get("late_share") or 0) > max_late_share:
        invalid.append(f"the client sent {level['late_share']:.1%} of its packets late (> {max_late_share:.1%}): "
                       "it could not keep the pace of speech, so this level says nothing about the server")
    level["invalid_reasons"] = invalid
    level["status"] = INVALID if invalid else FAIL if reasons else PASS
    level["passed"] = level["status"] == PASS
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


def config_block(cfg: dict) -> str:
    """The run's settings, before its first level."""
    width = max(len(k) for k in cfg)
    rule = "=" * 72
    return "\n".join([rule, "Benchmark configuration", rule] + [f"  {k.replace('_', ' '):<{width}}  {v}" for k, v in cfg.items()] + [rule])


def _level_name(lv: dict) -> str:
    if "request_rate" in lv:
        cap = f", at most {lv['concurrency']} in flight" if lv.get("concurrency") else ""
        return f"{lv['request_rate']:g} req/s{cap}"
    return f"{lv['concurrency']} {'in flight' if lv['mode'] == 'closed' else 'user' if lv['concurrency'] == 1 else 'users'}"


def level_block(mode: str, n, lv: dict, uploads=None) -> str:
    """One level as a small table: counts, then each latency at every percentile, with its SLA."""
    head = (f"[{mode}{' ' + lv['profile'] if lv.get('profile') else ''}] {_level_name(lv)}"
            f"{'' if uploads is None else f', {uploads} files next to them'}: "
            f"{lv['ok']}/{lv['requests']} ok, {lv['failed']} failed, {lv['rejected']} rejected, "
            f"{lv['retries']} retries  => {lv['status']}")
    primary = {"realtime": "final text (commit -> final)", "sustain": "delay (due -> reply)"}.get(mode, "latency (send -> reply)")
    rows = [("first text (audio -> text)" if mode == "realtime" else "first text", "first_text", "first_text"),
            (primary, "", "final" if mode == "realtime" else "delay" if mode == "sustain" else "latency"),
            ("gap between partials", "inter_chunk", None)]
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
    out.append(f"    RTFx {lv['rtfx']:.1f} | req/s {lv['requests_per_s']:.2f}"
               + (f" (offered {lv['offered_rps']:g})" if lv.get("offered_rps") is not None else "")
               + f" | WER {lv['wer']:.2%} | match {_f(lv['match'], '.1%')} | client CPU {lv['client_cpu_cores']:.2f} cores")
    if mode == "realtime":
        st = lv.get("streams") or {}
        occ = lambda o: "-" if not o else f"{o['mean']:.1f} (min {o['min']}, max {o['max']})"  # noqa: E731
        out.append(f"    streams for {st.get('target')} users: WebSockets open {occ(st.get('websockets'))} | sending audio "
                   f"{occ(st.get('sending_audio'))} | awaiting the final {occ(st.get('awaiting_final'))}")
        out.append(f"    packets late {_f(lv['late_share'], '.2%')}, packet lag P95 {_f(lv['send_lag_p95_s'], '.4f')} s, "
                   f"worst lag {_f(lv['send_lag_max_s'], '.4f')} s | "
                   f"{lv['violations']} protocol violations")
    if mode == "sustain" and lv.get("backlog"):
        b = lv["backlog"]
        out.append(f"    backlog (due, not answered) mean {b['mean']:.1f}, max {b['max']}, by window "
                   + " ".join(f"{x:.1f}" for x in b["windows"]))
    gauges = ((lv.get("server") or {}).get("gauges") or {})
    if gauges:
        out.append("    server: " + " | ".join(f"{name} " + ", ".join(f"{k or 'all'} {v['mean']:.1f} (max {v['max']:g})"
                                                                   for k, v in per.items()) for name, per in gauges.items()))
    if lv["invalid_reasons"]:
        out.append("    invalid: " + "; ".join(lv["invalid_reasons"]))
    if lv["fail_reasons"]:
        out.append(("    would fail: " if lv["invalid_reasons"] else "    fail: ") + "; ".join(lv["fail_reasons"]))
    return "\n".join(out)


def _occ(lv, what):
    o = (lv.get("streams") or {}).get(what)
    return "-" if not o else f"{o['mean']:.1f} ({o['min']}-{o['max']})"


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
    if mode == "realtime":
        cols += pc("first text", "first_text") + pc("final") + [
            ("gap p95 (s)", g("inter_chunk_p95_s")),
            ("sending audio", lambda lv: _occ(lv, "sending_audio")),
            ("awaiting final", lambda lv: _occ(lv, "awaiting_final")),
            ("late packets", g("late_share", ".2%"))]
    elif mode == "sustain":
        cols += pc("delay") + [("wait p95 (s)", g("wait_p95_s")), ("req/s", g("requests_per_s", ".2f")),
                               ("backlog first -> last window", lambda lv: "-" if not lv.get("backlog") else
                                f"{lv['backlog']['windows'][0]:.1f} -> {lv['backlog']['windows'][-1]:.1f}")]
    else:
        cols += pc("latency") + ([("round p95 (s)", g("round_p95_s"))] if mode == "burst" else [])
    cols += [("RTFx", g("rtfx", ".1f")), ("WER", g("wer", ".2%")), ("match", g("match", ".1%")),
             ("batch", _batch), ("status", lambda lv: lv["status"])]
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
