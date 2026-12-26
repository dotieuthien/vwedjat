# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""ASR accuracy and capacity of a running server, through /v1/audio/transcriptions or
the realtime WebSocket.

    vwedjat serve --model models/zipformer-en --enable-metrics

    # streaming: how many continuous live streams the server keeps up with (300 s measured a
    # level, after 15 s of warm-up)
    python -m benchmarks --mode realtime --concurrency 64,128,256,512
    # offline, burst: N files at once, round after round; each length, then the set as it is
    python -m benchmarks --mode burst --lengths 5,10,15,30,mixed --concurrency 8,16,32,64
    # offline, sustain: N users behind a VAD (speech half of the time), or Poisson arrivals
    # as sglang.bench_serving
    python -m benchmarks --mode sustain --concurrency 64,128,256 --speech-ratio 0.5
    python -m benchmarks --mode sustain --request-rate 2,4,8,16 --max-concurrency 256
    # accuracy and the alone/in-a-batch match, N requests always in flight
    python -m benchmarks --concurrency 1,8,32
    # streaming models: whole files, live sessions, and live sessions next to whole files
    python -m benchmarks --mode suite --concurrency 8,16,32,64
    python -m benchmarks --mode suite --quick   # the same tables in about 3 minutes

Per level: every latency at p50/p90/p95/p99 (realtime: first text and final text, the gaps
between partials, the handshake; burst: latency and round time; sustain: delay, latency and
the wait at the client), RTF, RTFx (seconds of audio done per second), requests per second,
corpus WER, the share of texts equal to the same sample transcribed alone, failures,
rejections, retries and protocol violations apart; continuous realtime: the audio asked
for, sent (from the packets that went out) and, when the server reports it, processed;
the streams sending audio, the WebSockets open and the streams awaiting their final text
(mean, min, max); each packet's lag split into the client's and the server's part, and the
client event loop's lag; sustain: requests and audio offered and done, the requests in
flight and the backlog; from a vwedjat server with --enable-metrics, each stage's batch
size, busy share, queue and running requests, and the audio it received. The warm-up is
left out of all of it but the first text, which comes during it, and the final text.

A level is PASS, FAIL or INVALID. It passes with no failed request, at most --max-reject
rejected, the P95 of each of its latencies within its SLA (--sla, 1 s, or --sla-first-text,
--sla-final, --sla-latency, --sla-delay: realtime first text and final text, burst and
closed latency, sustain delay), no backlog that keeps growing over --trend-windows parts of
the measured time (sustain: requests due and not answered; realtime sessions: finals
awaited; continuous: the processing lag or backlog the server reports), and a WER gate that
does not fail: on --wer-sample streams or samples of the level, the WER at most
--max-wer-delta above the same audio sent alone (stored in wer-baseline.json next to the
output); it reports the share of the level's words it covers, and is partial or unverified
without baselines. Continuous realtime also needs every stream open before the
level starts, --min-fulfillment of the audio asked for sent, and at most --max-late-share
of the packets held by the server's socket over --late-ms (backpressure), and no stream left
behind, whatever the P95: a final text so late that the stream was done slower than
--min-fulfillment of its pace, speech that came back empty, or all of a stream's text
coming with its final one while others got theirs as they spoke. It is INVALID when
the client was the bottleneck: more than --max-late-share of its packets over --late-ms late
through its own event loop, the loop's P99 lag past --late-ms, its own open-file limit, or
too little audio sent with no sign of why; such a level says nothing about the server. The
processing is verified by the server's own reports (--progress): events that say how far
each stream is through the model (vwedjat sends them to a stream opened with
?progress=true), from which the processing lag is read at every packet sent, and the
processed counter of its metrics, when they are the benchmarked model's (--metrics-model).
A stream done slower than --min-fulfillment of its pace fails the level (behind), and the
worst stream's P95 lag has an SLA (--sla-lag); with too few streams reporting
(--min-progress-coverage) it is partial or unverified, and without any report only each
stream's final text verifies it (final-only). Of the metrics
only the processed counter verifies: the audio received does not, nor a backlog of 0; a
backlog that grows fails the level. Two sources that disagree verify nothing (conflict).
Observed, estimated and verified processed audio are kept apart.
Realtime protocol violations (partials that do not add up to the final text) are reported,
not failed.

A sweep stops after a level with failures, a P95 past --stop x its SLA, an INVALID one or
one whose streams did not all open; then --refine adds levels halfway between the last
passing level and the first one that failed or was INVALID. The capacity is the largest
level that passes with every level below it that is not INVALID, in streams, users,
requests in flight or requests a second, with what was measured there; with no level
failed it is a lower bound. For continuous streams that is the client-side SLA capacity;
the verified processing capacity is the largest of its levels the server's reports
verified, null without them; and the processing capacity is the largest level the server
kept up with whatever the latency SLAs say (its reports verified it and nothing else
failed), refined the same way, with the peak verified throughput and the lowest level's
latencies. See benchmarks/load.py for the modes.

Writes <out>/results.json and <out>/requests.jsonl; exits 1 when a request failed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from benchmarks import baseline, datasets, report, server, wer
from benchmarks.datasets import DATASETS, Sample
from benchmarks.load import LATE_S, Client
from benchmarks.report import FAIL, INVALID, PASS

try:
    import resource
except ImportError:  # Windows
    resource = None


def cpu_s() -> float:
    if resource is None:
        return 0.0
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


@dataclass
class Series:
    """Levels swept together: one profile of a mode, or one table of the suite."""
    table: str | None
    mode: str
    profile: str | None
    samples: list[Sample]
    levels: list[tuple]  # (users, rate or in flight; files next to them or None)
    refine: bool
    alone: dict | None = None


def numbers(text: str, kind=int) -> list:
    out = [kind(x) for x in text.split(",")]
    if any(not x > 0 for x in out):
        raise ValueError(text)
    return out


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


def measured_at(lv: dict) -> dict:
    """What the client measured at a level, as opposed to the level asked for: streams, users
    and requests a second are not the same unit, nor is asked the same as done, nor sent the
    same as processed. Missing numbers are None, never 0."""
    if lv.get("workload") == "continuous":
        st, p, v = lv.get("streams") or {}, lv.get("processing") or {}, lv.get("verification") or {}
        observed = p.get("observed_audio_per_s")
        if observed is None:  # the server's counter, when its events said nothing
            observed = lv.get("server_processed_audio_per_s")
        return dict(target_streams=lv.get("concurrency"), active_audio_streams=(st.get("active_audio") or {}).get("mean"),
                    offered_audio_per_s=lv.get("offered_audio_per_s"), fulfillment=lv.get("fulfillment"),
                    observed_processed_audio_per_s=observed,
                    server_counter_audio_per_s=lv.get("server_processed_audio_per_s"),
                    verified_processed_audio_per_s=lv.get("rtfx") if v.get("status") == "verified" else None,
                    processing_verification=v.get("status"), processing_stream_coverage=p.get("stream_coverage"),
                    worst_stream_lag_p95_s=p.get("stream_lag_p95_max_s"))
    if lv.get("mode") == "sustain":
        return dict(in_flight_mean=(lv.get("in_flight") or {}).get("mean"), offered_rps=lv.get("offered_rps"),
                    achieved_rps=lv.get("requests_per_s"), offered_audio_per_s=lv.get("offered_audio_per_s"),
                    processed_audio_per_s=lv.get("rtfx"))
    return dict(requests_per_s=lv.get("requests_per_s"), rtfx=lv.get("rtfx"))


def verified_capacity(measured: dict) -> float | None:
    """The largest level that passes, with every level below it that is not INVALID, and
    whose processing the server's own reports verified: a finite throughput of at least
    min_fulfillment of all the audio asked for. None when none was."""
    best = None
    for n in sorted(measured):
        lv = measured[n]
        if lv["status"] == FAIL:
            break
        done, asked = lv.get("rtfx"), lv.get("target_audio_per_s")
        if (lv["status"] == PASS and (lv.get("verification") or {}).get("status") == "verified"
                and done is not None and asked is not None and math.isfinite(done) and math.isfinite(asked)
                and done >= lv.get("min_fulfillment", report.MIN_FULFILLMENT) * asked - 1e-9):
            best = n
    return best


def capacity_lines(b: dict, unit: str, mode: str, continuous: bool) -> list[str]:
    """The capacity of a sweep in words: what passed, what was measured there, and how far
    the processing and the WER were verified."""
    cap, hi, limit = b.get("capacity"), b.get("first_fail"), b.get("client_limit")
    one = lambda x: unit if x != 1 else unit.rstrip("s")  # noqa: E731
    f = lambda x, fmt: "-" if x is None else format(x, fmt)  # noqa: E731
    trend = " and no growing backlog" if mode in ("realtime", "sustain") else ""
    what = (" (client-side: every P95 within its SLA, the audio sent, the final texts in time)"  # its backlog: below
            if continuous else f" with every P{report.GATE_PCT} within its SLA{trend}")
    line = f"{cap:g} {one(cap)}{what}" if cap is not None else "no level passed"
    if hi is not None:
        line += f"; {hi:g} {one(hi)} failed"
    if limit is not None and (hi is None or limit < hi):
        line += (f"; the client could not keep up from {limit:g} {one(limit)}"
                 + (", so the server takes at least this many" if cap is not None else ", so this client measured nothing")
                 + (": run the client on more cores or machines to go higher" if hi is None else ""))
    elif cap is not None and hi is None:
        line += "; no level failed, so this is a lower bound: the server may take more"
    out = [line]
    m = b.get("measured") or {}
    if m:
        if continuous:
            out.append(f"  measured there: {f(m['active_audio_streams'], '.1f')} streams sending audio of "
                       f"{m['target_streams']} asked, {f(m['offered_audio_per_s'], '.1f')} s of audio a second sent "
                       f"({f(m['fulfillment'], '.1%')}); processed: observed {f(m['observed_processed_audio_per_s'], '.1f')}"
                       f", verified {f(m['verified_processed_audio_per_s'], '.1f')} s/s")
        else:
            out.append("  measured there: " + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in m.items()
                                                         if v is not None))
    if continuous:
        v, vc = b.get("processing_verification") or "-", b.get("verified_processing_capacity")
        out.append(f"  processing: {v}" + (
            f" ({report.FINAL_ONLY})" if v == "final-only" else
            f" (the server's reports cover {f(m.get('processing_stream_coverage'), '.0%')} of the streams)"
            if m.get("processing_stream_coverage") is not None and v in ("partial", "unverified") else
            " (one source verifies it, another contradicts it)" if v == "conflict" else "")
            + f"; verified processing capacity: {'none' if vc is None else f'{vc:g} {one(vc)}'}")
        if v != "verified" and cap is not None:
            out.append(f"  so: the client sent {cap:g} streams' audio and got their final texts in time; that the "
                       "server processed them as they ran is not verified")
        pc, pf = b.get("processing_capacity"), b.get("processing_first_fail")
        out.append("  keeps up, whatever the latency SLAs: "
                   + (f"{pc:g} {one(pc)} verified by the server's own reports" if pc is not None else
                      "no level verified" + ("" if pf is not None else ": the server reports no processed audio, or too little"))
                   + (f"; not from {pf:g} {one(pf)}" if pf is not None else
                      "; no level fell behind, so it may take more" if pc is not None else "")
                   + (f"; peak {b['peak_verified_audio_per_s']:.1f} s of audio a second verified"
                      if b.get("peak_verified_audio_per_s") is not None else ""))
    base = b.get("baseline") or {}
    if base:
        out.append(f"  alone ({base['level']:g} {one(base['level'])}): " + ", ".join(
            f"{name} P50 {f(base.get(k + 'p50_s'), '.3f')} / P95 {f(base.get(k + 'p95_s'), '.3f')} s"
            for name, k in (("first text", "first_text_"), ("final text" if mode == "realtime" else "latency", ""),
                            ("processing lag", "processing_lag_")) if base.get(k + "p50_s") is not None))
    w = b.get("wer_verification") or {}
    if w:
        cov = w.get("word_coverage")
        out.append(f"  WER gate: {w.get('status')}" + (
            f" on {w['matched_streams']} of {w['ids']} {'streams' if continuous else 'samples'} "
            f"({'-' if cov is None else format(cov, '.1%')} of the words; {w.get('scope')})"
            if w.get("matched_streams") else ""))
    return out


def processing_capacity_of(measured: dict) -> tuple:
    """(the largest level the server kept up with, the first it did not), by report.sustained():
    the latency SLAs left out, so a model whose first text is late at any load still has a
    breaking point to find. Levels nobody can judge (INVALID, unverified) are passed over."""
    lo = hi = None
    for n in sorted(measured):
        ok = report.sustained(measured[n])
        if ok:
            lo = n
        elif ok is False:
            hi = n
            break
    return lo, hi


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


def parse(argv: list[str] | None = None):
    """The options, checked before anything is loaded or sent: (parser, options, levels,
    SLAs by name, whether levels are request rates, the suite's tables, whether realtime is
    continuous)."""
    ap = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", help="served model name (default: the first of /v1/models)")
    ap.add_argument("--wait", type=float, default=120.0, help="seconds to wait for the server to answer")
    data = ap.add_argument_group("data")
    data.add_argument("--dataset", default="librispeech-clean", choices=sorted(datasets.DATASETS))
    data.add_argument("--max-samples", type=int)
    data.add_argument("--min-seconds", type=float, default=0.0)
    data.add_argument("--max-seconds", type=float, default=math.inf)
    data.add_argument("--shuffle", type=int, metavar="SEED", help="shuffle the set before --max-samples")
    data.add_argument("--language", help="sent with each request (default: the set's)")
    data.add_argument("--lengths",
                      help="closed, burst, sustain, realtime: profiles swept one after the other, each seconds (whole "
                           "utterances of the set joined to that length, +- --length-tolerance; as many samples as the "
                           "largest level) or mixed (the set as it is), e.g. 5,10,15,30,mixed")
    data.add_argument("--length-tolerance", type=float, default=0.25, help="seconds")
    load = ap.add_argument_group("load")
    load.add_argument("--mode", choices=["closed", "burst", "sustain", "realtime", "suite"], default="closed")
    load.add_argument("--concurrency", help="requests in flight (closed) or users, swept in order (default 1,8,32)")
    load.add_argument("--request-rate",
                      help="sustain: requests a second arriving as a Poisson process, swept in order in place of "
                           "--concurrency (inf: as fast as --max-concurrency lets)")
    load.add_argument("--max-concurrency", type=int,
                      help="sustain with --request-rate: requests in flight at most; the others wait at the client")
    load.add_argument("--quick", action="store_true",
                      help="suite, to compare two builds while working: 100 samples, files at 8 and 64 in flight, 1 and 32 "
                           "live sessions, --mixed-live next to 32 files, one sample a session; options given still count")
    load.add_argument("--repeats", type=int,
                      help="closed: passes over the set (default 3); burst: rounds (default 5); suite: default 1")
    load.add_argument("--live", help="suite: live sessions, swept in order (default: 1 and --concurrency)")
    load.add_argument("--uploads", help="suite: whole files in flight next to --mixed-live sessions (default 1,8,32)")
    load.add_argument("--mixed-live", type=int, default=16, help="suite: live sessions of the table with --uploads")
    load.add_argument("--tables", default="files,live,mixed",
                      help="suite: the tables to measure, e.g. mixed for a server whose other two are known")
    load.add_argument("--warmup-requests", type=int, help="closed: untimed requests before each level (default N)")
    load.add_argument("--duration", "--realtime-duration", dest="duration", type=float, default=300.0,
                      help="sustain, realtime: seconds measured per level, after the warm-up: a level lasts --warmup + "
                           "--duration (--realtime-duration: its old name)")
    load.add_argument("--warmup", type=float, default=15.0,
                      help="sustain, realtime: seconds before the measured time, not counted")
    load.add_argument("--seed", type=int, default=0,
                      help="users' start offsets, Poisson arrivals and the samples --lengths joins")
    load.add_argument("--timeout", type=float, default=900.0, help="per request, seconds")
    load.add_argument("--stream", action="store_true", help="closed, burst, sustain: ask for server-sent events")
    load.add_argument("--chunk-ms", type=float, default=100.0, help="realtime: audio per packet")
    load.add_argument("--pace", type=float, default=1.0, help="realtime: speed of the audio, x real time (0: no pause)")
    load.add_argument("--realtime-protocol", choices=["openai", "sglang"], default="openai",
                      help="realtime: the OpenAI transcription session, or SGLang-Omni's native session")
    load.add_argument("--realtime-workload", choices=["continuous", "sessions"], default="continuous",
                      help="realtime: continuous, one WebSocket per stream for the whole level, its audio a run of "
                           "utterances with no pause for text; sessions, a session per utterance, the next one once "
                           "the final text is in (session churn)")
    load.add_argument("--handshake-timeout", type=float, default=30.0,
                      help="continuous realtime: seconds for a stream's WebSocket and session to open")
    load.add_argument("--send-timeout", type=float, default=30.0,
                      help="continuous realtime: seconds a packet may wait for the socket before the stream fails")
    load.add_argument("--final-timeout", type=float, default=60.0,
                      help="continuous realtime: seconds from the commit to the final text before the stream fails")
    load.add_argument("--progress", choices=["auto", "events", "metrics", "none"], default="auto",
                      help="continuous realtime: where the server's processed audio is read: audio_end_ms in its "
                           "events, its Prometheus counters, whichever it has (auto), or nowhere; without any, only "
                           "the final text verifies the processing (final-only)")
    load.add_argument("--metrics-model",
                      help="the `model` label of the benchmarked model in the server's /metrics (default: its arch "
                           "in /v1/models, as vwedjat labels them, or the only label there)")
    load.add_argument("--speech-ratio", type=float, default=0.5,
                      help="sustain with --concurrency: the share of each user's time spent speaking, the rest "
                           "exponential silences between utterances, in (0, 1]; 1: no pause")
    gate = ap.add_argument_group("pass", f"a level passes with no failure, at most --max-reject rejected and the "
                                         f"P{report.GATE_PCT} of each of its latencies within its SLA")
    gate.add_argument("--sla", type=float, default=1.0, help="seconds, for every latency without its own")
    gate.add_argument("--sla-first-text", type=float, help="realtime: audio start -> first text")
    gate.add_argument("--sla-final", type=float, help="realtime: end of the audio (commit) -> final text")
    gate.add_argument("--sla-latency", type=float, help="burst, closed: send -> reply")
    gate.add_argument("--sla-delay", type=float, help="sustain: end of the utterance (or arrival) -> reply")
    gate.add_argument("--sla-lag", type=float,
                      help="continuous realtime, when the server reports its progress: seconds of audio sent and not "
                           "through the model yet, the P95 over the measured time of the worst stream")
    gate.add_argument("--max-reject", type=float, default=0.01)
    gate.add_argument("--min-fulfillment", type=float, default=report.MIN_FULFILLMENT,
                      help="continuous realtime: the share of the audio asked for (streams x pace x measured time) "
                           "that must go out; short of it the level fails (the server took less) or is INVALID (the "
                           "client sent less, or no sign of why)")
    gate.add_argument("--max-wer-delta", default=str(report.MAX_WER_DELTA),
                      help="WER may rise this much (absolute, 0.01 = 1 point) over the same audio sent alone; off: not "
                           "checked")
    gate.add_argument("--wer-sample", type=int, default=report.WER_SAMPLE,
                      help="per level, the streams (continuous: spread evenly over them) or distinct samples whose WER "
                           "is compared with the same audio sent alone, one at a time; the rest is not compared, and the "
                           "gate reports the share of the level's words it covers")
    gate.add_argument("--wer-baseline-pace", type=float, default=0.0,
                      help="realtime: the pace the baseline sends its audio alone at (0: as fast as the server takes "
                           "it; this assumes the text does not depend on the pace, 1 does not, at the cost of real time)")
    gate.add_argument("--wer-baseline-cache",
                      help="file of the baseline texts, kept across runs per server model, dataset and path (default: "
                           "wer-baseline.json next to the output folder; off: none)")
    gate.add_argument("--wer-baseline-refresh", action="store_true",
                      help="send this run's baselines again and replace the stored ones, after a change of checkpoint or "
                           "server that the served name does not show")
    gate.add_argument("--checkpoint-id",
                      help="names the served checkpoint (a revision, a file hash) in the baselines' identity, for a "
                           "server that does not: baselines are then reused for that checkpoint only")
    gate.add_argument("--min-progress-coverage", type=float, default=report.MIN_PROGRESS_COVERAGE,
                      help="continuous realtime: the share of the streams whose progress the server must report for "
                           "its processing to count as verified")
    gate.add_argument("--stop", type=float, default=5.0, help=f"stop a sweep once a P{report.GATE_PCT} > stop x its SLA")
    gate.add_argument("--refine", type=int, default=3,
                      help="levels added between the last passing and the first failing one, halving the gap (0: none)")
    gate.add_argument("--refine-resolution", type=float, default=0.05,
                      help="stop refining once the gap is at most this share of the passing level")
    gate.add_argument("--trend-windows", type=int, default=report.TREND_WINDOWS,
                      help="parts of a level's measured time a growing backlog is read over (sustain: requests due and "
                           "not answered; realtime: finals awaited); one that keeps growing fails the level")
    gate.add_argument("--late-ms", type=float, default=LATE_S * 1e3,
                      help="realtime: a packet is late when the client's event loop sent it this much after its audio "
                           "was spoken, and blocked when the server's socket held it this long; continuous: also the "
                           "event loop's P99 lag allowed")
    gate.add_argument("--max-late-share", type=float, default=report.MAX_LATE_SHARE,
                      help="realtime: past this share of late packets the client is the bottleneck (INVALID, neither "
                           "passed nor failed, and the sweep stops); past it of blocked ones, the server (FAIL)")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the first pass that transcribes every sample alone (no `match`)")
    ap.add_argument("--out", help="output folder (default bench-results/<model>/<dataset>-<mode>-<time>)")
    a = ap.parse_args(argv)
    if a.quick and a.mode != "suite":
        ap.error("--quick goes with --mode suite")
    tables = a.tables.split(",")
    if set(tables) - {"files", "live", "mixed"}:
        ap.error("--tables takes files, live and mixed")
    rate_mode = a.request_rate is not None
    if rate_mode and a.mode != "sustain":
        ap.error("--request-rate goes with --mode sustain")
    if rate_mode and a.concurrency is not None:
        ap.error("--request-rate replaces --concurrency: give one of them")
    if a.max_concurrency is not None and not rate_mode:
        ap.error("--max-concurrency goes with --request-rate")
    if a.lengths and a.mode == "suite":
        ap.error("--lengths does not go with --mode suite")
    if a.warmup < 0:
        ap.error("--warmup takes 0 or more")
    if a.trend_windows < 3:
        ap.error("--trend-windows takes 3 or more")
    if a.max_concurrency is not None and a.max_concurrency <= 0:
        ap.error("--max-concurrency takes a number above 0")
    positive = dict(duration=a.duration, chunk_ms=a.chunk_ms, late_ms=a.late_ms, sla=a.sla, timeout=a.timeout,
                    handshake_timeout=a.handshake_timeout, send_timeout=a.send_timeout, final_timeout=a.final_timeout,
                    stop=a.stop, refine_resolution=a.refine_resolution,
                    **{f"sla_{n}": getattr(a, f"sla_{n}") for n in report.SLAS if getattr(a, f"sla_{n}") is not None})
    for k, v in positive.items():
        if not v > 0:
            ap.error(f"--{k.replace('_', '-')} takes a number above 0, got {v:g}")
    for k in ("max_reject", "max_late_share"):
        if not 0 <= getattr(a, k) <= 1:
            ap.error(f"--{k.replace('_', '-')} is a share in [0, 1], got {getattr(a, k):g}")
    if a.wer_sample <= 0 or a.wer_baseline_pace < 0:
        ap.error("--wer-sample takes a number above 0, --wer-baseline-pace 0 or more")
    for k in ("speech_ratio", "min_fulfillment", "min_progress_coverage"):
        if not 0 < getattr(a, k) <= 1:
            ap.error(f"--{k.replace('_', '-')} is a share in (0, 1], got {getattr(a, k):g}")
    if a.pace < 0 or a.refine < 0 or a.length_tolerance < 0:
        ap.error("--pace, --refine and --length-tolerance take 0 or more")
    if a.max_wer_delta.lower() in ("off", "none"):
        a.max_wer_delta = None
    else:
        try:
            a.max_wer_delta = float(a.max_wer_delta)
        except ValueError:
            ap.error(f"--max-wer-delta takes a number or off, got {a.max_wer_delta!r}")
        if not a.max_wer_delta >= 0:
            ap.error("--max-wer-delta takes 0 or more, or off")
    continuous = a.mode == "realtime" and a.realtime_workload == "continuous"
    if continuous and a.pace == 0:
        ap.error("continuous realtime streams at the pace of speech: --pace above 0, or --realtime-workload sessions")
    if continuous and a.lengths:
        ap.error("--lengths does not go with continuous realtime (its streams are long runs of utterances); "
                 "use --realtime-workload sessions")
    quick = dict(concurrency="8,64", live="1,32", uploads="32", max_samples=100) if a.quick else {}
    for k, v in dict(dict(concurrency="1,8,32", uploads="1,8,32"), **quick).items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    try:
        levels = numbers(a.request_rate, float) if rate_mode else numbers(a.concurrency)
    except ValueError:
        ap.error("levels are positive numbers separated by commas")
    if rate_mode and math.isinf(max(levels)) and not a.max_concurrency:
        ap.error("--request-rate inf needs --max-concurrency")
    sla = {name: getattr(a, f"sla_{name}") if getattr(a, f"sla_{name}") is not None else a.sla for name in report.SLAS}
    return ap, a, levels, sla, rate_mode, tables, continuous


def main(argv: list[str] | None = None) -> int:
    ap, a, levels, sla, rate_mode, tables, continuous = parse(argv)
    info, deadline = server.models(a.base_url), time.monotonic() + a.wait
    while info is None and time.monotonic() < deadline:  # a server that is still loading
        time.sleep(0.5)
        info = server.models(a.base_url)
    if a.model is None:
        if not info or not info.get("data"):
            ap.error(f"no model listed at {a.base_url}/v1/models; pass --model")
        a.model = info["data"][0]["id"]
    repeats = a.repeats or (5 if a.mode == "burst" else 1 if a.mode == "suite" else 3)
    language = a.language or datasets.DATASETS[a.dataset].language
    out = Path(a.out or f"bench-results/{a.model.replace('/', '_')}/{a.dataset}-{a.mode}-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    samples = datasets.load(a.dataset, max_samples=a.max_samples, min_seconds=a.min_seconds,
                            max_seconds=a.max_seconds, seed=a.shuffle)
    refs = {s.id: s.text for s in samples}
    secs = [s.seconds for s in samples]
    print(f"{a.dataset}: {len(samples)} samples, {min(secs):.1f}-{max(secs):.1f} s (mean {sum(secs) / len(secs):.1f} s); "
          f"{a.model} at {a.base_url}; mode {a.mode}", flush=True)

    # the sample profiles: the set as it is, or whole utterances joined to each length
    profiles: list[tuple[str | None, list[Sample]]] = [(None, samples)]
    if a.lengths:
        count = (a.max_concurrency or 256) if rate_mode else max(levels)
        profiles = []
        for x in a.lengths.split(","):
            if x == "mixed":
                profiles.append(("mixed", samples))
                continue
            target = float(x)
            made = datasets.uniform(samples, target, count, a.length_tolerance, a.seed)
            refs.update({s.id: s.text for s in made})
            whole = sum("+" not in s.id for s in made)
            print(f"{target:g} s: {len(made)} samples of {target:g} +- {a.length_tolerance:g} s, {whole} of them one "
                  f"utterance, the others joined (seed {a.seed})", flush=True)
            profiles.append((f"{target:g}s", made))

    client = Client(a.base_url, a.model, language, a.timeout, a.stream, a.realtime_protocol, a.late_ms / 1e3,
                    progress=continuous and a.progress in ("auto", "events"))
    total = a.warmup + a.duration  # a level: the warm-up, then the measured time
    gated = [n for n in report.SLAS if a.mode == "suite" or n in {g for g, _ in report.gates(a.mode)}]
    per_level = {"realtime": (f"{a.duration:g} s measured after {a.warmup:g} s of warm-up"
                              + (f"; streams open first, then start over the warm-up; commit at the end, "
                                 f"{a.final_timeout:g} s for the final text" if continuous else "")),
                 "sustain": f"{a.duration:g} s measured after {a.warmup:g} s of warm-up",
                 "burst": f"{repeats} rounds after 2 warm-up rounds",
                 "closed": f"{repeats} passes over the samples"}.get(a.mode, "one pass over the samples")
    print(report.config_block(dict(
        server=a.base_url, model=a.model, mode=a.mode, protocol=a.realtime_protocol if a.mode in ("realtime", "suite") else "http",
        dataset=f"{a.dataset}: {len(samples)} distinct samples, {min(secs):.1f}-{max(secs):.1f} s",
        profiles=", ".join(p for p, _ in profiles) if a.lengths else "the set as it is",
        levels=(f"{a.request_rate} req/s (Poisson){f', at most {a.max_concurrency} in flight' if a.max_concurrency else ''}"
                if rate_mode else a.concurrency),
        workload=(f"{a.realtime_workload}" if a.mode == "realtime" else
                  f"VAD: speech {a.speech_ratio:g} of each user's time" if a.mode == "sustain" and not rate_mode else "-"),
        pace=f"{a.pace:g}x speech, {a.chunk_ms:g} ms packets" if a.mode in ("realtime", "suite") else "-",
        per_level=per_level,
        pass_rule=(f"no failure, <= {a.max_reject:.1%} rejected, P{report.GATE_PCT} "
                   + ", ".join(f"{report.SLAS[n]} <= {sla[n]:g} s" for n in gated)
                   + (f", no backlog growing over {a.trend_windows} windows" if a.mode in ("realtime", "sustain") else "")
                   + (f", >= {a.min_fulfillment:.0%} of the audio sent, <= {a.max_late_share:.1%} packets blocked "
                      f"by the server" if continuous else "")
                   + (f", WER at most +{a.max_wer_delta * 100:g} points over the same audio alone, on {a.wer_sample} sampled"
                      if a.max_wer_delta is not None else "")),
        invalid=(f"more than {a.max_late_share:.1%} of the packets sent over {a.late_ms:g} ms late by the client"
                 + (f", or its event loop's P99 lag over {a.late_ms:g} ms" if continuous else "")
                 if a.mode in ("realtime", "suite") else "-"),
        progress=(f"{a.progress}; verified when the server reports it for {a.min_progress_coverage:.0%} of the streams "
                  f"and every one of them keeps {a.min_fulfillment:.0%} of its pace" if continuous else "-"),
        sweep=f"stop past {a.stop:g} x an SLA; refine {a.refine} levels" if a.mode != "suite" else f"stop past {a.stop:g} x an SLA",
        out=str(out))), flush=True)

    if a.mode == "suite":
        live_levels = [int(x) for x in a.live.split(",")] if a.live else [1] + levels
        series = [Series("files", "closed", None, samples, [(n, None) for n in levels], False),
                  Series("live", "realtime", None, samples, [(n, None) for n in live_levels], False),
                  Series("mixed", "realtime", None, samples,
                         [(a.mixed_live, u) for u in [0] + [int(x) for x in a.uploads.split(",")]], False)]
        series = [s for s in series if s.table in tables]
    else:
        series = [Series(None, a.mode, p, ss, [(n, None) for n in levels], a.refine > 0) for p, ss in profiles]
    # enough samples, before anything runs: burst users and realtime streams and sessions at
    # once need a sample each; sustain users only send the same one now and then
    for s in series:
        users = max(n for n, _ in s.levels)
        if s.mode == "closed" or rate_mode or users <= len(s.samples):
            continue
        what = f"{users} {'streams' if s.mode == 'realtime' else 'users'} but {len(s.samples)} samples" + (
            f" ({s.profile})" if s.profile else "")
        if s.mode in ("burst", "realtime") and not s.table:
            ap.error(f"{what}: raise --max-samples, widen the duration range or lower --concurrency")
        print(f"warning: {what}: raise --max-samples or widen the duration range, or users send the same sample at once",
              file=sys.stderr, flush=True)

    results = dict(
        options=vars(a), sla=sla,
        dataset=dict(name=a.dataset, **vars(datasets.DATASETS[a.dataset]), samples=len(samples),
                     seconds_min=min(secs), seconds_max=max(secs), seconds_mean=sum(secs) / len(secs)),
        server=info, client=dict(host=platform.node(), python=platform.python_version(), commit=_commit()),
        levels=[])

    # the WER baselines: the texts of streams and samples sent alone, see baseline.py
    cache_path = (None if (a.wer_baseline_cache or "").lower() == "off"
                  else Path(a.wer_baseline_cache) if a.wer_baseline_cache else out.parent / "wer-baseline.json")
    try:
        baselines = baseline.Cache(cache_path, a.wer_baseline_refresh)
    except ValueError as e:
        ap.error(str(e))
    details = server.models(a.base_url, "/model_info")
    identity = baseline.model_identity(a.model, info, details if isinstance(details, dict) else None, a.checkpoint_id)
    results["wer_baseline"] = dict(cache=str(cache_path) if cache_path else None, schema=baseline.SCHEMA, model=identity,
                                   reused=0, sent=0)
    if a.max_wer_delta is not None and cache_path:
        if baselines.ignored:
            print(f"WER baselines in {cache_path} not used: {baselines.ignored}", flush=True)
        if not identity["checkpoint_known"]:
            print("WER baselines: the server does not name its checkpoint, so stored ones are reused by served name and "
                  "description only; after changing the checkpoint or the server, pass --wer-baseline-refresh, or name "
                  "it with --checkpoint-id", flush=True)

    def baseline_key(**path) -> str:
        spec = DATASETS[a.dataset]
        return baseline.key(identity, a.base_url, dict(name=a.dataset, repo=spec.repo, revision=spec.revision,
                                                       split=spec.split, config=spec.config), language, path)

    def reference(s: Series) -> None:
        """Every sample alone, one at a time: the texts `match` compares with."""
        rows = asyncio.run(Client(a.base_url, a.model, language, a.timeout).closed(s.samples, 1, 1, warmup=1))
        report.score_rows(rows, refs, None)
        s.alone = {r["id"]: r["text"] for r in rows if r["ok"]}
        if not a.stream:  # the same request alone: the WER baseline of the HTTP levels
            baselines.texts(baseline_key(endpoint="transcriptions", stream=False)).update(s.alone)
            if a.max_wer_delta is not None:
                baselines.save()
        lv = report.summarize("closed", 1, rows, sla=sla, max_reject=a.max_reject)
        summary = {k: lv[k] for k in ("ok", "failed", "wer", "wer_below_50", "p50_s", "p90_s", "p95_s", "p99_s", "rtfx")}
        if s.profile:
            results.setdefault("alone_by_profile", {})[s.profile] = summary
        else:
            results["alone"] = summary
        print(f"alone{f' ({s.profile})' if s.profile else ''}: {lv['ok']}/{len(s.samples)} ok, WER {lv['wer']:.2%}, "
              f"latency P50 {report._f(lv['p50_s'], '.3f')} s, RTFx {lv['rtfx']:.1f}", flush=True)

    unit = "req/s" if rate_mode else "in flight" if a.mode == "closed" else "streams" if continuous else "users"
    failed, first_alone, capacity, bounds = False, {}, {}, {}
    with server.GpuMonitor() as gpu, server.Monitor(a.base_url, cpu_s) as mon, (out / "requests.jsonl").open("w") as f:
        mon.model = server.model_label(info, a.model, server.scrape(a.base_url), a.metrics_model)
        results["server_metrics"] = mon.model
        if mon.metrics:
            print(f"server metrics: {mon.model['status']}: {mon.model['note']}", flush=True)

        def wer_baseline(s: Series, mode: str, rows: list[dict], made) -> tuple[dict, list]:
            """The level's WER sample (report.wer_sample()) and, for each sampled stream or
            sample, the word edits of the same audio sent alone, one at a time, the same
            way: the stored text, or sent now and stored."""
            planned = report.wer_sample(rows, a.wer_sample)
            path = (dict(endpoint="realtime", session="continuous" if made is not None else "utterance",
                         protocol=a.realtime_protocol, chunk_ms=a.chunk_ms, pace=a.wer_baseline_pace)
                    if mode == "realtime" else dict(endpoint="transcriptions", stream=a.stream))
            store = baselines.texts(baseline_key(**path))
            by_id = {x.id: x for x in made} if made is not None else {x.id: x for x in s.samples}
            todo = [i for i in planned if i not in store and i in by_id]
            if todo:
                print(f"WER baseline: {len(todo)} of the {len(planned)} sampled {'streams' if made else 'samples'} "
                      "alone, one at a time", flush=True)
            alone = Client(a.base_url, a.model, language, a.timeout, a.stream, a.realtime_protocol, a.late_ms / 1e3)
            for i in todo:
                x = by_id[i]
                if made is not None:
                    r = asyncio.run(alone.realtime_continuous([x], total, 0.0, a.chunk_ms, a.wer_baseline_pace,
                                                              a.seed, a.handshake_timeout, a.final_timeout,
                                                              a.send_timeout))[0]
                elif mode == "realtime":
                    r = asyncio.run(alone.realtime([x], 1, 1, 0, a.chunk_ms, a.wer_baseline_pace))[0]
                else:
                    r = asyncio.run(alone.closed([x], 1, 1, 0))[0]
                if r["ok"]:
                    store[i] = r["text"]
                else:
                    print(f"  WER baseline of {i} failed: {r.get('error')}", file=sys.stderr, flush=True)
            results["wer_baseline"]["reused"] += len(planned) - len(todo)
            results["wer_baseline"]["sent"] += len(todo)
            if todo:
                baselines.save()
            base = {}
            for i in planned:
                e = wer.score(refs[i], store[i]) if i in store else None
                if e is not None:
                    base[i] = [e]
            return base, planned

        def run(s: Series, n, uploads) -> dict:
            nonlocal failed, first_alone
            made = None
            mode = s.mode
            live = s.samples[:max(4, n) if a.quick else 8 if n == 1 else 32 + 2 * n] if s.table in ("live", "mixed") else s.samples
            warm = a.warmup_requests if a.warmup_requests is not None else 0 if a.mode == "suite" else n
            client.window = None
            mon.reset()  # a level reads its own samples only: none is kept from the levels before
            gpu.reset()
            c0, t0, started_at = cpu_s(), time.perf_counter(), time.time()
            up = None
            if uploads is not None:
                rows, up_rows, window = asyncio.run(client.mixed(live, s.samples, n, uploads, repeats, warm, a.chunk_ms, a.pace))
                up = report.uploads(uploads, up_rows, window)
                client.window = window
            elif mode == "closed":
                rows = asyncio.run(client.closed(s.samples, n, repeats, warm))
            elif mode == "burst":
                rows = asyncio.run(client.burst(s.samples, n, repeats))
            elif mode == "realtime" and s.table:  # the suite: a pass over the samples
                rows = asyncio.run(client.realtime(live, n, repeats, warm, a.chunk_ms, a.pace))
            elif mode == "realtime" and continuous:
                made = datasets.streams(s.samples, n, total * a.pace, a.warmup * a.pace, a.seed)
                refs.update({x.id: x.text for x in made})
                longest = max(x.seconds for x in s.samples) / a.pace
                rows = asyncio.run(client.realtime_continuous(
                    made, total, a.warmup, a.chunk_ms, a.pace, a.seed, a.handshake_timeout, a.final_timeout,
                    a.send_timeout, session_s=a.handshake_timeout + total + longest + a.final_timeout + 15))
                if a.progress in ("none", "metrics"):
                    for r in rows:
                        r["_progress"] = []
            elif mode == "realtime":
                rows = asyncio.run(client.realtime_for(s.samples, n, total, a.warmup, a.chunk_ms, a.pace, a.seed))
            elif rate_mode:
                rows = asyncio.run(client.poisson(s.samples, n, total, a.warmup, a.seed, a.max_concurrency))
            else:
                rows = asyncio.run(client.sustain(s.samples, n, total, a.warmup, a.seed, a.speech_ratio))
            t1, c1 = time.perf_counter(), cpu_s()
            lo, hi = client.window or (t0, t1)

            report.score_rows(rows, refs, s.alone if mode == "closed" else None)
            level = report.summarize(mode, a.max_concurrency if rate_mode else n, rows, sla=sla, max_reject=a.max_reject,
                                     rate=n if rate_mode else None, max_late_share=a.max_late_share,
                                     windows=a.trend_windows, min_fulfillment=a.min_fulfillment,
                                     late_s=a.late_ms / 1e3, loop_lag=client.loop_lag if continuous else None,
                                     min_progress_coverage=a.min_progress_coverage)
            client.loop_lag = None
            if rate_mode:
                level["request_rate"] = n
            seen = mon.between(lo, hi, a.trend_windows) or {}
            # the server, the GPU and the client's CPU over the measured window, warm-up left out
            level.update(started_at=started_at, ended_at=time.time(), server=seen.get("server"), gpu=gpu.between(lo, hi),
                         client_cpu_cores=seen.get("cpu_cores", (c1 - c0) / (t1 - t0)))
            if mode == "realtime" and continuous:
                if a.progress in ("auto", "metrics"):
                    report.verify_metrics(level, seen.get("server"), a.min_fulfillment, a.trend_windows,
                                          a.min_progress_coverage)
                if a.progress in ("events", "metrics") and a.progress not in level["verification"]["sources"]:
                    level["verification"]["note"] = (f"--progress {a.progress}, but the server reported no processed "
                                                     "audio there: " + report.FINAL_ONLY)
            # the WER against the same audio alone, on a sample of the level
            if a.max_wer_delta is None:
                report.wer_gate(level, rows, {}, [], None)
            else:
                base, planned = wer_baseline(s, mode, rows, made if mode == "realtime" and continuous else None)
                report.wer_gate(level, rows, base, planned, a.max_wer_delta)
            for k, v in (("table", s.table), ("profile", s.profile)):
                if v:
                    level[k] = v
            if up is not None:
                level["uploads"] = up
                firsts = {r["id"]: r["first_text_s"] for r in rows if r["ok"] and r.get("first_text_s") is not None}
                if uploads == 0:
                    first_alone = firsts
                later = [t - first_alone[i] for i, t in firsts.items() if i in first_alone]
                level["first_text_later_p50_s"] = report.q(later, 50) if uploads else None
            results["levels"].append(level)
            for r in rows:
                for k in [k for k in r if k.startswith("_")]:  # raw packet timings: only the level's numbers need them
                    del r[k]
                f.write(dump(dict(r, concurrency=n, ref_text=refs[r["id"]],
                                  **{k: level[k] for k in ("table", "profile") if k in level},
                                  **({"uploads": uploads} if uploads is not None else {}))) + "\n")
            (out / "results.json").write_text(dump(results, indent=2))

            print(report.level_block(mode, n, level, uploads), flush=True)
            if level["errors"]:
                print(f"  errors: {level['errors']}", flush=True)
            if level.get("violations"):
                print(f"  {level['violations']} protocol violations, see requests.jsonl", flush=True)
            if up and up["failed"]:
                print(f"  {up['failed']} of the files next to the sessions failed", flush=True)
            failed |= level["failed"] > 0 or bool(up and up["failed"])
            return level

        def too_far(lv) -> str | None:
            """Why the sweep stops after this level, or None."""
            if lv.get("not_run"):
                return f"not every stream opened at {report._level_name(lv)}: higher levels would not either"
            if lv["status"] == INVALID:
                return (f"the client could not keep up at {report._level_name(lv)} ({lv['client_cpu_cores']:.2f} cores): "
                        "higher levels would measure the client, not the server")
            p95 = lambda k: lv.get(k) if lv.get(k) is not None else math.inf  # noqa: E731
            if (lv["failed"] > 0 or lv["reject_rate"] > 0.5
                    or any(p95(k) > a.stop * sla[g] for g, k in report.gates(lv["mode"]))):
                return (f"{report._level_name(lv)} failed, was mostly rejected, or a P{report.GATE_PCT} is past "
                        f"{a.stop:g} x its SLA")
            return None

        for s in series:
            if s.mode == "closed" and not a.no_reference:
                reference(s)
            measured = {}
            for n, uploads in s.levels:
                lv = run(s, n, uploads)
                measured[n] = lv
                why = too_far(lv)
                if why:
                    print(f"stop: {why}", flush=True)
                    break  # the other tables and profiles still run
            if s.table:  # the suite has no capacity
                continue
            # the capacity: the largest level that passes with every valid level below it; refined
            # towards the first level that failed, or the first the client could not measure
            for _ in range(a.refine if s.refine else 0):
                lo, hi, limit = capacity_of(measured)
                m = next_refine(lo, min((x for x in (hi, limit) if x is not None), default=None), a.refine_resolution)
                if m is None:
                    break
                print(f"refine: between {lo:g} and {min(x for x in (hi, limit) if x is not None):g}", flush=True)
                lv = run(s, m, None)
                lv["refined"] = True
                measured[m] = lv
            # and, apart from the latency SLAs: the largest level the server kept up with
            for _ in range(a.refine if s.refine and continuous else 0):
                m = next_refine(*processing_capacity_of(measured), a.refine_resolution)
                if m is None or m in measured:
                    break
                print(f"refine (processing): {m:g}", flush=True)
                lv = run(s, m, None)
                lv["refined"] = True
                measured[m] = lv
            lo, hi, limit = capacity_of(measured)
            pc, pf = processing_capacity_of(measured) if continuous else (None, None)
            first = measured[min(measured)]
            capacity[s.profile or "all"] = lo
            at = measured.get(lo) or {}
            wg = at.get("wer_gate") or {}
            bounds[s.profile or "all"] = dict(
                capacity=lo, unit=unit, first_fail=hi, client_limit=limit,
                # no level failed: the server takes at least this much, maybe more
                lower_bound=lo is not None and hi is None,
                # continuous: passing the client's checks is not the server's processing verified
                client_sla_capacity=lo if continuous else None,
                verified_processing_capacity=verified_capacity(measured) if continuous else None,
                # whatever the latency SLAs: the largest level the server's reports show it kept up with
                processing_capacity=pc, processing_first_fail=pf,
                peak_verified_audio_per_s=max((lv["rtfx"] for lv in measured.values() if continuous and lv.get("rtfx")),
                                              default=None),
                # the lowest level: the latencies of the model itself, before any load
                baseline=dict(level=min(measured), **{f"{name}p{p}_s": first.get(f"{name}p{p}_s") for p in (50, 95)
                                                      for name in ("", "first_text_", "processing_lag_")}),
                processing_verification=(at.get("verification") or {}).get("status") if continuous else None,
                wer_verification={k: wg.get(k) for k in ("status", "scope", "matched_streams", "ids", "word_coverage",
                                                         "delta")} if wg else None,
                measured=measured_at(at) if at else None)

    results["capacity"], results["capacity_bounds"] = capacity, bounds
    if len(capacity) == 1:
        results["max_concurrency_passed"] = next(iter(capacity.values()))
    (out / "results.json").write_text(dump(results, indent=2))
    print()
    if a.mode == "suite":
        print(report.suite_tables(results["levels"], results.get("alone")))
        print(f"\nresults: {out}")
        return 1 if failed else 0
    for s in series:
        lvs = sorted((lv for lv in results["levels"] if lv.get("profile") == s.profile),
                     key=lambda lv: lv["request_rate"] if rate_mode else lv["concurrency"])
        if s.profile:
            print(f"{s.profile}:")
        print(report.table(lvs))
        b = bounds.get(s.profile or "all", {})
        line = "\n".join(capacity_lines(b, unit, a.mode, continuous))
        print(f"capacity{f' ({s.profile})' if s.profile else ''}: {line}\n")
    print(f"results: {out}")
    return 1 if failed else 0


def dump(x, indent=None) -> str:
    """Standard JSON: no Infinity or NaN (an infinite rate is "inf")."""
    return json.dumps(report.jsonable(x), indent=indent, ensure_ascii=False, default=str, allow_nan=False)


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
