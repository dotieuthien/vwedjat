# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""ASR accuracy and capacity of a running server, through /v1/audio/transcriptions or
the realtime WebSocket.

    vwedjat serve --model models/zipformer-en --enable-metrics

    # streaming: how many live streams the server keeps up with (300 s a level, 15 s warm-up)
    python -m benchmarks --mode realtime --concurrency 64,128,256,512
    # offline, burst: N files at once, round after round; each length, then the set as it is
    python -m benchmarks --mode burst --lengths 5,10,15,30,mixed --concurrency 8,16,32,64
    # offline, sustain: N users talking without a pause, or Poisson arrivals as sglang.bench_serving
    python -m benchmarks --mode sustain --concurrency 64,128,256
    python -m benchmarks --mode sustain --request-rate 2,4,8,16 --max-concurrency 256
    # accuracy and the alone/in-a-batch match, N requests always in flight
    python -m benchmarks --concurrency 1,8,32
    # streaming models: whole files, live sessions, and live sessions next to whole files
    python -m benchmarks --mode suite --concurrency 8,16,32,64
    python -m benchmarks --mode suite --quick   # the same tables in about 3 minutes

Per level: every latency at p50/p90/p95/p99 (realtime: first text and final text, the gaps
between partials; burst: latency and round time; sustain: delay, latency and the wait at the
client), RTF, RTFx (seconds of audio done per second), requests per second, corpus WER, the
share of texts equal to the same sample transcribed alone, failures, rejections, retries
and protocol violations apart; realtime: against the users asked for, the WebSockets open,
the streams sending audio and the sessions awaiting their final text (mean, min, max), and
how late the client sent its packets; sustain: the backlog; from a vwedjat server with
--enable-metrics, each stage's batch size, busy share, queue and running requests. The
warm-up is left out of all of it.

A level is PASS, FAIL or INVALID. It passes with no failed request, at most --max-reject
rejected, the P95 of each of its latencies within its SLA (--sla, 1 s, or --sla-first-text,
--sla-final, --sla-latency, --sla-delay: realtime first text and final text, burst and
closed latency, sustain delay), and no backlog that keeps growing over --trend-windows parts
of the measured time (sustain: requests due and not answered; realtime: finals awaited),
which fails it even within the SLA. It is INVALID when the client sent more than
--max-late-share of its realtime packets over --late-ms late: the client could not keep the
pace of speech, so the level says nothing about the server. Realtime protocol violations
(partials that do not add up to the final text) are reported, not failed.

A sweep stops after a level with failures, a P95 past --stop x its SLA, or an INVALID one;
then --refine adds levels halfway between the last passing level and the first one that
failed or was INVALID. The capacity is the largest level that passes with every level below
it that is not INVALID. See benchmarks/load.py for the modes.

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

from benchmarks import datasets, report, server
from benchmarks.datasets import Sample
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


def main() -> int:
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
                      help="sustain, realtime: seconds per level, the warm-up included (--realtime-duration: its old name)")
    load.add_argument("--warmup", type=float, default=15.0, help="sustain, realtime: seconds not counted at the start")
    load.add_argument("--seed", type=int, default=0,
                      help="users' start offsets, Poisson arrivals and the samples --lengths joins")
    load.add_argument("--timeout", type=float, default=900.0, help="per request, seconds")
    load.add_argument("--stream", action="store_true", help="closed, burst, sustain: ask for server-sent events")
    load.add_argument("--chunk-ms", type=float, default=100.0, help="realtime: audio per packet")
    load.add_argument("--pace", type=float, default=1.0, help="realtime: speed of the audio, x real time (0: no pause)")
    load.add_argument("--realtime-protocol", choices=["openai", "sglang"], default="openai",
                      help="realtime: the OpenAI transcription session, or SGLang-Omni's native session")
    gate = ap.add_argument_group("pass", f"a level passes with no failure, at most --max-reject rejected and the "
                                         f"P{report.GATE_PCT} of each of its latencies within its SLA")
    gate.add_argument("--sla", type=float, default=1.0, help="seconds, for every latency without its own")
    gate.add_argument("--sla-first-text", type=float, help="realtime: audio start -> first text")
    gate.add_argument("--sla-final", type=float, help="realtime: end of the audio (commit) -> final text")
    gate.add_argument("--sla-latency", type=float, help="burst, closed: send -> reply")
    gate.add_argument("--sla-delay", type=float, help="sustain: end of the utterance (or arrival) -> reply")
    gate.add_argument("--max-reject", type=float, default=0.01)
    gate.add_argument("--stop", type=float, default=5.0, help=f"stop a sweep once a P{report.GATE_PCT} > stop x its SLA")
    gate.add_argument("--refine", type=int, default=3,
                      help="levels added between the last passing and the first failing one, halving the gap (0: none)")
    gate.add_argument("--refine-resolution", type=float, default=0.05,
                      help="stop refining once the gap is at most this share of the passing level")
    gate.add_argument("--trend-windows", type=int, default=report.TREND_WINDOWS,
                      help="parts of a level's measured time a growing backlog is read over (sustain: requests due and "
                           "not answered; realtime: finals awaited); one that keeps growing fails the level")
    gate.add_argument("--late-ms", type=float, default=LATE_S * 1e3,
                      help="realtime: a packet sent this much after its audio was spoken is late")
    gate.add_argument("--max-late-share", type=float, default=report.MAX_LATE_SHARE,
                      help="realtime: past this share of late packets the client is the bottleneck: the level is "
                           "INVALID, neither passed nor failed, and the sweep stops")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the first pass that transcribes every sample alone (no `match`)")
    ap.add_argument("--out", help="output folder (default bench-results/<model>/<dataset>-<mode>-<time>)")
    a = ap.parse_args()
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
    if not 0 <= a.warmup < a.duration:
        ap.error("--warmup must be shorter than --duration")
    if a.trend_windows < 3:
        ap.error("--trend-windows takes 3 or more")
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

    client = Client(a.base_url, a.model, language, a.timeout, a.stream, a.realtime_protocol, a.late_ms / 1e3)
    gated = [n for n in report.SLAS if a.mode == "suite" or n in {g for g, _ in report.gates(a.mode)}]
    per_level = {"realtime": f"{a.duration:g} s, the first {a.warmup:g} s not counted",
                 "sustain": f"{a.duration:g} s, the first {a.warmup:g} s not counted",
                 "burst": f"{repeats} rounds after 2 warm-up rounds",
                 "closed": f"{repeats} passes over the samples"}.get(a.mode, "one pass over the samples")
    print(report.config_block(dict(
        server=a.base_url, model=a.model, mode=a.mode, protocol=a.realtime_protocol if a.mode in ("realtime", "suite") else "http",
        dataset=f"{a.dataset}: {len(samples)} distinct samples, {min(secs):.1f}-{max(secs):.1f} s",
        profiles=", ".join(p for p, _ in profiles) if a.lengths else "the set as it is",
        levels=(f"{a.request_rate} req/s (Poisson){f', at most {a.max_concurrency} in flight' if a.max_concurrency else ''}"
                if rate_mode else a.concurrency),
        pace=f"{a.pace:g}x speech, {a.chunk_ms:g} ms packets" if a.mode in ("realtime", "suite") else "-",
        per_level=per_level,
        pass_rule=(f"no failure, <= {a.max_reject:.1%} rejected, P{report.GATE_PCT} "
                   + ", ".join(f"{report.SLAS[n]} <= {sla[n]:g} s" for n in gated)
                   + (f", no backlog growing over {a.trend_windows} windows" if a.mode in ("realtime", "sustain") else "")),
        invalid=(f"more than {a.max_late_share:.1%} of the packets sent over {a.late_ms:g} ms late"
                 if a.mode in ("realtime", "suite") else "-"),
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
    # more users than samples: burst and sustain users send the same sample at once, and
    # realtime runs fewer sessions than asked
    for s in series:
        users = max(n for n, _ in s.levels)
        if s.mode != "closed" and not rate_mode and users > len(s.samples):
            print(f"warning: {users} users but {len(s.samples)} samples{f' ({s.profile})' if s.profile else ''}: raise "
                  "--max-samples or widen the duration range, or users send the same sample at once",
                  file=sys.stderr, flush=True)

    results = dict(
        options=vars(a), sla=sla,
        dataset=dict(name=a.dataset, **vars(datasets.DATASETS[a.dataset]), samples=len(samples),
                     seconds_min=min(secs), seconds_max=max(secs), seconds_mean=sum(secs) / len(secs)),
        server=info, client=dict(host=platform.node(), python=platform.python_version(), commit=_commit()),
        levels=[])

    def reference(s: Series) -> None:
        """Every sample alone, one at a time: the texts `match` compares with."""
        rows = asyncio.run(Client(a.base_url, a.model, language, a.timeout).closed(s.samples, 1, 1, warmup=1))
        report.score_rows(rows, refs, None)
        s.alone = {r["id"]: r["text"] for r in rows if r["ok"]}
        lv = report.summarize("closed", 1, rows, sla=sla, max_reject=a.max_reject)
        summary = {k: lv[k] for k in ("ok", "failed", "wer", "wer_below_50", "p50_s", "p90_s", "p95_s", "p99_s", "rtfx")}
        if s.profile:
            results.setdefault("alone_by_profile", {})[s.profile] = summary
        else:
            results["alone"] = summary
        print(f"alone{f' ({s.profile})' if s.profile else ''}: {lv['ok']}/{len(s.samples)} ok, WER {lv['wer']:.2%}, "
              f"latency P50 {report._f(lv['p50_s'], '.3f')} s, RTFx {lv['rtfx']:.1f}", flush=True)

    failed, first_alone, capacity, bounds = False, {}, {}, {}
    with server.GpuMonitor() as gpu, server.Monitor(a.base_url, cpu_s) as mon, (out / "requests.jsonl").open("w") as f:

        def run(s: Series, n, uploads) -> dict:
            nonlocal failed, first_alone
            mode = s.mode
            live = s.samples[:max(4, n) if a.quick else 8 if n == 1 else 32 + 2 * n] if s.table in ("live", "mixed") else s.samples
            warm = a.warmup_requests if a.warmup_requests is not None else 0 if a.mode == "suite" else n
            client.window = None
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
            elif mode == "realtime":
                rows = asyncio.run(client.realtime_for(s.samples, n, a.duration, a.warmup, a.chunk_ms, a.pace, a.seed))
            elif rate_mode:
                rows = asyncio.run(client.poisson(s.samples, n, a.duration, a.warmup, a.seed, a.max_concurrency))
            else:
                rows = asyncio.run(client.sustain(s.samples, n, a.duration, a.warmup, a.seed))
            t1, c1 = time.perf_counter(), cpu_s()
            lo, hi = client.window or (t0, t1)

            report.score_rows(rows, refs, s.alone if mode == "closed" else None)
            level = report.summarize(mode, a.max_concurrency if rate_mode else n, rows, sla=sla, max_reject=a.max_reject,
                                     rate=n if rate_mode else None, max_late_share=a.max_late_share,
                                     windows=a.trend_windows)
            if rate_mode:
                level["request_rate"] = n
            seen = mon.between(lo, hi) or {}
            # the server, the GPU and the client's CPU over the measured window, warm-up left out
            level.update(started_at=started_at, ended_at=time.time(), server=seen.get("server"), gpu=gpu.between(lo, hi),
                         client_cpu_cores=seen.get("cpu_cores", (c1 - c0) / (t1 - t0)))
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
                r.pop("_send_lags", None)  # Raw packet timings are only needed for the level percentiles.
                f.write(json.dumps(dict(r, concurrency=n, ref_text=refs[r["id"]],
                                        **{k: level[k] for k in ("table", "profile") if k in level},
                                        **({"uploads": uploads} if uploads is not None else {})), ensure_ascii=False) + "\n")
            (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))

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
            lo, hi, limit = capacity_of(measured)
            capacity[s.profile or "all"] = lo
            bounds[s.profile or "all"] = dict(capacity=lo, first_fail=hi, client_limit=limit)

    results["capacity"], results["capacity_bounds"] = capacity, bounds
    if len(capacity) == 1:
        results["max_concurrency_passed"] = next(iter(capacity.values()))
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print()
    if a.mode == "suite":
        print(report.suite_tables(results["levels"], results.get("alone")))
        print(f"\nresults: {out}")
        return 1 if failed else 0
    unit = "req/s" if rate_mode else "in flight" if a.mode == "closed" else "users"
    for s in series:
        lvs = sorted((lv for lv in results["levels"] if lv.get("profile") == s.profile),
                     key=lambda lv: lv["request_rate"] if rate_mode else lv["concurrency"])
        if s.profile:
            print(f"{s.profile}:")
        print(report.table(lvs))
        b = bounds.get(s.profile or "all", {})
        cap, hi, limit = b.get("capacity"), b.get("first_fail"), b.get("client_limit")
        trend = " and no growing backlog" if a.mode in ("realtime", "sustain") else ""
        line = f"{cap:g} {unit} with every P{report.GATE_PCT} within its SLA{trend}" if cap is not None else "no level passed"
        if hi is not None:
            line += f"; {hi:g} {unit} failed"
        if limit is not None and (hi is None or limit < hi):
            line += (f"; the client could not keep up from {limit:g} {unit}"
                     + (", so the server takes at least this many" if cap is not None else ", so this client measured nothing")
                     + (": run the client on more cores or machines to go higher" if hi is None else ""))
        print(f"capacity{f' ({s.profile})' if s.profile else ''}: {line}\n")
    print(f"results: {out}")
    return 1 if failed else 0


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
