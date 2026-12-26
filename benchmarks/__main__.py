# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""ASR accuracy and capacity of a running server, through /v1/audio/transcriptions or
the realtime WebSocket.

    vwedjat serve --model models/zipformer-en --enable-metrics
    python -m benchmarks --dataset librispeech-clean --concurrency 1,8,32
    python -m benchmarks --dataset librispeech-clean --min-seconds 9.75 --max-seconds 10.25 \\
        --mode sustain --concurrency 32,64,128,256
    python -m benchmarks --dataset librispeech-clean --mode realtime --concurrency 1,8,32   # streaming models
    python -m benchmarks --dataset librispeech-clean --mode suite --concurrency 8,16,32,64  # streaming models:
        # whole files, live sessions, and live sessions next to whole files, a table each
    python -m benchmarks --dataset librispeech-clean --mode suite --quick   # the same tables in about 3 minutes

Per level of --concurrency: latency (p50/p90/p95/p99), RTF, RTFx (seconds of audio done per
second), corpus WER, the share of texts equal to the same sample transcribed alone, latency
by utterance length, the first text and the gaps between partials when streaming, and,
from a vwedjat server with --enable-metrics, each stage's mean batch size and busy share. A level passes with no failed request, at most --max-reject
rejected, and P90 latency (sustain: delay; realtime:
end of speech to final text) at most --sla seconds; the sweep stops after a
level with failures or P90 above --stop x --sla. Realtime protocol violations (partials
that do not add up to the final text) are reported, not failed. See benchmarks/load.py for
the modes.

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
from pathlib import Path

from benchmarks import datasets, report, server
from benchmarks.load import Client

try:
    import resource
except ImportError:  # Windows
    resource = None


def cpu_s() -> float:
    if resource is None:
        return 0.0
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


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
    load = ap.add_argument_group("load")
    load.add_argument("--mode", choices=["closed", "burst", "sustain", "realtime", "suite"], default="closed")
    load.add_argument("--concurrency", help="requests in flight (closed) or users, swept in order (default 1,8,32)")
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
    load.add_argument("--duration", type=float, default=60.0, help="sustain: seconds per level")
    load.add_argument("--warmup", type=float, default=10.0,
                      help="sustain, realtime with --realtime-duration: seconds not counted at the start")
    load.add_argument("--realtime-duration", type=float,
                      help="realtime: seconds per level, users talking without a pause (default: one pass over the samples)")
    load.add_argument("--seed", type=int, default=0, help="sustain: users' start offsets")
    load.add_argument("--timeout", type=float, default=900.0, help="per request, seconds")
    load.add_argument("--stream", action="store_true", help="closed, burst, sustain: ask for server-sent events")
    load.add_argument("--chunk-ms", type=float, default=100.0, help="realtime: audio per packet")
    load.add_argument("--pace", type=float, default=1.0, help="realtime: speed of the audio, x real time (0: no pause)")
    load.add_argument("--realtime-protocol", choices=["openai", "sglang"], default="openai",
                      help="realtime: the OpenAI transcription session, or SGLang-Omni's native session")
    gate = ap.add_argument_group("pass")
    gate.add_argument("--sla", type=float, default=1.0, help="P90 latency / delay, seconds")
    gate.add_argument("--max-reject", type=float, default=0.01)
    gate.add_argument("--stop", type=float, default=5.0, help="stop once P90 > stop x sla")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the first pass that transcribes every sample alone (no `match`)")
    ap.add_argument("--out", help="output folder (default bench-results/<model>/<dataset>-<mode>-<time>)")
    a = ap.parse_args()
    if a.quick and a.mode != "suite":
        ap.error("--quick goes with --mode suite")
    tables = a.tables.split(",")
    if set(tables) - {"files", "live", "mixed"}:
        ap.error("--tables takes files, live and mixed")
    quick = dict(concurrency="8,64", live="1,32", uploads="32", max_samples=100) if a.quick else {}
    for k, v in dict(dict(concurrency="1,8,32", uploads="1,8,32"), **quick).items():
        if getattr(a, k) is None:
            setattr(a, k, v)

    info, deadline = server.models(a.base_url), time.monotonic() + a.wait
    while info is None and time.monotonic() < deadline:  # a server that is still loading
        time.sleep(0.5)
        info = server.models(a.base_url)
    if a.model is None:
        if not info or not info.get("data"):
            ap.error(f"no model listed at {a.base_url}/v1/models; pass --model")
        a.model = info["data"][0]["id"]
    levels = [int(x) for x in a.concurrency.split(",")]
    repeats = a.repeats or (5 if a.mode == "burst" else 1 if a.mode == "suite" else 3)
    # (table, mode, level, whole files in flight); a live level takes as long as its audio, so
    # it sends 8 samples to one session and 32 + 2 N to N (--quick: 4, and one a session)
    plan = [("files" if a.mode == "suite" else None, "closed" if a.mode == "suite" else a.mode, n, None) for n in levels]
    if a.mode == "suite":
        plan = plan if "files" in tables else []
        plan += [("live", "realtime", n, None) for n in ([int(x) for x in a.live.split(",")] if a.live else [1] + levels)]
        plan += [("mixed", "realtime", a.mixed_live, u) for u in [0] + [int(x) for x in a.uploads.split(",")]]
        plan = [x for x in plan if x[0] in tables]
    language = a.language or datasets.DATASETS[a.dataset].language
    out = Path(a.out or f"bench-results/{a.model.replace('/', '_')}/{a.dataset}-{a.mode}-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    samples = datasets.load(a.dataset, max_samples=a.max_samples, min_seconds=a.min_seconds,
                            max_seconds=a.max_seconds, seed=a.shuffle)
    refs = {s.id: s.text for s in samples}
    secs = [s.seconds for s in samples]
    print(f"{a.dataset}: {len(samples)} samples, {min(secs):.1f}-{max(secs):.1f} s (mean {sum(secs) / len(secs):.1f} s); "
          f"{a.model} at {a.base_url}; mode {a.mode}", flush=True)
    client = Client(a.base_url, a.model, language, a.timeout, a.stream, a.realtime_protocol)
    print(report.config_block(dict(
        server=a.base_url, model=a.model, mode=a.mode, protocol=a.realtime_protocol if a.mode in ("realtime", "suite") else "http",
        dataset=f"{a.dataset}: {len(samples)} distinct samples, {min(secs):.1f}-{max(secs):.1f} s",
        concurrency=a.concurrency, pace=f"{a.pace:g}x speech, {a.chunk_ms:g} ms packets" if a.mode in ("realtime", "suite") else "-",
        per_level=(f"{a.realtime_duration:g} s, the first {a.warmup:g} s not counted" if a.mode == "realtime" and a.realtime_duration
                   else f"{a.duration:g} s, the first {a.warmup:g} s not counted" if a.mode == "sustain" else "one pass over the samples"),
        pass_rule=f"no failure and P90 <= {a.sla:g} s; stop past {a.stop:g} x", out=str(out))), flush=True)
    # more users than samples: burst and sustain users send the same sample at once, and
    # realtime runs fewer sessions than asked
    users = max(levels + ([int(x) for x in a.live.split(",")] if a.mode == "suite" and a.live else []))
    if a.mode != "closed" and users > len(samples):
        print(f"warning: {users} users but {len(samples)} samples: raise --max-samples or widen the duration range, "
              "or users send the same sample at once", file=sys.stderr, flush=True)

    results = dict(
        options=vars(a), dataset=dict(name=a.dataset, **vars(datasets.DATASETS[a.dataset]), samples=len(samples),
                                      seconds_min=min(secs), seconds_max=max(secs), seconds_mean=sum(secs) / len(secs)),
        server=info, client=dict(host=platform.node(), python=platform.python_version(), commit=_commit()),
        levels=[])

    alone = None
    if not a.no_reference and any(x[1] == "closed" for x in plan):  # every sample alone, one at a time, in one request: the texts `match` compares with
        rows = asyncio.run(Client(a.base_url, a.model, language, a.timeout).closed(samples, 1, 1, warmup=1))
        report.score_rows(rows, refs, None)
        alone = {r["id"]: r["text"] for r in rows if r["ok"]}
        ref_level = report.summarize("closed", 1, rows, sla_s=a.sla, max_reject=a.max_reject)
        results["alone"] = {k: ref_level[k] for k in ("ok", "failed", "wer", "wer_below_50", "p50_s", "p90_s", "p99_s", "rtfx")}
        print(f"alone: {ref_level['ok']}/{len(samples)} ok, WER {ref_level['wer']:.2%}, "
              f"latency P50 {report._f(ref_level['p50_s'], '.3f')} s, RTFx {ref_level['rtfx']:.1f}", flush=True)

    failed, stopped, first_alone = False, set(), {}
    with server.GpuMonitor() as gpu, (out / "requests.jsonl").open("w") as f:
        for tab, mode, n, uploads in plan:
            if tab in stopped:
                continue
            live = samples[:max(4, n) if a.quick else 8 if n == 1 else 32 + 2 * n] if tab in ("live", "mixed") else samples
            warm = a.warmup_requests if a.warmup_requests is not None else 0 if a.mode == "suite" else n
            before, c0, t0, started_at = server.scrape(a.base_url), cpu_s(), time.perf_counter(), time.time()
            up = None
            if uploads is not None:
                rows, up_rows, window = asyncio.run(client.mixed(live, samples, n, uploads, repeats, warm, a.chunk_ms, a.pace))
                up = report.uploads(uploads, up_rows, window)
            elif mode == "closed":
                rows = asyncio.run(client.closed(samples, n, repeats, warm))
            elif mode == "burst":
                rows = asyncio.run(client.burst(samples, n, repeats))
            elif mode == "realtime" and a.realtime_duration:
                rows = asyncio.run(client.realtime_for(samples, n, a.realtime_duration, a.warmup, a.chunk_ms, a.pace))
            elif mode == "realtime":
                rows = asyncio.run(client.realtime(live, n, repeats, warm, a.chunk_ms, a.pace))
            else:
                rows = asyncio.run(client.sustain(samples, n, a.duration, a.warmup, a.seed))
            t1, c1, after = time.perf_counter(), cpu_s(), server.scrape(a.base_url)

            report.score_rows(rows, refs, alone if mode == "closed" else None)
            level = report.summarize(mode, n, rows, sla_s=a.sla, max_reject=a.max_reject)
            level.update(started_at=started_at, ended_at=time.time())  # wall clock: for what the server used meanwhile
            # server counters and the client's CPU cover the whole level, warm-up included
            level.update(server=server.delta(before, after, t1 - t0), gpu=gpu.between(t0, t1),
                         client_cpu_cores=(c1 - c0) / (t1 - t0))
            if tab:
                level["table"] = tab
            if up is not None:
                level["uploads"] = up
                firsts = {r["id"]: r["first_text_s"] for r in rows if r["ok"] and r.get("first_text_s") is not None}
                if uploads == 0:
                    first_alone = firsts
                later = [t - first_alone[i] for i, t in firsts.items() if i in first_alone]
                level["first_text_later_p50_s"] = report.q(later, 50) if uploads else None
            results["levels"].append(level)
            for r in rows:
                f.write(json.dumps(dict(r, concurrency=n, ref_text=refs[r["id"]], **({"table": tab} if tab else {}),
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
            if level["failed"] or level["reject_rate"] > 0.5 or (level["p90_s"] or math.inf) > a.stop * a.sla:
                print(f"stop: c={n} failed, was mostly rejected, or P90 > {a.stop:g} x {a.sla:g} s", flush=True)
                if tab is None:
                    break
                stopped.add(tab)  # the other tables still run

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print()
    if a.mode == "suite":
        print(report.suite_tables(results["levels"], results.get("alone")))
        print(f"\nresults: {out}")
        return 1 if failed else 0
    passed = [lv["concurrency"] for lv in results["levels"] if lv["passed"]]
    results["max_concurrency_passed"] = max(passed, default=None)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print(report.table(results["levels"]))
    print(f"\nmax {'users' if a.mode != 'closed' else 'concurrency'} with P90 <= {a.sla:g} s: "
          f"{results['max_concurrency_passed']}\nresults: {out}")
    return 1 if failed else 0


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
