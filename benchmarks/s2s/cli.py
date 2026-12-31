# SPDX-License-Identifier: Apache-2.0
"""Benchmark continuous native audio or offline WAV chat completions."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import aiohttp

from benchmarks import datasets, report, server

from . import audio, client
from .report import resource_window, summarize, write


def parse(argv):
    ap = argparse.ArgumentParser(
        prog="python -m benchmarks --task s2s",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", choices=["realtime", "burst", "closed"], default="realtime")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--s2s-profile", choices=["moshi", "continuous"], default="moshi")
    ap.add_argument(
        "--scenario",
        choices=["speech", "mixed", "silence", "tone"],
        default="speech",
        help="tone and silence run without a dataset",
    )
    ap.add_argument("--dataset", choices=sorted(datasets.DATASETS), default="librispeech-clean")
    ap.add_argument("--wav", help="local caller recording instead of a dataset")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32")
    ap.add_argument("--lengths", default="10,30,60,180", help="offline durations in seconds")
    ap.add_argument("--record-events", action="store_true", help="save realtime event metadata")
    ap.add_argument("--out")
    ap.add_argument("--max-samples", type=int, default=100, help="speech clips to prepare before the sweep")
    for key in (
        "server_pid",
        "input_rate",
        "output_rate",
        "frame_ms",
        "initial_units",
        "offline_offset_ms",
    ):
        ap.add_argument("--" + key.replace("_", "-"), type=int)
    defaults = {
        "repeats": 3,
        "seed": 0,
        "refine": 3,
        "refine_resolution": 0.05,
        "warmup": 30.0,
        "duration": 180.0,
        "stagger": 0.0,
        "chunk_ms": 80.0,
        "playback_ms": 160.0,
        "playback_reserve_ms": 80.0,
        "timeout": 900.0,
        "handshake_timeout": 30.0,
        "final_timeout": 60.0,
        "send_timeout": 30.0,
        "trend_windows": report.TREND_WINDOWS,
        "late_ms": report.LATE_S * 1000,
        "max_late_share": report.MAX_LATE_SHARE,
        "min_success": 0.99,
        "max_reject": 0.0,
        "min_fulfillment": 0.99,
        "max_miss": 0.01,
        "max_underrun": 0.01,
        "processing_p95_ms": 65.0,
        "processing_p99_ms": 80.0,
    }
    descriptions = {
        "warmup": "seconds before realtime measurement, offline uses one warm-up batch if positive",
        "duration": "measurement seconds for realtime or closed",
        "stagger": "seconds over which to spread audio starts before warm-up",
        "playback_reserve_ms": "reference delay after each reply’s first chunk (milliseconds)",
        "playback_ms": "initial playback buffer in milliseconds",
        "max_miss": "exclusive upper limit on missed playback or processing deadlines",
        "max_underrun": "exclusive upper limit on the fraction of playback time lost",
        "min_fulfillment": "minimum fraction of expected output audio for each call",
        "refine": "maximum extra concurrency levels between pass and fail",
    }
    for key, default in defaults.items():
        ap.add_argument(
            "--" + key.replace("_", "-"),
            type=type(default),
            default=default,
            help=descriptions.get(key, key.replace("_", " ")),
        )
    a = ap.parse_args(argv)
    a.base_url = a.base_url.rstrip("/")
    for key in defaults:
        value = getattr(a, key)
        if (
            not math.isfinite(value)
            or value < 0
            or (
                not value
                and key
                not in ("warmup", "playback_reserve_ms", "stagger", "max_reject", "max_late_share", "refine", "seed")
            )
        ):
            ap.error(f"invalid --{key.replace('_', '-')}")
    for k in ("min_success", "max_reject", "min_fulfillment", "max_miss", "max_underrun", "max_late_share"):
        if getattr(a, k) > 1:
            ap.error(f"{k} must be a fraction in [0,1]")
    if a.max_samples is not None and a.max_samples <= 0:
        ap.error("--max-samples must be positive")
    if a.trend_windows < 3:
        ap.error("need at least three trend windows")
    try:
        a.concurrency = sorted(set(map(int, a.concurrency.split(","))))
        a.lengths = list(map(float, a.lengths.split(",")))
        if min(a.concurrency) <= 0 or not all(math.isfinite(t) and t > 0 for t in a.lengths):
            raise ValueError
    except ValueError:
        ap.error("concurrency and lengths must be comma-separated positive numbers")
    return a


def profile(a, caps):
    moshi = a.s2s_profile == "moshi"
    if caps is not None:
        if not caps["native_full_duplex"] or "audio" not in caps["output_modalities"]:
            raise ValueError("expected native full-duplex audio")
        for direction in ("input", "output"):
            fmt = caps[direction + "_audio_format"]
            if fmt["type"] != "audio/pcm" or fmt.get("channels", 1) != 1:
                raise ValueError(f"expected mono PCM {direction}, got {fmt}")
            if not isinstance(fmt.get("rate"), int) or fmt["rate"] <= 0:
                raise ValueError(f"invalid {direction} sample rate: {fmt.get('rate')}")

    def setting(name, value, default):
        requested = getattr(a, name)
        if requested is None:
            requested = default if moshi or value is None else value
        if value is not None and value != requested:
            raise ValueError(f"{name}: server advertises {value}, profile requests {requested}")
        return requested

    c = caps or {}
    return audio.Profile(
        setting("input_rate", c.get("input_audio_format", {}).get("rate"), 24000),
        setting("output_rate", c.get("output_audio_format", {}).get("rate"), 24000),
        setting("frame_ms", c.get("native_unit_ms"), 80),
        setting("initial_units", None, int(moshi)),
        setting("offline_offset_ms", None, 160 if moshi else 0),
    )


async def benchmark(a, revision):
    live = a.mode == "realtime"
    name = a.model.replace("/", "_").replace("\\", "_").strip(".") or "model"
    out = Path(a.out or f"bench-results/{name}/s2s-{a.mode}-{time.strftime('%Y%m%d-%H%M%S')}")
    timeout = aiohttp.ClientTimeout(total=a.timeout)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        caps = None
        if live:
            async with session.get(a.base_url + "/v1/realtime/capabilities") as response:
                response.raise_for_status()
                caps = await response.json()
                for key in ("native_unit_ms", "input_audio_format", "output_audio_format"):
                    if not caps.get(key):
                        raise ValueError(f"missing realtime capability {key}")
        p = profile(a, caps)
        if live and a.duration < max(p.frame, a.chunk_ms / 1000):
            raise ValueError("measurement must cover at least one frame and one input chunk")
        if not live and min(a.lengths) <= p.offline_offset_ms / 1000:
            raise ValueError("recordings must exceed the offline output offset")
        pcm = audio.source(a, p.input_rate)
        out.mkdir(parents=True, exist_ok=True)
        result = {
            "config": vars(a),
            "revision": revision,
            "protocol_revision": "280eea0750ffb8f610dcb33c82cc0bb4770ecf5a",
            "profile": asdict(p),
            "capabilities": caps,
            "synthetic": bool(caps and caps.get("synthetic")),
            "capacity": None,
            "runs": [],
            "sources": {"playback": "client_observed", "fps": "estimated", "processing": "server_reported"},
        }
        measured = {}
        with server.ResourceMonitor(a.server_pid) as monitor, (out / "requests.jsonl").open("w") as requests:

            async def level(n, length):
                runs = []
                for repeat in range(1, a.repeats + 1):
                    monitor.reset()
                    if live:
                        batch = await client.realtime(session, a, p, pcm, n)
                    else:
                        batch = await client.offline(session, a, p, pcm, n, length, repeat == 1 and a.warmup > 0)
                    rows, begin, end, loop = batch
                    usage = resource_window(monitor, begin, end, a.trend_windows)
                    result["synthetic"] |= any(r.get("synthetic", False) for r in rows)
                    summary = summarize(a, p, rows, end - begin, loop, usage, result["synthetic"])
                    key = {"ccu": n, "repeat": repeat, "length_s": length, "synthetic": result["synthetic"]}
                    summary.update(key)
                    for r in rows:
                        events = r.pop("_events", [])
                        for e in events:
                            event_file.write(json.dumps(dict(**key, index=r["index"], **e)) + "\n")
                        requests.write(json.dumps(report.jsonable({**r, **key}), allow_nan=False) + "\n")
                    requests.flush()
                    runs.append(summary)
                    result["runs"].append(summary)
                    print(n, length or "live", repeat, summary["status"], *summary["reasons"], flush=True)
                statuses = {r["status"] for r in runs}
                status = "FAIL" if "FAIL" in statuses else "INVALID" if "INVALID" in statuses else "PASS"
                measured[n] = {"status": status, "verified": all(r["processing"] == "verified" for r in runs)}
                return status

            event_file = (out / "events.jsonl").open("w") if a.record_events and live else None
            try:
                for length in [None] if live else a.lengths:
                    for n in a.concurrency:
                        status = await level(n, length)
                        if live and status != "PASS":
                            break
                if live:
                    for _ in range(a.refine):
                        lo, hi, limit = report.capacity_of(measured)
                        mid = report.next_refine(lo, hi, a.refine_resolution)
                        if limit is not None or mid is None:
                            break
                        if await level(mid, None) == "INVALID":
                            break
                    lo, hi, limit = report.capacity_of(measured)
                    verified = report.capacity_of(
                        {n: {"status": v["status"] if v["verified"] else "FAIL"} for n, v in measured.items()}
                    )[0]
                    result["capacity"] = {
                        "client_ccu": lo,
                        "verified_ccu": verified,
                        "first_fail": hi,
                        "client_limit": limit,
                        "bound": "no passing level" if lo is None else "bracketed" if hi else "lower bound",
                    }
            finally:
                if event_file:
                    event_file.close()
        write(out, result)
        print(out, result["capacity"] or "")
        return result


def run(argv, revision):
    a = parse(argv)
    try:
        result = asyncio.run(benchmark(a, revision))
    except (ValueError, OSError, KeyError, aiohttp.ClientError) as e:
        raise SystemExit(f"S2S benchmark: {e}") from e
    return int(any(r["status"] != "PASS" for r in result["runs"]))
