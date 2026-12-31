# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
from collections import Counter

import numpy as np

from benchmarks.report import jsonable, rising

from . import reference
from .metrics import stats


def summarize(a, p, rows, elapsed, loop, resources, synthetic):
    live = a.mode == "realtime"
    ok = [r for r in rows if r["ok"]]
    failures = Counter(r["failure"] for r in rows if not r["ok"])
    count = len(rows)
    success = len(ok) / count
    rejection = failures["rejected"] / count
    reasons = set()
    if success < a.min_success:
        reasons.add("success rate")
    if rejection > a.max_reject:
        reasons.add("admission rejected")

    def total(key):
        return sum(r.get(key, 0) for r in ok)

    output = total("output_s") / elapsed if elapsed else 0.0
    result = {
        "success_rate": success,
        "rejection_rate": rejection,
        "failures": dict(failures),
        "requests": count,
        "input_rtfx": total("input_s") / elapsed if elapsed else 0.0,
        "output_rtfx": output,
        "estimated_fps": output / p.frame,
        "resources": resources,
        "processing": "unverified",
        "server_processing": None,
        "synthetic": synthetic,
        "measured_s": elapsed,
    }
    invalid = False
    if live:
        result["reference"] = reference.summarize(rows, a.playback_reserve_ms / 1000)
        for r in ok:
            reasons.update(r["issues"])
        packets = total("packets")
        late = total("late") / packets if packets else 0
        blocked = total("blocked") / packets if packets else 0
        if late > a.max_late_share or (loop and np.percentile(loop, 99) > a.late_ms / 1000):
            invalid = True
            reasons.add("client lag")
        if blocked > a.max_late_share:
            reasons.add("backpressure")
        processing = [s for r in rows for s in r.pop("_processing", [])]
        expected = sum(r.pop("_expected", 0) for r in rows)
        if synthetic and processing and len(processing) == expected and len(ok) == count:
            timing = stats(processing)
            timing["miss_rate"] = sum(x > p.frame for x in processing) / len(processing)
            passed = (
                timing["p95_s"] <= a.processing_p95_ms / 1000
                and timing["p99_s"] <= a.processing_p99_ms / 1000
                and timing["miss_rate"] < a.max_miss
            )
            result.update(server_processing=timing, processing="verified" if passed else "failed")

        def values(key):
            return [r[key] for r in rows if r.get(key) is not None]

        result.update(
            handshake=stats(values("handshake_s")),
            ttfa=stats(values("ttfa_s")),
            loop_lag=stats(loop),
            late_share=late,
            blocked_share=blocked,
            min_session_fps=min(values("output_fps"), default=None),
            worst_underrun=max(values("underrun_ratio"), default=None),
            worst_miss=max(values("miss_rate"), default=None),
            longest_stall_s=max(values("longest_stall_s"), default=None),
        )
        for key in ("lag", "interval", "unit_receipt_lag"):
            for pct in ("p95_s", "p99_s"):
                result[f"worst_{key}_{pct}"] = max((d[pct] for d in values(key) if d[pct] is not None), default=None)
    else:
        result.update(
            ttfa=None,
            latency=stats([r["latency_s"] for r in ok]),
            mean_rtf=float(np.mean([r["rtf"] for r in ok])) if ok else None,
            requests_s=len(ok) / elapsed if elapsed else 0.0,
        )
    result.update(status="INVALID" if invalid else "FAIL" if reasons else "PASS", reasons=sorted(reasons))
    return result


def resource_window(monitor, begin, end, windows):
    result = monitor.between(begin, end)
    samples = [x[2] for x in monitor.device if begin <= x[0] <= end]
    if samples and len(samples) >= windows:
        means = [float(x.mean()) for x in np.array_split(samples, windows)]
        result["gpu"].update(memory_windows_mib=means, memory_growth=rising(means, rel_growth=0))
    return result


def write(out, result):
    data = jsonable(result)
    (out / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    lines = [
        "# S2S benchmark",
        "",
        f"Model `{data['config']['model']}` · {data['config']['mode']}",
        "",
        "**Synthetic mock results**" if data["synthetic"] else "Serving measurements",
        "",
    ]
    if data["capacity"]:
        capacity = data["capacity"]
        lines.append(
            f"Client SLA capacity {capacity['client_ccu'] or 'unavailable'} "
            f"({capacity['bound']}). Verified processing CCU {capacity['verified_ccu'] or 'unavailable'}."
        )
        lines.append("")
    lines.extend(
        [
            "| CCU | Input s | Run | Status | Success | Output RTFx | Processing | Issues |",
            "|---:|---:|---:|---|---:|---:|---|---|",
        ]
    )
    table = []
    for r in data["runs"]:
        row = {
            k: v
            for k, v in r.items()
            if not isinstance(v, (dict, list)) and k not in ("server_processing", "reference")
        }
        row["reasons"] = ", ".join(r["reasons"])
        for key in ("handshake", "ttfa", "latency", "server_processing"):
            row.update({key + "_" + k: v for k, v in (r.get(key) or {}).items()})
        for key, value in (r.get("reference") or {}).items():
            if isinstance(value, dict):
                row.update({f"reference_{key}_{k}": v for k, v in value.items()})
            else:
                row[f"reference_{key}"] = value
        gpu = r["resources"]["gpu"] or {}
        host = r["resources"].get("server_process", {})
        row.update(
            cpu_cores=host.get("cpu_cores"),
            rss_mib=host.get("rss_max_mib"),
            gpu_util=gpu.get("util_mean"),
            vram_mib=gpu.get("mem_max_mib"),
        )
        table.append(row)
        issues = row["reasons"] + (" VRAM growth" if gpu.get("memory_growth") else "")
        lines.append(
            f"| {r['ccu']} | {r['length_s'] or '-'} | {r['repeat']} | {r['status']} | "
            f"{r['success_rate']:.1%} | {r['output_rtfx']:.2f} | {r['processing']} | {issues} |"
        )
    if data["config"]["mode"] == "realtime":
        lines.extend(
            [
                "",
                "## Reference timing over full sessions",
                "",
                "| CCU | Run | Missed units | P90 unit lag | P90 first audible | P90 buffer needed | Underrun |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in table:
            values = [
                row.get("reference_" + k)
                for k in ("unit_lag_s_p90", "first_audio_latency_s_p90", "startup_buffer_needed_s_p90", "underrun_s")
            ]
            times = " | ".join(f"{v * 1000:.2f} ms" if v is not None else "—" for v in values)
            rate = row.get("reference_unit_miss_rate")
            missed = "unavailable" if rate is None else f"{rate:.2%}"
            lines.append(f"| {row['ccu']} | {row['repeat']} | {missed} | {times} |")
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
