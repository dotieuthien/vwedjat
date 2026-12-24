"""What the server did during a level's measured time: vwedjat's Prometheus counters and
gauges (GET /metrics, with `vwedjat serve --enable-metrics`) and the client's CPU, sampled
by Monitor, and the GPU (NVIDIA, when pynvml is installed). Other servers simply report
none of the server's numbers."""

from __future__ import annotations

import re
import threading
import time
import urllib.request
from collections import defaultdict

_LINE = re.compile(r'^(\w+)(?:\{([^}]*)\})?\s+(\S+)$')
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def scrape(base_url: str) -> dict | None:
    """{(name, frozenset(labels)): value}, or None without /metrics."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001 - not every server has it
        return None
    return parse(text)


def parse(text: str) -> dict:
    """Prometheus text format -> {(name, frozenset(labels)): value}."""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.startswith("#"):
            out[(m[1], frozenset(_LABEL.findall(m[2] or "")))] = float(m[3])
    return out


def models(base_url: str) -> dict | None:
    import json

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=5) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def delta(before: dict | None, after: dict | None, wall_s: float) -> dict | None:
    """Per stage: batches, mean batch size and latency, busy share of the level; per model
    span: count and mean. The stages of one pipeline overlap, so busy shares add past 1."""
    if not before or not after or wall_s <= 0:
        return None

    def d(name, labels):
        return after.get((name, labels), 0.0) - before.get((name, labels), 0.0)

    stages, spans = defaultdict(dict), {}
    for (name, labels), _ in after.items():
        lab = dict(labels)
        if name == "vwedjat_stage_batch_size_count":
            n = d(name, labels)
            if n:
                s = stages[lab["stage"]]
                s["batches"] = int(n)
                s["batch_size_mean"] = d("vwedjat_stage_batch_size_sum", labels) / n
                s["batch_ms_mean"] = 1e3 * d("vwedjat_stage_batch_latency_seconds_sum", labels) / n
        elif name == "vwedjat_stage_busy_seconds_total":
            stages[lab["stage"]]["busy"] = d(name, labels) / wall_s
        elif name == "vwedjat_model_span_seconds_count":
            n = d(name, labels)
            if n:
                spans[f"{lab.get('stage', '')}/{lab['span']}"] = dict(
                    n=int(n), ms_mean=1e3 * d("vwedjat_model_span_seconds_sum", labels) / n,
                    busy=d("vwedjat_model_span_seconds_sum", labels) / wall_s)
    return dict(stages=dict(stages), spans=spans)


# gauges sampled during a level: requests the server holds, and per stage queued and running
GAUGES = {"vwedjat_num_active_requests": "active_requests", "vwedjat_stage_queue_reqs": "queued",
          "vwedjat_stage_running_reqs": "running"}


def gauges(snapshots: list[dict]) -> dict:
    """Mean and max of each gauge over the snapshots, per stage (or model)."""
    series = defaultdict(list)
    for snap in snapshots:
        for (name, labels), v in snap.items():
            if name in GAUGES:
                lab = dict(labels)
                series[(GAUGES[name], lab.get("stage") or lab.get("model", ""))].append(v)
    out = defaultdict(dict)
    for (name, key), xs in series.items():
        out[name][key] = dict(mean=sum(xs) / len(xs), max=max(xs))
    return dict(out)


class Monitor:
    """Every `period` seconds, in a thread: the server's /metrics (when it has them) and the
    client's CPU time, so that a level's numbers cover its measured window only."""

    def __init__(self, base_url: str, cpu_s, period: float = 0.5):
        self.base_url, self.cpu_s, self.period = base_url, cpu_s, period
        self.rows: list[tuple[float, float, dict | None]] = []  # perf_counter, CPU seconds, metrics
        self.metrics = scrape(base_url) is not None
        self._stop = threading.Event()

    def __enter__(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.period):
            t = time.perf_counter()
            self.rows.append((t, self.cpu_s(), scrape(self.base_url) if self.metrics else None))

    def between(self, t0: float, t1: float) -> dict | None:
        """The client's CPU cores and, from a server with metrics, delta() and gauges(),
        between the first and the last sample in [t0, t1]; None with fewer than two."""
        xs = [r for r in self.rows if t0 <= r[0] <= t1]
        if len(xs) < 2:
            return None
        (a, ca, ma), (b, cb, mb) = xs[0], xs[-1]
        out = dict(cpu_cores=(cb - ca) / (b - a))
        if ma and mb:
            out["server"] = dict(delta(ma, mb, b - a), gauges=gauges([m for _, _, m in xs if m]))
        return out


class GpuMonitor:
    """GPU utilization and memory every 0.5 s on the first NVIDIA GPU; empty elsewhere."""

    def __init__(self):
        self.rows: list[tuple[float, float, float]] = []  # perf_counter, util %, used MiB
        self._stop = threading.Event()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001 - no NVIDIA GPU or no pynvml
            self._nvml = None

    def __enter__(self):
        if self._nvml:
            threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(0.5):
            u = self._nvml.nvmlDeviceGetUtilizationRates(self._h)
            m = self._nvml.nvmlDeviceGetMemoryInfo(self._h)
            self.rows.append((time.perf_counter(), float(u.gpu), m.used / 2**20))

    def between(self, t0: float, t1: float) -> dict | None:
        xs = [r for r in self.rows if t0 <= r[0] <= t1]
        if not xs:
            return None
        return dict(util_mean=sum(r[1] for r in xs) / len(xs), mem_max_mib=max(r[2] for r in xs))
