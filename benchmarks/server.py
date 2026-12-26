"""What the server did during a level's measured time: vwedjat's Prometheus counters and
gauges (GET /metrics, with `vwedjat serve --enable-metrics`) and the client's CPU, sampled
by Monitor, and the GPU (NVIDIA, when pynvml is installed). Other servers simply report
none of the server's numbers."""

from __future__ import annotations

import math
import re
import threading
import time
import urllib.request
from collections import defaultdict

_LINE = re.compile(r'^(\w+)(?:\{([^}]*)\})?\s+(\S+)$')
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def scrape(base_url: str, keys: dict | None = None) -> dict | None:
    """{(name, frozenset(labels)): value}, or None without /metrics. keys: see parse()."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001 - not every server has it
        return None
    return parse(text, keys)


MAX_SERIES = 4096  # keys a Monitor shares between its snapshots; a server with more gets keys of their own past it


def parse(text: str, keys: dict | None = None) -> dict:
    """Prometheus text format -> {(name, frozenset(labels)): value}. keys: {(name, labels as
    written): key} kept by the caller, so that the snapshots of one server share their key
    objects: Monitor holds hundreds of snapshots during a level, and with keys of their own
    every pass of Python's garbage collector, which stops the event loop that sends the
    audio, got longer with each of them (73 ms after 300 s)."""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.startswith("#"):
            try:
                x = float(m[3])
            except ValueError:
                continue
            if math.isfinite(x):  # NaN and Inf are no measurement: as if the server had not given it
                raw = (m[1], m[2] or "")
                key = keys.get(raw) if keys is not None else None
                if key is None:
                    key = (m[1], frozenset(_LABEL.findall(raw[1])))
                    if keys is not None and len(keys) < MAX_SERIES:
                        keys[raw] = key
                out[key] = x
    return out


def models(base_url: str, path: str = "/v1/models") -> dict | None:
    import json

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=5) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def _mine(labels, model: str | None) -> bool:
    return model is None or dict(labels).get("model") == model


def delta(before: dict | None, after: dict | None, wall_s: float, model: str | None = None) -> dict | None:
    """The `model` label's numbers (all labels with None) between two snapshots: per stage,
    batches, mean batch size and latency, busy share of the level; per model span, count
    and mean; the audio received and processed a second. The stages of one pipeline
    overlap, so busy shares add past 1. A counter missing from either snapshot, or lower in
    the second (the server restarted: listed in `resets`), gives null, not 0."""
    if not before or not after or wall_s <= 0:
        return None
    resets: set[str] = set()

    def d(name, labels):
        if (name, labels) not in before or (name, labels) not in after:
            return None
        x = after[(name, labels)] - before[(name, labels)]
        if not math.isfinite(x):
            return None
        if x < 0:
            resets.add(name)
            return None
        return x

    stages, spans = defaultdict(dict), {}
    for (name, labels), _ in after.items():
        if not _mine(labels, model):
            continue
        lab = dict(labels)
        if name == "vwedjat_stage_batch_size_count":
            n, total, lat = (d(name, labels), d("vwedjat_stage_batch_size_sum", labels),
                             d("vwedjat_stage_batch_latency_seconds_sum", labels))
            if n:
                s = stages[lab["stage"]]
                s["batches"] = int(n)
                s["batch_size_mean"] = total / n if total is not None else None
                s["batch_ms_mean"] = 1e3 * lat / n if lat is not None else None
        elif name == "vwedjat_stage_busy_seconds_total":
            x = d(name, labels)
            stages[lab["stage"]]["busy"] = x / wall_s if x is not None else None
        elif name == "vwedjat_model_span_seconds_count":
            n, total = d(name, labels), d("vwedjat_model_span_seconds_sum", labels)
            if n and total is not None:
                spans[f"{lab.get('stage', '')}/{lab['span']}"] = dict(n=int(n), ms_mean=1e3 * total / n,
                                                                      busy=total / wall_s)

    def total(name):
        keys = [k for k in after if k[0] == name and _mine(k[1], model)]
        xs = [d(*k) for k in keys]
        return sum(xs) / wall_s if keys and all(x is not None for x in xs) else None

    out = dict(stages=dict(stages), spans=spans,
               audio=dict(received_per_s=total(AUDIO_RECEIVED), processed_per_s=total(AUDIO_PROCESSED),
                          dropped_per_s=total(AUDIO_DROPPED)))
    if resets:
        out["resets"] = sorted(resets)
    return out


# Seconds of audio a server took in, got through its whole pipeline, and gave up on (requests
# that failed or were aborted), all counters per model, and the gauge of what it holds and
# has not got through yet: received = processed + dropped + backlog. Received is not
# processed: only the processed counter shows a server's processing.
AUDIO_RECEIVED = "vwedjat_audio_input_seconds_total"
AUDIO_PROCESSED = "vwedjat_audio_processed_seconds_total"
AUDIO_DROPPED = "vwedjat_audio_dropped_seconds_total"
AUDIO_BACKLOG = "vwedjat_audio_backlog_seconds"

# gauges sampled during a level: requests the server holds, and per stage queued and running
GAUGES = {"vwedjat_num_active_requests": "active_requests", "vwedjat_stage_queue_reqs": "queued",
          "vwedjat_stage_running_reqs": "running"}


def gauges(snapshots: list[dict], model: str | None = None) -> dict:
    """Mean and max of each gauge of `model` over the snapshots, per stage (or model)."""
    series = defaultdict(list)
    for snap in snapshots:
        for (name, labels), v in snap.items():
            if name in GAUGES and _mine(labels, model):
                lab = dict(labels)
                series[(GAUGES[name], lab.get("stage") or lab.get("model", ""))].append(v)
    out = defaultdict(dict)
    for (name, key), xs in series.items():
        out[name][key] = dict(mean=sum(xs) / len(xs), max=max(xs))
    return dict(out)


def model_label(info: dict | None, served: str, snapshot: dict | None, explicit: str | None = None) -> dict:
    """Which `model` label of /metrics is the benchmarked model's: {label, status, note}.
    vwedjat labels its metrics with the model's architecture (`arch` in /v1/models), not
    its served name, so two served models of one architecture share their numbers: then
    ambiguous, with no label, as when the server lists several models and no arch. A
    label given (--metrics-model) is taken for servers that name their models otherwise.
    status: matched, explicit, ambiguous, or none (no metrics)."""
    entries = (info or {}).get("data") or []
    me = next((e for e in entries if e.get("id") == served), None)
    arch = me.get("arch") if me else None
    if arch and sum(e.get("arch") == arch for e in entries) > 1:
        others = [e["id"] for e in entries if e.get("arch") == arch and e.get("id") != served]
        return dict(label=None, status="ambiguous",
                    note=f"{served} shares the metrics label {arch} (its arch) with {', '.join(others)}: their numbers "
                         "cannot be told apart")
    if explicit:
        return dict(label=explicit, status="explicit", note=f"--metrics-model {explicit}")
    if not snapshot:
        return dict(label=None, status="none", note="the server has no /metrics")
    if arch:
        return dict(label=arch, status="matched", note=f"served {served}, metrics label {arch} (its arch)")
    labels = sorted({dict(lab)["model"] for _, lab in snapshot if "model" in dict(lab)})
    if len(labels) == 1 and len(entries) <= 1:
        return dict(label=labels[0], status="matched", note=f"the one model served, metrics label {labels[0]}")
    return dict(label=None, status="ambiguous",
                note=f"cannot tell which of the metrics labels {labels or '(none)'} is {served}: pass --metrics-model")


class Monitor:
    """Every `period` seconds, in a thread: the server's /metrics (when it has them) and the
    client's CPU time, so that a level's numbers cover its measured window only."""

    def __init__(self, base_url: str, cpu_s, period: float = 0.5):
        self.base_url, self.cpu_s, self.period = base_url, cpu_s, period
        self.rows: list[tuple[float, float, dict | None]] = []  # perf_counter, CPU seconds, metrics
        self.metrics = scrape(base_url) is not None
        # which label of the metrics is the benchmarked model's (model_label()); None: all
        self.model: dict | None = None
        self._keys: dict = {}
        self._stop = threading.Event()

    def __enter__(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def reset(self) -> None:
        """Forgets the samples so far: a level reads only its own (between())."""
        self.rows = []

    def _run(self):
        while not self._stop.wait(self.period):
            t = time.perf_counter()
            self.rows.append((t, self.cpu_s(), scrape(self.base_url, self._keys) if self.metrics else None))

    def between(self, t0: float, t1: float, windows: int = 6) -> dict | None:
        """The client's CPU cores and, from a server with metrics, the benchmarked model's
        delta(), gauges() and audio backlog gauge (over `windows` parts) between the first
        and the last sample in [t0, t1], with the share of [t0, t1] those two span; None
        with fewer than two samples. When the model's label is not known (model_label()),
        only that: no numbers of other models added up in their place."""
        xs = [r for r in self.rows if t0 <= r[0] <= t1]
        if len(xs) < 2:
            return None
        (a, ca, ma), (b, cb, mb) = xs[0], xs[-1]
        out = dict(cpu_cores=(cb - ca) / (b - a))
        resolved = self.model or dict(label=None, status="none", note="not resolved")
        if ma and mb:
            if resolved["status"] not in ("matched", "explicit"):
                out["server"] = dict(metrics_model=resolved)
                return out
            label = resolved["label"]
            out["server"] = dict(delta(ma, mb, b - a, label), gauges=gauges([m for _, _, m in xs if m], label),
                                 metrics_model=resolved, time_coverage=(b - a) / (t1 - t0) if t1 > t0 else None,
                                 span_s=b - a)
            out["server"]["audio_backlog"] = backlog([(t, m) for t, _, m in xs if m], t0, t1, windows, label)
        return out


def backlog(snapshots: list[tuple[float, dict]], t0: float, t1: float, windows: int,
            model: str | None = None) -> dict | None:
    """The audio backlog gauge of `model` over the snapshots: mean, max, and the mean of
    each of `windows` parts of [t0, t1] (null if one has no snapshot); None when the server
    has no such gauge."""
    pts = [(t, sum(v for (name, lab), v in m.items() if name == AUDIO_BACKLOG and _mine(lab, model)))
           for t, m in snapshots if any(name == AUDIO_BACKLOG and _mine(lab, model) for name, lab in m)]
    if not pts:
        return None
    step = (t1 - t0) / windows
    parts = [[v for t, v in pts if t0 + i * step <= t < t0 + (i + 1) * step] for i in range(windows)]
    xs = [v for _, v in pts]
    return dict(mean=sum(xs) / len(xs), max=max(xs), first=xs[0], last=xs[-1],
                windows=[sum(p) / len(p) for p in parts] if all(parts) else None)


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

    def reset(self) -> None:
        self.rows = []

    def _run(self):
        while not self._stop.wait(0.5):
            u = self._nvml.nvmlDeviceGetUtilizationRates(self._h)
            m = self._nvml.nvmlDeviceGetMemoryInfo(self._h)
            self.rows.append((time.perf_counter(), float(u.gpu), m.used / 2**20))

    def between(self, t0: float, t1: float) -> dict | None:
        xs = [r for r in self.rows if t0 <= r[0] <= t1]
        if not xs:
            return None
        # the whole device: every process and model on it, not the benchmarked model alone
        return dict(util_mean=sum(r[1] for r in xs) / len(xs), mem_max_mib=max(r[2] for r in xs),
                    scope="GPU 0, every process on it")
