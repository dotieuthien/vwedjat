# SPDX-License-Identifier: Apache-2.0
"""Replay identical synthetic native sessions through the local and optional upstream scorers."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import WSMessage, WSMsgType

from benchmarks.s2s import client, reference
from benchmarks.s2s.audio import Profile


def session(case):
    sent = [(i + 1) * 0.08 for i in range(20)]
    records = []
    tail = case == "padded"
    state = {"_sent": sent, "_audio": [0.08] * 20, "audio0": 0.0, "t_end": 1.6}
    if tail:
        state["_audio"][-1] = 0.04
        sent[-1] = 1.56
        state["t_end"] = 1.57
    total = 1560 if tail else 1600

    def emit(t, kind, i, direction="receive", **fields):
        media = {"t_start_ms": i * 80, "duration_ms": min(80, total - i * 80)}
        event = {"event_id": str(len(records)), "type": kind, "sglang": {"media_time": media}, **fields}
        records.append({"time_s": t, "direction": direction, "event": event})

    previous = 0
    for i, t in enumerate(sent):
        emit(t, "sglang.input_audio.accepted", i, seq=i, accepted_end_ms=min(total, (i + 1) * 80))
        at = max(previous + 0.005, t + 0.02 + (0.32 if case == "stall" and i == 9 else 0))
        previous = at
        reply = "b" if case == "two" and i >= 10 else "a"
        if i == 0 or (case == "two" and i == 10):
            emit(at, "response.created", i, response={"id": reply, "status": "in_progress"})
        if not (case == "missing" and i == 7):
            emit(at, "sglang.unit.done", i, unit_id=f"unit_{i}")
        if i:
            silent = 1920 if case == "silent" else 240 if case == "leading" and i == 1 else 0
            pcm = bytes(2 * silent) + b"\x00\x01" * (1920 - silent)
            emit(at, "response.output_audio.delta", i, response_id=reply, delta=base64.b64encode(pcm).decode())
    emit(state["t_end"], "sglang.input_audio.end", 19, direction="send")
    emit(state["t_end"], "sglang.input_audio.ended", 19, accepted_end_ms=total)
    emit(previous + 0.01, "sglang.input_audio.drained", 19, accepted_end_ms=total, consumed_ms=total, discarded_ms=0)
    return state, sorted(records, key=lambda r: r["time_s"])


def replay(state, records, reserve=0.08):
    incoming = iter(r for r in records if r["direction"] == "receive")
    clock = 0.0

    class Socket:
        async def receive(self):
            nonlocal clock
            row = next(incoming)
            clock = row["time_s"]
            return WSMessage(WSMsgType.TEXT, json.dumps(row["event"]), None)

    trace = {"units": [], "audio": []}
    with patch.object(client, "now", lambda: clock):
        asyncio.run(client.listen(Socket(), 0, {}, trace, round(sum(state["_audio"]) * 1000)))
    return reference.score(trace["timing"], state, Profile(), 20, reserve)


class Timing(unittest.TestCase):
    def test_stall(self):
        state, events = session("stall")
        result = replay(state, events)
        self.assertEqual(result["units_missed"], 4)
        self.assertAlmostEqual(reference.quantiles(result["unit_lag_s"])["p90"], 0.1975)
        reply = result["replies"][0]
        self.assertAlmostEqual(reply["startup_buffer_needed_s"], 0.32)
        self.assertAlmostEqual(reply["underrun_s"], 0.24)
        self.assertAlmostEqual(replay(state, events, 0.16)["replies"][0]["underrun_s"], 0.16)
        self.assertAlmostEqual(reply["real_time_factor"], 1.0)

    def test_silence(self):
        for case, expected in [("steady", 0.02), ("leading", 0.03), ("silent", None)]:
            reply = replay(*session(case))["replies"][0]
            self.assertAlmostEqual(reply["first_audio_latency_s"], expected)
            self.assertEqual(reply["units_before_first_audio"], 1)

    def test_missing_and_short_tail(self):
        self.assertEqual(replay(*session("missing"))["units_missed"], 1)
        self.assertAlmostEqual(replay(*session("padded"))["unit_lag_s"][-1], 0.01)

    def test_packet_boundaries_and_absent_metadata(self):
        state, records = session("steady")
        # Coalesce pairs of packets. Readiness is the send completing the unit.
        state["_audio"] = [0.16] * 10
        state["_sent"] = state["_sent"][1::2]
        for row in records:
            if row["direction"] == "receive" and row["event"]["type"] == "sglang.unit.done":
                row["time_s"] += 0.08
        result = replay(state, records)
        self.assertAlmostEqual(result["unit_lag_s"][0], 0.02)
        self.assertAlmostEqual(result["unit_lag_s"][1], 0.1)
        receipt = next(r for r in records if r["event"]["type"] == "sglang.unit.done")
        del receipt["event"]["sglang"]
        with self.assertRaisesRegex(ValueError, "media_time"):
            replay(state, records)
        self.assertIsNone(reference.summarize([{"planned_units": 20, "ok": True, "reference": None}], 0.08))

    def test_multiple_replies_and_failure(self):
        result = replay(*session("two"))
        rows = [{"planned_units": 20, "ok": True, "reference": result}, {"planned_units": 10, "ok": False}]
        summary = reference.summarize(rows, 0.08)
        self.assertEqual(summary["replies"], 2)
        self.assertEqual(summary["unit_miss_rate"], 1 / 3)
        self.assertEqual(summary["unit_lag_s"]["count"], 20)

    @unittest.skipUnless(os.environ.get("SGLANG_OMNI_SOURCE"), "optional reference checkout")
    def test_upstream(self):
        # Both projects name their package benchmarks. Isolate the upstream import.
        source = Path(os.environ["SGLANG_OMNI_SOURCE"]).resolve()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            cases = ["steady", "stall", "silent", "leading", "padded", "two", "missing"]
            for case in cases:
                state, records = session(case)
                folder = path / case
                folder.mkdir()
                (folder / "input.pcm").write_bytes(bytes(round(sum(state["_audio"]) * 48000)))
                appends = [{"seq": i, "completed_s": t} for i, t in enumerate(state["_sent"])]
                (folder / "input-send-receipts.json").write_text(json.dumps({"appends": appends}))
                (folder / "continuous.jsonl").write_text("\n".join(map(json.dumps, records)))
            script = """
import json, sys
from pathlib import Path
from benchmarks.duplex import serving
from benchmarks.duplex.profiles import DuplexProfile
serving.INPUT_BYTES_PER_MS = 48
serving.PROFILES["moshi"] = DuplexProfile(native_unit_ms=80, output_sample_rate=24000,
    stop_requires_eos=True, continuous_output=True, protocol="native")
print(json.dumps({d.name: serving.score_session(d, "moshi", .08) for d in Path(sys.argv[1]).iterdir()}))
"""
            out = subprocess.check_output([sys.executable, "-c", script, temp], cwd=source, text=True)
            expected = json.loads(out)
            for case in cases:
                with self.subTest(case=case):
                    self.assertEqual(replay(*session(case)), expected[case])
