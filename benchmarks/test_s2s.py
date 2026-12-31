# SPDX-License-Identifier: Apache-2.0
"""CPU-only S2S playback, protocol and load regression tests."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aiohttp.test_utils import TestServer

from benchmarks.s2s import cli, metrics, report
from benchmarks.s2s.audio import Profile
from benchmarks.s2s.mock_server import create_app


class Playback(unittest.TestCase):
    def test_grouped_and_split(self):
        for frames in (0.5, 1, 2):
            events = [(0.08 + (i + 1) * frames * 0.08, int(frames * 1920)) for i in range(int(16 / frames))]
            m = metrics.playback(events, Profile(), 0.16, 0.4, 1.04, 4)
            self.assertEqual(m["misses"], 0)
            self.assertEqual(m["underruns"], 0)
            self.assertAlmostEqual(m["output_fps"], 12.5)
            self.assertAlmostEqual(m["ttfa_s"], 0.08 + 0.08 * frames)

    def test_stall_and_drain_excluded(self):
        m = metrics.playback([(0.16, 3840), (0.9, 19200)], Profile(), 0.16, 0.4, 0.8, 4)
        self.assertEqual(m["underruns"], 1)
        self.assertAlmostEqual(m["underrun_s"], 0.4)
        self.assertEqual(m["miss_rate"], 1)
        self.assertEqual(m["output_s"], 0)
        self.assertTrue(m["lag_growth"])

    def test_late_data_never_recovers_old_deadlines(self):
        m = metrics.playback([(0.16, 3840), (0.56, 11520)], Profile(), 0.16, 0.16, 0.8, 4)
        self.assertAlmostEqual(m["underrun_s"], 0.24)
        self.assertEqual(m["misses"], 3)
        self.assertEqual(m["deadlines"], 8)

    def test_profile_and_unknown_processing(self):
        a = cli.parse([])
        caps = {
            "native_full_duplex": True,
            "output_modalities": ["audio"],
            "native_unit_ms": 80,
            "input_audio_format": {"type": "audio/pcm", "rate": 16000},
            "output_audio_format": {"type": "audio/pcm", "rate": 24000},
        }
        with self.assertRaisesRegex(ValueError, "16000"):
            cli.profile(a, caps)
        a.s2s_profile = "continuous"
        self.assertEqual(cli.profile(a, caps).input_rate, 16000)
        caps["output_audio_format"]["channels"] = 2
        with self.assertRaisesRegex(ValueError, "mono PCM output"):
            cli.profile(a, caps)
        row = {"ok": True, "issues": [], "packets": 100, "late": 2}
        result = report.summarize(a, Profile(), [row], 1, [], {}, False)
        self.assertEqual(result["status"], "INVALID")
        self.assertIsNone(result["server_processing"])
        self.assertEqual(result["processing"], "unverified")


class LocalServer(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, *args, **options):
        with tempfile.TemporaryDirectory() as folder:
            async with TestServer(create_app(**options)) as server:
                a = cli.parse(
                    [
                        "--out",
                        folder,
                        "--base-url",
                        str(server.make_url("/")),
                        "--scenario",
                        "tone",
                        "--concurrency",
                        "1",
                        "--repeats",
                        "1",
                        "--warmup",
                        ".48",
                        "--duration",
                        ".8",
                        "--chunk-ms",
                        "40",
                        "--record-events",
                        *args,
                    ]
                )
                await asyncio.wait_for(cli.benchmark(a, "test"), 12)
            out = Path(folder)
            self.assertIn("Synthetic", (out / "report.md").read_text())
            self.assertIn("success_rate", (out / "summary.csv").read_text())
            self.rows = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
            if a.mode == "realtime":
                self.events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
            return json.loads((out / "results.json").read_text())

    async def test_refine_and_reuse(self):
        result = await self.exercise("--concurrency", "1,3", max_sessions=2)
        self.assertEqual(result["capacity"]["client_ccu"], 2)
        self.assertEqual(result["capacity"]["first_fail"], 3)
        self.assertEqual(result["capacity"]["verified_ccu"], 2)
        self.assertTrue(any(r.get("failure") == "rejected" for r in self.rows))
        self.assertTrue(any(e["type"] == "response.output_audio.delta" for e in self.events))
        self.assertNotIn("delta", self.events[0])
        self.assertEqual(self.rows[0]["accepted_packets"], 32)
        self.assertEqual(self.rows[0]["completed_units"], 16)
        ref = result["runs"][0]["reference"]
        self.assertEqual(ref["unit_lag_s"]["count"], 16)
        self.assertEqual(ref["first_audio_latency_s"]["count"], 0)
        self.assertEqual(ref["playback_reserve_s"], 0.08)
        self.assertEqual(ref["replies_with_audio_after_text"], 1)
        self.assertEqual(self.rows[0]["reference"]["units_done"], 16)
        self.assertEqual(result["runs"][1]["reference"]["unit_miss_rate"], 1)

    async def test_stall(self):
        result = await self.exercise(stall_ms=350, fault_unit=7)
        self.assertEqual(result["runs"][0]["status"], "FAIL")
        self.assertGreater(self.rows[0]["underruns"], 0)

    async def test_starvation(self):
        result = await self.exercise("--concurrency", "2", "--stagger", ".08", slow_first=True)
        self.assertEqual(result["runs"][0]["status"], "FAIL")
        self.assertEqual(sum(bool(r["issues"]) for r in self.rows), 1)

    async def test_disconnect(self):
        result = await self.exercise(disconnect=True)
        self.assertEqual(result["runs"][0]["failures"], {"disconnect": 1})

    async def test_offline(self):
        for mode in ("burst", "closed"):
            result = await self.exercise("--mode", mode, "--lengths", ".4", "--duration", ".05", "--concurrency", "2")
            self.assertEqual(result["runs"][0]["status"], "PASS")
            self.assertGreaterEqual(len(self.rows), 2)
            self.assertAlmostEqual(self.rows[0]["output_s"], 0.24)
            self.assertIsNone(self.rows[0]["ttfa_s"])

    async def test_grouped_silence(self):
        result = await self.exercise("--scenario", "silence", "--playback-ms", "320", group=2)
        self.assertEqual(result["runs"][0]["status"], "PASS")
        self.assertAlmostEqual(self.rows[0]["output_fps"], 12.5)

    async def test_drain_timeout(self):
        result = await self.exercise("--final-timeout", ".05", stall_ms=400, fault_unit=15)
        self.assertEqual(result["runs"][0]["failures"], {"timeout": 1})


class NativeFixture(unittest.IsolatedAsyncioTestCase):
    """Reduced wire fields from SGLang-Omni 280eea0, independent of the synthetic server."""

    async def test_native_receipts(self):
        from unittest.mock import AsyncMock, Mock

        from aiohttp import WSMsgType

        from benchmarks.s2s import client

        events = [
            {"type": "sglang.input_audio.accepted", "seq": 0, "accepted_end_ms": 160},
            {"type": "sglang.unit.done", "unit_id": "unit_0"},
            {"type": "sglang.unit.done", "unit_id": "unit_1"},
            {"type": "response.output_audio.delta", "delta": "AAAAAA=="},
            {"type": "sglang.input_audio.ended", "accepted_end_ms": 160, "tail_policy": "pad"},
            {"type": "response.done", "response": {"status": "completed"}},
            {
                "type": "sglang.input_audio.drained",
                "accepted_end_ms": 160,
                "consumed_ms": 160,
                "padding_ms": 0,
                "discarded_ms": 0,
            },
        ]
        for discarded in (0, 1):
            events[-1]["discarded_ms"] = discarded
            ws = AsyncMock()
            ws.receive.side_effect = [Mock(type=WSMsgType.TEXT, json=Mock(return_value=e)) for e in events]
            trace = {"units": [], "audio": []}
            if discarded:
                with self.assertRaisesRegex(ValueError, "incomplete input"):
                    await client.listen(ws, 0, {}, trace, 160)
            else:
                await client.listen(ws, 0, {}, trace, 160)
                self.assertEqual(trace["audio"][0][1], 2)
                self.assertEqual([t for _, _, t in trace["units"]], [None, None])

    def test_mixed_wav_resampling(self):
        import numpy as np
        import soundfile as sf

        from benchmarks.s2s.audio import source

        with tempfile.TemporaryDirectory() as folder:
            wav = str(Path(folder) / "caller.wav")
            sf.write(wav, np.full((16000, 2), 0.25), 16000)
            pcm = source(cli.parse(["--wav", wav, "--scenario", "mixed"]), 24000)
            self.assertEqual(len(pcm), 48000)
            self.assertGreater(pcm[1000], 0)
            self.assertFalse(pcm[24000:].any())
