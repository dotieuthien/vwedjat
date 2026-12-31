"""python -m unittest benchmarks.test_benchmarks: the metrics, and every load mode against a
fake server (no model, no network)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from array import array
from pathlib import Path

import numpy as np
import soundfile as sf
from aiohttp import web

from benchmarks import baseline, datasets, report, server, wer
from benchmarks.__main__ import capacity_of, dump, main, measured_at, next_refine, parse, verified_capacity
from benchmarks.datasets import Sample
from benchmarks.load import Client


def sample(i: int, seconds: float = 0.3) -> Sample:
    """Its audio is the value i + 1 throughout, so that the fake server can tell what it hears."""
    buf = io.BytesIO()
    sf.write(buf, np.full(int(16000 * seconds), i + 1, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    return Sample(f"s{i}", f"Sample number {i}.", buf.getvalue(), seconds)


class Fake:
    """/v1/audio/transcriptions and /v1/realtime answering "sample number <i>" for s<i>."""

    def __init__(self, fail_every: int = 0):
        self.fail_every, self.n, self.sglang = fail_every, 0, False
        self.busy_handshakes = 0  # realtime handshakes still to refuse with 503
        self.ga_session = False   # open a session with session.created (GA) instead of transcription_session.created
        self.in_flight = self.max_in_flight = 0  # transcriptions being answered
        self.blank_first = False  # realtime: an empty and a blank partial as soon as the session opens
        self.no_partials = False  # realtime: the final text only
        # realtime, as a streaming model: the text of each sample it hears (echo), done at
        # `speed` x real time (None: at once), with audio_end_ms in its partials (progress);
        # silent: no event after the session opens; stop_reading: reads nothing for that many
        # seconds; max_sessions: refuses more open at once; handshake_delay before it accepts
        self.echo, self.speed, self.progress, self.silent = False, None, False, False
        self.stop_reading, self.max_sessions, self.handshake_delay = 0.0, None, 0.0
        self.early_final = False  # realtime: the final text at the first packet, the rest of the audio not heard
        self.sessions = self.open_sessions = 0
        # what goes wrong with some sessions, by the order they opened in (from 0): their own speed;
        # an audio time after which their text is dropped, or their connection; for all of them,
        # (from, seconds) of audio time during which no work is done, caught up at once after it;
        # and the audio seconds a second the server can do in all, shared by the open sessions
        self.speeds, self.drop_text, self.disconnect, self.stall, self.capacity = {}, {}, {}, None, None
        self.metrics = False  # GET /metrics with the audio counters and backlog gauge
        self.processed_counter = True  # False: received and backlog only
        self.received_s = self.processed_s = 0.0
        self.transcribe_delay = 0.01
        app = web.Application()
        app.router.add_post("/v1/audio/transcriptions", self.transcribe)
        app.router.add_get("/v1/realtime", self.realtime)
        app.router.add_get("/metrics", self.prometheus)
        self.loop = asyncio.new_event_loop()
        self.runner = web.AppRunner(app)
        self.loop.run_until_complete(self.runner.setup())
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        self.loop.run_until_complete(site.start())
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def close(self):
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()

    async def transcribe(self, request):
        form = await request.post()
        self.n += 1
        if self.fail_every and self.n % self.fail_every == 0:
            return web.Response(status=503, text="busy")
        text = "SAMPLE NUMBER " + form["file"].filename[1:].split(".")[0]
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(self.transcribe_delay)
        self.in_flight -= 1
        if form.get("stream") != "true":
            return web.json_response({"text": text})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for part in (text[:7], text[7:]):
            await resp.write(f"data: {json.dumps({'type': 'transcript.text.delta', 'delta': part})}\n\n".encode())
        await resp.write(f"data: {json.dumps({'type': 'transcript.text.done', 'text': text})}\n\n".encode())
        return resp

    async def prometheus(self, request):
        if not self.metrics:
            return web.Response(status=404)
        return web.Response(text=f'vwedjat_audio_input_seconds_total{{model="m"}} {self.received_s}\n'
                                 + (f'vwedjat_audio_processed_seconds_total{{model="m"}} {self.processed_s}\n'
                                    if self.processed_counter else "") +
                                 f'vwedjat_audio_backlog_seconds{{model="m"}} {self.received_s - self.processed_s}\n')

    async def realtime(self, request):
        if self.busy_handshakes > 0:
            self.busy_handshakes -= 1
            return web.Response(status=503, text="busy")
        if self.max_sessions is not None and self.open_sessions >= self.max_sessions:
            return web.Response(status=503, text="busy")
        self.open_sessions += 1
        try:
            await asyncio.sleep(self.handshake_delay)
            ws = web.WebSocketResponse()
            try:
                await ws.prepare(request)
            except ConnectionResetError:  # the client gave up on the handshake
                return ws
            ws["index"] = self.sessions
            self.sessions += 1
            if self.early_final:
                return await self.early_final_realtime(ws)
            if self.sglang:
                return await self.sglang_realtime(ws)
            if self.echo:
                return await self.echo_realtime(ws)
            return await self.plain_realtime(ws)
        finally:
            self.open_sessions -= 1

    async def early_final_realtime(self, ws):
        await ws.send_json({"type": "session.created"})
        async for msg in ws:
            kind = json.loads(msg.data)["type"]
            if kind == "session.update":
                await ws.send_json({"type": "session.updated"})
            elif kind == "session.close":
                await ws.send_json({"type": "session.closed"})
            elif kind == "input_audio_buffer.append" and not ws.get("said"):
                ws["said"] = True
                for event in ([{"type": "response.output_text.done", "text": "SAMPLE NUMBER"},
                               {"type": "sglang.input_audio.drained"}] if self.sglang else
                              [{"type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "SAMPLE NUMBER"}]):
                    await ws.send_json(event)
        return ws

    async def echo_realtime(self, ws):
        """A stream of samples: a partial with each sample's text once its audio is done."""
        await ws.send_json({"type": "transcription_session.created", "session": {"input_sample_rate": 16000}})
        if self.stop_reading:
            await asyncio.sleep(self.stop_reading)
            return ws
        # the audio as runs of one value: [value, end sample]
        segs, state = [], dict(committed=False, first=None, done=0, total=0, next=0, text=[])
        me, sent_to = ws["index"], self.drop_text.get(ws["index"], math.inf)

        async def work():
            last = time.perf_counter()
            while True:
                await asyncio.sleep(0.01)
                if state["first"] is None:
                    last = time.perf_counter()
                    continue
                speed, now = self.speeds.get(me, self.speed), time.perf_counter()
                if self.capacity is not None:
                    target = min(state["total"], state["done"] + int((now - last) * self.capacity / self.open_sessions * 16000))
                else:
                    target = state["total"] if speed is None else min(state["total"], int(speed * (now - state["first"]) * 16000))
                last = now
                if self.stall and self.stall[0] <= now - state["first"] < sum(self.stall):
                    continue
                if state["done"] / 16000 >= self.disconnect.get(me, math.inf):
                    await ws.close()
                    return
                while state["next"] < len(segs) and (segs[state["next"] - 1][1] if state["next"] else 0) < target:
                    v = segs[state["next"]][0]
                    end = segs[state["next"]][1]
                    state["next"] += 1
                    if v <= 0 or end / 16000 > sent_to:
                        continue
                    state["text"].append(f"SAMPLE NUMBER {v - 1}. ")
                    if not self.silent:
                        event = {"type": "conversation.item.input_audio_transcription.delta", "delta": state["text"][-1]}
                        if self.progress:
                            event["audio_end_ms"] = target / 16
                        await ws.send_json(event)
                if self.progress and not self.silent and target > state["done"]:
                    await ws.send_json({"type": "vwedjat.input_audio.processed", "audio_end_ms": target / 16})
                self.processed_s += (target - state["done"]) / 16000
                state["done"] = target
                if state["committed"] and target == state["total"] and state["next"] == len(segs):
                    if not self.silent:
                        await ws.send_json({"type": "conversation.item.input_audio_transcription.completed",
                                            "transcript": "".join(state["text"])})
                    return

        worker = asyncio.create_task(work())
        try:
            async for msg in ws:
                event = json.loads(msg.data)
                if event["type"] == "input_audio_buffer.append":
                    pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                    starts = np.concatenate([[0], np.flatnonzero(np.diff(pcm)) + 1])
                    for a, b in zip(starts, list(starts[1:]) + [len(pcm)]):
                        if segs and segs[-1][0] == pcm[a]:
                            segs[-1][1] += int(b - a)
                        else:
                            segs.append([int(pcm[a]), state["total"] + int(b)])
                    state["total"] += len(pcm)
                    self.received_s += len(pcm) / 16000
                    if state["first"] is None:
                        state["first"] = time.perf_counter()
                elif event["type"] == "input_audio_buffer.commit":
                    state["committed"] = True
                    await asyncio.wait_for(asyncio.shield(worker), 30)
                    if self.silent:  # say nothing, and keep the connection until the client leaves
                        async for _ in ws:
                            pass
                    break
        finally:
            worker.cancel()
        await ws.close()
        return ws

    async def plain_realtime(self, ws):
        created = "session.created" if self.ga_session else "transcription_session.created"
        await ws.send_json({"type": created, "session": {"input_sample_rate": 16000}})
        if self.blank_first:
            for blank in ("", " "):
                await ws.send_json({"type": "conversation.item.input_audio_transcription.delta", "delta": blank})
        n_bytes = -10**9 if self.no_partials else 0
        async for msg in ws:
            event = json.loads(msg.data)
            if event["type"] == "input_audio_buffer.append":
                n_bytes += len(event["audio"])
                if n_bytes > 1000:
                    await ws.send_json({"type": "conversation.item.input_audio_transcription.delta", "delta": "SAMPLE "})
                    n_bytes = -10**9
            elif event["type"] == "input_audio_buffer.commit":
                if not self.no_partials:
                    await ws.send_json({"type": "conversation.item.input_audio_transcription.delta", "delta": "NUMBER"})
                await ws.send_json({"type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "SAMPLE NUMBER"})
                break
        await ws.close()
        return ws


    async def sglang_realtime(self, ws):
        """SGLang-Omni's native session: no text before session.update, numbered appends."""
        await ws.send_json({"type": "session.created"})
        updated, seq, n_bytes = False, 0, 0
        async for msg in ws:
            event = json.loads(msg.data)
            if event["type"] == "session.update":
                updated = True
                await ws.send_json({"type": "session.updated"})
                if self.blank_first:
                    for blank in ("", " "):
                        await ws.send_json({"type": "response.output_text.delta", "delta": blank})
                if self.no_partials:
                    n_bytes = -10**9
            elif not updated or (event["type"] == "input_audio_buffer.append" and event["sglang"]["seq"] != seq):
                await ws.send_json({"type": "error", "error": {"message": f"unexpected {event['type']}"}})
            elif event["type"] == "input_audio_buffer.append":
                seq, n_bytes = seq + 1, n_bytes + len(event["audio"])
                if n_bytes > 1000:
                    await ws.send_json({"type": "response.output_text.delta", "delta": "SAMPLE "})
                    n_bytes = -10**9
            elif event["type"] == "sglang.input_audio.end":
                if not self.no_partials:
                    await ws.send_json({"type": "response.output_text.delta", "delta": "NUMBER"})
                await ws.send_json({"type": "response.output_text.done", "text": "SAMPLE NUMBER"})
                await ws.send_json({"type": "sglang.input_audio.drained"})
            elif event["type"] == "session.close":
                await ws.send_json({"type": "session.closed"})
                break
        await ws.close()
        return ws


class ResourceWindow(unittest.TestCase):
    def test_resource_monitor_counts_the_processes_of_the_server(self):
        class Gone(Exception):
            pass

        class Process:
            def __init__(self, pid, cpu, rss, children=()):
                self.pid, self.cpu, self.rss, self.kids = pid, cpu, rss, list(children)

            def children(self, recursive):
                assert recursive
                return self.kids

            def cpu_times(self):
                if self.cpu is None:
                    raise Gone
                return types.SimpleNamespace(user=self.cpu, system=1.0)

            def memory_info(self):
                return types.SimpleNamespace(rss=self.rss * 2**20)

        worker = Process(2, 4.0, 300)
        monitor = server.ResourceMonitor.__new__(server.ResourceMonitor)
        monitor._psutil, monitor.process = types.SimpleNamespace(Error=Gone), Process(1, 2.0, 100, [worker])
        monitor._children, monitor._listed, monitor._cpu = [], float("-inf"), {}
        self.assertEqual(monitor._tree(), (8.0, 400.0))
        worker.cpu = None  # ended: its CPU seconds stay, its memory does not
        self.assertEqual(monitor._tree(), (8.0, 100.0))

    def test_excludes_warmup_and_drain(self):
        monitor = server.ResourceMonitor.__new__(server.ResourceMonitor)
        monitor.pid = 123
        monitor.host = [(0, 0, 900), (1, 1, 10), (3, 6, 30), (4, 8, 800)]
        monitor.device = [(0, 100, 800), (1, 20, 60), (3, 60, 80), (4, 100, 900)]
        seen = monitor.between(1, 3)
        self.assertEqual(seen["server_process"], dict(pid=123, samples=2, cpu_cores=2.5, cpu_cores_peak_1s=2.5,
                                                      rss_mean_mib=20, rss_max_mib=30))
        self.assertEqual(seen["gpu"]["util_mean"], 40)
        self.assertEqual(seen["gpu"]["mem_max_mib"], 80)
        self.assertIsNone(monitor.between(1, 2)["server_process"]["cpu_cores"])
        monitor.reset()
        self.assertIsNone(monitor.between(1, 3)["server_process"]["rss_max_mib"])
        self.assertIsNone(monitor.between(1, 3)["gpu"])

    def test_power_energy_and_unknown_sensors(self):
        monitor = server.ResourceMonitor.__new__(server.ResourceMonitor)
        monitor.pid, monitor.host = None, []
        # time, util, MiB, W, SM MHz, memory MHz, C, throttle bits, J
        monitor.device = [(0, 9, 9, 999, 1, 1, 99, 8, 0), (1, 50, 60, 200, 2500, 10501, 60, 4, 1000),
                          (2, 50, 60, 300, 2700, 10501, 64, 0, 1250), (3, 50, 60, None, None, None, None, None, None)]
        seen = monitor.between(1, 3)["gpu"]
        self.assertEqual((seen["power_mean_w"], seen["power_max_w"], seen["energy_j"]), (250, 300, 250))
        self.assertEqual((seen["sm_clock_mean_mhz"], seen["temperature_max_c"], seen["throttle_reasons"]), (2600, 64, 4))
        self.assertIsNone(monitor.between(3, 3)["gpu"]["power_mean_w"])  # not reported is unknown, not 0

    def test_busiest_second(self):
        idle_then_busy = [(t / 10, max(0, t - 20) * 0.4) for t in range(41)]  # 4 cores after 2 s
        self.assertAlmostEqual(server.busiest_second(idle_then_busy), 4)


class Metrics(unittest.TestCase):
    def test_wer_normalizes_case_and_punctuation(self):
        self.assertEqual(wer.score("Hello, World!", "hello world").errors, 0)
        e = wer.score("the cat sat", "the hat sat down")
        self.assertEqual((e.substitutions, e.insertions, e.deletions, e.hits), (1, 1, 0, 2))
        self.assertIsNone(wer.score("", "anything"))

    def test_corpus_wer_counts_words_not_samples(self):
        c = wer.corpus([wer.Edits(hits=9, substitutions=1), wer.Edits(deletions=1)])  # 2 errors over 11 words
        self.assertAlmostEqual(c["wer"], 2 / 11)
        self.assertAlmostEqual(c["wer_below_50"], 1 / 10)  # the second sample is 100% wrong
        self.assertEqual(c["n_above_50"], 1)

    def test_throughput_per_mode(self):
        closed = [dict(ok=True, seconds=2.0, repeat=1, wall_s=1.0), dict(ok=True, seconds=2.0, repeat=1, wall_s=1.0)]
        self.assertEqual(report.throughput("closed", closed), (4.0, 2.0))
        burst = [dict(ok=True, seconds=1.0, round=1, t_send=0.0, t_done=0.5),
                 dict(ok=True, seconds=1.0, round=2, t_send=10.0, t_done=10.5)]  # the gap is not counted
        self.assertEqual(report.throughput("burst", burst), (2.0, 2.0))
        sustain = [dict(ok=True, seconds=10.0, t_done=5.0, window=(0.0, 10.0)),
                   dict(ok=True, seconds=10.0, t_done=11.0, window=(0.0, 10.0))]  # after the window
        self.assertEqual(report.throughput("sustain", sustain), (1.0, 0.1))

    def test_pass_needs_p95_and_no_failure_not_protocol(self):
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=x, rtf=x, repeat=1, wall_s=1.0, t_send=0.0, t_done=x)
                for x in (0.1,) * 19 + (2.0,)]
        self.assertTrue(report.summarize("closed", 1, rows, sla=1.0, max_reject=0.0)["passed"])
        rows[-2]["latency_s"] = 2.0  # P90 still 0.29 s, P95 2 s
        level = report.summarize("closed", 1, rows, sla=1.0, max_reject=0.0)
        self.assertLess(level["p90_s"], 1.0)
        self.assertFalse(level["passed"])
        self.assertEqual(level["fail_reasons"], ["latency P95 2.000 > 1 s"])
        self.assertEqual(set(report.pcts([1.0])), {"p50_s", "p90_s", "p95_s", "p99_s"})
        self.assertEqual(set(level["by_length"]["0-5"]), {"n", "p50_s", "p90_s", "p95_s", "p99_s"})  # p90_s as before
        rows[-2]["latency_s"] = 0.1
        for r in rows:
            r.update(first_text_s=0.2, violations=[])
        rows[0]["violations"] = ["x"]  # counted, and the level still passes
        level = report.summarize("realtime", 1, rows, sla=1.0, max_reject=0.0)
        self.assertTrue(level["passed"] and level["violations"] == 1)

    def test_sla_per_metric(self):
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=0.1, rtf=0.1, first_text_s=1.5, repeat=1, wall_s=1.0,
                     t_send=0.0, t_done=1.0) for _ in range(10)]
        level = report.summarize("realtime", 1, rows, sla=1.0, max_reject=0.0)
        self.assertEqual(level["fail_reasons"], ["first text P95 1.500 > 1 s"])
        sla = dict(first_text=2.0, final=1.0, latency=1.0, delay=1.0)
        level = report.summarize("realtime", 1, rows, sla=sla, max_reject=0.0)
        self.assertTrue(level["passed"])
        self.assertEqual(level["sla"], {"first_text": 2.0, "final": 1.0})
        self.assertFalse(report.summarize("realtime", 1, rows, sla=dict(sla, final=0.05), max_reject=0.0)["passed"])

    def test_failures_rejections_and_retries_apart(self):
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=0.1, rtf=0.1, repeat=1, wall_s=1.0, t_send=0.0,
                     t_done=0.1, retries=2)] * 97
        rows += [dict(ok=False, rejected=True, seconds=1.0, repeat=1, wall_s=1.0, t_send=0.0, t_done=0.1, error="HTTP 503")] * 2
        rows += [dict(ok=False, rejected=False, seconds=1.0, repeat=1, wall_s=1.0, t_send=0.0, t_done=0.1, error="x")]
        level = report.summarize("closed", 1, rows, sla=1.0, max_reject=0.01)
        self.assertEqual((level["failed"], level["rejected"], level["retries"], level["retried"]), (1, 2, 194, 97))
        self.assertAlmostEqual(level["error_rate"], 0.01)
        self.assertEqual(level["fail_reasons"], ["1 failed", "2.0% rejected > 1.0%"])

    def test_occupancy(self):
        rows = [dict(a=0.0, b=10.0), dict(a=5.0, b=10.0), dict(a=None, b=3.0)]
        o = report.occupancy(rows, "a", "b", (0.0, 9.0), windows=3)
        self.assertEqual((o["min"], o["max"], o["windows"]), (1, 2, [1.0, 4 / 3, 2.0]))

    def test_backlog_trend_over_windows(self):
        self.assertIsNotNone(report.rising([2, 4, 6, 8, 10, 12]))  # steady growth
        self.assertIsNotNone(report.rising([2, 3, 3.5, 5, 7, 9]))
        self.assertIsNone(report.rising([5, 5, 5, 5, 5, 20]))      # a spike at the end
        self.assertIsNone(report.rising([5, 6, 5, 7, 5, 6]))       # noise around a level
        self.assertIsNone(report.rising([1.0, 1.5, 2.0, 2.5, 2.8, 2.9]))  # grows by less than 2
        self.assertIsNone(report.rising([20, 18, 16, 14, 12, 10]))  # draining

    def test_growing_backlog_fails_within_the_sla(self):
        # 10 requests a second for 60 s, each later than the last: delay 0.1 -> 0.9 s, P95 within 1 s
        rows = []
        for i in range(600):
            due = i / 10
            delay = 0.1 + 0.8 * i / 599
            rows.append(dict(ok=True, rejected=False, seconds=1.0, t_due=due, t_send=due, t_done=due + delay,
                             delay_s=delay, latency_s=delay, rtf=delay, window=(0.0, 60.0)))
        level = report.summarize("sustain", 8, rows, sla=1.0, max_reject=0.0)
        self.assertLess(level["p95_s"], 1.0)
        self.assertTrue(level["backlog_growing"])
        self.assertEqual(level["status"], report.FAIL)
        self.assertTrue(level["fail_reasons"][0].startswith("not sustainable: requests due and not answered grew"),
                        level["fail_reasons"])
        self.assertEqual(len(level["delay_p95_windows_s"]), 6)
        # the same delays in any order: no trend, the level passes
        delays = [r["delay_s"] for r in rows]
        np.random.default_rng(0).shuffle(delays)
        for r, d in zip(rows, delays):
            r.update(delay_s=d, latency_s=d, t_done=r["t_due"] + d)
        level = report.summarize("sustain", 8, rows, sla=1.0, max_reject=0.0)
        self.assertEqual(level["status"], report.PASS, level["fail_reasons"])

    def test_no_trend_over_a_pass_over_the_samples(self):
        # the suite's live sessions: N start together and end one after the other, so the finals
        # awaited rise by design; only a level of a set duration is read for a trend
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=2.0 - 0.1 * i, rtf=0.1, first_text_s=0.2, t_send=0.0,
                     t_open=0.0, t_audio=0.0, t_commit=0.1 * i, t_final=2.0, t_close=2.0, t_done=2.0,
                     repeat=1, wall_s=2.0, packets=10, late_packets=0, send_lag_max_s=0.0) for i in range(20)]
        self.assertIsNotNone(report.rising(report.occupancy(rows, "t_commit", "t_final", (0.0, 2.0))["windows"]))
        level = report.summarize("realtime", 20, rows, sla=3.0, max_reject=0.0)
        self.assertFalse(level["backlog_growing"])
        self.assertEqual(level["status"], report.PASS, level["fail_reasons"])

    def test_packet_lag_weights_each_packet_once(self):
        def session(lags, warm=False):
            return dict(ok=True, rejected=False, seconds=1.0, latency_s=0.1, rtf=0.1, first_text_s=0.2,
                        t_send=0.0, t_done=1.0, repeat=1, wall_s=1.0, warm=warm, packets=len(lags),
                        late_packets=sum(x > 0.05 for x in lags), send_lag_max_s=max(lags), _send_lags=lags)

        rows = [session([0.8] * 100, warm=True), session([0.001] * 99), session([0.101])]
        level = report.summarize("realtime", 2, rows, sla=1.0, max_reject=0.0)
        self.assertEqual(level["send_lag_p95_s"], 0.001)
        self.assertAlmostEqual(level["session_max_send_lag_p95_s"], 0.096)
        self.assertEqual(level["send_lag_max_s"], 0.101)
        self.assertEqual(level["status"], report.PASS)

    def test_late_client_makes_a_level_invalid(self):
        def rows(late):
            return [dict(ok=True, rejected=False, seconds=1.0, latency_s=0.1, rtf=0.1, first_text_s=0.2, t_send=0.0,
                         t_done=1.0, repeat=1, wall_s=1.0, packets=100, late_packets=late, send_lag_max_s=0.06 if late else 0.01)
                    for _ in range(10)]
        self.assertEqual(report.summarize("realtime", 8, rows(1), sla=1.0, max_reject=0.0)["status"], report.PASS)
        level = report.summarize("realtime", 8, rows(2), sla=1.0, max_reject=0.0)  # 2% > 1%
        self.assertEqual((level["status"], level["passed"]), (report.INVALID, False))
        self.assertIn("event loop sent 2.0% of its packets over 50 ms late", level["invalid_reasons"][0])
        self.assertEqual(report.summarize("realtime", 8, rows(2), sla=1.0, max_reject=0.0, max_late_share=0.05)["status"],
                         report.PASS)
        # failing and late: INVALID, the failure kept apart
        bad = rows(5)
        for r in bad:
            r["latency_s"] = 3.0
        level = report.summarize("realtime", 8, bad, sla=1.0, max_reject=0.0)
        self.assertEqual(level["status"], report.INVALID)
        self.assertEqual(level["fail_reasons"], ["final text P95 3.000 > 1 s"])

    def test_capacity_leaves_invalid_levels_out(self):
        st = lambda **kw: {n: dict(status=v) for n, v in kw.items()}  # noqa: E731
        lv = lambda *pairs: {n: dict(status=v) for n, v in pairs}  # noqa: E731
        P, F, I = report.PASS, report.FAIL, report.INVALID  # noqa: E741
        self.assertEqual(capacity_of(lv((8, P), (16, P), (32, F))), (16, 32, None))
        self.assertEqual(capacity_of(lv((8, P), (16, I))), (8, None, 16))       # the client, not the server
        self.assertEqual(capacity_of(lv((8, P), (16, P), (32, I), (64, F))), (16, 64, 32))
        self.assertEqual(capacity_of(lv((8, I))), (None, None, 8))
        self.assertEqual(capacity_of(lv((8, F), (16, P))), (None, 8, None))     # a pass above a fail does not count
        self.assertEqual(st(), {})

    def test_stream_phases_leave_out_the_handshake_and_the_final(self):
        # connecting 0-1 s, open 1-7 s, sending audio 2-5 s, awaiting the final 5-6 s
        rows = [dict(ok=True, rejected=False, seconds=3.0, latency_s=1.0, rtf=1.0, first_text_s=0.5, t_send=0.0,
                     t_open=1.0, t_audio=2.0, t_commit=5.0, t_final=6.0, t_close=7.0, t_done=7.0, packets=30,
                     late_packets=0, send_lag_max_s=0.0, window=(0.0, 8.0))]
        st = report.summarize("realtime", 1, rows, sla=2.0, max_reject=0.0)["streams"]
        self.assertEqual(st["target"], 1)
        self.assertAlmostEqual(st["websockets"]["mean"], 6 / 8)
        self.assertAlmostEqual(st["sending_audio"]["mean"], 3 / 8)
        self.assertAlmostEqual(st["awaiting_final"]["mean"], 1 / 8)

    def test_next_refine(self):
        self.assertEqual(next_refine(32, 64, 0.05), 48)
        self.assertIsNone(next_refine(32, 33, 0.05))  # one user apart
        self.assertIsNone(next_refine(100, 104, 0.05))  # within 5 %
        self.assertEqual(next_refine(2.0, 4.0, 0.05), 3.0)
        self.assertIsNone(next_refine(None, 8, 0.05))  # nothing passed
        self.assertIsNone(next_refine(8, float("inf"), 0.05))

    def test_uniform_lengths_join_whole_utterances(self):
        src = [sample(i, x) for i, x in enumerate((0.3, 0.4, 0.5, 0.6, 0.35, 1.1, 2.0))]
        made = datasets.uniform(src, 1.0, 6, tol=0.25, seed=0)
        self.assertEqual(made[0].id, "s5")  # the utterance already that long comes first
        self.assertTrue(all(abs(m.seconds - 1.0) <= 0.25 for m in made), [m.seconds for m in made])
        self.assertEqual(len({m.id for m in made}), 6)
        joined = next(m for m in made if "+" in m.id)
        parts = joined.id.split("+")
        self.assertEqual(joined.text, " ".join(f"Sample number {p[1:]}." for p in parts))
        self.assertEqual([m.id for m in datasets.uniform(src, 1.0, 6, tol=0.25, seed=0)], [m.id for m in made])
        self.assertEqual([m.id for m in datasets.uniform(src, 1.0, 3, tol=0.25, seed=0)], [m.id for m in made[:3]])
        self.assertNotEqual([m.id for m in datasets.uniform(src, 1.0, 6, tol=0.25, seed=1)], [m.id for m in made])
        with self.assertRaises(SystemExit):
            datasets.uniform(src, 1.0, 1000, tol=0.25)

    def test_server_gauges(self):
        snaps = [server.parse('vwedjat_stage_queue_reqs{model="m",stage="encoder"} 2\n'
                              'vwedjat_num_active_requests{model="m"} 10\n'),
                 server.parse('vwedjat_stage_queue_reqs{model="m",stage="encoder"} 4\n'
                              'vwedjat_num_active_requests{model="m"} 12\n')]
        g = server.gauges(snaps)
        self.assertEqual(g["queued"]["encoder"], dict(mean=3.0, max=4.0))
        self.assertEqual(g["active_requests"]["m"], dict(mean=11.0, max=12.0))

    def test_snapshots_share_their_keys(self):
        # hundreds are kept during a level: with keys of their own they slow every garbage
        # collection, which stops the event loop that sends the audio
        keys = {}
        a, b = (server.parse('x_total{model="m",stage="s"} 1', keys) for _ in range(2))
        self.assertIs(next(iter(a)), next(iter(b)))
        self.assertEqual(a, server.parse('x_total{model="m",stage="s"} 1'))  # the same without
        # a server that makes up new series for ever does not fill the memory
        for i in range(server.MAX_SERIES + 10):
            server.parse(f'x_total{{model="m{i}"}} 1', keys)
        self.assertEqual(len(keys), server.MAX_SERIES)

    def test_server_delta(self):
        before = server.parse('vwedjat_stage_batch_size_count{model="m",stage="asr"} 2\n'
                              'vwedjat_stage_batch_size_sum{model="m",stage="asr"} 2\n'
                              'vwedjat_stage_busy_seconds_total{model="m",stage="asr"} 1\n')
        after = server.parse('# TYPE x counter\n'
                             'vwedjat_stage_batch_size_count{model="m",stage="asr"} 6\n'
                             'vwedjat_stage_batch_size_sum{model="m",stage="asr"} 14\n'
                             'vwedjat_stage_busy_seconds_total{model="m",stage="asr"} 3\n')
        st = server.delta(before, after, 4.0)["stages"]["asr"]
        self.assertEqual(st["batches"], 4)
        self.assertEqual(st["batch_size_mean"], 3.0)
        self.assertEqual(st["busy"], 0.5)


class Modes(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.samples = [sample(i) for i in range(5)]
        self.refs = {s.id: s.text for s in self.samples}

    def tearDown(self):
        self.fake.close()

    def run_level(self, mode, rows, n):
        report.score_rows(rows, self.refs, {s.id: "SAMPLE NUMBER " + s.id[1:] for s in self.samples})
        return report.summarize(mode, n, rows, sla=1.0, max_reject=0.0)

    def test_closed_sends_every_sample_once_per_repeat(self):
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).closed(self.samples, 2, 2, warmup=1))
        self.assertEqual(sorted(r["id"] for r in rows), sorted([s.id for s in self.samples] * 2))
        level = self.run_level("closed", rows, 2)
        self.assertEqual((level["ok"], level["wer"], level["match"]), (10, 0.0, 1.0))
        self.assertTrue(level["passed"])

    def test_stream_reads_events(self):
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10, stream=True).closed(self.samples, 2, 1, warmup=0))
        self.assertTrue(all(r["ok"] and r["deltas_match"] and r["text_ttft_s"] is not None for r in rows))
        self.assertIn("first_text_p90_s", self.run_level("closed", rows, 2))

    def test_burst_users_send_different_samples(self):
        client = Client(self.fake.url, "m", "en", 10)
        rows = asyncio.run(client.burst(self.samples, 3, 2))
        self.assertEqual(len(rows), 6)
        for rnd in (1, 2):
            self.assertEqual(len({r["id"] for r in rows if r["round"] == rnd}), 3)
        level = self.run_level("burst", rows, 3)
        self.assertGreaterEqual(level["round_p95_s"], 0.01)  # every reply of a round takes 10 ms
        self.assertGreaterEqual(level["round_max_s"], level["p99_s"])

    def test_sustain_paces_by_utterance_length(self):
        t = time.perf_counter()
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).sustain(self.samples, 2, 1.5, 0.3, 0))
        self.assertGreater(time.perf_counter() - t, 1.5)
        self.assertGreaterEqual(len(rows), 2 * int(1.5 / 0.3) - 2)  # one utterance per 0.3 s per user
        level = self.run_level("sustain", rows, 2)
        self.assertEqual(level["metric"], "delay_s")
        self.assertLess(level["p95_s"], 0.5)
        self.assertFalse(level["backlog_growing"])
        self.assertLessEqual(level["backlog"]["max"], 2)  # a fast server: each reply in before the next utterance ends

    def test_poisson_arrivals_capped_in_flight(self):
        client = Client(self.fake.url, "m", "en", 10)
        rows = asyncio.run(client.poisson(self.samples, 40.0, 1.0, 0.0, 0, max_concurrency=2))
        self.assertGreater(len(rows), 20)  # about 40
        self.assertLessEqual(self.fake.max_in_flight, 2)
        self.assertTrue(all(r["delay_s"] >= r["latency_s"] for r in rows))
        level = report.summarize("sustain", 2, rows, sla=1.0, max_reject=0.0, rate=40.0)
        self.assertEqual(level["request_rate"], 40.0)
        self.assertAlmostEqual(level["offered_rps"], len(rows) / 1.0)  # what arrived, not the rate asked for
        self.assertIsNotNone(level["wait_p95_s"])
        again = asyncio.run(client.poisson(self.samples, 40.0, 1.0, 0.0, 0, max_concurrency=2))
        self.assertEqual(len(again), len(rows))  # the same seed, the same arrivals
        # inf: max_concurrency always in flight
        self.fake.max_in_flight = 0
        rows = asyncio.run(client.poisson(self.samples, float("inf"), 0.3, 0.0, 0, max_concurrency=3))
        self.assertEqual(self.fake.max_in_flight, 3)
        self.assertGreater(len(rows), 10)

    def test_realtime_session(self):
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:2], 2, 1, 0, 100, 0))
        self.assertTrue(all(r["ok"] and not r["violations"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertIsNotNone(rows[0]["first_text_s"])

        level = report.summarize("realtime", 2, rows, sla=1.0, max_reject=0.0)
        self.assertIsNone(level["send_lag_p95_s"])
        self.assertIsNone(level["session_max_send_lag_p95_s"])

    def test_realtime_cadence_at_the_pace_of_speech(self):
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:1], 1, 1, 0, 100, 1))
        r = rows[0]
        self.assertEqual((r["packets"], r["late_packets"]), (3, 0))  # 0.3 s in 100 ms packets, none late
        self.assertLess(r["send_lag_max_s"], 0.05)
        self.assertEqual(len(r["_send_lags"]), r["packets"])
        level = report.summarize("realtime", 1, rows, sla=1.0, max_reject=0.0)
        self.assertAlmostEqual(level["send_lag_p95_s"], np.percentile(r["_send_lags"], 95))
        # the first text comes after the first 1000 bytes of audio, timed from the audio start
        self.assertGreater(r["first_text_s"], 0.05)
        self.assertLess(r["first_text_s"], r["t_done"] - r["t_send"])
        self.assertAlmostEqual(r["t_commit"] - r["t_send"], r["connect_s"] + 0.3, delta=0.05)

    def test_realtime_session_ga_created_event(self):
        # a server of the GA Realtime API opens with session.created
        self.fake.ga_session = True
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:2], 2, 1, 0, 100, 0))
        self.assertTrue(all(r["ok"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)

    def test_realtime_for_a_duration(self):
        # 3 users for 1.5 s at the pace of speech: each streams sample after sample, never one
        # another is streaming
        client = Client(self.fake.url, "m", "en", 10)
        rows = asyncio.run(client.realtime_for(self.samples[:4], 3, 1.5, 0.0, 100, 1))
        self.assertGreater(len(rows), 3)
        level = self.run_level("realtime", rows, 3)
        st = level["streams"]
        self.assertEqual(st["target"], 3)
        self.assertGreater(st["websockets"]["mean"], 2.5)  # 0.3 s sessions, a few ms between them
        self.assertLessEqual(st["websockets"]["max"], 3)
        self.assertGreater(st["sending_audio"]["mean"], 2.0)
        self.assertLessEqual(st["sending_audio"]["mean"], st["websockets"]["mean"])
        self.assertEqual(level["status"], report.PASS)
        for r in rows:  # each phase in order
            self.assertTrue(r["t_send"] <= r["t_open"] <= r["t_audio"] <= r["t_commit"] <= r["t_final"] <= r["t_close"], r)
        self.assertEqual(level["late_packets"], 0)
        self.assertAlmostEqual(client.window[1] - client.window[0], 1.5)
        self.assertTrue(all(r["ok"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertEqual({r["user"] for r in rows}, {0, 1, 2})
        for a in rows:  # no two sessions of the same sample at once
            for b in rows:
                if a is not b and a["id"] == b["id"]:
                    self.assertTrue(a["t_done"] <= b["t_send"] or b["t_done"] <= a["t_send"], (a, b))

    def test_realtime_for_leaves_out_the_warm_up(self):
        # at the pace of speech, 0.3 s samples: users start at random within the 0.3 s warm-up
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime_for(self.samples, 4, 1.2, 0.3, 100, 1))
        self.assertGreater(len({round(r["t_send"], 2) for r in rows if r["k"] == 0}), 1)  # not all at once
        self.assertTrue(all(r["warm"] == (r["t_send"] < 0.3) for r in rows))
        self.assertTrue(all(r["warm"] for r in rows if r["k"] == 0))
        self.assertTrue(any(not r["warm"] for r in rows))

    def test_first_text_percentiles(self):
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=0.1, rtf=0.1, first_text_s=0.01 * i, repeat=1, wall_s=1.0)
                for i in range(1, 101)]
        level = report.summarize("realtime", 8, rows, sla=1.0, max_reject=0.0)
        self.assertAlmostEqual(level["first_text_p95_s"], 0.95, places=2)

    def test_realtime_session_sglang_protocol(self):
        self.fake.sglang = True
        client = Client(self.fake.url, "m", "en", 10, realtime_protocol="sglang")
        rows = asyncio.run(client.realtime(self.samples[:2], 2, 1, 0, 100, 0))
        self.assertTrue(all(r["ok"] and not r["violations"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertTrue(all(r["deltas_match"] and r["latency_s"] >= 0 for r in rows), rows)
        self.assertIsNotNone(rows[0]["first_text_s"])

    def test_realtime_retries_a_busy_handshake(self):
        for protocol in ("openai", "sglang"):
            self.fake.sglang, self.fake.busy_handshakes = protocol == "sglang", 2
            client = Client(self.fake.url, "m", "en", 10, realtime_protocol=protocol)
            rows = asyncio.run(client.realtime(self.samples[:1], 1, 1, 0, 100, 0))
            self.assertTrue(rows[0]["ok"] and rows[0]["text"] == "SAMPLE NUMBER", rows)
            self.assertEqual(rows[0]["retries"], 2)

    def test_first_text_skips_blank_partials_and_falls_back_to_the_final(self):
        for protocol in ("openai", "sglang"):
            self.fake.sglang = protocol == "sglang"
            client = Client(self.fake.url, "m", "en", 10, realtime_protocol=protocol)
            # an empty and a blank partial at once, the first text after the first packet (0.1 s)
            self.fake.blank_first, self.fake.no_partials = True, False
            r = asyncio.run(client.realtime(self.samples[:1], 1, 1, 0, 100, 1))[0]
            self.assertTrue(r["ok"], r)
            self.assertGreater(r["first_text_s"], 0.08, protocol)
            self.assertEqual(len(r["inter_chunk_s"]), 1, protocol)  # between SAMPLE and NUMBER only
            # no partial: the final text, after the 0.3 s of audio
            self.fake.blank_first, self.fake.no_partials = False, True
            r = asyncio.run(client.realtime(self.samples[:1], 1, 1, 0, 100, 1))[0]
            self.assertTrue(r["ok"], r)
            self.assertGreater(r["first_text_s"], 0.28, protocol)
            self.assertAlmostEqual(r["first_text_s"], r["t_final"] - r["t_audio"], places=6)

    def test_late_threshold_is_the_clients(self):
        # a threshold below any real lag: every packet is late
        r = asyncio.run(Client(self.fake.url, "m", "en", 10, late_s=-1.0).realtime(self.samples[:1], 1, 1, 0, 100, 1))[0]
        self.assertEqual(r["late_packets"], r["packets"])
        self.assertEqual(report.summarize("realtime", 1, [r], sla=1.0, max_reject=0.0)["status"], report.INVALID)

    def test_realtime_busy_past_the_retries_is_a_rejection(self):
        self.fake.busy_handshakes = 10**6
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:1], 1, 1, 0, 100, 0))
        self.assertTrue(rows[0]["rejected"] and not rows[0]["ok"], rows)
        level = report.summarize("realtime", 1, rows, sla=1.0, max_reject=0.0)
        self.assertEqual((level["failed"], level["rejected"]), (0, 1))

    def test_mixed_keeps_files_in_flight_next_to_the_sessions(self):
        client = Client(self.fake.url, "m", "en", 10)
        rows, up_rows, (lo, hi) = asyncio.run(client.mixed(self.samples[:2], self.samples, 2, 3, 1, 0, 100, 1, lead_s=0.1))
        self.assertTrue(all(r["ok"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertGreater(hi - lo, 0.25)  # the sessions' 0.3 s of audio at the pace of speech
        self.assertLess(min(r["t_send"] for r in up_rows), lo)  # files were in flight before the first session
        up = report.uploads(3, up_rows, (lo, hi))
        self.assertGreaterEqual(up["ok"], 3 * 5)  # three workers, 10 ms a file, for 0.3 s
        self.assertEqual(up["failed"], 0)
        self.assertGreater(up["rtfx"], 3.0)
        self.assertGreater(len({r["id"] for r in up_rows}), 3)  # the workers send different files
        # no files: the sessions alone
        rows, up_rows, _ = asyncio.run(client.mixed(self.samples[:1], self.samples, 1, 0, 1, 0, 100, 0))
        self.assertTrue(rows[0]["ok"] and not up_rows)

    def test_suite_tables(self):
        client = Client(self.fake.url, "m", "en", 10)
        levels = []
        files = self.run_level("closed", asyncio.run(client.closed(self.samples, 2, 1, warmup=0)), 2)
        levels.append(dict(files, table="files"))
        for tab, n_files in (("live", None), ("mixed", 0), ("mixed", 2)):
            rows, up_rows, window = asyncio.run(client.mixed(self.samples[:2], self.samples, 2, n_files or 0, 1, 0, 100, 0, lead_s=0.05))
            level = dict(self.run_level("realtime", rows, 2), table=tab)
            if n_files is not None:
                level.update(uploads=report.uploads(n_files, up_rows, window), first_text_later_p50_s=0.01 if n_files else None)
            levels.append(level)
        text = report.suite_tables(levels, dict(files, failed=0))
        self.assertEqual(sum(line.startswith("|---:") for line in text.splitlines()), 3)  # three tables
        self.assertIn("| files in flight | files RTFx | first text later (s) |", text)
        self.assertIn("| +0.010 |", text)
        self.assertEqual(sum(line.startswith("| 2 |") for line in text.splitlines()), 3)  # files, live, mixed with 2 files
        self.assertIn("| 1 |", text)  # the pass with one file at a time opens the first table
        # a table that was not measured is left out
        text = report.suite_tables([lv for lv in levels if lv["table"] == "mixed"], None)
        self.assertEqual(sum(line.startswith("|---:") for line in text.splitlines()), 1)
        self.assertNotIn("Whole files", text)

    def test_rejections_are_not_failures(self):
        self.fake.fail_every = 2
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).closed(self.samples, 1, 1, warmup=0))
        level = self.run_level("closed", rows, 1)
        self.assertEqual((level["failed"], level["rejected"]), (0, 2))
        self.assertFalse(level["passed"])

def stream_row(i, sent, client=None, server=None, window=(1.0, 10.0), pace=1.0, packet_s=0.1, **kw):
    """A continuous stream that sent packets of packet_s at `sent` (relative times), each due
    packet_s of audio after the last: its lag split as given (default none)."""
    sent = list(sent)
    due = [packet_s * (j + 1) / pace for j in range(len(sent))]
    client = list(client) if client is not None else [max(0.0, a - b) for a, b in zip(sent, due)]
    server = list(server) if server is not None else [0.0] * len(sent)
    late = kw.pop("late_s", 0.05)
    row = dict(id=f"x{i}", seconds=len(sent) * packet_s, ok=True, rejected=False, violations=[], stream=i, pace=pace,
               workload="continuous", t_send=-1.0, t_open=-0.9, t_ready=-0.5, handshake_s=0.5, t_audio=0.0,
               t_commit=(sent[-1] if sent else 0.5), t_final=(sent[-1] if sent else 0.5) + 0.2,
               t_close=(sent[-1] if sent else 0.5) + 0.3, latency_s=0.2, first_text_s=0.3, packets=len(sent),
               late_packets=sum(c > late for c in client), blocked_packets=sum(x > late for x in server),
               _sent=array("d", sent), _audio=array("d", [packet_s] * len(sent)),
               _send_lags=array("d", [a - b for a, b in zip(sent, due)]), _client_lags=array("d", client),
               _server_lags=array("d", server), _partials=array("d"), _progress=[], window=window)
    row["t_done"] = row["t_close"]
    row.update(kw)
    return row


class Continuous(unittest.TestCase):
    """Continuous realtime: what a level says it measured, and whose fault a shortfall is."""

    def level(self, rows, n, **kw):
        return report.summarize("realtime", n, rows, sla=1.0, max_reject=0.0, **kw)

    def test_on_time_streams_pass(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(4)]
        lv = self.level(rows, 4)
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"] + lv["invalid_reasons"])
        self.assertAlmostEqual(lv["fulfillment"], 1.0, places=2)
        self.assertAlmostEqual(lv["offered_audio_per_s"], 4.0, places=1)
        self.assertAlmostEqual(lv["streams"]["active_audio"]["mean"], 4.0, places=1)
        self.assertEqual(lv["verification"]["level"], "final-only")
        self.assertIsNone(lv["rtfx"])  # processed audio is the server's to say

    def test_warmup_packets_are_not_offered_load(self):
        # sending only during the warm-up (before 1 s), then nothing: none of it counts
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(9)]) for i in range(2)]
        lv = self.level(rows, 2)
        self.assertEqual(lv["offered_audio_s"], 0.0)
        self.assertNotEqual(lv["status"], report.PASS)

    def test_100_streams_sending_33_audio_per_s_never_pass(self):
        full = [0.1 * (j + 1) for j in range(100)]
        # (a) 33 streams send, 67 stop early: nothing at the client or the server says why
        rows = [stream_row(i, full if i < 33 else [0.1, 0.2]) for i in range(100)]
        lv = self.level(rows, 100)
        self.assertAlmostEqual(lv["offered_audio_per_s"], 33.0, delta=0.5)
        self.assertAlmostEqual(lv["fulfillment"], 0.33, delta=0.01)
        self.assertEqual(lv["status"], report.INVALID)
        self.assertIn("no sign of why", lv["invalid_reasons"][-1])
        # (b) the server's socket takes a packet every 0.3 s: backpressure, the server fails
        slow = [0.3 * (j + 1) for j in range(33)]
        rows = [stream_row(i, slow, client=[0.0] * 33, server=[0.2 * (j + 1) for j in range(33)]) for i in range(100)]
        lv = self.level(rows, 100)
        self.assertLess(lv["fulfillment"], 0.4)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertTrue(any(r.startswith("server backpressure") for r in lv["fail_reasons"]), lv["fail_reasons"])
        self.assertFalse(lv["invalid_reasons"])  # not put on the client
        # (c) the client's event loop is the one behind: INVALID, never a server capacity
        rows = [stream_row(i, slow) for i in range(100)]
        lv = self.level(rows, 100)
        self.assertEqual(lv["status"], report.INVALID)
        self.assertIn("event loop", lv["invalid_reasons"][0])
        self.assertEqual(capacity_of({50: dict(status=report.PASS), 100: lv}), (50, None, 100))

    def test_event_loop_lag_makes_a_level_invalid(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(2)]
        t = array("d", [0.01 * k for k in range(1000)])
        lags = array("d", [0.2 if k % 10 == 0 else 0.0 for k in range(1000)])
        lv = self.level(rows, 2, loop_lag=(t, lags))
        self.assertGreater(lv["loop_lag_p99_s"], 0.05)
        self.assertEqual(lv["status"], report.INVALID)

    def test_streams_that_did_not_open_are_not_run(self):
        rows = [stream_row(i, [], setup_failed=True, ok=False, error="not run: not every stream opened", not_run=True)
                for i in range(33)]
        rows += [dict(stream_row(i, []), setup_failed=True, ok=False, rejected=True, error="HTTP 503")
                 for i in range(33, 100)]
        lv = self.level(rows, 100)
        self.assertTrue(lv["not_run"])
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(lv["verification"]["status"], "not-run")
        self.assertIsNone(lv["fulfillment"])  # nothing measured: null, not 0
        report.verify_metrics(lv, dict(metrics_model=dict(label="m", status="matched"), time_coverage=1.0,
                                       audio=dict(received_per_s=0.0, processed_per_s=0.0)))
        self.assertEqual(lv["verification"]["status"], "not-run")
        self.assertEqual(lv["failed"], 0)  # the 33 that opened did nothing wrong
        self.assertIn("67 of 100 streams did not open", lv["fail_reasons"][-1])
        # out of open files at the client: its own limit
        for r in rows[33:]:
            r.update(rejected=False, error="OSError: too many open files", client_error=True)
        self.assertEqual(self.level(rows, 100)["status"], report.INVALID)

    def test_processing_lag_from_events(self):
        # the server says how far it got: 0.2 s behind, then falling behind by 0.3 s a second
        def row(i, behind):
            r = stream_row(i, [0.1 * (j + 1) for j in range(100)])
            r["_progress"] = [(t, max(0.0, t - behind(t))) for t in np.arange(0.5, 10.01, 0.25)]
            return r

        lv = self.level([row(i, lambda t: 0.2) for i in range(2)], 2)
        self.assertEqual((lv["verification"]["level"], lv["verification"]["status"]), ("events", "verified"))
        # 0.2 s behind at a report, up to 0.25 s more until the next one, and the packets sent since
        self.assertAlmostEqual(lv["processing_lag_p50_s"], 0.2 + 0.125, delta=0.11)
        self.assertGreater(lv["processing"]["processed_share"], 0.95)
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"])
        lv = self.level([row(i, lambda t: 0.2 + 0.3 * t) for i in range(2)], 2)
        self.assertTrue(lv["backlog_growing"])
        self.assertEqual(lv["status"], report.FAIL)
        self.assertTrue(any("processing lag" in r for r in lv["fail_reasons"]), lv["fail_reasons"])

    def test_server_metrics_verify_processing(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(2)]
        lv = self.level(rows, 2)
        mine = dict(metrics_model=dict(label="m", status="matched"), time_coverage=1.0)
        report.verify_metrics(lv, dict(mine, audio=dict(received_per_s=2.0, processed_per_s=2.0),
                                       audio_backlog=dict(mean=0.1, max=0.2, windows=[0.1] * 6)))
        self.assertEqual((lv["verification"]["level"], lv["verification"]["status"], lv["status"]),
                         ("metrics", "verified", report.PASS))
        self.assertEqual((lv["server_received_audio_per_s"], lv["rtfx"]), (2.0, 2.0))
        lv = self.level(rows, 2)
        report.verify_metrics(lv, dict(mine, audio=dict(received_per_s=2.0, processed_per_s=1.0),
                                       audio_backlog=dict(mean=3, max=6, windows=[1, 2, 3, 4, 5, 6])))
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(len(lv["fail_reasons"]), 2)  # processed 50 %, and the backlog grows
        # received only (vwedjat today): not a verification of processing
        lv = self.level(rows, 2)
        report.verify_metrics(lv, dict(mine, audio=dict(received_per_s=2.0, processed_per_s=None), audio_backlog=None))
        self.assertEqual(lv["verification"]["level"], "final-only")
        # metrics over a third of the window only: partial, not judged on
        lv = self.level(rows, 2)
        report.verify_metrics(lv, dict(mine, time_coverage=0.3, audio=dict(received_per_s=2.0, processed_per_s=1.0)))
        self.assertEqual((lv["verification"]["status"], lv["status"]), ("partial", report.PASS))
        self.assertIsNone(lv["rtfx"])
        # other traffic on the same model: its counters are not the benchmark's
        lv = self.level(rows, 2)
        report.verify_metrics(lv, dict(mine, audio=dict(received_per_s=9.0, processed_per_s=9.0)))
        self.assertEqual(lv["verification"]["status"], "partial")

    def test_wer_gate(self):
        def rows(errors):
            return [dict(id=f"s{i}", ok=True, substitutions=errors, deletions=0, insertions=0, hits=100 - errors)
                    for i in range(3)]

        planned = report.wer_sample(rows(0), 16)
        base = report.edits_by_id(rows(1))
        new = lambda: report.finish(dict(fail_reasons=[], invalid_reasons=[]))  # noqa: E731
        g = report.wer_gate(new(), rows(2), base, planned, 0.01)["wer_gate"]  # +1 point
        self.assertEqual((g["status"], g["scope"], g["word_coverage"]), ("pass", "level", 1.0))
        lv = report.wer_gate(new(), rows(3), base, planned, 0.01)
        self.assertEqual((lv["wer_gate"]["status"], lv["status"]), ("fail", report.FAIL))
        self.assertAlmostEqual(lv["wer_gate"]["delta"], 0.02)
        lv = report.wer_gate(new(), rows(3), {}, planned, 0.01)
        self.assertEqual((lv["wer_gate"]["status"], lv["status"]), ("unverified", report.PASS))
        self.assertIsNone(lv["wer_gate"]["delta"])  # null, not 0
        self.assertEqual(report.wer_gate(new(), rows(50), base, planned, None)["wer_gate"], dict(status="off"))

    def test_measured_is_not_the_level_asked(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)] if i < 3 else [0.1]) for i in range(4)]
        m = measured_at(self.level(rows, 4))
        self.assertAlmostEqual(m["active_audio_streams"], 3.0, delta=0.1)


class Streams(unittest.TestCase):
    def test_streams_are_whole_utterances_and_reproducible(self):
        src = [sample(i, 0.3 + 0.1 * (i % 3)) for i in range(12)]
        made = datasets.streams(src, 3, 2.0, seed=0)
        self.assertEqual(len(made), 3)
        self.assertTrue(all(m.seconds >= 2.0 for m in made))
        self.assertEqual(len({m.parts[0].id for m in made}), 3)  # each starts at its own utterance
        self.assertEqual(made[0].text, " ".join(p.text for p in made[0].parts))
        self.assertEqual([m.id for m in datasets.streams(src, 3, 2.0, seed=0)], [m.id for m in made])
        self.assertNotEqual([m.id for m in datasets.streams(src, 3, 2.0, seed=1)], [m.id for m in made])
        # stream 0 is the same audio at every level: the WER baseline at concurrency 1
        self.assertEqual(datasets.streams(src, 1, 2.0, seed=0)[0].id, made[0].id)
        pcm = b"".join(made[1].chunks(3200))
        self.assertEqual(pcm, b"".join(p.pcm16() for p in made[1].parts))  # packets run across utterances
        self.assertTrue(all(len(c) == 3200 for c in list(made[1].chunks(3200))[:-1]))
        with self.assertRaises(SystemExit):
            datasets.streams(src, 13, 2.0)


class ContinuousModes(unittest.TestCase):
    """Continuous realtime against the fake server."""

    def setUp(self):
        self.fake = Fake()
        self.fake.echo = True
        self.samples = [sample(i) for i in range(20)]

    def tearDown(self):
        self.fake.close()

    def run_level(self, n, duration=1.5, warmup=0.3, chunk_ms=20, pace=1.0, client=None, **kw):
        made = datasets.streams(self.samples, n, duration * pace, warmup * pace, seed=0)
        refs = {m.id: m.text for m in made}
        client = client or Client(self.fake.url, "m", "en", 30)
        rows = asyncio.run(client.realtime_continuous(made, duration, warmup, chunk_ms, pace, 0, **kw))
        report.score_rows(rows, refs, None)
        level = report.summarize("realtime", n, rows, sla=1.0, max_reject=0.0, min_fulfillment=0.95,
                                 loop_lag=client.loop_lag)
        return rows, level

    def test_one_session_per_stream_for_the_level(self):
        rows, lv = self.run_level(3)
        self.assertEqual(self.fake.sessions, 3)  # no session opened and closed between utterances
        self.assertTrue(all(r["ok"] for r in rows), [r.get("error") for r in rows])
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"] + lv["invalid_reasons"])
        self.assertEqual(lv["wer"], 0.0)  # every utterance of every stream, in order
        self.assertGreater(lv["fulfillment"], 0.95)
        self.assertAlmostEqual(lv["streams"]["active_audio"]["mean"], 3.0, delta=0.2)
        self.assertEqual(lv["streams"]["websockets"]["min"], 3)
        self.assertIsNotNone(lv["handshake_p95_s"])
        self.assertIsNotNone(lv["first_text_streams"])
        self.assertIsNotNone(lv["loop_lag_p99_s"])
        self.assertEqual(lv["verification"]["level"], "final-only")
        # streams open before the start, start spread over the warm-up, commit after the measured time
        self.assertTrue(all(r["t_ready"] <= 0 <= r["t_audio"] < 0.3 for r in rows), rows)
        self.assertGreater(len({round(r["t_audio"], 3) for r in rows}), 1)
        self.assertTrue(all(r["t_commit"] >= 1.5 for r in rows))
        self.assertTrue(all(len(r["_sent"]) == r["packets"] for r in rows))

    def test_sglang_protocol_stream(self):
        self.fake.sglang = True
        rows, lv = self.run_level(2, client=Client(self.fake.url, "m", "en", 30, realtime_protocol="sglang"))
        self.assertTrue(all(r["ok"] and r["text"] == "SAMPLE NUMBER" for r in rows), [r.get("error") for r in rows])
        self.assertFalse(any(r["violations"] for r in rows), rows[0]["violations"])  # numbered appends in order
        self.assertEqual(self.fake.sessions, 2)
        self.assertEqual(lv["verification"]["level"], "final-only")

    def test_baseline_alone_as_fast_as_the_server_goes(self):
        # the WER baseline: one stream alone at pace 0, both protocols, its text that of the level
        made = datasets.streams(self.samples, 3, 1.5, seed=0)
        for protocol in ("openai", "sglang"):
            self.fake.sglang = protocol == "sglang"
            client = Client(self.fake.url, "m", "en", 30, realtime_protocol=protocol)
            t = time.perf_counter()
            r = asyncio.run(client.realtime_continuous([made[2]], 1.5, 0.0, 100, 0.0, 0))[0]
            self.assertTrue(r["ok"], r.get("error"))
            self.assertLess(time.perf_counter() - t, 1.0, protocol)  # 1.5 s of audio, not in real time
        self.fake.sglang = False
        rows, _ = self.run_level(3)
        self.assertEqual(r["id"], rows[2]["id"])

    def test_progress_events_verify_processing(self):
        self.fake.progress = True
        rows, lv = self.run_level(2)
        self.assertEqual(lv["verification"]["level"], "events")
        # a lower bound: what the sparse reports show done, never more than was sent
        self.assertGreater(lv["processing"]["observed_audio_per_s"], 0.5 * 2)
        self.assertLessEqual(lv["processing"]["observed_audio_per_s"], lv["offered_audio_per_s"] + 0.1)
        self.assertLess(lv["processing_lag_p95_s"], 0.5)

    def test_slow_server_fails_on_finalization_and_lag(self):
        self.fake.progress, self.fake.speed = True, 0.5
        rows, lv = self.run_level(2, duration=2.0)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertGreater(lv["p95_s"], 1.0)  # the final text waits for half the audio
        self.assertTrue(any(r.startswith("final text P95") for r in lv["fail_reasons"]), lv["fail_reasons"])
        self.assertTrue(lv["backlog_growing"], lv.get("processing_lag_windows_s"))
        self.assertLess(lv["processing"]["observed_audio_per_s"], 0.95 * 2)
        self.assertFalse(lv["invalid_reasons"])

    def test_silent_server_times_out(self):
        self.fake.silent = True
        rows, lv = self.run_level(2, final_s=0.3)
        self.assertTrue(all(not r["ok"] and "no final text within 0.3 s" in r["error"] for r in rows), rows)
        self.assertEqual(lv["status"], report.FAIL)

    def test_final_text_before_the_end_of_the_audio_is_a_failure(self):
        self.fake.early_final = True
        for protocol in ("openai", "sglang"):
            self.fake.sglang = protocol == "sglang"
            client = Client(self.fake.url, "m", "en", 30, realtime_protocol=protocol)
            rows, lv = self.run_level(1, duration=0.8, client=client)
            rows += asyncio.run(client.realtime(self.samples[:1], 1, 1, 0, 20, 1.0))  # a session per utterance
            for r in rows:
                self.assertFalse(r["ok"], protocol)
                self.assertIn("before the end of the audio was sent", r["error"])
            self.assertEqual((lv["status"], lv["failed"], lv["p95_s"]), (report.FAIL, 1, None))

    def test_slow_handshake_is_outside_the_measured_time(self):
        self.fake.handshake_delay = 0.3
        rows, lv = self.run_level(2)
        self.assertGreater(lv["handshake_p50_s"], 0.3)
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"] + lv["invalid_reasons"])
        rows, lv = self.run_level(2, handshake_s=0.1)
        self.assertTrue(lv["not_run"] and all(r.get("setup_failed") for r in rows))
        self.assertEqual(lv["status"], report.FAIL)
        self.assertIn("handshake timeout", lv["fail_reasons"][-1])

    def test_100_streams_on_a_server_of_33(self):
        self.fake.max_sessions = 33
        self.samples = [sample(i) for i in range(100)]
        rows, lv = self.run_level(100, duration=1.0, warmup=0.2, chunk_ms=100)
        self.assertNotEqual(lv["status"], report.PASS)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual((lv["rejected"], lv["failed"]), (67, 0))
        self.assertIn("67 of 100 streams did not open", lv["fail_reasons"][-1])

    def test_server_that_stops_reading_is_backpressure_not_the_client(self):
        self.fake.stop_reading = 5.0
        # Exceed a 4 MiB TCP send buffer even after the receiver stops reading.
        rows, lv = self.run_level(1, duration=3.0, warmup=0.0, chunk_ms=1000, pace=60.0, send_s=0.5)
        self.assertTrue(rows[0]["error"].startswith("ValueError: packet"), rows[0].get("error"))
        self.assertIn("the server stopped reading", rows[0]["error"])
        self.assertEqual(lv["status"], report.FAIL)
        self.assertFalse(lv["invalid_reasons"], lv["invalid_reasons"])

    def test_client_event_loop_overload_is_invalid(self):
        client = Client(self.fake.url, "m", "en", 30)
        made = datasets.streams(self.samples, 2, 1.5, 0.3, seed=0)

        async def level():
            async def stall():  # something else hogging the client's event loop
                for _ in range(8):
                    await asyncio.sleep(0.05)
                    time.sleep(0.15)

            rows, _ = await asyncio.gather(client.realtime_continuous(made, 1.5, 0.3, 20, 1.0, 0), stall())
            return rows

        rows = asyncio.run(level())
        lv = report.summarize("realtime", 2, rows, sla=5.0, max_reject=0.0, loop_lag=client.loop_lag)
        self.assertEqual(lv["status"], report.INVALID, lv)
        self.assertGreater(lv["late_share"], 0.01)
        self.assertLess(lv["blocked_share"], 0.01)  # not put on the server


class GroundTruth(unittest.TestCase):
    """Servers whose behavior is set, so what a level must say is worked out by hand."""
    setUp, tearDown, run_level = ContinuousModes.setUp, ContinuousModes.tearDown, ContinuousModes.run_level

    def test_fixed_latency_and_concurrency(self):
        self.fake.transcribe_delay = 0.2
        rows = asyncio.run(Client(self.fake.url, "m", "en", 30).closed(self.samples, 4, 1, 4))
        lv = report.summarize("closed", 4, rows, sla=0.25, max_reject=0.0)
        self.assertEqual(self.fake.max_in_flight, 4)
        self.assertAlmostEqual(lv["p50_s"], 0.2, delta=0.02)
        self.assertAlmostEqual(lv["requests_per_s"], 4 / 0.2, delta=2.0)      # Little's law
        self.assertAlmostEqual(lv["rtfx"], 4 / 0.2 * 0.3, delta=0.6)          # of 0.3 s samples
        self.assertEqual(lv["status"], report.PASS)
        self.assertEqual(report.summarize("closed", 4, rows, sla=0.19, max_reject=0.0)["status"], report.FAIL)

    def test_sla_boundary(self):
        for x, status in ((0.999999, report.PASS), (1.0, report.PASS), (1.000001, report.FAIL)):
            rows = [stream_row(i, np.arange(0.1, 11.0, 0.1), latency_s=x, first_text_s=x) for i in range(20)]
            self.assertEqual(report.summarize("realtime", 20, rows, sla=1.0, max_reject=0.0)["status"], status, x)

    def test_one_starved_stream_among_many_fails(self):
        # 19 streams at once and one at half speed: 2 s of audio take it 4 s, its final 2 s after
        # its commit. The P95 of 20 leaves it out.
        self.fake.speeds = {7: 0.5}
        rows, lv = self.run_level(20, duration=2.0)
        self.assertLess(lv["p95_s"], 1.0)
        self.assertGreater(lv["max_s"], 1.5)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual([r.split(":")[0] for r in lv["fail_reasons"]], ["1 of 20 streams fell behind"])
        self.assertFalse(lv["invalid_reasons"])

    def test_streams_that_lose_part_of_their_text_take_the_wer_gate(self):
        # two streams stop giving text after 0.7 s of 1.8 s of audio, and end in time: only their
        # words show it, so the WER gate must have them in its sample
        self.fake.drop_text = {3: 0.7, 11: 0.7}
        rows, lv = self.run_level(20)
        self.assertEqual(lv["status"], report.PASS)
        perfect = {r["id"]: [wer.Edits(0, 0, 0, r["hits"] + r["deletions"])] for r in rows}
        report.wer_gate(lv, rows, perfect, [r["id"] for r in rows], 0.01)
        self.assertEqual((lv["status"], lv["wer_gate"]["status"]), (report.FAIL, "fail"))
        self.assertIs(report.sustained(lv), False)

    def test_empty_transcript_fails(self):
        self.fake.drop_text = {5: 0.0}
        rows, lv = self.run_level(20)
        self.assertEqual([r["text"] for r in rows].count(""), 1)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(lv["fail_reasons"], ["1 of 20 streams came back without any text"])

    def test_stall_that_catches_up(self):
        # nothing is done for 0.9 s from 0.6 s on, then all of it at once; first and final text in time.
        # A server that reports its progress shows the wait; without it the level says only what it saw
        self.fake.stall = (0.6, 0.9)
        self.fake.progress = True
        sla = {"first_text": 1.0, "final": 1.0, "lag": 0.5}
        made = datasets.streams(self.samples, 4, 2.5, 0.3, seed=0)
        refs = {m.id: m.text for m in made}

        def level(progress):
            rows = asyncio.run(Client(self.fake.url, "m", "en", 30, progress=progress).realtime_continuous(made, 2.5, 0.3, 20, 1.0, 0))
            if not progress:
                for r in rows:
                    r["_progress"] = []
            report.score_rows(rows, refs, None)
            return report.summarize("realtime", 4, rows, sla=sla, max_reject=0.0, min_fulfillment=0.95)

        lv = level(True)
        self.assertLess(lv["max_s"], 1.0)
        self.assertAlmostEqual(lv["processing"]["stream_lag_max_s"], 0.9, delta=0.15)  # the stall, to a packet and a tick
        self.assertEqual(lv["status"], report.FAIL)
        self.assertIn("processing lag", lv["fail_reasons"][0])
        lv = level(False)
        self.assertEqual((lv["status"], lv["verification"]["status"]), (report.PASS, "final-only"))
        self.assertIsNone(report.sustained(lv))
        self.fake.stall = None
        lv = level(True)
        self.assertEqual((lv["status"], report.sustained(lv)), (report.PASS, True), lv["fail_reasons"])

    def test_disconnect_is_a_failed_stream(self):
        self.fake.disconnect = {2: 0.8}
        rows, lv = self.run_level(10)
        self.assertEqual((lv["ok"], lv["failed"], lv["status"]), (9, 1, report.FAIL))

    def test_capacity_of_a_server_of_5_streams(self):
        self.fake.capacity = 5.0
        # 5 s of audio a second in all: N streams of D s get 5/N of real time each, so their final
        # text comes D (N/5 - 1) s after the commit: 0 up to 5 streams, D/5 >= 0.4 s from 6 on
        measured = {}
        for n in (4, 5, 6, 8):
            rows, _ = self.run_level(n, duration=2.0, warmup=0.05)
            measured[n] = lv = report.summarize("realtime", n, rows, sla={"first_text": 1.0, "final": 0.25}, max_reject=0.0,
                                                min_fulfillment=0.95)
        self.assertEqual({n: lv["status"] for n, lv in measured.items()},
                         {4: report.PASS, 5: report.PASS, 6: report.FAIL, 8: report.FAIL})


class Sustain(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.samples = [sample(i) for i in range(5)]

    def tearDown(self):
        self.fake.close()

    def test_speech_ratio_spaces_requests_out(self):
        client = Client(self.fake.url, "m", "en", 10)
        full = asyncio.run(client.sustain(self.samples, 4, 2.0, 0.0, 0, speech_ratio=1.0))
        half = asyncio.run(client.sustain(self.samples, 4, 2.0, 0.0, 0, speech_ratio=0.5))
        self.assertLess(len(half), 0.8 * len(full))
        self.assertGreater(len(half), 0.25 * len(full))
        again = asyncio.run(client.sustain(self.samples, 4, 2.0, 0.0, 0, speech_ratio=0.5))
        self.assertEqual(sorted(round(r["t_due"], 6) for r in again), sorted(round(r["t_due"], 6) for r in half))
        lv = report.summarize("sustain", 4, half, sla=1.0, max_reject=0.0)
        self.assertAlmostEqual(lv["offered_audio_per_s"], 4 * 0.5, delta=1.2)
        self.assertIsNotNone(lv["in_flight"])

    def test_schedule_does_not_wait_for_the_server(self):
        self.fake.transcribe_delay = 0.6  # replies take two utterances' time
        client = Client(self.fake.url, "m", "en", 10)
        rows = asyncio.run(client.sustain(self.samples, 2, 1.5, 0.0, 0, speech_ratio=1.0))
        self.assertTrue(all(r["t_send"] - r["t_due"] < 0.05 for r in rows))  # sent when due, reply or not
        lv = report.summarize("sustain", 2, rows, sla=1.0, max_reject=0.0)
        self.assertGreater(lv["in_flight"]["max"], 2)  # more than one a user waits on the server
        self.assertGreaterEqual(lv["p50_s"], 0.6)  # the wait counts in the delay


class Cli(unittest.TestCase):
    def parse_fails(self, *argv):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse(list(argv))

    def test_checks(self):
        self.parse_fails("--mode", "sustain", "--request-rate", "2", "--max-concurrency", "0")
        self.parse_fails("--mode", "sustain", "--speech-ratio", "0")
        self.parse_fails("--mode", "sustain", "--speech-ratio", "1.5")
        self.parse_fails("--duration", "0")
        self.parse_fails("--warmup", "-1")
        self.parse_fails("--sla-final", "-1")
        self.parse_fails("--concurrency", "0")
        self.parse_fails("--mode", "sustain", "--request-rate", "inf")
        self.parse_fails("--min-fulfillment", "0")
        self.parse_fails("--max-wer-delta", "x")
        self.parse_fails("--mode", "realtime", "--pace", "0")
        self.parse_fails("--mode", "realtime", "--lengths", "5")

    def test_compatibility(self):
        _, a, levels, sla, rate, _, cont = parse(["--mode", "realtime", "--realtime-duration", "120", "--concurrency", "4"])
        self.assertEqual((a.duration, levels, cont), (120.0, [4], True))
        self.assertEqual(sla["first_text"], 1.0)
        _, a, *_ = parse(["--mode", "realtime", "--realtime-workload", "sessions", "--lengths", "5"])
        self.assertEqual(a.realtime_workload, "sessions")
        _, a, levels, _, rate, _, _ = parse(["--mode", "sustain", "--request-rate", "2,inf", "--max-concurrency", "8"])
        self.assertTrue(rate and math.isinf(levels[-1]))
        self.assertIsNone(parse(["--max-wer-delta", "off"])[1].max_wer_delta)

    def test_json_is_standard_with_an_infinite_rate(self):
        text = dump(dict(rate=float("inf"), low=-float("inf"), x=float("nan"), n=np.float64(2.5), xs=[float("inf")]))
        self.assertEqual(json.loads(text), dict(rate="inf", low="-inf", x=None, n=2.5, xs=["inf"]))
        self.assertNotIn("Infinity", text)
        self.assertNotIn("NaN", text)



class ProgressCoverage(unittest.TestCase):
    """The processing the server reports counts as far as it goes: nothing is extrapolated
    from a few streams, and a stream is taken to stand still between two reports."""

    def level(self, rows, n, **kw):
        return report.summarize("realtime", n, rows, sla=1.0, max_reject=0.0, **kw)

    def rows(self, n, report_t=lambda i: np.arange(1.0, 10.01, 0.25), behind=0.2):
        out = []
        for i in range(n):
            r = stream_row(i, [0.1 * (j + 1) for j in range(100)])
            ts = report_t(i)
            r["_progress"] = [(float(t), max(0.0, float(t) - behind)) for t in ts]
            out.append(r)
        return out

    def test_one_stream_of_100_reporting_is_not_verified(self):
        lv = self.level(self.rows(100, lambda i: np.arange(1.0, 10.01, 0.25) if i == 0 else []), 100)
        p = lv["processing"]
        self.assertEqual(p["streams_reporting"], 1)
        self.assertEqual(lv["verification"]["status"], "partial")
        self.assertIsNone(p["verified_audio_per_s"])
        self.assertAlmostEqual(p["observed_audio_per_s"], 1.0, delta=0.01)  # what that one stream showed, no more
        self.assertIsNone(lv["rtfx"])  # never the extrapolated 100
        self.assertIsNone(report.sustained(lv))

    def test_every_stream_reporting_only_at_the_start_fell_behind(self):
        # 0.1 s of audio done in a window of 9 s: the lag is read at the packets, and grows to 9 s
        lv = self.level(self.rows(100, lambda i: [1.0, 1.1]), 100)
        p = lv["processing"]
        self.assertEqual((lv["verification"]["status"], p["streams_behind"], lv["status"]), ("behind", 100, report.FAIL))
        self.assertAlmostEqual(p["observed_audio_per_s"], 100 * 0.1 / 9, delta=0.01)
        self.assertAlmostEqual(p["stream_lag_max_s"], 9.9 - 0.9, delta=0.01)  # 9.9 s sent by the last packet, 0.9 s done
        self.assertTrue(lv["backlog_growing"])
        self.assertIs(report.sustained(lv), False)

    def test_one_starved_stream_among_300(self):
        # 299 streams keep up, one gets no report from 4 s on: 6 s of its 9 s are missing
        lv = self.level(self.rows(300, lambda i: np.arange(1.0, 4.01 if i == 137 else 10.01, 0.25)), 300)
        p = lv["processing"]
        self.assertEqual((p["streams_reporting"], p["streams_behind"]), (300, 1))
        self.assertAlmostEqual(p["stream_rate_min"], 3.0 / 9, delta=0.01)
        self.assertAlmostEqual(p["stream_lag_max_s"], 9.9 - 3.8, delta=0.01)
        self.assertLess(lv["processing_lag_p95_s"], 0.6)  # the P95 of all of them does not show it
        self.assertEqual((lv["verification"]["status"], lv["status"]), ("behind", report.FAIL))
        self.assertIn("1 of the 300 streams", lv["fail_reasons"][0])

    def test_a_late_client_does_not_excuse_a_server_seen_behind(self):
        # 2% of the packets left the client 60 ms late (INVALID: its latencies say nothing), all the
        # audio went out, and the server's reports stop halfway: it did not keep up
        rows = self.rows(50, lambda i: np.arange(1.0, 5.01, 0.25))
        for r in rows:
            r.update(late_packets=2, _client_lags=array("d", [0.0] * 50 + [0.06, 0.06] + [0.0] * 48))
        lv = self.level(rows, 50)
        self.assertEqual((lv["status"], lv["verification"]["status"]), (report.INVALID, "behind"))
        self.assertIs(report.sustained(lv), False)
        ok = self.rows(50)
        for r in ok:
            r.update(late_packets=2, _client_lags=array("d", [0.0] * 50 + [0.06, 0.06] + [0.0] * 48))
        lv = self.level(ok, 50)
        self.assertEqual((lv["status"], report.sustained(lv)), (report.INVALID, None))  # and proves nothing either way

    def test_stall_that_catches_up_is_a_lag_not_a_rate(self):
        # every stream stands still from 3 to 6 s, then is back where it should be: all the audio
        # is done by the end, and for 3 s it waited
        t = np.concatenate([np.arange(1.0, 3.01, 0.25), np.arange(6.0, 10.01, 0.25)])
        lv = self.level(self.rows(20, lambda i: t), 20)
        p = lv["processing"]
        self.assertEqual((p["streams_behind"], lv["verification"]["status"]), (0, "verified"))
        self.assertAlmostEqual(p["stream_lag_max_s"], 5.9 - 2.8, delta=0.01)  # 5.9 s sent just before 6 s, 2.8 s done
        self.assertGreater(lv["stream_lag_p95_max_s"], 2.5)
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(lv["sla_fail_reasons"], lv["fail_reasons"])  # late, not lost: it kept up over the level
        self.assertIn("processing lag: the worst stream's P95", lv["fail_reasons"][0])
        self.assertIs(report.sustained(lv), True)

    def test_full_and_accurate_progress_is_verified(self):
        lv = self.level(self.rows(100), 100)
        p = lv["processing"]
        self.assertEqual((lv["verification"]["status"], p["streams_reporting"], p["streams_behind"]), ("verified", 100, 0))
        self.assertAlmostEqual(p["verified_audio_per_s"], 100.0, delta=0.01)
        self.assertAlmostEqual(lv["rtfx"], p["verified_audio_per_s"])
        # sent 0.1 s more than a report 0.2 s behind said, and up to 0.25 s until the next one
        self.assertAlmostEqual(p["stream_lag_max_s"], 0.2 + 0.25, delta=0.051)
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"])
        self.assertIs(report.sustained(lv), True)

    def test_fulfillment_and_lag_boundaries(self):
        # reports every 50 ms at a rate r of the pace: 0.99 keeps up, 0.98 does not; one report
        # step (0.05 s) is how finely the server is seen, and is given to it
        def at(rate):
            ts = np.linspace(1.0, 10.0, 181)
            rows = self.rows(10)
            for r in rows:
                r["_progress"] = [(float(t), rate * float(t)) for t in ts]
            return self.level(rows, 10)

        self.assertEqual(at(0.99)["verification"]["status"], "verified")
        self.assertEqual(at(0.98)["verification"]["status"], "behind")
        # the lag SLA: a server 0.85 s behind passes at 1 s (0.1 s sent since, 0.05 s to the next report)
        late = self.level(self.rows(10, lambda i: np.arange(1.0, 10.001, 0.05), behind=0.85), 10)
        self.assertEqual((late["status"], round(late["stream_lag_p95_max_s"], 1)), (report.PASS, 0.9))
        late = self.level(self.rows(10, lambda i: np.arange(1.0, 10.001, 0.05), behind=1.0), 10)
        self.assertEqual(late["status"], report.FAIL)
        self.assertEqual(self.level(self.rows(10, lambda i: np.arange(1.0, 10.001, 0.05), behind=1.0), 10,
                                    )["sla_fail_reasons"], late["fail_reasons"])

    def test_progress_that_goes_back_or_past_the_audio_sent_is_refused(self):
        rows = self.rows(2)
        rows[0]["_progress"][10] = (rows[0]["_progress"][10][0], 0.0)          # goes back
        rows[1]["_progress"][10] = (rows[1]["_progress"][10][0], 1000.0)       # past what was sent
        lv = self.level(rows, 2)
        self.assertEqual(lv["processing"]["invalid_samples"], 2)
        self.assertEqual(lv["processing"]["streams_reporting"], 0)
        self.assertEqual(lv["verification"]["status"], "unverified")


class ClientSideOnly(unittest.TestCase):
    """What a level says of a server that reports nothing of its processing."""

    def rows(self, n, seconds=30.0):
        sent = np.arange(0.1, seconds + 0.05, 0.1)
        rows = [stream_row(i, sent, window=(1.0, seconds), text="some text", hits=40, substitutions=0, deletions=0,
                           insertions=0, _partials=array("d", np.arange(0.3, seconds, 0.5))) for i in range(n)]
        return rows

    def test_a_stream_without_partials_among_streams_with_them_fails(self):
        # 99 streams get their text while they speak; one gets all of it 0.2 s after its 30 s
        rows = self.rows(100)
        rows[41].update(_partials=array("d"), first_text_s=30.2)
        lv = report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)
        self.assertLess(lv["first_text_p95_s"], 1.0)  # the P95 does not show it
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(lv["fail_reasons"], ["1 of 100 streams got no text before their final one, 30.2 s after they began"])
        self.assertAlmostEqual(lv["text_gap_max_s"], 30.2, delta=0.01)
        self.assertIs(report.sustained(lv), False)

    def test_a_model_without_partials_fails_on_its_first_text(self):
        rows = self.rows(10)
        for r in rows:
            r.update(_partials=array("d"), first_text_s=30.2)
        lv = report.summarize("realtime", 10, rows, sla=1.0, max_reject=0.0)
        self.assertEqual((lv["status"], lv["fail_reasons"]), (report.FAIL, ["first text P95 30.200 > 1 s"]))

    def test_silence_is_no_failure(self):
        # a stream that is silent for 20 s gets no text in that time; one that is all silence has no text at all
        rows = self.rows(40)
        rows[3]["_partials"] = array("d", [0.3, 0.8, 21.0, 21.5])
        rows[7].update(_partials=array("d"), text="", hits=0, first_text_s=30.2)
        lv = report.summarize("realtime", 40, rows, sla=1.0, max_reject=0.0)
        self.assertEqual(lv["status"], report.PASS, lv["fail_reasons"])
        self.assertGreater(lv["text_gap_max_s"], 20.0)  # reported, not judged
        self.assertEqual(lv["verification"]["status"], "final-only")
        self.assertIsNone(report.sustained(lv))  # and nothing verified

    def test_speech_that_comes_back_empty_fails(self):
        rows = self.rows(20)
        rows[5].update(text="", hits=0, deletions=40)
        lv = report.summarize("realtime", 20, rows, sla=1.0, max_reject=0.0)
        self.assertEqual((lv["status"], lv["fail_reasons"]), (report.FAIL, ["1 of 20 streams came back without any text"]))


class MetricsPerModel(unittest.TestCase):
    TEXT = ('vwedjat_audio_input_seconds_total{{model="a"}} {ra}\n'
            'vwedjat_audio_processed_seconds_total{{model="a"}} {pa}\n'
            'vwedjat_audio_input_seconds_total{{model="b"}} {rb}\n'
            'vwedjat_audio_processed_seconds_total{{model="b"}} {pb}\n'
            'vwedjat_stage_busy_seconds_total{{model="a",stage="asr"}} {pa}\n'
            'vwedjat_stage_busy_seconds_total{{model="b",stage="asr"}} {pb}\n')

    def snap(self, **kw):
        return server.parse(self.TEXT.format(**kw))

    def test_another_model_does_not_count(self):
        # A, benchmarked, does 30 s of audio a second; B next to it 70
        before, after = self.snap(ra=0, pa=0, rb=0, pb=0), self.snap(ra=100, pa=30, rb=70, pb=70)
        d = server.delta(before, after, 1.0, model="a")
        self.assertEqual(d["audio"]["processed_per_s"], 30.0)
        self.assertEqual(set(d["stages"]), {"asr"})
        self.assertEqual(d["stages"]["asr"]["busy"], 30.0)
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(100)]
        lv = report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)
        report.verify_metrics(lv, dict(d, metrics_model=dict(label="a", status="matched"), time_coverage=1.0))
        self.assertEqual(lv["status"], report.FAIL)
        self.assertEqual(lv["server_processed_audio_per_s"], 30.0)

    def test_the_label_comes_from_the_served_model(self):
        snap = self.snap(ra=0, pa=0, rb=0, pb=0)
        info = dict(data=[dict(id="m1", arch="a"), dict(id="m2", arch="b")])
        self.assertEqual(server.model_label(info, "m1", snap), dict(label="a", status="matched",
                                                                    note="served m1, metrics label a (its arch)"))
        both = dict(data=[dict(id="m1", arch="a"), dict(id="m2", arch="a")])
        self.assertEqual(server.model_label(both, "m1", snap)["status"], "ambiguous")
        self.assertIsNone(server.model_label(both, "m1", snap)["label"])
        # a label given cannot split two models that share it
        self.assertEqual(server.model_label(both, "m1", snap, explicit="a")["status"], "ambiguous")
        other = dict(data=[dict(id="m1"), dict(id="m2")])  # a server without arch
        self.assertEqual(server.model_label(other, "m1", snap, explicit="a")["status"], "explicit")
        one = server.parse('vwedjat_audio_input_seconds_total{model="x"} 1\n')
        self.assertEqual(server.model_label(dict(data=[dict(id="m")]), "m", one)["label"], "x")
        self.assertEqual(server.model_label(dict(data=[dict(id="m"), dict(id="n")]), "m", snap)["status"], "ambiguous")
        self.assertEqual(server.model_label(None, "m", None)["status"], "none")

    def test_ambiguous_metrics_do_not_verify(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(2)]
        lv = report.summarize("realtime", 2, rows, sla=1.0, max_reject=0.0)
        report.verify_metrics(lv, dict(audio=dict(received_per_s=2.0, processed_per_s=2.0),
                                       metrics_model=dict(label=None, status="ambiguous", note="x")))
        self.assertEqual(lv["verification"]["level"], "final-only")
        self.assertIsNone(lv.get("server_processed_audio_per_s"))

    def test_counter_reset_and_missing_metrics_are_null(self):
        before, after = self.snap(ra=50, pa=50, rb=0, pb=0), self.snap(ra=10, pa=5, rb=0, pb=0)  # restarted
        d = server.delta(before, after, 1.0, model="a")
        self.assertIsNone(d["audio"]["processed_per_s"])
        self.assertIn("vwedjat_audio_processed_seconds_total", d["resets"])
        first = server.parse('vwedjat_audio_input_seconds_total{model="a"} 0\n')
        d = server.delta(first, self.snap(ra=1, pa=1, rb=0, pb=0), 1.0, model="a")
        self.assertIsNone(d["audio"]["processed_per_s"])  # not in the first snapshot: no delta, not 0
        self.assertEqual(d["audio"]["received_per_s"], 1.0)


class WerCoverage(unittest.TestCase):
    def rows(self, n, wrong):
        return [dict(id=f"x{i}", stream=i, ok=True, substitutions=100 if i in wrong else 0, deletions=0, insertions=0,
                     hits=0 if i in wrong else 100) for i in range(n)]

    def test_one_good_stream_does_not_vouch_for_99_bad_ones(self):
        rows = self.rows(100, wrong=set(range(1, 100)))
        planned = report.wer_sample(rows, 16)
        self.assertEqual(len(planned), 16)
        self.assertGreater(len({int(i[1:]) for i in planned} - {0}), 10)  # spread over the streams, not the first
        base = {i: [wer.Edits(hits=100)] for i in planned}
        lv = report.wer_gate(report.finish(dict(fail_reasons=[], invalid_reasons=[])), rows, base, planned, 0.01)
        g = lv["wer_gate"]
        self.assertEqual((g["status"], lv["status"]), ("fail", report.FAIL))
        self.assertEqual(g["matched_streams"], 16)
        self.assertAlmostEqual(g["word_coverage"], 0.16)
        self.assertAlmostEqual(g["level_wer"], 0.99)

    def test_missing_baselines_make_it_partial(self):
        rows = self.rows(20, wrong=set())
        planned = report.wer_sample(rows, 8)
        base = {i: [wer.Edits(hits=100)] for i in planned[:4]}
        g = report.wer_gate(report.finish(dict(fail_reasons=[], invalid_reasons=[])), rows, base, planned, 0.01)["wer_gate"]
        self.assertEqual((g["status"], g["matched_streams"], g["planned"]), ("partial", 4, 8))
        g = report.wer_gate(report.finish(dict(fail_reasons=[], invalid_reasons=[])), rows, {}, planned, 0.01)["wer_gate"]
        self.assertEqual(g["status"], "unverified")

    def test_sample_is_reproducible_and_takes_every_stream_when_few(self):
        rows = self.rows(5, wrong=set())
        self.assertEqual(report.wer_sample(rows, 16), [f"x{i}" for i in range(5)])
        big = self.rows(300, wrong=set())
        self.assertEqual(report.wer_sample(big, 16), report.wer_sample(list(reversed(big)), 16))
        offline = [dict(id=f"s{i % 40}") for i in range(200)]  # requests: distinct samples
        self.assertEqual(len(report.wer_sample(offline, 16)), 16)
        self.assertEqual(report.wer_sample(offline, 16), report.wer_sample(offline[::-1], 16))

    def test_streams_keep_their_audio_at_every_level(self):
        src = [sample(i) for i in range(40)]
        small, large = datasets.streams(src, 4, 2.0, seed=0), datasets.streams(src, 16, 2.0, seed=0)
        self.assertEqual([m.id for m in small], [m.id for m in large[:4]])  # a baseline holds for every level
        self.assertEqual(len({m.parts[0].id for m in large}), 16)


class VerificationEvidence(unittest.TestCase):
    """Only processed audio verifies processing: not a backlog of 0, not received audio, and
    not the better of two sources that disagree."""

    def level(self, progress=None, **seen):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(100)]
        if progress:
            for r in rows:
                r["_progress"] = [(float(t), progress(float(t))) for t in np.arange(1.0, 10.01, 0.25)]
        lv = report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)
        if seen:
            report.verify_metrics(lv, dict(dict(metrics_model=dict(label="m", status="matched"), time_coverage=1.0), **seen))
        return lv

    def refused(self, lv, status=report.PASS):
        self.assertEqual(lv["status"], status, lv["fail_reasons"])
        self.assertNotEqual(lv["verification"]["status"], "verified")
        self.assertIsNone(lv["rtfx"])
        self.assertIsNone(verified_capacity({100: lv}))
        self.assertIsNone(measured_at(lv)["verified_processed_audio_per_s"])

    FLAT = dict(mean=0.0, max=0.0, windows=[0.0] * 6)

    def test_backlog_gauge_alone(self):
        lv = self.level(audio=dict(received_per_s=None, processed_per_s=None), audio_backlog=self.FLAT)
        self.refused(lv)
        self.assertEqual(capacity_of({100: lv})[0], 100)  # the client-side capacity stands

    def test_received_counter_alone(self):
        self.refused(self.level(audio=dict(received_per_s=100.0, processed_per_s=None)))
        self.refused(self.level(audio=dict(received_per_s=100.0, processed_per_s=None), audio_backlog=self.FLAT))

    def test_growing_backlog_without_a_processed_counter_fails(self):
        lv = self.level(audio=dict(received_per_s=100.0, processed_per_s=None),
                        audio_backlog=dict(mean=30, max=60, windows=[10, 20, 30, 40, 50, 60]))
        self.refused(lv, report.FAIL)
        self.assertTrue(any("backlog" in r for r in lv["fail_reasons"]), lv["fail_reasons"])

    def test_valid_processed_counter_verifies(self):
        lv = self.level(audio=dict(received_per_s=100.0, processed_per_s=100.0), audio_backlog=self.FLAT)
        self.assertEqual((lv["status"], lv["verification"]["status"], lv["rtfx"]), (report.PASS, "verified", 100.0))
        self.assertEqual(verified_capacity({100: lv}), 100)

    def test_processed_counter_without_received_cannot_verify_capacity(self):
        for audio in (dict(processed_per_s=100.0), dict(received_per_s=None, processed_per_s=100.0)):
            with self.subTest(audio=audio):
                lv = self.level(audio=audio)
                self.refused(lv)
                self.assertEqual(lv["server_metrics"]["status"], "partial")
                self.assertIsNone(report.sustained(lv))

    def test_events_can_still_verify_without_received_counter(self):
        lv = self.level(lambda t: t - 0.2, audio=dict(processed_per_s=100.0))
        self.assertEqual(lv["server_metrics"]["status"], "partial")
        self.assertEqual(lv["verification"]["events"], "verified")
        self.assertEqual(verified_capacity({100: lv}), 100)

    def test_processed_past_the_audio_sent_is_not_a_valid_counter(self):
        self.refused(self.level(audio=dict(received_per_s=None, processed_per_s=170.0)))

    def test_a_growing_backlog_takes_a_verified_counter_back(self):
        self.refused(self.level(audio=dict(received_per_s=100.0, processed_per_s=100.0),
                                audio_backlog=dict(mean=30, max=60, windows=[10, 20, 30, 40, 50, 60])), report.FAIL)

    def test_sources_that_disagree(self):
        good, slow = (lambda t: t - 0.2), (lambda t: 0.5 * t)
        # the counter shows half of what the events do, and the other way round
        self.refused(self.level(good, audio=dict(received_per_s=100.0, processed_per_s=50.0)), report.FAIL)
        self.refused(self.level(slow, audio=dict(received_per_s=100.0, processed_per_s=100.0)), report.FAIL)
        # a counter over part of the time only is no ground to fail on, but one to doubt the events
        lv = self.level(good, time_coverage=0.6, audio=dict(received_per_s=100.0, processed_per_s=50.0))
        self.refused(lv)
        self.assertEqual(lv["verification"]["status"], "conflict")
        # both agree
        lv = self.level(good, audio=dict(received_per_s=100.0, processed_per_s=100.0))
        self.assertEqual((lv["status"], lv["verification"]["level"], lv["verification"]["status"]),
                         (report.PASS, "events+metrics", "verified"))

    def test_non_finite_numbers_verify_nothing(self):
        for x in (math.nan, math.inf, -1.0):
            lv = self.level(audio=dict(received_per_s=100.0, processed_per_s=x))
            self.refused(lv)
            self.assertEqual(lv["verification"]["status"], "unverified")
            json.loads(dump(lv))
            self.refused(self.level(audio=dict(received_per_s=x, processed_per_s=100.0)))
            self.refused(self.level(time_coverage=x, audio=dict(received_per_s=100.0, processed_per_s=100.0)))
            self.refused(self.level(lambda t: x if 5 < t < 5.3 else t - 0.2))
        self.refused(self.level(audio=dict(received_per_s=100.0, processed_per_s=100.0),
                                audio_backlog=dict(mean=math.nan, max=math.nan, windows=[math.nan] * 6)))
        snap = server.parse('vwedjat_audio_processed_seconds_total{model="a"} NaN\nx{model="a"} +Inf\ny{model="a"} 1\n')
        self.assertEqual([name for name, _ in snap], ["y"])
        # the last check, whatever the level says of itself
        ok = dict(status=report.PASS, verification=dict(status="verified"), target_audio_per_s=100.0, min_fulfillment=0.99)
        self.assertEqual(verified_capacity({100: dict(ok, rtfx=99.0)}), 100)
        for x in (math.nan, math.inf, None, 98.109):
            self.assertIsNone(verified_capacity({100: dict(ok, rtfx=x)}))

    def test_verified_throughput_is_of_the_whole_target(self):
        def run(covered, rate):
            rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(100)]
            for r in rows[:covered]:
                r["_progress"] = [(float(t), rate * float(t) - 0.01) for t in np.arange(1.0, 10.01, 0.25)]
            return report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)

        lv = run(99, 0.991)  # 99 % of the streams at 99.1 %: 98.1 of 100 s/s
        self.refused(lv)
        self.assertEqual(lv["verification"]["status"], "partial")
        self.assertGreaterEqual(lv["processing"]["stream_coverage"], 0.99)  # the coverage alone is enough
        self.refused(run(99, 0.9), report.FAIL)  # those seen fell behind
        lv = run(100, 0.991)
        self.assertEqual((lv["verification"]["status"], verified_capacity({100: lv})), ("verified", 100))
        self.assertAlmostEqual(lv["rtfx"], 99.1, places=3)

    def test_latency_that_is_negative_or_nan_never_passes(self):
        for x in (-1.2, math.nan, math.inf):
            for k in ("latency_s", "first_text_s"):
                rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(100)]
                rows[3][k] = x
                lv = report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)
                self.assertEqual(lv["status"], report.FAIL, (k, x))
                self.assertIn("1 latencies are negative or not finite", lv["fail_reasons"])

    def test_covered_streams_that_fall_behind_fail_whatever_the_rest_says(self):
        rows = [stream_row(i, [0.1 * (j + 1) for j in range(100)]) for i in range(100)]
        for r in rows[:50]:  # half of the streams report, all along, half of their audio done
            r["_progress"] = [(float(t), 0.5 * float(t)) for t in np.arange(1.0, 10.01, 0.25)]
        lv = report.summarize("realtime", 100, rows, sla=1.0, max_reject=0.0)
        report.verify_metrics(lv, dict(metrics_model=dict(label="m", status="matched"), time_coverage=1.0,
                                       audio=dict(received_per_s=100.0, processed_per_s=100.0)))
        self.refused(lv, report.FAIL)


class StreamIdentity(unittest.TestCase):
    def test_same_first_sample_and_count_in_another_order(self):
        src = [sample(i) for i in range(4)]
        seen = {}
        for seed in range(40):
            st = datasets.streams(src, 1, 1.2, seed=seed)[0]
            order = tuple(p.id for p in st.parts)
            self.assertEqual(seen.setdefault(st.id, order), order)  # one id, one audio
        self.assertGreater(len(seen), 10)

    def test_id_is_the_same_in_every_process(self):
        st = datasets.streams([sample(i) for i in range(4)], 1, 1.2, seed=0)[0]
        code = ("from benchmarks import datasets; from benchmarks.test_benchmarks import sample; "
                "print(datasets.streams([sample(i) for i in range(4)], 1, 1.2, seed=0)[0].id)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             env=dict(os.environ, PYTHONHASHSEED="7")).stdout.strip()
        self.assertEqual(out, st.id)


class BaselineCache(unittest.TestCase):
    MODEL = baseline.model_identity("m", dict(data=[dict(id="m", arch="a", created=1)]), None, None)
    BASE = dict(model=MODEL, base_url="http://h", dataset=dict(name="d", revision="r1"), language="en",
                path=dict(endpoint="realtime", protocol="openai", chunk_ms=100.0, pace=0.0))

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "wer-baseline.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_reused_for_the_same_identity_only(self):
        k = baseline.key(**self.BASE)
        c = baseline.Cache(self.path)
        c.texts(k)["x"] = "text"
        c.save()
        self.assertEqual(baseline.Cache(self.path).texts(baseline.key(**self.BASE)), {"x": "text"})
        other = baseline.model_identity("m", None, None, "sha256:1")
        for change in (dict(dataset=dict(name="d", revision="r2")), dict(language="de"), dict(model=other),
                       dict(base_url="http://other"), dict(path=dict(self.BASE["path"], protocol="sglang")),
                       dict(path=dict(self.BASE["path"], chunk_ms=200.0)), dict(path=dict(self.BASE["path"], pace=1.0))):
            self.assertEqual(baseline.Cache(self.path).texts(baseline.key(**dict(self.BASE, **change))), {}, change)
        # asked to refresh: this run's identity starts empty, once
        c = baseline.Cache(self.path, refresh=True)
        self.assertEqual(c.texts(k), {})
        c.texts(k)["x"] = "new"
        self.assertEqual(c.texts(k), {"x": "new"})

    def test_model_identity(self):
        again = baseline.model_identity("m", dict(data=[dict(id="m", arch="a", created=2, permission=[1])]), None, None)
        self.assertEqual(again, self.MODEL)  # a time or a random id in the answer does not lose the cache
        self.assertFalse(self.MODEL["checkpoint_known"])
        q8 = baseline.model_identity("m", None, dict(models=[dict(id="m", details="700 MiB")]), None)
        f16 = baseline.model_identity("m", None, dict(models=[dict(id="m", details="1300 MiB")]), None)
        self.assertNotEqual(q8, f16)
        self.assertTrue(baseline.model_identity("m", None, None, "rev1")["checkpoint_known"])

    def test_an_older_cache_is_not_read_and_another_file_not_replaced(self):
        old = {json.dumps([dict(id="m"), "http://h", "d", "r1", "en", 0, "http"]): {"s3~4": "old"}}
        for text in (json.dumps(old), json.dumps(dict(schema=1, baselines=old))):
            self.path.write_text(text)
            c = baseline.Cache(self.path)
            self.assertEqual(c.data, {})
            self.assertIn("schema 1", c.ignored)
        for text in ("not json", "[1]", '{"name": "a file of the user"}'):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                baseline.Cache(self.path)
            self.assertEqual(self.path.read_text(), text)


class EndToEnd(unittest.TestCase):
    """main() against the fake server: what is printed and written."""

    def setUp(self):
        self.fake = Fake()
        self.fake.echo = True
        self.dir = tempfile.TemporaryDirectory()
        self.load, datasets.load = datasets.load, lambda *a, **k: [sample(i) for i in range(20)]

    def tearDown(self):
        datasets.load = self.load
        self.dir.cleanup()
        self.fake.close()

    def run_main(self, name, *argv):
        out, text = Path(self.dir.name) / name, io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--base-url", self.fake.url, "--model", "m", "--wait", "0", "--out", str(out), "--mode", "realtime",
                         "--duration", "1.2", "--warmup", "0.2", "--chunk-ms", "20", "--min-fulfillment", "0.9",
                         "--refine", "0", *argv])
        self.assertEqual(code, 0, text.getvalue())
        return json.loads((out / "results.json").read_text()), text.getvalue()

    def test_a_backlog_of_zero_is_not_a_verified_capacity(self):
        self.fake.metrics, self.fake.processed_counter = True, False
        res, text = self.run_main("a", "--concurrency", "2", "--min-progress-coverage", "0.1")
        b, lv = res["capacity_bounds"]["all"], res["levels"][0]
        self.assertEqual((b["capacity"], b["client_sla_capacity"]), (2, 2), text)
        self.assertIsNone(b["verified_processing_capacity"])
        self.assertIsNone(b["measured"]["verified_processed_audio_per_s"])
        self.assertIsNone(lv["rtfx"])
        self.assertIsNotNone(lv["server_audio_backlog"])
        self.assertEqual(lv["server_metrics"]["status"], "no-processed-counter")
        self.assertIn("verified processing capacity: none", text)
        self.assertNotIn("and no growing backlog", text)  # not claimed for a backlog nobody verified

    def test_server_of_20_audio_seconds_a_second(self):
        # The fake server gets through 20 s of audio a second in all, an equal share for each open
        # stream, so by arithmetic alone, with N streams at the pace of speech:
        #   each stream is done at min(1, 20 / N) of its pace, the server at min(N, 20) s/s,
        #   and its backlog grows by max(0, N - 20) s a second.
        # At 24 streams the final texts still come within the SLA once the others end (0.6 s of
        # backlog a stream): only the server's own reports show that it did not keep up.
        # Tolerances: the server works in 10 ms ticks, /metrics is read twice a second over 3 s.
        datasets.load = lambda *a, **k: [sample(i) for i in range(40)]
        self.fake.capacity, self.fake.progress, self.fake.metrics = 20.0, True, True
        res, text = self.run_main("cap", "--concurrency", "10,20,24,40", "--duration", "3", "--warmup", "0.5", "--chunk-ms",
                                  "100", "--max-wer-delta", "off", "--stop", "20")
        by = {lv["concurrency"]: lv for lv in res["levels"]}
        self.assertEqual(sorted(by), [10, 20, 24, 40], text)
        for n, lv in by.items():
            p, grew = lv["processing"], lv["server_received_audio_per_s"] - lv["server_processed_audio_per_s"]
            self.assertFalse(lv["invalid_reasons"], (n, lv["invalid_reasons"]))
            self.assertAlmostEqual(p["observed_audio_per_s"], min(n, 20), delta=0.05 * min(n, 20), msg=n)
            self.assertAlmostEqual(p["stream_rate_min"], min(1.0, 20 / n), delta=0.05, msg=n)
            self.assertAlmostEqual(grew, max(0, n - 20), delta=0.5 + 0.2 * max(0, n - 20), msg=n)
            self.assertAlmostEqual(lv["server_audio_unaccounted_per_s"], 0.0, delta=0.01, msg=n)
            self.assertEqual(lv["verification"]["status"], "verified" if n <= 20 else "behind", n)
            self.assertEqual(lv["status"], report.PASS if n <= 20 else report.FAIL, (n, lv["fail_reasons"]))
            self.assertEqual(lv["processing"]["streams_behind"], 0 if n <= 20 else n, n)
        self.assertLess(by[24]["p95_s"], 1.0)  # the drain at the end hid it from the client
        self.assertEqual(by[24]["sla_fail_reasons"], [])
        # the lag of a stream grows by 1 - 20 / N a second: about 3.5 s of audio sent by the end of the window
        self.assertAlmostEqual(by[40]["processing"]["stream_lag_max_s"], 3.5 * (1 - 20 / 40), delta=0.5)
        b = res["capacity_bounds"]["all"]
        self.assertEqual((b["capacity"], b["processing_capacity"], b["processing_first_fail"]), (20, 20, 24))
        self.assertEqual(b["verified_processing_capacity"], 20)
        self.assertAlmostEqual(b["peak_verified_audio_per_s"], 20.0, delta=1.0)
        self.assertIn("20 streams verified by the server's own reports; not from 24 streams", text)

        # the same server without a word of its progress: the client's view alone verifies nothing
        self.fake.progress = self.fake.metrics = False
        res, text = self.run_main("blind", "--concurrency", "20,24", "--duration", "3", "--warmup", "0.5", "--chunk-ms", "100",
                                  "--max-wer-delta", "off")
        b = res["capacity_bounds"]["all"]
        self.assertEqual([lv["status"] for lv in res["levels"]], [report.PASS, report.PASS])  # all it could see was in time
        self.assertEqual((b["processing_capacity"], b["verified_processing_capacity"]), (None, None))
        self.assertIn("no level verified", text)

    def test_baselines_are_sent_once(self):
        res, _ = self.run_main("a", "--concurrency", "1,2")
        self.assertEqual((res["wer_baseline"]["sent"], res["wer_baseline"]["reused"]), (2, 1))  # stream 0 at both levels
        res, _ = self.run_main("b", "--concurrency", "1,2")
        self.assertEqual((res["wer_baseline"]["sent"], res["wer_baseline"]["reused"]), (0, 3))
        res, _ = self.run_main("c", "--concurrency", "1", "--checkpoint-id", "other")
        self.assertEqual(res["wer_baseline"]["sent"], 1)
        res, text = self.run_main("d", "--concurrency", "1", "--wer-baseline-refresh")
        self.assertEqual(res["wer_baseline"]["sent"], 1)
        self.assertIn("the server does not name its checkpoint", text)


if __name__ == "__main__":
    unittest.main()
