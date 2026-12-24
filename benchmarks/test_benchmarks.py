"""python -m unittest benchmarks.test_benchmarks: the metrics, and every load mode against a
fake server (no model, no network)."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import unittest

import numpy as np
import soundfile as sf
from aiohttp import web

from benchmarks import datasets, report, server, wer
from benchmarks.__main__ import capacity_of, next_refine
from benchmarks.datasets import Sample
from benchmarks.load import Client


def sample(i: int, seconds: float = 0.3) -> Sample:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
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
        app = web.Application()
        app.router.add_post("/v1/audio/transcriptions", self.transcribe)
        app.router.add_get("/v1/realtime", self.realtime)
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
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        if form.get("stream") != "true":
            return web.json_response({"text": text})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for part in (text[:7], text[7:]):
            await resp.write(f"data: {json.dumps({'type': 'transcript.text.delta', 'delta': part})}\n\n".encode())
        await resp.write(f"data: {json.dumps({'type': 'transcript.text.done', 'text': text})}\n\n".encode())
        return resp

    async def realtime(self, request):
        if self.busy_handshakes > 0:
            self.busy_handshakes -= 1
            return web.Response(status=503, text="busy")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if self.sglang:
            return await self.sglang_realtime(ws)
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
        self.assertIn("2.0% of its packets late", level["invalid_reasons"][0])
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
        self.assertLessEqual(level["backlog"]["max"], 2)  # one in flight per user

    def test_poisson_arrivals_capped_in_flight(self):
        client = Client(self.fake.url, "m", "en", 10)
        rows = asyncio.run(client.poisson(self.samples, 40.0, 1.0, 0.0, 0, max_concurrency=2))
        self.assertGreater(len(rows), 20)  # about 40
        self.assertLessEqual(self.fake.max_in_flight, 2)
        self.assertTrue(all(r["delay_s"] >= r["latency_s"] for r in rows))
        level = report.summarize("sustain", 2, rows, sla=1.0, max_reject=0.0, rate=40.0)
        self.assertEqual(level["offered_rps"], 40.0)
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


if __name__ == "__main__":
    unittest.main()
