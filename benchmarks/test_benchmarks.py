"""python -m unittest benchmarks.test_benchmarks: the metrics, and every load mode against a
fake server (no model, no network)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
import unittest

import numpy as np
import soundfile as sf
from aiohttp import web

from benchmarks import report, server, wer
from benchmarks.datasets import Sample
from benchmarks.load import Client


def sample(i: int, seconds: float = 0.3) -> Sample:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    return Sample(f"s{i}", f"Sample number {i}.", buf.getvalue(), seconds)


class Fake:
    """/v1/audio/transcriptions and /v1/realtime answering "sample number <i>" for s<i>;
    /v1/realtime?model=s2s, a conversation that answers each frame one frame later."""

    FRAME = 1920  # samples at 24 kHz

    def __init__(self, fail_every: int = 0):
        self.fail_every, self.n, self.sglang = fail_every, 0, False
        self.busy_handshakes = 0  # realtime handshakes still to refuse with 503
        self.drop_frame = False  # s2s: leave out one output frame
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
        await asyncio.sleep(0.01)
        if form.get("stream") != "true":
            return web.json_response({"text": text})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for part in (text[:7], text[7:]):
            await resp.write(f"data: {json.dumps({'type': 'transcript.text.delta', 'delta': part})}\n\n".encode())
        await resp.write(f"data: {json.dumps({'type': 'transcript.text.done', 'text': text})}\n\n".encode())
        return resp

    async def conversation(self, ws):
        await ws.send_json({"type": "session.created", "session": {
            "input_sample_rate": 24000, "output_sample_rate": 24000, "input_frame_samples": self.FRAME}})
        await ws.send_json({"type": "response.created", "response": {"id": "resp", "status": "in_progress"}})
        n_bytes, frames, text = 0, 0, ""
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                n_bytes += len(msg.data)
                while n_bytes >= 2 * self.FRAME * (frames + 1):
                    frames += 1
                    if frames == 1 or (self.drop_frame and frames == 2):
                        continue  # the first frame gives nothing
                    audio = base64.b64encode(bytes(2 * self.FRAME)).decode()
                    await ws.send_json({"type": "response.output_audio.delta", "delta": audio})
                    if frames % 2 == 0:
                        text += "a"
                        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": "a"})
            elif json.loads(msg.data)["type"] == "input_audio_buffer.commit":
                await ws.send_json({"type": "response.output_audio_transcript.done", "transcript": text})
                await ws.send_json({"type": "response.done", "response": {"id": "resp", "status": "completed"}})
                break
        await ws.close()
        return ws

    async def realtime(self, request):
        if self.busy_handshakes > 0:
            self.busy_handshakes -= 1
            return web.Response(status=503, text="busy")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if request.query.get("model") == "s2s":
            return await self.conversation(ws)
        if self.sglang:
            return await self.sglang_realtime(ws)
        await ws.send_json({"type": "transcription_session.created", "session": {"input_sample_rate": 16000}})
        n_bytes = 0
        async for msg in ws:
            event = json.loads(msg.data)
            if event["type"] == "input_audio_buffer.append":
                n_bytes += len(event["audio"])
                if n_bytes > 1000:
                    await ws.send_json({"type": "conversation.item.input_audio_transcription.delta", "delta": "SAMPLE "})
                    n_bytes = -10**9
            elif event["type"] == "input_audio_buffer.commit":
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
            elif not updated or (event["type"] == "input_audio_buffer.append" and event["sglang"]["seq"] != seq):
                await ws.send_json({"type": "error", "error": {"message": f"unexpected {event['type']}"}})
            elif event["type"] == "input_audio_buffer.append":
                seq, n_bytes = seq + 1, n_bytes + len(event["audio"])
                if n_bytes > 1000:
                    await ws.send_json({"type": "response.output_text.delta", "delta": "SAMPLE "})
                    n_bytes = -10**9
            elif event["type"] == "sglang.input_audio.end":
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

    def test_pass_needs_p90_no_failure_and_no_violation(self):
        rows = [dict(ok=True, rejected=False, seconds=1.0, latency_s=x, rtf=x, repeat=1, wall_s=1.0)
                for x in (0.1,) * 9 + (2.0,)]
        self.assertTrue(report.summarize("closed", 1, rows, sla_s=1.0, max_reject=0.0)["passed"])
        rows[-2]["latency_s"] = 2.0
        self.assertFalse(report.summarize("closed", 1, rows, sla_s=1.0, max_reject=0.0)["passed"])
        rows[-2]["latency_s"] = 0.1
        rows[0]["violations"] = ["x"]
        self.assertFalse(report.summarize("realtime", 1, rows, sla_s=1.0, max_reject=0.0)["passed"])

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
        return report.summarize(mode, n, rows, sla_s=1.0, max_reject=0.0)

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
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).burst(self.samples, 3, 2))
        self.assertEqual(len(rows), 6)
        for rnd in (1, 2):
            self.assertEqual(len({r["id"] for r in rows if r["round"] == rnd}), 3)

    def test_sustain_paces_by_utterance_length(self):
        t = time.perf_counter()
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).sustain(self.samples, 2, 1.5, 0.3, 0))
        self.assertGreater(time.perf_counter() - t, 1.5)
        self.assertGreaterEqual(len(rows), 2 * int(1.5 / 0.3) - 2)  # one utterance per 0.3 s per user
        level = self.run_level("sustain", rows, 2)
        self.assertEqual(level["metric"], "delay_s")
        self.assertLess(level["p90_s"], 0.5)

    def test_realtime_session(self):
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:2], 2, 1, 0, 100, 0))
        self.assertTrue(all(r["ok"] and not r["violations"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertIsNotNone(rows[0]["first_text_s"])

    def test_s2s_conversation(self):
        # 0.3 s at 16 kHz is 7200 samples at 24 kHz: 3 whole frames in, 2 out
        self.assertEqual(len(self.samples[0].pcm16_at(24000)), 2 * 7200)
        rows = asyncio.run(Client(self.fake.url, "s2s", "en", 10).s2s(self.samples[:2], 2, 1, 0, 0))
        for r in rows:
            self.assertTrue(r["ok"] and not r["violations"], r)
            self.assertEqual((r["frames_in"], r["frames_out"], len(r["frame_latency_s"]), r["text"]), (3, 2, 2, "a"))
            self.assertIsNotNone(r["first_audio_s"])
        report.score_rows(rows, None, {s.id: "a" for s in self.samples})
        level = report.summarize("s2s", 2, rows, sla_s=1.0, max_reject=0.0)
        self.assertEqual((level["ok"], level["violations"], level["match"], level["wer"]), (2, 0, 1.0, None))
        self.assertIsNotNone(level["frame_latency_p90_s"])
        self.assertTrue(level["passed"])
        self.assertIn("| - |", report.table([dict(level, server=None)]))  # no WER

    def test_s2s_missing_frame_is_a_violation(self):
        self.fake.drop_frame = True
        rows = asyncio.run(Client(self.fake.url, "s2s", "en", 10).s2s(self.samples[:1], 1, 1, 0, 0))
        self.assertTrue(rows[0]["ok"])
        self.assertIn("1 output frames for 3 input frames, expected one fewer", rows[0]["violations"])
        self.assertFalse(report.summarize("s2s", 1, rows, sla_s=1.0, max_reject=0.0)["passed"])

    def test_realtime_session_sglang_protocol(self):
        self.fake.sglang = True
        client = Client(self.fake.url, "m", "en", 10, realtime_protocol="sglang")
        rows = asyncio.run(client.realtime(self.samples[:2], 2, 1, 0, 100, 0))
        self.assertTrue(all(r["ok"] and not r["violations"] and r["text"] == "SAMPLE NUMBER" for r in rows), rows)
        self.assertTrue(all(r["deltas_match"] and r["latency_s"] >= 0 for r in rows), rows)
        self.assertIsNotNone(rows[0]["first_text_s"])
        # the OpenAI client does not get through this server's first event
        rows = asyncio.run(Client(self.fake.url, "m", "en", 10).realtime(self.samples[:1], 1, 1, 0, 100, 0))
        self.assertIn("session.created", rows[0]["error"])

    def test_realtime_retries_a_busy_handshake(self):
        for protocol in ("openai", "sglang"):
            self.fake.sglang, self.fake.busy_handshakes = protocol == "sglang", 2
            client = Client(self.fake.url, "m", "en", 10, realtime_protocol=protocol)
            rows = asyncio.run(client.realtime(self.samples[:1], 1, 1, 0, 100, 0))
            self.assertTrue(rows[0]["ok"] and rows[0]["text"] == "SAMPLE NUMBER", rows)
            self.assertEqual(rows[0]["retries"], 2)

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
