# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""Requests under four load patterns, one level (N) at a time. All of them send the
samples of one dataset; requests sent together carry different samples.

Through POST /v1/audio/transcriptions (--stream: as server-sent events):

  closed    N requests always in flight, every sample once per repeat. Latency = send ->
            reply; throughput over each pass.
  burst     N users send one sample each at the same instant, round after round, after 2
            warm-up rounds. Latency = send -> reply; throughput over the rounds' spans.
  sustain   N users talk without a pause: each utterance is sent the moment it ends, one in
            flight per user, users staggered, so requests arrive at about N / mean length
            per second whatever the server does. Delay = end of utterance -> reply, queueing
            included: once the server falls behind it grows for the rest of the level.
            Utterances ending in the first --warmup seconds are not counted.

Through the WebSocket /v1/realtime (streaming models):

  realtime  N sessions always in flight, every sample once per repeat; each session sends
            its audio in --chunk-ms packets at the pace of speech (x --pace), then commits.
            Latency = commit -> final transcript (end of speech to final text); also the
            first partial text and the gaps between partials.
            --realtime-protocol sglang speaks SGLang-Omni's native session instead of the
            OpenAI transcription session; the times are taken at the same points.

  s2s       Speech-to-speech models: N conversations always in flight, every sample once
            per repeat, as the user's side. Each sends its audio, resampled to the model's
            rate, in the model's frames at the pace of speech (x --pace), then commits.
            Output frame k answers once input frame k + 1 is in; frame latency is the time
            between the two. Latency = the conversation's P90 frame latency; also the first
            audio, and frame latency pooled over the level.

Both at once (--mode suite, its third table):

  mixed     realtime, while U whole files stay in flight through POST: a server that takes
            both must not let the files delay the live sessions.
"""

from __future__ import annotations

import asyncio
import base64
import json
import random
import time

import aiohttp
import numpy as np

from benchmarks.datasets import Sample


async def transcribe(session: aiohttp.ClientSession, url: str, model: str, language: str, sample: Sample,
                     t0: float, stream: bool = False) -> dict:
    """One request; times relative to t0 (perf_counter)."""
    form = aiohttp.FormData()
    form.add_field("model", model)
    form.add_field("language", language)
    form.add_field("response_format", "json")
    if stream:
        form.add_field("stream", "true")
    form.add_field("file", sample.wav, filename=f"{sample.id}.wav", content_type="audio/wav")
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False)
    start = time.perf_counter()
    try:
        async with session.post(url, data=form) as r:
            row["http_status"] = r.status
            if r.status != 200:
                body = await r.text()
                # the replies of a full server: a router's 429, a worker's 503
                row["rejected"] = r.status in (429, 503)
                row["error"] = f"HTTP {r.status}: {body[:200]}"
            elif stream:
                row.update(await _read_events(r, start))
            else:
                payload = await r.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                    raise ValueError(f"no text in {str(payload)[:200]}")
                row.update(ok=True, text=payload["text"])
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    end = time.perf_counter()
    row.update(t_send=start - t0, t_done=end - t0, latency_s=end - start)
    if row["ok"]:
        row["rtf"] = row["latency_s"] / sample.seconds
    return row


async def _read_events(r: aiohttp.ClientResponse, start: float) -> dict:
    """transcript.text.delta ... transcript.text.done, as OpenAI streams a transcription."""
    deltas, times, done = [], [], None
    async for raw in r.content:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if event.get("type") == "transcript.text.delta":
            deltas.append(event.get("delta", ""))
            times.append(time.perf_counter() - start)
        elif event.get("type") == "transcript.text.done":
            done = event.get("text", "")
        elif event.get("type") == "error":
            raise ValueError(f"error event: {event.get('error')}")
    if done is None:
        raise ValueError("the stream ended without transcript.text.done")
    return dict(ok=True, text=done, text_ttft_s=times[0] if times else None,
                inter_chunk_s=[b - a for a, b in zip(times, times[1:])], deltas_match=("".join(deltas) == done))


async def _ws_connect(session: aiohttp.ClientSession, url: str, row: dict) -> aiohttp.ClientWebSocketResponse:
    """Opens the WebSocket. A 503 at the handshake is tried again for 2 s: a server with a
    connection limit counts a session a moment longer than its client sees it end."""
    deadline = time.perf_counter() + 2.0
    while True:
        try:
            return await session.ws_connect(url)
        except aiohttp.WSServerHandshakeError as e:
            if e.status != 503 or time.perf_counter() >= deadline:
                raise
            row["retries"] = row.get("retries", 0) + 1
            await asyncio.sleep(0.05)


async def realtime_session(session: aiohttp.ClientSession, url: str, sample: Sample, t0: float,
                           chunk_ms: float, pace: float) -> dict:
    """One utterance over the realtime WebSocket, sent at `pace` times the speed of speech
    (0: as fast as possible). Times relative to t0; partials relative to the audio start."""
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False, violations=[])
    pcm = sample.pcm16()
    per_chunk = max(2, int(sample.rate * chunk_ms / 1000) * 2)
    start = time.perf_counter()
    row["t_send"] = start - t0
    try:
        async with await _ws_connect(session, url, row) as ws:
            created = json.loads((await ws.receive()).data)
            if created.get("type") != "transcription_session.created":
                raise ValueError(f"first event {created.get('type')!r}, not transcription_session.created")
            rate = created.get("session", {}).get("input_sample_rate", sample.rate)
            if rate != sample.rate:
                raise ValueError(f"the session takes {rate} Hz audio, the sample is {sample.rate} Hz")

            committed = asyncio.get_running_loop().create_future()

            async def send():
                audio0 = time.perf_counter()
                for i in range(0, len(pcm), per_chunk):
                    chunk = pcm[i:i + per_chunk]
                    if pace > 0:  # a packet leaves once its audio has been spoken
                        due = audio0 + (i + len(chunk)) / 2 / sample.rate / pace
                        await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    await ws.send_str(json.dumps({"type": "input_audio_buffer.append",
                                                  "audio": base64.b64encode(chunk).decode()}))
                await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
                committed.set_result(time.perf_counter())

            sender = asyncio.create_task(send())
            deltas, times, transcript = [], [], None
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    kind = event.get("type", "")
                    if kind.endswith("input_audio_transcription.delta"):
                        deltas.append(event.get("delta", ""))
                        times.append(time.perf_counter() - start)
                    elif kind.endswith("input_audio_transcription.completed"):
                        transcript = event.get("transcript", "")
                        break
                    elif kind == "error":
                        row["violations"].append(f"error event: {event.get('error', {}).get('message')}")
                end = time.perf_counter()
                if transcript is not None:
                    await sender
            finally:
                if not sender.done():
                    sender.cancel()
        if transcript is None:
            raise ValueError("the session closed without a completed transcript")
        t_commit = committed.result()
        if "".join(deltas) != transcript:
            row["violations"].append("the partials do not add up to the completed transcript")
        row.update(ok=True, text=transcript, latency_s=end - t_commit, first_text_s=times[0] if times else None,
                   inter_chunk_s=[b - a for a, b in zip(times, times[1:])], rtf=(end - start) / sample.seconds)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    row["t_done"] = time.perf_counter() - t0
    row.setdefault("latency_s", row["t_done"] - row["t_send"])
    return row


async def conversation_session(session: aiohttp.ClientSession, url: str, sample: Sample, t0: float,
                               pace: float) -> dict:
    """One conversation over the realtime WebSocket with a speech-to-speech model, the sample
    as the user's side, sent at `pace` times the speed of speech (0: as fast as possible).
    Times relative to t0; the first audio relative to the connection."""
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False, violations=[])
    start = time.perf_counter()
    row["t_send"] = start - t0
    try:
        async with await _ws_connect(session, url, row) as ws:
            created = json.loads((await ws.receive()).data)
            if created.get("type") == "error":  # a model with all its conversations taken
                message = created.get("error", {}).get("message", "")
                row["rejected"] = "busy" in message
                raise ValueError(message)
            if created.get("type") != "session.created":
                raise ValueError(f"first event {created.get('type')!r}, not session.created")
            info = created.get("session", {})
            rate = info.get("input_sample_rate", sample.rate)
            frame = 2 * (info.get("input_frame_samples") or round(rate * 0.08))  # bytes of PCM16
            pcm = sample.pcm16_at(rate)
            sent: list[float] = []  # each whole frame sent

            async def send():
                audio0 = time.perf_counter()
                for i in range(0, len(pcm), frame):
                    chunk = pcm[i:i + frame]
                    if pace > 0:  # a frame leaves once its audio has been spoken
                        due = audio0 + (i + len(chunk)) / 2 / rate / pace
                        await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    await ws.send_bytes(chunk)
                    if len(chunk) == frame:
                        sent.append(time.perf_counter())
                await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))

            sender = asyncio.create_task(send())
            got, deltas, transcript, done = [], [], None, False
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    kind = event.get("type", "")
                    if kind == "response.output_audio.delta":
                        got.append(time.perf_counter())
                        if not event.get("delta"):
                            row["violations"].append("an empty audio delta")
                    elif kind == "response.output_audio_transcript.delta":
                        deltas.append(event.get("delta", ""))
                    elif kind == "response.output_audio_transcript.done":
                        transcript = event.get("transcript", "")
                    elif kind == "response.done":
                        done = True
                        break
                    elif kind == "error":
                        row["violations"].append(f"error event: {event.get('error', {}).get('message')}")
                end = time.perf_counter()
                if done:
                    await sender
            finally:
                if not sender.done():
                    sender.cancel()
        if not done:
            raise ValueError("the conversation closed without response.done")
        if len(got) != max(0, len(sent) - 1):
            row["violations"].append(f"{len(got)} output frames for {len(sent)} input frames, expected one fewer")
        if transcript is None or "".join(deltas) != transcript:
            row["violations"].append("the transcript deltas do not add up to the done transcript")
        lat = [g - sent[k + 1] for k, g in enumerate(got) if k + 1 < len(sent)]
        row.update(ok=True, text=transcript or "", frames_in=len(sent), frames_out=len(got), frame_latency_s=lat,
                   latency_s=float(np.percentile(lat, 90)) if lat else None,
                   first_audio_s=got[0] - start if got else None, rtf=(end - start) / sample.seconds)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    row["t_done"] = time.perf_counter() - t0
    if row.get("latency_s") is None:
        row["latency_s"] = row["t_done"] - row["t_send"]
    return row


async def sglang_session(session: aiohttp.ClientSession, url: str, sample: Sample, t0: float,
                         chunk_ms: float, pace: float) -> dict:
    """realtime_session() over SGLang-Omni's native session: session.update after
    session.created, numbered appends, sglang.input_audio.end in place of a commit, text in
    response.output_text.delta / .done, and sglang.input_audio.drained once all is out."""
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False, violations=[])
    pcm = sample.pcm16()
    per_chunk = max(2, int(sample.rate * chunk_ms / 1000) * 2)
    start = time.perf_counter()
    row["t_send"] = start - t0

    async def expect(ws, kind):
        while True:
            msg = await ws.receive()
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise ValueError(f"the session closed before {kind}")
            event = json.loads(msg.data)
            if event.get("type") == kind:
                return event
            if event.get("type") == "error":
                raise ValueError(f"error before {kind}: {json.dumps(event.get('error', event))[:200]}")

    try:
        async with await _ws_connect(session, url, row) as ws:
            await expect(ws, "session.created")
            await ws.send_str(json.dumps({"event_id": "configure", "type": "session.update",
                                          "session": {"output_modalities": ["text"]}}))
            await expect(ws, "session.updated")

            ended = asyncio.get_running_loop().create_future()

            async def send():
                audio0 = time.perf_counter()
                for seq, i in enumerate(range(0, len(pcm), per_chunk)):
                    chunk = pcm[i:i + per_chunk]
                    if pace > 0:  # a packet leaves once its audio has been spoken
                        due = audio0 + (i + len(chunk)) / 2 / sample.rate / pace
                        await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    await ws.send_str(json.dumps({"event_id": f"audio-{seq}", "type": "input_audio_buffer.append",
                                                  "audio": base64.b64encode(chunk).decode(), "sglang": {"seq": seq}}))
                await ws.send_str(json.dumps({"event_id": "end", "type": "sglang.input_audio.end"}))
                ended.set_result(time.perf_counter())

            sender = asyncio.create_task(send())
            deltas, times, transcript, end = [], [], None, None
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    kind = event.get("type", "")
                    if kind == "response.output_text.delta":
                        deltas.append(event.get("delta", ""))
                        times.append(time.perf_counter() - start)
                    elif kind == "response.output_text.done":
                        transcript, end = event.get("text", ""), time.perf_counter()
                    elif kind == "sglang.input_audio.drained":
                        break
                    elif kind == "error":
                        row["violations"].append(f"error event: {json.dumps(event.get('error', event))[:200]}")
                        break
                if transcript is not None:
                    await sender
                    await ws.send_str(json.dumps({"event_id": "close", "type": "session.close"}))
                    # the server counts the session until about session.closed: a client that
                    # leaves earlier opens its next one while this one still counts
                    try:
                        while True:
                            msg = await ws.receive(timeout=10)
                            if msg.type != aiohttp.WSMsgType.TEXT or json.loads(msg.data).get("type") == "session.closed":
                                break
                    except asyncio.TimeoutError:
                        row["violations"].append("no session.closed within 10 s of session.close")
            finally:
                if not sender.done():
                    sender.cancel()
        if transcript is None:
            raise ValueError("the session ended without response.output_text.done"
                             + (f" ({row['violations'][-1]})" if row["violations"] else ""))
        row.update(ok=True, text=transcript, latency_s=end - ended.result(), first_text_s=times[0] if times else None,
                   inter_chunk_s=[b - a for a, b in zip(times, times[1:])], rtf=(end - start) / sample.seconds,
                   deltas_match="".join(deltas) == transcript)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    row["t_done"] = time.perf_counter() - t0
    row.setdefault("latency_s", row["t_done"] - row["t_send"])
    return row


REALTIME_PROTOCOLS = {"openai": realtime_session, "sglang": sglang_session}


class Client:
    def __init__(self, base_url: str, model: str, language: str, timeout_s: float, stream: bool = False,
                 realtime_protocol: str = "openai"):
        self.realtime_session = REALTIME_PROTOCOLS[realtime_protocol]
        base = base_url.rstrip("/")
        self.url = base + "/v1/audio/transcriptions"
        self.ws_url = base.replace("http", "ws", 1) + "/v1/realtime?model=" + model
        self.model, self.language, self.stream = model, language, stream
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)

    def session(self) -> aiohttp.ClientSession:
        return aiohttp.ClientSession(timeout=self.timeout, connector=aiohttp.TCPConnector(limit=0))

    async def one(self, session, sample, t0):
        return await transcribe(session, self.url, self.model, self.language, sample, t0, self.stream)

    async def _passes(self, samples, n, repeats, warmup, send) -> list[dict]:
        rows: list[dict] = []
        async with self.session() as s:
            if warmup:
                await asyncio.gather(*(send(s, samples[0], time.perf_counter()) for _ in range(warmup)))
            for rep in range(1, repeats + 1):
                sem = asyncio.Semaphore(n)

                async def limited(sample):
                    async with sem:
                        return await send(s, sample, t0)

                t0 = time.perf_counter()
                out = await asyncio.gather(*(limited(x) for x in samples))
                wall = time.perf_counter() - t0
                rows += [dict(r, repeat=rep, wall_s=wall) for r in out]
        return rows

    async def closed(self, samples: list[Sample], n: int, repeats: int, warmup: int) -> list[dict]:
        return await self._passes(samples, n, repeats, warmup, self.one)

    async def realtime(self, samples: list[Sample], n: int, repeats: int, warmup: int, chunk_ms: float,
                       pace: float) -> list[dict]:
        async def send(s, sample, t0):
            return await self.realtime_session(s, self.ws_url, sample, t0, chunk_ms, pace)

        return await self._passes(samples, n, repeats, warmup, send)

    async def mixed(self, samples: list[Sample], files: list[Sample], n: int, uploads: int, repeats: int, warmup: int,
                    chunk_ms: float, pace: float, lead_s: float = 3.0) -> tuple[list[dict], list[dict], tuple[float, float]]:
        """realtime() over `samples` while `uploads` requests with `files` stay in flight, from
        lead_s before the first session until the last one ends. Returns the sessions' rows,
        the uploads' rows (times on the perf_counter clock) and the sessions' span on it."""
        stop, up_rows = asyncio.Event(), []

        async def worker(s, w):
            k = w
            while not stop.is_set():
                up_rows.append(await self.one(s, files[k % len(files)], 0.0))
                k += uploads

        async with self.session() as s:
            workers = [asyncio.create_task(worker(s, w)) for w in range(uploads)]
            if uploads:
                await asyncio.sleep(lead_s)
            lo = time.perf_counter()
            try:
                rows = await self.realtime(samples, n, repeats, warmup, chunk_ms, pace)
            finally:
                hi = time.perf_counter()
                stop.set()
                await asyncio.gather(*workers)  # the uploads in flight finish
        return rows, up_rows, (lo, hi)

    async def s2s(self, samples: list[Sample], n: int, repeats: int, warmup: int, pace: float) -> list[dict]:
        async def send(s, sample, t0):
            return await conversation_session(s, self.ws_url, sample, t0, pace)

        return await self._passes(samples, n, repeats, warmup, send)

    async def burst(self, samples: list[Sample], n: int, repeats: int) -> list[dict]:
        pick = lambda u, k: samples[(u + k * n) % len(samples)]  # noqa: E731 - users that send together send different samples
        rows: list[dict] = []
        async with self.session() as s:
            t0 = time.perf_counter()
            for rnd in range(-2, repeats):
                out = await asyncio.gather(*(self.one(s, pick(u, rnd), t0) for u in range(n)))
                if rnd >= 0:
                    rows += [dict(r, round=rnd + 1, user=u) for u, r in enumerate(out)]
        return rows

    async def sustain(self, samples: list[Sample], n: int, duration_s: float, warmup_s: float,
                      seed: int) -> list[dict]:
        pick = lambda u, k: samples[(u + k * n) % len(samples)]  # noqa: E731
        rows: list[dict] = []
        async with self.session() as s:
            t0 = time.perf_counter()
            start = t0 + 1.0
            end = start + duration_s

            async def user(u):
                rng = random.Random(f"{seed}-{n}-{u}")
                # already talking at start: the first utterance ends uniformly in [start, start + length)
                spoke_from, k = start - rng.random() * pick(u, 0).seconds, 0
                while True:
                    utt = pick(u, k)
                    due = spoke_from + utt.seconds
                    if due > end:
                        return
                    await asyncio.sleep(max(0.0, due - time.perf_counter()))
                    r = await self.one(s, utt, t0)
                    r.update(user=u, k=k, t_due=due - t0, warm=due < start + warmup_s)
                    if r["ok"]:
                        r["delay_s"] = r["t_done"] - r["t_due"]
                    rows.append(r)
                    spoke_from, k = due, k + 1

            await asyncio.gather(*(user(u) for u in range(n)))
        window = (start - t0 + warmup_s, end - t0)
        return [dict(r, window=window) for r in rows]
