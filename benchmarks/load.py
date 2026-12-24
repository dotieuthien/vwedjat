# SPDX-License-Identifier: Apache-2.0
#
# Modified for vwedjat.
"""Requests under five load patterns, one level at a time. All of them send the samples of
one dataset; requests sent together carry different samples. Every pattern leaves its
warm-up out of the numbers.

Through POST /v1/audio/transcriptions (--stream: as server-sent events):

  closed    N requests always in flight, every sample once per repeat, after N warm-up
            requests. Latency = send -> reply; throughput over each pass.
  burst     N users send one sample each at the same instant and wait for every reply,
            round after round, after 2 warm-up rounds. Latency = send -> reply; also each
            round's time (first send -> last reply); throughput over the rounds' spans.
  sustain   N users talk without a pause for --duration: each utterance is sent the moment
            it ends, one in flight per user, users at random points of their first one, so
            requests arrive at about N / mean length per second whatever the server does.
            Delay = end of utterance -> reply, queueing included: once the server falls
            behind it grows for the rest of the level. With --request-rate R instead,
            requests arrive as a Poisson process of R a second (sglang.bench_serving's
            --request-rate), at most --max-concurrency in flight, the rest waiting at the
            client; delay = arrival -> reply, that wait included. Utterances due in the
            first --warmup seconds are not counted.

Through the WebSocket /v1/realtime (streaming models):

  realtime  N users talk without a pause for --duration, a session per utterance: each
            sends its audio in --chunk-ms packets at the pace of speech (x --pace), commits,
            and opens its next session once the final text is in. Users start at random
            within the warm-up; sessions that start in the first --warmup seconds are not
            counted. Final text = commit -> final transcript (end of speech to final text);
            first text = audio start -> the first partial with text (empty and blank ones
            do not count), or the final text without one; also the gaps between those
            partials, how late the client sent its packets, and each session's phases:
            connecting, open, sending audio, awaiting the final text.
            --realtime-protocol sglang speaks SGLang-Omni's native session instead of the
            OpenAI transcription session; the times are taken at the same points.

--mode suite sends each sample to one session (a pass over the samples) and adds:

  mixed     realtime, while U whole files stay in flight through POST: a server that takes
            both must not let the files delay the live sessions.
"""

from __future__ import annotations

from array import array
import asyncio
import base64
import functools
import itertools
import json
import math
import random
import time

import aiohttp

from benchmarks.datasets import Sample

LATE_S = 0.05  # default: a packet sent this much after its audio was spoken is late, the client fell behind

# the replies of a full server: a router's 429, a worker's 503
BUSY = (429, 503)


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
                row["rejected"] = r.status in BUSY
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
            if deltas[-1].strip():  # a delta with text: empty or blank ones show the user nothing
                times.append(time.perf_counter() - start)
        elif event.get("type") == "transcript.text.done":
            done = event.get("text", "")
        elif event.get("type") == "error":
            raise ValueError(f"error event: {event.get('error')}")
    if done is None:
        raise ValueError("the stream ended without transcript.text.done")
    return dict(ok=True, text=done, text_ttft_s=times[0] if times else None,
                inter_chunk_s=[b - a for a, b in zip(times, times[1:])], deltas_match=("".join(deltas) == done))


async def _stream_audio(ws, pcm: bytes, rate: int, chunk_ms: float, pace: float, append, end: str, st: dict,
                        late_s: float) -> None:
    """Sends pcm in chunk_ms packets, each once its audio has been spoken (x pace; 0: no
    pause), then `end`. Fills st: when the audio began and ended (perf_counter) and how late
    the packets left, a packet more than late_s after its due time being late (the client's
    cadence, which an overloaded client cannot keep)."""
    per_chunk = max(2, int(rate * chunk_ms / 1000) * 2)
    st.update(audio0=time.perf_counter(), packets=0, late_packets=0, _send_lags=array("d"))
    for seq, i in enumerate(range(0, len(pcm), per_chunk)):
        chunk = pcm[i:i + per_chunk]
        due = st["audio0"] + (i + len(chunk)) / 2 / rate / pace if pace > 0 else None
        if due is not None:
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
        await ws.send_str(append(seq, chunk))
        st["packets"] += 1
        if due is not None:
            lag = time.perf_counter() - due
            st["late_packets"] += lag > late_s
            st["_send_lags"].append(lag)
    await ws.send_str(end)
    st["t_end"] = time.perf_counter()


def _times(row: dict, st: dict, t0: float, times: list[float], end: float) -> None:
    """A finished session's times. times: when each partial with text came (perf_counter).
    First text: from the audio start to the first of them, or to the final text without one;
    the gaps between them. The session's phases relative to t0: t_send (connecting), t_open
    (the WebSocket open), t_audio (audio from here), t_commit (all of it sent), t_final (the
    final text), t_close."""
    a0 = st["audio0"]
    row.update(latency_s=end - st["t_end"], first_text_s=(times[0] if times else end) - a0,
               inter_chunk_s=[b - a for a, b in zip(times, times[1:])], connect_s=a0 - t0 - row["t_send"],
               t_audio=a0 - t0, t_commit=st["t_end"] - t0, t_final=end - t0,
               send_lag_max_s=max(st["_send_lags"], default=None),
               **{k: st[k] for k in ("packets", "late_packets", "_send_lags")})


def _failed(row: dict, e: Exception) -> None:
    row["error"] = f"{type(e).__name__}: {e}"
    # a handshake still refused after the retries: the server is full
    row["rejected"] = isinstance(e, aiohttp.WSServerHandshakeError) and e.status in BUSY


async def _ws_connect(session: aiohttp.ClientSession, url: str, row: dict) -> aiohttp.ClientWebSocketResponse:
    """Opens the WebSocket. A 503 at the handshake is tried again for 2 s: a server with a
    connection limit counts a session a moment longer than its client sees it end."""
    deadline = time.perf_counter() + 2.0
    while True:
        try:
            return await session.ws_connect(url)
        except aiohttp.WSServerHandshakeError as e:
            if e.status not in BUSY or time.perf_counter() >= deadline:
                raise
            row["retries"] = row.get("retries", 0) + 1
            await asyncio.sleep(0.05)


async def realtime_session(session: aiohttp.ClientSession, url: str, sample: Sample, t0: float,
                           chunk_ms: float, pace: float, late_s: float = LATE_S) -> dict:
    """One utterance over the realtime WebSocket, sent at `pace` times the speed of speech
    (0: as fast as possible). Times relative to t0; partials relative to the audio start."""
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False, violations=[])
    pcm = sample.pcm16()
    start = time.perf_counter()
    row["t_send"] = start - t0
    try:
        async with await _ws_connect(session, url, row) as ws:
            row["t_open"] = time.perf_counter() - t0
            first = await ws.receive()
            if first.type != aiohttp.WSMsgType.TEXT:  # closed or failed before the session: a failed session
                raise ValueError(f"the server ended the connection before session.created ({first.type.name}: {first.extra})")
            created = json.loads(first.data)
            # the transcription session of the beta Realtime API, or the session of the GA one
            if created.get("type") not in ("transcription_session.created", "session.created"):
                raise ValueError(f"first event {created.get('type')!r}, not transcription_session.created")
            rate = created.get("session", {}).get("input_sample_rate", sample.rate)
            if rate != sample.rate:
                raise ValueError(f"the session takes {rate} Hz audio, the sample is {sample.rate} Hz")

            st: dict = {}
            sender = asyncio.create_task(_stream_audio(
                ws, pcm, sample.rate, chunk_ms, pace,
                lambda seq, chunk: json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}),
                json.dumps({"type": "input_audio_buffer.commit"}), st, late_s))
            deltas, times, transcript = [], [], None
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    kind = event.get("type", "")
                    if kind.endswith("input_audio_transcription.delta"):
                        deltas.append(event.get("delta", ""))
                        if deltas[-1].strip():  # a delta with text: empty or blank ones show the user nothing
                            times.append(time.perf_counter())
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
        row["t_close"] = time.perf_counter() - t0
        if transcript is None:
            raise ValueError("the session closed without a completed transcript")
        if "".join(deltas) != transcript:
            row["violations"].append("the partials do not add up to the completed transcript")
        _times(row, st, t0, times, end)
        row.update(ok=True, text=transcript, rtf=(end - start) / sample.seconds)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        _failed(row, e)
    row["t_done"] = time.perf_counter() - t0
    row.setdefault("latency_s", row["t_done"] - row["t_send"])
    if "t_open" in row:  # failed while open: open until now
        row.setdefault("t_close", row["t_done"])
    return row


async def sglang_session(session: aiohttp.ClientSession, url: str, sample: Sample, t0: float,
                         chunk_ms: float, pace: float, late_s: float = LATE_S) -> dict:
    """realtime_session() over SGLang-Omni's native session: session.update after
    session.created, numbered appends, sglang.input_audio.end in place of a commit, text in
    response.output_text.delta / .done, and sglang.input_audio.drained once all is out."""
    row = dict(id=sample.id, seconds=sample.seconds, ok=False, rejected=False, violations=[])
    pcm = sample.pcm16()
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
            row["t_open"] = time.perf_counter() - t0
            await expect(ws, "session.created")
            await ws.send_str(json.dumps({"event_id": "configure", "type": "session.update",
                                          "session": {"output_modalities": ["text"]}}))
            await expect(ws, "session.updated")

            st: dict = {}
            sender = asyncio.create_task(_stream_audio(
                ws, pcm, sample.rate, chunk_ms, pace,
                lambda seq, chunk: json.dumps({"event_id": f"audio-{seq}", "type": "input_audio_buffer.append",
                                               "audio": base64.b64encode(chunk).decode(), "sglang": {"seq": seq}}),
                json.dumps({"event_id": "end", "type": "sglang.input_audio.end"}), st, late_s))
            deltas, times, transcript, end = [], [], None, None
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    kind = event.get("type", "")
                    if kind == "response.output_text.delta":
                        deltas.append(event.get("delta", ""))
                        if deltas[-1].strip():
                            times.append(time.perf_counter())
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
        row["t_close"] = time.perf_counter() - t0
        if transcript is None:
            raise ValueError("the session ended without response.output_text.done"
                             + (f" ({row['violations'][-1]})" if row["violations"] else ""))
        _times(row, st, t0, times, end)
        row.update(ok=True, text=transcript, rtf=(end - start) / sample.seconds, deltas_match="".join(deltas) == transcript)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        _failed(row, e)
    row["t_done"] = time.perf_counter() - t0
    row.setdefault("latency_s", row["t_done"] - row["t_send"])
    if "t_open" in row:  # failed while open: open until now
        row.setdefault("t_close", row["t_done"])
    return row


REALTIME_PROTOCOLS = {"openai": realtime_session, "sglang": sglang_session}


class Client:
    def __init__(self, base_url: str, model: str, language: str, timeout_s: float, stream: bool = False,
                 realtime_protocol: str = "openai", late_s: float = LATE_S):
        self.realtime_session = functools.partial(REALTIME_PROTOCOLS[realtime_protocol], late_s=late_s)
        base = base_url.rstrip("/")
        self.url = base + "/v1/audio/transcriptions"
        self.ws_url = base.replace("http", "ws", 1) + "/v1/realtime?model=" + model
        self.model, self.language, self.stream = model, language, stream
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        # the last level's measured time, warm-up left out (perf_counter): what the server
        # counters, the GPU and the client's CPU are read over
        self.window: tuple[float, float] | None = None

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
                if rep == 1:  # after the warm-up requests
                    lo = t0
                out = await asyncio.gather(*(limited(x) for x in samples))
                wall = time.perf_counter() - t0
                rows += [dict(r, repeat=rep, wall_s=wall) for r in out]
            self.window = (lo, time.perf_counter())
        return rows

    async def closed(self, samples: list[Sample], n: int, repeats: int, warmup: int) -> list[dict]:
        return await self._passes(samples, n, repeats, warmup, self.one)

    async def realtime(self, samples: list[Sample], n: int, repeats: int, warmup: int, chunk_ms: float,
                       pace: float) -> list[dict]:
        async def send(s, sample, t0):
            return await self.realtime_session(s, self.ws_url, sample, t0, chunk_ms, pace)

        return await self._passes(samples, n, repeats, warmup, send)

    async def realtime_for(self, samples: list[Sample], n: int, duration_s: float, warmup_s: float, chunk_ms: float,
                           pace: float, seed: int = 0) -> list[dict]:
        """n users talking without a pause for duration_s, a session per utterance: a user opens
        its next session the moment the last one ends, with the next sample no session is
        streaming, so users at a time never send the same one. Each user starts after a
        random wait of up to the warm-up (at most a mean utterance), so sessions do not
        start and end together; sessions that start in the first warmup_s are not counted."""
        rows: list[dict] = []
        in_flight: set[int] = set()
        nxt = 0
        stagger = min(warmup_s, sum(x.seconds for x in samples) / len(samples))

        def take() -> int:
            nonlocal nxt
            for _ in range(len(samples)):
                i, nxt = nxt, (nxt + 1) % len(samples)
                if i not in in_flight:
                    in_flight.add(i)
                    return i
            raise RuntimeError(f"{n} users but {len(samples)} samples: every sample is being streamed")

        async with self.session() as s:
            t0 = time.perf_counter()
            end = t0 + duration_s

            async def user(u):
                await asyncio.sleep(random.Random(f"{seed}-{n}-{u}").random() * stagger)
                k = 0
                while time.perf_counter() < end:
                    i = take()
                    try:
                        r = await self.realtime_session(s, self.ws_url, samples[i], t0, chunk_ms, pace)
                    finally:
                        in_flight.discard(i)
                    rows.append(dict(r, user=u, k=k, warm=r["t_send"] < warmup_s))
                    k += 1

            await asyncio.gather(*(user(u) for u in range(n)))
        self.window = (t0 + warmup_s, t0 + duration_s)
        return [dict(r, window=(warmup_s, duration_s)) for r in rows]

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

    async def burst(self, samples: list[Sample], n: int, repeats: int) -> list[dict]:
        pick = lambda u, k: samples[(u + k * n) % len(samples)]  # noqa: E731 - users that send together send different samples
        rows: list[dict] = []
        async with self.session() as s:
            t0 = lo = time.perf_counter()
            for rnd in range(-2, repeats):
                if rnd == 0:  # the warm-up rounds are done
                    lo = time.perf_counter()
                out = await asyncio.gather(*(self.one(s, pick(u, rnd), t0) for u in range(n)))
                if rnd >= 0:
                    rows += [dict(r, round=rnd + 1, user=u) for u, r in enumerate(out)]
            self.window = (lo, time.perf_counter())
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
        self.window = (start + warmup_s, end)
        return [dict(r, window=window) for r in rows]

    async def poisson(self, samples: list[Sample], rate: float, duration_s: float, warmup_s: float, seed: int,
                      max_concurrency: int | None = None) -> list[dict]:
        """Requests arriving as a Poisson process of `rate` a second for duration_s, the
        samples in turn, at most max_concurrency in flight: the others wait at the client.
        rate inf: max_concurrency requests always in flight. Requests due in the first
        warmup_s are not counted."""
        if math.isinf(rate) and not max_concurrency:
            raise ValueError("an infinite request rate needs max_concurrency")
        rng = random.Random(f"{seed}-{rate:g}")
        sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        ks = itertools.count()
        rows: list[dict] = []
        async with self.session() as s:
            t0 = time.perf_counter()
            start = t0 + 1.0
            end = start + duration_s

            async def one(k, due):
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
                if sem is None:
                    r = await self.one(s, samples[k % len(samples)], t0)
                else:
                    async with sem:
                        r = await self.one(s, samples[k % len(samples)], t0)
                r.update(k=k, t_due=due - t0, warm=due < start + warmup_s)
                if r["ok"]:
                    r["delay_s"] = r["t_done"] - r["t_due"]
                rows.append(r)

            if math.isinf(rate):
                async def worker():
                    await asyncio.sleep(max(0.0, start - time.perf_counter()))
                    while (now := time.perf_counter()) < end:
                        await one(next(ks), now)

                await asyncio.gather(*(worker() for _ in range(max_concurrency)))
            else:
                due, tasks = start, []
                while (due := due + rng.expovariate(rate)) <= end:
                    tasks.append(asyncio.create_task(one(next(ks), due)))
                await asyncio.gather(*tasks)
        window = (start - t0 + warmup_s, end - t0)
        self.window = (start + warmup_s, end)
        return [dict(r, window=window) for r in rows]
