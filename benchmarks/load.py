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
  sustain   N users, each speaking an utterance, then silent (exponential pauses that make
            speech --speech-ratio of the time; 1: none), as a VAD in front of an offline
            model hears them: a request goes out the moment an utterance ends, with that
            utterance only. The schedule is fixed beforehand, so a user does not wait for a
            reply: when the server falls behind, requests pile up and the delay (end of
            utterance -> reply, queueing included) grows for the rest of the level. With
            --request-rate R instead, requests arrive as a Poisson process of R a second
            (sglang.bench_serving's --request-rate), at most --max-concurrency in flight,
            the rest waiting at the client; delay = arrival -> reply, that wait included.
            Utterances due in the first --warmup seconds are not counted.

Through the WebSocket /v1/realtime (streaming models):

  realtime  continuous (--realtime-workload, the default): N streams, a WebSocket each for
            the whole level, all of them open before it starts. A stream is the set's
            utterances back to back, sent in --chunk-ms packets at the pace of speech
            (x --pace) on a fixed schedule, without waiting for any text; streams start
            spread over the warm-up, at random within their slot, and commit at their end.
            First text = audio start -> the first partial with text (empty and blank ones
            do not count), during the ramp-up; final text = commit -> final transcript.
            Measured over [--warmup, --duration]: the audio really sent (against N x pace),
            the streams sending, each packet's lag split into the client's event loop and
            the server's socket, the event loop's own lag, the gaps between partials, and
            the processing lag when the server reports how far it got.
            sessions: N users talk without a pause, a session per utterance: each sends
            its audio, commits, and opens its next session once the final text is in.
            Users start at random within the warm-up; sessions that start in the first
            --warmup seconds are not counted.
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
import errno
import functools
import gc
import itertools
import json
import math
import random
import time

import aiohttp

from benchmarks.datasets import Sample, Stream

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


def _packets(pcm: bytes, rate: int, chunk_ms: float):
    """pcm in packets of chunk_ms (the last one shorter)."""
    n = packet_bytes(rate, chunk_ms)
    return (pcm[i:i + n] for i in range(0, len(pcm), n))


def packet_bytes(rate: int, chunk_ms: float) -> int:
    return max(2, int(rate * chunk_ms / 1000) * 2)


async def _stream_audio(ws, packets, rate: int, pace: float, append, end: str, st: dict, late_s: float,
                        start: float | None = None, send_timeout: float | None = None) -> None:
    """Sends PCM16 `packets`, each once its audio has been spoken (x pace; 0: no pause) on a
    schedule fixed from `start` (perf_counter, default now): a late packet does not move the
    next one. Then `end`. Fills st: when the audio began and ended, and per packet when it
    was sent, its seconds of audio and how late it left, that lag split into the client's
    part (the event loop resumed the sender late) and the server's (the socket did not
    take the packet: backpressure). A packet inherits the lag of the one before it in the
    same shares. One part over late_s makes the packet late (client) or blocked (server)."""
    a0 = time.perf_counter() if start is None else start
    st.update(audio0=a0, packets=0, late_packets=0, blocked_packets=0,
              **{k: array("d" if k in ("_sent", "_audio") else "f") for k in PACKET_ARRAYS})
    offset, prev, client, server = 0.0, None, 0.0, 0.0
    for seq, chunk in enumerate(packets):
        msg = append(seq, chunk)  # encoded before the wait, so that it is ready on time
        offset += len(chunk) / 2 / rate
        due = a0 + offset / pace if pace > 0 else None
        if due is not None:
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
        t_start = time.perf_counter()
        try:
            await asyncio.wait_for(ws.send_str(msg), send_timeout)
        except asyncio.TimeoutError:
            raise ValueError(f"packet {seq} not taken within {send_timeout:g} s: the server stopped reading") from None
        t_sent = time.perf_counter()
        st["packets"] += 1
        st["_sent"].append(t_sent)
        st["_audio"].append(len(chunk) / 2 / rate)
        if due is not None:
            ready = due if prev is None else max(due, prev)
            before = client + server
            keep = (ready - due) / before if before > 0 else 0.0
            client, server = client * keep + (t_start - ready), server * keep + (t_sent - t_start)
            st["_send_lags"].append(t_sent - due)
            st["_client_lags"].append(client)
            st["_server_lags"].append(server)
            st["late_packets"] += client > late_s
            st["blocked_packets"] += server > late_s
        prev = t_sent
    st["t_end"] = time.perf_counter()  # before the send: no answer to `end` can come earlier
    try:
        await asyncio.wait_for(ws.send_str(end), send_timeout)
    except asyncio.TimeoutError:
        raise ValueError(f"the end of the audio not taken within {send_timeout:g} s: the server stopped reading") from None


def _check_final(t_final: float, st: dict) -> None:
    """The final text answers the end of the audio, in both protocols (the commit, or
    sglang.input_audio.end): one that came before it left audio out, and has no latency."""
    if t_final < st["t_end"]:
        raise ValueError(f"the final text came {st['t_end'] - t_final:.3f} s before the end of the audio was sent")


def _audio_end_s(event: dict) -> float | None:
    """audio_end_ms in seconds; nan when it is no usable number (progress() refuses it); None without one."""
    x = event.get("audio_end_ms")
    if x is None:
        return None
    try:
        return float(x) / 1e3 if isinstance(x, (int, float)) and not isinstance(x, bool) else math.nan
    except OverflowError:
        return math.nan


# per packet, perf_counter or seconds: sent and its seconds of audio (double: they are added
# up), and in float32 (ample for ms) its lag and the lag's client and server parts
PACKET_ARRAYS = ("_sent", "_audio", "_send_lags", "_client_lags", "_server_lags")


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
               **{k: st[k] for k in ("packets", "late_packets", "blocked_packets") + PACKET_ARRAYS})


def _failed(row: dict, e: Exception) -> None:
    row["error"] = f"{type(e).__name__}: {e}"
    # a handshake still refused after the retries: the server is full
    row["rejected"] = isinstance(e, aiohttp.WSServerHandshakeError) and e.status in BUSY
    # the client's own limit (open files), not the server's
    if getattr(getattr(e, "os_error", e), "errno", None) in (errno.EMFILE, errno.ENFILE):
        row["client_error"] = True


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
                ws, _packets(pcm, sample.rate, chunk_ms), sample.rate, pace,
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
        _check_final(end, st)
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
                ws, _packets(pcm, sample.rate, chunk_ms), sample.rate, pace,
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
        _check_final(end, st)
        _times(row, st, t0, times, end)
        row.update(ok=True, text=transcript, rtf=(end - start) / sample.seconds, deltas_match="".join(deltas) == transcript)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
        _failed(row, e)
    row["t_done"] = time.perf_counter() - t0
    row.setdefault("latency_s", row["t_done"] - row["t_send"])
    if "t_open" in row:  # failed while open: open until now
        row.setdefault("t_close", row["t_done"])
    return row


class _OpenAIStream:
    """The OpenAI transcription session as one long stream: appends, a commit at its end."""
    # Events whose audio_end_ms says how far the server has transcribed the stream's audio
    # (ms from its start). OpenAI's API defines no such field on these: a server that sends
    # it keeps this contract. VAD events (speech_started, speech_stopped) carry audio times
    # too, of speech, not of work done, and are not read.
    progress = ("vwedjat.input_audio.processed",  # vwedjat's own, sent to a session opened with ?progress=true
                "conversation.item.input_audio_transcription.delta",
                "conversation.item.input_audio_transcription.completed")

    @staticmethod
    async def open(ws, rate: int) -> None:
        first = await ws.receive()
        if first.type != aiohttp.WSMsgType.TEXT:
            raise ValueError(f"the server ended the connection before session.created ({first.type.name}: {first.extra})")
        created = json.loads(first.data)
        if created.get("type") not in ("transcription_session.created", "session.created"):
            raise ValueError(f"first event {created.get('type')!r}, not transcription_session.created")
        got = created.get("session", {}).get("input_sample_rate", rate)
        if got != rate:
            raise ValueError(f"the session takes {got} Hz audio, the stream is {rate} Hz")

    @staticmethod
    def append(seq: int, chunk: bytes) -> str:
        return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})

    end = json.dumps({"type": "input_audio_buffer.commit"})

    @staticmethod
    def kind(event: dict) -> tuple[str, str] | None:
        """("delta", text), ("final", text), ("done", ""), ("error", message) or None."""
        t = event.get("type", "")
        if t.endswith("input_audio_transcription.delta"):
            return "delta", event.get("delta", "")
        if t.endswith("input_audio_transcription.completed"):
            return "final", event.get("transcript", "")
        if t == "error":
            return "error", str((event.get("error") or {}).get("message"))
        return None

    final_ends = True  # nothing follows the final text

    @staticmethod
    async def close(ws, row: dict) -> None:
        return None


class _SGLangStream:
    """SGLang-Omni's native session as one long stream (see sglang_session())."""
    progress = ()  # it reports audio accepted (received) and, at the end, drained; not how far it got

    @staticmethod
    async def open(ws, rate: int) -> None:
        async def expect(kind):
            while True:
                msg = await ws.receive()
                if msg.type != aiohttp.WSMsgType.TEXT:
                    raise ValueError(f"the session closed before {kind}")
                event = json.loads(msg.data)
                if event.get("type") == kind:
                    return
                if event.get("type") == "error":
                    raise ValueError(f"error before {kind}: {json.dumps(event.get('error', event))[:200]}")

        await expect("session.created")
        await ws.send_str(json.dumps({"event_id": "configure", "type": "session.update",
                                      "session": {"output_modalities": ["text"]}}))
        await expect("session.updated")

    @staticmethod
    def append(seq: int, chunk: bytes) -> str:
        return json.dumps({"event_id": f"audio-{seq}", "type": "input_audio_buffer.append",
                           "audio": base64.b64encode(chunk).decode(), "sglang": {"seq": seq}})

    end = json.dumps({"event_id": "end", "type": "sglang.input_audio.end"})

    @staticmethod
    def kind(event: dict) -> tuple[str, str] | None:
        t = event.get("type", "")
        if t == "response.output_text.delta":
            return "delta", event.get("delta", "")
        if t == "response.output_text.done":
            return "final", event.get("text", "")
        if t == "sglang.input_audio.drained":
            return "done", ""
        if t == "error":
            return "error", json.dumps(event.get("error", event))[:200]
        return None

    final_ends = False  # sglang.input_audio.drained follows

    @staticmethod
    async def close(ws, row: dict) -> None:
        await ws.send_str(json.dumps({"event_id": "close", "type": "session.close"}))
        try:
            while True:
                msg = await ws.receive(timeout=10)
                if msg.type != aiohttp.WSMsgType.TEXT or json.loads(msg.data).get("type") == "session.closed":
                    return
        except asyncio.TimeoutError:
            row["violations"].append("no session.closed within 10 s of session.close")


STREAM_PROTOCOLS = {"openai": _OpenAIStream, "sglang": _SGLangStream}


REALTIME_PROTOCOLS = {"openai": realtime_session, "sglang": sglang_session}


class Client:
    def __init__(self, base_url: str, model: str, language: str, timeout_s: float, stream: bool = False,
                 realtime_protocol: str = "openai", late_s: float = LATE_S, progress: bool = False):
        self.realtime_session = functools.partial(REALTIME_PROTOCOLS[realtime_protocol], late_s=late_s)
        self.stream_protocol, self.late_s, self.timeout_s = STREAM_PROTOCOLS[realtime_protocol], late_s, timeout_s
        base = base_url.rstrip("/")
        self.url = base + "/v1/audio/transcriptions"
        self.ws_url = base.replace("http", "ws", 1) + "/v1/realtime?model=" + model
        # continuous streams ask the server to say how far it is with each of them: vwedjat
        # answers with events of its own, another server does not know the parameter
        self.stream_url = self.ws_url + ("&progress=true" if progress and realtime_protocol == "openai" else "")
        self.model, self.language, self.stream = model, language, stream
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        # the last level's measured time, warm-up left out (perf_counter): what the server
        # counters, the GPU and the client's CPU are read over
        self.window: tuple[float, float] | None = None
        # realtime_continuous: the event loop's lag, (times relative to the level's start, lags)
        self.loop_lag: tuple[array, array] | None = None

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

    async def realtime_continuous(self, streams: list[Stream], duration_s: float, warmup_s: float, chunk_ms: float,
                                  pace: float, seed: int = 0, handshake_s: float = 30.0, final_s: float = 60.0,
                                  send_s: float = 30.0, session_s: float | None = None) -> list[dict]:
        """A live speaker per stream: every stream's WebSocket opens first (within handshake_s
        each), and only once all of them are ready does the level start. Then each stream
        sends its audio at `pace` on a fixed schedule, without waiting for text, the
        streams' starts spread evenly over the warm-up at random within their slot (so that
        their packets do not line up), and commits at its end. The measured time is
        [warmup_s, duration_s] from the start; streams last duration_s of audio or a little
        more, so all of them send throughout it. A stream fails when its socket takes no
        packet for send_s, when no final text comes within final_s of its commit, or after
        session_s in all (default: the client's timeout). Times relative to the start; a
        level whose streams did not all open is not run (its rows say why)."""
        proto, n = self.stream_protocol, len(streams)
        rows = [dict(id=x.id, seconds=x.seconds, ok=False, rejected=False, violations=[], stream=i, pace=pace,
                     workload="continuous") for i, x in enumerate(streams)]
        rng = random.Random(f"{seed}-{n}-continuous")
        slots = rng.sample(range(n), n)
        # spread over the warm-up; without one, within a packet (none at pace 0: as fast as it goes)
        offsets = [(slots[i] + rng.random()) / n * warmup_s if warmup_s > 0
                   else rng.random() * chunk_ms / 1e3 / pace if pace > 0 else 0.0 for i in range(n)]

        async def open_one(s, r, x):
            r["t_send"] = time.perf_counter()
            try:
                ws = await asyncio.wait_for(_ws_connect(s, self.stream_url, r), handshake_s)
            except asyncio.TimeoutError:
                r["error"] = f"no WebSocket within the {handshake_s:g} s handshake timeout"
                return None
            except (aiohttp.ClientError, OSError) as e:
                _failed(r, e)
                return None
            r["t_open"] = time.perf_counter()
            try:
                await asyncio.wait_for(proto.open(ws, x.rate), max(0.0, handshake_s - (r["t_open"] - r["t_send"])))
            except asyncio.TimeoutError:
                r["error"] = f"the session not ready within the {handshake_s:g} s handshake timeout"
            except (aiohttp.ClientError, OSError, ValueError) as e:
                _failed(r, e)
            if "error" in r:
                await ws.close()
                r["t_close"] = time.perf_counter()
                return None
            r["t_ready"] = time.perf_counter()
            return ws

        async def receive(ws, r, partials, progress, got):
            deltas = []
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                event = json.loads(msg.data)
                now = time.perf_counter()
                if event.get("type") in proto.progress and (done_s := _audio_end_s(event)) is not None:
                    progress[0].append(now)
                    progress[1].append(done_s)
                k = proto.kind(event)
                if k is None:
                    continue
                what, text = k
                if what == "delta":
                    deltas.append(text)
                    if text.strip():
                        partials.append(now)
                elif what == "final":
                    got.update(text=text, t_final=now, deltas_match="".join(deltas) == text)
                    if proto.final_ends:
                        return
                elif what == "done":
                    return
                else:
                    r["violations"].append(f"error event: {text}")

        async def run(s, i, ws):
            # flat arrays: a server reports three times a second on every stream, and a list of
            # tuples per report would be a million objects for the garbage collector to walk
            r, st, partials, progress, got = rows[i], {}, array("d"), (array("d"), array("d")), {}
            receiver = asyncio.create_task(receive(ws, r, partials, progress, got))
            try:
                await _stream_audio(ws, streams[i].chunks(packet_bytes(streams[i].rate, chunk_ms)), streams[i].rate,
                                    pace, proto.append, proto.end, st, self.late_s, start + offsets[i], send_s)
                try:
                    await asyncio.wait_for(asyncio.shield(receiver), final_s)
                except asyncio.TimeoutError:
                    raise ValueError(f"no final text within {final_s:g} s of the commit") from None
                if "text" not in got:
                    raise ValueError("the session ended without a final text"
                                     + (f" ({r['violations'][-1]})" if r["violations"] else ""))
                _check_final(got["t_final"], st)
                await proto.close(ws, r)
                r.update(ok=True, text=got["text"], deltas_match=got["deltas_match"], t_final=got["t_final"],
                         latency_s=got["t_final"] - st["t_end"],
                         first_text_s=(partials[0] if partials else got["t_final"]) - st["audio0"])
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
                _failed(r, e)
            finally:
                if not receiver.done():
                    receiver.cancel()
                await ws.close()
                r["t_close"] = time.perf_counter()
                if "audio0" in st:
                    r.update(t_audio=st["audio0"], packets=st["packets"], late_packets=st["late_packets"],
                             blocked_packets=st["blocked_packets"], **{k: st[k] for k in PACKET_ARRAYS})
                    if "t_end" in st:
                        r["t_commit"] = st["t_end"]
                r["_partials"], r["_progress"] = partials, list(zip(*progress))

        async def guarded(s, i, ws):
            try:
                await asyncio.wait_for(run(s, i, ws), session_s or self.timeout_s)
            except asyncio.TimeoutError:
                rows[i].update(ok=False, error=f"the session took over the {session_s or self.timeout_s:g} s timeout")

        async def probe(stop, times, lags):
            while not stop.is_set():
                t = time.perf_counter()
                await asyncio.sleep(0.01)
                times.append(t)
                lags.append(time.perf_counter() - t - 0.01)

        async with self.session() as s:
            sockets = await asyncio.gather(*(open_one(s, r, x) for r, x in zip(rows, streams)))
            start = time.perf_counter()
            if any(ws is None for ws in sockets):
                for r, ws in zip(rows, sockets):
                    if ws is not None:
                        await ws.close()
                        r.update(t_close=time.perf_counter(), error="not run: not every stream opened", not_run=True)
                    r["setup_failed"] = True
            else:
                stop, times, lags = asyncio.Event(), array("d"), array("d")
                prober = asyncio.create_task(probe(stop, times, lags))
                # A full pass of the cyclic garbage collector stops the loop that sends every
                # stream's audio for tens of ms, more as the level's objects add up: none
                # during the level (reference counting still frees what is not a cycle).
                collecting = gc.isenabled()
                gc.collect()
                gc.disable()
                try:
                    await asyncio.gather(*(guarded(s, i, ws) for i, ws in enumerate(sockets)))
                finally:
                    if collecting:
                        gc.enable()
                stop.set()
                await prober
                self.loop_lag = (array("d", (t - start for t in times)), lags)
        for r in rows:  # relative to the start
            for k in ("t_send", "t_open", "t_ready", "t_audio", "t_commit", "t_final", "t_close"):
                if k in r:
                    r[k] -= start
            if "t_ready" in r:
                r["handshake_s"] = r["t_ready"] - r["t_send"]
            if "_sent" in r:
                r["_sent"] = array("d", (t - start for t in r["_sent"]))
            if "_partials" in r:
                r["_partials"] = array("d", (t - start for t in r["_partials"]))
                r["_progress"] = [(t - start, x) for t, x in r["_progress"]]
            r["t_done"] = r.get("t_close", 0.0)
        self.window = (start + warmup_s, start + duration_s)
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
                      seed: int, speech_ratio: float = 1.0) -> list[dict]:
        """n users, each speaking an utterance, then silent, then the next one, as a VAD in
        front of an offline model hears them: a request goes out the moment an utterance
        ends, with the utterance's audio only. Silences are exponential with the mean that
        makes speech speech_ratio of each user's time (1: no silence); each user starts at a
        random point of its first utterance and silence. The whole schedule is fixed before
        the first request: a user never waits for a reply, so when the server is slow the
        requests pile up and their wait counts in the delay (end of utterance -> reply).
        Utterances due in the first warmup_s are not counted."""
        pick = lambda u, k: samples[(u + k * n) % len(samples)]  # noqa: E731 - users that speak together say different things
        mean_s = sum(x.seconds for x in samples) / len(samples)
        silence = mean_s * (1 - speech_ratio) / speech_ratio
        rows: list[dict] = []
        async with self.session() as s:
            t0 = time.perf_counter()
            start = t0 + 1.0
            end = start + duration_s
            schedule = []
            for u in range(n):
                rng = random.Random(f"{seed}-{n}-{u}")
                gap = lambda: rng.expovariate(1 / silence) if silence > 0 else 0.0  # noqa: E731
                g0 = gap()
                at, k = start - rng.random() * (pick(u, 0).seconds + g0), 0  # speech of utterance k starts here
                while True:
                    utt = pick(u, k)
                    due = at + utt.seconds
                    if due > end:
                        break
                    if due >= start:
                        schedule.append((due, u, k, utt))
                    at, k = due + (g0 if k == 0 else gap()), k + 1

            async def one(due, u, k, utt):
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
                r = await self.one(s, utt, t0)
                r.update(user=u, k=k, t_due=due - t0, warm=due < start + warmup_s)
                if r["ok"]:
                    r["delay_s"] = r["t_done"] - r["t_due"]
                rows.append(r)

            await asyncio.gather(*(one(*x) for x in schedule))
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
