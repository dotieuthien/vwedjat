# SPDX-License-Identifier: Apache-2.0
"""Native SGLang-Omni audio sessions and WAV chat completions."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from time import perf_counter as now

import aiohttp
import numpy as np

from benchmarks.load import _packets, _SGLangStream, _stream_audio

from . import reference
from .audio import recording, wav64, wav_info
from .metrics import playback, stats, violations


class Rejected(Exception):
    pass


REQUEST_ERRORS = (
    Rejected,
    aiohttp.ClientError,
    OSError,
    asyncio.TimeoutError,
    RuntimeError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)


def failure(exc):
    if isinstance(exc, Rejected) or getattr(exc, "status", None) in (429, 503):
        kind = "rejected"
    elif isinstance(exc, asyncio.TimeoutError):
        kind = "timeout"
    elif isinstance(exc, (ConnectionError, aiohttp.ClientConnectionError)):
        kind = "disconnect"
    elif isinstance(exc, aiohttp.ClientResponseError):
        kind = "http"
    else:
        kind = "protocol"
    return {"ok": False, "failure": kind, "error": str(exc)[:240] or kind}


async def receive(ws):
    msg = await ws.receive()
    if msg.type != aiohttp.WSMsgType.TEXT:
        raise ConnectionError(f"socket closed or non-text message ({msg.type}, {ws.close_code})")
    event = msg.json()
    if event["type"] == "error":
        if event["error"].get("code") == "admission_rejected":
            raise Rejected("admission_rejected")
        raise ValueError(event["error"])
    return event


async def connect(session, a, row):
    begin = now()
    ws = await session.ws_connect(a.base_url + "/v1/realtime", params={"model": a.model})
    try:
        if (await receive(ws))["type"] != "session.created":
            raise ValueError("expected session.created")
        await ws.send_json(
            {"type": "session.update", "event_id": "configure", "session": {"output_modalities": ["audio"]}}
        )
        if (await receive(ws))["type"] != "session.updated":
            raise ValueError("expected session.updated")
        row["handshake_s"] = now() - begin
        return ws
    except BaseException:
        await ws.close()
        raise


async def listen(ws, start, row, trace, total):
    seq = units = 0
    previous = -1
    timing = trace["timing"] = []
    ended = False
    accepted = 0.0
    while True:
        event = await receive(ws)
        at = now() - start
        kind = event["type"]
        samples = zeros = None
        media = event.get("sglang", {}).get("media_time")
        reply = event.get("response_id") or event.get("response", {}).get("id")
        if kind == "sglang.input_audio.accepted":
            if event["seq"] != seq or ended or event["accepted_end_ms"] <= accepted:
                raise ValueError("invalid accepted receipt")
            accepted = event["accepted_end_ms"]
            seq += 1
        elif kind == "sglang.input_audio.ended":
            if ended or not math.isclose(event["accepted_end_ms"], total, abs_tol=0.01):
                raise ValueError("unexpected input end")
            ended = True
        elif kind == "sglang.input_audio.drained":
            if (
                not ended
                or event["discarded_ms"]
                or not all(
                    math.isclose(v, total, abs_tol=0.01)
                    for v in (accepted, event["consumed_ms"], event["accepted_end_ms"])
                )
            ):
                raise ValueError("incomplete input drain")
            row.update(
                accepted_s=accepted / 1000,
                consumed_s=event["consumed_ms"] / 1000,
                completed_units=units,
                accepted_packets=seq,
                drain_s=at - total / 1000,
            )
        elif kind == "sglang.unit.done":
            prefix, _, number = event["unit_id"].partition("_")
            if prefix != "unit" or not number.isdigit() or int(number) <= previous:
                raise ValueError("out-of-order unit receipt")
            previous = int(number)
            units += 1
            trace["units"].append((previous, at, event.get("sglang", {}).get("mock_processing_ms")))
        elif kind == "response.output_audio.delta":
            pcm = base64.b64decode(event["delta"], validate=True)
            if not pcm or len(pcm) % 2:
                raise ValueError("invalid PCM16 delta")
            samples = len(pcm) // 2
            # Keep timing and silence length only, never the PCM payload.
            zeros = (len(pcm) - len(pcm.lstrip(b"\x00"))) // 2
            trace["audio"].append((at, samples))
        elif kind == "response.done" and event["response"]["status"] != "completed":
            raise ValueError("incomplete response")
        elif kind == "session.closed":
            raise ConnectionError("closed before drain")
        if kind in ("sglang.unit.done", "response.created", "response.output_audio.delta"):
            timing.append((kind, at, media, reply, samples, zeros))
        if "events" in trace:
            trace["events"].append(
                {
                    "t_s": at,
                    "type": kind,
                    "seq": event.get("seq"),
                    "unit_id": event.get("unit_id"),
                    "samples": samples,
                    "media_time": media,
                    "response_id": reply,
                    "leading_zero_samples": zeros,
                    "accepted_end_ms": event.get("accepted_end_ms"),
                    "consumed_ms": event.get("consumed_ms"),
                }
            )
        if kind == "sglang.input_audio.drained":
            return


async def call(ws, a, p, start, audio, row):
    state = {}
    trace = row["_trace"] = {"audio": [], "units": [], "state": state}
    if a.record_events:
        trace["events"] = []
    packets = _packets(audio, p.input_rate, a.chunk_ms)
    send = asyncio.create_task(
        _stream_audio(
            ws,
            packets,
            p.input_rate,
            1.0,
            _SGLangStream.append,
            _SGLangStream.end,
            state,
            a.late_ms / 1000,
            start,
            a.send_timeout,
        )
    )
    recv = asyncio.create_task(listen(ws, start, row, trace, len(audio) * 500 / p.input_rate))
    try:
        done, _ = await asyncio.wait([send, recv], return_when=asyncio.FIRST_COMPLETED)
        if recv in done:
            recv.result()
            if "t_end" not in state:
                raise ValueError("drained before input end")
        await send
        await asyncio.wait_for(recv, a.final_timeout)
        if row["accepted_packets"] != state["packets"] or not trace["audio"]:
            raise ValueError("missing input receipts or audio output")
        await ws.send_json({"type": "session.close", "event_id": "close"})
        closed = await asyncio.wait_for(receive(ws), a.final_timeout)
        if closed["type"] != "session.closed":
            raise ValueError("expected session.closed")
        row["ok"] = True
    finally:
        for task in (send, recv):
            task.cancel()
        await asyncio.gather(send, recv, return_exceptions=True)


def measure(row, a, p, lo, hi):
    trace = row.pop("_trace")
    st = trace["state"]
    if "_sent" not in st:
        return
    if row["ok"]:
        try:
            row["reference"] = reference.score(
                trace["timing"], st, p, row["planned_units"], a.playback_reserve_ms / 1000
            )
        except (ValueError, KeyError, IndexError, TypeError) as e:
            row.update(reference=None, reference_error=str(e))
    times = np.asarray(st["_sent"]) - st["audio0"]
    sent = np.asarray(st["_audio"])
    mask = (times >= lo) & (times <= hi)
    lags = np.asarray(st["_client_lags"])[mask]
    blocked = np.asarray(st["_server_lags"])[mask]
    threshold = a.late_ms / 1000
    row.update(
        input_s=float(sent[mask].sum()),
        packets=int(mask.sum()),
        late=int((lags > threshold).sum()),
        blocked=int((blocked > threshold).sum()),
        client_lag=stats(lags),
        socket_lag=stats(blocked),
    )
    if a.record_events:
        events = trace["events"]
        events.extend(
            {"type": "input_audio_buffer.append", "seq": i, "t_s": t, "samples": round(s * p.input_rate)}
            for i, (t, s) in enumerate(zip(times, sent))
        )
        row["_events"] = sorted(events, key=lambda e: e["t_s"])
    row.update(playback(trace["audio"], p, a.playback_ms / 1000, lo, hi, a.trend_windows))
    row["issues"] = violations(row, a)
    if row["input_s"] + a.chunk_ms / 1000 < a.min_fulfillment * (hi - lo):
        row["issues"].append("input deficit")
    # A unit receipt can precede audio. Its RTT is never a server processing measurement.
    endpoints = sent.cumsum()
    ack, processing = [], []
    for i, t, ms in trace["units"]:
        ready = (i + 1) * p.frame
        if not lo < ready <= hi + 1e-8:
            continue
        k = np.searchsorted(endpoints, ready - 1e-8)
        if k < len(times):
            ack.append(t - times[k])
        if ms is not None:
            processing.append(ms / 1000)
    row["unit_receipt_lag"] = stats(ack)
    row["_processing"] = processing
    row["_expected"] = math.floor(hi / p.frame + 1e-8) - math.floor(lo / p.frame + 1e-8)


async def realtime(session, a, p, pcm, n):
    ramp = a.stagger if n > 1 else 0
    offsets = np.linspace(0, ramp, n)
    span = ramp + a.warmup + a.duration
    inputs = [recording(pcm, p.input_rate, span - offset, a.seed, i) for i, offset in enumerate(offsets)]
    rows = [{"index": i, "ok": False, "offset_s": offset} for i, offset in enumerate(offsets)]
    unit_bytes = 2 * round(p.input_rate * p.frame)
    for row, audio in zip(rows, inputs):
        row["planned_units"] = (len(audio) + unit_bytes - 1) // unit_bytes
    sockets = [None] * n

    async def admit(i):
        try:
            sockets[i] = await asyncio.wait_for(connect(session, a, rows[i]), a.handshake_timeout)
        except REQUEST_ERRORS as e:
            rows[i].update(failure(e))

    async def stream(i):
        try:
            await call(sockets[i], a, p, origin + offsets[i], inputs[i], rows[i])
        except REQUEST_ERRORS as e:
            rows[i].update(failure(e))

    loop_lag = []

    async def monitor():
        while now() < end:
            due = now() + 0.01
            await asyncio.sleep(0.01)
            if begin <= due <= end:
                loop_lag.append(max(0.0, now() - due))

    try:
        await asyncio.gather(*(admit(i) for i in range(n)))
        origin = now()
        begin, end = origin + ramp + a.warmup, origin + span
        if any(ws is None for ws in sockets):
            for r in rows:
                r.setdefault("failure", "aborted")
            return rows, origin, origin, []
        watcher = asyncio.create_task(monitor())
        try:
            await asyncio.gather(*(stream(i) for i in range(n)))
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    finally:
        await asyncio.gather(*(ws.close() for ws in sockets if ws is not None), return_exceptions=True)
    for row, offset in zip(rows, offsets):
        measure(row, a, p, span - offset - a.duration, span - offset)
    return rows, begin, end, loop_lag


async def offline(session, a, p, pcm, n, length, warmup):
    payloads = []
    for i in range(n):
        wav = wav64(recording(pcm, p.input_rate, length, a.seed, i), p.input_rate)
        payloads.append(
            json.dumps(
                {
                    "model": a.model,
                    "messages": [{"role": "user", "content": ""}],
                    "audios": ["data:audio/wav;base64," + wav],
                    "modalities": ["text", "audio"],
                }
            ).encode()
        )

    async def request(i):
        start = now()
        row = {"index": i, "ok": False, "ttfa_s": None, "input_s": length}
        try:
            async with session.post(
                a.base_url + "/v1/chat/completions",
                data=payloads[i % n],
                headers={"Content-Type": "application/json"},
            ) as response:
                row["synthetic"] = response.headers.get("X-Synthetic") == "1"
                response.raise_for_status()
                body = await response.json()
                row["synthetic"] |= body.get("synthetic") is True
                audio = body["choices"][0]["message"]["audio"]["data"]
                count, rate = wav_info(audio)
                if rate != p.output_rate:
                    raise ValueError(f"expected {p.output_rate} Hz, received {rate}")
                expected = length - p.offline_offset_ms / 1000
                if abs(count / rate - expected) > p.frame + 1 / rate:
                    raise ValueError(f"expected about {expected:g}s, received {count / rate:g}s")
                row.update(ok=True, output_s=count / rate)
        except REQUEST_ERRORS as e:
            row.update(failure(e))
        row["latency_s"] = now() - start
        row["rtf"] = row["latency_s"] / length
        return row

    if warmup:
        await asyncio.gather(*(request(i) for i in range(n)))
    begin = now()
    if a.mode == "burst":
        rows = await asyncio.gather(*(request(i) for i in range(n)))
    else:

        async def worker(i):
            result = []
            while not result or now() - begin < a.duration:
                r = await request(i + len(result) * n)
                result.append(r)
                if not r["ok"]:
                    break
            return result

        groups = await asyncio.gather(*(worker(i) for i in range(n)))
        rows = [r for group in groups for r in group]
    return rows, begin, now(), []
