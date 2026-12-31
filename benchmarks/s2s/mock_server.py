# SPDX-License-Identifier: Apache-2.0
"""Synthetic SGLang-Omni audio server. No checkpoint or GPU."""

from __future__ import annotations

import argparse
import asyncio
import base64
import random
from time import perf_counter

from aiohttp import web

from .audio import Profile, wav64, wav_info


def create_app(
    profile=None,
    *,
    max_sessions=32,
    processing_ms=5,
    jitter_ms=0,
    startup_ms=0,
    stall_ms=0,
    fault_unit=5,
    disconnect=False,
    slow_first=False,
    group=1,
    seed=0,
):
    p = profile or Profile()
    if min(group, max_sessions) < 1 or min(processing_ms, jitter_ms, startup_ms, stall_ms, fault_unit) < 0:
        raise ValueError("group and max_sessions must be positive, delays and unit index nonnegative")
    app = web.Application(client_max_size=64 * 1024**2)
    active = serial = 0
    frame_bytes = round(p.frame * p.output_rate) * 2

    @web.middleware
    async def admit(request, handler):
        nonlocal active
        if request.method == "GET" and request.path != "/v1/realtime":
            return await handler(request)
        if active >= max_sessions:
            raise web.HTTPServiceUnavailable(text="max_sessions", headers={"X-Synthetic": "1"})
        active += 1
        try:
            return await handler(request)
        finally:
            active -= 1

    app.middlewares.append(admit)

    async def capabilities(request):
        return web.json_response(
            {
                "model": "mock",
                "synthetic": True,
                "native_full_duplex": True,
                "native_unit_ms": p.frame_ms,
                "output_modalities": ["audio"],
                "input_audio_format": {"type": "audio/pcm", "rate": p.input_rate},
                "output_audio_format": {"type": "audio/pcm", "rate": p.output_rate},
            }
        )

    async def offline(request):
        body = await request.json()
        uri = body["audios"][0]
        if not uri.startswith("data:audio/wav;base64,") or "audio" not in body["modalities"]:
            raise web.HTTPBadRequest()
        frames, rate = wav_info(uri.split(",", 1)[1])
        if rate != p.input_rate:
            raise web.HTTPBadRequest(text="input rate")
        seconds = frames / rate - p.offline_offset_ms / 1000
        if seconds <= 0:
            raise web.HTTPBadRequest(text="recording too short")
        await asyncio.sleep(processing_ms * seconds / p.frame / 1000)
        audio = wav64(bytes(round(seconds * p.output_rate) * 2), p.output_rate)
        return web.json_response(
            {
                "synthetic": True,
                "choices": [
                    {"message": {"role": "assistant", "audio": {"id": "mock", "data": audio, "transcript": ""}}}
                ],
            }
        )

    async def realtime(request):
        nonlocal serial
        serial += 1
        rng = random.Random(seed + serial)
        slow = slow_first and active == 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "session.created", "session": {}})
        update = await ws.receive_json()
        if update.get("type") != "session.update" or "audio" not in update["session"]["output_modalities"]:
            await ws.send_json({"type": "error", "error": {"code": "invalid_session"}})
            return ws
        await ws.send_json({"type": "session.updated", "session": update["session"]})
        queue = asyncio.Queue()
        samples = seq = units = 0
        size = round(p.frame * p.input_rate)

        def metadata(index):
            start = index * p.frame_ms
            return {"media_time": {"t_start_ms": start, "duration_ms": min(p.frame_ms, ms - start)}}

        async def process():
            pending = 0
            await asyncio.sleep(startup_ms / 1000)
            while True:
                item = await queue.get()
                if item is None:
                    if pending:
                        await emit(pending, units - pending)
                    await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
                    await ws.send_json(
                        {
                            "type": "sglang.input_audio.drained",
                            "accepted_end_ms": ms,
                            "consumed_ms": ms,
                            "discarded_ms": 0,
                            "padding_ms": units * p.frame_ms - ms,
                            "client_event_id": end_id,
                        }
                    )
                    return
                i, ready = item
                if disconnect and i == fault_unit:
                    await ws.close()
                    return
                delay = processing_ms + rng.uniform(-jitter_ms, jitter_ms)
                if i == fault_unit:
                    delay += stall_ms
                await asyncio.sleep(max(1.5 * p.frame_ms if slow else 0, delay) / 1000)
                if i == 0:
                    await ws.send_json(
                        {
                            "type": "response.created",
                            "response": {"id": "mock", "status": "in_progress"},
                            "sglang": metadata(i),
                        }
                    )
                # Mock-only extension exercises optional server timing without inferring it from RTT.
                await ws.send_json(
                    {
                        "type": "sglang.unit.done",
                        "unit_id": f"unit_{i}",
                        "sglang": {
                            **metadata(i),
                            "mock_processing_ms": (perf_counter() - ready) * 1000,
                        },
                    }
                )
                if i >= p.initial_units:
                    pending += 1
                    if pending == group:
                        await emit(pending, i + 1 - pending)
                        pending = 0

        async def emit(n, first):
            await ws.send_json(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "mock",
                    "sglang": metadata(first),
                    "delta": base64.b64encode(bytes(frame_bytes * n)).decode(),
                }
            )

        worker = asyncio.create_task(process())
        ended = False
        try:
            async for message in ws:
                event = message.json()
                kind = event["type"]
                if kind == "session.close":
                    await ws.send_json({"type": "session.closed"})
                    break
                if ended:
                    break
                if kind == "input_audio_buffer.append" and event["sglang"]["seq"] == seq:
                    pcm = base64.b64decode(event["audio"], validate=True)
                    if not pcm or len(pcm) % 2:
                        break
                    samples += len(pcm) // 2
                    ms = samples * 1000 / p.input_rate
                    await ws.send_json(
                        {
                            "type": "sglang.input_audio.accepted",
                            "seq": seq,
                            "accepted_end_ms": ms,
                            "client_event_id": event["event_id"],
                        }
                    )
                    seq += 1
                elif kind == "sglang.input_audio.end" and samples:
                    ended = True
                    end_id = event["event_id"]
                    await ws.send_json(
                        {
                            "type": "sglang.input_audio.ended",
                            "accepted_end_ms": ms,
                            "tail_policy": "pad",
                            "client_event_id": end_id,
                        }
                    )
                else:
                    await ws.send_json({"type": "error", "error": {"code": "invalid_event"}})
                    break
                while (units + 1) * size <= samples or (ended and units * size < samples):
                    queue.put_nowait((units, perf_counter()))
                    units += 1
                if ended:
                    queue.put_nowait(None)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        return ws

    app.router.add_get("/v1/realtime/capabilities", capabilities)
    app.router.add_get("/v1/realtime", realtime)
    app.router.add_post("/v1/chat/completions", offline)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--profile", choices=["moshi", "continuous"], default="moshi")
    for name, default in {
        "max_sessions": 32,
        "processing_ms": 5,
        "jitter_ms": 0,
        "startup_ms": 0,
        "stall_ms": 0,
        "fault_unit": 5,
        "group": 1,
        "seed": 0,
        "input_rate": 24000,
        "output_rate": 24000,
        "frame_ms": 80,
    }.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--disconnect", action="store_true")
    parser.add_argument("--slow-first", action="store_true")
    opts = vars(parser.parse_args())
    port = opts.pop("port")
    moshi = opts.pop("profile") == "moshi"
    profile = Profile(
        opts.pop("input_rate"), opts.pop("output_rate"), opts.pop("frame_ms"), int(moshi), 160 if moshi else 0
    )
    web.run_app(create_app(profile, **opts), host="127.0.0.1", port=port)
