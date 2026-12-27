#!/usr/bin/env python3
"""Phase-1 lab: web-phone-shaped measurement of the LOCAL voice connector.

Runs the real bridge app (uvicorn, real websocket) with the local connector
injected, and plays the callee from a script: greeting, N question turns, one
deliberate barge-in. Media is paced in real time (20 ms frames), because the
latency gates are wall-clock gates.

What is REAL here: the bridge, the session state machine, the connector, the
mu-law codec, resampling, VAD endpointing, event synthesis, framing, and all
hop timestamps. What is SIMULATED: the engines' response content and any
engine delay passed via --sim-* flags (the real ASR/resident/TTS bind to the
core at deployment; their delays are parameters here, printed in the output,
never hidden). Run it again unchanged once the real engines are bound and the
same script measures the real stack.

Usage (fork venv):
    .venv/bin/python lab/run_lab.py --reps 6 --out lab-results.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from bridge_support import FakeTwilio, sign  # noqa: E402
from conftest import FakeCtx, approve, prepare  # noqa: E402
from twilio.request_validator import RequestValidator  # noqa: E402
from urllib.parse import urlencode  # noqa: E402
import websockets  # noqa: E402

from hermes_phone import tools  # noqa: E402
from hermes_phone.bridge import create_app  # noqa: E402
from hermes_phone.bridge.local_engines import (EnergyVad, ScriptedAsr,  # noqa: E402
                                               ScriptedResident, ScriptedTts)
from hermes_phone.bridge.local_realtime import EngineBundle, make_local_connect  # noqa: E402
from hermes_phone.bridge.settings import BridgeSettings  # noqa: E402
from hermes_phone.store import Store  # noqa: E402

LOUD = None  # built in main (needs audioconv)
QUIET = None


def frame(payload_b64: str, ts: int) -> str:
    return json.dumps({"event": "media", "streamSid": "MZ1",
                       "media": {"track": "inbound", "chunk": str(ts // 20),
                                 "timestamp": str(ts), "payload": payload_b64}})


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


async def run_lab(args) -> dict:
    import base64

    from hermes_phone.bridge.audioconv import encode_mulaw
    from array import array

    loud_pcm = array("h", (int(12000 * math.sin(2 * math.pi * 440 * i / 8000))
                           for i in range(160)))
    loud = base64.b64encode(encode_mulaw(loud_pcm)).decode()
    quiet = base64.b64encode(b"\xff" * 160).decode()

    port = args.port
    base = f"http://127.0.0.1:{port}"
    if args.workdir:
        tmp = Path(args.workdir)
        tmp.mkdir(parents=True, exist_ok=True)
    else:
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="hermes-phone-lab-"))
    store = Store(path=tmp / "lab.db")
    ctx = FakeCtx(config={"user_name": "Winch"})
    tools.configure(ctx=ctx, store=store, dialer=tools.NullDialer(),
                    environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})

    questions = ["Can I book a table for four on Friday at eight?"] * args.reps
    asr = ScriptedAsr(finals=["Bella Napoli, how can I help?"] + questions
                      + ["Do you have anything earlier?", "Six thirty works."],
                      final_delay_s=args.sim_asr_final_ms / 1000.0)
    resident = ScriptedResident(
        script=[["I would like to book a table for four on Friday."]]
        + [["Friday at eight works perfectly for us."] for _ in range(args.reps)]
        + [["Let me tell you about all of our availability this week in detail. "
            "We have many open tables on several different days and times. "
            "There is also a private room if you prefer that option."],
           ["Six thirty works too, thank you so much."]],
        chunk_delay_s=0.01)
    tts = ScriptedTts(first_chunk_delay_s=args.sim_tts_first_ms / 1000.0,
                      chunk_delay_s=0.03, chunks_per_sentence=8)
    bundle = EngineBundle(vad=EnergyVad(), asr=asr, tts=tts, resident=resident)
    seen: dict = {}
    base_connect = make_local_connect(lambda settings: bundle)

    async def connect_rec(settings, call_id):
        conn = await base_connect(settings, call_id)
        seen["conn"] = conn
        return conn

    settings = BridgeSettings(
        public_base_url=base, twilio_auth_token="lab-auth", twilio_account_sid="AClab",
        twilio_from_number="+15555550100", engine="local",
        local_core_url="http://127.0.0.1:9/unused-in-lab",
        tick_s=0.02, token_ttl_s=120.0, start_timeout_s=10.0,
        environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})
    app = create_app(settings, store=store, realtime_connect=connect_rec,
                     twilio_client=FakeTwilio(), clock=time.time)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=asyncio.run, args=(server.serve(),), daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    cid = prepare({})["call_id"]
    approve(None, cid)
    res = json.loads(tools.phone_call({"call_id": cid}))
    assert res.get("state") == "dialing", res
    params = {"CallSid": "CA" + "1" * 32}
    sig = RequestValidator("lab-auth").compute_signature(f"{base}/twiml/{cid}", params)
    r = httpx.post(f"{base}/twiml/{cid}", content=urlencode(params),
                   headers={"Content-Type": "application/x-www-form-urlencoded",
                            "X-Twilio-Signature": sig}, trust_env=False)
    assert r.status_code == 200, r.text
    token = re.search(r'name="token" value="([^"]+)"', r.text).group(1)

    received: list[tuple[float, dict]] = []
    client_turns: list[dict] = []  # wall-clock cross-check, client side

    async with websockets.connect(f"ws://127.0.0.1:{port}/media/{cid}") as ws:
        async def reader():
            try:
                async for raw in ws:
                    received.append((time.perf_counter(), json.loads(raw)))
            except websockets.ConnectionClosed:
                pass

        reader_task = asyncio.create_task(reader())
        await ws.send(json.dumps({"event": "connected", "protocol": "Call",
                                  "version": "1.0.0"}))
        await ws.send(json.dumps({
            "event": "start", "sequenceNumber": "1", "streamSid": "MZ1",
            "start": {"accountSid": "AClab", "streamSid": "MZ1",
                      "callSid": "CA" + "1" * 32, "tracks": ["inbound"],
                      "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000,
                                      "channels": 1},
                      "customParameters": {"token": token}}}))
        ts = 0

        async def burst(payload: str, frames: int):
            nonlocal ts
            for _ in range(frames):
                ts += 20
                await ws.send(frame(payload, ts))
                await asyncio.sleep(0.02)  # real-time pacing

        def media_count() -> int:
            return sum(1 for _, m in received if m.get("event") == "media")

        async def wait_response_end(prev_media: int, timeout: float = 20.0) -> None:
            """Wait until agent media has flowed and then been quiet for 0.4 s."""
            deadline = time.perf_counter() + timeout
            last_seen = time.perf_counter()
            last_n = prev_media
            flowed = False
            while time.perf_counter() < deadline:
                n = media_count()
                if n > last_n:
                    last_n = n
                    flowed = True
                    last_seen = time.perf_counter()
                if flowed and time.perf_counter() - last_seen > 0.4:
                    return
                await asyncio.sleep(0.02)
            raise TimeoutError(
                "agent response did not finish; received kinds="
                + str({k: sum(1 for _, m in received if m.get("event") == k)
                       for k in {m.get("event") for _, m in received}})
                + f" flowed={flowed} transcript={store.transcript(cid)}"
                + f" call={store.get_call(cid)['state']}")

        # 1) greeting -> forced opening
        n0 = media_count()
        await burst(loud, 20)   # 0.4 s of speech
        await burst(quiet, 35)  # endpoint
        await wait_response_end(n0)
        # 2) question turns
        for _ in range(args.reps):
            n0 = media_count()
            await burst(loud, 25)   # 0.5 s question
            t_last_speech = time.perf_counter()
            await burst(quiet, 35)  # endpoint
            client_turns.append({"t_last_speech_frame": t_last_speech, "n0": n0})
            await wait_response_end(n0)
        # client-side end-to-end: last speech frame sent -> first agent media after it
        for turn in client_turns:
            later = [t for t, m in received
                     if m.get("event") == "media" and t > turn["t_last_speech_frame"]]
            turn["e2e_ms"] = round((later[0] - turn["t_last_speech_frame"]) * 1000, 1) \
                if later else None
        # 3) barge-in: ask, then talk over the (long) answer
        n0 = media_count()
        await burst(loud, 25)
        await burst(quiet, 35)
        deadline = time.perf_counter() + 15
        while media_count() == n0 and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.15)  # let the answer get going, then cut in
        await burst(loud, 15)      # 0.3 s of interruption
        await burst(quiet, 35)
        # The interrupted answer leaves no transcript line; the follow-up
        # utterance ("Six thirty works.") gets the final reply - wait for it.
        deadline = time.perf_counter() + 20
        lines_now: list = []
        while time.perf_counter() < deadline:
            lines_now = store.transcript(cid)
            if lines_now and lines_now[-1]["role"] == "agent" \
                    and "Six thirty works too" in lines_now[-1]["text"]:
                break
            await asyncio.sleep(0.05)
        else:
            raise TimeoutError(f"post-barge reply missing; transcript={lines_now}")
        await ws.send(json.dumps({"event": "stop", "streamSid": "MZ1"}))
        await asyncio.sleep(0.5)
        reader_task.cancel()

    server.should_exit = True
    conn = seen["conn"]
    auto = [m for m in conn.turn_marks
            if {"t_speech_end", "t_vad_end", "t_asr_final", "t_first_token",
                "t_first_pcm", "t_first_delta"} <= set(m)]
    partial_marks = [sorted(m) for m in conn.turn_marks if m not in auto]
    hops = {
        "endpointing (speech_end->vad_end)": [
            (m["t_vad_end"] - m["t_speech_end"]) * 1000 for m in auto],
        "asr_final (vad_end->asr_final)": [
            (m["t_asr_final"] - m["t_vad_end"]) * 1000 for m in auto],
        "resident_ttft (asr_final->first_token)": [
            (m["t_first_token"] - m["t_asr_final"]) * 1000 for m in auto],
        "tts_first_pcm (first_token->first_pcm)": [
            (m["t_first_pcm"] - m["t_first_token"]) * 1000 for m in auto],
        "synth_to_delta (first_pcm->first_delta)": [
            (m["t_first_delta"] - m["t_first_pcm"]) * 1000 for m in auto],
        "TOTAL (speech_end->first_delta)": [
            (m["t_first_delta"] - m["t_speech_end"]) * 1000 for m in auto],
        "TOTAL_stream_est (diagnostic only)": [
            (m["t_first_delta"] - m["t_speech_end_stream"]) * 1000 for m in auto],
    }
    barge = [(stop - det) * 1000 for det, stop in conn.barge_marks]
    summary = {
        "reps_measured": len(auto),
        "partial_marks_seen": partial_marks,
        "simulated_engine_delays_ms": {"asr_final": args.sim_asr_final_ms,
                                       "tts_first_chunk": args.sim_tts_first_ms,
                                       "resident_per_chunk": 10,
                                       "tts_per_chunk": 30},
        "hops_ms": {name: {"p50": round(pct(v, 0.50), 1), "p95": round(pct(v, 0.95), 1),
                           "n": len(v)} for name, v in hops.items()},
        "barge_in_ms": {"values": [round(v, 1) for v in barge],
                        "gate_150ms": all(v <= 150 for v in barge) and bool(barge)},
        "gate_total_p95_1500ms": pct(hops["TOTAL (speech_end->first_delta)"], 0.95) <= 1500,
        "gate_total_p95_hard_2000ms": pct(hops["TOTAL (speech_end->first_delta)"],
                                          0.95) <= 2000,
        "call_state": store.get_call(cid)["state"],
        "client_e2e_ms": [t["e2e_ms"] for t in client_turns],
        "vad_stream_ms_fed": round(bundle.asr.fed_samples / 16.0, 1),
        "transcript": store.transcript(cid),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--workdir", default="",
                    help="default: a fresh temp dir per run (a reused store trips "
                         "the plugin's same-number cooldown, by design)")
    ap.add_argument("--sim-asr-final-ms", type=float, default=0.0)
    ap.add_argument("--sim-tts-first-ms", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    summary = asyncio.run(run_lab(args))
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
