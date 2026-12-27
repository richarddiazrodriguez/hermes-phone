#!/usr/bin/env python3
"""Phase-2 lab: the LOCAL voice connector against the REAL house engines.

Same driver shape as lab/run_lab.py (real bridge app over a real websocket,
media paced in real time, hop marks read from the connector), but NOTHING is
simulated:

- the callee's voice is synthesized by the core's own TTS (PocketTTS, cloned
  voice) from Spanish restaurant-script lines, then degraded to the closest
  narrowband approximation the lab can produce: resampled 24 kHz -> 8 kHz
  (area-averaged, so content above ~4 kHz is gone) and mu-law encoded -
  exactly the PSTN media format. What the lab CANNOT reproduce, declared:
  the carrier's codec chain (G.729/AMR transcoding where it happens), packet
  loss/jitter and network delay of a real PSTN leg, and handset acoustics.
- VAD: Silero (house-pinned model, fingerprint-verified).
- ASR: the core's hermes-stt bridge (Nemotron) on the 8 kHz-derived audio.
- Resident: the real model via Strata chat/completions, thinking disabled
  (the deployed phone configuration; with thinking on, the resident reasoned
  ~107 s before speaking - probe evidence in the phase-2 report).
- TTS: the core's hermes-hablar bridge (PocketTTS cloned voice).

The script has the shape of the real first call: RHODIZ calls a restaurant
to book; the callee answers and asks only what the agent's brief covers
(party size, time, name), so turns are answered directly. When the model
still escalates via ask_user (the plugin's designed human-in-the-loop), the
driver plays Richard: it answers the open question in the store within
~0.5 s and records the exchange; those turns are reported separately, since
their wall time includes a human loop by design, not engine latency.

Gates (LLAM-5): end-of-speech -> first audio p95 <= 1500 ms (hard ceiling
2000 ms) over directly-answered turns; barge-in <= 150 ms. A failed gate is
reported, never massaged.

Run ON THE HUB (loopback services), fork venv:
    .venv/bin/python lab/run_lab_real.py --out resultados.json
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import re
import sys
import threading
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
import websockets  # noqa: E402
from bridge_support import FakeTwilio  # noqa: E402
from conftest import FakeCtx, approve, prepare  # noqa: E402
from twilio.request_validator import RequestValidator  # noqa: E402
from urllib.parse import urlencode  # noqa: E402

from hermes_phone import tools  # noqa: E402
from hermes_phone.bridge import create_app  # noqa: E402
from hermes_phone.bridge.audioconv import Resampler, encode_mulaw  # noqa: E402
from hermes_phone.bridge.core_engines import CoreTts  # noqa: E402
from hermes_phone.bridge.local_realtime import make_local_connect  # noqa: E402
from hermes_phone.bridge.rhodiz_main import bundle_from_core  # noqa: E402
from hermes_phone.bridge.settings import BridgeSettings  # noqa: E402
from hermes_phone.store import Store  # noqa: E402

GREETING = "Hola, buenas tardes, restaurante Bella Napoli."
QUESTIONS = [
    "Sí, tenemos mesa. ¿Para cuántas personas sería?",
    "Perfecto. ¿Y a qué hora les viene bien?",
    "El viernes a las ocho está disponible. ¿A nombre de quién hago la reserva?",
    "El menú del día son dieciocho euros, con primero, segundo y postre.",
    "Aceptamos tarjeta sin problema, y también tenemos opciones sin gluten.",
    "La cocina cierra a las once. ¿Me confirma entonces la reserva?",
]
BARGE_QUESTION = ("Antes de terminar, ¿me puede resumir con detalle toda la "
                  "reserva? El día, la hora, las personas, el nombre y lo del menú.")
BARGE_INTERRUPT = "Vale, vale, está todo claro. Muchas gracias."
AUTO_ANSWER = ("Sin preferencia por mi parte: acepta lo que ofrezca el "
               "restaurante y sigue con la reserva.")


def frame(payload_b64: str, ts: int) -> str:
    return json.dumps({"event": "media", "streamSid": "MZ1",
                       "media": {"track": "inbound", "chunk": str(ts // 20),
                                 "timestamp": str(ts), "payload": payload_b64}})


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


async def synth_narrowband(tts: CoreTts, text: str) -> tuple[list[str], int]:
    """House-voice PCM 24k -> 8k narrowband -> mu-law 20 ms frames (b64)."""
    pcm24 = array("h")
    async for chunk in tts.stream(text):
        pcm24.extend(chunk)
    pcm8 = Resampler(24000, 8000).push(pcm24)
    raw = encode_mulaw(pcm8)
    frames = [base64.b64encode(raw[i:i + 160]).decode()
              for i in range(0, len(raw) - 159, 160)]
    return frames, len(pcm8)


async def run_lab(args) -> dict:
    synth_tts = CoreTts(base_url=args.core_api_url, token_file=args.token_file)
    lines = [GREETING, *QUESTIONS[:args.reps], BARGE_QUESTION, BARGE_INTERRUPT]
    clips: dict[str, list[str]] = {}
    clip_ms: dict[str, float] = {}
    for line in lines:
        frames, n8 = await synth_narrowband(synth_tts, line)
        clips[line] = frames
        clip_ms[line] = round(n8 / 8.0, 1)
    silence = base64.b64encode(b"\xff" * 160).decode()

    base = f"http://127.0.0.1:{args.port}"
    settings = BridgeSettings(
        public_base_url=base, twilio_auth_token="lab-auth",
        twilio_account_sid="AClab", twilio_from_number="+15555550100",
        engine="local", local_core_url=args.strata_url, local_model=args.model,
        local_disable_thinking=True,
        core_api_url=args.core_api_url, audio_token_file=args.token_file,
        silero_model_path=args.silero_model,
        tick_s=0.02, token_ttl_s=180.0, start_timeout_s=15.0,
        environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})
    bundle = bundle_from_core(settings)
    seen: dict = {}
    base_connect = make_local_connect(lambda s: bundle)

    async def connect_rec(s, call_id):
        conn = await base_connect(s, call_id)
        seen["conn"] = conn
        return conn

    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="hermes-phone-lab-real-"))
    store = Store(path=tmp / "lab.db")
    ctx = FakeCtx(config={"user_name": "Winch"})
    tools.configure(ctx=ctx, store=store, dialer=tools.NullDialer(),
                    environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})
    app = create_app(settings, store=store, realtime_connect=connect_rec,
                     twilio_client=FakeTwilio(), clock=time.time)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                           log_level="error"))
    thread = threading.Thread(target=asyncio.run, args=(server.serve(),), daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    cid = prepare({})["call_id"]
    approve(None, cid)
    res = json.loads(tools.phone_call({"call_id": cid}))
    assert res.get("state") == "dialing", res
    params = {"CallSid": "CA" + "2" * 32}
    sig = RequestValidator("lab-auth").compute_signature(f"{base}/twiml/{cid}", params)
    r = httpx.post(f"{base}/twiml/{cid}", content=urlencode(params),
                   headers={"Content-Type": "application/x-www-form-urlencoded",
                            "X-Twilio-Signature": sig}, trust_env=False)
    assert r.status_code == 200, r.text
    token = re.search(r'name="token" value="([^"]+)"', r.text).group(1)

    answered_questions: list[dict] = []

    async def auto_answerer():
        """Play Richard for ask_user: answer open questions fast, record them."""
        while True:
            try:
                for q in store.open_questions():
                    if q["call_id"] == cid:
                        store.resolve_question(q["id"], "answered", AUTO_ANSWER)
                        answered_questions.append(
                            {"question": q["question"], "answer": AUTO_ANSWER})
            except Exception:  # noqa: BLE001 - the driver must not die on this
                pass
            await asyncio.sleep(0.4)

    received: list[tuple[float, dict]] = []

    async with websockets.connect(f"ws://127.0.0.1:{args.port}/media/{cid}") as ws:
        async def reader():
            try:
                async for raw in ws:
                    received.append((time.perf_counter(), json.loads(raw)))
            except websockets.ConnectionClosed:
                pass

        reader_task = asyncio.create_task(reader())
        answerer_task = asyncio.create_task(auto_answerer())
        await ws.send(json.dumps({"event": "connected", "protocol": "Call",
                                  "version": "1.0.0"}))
        await ws.send(json.dumps({
            "event": "start", "sequenceNumber": "1", "streamSid": "MZ1",
            "start": {"accountSid": "AClab", "streamSid": "MZ1",
                      "callSid": "CA" + "2" * 32, "tracks": ["inbound"],
                      "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000,
                                      "channels": 1},
                      "customParameters": {"token": token}}}))
        ts = 0

        async def burst(payloads: list[str]):
            nonlocal ts
            for p in payloads:
                ts += 20
                await ws.send(frame(p, ts))
                await asyncio.sleep(0.02)

        async def quiet(frames: int = 40):
            await burst([silence] * frames)

        def media_count() -> int:
            return sum(1 for _, m in received if m.get("event") == "media")

        async def wait_response_end(prev_media: int, timeout: float = 90.0) -> None:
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
                if flowed and time.perf_counter() - last_seen > 1.5:
                    return
                await asyncio.sleep(0.02)
            raise TimeoutError(
                "agent response did not finish; transcript="
                + json.dumps(store.transcript(cid), ensure_ascii=False))

        # greeting exchange (not gated)
        n0 = media_count()
        await burst(clips[GREETING])
        await quiet()
        await wait_response_end(n0)
        # measured question turns
        for q in QUESTIONS[:args.reps]:
            n0 = media_count()
            await burst(clips[q])
            await quiet()
            await wait_response_end(n0)
            await asyncio.sleep(0.3)
        # barge-in
        n0 = media_count()
        await burst(clips[BARGE_QUESTION])
        await quiet()
        deadline = time.perf_counter() + 30
        while media_count() == n0 and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.6)  # the long answer is under way; cut in
        await burst(clips[BARGE_INTERRUPT])
        await quiet()
        await wait_response_end(media_count())
        await ws.send(json.dumps({"event": "stop", "streamSid": "MZ1"}))
        await asyncio.sleep(0.5)
        reader_task.cancel()
        answerer_task.cancel()

    server.should_exit = True
    conn = seen["conn"]
    complete = [m for m in conn.turn_marks
                if {"t_speech_end", "t_vad_end", "t_asr_final", "t_first_token",
                    "t_first_pcm", "t_first_delta"} <= set(m)]
    greeting_mark = complete[0] if complete else None
    measured = complete[1:1 + args.reps]

    def hop_table(marks: list[dict]) -> list[dict]:
        out = []
        for m in marks:
            out.append({
                "endpointing_ms": round((m["t_vad_end"] - m["t_speech_end"]) * 1000, 1),
                "asr_ms": round((m["t_asr_final"] - m["t_vad_end"]) * 1000, 1),
                "resident_ttft_ms": round((m["t_first_token"] - m["t_asr_final"]) * 1000, 1),
                "tts_first_pcm_ms": round((m["t_first_pcm"] - m["t_first_token"]) * 1000, 1),
                "synth_to_delta_ms": round((m["t_first_delta"] - m["t_first_pcm"]) * 1000, 1),
                "total_ms": round((m["t_first_delta"] - m["t_speech_end"]) * 1000, 1),
            })
        return out

    per_turn = hop_table(measured)
    totals = [t["total_ms"] for t in per_turn]
    barge = [(stop - det) * 1000 for det, stop in conn.barge_marks]
    summary = {
        "engines": "REAL: Silero VAD + core hermes-stt (Nemotron) + resident via "
                   "Strata + core hermes-hablar (PocketTTS clonada)",
        "resident_config": "chat_template_kwargs.enable_thinking=false (the "
                           "deployed phone configuration: with thinking on, the "
                           "resident reasoned ~107 s before speaking - probe "
                           "evidence in the phase-2 report)",
        "narrowband": "callee voice synthesized at 24 kHz, resampled to 8 kHz "
                      "(area-average; >4 kHz content removed), mu-law encoded - "
                      "the PSTN media format. NOT reproduced: carrier codec "
                      "transcoding, packet loss/jitter, PSTN network delay, "
                      "handset acoustics.",
        "clip_durations_ms": clip_ms,
        "turns_measured": len(measured),
        "greeting_turn": hop_table([greeting_mark]) if greeting_mark else None,
        "per_turn_ms": per_turn,
        "total_ms": {"p50": round(pct(totals, 0.50), 1) if totals else None,
                     "p95": round(pct(totals, 0.95), 1) if totals else None,
                     "max": max(totals) if totals else None},
        "barge_in_ms": {"values": [round(v, 1) for v in barge],
                        "gate_150ms": bool(barge) and all(v <= 150 for v in barge)},
        "gate_total_p95_1500ms": bool(totals) and pct(totals, 0.95) <= 1500,
        "gate_total_p95_hard_2000ms": bool(totals) and pct(totals, 0.95) <= 2000,
        "ask_user_exchanges": answered_questions,
        "partial_marks_seen": [sorted(m) for m in conn.turn_marks if m not in complete],
        "call_state": store.get_call(cid)["state"],
        "transcript": store.transcript(cid),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--port", type=int, default=18766)
    ap.add_argument("--core-api-url", default="http://127.0.0.1:8080")
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--silero-model", required=True)
    ap.add_argument("--strata-url", default="http://127.0.0.1:18090/v1")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq2_xs")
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
