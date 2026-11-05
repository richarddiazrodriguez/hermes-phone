"""Integration: the plugin's real ``CallSession`` driving the LOCAL connector.

Same harness shape as ``test_bridge_media`` (prepare -> approve -> dial ->
signed TwiML -> media websocket), but the injected Realtime factory is the
local connector with scripted engines. This is the phase-1 lab in miniature:
the whole bridge - session state machine, disclosure handling, transcript
storage, barge-in plumbing - runs against the local stack's event synthesis.
"""
from __future__ import annotations

import base64
import json
import threading
import time

from bridge_support import FakeTwilio, make_settings, post_signed, wait_for
from conftest import approve, prepare
from fastapi.testclient import TestClient

from hermes_phone import states, tools
from hermes_phone.bridge import create_app
from hermes_phone.bridge.local_engines import (EnergyVad, ScriptedAsr,
                                               ScriptedResident, ScriptedTts)
from hermes_phone.bridge.local_realtime import EngineBundle, make_local_connect

LOUD = base64.b64encode(bytes([0x00, 0x80] * 80)).decode()  # 20 ms, full-scale mu-law
QUIET = base64.b64encode(b"\xff" * 160).decode()  # 20 ms of mu-law silence


def media(ts: int, payload: str) -> str:
    return json.dumps({"event": "media", "streamSid": "MZ1",
                       "media": {"track": "inbound", "chunk": str(ts // 20),
                                 "timestamp": str(ts), "payload": payload}})


def test_full_call_over_the_local_connector(store, clock, svc):
    clock.advance(120)  # clear the 60 s same-number gap, as the harness does
    asr = ScriptedAsr(finals=["Bella Napoli, how can I help?",
                              "A table for four on Friday, please."])
    resident = ScriptedResident(script=[
        ["I would like to book a table for four on Friday."],
        ["Friday at eight is perfect. Thank you so much, goodbye!"]])
    bundle = EngineBundle(vad=EnergyVad(), asr=asr, tts=ScriptedTts(chunks_per_sentence=2),
                          resident=resident)
    seen: dict = {}

    def factory(settings):
        return bundle

    connect = make_local_connect(factory)
    base_connect = connect

    async def connect_rec(settings, call_id):
        conn = await base_connect(settings, call_id)
        seen["conn"] = conn
        return conn

    settings = make_settings(tick_s=0.01)
    tw = FakeTwilio()
    app = create_app(settings, store=store, realtime_connect=connect_rec,
                     twilio_client=tw, clock=clock)
    client = TestClient(app)

    cid = prepare({})["call_id"]
    approve(None, cid)
    res = json.loads(tools.phone_call({"call_id": cid}))
    assert res.get("state") == "dialing", res
    r = post_signed(client, f"/twiml/{cid}", {"CallSid": "CA" + "1" * 32})
    assert r.status_code == 200, r.text
    import re

    token = re.search(r'name="token" value="([^"]+)"', r.text).group(1)

    received: list[dict] = []
    with client.websocket_connect(f"/media/{cid}") as ws:
        for m in [json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}),
                  json.dumps({"event": "start", "sequenceNumber": "1", "streamSid": "MZ1",
                              "start": {"accountSid": "ACtest", "streamSid": "MZ1",
                                        "callSid": "CA" + "1" * 32, "tracks": ["inbound"],
                                        "mediaFormat": {"encoding": "audio/x-mulaw",
                                                        "sampleRate": 8000, "channels": 1},
                                        "customParameters": {"token": token}}})]:
            ws.send_text(m)

        stop_reader = threading.Event()

        def reader():
            while not stop_reader.is_set():
                try:
                    received.append(json.loads(ws.receive_text()))
                except Exception:  # noqa: BLE001 - disconnect ends the reader
                    return

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()

        ts = 0

        def burst(payload: str, frames: int):
            nonlocal ts
            for _ in range(frames):
                ts += 20
                ws.send_text(media(ts, payload))

        # greeting: 400 ms of speech, then quiet -> endpoint -> forced opening
        burst(LOUD, 20)
        burst(QUIET, 30)
        wait_for(lambda: any(m.get("event") == "media" for m in received), timeout=10)
        wait_for(lambda: len(store.transcript(cid)) >= 2, timeout=10)
        # second callee turn -> auto response now that the opening unlocked the VAD
        burst(LOUD, 20)
        burst(QUIET, 30)
        wait_for(lambda: len(store.transcript(cid)) >= 4, timeout=10)
        ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ1"}))
        wait_for(lambda: store.get_call(cid)["state"] == states.COMPLETED, timeout=10)
        stop_reader.set()

    lines = store.transcript(cid)
    roles = [t["role"] for t in lines]
    assert roles == ["callee", "agent", "callee", "agent"], lines
    assert lines[0]["text"] == "Bella Napoli, how can I help?"
    opening = store.get_call(cid)["brief"]["opening_line"]
    assert lines[1]["text"].startswith(opening)  # disclosure spoken first, verbatim
    assert lines[2]["text"] == "A table for four on Friday, please."
    assert "Friday at eight is perfect" in lines[3]["text"]
    conn = seen["conn"]
    assert len(conn.turn_marks) >= 2  # both endpoints instrumented
    assert tw.updates == []  # callee hung up: no REST hangup needed
