"""Tests for the local voice connector (``local_realtime.py``) and its engines.

The connector is driven exactly the way ``session.py`` drives it: the real
``session_update`` event built by ``realtime.py``, ``input_audio_buffer.append``
with mu-law frames, and ``response.create`` carrying the session's own ``_ctx``
step instructions. Teeth: fixed lines must be spoken verbatim WITHOUT consulting
the resident (the scripted resident records every call), the opening must start
with the exact disclosure line, and barge-in must stop the audio inside the
house gate (<=150 ms from detection to stopped).
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from array import array

import pytest
from bridge_support import make_settings

from hermes_phone.bridge import realtime as rt
from hermes_phone.bridge.audioconv import encode_mulaw
from hermes_phone.bridge.local_engines import (EnergyVad, ScriptedAsr,
                                               ScriptedResident, ScriptedTts)
from hermes_phone.bridge.local_realtime import (EngineBundle,
                                                LocalRealtimeConnection)

OPENING = ("Hello, this is an AI assistant calling on behalf of Winch. "
           "This call may be recorded.")
PAYLOAD = {"callee_name": "Bella Napoli", "user_name": "Winch",
           "goal": "Book a table for 4", "facts": {"name": "Winch", "party_size": 4},
           "opening_line": OPENING, "language": "en", "record": True,
           "leave_voicemail": False}


def ctx(step: str) -> str:
    return rt.build_instructions(PAYLOAD) + "\n\nCURRENT STEP (do this now):\n" + step


def sine8(seconds: float, amp: int = 12000, freq: float = 440.0) -> array:
    n = int(8000 * seconds)
    return array("h", (int(amp * math.sin(2 * math.pi * freq * i / 8000)) for i in range(n)))


def append_ev(pcm8: array) -> dict:
    return {"type": "input_audio_buffer.append",
            "audio": base64.b64encode(encode_mulaw(pcm8)).decode()}


def silence_ev(seconds: float) -> dict:
    return {"type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\xff" * int(8000 * seconds)).decode()}


def make_conn(*, asr=None, tts=None, resident=None, vad=None):
    settings = make_settings()
    bundle = EngineBundle(vad=vad or EnergyVad(),
                          asr=asr or ScriptedAsr(),
                          tts=tts or ScriptedTts(),
                          resident=resident or ScriptedResident())
    return LocalRealtimeConnection(settings, "call-test", bundle), bundle


async def until(conn, etype: str, timeout: float = 5.0) -> tuple[list[dict], dict]:
    got: list[dict] = []
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise AssertionError(f"no {etype} in time; got {[e.get('type') for e in got]}")
        ev = await asyncio.wait_for(conn.recv(), left)
        assert ev is not None, "connection closed early"
        got.append(ev)
        if ev.get("type") == etype:
            return got, ev


async def greet(conn, bundle) -> None:
    """session.update + a callee greeting that endpoints (speech_stopped fires)."""
    settings = make_settings()
    await conn.send(rt.session_update(settings, PAYLOAD))
    await conn.send(append_ev(sine8(0.4)))
    await conn.send(silence_ev(0.5))


# ---- VAD endpointing semantics ---------------------------------------------------
def sine16(seconds: float, amp: int = 12000, freq: float = 440.0) -> array:
    n = int(16000 * seconds)
    return array("h", (int(amp * math.sin(2 * math.pi * freq * i / 16000)) for i in range(n)))


def test_vad_short_blip_is_not_speech():
    vad = EnergyVad()
    assert vad.feed(sine16(0.03)) == []  # 30 ms < 60 ms min speech


def test_vad_hangover_bridges_short_gaps_and_timestamps_the_end():
    vad = EnergyVad()
    evs = vad.feed(sine16(0.2))
    evs += vad.feed(array("h", [0] * 1600))  # 100 ms gap < 300 ms hangover
    assert [e.kind for e in evs] == ["speech_started"]
    evs = vad.feed(sine16(0.2))
    evs += vad.feed(array("h", [0] * 8000))  # 500 ms of quiet: endpoint
    assert [e.kind for e in evs] == ["speech_stopped"]
    assert abs(evs[0].at_ms - 500.0) < 25.0  # end = last loud frame (0.2+0.1+0.2 s in)


# ---- opening ----------------------------------------------------------------------
async def test_opening_speaks_disclosure_verbatim_then_one_sentence():
    asr = ScriptedAsr(finals=["Bella Napoli, how can I help?"])
    tts = ScriptedTts()
    resident = ScriptedResident(script=[["I would like to book a table for four tonight."]])
    conn, _ = make_conn(asr=asr, tts=tts, resident=resident)
    await greet(conn, _)
    got, ev = await until(conn, "conversation.item.input_audio_transcription.completed")
    assert ev["transcript"] == "Bella Napoli, how can I help?"
    assert [e["type"] for e in got[:2]] == ["input_audio_buffer.speech_started",
                                            "input_audio_buffer.speech_stopped"]
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.opening_response_instructions(OPENING))}})
    _, done = await until(conn, "response.output_audio_transcript.done")
    _, end = await until(conn, "response.done")
    assert done["transcript"].startswith(OPENING)
    assert "book a table for four" in done["transcript"]
    assert tts.spoken[0] == OPENING  # word for word, first, before anything else
    assert end["response"]["status"] == "completed"


async def test_audio_deltas_are_20ms_mulaw_frames():
    conn, _ = make_conn(asr=ScriptedAsr(finals=["Hello."]),
                        resident=ScriptedResident(script=[["Sure thing."]]))
    await greet(conn, _)
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.opening_response_instructions(OPENING))}})
    got, _ = await until(conn, "response.done")
    deltas = [e for e in got if e["type"] == "response.output_audio.delta"]
    assert deltas, "no audio emitted"
    for d in deltas:
        assert len(base64.b64decode(d["delta"])) == 160


# ---- auto-response after the opening ------------------------------------------------
async def test_vad_endpoint_auto_creates_a_resident_response():
    asr = ScriptedAsr(finals=["Hello?", "Can I book for Friday instead?"])
    resident = ScriptedResident(script=[
        ["I would like to book a table for four tonight."],
        ["Friday at eight works perfectly."]])
    conn, _ = make_conn(asr=asr, resident=resident)
    await greet(conn, _)
    await until(conn, "conversation.item.input_audio_transcription.completed")
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.opening_response_instructions(OPENING))}})
    await until(conn, "response.done")
    # the session now unlocks VAD auto-replies (turn_detection_update)
    await conn.send(rt.turn_detection_update(create_response=True, interrupt_response=True))
    await conn.send(append_ev(sine8(0.4)))
    await conn.send(silence_ev(0.5))
    _, done = await until(conn, "response.output_audio_transcript.done")
    assert done["transcript"] == "Friday at eight works perfectly."
    history = resident.calls[-1]["history"]
    assert {"role": "user", "content": "Can I book for Friday instead?"} in history
    assert any(m.get("role") == "assistant" for m in history)
    marks = conn.turn_marks[-1]
    # Wall-clock marks are strictly ordered. t_speech_end is the wall estimate
    # (VAD detection minus the hangover, by construction exactly the hangover
    # before t_vad_end); the stream-time estimate rides along as a diagnostic.
    assert marks["t_vad_end"] <= marks["t_asr_final"] <= marks["t_first_token"]
    assert marks["t_first_token"] <= marks["t_first_pcm"] <= marks["t_first_delta"]
    assert abs((marks["t_vad_end"] - marks["t_speech_end"]) - 0.300) < 0.05
    assert "t_speech_end_stream" in marks


# ---- barge-in ------------------------------------------------------------------------
async def test_barge_in_stops_audio_within_the_gate():
    tts = ScriptedTts(chunk_delay_s=0.05, chunks_per_sentence=12)
    resident = ScriptedResident(script=[[
        "This is a very long first sentence that keeps going for a while. "
        "And a second sentence follows it here."]])
    conn, _ = make_conn(tts=tts, resident=resident)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send(rt.turn_detection_update(create_response=True, interrupt_response=True))
    await conn.send({"type": "response.create", "response": {
        "instructions": rt.build_instructions(PAYLOAD)}})
    await until(conn, "response.output_audio.delta")  # audio is flowing
    t0 = time.perf_counter()
    await conn.send(append_ev(sine8(0.25)))  # the callee talks over the agent
    _, started = await until(conn, "input_audio_buffer.speech_started")
    _, done = await until(conn, "response.done")
    assert done["response"]["status"] == "cancelled"
    assert conn.barge_marks, "barge-in was not recorded"
    detected, stopped = conn.barge_marks[-1]
    assert stopped - detected <= 0.150, f"audio stopped after {stopped - detected:.3f}s"
    assert tts.cancelled
    assert time.perf_counter() - t0 < 2.0


async def test_no_barge_in_during_the_forced_opening():
    tts = ScriptedTts(chunk_delay_s=0.05, chunks_per_sentence=12)
    conn, _ = make_conn(tts=tts, resident=ScriptedResident(script=[["One sentence."]]))
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    # turn detection still locked (create=False, interrupt=False) as session.update set it
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.opening_response_instructions(OPENING))}})
    await until(conn, "response.output_audio.delta")
    await conn.send(append_ev(sine8(0.25)))  # callee tries to cut the disclosure off
    _, done = await until(conn, "response.done")
    assert done["response"]["status"] == "completed"  # never interrupted
    assert conn.barge_marks == []


# ---- fixed lines ----------------------------------------------------------------------
@pytest.mark.parametrize("step,expected", [
    (rt.HOLD_REPLY_INSTRUCTIONS, rt.HOLD_REPLY_LINE),
    (rt.TIMEOUT_INSTRUCTIONS, rt.TIMEOUT_LINE),
    (rt.GOODBYE_INSTRUCTIONS, rt.GOODBYE_LINE),
])
async def test_fixed_lines_are_spoken_verbatim_without_the_resident(step, expected):
    tts = ScriptedTts()
    resident = ScriptedResident()
    conn, _ = make_conn(tts=tts, resident=resident)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send({"type": "response.create", "response": {"instructions": ctx(step)}})
    _, done = await until(conn, "response.output_audio_transcript.done")
    assert done["transcript"] == expected
    assert tts.spoken == [expected]
    assert resident.calls == []  # the resident is never consulted for a fixed line


async def test_filler_line_is_one_of_the_two_fixed_fillers():
    tts = ScriptedTts()
    conn, _ = make_conn(tts=tts)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.FILLER_INSTRUCTIONS), "tool_choice": "none"}})
    _, done = await until(conn, "response.output_audio_transcript.done")
    assert done["transcript"] in (rt.FILLER_LINE, rt.FILLER_LINE_2)
    assert tts.spoken == [done["transcript"]]


# ---- tool calls ------------------------------------------------------------------------
async def test_ask_user_tool_call_then_answer_turn():
    resident = ScriptedResident(script=[
        [("ask_user", {"question": "What name is the booking under?",
                       "field": "booking_name"})],
        ["The booking is under Richard, thank you."]])
    conn, _ = make_conn(resident=resident)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send({"type": "response.create", "response": {
        "instructions": rt.build_instructions(PAYLOAD)}})
    _, fc = await until(conn, "response.function_call_arguments.done")
    assert fc["name"] == "ask_user"
    assert json.loads(fc["arguments"])["field"] == "booking_name"
    await until(conn, "response.done")
    await conn.send({"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": fc["call_id"],
        "output": json.dumps({"answer": "Richard"})}})
    await conn.send({"type": "response.create", "response": {
        "instructions": ctx(rt.ANSWER_INSTRUCTIONS)}})
    _, done = await until(conn, "response.output_audio_transcript.done")
    assert done["transcript"] == "The booking is under Richard, thank you."
    tool_msgs = [m for m in resident.calls[-1]["history"] if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[-1]["tool_call_id"] == fc["call_id"]


async def test_end_call_tool_call_is_emitted_with_its_arguments():
    resident = ScriptedResident(script=[
        ["Perfect, that is booked. Thank you so much, goodbye!",
         ("end_call", {"outcome": "success", "agreed": {"time": "20:00"}})]])
    conn, _ = make_conn(resident=resident)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send({"type": "response.create", "response": {
        "instructions": rt.build_instructions(PAYLOAD)}})
    _, fc = await until(conn, "response.function_call_arguments.done")
    assert fc["name"] == "end_call"
    assert json.loads(fc["arguments"])["agreed"]["time"] == "20:00"
    await until(conn, "response.done")


async def test_partials_are_seen_but_only_finals_become_events():
    asr = ScriptedAsr(finals=["Hello there."])
    conn, _ = make_conn(asr=asr)
    await conn.send(rt.session_update(make_settings(), PAYLOAD))
    await conn.send(append_ev(sine8(0.3)))
    assert conn.partials_seen >= 1
    await conn.send(silence_ev(0.5))
    _, ev = await until(conn, "conversation.item.input_audio_transcription.completed")
    assert ev["transcript"] == "Hello there."
