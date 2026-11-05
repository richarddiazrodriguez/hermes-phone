"""Local voice connector: a ``RealtimeConnection`` against the RHODIZ stack.

Drop-in replacement for the OpenAI Realtime connection, behind the exact seam the
bridge already exposes (``RealtimeConnection`` protocol + injectable factory).
``session.py`` is untouched: every behaviour OpenAI used to provide - VAD turn
detection, interruption, transcription, streamed speech, function calls - is
synthesised here from local engines (see ``local_engines.py``):

    Twilio mu-law 8k --decode/up-sample--> VAD + ASR (16k)
    endpoint -> ASR final -> resident turn (streaming text + tools)
    resident text --sentence split--> TTS (24k) --down-sample/encode--> mu-law deltas

Fixed lines the session dictates verbatim (opening disclosure, hold reply,
fillers, timeout, goodbye) are recognised from the step instructions the session
itself builds (``realtime.py`` constants) and spoken word for word - the session
keeps governing them; only the voice changed. The opening keeps its two-part
shape: the exact opening line first, then one short generated sentence.

Latency instrumentation: every turn records perf-counter marks (VAD end, ASR
final, resident first token, TTS first PCM, first audio delta out) in
``turn_marks``; barge-in records (detected, audio stopped) in ``barge_marks``.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import realtime as rt
from .audioconv import MulawFramer, Resampler, decode_mulaw
from .local_engines import (AsrEngine, ChatCompletionsResident, EnergyVad,
                            ResidentEngine, ResidentText, ResidentToolCall,
                            ScriptedAsr, ScriptedTts, TtsEngine, VadEngine)
from .settings import BridgeSettings

log = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_OPENING_RE = re.compile(r'very first words: "([^"]+)"')


@dataclass
class EngineBundle:
    vad: VadEngine
    asr: AsrEngine
    tts: TtsEngine
    resident: ResidentEngine


class LocalRealtimeConnection:
    def __init__(self, settings: BridgeSettings, call_id: str, engines: EngineBundle) -> None:
        self.settings = settings
        self.call_id = call_id
        self.vad = engines.vad
        self.asr = engines.asr
        self.tts = engines.tts
        self.resident = engines.resident
        self._out: asyncio.Queue = asyncio.Queue()
        self._closed = False
        # session configuration (session.update)
        self._instructions = ""
        self._tools: list[dict] = []
        self._create_response = False
        self._interrupt_response = False
        # conversation state
        self._history: list[dict] = []
        self._up = Resampler(8000, 16000)
        self._resp_n = 0
        self._call_n = 0
        self._resp_task: asyncio.Task | None = None
        self._resp_active = False
        self._endpoint_task: asyncio.Task | None = None
        self._filler_flip = False
        self._spoken_text = ""
        # instrumentation
        self.turn_marks: list[dict] = []
        self.barge_marks: list[tuple[float, float]] = []
        self._pending_vad_end: float | None = None
        self._pending_speech_end: float | None = None
        self._pending_speech_end_stream: float | None = None
        self._barge_pending: float | None = None
        self._feed_t0: float | None = None
        self._active_marks: dict | None = None
        self.partials_seen = 0

    # ---- RealtimeConnection protocol -------------------------------------------
    async def send(self, event: dict) -> None:
        etype = event.get("type", "")
        if etype == "session.update":
            self._on_session_update(event.get("session") or {})
        elif etype == "input_audio_buffer.append":
            self._on_audio_append(event.get("audio") or "")
        elif etype == "response.create":
            resp = event.get("response") or {}
            await self._start_response(resp.get("instructions") or self._instructions,
                                       str(resp.get("tool_choice") or "auto"))
        elif etype == "response.cancel":
            await self._cancel_response()
        elif etype == "conversation.item.create":
            item = event.get("item") or {}
            if item.get("type") == "function_call_output":
                self._history.append({"role": "tool",
                                      "tool_call_id": str(item.get("call_id", "")),
                                      "content": str(item.get("output", ""))})
        elif etype == "conversation.item.truncate":
            # The resident's history keeps what was actually spoken (tracked live
            # in _spoken_text); nothing else to trim in the local stack.
            pass

    async def recv(self) -> dict | None:
        return await self._out.get()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._cancel_response()
        if self._endpoint_task is not None:
            self._endpoint_task.cancel()
        await self._out.put(None)

    # ---- configuration -----------------------------------------------------------
    def _on_session_update(self, session: dict) -> None:
        if session.get("instructions"):
            self._instructions = str(session["instructions"])
        if session.get("tools") is not None:
            self._tools = list(session.get("tools") or [])
        audio = (session.get("audio") or {}).get("input") or {}
        td = audio.get("turn_detection")
        if isinstance(td, dict):
            if "create_response" in td:
                self._create_response = bool(td["create_response"])
            if "interrupt_response" in td:
                self._interrupt_response = bool(td["interrupt_response"])

    # ---- input path ----------------------------------------------------------------
    def _on_audio_append(self, b64: str) -> None:
        try:
            raw = base64.b64decode(b64)
        except ValueError:
            return
        if not raw:
            return
        if self._feed_t0 is None:
            self._feed_t0 = time.perf_counter()
        pcm8 = decode_mulaw(raw)
        pcm16 = self._up.push(pcm8)
        self.asr.feed(pcm16)
        self.partials_seen += len(self.asr.poll())
        for ev in self.vad.feed(pcm16):
            if ev.kind == "speech_started":
                self._on_speech_started()
            elif ev.kind == "speech_stopped":
                self._on_speech_stopped(ev.at_ms)

    def _on_speech_started(self) -> None:
        detected = time.perf_counter()
        if self._interrupt_response and self._resp_active:
            # Cut our own audio first (the <=150 ms gate is measured here, not on
            # the session's cancel round-trip); the session also sends a cancel,
            # which then lands as a no-op. The mark is completed by the response
            # task's cancellation handler, at the moment the audio actually stops.
            self._barge_pending = detected
            asyncio.ensure_future(self._cancel_response())
        self._emit({"type": "input_audio_buffer.speech_started"})

    def _on_speech_stopped(self, at_ms: float) -> None:
        self._pending_vad_end = time.perf_counter()
        # Two estimates of the true end of speech. The stream-time one
        # (feed start + the VAD's stream boundary) is exact when media is fed
        # faster than real time (unit tests, file playback) but drifts under
        # paced network feeding, where stream time lags the wall clock. The
        # wall-clock one - detection time minus the VAD hangover, which is by
        # construction how long the endpoint trails the last loud frame - is
        # the gate metric: it holds in both regimes. Both are recorded.
        hangover_s = getattr(self.vad, "hangover_ms", 300) / 1000.0
        self._pending_speech_end = self._pending_vad_end - hangover_s
        self._pending_speech_end_stream = (self._feed_t0 or self._pending_vad_end) \
            + at_ms / 1000.0
        self._emit({"type": "input_audio_buffer.speech_stopped"})
        if self._endpoint_task is None or self._endpoint_task.done():
            self._endpoint_task = asyncio.ensure_future(self._endpoint())

    async def _endpoint(self) -> None:
        marks: dict = {"t_vad_end": self._pending_vad_end or time.perf_counter(),
                       "t_speech_end": self._pending_speech_end or time.perf_counter(),
                       "t_speech_end_stream": self._pending_speech_end_stream
                       or time.perf_counter()}
        try:
            text = (await self.asr.final()).strip()
        except Exception:  # noqa: BLE001
            log.exception("local ASR final failed for %s", self.call_id)
            text = ""
        marks["t_asr_final"] = time.perf_counter()
        self.turn_marks.append(marks)
        if text:
            self._history.append({"role": "user", "content": text})
            self._emit({"type": "conversation.item.input_audio_transcription.completed",
                        "transcript": text})
        if (self._create_response and not self._resp_active and not self._closed
                and text):
            await self._start_response(self._instructions, "auto", marks=marks)

    # ---- responses -------------------------------------------------------------------
    async def _start_response(self, instructions: str, tool_choice: str,
                              marks: dict | None = None) -> None:
        if self._closed:
            return
        if self._resp_active:
            await self._cancel_response()
        self._resp_n += 1
        rid = f"resp-{self._resp_n}"
        self._resp_active = True
        self._barge_pending = None
        self._spoken_text = ""
        if marks is None:
            marks = {}
        if not any(m is marks for m in self.turn_marks):
            self.turn_marks.append(marks)
        self._active_marks = marks
        self._resp_task = asyncio.ensure_future(
            self._run_response(rid, instructions, tool_choice, marks))

    async def _cancel_response(self) -> None:
        task = self._resp_task
        if task is None or task.done():
            self._resp_active = False
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001
            pass
        self._resp_active = False
        try:
            await self.tts.cancel()
        except Exception:  # noqa: BLE001
            pass

    def _classify(self, instructions: str) -> tuple[str, str]:
        """(kind, fixed_text) for the session-dictated steps; kind 'resident' else."""
        if rt.FILLER_INSTRUCTIONS in instructions:
            self._filler_flip = not self._filler_flip
            return "fixed", rt.FILLER_LINE if self._filler_flip else rt.FILLER_LINE_2
        if rt.HOLD_REPLY_INSTRUCTIONS in instructions:
            return "fixed", rt.HOLD_REPLY_LINE
        if rt.TIMEOUT_INSTRUCTIONS in instructions:
            return "fixed", rt.TIMEOUT_LINE
        if rt.GOODBYE_INSTRUCTIONS in instructions:
            return "fixed", rt.GOODBYE_LINE
        m = _OPENING_RE.search(instructions)
        if m:
            return "opening", m.group(1)
        return "resident", ""

    async def _run_response(self, rid: str, instructions: str, tool_choice: str,
                            marks: dict) -> None:
        item_id = rid
        self._emit({"type": "response.created", "response": {"id": rid}})
        transcript_parts: list[str] = []
        tool_calls: list[ResidentToolCall] = []
        status = "completed"
        try:
            kind, fixed = self._classify(instructions)
            if kind == "fixed":
                transcript_parts.append(fixed)
                await self._speak(rid, [fixed], marks)
            elif kind == "opening":
                transcript_parts.append(fixed)
                await self._speak(rid, [fixed], marks)
                follow = (instructions + "\n\nYou have already said the opening line "
                          "exactly as required. Now add ONLY one short natural "
                          "first-person sentence about what you are calling for, "
                          "then stop.")
                text, calls = await self._resident_turn(follow, "none", marks)
                if text.strip():
                    transcript_parts.append(text.strip())
                tool_calls.extend(calls)
            else:
                text, calls = await self._resident_turn(instructions, tool_choice, marks)
                if text.strip():
                    transcript_parts.append(text.strip())
                tool_calls.extend(calls)
        except asyncio.CancelledError:
            status = "cancelled"
            if self._barge_pending is not None:
                self.barge_marks.append((self._barge_pending, time.perf_counter()))
                self._barge_pending = None
            if self._spoken_text.strip():
                self._history.append({"role": "assistant",
                                      "content": self._spoken_text.strip()})
            self._emit({"type": "response.done",
                        "response": {"id": rid, "status": status}})
            self._resp_active = False
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("local response failed for %s", self.call_id)
            self._emit({"type": "error", "error": {"code": "local_engine",
                                                   "message": str(exc)[:200]}})
            status = "failed"
        transcript = " ".join(p.strip() for p in transcript_parts if p.strip())
        if transcript:
            self._emit({"type": "response.output_audio_transcript.done",
                        "item_id": item_id, "transcript": transcript})
        history_entry: dict[str, Any] = {"role": "assistant", "content": transcript}
        for call in tool_calls:
            self._call_n += 1
            call_id = f"call-{self._call_n}"
            self._emit({"type": "response.function_call_arguments.done",
                        "item_id": item_id, "call_id": call_id, "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False)})
            history_entry.setdefault("tool_calls", []).append({
                "id": call_id, "type": "function",
                "function": {"name": call.name,
                             "arguments": json.dumps(call.arguments, ensure_ascii=False)}})
        if transcript or tool_calls:
            self._history.append(history_entry)
        self._emit({"type": "response.done", "response": {"id": rid, "status": status}})
        self._resp_active = False

    async def _resident_turn(self, instructions: str, tool_choice: str,
                             marks: dict) -> tuple[str, list[ResidentToolCall]]:
        """Stream one resident turn: text deltas -> sentence-split -> TTS -> deltas."""
        down = Resampler(24000, 8000)
        framer = MulawFramer()
        buffer = ""
        full: list[str] = []
        calls: list[ResidentToolCall] = []

        async def speak(sentence: str) -> None:
            await self._speak(None, [sentence], marks, down=down, framer=framer)

        async for ev in self.resident.turn(instructions=instructions,
                                           history=list(self._history),
                                           tools=self._tools, tool_choice=tool_choice):
            if isinstance(ev, ResidentText):
                if "t_first_token" not in marks:
                    marks["t_first_token"] = time.perf_counter()
                buffer += ev.text
                full.append(ev.text)
                parts = _SENTENCE_END.split(buffer)
                if len(parts) > 1:
                    for sentence in parts[:-1]:
                        if sentence.strip():
                            await speak(sentence.strip())
                    buffer = parts[-1]
                elif len(buffer) > 200:  # long sentence: flush at a word boundary
                    cut = buffer.rfind(" ", 0, 200)
                    if cut > 40:
                        await speak(buffer[:cut].strip())
                        buffer = buffer[cut + 1:]
            elif isinstance(ev, ResidentToolCall):
                calls.append(ev)
        if buffer.strip():
            await speak(buffer.strip())
        for frame in framer.flush():
            self._emit_delta(frame)
        return "".join(full), calls

    async def _speak(self, rid: str | None, sentences: list[str], marks: dict, *,
                     down: Resampler | None = None, framer: MulawFramer | None = None
                     ) -> None:
        """Synthesise sentences and emit mu-law audio deltas for the active response."""
        down = down or Resampler(24000, 8000)
        framer = framer or MulawFramer()
        item = rid or f"resp-{self._resp_n}"
        for sentence in sentences:
            async for chunk in self.tts.stream(sentence):
                if "t_first_pcm" not in marks:
                    marks["t_first_pcm"] = time.perf_counter()
                for frame in framer.push(down.push(chunk)):
                    self._emit_delta(frame, item)
            self._spoken_text = (self._spoken_text + " " + sentence).strip()
        if rid is not None:
            for frame in framer.flush():
                self._emit_delta(frame, item)

    def _emit_delta(self, frame: bytes, item: str = "") -> None:
        self._emit({"type": "response.output_audio.delta",
                    "item_id": item or f"resp-{self._resp_n}",
                    "delta": base64.b64encode(frame).decode()})

    def _emit(self, event: dict) -> None:
        if event.get("type") == "response.output_audio.delta":
            m = self._active_marks
            if m is not None and "t_first_delta" not in m:
                m["t_first_delta"] = time.perf_counter()
        self._out.put_nowait(event)


# ---- factories ---------------------------------------------------------------------
def make_local_connect(bundle_factory: Callable[[BridgeSettings], EngineBundle]
                       ) -> Callable:
    """Build the injectable ``RealtimeConnect`` factory from an engine factory."""
    async def connect(settings: BridgeSettings, call_id: str) -> LocalRealtimeConnection:
        return LocalRealtimeConnection(settings, call_id, bundle_factory(settings))

    return connect


def bundle_from_settings(settings: BridgeSettings) -> EngineBundle:
    """Production-shaped bundle from settings.

    VAD is local and real; the resident is the real chat/completions client and
    requires ``HERMES_PHONE_LOCAL_CORE_URL``. ASR and TTS bind to the core's
    loopback audio bridge at deployment time; until that binding exists this
    factory only substitutes the scripted doubles when the operator explicitly
    sets ``HERMES_PHONE_LOCAL_SIMULATED_ASR_TTS=1`` (the phase-1 lab switch) and
    fails closed otherwise - a call must never silently run on fake ears/voice.
    """
    import os

    resident = ChatCompletionsResident(
        base_url=settings.local_core_url, model=settings.local_model,
        token_file=settings.local_core_token_file)
    if os.environ.get("HERMES_PHONE_LOCAL_SIMULATED_ASR_TTS") == "1":
        log.warning("local connector: SIMULATED asr/tts engines (lab switch on)")
        asr: Any = ScriptedAsr()
        tts: Any = ScriptedTts()
    else:
        raise RuntimeError(
            "local ASR/TTS core-bridge binding is not configured; refusing to "
            "start a call on simulated ears/voice (set "
            "HERMES_PHONE_LOCAL_SIMULATED_ASR_TTS=1 for the lab)")
    return EngineBundle(
        vad=EnergyVad(threshold=settings.local_vad_threshold,
                      hangover_ms=settings.local_vad_hangover_ms,
                      min_speech_ms=settings.local_vad_min_speech_ms),
        asr=asr, tts=tts, resident=resident)


def connect_local(settings: BridgeSettings, call_id: str) -> Any:
    """Default factory for ``create_app(..., realtime_connect=connect_local)``."""
    return make_local_connect(bundle_from_settings)(settings, call_id)
