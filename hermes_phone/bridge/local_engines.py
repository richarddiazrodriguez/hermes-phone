"""Engines behind the local voice connector (``local_realtime.py``).

The connector talks to four pluggable engines, each a small Protocol so the
deployment can bind the real RHODIZ core services (which live behind the core's
authenticated loopback bridge pattern) without touching the connector:

- ``VadEngine``: endpointing over the 16 kHz ASR feed. ``EnergyVad`` ships now:
  frame-energy endpointing with a hangover window. The Silero gate the house
  already runs in its live lane binds behind this same protocol at deployment.
- ``AsrEngine``: streaming transcription. Partials are advisory (the bridge only
  consumes finals); ``final()`` is flushed at each endpoint.
- ``ResidentEngine``: one conversational turn of the resident, streamed as text
  deltas and/or tool calls. ``ChatCompletionsResident`` is the real client: it
  speaks the providers-layer contract the core already uses (POST
  {base}/chat/completions, SSE streaming, native tools) - no URL or model is
  hardcoded; both are settings.
- ``TtsEngine``: sentence-at-a-time synthesis streaming 24 kHz PCM, cancelable.

``Scripted*`` fakes are deterministic doubles for tests and for the phase-1 lab:
they exercise the whole bridge pipeline and its latency instrumentation without
pretending to be the real stack (their delays are explicit parameters).
"""
from __future__ import annotations

import asyncio
import json
import math
from array import array
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


# ---- shared event shapes -----------------------------------------------------
@dataclass
class VadEvent:
    kind: str  # "speech_started" | "speech_stopped"
    at_ms: float  # stream time of the boundary, ms from feed start


@dataclass
class ResidentText:
    text: str


@dataclass
class ResidentToolCall:
    name: str
    arguments: dict


ResidentEvent = ResidentText | ResidentToolCall


# ---- protocols ----------------------------------------------------------------
class VadEngine(Protocol):
    def feed(self, pcm16: array) -> list[VadEvent]: ...
    def reset(self) -> None: ...


class AsrEngine(Protocol):
    def feed(self, pcm16: array) -> None: ...
    def poll(self) -> list[tuple[str, str]]: ...  # ("partial"|"final", text)
    async def final(self) -> str: ...
    def reset(self) -> None: ...


class ResidentEngine(Protocol):
    def turn(self, *, instructions: str, history: list[dict], tools: list[dict],
             tool_choice: str) -> AsyncIterator[ResidentEvent]: ...


class TtsEngine(Protocol):
    def stream(self, text: str) -> AsyncIterator[array]: ...  # 24 kHz PCM chunks
    async def cancel(self) -> None: ...


# ---- VAD ----------------------------------------------------------------------
class EnergyVad:
    """Energy endpointing at 16 kHz: 10 ms frames, RMS threshold, hangover.

    speech_started fires after ``min_speech_ms`` of sustained energy (timestamped
    at the first energetic frame); speech_stopped after ``hangover_ms`` of
    sustained quiet (timestamped at the last energetic frame). Deterministic and
    dependency-free; the hangover is what an endpointing latency measurement
    mostly sees, exactly like the server VAD it replaces.
    """

    FRAME = 160  # 10 ms at 16 kHz

    def __init__(self, *, threshold: float = 0.015, hangover_ms: int = 300,
                 min_speech_ms: int = 60) -> None:
        self.threshold = threshold
        self.hangover_ms = hangover_ms
        self.hangover_frames = max(1, hangover_ms // 10)
        self.min_speech_frames = max(1, min_speech_ms // 10)
        self.reset()

    def reset(self) -> None:
        self._buf = array("h")
        self._frames = 0  # frames consumed, stream clock
        self._in_speech = False
        self._loud_run = 0
        self._loud_start = 0.0
        self._quiet_run = 0
        self._last_loud_end = 0.0

    def feed(self, pcm16: array) -> list[VadEvent]:
        events: list[VadEvent] = []
        self._buf.extend(pcm16)
        while len(self._buf) >= self.FRAME:
            frame = self._buf[:self.FRAME]
            del self._buf[:self.FRAME]
            self._frames += 1
            t_end = self._frames * 10.0
            rms = math.sqrt(sum(int(s) * int(s) for s in frame) / self.FRAME) / 32768.0
            loud = rms >= self.threshold
            if loud:
                if self._loud_run == 0:
                    self._loud_start = t_end - 10.0
                self._loud_run += 1
                self._quiet_run = 0
                self._last_loud_end = t_end
                if not self._in_speech and self._loud_run >= self.min_speech_frames:
                    self._in_speech = True
                    events.append(VadEvent("speech_started", self._loud_start))
            else:
                self._loud_run = 0
                if self._in_speech:
                    self._quiet_run += 1
                    if self._quiet_run >= self.hangover_frames:
                        self._in_speech = False
                        self._quiet_run = 0
                        events.append(VadEvent("speech_stopped", self._last_loud_end))
        return events


# ---- resident over chat/completions -------------------------------------------
def _map_tools(tools: list[dict]) -> list[dict]:
    """Realtime-style tool defs -> chat/completions tool defs."""
    out = []
    for t in tools or []:
        if t.get("type") != "function":
            continue
        out.append({"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("parameters", {"type": "object"})}})
    return out


class ChatCompletionsResident:
    """The resident's turn via the providers-layer contract: POST
    ``{base_url}/chat/completions`` with SSE streaming and native tools.

    ``base_url`` is effective configuration (the core's providers row decides
    where the resident actually lives); the bearer token, when the loopback
    bridge requires one, is read from a 0600 credential file, mirroring the
    core's local-credential pattern - never from a literal in code.
    """

    def __init__(self, *, base_url: str, model: str = "resident",
                 token_file: str = "", timeout_s: float = 60.0,
                 disable_thinking: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.token_file = token_file
        self.timeout_s = timeout_s
        # Phone turns are latency-critical: a reasoning model that thinks for
        # a minute before speaking cannot hold a conversation. When set, the
        # request carries chat_template_kwargs.enable_thinking=false (the
        # Qwen3 serving convention); servers that ignore it are unaffected.
        self.disable_thinking = disable_thinking

    def _token(self) -> str:
        if not self.token_file:
            return ""
        try:
            return Path(self.token_file).read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    async def turn(self, *, instructions: str, history: list[dict], tools: list[dict],
                   tool_choice: str) -> AsyncIterator[ResidentEvent]:
        import httpx

        messages = [{"role": "system", "content": instructions}] + list(history)
        body: dict = {"model": self.model, "messages": messages, "stream": True}
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        mapped = _map_tools(tools)
        if mapped and tool_choice != "none":
            body["tools"] = mapped
            body["tool_choice"] = "auto"
        headers = {}
        token = self._token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        timeout = httpx.Timeout(self.timeout_s, connect=10.0)
        # trust_env=False: this is a loopback service client - an inherited proxy
        # configuration must never reroute (or break) core bridge traffic.
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream("POST", f"{self.base_url}/chat/completions",
                                     json=body, headers=headers) as resp:
                resp.raise_for_status()
                pending: dict[int, dict] = {}
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    delta = ((chunk.get("choices") or [{}])[0].get("delta") or {})
                    if delta.get("content"):
                        yield ResidentText(str(delta["content"]))
                    for tc in delta.get("tool_calls") or []:
                        slot = pending.setdefault(int(tc.get("index", 0)),
                                                  {"name": "", "args": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = str(fn["name"])
                        if fn.get("arguments"):
                            slot["args"] += str(fn["arguments"])
                for idx in sorted(pending):
                    slot = pending[idx]
                    try:
                        args = json.loads(slot["args"] or "{}")
                    except ValueError:
                        args = {}
                    if slot["name"]:
                        yield ResidentToolCall(slot["name"], args if isinstance(args, dict)
                                               else {})


# ---- scripted fakes (tests + phase-1 lab) --------------------------------------
class ScriptedAsr:
    """Returns queued final transcripts, one per endpoint; partials on poll."""

    def __init__(self, finals: list[str] | None = None, *, partial: str = "…",
                 final_delay_s: float = 0.0) -> None:
        self._finals = list(finals or [])
        self._partial = partial
        self.final_delay_s = final_delay_s
        self.fed_samples = 0
        self._dirty = False

    def feed(self, pcm16: array) -> None:
        self.fed_samples += len(pcm16)
        if len(pcm16):
            self._dirty = True

    def poll(self) -> list[tuple[str, str]]:
        if self._dirty:
            self._dirty = False
            return [("partial", self._partial)]
        return []

    async def final(self) -> str:
        self._dirty = False
        if self.final_delay_s:
            await asyncio.sleep(self.final_delay_s)
        return self._finals.pop(0) if self._finals else ""

    def reset(self) -> None:
        self._dirty = False


class ScriptedTts:
    """Streams 24 kHz PCM tones per sentence with an explicit per-chunk delay.

    ``first_chunk_delay_s`` models time-to-first-audio of a real synthesizer;
    chunk pacing models streaming. Everything spoken is recorded in ``spoken``.
    """

    def __init__(self, *, first_chunk_delay_s: float = 0.0, chunk_delay_s: float = 0.0,
                 chunks_per_sentence: int = 3, freq: float = 440.0) -> None:
        self.first_chunk_delay_s = first_chunk_delay_s
        self.chunk_delay_s = chunk_delay_s
        self.chunks_per_sentence = chunks_per_sentence
        self.freq = freq
        self.spoken: list[str] = []
        self.cancelled = False
        self._cancel = asyncio.Event()

    async def stream(self, text: str) -> AsyncIterator[array]:
        self.spoken.append(text)
        try:
            if self.first_chunk_delay_s:
                await asyncio.sleep(self.first_chunk_delay_s)
            n = 480  # 20 ms at 24 kHz
            for i in range(self.chunks_per_sentence):
                if self._cancel.is_set():
                    self.cancelled = True
                    return
                if i and self.chunk_delay_s:
                    await asyncio.sleep(self.chunk_delay_s)
                yield array("h", (int(6000 * math.sin(2 * math.pi * self.freq
                                                      * (j / 24000.0)))
                                  for j in range(n)))
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def cancel(self) -> None:
        self._cancel.set()


class ScriptedResident:
    """Plays a fixed script of turns; each turn is a list of str | (name, args)."""

    def __init__(self, script: list[list] | None = None, *, chunk_delay_s: float = 0.0) -> None:
        self._script = [list(turn) for turn in (script or [])]
        self.chunk_delay_s = chunk_delay_s
        self.calls: list[dict] = []

    async def turn(self, *, instructions: str, history: list[dict], tools: list[dict],
                   tool_choice: str) -> AsyncIterator[ResidentEvent]:
        self.calls.append({"instructions": instructions, "history": list(history),
                           "tools": tools, "tool_choice": tool_choice})
        items = self._script.pop(0) if self._script else ["De acuerdo."]
        for item in items:
            if self.chunk_delay_s:
                await asyncio.sleep(self.chunk_delay_s)
            if isinstance(item, tuple):
                yield ResidentToolCall(item[0], dict(item[1]))
            else:
                yield ResidentText(str(item))
