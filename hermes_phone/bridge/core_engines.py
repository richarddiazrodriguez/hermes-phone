"""Real house engines for the local connector: core audio bridge + Silero VAD.

Bindings (all loopback, all on the hub, no cloud anywhere):

- ``CoreAsr``: per-utterance transcription through the core's authenticated
  audio bridge (``POST /api/rhodiz/voz-motor/hermes-stt``, the exact endpoint
  and multipart shape the Hermes gateway's own STT plugin uses). The engine
  that answers is the core's canonical ASR (Nemotron streaming, used per
  utterance file). ``feed()`` only buffers; ``final()`` uploads the utterance
  as 16 kHz WAV and returns the transcript. The bridge exposes no streaming
  partials, so ``poll()`` returns none - partials are advisory in the
  connector and the bridge session only consumes finals.
- ``CoreTts``: synthesis through ``POST
  /api/rhodiz/voz-tts-streaming/hermes-hablar`` (PocketTTS, cloned voice). The
  endpoint answers with the sentence's complete 24 kHz WAV; it is streamed
  out in PCM chunks. A reply whose reported engine is not the cloned voice is
  refused, mirroring the gateway TTS plugin's no-silent-fallback rule.
- ``SileroVad``: the house's neural VAD (Silero, ONNX) behind the connector's
  ``VadEngine`` protocol, with the same framing contract the core's
  ``VadNeural`` enforces: the model version is identified by the file's
  SHA-256 fingerprint (v6.2.1: 576-sample frame + 64-sample context;
  v5.1.2: 512 + 0) and an unknown model is refused - never run with a guessed
  window, which yields plausible-but-wrong probabilities. Endpointing
  semantics mirror ``EnergyVad`` (sustained-positive streak -> speech_started
  timestamped at the streak's first frame; hangover of negatives ->
  speech_stopped timestamped at the last positive frame), so the connector's
  latency marks keep their meaning.

The service token for the audio bridge is read from the same 0600 credential
file the gateway plugins use (``~/.hermes/secrets/rhodiz-audio-token``); it is
a file PATH here (a pointer), the value only transits memory.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import wave
from array import array
from collections.abc import AsyncIterator
from pathlib import Path

from .local_engines import VadEvent

# sha256 -> (frame samples, context samples) at 16 kHz. Same fingerprints the
# core pins in servidor/voz_streaming.py (_SILERO_ENTRADA_Y_CONTEXTO_POR_HUELLA).
SILERO_FINGERPRINTS: dict[str, tuple[int, int]] = {
    "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3": (576, 64),  # v6.2.1
    "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f": (512, 0),  # v5.1.2
}


def read_service_token(token_file: str) -> str:
    """The audio-bridge service token from its 0600 file ('' when absent).

    Mirrors the gateway plugins' own resolution: the primary file
    (``rhodiz-audio-token``) wins; when it does not exist, the legacy sibling
    (``rhodiz-tts-token``) is used - the exact fallback the house runs today.
    """
    if not token_file:
        return ""
    path = Path(token_file)
    if not path.is_file():
        legacy = path.with_name("rhodiz-tts-token")
        if legacy.is_file():
            path = legacy
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _wav_bytes(pcm16: array, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _wav_to_pcm16(data: bytes) -> tuple[array, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise RuntimeError("TTS WAV is not mono 16-bit PCM")
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    pcm = array("h")
    pcm.frombytes(frames)
    return pcm, rate


# ---- ASR ----------------------------------------------------------------------
class CoreAsr:
    """Utterance transcription via the core's hermes-stt bridge endpoint."""

    MAX_SAMPLES = 16_000 * 60  # 60 s of 16 kHz audio buffered at most

    def __init__(self, *, base_url: str, token_file: str, timeout_s: float = 30.0,
                 transport=None) -> None:
        self.url = base_url.rstrip("/") + "/api/rhodiz/voz-motor/hermes-stt"
        self.token_file = token_file
        self.timeout_s = timeout_s
        self.transport = transport
        self._buf = array("h")

    def feed(self, pcm16: array) -> None:
        self._buf.extend(pcm16)
        overflow = len(self._buf) - self.MAX_SAMPLES
        if overflow > 0:
            del self._buf[:overflow]

    def poll(self) -> list[tuple[str, str]]:
        return []  # the bridge serves finals only; partials are advisory

    async def final(self) -> str:
        samples = self._buf
        self._buf = array("h")
        if not samples:
            return ""
        import httpx

        token = read_service_token(self.token_file)
        if not token:
            raise RuntimeError("audio-bridge service token unavailable")
        wav = _wav_bytes(samples, 16000)
        timeout = httpx.Timeout(self.timeout_s, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False,
                                     transport=self.transport) as client:
            resp = await client.post(
                self.url,
                files={"audio": ("utterance.wav", wav, "audio/wav")},
                headers={"X-RHODIZ-Hermes-Audio": token})
            resp.raise_for_status()
            data = resp.json()
        if not data.get("disponible"):
            raise RuntimeError(str(data.get("detalle") or "core ASR unavailable"))
        return str(data.get("texto") or "").strip()

    def reset(self) -> None:
        self._buf = array("h")


# ---- TTS ----------------------------------------------------------------------
class CoreTts:
    """Sentence synthesis via the core's hermes-hablar bridge endpoint."""

    def __init__(self, *, base_url: str, token_file: str, timeout_s: float = 30.0,
                 chunk_samples: int = 4800, transport=None) -> None:
        self.url = base_url.rstrip("/") + "/api/rhodiz/voz-tts-streaming/hermes-hablar"
        self.token_file = token_file
        self.timeout_s = timeout_s
        self.chunk_samples = chunk_samples
        self.transport = transport
        self._cancelled = False

    async def stream(self, text: str) -> AsyncIterator[array]:
        self._cancelled = False
        import httpx

        token = read_service_token(self.token_file)
        if not token:
            raise RuntimeError("audio-bridge service token unavailable")
        timeout = httpx.Timeout(self.timeout_s, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False,
                                     transport=self.transport) as client:
            resp = await client.post(
                self.url, json={"texto": text},
                headers={"X-RHODIZ-Hermes-Audio": token,
                         "Content-Type": "application/json"})
            resp.raise_for_status()
            data = resp.json()
        if str(data.get("tipo") or "") != "audio_frase":
            raise RuntimeError("core TTS returned an unexpected payload")
        motor = str(data.get("motor") or "").strip().lower()
        if motor != "clonada":
            raise RuntimeError(
                f"cloned voice was not used (reported motor={motor or 'none'}); "
                "refusing silent fallback")
        encoded = data.get("audio_b64")
        if not isinstance(encoded, str) or not encoded:
            raise RuntimeError("core TTS returned no audio")
        pcm, rate = _wav_to_pcm16(base64.b64decode(encoded, validate=True))
        if rate != 24000:
            raise RuntimeError(f"core TTS WAV at {rate} Hz, expected 24000")
        for i in range(0, len(pcm), self.chunk_samples):
            if self._cancelled:
                return
            yield pcm[i:i + self.chunk_samples]

    async def cancel(self) -> None:
        self._cancelled = True


# ---- Silero VAD -----------------------------------------------------------------
class SileroVad:
    """Silero VAD (ONNX) behind the connector's VadEngine protocol.

    ``session`` may be injected (tests); otherwise an onnxruntime
    InferenceSession is created from ``model_path`` after verifying the
    file's SHA-256 against :data:`SILERO_FINGERPRINTS`. ``hangover_ms`` is
    the EFFECTIVE endpointing hangover (whole frames), the value the
    connector subtracts to estimate the true end of speech.
    """

    def __init__(self, model_path: str = "", *, threshold: float = 0.5,
                 hangover_ms: int = 300, min_speech_ms: int = 60,
                 session=None, model_sha256: str = "") -> None:
        self.threshold = threshold
        if session is not None:
            self._session = session
            frame, context = SILERO_FINGERPRINTS.get(
                model_sha256, (512, 0))
        else:
            data = Path(model_path).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest not in SILERO_FINGERPRINTS:
                raise RuntimeError(
                    f"unknown Silero VAD model (sha256 {digest[:12]}…): refusing "
                    "to run it with a guessed framing window")
            frame, context = SILERO_FINGERPRINTS[digest]
            import onnxruntime

            self._session = onnxruntime.InferenceSession(
                model_path, providers=["CPUExecutionProvider"])
        self.frame_samples = frame
        self.context_samples = context
        self.frame_ms = frame / 16.0  # samples / (16 samples per ms)
        self.min_speech_frames = max(1, round(min_speech_ms / self.frame_ms))
        self.hangover_frames = max(1, round(hangover_ms / self.frame_ms))
        self.hangover_ms = int(self.hangover_frames * self.frame_ms)
        self.reset()

    def reset(self) -> None:
        import numpy as np

        self._np = np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((self.context_samples,), dtype=np.float32)
        self._buf = array("h")
        self._frames_done = 0
        self._in_speech = False
        self._pos_run = 0
        self._pos_start_frame = 0
        self._neg_run = 0
        self._last_pos_end_frame = 0

    def _prob(self, frame_pcm: array) -> float:
        np = self._np
        x = np.array(frame_pcm, dtype=np.float32) / 32768.0
        if self.context_samples:
            inp = np.concatenate([self._context, x])[None, :]
            self._context = inp[0, -self.context_samples:]
        else:
            inp = x[None, :]
        out, state = self._session.run(
            None, {"input": inp.astype(np.float32), "state": self._state,
                   "sr": np.array([16000], dtype=np.int64)})
        self._state = state
        return float(np.asarray(out).reshape(-1)[0])

    def feed(self, pcm16: array) -> list[VadEvent]:
        events: list[VadEvent] = []
        self._buf.extend(pcm16)
        while len(self._buf) >= self.frame_samples:
            frame = self._buf[:self.frame_samples]
            del self._buf[:self.frame_samples]
            self._frames_done += 1
            frame_end_ms = self._frames_done * self.frame_ms
            positive = self._prob(frame) >= self.threshold
            if positive:
                if self._pos_run == 0:
                    self._pos_start_frame = self._frames_done - 1
                self._pos_run += 1
                self._neg_run = 0
                self._last_pos_end_frame = self._frames_done
                if not self._in_speech and self._pos_run >= self.min_speech_frames:
                    self._in_speech = True
                    events.append(VadEvent(
                        "speech_started", self._pos_start_frame * self.frame_ms))
            else:
                self._pos_run = 0
                if self._in_speech:
                    self._neg_run += 1
                    if self._neg_run >= self.hangover_frames:
                        self._in_speech = False
                        self._neg_run = 0
                        events.append(VadEvent(
                            "speech_stopped",
                            self._last_pos_end_frame * self.frame_ms))
        return events
