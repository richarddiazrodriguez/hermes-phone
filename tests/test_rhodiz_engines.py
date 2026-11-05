"""Tests for the real house engines: CoreAsr, CoreTts, SileroVad."""
from __future__ import annotations

import base64
import io
import json
import wave
from array import array

import httpx
import pytest

from hermes_phone.bridge.core_engines import (SILERO_FINGERPRINTS, CoreAsr,
                                              CoreTts, SileroVad)


def _token_file(tmp_path, value="token-de-servicio"):
    f = tmp_path / "rhodiz-audio-token"
    f.write_text(value, encoding="utf-8")
    return str(f)


def _wav(rate: int, samples: array) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


# ---- CoreAsr --------------------------------------------------------------------
@pytest.mark.asyncio
async def test_asr_posts_multipart_wav_and_returns_texto(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("X-RHODIZ-Hermes-Audio")
        seen["ctype"] = request.headers.get("Content-Type", "")
        seen["body"] = request.content
        return httpx.Response(200, json={"disponible": True, "modo": "nemotron",
                                         "texto": "  quiero una mesa  "})

    asr = CoreAsr(base_url="http://core.test", token_file=_token_file(tmp_path),
                  transport=httpx.MockTransport(handler))
    asr.feed(array("h", [100] * 1600))
    assert await asr.final() == "quiero una mesa"
    assert seen["url"].endswith("/api/rhodiz/voz-motor/hermes-stt")
    assert seen["auth"] == "token-de-servicio"
    assert "multipart/form-data" in seen["ctype"]
    assert b'name="audio"; filename="utterance.wav"' in seen["body"]
    # buffer cleared by final(): a second final with no audio is a no-op ""
    assert await asr.final() == ""


@pytest.mark.asyncio
async def test_asr_unavailable_raises_and_missing_token_raises(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"disponible": False,
                                         "detalle": "oído no disponible"})

    asr = CoreAsr(base_url="http://core.test", token_file=_token_file(tmp_path),
                  transport=httpx.MockTransport(handler))
    asr.feed(array("h", [1] * 100))
    with pytest.raises(RuntimeError, match="oído no disponible"):
        await asr.final()
    asr2 = CoreAsr(base_url="http://core.test",
                   token_file=str(tmp_path / "ausente"),
                   transport=httpx.MockTransport(handler))
    asr2.feed(array("h", [1] * 100))
    with pytest.raises(RuntimeError, match="token"):
        await asr2.final()


# ---- CoreTts --------------------------------------------------------------------
@pytest.mark.asyncio
async def test_tts_returns_24k_chunks_and_checks_motor(tmp_path):
    pcm = array("h", [7] * 9600)

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"texto": "Hola."}
        return httpx.Response(200, json={
            "tipo": "audio_frase", "motor": "clonada", "formato": "wav",
            "audio_b64": base64.b64encode(_wav(24000, pcm)).decode()})

    tts = CoreTts(base_url="http://core.test", token_file=_token_file(tmp_path),
                  chunk_samples=4800, transport=httpx.MockTransport(handler))
    chunks = [c async for c in tts.stream("Hola.")]
    assert [len(c) for c in chunks] == [4800, 4800]
    assert chunks[0][0] == 7


@pytest.mark.asyncio
async def test_tts_refuses_non_cloned_voice(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "tipo": "audio_frase", "motor": "piper", "formato": "wav",
            "audio_b64": base64.b64encode(_wav(24000, array("h", [0] * 10))).decode()})

    tts = CoreTts(base_url="http://core.test", token_file=_token_file(tmp_path),
                  transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="cloned voice"):
        [c async for c in tts.stream("Hola.")]


# ---- SileroVad --------------------------------------------------------------------
class FakeSileroSession:
    """Scripted probabilities, one per frame; records the framing it was fed."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = list(probs)
        self.shapes: list[tuple] = []

    def run(self, _outputs, feeds):
        import numpy as np

        self.shapes.append(tuple(feeds["input"].shape))
        assert feeds["sr"][0] == 16000
        prob = self.probs.pop(0) if self.probs else 0.0
        return np.array([[prob]], dtype=np.float32), feeds["state"]


V6 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def _feed_frames(vad: SileroVad, n: int) -> list:
    events = []
    per = vad.frame_samples
    for _ in range(n):
        events.extend(vad.feed(array("h", [500] * per)))
    return events


def test_silero_streak_and_hangover_semantics():
    # v6 framing: 576-sample frames (36 ms). min_speech 60ms -> 2 frames;
    # hangover 300ms -> 8 frames (288 ms effective).
    probs = [0.1, 0.9, 0.9, 0.9] + [0.0] * 8 + [0.9, 0.9] + [0.0] * 8
    vad = SileroVad(session=FakeSileroSession(probs), model_sha256=V6,
                    hangover_ms=300, min_speech_ms=60)
    assert vad.frame_samples == 576 and vad.context_samples == 64
    assert vad.hangover_ms == 288
    events = _feed_frames(vad, len(probs))
    kinds = [e.kind for e in events]
    assert kinds == ["speech_started", "speech_stopped",
                     "speech_started", "speech_stopped"]
    # started at the first positive frame of the streak (frame index 1 -> 36 ms)
    assert events[0].at_ms == pytest.approx(36.0)
    # stopped timestamped at the end of the last positive frame (frame 4 -> 144 ms)
    assert events[1].at_ms == pytest.approx(144.0)
    # every run received context+frame = 640 samples
    assert all(s == (1, 640) for s in vad._session.shapes)


def test_silero_single_positive_frame_is_not_speech():
    vad = SileroVad(session=FakeSileroSession([0.9, 0.0, 0.0]),
                    model_sha256=V6, min_speech_ms=60)
    assert _feed_frames(vad, 3) == []


def test_silero_unknown_model_fingerprint_refused(tmp_path):
    model = tmp_path / "vad.onnx"
    model.write_bytes(b"no-es-un-modelo-silero-conocido")
    with pytest.raises(RuntimeError, match="unknown Silero"):
        SileroVad(str(model))


def test_service_token_falls_back_to_legacy_sibling(tmp_path):
    from hermes_phone.bridge.core_engines import read_service_token

    legacy = tmp_path / "rhodiz-tts-token"
    legacy.write_text("token-legado\n", encoding="utf-8")
    primary = tmp_path / "rhodiz-audio-token"
    assert read_service_token(str(primary)) == "token-legado"
    primary.write_text("token-nuevo\n", encoding="utf-8")
    assert read_service_token(str(primary)) == "token-nuevo"
    assert read_service_token("") == ""


def test_silero_fingerprints_match_house_pins():
    assert SILERO_FINGERPRINTS[V6] == (576, 64)
    assert SILERO_FINGERPRINTS[
        "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"] == (512, 0)
