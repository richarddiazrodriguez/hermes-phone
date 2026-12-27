"""Tests for the local connector's audio conversion (mu-law + resampling + framing).

Teeth: the codec is checked against an independent re-implementation of the
G.711 formulas (the same ones the web page ships in JS) and against known
vectors; the resampler is checked chunking-invariantly - streaming in random
pieces must equal one whole push, so a state-carry bug cannot slip through.
"""
from __future__ import annotations

import math
import random
from array import array

from hermes_phone.bridge.audioconv import (MulawFramer, Resampler, decode_mulaw,
                                           encode_mulaw, lin2ulaw, ulaw2lin)


def _js_ulaw2lin(u: int) -> int:
    """Independent copy of the webpage CODEC_JS formula."""
    u = ~u & 0xFF
    sign, exp, mant = u & 0x80, (u >> 4) & 7, u & 15
    s = (((mant << 3) + 0x84) << exp) - 0x84
    return -s if sign else s


def test_ulaw_decode_matches_reference_formula_for_all_bytes():
    for b in range(256):
        assert ulaw2lin(b) == _js_ulaw2lin(b)


def test_ulaw_known_vectors():
    assert ulaw2lin(0xFF) == 0  # silence byte
    assert ulaw2lin(0x7F) == 0  # the other zero code
    assert ulaw2lin(0x00) == -32124  # max negative
    assert ulaw2lin(0x80) == 32124  # max positive
    assert lin2ulaw(0) == 0xFF
    assert lin2ulaw(32124) == 0x80
    assert lin2ulaw(-32124) == 0x00


def test_ulaw_roundtrip_is_exact_except_the_dual_zero():
    # mu-law has two zero codes (0xFF and 0x7F both decode to 0); the encoder
    # canonicalises to 0xFF. Every other code round-trips exactly.
    for b in range(256):
        if b == 0x7F:
            assert lin2ulaw(ulaw2lin(b)) == 0xFF
        else:
            assert lin2ulaw(ulaw2lin(b)) == b


def test_pcm_roundtrip_error_within_segment_width():
    rng = random.Random(42)
    worst = 0
    for _ in range(4000):
        s = rng.randint(-32124, 32124)
        err = abs(ulaw2lin(lin2ulaw(s)) - s)
        worst = max(worst, err)
    assert worst <= 1024  # widest mu-law segment (exp=7) is 1024 wide


def test_mulaw_sine_rms_preserved():
    n = 8000
    src = array("h", (int(12000 * math.sin(2 * math.pi * 440 * i / 8000)) for i in range(n)))
    back = decode_mulaw(encode_mulaw(src))
    rms = math.sqrt(sum(int(x) ** 2 for x in back) / n)
    want = math.sqrt(sum(int(x) ** 2 for x in src) / n)
    assert abs(rms - want) / want < 0.02


def _sine(rate: int, freq: float, seconds: float, amp: int = 10000) -> array:
    n = int(rate * seconds)
    return array("h", (int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def _zero_crossings(pcm: array) -> int:
    return sum(1 for a, b in zip(pcm, pcm[1:]) if (a < 0) != (b < 0))


def test_downsample_24k_to_8k_frequency_and_length():
    src = _sine(24000, 440, 1.0)
    out = Resampler(24000, 8000).push(src)
    assert abs(len(out) - 8000) <= 1
    assert abs(_zero_crossings(out) - _zero_crossings(src)) <= 4
    rms_out = math.sqrt(sum(int(x) ** 2 for x in out) / len(out))
    rms_in = math.sqrt(sum(int(x) ** 2 for x in src) / len(src))
    assert abs(rms_out - rms_in) / rms_in < 0.05


def test_downsample_constant_signal_is_constant():
    out = Resampler(24000, 8000).push(array("h", [5000] * 2400))
    assert len(out) == 800
    assert all(v == 5000 for v in out)


def test_upsample_8k_to_16k_doubles_and_keeps_frequency():
    src = _sine(8000, 440, 1.0)
    r = Resampler(8000, 16000)
    out = r.push(src)
    out.extend(r.push(array("h", [0])))  # flush the deferred tail interpolation
    assert abs(len(out) - 16000) <= 2
    # zero crossings per second are a frequency property: same rate, not double
    assert abs(_zero_crossings(out) - _zero_crossings(src)) <= 4


def test_resampler_chunking_invariance_downsample():
    src = _sine(24000, 330, 0.5)
    whole = Resampler(24000, 8000).push(src)
    r = Resampler(24000, 8000)
    rng = random.Random(7)
    pieces = array("h")
    i = 0
    while i < len(src):
        step = rng.randint(1, 997)
        pieces.extend(r.push(src[i:i + step]))
        i += step
    assert pieces == whole


def test_resampler_chunking_invariance_upsample():
    src = _sine(8000, 330, 0.5)
    whole_r = Resampler(8000, 16000)
    whole = whole_r.push(src)
    whole.extend(whole_r.push(array("h", [0, 0])))
    r = Resampler(8000, 16000)
    rng = random.Random(7)
    pieces = array("h")
    i = 0
    while i < len(src):
        step = rng.randint(1, 499)
        pieces.extend(r.push(src[i:i + step]))
        i += step
    pieces.extend(r.push(array("h", [0, 0])))
    assert pieces == whole


def test_framer_frames_and_flush_padding():
    f = MulawFramer()
    frames = f.push(array("h", [1000] * 320))  # 40 ms at 8 kHz
    assert len(frames) == 2 and all(len(fr) == 160 for fr in frames)
    frames = f.push(array("h", [1000] * 80))
    assert frames == []
    tail = f.flush()
    assert len(tail) == 1 and len(tail[0]) == 160
    assert tail[0][80:] == b"\xff" * 80  # padded with mu-law silence
    assert f.flush() == []
