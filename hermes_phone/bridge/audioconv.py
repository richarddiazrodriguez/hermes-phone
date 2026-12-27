"""Audio conversion for the local voice connector: G.711 mu-law <-> PCM and sample-rate
conversion between the telephony leg (mu-law 8 kHz) and the RHODIZ voice stack
(Nemotron ASR session at 16 kHz PCM, PocketTTS at 24 kHz PCM).

Pure stdlib on purpose: the bridge's dependency set (see pyproject) has no numpy/scipy.
The mu-law codec mirrors, formula for formula, the reference codec the plugin already
ships in ``bridge/webpage.py`` (CODEC_JS), so the browser page and this connector agree
bit for bit on decode and on encode of in-range samples. Resampling mirrors the page's
streaming area-average downsampler; upsampling is linear interpolation.
"""
from __future__ import annotations

import math
from array import array

_BIAS = 0x84
_CLIP = 32635

FRAME_SAMPLES_8K = 160  # 20 ms at 8 kHz, the Twilio Media Streams frame


def lin2ulaw(s: int) -> int:
    """One int16 PCM sample -> one mu-law byte (same algorithm as webpage.py CODEC_JS)."""
    if s > 32767:
        s = 32767
    elif s < -32768:
        s = -32768
    sign = 0x80 if s < 0 else 0
    if sign:
        s = -s
    if s > _CLIP:
        s = _CLIP
    s += _BIAS
    exp = 7
    mask = 0x4000
    while (s & mask) == 0 and exp > 0:
        exp -= 1
        mask >>= 1
    mant = (s >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | mant)) & 0xFF


def ulaw2lin(u: int) -> int:
    """One mu-law byte -> int16 PCM sample (same algorithm as webpage.py CODEC_JS)."""
    u = ~u & 0xFF
    sign = u & 0x80
    exp = (u >> 4) & 7
    mant = u & 15
    s = (((mant << 3) + _BIAS) << exp) - _BIAS
    return -s if sign else s


_ULAW_TABLE = [ulaw2lin(i) for i in range(256)]


def decode_mulaw(data: bytes) -> array:
    """mu-law bytes -> int16 PCM samples (array('h'))."""
    return array("h", (_ULAW_TABLE[b] for b in data))


def encode_mulaw(pcm: array) -> bytes:
    """int16 PCM samples -> mu-law bytes."""
    return bytes(lin2ulaw(int(s)) for s in pcm)


class Resampler:
    """Streaming resampler between arbitrary rates.

    Downsampling (out < in) is area-averaging, like the web page's Downsampler: each
    output sample is the mean of the input span it covers, which is also its
    anti-alias filter. Upsampling is linear interpolation. State is kept between
    pushes so chunk boundaries never click or drift: the total number of output
    samples for N input samples is always round(N * out_rate / in_rate) up to the
    fractional carry.
    """

    def __init__(self, in_rate: int, out_rate: int) -> None:
        if in_rate <= 0 or out_rate <= 0:
            raise ValueError("rates must be positive")
        self.in_rate = in_rate
        self.out_rate = out_rate
        self.ratio = in_rate / out_rate  # input samples per output sample
        # area-average state
        self._phase = 0.0  # input consumed inside the current output sample
        self._acc = 0.0
        # linear-interp state
        self._prev: float | None = None  # last input sample of the previous push
        self._pos = 0.0  # fractional read position (in input samples) of next output

    def push(self, pcm: array) -> array:
        if self.in_rate == self.out_rate:
            return array("h", pcm)
        if self.ratio > 1.0:
            return self._down(pcm)
        if self.ratio < 1.0:
            return self._up(pcm)
        return array("h", pcm)

    def _down(self, pcm: array) -> array:
        out = array("h")
        ratio, phase, acc = self.ratio, self._phase, self._acc
        for x in pcm:
            rem = 1.0
            while rem > 1e-9:
                need = ratio - phase
                if rem >= need:
                    acc += x * need
                    out.append(int(round(acc / ratio)))
                    acc = 0.0
                    phase = 0.0
                    rem -= need
                else:
                    acc += x * rem
                    phase += rem
                    rem = 0.0
        self._phase, self._acc = phase, acc
        return out

    def _up(self, pcm: array) -> array:
        out = array("h")
        if not len(pcm):
            return out
        samples = [float(v) for v in pcm]
        n = len(samples)
        ratio = self.ratio
        pos = self._pos  # position of the next output, relative to this push's start

        def at(j: int) -> float | None:
            if j == -1:
                return self._prev
            if 0 <= j < n:
                return samples[j]
            return None

        while True:
            i0 = math.floor(pos)
            frac = pos - i0
            a = at(i0)
            if a is None:
                break
            b = at(i0 + 1)
            if b is None:
                if frac == 0.0:  # output lands exactly on the last sample we hold
                    out.append(int(round(a)))
                    pos += ratio
                    continue
                break  # needs the next push's first sample: defer
            out.append(int(round(a + (b - a) * frac)))
            pos += ratio
        self._pos = pos - n
        self._prev = samples[-1]
        return out


class MulawFramer:
    """Collects 8 kHz int16 PCM into 160-sample (20 ms) mu-law frames."""

    def __init__(self) -> None:
        self._buf = array("h")

    def push(self, pcm8: array) -> list[bytes]:
        self._buf.extend(pcm8)
        frames: list[bytes] = []
        while len(self._buf) >= FRAME_SAMPLES_8K:
            frames.append(encode_mulaw(self._buf[:FRAME_SAMPLES_8K]))
            del self._buf[:FRAME_SAMPLES_8K]
        return frames

    def flush(self) -> list[bytes]:
        """Pad the tail with mu-law silence (0xFF decodes to 0) and emit the last frame."""
        if not self._buf:
            return []
        pad = FRAME_SAMPLES_8K - len(self._buf)
        frame = encode_mulaw(self._buf) + b"\xff" * pad
        self._buf = array("h")
        return [frame]
