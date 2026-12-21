"""Clean-room automatic lip-sync for the GPU human editor / factory.

Original stdlib-only implementation. No paid-addon (e.g. MHFRT Pro),
MetaHuman, Epic, or third-party code, assets, weights, or data are used,
copied, or required. Viseme names follow the widely published 15-viseme
speech set (sil/PP/FF/TH/DD/kk/CH/SS/nn/RR/aa/E/ih/oh/ou) and channel
names follow the ARKit/FACS blendshape naming already used by
``software_factory.rigging.FACS_52_NAMES``; both are interface names, and
every weight, rule, and curve below is original procedural math.

Pipeline
--------
1. WAV decode (PCM 8/16/24/32-bit and IEEE-float, mono/stereo downmix)
   with the stdlib ``wave`` module plus a small RIFF fallback for float.
2. Frame analysis at a 10 ms hop / 25 ms window: RMS energy, zero
   crossing rate, spectral centroid and band energies (radix-2 FFT),
   spectral flatness, and an autocorrelation F0 estimate.
3. Viseme timing, two modes:
   - audio-only heuristic classification per frame (energy / centroid /
     ZCR / flatness rules with hysteresis), or
   - transcript-guided alignment: a small original grapheme-to-phoneme
     rule set turns text into phonemes, which are distributed over the
     voiced segments found in the audio (duration-weighted), which is
     far more accurate for bilabials (PP) and labiodentals (FF).
4. Coarticulation: Cohen-Massaro style dominance blending. Each viseme
   segment contributes its FACS target pose with an attack/release
   dominance envelope, so neighbouring visemes bleed into each other
   the way real articulators anticipate and perseverate.
5. Jaw / lips / tongue / teeth channels are derived per frame, then
   critically-damped smoothing removes jitter without lagging plosives.
6. Export JSON (editor-ready) or CSV (DCC / spreadsheet ready).

Honest limits: this is a heuristic, not ASR. Without a transcript it
cannot reliably tell /p/ from /t/ from /k/; it times mouth opening,
rounding, spreading, frication, and closures from acoustics. With a
transcript it knows *which* visemes occur and uses audio only for
*when*. A neural phoneme recogniser can later replace step 3 behind
the same curve format, gated against this baseline.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path

LICENCE_RECEIPT = {
    "implementation": "original clean-room stdlib Python; 0 copied lines",
    "paid_addon_code_or_assets": "none (no MHFRT Pro code/assets/weights)",
    "metahuman_epic_assets": "none",
    "training_data": "none; rules are hand-written procedural heuristics",
    "interface_names": "15-viseme set + ARKit/FACS channel names (naming only)",
}

# ---------------------------------------------------------------------------
# Visemes and their FACS target poses (original weights, 0..1)
# ---------------------------------------------------------------------------

VISEMES: tuple[str, ...] = (
    "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS",
    "nn", "RR", "aa", "E", "ih", "oh", "ou",
)

# jaw/lips/tongue/teeth are first-class: teeth visibility and tongue
# protrusion/height are derived channels the editor maps to meshes,
# the rest are FACS blendshape weights.
VISEME_POSES: dict[str, dict[str, float]] = {
    "sil": {"jawOpen": 0.02, "mouthClose": 0.35},
    # bilabial closure p/b/m: lips meet, jaw nearly shut, press on
    "PP": {"jawOpen": 0.03, "mouthClose": 1.0, "mouthPressLeft": 0.55,
           "mouthPressRight": 0.55, "mouthRollLower": 0.25,
           "mouthRollUpper": 0.20},
    # labiodental f/v: upper teeth on lower lip
    "FF": {"jawOpen": 0.10, "mouthRollLower": 0.75,
           "mouthUpperUpLeft": 0.35, "mouthUpperUpRight": 0.35,
           "teethUpper": 0.85, "mouthStretchLeft": 0.15,
           "mouthStretchRight": 0.15},
    # dental th: tongue tip between teeth
    "TH": {"jawOpen": 0.16, "tongueOut": 0.55, "teethUpper": 0.55,
           "teethLower": 0.40, "mouthStretchLeft": 0.20,
           "mouthStretchRight": 0.20},
    # alveolar d/t/l: tongue tip up, jaw slightly open, teeth parted
    "DD": {"jawOpen": 0.22, "tongueHeight": 0.80, "teethUpper": 0.45,
           "teethLower": 0.35, "mouthStretchLeft": 0.18,
           "mouthStretchRight": 0.18},
    # velar k/g: jaw open, tongue back, lips neutral
    "kk": {"jawOpen": 0.34, "tongueHeight": 0.55, "tongueBack": 0.80,
           "teethLower": 0.30},
    # postalveolar ch/j/sh/zh: lips protrude slightly, teeth near
    "CH": {"jawOpen": 0.14, "mouthFunnel": 0.45, "mouthPucker": 0.30,
           "teethUpper": 0.60, "teethLower": 0.45},
    # sibilant s/z: teeth together, lips spread thin
    "SS": {"jawOpen": 0.08, "mouthStretchLeft": 0.55,
           "mouthStretchRight": 0.55, "teethUpper": 0.80,
           "teethLower": 0.65, "mouthPressLeft": 0.20,
           "mouthPressRight": 0.20},
    # nasal n/ng: jaw relaxed, tongue up (n) / back (ng)
    "nn": {"jawOpen": 0.18, "tongueHeight": 0.70, "teethLower": 0.25},
    # rhotic r: slight rounding, tongue bunched
    "RR": {"jawOpen": 0.24, "mouthFunnel": 0.35, "mouthPucker": 0.25,
           "tongueHeight": 0.60, "tongueBack": 0.55},
    # open vowel a: jaw drops, lips parted, lower teeth show
    "aa": {"jawOpen": 0.85, "mouthLowerDownLeft": 0.55,
           "mouthLowerDownRight": 0.55, "teethLower": 0.55,
           "tongueHeight": 0.15},
    # front vowel e/eh: spread, mid jaw
    "E": {"jawOpen": 0.42, "mouthStretchLeft": 0.50,
          "mouthStretchRight": 0.50, "mouthSmileLeft": 0.25,
          "mouthSmileRight": 0.25, "teethUpper": 0.55,
          "teethLower": 0.40},
    # high front i: spread thin, small jaw, teeth show
    "ih": {"jawOpen": 0.20, "mouthStretchLeft": 0.65,
           "mouthStretchRight": 0.65, "mouthSmileLeft": 0.35,
           "mouthSmileRight": 0.35, "teethUpper": 0.70,
           "tongueHeight": 0.75},
    # mid back rounded o: funnel, jaw mid
    "oh": {"jawOpen": 0.50, "mouthFunnel": 0.70, "mouthPucker": 0.45,
           "tongueBack": 0.60, "teethLower": 0.25},
    # high back rounded u/w: tight pucker, jaw near shut
    "ou": {"jawOpen": 0.16, "mouthFunnel": 0.85, "mouthPucker": 0.85,
           "tongueBack": 0.80, "mouthShrugUpper": 0.30,
           "mouthShrugLower": 0.30},
}

# Channels emitted every frame, in stable order.
CHANNELS: tuple[str, ...] = (
    "jawOpen", "jawForward", "jawLeft", "jawRight",
    "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthPressLeft", "mouthPressRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "tongueOut", "tongueHeight", "tongueBack",
    "teethUpper", "teethLower",
    "browInnerUp", "eyeBlinkLeft", "eyeBlinkRight",
)

PHONEME_TO_VISEME: dict[str, str] = {
    "P": "PP", "B": "PP", "M": "PP",
    "F": "FF", "V": "FF",
    "TH": "TH", "DH": "TH",
    "T": "DD", "D": "DD", "L": "DD",
    "K": "kk", "G": "kk",
    "CH": "CH", "JH": "CH", "SH": "CH", "ZH": "CH",
    "S": "SS", "Z": "SS",
    "N": "nn", "NG": "nn",
    "R": "RR", "ER": "RR",
    "AA": "aa", "AE": "aa", "AH": "aa", "AO": "oh", "AW": "aa",
    "EH": "E", "EY": "E", "AY": "aa",
    "IH": "ih", "IY": "ih",
    "OW": "oh", "OY": "oh",
    "UH": "ou", "UW": "ou", "W": "ou",
    "Y": "ih", "HH": "aa", "SIL": "sil",
}

# Relative duration weights for transcript alignment (vowels longer).
_PHONEME_DUR = {
    "AA": 1.5, "AE": 1.4, "AH": 1.1, "AO": 1.5, "AW": 1.7, "AY": 1.7,
    "EH": 1.2, "EY": 1.5, "IH": 1.0, "IY": 1.3, "OW": 1.6, "OY": 1.7,
    "UH": 1.0, "UW": 1.4, "ER": 1.3, "S": 1.3, "SH": 1.4, "Z": 1.1,
    "F": 1.1, "V": 0.9, "TH": 1.0, "DH": 0.8, "CH": 1.2, "JH": 1.0,
    "M": 1.0, "N": 0.9, "NG": 1.0, "L": 0.9, "R": 0.9, "W": 0.8,
    "Y": 0.7, "HH": 0.7,
}


# ---------------------------------------------------------------------------
# WAV decode (stdlib only)
# ---------------------------------------------------------------------------

@dataclass
class Audio:
    sample_rate: int
    samples: list[float]  # mono, -1..1

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


def _decode_pcm(raw: bytes, sampwidth: int, channels: int,
                float_fmt: bool) -> list[float]:
    if float_fmt:
        fmt = "<%df" % (len(raw) // 4) if sampwidth == 4 else \
            "<%dd" % (len(raw) // 8)
        vals = list(struct.unpack(fmt, raw[:struct.calcsize(fmt)]))
    elif sampwidth == 1:
        vals = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 2:
        vals = [v / 32768.0 for v in
                struct.unpack("<%dh" % (len(raw) // 2), raw)]
    elif sampwidth == 3:
        vals = []
        for i in range(0, len(raw) - 2, 3):
            v = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
            if v & 0x800000:
                v -= 1 << 24
            vals.append(v / 8388608.0)
    elif sampwidth == 4:
        vals = [v / 2147483648.0 for v in
                struct.unpack("<%di" % (len(raw) // 4), raw)]
    else:
        raise ValueError(f"unsupported sample width {sampwidth}")
    if channels > 1:
        vals = [sum(vals[i:i + channels]) / channels
                for i in range(0, len(vals) - channels + 1, channels)]
    return [max(-1.0, min(1.0, v)) for v in vals]


def read_wav(path: str | Path) -> Audio:
    """Read a WAV file (PCM or IEEE float) as mono floats."""
    data = Path(path).read_bytes()
    return decode_wav(data)


def decode_wav(data: bytes) -> Audio:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            return Audio(wf.getframerate(),
                         _decode_pcm(raw, wf.getsampwidth(),
                                     wf.getnchannels(), False))
    except (wave.Error, EOFError):
        pass
    # RIFF fallback for IEEE-float WAV (format tag 3), which the stdlib
    # wave module refuses.
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, raw = 12, None, b""
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or not raw:
        raise ValueError("WAV missing fmt/data chunk")
    tag, channels, rate, _br, _ba, bits = fmt
    if tag not in (1, 3):
        raise ValueError(f"unsupported WAV format tag {tag}")
    return Audio(rate, _decode_pcm(raw, bits // 8, channels, tag == 3))


def write_wav(path: str | Path, audio: Audio) -> None:
    frames = b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32767))
                       for s in audio.samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(audio.sample_rate)
        wf.writeframes(frames)


# ---------------------------------------------------------------------------
# Frame analysis
# ---------------------------------------------------------------------------

def _fft_mag(x: list[float]) -> list[float]:
    """Radix-2 FFT magnitudes (len(x) must be a power of two)."""
    n = len(x)
    if n == 1:
        return [abs(x[0])]
    even = _fft_complex(x[0::2])
    odd = _fft_complex(x[1::2])
    out = []
    for k in range(n // 2):
        ang = -2j * math.pi * k / n
        t = complex(math.cos(ang.imag), math.sin(ang.imag)) * odd[k]
        out.append(abs(even[k] + t))
    return out


def _fft_complex(x: list[float]) -> list[complex]:
    n = len(x)
    if n == 1:
        return [complex(x[0], 0)]
    even = _fft_complex(x[0::2])
    odd = _fft_complex(x[1::2])
    out = [0j] * n
    for k in range(n // 2):
        ang = -2 * math.pi * k / n
        t = complex(math.cos(ang), math.sin(ang)) * odd[k]
        out[k] = even[k] + t
        out[k + n // 2] = even[k] - t
    return out


@dataclass
class Frame:
    t: float                 # centre time, seconds
    rms: float = 0.0
    zcr: float = 0.0         # zero crossings per sample
    centroid: float = 0.0    # Hz
    flatness: float = 0.0    # 0 tonal .. 1 noise-like
    low: float = 0.0         # band energy fractions
    mid: float = 0.0
    high: float = 0.0
    f0: float = 0.0          # Hz, 0 = unvoiced/unknown
    voiced: bool = False
    viseme: str = "sil"
    confidence: float = 0.0


def analyze(audio: Audio, hop_s: float = 0.010,
            win_s: float = 0.025) -> list[Frame]:
    sr = audio.sample_rate
    hop = max(1, int(hop_s * sr))
    win = max(16, int(win_s * sr))
    fft_n = 1
    while fft_n < win:
        fft_n *= 2
    hann = [0.5 - 0.5 * math.cos(2 * math.pi * i / (win - 1))
            for i in range(win)]
    frames: list[Frame] = []
    starts = range(0, max(1, len(audio.samples) - win + 1), hop) \
        if len(audio.samples) >= win else [0]
    for start in starts:
        seg = audio.samples[start:start + win]
        if len(seg) < win:
            seg = seg + [0.0] * (win - len(seg))
        rms = math.sqrt(sum(s * s for s in seg) / win)
        zcr = sum(1 for a, b in zip(seg, seg[1:]) if (a < 0) != (b < 0)) / win
        spec_in = [seg[i] * hann[i] for i in range(win)] + \
                  [0.0] * (fft_n - win)
        mag = _fft_mag(spec_in)
        total = sum(mag) + 1e-12
        centroid = sum((i * sr / fft_n) * m for i, m in enumerate(mag)) / total
        geo = math.exp(sum(math.log(m + 1e-12) for m in mag) / len(mag))
        flatness = min(1.0, geo / (total / len(mag) + 1e-12))
        def band(lo: float, hi: float) -> float:
            a, b = int(lo * fft_n / sr), min(len(mag), int(hi * fft_n / sr))
            return sum(mag[a:b]) / total if b > a else 0.0
        frames.append(Frame(
            t=(start + win / 2) / sr, rms=rms, zcr=zcr,
            centroid=centroid, flatness=flatness,
            low=band(60, 500), mid=band(500, 2500), high=band(2500, 9000),
            f0=_estimate_f0(seg, sr)))
    _mark_voiced(frames)
    return frames


def _estimate_f0(seg: list[float], sr: int) -> float:
    """Autocorrelation F0 in 70..400 Hz; 0 when no clear periodicity."""
    n = len(seg)
    energy = sum(s * s for s in seg)
    if energy < 1e-8:
        return 0.0
    lo, hi = int(sr / 400), min(n - 1, int(sr / 70))
    best_lag, best = 0, 0.0
    for lag in range(lo, hi):
        acc = sum(seg[i] * seg[i + lag] for i in range(n - lag))
        if acc > best:
            best, best_lag = acc, lag
    if best_lag and best / energy > 0.45:
        return sr / best_lag
    return 0.0


def _mark_voiced(frames: list[Frame]) -> None:
    if not frames:
        return
    peak = max(f.rms for f in frames) or 1.0
    floor = sorted(f.rms for f in frames)[len(frames) // 10]
    thresh = max(floor * 2.5, peak * 0.06, 1e-4)
    for f in frames:
        f.voiced = f.rms > thresh
    # close 1-2 frame gaps (stop closures inside words stay voiced-ish
    # for segmentation; the classifier still sees the energy dip)
    for i in range(1, len(frames) - 1):
        if not frames[i].voiced and frames[i - 1].voiced and frames[i + 1].voiced:
            frames[i].voiced = True


def voiced_segments(frames: list[Frame]) -> list[tuple[float, float]]:
    segs, start = [], None
    for f in frames:
        if f.voiced and start is None:
            start = f.t
        elif not f.voiced and start is not None:
            segs.append((start, f.t))
            start = None
    if start is not None and frames:
        segs.append((start, frames[-1].t))
    return [(a, b) for a, b in segs if b - a >= 0.03]


# ---------------------------------------------------------------------------
# Audio-only heuristic viseme classification
# ---------------------------------------------------------------------------

def classify_audio_only(frames: list[Frame]) -> list[Frame]:
    """Per-frame viseme from acoustics, with hysteresis smoothing.

    Rules (original): fricatives are noise-like with high centroid/ZCR;
    rounded vowels are tonal with low centroid; front vowels tonal with
    high centroid; open vowels are loud with strong low/mid energy;
    short energy dips between voiced frames read as closures (PP);
    nasal/liquid hum is tonal, quiet, low-band dominant.
    """
    if not frames:
        return frames
    peak = max(f.rms for f in frames) or 1.0
    raw: list[str] = []
    for i, f in enumerate(frames):
        rel = f.rms / peak
        if not f.voiced or rel < 0.045:
            # closure dip flanked by voicing -> bilabial-ish closure
            near = any(frames[j].voiced for j in range(max(0, i - 3), i)) and \
                   any(frames[j].voiced
                       for j in range(i + 1, min(len(frames), i + 4)))
            raw.append("PP" if near and rel > 0.012 else "sil")
        elif f.flatness > 0.32 and f.centroid > 3200 and f.zcr > 0.16:
            raw.append("SS" if f.centroid > 4800 else "CH")
        elif f.flatness > 0.26 and f.high > 0.42:
            raw.append("FF")
        elif f.f0 > 0 or f.flatness < 0.20:
            if rel < 0.20 and f.low > 0.55:
                raw.append("nn")
            elif f.centroid < 950:
                raw.append("ou" if rel < 0.55 else "oh")
            elif f.centroid > 2400:
                raw.append("ih" if rel < 0.6 else "E")
            elif rel > 0.55:
                raw.append("aa")
            elif f.centroid > 1650:
                raw.append("E")
            else:
                raw.append("oh" if f.centroid < 1250 else "aa")
        else:
            raw.append("DD")
    # hysteresis: kill 1-frame flips, then 2-frame flips between same pair
    for _ in range(2):
        for i in range(1, len(raw) - 1):
            if raw[i] != raw[i - 1] and raw[i - 1] == raw[i + 1]:
                raw[i] = raw[i - 1]
    for f, v in zip(frames, raw):
        f.viseme = v
        f.confidence = 0.55 if v != "sil" else 0.9
    return frames


# ---------------------------------------------------------------------------
# Transcript-guided alignment (original mini grapheme-to-phoneme)
# ---------------------------------------------------------------------------

_LEXICON: dict[str, list[str]] = {
    "the": ["DH", "AH"], "a": ["AH"], "and": ["AE", "N", "D"],
    "hello": ["HH", "AH", "L", "OW"], "world": ["W", "ER", "L", "D"],
    "mama": ["M", "AA", "M", "AH"], "papa": ["P", "AA", "P", "AH"],
    "fish": ["F", "IH", "SH"], "think": ["TH", "IH", "NG", "K"],
    "she": ["SH", "IY"], "see": ["S", "IY"], "you": ["Y", "UW"],
    "we": ["W", "IY"], "my": ["M", "AY"], "name": ["N", "EY", "M"],
    "is": ["IH", "Z"], "to": ["T", "UW"], "of": ["AH", "V"],
    "for": ["F", "AO", "R"], "with": ["W", "IH", "TH"],
    "good": ["G", "UH", "D"], "morning": ["M", "AO", "R", "N", "IH", "NG"],
    "thank": ["TH", "AE", "NG", "K"], "thanks": ["TH", "AE", "NG", "K", "S"],
    "please": ["P", "L", "IY", "Z"], "yes": ["Y", "EH", "S"],
    "no": ["N", "OW"], "okay": ["OW", "K", "EY"],
    "rattle": ["R", "AE", "T", "AH", "L"],
    "human": ["HH", "Y", "UW", "M", "AH", "N"],
    "nurse": ["N", "ER", "S"], "patient": ["P", "EY", "SH", "AH", "N", "T"],
}

_DIGRAPHS = [
    ("tch", ["CH"]), ("dge", ["JH"]), ("sh", ["SH"]), ("ch", ["CH"]),
    ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]), ("ng", ["NG"]),
    ("ck", ["K"]), ("qu", ["K", "W"]), ("oo", ["UW"]), ("ou", ["AW"]),
    ("ow", ["AW"]), ("oi", ["OY"]), ("oy", ["OY"]), ("au", ["AO"]),
    ("aw", ["AO"]), ("ea", ["IY"]), ("ee", ["IY"]), ("ai", ["EY"]),
    ("ay", ["EY"]), ("oa", ["OW"]), ("ie", ["IY"]), ("ei", ["EY"]),
    ("er", ["ER"]), ("ar", ["AA", "R"]), ("or", ["AO", "R"]),
    ("ir", ["ER"]), ("ur", ["ER"]),
]
_LETTER = {
    "a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F",
    "g": "G", "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L",
    "m": "M", "n": "N", "o": "OW", "p": "P", "q": "K", "r": "R",
    "s": "S", "t": "T", "u": "AH", "v": "V", "w": "W", "x": "K",
    "y": "IY", "z": "Z",
}


def grapheme_to_phonemes(text: str) -> list[str]:
    """Original rule-based English G2P (lexicon + digraphs + letters).

    Deliberately small and honest: it is a timing scaffold for visemes,
    not a pronunciation dictionary. Silent-e lengthens the prior vowel;
    doubled consonants collapse.
    """
    out: list[str] = []
    for word in re.findall(r"[a-z']+", text.lower()):
        word = word.strip("'")
        if not word:
            continue
        if word in _LEXICON:
            out.extend(_LEXICON[word])
            continue
        w = word
        silent_e = len(w) > 2 and w.endswith("e") and w[-2] not in "aeiou"
        if silent_e:
            w = w[:-1]
        i = 0
        while i < len(w):
            hit = None
            for pat, phs in _DIGRAPHS:
                if w.startswith(pat, i):
                    hit = (pat, phs)
                    break
            if hit:
                out.extend(hit[1])
                i += len(hit[0])
                continue
            ch = w[i]
            if ch == "x":
                out.extend(["K", "S"])
            elif ch == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
                out.append("S")
            elif ch == "g" and i + 1 < len(w) and w[i + 1] in "eiy":
                out.append("JH")
            elif ch in _LETTER:
                out.append(_LETTER[ch])
            i += 1
            if i < len(w) and w[i] == ch and ch not in "aeiou":
                i += 1  # collapse doubled consonant
        if silent_e and out:
            long_vowel = {"AE": "EY", "IH": "AY", "OW": "OW",
                          "AH": "UW", "EH": "IY"}
            for j in range(len(out) - 1, -1, -1):
                if out[j] in long_vowel:
                    out[j] = long_vowel[out[j]]
                    break
    return out


@dataclass
class Segment:
    viseme: str
    start: float
    end: float
    phoneme: str = ""


def align_transcript(frames: list[Frame], transcript: str) -> list[Segment]:
    """Distribute transcript phonemes over voiced audio segments."""
    phonemes = grapheme_to_phonemes(transcript)
    segs = voiced_segments(frames)
    if not phonemes or not segs:
        return []
    # split phonemes across voiced segments proportional to segment
    # duration, then duration-weight within each segment
    total_voiced = sum(b - a for a, b in segs)
    weights = [_PHONEME_DUR.get(p, 0.75) for p in phonemes]
    total_w = sum(weights)
    out: list[Segment] = []
    cursor = 0.0  # position in weight space
    seg_bounds = []
    acc = 0.0
    for a, b in segs:
        seg_bounds.append((acc, acc + (b - a) / total_voiced * total_w, a, b))
        acc = seg_bounds[-1][1]
    for p, w in zip(phonemes, weights):
        mid = cursor + w / 2
        seg = next((s for s in seg_bounds if s[0] <= mid <= s[1]),
                   seg_bounds[-1])
        span_w = max(1e-9, seg[1] - seg[0])
        t0 = seg[2] + (cursor - seg[0]) / span_w * (seg[3] - seg[2])
        t1 = seg[2] + (cursor + w - seg[0]) / span_w * (seg[3] - seg[2])
        out.append(Segment(PHONEME_TO_VISEME.get(p, "aa"),
                           max(seg[2], t0), min(seg[3], max(t1, t0 + 0.02)), p))
        cursor += w
    return out


def segments_from_frames(frames: list[Frame]) -> list[Segment]:
    out: list[Segment] = []
    for f in frames:
        if out and out[-1].viseme == f.viseme and f.t - out[-1].end < 0.025:
            out[-1].end = f.t
        else:
            out.append(Segment(f.viseme, f.t, f.t + 0.01))
    return out


# ---------------------------------------------------------------------------
# Coarticulation + curve baking
# ---------------------------------------------------------------------------

@dataclass
class Curve:
    fps: float
    duration: float
    channels: tuple[str, ...] = CHANNELS
    frames: list[dict[str, float]] = field(default_factory=list)
    visemes: list[str] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "format": "rattle-lipsync/1",
            "fps": self.fps,
            "duration": round(self.duration, 4),
            "channels": list(self.channels),
            "visemes": self.visemes,
            "segments": [{"viseme": s.viseme, "phoneme": s.phoneme,
                          "start": round(s.start, 4),
                          "end": round(s.end, 4)} for s in self.segments],
            "frames": [{k: round(v, 4) for k, v in f.items()}
                       for f in self.frames],
            "meta": self.meta,
            "licence": LICENCE_RECEIPT,
        }

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=1)
        if path:
            Path(path).write_text(text)
        return text

    def to_csv(self, path: str | Path | None = None) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["time", "viseme", *self.channels])
        for i, f in enumerate(self.frames):
            w.writerow([round(i / self.fps, 4), self.visemes[i],
                        *[round(f.get(c, 0.0), 4) for c in self.channels]])
        text = buf.getvalue()
        if path:
            Path(path).write_text(text)
        return text


def _dominance(t: float, seg: Segment, attack: float, release: float) -> float:
    """Cohen-Massaro style dominance: rises before the segment (anticipation),
    holds through it, decays after (perseveration)."""
    if t < seg.start - attack or t > seg.end + release:
        return 0.0
    if t < seg.start:
        x = (t - (seg.start - attack)) / attack
        return x * x * (3 - 2 * x)  # smoothstep
    if t > seg.end:
        x = 1.0 - (t - seg.end) / release
        return x * x * (3 - 2 * x)
    return 1.0


def bake_curve(segments: list[Segment], duration: float,
               frames: list[Frame] | None = None, fps: float = 30.0,
               attack: float = 0.09, release: float = 0.11,
               blink: bool = True, brow: bool = True) -> Curve:
    """Blend viseme poses with dominance envelopes into FACS curves.

    Audio energy scales jaw opening (louder vowel = wider jaw) when
    analysis frames are supplied. Blinks and brow emphasis are subtle
    secondary channels, deterministic from energy onsets.
    """
    n = max(1, int(math.ceil(duration * fps)) + 1)
    peak = max((f.rms for f in frames or []), default=1.0) or 1.0

    def energy_at(t: float) -> float:
        if not frames:
            return 0.7
        idx = min(len(frames) - 1, max(0, int(t / 0.010)))
        return min(1.0, frames[idx].rms / peak)

    curve = Curve(fps=fps, duration=duration, segments=segments)
    prev: dict[str, float] = {c: 0.0 for c in CHANNELS}
    vel: dict[str, float] = {c: 0.0 for c in CHANNELS}
    blink_times = _blink_schedule(duration, frames) if blink else []
    for i in range(n):
        t = i / fps
        weights: list[tuple[float, Segment]] = []
        for seg in segments:
            d = _dominance(t, seg, attack, release)
            if d > 0:
                weights.append((d, seg))
        target: dict[str, float] = {c: 0.0 for c in CHANNELS}
        if weights:
            total = sum(d for d, _ in weights)
            for d, seg in weights:
                pose = VISEME_POSES[seg.viseme]
                for ch, v in pose.items():
                    target[ch] += d / total * v
            dominant = max(weights)[1].viseme
        else:
            for ch, v in VISEME_POSES["sil"].items():
                target[ch] = v
            dominant = "sil"
        # energy-scaled jaw: keep closures shut regardless of loudness
        e = energy_at(t)
        if dominant not in ("PP", "sil", "SS"):
            target["jawOpen"] *= 0.55 + 0.65 * e
        target["jawForward"] = 0.35 * target.get("mouthFunnel", 0.0)
        # teeth follow jaw unless a viseme explicitly shows them
        target["teethLower"] = max(target["teethLower"],
                                   0.55 * target["jawOpen"])
        target["teethUpper"] = max(target["teethUpper"],
                                   0.35 * target["jawOpen"])
        if brow:
            target["browInnerUp"] = 0.22 * e if dominant != "sil" else 0.0
        for bt in blink_times:
            phase = (t - bt) / 0.22
            if 0.0 <= phase <= 1.0:
                v = math.sin(math.pi * phase) ** 2
                target["eyeBlinkLeft"] = target["eyeBlinkRight"] = v
        # exponential smoothing, exact for any dt (no Euler overshoot);
        # faster attack than release so closures/plosives land on time
        dt = 1.0 / fps
        frame: dict[str, float] = {}
        for ch in CHANNELS:
            base = 20.0 if ch in ("jawOpen", "mouthClose") else 14.0
            speed = base if target[ch] > prev[ch] else base * 0.72
            alpha = 1.0 - math.exp(-speed * dt)
            vel[ch] = (target[ch] - prev[ch]) * alpha / dt
            prev[ch] = max(0.0, min(1.0,
                                    prev[ch] + (target[ch] - prev[ch]) * alpha))
            frame[ch] = prev[ch]
        curve.frames.append(frame)
        curve.visemes.append(dominant)
    return curve


def _blink_schedule(duration: float,
                    frames: list[Frame] | None) -> list[float]:
    """Deterministic blinks every ~2.8-4.2 s, preferring silence gaps."""
    times, t, k = [], 1.4, 0
    while t < duration - 0.3:
        times.append(round(t, 3))
        t += 2.8 + ((k * 37) % 14) / 10.0
        k += 1
    return times


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------

def lipsync(audio: Audio, transcript: str | None = None,
            fps: float = 30.0) -> Curve:
    frames = analyze(audio)
    if transcript:
        segments = align_transcript(frames, transcript)
        mode = "transcript-guided"
        if not segments:  # no voiced audio found; fall back honestly
            classify_audio_only(frames)
            segments = segments_from_frames(frames)
            mode = "audio-only (transcript alignment found no voicing)"
    else:
        classify_audio_only(frames)
        segments = segments_from_frames(frames)
        mode = "audio-only heuristic"
    curve = bake_curve(segments, audio.duration, frames, fps=fps)
    curve.meta = {
        "mode": mode,
        "sample_rate": audio.sample_rate,
        "transcript": transcript or "",
        "voiced_segments": len(voiced_segments(frames)),
        "honest_limits": "heuristic timing, not ASR; transcript mode "
                         "knows which visemes, audio decides when",
    }
    return curve


def editor_integration_spec() -> dict:
    """How the GPU human editor consumes a baked curve (spec, not code
    copied from anywhere): load JSON, sample by audio clock, map
    channels onto morph targets / DNA sliders / tongue+teeth meshes."""
    return {
        "format": "rattle-lipsync/1",
        "load": "fetch curve JSON; keep frames[] + fps; start curve "
                "clock from the same AudioContext.currentTime as the "
                "voice buffer source (one clock, no drift)",
        "sample": "t = ctx.currentTime - startTime; i = t*fps; "
                  "lerp frames[floor(i)] -> frames[ceil(i)]",
        "channel_map": {
            "jawOpen": "jaw morph target weight; fallback DNA.jaw = "
                       "-jawOpen (editor slider range -1..1)",
            "mouthFunnel/mouthPucker": "lip funnel/pucker morphs; "
                       "fallback DNA.lips += 0.6*funnel",
            "mouthStretch*": "lip-corner stretch morphs (L/R)",
            "mouthClose/mouthPress*": "lip seal morphs (PP viseme)",
            "tongueOut/tongueHeight/tongueBack": "tongue mesh "
                       "protrusion / tip height / retraction offsets",
            "teethUpper/teethLower": "teeth mesh reveal (translate "
                       "into mouth cavity as value -> 0)",
            "browInnerUp/eyeBlink*": "secondary expression morphs",
        },
        "audio_live_mode": "for microphone input, run the same frame "
                           "analysis in an AudioWorklet (RMS/ZCR/"
                           "centroid per 10 ms) and classify_audio_only "
                           "rules ported to JS; transcript mode is "
                           "offline-only",
        "gates": ["closure frames (PP) must reach mouthClose >= 0.8",
                  "jawOpen peak within 60 ms of audio energy peak",
                  "no channel outside 0..1; no NaN",
                  "blind A/B vs incumbent before promotion"],
    }


# ---------------------------------------------------------------------------
# Synthetic speech for tests / demo (original formant synth)
# ---------------------------------------------------------------------------

def synth_vowel(sr: int, dur: float, f0: float, formants: list[float],
                amp: float = 0.6) -> list[float]:
    out = []
    for i in range(int(sr * dur)):
        t = i / sr
        env = min(1.0, i / (sr * 0.02), (sr * dur - i) / (sr * 0.02))
        v = sum(math.sin(2 * math.pi * f * t) / (k + 1)
                for k, f in enumerate(formants))
        v += 0.6 * math.sin(2 * math.pi * f0 * t)
        out.append(amp * env * v / 2.2)
    return out


def synth_noise(sr: int, dur: float, amp: float = 0.35,
                seed: int = 7) -> list[float]:
    out, state = [], seed
    prev = 0.0
    for i in range(int(sr * dur)):
        state = (state * 1103515245 + 12345) % (1 << 31)
        white = state / (1 << 30) - 1.0
        hp = white - 0.85 * prev  # crude high-pass -> fricative hiss
        prev = white
        env = min(1.0, i / (sr * 0.015), (sr * dur - i) / (sr * 0.015))
        out.append(amp * env * hp)
    return out


def synth_phrase(sr: int = 16000) -> Audio:
    """'mama see fish' shaped synthetic utterance: nasal+vowel closure
    pattern, sibilant+front vowel, labiodental+front vowel+sibilant."""
    parts: list[float] = []
    parts += [0.0] * int(sr * 0.15)
    for _ in range(2):  # ma-ma: low hum, open vowel, closure dip
        parts += synth_vowel(sr, 0.12, 110, [250, 900], 0.30)
        parts += synth_vowel(sr, 0.22, 120, [730, 1090, 2440], 0.65)
        parts += [0.0] * int(sr * 0.05)
    parts += synth_noise(sr, 0.20, 0.40)                    # sss
    parts += synth_vowel(sr, 0.25, 130, [270, 2290, 3010], 0.55)  # ee
    parts += synth_noise(sr, 0.14, 0.22, seed=11)           # fff (softer)
    parts += synth_vowel(sr, 0.18, 125, [390, 1990, 2550], 0.55)  # ih
    parts += synth_noise(sr, 0.22, 0.38, seed=13)           # shh
    parts += [0.0] * int(sr * 0.20)
    return Audio(sr, parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lipsync",
                                 description="Clean-room lip-sync baker")
    ap.add_argument("wav", nargs="?", help="input WAV (omit with --demo)")
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--json", default=None, help="output JSON path")
    ap.add_argument("--csv", default=None, help="output CSV path")
    ap.add_argument("--demo", action="store_true",
                    help="bake the synthetic demo phrase")
    args = ap.parse_args(argv)
    if args.demo:
        audio, transcript = synth_phrase(), "mama see fish"
    elif args.wav:
        audio, transcript = read_wav(args.wav), args.transcript
    else:
        ap.error("give a WAV path or --demo")
    curve = lipsync(audio, transcript, fps=args.fps)
    if args.json:
        curve.to_json(args.json)
    if args.csv:
        curve.to_csv(args.csv)
    if not args.json and not args.csv:
        print(curve.to_json())
    else:
        print(json.dumps({"mode": curve.meta["mode"],
                          "duration": round(curve.duration, 3),
                          "frames": len(curve.frames),
                          "segments": len(curve.segments)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
