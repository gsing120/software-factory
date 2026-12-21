"""Tone + rhythm delivery scorer for speaking on camera.

Sentence-rhythm doctrine (paraphrased, attributed to Gin Lee /
Kallaway-style delivery advice in the brief): alternate long
building sentences with short inserts of five words or fewer.  The
long line carries the mechanism; the short line lands it and gives
the ear a reset.  All-long reads as a lecture, all-short as
fragments; the alternation is the rhythm.

Doctrine (paraphrased, attributed): a Robert McKeaveney reel on
speaking on camera lays out a five-step ladder.  Rushing reads as
bad delivery.  Controlled but flat reads as boring.  Deliberate
rhythm reads as good.  Tone variation layered on rhythm reads as
better.  Tone and rhythm working together is the top step.  This
module turns that ladder into measurable checks; it does not copy
the reel's wording beyond the short scale labels in the task brief.

Two modes, same scale:
- Script mode (pre-record): score the *planned* delivery from the
  text alone -- sentence-length variance (pace shape), punctuation
  pauses, emphasis-beat placement, hook/payoff beat marks.  This is
  the script checker gate before generation/recording.
- Audio mode (post-record): score a WAV take -- words-per-minute
  pace, pace variance across voiced segments, pause count/duration/
  placement, pitch (F0) contour range and resets, energy contour
  dynamic range, emphasis beats (energy+pitch peaks).  Reuses the
  lip-sync frame analysis; stdlib only, deterministic.

Profiles: ``ugc`` (faster, punchier, pause before payoff) and
``interview`` (slower, steadier, pauses at thought boundaries).
Neural proposes, deterministic gates verify: the scorer returns a
band plus per-dimension subscores and concrete fixes, never a bare
number.  It measures delivery shape, not charisma or truth.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "rattle-tone-rhythm/1"

# The ladder, worst to best (short labels from the brief).
SCALE = (
    ("bad_rushing", "Bad / Rushing"),
    ("boring_controlled", "Boring / Controlled"),
    ("good_rhythmic", "Good / Rhythmic"),
    ("better_tone_rhythm", "Better / Tone + Rhythm"),
    ("perfect", "Perfect"),
)

PROFILES: dict[str, dict[str, float]] = {
    # target pace wpm, acceptable band, pause rate per minute,
    # pitch range semitones, energy dynamic range dB
    "ugc": {"wpm": 165.0, "wpm_lo": 140.0, "wpm_hi": 195.0,
            "pauses_min": 6.0, "pitch_st": 7.0, "energy_db": 10.0},
    "interview": {"wpm": 140.0, "wpm_lo": 120.0, "wpm_hi": 165.0,
                  "pauses_min": 5.0, "pitch_st": 5.0, "energy_db": 8.0},
}

_EMPHASIS_WORDS = {
    "never", "always", "first", "stop", "wait", "but", "so", "now",
    "exactly", "actually", "real", "wrong", "right", "safe", "free",
    "proof", "trap", "mechanism", "remember", "listen", "look",
}
_FILLER = {"um", "uh", "like", "basically", "literally", "just",
           "actually", "you know", "sort of", "kind of"}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _cv(xs: Sequence[float]) -> float:
    """Coefficient of variation; 0 for empty/flat."""
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    if m == 0:
        return 0.0
    var = _mean([(x - m) ** 2 for x in xs])
    return math.sqrt(var) / abs(m)


def _band(score: float) -> tuple[str, str]:
    idx = 0 if score < 35 else 1 if score < 55 else 2 if score < 72 \
        else 3 if score < 88 else 4
    return SCALE[idx]


# ---------------------------------------------------------------------------
# Script mode: planned delivery from text
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Beat:
    line: str
    words: int
    pause_after_s: float      # planned pause from punctuation/beat mark
    emphasis: tuple[str, ...]  # words to hit harder
    delivery: str             # plain-language direction


def split_beats(script: str) -> list[Beat]:
    """Split a script into delivery beats with pause/emphasis marks.

    Explicit marks win: ``/`` short pause, ``//`` long pause,
    ``*word*`` or ALL-CAPS word = emphasis beat.  Otherwise
    punctuation implies pauses (comma 0.25s, period 0.5s,
    question/exclamation 0.6s, ellipsis 0.8s) and emphasis falls on
    numbers and doctrine keywords.
    """
    beats: list[Beat] = []
    parts = re.split(r"(//|/|\.\.\.|[.!?]+|,|;|:|—|--)", script)
    buf = ""
    for part in parts:
        if part in ("/", "//", "...") or re.fullmatch(r"[.!?]+|,|;|:|—|--", part or ""):
            text = buf.strip()
            buf = ""
            pause = {"/": 0.35, "//": 0.8, "...": 0.8, ",": 0.25,
                     ";": 0.35, ":": 0.4, "—": 0.4, "--": 0.4}.get(part, 0.5)
            if part and part[0] in "!?":
                pause = 0.6
            if not text:
                # Explicit mark after punctuation upgrades last pause.
                if beats and pause > beats[-1].pause_after_s:
                    last = beats[-1]
                    beats[-1] = Beat(last.line, last.words, pause,
                                     last.emphasis, last.delivery)
                continue
            beats.append(_make_beat(text, pause))
        else:
            buf += part
    if buf.strip():
        beats.append(_make_beat(buf.strip(), 0.5))
    return beats


def _make_beat(text: str, pause: float) -> Beat:
    words = re.findall(r"[A-Za-z0-9']+", text)
    emphasis = []
    for tok in re.findall(r"\*([^*]+)\*|\b([A-Z]{3,})\b", text):
        emphasis.append((tok[0] or tok[1]).lower())
    for w in words:
        lw = w.lower()
        if (lw in _EMPHASIS_WORDS or w.isdigit()) and lw not in emphasis:
            emphasis.append(lw)
    clean = text.replace("*", "")
    if len(words) <= 4:
        delivery = "short beat: land it, then pause"
    elif pause >= 0.8:
        delivery = "build, then hold the long pause"
    elif emphasis:
        delivery = "hit " + ", ".join(emphasis[:3]) + " harder, pitch up"
    else:
        delivery = "steady, conversational"
    return Beat(clean, len(words), pause, tuple(emphasis[:4]), delivery)


def score_script(script: str, profile: str = "ugc",
                 target_seconds: float | None = None) -> dict[str, Any]:
    """Pre-record gate: does the written script have rhythm + tone shape?"""
    prof = PROFILES[profile]
    beats = split_beats(script)
    words = sum(b.words for b in beats)
    if not beats or words == 0:
        return {"schema": SCHEMA, "mode": "script", "score": 0.0,
                "band": SCALE[0][0], "band_label": SCALE[0][1],
                "fixes": ["empty script"]}
    lengths = [float(b.words) for b in beats]
    pauses = [b.pause_after_s for b in beats]
    est_speech_s = words / prof["wpm"] * 60.0
    est_total_s = est_speech_s + sum(pauses)
    # Rhythm: varied beat lengths + real pauses, not metronome, not run-on.
    length_cv = _cv(lengths)
    rhythm = _clamp(length_cv / 0.55) * 0.6 + \
        _clamp(_mean(pauses) / 0.5) * 0.4
    if max(lengths) > 28:
        rhythm *= 0.7  # run-on beat: nowhere to breathe
    # Tone shape (planned): emphasis beats spread through the script.
    emph_beats = sum(1 for b in beats if b.emphasis)
    emph_density = emph_beats / len(beats)
    tone = _clamp(emph_density / 0.6)
    # Pace fit against the slot, when a slot is known.
    pace = 1.0
    fixes: list[str] = []
    if target_seconds:
        ratio = est_total_s / target_seconds
        pace = _clamp(1.0 - abs(ratio - 1.0) * 1.6)
        if ratio > 1.15:
            fixes.append("script runs long for the slot: cut words, "
                         "do not rush delivery")
        elif ratio < 0.8:
            fixes.append("script underfills the slot: add a beat or "
                         "lengthen pauses, do not drag")
    if length_cv < 0.25:
        fixes.append("beat lengths are metronome-flat: mix a short "
                     "punch line with longer builds")
    if _mean(pauses) < 0.3:
        fixes.append("almost no planned pauses: mark / before the "
                     "turn and // before the payoff")
    if emph_density < 0.3:
        fixes.append("few emphasis beats: mark the trap word, the "
                     "number and the payoff word")
    if max(lengths) > 28:
        fixes.append("a beat exceeds 28 words: split it at a comma "
                     "or slash")
    filler = sum(1 for w in re.findall(r"[a-z']+", script.lower())
                 if w in _FILLER)
    if filler > max(2, words // 40):
        fixes.append("filler words dilute tone: cut um/like/just")
    sent = sentence_rhythm(script)
    fixes.extend(f for f in sent["fixes"] if f not in fixes)
    score = round(100 * (0.35 * rhythm + 0.30 * tone + 0.15 * pace
                         + 0.20 * sent["score"] / 100.0), 1)
    band, label = _band(score)
    return {
        "schema": SCHEMA, "mode": "script", "profile": profile,
        "score": score, "band": band, "band_label": label,
        "words": words, "beats": len(beats),
        "estimated_seconds": round(est_total_s, 1),
        "dimensions": {"rhythm": round(rhythm, 3),
                       "tone_shape": round(tone, 3),
                       "pace_fit": round(pace, 3),
                       "beat_length_cv": round(length_cv, 3),
                       "mean_pause_s": round(_mean(pauses), 3),
                       "emphasis_beat_density": round(emph_density, 3),
                       "sentence_rhythm": sent["score"],
                       "short_density": sent["short_density"],
                       "alternation": sent["alternation"]},
        "sentence_rhythm": sent,
        "delivery_plan": [{"line": b.line, "words": b.words,
                           "pause_after_s": b.pause_after_s,
                           "emphasis": list(b.emphasis),
                           "delivery": b.delivery} for b in beats],
        "fixes": fixes,
        "gate": "pass" if score >= 55 else "rewrite before recording",
    }


# ---------------------------------------------------------------------------
# Sentence-length alternation: long build, short insert (<=5 words)
# ---------------------------------------------------------------------------

SHORT_MAX_WORDS = 5
LONG_MIN_WORDS = 12
_INSERT_POOL = ("That is the trap.", "Watch the mechanism.", "Now it clicks.",
                "That changes everything.", "Remember that line.",
                "Proof, not memorization.")


def split_sentences(script: str) -> list[str]:
    """Sentences for rhythm analysis; beat marks count as boundaries."""
    text = script.replace("//", ". ").replace("/", ". ")
    text = text.replace("*", "")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if re.search(r"[A-Za-z0-9]", p or "")]


def _sentence_words(sentence: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", sentence))


def sentence_rhythm(script: str) -> dict[str, Any]:
    """Long-short alternation checker with auto suggestions.

    Long = >=12 words (build), short insert = <=5 words (land it),
    medium in between.  Scores alternation (class changes), short
    density, and penalizes long streaks / fragment runs.  Suggestions
    name the exact sentence after which to insert a <=5-word line, or
    where to split an overlong sentence; suggested inserts are
    placeholders to rewrite in the creator's own words.
    """
    sentences = split_sentences(script)
    lengths = [_sentence_words(s) for s in sentences]
    if not lengths:
        return {"score": 0.0, "gate": False, "sentences": [],
                "lengths": [], "classes": [], "fixes": ["empty script"],
                "suggestions": [], "suggested_script": ""}
    classes = ["short" if n <= SHORT_MAX_WORDS else
               "long" if n >= LONG_MIN_WORDS else "medium"
               for n in lengths]
    n = len(lengths)
    shorts = classes.count("short")
    longs = classes.count("long")
    # Alternation: adjacent class changes, long<->short weighted most.
    changes = 0.0
    for a, b in zip(classes, classes[1:]):
        if {a, b} == {"long", "short"}:
            changes += 1.0
        elif a != b:
            changes += 0.5
    alternation = changes / (n - 1) if n > 1 else 0.0
    # Ideal short density: roughly one insert per 2-4 sentences.
    density = shorts / n
    density_s = _clamp(1.0 - abs(density - 0.3) / 0.3)
    # Streaks: 3+ long in a row lectures; 4+ short fragments.
    def max_streak(kind: str) -> int:
        best = run = 0
        for c in classes:
            run = run + 1 if c == kind else 0
            best = max(best, run)
        return best
    long_streak, short_streak = max_streak("long"), max_streak("short")
    streak_s = 1.0
    if long_streak >= 3:
        streak_s -= min(0.6, 0.2 * (long_streak - 2))
    if short_streak >= 4:
        streak_s -= min(0.6, 0.2 * (short_streak - 3))
    if max(lengths) > 32:
        streak_s -= 0.2
    score = round(100 * _clamp(0.45 * alternation + 0.3 * density_s
                               + 0.25 * _clamp(streak_s)), 1)
    fixes: list[str] = []
    suggestions: list[dict[str, Any]] = []
    pool = iter(_INSERT_POOL)
    # Auto-suggest an insert after every 2nd consecutive long sentence.
    run = 0
    for i, c in enumerate(classes):
        run = run + 1 if c == "long" else 0
        if run >= 2:
            insert = next(pool, "That is the point.")
            suggestions.append({
                "after_sentence": i, "action": "insert_short",
                "insert": insert, "insert_words": _sentence_words(insert),
                "why": "two long builds in a row; land a <=5-word "
                       "insert before the next build"})
            run = 0
    for i, (sent, words) in enumerate(zip(sentences, lengths)):
        if words > 32:
            suggestions.append({
                "after_sentence": i, "action": "split_long",
                "insert": "", "insert_words": 0,
                "why": f"sentence {i} is {words} words; split at a "
                       "conjunction and land a <=5-word insert "
                       "between the halves"})
    if shorts == 0 and n >= 3:
        fixes.append("no short inserts: add a <=5-word line after "
                     "every long build")
    if longs == 0 and n >= 3:
        fixes.append("no long builds: short inserts need a mechanism "
                     "sentence to land")
    if long_streak >= 3:
        fixes.append(f"{long_streak} long sentences in a row reads "
                     "as a lecture: break with short inserts")
    if short_streak >= 4:
        fixes.append(f"{short_streak} short fragments in a row: "
                     "merge some into one long build")
    if alternation < 0.4 and n >= 4:
        fixes.append("sentence lengths barely alternate: pattern "
                     "long, short, long, short")
    # Suggested script: original sentences with inserts applied.
    insert_after = {s["after_sentence"]: s["insert"]
                    for s in suggestions if s["action"] == "insert_short"}
    out: list[str] = []
    for i, sent in enumerate(sentences):
        out.append(sent if sent[-1:] in ".!?" else sent + ".")
        if i in insert_after:
            out.append(insert_after[i])
    return {
        "score": score, "gate": bool(score >= 55 and shorts > 0),
        "sentences": sentences, "lengths": lengths, "classes": classes,
        "short_inserts": shorts, "long_builds": longs,
        "short_density": round(density, 3),
        "alternation": round(alternation, 3),
        "max_long_streak": long_streak,
        "max_short_streak": short_streak,
        "fixes": fixes, "suggestions": suggestions,
        "suggested_script": " ".join(out),
        "claims_note": "Paraphrased method only; rhythm shape, "
                       "not retention proof.",
    }


# ---------------------------------------------------------------------------
# Audio mode: measured delivery from a take
# ---------------------------------------------------------------------------

def score_audio(path: str | Path, transcript: str | None = None,
                profile: str = "ugc") -> dict[str, Any]:
    """Post-record gate: measure pace/pauses/pitch/energy/emphasis."""
    from .lipsync import analyze, read_wav, voiced_segments

    prof = PROFILES[profile]
    audio = read_wav(path)
    frames = analyze(audio)
    duration = len(audio.samples) / audio.sample_rate if audio.sample_rate else 0.0
    segs = voiced_segments(frames)
    speech_s = sum(b - a for a, b in segs)
    words = len(re.findall(r"[A-Za-z0-9']+", transcript)) if transcript else 0
    # Pace: transcript words over speech time; else syllable proxy
    # from energy peaks (labelled as estimate).
    if words and speech_s > 0:
        wpm, pace_basis = words / speech_s * 60.0, "transcript"
    else:
        peaks = _energy_peaks(frames)
        wpm = peaks / speech_s * 60.0 / 1.4 if speech_s else 0.0
        pace_basis = "energy-peak syllable estimate"
    seg_rates = []
    if words and segs:
        per = words / len(segs)
        seg_rates = [per / (b - a) * 60.0 for a, b in segs if b - a > 0.2]
    pace_cv = _cv(seg_rates) if seg_rates else _cv([b - a for a, b in segs])
    pauses = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    real_pauses = [p for p in pauses if p >= 0.25]
    pause_rate = len(real_pauses) / duration * 60.0 if duration else 0.0
    f0s = [f.f0 for f in frames if f.voiced and f.f0 > 0]
    pitch_st = 0.0
    if len(f0s) >= 8:
        lo, hi = _pct(f0s, 10), _pct(f0s, 90)
        if lo > 0:
            pitch_st = 12 * math.log2(hi / lo)
    pitch_resets = _pitch_resets(frames)
    rms = [f.rms for f in frames if f.voiced and f.rms > 0]
    energy_db = 0.0
    if len(rms) >= 8:
        lo, hi = _pct(rms, 10), _pct(rms, 90)
        if lo > 0:
            energy_db = 20 * math.log10(hi / lo)
    emphasis_beats = _emphasis_beats(frames)
    emph_rate = emphasis_beats / duration * 60.0 if duration else 0.0

    # Dimension scores, each 0..1 against the profile.
    if wpm <= 0:
        pace_s = 0.0
    elif prof["wpm_lo"] <= wpm <= prof["wpm_hi"]:
        pace_s = 1.0 - abs(wpm - prof["wpm"]) / (prof["wpm_hi"] - prof["wpm_lo"])
    else:
        over = (wpm - prof["wpm_hi"]) if wpm > prof["wpm_hi"] \
            else (prof["wpm_lo"] - wpm)
        pace_s = _clamp(0.75 - over / 80.0)
    rhythm_s = _clamp(pace_cv / 0.45) * 0.5 + \
        _clamp(pause_rate / prof["pauses_min"]) * 0.5
    tone_s = _clamp(pitch_st / prof["pitch_st"]) * 0.55 + \
        _clamp(energy_db / prof["energy_db"]) * 0.45
    emph_s = _clamp(emph_rate / 8.0)  # ~8 landed beats/min reads alive
    score = round(100 * (0.25 * pace_s + 0.30 * rhythm_s
                         + 0.30 * tone_s + 0.15 * emph_s), 1)
    # Ladder logic: rushing caps the band no matter the tone;
    # flat tone caps at rhythmic; both alive unlocks the top steps.
    if wpm > prof["wpm_hi"] + 25:
        score = min(score, 34.0)
    elif tone_s < 0.35:
        score = min(score, 71.0)
    band, label = _band(score)
    fixes = []
    if wpm > prof["wpm_hi"]:
        fixes.append(f"pace {wpm:.0f} wpm is rushing for {profile}: "
                     "cut words or add pauses, slow the hook")
    elif 0 < wpm < prof["wpm_lo"]:
        fixes.append(f"pace {wpm:.0f} wpm drags for {profile}: "
                     "tighten pauses, lift energy")
    if pause_rate < prof["pauses_min"] * 0.6:
        fixes.append("too few real pauses: hold / before the turn, "
                     "// before the payoff")
    if pitch_st < prof["pitch_st"] * 0.6:
        fixes.append("pitch contour is flat: pitch up on the trap "
                     "word, drop and slow on the payoff")
    if energy_db < prof["energy_db"] * 0.6:
        fixes.append("energy contour is flat: quiet build, louder "
                     "landed beats")
    if pace_cv < 0.15:
        fixes.append("pace variance is metronome-flat: vary beat "
                     "lengths, short punch then build")
    return {
        "schema": SCHEMA, "mode": "audio", "profile": profile,
        "score": score, "band": band, "band_label": label,
        "duration_s": round(duration, 2), "speech_s": round(speech_s, 2),
        "pace_wpm": round(wpm, 1), "pace_basis": pace_basis,
        "dimensions": {"pace": round(pace_s, 3),
                       "rhythm": round(rhythm_s, 3),
                       "tone": round(tone_s, 3),
                       "emphasis": round(emph_s, 3),
                       "pace_cv": round(pace_cv, 3),
                       "pauses_per_min": round(pause_rate, 1),
                       "mean_pause_s": round(_mean(real_pauses), 3),
                       "pitch_range_semitones": round(pitch_st, 1),
                       "pitch_resets": pitch_resets,
                       "energy_range_db": round(energy_db, 1),
                       "emphasis_beats_per_min": round(emph_rate, 1)},
        "fixes": fixes,
        "gate": "pass" if score >= 55 else "re-record with fixes",
        "honesty": ("delivery shape only; not charisma, truth or "
                    "retention. Pace basis: " + pace_basis),
    }


def _pct(xs: Sequence[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
    return s[k]


def _energy_peaks(frames: Sequence[Any]) -> int:
    peaks, last = 0, -10
    rms = [f.rms for f in frames]
    thresh = _pct([r for r in rms if r > 0], 60) if rms else 0.0
    for i in range(1, len(rms) - 1):
        if rms[i] > thresh and rms[i] >= rms[i - 1] and rms[i] > rms[i + 1] \
                and i - last >= 8:  # >=80ms apart at 10ms hop
            peaks += 1
            last = i
    return peaks


def _pitch_resets(frames: Sequence[Any]) -> int:
    """Sentence resets: F0 jumps up >=3 semitones after a pause."""
    resets, prev_f0, gap = 0, 0.0, 0
    for f in frames:
        if f.voiced and f.f0 > 0:
            if prev_f0 > 0 and gap >= 25 and f.f0 / prev_f0 >= 2 ** (3 / 12):
                resets += 1
            prev_f0, gap = f.f0, 0
        else:
            gap += 1
    return resets


def _emphasis_beats(frames: Sequence[Any]) -> int:
    """Landed beats: local energy peaks well above the median."""
    rms = [f.rms for f in frames if f.voiced]
    if len(rms) < 10:
        return 0
    med = _pct(rms, 50)
    beats, last = 0, -100
    for i, f in enumerate(frames):
        if f.voiced and med > 0 and f.rms > med * 1.8 and i - last >= 30:
            beats += 1
            last = i
    return beats


def delivery_direction(profile: str = "ugc") -> list[str]:
    """One-line directions per beat role, for script generation."""
    if profile == "interview":
        return ["answer first, steady pace, pitch level",
                "pause at thought boundaries, not mid-sentence",
                "emphasis on evidence words and numbers",
                "slow and drop pitch on the close"]
    return ["hook fast but not rushed, pitch up on the trap word",
            "short beats, pause before the turn",
            "build energy through escalation, quiet before payoff",
            "land the payoff slow and low, then CTA bright"]


def demo() -> dict[str, Any]:
    flat = ("Today we will talk about potassium and why it matters "
            "for nurses working on the ward every single day now. "
            "Potassium is important and nurses should know about it "
            "and check the levels and watch the patient carefully.")
    rhythmic = ("Stop. // The potassium order looks safe on paper, "
                "but the infusion rate is where the real danger hides. / "
                "Rate is the trap. // "
                "Push it fast and the heart membrane loses its stable "
                "gradient before the kidneys can clear the load. / "
                "Slow wins. Check the rhythm. *That* is the mechanism.")
    return {"flat": score_script(flat, "ugc", 30),
            "rhythmic": score_script(rhythmic, "ugc", 30)}


if __name__ == "__main__":
    import json
    print(json.dumps(demo(), indent=2))
