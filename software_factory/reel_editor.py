"""Lawful reel editor pipeline (original, stdlib + ffmpeg as external tool).

Justyn-style AI editing claims are unverified marketing; this is our own
deterministic version: word-timestamp transcript -> silence/filler cuts ->
kinetic hook captions -> punch zooms -> B-roll slots -> SFX/music ducking
-> tone/rhythm script gate -> vertical export -> QA (loudness, caption
safe zones, reading speed, hook timing).

No third-party kit, templates, fonts, music or footage are bundled.
FFmpeg (LGPL/GPL build depending on distro) is invoked as an external
subprocess tool only; no FFmpeg code is copied or shipped here.
Transcription itself is an input (Whisper-style JSON, SRT/VTT, or plain
transcript aligned to voiced segments and labelled estimated) so any
lawful ASR the user chooses can feed it; nothing is uploaded anywhere.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Sequence

from . import lipsync, tone_rhythm

SCHEMA = "rattle-reel-editor/1"
FILLERS = {"um", "uh", "uhm", "erm", "hmm", "like", "basically",
           "actually", "literally", "right", "so"}
# "like/so/right/actually" only cut when isolated by pauses (see plan_cuts)
STRONG_FILLERS = {"um", "uh", "uhm", "erm", "hmm"}
SAFE = {  # 1080x1920 platform safe zones (px): UI overlays bottom/right/top
    "width": 1080, "height": 1920,
    "top": 220, "bottom": 420, "left": 60, "right": 180,
}
BROLL_CUES = ("mechanism", "trap", "proof", "number", "heart", "brain",
              "blood", "pressure", "ecg", "lab", "chart", "diagram",
              "before", "after", "example", "watch", "look")


@dataclass
class Word:
    text: str
    start: float
    end: float
    confidence: float = 1.0
    emphasis: bool = False
    estimated: bool = False

    @property
    def clean(self) -> str:
        return re.sub(r"[^a-z']", "", self.text.lower())


@dataclass
class Segment:
    start: float
    end: float
    reason: str = "keep"

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


# --------------------------------------------------------------------------
# Transcript ingestion: word timestamps are the edit's source of truth
# --------------------------------------------------------------------------

def parse_word_json(data: Any) -> list[Word]:
    """Whisper / WhisperX / AssemblyAI-style word lists."""
    raw = data.get("words") if isinstance(data, dict) else data
    if raw is None and isinstance(data, dict):  # whisper segments form
        raw = [w for seg in data.get("segments", [])
               for w in seg.get("words", [])]
    words = []
    for w in raw or []:
        text = str(w.get("word", w.get("text", ""))).strip()
        if not text:
            continue
        words.append(Word(text, float(w["start"]), float(w["end"]),
                          float(w.get("confidence",
                                      w.get("probability", 1.0))),
                          emphasis=text.isupper() and len(text) > 2))
    return sorted(words, key=lambda w: w.start)


def _ts(s: str) -> float:
    s = s.strip().replace(",", ".")
    parts = [float(p) for p in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def parse_srt_vtt(text: str) -> list[Word]:
    """Cue-level timings split evenly across cue words (estimated)."""
    words: list[Word] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        m = re.search(r"([\d:.,]+)\s*-->\s*([\d:.,]+)", block)
        if not m:
            continue
        start, end = _ts(m.group(1)), _ts(m.group(2))
        body = " ".join(l for l in block.splitlines()
                        if "-->" not in l and not l.strip().isdigit()
                        and l.strip() != "WEBVTT")
        toks = body.split()
        if not toks:
            continue
        step = (end - start) / len(toks)
        for i, tok in enumerate(toks):
            words.append(Word(tok, start + i * step,
                              start + (i + 1) * step, 0.7,
                              estimated=True))
    return words


def align_plain_transcript(audio: lipsync.Audio,
                           transcript: str) -> list[Word]:
    """No ASR timestamps: distribute words over voiced segments by
    character length. Labelled estimated; replace with real ASR word
    timings for production cuts."""
    frames = lipsync.analyze(audio)
    segs = lipsync.voiced_segments(frames)
    toks = transcript.split()
    if not segs or not toks:
        return []
    total_voiced = sum(b - a for a, b in segs)
    weights = [max(2, len(re.sub(r"[^A-Za-z]", "", t))) for t in toks]
    total_w = sum(weights)
    words, wi = [], 0
    for a, b in segs:
        budget = (b - a) / total_voiced * total_w
        t = a
        while wi < len(toks) and budget > 0:
            dur = max(0.08, (b - a) * weights[wi] /
                      max(1.0, sum(weights[wi:wi + 40])) *
                      min(1.0, budget / max(1, weights[wi])))
            dur = min(dur, b - t) if b - t > 0.05 else 0.05
            words.append(Word(toks[wi], t, t + dur, 0.5, estimated=True))
            t += dur
            budget -= weights[wi]
            wi += 1
            if t >= b:
                break
    while wi < len(toks):  # spillover: append after last segment
        t = words[-1].end if words else 0.0
        words.append(Word(toks[wi], t, t + 0.25, 0.4, estimated=True))
        wi += 1
    return words


# --------------------------------------------------------------------------
# Cut plan: silence + filler removal, source -> output time map
# --------------------------------------------------------------------------

def plan_cuts(words: Sequence[Word], duration: float,
              max_gap: float = 0.45, pad: float = 0.08,
              cut_fillers: bool = True) -> dict[str, Any]:
    if not words:
        return {"keep": [Segment(0.0, duration)], "removed": [],
                "output_duration": duration}
    removed: list[Segment] = []
    # filler words (strong always; weak only when pause-isolated)
    filler_idx = set()
    if cut_fillers:
        for i, w in enumerate(words):
            if w.clean in STRONG_FILLERS:
                filler_idx.add(i)
            elif w.clean in FILLERS:
                gap_before = w.start - (words[i - 1].end if i else 0.0)
                gap_after = ((words[i + 1].start if i + 1 < len(words)
                              else duration) - w.end)
                if gap_before > 0.25 and gap_after > 0.25:
                    filler_idx.add(i)
    kept_words = [w for i, w in enumerate(words) if i not in filler_idx]
    for i in sorted(filler_idx):
        removed.append(Segment(words[i].start, words[i].end, "filler"))
    # keep spans around kept words, bridging gaps <= max_gap
    keep: list[Segment] = []
    for w in kept_words:
        a, b = max(0.0, w.start - pad), min(duration, w.end + pad)
        if keep and a - keep[-1].end <= max_gap:
            keep[-1].end = max(keep[-1].end, b)
        else:
            keep.append(Segment(a, b))
    # silence removed = complement of keep
    t = 0.0
    for seg in keep:
        if seg.start - t > 0.05:
            removed.append(Segment(t, seg.start, "silence"))
        t = max(t, seg.end)
    if duration - t > 0.05:
        removed.append(Segment(t, duration, "silence"))
    removed.sort(key=lambda s: s.start)
    return {"keep": keep, "removed": removed,
            "filler_words": [words[i].text for i in sorted(filler_idx)],
            "output_duration": round(sum(s.dur for s in keep), 3),
            "source_duration": duration}


def map_time(t: float, keep: Sequence[Segment]) -> float | None:
    """Source time -> output time (None if cut)."""
    out = 0.0
    for seg in keep:
        if seg.start <= t <= seg.end:
            return out + (t - seg.start)
        out += seg.dur
    return None


def remap_words(words: Sequence[Word],
                keep: Sequence[Segment]) -> list[Word]:
    out = []
    for w in words:
        a, b = map_time(w.start, keep), map_time(w.end, keep)
        if a is not None and b is not None and b > a:
            out.append(Word(w.text, round(a, 3), round(b, 3),
                            w.confidence, w.emphasis, w.estimated))
    return out


# --------------------------------------------------------------------------
# Kinetic captions (ASS): hook first, 1-3 words, word highlight, safe zone
# --------------------------------------------------------------------------

def caption_groups(words: Sequence[Word], max_words: int = 3,
                   max_chars: int = 22) -> list[dict[str, Any]]:
    groups, cur = [], []
    for w in words:
        trial = cur + [w]
        if cur and (len(trial) > max_words or
                    len(" ".join(x.text for x in trial)) > max_chars or
                    w.start - cur[-1].end > 0.6):
            groups.append(cur)
            cur = [w]
        else:
            cur = trial
    if cur:
        groups.append(cur)
    return [{"words": g, "start": g[0].start,
             "end": max(g[-1].end, g[0].start + 0.35),
             "text": " ".join(x.text for x in g),
             "hook": g[0].start < 2.0} for g in groups]


def _ass_ts(t: float) -> str:
    h, rem = divmod(max(0.0, t), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def build_ass(words: Sequence[Word], width: int = 1080,
              height: int = 1920, hook_text: str | None = None) -> str:
    """Kinetic captions inside safe zone: caption block centred x,
    baseline above bottom UI (marginV = SAFE bottom), hook style larger
    in top-third safe area for first 2s. Emphasis words accent-coloured,
    each word pops via \\fscx/\\fscy transform at its start time."""
    cx = width // 2
    cap_y = height - SAFE["bottom"] - 140
    hook_y = SAFE["top"] + 260
    lines = [
        "[Script Info]", "ScriptType: v4.00+",
        f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, "
        "SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, Encoding",
        f"Style: Cap,DejaVu Sans,64,&H00FFFFFF,&H0000D7FF,&H00000000,"
        f"&H96000000,-1,0,0,0,100,100,0,0,1,5,2,5,{SAFE['left']},"
        f"{SAFE['right']},10,1",
        f"Style: Hook,DejaVu Sans,84,&H0000D7FF,&H00FFFFFF,&H00000000,"
        f"&H96000000,-1,0,0,0,100,100,0,0,1,6,2,5,{SAFE['left']},"
        f"{SAFE['right']},10,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text",
    ]
    groups = caption_groups(words)
    if hook_text:
        # wrap hook to safe width: ~16 chars/line at 84px in 840px safe
        wrapped, cur = [], ""
        for tok in hook_text.upper().split():
            if cur and len(cur) + 1 + len(tok) > 16:
                wrapped.append(cur)
                cur = tok
            else:
                cur = f"{cur} {tok}".strip()
        if cur:
            wrapped.append(cur)
        lines.append(
            f"Dialogue: 1,{_ass_ts(0)},{_ass_ts(2.0)},Hook,,0,0,0,,"
            f"{{\\pos({cx},{hook_y})\\fad(80,120)}}"
            + r"\N".join(wrapped))
    for g in groups:
        parts = []
        for w in g["words"]:
            delay = int((w.start - g["start"]) * 1000)
            colour = r"\c&H0000D7FF&" if (w.emphasis or
                                           w.clean in BROLL_CUES) else ""
            txt = w.text.upper() if w.emphasis else w.text
            parts.append(
                f"{{\\t({delay},{delay + 90},\\fscx118\\fscy118)"
                f"\\t({delay + 90},{delay + 200},\\fscx100\\fscy100)"
                f"{colour}}}{txt}{{\\r}}")
        style = "Hook" if g["hook"] and not hook_text else "Cap"
        y = hook_y if style == "Hook" else cap_y
        lines.append(
            f"Dialogue: 0,{_ass_ts(g['start'])},{_ass_ts(g['end'])},"
            f"{style},,0,0,0,,{{\\pos({cx},{y})\\fad(40,40)}}"
            + " ".join(parts))
    return "\n".join(lines) + "\n"


def caption_qa(words: Sequence[Word], width: int = 1080,
               height: int = 1920) -> dict[str, Any]:
    groups = caption_groups(words)
    issues = []
    cap_y = height - SAFE["bottom"] - 140
    if cap_y > height - SAFE["bottom"]:
        issues.append("caption baseline inside bottom UI safe zone")
    if SAFE["left"] < 40 or SAFE["right"] < 120:
        issues.append("side margins too small for platform UI")
    for g in groups:
        cps = len(g["text"]) / max(0.1, g["end"] - g["start"])
        if cps > 25:
            issues.append(f"caption too fast {cps:.0f} cps: {g['text']!r}")
        if len(g["text"]) > 42:
            issues.append(f"caption too long: {g['text']!r}")
    hook_ok = bool(groups) and groups[0]["start"] <= 0.5
    if not hook_ok:
        issues.append("no caption/hook in first 0.5s")
    return {"groups": len(groups), "hook_in_first_2s": hook_ok,
            "safe_zone": dict(SAFE), "caption_y": cap_y,
            "issues": issues, "pass": not issues}


# --------------------------------------------------------------------------
# Punch zooms, B-roll slots, SFX / music ducking plan
# --------------------------------------------------------------------------

def punch_zooms(words: Sequence[Word], duration: float,
                every_s: float = 4.0) -> list[dict[str, Any]]:
    """Zoom punches on emphasis/hook/beat turns; alternate scale so cuts
    read as intentional jump-ins, never continuous drift."""
    zooms, last, scale = [], -every_s, 1.0
    for w in words:
        trigger = (w.emphasis or w.clean in BROLL_CUES or
                   w.start < 0.5)
        if trigger and w.start - last >= 1.2:
            scale = 1.18 if scale == 1.0 else 1.0
            zooms.append({"at": round(w.start, 3), "scale": scale,
                          "word": w.text, "ease_s": 0.12})
            last = w.start
    if not zooms or zooms[-1]["at"] < duration - every_s:
        zooms.append({"at": round(max(0.0, duration - 2.0), 3),
                      "scale": 1.12, "word": "(payoff)", "ease_s": 0.12})
    return zooms


def broll_slots(words: Sequence[Word]) -> list[dict[str, Any]]:
    slots = []
    for w in words:
        if w.clean in BROLL_CUES or re.search(r"\d", w.text):
            slots.append({"at": round(w.start, 3), "duration": 1.6,
                          "cue_word": w.text,
                          "query": f"{w.clean} close-up vertical",
                          "source": "slot only: user-licensed or own "
                                    "footage, nothing fetched"})
    # de-dupe overlapping
    out, last_end = [], -1.0
    for s in slots:
        if s["at"] >= last_end:
            out.append(s)
            last_end = s["at"] + s["duration"]
    return out


def audio_plan(zooms: Sequence[dict], duration: float) -> dict[str, Any]:
    return {
        "music": {"duck_db_under_voice": -14, "sidechain": True,
                  "attack_ms": 20, "release_ms": 350,
                  "note": "music must be user-licensed; none bundled"},
        "sfx": [{"at": z["at"], "kind": "whoosh",
                 "gain_db": -18} for z in zooms],
        "loudness_target": {"integrated_lufs": -14, "true_peak_db": -1.0,
                            "lra": 11},
        "duration": duration,
    }


# --------------------------------------------------------------------------
# Script gate (tone/rhythm) + full edit plan
# --------------------------------------------------------------------------

def script_gate(script: str, target_seconds: float | None = None,
                profile: str = "ugc") -> dict[str, Any]:
    r = tone_rhythm.score_script(script, profile=profile,
                                 target_seconds=target_seconds)
    return {"score": r["score"], "band": r["band"],
            "gate": r["gate"], "fixes": r["fixes"],
            "estimated_seconds": r["estimated_seconds"]}


def build_plan(words: Sequence[Word], duration: float,
               script: str | None = None,
               hook_text: str | None = None) -> dict[str, Any]:
    cuts = plan_cuts(words, duration)
    out_words = remap_words(
        [w for w in words if w.clean not in STRONG_FILLERS],
        cuts["keep"])
    zooms = punch_zooms(out_words, cuts["output_duration"])
    plan = {
        "schema": SCHEMA,
        "source_duration": duration,
        "output_duration": cuts["output_duration"],
        "removed_seconds": round(duration - cuts["output_duration"], 3),
        "keep_segments": [asdict(s) for s in cuts["keep"]],
        "removed_segments": [asdict(s) for s in cuts["removed"]],
        "filler_words_cut": cuts["filler_words"],
        "words_out": [asdict(w) for w in out_words],
        "captions": caption_qa(out_words),
        "punch_zooms": zooms,
        "broll_slots": broll_slots(out_words),
        "audio": audio_plan(zooms, cuts["output_duration"]),
        "hook_text": hook_text,
        "claims_note": "editor mechanics only; no virality, views or "
                       "revenue claim (kit claims unverified)",
    }
    if script:
        plan["script_gate"] = script_gate(
            script, target_seconds=cuts["output_duration"])
    return plan


# --------------------------------------------------------------------------
# Vertical export via ffmpeg (external tool): trim/concat keep segments,
# punch-zoom crop per segment, burn ASS, duck music, loudnorm -14 LUFS
# --------------------------------------------------------------------------

def _zoom_at(t: float, zooms: Sequence[dict]) -> float:
    scale = 1.0
    for z in zooms:
        if z["at"] <= t:
            scale = z["scale"]
    return scale


def export_vertical(src: str | Path, plan: dict[str, Any],
                    out: str | Path, ass_path: str | Path,
                    music: str | Path | None = None,
                    width: int = 1080, height: int = 1920,
                    fps: int = 30) -> dict[str, Any]:
    keep = [Segment(s["start"], s["end"]) for s in plan["keep_segments"]]
    zooms = plan["punch_zooms"]
    # output-time segment boundaries for zoom choice
    bounds, t = [], 0.0
    for seg in keep:
        bounds.append((t, t + seg.dur, seg))
        t += seg.dur
    # split keep segments at zoom times for per-piece crop scale
    pieces: list[tuple[Segment, float]] = []
    for a, b, seg in bounds:
        cuts_at = sorted(z["at"] for z in zooms if a < z["at"] < b)
        pts = [a] + cuts_at + [b]
        for p, q in zip(pts, pts[1:]):
            if q - p < 0.04:
                continue
            src_seg = Segment(seg.start + (p - a), seg.start + (q - a))
            pieces.append((src_seg, _zoom_at(p, zooms)))
    fc, vlabels, alabels = [], [], []
    for i, (seg, scale) in enumerate(pieces):
        cw, ch = int(width / scale) // 2 * 2, int(height / scale) // 2 * 2
        fc.append(
            f"[0:v]trim={seg.start:.3f}:{seg.end:.3f},"
            f"setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={cw}:{ch},scale={width}:{height},fps={fps},"
            f"setsar=1[v{i}]")
        fc.append(
            f"[0:a]atrim={seg.start:.3f}:{seg.end:.3f},"
            f"asetpts=PTS-STARTPTS[a{i}]")
        vlabels.append(f"[v{i}]")
        alabels.append(f"[a{i}]")
    n = len(pieces)
    fc.append("".join(vlabels) + f"concat=n={n}:v=1:a=0[vcat]")
    fc.append("".join(alabels) + f"concat=n={n}:v=0:a=1[acat]")
    ass_esc = str(ass_path).replace("\\", "/").replace(":", r"\:")
    fc.append(f"[vcat]ass='{ass_esc}'[vout]")
    if music:
        fc.append("[acat]asplit=2[voice][sc]")
        fc.append(f"[1:a]atrim=0:{plan['output_duration']:.3f},"
                  f"asetpts=PTS-STARTPTS,volume=0.35[mus]")
        fc.append("[mus][sc]sidechaincompress=threshold=0.02:ratio=8:"
                  "attack=20:release=350[ducked]")
        fc.append("[voice][ducked]amix=inputs=2:duration=first:"
                  "dropout_transition=0[amix]")
        audio_src = "[amix]"
    else:
        audio_src = "[acat]"
    fc.append(f"{audio_src}loudnorm=I=-14:TP=-1:LRA=11[aout]")
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if music:
        cmd += ["-i", str(music)]
    cmd += ["-filter_complex", ";".join(fc),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-ar", "48000", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg export failed: {r.stderr[-1500:]}")
    return {"out": str(out), "pieces": n, "cmd_filter": ";".join(fc)}


def qa_export(path: str | Path, plan: dict[str, Any]) -> dict[str, Any]:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True)
    info = json.loads(probe.stdout or "{}")
    v = next((s for s in info.get("streams", [])
              if s["codec_type"] == "video"), {})
    dur = float(info.get("format", {}).get("duration", 0))
    loud = subprocess.run(
        ["ffmpeg", "-i", str(path), "-af",
         "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
         "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"\{\s*\"input_i\".*?\}", loud.stderr, re.S)
    loudness = json.loads(m.group(0)) if m else {}
    issues = []
    if (v.get("width"), v.get("height")) != (1080, 1920):
        issues.append(f"not vertical 1080x1920: "
                      f"{v.get('width')}x{v.get('height')}")
    if abs(dur - plan["output_duration"]) > 0.6:
        issues.append(f"duration {dur:.2f}s vs plan "
                      f"{plan['output_duration']}s")
    li = float(loudness.get("input_i", -99))
    if not (-17.0 <= li <= -11.0):
        issues.append(f"integrated loudness {li} LUFS outside -14±3")
    tp = float(loudness.get("input_tp", 0))
    if tp > -0.8:
        issues.append(f"true peak {tp} dBTP above -1 target")
    cap = plan["captions"]
    issues += cap["issues"]
    return {"width": v.get("width"), "height": v.get("height"),
            "duration_s": round(dur, 3),
            "loudness_lufs": li, "true_peak_dbtp": tp,
            "caption_pass": cap["pass"], "issues": issues,
            "pass": not issues}


# --------------------------------------------------------------------------
# Synthetic demo: own media only (gradient presenter plate + formant voice
# with planted silences/fillers + synth music pad), known word timings
# --------------------------------------------------------------------------

DEMO_SCRIPT = ("Um, your potassium is not the trap. / "
               "The MECHANISM is the trap. // "
               "Watch the heart when potassium climbs. / "
               "That is the proof. // "
               "Comment TRAP and I will send the chart.")
DEMO_WORDS = [  # (word, start, dur) with planted gaps + fillers
    ("Um,", 0.60, 0.35), ("your", 1.70, 0.25), ("potassium", 1.98, 0.55),
    ("is", 2.56, 0.18), ("not", 2.77, 0.28), ("the", 3.08, 0.18),
    ("trap.", 3.29, 0.45),
    ("The", 4.60, 0.22), ("MECHANISM", 4.85, 0.65), ("is", 5.53, 0.18),
    ("the", 5.74, 0.18), ("trap.", 5.95, 0.45),
    ("uh", 7.30, 0.30), ("Watch", 8.30, 0.38), ("the", 8.71, 0.18),
    ("heart", 8.92, 0.42), ("when", 9.37, 0.28), ("potassium", 9.68, 0.55),
    ("climbs.", 10.26, 0.50),
    ("That", 11.60, 0.30), ("is", 11.93, 0.18), ("the", 12.14, 0.18),
    ("proof.", 12.35, 0.50),
    ("Comment", 13.70, 0.48), ("TRAP", 14.21, 0.45), ("and", 14.69, 0.22),
    ("I", 14.94, 0.15), ("will", 15.12, 0.28), ("send", 15.43, 0.35),
    ("the", 15.81, 0.18), ("chart.", 16.02, 0.55),
]
DEMO_DURATION = 17.4


def synth_demo_media(outdir: str | Path) -> dict[str, Any]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    samples = [0.0] * int(DEMO_DURATION * sr)
    for i, (text, start, dur) in enumerate(DEMO_WORDS):
        f0 = 118 + (i % 5) * 9
        seg = lipsync.synth_vowel(sr, dur, f0, [520, 1450, 2600],
                                  amp=0.5)
        base = int(start * sr)
        for j, s in enumerate(seg):
            if base + j < len(samples):
                samples[base + j] += s
    voice = lipsync.Audio(sr, samples)
    voice_path = outdir / "demo-voice.wav"
    lipsync.write_wav(voice_path, voice)
    # music pad: own synth chord, quiet
    mus = []
    for n in range(int(DEMO_DURATION * sr)):
        t = n / sr
        mus.append(0.16 * (math.sin(2 * math.pi * 220 * t) +
                           math.sin(2 * math.pi * 277 * t) +
                           math.sin(2 * math.pi * 330 * t)) / 3)
    music_path = outdir / "demo-music.wav"
    lipsync.write_wav(music_path, lipsync.Audio(sr, mus))
    # presenter plate: vertical gradient + moving disc (own synthetic)
    src = outdir / "demo-source.mp4"
    vf = ("gradients=s=720x1280:c0=0x123524:c1=0xD6541E:c2=0xF3EED3:"
          f"speed=0.02:d={DEMO_DURATION}:r=30,"
          "drawbox=x='300+80*sin(t*1.7)':y='420+40*cos(t*2.3)':"
          "w=120:h=120:color=white@0.85:t=fill")
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", vf,
         "-i", str(voice_path), "-t", str(DEMO_DURATION),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-shortest", str(src)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"demo synth failed: {r.stderr[-1200:]}")
    words = [Word(t, s, s + d, emphasis=t.isupper() and len(t) > 2)
             for t, s, d in DEMO_WORDS]
    return {"source": str(src), "music": str(music_path),
            "voice": str(voice_path), "words": words,
            "duration": DEMO_DURATION}


def run_demo(outdir: str | Path) -> dict[str, Any]:
    outdir = Path(outdir)
    media = synth_demo_media(outdir)
    plan = build_plan(media["words"], media["duration"],
                      script=DEMO_SCRIPT,
                      hook_text="Potassium is not the trap")
    out_words = [Word(**w) for w in plan["words_out"]]
    ass = build_ass(out_words, hook_text=plan["hook_text"])
    ass_path = outdir / "captions.ass"
    ass_path.write_text(ass)
    (outdir / "plan.json").write_text(json.dumps(plan, indent=2))
    out = outdir / "demo-reel.mp4"
    export_vertical(media["source"], plan, out, ass_path,
                    music=media["music"])
    qa = qa_export(out, plan)
    # contact sheet frames
    sheet = outdir / "contact-sheet.png"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(out), "-vf",
         "fps=1,scale=270:480,tile=4x3", "-frames:v", "1", str(sheet)],
        capture_output=True, text=True)
    receipt = {"schema": SCHEMA, "demo": True,
               "media": "synthetic own media only",
               "source_duration": media["duration"],
               "output_duration": plan["output_duration"],
               "removed_seconds": plan["removed_seconds"],
               "filler_words_cut": plan["filler_words_cut"],
               "punch_zooms": plan["punch_zooms"],
               "broll_slots": plan["broll_slots"],
               "script_gate": plan.get("script_gate"),
               "qa": qa, "out": str(out), "contact_sheet": str(sheet),
               "ass": str(ass_path)}
    (outdir / "receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="reel_editor")
    p.add_argument("--demo", metavar="OUTDIR")
    p.add_argument("--src")
    p.add_argument("--words-json")
    p.add_argument("--script")
    p.add_argument("--hook")
    p.add_argument("--music")
    p.add_argument("--out", default="reel-out.mp4")
    p.add_argument("--outdir", default=".")
    a = p.parse_args(argv)
    if a.demo:
        print(json.dumps(run_demo(a.demo), indent=2))
        return 0
    if not a.src or not a.words_json:
        p.error("--src and --words-json required (or --demo)")
    words = parse_word_json(json.loads(Path(a.words_json).read_text()))
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", a.src], capture_output=True, text=True)
    duration = float(probe.stdout.strip())
    plan = build_plan(words, duration, script=a.script, hook_text=a.hook)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ass_path = outdir / "captions.ass"
    ass_path.write_text(build_ass([Word(**w) for w in plan["words_out"]],
                                  hook_text=a.hook))
    (outdir / "plan.json").write_text(json.dumps(plan, indent=2))
    export_vertical(a.src, plan, a.out, ass_path, music=a.music)
    print(json.dumps(qa_export(a.out, plan), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
