"""Clean-room facial motion-capture pipeline for the Rattle human.

Original stdlib Python. No reel, Luma, OpenAI, MetaHuman, Epic, Apple
asset, or third-party code/weights are copied or required. Interface
names only: 52 ARKit/FACS blendshape names and the 15-viseme set already
used by ``lipsync`` / ``blender_rust`` (67 morphs total).

Inputs (any one, per frame, JSON or CSV)
----------------------------------------
1. Blendshape coefficients: ``{"blendshapes": {"jawOpen": 0.8, ...}}``
   (ARKit device, MediaPipe Face Landmarker categories, Live Link style
   exports after renaming, or our own synthetic performer).
2. MediaPipe-style categories:
   ``{"categories": [{"categoryName": "jawOpen", "score": 0.8}]}``
   (also accepts ``category_name`` / ``name`` + ``score``/``value``).
3. Landmarks: ``{"landmarks": [[x, y, z], ...]}`` with 478 MediaPipe
   points, or a named dict ``{"landmarks": {"mouth_left": [x,y], ...}}``.
   Geometric estimation then derives jaw/smile/blink/brow/cheek/nose
   channels. Tongue protrusion is *not* observable from surface
   landmarks, so ``tongueOut`` stays 0 on this path unless a blendshape
   channel supplies it -- honest limit, never hallucinated.
4. Optional ``head_pose`` (quaternion [x,y,z,w] or euler degrees) and
   ``confidence`` per frame; low-confidence frames hold last good pose.

Processing
----------
- Identity neutral calibration: median of the first N frames (or a
  supplied neutral frame) is subtracted per channel and rescaled, so a
  performer's resting smile/brow does not become the character's.
- Per-channel gain + deadzone, exaggerated-expression soft expansion
  above 0.85 (scream/tongue extremes survive without clipping flat).
- One Euro smoothing (adaptive: still = stable, fast = low lag) with
  faster attack for blinks and jaw closures so they land on time.
- Viseme weights derived by matching mouth channels against the
  ``lipsync.VISEME_POSES`` targets (inverse problem, softmax).
- Optional fusion with a ``lipsync.Curve``: mocap owns upper face /
  head / gaze, lipsync owns mouth articulation; bilabial closure (PP)
  seals lips regardless of mocap noise.

Outputs
-------
- ``rattle-facial-mocap/1`` JSON: 52 ARKit + 15 ``viseme_*`` weights,
  head pose, gaze, confidence per frame (editor + Rust runtime input).
- CSV with the same channels.
- Blender Python script: keyframes shape keys by name on a mesh object
  (works with the blender-human / blender-rust 67-morph GLB import).
- Rust snippet: serde structs matching the JSON for ``rust-human``.

Capture options (licences checked Dec 21, 2026, primary sources)
----------------------------------------------------------------
- MediaPipe Face Landmarker (Google): Apache-2.0 code + model bundle,
  478 landmarks + 52 blendshape scores + transform matrix, on-device.
  Recommended default; run it as an external capture step, feed JSON in.
- Apple ARKit face tracking: proprietary SDK, TrueDepth/Neural Engine
  device, 52 coefficients 0..1. Best tongue/jaw extremes; coefficients
  only, no Apple assets shipped.
- 3DDFA_V2: MIT code, 3DMM params (not ARKit names); landmark path here
  can consume its points, BFM bases need their own licence check.
- OpenFace: academic/non-commercial licence, commercial licence sold
  separately -- rejected for shipping.
- Luma Ray Modify / GPT video understanding: generative video tools,
  not blendshape mocap exports -- not a capture source for this rig.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .lipsync import VISEMES, VISEME_POSES, Curve as LipsyncCurve
from .rigging import FACS_52_NAMES

ARKIT_52: tuple[str, ...] = FACS_52_NAMES
MORPH_67: tuple[str, ...] = ARKIT_52 + tuple(f"viseme_{v}" for v in VISEMES)

LICENCE_RECEIPT = {
    "implementation": "original clean-room stdlib Python; 0 copied lines",
    "restricted_assets": "none (no MetaHuman/Epic/Apple/Luma/reel assets)",
    "interface_names": "52 ARKit/FACS + 15 viseme names (naming only)",
    "capture_default": "MediaPipe Face Landmarker, Apache-2.0, external step",
    "rejected": "OpenFace (non-commercial), SMPL/FLAME/MetaHuman assets",
}

# Channels that must attack fast or the performance reads late.
_FAST = {c for c in ARKIT_52 if "Blink" in c} | {"jawOpen", "mouthClose",
                                                 "tongueOut"}
# Mouth channels used for viseme matching / lipsync fusion.
_MOUTH = tuple(c for c in ARKIT_52
               if c.startswith(("mouth", "jaw")) or c == "tongueOut")


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------------------
# Frame model
# ---------------------------------------------------------------------------

@dataclass
class MocapFrame:
    t: float
    blendshapes: dict[str, float] = field(default_factory=dict)
    visemes: dict[str, float] = field(default_factory=dict)
    head_pose: dict | None = None
    gaze: dict[str, float] = field(default_factory=dict)
    confidence: float = 1.0
    source: str = "blendshapes"

    def morph_weights(self) -> dict[str, float]:
        """All 67 editor/Rust/Blender morph weights, zeros filled."""
        out = {name: _clamp(self.blendshapes.get(name, 0.0))
               for name in ARKIT_52}
        for v in VISEMES:
            out[f"viseme_{v}"] = _clamp(self.visemes.get(v, 0.0))
        return out


@dataclass
class MocapTake:
    fps: float
    frames: list[MocapFrame] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.frames[-1].t if self.frames else 0.0

    def to_dict(self) -> dict:
        return {
            "format": "rattle-facial-mocap/1",
            "fps": self.fps,
            "duration": round(self.duration, 4),
            "morphs": list(MORPH_67),
            "frames": [{
                "t": round(f.t, 4),
                "weights": {k: round(v, 4)
                            for k, v in f.morph_weights().items()},
                "head_pose": f.head_pose,
                "gaze": {k: round(v, 4) for k, v in f.gaze.items()},
                "confidence": round(f.confidence, 4),
                "source": f.source,
            } for f in self.frames],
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
        w.writerow(["time", *MORPH_67, "confidence"])
        for f in self.frames:
            mw = f.morph_weights()
            w.writerow([round(f.t, 4),
                        *[round(mw[m], 4) for m in MORPH_67],
                        round(f.confidence, 4)])
        text = buf.getvalue()
        if path:
            Path(path).write_text(text)
        return text


# ---------------------------------------------------------------------------
# Input parsing: blendshapes / MediaPipe categories / landmarks / CSV
# ---------------------------------------------------------------------------

def _blendshapes_from(raw: dict) -> dict[str, float] | None:
    bs = raw.get("blendshapes") or raw.get("blendShapes")
    if isinstance(bs, dict) and bs:
        return {k: float(v) for k, v in bs.items() if k in ARKIT_52}
    cats = raw.get("categories") or raw.get("faceBlendshapes")
    if isinstance(cats, list) and cats:
        out = {}
        for c in cats:
            if not isinstance(c, dict):
                continue
            name = (c.get("categoryName") or c.get("category_name")
                    or c.get("name"))
            score = c.get("score", c.get("value"))
            if name in ARKIT_52 and score is not None:
                out[name] = float(score)
        if out:
            return out
    # Flat frame: channel names at top level.
    flat = {k: float(raw[k]) for k in ARKIT_52 if k in raw}
    return flat or None


# MediaPipe 478-point indices used by the geometric estimator.
_MP = {
    "mouth_left": 61, "mouth_right": 291,
    "lip_upper": 13, "lip_lower": 14,
    "lip_upper_outer": 0, "lip_lower_outer": 17,
    "eye_l_inner": 133, "eye_l_outer": 33,
    "eye_l_top": 159, "eye_l_bottom": 145,
    "eye_r_inner": 362, "eye_r_outer": 263,
    "eye_r_top": 386, "eye_r_bottom": 374,
    "brow_l_inner": 55, "brow_l_outer": 70,
    "brow_r_inner": 285, "brow_r_outer": 300,
    "nose_tip": 1, "nose_l": 98, "nose_r": 327,
    "cheek_l": 50, "cheek_r": 280,
    "chin": 152, "forehead": 10,
    "iris_l": 468, "iris_r": 473,
}


def _named_points(raw: dict) -> dict[str, tuple[float, float]] | None:
    lm = raw.get("landmarks")
    if isinstance(lm, dict) and lm:
        return {k: (float(v[0]), float(v[1])) for k, v in lm.items()}
    if isinstance(lm, list) and len(lm) > max(_MP.values()):
        return {name: (float(lm[i][0]), float(lm[i][1]))
                for name, i in _MP.items()}
    return None


def estimate_from_landmarks(pts: dict[str, tuple[float, float]],
                            neutral: dict[str, tuple[float, float]] | None
                            = None) -> dict[str, float]:
    """Geometric blendshape estimate from 2D landmarks (original math).

    Ratios are normalised by mouth width / eye width so camera distance
    cancels; ``neutral`` (same point names at rest) centres smile/brow.
    Tongue is unobservable here and intentionally returned as 0.
    """
    def p(name):
        return pts[name]

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    out = {name: 0.0 for name in ARKIT_52}
    mw = max(dist(p("mouth_left"), p("mouth_right")), 1e-6)
    mouth_h = dist(p("lip_upper"), p("lip_lower")) / mw
    out["jawOpen"] = _clamp((mouth_h - 0.04) / 0.55)
    out["mouthClose"] = _clamp(1.0 - mouth_h / 0.10) if mouth_h < 0.10 else 0.0
    # Funnel/pucker: narrow mouth + open centre.
    out["mouthFunnel"] = _clamp(out["jawOpen"] * (0.35 - mw) * 2.0) \
        if mw < 0.35 else 0.0
    # Smile: corners rise above lip centre line (image y grows downward).
    centre_y = (p("lip_upper")[1] + p("lip_lower")[1]) / 2
    for side, corner in (("Left", "mouth_left"), ("Right", "mouth_right")):
        rise = (centre_y - p(corner)[1]) / mw
        base = 0.0
        if neutral:
            nc = (neutral["lip_upper"][1] + neutral["lip_lower"][1]) / 2
            nmw = max(dist(neutral["mouth_left"], neutral["mouth_right"]),
                      1e-6)
            base = (nc - neutral[corner][1]) / nmw
        out[f"mouthSmile{side}"] = _clamp((rise - base - 0.02) / 0.22)
        out[f"mouthFrown{side}"] = _clamp((base - rise - 0.02) / 0.22)
        out[f"mouthStretch{side}"] = _clamp((mw - 0.30) / 0.25)
    # Blink: eye aspect ratio collapse.
    for side, pre in (("Left", "eye_l"), ("Right", "eye_r")):
        ew = max(dist(p(f"{pre}_inner"), p(f"{pre}_outer")), 1e-6)
        ear = dist(p(f"{pre}_top"), p(f"{pre}_bottom")) / ew
        out[f"eyeBlink{side}"] = _clamp((0.30 - ear) / 0.26)
        out[f"eyeWide{side}"] = _clamp((ear - 0.38) / 0.20)
    # Brows: inner brow height above eye line, neutral-centred.
    for side, brow, eye in (("Left", "brow_l_inner", "eye_l_top"),
                            ("Right", "brow_r_inner", "eye_r_top")):
        gap = (p(eye)[1] - p(brow)[1])
        base = gap
        if neutral:
            base = neutral[eye][1] - neutral[brow][1]
        delta = (gap - base) / mw
        out[f"browDown{side}"] = _clamp(-delta / 0.18)
    if neutral:
        gap = ((p("eye_l_top")[1] - p("brow_l_inner")[1])
               + (p("eye_r_top")[1] - p("brow_r_inner")[1])) / 2
        base = ((neutral["eye_l_top"][1] - neutral["brow_l_inner"][1])
                + (neutral["eye_r_top"][1]
                   - neutral["brow_r_inner"][1])) / 2
        out["browInnerUp"] = _clamp(((gap - base) / mw - 0.01) / 0.20)
    # Nose sneer: nostril width expansion vs neutral.
    if neutral:
        nw = dist(p("nose_l"), p("nose_r"))
        bnw = max(dist(neutral["nose_l"], neutral["nose_r"]), 1e-6)
        sneer = _clamp((nw / bnw - 1.04) / 0.25)
        out["noseSneerLeft"] = out["noseSneerRight"] = sneer
    out["tongueOut"] = 0.0  # unobservable from surface landmarks
    return out


def parse_frames(raw_frames: list[dict], fps: float = 30.0) -> MocapTake:
    """Parse blendshape/category/landmark frames into a take."""
    take = MocapTake(fps=fps)
    neutral_pts = None
    for i, raw in enumerate(raw_frames):
        t = float(raw.get("t", raw.get("time", i / fps)))
        conf = float(raw.get("confidence", 1.0))
        bs = _blendshapes_from(raw)
        source = "blendshapes"
        if bs is None:
            pts = _named_points(raw)
            if pts is None:
                continue
            if neutral_pts is None:
                neutral_pts = pts
            bs = estimate_from_landmarks(pts, neutral_pts)
            source = "landmarks"
        frame = MocapFrame(t=t, blendshapes={k: _clamp(v)
                                             for k, v in bs.items()},
                           head_pose=raw.get("head_pose"),
                           confidence=conf, source=source)
        frame.gaze = derive_gaze(frame.blendshapes)
        take.frames.append(frame)
    return take


def load_take(path: str | Path, fps: float = 30.0) -> MocapTake:
    """Load JSON (list, or {fps, frames}) or CSV channel export."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(path.read_text())))
        frames = []
        for r in rows:
            frame = {"t": float(r.get("time", r.get("t", 0.0)))}
            for name in ARKIT_52:
                if r.get(name) not in (None, ""):
                    frame[name] = float(r[name])
            frames.append(frame)
        return parse_frames(frames, fps=fps)
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        fps = float(data.get("fps", fps))
        frames = data.get("frames", [])
        # Our own export format: weights dict per frame.
        norm = []
        for f in frames:
            if "weights" in f:
                nf = {"t": f.get("t", 0.0),
                      "blendshapes": {k: v for k, v in f["weights"].items()
                                      if k in ARKIT_52},
                      "head_pose": f.get("head_pose"),
                      "confidence": f.get("confidence", 1.0)}
                norm.append(nf)
            else:
                norm.append(f)
        frames = norm
    else:
        frames = data
    return parse_frames(frames, fps=fps)


# ---------------------------------------------------------------------------
# Calibration, gain, smoothing
# ---------------------------------------------------------------------------

@dataclass
class Calibration:
    neutral: dict[str, float] = field(default_factory=dict)
    gain: dict[str, float] = field(default_factory=dict)
    deadzone: float = 0.02
    exaggeration: float = 1.0  # >1 expands extremes (reel-style)

    @classmethod
    def from_take(cls, take: MocapTake, neutral_frames: int = 15,
                  exaggeration: float = 1.0) -> "Calibration":
        head = take.frames[:max(1, neutral_frames)]
        neutral = {}
        for name in ARKIT_52:
            vals = [f.blendshapes.get(name, 0.0) for f in head]
            neutral[name] = statistics.median(vals) if vals else 0.0
        return cls(neutral=neutral, exaggeration=exaggeration)

    def apply(self, bs: dict[str, float]) -> dict[str, float]:
        out = {}
        for name in ARKIT_52:
            v = bs.get(name, 0.0)
            n = self.neutral.get(name, 0.0)
            # Identity-neutral subtraction, rescaled to remaining range.
            v = (v - n) / max(1.0 - n, 0.2) if v >= n else 0.0
            v *= self.gain.get(name, 1.0)
            if v < self.deadzone:
                v = 0.0
            # Soft expansion: extremes approach 1 asymptotically, never
            # flat-clip, so scream/tongue peaks keep their shape.
            if self.exaggeration != 1.0 and v > 0:
                v = 1.0 - (1.0 - _clamp(v)) ** self.exaggeration
            out[name] = _clamp(v)
        return out


class _OneEuro:
    """One Euro filter (Casiez et al. concept, original implementation)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.06,
                 d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: float, t: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.t = value, t
            return value
        dt = t - self.t
        self.t = t
        dx = (value - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * value + (1 - a) * self.x
        return self.x


def smooth_take(take: MocapTake, min_cutoff: float = 1.2,
                beta: float = 0.06) -> MocapTake:
    filters = {name: _OneEuro(min_cutoff * (3.0 if name in _FAST else 1.0),
                              beta) for name in ARKIT_52}
    last_good: dict[str, float] | None = None
    for frame in take.frames:
        if frame.confidence < 0.3 and last_good is not None:
            frame.blendshapes = dict(last_good)  # hold, do not snap
            frame.source += "+held"
            continue
        frame.blendshapes = {
            name: _clamp(filters[name](frame.blendshapes.get(name, 0.0),
                                       frame.t))
            for name in ARKIT_52}
        last_good = dict(frame.blendshapes)
        frame.gaze = derive_gaze(frame.blendshapes)
    return take


def derive_gaze(bs: dict[str, float]) -> dict[str, float]:
    """Signed gaze -1..1 from eyeLook channels (subject perspective)."""
    x = ((bs.get("eyeLookOutLeft", 0) + bs.get("eyeLookInRight", 0))
         - (bs.get("eyeLookInLeft", 0) + bs.get("eyeLookOutRight", 0))) / 2
    y = ((bs.get("eyeLookUpLeft", 0) + bs.get("eyeLookUpRight", 0))
         - (bs.get("eyeLookDownLeft", 0)
            + bs.get("eyeLookDownRight", 0))) / 2
    return {"x": max(-1.0, min(1.0, x)), "y": max(-1.0, min(1.0, y))}


# ---------------------------------------------------------------------------
# Viseme derivation + lipsync fusion
# ---------------------------------------------------------------------------

def derive_visemes(bs: dict[str, float],
                   temperature: float = 0.08) -> dict[str, float]:
    """Match mouth channels to lipsync viseme poses; softmax weights."""
    scores = {}
    for viseme, pose in VISEME_POSES.items():
        err = 0.0
        n = 0
        for ch in _MOUTH:
            err += (bs.get(ch, 0.0) - pose.get(ch, 0.0)) ** 2
            n += 1
        scores[viseme] = -math.sqrt(err / max(n, 1)) / temperature
    peak = max(scores.values())
    exps = {v: math.exp(s - peak) for v, s in scores.items()}
    total = sum(exps.values()) or 1.0
    return {v: exps[v] / total for v in VISEMES}


def fuse_lipsync(take: MocapTake, curve: LipsyncCurve,
                 mouth_weight: float = 0.75) -> MocapTake:
    """Mocap owns upper face/head/gaze; lipsync owns articulation.

    ``mouth_weight`` is the lipsync share on mouth/jaw/tongue channels.
    Bilabial closure from lipsync (mouthClose > 0.8) seals fully.
    """
    for frame in take.frames:
        idx = min(len(curve.frames) - 1,
                  max(0, int(round(frame.t * curve.fps))))
        lip = curve.frames[idx] if curve.frames else {}
        viseme = curve.visemes[idx] if curve.visemes else "sil"
        seal = lip.get("mouthClose", 0.0) > 0.8
        for ch in _MOUTH:
            if ch in lip:
                w = 1.0 if seal and ch in ("mouthClose", "jawOpen") \
                    else mouth_weight
                frame.blendshapes[ch] = _clamp(
                    (1 - w) * frame.blendshapes.get(ch, 0.0)
                    + w * lip[ch])
        if "tongueOut" in lip:
            frame.blendshapes["tongueOut"] = _clamp(
                max(frame.blendshapes.get("tongueOut", 0.0),
                    lip["tongueOut"]))
        frame.visemes = {v: (1.0 if v == viseme else 0.0) for v in VISEMES}
        frame.source += "+lipsync"
    return take


def process(take: MocapTake, neutral_frames: int = 15,
            exaggeration: float = 1.0,
            lipsync_curve: LipsyncCurve | None = None,
            smooth: bool = True) -> MocapTake:
    """Calibrate -> smooth -> visemes -> optional lipsync fusion."""
    cal = Calibration.from_take(take, neutral_frames, exaggeration)
    for frame in take.frames:
        frame.blendshapes = cal.apply(frame.blendshapes)
    if smooth:
        smooth_take(take)
    for frame in take.frames:
        frame.visemes = derive_visemes(frame.blendshapes)
        frame.gaze = derive_gaze(frame.blendshapes)
    if lipsync_curve is not None:
        fuse_lipsync(take, lipsync_curve)
    take.meta.update({
        "neutral_frames": neutral_frames,
        "exaggeration": exaggeration,
        "neutral": {k: round(v, 4) for k, v in cal.neutral.items()
                    if v > 0.01},
        "lipsync_fused": lipsync_curve is not None,
        "tongue_note": "tongueOut needs blendshape capture (ARKit/"
                       "MediaPipe) or lipsync; landmarks cannot see it",
    })
    return take


# ---------------------------------------------------------------------------
# Exporters: Blender script, Rust snippet, editor spec
# ---------------------------------------------------------------------------

def blender_script(take: MocapTake, object_name: str = "Human") -> str:
    """Blender Python: keyframe 67 shape keys from this take.

    Run inside Blender (external GPL tool; script is our own output).
    Shape keys are matched by name; missing keys are reported, not fatal.
    """
    rows = []
    for f in take.frames:
        mw = f.morph_weights()
        rows.append((round(f.t * take.fps) + 1,
                     {k: round(v, 4) for k, v in mw.items() if v > 0.001}))
    return (
        '"""Facial mocap keyframes generated by rattle facial_mocap."""\n'
        "import bpy\n"
        f"OBJ = {object_name!r}\n"
        f"FPS = {take.fps!r}\n"
        f"ROWS = {rows!r}\n"
        "obj = bpy.data.objects[OBJ]\n"
        "keys = obj.data.shape_keys.key_blocks\n"
        "missing = set()\n"
        "bpy.context.scene.render.fps = int(FPS)\n"
        "for frame_no, weights in ROWS:\n"
        "    for name, value in weights.items():\n"
        "        block = keys.get(name)\n"
        "        if block is None:\n"
        "            missing.add(name); continue\n"
        "        block.value = value\n"
        "        block.keyframe_insert('value', frame=frame_no)\n"
        "print('mocap keyframed', len(ROWS), 'frames; missing', sorted(missing))\n"
    )


def rust_snippet() -> str:
    """Serde structs for rust-human to load rattle-facial-mocap/1."""
    return '''// Generated by rattle facial_mocap: load rattle-facial-mocap/1 JSON,
// sample weights by name onto the 67 morph targets (52 ARKit + viseme_*),
// head_pose onto the Head bone, gaze onto eye bones/morphs.
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
pub struct MocapTake {
    pub format: String,
    pub fps: f32,
    pub duration: f32,
    pub morphs: Vec<String>,
    pub frames: Vec<MocapFrame>,
}

#[derive(Deserialize)]
pub struct MocapFrame {
    pub t: f32,
    pub weights: HashMap<String, f32>,
    pub head_pose: Option<serde_json::Value>,
    pub gaze: HashMap<String, f32>,
    pub confidence: f32,
}

impl MocapTake {
    pub fn sample(&self, t: f32) -> HashMap<String, f32> {
        if self.frames.is_empty() { return HashMap::new(); }
        let pos = (t * self.fps).clamp(0.0, (self.frames.len() - 1) as f32);
        let i = pos.floor() as usize;
        let j = (i + 1).min(self.frames.len() - 1);
        let a = pos - i as f32;
        self.morphs.iter().map(|m| {
            let va = self.frames[i].weights.get(m).copied().unwrap_or(0.0);
            let vb = self.frames[j].weights.get(m).copied().unwrap_or(0.0);
            (m.clone(), va + (vb - va) * a)
        }).collect()
    }
}
'''


def editor_spec() -> dict:
    return {
        "format": "rattle-facial-mocap/1",
        "load": "fetch take JSON; sample weights by morph name each "
                "frame from the same clock as audio/idle animation",
        "morphs": "67 names = 52 ARKit + viseme_<15>; identical to "
                  "blender_rust GLB morph target names",
        "head_pose": "quaternion [x,y,z,w] or euler deg -> Head bone, "
                     "slerp between frames, clamp +/-60 deg",
        "gaze": "x/y -1..1 -> eye bone rotation or eyeLook morphs",
        "capture": "MediaPipe Face Landmarker (Apache-2.0) in browser/"
                   "Python, or ARKit coefficients from iPhone; POST "
                   "frames JSON to this pipeline, never raw video",
        "privacy": "blendshape coefficients only leave the device; "
                   "no face video upload, no identity recognition",
    }


# ---------------------------------------------------------------------------
# Synthetic performer (tests + demo; exaggerated reel-style sequence)
# ---------------------------------------------------------------------------

def synth_performer(fps: float = 30.0, duration: float = 6.0,
                    jitter: float = 0.015, seed: int = 7) -> MocapTake:
    """Deterministic exaggerated performance: neutral, smile, scream,
    tongue-out, wink, brow raise, grimace. Identity offset included
    (resting smile/brow) so calibration has something real to remove."""
    import random
    rng = random.Random(seed)
    beats = [  # (start, end, pose)
        (0.0, 1.0, {}),
        (1.0, 2.0, {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9,
                    "cheekSquintLeft": 0.6, "cheekSquintRight": 0.6,
                    "jawOpen": 0.25}),
        (2.0, 3.0, {"jawOpen": 1.0, "eyeWideLeft": 0.8,
                    "eyeWideRight": 0.8, "browInnerUp": 0.7,
                    "mouthStretchLeft": 0.5, "mouthStretchRight": 0.5}),
        (3.0, 4.0, {"tongueOut": 1.0, "jawOpen": 0.55,
                    "eyeBlinkLeft": 0.9, "mouthSmileLeft": 0.5,
                    "mouthSmileRight": 0.5}),
        (4.0, 5.0, {"browDownLeft": 0.85, "browDownRight": 0.85,
                    "noseSneerLeft": 0.8, "noseSneerRight": 0.8,
                    "mouthUpperUpLeft": 0.6, "mouthUpperUpRight": 0.6,
                    "jawForward": 0.5}),
        (5.0, 6.0, {"mouthPucker": 0.9, "mouthFunnel": 0.7,
                    "eyeLookOutLeft": 0.7, "eyeLookInRight": 0.7,
                    "browOuterUpLeft": 0.6, "browOuterUpRight": 0.6}),
    ]
    identity = {"mouthSmileLeft": 0.12, "mouthSmileRight": 0.10,
                "browDownLeft": 0.08, "browDownRight": 0.08}
    take = MocapTake(fps=fps)
    n = int(duration * fps) + 1
    for i in range(n):
        t = i / fps
        bs = {name: identity.get(name, 0.0) for name in ARKIT_52}
        for start, end, pose in beats:
            if start <= t < end:
                # Smoothstep in/out over 0.25 s at beat edges.
                edge = min((t - start) / 0.25, (end - t) / 0.25, 1.0)
                k = edge * edge * (3 - 2 * edge)
                for name, v in pose.items():
                    bs[name] = max(bs[name], v * k)
        for name in ARKIT_52:
            bs[name] = _clamp(bs[name] + rng.gauss(0, jitter))
        take.frames.append(MocapFrame(
            t=t, blendshapes=bs, source="synthetic",
            head_pose={"euler_deg": [round(6 * math.sin(t * 1.3), 2),
                                     round(10 * math.sin(t * 0.9), 2),
                                     0.0]}))
    take.meta = {"performer": "synthetic exaggerated sequence",
                 "identity_offset": identity}
    return take


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Facial mocap pipeline")
    ap.add_argument("input", nargs="?", help="frames JSON/CSV")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--neutral-frames", type=int, default=15)
    ap.add_argument("--exaggeration", type=float, default=1.0)
    ap.add_argument("--demo", action="store_true",
                    help="synthetic exaggerated performer")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--csv", dest="csv_out")
    ap.add_argument("--blender", dest="blender_out")
    args = ap.parse_args(argv)
    if args.demo:
        take = synth_performer(fps=args.fps)
    elif args.input:
        take = load_take(args.input, fps=args.fps)
    else:
        ap.error("input or --demo required")
    process(take, neutral_frames=args.neutral_frames,
            exaggeration=args.exaggeration)
    if args.json_out:
        take.to_json(args.json_out)
    if args.csv_out:
        take.to_csv(args.csv_out)
    if args.blender_out:
        Path(args.blender_out).write_text(blender_script(take))
    peak = {name: round(max(f.blendshapes.get(name, 0.0)
                            for f in take.frames), 3)
            for name in ("jawOpen", "tongueOut", "mouthSmileLeft",
                         "eyeBlinkLeft")}
    print(json.dumps({"frames": len(take.frames), "fps": take.fps,
                      "duration": round(take.duration, 2), "peak": peak}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
