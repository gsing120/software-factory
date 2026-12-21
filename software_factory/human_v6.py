"""Geometry v6: break the plateau with a leap, not tweaks.

V1 30.18, v2 30.71, v3 31.76, v4 32.24, v5 32.57 REJECT. V5 flaws:
starey eyes with pale lower lid, oversized forehead band, fringe
stubble, invisible pores, shirt dome with skin patches at the
shoulder, perfect collar, lips/nose/ears as slabs/paddles.

Root causes found by measurement (v5 probe):
- pore bump never fired: renderer gated pores on SSS >= 0.40 while
  v4/v5 skin SSS is 0.38. Fixed with explicit material bump_strength.
- nose tip protrudes ~45mm from the eye plane (reference ~25mm);
  iris 10mm (reference ~12mm); mouth 46mm wide (reference ~54mm);
  ears span 192mm (head width ~150mm); collar ring radius ~120mm
  around a ~55mm neck; garment dome 726mm wide.

V6 leap:
1. true eye rebuild: almond aperture (corners taper to the canthal
   line), iris/pupil/cornea enlarged, wetline + caruncle forward,
   upper lid fold hooding the iris top, lower lid raised so no pale
   sclera crescent shows;
2. reference-measured craniofacial proportions: landmark targets
   read off reference-tier1-v2.png, DNA-style scale parameters
   optimised by coordinate descent against landmark error, applied
   as piecewise z-remap + band x-taper; before/after error in mm;
3. hairline strand density/flow over the band with side-part sweep,
   crown lift, vellus lowered onto the forehead;
4. garment shoulder anatomy: cloth expanded over the deltoid, skin
   shrunk under cloth (no skin patches), collar narrowed/scooped
   with stronger irregularity;
5. renderer bump_strength for pores at portrait scale;
6. nose/lip/ear sculpt: nose pulled back and widened, lips widened
   and muted, ears moved in/up and flattened.

Keeps groom coherence, neural skin, atlas provenance, hierarchical
receipts from v3-v5. No human-like claim: Gurvir's eyes + HQI/blind
A/B gate (blind judgments 0).
"""
from __future__ import annotations

import dataclasses
import math
import random
import time
from pathlib import Path
from typing import Any

from .human_ab import ab_pre_gate, make_blind_manifest
from .human_groom import _strand_part, _tapered_widths, groom_metrics
from .human_hqi import score_human_build
from .human_v5 import build_v5
from .render import make_portrait_camera, render_parts_to_png

# Landmark targets (mm above chin / widths), measured as fractions of
# head height on reference-tier1-v2.png and scaled to a 235mm head.
# Estimates from the reference render, labelled as such in receipts.
REFERENCE_LANDMARKS_MM: dict[str, float] = {
    "mouth_z": 52.0, "nose_base_z": 78.0, "eye_z": 118.0,
    "brow_z": 138.0, "hairline_z": 185.0, "crown_z": 235.0,
    "jaw_width": 108.0, "cheek_width": 140.0, "temple_width": 130.0,
    "ipd": 64.0, "eye_width": 30.0, "iris_diameter": 12.0,
    "nose_width": 37.0, "mouth_width": 54.0, "ear_span": 158.0,
    "nose_protrusion": 33.0,
}


def _ss(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if b > a else 0.0
    return t * t * (3.0 - 2.0 * t)


def _clear(part) -> None:
    if getattr(part.mesh, "normals", None):
        part.mesh.normals = []
    if getattr(part, "normals", None):
        part.normals = []


def _bbox(part) -> tuple[float, float, float, float, float, float]:
    vs = part.mesh.vertices
    xs = [v[0] for v in vs]; ys = [v[1] for v in vs]; zs = [v[2] for v in vs]
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def measure_landmarks(parts: list, anchors: dict) -> dict[str, float]:
    """Landmarks in mm above chin, from part bboxes + anchors."""
    by = {p.name: p for p in parts}
    chin_z = 1.50698
    eye = anchors["eye_l"]
    out: dict[str, float] = {}
    out["mouth_z"] = (float(anchors["mouth_center"][2]) - chin_z) * 1000
    out["eye_z"] = (float(eye[2]) - chin_z) * 1000
    out["ipd"] = abs(float(eye[0])) * 2000
    if "nostril_wing_l" in by:
        out["nose_base_z"] = (_bbox(by["nostril_wing_l"])[4] - chin_z) * 1000
        out["nose_width"] = _bbox(by["nostril_wing_l"])[1] * 2000
    if "eyebrow_strands_l" in by:
        out["brow_z"] = (_bbox(by["eyebrow_strands_l"])[4] - chin_z) * 1000
    if "hairline_vellus" in by:
        out["hairline_z"] = (_bbox(by["hairline_vellus"])[4] - chin_z) * 1000
    if "hair_volume" in by:
        out["crown_z"] = (_bbox(by["hair_volume"])[5] - chin_z) * 1000
    if "eyelid_upper_l" in by:
        x0, x1, *_ = _bbox(by["eyelid_upper_l"])
        out["eye_width"] = (x1 - x0) * 1000
    if "eye_iris_l" in by:
        x0, x1, *_ = _bbox(by["eye_iris_l"])
        out["iris_diameter"] = (x1 - x0) * 1000
    if "lip_upper" in by:
        x0, x1, *_ = _bbox(by["lip_upper"])
        out["mouth_width"] = (x1 - x0) * 1000
    if "ear_helix_l" in by:
        out["ear_span"] = _bbox(by["ear_helix_l"])[1] * 2000
    if "nose_bridge" in by:
        out["nose_protrusion"] = (float(eye[1]) - _bbox(by["nose_bridge"])[2]) * 1000
    # Head widths from skin shell in z bands.
    skin = by.get("body_skin")
    if skin is not None:
        for key, zlo, zhi in (("jaw_width", chin_z + 0.01, chin_z + 0.045),
                              ("cheek_width", chin_z + 0.07, chin_z + 0.105),
                              ("temple_width", chin_z + 0.135, chin_z + 0.165)):
            xs = [abs(v[0]) for v in skin.mesh.vertices
                  if zlo < v[2] < zhi and abs(v[0]) < 0.11]
            out[key] = (max(xs) * 2000) if xs else 0.0
    return {k: round(v, 2) for k, v in out.items()}


def landmark_error_mm(measured: dict[str, float]) -> float:
    errs = [abs(measured[k] - REFERENCE_LANDMARKS_MM[k])
            for k in REFERENCE_LANDMARKS_MM if k in measured]
    return round(sum(errs) / len(errs), 3) if errs else float("inf")


# Optimisable scale parameters and how they move measured landmarks.
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "forehead_scale": (0.80, 1.30),   # brow->hairline->crown stretch
    "midface_scale": (0.85, 1.15),    # eye->nose->mouth
    "lowerface_scale": (0.85, 1.15),  # chin->mouth
    "jaw_taper": (0.80, 1.05),
    "cheek_taper": (0.82, 1.05),
    "temple_taper": (0.82, 1.05),
    "eye_scale": (1.0, 1.45),
    "iris_scale": (1.0, 1.40),
    "mouth_scale": (1.0, 1.24),
    "nose_width_scale": (0.95, 1.35),
    "ear_inset": (0.78, 1.0),
    "nose_pullback": (0.0, 0.65),
}


def _predicted(measured: dict[str, float], p: dict[str, float]) -> dict[str, float]:
    m = dict(measured)
    brow, eye = m.get("brow_z", 138.0), m.get("eye_z", 118.0)
    if "hairline_z" in m:
        m["hairline_z"] = brow + (m["hairline_z"] - brow) * p["forehead_scale"]
    if "crown_z" in m:
        m["crown_z"] = brow + (m["crown_z"] - brow) * p["forehead_scale"]
    if "nose_base_z" in m:
        m["nose_base_z"] = eye - (eye - m["nose_base_z"]) * p["midface_scale"]
    if "mouth_z" in m:
        m["mouth_z"] = m["mouth_z"] * p["lowerface_scale"]
    for key, par in (("jaw_width", "jaw_taper"), ("cheek_width", "cheek_taper"),
                     ("temple_width", "temple_taper"), ("eye_width", "eye_scale"),
                     ("iris_diameter", "iris_scale"), ("mouth_width", "mouth_scale"),
                     ("nose_width", "nose_width_scale"), ("ear_span", "ear_inset")):
        if key in m:
            m[key] = m[key] * p[par]
    if "nose_protrusion" in m:
        m["nose_protrusion"] = m["nose_protrusion"] * (1.0 - p["nose_pullback"])
    return m


def optimize_proportions(measured: dict[str, float], *,
                         rounds: int = 60) -> tuple[dict[str, float], dict[str, Any]]:
    """Coordinate descent on landmark error (training-loop style)."""
    p = {k: (lo + hi) / 2.0 if k != "nose_pullback" else 0.3
         for k, (lo, hi) in PARAM_BOUNDS.items()}
    # Start from identity-ish so the loop earns every move.
    p = {"forehead_scale": 1.0, "midface_scale": 1.0, "lowerface_scale": 1.0,
         "jaw_taper": 1.0, "cheek_taper": 1.0, "temple_taper": 1.0,
         "eye_scale": 1.0, "iris_scale": 1.0, "mouth_scale": 1.0,
         "nose_width_scale": 1.0, "ear_inset": 1.0, "nose_pullback": 0.0}
    best = landmark_error_mm(_predicted(measured, p))
    step = 0.08
    evals = 1
    for _ in range(rounds):
        improved = False
        for k, (lo, hi) in PARAM_BOUNDS.items():
            for delta in (step, -step):
                cand = dict(p)
                cand[k] = max(lo, min(hi, p[k] + delta))
                if cand[k] == p[k]:
                    continue
                err = landmark_error_mm(_predicted(measured, cand))
                evals += 1
                if err < best - 1e-9:
                    p, best, improved = cand, err, True
        if not improved:
            step *= 0.5
            if step < 0.002:
                break
    return p, {"evaluations": evals, "predicted_error_mm": best,
               "params": {k: round(v, 4) for k, v in p.items()}}


def apply_proportions(parts: list, anchors: dict,
                      p: dict[str, float]) -> dict[str, Any]:
    """Piecewise z-remap + band x-taper on head parts; neck widened."""
    chin_z = 1.50698
    eye_z = float(anchors["eye_l"][2])
    brow_z = eye_z + 0.021
    mouth_z = float(anchors["mouth_center"][2])
    # z control points: current -> target (absolute z).
    ctrl = [
        (chin_z - 0.06, chin_z - 0.06),
        (chin_z, chin_z),
        (mouth_z, chin_z + (mouth_z - chin_z) * p["lowerface_scale"]),
        (eye_z, eye_z),
        (brow_z, brow_z),
        (brow_z + 0.09, brow_z + 0.09 * p["forehead_scale"]),
        (1.74, brow_z + (1.74 - brow_z) * p["forehead_scale"]),
    ]

    def remap_z(z: float) -> float:
        if z <= ctrl[0][0]:
            return z
        for (x0, y0), (x1, y1) in zip(ctrl, ctrl[1:]):
            if x0 <= z <= x1:
                t = (z - x0) / max(1e-9, x1 - x0)
                return y0 + t * (y1 - y0)
        return ctrl[-1][1] + (z - ctrl[-1][0]) * p["forehead_scale"]

    head_prefixes = ("eye_", "eyelid", "eyebrow", "eyelash", "lid_margin",
                     "tear_", "caruncle", "plica", "supratarsal", "nose_",
                     "nostril", "columella", "lip_", "vermilion",
                     "philtrum", "mouth_", "oral_", "teeth", "gum_",
                     "tongue", "ear_", "hair", "scalp")
    moved = 0
    for part in parts:
        name = part.name
        is_head = name.startswith(head_prefixes)
        if name != "body_skin" and not is_head:
            continue
        new = []
        for (x, y, z) in part.mesh.vertices:
            if z > chin_z - 0.07 and abs(x) < 0.13:
                if name in ("body_skin", "hair_volume", "scalp_undercoat",
                            "hairline_vellus", "hairline_rooting"):
                    def _g(c: float, w: float) -> float:
                        return math.exp(-(((z - c) / w) ** 2))
                    taper = 1.0 \
                        - (1.0 - p["jaw_taper"]) * _g(chin_z + 0.028, 0.034) \
                        - (1.0 - p["cheek_taper"]) * _g(eye_z - 0.032, 0.038) \
                        - (1.0 - p["temple_taper"]) * _g(brow_z + 0.030, 0.045)
                    x *= max(0.78, taper)
                z = remap_z(z)
                moved += 1
            elif name == "body_skin" and chin_z - 0.09 < z < chin_z + 0.01 \
                    and abs(x) < 0.075:
                x *= 1.14            # thicker neck, reference-like
                y = y * 1.10 if y < 0 else y
            if name in ("hair_volume", "scalp_undercoat") and y < -0.055 and z > brow_z + 0.015:
                z -= 0.013 * _ss(-0.055, -0.10, y) if y < -0.055 else 0.0
            new.append((x, y, z))
        part.mesh.vertices = new
        _clear(part)
    return {"vertices_moved": moved}


def rebuild_eyes(parts: list, anchors: dict, p: dict[str, float]) -> dict[str, Any]:
    """Almond aperture, bigger iris, wetline/caruncle forward, lid fold."""
    report: dict[str, Any] = {"eye_scale": p["eye_scale"],
                              "iris_scale": p["iris_scale"], "parts": []}
    for part in parts:
        name = part.name
        if not name.startswith(("eye_", "eyelid", "lid_margin", "tear_",
                                "caruncle", "plica", "supratarsal",
                                "eyelash")):
            continue
        side = "_l" if name.endswith("_l") else "_r"
        eye = anchors["eye_l" if side == "_l" else "eye_r"]
        ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
        sgn = 1.0 if ex > 0 else -1.0
        new, ao = [], []
        for (x, y, z) in part.mesh.vertices:
            dx, dz = x - ex, z - ez
            # Almond: widen, taper height toward the canthi.
            corner = _ss(0.006, 0.016, abs(dx))
            x = ex + dx * (p["eye_scale"] * 0.82 if name.startswith(("tear_", "lid_margin")) else p["eye_scale"])
            z = ez + dz * (1.0 - 0.38 * corner)
            if name.startswith(("eye_iris", "eye_pupil", "eye_cornea")):
                x = ex + (x - ex) * (p["iris_scale"] / p["eye_scale"])
                z = ez + (z - ez) * 1.12
                y -= 0.0012                      # iris sits forward
            if name.startswith("eyelid_upper"):
                # Fold hoods the iris top; margin follows almond curve.
                belly = max(0.0, 1.0 - ((x - ex) / 0.017) ** 2)
                z -= 0.0026 * belly
                y -= 0.0010 * belly
            if name.startswith("eyelid_lower"):
                z += 0.0014                      # no pale sclera crescent
                y -= 0.0008
            if name.startswith(("tear_", "lid_margin_lower")):
                y -= 0.0016                      # wetline catches light
                z += 0.0006
            if name.startswith(("caruncle", "plica")):
                x = ex - sgn * 0.0135 + (x - (ex - sgn * 0.012)) * 1.7
                z = ez + (z - ez) * 1.5
                y -= 0.0022
            if name.startswith("supratarsal"):
                z += 0.0022                      # fold line above margin
                y += 0.0015
            new.append((x, y, z))
            # AO: shadow under upper margin, lit wetline.
            if name.startswith(("eye_sclera", "eye_iris")):
                t = _ss(ez + 0.001, ez + 0.009, z)
                ao.append(round(1.0 - 0.62 * t, 4))
            elif name.startswith("eyelid_upper"):
                ao.append(0.78)
            elif name.startswith("eyelid_lower"):
                ao.append(0.88)
            else:
                ao.append(1.0)
        part.mesh.vertices, part.ao = new, ao
        _clear(part)
        report["parts"].append(name)
    return report


def sculpt_organs(parts: list, anchors: dict, p: dict[str, float]) -> dict[str, Any]:
    """Nose back+wider, lips wider+back, ears in/up/flat."""
    eye_y = float(anchors["eye_l"][1])
    mouth_z = float(anchors["mouth_center"][2])
    touched = []
    for part in parts:
        name = part.name
        verts = part.mesh.vertices
        if name.startswith(("nose_", "nostril", "columella")):
            new = []
            for (x, y, z) in verts:
                x *= 1.02 if name == "nose_bridge" else p["nose_width_scale"]
                # Pull protrusion back toward the face plane.
                depth = max(0.0, (eye_y - 0.020) - y)
                y += depth * p["nose_pullback"]
                # Tip/alae sit a touch higher: shorter-looking nose.
                if z < mouth_z + 0.035:
                    z += 0.0025
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); touched.append(name)
        elif name.startswith(("lip_", "vermilion", "mouth_line",
                              "oral_cavity", "philtrum")):
            new = []
            for (x, y, z) in verts:
                x *= p["mouth_scale"]
                y += max(0.0, -0.100 - y) * 0.18     # less slab protrusion
                if name == "lip_lower":
                    z = mouth_z + (z - mouth_z) * 1.08
                if name == "lip_upper":
                    z = mouth_z + (z - mouth_z) * 0.98
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); touched.append(name)
        elif name.startswith("ear_"):
            sgn = 1.0 if name.endswith("_l") else -1.0
            new = []
            for (x, y, z) in verts:
                x *= p["ear_inset"]
                # Flatten paddle thickness, top tilts back.
                x = sgn * (abs(x) - 0.004 * _ss(1.60, 1.66, z))
                z += 0.006
                y += 0.004 * _ss(1.58, 1.66, z)
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); touched.append(name)
    return {"parts_touched": len(touched)}


def hairline_flow_part(parts: list, anchors: dict, *, count: int = 2300,
                       seed: int = 20261221):
    """Dense side-part flow strands over the hairline band + crown."""
    skin = next((q for q in parts if q.name == "body_skin"), None)
    if skin is None:
        return None, {"strands": 0}
    brow_z = float(anchors["eye_l"][2]) + 0.021
    front: dict[tuple[int, int], float] = {}
    for (x, y, z) in skin.mesh.vertices:
        if brow_z + 0.01 < z < brow_z + 0.16 and abs(x) < 0.09 and y < -0.02:
            key = (round(x / 0.004), round(z / 0.004))
            if key not in front or y < front[key]:
                front[key] = y

    def skin_y(x: float, z: float) -> float | None:
        best = None
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                y = front.get((round(x / 0.004) + dx, round(z / 0.004) + dz))
                if y is not None and (best is None or y < best):
                    best = y
        return best

    rng = random.Random(seed)
    strands = []
    tries = 0
    while len(strands) < count and tries < count * 10:
        tries += 1
        x = rng.gauss(0.0, 0.040)
        if abs(x) > 0.080:
            continue
        recession = 0.016 * _ss(0.048, 0.080, abs(x))
        # Roots spread through the band, not a stubble line.
        z = brow_z + 0.016 + recession + rng.uniform(0.0, 0.050)
        y = skin_y(x, z)
        if y is None:
            continue
        root = (x, y - 0.0012, z)
        length = rng.uniform(0.030, 0.055)
        # Side-part flow: sweep toward +x and back, hugging scalp.
        dx = length * rng.uniform(0.25, 0.55)
        points = [root]
        for step in range(1, 6):
            t = step / 5.0
            points.append((
                x + dx * t,
                y - 0.0012 - 0.0030 * math.sin(math.pi * t)
                + length * 0.85 * t * t,
                z + length * (0.40 * t - 0.22 * t * t)))
        strands.append((points, _tapered_widths(5, 0.00022, 0.00004),
                        rng.random(), (0.0, -1.0, 0.0)))
    part = _strand_part("hairline_flow", "hair", "hair", strands,
                        "hairline-flow")
    return part, {"strands": len(strands), "flow": "side_part_+x"}


def garment_anatomy(parts: list, anchors: dict) -> dict[str, Any]:
    """Cloth over deltoid, skin under cloth, collar narrowed/scooped."""
    report: dict[str, Any] = {"parts": []}
    for part in parts:
        verts = part.mesh.vertices
        if not verts:
            continue
        if part.name == "body_skin":
            new = []
            for (x, y, z) in verts:
                # Shrink shoulder/arm-top skin so cloth covers it.
                w = _ss(0.11, 0.20, abs(x)) * _ss(1.18, 1.34, z) \
                    * (1.0 - _ss(1.44, 1.50, z))
                x *= 1.0 - 0.10 * w
                if y < 0:
                    y *= 1.0 - 0.08 * w
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); report["parts"].append("body_skin_shoulder")
        elif part.name == "garment_top":
            zs = [v[2] for v in verts]
            z_hi = max(zs)
            new, ao = [], []
            for (x, y, z) in verts:
                # Deltoid cap: cloth expands over the shoulder point,
                # then slopes down the arm instead of a dome shelf.
                cap = _ss(0.13, 0.22, abs(x)) * (1.0 - _ss(0.30, 0.38, abs(x))) \
                    * _ss(z_hi - 0.20, z_hi - 0.04, z)
                r = math.hypot(x, y) or 1.0
                x += cap * 0.016 * x / r
                y += cap * 0.016 * y / r
                z += cap * 0.020 - 0.045 * _ss(0.20, 0.36, abs(x)) \
                    * _ss(z_hi - 0.16, z_hi - 0.02, z)
                # Chest narrower than the v5 dome.
                x *= 1.0 - 0.07 * _ss(z_hi - 0.30, z_hi, z)
                ang = math.atan2(y, x)
                fold = 0.0030 * math.sin(ang * 7.0 + z * 18.0 + 0.7) \
                    * _ss(z_hi - 0.03, z_hi - 0.28, z) if z < z_hi - 0.03 else 0.0
                x += fold * x / r
                y += fold * y / r
                new.append((x, y, z))
                ao.append(round(1.0 - 0.16 * cap, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); report["parts"].append(part.name)
        elif part.name == "garment_collar":
            zs = [v[2] for v in verts]
            z_lo, z_hi = min(zs), max(zs)
            new, ao = [], []
            for (x, y, z) in verts:
                ang = math.atan2(y, x)
                # Narrower ring hugging the neck, worn irregularity.
                wob = 1.0 + 0.030 * math.sin(ang * 5.0 + 1.3) \
                    + 0.016 * math.sin(ang * 11.0 + 0.4)
                x *= 0.84 * wob
                y *= 0.92 * wob
                front = 1.0 - _ss(-0.070, -0.015, y) if y < -0.015 else 0.0
                z -= 0.010 * front * _ss(z_lo, z_hi, z)   # deep front scoop
                z += 0.003 * math.sin(ang * 3.0)
                new.append((x, y, z))
                z += 0.003
                ao.append(round(0.58 + 0.12 * math.sin(ang * 5.0 + 1.3), 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); report["parts"].append(part.name)
    return report


def build_v6(*, groom_strands: int = 3400, texture_res: int = 256,
             neural_amplitude: float = 0.35, **dna_overrides: Any):
    """Returns (build, materials, light, receipt_dict)."""
    build, materials, light, receipt = build_v5(
        groom_strands=groom_strands, texture_res=texture_res,
        neural_amplitude=neural_amplitude, **dna_overrides)
    anchors = build.metadata["anchors"]
    before = measure_landmarks(build.parts, anchors)
    params, opt = optimize_proportions(before)
    receipt["v6_landmarks"] = {
        "reference_targets_mm": REFERENCE_LANDMARKS_MM,
        "targets_source": "fractions measured on reference-tier1-v2.png, "
                          "scaled to 235mm head; estimates",
        "before_mm": before,
        "before_error_mm": landmark_error_mm(before),
        "optimizer": opt,
    }
    receipt["v6_proportions"] = apply_proportions(build.parts, anchors, params)
    receipt["v6_eyes"] = rebuild_eyes(build.parts, anchors, params)
    receipt["v6_organs"] = sculpt_organs(build.parts, anchors, params)
    flow, flow_report = hairline_flow_part(build.parts, anchors)
    if flow is not None:
        head_bone = build.skeleton.joint_index.get("head", 0) \
            if getattr(build, "skeleton", None) else 0
        n_v = len(flow.mesh.vertices)
        flow.tangents = [(1.0, 0.0, 0.0, 1.0)] * n_v
        flow.joints = [(head_bone, 0, 0, 0)] * n_v
        flow.weights = [(1.0, 0.0, 0.0, 0.0)] * n_v
        build.parts.append(flow)
    receipt["v6_hairline_flow"] = flow_report
    receipt["v6_garment"] = garment_anatomy(build.parts, anchors)
    after = measure_landmarks(build.parts, anchors)
    receipt["v6_landmarks"]["after_mm"] = after
    receipt["v6_landmarks"]["after_error_mm"] = landmark_error_mm(after)

    materials = dict(materials)
    # Pores finally visible: explicit bump (v5 gate bug: SSS 0.38 < 0.40).
    materials["skin"] = dataclasses.replace(
        materials["skin"], bump_strength=1.05, roughness=0.58,
        subsurface_weight=0.42, uv_repeat=4.0)
    if "eyelid" in materials:
        materials["eyelid"] = dataclasses.replace(
            materials["eyelid"], bump_strength=0.7, color_hex="#D9B48C")
    if "lips" in materials:
        materials["lips"] = dataclasses.replace(
            materials["lips"], bump_strength=0.9, color_hex="#9A5F52",
            roughness=0.48)
    for key, hexv, rough in (("eye_sclera", "#E8E2D8", 0.32),
                             ("caruncle", "#B06A5E", 0.45),
                             ("lid_margin", "#8A5A4C", 0.5),
                             ("tear_film", "#C9A189", 0.25)):
        if key in materials:
            materials[key] = dataclasses.replace(
                materials[key], color_hex=hexv, roughness=rough)
    if "scalp_shadow" in materials:
        materials["scalp_shadow"] = dataclasses.replace(
            materials["scalp_shadow"], color_hex="#2E241C", roughness=0.85)
    receipt["groom_metrics"] = groom_metrics(build.parts)
    return build, materials, light, receipt


def render_v6(path: str | Path, *, width: int = 720, height: int = 900,
              supersample: int = 2, **build_kw: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    build, materials, light, receipt = build_v6(**build_kw)
    build_seconds = time.perf_counter() - t0
    anc = build.metadata["anchors"]
    cam = make_portrait_camera(anc["head_center"], float(anc["head_radius"]),
                               focal_mm=build.dna.camera_focal_mm,
                               width=width, height=height,
                               name="hero_portrait_85mm")
    out = render_parts_to_png(build.parts, materials, cam, Path(path),
                              lights=light, shadows=True,
                              textures=build.textures,
                              supersample=supersample)
    score = score_human_build(
        build, render_stats={"groom_orientation_coherence":
                             receipt["groom_metrics"]["orientation_coherence"]})
    raw_dims = score.get("dimension_scores") or score.get("dimensions") or {}
    dims = {k: round(float(v["score"] if isinstance(v, dict) else v), 2)
            for k, v in raw_dims.items()}
    receipt.update({
        "render": {"path": str(path), "sha256": out.png_sha256,
                   "width": width, "height": height,
                   "supersample": supersample,
                   "render_seconds": round(out.render_seconds, 2),
                   "build_seconds": round(build_seconds, 2)},
        "parts": len(build.parts),
        "triangles": sum(len(p.mesh.triangles) for p in build.parts),
        "hqi": round(float(score.get("hqi", score.get("score", 0.0))), 4),
        "dimensions": dims,
        "verdict": score.get("verdict", "REJECT"),
        "ab_pre_gate": ab_pre_gate(dims) if dims else None,
        "blind_judgments": 0,
        "comparison": {"v1_hqi": 30.18, "v2_hqi": 30.71, "v3_hqi": 31.76,
                       "v4_hqi": 32.2357, "v5_hqi": 32.5742,
                       "blind_judgments": 0},
    })
    return receipt


def side_by_side(paths: list[str | Path], out_path: str | Path,
                 *, height: int = 900) -> Path:
    from .human_v4 import side_by_side as _sbs
    return _sbs(paths, out_path, height=height)


def blind_manifest_v6(candidate: str | Path, references: list[str | Path]):
    pairs = make_blind_manifest([candidate], references, seed=20261221)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]
