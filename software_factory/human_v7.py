"""Geometry v7: surface form on v6 proportions.

V6 landmark error 11.28 -> 3.12mm, HQI 32.44 REJECT: proportions
right, surface wrong. Nose blobby/under-projected, fringe line on
the forehead, grey crescents under the eyes, collar wings, garment
dome with black notches, lips a thin dark line, brows painted.

V7 sculpts real surface form onto the v6 base without moving the
landmarks (error must stay <= 3.5mm):
1. nose: narrow bridge, defined dorsum ridge with sidewall shadow,
   projected tip, flared alar wings, recessed dark nostrils,
   columella; base raised so the nose reads shorter, not longer;
2. eye sockets: orbital hollow + brow hood sculpted into the skin
   shell, upper lid hooding the iris, lower lid raised over the
   grey sclera crescent, lower lashes thinned, warm lid AO;
3. lips: vermilion volume (centre bulge, cupid's bow, corner tuck),
   mouth closed so no dark oral gap line, muted colour;
4. ears: taller, flared at the top, concha shadow, helix highlight;
5. hairline: fringe band broken into an irregular arch, strands
   swept back/up in side-part flow, scalp undercoat edge pushed
   back so no straight dark line crosses the forehead;
6. brows: half the strands dropped, band thinned, lighter material
   so individual strands read instead of a painted bar;
7. garment: collar flattened onto the chest (no wings), shoulder
   slope lowered, dome narrowed, notch AO lifted.

Keeps groom coherence, neural skin, atlas provenance, hierarchical
receipts from v3-v6. No human-like claim: Gurvir's eyes + HQI/blind
A/B gate (blind judgments 0).
"""
from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path
from typing import Any

from .human_ab import ab_pre_gate, make_blind_manifest
from .human_groom import groom_metrics
from .human_hqi import score_human_build
from .human_v6 import build_v6, landmark_error_mm, measure_landmarks
from .render import make_portrait_camera, render_parts_to_png


def _ss(a: float, b: float, x: float) -> float:
    # Handles reversed edges (a > b) as a falling smoothstep.
    t = max(0.0, min(1.0, (x - a) / (b - a))) if b != a else 0.0
    return t * t * (3.0 - 2.0 * t)


def _g(x: float, c: float, w: float) -> float:
    return math.exp(-(((x - c) / w) ** 2))


def _clear(part) -> None:
    if getattr(part.mesh, "normals", None):
        part.mesh.normals = []
    if getattr(part, "normals", None):
        part.normals = []


def nose_width_factor(z: float) -> float:
    """Bridge narrow at top, dorsum widening to the tip."""
    return 1.30 + 0.22 * _ss(1.635, 1.590, z) if z < 1.635 else 1.30


def sculpt_skin_surface(parts: list, anchors: dict) -> dict[str, Any]:
    """Orbital hollow, brow hood, cheek plane, nasolabial, chin pad."""
    eye_z = float(anchors["eye_l"][2])
    eye_x = abs(float(anchors["eye_l"][0]))
    moved = 0
    for part in parts:
        if part.name != "body_skin":
            continue
        new, ao = [], []
        old_ao = part.ao or [1.0] * len(part.mesh.vertices)
        for i, (x, y, z) in enumerate(part.mesh.vertices):
            a = old_ao[i] if i < len(old_ao) else 1.0
            if y < -0.055 and 1.50 < z < 1.70 and abs(x) < 0.10:
                ax = abs(x)
                # Orbital hollow: socket sinks around each eye.
                hollow = _g(ax, eye_x, 0.024) * _g(z, eye_z + 0.002, 0.020)
                y += 0.0045 * hollow
                a *= 1.0 - 0.18 * hollow
                # Brow hood ridge above the socket.
                hood = _g(ax, eye_x, 0.026) * _g(z, eye_z + 0.024, 0.009)
                y -= 0.0032 * hood
                # Cheekbone plane, then hollow below it.
                cheek = _g(ax, 0.052, 0.020) * _g(z, eye_z - 0.038, 0.016)
                y -= 0.0028 * cheek
                under = _g(ax, 0.046, 0.022) * _g(z, eye_z - 0.068, 0.014)
                y += 0.0022 * under
                a *= 1.0 - 0.10 * under
                # Nasolabial fold shadow from ala to mouth corner.
                fold = _g(ax, 0.026 + 0.35 * max(0.0, 1.585 - z), 0.006) \
                    * _ss(1.545, 1.565, z) * (1.0 - _ss(1.588, 1.600, z))
                y += 0.0018 * fold
                a *= 1.0 - 0.22 * fold
                # Philtrum groove + chin pad.
                y += 0.0012 * _g(x, 0.0, 0.0035) * _g(z, 1.570, 0.006)
                y -= 0.0026 * _g(x, 0.0, 0.020) * _g(z, 1.522, 0.012)
                # Temple hollow so the forehead is not a slab.
                temp = _g(ax, 0.062, 0.016) * _g(z, eye_z + 0.045, 0.024)
                y += 0.0024 * temp
                moved += 1
            new.append((x, y, z))
            ao.append(round(max(0.30, min(1.0, a)), 4))
        part.mesh.vertices, part.ao = new, ao
        _clear(part)
    return {"vertices_sculpted": moved}


def sculpt_nose(parts: list, anchors: dict) -> dict[str, Any]:
    touched = []
    for part in parts:
        name = part.name
        if name == "nose_bridge":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Width profile: narrow bridge, broad tip.
                x *= nose_width_factor(z)
                # Dorsum ridge: centre projects, sidewalls fall back.
                ridge = _g(x, 0.0, 0.007)
                dorsum = _ss(1.640, 1.615, z) * (1.0 - _ss(1.580, 1.575, z))
                y -= 0.0003 * ridge * dorsum
                y += 0.0014 * (1.0 - ridge) * dorsum
                # Tip ball: projected, slightly down-turned.
                tip = _g(z, 1.590, 0.011) * _g(x, 0.0, 0.014)
                y -= 0.0030 * tip
                z -= 0.0018 * tip
                # Base raised: shorter-reading nose, landmark offset.
                z += 0.0040 * _ss(1.600, 1.578, z)
                new.append((x, y, z))
                # AO: bright dorsum, shadowed sidewalls + alar groove.
                groove = _g(abs(x), 0.015, 0.004) * _g(z, 1.588, 0.010)
                ao.append(round(max(0.90, 1.0 - 0.05 * (1.0 - ridge) * dorsum
                                    - 0.07 * groove), 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("nostril_wing"):
            sgn = 1.0 if name.endswith("_l") else -1.0
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Alar flare: out, forward at the rim, base up.
                flare = _ss(0.010, 0.019, abs(x))
                x += sgn * 0.0012 * flare
                y -= 0.0018 * flare * _g(z, 1.586, 0.008)
                z += 0.0045 * _ss(1.596, 1.578, z)
                new.append((x, y, z))
                ao.append(0.96)
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("nostril"):
            # Recess and darken the openings.
            part.mesh.vertices = [(x, y + 0.0035, z + 0.0038)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.30] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name == "columella":
            part.mesh.vertices = [(x * 1.25, y - 0.0022, z + 0.0032)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.72] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
    return {"parts": touched}


def sculpt_eyes(parts: list, anchors: dict) -> dict[str, Any]:
    touched = []
    for part in parts:
        name = part.name
        if name.startswith("eyelid_upper"):
            side = "_l" if name.endswith("_l") else "_r"
            ex = float(anchors["eye_l" if side == "_l" else "eye_r"][0])
            ez = float(anchors["eye_l"][2])
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                belly = max(0.0, 1.0 - ((x - ex) / 0.016) ** 2)
                margin = _ss(ez + 0.008, ez + 0.001, z)
                z -= 0.0012 * belly * margin      # hood the iris top
                y += 0.0016 * belly
                # Fold shadow above the margin, lit lid below it.
                ao.append(round(0.80 + 0.16 * margin, 4))
                new.append((x, y, z))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("eyelid_lower"):
            ez = float(anchors["eye_l"][2])
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Raise over the grey sclera crescent.
                z += 0.0022 * _ss(ez - 0.002, ez - 0.009, z) + 0.0008
                y += 0.0030
                ao.append(0.90)
                new.append((x, y, z))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith(("eye_sclera", "eye_iris", "eye_pupil",
                              "eye_cornea")):
            ez = float(anchors["eye_l"][2])
            if name.startswith("eye_sclera"):
                # Almond flatten: no white ball below the iris.
                part.mesh.vertices = [
                    (x, y, ez + (z - ez) * 0.70)
                    for (x, y, z) in part.mesh.vertices]
            else:
                part.mesh.vertices = [
                    (x, y - 0.0010, ez - 0.0016 + (z - ez) * 1.20)
                    for (x, y, z) in part.mesh.vertices]
            _clear(part)
            # Shadow only above the iris; no grey crescent below.
            part.ao = [round(1.0 - 0.45 * _ss(ez + 0.004, ez + 0.010, z)
                             - 0.28 * _ss(ez - 0.004, ez - 0.010, z), 4)
                       for (_x, _y, z) in part.mesh.vertices]
            touched.append(name)
        elif name.startswith("tear_meniscus"):
            part.mesh.vertices = [(x, y + 0.0012, z + 0.0016)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.94] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name.startswith("lid_margin_lower"):
            part.mesh.vertices = [(x, y + 0.0008, z + 0.0022)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.90] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name.startswith("eyelash_lower"):
            _thin_strands(part, keep_every=2)
            part.mesh.vertices = [(x, y + 0.0010, z + 0.0018)
                                  for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
    return {"parts": touched}


def _thin_strands(part, *, keep_every: int = 2,
                  verts_per_strand: int = 16) -> int:
    """Drop whole strands (prism groups) so gaps read between hairs."""
    verts = part.mesh.vertices
    n_strands = len(verts) // verts_per_strand
    if n_strands < 2:
        return 0
    keep = [s for s in range(n_strands)
            if s % keep_every != keep_every - 1] if keep_every > 2 else \
        [s for s in range(n_strands) if s % keep_every == 0]
    remap: dict[int, int] = {}
    new_verts = []
    for s in keep:
        for i in range(s * verts_per_strand, (s + 1) * verts_per_strand):
            remap[i] = len(new_verts)
            new_verts.append(verts[i])
    part.mesh.triangles = [
        (remap[a], remap[b], remap[c])
        for (a, b, c) in part.mesh.triangles
        if a in remap and b in remap and c in remap]
    part.mesh.vertices = new_verts
    if part.uvs and len(part.uvs) == len(verts):
        part.uvs = [part.uvs[i] for i in sorted(remap, key=remap.get)]
    if part.ao and len(part.ao) == len(verts):
        part.ao = [part.ao[i] for i in sorted(remap, key=remap.get)]
    part.normals = []
    if part.joints and len(part.joints) == len(verts):
        part.joints = [part.joints[i] for i in sorted(remap, key=remap.get)]
        part.weights = [part.weights[i]
                        for i in sorted(remap, key=remap.get)]
        part.tangents = [part.tangents[i]
                         for i in sorted(remap, key=remap.get)]
    return n_strands - len(keep)


def sculpt_lips(parts: list, anchors: dict) -> dict[str, Any]:
    mouth_z = float(anchors["mouth_center"][2])
    touched = []
    for part in parts:
        name = part.name
        if name in ("lip_upper", "lip_lower"):
            upper = name == "lip_upper"
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                centre = _g(x, 0.0, 0.016)
                corner = _ss(0.018, 0.027, abs(x))
                # Vermilion volume: centre bulge, corners tuck back.
                y -= 0.0026 * centre
                y += 0.0042 * corner
                if upper:
                    # Cupid's bow peaks, centre notch, close the gap.
                    z += 0.0007 * _g(abs(x), 0.006, 0.0035) \
                        * _ss(mouth_z + 0.004, mouth_z + 0.010, z)
                    z -= 0.0016 * _ss(mouth_z + 0.003, mouth_z, z)
                else:
                    z += 0.0018 * _ss(mouth_z - 0.003, mouth_z, z)
                    z -= 0.0012 * centre * _ss(mouth_z - 0.004,
                                                mouth_z - 0.009, z)
                new.append((x, y, z))
                # Lit belly, shadow toward the mouth line + corners.
                line = _g(z, mouth_z, 0.0025)
                ao.append(round(max(0.55, 1.0 - 0.30 * line
                                    - 0.18 * corner), 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("vermilion_border"):
            part.mesh.vertices = [
                (x, y - 0.0026 * _g(x, 0.0, 0.016)
                 + 0.0034 * _ss(0.018, 0.027, abs(x)),
                 min(z, mouth_z + 0.0078) - 0.0012 * _g(abs(x), 0.006, 0.004)
                 * _ss(mouth_z + 0.004, mouth_z + 0.009, z))
                for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
        elif name == "mouth_line":
            # Closed mouth: line recessed, corners tucked.
            part.mesh.vertices = [
                (x, y + 0.0030 + 0.003 * _ss(0.016, 0.026, abs(x)), z)
                for (x, y, z) in part.mesh.vertices]
            part.ao = [0.62] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name in ("oral_cavity", "teeth_upper", "teeth_lower",
                      "gum_upper", "gum_lower", "tongue"):
            part.mesh.vertices = [(x, y + 0.005, z)
                                  for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
    return {"parts": touched}


def sculpt_ears(parts: list) -> dict[str, Any]:
    touched = []
    for part in parts:
        if not part.name.startswith("ear_"):
            continue
        sgn = 1.0 if part.name.endswith("_l") else -1.0
        new, ao = [], []
        for (x, y, z) in part.mesh.vertices:
            top = _ss(1.615, 1.655, z)
            x += sgn * (0.0042 + 0.0042 * top)     # flare off the skull
            z = 1.625 + (z - 1.625) * 1.08          # taller pinna
            y = -0.002 + (y + 0.002) * 1.14         # wider front-back
            new.append((x, y, z))
            if "concha" in part.name or "canal" in part.name:
                ao.append(0.55)
            elif "helix" in part.name:
                ao.append(1.0)
            else:
                ao.append(0.92)
        part.mesh.vertices, part.ao = new, ao
        _clear(part); touched.append(part.name)
    return {"parts": touched}


def hairline_arch(parts: list, anchors: dict) -> dict[str, Any]:
    """Break the straight fringe band into an irregular swept arch."""
    report: dict[str, Any] = {"parts": []}
    for part in parts:
        name = part.name
        if name in ("hairline_flow", "hairline_rooting",
                    "hairline_vellus"):
            new = []
            for (x, y, z) in part.mesh.vertices:
                # Arch: centre higher, temples recede, deterministic
                # per-column jitter so no straight line survives.
                arch = 0.010 * (1.0 - _ss(0.0, 0.055, abs(x))) \
                    - 0.006 * _ss(0.045, 0.075, abs(x))
                jitter = 0.0014 * math.sin(x * 613.0) \
                    + 0.0010 * math.sin(x * 149.0 + 1.7)
                low = _ss(1.700, 1.664, z)          # strongest at roots
                z += (arch + jitter) * low + 0.009 * low
                y += 0.009 * low                     # sweep back
                x += 0.004 * low                     # side-part flow
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); report["parts"].append(name)
        elif name == "scalp_undercoat":
            new = []
            for (x, y, z) in part.mesh.vertices:
                # Front lower edge pushed back/up: no dark band line.
                edge = _ss(-0.055, -0.100, y) * _ss(1.705, 1.665, z)
                y += 0.018 * edge
                z += 0.012 * edge
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); report["parts"].append(name)
        elif name == "hair_volume":
            new = []
            for (x, y, z) in part.mesh.vertices:
                edge = _ss(-0.070, -0.105, y) * _ss(1.700, 1.660, z)
                arch = 0.008 * (1.0 - _ss(0.0, 0.055, abs(x)))
                jitter = 0.0012 * math.sin(x * 521.0 + 0.6)
                z += (arch + jitter + 0.007) * edge
                y += 0.008 * edge
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); report["parts"].append(name)
    return report


def sculpt_brows(parts: list) -> dict[str, Any]:
    dropped = 0
    for part in parts:
        if not part.name.startswith("eyebrow_strands"):
            continue
        dropped += _thin_strands(part, keep_every=3)
        # Thin the band, slight arch lift at the centre.
        new = []
        for (x, y, z) in part.mesh.vertices:
            z = 1.650 + (z - 1.653) * 0.70
            y += 0.0012
            new.append((x, y, z))
        part.mesh.vertices = new
        part.material = "brow_hair"
        _clear(part)
    return {"strands_dropped": dropped}


def garment_fix(parts: list) -> dict[str, Any]:
    report: dict[str, Any] = {"parts": []}
    for part in parts:
        if part.name == "garment_collar":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Flatten the wings onto the chest, hug the neck.
                x *= 0.82
                y *= 0.90
                z = 1.476 + (z - 1.462) * 0.50
                front = _ss(-0.015, -0.070, y)
                z -= 0.008 * front
                new.append((x, y, z))
                ao.append(0.88)
            part.mesh.vertices, part.ao = new, ao
            _clear(part); report["parts"].append(part.name)
        elif part.name == "garment_top":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                top = _ss(1.30, 1.47, z)
                # Shoulder slope: outer top drops, dome narrows.
                z -= 0.055 * _ss(0.14, 0.34, abs(x)) * top
                x *= 1.0 - 0.06 * top
                if y < 0:
                    y *= 1.0 - 0.10 * top * _ss(0.10, 0.30, abs(x))
                # Fill the black notches beside the neck.
                notch = _g(abs(x), 0.13, 0.045) * _g(z, 1.44, 0.05)
                z += 0.030 * notch
                x += (0.022 if x > 0 else -0.022) * notch
                new.append((x, y, z))
                ao.append(round(0.94 - 0.14 * top, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); report["parts"].append(part.name)
    return report


def build_v7(*, groom_strands: int = 3400, texture_res: int = 256,
             neural_amplitude: float = 0.35, **dna_overrides: Any):
    """Returns (build, materials, light, receipt_dict)."""
    build, materials, light, receipt = build_v6(
        groom_strands=groom_strands, texture_res=texture_res,
        neural_amplitude=neural_amplitude, **dna_overrides)
    anchors = build.metadata["anchors"]
    receipt["v7_skin_surface"] = sculpt_skin_surface(build.parts, anchors)
    receipt["v7_nose"] = sculpt_nose(build.parts, anchors)
    receipt["v7_eyes"] = sculpt_eyes(build.parts, anchors)
    receipt["v7_lips"] = sculpt_lips(build.parts, anchors)
    receipt["v7_ears"] = sculpt_ears(build.parts)
    receipt["v7_hairline"] = hairline_arch(build.parts, anchors)
    receipt["v7_brows"] = sculpt_brows(build.parts)
    receipt["v7_garment"] = garment_fix(build.parts)
    after = measure_landmarks(build.parts, anchors)
    receipt["v7_landmarks"] = {
        "after_mm": after,
        "after_error_mm": landmark_error_mm(after),
        "v6_error_mm": receipt.get("v6_landmarks", {}).get(
            "after_error_mm"),
        "gate_mm": 3.5,
    }

    materials = dict(materials)
    # Paler, less orange skin; reference is fair with soft SSS.
    materials["skin"] = dataclasses.replace(
        materials["skin"], color_hex="#E6C2A4", roughness=0.54,
        subsurface_weight=0.34)
    if "eyelid" in materials:
        materials["eyelid"] = dataclasses.replace(
            materials["eyelid"], color_hex="#D8AE86", roughness=0.60)
    if "lips" in materials:
        materials["lips"] = dataclasses.replace(
            materials["lips"], color_hex="#A96A5C", roughness=0.52,
            subsurface_weight=0.55)
    if "hair" in materials:
        materials["brow_hair"] = dataclasses.replace(
            materials["hair"], name="brow_hair", color_hex="#4A382A",
            roughness=0.72)
        materials["hair"] = dataclasses.replace(
            materials["hair"], color_hex="#3A2E26", roughness=0.62)
    if "scalp_shadow" in materials:
        materials["scalp_shadow"] = dataclasses.replace(
            materials["scalp_shadow"], color_hex="#5C4638",
            roughness=0.9)
    if "white_roll" in materials:
        materials["white_roll"] = dataclasses.replace(
            materials["white_roll"], color_hex="#B98A76", roughness=0.55)
    if "garment_top" in materials:
        materials["garment_top"] = dataclasses.replace(
            materials["garment_top"], color_hex="#2E343B", roughness=1.0,
            sheen_color=(0.05, 0.05, 0.055), sheen_roughness=0.9)
    if "tear_film" in materials:
        materials["tear_film"] = dataclasses.replace(
            materials["tear_film"], color_hex="#D8AC8E", roughness=0.35)
    receipt["groom_metrics"] = groom_metrics(build.parts)
    return build, materials, light, receipt


def render_v7(path: str | Path, *, width: int = 720, height: int = 900,
              supersample: int = 2, **build_kw: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    build, materials, light, receipt = build_v7(**build_kw)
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
                       "v6_hqi": 32.435, "blind_judgments": 0},
    })
    return receipt


def side_by_side(paths: list[str | Path], out_path: str | Path,
                 *, height: int = 900) -> Path:
    from .human_v4 import side_by_side as _sbs
    return _sbs(paths, out_path, height=height)


def blind_manifest_v7(candidate: str | Path, references: list[str | Path]):
    pairs = make_blind_manifest([candidate], references, seed=20261222)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]
