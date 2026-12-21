"""Geometry v5: eyelid/eye rebuild, hairline rooting, garment shape,
pore-scale skin, on the v4 base.

V4 (HQI 32.24 REJECT) was modestly better than v2, still cartoon:
forehead/hairline band, pale eyelid domes and starey eyes, dark
nostril arcs, poreless cheeks, shirt dome with pale shoulders,
collar too perfect.

V5 keeps the v4 build (v3 plumbing receipts, groom coherence, neural
skin) and post-processes the named flaws only:
- eyelids: margin lowered over the iris, dome flattened back toward
  the orbital plane, crease/margin AO, darker lid material, stronger
  upper-lid shadow band on the sclera (less stare, no pale domes);
- hairline: deterministic rooting strands rooted on the forehead
  skin just below the hairline band, sweeping back into the hair
  mass, so the band edge feathers into skin;
- garment: shoulder slope drop at the outer shoulder, deterministic
  fold displacement, collar radius irregularity + front scoop, AO on
  the pale shoulder shelf;
- skin: 512 atlas repaint and larger pore scale (uv_repeat 6 -> 3)
  so pore detail survives portrait distance;
- forehead: extra gentle compression + temple narrowing;
- nostrils: smaller, lighter AO (softened arcs).

No human-like claim: Gurvir's eyes + HQI/blind A/B gate.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any

from .human_ab import ab_pre_gate, make_blind_manifest
from .human_groom import _strand_part, _tapered_widths, groom_metrics
from .human_hqi import score_human_build
from .human_v4 import build_v4
from .neural_skin_adapter import generated_skin_map_provenance
from .render import encode_png_rgba, make_portrait_camera, render_parts_to_png


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if b > a else 0.0
    return t * t * (3.0 - 2.0 * t)


def _clear_normals(part) -> None:
    if getattr(part.mesh, "normals", None):
        part.mesh.normals = []
    if getattr(part, "normals", None):
        part.normals = []


def rebuild_eyelids(parts: list, anchors: dict) -> dict[str, Any]:
    """Flatten pale lid domes, drop the upper margin over the iris,
    bake crease/margin AO, strengthen the sclera shadow band."""
    report = {"upper_margin_drop_mm": 2.4, "dome_flatten_mm": 3.0,
              "parts": []}
    for part in parts:
        name = part.name
        verts = part.mesh.vertices
        if not verts:
            continue
        if name.startswith("eyelid_upper"):
            eye = anchors["eye_l"] if name.endswith("_l") else anchors["eye_r"]
            ex, ez = float(eye[0]), float(eye[2])
            zs = [v[2] for v in verts]
            z_lo, z_hi = min(zs), max(zs)
            span = max(1e-6, z_hi - z_lo)
            new, ao = [], []
            for (x, y, z) in verts:
                t = (z - z_lo) / span            # 0 margin, 1 top
                belly = max(0.0, 1.0 - ((x - ex) / 0.020) ** 2)
                # Margin drops over the iris centre (more cover).
                z -= 0.0024 * belly * (1.0 - _smoothstep(0.0, 0.35, t))
                # Dome flattens back toward the orbital plane.
                y += 0.0030 * belly * _smoothstep(0.15, 0.85, t)
                new.append((x, y, z))
                # AO: margin shadow, crease dip ~t=0.62, lit brow skin.
                crease = math.exp(-(((t - 0.62) / 0.13) ** 2))
                ao.append(round(0.92 - 0.16 * (1.0 - t) - 0.26 * crease, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear_normals(part)
            report["parts"].append(name)
        elif name.startswith("eyelid_lower"):
            zs = [v[2] for v in verts]
            z_lo, z_hi = min(zs), max(zs)
            span = max(1e-6, z_hi - z_lo)
            new, ao = [], []
            for (x, y, z) in verts:
                t = (z - z_lo) / span            # 1 at margin
                z += 0.0007 * _smoothstep(0.6, 1.0, t)   # margin up
                y += 0.0012 * (1.0 - t)                  # trough back
                new.append((x, y, z))
                ao.append(round(0.80 + 0.10 * t, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear_normals(part)
            report["parts"].append(name)
        elif name.startswith(("eye_sclera", "eye_iris")):
            zs = [v[2] for v in verts]
            z_lo, z_hi = min(zs), max(zs)
            span = max(1e-6, z_hi - z_lo)
            ao = []
            for v in verts:
                t = (v[2] - z_lo) / span
                u = _smoothstep(0.55, 1.0, t)
                ao.append(round(1.0 - 0.65 * u, 4))      # floor 0.35
            part.ao = ao
            report["parts"].append(name)
    return report


def hairline_rooting_part(parts: list, anchors: dict, landmarks: dict,
                          *, count: int = 460, seed: int = 20261220):
    """Strands rooted on forehead skin below the hairline band,
    sweeping back/up into the hair mass (band edge feathers)."""
    skin = next((p for p in parts if p.name == "body_skin"), None)
    if skin is None:
        return None, {"strands": 0}
    brow_z = float(landmarks.get("brow", float(anchors["eye_l"][2]) + 0.026))
    # Front skin surface lookup bucketed by (x, z) at 4mm.
    front: dict[tuple[int, int], float] = {}
    for (x, y, z) in skin.mesh.vertices:
        if brow_z + 0.005 < z < brow_z + 0.085 and abs(x) < 0.085 and y < -0.03:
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
    while len(strands) < count and tries < count * 8:
        tries += 1
        # Denser centre, temple recession raises the root line at sides.
        x = rng.gauss(0.0, 0.034)
        if abs(x) > 0.072:
            continue
        recession = 0.014 * _smoothstep(0.045, 0.072, abs(x))
        z = brow_z + 0.026 + recession \
            + max(-0.006, min(0.006, rng.gauss(0.0, 0.0035)))
        y = skin_y(x, z)
        if y is None:
            continue
        root = (x, y - 0.0008, z)
        length = rng.uniform(0.018, 0.034)
        # Sweep back and up, slight side-part bias, hugging the scalp.
        dx = rng.uniform(-0.10, 0.16) * length
        points = [root]
        for step in range(1, 5):
            t = step / 4.0
            points.append((x + dx * t,
                           y - 0.0008 - 0.0022 * math.sin(math.pi * t) + length * 0.78 * t * t,
                           z + length * (0.55 * t - 0.18 * t * t)))
        strands.append((points, _tapered_widths(4, 0.00023, 0.00004),
                        rng.random(), (0.0, -1.0, 0.0)))
    part = _strand_part("hairline_rooting", "hair", "hair", strands,
                        "hairline-rooting")
    return part, {"strands": len(strands), "root_band_mm_above_brow": 26}


def reshape_garment(parts: list, anchors: dict) -> dict[str, Any]:
    """Shoulder slope, fold displacement, collar irregularity/scoop,
    shoulder-shelf AO (shirt dome / pale shoulders / perfect collar)."""
    report = {"parts": []}
    for part in parts:
        verts = part.mesh.vertices
        if not verts:
            continue
        if part.name == "garment_top":
            zs = [v[2] for v in verts]
            z_hi = max(zs)
            new, ao = [], []
            for (x, y, z) in verts:
                # Outer shoulder drops: slope instead of a dome shelf.
                drop = 0.030 * _smoothstep(0.09, 0.20, abs(x)) \
                    * _smoothstep(z_hi - 0.14, z_hi - 0.02, z)
                z -= drop
                # Deterministic cloth folds, radial, fading at collar.
                ang = math.atan2(y, x)
                fold = 0.0022 * math.sin(ang * 9.0 + z * 22.0) \
                    * _smoothstep(z_hi - 0.02, z_hi - 0.22, z) \
                    if z < z_hi - 0.02 else 0.0
                r = math.hypot(x, y) or 1.0
                x += fold * x / r
                y += fold * y / r
                new.append((x, y, z))
                shelf = _smoothstep(z_hi - 0.05, z_hi, z) \
                    * _smoothstep(0.06, 0.16, abs(x))
                ao.append(round(1.0 - 0.45 * shelf, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear_normals(part)
            report["parts"].append(part.name)
        elif part.name == "garment_collar":
            zs = [v[2] for v in verts]
            z_lo, z_hi = min(zs), max(zs)
            new, ao = [], []
            for (x, y, z) in verts:
                ang = math.atan2(y, x)
                # Hand-worn irregularity, not a machined torus.
                wob = 1.0 + 0.018 * math.sin(ang * 5.0 + 1.3) \
                    + 0.010 * math.sin(ang * 11.0)
                x, y = x * wob, y * wob
                # Front scoop: collar dips at the throat.
                front = 1.0 - _smoothstep(-0.075, -0.02, y) if y < -0.02 else 0.0
                z -= 0.006 * front * _smoothstep(z_lo, z_hi, z)
                new.append((x, y, z))
                ao.append(round(0.62 + 0.10 * math.sin(ang * 5.0 + 1.3), 4))
            part.mesh.vertices, part.ao = new, ao
            _clear_normals(part)
            report["parts"].append(part.name)
    return report


def forehead_and_nostrils(parts: list, anchors: dict) -> dict[str, Any]:
    eye_z = float(anchors["eye_l"][2])
    brow_z = eye_z + 0.026
    moved = 0
    for part in parts:
        name = part.name
        verts = part.mesh.vertices
        if name in ("body_skin", "hair_volume", "scalp_undercoat",
                    "hairline_vellus") or name.startswith("eyebrow"):
            new = []
            for (x, y, z) in verts:
                w = _smoothstep(brow_z, brow_z + 0.07, z)
                z -= 0.10 * w * max(0.0, z - brow_z)
                if name == "body_skin":
                    x *= 1.0 - 0.028 * w * _smoothstep(0.03, 0.075, abs(x))
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear_normals(part)
            moved += 1
        elif "nostril_wing" in name:
            sgn = 1.0 if name.endswith("_l") else -1.0
            part.mesh.vertices = [(x + sgn * 0.0015, y + 0.0018, z + 0.0012)
                                  for (x, y, z) in verts]
            part.ao = [1.0] * len(verts)
            _clear_normals(part)
            moved += 1
        elif name.startswith("nostril_"):
            cx = sum(v[0] for v in verts) / len(verts)
            cz = sum(v[2] for v in verts) / len(verts)
            part.mesh.vertices = [
                (cx + (x - cx) * 0.82, y + 0.0012, cz + (z - cz) * 0.88)
                for (x, y, z) in verts]
            part.ao = [0.38] * len(verts)     # was 0.16: arcs soften
            _clear_normals(part)
            moved += 1
    return {"parts_touched": moved, "nostril_ao": 0.38}


def paint_atlas_v5(build, *, seed: int = 20261220) -> dict[str, Any]:
    """512 atlas repaint so pore detail survives portrait distance."""
    from .materials import bake_skin_texture_set
    dna = build.dna
    tex = bake_skin_texture_set(
        dna.skin_hex, age=dna.age, freckles=dna.freckle_density,
        melanin=dna.melanin, hemoglobin=dna.hemoglobin,
        resolution=512, seed=seed)
    build.textures.update(tex)
    return {"sha256": {k: hashlib.sha256(v).hexdigest()
                       for k, v in sorted(tex.items())},
            "provenance": generated_skin_map_provenance(
                generator="software_factory.human_v5.paint_atlas_v5",
                licence="original", seed=seed),
            "resolution": 512}


def build_v5(*, groom_strands: int = 3400, texture_res: int = 256,
             neural_amplitude: float = 0.35, **dna_overrides: Any):
    """Returns (build, materials, light, receipt_dict)."""
    build, materials, light, receipt = build_v4(
        groom_strands=groom_strands, texture_res=texture_res,
        neural_amplitude=neural_amplitude, **dna_overrides)
    anchors = build.metadata["anchors"]
    landmarks = build.metadata.get("landmarks_z", {})
    receipt["v5_eyelids"] = rebuild_eyelids(build.parts, anchors)
    receipt["v5_forehead_nostrils"] = forehead_and_nostrils(build.parts, anchors)
    rooting, root_report = hairline_rooting_part(build.parts, anchors, landmarks)
    if rooting is not None:
        head_bone = build.skeleton.joint_index.get("head", 0) \
            if getattr(build, "skeleton", None) else 0
        n_v = len(rooting.mesh.vertices)
        rooting.tangents = [(1.0, 0.0, 0.0, 1.0)] * n_v
        rooting.joints = [(head_bone, 0, 0, 0)] * n_v
        rooting.weights = [(1.0, 0.0, 0.0, 0.0)] * n_v
        build.parts.append(rooting)
    receipt["v5_hairline_rooting"] = root_report
    receipt["v5_garment"] = reshape_garment(build.parts, anchors)
    receipt["v5_atlas"] = paint_atlas_v5(build)
    materials = dict(materials)
    # Skin: larger pore scale + a touch more roughness variation read.
    materials["skin"] = dataclasses.replace(
        materials["skin"], uv_repeat=3.0, roughness=0.55)
    # Eyelid: shadowed skin tone, not pale dome plastic.
    materials["eyelid"] = dataclasses.replace(
        materials["eyelid"], color_hex="#C79B74", roughness=0.70,
        subsurface_weight=0.25)
    if "nostril_interior" in materials:
        materials["nostril_interior"] = dataclasses.replace(
            materials["nostril_interior"], color_hex="#4A2E28",
            roughness=0.8)
    if "scalp_shadow" in materials:
        materials["scalp_shadow"] = dataclasses.replace(
            materials["scalp_shadow"], color_hex="#3D2E24", roughness=0.8)
    materials["garment_top"] = dataclasses.replace(
        materials["garment_top"], color_hex="#363D45", roughness=0.97,
        specular_factor=0.04)
    # Groom coherence re-measured after v5 additions (must stay >=0.78).
    receipt["groom_metrics"] = groom_metrics(build.parts)
    return build, materials, light, receipt


def render_v5(path: str | Path, *, width: int = 720, height: int = 900,
              supersample: int = 2, **build_kw: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    build, materials, light, receipt = build_v5(**build_kw)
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
        "comparison": {"v2_hqi": 30.71, "v3_hqi": 31.76,
                       "v4_hqi": 32.2357, "blind_judgments": 0},
    })
    return receipt


def side_by_side(paths: list[str | Path], out_path: str | Path,
                 *, height: int = 900) -> Path:
    from .human_v4 import side_by_side as _sbs
    return _sbs(paths, out_path, height=height)


def blind_manifest_v5(candidate: str | Path, references: list[str | Path]):
    pairs = make_blind_manifest([candidate], references, seed=20261220)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]
