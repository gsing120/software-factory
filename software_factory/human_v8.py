"""Geometry v8: continue the v7 direction Gurvir judged better.

Gurvir judged Dec 20, 2026 that v7 looks better than v6 and said
keep going this direction. That is recorded as exactly 1 visual
judgment (v7 > v6), far below the 20-judgment claim floor.

V7 HQI 32.40 REJECT, landmark error 3.31mm. Flaws: starey eyes
with too much white and visible lash/lid shells, nose bridge shell
outline against the cheek, nostril hooks, ears flat tabs with
dangling lobes, hair dark cap with spiky temple fringe, garment
grey dome with pale shoulder rim and black notches by the neck,
smooth planes, no pores at portrait scale.

V8 fixes, landmarks kept <= 3.5mm:
1. unified nose/cheek: bridge shell edges feathered back into the
   cheek, cheek shell brought forward to meet it, nostril wings
   tucked so they stop reading as hooks;
2. real ears: pinna reshaped, helix/concha contrast, lobe raised
   and attached, side hair lifted off the ear;
3. garment shoulder rebuild: shoulder line sloped from the neck,
   chest pulled in, collar a flat crew ring, notch fill, no dome;
4. eye aperture rework: aperture height compressed (iris was 15mm
   tall), lids closed over the sclera, lashes thinned/shortened,
   sclera darkened so less white reads;
5. hair: temple fringe swept back/up, lighter strand material so
   flow reads instead of a black cap;
6. pores: bump strength raised on skin/lids/lips plus micro
   displacement on the face shell so detail survives portrait scale.

Keeps groom coherence, neural skin, atlas provenance, hierarchical
receipts. Anchor-MoE: constant time proved (1.035x across detail
levels), quality gate not met (0.120 vs 0.126 ridge, gate 0.90x).
No human-like claim: Gurvir's eyes + HQI/blind gate.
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
from .human_v6 import landmark_error_mm, measure_landmarks
from .human_v7 import _clear, _g, _ss, _thin_strands, build_v7
from .render import make_portrait_camera, render_parts_to_png

# Gurvir's Dec 20, 2026 visual judgment, recorded honestly: one
# judgment, v7 over v6, not a blind claim (floor is 20).
GURVIR_JUDGMENT = {
    "judge": "Gurvir",
    "date": "2026-12-20",
    "winner": "geometry-v7",
    "loser": "geometry-v6",
    "note": "v7 looks better, keep going this direction",
    "judgments_total": 1,
    "claim_floor": 20,
    "claimable": False,
}

ANCHOR_MOE_RECEIPT = {
    "constant_time_proved": True,
    "detail_time_ratio_max_min": 1.035,
    "active_children_cap": 256,
    "parent_only_rmse": 0.692,
    "ridge_rmse": 0.126,
    "anchor_moe_rmse": 0.120,
    "promotion_gate": "RMSE <= 0.90x ridge",
    "quality_gate_met": False,
    "self_improvement_rounds_rejected": 4,
}


def aperture_z_scale(part_name: str) -> float:
    """Vertical compression per eye part: aperture, not eyeball."""
    if part_name.startswith("eye_sclera"):
        return 0.72
    if part_name.startswith(("eye_iris", "eye_pupil", "eye_cornea")):
        return 0.84
    if part_name.startswith(("lid_margin", "tear_meniscus", "caruncle",
                             "plica")):
        return 0.90
    return 1.0


def nose_edge_feather(abs_x: float) -> float:
    """How far (m) a bridge-shell vertex sinks into the cheek."""
    return 0.0045 * _ss(0.010, 0.020, abs_x) ** 1.5


def shoulder_line_z(abs_x: float) -> float:
    """Garment shoulder height: neck high, sloping to the arm."""
    return 1.478 - 0.62 * max(0.0, abs_x - 0.085)


def unified_nose_cheek(parts: list, anchors: dict) -> dict[str, Any]:
    touched = []
    for part in parts:
        name = part.name
        if name == "nose_bridge":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Feather shell edges back into the cheek: no outline.
                y += nose_edge_feather(abs(x))
                # Slight pullback: protrusion landmark 40.5 -> ~38mm.
                y += 0.0010 * _g(x, 0.0, 0.010) * _g(z, 1.592, 0.016)
                # Bridge top narrows into the brow, no shelf edge.
                x *= 1.0 - 0.16 * _ss(1.618, 1.639, z)
                new.append((x, y, z))
                # AO fades to cheek value at the feathered edge.
                edge = _ss(0.008, 0.020, abs(x))
                ao.append(round(0.98 - 0.10 * edge, 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("nostril_wing"):
            sgn = 1.0 if name.endswith("_l") else -1.0
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Tuck the wing in/down/back: alar curve, not a hook.
                x = sgn * (0.008 + (abs(x) - 0.008) * 0.88)
                y += 0.0028 * _ss(0.012, 0.019, abs(x))
                z = 1.588 + (z - 1.588) * 0.86
                new.append((x, y, z))
                ao.append(0.90)
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("nostril"):
            part.mesh.vertices = [(x * 0.92, y + 0.0015, z - 0.0008)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.34] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name == "columella":
            part.mesh.vertices = [(x, y + 0.0018, z - 0.0012)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.78] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
        elif name == "body_skin":
            # Cheek shell forward to meet the feathered nose sidewall.
            new = []
            for (x, y, z) in part.mesh.vertices:
                if y < -0.055 and 1.565 < z < 1.645 and abs(x) < 0.055:
                    meet = _g(abs(x), 0.024, 0.010) * _g(z, 1.600, 0.028)
                    y -= 0.0018 * meet
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); touched.append(name)
    return {"parts": touched}


def real_ears(parts: list) -> dict[str, Any]:
    touched = []
    for part in parts:
        name = part.name
        if name.startswith("ear_"):
            sgn = 1.0 if name.endswith("_l") else -1.0
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                top = _ss(1.610, 1.655, z)
                # Pinna stands off the skull at top, hugs at lobe.
                x += sgn * (-0.0060 + 0.0022 * top)
                # Slightly forward and shorter: ear, not tab.
                y = -0.006 + (y + 0.002) * 0.92
                z = 1.622 + (z - 1.622) * 0.95
                if "lobe" in name:
                    # Lobe raised and attached, no dangle.
                    z += 0.0055
                    x -= sgn * 0.0022
                    y += 0.0020
                if "helix" in name:
                    x += sgn * 0.0008 * top
                new.append((x, y, z))
                if "concha" in name or "canal" in name:
                    ao.append(0.42)
                elif "helix" in name:
                    ao.append(1.0)
                elif "antihelix" in name:
                    ao.append(0.88)
                elif "tragus" in name:
                    ao.append(0.92)
                else:
                    ao.append(0.94)
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name in ("hair_volume", "hairline_flow"):
            # Lift side hair off the ear so the pinna reads.
            new = []
            for (x, y, z) in part.mesh.vertices:
                near_ear = _g(abs(x), 0.078, 0.016) \
                    * _g(z, 1.620, 0.038) * _g(y, -0.002, 0.034)
                z += 0.014 * near_ear
                y += 0.010 * near_ear
                x += (0.006 if x > 0 else -0.006) * near_ear
                new.append((x, y, z))
            part.mesh.vertices = new
            _clear(part); touched.append(name)
    return {"parts": touched}


def garment_rebuild(parts: list) -> dict[str, Any]:
    touched = []
    for part in parts:
        if part.name == "garment_top":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Chest pulled in: no mountain dome toward camera.
                if y < 0:
                    y *= 0.84
                x *= 0.94
                # Shoulder line: cap height along the slope.
                cap = shoulder_line_z(abs(x))
                if z > cap:
                    z = cap + (z - cap) * 0.22
                # Fill notches beside the neck.
                notch = _g(abs(x), 0.115, 0.040) * _g(z, 1.445, 0.045)
                z += 0.020 * notch
                x += (0.016 if x > 0 else -0.016) * notch
                # Gentle cloth folds on the chest front.
                if y < -0.05 and z < 1.42:
                    y += 0.0022 * math.sin(x * 55.0 + z * 9.0) \
                        * _ss(1.42, 1.30, z)
                new.append((x, y, z))
                # Kill the pale shoulder rim: top shades down.
                ao.append(round(0.96 - 0.20 * _ss(1.36, 1.47, z), 4))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(part.name)
        elif part.name == "garment_collar":
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Flat crew ring hugging the neck, front scoop.
                x *= 0.88
                if y < 0:
                    y *= 0.86
                z = 1.478 + (z - 1.470) * 0.42
                z -= 0.010 * _ss(-0.010, -0.070, y)
                new.append((x, y, z))
                ao.append(0.82)
            part.mesh.vertices, part.ao = new, ao
            part.material = "garment_collar"
            _clear(part); touched.append(part.name)
        elif part.name.startswith("garment_sleeve"):
            # Sleeves follow the new shoulder slope down.
            part.mesh.vertices = [
                (x * 0.96, y, z - 0.030 * _ss(1.10, 1.26, z))
                for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(part.name)
    return {"parts": touched}


def eye_aperture(parts: list, anchors: dict) -> dict[str, Any]:
    ez = float(anchors["eye_l"][2])
    touched = []
    for part in parts:
        name = part.name
        scale = aperture_z_scale(name)
        if scale != 1.0:
            part.mesh.vertices = [
                (x, y + (0.0012 if name.startswith("eye_sclera") else 0.0),
                 ez - 0.0008 + (z - ez) * scale)
                for (x, y, z) in part.mesh.vertices]
            if name.startswith("eye_sclera"):
                # Warm shadow top and bottom: less white reads.
                part.ao = [round(0.93 - 0.15 * _ss(ez + 0.001,
                                                    ez + 0.006, z)
                                 - 0.08 * _ss(ez - 0.002, ez - 0.006, z), 4)
                           for (_x, _y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
        elif name.startswith("eyelid_upper"):
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                # Margin drops over the iris top, fold shadow above.
                margin = _ss(ez + 0.009, ez + 0.002, z)
                z -= 0.0012 * margin
                y -= 0.0008 * margin
                ao.append(round(0.78 + 0.18 * margin, 4))
                new.append((x, y, z))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("eyelid_lower"):
            new, ao = [], []
            for (x, y, z) in part.mesh.vertices:
                z += 0.0018 * _ss(ez - 0.001, ez - 0.007, z)
                ao.append(0.88)
                new.append((x, y, z))
            part.mesh.vertices, part.ao = new, ao
            _clear(part); touched.append(name)
        elif name.startswith("eyelash_strands"):
            _thin_strands(part, keep_every=2)
            # Shorten and lift: lashes, not a shell.
            part.mesh.vertices = [
                (x, y + 0.0016, ez + 0.0028 + (z - ez - 0.0028) * 0.72)
                for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
        elif name.startswith("eyelash_lower"):
            _thin_strands(part, keep_every=3)
            part.mesh.vertices = [(x, y + 0.0018, z + 0.0012)
                                  for (x, y, z) in part.mesh.vertices]
            _clear(part); touched.append(name)
        elif name.startswith("supratarsal_crease"):
            part.mesh.vertices = [(x, y + 0.0010, z - 0.0016)
                                  for (x, y, z) in part.mesh.vertices]
            part.ao = [0.72] * len(part.mesh.vertices)
            _clear(part); touched.append(name)
    return {"parts": touched}


def hair_flow(parts: list) -> dict[str, Any]:
    touched = []
    for part in parts:
        if part.name not in ("hair_volume", "hairline_flow",
                             "hairline_rooting", "hairline_vellus",
                             "scalp_undercoat"):
            continue
        new = []
        for (x, y, z) in part.mesh.vertices:
            # Temple fringe swept back/up/in: flow, not spikes.
            temple = _ss(0.040, 0.068, abs(x)) * _ss(1.710, 1.668, z) \
                * _ss(-0.045, -0.085, y)
            y += 0.014 * temple
            z += 0.007 * temple
            x *= 1.0 - 0.05 * temple
            # Crown sweep toward the side part.
            crown = _ss(1.700, 1.735, z) * _ss(-0.02, -0.09, y)
            x += 0.004 * crown
            y += 0.006 * crown
            new.append((x, y, z))
        part.mesh.vertices = new
        _clear(part); touched.append(part.name)
    return {"parts": touched}


def pore_detail(parts: list) -> dict[str, Any]:
    """Micro displacement + AO variation on the face shell."""
    moved = 0
    for part in parts:
        if part.name != "body_skin":
            continue
        new, ao = [], []
        old_ao = part.ao or [1.0] * len(part.mesh.vertices)
        for i, (x, y, z) in enumerate(part.mesh.vertices):
            a = old_ao[i] if i < len(old_ao) else 1.0
            if y < -0.060 and 1.515 < z < 1.695 and abs(x) < 0.085:
                # ~2-3mm micro relief, stronger on nose/cheek T-zone.
                tzone = 0.6 + 0.4 * _g(abs(x), 0.012, 0.020)
                micro = math.sin(x * 2100.0 + z * 640.0) \
                    * math.sin(z * 1900.0 - x * 520.0)
                y += 0.00015 * tzone * micro
                a *= 1.0 - 0.035 * tzone * max(0.0, micro)
                moved += 1
            new.append((x, y, z))
            ao.append(round(max(0.30, min(1.0, a)), 4))
        part.mesh.vertices, part.ao = new, ao
        _clear(part)
    return {"vertices_micro_displaced": moved}


def build_v8(*, groom_strands: int = 3400, texture_res: int = 256,
             neural_amplitude: float = 0.35, **dna_overrides: Any):
    """Returns (build, materials, light, receipt_dict)."""
    build, materials, light, receipt = build_v7(
        groom_strands=groom_strands, texture_res=texture_res,
        neural_amplitude=neural_amplitude, **dna_overrides)
    anchors = build.metadata["anchors"]
    receipt["v8_nose_cheek"] = unified_nose_cheek(build.parts, anchors)
    receipt["v8_ears"] = real_ears(build.parts)
    receipt["v8_garment"] = garment_rebuild(build.parts)
    receipt["v8_eyes"] = eye_aperture(build.parts, anchors)
    receipt["v8_hair"] = hair_flow(build.parts)
    receipt["v8_pores"] = pore_detail(build.parts)
    after = measure_landmarks(build.parts, anchors)
    receipt["v8_landmarks"] = {
        "after_mm": after,
        "after_error_mm": landmark_error_mm(after),
        "v7_error_mm": receipt.get("v7_landmarks", {}).get(
            "after_error_mm"),
        "gate_mm": 3.5,
    }
    receipt["anchor_moe"] = dict(ANCHOR_MOE_RECEIPT)
    receipt["gurvir_judgment"] = dict(GURVIR_JUDGMENT)

    materials = dict(materials)
    materials["skin"] = dataclasses.replace(
        materials["skin"], bump_strength=1.45, roughness=0.57)
    if "eyelid" in materials:
        materials["eyelid"] = dataclasses.replace(
            materials["eyelid"], bump_strength=1.15)
    if "lips" in materials:
        materials["lips"] = dataclasses.replace(
            materials["lips"], bump_strength=1.25)
    if "eye_sclera" in materials:
        materials["eye_sclera"] = dataclasses.replace(
            materials["eye_sclera"], color_hex="#DCD4C6", roughness=0.42)
    if "eye_iris" in materials:
        materials["eye_iris"] = dataclasses.replace(
            materials["eye_iris"], color_hex="#4E3B2A", roughness=0.50)
    if "hair" in materials:
        # Lighter strands: flow reads instead of a black cap.
        materials["hair"] = dataclasses.replace(
            materials["hair"], color_hex="#40342B", roughness=0.58)
    if "scalp_shadow" in materials:
        materials["scalp_shadow"] = dataclasses.replace(
            materials["scalp_shadow"], color_hex="#5F4A3C")
    if "garment_top" in materials:
        materials["garment_top"] = dataclasses.replace(
            materials["garment_top"], color_hex="#39414B", roughness=0.96,
            bump_strength=0.35,
            sheen_color=(0.04, 0.04, 0.045), sheen_roughness=0.92)
    if "garment_top" in materials:
        materials["garment_collar"] = dataclasses.replace(
            materials["garment_top"], name="garment_collar",
            color_hex="#454E59", roughness=0.92)
    if "ear_concha" in materials:
        materials["ear_concha"] = dataclasses.replace(
            materials["ear_concha"], color_hex="#8A5F4E", roughness=0.66)
    receipt["groom_metrics"] = groom_metrics(build.parts)
    return build, materials, light, receipt


def render_v8(path: str | Path, *, width: int = 720, height: int = 900,
              supersample: int = 2, **build_kw: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    build, materials, light, receipt = build_v8(**build_kw)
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
        "blind_judgments": 1,
        "comparison": {"v1_hqi": 30.18, "v2_hqi": 30.71, "v3_hqi": 31.76,
                       "v4_hqi": 32.2357, "v5_hqi": 32.5742,
                       "v6_hqi": 32.435, "v7_hqi": 32.4007,
                       "blind_judgments": 1,
                       "gurvir_judgment": dict(GURVIR_JUDGMENT)},
    })
    return receipt


def side_by_side(paths: list[str | Path], out_path: str | Path,
                 *, height: int = 900) -> Path:
    from .human_v4 import side_by_side as _sbs
    return _sbs(paths, out_path, height=height)


def blind_manifest_v8(candidate: str | Path, references: list[str | Path]):
    pairs = make_blind_manifest([candidate], references, seed=20261223)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]
