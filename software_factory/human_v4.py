"""Geometry v4: fix the v3 visual regression, keep v3 plumbing only
where it helps.

V3 proved architecture (62 particles, 9,024-tri cage, atlas, fixed-budget
neural children) and regressed visually: pale washed skin, huge
forehead, hair cap, blocky brows, starey eyes, blobby nose, faint lips,
barely-present ears, faceted cage, shirt dome.  Neon HQI 66-73 was false.

V4 hybrid: v2 face proportions / organs / strand groom as the visual
base (191k tris, smooth subdiv shading), v3 atlas provenance +
hierarchical neural detail receipt + groom coherence (now in
human_groom) + neural skin at low amplitude integrated, big-particle
macro silhouette only as a gentle Laplacian smoothing of the skin shell.
Sculpted proportions and atlas painting quality first, no new
architecture.  No human-like claim: Gurvir's eyes + HQI/blind A/B gate.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from pathlib import Path
from typing import Any

from .human import HumanDNA, build_human_model
from .human_ab import ab_pre_gate, make_blind_manifest
from .human_groom import groom_metrics
from .human_hqi import score_human_build
from .human_v3 import hierarchical_neural_particles, particles_v3
from .neural_skin_adapter import (
    deform_organ_parts,
    generated_skin_map_provenance,
    organ_asset_report,
)
from .render import LightRig, encode_png_rgba, make_portrait_camera, render_parts_to_png

# Trained-best v2 params (human-train checkpoint) with v4 sculpt deltas.
V2_PARAMS: dict[str, dict[str, Any]] = {
    "build": {"subdiv_level": 3, "texture_res": 128, "groom_strands": 1141,
              "xpbd_iterations": 29},
    "dna": {"head_size": 1.004402, "jaw_width": 0.98334,
            "cheekbone_width": 1.006564, "brow_thickness": 1.02765,
            "brow_arch": 0.47154, "eye_size": 0.988541,
            "eye_spacing": 1.009317, "nose_length": 1.019248,
            "nose_width": 1.071409, "lip_fullness": 0.974276,
            "mouth_width": 1.000948, "eyelash_length": 0.959457,
            "hair_volume": 0.538756, "hair_length": 0.229734,
            "curl_radius": 0.432702, "melanin": 0.245985,
            "hemoglobin": 0.185414, "carotenoid": 0.16811,
            "freckle_density": 0.127596, "pupil_dilation": 0.344422,
            "camera_focal_mm": 90.274584},
    "material": {"skin_roughness": 0.549811, "skin_sss": 0.649204,
                 "hair_anisotropy": 0.509316},
    "light": {"key_intensity": 2.780769, "fill_intensity": 1.30432,
              "rim_intensity": 1.571593, "hdri_exposure_ev": -0.031586,
              "shadow_softness": 0.228256},
}

# V4 deltas, each aimed at a named v2/v3 visual flaw.
V4_DNA_DELTAS: dict[str, Any] = {
    # forehead / hair cap: more, longer, straighter hair mass lowers the
    # apparent hairline; brow ridge hoods the eyes (less stare).
    "hair_volume": 0.62, "hair_length": 0.32, "curl_radius": 0.58,
    "hair_hex": "#2B211B", "brow_ridge": 1.10, "brow_thickness": 0.88,
    "brow_arch": 0.35,
    # eyes: smaller, deeper-set, lashes present -> less stare.
    "eye_size": 0.92, "eye_depth": 1.12, "eyelash_length": 1.04,
    "pupil_dilation": 0.30,
    # nose: shorter, keep width (v2 long sculpted nose).
    "nose_length": 0.98, "nose_width": 1.04, "nose_bridge": 0.96,
    # lips: vermilion present (v3 faint), lower fuller than upper.
    "lip_fullness_upper": 0.98, "lip_fullness_lower": 1.07,
    "mouth_width": 0.97,
    # ears present and standing proud (v3 barely there).
    "ear_size": 0.98, "ear_protrusion": 0.55,
    # jaw/cheek: slight taper, less slab cheek.
    "jaw_width": 0.96, "cheekbone_width": 0.99,
    # skin: kill orange (carotenoid down), pink from hemoglobin,
    # saturation kept (v3 washed pale).
    "skin_hex": "#DDB28E", "melanin": 0.18, "hemoglobin": 0.22,
    "carotenoid": 0.06, "freckle_density": 0.06,
    # shirt dome: narrower shoulders, lighter grey like reference.
    "shoulder_width": 0.88, "build": 0.40,
    "primary_top_hex": "#3E444C",
    "camera_focal_mm": 85.0,
}
V4_MATERIAL_DELTAS = {"skin_roughness": 0.52, "skin_sss": 0.38,
                      "hair_anisotropy": 0.36}
V4_LIGHT_DELTAS = {"key_intensity": 2.55, "fill_intensity": 1.12,
                   "rim_intensity": 0.85, "hdri_exposure_ev": -0.10,
                   "shadow_softness": 0.36}


def dna_v4(**overrides: Any) -> HumanDNA:
    dna_kw: dict[str, Any] = {"age": 26, "gender_presentation": "masculine",
                              "primary_outfit_style": "crew_tee",
                              "lighting_preset": "studio_dark"}
    trained = dict(V2_PARAMS["dna"])
    lip = trained.pop("lip_fullness")
    dna_kw.update(trained)
    dna_kw.update(lip_fullness_upper=lip, lip_fullness_lower=lip)
    dna_kw.update(V4_DNA_DELTAS)
    dna_kw.update(overrides)
    return HumanDNA(**dna_kw)


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a))) if b > a else 0.0
    return t * t * (3.0 - 2.0 * t)


def sculpt_proportions(parts: list, anchors: dict) -> dict[str, float]:
    """Gentle proportion sculpt on the v2 shell (z up, front -Y).

    Forehead compression above the brow line (hairline down), cheek/jaw
    taper, nose protrusion pull-back.  Smooth blends only; organ parts
    keep their v2 geometry, transformed rigidly by region.
    """
    eye_z = float(anchors["eye_l"][2])
    mouth_z = float(anchors["mouth_center"][2])
    brow_z = eye_z + 0.026
    chin_z = mouth_z - 0.052
    moved = 0
    max_disp = 0.0
    for part in parts:
        name = part.name
        verts = part.mesh.vertices
        new = []
        for (x, y, z) in verts:
            ox, oy, oz = x, y, z
            # Forehead/hairline: compress above brow, strongest at crown.
            if name in ("body_skin", "hair_volume", "scalp_undercoat",
                        "hairline_vellus") or name.startswith("eyebrow"):
                w = _smoothstep(brow_z, brow_z + 0.075, z)
                z = z - 0.22 * w * max(0.0, z - brow_z)
            # Cheek/jaw taper on skin shell only.
            if name == "body_skin" and chin_z - 0.02 < z < eye_z + 0.01:
                band = _smoothstep(eye_z + 0.01, mouth_z, z) if z < eye_z else 0.0
                jaw = _smoothstep(mouth_z, chin_z, z) if z < mouth_z else 0.0
                x = x * (1.0 - 0.035 * band - 0.055 * jaw)
            # Nose: pull protrusion back toward face plane, shorten span.
            if name.startswith(("nose_", "nostril", "columella")):
                y = y + 0.03 * max(0.0, -y - 0.085)
                z = eye_z - 0.06 + (z - (eye_z - 0.06)) * 0.94
            # Hairline: front hair mass sits lower (less forehead).
            if name in ("hair_volume", "scalp_undercoat", "hairline_vellus"):
                z = z - 0.016 * _smoothstep(-0.01, -0.07, -y) if y < -0.01 else z
            # Ears: narrower than v2 paddles, still present.
            if name.startswith("ear_"):
                cx = 0.084 if x >= 0 else -0.084
                x = cx + (x - cx) * 0.80
            # Lower face slightly longer (reference proportions).
            if name in ("body_skin",) and z < mouth_z:
                z = mouth_z + (z - mouth_z) * 1.05
            d = math.dist((ox, oy, oz), (x, y, z))
            if d > 1e-9:
                moved += 1
                max_disp = max(max_disp, d)
            new.append((x, y, z))
        part.mesh.vertices = new
        # Normals recomputed by renderer ensure-smooth pass if stale;
        # drop cached normals so facets never come from old directions.
        if getattr(part.mesh, "normals", None):
            part.mesh.normals = []
    return {"vertices_moved": moved, "max_displacement_mm": round(max_disp * 1000, 2)}


def laplacian_smooth_skin(parts: list, *, iterations: int = 2,
                          strength: float = 0.18) -> dict[str, Any]:
    """Big-particle macro silhouette, kept where it helps: gentle
    Laplacian smoothing of the body_skin shell only (no cage facets,
    organ parts untouched)."""
    for part in parts:
        if part.name != "body_skin":
            continue
        verts = [list(v) for v in part.mesh.vertices]
        nbrs: list[set[int]] = [set() for _ in verts]
        for a, b, c in part.mesh.triangles:
            nbrs[a].update((b, c)); nbrs[b].update((a, c)); nbrs[c].update((a, b))
        for _ in range(iterations):
            src = [tuple(v) for v in verts]
            for i, ns in enumerate(nbrs):
                if not ns:
                    continue
                # Keep face feature zone (front head) crisper.
                x, y, z = src[i]
                w = strength * (0.35 if (z > 1.48 and y < -0.055) else 1.0)
                cx = sum(src[j][0] for j in ns) / len(ns)
                cy = sum(src[j][1] for j in ns) / len(ns)
                cz = sum(src[j][2] for j in ns) / len(ns)
                verts[i] = [x + w * (cx - x), y + w * (cy - y), z + w * (cz - z)]
        part.mesh.vertices = [tuple(v) for v in verts]
        if getattr(part.mesh, "normals", None):
            part.mesh.normals = []
        return {"part": "body_skin", "iterations": iterations,
                "strength": strength, "vertices": len(verts)}
    return {"part": None}


def paint_atlas_v4(build, *, seed: int = 20261220) -> dict[str, Any]:
    """Atlas painting quality: repaint skin albedo zones at texture_res
    with pore/mottle detail and SSS tint, provenance-gated, SHA manifest.
    Replaces v3 spherical atlas (UV mismatch washed the face)."""
    from .materials import bake_skin_texture_set
    dna = build.dna
    tex = bake_skin_texture_set(
        dna.skin_hex, age=dna.age, freckles=dna.freckle_density,
        melanin=dna.melanin, hemoglobin=dna.hemoglobin,
        resolution=256, seed=seed)
    build.textures.update(tex)
    prov = generated_skin_map_provenance(
        generator="software_factory.human_v4.paint_atlas_v4",
        licence="original", seed=seed)
    return {"sha256": {k: hashlib.sha256(v).hexdigest()
                       for k, v in sorted(tex.items())},
            "provenance": prov, "resolution": 256}


def build_v4(*, groom_strands: int = 3400, texture_res: int = 256,
             neural_amplitude: float = 0.35, **dna_overrides: Any):
    """Returns (build, materials, light, receipt_dict)."""
    dna = dna_v4(**dna_overrides)
    build = build_human_model(
        dna, subdiv_level=3, texture_res=texture_res,
        groom_strands=groom_strands,
        xpbd_iterations=int(V2_PARAMS["build"]["xpbd_iterations"]))
    anchors = build.metadata["anchors"]
    sculpt = sculpt_proportions(build.parts, anchors)
    smooth = laplacian_smooth_skin(build.parts)
    atlas = paint_atlas_v4(build)
    materials = dict(build.materials)
    materials["skin"] = dataclasses.replace(
        materials["skin"], roughness=V4_MATERIAL_DELTAS["skin_roughness"],
        subsurface_weight=V4_MATERIAL_DELTAS["skin_sss"],
        subsurface_color="#E8603C")
    materials["hair"] = dataclasses.replace(
        materials["hair"], anisotropy=V4_MATERIAL_DELTAS["hair_anisotropy"],
        roughness=0.55)
    materials["eyelid"] = dataclasses.replace(
        materials["eyelid"], color_hex="#D8B08A", roughness=0.62)
    materials["lips"] = dataclasses.replace(
        materials["lips"], color_hex="#A85F52", roughness=0.38)
    materials["garment_top"] = dataclasses.replace(
        materials["garment_top"], roughness=0.95, specular_factor=0.08)
    materials["scalp_shadow"] = dataclasses.replace(
        materials["scalp_shadow"], color_hex="#241B16", roughness=0.55)
    # Neural skin at low amplitude: blink/smile/lip-press micro-motion,
    # organ seals from neural_skin; amplitude scaled so v2 face survives.
    neural = {"applied": False}
    try:
        expr = {"blink": 0.18 * neural_amplitude,
                "lip_press": 0.4 * neural_amplitude,
                "smile": 0.25 * neural_amplitude}
        report = deform_organ_parts(build.parts, expr)
        neural = {"applied": True, "expression": expr, "report": report}
    except Exception as exc:  # plumbing must never break the face
        neural = {"applied": False, "error": str(exc)}
    light = LightRig(preset="studio_dark", **V4_LIGHT_DELTAS)
    receipt = {"sculpt": sculpt, "macro_smooth": smooth, "atlas": atlas,
               "neural_skin": neural,
               "organ_coverage": organ_asset_report(build.parts),
               "groom_metrics": groom_metrics(build.parts),
               "particles_macro": len(particles_v3()),
               "hierarchical_neural": hierarchical_neural_particles(
                   particles_v3(), total_budget=4080)}
    return build, materials, light, receipt


def render_v4(path: str | Path, *, width: int = 720, height: int = 900,
              supersample: int = 2, **build_kw: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    build, materials, light, receipt = build_v4(**build_kw)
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
    score = score_human_build(build, render_stats={"groom_orientation_coherence": receipt["groom_metrics"]["orientation_coherence"]})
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
    })
    return receipt


def side_by_side(paths: list[str | Path], out_path: str | Path,
                 *, height: int = 900) -> Path:
    """Compose renders side by side at common height (stdlib PNG)."""
    from .render import decode_png_rgba
    tiles = []
    for p in paths:
        w, h, rgba = decode_png_rgba(Path(p).read_bytes())
        scale = height / h
        tw = max(1, int(w * scale))
        tile = bytearray(tw * height * 4)
        for y in range(height):
            sy = min(h - 1, int(y / scale))
            for x in range(tw):
                sx = min(w - 1, int(x / scale))
                si = (sy * w + sx) * 4
                di = (y * tw + x) * 4
                tile[di:di + 4] = rgba[si:si + 4]
        tiles.append((tw, bytes(tile)))
    total_w = sum(t[0] for t in tiles) + 8 * (len(tiles) - 1)
    canvas = bytearray(total_w * height * 4)
    for i in range(total_w * height):
        canvas[i * 4 + 3] = 255
    x0 = 0
    for tw, tile in tiles:
        for y in range(height):
            src = y * tw * 4
            dst = (y * total_w + x0) * 4
            canvas[dst:dst + tw * 4] = tile[src:src + tw * 4]
        x0 += tw + 8
    out = Path(out_path)
    out.write_bytes(encode_png_rgba(total_w, height, bytes(canvas)))
    return out


def blind_manifest_v4(candidate: str | Path, references: list[str | Path]):
    pairs = make_blind_manifest([candidate], references, seed=20261220)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]
