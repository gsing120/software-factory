"""Gemini round-2 human cycle (Dec 21, 2026), lawful clean-room.

All 10 Gemini combinations (Auto, Helium/Neon/Carbon Low/Medium/High;
Carbon High errored once, retry succeeded) were mined. Consensus built
here, adapted and audited, never copied verbatim (Gemini code unexecuted):

- Single-pass build: build_jump(skip_hair=True) directly. Neon-locked
  built groom2 styled hair + jump brows and then discarded both.
- Hair: anti-dive twist ribbons at children=10 / knots=5 / wider ribbon
  (was 18/6): coverage from width + scalp shadow, ~55% fewer hair tris.
- Scalp-shadow feather that actually feathers: neon-locked only lowered
  AO toward its target, but jump/groom2 had already clamped scalp AO to
  0.20/0.16, so the feather was dead code and the cap edge stayed hard.
  Here AO is set to the feather target across the band (raises below
  the hairline, lowers above).
- Surface brows (fewer, narrower, lighter) + lid lashes + lid shadow +
  groom2 eye calming (gaze shift, lid lowered, sclera/cornea materials).
- Skin normals smoothed back toward geometric (jump's 0.06 per-vertex
  jitter blotched the low-poly nose bridge into an outline).
- Collar seated + ribbed AO, garment-matched tone.
- Light: exposure EV +0.12 removed, key/fill/rim rebalanced.
- Quarter-resolution SSS post replaces full-res apply_ssss.

Licence: CC0 MakeHuman asset data only; AGPL/GPL program code never
copied; SMPL/TexturingXYZ/noncommercial datasets rejected (see
human_jump.LICENCE_RECEIPT). Claim: none; Gurvir's eyes final gate.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .human_groom2 import hairline_z
from .human_jump import LICENCE_RECEIPT, build_jump, terminator_post
from .human_neon_locked import (anti_dive_twist_hair, apply_lid_shadow,
                                brow_gate, diagnose, lash_gate,
                                lid_lashes, seat_collar, surface_brows)
from .materials import encode_png_rgba
from .mesh import MeshPart, compute_vertex_normals


def feather_scalp_shadow_fixed(body: MeshPart) -> dict[str, Any]:
    """Set AO to the feather target across a 28 mm hairline band.

    Below the hairline target rises to 0.80 (undoing the hard 0.16/0.20
    clamp that painted the cap edge); above it falls to 0.18 under hair.
    Only verts whose AO was clamped dark or sit above the hairline are
    touched, so contact AO elsewhere is preserved.
    """
    if len(body.ao) != len(body.mesh.vertices):
        body.ao = [1.0] * len(body.mesh.vertices)
    ao = list(body.ao)
    raised = lowered = 0
    for i, (x, y, z) in enumerate(body.mesh.vertices):
        if abs(x) > 0.100 or (y < -0.150 and z < 1.672):
            continue
        d = z - hairline_z(x, y)
        if d < -0.016 or d > 0.030:
            continue
        t = min(1.0, max(0.0, (d + 0.016) / 0.028))
        t = t * t * (3 - 2 * t)
        target = 0.80 - 0.62 * t
        if target > ao[i] and ao[i] <= 0.21:
            ao[i] = target
            raised += 1
        elif target < ao[i]:
            ao[i] = target
            lowered += 1
    body.ao = ao
    return {"raised_verts": raised, "lowered_verts": lowered,
            "band_m": 0.028}


def smooth_skin_normals(body: MeshPart, blend: float = 0.65) -> int:
    """Blend jittered normals back toward geometric vertex normals."""
    geo = compute_vertex_normals(body.mesh)
    if len(body.normals) != len(geo):
        body.normals = geo
        return len(geo)
    out = []
    for n, g in zip(body.normals, geo):
        v = tuple(n[a] * (1 - blend) + g[a] * blend for a in range(3))
        ln = math.sqrt(sum(c * c for c in v)) or 1.0
        out.append(tuple(c / ln for c in v))
    body.normals = out  # type: ignore[assignment]
    return len(out)


def quarter_res_ssss(rgba: bytes, width: int, height: int,
                     fg_mask: Any, *, strength: float = 0.22) -> bytes:
    """Separable blur on a quarter-res grid, upsampled onto foreground.

    Skin-only warmth: red channel blends most, blue least. Background
    pixels are returned byte-identical.
    """
    qw, qh = max(1, width // 4), max(1, height // 4)
    grid = [[0.0, 0.0, 0.0, 0.0] for _ in range(qw * qh)]
    for y in range(height):
        qy = min(qh - 1, y // 4)
        for x in range(width):
            idx = y * width + x
            if not fg_mask[idx]:
                continue
            cell = grid[qy * qw + min(qw - 1, x // 4)]
            src = idx * 4
            cell[0] += rgba[src]
            cell[1] += rgba[src + 1]
            cell[2] += rgba[src + 2]
            cell[3] += 1
    for cell in grid:
        if cell[3]:
            for ch in range(3):
                cell[ch] /= cell[3]
    for _ in range(2):  # separable-ish 3x3 passes on the small grid
        prev = [c[:] for c in grid]
        for qy in range(qh):
            for qx in range(qw):
                acc = [0.0, 0.0, 0.0]
                wsum = 0.0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        xx, yy = qx + dx, qy + dy
                        if 0 <= xx < qw and 0 <= yy < qh:
                            c = prev[yy * qw + xx]
                            if c[3]:
                                w = 2.0 if dx == dy == 0 else 1.0
                                for ch in range(3):
                                    acc[ch] += c[ch] * w
                                wsum += w
                if wsum:
                    cell = grid[qy * qw + qx]
                    for ch in range(3):
                        cell[ch] = acc[ch] / wsum
    out = bytearray(rgba)
    gains = (strength, strength * 0.55, strength * 0.25)
    for y in range(height):
        qy = min(qh - 1, y // 4)
        for x in range(width):
            idx = y * width + x
            if not fg_mask[idx]:
                continue
            cell = grid[qy * qw + min(qw - 1, x // 4)]
            if not cell[3]:
                continue
            src = idx * 4
            # never wash thin dark features (brows/lashes) with skin blur
            if rgba[src] + rgba[src + 1] + rgba[src + 2] < 240:
                continue
            for ch in range(3):
                out[src + ch] = max(0, min(255, round(
                    rgba[src + ch] * (1 - gains[ch])
                    + cell[ch] * gains[ch])))
    return bytes(out)


def build_round2(cycle: int = 176):
    """Single-pass: jump base (no hair) + round-2 groom/eyes/collar."""
    build, materials, _light, receipt = build_jump(cycle, skip_hair=True)
    build = copy.copy(build)
    materials = dict(materials)
    stages: dict[str, Any] = {"single_pass": True,
                              "skipped": ["groom2 styled hair",
                                          "jump brows (replaced)"]}
    body = next(p for p in build.parts if p.name == "body_skin")

    build.parts = [p for p in build.parts
                   if not p.name.startswith(("eyebrow_strands_jump",
                                             "jump_lashes"))]
    brows = surface_brows(per_brow=700, width_m=0.00080)
    build.parts += brows
    stages["brows"] = brow_gate(brows)
    materials["jump_brow"] = dataclasses.replace(
        materials["jump_brow"], color_hex="#241811",
        base_color_linear=(0.018, 0.010, 0.006, 1.0), roughness=0.94,
        specular_factor=0.0, sheen_color=(0, 0, 0))

    lashes = lid_lashes(per_eye=130)
    build.parts += lashes
    stages["lashes"] = lash_gate(lashes, apply_lid_shadow(build))

    # eye calming (from groom2, cheap transforms only)
    for part in build.parts:
        if part.name.startswith(("eye_iris", "eye_pupil", "collarette",
                                 "iris_striae", "limbus")):
            part.mesh.vertices = [(x + 0.0008, y, z)
                                  for x, y, z in part.mesh.vertices]
        if part.name.startswith("eyelid"):
            part.mesh.vertices = [(x, y - 0.0008, z - 0.0012)
                                  for x, y, z in part.mesh.vertices]
    materials["eye_sclera"] = dataclasses.replace(
        materials["eye_sclera"], color_hex="#CBB79E",
        base_color_linear=(0.60, 0.48, 0.35, 1.0), roughness=0.42,
        specular_factor=0.14)
    materials["eye_cornea"] = dataclasses.replace(
        materials["eye_cornea"], specular_factor=0.45, roughness=0.08)

    hair, hair_stats = anti_dive_twist_hair(
        body, guides=430, children=14, knots=5, width_m=0.0052)
    build.parts.append(hair)
    stages["hair"] = hair_stats
    materials["jump_hair"] = dataclasses.replace(
        materials["jump_hair"], color_hex="#2A1C12",
        base_color_linear=(0.026, 0.015, 0.009, 1.0), roughness=0.72,
        anisotropy=0.85, specular_factor=0.0,
        sheen_color=(0.012, 0.008, 0.005), sheen_roughness=0.5)

    stages["scalp_feather"] = feather_scalp_shadow_fixed(body)
    stages["skin_normals_smoothed"] = smooth_skin_normals(body)
    stages["collar"] = seat_collar(build, materials)

    from .render import LightRig
    light = LightRig(preset="studio_dark", hdri_exposure_ev=0.0,
                     key_intensity=3.20, fill_intensity=0.95,
                     rim_intensity=1.25, shadow_softness=0.80)
    stages["light"] = dataclasses.asdict(light)
    build.materials = materials
    receipt = dict(receipt)
    receipt["round2_stages"] = stages
    receipt["licence"] = LICENCE_RECEIPT
    return build, materials, light, receipt


def render_round2(out_dir: Path, *, width: int = 720,
                  height: int = 900) -> dict[str, Any]:
    """Render at the neon-locked candidate setting (720x900, ss2)."""
    from .human_cycles import side_by_side
    from .human_hqi import score_human_build
    from .render import make_portrait_camera, render_parts_to_rgba

    out_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    build, materials, light, receipt = build_round2(176)
    build_s = time.perf_counter() - t1
    half_v = 0.23
    tan_half = (18.0 * height / width) / 85.0
    dist = half_v / tan_half
    cam = make_portrait_camera((0.0, -0.03, 1.610), 0.124, focal_mm=85.0,
                               width=width, height=height)
    cam = dataclasses.replace(cam, position=(0.0, -0.03 - dist, 1.565),
                              target=(0.0, -0.03, 1.550))
    t2 = time.perf_counter()
    rgba, fg, stats = render_parts_to_rgba(
        build.parts, materials, cam, lights=light, shadows=True,
        textures=build.textures, supersample=2)
    rgba = quarter_res_ssss(rgba, width, height, fg)
    rgba = terminator_post(rgba, width, height, fg)
    render_s = time.perf_counter() - t2
    cand = out_dir / "round2-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand.write_bytes(png)
    sbs = out_dir / "round2-side-by-side.png"
    inc = out_dir / "v176-hqi19.63.png"
    if inc.exists():
        side_by_side(inc, cand, sbs, width=360, height=450)
    score = score_human_build(
        build, render_stats={"samples_per_pixel": 4,
                             "render_width": width})
    hqi = round(float(score.get("hqi", score.get("score", 0.0))), 4)
    wall = build_s + render_s
    result = {
        "candidate": {"path": str(cand),
                      "sha256": hashlib.sha256(png).hexdigest(),
                      "hqi": hqi, "verdict": score.get("verdict", "REJECT"),
                      "build_s": round(build_s, 3),
                      "render_s": round(render_s, 3),
                      "wall_s": round(wall, 3),
                      "parts": len(build.parts),
                      "triangles": sum(len(p.mesh.triangles)
                                       for p in build.parts),
                      "render_stats": stats},
        "before": {"v176_hqi": 19.6254, "groom2_hqi": 18.234,
                   "neon_locked_hqi": 17.896, "neon_locked_wall_s": 13.473,
                   "neon_locked_triangles": 91356},
        "gate": {"hqi_beats_neon_locked": hqi > 17.896,
                 "hqi_beats_v176": hqi > 19.6254,
                 "wall_under_neon_locked": wall < 13.473,
                 "note": "proxy gate only; Gurvir eyes final"},
        "stages": receipt["round2_stages"],
        "side_by_side": str(sbs),
        "licence": LICENCE_RECEIPT,
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
    }
    (out_dir / "round2-receipt.json").write_text(
        json.dumps(result, indent=1))
    return result
