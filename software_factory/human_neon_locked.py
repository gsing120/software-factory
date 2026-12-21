"""Neon locked-order human cycle, lawful clean-room.

Locked order (Neon AI Studio prompt 1VoajtSkMzIw6mXCPo1Zycnhag_bDsC6v,
summary supplied by parent; no restricted code/assets/outputs used):
  Diag  measure incumbent faults before touching anything
  P0    surface brows on the brow ridge + corrected triangle winding
  P1    lashes rooted on lid margin + lid contact shadow
  P2    hair geometry: anti-dive flow clamp + twisted ribbons
  --- P3-P7 run only if Diag/P0/P1/P2 gates all pass ---
  P3    hair look: root/tip AO, feathered scalp shadow, material
  P4    collar seated on neck, ribbed AO, garment-matched tone
  P5    light rig: softer key, stronger fill/rim, soft shadows
  P6    render + crops + sealed blind packet
  P7    HQI proxy + timing gate + receipt (claim: none)

Original procedural math on the CC0 base already in the build
(MakeHuman core assets CC0; AGPL program code never copied). SMPL /
TexturingXYZ / academic noncommercial / Epic/OpenRigLogic / SAFE-Hair /
GPL cloth remain rejected per human_jump.LICENCE_RECEIPT.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

from .human_converged import EYE_X, EYE_Y, EYE_Z
from .human_groom2 import build_groom2, hairline_z
from .human_jump import LICENCE_RECEIPT, _crop, _hash01, terminator_post
from .materials import decode_png_rgba, encode_png_rgba
from .mesh import Mesh, MeshPart, compute_vertex_normals

Vec = tuple[float, float, float]
CAMERA_DIR: Vec = (0.0, -1.0, 0.0)  # portrait camera sits at -y


# ------------------------------------------------------------------ Diag
def _tri_normal(verts: Sequence[Vec], tri: tuple[int, int, int]) -> Vec:
    a, b, c = (verts[i] for i in tri)
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    n = (ab[1] * ac[2] - ab[2] * ac[1],
         ab[2] * ac[0] - ab[0] * ac[2],
         ab[0] * ac[1] - ab[1] * ac[0])
    ln = math.sqrt(sum(v * v for v in n))
    return tuple(v / ln for v in n) if ln > 1e-15 else (0.0, 0.0, 0.0)  # type: ignore[return-value]


def front_winding_fraction(part: MeshPart) -> float:
    """Fraction of decisively front/back triangles whose winding normal
    faces the portrait camera (-y). Edge-on ribbons excluded."""
    front = back = 0
    for tri in part.mesh.triangles:
        ny = _tri_normal(part.mesh.vertices, tri)[1]
        if ny < -0.2:
            front += 1
        elif ny > 0.2:
            back += 1
    return front / (front + back) if front + back else 0.0


def correct_winding(part: MeshPart,
                    desired: Vec = CAMERA_DIR) -> int:
    """Flip triangles whose winding normal opposes `desired`.
    Returns flip count; recomputes vertex normals."""
    flips = 0
    tris = []
    for a, b, c in part.mesh.triangles:
        n = _tri_normal(part.mesh.vertices, (a, b, c))
        if sum(n[i] * desired[i] for i in range(3)) < 0:
            tris.append((a, c, b))
            flips += 1
        else:
            tris.append((a, b, c))
    part.mesh.triangles = tris
    part.normals = compute_vertex_normals(part.mesh)
    return flips


def _bounds(part: MeshPart) -> dict[str, Any]:
    vs = part.mesh.vertices
    return {"verts": len(vs), "tris": len(part.mesh.triangles),
            "min": [round(min(v[i] for v in vs), 4) for i in range(3)],
            "max": [round(max(v[i] for v in vs), 4) for i in range(3)],
            "front_winding": round(front_winding_fraction(part), 4)}


def diagnose(build: Any) -> dict[str, Any]:
    """Diag stage: measure, do not modify."""
    parts = {p.name: p for p in build.parts}
    diag: dict[str, Any] = {"parts": {}}
    for name in ("body_skin", "hair_strands_groom2",
                 "eyebrow_strands_jump_l", "jump_lashes_l",
                 "garment_collar"):
        if name in parts:
            diag["parts"][name] = _bounds(parts[name])
    hair = parts.get("hair_strands_groom2")
    if hair:
        vs = hair.mesh.vertices
        diag["hair_dive_verts_z_lt_1_595"] = sum(
            1 for v in vs if v[2] < 1.595)
        diag["hair_forehead_intrusion"] = sum(
            1 for v in vs if v[1] < -0.155 and v[2] < 1.66)
        diag["hair_max_abs_x"] = round(max(abs(v[0]) for v in vs), 4)
    brow = parts.get("eyebrow_strands_jump_l")
    if brow:
        # ridge surface y at brow x/z is about -0.158 inner, -0.143 outer
        diag["brow_front_y"] = round(
            min(v[1] for v in brow.mesh.vertices), 4)
    diag["finite"] = all(
        math.isfinite(c) for p in build.parts
        for v in p.mesh.vertices for c in v)
    diag["gate"] = bool(diag["finite"] and len(diag["parts"]) == 5)
    return diag


# ------------------------------------------------------------- P0 brows
def brow_surface_y(t: float) -> float:
    """Brow-ridge surface y (front is -y): inner -0.1585, outer -0.1435,
    measured from CC0 body vertices in the brow band."""
    return -(0.1585 - 0.0150 * t)


def surface_brows(per_brow: int = 700,
                  width_m: float = 0.00080) -> list[MeshPart]:
    """P0: strands rooted 1.2 mm proud of the ridge surface (groom2
    floated ~14 mm in front), arch/taper/sweep, winding corrected so
    ribbon normals face the camera instead of shading inside-out."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="neon_surface_brow")
        ao: list[float] = []
        for i in range(per_brow):
            t = _hash01(i, 51 if sx > 0 else 53)
            x = sx * (0.011 + 0.044 * t)
            arch = math.sin(math.pi * min(1.0, 0.12 + t * 0.95))
            z = 1.6365 + 0.0042 * arch - 0.0030 * t \
                + (_hash01(i, 54) - 0.5) * 0.0028
            y = brow_surface_y(t) - 0.0012 \
                + (_hash01(i, 55) - 0.5) * 0.0012
            length = 0.0075 + 0.0055 * math.sin(math.pi * t)
            direction = (sx * (0.55 + 0.35 * t), -0.04, 0.30 - 0.55 * t)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = x + direction[0] * length * f
                cy = y + direction[1] * length * f
                cz = z + direction[2] * length * f - 0.0010 * f * f
                w = width_m * (1 - 0.7 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
                ao += [0.45 + 0.35 * f] * 2
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"eyebrow_surface_neon_{side}",
                        category="hair", material="jump_brow", mesh=mesh)
        part.ao = ao
        correct_winding(part)
        parts.append(part)
    return parts


def brow_gate(parts: Sequence[MeshPart]) -> dict[str, Any]:
    offsets, winding = [], []
    for part in parts:
        winding.append(front_winding_fraction(part))
        for v in part.mesh.vertices[::8]:
            t = min(1.0, max(0.0, (abs(v[0]) - 0.011) / 0.044))
            offsets.append(brow_surface_y(t) - v[1])  # + = proud
    mean_off = sum(offsets) / len(offsets)
    return {"mean_surface_offset_m": round(mean_off, 5),
            "front_winding": [round(w, 4) for w in winding],
            "gate": bool(0.0003 <= mean_off <= 0.004
                         and min(winding) >= 0.95)}


# ------------------------------------------------------------ P1 lashes
def lid_lashes(per_eye: int = 170) -> list[MeshPart]:
    """P1: roots on the lid margin (y=-0.1478 measured lid surface,
    groom2 roots sat at -0.1365 buried behind the lid), tips forward
    and curved down, upper z capped below brow line."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="neon_lid_lashes")
        ao: list[float] = []
        for i in range(per_eye):
            upper = i < per_eye * 0.74
            t = _hash01(i, 41 if sx > 0 else 43)
            ang = math.pi * (0.06 + 0.88 * t)
            ex = sx * EYE_X - sx * 0.0132 * math.cos(ang)
            ez = EYE_Z + (0.0078 if upper else -0.0068) * math.sin(ang) \
                + (0.0032 if upper else -0.0026)
            ey = -0.1478
            length = (0.0078 if upper else 0.0040) \
                * (0.55 + 0.6 * math.sin(math.pi * min(1.0, t * 1.12)))
            direction = (sx * (t - 0.35) * 0.65, -0.92,
                         0.42 if upper else -0.40)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = ex + direction[0] * length * f
                cy = ey + direction[1] * length * f
                cz = min(1.6345, ez + direction[2] * length * f
                         - (0.0024 if upper else -0.0008) * f * f)
                w = 0.00030 * (1 - 0.75 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
                ao += [0.35 + 0.45 * f] * 2
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"lid_lashes_neon_{side}", category="hair",
                        material="lash", mesh=mesh)
        part.ao = ao
        correct_winding(part)
        parts.append(part)
    return parts


def apply_lid_shadow(build: Any) -> dict[str, Any]:
    """P1 lid shadow: darken body/lid AO in the upper-lid crescent so
    lashes sit in a shadow line instead of on bright skin."""
    darkened = 0
    for part in build.parts:
        if part.name != "body_skin" and not part.name.startswith(
                ("eyelid", "lowerlid")):
            continue
        if len(part.ao) != len(part.mesh.vertices):
            part.ao = [1.0] * len(part.mesh.vertices)
        ao = list(part.ao)
        for i, (x, y, z) in enumerate(part.mesh.vertices):
            for sx in (1, -1):
                dx = (x - sx * EYE_X) / 0.017
                dz = (z - (EYE_Z + 0.006)) / 0.009
                d2 = dx * dx + dz * dz
                if d2 < 1.0 and y < -0.135:
                    ao[i] = min(ao[i], 0.38 + 0.42 * d2)
                    darkened += 1
                    break
        part.ao = ao
    return {"lid_shadow_verts": darkened}


def lash_gate(parts: Sequence[MeshPart],
              shadow: dict[str, Any]) -> dict[str, Any]:
    roots_y = [p.mesh.vertices[i][1] for p in parts
               for i in range(0, len(p.mesh.vertices), 8)]
    max_z = max(v[2] for p in parts for v in p.mesh.vertices)
    min_y = min(v[1] for p in parts for v in p.mesh.vertices)
    winding = [front_winding_fraction(p) for p in parts]
    return {"root_y_mean": round(sum(roots_y) / len(roots_y), 4),
            "tip_front_y": round(min_y, 4), "max_z": round(max_z, 4),
            "front_winding": [round(w, 4) for w in winding],
            "lid_shadow_verts": shadow["lid_shadow_verts"],
            "gate": bool(max(roots_y) <= -0.146 and min_y < -0.150
                         and max_z <= 1.635 and min(winding) >= 0.90
                         and shadow["lid_shadow_verts"] > 0)}


# -------------------------------------------------------------- P2 hair
def anti_dive_twist_hair(body: MeshPart, *, guides: int = 430,
                         children: int = 18, knots: int = 6,
                         width_m: float = 0.0046
                         ) -> tuple[MeshPart, dict[str, Any]]:
    """P2 hair geometry. Anti-dive: flow z clamped to a per-region max
    drop and an absolute floor (groom2 tips dove to z=1.568 at the
    sides), |x| capped inside silhouette, forehead intrusion blocked.
    Twist: one ribbon per strand whose width axis rotates along the
    strand (phase + 1.35 rad), replacing groom2's doubled cross
    ribbons: coverage from twist, triangles roughly halved."""
    if len(body.normals) != len(body.mesh.vertices):
        body.normals = compute_vertex_normals(body.mesh)
    cands = []
    for v, n in zip(body.mesh.vertices, body.normals):
        x, y, z = v
        if z < 1.612 or abs(x) > 0.098 or z < hairline_z(x, y):
            continue
        if y < -0.150 and z < 1.672:
            continue
        if n[2] < -0.25:
            continue
        cands.append((v, n))
    if not cands:
        raise ValueError("no scalp candidates")
    buckets: dict[tuple[int, int, int], tuple] = {}
    for v, n in cands:
        key = (round(v[0] / 0.008), round(v[1] / 0.008),
               round(v[2] / 0.008))
        buckets.setdefault(key, (v, n))
    roots = sorted(buckets.values(),
                   key=lambda vn: _hash01(int(vn[0][0] * 1e5)
                                          ^ int(vn[0][1] * 1e5), 11))
    roots = roots[:guides]
    mesh = Mesh(kind="neon_antidive_twist_hair")
    ao: list[float] = []
    flyaways = clamped = 0
    twist_axes: set[int] = set()
    for g, (root, normal) in enumerate(roots):
        x, y, z = root
        side = max(0.0, (abs(x) - 0.052) / 0.046)
        front = max(0.0, (-y - 0.09) / 0.08)
        length = (0.038 - 0.030 * side - 0.010 * front) \
            * (0.8 + 0.4 * _hash01(g, 7))
        max_drop = 0.016 + 0.022 * (1 - side)   # sides stay short
        z_floor = max(1.598, z - max_drop)
        sweep_x = 0.028 * (1 - side) \
            - 0.010 * side * (1 if x >= 0 else -1)
        flow = []
        for k in range(knots):
            f = k / (knots - 1)
            fall = max(0.0, f - 0.5) / 0.5
            px = x + normal[0] * 0.008 * f + sweep_x * f * f \
                - side * x * 0.24 * f
            py = y + normal[1] * 0.005 * f + (0.040 - 0.004 * side) * f
            pz = z + normal[2] * 0.005 * f + 0.010 * front * f \
                - length * fall * fall - 0.007 * f * f
            if pz < z_floor:
                pz = z_floor
                clamped += 1
            px = math.copysign(min(abs(px), 0.098), px)
            py = max(py, -0.154)
            flow.append((px, py, pz))
        for c in range(children):
            s = g * children + c
            fly = _hash01(s, 77) < 0.025
            flyaways += fly
            lift = 0.005 + 0.007 * _hash01(s, 78) if fly else 0.0
            shade = 0.78 + 0.45 * _hash01(s, 79)
            off = ((_hash01(s, 1) - 0.5) * 0.007,
                   (_hash01(s, 2) - 0.5) * 0.007,
                   (_hash01(s, 3) - 0.5) * 0.004)
            pull = 0.6 + 0.35 * _hash01(s, 2)
            phase = _hash01(s, 31) * math.pi
            base = len(mesh.vertices)
            for k in range(knots):
                f = k / (knots - 1)
                gp = flow[k]
                spread = 1 - f * pull
                px = gp[0] + off[0] * spread \
                    + lift * f * (1 if gp[0] >= 0 else -1)
                py = gp[1] + off[1] * spread
                pz = max(z_floor - 0.004,
                         gp[2] + off[2] * spread + lift * 0.6 * f)
                px = math.copysign(min(abs(px), 0.100), px)
                py = max(py, -0.155)
                w = width_m * (1 - 0.68 * f) * (0.5 if fly else 1.0)
                theta = phase + 1.35 * f        # ribbon twist
                twist_axes.add(round(theta * 4))
                ax, az = math.cos(theta) * w, math.sin(theta) * w
                mesh.vertices += [(px - ax, py, pz - az),
                                  (px + ax, py, pz + az)]
                ao += [min(1.0, (0.34 + 0.66 * f) * shade)] * 2
            for k in range(knots - 1):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
    part = MeshPart(name="hair_neon_antidive", category="hair",
                    material="jump_hair", mesh=mesh)
    part.ao = ao
    flips = correct_winding(part)
    vs = mesh.vertices
    stats = {"scalp_candidates": len(cands), "guides": len(roots),
             "strands": len(roots) * children, "flyaways": flyaways,
             "knots": knots, "anti_dive_clamps": clamped,
             "twist_axis_buckets": len(twist_axes),
             "winding_flips": flips,
             "dive_verts_z_lt_1_595": sum(1 for v in vs if v[2] < 1.595),
             "forehead_intrusion": sum(
                 1 for v in vs if v[1] < -0.155 and v[2] < 1.66),
             "max_abs_x": round(max(abs(v[0]) for v in vs), 4),
             "min_z": round(min(v[2] for v in vs), 4),
             "triangles": len(mesh.triangles),
             "front_winding": round(front_winding_fraction(part), 4)}
    stats["gate"] = bool(
        stats["dive_verts_z_lt_1_595"] == 0
        and stats["forehead_intrusion"] == 0
        and stats["max_abs_x"] <= 0.102
        and stats["triangles"] < 75000
        and stats["twist_axis_buckets"] >= 8
        and stats["front_winding"] >= 0.85)
    return part, stats


# ------------------------------------------- P3 hair look / AO feather
def feather_scalp_shadow(body: MeshPart) -> dict[str, Any]:
    """P3: scalp shadow feathers across a 28 mm band at the hairline
    instead of groom2's hard AO step (the painted-cap edge)."""
    if len(body.ao) != len(body.mesh.vertices):
        body.ao = [1.0] * len(body.mesh.vertices)
    ao = list(body.ao)
    feathered = 0
    for i, (x, y, z) in enumerate(body.mesh.vertices):
        if abs(x) > 0.100 or (y < -0.150 and z < 1.672):
            continue
        d = z - hairline_z(x, y)
        if d < -0.016 or d > 0.030:
            continue
        t = min(1.0, max(0.0, (d + 0.016) / 0.028))
        t = t * t * (3 - 2 * t)                 # smoothstep feather
        target = 0.80 - 0.62 * t                # 0.80 below, 0.18 above
        if target < ao[i]:
            ao[i] = target
            feathered += 1
    body.ao = ao
    return {"feathered_verts": feathered, "band_m": 0.028}


# ------------------------------------------------------------ P4 collar
def seat_collar(build: Any, materials: dict) -> dict[str, Any]:
    """P4: collar pulled onto the neck (x*0.93, y toward neck centre,
    z seated +4 mm), ribbed AO stripes by angle, tone matched to the
    garment so it stops reading as a pale grey band."""
    top = materials["garment_top"]
    materials["garment_collar"] = dataclasses.replace(
        top, name="garment_collar", color_hex="#31363F",
        base_color_linear=(0.029, 0.035, 0.045, 1.0), roughness=0.98)
    materials["collar_seam"] = dataclasses.replace(
        top, name="collar_seam", color_hex="#22262E",
        base_color_linear=(0.016, 0.019, 0.025, 1.0), roughness=0.98)
    moved = 0
    for part in build.parts:
        if "collar" not in part.name:
            continue
        part.mesh.vertices = [
            (x * 0.96, -0.020 + (y + 0.020) * 0.96, z + 0.001)
            for x, y, z in part.mesh.vertices]
        if len(part.ao) != len(part.mesh.vertices):
            part.ao = [1.0] * len(part.mesh.vertices)
        part.ao = [
            a * (0.62 + 0.30 * (0.5 + 0.5 * math.sin(
                math.atan2(v[1] + 0.020, v[0]) * 36)))
            for a, v in zip(part.ao, part.mesh.vertices)]
        part.normals = compute_vertex_normals(part.mesh)
        moved += 1
    return {"collar_parts_seated": moved}


# ------------------------------------------------------------- P5 light
def neon_light_rig():
    """P5: key down (skin was blowing out), fill/rim up for modelling,
    shadow softness up so lid/hair shadows read as penumbra."""
    from .render import LightRig
    return LightRig(preset="studio_dark", hdri_exposure_ev=0.12,
                    key_intensity=3.08, fill_intensity=1.02,
                    rim_intensity=1.48, shadow_softness=0.82)


# ----------------------------------------------------------------- build
def build_neon_locked(cycle: int = 176):
    """Diag -> P0 -> P1 -> P2, gates, then P3-P5 only if gates pass.
    Returns build, materials, light, stage receipt."""
    build, materials, light, receipt = build_groom2(cycle)
    build = copy.copy(build)
    materials = dict(materials)
    stages: dict[str, Any] = {}

    stages["diag"] = diagnose(build)

    # P0 surface brows, corrected winding
    build.parts = [p for p in build.parts
                   if not p.name.startswith("eyebrow_strands_jump")]
    brows = surface_brows()
    build.parts += brows
    stages["p0_brows"] = brow_gate(brows)

    # P1 lashes + lid shadow
    build.parts = [p for p in build.parts
                   if not p.name.startswith("jump_lashes")]
    lashes = lid_lashes()
    build.parts += lashes
    shadow = apply_lid_shadow(build)
    stages["p1_lashes"] = lash_gate(lashes, shadow)

    # P2 hair geometry anti-dive + twist
    build.parts = [p for p in build.parts
                   if p.name != "hair_strands_groom2"]
    body = next(p for p in build.parts if p.name == "body_skin")
    hair, hair_stats = anti_dive_twist_hair(body)
    build.parts.append(hair)
    stages["p2_hair_geom"] = hair_stats

    gates = [stages["diag"]["gate"], stages["p0_brows"]["gate"],
             stages["p1_lashes"]["gate"], stages["p2_hair_geom"]["gate"]]
    stages["p0_p2_gates_pass"] = all(gates)
    stages["p3_p7"] = "skipped_gate_failure"
    if all(gates):
        # P3 hair look AO feather + material
        stages["p3_hair_look"] = feather_scalp_shadow(body)
        materials["jump_hair"] = dataclasses.replace(
            materials["jump_hair"], color_hex="#241811",
            base_color_linear=(0.018, 0.010, 0.006, 1.0),
            roughness=0.78, anisotropy=0.85, specular_factor=0.0,
            sheen_color=(0.012, 0.008, 0.005), sheen_roughness=0.5)
        # P4 collar
        stages["p4_collar"] = seat_collar(build, materials)
        # P5 light rig
        light = neon_light_rig()
        stages["p5_light"] = dataclasses.asdict(light)
        stages["p3_p7"] = "p3_p5_applied_p6_p7_in_render"
    build.materials = materials
    receipt = dict(receipt)
    receipt["neon_locked_stages"] = stages
    receipt["licence"] = LICENCE_RECEIPT
    return build, materials, light, receipt


# ------------------------------------------------- P6 render / P7 gates
def render_neon_locked(out_dir: Path, *, width: int = 360,
                       height: int = 450) -> dict[str, Any]:
    from .human_ab import make_blind_manifest
    from .human_cycles import side_by_side
    from .human_hqi import score_human_build
    from .render import (apply_ssss, make_portrait_camera,
                         render_parts_to_rgba)

    out_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    build, materials, light, receipt = build_neon_locked(176)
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
    rgba = apply_ssss(rgba, width, height, fg)
    rgba = terminator_post(rgba, width, height, fg)
    render_s = time.perf_counter() - t2
    cand = out_dir / "neon-locked-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand.write_bytes(png)

    inc_path = out_dir / "jump-incumbent-v176.png"
    groom2_path = out_dir / "groom2-candidate.png"
    sbs = out_dir / "neon-locked-side-by-side.png"
    side_by_side(inc_path, cand, sbs, width=width, height=height)

    boxes = {"eyes": (int(width * .30), int(height * .30),
                      int(width * .70), int(height * .48)),
             "hair": (int(width * .22), int(height * .02),
                      int(width * .78), int(height * .30)),
             "collar": (int(width * .30), int(height * .68),
                        int(width * .70), int(height * .92)),
             "skin": (int(width * .38), int(height * .48),
                      int(width * .72), int(height * .72))}
    crops: dict[str, str] = {}
    groom2_rgba = None
    if groom2_path.exists():
        gw, gh, groom2_rgba = decode_png_rgba(groom2_path.read_bytes())
    for name, box in boxes.items():
        cw, ch, crop = _crop(rgba, width, height, box)
        p = out_dir / f"neon-locked-crop-{name}-candidate.png"
        p.write_bytes(encode_png_rgba(cw, ch, crop))
        crops[f"{name}_candidate"] = str(p)
        if groom2_rgba is not None:
            cw, ch, crop = _crop(groom2_rgba, gw, gh, box)
            p = out_dir / f"neon-locked-crop-{name}-groom2.png"
            p.write_bytes(encode_png_rgba(cw, ch, crop))
            crops[f"{name}_groom2"] = str(p)

    # P6 blind packet: candidate vs groom2 and vs v176, sealed truth
    opponents = [p for p in (groom2_path, inc_path) if p.exists()]
    pairs = make_blind_manifest([cand] * len(opponents), opponents,
                                seed=23)
    blind = {"judge_view": [p.judge_view() for p in pairs],
             "sealed": [dataclasses.asdict(p) for p in pairs],
             "judgments": [], "claim": "none until judged; Gurvir eyes"}
    blind_path = out_dir / "neon-locked-blind-packet.json"
    blind_path.write_text(json.dumps(blind, indent=1))

    # P7 HQI + timing gate
    score = score_human_build(
        build, render_stats={"samples_per_pixel": 4,
                             "render_width": width})
    hqi = round(float(score.get("hqi", score.get("score", 0.0))), 4)
    wall = build_s + render_s
    stages = receipt["neon_locked_stages"]
    result = {
        "locked_order": ["diag", "p0_brows", "p1_lashes", "p2_hair_geom",
                         "p3_hair_look", "p4_collar", "p5_light",
                         "p6_render_crops_blind", "p7_hqi_timing"],
        "stages": stages,
        "incumbent_v176": {"hqi": 19.6254, "verdict": "REJECT",
                           "wall_s": 5.321, "triangles": 47584},
        "groom2_candidate": {"hqi": 18.234, "verdict": "REJECT",
                             "wall_s": 13.31, "triangles": 92940},
        "candidate": {"path": str(cand),
                      "sha256": hashlib.sha256(png).hexdigest(),
                      "hqi": hqi,
                      "verdict": score.get("verdict", "REJECT"),
                      "build_s": round(build_s, 3),
                      "render_s": round(render_s, 3),
                      "wall_s": round(wall, 3),
                      "parts": len(build.parts),
                      "triangles": sum(len(p.mesh.triangles)
                                       for p in build.parts),
                      "render_stats": stats},
        "p7_gate": {
            "hqi_beats_groom2": hqi > 18.234,
            "hqi_beats_v176": hqi > 19.6254,
            "wall_under_groom2": wall < 13.31,
            "promote": bool(stages["p0_p2_gates_pass"]
                            and hqi > 18.234 and wall < 13.31),
            "note": "proxy gate only; Gurvir blind eyes final"},
        "side_by_side": str(sbs), "crops": crops,
        "blind_packet": str(blind_path),
        "licence": LICENCE_RECEIPT,
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
    }
    (out_dir / "neon-locked-receipt.json").write_text(
        json.dumps(result, indent=1))
    return result


def bench() -> dict[str, Any]:
    build, _m, _l, receipt = build_neon_locked(176)
    stages = receipt["neon_locked_stages"]
    t0 = time.perf_counter()
    for _ in range(20):
        surface_brows(per_brow=130)
    brow_s = (time.perf_counter() - t0) / 20
    t0 = time.perf_counter()
    for _ in range(20):
        lid_lashes(per_eye=85)
    lash_s = (time.perf_counter() - t0) / 20
    return {"stages_gate": stages["p0_p2_gates_pass"],
            "hair_triangles": stages["p2_hair_geom"]["triangles"],
            "hair_strands": stages["p2_hair_geom"]["strands"],
            "brow_build_s_quarter_density": round(brow_s, 4),
            "lash_build_s_half_density": round(lash_s, 4),
            "total_triangles": sum(len(p.mesh.triangles)
                                   for p in build.parts)}


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(bench(), indent=2))
