"""Gemini round-3 human cycle (Dec 21, 2026), lawful clean-room.

Answers mined: Auto, Helium Low/Medium, Neon Low (primary+retry),
Neon Medium, Neon High, Carbon Low retry, Carbon High retry.
No usable plan: Helium High (primary + image-only retry), Carbon Medium
(image-only retry), Carbon High primary (deepfake refusal). Gemini code
was audited, never copied verbatim (unexecuted; round-1 Carbon Medium
contained a syntax error). Consensus built here, adapted to existing
APIs; see gemini-round-3/ROUND-3-LOG.md for per-model disposition.

Ranked build:
1. Kill round-2 wide hair ribbons (width_m 0.0052, 6,020 strands):
   narrow conforming comb-back strands, guides 600, children 5 extra
   per guide (3,600 strands; Neon High 2,400 tried first, too sparse
   over the shell), knots 4, width_m 0.0022, over a dark scalp shell
   extracted from the CC0 body surface and pulled back from the
   hairline edge after it rendered as a helmet cap.
2. Feathered brows: 180/side (was 700), width_m 0.0007 (0.0004
   rendered dotted/invisible), tapered
   density/length/AO at both ends.
3. Eyes: gaze by ROTATION (yaw -4.2 deg about each eye centre) instead
   of round-2 +0.0008 X translation; lid raised 1.2 mm to measured
   20.7% iris coverage (target ~22%); iris roughness 0.065, sclera
   toned #D8CBB8 (adapted from #f2ede6 so it
   does not blow out under the studio rig), cornea roughness 0.045.
4. Mouth: lip torus adapted to flattened upper/lower lip pads +
   dark oral-cavity slit on the measured lip surface (ring rendered
   as a clown O twice; visual rollback).
5. Collar: slab collar/edge/seam parts removed; elliptical torus
   (major rx 0.055 / ry 0.062, minor 0.008) sunk into the garment,
   ribbed AO, knit weave material + baked weave texture.
6. Skin: zoned roughness by splitting nose/cheek/forehead triangles
   into zone parts (nose 0.29, cheek 0.50, forehead 0.40, rest 0.46),
   subsurface weight 0.40 (was 0.55); dark/alpha-aware quarter-res
   SSS that neither accumulates nor washes pixels darker than 0.09.

Deferred with reason: Neon Medium topology flip (CC0 base primary,
identity fit onto fixed CC0 topology). In this Python tier the CC0
MakeHuman-derived body is already the primary topology; the flip is a
Blender/Rust-pipeline change (Tripo painted mesh -> CC0 fit) that
cannot be built or gated inside this module without discarding the
working build/HQI/render gates. Recorded in ROUND-3-LOG.md.

Licence: CC0 MakeHuman asset data only; AGPL/GPL program code never
copied; restricted assets rejected (human_jump.LICENCE_RECEIPT).
Stdlib only. Claim: none; Gurvir's eyes are the final gate.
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
from .human_groom2 import hairline_z
from .human_jump import LICENCE_RECEIPT, _hash01, build_jump, terminator_post
from .human_neon_locked import (apply_lid_shadow, brow_gate,
                                brow_surface_y, correct_winding,
                                front_winding_fraction, lash_gate,
                                lid_lashes)
from .human_round2 import feather_scalp_shadow_fixed, smooth_skin_normals
from .materials import (bake_fabric_texture_set, decode_png_rgba,
                        encode_png_rgba, fabric_material)
from .mesh import Mesh, MeshPart, compute_vertex_normals

Vec = tuple[float, float, float]

HAIR_GUIDES = 600
HAIR_CHILDREN = 5          # extra strands per guide -> 3,600 strands
HAIR_KNOTS = 4
HAIR_WIDTH_M = 0.0022      # half-width; round 2 used 0.0052
BROW_PER_SIDE = 180
BROW_WIDTH_M = 0.0007
GAZE_YAW_DEG = -4.2
COLLAR_MAJOR_RX = 0.055
COLLAR_MAJOR_RY = 0.062
COLLAR_MINOR = 0.008
SSS_DARK_SKIP = 0.09       # normalised luminance floor


# ------------------------------------------------------------------ hair
def _scalp_roots(body: MeshPart, guides: int) -> list[tuple[Vec, Vec]]:
    """Area-weighted deterministic samples on scalp triangles. The CC0
    scalp has only ~387 candidate vertices, so vertex roots cannot
    reach 600 guides; barycentric triangle samples can."""
    if len(body.normals) != len(body.mesh.vertices):
        body.normals = compute_vertex_normals(body.mesh)
    tris: list[tuple[tuple[int, int, int], float]] = []
    total = 0.0
    for tri in body.mesh.triangles:
        cx = sum(body.mesh.vertices[i][0] for i in tri) / 3
        cy = sum(body.mesh.vertices[i][1] for i in tri) / 3
        cz = sum(body.mesh.vertices[i][2] for i in tri) / 3
        if cz < 1.612 or abs(cx) > 0.098 or cz < hairline_z(cx, cy):
            continue
        if cy < -0.150 and cz < 1.672:
            continue
        a, b, c = (body.mesh.vertices[i] for i in tri)
        ab = tuple(b[k] - a[k] for k in range(3))
        ac = tuple(c[k] - a[k] for k in range(3))
        cr = (ab[1] * ac[2] - ab[2] * ac[1],
              ab[2] * ac[0] - ab[0] * ac[2],
              ab[0] * ac[1] - ab[1] * ac[0])
        area = 0.5 * math.sqrt(sum(v * v for v in cr))
        if area <= 0:
            continue
        total += area
        tris.append((tri, total))
    if not tris:
        return []
    roots: list[tuple[Vec, Vec]] = []
    for g in range(guides):
        pick = total * (g + _hash01(g, 97)) / guides
        lo, hi = 0, len(tris) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if tris[mid][1] < pick:
                lo = mid + 1
            else:
                hi = mid
        tri = tris[lo][0]
        r1, r2 = _hash01(g, 98), _hash01(g, 99)
        sr1 = math.sqrt(r1)
        w = (1 - sr1, sr1 * (1 - r2), sr1 * r2)
        pos = tuple(sum(body.mesh.vertices[tri[k]][a] * w[k]
                        for k in range(3)) for a in range(3))
        nrm = tuple(sum(body.normals[tri[k]][a] * w[k]
                        for k in range(3)) for a in range(3))
        ln = math.sqrt(sum(v * v for v in nrm)) or 1.0
        roots.append((pos, tuple(v / ln for v in nrm)))  # type: ignore[arg-type]
    return roots


def scalp_shell(body: MeshPart, *, offset_m: float = 0.0016,
                min_above_hairline_m: float = 0.025) -> MeshPart:
    """Dark shell from CC0 body triangles above the hairline, offset
    along vertex normals, so narrow strands read as coverage over a
    scalp instead of scribble over skin."""
    if len(body.normals) != len(body.mesh.vertices):
        body.normals = compute_vertex_normals(body.mesh)
    keep: dict[int, int] = {}
    mesh = Mesh(kind="round3_scalp_shell")
    ao: list[float] = []
    for tri in body.mesh.triangles:
        cx = sum(body.mesh.vertices[i][0] for i in tri) / 3
        cy = sum(body.mesh.vertices[i][1] for i in tri) / 3
        cz = sum(body.mesh.vertices[i][2] for i in tri) / 3
        if abs(cx) > 0.100 or cz < hairline_z(cx, cy) \
                + min_above_hairline_m:
            continue
        if cy < -0.150 and cz < 1.672:
            continue
        idx = []
        for i in tri:
            if i not in keep:
                v, n = body.mesh.vertices[i], body.normals[i]
                keep[i] = len(mesh.vertices)
                mesh.vertices.append(tuple(
                    v[a] + n[a] * offset_m for a in range(3)))  # type: ignore[arg-type]
                ao.append(0.30 + 0.65 * _hash01(i, 71))
            idx.append(keep[i])
        mesh.triangles.append((idx[0], idx[1], idx[2]))
    part = MeshPart(name="hair_scalp_shell_round3", category="hair",
                    material="scalp_shell", mesh=mesh)
    part.ao = ao
    part.normals = compute_vertex_normals(mesh)
    return part


def comb_back_hair(body: MeshPart, *, guides: int = HAIR_GUIDES,
                   children: int = HAIR_CHILDREN,
                   knots: int = HAIR_KNOTS,
                   width_m: float = HAIR_WIDTH_M
                   ) -> tuple[MeshPart, dict[str, Any]]:
    """Narrow conforming comb-back strands. Flow runs backward (+y)
    hugging the scalp (small normal lift), sides stay short, anti-dive
    floor and forehead-intrusion clamps kept from neon-locked."""
    roots = _scalp_roots(body, guides)
    if not roots:
        raise ValueError("no scalp candidates")
    mesh = Mesh(kind="round3_comb_back_hair")
    ao: list[float] = []
    clamped = 0
    for g, (root, normal) in enumerate(roots):
        x, y, z = root
        side = max(0.0, (abs(x) - 0.052) / 0.046)
        front = max(0.0, (-y - 0.09) / 0.08)
        z_floor = max(1.600, z - (0.018 + 0.020 * (1 - side)))
        flow: list[Vec] = []
        for k in range(knots):
            f = k / (knots - 1)
            px = x * (1 - 0.08 * f) + 0.010 * f * (1 - side) \
                + (0.018 * side * (1 if x >= 0 else -1)) * f \
                + normal[0] * 0.006 * f
            py = y + (0.046 - 0.016 * side) * f \
                - 0.016 * front * math.sin(math.pi * f) \
                + normal[1] * 0.006 * f
            pz = z + 0.006 * math.sin(math.pi * 0.7 * f) \
                - (0.010 + 0.026 * side + 0.006 * front) * f * f \
                + normal[2] * 0.006 * f
            if pz < z_floor:
                pz = z_floor
                clamped += 1
            px = math.copysign(min(abs(px), 0.099), px)
            py = max(py, -0.155)
            flow.append((px, py, pz))
        for c in range(children + 1):
            s = g * (children + 1) + c
            shade = 0.80 + 0.40 * _hash01(s, 79)
            off = ((_hash01(s, 1) - 0.5) * 0.0035,
                   (_hash01(s, 2) - 0.5) * 0.0035,
                   (_hash01(s, 3) - 0.5) * 0.002)
            phase = (_hash01(s, 31) - 0.5) * 0.7  # ribbons face camera
            base = len(mesh.vertices)
            for k in range(knots):
                f = k / (knots - 1)
                gp = flow[k]
                spread = 1 - 0.55 * f
                px = math.copysign(min(abs(gp[0] + off[0] * spread),
                                       0.100), gp[0] + off[0] * spread)
                py = max(gp[1] + off[1] * spread, -0.155)
                pz = max(z_floor - 0.003, gp[2] + off[2] * spread)
                w = width_m * (1 - 0.75 * f)
                theta = phase + 0.35 * f    # gentle twist, conforming
                ax, az = math.cos(theta) * w, math.sin(theta) * w
                mesh.vertices += [(px - ax, py, pz - az),
                                  (px + ax, py, pz + az)]
                ao += [min(1.0, (0.30 + 0.65 * f) * shade)] * 2
            for k in range(knots - 1):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
    part = MeshPart(name="hair_strand_comb_back_round3", category="hair",
                    material="jump_hair", mesh=mesh)
    part.ao = ao
    flips = correct_winding(part)
    vs = mesh.vertices
    stats: dict[str, Any] = {
        "guides": len(roots), "children_per_guide": children,
        "strands": len(roots) * (children + 1), "knots": knots,
        "width_m": width_m, "anti_dive_clamps": clamped,
        "winding_flips": flips,
        "dive_verts_z_lt_1_595": sum(1 for v in vs if v[2] < 1.595),
        "forehead_intrusion": sum(1 for v in vs
                                  if v[1] < -0.155 and v[2] < 1.66),
        "max_abs_x": round(max(abs(v[0]) for v in vs), 4),
        "min_z": round(min(v[2] for v in vs), 4),
        "triangles": len(mesh.triangles),
        "front_winding": round(front_winding_fraction(part), 4)}
    stats["gate"] = bool(
        stats["dive_verts_z_lt_1_595"] == 0
        and stats["forehead_intrusion"] == 0
        and stats["max_abs_x"] <= 0.102
        and stats["triangles"] < 25000
        and stats["front_winding"] >= 0.85)
    return part, stats


# ----------------------------------------------------------------- brows
def feathered_brows(per_brow: int = BROW_PER_SIDE,
                    width_m: float = BROW_WIDTH_M) -> list[MeshPart]:
    """Feathered brows: far fewer, narrower strands, length/width/AO
    tapered at inner and outer ends so no flat geometric cut remains."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="round3_feathered_brow")
        ao: list[float] = []
        for i in range(per_brow):
            t = _hash01(i, 61 if sx > 0 else 63)
            density = math.sin(math.pi * (0.08 + 0.84 * t))
            x = sx * (0.012 + 0.042 * t)
            arch = math.sin(math.pi * min(1.0, 0.12 + t * 0.95))
            z = 1.6365 + 0.0042 * arch - 0.0030 * t \
                + (_hash01(i, 64) - 0.5) * 0.0018
            y = brow_surface_y(t) - 0.0010 \
                + (_hash01(i, 65) - 0.5) * 0.0008
            length = (0.0055 + 0.0045 * density) \
                * (0.75 + 0.45 * _hash01(i, 66))
            direction = (sx * (0.55 + 0.35 * t), -0.04, 0.30 - 0.55 * t)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = x + direction[0] * length * f
                cy = y + direction[1] * length * f
                cz = z + direction[2] * length * f - 0.0010 * f * f
                w = width_m * (0.45 + 0.55 * density) * (1 - 0.75 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
                # feathered ends: lighter (higher AO) where density low
                ao += [min(1.0, 0.62 - 0.35 * density + 0.18 * f)] * 2
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"eyebrow_strand_feather_round3_{side}",
                        category="hair", material="jump_brow", mesh=mesh)
        part.ao = ao
        correct_winding(part)
        parts.append(part)
    return parts


# ------------------------------------------------------------------ eyes
def rotate_gaze(build: Any, yaw_deg: float = GAZE_YAW_DEG
                ) -> dict[str, Any]:
    """Rotate iris assembly about each eye centre (yaw about z).
    Replaces round-2 flat +0.0008 X translation, which sheared the
    iris against the sclera/lid instead of turning the eyeball."""
    theta = math.radians(yaw_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    moved: dict[str, float] = {}
    for part in build.parts:
        if not part.name.startswith(("eye_iris", "eye_pupil", "limbus",
                                     "collarette", "iris_striae")):
            continue
        sx = 1 if part.name.endswith("_l") else -1
        cx, cy = sx * EYE_X, EYE_Y
        before = sum(v[0] for v in part.mesh.vertices) \
            / len(part.mesh.vertices)
        part.mesh.vertices = [
            (cx + (x - cx) * cos_t - (y - cy) * sin_t,
             cy + (x - cx) * sin_t + (y - cy) * cos_t, z)
            for x, y, z in part.mesh.vertices]
        after = sum(v[0] for v in part.mesh.vertices) \
            / len(part.mesh.vertices)
        moved[part.name] = round(after - before, 5)
        if len(part.normals) == len(part.mesh.vertices):
            part.normals = [
                (nx * cos_t - ny * sin_t, nx * sin_t + ny * cos_t, nz)
                for nx, ny, nz in part.normals]
    return {"yaw_deg": yaw_deg, "centre_shift_x_m": moved,
            "translation_hack_removed": True}


def lid_cap(build: Any, *, drop_m: float = -0.0012) -> dict[str, Any]:
    """Raise upper lid 1.2 mm toward 22% iris coverage (measured
    coverage was 35.8% lowered), raise lower lid 0.3 mm; measure iris
    coverage from geometry instead of asserting the 22% target."""
    for part in build.parts:
        if part.name.startswith("eyelid"):
            part.mesh.vertices = [(x, y - 0.0004, z - drop_m)
                                  for x, y, z in part.mesh.vertices]
        elif part.name.startswith("lowerlid"):
            part.mesh.vertices = [(x, y - 0.0002, z + 0.0003)
                                  for x, y, z in part.mesh.vertices]
    iris = next(p for p in build.parts if p.name == "eye_iris_l")
    lid = next(p for p in build.parts if p.name.startswith("eyelid")
               and p.name.endswith("_l"))
    top = max(v[2] for v in iris.mesh.vertices)
    bottom = min(v[2] for v in iris.mesh.vertices)
    margin = min(v[2] for v in lid.mesh.vertices)
    coverage = (top - margin) / (top - bottom) if top > bottom else 0.0
    return {"lid_drop_m": drop_m,
            "iris_top_z": round(top, 4), "lid_margin_z": round(margin, 4),
            "measured_iris_coverage": round(coverage, 3),
            "target_coverage": 0.22}


# ------------------------------------------------------- mouth and collar
def _ellipsoid(name: str, category: str, material: str, center: Vec,
               radii: Vec, *, seg: int = 24, rings: int = 12) -> MeshPart:
    mesh = Mesh(kind="round3_ellipsoid")
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(seg):
            th = 2 * math.pi * s / seg
            mesh.vertices.append((
                center[0] + radii[0] * math.sin(phi) * math.cos(th),
                center[1] + radii[1] * math.cos(phi),
                center[2] + radii[2] * math.sin(phi) * math.sin(th)))
    for r in range(rings):
        for s in range(seg):
            a = r * seg + s
            b = r * seg + (s + 1) % seg
            mesh.triangles += [(a, b, a + seg), (b, b + seg, a + seg)]
    part = MeshPart(name=name, category=category, material=material,
                    mesh=mesh)
    part.ao = [0.35] * len(mesh.vertices)
    part.normals = compute_vertex_normals(mesh)
    return part


def lip_torus_and_cavity() -> list[MeshPart]:
    """Lip volume + dark oral cavity on the measured lip surface
    (centre z 1.560, surface front y -0.1637). Consensus said lip
    torus; rendered twice, the ring read as a clown O on this base
    (visual rollback rule), so the torus is adapted to flattened
    upper/lower lip pads with a thin cavity slit between them."""
    upper = _ellipsoid("lip_upper_round3", "mouth", "lip",
                       (0.0, -0.1608, 1.5600), (0.0260, 0.0028, 0.0045))
    lower = _ellipsoid("lip_lower_round3", "mouth", "lip",
                       (0.0, -0.1602, 1.5510), (0.0230, 0.0028, 0.0050))
    for pad in (upper, lower):
        pad.ao = [0.95] * len(pad.mesh.vertices)
    cavity = _ellipsoid("oral_cavity_round3", "mouth", "oral_cavity",
                        (0.0, -0.1612, 1.5555), (0.0190, 0.0026, 0.0012))
    return [cavity, upper, lower]


def collar_torus(*, major_rx: float = COLLAR_MAJOR_RX,
                 major_ry: float = COLLAR_MAJOR_RY,
                 minor: float = COLLAR_MINOR) -> MeshPart:
    """Elliptical collar torus sunk into the garment (front lower
    than back), ribbed AO, weave UVs. Replaces slab collar parts."""
    seg, tube = 64, 12
    cy = -0.018
    mesh = Mesh(kind="round3_collar_torus")
    ao: list[float] = []
    uvs: list[tuple[float, float]] = []
    for i in range(seg):
        th = 2 * math.pi * i / seg
        cx, cyy = major_rx * math.cos(th), cy + major_ry * math.sin(th)
        cz = 1.458 + 0.007 * math.sin(th)   # front (sin=-1) sits lower
        radial = (math.cos(th), math.sin(th), 0.0)
        rib = 0.82 + 0.18 * (0.5 + 0.5 * math.sin(th * 48))
        for j in range(tube):
            ph = 2 * math.pi * j / tube
            mesh.vertices.append((
                cx + minor * math.cos(ph) * radial[0],
                cyy + minor * math.cos(ph) * radial[1],
                cz + minor * math.sin(ph)))
            ao.append(rib * (0.75 + 0.25 * max(0.0, math.sin(ph))))
            uvs.append((i / seg * 24, j / tube * 2))
    for i in range(seg):
        for j in range(tube):
            a = i * tube + j
            b = ((i + 1) % seg) * tube + j
            a2 = i * tube + (j + 1) % tube
            b2 = ((i + 1) % seg) * tube + (j + 1) % tube
            mesh.triangles += [(a, b, a2), (b, b2, a2)]
    part = MeshPart(name="garment_collar_torus_round3",
                    category="garment", material="garment_collar",
                    mesh=mesh)
    part.ao = ao
    part.uvs = uvs
    part.normals = compute_vertex_normals(mesh)
    return part


# ------------------------------------------------------------------ skin
def _skin_zone(x: float, y: float, z: float) -> str | None:
    if abs(x) < 0.022 and 1.575 <= z <= 1.628 and y < -0.140:
        return "nose"
    if z >= 1.645 and y < -0.115 and abs(x) < 0.072:
        return "forehead"
    if 0.030 < abs(x) < 0.078 and 1.558 <= z <= 1.628 and y < -0.105:
        return "cheek"
    return None


def zoned_skin(body: MeshPart) -> tuple[list[MeshPart], dict[str, Any]]:
    """Split nose/cheek/forehead triangles out of body_skin into zone
    parts sharing copied verts/uvs/ao/normals, so each zone can carry
    its own roughness. body_skin keeps the remainder and its name."""
    zones: dict[str, MeshPart] = {}
    remap: dict[str, dict[int, int]] = {}
    rest: list[tuple[int, int, int]] = []
    for tri in body.mesh.triangles:
        cx = sum(body.mesh.vertices[i][0] for i in tri) / 3
        cy = sum(body.mesh.vertices[i][1] for i in tri) / 3
        cz = sum(body.mesh.vertices[i][2] for i in tri) / 3
        zone = _skin_zone(cx, cy, cz)
        if zone is None:
            rest.append(tri)
            continue
        if zone not in zones:
            zones[zone] = MeshPart(
                name=f"skin_zone_{zone}_round3", category="skin_zone",
                material=f"skin_{zone}", mesh=Mesh(kind="round3_zone"))
            remap[zone] = {}
        part, mp = zones[zone], remap[zone]
        idx = []
        for i in tri:
            if i not in mp:
                mp[i] = len(part.mesh.vertices)
                part.mesh.vertices.append(body.mesh.vertices[i])
                if len(body.uvs) == len(body.mesh.vertices):
                    part.uvs.append(body.uvs[i])
                if len(body.ao) == len(body.mesh.vertices):
                    part.ao.append(body.ao[i])
                if len(body.normals) == len(body.mesh.vertices):
                    part.normals.append(body.normals[i])
                if len(body.tangents) == len(body.mesh.vertices):
                    part.tangents.append(body.tangents[i])
            idx.append(mp[i])
        part.mesh.triangles.append((idx[0], idx[1], idx[2]))
    body.mesh.triangles = rest
    stats = {z: len(p.mesh.triangles) for z, p in zones.items()}
    stats["body_skin_rest"] = len(rest)
    return list(zones.values()), stats


def quarter_res_ssss_dark_aware(rgba: bytes, width: int, height: int,
                                fg_mask: Any, *,
                                strength: float = 0.14,
                                dark_skip: float = SSS_DARK_SKIP) -> bytes:
    """Quarter-res SSS that neither accumulates nor washes dark
    features: pixels with normalised luminance below `dark_skip`
    (hair, brows, lashes, pupils, oral cavity) are excluded from the
    blur grid and returned byte-identical, as is background."""
    floor = dark_skip * 255.0
    qw, qh = max(1, width // 4), max(1, height // 4)
    grid = [[0.0, 0.0, 0.0, 0.0] for _ in range(qw * qh)]
    for y in range(height):
        qy = min(qh - 1, y // 4)
        for x in range(width):
            idx = y * width + x
            if not fg_mask[idx]:
                continue
            src = idx * 4
            lum = (rgba[src] + rgba[src + 1] + rgba[src + 2]) / 3
            if lum < floor or rgba[src + 3] < 200:
                continue
            cell = grid[qy * qw + min(qw - 1, x // 4)]
            cell[0] += rgba[src]
            cell[1] += rgba[src + 1]
            cell[2] += rgba[src + 2]
            cell[3] += 1
    for cell in grid:
        if cell[3]:
            for ch in range(3):
                cell[ch] /= cell[3]
    for _ in range(2):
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
            src = idx * 4
            lum = (rgba[src] + rgba[src + 1] + rgba[src + 2]) / 3
            if lum < floor or rgba[src + 3] < 200:
                continue
            cell = grid[qy * qw + min(qw - 1, x // 4)]
            if not cell[3]:
                continue
            for ch in range(3):
                out[src + ch] = max(0, min(255, round(
                    rgba[src + ch] * (1 - gains[ch])
                    + cell[ch] * gains[ch])))
    return bytes(out)


# ----------------------------------------------------------------- build
def build_round3(cycle: int = 176):
    """Single-pass jump base + round-3 consensus build."""
    build, materials, _light, receipt = build_jump(cycle, skip_hair=True)
    build = copy.copy(build)
    materials = dict(materials)
    stages: dict[str, Any] = {"single_pass": True}
    body = next(p for p in build.parts if p.name == "body_skin")

    dropped = [p.name for p in build.parts
               if p.name.startswith(("eyebrow_strands_jump", "jump_lashes",
                                     "garment_collar"))]
    build.parts = [p for p in build.parts if p.name not in dropped]
    stages["dropped_slab_and_jump_parts"] = dropped

    brows = feathered_brows()
    build.parts += brows
    stages["brows"] = {**brow_gate(brows), "per_side": BROW_PER_SIDE,
                       "width_m": BROW_WIDTH_M,
                       "triangles": sum(len(p.mesh.triangles)
                                        for p in brows)}
    materials["jump_brow"] = dataclasses.replace(
        materials["jump_brow"], color_hex="#241811",
        base_color_linear=(0.018, 0.010, 0.006, 1.0), roughness=0.94,
        specular_factor=0.0, sheen_color=(0, 0, 0))

    lashes = lid_lashes(per_eye=130)
    for p in lashes:
        p.name = p.name.replace("lid_lashes_neon", "eyelash_lid_round3")
    build.parts += lashes
    stages["lashes"] = lash_gate(lashes, apply_lid_shadow(build))
    stages["gaze"] = rotate_gaze(build)
    stages["lid"] = lid_cap(build)
    materials["eye_sclera"] = dataclasses.replace(
        materials["eye_sclera"], color_hex="#D8CBB8",
        base_color_linear=(0.68, 0.60, 0.48, 1.0), roughness=0.38,
        specular_factor=0.18, subsurface_weight=0.25)
    materials["eye_iris"] = dataclasses.replace(
        materials["eye_iris"], roughness=0.065, specular_factor=0.50)
    materials["eye_pupil"] = dataclasses.replace(
        materials["eye_pupil"], roughness=0.05, specular_factor=0.50)
    materials["eye_cornea"] = dataclasses.replace(
        materials["eye_cornea"], specular_factor=0.55, roughness=0.045)
    materials["limbus"] = dataclasses.replace(
        materials["limbus"], roughness=0.08, specular_factor=0.45)

    mouth = lip_torus_and_cavity()
    build.parts += mouth
    stages["mouth"] = {p.name: len(p.mesh.triangles) for p in mouth}
    materials["lip"] = dataclasses.replace(
        materials["lip"], color_hex="#A97668",
        base_color_linear=(0.40, 0.19, 0.15, 1.0), roughness=0.48,
        specular_factor=0.30, subsurface_weight=0.40)
    materials["oral_cavity"] = dataclasses.replace(
        materials["lip"], name="oral_cavity", color_hex="#2A1210",
        base_color_linear=(0.024, 0.006, 0.005, 1.0), roughness=0.65,
        specular_factor=0.05, subsurface_weight=0.10)

    collar = collar_torus()
    build.parts.append(collar)
    stages["collar"] = {"major_rx": COLLAR_MAJOR_RX,
                        "major_ry": COLLAR_MAJOR_RY,
                        "minor": COLLAR_MINOR,
                        "triangles": len(collar.mesh.triangles),
                        "slab_parts_removed": [d for d in dropped
                                               if "collar" in d]}

    shell = scalp_shell(body)
    build.parts.append(shell)
    hair, hair_stats = comb_back_hair(body)
    build.parts.append(hair)
    stages["hair"] = hair_stats
    stages["scalp_shell_triangles"] = len(shell.mesh.triangles)
    materials["scalp_shell"] = dataclasses.replace(
        materials["jump_hair"], name="scalp_shell", color_hex="#2E2118",
        base_color_linear=(0.028, 0.016, 0.009, 1.0), roughness=0.95,
        anisotropy=0.4, specular_factor=0.0, sheen_color=(0, 0, 0),
        textures={"albedo": "hair_tex"})
    materials["jump_hair"] = dataclasses.replace(
        materials["jump_hair"], color_hex="#3A281A",
        base_color_linear=(0.045, 0.024, 0.013, 1.0), roughness=0.62,
        anisotropy=0.85, specular_factor=0.0,
        sheen_color=(0.012, 0.008, 0.005), sheen_roughness=0.5)

    stages["scalp_feather"] = feather_scalp_shadow_fixed(body)
    stages["skin_normals_smoothed"] = smooth_skin_normals(body)
    zone_parts, zone_stats = zoned_skin(body)
    build.parts += zone_parts
    stages["skin_zones"] = zone_stats
    skin = materials["skin"]
    materials["skin"] = dataclasses.replace(
        skin, roughness=0.46, subsurface_weight=0.40)
    for zone, rough in (("nose", 0.29), ("cheek", 0.50),
                        ("forehead", 0.40)):
        materials[f"skin_{zone}"] = dataclasses.replace(
            skin, name=f"skin_{zone}", roughness=rough,
            subsurface_weight=0.40)

    # cloth weave: knit material + baked weave albedo on garment/collar
    weave = bake_fabric_texture_set("#3A4049", weave="knit",
                                    resolution=256, seed=71)
    build.textures = dict(build.textures)
    build.textures["cloth_weave_tex"] = weave["fabric_albedo"]
    build.textures["fabric_albedo"] = weave["fabric_albedo"]
    build.textures["fabric_normal"] = weave["fabric_normal"]
    build.textures["fabric_orm"] = weave["fabric_orm"]
    materials["garment_top"] = fabric_material(
        "#3A4049", name="garment_top", weave="knit",
        textures={"albedo": "cloth_weave_tex"})
    materials["garment_collar"] = fabric_material(
        "#3A4049", name="garment_collar", weave="knit",
        textures={"albedo": "cloth_weave_tex"})
    stages["cloth_weave"] = {"weave": "knit", "texture_bytes":
                             len(weave["fabric_albedo"])}

    from .render import LightRig
    light = LightRig(preset="studio_dark", hdri_exposure_ev=0.0,
                     key_intensity=3.20, fill_intensity=0.95,
                     rim_intensity=1.25, shadow_softness=0.80)
    stages["light"] = dataclasses.asdict(light)
    stages["deferred"] = {
        "neon_medium_topology_flip":
            "CC0 base already primary in Python tier; identity fit is "
            "Blender/Rust pipeline work, too large/risky to gate here"}
    build.materials = materials
    receipt = dict(receipt)
    receipt["round3_stages"] = stages
    receipt["licence"] = LICENCE_RECEIPT
    return build, materials, light, receipt


def _resize(rgba: bytes, w: int, h: int, tw: int, th: int) -> bytes:
    out = bytearray(tw * th * 4)
    for y in range(th):
        sy = y * h // th
        for x in range(tw):
            si = (sy * w + x * w // tw) * 4
            di = (y * tw + x) * 4
            out[di:di + 4] = rgba[si:si + 4]
    return bytes(out)


def side_by_side3(left: Path, cand: Path, right: Path, out: Path,
                  *, width: int = 360, height: int = 450) -> Path:
    panels = []
    for path in (left, cand, right):
        w, h, rgba = decode_png_rgba(path.read_bytes())
        panels.append(_resize(rgba, w, h, width, height))
    out_rgba = bytearray(width * 3 * height * 4)
    for pi, panel in enumerate(panels):
        for y in range(height):
            src = y * width * 4
            dst = (y * width * 3 + pi * width) * 4
            out_rgba[dst:dst + width * 4] = panel[src:src + width * 4]
    out.write_bytes(encode_png_rgba(width * 3, height, bytes(out_rgba)))
    return out


def render_round3(out_dir: Path, *, width: int = 720,
                  height: int = 900) -> dict[str, Any]:
    """Render at the round-2 setting (720x900, supersample 2)."""
    from .human_hqi import score_human_build
    from .render import make_portrait_camera, render_parts_to_rgba

    out_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    build, materials, light, receipt = build_round3(176)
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
    rgba = quarter_res_ssss_dark_aware(rgba, width, height, fg)
    rgba = terminator_post(rgba, width, height, fg)
    render_s = time.perf_counter() - t2
    cand = out_dir / "round3-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand.write_bytes(png)

    round2_dir = out_dir.parent / "gemini-round-2"
    v176 = round2_dir / "v176-hqi19.63.png"
    reference = out_dir / "reference-tier1-v2.png"
    sbs = out_dir / "round3-side-by-side.png"
    if v176.exists() and reference.exists():
        side_by_side3(v176, cand, reference, sbs)
        sbs_label = "v176 | round3 | reference"
    elif reference.exists():
        side_by_side3(out_dir / "current-round2.png", cand, reference, sbs)
        sbs_label = "round2 | round3 | reference"
    else:
        sbs_label = "not built: reference missing"

    score = score_human_build(
        build, render_stats={"samples_per_pixel": 4,
                             "render_width": width})
    hqi = round(float(score.get("hqi", score.get("score", 0.0))), 4)
    wall = build_s + render_s
    result = {
        "candidate": {"path": str(cand),
                      "sha256": hashlib.sha256(png).hexdigest(),
                      "hqi": hqi, "verdict": score.get("verdict", "REJECT"),
                      "dimensions": score.get("dimensions", {}),
                      "build_s": round(build_s, 3),
                      "render_s": round(render_s, 3),
                      "wall_s": round(wall, 3),
                      "parts": len(build.parts),
                      "triangles": sum(len(p.mesh.triangles)
                                       for p in build.parts),
                      "render_stats": stats},
        "before": {"round2_hqi": 17.8927, "round2_wall_s": 11.43,
                   "round2_triangles": 68300,
                   "neon_locked_hqi": 17.896, "v176_hqi": 19.6254},
        "gate": {"hqi_beats_round2": hqi > 17.8927,
                 "hqi_beats_neon_locked": hqi > 17.896,
                 "hqi_beats_v176": hqi > 19.6254,
                 "wall_under_round2": wall < 11.43,
                 "note": "proxy gate only; Gurvir eyes final"},
        "stages": receipt["round3_stages"],
        "side_by_side": str(sbs), "side_by_side_label": sbs_label,
        "licence": LICENCE_RECEIPT,
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
    }
    (out_dir / "round3-receipt.json").write_text(
        json.dumps(result, indent=1, default=str))
    return result
