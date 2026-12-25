"""Neon/Carbon converged human cycles, lawful clean-room.

AI Studio prompts: Neon 1slq4FHDZ_C2QHEPHExX9-AnNUn9eNro5,
Carbon 1hLtPQdwR_9yzvo-F-8e9teOXu4qdjVR3. Converged plan implemented
locally; no restricted assets/code, no training on restricted outputs.

Core: SoA array('f') buffers, scalp-masked guide/clump hair with
collision + stratified LOD, dual-shell eyes, 3D strand brows, collar
tube, contact AO. Render integration appends/replaces parts on the
v176 CC0-base build and scores HQI/timing honestly (proxy, REJECT
until Gurvir's eyes pass it).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .materials import PBRMaterial, encode_png_rgba
from .mesh import Mesh, MeshPart, compute_vertex_normals

Vec = tuple[float, float, float]

# Head frame matches v176 build bounds (metres, z up, -y forward).
HEAD_CENTER: Vec = (0.0, -0.045, 1.630)
HEAD_RADII: Vec = (0.082, 0.098, 0.108)
EYE_Y, EYE_Z, EYE_X = -0.127, 1.6225, 0.0295
BROW_Z = 1.638


# ---------------------------------------------------------------- SoA core
@dataclass
class SoABuffers:
    """Structure-of-arrays vertex buffers (array('f')), cache-friendly
    and directly uploadable as data textures / GPU buffers later."""
    positions: array = field(default_factory=lambda: array("f"))
    normals: array = field(default_factory=lambda: array("f"))
    colors: array = field(default_factory=lambda: array("f"))
    ao: array = field(default_factory=lambda: array("f"))

    @property
    def count(self) -> int:
        return len(self.positions) // 3

    def append(self, pos: Vec, normal: Vec = (0, 0, 1),
               color: Vec = (1, 1, 1), ao: float = 1.0) -> int:
        self.positions.extend(pos)
        self.normals.extend(normal)
        self.colors.extend(color)
        self.ao.append(ao)
        return self.count - 1

    def pos(self, i: int) -> Vec:
        p = self.positions
        return (p[3 * i], p[3 * i + 1], p[3 * i + 2])

    def set_pos(self, i: int, v: Vec) -> None:
        self.positions[3 * i:3 * i + 3] = array("f", v)

    def summary(self) -> dict[str, Any]:
        return {"vertices": self.count,
                "bytes": sum(len(a) * a.itemsize for a in
                             (self.positions, self.normals,
                              self.colors, self.ao)),
                "layout": "SoA array('f') pos/normal/color/ao"}


def _hash01(i: int, salt: int = 0) -> float:
    h = (i * 2654435761 + salt * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    return (h ^ (h >> 15)) / 4294967295.0


# ------------------------------------------------------- scalp guide hair
def scalp_mask(direction: Vec) -> float:
    """1 inside scalp region, 0 face/neck. Hairline: front (-y) roots
    only above brow line; sides taper to sideburn; back full."""
    x, y, z = direction  # unit-ish direction from head centre
    front = -y
    hairline_z = -0.25 + 0.95 * max(0.0, front) ** 1.5 \
        - 0.10 * max(0.0, abs(x) - 0.55)
    if z < hairline_z:
        return 0.0
    # temple recession
    if front > 0.35 and abs(x) > 0.45 and z < 0.62:
        return 0.0
    return 1.0


@dataclass
class GuideHair:
    """Guide strands on scalp mask; clump children follow guides with
    per-child offset/curl; collision pushes knots out of head ellipsoid
    and above shoulder plane; stratified LOD keeps every clump present
    at reduced density instead of deleting whole locks."""
    guides: int = 240
    children_per_guide: int = 50      # 12,000 strands default
    knots: int = 12
    buffers: SoABuffers = field(default_factory=SoABuffers)
    guide_of: array = field(default_factory=lambda: array("i"))
    strand_roots: list[Vec] = field(default_factory=list)
    collisions_resolved: int = 0

    @property
    def strands(self) -> int:
        return self.guides * self.children_per_guide

    def build(self) -> "GuideHair":
        golden = math.pi * (3 - math.sqrt(5))
        roots: list[Vec] = []
        i = 0
        while len(roots) < self.guides and i < self.guides * 60:
            t = ((i * 0.61803398875) % 1.0)
            y = 1 - 2 * min(t, 0.999)
            r = math.sqrt(max(0.0, 1 - y * y))
            th = golden * i
            d = (r * math.cos(th), r * math.sin(th), y)
            i += 1
            if scalp_mask(d) <= 0:
                continue
            root = tuple(HEAD_CENTER[a] + d[a] * HEAD_RADII[a] * 1.01
                         for a in range(3))
            roots.append(root)  # type: ignore[arg-type]
        self.strand_roots = roots
        hx, hy, hz = HEAD_CENTER
        erx = HEAD_RADII[0] + 0.004
        ery = HEAD_RADII[1] + 0.004
        erz = HEAD_RADII[2] + 0.004
        n_knots = self.knots
        fs = [k / (n_knots - 1) for k in range(n_knots)]
        pos_list: list[float] = []
        col_list: list[float] = []
        guide_list: list[int] = []
        pos_ext = pos_list.extend
        col_ext = col_list.extend
        guide_app = guide_list.append
        sqrt = math.sqrt
        collisions = self.collisions_resolved
        n_children = self.children_per_guide

        for g, root in enumerate(roots):
            flow = self._guide_flow(root, g)
            base_g = g * 131
            for c in range(n_children):
                seed_idx = base_g + c
                h1 = _hash01(seed_idx, 1)
                h2 = _hash01(seed_idx, 2)
                h3 = _hash01(seed_idx, 3)
                ox = (h1 - 0.5) * 0.010
                oy = (h2 - 0.5) * 0.010
                oz = (h3 - 0.5) * 0.006
                clump_pull = 0.55 + 0.4 * h2
                shade = 0.75 + 0.45 * h3
                cr, cg, cb = 0.20 * shade, 0.14 * shade, 0.10 * shade
                for k in range(n_knots):
                    gp = flow[k]
                    spread = 1.0 - fs[k] * clump_pull
                    px = gp[0] + ox * spread
                    py = gp[1] + oy * spread
                    pz = gp[2] + oz * spread
                    rx = (px - hx) / erx
                    ry = (py - hy) / ery
                    rz = (pz - hz) / erz
                    d2 = rx * rx + ry * ry + rz * rz
                    if d2 < 1.0 and pz > 1.50:
                        scale = 1.0 / max(sqrt(d2), 1e-6)
                        px = hx + rx * scale * erx
                        py = hy + ry * scale * ery
                        pz = hz + rz * scale * erz
                        collisions += 1
                    if pz < 1.455 and abs(px) > 0.09:
                        pz = 1.455
                        collisions += 1
                    pos_ext((px, py, pz))
                    col_ext((cr, cg, cb))
                    guide_app(g)

        total_verts = len(guide_list)
        self.collisions_resolved = collisions
        self.buffers.positions.extend(pos_list)
        self.buffers.normals.extend((0.0, 0.0, 1.0) * total_verts)
        self.buffers.colors.extend(col_list)
        self.buffers.ao.extend([1.0] * total_verts)
        self.guide_of.extend(guide_list)
        return self

    def _guide_flow(self, root: Vec, g: int) -> list[Vec]:
        # Swept-back flow: outward, back (+y), gravity fall, side taper.
        out = tuple((root[a] - HEAD_CENTER[a]) / HEAD_RADII[a]
                    for a in range(3))
        length = 0.055 + 0.045 * _hash01(g, 7)
        if root[2] < 1.62:            # sides/back shorter
            length *= 0.62
        if abs(root[0]) > 0.058:      # side taper, no sheet
            length *= 0.45
        pts = []
        sway = (_hash01(g, 9) - 0.5) * 0.02
        for k in range(self.knots):
            f = k / (self.knots - 1)
            pts.append((
                root[0] + out[0] * 0.018 * f + sway * f * f,
                root[1] + out[1] * 0.012 * f + 0.020 * f * f,
                root[2] + out[2] * 0.010 * f - length * f * f))
        return pts

    def _collide(self, p: Vec) -> Vec:
        # Push out of head ellipsoid (expanded 4 mm) + shoulder plane.
        rel = [(p[a] - HEAD_CENTER[a]) / (HEAD_RADII[a] + 0.004)
               for a in range(3)]
        d2 = sum(v * v for v in rel)
        if d2 < 1.0 and p[2] > 1.50:
            scale = 1.0 / max(math.sqrt(d2), 1e-6)
            p = tuple(HEAD_CENTER[a] + rel[a] * scale
                      * (HEAD_RADII[a] + 0.004) for a in range(3))
            self.collisions_resolved += 1
        if p[2] < 1.455 and abs(p[0]) > 0.09:   # shoulders
            p = (p[0], p[1], 1.455)
            self.collisions_resolved += 1
        return p  # type: ignore[return-value]

    def lod_strands(self, distance_m: float) -> list[int]:
        """Stratified LOD: deterministic per-strand hash within each
        guide, so every clump survives at keep fraction."""
        keep = (1.0 if distance_m < 1.5 else 0.5 if distance_m < 3
                else 0.25 if distance_m < 6 else 0.1)
        out = []
        for g in range(len(self.strand_roots)):
            for c in range(self.children_per_guide):
                if _hash01(g * 131 + c, 21) < keep:
                    out.append(g * self.children_per_guide + c)
        return out

    def summary(self) -> dict[str, Any]:
        return {"guides": len(self.strand_roots),
                "children_per_guide": self.children_per_guide,
                "strands": self.strands, "knots": self.knots,
                "collisions_resolved": self.collisions_resolved,
                "buffers": self.buffers.summary(),
                "lod_4m_strands": len(self.lod_strands(4.0))}


# ------------------------------------------------- eyes / brows / collar
def _ellipsoid_part(name: str, category: str, material: str,
                    center: Vec, radii: Vec, seg: int = 28,
                    rings: int = 18, ao_fn=None) -> MeshPart:
    mesh = Mesh(kind="ellipsoid")
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for i in range(seg):
            th = 2 * math.pi * i / seg
            d = (math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th),
                 math.cos(phi))
            mesh.vertices.append(tuple(center[a] + d[a] * radii[a]
                                       for a in range(3)))  # type: ignore[arg-type]
    for r in range(rings):
        for i in range(seg):
            a = r * seg + i
            b = r * seg + (i + 1) % seg
            c = (r + 1) * seg + i
            d = (r + 1) * seg + (i + 1) % seg
            mesh.triangles += [(a, c, b), (b, c, d)]
    part = MeshPart(name=name, category=category, material=material,
                    mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    if ao_fn:
        part.ao = [ao_fn(v) for v in mesh.vertices]
    return part


def dual_shell_eyes() -> list[MeshPart]:
    """Sclera shell + proud corneal cap shell + iris/pupil discs set
    behind cornea (refraction offset), contact AO at lid line."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        cx = sx * EYE_X
        def lid_ao(v, _z=EYE_Z):
            return max(0.55, 1 - 0.45 * max(0.0, (v[2] - _z)) / 0.012)
        parts.append(_ellipsoid_part(
            f"conv_sclera_{side}", "eye", "eye_sclera",
            (cx, EYE_Y + 0.004, EYE_Z), (0.0125, 0.0125, 0.0115),
            ao_fn=lid_ao))
        # cornea: smaller-radius cap pushed forward (-y)
        parts.append(_ellipsoid_part(
            f"conv_cornea_{side}", "eye", "eye_cornea",
            (cx, EYE_Y - 0.0065, EYE_Z), (0.0085, 0.0075, 0.0085)))
        parts.append(_ellipsoid_part(
            f"conv_iris_{side}", "eye", "eye_iris",
            (cx, EYE_Y - 0.0105, EYE_Z), (0.0062, 0.0022, 0.0062)))
        parts.append(_ellipsoid_part(
            f"conv_pupil_{side}", "eye", "eye_pupil",
            (cx, EYE_Y - 0.0122, EYE_Z), (0.0028, 0.0012, 0.0028)))
    return parts


def strand_brows(per_brow: int = 260) -> list[MeshPart]:
    """3D brow strands: tapered 3-segment ribbons following brow arch,
    root darker, tips swept outward; replaces painted brow read."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="brow_strands")
        for i in range(per_brow):
            t = _hash01(i, 31 if sx > 0 else 37)
            x = sx * (0.011 + 0.043 * t)
            arch = math.sin(math.pi * min(1.0, t * 1.08))
            z = BROW_Z + 0.0045 * arch - 0.002 * t
            y = -0.150 + 0.010 * t + 0.004 * (1 - arch)
            length = 0.007 + 0.005 * math.sin(math.pi * t)
            direction = (sx * (0.55 + 0.3 * t), 0.18, 0.30 - 0.45 * t)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            width = 0.00045
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = x + direction[0] * length * f
                cy = y + direction[1] * length * f
                cz = z + direction[2] * length * f - 0.0015 * f * f
                w = width * (1 - 0.7 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"conv_brow_strands_{side}", category="hair",
                        material="brow_strand", mesh=mesh)
        part.normals = compute_vertex_normals(mesh)
        part.ao = [0.82] * len(mesh.vertices)
        parts.append(part)
    return parts


def collar_tube() -> MeshPart:
    """Crew collar as smooth tube ring around neck with ribbing AO;
    sits over garment scoop, contact shadow underneath."""
    mesh = Mesh(kind="collar_tube")
    seg, tube_seg = 64, 10
    center_y, center_z = -0.014, 1.460
    for i in range(seg):
        th = 2 * math.pi * i / seg
        # ellipse ring, front (-y) scooped lower
        rx, ry = 0.060, 0.050
        cx, cy = rx * math.cos(th), center_y + ry * math.sin(th)
        front = max(0.0, -math.sin(th))
        cz = center_z - 0.004 * front ** 1.5
        for j in range(tube_seg):
            ph = 2 * math.pi * j / tube_seg
            rib = 1 + 0.06 * math.sin(th * 48)
            mesh.vertices.append((
                cx + 0.0060 * rib * math.cos(ph) * math.cos(th),
                cy + 0.0060 * rib * math.cos(ph) * math.sin(th),
                cz + 0.0055 * math.sin(ph)))
    for i in range(seg):
        for j in range(tube_seg):
            a = i * tube_seg + j
            b = ((i + 1) % seg) * tube_seg + j
            c = i * tube_seg + (j + 1) % tube_seg
            d = ((i + 1) % seg) * tube_seg + (j + 1) % tube_seg
            mesh.triangles += [(a, b, c), (b, d, c)]
    part = MeshPart(name="conv_collar_tube", category="garment",
                    material="garment_top", mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    part.ao = [max(0.45, 0.75 + 0.25 * (v[2] - 1.445) / 0.04)
               for v in mesh.vertices]
    return part


def contact_ao(parts: Sequence[MeshPart]) -> dict[str, Any]:
    """Bake contact AO on body/garment verts near collar ring, eye
    sockets and brow line (analytic occluders, cheap, deterministic)."""
    touched = 0
    occluders = [(0.0, -0.018, 1.468, 0.075, 0.35),      # collar/neck
                 (EYE_X, EYE_Y, EYE_Z, 0.020, 0.30),       # sockets
                 (-EYE_X, EYE_Y, EYE_Z, 0.020, 0.30),
                 (0.0, -0.148, BROW_Z, 0.055, 0.18)]       # brow line
    for part in parts:
        if part.category not in ("body", "garment"):
            continue
        ao = list(part.ao) if part.ao else [1.0] * len(part.mesh.vertices)
        for i, v in enumerate(part.mesh.vertices):
            factor = 1.0
            for ox, oy, oz, radius, strength in occluders:
                d = math.dist(v, (ox, oy, oz))
                if d < radius:
                    factor *= 1 - strength * (1 - d / radius) ** 2
            if factor < 0.999:
                ao[i] = min(ao[i], factor)
                touched += 1
        part.ao = ao
    return {"occluders": len(occluders), "vertices_darkened": touched}


def hair_ribbon_part(hair: GuideHair, lod_m: float = 1.0) -> MeshPart:
    """Convert SoA guide hair to ribbon mesh part for CPU renderer."""
    mesh = Mesh(kind="guide_hair_ribbons")
    buf = hair.buffers
    for s in hair.lod_strands(lod_m):
        base = len(mesh.vertices)
        for k in range(hair.knots):
            p = buf.pos(s * hair.knots + k)
            w = 0.00055 * (1 - 0.65 * k / (hair.knots - 1))
            mesh.vertices += [(p[0] - w, p[1], p[2]), (p[0] + w, p[1], p[2])]
        for k in range(hair.knots - 1):
            a = base + 2 * k
            mesh.triangles += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
    part = MeshPart(name="conv_guide_hair", category="hair",
                    material="hair", mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    part.ao = [0.9] * len(mesh.vertices)
    return part


# ------------------------------------------------------------------ render
def render_converged(out_dir: Path, *, width: int = 360,
                     height: int = 450) -> dict[str, Any]:
    """v176 incumbent vs converged candidate, same camera/settings."""
    from .human_cycles import build_cycle, render_cycle, side_by_side
    from .human_hqi import score_human_build
    from .render import make_portrait_camera, render_parts_to_rgba
    import copy
    import dataclasses

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    incumbent_path = out_dir / "converged-incumbent-v176.png"
    inc = render_cycle(176, incumbent_path, lod="preview",
                       width=width, height=height)
    inc_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    build, materials, light, receipt, timings = build_cycle(
        176, lod="preview")
    build = copy.copy(build)
    drop = ("eye_sclera", "eye_cornea", "eye_iris", "eye_pupil",
            "hair_strands_dense", "hair_strands_light_dense",
            "hair_strands_crown")
    build.parts = [p for p in build.parts
                   if not any(p.name.startswith(d) for d in drop)]
    hair = GuideHair().build()
    build.parts += dual_shell_eyes() + strand_brows() + [collar_tube(),
                                                         hair_ribbon_part(hair, lod_m=3.0)]
    ao_receipt = contact_ao(build.parts)
    half_v = 0.23
    tan_half = (18.0 * height / width) / 85.0
    dist = half_v / tan_half
    cam = make_portrait_camera((0.0, -0.03, 1.610), 0.124, focal_mm=85.0,
                               width=width, height=height)
    cam = dataclasses.replace(cam, position=(0.0, -0.03 - dist, 1.565),
                              target=(0.0, -0.03, 1.550))
    rgba, fg, stats = render_parts_to_rgba(
        build.parts, materials, cam, lights=light, shadows=False,
        textures=build.textures, supersample=1)
    cand_path = out_dir / "converged-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand_path.write_bytes(png)
    cand_s = time.perf_counter() - t1
    sbs = out_dir / "converged-side-by-side.png"
    side_by_side(incumbent_path, cand_path, sbs,
                 width=width, height=height)
    score = score_human_build(build)
    result = {
        "incumbent": {"path": str(incumbent_path), "hqi": inc["hqi"],
                      "verdict": inc["verdict"], "wall_s": round(inc_s, 3),
                      "triangles": inc["triangles"]},
        "candidate": {"path": str(cand_path),
                      "sha256": hashlib.sha256(png).hexdigest(),
                      "hqi": round(float(score.get(
                          "hqi", score.get("score", 0.0))), 4),
                      "verdict": score.get("verdict", "REJECT"),
                      "wall_s": round(cand_s, 3),
                      "parts": len(build.parts),
                      "triangles": sum(len(p.mesh.triangles)
                                       for p in build.parts)},
        "side_by_side": str(sbs),
        "hair": hair.summary(), "contact_ao": ao_receipt,
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
        "licence": "clean-room; separable SSS + Soft Porcelain rejected "
                   "until proven (P1)"}
    (out_dir / "converged-receipt.json").write_text(
        json.dumps(result, indent=1))
    return result


def bench() -> dict[str, Any]:
    t0 = time.perf_counter()
    hair = GuideHair().build()
    hair_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    lod = hair.lod_strands(4.0)
    lod_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    parts = dual_shell_eyes() + strand_brows() + [collar_tube()]
    parts_s = time.perf_counter() - t0
    return {"guide_hair_build_s": round(hair_s, 4),
            "lod_4m_s": round(lod_s, 5), "lod_4m_strands": len(lod),
            "eye_brow_collar_build_s": round(parts_s, 4),
            "hair": hair.summary()}


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(bench(), indent=2))
