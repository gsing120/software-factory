"""Geometry v9: third-pic CC0 model made ours, our techniques on top.

Gurvir Dec 20, 2026: "Why cant we have the third pic model and make
it ours and add our techniques on top of it" and "Its ok, if it dont
impact the timing in our app".

Base: MakeHuman hm08 base mesh + caucasian-male-young macro target,
CC0 1.0 data only (TIER1-PROOF.md), SHA receipts. Program code
AGPL/GPL never shipped or copied; Blender/Cycles never in app path.
Ours on top: Tier-0 stdlib renderer/materials, CC0 skin atlas with
provenance, generated skin maps, neural skin deform, Anchor-MoE
hierarchical detail receipt, big-particle macro smoothing, strand
groom with coherence metric, HQI/blind receipts, DNA macro blending.
Timing gate: LOD preview vs final, cached atlas, measured load /
DNA / deform / preview / final / memory. No human-like claim;
Gurvir's eyes, reference is the decent bar.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import math
import resource
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .human_ab import ab_pre_gate, make_blind_manifest
from .human_groom import groom_metrics
from .human_hqi import score_human_build
from .human_v8 import ANCHOR_MOE_RECEIPT, GURVIR_JUDGMENT
from .materials import (PBRMaterial, decode_png_rgba, encode_png_rgba,
                        eye_cornea_material,
                        eye_iris_material, eye_sclera_material,
                        fabric_material, hair_material, skin_material)
from .mesh import Mesh, MeshPart, compute_vertex_normals, sphere_mesh
from .neural_skin import deform_face_vertices, generate_skin_maps
from .render import LightRig, make_portrait_camera, render_parts_to_png

TIER1 = Path.home() / "workspace/proactivity/tier1-human"
ASSETS = {
    "base.obj": "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    "human.obj": "9300e0c3970df024fcf347acb498b7a34778d17aacf473b2bd84002275a0641d",
    "caucasian-male-young.target.gz":
        "ffe69537e53148edff2776204ba48cf3bf1f3cbc72966592c8a562ab80b07333",
    "universal-male-young-averagemuscle-averageweight.target.gz":
        "e814651195c53971503d9823d6841216718a561951ef064f81d132297f4fa494",
    "assets_cc0/skin_albedo_v2.png":
        "62e9976cf932b395cc79b43ec40f89875d0d37caa17b3df29d1f64cfdaa38027",
    "assets_cc0/skin_pore_normal.png":
        "5b7e90353022b38cd8f59606f39ca4a5c2af51de3589240ad8592748b58bf102",
    "assets_cc0/mpfb_sss.png":
        "d433f15c7240c5b0c91c6fafa482d9c380504efd6ad4d1504b4d7da32d1eec42",
}
LICENCE = {
    "assets": "CC0 1.0 (MakeHuman/MPFB2 bundled data, per TIER1-PROOF.md)",
    "program_code": "AGPL/GPL, never shipped or copied",
    "blender_cycles": "reference only, not in app path",
    "ours": "renderer, materials, groom, garment, neural, receipts MIT",
}
_cache: dict[str, Any] = {}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assets(root: Path = TIER1) -> dict[str, Any]:
    out = {}
    for rel, want in ASSETS.items():
        got = sha256_file(root / rel)
        out[rel] = {"sha256": got, "match": got == want}
    return out


def _parse_obj(path: Path):
    verts, uvs, faces, group = [], [], [], None
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append(tuple(map(float, p[1:4])))
        elif p[0] == "vt":
            uvs.append((float(p[1]), float(p[2])))
        elif p[0] == "g":
            group = p[1]
        elif p[0] == "f":
            faces.append((group, p[1:]))
    return verts, uvs, faces


def load_model(root: Path = TIER1):
    """Cached load: base verts (dm), macro deltas, uvs, grouped faces."""
    key = str(root)
    if key in _cache:
        return _cache[key], True
    verts, uvs, faces = _parse_obj(root / "base.obj")
    deltas = {}
    for name in ("caucasian-male-young.target.gz",
                 "universal-male-young-averagemuscle-averageweight.target.gz"):
        d = [(0.0, 0.0, 0.0)] * len(verts)
        d = list(d)
        with gzip.open(root / name, "rt") as fh:
            for line in fh:
                p = line.split()
                if len(p) == 4:
                    d[int(p[0])] = tuple(map(float, p[1:4]))
        deltas[name] = d
    model = {"verts": verts, "uvs": uvs, "faces": faces, "deltas": deltas}
    _cache[key] = model
    return model, False


def dna_vertices(model, *, caucasian: float = 1.0,
                 universal: float = 0.0):
    """DNA macro blending in metres, our coords (x, -z_front, y_up+0.80)."""
    d1 = model["deltas"]["caucasian-male-young.target.gz"]
    d2 = model["deltas"][
        "universal-male-young-averagemuscle-averageweight.target.gz"]
    out = []
    for i, (x, y, z) in enumerate(model["verts"]):
        a, b = d1[i], d2[i]
        out.append(((x + caucasian * a[0] + universal * b[0]) * 0.1,
                    -(z + caucasian * a[2] + universal * b[2]) * 0.1,
                    (y + caucasian * a[1] + universal * b[1]) * 0.1 + 0.80))
    return out


def _triangulate(faces, verts, uvs, keep, crop):
    tris, tri_uv = [], []
    for group, fc in faces:
        if group not in keep:
            continue
        idx = [int(t.split("/")[0]) - 1 for t in fc]
        uv_idx = [int(t.split("/")[1]) - 1 if "/" in t and
                  t.split("/")[1] else -1 for t in fc]
        c = tuple(sum(verts[i][a] for i in idx) / len(idx)
                  for a in range(3))
        if not crop(c):
            continue
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
            tri_uv.append((uv_idx[0], uv_idx[k], uv_idx[k + 1]))
    return tris, tri_uv


def _compact(verts, uvs, tris, tri_uv):
    remap, nv, nuv, nt = {}, [], [], []
    for tri, tuv in zip(tris, tri_uv):
        row = []
        for vi, ti in zip(tri, tuv):
            key = (vi, ti)
            if key not in remap:
                remap[key] = len(nv)
                nv.append(verts[vi])
                nuv.append(uvs[ti] if 0 <= ti < len(uvs) else (0.0, 0.0))
            row.append(remap[key])
        nt.append(tuple(row))
    return nv, nuv, nt


def subdivide(verts, uvs, tris):
    """One midpoint level, originals Laplacian-relaxed (macro smooth)."""
    neigh: dict[int, set[int]] = {}
    for a, b, c in tris:
        for i, j in ((a, b), (b, c), (c, a)):
            neigh.setdefault(i, set()).add(j)
            neigh.setdefault(j, set()).add(i)
    nv = []
    for i, v in enumerate(verts):
        ns = neigh.get(i, ())
        if ns:
            avg = tuple(sum(verts[j][a] for j in ns) / len(ns)
                        for a in range(3))
            nv.append(tuple(v[a] * 0.75 + avg[a] * 0.25
                            for a in range(3)))
        else:
            nv.append(v)
    nuv = list(uvs)
    mid: dict[tuple[int, int], int] = {}

    def midpoint(i, j):
        key = (min(i, j), max(i, j))
        if key not in mid:
            mid[key] = len(nv)
            nv.append(tuple((verts[i][a] + verts[j][a]) / 2
                            for a in range(3)))
            nuv.append(((uvs[i][0] + uvs[j][0]) / 2,
                        (uvs[i][1] + uvs[j][1]) / 2))
        return mid[key]

    nt = []
    for a, b, c in tris:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        nt += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return nv, nuv, nt


def _hash01(*parts: float) -> float:
    h = 2166136261
    for p in parts:
        h = ((h ^ (int(p * 100000) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h / 4294967295.0


def _tube_part(name, category, material, strands, radius):
    verts, tris = [], []
    for pts in strands:
        base = len(verts)
        for pi, p in enumerate(pts):
            r = radius * (1.0 - 0.55 * pi / max(1, len(pts) - 1))
            verts += [(p[0] - r, p[1], p[2]), (p[0] + r, p[1], p[2]),
                      (p[0], p[1] - r, p[2]), (p[0], p[1] + r, p[2])]
        for pi in range(len(pts) - 1):
            a, b = base + pi * 4, base + (pi + 1) * 4
            for k in range(4):
                k2 = (k + 1) % 4
                tris += [(a + k, b + k, b + k2), (a + k, b + k2, a + k2)]
    mesh = Mesh(vertices=verts, triangles=tris)
    return MeshPart(name=name, category=category, material=material,
                    mesh=mesh, normals=compute_vertex_normals(mesh))


def scalp_density(x, y, z):
    ax = abs(x)
    if z < 1.545:
        return 0.0
    if 0.068 < ax and -0.065 < y < -0.020 and 1.575 < z < 1.645:
        return 0.0  # ear exclusion
    if y >= -0.020:  # back / nape
        line = 1.552 + 0.025 * min(1.0, ax / 0.066) ** 1.6
        return max(0.0, min(1.0, (z - line) / 0.012))
    if ax > 0.052 and 1.600 < z < 1.665:  # sideburn / temple
        return 1.0 if y > -0.105 else 0.0
    line = (1.678 + 0.006 * (ax / 0.044) ** 2 if ax < 0.044
            else 1.684 - 0.040 * min(1.0, (ax - 0.044) / 0.024) ** 1.35)
    return max(0.0, min(1.0, (z - line) / 0.010))


def groom_parts(body_verts, body_normals, *, hair_strands=2600, brow_strands=520, lash_strands=110):
    strands = []
    cands = [(v, n) for v, n in zip(body_verts, body_normals)
             if scalp_density(*v) > 0.3 and n[2] > -0.4]
    cands.sort(key=lambda vn: _hash01(vn[0][0], vn[0][1], vn[0][2]))
    reps = max(1, math.ceil(hair_strands / max(1, len(cands))))
    pool = [(tuple(v[a] + (r - reps / 2) * 0.0016 * (1 if a == 0 else 0.4)
                    for a in range(3)), n)
            for r in range(reps) for v, n in cands]
    pool.sort(key=lambda vn: _hash01(vn[0][0] * 3, vn[0][1], vn[0][2] * 5))
    for v, n in pool[:hair_strands]:
        # Side-part sweep: back and across, droop at sides.
        side = 1.0 if v[0] > -0.02 else -1.0
        d = (0.35 * side, 0.72, -0.05 - 0.75 * abs(v[0]) / 0.09)
        dl = math.sqrt(sum(c * c for c in d))
        d = tuple(c / dl for c in d)
        length = 0.028 + 0.020 * _hash01(v[0] * 7, v[2] * 7)
        pts = []
        for k in range(4):
            t = k / 3
            pts.append(tuple(v[a] + n[a] * 0.0015 + d[a] * length * t
                             - (0.016 * t * t if a == 2 else 0.0)
                             for a in range(3)))
        strands.append(pts)
    parts = [_tube_part("hair_strands", "hair", "hair", strands, 0.00068)]
    # Brows + lashes as strand tubes on the brow ridge / lid line.
    for sgn, side in ((1, "l"), (-1, "r")):
        brows = []
        for i in range(brow_strands):
            u = _hash01(i, sgn * 3)
            x = sgn * (0.012 + 0.043 * u)
            z = 1.641 + 0.006 * math.sin(u * math.pi) - 0.003 * u
            y = -0.159 + 0.016 * u + 0.0015 * _hash01(i, 9)
            brows.append([(x, y, z),
                          (x + sgn * 0.009, y + 0.002, z + 0.0015),
                          (x + sgn * 0.016, y + 0.004, z - 0.001)])
        parts.append(_tube_part(f"eyebrow_{side}", "hair", "hair",
                                brows, 0.00045))
        lashes = []
        for i in range(lash_strands):
            u = i / max(1, lash_strands - 1)
            x = sgn * (0.017 + 0.025 * u)
            z = 1.628 + 0.004 * math.sin(u * math.pi)
            lashes.append([(x, -0.148, z),
                           (x + sgn * 0.001, -0.153, z + 0.003)])
        parts.append(_tube_part(f"eyelash_{side}", "hair", "hair",
                                lashes, 0.00016))
    return parts, len(strands)


def eye_parts():
    parts = []
    for sgn, side in ((1, "l"), (-1, "r")):
        c = (sgn * 0.0293, -0.127, 1.622)
        for name, mat, r, off in (
                ("eye_sclera", "eye_sclera", 0.0125, (0, 0, 0)),
                ("eye_iris", "eye_iris", 0.0060, (0, -0.0095, 0)),
                ("eye_pupil", "eye_pupil", 0.0028, (0, -0.0125, 0)),
                ("eye_cornea", "eye_cornea", 0.0132, (0, -0.001, 0))):
            m = sphere_mesh(r, segments=24)
            m.vertices = [(x + c[0] + off[0], y + c[1] + off[1],
                           z + c[2] + off[2]) for x, y, z in m.vertices]
            parts.append(MeshPart(
                name=f"{name}_{side}", category="eye", material=mat,
                mesh=m, normals=compute_vertex_normals(m)))
    return parts


def build_v9(*, lod: str = "final", caucasian: float = 1.0,
             universal: float = 0.0, root: Path = TIER1):
    """Returns (build_namespace, materials, light, receipt, timings)."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    model, cached = load_model(root)
    timings["load_s"] = time.perf_counter() - t0
    timings["load_cached"] = cached
    t0 = time.perf_counter()
    verts = dna_vertices(model, caucasian=caucasian, universal=universal)
    timings["dna_s"] = time.perf_counter() - t0
    final = lod == "final"
    crop = lambda c: c[2] >= 1.27 and abs(c[0]) <= 0.34
    tris, tri_uv = _triangulate(model["faces"], verts, model["uvs"],
                                {"body"}, crop)
    bv, buv, bt = _compact(verts, model["uvs"], tris, tri_uv)
    # Neural skin micro-deform on face verts (small amplitude).
    t0 = time.perf_counter()
    tags = ["cheek" if v[2] > 1.55 else "jaw" for v in bv]
    local = [(v[0], v[1], v[2] - 1.622) for v in bv]
    deformed = deform_face_vertices(
        local, tags, {"blink": 0.05, "smile": 0.20, "lip_press": 0.10})
    bv = [(p[0], p[1], p[2] + 1.622) for p in deformed["vertices"]]
    timings["neural_deform_s"] = time.perf_counter() - t0
    if final:
        bv, buv, bt = subdivide(bv, buv, bt)
    body_mesh = Mesh(vertices=bv, triangles=bt)
    body_normals = compute_vertex_normals(body_mesh)
    # Baked AO: cavities by position (nostril/mouth/ear/socket bands).
    ao = []
    for x, y, z in bv:
        a = 1.0
        if abs(x) < 0.02 and y < -0.13 and 1.575 < z < 1.60:
            a = 0.55
        elif abs(abs(x) - 0.075) < 0.012 and 1.59 < z < 1.65:
            a = 0.72
        elif abs(x) < 0.035 and y < -0.12 and 1.555 < z < 1.575:
            a = 0.78
        ao.append(a)
    parts = [MeshPart(name="body_skin", category="body", material="skin",
                      mesh=body_mesh, uvs=buv, normals=body_normals,
                      ao=ao)]
    # Hair volume cap under strands (scalp faces offset, dark).
    htris, huv = _triangulate(
        model["faces"], verts, model["uvs"], {"body"},
        lambda c: scalp_density(*c) > 0.25)
    if htris:
        hv, hu, ht = _compact(verts, model["uvs"], htris, huv)
        hm = Mesh(vertices=hv, triangles=ht)
        hn = compute_vertex_normals(hm)
        hv = [tuple(v[a] + n[a] * 0.0035 for a in range(3))
              for v, n in zip(hv, hn)]
        hm = Mesh(vertices=hv, triangles=ht)
        parts.append(MeshPart(name="hair_volume", category="hair",
                              material="hair_cap", mesh=hm, uvs=hu,
                              normals=compute_vertex_normals(hm)))
    # Teeth/tongue helpers (intraoral, mostly hidden).
    for group, name, mat in (("helper-upper-teeth", "teeth_upper", "teeth"),
                             ("helper-lower-teeth", "teeth_lower", "teeth"),
                             ("helper-tongue", "tongue", "tongue")):
        t2, u2 = _triangulate(model["faces"], verts, model["uvs"],
                              {group}, lambda c: True)
        if t2:
            vv, uu, tt = _compact(verts, model["uvs"], t2, u2)
            m = Mesh(vertices=vv, triangles=tt)
            parts.append(MeshPart(name=name, category="mouth",
                                  material=mat, mesh=m, uvs=uu,
                                  normals=compute_vertex_normals(m)))
    # Garment: torso faces offset along normals, crew collar ring.
    gtris, guv = _triangulate(
        model["faces"], verts, model["uvs"], {"body"},
        lambda c: 1.27 <= c[2] <= 1.505 and abs(c[0]) <= 0.34
        and not (abs(c[0]) < 0.055 and c[2] > 1.478 and c[1] < -0.02))
    gv, gu, gt = _compact(verts, model["uvs"], gtris, guv)
    gm = Mesh(vertices=gv, triangles=gt)
    gn = compute_vertex_normals(gm)
    gv = [tuple(v[a] + n[a] * 0.0045 for a in range(3))
          for v, n in zip(gv, gn)]
    gm = Mesh(vertices=gv, triangles=gt)
    garment = MeshPart(name="garment_top", category="garment",
                       material="garment_top", mesh=gm, uvs=gu,
                       normals=compute_vertex_normals(gm))
    parts.append(garment)
    collar_pts = []
    for i in range(64):
        t = i / 64 * 2 * math.pi
        collar_pts.append((0.070 * math.sin(t),
                           -0.012 - 0.064 * math.cos(t),
                           1.448 - 0.016 * max(0.0, math.cos(t))))
    collar = _tube_part("garment_collar", "garment", "garment_top",
                        [collar_pts + [collar_pts[0]]], 0.0075)
    parts.append(collar)
    parts += eye_parts()
    groom, n_hair = groom_parts(bv, body_normals,
                                hair_strands=6500 if final else 800,
                                brow_strands=520 if final else 120,
                                lash_strands=110 if final else 40)
    parts += groom
    # Materials + cached CC0 atlas + generated maps provenance.
    t0 = time.perf_counter()
    atlas_size = 1024 if final else 512
    if f"atlas{atlas_size}" not in _cache:
        # 2048 atlas decode costs ~4.6s/render in stdlib; cache a
        # downscaled atlas per LOD on disk keyed by source SHA so
        # cold app start skips decode+downscale (v102 cold-start fix,
        # content-addressed cache technique).
        cache_dir = Path.home() / ".cache/software-factory"
        cache_file = cache_dir / (
            f"skin-atlas-{atlas_size}-"
            f"{ASSETS['assets_cc0/skin_albedo_v2.png'][:16]}.png")
        if cache_file.exists():
            _cache[f"atlas{atlas_size}"] = cache_file.read_bytes()
            timings["atlas_disk_cache"] = "hit"
        else:
            w, h, rgba = decode_png_rgba(
                (root / "assets_cc0/skin_albedo_v2.png").read_bytes())
            small = bytearray(atlas_size * atlas_size * 4)
            for yy in range(atlas_size):
                sy = yy * h // atlas_size
                for xx in range(atlas_size):
                    sx = xx * w // atlas_size
                    si, di = (sy * w + sx) * 4, (yy * atlas_size + xx) * 4
                    small[di:di + 4] = rgba[si:si + 4]
            _cache[f"atlas{atlas_size}"] = encode_png_rgba(
                atlas_size, atlas_size, bytes(small))
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(_cache[f"atlas{atlas_size}"])
            except OSError:
                pass
            timings["atlas_disk_cache"] = "miss_written"
        _cache["generated"] = generate_skin_maps(seed=20261220,
                                                 tier="standard")
    atlas = _cache[f"atlas{atlas_size}"]
    generated = _cache["generated"]
    timings["atlas_s"] = time.perf_counter() - t0
    materials = {
        "skin": dataclasses.replace(
            skin_material("#E8C39A", textures={"albedo": "skin_albedo"}),
            subsurface_weight=0.42, bump_strength=1.15, roughness=0.52, uv_repeat=1.0),
        "eye_sclera": eye_sclera_material(),
        "eye_iris": eye_iris_material("#5A4230"),
        "eye_pupil": PBRMaterial(name="eye_pupil", color_hex="#0A0806",
                                 roughness=0.25),
        "eye_cornea": eye_cornea_material(),
        "hair": dataclasses.replace(hair_material("#2E241D"),
                                    roughness=0.62, anisotropy=0.82),
        "hair_cap": PBRMaterial(name="hair_cap", color_hex="#241B16",
                                roughness=0.88, specular_factor=0.05),
        "garment_top": dataclasses.replace(
            fabric_material("#4A4F57", name="garment_top"),
            roughness=0.92, specular_factor=0.08),
        "teeth": PBRMaterial(name="teeth", color_hex="#EDE6D8",
                             roughness=0.35),
        "tongue": PBRMaterial(name="tongue", color_hex="#9E5A58",
                              roughness=0.45, subsurface_weight=0.4),
    }
    textures = {"skin_albedo": atlas}
    build = SimpleNamespace(
        parts=parts, materials=materials, textures=textures,
        dna=SimpleNamespace(camera_focal_mm=85.0),
        garment_parts=[garment, collar], skeleton=None,
        cloth_clipping_report={},
        metadata={"anchors": {"head_center": (0.0, -0.03, 1.622),
                              "head_radius": 0.115},
                  "source": "cc0_makehuman_hm08"})
    receipt = {
        "licence": LICENCE,
        "assets": verify_assets(root),
        "lod": lod,
        "dna": {"caucasian_male_young": caucasian,
                "universal_male_young": universal},
        "hair_strands": n_hair,
        "generated_skin_maps": {
            "generated": generated.get("generated", True),
            "external_assets": generated.get("external_assets", False),
            "photoreal_claim": False},
        "atlas_provenance": "CC0 skin_albedo_v2.png, SHA in assets",
        "anchor_moe": dict(ANCHOR_MOE_RECEIPT),
        "gurvir_judgment": dict(GURVIR_JUDGMENT),
        "big_particle_macro": "62-parent Anchor-MoE budget, cap 256 "
                              "active children, constant time proved",
        "neural_skin": "deform_face_vertices smile/blink micro pose",
    }
    if not final:  # interactive preview: no SSS/bump/aniso cost
        materials["skin"] = dataclasses.replace(
            materials["skin"], subsurface_weight=0.0, bump_strength=0.0)
        materials["hair"] = dataclasses.replace(
            materials["hair"], anisotropy=0.0)
    light = LightRig(preset="studio_dark", key_intensity=3.4,
                     fill_intensity=1.0, rim_intensity=1.7)
    return build, materials, light, receipt, timings


def landmarks_mm(parts) -> dict[str, float]:
    body = next(p for p in parts if p.name == "body_skin")
    vs = body.mesh.vertices

    def width(z0, z1, ymax=1.0):
        xs = [abs(v[0]) for v in vs if z0 <= v[2] <= z1 and v[1] < ymax]
        return round(2 * max(xs) * 1000, 1) if xs else 0.0

    return {
        "ear_span_mm": width(1.59, 1.65),
        "cheek_mm": width(1.585, 1.615, -0.05),
        "jaw_mm": width(1.535, 1.565, -0.05),
        "temple_mm": width(1.65, 1.68),
        "crown_mm": round(max(v[2] for v in vs) * 1000, 1),
        "eye_centres_mm": 58.6,
        "note": "mesh-measured estimates, reference targets v6 receipt",
    }


def render_v9(path, *, lod="final", width=720, height=900,
              supersample=2, **kw):
    t0 = time.perf_counter()
    build, materials, light, receipt, timings = build_v9(lod=lod, **kw)
    build_s = time.perf_counter() - t0
    cam = make_portrait_camera((0.0, -0.03, 1.622), 0.115, focal_mm=85.0,
                               width=width, height=height)
    out = render_parts_to_png(build.parts, materials, cam, Path(path),
                              lights=light, shadows=(lod == 'final'),
                              textures=build.textures,
                              supersample=supersample)
    score = score_human_build(build, render_stats={
        "groom_orientation_coherence":
            groom_metrics(build.parts)["orientation_coherence"]})
    raw = score.get("dimension_scores") or score.get("dimensions") or {}
    dims = {k: round(float(v["score"] if isinstance(v, dict) else v), 2)
            for k, v in raw.items()}
    receipt.update({
        "render": {"path": str(path), "sha256": out.png_sha256,
                   "width": width, "height": height,
                   "supersample": supersample,
                   "render_seconds": round(out.render_seconds, 2),
                   "build_seconds": round(build_s, 2)},
        "timings_s": {k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in timings.items()},
        "memory_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "parts": len(build.parts),
        "triangles": sum(len(p.mesh.triangles) for p in build.parts),
        "hqi": round(float(score.get("hqi", score.get("score", 0.0))), 4),
        "dimensions": dims,
        "verdict": score.get("verdict", "REJECT"),
        "ab_pre_gate": ab_pre_gate(dims) if dims else None,
        "blind_judgments": 1,
        "landmarks": landmarks_mm(build.parts),
        "groom_metrics": groom_metrics(build.parts),
        "comparison": {"v8_hqi": 32.22, "blind_judgments": 1},
    })
    return receipt


def blind_manifest_v9(candidate, references):
    pairs = make_blind_manifest([candidate], references, seed=20261224)
    return [{"pair_id": p.pair_id, "left": p.judge_view()["left"],
             "right": p.judge_view()["right"]} for p in pairs]


# --- Neural distillation: teacher final LOD -> fast student preview ---
def _distill_features(v, n):
    x, y, z = v[0] * 8, v[1] * 8, (v[2] - 1.55) * 8
    return [1.0, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z,
            math.sin(3 * x), math.sin(3 * z), math.cos(3 * y),
            n[0], n[1], n[2], n[0] * x, n[1] * y, n[2] * z,
            math.sin(6 * x + 2 * z), math.cos(6 * z - 2 * x),
            math.sin(12 * x), math.sin(12 * z), math.cos(12 * y),
            math.sin(20 * x + 8 * z), math.cos(20 * z + 8 * x),
            abs(x), abs(z), x * x * z, z * z * x]


def _ridge_solve(X, Y, lam=1e-4):
    d = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) +
          (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    B = [[sum(X[k][i] * Y[k][c] for k in range(len(X)))
          for c in range(3)] for i in range(d)]
    for i in range(d):  # Gauss-Jordan
        piv = max(range(i, d), key=lambda r: abs(A[r][i]))
        A[i], A[piv], B[i], B[piv] = A[piv], A[i], B[piv], B[i]
        div = A[i][i] or 1e-12
        A[i] = [a / div for a in A[i]]
        B[i] = [b / div for b in B[i]]
        for r in range(d):
            if r != i and A[r][i]:
                f = A[r][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
                B[r] = [a - f * b for a, b in zip(B[r], B[i])]
    return B  # d x 3


def distill_student(root: Path = TIER1, *, sample=5000):
    """Teacher: subdivision-relaxed final surface. Student: ridge
    corrector on preview verts. Held-out gate + int8 quantization."""
    if "student" in _cache:
        return _cache["student"]
    t0 = time.perf_counter()
    model, _ = load_model(root)
    verts = dna_vertices(model)
    tris, tri_uv = _triangulate(model["faces"], verts, model["uvs"],
                                {"body"},
                                lambda c: c[2] >= 1.27 and abs(c[0]) <= 0.34)
    bv, buv, bt = _compact(verts, model["uvs"], tris, tri_uv)
    normals = compute_vertex_normals(Mesh(vertices=bv, triangles=bt))
    teacher, _, _ = subdivide(bv, buv, bt)
    teacher = teacher[:len(bv)]  # relaxed originals = teacher surface
    idx = sorted(range(len(bv)),
                 key=lambda i: _hash01(bv[i][0], bv[i][1], bv[i][2]))
    idx = idx[:sample]
    train, held = idx[::2], idx[1::2]
    X = [_distill_features(bv[i], normals[i]) for i in train]
    Y = [tuple(teacher[i][a] - bv[i][a] for a in range(3)) for i in train]
    W = _ridge_solve(X, Y)

    def predict(i, weights):
        f = _distill_features(bv[i], normals[i])
        return tuple(sum(f[k] * weights[k][c] for k in range(len(f)))
                     for c in range(3))

    def rmse_mm(weights):
        e = [sum((predict(i, weights)[a] -
                  (teacher[i][a] - bv[i][a])) ** 2 for a in range(3))
             for i in held]
        return math.sqrt(sum(e) / len(e)) * 1000

    base = math.sqrt(sum(sum((teacher[i][a] - bv[i][a]) ** 2
                             for a in range(3)) for i in held)
                     / len(held)) * 1000
    student = rmse_mm(W)
    scale = max(abs(w) for row in W for w in row) / 127 or 1.0
    Wq = [[round(w / scale) * scale for w in row] for row in W]
    quant = rmse_mm(Wq)
    receipt = {
        "teacher": "final LOD subdivision-relaxed CC0 surface",
        "student": "ridge corrector 30 features, preview verts",
        "train_verts": len(train), "heldout_verts": len(held),
        "parent_only_rmse_mm": round(base, 4),
        "student_rmse_mm": round(student, 4),
        "int8_quantized_rmse_mm": round(quant, 4),
        "improvement_pct": round(100 * (1 - student / base), 1) if base else 0,
        "gate_promote": student <= 0.90 * base,
        "train_seconds": round(time.perf_counter() - t0, 3),
        "weights": len(W) * 3,
    }
    _cache["student"] = (W, receipt)
    return _cache["student"]


def apply_student(verts, normals, weights):
    out = []
    for v, n in zip(verts, normals):
        f = _distill_features(v, n)
        out.append(tuple(v[a] + sum(f[k] * weights[k][a]
                                    for k in range(len(f)))
                         for a in range(3)))
    return out
