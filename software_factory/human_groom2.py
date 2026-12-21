"""Groom cycle: styled direction/length, shaped hairline, calmer eyes,
seated collar, timing cut. Lawful clean-room, original math, CC0 base
only (see human_jump licence receipt). Neon brainstorm incorporated
from council convergence: hair representation + groom styling first,
eyes/brows anatomical, neural corrector last (still rolled back).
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

from .human_jump import (_crop, _hash01, build_jump, jump_brows,
                         terminator_post)
from .materials import decode_png_rgba, encode_png_rgba
from .mesh import Mesh, MeshPart, compute_vertex_normals


def hairline_z(x: float, y: float) -> float:
    """Shaped hairline: lower centre (widow's-peak side), temples
    recede higher. Lower than jump cycle's flat high line."""
    front = max(0.0, (-y - 0.06) / 0.11)
    temple = 0.020 * (abs(x) / 0.09) ** 2 * front
    return 1.618 + 0.052 * front ** 1.4 + temple


def styled_hair(body: MeshPart, *, guides: int = 430, children: int = 12,
                knots: int = 5, width_m: float = 0.0036
                ) -> tuple[MeshPart, dict]:
    """Side-part groom: crown swept back and to subject's left, front
    fringe lifted/back (not hanging on forehead), sides tapered short
    and pulled inward so tips stay inside silhouette. Fewer knots /
    children than jump cycle, wider ribbons: coverage up, tris down."""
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
    mesh = Mesh(kind="groom2_hair")
    ao: list[float] = []
    flyaways = 0
    for g, (root, normal) in enumerate(roots):
        x, y, z = root
        side = max(0.0, (abs(x) - 0.052) / 0.046)      # 0 crown, 1 side
        front = max(0.0, (-y - 0.09) / 0.08)
        length = (0.040 - 0.034 * side - 0.012 * front) \
            * (0.8 + 0.4 * _hash01(g, 7))
        # groom direction: back (+y), side-part sweep (+x on crown),
        # sides combed down-back, fringe up-back
        sweep_x = 0.030 * (1 - side) - 0.010 * side * (1 if x >= 0 else -1)
        flow = []
        for k in range(knots):
            f = k / (knots - 1)
            fall = max(0.0, f - 0.5) / 0.5
            px = x + normal[0] * 0.008 * f + sweep_x * f * f \
                - side * x * 0.22 * f          # pull sides inward
            py = y + normal[1] * 0.005 * f + (0.042 - 0.004 * side) * f
            pz = z + normal[2] * 0.005 * f \
                + 0.010 * front * f            # fringe lift
            pz -= length * fall * fall + 0.008 * f * f
            flow.append((px, py, pz))
        for c in range(children):
            s = g * children + c
            fly = _hash01(s, 77) < 0.03        # fewer flyaways: groomed
            flyaways += fly
            lift = 0.006 + 0.008 * _hash01(s, 78) if fly else 0.0
            shade = 0.78 + 0.45 * _hash01(s, 79)
            off = ((_hash01(s, 1) - 0.5) * 0.007,
                   (_hash01(s, 2) - 0.5) * 0.007,
                   (_hash01(s, 3) - 0.5) * 0.004)
            pull = 0.6 + 0.35 * _hash01(s, 2)
            for axis in (0, 2):
                base = len(mesh.vertices)
                for k in range(knots):
                    f = k / (knots - 1)
                    gp = flow[k]
                    spread = 1 - f * pull
                    px = gp[0] + off[0] * spread \
                        + lift * f * (1 if gp[0] >= 0 else -1)
                    py = gp[1] + off[1] * spread
                    pz = gp[2] + off[2] * spread + lift * 0.6 * f
                    w = width_m * (1 - 0.68 * f) * (0.5 if fly else 1.0)
                    if axis == 0:
                        mesh.vertices += [(px - w, py, pz),
                                          (px + w, py, pz)]
                    else:
                        mesh.vertices += [(px, py, pz - w),
                                          (px, py, pz + w)]
                    ao += [min(1.0, (0.38 + 0.62 * f) * shade)] * 2
                for k in range(knots - 1):
                    a = base + 2 * k
                    mesh.triangles += [(a, a + 2, a + 1),
                                       (a + 1, a + 2, a + 3)]
    part = MeshPart(name="hair_strands_groom2", category="hair",
                    material="jump_hair", mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    part.ao = ao
    return part, {"scalp_candidates": len(cands), "guides": len(roots),
                  "strands": len(roots) * children,
                  "flyaways": flyaways, "knots": knots}


def build_groom2(cycle: int = 176):
    build, materials, light, receipt = build_jump(cycle, skip_hair=True)
    build = copy.copy(build)
    materials = dict(materials)
    # replace jump hair with styled groom
    build.parts = [p for p in build.parts
                   if p.name != "hair_strands_jump"]
    body = next(p for p in build.parts if p.name == "body_skin")
    hair, stats = styled_hair(body)
    if len(body.ao) == len(body.mesh.vertices):
        ao = list(body.ao)
        dark = 0
        for i, (x, y, z) in enumerate(body.mesh.vertices):
            if z >= hairline_z(x, y) and abs(x) <= 0.098 \
                    and not (y < -0.150 and z < 1.672):
                ao[i] = min(ao[i], 0.16)
                dark += 1
        body.ao = ao
        stats["scalp_shadow_verts"] = dark
    build.parts.append(hair)

    # calmer eyes: gaze slightly off-axis, upper lid lowered over
    # sclera, sclera less bright, cornea less specular flare
    for part in build.parts:
        if part.name.startswith(("eye_iris", "eye_pupil",
                                 "collarette", "iris_striae",
                                 "limbus")):
            part.mesh.vertices = [(x + 0.0008, y, z)
                                  for x, y, z in part.mesh.vertices]
        if part.name.startswith("eyelid"):
            part.mesh.vertices = [(x, y - 0.0008, z - 0.0012)
                                  for x, y, z in part.mesh.vertices]
        if part.name.startswith("jump_lashes"):
            part.mesh.vertices = [(x, y, z - 0.0009)
                                  for x, y, z in part.mesh.vertices]
    materials["eye_sclera"] = dataclasses.replace(
        materials["eye_sclera"], color_hex="#CBB79E",
        base_color_linear=(0.60, 0.48, 0.35, 1.0), roughness=0.42,
        specular_factor=0.14)
    materials["eye_cornea"] = dataclasses.replace(
        materials["eye_cornea"], specular_factor=0.45, roughness=0.08)
    # brows: thinner, warmer, less stamped
    materials["jump_brow"] = dataclasses.replace(
        materials["jump_brow"], color_hex="#2A1C12",
        base_color_linear=(0.016, 0.009, 0.005, 1.0), roughness=0.92,
        specular_factor=0.0, sheen_color=(0, 0, 0))
    build.parts = [p for p in build.parts
                   if not p.name.startswith("eyebrow_strands_jump")]
    for part in jump_brows(per_brow=520, width_m=0.00135):
        part.mesh.vertices = [(x, y - 0.0045, z + 0.0008)
                              for x, y, z in part.mesh.vertices]
        part.ao = [0.55] * len(part.mesh.vertices)
        build.parts.append(part)

    # collar seated: match garment tone, pull in/down, darken AO so
    # the pale grey band reads as ribbed crew collar in shadow
    top = materials["garment_top"]
    materials["garment_collar"] = dataclasses.replace(
        top, name="garment_collar", color_hex="#343A44",
        base_color_linear=(0.034, 0.041, 0.053, 1.0), roughness=0.97)
    materials["collar_seam"] = dataclasses.replace(
        top, name="collar_seam", color_hex="#262B33",
        base_color_linear=(0.019, 0.023, 0.030, 1.0), roughness=0.97)
    for part in build.parts:
        if "collar" in part.name:
            part.mesh.vertices = [(x * 0.97, y, z - 0.004)
                                  for x, y, z in part.mesh.vertices]
            if len(part.ao) == len(part.mesh.vertices):
                part.ao = [a * 0.72 for a in part.ao]
    build.materials = materials
    receipt = dict(receipt)
    receipt["groom2_hair"] = stats
    return build, materials, light, receipt


def render_groom2(out_dir: Path, *, width: int = 360,
                  height: int = 450) -> dict[str, Any]:
    from .human_cycles import side_by_side
    from .human_hqi import score_human_build
    from .render import (apply_ssss, make_portrait_camera,
                         render_parts_to_rgba)

    out_dir.mkdir(parents=True, exist_ok=True)
    inc_path = out_dir / "jump-incumbent-v176.png"
    t1 = time.perf_counter()
    build, materials, light, receipt = build_groom2(176)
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
    cand = out_dir / "groom2-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand.write_bytes(png)
    sbs = out_dir / "groom2-side-by-side.png"
    side_by_side(inc_path, cand, sbs, width=width, height=height)
    boxes = {"eyes": (int(width * .30), int(height * .30),
                      int(width * .70), int(height * .48)),
             "hair": (int(width * .22), int(height * .02),
                      int(width * .78), int(height * .30)),
             "collar": (int(width * .30), int(height * .68),
                        int(width * .70), int(height * .92))}
    crops = {}
    for name, box in boxes.items():
        cw, ch, crop = _crop(rgba, width, height, box)
        p = out_dir / f"groom2-crop-{name}.png"
        p.write_bytes(encode_png_rgba(cw, ch, crop))
        crops[name] = str(p)
    score = score_human_build(
        build, render_stats={"samples_per_pixel": 4,
                             "render_width": width})
    result = {
        "incumbent_v176": {"hqi": 19.6254, "verdict": "REJECT",
                           "wall_s": 5.321, "triangles": 47584},
        "jump_candidate": {"hqi": 18.2373, "verdict": "REJECT",
                           "wall_s": 10.496, "triangles": 167700},
        "candidate": {"path": str(cand),
                      "sha256": hashlib.sha256(png).hexdigest(),
                      "hqi": round(float(score.get(
                          "hqi", score.get("score", 0.0))), 4),
                      "verdict": score.get("verdict", "REJECT"),
                      "build_s": round(build_s, 3),
                      "render_s": round(render_s, 3),
                      "wall_s": round(build_s + render_s, 3),
                      "parts": len(build.parts),
                      "triangles": sum(len(p.mesh.triangles)
                                       for p in build.parts),
                      "render_stats": stats},
        "side_by_side": str(sbs), "crops": crops, "receipt": receipt,
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
    }
    (out_dir / "groom2-receipt.json").write_text(json.dumps(result,
                                                             indent=1))
    return result
