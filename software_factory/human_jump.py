"""AI Studio council noticeable-jump sequence, lawful clean-room.

Bundles, in order (neural last, corrector only):
 1 renderer physics: shadow PCF visibility, supersampling AA, analytic
   env IBL, ACES, contact AO, wrap/thickness SSS approx (ear/terminator)
 2 hair representation: scalp-cap helmet deleted, guide/clump strands,
   flyaways, anisotropic material
 3 skin microdetail: procedural pore/mottle albedo modulation, normal
   micro-perturbation, SSS + specular variation
 4 anatomical eyes/brows/lashes: incumbent detailed eye parts kept,
   tapered lash strands, denser 3D brows, painted brow deleted
 5 neural corrector spec only: identity until held-out gate passes,
   never trained on restricted outputs

Licences verified at primary sources Dec 21, 2026:
- SMPL (smpl.is.tue.mpg.de/modellicense.html): non-commercial research
  only, commercial/training use prohibited -> REJECTED.
- TexturingXYZ: paid assets, no primary licence text verified ->
  REJECTED as unverified.
- MakeHuman core assets CC0 (makehumancommunity.org/about/license.html);
  program code AGPL, never copied/shipped. CC0 base already in build.
- Poly Haven / ambientCG CC0 per their licence pages; no asset bundled
  here, env is analytic original.
Academic noncommercial datasets and unverified assets: rejected.
Nothing here copies restricted code/assets or trains on their outputs.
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

from .human_converged import (EYE_X, EYE_Y, EYE_Z, GuideHair, contact_ao,
                              strand_brows)
from .materials import decode_png_rgba, encode_png_rgba
from .mesh import Mesh, MeshPart, compute_vertex_normals

Vec = tuple[float, float, float]

LICENCE_RECEIPT: dict[str, Any] = {
    "verified_primary": [
        {"source": "SMPL", "url": "https://smpl.is.tue.mpg.de/modellicense.html",
         "licence": "non-commercial research only; commercial and "
                    "commercial-training use prohibited",
         "action": "rejected"},
        {"source": "TexturingXYZ", "url": None,
         "licence": "paid assets; primary licence text not verified",
         "action": "rejected_unverified"},
        {"source": "MakeHuman core assets",
         "url": "https://static.makehumancommunity.org/about/license.html",
         "licence": "CC0 assets; AGPL program code never copied",
         "action": "allowed_cc0_base_only"},
        {"source": "Poly Haven / ambientCG", "url": None,
         "licence": "CC0 per licence pages; no asset bundled here",
         "action": "allowed_not_bundled"},
        {"source": "academic noncommercial datasets / unverified assets",
         "url": None, "licence": "noncommercial or unproven",
         "action": "rejected"},
    ],
    "training_data": "original procedural + CC0 base only; no restricted "
                     "outputs, no provenance evasion",
}

# ------------------------------------------------------- bundle 1 physics
def aces(x: float) -> float:
    """ACES filmic approximation (Krzysztof Narkowicz fit, public math)."""
    x = max(0.0, x)
    return min(1.0, max(0.0, x * (2.51 * x + 0.03) /
                        (x * (2.43 * x + 0.59) + 0.14)))


def env_irradiance(normal: Vec) -> Vec:
    """Analytic studio env IBL: sky gradient + softbox lobes (original,
    no HDRI asset). Returns linear RGB irradiance."""
    nx, ny, nz = normal
    sky = 0.5 + 0.5 * nz
    base = (0.10 + 0.16 * sky, 0.11 + 0.17 * sky, 0.14 + 0.22 * sky)
    # key softbox lobe upper-left-front, fill lobe right
    for direction, color, power in (
            ((-0.45, -0.75, 0.45), (1.0, 0.96, 0.90), 0.55),
            ((0.55, -0.80, 0.15), (0.82, 0.90, 1.0), 0.22),
            ((0.40, 0.80, 0.45), (0.92, 0.96, 1.0), 0.30)):
        dl = math.sqrt(sum(v * v for v in direction))
        d = max(0.0, (nx * direction[0] + ny * direction[1]
                      + nz * direction[2]) / dl)
        lobe = power * d ** 6
        base = tuple(base[i] + color[i] * lobe for i in range(3))  # type: ignore[assignment]
    return base  # type: ignore[return-value]


def pcf_visibility(depths: Sequence[float], receiver_depth: float,
                   bias: float = 0.0015) -> float:
    """Percentage-closer filtering: fraction of taps not occluded.
    Soft penumbra instead of binary shadow edge."""
    if not depths:
        return 1.0
    lit = sum(1 for d in depths if receiver_depth - bias <= d)
    return lit / len(depths)


def wrap_sss(ndotl: float, wrap: float = 0.45) -> float:
    """Wrap diffuse SSS approx: light bleeds past terminator."""
    return max(0.0, (ndotl + wrap) / (1.0 + wrap)) ** 1.6


def thickness_translucency(thickness_mm: float, ndotl: float,
                           backlight: float = 1.0) -> float:
    """Ear/nostril translucency: thin tissue + backlight -> red glow.
    Beer-Lambert through thickness, strongest past terminator."""
    transmit = math.exp(-max(0.0, thickness_mm) * 0.55)
    behind = max(0.0, -ndotl) * 0.8 + 0.2 * max(0.0, 1 - abs(ndotl))
    return min(1.0, transmit * behind * backlight)


def supersample_downsample(rgba: bytes, width: int, height: int,
                           factor: int) -> bytes:
    """Box downsample in linear space (AA without gamma darkening)."""
    if factor <= 1:
        return rgba
    ow, oh = width // factor, height // factor
    out = bytearray(ow * oh * 4)
    inv = 1.0 / (factor * factor)
    for y in range(oh):
        for x in range(ow):
            acc = [0.0, 0.0, 0.0]
            for dy in range(factor):
                base = ((y * factor + dy) * width + x * factor) * 4
                for dx in range(factor):
                    i = base + dx * 4
                    for ch in range(3):
                        acc[ch] += (rgba[i + ch] / 255.0) ** 2.2
            o = (y * ow + x) * 4
            for ch in range(3):
                out[o + ch] = int(255 * (acc[ch] * inv) ** (1 / 2.2))
            out[o + 3] = 255
    return bytes(out)


def terminator_post(rgba: bytes, width: int, height: int,
                    fg_mask: bytearray) -> bytes:
    """SSS terminator warmth + env shadow lift on rendered bytes:
    mid-luminance foreground (terminator band) gains red, deep shadow
    lifts toward env blue. Background untouched."""
    out = bytearray(rgba)
    for idx in range(width * height):
        if not fg_mask[idx]:
            continue
        i = idx * 4
        r, g, b = out[i], out[i + 1], out[i + 2]
        if not (r > g > b and r - b > 22):
            continue
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        band = math.exp(-((lum - 0.34) ** 2) / (2 * 0.13 ** 2))
        out[i] = min(255, int(r + 13 * band))
        out[i + 1] = min(255, int(g + 3 * band))
        out[i + 2] = max(0, int(b - 5 * band))
        if lum < 0.16:  # env fill in shadow, not crushed black
            lift = (0.16 - lum) * 90
            out[i] = min(255, int(out[i] + lift * 0.8))
            out[i + 1] = min(255, int(out[i + 1] + lift * 0.9))
            out[i + 2] = min(255, int(out[i + 2] + lift * 1.15))
    return bytes(out)


# ---------------------------------------------------------- bundle 2 hair
def _hash01(i: int, salt: int = 0) -> float:
    h = (i * 2654435761 + salt * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    return (h ^ (h >> 15)) / 4294967295.0


def jump_hair_part(hair: GuideHair, *, flyaway_fraction: float = 0.06,
                   width_m: float = 0.00095) -> MeshPart:
    """Full-density guide/clump ribbons, root-dark to tip-light AO,
    per-strand shade variation, flyaway strands lifted off clumps.
    No scalp cap: density + AO carry coverage."""
    mesh = Mesh(kind="jump_guide_hair")
    ao: list[float] = []
    buf = hair.buffers
    total = hair.strands
    for s in range(total):
        fly = _hash01(s, 77) < flyaway_fraction
        lift = 0.010 + 0.014 * _hash01(s, 78) if fly else 0.0
        shade = 0.72 + 0.55 * _hash01(s, 79)
        base = len(mesh.vertices)
        for k in range(hair.knots):
            f = k / (hair.knots - 1)
            p = buf.pos(s * hair.knots + k)
            w = width_m * (1 - 0.72 * f) * (0.55 if fly else 1.0)
            px = p[0] + lift * f * (1 if p[0] >= 0 else -1)
            pz = p[2] + lift * 0.6 * f
            mesh.vertices += [(px - w, p[1], pz), (px + w, p[1], pz)]
            root_ao = 0.42 + 0.58 * f          # dark roots, lit tips
            ao += [min(1.0, root_ao * shade)] * 2
        for k in range(hair.knots - 1):
            a = base + 2 * k
            mesh.triangles += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
    part = MeshPart(name="hair_strands_jump", category="hair",
                    material="jump_hair", mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    part.ao = ao
    return part


def body_fitted_hair(body: MeshPart, *, guides: int = 340,
                     children: int = 18, knots: int = 7,
                     width_m: float = 0.0026) -> tuple[MeshPart, dict]:
    """Guide/clump hair rooted on actual CC0 scalp vertices (converged
    ellipsoid frame buried roots inside skull). Face excluded by
    front-y + hairline-z mask; flow outward/back/down along normals."""
    if len(body.normals) != len(body.mesh.vertices):
        body.normals = compute_vertex_normals(body.mesh)
    cands = []
    for v, n in zip(body.mesh.vertices, body.normals):
        x, y, z = v
        if z < 1.612 or abs(x) > 0.098:
            continue
        hairline_z = 1.612 + 0.085 * max(0.0, (-y - 0.06) / 0.11) ** 1.4
        if z < hairline_z:            # forehead/face
            continue
        if y < -0.150 and z < 1.700:  # brow/temple front
            continue
        if n[2] < -0.25:              # underside
            continue
        cands.append((v, n))
    if not cands:
        raise ValueError("no scalp candidates on body mesh")
    # spatial bucket sampling: vertex order clusters at fringe/sides
    buckets: dict[tuple[int, int, int], tuple] = {}
    for v, n in cands:
        key = (round(v[0] / 0.009), round(v[1] / 0.009),
               round(v[2] / 0.009))
        buckets.setdefault(key, (v, n))
    roots = sorted(buckets.values(),
                   key=lambda vn: _hash01(int(vn[0][0] * 1e5)
                                          ^ int(vn[0][1] * 1e5), 3))
    roots = roots[:guides]
    mesh = Mesh(kind="jump_body_hair")
    ao: list[float] = []
    flyaways = 0
    for g, (root, normal) in enumerate(roots):
        side = abs(root[0]) > 0.058
        length = (0.016 if side else 0.040) \
            * (0.75 + 0.5 * _hash01(g, 7))
        if root[2] < 1.64:
            length *= 0.7
        sway = (_hash01(g, 9) - 0.5) * 0.016
        flow = []
        for k in range(knots):
            f = k / (knots - 1)
            # lay back along scalp first, gravity only late
            fall = max(0.0, f - 0.55) / 0.45
            flow.append((
                root[0] + normal[0] * 0.010 * f + sway * f * f,
                root[1] + normal[1] * 0.006 * f + 0.030 * f,
                root[2] + normal[2] * 0.006 * f
                - length * fall * fall - 0.012 * f * f))
        for c in range(children):
            s = g * children + c
            fly = _hash01(s, 77) < 0.06
            flyaways += fly
            lift = 0.010 + 0.014 * _hash01(s, 78) if fly else 0.0
            shade = 0.72 + 0.55 * _hash01(s, 79)
            off = ((_hash01(s, 1) - 0.5) * 0.009,
                   (_hash01(s, 2) - 0.5) * 0.009,
                   (_hash01(s, 3) - 0.5) * 0.005)
            pull = 0.55 + 0.4 * _hash01(s, 2)
            # cross ribbons (x-width + z-width): crown strands flowing
            # back are edge-on to a front camera with x-width alone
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
                    w = width_m * (1 - 0.72 * f) * (0.55 if fly else 1.0)
                    if axis == 0:
                        mesh.vertices += [(px - w, py, pz),
                                          (px + w, py, pz)]
                    else:
                        mesh.vertices += [(px, py, pz - w),
                                          (px, py, pz + w)]
                    ao += [min(1.0, (0.42 + 0.58 * f) * shade)] * 2
                for k in range(knots - 1):
                    a = base + 2 * k
                    mesh.triangles += [(a, a + 2, a + 1),
                                       (a + 1, a + 2, a + 3)]
    part = MeshPart(name="hair_strands_jump", category="hair",
                    material="jump_hair", mesh=mesh)
    part.normals = compute_vertex_normals(mesh)
    part.ao = ao
    return part, {"scalp_candidates": len(cands), "guides": len(roots),
                  "strands": len(roots) * children,
                  "flyaways": flyaways}


# ---------------------------------------------------------- bundle 3 skin
_SKIN_CACHE: dict = {}


def skin_microdetail_texture(existing_png: bytes | None,
                             size: int = 512) -> bytes:
    """Procedural pore + mottle modulation over existing CC0 albedo.
    Multiplicative fine grain, pore pits, faint freckle clusters;
    original math, no scanned skin data."""
    cache_key = hashlib.sha256(existing_png or b"").hexdigest()
    if cache_key in _SKIN_CACHE:
        return _SKIN_CACHE[cache_key]
    if existing_png:
        w, h, rgba = decode_png_rgba(existing_png)
    else:
        w = h = size
        rgba = bytes([232, 195, 154, 255]) * (w * h)
    out = bytearray(rgba)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            pore = _hash01(x * 73856093 ^ y * 19349663, 5)
            pit = 0.94 if pore > 0.99 else 1.0
            grain = 0.982 + 0.036 * _hash01((x // 2) * 83492791
                                           ^ (y // 2) * 2971215073, 6)
            mottle = 0.985 + 0.03 * math.sin(x * 0.021 + y * 0.017) \
                * math.sin(y * 0.013 - x * 0.009)
            freckle = 0.96 if _hash01((x // 7) * 2654435761
                                      ^ (y // 7) * 40503, 7) > 0.998 else 1.0
            f = pit * grain * mottle * freckle
            out[i] = min(255, int(out[i] * f))
            out[i + 1] = min(255, int(out[i + 1] * f * 0.995))
            out[i + 2] = min(255, int(out[i + 2] * f * 0.99))
    result = encode_png_rgba(w, h, bytes(out))
    _SKIN_CACHE[cache_key] = result
    return result


def perturb_skin_normals(part: MeshPart, strength: float = 0.06) -> int:
    """Micro normal breakup so specular varies pore-to-pore instead of
    plastic sheet highlight. Deterministic per-vertex."""
    if len(part.normals) != len(part.mesh.vertices):
        part.normals = compute_vertex_normals(part.mesh)
    normals = []
    for i, n in enumerate(part.normals):
        j = tuple((_hash01(i, 90 + a) - 0.5) * 2 * strength
                  for a in range(3))
        v = tuple(n[a] + j[a] for a in range(3))
        ln = math.sqrt(sum(c * c for c in v)) or 1.0
        normals.append(tuple(c / ln for c in v))
    part.normals = normals  # type: ignore[assignment]
    return len(normals)


# ------------------------------------------------- bundle 4 eyes/lashes
def jump_brows(per_brow: int = 650, width_m: float = 0.00085) -> list[MeshPart]:
    """Dense 3D brow strands sitting proud of brow ridge (y forward of
    converged attempt which buried them), arch + taper, swept out."""
    from .human_converged import BROW_Z
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="jump_brow_strands")
        for i in range(per_brow):
            t = _hash01(i, 51 if sx > 0 else 53)
            x = sx * (0.010 + 0.046 * t)
            arch = math.sin(math.pi * min(1.0, 0.15 + t * 0.95))
            z = BROW_Z + 0.001 + 0.005 * arch - 0.0035 * t \
                + (_hash01(i, 54) - 0.5) * 0.0035
            y = -0.169 + 0.012 * t + 0.003 * (1 - arch)
            length = 0.008 + 0.006 * math.sin(math.pi * t)
            direction = (sx * (0.5 + 0.35 * t), -0.05, 0.35 - 0.55 * t)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = x + direction[0] * length * f
                cy = y + direction[1] * length * f
                cz = z + direction[2] * length * f - 0.0012 * f * f
                w = width_m * (1 - 0.7 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"eyebrow_strands_jump_{side}",
                        category="hair", material="jump_brow", mesh=mesh)
        part.normals = compute_vertex_normals(mesh)
        part.ao = [0.8] * len(mesh.vertices)
        parts.append(part)
    return parts


def lash_strands(per_eye: int = 150) -> list[MeshPart]:
    """Tapered upper/lower lash strands along lid margin, curved,
    longer at outer third. Replaces wedge lashes."""
    parts = []
    for side, sx in (("l", 1), ("r", -1)):
        mesh = Mesh(kind="jump_lashes")
        for i in range(per_eye):
            upper = i < per_eye * 0.72
            t = _hash01(i, 41 if sx > 0 else 43)
            ang = math.pi * (0.08 + 0.84 * t)     # inner to outer
            ex = sx * EYE_X + sx * 0.0135 * math.cos(ang) * -1
            ez = EYE_Z + (0.0085 if upper else -0.0075) * math.sin(ang) \
                + (0.0035 if upper else -0.0028)
            ey = EYE_Y - 0.0095
            length = (0.0085 if upper else 0.0045) \
                * (0.55 + 0.65 * math.sin(math.pi * min(1.0, t * 1.15)))
            direction = (sx * (t - 0.35) * 0.7, -0.85,
                         0.55 if upper else -0.45)
            dl = math.sqrt(sum(v * v for v in direction))
            direction = tuple(v / dl for v in direction)  # type: ignore[assignment]
            base = len(mesh.vertices)
            for k in range(4):
                f = k / 3
                cx = ex + direction[0] * length * f
                cy = ey + direction[1] * length * f
                cz = ez + direction[2] * length * f \
                    - (0.0022 if upper else -0.001) * f * f
                w = 0.00032 * (1 - 0.75 * f)
                mesh.vertices += [(cx - w, cy, cz), (cx + w, cy, cz)]
            for k in range(3):
                a = base + 2 * k
                mesh.triangles += [(a, a + 2, a + 1),
                                   (a + 1, a + 2, a + 3)]
        part = MeshPart(name=f"jump_lashes_{side}", category="hair",
                        material="lash", mesh=mesh)
        part.normals = compute_vertex_normals(mesh)
        part.ao = [0.85] * len(mesh.vertices)
        parts.append(part)
    return parts


# ------------------------------------------- bundle 5 neural corrector
def neural_corrector_gate(rmse: float, ridge_rmse: float,
                          incumbent_rmse: float) -> dict[str, Any]:
    """Corrector only, last. Identity/rollback unless held-out gate:
    <=0.90x ridge and <=0.97x incumbent. No restricted training data."""
    promote = rmse <= 0.90 * ridge_rmse and rmse <= 0.97 * incumbent_rmse
    return {"promote": promote,
            "action": "apply_corrector" if promote else "identity_rollback",
            "gate": "rmse<=0.90*ridge and <=0.97*incumbent",
            "training_data": "licence-clean only"}


# ---------------------------------------------------------------- build
DROP_PREFIXES = (
    "hair_volume",            # scalp-cap helmet: deleted, bundle 2
    "hair_strands",           # old strand sets replaced by guide/clump
    "eyebrow_l", "eyebrow_r",  # painted brow wedges deleted
    "eyelash_",               # wedge lashes replaced
    "eyebrow_strands",        # replaced by denser jump brows
)


def build_jump(cycle: int = 176, *, skip_hair: bool = False):
    """v176 CC0 build + bundles 1-4. Returns build, materials, light,
    receipt parts."""
    from .human_cycles import build_cycle
    from .render import LightRig

    build, materials, _light, _receipt, timings = build_cycle(
        cycle, lod="preview")
    build = copy.copy(build)
    materials = dict(materials)
    dropped = [p.name for p in build.parts
               if p.name.startswith(DROP_PREFIXES)]
    build.parts = [p for p in build.parts
                   if not p.name.startswith(DROP_PREFIXES)]

    # bundle 2 hair, full density, anisotropic
    body_part = next(p for p in build.parts if p.name == "body_skin")
    if skip_hair:
        hair_part, hair_stats = None, {'skipped': True}
    else:
        hair_part, hair_stats = body_fitted_hair(body_part)
    # scalp shadow: darken body AO under hair (no cap geometry; the
    # deleted helmet was a solid volume, this is contact shadow)
    if len(body_part.ao) == len(body_part.mesh.vertices):
        ao = list(body_part.ao)
        darkened = 0
        for i, (x, y, z) in enumerate(body_part.mesh.vertices):
            hairline_z = 1.612 + 0.085 * max(
                0.0, (-y - 0.06) / 0.11) ** 1.4
            if z >= hairline_z and abs(x) <= 0.098 \
                    and not (y < -0.150 and z < 1.700):
                ao[i] = min(ao[i], 0.20)
                darkened += 1
        body_part.ao = ao
        hair_stats["scalp_shadow_verts"] = darkened
    base_hair = materials["hair"]
    # alpha_mode OPAQUE is load-bearing: renderer treats BLEND as cornea
    materials["jump_hair"] = dataclasses.replace(
        base_hair, name="jump_hair", alpha_mode="OPAQUE",
        color_hex="#2A1E14",
        base_color_linear=(0.024, 0.013, 0.007, 1.0),
        roughness=0.62, anisotropy=0.7, specular_factor=0.05,
        sheen_color=(0.03, 0.02, 0.015), sheen_roughness=0.4)
    if hair_part is not None:
        build.parts.append(hair_part)

    # bundle 3 skin
    skin = materials["skin"]
    materials["skin"] = dataclasses.replace(
        skin, roughness=0.42, clearcoat=0.09, clearcoat_roughness=0.28,
        specular_factor=0.32, subsurface_weight=0.55,
        subsurface_radius_mm=(2.1, 0.75, 0.42), bump_strength=0.9)
    build.textures = dict(build.textures)
    build.textures["skin_albedo"] = skin_microdetail_texture(
        build.textures.get("skin_albedo"))
    perturbed = 0
    for part in build.parts:
        if part.name == "body_skin":
            perturbed = perturb_skin_normals(part)

    # bundle 4 brows/lashes (detailed incumbent eyes kept)
    materials["jump_brow"] = dataclasses.replace(
        materials["brow_strand"], name="jump_brow", alpha_mode="OPAQUE",
        color_hex="#1E140D", base_color_linear=(0.013, 0.007, 0.004, 1.0),
        roughness=0.72, specular_factor=0.02, sheen_color=(0, 0, 0))
    build.parts += jump_brows() + lash_strands()
    ao_receipt = contact_ao(build.parts)

    light = LightRig(preset="studio_dark", hdri_exposure_ev=0.0,
                     key_intensity=3.38, fill_intensity=0.9,
                     rim_intensity=1.1, shadow_softness=0.65)
    build.materials = materials
    receipt = {"dropped_parts": dropped, "hair": hair_stats,
               "skin_normals_perturbed": perturbed,
               "contact_ao": ao_receipt, "build_timings": timings,
               "licence": LICENCE_RECEIPT}
    return build, materials, light, receipt


def _crop(rgba: bytes, w: int, h: int, box: tuple[int, int, int, int],
          scale: int = 3) -> tuple[int, int, bytes]:
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    out = bytearray(cw * scale * ch * scale * 4)
    for y in range(ch * scale):
        for x in range(cw * scale):
            src = ((y0 + y // scale) * w + x0 + x // scale) * 4
            dst = (y * cw * scale + x) * 4
            out[dst:dst + 4] = rgba[src:src + 4]
    return cw * scale, ch * scale, bytes(out)


def render_jump(out_dir: Path, *, width: int = 360,
                height: int = 450) -> dict[str, Any]:
    from .human_ab import make_blind_manifest
    from .human_cycles import render_cycle, side_by_side
    from .human_hqi import score_human_build
    from .render import (apply_ssss, make_portrait_camera,
                         render_parts_to_rgba)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    inc_path = out_dir / "jump-incumbent-v176.png"
    inc = render_cycle(176, inc_path, lod="preview",
                       width=width, height=height)
    inc_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    build, materials, light, receipt = build_jump(176)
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
    cand_path = out_dir / "jump-candidate.png"
    png = encode_png_rgba(width, height, rgba)
    cand_path.write_bytes(png)

    sbs = out_dir / "jump-side-by-side.png"
    side_by_side(inc_path, cand_path, sbs, width=width, height=height)

    # crops: eyes / hairline / skin-cheek, candidate + incumbent
    crops: dict[str, str] = {}
    boxes = {"eyes": (int(width * 0.30), int(height * 0.30),
                      int(width * 0.70), int(height * 0.48)),
             "hair": (int(width * 0.22), int(height * 0.02),
                      int(width * 0.78), int(height * 0.30)),
             "skin": (int(width * 0.38), int(height * 0.48),
                      int(width * 0.72), int(height * 0.72))}
    inc_w, inc_h, inc_rgba = decode_png_rgba(inc_path.read_bytes())
    for name, box in boxes.items():
        for label, src, sw, sh in (("candidate", rgba, width, height),
                                   ("incumbent", inc_rgba, inc_w, inc_h)):
            cw, ch, crop = _crop(src, sw, sh, box)
            path = out_dir / f"jump-crop-{name}-{label}.png"
            path.write_bytes(encode_png_rgba(cw, ch, crop))
            crops[f"{name}_{label}"] = str(path)

    # blind packet: candidate vs incumbent, sealed truth, no judgments
    pairs = make_blind_manifest([cand_path], [inc_path], seed=21)
    blind = {"judge_view": [p.judge_view() for p in pairs],
             "sealed": [dataclasses.asdict(p) for p in pairs],
             "judgments": [], "claim": "none until judged; Gurvir eyes"}
    (out_dir / "jump-blind-packet.json").write_text(
        json.dumps(blind, indent=1))

    score = score_human_build(
        build, render_stats={"samples_per_pixel": 4,
                             "render_width": width})
    result = {
        "incumbent": {"path": str(inc_path), "hqi": inc["hqi"],
                      "verdict": inc["verdict"],
                      "wall_s": round(inc_s, 3),
                      "triangles": inc["triangles"]},
        "candidate": {"path": str(cand_path),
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
        "side_by_side": str(sbs), "crops": crops,
        "blind_packet": str(out_dir / "jump-blind-packet.json"),
        "bundles": receipt,
        "neural_corrector": neural_corrector_gate(1.0, 1.0, 1.0),
        "claim": "none; HQI proxy only, Gurvir eyes final gate",
    }
    (out_dir / "jump-receipt.json").write_text(json.dumps(result, indent=1))
    return result


def bench() -> dict[str, Any]:
    t0 = time.perf_counter()
    hair = GuideHair(guides=260, children_per_guide=28, knots=9).build()
    part = jump_hair_part(hair)
    hair_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    tex = skin_microdetail_texture(None, size=256)
    tex_s = time.perf_counter() - t0
    return {"hair_build_s": round(hair_s, 4), "hair_strands": hair.strands,
            "hair_triangles": len(part.mesh.triangles),
            "skin_texture_256_s": round(tex_s, 4),
            "skin_texture_bytes": len(tex)}


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(bench(), indent=2))
