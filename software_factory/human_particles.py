"""Big-particle human head: shape from tens of blended SDF particles.

Gurvir, Dec 20, 2026: "we start with too many very fine parts to give it
shape whereas with today's advancements, we can use bigger particles
without losing quality".

Geometry v1 used 76 parts and 183,472 triangles.  This prototype gives
the head, face, ears, nose, lips, eyes, hair mass, neck and shoulders
from a few dozen large ellipsoid particles unioned with smooth-min
blending (metaball / SDF style), carved by a handful of subtractive
particles (eye sockets, nostrils, mouth line, ear concha, hairline).
Detail is carried by materials, not fine geometry: iris/pupil/sclera
are painted by local eye coordinates, skin gets procedural pore noise,
normal perturbation, wrap diffuse and a warm fresnel rim, hair gets
strand striping.  Normals come from the SDF gradient, so every blend
is perfectly smooth by construction.

Standalone module, Python standard library only, original geometry.
It does not claim human-like quality; Gurvir's eyes are the gate.
"""

from __future__ import annotations

import math
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

Vec = tuple[float, float, float]


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else hi if val > hi else val


@dataclass(frozen=True)
class HeadVariation:
    """DNA-style sliders, near 1.0 is canonical (mirrors FaceVariation)."""

    head_size: float = 1.0
    jaw_width: float = 1.0
    cheekbone_width: float = 1.0
    eye_size: float = 1.0
    eye_spacing: float = 1.0
    pupil_dilation: float = 0.34
    brow_thickness: float = 1.0
    nose_length: float = 1.0
    nose_width: float = 1.0
    mouth_width: float = 1.0
    lip_fullness: float = 1.0
    ear_size: float = 1.0
    ear_protrusion: float = 0.5
    hair_volume: float = 1.0
    melanin: float = 0.25

    @classmethod
    def from_dna(cls, dna: Any) -> "HeadVariation":
        def g(name: str, default: float) -> float:
            try:
                return float(getattr(dna, name, default))
            except (TypeError, ValueError):
                return default

        return cls(
            head_size=_clamp(g("head_size", 1.0), 0.9, 1.1),
            jaw_width=_clamp(g("jaw_width", 1.0), 0.85, 1.2),
            cheekbone_width=_clamp(g("cheekbone_width", 1.0), 0.85, 1.2),
            eye_size=_clamp(g("eye_size", 1.0), 0.86, 1.16),
            eye_spacing=_clamp(g("eye_spacing", 1.0), 0.9, 1.1),
            pupil_dilation=_clamp(g("pupil_dilation", 0.34), 0.1, 0.8),
            brow_thickness=_clamp(g("brow_thickness", 1.0), 0.7, 1.4),
            nose_length=_clamp(g("nose_length", 1.0), 0.8, 1.25),
            nose_width=_clamp(g("nose_width", 1.0), 0.8, 1.3),
            mouth_width=_clamp(g("mouth_width", 1.0), 0.8, 1.25),
            lip_fullness=_clamp(g("lip_fullness", 1.0), 0.7, 1.4),
            ear_size=_clamp(g("ear_size", 1.0), 0.8, 1.25),
            ear_protrusion=_clamp(g("ear_protrusion", 0.5), 0.0, 1.0),
            hair_volume=_clamp(g("hair_volume", 1.0), 0.6, 1.4),
            melanin=_clamp(g("melanin", 0.25), 0.0, 1.0),
        )


@dataclass(frozen=True)
class Particle:
    """One big particle: an ellipsoid blob in the SDF union.

    phase orders composition: 0 base adds, 1 carves, 2 detail adds
    (eyeballs, lips, brows), 3 detail carves (mouth line, nostrils).
    """

    name: str
    center: Vec
    radii: Vec
    region: str = "skin"
    blend: float = 0.018
    op: str = "add"  # "add" | "sub"
    phase: int = 0
    rot_x: float = 0.0  # degrees
    rot_z: float = 0.0  # degrees

    @property
    def max_radius(self) -> float:
        return max(self.radii)


def build_particles(v: HeadVariation | None = None) -> tuple[Particle, ...]:
    """The whole portrait from big particles.  Count them: tens."""
    v = v or HeadVariation()
    hs = v.head_size
    P: list[Particle] = []

    def add(name, c, r, region="skin", blend=0.018, phase=0, rot_x=0.0, rot_z=0.0):
        P.append(Particle(name, (c[0] * hs, c[1] * hs, c[2] * hs),
                          (r[0] * hs, r[1] * hs, r[2] * hs),
                          region, blend, "add", phase, rot_x, rot_z))

    def sub(name, c, r, blend=0.006, phase=1, region="carve"):
        # region names the material this carve removes, for region_at
        P.append(Particle(name, (c[0] * hs, c[1] * hs, c[2] * hs),
                          (r[0] * hs, r[1] * hs, r[2] * hs),
                          region, blend, "sub", phase))

    jw, cw = v.jaw_width, v.cheekbone_width
    # --- skull / face mass: 9 big particles carry the whole head shape
    add("cranium", (0, 0.032, -0.012), (0.080, 0.104, 0.082), blend=0.030)
    add("forehead", (0, 0.068, 0.018), (0.061, 0.052, 0.048), blend=0.026)
    add("face", (0, -0.040, 0.014), (0.070 * jw, 0.070, 0.070), blend=0.028)
    add("jaw", (0, -0.088, 0.010), (0.052 * jw, 0.040, 0.052), blend=0.022)
    add("chin", (0, -0.104, 0.030), (0.036, 0.026, 0.032), blend=0.018)
    for s in (-1, 1):
        add(f"cheek_{s}", (s * 0.044 * cw, -0.034, 0.042),
            (0.033, 0.040, 0.033), blend=0.024)
        add(f"temple_{s}", (s * 0.058, 0.045, 0.018),
            (0.030, 0.048, 0.042), blend=0.024)
    add("brow_ridge", (0, 0.026, 0.064), (0.054, 0.017, 0.024), blend=0.014)
    add("neck", (0, -0.162, -0.002), (0.034, 0.062, 0.036), blend=0.026)
    # --- shoulders / shirt: 2 particles
    add("shoulders", (0, -0.292, -0.010), (0.245, 0.135, 0.115),
        region="shirt", blend=0.040)
    add("collar", (0, -0.222, 0.012), (0.072, 0.020, 0.046),
        region="collar", blend=0.016)
    # --- hair mass: 3 particles, hairline carved back out
    hv = v.hair_volume
    add("hair_cap", (0, 0.064, -0.014),
        (0.087 * hv, 0.101 * hv, 0.088 * hv), region="hair", blend=0.020)
    for s in (-1, 1):
        add(f"hair_side_{s}", (s * 0.076, 0.030, -0.032),
            (0.021 * hv, 0.056, 0.050), region="hair", blend=0.018)
    sub("hairline_carve", (0, 0.032, 0.085), (0.062, 0.070, 0.055),
        blend=0.010, region="hair")
    # --- ears: 2 per side + concha carve
    es, ep = v.ear_size, 0.080 + 0.012 * v.ear_protrusion
    for s in (-1, 1):
        add(f"ear_{s}", (s * ep, -0.004, -0.002),
            (0.012, 0.031 * es, 0.020 * es), region="ear", blend=0.010)
        add(f"ear_lobe_{s}", (s * ep, -0.040, 0.000),
            (0.010, 0.014 * es, 0.014 * es), region="ear", blend=0.010)
        sub(f"concha_{s}", (s * (ep + 0.008), -0.001, 0.002),
            (0.007, 0.017 * es, 0.011 * es), blend=0.004)
    # --- nose: bridge + tip + alae, nostrils carved
    nl, nw = v.nose_length, v.nose_width
    add("nose_bridge", (0, 0.002, 0.084), (0.010 * nw, 0.033 * nl, 0.018),
        region="nose", blend=0.012, rot_x=-14.0)
    add("nose_tip", (0, -0.040 * nl, 0.098), (0.013 * nw, 0.012, 0.014),
        region="nose", blend=0.010)
    for s in (-1, 1):
        add(f"ala_{s}", (s * 0.015 * nw, -0.047 * nl, 0.085),
            (0.009, 0.008, 0.009), region="nose", blend=0.008)
    # --- eye sockets carved, eyeballs added back inside
    ex = 0.031 * v.eye_spacing
    for s in (-1, 1):
        sub(f"socket_{s}", (s * ex, 0.011, 0.070),
            (0.019, 0.0135, 0.017), blend=0.007)
    # --- detail adds (phase 2): eyeballs, brows, lips
    er = 0.0150 * v.eye_size
    for s in (-1, 1):
        add(f"eyeball_{s}", (s * ex, 0.011, 0.066),
            (er, er * 0.82, er * 0.85), region="eye", blend=0.002, phase=2)
        add(f"brow_{s}", (s * ex, 0.032, 0.082),
            (0.018, 0.0028 * v.brow_thickness, 0.005),
            region="brow", blend=0.003, phase=2, rot_z=-s * 7.0)
        # upper-lid hood: skin particle overlapping top of eyeball
        add(f"lid_{s}", (s * ex, 0.023, 0.066),
            (0.017, 0.007, 0.011), blend=0.006, phase=2)
    mw, lf = v.mouth_width, v.lip_fullness
    add("lip_upper", (0, -0.070, 0.066), (0.024 * mw, 0.0065 * lf, 0.010),
        region="lips", blend=0.006, phase=2)
    add("lip_lower", (0, -0.081, 0.064), (0.021 * mw, 0.0075 * lf, 0.010),
        region="lips", blend=0.006, phase=2)
    # --- detail carves (phase 3): mouth line, nostrils
    sub("mouth_line", (0, -0.0755, 0.074), (0.026 * mw, 0.0024, 0.009),
        blend=0.002, phase=3)
    for s in (-1, 1):
        sub(f"nostril_{s}", (s * 0.008 * nw, -0.054 * nl, 0.092),
            (0.0055, 0.0042, 0.0065), blend=0.002, phase=3)
    return tuple(sorted(P, key=lambda p: p.phase))


# ---------------------------------------------------------------- SDF core

def _ellipsoid_d(px, py, pz, p: Particle) -> float:
    x, y, z = px - p.center[0], py - p.center[1], pz - p.center[2]
    if p.rot_x:
        a = math.radians(p.rot_x)
        ca, sa = math.cos(a), math.sin(a)
        y, z = y * ca - z * sa, y * sa + z * ca
    if p.rot_z:
        a = math.radians(p.rot_z)
        ca, sa = math.cos(a), math.sin(a)
        x, y = x * ca - y * sa, x * sa + y * ca
    rx, ry, rz = p.radii
    qx, qy, qz = x / rx, y / ry, z / rz
    k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
    if k0 == 0.0:
        return -min(rx, ry, rz)
    wx, wy, wz = x / (rx * rx), y / (ry * ry), z / (rz * rz)
    k1 = math.sqrt(wx * wx + wy * wy + wz * wz)
    return k0 * (k0 - 1.0) / k1


def _smin(a: float, b: float, k: float) -> float:
    if k <= 0.0:
        return a if a < b else b
    h = _clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _smax(a: float, b: float, k: float) -> float:
    return -_smin(-a, -b, k)


def _compile(particles):
    # two layers: main field and hair field.  The hairline carve must
    # only cut hair, never dent the forehead skin beneath it.
    main, hair = [], []
    for p in particles:
        out = hair if p.region in ("hair", "brow") else main
        ax, az = math.radians(p.rot_x), math.radians(p.rot_z)
        out.append((p.center[0], p.center[1], p.center[2],
                    1.0 / p.radii[0], 1.0 / p.radii[1], 1.0 / p.radii[2],
                    1.0 / (p.radii[0] ** 2), 1.0 / (p.radii[1] ** 2),
                    1.0 / (p.radii[2] ** 2), p.max_radius, p.blend,
                    p.op == "add", math.cos(ax), math.sin(ax),
                    math.cos(az), math.sin(az)))
    return (tuple(main), tuple(hair))


def _sdf_c(px, py, pz, comp) -> float:
    main, hair = comp
    d = _sdf_layer(px, py, pz, main)
    if hair:
        d = _smin(d, _sdf_layer(px, py, pz, hair), 0.012)
    return d


def _sdf_layer(px, py, pz, comp) -> float:
    d = 1e9
    sqrt = math.sqrt
    for (cx, cy, cz, irx, iry, irz, irx2, iry2, irz2,
         maxr, blend, is_add, cax, sax, caz, saz) in comp:
        x, y, z = px - cx, py - cy, pz - cz
        # bounding-sphere skip without sqrt where possible
        reach = (d if is_add else -d) + blend + maxr
        if reach > 0.0:
            dist2 = x * x + y * y + z * z
            if dist2 > reach * reach:
                continue
        if sax:
            y, z = y * cax - z * sax, y * sax + z * cax
        if saz:
            x, y = x * caz - y * saz, x * saz + y * caz
        qx, qy, qz = x * irx, y * iry, z * irz
        k0 = sqrt(qx * qx + qy * qy + qz * qz)
        if k0 == 0.0:
            ed = -1.0 / max(irx, iry, irz)
        else:
            wx, wy, wz = x * irx2, y * iry2, z * irz2
            ed = k0 * (k0 - 1.0) / sqrt(wx * wx + wy * wy + wz * wz)
        if is_add:
            if blend > 0.0:
                h = 0.5 + 0.5 * (ed - d) / blend
                h = 0.0 if h < 0.0 else 1.0 if h > 1.0 else h
                d = ed + (d - ed) * h - blend * h * (1.0 - h)
            elif ed < d:
                d = ed
        else:
            # smax(d, -ed, blend) = -smin(-d, ed, blend)
            b = -ed
            if blend > 0.0:
                h = 0.5 + 0.5 * (d - b) / blend
                h = 0.0 if h < 0.0 else 1.0 if h > 1.0 else h
                d = b + (d - b) * h + blend * h * (1.0 - h)
            elif b > d:
                d = b
    return d


def sdf(px: float, py: float, pz: float,
        particles: Sequence[Particle]) -> float:
    """Signed distance to the blended particle union (approx)."""
    return _sdf_c(px, py, pz, _compile(particles))


def sdf_normal(px, py, pz, particles, eps: float = 0.0012) -> Vec:
    """Tetrahedron-gradient normal of the SDF."""
    comp = particles if particles and isinstance(particles[0], tuple) \
        else _compile(particles)
    gx = gy = gz = 0.0
    for sx, sy, sz in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)):
        d = _sdf_c(px + sx * eps, py + sy * eps, pz + sz * eps, comp)
        gx += sx * d
        gy += sy * d
        gz += sz * d
    n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
    return (gx / n, gy / n, gz / n)


def region_at(px, py, pz, particles) -> tuple[str, Particle | None]:
    """Material region = deepest additive particle not carved away."""
    # smallest distance wins, except a particle carved away at this
    # point (hair over the forehead) must not paint the skin beneath
    best_d, best = 1e9, None
    for p in particles:
        if p.op != "add":
            continue
        if any(q.op == "sub" and q.region == p.region and q.phase > p.phase
               and _ellipsoid_d(px, py, pz, q) < 0.0 for q in particles):
            continue
        d = _ellipsoid_d(px, py, pz, p) - p.phase * 0.0015
        if d < best_d:
            best_d, best = d, p
    return (best.region if best else "skin"), best


def landmarks(v: HeadVariation | None = None) -> dict[str, Vec]:
    v = v or HeadVariation()
    ex = 0.030 * v.eye_spacing
    return {
        "nose_tip": (0.0, -0.040 * v.nose_length, 0.112),
        "eye_center": (ex, 0.011, 0.066),
        "eye_recess": (ex, 0.011, 0.045),
        "lip_seal": (0.0, -0.070, 0.074),
        "ear": (0.080 + 0.012 * v.ear_protrusion, -0.004, -0.002),
        "chin": (0.0, -0.118, 0.030),
        "crown": (0.0, 0.140, -0.004),
        "outside": (0.30, 0.30, 0.30),
    }


def particle_stats(particles: Sequence[Particle]) -> dict[str, Any]:
    adds = [p for p in particles if p.op == "add"]
    subs = [p for p in particles if p.op == "sub"]
    radii = sorted(p.max_radius * 1000.0 for p in particles)
    return {
        "particles": len(particles),
        "additive": len(adds),
        "subtractive": len(subs),
        "radius_mm_min": round(radii[0], 1),
        "radius_mm_median": round(radii[len(radii) // 2], 1),
        "radius_mm_max": round(radii[-1], 1),
        "triangles": 0,
        "geometry_v1_parts": 76,
        "geometry_v1_triangles": 183472,
    }


# ---------------------------------------------------------------- materials

def _hash_noise(x: float, y: float, z: float) -> float:
    """Deterministic value noise in [0,1), trilinear over hashed lattice."""
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u, w, t = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf), zf * zf * (3 - 2 * zf)

    def h(i, j, k):
        n = (i * 374761393 + j * 668265263 + k * 2147483647) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

    a = h(xi, yi, zi) + u * (h(xi + 1, yi, zi) - h(xi, yi, zi))
    b = h(xi, yi + 1, zi) + u * (h(xi + 1, yi + 1, zi) - h(xi, yi + 1, zi))
    c = h(xi, yi, zi + 1) + u * (h(xi + 1, yi, zi + 1) - h(xi, yi, zi + 1))
    d = h(xi, yi + 1, zi + 1) + u * (h(xi + 1, yi + 1, zi + 1) - h(xi, yi + 1, zi + 1))
    return (a + w * (b - a)) * (1 - t) + (c + w * (d - c)) * t


def _skin_albedo(v: HeadVariation) -> Vec:
    m = v.melanin
    return (0.95 - 0.40 * m, 0.70 - 0.36 * m, 0.52 - 0.30 * m)


def _shade(px, py, pz, n: Vec, region: str, part: Particle | None,
           v: HeadVariation, particles, ao_particles=None) -> Vec:
    # lights matched to geometry-v1: warm key upper-left/front, cool fill
    key = (-0.62, 0.58, 0.72)
    kn = math.sqrt(sum(c * c for c in key))
    key = tuple(c / kn for c in key)  # type: ignore[assignment]
    view = (0.0, 0.0, 1.0)
    ndl = n[0] * key[0] + n[1] * key[1] + n[2] * key[2]
    fres = (1.0 - max(0.0, n[2])) ** 3
    # ambient occlusion from SDF along the normal (sockets, folds, collar)
    ao = 1.0
    for dist, weight in ((0.007, 0.40), (0.022, 0.30)):
        occ = _sdf_c(px + n[0] * dist, py + n[1] * dist, pz + n[2] * dist,
                  ao_particles if ao_particles is not None else particles)
        ao -= weight * _clamp(1.0 - occ / dist, 0.0, 1.0)
    ao = _clamp(ao, 0.25, 1.0)

    spec_pow, spec_amp = 28.0, 0.10
    if region in ("skin", "nose", "ear"):
        albedo = list(_skin_albedo(v))
        pore = _hash_noise(px * 620, py * 620, pz * 620)
        mottle = _hash_noise(px * 55 + 9, py * 55, pz * 55)
        shade_var = 0.94 + 0.09 * mottle - 0.05 * max(0.0, pore - 0.72)
        albedo = [c * shade_var for c in albedo]
        # cheek / nose warmth, generated-map style tint variation
        warmth = math.exp(-((abs(px) - 0.045) ** 2 + (py + 0.04) ** 2) / 0.0012)
        albedo[0] += 0.045 * warmth
        albedo[1] -= 0.018 * warmth
        if region == "nose":
            albedo[0] *= 0.97; albedo[1] *= 0.92; albedo[2] *= 0.90
        if region == "ear":
            albedo[0] *= 1.03; albedo[1] *= 0.90; albedo[2] *= 0.86
        wrap = _clamp((ndl + 0.42) / 1.42, 0.0, 1.0) ** 1.25
        light = 0.26 + 0.88 * wrap
        rgb = [albedo[i] * light * ao for i in range(3)]
        rgb[0] += 0.16 * fres * ao          # SSS-ish warm rim
        rgb[1] += 0.05 * fres * ao
    elif region == "lips":
        albedo = (0.55, 0.24, 0.22)
        wrap = _clamp((ndl + 0.4) / 1.4, 0.0, 1.0)
        rgb = [albedo[i] * (0.32 + 0.95 * wrap) * ao for i in range(3)]
        spec_pow, spec_amp = 60.0, 0.35
    elif region == "eye" and part is not None:
        dx = (px - part.center[0]) / part.radii[0]
        dy = (py - part.center[1]) / part.radii[1]
        rr = math.sqrt(dx * dx + dy * dy)
        pupil_r = 0.16 + 0.30 * v.pupil_dilation
        if rr < pupil_r:
            rgb = [0.015, 0.012, 0.012]
        elif rr < 0.62:
            streak = 0.75 + 0.45 * _hash_noise(math.atan2(dy, dx) * 14, rr * 9, 3.0)
            rgb = [0.30 * streak, 0.17 * streak, 0.07 * streak]
            limb = _clamp((rr - 0.52) / 0.10, 0.0, 1.0)
            rgb = [c * (1.0 - 0.55 * limb) for c in rgb]
        else:
            pink = _clamp((rr - 0.85) / 0.4, 0.0, 1.0)
            base = (0.93, 0.90 - 0.10 * pink, 0.87 - 0.12 * pink)
            rgb = [base[i] * (0.45 + 0.65 * _clamp(ndl, 0.0, 1.0)) for i in range(3)]
        rgb = [c * max(ao, 0.55) for c in rgb]
        spec_pow, spec_amp = 140.0, 0.9
    elif region in ("hair", "brow"):
        strand = 0.55 + 0.85 * _hash_noise(px * 340 + py * 60, py * 30, pz * 340)
        base = (0.075, 0.055, 0.045) if region == "hair" else (0.05, 0.04, 0.035)
        diff = 0.35 + 0.85 * _clamp(ndl, 0.0, 1.0)
        rgb = [base[i] * strand * diff * ao for i in range(3)]
        rgb = [rgb[i] + (0.10, 0.085, 0.07)[i] * fres for i in range(3)]
        spec_pow, spec_amp = 46.0, 0.28
    elif region in ("shirt", "collar"):
        weave = 0.92 + 0.13 * _hash_noise(px * 420, py * 420, 1.0)
        base = (0.20, 0.24, 0.30) if region == "shirt" else (0.16, 0.19, 0.24)
        diff = 0.30 + 0.90 * _clamp((ndl + 0.3) / 1.3, 0.0, 1.0)
        rgb = [base[i] * weave * diff * ao for i in range(3)]
        spec_pow, spec_amp = 14.0, 0.05
    else:
        rgb = [0.5, 0.5, 0.5]
    # Blinn specular from key light
    hx, hy, hz = key[0] + view[0], key[1] + view[1], key[2] + view[2]
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    ndh = max(0.0, (n[0] * hx + n[1] * hy + n[2] * hz) / hn)
    spec = spec_amp * ndh ** spec_pow * ao
    return (rgb[0] + spec, rgb[1] + spec, rgb[2] + spec)


# ---------------------------------------------------------------- renderer

_CAM = (0.0, -0.030, 0.565)
_TAN_HALF_FOV = 0.46  # vertical, matches geometry-v1 framing closely


def _render_rows(args) -> tuple[int, list[bytes]]:
    y0, y1, width, height, particles, v = args
    comp = _compile(particles)
    # AO field excludes hair/brows: their big ellipsoids overlap the
    # forehead airspace and would paint iso-contour rings on skin
    comp_ao = (comp[0], ())
    rows: list[bytes] = []
    aspect = width / height
    for j in range(y0, y1):
        row = bytearray(width * 3)
        vcoord = (1.0 - 2.0 * (j + 0.5) / height) * _TAN_HALF_FOV
        for i in range(width):
            u = (2.0 * (i + 0.5) / width - 1.0) * _TAN_HALF_FOV * aspect
            dx, dy, dz = u, vcoord, -1.0
            dn = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx / dn, dy / dn, dz / dn
            ox, oy, oz = _CAM
            # background: dark studio gradient like geometry-v1
            bg = 0.055 + 0.035 * (1.0 - j / height)
            r, g, b = bg * 0.85, bg * 0.95, bg * 1.25
            # sphere trace
            t = 0.30
            hit = False
            for _ in range(90):
                px, py, pz = ox + dx * t, oy + dy * t, oz + dz * t
                d = _sdf_c(px, py, pz, comp)
                if d < 0.00035:
                    hit = True
                    break
                t += max(d * 0.96, 0.0006)
                if t > 1.25:
                    break
            if hit:
                px, py, pz = ox + dx * t, oy + dy * t, oz + dz * t
                n = sdf_normal(px, py, pz, comp)
                # skin normal perturbation: pore-scale detail, no geometry
                region, part = region_at(px, py, pz, particles)
                if region == "skin":
                    e = 0.0016
                    base_n = _hash_noise(px * 480, py * 480, pz * 480)
                    gx = _hash_noise((px + e) * 480, py * 480, pz * 480) - base_n
                    gy = _hash_noise(px * 480, (py + e) * 480, pz * 480) - base_n
                    nx = n[0] - gx * 0.30
                    ny = n[1] - gy * 0.30
                    nz = n[2]
                    nn = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
                    n = (nx / nn, ny / nn, nz / nn)
                r, g, b = _shade(px, py, pz, n, region, part, v, comp, comp_ao)
            # gentle filmic-ish curve + gamma
            for ch, val in enumerate((r, g, b)):
                val = _clamp(val, 0.0, 1.6)
                val = val / (1.0 + 0.32 * val)
                row[i * 3 + ch] = int(255 * _clamp(val, 0.0, 1.0) ** 0.72)
        rows.append(bytes(row))
    return y0, rows


def _write_png(path: str, width: int, height: int, rows: Sequence[bytes]) -> None:
    raw = b"".join(b"\x00" + row for row in rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


def _upscale(rows: list[bytes], width: int, height: int,
             out_w: int, out_h: int) -> list[bytes]:
    """Bilinear upscale; pore grain is re-applied by caller if wanted."""
    out: list[bytes] = []
    for j in range(out_h):
        sy = (j + 0.5) * height / out_h - 0.5
        y0 = max(0, min(height - 1, math.floor(sy)))
        y1 = min(height - 1, y0 + 1)
        fy = _clamp(sy - y0, 0.0, 1.0)
        row = bytearray(out_w * 3)
        r0, r1 = rows[y0], rows[y1]
        for i in range(out_w):
            sx = (i + 0.5) * width / out_w - 0.5
            x0 = max(0, min(width - 1, math.floor(sx)))
            x1 = min(width - 1, x0 + 1)
            fx = _clamp(sx - x0, 0.0, 1.0)
            for ch in range(3):
                top = r0[x0 * 3 + ch] + fx * (r0[x1 * 3 + ch] - r0[x0 * 3 + ch])
                bot = r1[x0 * 3 + ch] + fx * (r1[x1 * 3 + ch] - r1[x0 * 3 + ch])
                row[i * 3 + ch] = int(top + fy * (bot - top))
        out.append(bytes(row))
    return out


def render_portrait(path: str, width: int = 720, height: int = 900,
                    variation: HeadVariation | None = None,
                    internal_scale: float = 0.62,
                    workers: int | None = None) -> dict[str, Any]:
    """Sphere-trace the big-particle head; returns measured stats."""
    v = variation or HeadVariation()
    particles = build_particles(v)
    iw = max(32, int(width * internal_scale))
    ih = max(32, int(height * internal_scale))
    start = time.perf_counter()
    chunks = []
    n_workers = workers if workers is not None else 4
    if n_workers > 1 and ih >= 128:
        try:
            import multiprocessing as mp
            bounds = [(ih * k // n_workers, ih * (k + 1) // n_workers)
                      for k in range(n_workers)]
            jobs = [(a, b, iw, ih, particles, v) for a, b in bounds]
            with mp.get_context("fork").Pool(n_workers) as pool:
                chunks = pool.map(_render_rows, jobs)
        except Exception:
            chunks = []
    if not chunks:
        chunks = [_render_rows((0, ih, iw, ih, particles, v))]
    rows: list[bytes] = [b""] * ih
    for y0, part_rows in chunks:
        for k, row in enumerate(part_rows):
            rows[y0 + k] = row
    if (iw, ih) != (width, height):
        rows = _upscale(rows, iw, ih, width, height)
    _write_png(path, width, height, rows)
    elapsed = time.perf_counter() - start
    stats = particle_stats(particles)
    stats.update({
        "path": path,
        "width": width,
        "height": height,
        "internal_width": iw,
        "internal_height": ih,
        "render_seconds": round(elapsed, 2),
    })
    return stats


def side_by_side(left_png: str, right_png: str, out_png: str) -> None:
    """Join two same-height PNGs using only stdlib decoding of our own
    and geometry-v1 style 8-bit RGB/RGBA PNGs."""
    def read_png(path):
        data = open(path, "rb").read()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        pos, idat, w, h, depth, color = 8, b"", 0, 0, 8, 2
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            tag = data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + length]
            if tag == b"IHDR":
                w, h, depth, color = struct.unpack(">IIBB", body[:10])
            elif tag == b"IDAT":
                idat += body
            pos += 12 + length
        raw = zlib.decompress(idat)
        ch = {0: 1, 2: 3, 4: 2, 6: 4}[color]
        stride = w * ch
        rows, prev, p = [], bytearray(stride), 0
        for _ in range(h):
            filt = raw[p]
            line = bytearray(raw[p + 1:p + 1 + stride])
            p += 1 + stride
            for i in range(stride):
                a = line[i - ch] if i >= ch else 0
                b = prev[i]
                c = prev[i - ch] if i >= ch else 0
                if filt == 1:
                    line[i] = (line[i] + a) & 0xFF
                elif filt == 2:
                    line[i] = (line[i] + b) & 0xFF
                elif filt == 3:
                    line[i] = (line[i] + (a + b) // 2) & 0xFF
                elif filt == 4:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pr = a if (pa <= pb and pa <= pc) else b if pb <= pc else c
                    line[i] = (line[i] + pr) & 0xFF
            rows.append(bytes(line))
            prev = line
        # to RGB
        rgb = []
        for line in rows:
            if ch == 3:
                rgb.append(line)
            else:
                out = bytearray(w * 3)
                for i in range(w):
                    out[i * 3:i * 3 + 3] = line[i * ch:i * ch + 3]
                rgb.append(bytes(out))
        return w, h, rgb

    lw, lh, lrows = read_png(left_png)
    rw, rh, rrows = read_png(right_png)
    h = min(lh, rh)
    joined = [lrows[j] + rrows[j] for j in range(h)]
    _write_png(out_png, lw + rw, h, joined)
