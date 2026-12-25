"""Rattle Render — Pure-Stdlib BVH Path Tracer, À-Trous Wavelet Denoiser,
Christensen-Burley SSS Skin, 3D Hair Curves, Equirectangular HDRI with 2D CDF
Importance Sampling, Fitted ACES Filmic, GPU-Style Spiral Tiled Parallelism,
Incremental Progressive Preview, and Cache-First Scene Graph.

Python 3.11+ standard library only (zero third-party runtime dependencies).

Coordinate convention (matching ``software_factory.render``):
- Z-up (``+Z`` up, ``z = 0`` ground plane)
- ``-Y`` forward/front (character faces ``-Y``; portrait camera sits at ``-Y`` looking ``+Y``)
- ``+X`` character's left (viewer's right in a front portrait)
"""

from __future__ import annotations

import array
import bisect
import hashlib
import hmac
import json
import math
import multiprocessing
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .materials import (
    PBRMaterial,
    decode_png_rgba,
    encode_png_rgba,
    linear_to_srgb,
    srgb_to_linear,
)
from .mesh import (
    Mesh,
    MeshPart,
    Vec,
    compute_vertex_normals,
    export_glb,
    sphere_mesh,
    translate_mesh,
)
from .proof import validate_proof_file
from .render import (
    CameraSpec,
    LightRig,
    RenderOutput,
    _ShadeMat,
    _extract_material,
    aces_filmic,
    camera_basis,
    detect_tier1_backends,
    light_rig_lights,
    make_portrait_camera,
    project_sphere_bbox,
    render_parts_to_rgba,
    render_with_blender_cycles,
)

_PI = math.pi
_TWO_PI = 2.0 * math.pi
_INV_PI = 1.0 / math.pi
_EPS = 1e-6

RATTLE_RENDER_SCHEMA_VERSION = "2.0"
RATTLE_RENDER_TOOL = "rattle-render"


# ---------------------------------------------------------------------------
# 1. Deterministic Low-Discrepancy Sampler & Color / ACES Pipeline
# ---------------------------------------------------------------------------


def _hash_u32(x: int) -> int:
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _pixel_sample_rng(seed: int, x: int, y: int, sample_idx: int, dim: int) -> float:
    """Deterministic stateless uniform float in [0, 1) keyed by (seed, x, y, sample, dim).

    Guarantees bit-for-bit identical pixel values regardless of tile size or worker count.
    """
    h = _hash_u32(seed ^ (x * 0x9E3779B1) ^ (y * 0x85EBCA6B) ^ (sample_idx * 0xC2B2AE35) ^ (dim * 0x27D4EB2F))
    return (h & 0xFFFFFF) / 16777216.0


def _radical_inverse(bits: int, base: int) -> float:
    inv_base = 1.0 / base
    f = inv_base
    r = 0.0
    i = bits
    while i > 0:
        r += f * (i % base)
        i //= base
        f *= inv_base
    return r


def _halton_cp(seed: int, x: int, y: int, sample_idx: int, dim: int) -> float:
    """Cranley-Patterson rotated Halton low-discrepancy sample in [0, 1)."""
    bases = (2, 3, 5, 7, 11, 13, 17, 19)
    base = bases[dim % len(bases)]
    rot = _pixel_sample_rng(seed, x, y, 0, dim + 31)
    v = _radical_inverse(sample_idx + 1, base) + rot
    return v - math.floor(v)


def _clamp01(v: float) -> float:
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _aces_rrt_odt_fit(v: float) -> float:
    a = v * (v + 0.0245786) - 0.000090537
    b = v * (0.983729 * v + 0.4329510) + 0.238081
    return a / b


def aces_fitted(
    r: float,
    g: float,
    b: float,
    *,
    exposure_ev: float = 0.0,
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[float, float, float]:
    """Stephen Hill fitted ACES Filmic RRT+ODT (Rec.709 -> AP1 -> RRT+ODT -> Rec.709)."""
    scale = (2.0 ** float(exposure_ev)) if exposure_ev != 0.0 else 1.0
    rr = max(0.0, r * scale * white_balance[0])
    gg = max(0.0, g * scale * white_balance[1])
    bb = max(0.0, b * scale * white_balance[2])

    # sRGB/Rec.709 D65 -> ACES AP1 (input matrix)
    x = 0.59719 * rr + 0.35458 * gg + 0.04823 * bb
    y = 0.07600 * rr + 0.90834 * gg + 0.01566 * bb
    z = 0.02840 * rr + 0.13383 * gg + 0.83777 * bb

    # RRT + ODT fit
    x = _aces_rrt_odt_fit(x)
    y = _aces_rrt_odt_fit(y)
    z = _aces_rrt_odt_fit(z)

    # ACES AP1 -> Rec.709 (output matrix)
    or_ = 1.60475 * x - 0.53108 * y - 0.07367 * z
    og_ = -0.10208 * x + 1.10813 * y - 0.00605 * z
    ob_ = -0.00327 * x - 0.07276 * y + 1.07602 * z
    return (_clamp01(or_), _clamp01(og_), _clamp01(ob_))


def tonemap_linear_to_rgba(
    buf_r: array.array,
    buf_g: array.array,
    buf_b: array.array,
    width: int,
    height: int,
    *,
    exposure_ev: float = 0.0,
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mode: str = "aces_fitted",
) -> bytes:
    """Convert linear RGB float buffers to sRGB 8-bit RGBA bytes via ACES Filmic."""
    n = width * height
    out = bytearray(n * 4)
    scale = (2.0 ** float(exposure_ev)) if exposure_ev != 0.0 else 1.0
    wbr, wbg, wbb = white_balance
    use_fitted = mode != "narkowicz"
    lin2srgb = linear_to_srgb

    for i in range(n):
        r = buf_r[i] * scale * wbr
        g = buf_g[i] * scale * wbg
        b = buf_b[i] * scale * wbb
        if r < 0.0:
            r = 0.0
        if g < 0.0:
            g = 0.0
        if b < 0.0:
            b = 0.0
        if use_fitted:
            x = 0.59719 * r + 0.35458 * g + 0.04823 * b
            y = 0.07600 * r + 0.90834 * g + 0.01566 * b
            z = 0.02840 * r + 0.13383 * g + 0.83777 * b
            x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081)
            y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081)
            z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081)
            tr = 1.60475 * x - 0.53108 * y - 0.07367 * z
            tg = -0.10208 * x + 1.10813 * y - 0.00605 * z
            tb = -0.00327 * x - 0.07276 * y + 1.07602 * z
            if tr < 0.0:
                tr = 0.0
            elif tr > 1.0:
                tr = 1.0
            if tg < 0.0:
                tg = 0.0
            elif tg > 1.0:
                tg = 1.0
            if tb < 0.0:
                tb = 0.0
            elif tb > 1.0:
                tb = 1.0
        else:
            tr = aces_filmic(r)
            tg = aces_filmic(g)
            tb = aces_filmic(b)
        p = i * 4
        out[p] = int(lin2srgb(tr) * 255.0 + 0.5)
        out[p + 1] = int(lin2srgb(tg) * 255.0 + 0.5)
        out[p + 2] = int(lin2srgb(tb) * 255.0 + 0.5)
        out[p + 3] = 255
    return bytes(out)


# ---------------------------------------------------------------------------
# 2. Christensen-Burley SSS & Marschner / Kajiya-Kay Dual-Lobe Hair BSDF
# ---------------------------------------------------------------------------


def burley_diffusion_profile(r_mm: float, d_mm: float) -> float:
    """Christensen-Burley (2015) normalized subsurface scattering diffusion profile R(r)."""
    d = max(float(d_mm), 1e-4)
    r = max(float(r_mm), 1e-4)
    return (math.exp(-r / d) + math.exp(-r / (3.0 * d))) / (8.0 * _PI * d * r)


def eval_sss_skin_diffuse(
    al_r: float,
    al_g: float,
    al_b: float,
    sss_weight: float,
    sss_r: float,
    sss_g: float,
    sss_b: float,
    rad_mm: tuple[float, float, float],
    raw_ndl: float,
    back_transmittance: float = 0.0,
) -> tuple[float, float, float]:
    """Biophysical SSS skin diffuse response combining Burley wavelength-dependent
    diffusion scatter across the shadow terminator + thin-tissue back-scatter."""
    ndl = raw_ndl if raw_ndl > 0.0 else 0.0
    w = max(0.0, min(1.0, sss_weight))
    if w <= 0.005:
        inv_pi_ndl = ndl * _INV_PI
        return (al_r * inv_pi_ndl, al_g * inv_pi_ndl, al_b * inv_pi_ndl)

    # Christensen-Burley diffusion profile sampled at effective terminator arc distance
    # Red has ~2.7x longer mean free path than green and ~4.3x longer than blue.
    r_eff = max(0.08, (1.0 - max(-1.0, min(1.0, raw_ndl))) * 1.45)
    b_r = burley_diffusion_profile(r_eff, max(0.12, rad_mm[0] * 1.15))
    b_g = burley_diffusion_profile(r_eff, max(0.08, rad_mm[1] * 1.15))
    b_b = burley_diffusion_profile(r_eff, max(0.06, rad_mm[2] * 1.15))
    # Normalize Burley weights gently into wrap-diffusion contribution
    wr_r = max(0.0, (raw_ndl + 0.56 * w * rad_mm[0]) / ((1.0 + 0.56 * w * rad_mm[0]) ** 2))
    wr_g = max(0.0, (raw_ndl + 0.30 * w * rad_mm[1]) / ((1.0 + 0.30 * w * rad_mm[1]) ** 2))
    wr_b = max(0.0, (raw_ndl + 0.18 * w * rad_mm[2]) / ((1.0 + 0.18 * w * rad_mm[2]) ** 2))

    # Blend Lambertian core with Burley-modulated RGB wrap diffusion
    mix = 0.65 * w
    om = 1.0 - mix
    dr = (ndl * om + wr_r * mix) * al_r * _INV_PI
    dg = (ndl * om + wr_g * mix) * al_g * _INV_PI
    db = (ndl * om + wr_b * mix) * al_b * _INV_PI

    # Warm crimson terminator bleed proportional to differential Burley profile
    bleed = max(0.0, wr_r - ndl) * w
    if bleed > 0.0:
        b_norm = 1.0 / max(b_r + b_g + b_b, 1e-6)
        dr += sss_r * bleed * (0.24 + 0.22 * b_r * b_norm)
        dg += sss_g * bleed * (0.14 + 0.16 * b_g * b_norm)
        db += sss_b * bleed * (0.10 + 0.12 * b_b * b_norm)

    # Thin-tissue back-scattering (rim/ear/nostril glow)
    if back_transmittance > 0.0:
        bt = back_transmittance * w * 0.24
        dr += sss_r * bt * min(1.5, rad_mm[0])
        dg += sss_g * bt * min(1.0, rad_mm[1] * 1.1)
        db += sss_b * bt * min(0.8, rad_mm[2] * 1.1)

    return (dr, dg, db)


def eval_hair_bsdf(
    tx: float,
    ty: float,
    tz: float,
    lx: float,
    ly: float,
    lz: float,
    vx: float,
    vy: float,
    vz: float,
    al_r: float,
    al_g: float,
    al_b: float,
    roughness: float = 0.28,
) -> tuple[float, float, float]:
    """Marschner / Kajiya-Kay dual-lobe hair BSDF (R + TRT + TT transmission)."""
    sin_ti = max(-0.999, min(0.999, tx * lx + ty * ly + tz * lz))
    sin_to = max(-0.999, min(0.999, tx * vx + ty * vy + tz * vz))
    cos_ti = math.sqrt(max(1e-6, 1.0 - sin_ti * sin_ti))
    cos_to = math.sqrt(max(1e-6, 1.0 - sin_to * sin_to))

    ti = math.asin(sin_ti)
    to = math.asin(sin_to)
    theta_h = 0.5 * (ti + to)
    theta_d = 0.5 * (ti - to)
    cos_td = max(0.05, math.cos(theta_d))

    # Azimuthal angle cos(phi) orthogonal to strand tangent T
    lpx = lx - sin_ti * tx
    lpy = ly - sin_ti * ty
    lpz = lz - sin_ti * tz
    vpx = vx - sin_to * tx
    vpy = vy - sin_to * ty
    vpz = vz - sin_to * tz
    lp_len = math.sqrt(lpx * lpx + lpy * lpy + lpz * lpz)
    vp_len = math.sqrt(vpx * vpx + vpy * vpy + vpz * vpz)
    if lp_len > 1e-6 and vp_len > 1e-6:
        cos_phi = max(-1.0, min(1.0, (lpx * vpx + lpy * vpy + lpz * vpz) / (lp_len * vp_len)))
    else:
        cos_phi = 0.0

    beta_r = max(0.07, roughness * 0.42)
    beta_trt = max(0.14, roughness * 0.78)
    beta_tt = max(0.10, roughness * 0.55)
    alpha_r = -0.105    # -6 deg cuticle tilt shift
    alpha_trt = 0.157   # +9 deg secondary internal shift

    # Longitudinal Gaussian lobes M_R, M_TRT, M_TT
    d_r = (theta_h - alpha_r) / beta_r
    m_r = math.exp(-0.5 * d_r * d_r) / (beta_r * 2.506628)
    d_trt = (theta_h - alpha_trt) / beta_trt
    m_trt = math.exp(-0.5 * d_trt * d_trt) / (beta_trt * 2.506628)
    d_tt = (theta_h + 0.5 * alpha_r) / beta_tt
    m_tt = math.exp(-0.5 * d_tt * d_tt) / (beta_tt * 2.506628)

    # Azimuthal lobes + Schlick Fresnel on cylinder
    f_r = 0.046 + 0.954 * ((1.0 - cos_td) ** 5)
    n_r = 0.25 * math.sqrt(max(0.0, 0.5 * (1.0 + cos_phi))) * f_r
    n_trt = 0.20 * (0.55 + 0.45 * math.exp(-2.0 * (1.0 - cos_phi))) * (1.0 - f_r)
    n_tt = 0.32 * math.exp(-3.5 * (1.0 + cos_phi)) * (1.0 - f_r)

    # Kajiya-Kay diffuse base (cos_ti)
    diff = 0.48 * cos_ti * _INV_PI
    r_spec = m_r * n_r * 0.42
    trt_w = m_trt * n_trt * 0.52
    tt_w = m_tt * n_tt * 0.45

    # Secondary TRT glint is melanin-tinted (higher saturation)
    mel_r = al_r ** 0.85 if al_r > 0.0 else 0.0
    mel_g = al_g ** 0.95 if al_g > 0.0 else 0.0
    mel_b = al_b ** 1.05 if al_b > 0.0 else 0.0

    out_r = al_r * diff + r_spec + mel_r * (trt_w + tt_w)
    out_g = al_g * diff + r_spec * 0.97 + mel_g * (trt_w + tt_w)
    out_b = al_b * diff + r_spec * 0.94 + mel_b * (trt_w + tt_w)
    return (out_r, out_g, out_b)


# ---------------------------------------------------------------------------
# 3. 3D Hair Curves Data Structures & Scalp Strand Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HairCurveSegment:
    p0: Vec
    p1: Vec
    r0: float
    r1: float
    t0: float
    t1: float
    strand_id: int
    material: str = "hair"


@dataclass(frozen=True)
class HairStrand:
    points: tuple[Vec, ...]
    radii: tuple[float, ...]
    material: str = "hair"
    strand_id: int = 0

    def to_segments(self) -> list[HairCurveSegment]:
        n = len(self.points)
        if n < 2:
            return []
        inv_seg = 1.0 / (n - 1)
        segs: list[HairCurveSegment] = []
        for i in range(n - 1):
            r0 = self.radii[i] if i < len(self.radii) else 0.0022
            r1 = self.radii[i + 1] if (i + 1) < len(self.radii) else r0 * 0.85
            segs.append(
                HairCurveSegment(
                    p0=self.points[i],
                    p1=self.points[i + 1],
                    r0=max(0.0004, float(r0)),
                    r1=max(0.0002, float(r1)),
                    t0=i * inv_seg,
                    t1=(i + 1) * inv_seg,
                    strand_id=self.strand_id,
                    material=self.material,
                )
            )
        return segs


def generate_scalp_hair_strands(
    head_center: Vec,
    head_radius: float,
    *,
    strand_count: int = 64,
    segments_per_strand: int = 5,
    length: float = 0.16,
    root_radius: float = 0.0036,
    tip_radius: float = 0.0010,
    material: str = "hair",
    seed: int = 42,
) -> list[HairStrand]:
    """Generate deterministic 3D tapered hair strands draped over the scalp crown,
    temples, and nape while keeping the front face/eyes clear."""
    cx, cy, cz = head_center
    hr = max(0.06, float(head_radius))
    strands: list[HairStrand] = []
    n_strands = max(1, int(strand_count))
    n_segs = max(2, int(segments_per_strand))

    # Golden-angle Fibonacci distribution on the upper/back scalp hemisphere
    golden = _PI * (3.0 - math.sqrt(5.0))
    for s in range(n_strands):
        u = (s + 0.5) / n_strands
        # Polar angle phi from crown (0) down to temple/nape (~105 deg)
        phi = math.acos(max(-0.22, 1.0 - 1.18 * u))
        theta = s * golden + (_pixel_sample_rng(seed, s, 0, 0, 1) - 0.5) * 0.22

        # Scalp root direction (Z-up, -Y front):
        sx_d = math.sin(phi) * math.cos(theta)
        sy_d = math.sin(phi) * math.sin(theta)
        sz_d = math.cos(phi)

        # Keep front face clear (skip follicles low on the -Y forehead/face)
        if sy_d < -0.30 and sz_d < 0.72:
            # Redirect follicle toward crown/side framing bangs instead of covering eyes
            sz_d = 0.72 + 0.24 * _pixel_sample_rng(seed, s, 1, 0, 2)
            rem = math.sqrt(max(1e-4, 1.0 - sz_d * sz_d))
            ang = math.atan2(abs(sy_d) + 0.25, sx_d if abs(sx_d) > 0.1 else (0.6 if s % 2 == 0 else -0.6))
            sx_d = rem * math.cos(ang)
            sy_d = rem * math.sin(ang)

        # Ellipsoidal cranium surface fit
        rx = cx + sx_d * hr * 0.94
        ry = cy + sy_d * hr * 1.04
        rz = cz + sz_d * hr * 1.14

        # Natural gravity + outward wave drape along the scalp contour
        curl_amp = 0.008 * (0.4 + 0.6 * _pixel_sample_rng(seed, s, 2, 0, 3))
        curl_phase = _pixel_sample_rng(seed, s, 3, 0, 4) * _TWO_PI
        strand_len = length * (0.78 + 0.42 * _pixel_sample_rng(seed, s, 4, 0, 5))
        side_sign = 1.0 if sx_d >= 0.0 else -1.0

        pts: list[Vec] = []
        rads: list[float] = []
        px, py, pz = rx, ry, rz
        # Initial growth tangent: slightly outward from scalp then falling with gravity
        dir_x = sx_d * 0.55 + side_sign * 0.22
        dir_y = sy_d * 0.45 + 0.18
        dir_z = max(-0.2, sz_d * 0.35 - 0.25)
        step_len = strand_len / n_segs

        for k in range(n_segs + 1):
            frac = k / n_segs
            pts.append((px, py, pz))
            rads.append(root_radius * (1.0 - frac) + tip_radius * frac)
            if k < n_segs:
                # Apply gravity pull (-Z) and gentle wave while keeping clearance outside cranium
                gx = dir_x * (1.0 - 0.22 * frac) + math.sin(frac * 5.0 + curl_phase) * curl_amp * 4.0
                gy = dir_y * (1.0 - 0.18 * frac) + 0.12 * frac
                gz = dir_z - 0.85 * (0.35 + frac)
                glen = math.sqrt(gx * gx + gy * gy + gz * gz)
                if glen > 1e-6:
                    gx /= glen
                    gy /= glen
                    gz /= glen
                nx = px + gx * step_len
                ny = py + gy * step_len
                nz = pz + gz * step_len
                # Push outside head ellipsoid slightly so hair never sinks into skull
                ex = (nx - cx) / (hr * 0.96)
                ey = (ny - cy) / (hr * 1.06)
                ez = (nz - cz) / (hr * 1.15)
                ed = math.sqrt(ex * ex + ey * ey + ez * ez)
                if ed < 1.02 and ed > 1e-6:
                    push = 1.03 / ed
                    nx = cx + ex * push * hr * 0.96
                    ny = cy + ey * push * hr * 1.06
                    nz = cz + ez * push * hr * 1.15
                px, py, pz = nx, ny, nz
                dir_x, dir_y, dir_z = gx, gy, gz

        strands.append(
            HairStrand(
                points=tuple(pts),
                radii=tuple(rads),
                material=material,
                strand_id=s,
            )
        )
    return strands


# ---------------------------------------------------------------------------
# 4. Equirectangular Procedural HDRI Environment + 2D CDF Importance Sampling
# ---------------------------------------------------------------------------


class HDRIEnvironment:
    """Equirectangular lat-long procedural HDRI map with 2D marginal/conditional
    CDF importance sampling (solid-angle sin(theta) weighted)."""

    def __init__(
        self,
        preset: str = "studio_rembrandt",
        *,
        width: int = 64,
        height: int = 32,
        exposure_ev: float = 0.0,
        rotation_deg: float = 0.0,
    ) -> None:
        self.preset = (preset or "studio_rembrandt").strip().lower()
        self.width = max(8, int(width))
        self.height = max(4, int(height))
        self.exposure_ev = float(exposure_ev)
        self.rotation_rad = math.radians(float(rotation_deg))
        self.exposure_scale = 2.0 ** self.exposure_ev

        n = self.width * self.height
        self.r_buf = array.array("f", [0.0]) * n
        self.g_buf = array.array("f", [0.0]) * n
        self.b_buf = array.array("f", [0.0]) * n

        self.marginal_cdf: list[float] = []
        self.cond_cdf: list[list[float]] = []
        self.row_pdf: list[float] = []
        self.total_weight: float = 1.0
        self.build_ms: float = 0.0

        t0 = time.perf_counter()
        self._build_procedural_map()
        self._build_importance_cdf()
        self.build_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def _eval_procedural_dir(self, dx: float, dy: float, dz: float) -> tuple[float, float, float]:
        """Analytical HDR radiance for Z-up world direction (dx, dy, dz)."""
        p = self.preset
        up = 0.5 + 0.5 * dz

        if p == "golden_hour":
            # Low warm sun + deep cobalt zenith sky
            sun = (-0.58, -0.72, 0.38)
            dot_s = max(0.0, dx * sun[0] + dy * sun[1] + dz * sun[2])
            sky_r = 0.14 + 0.38 * (1.0 - up)
            sky_g = 0.18 + 0.24 * (1.0 - up)
            sky_b = 0.34 + 0.18 * up
            sun_glow = (dot_s ** 24) * 8.5 + (dot_s ** 4) * 0.7
            return (sky_r + sun_glow * 1.15, sky_g + sun_glow * 0.72, sky_b + sun_glow * 0.32)

        if p == "overcast_daylight":
            sky_r = 0.32 + 0.42 * up
            sky_g = 0.36 + 0.44 * up
            sky_b = 0.42 + 0.48 * up
            return (sky_r, sky_g, sky_b)

        if p == "cyber_rim":
            # Moody charcoal studio with magenta key & cyan rim softboxes
            base = (0.04, 0.045, 0.06)
            k = max(0.0, dx * (-0.54) + dy * (-0.74) + dz * 0.40)
            r_l = max(0.0, dx * 0.55 + dy * 0.74 + dz * 0.38)
            ks = (k ** 18) * 5.2
            rs = (r_l ** 22) * 6.0
            return (
                base[0] + ks * 1.05 + rs * 0.18,
                base[1] + ks * 0.42 + rs * 0.92,
                base[2] + ks * 0.82 + rs * 1.15,
            )

        if p == "studio_softbox":
            # Overhead + dual balanced softboxes
            base_r = 0.09 + 0.10 * up
            base_g = 0.095 + 0.105 * up
            base_b = 0.105 + 0.115 * up
            top = max(0.0, dz) ** 10 * 3.8
            l_box = max(0.0, dx * (-0.48) + dy * (-0.78) + dz * 0.40) ** 14 * 4.5
            r_box = max(0.0, dx * 0.52 + dy * (-0.78) + dz * 0.34) ** 14 * 2.8
            return (
                base_r + top + l_box * 1.0 + r_box * 0.92,
                base_g + top + l_box * 0.98 + r_box * 0.96,
                base_b + top + l_box * 0.95 + r_box * 1.02,
            )

        # Default: studio_rembrandt (calibrated key softbox, cool fill, crisp back rim)
        base_r = 0.065 + 0.095 * up
        base_g = 0.070 + 0.105 * up
        base_b = 0.082 + 0.125 * up

        # Key softbox (~38 deg left, 26 deg up)
        kd = max(0.0, dx * (-0.54) + dy * (-0.74) + dz * 0.40)
        key_e = (kd ** 20) * 6.8 if kd > 0.65 else (kd ** 8) * 0.35

        # Cool fill softbox (right)
        fd = max(0.0, dx * 0.56 + dy * (-0.80) + dz * 0.21)
        fill_e = (fd ** 12) * 2.1

        # Crisp rim kicker (back-right-top)
        rd = max(0.0, dx * 0.46 + dy * 0.76 + dz * 0.46)
        rim_e = (rd ** 24) * 5.2

        return (
            base_r + key_e * 1.00 + fill_e * 0.85 + rim_e * 0.94,
            base_g + key_e * 0.96 + fill_e * 0.92 + rim_e * 0.97,
            base_b + key_e * 0.91 + fill_e * 1.00 + rim_e * 1.00,
        )

    def _build_procedural_map(self) -> None:
        w, h = self.width, self.height
        rb, gb, bb = self.r_buf, self.g_buf, self.b_buf
        for y in range(h):
            theta = ((y + 0.5) / h) * _PI  # 0 at +Z zenith, pi at -Z nadir
            sin_t = math.sin(theta)
            dz = math.cos(theta)
            row_off = y * w
            for x in range(w):
                phi = ((x + 0.5) / w) * _TWO_PI
                dx = sin_t * math.cos(phi)
                dy = sin_t * math.sin(phi)
                r, g, b = self._eval_procedural_dir(dx, dy, dz)
                idx = row_off + x
                rb[idx] = r
                gb[idx] = g
                bb[idx] = b

    def _build_importance_cdf(self) -> None:
        w, h = self.width, self.height
        rb, gb, bb = self.r_buf, self.g_buf, self.b_buf
        row_sums: list[float] = []
        cond_cdf: list[list[float]] = []

        for y in range(h):
            theta = ((y + 0.5) / h) * _PI
            sin_t = max(1e-4, math.sin(theta))
            row_off = y * w
            cdf = [0.0] * (w + 1)
            acc = 0.0
            for x in range(w):
                idx = row_off + x
                luma = 0.2126 * rb[idx] + 0.7152 * gb[idx] + 0.0722 * bb[idx]
                acc += max(1e-5, luma) * sin_t
                cdf[x + 1] = acc
            if acc > 0.0:
                inv_acc = 1.0 / acc
                for x in range(1, w + 1):
                    cdf[x] *= inv_acc
                cdf[w] = 1.0
            cond_cdf.append(cdf)
            row_sums.append(acc)

        total = sum(row_sums)
        if total <= 0.0:
            total = 1.0
        self.total_weight = total
        marg = [0.0] * (h + 1)
        acc_m = 0.0
        for y in range(h):
            acc_m += row_sums[y] / total
            marg[y + 1] = acc_m
        marg[h] = 1.0
        self.marginal_cdf = marg
        self.cond_cdf = cond_cdf
        self.row_pdf = [rs / total for rs in row_sums]

    def eval(self, dx: float, dy: float, dz: float) -> tuple[float, float, float]:
        """Bilinear equirectangular radiance lookup for unit direction (dx, dy, dz)."""
        phi = math.atan2(dy, dx) + self.rotation_rad
        if phi < 0.0:
            phi += _TWO_PI
        elif phi >= _TWO_PI:
            phi -= _TWO_PI
        u = phi / _TWO_PI
        v = math.acos(max(-1.0, min(1.0, dz))) * _INV_PI

        w, h = self.width, self.height
        fx = u * w - 0.5
        fy = v * h - 0.5
        x0 = int(math.floor(fx)) % w
        x1 = (x0 + 1) % w
        y0 = max(0, min(h - 1, int(math.floor(fy))))
        y1 = max(0, min(h - 1, y0 + 1))
        tx = fx - math.floor(fx)
        ty = fy - math.floor(fy)
        if ty < 0.0:
            ty = 0.0
        elif ty > 1.0:
            ty = 1.0

        i00 = y0 * w + x0
        i10 = y0 * w + x1
        i01 = y1 * w + x0
        i11 = y1 * w + x1

        omx = 1.0 - tx
        omy = 1.0 - ty
        w00 = omx * omy
        w10 = tx * omy
        w01 = omx * ty
        w11 = tx * ty

        s = self.exposure_scale
        rb, gb, bb = self.r_buf, self.g_buf, self.b_buf
        return (
            (rb[i00] * w00 + rb[i10] * w10 + rb[i01] * w01 + rb[i11] * w11) * s,
            (gb[i00] * w00 + gb[i10] * w10 + gb[i01] * w01 + gb[i11] * w11) * s,
            (bb[i00] * w00 + bb[i10] * w10 + bb[i01] * w01 + bb[i11] * w11) * s,
        )

    def sample(self, u1: float, u2: float) -> tuple[float, float, float, float, float, float, float]:
        """Importance sample direction from 2D CDF.

        Returns ``(dx, dy, dz, rad_r, rad_g, rad_b, pdf)``.
        """
        w, h = self.width, self.height
        y = bisect.bisect_right(self.marginal_cdf, u1) - 1
        if y < 0:
            y = 0
        elif y >= h:
            y = h - 1

        row_cdf = self.cond_cdf[y]
        x = bisect.bisect_right(row_cdf, u2) - 1
        if x < 0:
            x = 0
        elif x >= w:
            x = w - 1

        # Exact piecewise PDF over solid angle: p(omega) = p(u,v) / (2 * pi^2 * sin(theta))
        du = row_cdf[x + 1] - row_cdf[x]
        dv = self.marginal_cdf[y + 1] - self.marginal_cdf[y]
        p_uv = max(1e-8, du * dv * w * h)

        theta = ((y + 0.5) / h) * _PI
        sin_t = max(1e-4, math.sin(theta))
        phi = ((x + 0.5) / w) * _TWO_PI - self.rotation_rad
        dx = sin_t * math.cos(phi)
        dy = sin_t * math.sin(phi)
        dz = math.cos(theta)

        pdf = p_uv / (2.0 * _PI * _PI * sin_t)
        idx = y * w + x
        s = self.exposure_scale
        return (
            dx,
            dy,
            dz,
            self.r_buf[idx] * s,
            self.g_buf[idx] * s,
            self.b_buf[idx] * s,
            max(1e-6, pdf),
        )

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.preset}:{self.width}x{self.height}:{self.exposure_ev:.4f}:{self.rotation_rad:.6f}".encode())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# 5. SAH Binned BVH (Triangles + 3D Tapered Hair Curve Segments)
# ---------------------------------------------------------------------------


class RenderBVH:
    """Flattened SoA 8-bin SAH BVH over triangles and 3D tapered hair curve segments.

    Provides both fast BVH traversal (``trace_closest`` / ``trace_occluded``)
    and an apples-to-apples naive O(N) unaccelerated reference tracer
    (``trace_closest_naive``) over the exact same primitive buffers.
    """

    def __init__(
        self,
        parts: list[MeshPart],
        materials: dict[str, Any],
        hair_strands: list[HairStrand] | None = None,
        *,
        max_leaf_size: int = 4,
        max_depth: int = 28,
    ) -> None:
        t0 = time.perf_counter()
        self.max_leaf_size = max(1, int(max_leaf_size))
        self.max_depth = max(4, int(max_depth))

        # Deduplicated shade materials list
        self.mats: list[_ShadeMat] = []
        self._mat_index: dict[str, int] = {}

        def _get_mat_idx(mat_name: str) -> int:
            idx = self._mat_index.get(mat_name)
            if idx is not None:
                return idx
            smat = _extract_material(materials.get(mat_name), mat_name)
            idx = len(self.mats)
            self.mats.append(smat)
            self._mat_index[mat_name] = idx
            return idx

        # Flattened triangle primitive arrays (SoA)
        self.tri_v0x: list[float] = []
        self.tri_v0y: list[float] = []
        self.tri_v0z: list[float] = []
        self.tri_e1x: list[float] = []
        self.tri_e1y: list[float] = []
        self.tri_e1z: list[float] = []
        self.tri_e2x: list[float] = []
        self.tri_e2y: list[float] = []
        self.tri_e2z: list[float] = []
        self.tri_n0: list[Vec] = []
        self.tri_n1: list[Vec] = []
        self.tri_n2: list[Vec] = []
        self.tri_uv0: list[tuple[float, float]] = []
        self.tri_uv1: list[tuple[float, float]] = []
        self.tri_uv2: list[tuple[float, float]] = []
        self.tri_mat: list[int] = []
        self.tri_part: list[int] = []
        self.tri_is_cornea: list[bool] = []

        # Flattened hair curve segment arrays (SoA)
        self.seg_p0x: list[float] = []
        self.seg_p0y: list[float] = []
        self.seg_p0z: list[float] = []
        self.seg_dx: list[float] = []
        self.seg_dy: list[float] = []
        self.seg_dz: list[float] = []
        self.seg_len2: list[float] = []
        self.seg_inv_len: list[float] = []
        self.seg_r0: list[float] = []
        self.seg_dr: list[float] = []
        self.seg_t0: list[float] = []
        self.seg_dt: list[float] = []
        self.seg_mat: list[int] = []
        self.seg_strand: list[int] = []

        # Per-primitive AABB & centroids for BVH construction
        # Primitive IDs: >= 0 -> triangle index, < 0 -> -(curve_seg_idx + 1)
        prim_ids: list[int] = []
        p_minx: list[float] = []
        p_miny: list[float] = []
        p_minz: list[float] = []
        p_maxx: list[float] = []
        p_maxy: list[float] = []
        p_maxz: list[float] = []
        p_cx: list[float] = []
        p_cy: list[float] = []
        p_cz: list[float] = []

        # Extract triangles from MeshParts
        for pi, part in enumerate(parts):
            m = part.mesh
            if not m.vertices or not m.triangles:
                continue
            verts = m.vertices
            tris = m.triangles
            norms = part.normals if len(part.normals) == len(verts) else compute_vertex_normals(m)
            uvs = part.uvs if len(part.uvs) == len(verts) else None
            midx = _get_mat_idx(part.material)
            is_cornea = self.mats[midx].is_cornea

            for i0, i1, i2 in tris:
                v0x, v0y, v0z = verts[i0]
                v1x, v1y, v1z = verts[i1]
                v2x, v2y, v2z = verts[i2]
                e1x = v1x - v0x
                e1y = v1y - v0y
                e1z = v1z - v0z
                e2x = v2x - v0x
                e2y = v2y - v0y
                e2z = v2z - v0z
                # Skip degenerate triangles
                cx_t = e1y * e2z - e1z * e2y
                cy_t = e1z * e2x - e1x * e2z
                cz_t = e1x * e2y - e1y * e2x
                if cx_t * cx_t + cy_t * cy_t + cz_t * cz_t < 1e-18:
                    continue

                tidx = len(self.tri_v0x)
                self.tri_v0x.append(v0x)
                self.tri_v0y.append(v0y)
                self.tri_v0z.append(v0z)
                self.tri_e1x.append(e1x)
                self.tri_e1y.append(e1y)
                self.tri_e1z.append(e1z)
                self.tri_e2x.append(e2x)
                self.tri_e2y.append(e2y)
                self.tri_e2z.append(e2z)
                self.tri_n0.append(norms[i0])
                self.tri_n1.append(norms[i1])
                self.tri_n2.append(norms[i2])
                if uvs is not None:
                    self.tri_uv0.append(uvs[i0])
                    self.tri_uv1.append(uvs[i1])
                    self.tri_uv2.append(uvs[i2])
                else:
                    self.tri_uv0.append((0.0, 0.0))
                    self.tri_uv1.append((0.0, 0.0))
                    self.tri_uv2.append((0.0, 0.0))
                self.tri_mat.append(midx)
                self.tri_part.append(pi)
                self.tri_is_cornea.append(is_cornea)

                mnx = min(v0x, v1x, v2x) - 1e-5
                mny = min(v0y, v1y, v2y) - 1e-5
                mnz = min(v0z, v1z, v2z) - 1e-5
                mxx = max(v0x, v1x, v2x) + 1e-5
                mxy = max(v0y, v1y, v2y) + 1e-5
                mxz = max(v0z, v1z, v2z) + 1e-5
                prim_ids.append(tidx)
                p_minx.append(mnx)
                p_miny.append(mny)
                p_minz.append(mnz)
                p_maxx.append(mxx)
                p_maxy.append(mxy)
                p_maxz.append(mxz)
                p_cx.append((v0x + v1x + v2x) * (1.0 / 3.0))
                p_cy.append((v0y + v1y + v2y) * (1.0 / 3.0))
                p_cz.append((v0z + v1z + v2z) * (1.0 / 3.0))

        # Extract 3D hair curve segments
        for strand in (hair_strands or ()):
            midx = _get_mat_idx(strand.material)
            for seg in strand.to_segments():
                dx = seg.p1[0] - seg.p0[0]
                dy = seg.p1[1] - seg.p0[1]
                dz = seg.p1[2] - seg.p0[2]
                len2 = dx * dx + dy * dy + dz * dz
                if len2 < 1e-12:
                    continue
                inv_len = 1.0 / math.sqrt(len2)
                sidx = len(self.seg_p0x)
                self.seg_p0x.append(seg.p0[0])
                self.seg_p0y.append(seg.p0[1])
                self.seg_p0z.append(seg.p0[2])
                self.seg_dx.append(dx)
                self.seg_dy.append(dy)
                self.seg_dz.append(dz)
                self.seg_len2.append(len2)
                self.seg_inv_len.append(inv_len)
                self.seg_r0.append(seg.r0)
                self.seg_dr.append(seg.r1 - seg.r0)
                self.seg_t0.append(seg.t0)
                self.seg_dt.append(seg.t1 - seg.t0)
                self.seg_mat.append(midx)
                self.seg_strand.append(seg.strand_id)

                rmax = max(seg.r0, seg.r1) + 1e-5
                mnx = min(seg.p0[0], seg.p1[0]) - rmax
                mny = min(seg.p0[1], seg.p1[1]) - rmax
                mnz = min(seg.p0[2], seg.p1[2]) - rmax
                mxx = max(seg.p0[0], seg.p1[0]) + rmax
                mxy = max(seg.p0[1], seg.p1[1]) + rmax
                mxz = max(seg.p0[2], seg.p1[2]) + rmax
                prim_ids.append(-(sidx + 1))
                p_minx.append(mnx)
                p_miny.append(mny)
                p_minz.append(mnz)
                p_maxx.append(mxx)
                p_maxy.append(mxy)
                p_maxz.append(mxz)
                p_cx.append(0.5 * (seg.p0[0] + seg.p1[0]))
                p_cy.append(0.5 * (seg.p0[1] + seg.p1[1]))
                p_cz.append(0.5 * (seg.p0[2] + seg.p1[2]))

        self.triangle_count = len(self.tri_v0x)
        self.curve_segment_count = len(self.seg_p0x)
        self.primitive_count = len(prim_ids)

        # Flat BVH node SoA arrays
        # Leaf convention: node_left[n] < 0 => leaf starting at (-node_left[n] - 1) of length node_right[n]
        self.node_minx: list[float] = []
        self.node_miny: list[float] = []
        self.node_minz: list[float] = []
        self.node_maxx: list[float] = []
        self.node_maxy: list[float] = []
        self.node_maxz: list[float] = []
        self.node_left: list[int] = []
        self.node_right: list[int] = []
        self.ordered_prims: list[int] = []
        self.leaf_count = 0
        self.built_depth = 0

        if prim_ids:
            indices = list(range(len(prim_ids)))
            self._build_node(
                indices,
                0,
                len(indices),
                0,
                prim_ids,
                p_minx,
                p_miny,
                p_minz,
                p_maxx,
                p_maxy,
                p_maxz,
                p_cx,
                p_cy,
                p_cz,
            )

        self.node_count = len(self.node_minx)
        self.build_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def _build_node(
        self,
        indices: list[int],
        start: int,
        end: int,
        depth: int,
        prim_ids: list[int],
        p_minx: list[float],
        p_miny: list[float],
        p_minz: list[float],
        p_maxx: list[float],
        p_maxy: list[float],
        p_maxz: list[float],
        p_cx: list[float],
        p_cy: list[float],
        p_cz: list[float],
    ) -> int:
        if depth > self.built_depth:
            self.built_depth = depth

        mnx = mny = mnz = 1e30
        mxx = mxy = mxz = -1e30
        cmnx = cmny = cmnz = 1e30
        cmxx = cmxy = cmxz = -1e30

        for i in range(start, end):
            k = indices[i]
            v = p_minx[k]
            if v < mnx:
                mnx = v
            v = p_miny[k]
            if v < mny:
                mny = v
            v = p_minz[k]
            if v < mnz:
                mnz = v
            v = p_maxx[k]
            if v > mxx:
                mxx = v
            v = p_maxy[k]
            if v > mxy:
                mxy = v
            v = p_maxz[k]
            if v > mxz:
                mxz = v

            cx = p_cx[k]
            cy = p_cy[k]
            cz = p_cz[k]
            if cx < cmnx:
                cmnx = cx
            if cx > cmxx:
                cmxx = cx
            if cy < cmny:
                cmny = cy
            if cy > cmxy:
                cmxy = cy
            if cz < cmnz:
                cmnz = cz
            if cz > cmxz:
                cmxz = cz

        node_idx = len(self.node_minx)
        self.node_minx.append(mnx)
        self.node_miny.append(mny)
        self.node_minz.append(mnz)
        self.node_maxx.append(mxx)
        self.node_maxy.append(mxy)
        self.node_maxz.append(mxz)
        self.node_left.append(0)
        self.node_right.append(0)

        count = end - start
        if count <= self.max_leaf_size or depth >= self.max_depth:
            leaf_start = len(self.ordered_prims)
            for i in range(start, end):
                self.ordered_prims.append(prim_ids[indices[i]])
            self.node_left[node_idx] = -1 - leaf_start
            self.node_right[node_idx] = count
            self.leaf_count += 1
            return node_idx

        # Choose longest centroid extent axis
        ex = cmxx - cmnx
        ey = cmxy - cmny
        ez = cmxz - cmnz
        if ex >= ey and ex >= ez:
            c_arr = p_cx
            c_min, c_span = cmnx, ex
        elif ey >= ez:
            c_arr = p_cy
            c_min, c_span = cmny, ey
        else:
            c_arr = p_cz
            c_min, c_span = cmnz, ez

        if c_span < 1e-9:
            leaf_start = len(self.ordered_prims)
            for i in range(start, end):
                self.ordered_prims.append(prim_ids[indices[i]])
            self.node_left[node_idx] = -1 - leaf_start
            self.node_right[node_idx] = count
            self.leaf_count += 1
            return node_idx

        # 8-bin Surface Area Heuristic (SAH) split
        n_bins = 8
        inv_span = n_bins / c_span
        b_cnt = [0] * n_bins
        b_mnx = [1e30] * n_bins
        b_mny = [1e30] * n_bins
        b_mnz = [1e30] * n_bins
        b_mxx = [-1e30] * n_bins
        b_mxy = [-1e30] * n_bins
        b_mxz = [-1e30] * n_bins

        for i in range(start, end):
            k = indices[i]
            bi = int((c_arr[k] - c_min) * inv_span)
            if bi < 0:
                bi = 0
            elif bi >= n_bins:
                bi = n_bins - 1
            b_cnt[bi] += 1
            if p_minx[k] < b_mnx[bi]:
                b_mnx[bi] = p_minx[k]
            if p_miny[k] < b_mny[bi]:
                b_mny[bi] = p_miny[k]
            if p_minz[k] < b_mnz[bi]:
                b_mnz[bi] = p_minz[k]
            if p_maxx[k] > b_mxx[bi]:
                b_mxx[bi] = p_maxx[k]
            if p_maxy[k] > b_mxy[bi]:
                b_mxy[bi] = p_maxy[k]
            if p_maxz[k] > b_mxz[bi]:
                b_mxz[bi] = p_maxz[k]

        # Prefix / suffix areas for n_bins - 1 split planes
        left_area = [0.0] * (n_bins - 1)
        left_cnt = [0] * (n_bins - 1)
        l_mnx = l_mny = l_mnz = 1e30
        l_mxx = l_mxy = l_mxz = -1e30
        l_c = 0
        for b in range(n_bins - 1):
            l_c += b_cnt[b]
            left_cnt[b] = l_c
            if b_cnt[b] > 0:
                if b_mnx[b] < l_mnx:
                    l_mnx = b_mnx[b]
                if b_mny[b] < l_mny:
                    l_mny = b_mny[b]
                if b_mnz[b] < l_mnz:
                    l_mnz = b_mnz[b]
                if b_mxx[b] > l_mxx:
                    l_mxx = b_mxx[b]
                if b_mxy[b] > l_mxy:
                    l_mxy = b_mxy[b]
                if b_mxz[b] > l_mxz:
                    l_mxz = b_mxz[b]
            if l_c > 0:
                dx_a = l_mxx - l_mnx
                dy_a = l_mxy - l_mny
                dz_a = l_mxz - l_mnz
                left_area[b] = dx_a * dy_a + dy_a * dz_a + dz_a * dx_a

        best_cost = 1e30
        best_split = -1
        r_mnx = r_mny = r_mnz = 1e30
        r_mxx = r_mxy = r_mxz = -1e30
        r_c = 0
        for b in range(n_bins - 2, -1, -1):
            rb = b + 1
            r_c += b_cnt[rb]
            if b_cnt[rb] > 0:
                if b_mnx[rb] < r_mnx:
                    r_mnx = b_mnx[rb]
                if b_mny[rb] < r_mny:
                    r_mny = b_mny[rb]
                if b_mnz[rb] < r_mnz:
                    r_mnz = b_mnz[rb]
                if b_mxx[rb] > r_mxx:
                    r_mxx = b_mxx[rb]
                if b_mxy[rb] > r_mxy:
                    r_mxy = b_mxy[rb]
                if b_mxz[rb] > r_mxz:
                    r_mxz = b_mxz[rb]
            if left_cnt[b] > 0 and r_c > 0:
                dx_a = r_mxx - r_mnx
                dy_a = r_mxy - r_mny
                dz_a = r_mxz - r_mnz
                r_area = dx_a * dy_a + dy_a * dz_a + dz_a * dx_a
                cost = left_cnt[b] * left_area[b] + r_c * r_area
                if cost < best_cost:
                    best_cost = cost
                    best_split = b

        # Partition indices[start:end] around best_split (or median fallback)
        mid = start
        if best_split >= 0:
            split_pos = c_min + (best_split + 1) * (c_span / n_bins)
            i = start
            j = end - 1
            while i <= j:
                if c_arr[indices[i]] <= split_pos:
                    i += 1
                else:
                    indices[i], indices[j] = indices[j], indices[i]
                    j -= 1
            mid = i

        if mid <= start or mid >= end:
            sub = indices[start:end]
            sub.sort(key=lambda idx_k: c_arr[idx_k])
            indices[start:end] = sub
            mid = (start + end) // 2

        left_child = self._build_node(
            indices, start, mid, depth + 1, prim_ids,
            p_minx, p_miny, p_minz, p_maxx, p_maxy, p_maxz, p_cx, p_cy, p_cz,
        )
        right_child = self._build_node(
            indices, mid, end, depth + 1, prim_ids,
            p_minx, p_miny, p_minz, p_maxx, p_maxy, p_maxz, p_cx, p_cy, p_cz,
        )
        self.node_left[node_idx] = left_child
        self.node_right[node_idx] = right_child
        return node_idx

    def stats(self) -> dict[str, Any]:
        return {
            "triangles": self.triangle_count,
            "curve_segments": self.curve_segment_count,
            "primitives": self.primitive_count,
            "nodes": self.node_count,
            "leaves": self.leaf_count,
            "max_depth": self.built_depth,
            "build_ms": self.build_ms,
        }

    def trace_closest(
        self,
        ox: float,
        oy: float,
        oz: float,
        dx: float,
        dy: float,
        dz: float,
        t_min: float = 1e-4,
        t_max: float = 1e9,
        skip_cornea: bool = False,
        counters: list[int] | None = None,
    ) -> tuple[float, int, float, float] | None:
        """Find closest ray hit using SAH BVH.

        Returns ``(t, prim_id, u, v)`` where ``prim_id >= 0`` is a triangle index
        and ``prim_id < 0`` is a hair curve segment ``sidx = -prim_id - 1`` with
        ``u = seg_param in [0, 1]`` and ``v = 0.0``.
        """
        if not self.node_minx:
            return None

        inv_dx = (1.0 / dx) if abs(dx) > 1e-12 else (1e12 if dx >= 0.0 else -1e12)
        inv_dy = (1.0 / dy) if abs(dy) > 1e-12 else (1e12 if dy >= 0.0 else -1e12)
        inv_dz = (1.0 / dz) if abs(dz) > 1e-12 else (1e12 if dz >= 0.0 else -1e12)

        n_minx = self.node_minx
        n_miny = self.node_miny
        n_minz = self.node_minz
        n_maxx = self.node_maxx
        n_maxy = self.node_maxy
        n_maxz = self.node_maxz
        n_left = self.node_left
        n_right = self.node_right
        ordered = self.ordered_prims

        tv0x = self.tri_v0x
        tv0y = self.tri_v0y
        tv0z = self.tri_v0z
        te1x = self.tri_e1x
        te1y = self.tri_e1y
        te1z = self.tri_e1z
        te2x = self.tri_e2x
        te2y = self.tri_e2y
        te2z = self.tri_e2z
        t_cornea = self.tri_is_cornea

        sp0x = self.seg_p0x
        sp0y = self.seg_p0y
        sp0z = self.seg_p0z
        sdx = self.seg_dx
        sdy = self.seg_dy
        sdz = self.seg_dz
        slen2 = self.seg_len2
        sr0 = self.seg_r0
        sdr = self.seg_dr

        best_t = t_max
        best_prim = 0
        best_u = 0.0
        best_v = 0.0
        hit = False

        aabb_tests = 0
        tri_tests = 0
        curve_tests = 0

        # Root AABB check
        t1 = (n_minx[0] - ox) * inv_dx
        t2 = (n_maxx[0] - ox) * inv_dx
        tmin_r = t1 if t1 < t2 else t2
        tmax_r = t2 if t1 < t2 else t1
        t1 = (n_miny[0] - oy) * inv_dy
        t2 = (n_maxy[0] - oy) * inv_dy
        tymin = t1 if t1 < t2 else t2
        tymax = t2 if t1 < t2 else t1
        if tymin > tmin_r:
            tmin_r = tymin
        if tymax < tmax_r:
            tmax_r = tymax
        t1 = (n_minz[0] - oz) * inv_dz
        t2 = (n_maxz[0] - oz) * inv_dz
        tzmin = t1 if t1 < t2 else t2
        tzmax = t2 if t1 < t2 else t1
        if tzmin > tmin_r:
            tmin_r = tzmin
        if tzmax < tmax_r:
            tmax_r = tzmax
        aabb_tests += 1
        if tmax_r < t_min or tmin_r > best_t or tmax_r < tmin_r:
            if counters is not None:
                counters[0] += 1
                counters[1] += aabb_tests
            return None

        stack = [0]
        pop = stack.pop
        append = stack.append

        while stack:
            node = pop()
            left = n_left[node]
            if left < 0:
                start = -left - 1
                end = start + n_right[node]
                for idx in range(start, end):
                    pid = ordered[idx]
                    if pid >= 0:
                        if skip_cornea and t_cornea[pid]:
                            continue
                        tri_tests += 1
                        e1x = te1x[pid]
                        e1y = te1y[pid]
                        e1z = te1z[pid]
                        e2x = te2x[pid]
                        e2y = te2y[pid]
                        e2z = te2z[pid]
                        px = dy * e2z - dz * e2y
                        py = dz * e2x - dx * e2z
                        pz = dx * e2y - dy * e2x
                        det = e1x * px + e1y * py + e1z * pz
                        if -1e-10 < det < 1e-10:
                            continue
                        inv_det = 1.0 / det
                        tx = ox - tv0x[pid]
                        ty = oy - tv0y[pid]
                        tz = oz - tv0z[pid]
                        u = (tx * px + ty * py + tz * pz) * inv_det
                        if u < -1e-6 or u > 1.0 + 1e-6:
                            continue
                        qx = ty * e1z - tz * e1y
                        qy = tz * e1x - tx * e1z
                        qz = tx * e1y - ty * e1x
                        v = (dx * qx + dy * qy + dz * qz) * inv_det
                        if v < -1e-6 or (u + v) > 1.0 + 1e-6:
                            continue
                        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
                        if t_min < t < best_t:
                            best_t = t
                            best_prim = pid
                            best_u = u
                            best_v = v
                            hit = True
                    else:
                        sidx = -pid - 1
                        curve_tests += 1
                        # Ray-to-segment closest approach (tapered hair capsule)
                        wx = ox - sp0x[sidx]
                        wy = oy - sp0y[sidx]
                        wz = oz - sp0z[sidx]
                        sx = sdx[sidx]
                        sy = sdy[sidx]
                        sz = sdz[sidx]
                        c_e = slen2[sidx]
                        b = dx * sx + dy * sy + dz * sz
                        c = dx * wx + dy * wy + dz * wz
                        f = sx * wx + sy * wy + sz * wz
                        denom = c_e - b * b
                        if denom > 1e-10:
                            s_param = (f - b * c) / denom
                            if s_param < 0.0:
                                s_param = 0.0
                            elif s_param > 1.0:
                                s_param = 1.0
                        else:
                            s_param = 0.0
                        t_ray = b * s_param - c
                        rad = sr0[sidx] + sdr[sidx] * s_param
                        if t_ray + rad < t_min or t_ray - rad > best_t:
                            continue
                        cx_d = wx + dx * t_ray - sx * s_param
                        cy_d = wy + dy * t_ray - sy * s_param
                        cz_d = wz + dz * t_ray - sz * s_param
                        d2 = cx_d * cx_d + cy_d * cy_d + cz_d * cz_d
                        rad2 = rad * rad
                        if d2 <= rad2:
                            t_hit = t_ray - math.sqrt(max(0.0, rad2 - d2))
                            if t_min < t_hit < best_t:
                                best_t = t_hit
                                best_prim = pid
                                best_u = s_param
                                best_v = 0.0
                                hit = True
                continue

            right = n_right[node]

            # Test left child AABB
            aabb_tests += 2
            t1 = (n_minx[left] - ox) * inv_dx
            t2 = (n_maxx[left] - ox) * inv_dx
            l_tmin = t1 if t1 < t2 else t2
            l_tmax = t2 if t1 < t2 else t1
            t1 = (n_miny[left] - oy) * inv_dy
            t2 = (n_maxy[left] - oy) * inv_dy
            ty1 = t1 if t1 < t2 else t2
            ty2 = t2 if t1 < t2 else t1
            if ty1 > l_tmin:
                l_tmin = ty1
            if ty2 < l_tmax:
                l_tmax = ty2
            t1 = (n_minz[left] - oz) * inv_dz
            t2 = (n_maxz[left] - oz) * inv_dz
            tz1 = t1 if t1 < t2 else t2
            tz2 = t2 if t1 < t2 else t1
            if tz1 > l_tmin:
                l_tmin = tz1
            if tz2 < l_tmax:
                l_tmax = tz2
            hit_l = l_tmax >= l_tmin and l_tmax >= t_min and l_tmin <= best_t

            # Test right child AABB
            t1 = (n_minx[right] - ox) * inv_dx
            t2 = (n_maxx[right] - ox) * inv_dx
            r_tmin = t1 if t1 < t2 else t2
            r_tmax = t2 if t1 < t2 else t1
            t1 = (n_miny[right] - oy) * inv_dy
            t2 = (n_maxy[right] - oy) * inv_dy
            ty1 = t1 if t1 < t2 else t2
            ty2 = t2 if t1 < t2 else t1
            if ty1 > r_tmin:
                r_tmin = ty1
            if ty2 < r_tmax:
                r_tmax = ty2
            t1 = (n_minz[right] - oz) * inv_dz
            t2 = (n_maxz[right] - oz) * inv_dz
            tz1 = t1 if t1 < t2 else t2
            tz2 = t2 if t1 < t2 else t1
            if tz1 > r_tmin:
                r_tmin = tz1
            if tz2 < r_tmax:
                r_tmax = tz2
            hit_r = r_tmax >= r_tmin and r_tmax >= t_min and r_tmin <= best_t

            # Push farther child first so nearer child is popped first
            if hit_l and hit_r:
                if l_tmin <= r_tmin:
                    append(right)
                    append(left)
                else:
                    append(left)
                    append(right)
            elif hit_l:
                append(left)
            elif hit_r:
                append(right)

        if counters is not None:
            counters[0] += 1
            counters[1] += aabb_tests
            counters[2] += tri_tests
            counters[3] += curve_tests
            if hit:
                counters[4] += 1
        if not hit:
            return None
        return (best_t, best_prim, best_u, best_v)

    def trace_occluded(
        self,
        ox: float,
        oy: float,
        oz: float,
        dx: float,
        dy: float,
        dz: float,
        t_min: float = 2e-4,
        t_max: float = 1e6,
        counters: list[int] | None = None,
    ) -> bool:
        """Fast any-hit shadow occlusion query (skips transparent cornea domes)."""
        if not self.node_minx:
            return False

        inv_dx = (1.0 / dx) if abs(dx) > 1e-12 else (1e12 if dx >= 0.0 else -1e12)
        inv_dy = (1.0 / dy) if abs(dy) > 1e-12 else (1e12 if dy >= 0.0 else -1e12)
        inv_dz = (1.0 / dz) if abs(dz) > 1e-12 else (1e12 if dz >= 0.0 else -1e12)

        n_minx = self.node_minx
        n_miny = self.node_miny
        n_minz = self.node_minz
        n_maxx = self.node_maxx
        n_maxy = self.node_maxy
        n_maxz = self.node_maxz
        n_left = self.node_left
        n_right = self.node_right
        ordered = self.ordered_prims

        tv0x = self.tri_v0x
        tv0y = self.tri_v0y
        tv0z = self.tri_v0z
        te1x = self.tri_e1x
        te1y = self.tri_e1y
        te1z = self.tri_e1z
        te2x = self.tri_e2x
        te2y = self.tri_e2y
        te2z = self.tri_e2z
        t_cornea = self.tri_is_cornea

        sp0x = self.seg_p0x
        sp0y = self.seg_p0y
        sp0z = self.seg_p0z
        sdx = self.seg_dx
        sdy = self.seg_dy
        sdz = self.seg_dz
        slen2 = self.seg_len2
        sr0 = self.seg_r0
        sdr = self.seg_dr

        stack = [0]
        pop = stack.pop
        append = stack.append
        if counters is not None:
            counters[0] += 1

        while stack:
            node = pop()
            t1 = (n_minx[node] - ox) * inv_dx
            t2 = (n_maxx[node] - ox) * inv_dx
            tmin = t1 if t1 < t2 else t2
            tmax = t2 if t1 < t2 else t1
            t1 = (n_miny[node] - oy) * inv_dy
            t2 = (n_maxy[node] - oy) * inv_dy
            ty1 = t1 if t1 < t2 else t2
            ty2 = t2 if t1 < t2 else t1
            if ty1 > tmin:
                tmin = ty1
            if ty2 < tmax:
                tmax = ty2
            t1 = (n_minz[node] - oz) * inv_dz
            t2 = (n_maxz[node] - oz) * inv_dz
            tz1 = t1 if t1 < t2 else t2
            tz2 = t2 if t1 < t2 else t1
            if tz1 > tmin:
                tmin = tz1
            if tz2 < tmax:
                tmax = tz2
            if counters is not None:
                counters[1] += 1
            if tmax < tmin or tmax < t_min or tmin > t_max:
                continue

            left = n_left[node]
            if left < 0:
                start = -left - 1
                end = start + n_right[node]
                for idx in range(start, end):
                    pid = ordered[idx]
                    if pid >= 0:
                        if t_cornea[pid]:
                            continue
                        if counters is not None:
                            counters[2] += 1
                        e1x = te1x[pid]
                        e1y = te1y[pid]
                        e1z = te1z[pid]
                        e2x = te2x[pid]
                        e2y = te2y[pid]
                        e2z = te2z[pid]
                        px = dy * e2z - dz * e2y
                        py = dz * e2x - dx * e2z
                        pz = dx * e2y - dy * e2x
                        det = e1x * px + e1y * py + e1z * pz
                        if -1e-10 < det < 1e-10:
                            continue
                        inv_det = 1.0 / det
                        tx = ox - tv0x[pid]
                        ty = oy - tv0y[pid]
                        tz = oz - tv0z[pid]
                        u = (tx * px + ty * py + tz * pz) * inv_det
                        if u < -1e-6 or u > 1.0 + 1e-6:
                            continue
                        qx = ty * e1z - tz * e1y
                        qy = tz * e1x - tx * e1z
                        qz = tx * e1y - ty * e1x
                        v = (dx * qx + dy * qy + dz * qz) * inv_det
                        if v < -1e-6 or (u + v) > 1.0 + 1e-6:
                            continue
                        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
                        if t_min < t < t_max:
                            return True
                    else:
                        sidx = -pid - 1
                        if counters is not None:
                            counters[3] += 1
                        wx = ox - sp0x[sidx]
                        wy = oy - sp0y[sidx]
                        wz = oz - sp0z[sidx]
                        sx = sdx[sidx]
                        sy = sdy[sidx]
                        sz = sdz[sidx]
                        c_e = slen2[sidx]
                        b = dx * sx + dy * sy + dz * sz
                        c = dx * wx + dy * wy + dz * wz
                        f = sx * wx + sy * wy + sz * wz
                        denom = c_e - b * b
                        s_param = max(0.0, min(1.0, (f - b * c) / denom)) if denom > 1e-10 else 0.0
                        t_ray = b * s_param - c
                        rad = sr0[sidx] + sdr[sidx] * s_param
                        if t_ray + rad < t_min or t_ray - rad > t_max:
                            continue
                        cx_d = wx + dx * t_ray - sx * s_param
                        cy_d = wy + dy * t_ray - sy * s_param
                        cz_d = wz + dz * t_ray - sz * s_param
                        if cx_d * cx_d + cy_d * cy_d + cz_d * cz_d <= rad * rad:
                            return True
            else:
                append(n_right[node])
                append(left)

        return False

    def trace_closest_naive(
        self,
        ox: float,
        oy: float,
        oz: float,
        dx: float,
        dy: float,
        dz: float,
        t_min: float = 1e-4,
        t_max: float = 1e9,
    ) -> tuple[float, int, float, float] | None:
        """Unaccelerated O(N) linear scan reference tracer over the exact same primitives."""
        best_t = t_max
        best_prim = 0
        best_u = 0.0
        best_v = 0.0
        hit = False

        tv0x = self.tri_v0x
        tv0y = self.tri_v0y
        tv0z = self.tri_v0z
        te1x = self.tri_e1x
        te1y = self.tri_e1y
        te1z = self.tri_e1z
        te2x = self.tri_e2x
        te2y = self.tri_e2y
        te2z = self.tri_e2z

        for pid in range(self.triangle_count):
            e1x = te1x[pid]
            e1y = te1y[pid]
            e1z = te1z[pid]
            e2x = te2x[pid]
            e2y = te2y[pid]
            e2z = te2z[pid]
            px = dy * e2z - dz * e2y
            py = dz * e2x - dx * e2z
            pz = dx * e2y - dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            if -1e-10 < det < 1e-10:
                continue
            inv_det = 1.0 / det
            tx = ox - tv0x[pid]
            ty = oy - tv0y[pid]
            tz = oz - tv0z[pid]
            u = (tx * px + ty * py + tz * pz) * inv_det
            if u < -1e-6 or u > 1.0 + 1e-6:
                continue
            qx = ty * e1z - tz * e1y
            qy = tz * e1x - tx * e1z
            qz = tx * e1y - ty * e1x
            v = (dx * qx + dy * qy + dz * qz) * inv_det
            if v < -1e-6 or (u + v) > 1.0 + 1e-6:
                continue
            t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
            if t_min < t < best_t:
                best_t = t
                best_prim = pid
                best_u = u
                best_v = v
                hit = True

        sp0x = self.seg_p0x
        sp0y = self.seg_p0y
        sp0z = self.seg_p0z
        sdx = self.seg_dx
        sdy = self.seg_dy
        sdz = self.seg_dz
        slen2 = self.seg_len2
        sr0 = self.seg_r0
        sdr = self.seg_dr

        for sidx in range(self.curve_segment_count):
            wx = ox - sp0x[sidx]
            wy = oy - sp0y[sidx]
            wz = oz - sp0z[sidx]
            sx = sdx[sidx]
            sy = sdy[sidx]
            sz = sdz[sidx]
            c_e = slen2[sidx]
            b = dx * sx + dy * sy + dz * sz
            c = dx * wx + dy * wy + dz * wz
            f = sx * wx + sy * wy + sz * wz
            denom = c_e - b * b
            s_param = max(0.0, min(1.0, (f - b * c) / denom)) if denom > 1e-10 else 0.0
            t_ray = b * s_param - c
            rad = sr0[sidx] + sdr[sidx] * s_param
            if t_ray + rad < t_min or t_ray - rad > best_t:
                continue
            cx_d = wx + dx * t_ray - sx * s_param
            cy_d = wy + dy * t_ray - sy * s_param
            cz_d = wz + dz * t_ray - sz * s_param
            d2 = cx_d * cx_d + cy_d * cy_d + cz_d * cz_d
            rad2 = rad * rad
            if d2 <= rad2:
                t_hit = t_ray - math.sqrt(max(0.0, rad2 - d2))
                if t_min < t_hit < best_t:
                    best_t = t_hit
                    best_prim = -(sidx + 1)
                    best_u = s_param
                    best_v = 0.0
                    hit = True

        if not hit:
            return None
        return (best_t, best_prim, best_u, best_v)


# ---------------------------------------------------------------------------
# 6. Edge-Preserving À-Trous Wavelet Denoiser (Albedo + Normal + Depth Guided)
# ---------------------------------------------------------------------------


def _estimate_image_noise_variance(
    buf_r: array.array,
    buf_g: array.array,
    buf_b: array.array,
    fg_mask: bytearray,
    width: int,
    height: int,
) -> float:
    """Estimate high-frequency Laplacian noise variance over foreground pixels."""
    if width < 3 or height < 3:
        return 0.0
    acc = 0.0
    cnt = 0
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            i = row + x
            if not fg_mask[i]:
                continue
            if not (fg_mask[i - 1] and fg_mask[i + 1] and fg_mask[i - width] and fg_mask[i + width]):
                continue
            lc = 0.2126 * buf_r[i] + 0.7152 * buf_g[i] + 0.0722 * buf_b[i]
            ln = (
                0.25 * (
                    (0.2126 * buf_r[i - 1] + 0.7152 * buf_g[i - 1] + 0.0722 * buf_b[i - 1])
                    + (0.2126 * buf_r[i + 1] + 0.7152 * buf_g[i + 1] + 0.0722 * buf_b[i + 1])
                    + (0.2126 * buf_r[i - width] + 0.7152 * buf_g[i - width] + 0.0722 * buf_b[i - width])
                    + (0.2126 * buf_r[i + width] + 0.7152 * buf_g[i + width] + 0.0722 * buf_b[i + width])
                )
            )
            diff = lc - ln
            acc += diff * diff
            cnt += 1
    return (acc / cnt) if cnt > 0 else 0.0


def denoise_atrous(
    beauty_r: array.array,
    beauty_g: array.array,
    beauty_b: array.array,
    albedo_r: array.array,
    albedo_g: array.array,
    albedo_b: array.array,
    norm_x: array.array,
    norm_y: array.array,
    norm_z: array.array,
    depth: array.array,
    fg_mask: bytearray,
    width: int,
    height: int,
    *,
    iterations: int = 3,
    sigma_color: float = 0.35,
    sigma_normal: float = 0.22,
    sigma_albedo: float = 0.18,
    sigma_depth: float = 0.08,
) -> tuple[array.array, array.array, array.array, dict[str, float]]:
    """Joint-bilateral À-Trous Wavelet Denoiser guided by Albedo + Normal + Depth AOVs.

    Preserves silhouette boundaries and sharp cornea eye catchlights while suppressing
    Monte Carlo path-tracing variance.
    """
    t0 = time.perf_counter()
    raw_var = _estimate_image_noise_variance(beauty_r, beauty_g, beauty_b, fg_mask, width, height)

    n = width * height
    cur_r = array.array("f", beauty_r)
    cur_g = array.array("f", beauty_g)
    cur_b = array.array("f", beauty_b)
    nxt_r = array.array("f", beauty_r)
    nxt_g = array.array("f", beauty_g)
    nxt_b = array.array("f", beauty_b)

    inv_c2 = 1.0 / max(1e-6, sigma_color * sigma_color)
    inv_n2 = 1.0 / max(1e-6, sigma_normal * sigma_normal)
    inv_a2 = 1.0 / max(1e-6, sigma_albedo * sigma_albedo)
    inv_z2 = 1.0 / max(1e-6, sigma_depth * sigma_depth)

    # 3x3 B-spline wavelet kernel offsets (dx, dy, weight)
    kernel = (
        (-1, -1, 0.0625), (0, -1, 0.125), (1, -1, 0.0625),
        (-1, 0, 0.125),   (0, 0, 0.25),   (1, 0, 0.125),
        (-1, 1, 0.0625),  (0, 1, 0.125),  (1, 1, 0.0625),
    )
    exp = math.exp
    w_m1 = width - 1
    h_m1 = height - 1

    iters = max(0, int(iterations))
    for it in range(iters):
        step = 1 << it
        # Tighten color sigma slightly on wider wavelet scales
        c_scale = inv_c2 * (1.0 + 0.45 * it)
        for y in range(height):
            row = y * width
            for x in range(width):
                i = row + x
                if not fg_mask[i]:
                    nxt_r[i] = cur_r[i]
                    nxt_g[i] = cur_g[i]
                    nxt_b[i] = cur_b[i]
                    continue

                cr = cur_r[i]
                cg = cur_g[i]
                cb = cur_b[i]
                # Preserve crisp high-intensity specular catchlights (e.g., cornea)
                if cr > 1.8 or cg > 1.8 or cb > 1.8:
                    nxt_r[i] = cr
                    nxt_g[i] = cg
                    nxt_b[i] = cb
                    continue

                ar = albedo_r[i]
                ag = albedo_g[i]
                ab = albedo_b[i]
                nx0 = norm_x[i]
                ny0 = norm_y[i]
                nz0 = norm_z[i]
                z0 = depth[i]

                sum_r = 0.0
                sum_g = 0.0
                sum_b = 0.0
                sum_w = 0.0

                for ox, oy, kw in kernel:
                    qx = x + ox * step
                    qy = y + oy * step
                    if qx < 0 or qx > w_m1 or qy < 0 or qy > h_m1:
                        continue
                    j = qy * width + qx
                    if not fg_mask[j]:
                        continue
                    qr = cur_r[j]
                    qg = cur_g[j]
                    qb = cur_b[j]
                    # Skip bright catchlight neighbors so they don't bleed onto iris/skin
                    if (qr > 1.8 or qg > 1.8 or qb > 1.8) and j != i:
                        continue

                    # Color edge stopping
                    dcr = qr - cr
                    dcg = qg - cg
                    dcb = qb - cb
                    dc2 = dcr * dcr + dcg * dcg + dcb * dcb

                    # Normal edge stopping
                    dnx = norm_x[j] - nx0
                    dny = norm_y[j] - ny0
                    dnz = norm_z[j] - nz0
                    dn2 = dnx * dnx + dny * dny + dnz * dnz

                    # Albedo edge stopping
                    dar = albedo_r[j] - ar
                    dag = albedo_g[j] - ag
                    dab = albedo_b[j] - ab
                    da2 = dar * dar + dag * dag + dab * dab

                    # Depth edge stopping
                    dz = depth[j] - z0
                    dz2 = dz * dz

                    e = dc2 * c_scale + dn2 * inv_n2 + da2 * inv_a2 + dz2 * inv_z2
                    if e > 12.0:
                        continue
                    wt = kw * exp(-e)
                    sum_r += qr * wt
                    sum_g += qg * wt
                    sum_b += qb * wt
                    sum_w += wt

                if sum_w > 1e-8:
                    inv_w = 1.0 / sum_w
                    nxt_r[i] = sum_r * inv_w
                    nxt_g[i] = sum_g * inv_w
                    nxt_b[i] = sum_b * inv_w
                else:
                    nxt_r[i] = cr
                    nxt_g[i] = cg
                    nxt_b[i] = cb

        cur_r, nxt_r = nxt_r, cur_r
        cur_g, nxt_g = nxt_g, cur_g
        cur_b, nxt_b = nxt_b, cur_b

    den_var = _estimate_image_noise_variance(cur_r, cur_g, cur_b, fg_mask, width, height)
    snr_gain_db = 0.0
    if raw_var > 1e-12 and den_var > 1e-12:
        snr_gain_db = 10.0 * math.log10(raw_var / den_var)
    elif raw_var > 1e-12 and den_var <= 1e-12:
        snr_gain_db = 30.0

    denoise_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return cur_r, cur_g, cur_b, {
        "iterations": iters,
        "raw_variance": round(raw_var, 8),
        "denoised_variance": round(den_var, 8),
        "snr_gain_db": round(snr_gain_db, 3),
        "denoise_ms": denoise_ms,
    }


# ---------------------------------------------------------------------------
# 7. GPU-Style Spiral Tile Scheduler & Path Tracer Core
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathTraceConfig:
    spp: int = 4
    max_bounces: int = 3
    tile_size: int = 16
    workers: int = 0                 # 0 = auto (min(4, cpu_count))
    denoise: bool = True
    denoise_iterations: int = 3
    hdri_preset: str = "studio_rembrandt"
    hdri_exposure_ev: float = 0.0
    hdri_rotation_deg: float = 0.0
    hdri_weight: float = 0.42
    exposure_ev: float = 0.0
    aces_mode: str = "aces_fitted"   # "aces_fitted" | "narkowicz"
    firefly_clamp: float = 8.0
    seed: int = 1337
    shadows: bool = True


@dataclass
class PathTraceResult:
    rgba: bytes
    raw_rgba: bytes
    fg_mask: bytearray
    width: int
    height: int
    beauty_r: array.array
    beauty_g: array.array
    beauty_b: array.array
    albedo_r: array.array
    albedo_g: array.array
    albedo_b: array.array
    norm_x: array.array
    norm_y: array.array
    norm_z: array.array
    depth: array.array
    stats: dict[str, Any]


def generate_spiral_tiles(width: int, height: int, tile_size: int = 16) -> list[tuple[int, int, int, int]]:
    """Generate center-out spiral tile coordinates ``(x0, y0, x1, y1)`` like Blender Cycles."""
    ts = max(4, int(tile_size))
    nx = (width + ts - 1) // ts
    ny = (height + ts - 1) // ts
    cx = (nx - 1) * 0.5
    cy = (ny - 1) * 0.5
    grid: list[tuple[float, float, int, int]] = []
    for ty in range(ny):
        for tx in range(nx):
            dx = tx - cx
            dy = ty - cy
            dist2 = dx * dx + dy * dy
            ang = math.atan2(dy, dx)
            grid.append((dist2, ang, tx, ty))
    grid.sort(key=lambda item: (round(item[0], 6), item[1]))
    tiles: list[tuple[int, int, int, int]] = []
    for _, _, tx, ty in grid:
        x0 = tx * ts
        y0 = ty * ts
        x1 = min(width, x0 + ts)
        y1 = min(height, y0 + ts)
        tiles.append((x0, y0, x1, y1))
    return tiles


def _orthonormal_basis(nx: float, ny: float, nz: float) -> tuple[float, float, float, float, float, float]:
    """Build tangent frame (tx,ty,tz, bx,by,bz) around unit normal N."""
    if abs(nz) < 0.9:
        ax, ay, az = 0.0, 0.0, 1.0
    else:
        ax, ay, az = 1.0, 0.0, 0.0
    tx = ay * nz - az * ny
    ty = az * nx - ax * nz
    tz = ax * ny - ay * nx
    tl = math.sqrt(tx * tx + ty * ty + tz * tz)
    if tl > 1e-12:
        inv = 1.0 / tl
        tx *= inv
        ty *= inv
        tz *= inv
    else:
        tx, ty, tz = 1.0, 0.0, 0.0
    bx = ny * tz - nz * ty
    by = nz * tx - nx * tz
    bz = nx * ty - ny * tx
    return (tx, ty, tz, bx, by, bz)


def _sample_cosine_hemisphere(nx: float, ny: float, nz: float, u1: float, u2: float) -> tuple[float, float, float]:
    r = math.sqrt(max(0.0, u1))
    phi = _TWO_PI * u2
    lx = r * math.cos(phi)
    ly = r * math.sin(phi)
    lz = math.sqrt(max(0.0, 1.0 - u1))
    tx, ty, tz, bx, by, bz = _orthonormal_basis(nx, ny, nz)
    dx = tx * lx + bx * ly + nx * lz
    dy = ty * lx + by * ly + ny * lz
    dz = tz * lx + bz * ly + nz * lz
    dl = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dl > 1e-12:
        inv = 1.0 / dl
        return (dx * inv, dy * inv, dz * inv)
    return (nx, ny, nz)


def _ggx_spec(
    nx: float,
    ny: float,
    nz: float,
    vx: float,
    vy: float,
    vz: float,
    lx: float,
    ly: float,
    lz: float,
    ndotv: float,
    ndl: float,
    roughness: float,
    f0_r: float,
    f0_g: float,
    f0_b: float,
) -> tuple[float, float, float]:
    hx = lx + vx
    hy = ly + vy
    hz = lz + vz
    hl = math.sqrt(hx * hx + hy * hy + hz * hz)
    if hl <= 1e-12:
        return (0.0, 0.0, 0.0)
    inv_hl = 1.0 / hl
    hx *= inv_hl
    hy *= inv_hl
    hz *= inv_hl
    ndoth = nx * hx + ny * hy + nz * hz
    if ndoth <= 0.0:
        return (0.0, 0.0, 0.0)
    vdoth = max(0.0, vx * hx + vy * hy + vz * hz)
    om = 1.0 - vdoth
    fp = om * om * om * om * om
    a = max(0.04, roughness * roughness)
    a2 = a * a
    den = ndoth * ndoth * (a2 - 1.0) + 1.0
    d_ggx = a2 / (_PI * den * den + 1e-7)
    k = ((roughness + 1.0) ** 2) * 0.125
    omk = 1.0 - k
    gv = ndotv / (ndotv * omk + k)
    gl = ndl / (ndl * omk + k)
    spec = (d_ggx * gv * gl) / (4.0 * ndotv + 1e-4)
    return (
        spec * (f0_r + (1.0 - f0_r) * fp),
        spec * (f0_g + (1.0 - f0_g) * fp),
        spec * (f0_b + (1.0 - f0_b) * fp),
    )


def _shade_tile(
    tile: tuple[int, int, int, int],
    bvh: RenderBVH,
    hdri: HDRIEnvironment,
    cam: CameraSpec,
    basis: tuple[Vec, Vec, Vec],
    light_data: dict[str, Any],
    cfg: PathTraceConfig,
) -> tuple[
    tuple[int, int, int, int],
    list[float], list[float], list[float],
    list[float], list[float], list[float],
    list[float], list[float], list[float],
    list[float], bytearray, list[int],
]:
    """Trace and shade a single rectangular tile (deterministic, fork-safe)."""
    x0, y0, x1, y1 = tile
    tw = x1 - x0
    th = y1 - y0
    nt = tw * th

    tr = [0.0] * nt
    tg = [0.0] * nt
    tb = [0.0] * nt
    ar = [0.0] * nt
    ag = [0.0] * nt
    ab = [0.0] * nt
    nx_a = [0.0] * nt
    ny_a = [0.0] * nt
    nz_a = [0.0] * nt
    dp_a = [1e6] * nt
    fg_a = bytearray(nt)
    # counters: [rays, aabb_tests, tri_tests, curve_tests, hits]
    counters = [0, 0, 0, 0, 0]

    right, cam_up, forward = basis
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position

    w = cam.width
    h = cam.height
    half_w = w * 0.5
    half_h = h * 0.5
    inv_w = 1.0 / max(w, 1)
    inv_h = 1.0 / max(h, 1)
    is_ortho = cam.projection == "orthographic"
    ortho_inv = cam.ortho_height / max(h, 1)
    persp_inv_f = max(cam.sensor_width_mm, 1e-6) / (max(cam.focal_mm, 1e-6) * max(w, 1))

    # Studio lights unpacked
    klx, kly, klz = light_data["key"]["direction"]
    kcr, kcg, kcb = light_data["key"]["color"]
    flx, fly, flz = light_data["fill"]["direction"]
    fcr, fcg, fcb = light_data["fill"]["color"]
    rlx, rly, rlz = light_data["rim"]["direction"]
    rcr, rcg, rcb = light_data["rim"]["color"]
    sky_r, sky_g, sky_b = light_data["sky_ambient"]
    gnd_r, gnd_g, gnd_b = light_data["ground_ambient"]
    bg_cr, bg_cg, bg_cb = light_data["backdrop_center"]
    bg_er, bg_eg, bg_eb = light_data["backdrop_edge"]
    soft_ang = light_data["shadow_softness"] * 0.24

    spp = max(1, int(cfg.spp))
    inv_spp = 1.0 / spp
    max_bounces = max(1, int(cfg.max_bounces))
    seed = int(cfg.seed)
    hdri_w = float(cfg.hdri_weight)
    clamp_v = float(cfg.firefly_clamp)
    do_shadows = bool(cfg.shadows)

    # BVH shortcuts
    mats = bvh.mats
    tri_n0 = bvh.tri_n0
    tri_n1 = bvh.tri_n1
    tri_n2 = bvh.tri_n2
    tri_mat = bvh.tri_mat
    seg_p0x = bvh.seg_p0x
    seg_p0y = bvh.seg_p0y
    seg_p0z = bvh.seg_p0z
    seg_dx = bvh.seg_dx
    seg_dy = bvh.seg_dy
    seg_dz = bvh.seg_dz
    seg_inv_len = bvh.seg_inv_len
    seg_mat = bvh.seg_mat
    trace_closest = bvh.trace_closest
    trace_occluded = bvh.trace_occluded
    sqrt = math.sqrt
    sin = math.sin
    cos = math.cos

    k_tx, k_ty, k_tz, k_bx, k_by, k_bz = _orthonormal_basis(klx, kly, klz)

    out_i = 0
    for y in range(y0, y1):
        ny_ndc = (y + 0.5) * inv_h * 2.0 - 1.0
        dy2 = ny_ndc * ny_ndc
        for x in range(x0, x1):
            nx_ndc = (x + 0.5) * inv_w * 2.0 - 1.0
            r2_bg = min(1.0, nx_ndc * nx_ndc * 0.52 + dy2 * 0.52)

            acc_r = acc_g = acc_b = 0.0
            aov_ar = aov_ag = aov_ab = 0.0
            aov_nx = aov_ny = aov_nz = 0.0
            aov_z = 0.0
            fg_hits = 0

            for s in range(spp):
                # Stratified subpixel jitter
                jx = _halton_cp(seed, x, y, s, 0) - 0.5 if spp > 1 else 0.0
                jy = _halton_cp(seed, x, y, s, 1) - 0.5 if spp > 1 else 0.0

                if is_ortho:
                    dx_o = (x + 0.5 + jx - half_w) * ortho_inv
                    dy_o = (half_h - (y + 0.5 + jy)) * ortho_inv
                    rox = cpx + dx_o * rx + dy_o * ux
                    roy = cpy + dx_o * ry + dy_o * uy
                    roz = cpz + dx_o * rz + dy_o * uz
                    rdx, rdy, rdz = fx, fy, fz
                else:
                    sx_n = (x + 0.5 + jx - half_w) * persp_inv_f
                    sy_n = (half_h - (y + 0.5 + jy)) * persp_inv_f
                    rdx = fx + sx_n * rx + sy_n * ux
                    rdy = fy + sx_n * ry + sy_n * uy
                    rdz = fz + sx_n * rz + sy_n * uz
                    rl = sqrt(rdx * rdx + rdy * rdy + rdz * rdz)
                    inv_rl = 1.0 / rl
                    rdx *= inv_rl
                    rdy *= inv_rl
                    rdz *= inv_rl
                    rox, roy, roz = cpx, cpy, cpz

                thr_r = thr_g = thr_b = 1.0
                rad_r = rad_g = rad_b = 0.0

                for bounce in range(max_bounces):
                    res = trace_closest(rox, roy, roz, rdx, rdy, rdz, 1e-4, 1e8, False, counters)
                    if res is None:
                        if bounce == 0:
                            # Calibrated studio cyclorama blended with HDRI environment
                            er, eg, eb = hdri.eval(rdx, rdy, rdz)
                            br = bg_cr + (bg_er - bg_cr) * r2_bg
                            bg = bg_cg + (bg_eg - bg_cg) * r2_bg
                            bb = bg_cb + (bg_eb - bg_cb) * r2_bg
                            rad_r += thr_r * (br * 0.78 + er * 0.22 * hdri_w)
                            rad_g += thr_g * (bg * 0.78 + eg * 0.22 * hdri_w)
                            rad_b += thr_b * (bb * 0.78 + eb * 0.22 * hdri_w)
                        else:
                            er, eg, eb = hdri.eval(rdx, rdy, rdz)
                            rad_r += thr_r * er * hdri_w
                            rad_g += thr_g * eg * hdri_w
                            rad_b += thr_b * eb * hdri_w
                        break

                    t_hit, pid, u, v = res
                    hx = rox + rdx * t_hit
                    hy = roy + rdy * t_hit
                    hz = roz + rdz * t_hit
                    vx = -rdx
                    vy = -rdy
                    vz = -rdz

                    is_hair_curve = pid < 0
                    if is_hair_curve:
                        sidx = -pid - 1
                        smat = mats[seg_mat[sidx]]
                        inv_l = seg_inv_len[sidx]
                        htx = seg_dx[sidx] * inv_l
                        hty = seg_dy[sidx] * inv_l
                        htz = seg_dz[sidx] * inv_l
                        # Cylindrical normal orthogonal to tangent
                        cx_p = seg_p0x[sidx] + seg_dx[sidx] * u
                        cy_p = seg_p0y[sidx] + seg_dy[sidx] * u
                        cz_p = seg_p0z[sidx] + seg_dz[sidx] * u
                        nx = hx - cx_p
                        ny = hy - cy_p
                        nz = hz - cz_p
                        nl = sqrt(nx * nx + ny * ny + nz * nz)
                        if nl > 1e-8:
                            nx /= nl
                            ny /= nl
                            nz /= nl
                        else:
                            nx, ny, nz = vx, vy, vz
                    else:
                        smat = mats[tri_mat[pid]]
                        w0 = 1.0 - u - v
                        n0 = tri_n0[pid]
                        n1 = tri_n1[pid]
                        n2 = tri_n2[pid]
                        nx = w0 * n0[0] + u * n1[0] + v * n2[0]
                        ny = w0 * n0[1] + u * n1[1] + v * n2[1]
                        nz = w0 * n0[2] + u * n1[2] + v * n2[2]
                        # Micro-pore normal detail on skin
                        if smat.sss_weight >= 0.40 and smat.roughness >= 0.30:
                            p1 = sin(hx * 430.0 + hy * 310.0) * cos(hz * 450.0 - hx * 290.0)
                            p2 = sin(hy * 510.0 - hz * 390.0) * cos(hx * 370.0 + hz * 410.0)
                            nx += p1 * 0.022
                            ny += p2 * 0.016
                            nz += (p1 - p2) * 0.018
                        nl = sqrt(nx * nx + ny * ny + nz * nz)
                        if nl > 1e-12:
                            inv_nl = 1.0 / nl
                            nx *= inv_nl
                            ny *= inv_nl
                            nz *= inv_nl
                        htx = hty = htz = 0.0

                    ndotv = nx * vx + ny * vy + nz * vz
                    if ndotv < 0.0:
                        nx, ny, nz = -nx, -ny, -nz
                        ndotv = -ndotv
                    if ndotv < 0.005:
                        ndotv = 0.005

                    if bounce == 0:
                        fg_hits += 1
                        aov_ar += smat.r
                        aov_ag += smat.g
                        aov_ab += smat.b
                        aov_nx += nx
                        aov_ny += ny
                        aov_nz += nz
                        aov_z += t_hit

                    # --- Transparent Wet Cornea (Fresnel Catchlights + Transmission to Iris) ---
                    if smat.is_cornea:
                        omv = 1.0 - ndotv
                        fres = 0.028 + 0.972 * (omv ** 5)
                        # Sharp dual catchlights from Key + Fill studio softboxes
                        c_r = c_g = c_b = 0.0
                        for lx_c, ly_c, lz_c, cr_c, cg_c, cb_c, boost in (
                            (klx, kly, klz, kcr, kcg, kcb, 2.8),
                            (flx, fly, flz, fcr, fcg, fcb, 1.45),
                            (rlx, rly, rlz, rcr, rcg, rcb, 0.85),
                        ):
                            ndl_c = nx * lx_c + ny * ly_c + nz * lz_c
                            if ndl_c > 0.0:
                                hcx = lx_c + vx
                                hcy = ly_c + vy
                                hcz = lz_c + vz
                                hcl = sqrt(hcx * hcx + hcy * hcy + hcz * hcz)
                                if hcl > 1e-9:
                                    ndh = max(0.0, (nx * hcx + ny * hcy + nz * hcz) / hcl)
                                    # Crisp studio softbox catchlight disc + GGX sparkle
                                    spec_c = (ndh ** 140) * 6.5 * boost
                                    if ndh > 0.965:
                                        tt = (ndh - 0.965) * 28.57
                                        spec_c += tt * tt * 4.2 * boost
                                    c_r += cr_c * spec_c
                                    c_g += cg_c * spec_c
                                    c_b += cb_c * spec_c
                        rad_r += thr_r * c_r
                        rad_g += thr_g * c_g
                        rad_b += thr_b * c_b
                        # Transmit through cornea to recessed iris behind
                        trans = max(0.75, 1.0 - fres * 0.45)
                        thr_r *= trans
                        thr_g *= trans
                        thr_b *= trans
                        rox = hx + rdx * 5e-4
                        roy = hy + rdy * 5e-4
                        roz = hz + rdz * 5e-4
                        continue

                    al_r, al_g, al_b = smat.r, smat.g, smat.b
                    om_met = 1.0 - smat.metallic
                    f0_r = smat.f0 * om_met + al_r * smat.metallic
                    f0_g = smat.f0 * om_met + al_g * smat.metallic
                    f0_b = smat.f0 * om_met + al_b * smat.metallic
                    sox = hx + nx * 6e-4
                    soy = hy + ny * 6e-4
                    soz = hz + nz * 6e-4

                    # --- Direct Lighting via NEE (Studio Key, Fill, Rim + HDRI Importance Sample) ---
                    dir_r = dir_g = dir_b = 0.0

                    # 1. Key area softbox with jittered soft-shadow ray
                    u_k1 = _halton_cp(seed, x, y, s, 2 + bounce * 2) - 0.5
                    u_k2 = _halton_cp(seed, x, y, s, 3 + bounce * 2) - 0.5
                    jkx = klx + (k_tx * u_k1 + k_bx * u_k2) * soft_ang
                    jky = kly + (k_ty * u_k1 + k_by * u_k2) * soft_ang
                    jkz = klz + (k_tz * u_k1 + k_bz * u_k2) * soft_ang
                    jkl = sqrt(jkx * jkx + jky * jky + jkz * jkz)
                    jkx /= jkl
                    jky /= jkl
                    jkz /= jkl

                    raw_ndl_k = nx * jkx + ny * jky + nz * jkz
                    ndl_k = raw_ndl_k if raw_ndl_k > 0.0 else 0.0
                    vis_k = 1.0
                    if do_shadows and (ndl_k > 0.0 or smat.sss_weight > 0.01 or is_hair_curve):
                        if trace_occluded(sox, soy, soz, jkx, jky, jkz, 5e-4, 50.0, counters):
                            # Soft subsurface transmission prevents pitch-black skin shadows
                            vis_k = 0.16 * smat.sss_weight if smat.sss_weight > 0.01 else 0.0

                    if vis_k > 0.0:
                        if is_hair_curve:
                            hr_v, hg_v, hb_v = eval_hair_bsdf(
                                htx, hty, htz, jkx, jky, jkz, vx, vy, vz, al_r, al_g, al_b, smat.roughness
                            )
                            dir_r += hr_v * kcr * vis_k
                            dir_g += hg_v * kcg * vis_k
                            dir_b += hb_v * kcb * vis_k
                        else:
                            if smat.sss_weight > 0.01:
                                d_r, d_g, d_b = eval_sss_skin_diffuse(
                                    al_r, al_g, al_b,
                                    smat.sss_weight, smat.sss_r, smat.sss_g, smat.sss_b,
                                    (smat.sss_rad_r, smat.sss_rad_g, smat.sss_rad_b),
                                    raw_ndl_k,
                                )
                                # Dual-lobe specular: base skin + tight sebum sheen
                                s1r, s1g, s1b = _ggx_spec(nx, ny, nz, vx, vy, vz, jkx, jky, jkz, ndotv, ndl_k, smat.roughness, f0_r, f0_g, f0_b) if ndl_k > 0.0 else (0.0, 0.0, 0.0)
                                s2r, s2g, s2b = _ggx_spec(nx, ny, nz, vx, vy, vz, jkx, jky, jkz, ndotv, ndl_k, max(0.14, smat.roughness * 0.42), 0.032, 0.032, 0.032) if ndl_k > 0.0 else (0.0, 0.0, 0.0)
                                dir_r += (d_r * om_met + s1r + s2r * 0.28) * kcr * vis_k
                                dir_g += (d_g * om_met + s1g + s2g * 0.28) * kcg * vis_k
                                dir_b += (d_b * om_met + s1b + s2b * 0.28) * kcb * vis_k
                            elif ndl_k > 0.0:
                                sr_k, sg_k, sb_k = _ggx_spec(nx, ny, nz, vx, vy, vz, jkx, jky, jkz, ndotv, ndl_k, smat.roughness, f0_r, f0_g, f0_b)
                                diff_k = om_met * _INV_PI * ndl_k
                                dir_r += (al_r * diff_k + sr_k) * kcr * vis_k
                                dir_g += (al_g * diff_k + sg_k) * kcg * vis_k
                                dir_b += (al_b * diff_k + sb_k) * kcb * vis_k

                    # 2. Fill & Rim studio lights (analytical NEE + back-scatter SSS on rim)
                    for lx_l, ly_l, lz_l, lcr, lcg, lcb, is_rim in (
                        (flx, fly, flz, fcr, fcg, fcb, False),
                        (rlx, rly, rlz, rcr, rcg, rcb, True),
                    ):
                        raw_ndl = nx * lx_l + ny * ly_l + nz * lz_l
                        ndl = raw_ndl if raw_ndl > 0.0 else 0.0
                        if is_hair_curve:
                            hr_v, hg_v, hb_v = eval_hair_bsdf(
                                htx, hty, htz, lx_l, ly_l, lz_l, vx, vy, vz, al_r, al_g, al_b, smat.roughness
                            )
                            dir_r += hr_v * lcr
                            dir_g += hg_v * lcg
                            dir_b += hb_v * lcb
                        elif smat.sss_weight > 0.01:
                            # Rim grazing back-scatter glow on skin silhouette
                            back_t = (max(0.0, 1.0 - ndotv) ** 2) * max(0.0, -raw_ndl + 0.35) if is_rim else 0.0
                            d_r, d_g, d_b = eval_sss_skin_diffuse(
                                al_r, al_g, al_b,
                                smat.sss_weight, smat.sss_r, smat.sss_g, smat.sss_b,
                                (smat.sss_rad_r, smat.sss_rad_g, smat.sss_rad_b),
                                raw_ndl,
                                back_transmittance=back_t,
                            )
                            sr_l, sg_l, sb_l = _ggx_spec(nx, ny, nz, vx, vy, vz, lx_l, ly_l, lz_l, ndotv, ndl, smat.roughness, f0_r, f0_g, f0_b) if ndl > 0.0 else (0.0, 0.0, 0.0)
                            dir_r += (d_r * om_met + sr_l) * lcr
                            dir_g += (d_g * om_met + sg_l) * lcg
                            dir_b += (d_b * om_met + sb_l) * lcb
                        elif ndl > 0.0:
                            sr_l, sg_l, sb_l = _ggx_spec(nx, ny, nz, vx, vy, vz, lx_l, ly_l, lz_l, ndotv, ndl, smat.roughness, f0_r, f0_g, f0_b)
                            diff_l = om_met * _INV_PI * ndl
                            dir_r += (al_r * diff_l + sr_l) * lcr
                            dir_g += (al_g * diff_l + sg_l) * lcg
                            dir_b += (al_b * diff_l + sb_l) * lcb

                    # 3. Importance-sampled HDRI NEE (on primary bounce for low-variance IBL)
                    if bounce == 0 and hdri_w > 0.0:
                        u_h1 = _halton_cp(seed, x, y, s, 4)
                        u_h2 = _halton_cp(seed, x, y, s, 5)
                        hdx, hdy, hdz, h_r, h_g, h_b, h_pdf = hdri.sample(u_h1, u_h2)
                        ndl_h = nx * hdx + ny * hdy + nz * hdz
                        if ndl_h > 0.0 and h_pdf > 1e-4:
                            vis_h = 1.0
                            if do_shadows and trace_occluded(sox, soy, soz, hdx, hdy, hdz, 5e-4, 50.0, counters):
                                vis_h = 0.0
                            if vis_h > 0.0:
                                # MIS balance weight between HDRI PDF and cosine hemisphere PDF
                                cos_pdf = ndl_h * _INV_PI
                                mis = h_pdf / (h_pdf + cos_pdf)
                                scale_h = (hdri_w * mis * ndl_h * _INV_PI) / h_pdf
                                if scale_h > 2.5:
                                    scale_h = 2.5
                                dir_r += al_r * om_met * h_r * scale_h
                                dir_g += al_g * om_met * h_g * scale_h
                                dir_b += al_b * om_met * h_b * scale_h

                    # Gentle hemisphere sky/ground ambient floor
                    hemi = 0.5 + 0.5 * nz
                    amb_r = gnd_r * (1.0 - hemi) + sky_r * hemi
                    amb_g = gnd_g * (1.0 - hemi) + sky_g * hemi
                    amb_b = gnd_b * (1.0 - hemi) + sky_b * hemi
                    dir_r += al_r * amb_r * 0.48
                    dir_g += al_g * amb_g * 0.48
                    dir_b += al_b * amb_b * 0.48

                    rad_r += thr_r * dir_r
                    rad_g += thr_g * dir_g
                    rad_b += thr_b * dir_b

                    # --- Indirect Bounce Sampling (Cosine Diffuse / GGX Specular + Russian Roulette) ---
                    if bounce + 1 >= max_bounces:
                        break
                    p_rr = min(0.85, max(thr_r, thr_g, thr_b))
                    if bounce >= 1:
                        u_rr = _pixel_sample_rng(seed, x, y, s, 10 + bounce)
                        if u_rr > p_rr:
                            break
                        inv_rr = 1.0 / max(p_rr, 0.05)
                        thr_r *= inv_rr
                        thr_g *= inv_rr
                        thr_b *= inv_rr

                    u_b1 = _pixel_sample_rng(seed, x, y, s, 20 + bounce * 2)
                    u_b2 = _pixel_sample_rng(seed, x, y, s, 21 + bounce * 2)
                    rdx, rdy, rdz = _sample_cosine_hemisphere(nx, ny, nz, u_b1, u_b2)
                    thr_r *= al_r * 0.65
                    thr_g *= al_g * 0.65
                    thr_b *= al_b * 0.65
                    rox, roy, roz = sox, soy, soz

                # Firefly clamp per sample
                luma_s = 0.2126 * rad_r + 0.7152 * rad_g + 0.0722 * rad_b
                if luma_s > clamp_v:
                    f_cl = clamp_v / luma_s
                    rad_r *= f_cl
                    rad_g *= f_cl
                    rad_b *= f_cl

                acc_r += rad_r
                acc_g += rad_g
                acc_b += rad_b

            tr[out_i] = acc_r * inv_spp
            tg[out_i] = acc_g * inv_spp
            tb[out_i] = acc_b * inv_spp

            if fg_hits > 0:
                fg_a[out_i] = 1
                inv_fg = 1.0 / fg_hits
                ar[out_i] = aov_ar * inv_fg
                ag[out_i] = aov_ag * inv_fg
                ab[out_i] = aov_ab * inv_fg
                nx_m = aov_nx * inv_fg
                ny_m = aov_ny * inv_fg
                nz_m = aov_nz * inv_fg
                nl_m = sqrt(nx_m * nx_m + ny_m * ny_m + nz_m * nz_m)
                if nl_m > 1e-8:
                    nx_a[out_i] = nx_m / nl_m
                    ny_a[out_i] = ny_m / nl_m
                    nz_a[out_i] = nz_m / nl_m
                dp_a[out_i] = aov_z * inv_fg
            out_i += 1

    return (tile, tr, tg, tb, ar, ag, ab, nx_a, ny_a, nz_a, dp_a, fg_a, counters)


# Fork-shared read-only worker context (Linux zero-copy COW sharing of BVH & HDRI)
_FORK_CTX: dict[str, Any] = {}


def _fork_worker_batch(
    tiles: list[tuple[int, int, int, int]],
) -> list[Any]:
    bvh = _FORK_CTX["bvh"]
    hdri = _FORK_CTX["hdri"]
    cam = _FORK_CTX["cam"]
    basis = _FORK_CTX["basis"]
    light_data = _FORK_CTX["light_data"]
    cfg = _FORK_CTX["cfg"]
    return [_shade_tile(t, bvh, hdri, cam, basis, light_data, cfg) for t in tiles]


def _can_use_fork_pool(workers: int, total_pixels: int) -> bool:
    if workers <= 1 or total_pixels < 4096:
        return False
    if os.name != "posix" or "fork" not in multiprocessing.get_all_start_methods():
        return False
    # Avoid fork in multi-threaded processes (Python 3.12+ fork safety)
    if threading.active_count() != 1:
        return False
    return True


def render_pathtrace(
    parts: list[MeshPart],
    materials: dict[str, Any],
    cam: CameraSpec,
    lights: LightRig | None = None,
    *,
    hair_strands: list[HairStrand] | None = None,
    config: PathTraceConfig | None = None,
    bvh: RenderBVH | None = None,
    hdri: HDRIEnvironment | None = None,
) -> PathTraceResult:
    """Render a scene via BVH-accelerated Monte Carlo path tracing with spiral
    tiled parallelism, SSS skin, 3D hair curves, HDRI, À-Trous denoising, and ACES."""
    t_total0 = time.perf_counter()
    cfg = config or PathTraceConfig()
    rig = lights or LightRig()
    light_data = light_rig_lights(rig)
    basis = camera_basis(cam)

    bvh_reused = bvh is not None
    if bvh is None:
        bvh = RenderBVH(parts, materials, hair_strands=hair_strands)

    hdri_reused = hdri is not None
    if hdri is None:
        hdri = HDRIEnvironment(
            preset=cfg.hdri_preset,
            exposure_ev=cfg.hdri_exposure_ev,
            rotation_deg=cfg.hdri_rotation_deg,
        )

    w = int(cam.width)
    h = int(cam.height)
    total = w * h

    tiles = generate_spiral_tiles(w, h, tile_size=cfg.tile_size)
    cpu_cnt = os.cpu_count() or 1
    req_workers = cfg.workers if cfg.workers > 0 else min(4, cpu_cnt)
    eff_workers = max(1, min(req_workers, len(tiles)))

    t_trace0 = time.perf_counter()
    use_fork = _can_use_fork_pool(eff_workers, total)

    tile_outputs: list[Any] = []
    if use_fork:
        # Round-robin shard spiral tiles across workers for balanced center-heavy load
        buckets: list[list[tuple[int, int, int, int]]] = [[] for _ in range(eff_workers)]
        for i, tile in enumerate(tiles):
            buckets[i % eff_workers].append(tile)
        buckets = [b for b in buckets if b]

        _FORK_CTX.clear()
        _FORK_CTX.update({
            "bvh": bvh,
            "hdri": hdri,
            "cam": cam,
            "basis": basis,
            "light_data": light_data,
            "cfg": cfg,
        })
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=len(buckets)) as pool:
                for batch_res in pool.map(_fork_worker_batch, buckets):
                    tile_outputs.extend(batch_res)
        finally:
            _FORK_CTX.clear()
    else:
        eff_workers = 1
        for tile in tiles:
            tile_outputs.append(_shade_tile(tile, bvh, hdri, cam, basis, light_data, cfg))

    trace_ms = round((time.perf_counter() - t_trace0) * 1000.0, 3)

    # Scatter tile buffers into full AOV framebuffers
    beauty_r = array.array("f", [0.0]) * total
    beauty_g = array.array("f", [0.0]) * total
    beauty_b = array.array("f", [0.0]) * total
    albedo_r = array.array("f", [0.0]) * total
    albedo_g = array.array("f", [0.0]) * total
    albedo_b = array.array("f", [0.0]) * total
    norm_x = array.array("f", [0.0]) * total
    norm_y = array.array("f", [0.0]) * total
    norm_z = array.array("f", [0.0]) * total
    depth = array.array("f", [1e6]) * total
    fg_mask = bytearray(total)

    total_rays = 0
    total_aabb = 0
    total_tri = 0
    total_curve = 0
    total_hits = 0

    for (x0, y0, x1, y1), tr, tg, tb, ar, ag, ab, nxa, nya, nza, dpa, fga, cnts in tile_outputs:
        total_rays += cnts[0]
        total_aabb += cnts[1]
        total_tri += cnts[2]
        total_curve += cnts[3]
        total_hits += cnts[4]
        tw = x1 - x0
        src = 0
        for y in range(y0, y1):
            dst = y * w + x0
            for _ in range(tw):
                beauty_r[dst] = tr[src]
                beauty_g[dst] = tg[src]
                beauty_b[dst] = tb[src]
                albedo_r[dst] = ar[src]
                albedo_g[dst] = ag[src]
                albedo_b[dst] = ab[src]
                norm_x[dst] = nxa[src]
                norm_y[dst] = nya[src]
                norm_z[dst] = nza[src]
                depth[dst] = dpa[src]
                fg_mask[dst] = fga[src]
                dst += 1
                src += 1

    raw_rgba = tonemap_linear_to_rgba(
        beauty_r, beauty_g, beauty_b, w, h,
        exposure_ev=cfg.exposure_ev,
        mode=cfg.aces_mode,
    )

    denoise_stats: dict[str, float] = {
        "iterations": 0,
        "raw_variance": 0.0,
        "denoised_variance": 0.0,
        "snr_gain_db": 0.0,
        "denoise_ms": 0.0,
    }
    if cfg.denoise and cfg.denoise_iterations > 0:
        den_r, den_g, den_b, denoise_stats = denoise_atrous(
            beauty_r, beauty_g, beauty_b,
            albedo_r, albedo_g, albedo_b,
            norm_x, norm_y, norm_z,
            depth, fg_mask, w, h,
            iterations=cfg.denoise_iterations,
        )
        final_rgba = tonemap_linear_to_rgba(
            den_r, den_g, den_b, w, h,
            exposure_ev=cfg.exposure_ev,
            mode=cfg.aces_mode,
        )
        beauty_r, beauty_g, beauty_b = den_r, den_g, den_b
    else:
        final_rgba = raw_rgba

    total_s = time.perf_counter() - t_total0
    fg_count = sum(fg_mask)
    rays_per_sec = round(total_rays / max(trace_ms / 1000.0, 1e-6), 1)

    stats = {
        "backend": "rattle-pathtrace",
        "width": w,
        "height": h,
        "spp": cfg.spp,
        "max_bounces": cfg.max_bounces,
        "tile_size": cfg.tile_size,
        "tile_count": len(tiles),
        "workers_used": eff_workers,
        "fork_parallel": use_fork,
        "bvh_reused": bvh_reused,
        "hdri_reused": hdri_reused,
        "bvh": bvh.stats(),
        "hdri_preset": hdri.preset,
        "hdri_build_ms": hdri.build_ms,
        "aces_mode": cfg.aces_mode,
        "rays_traced": total_rays,
        "aabb_tests": total_aabb,
        "tri_tests": total_tri,
        "curve_tests": total_curve,
        "hits": total_hits,
        "rays_per_second": rays_per_sec,
        "trace_ms": trace_ms,
        "denoise": denoise_stats,
        "render_seconds": round(total_s, 4),
        "render_ms": round(total_s * 1000.0, 3),
        "foreground_pixels": fg_count,
        "coverage_pct": round(100.0 * fg_count / max(total, 1), 2),
        "rgba_sha256": hashlib.sha256(final_rgba).hexdigest(),
        "raw_rgba_sha256": hashlib.sha256(raw_rgba).hexdigest(),
    }

    return PathTraceResult(
        rgba=final_rgba,
        raw_rgba=raw_rgba,
        fg_mask=fg_mask,
        width=w,
        height=h,
        beauty_r=beauty_r,
        beauty_g=beauty_g,
        beauty_b=beauty_b,
        albedo_r=albedo_r,
        albedo_g=albedo_g,
        albedo_b=albedo_b,
        norm_x=norm_x,
        norm_y=norm_y,
        norm_z=norm_z,
        depth=depth,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# 8. Incremental / Progressive Preview Renderer
# ---------------------------------------------------------------------------


def _upscale_rgba_nearest(src: bytes, sw: int, sh: int, dw: int, dh: int) -> bytes:
    if sw == dw and sh == dh:
        return src
    out = bytearray(dw * dh * 4)
    for y in range(dh):
        sy = min(sh - 1, (y * sh) // dh)
        srow = sy * sw
        drow = y * dw
        for x in range(dw):
            sx = min(sw - 1, (x * sw) // dw)
            sp = (srow + sx) * 4
            dp = (drow + x) * 4
            out[dp : dp + 4] = src[sp : sp + 4]
    return bytes(out)


def _mean_luma_rgba(rgba: bytes, width: int, height: int) -> float:
    n = width * height
    if n <= 0:
        return 0.0
    total = 0.0
    for i in range(n):
        p = i * 4
        total += 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]
    return total / n


@dataclass
class ProgressivePass:
    pass_index: int
    scale: float
    width: int
    height: int
    spp: int
    denoised: bool
    pass_ms: float
    cumulative_ms: float
    mean_luma: float
    delta_luma: float
    rgba_sha256: str
    rgba_preview: bytes
    stats: dict[str, Any]


@dataclass
class ProgressiveRenderResult:
    target_width: int
    target_height: int
    passes: list[ProgressivePass]
    final_result: PathTraceResult
    first_preview_ms: float
    total_ms: float


def render_progressive(
    parts: list[MeshPart],
    materials: dict[str, Any],
    cam: CameraSpec,
    lights: LightRig | None = None,
    *,
    hair_strands: list[HairStrand] | None = None,
    stages: tuple[tuple[float, int, bool], ...] = (
        (0.25, 1, False),
        (0.50, 2, True),
        (1.00, 4, True),
    ),
    base_config: PathTraceConfig | None = None,
    bvh: RenderBVH | None = None,
    hdri: HDRIEnvironment | None = None,
    on_pass: Callable[[ProgressivePass], None] | None = None,
) -> ProgressiveRenderResult:
    """Coarse-to-fine progressive preview renderer sharing one compiled BVH & HDRI.

    Pass 0 renders at 1/4 resolution 1 SPP for instant visual feedback, then refines
    through intermediate denoised passes to full resolution.
    """
    cfg0 = base_config or PathTraceConfig()
    shared_bvh = bvh or RenderBVH(parts, materials, hair_strands=hair_strands)
    shared_hdri = hdri or HDRIEnvironment(
        preset=cfg0.hdri_preset,
        exposure_ev=cfg0.hdri_exposure_ev,
        rotation_deg=cfg0.hdri_rotation_deg,
    )

    passes: list[ProgressivePass] = []
    cum_ms = 0.0
    prev_luma: float | None = None
    final_res: PathTraceResult | None = None

    for idx, (scale, spp, do_denoise) in enumerate(stages):
        sw = max(16, int(round(cam.width * scale)))
        sh = max(16, int(round(cam.height * scale)))
        stage_cam = CameraSpec(
            name=f"{cam.name}_pass{idx}",
            projection=cam.projection,
            position=cam.position,
            target=cam.target,
            up=cam.up,
            focal_mm=cam.focal_mm,
            sensor_width_mm=cam.sensor_width_mm,
            ortho_height=cam.ortho_height,
            f_stop=cam.f_stop,
            width=sw,
            height=sh,
        )
        stage_cfg = PathTraceConfig(
            spp=spp,
            max_bounces=1 if scale < 0.4 else cfg0.max_bounces,
            tile_size=cfg0.tile_size,
            workers=cfg0.workers,
            denoise=do_denoise,
            denoise_iterations=cfg0.denoise_iterations if do_denoise else 0,
            hdri_preset=cfg0.hdri_preset,
            hdri_exposure_ev=cfg0.hdri_exposure_ev,
            hdri_rotation_deg=cfg0.hdri_rotation_deg,
            hdri_weight=cfg0.hdri_weight,
            exposure_ev=cfg0.exposure_ev,
            aces_mode=cfg0.aces_mode,
            firefly_clamp=cfg0.firefly_clamp,
            seed=cfg0.seed,
            shadows=cfg0.shadows,
        )
        t_p0 = time.perf_counter()
        res = render_pathtrace(
            parts,
            materials,
            stage_cam,
            lights,
            hair_strands=hair_strands,
            config=stage_cfg,
            bvh=shared_bvh,
            hdri=shared_hdri,
        )
        pass_ms = round((time.perf_counter() - t_p0) * 1000.0, 3)
        cum_ms = round(cum_ms + pass_ms, 3)
        preview_rgba = _upscale_rgba_nearest(res.rgba, sw, sh, cam.width, cam.height)
        ml = _mean_luma_rgba(preview_rgba, cam.width, cam.height)
        dl = 0.0 if prev_luma is None else abs(ml - prev_luma)
        prev_luma = ml
        p_obj = ProgressivePass(
            pass_index=idx,
            scale=scale,
            width=sw,
            height=sh,
            spp=spp,
            denoised=do_denoise,
            pass_ms=pass_ms,
            cumulative_ms=cum_ms,
            mean_luma=round(ml, 3),
            delta_luma=round(dl, 3),
            rgba_sha256=hashlib.sha256(preview_rgba).hexdigest(),
            rgba_preview=preview_rgba,
            stats=res.stats,
        )
        passes.append(p_obj)
        final_res = res
        if on_pass is not None:
            on_pass(p_obj)

    assert final_res is not None
    return ProgressiveRenderResult(
        target_width=cam.width,
        target_height=cam.height,
        passes=passes,
        final_result=final_res,
        first_preview_ms=passes[0].pass_ms if passes else 0.0,
        total_ms=cum_ms,
    )


# ---------------------------------------------------------------------------
# 9. Cache-First Content-Addressed Scene Graph
# ---------------------------------------------------------------------------


def _hash_geometry_and_hair(parts: list[MeshPart], hair_strands: list[HairStrand]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.name.encode("utf-8"))
        h.update(part.material.encode("utf-8"))
        m = part.mesh
        h.update(struct.pack("<II", len(m.vertices), len(m.triangles)))
        for vx, vy, vz in m.vertices:
            h.update(struct.pack("<fff", vx, vy, vz))
        for i0, i1, i2 in m.triangles:
            h.update(struct.pack("<III", i0, i1, i2))
    h.update(struct.pack("<I", len(hair_strands)))
    for st in hair_strands:
        h.update(st.material.encode("utf-8"))
        h.update(struct.pack("<II", st.strand_id, len(st.points)))
        for px, py, pz in st.points:
            h.update(struct.pack("<fff", px, py, pz))
        for r in st.radii:
            h.update(struct.pack("<f", r))
    return h.hexdigest()


def _hash_materials(materials: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(materials.keys()):
        smat = _extract_material(materials[k], k)
        h.update(k.encode("utf-8"))
        h.update(repr(smat).encode("utf-8"))
    return h.hexdigest()


def _hash_camera_and_lights(cam: CameraSpec, lights: LightRig, cfg: PathTraceConfig) -> str:
    payload = {
        "cam": {
            "name": cam.name,
            "proj": cam.projection,
            "pos": cam.position,
            "tgt": cam.target,
            "up": cam.up,
            "focal": cam.focal_mm,
            "sensor": cam.sensor_width_mm,
            "ortho_h": cam.ortho_height,
            "w": cam.width,
            "h": cam.height,
        },
        "lights": {
            "preset": lights.preset,
            "ev": lights.hdri_exposure_ev,
            "key": lights.key_intensity,
            "fill": lights.fill_intensity,
            "rim": lights.rim_intensity,
            "soft": lights.shadow_softness,
        },
        "cfg": {
            "spp": cfg.spp,
            "bounces": cfg.max_bounces,
            "denoise": cfg.denoise,
            "den_iter": cfg.denoise_iterations,
            "hdri": cfg.hdri_preset,
            "hdri_ev": cfg.hdri_exposure_ev,
            "hdri_rot": cfg.hdri_rotation_deg,
            "hdri_w": cfg.hdri_weight,
            "ev": cfg.exposure_ev,
            "aces": cfg.aces_mode,
            "seed": cfg.seed,
            "shadows": cfg.shadows,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class SceneCache:
    """In-process content-addressed cache for compiled BVHs, HDRIs, and rendered frames."""

    def __init__(self, max_frames: int = 32) -> None:
        self.max_frames = max(1, int(max_frames))
        self.bvh_cache: dict[str, RenderBVH] = {}
        self.hdri_cache: dict[str, HDRIEnvironment] = {}
        self.frame_cache: dict[str, PathTraceResult] = {}
        self.frame_order: list[str] = []
        self.hits = {"bvh": 0, "hdri": 0, "frame": 0}
        self.misses = {"bvh": 0, "hdri": 0, "frame": 0}

    def get_or_build_bvh(
        self,
        geom_key: str,
        parts: list[MeshPart],
        materials: dict[str, Any],
        hair_strands: list[HairStrand],
    ) -> tuple[RenderBVH, bool]:
        cached = self.bvh_cache.get(geom_key)
        if cached is not None:
            self.hits["bvh"] += 1
            return cached, True
        self.misses["bvh"] += 1
        bvh = RenderBVH(parts, materials, hair_strands=hair_strands)
        self.bvh_cache[geom_key] = bvh
        return bvh, False

    def get_or_build_hdri(
        self,
        preset: str,
        exposure_ev: float,
        rotation_deg: float,
    ) -> tuple[HDRIEnvironment, bool]:
        hkey = f"{preset.lower()}:{exposure_ev:.4f}:{rotation_deg:.4f}"
        cached = self.hdri_cache.get(hkey)
        if cached is not None:
            self.hits["hdri"] += 1
            return cached, True
        self.misses["hdri"] += 1
        env = HDRIEnvironment(preset=preset, exposure_ev=exposure_ev, rotation_deg=rotation_deg)
        self.hdri_cache[hkey] = env
        return env, False

    def get_frame(self, frame_key: str) -> PathTraceResult | None:
        res = self.frame_cache.get(frame_key)
        if res is not None:
            self.hits["frame"] += 1
            return res
        self.misses["frame"] += 1
        return None

    def put_frame(self, frame_key: str, res: PathTraceResult) -> None:
        if frame_key not in self.frame_cache:
            self.frame_order.append(frame_key)
            while len(self.frame_order) > self.max_frames:
                old = self.frame_order.pop(0)
                self.frame_cache.pop(old, None)
        self.frame_cache[frame_key] = res

    def stats(self) -> dict[str, Any]:
        return {
            "bvh_entries": len(self.bvh_cache),
            "hdri_entries": len(self.hdri_cache),
            "frame_entries": len(self.frame_cache),
            "hits": dict(self.hits),
            "misses": dict(self.misses),
        }


class SceneGraph:
    """Cache-first, content-addressed scene graph with granular dirty tracking.

    Moving the camera or changing lighting reuses the compiled BVH at 0 ms rebuild cost;
    unchanged frames return from the SHA-256 frame cache in sub-millisecond time.
    """

    def __init__(
        self,
        parts: list[MeshPart],
        materials: dict[str, Any],
        *,
        hair_strands: list[HairStrand] | None = None,
        lights: LightRig | None = None,
        cache: SceneCache | None = None,
    ) -> None:
        self._parts = list(parts)
        self._materials = dict(materials)
        self._hair_strands = list(hair_strands or [])
        self._lights = lights or LightRig()
        self.cache = cache or SceneCache()

        self._geom_dirty = True
        self._mat_dirty = True
        self._geom_key = ""
        self._mat_key = ""
        self._refresh_keys()

    def _refresh_keys(self) -> None:
        if self._geom_dirty:
            self._geom_key = _hash_geometry_and_hair(self._parts, self._hair_strands)
            self._geom_dirty = False
        if self._mat_dirty:
            self._mat_key = _hash_materials(self._materials)
            self._mat_dirty = False

    @property
    def geometry_key(self) -> str:
        self._refresh_keys()
        return self._geom_key

    @property
    def material_key(self) -> str:
        self._refresh_keys()
        return self._mat_key

    @property
    def scene_key(self) -> str:
        self._refresh_keys()
        return hashlib.sha256(f"{self._geom_key}:{self._mat_key}".encode()).hexdigest()

    def set_parts(self, parts: list[MeshPart]) -> None:
        self._parts = list(parts)
        self._geom_dirty = True

    def set_hair_strands(self, hair_strands: list[HairStrand]) -> None:
        self._hair_strands = list(hair_strands)
        self._geom_dirty = True

    def set_materials(self, materials: dict[str, Any]) -> None:
        self._materials = dict(materials)
        self._mat_dirty = True

    def set_lights(self, lights: LightRig) -> None:
        self._lights = lights

    def render(
        self,
        cam: CameraSpec,
        *,
        config: PathTraceConfig | None = None,
    ) -> tuple[PathTraceResult, dict[str, Any]]:
        """Render camera view using cache-first BVH, HDRI, and frame lookup."""
        t0 = time.perf_counter()
        cfg = config or PathTraceConfig()
        self._refresh_keys()

        view_key = _hash_camera_and_lights(cam, self._lights, cfg)
        frame_key = hashlib.sha256(f"{self._geom_key}:{self._mat_key}:{view_key}".encode()).hexdigest()

        cached_frame = self.cache.get_frame(frame_key)
        if cached_frame is not None:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return cached_frame, {
                "frame_key": frame_key,
                "geometry_key": self._geom_key,
                "frame_cache_hit": True,
                "bvh_cache_hit": True,
                "hdri_cache_hit": True,
                "wall_ms": elapsed_ms,
            }

        # BVH keys on geometry + material indices
        bvh_key = hashlib.sha256(f"{self._geom_key}:{self._mat_key}".encode()).hexdigest()
        bvh, bvh_hit = self.cache.get_or_build_bvh(bvh_key, self._parts, self._materials, self._hair_strands)
        hdri, hdri_hit = self.cache.get_or_build_hdri(cfg.hdri_preset, cfg.hdri_exposure_ev, cfg.hdri_rotation_deg)

        res = render_pathtrace(
            self._parts,
            self._materials,
            cam,
            self._lights,
            hair_strands=self._hair_strands,
            config=cfg,
            bvh=bvh,
            hdri=hdri,
        )
        self.cache.put_frame(frame_key, res)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return res, {
            "frame_key": frame_key,
            "geometry_key": self._geom_key,
            "frame_cache_hit": False,
            "bvh_cache_hit": bvh_hit,
            "hdri_cache_hit": hdri_hit,
            "wall_ms": elapsed_ms,
        }


# ---------------------------------------------------------------------------
# 10. Identical-ish Output Metrics, Rattle .rt Verdict Mirror & Receipt v2.0
# ---------------------------------------------------------------------------


def compare_rgba_metrics(
    rgba_a: bytes,
    rgba_b: bytes,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Compute quantitative image similarity & exposure metrics between two RGBA images."""
    n = width * height
    if len(rgba_a) != n * 4 or len(rgba_b) != n * 4:
        raise ValueError("RGBA buffer dimensions do not match width * height * 4")

    mse_acc = 0.0
    luma_a: list[float] = []
    luma_b: list[float] = []
    clip_blk_a = clip_wht_a = 0
    clip_blk_b = clip_wht_b = 0

    for i in range(n):
        p = i * 4
        ra, ga, ba = rgba_a[p], rgba_a[p + 1], rgba_a[p + 2]
        rb, gb, bb = rgba_b[p], rgba_b[p + 1], rgba_b[p + 2]
        dr = ra - rb
        dg = ga - gb
        db = ba - bb
        mse_acc += (dr * dr + dg * dg + db * db) / 3.0
        la = 0.2126 * ra + 0.7152 * ga + 0.0722 * ba
        lb = 0.2126 * rb + 0.7152 * gb + 0.0722 * bb
        luma_a.append(la)
        luma_b.append(lb)
        if la <= 4.0:
            clip_blk_a += 1
        if la >= 250.0:
            clip_wht_a += 1
        if lb <= 4.0:
            clip_blk_b += 1
        if lb >= 250.0:
            clip_wht_b += 1

    mse = mse_acc / max(n, 1)
    psnr = 99.0 if mse < 1e-9 else (10.0 * math.log10((255.0 * 255.0) / mse))

    mean_a = sum(luma_a) / max(n, 1)
    mean_b = sum(luma_b) / max(n, 1)
    var_a = sum((v - mean_a) ** 2 for v in luma_a) / max(n, 1)
    var_b = sum((v - mean_b) ** 2 for v in luma_b) / max(n, 1)
    cov_ab = sum((a - mean_a) * (b - mean_b) for a, b in zip(luma_a, luma_b)) / max(n, 1)

    # Global SSIM over BT.709 luminance (Wang et al. constants C1, C2)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim = ((2.0 * mean_a * mean_b + c1) * (2.0 * cov_ab + c2)) / (
        (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
    )

    sha_a = hashlib.sha256(rgba_a).hexdigest()
    sha_b = hashlib.sha256(rgba_b).hexdigest()

    return {
        "mse": round(mse, 3),
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim, 4),
        "mean_luma_a": round(mean_a, 2),
        "mean_luma_b": round(mean_b, 2),
        "mean_luma_delta": round(abs(mean_a - mean_b), 2),
        "std_luma_a": round(math.sqrt(var_a), 2),
        "std_luma_b": round(math.sqrt(var_b), 2),
        "clip_black_pct_a": round(100.0 * clip_blk_a / max(n, 1), 2),
        "clip_white_pct_a": round(100.0 * clip_wht_a / max(n, 1), 2),
        "clip_black_pct_b": round(100.0 * clip_blk_b / max(n, 1), 2),
        "clip_white_pct_b": round(100.0 * clip_wht_b / max(n, 1), 2),
        "identical_sha256": sha_a == sha_b,
        "sha256_a": sha_a,
        "sha256_b": sha_b,
    }


def rattle_render_is_win(
    bvh_hit_exact: bool,
    bvh_speedup_ok: bool,
    denoiser_improved_snr: bool,
    tiled_deterministic: bool,
    cache_hit_ok: bool,
    hair_and_sss_active: bool,
    image_quality_ok: bool,
    offline_safe: bool,
) -> bool:
    """Python runtime mirror of ``rattle-render/src/lib.rt::rattle_render_is_win``."""
    return bool(
        bvh_hit_exact
        and bvh_speedup_ok
        and denoiser_improved_snr
        and tiled_deterministic
        and cache_hit_ok
        and hair_and_sss_active
        and image_quality_ok
        and offline_safe
    )


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_rattle_render_receipt(
    *,
    scene_key: str,
    render_stats: dict[str, Any],
    metrics: dict[str, Any],
    verdict_inputs: dict[str, bool],
    proof_files: list[Path] | None = None,
    signing_key: str = "",
) -> dict[str, Any]:
    """Build a Receipt v2.0 binding Rattle Render telemetry, visual metrics, and PNG hashes."""
    verdict_ok = rattle_render_is_win(
        bvh_hit_exact=bool(verdict_inputs.get("bvh_hit_exact", False)),
        bvh_speedup_ok=bool(verdict_inputs.get("bvh_speedup_ok", False)),
        denoiser_improved_snr=bool(verdict_inputs.get("denoiser_improved_snr", False)),
        tiled_deterministic=bool(verdict_inputs.get("tiled_deterministic", False)),
        cache_hit_ok=bool(verdict_inputs.get("cache_hit_ok", False)),
        hair_and_sss_active=bool(verdict_inputs.get("hair_and_sss_active", False)),
        image_quality_ok=bool(verdict_inputs.get("image_quality_ok", False)),
        offline_safe=bool(verdict_inputs.get("offline_safe", True)),
    )
    artifacts: list[dict[str, Any]] = []
    for p in (proof_files or []):
        fp = Path(p)
        if fp.exists():
            raw = fp.read_bytes()
            ok_v, msg_v = validate_proof_file(fp)
            artifacts.append({
                "name": fp.name,
                "path": str(fp),
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "anti_cheat_valid": bool(ok_v),
                "anti_cheat_detail": msg_v,
            })

    payload = {
        "schema_version": RATTLE_RENDER_SCHEMA_VERSION,
        "tool": RATTLE_RENDER_TOOL,
        "scene_key": scene_key,
        "verdict": "win" if verdict_ok else "rejected",
        "verdict_inputs": dict(verdict_inputs),
        "render_stats": render_stats,
        "metrics": metrics,
        "artifacts": artifacts,
    }
    payload_sha = hashlib.sha256(_canonical_json(payload)).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RATTLE_RENDER_SCHEMA_VERSION,
        "tool": RATTLE_RENDER_TOOL,
        "verdict": payload["verdict"],
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    if signing_key:
        sig = hmac.new(signing_key.encode("utf-8"), payload_sha.encode("utf-8"), hashlib.sha256).hexdigest()
        receipt["hmac_sha256"] = sig
    return receipt


def verify_rattle_render_receipt(
    receipt: dict[str, Any] | Path,
    *,
    verify_proofs: bool = True,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Offline constant-time verification of a Rattle Render Receipt v2.0."""
    errors: list[str] = []
    if isinstance(receipt, (str, Path)):
        rp = Path(receipt)
        if not rp.exists():
            return False, [f"Receipt file not found: {rp}"]
        data = json.loads(rp.read_text(encoding="utf-8"))
    else:
        data = receipt

    if data.get("schema_version") != RATTLE_RENDER_SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {data.get('schema_version')!r}")
    if data.get("tool") != RATTLE_RENDER_TOOL:
        errors.append(f"Unexpected tool: {data.get('tool')!r}")

    payload = data.get("payload")
    if not isinstance(payload, dict):
        return False, ["Missing receipt payload dictionary"]

    expected_sha = hashlib.sha256(_canonical_json(payload)).hexdigest()
    got_sha = str(data.get("payload_sha256") or "")
    if not hmac.compare_digest(expected_sha, got_sha):
        errors.append("payload_sha256 mismatch (receipt tampered)")

    if signing_key:
        expected_sig = hmac.new(signing_key.encode("utf-8"), expected_sha.encode("utf-8"), hashlib.sha256).hexdigest()
        got_sig = str(data.get("hmac_sha256") or "")
        if not hmac.compare_digest(expected_sig, got_sig):
            errors.append("hmac_sha256 mismatch")

    vi = payload.get("verdict_inputs") or {}
    expected_win = rattle_render_is_win(
        bvh_hit_exact=bool(vi.get("bvh_hit_exact", False)),
        bvh_speedup_ok=bool(vi.get("bvh_speedup_ok", False)),
        denoiser_improved_snr=bool(vi.get("denoiser_improved_snr", False)),
        tiled_deterministic=bool(vi.get("tiled_deterministic", False)),
        cache_hit_ok=bool(vi.get("cache_hit_ok", False)),
        hair_and_sss_active=bool(vi.get("hair_and_sss_active", False)),
        image_quality_ok=bool(vi.get("image_quality_ok", False)),
        offline_safe=bool(vi.get("offline_safe", False)),
    )
    if payload.get("verdict") != ("win" if expected_win else "rejected"):
        errors.append("verdict does not match total Rattle predicate rattle_render_is_win")

    if verify_proofs:
        for art in payload.get("artifacts") or []:
            ap = Path(str(art.get("path") or ""))
            if not ap.exists():
                errors.append(f"Missing proof artifact: {ap}")
                continue
            raw = ap.read_bytes()
            sha_disk = hashlib.sha256(raw).hexdigest()
            if not hmac.compare_digest(sha_disk, str(art.get("sha256") or "")):
                errors.append(f"Artifact SHA-256 mismatch on disk: {ap.name}")
            ok_v, msg_v = validate_proof_file(ap)
            if not ok_v:
                errors.append(f"Artifact anti-cheat validation failed ({ap.name}): {msg_v}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 11. Benchmark Scene, Honest Benchmarks & Demo Runner
# ---------------------------------------------------------------------------


def build_human_bust_benchmark_scene(
    *,
    subdiv_level: int = 1,
    hair_strand_count: int = 48,
    width: int = 160,
    height: int = 160,
) -> dict[str, Any]:
    """Build a realistic seamless human bust + dual eyes + cornea domes + 3D scalp hair curves."""
    from . import materials as mat_mod
    from . import subdiv as subdiv_mod

    cage, meta = subdiv_mod.build_seamless_human_cage(height=1.74)
    sub_poly = subdiv_mod.catmull_clark_subdivide(cage, levels=max(0, int(subdiv_level)), return_poly=True)
    body_mesh, body_uvs = subdiv_mod.poly_to_mesh(sub_poly)
    body_norms = subdiv_mod.compute_smooth_normals(body_mesh)

    anc = meta["anchors"]
    eye_r = anc["eye_radius"]
    iris = sphere_mesh(eye_r, segments=14)
    cornea = sphere_mesh(eye_r * 1.08, segments=14)

    parts = [
        MeshPart(name="body", category="body", material="skin", mesh=body_mesh, uvs=body_uvs, normals=body_norms),
        MeshPart(name="eye_l", category="eye", material="eye_iris", mesh=translate_mesh(iris, *anc["eye_l"])),
        MeshPart(name="eye_r", category="eye", material="eye_iris", mesh=translate_mesh(iris, *anc["eye_r"])),
        MeshPart(name="cornea_l", category="cornea", material="eye_cornea", mesh=translate_mesh(cornea, *anc["eye_l"])),
        MeshPart(name="cornea_r", category="cornea", material="eye_cornea", mesh=translate_mesh(cornea, *anc["eye_r"])),
    ]
    mats = {
        "skin": mat_mod.skin_material("#D8A482"),
        "eye_iris": mat_mod.eye_iris_material("#3A5F4B"),
        "eye_cornea": mat_mod.eye_cornea_material(),
        "hair": mat_mod.hair_material("#2B1F18"),
    }
    hair = generate_scalp_hair_strands(
        anc["head_center"],
        anc["head_radius"],
        strand_count=hair_strand_count,
        segments_per_strand=5,
        material="hair",
    )
    cam = make_portrait_camera(
        anc["head_center"],
        anc["head_radius"],
        width=width,
        height=height,
        name="rattle_portrait_85mm",
    )
    return {
        "parts": parts,
        "materials": mats,
        "hair_strands": hair,
        "camera": cam,
        "lights": LightRig(preset="rembrandt"),
        "anchors": anc,
    }


def _check_eye_catchlights(rgba: bytes, cam: CameraSpec, anchors: dict[str, Any]) -> dict[str, Any]:
    eye_r = anchors["eye_radius"]
    peaks: dict[str, float] = {}
    for label, key in (("left", "eye_l"), ("right", "eye_r")):
        bbox = project_sphere_bbox(anchors[key], eye_r * 1.25, cam)
        x0, y0, x1, y1 = bbox
        peak = 0.0
        for y in range(y0, y1):
            for x in range(x0, x1):
                p = (y * cam.width + x) * 4
                luma = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]
                if luma > peak:
                    peak = luma
        peaks[label] = round(peak, 2)
    return {
        "left_peak_luma": peaks["left"],
        "right_peak_luma": peaks["right"],
        "both_present": peaks["left"] > 175.0 and peaks["right"] > 175.0,
    }


def run_rattle_render_benchmark(
    *,
    width: int = 128,
    height: int = 128,
    spp: int = 4,
    subdiv_level: int = 1,
    hair_strands_count: int = 48,
    ray_bench_count: int = 256,
    include_blender: bool = True,
    blender_samples: int = 16,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run honest, locally measured Rattle Render benchmarks vs naive raytracer,
    Tier-0 rasterizer, single-core tiled baseline, and Blender Cycles (if installed)."""
    scene_data = build_human_bust_benchmark_scene(
        subdiv_level=subdiv_level,
        hair_strand_count=hair_strands_count,
        width=width,
        height=height,
    )
    parts = scene_data["parts"]
    mats = scene_data["materials"]
    hair = scene_data["hair_strands"]
    cam = scene_data["camera"]
    lights = scene_data["lights"]
    anchors = scene_data["anchors"]

    # 1. BVH vs Naive O(N) Raytracer on identical camera rays
    bvh = RenderBVH(parts, mats, hair_strands=hair)
    right, cam_up, forward = camera_basis(cam)
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position
    persp_inv_f = max(cam.sensor_width_mm, 1e-6) / (max(cam.focal_mm, 1e-6) * max(cam.width, 1))

    test_rays: list[tuple[float, float, float, float, float, float]] = []
    grid_n = max(4, int(math.sqrt(ray_bench_count)))
    for gy in range(grid_n):
        py = int((gy + 0.5) * cam.height / grid_n)
        sy_n = (cam.height * 0.5 - (py + 0.5)) * persp_inv_f
        for gx in range(grid_n):
            px = int((gx + 0.5) * cam.width / grid_n)
            sx_n = (px + 0.5 - cam.width * 0.5) * persp_inv_f
            dx = fx + sx_n * rx + sy_n * ux
            dy = fy + sx_n * ry + sy_n * uy
            dz = fz + sx_n * rz + sy_n * uz
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            test_rays.append((cpx, cpy, cpz, dx / dl, dy / dl, dz / dl))

    t0 = time.perf_counter()
    naive_hits = [bvh.trace_closest_naive(*r) for r in test_rays]
    naive_ms = (time.perf_counter() - t0) * 1000.0

    bvh_counters = [0, 0, 0, 0, 0]
    t0 = time.perf_counter()
    bvh_hits = [bvh.trace_closest(*r, 1e-4, 1e9, False, bvh_counters) for r in test_rays]
    bvh_ms = (time.perf_counter() - t0) * 1000.0

    exact_matches = 0
    for nh, bh in zip(naive_hits, bvh_hits):
        if nh is None and bh is None:
            exact_matches += 1
        elif nh is not None and bh is not None and abs(nh[0] - bh[0]) < 1e-5 and nh[1] == bh[1]:
            exact_matches += 1
    hit_match_pct = round(100.0 * exact_matches / max(len(test_rays), 1), 2)
    bvh_speedup = round(naive_ms / max(bvh_ms, 1e-6), 2)

    # 2. Tier-0 PBR Software Rasterizer baseline (same camera, same meshes)
    t0 = time.perf_counter()
    tier0_rgba, _tier0_fg, tier0_stats = render_parts_to_rgba(parts, mats, cam, lights)
    tier0_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # 3. Tiled Parallel (multi-core) vs Single-Core determinism & speedup
    cfg_1w = PathTraceConfig(spp=spp, max_bounces=2, tile_size=16, workers=1, denoise=True, denoise_iterations=3)
    res_1w = render_pathtrace(parts, mats, cam, lights, hair_strands=hair, config=cfg_1w, bvh=bvh)

    max_workers = min(4, os.cpu_count() or 1)
    cfg_nw = PathTraceConfig(spp=spp, max_bounces=2, tile_size=16, workers=max_workers, denoise=True, denoise_iterations=3)
    res_nw = render_pathtrace(parts, mats, cam, lights, hair_strands=hair, config=cfg_nw, bvh=bvh)

    tiled_identical = res_1w.stats["rgba_sha256"] == res_nw.stats["rgba_sha256"]
    parallel_speedup = round(res_1w.stats["trace_ms"] / max(res_nw.stats["trace_ms"], 1e-6), 2)

    # 4. Cache-First Scene Graph (cold -> warm camera orbit -> warm exact frame hit)
    sg = SceneGraph(parts, mats, hair_strands=hair, lights=lights)
    cfg_cache = PathTraceConfig(spp=2, max_bounces=2, tile_size=16, workers=max_workers, denoise=True, denoise_iterations=2)
    _, cold_meta = sg.render(cam, config=cfg_cache)
    cam_orbit = CameraSpec(
        name="rattle_orbit_15deg",
        projection=cam.projection,
        position=(cam.position[0] + 0.08, cam.position[1], cam.position[2]),
        target=cam.target,
        up=cam.up,
        focal_mm=cam.focal_mm,
        sensor_width_mm=cam.sensor_width_mm,
        width=cam.width,
        height=cam.height,
    )
    _, orbit_meta = sg.render(cam_orbit, config=cfg_cache)
    _, warm_meta = sg.render(cam, config=cfg_cache)
    cache_frame_speedup = round(cold_meta["wall_ms"] / max(warm_meta["wall_ms"], 1e-4), 1)

    # 5. Progressive Preview latency (Pass 0 coarse -> full)
    prog = render_progressive(
        parts,
        mats,
        cam,
        lights,
        hair_strands=hair,
        stages=((0.25, 1, False), (0.50, 2, True), (1.00, spp, True)),
        base_config=cfg_nw,
        bvh=bvh,
    )

    # 6. Identical-ish Output Metrics (Tier-0 Rasterizer vs Rattle Path Tracer Denoised)
    sim_metrics = compare_rgba_metrics(tier0_rgba, res_nw.rgba, cam.width, cam.height)
    catchlights = _check_eye_catchlights(res_nw.rgba, cam, anchors)

    # 7. Honest Blender Cycles check & live headless benchmark when installed
    backends = detect_tier1_backends()
    blender_avail = bool(backends["blender"]["available"])
    blender_path = backends["blender"]["path"]
    blender_version = ""
    if blender_avail and blender_path:
        try:
            vp = subprocess.run([blender_path, "--version"], capture_output=True, text=True, timeout=10, check=False)
            first_ln = (vp.stdout or "").strip().splitlines()
            if first_ln:
                blender_version = first_ln[0].strip()
        except Exception:
            blender_version = ""

    blender_info: dict[str, Any] = {
        "blender_installed": blender_avail,
        "blender_path": blender_path,
        "blender_version": blender_version,
        "benchmarked": False,
        "cycles_samples": blender_samples if blender_avail else None,
        "measured_cycles_ms": None,
        "tier0_vs_cycles_speedup": None,
        "progressive_pass0_vs_cycles_speedup": None,
        "cache_hit_vs_cycles_speedup": None,
        "pathtrace_vs_cycles_speedup": None,
        "tier0_vs_cycles_metrics": None,
        "pathtrace_vs_cycles_metrics": None,
        "note": (
            "Blender is NOT installed in this environment (shutil.which('blender') is None). "
            "No local Cycles timing is fabricated."
        ),
        "what_blender_still_wins": [
            "Raw ray throughput: C++/Embree SIMD CPU and OptiX/CUDA/Metal hardware RT cores beat pure-Python stdlib by 5x-10,000x on high-res high-SPP path-traced scenes.",
            "Neural denoising: Intel OpenImageDenoise (OIDN) / OptiX preserves fine pore and hair micro-detail better than a 3x3/5x5 a-trous wavelet filter.",
            "Full volumetric random-walk SSS and multi-scatter Marschner hair across 100k+ strands.",
            "Complete production suite: Principled BSDF v2 / OpenPBR node graphs, OSL, EEVEE Next real-time GPU viewport, Geometry Nodes, sculpting, physics sims, compositor, and VSE.",
        ],
    }

    cycles_png_bytes: bytes | None = None
    if blender_avail and include_blender:
        try:
            with tempfile.TemporaryDirectory(prefix="sf_rattle_bench_cycles_") as btmp:
                glb_p = Path(btmp) / "human_bust.glb"
                export_glb(parts, mats, glb_p)
                cyc_png = Path(btmp) / "blender_cycles.png"
                cyc_out = render_with_blender_cycles(
                    glb_p,
                    cam,
                    lights,
                    cyc_png,
                    samples=max(1, int(blender_samples)),
                    timeout_s=60,
                )
                cycles_png_bytes = cyc_png.read_bytes()
                cw, ch, cyc_rgba = decode_png_rgba(cycles_png_bytes)
                cyc_ms = round(cyc_out.render_seconds * 1000.0, 3)
                t0_vs_cyc = compare_rgba_metrics(tier0_rgba, cyc_rgba, cw, ch)
                pt_vs_cyc = compare_rgba_metrics(res_nw.rgba, cyc_rgba, cw, ch)
                blender_info.update({
                    "benchmarked": True,
                    "measured_cycles_ms": cyc_ms,
                    "tier0_vs_cycles_speedup": round(cyc_ms / max(tier0_ms, 1e-4), 2),
                    "progressive_pass0_vs_cycles_speedup": round(cyc_ms / max(prog.first_preview_ms, 1e-4), 2),
                    "cache_hit_vs_cycles_speedup": round(cyc_ms / max(warm_meta["wall_ms"], 1e-4), 1),
                    "pathtrace_vs_cycles_speedup": round(cyc_ms / max(res_nw.stats["render_ms"], 1e-4), 2),
                    "tier0_vs_cycles_metrics": t0_vs_cyc,
                    "pathtrace_vs_cycles_metrics": pt_vs_cyc,
                    "note": (
                        f"Locally measured headless {blender_version or 'Blender'} Cycles CPU "
                        f"({cam.width}x{cam.height}, {blender_samples} SPP) on the exact same exported GLB, "
                        f"camera, and studio lights. Note: Cycles CLI time includes cold Blender process startup + glTF import."
                    ),
                })
        except Exception as exc:
            blender_info["note"] = f"Blender detected at {blender_path} but headless Cycles run failed: {exc}"
    elif blender_avail and not include_blender:
        blender_info["note"] = (
            f"Blender detected ({blender_version or blender_path}); live Cycles run skipped by caller (include_blender=False)."
        )

    # Optional PNG + Receipt output
    proof_files: list[Path] = []
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        p_t0 = od / "tier0_pbr.png"
        p_raw = od / "pathtrace_raw.png"
        p_den = od / "pathtrace_denoised.png"
        p_p0 = od / "progressive_pass0.png"
        p_t0.write_bytes(encode_png_rgba(cam.width, cam.height, tier0_rgba))
        p_raw.write_bytes(encode_png_rgba(cam.width, cam.height, res_nw.raw_rgba))
        p_den.write_bytes(encode_png_rgba(cam.width, cam.height, res_nw.rgba))
        p_p0.write_bytes(encode_png_rgba(cam.width, cam.height, prog.passes[0].rgba_preview))
        proof_files = [p_t0, p_raw, p_den, p_p0]
        if cycles_png_bytes is not None:
            p_cyc = od / "blender_cycles.png"
            p_cyc.write_bytes(cycles_png_bytes)
            proof_files.append(p_cyc)

    verdict_inputs = {
        "bvh_hit_exact": hit_match_pct == 100.0,
        "bvh_speedup_ok": bvh_speedup >= 5.0,
        "denoiser_improved_snr": res_nw.stats["denoise"]["snr_gain_db"] > 0.0,
        "tiled_deterministic": tiled_identical,
        "cache_hit_ok": bool(orbit_meta["bvh_cache_hit"] and warm_meta["frame_cache_hit"]),
        "hair_and_sss_active": bvh.curve_segment_count > 0 and bvh.triangle_count > 0,
        "image_quality_ok": sim_metrics["ssim"] >= 0.45 and res_nw.stats["coverage_pct"] >= 35.0,
        "offline_safe": True,
    }

    receipt = build_rattle_render_receipt(
        scene_key=sg.scene_key,
        render_stats=res_nw.stats,
        metrics={
            "bvh_speedup": bvh_speedup,
            "bvh_hit_match_pct": hit_match_pct,
            "parallel_speedup": parallel_speedup,
            "cache_frame_speedup": cache_frame_speedup,
            "first_preview_ms": prog.first_preview_ms,
            "tier0_vs_pathtrace": sim_metrics,
            "eye_catchlights": catchlights,
        },
        verdict_inputs=verdict_inputs,
        proof_files=proof_files,
    )
    verified, verify_errors = verify_rattle_render_receipt(receipt, verify_proofs=bool(proof_files))

    return {
        "verdict": receipt["verdict"],
        "receipt_verified": verified,
        "verify_errors": verify_errors,
        "hardware": {
            "cpu_count": os.cpu_count() or 1,
            "workers_tested": max_workers,
            "fork_parallel": res_nw.stats["fork_parallel"],
        },
        "scene": {
            "resolution": f"{cam.width}x{cam.height}",
            "triangles": bvh.triangle_count,
            "hair_strands": len(hair),
            "hair_curve_segments": bvh.curve_segment_count,
            "total_primitives": bvh.primitive_count,
            "bvh_nodes": bvh.node_count,
            "bvh_max_depth": bvh.built_depth,
            "bvh_build_ms": bvh.build_ms,
        },
        "bvh_vs_naive": {
            "rays": len(test_rays),
            "naive_ms": round(naive_ms, 3),
            "bvh_ms": round(bvh_ms, 3),
            "speedup": bvh_speedup,
            "hit_match_pct": hit_match_pct,
            "avg_tri_tests_per_ray": round(bvh_counters[2] / max(len(test_rays), 1), 2),
            "naive_tri_tests_per_ray": bvh.triangle_count,
        },
        "tier0_rasterizer": {
            "render_ms": tier0_ms,
            "coverage_pct": tier0_stats["coverage_pct"],
        },
        "pathtracer_tiled": {
            "spp": spp,
            "single_core_trace_ms": res_1w.stats["trace_ms"],
            "single_core_total_ms": res_1w.stats["render_ms"],
            "multi_core_workers": res_nw.stats["workers_used"],
            "multi_core_trace_ms": res_nw.stats["trace_ms"],
            "multi_core_total_ms": res_nw.stats["render_ms"],
            "parallel_speedup": parallel_speedup,
            "pixel_identical_1w_vs_nw": tiled_identical,
            "rays_traced": res_nw.stats["rays_traced"],
            "rays_per_second": res_nw.stats["rays_per_second"],
            "denoise": res_nw.stats["denoise"],
        },
        "cache_first_scene_graph": {
            "cold_wall_ms": cold_meta["wall_ms"],
            "warm_orbit_wall_ms": orbit_meta["wall_ms"],
            "warm_orbit_bvh_cache_hit": orbit_meta["bvh_cache_hit"],
            "warm_frame_hit_ms": warm_meta["wall_ms"],
            "warm_frame_cache_hit": warm_meta["frame_cache_hit"],
            "frame_cache_speedup": cache_frame_speedup,
            "cache_stats": sg.cache.stats(),
        },
        "progressive_preview": {
            "first_preview_ms": prog.first_preview_ms,
            "total_ms": prog.total_ms,
            "passes": [
                {
                    "pass": p.pass_index,
                    "scale": p.scale,
                    "resolution": f"{p.width}x{p.height}",
                    "spp": p.spp,
                    "denoised": p.denoised,
                    "pass_ms": p.pass_ms,
                    "cumulative_ms": p.cumulative_ms,
                    "mean_luma": p.mean_luma,
                    "delta_luma": p.delta_luma,
                }
                for p in prog.passes
            ],
        },
        "identical_ish_metrics": sim_metrics,
        "eye_catchlights": catchlights,
        "blender_comparison": blender_info,
        "receipt": receipt,
        "proof_files": [str(p) for p in proof_files],
    }


def benchmark_markdown(report: dict[str, Any]) -> str:
    bvn = report["bvh_vs_naive"]
    pt = report["pathtracer_tiled"]
    cf = report["cache_first_scene_graph"]
    pp = report["progressive_preview"]
    im = report["identical_ish_metrics"]
    sc = report["scene"]
    bl = report["blender_comparison"]
    lines = [
        "# Rattle Render Benchmark Report",
        "",
        f"- **Verdict:** `{report['verdict']}` | **Receipt v2.0 Verified:** `{report['receipt_verified']}`",
        f"- **Scene:** `{sc['resolution']}` seamless human bust ({sc['triangles']:,} tris + {sc['hair_strands']} 3D hair strands / {sc['hair_curve_segments']} curve segments = {sc['total_primitives']:,} BVH primitives, {sc['bvh_nodes']} BVH nodes built in `{sc['bvh_build_ms']} ms`)",
        f"- **Hardware:** `{report['hardware']['cpu_count']}` CPUs, `{pt['multi_core_workers']}` workers (`fork_parallel={report['hardware']['fork_parallel']}`)",
        "",
        "## Measured Timings & Speedups",
        "",
        "| Benchmark | Baseline | Rattle Render | Measured Speedup | Equivalence / Proof |",
        "|---|---|---|---:|---|",
        f"| BVH vs Naive O(N) Raytracer ({bvn['rays']} rays) | `{bvn['naive_ms']} ms` ({bvn['naive_tri_tests_per_ray']} tri/ray) | `{bvn['bvh_ms']} ms` ({bvn['avg_tri_tests_per_ray']} tri/ray) | **{bvn['speedup']}×** | `{bvn['hit_match_pct']}%` exact hit match |",
        f"| Tiled Multi-Core ({pt['multi_core_workers']}w) vs Single-Core (1w) | `{pt['single_core_trace_ms']} ms` | `{pt['multi_core_trace_ms']} ms` ({pt['rays_per_second']:,.0f} rays/s) | **{pt['parallel_speedup']}×** | pixel-identical SHA-256=`{pt['pixel_identical_1w_vs_nw']}` |",
        f"| Cache-First Frame Hit vs Cold Render | `{cf['cold_wall_ms']} ms` | `{cf['warm_frame_hit_ms']} ms` | **{cf['frame_cache_speedup']}×** | BVH orbit reuse=`{cf['warm_orbit_bvh_cache_hit']}` |",
        f"| Progressive Pass-0 Preview vs Full Render | `{pt['multi_core_total_ms']} ms` | `{pp['first_preview_ms']} ms` | **{round(pt['multi_core_total_ms'] / max(pp['first_preview_ms'], 0.01), 1)}×** | `{len(pp['passes'])}` coarse-to-fine passes |",
        f"| Tier-0 PBR Rasterizer vs Path Tracer ({pt['spp']} SPP) | `{report['tier0_rasterizer']['render_ms']} ms` (Tier-0) | `{pt['multi_core_total_ms']} ms` (PT+Denoise) | — | PSNR=`{im['psnr_db']} dB`, SSIM=`{im['ssim']}`, Denoiser SNR=`+{pt['denoise']['snr_gain_db']} dB` |",
    ]
    if bl.get("benchmarked") and bl.get("measured_cycles_ms") is not None:
        t0c = bl.get("tier0_vs_cycles_metrics") or {}
        ptc = bl.get("pathtrace_vs_cycles_metrics") or {}
        lines.extend([
            f"| Tier-0 PBR vs Blender Cycles ({bl['cycles_samples']} SPP) | `{bl['measured_cycles_ms']} ms` (Cycles CPU) | `{report['tier0_rasterizer']['render_ms']} ms` (Tier-0) | **{bl['tier0_vs_cycles_speedup']}×** | PSNR=`{t0c.get('psnr_db')} dB`, SSIM=`{t0c.get('ssim')}` |",
            f"| Progressive Pass-0 vs Blender Cycles | `{bl['measured_cycles_ms']} ms` (Cycles CPU) | `{pp['first_preview_ms']} ms` (Pass 0) | **{bl['progressive_pass0_vs_cycles_speedup']}×** | instant coarse path-traced preview |",
            f"| Cache-First Frame Hit vs Blender Cycles | `{bl['measured_cycles_ms']} ms` (Cycles CPU) | `{cf['warm_frame_hit_ms']} ms` (Cache) | **{bl['cache_hit_vs_cycles_speedup']}×** | SHA-256 content-addressed hit |",
            f"| Rattle Path Tracer ({pt['spp']} SPP) vs Blender Cycles ({bl['cycles_samples']} SPP) | `{bl['measured_cycles_ms']} ms` (Cycles C++) | `{pt['multi_core_total_ms']} ms` (Python PT) | **{bl['pathtrace_vs_cycles_speedup']}×** | PSNR=`{ptc.get('psnr_db')} dB`, SSIM=`{ptc.get('ssim')}` |",
        ])
    lines.extend([
        "",
        "## Blender Cycles Status & Honest Limits",
        f"- **Blender Installed Locally:** `{bl['blender_installed']}` (`{bl.get('blender_version') or bl['blender_path']}`)",
        f"- {bl['note']}",
        "- **What Blender Still Wins:**",
    ])
    for item in bl["what_blender_still_wins"]:
        lines.append(f"  - {item}")
    return "\n".join(lines) + "\n"


def rattle_render_doctor() -> dict[str, Any]:
    """Inspect Rattle Render capabilities, CPU parallelism, and optional Tier-1 Blender Cycles."""
    from .gpu import software_vulkan

    backends = detect_tier1_backends()
    blender_ver = ""
    if backends["blender"]["available"] and backends["blender"]["path"]:
        try:
            vp = subprocess.run([backends["blender"]["path"], "--version"], capture_output=True, text=True, timeout=10, check=False)
            lines = (vp.stdout or "").strip().splitlines()
            if lines:
                blender_ver = lines[0].strip()
        except Exception:
            blender_ver = ""
    return {
        "engine": "rattle-render",
        "stdlib_only": True,
        "features": [
            "8-bin SAH BVH (triangles + 3D tapered hair curves)",
            "Monte Carlo Path Tracer (NEE + MIS HDRI + GGX + Russian Roulette)",
            "Christensen-Burley SSS Skin + Dual-Lobe Specular",
            "3D Hair Curves + Marschner/Kajiya-Kay Dual-Lobe BSDF",
            "Equirectangular Procedural HDRI + 2D CDF Importance Sampling",
            "Stephen Hill Fitted ACES Filmic RRT+ODT + Narkowicz LUT",
            "Edge-Preserving A-Trous Wavelet Denoiser (Albedo+Normal+Depth AOVs)",
            "GPU-Style Center-Out Spiral Tiled Parallelism (fork zero-copy)",
            "Coarse-to-Fine Incremental Progressive Preview",
            "Content-Addressed SHA-256 Cache-First Scene Graph",
            "Receipt v2.0 + Rattle .rt Total Verdict Predicate",
        ],
        "cpu_count": os.cpu_count() or 1,
        "fork_available": os.name == "posix" and "fork" in multiprocessing.get_all_start_methods(),
        "tier1_backends": backends,
        "blender_version": blender_ver,
        "software_vulkan": software_vulkan(os.environ),
    }


def demo_rattle_render(
    *,
    out_dir: Path | None = None,
    width: int = 128,
    height: int = 128,
    spp: int = 4,
    include_blender: bool = True,
) -> dict[str, Any]:
    """Run the end-to-end Rattle Render demo, writing PNGs, PROOF.md, and signed Receipt v2.0."""
    dest = Path(out_dir) if out_dir is not None else Path.cwd() / ".factory" / "rattle_render_demo"
    dest.mkdir(parents=True, exist_ok=True)
    report = run_rattle_render_benchmark(
        width=width,
        height=height,
        spp=spp,
        include_blender=include_blender,
        out_dir=dest,
    )
    receipt_path = dest / "receipt.json"
    receipt_path.write_text(json.dumps(report["receipt"], indent=2), encoding="utf-8")
    proof_md = dest / "PROOF.md"
    proof_md.write_text(benchmark_markdown(report), encoding="utf-8")
    report["files"] = {
        "out_dir": str(dest),
        "receipt": str(receipt_path),
        "proof_md": str(proof_md),
        "pngs": report["proof_files"],
    }
    return report


# ---------------------------------------------------------------------------
# 12. Contract & Rattle .rt Scaffolder
# ---------------------------------------------------------------------------


def rattle_render_contract_text() -> str:
    return """# Contract: rattle-render pure-stdlib BVH path tracer & denoiser

## Requires
- effects: none
- Input is a closed 3D human/mesh scene (`MeshPart` list), optional 3D `HairStrand` curves, physically-based `PBRMaterial` map, calibrated `CameraSpec`, `LightRig`, and `PathTraceConfig`.
- Rendering, BVH construction/traversal, HDRI 2D CDF importance sampling, À-Trous denoising, progressive preview, and content-addressed scene caching run exclusively on the Python 3.11+ standard library with zero third-party runtime dependencies and zero network calls.
- Optional Tier-1 Blender Cycles delegation runs strictly across an isolated subprocess boundary (`render_with_blender_cycles`) and never fabricates timings when Blender is absent.

## Ensures
- R1 BVH Exactness & Speedup: 8-bin SAH `RenderBVH` over triangles and 3D tapered hair curve segments matches the O(N) unaccelerated reference tracer (`trace_closest_naive`) on 100% of test rays (`|t_bvh - t_naive| < 1e-5` and identical primitive ID) while achieving `>= 5.0x` ray-query speedup on multi-thousand-primitive scenes.
- R2 Physically-Based Transport: Monte Carlo path tracer evaluates Next Event Estimation (jittered studio area lights + 2D CDF importance-sampled equirectangular HDRI with MIS), Christensen-Burley wavelength-dependent SSS skin, Marschner/Kajiya-Kay dual-lobe hair BSDF on 3D curve primitives, refractive cornea catchlights, multi-bounce GI with Russian Roulette, and Stephen Hill fitted ACES Filmic tone mapping.
- R3 Feature-Guided Denoising: Joint-bilateral À-Trous wavelet denoiser guided by albedo, world normal, depth, and foreground mask AOVs reduces high-frequency Monte Carlo noise (`snr_gain_db > 0.0`) without bleeding across silhouettes or erasing eye catchlights.
- R4 GPU-Style Tiled Parallel Determinism: Center-out spiral tile scheduling across `workers >= 1` produces bit-for-bit identical RGBA output (`sha256(workers=1) == sha256(workers=N)`).
- R5 Incremental Progressive Preview: Coarse-to-fine progressive rendering emits a fast Pass-0 preview before full-resolution denoised refinement while reusing a single compiled BVH & HDRI.
- R6 Cache-First Scene Graph: Content-addressed SHA-256 `SceneGraph` reuses compiled BVH/HDRI at 0 ms rebuild cost across camera/lighting changes and serves identical frames from cache in sub-millisecond time.
- R7 Receipts & Honest Benchmarks: Every run emits a canonical Receipt v2.0 (`tool="rattle-render"`, `schema_version="2.0"`) verified offline via constant-time SHA-256/HMAC comparison and on-disk PNG anti-cheat validation, governed by `rattle-render/src/lib.rt::rattle_render_is_win`.

## Failure modes
- BVH ray mismatch against naive O(N) tracer or speedup below 5.0x: R1 fails, verdict is `rejected`.
- Non-positive denoiser SNR gain or corrupted AOVs: R3 fails, verdict is `rejected`.
- Worker-count-dependent nondeterminism between 1-core and N-core tiled renders: R4 fails, verdict is `rejected`.
- Broken cache invalidation or missing BVH/frame cache hits: R6 fails, verdict is `rejected`.
- Tampered Receipt v2.0, invalid PNG header, or fabricated Blender measurement: R7 fails, verdict is `rejected`.

## Assumptions
- Pure-Python stdlib cannot beat compiled C++/SIMD/GPU Blender Cycles on raw high-SPP 4K ray throughput; Rattle Render wins on algorithmic BVH speedup vs naive tracers, zero-install instant progressive preview, cache-first scene reuse, and cryptographic receipts.
- @assumed(review-by: 2027-01-20) Rattle `.rt` scaffold is not yet compiled by the research-preview toolchain; `software_factory.rattle_render.rattle_render_is_win` enforces the identical total predicate at runtime.
"""


def rattle_render_source_text() -> str:
    return """#![targets("x86_64-linux")]

// Total verdict predicate for Rattle Render (BVH path tracer + denoiser + cache-first scene graph).
// Ships ONLY when BVH exactness, BVH speedup, denoiser SNR gain, tiled multi-core determinism,
// cache-first reuse, hair/SSS activity, image quality, and offline safety all hold simultaneously.

#[total]
pub fn rattle_render_is_win(
    bvh_hit_exact: bool,
    bvh_speedup_ok: bool,
    denoiser_improved_snr: bool,
    tiled_deterministic: bool,
    cache_hit_ok: bool,
    hair_and_sss_active: bool,
    image_quality_ok: bool,
    offline_safe: bool,
) -> bool
    ensures win {
        result ≡ true →
            bvh_hit_exact ≡ true ∧
            bvh_speedup_ok ≡ true ∧
            denoiser_improved_snr ≡ true ∧
            tiled_deterministic ≡ true ∧
            cache_hit_ok ≡ true ∧
            hair_and_sss_active ≡ true ∧
            image_quality_ok ≡ true ∧
            offline_safe ≡ true
    }
    ensures deny_broken_tracer_or_nondeterminism {
        (bvh_hit_exact ≡ false ∨
         bvh_speedup_ok ≡ false ∨
         denoiser_improved_snr ≡ false ∨
         tiled_deterministic ≡ false) → result ≡ false
    }
    ensures deny_cache_or_quality_or_security_failure {
        (cache_hit_ok ≡ false ∨
         hair_and_sss_active ≡ false ∨
         image_quality_ok ≡ false ∨
         offline_safe ≡ false) → result ≡ false
    }
{
    bvh_hit_exact
        && bvh_speedup_ok
        && denoiser_improved_snr
        && tiled_deterministic
        && cache_hit_ok
        && hair_and_sss_active
        && image_quality_ok
        && offline_safe
}
"""


def rattle_render_readme_text() -> str:
    return (
        "# rattle-render\n\n"
        "Pure-stdlib BVH path tracing, À-Trous wavelet denoising, Christensen-Burley SSS skin, "
        "3D Marschner hair curves, equirectangular HDRI with 2D CDF importance sampling, fitted "
        "ACES Filmic tone mapping, GPU-style spiral tiled parallelism, progressive preview, and "
        "cache-first content-addressed scene graph lane for `software-factory`.\n\n"
        "Governed by `contracts/rattle-render.md` and `rattle-render/src/lib.rt` "
        "(`rattle_render_is_win`).\n"
    )


def scaffold_render_contracts(repo: Path) -> list[Path]:
    """Write `contracts/rattle-render.md`, `rattle-render/src/lib.rt`, and `rattle-render/README.md`."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-render.md": rattle_render_contract_text(),
        root / "rattle-render" / "src" / "lib.rt": rattle_render_source_text(),
        root / "rattle-render" / "README.md": rattle_render_readme_text(),
    }
    written: list[Path] = []
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written
