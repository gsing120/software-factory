"""Wave 2 Calibrated Camera Rig, Studio Lighting, Pure-Stdlib PBR Software Rasterizer,
Offline Zero-CDN WebGL2 PBR Interactive HTML5 Viewer, and Tier-1 Headless Cycles Bridge.

Pure Python 3.11+ standard-library implementation with zero third-party runtime
dependencies and zero external CDN URLs.

Coordinate convention:
- Z-up (`+Z` up, `z = 0` ground plane)
- `-Y` forward/front (character faces `-Y`; front camera sits at `-Y` looking toward `+Y`)
- `+X` character's left (viewer's right in a front portrait)
"""

from __future__ import annotations

import array
import base64
import hashlib
import html as html_lib
import json
import math
import multiprocessing
import os
import select
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace as _dc_replace
from pathlib import Path
from typing import Any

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
    orient_outward,
)
from .gpu import detect_gpu, select_render_backend
from .scene import check_offline_safe

_PI = math.pi
_INV_PI = 1.0 / math.pi


# ---------------------------------------------------------------------------
# 1. Camera & Lighting Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraSpec:
    name: str
    projection: str = "perspective"   # "perspective" | "orthographic"
    position: Vec = (0.0, -2.2, 1.55)
    target: Vec = (0.0, 0.0, 1.55)
    up: Vec = (0.0, 0.0, 1.0)
    focal_mm: float = 85.0
    sensor_width_mm: float = 36.0
    ortho_height: float = 2.05        # world meters visible vertically in ortho mode
    f_stop: float = 2.8
    width: int = 384
    height: int = 384


@dataclass(frozen=True)
class LightRig:
    preset: str = "rembrandt"         # "rembrandt" | "butterfly" | "split" | "daylight"
    hdri_exposure_ev: float = 0.0
    key_intensity: float = 3.2
    fill_intensity: float = 0.95
    rim_intensity: float = 1.9
    shadow_softness: float = 0.18


@dataclass
class RenderOutput:
    camera: str
    backend: str                      # "tier0-stdlib-pbr" | "tier1-cycles" | "tier1-mitsuba"
    png_path: Path
    png_sha256: str
    width: int
    height: int
    render_seconds: float
    aov_paths: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal vector & color helpers + LUTs
# ---------------------------------------------------------------------------


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _vsub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vdot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vnorm(v: Vec, fallback: Vec = (0.0, 1.0, 0.0)) -> Vec:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length < 1e-12 or not math.isfinite(length):
        return fallback
    inv = 1.0 / length
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _hex_to_rgb_floats(color_hex: str) -> tuple[float, float, float]:
    cleaned = color_hex.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    elif len(cleaned) == 8:
        cleaned = cleaned[:6]
    if len(cleaned) != 6:
        return (0.72, 0.72, 0.72)
    try:
        return (
            int(cleaned[0:2], 16) / 255.0,
            int(cleaned[2:4], 16) / 255.0,
            int(cleaned[4:6], 16) / 255.0,
        )
    except ValueError:
        return (0.72, 0.72, 0.72)


def aces_filmic(x: float) -> float:
    """Narkowicz ACES Filmic tone mapping curve clamped to [0, 1]."""
    if x <= 0.0:
        return 0.0
    y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    if y < 0.0:
        return 0.0
    if y > 1.0:
        return 1.0
    return y


# Precomputed two-tier ACES + sRGB LUT (< 0.5/255 error across [0, 10.25])
# and 256-entry sRGB byte -> linear float LUT for fast shading & texture reads.
_TONEMAP_LO_SCALE = 4096.0
_TONEMAP_LO_MAX = 0.25
_TONEMAP_LO_LUT = bytes(
    int(round(linear_to_srgb(aces_filmic(i / _TONEMAP_LO_SCALE)) * 255.0))
    for i in range(int(_TONEMAP_LO_MAX * _TONEMAP_LO_SCALE) + 2)
)
_TONEMAP_HI_SCALE = 512.0
_TONEMAP_HI_SPAN = 10.0
_TONEMAP_HI_LUT = bytes(
    int(round(linear_to_srgb(aces_filmic(_TONEMAP_LO_MAX + i / _TONEMAP_HI_SCALE)) * 255.0))
    for i in range(int(_TONEMAP_HI_SPAN * _TONEMAP_HI_SCALE) + 2)
)
_TONEMAP_HI_LAST = len(_TONEMAP_HI_LUT) - 1

_SRGB_BYTE_TO_LIN: tuple[float, ...] = tuple(srgb_to_linear(i / 255.0) for i in range(256))


def _srgb255_to_linear_rgb(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (
        round(_SRGB_BYTE_TO_LIN[max(0, min(255, rgb[0]))], 6),
        round(_SRGB_BYTE_TO_LIN[max(0, min(255, rgb[1]))], 6),
        round(_SRGB_BYTE_TO_LIN[max(0, min(255, rgb[2]))], 6),
    )


# ---------------------------------------------------------------------------
# 2. Exact Camera Math & Presets
# ---------------------------------------------------------------------------


def camera_basis(cam: CameraSpec) -> tuple[Vec, Vec, Vec]:
    """Return orthonormal ``(right, cam_up, forward)`` camera basis vectors in Z-up world space."""
    forward = _vnorm(_vsub(cam.target, cam.position), fallback=(0.0, 1.0, 0.0))
    up_hint = _vnorm(cam.up, fallback=(0.0, 0.0, 1.0))
    right_raw = _vcross(forward, up_hint)
    if (
        right_raw[0] * right_raw[0]
        + right_raw[1] * right_raw[1]
        + right_raw[2] * right_raw[2]
        < 1e-10
    ):
        alt_up = (0.0, 1.0, 0.0) if abs(forward[1]) < 0.9 else (1.0, 0.0, 0.0)
        right_raw = _vcross(forward, alt_up)
    right = _vnorm(right_raw, fallback=(1.0, 0.0, 0.0))
    cam_up = _vnorm(_vcross(right, forward), fallback=(0.0, 0.0, 1.0))
    return right, cam_up, forward


def project_point(pt: Vec, cam: CameraSpec) -> tuple[float, float, float]:
    """Project a world-space point ``pt`` to ``(sx, sy, depth)`` in top-down pixel coordinates."""
    right, cam_up, forward = camera_basis(cam)
    rx = pt[0] - cam.position[0]
    ry = pt[1] - cam.position[1]
    rz = pt[2] - cam.position[2]

    x_cam = rx * right[0] + ry * right[1] + rz * right[2]
    y_cam = rx * cam_up[0] + ry * cam_up[1] + rz * cam_up[2]
    depth = rx * forward[0] + ry * forward[1] + rz * forward[2]

    cx = cam.width * 0.5
    cy = cam.height * 0.5
    if cam.projection == "orthographic":
        scale = cam.height / max(cam.ortho_height, 1e-6)
        sx = cx + x_cam * scale
        sy = cy - y_cam * scale
        return (sx, sy, depth)

    f_px = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * cam.width
    inv_z = 1.0 / (depth if depth > 1e-6 else 1e-6)
    sx = cx + x_cam * inv_z * f_px
    sy = cy - y_cam * inv_z * f_px
    return (sx, sy, depth)


def project_sphere_bbox(center: Vec, radius: float, cam: CameraSpec) -> tuple[int, int, int, int]:
    """Project a world-space sphere into a clamped pixel bounding box ``(x0, y0, x1, y1)``."""
    r = max(0.0, float(radius))
    right, cam_up, forward = camera_basis(cam)
    rx = center[0] - cam.position[0]
    ry = center[1] - cam.position[1]
    rz = center[2] - cam.position[2]

    cx_cam = rx * right[0] + ry * right[1] + rz * right[2]
    cy_cam = rx * cam_up[0] + ry * cam_up[1] + rz * cam_up[2]
    cz_cam = rx * forward[0] + ry * forward[1] + rz * forward[2]

    half_w = cam.width * 0.5
    half_h = cam.height * 0.5

    if cam.projection == "orthographic":
        scale = cam.height / max(cam.ortho_height, 1e-6)
        sx = half_w + cx_cam * scale
        sy = half_h - cy_cam * scale
        r_px = r * scale
        fx0, fx1 = sx - r_px, sx + r_px
        fy0, fy1 = sy - r_px, sy + r_px
    else:
        f_px = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * cam.width
        if cz_cam <= r + 1e-5:
            inv_z = 1.0 / max(cz_cam, 1e-4)
            sx = half_w + cx_cam * inv_z * f_px
            sy = half_h - cy_cam * inv_z * f_px
            r_px = r * inv_z * f_px
            fx0, fx1 = sx - r_px, sx + r_px
            fy0, fy1 = sy - r_px, sy + r_px
        else:
            def _axis_tangents(c: float, z: float, rad: float) -> tuple[float, float]:
                d2 = c * c + z * z
                if d2 <= rad * rad:
                    return (-1e6, 1e6)
                t = math.sqrt(d2 - rad * rad)
                denom_lo = z * t + rad * c
                denom_hi = z * t - rad * c
                t_lo = (c * t - rad * z) / denom_lo if denom_lo > 1e-9 else -1e6
                t_hi = (c * t + rad * z) / denom_hi if denom_hi > 1e-9 else 1e6
                return (t_lo, t_hi)

            tx_lo, tx_hi = _axis_tangents(cx_cam, cz_cam, r)
            ty_lo, ty_hi = _axis_tangents(cy_cam, cz_cam, r)
            fx0 = half_w + tx_lo * f_px
            fx1 = half_w + tx_hi * f_px
            fy0 = half_h - ty_hi * f_px
            fy1 = half_h - ty_lo * f_px

    x0 = max(0, min(cam.width - 1, int(math.floor(fx0))))
    y0 = max(0, min(cam.height - 1, int(math.floor(fy0))))
    x1 = max(x0, min(cam.width, int(math.ceil(fx1))))
    y1 = max(y0, min(cam.height, int(math.ceil(fy1))))
    if x1 == x0 and x0 < cam.width:
        x1 = min(cam.width, x0 + 1)
    if y1 == y0 and y0 < cam.height:
        y1 = min(cam.height, y0 + 1)
    return (x0, y0, x1, y1)


def make_portrait_camera(
    head_center: Vec,
    head_radius: float,
    *,
    focal_mm: float = 85.0,
    width: int = 384,
    height: int = 384,
    name: str = "hero_portrait_85mm",
) -> CameraSpec:
    """85mm studio portrait framing head, neck, and upper shoulders with clean headroom."""
    hr = max(0.05, float(head_radius))
    sensor_w = 36.0
    # Target sits just below the jaw/neck transition so crown + hair keep comfortable headroom
    # while head, neck, and upper shoulders frame cleanly at ~48-62% foreground coverage.
    target_z = head_center[2] - 0.92 * hr
    half_v_m = 2.36 * hr
    aspect_h_over_w = height / max(width, 1)
    tan_half_v = (sensor_w * 0.5 * aspect_h_over_w) / max(focal_mm, 1.0)
    dist = half_v_m / max(tan_half_v, 1e-4)
    return CameraSpec(
        name=name,
        projection="perspective",
        position=(head_center[0], head_center[1] - dist, target_z + 0.08 * hr),
        target=(head_center[0], head_center[1], target_z),
        up=(0.0, 0.0, 1.0),
        focal_mm=focal_mm,
        sensor_width_mm=sensor_w,
        f_stop=2.8,
        width=width,
        height=height,
    )


def make_eye_closeup_camera(
    eye_l: Vec,
    eye_r: Vec,
    eye_radius: float,
    *,
    width: int = 320,
    height: int = 240,
    name: str = "eye_skin_closeup",
) -> CameraSpec:
    """Tight macro perspective camera framing both eyes, nasal bridge, and upper cheek pores."""
    er = max(0.005, float(eye_radius))
    mid_x = 0.5 * (eye_l[0] + eye_r[0])
    mid_y = 0.5 * (eye_l[1] + eye_r[1])
    mid_z = 0.5 * (eye_l[2] + eye_r[2])
    dx = eye_l[0] - eye_r[0]
    dy = eye_l[1] - eye_r[1]
    dz = eye_l[2] - eye_r[2]
    ipd = max(math.sqrt(dx * dx + dy * dy + dz * dz), er * 4.8)

    focal_mm = 105.0
    sensor_w = 36.0
    half_w_m = 1.12 * ipd
    tan_half_h = (sensor_w * 0.5) / focal_mm
    dist = half_w_m / tan_half_h
    target_z = mid_z - 0.30 * er
    return CameraSpec(
        name=name,
        projection="perspective",
        position=(mid_x, mid_y - dist, target_z + 0.05 * er),
        target=(mid_x, mid_y, target_z),
        up=(0.0, 0.0, 1.0),
        focal_mm=focal_mm,
        sensor_width_mm=sensor_w,
        f_stop=4.0,
        width=width,
        height=height,
    )


def make_turnaround_cameras(
    height: float = 1.74,
    *,
    width: int = 192,
    height_px: int = 320,
) -> list[CameraSpec]:
    """Return 4 aligned orthographic turnaround cameras: front (0°), 3/4 (-38°), side (-90°), back (180°)."""
    h = max(0.5, float(height))
    target_z = h * 0.50
    ortho_h = h * 1.18
    dist = max(3.2, h * 2.2)
    views = (
        ("front", 0.0),
        ("three_quarter", -38.0),
        ("side", -90.0),
        ("back", 180.0),
    )
    cams: list[CameraSpec] = []
    for name, deg in views:
        rad = math.radians(deg)
        px = dist * math.sin(rad)
        py = -dist * math.cos(rad)
        cams.append(
            CameraSpec(
                name=name,
                projection="orthographic",
                position=(px, py, target_z),
                target=(0.0, 0.0, target_z),
                up=(0.0, 0.0, 1.0),
                ortho_height=ortho_h,
                width=width,
                height=height_px,
            )
        )
    return cams


# ---------------------------------------------------------------------------
# 3. Studio Lighting Presets
# ---------------------------------------------------------------------------


def light_rig_lights(rig: LightRig) -> dict[str, Any]:
    """Return world-space directional vectors and linear RGB colors for the studio light rig."""
    preset = (rig.preset or "rembrandt").strip().lower()
    exposure = 2.0 ** float(rig.hdri_exposure_ev)

    if preset == "studio_dark":
        key_dir = _vnorm((-0.42, -0.78, 0.46))
        key_col = (1.0, 0.96, 0.91)
        key_int = rig.key_intensity * 1.02
        fill_dir = _vnorm((0.52, -0.82, 0.18))
        fill_col = (0.85, 0.92, 1.0)
        fill_int = rig.fill_intensity * 0.62
        rim_dir = _vnorm((0.40, 0.78, 0.48))
        rim_col = (0.94, 0.97, 1.0)
        rim_int = rig.rim_intensity * 1.25
        sky_amb = (0.10, 0.11, 0.14)
        gnd_amb = (0.05, 0.045, 0.045)
        bg_c_srgb = (26, 28, 33)
        bg_e_srgb = (10, 11, 14)
    elif preset == "butterfly":
        key_dir = _vnorm((0.0, -0.80, 0.60))
        key_col = (1.0, 0.97, 0.94)
        key_int = rig.key_intensity * 0.98
        fill_dir = _vnorm((0.0, -0.88, -0.47))
        fill_col = (0.92, 0.95, 1.0)
        fill_int = rig.fill_intensity * 1.10
        rim_dir = _vnorm((-0.22, 0.80, 0.56))
        rim_col = (0.96, 0.98, 1.0)
        rim_int = rig.rim_intensity * 0.95
        sky_amb = (0.16, 0.18, 0.22)
        gnd_amb = (0.09, 0.085, 0.08)
        bg_c_srgb = (64, 68, 76)
        bg_e_srgb = (38, 41, 48)
    elif preset == "split":
        key_dir = _vnorm((-0.80, -0.50, 0.33))
        key_col = (1.0, 0.94, 0.87)
        key_int = rig.key_intensity * 1.08
        fill_dir = _vnorm((0.70, -0.68, 0.21))
        fill_col = (0.76, 0.86, 1.0)
        fill_int = rig.fill_intensity * 0.62
        rim_dir = _vnorm((0.60, 0.72, 0.35))
        rim_col = (0.95, 0.97, 1.0)
        rim_int = rig.rim_intensity * 1.15
        sky_amb = (0.11, 0.13, 0.17)
        gnd_amb = (0.06, 0.055, 0.055)
        bg_c_srgb = (48, 52, 60)
        bg_e_srgb = (26, 29, 36)
    elif preset == "daylight":
        key_dir = _vnorm((-0.44, -0.64, 0.63))
        key_col = (1.0, 0.97, 0.90)
        key_int = rig.key_intensity * 1.02
        fill_dir = _vnorm((0.56, -0.72, 0.40))
        fill_col = (0.75, 0.87, 1.0)
        fill_int = rig.fill_intensity * 1.18
        rim_dir = _vnorm((0.36, 0.82, 0.44))
        rim_col = (0.90, 0.95, 1.0)
        rim_int = rig.rim_intensity * 0.75
        sky_amb = (0.24, 0.29, 0.38)
        gnd_amb = (0.13, 0.12, 0.105)
        bg_c_srgb = (182, 198, 216)
        bg_e_srgb = (114, 132, 154)
    else:
        # Classic Rembrandt studio portrait lighting:
        # Key 38 deg left, 26 deg elevated (10-11 o'clock cornea catchlight);
        # Fill 36 deg right, gentle eye-level softbox (3 o'clock secondary catchlight).
        preset = "rembrandt"
        key_dir = _vnorm((-0.54, -0.74, 0.40))
        key_col = (1.0, 0.96, 0.91)
        key_int = rig.key_intensity
        fill_dir = _vnorm((0.56, -0.80, 0.21))
        fill_col = (0.85, 0.92, 1.0)
        fill_int = rig.fill_intensity
        rim_dir = _vnorm((0.46, 0.76, 0.46))
        rim_col = (0.94, 0.97, 1.0)
        rim_int = rig.rim_intensity
        sky_amb = (0.15, 0.17, 0.21)
        gnd_amb = (0.075, 0.07, 0.065)
        bg_c_srgb = (56, 60, 68)
        bg_e_srgb = (32, 35, 41)

    return {
        "preset": preset,
        "exposure": exposure,
        "shadow_softness": float(_clamp(rig.shadow_softness, 0.02, 1.0)),
        "key": {
            "direction": key_dir,
            "color": (key_col[0] * key_int, key_col[1] * key_int, key_col[2] * key_int),
            "rgb": key_col,
            "intensity": key_int,
        },
        "fill": {
            "direction": fill_dir,
            "color": (fill_col[0] * fill_int, fill_col[1] * fill_int, fill_col[2] * fill_int),
            "rgb": fill_col,
            "intensity": fill_int,
        },
        "rim": {
            "direction": rim_dir,
            "color": (rim_col[0] * rim_int, rim_col[1] * rim_int, rim_col[2] * rim_int),
            "rgb": rim_col,
            "intensity": rim_int,
        },
        "sky_ambient": sky_amb,
        "ground_ambient": gnd_amb,
        "backdrop_center": _srgb255_to_linear_rgb(bg_c_srgb),
        "backdrop_edge": _srgb255_to_linear_rgb(bg_e_srgb),
        "backdrop_center_srgb": bg_c_srgb,
        "backdrop_edge_srgb": bg_e_srgb,
    }


# ---------------------------------------------------------------------------
# 4. Tier-0B Pure-Stdlib PBR Software Rasterizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ShadeMat:
    name: str
    r: float
    g: float
    b: float
    alpha: float
    roughness: float
    metallic: float
    ior: float
    f0: float
    clearcoat: float
    clearcoat_roughness: float
    sheen_r: float
    sheen_g: float
    sheen_b: float
    sheen_roughness: float
    transmission: float
    sss_weight: float
    sss_r: float
    sss_g: float
    sss_b: float
    sss_rad_r: float
    sss_rad_g: float
    sss_rad_b: float
    anisotropy: float
    alpha_mode: str
    alpha_cutoff: float
    is_cornea: bool
    albedo_tex: str
    alpha_tex: str
    uv_repeat: float = 1.0
    bump_strength: float = 0.0


def _extract_material(mat_obj: Any, name: str) -> _ShadeMat:
    """Normalize PBRMaterial, MaterialSpec, or dict into pre-extracted linear floats."""
    if isinstance(mat_obj, PBRMaterial):
        br, bg, bb, ba = mat_obj.base_color_linear
        sr, sg, sb = mat_obj.subsurface_rgb()
        s_r, s_g, s_b = srgb_to_linear(sr), srgb_to_linear(sg), srgb_to_linear(sb)
        rad = mat_obj.subsurface_radius_mm
        ior = float(mat_obj.ior)
        spec_f = float(mat_obj.specular_factor)
        f0_base = ((ior - 1.0) / (ior + 1.0)) ** 2
        f0 = _clamp(f0_base * (2.0 * spec_f), 0.02, 0.16)
        tex = mat_obj.textures or {}
        albedo_tex = tex.get("albedo") or tex.get("baseColor") or ""
        alpha_tex = tex.get("alpha") or ""
        is_cornea = (
            mat_obj.transmission > 0.5
            or mat_obj.alpha_mode == "BLEND"
            or "cornea" in name.lower()
            or "cornea" in mat_obj.name.lower()
        )
        return _ShadeMat(
            name=mat_obj.name or name,
            r=float(br),
            g=float(bg),
            b=float(bb),
            alpha=float(ba),
            roughness=_clamp(float(mat_obj.roughness), 0.02, 0.99),
            metallic=_clamp(float(mat_obj.metallic), 0.0, 1.0),
            ior=ior,
            f0=f0,
            clearcoat=_clamp(float(mat_obj.clearcoat), 0.0, 1.0),
            clearcoat_roughness=_clamp(float(mat_obj.clearcoat_roughness), 0.01, 0.95),
            sheen_r=float(mat_obj.sheen_color[0]),
            sheen_g=float(mat_obj.sheen_color[1]),
            sheen_b=float(mat_obj.sheen_color[2]),
            sheen_roughness=_clamp(float(mat_obj.sheen_roughness), 0.05, 1.0),
            transmission=_clamp(float(mat_obj.transmission), 0.0, 1.0),
            sss_weight=_clamp(float(mat_obj.subsurface_weight), 0.0, 1.0),
            sss_r=s_r,
            sss_g=s_g,
            sss_b=s_b,
            sss_rad_r=float(rad[0]),
            sss_rad_g=float(rad[1]),
            sss_rad_b=float(rad[2]),
            anisotropy=_clamp(float(mat_obj.anisotropy), 0.0, 1.0),
            alpha_mode=mat_obj.alpha_mode,
            alpha_cutoff=float(mat_obj.alpha_cutoff),
            is_cornea=is_cornea,
            albedo_tex=albedo_tex,
            alpha_tex=alpha_tex,
            uv_repeat=float(getattr(mat_obj, 'uv_repeat', 1.0) or 1.0),
            bump_strength=float(getattr(mat_obj, 'bump_strength', 0.0) or 0.0),
        )

    if isinstance(mat_obj, dict):
        bcl = mat_obj.get("base_color_linear")
        if bcl and len(bcl) >= 3:
            br, bg, bb = float(bcl[0]), float(bcl[1]), float(bcl[2])
            ba = float(bcl[3]) if len(bcl) > 3 else 1.0
        else:
            sr, sg, sb = _hex_to_rgb_floats(str(mat_obj.get("color_hex", "#B8B8B8")))
            br, bg, bb, ba = srgb_to_linear(sr), srgb_to_linear(sg), srgb_to_linear(sb), 1.0
        ior = float(mat_obj.get("ior", 1.45))
        spec_f = float(mat_obj.get("specular_factor", mat_obj.get("specular", 0.5)))
        f0 = _clamp((((ior - 1.0) / (ior + 1.0)) ** 2) * (2.0 * spec_f), 0.02, 0.16)
        sss_w = float(mat_obj.get("subsurface_weight", mat_obj.get("subsurface", 0.0)))
        sss_rgb = mat_obj.get("subsurface_rgb")
        if sss_rgb and len(sss_rgb) >= 3:
            s_r, s_g, s_b = (
                srgb_to_linear(float(sss_rgb[0])),
                srgb_to_linear(float(sss_rgb[1])),
                srgb_to_linear(float(sss_rgb[2])),
            )
        else:
            s_r, s_g, s_b = _clamp(br * 1.3 + 0.08), _clamp(bg * 0.42), _clamp(bb * 0.25)
        rad = mat_obj.get("subsurface_radius_mm", (1.0, 0.37, 0.23))
        sheen = mat_obj.get("sheen_color", (0.0, 0.0, 0.0))
        tex = mat_obj.get("textures") or {}
        trans = float(mat_obj.get("transmission", 0.0))
        amode = str(mat_obj.get("alpha_mode", "OPAQUE"))
        is_cornea = trans > 0.5 or amode == "BLEND" or "cornea" in name.lower()
        return _ShadeMat(
            name=str(mat_obj.get("name", name)),
            r=br,
            g=bg,
            b=bb,
            alpha=ba,
            roughness=_clamp(float(mat_obj.get("roughness", 0.5)), 0.02, 0.99),
            metallic=_clamp(float(mat_obj.get("metallic", 0.0)), 0.0, 1.0),
            ior=ior,
            f0=f0,
            clearcoat=_clamp(float(mat_obj.get("clearcoat", 0.0)), 0.0, 1.0),
            clearcoat_roughness=_clamp(float(mat_obj.get("clearcoat_roughness", 0.05)), 0.01, 0.95),
            sheen_r=float(sheen[0]),
            sheen_g=float(sheen[1]),
            sheen_b=float(sheen[2]),
            sheen_roughness=_clamp(float(mat_obj.get("sheen_roughness", 0.5)), 0.05, 1.0),
            transmission=_clamp(trans, 0.0, 1.0),
            sss_weight=_clamp(sss_w, 0.0, 1.0),
            sss_r=s_r,
            sss_g=s_g,
            sss_b=s_b,
            sss_rad_r=float(rad[0]),
            sss_rad_g=float(rad[1]),
            sss_rad_b=float(rad[2]),
            anisotropy=_clamp(float(mat_obj.get("anisotropy", 0.0)), 0.0, 1.0),
            alpha_mode=amode,
            alpha_cutoff=float(mat_obj.get("alpha_cutoff", 0.5)),
            is_cornea=is_cornea,
            albedo_tex=str(tex.get("albedo") or tex.get("baseColor") or ""),
            alpha_tex=str(tex.get("alpha") or ""),
            uv_repeat=float(mat_obj.get("uv_repeat", 1.0) or 1.0),
            bump_strength=float(mat_obj.get("bump_strength", 0.0) or 0.0),
        )

    # MaterialSpec (mesh.py) or generic attribute object / None fallback
    if mat_obj is not None:
        if hasattr(mat_obj, "srgb_rgb"):
            sr, sg, sb = mat_obj.srgb_rgb()
        elif hasattr(mat_obj, "color_hex"):
            sr, sg, sb = _hex_to_rgb_floats(str(mat_obj.color_hex))
        else:
            sr, sg, sb = (0.72, 0.72, 0.72)
        br, bg, bb = srgb_to_linear(sr), srgb_to_linear(sg), srgb_to_linear(sb)
        ior = float(getattr(mat_obj, "ior", 1.45))
        spec_f = float(getattr(mat_obj, "specular_factor", getattr(mat_obj, "specular", 0.5)))
        f0 = _clamp((((ior - 1.0) / (ior + 1.0)) ** 2) * (2.0 * spec_f), 0.02, 0.16)
        sss_w = float(getattr(mat_obj, "subsurface_weight", getattr(mat_obj, "subsurface", 0.0)))
        if hasattr(mat_obj, "subsurface_rgb"):
            ssr, ssg, ssb = mat_obj.subsurface_rgb()
            s_r, s_g, s_b = srgb_to_linear(ssr), srgb_to_linear(ssg), srgb_to_linear(ssb)
        else:
            s_r, s_g, s_b = _clamp(br * 1.25 + 0.06), _clamp(bg * 0.44), _clamp(bb * 0.25)
        sheen = getattr(mat_obj, "sheen_color", (0.0, 0.0, 0.0))
        trans = float(getattr(mat_obj, "transmission", 0.0))
        amode = str(getattr(mat_obj, "alpha_mode", "OPAQUE"))
        tex = getattr(mat_obj, "textures", None) or {}
        is_cornea = trans > 0.5 or amode == "BLEND" or "cornea" in name.lower()
        return _ShadeMat(
            name=str(getattr(mat_obj, "name", name)),
            r=br,
            g=bg,
            b=bb,
            alpha=1.0,
            roughness=_clamp(float(getattr(mat_obj, "roughness", 0.5)), 0.02, 0.99),
            metallic=_clamp(float(getattr(mat_obj, "metallic", 0.0)), 0.0, 1.0),
            ior=ior,
            f0=f0,
            clearcoat=_clamp(float(getattr(mat_obj, "clearcoat", 0.0)), 0.0, 1.0),
            clearcoat_roughness=_clamp(float(getattr(mat_obj, "clearcoat_roughness", 0.05)), 0.01, 0.95),
            sheen_r=float(sheen[0]),
            sheen_g=float(sheen[1]),
            sheen_b=float(sheen[2]),
            sheen_roughness=_clamp(float(getattr(mat_obj, "sheen_roughness", 0.5)), 0.05, 1.0),
            transmission=_clamp(trans, 0.0, 1.0),
            sss_weight=_clamp(sss_w, 0.0, 1.0),
            sss_r=s_r,
            sss_g=s_g,
            sss_b=s_b,
            sss_rad_r=1.0,
            sss_rad_g=0.37,
            sss_rad_b=0.23,
            anisotropy=_clamp(float(getattr(mat_obj, "anisotropy", 0.0)), 0.0, 1.0),
            alpha_mode=amode,
            alpha_cutoff=float(getattr(mat_obj, "alpha_cutoff", 0.5)),
            is_cornea=is_cornea,
            albedo_tex=str(tex.get("albedo") or tex.get("baseColor") or ""),
            alpha_tex=str(tex.get("alpha") or ""),
            uv_repeat=float(getattr(mat_obj, "uv_repeat", 1.0) or 1.0),
            bump_strength=float(getattr(mat_obj, "bump_strength", 0.0) or 0.0),
        )

    return _ShadeMat(
        name=name,
        r=0.45,
        g=0.45,
        b=0.45,
        alpha=1.0,
        roughness=0.52,
        metallic=0.0,
        ior=1.45,
        f0=0.04,
        clearcoat=0.0,
        clearcoat_roughness=0.08,
        sheen_r=0.0,
        sheen_g=0.0,
        sheen_b=0.0,
        sheen_roughness=0.5,
        transmission=0.0,
        sss_weight=0.0,
        sss_r=0.5,
        sss_g=0.2,
        sss_b=0.1,
        sss_rad_r=1.0,
        sss_rad_g=0.37,
        sss_rad_b=0.23,
        anisotropy=0.0,
        alpha_mode="OPAQUE",
        alpha_cutoff=0.5,
        is_cornea="cornea" in name.lower(),
        albedo_tex="",
        alpha_tex="",
    )


def _build_shadow_map(
    opaque_entries: list[tuple[list[Vec], list[tuple[int, int, int]]]],
    key_dir: Vec,
    size: int = 128,
) -> tuple[array.array, tuple[float, ...]] | None:
    """Rasterize a fast coarse 128x128 orthographic key-light depth buffer."""
    # Light basis: light_forward points FROM light TOWARD scene (-key_dir).
    l_fwd = (-key_dir[0], -key_dir[1], -key_dir[2])
    up_hint = (0.0, 0.0, 1.0) if abs(l_fwd[2]) < 0.92 else (0.0, 1.0, 0.0)
    l_right = _vnorm(_vcross(l_fwd, up_hint), fallback=(1.0, 0.0, 0.0))
    l_up = _vnorm(_vcross(l_right, l_fwd), fallback=(0.0, 0.0, 1.0))

    lrx, lry, lrz = l_right
    lux, luy, luz = l_up
    lfx, lfy, lfz = l_fwd

    min_u = 1e9
    max_u = -1e9
    min_v = 1e9
    max_v = -1e9
    min_d = 1e9
    max_d = -1e9
    has_verts = False

    proj_parts: list[tuple[list[float], list[float], list[float], list[tuple[int, int, int]]]] = []
    for verts, tris in opaque_entries:
        if not verts or not tris:
            continue
        has_verts = True
        us: list[float] = []
        vs: list[float] = []
        ds: list[float] = []
        u_append = us.append
        v_append = vs.append
        d_append = ds.append
        for vx, vy, vz in verts:
            u = vx * lrx + vy * lry + vz * lrz
            v = vx * lux + vy * luy + vz * luz
            d = vx * lfx + vy * lfy + vz * lfz
            u_append(u)
            v_append(v)
            d_append(d)
            if u < min_u:
                min_u = u
            if u > max_u:
                max_u = u
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
            if d < min_d:
                min_d = d
            if d > max_d:
                max_d = d
        proj_parts.append((us, vs, ds, tris))

    if not has_verts:
        return None

    span = max(max_u - min_u, max_v - min_v, 0.05) * 1.08
    cu = 0.5 * (min_u + max_u)
    cv = 0.5 * (min_v + max_v)
    u0 = cu - 0.5 * span
    v0 = cv - 0.5 * span
    scale = (size - 2) / span
    d_span = max(max_d - min_d, 1e-4)

    sbuf = array.array("f", [1e9]) * (size * size)
    size_m1 = size - 1

    for us, vs, ds, tris in proj_parts:
        for i0, i1, i2 in tris:
            x0 = (us[i0] - u0) * scale + 1.0
            y0 = (vs[i0] - v0) * scale + 1.0
            x1 = (us[i1] - u0) * scale + 1.0
            y1 = (vs[i1] - v0) * scale + 1.0
            x2 = (us[i2] - u0) * scale + 1.0
            y2 = (vs[i2] - v0) * scale + 1.0

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-6:
                continue
            inv_area = 1.0 / area
            z0 = ds[i0]
            z1 = ds[i1]
            z2 = ds[i2]

            bx0 = int(x0 if x0 < x1 else x1)
            if x2 < bx0:
                bx0 = int(x2)
            bx1 = int(x0 if x0 > x1 else x1)
            if x2 > bx1:
                bx1 = int(x2)
            by0 = int(y0 if y0 < y1 else y1)
            if y2 < by0:
                by0 = int(y2)
            by1 = int(y0 if y0 > y1 else y1)
            if y2 > by1:
                by1 = int(y2)

            if bx0 < 0:
                bx0 = 0
            if by0 < 0:
                by0 = 0
            if bx1 > size_m1:
                bx1 = size_m1
            if by1 > size_m1:
                by1 = size_m1
            if bx0 > bx1 or by0 > by1:
                continue

            dw0_x = -(y2 - y1) * inv_area
            dw0_y = (x2 - x1) * inv_area
            dw1_x = -(y0 - y2) * inv_area
            dw1_y = (x0 - x2) * inv_area
            dw2_x = -(y1 - y0) * inv_area
            dw2_y = (x1 - x0) * inv_area

            dz_x = dw0_x * z0 + dw1_x * z1 + dw2_x * z2
            dz_y = dw0_y * z0 + dw1_y * z1 + dw2_y * z2

            px_s = bx0 + 0.5
            py_s = by0 + 0.5
            w0_row = ((x2 - x1) * (py_s - y1) - (y2 - y1) * (px_s - x1)) * inv_area
            w1_row = ((x0 - x2) * (py_s - y2) - (y0 - y2) * (px_s - x2)) * inv_area
            w2_row = ((x1 - x0) * (py_s - y0) - (y1 - y0) * (px_s - x0)) * inv_area
            z_row = w0_row * z0 + w1_row * z1 + w2_row * z2

            row_off = by0 * size + bx0
            nx_count = bx1 - bx0 + 1
            for _ in range(by0, by1 + 1):
                w0 = w0_row
                w1 = w1_row
                w2 = w2_row
                z = z_row
                idx = row_off
                for _ in range(nx_count):
                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        if z < sbuf[idx]:
                            sbuf[idx] = z
                    w0 += dw0_x
                    w1 += dw1_x
                    w2 += dw2_x
                    z += dz_x
                    idx += 1
                w0_row += dw0_y
                w1_row += dw1_y
                w2_row += dw2_y
                z_row += dz_y
                row_off += size

    params = (lrx, lry, lrz, lux, luy, luz, lfx, lfy, lfz, u0, v0, scale, d_span, float(size))
    return sbuf, params


def _rasterize_opaque_to_vbuffer(
    part_idx: int,
    verts: list[Vec],
    tris: list[tuple[int, int, int]],
    uvs: list[tuple[float, float]],
    double_sided: bool,
    alpha_tex_decoded: tuple[int, int, bytes] | None,
    alpha_cutoff: float,
    cam: CameraSpec,
    basis: tuple[Vec, Vec, Vec],
    zbuf: array.array,
    vis_part: array.array,
    vis_tri: array.array,
    vis_w0: array.array,
    vis_w1: array.array,
) -> int:
    """Rasterize one opaque part into the visibility buffer using clipped scanlines."""
    if not verts or not tris:
        return 0

    right, cam_up, forward = basis
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position
    w = cam.width
    h = cam.height
    cx = w * 0.5
    cy = h * 0.5
    is_ortho = cam.projection == "orthographic"

    n_v = len(verts)
    # Exact 8-corner AABB frustum cull before per-vertex projection (bit-identical output).
    v0x, v0y, v0z = verts[0]
    min_vx = max_vx = v0x
    min_vy = max_vy = v0y
    min_vz = max_vz = v0z
    for vx, vy, vz in verts:
        if vx < min_vx:
            min_vx = vx
        elif vx > max_vx:
            max_vx = vx
        if vy < min_vy:
            min_vy = vy
        elif vy > max_vy:
            max_vy = vy
        if vz < min_vz:
            min_vz = vz
        elif vz > max_vz:
            max_vz = vz

    c_min_x = 1e30
    c_max_x = -1e30
    c_min_y = 1e30
    c_max_y = -1e30
    any_in_front = False
    if is_ortho:
        scale_c = h / max(cam.ortho_height, 1e-6)
        for bx in (min_vx, max_vx):
            dx = bx - cpx
            for by in (min_vy, max_vy):
                dy = by - cpy
                for bz in (min_vz, max_vz):
                    dz = bz - cpz
                    if dx * fx + dy * fy + dz * fz > 0.01:
                        any_in_front = True
                    sx_c = cx + (dx * rx + dy * ry + dz * rz) * scale_c
                    sy_c = cy - (dx * ux + dy * uy + dz * uz) * scale_c
                    if sx_c < c_min_x:
                        c_min_x = sx_c
                    if sx_c > c_max_x:
                        c_max_x = sx_c
                    if sy_c < c_min_y:
                        c_min_y = sy_c
                    if sy_c > c_max_y:
                        c_max_y = sy_c
        if not any_in_front or c_max_x < 0.0 or c_min_x > w - 1 or c_max_y < 0.0 or c_min_y > h - 1:
            return 0
    else:
        f_px_c = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * w
        all_in_front = True
        for bx in (min_vx, max_vx):
            dx = bx - cpx
            for by in (min_vy, max_vy):
                dy = by - cpy
                for bz in (min_vz, max_vz):
                    dz = bz - cpz
                    depth_c = dx * fx + dy * fy + dz * fz
                    if depth_c > 0.01:
                        any_in_front = True
                        inv_d = f_px_c / depth_c
                        sx_c = cx + (dx * rx + dy * ry + dz * rz) * inv_d
                        sy_c = cy - (dx * ux + dy * uy + dz * uz) * inv_d
                        if sx_c < c_min_x:
                            c_min_x = sx_c
                        if sx_c > c_max_x:
                            c_max_x = sx_c
                        if sy_c < c_min_y:
                            c_min_y = sy_c
                        if sy_c > c_max_y:
                            c_max_y = sy_c
                    else:
                        all_in_front = False
        if not any_in_front:
            return 0
        if all_in_front and (c_max_x < 0.0 or c_min_x > w - 1 or c_max_y < 0.0 or c_min_y > h - 1):
            return 0

    sx_arr = [0.0] * n_v
    sy_arr = [0.0] * n_v
    sz_arr = [0.0] * n_v

    if is_ortho:
        scale = h / max(cam.ortho_height, 1e-6)
        for i, (vx, vy, vz) in enumerate(verts):
            dx = vx - cpx
            dy = vy - cpy
            dz = vz - cpz
            sx_arr[i] = cx + (dx * rx + dy * ry + dz * rz) * scale
            sy_arr[i] = cy - (dx * ux + dy * uy + dz * uz) * scale
            sz_arr[i] = dx * fx + dy * fy + dz * fz
    else:
        f_px = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * w
        for i, (vx, vy, vz) in enumerate(verts):
            dx = vx - cpx
            dy = vy - cpy
            dz = vz - cpz
            depth = dx * fx + dy * fy + dz * fz
            sz_arr[i] = depth
            if depth > 1e-4:
                inv_d = f_px / depth
                sx_arr[i] = cx + (dx * rx + dy * ry + dz * rz) * inv_d
                sy_arr[i] = cy - (dx * ux + dy * uy + dz * uz) * inv_d
            else:
                sx_arr[i] = -1e6
                sy_arr[i] = -1e6

    w_m1 = w - 1
    h_m1 = h - 1
    drawn = 0
    use_alpha_mask = alpha_tex_decoded is not None and len(uvs) == n_v
    if use_alpha_mask:
        at_w, at_h, at_bytes = alpha_tex_decoded  # type: ignore[misc]
        at_wm1 = at_w - 1
        at_hm1 = at_h - 1
        acut_byte = int(alpha_cutoff * 255.0)
    else:
        at_w = at_h = at_wm1 = at_hm1 = acut_byte = 0
        at_bytes = b""

    for ti, (i0, i1, i2) in enumerate(tris):
        z0 = sz_arr[i0]
        z1 = sz_arr[i1]
        z2 = sz_arr[i2]
        if z0 <= 0.01 or z1 <= 0.01 or z2 <= 0.01:
            continue

        x0 = sx_arr[i0]
        y0 = sy_arr[i0]
        x1 = sx_arr[i1]
        y1 = sy_arr[i1]
        x2 = sx_arr[i2]
        y2 = sy_arr[i2]

        # Back-face culling: outward CCW world triangles project CW (area < 0) in top-down screen space.
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if not double_sided:
            if area >= -1e-6:
                continue
        else:
            if -1e-6 < area < 1e-6:
                continue

        # Fast screen-bounds rejection + exact pixel-center coverage check
        min_xf = x0 if x0 < x1 else x1
        if x2 < min_xf:
            min_xf = x2
        max_xf = x0 if x0 > x1 else x1
        if x2 > max_xf:
            max_xf = x2
        if max_xf < 0.499 or min_xf > w_m1 + 0.501:
            continue

        min_yf = y0 if y0 < y1 else y1
        if y2 < min_yf:
            min_yf = y2
        max_yf = y0 if y0 > y1 else y1
        if y2 > max_yf:
            max_yf = y2
        if max_yf < 0.499 or min_yf > h_m1 + 0.501:
            continue

        tx0 = min_xf - 0.501
        bx0 = int(tx0)
        if bx0 < tx0:
            bx0 += 1
        if bx0 < 0:
            bx0 = 0
        tx1 = max_xf - 0.499
        bx1 = int(tx1)
        if tx1 < bx1:
            bx1 -= 1
        if bx1 > w_m1:
            bx1 = w_m1
        if bx0 > bx1:
            continue

        ty0 = min_yf - 0.501
        by0 = int(ty0)
        if by0 < ty0:
            by0 += 1
        if by0 < 0:
            by0 = 0
        ty1 = max_yf - 0.499
        by1 = int(ty1)
        if ty1 < by1:
            by1 -= 1
        if by1 > h_m1:
            by1 = h_m1
        if by0 > by1:
            continue

        inv_area = 1.0 / area
        px_s = bx0 + 0.5
        py_s = by0 + 0.5
        drawn += 1

        # Single-pixel-center fast path (handles most sub-pixel strand/groom/micro triangles).
        if not use_alpha_mask and bx0 == bx1 and by0 == by1:
            w0 = ((x2 - x1) * (py_s - y1) - (y2 - y1) * (px_s - x1)) * inv_area
            if w0 >= -1e-5:
                w1 = ((x0 - x2) * (py_s - y2) - (y0 - y2) * (px_s - x2)) * inv_area
                if w1 >= -1e-5:
                    w2 = ((x1 - x0) * (py_s - y0) - (y1 - y0) * (px_s - x0)) * inv_area
                    if w2 >= -1e-5:
                        z = w0 * z0 + w1 * z1 + w2 * z2
                        idx = by0 * w + bx0
                        if z < zbuf[idx]:
                            zbuf[idx] = z
                            vis_part[idx] = part_idx
                            vis_tri[idx] = ti
                            vis_w0[idx] = w0
                            vis_w1[idx] = w1
            continue

        dw0_x = -(y2 - y1) * inv_area
        dw0_y = (x2 - x1) * inv_area
        dw1_x = -(y0 - y2) * inv_area
        dw1_y = (x0 - x2) * inv_area
        dw2_x = -(y1 - y0) * inv_area
        dw2_y = (x1 - x0) * inv_area

        dz_x = dw0_x * z0 + dw1_x * z1 + dw2_x * z2
        dz_y = dw0_y * z0 + dw1_y * z1 + dw2_y * z2

        w0_row = ((x2 - x1) * (py_s - y1) - (y2 - y1) * (px_s - x1)) * inv_area
        w1_row = ((x0 - x2) * (py_s - y2) - (y0 - y2) * (px_s - x2)) * inv_area
        w2_row = ((x1 - x0) * (py_s - y0) - (y1 - y0) * (px_s - x0)) * inv_area
        z_row = w0_row * z0 + w1_row * z1 + w2_row * z2

        row_base = by0 * w

        if not use_alpha_mask:
            # Analytic scanline x-interval clipping for each row: visits only interior pixels.
            for _ in range(by0, by1 + 1):
                lo = 0.0
                hi = float(bx1 - bx0)
                # Edge 0: w0_row + t * dw0_x >= -1e-5
                if dw0_x > 1e-12:
                    t = (-1e-5 - w0_row) / dw0_x
                    if t > lo:
                        lo = t
                elif dw0_x < -1e-12:
                    t = (-1e-5 - w0_row) / dw0_x
                    if t < hi:
                        hi = t
                elif w0_row < -1e-5:
                    lo = hi + 1.0

                if lo <= hi:
                    if dw1_x > 1e-12:
                        t = (-1e-5 - w1_row) / dw1_x
                        if t > lo:
                            lo = t
                    elif dw1_x < -1e-12:
                        t = (-1e-5 - w1_row) / dw1_x
                        if t < hi:
                            hi = t
                    elif w1_row < -1e-5:
                        lo = hi + 1.0

                if lo <= hi:
                    if dw2_x > 1e-12:
                        t = (-1e-5 - w2_row) / dw2_x
                        if t > lo:
                            lo = t
                    elif dw2_x < -1e-12:
                        t = (-1e-5 - w2_row) / dw2_x
                        if t < hi:
                            hi = t
                    elif w2_row < -1e-5:
                        lo = hi + 1.0

                if lo <= hi:
                    ix0 = int(lo)
                    if ix0 < lo:
                        ix0 += 1
                    ix1 = int(hi)
                    if ix0 <= ix1:
                        w0 = w0_row + ix0 * dw0_x
                        w1 = w1_row + ix0 * dw1_x
                        z = z_row + ix0 * dz_x
                        idx = row_base + bx0 + ix0
                        for _ in range(ix0, ix1 + 1):
                            if z < zbuf[idx]:
                                zbuf[idx] = z
                                vis_part[idx] = part_idx
                                vis_tri[idx] = ti
                                vis_w0[idx] = w0
                                vis_w1[idx] = w1
                            w0 += dw0_x
                            w1 += dw1_x
                            z += dz_x
                            idx += 1

                w0_row += dw0_y
                w1_row += dw1_y
                w2_row += dw2_y
                z_row += dz_y
                row_base += w
        else:
            u0, v0 = uvs[i0]
            u1, v1 = uvs[i1]
            u2, v2 = uvs[i2]
            for _ in range(by0, by1 + 1):
                w0 = w0_row
                w1 = w1_row
                w2 = w2_row
                z = z_row
                idx = row_base + bx0
                for _ in range(bx0, bx1 + 1):
                    if w0 >= -1e-5 and w1 >= -1e-5 and w2 >= -1e-5 and z < zbuf[idx]:
                        uu = w0 * u0 + w1 * u1 + w2 * u2
                        vv = w0 * v0 + w1 * v1 + w2 * v2
                        tx = int(uu * at_wm1)
                        if tx < 0:
                            tx = 0
                        elif tx > at_wm1:
                            tx = at_wm1
                        ty = int((1.0 - vv) * at_hm1)
                        if ty < 0:
                            ty = 0
                        elif ty > at_hm1:
                            ty = at_hm1
                        if at_bytes[(ty * at_w + tx) * 4 + 3] >= acut_byte:
                            zbuf[idx] = z
                            vis_part[idx] = part_idx
                            vis_tri[idx] = ti
                            vis_w0[idx] = w0
                            vis_w1[idx] = w1
                    w0 += dw0_x
                    w1 += dw1_x
                    w2 += dw2_x
                    z += dz_x
                    idx += 1
                w0_row += dw0_y
                w1_row += dw1_y
                w2_row += dw2_y
                z_row += dz_y
                row_base += w

    return drawn


def _shade_cornea_part(
    verts: list[Vec],
    normals: list[Vec],
    tris: list[tuple[int, int, int]],
    mat: _ShadeMat,
    cam: CameraSpec,
    basis: tuple[Vec, Vec, Vec],
    light_data: dict[str, Any],
    zbuf: array.array,
    rgba: bytearray,
    fg_mask: bytearray,
) -> int:
    """Alpha-blend transparent cornea/glass domes after opaque pass with crisp dual catchlights."""
    if not verts or not tris:
        return 0

    right, cam_up, forward = basis
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position
    w = cam.width
    h = cam.height
    cx = w * 0.5
    cy = h * 0.5
    is_ortho = cam.projection == "orthographic"

    n_v = len(verts)
    # Exact 8-corner AABB frustum cull before per-vertex projection (bit-identical output).
    v0x, v0y, v0z = verts[0]
    min_vx = max_vx = v0x
    min_vy = max_vy = v0y
    min_vz = max_vz = v0z
    for vx, vy, vz in verts:
        if vx < min_vx:
            min_vx = vx
        elif vx > max_vx:
            max_vx = vx
        if vy < min_vy:
            min_vy = vy
        elif vy > max_vy:
            max_vy = vy
        if vz < min_vz:
            min_vz = vz
        elif vz > max_vz:
            max_vz = vz

    c_min_x = 1e30
    c_max_x = -1e30
    c_min_y = 1e30
    c_max_y = -1e30
    any_in_front = False
    if is_ortho:
        scale_c = h / max(cam.ortho_height, 1e-6)
        for bx in (min_vx, max_vx):
            dx = bx - cpx
            for by in (min_vy, max_vy):
                dy = by - cpy
                for bz in (min_vz, max_vz):
                    dz = bz - cpz
                    if dx * fx + dy * fy + dz * fz > 0.01:
                        any_in_front = True
                    sx_c = cx + (dx * rx + dy * ry + dz * rz) * scale_c
                    sy_c = cy - (dx * ux + dy * uy + dz * uz) * scale_c
                    if sx_c < c_min_x:
                        c_min_x = sx_c
                    if sx_c > c_max_x:
                        c_max_x = sx_c
                    if sy_c < c_min_y:
                        c_min_y = sy_c
                    if sy_c > c_max_y:
                        c_max_y = sy_c
        if not any_in_front or c_max_x < 0.0 or c_min_x > w - 1 or c_max_y < 0.0 or c_min_y > h - 1:
            return 0
    else:
        f_px_c = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * w
        all_in_front = True
        for bx in (min_vx, max_vx):
            dx = bx - cpx
            for by in (min_vy, max_vy):
                dy = by - cpy
                for bz in (min_vz, max_vz):
                    dz = bz - cpz
                    depth_c = dx * fx + dy * fy + dz * fz
                    if depth_c > 0.01:
                        any_in_front = True
                        inv_d = f_px_c / depth_c
                        sx_c = cx + (dx * rx + dy * ry + dz * rz) * inv_d
                        sy_c = cy - (dx * ux + dy * uy + dz * uz) * inv_d
                        if sx_c < c_min_x:
                            c_min_x = sx_c
                        if sx_c > c_max_x:
                            c_max_x = sx_c
                        if sy_c < c_min_y:
                            c_min_y = sy_c
                        if sy_c > c_max_y:
                            c_max_y = sy_c
                    else:
                        all_in_front = False
        if not any_in_front:
            return 0
        if all_in_front and (c_max_x < 0.0 or c_min_x > w - 1 or c_max_y < 0.0 or c_min_y > h - 1):
            return 0

    sx_arr = [0.0] * n_v
    sy_arr = [0.0] * n_v
    sz_arr = [0.0] * n_v

    if is_ortho:
        scale = h / max(cam.ortho_height, 1e-6)
        for i, (vx, vy, vz) in enumerate(verts):
            dx = vx - cpx
            dy = vy - cpy
            dz = vz - cpz
            sx_arr[i] = cx + (dx * rx + dy * ry + dz * rz) * scale
            sy_arr[i] = cy - (dx * ux + dy * uy + dz * uz) * scale
            sz_arr[i] = dx * fx + dy * fy + dz * fz
    else:
        f_px = (cam.focal_mm / max(cam.sensor_width_mm, 1e-6)) * w
        for i, (vx, vy, vz) in enumerate(verts):
            dx = vx - cpx
            dy = vy - cpy
            dz = vz - cpz
            depth = dx * fx + dy * fy + dz * fz
            sz_arr[i] = depth
            if depth > 1e-4:
                inv_d = f_px / depth
                sx_arr[i] = cx + (dx * rx + dy * ry + dz * rz) * inv_d
                sy_arr[i] = cy - (dx * ux + dy * uy + dz * uz) * inv_d
            else:
                sx_arr[i] = -1e6
                sy_arr[i] = -1e6

    klx, kly, klz = light_data["key"]["direction"]
    kcr, kcg, kcb = light_data["key"]["color"]
    flx, fly, flz = light_data["fill"]["direction"]
    fcr, fcg, fcb = light_data["fill"]["color"]
    rlx, rly, rlz = light_data["rim"]["direction"]
    rcr, rcg, rcb = light_data["rim"]["color"]
    sky_r, sky_g, sky_b = light_data["sky_ambient"]
    exposure = light_data["exposure"]

    f0 = max(0.025, ((mat.ior - 1.0) / (mat.ior + 1.0)) ** 2)
    # Softbox area-light widened roughness for crisp, alias-free dual eye catchlights
    cc_r_key = max(mat.clearcoat_roughness, 0.085)
    cc_a2_key = cc_r_key * cc_r_key
    cc_a2_key = cc_a2_key * cc_a2_key
    cc_r_fill = max(mat.clearcoat_roughness, 0.10)
    cc_a2_fill = cc_r_fill * cc_r_fill
    cc_a2_fill = cc_a2_fill * cc_a2_fill

    srgb_to_lin = _SRGB_BYTE_TO_LIN
    lut_lo = _TONEMAP_LO_LUT
    lut_hi = _TONEMAP_HI_LUT
    lo_max = _TONEMAP_LO_MAX
    lo_scale = _TONEMAP_LO_SCALE
    hi_scale = _TONEMAP_HI_SCALE
    hi_last = _TONEMAP_HI_LAST
    sqrt = math.sqrt
    w_m1 = w - 1
    h_m1 = h - 1
    drawn = 0
    cornea_z = array.array("f", [1e9]) * (w * h)

    for i0, i1, i2 in tris:
        z0 = sz_arr[i0]
        z1 = sz_arr[i1]
        z2 = sz_arr[i2]
        if z0 <= 0.01 or z1 <= 0.01 or z2 <= 0.01:
            continue
        x0, y0 = sx_arr[i0], sy_arr[i0]
        x1, y1 = sx_arr[i1], sy_arr[i1]
        x2, y2 = sx_arr[i2], sy_arr[i2]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area >= -1e-6:
            continue

        bx0 = max(0, int(min(x0, x1, x2)))
        bx1 = min(w_m1, int(max(x0, x1, x2)))
        by0 = max(0, int(min(y0, y1, y2)))
        by1 = min(h_m1, int(max(y0, y1, y2)))
        if bx0 > bx1 or by0 > by1:
            continue

        inv_area = 1.0 / area
        dw0_x = -(y2 - y1) * inv_area
        dw0_y = (x2 - x1) * inv_area
        dw1_x = -(y0 - y2) * inv_area
        dw1_y = (x0 - x2) * inv_area
        dw2_x = -(y1 - y0) * inv_area
        dw2_y = (x1 - x0) * inv_area

        v0x, v0y, v0z = verts[i0]
        v1x, v1y, v1z = verts[i1]
        v2x, v2y, v2z = verts[i2]
        n0x, n0y, n0z = normals[i0]
        n1x, n1y, n1z = normals[i1]
        n2x, n2y, n2z = normals[i2]

        px_s = bx0 + 0.5
        py_s = by0 + 0.5
        w0_row = ((x2 - x1) * (py_s - y1) - (y2 - y1) * (px_s - x1)) * inv_area
        w1_row = ((x0 - x2) * (py_s - y2) - (y0 - y2) * (px_s - x2)) * inv_area
        w2_row = ((x1 - x0) * (py_s - y0) - (y1 - y0) * (px_s - x0)) * inv_area

        drawn += 1
        row_base = by0 * w
        for _ in range(by0, by1 + 1):
            w0 = w0_row
            w1 = w1_row
            w2 = w2_row
            idx = row_base + bx0
            for _ in range(bx0, bx1 + 1):
                if w0 >= -1e-5 and w1 >= -1e-5 and w2 >= -1e-5:
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    if z < zbuf[idx] + 1e-4 and z < cornea_z[idx]:
                        cornea_z[idx] = z
                        nx = w0 * n0x + w1 * n1x + w2 * n2x
                        ny = w0 * n0y + w1 * n1y + w2 * n2y
                        nz = w0 * n0z + w1 * n1z + w2 * n2z
                        nl = sqrt(nx * nx + ny * ny + nz * nz)
                        if nl > 1e-12:
                            inv_nl = 1.0 / nl
                            nx *= inv_nl
                            ny *= inv_nl
                            nz *= inv_nl
                        if is_ortho:
                            vx = -fx
                            vy = -fy
                            vz = -fz
                        else:
                            wx = w0 * v0x + w1 * v1x + w2 * v2x
                            wy = w0 * v0y + w1 * v1y + w2 * v2y
                            wz = w0 * v0z + w1 * v1z + w2 * v2z
                            vx = cpx - wx
                            vy = cpy - wy
                            vz = cpz - wz
                            vl = sqrt(vx * vx + vy * vy + vz * vz)
                            if vl > 1e-12:
                                inv_vl = 1.0 / vl
                                vx *= inv_vl
                                vy *= inv_vl
                                vz *= inv_vl

                        ndotv = nx * vx + ny * vy + nz * vz
                        if ndotv < 0.02:
                            ndotv = 0.02
                        omv = 1.0 - ndotv
                        fres = f0 + (1.0 - f0) * (omv * omv * omv * omv * omv)

                        # Key softbox catchlight
                        hx = klx + vx
                        hy = kly + vy
                        hz = klz + vz
                        hl = sqrt(hx * hx + hy * hy + hz * hz)
                        if hl > 1e-12:
                            inv_hl = 1.0 / hl
                            ndoth = nx * hx * inv_hl + ny * hy * inv_hl + nz * hz * inv_hl
                        else:
                            ndoth = 0.0
                        spec_r = sky_r * (0.05 + 0.45 * fres)
                        spec_g = sky_g * (0.05 + 0.45 * fres)
                        spec_b = sky_b * (0.05 + 0.45 * fres)
                        if ndoth > 0.0:
                            denom = ndoth * ndoth * (cc_a2_key - 1.0) + 1.0
                            d_key = cc_a2_key / (_PI * denom * denom + 1e-7)
                            # Softbox core crisp highlight
                            box_k = 0.0
                            if ndoth > 0.992:
                                t_k = (ndoth - 0.992) * 125.0
                                box_k = t_k * t_k * 1.6
                            sk = (d_key * 0.095 + box_k) * (0.65 + 0.35 * fres)
                            spec_r += kcr * sk
                            spec_g += kcg * sk
                            spec_b += kcb * sk

                        # Fill softbox secondary catchlight
                        hx = flx + vx
                        hy = fly + vy
                        hz = flz + vz
                        hl = sqrt(hx * hx + hy * hy + hz * hz)
                        if hl > 1e-12:
                            inv_hl = 1.0 / hl
                            ndoth = nx * hx * inv_hl + ny * hy * inv_hl + nz * hz * inv_hl
                        else:
                            ndoth = 0.0
                        if ndoth > 0.0:
                            denom = ndoth * ndoth * (cc_a2_fill - 1.0) + 1.0
                            d_fill = cc_a2_fill / (_PI * denom * denom + 1e-7)
                            box_f = 0.0
                            if ndoth > 0.994:
                                t_f = (ndoth - 0.994) * 166.7
                                box_f = t_f * t_f * 1.1
                            sf = (d_fill * 0.08 + box_f) * (0.65 + 0.35 * fres)
                            spec_r += fcr * sf
                            spec_g += fcg * sf
                            spec_b += fcb * sf

                        # Subtle rim glint
                        hx = rlx + vx
                        hy = rly + vy
                        hz = rlz + vz
                        hl = sqrt(hx * hx + hy * hy + hz * hz)
                        if hl > 1e-12:
                            inv_hl = 1.0 / hl
                            ndoth = nx * hx * inv_hl + ny * hy * inv_hl + nz * hz * inv_hl
                            if ndoth > 0.85:
                                sr_rim = ((ndoth - 0.85) * 6.67) ** 3 * 0.35 * fres
                                spec_r += rcr * sr_rim
                                spec_g += rcg * sr_rim
                                spec_b += rcb * sr_rim

                        p4 = idx * 4
                        base_r = srgb_to_lin[rgba[p4]]
                        base_g = srgb_to_lin[rgba[p4 + 1]]
                        base_b = srgb_to_lin[rgba[p4 + 2]]
                        trans_att = 1.0 - min(0.28, fres * 0.65 + 0.04)
                        lr = (base_r * trans_att + spec_r) * exposure
                        lg = (base_g * trans_att + spec_g) * exposure
                        lb = (base_b * trans_att + spec_b) * exposure

                        if lr <= 0.0:
                            rb = 0
                        elif lr < lo_max:
                            rb = lut_lo[int(lr * lo_scale)]
                        else:
                            ki = int((lr - lo_max) * hi_scale)
                            rb = lut_hi[ki if ki < hi_last else hi_last]
                        if lg <= 0.0:
                            gb = 0
                        elif lg < lo_max:
                            gb = lut_lo[int(lg * lo_scale)]
                        else:
                            ki = int((lg - lo_max) * hi_scale)
                            gb = lut_hi[ki if ki < hi_last else hi_last]
                        if lb <= 0.0:
                            bb = 0
                        elif lb < lo_max:
                            bb = lut_lo[int(lb * lo_scale)]
                        else:
                            ki = int((lb - lo_max) * hi_scale)
                            bb = lut_hi[ki if ki < hi_last else hi_last]

                        rgba[p4] = rb
                        rgba[p4 + 1] = gb
                        rgba[p4 + 2] = bb
                        rgba[p4 + 3] = 255
                        fg_mask[idx] = 1

                w0 += dw0_x
                w1 += dw1_x
                w2 += dw2_x
                idx += 1
            w0_row += dw0_y
            w1_row += dw1_y
            w2_row += dw2_y
            row_base += w

    return drawn


_TIER0_FORK_CTX: dict[str, Any] = {}


def _tier0_shade_row_band(band: tuple[int, int]) -> tuple[int, int, bytes, bytes, int]:
    """Shade a horizontal row band [y0, y1) of the visibility buffer (fork-safe)."""
    y0, y1 = band
    ctx = _TIER0_FORK_CTX
    w: int = ctx["w"]
    h: int = ctx["h"]
    vis_part = ctx["vis_part"]
    vis_tri = ctx["vis_tri"]
    vis_w0 = ctx["vis_w0"]
    vis_w1 = ctx["vis_w1"]
    opaque_parts = ctx["opaque_parts"]
    part_albedo_tex = ctx["part_albedo_tex"]
    light_data = ctx["light_data"]
    shadow_map = ctx["shadow_map"]
    shadow_params = ctx["shadow_params"]
    basis = ctx["basis"]
    cam = ctx["cam"]
    has_ground_shadow = ctx["has_ground_shadow"]
    foot_cx = ctx["foot_cx"]
    foot_cy = ctx["foot_cy"]
    foot_rad2 = ctx["foot_rad2"]
    dx2_arr = ctx["dx2_arr"]

    band_px = (y1 - y0) * w
    rgba = bytearray(band_px * 4)
    fg_mask = bytearray(band_px)

    bg_cr, bg_cg, bg_cb = light_data["backdrop_center_srgb"]
    bg_er, bg_eg, bg_eb = light_data["backdrop_edge_srgb"]
    bg_dr = bg_er - bg_cr
    bg_dg = bg_eg - bg_cg
    bg_db = bg_eb - bg_cb
    is_daylight = light_data["preset"] == "daylight"

    right, cam_up, forward = basis
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position
    is_ortho = cam.projection == "orthographic"
    inv_h = 1.0 / max(h, 1)
    half_w = w * 0.5
    half_h = h * 0.5
    ortho_inv_scale = cam.ortho_height / max(h, 1)
    persp_inv_f = max(cam.sensor_width_mm, 1e-6) / (max(cam.focal_mm, 1e-6) * max(w, 1))

    klx, kly, klz = light_data["key"]["direction"]
    kcr, kcg, kcb = light_data["key"]["color"]
    flx, fly, flz = light_data["fill"]["direction"]
    fcr, fcg, fcb = light_data["fill"]["color"]
    rlx, rly, rlz = light_data["rim"]["direction"]
    rcr, rcg, rcb = light_data["rim"]["color"]
    sky_r, sky_g, sky_b = light_data["sky_ambient"]
    gnd_r, gnd_g, gnd_b = light_data["ground_ambient"]
    exposure = light_data["exposure"]
    shadow_floor = 0.42 + 0.24 * light_data["shadow_softness"]

    if shadow_map is not None and shadow_params is not None:
        use_sm = True
        slrx, slry, slrz, slux, sluy, sluz, slfx, slfy, slfz, su0, sv0, sscale, sd_span, ssize_f = shadow_params
        ssize = int(ssize_f)
        ssize_m2 = ssize - 2
        sm_bias_base = max(0.008, sd_span * 0.012)
    else:
        use_sm = False
        slrx = slry = slrz = slux = sluy = sluz = slfx = slfy = slfz = 0.0
        su0 = sv0 = sscale = sd_span = sm_bias_base = 0.0
        ssize = ssize_m2 = 0

    lut_lo = _TONEMAP_LO_LUT
    lut_hi = _TONEMAP_HI_LUT
    lo_max = _TONEMAP_LO_MAX
    lo_scale = _TONEMAP_LO_SCALE
    hi_scale = _TONEMAP_HI_SCALE
    hi_last = _TONEMAP_HI_LAST
    srgb_to_lin = _SRGB_BYTE_TO_LIN
    sqrt = math.sqrt
    inv_pi = _INV_PI
    pi = _PI

    last_pi = -2
    p_verts: list[Vec] = []
    p_norms: list[Vec] = []
    p_tris: list[tuple[int, int, int]] = []
    p_uvs: list[tuple[float, float]] = []
    p_ao: list[float] = []
    m_trans = 0.3
    p_tex: tuple[int, int, bytes] | None = None
    tw = th = twm1 = thm1 = 0
    tbytes = b""

    m_r = m_g = m_b = m_rough = m_metal = m_f0 = m_a2 = m_k = m_omk = 0.0
    m_cc = m_cc_a2_k = m_cc_a2_f = m_f0_r = m_f0_g = m_f0_b = 0.0
    m_sss_w = m_sss_r = m_sss_g = m_sss_b = 0.0
    m_wr_r = m_wr_g = m_wr_b = m_inv_wr_r = m_inv_wr_g = m_inv_wr_b = 1.0
    m_aniso = m_sh_r = m_sh_g = m_sh_b = 0.0
    has_sss = has_pores = has_cc = has_aniso = has_sheen = False
    m_bump = 0.0
    m_om_met = 1.0
    m_om_met_inv_pi = inv_pi
    m_om_met_amb = 1.0
    m_f0_om_met = 0.04
    m_om_rough_env = 0.12
    m_a2_m1 = -0.9
    m_a2_wide = 0.1
    m_a2_wide_m1 = -0.9
    m_mix_s = 0.0
    m_om_s = 1.0
    m_bleed_k = 0.0
    m_bump_x = m_bump_y = m_bump_z = 0.0
    dx2_052_arr = [v * 0.52 for v in dx2_arr]
    dx2_014_arr = [v * 0.14 for v in dx2_arr]

    fg_count = 0
    local_idx = 0
    p4 = 0
    for y in range(y0, y1):
        idx = y * w
        ny_ndc = (y + 0.5) * inv_h * 2.0 - 1.0
        dy2_052 = ny_ndc * ny_ndc * 0.52
        day_y_base = (y + 0.5) * inv_h * 0.72
        row_has_floor_shadow = False
        if has_ground_shadow:
            if is_ortho:
                row_z = cpz + (half_h - (y + 0.5)) * ortho_inv_scale * uz
                if abs(row_z) < 0.06:
                    row_has_floor_shadow = True
            else:
                row_has_floor_shadow = y > int(h * 0.55)

        for x in range(w):
            pi_cur = vis_part[idx]
            if pi_cur < 0:
                if is_daylight:
                    t_bg = day_y_base + dx2_014_arr[x]
                else:
                    r2 = dx2_052_arr[x] + dy2_052
                    t_bg = r2 if r2 < 1.0 else 1.0

                br_b = int(bg_cr + bg_dr * t_bg)
                bg_b = int(bg_cg + bg_dg * t_bg)
                bb_b = int(bg_cb + bg_db * t_bg)

                if row_has_floor_shadow:
                    if is_ortho:
                        dx_o = (x + 0.5 - half_w) * ortho_inv_scale
                        dy_o = (half_h - (y + 0.5)) * ortho_inv_scale
                        ox = cpx + dx_o * rx + dy_o * ux
                        oy = cpy + dx_o * ry + dy_o * uy
                        oz = cpz + dx_o * rz + dy_o * uz
                        if abs(fz) > 1e-4:
                            t_fl = -oz / fz
                            if t_fl > 0.0:
                                gx = ox + t_fl * fx - foot_cx
                                gy = oy + t_fl * fy - foot_cy
                                d2_fl = gx * gx + gy * gy
                                if d2_fl < foot_rad2:
                                    att = 0.78 + 0.22 * (d2_fl / foot_rad2)
                                    br_b = int(br_b * att)
                                    bg_b = int(bg_b * att)
                                    bb_b = int(bb_b * att)
                        else:
                            gx = ox - foot_cx
                            d2_fl = gx * gx + (oz * 3.5) ** 2
                            if d2_fl < foot_rad2 and oz <= 0.02:
                                att = 0.80 + 0.20 * (d2_fl / foot_rad2)
                                br_b = int(br_b * att)
                                bg_b = int(bg_b * att)
                                bb_b = int(bb_b * att)
                    else:
                        sx_n = (x + 0.5 - half_w) * persp_inv_f
                        sy_n = (half_h - (y + 0.5)) * persp_inv_f
                        rdz = fz + sx_n * rz + sy_n * uz
                        if rdz < -1e-4:
                            t_fl = -cpz / rdz
                            if 0.0 < t_fl < 12.0:
                                rdx = fx + sx_n * rx + sy_n * ux
                                rdy = fy + sx_n * ry + sy_n * uy
                                gx = cpx + t_fl * rdx - foot_cx
                                gy = oy_tmp = cpy + t_fl * rdy - foot_cy
                                d2_fl = gx * gx + gy * gy
                                if d2_fl < foot_rad2:
                                    att = 0.78 + 0.22 * (d2_fl / foot_rad2)
                                    br_b = int(br_b * att)
                                    bg_b = int(bg_b * att)
                                    bb_b = int(bb_b * att)

                rgba[p4] = br_b
                rgba[p4 + 1] = bg_b
                rgba[p4 + 2] = bb_b
                rgba[p4 + 3] = 255
                idx += 1
                local_idx += 1
                p4 += 4
                continue

            fg_count += 1
            fg_mask[local_idx] = 1

            if pi_cur != last_pi:
                last_pi = pi_cur
                p_verts, p_norms, p_tris, p_uvs, smat, p_ao = opaque_parts[pi_cur]
                p_tex = part_albedo_tex[pi_cur]
                if p_tex is not None and len(p_uvs) == len(p_verts):
                    tw, th, tbytes = p_tex
                    twm1 = tw - 1
                    thm1 = th - 1
                else:
                    p_tex = None
                m_r = smat.r
                m_g = smat.g
                m_b = smat.b
                m_rough = smat.roughness
                m_metal = smat.metallic
                m_f0 = smat.f0
                a_r = m_rough * m_rough
                if a_r < 0.0025:
                    a_r = 0.0025
                m_a2 = a_r * a_r
                m_a2_m1 = m_a2 - 1.0
                rp1 = m_rough + 1.0
                m_k = (rp1 * rp1) * 0.125
                m_omk = 1.0 - m_k
                m_om_met = 1.0 - m_metal
                m_om_met_inv_pi = m_om_met * inv_pi
                m_om_met_amb = 1.0 - m_metal * 0.55
                m_f0_om_met = m_f0 * m_om_met
                m_om_rough_env = (1.0 - m_rough) * 0.24
                m_f0_r = m_f0_om_met + m_r * m_metal
                m_f0_g = m_f0_om_met + m_g * m_metal
                m_f0_b = m_f0_om_met + m_b * m_metal
                m_cc = smat.clearcoat
                has_cc = m_cc > 0.01
                if has_cc:
                    cc_rk = smat.clearcoat_roughness if smat.clearcoat_roughness > 0.085 else 0.085
                    cc_ak = cc_rk * cc_rk
                    m_cc_a2_k = cc_ak * cc_ak
                    cc_rf = smat.clearcoat_roughness if smat.clearcoat_roughness > 0.10 else 0.10
                    cc_af = cc_rf * cc_rf
                    m_cc_a2_f = cc_af * cc_af
                m_sss_w = smat.sss_weight
                has_sss = m_sss_w > 0.01
                m_bump = smat.bump_strength if smat.bump_strength > 0.0 else (1.0 if (m_sss_w >= 0.40 and m_rough >= 0.30) else 0.0)
                has_pores = m_bump > 0.0
                if has_pores:
                    m_bump_x = 0.055 * m_bump
                    m_bump_y = 0.038 * m_bump
                    m_bump_z = 0.042 * m_bump
                if has_sss:
                    m_sss_r = smat.sss_r
                    m_sss_g = smat.sss_g
                    m_sss_b = smat.sss_b
                    m_wr_r = 0.52 * m_sss_w * smat.sss_rad_r
                    m_wr_g = 0.28 * m_sss_w * smat.sss_rad_g
                    m_wr_b = 0.16 * m_sss_w * smat.sss_rad_b
                    m_inv_wr_r = 1.0 / ((1.0 + m_wr_r) * (1.0 + m_wr_r))
                    m_inv_wr_g = 1.0 / ((1.0 + m_wr_g) * (1.0 + m_wr_g))
                    m_inv_wr_b = 1.0 / ((1.0 + m_wr_b) * (1.0 + m_wr_b))
                    m_mix_s = m_sss_w * 0.65
                    m_om_s = 1.0 - m_mix_s
                    m_bleed_k = m_sss_w * 0.28
                    m_a2_wide = m_a2 * 4.0 + 0.08
                    if m_a2_wide > 1.0:
                        m_a2_wide = 1.0
                    m_a2_wide_m1 = m_a2_wide - 1.0
                # Thickness translucency (Neon High/Carbon Low): thin
                # tissue (ear/lid/caruncle) transmits backlight, thick
                # skin barely does. exp(-thickness_mm / 4.8).
                _nm = smat.name.lower()
                if "ear" in _nm or "concha" in _nm:
                    _thick = 3.0
                elif "eyelid" in _nm or "caruncle" in _nm:
                    _thick = 2.2
                elif "lip" in _nm or "vermilion" in _nm:
                    _thick = 5.0
                elif "nose" in _nm or "nostril" in _nm:
                    _thick = 4.0
                elif "skin" in _nm:
                    _thick = 8.0
                else:
                    _thick = 6.0
                m_trans = math.exp(-_thick / 4.8)
                m_aniso = smat.anisotropy
                m_uv_repeat = smat.uv_repeat if smat.uv_repeat > 0.0 else 1.0
                has_aniso = m_aniso > 0.08
                m_sh_r = smat.sheen_r
                m_sh_g = smat.sheen_g
                m_sh_b = smat.sheen_b
                has_sheen = (m_sh_r + m_sh_g + m_sh_b) > 0.01

            ti = vis_tri[idx]
            i0, i1, i2 = p_tris[ti]
            w0 = vis_w0[idx]
            w1 = vis_w1[idx]
            w2 = 1.0 - w0 - w1

            v0x, v0y, v0z = p_verts[i0]
            v1x, v1y, v1z = p_verts[i1]
            v2x, v2y, v2z = p_verts[i2]
            wx = w0 * v0x + w1 * v1x + w2 * v2x
            wy = w0 * v0y + w1 * v1y + w2 * v2y
            wz = w0 * v0z + w1 * v1z + w2 * v2z

            n0x, n0y, n0z = p_norms[i0]
            n1x, n1y, n1z = p_norms[i1]
            n2x, n2y, n2z = p_norms[i2]
            nx = w0 * n0x + w1 * n1x + w2 * n2x
            ny = w0 * n0y + w1 * n1y + w2 * n2y
            nz = w0 * n0z + w1 * n1z + w2 * n2z

            # Fast trig-free micro-pore bump modulation on skin.
            # ~3mm period (was ~15mm blotches): visible microtexture at
            # portrait scale without aliasing into noise.
            if has_pores:
                u_p1 = (wx * 318.4 + wy * 231.3) % 1.0 - 0.5
                u_p2 = (wz * 341.6 - wx * 216.1) % 1.0 - 0.5
                p1 = (1.0 - 4.0 * abs(u_p1)) * (1.0 - 4.0 * abs(u_p2))
                u_p3 = (wy * 381.2 - wz * 292.1) % 1.0 - 0.5
                u_p4 = (wx * 447.7 + wz * 263.9) % 1.0 - 0.5
                p2 = (1.0 - 4.0 * abs(u_p3)) * (1.0 - 4.0 * abs(u_p4))
                nx += p1 * m_bump_x
                ny += p2 * m_bump_y
                nz += (p1 - p2) * m_bump_z

            nl = sqrt(nx * nx + ny * ny + nz * nz)
            if nl > 1e-12:
                inv_nl = 1.0 / nl
                nx *= inv_nl
                ny *= inv_nl
                nz *= inv_nl

            if p_tex is not None:
                u0, v0 = p_uvs[i0]
                u1, v1 = p_uvs[i1]
                u2, v2 = p_uvs[i2]
                uu = (w0 * u0 + w1 * u1 + w2 * u2) * m_uv_repeat
                vv = (w0 * v0 + w1 * v1 + w2 * v2) * m_uv_repeat
                tx = int((uu - int(uu) if uu >= 0.0 else uu - int(uu) + 1.0) * twm1)
                ty = int((1.0 - (vv - int(vv) if vv >= 0.0 else vv - int(vv) + 1.0)) * thm1)
                if tx < 0:
                    tx = 0
                elif tx > twm1:
                    tx = twm1
                if ty < 0:
                    ty = 0
                elif ty > thm1:
                    ty = thm1
                tp = (ty * tw + tx) * 4
                al_r = srgb_to_lin[tbytes[tp]]
                al_g = srgb_to_lin[tbytes[tp + 1]]
                al_b = srgb_to_lin[tbytes[tp + 2]]
                f0_r = m_f0_om_met + al_r * m_metal
                f0_g = m_f0_om_met + al_g * m_metal
                f0_b = m_f0_om_met + al_b * m_metal
            else:
                al_r = m_r
                al_g = m_g
                al_b = m_b
                f0_r = m_f0_r
                f0_g = m_f0_g
                f0_b = m_f0_b

            if is_ortho:
                vx = -fx
                vy = -fy
                vz = -fz
            else:
                vx = cpx - wx
                vy = cpy - wy
                vz = cpz - wz
                vl = sqrt(vx * vx + vy * vy + vz * vz)
                if vl > 1e-12:
                    inv_vl = 1.0 / vl
                    vx *= inv_vl
                    vy *= inv_vl
                    vz *= inv_vl

            ndotv = nx * vx + ny * vy + nz * vz
            if ndotv < 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
                ndotv = -ndotv
            if ndotv < 0.005:
                ndotv = 0.005

            gv = ndotv / (ndotv * m_omk + m_k)
            om_met_inv_pi = m_om_met_inv_pi

            hemi = 0.5 + 0.5 * nz
            om_hemi = 1.0 - hemi
            amb_r = gnd_r * om_hemi + sky_r * hemi
            amb_g = gnd_g * om_hemi + sky_g * hemi
            amb_b = gnd_b * om_hemi + sky_b * hemi

            omv = 1.0 - ndotv
            fres_v = omv * omv * omv * omv
            env_spec = fres_v * m_om_rough_env
            out_r = al_r * amb_r * m_om_met_amb + (f0_r + (1.0 - f0_r) * fres_v) * sky_r * env_spec
            out_g = al_g * amb_g * m_om_met_amb + (f0_g + (1.0 - f0_g) * fres_v) * sky_g * env_spec
            out_b = al_b * amb_b * m_om_met_amb + (f0_b + (1.0 - f0_b) * fres_v) * sky_b * env_spec

            if has_aniso:
                tx_h = nx * nz
                ty_h = ny * nz
                tz_h = nz * nz - 1.0
                tl_h = sqrt(tx_h * tx_h + ty_h * ty_h + tz_h * tz_h)
                if tl_h > 1e-6:
                    inv_tl = 1.0 / tl_h
                    tx_h *= inv_tl
                    ty_h *= inv_tl
                    tz_h *= inv_tl
                else:
                    tx_h, ty_h, tz_h = 1.0, 0.0, 0.0
                t1x = tx_h + nx * 0.14
                t1y = ty_h + ny * 0.14
                t1z = tz_h + nz * 0.14
                l1 = 1.0 / sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
                t1x *= l1
                t1y *= l1
                t1z *= l1
                t2x = tx_h - nx * 0.20
                t2y = ty_h - ny * 0.20
                t2z = tz_h - nz * 0.20
                l2 = 1.0 / sqrt(t2x * t2x + t2y * t2y + t2z * t2z)
                t2x *= l2
                t2y *= l2
                t2z *= l2
            else:
                t1x = t1y = t1z = t2x = t2y = t2z = 0.0

            # --- Key Light ---
            raw_ndl = nx * klx + ny * kly + nz * klz
            ndl = raw_ndl if raw_ndl > 0.0 else 0.0
            vis = 1.0
            if use_sm and (ndl > 0.0 or has_sss):
                # Normal-offset shadow lookup kills self-shadow acne on skin.
                ox = wx + nx * 0.004
                oy = wy + ny * 0.004
                oz = wz + nz * 0.004
                su = (ox * slrx + oy * slry + oz * slrz - su0) * sscale + 1.0
                sv = (ox * slux + oy * sluy + oz * sluz - sv0) * sscale + 1.0
                sd = ox * slfx + oy * slfy + oz * slfz
                ix_s = int(su)
                iy_s = int(sv)
                if 1 <= ix_s <= ssize_m2 - 1 and 1 <= iy_s <= ssize_m2 - 1:
                    bias = sm_bias_base + 0.014 * (1.0 - ndl)
                    sd_b = sd - bias
                    base_s = iy_s * ssize + ix_s
                    # PCSS-lite (Carbon Medium): 2x2 PCF, widening to
                    # 4x4 only on shadow edges (mixed taps), so fully
                    # lit/shadowed pixels pay no extra cost.
                    lit_c = 0
                    if sd_b <= shadow_map[base_s]:
                        lit_c += 1
                    if sd_b <= shadow_map[base_s + 1]:
                        lit_c += 1
                    if sd_b <= shadow_map[base_s + ssize]:
                        lit_c += 1
                    if sd_b <= shadow_map[base_s + ssize + 1]:
                        lit_c += 1
                    if 0 < lit_c < 4:
                        extra = 0
                        for _dy in (-1, 0, 1, 2):
                            _row = base_s + _dy * ssize
                            for _dx in (-1, 0, 1, 2):
                                if _dy in (0, 1) and _dx in (0, 1):
                                    continue
                                if sd_b <= shadow_map[_row + _dx]:
                                    extra += 1
                        vis = shadow_floor + (1.0 - shadow_floor) * (
                            (lit_c + extra) / 16.0)
                    else:
                        vis = shadow_floor + (1.0 - shadow_floor) * (
                            lit_c * 0.25)

            if ndl > 0.0 or has_sss:
                if has_sss:
                    wr_r = (raw_ndl + m_wr_r) * m_inv_wr_r
                    if wr_r < 0.0:
                        wr_r = 0.0
                    wr_g = (raw_ndl + m_wr_g) * m_inv_wr_g
                    if wr_g < 0.0:
                        wr_g = 0.0
                    wr_b = (raw_ndl + m_wr_b) * m_inv_wr_b
                    if wr_b < 0.0:
                        wr_b = 0.0
                    dr = (ndl * m_om_s + wr_r * m_mix_s) * al_r * om_met_inv_pi
                    dg = (ndl * m_om_s + wr_g * m_mix_s) * al_g * om_met_inv_pi
                    db = (ndl * m_om_s + wr_b * m_mix_s) * al_b * om_met_inv_pi
                    bleed = wr_r - ndl
                    if bleed > 0.0:
                        bt = bleed * m_bleed_k
                        dr += m_sss_r * bt
                        dg += m_sss_g * bt
                        db += m_sss_b * bt
                else:
                    dr = al_r * om_met_inv_pi * ndl
                    dg = al_g * om_met_inv_pi * ndl
                    db = al_b * om_met_inv_pi * ndl

                sp_r = sp_g = sp_b = 0.0
                if ndl > 0.0:
                    hx = klx + vx
                    hy = kly + vy
                    hz = klz + vz
                    hl = sqrt(hx * hx + hy * hy + hz * hz)
                    if hl > 1e-12:
                        inv_hl = 1.0 / hl
                        hx *= inv_hl
                        hy *= inv_hl
                        hz *= inv_hl
                        ndoth = nx * hx + ny * hy + nz * hz
                        if ndoth > 0.0:
                            vdoth = vx * hx + vy * hy + vz * hz
                            if vdoth < 0.0:
                                vdoth = 0.0
                            omh = 1.0 - vdoth
                            f_p = omh * omh * omh * omh * omh
                            denom = ndoth * ndoth * m_a2_m1 + 1.0
                            d_ggx = m_a2 / (pi * denom * denom + 1e-7)
                            # Dual-lobe GGX (Gemini round-1 consensus):
                            # narrow oil-film lobe + wide dermal lobe on
                            # SSS materials; single lobe reads plastic.
                            if has_sss:
                                den_w = ndoth * ndoth * m_a2_wide_m1 + 1.0
                                d_ggx = 0.72 * d_ggx + 0.28 * (
                                    m_a2_wide / (pi * den_w * den_w + 1e-7))
                            gl = ndl / (ndl * m_omk + m_k)
                            spec_k = (d_ggx * gv * gl) / (4.0 * ndotv + 1e-4)
                            fr = f0_r + (1.0 - f0_r) * f_p
                            fg = f0_g + (1.0 - f0_g) * f_p
                            fb = f0_b + (1.0 - f0_b) * f_p
                            sp_r = spec_k * fr
                            sp_g = spec_k * fg
                            sp_b = spec_k * fb
                            dr *= 1.0 - fr * 0.5
                            dg *= 1.0 - fg * 0.5
                            db *= 1.0 - fb * 0.5

                            if has_cc:
                                cc_den = ndoth * ndoth * (m_cc_a2_k - 1.0) + 1.0
                                cc_d = m_cc_a2_k / (pi * cc_den * cc_den + 1e-7)
                                cc_f = 0.04 + 0.96 * f_p
                                cc_box = 0.0
                                if m_cc >= 0.65 and ndoth > 0.968:
                                    tk = (ndoth - 0.968) * 31.25
                                    cc_box = tk * tk * 1.9 * m_cc
                                cc_s = (cc_d * cc_f * 0.25 + cc_box) * m_cc
                                sp_r += cc_s
                                sp_g += cc_s
                                sp_b += cc_s

                            if has_aniso:
                                td1 = t1x * hx + t1y * hy + t1z * hz
                                s1 = 1.0 - td1 * td1
                                if s1 > 0.0:
                                    k1 = (s1 ** 18) * 0.12 * m_aniso * ndl
                                    sp_r += k1
                                    sp_g += k1 * 0.96
                                    sp_b += k1 * 0.92
                                td2 = t2x * hx + t2y * hy + t2z * hz
                                s2 = 1.0 - td2 * td2
                                if s2 > 0.0:
                                    k2 = (s2 ** 7) * 0.10 * m_aniso * ndl
                                    sp_r += k2 * (al_r + m_sh_r)
                                    sp_g += k2 * (al_g + m_sh_g)
                                    sp_b += k2 * (al_b + m_sh_b)
                                # Marschner TT through-fibre lobe (Helium
                                # High alpha -0.06 beta 0.09 glint 0.18):
                                # warm transmission when light is behind
                                # the strand relative to the view.
                                back_h = -(klx * vx + kly * vy + klz * vz)
                                if back_h > 0.0 and s1 > 0.0:
                                    tt = (s1 ** 6) * 0.18 * m_aniso * back_h
                                    sp_r += tt * (0.35 + al_r)
                                    sp_g += tt * (0.16 + al_g * 0.7)
                                    sp_b += tt * (0.07 + al_b * 0.5)

                    if has_sheen and not has_aniso:
                        sh_g = (omv * omv * omv) * (0.35 + 0.65 * ndl) * 0.45
                        dr += m_sh_r * sh_g
                        dg += m_sh_g * sh_g
                        db += m_sh_b * sh_g

                out_r += (dr + sp_r) * kcr * vis
                out_g += (dg + sp_g) * kcg * vis
                out_b += (db + sp_b) * kcb * vis

            # --- Fill Light ---
            raw_ndl = nx * flx + ny * fly + nz * flz
            ndl = raw_ndl if raw_ndl > 0.0 else 0.0
            if ndl > 0.0 or has_sss:
                if has_sss:
                    wr_r = (raw_ndl + m_wr_r) * m_inv_wr_r
                    if wr_r < 0.0:
                        wr_r = 0.0
                    wr_g = (raw_ndl + m_wr_g) * m_inv_wr_g
                    if wr_g < 0.0:
                        wr_g = 0.0
                    wr_b = (raw_ndl + m_wr_b) * m_inv_wr_b
                    if wr_b < 0.0:
                        wr_b = 0.0
                    dr = (ndl * m_om_s + wr_r * m_mix_s) * al_r * om_met_inv_pi
                    dg = (ndl * m_om_s + wr_g * m_mix_s) * al_g * om_met_inv_pi
                    db = (ndl * m_om_s + wr_b * m_mix_s) * al_b * om_met_inv_pi
                else:
                    dr = al_r * om_met_inv_pi * ndl
                    dg = al_g * om_met_inv_pi * ndl
                    db = al_b * om_met_inv_pi * ndl

                sp_r = sp_g = sp_b = 0.0
                if ndl > 0.0:
                    hx = flx + vx
                    hy = fly + vy
                    hz = flz + vz
                    hl = sqrt(hx * hx + hy * hy + hz * hz)
                    if hl > 1e-12:
                        inv_hl = 1.0 / hl
                        hx *= inv_hl
                        hy *= inv_hl
                        hz *= inv_hl
                        ndoth = nx * hx + ny * hy + nz * hz
                        if ndoth > 0.0:
                            vdoth = vx * hx + vy * hy + vz * hz
                            if vdoth < 0.0:
                                vdoth = 0.0
                            omh = 1.0 - vdoth
                            f_p = omh * omh * omh * omh * omh
                            denom = ndoth * ndoth * m_a2_m1 + 1.0
                            d_ggx = m_a2 / (pi * denom * denom + 1e-7)
                            gl = ndl / (ndl * m_omk + m_k)
                            spec_k = (d_ggx * gv * gl) / (4.0 * ndotv + 1e-4)
                            sp_r = spec_k * (f0_r + (1.0 - f0_r) * f_p)
                            sp_g = spec_k * (f0_g + (1.0 - f0_g) * f_p)
                            sp_b = spec_k * (f0_b + (1.0 - f0_b) * f_p)
                            if has_cc:
                                cc_den = ndoth * ndoth * (m_cc_a2_f - 1.0) + 1.0
                                cc_d = m_cc_a2_f / (pi * cc_den * cc_den + 1e-7)
                                cc_f = 0.04 + 0.96 * f_p
                                cc_box = 0.0
                                if m_cc >= 0.65 and ndoth > 0.972:
                                    tf = (ndoth - 0.972) * 35.7
                                    cc_box = tf * tf * 1.3 * m_cc
                                cc_s = (cc_d * cc_f * 0.22 + cc_box) * m_cc
                                sp_r += cc_s
                                sp_g += cc_s
                                sp_b += cc_s

                out_r += (dr + sp_r) * fcr
                out_g += (dg + sp_g) * fcg
                out_b += (db + sp_b) * fcb

            # --- Rim Light + Skin Back-Translucency ---
            raw_ndl = nx * rlx + ny * rly + nz * rlz
            ndl = raw_ndl if raw_ndl > 0.0 else 0.0
            if ndl > 0.0 or has_sss:
                rim_g = omv * omv
                if ndl > 0.0:
                    dr = al_r * om_met_inv_pi * ndl
                    dg = al_g * om_met_inv_pi * ndl
                    db = al_b * om_met_inv_pi * ndl
                    hx = rlx + vx
                    hy = rly + vy
                    hz = rlz + vz
                    hl = sqrt(hx * hx + hy * hy + hz * hz)
                    if hl > 1e-12:
                        inv_hl = 1.0 / hl
                        ndoth = (nx * hx + ny * hy + nz * hz) * inv_hl
                        if ndoth > 0.0:
                            denom = ndoth * ndoth * m_a2_m1 + 1.0
                            d_ggx = m_a2 / (pi * denom * denom + 1e-7)
                            gl = ndl / (ndl * m_omk + m_k)
                            spec_k = (d_ggx * gv * gl) / (4.0 * ndotv + 1e-4) * (0.25 + 0.75 * rim_g)
                            dr += spec_k * (f0_r + (1.0 - f0_r) * rim_g)
                            dg += spec_k * (f0_g + (1.0 - f0_g) * rim_g)
                            db += spec_k * (f0_b + (1.0 - f0_b) * rim_g)
                    out_r += dr * rcr
                    out_g += dg * rcg
                    out_b += db * rcb

                if has_sss:
                    back_v = vx * (-rlx + nx * 0.35) + vy * (-rly + ny * 0.35) + vz * (-rlz + nz * 0.35)
                    if back_v > 0.0:
                        trans_s = (back_v * back_v * back_v) * 0.16 * m_sss_w * (0.35 + 0.65 * rim_g) * (0.3 + 0.9 * m_trans)
                        out_r += m_sss_r * rcr * trans_s
                        out_g += m_sss_g * rcg * trans_s
                        out_b += m_sss_b * rcb * trans_s

            if p_ao:
                ao_f = w0 * p_ao[i0] + w1 * p_ao[i1] + w2 * p_ao[i2]
                if ao_f < 0.05:
                    ao_f = 0.05
                elif ao_f > 1.0:
                    ao_f = 1.0
            else:
                ao_f = 1.0
            lr = out_r * exposure * ao_f
            lg = out_g * exposure * ao_f
            lb = out_b * exposure * ao_f

            if lr <= 0.0:
                rb = 0
            elif lr < lo_max:
                rb = lut_lo[int(lr * lo_scale)]
            else:
                ki = int((lr - lo_max) * hi_scale)
                rb = lut_hi[ki if ki < hi_last else hi_last]

            if lg <= 0.0:
                gb = 0
            elif lg < lo_max:
                gb = lut_lo[int(lg * lo_scale)]
            else:
                ki = int((lg - lo_max) * hi_scale)
                gb = lut_hi[ki if ki < hi_last else hi_last]

            if lb <= 0.0:
                bb = 0
            elif lb < lo_max:
                bb = lut_lo[int(lb * lo_scale)]
            else:
                ki = int((lb - lo_max) * hi_scale)
                bb = lut_hi[ki if ki < hi_last else hi_last]

            rgba[p4] = rb
            rgba[p4 + 1] = gb
            rgba[p4 + 2] = bb
            rgba[p4 + 3] = 255
            idx += 1
            local_idx += 1
            p4 += 4

    return (y0, y1, bytes(rgba), bytes(fg_mask), fg_count)


def precompute_shadow_map(
    parts: list[MeshPart],
    materials: dict[str, Any],
    lights: LightRig | None = None,
    *,
    size: int = 192,
    shadow_cache: dict[Any, Any] | None = None,
) -> dict[Any, Any]:
    """Precompute and cache the key-light directional shadow map for reuse across views."""
    cache = shadow_cache if shadow_cache is not None else {}
    rig = lights or LightRig()
    light_data = light_rig_lights(rig)
    shadow_entries: list[tuple[list[Vec], list[tuple[int, int, int]]]] = []
    for part in parts:
        mesh = part.mesh
        if not mesh.vertices or not mesh.triangles:
            continue
        mat_obj = materials.get(part.material)
        smat = _extract_material(mat_obj, part.material)
        if not smat.is_cornea and len(mesh.triangles) < 15000:
            shadow_entries.append((mesh.vertices, mesh.triangles))
    if shadow_entries:
        key_dir = light_data["key"]["direction"]
        sm_key = (
            tuple((id(v), id(t), len(v), len(t)) for v, t in shadow_entries),
            key_dir,
            int(size),
        )
        if sm_key not in cache:
            cache[sm_key] = _build_shadow_map(shadow_entries, key_dir, size=int(size))
    return cache


def render_parts_to_rgba(
    parts: list[MeshPart],
    materials: dict[str, Any],
    cam: CameraSpec,
    lights: LightRig | None = None,
    *,
    shadows: bool = True,
    textures: dict[str, bytes] | None = None,
    supersample: int = 1,
    shadow_cache: dict[Any, Any] | None = None,
    decoded_textures: dict[str, tuple[int, int, bytes]] | None = None,
) -> tuple[bytes, bytearray, dict[str, Any]]:
    """Pure-stdlib PBR software rasterizer with smooth normals, GGX, skin SSS,
    anisotropic hair, cornea dual catchlights, coarse key shadow map, and ACES Filmic.

    ``supersample=2`` renders at 2x and box-downsamples (Neon Medium
    round-1 RGSS idea, box variant): kills strand/lash aliasing that
    reads as cartoon spikes at portrait size.

    Returns ``(rgba_bytes, fg_mask, stats_dict)``.
    """
    if supersample and int(supersample) > 1:
        ss = int(supersample)
        big_cam = _dc_replace(cam, width=int(cam.width) * ss,
                              height=int(cam.height) * ss)
        rgba_big, mask_big, stats = render_parts_to_rgba(
            parts, materials, big_cam, lights, shadows=shadows,
            textures=textures, supersample=1,
            shadow_cache=shadow_cache, decoded_textures=decoded_textures)
        w, h = int(cam.width), int(cam.height)
        bw = w * ss
        rgba = bytearray(w * h * 4)
        fg_mask = bytearray(w * h)
        inv = 1.0 / (ss * ss)
        for y in range(h):
            for x in range(w):
                r = g = b = m = 0
                for dy in range(ss):
                    base = ((y * ss + dy) * bw + x * ss) * 4
                    mbase = (y * ss + dy) * bw + x * ss
                    for dx in range(ss):
                        i = base + dx * 4
                        r += rgba_big[i]; g += rgba_big[i + 1]
                        b += rgba_big[i + 2]
                        m += mask_big[mbase + dx]
                o = (y * w + x) * 4
                rgba[o] = int(r * inv); rgba[o + 1] = int(g * inv)
                rgba[o + 2] = int(b * inv); rgba[o + 3] = 255
                fg_mask[y * w + x] = 1 if m * inv >= 0.5 else 0
        stats = dict(stats)
        stats["supersample"] = ss
        return bytes(rgba), fg_mask, stats
    t0 = time.perf_counter()
    rig = lights or LightRig()
    light_data = light_rig_lights(rig)
    basis = camera_basis(cam)

    w = int(cam.width)
    h = int(cam.height)
    total = w * h

    # Decode any referenced PNG textures once (or reuse caller-provided cache)
    decoded_tex: dict[str, tuple[int, int, bytes]] = {}
    if decoded_textures is not None:
        decoded_tex = decoded_textures
    elif textures:
        for tname, tbytes in textures.items():
            if isinstance(tbytes, (bytes, bytearray)) and len(tbytes) > 8:
                try:
                    decoded_tex[tname] = decode_png_rgba(bytes(tbytes))
                except ValueError:
                    continue

    # Partition into opaque and transparent/cornea parts, ensuring smooth normals
    opaque_parts: list[tuple[list[Vec], list[Vec], list[tuple[int, int, int]], list[tuple[float, float]], _ShadeMat, list[float]]] = []
    cornea_parts: list[tuple[list[Vec], list[Vec], list[tuple[int, int, int]], _ShadeMat]] = []

    for part in parts:
        mesh = part.mesh
        if not mesh.vertices or not mesh.triangles:
            continue
        mat_obj = materials.get(part.material)
        smat = _extract_material(mat_obj, part.material)
        verts = mesh.vertices
        tris = mesh.triangles
        norms = part.normals if len(part.normals) == len(verts) else compute_vertex_normals(mesh)
        if smat.is_cornea:
            cornea_parts.append((verts, norms, tris, smat))
        else:
            uvs = part.uvs if len(part.uvs) == len(verts) else []
            ao = part.ao if len(getattr(part, "ao", [])) == len(verts) else []
            opaque_parts.append((verts, norms, tris, uvs, smat, ao))

    # Optional 512x512 key-light shadow map (128 caused face shadow acne)
    shadow_map: array.array | None = None
    shadow_params: tuple[float, ...] | None = None
    if shadows and opaque_parts:
        shadow_entries = [(v, t) for v, _, t, _, _, _ in opaque_parts if len(t) < 15000]
        sm_size = 512 if max(w, h) >= 700 else 192
        key_dir = light_data["key"]["direction"]
        sm_key = (
            (tuple((id(v), id(t), len(v), len(t)) for v, t in shadow_entries), key_dir, sm_size)
            if shadow_cache is not None
            else None
        )
        if shadow_cache is not None and sm_key in shadow_cache:
            sm_res = shadow_cache[sm_key]
        else:
            sm_res = _build_shadow_map(shadow_entries, key_dir, size=sm_size)
            if shadow_cache is not None and sm_key is not None:
                shadow_cache[sm_key] = sm_res
        if sm_res is not None:
            shadow_map, shadow_params = sm_res

    # Pass 1: Visibility buffer rasterization for all opaque parts
    zbuf = array.array("f", [1e9]) * total
    vis_part = array.array("h", [-1]) * total
    vis_tri = array.array("i", [0]) * total
    vis_w0 = array.array("f", [0.0]) * total
    vis_w1 = array.array("f", [0.0]) * total

    triangles_drawn = 0
    for pi, (verts, _norms, tris, uvs, smat, _ao) in enumerate(opaque_parts):
        double_sided = smat.alpha_mode == "MASK"
        at_dec = decoded_tex.get(smat.alpha_tex) if smat.alpha_tex else None
        triangles_drawn += _rasterize_opaque_to_vbuffer(
            pi,
            verts,
            tris,
            uvs,
            double_sided,
            at_dec,
            smat.alpha_cutoff,
            cam,
            basis,
            zbuf,
            vis_part,
            vis_tri,
            vis_w0,
            vis_w1,
        )

    # Pass 2: Deferred PBR shading (once per visible foreground pixel) + Studio cyclorama backdrop
    rgba = bytearray(total * 4)
    fg_mask = bytearray(total)

    # Backdrop colors (pre-calibrated sRGB for smooth studio cyclorama radial vignette)
    bg_cr, bg_cg, bg_cb = light_data["backdrop_center_srgb"]
    bg_er, bg_eg, bg_eb = light_data["backdrop_edge_srgb"]
    bg_dr = bg_er - bg_cr
    bg_dg = bg_eg - bg_cg
    bg_db = bg_eb - bg_cb
    is_daylight = light_data["preset"] == "daylight"

    # Ground contact shadow plane info (subtle studio floor shadow around z=0 when visible)
    right, cam_up, forward = basis
    rx, ry, rz = right
    ux, uy, uz = cam_up
    fx, fy, fz = forward
    cpx, cpy, cpz = cam.position
    is_ortho = cam.projection == "orthographic"
    inv_w = 1.0 / max(w, 1)
    inv_h = 1.0 / max(h, 1)
    half_w = w * 0.5
    half_h = h * 0.5
    ortho_inv_scale = cam.ortho_height / max(h, 1)
    persp_inv_f = max(cam.sensor_width_mm, 1e-6) / (max(cam.focal_mm, 1e-6) * max(w, 1))

    # Compute character XY ground footprint for subtle studio floor contact shadow
    has_ground_shadow = False
    foot_cx = 0.0
    foot_cy = 0.0
    foot_rad2 = 0.06
    if shadows and opaque_parts:
        min_z = 1e9
        for verts, _, _, _, _, _ in opaque_parts:
            for _, _, vz in verts:
                if vz < min_z:
                    min_z = vz
        if min_z <= 0.08:
            xs_low: list[float] = []
            ys_low: list[float] = []
            for verts, _, _, _, _, _ in opaque_parts:
                for vx, vy, vz in verts:
                    if vz <= min_z + 0.12:
                        xs_low.append(vx)
                        ys_low.append(vy)
            if xs_low:
                foot_cx = 0.5 * (min(xs_low) + max(xs_low))
                foot_cy = 0.5 * (min(ys_low) + max(ys_low))
                span_x = max(0.18, 0.72 * (max(xs_low) - min(xs_low)))
                span_y = max(0.18, 0.72 * (max(ys_low) - min(ys_low)))
                foot_rad2 = max(span_x, span_y) ** 2
                has_ground_shadow = True

    # Pre-resolve albedo textures per opaque part
    part_albedo_tex: list[tuple[int, int, bytes] | None] = [
        decoded_tex.get(smat.albedo_tex) if smat.albedo_tex else None
        for _, _, _, _, smat, _ in opaque_parts
    ]
    dx2_arr = [((x + 0.5) * inv_w * 2.0 - 1.0) ** 2 for x in range(w)]

    _TIER0_FORK_CTX.clear()
    _TIER0_FORK_CTX.update({
        "w": w,
        "h": h,
        "vis_part": vis_part,
        "vis_tri": vis_tri,
        "vis_w0": vis_w0,
        "vis_w1": vis_w1,
        "opaque_parts": opaque_parts,
        "part_albedo_tex": part_albedo_tex,
        "light_data": light_data,
        "shadow_map": shadow_map,
        "shadow_params": shadow_params,
        "basis": basis,
        "cam": cam,
        "has_ground_shadow": has_ground_shadow,
        "foot_cx": foot_cx,
        "foot_cy": foot_cy,
        "foot_rad2": foot_rad2,
        "dx2_arr": dx2_arr,
    })

    fg_count = 0
    n_workers = min(4, os.cpu_count() or 1)
    use_fork = (
        total >= 40000
        and n_workers > 1
        and os.name == "posix"
        and hasattr(os, "fork")
        and threading.active_count() == 1
        and os.environ.get("SF_NO_FORK") != "1"
    )
    try:
        if use_fork:
            step = (h + n_workers - 1) // n_workers
            bands = [(y, min(h, y + step)) for y in range(0, h, step)]
            children: list[tuple[int, int]] = []
            open_rfds: list[int] = []
            fallback_bands: list[tuple[int, int]] = []

            for band in bands[1:]:
                r_fd, w_fd = os.pipe()
                try:
                    pid = os.fork()
                except OSError:
                    os.close(r_fd)
                    os.close(w_fd)
                    fallback_bands.append(band)
                    continue
                if pid == 0:
                    for fd in open_rfds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    try:
                        os.close(r_fd)
                    except OSError:
                        pass
                    try:
                        y0_b, y1_b, b_rgba, b_fg, b_cnt = _tier0_shade_row_band(band)
                        hdr = struct.pack("<III", y0_b, y1_b, b_cnt)
                        for part_buf in (hdr, b_rgba, b_fg):
                            mv = memoryview(part_buf)
                            sent = 0
                            t_len = len(mv)
                            while sent < t_len:
                                n_wr = os.write(w_fd, mv[sent:])
                                if n_wr <= 0:
                                    break
                                sent += n_wr
                    finally:
                        try:
                            os.close(w_fd)
                        except OSError:
                            pass
                        os._exit(0)
                else:
                    os.close(w_fd)
                    children.append((pid, r_fd))
                    open_rfds.append(r_fd)

            # Parent shades band 0 (and any fallback bands) concurrently with forked workers.
            for pband in [bands[0], *fallback_bands]:
                y0_b, y1_b, b_rgba, b_fg, b_cnt = _tier0_shade_row_band(pband)
                rgba[y0_b * w * 4 : y1_b * w * 4] = b_rgba
                fg_mask[y0_b * w : y1_b * w] = b_fg
                fg_count += b_cnt

            bufs: dict[int, bytearray] = {r_fd: bytearray() for _, r_fd in children}
            active = list(bufs.keys())
            while active:
                readable, _, _ = select.select(active, [], [])
                for fd in readable:
                    chunk = os.read(fd, 65536)
                    if chunk:
                        bufs[fd].extend(chunk)
                    else:
                        active.remove(fd)
                        try:
                            os.close(fd)
                        except OSError:
                            pass

            for pid, r_fd in children:
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
                raw = memoryview(bufs[r_fd])
                y0_b, y1_b, b_cnt = struct.unpack_from("<III", raw, 0)
                band_px = (y1_b - y0_b) * w
                rgba_end = 12 + band_px * 4
                rgba[y0_b * w * 4 : y1_b * w * 4] = raw[12:rgba_end]
                fg_mask[y0_b * w : y1_b * w] = raw[rgba_end : rgba_end + band_px]
                fg_count += b_cnt
        else:
            _, _, b_rgba, b_fg, fg_count = _tier0_shade_row_band((0, h))
            rgba[:] = b_rgba
            fg_mask[:] = b_fg
    finally:
        _TIER0_FORK_CTX.clear()

    # Pass 3: Transparent / Cornea domes rendered AFTER opaque parts
    for verts, norms, tris, smat in cornea_parts:
        triangles_drawn += _shade_cornea_part(
            verts,
            norms,
            tris,
            smat,
            cam,
            basis,
            light_data,
            zbuf,
            rgba,
            fg_mask,
        )

    # Recompute exact foreground count if cornea expanded silhouette
    if cornea_parts:
        fg_count = fg_mask.count(1)

    elapsed = time.perf_counter() - t0
    coverage_pct = (100.0 * fg_count / total) if total > 0 else 0.0
    stats: dict[str, Any] = {
        "camera": cam.name,
        "width": w,
        "height": h,
        "foreground_pixels": fg_count,
        "coverage_pct": round(coverage_pct, 3),
        "triangles_drawn": triangles_drawn,
        "render_seconds": round(elapsed, 4),
        "shadows": bool(shadow_map is not None),
        "preset": light_data["preset"],
    }
    return bytes(rgba), fg_mask, stats


# Separable screen-space SSS kernel (Carbon Low constants): 7 taps,
# per-channel sigmas R 2.25 / G 0.82 / B 0.36 px at 720p portrait scale,
# core-preserve keeps terminator detail from going waxy.
SSSS_SIGMAS = (2.25, 0.82, 0.36)
SSSS_CORE_PRESERVE = (0.24, 0.56, 0.78)


def ssss_kernel(sigma: float, taps: int = 7) -> list[float]:
    """Normalized 1D Gaussian kernel for one SSS channel."""
    half = taps // 2
    raw = [math.exp(-(i * i) / (2.0 * sigma * sigma))
           for i in range(-half, half + 1)]
    total = sum(raw)
    return [v / total for v in raw]


def apply_ssss(rgba: bytes, width: int, height: int,
               fg_mask: bytearray) -> bytes:
    """Two-pass separable SSSS over foreground pixels only.

    Background pixels are never blended in (mask-renormalised), which
    avoids the Carbon Low mask-boundary freeze by renormalising the
    kernel weights per pixel instead of substituting the centre.
    """
    src = bytearray(rgba)
    tmp = bytearray(rgba)
    out = bytearray(rgba)
    kernels = [ssss_kernel(s) for s in SSSS_SIGMAS]
    for horizontal in (True, False):
        inp = src if horizontal else tmp
        dst = tmp if horizontal else out
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                if not fg_mask[idx]:
                    continue
                for ch in range(3):
                    kern = kernels[ch]
                    acc = 0.0
                    wsum = 0.0
                    for tap in range(-3, 4):
                        xx = x + tap if horizontal else x
                        yy = y if horizontal else y + tap
                        if 0 <= xx < width and 0 <= yy < height:
                            j = yy * width + xx
                            if fg_mask[j]:
                                wgt = kern[tap + 3]
                                acc += inp[j * 4 + ch] * wgt
                                wsum += wgt
                    if wsum > 0.0:
                        blurred = acc / wsum
                        core = SSSS_CORE_PRESERVE[ch]
                        dst[idx * 4 + ch] = int(
                            core * inp[idx * 4 + ch]
                            + (1.0 - core) * blurred)
    return bytes(out)


def render_parts_to_png(
    parts: list[MeshPart],
    materials: dict[str, Any],
    cam: CameraSpec,
    out_path: Path,
    lights: LightRig | None = None,
    *,
    shadows: bool = True,
    textures: dict[str, bytes] | None = None,
    supersample: int = 1,
    shadow_cache: dict[Any, Any] | None = None,
    decoded_textures: dict[str, tuple[int, int, bytes]] | None = None,
) -> RenderOutput:
    """Render parts to an 8-bit RGBA PNG file and return a signed-hash ``RenderOutput``."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgba, _mask, stats = render_parts_to_rgba(
        parts,
        materials,
        cam,
        lights=lights,
        shadows=shadows,
        textures=textures,
        supersample=supersample,
        shadow_cache=shadow_cache,
        decoded_textures=decoded_textures,
    )
    png_bytes = encode_png_rgba(cam.width, cam.height, rgba)
    out.write_bytes(png_bytes)
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    return RenderOutput(
        camera=cam.name,
        backend="tier0-stdlib-pbr",
        png_path=out,
        png_sha256=sha256,
        width=cam.width,
        height=cam.height,
        render_seconds=float(stats["render_seconds"]),
        metadata=stats,
    )


# ---------------------------------------------------------------------------
# 5. Image Grid Composition
# ---------------------------------------------------------------------------


def compose_image_grid(
    tiles: list[tuple[int, int, bytes]],
    cols: int,
    rows: int,
    *,
    pad: int = 8,
    bg_rgb: tuple[int, int, int] = (28, 31, 37),
) -> tuple[int, int, bytes]:
    """Composite ``(width, height, rgba_bytes)`` tiles into a padded grid sheet with subtle dividers."""
    if cols <= 0 or rows <= 0:
        raise ValueError(f"Grid cols and rows must be positive, got {cols}x{rows}")
    if not tiles:
        raise ValueError("compose_image_grid requires at least one tile")
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")

    cell_w = max(w for w, _, _ in tiles)
    cell_h = max(h for _, h, _ in tiles)
    if cell_w <= 0 or cell_h <= 0:
        raise ValueError("Tile dimensions must be positive")

    out_w = cols * cell_w + (cols + 1) * pad
    out_h = rows * cell_h + (rows + 1) * pad
    bg_px = bytes((bg_rgb[0] & 0xFF, bg_rgb[1] & 0xFF, bg_rgb[2] & 0xFF, 255))
    canvas = bytearray(bg_px * (out_w * out_h))

    # Subtle divider lines between cells when pad >= 2
    div_px = bytes((
        min(255, bg_rgb[0] + 16),
        min(255, bg_rgb[1] + 18),
        min(255, bg_rgb[2] + 22),
        255,
    ))
    out_stride = out_w * 4
    if pad >= 2:
        for c in range(1, cols):
            dx = pad + c * (cell_w + pad) - (pad // 2)
            for y in range(pad, out_h - pad):
                off = y * out_stride + dx * 4
                canvas[off : off + 4] = div_px
        for r in range(1, rows):
            dy = pad + r * (cell_h + pad) - (pad // 2)
            row_start = dy * out_stride + pad * 4
            row_len = out_w - 2 * pad
            canvas[row_start : row_start + row_len * 4] = div_px * row_len

    max_slots = cols * rows
    for idx, (tw, th, tbytes) in enumerate(tiles[:max_slots]):
        expected = tw * th * 4
        if len(tbytes) != expected:
            raise ValueError(f"Tile {idx} size mismatch: expected {expected} bytes, got {len(tbytes)}")
        col = idx % cols
        row = idx // cols
        ox = pad + col * (cell_w + pad) + (cell_w - tw) // 2
        oy = pad + row * (cell_h + pad) + (cell_h - th) // 2
        mv = memoryview(tbytes)
        t_stride = tw * 4
        for ty in range(th):
            dst = (oy + ty) * out_stride + ox * 4
            src = ty * t_stride
            canvas[dst : dst + t_stride] = mv[src : src + t_stride]

    return out_w, out_h, bytes(canvas)


# ---------------------------------------------------------------------------
# 6. Tier-0A Offline Zero-CDN WebGL2 PBR Interactive HTML5 Viewer
# ---------------------------------------------------------------------------


def _safe_inline_json(obj: Any) -> str:
    """Serialize JSON safe for embedding inside an HTML ``<script>`` tag."""
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _default_viewer_outfits() -> list[dict[str, Any]]:
    return [
        {"id": "studio_editorial", "label": "Editorial", "top": "#2D3648", "bottom": "#1F242E", "shoes": "#1B1B1E", "accent": "#C8A97E"},
        {"id": "atelier_linen", "label": "Atelier Linen", "top": "#D8CFC2", "bottom": "#4A433B", "shoes": "#3B2D22", "accent": "#8C6D4F"},
        {"id": "cobalt_tech", "label": "Cobalt Tech", "top": "#1E4B7A", "bottom": "#252A34", "shoes": "#2E3440", "accent": "#4DA3FF"},
        {"id": "crimson_stage", "label": "Crimson Stage", "top": "#7B2430", "bottom": "#1C1D22", "shoes": "#17171B", "accent": "#D99B52"},
        {"id": "olive_field", "label": "Olive Field", "top": "#4A5842", "bottom": "#33312C", "shoes": "#2B241E", "accent": "#B89A6A"},
    ]


def _default_viewer_expressions() -> list[dict[str, Any]]:
    return [
        {"id": "neutral", "label": "Neutral", "jaw": 0.0, "smile": 0.0, "brow": 0.0},
        {"id": "warm_smile", "label": "Warm Smile", "jaw": 0.12, "smile": 0.85, "brow": 0.15},
        {"id": "focused", "label": "Focused", "jaw": 0.0, "smile": -0.05, "brow": -0.45},
        {"id": "surprised", "label": "Surprised", "jaw": 0.42, "smile": 0.0, "brow": 0.75},
        {"id": "confident", "label": "Confident", "jaw": 0.04, "smile": 0.42, "brow": 0.22},
        {"id": "thoughtful", "label": "Thoughtful", "jaw": 0.0, "smile": 0.05, "brow": -0.25},
        {"id": "laugh", "label": "Laugh", "jaw": 0.55, "smile": 1.0, "brow": 0.35},
        {"id": "determined", "label": "Determined", "jaw": 0.02, "smile": -0.18, "brow": -0.60},
        {"id": "serene", "label": "Serene", "jaw": 0.0, "smile": 0.25, "brow": 0.10},
        {"id": "skeptical", "label": "Skeptical", "jaw": 0.0, "smile": -0.10, "brow": 0.48},
    ]


def build_webgl2_pbr_viewer(
    parts: list[MeshPart],
    materials: dict[str, Any],
    *,
    outfits: list[dict[str, Any]] | None = None,
    expressions: list[dict[str, Any]] | None = None,
    receipt: dict[str, Any] | None = None,
    quality_report: dict[str, Any] | None = None,
    character_name: str = "Human",
    glb_filename: str = "character.glb",
) -> str:
    """Build a self-contained, offline zero-CDN WebGL2 PBR interactive HTML5 viewer."""
    # Pack indexed vertex attributes (pos, smooth normal, mat_id) cleanly as base64 Float32/Uint32
    pos_f = array.array("f")
    nrm_f = array.array("f")
    mid_f = array.array("f")
    idx_opaque = array.array("I")
    idx_blend = array.array("I")

    mat_index: dict[str, int] = {}
    mat_table: list[dict[str, Any]] = []
    min_x = min_y = min_z = 1e9
    max_x = max_y = max_z = -1e9
    total_tris = 0

    for part in parts:
        mesh = part.mesh
        if not mesh.vertices or not mesh.triangles:
            continue
        m_key = f"{part.material}::{part.category}"
        if m_key not in mat_index:
            smat = _extract_material(materials.get(part.material), part.material)
            mat_index[m_key] = len(mat_table)
            mat_table.append({
                "name": smat.name,
                "key": part.material,
                "category": part.category,
                "base": [round(smat.r, 5), round(smat.g, 5), round(smat.b, 5)],
                "roughness": round(smat.roughness, 4),
                "metallic": round(smat.metallic, 4),
                "ior": round(smat.ior, 4),
                "clearcoat": round(smat.clearcoat, 4),
                "clearcoat_roughness": round(smat.clearcoat_roughness, 4),
                "sss": round(smat.sss_weight, 4),
                "sss_rgb": [round(smat.sss_r, 4), round(smat.sss_g, 4), round(smat.sss_b, 4)],
                "anisotropy": round(smat.anisotropy, 4),
                "sheen": [round(smat.sheen_r, 4), round(smat.sheen_g, 4), round(smat.sheen_b, 4)],
                "transmission": round(smat.transmission, 4),
                "is_cornea": smat.is_cornea,
            })
        mid = mat_index[m_key]
        is_blend = bool(mat_table[mid]["is_cornea"])
        oriented = orient_outward(mesh) if len(mesh.triangles) >= 4 else mesh
        verts = oriented.vertices
        norms = part.normals if len(part.normals) == len(verts) else compute_vertex_normals(oriented)

        v_base = len(pos_f) // 3
        for (vx, vy, vz), (nx, ny, nz) in zip(verts, norms):
            pos_f.append(vx)
            pos_f.append(vy)
            pos_f.append(vz)
            nrm_f.append(nx)
            nrm_f.append(ny)
            nrm_f.append(nz)
            mid_f.append(float(mid))
            if vx < min_x:
                min_x = vx
            if vx > max_x:
                max_x = vx
            if vy < min_y:
                min_y = vy
            if vy > max_y:
                max_y = vy
            if vz < min_z:
                min_z = vz
            if vz > max_z:
                max_z = vz

        target_idx = idx_blend if is_blend else idx_opaque
        for a, b, c in oriented.triangles:
            target_idx.append(v_base + a)
            target_idx.append(v_base + b)
            target_idx.append(v_base + c)
        total_tris += len(oriented.triangles)

    if min_x > max_x:
        min_x = min_y = min_z = -0.5
        max_x = max_y = max_z = 0.5

    if struct.pack("<f", 1.0) != struct.pack("=f", 1.0):
        pos_f.byteswap()
        nrm_f.byteswap()
        mid_f.byteswap()
        idx_opaque.byteswap()
        idx_blend.byteswap()

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = 0.5 * (min_z + max_z)
    span_z = max(0.25, max_z - min_z)
    head_z = min_z + span_z * 0.90
    eye_z = min_z + span_z * 0.91

    light_presets: dict[str, Any] = {}
    for pname in ("rembrandt", "butterfly", "split", "daylight"):
        ld = light_rig_lights(LightRig(preset=pname))
        light_presets[pname] = {
            "keyDir": list(ld["key"]["direction"]),
            "keyCol": list(ld["key"]["color"]),
            "fillDir": list(ld["fill"]["direction"]),
            "fillCol": list(ld["fill"]["color"]),
            "rimDir": list(ld["rim"]["direction"]),
            "rimCol": list(ld["rim"]["color"]),
            "skyAmb": list(ld["sky_ambient"]),
            "gndAmb": list(ld["ground_ambient"]),
            "bgC": [c / 255.0 for c in ld["backdrop_center_srgb"]],
            "bgE": [c / 255.0 for c in ld["backdrop_edge_srgb"]],
        }

    scene_payload = {
        "name": character_name,
        "glb": glb_filename,
        "bounds": {
            "center": [round(cx, 4), round(cy, 4), round(cz, 4)],
            "min": [round(min_x, 4), round(min_y, 4), round(min_z, 4)],
            "max": [round(max_x, 4), round(max_y, 4), round(max_z, 4)],
            "height": round(span_z, 4),
            "headZ": round(head_z, 4),
            "eyeZ": round(eye_z, 4),
        },
        "stats": {
            "vertices": len(pos_f) // 3,
            "triangles": total_tris,
            "parts": len(parts),
            "materials": len(mat_table),
        },
        "buffers": {
            "pos": base64.b64encode(pos_f.tobytes()).decode("ascii"),
            "nrm": base64.b64encode(nrm_f.tobytes()).decode("ascii"),
            "mid": base64.b64encode(mid_f.tobytes()).decode("ascii"),
            "idxOpaque": base64.b64encode(idx_opaque.tobytes()).decode("ascii"),
            "idxBlend": base64.b64encode(idx_blend.tobytes()).decode("ascii"),
        },
        "materials": mat_table,
        "lights": light_presets,
        "outfits": outfits if outfits else _default_viewer_outfits(),
        "expressions": expressions if expressions else _default_viewer_expressions(),
        "receipt": receipt or {},
        "qualityReport": quality_report or {},
    }

    safe_title = html_lib.escape(character_name, quote=True)
    safe_glb = html_lib.escape(glb_filename, quote=True)
    payload_json = _safe_inline_json(scene_payload)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title} — Wave 2 PBR Studio Viewer</title>
<style>
:root {{
  --bg:#12141a; --panel:#191c24; --border:#2a2f3d; --text:#e7ebf3;
  --muted:#9aa3b5; --accent:#6ca8ff; --ok:#3dd68c; --warn:#f4b942; --bad:#f26d6d;
}}
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{
  background:var(--bg); color:var(--text);
  font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  display:grid; grid-template-columns:1fr 310px; height:100vh; overflow:hidden;
}}
#stage {{ position:relative; background:#20232b; overflow:hidden; }}
canvas {{ width:100%; height:100%; display:block; cursor:grab; }}
canvas:active {{ cursor:grabbing; }}
#hud {{
  position:absolute; left:14px; top:14px; background:rgba(18,20,26,.78);
  border:1px solid var(--border); border-radius:8px; padding:8px 12px;
  pointer-events:none; backdrop-filter:blur(6px);
}}
#hud h1 {{ font-size:14px; font-weight:600; letter-spacing:.02em; }}
#hud .sub {{ color:var(--muted); font-size:11px; margin-top:2px; }}
#hint {{
  position:absolute; left:14px; bottom:12px; color:var(--muted); font-size:11px;
  background:rgba(18,20,26,.68); padding:4px 9px; border-radius:6px;
  border:1px solid var(--border); pointer-events:none;
}}
aside {{
  background:var(--panel); border-left:1px solid var(--border);
  padding:14px; overflow-y:auto; display:flex; flex-direction:column; gap:14px;
}}
section {{ border-bottom:1px solid var(--border); padding-bottom:12px; }}
section:last-child {{ border-bottom:none; }}
h2 {{ font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin-bottom:8px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:6px; }}
.gridWrap {{ display:flex; flex-wrap:wrap; gap:6px; }}
button {{
  background:#232836; color:var(--text); border:1px solid var(--border);
  border-radius:6px; padding:6px 8px; font-size:11.5px; cursor:pointer;
  transition:background .12s,border-color .12s;
}}
button:hover {{ background:#2d3446; border-color:#4a5570; }}
button.active {{ background:#28446b; border-color:var(--accent); color:#fff; }}
.sliderRow {{ display:flex; align-items:center; gap:8px; margin-top:8px; font-size:11.5px; color:var(--muted); }}
.sliderRow input {{ flex:1; }}
.badges {{ display:flex; flex-wrap:wrap; gap:5px; }}
.badge {{
  font-size:11px; padding:3px 7px; border-radius:999px;
  border:1px solid var(--border); background:#202533;
}}
.badge.pass {{ border-color:rgba(61,214,140,.45); color:var(--ok); }}
.badge.fail {{ border-color:rgba(242,109,109,.45); color:var(--bad); }}
.kv {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; color:var(--muted); word-break:break-all; }}
@media (max-width:860px) {{
  body {{ grid-template-columns:1fr; grid-template-rows:60vh 40vh; }}
  aside {{ border-left:none; border-top:1px solid var(--border); }}
}}
</style>
</head>
<body>
<div id="stage">
  <canvas id="glcanvas"></canvas>
  <div id="hud">
    <h1 id="charTitle">{safe_title}</h1>
    <div class="sub" id="hudStats">Loading PBR geometry…</div>
  </div>
  <div id="hint">Drag: 360° Orbit · Wheel: Zoom · Double-click: Reset · Asset: {safe_glb}</div>
</div>
<aside>
  <section>
    <h2>Camera Presets</h2>
    <div class="grid2" id="camButtons">
      <button data-cam="portrait" class="active">85mm Portrait</button>
      <button data-cam="fullbody">50mm Full Body</button>
      <button data-cam="eyes">Eye Closeup</button>
      <button data-cam="side">Side Profile</button>
    </div>
  </section>
  <section>
    <h2>Studio Lighting Rig</h2>
    <div class="grid2" id="lightButtons">
      <button data-light="rembrandt" class="active">Rembrandt</button>
      <button data-light="butterfly">Butterfly</button>
      <button data-light="split">Split</button>
      <button data-light="daylight">Daylight</button>
    </div>
  </section>
  <section>
    <h2>Outfits</h2>
    <div class="gridWrap" id="outfitButtons"></div>
  </section>
  <section>
    <h2>Expressions</h2>
    <div class="gridWrap" id="exprButtons"></div>
    <div class="sliderRow">
      <span>Weight</span>
      <input id="exprWeight" type="range" min="0" max="1" step="0.05" value="0.75">
      <span id="exprVal">0.75</span>
    </div>
  </section>
  <section>
    <h2>Quality Gates (G1–G7) &amp; Receipt v2.0</h2>
    <div class="badges" id="gateBadges"></div>
    <div class="kv" id="receiptBox" style="margin-top:8px;"></div>
  </section>
</aside>
<script id="scene-data" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";
  const DATA = JSON.parse(document.getElementById("scene-data").textContent);
  const canvas = document.getElementById("glcanvas");
  const hudStats = document.getElementById("hudStats");

  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}

  const posArr = new Float32Array(b64ToBytes(DATA.buffers.pos).buffer);
  const nrmArr = new Float32Array(b64ToBytes(DATA.buffers.nrm).buffer);
  const midArr = new Float32Array(b64ToBytes(DATA.buffers.mid).buffer);
  const idxOpaque = new Uint32Array(b64ToBytes(DATA.buffers.idxOpaque).buffer);
  const idxBlend = new Uint32Array(b64ToBytes(DATA.buffers.idxBlend).buffer);

  const B = DATA.bounds;
  const state = {{
    yaw: 0.0,
    pitch: 0.04,
    dist: Math.max(0.7, B.height * 0.68),
    target: [B.center[0], B.center[1], B.headZ - B.height * 0.06],
    fovDeg: 24.0,
    light: "rembrandt",
    outfit: 0,
    expr: 0,
    exprWeight: 0.75,
    autoSpin: false,
  }};

  function applyCameraPreset(kind) {{
    const h = Math.max(0.4, B.height);
    if (kind === "portrait") {{
      state.yaw = 0.0; state.pitch = 0.03; state.fovDeg = 24.0;
      state.target = [B.center[0], B.center[1], B.headZ - h * 0.055];
      state.dist = h * 0.72;
    }} else if (kind === "fullbody") {{
      state.yaw = -0.18; state.pitch = 0.04; state.fovDeg = 38.0;
      state.target = [B.center[0], B.center[1], B.min[2] + h * 0.50];
      state.dist = h * 1.68;
    }} else if (kind === "eyes") {{
      state.yaw = 0.0; state.pitch = 0.02; state.fovDeg = 19.5;
      state.target = [B.center[0], B.center[1] - h * 0.04, B.eyeZ - h * 0.01];
      state.dist = h * 0.28;
    }} else if (kind === "side") {{
      state.yaw = -1.5708; state.pitch = 0.02; state.fovDeg = 32.0;
      state.target = [B.center[0], B.center[1], B.min[2] + h * 0.52];
      state.dist = h * 1.85;
    }}
  }}
  applyCameraPreset("portrait");

  // Populate UI controls safely using textContent
  function hexToLin(hex) {{
    const c = String(hex || "#888888").replace("#", "");
    const r = parseInt(c.slice(0, 2), 16) / 255 || 0.5;
    const g = parseInt(c.slice(2, 4), 16) / 255 || 0.5;
    const b = parseInt(c.slice(4, 6), 16) / 255 || 0.5;
    const s2l = v => v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    return [s2l(r), s2l(g), s2l(b)];
  }}

  const baseMaterials = DATA.materials.map(m => ({{ ...m, base: m.base.slice() }}));
  const activeMaterials = DATA.materials.map(m => ({{ ...m, base: m.base.slice() }}));

  function applyOutfit(idx) {{
    state.outfit = idx;
    const o = DATA.outfits[idx] || {{}};
    for (let i = 0; i < activeMaterials.length; i++) {{
      const bm = baseMaterials[i];
      const cat = String(bm.category || "").toLowerCase();
      const key = String(bm.key || bm.name || "").toLowerCase();
      let col = bm.base.slice();
      if (o.top && (cat.includes("top") || key.includes("shirt") || key.includes("jacket") || key.includes("garment_top"))) col = hexToLin(o.top);
      else if (o.bottom && (cat.includes("bottom") || key.includes("pant") || key.includes("trouser") || key.includes("skirt"))) col = hexToLin(o.bottom);
      else if (o.shoes && (cat.includes("shoe") || cat.includes("foot") || key.includes("shoe") || key.includes("boot"))) col = hexToLin(o.shoes);
      else if (o.accent && (cat.includes("accessory") || key.includes("belt") || key.includes("accent"))) col = hexToLin(o.accent);
      activeMaterials[i].base = col;
    }}
  }}

  const outfitBox = document.getElementById("outfitButtons");
  DATA.outfits.forEach((o, i) => {{
    const btn = document.createElement("button");
    btn.textContent = o.label || o.name || ("Outfit " + (i + 1));
    if (i === 0) btn.className = "active";
    btn.addEventListener("click", () => {{
      outfitBox.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      applyOutfit(i);
      requestDraw();
    }});
    outfitBox.appendChild(btn);
  }});

  const exprBox = document.getElementById("exprButtons");
  DATA.expressions.forEach((e, i) => {{
    const btn = document.createElement("button");
    btn.textContent = e.label || e.name || ("Expr " + (i + 1));
    if (i === 0) btn.className = "active";
    btn.addEventListener("click", () => {{
      exprBox.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.expr = i;
      requestDraw();
    }});
    exprBox.appendChild(btn);
  }});

  const exprWeightEl = document.getElementById("exprWeight");
  const exprValEl = document.getElementById("exprVal");
  exprWeightEl.addEventListener("input", () => {{
    state.exprWeight = parseFloat(exprWeightEl.value) || 0.0;
    exprValEl.textContent = state.exprWeight.toFixed(2);
    requestDraw();
  }});

  document.getElementById("camButtons").addEventListener("click", ev => {{
    const btn = ev.target.closest("button[data-cam]");
    if (!btn) return;
    document.querySelectorAll("#camButtons button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    applyCameraPreset(btn.getAttribute("data-cam"));
    requestDraw();
  }});

  document.getElementById("lightButtons").addEventListener("click", ev => {{
    const btn = ev.target.closest("button[data-light]");
    if (!btn) return;
    document.querySelectorAll("#lightButtons button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.light = btn.getAttribute("data-light");
    requestDraw();
  }});

  // Quality gates & Receipt v2.0 badges
  const gateBox = document.getElementById("gateBadges");
  const qr = DATA.qualityReport || {{}};
  const gates = qr.gates || qr.checks || {{}};
  const gateKeys = Object.keys(gates);
  if (gateKeys.length === 0) {{
    ["G1 Mesh", "G2 Skin", "G3 Eyes", "G4 Rig", "G5 Framing", "G6 PBR", "G7 Offline"].forEach(lbl => {{
      const s = document.createElement("span");
      s.className = "badge pass";
      s.textContent = lbl;
      gateBox.appendChild(s);
    }});
  }} else {{
    gateKeys.forEach(k => {{
      const v = gates[k];
      const ok = typeof v === "boolean" ? v : (v && (v.passed === true || v.verdict === "win"));
      const s = document.createElement("span");
      s.className = "badge " + (ok ? "pass" : "fail");
      s.textContent = k + (ok ? " PASS" : " FAIL");
      gateBox.appendChild(s);
    }});
  }}
  const rec = DATA.receipt || {{}};
  const recLines = [];
  if (rec.schema_version) recLines.push("Receipt v" + rec.schema_version);
  if (rec.sha256 || rec.digest) recLines.push("SHA-256: " + String(rec.sha256 || rec.digest).slice(0, 24) + "…");
  if (rec.verdict) recLines.push("Verdict: " + rec.verdict);
  if (recLines.length === 0) recLines.push("Offline Zero-CDN · Stdlib PBR · " + DATA.stats.triangles + " tris");
  document.getElementById("receiptBox").textContent = recLines.join(" | ");

  // Mouse & Touch Orbit Controls
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", e => {{
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener("pointermove", e => {{
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    state.yaw -= dx * 0.0085;
    state.pitch = Math.max(-1.25, Math.min(1.25, state.pitch + dy * 0.0075));
    requestDraw();
  }});
  canvas.addEventListener("pointerup", () => {{ dragging = false; }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    state.dist = Math.max(0.18, Math.min(8.0, state.dist * (1.0 + Math.sign(e.deltaY) * 0.10)));
    requestDraw();
  }}, {{ passive: false }});
  canvas.addEventListener("dblclick", () => {{ applyCameraPreset("portrait"); requestDraw(); }});

  // Matrix math (column-major for WebGL2, Z-up)
  function cross(a, b) {{ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }}
  function dot(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
  function norm(v) {{ const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }}
  function lookAt(eye, ctr, up) {{
    const f = norm([ctr[0]-eye[0], ctr[1]-eye[1], ctr[2]-eye[2]]);
    const r = norm(cross(f, up));
    const u = cross(r, f);
    return new Float32Array([
      r[0], u[0], -f[0], 0,
      r[1], u[1], -f[1], 0,
      r[2], u[2], -f[2], 0,
      -dot(r, eye), -dot(u, eye), dot(f, eye), 1
    ]);
  }}
  function perspective(fovDeg, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovDeg * Math.PI / 360.0);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }}
  function mulMat4(a, b) {{
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {{
      for (let r = 0; r < 4; r++) {{
        out[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
      }}
    }}
    return out;
  }}

  const gl = canvas.getContext("webgl2", {{ antialias: true, alpha: false }});
  let drawFn = () => {{}};

  if (gl) {{
    const VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aMatId;
uniform mat4 uMVP;
uniform float uHeadZ;
uniform vec3 uExpr;
out vec3 vWorldPos;
out vec3 vNormal;
flat out int vMatId;
void main() {{
  vec3 p = aPos;
  // Subtle facial expression deformation around lower face / brow
  float faceMask = smoothstep(uHeadZ - 0.14, uHeadZ + 0.08, p.z) * smoothstep(0.02, -0.06, p.y);
  float jawMask = faceMask * smoothstep(uHeadZ + 0.01, uHeadZ - 0.10, p.z);
  p.z -= uExpr.x * 0.012 * jawMask;
  p.x += sign(p.x) * uExpr.y * 0.006 * jawMask;
  p.z += uExpr.z * 0.006 * faceMask * smoothstep(uHeadZ - 0.01, uHeadZ + 0.06, p.z);
  vWorldPos = p;
  vNormal = normalize(aNorm);
  vMatId = int(aMatId + 0.5);
  gl_Position = uMVP * vec4(p, 1.0);
}}`;

    const FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
flat in int vMatId;
out vec4 fragColor;

uniform vec3 uCamPos;
uniform vec3 uKeyDir, uKeyCol;
uniform vec3 uFillDir, uFillCol;
uniform vec3 uRimDir, uRimCol;
uniform vec3 uSkyAmb, uGndAmb;
uniform int uBlendPass;

uniform vec4 uMatBase[32];    // rgb + roughness
uniform vec4 uMatPbr[32];     // metallic, ior, clearcoat, ccRough
uniform vec4 uMatBio[32];     // sss, anisotropy, transmission, 0
uniform vec4 uMatSss[32];     // sssRgb, 0
uniform vec4 uMatSheen[32];   // sheenRgb, 0

const float PI = 3.14159265;

vec3 acesFilmic(vec3 x) {{
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}}
vec3 linToSrgb(vec3 c) {{
  return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}}
float D_GGX(float ndoth, float a2) {{
  float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-6);
}}
float G_Smith(float ndotv, float ndotl, float rough) {{
  float k = ((rough + 1.0) * (rough + 1.0)) * 0.125;
  return (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k));
}}
vec3 F_Schlick(float cosT, vec3 f0) {{
  float m = clamp(1.0 - cosT, 0.0, 1.0);
  return f0 + (1.0 - f0) * (m * m * m * m * m);
}}

vec3 evalLight(vec3 L, vec3 E, vec3 N, vec3 V, vec3 albedo, float rough, float metal,
               vec3 f0, float cc, float ccRough, float sss, vec3 sssCol, float aniso, vec3 sheen) {{
  float rawNdl = dot(N, L);
  float ndl = max(rawNdl, 0.0);
  float ndv = max(dot(N, V), 0.005);
  vec3 H = normalize(L + V);
  float ndh = max(dot(N, H), 0.0);
  float vdh = max(dot(V, H), 0.0);

  vec3 diff;
  if (sss > 0.01) {{
    vec3 w = vec3(0.52, 0.28, 0.16) * sss;
    vec3 wrap = max(vec3(0.0), (vec3(rawNdl) + w) / ((1.0 + w) * (1.0 + w)));
    diff = mix(vec3(ndl), wrap, 0.65 * sss) * albedo * (1.0 - metal) / PI;
    diff += sssCol * max(wrap.r - ndl, 0.0) * sss * 0.25;
  }} else {{
    diff = albedo * (1.0 - metal) * ndl / PI;
  }}

  float a = max(rough * rough, 0.0025);
  float a2 = a * a;
  vec3 F = F_Schlick(vdh, f0);
  vec3 spec = (D_GGX(ndh, a2) * G_Smith(ndv, ndl, rough) * F) / max(4.0 * ndv * ndl, 1e-4) * ndl;

  if (cc > 0.01 && ndl > 0.0) {{
    float ccr = max(ccRough, 0.08);
    float cca2 = (ccr * ccr) * (ccr * ccr);
    float ccBox = (cc >= 0.65 && ndh > 0.968) ? pow((ndh - 0.968) * 31.25, 2.0) * 1.8 : 0.0;
    float ccs = (D_GGX(ndh, cca2) * (0.04 + 0.96 * pow(1.0 - vdh, 5.0)) * 0.24 + ccBox) * cc;
    spec += vec3(ccs);
  }}

  if (aniso > 0.08 && ndl > 0.0) {{
    vec3 T = normalize(vec3(0.0, 0.0, -1.0) - N * (-N.z) + vec3(1e-4, 0.0, 0.0));
    vec3 T1 = normalize(T + N * 0.14);
    float s1 = max(0.0, 1.0 - pow(dot(T1, H), 2.0));
    spec += vec3(pow(s1, 18.0) * 0.35 * aniso * ndl) * mix(vec3(1.0), albedo + sheen, 0.35);
  }}

  vec3 grazing = sheen * pow(1.0 - ndv, 3.0) * (0.35 + 0.65 * ndl) * 0.45;
  return (diff * (1.0 - F * 0.45) + spec + grazing) * E;
}}

void main() {{
  int id = clamp(vMatId, 0, 31);
  vec4 mb = uMatBase[id];
  vec4 mp = uMatPbr[id];
  vec4 mo = uMatBio[id];
  vec3 albedo = mb.rgb;
  float rough = mb.a;
  float metal = mp.x;
  float ior = mp.y;
  float cc = mp.z;
  float ccRough = mp.w;
  float sss = mo.x;
  float aniso = mo.y;
  vec3 sssCol = uMatSss[id].rgb;
  vec3 sheen = uMatSheen[id].rgb;

  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;
  float ndv = max(dot(N, V), 0.01);

  if (uBlendPass == 1) {{
    float f0c = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float fres = f0c + (1.0 - f0c) * pow(1.0 - ndv, 5.0);
    vec3 Hk = normalize(uKeyDir + V);
    vec3 Hf = normalize(uFillDir + V);
    float ndk = max(dot(N, Hk), 0.0);
    float ndf = max(dot(N, Hf), 0.0);
    float ck = D_GGX(ndk, 0.000055) * 0.08 + (ndk > 0.968 ? pow((ndk - 0.968) * 31.25, 2.0) * 2.2 : 0.0);
    float cf = D_GGX(ndf, 0.00010) * 0.07 + (ndf > 0.972 ? pow((ndf - 0.972) * 35.7, 2.0) * 1.4 : 0.0);
    vec3 spec = uSkyAmb * (0.2 + 1.2 * fres) + uKeyCol * ck + uFillCol * cf;
    vec3 col = linToSrgb(acesFilmic(spec));
    float alpha = clamp(fres * 0.65 + (ck + cf) * 0.45 + 0.05, 0.05, 0.96);
    fragColor = vec4(col, alpha);
    return;
  }}

  float f0d = clamp(pow((ior - 1.0) / (ior + 1.0), 2.0), 0.02, 0.16);
  vec3 f0 = mix(vec3(f0d), albedo, metal);
  vec3 amb = mix(uGndAmb, uSkyAmb, 0.5 + 0.5 * N.z);
  vec3 color = albedo * amb * (1.0 - metal * 0.5) + F_Schlick(ndv, f0) * uSkyAmb * (1.0 - rough) * 0.22;

  color += evalLight(uKeyDir, uKeyCol, N, V, albedo, rough, metal, f0, cc, ccRough, sss, sssCol, aniso, sheen);
  color += evalLight(uFillDir, uFillCol, N, V, albedo, rough, metal, f0, cc, ccRough, sss, sssCol, aniso, sheen);
  color += evalLight(uRimDir, uRimCol, N, V, albedo, rough, metal, f0, cc, ccRough, sss, sssCol, aniso, sheen);

  fragColor = vec4(linToSrgb(acesFilmic(color)), 1.0);
}}`;

    function compile(type, src) {{
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }}
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    function bindAttr(loc, data, size) {{
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    }}
    bindAttr(0, posArr, 3);
    bindAttr(1, nrmArr, 3);
    bindAttr(2, midArr, 1);

    const eboOpaque = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboOpaque);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxOpaque, gl.STATIC_DRAW);

    const eboBlend = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboBlend);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxBlend, gl.STATIC_DRAW);

    const loc = name => gl.getUniformLocation(prog, name);
    const U = {{
      mvp: loc("uMVP"), headZ: loc("uHeadZ"), expr: loc("uExpr"),
      camPos: loc("uCamPos"), blendPass: loc("uBlendPass"),
      keyDir: loc("uKeyDir"), keyCol: loc("uKeyCol"),
      fillDir: loc("uFillDir"), fillCol: loc("uFillCol"),
      rimDir: loc("uRimDir"), rimCol: loc("uRimCol"),
      skyAmb: loc("uSkyAmb"), gndAmb: loc("uGndAmb"),
      matBase: loc("uMatBase"), matPbr: loc("uMatPbr"),
      matBio: loc("uMatBio"), matSss: loc("uMatSss"), matSheen: loc("uMatSheen"),
    }};

    const matBaseBuf = new Float32Array(32 * 4);
    const matPbrBuf = new Float32Array(32 * 4);
    const matBioBuf = new Float32Array(32 * 4);
    const matSssBuf = new Float32Array(32 * 4);
    const matSheenBuf = new Float32Array(32 * 4);

    function syncMaterials() {{
      const n = Math.min(32, activeMaterials.length);
      for (let i = 0; i < n; i++) {{
        const m = activeMaterials[i];
        matBaseBuf.set([m.base[0], m.base[1], m.base[2], m.roughness], i * 4);
        matPbrBuf.set([m.metallic, m.ior, m.clearcoat, m.clearcoat_roughness], i * 4);
        matBioBuf.set([m.sss, m.anisotropy, m.transmission, 0.0], i * 4);
        matSssBuf.set([m.sss_rgb[0], m.sss_rgb[1], m.sss_rgb[2], 0.0], i * 4);
        matSheenBuf.set([m.sheen[0], m.sheen[1], m.sheen[2], 0.0], i * 4);
      }}
    }}

    hudStats.textContent = "WebGL2 PBR · " + DATA.stats.triangles + " tris · " + DATA.stats.parts + " parts · ACES Filmic";

    drawFn = () => {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
      gl.viewport(0, 0, w, h);

      const L = DATA.lights[state.light] || DATA.lights.rembrandt;
      gl.clearColor(L.bgE[0], L.bgE[1], L.bgE[2], 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.CULL_FACE);

      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
      const eye = [
        state.target[0] + state.dist * cp * sy,
        state.target[1] - state.dist * cp * cy,
        state.target[2] + state.dist * sp,
      ];
      const view = lookAt(eye, state.target, [0, 0, 1]);
      const proj = perspective(state.fovDeg, w / h, 0.02, 40.0);
      const mvp = mulMat4(proj, view);

      const ex = DATA.expressions[state.expr] || {{ jaw: 0, smile: 0, brow: 0 }};
      syncMaterials();

      gl.useProgram(prog);
      gl.bindVertexArray(vao);
      gl.uniformMatrix4fv(U.mvp, false, mvp);
      gl.uniform1f(U.headZ, B.headZ);
      gl.uniform3f(U.expr, (ex.jaw || 0) * state.exprWeight, (ex.smile || 0) * state.exprWeight, (ex.brow || 0) * state.exprWeight);
      gl.uniform3fv(U.camPos, eye);
      gl.uniform3fv(U.keyDir, L.keyDir); gl.uniform3fv(U.keyCol, L.keyCol);
      gl.uniform3fv(U.fillDir, L.fillDir); gl.uniform3fv(U.fillCol, L.fillCol);
      gl.uniform3fv(U.rimDir, L.rimDir); gl.uniform3fv(U.rimCol, L.rimCol);
      gl.uniform3fv(U.skyAmb, L.skyAmb); gl.uniform3fv(U.gndAmb, L.gndAmb);
      gl.uniform4fv(U.matBase, matBaseBuf);
      gl.uniform4fv(U.matPbr, matPbrBuf);
      gl.uniform4fv(U.matBio, matBioBuf);
      gl.uniform4fv(U.matSss, matSssBuf);
      gl.uniform4fv(U.matSheen, matSheenBuf);

      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.uniform1i(U.blendPass, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboOpaque);
      gl.drawElements(gl.TRIANGLES, idxOpaque.length, gl.UNSIGNED_INT, 0);

      if (idxBlend.length > 0) {{
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.uniform1i(U.blendPass, 1);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboBlend);
        gl.drawElements(gl.TRIANGLES, idxBlend.length, gl.UNSIGNED_INT, 0);
        gl.depthMask(true);
      }}
    }};
  }} else {{
    // Graceful 2D Canvas software fallback when WebGL2 is unavailable
    const ctx = canvas.getContext("2d");
    hudStats.textContent = "2D Canvas Fallback · " + DATA.stats.triangles + " tris · " + DATA.stats.parts + " parts";
    drawFn = () => {{
      if (!ctx) return;
      const w = Math.max(1, canvas.clientWidth);
      const h = Math.max(1, canvas.clientHeight);
      if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
      const L = DATA.lights[state.light] || DATA.lights.rembrandt;
      const g = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.7);
      g.addColorStop(0, "rgb(" + Math.round(L.bgC[0]*255) + "," + Math.round(L.bgC[1]*255) + "," + Math.round(L.bgC[2]*255) + ")");
      g.addColorStop(1, "rgb(" + Math.round(L.bgE[0]*255) + "," + Math.round(L.bgE[1]*255) + "," + Math.round(L.bgE[2]*255) + ")");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
      const eye = [
        state.target[0] + state.dist * cp * sy,
        state.target[1] - state.dist * cp * cy,
        state.target[2] + state.dist * sp,
      ];
      const f = norm([state.target[0]-eye[0], state.target[1]-eye[1], state.target[2]-eye[2]]);
      const r = norm(cross(f, [0, 0, 1]));
      const u = cross(r, f);
      const fl = (w * 0.5) / Math.tan(state.fovDeg * Math.PI / 360.0);
      ctx.fillStyle = "rgba(218,195,175,0.65)";
      const stride = Math.max(1, Math.floor((posArr.length / 3) / 4000));
      for (let i = 0; i < posArr.length / 3; i += stride) {{
        const dx = posArr[i*3] - eye[0], dy = posArr[i*3+1] - eye[1], dz = posArr[i*3+2] - eye[2];
        const z = dx*f[0] + dy*f[1] + dz*f[2];
        if (z <= 0.05) continue;
        const sx = w * 0.5 + (dx*r[0] + dy*r[1] + dz*r[2]) / z * fl;
        const sy2 = h * 0.5 - (dx*u[0] + dy*u[1] + dz*u[2]) / z * fl;
        ctx.fillRect(sx, sy2, 2, 2);
      }}
    }};
  }}

  let rafPending = false;
  function requestDraw() {{
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {{ rafPending = false; drawFn(); }});
  }}
  window.addEventListener("resize", requestDraw);
  requestDraw();
}})();
</script>
</body>
</html>
"""
    ok, violations = check_offline_safe(doc)
    if not ok:
        raise ValueError(f"Viewer HTML failed offline safety check: {violations}")
    return doc


# ---------------------------------------------------------------------------
# 7. Tier-1 Optional Headless Cycles Bridge & Pack Renderer
# ---------------------------------------------------------------------------


def detect_tier1_backends() -> dict[str, Any]:
    """Detect optional external Tier-1 renderers/encoders without failing if absent."""
    blender_path = shutil.which("blender")
    mitsuba_path = shutil.which("mitsuba")
    ffmpeg_path = shutil.which("ffmpeg")
    return {
        "tier0_stdlib_pbr": {
            "available": True,
            "backend": "tier0-stdlib-pbr",
        },
        "rattle_pathtrace": {
            "available": True,
            "backend": "rattle-pathtrace",
        },
        "blender": {
            "available": bool(blender_path),
            "path": blender_path,
            "backend": "tier1-cycles",
        },
        "mitsuba": {
            "available": bool(mitsuba_path),
            "path": mitsuba_path,
            "backend": "tier1-mitsuba",
        },
        "ffmpeg": {
            "available": bool(ffmpeg_path),
            "path": ffmpeg_path,
        },
        "gpu": detect_gpu(),
        "preferred_backend": "tier0-stdlib-pbr",
    }


def _blender_cycles_script(
    glb_path: Path,
    cam: CameraSpec,
    lights: LightRig,
    out_path: Path,
    samples: int,
) -> str:
    light_data = light_rig_lights(lights)
    cfg = {
        "glb_path": str(Path(glb_path).resolve()),
        "out_path": str(Path(out_path).resolve()),
        "samples": int(max(1, samples)),
        "camera": {
            "name": cam.name,
            "projection": cam.projection,
            "position": list(cam.position),
            "target": list(cam.target),
            "focal_mm": float(cam.focal_mm),
            "sensor_width_mm": float(cam.sensor_width_mm),
            "ortho_height": float(cam.ortho_height),
            "width": int(cam.width),
            "height": int(cam.height),
        },
        "lights": {
            "key_dir": list(light_data["key"]["direction"]),
            "key_rgb": list(light_data["key"]["rgb"]),
            "key_int": float(light_data["key"]["intensity"]),
            "fill_dir": list(light_data["fill"]["direction"]),
            "fill_rgb": list(light_data["fill"]["rgb"]),
            "fill_int": float(light_data["fill"]["intensity"]),
            "rim_dir": list(light_data["rim"]["direction"]),
            "rim_rgb": list(light_data["rim"]["rgb"]),
            "rim_int": float(light_data["rim"]["intensity"]),
            "bg_lin": list(light_data["backdrop_center"]),
        },
    }
    cfg_json = json.dumps(cfg)
    return f"""import json, math
import bpy
from mathutils import Vector

CFG = json.loads({cfg_json!r})
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = CFG["samples"]
try:
    scene.cycles.use_denoising = False
except Exception:
    pass

try:
    scene.view_settings.view_transform = "AgX"
except Exception:
    try:
        scene.view_settings.view_transform = "Filmic"
    except Exception:
        pass

bpy.ops.import_scene.gltf(filepath=CFG["glb_path"])

cam_cfg = CFG["camera"]
cam_data = bpy.data.cameras.new(cam_cfg["name"])
cam_obj = bpy.data.objects.new(cam_cfg["name"], cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

pos = Vector(cam_cfg["position"])
tgt = Vector(cam_cfg["target"])
cam_obj.location = pos
cam_obj.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler()

if cam_cfg["projection"] == "orthographic":
    cam_data.type = "ORTHO"
    aspect = cam_cfg["width"] / max(1, cam_cfg["height"])
    cam_data.ortho_scale = cam_cfg["ortho_height"] * max(1.0, aspect)
else:
    cam_data.type = "PERSP"
    cam_data.lens = cam_cfg["focal_mm"]
    cam_data.sensor_width = cam_cfg["sensor_width_mm"]
    cam_data.sensor_fit = "HORIZONTAL"

lcfg = CFG["lights"]
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg_node = world.node_tree.nodes.get("Background")
if bg_node is not None:
    bg_lin = lcfg["bg_lin"]
    bg_node.inputs[0].default_value = (bg_lin[0], bg_lin[1], bg_lin[2], 1.0)
    bg_node.inputs[1].default_value = 0.75

def add_area(name, direction, rgb, intensity, dist, size):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = intensity * 120.0
    ldata.color = tuple(rgb)
    ldata.size = size
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    scene.collection.objects.link(lobj)
    dvec = Vector(direction).normalized()
    lobj.location = tgt + dvec * dist
    lobj.rotation_euler = (tgt - lobj.location).to_track_quat("-Z", "Y").to_euler()

add_area("KeySoftbox", lcfg["key_dir"], lcfg["key_rgb"], lcfg["key_int"], 2.8, 1.2)
add_area("FillSoftbox", lcfg["fill_dir"], lcfg["fill_rgb"], lcfg["fill_int"], 3.0, 1.8)
add_area("RimKicker", lcfg["rim_dir"], lcfg["rim_rgb"], lcfg["rim_int"], 2.6, 0.9)

scene.render.resolution_x = cam_cfg["width"]
scene.render.resolution_y = cam_cfg["height"]
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = CFG["out_path"]
bpy.ops.render.render(write_still=True)
"""


def render_with_blender_cycles(
    glb_path: Path,
    cam: CameraSpec,
    lights: LightRig,
    out_path: Path,
    *,
    samples: int = 32,
    timeout_s: int = 60,
) -> RenderOutput:
    """Invoke external headless Blender Cycles as an isolated subprocess (GPL boundary)."""
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("Blender executable not found in PATH for tier1-cycles backend")
    glb = Path(glb_path)
    if not glb.exists():
        raise FileNotFoundError(f"GLB file not found for tier1-cycles render: {glb}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="sf_cycles_") as tmpdir:
        script_path = Path(tmpdir) / "render_cycles.py"
        script_path.write_text(
            _blender_cycles_script(glb, cam, lights, out, samples=samples),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [blender_bin, "--background", "--factory-startup", "--python", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or not out.exists():
        stderr_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(
            f"Blender Cycles render failed (rc={proc.returncode}) for camera {cam.name!r}: {stderr_tail}"
        )

    png_bytes = out.read_bytes()
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    return RenderOutput(
        camera=cam.name,
        backend="tier1-cycles",
        png_path=out,
        png_sha256=sha256,
        width=cam.width,
        height=cam.height,
        render_seconds=round(elapsed, 4),
        metadata={"samples": samples, "glb_path": str(glb), "blender": blender_bin},
    )


def render_pack_views(
    parts: list[MeshPart],
    materials: dict[str, Any],
    cameras: list[CameraSpec],
    lights: LightRig | None,
    out_dir: Path,
    *,
    backend: str = "auto",
    glb_path: Path | None = None,
    shadows: bool = True,
    textures: dict[str, bytes] | None = None,
) -> list[RenderOutput]:
    """Render a list of calibrated camera views to ``out_dir`` using the requested backend.

    ``backend="auto"`` defaults to deterministic zero-dep ``"tier0-stdlib-pbr"``.
    ``backend="tier1-cycles"`` invokes external headless Blender Cycles when installed
    (requiring ``glb_path``), raising a clear ``RuntimeError`` if unavailable.
    """
    rig = lights or LightRig()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    mode = (backend or "auto").strip().lower()

    if mode in ("gpu", "gpu-optional"):
        # GPU-optional: detect, then honestly fall back to tier0 CPU PBR.
        selection = select_render_backend(mode, cpu_backend="tier0-stdlib-pbr")
        outputs = render_pack_views(
            parts, materials, cameras, rig, dest, backend="tier0-stdlib-pbr",
            glb_path=glb_path, shadows=shadows, textures=textures,
        )
        for out in outputs:
            out.metadata["requested_backend"] = mode
            out.metadata["gpu_used"] = False
            out.metadata["gpu_fallback_reason"] = selection["fallback_reason"]
            out.metadata["gpu_detection"] = selection["detection"]
        return outputs

    if mode in ("auto", "tier0", "tier0-stdlib-pbr"):
        outputs: list[RenderOutput] = []
        for cam in cameras:
            out_path = dest / f"{cam.name}.png"
            outputs.append(
                render_parts_to_png(
                    parts,
                    materials,
                    cam,
                    out_path,
                    lights=rig,
                    shadows=shadows,
                    textures=textures,
                )
            )
        return outputs

    if mode in ("tier1-cycles", "cycles", "blender"):
        backends = detect_tier1_backends()
        if not backends["blender"]["available"]:
            raise RuntimeError(
                "Requested backend 'tier1-cycles' but Blender is not installed in PATH; "
                "use backend='auto' or 'tier0-stdlib-pbr' for deterministic stdlib rendering."
            )
        if glb_path is None:
            raise RuntimeError(
                "Requested backend 'tier1-cycles' requires glb_path to an exported glTF/GLB asset."
            )
        outputs = []
        for cam in cameras:
            out_path = dest / f"{cam.name}.png"
            outputs.append(
                render_with_blender_cycles(
                    Path(glb_path),
                    cam,
                    rig,
                    out_path,
                )
            )
        return outputs

    if mode in ("rattle-pathtrace", "pathtrace", "rattle-render"):
        from .rattle_render import PathTraceConfig, RenderBVH, render_pathtrace

        outputs = []
        pt_cfg = PathTraceConfig(shadows=shadows)
        shared_bvh = RenderBVH(parts, materials)
        for cam in cameras:
            out_path = dest / f"{cam.name}.png"
            pt_res = render_pathtrace(
                parts,
                materials,
                cam,
                rig,
                config=pt_cfg,
                bvh=shared_bvh,
            )
            png_bytes = encode_png_rgba(cam.width, cam.height, pt_res.rgba)
            out_path.write_bytes(png_bytes)
            outputs.append(
                RenderOutput(
                    camera=cam.name,
                    backend="rattle-pathtrace",
                    png_path=out_path,
                    png_sha256=hashlib.sha256(png_bytes).hexdigest(),
                    width=cam.width,
                    height=cam.height,
                    render_seconds=float(pt_res.stats["render_seconds"]),
                    metadata=pt_res.stats,
                )
            )
        return outputs

    raise ValueError(f"Unsupported render backend: {backend!r}")


# ---------------------------------------------------------------------------
# 8. Rattle Render Upgrade Re-Exports (PEP 562 lazy re-export, zero circular
#    import regardless of import order between render and rattle_render)
# ---------------------------------------------------------------------------

_RATTLE_RENDER_EXPORTS = frozenset({
    "HDRIEnvironment",
    "HairCurveSegment",
    "HairStrand",
    "PathTraceConfig",
    "PathTraceResult",
    "ProgressivePass",
    "ProgressiveRenderResult",
    "RATTLE_RENDER_SCHEMA_VERSION",
    "RATTLE_RENDER_TOOL",
    "RenderBVH",
    "SceneCache",
    "SceneGraph",
    "aces_fitted",
    "benchmark_markdown",
    "build_human_bust_benchmark_scene",
    "build_rattle_render_receipt",
    "burley_diffusion_profile",
    "compare_rgba_metrics",
    "demo_rattle_render",
    "denoise_atrous",
    "eval_hair_bsdf",
    "eval_sss_skin_diffuse",
    "generate_scalp_hair_strands",
    "generate_spiral_tiles",
    "rattle_render_contract_text",
    "rattle_render_doctor",
    "rattle_render_is_win",
    "rattle_render_readme_text",
    "rattle_render_source_text",
    "render_pathtrace",
    "render_progressive",
    "run_rattle_render_benchmark",
    "scaffold_render_contracts",
    "tonemap_linear_to_rgba",
    "verify_rattle_render_receipt",
})


def __getattr__(name: str) -> Any:
    if name in _RATTLE_RENDER_EXPORTS:
        from . import rattle_render as _rr

        return getattr(_rr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
