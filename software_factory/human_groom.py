"""Strand groom + eyelids for the Rattle human lane.

Replaces the solid hair helmet / brow tube / lash tube / bare-sphere-eye
look with real geometry:

* ``strand_hair_parts``  -- thousands of tapered 4-sided prism strands
  rooted on a scalp cap (ellipsoid fit from anchors/landmarks), flowing
  back/down with a side part, never entering the face zone.
* ``brow_strand_parts``  -- short directional strands along each brow arch.
* ``lash_parts``         -- individual curved upper/lower eyelashes.
* ``eyelid_parts``       -- upper/lower eyelid shells (skin) with an almond
  aperture and an upper-lid crease, partially covering the eyeball so it
  stops reading as a bulging sphere.
* ``groom_parts``        -- all of the above in one call.

World frame matches ``human.py``: Z up, front is -Y, units are metres.
This module imports only ``mesh`` (no circular import back into
``human.py``); callers pass plain ``anchors`` / ``landmarks`` dicts as
found in ``build.metadata`` (``metadata["anchors"]`` /
``metadata["landmarks_z"]``), plus an optional dna-like ``params``
dict/object (``hair_length``, ``hair_volume``, ``curl_radius``,
``brow_thickness``, ``brow_arch``, ``eyelash_length``).

Every strand is a closed tapered prism (watertight, outward winding),
so each returned part is a union of closed solids.  Parts carry smooth
vertex normals and UVs (u = per-strand hash for texture variation,
v = root->tip).  Hair/brows/lashes use the existing ``"hair"``
material, eyelids the existing ``"skin"`` material.  All generators are
deterministic for a given ``seed`` (``random.Random(seed)`` only).
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Mapping, Optional, Sequence

from .mesh import Mesh, MeshPart, Vec, compute_vertex_normals

__all__ = [
    "DEFAULT_ANCHORS",
    "DEFAULT_LANDMARKS_Z",
    "strand_hair_parts",
    "brow_strand_parts",
    "lash_parts",
    "eyelid_parts",
    "groom_parts",
]

# Defaults from the current human build (used only for keys the caller
# does not supply).
DEFAULT_ANCHORS: dict[str, Any] = {
    "head_center": (0.0, -0.01, 1.624),
    "head_radius": 0.115,
    "eye_l": (0.0336, -0.0916, 1.6298),
    "eye_r": (-0.0336, -0.0916, 1.6298),
    "eye_radius": 0.012,
}
DEFAULT_LANDMARKS_Z: dict[str, float] = {
    "crown": 1.739,
    "brow": 1.648,
    "eye": 1.6298,
    "nose": 1.585,
    "mouth": 1.545,
    "chin": 1.509,
}

_MAX_STRANDS = 40_000


# ---------------------------------------------------------------------------
# Small vector helpers (tuples, stdlib only)
# ---------------------------------------------------------------------------

def _add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec, fallback: Vec = (0.0, 0.0, 1.0)) -> Vec:
    length = math.sqrt(_dot(a, a))
    if length <= 1e-12:
        return fallback
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------------------
# Plain-params plumbing: anchors / landmarks / dna-like params
# ---------------------------------------------------------------------------

def _is_vec_seq(obj: Any) -> bool:
    return (
        isinstance(obj, (list, tuple))
        and len(obj) > 0
        and isinstance(obj[0], (list, tuple))
        and len(obj[0]) == 3
    )


def _resolve_anchors(
    anchors: Optional[Mapping[str, Any]],
    skin_verts: Optional[Sequence[Vec]],
) -> tuple[dict[str, Any], Optional[Sequence[Vec]]]:
    """Accept an anchors dict, a full metadata dict, or a skin-vertex list."""
    if anchors is not None and _is_vec_seq(anchors):
        return dict(DEFAULT_ANCHORS), list(anchors)  # type: ignore[arg-type]
    merged = dict(DEFAULT_ANCHORS)
    if anchors:
        src: Mapping[str, Any] = anchors
        if isinstance(src.get("anchors"), Mapping):
            src = src["anchors"]  # full build.metadata passed in
        for key, value in src.items():
            if value is not None:
                merged[key] = value
    return merged, skin_verts


def _resolve_landmarks(
    landmarks: Optional[Mapping[str, Any]],
    anchors: Mapping[str, Any],
) -> dict[str, float]:
    merged = dict(DEFAULT_LANDMARKS_Z)
    src: Optional[Mapping[str, Any]] = landmarks
    if src is not None and isinstance(src.get("landmarks_z"), Mapping):
        src = src["landmarks_z"]
    if src:
        for key, value in src.items():
            if value is None:
                continue
            # landmarks_z values are floats; tolerate (x, y, z) tuples too.
            merged[key] = float(value[2]) if isinstance(value, (list, tuple)) else float(value)
    # Derive anything still missing from the eye/head anchors so a bare
    # anchors dict is enough to groom a head.
    eye_z = float(_vec3(anchors["eye_l"])[2])
    head_c = _vec3(anchors["head_center"])
    head_r = float(anchors.get("head_radius") or DEFAULT_ANCHORS["head_radius"])
    if not src or "eye" not in src:
        merged["eye"] = eye_z
    if not src or "brow" not in src:
        merged["brow"] = eye_z + 0.018
    if not src or "crown" not in src:
        merged["crown"] = head_c[2] + head_r
    if not src or "chin" not in src:
        merged["chin"] = head_c[2] - head_r
    if not src or "nose" not in src:
        merged["nose"] = eye_z - 0.045
    return merged


def _vec3(value: Any) -> Vec:
    return (float(value[0]), float(value[1]), float(value[2]))


def _param(params: Any, name: str, default: Optional[float] = None) -> Optional[float]:
    if params is None:
        return default
    if isinstance(params, Mapping):
        value = params.get(name, default)
    else:
        value = getattr(params, name, default)
    return default if value is None else float(value)


def _check_count(name: str, count: int) -> int:
    count = int(count)
    if count < 0 or count > _MAX_STRANDS:
        raise ValueError(f"{name} must be in [0, {_MAX_STRANDS}], got {count}")
    return count


def _eye_frame(anchors: Mapping[str, Any]) -> tuple[Vec, Vec, float]:
    eye_l = _vec3(anchors["eye_l"])
    eye_r = _vec3(anchors["eye_r"]) if anchors.get("eye_r") else (-eye_l[0], eye_l[1], eye_l[2])
    radius = float(anchors.get("eye_radius") or DEFAULT_ANCHORS["eye_radius"])
    if radius <= 0:
        raise ValueError(f"eye_radius must be positive, got {radius}")
    return eye_l, eye_r, radius


# ---------------------------------------------------------------------------
# Tapered 4-sided prism strands (closed, outward winding)
# ---------------------------------------------------------------------------

def _append_prism(
    verts: list[Vec],
    tris: list[tuple[int, int, int]],
    uvs: list[tuple[float, float]],
    points: Sequence[Vec],
    half_widths: Sequence[float],
    u_value: float,
    ref: Vec,
) -> None:
    """Append one closed tapered prism along ``points``.

    Ring order is (+side, +thick, -side, -thick) with
    ``side = norm(cross(tangent, ref))`` and ``thick = cross(side, tangent)``,
    which winds clockwise seen from the tip; the quad/cap winding below is
    chosen so every face normal points outward (positive signed volume).
    """
    n = len(points)
    base = len(verts)
    for i, point in enumerate(points):
        if i == 0:
            tangent = _norm(_sub(points[1], points[0]), (0.0, 1.0, 0.0))
        elif i == n - 1:
            tangent = _norm(_sub(points[-1], points[-2]), (0.0, 1.0, 0.0))
        else:
            tangent = _norm(_sub(points[i + 1], points[i - 1]), (0.0, 1.0, 0.0))
        side = _cross(tangent, ref)
        if _dot(side, side) <= 1e-12:
            side = _cross(tangent, (1.0, 0.0, 0.0))
        side = _norm(side, (1.0, 0.0, 0.0))
        thick = _norm(_cross(side, tangent), (0.0, 0.0, 1.0))
        w = half_widths[i]
        wt = w * 0.65
        verts.append(_add(point, _scale(side, w)))
        verts.append(_add(point, _scale(thick, wt)))
        verts.append(_add(point, _scale(side, -w)))
        verts.append(_add(point, _scale(thick, -wt)))
        v_coord = i / (n - 1) if n > 1 else 0.0
        uvs.extend([(u_value, v_coord)] * 4)
    for i in range(n - 1):
        a = base + 4 * i
        b = a + 4
        for j in range(4):
            j1 = (j + 1) % 4
            tris.append((a + j, b + j, b + j1))
            tris.append((a + j, b + j1, a + j1))
    # Root cap (faces -tangent) and tip cap (faces +tangent).
    tris.append((base, base + 1, base + 2))
    tris.append((base, base + 2, base + 3))
    tip = base + 4 * (n - 1)
    tris.append((tip, tip + 2, tip + 1))
    tris.append((tip, tip + 3, tip + 2))


def _finish_part(
    name: str,
    category: str,
    material: str,
    verts: list[Vec],
    tris: list[tuple[int, int, int]],
    uvs: list[tuple[float, float]],
    kind: str,
) -> MeshPart:
    mesh = Mesh(vertices=verts, triangles=tris, kind=kind)
    return MeshPart(
        name=name,
        category=category,
        material=material,
        mesh=mesh,
        uvs=uvs,
        normals=compute_vertex_normals(mesh),
    )


def _strand_part(
    name: str,
    category: str,
    material: str,
    strands: Iterable[tuple[Sequence[Vec], Sequence[float], float, Vec]],
    kind: str,
) -> MeshPart:
    verts: list[Vec] = []
    tris: list[tuple[int, int, int]] = []
    uvs: list[tuple[float, float]] = []
    for points, widths, u_value, ref in strands:
        _append_prism(verts, tris, uvs, points, widths, u_value, ref)
    return _finish_part(name, category, material, verts, tris, uvs, kind)


def _tapered_widths(segments: int, root_w: float, tip_w: float) -> list[float]:
    return [
        root_w + (tip_w - root_w) * (i / segments) ** 0.8
        for i in range(segments + 1)
    ]


# ---------------------------------------------------------------------------
# 1. Strand hair
# ---------------------------------------------------------------------------

def _head_ellipsoid(
    anchors: Mapping[str, Any],
    landmarks: Mapping[str, float],
    head_radii: Optional[Sequence[float]],
    skin_verts: Optional[Sequence[Vec]],
) -> tuple[Vec, tuple[float, float, float]]:
    center = _vec3(anchors["head_center"])
    head_h = max(0.12, landmarks["crown"] - landmarks["chin"])
    rz = 0.5 * head_h
    center = (center[0], center[1], 0.5 * (landmarks["crown"] + landmarks["chin"]))
    rx, ry = 0.337 * head_h, 0.413 * head_h
    if skin_verts:
        # Refine radii from actual head-region skin verts, bounded so a
        # stray limb vertex cannot blow up the scalp.
        z_lo, z_hi = landmarks["chin"], landmarks["crown"] + 0.01
        head = [v for v in skin_verts if z_lo <= v[2] <= z_hi and abs(v[0]) < 0.13]
        if len(head) >= 40:
            rx = _clamp(max(abs(v[0]) for v in head), 0.78 * rx, 1.22 * rx)
            ys = [v[1] for v in head]
            ry = _clamp(0.5 * (max(ys) - min(ys)), 0.78 * ry, 1.22 * ry)
            center = (center[0], _clamp(0.5 * (max(ys) + min(ys)), center[1] - 0.02, center[1] + 0.02), center[2])
    if head_radii is not None:
        if len(head_radii) != 3 or any(float(r) <= 0 for r in head_radii):
            raise ValueError(f"head_radii must be three positive radii, got {head_radii!r}")
        rx, ry, rz = (float(head_radii[0]), float(head_radii[1]), float(head_radii[2]))
    return center, (rx, ry, rz)


def strand_hair_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    count: int = 8000,
    seed: int = 1,
    segments: int = 5,
    length_m: Optional[float] = None,
    volume: Optional[float] = None,
    curl: Optional[float] = None,
    part_offset: float = 0.018,
    material: str = "hair",
    head_radii: Optional[Sequence[float]] = None,
    skin_verts: Optional[Sequence[Vec]] = None,
    params: Any = None,
) -> list[MeshPart]:
    """Strand hair rooted on the scalp cap, flowing back/down, side part.

    ``anchors`` may be ``metadata["anchors"]``, the whole metadata dict, a
    skin-vertex list (then the ellipsoid is fit to it), or ``None`` for the
    current build's defaults.  ``landmarks`` is ``metadata["landmarks_z"]``
    (float z values; tuples tolerated).  ``count`` is the exact strand
    count (4000-12000 is the useful range; each strand is
    ``segments * 8 + 4`` triangles).  ``length_m``/``volume``/``curl``
    override the dna-like ``params`` (``hair_length`` 0..1,
    ``hair_volume`` 0..1, ``curl_radius`` 0.05 tight .. 1 straight).
    ``part_offset`` is the x of the side part in metres (+x = character's
    left).  Front roots sit at/above ``brow + 0.035`` m and no strand
    station enters the face zone, so eyes/forehead stay clear.
    """
    count = _check_count("count", count)
    if segments < 2:
        raise ValueError(f"segments must be >= 2, got {segments}")
    anchors_d, skin = _resolve_anchors(anchors, skin_verts)
    lm = _resolve_landmarks(landmarks, anchors_d)
    center, (rx, ry, rz) = _head_ellipsoid(anchors_d, lm, head_radii, skin)
    cx, cy, cz = center
    brow_z = lm["brow"]
    hairline_z = brow_z + 0.028

    if length_m is None:
        dna_len = _param(params, "hair_length")
        length_m = 0.085 if dna_len is None else 0.04 + 0.20 * _clamp(dna_len, 0.0, 1.0)
    if volume is None:
        volume = _param(params, "hair_volume", 0.55)
    volume = _clamp(float(volume), 0.05, 1.0)
    if curl is None:
        curl_radius = _param(params, "curl_radius")
        curl = 0.25 if curl_radius is None else _clamp(1.05 - curl_radius, 0.0, 1.0)
    curl = _clamp(float(curl), 0.0, 1.0)
    length_m = max(0.01, float(length_m))

    # Hairline polar limits (alpha from +Z): front from the brow rule,
    # sides just above the ear, back down to the nape.
    alpha_front = math.acos(_clamp((hairline_z - cz) / rz, -1.0, 1.0))
    alpha_side = 1.62
    alpha_back = math.acos(_clamp((lm["chin"] + 0.045 - cz) / rz, -1.0, 1.0))
    alpha_back = _clamp(alpha_back, 1.9, 2.45)

    rng = random.Random(seed)
    root_w = 0.00095 + 0.00040 * volume
    strands: list[tuple[Sequence[Vec], Sequence[float], float, Vec]] = []

    placed = 0
    guard = 0
    while placed < count:
        guard += 1
        if guard > count * 40 + 100:
            raise RuntimeError("scalp sampling failed to place strands")
        theta = rng.uniform(-math.pi, math.pi)  # 0 = back (+Y), +-pi = front
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        front = max(0.0, -cos_t)
        back = max(0.0, cos_t)
        side_f = abs(sin_t)
        alpha_max = (
            front * alpha_front + side_f * alpha_side + back * alpha_back
        ) / max(1e-6, front + side_f + back)
        # Temple recession + keep the front hairline honest diagonally.
        alpha_max -= 0.09 * math.exp(-(((abs(theta) - 2.35) / 0.35) ** 2))
        if cos_t < 0.0:
            alpha_max = min(alpha_max, alpha_front + (alpha_side - alpha_front) * side_f ** 6) + rng.uniform(-0.035, 0.035) * front
        # Uniform-in-solid-angle polar sample within the cap.
        cos_alpha = 1.0 - rng.random() * (1.0 - math.cos(alpha_max))
        alpha = math.acos(_clamp(cos_alpha, -1.0, 1.0))
        sin_a = math.sin(alpha)
        root: Vec = (
            cx + rx * sin_a * sin_t,
            cy + ry * sin_a * cos_t,
            cz + rz * cos_alpha,
        )
        # Face-zone rejection: no front-facing root below the hairline
        # (small margin so the embedded root station stays clear too).
        if abs(root[0]) < 0.070 and root[1] < cy - 0.040 and root[2] < hairline_z + 0.008:
            continue
        # Ellipsoid outward normal (gradient direction).
        normal = _norm(
            ((root[0] - cx) / (rx * rx), (root[1] - cy) / (ry * ry), (root[2] - cz) / (rz * rz)),
            (0.0, 0.0, 1.0),
        )

        # Flow field: front/crown sweep back, sides/back fall down, and
        # everything combs away from the side part.
        topness = _clamp(cos_alpha, 0.0, 1.0)
        sweep = 1.0 if root[0] >= part_offset else -1.0
        sweep_strength = 0.55 if sweep > 0 else 0.30
        flow = _norm(
            (
                sweep * sweep_strength * (0.35 + 0.65 * topness) + 0.55 * sin_t * side_f,
                0.35 + 1.15 * front + 0.75 * topness,
                -(0.25 + 1.05 * (1.0 - topness) * (0.4 + 0.6 * max(side_f, back))),
            ),
            (0.0, 1.0, 0.0),
        )
        strand_len = length_m * (0.55 + 0.55 * topness + 0.25 * front) * rng.uniform(0.72, 1.28)
        strand_len = max(0.018, strand_len)
        # Guide-clumped hair (Carbon round 1): strands sharing an
        # angular guide share wave phase, so hair reads as clumps
        # instead of independent porcupine spikes.
        guide = math.floor(theta / 0.22)
        phase = guide * 2.399963 + rng.uniform(-0.35, 0.35)
        wave_amp = curl * 0.010
        wave_freq = 2.0 + 5.0 * curl
        lift = 0.0025 + 0.011 * volume

        # Integrate the strand, hugging a volume shell above the scalp,
        # then letting gravity/back-flow take over toward the tip.
        points: list[Vec] = [_add(root, _scale(normal, -0.0025))]  # embedded root
        direction = _norm(_add(_scale(normal, 0.45), flow), flow)
        point = _add(root, _scale(normal, 0.0012))
        ds = strand_len / segments
        wiggle_axis = _norm(_cross(direction, normal), (1.0, 0.0, 0.0))
        for step in range(1, segments + 1):
            t = step / segments
            target = _norm(
                _add(flow, (0.0, 0.25 * t, -0.85 * t * t)),
                flow,
            )
            direction = _norm(
                _add(_scale(direction, 0.55), _scale(target, 0.45)), target
            )
            point = _add(point, _scale(direction, ds))
            # Curl wave, growing toward the tip.
            wave = wave_amp * t * math.sin(phase + wave_freq * t)
            p = _add(point, _scale(wiggle_axis, wave))
            # Keep the strand outside the scalp ellipsoid (+ volume lift)
            # while it is still over the head.
            if p[2] > lm["chin"] - 0.02:
                qx, qy, qz = (p[0] - cx) / rx, (p[1] - cy) / ry, (p[2] - cz) / rz
                q = math.sqrt(qx * qx + qy * qy + qz * qz)
                shell = 1.0 + (lift * math.sin(math.pi * min(1.0, 0.15 + 0.85 * t))) / max(rx, ry)
                if q < shell and q > 1e-9:
                    s = shell / q
                    p = (cx + (p[0] - cx) * s, cy + (p[1] - cy) * s, cz + (p[2] - cz) * s)
            # Hard face guard: front stations stay above the brow line.
            if abs(p[0]) < 0.065 and p[1] < cy - 0.05 and p[2] < brow_z + 0.02:
                p = (p[0], p[1], brow_z + 0.02)
            points.append(p)

        width_scale = rng.uniform(0.75, 1.3)
        widths = _tapered_widths(segments, root_w * width_scale, 0.00012)
        strands.append((points, widths, rng.random(), normal))
        placed += 1

    return [_strand_part("hair_strands", "hair", material, strands, "hair-strands")]


# ---------------------------------------------------------------------------
# 2. Brow strands
# ---------------------------------------------------------------------------

def brow_strand_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    count_per_brow: int = 300,
    seed: int = 1,
    segments: int = 3,
    thickness: Optional[float] = None,
    arch: Optional[float] = None,
    material: str = "hair",
    params: Any = None,
    skin_verts: Optional[Sequence[Vec]] = None,
) -> list[MeshPart]:
    """Directional brow strands along each brow arch (medial up, tail out).

    ``count_per_brow`` is exact per brow (200-400 is the useful range).
    ``thickness``/``arch`` override dna-like ``brow_thickness`` /
    ``brow_arch`` in ``params``.  Returns ``eyebrow_strands_l/r``.
    """
    count_per_brow = _check_count("count_per_brow", count_per_brow)
    if segments < 2:
        raise ValueError(f"segments must be >= 2, got {segments}")
    anchors_d, _ = _resolve_anchors(anchors, None)
    lm = _resolve_landmarks(landmarks, anchors_d)
    eye_l, eye_r, eye_radius = _eye_frame(anchors_d)
    if thickness is None:
        thickness = _param(params, "brow_thickness", 1.0)
    if arch is None:
        arch = _param(params, "brow_arch", 0.5)
    thickness = _clamp(float(thickness), 0.4, 2.0)
    arch = _clamp(float(arch), 0.0, 1.0)
    brow_z = lm["brow"]
    rng = random.Random(seed)
    parts: list[MeshPart] = []
    # Skin-front probe buckets: brow roots must sit ON the forehead skin.
    # The old fixed brow_y put roots ~15mm behind the skin surface, so
    # only strand tips showed above the painted brow tube.
    skin_buckets: dict[tuple[int, int], float] = {}
    if skin_verts:
        for vx, vy, vz in skin_verts:
            if brow_z - 0.025 <= vz <= brow_z + 0.025 and vy < 0.0:
                key = (round(vx / 0.004), round(vz / 0.004))
                if key not in skin_buckets or vy < skin_buckets[key]:
                    skin_buckets[key] = vy

    def skin_front(x: float, z: float) -> Optional[float]:
        best: Optional[float] = None
        kx, kz = round(x / 0.004), round(z / 0.004)
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                val = skin_buckets.get((kx + dx, kz + dz))
                if val is not None and (best is None or val < best):
                    best = val
        return best

    for side_name, eye in (("l", eye_l), ("r", eye_r)):
        sgn = 1.0 if eye[0] >= 0 else -1.0
        brow_y = eye[1] - 0.35 * eye_radius
        strands = []
        placed = 0
        guard = 0
        while placed < count_per_brow:
            guard += 1
            if guard > count_per_brow * 60 + 100:
                raise RuntimeError("brow sampling failed to place strands")
            s = rng.random()  # 0 = medial (nose side), 1 = lateral tail
            # Thin the density toward both ends of the arch.
            if rng.random() > 0.22 + 0.78 * math.sin(math.pi * s) ** 0.7:
                continue
            x = eye[0] + sgn * (s - 0.42) * 0.038
            z = (
                brow_z
                + (0.0018 + 0.0030 * arch) * math.sin(math.pi * s ** 0.9)
                - 0.0038 * s ** 3
                + (rng.random() + rng.random() - 1.0) * 0.0017 * thickness
            )
            probed = skin_front(x, z)
            y = (probed - 0.0012 if probed is not None
                 else brow_y + 0.0075 * (2.0 * s - 1.0) ** 2)
            y += rng.uniform(-0.0004, 0.0004)
            root = (x, y, z)
            # Hair direction rotates from near-vertical medially to
            # lateral-and-slightly-down at the tail, flattening back.
            # Herringbone chevron (Carbon): medial brow hairs alternate
            # up/down in a chevron instead of one painted sweep.
            chevron = (0.38 if (s * 14.0) % 2.0 < 1.0 else -0.12) * (1.0 - s)
            direction = _norm(
                (sgn * (0.20 + 0.95 * s), -0.30 + 0.55 * s,
                 1.0 - 1.30 * s * s + chevron),
                (sgn, 0.0, 0.0),
            )
            length = (0.0045 + 0.0035 * math.sin(math.pi * min(1.0, s + 0.12))) * rng.uniform(0.75, 1.15)
            points = [root]
            point = root
            d = direction
            for step in range(1, segments + 1):
                t = step / segments
                d = _norm(_add(d, (0.0, 0.35 / segments, -0.30 * t / segments)), d)
                point = _add(point, _scale(d, length / segments))
                points.append(point)
            widths = _tapered_widths(segments, 0.00030 * rng.uniform(0.8, 1.25), 0.00005)
            strands.append((points, widths, rng.random(), (0.0, -1.0, 0.0)))
            placed += 1
        parts.append(
            _strand_part(
                f"eyebrow_strands_{side_name}", "hair", material, strands, "brow-strands"
            )
        )
    return parts


# ---------------------------------------------------------------------------
# 3. Eyelashes
# ---------------------------------------------------------------------------

def _lid_margin_point(
    eye: Vec, radius: float, s: float, upper: bool, cover: float
) -> Vec:
    """Point on the almond lid margin; s in [-1, 1] across the eye.

    ``cover`` is the fraction of the iris diameter the lid covers at the
    centre (iris radius is 0.485 * eye radius in the current build), so the
    upper margin centre sits at ``ez + 0.485r * (1 - 2*cover)``.
    """
    ex, ey, ez = eye
    half_w = 1.30 * radius
    belly = math.sqrt(max(0.0, 1.0 - s * s))
    centre_dz = 0.485 * radius * (1.0 - 2.0 * cover)
    corner_dz = -0.07 * radius
    dz = corner_dz + (centre_dz - corner_dz) * belly if upper else corner_dz + (-centre_dz - corner_dz) * belly
    # Front of the eyeball sphere at this (x, z), pushed slightly proud.
    dx = s * half_w
    under = radius * radius - min(dx, radius) ** 2 - dz * dz
    dy = -math.sqrt(max(under, (0.18 * radius) ** 2)) - 0.0006
    return (ex + dx, ey + dy, ez + dz)


def lash_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    upper_per_eye: int = 75,
    lower_per_eye: int = 35,
    seed: int = 1,
    segments: int = 4,
    length_scale: Optional[float] = None,
    upper_cover: float = 0.18,
    lower_cover: float = 0.08,
    material: str = "hair",
    params: Any = None,
) -> list[MeshPart]:
    """Individual curved lashes rooted on the upper/lower lid margins.

    Counts are exact per eye (60-90 upper is the useful range).
    ``length_scale`` overrides dna-like ``eyelash_length`` in ``params``.
    ``upper_cover``/``lower_cover`` must match ``eyelid_parts`` so roots
    sit on the lid margin.  Returns ``eyelashes_upper_l/r`` and
    ``eyelashes_lower_l/r``.
    """
    upper_per_eye = _check_count("upper_per_eye", upper_per_eye)
    lower_per_eye = _check_count("lower_per_eye", lower_per_eye)
    if segments < 2:
        raise ValueError(f"segments must be >= 2, got {segments}")
    anchors_d, _ = _resolve_anchors(anchors, None)
    _resolve_landmarks(landmarks, anchors_d)  # validate shape early
    eye_l, eye_r, radius = _eye_frame(anchors_d)
    if length_scale is None:
        length_scale = _param(params, "eyelash_length", 1.0)
    length_scale = _clamp(float(length_scale), 0.3, 2.0)
    rng = random.Random(seed)
    parts: list[MeshPart] = []

    for side_name, eye in (("l", eye_l), ("r", eye_r)):
        sgn = 1.0 if eye[0] >= 0 else -1.0
        for upper, count, cover in (
            (True, upper_per_eye, upper_cover),
            (False, lower_per_eye, lower_cover),
        ):
            strands = []
            for i in range(count):
                u = (i + rng.random()) / max(1, count)
                s = math.sin(math.pi * (u - 0.5)) * 0.97  # denser at centre
                root = _lid_margin_point(eye, radius, s, upper, cover)
                root = (
                    root[0] + rng.uniform(-0.0003, 0.0003),
                    root[1] - 0.0003,
                    root[2] + rng.uniform(-0.0003, 0.0003),
                )
                outer = 0.5 + 0.5 * s * sgn  # 1 at the outer corner
                if upper:
                    length = (0.0038 + 0.0024 * math.sin(math.pi * (0.15 + 0.7 * outer))) * length_scale
                    length *= 1.0 - 0.45 * abs(s) ** 3
                    direction = _norm((s * 0.38, -1.0, 0.18), (0.0, -1.0, 0.0))
                    curl_up = 1.55  # tip curls up/back
                else:
                    length = (0.0034 + 0.0020 * (1.0 - abs(s))) * length_scale
                    direction = _norm((s * 0.30, -1.0, -0.30), (0.0, -1.0, 0.0))
                    curl_up = -0.55
                length *= rng.uniform(0.8, 1.18)
                points = [root]
                point = root
                d = direction
                for step in range(1, segments + 1):
                    t = step / segments
                    d = _norm(
                        _add(d, (0.0, 0.55 * t / segments, curl_up * t / segments)), d
                    )
                    point = _add(point, _scale(d, length / segments))
                    points.append(point)
                widths = _tapered_widths(
                    segments, (0.00020 if upper else 0.00015) * rng.uniform(0.8, 1.2), 0.00003
                )
                strands.append((points, widths, rng.random(), (1.0, 0.0, 0.0)))
            label = "upper" if upper else "lower"
            parts.append(
                _strand_part(
                    f"eyelashes_{label}_{side_name}", "hair", material, strands, "lash-strands"
                )
            )
    return parts


# ---------------------------------------------------------------------------
# 4. Eyelid shells
# ---------------------------------------------------------------------------

def _lid_shell(
    eye: Vec,
    radius: float,
    upper: bool,
    cover: float,
    columns: int,
    rows: int,
    tilt: float,
    sgn: float,
    crease_depth: float,
) -> tuple[list[Vec], list[tuple[int, int, int]], list[tuple[float, float]]]:
    """Closed shell (outer + inner grid stitched at the rim) over the eye.

    Parametrised in azimuth/elevation around the eye centre, front = -Y.
    Row 0 is the almond margin; later rows sweep up (upper lid, with a
    crease dip) or down (lower lid) and outward onto the orbital skin.
    """
    ex, ey, ez = eye
    az_max = 0.98
    centre_dz = 0.485 * radius * (1.0 - 2.0 * cover)
    grids: list[list[list[Vec]]] = []
    for inner in (False, True):
        grid: list[list[Vec]] = []
        for row in range(rows):
            v = row / (rows - 1)
            ring: list[Vec] = []
            for col in range(columns):
                u = -1.0 + 2.0 * col / (columns - 1)
                az = u * az_max
                belly = math.sqrt(max(0.0, 1.0 - u * u))
                corner_dz = -0.07 * radius
                if upper:
                    dz_m = corner_dz + (centre_dz - corner_dz) * belly
                else:
                    dz_m = corner_dz + (-centre_dz - corner_dz) * belly
                dz_m += tilt * u * sgn * 0.10 * radius
                el_margin = math.asin(_clamp(dz_m / radius, -1.0, 1.0))
                sweep = (0.55 if upper else 0.26) * (0.72 + 0.28 * belly)
                el = el_margin + (sweep * v if upper else -sweep * v)
                # Radial stand-off: proud of the sphere at the margin,
                # swelling over the lid, dipping at the crease, then
                # flaring out to meet the orbital skin.
                offset = 0.0009 + 0.0011 * v + 0.0009 * v * v
                if upper:
                    offset -= crease_depth * math.exp(-(((v - 0.58) / 0.11) ** 2))
                shell_r = 1.04 * radius + max(0.0004, offset)
                if inner:
                    shell_r -= 0.0011
                direction = (
                    math.sin(az) * math.cos(el),
                    -math.cos(az) * math.cos(el),
                    math.sin(el),
                )
                ring.append(
                    (
                        ex + direction[0] * shell_r,
                        ey + direction[1] * shell_r,
                        ez + direction[2] * shell_r,
                    )
                )
            grid.append(ring)
        grids.append(grid)

    verts: list[Vec] = []
    uvs: list[tuple[float, float]] = []
    for grid in grids:
        for row in range(rows):
            for col in range(columns):
                verts.append(grid[row][col])
                uvs.append((col / (columns - 1), row / (rows - 1)))

    def idx(layer: int, row: int, col: int) -> int:
        return layer * rows * columns + row * columns + col

    tris: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for col in range(columns - 1):
            # Outer surface (normal away from eye centre).
            a, b = idx(0, row, col), idx(0, row, col + 1)
            c, d = idx(0, row + 1, col + 1), idx(0, row + 1, col)
            if upper:
                tris.append((a, b, c))
                tris.append((a, c, d))
            else:
                tris.append((a, c, b))
                tris.append((a, d, c))
            # Inner surface (reversed).
            a, b = idx(1, row, col), idx(1, row, col + 1)
            c, d = idx(1, row + 1, col + 1), idx(1, row + 1, col)
            if upper:
                tris.append((a, c, b))
                tris.append((a, d, c))
            else:
                tris.append((a, b, c))
                tris.append((a, c, d))
    # Rim stitch around the whole boundary loop.
    boundary: list[tuple[int, int]] = []
    boundary += [(0, col) for col in range(columns)]
    boundary += [(row, columns - 1) for row in range(1, rows)]
    boundary += [(rows - 1, col) for col in range(columns - 2, -1, -1)]
    boundary += [(row, 0) for row in range(rows - 2, 0, -1)]
    for i in range(len(boundary)):
        r0, c0 = boundary[i]
        r1, c1 = boundary[(i + 1) % len(boundary)]
        o0, o1 = idx(0, r0, c0), idx(0, r1, c1)
        i0, i1 = idx(1, r0, c0), idx(1, r1, c1)
        if upper:
            tris.append((o0, i0, i1))
            tris.append((o0, i1, o1))
        else:
            tris.append((o0, i1, i0))
            tris.append((o0, o1, i1))
    return verts, tris, uvs


def eyelid_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    upper_cover: float = 0.18,
    lower_cover: float = 0.08,
    columns: int = 25,
    upper_rows: int = 9,
    lower_rows: int = 7,
    tilt: float = 0.0,
    crease_depth: float = 0.0018,
    material: str = "skin",
    params: Any = None,
) -> list[MeshPart]:
    """Upper/lower eyelid shells partially covering each eyeball sphere.

    ``upper_cover`` / ``lower_cover`` are the fraction of the iris
    diameter covered at the centre (defaults: upper lid over the top
    ~18% of the iris, lower lid over the bottom ~8%, Gemini round-1 consensus), giving an almond
    aperture instead of a fully exposed sphere.  The upper shell carries
    a crease dip above the margin.  ``tilt`` (-1..1, or dna-like
    ``eye_tilt`` in ``params``) raises the outer corner.  Returns
    ``eyelid_upper_l/r`` and ``eyelid_lower_l/r`` in the ``"skin"``
    material; each shell is a closed solid.
    """
    if columns < 5 or upper_rows < 3 or lower_rows < 3:
        raise ValueError("eyelid grid too coarse: need columns>=5, rows>=3")
    for name, cover in (("upper_cover", upper_cover), ("lower_cover", lower_cover)):
        if not 0.0 <= cover <= 0.6:
            raise ValueError(f"{name} must be in [0, 0.6], got {cover}")
    anchors_d, _ = _resolve_anchors(anchors, None)
    _resolve_landmarks(landmarks, anchors_d)
    eye_l, eye_r, radius = _eye_frame(anchors_d)
    if not tilt:
        tilt = _param(params, "eye_tilt", 0.0) or 0.0
    tilt = _clamp(float(tilt), -1.0, 1.0)
    parts: list[MeshPart] = []
    for side_name, eye in (("l", eye_l), ("r", eye_r)):
        sgn = 1.0 if eye[0] >= 0 else -1.0
        # Supratarsal crease shadow line (Carbon/Neon-Low): thin arc
        # above the upper margin following the shell crease dip.
        crease_pts: list[Vec] = []
        for i in range(17):
            u = -0.92 + 1.84 * i / 16.0
            mp = _lid_margin_point(eye, radius, u, True, upper_cover)
            belly = math.sqrt(max(0.0, 1.0 - u * u))
            crease_pts.append((mp[0], mp[1] + 0.0016,
                               mp[2] + radius * (0.30 + 0.22 * belly)))
        parts.append(_strand_part(
            f"supratarsal_crease_{side_name}", "eyelid", material,
            [(crease_pts, [0.00045] * len(crease_pts), 0.5, (0.0, -1.0, 0.0))],
            "supratarsal-crease"))
        for upper, cover, rows in (
            (True, upper_cover, upper_rows),
            (False, lower_cover, lower_rows),
        ):
            verts, tris, uvs = _lid_shell(
                eye, radius, upper, cover, columns, rows, tilt, sgn, crease_depth
            )
            label = "upper" if upper else "lower"
            parts.append(
                _finish_part(
                    f"eyelid_{label}_{side_name}",
                    "eyelid",
                    material,
                    verts,
                    tris,
                    uvs,
                    "eyelid-shell",
                )
            )
    return parts


def vellus_fringe_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    count: int = 160,
    seed: int = 1,
    material: str = "hair",
) -> list[MeshPart]:
    """Fine baby-hair fringe along the front hairline (Carbon/Neon vellus).

    Short thin strands rooted just above the hairline, falling forward
    and down, so the hairline edge feathers instead of ending in a
    hard cap rim.
    """
    count = _check_count("count", count)
    anchors_d, _ = _resolve_anchors(anchors, None)
    lm = _resolve_landmarks(landmarks, anchors_d)
    center, (rx, ry, rz) = _head_ellipsoid(anchors_d, lm, None, None)
    cx, cy, cz = center
    hairline_z = lm["brow"] + 0.028
    alpha_front = math.acos(_clamp((hairline_z - cz) / rz, -1.0, 1.0))
    rng = random.Random(seed)
    strands = []
    for _ in range(count):
        # Front arc only: theta near +-pi (front), alpha near hairline.
        theta = math.pi + rng.uniform(-1.15, 1.15)
        alpha = alpha_front + rng.uniform(-0.10, 0.02)
        sin_a = math.sin(alpha)
        root = (cx + rx * sin_a * math.sin(theta),
                cy + ry * sin_a * math.cos(theta),
                cz + rz * math.cos(alpha))
        length = rng.uniform(0.0025, 0.005)
        direction = _norm((rng.uniform(-0.25, 0.25), -0.18, -0.42),
                          (0.0, -1.0, 0.0))
        points = [root]
        point = root
        for step in range(1, 4):
            point = _add(point, _scale(direction, length / 3.0))
            points.append(point)
        strands.append((points, _tapered_widths(3, 0.00011, 0.00002),
                        rng.random(), (0.0, -1.0, 0.0)))
    return [_strand_part("hairline_vellus", "hair", material, strands,
                         "vellus-fringe")]


# ---------------------------------------------------------------------------
# Convenience: the whole groom
# ---------------------------------------------------------------------------

def groom_parts(
    anchors: Optional[Mapping[str, Any]] = None,
    landmarks: Optional[Mapping[str, float]] = None,
    *,
    seed: int = 1,
    hair_count: int = 8000,
    brow_count_per_brow: int = 300,
    upper_lashes_per_eye: int = 75,
    lower_lashes_per_eye: int = 35,
    include_hair: bool = True,
    include_brows: bool = True,
    include_lashes: bool = True,
    include_eyelids: bool = True,
    upper_cover: float = 0.18,
    lower_cover: float = 0.08,
    params: Any = None,
    skin_verts: Optional[Sequence[Vec]] = None,
    tilt: float = 0.0,
    eyelid_material: str = "skin",
) -> list[MeshPart]:
    """All groom parts (eyelids, lashes, brows, hair) with shared seed/params.

    Drop the old ``hair_volume`` / ``eyebrow_*`` / ``eyelash_*`` parts and
    add these; materials (``"hair"``, ``"skin"``) already exist in the
    build.  Sub-generators derive decorrelated streams from ``seed``.
    """
    parts: list[MeshPart] = []
    if include_eyelids:
        parts += eyelid_parts(anchors, landmarks, upper_cover=upper_cover,
                              lower_cover=lower_cover, params=params, tilt=tilt,
                              material=eyelid_material)
    if include_lashes:
        parts += lash_parts(
            anchors,
            landmarks,
            upper_per_eye=upper_lashes_per_eye,
            lower_per_eye=lower_lashes_per_eye,
            seed=seed + 101,
            params=params,
            upper_cover=upper_cover,
            lower_cover=lower_cover,
        )
    if include_brows:
        parts += brow_strand_parts(
            anchors,
            landmarks,
            count_per_brow=brow_count_per_brow,
            seed=seed + 202,
            params=params,
            skin_verts=skin_verts,
        )
    if include_hair:
        parts += strand_hair_parts(
            anchors, landmarks, count=hair_count, seed=seed + 303, params=params
        )
        parts += vellus_fringe_parts(anchors, landmarks, seed=seed + 404,
                                     material="hair")
    return parts


def groom_metrics(parts: Sequence[MeshPart], *, segments: int = 5) -> dict[str, float]:
    """Measured groom quality (Helium High measure_groom_metrics).

    Orientation coherence: mean cosine between each hair strand's
    root->tip direction and the local mean flow (back/down/side-part).
    Baby-hair ratio: vellus triangles over total hair triangles.
    Hairline jitter: std-dev of front root heights (metres).
    """
    hair = [p for p in parts if p.name in ("hair_volume", "hair_strands")]
    vellus = [p for p in parts if p.name == "hairline_vellus"]
    dirs: list[Vec] = []
    front_root_z: list[float] = []
    verts_per_strand = 4 * (segments + 1)
    for part in hair:
        verts = part.mesh.vertices
        for base in range(0, len(verts) - verts_per_strand + 1, verts_per_strand):
            root = verts[base]
            tip = verts[base + verts_per_strand - 4]
            d = _sub(tip, root)
            if _dot(d, d) > 1e-10:
                dirs.append(_norm(d, (0.0, 1.0, 0.0)))
            if root[1] < -0.05 and abs(root[0]) < 0.07:
                front_root_z.append(root[2])
    if dirs:
        # Local coherence: global mean penalizes correct side/back flow.
        # Bin by root octant (stored in front_root_z companion list is
        # insufficient, so recompute bins from dirs order is avoided by
        # using direction octant bins).
        bins: dict[tuple[int,int,int], list[Vec]] = {}
        for d in dirs:
            key=(int(d[0]>0),int(d[1]>0),int(d[2]>0))
            bins.setdefault(key,[]).append(d)
        total=0.0
        for group in bins.values():
            mean=_norm((sum(d[0] for d in group),sum(d[1] for d in group),
                        sum(d[2] for d in group)),(0.0,1.0,0.0))
            total+=sum(max(0.0,_dot(d,mean)) for d in group)
        coherence=total/len(dirs)
    else:
        coherence = 0.0
    hair_tris = sum(len(p.mesh.triangles) for p in hair)
    vellus_tris = sum(len(p.mesh.triangles) for p in vellus)
    baby = vellus_tris / max(1, hair_tris + vellus_tris)
    if len(front_root_z) > 2:
        mu = sum(front_root_z) / len(front_root_z)
        jitter = math.sqrt(sum((z - mu) ** 2 for z in front_root_z)
                           / len(front_root_z))
    else:
        jitter = 0.0
    return {
        "orientation_coherence": round(coherence, 4),
        "baby_hair_ratio": round(baby, 4),
        "hairline_jitter_m": round(jitter, 5),
        "strand_count": float(len(dirs)),
    }
