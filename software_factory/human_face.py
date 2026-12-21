"""Reusable facial-feature geometry for the Rattle human lane.

Asset-library style builders for the detail parts parameter tuning cannot
create: eye wetline/caruncle/pupil/lid margins, a sculpted nose with alar
wings and nostril cavities, vermilion lip shells with a cupid's bow, and
ears with helix/antihelix/concha/lobe structure.  Each builder is a pure
function of anchors, landmarks, a skin-front probe, and a small
:class:`FaceVariation`, so a character is sliders plus style picks with
small per-character variation -- built once, reused forever.

Coordinate convention matches ``human.py``: metres, Z up, front is -Y,
the figure's left is +X.  Every part is a closed, watertight solid
(closed grid shells, capped tubes, ellipsoids) so manifold and
signed-volume checks apply.  Python 3.11+ standard library only; no
Blender/MakeHuman or any third-party dependency, original geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .mesh import Mesh, MeshPart, Vec, compute_vertex_normals, ellipsoid_mesh, translate_mesh

__all__ = [
    "FaceVariation",
    "eye_detail_parts",
    "nose_parts",
    "lip_parts",
    "ear_parts",
    "face_detail_parts",
]

SkinFront = Callable[[float, float], float]


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class FaceVariation:
    """Small per-character variation over the shared feature assets.

    Values near 1.0 are the canonical asset; the DNA sliders map onto
    these so two characters share topology and differ by millimetres.
    """

    eye_size: float = 1.0
    pupil_dilation: float = 0.34
    nose_length: float = 1.0
    nose_width: float = 1.0
    nose_bridge: float = 1.0
    nose_tip_tilt: float = 0.0
    mouth_width: float = 1.0
    lip_fullness_upper: float = 1.0
    lip_fullness_lower: float = 1.0
    cupid_bow: float = 1.0
    ear_size: float = 1.0
    ear_protrusion: float = 0.5

    @classmethod
    def from_dna(cls, dna: Any) -> "FaceVariation":
        def g(name: str, default: float) -> float:
            val = getattr(dna, name, default)
            try:
                return float(val)
            except (TypeError, ValueError):
                return default

        return cls(
            eye_size=_clamp(g("eye_size", 1.0), 0.86, 1.16),
            pupil_dilation=_clamp(g("pupil_dilation", 0.34), 0.1, 0.8),
            nose_length=_clamp(g("nose_length", 1.0), 0.8, 1.25),
            nose_width=_clamp(g("nose_width", 1.0), 0.8, 1.3),
            nose_bridge=_clamp(g("nose_bridge", 1.0), 0.75, 1.3),
            nose_tip_tilt=_clamp(g("nose_tip_tilt", 0.0), -0.4, 0.4),
            mouth_width=_clamp(g("mouth_width", 1.0), 0.8, 1.25),
            lip_fullness_upper=_clamp(g("lip_fullness_upper", 1.0), 0.7, 1.4),
            lip_fullness_lower=_clamp(g("lip_fullness_lower", 1.0), 0.7, 1.4),
            ear_size=_clamp(g("ear_size", 1.0), 0.8, 1.25),
            ear_protrusion=_clamp(g("ear_protrusion", 0.5), 0.0, 1.0),
        )


# ---------------------------------------------------------------------------
# Closed-solid construction helpers
# ---------------------------------------------------------------------------


def _part(
    name: str,
    category: str,
    material: str,
    verts: list[Vec],
    tris: list[tuple[int, int, int]],
    uvs: list[tuple[float, float]],
    kind: str,
) -> MeshPart:
    mesh = Mesh(vertices=verts, triangles=tris, kind=kind)
    if len(uvs) != len(verts):
        uvs = [(0.5, 0.5)] * len(verts)
    return MeshPart(
        name=name,
        category=category,
        material=material,
        mesh=mesh,
        uvs=uvs,
        normals=compute_vertex_normals(mesh),
    )


def _grid_normals(rows: Sequence[Sequence[Vec]]) -> list[list[Vec]]:
    """Per-vertex normals of a parametric grid (central differences)."""
    n_rows = len(rows)
    n_cols = len(rows[0])
    out: list[list[Vec]] = []
    for r in range(n_rows):
        row_out: list[Vec] = []
        for c in range(n_cols):
            p = rows[r][c]
            pu = rows[r][min(c + 1, n_cols - 1)]
            pu0 = rows[r][max(c - 1, 0)]
            pv = rows[min(r + 1, n_rows - 1)][c]
            pv0 = rows[max(r - 1, 0)][c]
            du = (pu[0] - pu0[0], pu[1] - pu0[1], pu[2] - pu0[2])
            dv = (pv[0] - pv0[0], pv[1] - pv0[1], pv[2] - pv0[2])
            nx = du[1] * dv[2] - du[2] * dv[1]
            ny = du[2] * dv[0] - du[0] * dv[2]
            nz = du[0] * dv[1] - du[1] * dv[0]
            n = math.sqrt(nx * nx + ny * ny + nz * nz)
            if n < 1e-12:
                row_out.append((0.0, -1.0, 0.0))
            else:
                row_out.append((nx / n, ny / n, nz / n))
            del p
        out.append(row_out)
    return out


def _closed_grid_shell(
    name: str,
    category: str,
    material: str,
    rows: list[list[Vec]],
    *,
    thickness: float,
    outward: Vec,
) -> MeshPart:
    """Thicken a parametric surface grid into a closed watertight shell.

    ``outward`` orients the grid normals; the inner layer is offset
    against the outward normal by ``thickness`` and the rim is stitched,
    so the result is a manifold solid (embedded edges hide in the skin).
    """
    normals = _grid_normals(rows)
    # Flip normals to agree with the requested outward direction.
    dot_sum = sum(
        n[0] * outward[0] + n[1] * outward[1] + n[2] * outward[2]
        for row in normals
        for n in row
    )
    flip = dot_sum < 0.0
    n_rows = len(rows)
    n_cols = len(rows[0])
    verts: list[Vec] = []
    uvs: list[tuple[float, float]] = []
    for layer in (0, 1):
        for r in range(n_rows):
            for c in range(n_cols):
                p = rows[r][c]
                n = normals[r][c]
                if flip:
                    n = (-n[0], -n[1], -n[2])
                if layer == 1:
                    p = (
                        p[0] - n[0] * thickness,
                        p[1] - n[1] * thickness,
                        p[2] - n[2] * thickness,
                    )
                verts.append(p)
                uvs.append((c / (n_cols - 1), r / (n_rows - 1)))

    def idx(layer: int, r: int, c: int) -> int:
        return layer * n_rows * n_cols + r * n_cols + c

    tris: list[tuple[int, int, int]] = []
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            a, b = idx(0, r, c), idx(0, r, c + 1)
            d, e = idx(0, r + 1, c), idx(0, r + 1, c + 1)
            if flip:
                tris += [(a, e, b), (a, d, e)]
            else:
                tris += [(a, b, e), (a, e, d)]
            a, b = idx(1, r, c), idx(1, r, c + 1)
            d, e = idx(1, r + 1, c), idx(1, r + 1, c + 1)
            if flip:
                tris += [(a, b, e), (a, e, d)]
            else:
                tris += [(a, e, b), (a, d, e)]
    boundary: list[tuple[int, int]] = [(0, c) for c in range(n_cols)]
    boundary += [(r, n_cols - 1) for r in range(1, n_rows)]
    boundary += [(n_rows - 1, c) for c in range(n_cols - 2, -1, -1)]
    boundary += [(r, 0) for r in range(n_rows - 2, 0, -1)]
    for i in range(len(boundary)):
        r0, c0 = boundary[i]
        r1, c1 = boundary[(i + 1) % len(boundary)]
        o0, o1 = idx(0, r0, c0), idx(0, r1, c1)
        i0, i1 = idx(1, r0, c0), idx(1, r1, c1)
        if flip:
            tris += [(o0, i1, i0), (o0, o1, i1)]
        else:
            tris += [(o0, i0, i1), (o0, i1, o1)]
    return _part(name, category, material, verts, tris, uvs, f"{name}-shell")


def _tube(
    name: str,
    category: str,
    material: str,
    points: Sequence[Vec],
    radii: Sequence[tuple[float, float]],
    *,
    ref: Vec = (0.0, -1.0, 0.0),
    segments: int = 10,
) -> MeshPart:
    """Capped elliptical tube along a curve; a closed manifold solid."""
    n = len(points)
    if n < 2 or len(radii) != n:
        raise ValueError("tube needs >=2 points and one radius pair each")
    verts: list[Vec] = []
    uvs: list[tuple[float, float]] = []
    for i, pt in enumerate(points):
        p_prev = points[max(0, i - 1)]
        p_next = points[min(n - 1, i + 1)]
        tang = (
            p_next[0] - p_prev[0],
            p_next[1] - p_prev[1],
            p_next[2] - p_prev[2],
        )
        tl = math.sqrt(sum(v * v for v in tang)) or 1.0
        tang = (tang[0] / tl, tang[1] / tl, tang[2] / tl)
        r = ref if abs(tang[0] * ref[0] + tang[1] * ref[1] + tang[2] * ref[2]) < 0.85 else (0.0, 0.0, 1.0)
        d = tang[0] * r[0] + tang[1] * r[1] + tang[2] * r[2]
        u_ax = (r[0] - tang[0] * d, r[1] - tang[1] * d, r[2] - tang[2] * d)
        ul = math.sqrt(sum(v * v for v in u_ax)) or 1.0
        u_ax = (u_ax[0] / ul, u_ax[1] / ul, u_ax[2] / ul)
        v_ax = (
            tang[1] * u_ax[2] - tang[2] * u_ax[1],
            tang[2] * u_ax[0] - tang[0] * u_ax[2],
            tang[0] * u_ax[1] - tang[1] * u_ax[0],
        )
        ru, rv = radii[i]
        for s in range(segments):
            ang = 2.0 * math.pi * s / segments
            cu, cv = ru * math.cos(ang), rv * math.sin(ang)
            verts.append((
                pt[0] + u_ax[0] * cu + v_ax[0] * cv,
                pt[1] + u_ax[1] * cu + v_ax[1] * cv,
                pt[2] + u_ax[2] * cu + v_ax[2] * cv,
            ))
            uvs.append((s / segments, i / (n - 1)))
    start_cap = len(verts)
    verts.append(points[0])
    uvs.append((0.5, 0.0))
    end_cap = len(verts)
    verts.append(points[-1])
    uvs.append((0.5, 1.0))
    tris: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        for s in range(segments):
            a = i * segments + s
            b = i * segments + (s + 1) % segments
            c = (i + 1) * segments + (s + 1) % segments
            d = (i + 1) * segments + s
            tris += [(a, b, c), (a, c, d)]
    for s in range(segments):
        tris.append((start_cap, (s + 1) % segments, s))
        base = (n - 1) * segments
        tris.append((end_cap, base + s, base + (s + 1) % segments))
    return _part(name, category, material, verts, tris, uvs, f"{name}-tube")


def _ellipsoid(
    name: str,
    category: str,
    material: str,
    center: Vec,
    radii: tuple[float, float, float],
    *,
    rot_x: float = 0.0,
    rot_z: float = 0.0,
    segments: int = 18,
) -> MeshPart:
    mesh = ellipsoid_mesh(radii[0], radii[1], radii[2], segments=segments)
    verts: list[Vec] = []
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    cz, sz = math.cos(rot_z), math.sin(rot_z)
    for x, y, z in mesh.vertices:
        y, z = y * cx - z * sx, y * sx + z * cx
        x, y = x * cz - y * sz, x * sz + y * cz
        verts.append((x + center[0], y + center[1], z + center[2]))
    uvs = [
        (
            _clamp(0.5 + (v[0] - center[0]) / (2.0 * radii[0]), 0.0, 1.0),
            _clamp(0.5 + (v[2] - center[2]) / (2.0 * radii[2]), 0.0, 1.0),
        )
        for v in verts
    ]
    return _part(name, category, material, verts, list(mesh.triangles), uvs, f"{name}-ellipsoid")


# ---------------------------------------------------------------------------
# Eyes: pupil depth, caruncle, tear meniscus, lid margins
# ---------------------------------------------------------------------------


def _almond_curve(
    eye: Vec,
    radius: float,
    sgn: float,
    *,
    upper: bool,
    cover: float,
    y_front: float,
    samples: int = 17,
) -> list[Vec]:
    """Lid-margin curve: almond aperture wider than the globe, canthi
    converging and recessing at the corners, outer corner slightly up."""
    ex, ey, ez = eye
    half_w = 1.18 * radius
    # Margin centre from iris cover: dz = iris_r * (1 - 2*cover), iris_r
    # is 0.485r. cover=0.18 upper / 0.08 lower (Gemini round-1 consensus)
    # leaves no scleral show above the limbus without a sleepy lid.
    peak = 0.485 * radius * (1.0 - 2.0 * cover)
    pts: list[Vec] = []
    for i in range(samples):
        u = -1.0 + 2.0 * i / (samples - 1)  # -1 inner canthus, +1 outer
        belly = math.sqrt(max(0.0, 1.0 - u * u))
        corner_dz = -0.04 * radius
        centre_dz = peak if upper else -peak
        dz = corner_dz + (centre_dz - corner_dz) * belly
        dz += 0.045 * radius * u  # canthal tilt: outer canthus higher
        # Front-most at centre, recessing toward both canthi.
        y = ey - y_front * radius * (0.45 + 0.55 * belly)
        pts.append((ex + sgn * u * half_w, y, ez + dz))
    return pts


def eye_detail_parts(
    eye_center: Vec,
    eye_radius: float,
    side: str,
    variation: FaceVariation,
) -> list[MeshPart]:
    """Pupil, caruncle, tear meniscus and lid-margin solids for one eye.

    The iris/cornea/sclera stay in ``human.py``; these are the parts
    whose absence reads as cartoon: a pupil aperture recessed behind
    the cornea, the pink caruncle at the inner canthus, the glossy
    tear meniscus (wetline) along the lower margin, and lid margins
    with real thickness tracing an almond aperture.
    """
    ex, ey, ez = eye_center
    r = float(eye_radius)
    sgn = 1.0 if ex >= 0 else -1.0
    parts: list[MeshPart] = []

    pupil_r = r * (0.13 + 0.20 * variation.pupil_dilation)
    parts.append(_ellipsoid(
        f"eye_pupil_{side}", "eye", "eye_pupil",
        (ex, ey - 1.00 * r, ez), (pupil_r, 0.05 * r, pupil_r),
    ))
    # Caruncle: small wet pink mound at the inner (medial) canthus.
    parts.append(_ellipsoid(
        f"caruncle_{side}", "eye", "caruncle",
        (ex - sgn * 1.08 * r, ey - 0.58 * r, ez - 0.12 * r),
        (0.13 * r, 0.10 * r, 0.17 * r),
    ))
    # Plica semilunaris fold just lateral to the caruncle.
    parts.append(_ellipsoid(
        f"plica_{side}", "eye", "caruncle",
        (ex - sgn * 0.90 * r, ey - 0.70 * r, ez - 0.08 * r),
        (0.06 * r, 0.07 * r, 0.22 * r),
    ))

    for upper, cover, tube_r, label in (
        (True, 0.18, 0.00055, "upper"),
        (False, 0.08, 0.00045, "lower"),
    ):
        pts = _almond_curve(
            eye_center, r, sgn, upper=upper, cover=cover,
            y_front=1.00 if upper else 0.97,
        )
        radii = []
        for i in range(len(pts)):
            u = -1.0 + 2.0 * i / (len(pts) - 1)
            taper = 0.45 + 0.55 * math.sqrt(max(0.0, 1.0 - u * u))
            radii.append((tube_r * taper, tube_r * 0.85 * taper))
        parts.append(_tube(
            f"lid_margin_{label}_{side}", "eyelid", "lid_margin", pts, radii,
        ))

    # Tear meniscus: glossy wetline hugging the lower margin, pooling
    # slightly thicker toward the inner canthus where tears drain.
    pts = _almond_curve(
        eye_center, r, sgn, upper=False, cover=0.08, y_front=1.01,
    )
    pts = [(x, y - 0.0002, z + 0.0006) for x, y, z in pts]
    radii = []
    for i in range(len(pts)):
        u = -1.0 + 2.0 * i / (len(pts) - 1)
        pool = 0.65 + 0.55 * max(0.0, -u)
        radii.append((0.00035 * pool, 0.00030 * pool))
    parts.append(_tube(
        f"tear_meniscus_{side}", "eye", "tear_film", pts, radii,
    ))
    return parts


# ---------------------------------------------------------------------------
# Nose: dorsum shell, alar wings, nostril cavities, columella
# ---------------------------------------------------------------------------

# (dz from nose landmark, half-width m, centre protrusion m, roundness)
_NOSE_SECTIONS: tuple[tuple[float, float, float, float], ...] = (
    (0.044, 0.0078, 0.0002, 0.55),
    (0.036, 0.0070, 0.0012, 0.60),
    (0.026, 0.0074, 0.0022, 0.62),
    (0.015, 0.0084, 0.0034, 0.60),
    (0.005, 0.0102, 0.0044, 0.55),
    (-0.003, 0.0118, 0.0052, 0.48),   # tip
    (-0.010, 0.0124, 0.0040, 0.50),   # infratip / alar base
    (-0.016, 0.0096, 0.0022, 0.55),   # columella level
    (-0.021, 0.0080, 0.0005, 0.60),
)


def nose_parts(
    skin_front: SkinFront,
    landmarks: Mapping[str, float],
    variation: FaceVariation,
) -> list[MeshPart]:
    """Sculpted nose: bridge/dorsum/tip shell, alar wings, nostrils.

    The shell blends into the probed skin surface at its edges, so the
    bridge has side walls and the tip a bulb, instead of a Gaussian
    bump on the cheek plane.  Nostrils are dark recessed cavities
    under the tip, framed by the alar wing tubes.
    """
    z_nose = float(landmarks["nose"])
    cols = 19
    rows: list[list[Vec]] = []
    for dz, half_w0, protrude0, roundness in _NOSE_SECTIONS:
        z = z_nose + dz * (0.85 + 0.15 * variation.nose_length)
        half_w = half_w0 * variation.nose_width
        bridge_scale = variation.nose_bridge if dz > 0.012 else 1.0
        protrude = protrude0 * variation.nose_length * bridge_scale
        if dz <= -0.003:  # tip tilt lifts/drops the tip bulb
            z += variation.nose_tip_tilt * 0.006
        y_centre = skin_front(0.0, z) - protrude
        y_edge = skin_front(half_w, z) + 0.0045
        row: list[Vec] = []
        for c in range(cols):
            u = -1.0 + 2.0 * c / (cols - 1)
            profile = math.cos(u * math.pi / 2.0) ** roundness
            y = y_edge + (y_centre - y_edge) * profile
            row.append((u * half_w, y, z))
        rows.append(row)
    parts: list[MeshPart] = [
        _closed_grid_shell(
            "nose_bridge", "nose", "skin", rows,
            thickness=0.006, outward=(0.0, -1.0, 0.0),
        )
    ]

    z_tip = z_nose - 0.003
    z_base = z_nose - 0.019
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        w = variation.nose_width
        wing_pts: list[Vec] = []
        wing_radii: list[tuple[float, float]] = []
        # Alar wing: from the tip side, flaring out and down, then
        # tucking back into the cheek at the alar groove.
        for fx, dz, fr in (
            (0.0080, -0.004, 0.0019),
            (0.0118, -0.009, 0.0024),
            (0.0134, -0.015, 0.0023),
            (0.0132, -0.020, 0.0017),
            (0.0116, -0.024, 0.0011),
        ):
            x = sgn * fx * w
            z = z_nose + dz
            y = skin_front(abs(x), z) + 0.0004
            wing_pts.append((x, y, z))
            wing_radii.append((fr, fr * 0.88))
        parts.append(_tube(
            f"nostril_wing_{side}", "nose", "skin", wing_pts, wing_radii,
        ))
        # Nostril opening + dark interior cavity, angled down-forward.
        nx = sgn * 0.0072 * w
        ny = skin_front(0.0, z_base) + 0.0022
        parts.append(_ellipsoid(
            f"nostril_{side}", "nose", "nostril_interior",
            (nx, ny, z_base - 0.0008),
            (0.0030 * w, 0.0015, 0.0018),
            rot_x=0.55, rot_z=sgn * 0.18,
        ))
        parts.append(_ellipsoid(
            f"nostril_interior_{side}", "nose", "nostril_interior",
            (nx, ny + 0.0035, z_base + 0.0020),
            (0.0024 * w, 0.0020, 0.0015),
            rot_x=0.55, rot_z=sgn * 0.18,
        ))
    # Columella: the skin column between the nostrils.
    col_pts = [
        (0.0, skin_front(0.0, z_tip - 0.006) - 0.0026, z_tip - 0.006),
        (0.0, skin_front(0.0, z_base) - 0.0027, z_base),
        (0.0, skin_front(0.0, z_base - 0.003) - 0.0010, z_base - 0.003),
    ]
    parts.append(_tube(
        "columella", "nose", "skin", col_pts,
        [(0.0015, 0.0018), (0.0017, 0.0019), (0.0014, 0.0016)],
    ))
    return parts


# ---------------------------------------------------------------------------
# Lips: vermilion shells with cupid's bow, border ridge, mouth line
# ---------------------------------------------------------------------------


def _lip_shell(
    name: str,
    skin_front: SkinFront,
    z_mouth: float,
    variation: FaceVariation,
    *,
    upper: bool,
) -> MeshPart:
    cols, rows_n = 25, 8
    half_w = 0.0235 * variation.mouth_width
    full = variation.lip_fullness_upper if upper else variation.lip_fullness_lower
    bulge = (0.0036 if upper else 0.0042) * full
    rows: list[list[Vec]] = []
    for ri in range(rows_n):
        v = ri / (rows_n - 1)  # 0 = vermilion border, 1 = mouth line
        row: list[Vec] = []
        for c in range(cols):
            u = -1.0 + 2.0 * c / (cols - 1)
            corner = abs(u) ** 4
            if upper:
                # Cupid's bow: centre dip, twin peaks, corners falling.
                bow = (
                    -0.0017 * math.exp(-((u / 0.17) ** 2))
                    + 0.0012 * math.exp(-(((abs(u) - 0.35) / 0.19) ** 2))
                ) * variation.cupid_bow
                z_border = z_mouth + 0.0068 * full + bow - 0.0038 * corner
                z_line = z_mouth + 0.0006 - 0.0012 * corner
            else:
                z_border = z_mouth - 0.0088 * full + 0.0032 * corner
                z_line = z_mouth - 0.0006 - 0.0012 * corner
            z = z_border + (z_line - z_border) * v
            x = u * half_w * (1.0 - 0.05 * v * abs(u))
            belly = math.sin(math.pi * (0.12 + 0.76 * v)) ** 0.9
            across = max(0.0, 1.0 - u * u) ** 0.85
            ridge = 0.0006 * math.exp(-(((v - 0.10) / 0.10) ** 2)) * across
            # Commissure tuck: corners wrap back around the dental arch
            # instead of ending in square slab corners.
            y = (skin_front(abs(x), z) + 0.0012 - bulge * belly * across
                 - ridge + 0.0062 * corner)
            row.append((x, y, z))
        rows.append(row)
    return _closed_grid_shell(
        name, "mouth", "lips", rows,
        thickness=0.004, outward=(0.0, -1.0, 0.0),
    )


def lip_parts(
    skin_front: SkinFront,
    landmarks: Mapping[str, float],
    variation: FaceVariation,
) -> list[MeshPart]:
    """Upper/lower vermilion shells, border ridges and the mouth line.

    Lower lip carries more volume than the upper; the upper border
    traces a cupid's bow (centre dip, twin peaks); the mouth line is
    a recessed dark seam, not a tube sitting on the face.
    """
    z_mouth = float(landmarks["mouth"])
    half_w = 0.0235 * variation.mouth_width
    parts = [
        _lip_shell("lip_upper", skin_front, z_mouth, variation, upper=True),
        _lip_shell("lip_lower", skin_front, z_mouth, variation, upper=False),
    ]
    # Vermilion border ridges following the shell borders.
    for upper, label in ((True, "upper"), (False, "lower")):
        full = variation.lip_fullness_upper if upper else variation.lip_fullness_lower
        pts: list[Vec] = []
        radii: list[tuple[float, float]] = []
        for i in range(17):
            u = -1.0 + 2.0 * i / 16
            corner = abs(u) ** 4
            if upper:
                bow = (
                    -0.0017 * math.exp(-((u / 0.17) ** 2))
                    + 0.0012 * math.exp(-(((abs(u) - 0.35) / 0.19) ** 2))
                ) * variation.cupid_bow
                z = z_mouth + 0.0068 * full + bow - 0.0038 * corner
            else:
                z = z_mouth - 0.0088 * full + 0.0032 * corner
            x = u * half_w
            across = max(0.0, 1.0 - u * u) ** 0.38
            y = skin_front(abs(x), z) + 0.0004 - 0.0013 * across + 0.0062 * corner
            pts.append((x, y, z))
            taper = 0.35 + 0.65 * across
            radii.append((0.00035 * taper, 0.00030 * taper))
        parts.append(_tube(
            f"vermilion_border_{label}", "mouth",
            "white_roll" if upper else "vermilion_border", pts, radii,
        ))
    # Philtrum columns rising from the cupid peaks.
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        px = sgn * 0.0052 * variation.mouth_width
        pts = [
            (px, skin_front(abs(px), z_mouth + 0.008) - 0.0012, z_mouth + 0.008),
            (px * 0.92, skin_front(abs(px), z_mouth + 0.015) - 0.0008, z_mouth + 0.015),
        ]
        parts.append(_tube(
            f"philtrum_ridge_{side}", "mouth", "skin", pts,
            [(0.0011, 0.0010), (0.0009, 0.0008)],
        ))
    # Mouth line: recessed seam, corners tucking back.
    pts = []
    radii = []
    for i in range(17):
        u = -1.0 + 2.0 * i / 16
        x = u * half_w * 0.97
        z = z_mouth - 0.0011 * (abs(u) ** 3)
        y = skin_front(abs(x), z) - 0.0016 + 0.0062 * (u ** 4)
        pts.append((x, y, z))
        taper = 0.4 + 0.6 * math.sqrt(max(0.0, 1.0 - u * u))
        radii.append((0.00060 * taper, 0.00045 * taper))
    parts.append(_tube("mouth_line", "mouth", "mouth_line", pts, radii))
    # Dark oral cavity behind the seam: closed lips read as a shadow
    # line, never as lit teeth/geometry leaking between the shells.
    parts.append(_ellipsoid(
        "oral_cavity", "mouth", "mouth_line",
        (0.0, skin_front(0.0, z_mouth) + 0.009, z_mouth - 0.001),
        (half_w * 0.82, 0.007, 0.006),
    ))
    return parts


# ---------------------------------------------------------------------------
# Ears: pinna shell, helix, antihelix, concha, canal, tragus, lobe
# ---------------------------------------------------------------------------


def ear_parts(
    ear_anchor: Vec,
    side: str,
    variation: FaceVariation,
) -> list[MeshPart]:
    """One ear as reusable solids proud of the head side.

    Pinna shell with a curled rim, helix tube tracing the outer edge,
    antihelix ridge, shadowed concha bowl, dark ear canal, tragus
    bump and a soft lobe.  ``ear_protrusion`` swings the whole ear
    out from the skull; ``ear_size`` scales height/width together.
    """
    ax, ay, az = ear_anchor
    sgn = 1.0 if ax >= 0 else -1.0
    size = variation.ear_size
    height = 0.063 * size
    width = 0.033 * size  # front-to-back extent
    cz = az + 0.014
    cy = ay + 0.004
    # Embedded base inside the head side; outer surface stands proud.
    base_x = abs(ax) - 0.012
    stand = 0.0075 + 0.0070 * variation.ear_protrusion

    def outline_half_w(v: float) -> float:
        # v: 0 lobe bottom .. 1 top. Narrow lobe, wide upper third.
        shape = math.sin(math.pi * (0.10 + 0.82 * v)) ** 0.75
        return max(0.0045 * size, 0.5 * width * shape)

    cols, rows_n = 15, 17
    rows: list[list[Vec]] = []
    for ri in range(rows_n):
        v = ri / (rows_n - 1)
        z = cz + (v - 0.44) * height
        half_w = outline_half_w(v)
        # Top of the ear tilts slightly back, lobe slightly forward.
        y_centre = cy + (v - 0.45) * 0.010 * size
        row: list[Vec] = []
        for c in range(cols):
            u = -1.0 + 2.0 * c / (cols - 1)  # -1 front edge, +1 back edge
            y = y_centre + u * half_w
            # Bowl: centre recessed (concha), rim curling outward.
            rim = abs(u) ** 3
            bowl = -0.0045 * math.exp(-((u / 0.45) ** 2)) * math.sin(math.pi * v)
            x_out = base_x + stand * (0.45 + 0.55 * rim) + bowl
            # Flare: top and back edge stand off the skull, lobe hugs it
            # (Carbon helix-to-canal >8mm; flat paddles read as no ears).
            x_out += (0.004 + 0.005 * variation.ear_protrusion) * max(0.0, u)
            x_out += 0.004 * (v - 0.35)
            row.append((sgn * x_out, y, z))
        rows.append(row)
    parts: list[MeshPart] = [
        _closed_grid_shell(
            f"ear_pinna_{side}", "ear", "skin", rows,
            thickness=0.0035, outward=(sgn, 0.0, 0.0),
        )
    ]

    # Helix: tube around the teardrop outline, proudest part of the ear.
    helix_pts: list[Vec] = []
    helix_radii: list[tuple[float, float]] = []
    steps = 28
    for i in range(steps + 1):
        theta = 2.0 * math.pi * i / steps
        v = 0.5 + 0.5 * math.sin(theta)
        z = cz + (v - 0.44) * height
        y = cy + (v - 0.45) * 0.010 * size + math.cos(theta) * outline_half_w(v)
        x_out = (base_x + stand + 0.0018
                 + (0.004 + 0.005 * variation.ear_protrusion) * max(0.0, math.cos(theta))
                 + 0.004 * (v - 0.35))
        helix_pts.append((sgn * x_out, y, z))
        helix_radii.append((0.0020 * size, 0.0018 * size))
    parts.append(_tube(
        f"ear_helix_{side}", "ear", "skin", helix_pts, helix_radii,
        ref=(sgn, 0.0, 0.0), segments=8,
    ))

    # Antihelix: Y-shaped inner ridge (two forks merging to a stem).
    def ear_pt(u: float, v: float, lift: float) -> Vec:
        z = cz + (v - 0.44) * height
        y = cy + (v - 0.45) * 0.010 * size + u * outline_half_w(v)
        x_out = base_x + stand * 0.72 + lift + 0.004 * (v - 0.35)
        return (sgn * x_out, y, z)

    anti_pts = [
        ear_pt(0.42, 0.86, 0.0012),
        ear_pt(0.18, 0.74, 0.0016),
        ear_pt(0.10, 0.60, 0.0018),
        ear_pt(0.16, 0.44, 0.0016),
        ear_pt(0.30, 0.30, 0.0010),
    ]
    parts.append(_tube(
        f"ear_antihelix_{side}", "ear", "skin", anti_pts,
        [(0.0016 * size, 0.0014 * size)] * len(anti_pts),
        ref=(sgn, 0.0, 0.0), segments=8,
    ))
    fork_pts = [ear_pt(-0.30, 0.88, 0.0010), ear_pt(-0.02, 0.76, 0.0015), ear_pt(0.10, 0.60, 0.0018)]
    parts.append(_tube(
        f"ear_antihelix_fork_{side}", "ear", "skin", fork_pts,
        [(0.0014 * size, 0.0012 * size)] * len(fork_pts),
        ref=(sgn, 0.0, 0.0), segments=8,
    ))

    # Concha bowl shadow, canal opening, tragus, lobe.
    concha_c = ear_pt(-0.08, 0.50, -0.0012)
    parts.append(_ellipsoid(
        f"ear_concha_{side}", "ear", "ear_concha", concha_c,
        (0.0028, 0.0085 * size, 0.0105 * size),
    ))
    canal_c = ear_pt(-0.22, 0.52, 0.0006)
    parts.append(_ellipsoid(
        f"ear_canal_{side}", "ear", "nostril_interior", canal_c,
        (0.0022, 0.0034 * size, 0.0042 * size),
    ))
    tragus_c = ear_pt(-0.62, 0.48, 0.0018)
    parts.append(_ellipsoid(
        f"ear_tragus_{side}", "ear", "skin", tragus_c,
        (0.0030, 0.0042 * size, 0.0060 * size),
    ))
    lobe_c = (sgn * (base_x + stand * 0.55), cy - 0.002, cz - 0.44 * height - 0.001 * size)
    parts.append(_ellipsoid(
        f"ear_lobe_{side}", "ear", "skin", lobe_c,
        (0.0040, 0.0068 * size, 0.0078 * size),
    ))
    return parts


# ---------------------------------------------------------------------------
# Whole-face convenience
# ---------------------------------------------------------------------------


def face_detail_parts(
    anchors: Mapping[str, Any],
    landmarks: Mapping[str, float],
    skin_front: SkinFront,
    variation: FaceVariation,
    *,
    eye_l: Vec,
    eye_r: Vec,
    eye_radius: float,
) -> list[MeshPart]:
    """All new detail parts: both eyes, nose, lips, both ears."""
    parts: list[MeshPart] = []
    parts += eye_detail_parts(eye_l, eye_radius, "l", variation)
    parts += eye_detail_parts(eye_r, eye_radius, "r", variation)
    parts += nose_parts(skin_front, landmarks, variation)
    parts += lip_parts(skin_front, landmarks, variation)
    for side in ("l", "r"):
        anchor = anchors.get(f"ear_{side}")
        if anchor is not None:
            parts += ear_parts(
                (float(anchor[0]), float(anchor[1]), float(anchor[2])),
                side, variation,
            )
    return parts
