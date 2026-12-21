"""Neural skin / organ deformation engine for the Rattle human lane.

Gurvir, Dec 20, 2026: AI-generated ultra-realistic skins and organs
(ears, mouth, eyes) trained to move like real skin, the way the neural
cloth corrector was trained on cloth.

What this module is, honestly:

* A soft-tissue patch simulation (XPBD-style constraint projection) for
  face regions -- cheeks, lips/mouth, eyelids, brow, jaw, nose, and ears
  as stiff cartilage -- driven by FACS/ARKit expression weights, with
  anisotropic stiffness along relaxed skin tension lines (RSTL), strain
  stiffening, area/volume preservation, sliding limits, and compression
  wrinkles in the fine solver.
* A fine simulation used as ground-truth teacher, a coarse simulation for
  speed, and a learned MLP corrector ensemble (trained from scratch,
  stdlib backprop/Adam, deterministic) that predicts the fine-minus-coarse
  residual field in a smooth basis.  A ridge corrector is trained on the
  same data as the honest baseline; whichever wins on held-out
  expressions is the one ``select_corrector`` returns.
* Organ motion constraints: eyelid blink following the cornea with a
  sealing lid margin, lips deforming around teeth with a mouth-line seal,
  ear stiff-body micro-motion, nostril flare.
* An original procedural skin-map generator (pores, fine wrinkles aligned
  to tension lines, freckles, subsurface tint and roughness variation).
  The maps are generated data, labelled as such.  No external assets, no
  photoreal claim: Gurvir's eyes are the gate.

Coordinate convention matches ``human.py`` / ``human_face.py``: metres,
Z up, front is -Y, the figure's left is +X.  Python 3.11+ standard
library only, original code, no Blender/MakeHuman dependency.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = [
    "ExpressionDrivers",
    "FacePatch",
    "build_face_patch",
    "simulate_tissue",
    "TissueResult",
    "SkinCorrectorMLP",
    "SkinCorrectorRidge",
    "SkinCorrectorEnsemble",
    "collect_skin_samples",
    "bench_neural_skin",
    "select_corrector",
    "eyelid_blink_positions",
    "lip_seal_positions",
    "ear_micro_motion",
    "nostril_flare_positions",
    "NeuralSkinEngine",
    "deform_face_vertices",
    "generate_skin_maps",
    "SKIN_MAP_TIERS",
    "REGIONS",
]

Vec3 = tuple[float, float, float]
_ZERO: Vec3 = (0.0, 0.0, 0.0)

REGIONS = (
    "forehead", "brow", "eyelid", "cheek", "nose", "lips", "jaw", "ear",
)
# Region groups used by the residual basis (eyelid/brow share orbital
# mechanics; forehead is mostly wrinkle field).
_BASIS_REGIONS = ("forehead", "brow", "eyelid", "cheek", "nose", "lips", "jaw", "ear")

# Relaxed skin tension line direction per region, radians in the (x, z)
# plane.  Skin is stiffer along these lines and wrinkles fold across them.
RSTL_ANGLE = {
    "forehead": 0.0,          # horizontal forehead lines
    "brow": 0.15,
    "eyelid": 0.0,
    "cheek": -0.7,            # diagonal smile lines
    "nose": 1.35,             # near-vertical dorsum
    "lips": 0.0,              # horizontal vermilion
    "jaw": -0.35,
    "ear": 1.2,
}
# Relative tissue stiffness: ear cartilage and nose are stiff, lips and
# eyelids are soft, cheek fat is soft but volume-preserving.
REGION_STIFFNESS = {
    "forehead": 0.55, "brow": 0.6, "eyelid": 0.35, "cheek": 0.45,
    "nose": 0.85, "lips": 0.3, "jaw": 0.7, "ear": 0.95,
}
# How much of the muscle target displacement each region actually takes
# (anchoring to bone / cartilage).  Ears barely move.
REGION_MOBILITY = {
    "forehead": 0.35, "brow": 0.8, "eyelid": 1.0, "cheek": 0.85,
    "nose": 0.45, "lips": 1.0, "jaw": 0.9, "ear": 0.12,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


# ---------------------------------------------------------------------------
# Expression drivers (FACS/ARKit weights -> tissue drivers)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpressionDrivers:
    """Tissue-level drivers, each 0..1 unless noted.  Built from FACS."""

    blink: float = 0.0
    squint: float = 0.0
    smile: float = 0.0
    frown: float = 0.0
    jaw_open: float = 0.0
    lip_purse: float = 0.0
    lip_press: float = 0.0
    brow_raise: float = 0.0
    brow_lower: float = 0.0
    cheek_puff: float = 0.0
    nostril_flare: float = 0.0
    sneer: float = 0.0

    def clamped(self) -> "ExpressionDrivers":
        return ExpressionDrivers(**{
            name: _clamp(float(getattr(self, name)), 0.0, 1.0)
            for name in self.__dataclass_fields__
        })

    def as_vector(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, n)) for n in self.__dataclass_fields__)

    @classmethod
    def from_facs(cls, weights: Mapping[str, float]) -> "ExpressionDrivers":
        """Map ARKit/FACS blendshape weights (rigging.FACS_52_NAMES)."""
        def g(*names: str) -> float:
            vals = [float(weights.get(n, 0.0)) for n in names]
            return _clamp(statistics.fmean(vals) if vals else 0.0, 0.0, 1.0)

        return cls(
            blink=g("eyeBlinkLeft", "eyeBlinkRight"),
            squint=g("eyeSquintLeft", "eyeSquintRight", "cheekSquintLeft", "cheekSquintRight"),
            smile=g("mouthSmileLeft", "mouthSmileRight"),
            frown=g("mouthFrownLeft", "mouthFrownRight"),
            jaw_open=g("jawOpen"),
            lip_purse=g("mouthPucker", "mouthFunnel"),
            lip_press=g("mouthPressLeft", "mouthPressRight", "mouthClose"),
            brow_raise=g("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
            brow_lower=g("browDownLeft", "browDownRight"),
            cheek_puff=g("cheekPuff"),
            nostril_flare=g("noseSneerLeft", "noseSneerRight"),
            sneer=g("noseSneerLeft", "noseSneerRight", "mouthUpperUpLeft", "mouthUpperUpRight"),
        ).clamped()


DRIVER_NAMES = tuple(ExpressionDrivers.__dataclass_fields__)


# ---------------------------------------------------------------------------
# Face tissue patch
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FacePatch:
    """Parametric face patch: grid over (u, v) in [-1, 1] x [-1, 1].

    u runs ear-to-ear, v runs chin-to-forehead.  Rest positions sit on a
    curved face surface (front -Y).  The same parametric domain at two
    resolutions gives the coarse solver and the fine teacher, so residual
    fields compare at shared (u, v) sample points.
    """

    nx: int
    ny: int
    rest: tuple[Vec3, ...]
    uv: tuple[tuple[float, float], ...]
    regions: tuple[str, ...]
    edges: tuple[tuple[int, int, float], ...]  # (i, j, rest length)
    quads: tuple[tuple[int, int, int, int], ...]

    def index(self, ix: int, iy: int) -> int:
        return iy * self.nx + ix


def _region_at(u: float, v: float) -> str:
    au = abs(u)
    if au > 0.86 and -0.25 < v < 0.45:
        return "ear"
    if v > 0.72:
        return "forehead"
    if v > 0.52:
        return "brow" if au > 0.18 else "forehead"
    if v > 0.28:
        if 0.22 < au < 0.78:
            return "eyelid"
        return "nose" if au <= 0.22 else "cheek"
    if v > -0.05:
        return "nose" if au < 0.24 else "cheek"
    if v > -0.42:
        if au < 0.52:
            return "lips"
        return "cheek"
    return "jaw"


def _rest_position(u: float, v: float) -> Vec3:
    x = 0.085 * u
    z = 0.105 * v
    # Face curvature: centre proud (-Y), sides and chin/forehead recede.
    y = -0.030 * (1.0 - u * u) - 0.012 * (1.0 - v * v)
    # Nose bridge/tip bump, lip mound, brow ridge: smooth gaussians.
    y -= 0.020 * math.exp(-((u / 0.16) ** 2 + ((v - 0.02) / 0.30) ** 2))
    y -= 0.008 * math.exp(-((u / 0.42) ** 2 + ((v + 0.24) / 0.16) ** 2))
    y -= 0.005 * math.exp(-(((abs(u) - 0.45) / 0.30) ** 2 + ((v - 0.58) / 0.12) ** 2))
    # Ears sit back and out.
    if abs(u) > 0.86:
        y += 0.018 * (abs(u) - 0.86) / 0.14
    return (x, y, z)


def build_face_patch(nx: int = 13, ny: int = 17) -> FacePatch:
    if nx < 5 or ny < 5:
        raise ValueError("patch resolution too low")
    rest: list[Vec3] = []
    uv: list[tuple[float, float]] = []
    regions: list[str] = []
    for iy in range(ny):
        v = -1.0 + 2.0 * iy / (ny - 1)
        for ix in range(nx):
            u = -1.0 + 2.0 * ix / (nx - 1)
            uv.append((u, v))
            rest.append(_rest_position(u, v))
            regions.append(_region_at(u, v))
    edges: list[tuple[int, int, float]] = []
    quads: list[tuple[int, int, int, int]] = []

    def idx(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny):
        for ix in range(nx):
            if ix + 1 < nx:
                i, j = idx(ix, iy), idx(ix + 1, iy)
                edges.append((i, j, _norm(_sub(rest[i], rest[j]))))
            if iy + 1 < ny:
                i, j = idx(ix, iy), idx(ix, iy + 1)
                edges.append((i, j, _norm(_sub(rest[i], rest[j]))))
            if ix + 1 < nx and iy + 1 < ny:
                quads.append((idx(ix, iy), idx(ix + 1, iy),
                              idx(ix + 1, iy + 1), idx(ix, iy + 1)))
    return FacePatch(nx, ny, tuple(rest), tuple(uv), tuple(regions),
                     tuple(edges), tuple(quads))


def _muscle_target(u: float, v: float, region: str,
                   d: ExpressionDrivers) -> Vec3:
    """Analytic muscle-driven target displacement for one patch vertex.

    This is the *driver* field; the XPBD projection then makes it behave
    like tissue (incompressible-ish, anisotropic, sliding-limited) instead
    of a raw blendshape.
    """
    side = 1.0 if u >= 0 else -1.0
    au = abs(u)
    dx = dy = dz = 0.0
    # Smile: mouth corners up/out, cheeks lift, nasolabial fold deepens.
    corner = math.exp(-(((au - 0.48) / 0.28) ** 2 + ((v + 0.24) / 0.22) ** 2))
    dz += 0.016 * d.smile * corner
    dx += side * 0.010 * d.smile * corner
    cheek_lift = math.exp(-(((au - 0.55) / 0.35) ** 2 + ((v - 0.05) / 0.35) ** 2))
    dz += 0.008 * d.smile * cheek_lift
    dy += 0.004 * d.smile * math.exp(-(((au - 0.30) / 0.16) ** 2 + ((v + 0.05) / 0.30) ** 2))
    # Frown: corners down, chin boss up.
    dz -= 0.012 * d.frown * corner
    dz += 0.005 * d.frown * math.exp(-((u / 0.3) ** 2 + ((v + 0.62) / 0.2) ** 2))
    # Jaw open: lower face rotates down/back about the jaw hinge, lips part.
    jaw_w = _clamp((-v - 0.05) / 0.75, 0.0, 1.0) ** 1.4
    dz -= 0.034 * d.jaw_open * jaw_w
    dy += 0.010 * d.jaw_open * jaw_w
    if region == "lips":
        dz -= 0.010 * d.jaw_open * (1.0 if v < -0.24 else 0.25)
    # Lip purse: lips forward (-Y) and toward centre, mouth narrows.
    lip_w = math.exp(-((u / 0.5) ** 2 + ((v + 0.24) / 0.18) ** 2))
    dy -= 0.014 * d.lip_purse * lip_w
    dx -= side * 0.012 * d.lip_purse * lip_w * au
    # Lip press: lips flatten against teeth, mouth line seals.
    dy += 0.005 * d.lip_press * lip_w
    dz += (0.004 if v < -0.24 else -0.004) * d.lip_press * lip_w
    # Blink: upper lid travels down over the globe, lower lid rises a
    # little; squint adds cheek push-up.
    lid_w = math.exp(-(((au - 0.48) / 0.30) ** 2 + ((v - 0.40) / 0.16) ** 2))
    if region == "eyelid":
        # Upper lid (v above eye centre) travels down; lower lid rises a
        # little to meet it.
        if v >= 0.36:
            dz -= 0.017 * d.blink * lid_w
        else:
            dz += 0.002 * d.blink * lid_w
        dy -= 0.003 * d.blink * lid_w
    dz += 0.006 * d.squint * cheek_lift
    dz -= 0.004 * d.squint * lid_w
    # Brows raise/lower, forehead skin follows less (anchored).
    brow_w = math.exp(-(((au - 0.45) / 0.38) ** 2 + ((v - 0.60) / 0.18) ** 2))
    dz += 0.012 * d.brow_raise * brow_w
    dz -= 0.010 * d.brow_lower * brow_w
    dx -= side * 0.005 * d.brow_lower * brow_w * (1.0 - au)
    # Cheek puff: cheeks balloon forward, lips seal against pressure.
    dy -= 0.016 * d.cheek_puff * cheek_lift
    # Nostril flare / sneer: alae out and up, upper lip lifts.
    ala_w = math.exp(-(((au - 0.20) / 0.14) ** 2 + ((v + 0.02) / 0.16) ** 2))
    dx += side * 0.006 * d.nostril_flare * ala_w
    dz += 0.004 * d.nostril_flare * ala_w
    dz += 0.007 * d.sneer * math.exp(-((u / 0.45) ** 2 + ((v + 0.10) / 0.16) ** 2))
    mob = REGION_MOBILITY[region]
    return (dx * mob, dy * mob, dz * mob)


@dataclass
class TissueResult:
    positions: tuple[Vec3, ...]
    displacements: tuple[Vec3, ...]
    regions: tuple[str, ...]
    mean_abs_strain: float
    max_abs_strain: float
    area_ratio_mean: float      # 1.0 = perfect area preservation
    volume_proxy: float         # area x thickness-compensation proxy
    max_sliding_m: float
    quality: str
    iterations: int


def _quad_area(p: Sequence[Vec3], q: tuple[int, int, int, int]) -> float:
    a, b, c, dd = (p[i] for i in q)
    def tri(x: Vec3, y: Vec3, z: Vec3) -> float:
        ux, uy, uz = _sub(y, x)
        vx, vy, vz = _sub(z, x)
        cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
    return tri(a, b, c) + tri(a, c, dd)


def simulate_tissue(patch: FacePatch, drivers: ExpressionDrivers,
                    *, quality: str = "fine") -> TissueResult:
    """XPBD-style tissue projection.

    ``fine``: many iterations, strain stiffening, area preservation,
    compression wrinkles, tight sliding limit.  ``coarse``: few
    iterations, linear springs, no wrinkles -- fast and visibly wrong in
    exactly the ways the learned corrector must fix, mirroring the cloth
    coarse/fine split.
    """
    if quality not in ("fine", "coarse"):
        raise ValueError("quality must be 'fine' or 'coarse'")
    d = drivers.clamped()
    fine = quality == "fine"
    iterations = 36 if fine else 6
    n = len(patch.rest)
    targets = [
        _add(patch.rest[i], _muscle_target(patch.uv[i][0], patch.uv[i][1],
                                           patch.regions[i], d))
        for i in range(n)
    ]
    # Flat coordinate arrays: the projection loop is the hot path.
    px = [patch.rest[i][0] + 0.85 * (targets[i][0] - patch.rest[i][0]) for i in range(n)]
    py = [patch.rest[i][1] + 0.85 * (targets[i][1] - patch.rest[i][1]) for i in range(n)]
    pz = [patch.rest[i][2] + 0.85 * (targets[i][2] - patch.rest[i][2]) for i in range(n)]
    tx = [t[0] for t in targets]; ty = [t[1] for t in targets]; tz = [t[2] for t in targets]
    rest_areas = [_quad_area(list(patch.rest), q) for q in patch.quads]
    slide_limit = 0.010 if fine else 0.030
    strain_limit = 0.45 if fine else 0.80
    # Precompute per-edge anisotropic stiffness and mobility weights.
    edge_data = []
    for i, j, rest_len in patch.edges:
        region = patch.regions[i]
        dx = patch.rest[j][0] - patch.rest[i][0]
        dz = patch.rest[j][2] - patch.rest[i][2]
        length = math.hypot(dx, dz) or 1e-12
        ang = RSTL_ANGLE[region]
        align = abs(dx / length * math.cos(ang) + dz / length * math.sin(ang))
        stiff = REGION_STIFFNESS[region] * (0.55 + 0.45 * align)
        edge_data.append((i, j, rest_len, stiff,
                          REGION_MOBILITY[patch.regions[i]],
                          REGION_MOBILITY[patch.regions[j]]))
    anchor_k = [0.10 + 0.35 * (1.0 - REGION_MOBILITY[r]) for r in patch.regions]

    for iteration in range(iterations):
        for i, j, rest_len, stiff, wi, wj in edge_data:
            dx = px[j] - px[i]; dy = py[j] - py[i]; dz = pz[j] - pz[i]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-12
            strain = (dist - rest_len) / rest_len
            s = stiff
            if fine:
                if strain > 0.12 or strain < -0.12:
                    s *= min(4.0, 1.0 + 24.0 * (abs(strain) - 0.12) ** 1.5)
                if strain < -0.06:
                    s *= 0.35  # compression buckles into wrinkles
            eff = strain
            if eff > strain_limit:
                eff = strain_limit
            elif eff < -strain_limit:
                eff = -strain_limit
            # Move each endpoint half the length error, scaled by stiffness.
            f = _clamp(0.5 * s * eff * rest_len / dist, -0.5, 0.5)
            cx, cy, cz = dx * f, dy * f, dz * f
            px[i] += cx * wi; py[i] += cy * wi; pz[i] += cz * wi
            px[j] -= cx * wj; py[j] -= cy * wj; pz[j] -= cz * wj
        if fine and iteration % 6 == 5:
            # Area preservation per quad (incompressible tissue proxy).
            pos_now = list(zip(px, py, pz))
            for q, rest_area in zip(patch.quads, rest_areas):
                if rest_area <= 1e-12:
                    continue
                ratio = _quad_area(pos_now, q) / rest_area
                if abs(ratio - 1.0) < 0.02:
                    continue
                cx = (px[q[0]] + px[q[1]] + px[q[2]] + px[q[3]]) / 4.0
                cy = (py[q[0]] + py[q[1]] + py[q[2]] + py[q[3]]) / 4.0
                cz = (pz[q[0]] + pz[q[1]] + pz[q[2]] + pz[q[3]]) / 4.0
                push = _clamp(0.18 * (1.0 - math.sqrt(ratio)), -0.06, 0.06)
                for k in q:
                    px[k] += (px[k] - cx) * push
                    py[k] += (py[k] - cy) * push
                    pz[k] += (pz[k] - cz) * push
        for i in range(n):
            k = anchor_k[i]
            px[i] += (tx[i] - px[i]) * k
            py[i] += (ty[i] - py[i]) * k
            pz[i] += (tz[i] - pz[i]) * k
            drift_x = px[i] - tx[i]
            drift_z = pz[i] - tz[i]
            drift = math.hypot(drift_x, drift_z)
            if drift > slide_limit:
                s = slide_limit / drift
                px[i] = tx[i] + drift_x * s
                pz[i] = tz[i] + drift_z * s

    if fine:
        drive = (0.7 * d.brow_raise + 0.8 * d.brow_lower + 0.6 * d.smile
                 + 0.5 * d.squint + 0.6 * d.sneer + 0.4 * d.frown)
        for i in range(n):
            region = patch.regions[i]
            if region not in ("forehead", "brow", "cheek", "nose"):
                continue
            u, v = patch.uv[i]
            ang = RSTL_ANGLE[region]
            across = -math.sin(ang) * u + math.cos(ang) * v
            amp = 0.0011 * drive * REGION_MOBILITY[region]
            fold = math.sin(across * 46.0) + 0.5 * math.sin(across * 97.0 + 1.3)
            py[i] -= amp * fold

    pos = list(zip(px, py, pz))
    strains = [abs(math.dist(pos[j], pos[i]) - rest_len) / rest_len
               for i, j, rest_len in patch.edges]
    areas = [_quad_area(pos, q) / ra for q, ra in zip(patch.quads, rest_areas)
             if ra > 1e-12]
    area_mean = statistics.fmean(areas) if areas else 1.0
    thickness = 1.0 / math.sqrt(max(area_mean, 1e-6))
    volume_proxy = area_mean * _clamp(thickness, 0.8, 1.25)
    sliding = max((math.hypot(px[i] - tx[i], pz[i] - tz[i])
                   for i in range(n)), default=0.0)
    return TissueResult(
        positions=tuple(pos),
        displacements=tuple(_sub(pos[i], patch.rest[i]) for i in range(n)),
        regions=patch.regions,
        mean_abs_strain=statistics.fmean(strains) if strains else 0.0,
        max_abs_strain=max(strains) if strains else 0.0,
        area_ratio_mean=area_mean,
        volume_proxy=volume_proxy,
        max_sliding_m=sliding,
        quality=quality,
        iterations=iterations,
    )


# ---------------------------------------------------------------------------
# Residual basis + correctors (MLP ensemble vs ridge, honest comparison)
# ---------------------------------------------------------------------------

def _basis_matrix(patch: FacePatch) -> list[list[float]]:
    """Smooth residual basis: per-region mean modes + linear u/v modes.

    Columns: for each basis region, x/y/z indicator; then u and v linear
    modes per axis.  8*3 + 2*3 = 30 modes over 3*verts outputs, stored as
    per-vertex rows of (mode, axis) contributions flattened by axis blocks.
    """
    cols: list[list[Vec3]] = []
    for region in _BASIS_REGIONS:
        for axis in range(3):
            col = []
            for r in patch.regions:
                vec = [0.0, 0.0, 0.0]
                if r == region:
                    vec[axis] = 1.0
                col.append((vec[0], vec[1], vec[2]))
            cols.append(col)
    for coord in (0, 1):
        for axis in range(3):
            col = []
            for uv in patch.uv:
                vec = [0.0, 0.0, 0.0]
                vec[axis] = uv[coord]
                col.append((vec[0], vec[1], vec[2]))
            cols.append(col)
    # Wrinkle mode: normal-direction fold field on forehead/brow/cheek.
    col = []
    for i, region in enumerate(patch.regions):
        u, v = patch.uv[i]
        ang = RSTL_ANGLE[region]
        across = -math.sin(ang) * u + math.cos(ang) * v
        amp = math.sin(across * 46.0) if region in ("forehead", "brow", "cheek", "nose") else 0.0
        col.append((0.0, -amp, 0.0))
    cols.append(col)
    return cols  # type: ignore[return-value]


BASIS_DIM = len(_BASIS_REGIONS) * 3 + 7


def _project_residual(basis: list[list[Vec3]], residual: Sequence[Vec3],
                      ridge: float = 1e-5) -> list[float]:
    """Least-squares coefficients of residual field in the basis."""
    m = len(basis)
    gram = [[0.0] * m for _ in range(m)]
    rhs = [0.0] * m
    for a in range(m):
        ba = basis[a]
        rhs[a] = sum(ba[i][0] * residual[i][0] + ba[i][1] * residual[i][1]
                     + ba[i][2] * residual[i][2] for i in range(len(residual)))
        for b in range(a, m):
            bb = basis[b]
            val = sum(ba[i][0] * bb[i][0] + ba[i][1] * bb[i][1]
                      + ba[i][2] * bb[i][2] for i in range(len(residual)))
            gram[a][b] = val
            gram[b][a] = val
    for a in range(m):
        gram[a][a] += ridge
    return _solve_linear(gram, rhs)


def _reconstruct(basis: list[list[Vec3]], coeffs: Sequence[float]) -> list[Vec3]:
    out = [[0.0, 0.0, 0.0] for _ in range(len(basis[0]))]
    for c, col in zip(coeffs, basis):
        if c == 0.0:
            continue
        for i, vec in enumerate(col):
            out[i][0] += c * vec[0]
            out[i][1] += c * vec[1]
            out[i][2] += c * vec[2]
    return [(v[0], v[1], v[2]) for v in out]


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ValueError("singular system; increase ridge")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    out = [0.0] * n
    for row in range(n - 1, -1, -1):
        out[row] = (aug[row][n] - sum(aug[row][k] * out[k]
                                      for k in range(row + 1, n))) / aug[row][row]
    return out


def _features(drivers: ExpressionDrivers, coarse: TissueResult) -> tuple[float, ...]:
    disp = coarse.displacements
    def region_mean(region: str, axis: int) -> float:
        vals = [disp[i][axis] for i, r in enumerate(coarse.regions) if r == region]
        return statistics.fmean(vals) if vals else 0.0
    return drivers.as_vector() + (
        coarse.mean_abs_strain, coarse.max_abs_strain,
        statistics.fmean(_norm(v) for v in disp),
        region_mean("cheek", 1), region_mean("lips", 2),
        region_mean("eyelid", 2), region_mean("jaw", 2),
        region_mean("brow", 2),
    )


FEATURE_DIM = len(DRIVER_NAMES) + 8


@dataclass
class SkinSample:
    features: tuple[float, ...]
    coeffs: tuple[float, ...]       # residual basis coefficients (metres)
    drivers: ExpressionDrivers


def _sample_expressions(count: int, seed: int) -> list[ExpressionDrivers]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        # Structured randomness: pick 2-5 active drivers, rest near zero,
        # like real expressions rather than uniform noise.
        vals = {name: 0.0 for name in DRIVER_NAMES}
        for name in rng.sample(DRIVER_NAMES, rng.randint(2, 5)):
            vals[name] = rng.random() ** 0.8
        out.append(ExpressionDrivers(**vals).clamped())
    return out


def collect_skin_samples(expressions: Sequence[ExpressionDrivers],
                         coarse_patch: FacePatch, fine_patch: FacePatch,
                         ) -> list[SkinSample]:
    """Fine teacher minus coarse, projected into the residual basis.

    Fine and coarse patches share the parametric domain; fine positions
    are sampled at coarse (u, v) points by bilinear interpolation.
    """
    basis = _basis_matrix(coarse_patch)
    samples = []
    for drivers in expressions:
        coarse = simulate_tissue(coarse_patch, drivers, quality="coarse")
        fine = simulate_tissue(fine_patch, drivers, quality="fine")
        residual = []
        for i, (u, v) in enumerate(coarse_patch.uv):
            fine_pos = _sample_patch(fine_patch, fine.positions, u, v)
            residual.append(_sub(fine_pos, coarse.positions[i]))
        coeffs = _project_residual(basis, residual)
        samples.append(SkinSample(_features(drivers, coarse),
                                  tuple(coeffs), drivers))
    return samples


def _sample_patch(patch: FacePatch, positions: Sequence[Vec3],
                  u: float, v: float) -> Vec3:
    fx = _clamp((u + 1.0) / 2.0 * (patch.nx - 1), 0.0, patch.nx - 1.001)
    fy = _clamp((v + 1.0) / 2.0 * (patch.ny - 1), 0.0, patch.ny - 1.001)
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    def p(a: int, b: int) -> Vec3:
        return positions[patch.index(a, b)]
    top = _add(_scale(p(ix, iy), 1 - tx), _scale(p(ix + 1, iy), tx))
    bot = _add(_scale(p(ix, iy + 1), 1 - tx), _scale(p(ix + 1, iy + 1), tx))
    return _add(_scale(top, 1 - ty), _scale(bot, ty))


class _Standardizer:
    def __init__(self, rows: Sequence[Sequence[float]]) -> None:
        dim = len(rows[0])
        self.mean = tuple(statistics.fmean(r[i] for r in rows) for i in range(dim))
        self.std = tuple(
            max(statistics.pstdev([r[i] for r in rows]) if len(rows) > 1 else 0.0, 1e-9)
            for i in range(dim))

    def apply(self, row: Sequence[float]) -> list[float]:
        return [_clamp((row[i] - self.mean[i]) / self.std[i], -8.0, 8.0)
                for i in range(len(row))]

    def invert(self, row: Sequence[float]) -> list[float]:
        return [row[i] * self.std[i] + self.mean[i] for i in range(len(row))]


class SkinCorrectorRidge:
    """Multi-output ridge baseline.  Kept as a real path: if it wins
    held-out, ``select_corrector`` ships it instead of the MLP."""

    kind = "neural_skin_ridge"
    is_neural_network = False

    def __init__(self) -> None:
        self.weights: list[list[float]] = []
        self.x_std: _Standardizer | None = None
        self.y_std: _Standardizer | None = None
        self.sample_count = 0

    @classmethod
    def fit(cls, samples: Sequence[SkinSample], *, ridge: float = 1e-3
            ) -> "SkinCorrectorRidge":
        if not samples:
            raise ValueError("samples must be non-empty")
        net = cls()
        net.sample_count = len(samples)
        net.x_std = _Standardizer([s.features for s in samples])
        net.y_std = _Standardizer([s.coeffs for s in samples])
        xs = [net.x_std.apply(s.features) + [1.0] for s in samples]
        ys = [net.y_std.apply(s.coeffs) for s in samples]
        dim = len(xs[0])
        gram = [[sum(xs[k][i] * xs[k][j] for k in range(len(xs)))
                 for j in range(dim)] for i in range(dim)]
        for i in range(dim - 1):
            gram[i][i] += ridge
        net.weights = []
        for axis in range(len(ys[0])):
            rhs = [sum(xs[k][i] * ys[k][axis] for k in range(len(xs)))
                   for i in range(dim)]
            net.weights.append(_solve_linear([r[:] for r in gram], rhs))
        return net

    def predict(self, features: Sequence[float]) -> list[float]:
        if not self.weights or self.x_std is None or self.y_std is None:
            raise ValueError("corrector is not fitted")
        x = self.x_std.apply(features) + [1.0]
        raw = [sum(w[i] * x[i] for i in range(len(x))) for w in self.weights]
        return self.y_std.invert(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "weights": self.weights,
                "x_mean": list(self.x_std.mean), "x_std": list(self.x_std.std),
                "y_mean": list(self.y_std.mean), "y_std": list(self.y_std.std),
                "sample_count": self.sample_count}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SkinCorrectorRidge":
        if data.get("kind") != cls.kind:
            raise ValueError("not a serialized SkinCorrectorRidge")
        net = cls()
        net.weights = [[float(v) for v in row] for row in data["weights"]]
        for attr, mk, sk in (("x_std", "x_mean", "x_std"),
                             ("y_std", "y_mean", "y_std")):
            std = _Standardizer.__new__(_Standardizer)
            std.mean = tuple(float(v) for v in data[mk])
            std.std = tuple(float(v) for v in data[sk])
            setattr(net, attr, std)
        net.sample_count = int(data.get("sample_count", 0))
        return net


class SkinCorrectorMLP:
    """MLP residual corrector: standardized features -> tanh hidden ->
    residual basis coefficients.  Adam backprop, stdlib, deterministic."""

    kind = "neural_skin_mlp"
    is_neural_network = True

    def __init__(self) -> None:
        self.w1: list[list[float]] = []
        self.b1: list[float] = []
        self.w2: list[list[float]] = []
        self.b2: list[float] = []
        self.x_std: _Standardizer | None = None
        self.y_std: _Standardizer | None = None
        self.sample_count = 0
        self.initial_loss = 0.0
        self.final_loss = 0.0
        self.epochs = 0
        self.seed = 0

    @property
    def parameter_count(self) -> int:
        return (sum(len(r) for r in self.w1) + len(self.b1)
                + sum(len(r) for r in self.w2) + len(self.b2))

    @classmethod
    def fit(cls, samples: Sequence[SkinSample], *, hidden: int = 24,
            epochs: int = 250, learning_rate: float = 0.012,
            weight_decay: float = 0.0002, seed: int = 20261220,
            ) -> "SkinCorrectorMLP":
        if not samples:
            raise ValueError("samples must be non-empty")
        net = cls()
        net.sample_count = len(samples)
        net.epochs = epochs
        net.seed = seed
        net.x_std = _Standardizer([s.features for s in samples])
        net.y_std = _Standardizer([s.coeffs for s in samples])
        xs = [net.x_std.apply(s.features) for s in samples]
        ys = [net.y_std.apply(s.coeffs) for s in samples]
        in_dim, out_dim = len(xs[0]), len(ys[0])
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / (in_dim + hidden))
        s2 = math.sqrt(2.0 / (hidden + out_dim))
        net.w1 = [[rng.gauss(0.0, s1) for _ in range(in_dim)] for _ in range(hidden)]
        net.b1 = [0.0] * hidden
        net.w2 = [[rng.gauss(0.0, s2) for _ in range(hidden)] for _ in range(out_dim)]
        net.b2 = [0.0] * out_dim

        def forward(x: list[float]) -> tuple[list[float], list[float]]:
            h = [math.tanh(net.b1[o] + sum(net.w1[o][i] * x[i]
                                           for i in range(in_dim)))
                 for o in range(hidden)]
            out = [net.b2[o] + sum(net.w2[o][i] * h[i] for i in range(hidden))
                   for o in range(out_dim)]
            return h, out

        def loss() -> float:
            total = 0.0
            for x, y in zip(xs, ys):
                _, out = forward(x)
                total += sum((out[a] - y[a]) ** 2 for a in range(out_dim))
            return total / len(xs)

        net.initial_loss = loss()
        # Adam state.
        mw1 = [[0.0] * in_dim for _ in range(hidden)]
        vw1 = [[0.0] * in_dim for _ in range(hidden)]
        mb1 = [0.0] * hidden; vb1 = [0.0] * hidden
        mw2 = [[0.0] * hidden for _ in range(out_dim)]
        vw2 = [[0.0] * hidden for _ in range(out_dim)]
        mb2 = [0.0] * out_dim; vb2 = [0.0] * out_dim
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        n = len(xs)
        for epoch in range(epochs):
            lr = learning_rate * (0.1 + 0.9 * 0.5
                                  * (1.0 + math.cos(math.pi * epoch / epochs)))
            gw1 = [[0.0] * in_dim for _ in range(hidden)]
            gb1 = [0.0] * hidden
            gw2 = [[0.0] * hidden for _ in range(out_dim)]
            gb2 = [0.0] * out_dim
            for x, y in zip(xs, ys):
                h, out = forward(x)
                delta = [2.0 * (out[a] - y[a]) / n for a in range(out_dim)]
                for o in range(out_dim):
                    gb2[o] += delta[o]
                    row = gw2[o]
                    do = delta[o]
                    for i in range(hidden):
                        row[i] += do * h[i]
                dh = [sum(net.w2[o][i] * delta[o] for o in range(out_dim))
                      * (1.0 - h[i] * h[i]) for i in range(hidden)]
                for o in range(hidden):
                    gb1[o] += dh[o]
                    row = gw1[o]
                    do = dh[o]
                    for i in range(in_dim):
                        row[i] += do * x[i]
            step = epoch + 1
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step

            for param, grad, m, v in ((net.w1, gw1, mw1, vw1),
                                      (net.w2, gw2, mw2, vw2)):
                for o in range(len(param)):
                    prow, grow, mrow, vrow = param[o], grad[o], m[o], v[o]
                    for i in range(len(prow)):
                        g = grow[i] + 2.0 * weight_decay * prow[i]
                        mrow[i] = beta1 * mrow[i] + (1 - beta1) * g
                        vrow[i] = beta2 * vrow[i] + (1 - beta2) * g * g
                        prow[i] -= lr * (mrow[i] / bc1) / (math.sqrt(vrow[i] / bc2) + eps)
            for param, grad, m, v in ((net.b1, gb1, mb1, vb1),
                                      (net.b2, gb2, mb2, vb2)):
                for i in range(len(param)):
                    g = grad[i]
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g * g
                    param[i] -= lr * (m[i] / bc1) / (math.sqrt(v[i] / bc2) + eps)
        net.final_loss = loss()
        return net

    def predict(self, features: Sequence[float]) -> list[float]:
        if not self.w1 or self.x_std is None or self.y_std is None:
            raise ValueError("corrector is not fitted")
        x = self.x_std.apply(features)
        h = [math.tanh(self.b1[o] + sum(self.w1[o][i] * x[i]
                                        for i in range(len(x))))
             for o in range(len(self.b1))]
        raw = [self.b2[o] + sum(self.w2[o][i] * h[i] for i in range(len(h)))
               for o in range(len(self.b2))]
        return self.y_std.invert(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "w1": self.w1, "b1": self.b1,
                "w2": self.w2, "b2": self.b2,
                "x_mean": list(self.x_std.mean), "x_std": list(self.x_std.std),
                "y_mean": list(self.y_std.mean), "y_std": list(self.y_std.std),
                "sample_count": self.sample_count, "epochs": self.epochs,
                "seed": self.seed, "initial_loss": self.initial_loss,
                "final_loss": self.final_loss}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SkinCorrectorMLP":
        if data.get("kind") != cls.kind:
            raise ValueError("not a serialized SkinCorrectorMLP")
        net = cls()
        net.w1 = [[float(v) for v in r] for r in data["w1"]]
        net.b1 = [float(v) for v in data["b1"]]
        net.w2 = [[float(v) for v in r] for r in data["w2"]]
        net.b2 = [float(v) for v in data["b2"]]
        for attr, mk, sk in (("x_std", "x_mean", "x_std"),
                             ("y_std", "y_mean", "y_std")):
            std = _Standardizer.__new__(_Standardizer)
            std.mean = tuple(float(v) for v in data[mk])
            std.std = tuple(float(v) for v in data[sk])
            setattr(net, attr, std)
        net.sample_count = int(data.get("sample_count", 0))
        net.epochs = int(data.get("epochs", 0))
        net.seed = int(data.get("seed", 0))
        return net


class SkinCorrectorEnsemble:
    """Bagged MLP ensemble, same variance-reduction trick as cloth."""

    kind = "neural_skin_mlp_ensemble"
    is_neural_network = True

    def __init__(self) -> None:
        self.members: list[SkinCorrectorMLP] = []
        self.sample_count = 0
        self.seed = 0

    @property
    def parameter_count(self) -> int:
        return sum(m.parameter_count for m in self.members)

    @classmethod
    def fit(cls, samples: Sequence[SkinSample], *, members: int = 3,
            seed: int = 20261220, **kwargs: Any) -> "SkinCorrectorEnsemble":
        if members < 1:
            raise ValueError("members must be >= 1")
        ens = cls()
        ens.sample_count = len(samples)
        ens.seed = seed
        for k in range(members):
            rng = random.Random(seed + 7919 * k)
            bag = list(samples) if k == 0 else [
                samples[rng.randrange(len(samples))] for _ in range(len(samples))]
            ens.members.append(SkinCorrectorMLP.fit(
                bag, seed=seed + 104729 * k, **kwargs))
        return ens

    def predict(self, features: Sequence[float]) -> list[float]:
        if not self.members:
            raise ValueError("corrector is not fitted")
        preds = [m.predict(features) for m in self.members]
        return [statistics.fmean(p[a] for p in preds)
                for a in range(len(preds[0]))]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "seed": self.seed,
                "sample_count": self.sample_count,
                "members": [m.to_dict() for m in self.members]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SkinCorrectorEnsemble":
        if data.get("kind") != cls.kind:
            raise ValueError("not a serialized SkinCorrectorEnsemble")
        ens = cls()
        ens.members = [SkinCorrectorMLP.from_dict(m) for m in data["members"]]
        ens.seed = int(data.get("seed", 0))
        ens.sample_count = int(data.get("sample_count", 0))
        return ens


def _field_error_mm(predicted: Sequence[Vec3], truth: Sequence[Vec3],
                    ) -> tuple[float, float]:
    sq = [_norm(_sub(p, t)) ** 2 for p, t in zip(predicted, truth)]
    rmse = math.sqrt(statistics.fmean(sq)) * 1000.0
    return rmse, math.sqrt(max(sq)) * 1000.0


def bench_neural_skin(*, train_count: int = 128, heldout_count: int = 32,
                      epochs: int = 250, hidden: int = 24,
                      members: int = 3, seed: int = 20261220,
                      ) -> dict[str, Any]:
    """Held-out proof: coarse vs coarse+ridge vs coarse+MLP ensemble vs fine.

    Held-out expressions come from a disjoint seed/combination stream and
    include preset-style extremes, never seen in training.  Vertex RMSE is
    measured at coarse-patch vertices against the fine teacher sampled at
    the same (u, v).  ``mlp_beats_ridge`` is reported as measured.
    """
    coarse_patch = build_face_patch(13, 17)
    fine_patch = coarse_patch  # same grid, finer solver: residual stays smooth
    basis = _basis_matrix(coarse_patch)
    train_expr = _sample_expressions(train_count, seed)
    held_expr = _sample_expressions(heldout_count, seed + 555_001)
    # Add expression extremes to held-out only.
    held_expr += [
        ExpressionDrivers(smile=0.95, squint=0.6, jaw_open=0.4),
        ExpressionDrivers(blink=1.0, brow_lower=0.5),
        ExpressionDrivers(jaw_open=0.95, brow_raise=0.8),
        ExpressionDrivers(lip_purse=0.95, cheek_puff=0.5),
        ExpressionDrivers(frown=0.9, brow_raise=0.6, lip_press=0.7),
    ]
    started = time.perf_counter()
    train_samples = collect_skin_samples(train_expr, coarse_patch, fine_patch)
    collect_s = time.perf_counter() - started

    started = time.perf_counter()
    ridge = SkinCorrectorRidge.fit(train_samples)
    ridge_s = time.perf_counter() - started
    started = time.perf_counter()
    mlp = SkinCorrectorEnsemble.fit(train_samples, members=members,
                                    seed=seed, hidden=hidden, epochs=epochs)
    mlp_s = time.perf_counter() - started

    errors: dict[str, list[tuple[float, float]]] = {
        "coarse": [], "ridge": [], "mlp": [], "basis_oracle": []}
    fine_times, coarse_mlp_times = [], []
    for drivers in held_expr:
        t0 = time.perf_counter()
        fine = simulate_tissue(fine_patch, drivers, quality="fine")
        fine_times.append(time.perf_counter() - t0)
        truth = [_sample_patch(fine_patch, fine.positions, u, v)
                 for u, v in coarse_patch.uv]
        t0 = time.perf_counter()
        coarse = simulate_tissue(coarse_patch, drivers, quality="coarse")
        feats = _features(drivers, coarse)
        mlp_field = _reconstruct(basis, mlp.predict(feats))
        mlp_pos = [_add(coarse.positions[i], mlp_field[i])
                   for i in range(len(truth))]
        coarse_mlp_times.append(time.perf_counter() - t0)
        ridge_field = _reconstruct(basis, ridge.predict(feats))
        ridge_pos = [_add(coarse.positions[i], ridge_field[i])
                     for i in range(len(truth))]
        residual = [_sub(truth[i], coarse.positions[i]) for i in range(len(truth))]
        oracle_field = _reconstruct(basis, _project_residual(basis, residual))
        oracle_pos = [_add(coarse.positions[i], oracle_field[i])
                      for i in range(len(truth))]
        errors["coarse"].append(_field_error_mm(coarse.positions, truth))
        errors["ridge"].append(_field_error_mm(ridge_pos, truth))
        errors["mlp"].append(_field_error_mm(mlp_pos, truth))
        errors["basis_oracle"].append(_field_error_mm(oracle_pos, truth))

    def agg(key: str) -> dict[str, float]:
        return {
            "vertex_rmse_mm": statistics.fmean(e[0] for e in errors[key]),
            "max_error_mm": max(e[1] for e in errors[key]),
        }

    fine_ms = statistics.median(fine_times) * 1000.0
    fast_ms = statistics.median(coarse_mlp_times) * 1000.0
    result = {
        "kind": "neural_skin_bench",
        "train_expressions": train_count,
        "heldout_expressions": len(held_expr),
        "heldout_disjoint": True,
        "basis_dim": BASIS_DIM,
        "mlp_parameters": mlp.parameter_count,
        "coarse_only": agg("coarse"),
        "coarse_plus_ridge": agg("ridge"),
        "coarse_plus_mlp_ensemble": agg("mlp"),
        "basis_oracle_floor": agg("basis_oracle"),
        "mlp_beats_ridge": (agg("mlp")["vertex_rmse_mm"]
                            < agg("ridge")["vertex_rmse_mm"]),
        "fine_median_ms": fine_ms,
        "coarse_plus_mlp_median_ms": fast_ms,
        "speedup_vs_fine": fine_ms / fast_ms if fast_ms > 0 else 0.0,
        "collect_train_seconds": collect_s,
        "ridge_fit_seconds": ridge_s,
        "mlp_fit_seconds": mlp_s,
        "teacher": "fine XPBD tissue patch 13x17, 36 iterations, strain stiffening + area + wrinkles",
        "note": ("Residuals are fine-simulation minus coarse-simulation; "
                 "this proves the corrector learns the tissue solver, not "
                 "that the tissue solver matches a real face."),
    }
    return result


def select_corrector(samples: Sequence[SkinSample],
                     validation: Sequence[SkinSample],
                     **mlp_kwargs: Any) -> tuple[Any, dict[str, Any]]:
    """Train ridge + MLP ensemble, ship whichever wins validation RMSE.

    Honest selection: if ridge wins, the ridge path is returned and the
    receipt says so.
    """
    ridge = SkinCorrectorRidge.fit(samples)
    mlp = SkinCorrectorEnsemble.fit(samples, **mlp_kwargs)

    def coeff_rmse(corrector: Any) -> float:
        sq = []
        for s in validation:
            pred = corrector.predict(s.features)
            sq.append(statistics.fmean((pred[a] - s.coeffs[a]) ** 2
                                       for a in range(len(pred))))
        return math.sqrt(statistics.fmean(sq)) * 1000.0

    ridge_rmse, mlp_rmse = coeff_rmse(ridge), coeff_rmse(mlp)
    chosen = mlp if mlp_rmse < ridge_rmse else ridge
    return chosen, {
        "chosen": chosen.kind,
        "mlp_beats_ridge": mlp_rmse < ridge_rmse,
        "validation_coeff_rmse_mm": {"ridge": ridge_rmse, "mlp": mlp_rmse},
    }


# ---------------------------------------------------------------------------
# Organ motion: eyes, lips/teeth, ears, nostrils
# ---------------------------------------------------------------------------

def eyelid_blink_positions(center: Vec3, radius: float, blink: float,
                           *, side: float = 1.0, points: int = 13,
                           ) -> dict[str, Any]:
    """Upper/lower lid margin curves over a corneal globe.

    The upper margin travels down the sphere as ``blink`` goes 0->1 and
    meets the lower margin: seal gap is exactly the remaining vertical
    distance at the centre, 0 at full blink.  Margin points stay on the
    globe surface (offset by lid thickness), so the lid follows the
    cornea instead of cutting through it.
    """
    blink = _clamp(blink, 0.0, 1.0)
    lid_offset = 0.0012  # lid thickness over globe, m
    upper: list[Vec3] = []
    lower: list[Vec3] = []
    # Almond half-width ~15mm, open aperture half-height ~5mm.
    half_w = 0.015
    open_top = 0.0052
    lower_z = -0.0042
    top_z = open_top + (lower_z - 0.0008 - open_top) * blink
    for k in range(points):
        t = -1.0 + 2.0 * k / (points - 1)
        x = center[0] + side * half_w * t
        # Almond taper: margins converge at the canthi.
        taper = math.sqrt(max(0.0, 1.0 - t * t)) ** 0.6
        for curve, z_rel in ((upper, lower_z + (top_z - lower_z) * taper),
                             (lower, lower_z * taper - 0.0008 * blink * taper)):
            z = center[2] + z_rel
            # Project onto globe sphere (front is -Y).
            dx = x - center[0]
            dz = z - center[2]
            r2 = (radius + lid_offset) ** 2 - dx * dx - dz * dz
            y = center[1] - math.sqrt(max(r2, 1e-10))
            curve.append((x, y, z))
    centre = points // 2
    seal_gap = abs(upper[centre][2] - lower[centre][2])
    return {"upper_margin": tuple(upper), "lower_margin": tuple(lower),
            "seal_gap_m": seal_gap, "blink": blink,
            "aperture_m": max(0.0, top_z - lower_z)}


def lip_seal_positions(mouth_center: Vec3, *, mouth_width: float = 0.052,
                       jaw_open: float = 0.0, lip_purse: float = 0.0,
                       smile: float = 0.0, lip_press: float = 0.0,
                       points: int = 15) -> dict[str, Any]:
    """Upper/lower lip curves deforming around a teeth ellipse.

    Lips wrap the teeth front surface; purse pushes them forward and
    narrows the mouth, smile pulls corners up/out, jaw opening drops the
    lower lip with the mandible.  Mouth-line seal gap is 0 when the lips
    are closed/pressed and grows with jaw opening.
    """
    jaw_open = _clamp(jaw_open, 0.0, 1.0)
    lip_purse = _clamp(lip_purse, 0.0, 1.0)
    smile = _clamp(smile, 0.0, 1.0)
    lip_press = _clamp(lip_press, 0.0, 1.0)
    half_w = mouth_width / 2.0 * (1.0 - 0.45 * lip_purse + 0.18 * smile)
    # Teeth ellipse front depth; lips sit proud of it by lip thickness.
    teeth_depth = 0.016
    lip_thickness = 0.006 * (1.0 - 0.35 * lip_press)
    opening = 0.030 * jaw_open * (1.0 - 0.75 * lip_press)
    upper: list[Vec3] = []
    lower: list[Vec3] = []
    for k in range(points):
        t = -1.0 + 2.0 * k / (points - 1)
        x = mouth_center[0] + half_w * t
        wrap = math.sqrt(max(0.0, 1.0 - t * t))
        y = mouth_center[1] - teeth_depth * wrap - lip_thickness \
            - 0.012 * lip_purse * wrap
        corner_lift = 0.010 * smile * abs(t) ** 2
        cupid = 0.0018 * math.exp(-((abs(t) - 0.22) / 0.12) ** 2)
        upper.append((x, y, mouth_center[2] + opening / 2.0
                      + corner_lift + cupid * wrap))
        lower.append((x, y + 0.002 * jaw_open,
                      mouth_center[2] - opening / 2.0 + corner_lift * 0.7
                      - 0.002 * wrap))
    centre = points // 2
    seal_gap = max(0.0, upper[centre][2] - lower[centre][2] - 0.002)
    return {"upper_lip": tuple(upper), "lower_lip": tuple(lower),
            "seal_gap_m": seal_gap, "opening_m": opening,
            "mouth_width_m": half_w * 2.0}


def ear_micro_motion(vertices: Sequence[Vec3], center: Vec3,
                     *, jaw_open: float = 0.0, smile: float = 0.0,
                     side: float = 1.0) -> tuple[Vec3, ...]:
    """Ear as stiff cartilage: rigid micro-rotation/translation only.

    Jaw and smile muscles tug the ear by fractions of a millimetre; the
    pinna itself does not deform like cheek skin.  Rigid transform, so
    all internal distances are preserved exactly.
    """
    angle = side * (0.010 * _clamp(jaw_open, 0.0, 1.0)
                    - 0.006 * _clamp(smile, 0.0, 1.0))  # radians, tiny
    shift = (side * 0.0004 * smile, 0.0003 * jaw_open, -0.0006 * jaw_open)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    out = []
    for v in vertices:
        dx, dy, dz = _sub(v, center)
        # Rotate about Y (front-back axis): ear tips tilt slightly.
        rx = dx * cos_a + dz * sin_a
        rz = -dx * sin_a + dz * cos_a
        out.append(_add(center, _add((rx, dy, rz), shift)))
    return tuple(out)


def nostril_flare_positions(ala_left: Vec3, ala_right: Vec3,
                            *, flare: float = 0.0, sneer: float = 0.0,
                            ) -> dict[str, Any]:
    """Alar wings move out/up with flare; nostril area scales with it."""
    flare = _clamp(flare, 0.0, 1.0)
    sneer = _clamp(sneer, 0.0, 1.0)
    def move(p: Vec3, side: float) -> Vec3:
        return (p[0] + side * (0.0045 * flare + 0.0015 * sneer),
                p[1] - 0.001 * flare,
                p[2] + 0.0025 * flare + 0.0035 * sneer)
    left, right = move(ala_left, 1.0), move(ala_right, -1.0)
    width = abs(left[0] - right[0])
    rest_width = abs(ala_left[0] - ala_right[0]) or 1e-9
    return {"ala_left": left, "ala_right": right,
            "nostril_width_m": width,
            "nostril_area_scale": (width / rest_width) ** 2}


# ---------------------------------------------------------------------------
# Adapter API for human_face / human integration
# ---------------------------------------------------------------------------

class NeuralSkinEngine:
    """Coarse tissue + learned corrector, ready for the geometry build.

    Usage for the integrator::

        engine = NeuralSkinEngine.train()          # or .from_dict(saved)
        result = engine.simulate({"mouthSmileLeft": 0.8, ...})
        result["positions"], result["regions"], result["metrics"]

    ``simulate`` runs the coarse patch and adds the corrector residual
    field.  External part vertices (human_face parts) go through
    ``deform_external`` with region tags.
    """

    def __init__(self, corrector: Any | None = None,
                 coarse_patch: FacePatch | None = None) -> None:
        self.patch = coarse_patch or build_face_patch(13, 17)
        self.basis = _basis_matrix(self.patch)
        self.corrector = corrector

    @classmethod
    def train(cls, *, train_count: int = 128, epochs: int = 250,
              seed: int = 20261220) -> tuple["NeuralSkinEngine", dict[str, Any]]:
        coarse_patch = build_face_patch(13, 17)
        fine_patch = coarse_patch  # same grid, finer solver: residual stays smooth
        samples = collect_skin_samples(
            _sample_expressions(train_count, seed), coarse_patch, fine_patch)
        validation = collect_skin_samples(
            _sample_expressions(24, seed + 999_331), coarse_patch, fine_patch)
        corrector, receipt = select_corrector(
            samples, validation, seed=seed, epochs=epochs)
        return cls(corrector, coarse_patch), receipt

    def simulate(self, expression: Mapping[str, float] | ExpressionDrivers,
                 ) -> dict[str, Any]:
        drivers = (expression if isinstance(expression, ExpressionDrivers)
                   else ExpressionDrivers.from_facs(expression))
        coarse = simulate_tissue(self.patch, drivers, quality="coarse")
        positions = list(coarse.positions)
        corrected = False
        if self.corrector is not None:
            field = _reconstruct(
                self.basis, self.corrector.predict(_features(drivers, coarse)))
            positions = [_add(positions[i], field[i])
                         for i in range(len(positions))]
            corrected = True
        return {
            "positions": tuple(positions),
            "displacements": tuple(_sub(positions[i], self.patch.rest[i])
                                   for i in range(len(positions))),
            "regions": self.patch.regions,
            "uv": self.patch.uv,
            "drivers": drivers,
            "corrected": corrected,
            "metrics": {
                "mean_abs_strain": coarse.mean_abs_strain,
                "max_abs_strain": coarse.max_abs_strain,
                "area_ratio_mean": coarse.area_ratio_mean,
                "volume_proxy": coarse.volume_proxy,
                "max_sliding_m": coarse.max_sliding_m,
            },
        }

    def deform_external(self, vertices: Sequence[Vec3],
                        region_tags: Sequence[str],
                        expression: Mapping[str, float] | ExpressionDrivers,
                        *, dna: Any | None = None) -> dict[str, Any]:
        return deform_face_vertices(vertices, region_tags, expression, dna=dna)

    def to_dict(self) -> dict[str, Any]:
        if self.corrector is None:
            raise ValueError("engine has no corrector to serialize")
        return {"kind": "neural_skin_engine",
                "corrector": self.corrector.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NeuralSkinEngine":
        if data.get("kind") != "neural_skin_engine":
            raise ValueError("not a serialized NeuralSkinEngine")
        payload = data["corrector"]
        kind = payload.get("kind")
        if kind == SkinCorrectorEnsemble.kind:
            corrector = SkinCorrectorEnsemble.from_dict(payload)
        elif kind == SkinCorrectorMLP.kind:
            corrector = SkinCorrectorMLP.from_dict(payload)
        elif kind == SkinCorrectorRidge.kind:
            corrector = SkinCorrectorRidge.from_dict(payload)
        else:
            raise ValueError(f"unknown corrector kind {kind!r}")
        return cls(corrector)


def deform_face_vertices(vertices: Sequence[Vec3],
                         region_tags: Sequence[str],
                         expression: Mapping[str, float] | ExpressionDrivers,
                         *, dna: Any | None = None) -> dict[str, Any]:
    """Displace external part vertices (human_face parts) by region tag.

    Vertices are mapped into patch (u, v) space from their rest position
    (x / 0.085, z / 0.105, clamped), take the muscle target field for
    their region, then organ constraints: eyelid vertices travel with
    blink, lip vertices seal toward the mouth line when pressed/closed,
    ear vertices move as a stiff body, nostril vertices flare.  Returns
    displaced vertices plus the tags unchanged, ready to write back into
    MeshPart vertices.
    """
    if len(vertices) != len(region_tags):
        raise ValueError("vertices and region_tags must align")
    drivers = (expression if isinstance(expression, ExpressionDrivers)
               else ExpressionDrivers.from_facs(expression))
    # DNA mobility scaling: fuller lips / larger ears move slightly more.
    lip_scale = _clamp(float(getattr(dna, "lip_fullness_lower", 1.0) or 1.0),
                       0.7, 1.4) if dna is not None else 1.0
    out: list[Vec3] = []
    ear_indices = [i for i, t in enumerate(region_tags) if t == "ear"]
    ear_centre = (tuple(statistics.fmean(vertices[i][a] for i in ear_indices)
                        for a in range(3)) if ear_indices else _ZERO)
    for i, (vertex, tag) in enumerate(zip(vertices, region_tags)):
        region = tag if tag in REGIONS else "cheek"
        u = _clamp(vertex[0] / 0.085, -1.0, 1.0)
        v = _clamp(vertex[2] / 0.105, -1.0, 1.0)
        disp = _muscle_target(u, v, region, drivers)
        if region == "lips":
            disp = _scale(disp, lip_scale)
            # Mouth-line seal: when pressed or jaw closed, lip vertices
            # near the line converge to it instead of interpenetrating.
            seal = max(drivers.lip_press, 1.0 - drivers.jaw_open)
            if seal > 0.6 and abs(vertex[2] - (-0.025)) < 0.006:
                target_z = -0.025 + (0.0015 if vertex[2] >= -0.025 else -0.0015)
                disp = (disp[0], disp[1],
                        disp[2] + (target_z - vertex[2]) * (seal - 0.6) / 0.4)
        if region == "nose":
            side = 1.0 if vertex[0] >= 0 else -1.0
            disp = _add(disp, (side * 0.0045 * drivers.nostril_flare,
                               -0.001 * drivers.nostril_flare,
                               0.0025 * drivers.nostril_flare))
        out.append(_add(vertex, disp))
    if ear_indices:
        moved = ear_micro_motion([out[i] for i in ear_indices], ear_centre,  # type: ignore[arg-type]
                                 jaw_open=drivers.jaw_open,
                                 smile=drivers.smile,
                                 side=1.0 if ear_centre[0] >= 0 else -1.0)
        for k, i in enumerate(ear_indices):
            out[i] = moved[k]
    return {"vertices": tuple(out), "region_tags": tuple(region_tags),
            "drivers": drivers}


# ---------------------------------------------------------------------------
# Generated skin maps (original procedural data, labelled generated)
# ---------------------------------------------------------------------------

SKIN_MAP_TIERS = {"preview": 64, "standard": 128, "high": 256, "ultra": 512}


def _hash_noise(ix: int, iy: int, seed: int) -> float:
    h = (ix * 374761393 + iy * 668265263 + seed * 974634211) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _value_noise(x: float, y: float, seed: int) -> float:
    ix, iy = math.floor(x), math.floor(y)
    tx, ty = x - ix, y - iy
    sx = tx * tx * (3 - 2 * tx)
    sy = ty * ty * (3 - 2 * ty)
    a = _hash_noise(ix, iy, seed)
    b = _hash_noise(ix + 1, iy, seed)
    c = _hash_noise(ix, iy + 1, seed)
    d = _hash_noise(ix + 1, iy + 1, seed)
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy


def generate_skin_maps(*, seed: int = 20261220, tier: str = "standard",
                       melanin: float = 0.25, hemoglobin: float = 0.19,
                       freckle_density: float = 0.13,
                       wrinkle_strength: float = 0.5) -> dict[str, Any]:
    """Original generated skin maps: albedo tint, roughness, height/pore,
    subsurface tint.  Deterministic per character seed.

    Pores are jittered points with falloff, fine wrinkles are bands
    aligned across relaxed skin tension lines (forehead horizontal,
    cheek diagonal), freckles are clustered noise, tint variation is
    multi-octave value noise.  This is generated data for the renderer
    to consume; it is not a photograph, not a scan, and carries no
    photoreal claim until Gurvir judges a render using it.
    """
    if tier not in SKIN_MAP_TIERS:
        raise ValueError(f"tier must be one of {sorted(SKIN_MAP_TIERS)}")
    res = SKIN_MAP_TIERS[tier]
    melanin = _clamp(melanin, 0.0, 1.0)
    hemoglobin = _clamp(hemoglobin, 0.0, 1.0)
    freckle_density = _clamp(freckle_density, 0.0, 1.0)
    wrinkle_strength = _clamp(wrinkle_strength, 0.0, 1.0)

    # Pore points: one jittered point per cell, cell ~2mm at face scale.
    cells = max(8, res // 4)
    pore_points: dict[tuple[int, int], tuple[float, float, float]] = {}
    rng = random.Random(seed)
    for cy in range(cells):
        for cx in range(cells):
            pore_points[(cx, cy)] = (
                (cx + 0.15 + 0.7 * rng.random()) / cells,
                (cy + 0.15 + 0.7 * rng.random()) / cells,
                0.5 + rng.random(),  # pore depth scale
            )

    albedo: list[list[tuple[float, float, float]]] = []
    roughness: list[list[float]] = []
    height: list[list[float]] = []
    sss_tint: list[list[tuple[float, float, float]]] = []
    base = (0.92 - 0.55 * melanin, 0.72 - 0.48 * melanin, 0.60 - 0.42 * melanin)
    for iy in range(res):
        v = iy / (res - 1)          # 0 chin, 1 forehead
        albedo_row, rough_row, height_row, sss_row = [], [], [], []
        for ix in range(res):
            u = ix / (res - 1)      # 0 left ear, 1 right ear
            # Multi-octave tint variation.
            n = (0.55 * _value_noise(u * 6, v * 6, seed)
                 + 0.30 * _value_noise(u * 18, v * 18, seed + 1)
                 + 0.15 * _value_noise(u * 48, v * 48, seed + 2))
            # Freckles: clustered thresholded noise, stronger on nose/cheek band.
            freckle_band = math.exp(-((v - 0.52) / 0.22) ** 2)
            fnoise = _value_noise(u * 90, v * 90, seed + 7)
            freckle = freckle_density * freckle_band * max(
                0.0, (fnoise - 0.72) / 0.28) ** 2
            # Pores: nearest jittered point in 3x3 cells.
            cx = min(cells - 1, int(u * cells))
            cy = min(cells - 1, int(v * cells))
            pore = 0.0
            for gy in range(max(0, cy - 1), min(cells, cy + 2)):
                for gx in range(max(0, cx - 1), min(cells, cx + 2)):
                    px, py, depth = pore_points[(gx, gy)]
                    dist = math.hypot(u - px, v - py) * cells
                    pore = max(pore, depth * math.exp(-(dist / 0.16) ** 2))
            # Fine wrinkles across tension lines: forehead horizontal
            # bands, cheek diagonal bands, crow's-feet fan at eye height.
            wrinkle = 0.0
            if v > 0.74:
                wrinkle += math.sin(v * 190.0) * (v - 0.74) / 0.26
            cheek_band = math.exp(-((v - 0.42) / 0.20) ** 2)
            wrinkle += 0.7 * cheek_band * math.sin((u * 0.7 + v) * 150.0)
            eye_band = math.exp(-((v - 0.66) / 0.08) ** 2) * max(
                0.0, (abs(u - 0.5) - 0.28) / 0.22)
            wrinkle += 0.8 * eye_band * math.sin(
                math.atan2(v - 0.66, abs(u - 0.5) - 0.30) * 14.0)
            wrinkle *= wrinkle_strength
            # T-zone oilier (lower roughness), cheeks drier.
            tzone = math.exp(-((u - 0.5) / 0.14) ** 2) * (0.4 + 0.6 * v)
            rough = _clamp(0.52 - 0.20 * tzone + 0.10 * (n - 0.5)
                           + 0.08 * pore, 0.15, 0.9)
            tint = 0.92 + 0.16 * (n - 0.5) - 0.35 * freckle
            albedo_row.append((
                _clamp(base[0] * tint + 0.05 * hemoglobin * (n - 0.5), 0.0, 1.0),
                _clamp(base[1] * tint, 0.0, 1.0),
                _clamp(base[2] * tint - 0.03 * hemoglobin * (n - 0.5), 0.0, 1.0),
            ))
            rough_row.append(rough)
            height_row.append(_clamp(0.5 - 0.35 * pore + 0.18 * wrinkle
                                     + 0.10 * (n - 0.5), 0.0, 1.0))
            # Subsurface tint: redder where hemoglobin shows (cheeks, nose,
            # ears), used by SSS shading as transmission colour.
            sss_strength = hemoglobin * (0.5 + 0.5 * cheek_band)
            sss_row.append((
                _clamp(0.75 + 0.25 * sss_strength, 0.0, 1.0),
                _clamp(0.30 + 0.10 * (1 - melanin), 0.0, 1.0),
                _clamp(0.22 + 0.06 * (1 - melanin), 0.0, 1.0),
            ))
        albedo.append(albedo_row)
        roughness.append(rough_row)
        height.append(height_row)
        sss_tint.append(sss_row)
    return {
        "kind": "generated_skin_maps",
        "generated": True,
        "external_assets": False,
        "photoreal_claim": False,
        "seed": seed,
        "tier": tier,
        "resolution": res,
        "albedo": albedo,
        "roughness": roughness,
        "height": height,
        "sss_tint": sss_tint,
        "note": ("Original procedural generation: pores, tension-line "
                 "wrinkles, freckles, tint/roughness variation. Judge in "
                 "a render; no photoreal claim."),
    }
