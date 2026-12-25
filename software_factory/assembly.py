"""Constraint-based assembly kernel with true involute gears.

Parts carry named connectors (an origin, a Z axis, an X reference). Mates relate
connectors: ``Coaxial``, ``Planar``, ``Distance``, ``Angle`` and ``GearMesh``.
``Assembly.solve`` finds every pose at once by damped least squares, and
``Assembly.mobility`` counts the degrees of freedom the mates leave over.

The showpiece is a planetary train (``build_planetary``). It is checked three
independent ways in ``verify_train``:

1. tooth-count arithmetic (ratio, assembly condition, contact ratio),
2. kinematics: turn the sun, let the solver find the carrier,
3. geometry: slice the actual meshes through a full tooth pitch and measure
   overlap and free play between flanks.

Units are millimetres and degrees; internal angles are radians.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .mesh import MaterialSpec, Mesh, MeshPart, Vec, _ear_clip_triangulate, export_glb, orient_outward
from .scene import build_signed_receipt, verify_signed_receipt
from .spatial_receipts import (
    by_check,
    Tolerances, _rounded, build_spatial_receipt, clearance, make_check, verify_spatial_receipt,
)

TOOL = "gear-train"
TAU = 2.0 * math.pi
P2 = tuple[float, float]
Mat = tuple[Vec, Vec, Vec]
IDENTITY: Mat = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class AssemblyError(ValueError):
    """The mates cannot be satisfied, or a gear cannot be cut."""


# ---------------------------------------------------------------------------
# Involute spur gears
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GearSpec:
    """A spur gear by the standard proportions. ``thinning`` narrows each tooth
    at the pitch circle (mm); two mating gears share the backlash between them.
    """

    module: float
    teeth: int
    internal: bool = False
    pressure_angle: float = 20.0
    addendum: float = 1.0
    dedendum: float = 1.25
    thinning: float = 0.0
    flank_segments: int = 7

    def __post_init__(self) -> None:
        if self.module <= 0 or self.teeth < 6 or not 10.0 <= self.pressure_angle <= 30.0:
            raise AssemblyError(f"not a usable gear: {self}")
        limit = 2.0 * self.addendum / math.sin(math.radians(self.pressure_angle)) ** 2
        if not self.internal and self.teeth < limit:
            raise AssemblyError(f"{self.teeth} teeth would be undercut; need at least {math.ceil(limit)}")
        if self.internal and self.tip_radius < self.base_radius:
            raise AssemblyError("internal teeth reach below the base circle; use more teeth")

    @property
    def pitch_radius(self) -> float:
        return self.module * self.teeth / 2.0

    @property
    def base_radius(self) -> float:
        return self.pitch_radius * math.cos(math.radians(self.pressure_angle))

    @property
    def tip_radius(self) -> float:
        return self.pitch_radius + (-1 if self.internal else 1) * self.addendum * self.module

    @property
    def root_radius(self) -> float:
        return self.pitch_radius + (1 if self.internal else -1) * self.dedendum * self.module

    def half_angle(self, r: float) -> float:
        """Half the angular width at radius r of a tooth (external) or tooth space (internal)."""
        def inv(angle: float) -> float:
            return math.tan(angle) - angle
        width = math.pi * self.module / 2.0 + (self.thinning if self.internal else -self.thinning)
        at_r = math.acos(min(1.0, self.base_radius / r))
        return width / (2.0 * self.pitch_radius) + inv(math.radians(self.pressure_angle)) - inv(at_r)

    def outline(self) -> list[P2]:
        """Counter-clockwise tooth outline. A tooth (or, internal, a space) sits at angle 0."""
        rb, m, step = self.base_radius, self.module, TAU / self.teeth
        if self.internal:
            low, high = self.tip_radius, self.root_radius
        else:
            low, high = max(rb, self.root_radius + 0.3 * m), self.tip_radius
        t0, t1 = (math.sqrt(max(0.0, (r / rb) ** 2 - 1.0)) for r in (low, high))
        radii = [rb * math.hypot(1.0, t0 + (t1 - t0) * i / self.flank_segments)
                 for i in range(self.flank_segments + 1)]
        side = [(r, self.half_angle(r)) for r in radii]
        if not self.internal:
            # Fillet from the root circle into the start of the involute.
            root, foot = self.root_radius, side[0][1]
            land = step / 2.0 - foot
            run = min(0.38 * m / root, 0.7 * land)
            p0, p1, p2 = (root, foot + run), (root, foot), side[0]
            bend = [tuple((1 - t) ** 2 * p0[k] + 2 * t * (1 - t) * p1[k] + t * t * p2[k] for k in (0, 1))
                    for t in (0.0, 0.35, 0.7)]
            side = [*bend, *side]  # type: ignore[list-item]
        if side[-1][1] <= 0.0:
            raise AssemblyError("teeth come to a point before the tip circle")
        polar = [(r, -a) for r, a in side] + [(side[-1][0], 0.0)] + [(r, a) for r, a in reversed(side)]
        return [(r * math.cos(k * step + a), r * math.sin(k * step + a))
                for k in range(self.teeth) for r, a in polar]


def pair_facts(a: GearSpec, b: GearSpec) -> dict[str, Any]:
    """Textbook facts of a gear pair: centre distance, contact ratio, interference."""
    if a.internal:
        a, b = b, a
    if a.internal or a.module != b.module or a.pressure_angle != b.pressure_angle:
        raise AssemblyError("gears do not share a module and pressure angle")
    alpha = math.radians(a.pressure_angle)
    centre = b.pitch_radius - a.pitch_radius if b.internal else a.pitch_radius + b.pitch_radius
    line = centre * math.sin(alpha)
    reach_a = math.sqrt(a.tip_radius**2 - a.base_radius**2)
    reach_b = math.sqrt(b.tip_radius**2 - b.base_radius**2)
    path = reach_a - reach_b + line if b.internal else reach_a + reach_b - line
    lowest = reach_b - line if b.internal else line - reach_b
    return {
        "centre_distance_mm": centre,
        "contact_ratio": path / (math.pi * a.module * math.cos(alpha)),
        "involute_everywhere": lowest >= 0.0 and (b.internal or line >= reach_a),
        "backlash_mm": a.thinning + b.thinning,
    }


# ---------------------------------------------------------------------------
# Solids built from stacked loops
# ---------------------------------------------------------------------------

def circle(radius: float, n: int) -> list[P2]:
    return [(radius * math.cos(TAU * i / n), radius * math.sin(TAU * i / n)) for i in range(n)]


def inset(loop: Sequence[P2], amount: float) -> list[P2]:
    """Move a counter-clockwise outline inward by ``amount`` (used for chamfers)."""
    out = []
    for i, (x, y) in enumerate(loop):
        (ax, ay), (bx, by) = loop[i - 1], loop[(i + 1) % len(loop)]
        l1, l2 = math.hypot(x - ax, y - ay), math.hypot(bx - x, by - y)
        nx, ny = -(y - ay) / l1 - (by - y) / l2, (x - ax) / l1 + (bx - x) / l2
        scale = 2.0 * amount / max(nx * nx + ny * ny, 1.0)
        out.append((x + nx * scale, y + ny * scale))
    return out


def loft(loops: Sequence[tuple[Sequence[P2], float]], *, closed: bool = False) -> Mesh:
    """Skin equal-length loops given as (outline, z). ``closed`` joins the last loop
    back to the first (a solid with a bore); otherwise both ends are capped.
    """
    n = len(loops[0][0])
    if any(len(points) != n for points, _ in loops):
        raise AssemblyError("loops must have equal point counts")
    mesh = Mesh(vertices=[(x, y, z) for points, z in loops for x, y in points], kind="loft")
    for k in range(len(loops) if closed else len(loops) - 1):
        lo, hi = k * n, (k + 1) % len(loops) * n
        for i in range(n):
            j = (i + 1) % n
            mesh.triangles += [(lo + i, lo + j, hi + j), (lo + i, hi + j, hi + i)]
    if not closed:
        last = (len(loops) - 1) * n
        for a, b, c in _ear_clip_triangulate(list(loops[0][0])):
            mesh.triangles.append((a, c, b))
        for a, b, c in _ear_clip_triangulate(list(loops[-1][0])):
            mesh.triangles.append((last + a, last + b, last + c))
    return orient_outward(mesh)


# ---------------------------------------------------------------------------
# Parts, connectors, mates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Connector:
    origin: Vec = (0.0, 0.0, 0.0)
    z: Vec = (0.0, 0.0, 1.0)
    x: Vec = (1.0, 0.0, 0.0)


@dataclass
class Part:
    name: str
    mesh: Mesh
    material: str = "steel"
    gear: GearSpec | None = None
    connectors: dict[str, Connector] = field(default_factory=lambda: {"origin": Connector()})


@dataclass(frozen=True)
class Pose:
    r: Mat = IDENTITY
    t: Vec = (0.0, 0.0, 0.0)

    def point(self, p: Vec) -> Vec:
        r, t = self.r, self.t
        return (r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
                r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
                r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2])

    def turn(self, d: Vec) -> Vec:
        return tuple(sum(row[k] * d[k] for k in range(3)) for row in self.r)  # type: ignore[return-value]

    def nudged(self, step: Sequence[float]) -> "Pose":
        """Apply a small translation (mm) and rotation vector (radians)."""
        angle = math.sqrt(step[3] ** 2 + step[4] ** 2 + step[5] ** 2)
        r = self.r
        if angle > 0.0:
            r = _mul(_axis_angle((step[3] / angle, step[4] / angle, step[5] / angle), angle), r)
        return Pose(r, (self.t[0] + step[0], self.t[1] + step[1], self.t[2] + step[2]))

    def z_angle(self) -> float:
        return math.atan2(self.r[1][0], self.r[0][0])


def _axis_angle(u: Vec, a: float) -> Mat:
    c, s = math.cos(a), math.sin(a)
    k = 1.0 - c
    x, y, z = u
    return ((c + x * x * k, x * y * k - z * s, x * z * k + y * s),
            (y * x * k + z * s, c + y * y * k, y * z * k - x * s),
            (z * x * k - y * s, z * y * k + x * s, c + z * z * k))


def _mul(a: Mat, b: Mat) -> Mat:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass(frozen=True)
class _Frame:
    o: Vec
    x: Vec
    y: Vec
    z: Vec


LEVER = 50.0  # mm: turns a direction error into a length so residuals share a unit


@dataclass(frozen=True)
class Mate:
    """Relates connector ``a`` to connector ``b``, each written ``"part.connector"``."""

    a: str
    b: str

    def residual(self, fa: _Frame, fb: _Frame, specs: tuple[GearSpec | None, GearSpec | None]) -> list[float]:
        raise NotImplementedError

    @staticmethod
    def _aligned(fa: _Frame, fb: _Frame) -> list[float]:
        return [LEVER * _dot(fb.z, fa.x), LEVER * _dot(fb.z, fa.y), LEVER * min(0.0, _dot(fb.z, fa.z))]

    @staticmethod
    def _offset(fa: _Frame, fb: _Frame) -> Vec:
        d = (fb.o[0] - fa.o[0], fb.o[1] - fa.o[1], fb.o[2] - fa.o[2])
        return (_dot(d, fa.x), _dot(d, fa.y), _dot(d, fa.z))


@dataclass(frozen=True)
class Coaxial(Mate):
    def residual(self, fa, fb, specs):
        x, y, _ = self._offset(fa, fb)
        return [*self._aligned(fa, fb), x, y]


@dataclass(frozen=True)
class Planar(Mate):
    """Faces parallel, ``b`` sitting ``offset`` mm along ``a``'s axis."""

    offset: float = 0.0

    def residual(self, fa, fb, specs):
        return [*self._aligned(fa, fb), self._offset(fa, fb)[2] - self.offset]


@dataclass(frozen=True)
class Distance(Mate):
    """Parallel axes ``distance`` mm apart."""

    distance: float = 0.0

    def residual(self, fa, fb, specs):
        x, y, _ = self._offset(fa, fb)
        return [*self._aligned(fa, fb), math.hypot(x, y) - self.distance]


@dataclass(frozen=True)
class Angle(Mate):
    """``b`` turned ``degrees`` about ``a``'s axis. Also used as the input drive."""

    degrees: float = 0.0

    def residual(self, fa, fb, specs):
        a = math.atan2(_dot(fb.x, fa.y), _dot(fb.x, fa.x)) - math.radians(self.degrees)
        return [LEVER * (a - TAU * round(a / TAU))]


@dataclass(frozen=True)
class GearMesh(Mate):
    """Right centre distance, and a tooth of one centred in a space of the other."""

    def residual(self, fa, fb, specs):
        ga, gb = specs
        if ga is None or gb is None:
            raise AssemblyError(f"{self.a} / {self.b}: both parts of a gear mesh need a GearSpec")
        x, y, _ = self._offset(fa, fb)
        out = [*self._aligned(fa, fb), math.hypot(x, y) - pair_facts(ga, gb)["centre_distance_mm"]]
        d = (fb.o[0] - fa.o[0], fb.o[1] - fa.o[1], fb.o[2] - fa.o[2])
        seen_a = ga.teeth * math.atan2(y, x) / TAU
        sign = 1.0 if ga.internal or gb.internal else -1.0
        seen_b = gb.teeth * math.atan2(sign * _dot(d, fb.y), sign * _dot(d, fb.x)) / TAU
        phase = seen_a - seen_b if sign > 0 else seen_a + seen_b - 0.5
        return [*out, math.pi * ga.module * (phase - round(phase))]


class Assembly:
    """Parts plus mates. The first part added is the ground and never moves."""

    def __init__(self) -> None:
        self.parts: dict[str, Part] = {}
        self.mates: list[Mate] = []
        self.poses: dict[str, Pose] = {}
        self.driven_deg = 0.0

    def add(self, part: Part) -> Part:
        if part.name in self.parts:
            raise AssemblyError(f"duplicate part {part.name!r}")
        self.parts[part.name] = part
        self.poses[part.name] = Pose()
        return part

    def mate(self, *mates: Mate) -> None:
        for m in mates:
            for ref in (m.a, m.b):
                name, _, connector = ref.partition(".")
                if name not in self.parts or connector not in self.parts[name].connectors:
                    raise AssemblyError(f"mate refers to unknown connector {ref!r}")
            self.mates.append(m)

    def _frame(self, ref: str, pose: Pose) -> _Frame:
        name, _, connector = ref.partition(".")
        c = self.parts[name].connectors[connector]
        z, x = pose.turn(c.z), pose.turn(c.x)
        y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
        return _Frame(pose.point(c.origin), x, y, z)

    def _residual(self, m: Mate, poses: Mapping[str, Pose]) -> list[float]:
        a, b = m.a.partition(".")[0], m.b.partition(".")[0]
        return m.residual(self._frame(m.a, poses[a]), self._frame(m.b, poses[b]),
                          (self.parts[a].gear, self.parts[b].gear))

    def _normal_equations(self, mates: Sequence[Mate], poses: dict[str, Pose],
                          movable: Sequence[str]) -> tuple[list[list[float]], list[float]]:
        """J^T J and J^T r by central differences, one mate at a time."""
        at = {name: 6 * i for i, name in enumerate(movable)}
        size = 6 * len(movable)
        jtj, jtr = [[0.0] * size for _ in range(size)], [0.0] * size
        eps = 1e-5
        for m in mates:
            r0 = self._residual(m, poses)
            columns: list[tuple[int, list[float]]] = []
            for name in {m.a.partition(".")[0], m.b.partition(".")[0]} & set(at):
                keep = poses[name]
                for k in range(6):
                    h = eps if k < 3 else eps / LEVER
                    step = [0.0] * 6
                    step[k] = h
                    poses[name] = keep.nudged(step)
                    plus = self._residual(m, poses)
                    step[k] = -h
                    poses[name] = keep.nudged(step)
                    minus = self._residual(m, poses)
                    poses[name] = keep
                    # Rotations are scaled by LEVER so every unknown is a length.
                    columns.append((at[name] + k, [(p - q) / (2 * eps) for p, q in zip(plus, minus)]))
            for i, ci in columns:
                jtr[i] += sum(a * b for a, b in zip(ci, r0))
                row = jtj[i]
                for j, cj in columns:
                    row[j] += sum(a * b for a, b in zip(ci, cj))
        return jtj, jtr

    def solve(self, drive: Sequence[Mate] = (), *, tol_mm: float = 1e-7, iterations: int = 60) -> dict[str, Any]:
        """Satisfy all mates (plus ``drive``), starting from the current poses.

        Raises :class:`AssemblyError` naming the worst mate when no pose fits.
        """
        movable = list(self.parts)[1:]
        everything = [*self.mates, *drive]
        placing = [m for m in everything if not isinstance(m, GearMesh)]
        poses, total = dict(self.poses), 0
        # Place the axes first: tooth phase means nothing until gears are apart.
        for stage in (placing, everything):
            damping = 1e-6
            cost = sum(r * r for m in stage for r in self._residual(m, poses))
            for _ in range(iterations):
                if cost <= tol_mm**2:
                    break
                total += 1
                jtj, jtr = self._normal_equations(stage, poses, movable)
                improved = False
                for _ in range(12):
                    lhs = [[v + (damping if i == j else 0.0) for j, v in enumerate(row)] for i, row in enumerate(jtj)]
                    step = _solve_spd(lhs, [-g for g in jtr])
                    trial = dict(poses)
                    for i, name in enumerate(movable):
                        s = step[6 * i:6 * i + 6]
                        trial[name] = poses[name].nudged([*s[:3], *(v / LEVER for v in s[3:])])
                    new = sum(r * r for m in stage for r in self._residual(m, trial))
                    if new < cost:
                        improved = cost - new > 1e-12 * cost
                        poses, cost, damping = trial, new, max(1e-9, damping / 10.0)
                        break
                    damping *= 10.0
                if not improved:
                    break
        worst = max(everything, key=lambda m: max(map(abs, self._residual(m, poses))))
        error = max(map(abs, self._residual(worst, poses)))
        if error > max(1e-5, 100 * tol_mm):
            raise AssemblyError(f"mates cannot all hold: {type(worst).__name__} {worst.a} / {worst.b} "
                                f"is off by {error:.4f} mm")
        self.poses = poses
        return {"max_residual_mm": error, "iterations": total}

    def mobility(self) -> int:
        """Degrees of freedom left by the mates at the current poses (rank of J)."""
        movable = list(self.parts)[1:]
        m, _ = self._normal_equations(self.mates, dict(self.poses), movable)
        n, rank = len(m), 0
        for col in range(n):
            pivot = max(range(rank, n), key=lambda i: abs(m[i][col]), default=None)
            if pivot is None or abs(m[pivot][col]) < 1e-6:
                continue
            m[rank], m[pivot] = m[pivot], m[rank]
            for i in range(rank + 1, n):
                f = m[i][col] / m[rank][col]
                if f:
                    m[i] = [x - f * y for x, y in zip(m[i], m[rank])]
            rank += 1
        return n - rank

    def placed(self, offsets: Mapping[str, Vec] | None = None) -> list[MeshPart]:
        """World-space parts at the solved poses, optionally displaced (exploded view)."""
        out = []
        for name, part in self.parts.items():
            pose, d = self.poses[name], (offsets or {}).get(name, (0.0, 0.0, 0.0))
            vertices = [(x + d[0], y + d[1], z + d[2]) for x, y, z in map(pose.point, part.mesh.vertices)]
            out.append(MeshPart(name, "assembly", part.material,
                                Mesh(vertices, list(part.mesh.triangles), part.mesh.kind, part.mesh.dims)))
        return out

    def exploded(self, gap_mm: float = 12.0) -> dict[str, Vec]:
        """Displacement per part along the ground axis, derived from the mates.

        Every planar mate says which part sits on which side of the contact. Pairs without one that
        would pass through each other are ordered by height, then by distance from
        the ground in the mate graph. The longest path through that order gives
        each part the least lift that clears everything beneath it.
        """
        names = list(self.parts)
        depth = {names[0]: 0}
        queue = [names[0]]
        links = [(m.a.partition(".")[0], m.b.partition(".")[0], m) for m in self.mates]
        while queue:
            here = queue.pop(0)
            for a, b, _ in links:
                for near, far in ((a, b), (b, a)):
                    if near == here and far not in depth:
                        depth[far] = depth[here] + 1
                        queue.append(far)
        if len(depth) != len(names):
            raise AssemblyError(f"not connected to the ground: {sorted(set(names) - set(depth))}")
        box = {}
        for p in self.placed():
            xs, ys, zs = zip(*p.mesh.vertices)
            box[p.name] = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        mid = {n: round((b[4] + b[5]) / 2.0, 3) for n, b in box.items()}
        above: dict[str, set[str]] = {n: set() for n in names}
        seated = set()
        for a, b, m in links:
            if isinstance(m, Planar):
                contact = self._frame(m.a, self.poses[a]).o[2] + m.offset
                lower, upper = (a, b) if mid[b] > contact else (b, a)
                above[lower].add(upper)
                seated.add(frozenset((a, b)))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                p, q = box[a], box[b]
                if frozenset((a, b)) not in seated and p[0] < q[1] and q[0] < p[1] and p[2] < q[3] and q[2] < p[3]:
                    lower, upper = sorted((a, b), key=lambda n: (mid[n], depth[n]))
                    if (mid[a], depth[a]) != (mid[b], depth[b]):
                        above[lower].add(upper)
        lift: dict[str, float] = {}
        active: set[str] = set()
        below = {n: [k for k in names if n in above[k]] for n in names}

        def raise_part(n: str) -> float:
            if n in active:
                raise AssemblyError(f"stacking order around {n!r} is circular")
            if n not in lift:
                active.add(n)
                lift[n] = max((raise_part(k) + box[k][5] - box[n][4] + gap_mm for k in below[n]), default=0.0)
                active.remove(n)
            return lift[n]

        base = raise_part(names[0])
        return {n: (0.0, 0.0, raise_part(n) - base) for n in names}


def _solve_spd(a: list[list[float]], b: list[float]) -> list[float]:
    """Cholesky solve for the damped normal equations."""
    n = len(b)
    low: list[list[float]] = []
    for i in range(n):
        row = a[i][:i + 1]
        for j in range(i):
            other = low[j]
            row[j] = (row[j] - sum(x * y for x, y in zip(row[:j], other))) / other[j]
        rest = row[i] - sum(x * x for x in row[:i])
        row[i] = math.sqrt(max(rest, 1e-18))
        low.append(row)
    y = []
    for i in range(n):
        y.append((b[i] - sum(p * q for p, q in zip(low[i], y))) / low[i][i])
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


# ---------------------------------------------------------------------------
# Planetary train
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanetarySpec:
    """Sun drives, ring is fixed, carrier is the output. ``ring`` defaults to sun + 2 planet."""

    sun: int = 18
    planet: int = 27
    planets: int = 3
    ring: int | None = None
    module: float = 2.0
    backlash_mm: float = 0.16

    @property
    def ring_teeth(self) -> int:
        return self.ring if self.ring is not None else self.sun + 2 * self.planet

    @property
    def ratio(self) -> float:
        """Sun turns per carrier turn with the ring held (Willis equation)."""
        return 1.0 + self.ring_teeth / self.sun


GROUND_Z = -12.0
MATERIALS = {
    "steel": MaterialSpec("steel", "#b9bec4", roughness=0.30, metallic=1.0),
    "dark_steel": MaterialSpec("dark_steel", "#5b6168", roughness=0.42, metallic=1.0),
    "bronze": MaterialSpec("bronze", "#c08a4a", roughness=0.34, metallic=1.0),
    "aluminium": MaterialSpec("aluminium", "#d5d8da", roughness=0.38, metallic=1.0),
}
DENSITY = {"steel": 7.85, "dark_steel": 7.85, "bronze": 8.8, "aluminium": 2.7}


def _carrier_outline(orbit: float, count: int, reach: float) -> list[P2]:
    """Hub, one arm per planet with a boss over its pin, rounded ends."""
    hub, boss, half, turn = 17.0, 11.0, 6.0, TAU / count
    side: list[P2] = []  # x along the arm, y to its left, from the tip back to the hub
    side += [(reach - 6 + 6 * math.cos(a), 6 * math.sin(a)) for a in (math.radians(d) for d in range(0, 91, 15))]
    start = math.asin(half / boss)
    side += [(orbit + boss * math.cos(a), boss * math.sin(a))
             for a in (start + (math.pi - 2 * start) * i / 10 for i in range(11))]
    foot = math.asin(half / hub)
    side += [(hub * math.cos(a), hub * math.sin(a)) for a in (foot + (turn / 2 - foot) * i / 5 for i in range(5))]
    arm = [(x, -y) for x, y in reversed(side[1:])] + side
    points = []
    for k in range(count):
        c, s = math.cos(k * turn), math.sin(k * turn)
        points += [(x * c - y * s, x * s + y * c) for x, y in arm]
        c, s = math.cos((k + 0.5) * turn), math.sin((k + 0.5) * turn)
        points.append((hub * c, hub * s))
    return points


def build_planetary(spec: PlanetarySpec = PlanetarySpec()) -> Assembly:
    """Model and mate the train. Call ``solve`` on the result to pose it."""
    share = spec.backlash_mm / 2.0
    sun = GearSpec(spec.module, spec.sun, thinning=share)
    planet = GearSpec(spec.module, spec.planet, thinning=share)
    ring = GearSpec(spec.module, spec.ring_teeth, internal=True, thinning=share, flank_segments=5)
    orbit = sun.pitch_radius + planet.pitch_radius
    rim = ring.root_radius + 9.5
    reach = rim + 40.0

    asm = Assembly()

    def top(z: float) -> Connector:
        return Connector((0.0, 0.0, z))

    r_base = rim + 66.0
    asm.add(Part("base", loft([(circle(8.2, 96), -12.0), (circle(8.2, 96), 0.0), (circle(r_base - 2, 96), 0.0),
                               (circle(r_base, 96), -2.0), (circle(r_base, 96), -12.0)], closed=True),
                 "aluminium", connectors={"top": top(0.0)}))

    teeth, n = ring.outline(), len(ring.outline())
    asm.add(Part("ring", loft([(inset(teeth, -0.45), 0.0), (teeth, 0.45), (teeth, 13.55), (inset(teeth, -0.45), 14.0),
                               (circle(rim - 1.2, n), 14.0), (circle(rim, n), 12.8), (circle(rim, n), 0.0)], closed=True),
                 "dark_steel", ring, {"axis": Connector()}))

    teeth, n = sun.outline(), len(sun.outline())
    asm.add(Part("sun", loft([(circle(7.4, n), -10.0), (circle(8.0, n), -9.4), (circle(8.0, n), 0.0),
                              (circle(12.0, n), 0.0), (circle(12.0, n), 1.4), (inset(teeth, 0.45), 1.4),
                              (teeth, 1.85), (teeth, 12.95), (inset(teeth, 0.45), 13.4), (circle(10.0, n), 13.4),
                              (circle(9.0, n), 14.4), (circle(9.0, n), 17.0)]),
                 "steel", sun, {"axis": Connector(), "top": top(17.0)}))

    plan = _carrier_outline(orbit, spec.planets, reach)
    pins = {f"pin{k + 1}": Connector((orbit * math.cos(TAU * k / spec.planets), orbit * math.sin(TAU * k / spec.planets), 0.0))
            for k in range(spec.planets)}
    asm.add(Part("carrier", loft([(inset(plan, 0.7), 0.0), (plan, 0.7), (plan, 4.3), (inset(plan, 0.7), 5.0)]),
                 "dark_steel", connectors={"axis": Connector(), "top": top(5.0), **pins}))
    asm.add(Part("dial", loft([(circle(rim + 10, 144), 0.0), (circle(rim + 10, 144), 4.2), (circle(rim + 10.8, 144), 5.0),
                               (circle(rim + 45.2, 144), 5.0), (circle(rim + 46, 144), 4.2), (circle(rim + 46, 144), 0.0)],
                              closed=True), "aluminium", connectors={"axis": Connector()}))
    asm.mate(Coaxial("base.top", "ring.axis"), Planar("base.top", "ring.axis"), Angle("base.top", "ring.axis"),
             Coaxial("base.top", "sun.axis"), Planar("base.top", "sun.axis"),
             Coaxial("sun.axis", "carrier.axis"), Planar("sun.top", "carrier.axis"),
             Coaxial("carrier.axis", "dial.axis"), Planar("carrier.top", "dial.axis"),
             Angle("carrier.axis", "dial.axis"))

    teeth, n = planet.outline(), len(planet.outline())
    web = planet.root_radius - 3.2
    wheel = loft([(circle(6.1, n), 0.0), (inset(teeth, 0.45), 0.0), (teeth, 0.45), (teeth, 11.55),
                  (inset(teeth, 0.45), 12.0), (circle(web, n), 12.0), (circle(web - 0.8, n), 10.2),
                  (circle(11.0, n), 10.2), (circle(10.6, n), 12.6), (circle(6.7, n), 12.6), (circle(6.1, n), 12.0)],
                 closed=True)
    pin_mesh = loft([(circle(7.6, 64), -1.0), (circle(8.0, 64), -0.6), (circle(8.0, 64), 0.0),
                     (circle(5.9, 64), 0.0), (circle(5.9, 64), 15.6)])
    for k in range(1, spec.planets + 1):
        asm.add(Part(f"pin{k}", pin_mesh, "steel", connectors={"axis": Connector(), "top": top(15.6)}))
        asm.add(Part(f"planet{k}", wheel, "bronze", planet, {"axis": Connector()}))
        asm.mate(Coaxial(f"carrier.pin{k}", f"pin{k}.axis"), Planar(f"carrier.pin{k}", f"pin{k}.top"),
                 Angle(f"carrier.pin{k}", f"pin{k}.axis"),
                 Coaxial(f"pin{k}.axis", f"planet{k}.axis"), Planar(f"pin{k}.axis", f"planet{k}.axis"),
                 GearMesh("sun.axis", f"planet{k}.axis"), GearMesh("ring.axis", f"planet{k}.axis"))
    return asm


def drive_sun(asm: Assembly, degrees: float) -> dict[str, Any]:
    """Turn the input and let the mates place everything else.

    A mesh looks the same after one whole tooth, so a big jump could settle with
    the carrier left behind. Turn there in steps of at most a third of a tooth.
    """
    start, pitch = asm.driven_deg, 360.0 / asm.parts["sun"].gear.teeth
    steps = max(1, math.ceil(abs(degrees - start) / (pitch / 3.0) - 1e-9))
    for i in range(1, steps + 1):
        report = asm.solve([Angle("base.top", "sun.axis", start + (degrees - start) * i / steps)])
    asm.driven_deg = degrees
    return report


def exact_poses(spec: PlanetarySpec, sun_turns: float) -> dict[str, float]:
    """Closed-form angles in radians (used by the page, checked against the solver)."""
    carrier = TAU * sun_turns / spec.ratio
    return {"sun": TAU * sun_turns, "carrier": carrier,
            "planet_spin": -carrier * (spec.ring_teeth / spec.planet - 1.0)}


# ---------------------------------------------------------------------------
# Geometric verification of a gear pair
# ---------------------------------------------------------------------------

def section(mesh: Mesh, z: float) -> list[tuple[P2, P2]]:
    """Cut a mesh with a horizontal plane; returns the cut as line segments."""
    out = []
    for tri in mesh.triangles:
        p = [mesh.vertices[i] for i in tri]
        cut = []
        for a, b in ((p[0], p[1]), (p[1], p[2]), (p[2], p[0])):
            if (a[2] > z) != (b[2] > z):
                t = (z - a[2]) / (b[2] - a[2])
                cut.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        if len(cut) == 2 and math.dist(cut[0], cut[1]) > 1e-9:
            out.append((cut[0], cut[1]))
    return out


def free_play(moving: Sequence[tuple[P2, P2]], fixed: Sequence[tuple[P2, P2]], pivot: P2,
              zone_mm: float) -> tuple[float, float]:
    """How far ``moving`` can turn about ``pivot`` each way before touching ``fixed``.

    First contact between two polygons always involves a vertex of one, so the
    answer comes from exact circle-segment intersections, not from stepping.
    Returns (counter-clockwise, clockwise) in radians.
    """
    def polar(p: P2) -> tuple[float, float]:
        return math.hypot(p[0] - pivot[0], p[1] - pivot[1]), math.atan2(p[1] - pivot[1], p[0] - pivot[0])

    limits = [math.inf, math.inf]
    reach = max(polar(p)[0] for s in moving for p in s) + 1e-6
    near_fixed = [s for s in fixed if min(polar(s[0])[0], polar(s[1])[0]) <= reach]
    if not near_fixed:
        return math.inf, math.inf
    fixed_points = {p for s in near_fixed for p in s}
    near_moving = [s for s in moving
                   if min(math.dist(s[0], q) for q in fixed_points) <= zone_mm]
    moving_points = {p for s in near_moving for p in s}
    for points, segments, sign in ((moving_points, near_fixed, 1.0), (fixed_points, near_moving, -1.0)):
        rings = [(polar(p), p) for p in points]
        for a, b in segments:
            ax, ay, bx, by = a[0] - pivot[0], a[1] - pivot[1], b[0] - pivot[0], b[1] - pivot[1]
            dx, dy = bx - ax, by - ay
            qa, qb, aa = dx * dx + dy * dy, ax * dx + ay * dy, ax * ax + ay * ay
            top = max(math.sqrt(aa), math.hypot(bx, by))
            low2 = aa - qb * qb / qa if 0.0 <= -qb <= qa else min(aa, bx * bx + by * by)
            for (r, angle), _ in rings:
                if r > top or r * r < low2:
                    continue
                disc = qb * qb - qa * (aa - r * r)
                if disc < 0.0:
                    continue
                for root in (math.sqrt(disc), -math.sqrt(disc)):
                    t = (-qb + root) / qa
                    if 0.0 <= t <= 1.0:
                        gap = sign * (math.atan2(ay + t * dy, ax + t * dx) - angle)
                        gap -= TAU * round(gap / TAU)
                        if gap >= 0.0:
                            limits[0] = min(limits[0], gap)
                        if gap <= 0.0:
                            limits[1] = min(limits[1], -gap)
    return limits[0], limits[1]


@dataclass(frozen=True)
class TrainLimits:
    max_penetration_mm: float = 0.0
    backlash_error_mm: float = 0.03
    ratio_error: float = 1e-6
    min_contact_ratio: float = 1.2
    max_residual_mm: float = 1e-5


def verify_train(spec: PlanetarySpec = PlanetarySpec(), *, steps: int = 12, limits: TrainLimits = TrainLimits(),
                 tamper: Callable[[Assembly], None] | None = None) -> dict[str, Any]:
    """Sweep one full tooth pitch of the sun and report what the geometry does.

    ``tamper`` edits the solved assembly before every measurement. Tests use it
    to prove that a bad build is rejected.
    """
    asm = build_planetary(spec)
    solved = drive_sun(asm, 0.0)
    mobility = asm.mobility()
    start = asm.poses["carrier"].z_angle()
    pitch = 360.0 / spec.sun
    names = [f"planet{k}" for k in range(1, spec.planets + 1)]
    pairs = {f"{mate}/{p}": {"penetration_mm": 0.0, "gap_mm": math.inf, "backlash_mm": [], "steps": 0}
             for mate in ("sun", "ring") for p in names}
    residual, ratio_error = solved["max_residual_mm"], 0.0
    for i in range(steps + 1):
        turned = pitch * i / steps
        residual = max(residual, drive_sun(asm, turned)["max_residual_mm"])
        carrier = math.degrees(asm.poses["carrier"].z_angle() - start)
        if i:
            ratio_error = max(ratio_error, abs(turned / carrier - spec.ratio))
        held = dict(asm.poses)
        if tamper:
            tamper(asm)
        placed = {p.name: p.mesh for p in asm.placed() if p.name in ("sun", "ring", *names)}
        cuts = {name: section(mesh, 7.0) for name, mesh in placed.items()}
        for key, row in pairs.items():
            mate, planet = key.split("/")
            hit = clearance(placed[mate], placed[planet])
            pose = asm.poses[planet]
            ccw, cw = free_play(cuts[planet], cuts[mate], pose.t[:2], 3.0 * spec.module)
            radius = spec.module * spec.planet / 2.0
            row["penetration_mm"] = max(row["penetration_mm"], hit["penetration_mm"])
            row["gap_mm"] = min(row["gap_mm"], hit["gap_mm"])
            row["backlash_mm"].append((ccw + cw) * radius)
            row["steps"] += 1
        asm.poses = held
    for row in pairs.values():
        play = row.pop("backlash_mm")
        row["backlash_min_mm"], row["backlash_max_mm"] = min(play), max(play)
    share = spec.backlash_mm / 2.0
    gears = {"sun": GearSpec(spec.module, spec.sun, thinning=share),
             "planet": GearSpec(spec.module, spec.planet, thinning=share),
             "ring": GearSpec(spec.module, spec.ring_teeth, internal=True, thinning=share)}
    facts = {"sun/planet": pair_facts(gears["sun"], gears["planet"]),
             "ring/planet": pair_facts(gears["ring"], gears["planet"])}
    report = _rounded({
        "teeth": {"sun": spec.sun, "planet": spec.planet, "ring": spec.ring_teeth, "planets": spec.planets},
        "module_mm": spec.module, "design_backlash_mm": spec.backlash_mm, "ratio": spec.ratio,
        "assembly_condition": (spec.sun + spec.ring_teeth) / spec.planets, "analytic": facts,
        "swept_sun_deg": pitch, "positions": steps + 1, "mobility": mobility,
        "max_residual_mm": residual, "ratio_error": ratio_error, "pairs": pairs,
    })
    return {**report, "limits": asdict(limits), **_judge(report, limits)}


def _judge(r: Mapping[str, Any], lim: TrainLimits) -> dict[str, Any]:
    checks = [
        make_check("ratio_error", r["ratio_error"], "<=", lim.ratio_error),
        make_check("mobility", r["mobility"], "==", 1),
        make_check("max_residual_mm", r["max_residual_mm"], "<=", lim.max_residual_mm),
        make_check("whole_planet_spacing", r["assembly_condition"] % 1.0, "==", 0.0),
    ]
    for name, f in r["analytic"].items():
        checks.append(make_check(f"contact_ratio:{name}", f["contact_ratio"], ">=", lim.min_contact_ratio))
        checks.append(make_check(f"involute_everywhere:{name}", f["involute_everywhere"], "==", True))
    low, high = (r["design_backlash_mm"] + s * lim.backlash_error_mm for s in (-1, 1))
    for name, p in r["pairs"].items():
        checks.append(make_check(f"penetration_mm:{name}", p["penetration_mm"], "<=", lim.max_penetration_mm))
        checks.append(make_check(f"backlash_min_mm:{name}", p["backlash_min_mm"], ">=", round(low, 6)))
        checks.append(make_check(f"backlash_max_mm:{name}", p["backlash_max_mm"], "<=", round(high, 6)))
    return {"checks": checks, "verdict": "pass" if all(c["passed"] for c in checks) else "reject"}


AT_REST = Tolerances(max_penetration_mm=1e-6, require_supported=True, min_support_margin_mm=50.0)


def train_receipt(spec: PlanetarySpec = PlanetarySpec(), *, steps: int = 12, signing_key: str = "") -> dict[str, Any]:
    """Seal the sweep together with a whole-assembly spatial receipt."""
    asm = build_planetary(spec)
    drive_sun(asm, 0.0)
    parts = asm.placed()
    spatial = build_spatial_receipt(
        parts, AT_REST, title="planetary train at rest", ground_z=GROUND_Z, exact_within_mm=1.0,
        densities={name: DENSITY[p.material] for name, p in asm.parts.items()})
    sweep = verify_train(spec, steps=steps)
    both = sweep["verdict"] == "pass" and spatial["verdict"] == "pass"
    return build_signed_receipt(TOOL, {"spec": _rounded(asdict(spec)), "sweep": sweep, "at_rest": spatial,
                                       "verdict": "pass" if both else "reject"}, signing_key=signing_key)


def verify_train_receipt(receipt: Mapping[str, Any], *, signing_key: str = "") -> tuple[bool, list[str]]:
    """Check both seals and recompute both verdicts from the recorded numbers.

    The limits come from this module, never from the receipt. Without a key,
    invented measurements that agree with each other still pass: only the
    signature, or running ``verify_train`` again, shows who measured what.
    """
    ok, errors = verify_signed_receipt(dict(receipt), expected_tool=TOOL, signing_key=signing_key)
    if not ok:
        return False, errors
    try:
        sweep, rest = receipt["sweep"], receipt["at_rest"]
        judged = _judge(sweep, TrainLimits())
        if sweep["limits"] != asdict(TrainLimits()):
            errors.append("sweep limits are not the factory's limits")
        if rest.get("tolerances") != _rounded(asdict(AT_REST)):
            errors.append("at-rest tolerances are not the factory's tolerances")
        if by_check(judged["checks"]) != by_check(sweep["checks"]) or judged["verdict"] != sweep["verdict"]:
            errors.append("sweep verdict does not follow from its measurements")
        errors += verify_spatial_receipt(rest)[1]
        want = "pass" if judged["verdict"] == rest["verdict"] == "pass" else "reject"
        if receipt["verdict"] != want:
            errors.append(f"verdict should be {want!r}")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append(f"receipt is malformed: {type(exc).__name__}: {exc}")
    return not errors, errors


def export_train(path: Path, *, exploded: bool = False, spec: PlanetarySpec = PlanetarySpec()) -> Path:
    """Write the posed (or exploded) train as a binary glTF file."""
    asm = build_planetary(spec)
    drive_sun(asm, 0.0)
    return export_glb(asm.placed(asm.exploded() if exploded else None), MATERIALS, Path(path))


def with_ring(spec: PlanetarySpec, teeth: int) -> PlanetarySpec:
    """The same train with a different ring, for what-if checks."""
    return replace(spec, ring=teeth)
