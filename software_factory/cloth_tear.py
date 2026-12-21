"""Rattle Cloth Tear: clean-room Verlet/XPBD cloth tearing + knit unravelling.

Inspiration only: a social-media reel showing tights/fabric physics
(stretch, transparency under strain, tearing, knit runs). No code, assets,
textures, or models from that reel or any third party are copied or bundled.
The demo garment here is a tasteful hoodie front panel + sleeve tube.

Method (primary sources, implemented from the published equations):
- Verlet integration + iterative distance-constraint relaxation
  (Jakobsen, "Advanced Character Physics", GDC 2001; position-based
  dynamics, Mueller et al. 2007).
- XPBD compliance + Lagrange multipliers, giving constraint force
  estimates f = lambda / dt^2 usable for tearing decisions
  (Macklin, Mueller, Chentanez, "XPBD", MIG 2016,
  doi:10.1145/2994258.2994272).
- Tear criterion on estimated yarn strain/stress rather than the
  length-constrained length alone, with irreversible damage past yield
  (cf. Metaaphanon et al., tearing with length-constrained yarn models).
- Knit laddering/run: a broken thread or dropped stitch frees a loop,
  which slides through the neighbour below in the same wale column in a
  domino sequence; onset and arrest are gated by a tension threshold
  set by stitch curvature/friction, and growth relaxes tension
  (Faulconnier et al., "Laddering of a knitted fabric: a
  topology-induced failure", arXiv:2604.20580).

Honest labelling: this is a game-grade constraint model, not a yarn-level
finite-element textile solver. Strain transparency and skin/fabric blend
are shading models (area-stretch thinning), not measured optics.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

Vec3 = tuple[float, float, float]
_ZERO: Vec3 = (0.0, 0.0, 0.0)
SCHEMA = "rattle-cloth-tear/1"


def _add(a: Vec3, b: Vec3) -> Vec3: return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a: Vec3, b: Vec3) -> Vec3: return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _scale(a: Vec3, s: float) -> Vec3: return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a: Vec3, b: Vec3) -> float: return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _norm(a: Vec3) -> float: return math.sqrt(_dot(a, a))
def _clamp(v: float, lo: float, hi: float) -> float: return lo if v < lo else hi if v > hi else v


@dataclass
class TearMaterial:
    """Fabric failure + shading parameters (SI-ish, tuned per garment)."""
    name: str = "hoodie-fleece"
    tear_strain: float = 0.85          # stick breaks at rest*(1+tear_strain)
    yield_strain: float = 0.35         # damage accumulates past this
    damage_rate: float = 2.5           # damage/s at yield_strain*2
    compliance: float = 2e-6           # XPBD alpha (m/N), structural
    shear_compliance: float = 8e-6
    bend_compliance: float = 6e-5
    stress_concentration: float = 0.55  # neighbour threshold cut near a tear tip
    base_alpha: float = 0.96           # fabric opacity at rest
    min_alpha: float = 0.35            # most transparent under extreme stretch
    knit_threshold: float = 0.30       # tension (strain units) to propagate a run
    knit_friction: float = 0.45        # arrests run as tension relaxes
    def __post_init__(self) -> None:
        if not (0 < self.yield_strain < self.tear_strain):
            raise ValueError("need 0 < yield_strain < tear_strain")
        if not (0.0 < self.min_alpha <= self.base_alpha <= 1.0):
            raise ValueError("need 0 < min_alpha <= base_alpha <= 1")


@dataclass
class Point:
    pos: Vec3
    prev: Vec3 = _ZERO
    inv_mass: float = 1.0
    pinned: bool = False
    pin_pos: Vec3 | None = None
    grab_pos: Vec3 | None = None     # sticky-finger target while grabbed
    col: int = -1                     # wale column (knit)
    row: int = -1                     # course row (knit)
    def __post_init__(self) -> None:
        self.prev = self.pos
        if self.pinned and self.pin_pos is None:
            self.pin_pos = self.pos


@dataclass
class Stick:
    a: int
    b: int
    rest: float
    compliance: float
    kind: str = "structural"          # structural|shear|bend|seam|yarn
    alive: bool = True
    damage: float = 0.0               # 0..1 irreversible
    strain: float = 0.0
    force: float = 0.0                # XPBD lambda/dt^2 estimate (N)
    torn_at: float | None = None
    torn_reason: str = ""


@dataclass
class TearEvent:
    time: float
    stick: int
    a: int
    b: int
    strain: float
    force: float
    reason: str                       # overstrain|damage|knit-run|cut


class TearCloth:
    """Verlet grid + XPBD sticks + tearing + knit-run unravelling."""

    def __init__(self, points: list[Point], sticks: list[Stick],
                 triangles: Sequence[tuple[int, int, int]] = (),
                 material: TearMaterial | None = None,
                 gravity: Vec3 = (0.0, -9.81, 0.0), damping: float = 0.985,
                 substeps: int = 4, name: str = "tear-cloth") -> None:
        if len(points) < 4 or not sticks:
            raise ValueError("need >=4 points and >=1 stick")
        self.points, self.sticks = points, sticks
        self.triangles = [tuple(t) for t in triangles]
        self.material = material or TearMaterial()
        self.gravity, self.damping = gravity, damping
        self.substeps, self.name = max(1, substeps), name
        self.time = 0.0
        self.wind: Vec3 = _ZERO
        self.events: list[TearEvent] = []
        self._lambdas = [0.0] * len(sticks)
        # adjacency for stress concentration / crack tips
        self._neighbours: list[set[int]] = [set() for _ in sticks]
        by_point: dict[int, list[int]] = {}
        for i, s in enumerate(sticks):
            by_point.setdefault(s.a, []).append(i)
            by_point.setdefault(s.b, []).append(i)
        for i, s in enumerate(sticks):
            for p in (s.a, s.b):
                self._neighbours[i].update(by_point[p])
            self._neighbours[i].discard(i)
        self._dead_neighbours = [0] * len(sticks)
        # knit-run state: set of (col,row) freed loops, active run heads
        self.freed_loops: set[tuple[int, int]] = set()
        self.run_heads: dict[int, int] = {}   # col -> next row to free
        self.unravelled_yarn_m = 0.0
        self._grid: dict[tuple[int, int], int] = {
            (p.col, p.row): i for i, p in enumerate(points) if p.col >= 0}

    # -- interaction ------------------------------------------------------
    def grab(self, point: int, target: Vec3) -> None:
        self.points[point].grab_pos = target

    def release(self, point: int) -> None:
        self.points[point].grab_pos = None

    def nearest_point(self, target: Vec3) -> int:
        return min(range(len(self.points)),
                   key=lambda i: _norm(_sub(self.points[i].pos, target)))

    def cut(self, center: Vec3, radius: float) -> int:
        """Scissor cut: kill sticks whose midpoint is within radius."""
        n = 0
        for i, s in enumerate(self.sticks):
            if not s.alive:
                continue
            mid = _scale(_add(self.points[s.a].pos, self.points[s.b].pos), 0.5)
            if _norm(_sub(mid, center)) <= radius:
                self._kill(i, "cut")
                n += 1
        return n

    def seed_knit_run(self, col: int, row: int) -> bool:
        """Drop a stitch: free loop (col,row); run propagates down the wale."""
        if (col, row) not in self._grid:
            return False
        self._free_loop(col, row)
        self.run_heads[col] = row + 1
        return True

    # -- internals --------------------------------------------------------
    def _kill(self, idx: int, reason: str) -> None:
        s = self.sticks[idx]
        if not s.alive:
            return
        s.alive, s.torn_at, s.torn_reason = False, self.time, reason
        for j in self._neighbours[idx]:
            self._dead_neighbours[j] += 1
        self.events.append(TearEvent(self.time, idx, s.a, s.b, s.strain, s.force, reason))

    def _free_loop(self, col: int, row: int) -> None:
        if (col, row) in self.freed_loops:
            return
        self.freed_loops.add((col, row))
        idx = self._grid.get((col, row))
        if idx is None:
            return
        # vertical yarn stick to loop below dies; freed yarn length accrues
        for i, s in enumerate(self.sticks):
            if s.alive and s.kind in ("structural", "yarn") and idx in (s.a, s.b):
                other = self.points[s.b if s.a == idx else s.a]
                if other.col == col and other.row == row + 1:
                    self.unravelled_yarn_m += s.rest
                    self._kill(i, "knit-run")

    def _column_tension(self, col: int) -> float:
        """Mean tensile strain of surviving vertical sticks in a wale."""
        vals = []
        for s in self.sticks:
            if not s.alive:
                continue
            pa, pb = self.points[s.a], self.points[s.b]
            if pa.col == col and pb.col == col and pa.row != pb.row:
                vals.append(max(0.0, s.strain))
        return statistics.fmean(vals) if vals else 0.0

    def _propagate_runs(self, dt: float) -> None:
        m = self.material
        for col in list(self.run_heads):
            row = self.run_heads[col]
            if (col, row) not in self._grid:
                del self.run_heads[col]
                continue
            # tension relaxes as freed yarn length grows (arrest mechanism)
            relax = m.knit_friction * 0.02 * len(self.freed_loops)
            tension = self._column_tension(col) + 0.45 - relax
            # 0.45 = pre-stress of a worn garment; threshold gates onset/arrest
            if tension > m.knit_threshold:
                self._free_loop(col, row)
                self.run_heads[col] = row + 1
            # else: arrested this step; stays armed if tension returns

    def _tear_threshold(self, idx: int) -> float:
        """Effective tear strain, lowered near existing tear tips."""
        m = self.material
        cut = m.stress_concentration * min(1.0, self._dead_neighbours[idx] / 4.0)
        return m.tear_strain * (1.0 - 0.6 * cut) * (1.0 - 0.5 * self.sticks[idx].damage)

    # -- solver -----------------------------------------------------------
    def step(self, dt: float = 1.0 / 60.0) -> None:
        if dt <= 0:
            raise ValueError("dt must be > 0")
        h = dt / self.substeps
        for _ in range(self.substeps):
            self.time += h
            accel = _add(self.gravity, self.wind)
            for p in self.points:
                if p.pinned:
                    p.pos = p.prev = p.pin_pos  # type: ignore[assignment]
                    continue
                if p.grab_pos is not None:
                    p.prev, p.pos = p.pos, p.grab_pos
                    continue
                vel = _scale(_sub(p.pos, p.prev), self.damping)
                p.prev = p.pos
                p.pos = _add(_add(p.pos, vel), _scale(accel, h * h))
            self._lambdas = [0.0] * len(self.sticks)
            pts, hh = self.points, h * h
            sqrt = math.sqrt
            for i, s in enumerate(self.sticks):
                if not s.alive:
                    continue
                pa, pb = pts[s.a], pts[s.b]
                wa = 0.0 if (pa.pinned or pa.grab_pos is not None) else pa.inv_mass
                wb = 0.0 if (pb.pinned or pb.grab_pos is not None) else pb.inv_mass
                if wa + wb == 0.0:
                    continue
                ax, ay, az = pa.pos
                bx, by, bz = pb.pos
                dx, dy, dz = ax - bx, ay - by, az - bz
                dist = sqrt(dx * dx + dy * dy + dz * dz)
                if dist == 0.0:
                    continue
                s.strain = dist / s.rest - 1.0
                alpha_tilde = s.compliance / hh
                d_lambda = (-(dist - s.rest) - alpha_tilde * self._lambdas[i]) / (
                    wa + wb + alpha_tilde)
                self._lambdas[i] += d_lambda
                s.force = abs(self._lambdas[i]) / hh
                k = d_lambda / dist
                pa.pos = (ax + dx * k * wa, ay + dy * k * wa, az + dz * k * wa)
                pb.pos = (bx - dx * k * wb, by - dy * k * wb, bz - dz * k * wb)
            # damage + tearing (after solve, on estimated strain)
            m = self.material
            for i, s in enumerate(self.sticks):
                if not s.alive or s.kind == "bend" or s.strain <= m.yield_strain:
                    continue
                s.damage = min(1.0, s.damage + m.damage_rate * h *
                               (s.strain - m.yield_strain) / m.yield_strain)
                if s.strain > self._tear_threshold(i):
                    self._kill(i, "overstrain" if s.damage < 1.0 else "damage")
                elif s.damage >= 1.0:
                    self._kill(i, "damage")
        self._propagate_runs(dt)

    def simulate(self, steps: int, dt: float = 1.0 / 60.0) -> dict[str, Any]:
        for _ in range(steps):
            self.step(dt)
        return self.report()

    def pull(self, point: int, target: Vec3, steps: int = 90,
             dt: float = 1.0 / 60.0, hold_steps: int = 30) -> dict[str, Any]:
        """Sticky-finger pull with a smooth ramp (instant teleports shred)."""
        start = self.points[point].pos
        for i in range(steps):
            t = (i + 1) / steps
            ease = t * t * (3 - 2 * t)
            self.grab(point, tuple(start[k] + (target[k] - start[k]) * ease
                                   for k in range(3)))  # type: ignore[arg-type]
            self.step(dt)
        for _ in range(hold_steps):
            self.step(dt)
        return self.report()

    # -- shading model ----------------------------------------------------
    def vertex_strain(self) -> list[float]:
        acc = [0.0] * len(self.points)
        cnt = [0] * len(self.points)
        for s in self.sticks:
            if s.alive and s.kind == "structural":
                for p in (s.a, s.b):
                    acc[p] += max(0.0, s.strain)
                    cnt[p] += 1
        return [acc[i] / cnt[i] if cnt[i] else 0.0 for i in range(len(self.points))]

    def vertex_alpha(self) -> list[float]:
        """Stretch thins fabric: opacity falls with area strain (shader attr)."""
        m = self.material
        out = []
        for strain in self.vertex_strain():
            area = (1.0 + strain) ** 2
            out.append(_clamp(m.base_alpha / area, m.min_alpha, m.base_alpha))
        return out

    def skin_blend(self) -> list[float]:
        """0 = pure fabric, 1 = skin/underlayer shows through (shader mix)."""
        m = self.material
        span = max(1e-9, m.base_alpha - m.min_alpha)
        return [_clamp((m.base_alpha - a) / span, 0.0, 1.0) for a in self.vertex_alpha()]

    def alive_triangles(self) -> list[tuple[int, int, int]]:
        """Triangles whose 3 structural edges survive (tear opens real holes)."""
        alive_edges = {tuple(sorted((s.a, s.b))) for s in self.sticks if s.alive}
        return [t for t in self.triangles
                if all(tuple(sorted(e)) in alive_edges
                       for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))]

    # -- reporting --------------------------------------------------------
    def report(self) -> dict[str, Any]:
        alive = [s for s in self.sticks if s.alive]
        payload: dict[str, Any] = {
            "schema": SCHEMA, "name": self.name, "material": self.material.name,
            "time": round(self.time, 6),
            "points": len(self.points), "sticks": len(self.sticks),
            "alive_sticks": len(alive), "torn_sticks": len(self.sticks) - len(alive),
            "tear_events": len(self.events),
            "freed_loops": len(self.freed_loops),
            "unravelled_yarn_m": round(self.unravelled_yarn_m, 6),
            "max_strain": round(max((s.strain for s in alive), default=0.0), 6),
            "mean_alpha": round(statistics.fmean(self.vertex_alpha()), 6),
            "min_alpha": round(min(self.vertex_alpha()), 6),
            "alive_triangles": len(self.alive_triangles()),
            "triangles": len(self.triangles),
            "positions_sha256": hashlib.sha256(json.dumps(
                [[round(c, 9) for c in p.pos] for p in self.points],
                separators=(",", ":")).encode()).hexdigest(),
        }
        payload["receipt_sha256"] = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return payload


# ---------------------------------------------------------------------------
# Garment factories (tasteful: hoodie panel + sleeve tube)
# ---------------------------------------------------------------------------

def _grid_sticks(nx: int, ny: int, pts: list[Point], m: TearMaterial,
                 wrap_x: bool = False) -> tuple[list[Stick], list[tuple[int, int, int]]]:
    def idx(c: int, r: int) -> int: return r * nx + (c % nx)
    sticks: list[Stick] = []
    def add(a: int, b: int, kind: str, comp: float) -> None:
        rest = _norm(_sub(pts[a].pos, pts[b].pos))
        if rest > 0:
            sticks.append(Stick(a, b, rest, comp, kind))
    cols = range(nx) if wrap_x else range(nx - 1)
    for r in range(ny):
        for c in cols:
            add(idx(c, r), idx(c + 1, r), "structural", m.compliance)
    for r in range(ny - 1):
        for c in range(nx):
            add(idx(c, r), idx(c, r + 1), "yarn", m.compliance)
    for r in range(ny - 1):
        for c in cols:
            add(idx(c, r), idx(c + 1, r + 1), "shear", m.shear_compliance)
            add(idx(c + 1, r), idx(c, r + 1), "shear", m.shear_compliance)
    for r in range(ny):
        for c in (range(nx) if wrap_x else range(nx - 2)):
            add(idx(c, r), idx(c + 2, r), "bend", m.bend_compliance)
    for r in range(ny - 2):
        for c in range(nx):
            add(idx(c, r), idx(c, r + 2), "bend", m.bend_compliance)
    tris = []
    for r in range(ny - 1):
        for c in cols:
            a, b, cc, d = idx(c, r), idx(c + 1, r), idx(c, r + 1), idx(c + 1, r + 1)
            tris += [(a, cc, b), (b, cc, d)]
    return sticks, tris


def make_hoodie_panel(nx: int = 24, ny: int = 28, width: float = 0.62,
                      height: float = 0.78, material: TearMaterial | None = None,
                      pin_top: bool = True) -> TearCloth:
    """Hoodie front panel hanging from the shoulder line (top row pinned)."""
    m = material or TearMaterial()
    pts = []
    for r in range(ny):
        for c in range(nx):
            x = -width / 2 + width * c / (nx - 1)
            y = 1.45 - height * r / (ny - 1)
            z = 0.16 + 0.02 * math.sin(math.pi * c / (nx - 1))  # chest curve
            pts.append(Point((x, y, z), inv_mass=6.0,
                             pinned=pin_top and r == 0, col=c, row=r))
    sticks, tris = _grid_sticks(nx, ny, pts, m)
    return TearCloth(pts, sticks, tris, m, name="hoodie-panel")


def make_sleeve(nx: int = 18, ny: int = 24, radius: float = 0.085,
                length: float = 0.58, material: TearMaterial | None = None) -> TearCloth:
    """Sleeve tube around an arm axis (top ring pinned at shoulder)."""
    m = material or TearMaterial(name="sleeve-knit", tear_strain=0.7,
                                 yield_strain=0.3, knit_threshold=0.26)
    pts = []
    for r in range(ny):
        for c in range(nx):
            theta = 2 * math.pi * c / nx
            taper = 1.0 - 0.25 * r / (ny - 1)
            pts.append(Point((0.34 + radius * taper * math.cos(theta),
                              1.42 - length * r / (ny - 1),
                              radius * taper * math.sin(theta)),
                             inv_mass=8.0, pinned=r == 0, col=c, row=r))
    sticks, tris = _grid_sticks(nx, ny, pts, m, wrap_x=True)
    return TearCloth(pts, sticks, tris, m, name="sleeve")


# ---------------------------------------------------------------------------
# Neural-cloth integration (existing cloth.LearnedCorrector, gated)
# ---------------------------------------------------------------------------

def tear_features(cloth: TearCloth) -> tuple[float, ...]:
    """Feature vector for the neural corrector / tear-risk head."""
    alive = [s for s in cloth.sticks if s.alive]
    strains = sorted(max(0.0, s.strain) for s in alive) or [0.0]
    return (
        statistics.fmean(strains), strains[-1],
        strains[min(len(strains) - 1, int(0.95 * len(strains)))],
        len(cloth.events) / max(1, len(cloth.sticks)),
        len(cloth.freed_loops) / max(1, len(cloth.points)),
        statistics.fmean(cloth.vertex_alpha()),
        cloth.unravelled_yarn_m, cloth.time,
    )


def apply_neural_correction(cloth: TearCloth, corrector: Any,
                            features: Sequence[float] | None = None,
                            max_delta_m: float = 0.02) -> Vec3:
    """Apply a gated centroid correction from cloth.LearnedCorrector.

    The corrector is only trusted inside a small clamp; tearing state is
    never modified by the neural path (deterministic solver owns failure).
    """
    delta = corrector.predict(features or tear_features(cloth))
    norm = _norm(delta)
    if norm > max_delta_m:
        delta = _scale(delta, max_delta_m / norm)
    for p in cloth.points:
        if not p.pinned and p.grab_pos is None:
            p.pos = _add(p.pos, delta)
            p.prev = _add(p.prev, delta)
    return delta


def bench(sizes: Sequence[tuple[int, int]] = ((16, 18), (24, 28), (36, 40)),
          steps: int = 60) -> dict[str, Any]:
    rows = []
    for nx, ny in sizes:
        cloth = make_hoodie_panel(nx, ny)
        cloth.seed_knit_run(nx // 2, 4)
        t0 = time.perf_counter()
        cloth.pull(cloth.nearest_point((0.2, 0.8, 0.16)), (0.45, 0.55, 0.35),
                   steps=steps, hold_steps=0)
        elapsed = time.perf_counter() - t0
        rep = cloth.report()
        rows.append({"grid": f"{nx}x{ny}", "points": len(cloth.points),
                     "sticks": len(cloth.sticks), "steps": steps,
                     "ms_per_step": round(elapsed / steps * 1000, 3),
                     "torn": rep["torn_sticks"], "freed_loops": rep["freed_loops"]})
    return {"schema": SCHEMA, "bench": rows,
            "note": "pure-Python stdlib; Rust core is the realtime path"}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        print(json.dumps(bench(), indent=1))
    else:
        demo = make_hoodie_panel()
        demo.seed_knit_run(12, 4)
        print(json.dumps(demo.pull(
            demo.nearest_point((0.2, 0.8, 0.16)), (0.5, 0.5, 0.4),
            steps=120, hold_steps=60), indent=1))
