"""Rattle Cloth: XPBD cloth and soft-body simulation with a learned-correction interface.

Inspiration only: NeDO (Neural Deformable Optimizer, Dalian University of
Technology and NVIDIA authors; upstream ``zhojyu/nedo``, Apache-2.0) showed a
learned solver can deform cloth and soft bodies interactively. No NeDO code,
weights, checkpoints, or data are copied or bundled here. This lane is an
independent, clean-room, stdlib-only implementation of the classic XPBD
(extended position-based dynamics) method plus garment pattern pieces, seams,
drape metrics, deterministic replay with SHA-256 receipts, and a
*deterministic ridge-regression* correction interface fitted from this
simulator's own coarse-vs-fine samples.

Honest labelling: the corrector is NOT a neural network, has no neural
weights, and was not trained on NeDO data. It is a linear surrogate over a
handful of summary features, useful as an interface seam where a real learned
model could later plug in. See ``completeness_inventory()`` for what is
implemented and what is deliberately missing (self-collision, tearing, GPU,
mesh colliders, neural weights).
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

CLOTH_SCHEMA_VERSION = "1.0"
CLOTH_RECEIPT_SCHEMA = "rattle-cloth-1.0"
CORRECTOR_KIND = "deterministic_ridge_regression_surrogate_not_neural_network"
Vec3 = tuple[float, float, float]

_ZERO: Vec3 = (0.0, 0.0, 0.0)


def _finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return val


def _positive(name: str, value: float) -> float:
    val = _finite(name, value)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {value!r})")
    return val


def _non_negative(name: str, value: float) -> float:
    val = _finite(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0 (got {value!r})")
    return val


def _vec3(name: str, value: Sequence[float]) -> Vec3:
    items = tuple(float(v) for v in value)
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{name} must be a finite 3-vector (got {value!r})")
    return items  # type: ignore[return-value]


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def positions_hash(positions: Sequence[Sequence[float]]) -> str:
    """Canonical hash of particle positions rounded to 9 decimals (replay identity)."""
    rounded = [[round(float(c), 9) for c in p] for p in positions]
    return _sha256_hex(_canonical_json_bytes({"positions": rounded}))


def build_cloth_receipt(payload: dict[str, Any], key: str | None = None) -> dict[str, Any]:
    """Build a canonical offline-verifiable SHA-256 (+ optional HMAC-SHA256) receipt."""
    body = dict(payload)
    body.setdefault("schema", CLOTH_RECEIPT_SCHEMA)
    digest = _sha256_hex(_canonical_json_bytes(body))
    receipt = dict(body)
    receipt["payload_sha256"] = digest
    if key:
        receipt["signature_hmac_sha256"] = hmac.new(
            key.encode("utf-8"), digest.encode("utf-8"), hashlib.sha256
        ).hexdigest()
    return receipt


def verify_cloth_receipt(receipt: Any, key: str | None = None) -> tuple[bool, list[str]]:
    """Verify a Rattle Cloth receipt offline using constant-time digest comparison."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]
    expected = receipt.get("payload_sha256")
    if not isinstance(expected, str) or not expected:
        return False, ["receipt missing payload_sha256"]
    body = {
        k: v
        for k, v in receipt.items()
        if k not in ("payload_sha256", "signature_hmac_sha256")
    }
    actual = _sha256_hex(_canonical_json_bytes(body))
    errors: list[str] = []
    if not hmac.compare_digest(actual, expected):
        errors.append("payload_sha256 mismatch")
    if key:
        present = receipt.get("signature_hmac_sha256", "")
        wanted = hmac.new(key.encode("utf-8"), expected.encode("utf-8"), hashlib.sha256).hexdigest()
        if not isinstance(present, str) or not hmac.compare_digest(present, wanted):
            errors.append("signature_hmac_sha256 mismatch")
    return (not errors), errors


def cloth_is_win(
    *,
    max_strain_bps: int,
    strain_budget_bps: int,
    max_penetration_milli: int,
    volume_error_bps: int,
    volume_budget_bps: int,
    replay_identical: bool,
    receipt_verified: bool,
    tamper_detected: bool,
) -> bool:
    """Verdict core mirrored by ``rattle-cloth/src/lib.rt`` (basis points / milliunits)."""
    return (
        strain_budget_bps > 0
        and max_strain_bps <= strain_budget_bps
        and max_penetration_milli <= 1
        and volume_budget_bps > 0
        and volume_error_bps <= volume_budget_bps
        and replay_identical
        and receipt_verified
        and tamper_detected
    )


@dataclass
class Particle:
    pos: Vec3
    vel: Vec3 = _ZERO
    inv_mass: float = 1.0
    pinned: bool = False
    pin_pos: Vec3 | None = None
    prev: Vec3 = _ZERO

    def __post_init__(self) -> None:
        self.pos = _vec3("pos", self.pos)
        self.vel = _vec3("vel", self.vel)
        self.prev = self.pos
        self.inv_mass = _non_negative("inv_mass", self.inv_mass)
        if self.pinned:
            self.pin_pos = _vec3("pin_pos", self.pin_pos if self.pin_pos is not None else self.pos)
            self.pos = self.pin_pos


@dataclass(frozen=True)
class DistanceConstraint:
    a: int
    b: int
    rest: float
    compliance: float = 0.0  # XPBD alpha (m/N); 0 = rigid
    kind: str = "structural"  # structural | shear | bend | seam | edge

    def __post_init__(self) -> None:
        if self.a == self.b or self.a < 0 or self.b < 0:
            raise ValueError(f"constraint endpoints must differ and be >= 0 (got {self.a}, {self.b})")
        _positive("rest", self.rest)
        _non_negative("compliance", self.compliance)
        if self.kind not in ("structural", "shear", "bend", "seam", "edge"):
            raise ValueError(f"unknown constraint kind {self.kind!r}")


@dataclass(frozen=True)
class SphereCollider:
    center: Vec3
    radius: float
    friction: float = 0.2

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _vec3("center", self.center))
        _positive("radius", self.radius)
        if not 0.0 <= _finite("friction", self.friction) <= 1.0:
            raise ValueError("friction must be in [0, 1]")


@dataclass(frozen=True)
class PlaneCollider:
    normal: Vec3 = (0.0, 1.0, 0.0)
    offset: float = 0.0  # feasible half-space: normal . x >= offset
    friction: float = 0.2

    def __post_init__(self) -> None:
        n = _vec3("normal", self.normal)
        length = _norm(n)
        if length == 0.0:
            raise ValueError("plane normal must be non-zero")
        object.__setattr__(self, "normal", _scale(n, 1.0 / length))
        _finite("offset", self.offset)
        if not 0.0 <= _finite("friction", self.friction) <= 1.0:
            raise ValueError("friction must be in [0, 1]")


@dataclass
class ClothConfig:
    gravity: Vec3 = (0.0, -9.81, 0.0)
    wind: Vec3 = _ZERO  # acceleration (m/s^2), not force
    wind_gust: float = 0.0  # deterministic sinusoidal gust amplitude along wind dir
    damping: float = 0.05  # 1/s velocity damping
    substeps: int = 8
    iterations: int = 1  # XPBD: prefer more substeps over more iterations

    def __post_init__(self) -> None:
        self.gravity = _vec3("gravity", self.gravity)
        self.wind = _vec3("wind", self.wind)
        self.wind_gust = _non_negative("wind_gust", self.wind_gust)
        self.damping = _non_negative("damping", self.damping)
        for name in ("substeps", "iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1 (got {value!r})")


class ClothSystem:
    """XPBD particle system: distance/bend/seam constraints, volume, collisions, pins."""

    def __init__(
        self,
        particles: list[Particle],
        constraints: list[DistanceConstraint],
        *,
        triangles: Sequence[tuple[int, int, int]] = (),
        colliders: Sequence[SphereCollider | PlaneCollider] = (),
        config: ClothConfig | None = None,
        rest_volume: float | None = None,
        preserve_volume: bool = False,
        volume_compliance: float = 0.0,
        name: str = "cloth",
    ) -> None:
        if not particles:
            raise ValueError("particles must be non-empty")
        n = len(particles)
        for c in constraints:
            if c.a >= n or c.b >= n:
                raise ValueError(f"constraint index out of range for {n} particles: {c}")
        for tri in triangles:
            if len(tri) != 3 or any(i < 0 or i >= n for i in tri) or len(set(tri)) != 3:
                raise ValueError(f"invalid triangle {tri!r} for {n} particles")
        self.particles = particles
        self.constraints = list(constraints)
        self.triangles = [tuple(t) for t in triangles]
        self.colliders = list(colliders)
        self.config = config or ClothConfig()
        self.volume_compliance = _non_negative("volume_compliance", volume_compliance)
        self.name = str(name)
        self.time = 0.0
        self.contact_count = 0
        self.max_penetration = 0.0
        if not preserve_volume:
            rest_volume = None  # open cloth surface: enclosed volume is meaningless
        elif rest_volume is None and self.triangles:
            rest_volume = abs(self.volume()) or None
        self.rest_volume = _positive("rest_volume", rest_volume) if rest_volume is not None else None
        self._lambdas = [0.0] * len(self.constraints)
        self._volume_lambda = 0.0

    # -- geometry / state -------------------------------------------------
    def positions(self) -> list[Vec3]:
        return [p.pos for p in self.particles]

    def centroid(self) -> Vec3:
        n = len(self.particles)
        return tuple(sum(p.pos[i] for p in self.particles) / n for i in range(3))  # type: ignore[return-value]

    def volume(self) -> float:
        """Signed enclosed volume via the divergence theorem over triangles."""
        total = 0.0
        for a, b, c in self.triangles:
            pa, pb, pc = (self.particles[i].pos for i in (a, b, c))
            total += _dot(pa, _cross(pb, pc)) / 6.0
        return total

    def volume_error(self) -> float:
        if self.rest_volume is None:
            return 0.0
        return abs(abs(self.volume()) - self.rest_volume) / self.rest_volume

    def strain_stats(self) -> dict[str, float]:
        if not self.constraints:
            return {"mean_abs_strain": 0.0, "max_abs_strain": 0.0, "p95_abs_strain": 0.0}
        strains = []
        for c in self.constraints:
            dist = _norm(_sub(self.particles[c.a].pos, self.particles[c.b].pos))
            strains.append(abs(dist - c.rest) / c.rest)
        strains.sort()
        return {
            "mean_abs_strain": statistics.fmean(strains),
            "max_abs_strain": strains[-1],
            "p95_abs_strain": strains[min(len(strains) - 1, int(0.95 * len(strains)))],
        }

    def energy(self) -> dict[str, float]:
        kinetic = 0.0
        potential = 0.0
        g = self.config.gravity
        for p in self.particles:
            if p.inv_mass == 0.0:
                continue
            mass = 1.0 / p.inv_mass
            kinetic += 0.5 * mass * _dot(p.vel, p.vel)
            potential += -mass * _dot(g, p.pos)  # U = -m g.x  (g = (0,-9.81,0) -> +m*9.81*y)
        elastic = 0.0
        for c in self.constraints:
            if c.compliance > 0.0:
                dist = _norm(_sub(self.particles[c.a].pos, self.particles[c.b].pos))
                elastic += 0.5 * (dist - c.rest) ** 2 / c.compliance
        return {
            "kinetic": kinetic,
            "potential": potential,
            "elastic": elastic,
            "total": kinetic + potential + elastic,
        }

    def penetration_depth(self) -> float:
        """Deepest current collider penetration (0 when fully feasible)."""
        worst = 0.0
        for p in self.particles:
            for col in self.colliders:
                if isinstance(col, SphereCollider):
                    depth = col.radius - _norm(_sub(p.pos, col.center))
                else:
                    depth = col.offset - _dot(col.normal, p.pos)
                worst = max(worst, depth)
        return max(0.0, worst)

    # -- solver -----------------------------------------------------------
    def _solve_distance(self, idx: int, h: float) -> None:
        c = self.constraints[idx]
        pa, pb = self.particles[c.a], self.particles[c.b]
        wa = 0.0 if pa.pinned else pa.inv_mass
        wb = 0.0 if pb.pinned else pb.inv_mass
        if wa + wb == 0.0:
            return
        delta = _sub(pa.pos, pb.pos)
        dist = _norm(delta)
        if dist == 0.0:
            return
        grad = _scale(delta, 1.0 / dist)
        alpha_tilde = c.compliance / (h * h)
        d_lambda = (-(dist - c.rest) - alpha_tilde * self._lambdas[idx]) / (wa + wb + alpha_tilde)
        self._lambdas[idx] += d_lambda
        pa.pos = _add(pa.pos, _scale(grad, wa * d_lambda))
        pb.pos = _add(pb.pos, _scale(grad, -wb * d_lambda))

    def _solve_volume(self, h: float) -> None:
        if self.rest_volume is None or not self.triangles:
            return
        sign = 1.0 if self.volume() >= 0.0 else -1.0
        current = abs(self.volume())
        constraint_value = current - self.rest_volume
        grads: dict[int, Vec3] = {}
        for a, b, c in self.triangles:
            pa, pb, pc = (self.particles[i].pos for i in (a, b, c))
            for idx, grad in (
                (a, _scale(_cross(pb, pc), sign / 6.0)),
                (b, _scale(_cross(pc, pa), sign / 6.0)),
                (c, _scale(_cross(pa, pb), sign / 6.0)),
            ):
                grads[idx] = _add(grads.get(idx, _ZERO), grad)
        denom = self.volume_compliance / (h * h)
        for idx, grad in grads.items():
            p = self.particles[idx]
            w = 0.0 if p.pinned else p.inv_mass
            denom += w * _dot(grad, grad)
        if denom == 0.0:
            return
        alpha_tilde = self.volume_compliance / (h * h)
        d_lambda = (-constraint_value - alpha_tilde * self._volume_lambda) / denom
        self._volume_lambda += d_lambda
        for idx, grad in grads.items():
            p = self.particles[idx]
            if p.pinned or p.inv_mass == 0.0:
                continue
            p.pos = _add(p.pos, _scale(grad, p.inv_mass * d_lambda))

    def _collide(self) -> None:
        for p in self.particles:
            if p.pinned:
                continue
            for col in self.colliders:
                if isinstance(col, SphereCollider):
                    delta = _sub(p.pos, col.center)
                    dist = _norm(delta)
                    if dist < col.radius:
                        self.max_penetration = max(self.max_penetration, col.radius - dist)
                        normal = _scale(delta, 1.0 / dist) if dist > 0.0 else (0.0, 1.0, 0.0)
                        p.pos = _add(col.center, _scale(normal, col.radius))
                        self.contact_count += 1
                else:
                    depth = col.offset - _dot(col.normal, p.pos)
                    if depth > 0.0:
                        self.max_penetration = max(self.max_penetration, depth)
                        p.pos = _add(p.pos, _scale(col.normal, depth))
                        self.contact_count += 1

    def step(self, dt: float) -> None:
        dt = _positive("dt", dt)
        cfg = self.config
        h = dt / cfg.substeps
        damp_factor = max(0.0, 1.0 - cfg.damping * h)
        for _ in range(cfg.substeps):
            self.time += h
            gust = cfg.wind_gust * math.sin(2.0 * math.pi * 0.7 * self.time)
            wind_dir = _norm(cfg.wind)
            accel = cfg.gravity
            if wind_dir > 0.0:
                accel = _add(accel, _add(cfg.wind, _scale(cfg.wind, gust / wind_dir)))
            for p in self.particles:
                p.prev = p.pos
                if p.pinned:
                    p.pos = p.pin_pos  # type: ignore[assignment]
                    p.vel = _ZERO
                    continue
                p.vel = _scale(_add(p.vel, _scale(accel, h)), damp_factor)
                p.pos = _add(p.pos, _scale(p.vel, h))
            self._lambdas = [0.0] * len(self.constraints)
            self._volume_lambda = 0.0
            for _ in range(cfg.iterations):
                for idx in range(len(self.constraints)):
                    self._solve_distance(idx, h)
                self._solve_volume(h)
                self._collide()
                for p in self.particles:
                    if p.pinned:
                        p.pos = p.pin_pos  # type: ignore[assignment]
            friction = max((c.friction for c in self.colliders), default=0.0)
            for p in self.particles:
                if p.pinned:
                    p.vel = _ZERO
                    continue
                p.vel = _scale(_sub(p.pos, p.prev), 1.0 / h)
                if friction and self._touching(p):
                    p.vel = _scale(p.vel, 1.0 - friction)

    def _touching(self, p: Particle) -> bool:
        for col in self.colliders:
            if isinstance(col, SphereCollider):
                if _norm(_sub(p.pos, col.center)) <= col.radius + 1e-9:
                    return True
            elif _dot(col.normal, p.pos) <= col.offset + 1e-9:
                return True
        return False

    def simulate(self, steps: int, dt: float = 1.0 / 60.0) -> dict[str, Any]:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an integer >= 0 (got {steps!r})")
        for _ in range(steps):
            self.step(dt)
        return self.report(steps=steps, dt=dt)

    def report(self, *, steps: int = 0, dt: float = 0.0) -> dict[str, Any]:
        metrics = drape_metrics(self)
        payload: dict[str, Any] = {
            "name": self.name,
            "particles": len(self.particles),
            "constraints": len(self.constraints),
            "triangles": len(self.triangles),
            "steps": steps,
            "dt": dt,
            "time": round(self.time, 9),
            "positions_sha256": positions_hash(self.positions()),
            "centroid": [round(v, 9) for v in self.centroid()],
            "metrics": {k: (round(v, 9) if isinstance(v, float) else v) for k, v in metrics.items()},
            "energy": {k: round(v, 9) for k, v in self.energy().items()},
        }
        payload["receipt"] = build_cloth_receipt(
            {k: v for k, v in payload.items() if k != "metrics"} | {"metrics": payload["metrics"]}
        )
        return payload

    def clone(self) -> "ClothSystem":
        return copy.deepcopy(self)


# ---------------------------------------------------------------------------
# Factories: grid cloth, soft bodies, garment pattern pieces + seams
# ---------------------------------------------------------------------------

def make_grid_cloth(
    nx: int = 12,
    ny: int = 12,
    *,
    spacing: float = 0.1,
    origin: Vec3 = (0.0, 1.0, 0.0),
    orientation: str = "xy",  # xy = hanging curtain, xz = horizontal sheet
    pin: str = "top",  # top | corners | top_corners | none
    pin_indices: Iterable[int] = (),
    mass: float = 0.1,
    structural_compliance: float = 1e-7,
    shear_compliance: float = 5e-7,
    bend_compliance: float = 1e-5,
    colliders: Sequence[SphereCollider | PlaneCollider] = (),
    config: ClothConfig | None = None,
    name: str = "grid-cloth",
) -> ClothSystem:
    for label, value in (("nx", nx), ("ny", ny)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{label} must be an integer >= 2 (got {value!r})")
    spacing = _positive("spacing", spacing)
    mass = _positive("mass", mass)
    if orientation not in ("xy", "xz"):
        raise ValueError(f"orientation must be 'xy' or 'xz' (got {orientation!r})")
    if pin not in ("top", "corners", "top_corners", "none"):
        raise ValueError(f"pin must be top|corners|top_corners|none (got {pin!r})")
    origin = _vec3("origin", origin)
    pinned: set[int] = set(pin_indices)
    if pin == "top":
        pinned |= {i for i in range(nx)}  # row 0 is the top edge in xy, far edge in xz
    elif pin == "top_corners":
        pinned |= {0, nx - 1}
    elif pin == "corners":
        pinned |= {0, nx - 1, (ny - 1) * nx, ny * nx - 1}
    particles: list[Particle] = []
    for row in range(ny):
        for col in range(nx):
            if orientation == "xy":
                pos = (origin[0] + col * spacing, origin[1] - row * spacing, origin[2])
            else:
                pos = (origin[0] + col * spacing, origin[1], origin[2] + row * spacing)
            idx = row * nx + col
            particles.append(
                Particle(pos=pos, inv_mass=1.0 / mass, pinned=idx in pinned)
            )

    def idx(col: int, row: int) -> int:
        return row * nx + col

    def rest(a: int, b: int) -> float:
        return _norm(_sub(particles[a].pos, particles[b].pos))

    constraints: list[DistanceConstraint] = []
    for row in range(ny):
        for col in range(nx):
            if col + 1 < nx:
                a, b = idx(col, row), idx(col + 1, row)
                constraints.append(DistanceConstraint(a, b, rest(a, b), structural_compliance, "structural"))
            if row + 1 < ny:
                a, b = idx(col, row), idx(col, row + 1)
                constraints.append(DistanceConstraint(a, b, rest(a, b), structural_compliance, "structural"))
            if col + 1 < nx and row + 1 < ny:
                for a, b in ((idx(col, row), idx(col + 1, row + 1)), (idx(col + 1, row), idx(col, row + 1))):
                    constraints.append(DistanceConstraint(a, b, rest(a, b), shear_compliance, "shear"))
            if col + 2 < nx:
                a, b = idx(col, row), idx(col + 2, row)
                constraints.append(DistanceConstraint(a, b, rest(a, b), bend_compliance, "bend"))
            if row + 2 < ny:
                a, b = idx(col, row), idx(col, row + 2)
                constraints.append(DistanceConstraint(a, b, rest(a, b), bend_compliance, "bend"))
    triangles: list[tuple[int, int, int]] = []
    for row in range(ny - 1):
        for col in range(nx - 1):
            a, b, c, d = idx(col, row), idx(col + 1, row), idx(col, row + 1), idx(col + 1, row + 1)
            triangles += [(a, c, b), (b, c, d)]
    return ClothSystem(
        particles, constraints, triangles=triangles, colliders=colliders,
        config=config, rest_volume=None, name=name,
    )


def _welded_surface(
    face_grids: list[list[list[Vec3]]],
) -> tuple[list[Vec3], list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Weld coincident vertices across face grids; return positions, triangles, grid edges."""
    index: dict[tuple[int, int, int], int] = {}
    positions: list[Vec3] = []

    def vid(pos: Vec3) -> int:
        key = tuple(round(c * 1e6) for c in pos)  # type: ignore[assignment]
        if key not in index:
            index[key] = len(positions)
            positions.append(pos)
        return index[key]

    triangles: list[tuple[int, int, int]] = []
    edges: set[tuple[int, int]] = set()
    for grid in face_grids:
        ids = [[vid(p) for p in row] for row in grid]
        rows, cols = len(ids), len(ids[0])
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    edges.add(tuple(sorted((ids[r][c], ids[r][c + 1]))))  # type: ignore[arg-type]
                if r + 1 < rows:
                    edges.add(tuple(sorted((ids[r][c], ids[r + 1][c]))))  # type: ignore[arg-type]
                if r + 1 < rows and c + 1 < cols:
                    a, b, cc, d = ids[r][c], ids[r][c + 1], ids[r + 1][c], ids[r + 1][c + 1]
                    edges.add(tuple(sorted((a, d))))  # type: ignore[arg-type]
                    triangles += [(a, b, cc), (b, d, cc)]  # cross(u, v) = outward normal
    return positions, triangles, sorted(edges)


def make_soft_body_box(
    size: float = 0.6,
    *,
    segments: int = 3,
    center: Vec3 = (0.0, 1.0, 0.0),
    mass: float = 0.2,
    edge_compliance: float = 1e-6,
    volume_compliance: float = 1e-8,
    colliders: Sequence[SphereCollider | PlaneCollider] = (),
    config: ClothConfig | None = None,
    name: str = "soft-box",
) -> ClothSystem:
    """Closed subdivided cube surface with XPBD volume preservation."""
    size = _positive("size", size)
    if isinstance(segments, bool) or not isinstance(segments, int) or segments < 1:
        raise ValueError(f"segments must be an integer >= 1 (got {segments!r})")
    center = _vec3("center", center)
    half = size / 2.0
    # Six faces as (origin, u, v) with cross(u, v) = outward normal, so the
    # divergence-theorem volume gradient is consistent on every face.
    h = half
    face_specs = [
        ((-h, -h, h), (size, 0.0, 0.0), (0.0, size, 0.0)),    # +z
        ((h, -h, -h), (-size, 0.0, 0.0), (0.0, size, 0.0)),   # -z
        ((h, -h, h), (0.0, 0.0, -size), (0.0, size, 0.0)),    # +x
        ((-h, -h, -h), (0.0, 0.0, size), (0.0, size, 0.0)),   # -x
        ((-h, h, h), (size, 0.0, 0.0), (0.0, 0.0, -size)),    # +y
        ((-h, -h, -h), (size, 0.0, 0.0), (0.0, 0.0, size)),   # -y
    ]
    faces: list[list[list[Vec3]]] = []
    for face_origin, u_vec, v_vec in face_specs:
        grid: list[list[Vec3]] = []
        for r in range(segments + 1):
            row: list[Vec3] = []
            for c in range(segments + 1):
                local = _add(face_origin, _add(_scale(u_vec, c / segments), _scale(v_vec, r / segments)))
                row.append(_add(center, local))
            grid.append(row)
        faces.append(grid)
    positions, triangles, edges = _welded_surface(faces)
    particles = [Particle(pos=p, inv_mass=1.0 / _positive("mass", mass)) for p in positions]
    constraints = [
        DistanceConstraint(a, b, _norm(_sub(positions[a], positions[b])), edge_compliance, "edge")
        for a, b in edges
    ]
    system = ClothSystem(
        particles, constraints, triangles=triangles, colliders=colliders, config=config,
        preserve_volume=True, volume_compliance=volume_compliance, name=name,
    )
    if system.volume() < 0.0:  # flip winding so outward normals / positive volume
        system.triangles = [(a, c, b) for a, b, c in system.triangles]
        system.rest_volume = abs(system.volume())
    return system


def make_soft_body_sphere(
    radius: float = 0.35,
    *,
    rings: int = 6,
    sectors: int = 10,
    center: Vec3 = (0.0, 1.0, 0.0),
    mass: float = 0.15,
    edge_compliance: float = 1e-6,
    volume_compliance: float = 1e-8,
    colliders: Sequence[SphereCollider | PlaneCollider] = (),
    config: ClothConfig | None = None,
    name: str = "soft-sphere",
) -> ClothSystem:
    radius = _positive("radius", radius)
    if rings < 2 or sectors < 3:
        raise ValueError("rings must be >= 2 and sectors >= 3")
    center = _vec3("center", center)
    positions: list[Vec3] = [_add(center, (0.0, radius, 0.0))]
    ring_ids: list[list[int]] = []
    for r in range(1, rings):
        phi = math.pi * r / rings
        row: list[int] = []
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            pos = _add(center, (
                radius * math.sin(phi) * math.cos(theta),
                radius * math.cos(phi),
                radius * math.sin(phi) * math.sin(theta),
            ))
            row.append(len(positions))
            positions.append(pos)
        ring_ids.append(row)
    bottom = len(positions)
    positions.append(_add(center, (0.0, -radius, 0.0)))
    triangles: list[tuple[int, int, int]] = []
    edges: set[tuple[int, int]] = set()

    def tri(a: int, b: int, c: int) -> None:
        triangles.append((a, b, c))
        for x, y in ((a, b), (b, c), (c, a)):
            edges.add(tuple(sorted((x, y))))  # type: ignore[arg-type]

    for s in range(sectors):
        tri(0, ring_ids[0][(s + 1) % sectors], ring_ids[0][s])
        tri(bottom, ring_ids[-1][s], ring_ids[-1][(s + 1) % sectors])
    for r in range(len(ring_ids) - 1):
        for s in range(sectors):
            a, b = ring_ids[r][s], ring_ids[r][(s + 1) % sectors]
            c, d = ring_ids[r + 1][s], ring_ids[r + 1][(s + 1) % sectors]
            tri(a, b, c)
            tri(b, d, c)
    particles = [Particle(pos=p, inv_mass=1.0 / _positive("mass", mass)) for p in positions]
    constraints = [
        DistanceConstraint(a, b, _norm(_sub(positions[a], positions[b])), edge_compliance, "edge")
        for a, b in sorted(edges)
    ]
    system = ClothSystem(
        particles, constraints, triangles=triangles, colliders=colliders, config=config,
        preserve_volume=True, volume_compliance=volume_compliance, name=name,
    )
    if system.volume() < 0.0:
        system.triangles = [(a, c, b) for a, b, c in system.triangles]
        system.rest_volume = abs(system.volume())
    return system


@dataclass(frozen=True)
class PatternPiece:
    """A flat 2D garment pattern piece meshed as a grid, placed in 3D."""

    name: str
    width: float
    height: float
    nx: int = 8
    ny: int = 8
    origin: Vec3 = (0.0, 1.4, 0.0)
    orientation: str = "xy"

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("pattern piece name must be non-empty")
        _positive("width", self.width)
        _positive("height", self.height)
        if self.nx < 2 or self.ny < 2:
            raise ValueError("pattern piece nx/ny must be >= 2")
        _vec3("origin", self.origin)
        if self.orientation not in ("xy", "xz"):
            raise ValueError("orientation must be 'xy' or 'xz'")

    def edge_indices(self, base: int, edge: str) -> list[int]:
        if edge == "top":
            return [base + c for c in range(self.nx)]
        if edge == "bottom":
            return [base + (self.ny - 1) * self.nx + c for c in range(self.nx)]
        if edge == "left":
            return [base + r * self.nx for r in range(self.ny)]
        if edge == "right":
            return [base + r * self.nx + self.nx - 1 for r in range(self.ny)]
        raise ValueError(f"edge must be top|bottom|left|right (got {edge!r})")


@dataclass(frozen=True)
class Seam:
    piece_a: str
    edge_a: str
    piece_b: str
    edge_b: str
    compliance: float = 1e-7
    reverse: bool = False  # stitch B edge in reverse order (typical for mirrored panels)


def build_garment(
    pieces: Sequence[PatternPiece],
    seams: Sequence[Seam] = (),
    *,
    pin_pieces_top: Sequence[str] = (),
    mass: float = 0.08,
    colliders: Sequence[SphereCollider | PlaneCollider] = (),
    config: ClothConfig | None = None,
    name: str = "garment",
) -> ClothSystem:
    """Assemble pattern pieces into one cloth system joined by seam constraints.

    Seam edges with different particle counts are stitched by nearest
    parameter along the edge (deterministic), so mismatched resolutions work.
    """
    if not pieces:
        raise ValueError("pieces must be non-empty")
    names = [p.name for p in pieces]
    if len(set(names)) != len(names):
        raise ValueError(f"pattern piece names must be unique (got {names})")
    particles: list[Particle] = []
    constraints: list[DistanceConstraint] = []
    triangles: list[tuple[int, int, int]] = []
    bases: dict[str, int] = {}
    for piece in pieces:
        base = len(particles)
        bases[piece.name] = base
        spacing_x = piece.width / (piece.nx - 1)
        spacing_y = piece.height / (piece.ny - 1)
        sub = make_grid_cloth(
            piece.nx, piece.ny, spacing=spacing_x, origin=piece.origin,
            orientation=piece.orientation,
            pin="top" if piece.name in pin_pieces_top else "none",
            mass=mass, name=piece.name,
        )
        # Rescale rows to the piece height (grid factory uses square spacing).
        for r in range(piece.ny):
            for c in range(piece.nx):
                p = sub.particles[r * piece.nx + c]
                if piece.orientation == "xy":
                    p.pos = (p.pos[0], piece.origin[1] - r * spacing_y, p.pos[2])
                else:
                    p.pos = (p.pos[0], p.pos[1], piece.origin[2] + r * spacing_y)
                if p.pinned:
                    p.pin_pos = p.pos
                p.prev = p.pos
        particles.extend(sub.particles)
        for con in sub.constraints:
            a, b = base + con.a, base + con.b
            rest = _norm(_sub(particles[a].pos, particles[b].pos))
            constraints.append(DistanceConstraint(a, b, rest, con.compliance, con.kind))
        triangles.extend((base + a, base + b, base + c) for a, b, c in sub.triangles)
    by_name = {p.name: p for p in pieces}
    for seam in seams:
        for piece_name in (seam.piece_a, seam.piece_b):
            if piece_name not in by_name:
                raise ValueError(f"seam references unknown piece {piece_name!r}")
        edge_a = by_name[seam.piece_a].edge_indices(bases[seam.piece_a], seam.edge_a)
        edge_b = by_name[seam.piece_b].edge_indices(bases[seam.piece_b], seam.edge_b)
        if seam.reverse:
            edge_b = list(reversed(edge_b))
        count = max(len(edge_a), len(edge_b))
        seen: set[tuple[int, int]] = set()
        for i in range(count):
            a = edge_a[round(i * (len(edge_a) - 1) / max(1, count - 1))]
            b = edge_b[round(i * (len(edge_b) - 1) / max(1, count - 1))]
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            rest = max(1e-4, _norm(_sub(particles[a].pos, particles[b].pos)))
            constraints.append(DistanceConstraint(a, b, rest, seam.compliance, "seam"))
    return ClothSystem(
        particles, constraints, triangles=triangles, colliders=colliders,
        config=config, rest_volume=None, name=name,
    )


def make_two_panel_garment(
    *,
    colliders: Sequence[SphereCollider | PlaneCollider] = (),
    config: ClothConfig | None = None,
) -> ClothSystem:
    """Front/back panels seamed at both sides, pinned at the shoulders (top edge)."""
    front = PatternPiece("front", 0.7, 0.9, nx=9, ny=11, origin=(-0.35, 1.5, 0.18))
    back = PatternPiece("back", 0.7, 0.9, nx=9, ny=11, origin=(-0.35, 1.5, -0.18))
    seams = [
        Seam("front", "left", "back", "left"),
        Seam("front", "right", "back", "right"),
    ]
    return build_garment(
        [front, back], seams, pin_pieces_top=("front", "back"),
        colliders=colliders, config=config, name="two-panel-garment",
    )


def drape_metrics(system: ClothSystem) -> dict[str, Any]:
    """Drape quality metrics: strain, sag, spread, wrinkle proxy, contact, volume."""
    positions = system.positions()
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    strain = system.strain_stats()
    bend = [c for c in system.constraints if c.kind == "bend"]
    bend_strain = (
        statistics.fmean(
            abs(_norm(_sub(positions[c.a], positions[c.b])) - c.rest) / c.rest for c in bend
        )
        if bend else 0.0
    )
    # Wrinkle proxy: mean angle between normals of triangles sharing an edge.
    normals: list[Vec3] = []
    for a, b, c in system.triangles:
        n = _cross(_sub(positions[b], positions[a]), _sub(positions[c], positions[a]))
        length = _norm(n)
        normals.append(_scale(n, 1.0 / length) if length > 0 else _ZERO)
    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    for ti, (a, b, c) in enumerate(system.triangles):
        for x, y in ((a, b), (b, c), (c, a)):
            edge_to_tris.setdefault(tuple(sorted((x, y))), []).append(ti)  # type: ignore[arg-type]
    angles = []
    for tris in edge_to_tris.values():
        if len(tris) == 2:
            cosang = max(-1.0, min(1.0, _dot(normals[tris[0]], normals[tris[1]])))
            angles.append(math.acos(cosang))
    pinned_ys = [p.pos[1] for p in system.particles if p.pinned]
    return {
        "mean_abs_strain": strain["mean_abs_strain"],
        "max_abs_strain": strain["max_abs_strain"],
        "p95_abs_strain": strain["p95_abs_strain"],
        "bend_strain": bend_strain,
        "wrinkle_angle_rad": statistics.fmean(angles) if angles else 0.0,
        "bbox_x": max(xs) - min(xs),
        "bbox_y": max(ys) - min(ys),
        "bbox_z": max(zs) - min(zs),
        "sag": (max(pinned_ys) - min(ys)) if pinned_ys else 0.0,
        "lowest_y": min(ys),
        "centroid_y": system.centroid()[1],
        "contact_count": system.contact_count,
        "max_penetration": system.max_penetration,
        "current_penetration": system.penetration_depth(),
        "volume": abs(system.volume()) if system.triangles else 0.0,
        "rest_volume": system.rest_volume or 0.0,
        "volume_error": system.volume_error(),
        "seam_constraints": sum(1 for c in system.constraints if c.kind == "seam"),
        "pinned": sum(1 for p in system.particles if p.pinned),
    }


# ---------------------------------------------------------------------------
# Learned-correction interface (deterministic ridge regression, NOT a neural net)
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "bias", "mean_abs_strain", "max_abs_strain", "kinetic_energy",
    "wind_magnitude", "gravity_magnitude", "centroid_y", "bbox_y",
)


def extract_features(system: ClothSystem) -> tuple[float, ...]:
    metrics = drape_metrics(system)
    return (
        1.0,
        float(metrics["mean_abs_strain"]),
        float(metrics["max_abs_strain"]),
        system.energy()["kinetic"],
        _norm(system.config.wind),
        _norm(system.config.gravity),
        float(metrics["centroid_y"]),
        float(metrics["bbox_y"]),
    )


@dataclass(frozen=True)
class CorrectionSample:
    features: tuple[float, ...]
    target_delta: Vec3  # fine-solver centroid minus coarse-solver centroid


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Deterministic Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular system in ridge regression; increase ridge")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    out = [0.0] * n
    for row in range(n - 1, -1, -1):
        out[row] = (aug[row][n] - sum(aug[row][k] * out[k] for k in range(row + 1, n))) / aug[row][row]
    return out


@dataclass
class LearnedCorrector:
    """Linear surrogate fitted from this simulator's own samples.

    This is the interface seam a learned solver (NeDO-style) would occupy, but
    the implementation is plain ridge regression: no neural network, no
    pretrained weights, no external data. ``is_neural_network`` is always
    False and reports must keep that label.
    """

    weights: tuple[tuple[float, float, float], ...] = ()
    ridge: float = 1e-6
    sample_count: int = 0
    train_rmse: float = 0.0
    kind: str = CORRECTOR_KIND
    is_neural_network: bool = False

    @classmethod
    def fit(cls, samples: Sequence[CorrectionSample], *, ridge: float = 1e-6) -> "LearnedCorrector":
        if not samples:
            raise ValueError("samples must be non-empty to fit a corrector")
        ridge = _positive("ridge", ridge)
        dim = len(samples[0].features)
        if any(len(s.features) != dim for s in samples):
            raise ValueError("all samples must share the same feature dimension")
        gram = [[0.0] * dim for _ in range(dim)]
        rhs = [[0.0] * dim for _ in range(3)]
        for sample in samples:
            for i in range(dim):
                for j in range(dim):
                    gram[i][j] += sample.features[i] * sample.features[j]
                for axis in range(3):
                    rhs[axis][i] += sample.features[i] * sample.target_delta[axis]
        for i in range(dim):
            gram[i][i] += ridge
        columns = [_solve_linear([row[:] for row in gram], rhs[axis]) for axis in range(3)]
        weights = tuple((columns[0][i], columns[1][i], columns[2][i]) for i in range(dim))
        corrector = cls(weights=weights, ridge=ridge, sample_count=len(samples))
        squared = 0.0
        for sample in samples:
            pred = corrector.predict(sample.features)
            squared += sum((pred[a] - sample.target_delta[a]) ** 2 for a in range(3))
        corrector.train_rmse = math.sqrt(squared / len(samples))
        return corrector

    def predict(self, features: Sequence[float]) -> Vec3:
        if not self.weights:
            raise ValueError("corrector is not fitted")
        if len(features) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} features, got {len(features)}")
        return tuple(  # type: ignore[return-value]
            sum(float(features[i]) * self.weights[i][axis] for i in range(len(features)))
            for axis in range(3)
        )

    def apply(self, system: ClothSystem, *, max_shift: float = 0.05) -> Vec3:
        """Shift unpinned particles by the predicted delta, clipped for safety."""
        max_shift = _positive("max_shift", max_shift)
        delta = self.predict(extract_features(system))
        length = _norm(delta)
        if length > max_shift:
            delta = _scale(delta, max_shift / length)
        for p in system.particles:
            if not p.pinned:
                p.pos = _add(p.pos, delta)
        return delta

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "is_neural_network": False,
            "pretrained_weights": False,
            "external_training_data": False,
            "feature_names": list(FEATURE_NAMES[: len(self.weights)]),
            "sample_count": self.sample_count,
            "ridge": self.ridge,
            "train_rmse": self.train_rmse,
        }


def collect_correction_samples(
    *,
    winds: Sequence[float] = (0.0, 1.5, 3.0, -2.0),
    steps: int = 20,
    dt: float = 1.0 / 60.0,
) -> list[CorrectionSample]:
    """Coarse (2 substeps) vs fine (16 substeps) centroid deltas over wind scenarios."""
    samples: list[CorrectionSample] = []
    for wind_x in winds:
        systems = []
        for substeps in (2, 16):
            cfg = ClothConfig(wind=(0.5, 0.0, float(wind_x)), substeps=substeps)
            system = make_grid_cloth(
                10, 10, spacing=0.09, origin=(-0.4, 1.2, 0.0), pin="top",
                colliders=[PlaneCollider(offset=0.0)], config=cfg, name="correction-sample",
            )
            system.simulate(steps, dt)
            systems.append(system)
        coarse, fine = systems
        samples.append(
            CorrectionSample(
                features=extract_features(coarse),
                target_delta=_sub(fine.centroid(), coarse.centroid()),
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Deterministic replay
# ---------------------------------------------------------------------------

def make_replay_spec(
    *,
    nx: int = 10,
    ny: int = 10,
    spacing: float = 0.1,
    steps: int = 40,
    dt: float = 1.0 / 60.0,
    wind: Vec3 = (0.3, 0.0, 1.2),
    sphere: tuple[Vec3, float] | None = ((0.45, 0.55, 0.0), 0.32),
    substeps: int = 8,
) -> dict[str, Any]:
    return {
        "schema": CLOTH_SCHEMA_VERSION,
        "kind": "grid-cloth-replay",
        "nx": nx, "ny": ny, "spacing": spacing, "steps": steps, "dt": dt,
        "wind": list(_vec3("wind", wind)),
        "sphere": (
            {"center": list(_vec3("sphere center", sphere[0])), "radius": _positive("radius", sphere[1])}
            if sphere else None
        ),
        "substeps": substeps,
    }


def run_replay(spec: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the spec's scene from scratch and simulate; identical spec, identical hash."""
    if not isinstance(spec, dict) or spec.get("kind") != "grid-cloth-replay":
        raise ValueError("replay spec must be a grid-cloth-replay object")
    colliders: list[SphereCollider | PlaneCollider] = [PlaneCollider(offset=0.0)]
    if spec.get("sphere"):
        colliders.append(
            SphereCollider(center=tuple(spec["sphere"]["center"]), radius=float(spec["sphere"]["radius"]))
        )
    cfg = ClothConfig(wind=tuple(spec["wind"]), substeps=int(spec["substeps"]))  # type: ignore[arg-type]
    system = make_grid_cloth(
        int(spec["nx"]), int(spec["ny"]), spacing=float(spec["spacing"]),
        origin=(0.0, 1.15, 0.0), pin="top_corners", colliders=colliders,
        config=cfg, name="replay-cloth",
    )
    report = system.simulate(int(spec["steps"]), float(spec["dt"]))
    return {
        "spec": spec,
        "positions_sha256": report["positions_sha256"],
        "centroid": report["centroid"],
        "metrics": report["metrics"],
        "receipt": build_cloth_receipt(
            {"spec": spec, "positions_sha256": report["positions_sha256"]}
        ),
    }


def verify_replay(spec: dict[str, Any], expected_positions_sha256: str) -> dict[str, Any]:
    replayed = run_replay(spec)
    return {
        "identical": hmac.compare_digest(replayed["positions_sha256"], expected_positions_sha256),
        "positions_sha256": replayed["positions_sha256"],
        "expected_positions_sha256": expected_positions_sha256,
        "receipt": replayed["receipt"],
    }


# ---------------------------------------------------------------------------
# Benchmark: sparse XPBD constraint list vs naive O(n^2) all-pairs scan
# ---------------------------------------------------------------------------

def _naive_step(system: ClothSystem, dt: float) -> None:
    """Same XPBD math, but discovers constraints by scanning every particle pair.

    This is the honest strawman: O(n^2) pair discovery per iteration instead
    of walking the sparse constraint list. Constraint application order is
    sorted by (a, b, kind) in both paths, so results should match to float
    noise (in practice bit-identical).
    """
    cfg = system.config
    h = dt / cfg.substeps
    lookup: dict[tuple[int, int], list[int]] = {}
    for idx, c in enumerate(system.constraints):
        lookup.setdefault((min(c.a, c.b), max(c.a, c.b)), []).append(idx)
    damp_factor = max(0.0, 1.0 - cfg.damping * h)
    n = len(system.particles)
    for _ in range(cfg.substeps):
        system.time += h
        accel = _add(cfg.gravity, cfg.wind)
        for p in system.particles:
            p.prev = p.pos
            if p.pinned:
                p.pos = p.pin_pos  # type: ignore[assignment]
                p.vel = _ZERO
                continue
            p.vel = _scale(_add(p.vel, _scale(accel, h)), damp_factor)
            p.pos = _add(p.pos, _scale(p.vel, h))
        system._lambdas = [0.0] * len(system.constraints)
        system._volume_lambda = 0.0
        for _ in range(cfg.iterations):
            for i in range(n):
                for j in range(i + 1, n):
                    for idx in lookup.get((i, j), ()):  # O(n^2) discovery
                        system._solve_distance(idx, h)
            system._solve_volume(h)
            system._collide()
            for p in system.particles:
                if p.pinned:
                    p.pos = p.pin_pos  # type: ignore[assignment]
        for p in system.particles:
            p.vel = _ZERO if p.pinned else _scale(_sub(p.pos, p.prev), 1.0 / h)


def bench_cloth(
    *,
    nx: int = 18,
    ny: int = 18,
    steps: int = 10,
    repeats: int = 3,
    dt: float = 1.0 / 60.0,
) -> dict[str, Any]:
    """Measured sparse-vs-naive comparison with identical-ish and energy checks."""
    if repeats < 1 or steps < 1:
        raise ValueError("steps and repeats must be >= 1")
    cfg = ClothConfig(wind=(0.4, 0.0, 1.2), substeps=4)
    base = make_grid_cloth(
        nx, ny, spacing=0.08, origin=(0.0, 1.4, 0.0), pin="top",
        colliders=[PlaneCollider(offset=0.0, friction=0.0)], config=cfg, name="bench-cloth",
    )
    base.constraints.sort(key=lambda c: (min(c.a, c.b), max(c.a, c.b), c.kind))

    def run_sparse() -> ClothSystem:
        system = base.clone()
        for _ in range(steps):
            system.step(dt)
        return system

    def run_naive() -> ClothSystem:
        system = base.clone()
        for _ in range(steps):
            _naive_step(system, dt)
        return system

    sparse_times, naive_times = [], []
    sparse_system = naive_system = None
    for _ in range(repeats):
        start = time.perf_counter()
        sparse_system = run_sparse()
        sparse_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        naive_system = run_naive()
        naive_times.append(time.perf_counter() - start)
    assert sparse_system is not None and naive_system is not None
    max_diff = max(
        _norm(_sub(a.pos, b.pos))
        for a, b in zip(sparse_system.particles, naive_system.particles)
    )
    sparse_energy = sparse_system.energy()["total"]
    naive_energy = naive_system.energy()["total"]
    energy_rel_diff = abs(sparse_energy - naive_energy) / max(1.0, abs(sparse_energy))
    sparse_median = statistics.median(sparse_times)
    naive_median = statistics.median(naive_times)
    result: dict[str, Any] = {
        "particles": nx * ny,
        "constraints": len(base.constraints),
        "steps": steps,
        "repeats": repeats,
        "sparse_median_s": sparse_median,
        "naive_median_s": naive_median,
        "speedup": naive_median / sparse_median if sparse_median > 0 else 0.0,
        "max_position_diff": max_diff,
        "identical_ish": max_diff <= 1e-9,
        "sparse_energy_total": sparse_energy,
        "naive_energy_total": naive_energy,
        "energy_rel_diff": energy_rel_diff,
        "energy_check_pass": energy_rel_diff <= 1e-9,
        "max_abs_strain": sparse_system.strain_stats()["max_abs_strain"],
        "note": (
            "Naive baseline scans all O(n^2) particle pairs per iteration to discover "
            "constraints; sparse path walks the constraint list. Same XPBD math and "
            "application order, so positions/energy must match. Pure-Python timings; "
            "no GPU, no neural solver."
        ),
    }
    result["receipt"] = build_cloth_receipt(
        {k: (round(v, 9) if isinstance(v, float) else v) for k, v in result.items()}
    )
    return result


def completeness_inventory() -> dict[str, Any]:
    """Honest feature inventory: implemented vs deliberately missing."""
    return {
        "implemented": [
            "xpbd_distance_constraints_structural_shear_bend",
            "gravity_wind_with_deterministic_gusts",
            "sphere_and_plane_collision_with_friction_damping",
            "pinning_top_corners_arbitrary_indices",
            "soft_body_volume_preservation_box_and_sphere",
            "garment_pattern_pieces_and_seams_mismatched_resolution",
            "drape_metrics_strain_sag_wrinkle_contact_volume",
            "deterministic_replay_with_sha256_receipt",
            "learned_correction_interface_ridge_regression_from_own_samples",
            "bench_sparse_vs_naive_on2_with_energy_check",
        ],
        "missing_by_design": [
            "neural_network_weights_or_nedo_checkpoint_not_bundled",
            "gpu_or_webgpu_execution",
            "self_collision_and_multilayer_contact",
            "tearing_and_breakable_seams",
            "mesh_or_skinned_character_colliders_sphere_plane_only",
            "anisotropic_fabric_and_bending_models_dihedral",
            "aerodynamic_per_triangle_wind_pressure",
        ],
        "inspiration": "NeDO (zhojyu/nedo, Apache-2.0) concept only; no code or weights copied",
        "corrector_kind": CORRECTOR_KIND,
        "is_neural_network": False,
    }


def demo_cloth() -> dict[str, Any]:
    """End-to-end demo: drape over sphere, soft box drop, garment, corrector, replay."""
    drape = make_grid_cloth(
        14, 14, spacing=0.09, origin=(-0.58, 1.05, -0.58), orientation="xz", pin="none",
        colliders=[SphereCollider(center=(0.0, 0.45, 0.0), radius=0.42, friction=0.7), PlaneCollider(offset=0.0, friction=0.5)],
        config=ClothConfig(wind=(0.15, 0.0, 0.05), substeps=6), name="demo-drape",
    )
    drape_report = drape.simulate(60)
    soft = make_soft_body_box(
        0.55, segments=3, center=(0.0, 0.48, 0.0),
        colliders=[PlaneCollider(offset=0.0, friction=0.4)],
        config=ClothConfig(substeps=8), name="demo-soft-box",
    )
    soft_report = soft.simulate(60)
    garment = make_two_panel_garment(
        colliders=[SphereCollider(center=(0.0, 1.0, 0.0), radius=0.24), PlaneCollider(offset=0.0)],
        config=ClothConfig(wind=(0.0, 0.0, 1.5), wind_gust=0.8, substeps=6),
    )
    garment_report = garment.simulate(40)
    samples = collect_correction_samples()
    corrector = LearnedCorrector.fit(samples)
    spec = make_replay_spec()
    first = run_replay(spec)
    replay_check = verify_replay(spec, first["positions_sha256"])
    metrics = drape_report["metrics"]
    receipt_ok, _ = verify_cloth_receipt(first["receipt"])
    tampered = dict(first["receipt"], positions_sha256="0" * 64)
    tamper_ok, _ = verify_cloth_receipt(tampered)
    verdict = cloth_is_win(
        max_strain_bps=int(float(metrics["max_abs_strain"]) * 10000),
        strain_budget_bps=2500,
        max_penetration_milli=int(float(metrics["current_penetration"]) * 1000),
        volume_error_bps=int(soft.volume_error() * 10000),
        volume_budget_bps=1500,
        replay_identical=bool(replay_check["identical"]),
        receipt_verified=receipt_ok,
        tamper_detected=not tamper_ok,
    )
    return {
        "verdict": "win" if verdict else "rejected",
        "drape": drape_report,
        "soft_body": soft_report,
        "garment": garment_report,
        "corrector": corrector.describe(),
        "replay": replay_check,
        "inventory": completeness_inventory(),
    }
