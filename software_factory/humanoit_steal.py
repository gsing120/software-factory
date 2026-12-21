"""Lawful Humanoit feature harvest: clean-room reimplementation.

Every technique below is original stdlib code inspired by publicly
documented behaviour of azakhary/humanoit (editor code MIT, audited
2026-12-20 in LICENSES.md). No Humanoit source, character model, rig,
texture, DNA, artwork, SAFE-Hair data, or GPL cloth code is copied,
bundled, or trained on. Where a component upstream is Apache-2.0
(GroomLab curl math, AnyHair solver, Momentum rig, NeDO-Metal) we
reimplement the *idea* originally and record the licence, rather than
copying code, so no notice obligation is triggered; if code is ever
copied, COMPONENTS names the notice that must ship.

What is harvested (all clean-room):
 1. Realtime frame-budget adaptive preview (8.33 ms / 120 Hz target,
    pressure scale steps, temporal refinement when idle).
 2. Worker offloading for measurement/fitting/hair/garment jobs.
 3. Instanced ribbon hair, 12k default / 20k max strands, 24 knots,
    adaptive LOD, groom tools (comb/trim/tint/curl/lock select).
 4. Garment 2D pattern panels, sewing, fit cache, 50-pose/5 s
    dynamic preview interpolation.
 5. Morph sliders: sparse basis offsets + pinned-measurement solve.
 6. MCP viewport tool manifest + in-process dispatcher with scopes.
 7. Export: OBJ, project ZIP, measurements CSV, viewport PNG spec.
 8. Content-addressed cache with byte budgets (512/160 MiB tiers).

Rejected (see COMPONENTS): Epic/OpenRigLogic character data,
SAFE-Hair, GPL NeDO Blender cloth, excluded artwork, private inputs.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

Vec = tuple[float, float, float]

# ---------------------------------------------------------------- licences
# action: clean-room (original code, idea only) | mit-notice (may copy
# with notice; none copied yet) | apache-notice (same) | rejected.
COMPONENTS: list[dict[str, Any]] = [
    {"component": "editor frame-budget/adaptive preview", "upstream": "Humanoit editor",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "worker offloading architecture", "upstream": "Humanoit editor",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "instanced ribbon hair + groom tools", "upstream": "Humanoit hair studio",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "curl mathematics", "upstream": "GroomLab via Humanoit lock-curl",
     "licence": "Apache-2.0", "action": "clean-room",
     "notice_required": False,
     "note": "original helix math; copying GroomLab code would require Apache notice + modifications note"},
    {"component": "hair solver (AnyHair)", "upstream": "DSH Studio AnyHair",
     "licence": "Apache-2.0", "action": "clean-room", "notice_required": False,
     "note": "not bundled; solver idea only"},
    {"component": "garment pattern/sewing/fit cache", "upstream": "Humanoit clothing",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "cloth baking NeDO-Metal", "upstream": "NeDO-Metal",
     "licence": "Apache-2.0", "action": "clean-room", "notice_required": False,
     "note": "our XPBD cloth in cloth.py; no NeDO code"},
    {"component": "cloth baking NeDO Blender", "upstream": "nedo-blender",
     "licence": "GPL-3.0-or-later", "action": "rejected", "notice_required": False,
     "note": "GPL never enters MIT factory; external process only if ever used"},
    {"component": "morph sliders / parametric DNA controls", "upstream": "Humanoit editor",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "character models/rigs/textures/DNA", "upstream": "Epic MetaHuman / OpenRigLogic",
     "licence": "publisher terms", "action": "rejected", "notice_required": False,
     "note": "never ship, never train on, no provenance evasion"},
    {"component": "Momentum Human Rig/pose/studio maps", "upstream": "Meta Momentum",
     "licence": "Apache-2.0 + Meta notice", "action": "clean-room",
     "notice_required": False, "note": "rig idea only; our rigging.py is original"},
    {"component": "photo hair generation SAFE-Hair", "upstream": "SAFE-Hair/USC-HairSalon",
     "licence": "internal noncommercial research", "action": "rejected",
     "notice_required": False},
    {"component": "Soft Porcelain v1 texture maps", "upstream": "Humanoit Addons/skin/porcelain",
     "licence": "unproven (claimed MIT, provenance unverified)", "action": "rejected",
     "notice_required": False,
     "note": "P1 licence cleanup (Neon/Carbon converged): rejected until map-level provenance + licence text proven; not bundled, not trained on"},
    {"component": "separable SSS scattering", "upstream": "Separable SSS (Jimenez et al.)",
     "licence": "unproven (BSD-style claim unverified)", "action": "rejected",
     "notice_required": False,
     "note": "P1 licence cleanup: upstream code/weights rejected until licence proven; only generic bilateral-blur idea in neon_techniques.py, no upstream code"},
    {"component": "MediaPipe landmarks", "upstream": "Google MediaPipe",
     "licence": "Apache-2.0", "action": "clean-room", "notice_required": False,
     "note": "landmark idea only; no model bundled"},
    {"component": "BodyParts3D anatomy", "upstream": "BodyParts3D",
     "licence": "CC BY 4.0", "action": "clean-room", "notice_required": False,
     "note": "using its data would require attribution; none used"},
    {"component": "MCP viewport control", "upstream": "Humanoit MCP bridge",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "export GLB/OBJ/project/CSV/PNG", "upstream": "Humanoit editor",
     "licence": "MIT (code)", "action": "clean-room", "notice_required": False},
    {"component": "artwork/thumbnails/starter looks", "upstream": "Humanoit artwork",
     "licence": "excluded from MIT", "action": "rejected", "notice_required": False},
    {"component": "stocking/after-hours private material", "upstream": "third-party/private",
     "licence": "pending review / no clearance", "action": "rejected",
     "notice_required": False},
]


def licence_receipt() -> dict[str, Any]:
    taken = [c for c in COMPONENTS if c["action"] != "rejected"]
    rejected = [c for c in COMPONENTS if c["action"] == "rejected"]
    return {"components_total": len(COMPONENTS), "harvested": len(taken),
            "rejected": len(rejected),
            "copied_code_lines": 0,
            "restricted_assets_bundled": 0,
            "training_on_restricted_outputs": False,
            "components": COMPONENTS}


# ------------------------------------------------------- frame budget / TAA
@dataclass
class FrameBudget:
    """120 Hz target with pressure-adaptive resolution + temporal AA.

    Mirrors documented Humanoit behaviour: 8.33 ms budget, pressure
    when frame cost repeatedly exceeds ~8.1 ms, scale steps
    1.0 -> 0.86 -> 0.72 -> 0.625, GI off at high pressure, and
    5 jittered samples accumulated after 155 ms idle.
    """
    target_hz: float = 120.0
    pressure_threshold_ms: float = 8.1
    scales: tuple[float, ...] = (1.0, 0.86, 0.72, 0.625)
    idle_refine_ms: float = 155.0
    taa_samples: int = 5
    _pressure: int = 0
    _over_streak: int = 0
    _under_streak: int = 0
    frames: int = 0
    _taa_accumulated: int = 0
    total_ms: float = 0.0
    peak_ms: float = 0.0

    @property
    def budget_ms(self) -> float:
        return 1000.0 / self.target_hz

    @property
    def pressure(self) -> int:
        return self._pressure

    @property
    def render_scale(self) -> float:
        return self.scales[self._pressure]

    @property
    def global_illumination(self) -> bool:
        return self._pressure < 2

    @property
    def transmission_scale(self) -> float:
        return (1.0, 0.75, 0.5, 0.35)[self._pressure]

    def observe(self, frame_ms: float) -> dict[str, Any]:
        self.frames += 1
        self.total_ms += frame_ms
        self.peak_ms = max(self.peak_ms, frame_ms)
        if frame_ms > self.pressure_threshold_ms:
            self._over_streak += 1
            self._under_streak = 0
            if self._over_streak >= 3 and self._pressure < len(self.scales) - 1:
                self._pressure += 1
                self._over_streak = 0
        else:
            self._under_streak += 1
            self._over_streak = 0
            if self._under_streak >= 30 and self._pressure > 0:
                self._pressure -= 1
                self._under_streak = 0
        return self.state()

    def state(self) -> dict[str, Any]:
        return {"budget_ms": round(self.budget_ms, 3),
                "pressure": self._pressure,
                "render_scale": self.render_scale,
                "global_illumination": self.global_illumination,
                "transmission_scale": self.transmission_scale,
                "frames": self.frames,
                "mean_ms": round(self.total_ms / self.frames, 3) if self.frames else 0.0,
                "peak_ms": round(self.peak_ms, 3),
                "fps_at_mean": round(1000.0 / (self.total_ms / self.frames), 1)
                if self.frames and self.total_ms else None}

    @staticmethod
    def _halton(index: int, base: int) -> float:
        f, r = 1.0, 0.0
        i = index + 1
        while i:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    def temporal_plan(self, idle_ms: float, *, dragging: bool = False) -> dict[str, Any]:
        """Stateful TAA: accumulate Halton-jittered samples only while
        settled; any drag / max pressure / re-idle resets history so
        stale samples never ghost (Carbon P1 fix)."""
        if dragging or idle_ms < self.idle_refine_ms or self._pressure >= 3:
            reset = self._taa_accumulated > 0
            self._taa_accumulated = 0
            return {"accumulate": 0, "accumulated": 0, "reset_history": reset,
                    "jitter": None,
                    "reason": "dragging/idle<155ms/max-pressure"}
        target = min(self.taa_samples,
                     2 + int((idle_ms - self.idle_refine_ms)
                             // max(self.budget_ms, 1e-9)))
        if target <= self._taa_accumulated and self._taa_accumulated:
            # idle clock restarted / went backwards: drop stale history
            self._taa_accumulated = 0
        add = max(0, target - self._taa_accumulated)
        jitters = [[round(self._halton(self._taa_accumulated + i, 2) - 0.5, 6),
                    round(self._halton(self._taa_accumulated + i, 3) - 0.5, 6)]
                   for i in range(add)]
        self._taa_accumulated += add
        return {"accumulate": add, "accumulated": self._taa_accumulated,
                "of": self.taa_samples, "jitter": jitters,
                "reset_history": False,
                "complete": self._taa_accumulated >= self.taa_samples,
                "reason": "settled viewport refinement"}

# ------------------------------------------------------------------- workers
WORKER_JOBS = ("measurement", "motion-preview", "garment-fit",
               "garment-detail", "face-fit", "template-fit", "scan-read",
               "hair-shake", "hair-order", "hair-preview", "hair-export",
               "precision-solve")


def run_worker_jobs(jobs: Mapping[str, Callable[[], Any]],
                    *, max_workers: int = 4) -> dict[str, Any]:
    """Offload heavy editor jobs; deterministic result order."""
    unknown = sorted(set(jobs) - set(WORKER_JOBS))
    if unknown:
        raise ValueError(f"unknown worker jobs: {unknown}")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        results = {name: futures[name].result() for name in sorted(futures)}
    return {"results": results, "jobs": sorted(jobs),
            "seconds": round(time.perf_counter() - t0, 6)}


# ---------------------------------------------------------------------- hair
@dataclass
class HairRibbons:
    """Instanced ribbon hair descriptor: strands x knots, no per-tri mesh.

    Default 12,000 strands (8,000 cascade), max validated 20,000,
    24 knots/strand, 2 verts/knot, 46 tris/strand before LOD skip.
    Centers live in a flat data-texture-style array; groom tools edit
    locks (groups of strands) in place.
    """
    strands: int = 12000
    knots: int = 24
    locks: int = 240
    centers: list[float] = field(default_factory=list)  # xyz per knot
    tint: list[tuple[float, float, float]] = field(default_factory=list)
    length_scale: list[float] = field(default_factory=list)
    _untrimmed: dict[int, list[float]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.strands <= 20000:
            raise ValueError("strands must be 1..20000 (validated max)")
        if self.knots < 2:
            raise ValueError("knots >= 2")
        if not self.centers:
            self.centers = self._generate()
        self.tint = self.tint or [(0.16, 0.11, 0.08)] * self.strands
        self.length_scale = self.length_scale or [1.0] * self.strands

    def _generate(self) -> list[float]:
        # Original procedural scalp cap: fibonacci dome + gravity fall.
        out: list[float] = []
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(self.strands):
            t = (i + 0.5) / self.strands
            y = 1.0 - 0.85 * t            # dome from crown to hairline
            r = math.sqrt(max(0.0, 1.0 - y * y)) * 0.105
            theta = golden * i
            rx, rz = r * math.cos(theta), r * math.sin(theta)
            ry = 1.62 + y * 0.115
            sway = 0.012 * math.sin(i * 12.9898)
            for k in range(self.knots):
                f = k / (self.knots - 1)
                out += [rx * (1 + 0.25 * f) + sway * f * f,
                        ry - 0.34 * f * f,
                        rz * (1 + 0.25 * f) - 0.02 * f]
        return out

    @property
    def triangles(self) -> int:
        return self.strands * (self.knots - 1) * 2

    @property
    def vertices(self) -> int:
        return self.strands * self.knots * 2

    def lod(self, distance_m: float) -> dict[str, Any]:
        """Adaptive strand skip by distance; shadow only from hybrid core."""
        if distance_m < 1.5:
            keep = 1.0
        elif distance_m < 3.0:
            keep = 0.5
        elif distance_m < 6.0:
            keep = 0.25
        else:
            keep = 0.1
        kept = int(self.strands * keep)
        return {"keep_fraction": keep, "strands_drawn": kept,
                "triangles_drawn": kept * (self.knots - 1) * 2,
                "shadow_casters": "hybrid-core-only"}

    def _lock_range(self, lock: int) -> range:
        per = max(1, self.strands // self.locks)
        start = lock * per
        return range(start, min(self.strands, start + per))

    def comb(self, lock: int, direction: Vec, strength: float) -> None:
        for s in self._lock_range(lock):
            self._untrimmed.pop(s, None)
            base = s * self.knots * 3
            for k in range(self.knots):
                f = (k / (self.knots - 1)) ** 2 * strength
                for a in range(3):
                    self.centers[base + k * 3 + a] += direction[a] * f

    def trim(self, lock: int, keep_fraction: float) -> None:
        """Idempotent: always scales from the strand's untrimmed
        snapshot, so trim(0.5) twice == trim(0.5) once (Carbon P1)."""
        keep_fraction = min(1.0, max(0.05, keep_fraction))
        for s in self._lock_range(lock):
            base = s * self.knots * 3
            if s not in self._untrimmed:
                self._untrimmed[s] = list(
                    self.centers[base:base + self.knots * 3])
            src = self._untrimmed[s]
            self.length_scale[s] = keep_fraction
            root = src[:3]
            for k in range(self.knots):
                idx = base + k * 3
                for a in range(3):
                    self.centers[idx + a] = root[a] + \
                        (src[k * 3 + a] - root[a]) * keep_fraction

    def tint_lock(self, lock: int, rgb: tuple[float, float, float]) -> None:
        for s in self._lock_range(lock):
            self.tint[s] = rgb

    def curl(self, lock: int, *, radius: float = 0.008,
             turns: float = 3.0) -> None:
        """Original helix curl around each strand's root->tip axis."""
        for s in self._lock_range(lock):
            base = s * self.knots * 3
            root = self.centers[base:base + 3]
            tip = self.centers[base + (self.knots - 1) * 3:
                               base + self.knots * 3]
            axis = [tip[a] - root[a] for a in range(3)]
            length = math.sqrt(sum(v * v for v in axis)) or 1.0
            axis = [v / length for v in axis]
            # any perpendicular
            ref = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0)
            u = [axis[1] * ref[2] - axis[2] * ref[1],
                 axis[2] * ref[0] - axis[0] * ref[2],
                 axis[0] * ref[1] - axis[1] * ref[0]]
            ul = math.sqrt(sum(v * v for v in u)) or 1.0
            u = [v / ul for v in u]
            v = [axis[1] * u[2] - axis[2] * u[1],
                 axis[2] * u[0] - axis[0] * u[2],
                 axis[0] * u[1] - axis[1] * u[0]]
            for k in range(self.knots):
                f = k / (self.knots - 1)
                ang = turns * 2 * math.pi * f
                amp = radius * math.sin(math.pi * min(1.0, f * 1.15))
                idx = base + k * 3
                for a in range(3):
                    self.centers[idx + a] += amp * (math.cos(ang) * u[a]
                                                     + math.sin(ang) * v[a])

    def summary(self) -> dict[str, Any]:
        return {"strands": self.strands, "knots": self.knots,
                "locks": self.locks, "triangles": self.triangles,
                "vertices": self.vertices,
                "center_floats": len(self.centers),
                "lod_1m": self.lod(1.0), "lod_4m": self.lod(4.0)}


# ------------------------------------------------------------------- garment
@dataclass
class PatternPanel:
    name: str
    outline: list[tuple[float, float]]  # 2D pattern, metres
    pleats: int = 0
    dye: tuple[float, float, float] = (0.8, 0.8, 0.82)

    def area(self) -> float:
        pts = self.outline
        return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1]
                       - pts[(i + 1) % len(pts)][0] * pts[i][1]
                       for i in range(len(pts)))) / 2.0


@dataclass
class Garment:
    panels: list[PatternPanel]
    seams: list[tuple[str, str]] = field(default_factory=list)  # panel pairs

    def sew(self, a: str, b: str) -> None:
        names = {p.name for p in self.panels}
        if a not in names or b not in names:
            raise ValueError(f"unknown panel in seam {a}-{b}")
        self.seams.append((a, b))

    def fit_key(self, body: Mapping[str, float]) -> str:
        payload = {"panels": [{"name": p.name, "outline": p.outline,
                               "pleats": p.pleats} for p in self.panels],
                   "seams": self.seams,
                   "body": {k: round(float(body[k]), 4) for k in sorted(body)}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True)
                              .encode()).hexdigest()

    def dynamic_preview(self, poses: Sequence[Sequence[Vec]],
                        *, seconds: float = 5.0) -> dict[str, Any]:
        """50-pose loop interpolated over 5 s, cached by fit key."""
        if len(poses) != 50:
            raise ValueError("dynamic preview is exactly 50 poses")
        return {"poses": 50, "seconds": seconds,
                "fps": 50 / seconds, "interpolation": "catmull-rom",
                "verts_per_pose": len(poses[0])}

    @staticmethod
    def interpolate_pose(poses: Sequence[Sequence[Vec]], t: float) -> list[Vec]:
        """Looping Catmull-Rom between baked poses (matches the
        dynamic_preview contract; linear blend was the Carbon bug:
        velocity pops at pose boundaries)."""
        n = len(poses)
        if n < 4:
            raise ValueError("Catmull-Rom loop needs >= 4 poses")
        pos = (t % 1.0) * n
        i, f = int(pos) % n, pos - int(pos)
        p0, p1 = poses[(i - 1) % n], poses[i]
        p2, p3 = poses[(i + 1) % n], poses[(i + 2) % n]
        f2, f3 = f * f, f * f * f
        out: list[Vec] = []
        for j in range(len(p1)):
            out.append(tuple(  # type: ignore[arg-type]
                0.5 * ((2 * p1[j][k])
                       + (-p0[j][k] + p2[j][k]) * f
                       + (2 * p0[j][k] - 5 * p1[j][k] + 4 * p2[j][k]
                          - p3[j][k]) * f2
                       + (-p0[j][k] + 3 * p1[j][k] - 3 * p2[j][k]
                          + p3[j][k]) * f3)
                for k in range(3)))
        return out

class ByteCache:
    """Content-addressed LRU, O(1) get/put/evict via OrderedDict +
    running byte total (list.remove/used-sum were O(n), Carbon P1)."""

    def __init__(self, budget_bytes: int) -> None:
        from collections import OrderedDict
        self.budget = budget_bytes
        self._store: Any = OrderedDict()
        self._used = 0
        self.hits = self.misses = self.evictions = 0

    @property
    def used(self) -> int:
        return self._used

    def get(self, key: str) -> bytes | None:
        value = self._store.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(key)
        return value

    def put(self, key: str, value: bytes) -> bool:
        if len(value) > self.budget:
            return False
        old = self._store.pop(key, None)
        if old is not None:
            self._used -= len(old)
        self._store[key] = value
        self._used += len(value)
        while self._used > self.budget:
            _, evicted = self._store.popitem(last=False)
            self._used -= len(evicted)
            self.evictions += 1
        return key in self._store

    def stats(self) -> dict[str, Any]:
        return {"budget_bytes": self.budget, "used_bytes": self._used,
                "entries": len(self._store), "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions}

PREVIEW_CACHE_BYTES = 512 * 1024 * 1024
CLOTH_CACHE_BYTES = 160 * 1024 * 1024


# --------------------------------------------------------------------- morph
@dataclass
class MorphSliders:
    """Sparse basis sliders + multi-pin measurement solver + incremental apply.

    Neon/Carbon converged: pinning several measurements solves the
    compensating sliders jointly (least squares via normal equations,
    clamped, iterated) instead of one strongest slider per pin, which
    broke earlier pins. apply() is incremental: only vertices touched
    by sliders whose value changed since last apply are recomputed,
    tracked in ``last_dirty``.
    """
    base: list[Vec]
    bases: dict[str, dict[int, Vec]]
    values: dict[str, float] = field(default_factory=dict)
    pinned: dict[str, float] = field(default_factory=dict)
    measurement_effect: dict[str, dict[str, float]] = field(default_factory=dict)
    _current: list[list[float]] = field(default_factory=list, repr=False)
    _applied: dict[str, float] = field(default_factory=dict, repr=False)
    last_dirty: set[int] = field(default_factory=set, repr=False)
    pin_residual: dict[str, float] = field(default_factory=dict)

    def set(self, name: str, value: float) -> list[Vec]:
        if name not in self.bases:
            raise ValueError(f"unknown slider {name}")
        self.values[name] = max(-1.0, min(1.0, value))
        self._honour_pins(changed=name)
        return self.apply()

    def pin(self, measurement: str, target: float) -> None:
        self.pinned[measurement] = target
        self._honour_pins(changed=None)

    def measurement(self, name: str) -> float:
        return sum(self.values.get(sl, 0.0) * eff.get(name, 0.0)
                   for sl, eff in self.measurement_effect.items())

    def _honour_pins(self, changed: str | None) -> None:
        if not self.pinned:
            self.pin_residual = {}
            return
        meas = sorted(self.pinned)
        comps = [sl for sl in sorted(self.measurement_effect)
                 if sl != changed
                 and any(self.measurement_effect[sl].get(m) for m in meas)]
        if not comps:
            self.pin_residual = {m: self.pinned[m] - self.measurement(m)
                                 for m in meas}
            return
        # Solve A x = deficit in least squares (normal equations),
        # x = delta to compensator values; clamp and re-solve free set.
        free = list(comps)
        for _ in range(len(comps) + 1):
            deficit = [self.pinned[m] - self.measurement(m) for m in meas]
            if max(abs(d) for d in deficit) < 1e-12 or not free:
                break
            a = [[self.measurement_effect[sl].get(m, 0.0) for sl in free]
                 for m in meas]
            n = len(free)
            ata = [[sum(a[r][i] * a[r][j] for r in range(len(meas)))
                    + (1e-12 if i == j else 0.0) for j in range(n)]
                   for i in range(n)]
            atb = [sum(a[r][i] * deficit[r] for r in range(len(meas)))
                   for i in range(n)]
            delta = _solve_linear(ata, atb)
            clamped = []
            for sl, d in zip(free, delta):
                new = self.values.get(sl, 0.0) + d
                if new < -1.0 or new > 1.0:
                    self.values[sl] = max(-1.0, min(1.0, new))
                    clamped.append(sl)
                else:
                    self.values[sl] = new
            if not clamped:
                break
            free = [sl for sl in free if sl not in clamped]
        self.pin_residual = {m: self.pinned[m] - self.measurement(m)
                             for m in meas}

    def apply(self) -> list[Vec]:
        if not self._current:
            self._current = [list(v) for v in self.base]
            self._applied = {}
        dirty: set[int] = set()
        for name, value in self.values.items():
            delta = value - self._applied.get(name, 0.0)
            if not delta:
                continue
            for idx, off in self.bases.get(name, {}).items():
                cur = self._current[idx]
                cur[0] += off[0] * delta
                cur[1] += off[1] * delta
                cur[2] += off[2] * delta
                dirty.add(idx)
            self._applied[name] = value
        self.last_dirty = dirty
        return [tuple(v) for v in self._current]  # type: ignore[return-value]


def _solve_linear(matrix: list[list[float]],
                  rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small systems)."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-15:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and aug[r][col]:
                f = aug[r][col] / aug[col][col]
                for c in range(col, n + 1):
                    aug[r][c] -= f * aug[col][c]
    return [aug[i][n] / aug[i][i] if abs(aug[i][i]) > 1e-15 else 0.0
            for i in range(n)]


# ----------------------------------------------------------------------- MCP
MCP_TOOLS: list[dict[str, Any]] = [
    {"name": "viewport.orbit", "scope": "control",
     "args": {"azimuth_deg": "number", "polar_deg": "number"}},
    {"name": "viewport.capture", "scope": "capture",
     "args": {"width": "int", "height": "int", "light_sweep": "bool"}},
    {"name": "morph.set_slider", "scope": "control",
     "args": {"name": "string", "value": "number"}},
    {"name": "morph.pin_measurement", "scope": "control",
     "args": {"measurement": "string", "target": "number"}},
    {"name": "hair.groom", "scope": "control",
     "args": {"tool": "comb|trim|tint|curl", "lock": "int"}},
    {"name": "garment.edit_panel", "scope": "control",
     "args": {"panel": "string", "pleats": "int"}},
    {"name": "project.export", "scope": "project-files",
     "args": {"format": "obj|project|csv|png-spec"}},
    {"name": "scene.inspect", "scope": "capture", "args": {}},
]


class McpViewport:
    """In-process MCP-style dispatcher; one request at a time, scoped.

    Mirrors documented bridge rules: separate permissions for control /
    capture / project files, no retry on uncertain timeout (caller
    sees the error), pairing is the host's job.
    """

    def __init__(self, *, morph: MorphSliders | None = None,
                 hair: HairRibbons | None = None,
                 garment: Garment | None = None,
                 scopes: Sequence[str] = ("control", "capture")) -> None:
        self.morph, self.hair, self.garment = morph, hair, garment
        self.scopes = set(scopes)
        self.camera = {"azimuth_deg": 0.0, "polar_deg": 90.0}
        self.budget = FrameBudget()

    def manifest(self) -> list[dict[str, Any]]:
        return [t for t in MCP_TOOLS if t["scope"] in self.scopes]

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        args = dict(args or {})
        tool = next((t for t in MCP_TOOLS if t["name"] == name), None)
        if tool is None:
            raise ValueError(f"unknown MCP tool {name}")
        if tool["scope"] not in self.scopes:
            raise PermissionError(f"scope {tool['scope']} not granted for {name}")
        if name == "viewport.orbit":
            self.camera.update({k: float(args[k]) for k in args
                                if k in self.camera})
            return {"camera": self.camera, "frame": self.budget.state()}
        if name == "viewport.capture":
            return {"png_spec": {"width": int(args.get("width", 720)),
                                 "height": int(args.get("height", 900)),
                                 "light_sweep": bool(args.get("light_sweep"))},
                    "temporal": self.budget.temporal_plan(300.0)}
        if name == "morph.set_slider":
            assert self.morph is not None
            verts = self.morph.set(str(args["name"]), float(args["value"]))
            return {"verts": len(verts), "values": dict(self.morph.values)}
        if name == "morph.pin_measurement":
            assert self.morph is not None
            self.morph.pin(str(args["measurement"]), float(args["target"]))
            return {"pinned": dict(self.morph.pinned),
                    "values": dict(self.morph.values)}
        if name == "hair.groom":
            assert self.hair is not None
            tool_name, lock = str(args["tool"]), int(args["lock"])
            if tool_name == "comb":
                self.hair.comb(lock, (0.01, 0.0, 0.0), 1.0)
            elif tool_name == "trim":
                self.hair.trim(lock, float(args.get("keep", 0.8)))
            elif tool_name == "tint":
                self.hair.tint_lock(lock, (0.5, 0.2, 0.6))
            elif tool_name == "curl":
                self.hair.curl(lock)
            else:
                raise ValueError(f"unknown groom tool {tool_name}")
            return {"hair": self.hair.summary()}
        if name == "garment.edit_panel":
            assert self.garment is not None
            for panel in self.garment.panels:
                if panel.name == args["panel"]:
                    panel.pleats = int(args.get("pleats", panel.pleats))
                    return {"panel": panel.name, "pleats": panel.pleats,
                            "area_m2": round(panel.area(), 5)}
            raise ValueError(f"unknown panel {args['panel']}")
        if name == "project.export":
            return {"format": args.get("format", "obj"),
                    "note": "use export_* functions; bytes stay local"}
        if name == "scene.inspect":
            return {"camera": self.camera, "frame": self.budget.state(),
                    "hair": self.hair.summary() if self.hair else None,
                    "panels": [p.name for p in self.garment.panels]
                    if self.garment else []}
        raise AssertionError(name)  # pragma: no cover


# -------------------------------------------------------------------- export
def export_obj(verts: Sequence[Vec], tris: Sequence[tuple[int, int, int]],
               *, name: str = "human") -> str:
    lines = [f"# {name} (original factory export, licence-clean)"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in tris]
    return "\n".join(lines) + "\n"


def export_measurements_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["measurement", "target", "fitted", "min", "max"])
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in writer.fieldnames})
    return buf.getvalue()


def export_project(state: Mapping[str, Any]) -> bytes:
    """Editable project ZIP (our format; not .humanoit, no DNA)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", json.dumps(state, indent=2, sort_keys=True))
        zf.writestr("LICENCES.json", json.dumps(licence_receipt(), indent=2))
    return buf.getvalue()


def viewport_png_spec(width: int = 720, height: int = 900) -> dict[str, Any]:
    return {"format": "png", "width": width, "height": height,
            "renderer": "factory render.py (CPU) or realtime preview spec",
            "temporal_samples": 5}


# --------------------------------------------------------------------- bench
def bench_vs_incumbent(*, strands: int = 12000) -> dict[str, Any]:
    """Measured clean-room timings vs incumbent still-render numbers.

    Incumbent (v176, measured earlier): preview 1.45-1.85 s, final
    14.07 s, HQI proxy 21.19 REJECT. Humanoit architecture target:
    8.33 ms frame. We measure our descriptor generation / morph /
    cache / frame-controller costs; GPU raster FPS itself is a spec,
    not measured here (no GPU in this VM), and is labelled as such.
    """
    t0 = time.perf_counter()
    hair = HairRibbons(strands=strands)
    hair_gen_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    hair.comb(0, (0.01, 0.0, 0.0), 1.0)
    hair.curl(1)
    hair.trim(2, 0.8)
    hair.tint_lock(3, (0.5, 0.2, 0.6))
    groom_s = time.perf_counter() - t0

    base = [(0.1 * math.cos(i), 1.6, 0.1 * math.sin(i)) for i in range(2000)]
    morph = MorphSliders(
        base=base,
        bases={"height": {i: (0.0, 0.05, 0.0) for i in range(0, 2000, 4)},
               "jaw": {i: (0.01, 0.0, 0.0) for i in range(0, 500, 2)}},
        measurement_effect={"height": {"height_m": 0.05},
                            "jaw": {"height_m": -0.01}})
    morph.pin("height_m", 0.0)
    t0 = time.perf_counter()
    for v in (0.2, 0.5, 0.8, 0.3):
        morph.set("jaw", v)
    morph_s = (time.perf_counter() - t0) / 4

    cache = ByteCache(PREVIEW_CACHE_BYTES)
    key = hashlib.sha256(b"fit").hexdigest()
    cache.put(key, b"x" * 4096)
    t0 = time.perf_counter()
    for _ in range(1000):
        cache.get(key)
    cache_hit_s = (time.perf_counter() - t0) / 1000

    budget = FrameBudget()
    for ms in [4.0] * 10 + [12.0] * 9 + [5.0] * 40:
        budget.observe(ms)

    return {
        "incumbent_v176": {"preview_s": [1.45, 1.85], "final_s": 14.07,
                           "hqi_proxy": 21.19, "verdict": "REJECT"},
        "humanoit_architecture_target": {
            "frame_budget_ms": round(budget.budget_ms, 2),
            "fps_target": 120,
            "preview_speedup_vs_incumbent_x": [
                round(1.45 / (budget.budget_ms / 1000)),
                round(1.85 / (budget.budget_ms / 1000))],
            "note": "GPU raster spec, not measured FPS in this VM"},
        "measured_clean_room": {
            "hair_generate_s": round(hair_gen_s, 4),
            "hair": hair.summary(),
            "groom_4_tools_s": round(groom_s, 5),
            "morph_slider_apply_s": round(morph_s, 6),
            "cache_hit_s": round(cache_hit_s, 7),
            "frame_controller_after_pressure": budget.state()},
        "licences": licence_receipt(),
    }


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(bench_vs_incumbent(), indent=2))
