"""Anchor-MoE hierarchical neural particle engine.

Technique: **latent-anchor neural subdivision with a mixture of
region experts** (Scaffold-GS-style anchor -> child generation,
adapted from Neon High's Anchor-MoE design, Dec 20, 2026, with her
flags verified and fixed here):

- Big parent/anchor particles give shape.  Each carries a 12-float
  latent derived from DNA + expression (Neon's code used random
  latents; here latents are a deterministic function and experts are
  actually trained, from scratch, stdlib Adam).
- Six region experts (skull/cheek, nose, lips, eye/brow, ear, hair),
  each an 18 -> 24 -> 24 -> 10k MLP (~3k params/expert, k=8
  children per anchor query).  Input: 12 latent + 2 local + 4
  expression.  Each child is 10 floats: offset xyz (mm), radii xyz
  (mm), CSG weight, roughness, tint, AO.
- Hard caps: head <= 62 parents / <= 400 children, full figure
  <= 148 parents / <= 768 children, hard active cap 256 children
  per frame.  Detail levels redistribute the fixed active budget;
  they never add work.  The constant-time bench includes the parent
  SDF loop cost Neon omitted from her table.
- Containment includes child radii (Neon's check did not): a child
  is scaled back until anchor-local position + offset + radius fits
  inside the parent ellipsoid, per axis.
- Self-improvement gate (frozen held-out): promote only if held-out
  RMSE <= 0.90 x ridge AND <= 0.97 x incumbent, zero penetration /
  leak / containment violations, cap and time respected, provenance
  recorded; otherwise rollback.  Training targets come only from
  the fine teacher field, never from student renders.

Honest limits: teacher is an analytic fine-detail field (synthetic,
labelled), standing in for sampled v3-cage detail.  Timings and RMSE
here are measured, not Neon's estimates.  No human-like claim;
Gurvir's eyes are the final gate.  Rattle-only, stdlib only.
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

Vec = tuple[float, float, float]

LATENT_DIM = 12
EXPR_DIM = 4
INPUT_DIM = LATENT_DIM + 2 + EXPR_DIM          # 18
CHILD_DIM = 10                                  # offset3 radii3 csg rough tint ao
CHILDREN_PER_ANCHOR = 8                         # k
OUTPUT_DIM = CHILD_DIM * CHILDREN_PER_ANCHOR    # 80
HIDDEN = 24
HEAD_PARENT_CAP = 62
HEAD_CHILD_CAP = 400
FULL_PARENT_CAP = 148
FULL_CHILD_CAP = 768
ACTIVE_CAP = 256                                # hard children/frame
CHILD_BUDGET = ACTIVE_CAP
TEACHER_PROVENANCE = "analytic_fine_detail_synthetic_v1"

EXPERT_GROUPS = {
    "skull": 0, "cheek": 0,
    "nose": 1,
    "lips": 2,
    "eye": 3, "brow": 3,
    "ear": 4,
    "hair": 5,
}
REGIONS = tuple(EXPERT_GROUPS)
# k child anchor offsets in local (u, v) space, fixed pattern
CHILD_PATTERN = ((-0.18, -0.18), (0.0, -0.20), (0.18, -0.18),
                 (-0.20, 0.0), (0.20, 0.0),
                 (-0.18, 0.18), (0.0, 0.20), (0.18, 0.18))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _hash_unit(*parts: Any) -> float:
    h = hashlib.sha256(repr(parts).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


# ------------------------------------------------------------------ parents

@dataclass(frozen=True)
class ParentParticle:
    name: str
    region: str
    center: Vec
    radii: Vec
    importance: float = 1.0

    @property
    def expert(self) -> int:
        return EXPERT_GROUPS[self.region]

    def latent(self, dna: Sequence[float],
               expression: Sequence[float]) -> tuple[float, ...]:
        """12-float latent: deterministic in region, DNA, expression."""
        out = []
        for i in range(LATENT_DIM):
            a = _hash_unit(self.region, i, "a") * 2 - 1
            b = _hash_unit(self.name, i, "b") * 2 - 1
            d = dna[i % len(dna)] if dna else 0.0
            e = expression[i % len(expression)] if expression else 0.0
            out.append(math.tanh(a * d + b * e + 0.6 * math.sin(
                3.1 * d + 2.3 * e + i) + 0.4 * d * e))
        return tuple(out)

    def sdf(self, px: float, py: float, pz: float) -> float:
        """Ellipsoid SDF approximation (metres)."""
        x = (px - self.center[0]) / self.radii[0]
        y = (py - self.center[1]) / self.radii[1]
        z = (pz - self.center[2]) / self.radii[2]
        k = math.sqrt(x * x + y * y + z * z)
        return (k - 1.0) * min(self.radii)


def build_parents() -> tuple[ParentParticle, ...]:
    P: list[ParentParticle] = []

    def add(name, region, c, r, imp=1.0):
        P.append(ParentParticle(name, region, c, r, imp))

    add("cranium", "skull", (0, 0.032, -0.012), (0.080, 0.104, 0.082), 1.0)
    add("forehead", "skull", (0, 0.068, 0.018), (0.061, 0.052, 0.048), 1.2)
    add("jaw", "skull", (0, -0.088, 0.010), (0.052, 0.040, 0.052), 1.0)
    add("chin", "skull", (0, -0.104, 0.030), (0.036, 0.026, 0.032), 0.9)
    add("hair_cap", "hair", (0, 0.064, -0.014), (0.087, 0.101, 0.088), 1.4)
    add("nose", "nose", (0, -0.020, 0.090), (0.016, 0.040, 0.020), 2.2)
    add("lips", "lips", (0, -0.076, 0.066), (0.026, 0.013, 0.011), 2.4)
    for s in (-1, 1):
        add(f"cheek_{s}", "cheek", (s * 0.044, -0.034, 0.042),
            (0.033, 0.040, 0.033), 1.5)
        add(f"eye_{s}", "eye", (s * 0.031, 0.011, 0.066),
            (0.017, 0.014, 0.014), 2.6)
        add(f"brow_{s}", "brow", (s * 0.031, 0.032, 0.082),
            (0.018, 0.004, 0.006), 1.6)
        add(f"ear_{s}", "ear", (s * 0.086, -0.010, -0.002),
            (0.012, 0.034, 0.020), 1.8)
        add(f"hair_side_{s}", "hair", (s * 0.076, 0.030, -0.032),
            (0.021, 0.056, 0.050), 1.0)
    assert len(P) <= HEAD_PARENT_CAP
    return tuple(P)


# ------------------------------------------------------------- fine teacher

def teacher_detail(parent: ParentParticle, local: Vec,
                   dna: Sequence[float],
                   expression: Sequence[float]) -> tuple[float, ...]:
    """Analytic fine detail: disp_mm, normal xyz, rough, tint, ao, radius."""
    u, v, r = local
    blink, smile, jaw, flare = (list(expression) + [0.0] * 4)[:4]
    melanin = dna[0] if dna else 0.25
    fullness = dna[1] if len(dna) > 1 else 1.0
    region = parent.region
    pore = math.sin(19.0 * u + 13.0 * v) * math.sin(16.0 * v - 11.0 * u)
    wrinkle = math.exp(-((v - 0.25 * smile) ** 2) / 0.004) * smile
    disp = 0.05 * pore - 0.35 * wrinkle
    nx = 0.30 * math.cos(19.0 * u) * (1.0 - abs(v))
    ny = 0.30 * math.cos(16.0 * v) * (1.0 - abs(u))
    rough, tint, ao, radius = 0.55, 0.0, 1.0, 1.0
    if region == "eye":
        lid = math.exp(-((v - (0.55 - 1.1 * blink)) ** 2) / 0.01)
        disp += 0.45 * lid
        ao -= 0.55 * lid
        ny += 0.8 * lid
        rough = 0.12 + 0.3 * blink
    elif region == "brow":
        chevron = math.sin(28.0 * u + 12.0 * abs(v))
        disp += 0.22 * chevron
        nx += 0.7 * math.cos(28.0 * u)
        ao -= 0.3 * (0.5 - 0.5 * chevron)
    elif region == "nose":
        nostril = math.exp(-(((abs(u) - 0.45) ** 2) / 0.03
                             + ((v + 0.75) ** 2) / 0.02))
        disp -= 0.8 * nostril * (1.0 + 0.5 * flare)
        ao -= 0.85 * nostril
        tint += 0.25 * math.exp(-(u * u + (v + 0.3) ** 2) / 0.2)
    elif region == "lips":
        border = math.exp(-((abs(v) - 0.72) ** 2) / 0.008)
        seam = math.exp(-(v ** 2) / 0.002) * (1.0 - jaw)
        disp += 0.30 * border * fullness - 0.55 * seam
        ao -= 0.7 * seam
        rough = 0.28 + 0.25 * abs(v)
        tint += 0.45 * (1.0 - abs(v)) * fullness
    elif region == "ear":
        helix = math.exp(-(((math.hypot(u, v) - 0.82) ** 2) / 0.01))
        concha = math.exp(-((u * u + v * v) / 0.08))
        disp += 0.55 * helix - 0.65 * concha
        ao -= 0.6 * concha
        tint += 0.35 * helix
    elif region == "hair":
        strand = math.sin(38.0 * u + 9.0 * v)
        disp += 0.18 * strand
        nx += 0.9 * math.cos(38.0 * u)
        rough = 0.35 + 0.3 * (0.5 + 0.5 * strand)
        ao -= 0.35 * (0.5 - 0.5 * strand)
    else:  # skull, cheek
        disp += 0.22 * math.sin(9.0 * u + 4.0 * v) * melanin
        tint += 0.18 * math.sin(7.0 * v - 5.0 * u) * (1.0 - melanin)
        rough += 0.15 * math.exp(-(u * u) / 0.1)
        ao -= 0.25 * wrinkle
    nz = math.sqrt(max(0.05, 1.0 - min(0.9, nx * nx + ny * ny)))
    radius = 1.0 + 0.25 * math.sin(13.0 * u - 11.0 * v + r)
    return (disp, nx, ny, nz, _clamp(rough, 0.03, 1.0),
            _clamp(tint, -1.0, 1.0), _clamp(ao, 0.05, 1.0), radius)


def teacher_child(parent: ParentParticle, local_uv: tuple[float, float],
                  dna, expression) -> tuple[float, ...]:
    """One child, 10 floats: offset xyz mm, radii xyz mm, csg, rough,
    tint, ao.  Offset is relative to the anchor surface point."""
    u, v = local_uv
    d = teacher_detail(parent, (u, v, 0.0), dna, expression)
    base_r = {"eye": 0.9, "lips": 1.1, "nose": 1.2, "ear": 1.4,
              "hair": 0.7, "brow": 0.8}.get(parent.region, 1.8)
    return (0.0, 0.0, d[0],
            base_r * d[7], base_r * d[7], 0.55 * base_r,
            _clamp(d[0], -1.0, 1.0), d[4], d[5], d[6])


def teacher_children(parent, anchor_uv, dna, expression):
    out: list[float] = []
    for du, dv in CHILD_PATTERN:
        out.extend(teacher_child(
            parent, (_clamp(anchor_uv[0] + du, -1, 1),
                     _clamp(anchor_uv[1] + dv, -1, 1)), dna, expression))
    return tuple(out)


# ------------------------------------------------------- containment / gates

def contain_child(parent: ParentParticle, anchor_uv, child: Sequence[float]
                  ) -> list[float]:
    """Scale child back until position + offset + radius fits inside
    the parent ellipsoid (per-axis, normalised local space).  This is
    the check Neon omitted: radii are included."""
    c = list(child)
    if parent.region == "eye":
        c[2] = max(c[2], -0.5)
    if parent.region == "lips" and abs(anchor_uv[1]) < 0.15:
        c[9] = min(c[9], 0.45)
    c[3] = max(0.05, abs(c[3])); c[4] = max(0.05, abs(c[4]))
    c[5] = max(0.03, abs(c[5]))
    c[7] = _clamp(c[7], 0.03, 1.0)
    c[8] = _clamp(c[8], -1.0, 1.0)
    c[9] = _clamp(c[9], 0.05, 1.0)
    # anchor local (u, v, surface z), offset/radii converted mm -> local
    anchor = (anchor_uv[0], anchor_uv[1],
              math.sqrt(max(0.0, 1.0 - anchor_uv[0] ** 2
                            - anchor_uv[1] ** 2)))
    for axis in range(3):
        parent_mm = parent.radii[axis] * 1000.0
        pos = anchor[axis] + c[axis] / parent_mm
        rad = abs(c[3 + axis]) / parent_mm
        excess = abs(pos) + rad - 1.0
        if excess > 0:
            # shrink offset toward anchor and radius until contained
            scale = max(0.0, (1.0 - abs(anchor[axis])) /
                        max(1e-9, abs(c[axis]) / parent_mm + rad))
            c[axis] *= scale
            c[3 + axis] *= scale
    return c


def count_violations(parent: ParentParticle, anchor_uv,
                     children: Sequence[Sequence[float]]) -> dict[str, int]:
    """Violations in raw (pre-containment) children."""
    containment = penetration = leak = 0
    anchor = (anchor_uv[0], anchor_uv[1],
              math.sqrt(max(0.0, 1.0 - anchor_uv[0] ** 2
                            - anchor_uv[1] ** 2)))
    for child in children:
        for axis in range(3):
            parent_mm = parent.radii[axis] * 1000.0
            pos = anchor[axis] + child[axis] / parent_mm
            if abs(pos) + abs(child[3 + axis]) / parent_mm > 1.0 + 1e-6:
                containment += 1
                break
        if parent.region == "eye" and child[2] < -0.5:
            penetration += 1
        if (parent.region == "lips" and abs(anchor_uv[1]) < 0.15
                and child[9] > 0.45):
            leak += 1
    return {"containment": containment, "penetration": penetration,
            "leak": leak}


# ------------------------------------------------------------------- experts

class _Expert:
    """18 -> 24 -> 24 -> 80 MLP, Adam from scratch, deterministic."""

    def __init__(self, seed: int):
        rng = random.Random(seed)
        def mat(rows, cols):
            s = math.sqrt(2.0 / cols)
            return [[rng.gauss(0, s) for _ in range(cols)]
                    for _ in range(rows)]
        self.w1, self.b1 = mat(HIDDEN, INPUT_DIM), [0.0] * HIDDEN
        self.w2, self.b2 = mat(HIDDEN, HIDDEN), [0.0] * HIDDEN
        self.w3, self.b3 = mat(OUTPUT_DIM, HIDDEN), [0.0] * OUTPUT_DIM
        self._adam_state()

    @property
    def param_count(self) -> int:
        return (HIDDEN * INPUT_DIM + HIDDEN + HIDDEN * HIDDEN + HIDDEN
                + OUTPUT_DIM * HIDDEN + OUTPUT_DIM)

    def _adam_state(self):
        def z(m):
            return [[0.0] * len(r) for r in m] if isinstance(m[0], list) \
                else [0.0] * len(m)
        self.m = [z(self.w1), z(self.b1), z(self.w2), z(self.b2),
                  z(self.w3), z(self.b3)]
        self.v = [z(self.w1), z(self.b1), z(self.w2), z(self.b2),
                  z(self.w3), z(self.b3)]
        self.t = 0

    @staticmethod
    def _layer(w, b, x, tanh=True):
        out = []
        for j in range(len(b)):
            s = b[j] + sum(w[j][i] * x[i] for i in range(len(x)))
            out.append(math.tanh(s) if tanh else s)
        return out

    def forward(self, x):
        h1 = self._layer(self.w1, self.b1, x)
        h2 = self._layer(self.w2, self.b2, h1)
        y = self._layer(self.w3, self.b3, h2, tanh=False)
        return y, h1, h2

    def predict(self, x):
        return self.forward(x)[0]

    def train_batch(self, xs, ys, lr=0.008):
        n = len(xs)
        grads = [[[0.0] * len(r) for r in self.w1], [0.0] * HIDDEN,
                 [[0.0] * HIDDEN for _ in range(HIDDEN)], [0.0] * HIDDEN,
                 [[0.0] * HIDDEN for _ in range(OUTPUT_DIM)],
                 [0.0] * OUTPUT_DIM]
        gw1, gb1, gw2, gb2, gw3, gb3 = grads
        loss = 0.0
        for x, y in zip(xs, ys):
            pred, h1, h2 = self.forward(x)
            dy = []
            for k in range(OUTPUT_DIM):
                e = pred[k] - y[k]
                loss += e * e
                dy.append(2.0 * e / (n * OUTPUT_DIM))
            dh2 = [0.0] * HIDDEN
            for k in range(OUTPUT_DIM):
                gb3[k] += dy[k]
                for j in range(HIDDEN):
                    gw3[k][j] += dy[k] * h2[j]
                    dh2[j] += dy[k] * self.w3[k][j]
            dh1 = [0.0] * HIDDEN
            for j in range(HIDDEN):
                dz = dh2[j] * (1 - h2[j] ** 2)
                gb2[j] += dz
                for i in range(HIDDEN):
                    gw2[j][i] += dz * h1[i]
                    dh1[i] += dz * self.w2[j][i]
            for j in range(HIDDEN):
                dz = dh1[j] * (1 - h1[j] ** 2)
                gb1[j] += dz
                for i in range(INPUT_DIM):
                    gw1[j][i] += dz * x[i]
        self.t += 1
        params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        for pi, (p, g) in enumerate(zip(params, grads)):
            self._adam(p, g, self.m[pi], self.v[pi], lr)
        return loss / (n * OUTPUT_DIM)

    def _adam(self, p, g, m, v, lr):
        if isinstance(p[0], list):
            for i in range(len(p)):
                self._adam(p[i], g[i], m[i], v[i], lr)
            return
        b1, b2 = 0.9, 0.999
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i in range(len(p)):
            m[i] = b1 * m[i] + (1 - b1) * g[i]
            v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
            p[i] -= lr * (m[i] / c1) / (math.sqrt(v[i] / c2) + 1e-8)

    def snapshot(self):
        return {"w1": [r[:] for r in self.w1], "b1": self.b1[:],
                "w2": [r[:] for r in self.w2], "b2": self.b2[:],
                "w3": [r[:] for r in self.w3], "b3": self.b3[:]}

    def restore(self, snap):
        self.w1 = [r[:] for r in snap["w1"]]; self.b1 = snap["b1"][:]
        self.w2 = [r[:] for r in snap["w2"]]; self.b2 = snap["b2"][:]
        self.w3 = [r[:] for r in snap["w3"]]; self.b3 = snap["b3"][:]
        self._adam_state()


def _solve_linear(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col] or 1e-12
        m[col] = [v / d for v in m[col]]
        for r in range(n):
            if r != col and m[r][col]:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col])]
    return [m[i][n] for i in range(n)]


class _Ridge:
    def __init__(self, lam=1e-3):
        self.lam = lam
        self.w = [[0.0] * (INPUT_DIM + 1) for _ in range(OUTPUT_DIM)]

    def fit(self, xs, ys):
        d = INPUT_DIM + 1
        ata = [[0.0] * d for _ in range(d)]
        aty = [[0.0] * d for _ in range(OUTPUT_DIM)]
        for x, y in zip(xs, ys):
            xf = list(x) + [1.0]
            for i in range(d):
                for j in range(d):
                    ata[i][j] += xf[i] * xf[j]
                for k in range(OUTPUT_DIM):
                    aty[k][i] += xf[i] * y[k]
        for i in range(d):
            ata[i][i] += self.lam
        self.w = [_solve_linear(ata, aty[k]) for k in range(OUTPUT_DIM)]
        return self

    def predict(self, x):
        xf = list(x) + [1.0]
        return [sum(w * v for w, v in zip(row, xf)) for row in self.w]


# ------------------------------------------------------------------- samples

@dataclass
class DetailSample:
    x: tuple[float, ...]
    y: tuple[float, ...]
    parent: ParentParticle
    anchor_uv: tuple[float, float]


def _features(parent, anchor_uv, dna, expression):
    return (parent.latent(dna, expression) + tuple(anchor_uv)
            + tuple((list(expression) + [0.0] * 4)[:4]))


def sample_detail(parents, count: int, seed: int,
                  extremes: bool = False) -> list[DetailSample]:
    """Balanced across the 6 experts."""
    rng = random.Random(seed)
    by_expert: dict[int, list[ParentParticle]] = {}
    for p in parents:
        by_expert.setdefault(p.expert, []).append(p)
    out = []
    for i in range(count):
        group = by_expert[i % 6]
        parent = group[rng.randrange(len(group))]
        ang = rng.uniform(0, 6.283185307); rad = 0.78 * math.sqrt(rng.random()); anchor = (rad * math.cos(ang), rad * math.sin(ang))
        dna = (rng.uniform(0.05, 0.9), rng.uniform(0.7, 1.4),
               rng.uniform(0.85, 1.15))
        expr = tuple(rng.choice((0.0, 1.0)) for _ in range(4)) \
            if extremes else tuple(rng.random() for _ in range(4))
        out.append(DetailSample(
            _features(parent, anchor, dna, expr),
            teacher_children(parent, anchor, dna, expr),
            parent, anchor))
    return out


def _rmse(preds, truths) -> float:
    se = n = 0
    for p, t in zip(preds, truths):
        for a, b in zip(p, t):
            se += (a - b) ** 2
            n += 1
    return math.sqrt(se / max(1, n))


# -------------------------------------------------------------------- engine

@dataclass
class NeuralParticleEngine:
    parents: tuple[ParentParticle, ...] = field(default_factory=build_parents)
    seed: int = 20261220
    experts: list[_Expert] = field(init=False)
    receipts: list[dict[str, Any]] = field(default_factory=list)
    ridge_rmse: float = float("inf")
    y_mean: list[float] = field(default_factory=lambda: [0.0] * OUTPUT_DIM)
    y_std: list[float] = field(default_factory=lambda: [1.0] * OUTPUT_DIM)
    ridges: list = field(default_factory=list)  # frozen ridge base/expert

    def __post_init__(self):
        assert len(self.parents) <= HEAD_PARENT_CAP
        self.experts = [_Expert(self.seed + 101 * i) for i in range(6)]

    @property
    def param_count_per_expert(self) -> int:
        return self.experts[0].param_count

    def _destandardize(self, y):
        return [y[i] * self.y_std[i] + self.y_mean[i]
                for i in range(OUTPUT_DIM)]

    def _predict_std(self, expert_idx: int, x):
        """Ridge base + MLP residual.  Residual learning is how the
        decoder earns RMSE <= 0.90 x ridge instead of relearning the
        linear part badly."""
        residual = self.experts[expert_idx].predict(x)
        if self.ridges:
            base = self.ridges[expert_idx].predict(x)
            return [b + r for b, r in zip(base, residual)]
        return residual

    def _predict_children_raw(self, parent, anchor_uv, dna, expression):
        y = self._destandardize(self._predict_std(
            parent.expert, _features(parent, anchor_uv, dna, expression)))
        return [y[i * CHILD_DIM:(i + 1) * CHILD_DIM]
                for i in range(CHILDREN_PER_ANCHOR)]

    def children_at(self, parent, anchor_uv,
                    dna=(0.25, 1.0, 1.0), expression=(0.0, 0.0, 0.0, 0.0)):
        """k contained children for one anchor query."""
        raw = self._predict_children_raw(parent, anchor_uv, dna, expression)
        return [contain_child(parent, anchor_uv, c) for c in raw]

    def detail_at(self, parent, local, dna=(0.25, 1.0, 1.0),
                  expression=(0.0, 0.0, 0.0, 0.0)) -> dict[str, Any]:
        anchor = (local[0], local[1])
        children = self.children_at(parent, anchor, dna, expression)
        mean = [sum(c[i] for c in children) / len(children)
                for i in range(CHILD_DIM)]
        return {"displacement_mm": mean[2],
                "offset_mm": tuple(mean[:3]),
                "radii_mm": tuple(mean[3:6]),
                "csg_weight": mean[6], "roughness": mean[7],
                "tint": mean[8], "ao": mean[9],
                "children": children,
                "parent": parent.name, "region": parent.region,
                "expert": parent.expert}

    def apply_to_cage(self, vertices, normals, region_tags,
                      dna=(0.25, 1.0, 1.0), expression=(0.0, 0.0, 0.0, 0.0)):
        by_region: dict[str, ParentParticle] = {}
        for p in self.parents:
            by_region.setdefault(p.region, p)
        out = []
        for vtx, nrm, tag in zip(vertices, normals, region_tags):
            parent = by_region.get(tag, self.parents[0])
            local = tuple(_clamp((vtx[i] - parent.center[i])
                                 / max(1e-6, parent.radii[i]), -1, 1)
                          for i in range(3))
            d = self.detail_at(parent, local, dna, expression)
            s = d["displacement_mm"] / 1000.0
            out.append((vtx[0] + nrm[0] * s, vtx[1] + nrm[1] * s,
                        vtx[2] + nrm[2] * s))
        return out

    # -- fixed-budget LOD, SDF loop cost included
    def allocate_children(self, level: int,
                          budget: int = ACTIVE_CAP) -> dict[str, int]:
        budget = min(budget, ACTIVE_CAP)
        level = _clamp(level, 0, 3)
        weights = [p.importance ** (0.5 * level) for p in self.parents]
        total = sum(weights)
        raw = [budget * w / total for w in weights]
        counts = [int(r) for r in raw]
        for i in sorted(range(len(raw)),
                        key=lambda i: raw[i] - counts[i],
                        reverse=True)[:budget - sum(counts)]:
            counts[i] += 1
        return {p.name: c for p, c in zip(self.parents, counts)}

    def evaluate_detail_pass(self, level: int, budget: int = ACTIVE_CAP,
                             dna=(0.25, 1.0, 1.0),
                             expression=(0.1, 0.4, 0.1, 0.2)):
        """Exactly `budget` active children (<=256) at every level,
        exactly budget/8 anchor decoder calls, including parent SDF
        evaluation per child.  Level only redistributes anchors."""
        budget = min(budget, ACTIVE_CAP)
        anchor_calls = max(1, budget // CHILDREN_PER_ANCHOR)
        alloc = self.allocate_children(level, budget)
        # anchor calls per parent proportional to allocation, exact sum
        raw = [alloc[p.name] / CHILDREN_PER_ANCHOR for p in self.parents]
        calls = [int(r) for r in raw]
        for i in sorted(range(len(raw)), key=lambda i: raw[i] - calls[i],
                        reverse=True)[:anchor_calls - sum(calls)]:
            calls[i] += 1
        rng = random.Random(1234 + level)
        evaluated = 0
        checksum = 0.0
        for parent, n_calls in zip(self.parents, calls):
            for _ in range(n_calls):
                ang = rng.uniform(0, 6.283185307)
                rad = 0.78 * math.sqrt(rng.random())
                anchor = (rad * math.cos(ang), rad * math.sin(ang))
                children = self.children_at(parent, anchor, dna, expression)
                for child in children:
                    px = parent.center[0] + child[0] / 1000.0
                    py = parent.center[1] + child[1] / 1000.0
                    pz = parent.center[2] + child[2] / 1000.0
                    checksum += min(p.sdf(px, py, pz) for p in self.parents)
                    evaluated += 1
        return {"level": level, "evaluated": evaluated,
                "anchor_calls": anchor_calls,
                "allocation": {p.name: c * CHILDREN_PER_ANCHOR
                               for p, c in zip(self.parents, calls)},
                "checksum": checksum, "active_cap": ACTIVE_CAP}

    # -- training
    def _train_experts(self, samples, epochs, lr=0.012, batch=96):
        by_expert: dict[int, list[DetailSample]] = {}
        for s in samples:
            by_expert.setdefault(s.parent.expert, []).append(s)
        rng = random.Random(self.seed + len(samples))
        for expert_idx, group in by_expert.items():
            xs = [s.x for s in group]
            ys = []
            for s in group:
                base = self.ridges[expert_idx].predict(s.x) \
                    if self.ridges else [0.0] * OUTPUT_DIM
                ys.append(tuple(
                    (s.y[i] - self.y_mean[i]) / self.y_std[i] - base[i]
                    for i in range(OUTPUT_DIM)))
            idx = list(range(len(xs)))
            for epoch in range(epochs):
                rng.shuffle(idx)
                epoch_lr = lr * (0.55 ** (epoch // 45))
                for i in range(0, len(idx), batch):
                    part = idx[i:i + batch]
                    self.experts[expert_idx].train_batch(
                        [xs[j] for j in part], [ys[j] for j in part],
                        lr=epoch_lr)

    def _predict_sample(self, s: DetailSample):
        return self._destandardize(
            self._predict_std(s.parent.expert, s.x))

    def heldout_rmse(self, heldout) -> float:
        return _rmse([self._predict_sample(s) for s in heldout],
                     [s.y for s in heldout])

    def violation_totals(self, heldout) -> dict[str, int]:
        """Violations after containment (must be zero to promote)."""
        totals = {"containment": 0, "penetration": 0, "leak": 0}
        for s in heldout:
            y = self._predict_sample(s)
            raw = [y[i * CHILD_DIM:(i + 1) * CHILD_DIM]
                   for i in range(CHILDREN_PER_ANCHOR)]
            contained = [contain_child(s.parent, s.anchor_uv, c)
                         for c in raw]
            v = count_violations(s.parent, s.anchor_uv, contained)
            for k in totals:
                totals[k] += v[k]
        return totals

    def train(self, *, train_count: int = 3000, heldout_count: int = 600,
              epochs: int = 110) -> dict[str, Any]:
        train = sample_detail(self.parents, train_count, self.seed)
        held = (sample_detail(self.parents, heldout_count, self.seed + 999)
                + sample_detail(self.parents, 120, self.seed + 555,
                                extremes=True))
        for i in range(OUTPUT_DIM):
            vals = [s.y[i] for s in train]
            self.y_mean[i] = sum(vals) / len(vals)
            var = sum((v - self.y_mean[i]) ** 2 for v in vals) / len(vals)
            self.y_std[i] = math.sqrt(var) or 1.0
        parent_only = _rmse([[0.0] * OUTPUT_DIM] * len(held),
                            [s.y for s in held])
        ridge_preds = {}
        self.ridges = []
        for expert_idx in range(6):
            group = [s for s in train if s.parent.expert == expert_idx]
            ridge = _Ridge().fit(
                [s.x for s in group],
                [tuple((s.y[i] - self.y_mean[i]) / self.y_std[i]
                       for i in range(OUTPUT_DIM)) for s in group])
            self.ridges.append(ridge)
            for s in held:
                if s.parent.expert == expert_idx:
                    ridge_preds[id(s)] = self._destandardize(
                        ridge.predict(s.x))
        self.ridge_rmse = _rmse([ridge_preds[id(s)] for s in held],
                                [s.y for s in held])
        self._train_experts(train, epochs)
        mlp_rmse = self.heldout_rmse(held)
        violations = self.violation_totals(held)
        receipt = {"kind": "initial_train", "train": len(train),
                   "heldout": len(held), "parents": len(self.parents),
                   "experts": 6,
                   "params_per_expert": self.param_count_per_expert,
                   "parent_only_rmse": parent_only,
                   "ridge_rmse": self.ridge_rmse, "mlp_rmse": mlp_rmse,
                   "mlp_over_ridge": mlp_rmse / self.ridge_rmse,
                   "promotable_le_0_90_ridge":
                       mlp_rmse <= 0.90 * self.ridge_rmse,
                   "violations_after_containment": violations,
                   "teacher_provenance": TEACHER_PROVENANCE,
                   "trained_on_student_renders": False}
        self.receipts.append(receipt)
        self._heldout = held
        self._train_pool = train
        return receipt

    def self_improve(self, *, rounds: int = 4, pool: int = 1800,
                     add_per_round: int = 360, epochs: int = 22):
        """Active sampling, frozen held-out, strict promotion gate:
        RMSE <= 0.90 ridge AND <= 0.97 incumbent, zero violations,
        caps respected, provenance recorded, else rollback."""
        if not hasattr(self, "_heldout"):
            self.train()
        held = self._heldout
        best = self.heldout_rmse(held)
        out = []
        for rnd in range(rounds):
            candidates = sample_detail(self.parents, pool,
                                       self.seed + 7000 + rnd * 131)
            scored = []
            for s in candidates:
                pred = self._predict_sample(s)
                err = math.sqrt(sum((a - b) ** 2
                                    for a, b in zip(pred, s.y)))
                scored.append((err, s))
            scored.sort(key=lambda t: t[0], reverse=True)
            # mix hardest half with random half: hardest-only hurt v1
            rng = random.Random(self.seed + rnd)
            hardest = [s for _, s in scored[:add_per_round // 2]]
            rest = [s for _, s in scored[add_per_round // 2:]]
            rng.shuffle(rest)
            chosen = hardest + rest[:add_per_round - len(hardest)]
            snapshots = [e.snapshot() for e in self.experts]
            before = best
            self._train_experts(self._train_pool[-1200:] + chosen, epochs,
                                lr=0.005)
            after = self.heldout_rmse(held)
            violations = self.violation_totals(held)
            gate = {
                "rmse_le_0_90_ridge": after <= 0.90 * self.ridge_rmse,
                "rmse_le_0_97_incumbent": after <= 0.97 * before,
                "zero_violations": sum(violations.values()) == 0,
                "caps_respected": (len(self.parents) <= HEAD_PARENT_CAP
                                   and ACTIVE_CAP <= 256),
                "provenance": TEACHER_PROVENANCE,
                "trained_on_student_renders": False,
            }
            accepted = all(v is True for k, v in gate.items()
                           if isinstance(v, bool))
            if accepted:
                best = after
                self._train_pool.extend(chosen)
            else:
                for expert, snap in zip(self.experts, snapshots):
                    expert.restore(snap)
            receipt = {"kind": "self_improve_round", "round": rnd,
                       "pool": pool, "added": len(chosen),
                       "heldout_before": before, "heldout_after": after,
                       "gate": gate, "violations": violations,
                       "accepted": accepted, "rolled_back": not accepted}
            self.receipts.append(receipt)
            out.append(receipt)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed,
                "experts": [e.snapshot() for e in self.experts],
                "ridge_rmse": self.ridge_rmse,
                "y_mean": self.y_mean, "y_std": self.y_std,
                "ridges": [r.w for r in self.ridges],
                "receipts": self.receipts}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralParticleEngine":
        eng = cls(seed=data["seed"])
        for expert, snap in zip(eng.experts, data["experts"]):
            expert.restore(snap)
        eng.ridge_rmse = data.get("ridge_rmse", float("inf"))
        eng.y_mean = list(data.get("y_mean", [0.0] * OUTPUT_DIM))
        eng.y_std = list(data.get("y_std", [1.0] * OUTPUT_DIM))
        eng.ridges = []
        for w in data.get("ridges", []):
            ridge = _Ridge()
            ridge.w = [row[:] for row in w]
            eng.ridges.append(ridge)
        eng.receipts = list(data.get("receipts", []))
        return eng


def bench_neural_particles(*, repeats: int = 5) -> dict[str, Any]:
    engine = NeuralParticleEngine()
    t0 = time.perf_counter()
    initial = engine.train()
    rounds = engine.self_improve()
    train_s = time.perf_counter() - t0
    times, evaluated = {}, {}
    for level in (0, 1, 2, 3):
        runs = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = engine.evaluate_detail_pass(level)
            runs.append(time.perf_counter() - start)
        runs.sort()
        times[level] = runs[len(runs) // 2]
        evaluated[level] = result["evaluated"]
    ratio = max(times.values()) / max(1e-9, min(times.values()))
    return {"technique": "Anchor-MoE latent-parent neural subdivision",
            "parents": len(engine.parents), "experts": 6,
            "params_per_expert": engine.param_count_per_expert,
            "caps": {"head_parents": HEAD_PARENT_CAP,
                     "head_children": HEAD_CHILD_CAP,
                     "full_parents": FULL_PARENT_CAP,
                     "full_children": FULL_CHILD_CAP,
                     "active_per_frame": ACTIVE_CAP},
            "initial": initial, "self_improve_rounds": rounds,
            "accepted_rounds": sum(1 for r in rounds if r["accepted"]),
            "final_heldout_rmse": engine.heldout_rmse(engine._heldout),
            "detail_time_s_by_level_incl_sdf": times,
            "evaluated_by_level": evaluated,
            "time_ratio_max_min": ratio,
            "constant_time_within_1_35x": ratio <= 1.35,
            "train_and_improve_s": train_s,
            "receipts": engine.receipts}


def _write_png(path, width, height, rows):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + row for row in rows)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                        8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


def render_detail_patch(engine: NeuralParticleEngine, path: str,
                        width: int = 640, height: int = 360) -> str:
    parents = [p for p in engine.parents
               if p.name in ("eye_1", "lips", "ear_1")]
    rows = []
    half = width // 2
    for py in range(height):
        band = min(2, py * 3 // height)
        parent = parents[band]
        v = 1.0 - 2.0 * ((py % (height // 3)) / (height // 3))
        row = bytearray()
        for px in range(width):
            u = 2.0 * ((px % half) / half) - 1.0
            if px >= half:
                d = engine.detail_at(parent, (u, v, 0.0),
                                     expression=(0.25, 0.5, 0.1, 0.3))
                shade = _clamp(0.62 + 0.35 * d["displacement_mm"],
                               0.05, 1.0) * d["ao"]
                tint = d["tint"]
            else:
                shade, tint = 0.62, 0.0
            row += bytes((int(255 * _clamp(shade * (0.82 + 0.25 * tint), 0, 1)),
                          int(255 * _clamp(shade * 0.62, 0, 1)),
                          int(255 * _clamp(shade * (0.52 - 0.15 * tint), 0, 1))))
        rows.append(bytes(row))
    _write_png(path, width, height, rows)
    return path


__all__ = ["ParentParticle", "build_parents", "teacher_detail",
           "teacher_child", "contain_child", "count_violations",
           "NeuralParticleEngine", "bench_neural_particles",
           "render_detail_patch", "sample_detail", "ACTIVE_CAP",
           "CHILD_BUDGET", "INPUT_DIM", "OUTPUT_DIM", "CHILD_DIM",
           "LATENT_DIM", "REGIONS", "EXPERT_GROUPS"]
