"""A waist-up teacher in scrubs, path traced to a transparent plate.

``human_opus56`` makes a head-and-shoulders portrait. A scene needs a person:
this module takes the same CC0 hm08 body, lowers the arms from the T-ish rest
pose, tailors a V-neck scrub top over it, and renders with the same C kernel
into a straight-alpha PNG plus a JSON sidecar with its real size in metres, so
a 3D scene can stand the plate at the right depth and height.

It only calls ``human_opus56``; it does not change it. Standard library only.
Coordinates as there: metres, z up, the face looks along -y, +x is the
subject's left. Claim: none. Gurvir's eyes are the gate.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import human_opus56 as o
from .human_v9 import TIER1, dna_vertices, load_model
from .materials import decode_png_rgba, encode_png_rgba
from .mesh import Mesh, MeshPart
from .spatial_receipts import Camera as View
from .spatial_receipts import render_ids

Vec = tuple[float, float, float]
LOWER_DEG = 34.0                 # rest pose holds the upper arm 41 deg out
TURN_DEG = 38.0                  # humerus turned in: forearms meet in front
SLEEVE_M = 0.190                 # shoulder joint to hem, along the arm
BAND_W, BAND_H = 0.024, 0.0013   # neck facing: width and raise
HEM_W = 0.020
SCRUBS = (0.022, 0.098, 0.112)   # linear albedo, deep teal
GROOM = {"hairs": 64000, "guides": 1500, "brows": 620, "lashes": 120,
         "lashes_low": 62, "stubble": 6000, "hair_melanin": 2.6,
         "hair_top_mm": 44, "hair_volume_mm": 15, "hair_side_mm": 7.5}
_ctx: dict[str, Any] = {}


# -------------------------------------------------------------------- pose
def joint(name: str) -> Vec:
    """Centre of an hm08 joint helper."""
    if "joints" not in _ctx:
        model, _ = load_model(TIER1)
        verts, ids = dna_vertices(model), defaultdict(set)
        for g, f in model["faces"]:
            if g.startswith("joint-"):
                ids[g[6:]].update(int(t.split("/")[0]) - 1 for t in f)
        _ctx["joints"] = {k: tuple(sum(verts[i][a] for i in v) / len(v)
                                   for a in range(3)) for k, v in ids.items()}
    return _ctx["joints"][name]


def _arm(p: Vec) -> tuple[float, Vec]:
    """Distance along the rest-pose upper arm from the shoulder joint."""
    s, e = joint("l-shoulder"), joint("l-elbow")
    d = o._norm([e[a] - s[a] for a in range(3)])
    q = (abs(p[0]) - s[0], p[1] - s[1], p[2] - s[2])
    return sum(a * b for a, b in zip(q, d)), d


def arm_weights(pos: Sequence[Vec], quads) -> list[float]:
    """0 on the torso, 1 on the arm, harmonic in between. Diffusing over the
    mesh, not through space, keeps the ribs from following a nearby arm."""
    w, free = [], []
    for i, p in enumerate(pos):
        t, _ = _arm(p)
        if p[2] < 1.15 and abs(p[0]) < 0.27:   # hips: past the elbow by
            w.append(0.0)                      # distance, but not the arm
        elif t > 0.085 and abs(p[0]) > 0.17:
            w.append(1.0)
        elif abs(p[0]) < 0.135 or t < -0.09:
            w.append(0.0)
        else:
            w.append(min(1.0, max(0.0, (t + 0.05) / 0.13)))
            free.append(i)
    ring: dict[int, set[int]] = defaultdict(set)
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            ring[a].add(b)
            ring[b].add(a)
    for _ in range(160):
        for i in free:
            r = ring[i]
            w[i] += 0.9 * (sum(w[j] for j in r) / len(r) - w[i])
    return w


def lower_arm(p: Vec, w: float) -> Vec:
    """Turn the arm about its own axis, spread along the humerus as real
    rotation is, then swing it down about the front-back axis through the
    shoulder. Angles are blended, not matrices, so nothing loses volume."""
    if w <= 0:
        return p
    s, side = joint("l-shoulder"), 1.0 if p[0] >= 0 else -1.0
    t, d = _arm(p)
    turn = math.radians(TURN_DEG) * w * o._smooth(0.04, 0.235, t)
    if turn:                                   # Rodrigues about the arm axis
        q = (abs(p[0]) - s[0], p[1] - s[1], p[2] - s[2])
        c, k, x = math.cos(turn), o._dot(q, d), o._cross(d, q)
        q = [q[a] * c + x[a] * math.sin(turn) + d[a] * k * (1 - c)
             for a in range(3)]
        p = (side * (s[0] + q[0]), s[1] + q[1], s[2] + q[2])
    a = math.radians(LOWER_DEG) * w
    x, z = abs(p[0]) - s[0], p[2] - s[2]
    return (side * (s[0] + x * math.cos(a) + z * math.sin(a)), p[1],
            s[2] - x * math.sin(a) + z * math.cos(a))


# lid margins read off the hm08 mesh, degrees around the eyeball centre:
# azimuth (towards the temple), upper margin elevation, lower margin elevation
LIDS = ((-41, -14, -14), (-35, -8, -20), (-27, -2, -23), (-14, 2, -25),
        (4, 4, -26), (21, 5, -26), (38, 2, -25), (52, 0, -23), (63, -3, -21),
        (72, -8, -16), (76, -13, -13))


def lid_margins(azimuth: float) -> tuple[float, float]:
    if azimuth <= LIDS[0][0] or azimuth >= LIDS[-1][0]:
        return LIDS[0 if azimuth <= LIDS[0][0] else -1][1:]
    for a, b in zip(LIDS, LIDS[1:]):
        if a[0] <= azimuth <= b[0]:
            f = (azimuth - a[0]) / (b[0] - a[0])
            return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])
    raise AssertionError(azimuth)


def close_lid(p: Vec, amount: float) -> Vec:
    """Slide the upper lid down over the eyeball until its margin meets the
    lower one. It moves by angle about the eye centre, so it follows the ball
    instead of cutting through it, and rides out over the cornea."""
    cx, cy, cz = o.EYE_CENTRE
    side = 1.0 if p[0] >= 0 else -1.0
    x, y, z = side * p[0] - cx, cy - p[1], p[2] - cz
    d = math.sqrt(x * x + y * y + z * z)
    if amount <= 0 or d > 0.040 or y < 0:
        return p
    flat = math.hypot(x, y)
    az, el = math.degrees(math.atan2(x, y)), math.degrees(math.atan2(z, flat))
    top, low = lid_margins(az)
    if el < (top + low) / 2 or top - low < 0.5:
        return p
    w = (1 - o._smooth(top + 2, top + 46, el)) * (1 - o._smooth(0.024, 0.040, d))
    w *= amount
    el2 = math.radians(el - w * (top - low - 1.0))
    d += 0.0024 * w * o._smooth(0, 14, top - low)
    k = d * math.cos(el2) / max(flat, 1e-9)
    return (side * (cx + x * k), cy - y * k, cz + d * math.sin(el2))


def posed_body(blink: float = 0.0):
    """Upper body quads, posed. ``tags`` carries (distance along the arm, arm
    weight) per vertex, so later cuts follow the cloth and not the space."""
    if blink:
        pos, *rest = posed_body()
        return ([close_lid(p, blink) for p in pos], *rest)
    if "body" not in _ctx:
        pos, quads, uvs, quad_uvs = o.base_quads(lambda c: c[2] > 0.74, warp=True)
        w = arm_weights(pos, quads)
        tags = [(_arm(p)[0], k) for p, k in zip(pos, w)]
        _ctx["body"] = ([lower_arm(p, k) for p, k in zip(pos, w)], quads, uvs,
                        quad_uvs, tags)
    return _ctx["body"]


def _subset(keep, blink: float = 0.0):
    """Faces whose every vertex passes ``keep(posed point, tag)``."""
    pos, quads, uvs, quad_uvs, tags = posed_body(blink)
    ok = [keep(p, t) for p, t in zip(pos, tags)]
    ids: dict[int, int] = {}
    uid: dict[int, int] = {}
    q2, u2 = [], []
    for q, u in zip(quads, quad_uvs):
        if all(ok[i] for i in q):
            q2.append(tuple(ids.setdefault(i, len(ids)) for i in q))
            u2.append(tuple(uid.setdefault(i, len(uid)) for i in u))
    return ([pos[i] for i in ids], q2, [uvs[i] for i in uid], u2,
            [tags[i] for i in ids])


# ---------------------------------------------------------------- skin
def skin_surfaces(head_levels: int = 3, blink: float = 0.0) -> list[o.Surface]:
    """Head to upper chest at full detail, forearms and hands one step less.
    A blink rebuilds the head only."""
    out = []
    for name, levels, keep in (
            ("body_skin", head_levels,
             lambda p, t: p[2] > 1.285 and abs(p[0]) < 0.165),
            ("body_skin_arms", max(1, head_levels - 1),
             lambda p, t: t[1] > 0.99 and t[0] > 0.10)):
        if blink and name != "body_skin":
            continue
        pos, quads, uvs, quad_uvs, _ = _subset(keep, blink)
        for _ in range(levels):
            pos, quads, uvs, quad_uvs = o.catmull_clark(pos, quads, uvs, quad_uvs)
        s = o._surface(name, pos, quads, uvs, quad_uvs)
        if name == "body_skin":
            o.skin_masks(s)
        else:
            s.attr = [(0.0, 0.0, 0.0, 0.0)] * len(s.pos)
        out.append(s)
    return out


# -------------------------------------------------------------- scrub top
def neck_field(p: Vec) -> float:
    """Positive where there is cloth: under a V in front, under a shallow
    curve behind, and everywhere past the side of the neck."""
    front = 1.349 + 1.22 * math.sqrt(p[0] ** 2 + 0.004 ** 2)
    k = o._smooth(-0.050, 0.000, p[1])
    line = front * (1 - k) + 1.466 * k
    return max((line - p[2]) * 0.62, abs(p[0]) - 0.084)


def _ease(p: Vec, tag: Sequence[float]) -> float:
    """Minimum gap between cloth and skin. Scrubs hang off the shoulders and
    stand clear of the waist and the sleeve opening."""
    t, w = tag
    waist = o._smooth(1.33, 1.10, p[2]) * (1 - w)
    return 0.0050 + 0.0150 * waist + 0.0110 * w * o._smooth(0.02, 0.17, t)


def _drape(p: Vec, tag: Sequence[float]) -> float:
    """Extra outward slack that makes folds, metres, never negative."""
    t, w = tag
    n = o._value_noise
    side = 1.0 if p[0] >= 0 else -1.0
    x = abs(p[0])

    def ridge(v: float, sharp: float) -> float:      # rounded, never a crease
        return math.exp(-(v * sharp * 1.25) ** 2)
    # long vertical folds that open towards the hem
    hang = o._smooth(1.34, 1.08, p[2]) * (1 - w)
    fold = ridge(n(p[0] * 17 + p[2] * 1.5 + side, p[2] * 2.2 + p[1] * 9, 3), 1.9)
    # pulls that radiate from the armpit across the chest
    ax, az = x - 0.150, p[2] - 1.290
    r, ang = math.hypot(ax, az), math.atan2(az, -ax)
    arm = math.exp(-(r / 0.090) ** 2) * o._smooth(0.008, 0.035, r) * (1 - w)
    pull = ridge(n(ang * 3.1 + side * 5, r * 7, 8), 2.1)
    # rings where the lowered sleeve bunches
    ring = w * ridge(n(t * 30 + p[1] * 7, p[1] * 11 + side * 3, 12), 2.0)
    soft = 0.5 + 0.5 * n(p[0] * 10 + 3, p[2] * 9, 5)
    return (0.0095 * hang * fold + 0.0075 * arm * pull + 0.0050 * ring
            + 0.0030 * soft)


POCKET = (0.040, 0.126, 1.135, 1.248)     # subject's left chest: x0 x1 z0 z1


def pocket_height(x: float, z: float) -> float:
    """Raise of the patch pocket over the shirt: one cloth thickness, a folded
    band along the top, stitches just inside the edge, and a mouth that
    stands slightly open. Negative outside, so the edge tucks in."""
    x0, x1, z0, z1 = POCKET
    corner = 0.75 * max(0.0, 0.016 - (z - z0))        # clipped lower corners
    d = min(x - x0 - corner, x1 - x - corner, z - z0, z1 - z)
    if d < 0:
        return -0.0010
    mid = (x - x0) / (x1 - x0)
    mouth = 0.0022 * math.sin(math.pi * mid) * o._smooth(z1 - 0.030, z1, z)
    band = 0.0007 * o._smooth(0.0190, 0.0184, z1 - z)
    row = min(abs(d - 0.0035), abs(z1 - z - 0.0165) if d > 0.0035 else 1.0)
    stitch = 0.0006 * math.exp(-(row / 0.0007) ** 2)
    return -0.0010 + (0.0026 * o._smooth(0.0, 0.0010, d) + band + mouth - stitch)


def pocket_patch(cloth: "Cloth", step: float = 0.0007) -> o.Surface:
    """The pocket as its own fine mesh: the shirt's vertices are 2.8 mm apart,
    too coarse to carry a stitch."""
    x0, x1, z0, z1 = POCKET
    nx, nz = round((x1 - x0) / step) + 3, round((z1 - z0) / step) + 3
    front = [q for q in cloth.pos if q[1] < -0.04 and x0 - 0.02 < q[0] < x1 + 0.02
             and z0 - 0.02 < q[2] < z1 + 0.02]
    knots: dict[tuple[int, int], tuple[Vec, Vec]] = {}
    pitch = 8                              # shirt surface sampled every 5.6 mm
    for i in range(0, nx + pitch, pitch):
        for k in range(0, nz + pitch, pitch):
            x, z = x0 + (i - 1) * step, z0 + (k - 1) * step
            q = min(front, key=lambda v: (v[0] - x) ** 2 + (v[2] - z) ** 2)
            knots[i, k] = cloth.lay((x, q[1], z), 0.0)
    pos, uv = [], []
    for k in range(nz):
        for i in range(nx):
            a, b = i // pitch * pitch, k // pitch * pitch
            f, g = (i - a) / pitch, (k - b) / pitch
            four = ((knots[a, b], (1 - f) * (1 - g)), (knots[a + pitch, b], f * (1 - g)),
                    (knots[a, b + pitch], (1 - f) * g),
                    (knots[a + pitch, b + pitch], f * g))
            h = pocket_height(x0 + (i - 1) * step, z0 + (k - 1) * step)
            pos.append(tuple(sum(w * (q[c] + n[c] * h) for (q, n), w in four)
                             for c in range(3)))
            uv.append((i * step, k * step))
    quads = [(k * nx + i, k * nx + i + 1, (k + 1) * nx + i + 1, (k + 1) * nx + i)
             for k in range(nz - 1) for i in range(nx - 1)]
    nrm = o.quad_normals(pos, quads)
    if nrm[len(nrm) // 2][1] > 0:          # must face out of the chest
        quads = [q[::-1] for q in quads]
        nrm = [tuple(-c for c in v) for v in nrm]
    out = o.Surface("garment_pocket", pos, nrm, uv, [
        t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], quads=quads)
    out.attr = [(0.0, 0.0, 0.0, 0.0)] * len(pos)
    return out


class Cloth:
    """Nearest-vertex lookup, so trims can be laid on the cloth surface."""

    def __init__(self, pos: Sequence[Vec], nrm: Sequence[Vec], cell=0.012):
        self.pos, self.nrm, self.cell = pos, nrm, cell
        self.grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for i, p in enumerate(pos):
            self.grid[self._key(p)].append(i)

    def _key(self, p):
        return tuple(math.floor(c / self.cell) for c in p)

    def lay(self, p: Vec, height: float) -> tuple[Vec, Vec]:
        """Drop ``p`` onto the cloth, then lift it by ``height``."""
        k = self._key(p)
        near = [i for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                for i in self.grid.get((k[0] + a, k[1] + b, k[2] + c), ())]
        if not near:
            raise ValueError("trim point is not on the cloth")
        near = sorted((math.dist(p, self.pos[i]), i) for i in near)[:8]
        w = [1 / (d * d + 1e-8) for d, _ in near]
        t = sum(w)
        q = [sum(a * self.pos[i][k] for a, (_, i) in zip(w, near)) / t
             for k in range(3)]
        n = o._norm([sum(a * self.nrm[i][k] for a, (_, i) in zip(w, near))
                     for k in range(3)])
        d = sum((p[k] - q[k]) * n[k] for k in range(3))
        return tuple(p[k] + n[k] * (height - d) for k in range(3)), n


def _loops(edges: Sequence[tuple[int, int]]) -> list[list[int]]:
    nxt, loops = dict(edges), []
    while nxt:
        a = start = next(iter(nxt))
        loop = []
        while a in nxt:
            loop.append(a)
            a = nxt.pop(a)
        if a == start and len(loop) > 8:
            loops.append(loop)
    return loops


def _resample(pts: Sequence[Vec], n: int, soften: int = 2) -> list[Vec]:
    seg = [math.dist(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    total, out, i, acc = sum(seg), [], 0, 0.0
    for k in range(n):
        want = total * k / n
        while acc + seg[i] < want:
            acc += seg[i]
            i += 1
        f = (want - acc) / max(seg[i], 1e-12)
        a, b = pts[i], pts[(i + 1) % len(pts)]
        out.append(tuple(a[c] + f * (b[c] - a[c]) for c in range(3)))
    for _ in range(soften):
        out = [tuple(0.25 * out[j - 1][c] + 0.5 * out[j][c]
                     + 0.25 * out[(j + 1) % n][c] for c in range(3))
               for j in range(n)]
    return out


def _trim(name: str, loop: list[Vec], cloth: Cloth, width: float,
          inward) -> o.Surface:
    """A facing: a folded strip laid along a cut edge, with a rolled edge and
    two stitch channels. ``inward(point)`` grows towards the cloth."""
    n = len(loop)
    rows = [(-0.0006, -0.0010), (-0.0008, 0.0004), (0.0002, BAND_H),
            (0.0018, BAND_H), (0.0024, BAND_H - 0.0006), (0.0030, BAND_H)]
    rows += [(width * f, BAND_H) for f in (0.3, 0.5, 0.7)]
    rows += [(width - 0.0030, BAND_H), (width - 0.0024, BAND_H - 0.0006),
             (width - 0.0018, BAND_H), (width - 0.0002, BAND_H * 0.9),
             (width + 0.0004, -0.0008)]
    pos, uv, dirs = [], [], []
    for i, p in enumerate(loop):
        t = o._norm([loop[(i + 2) % n][k] - loop[i - 2][k] for k in range(3)])
        _, m = cloth.lay(p, 0.0)
        b = o._norm(o._cross(t, m))
        e = 0.004
        if inward(tuple(p[k] + b[k] * e for k in range(3))) < inward(
                tuple(p[k] - b[k] * e for k in range(3))):
            b = tuple(-c for c in b)
        dirs.append(b)
    for _ in range(6):                    # a mitre at the V, not a pleat
        dirs = [o._norm([dirs[j - 1][k] + 2 * dirs[j][k] + dirs[(j + 1) % n][k]
                         for k in range(3)]) for j in range(n)]
    run = 0.0
    for i, (p, b) in enumerate(zip(loop, dirs)):
        for s, h in rows:
            q = tuple(p[k] + b[k] * s for k in range(3))
            try:
                q, _ = cloth.lay(q, h)
            except ValueError:
                pass
            pos.append(q)
            uv.append((run, s))
        run += math.dist(p, loop[(i + 1) % n])
    m = len(rows)
    quads = [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + j + 1,
              i * m + j + 1) for i in range(n) for j in range(m - 1)]
    nrm = o.quad_normals(pos, quads)
    mid = (n // 3) * m + 6
    if sum(a * b for a, b in zip(nrm[mid], cloth.lay(pos[mid], 0.0)[1])) < 0:
        quads = [q[::-1] for q in quads]
        nrm = [tuple(-c for c in v) for v in nrm]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    out = o.Surface(name, pos, nrm, uv, tris, quads=quads)
    out.attr = [(0.0, 0.0, 0.0, 0.0)] * len(pos)
    return out


def _settle(p, body, nrm, ease, quads, rounds: int) -> list[Vec]:
    """Let cloth relax over the body without getting closer than ``ease``."""
    ring: dict[int, set[int]] = defaultdict(set)
    count: dict[tuple[int, int], int] = defaultdict(int)
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            ring[a].add(b)
            ring[b].add(a)
            count[min(a, b), max(a, b)] += 1
    rim = {i for k, c in count.items() if c == 1 for i in k}
    near = [None if i in rim else tuple(ring[i]) for i in range(len(p))]
    for _ in range(rounds):
        out = []
        for q, r, b, n, e in zip(p, near, body, nrm, ease):
            if r is None:
                out.append(q)
                continue
            x = y = z = 0.0
            for k in r:
                v = p[k]
                x += v[0]
                y += v[1]
                z += v[2]
            f = 0.65 / len(r)
            x, y, z = (0.35 * q[0] + f * x, 0.35 * q[1] + f * y,
                       0.35 * q[2] + f * z)
            gap = ((x - b[0]) * n[0] + (y - b[1]) * n[1] + (z - b[2]) * n[2])
            if gap < e:
                gap = e - gap
                x, y, z = x + n[0] * gap, y + n[1] * gap, z + n[2] * gap
            out.append((x, y, z))
        p = out
    return p


def scrub_top(detail: int = 2) -> tuple[list[o.Surface], dict[str, Any]]:
    """Shell from the posed body, settled but never closer than the ease,
    then folds, then a V-neck and sleeve hems cut on smooth curves."""
    pos, quads, _, _, tags = _subset(
        lambda p, t: 0.78 < p[2] < 1.53 and (t[1] < 0.5 or t[0] < 0.245))
    coarse = quads
    nrm = o.quad_normals(pos, quads)
    ease = [_ease(p, t) for p, t in zip(pos, tags)]
    p = _settle([tuple(b[a] + n[a] * e for a in range(3))
                 for b, n, e in zip(pos, nrm, ease)], pos, nrm, ease, quads, 30)
    body, quads, tags, _ = o.catmull_clark(pos, coarse, tags, coarse)
    p, _, _, _ = o.catmull_clark(p, coarse, pos, coarse)
    nrm = o.quad_normals(body, quads)
    p = _settle(p, body, nrm, [_ease(b, t) for b, t in zip(body, tags)],
                quads, 12)
    for _ in range(detail):
        p, quads, tags, _ = o.catmull_clark(p, quads, tags, quads)
    n = o.quad_normals(p, quads)
    p = [tuple(q[a] + m[a] * _drape(q, t) for a in range(3))
         for q, m, t in zip(p, n, tags)]
    field = []
    for q, (t, w) in zip(p, tags):
        hem = SLEEVE_M - t if w > 0.5 else 1.0
        field.append(min(neck_field(q), hem))
    it = iter(field)
    cp, tris, edges = o._clip_below(p, quads, lambda _: next(it))
    cn = o._tri_normals(cp, tris)
    top = o.Surface("garment_scrub", cp, cn,
                    [(q[0], q[2] + q[1]) for q in cp], tris)
    top.attr = [(0.0, 0.0, 0.0, 0.0)] * len(cp)
    cloth, parts, info = Cloth(cp, cn), [top], {"loops": 0, "trims": {}}
    for loop in _loops(edges):
        pts = [cp[i] for i in loop]
        cx = sum(q[0] for q in pts) / len(pts)
        size = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        if size < 0.20:
            continue
        info["loops"] += 1
        if abs(cx) < 0.05:
            name, width, grow = "garment_neck", BAND_W, neck_field
        else:
            s = joint("l-shoulder")
            a = math.radians(LOWER_DEG)
            _, d = _arm((0.0, 0.0, 0.0))
            ax = (d[0] * math.cos(a) + d[2] * math.sin(a), d[1],
                  -d[0] * math.sin(a) + d[2] * math.cos(a))
            name = "garment_hem_" + ("l" if cx > 0 else "r")
            width = HEM_W

            def grow(q, ax=ax, s=s):
                return -((abs(q[0]) - s[0]) * ax[0] + (q[1] - s[1]) * ax[1]
                         + (q[2] - s[2]) * ax[2])
        parts.append(_trim(name, _resample(pts, max(240, int(size / 0.0016))),
                           cloth, width, grow))
        info["trims"][name] = round(size, 3)
    parts.append(pocket_patch(cloth, 0.0007 if detail > 1 else 0.002))
    return parts, info


def poke_through(skin: Sequence[o.Surface], cloth: Sequence[o.Surface],
                 camera: o.Camera, width: int = 200,
                 height: int = 250) -> dict[str, Any]:
    """Pixels where skin is seen although cloth should cover it, from the
    camera that will be used. Judging by nearest vertex instead flags the
    folded armpit, which no camera can see."""
    view = View.look_at(camera.pos, camera.target, width=width, height=height,
                        fov_y_deg=2 * math.degrees(math.atan(camera.tan)))
    parts = [MeshPart(s.name, "body", "m", Mesh(list(s.pos), list(s.tris)))
             for s in (*skin, *cloth)]
    img = render_ids(parts, view)
    seen = leak = shirt = 0
    where = []
    for i, k in enumerate(img.ids):
        if not k:
            continue
        name = img.names[k - 1]
        if not name.startswith("body_skin"):
            shirt += 1
            continue
        seen += 1
        z = img.depth[i]
        x = ((i % width) + 0.5 - view.cx) / view.fx * z
        y = ((i // width) + 0.5 - view.cy) / view.fy * z
        p = tuple(view.eye[a] + x * view.right[a] + y * view.down[a]
                  + z * view.forward[a] for a in range(3))
        # bare: above the neckline (plus its facing), or arm below the hem
        if neck_field(p) < 0.012 or (name == "body_skin_arms" and p[2] < 1.225):
            continue
        leak += 1
        where.append([round(c, 3) for c in p])
    return {"skin_px": seen, "cloth_px": shirt, "leak_px": leak,
            "where": where[:4]}


# ------------------------------------------------------------------- plate
AZIMUTH = -17.0      # camera swings to the subject's right: he faces screen right
DISTANCE, Z_TOP, Z_BOTTOM = 2.9, 1.795, 0.985


def plate_camera() -> o.Camera:
    a = math.radians(AZIMUTH)
    mid = (Z_TOP + Z_BOTTOM) / 2
    pos = (DISTANCE * math.sin(a), -DISTANCE * math.cos(a) - 0.03, 1.50)
    reach = math.dist(pos, (0.0, -0.03, mid))
    return o.Camera(pos, (0.0, -0.03, mid), (Z_TOP - Z_BOTTOM) / 2 / reach)


def board_lights() -> tuple[o.Softbox, ...]:
    """Key from screen right, where the lit board stands."""
    aim = (0.0, -0.06, 1.50)
    return (
        o.Softbox("board", (0.80, -1.38, 1.98), (0.42, 0.55), (0.95, 0.98, 1.0),
                  4.4, aim),
        o.Softbox("room", (-1.45, -1.25, 1.75), (1.10, 1.10), (1.0, 0.93, 0.85),
                  2.0, aim),
        o.Softbox("rim", (-0.72, 0.86, 2.10), (0.45, 0.70), (1.0, 0.95, 0.90),
                  2.6, aim),
        o.Softbox("edge", (0.95, 0.70, 1.95), (0.40, 0.70), (0.86, 0.94, 1.0),
                  2.2, aim))


def surfaces(head_levels: int = 3) -> tuple[list[o.Surface], dict[str, Any]]:
    skin = skin_surfaces(head_levels)
    cloth, info = scrub_top(2 if head_levels > 1 else 1)
    info["poke_through"] = poke_through(skin, cloth, plate_camera())
    return skin + cloth, info


def write_scene(work: Path, camera: o.Camera, *, head_levels: int = 3,
                options: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any]]:
    """The portrait's own scene file with its skin and shirt swapped for ours,
    so eyes, textures, film curve and hair settings stay in one place."""
    code = Path(__file__).read_bytes() + Path(o.__file__).read_bytes()
    key = hashlib.sha256(code + str(head_levels).encode()).hexdigest()[:16]
    store = o.CACHE / f"teacher-{key}"
    index = store / "index.json"
    if not index.exists():
        store.mkdir(parents=True, exist_ok=True)
        parts, info = surfaces(head_levels)
        for s in parts:
            o.write_mesh(store / f"{s.name}.mesh", s)
        info["parts"] = {s.name: len(s.tris) for s in parts}
        index.write_text(json.dumps(info))
    info = json.loads(index.read_text())
    return scene_file(work, camera, {n: store / f"{n}.mesh"
                                     for n in info["parts"]}, options), info


def scene_file(work: Path, camera: o.Camera, meshes: dict[str, Path],
               options: dict[str, Any] | None = None) -> Path:
    """``human_opus56.write_scene`` with its solids replaced by ``meshes``."""
    solids = o.solid_files
    o.solid_files = lambda levels=3: list(meshes.items())
    try:
        return o.write_scene(work, camera, lights=board_lights(), options={
            "cloth": SCRUBS, "backdrop_in": (0.0, 0.0, 0.0),
            "backdrop_out": (0.0, 0.0, 0.0), "vignette": 0.0, "veil": 0.0,
            "grain": 0.0, **GROOM, **(options or {})})
    finally:
        o.solid_files = solids


def develop(prefix: Path, width: int, height: int, *,
            exposure: float = 1.0) -> tuple[bytes, dict[str, Any]]:
    """Linear render on black to straight-alpha sRGB. Coverage is the mean hit
    depth over the local surface depth: missed samples count as zero."""
    hdr, aov = array.array("f"), array.array("f")
    n = width * height
    with open(f"{prefix}.hdr", "rb") as f:
        hdr.fromfile(f, n * 3)
    with open(f"{prefix}.aov", "rb") as f:
        aov.fromfile(f, n * 8)
    depth = aov[6::8]
    # a lone strand has no solid neighbour to compare with, so the subject's
    # typical depth is the least any covered pixel is measured against
    solid = sorted(z for z in depth[::7] if z > 0)
    floor = 0.93 * solid[len(solid) // 2] if solid else 0.0
    out, soft = bytearray(n * 4), 0
    step = [o.view_transform((v, v, v))[1] for v in (0.0, 1.0)]
    assert step[0] < step[1]
    for y in range(height):
        for x in range(width):
            i = y * width + x
            z = depth[i]
            if z <= 0:
                continue
            local = max(floor, max(
                max(depth[yy * width + max(0, x - 2):yy * width + min(width, x + 3)])
                for yy in range(max(0, y - 2), min(height, y + 3))))
            a = 1.0 if z > 0.965 * local else z / local
            soft += a < 1.0
            rgb = o.view_transform([exposure * hdr[i * 3 + c] / a for c in range(3)])
            j = i * 4
            for c in range(3):
                out[j + c] = min(255, max(0, round(rgb[c] * 255)))
            out[j + 3] = round(a * 255)
    alpha = out[3::4]
    cols = [x for x in range(width) if any(alpha[x::width])]
    rows = [y for y in range(height) if any(alpha[y * width:(y + 1) * width])]
    return encode_png_rgba(width, height, bytes(out)), {
        "bbox_px": [cols[0], rows[0], cols[-1] + 1, rows[-1] + 1],
        "coverage": round(sum(alpha) / 255 / n, 4), "soft_edge_px": soft}


def render_plate(out_png: Path, *, width: int = 960, height: int = 1200,
                 spp: int = 96, deadline: float = 240.0, exposure: float = 1.0,
                 head_levels: int = 3, work: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    work = work or Path.home() / ".cache/opus56/L1/teacher"
    cam = plate_camera()
    cfg, info = write_scene(work, cam, head_levels=head_levels, options={
        "width": width, "height": height, "spp": spp, "deadline": deadline})
    stats = o.trace(cfg, work / "out")
    png, matte = develop(work / "out", width, height, exposure=exposure)
    out_png.write_bytes(png)
    span = Z_TOP - Z_BOTTOM
    from .human_score import camera as score_camera
    from .render import project_point
    eye = project_point((0.0, -0.145, 1.622), score_camera(
        cam.pos, cam.target, cam.tan, width, height))
    side = {"height_m": round(span, 4), "crop_bottom_m": Z_BOTTOM,
            "eye_y_frac": round(eye[1] / height, 4),
            "px_per_m": round(height / span, 2), "facing": "screen right",
            "camera": {"azimuth_deg": AZIMUTH, "distance_m": DISTANCE,
                       "height_m": cam.pos[2]},
            "sha256": hashlib.sha256(png).hexdigest()}
    out_png.with_suffix(".json").write_text(json.dumps(side, indent=1) + "\n")
    return {"plate": side, "matte": matte, "geometry": info, "trace": stats,
            "seconds": round(time.time() - t0, 1)}


EYE_STRIP = (1.590, 1.668)      # world heights the blink render covers


def render_blink(open_png: Path, out_png: Path, *, blink: float = 1.0,
                 spp: int = 64, deadline: float = 120.0, exposure: float = 1.0,
                 head_levels: int = 3, work: Path | None = None) -> dict[str, Any]:
    """The same plate with the lids closed. Only a strip across the eyes is
    traced, then feathered into the open-eyed plate, so framing is identical."""
    width, height, base = decode_png_rgba(open_png.read_bytes())
    work = work or Path.home() / ".cache/opus56/L1/teacher-blink"
    cam = plate_camera()
    _, info = write_scene(work, cam, head_levels=head_levels)
    key = hashlib.sha256(Path(__file__).read_bytes() + Path(o.__file__).read_bytes()
                         + str(head_levels).encode()).hexdigest()[:16]
    store = o.CACHE / f"teacher-{key}"
    lid = work / "body_skin_blink.mesh"
    o.write_mesh(lid, skin_surfaces(head_levels, blink)[0])
    meshes = {n: store / f"{n}.mesh" for n in info["parts"]}
    meshes["body_skin"] = lid
    to_y = [0.5 - (z - (Z_TOP + Z_BOTTOM) / 2) / (Z_TOP - Z_BOTTOM)
            for z in EYE_STRIP]
    y0, y1 = max(0.0, to_y[1]), to_y[0]
    cfg = scene_file(work, cam, meshes, {
        "width": width, "height": height, "spp": spp, "deadline": deadline,
        "lashes": 0, "lashes_low": 0, "crop": (0.2, y0, 0.8, y1)})
    stats = o.trace(cfg, work / "out")
    strip, _ = develop(work / "out", width, height, exposure=exposure)
    _, _, new = decode_png_rgba(strip)
    a, b, soft = y0 * height + 2, y1 * height - 2, 0.012 * height
    out, changed = bytearray(base), 0
    for y in range(math.ceil(a), math.floor(b)):
        w = min(1.0, (y - a) / soft, (b - y) / soft)
        for x in range(round(0.22 * width), round(0.78 * width)):
            i = (y * width + x) * 4
            if base[i + 3] == 255 and new[i + 3] == 255:
                for c in range(3):
                    out[i + c] = round(base[i + c] + w * (new[i + c] - base[i + c]))
                changed += 1
    out_png.write_bytes(encode_png_rgba(width, height, bytes(out)))
    return {"strip_px": changed, "trace": stats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="software_factory.human_teacher")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--spp", type=int, default=96)
    ap.add_argument("--deadline", type=float, default=240.0)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--blink-of", help="open-eyed plate to close the lids on")
    x = ap.parse_args(argv)
    if x.blink_of:
        print(json.dumps(render_blink(
            Path(x.blink_of), Path(x.out), spp=x.spp, deadline=x.deadline,
            exposure=x.exposure, head_levels=x.levels), indent=1))
        return 0
    print(json.dumps(render_plate(
        Path(x.out), width=x.width, height=x.height, spp=x.spp,
        deadline=x.deadline, exposure=x.exposure, head_levels=x.levels), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
