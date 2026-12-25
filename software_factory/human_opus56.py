"""Opus 5.6 human build: stop gluing primitives on the face, light the real one.

Rounds 1-3 stacked ellipsoid lips, disc eyes, ribbon hair and slab collars
over the CC0 MakeHuman hm08 mesh, which already has all of that anatomy.
This module starts again from the mesh and spends the budget on light. Python
(standard library only) does anatomy, tailoring, scene, gates and receipts;
``native/rattle_pt`` is our own C path tracer, compiled once with the system C
compiler and cached. There is no fallback renderer: without a compiler
``build_kernel`` raises instead of pretending.

Coordinates: metres, z up, the face looks along -y, +x is the subject's left.
Licence: CC0 asset data only, published equations re-implemented clean-room.
Claim: none. Gurvir's eyes are the final gate.
"""
from __future__ import annotations

import array
import bisect
import hashlib
import itertools
import json
import math
import os
import shutil
import struct
import subprocess
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .human_v9 import ASSETS, TIER1, dna_vertices, load_model, sha256_file

Vec = tuple[float, float, float]

CACHE = Path.home() / ".cache/software-factory/opus56"
NATIVE = Path(__file__).resolve().parent.parent / "native/rattle_pt"
EYE_R = 0.01565                       # hm08 socket fits this sphere
EYE_CENTRE: Vec = (0.0293, -0.1304, 1.6222)
_CTX: dict[str, Any] = {}


# ------------------------------------------------------------ small helpers
def _norm(v: Sequence[float]) -> Vec:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _smooth(a: float, b: float, x: float) -> float:
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------- 1. topology
@dataclass
class Surface:
    """Render-ready triangles. ``attr`` holds four per-vertex shader weights."""
    name: str
    pos: list[Vec]
    nrm: list[Vec]
    uv: list[tuple[float, float]]
    tris: list[tuple[int, int, int]]
    attr: list[tuple[float, float, float, float]] = field(
        default_factory=list)
    asymmetry_mm: float = 0.0
    quads: list[tuple[int, int, int, int]] = field(default_factory=list)


def catmull_clark(verts, quads, uvs, quad_uvs):
    """One Catmull-Clark step on a quad mesh. UVs are face-varying, so a
    seam is just two different uv ids on one edge and never blends.
    Original vertices keep their ids 0..n-1."""
    nv, nu = len(verts), len(uvs)
    face_pts, face_uv = [], []
    acc = [[0.0, 0.0, 0.0, 0] for _ in range(nv)]
    eid: dict[int, int] = {}
    ends: list[tuple[int, int]] = []
    esum: list[list[float]] = []
    uid: dict[int, int] = {}
    edge_uv: list[tuple[float, float]] = []
    qe, qu = [], []
    for q, t in zip(quads, quad_uvs):
        a, b, c, d = (verts[i] for i in q)
        p = ((a[0] + b[0] + c[0] + d[0]) * 0.25,
             (a[1] + b[1] + c[1] + d[1]) * 0.25,
             (a[2] + b[2] + c[2] + d[2]) * 0.25)
        face_pts.append(p)
        for i in q:
            s = acc[i]
            s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; s[3] += 1
        row = []
        for i, j in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
            key = i * nv + j if i < j else j * nv + i
            k = eid.get(key)
            if k is None:
                k = eid[key] = len(ends)
                ends.append((i, j))
                esum.append([p[0], p[1], p[2], 1])
            else:
                s = esum[k]
                s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; s[3] += 1
            row.append(k)
        qe.append(row)
        ta, tb, tc, td = (uvs[i] for i in t)
        face_uv.append(((ta[0] + tb[0] + tc[0] + td[0]) * 0.25,
                        (ta[1] + tb[1] + tc[1] + td[1]) * 0.25))
        row = []
        for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[3]), (t[3], t[0])):
            key = i * nu + j if i < j else j * nu + i
            k = uid.get(key)
            if k is None:
                k = uid[key] = len(edge_uv)
                edge_uv.append(((uvs[i][0] + uvs[j][0]) * 0.5,
                                (uvs[i][1] + uvs[j][1]) * 0.5))
            row.append(k)
        qu.append(row)
    mids = [[0.0, 0.0, 0.0, 0] for _ in range(nv)]
    rim: dict[int, list[float]] = {}
    edge_pts = []
    for (i, j), s in zip(ends, esum):
        a, b = verts[i], verts[j]
        m = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)
        if s[3] == 2:
            edge_pts.append(((2 * m[0] + s[0]) * 0.25,
                             (2 * m[1] + s[1]) * 0.25,
                             (2 * m[2] + s[2]) * 0.25))
        else:
            edge_pts.append(m)
            for k in (i, j):
                r = rim.setdefault(k, [0.0, 0.0, 0.0, 0])
                r[0] += m[0]; r[1] += m[1]; r[2] += m[2]; r[3] += 1
        for k in (i, j):
            r = mids[k]
            r[0] += m[0]; r[1] += m[1]; r[2] += m[2]; r[3] += 1
    out = []
    for i, p in enumerate(verts):
        n = acc[i][3]
        if n == 0:
            out.append(p)
        elif i in rim:
            r = rim[i]
            out.append(tuple(0.5 * p[a] + 0.5 * r[a] / r[3]
                             for a in range(3)))
        else:
            f, r = acc[i], mids[i]
            out.append(tuple((f[a] / n + 2.0 * r[a] / r[3]
                              + (n - 3) * p[a]) / n for a in range(3)))
    ne, nue = len(edge_pts), len(edge_uv)
    new_q, new_u = [], []
    for f, (q, e, t, u) in enumerate(zip(quads, qe, quad_uvs, qu)):
        c = nv + ne + f
        e0, e1, e2, e3 = (nv + k for k in e)
        new_q += [(q[0], e0, c, e3), (e0, q[1], e1, c), (c, e1, q[2], e2),
                  (e3, c, e2, q[3])]
        c = nu + nue + f
        e0, e1, e2, e3 = (nu + k for k in u)
        new_u += [(t[0], e0, c, e3), (e0, t[1], e1, c), (c, e1, t[2], e2),
                  (e3, c, e2, t[3])]
    return (out + edge_pts + face_pts, new_q,
            list(uvs) + edge_uv + face_uv, new_u)


def quad_normals(verts, quads) -> list[Vec]:
    """Area-weighted smooth normals straight from quad diagonals."""
    nx, ny, nz = ([0.0] * len(verts) for _ in range(3))
    for q in quads:
        a, b, c, d = (verts[i] for i in q)
        ux, uy, uz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        vx, vy, vz = d[0] - b[0], d[1] - b[1], d[2] - b[2]
        x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for i in q:
            nx[i] += x; ny[i] += y; nz[i] += z
    out = []
    for x, y, z in zip(nx, ny, nz):
        n = math.sqrt(x * x + y * y + z * z) or 1.0
        out.append((x / n, y / n, z / n))
    return out


def natural_asymmetry(p: Vec) -> Vec:
    """Smooth sub-millimetre drift. No face is mirror symmetric; perfect
    symmetry is one of the quietest CG tells."""
    x, y, z = p
    front = _smooth(-0.05, -0.13, y)
    if z < 1.46 or front <= 0.0:
        return p
    mid = math.exp(-((z - 1.585) / 0.026) ** 2)
    mouth = math.exp(-((z - 1.558) / 0.016) ** 2)
    jaw = math.exp(-((z - 1.515) / 0.022) ** 2)
    brow = math.exp(-((z - 1.645) / 0.014) ** 2)
    side = math.tanh(x / 0.018)
    return (x + front * (0.00055 * mid - 0.00045 * jaw),
            y + front * 0.00030 * brow * side,
            z + front * side * (0.00055 * mouth + 0.00060 * brow))


def base_quads(crop: Callable[[Vec], bool] | None, *, warp: bool = False):
    """CC0 hm08 body quads (posed to the young-male macro target)."""
    model, _ = load_model(TIER1)
    verts = _CTX.get("dna")
    if verts is None:
        verts = _CTX["dna"] = dna_vertices(model)
    remap: dict[int, int] = {}
    umap: dict[int, int] = {}
    pos, uvs, quads, quad_uvs = [], [], [], []
    for group, tokens in model["faces"]:
        if group != "body":
            continue
        ids = [tok.split("/") for tok in tokens]
        vi = [int(t[0]) - 1 for t in ids]
        if crop is not None:
            c = tuple(sum(verts[i][a] for i in vi) * 0.25 for a in range(3))
            if not crop(c):
                continue
        row, urow = [], []
        for t, i in zip(ids, vi):
            if i not in remap:
                remap[i] = len(pos)
                pos.append(natural_asymmetry(verts[i]) if warp else verts[i])
            row.append(remap[i])
            u = int(t[1]) - 1
            if u not in umap:
                umap[u] = len(uvs)
                uvs.append(model["uvs"][u])
            urow.append(umap[u])
        quads.append(tuple(row))
        quad_uvs.append(tuple(urow))
    return pos, quads, uvs, quad_uvs


def _surface(name, pos, quads, uvs, quad_uvs) -> Surface:
    """Split vertices only where a UV seam needs it, keep smooth normals."""
    nrm = quad_normals(pos, quads)
    remap: dict[tuple[int, int], int] = {}
    p2, n2, u2, q2, tris = [], [], [], [], []
    for q, t in zip(quads, quad_uvs):
        row = []
        for i, u in zip(q, t):
            k = remap.get((i, u))
            if k is None:
                k = remap[(i, u)] = len(p2)
                p2.append(pos[i]); n2.append(nrm[i]); u2.append(uvs[u])
            row.append(k)
        a, b, c, d = row
        q2.append((a, b, c, d))
        tris += [(a, b, c), (a, c, d)]
    return Surface(name, p2, n2, u2, tris, quads=q2)


def _head_crop(c: Vec) -> bool:
    return c[2] > 1.395 and abs(c[0]) < 0.150


def head_surface(levels: int = 2) -> Surface:
    pos, quads, uvs, quad_uvs = base_quads(_head_crop, warp=True)
    drift = 0.0
    for p in pos:
        m = natural_asymmetry((-p[0], p[1], p[2]))
        w = natural_asymmetry(p)
        drift = max(drift, math.dist(w, (-m[0], m[1], m[2])))
    for _ in range(levels):
        pos, quads, uvs, quad_uvs = catmull_clark(pos, quads, uvs, quad_uvs)
    out = _surface("body_skin", pos, quads, uvs, quad_uvs)
    out.asymmetry_mm = round(drift * 1000, 3)
    return out


# ------------------------------------------------------------------ 2. eyes
IRIS_MM = 5.9
CORNEA_MM = 8.3


def eye_profile(rr: float) -> float:
    """Height of the eye surface (mm, along the gaze axis) at distance
    ``rr`` mm from that axis: scleral sphere and steeper corneal cap, joined
    by a smooth maximum so the limbus is a soft furrow, not a crease."""
    ball = EYE_R * 1000
    a = math.sqrt(max(0.0, ball * ball - rr * rr))
    seat = math.sqrt(ball * ball - 36.0) - math.sqrt(CORNEA_MM ** 2 - 36.0)
    if rr >= CORNEA_MM - 0.3:
        return a
    b = seat + math.sqrt(CORNEA_MM ** 2 - rr * rr)
    k = 0.10
    m = max(a, b)
    return m + k * math.log(math.exp((a - m) / k) + math.exp((b - m) / k))


def eye_surfaces(side: int, look_at: Vec, *, kappa_deg: float = 1.0,
                 rings: int = 120, segs: int = 192) -> list[Surface]:
    """Outer eye (tear film, cornea, sclera) and recessed iris for one eye.

    ``side`` is +1 for the subject's left. The optical axis is turned out by
    ``kappa_deg`` from the line of sight, as in real eyes; without it a
    subject looking at the lens reads as slightly cross-eyed."""
    c = (EYE_CENTRE[0] * side, EYE_CENTRE[1], EYE_CENTRE[2])
    axis = _norm([look_at[a] - c[a] for a in range(3)])
    k = math.radians(kappa_deg) * side
    axis = _norm((axis[0] * math.cos(k) - axis[1] * math.sin(k),
                  axis[0] * math.sin(k) + axis[1] * math.cos(k), axis[2]))
    right = _norm(_cross(axis, (0.0, 0.0, 1.0)))
    up = _cross(right, axis)
    ball = EYE_R * 1000

    def lathe(name, pts):
        pos, uv, quads = [], [], []
        for rr, z, tag in pts:
            for j in range(segs + 1):
                az = 2 * math.pi * j / segs
                x, y = rr * math.cos(az), rr * math.sin(az)
                pos.append(tuple(c[a] + 0.001 * (right[a] * x + up[a] * y
                                                 + axis[a] * z)
                                 for a in range(3)))
                uv.append((tag, j / segs))
        w = segs + 1
        for i in range(len(pts) - 1):
            for j in range(segs):
                quads.append((i * w + j, (i + 1) * w + j,
                              (i + 1) * w + j + 1, i * w + j + 1))
        nrm = quad_normals(pos, quads)
        for i in range(len(pts)):          # weld the seam and the pole
            a, b = nrm[i * w], nrm[i * w + segs]
            nrm[i * w] = nrm[i * w + segs] = _norm(
                [a[k] + b[k] for k in range(3)])
        tris = [t for q in quads for t in ((q[0], q[1], q[2]),
                                           (q[0], q[2], q[3]))]
        out = Surface(name, pos, nrm, uv, tris, quads=quads)
        inside = sum(_dot(n, axis) < 0 for n in nrm[:w * 4])
        if inside > w * 2:
            out.nrm = [(-n[0], -n[1], -n[2]) for n in nrm]
            out.tris = [(a, d, b) for a, b, d in tris]
        for j in range(w):                 # the pole faces along the gaze
            out.nrm[j] = axis
        out.attr = [(0.0 if side > 0 else 1.0, 0.0, 0.0, 0.0)] * len(pos)
        return out

    tag = "l" if side > 0 else "r"
    outer = []
    for i in range(rings + 1):
        th = (i / rings) ** 1.15 * math.radians(150)
        rr = ball * math.sin(th)
        if th < math.pi / 2:
            outer.append((rr, eye_profile(rr), rr))
        else:
            outer.append((rr, ball * math.cos(th), 2 * ball - rr))
    iris = []
    for i in range(49):
        rr = 7.6 * i / 48
        iris.append((rr, 13.45 + 0.45 * (1 - rr / 7.6)
                     + 0.10 * math.exp(-((rr - 3.1) / 0.5) ** 2), rr))
    return [lathe(f"eye_cornea_{tag}", outer), lathe(f"eye_iris_{tag}", iris)]


# --------------------------------------------------------------- 3. masks
def skin_masks(surface: Surface) -> None:
    """Per-vertex lip / scalp / lid-margin weights used by the shader."""
    out = []
    cx, cy, cz = EYE_CENTRE
    for x, y, z in surface.pos:
        ax = abs(x)
        lip = 0.0
        if ax < 0.030 and 1.540 < z < 1.575 and y < -0.135:
            lip = lip_mask(x, z)
        lid = 0.0
        d = math.dist((ax, y, z), (cx, cy, cz)) - EYE_R
        if d < 0.006:
            lid = 1.0 - _smooth(0.0006, 0.0024, d)
        out.append((lip, scalp_mask((x, y, z)), lid, 0.0))
    surface.attr = out


def lip_mask(x: float, z: float) -> float:
    """Vermilion of the hm08 mouth: cupid's bow above, one arc below."""
    t = min(1.0, abs(x) / 0.0262)
    top = 1.5628 - 0.0058 * t ** 1.8 + 0.0008 * math.exp(
        -((abs(x) - 0.0062) / 0.0036) ** 2) - 0.0008 * math.exp(
        -(x / 0.0030) ** 2)
    low = 1.5455 + 0.0118 * t ** 2.4
    if top <= low:
        return 0.0
    edge = 0.0011
    return (_smooth(-edge, edge, top - z) * _smooth(-edge, edge, z - low)
            * _smooth(0.0275, 0.0245, abs(x)))


def hairline_z(x: float, y: float) -> float:
    """Lowest scalp height at (x, y): forehead line with receding temples,
    sideburn in front of the ear, bare skin around it, then the nape."""
    ax = abs(x)
    front = 1.6945 + 0.0125 * _smooth(0.012, 0.044, ax) - 0.040 * _smooth(
        0.050, 0.068, ax)
    temple = 1.672 - 0.052 * _smooth(-0.098, -0.062, y)
    side = 1.6410 + 0.003 * _smooth(-0.050, -0.020, y)
    nape = 1.6400 - 0.095 * _smooth(-0.016, 0.024, y)
    k = _smooth(-0.112, -0.090, y)
    fwd = front * (1 - k) + temple * k
    k = _smooth(-0.058, -0.050, y)
    mid = fwd * (1 - k) + side * k
    k = _smooth(-0.016, -0.004, y)
    return mid * (1 - k) + nape * k


def scalp_mask(p: Vec) -> float:
    x, y, z = p
    rag = (0.0034 * _value_noise(x * 95 + 5, y * 60 + z * 110, 20)
           + 0.0024 * _value_noise(x * 260, y * 260 + z * 90, 21)
           + 0.0016 * _value_noise(x * 700, z * 700, 22))
    soft = 0.0060 + 0.0035 * _smooth(-0.09, -0.12, y)
    return _smooth(-0.45 * soft, soft, z + rag - hairline_z(x, y))


# ------------------------------------------------------------- 4b. garment
NECK_AXIS = (0.0, -0.024)
BAND_MM, BAND_THICK_MM, RIBS = 17.0, 2.4, 168


def _neck_cut(x: float, y: float) -> float:
    """Height of the cut line: a tilted plane, low in front, high behind."""
    return 1.4680 + 0.32 * (y + 0.020)


def _cloth_side(p: Vec) -> float:
    """Positive where the shirt has cloth: under the tilted cut in front and
    behind, or outside an ellipse around the neck over the shoulders."""
    rho = math.hypot((p[0] - NECK_AXIS[0]) / 0.0800,
                     (p[1] - NECK_AXIS[1]) / 0.1050)
    below = _neck_cut(p[0], p[1]) - p[2]
    beyond = min((rho - 1.0) * 0.06, p[1] + 0.066)   # never under the jaw
    k = 0.004                              # round the corner between the two
    h = max(0.0, k - abs(below - beyond)) / k
    return min(max(below, beyond) + h * h * k * 0.25, 1.516 - p[2])


def _value_noise(x: float, y: float, seed: int) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def h(i, j):
        n = (i * 374761393 + j * 668265263 + seed * 2147483647) & 0xffffffff
        n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
        return ((n ^ (n >> 16)) & 0xffff) / 32767.5 - 1.0
    return ((h(ix, iy) * (1 - fx) + h(ix + 1, iy) * fx) * (1 - fy)
            + (h(ix, iy + 1) * (1 - fx) + h(ix + 1, iy + 1) * fx) * fy)


def _fold(p: Vec) -> float:
    """Outward slack of a relaxed jersey, metres, never negative: soft pulls
    radiating from the neckline, slack over the chest, rumple at the arm."""
    dx, dy = p[0] - NECK_AXIS[0], p[1] - NECK_AXIS[1]
    drop = max(0.0, _neck_cut(p[0], p[1]) - p[2])
    r = math.hypot(dx, drop * 1.2)
    ang = math.atan2(dx, drop + 0.03)
    away = _smooth(0.004, 0.050, _cloth_side(p))   # calm at the seam
    pull = _value_noise(ang * 3.4 + 7, r * 5.0, 3)
    pull = max(0.0, 1.0 - abs(pull) * 2.6) ** 2
    diag = _value_noise((p[0] * 0.9 + p[2]) * 17, (p[2] - p[0] * 0.7) * 6, 9)
    diag = max(0.0, 1.0 - abs(diag) * 2.4) ** 2
    arm = _smooth(0.115, 0.17, abs(p[0]))
    slack = 0.5 + 0.5 * _value_noise(p[0] * 9, p[2] * 7, 5)
    return away * (0.0062 * pull + 0.0070 * diag * (0.45 + arm)
                   + 0.0055 * slack)


def _relaxed_shell(clear: float = 0.0032):
    """Cloth over the body: diffuse the anatomy away, but never closer to
    the skin than ``clear``. Same topology as the body, so the constraint is
    exact at every vertex."""
    pos, quads, uvs, quad_uvs = base_quads(
        lambda c: 1.17 < c[2] < 1.56 and abs(c[0]) < 0.30, warp=False)
    pos, quads, uvs, quad_uvs = catmull_clark(pos, quads, uvs, quad_uvs)
    body, nrm = pos, quad_normals(pos, quads)
    ring: list[set[int]] = [set() for _ in pos]
    count: dict[tuple[int, int], int] = {}
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            ring[a].add(b); ring[b].add(a)
            k = (a, b) if a < b else (b, a)
            count[k] = count.get(k, 0) + 1
    rim = {i for k, c in count.items() if c == 1 for i in k}
    near = [tuple(r) for r in ring]
    p = [tuple(b[a] + n[a] * clear for a in range(3))
         for b, n in zip(body, nrm)]
    for _ in range(70):
        out = []
        for i, q in enumerate(p):
            if i in rim:
                out.append(q)
                continue
            r = near[i]
            m = [sum(p[j][a] for j in r) / len(r) for a in range(3)]
            m = [q[a] + 0.6 * (m[a] - q[a]) for a in range(3)]
            b, n = body[i], nrm[i]
            gap = sum((m[a] - b[a]) * n[a] for a in range(3))
            if gap < clear:
                m = [m[a] + n[a] * (clear - gap) for a in range(3)]
            out.append(tuple(m))
        p = out
    p, quads, uvs, quad_uvs = catmull_clark(p, quads, uvs, quad_uvs)
    n = quad_normals(p, quads)
    p = [tuple(q[a] + m[a] * _fold(q) for a in range(3)) for q, m in zip(p, n)]
    return p, quads


def _clip_below(pos, quads, field_):
    """Triangles where ``field_ > 0`` plus the cut edges, in order."""
    val = [field_(p) for p in pos]
    remap: dict[int, int] = {}
    cut: dict[tuple[int, int], int] = {}
    out, tris, edges = [], [], []

    def keep(i):
        if i not in remap:
            remap[i] = len(out)
            out.append(pos[i])
        return remap[i]

    def mid(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in cut:
            t = val[i] / (val[i] - val[j])
            cut[k] = len(out)
            out.append(tuple(pos[i][a] + t * (pos[j][a] - pos[i][a])
                             for a in range(3)))
        return cut[k]
    for q in quads:
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            inside = [val[i] > 0 for i in t]
            n = sum(inside)
            if n == 0:
                continue
            if n == 3:
                tris.append(tuple(keep(i) for i in t))
                continue
            k = inside.index(n == 1)       # the odd one out
            a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            if n == 1:
                ab, ca = mid(a, b), mid(c, a)
                tris.append((keep(a), ab, ca))
                edges.append((ab, ca))
            else:
                ab, ca = mid(a, b), mid(c, a)
                kb, kc = keep(b), keep(c)
                tris += [(ab, kb, kc), (ab, kc, ca)]
                edges.append((ca, ab))
    return out, tris, edges


def _tri_normals(pos, tris) -> list[Vec]:
    acc = [[0.0, 0.0, 0.0] for _ in pos]
    for a, b, c in tris:
        n = _cross([pos[b][k] - pos[a][k] for k in range(3)],
                   [pos[c][k] - pos[a][k] for k in range(3)])
        for i in (a, b, c):
            v = acc[i]
            v[0] += n[0]; v[1] += n[1]; v[2] += n[2]
    return [_norm(v) for v in acc]


def _polar(p: Vec) -> tuple[float, float, float]:
    x, y = p[0] - NECK_AXIS[0], p[1] - NECK_AXIS[1]
    return math.atan2(y, x), math.hypot(x, y), p[2]


class RimCurve:
    """The raw cut as radius and height over the angle around the neck."""

    def __init__(self, points: Sequence[Vec]):
        rows = sorted(_polar(p) for p in points)
        turn = 2 * math.pi
        self.rows = ([(a - turn, r, z) for a, r, z in rows[-3:]] + rows
                     + [(a + turn, r, z) for a, r, z in rows[:3]])
        self.keys = [r[0] for r in self.rows]

    def __call__(self, th: float) -> tuple[float, float]:
        j = min(max(bisect.bisect_right(self.keys, th), 1),
                len(self.keys) - 1)
        (a0, r0, z0), (a1, r1, z1) = self.rows[j - 1], self.rows[j]
        t = (th - a0) / ((a1 - a0) or 1e-9)
        return r0 + t * (r1 - r0), z0 + t * (z1 - z0)


def neckline(rim: RimCurve, samples: int, harmonics: int = 2) -> list[Vec]:
    """Least-wobble closed curve through the cut: radius and height as short
    Fourier series of the angle around the neck."""
    n = 256
    grid = [(th, *rim(th)) for th in
            (-math.pi + 2 * math.pi * (i + 0.5) / n for i in range(n))]
    coef = []
    for k in range(harmonics + 1):
        w = (1 if k == 0 else 2) / n
        coef.append([w * sum(g[c] * f(k * g[0]) for g in grid)
                     for c in (1, 2) for f in (math.cos, math.sin)])
    loop = []
    for i in range(samples):
        th = 2 * math.pi * i / samples - math.pi
        r = sum(c[0] * math.cos(k * th) + c[1] * math.sin(k * th)
                for k, c in enumerate(coef))
        z = sum(c[2] * math.cos(k * th) + c[3] * math.sin(k * th)
                for k, c in enumerate(coef))
        loop.append((NECK_AXIS[0] + r * math.cos(th),
                     NECK_AXIS[1] + r * math.sin(th), z))
    return loop


class SkinField:
    """Signed distance from any point to the skin, by nearest vertex and its
    tangent plane on a 2 mm mesh. Python-side check, independent of the
    kernel's own closest-point code."""

    def __init__(self, cell: float = 0.012):
        pos, quads, uvs, quad_uvs = base_quads(
            lambda c: 1.17 < c[2] < 1.57 and abs(c[0]) < 0.30, warp=True)
        for _ in range(2):
            pos, quads, uvs, quad_uvs = catmull_clark(pos, quads, uvs,
                                                      quad_uvs)
        self.pos, self.nrm, self.cell = pos, quad_normals(pos, quads), cell
        self.grid: dict[tuple[int, int, int], list[int]] = {}
        for i, p in enumerate(pos):
            self.grid.setdefault(tuple(int(c // cell) for c in p),
                                 []).append(i)

    def nearest(self, p: Vec) -> tuple[float, Vec]:
        k = [int(c // self.cell) for c in p]
        best, at = 1e9, -1
        for d in itertools.product((-1, 0, 1), repeat=3):
            for i in self.grid.get((k[0] + d[0], k[1] + d[1], k[2] + d[2]),
                                   ()):
                q = self.pos[i]
                e = ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2
                     + (q[2] - p[2]) ** 2)
                if e < best:
                    best, at = e, i
        if at < 0:
            return self.cell, (0.0, 0.0, 1.0)
        q, n = self.pos[at], self.nrm[at]
        return sum((p[a] - q[a]) * n[a] for a in range(3)), n

    def distance(self, p: Vec) -> float:
        return self.nearest(p)[0]


def garment_surfaces(skin: "SkinField | None" = None
                     ) -> tuple[Surface, Surface, dict[str, Any]]:
    """Crew-neck jersey: relaxed body-derived shell, cut on one smooth
    neckline, closed by a folded, ribbed band with real thickness. Pass
    ``skin`` to fit the band to another neck than the hm08 one."""
    # only the hm08 fit is kept: the next neck can have the id of this one
    kept = _CTX if skin is None else {}
    if "garment" in kept:
        return kept["garment"]
    shell, quads = _relaxed_shell()
    pos, tris, edges = _clip_below(shell, quads, _cloth_side)
    rim_ids = [i for i in {i for e in edges for i in e}
               if math.hypot(pos[i][0], pos[i][1] - NECK_AXIS[1]) < 0.13]
    rim = RimCurve([pos[i] for i in rim_ids])

    skin = skin or SkinField()
    turns = RIBS * 6
    base = neckline(rim, turns)
    ring = []                              # rounded band section (v, w) in mm
    half = BAND_THICK_MM / 2
    for i in range(24):
        a = 2 * math.pi * i / 24
        c, s = math.cos(a), math.sin(a)
        ring.append((math.copysign(abs(s) ** 0.35, s) * BAND_MM / 2,
                     math.copysign(abs(c) ** 0.55, c) * half))
    bpos, buv, battr = [], [], []
    length = sum(math.dist(base[i - 1], base[i]) for i in range(turns))
    lift = []
    for i in range(turns):                 # lean of the band up the neck
        q = base[i]
        out = _norm((q[0] - NECK_AXIS[0], q[1] - NECK_AXIS[1], 0.0))
        lean = 0.46 + 0.34 * abs(out[1]) ** 1.5   # flat on the shoulders
        w = _norm((-out[0] * (1 - lean), -out[1] * (1 - lean), lean))
        gap = 1.0
        for v in (-0.5, 0.0, 0.5, 1.0, 1.3):
            t = v * BAND_MM * 0.001
            gap = min(gap, skin.distance(tuple(q[a] + w[a] * t
                                               for a in range(3))))
        # pushing sideways only clears a leaning band by the cosine of its lean
        slope = lean / math.hypot(1 - lean, lean)
        lift.append((out, w, max(0.0, half * 0.001 + 0.0017 - gap) / slope))
    span = RIBS // 4
    window = range(-span, span + 1)        # every sample, or it jitters
    push = [max(lift[(i + d) % turns][2] for d in window)
            for i in range(turns)]
    for _ in range(2):
        push = [sum(push[(i + d) % turns] for d in window) / len(window)
                for i in range(turns)]
    base = [tuple(q[a] + lift[i][0][a] * push[i] for a in range(3))
            for i, q in enumerate(base)]
    # weld: carry the raw edge of the shirt onto the solved neckline
    solved = RimCurve(base)
    welded = []
    for p in pos:
        th, r, z = _polar(p)
        r0, z0 = rim(th)
        k = 1.0 - _smooth(0.0, 0.045, math.hypot(r - r0, z - z0))
        if k > 0.0:
            r1, z1 = solved(th)
            r, z = r + k * (r1 - r0), z + k * (z1 - z0)
            p = (NECK_AXIS[0] + r * math.cos(th),
                 NECK_AXIS[1] + r * math.sin(th), z)
            gap, n = skin.nearest(p)
            if gap < 0.0024:               # the pull must not press on skin
                p = tuple(p[a] + n[a] * (0.0024 - gap) for a in range(3))
        welded.append(p)
    pos = welded
    weld_gap = max(min(math.dist(pos[i], q) for q in base) for i in rim_ids)
    nrm = _tri_normals(pos, tris)
    shirt = Surface("garment_top", pos, nrm,
                    [(p[0], p[2] + p[1]) for p in pos], tris)
    shirt.attr = [(0.0, 0.0, 0.0, 0.0)] * len(pos)
    for i in range(turns):
        q, (out, w, _) = base[i], lift[i]
        tang = _norm([base[(i + 1) % turns][a] - base[i - 1][a]
                      for a in range(3)])
        o = _norm(_cross(tang, w))
        if _dot(o, out) < 0:
            o = (-o[0], -o[1], -o[2])
        rib = 0.5 + 0.5 * math.cos(2 * math.pi * i * RIBS / turns)
        for v, d in ring:
            t = 0.001 * (v + BAND_MM * 0.36)
            e = 0.001 * (d * (0.80 + 0.32 * rib) + 0.7)
            bpos.append(tuple(q[a] + w[a] * t + o[a] * e for a in range(3)))
            buv.append((length * i / turns, t))
            battr.append((1.0, 0.0, 0.0, 0.0))
    k = len(ring)
    bquads = [(i * k + j, ((i + 1) % turns) * k + j,
               ((i + 1) % turns) * k + (j + 1) % k, i * k + (j + 1) % k)
              for i in range(turns) for j in range(k)]
    bn = quad_normals(bpos, bquads)
    probe = max(range(k), key=lambda j: ring[j][1])
    if _dot(bn[probe], lift[0][0]) < 0:
        bquads = [(a, d, c, b) for a, b, c, d in bquads]
        bn = quad_normals(bpos, bquads)
    collar = Surface("garment_collar", bpos, bn, buv,
                     [t for q in bquads for t in ((q[0], q[1], q[2]),
                                                  (q[0], q[2], q[3]))],
                     quads=bquads)
    collar.attr = battr
    seen = [p for p in pos if p[2] > 1.30 and abs(p[0]) < 0.21]
    gaps = [skin.distance(p) for p in seen + bpos[::5]]
    info = {"neckline": base, "poke_through": sum(g <= 0 for g in gaps),
            "min_clearance_mm": round(min(gaps) * 1000, 3),
            "checked_points": len(gaps), "ribs": RIBS,
            "weld_gap_mm": round(weld_gap * 1000, 3),
            "neckline_length_mm": round(length * 1000, 1)}
    kept["garment"] = (shirt, collar, info)
    return kept["garment"]


# -------------------------------------------------------------- 4. lighting
@dataclass(frozen=True)
class Softbox:
    """Rectangular studio light. ``irradiance`` is what a surface facing it
    receives at the head; radiance follows from size and distance."""
    name: str
    centre: Vec
    size: tuple[float, float]
    colour: Vec
    irradiance: float
    target: Vec = (0.0, -0.05, 1.60)


STUDIO = (
    Softbox("key", (-0.88, -0.98, 2.04), (0.37, 0.46), (1.0, 0.945, 0.88),
            3.75),
    Softbox("fill", (1.05, -0.90, 1.66), (1.05, 1.05), (0.86, 0.92, 1.0),
            0.62),
    Softbox("rim", (0.62, 0.78, 2.18), (0.45, 0.62), (1.0, 0.96, 0.92),
            1.10),
    Softbox("kick", (-0.72, 0.68, 1.96), (0.45, 0.55), (0.88, 0.93, 1.0),
            0.45),
)
AMBIENT: Vec = (0.115, 0.122, 0.140)


# ---------------------------------------------------------------- 5. camera
_MIX = ((0.88, 0.09, 0.03), (0.05, 0.90, 0.05), (0.03, 0.10, 0.87))
_GAMMA, _KNEE = 1.22, 0.60


def _encode(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def view_transform(rgb: Sequence[float]) -> Vec:
    """Scene linear to display sRGB in 0..1. Channels share a little light,
    like film layers, then go through one saturating receptor response
    ``c^n / (c^n + s^n)``: soft toe, no hard clip, highlights lose colour.
    The kernel's ``film`` must return the same numbers (tested)."""
    r, g, b = (c if c > 0.0 else 0.0 for c in rgb)
    knee = _KNEE ** _GAMMA
    out = []
    for m in _MIX:
        e = (m[0] * r + m[1] * g + m[2] * b) ** _GAMMA
        out.append(_encode(e / (e + knee)))
    return tuple(out)  # type: ignore[return-value]


@dataclass(frozen=True)
class Camera:
    """``tan`` is the half-height of the frame at unit distance."""
    pos: Vec
    target: Vec
    tan: float
    aperture: float = 0.0
    focus: Vec = (0.0, -0.150, 1.622)
    gaze: Vec | None = None                # None looks into the lens


def _round3_camera() -> Camera:
    """Identical framing to round 3 (85 mm on 36x45 mm, 0.46 m tall)."""
    tan = 18.0 * 900 / 720 / 85.0
    return Camera((0.0, -0.03 - 0.23 / tan, 1.565), (0.0, -0.03, 1.550), tan,
                  aperture=0.0035)


CAMERAS = {
    "front": _round3_camera(),
    # longer lens from 1.3 m, on the shadow side of the key
    "three_quarter": Camera((0.62, -1.17, 1.610), (0.012, -0.035, 1.572),
                            0.172, 0.0055, (0.022, -0.146, 1.622),
                            gaze=(0.24, -1.30, 1.600)),
    "profile": Camera((1.27, -0.10, 1.600), (0.0, -0.055, 1.575), 0.178,
                      0.0050, (0.020, -0.130, 1.620),
                      gaze=(0.0, -1.30, 1.600))}


# ---------------------------------------------------------------- 6. kernel
CFLAGS = ("-O3", "-march=native", "-ffast-math", "-fopenmp")


def kernel_sources() -> list[Path]:
    return sorted(p for p in NATIVE.iterdir() if p.suffix in (".c", ".h"))


def build_kernel() -> Path:
    """Compile our C path tracer once per source hash. No binary ships."""
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("rattle_pt needs a C compiler (gcc, cc or clang)")
    h = hashlib.sha256(" ".join((cc, *CFLAGS)).encode())
    for p in kernel_sources():
        h.update(p.name.encode() + p.read_bytes())
    exe = CACHE / f"rattle_pt-{h.hexdigest()[:16]}"
    if not exe.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_suffix(f".{os.getpid()}")
        done = subprocess.run(
            [cc, *CFLAGS, str(NATIVE / "rattle_pt.c"), "-o", str(tmp), "-lm"],
            capture_output=True, text=True, timeout=300)
        if done.returncode:
            raise RuntimeError("rattle_pt does not compile:\n"
                               + done.stderr[-3000:])
        os.replace(tmp, exe)
    return exe


def write_mesh(path: Path, s: Surface) -> None:
    flat = itertools.chain.from_iterable
    attr = s.attr or [(0.0, 0.0, 0.0, 0.0)] * len(s.pos)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<2i", len(s.pos), len(s.tris)))
        for rows in (s.pos, s.nrm, s.uv, attr):
            array.array("f", flat(rows)).tofile(fh)
        array.array("i", flat(s.tris)).tofile(fh)


def write_texture(src: Path, out: Path) -> str:
    """Inflate a PNG; the kernel undoes the scanline filters."""
    data = src.read_bytes()
    w, h, depth, kind = struct.unpack(">IIBB", data[16:26])
    if depth != 8 or kind not in (0, 2, 6) or data[28]:
        raise ValueError(f"unsupported PNG layout in {src.name}")
    if not out.exists():
        pos, idat = 8, []
        while pos < len(data):
            n = struct.unpack(">I", data[pos:pos + 4])[0]
            if data[pos + 4:pos + 8] == b"IDAT":
                idat.append(data[pos + 8:pos + 8 + n])
            pos += 12 + n
        tmp = out.with_suffix(f".{os.getpid()}")
        tmp.write_bytes(zlib.decompress(b"".join(idat)))
        os.replace(tmp, out)
    return f"{w} {h} {({0: 1, 2: 3, 6: 4})[kind]} {out}"


def png_rgb(width: int, height: int, rgb: bytes) -> bytes:
    row = width * 3
    raw = b"".join(b"\0" + rgb[y * row:(y + 1) * row] for y in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0,
                                         0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# mesh set and material ids, see native/rattle_pt/scene.h
_SETS = {"body_skin": (0, 0), "eye_cornea": (1, 1), "eye_iris": (1, 2),
         "garment": (2, 3), "tear": (4, 4), "teeth": (3, 5), "tongue": (3, 6)}


def _slot(name: str) -> tuple[int, int]:
    return next(v for k, v in _SETS.items() if name.startswith(k))


def _geometry_key(levels: int) -> str:
    """Changes whenever the code or the CC0 data behind the meshes does."""
    h = hashlib.sha256(f"levels={levels}".encode())
    code = Path(__file__).read_text()
    a = code.index("# ------------------------------------------------------"
                   "------- 1. topology")
    b = code.index("# ------------------------------------------------------"
                   "-------- 4. lighting")
    h.update(code[a:b].encode())
    for rel in ("base.obj", "caucasian-male-young.target.gz"):
        h.update(ASSETS[rel].encode())
    return h.hexdigest()[:16]


def solid_files(levels: int = 3) -> list[tuple[str, Path]]:
    """Head, shirt and collar as kernel meshes, built once and cached."""
    key = _geometry_key(levels)
    names = ("body_skin", "garment_top", "garment_collar")
    paths = [CACHE / f"{n}-{key}.mesh" for n in names]
    if not all(p.exists() for p in paths):
        CACHE.mkdir(parents=True, exist_ok=True)
        head = head_surface(levels)
        skin_masks(head)
        shirt, collar, info = garment_surfaces()
        for path, s in zip(paths, (head, shirt, collar)):
            tmp = path.with_suffix(f".{os.getpid()}")
            write_mesh(tmp, s)
            os.replace(tmp, path)
        (CACHE / f"garment-{key}.json").write_text(json.dumps(
            {k: v for k, v in info.items() if k != "neckline"}))
    return list(zip(names, paths))


def write_scene(work: Path, camera: Camera, *, levels: int = 3,
                look_at: Vec | None = None,
                lights: Sequence[Softbox] = STUDIO,
                options: dict[str, Any] | None = None) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    lines = ["mesh %d %d %s" % (*_slot(name), path)
             for name, path in solid_files(levels)]
    for side in (1, -1):
        for s in eye_surfaces(side, look_at or camera.gaze or camera.pos):
            path = work / f"{s.name}.mesh"
            write_mesh(path, s)
            lines.append("mesh %d %d %s" % (*_slot(s.name), path))
    for key, rel in (("tex_albedo", "assets_cc0/skin_male_diffuse2.png"),
                     ("tex_normal", "assets_cc0/skin_pore_normal.png"),
                     ("tex_rough", "assets_cc0/skin_roughness_v2.png")):
        lines.append(f"{key} " + write_texture(
            TIER1 / rel, CACHE / (Path(rel).stem + ".raw")))
    for b in lights:
        lines.append("light " + " ".join(f"{v:.6g}" for v in (
            *b.centre, *b.target, *b.size, *b.colour, b.irradiance)))
    vals: dict[str, Any] = {
        "cam_pos": camera.pos, "cam_target": camera.target,
        "cam_tan": camera.tan, "cam_aperture": camera.aperture,
        "cam_focus": camera.focus, "ambient": AMBIENT, "iris_mm": IRIS_MM,
        "gamma": _GAMMA, "knee": _KNEE, **(options or {})}
    for k, v in vals.items():
        lines.append(f"{k} " + (" ".join(f"{x:.6g}" for x in v)
                                if isinstance(v, (tuple, list)) else str(v)))
    cfg = work / "scene.cfg"
    cfg.write_text("\n".join(lines) + "\n")
    return cfg


def trace(cfg: Path, prefix: Path) -> dict[str, Any]:
    run = subprocess.run([str(build_kernel()), str(cfg), str(prefix)],
                         capture_output=True, text=True, timeout=900)
    if run.returncode:
        raise RuntimeError(f"rattle_pt failed ({run.returncode}): "
                           + run.stderr[-2000:])
    return json.loads(run.stdout.strip().splitlines()[-1])


# --------------------------------------------------------- 7. looks and budgets
GROOM: dict[str, Any] = {
    "hairs": 50000, "guides": 700, "hair_radius_um": 55, "hair_lock": 0.84,
    "hair_melanin": 1.5, "hair_bm": 0.19, "hair_top_mm": 50,
    "hair_volume_mm": 14, "hair_side_mm": 7.5, "denoise_hair": 0.45,
    "brows": 620, "lashes": 132, "lashes_low": 62, "stubble": 6000,
    "vellus": 6000, "fuzz": 8000, "exposure": 1.45}

# ``budget_s`` is wall time inside the kernel (load, groom, trace, denoise).
# The tracer stops starting new passes once ``deadline`` has gone by.
QUALITY: dict[str, dict[str, Any]] = {
    "preview": {"width": 360, "height": 450, "spp": 12, "spp_base": 6,
                "deadline": 7.0, "budget_s": 10.0},
    "final": {"width": 720, "height": 900, "spp": 56, "spp_base": 16,
              "deadline": 100.0, "budget_s": 120.0},
}


def render(view: str, quality: str, out: Path, *, name: str | None = None,
           options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Render one view, write the PNG and its scene config, return a receipt.
    The receipt says whether the stated budget was met; it never hides it."""
    camera = CAMERAS[view]
    q = dict(QUALITY[quality])
    budget = q.pop("budget_s")
    out.mkdir(parents=True, exist_ok=True)
    name = name or f"opus56-{view}-{quality}"
    work = CACHE / f"work-{os.getpid()}"
    t0 = time.perf_counter()
    opts = {**GROOM, **q, **(options or {})}
    cfg = write_scene(work, camera, options=opts)
    prep = time.perf_counter() - t0
    build_kernel()
    cpu0 = os.times()
    stats = trace(cfg, work / name)
    cpu1 = os.times()
    w, h = stats["width"], stats["height"]
    png = png_rgb(w, h, (work / f"{name}.rgb").read_bytes())
    path = out / f"{name}.png"
    path.write_bytes(png)
    (out / f"{name}.scene.cfg").write_text(cfg.read_text())
    shutil.rmtree(work, ignore_errors=True)
    return {
        "png": str(path), "sha256": hashlib.sha256(png).hexdigest(),
        "view": view, "quality": quality,
        "camera": {"pos": camera.pos, "target": camera.target,
                   "tan": camera.tan, "aperture_m": camera.aperture,
                   "focus": camera.focus},
        "budget_s": budget, "kernel_wall_s": stats["total_s"],
        "budget_met": stats["total_s"] <= budget,
        "all_requested_samples_done": stats["rounds_spp"] >= opts["spp"],
        "kernel_cpu_s": round(cpu1.children_user - cpu0.children_user, 1),
        "python_prep_s": round(prep, 2), "stats": stats}


# --------------------------------------------------------------- 8. pixel gates
def project(cam: Camera, p: Vec, width: int, height: int
            ) -> tuple[float, float]:
    f = _norm([cam.target[a] - cam.pos[a] for a in range(3)])
    r = _norm(_cross(f, (0.0, 0.0, 1.0)))
    u = _cross(r, f)
    d = [p[a] - cam.pos[a] for a in range(3)]
    k = _dot(d, f) * cam.tan
    return ((_dot(d, r) / k * height / width + 1) * width / 2,
            (1 - _dot(d, u) / k) * height / 2)


CELL = 60                                  # cells between the pupils


def _face_grid(rgba: bytes, w: int, h: int, eyes) -> dict[str, Any]:
    """The face resampled to a common scale: 60 cells between the pupils,
    area averaged in linear light, so every picture is judged alike."""
    (ax, ay), (bx, by) = eyes
    mx, my, d = (ax + bx) / 2, (ay + by) / 2, math.hypot(bx - ax, by - ay)
    lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
           for c in (i / 255 for i in range(256))]
    s = d / CELL
    x0, y0, nx, ny = -96, -126, 192, 260
    rows = []
    for j in range(ny):
        v0, v1 = my + (y0 + j) * s, my + (y0 + j + 1) * s
        ys = range(max(0, int(v0)), min(h, max(int(v0) + 1, round(v1))))
        row = []
        for i in range(nx):
            u0, u1 = mx + (x0 + i) * s, mx + (x0 + i + 1) * s
            xs = range(max(0, int(u0)), min(w, max(int(u0) + 1, round(u1))))
            r = g = b = 0.0
            n = 0
            for y in ys:
                for x in xs:
                    k = (y * w + x) * 4
                    r += lin[rgba[k]]; g += lin[rgba[k + 1]]
                    b += lin[rgba[k + 2]]; n += 1
            n = n or 1
            row.append((r / n, g / n, b / n))
        rows.append(row)
    return {"rgb": rows, "x0": x0, "y0": y0, "pixels_per_cell": s}


def _lum(c: Sequence[float]) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


GATE_LIMITS: dict[str, tuple[float, float]] = {
    # name: (lowest, highest) allowed; between the reference and round 3
    "graphic_eye_black": (0.0, 0.08),     # ref 0.038, round 3 0.154
    "eye_contrast": (2.0, 20.0),          # ref 11.6, round 3 70.1
    "painted_lip_red": (-1.0, 0.13),      # ref 0.091, round 3 0.160
    "light_from_one_side": (0.60, 9.0),   # ref 1.108, round 3 0.380
    "forehead_specks": (0.0, 0.05),       # ref 0.028, round 3 0.089
    "hair_strand_contrast": (0.15, 1.0),  # ref 0.312, round 3 0.077
    "clipped_skin": (0.0, 0.002)}         # ref 0, round 3 0


def pixel_gates(path: Path, eyes) -> dict[str, Any]:
    """Look at the finished picture. Every number is a ratio inside the same
    picture, so exposure and size do not decide the result.

    Limits sit between the Cycles reference that Gurvir called decent and
    round 3, which he did not. Passing means "none of these known cartoon
    tells", not "human-like"."""
    from .materials import decode_png_rgba
    w, h, rgba = decode_png_rgba(path.read_bytes())
    grid = _face_grid(rgba, w, h, eyes)
    rows, x0, y0 = grid["rgb"], grid["x0"], grid["y0"]
    lum = [[_lum(c) for c in row] for row in rows]
    ny, nx = len(lum), len(lum[0])

    def cells(cx, cy, rx, ry):
        for y in range(int((cy - ry) * CELL), int((cy + ry) * CELL) + 1):
            for x in range(int((cx - rx) * CELL), int((cx + rx) * CELL) + 1):
                if 0 <= y - y0 < ny and 0 <= x - x0 < nx:
                    yield y - y0, x - x0

    def med(cx, cy, rx, ry, f=_lum):
        v = sorted(f(rows[j][i]) for j, i in cells(cx, cy, rx, ry))
        return v[len(v) // 2]

    def steps(cx, cy, rx, ry, limit):      # share of abrupt neighbour steps
        n = hit = 0
        for j, i in cells(cx, cy, rx, ry):
            for k, m in ((j + 1, i), (j, i + 1)):
                if k < ny and m < nx:
                    a, b = lum[j][i], lum[k][m]
                    n += 1
                    hit += abs(a - b) > limit * (a + b) * 0.5
        return hit / n

    def red(c):
        return (c[0] - (c[1] + c[2]) / 2) / (sum(c) + 1e-6)
    cheek = (med(-0.72, 0.62, 0.16, 0.12) + med(0.72, 0.62, 0.16, 0.12)) / 2
    box = [lum[j][i] for s in (-0.5, 0.5) for j, i in cells(s, 0, 0.24, 0.10)]
    contrast = []
    for side in (-0.5, 0.5):
        v = sorted(lum[j][i] for j, i in cells(side, 0.0, 0.10, 0.09))
        contrast.append((v[-1] + 1e-4) / (v[len(v) // 4] + 1e-4))
    mirror = [abs(math.log((lum[j][i] + 1e-3) / (lum[j][-2 * x0 - i] + 1e-3)))
              for j, i in cells(-0.45, 0.45, 0.40, 0.90)
              if 0 <= -2 * x0 - i < nx]
    clip = n = 0
    (ax, ay), (bx, by) = eyes
    d = math.hypot(bx - ax, by - ay)
    for y in range(int(ay - 0.9 * d), int(ay + 1.8 * d)):
        for x in range(int(ax - 0.45 * d), int(bx + 0.45 * d)):
            k = (y * w + x) * 4
            n += 1
            clip += max(rgba[k], rgba[k + 1], rgba[k + 2]) >= 254
    seen = {
        "graphic_eye_black": sum(v < 0.05 * cheek for v in box) / len(box),
        "eye_contrast": max(contrast),
        "painted_lip_red": (med(0.0, 1.27, 0.20, 0.05, red)
                            - med(0.0, 1.72, 0.20, 0.08, red)),
        "light_from_one_side": sum(mirror) / len(mirror),
        "forehead_specks": steps(0.0, -0.62, 0.60, 0.18, 0.12),
        "hair_strand_contrast": steps(0.0, -1.05, 0.80, 0.35, 0.30),
        "clipped_skin": clip / n}
    gates = {k: lo <= seen[k] <= hi for k, (lo, hi) in GATE_LIMITS.items()}
    return {"values": {k: round(v, 5) for k, v in seen.items()},
            "limits": GATE_LIMITS, "gates": gates,
            "failed": [k for k, ok in gates.items() if not ok]}


def front_eyes(width: int, height: int):
    """Pupil positions for any picture made with the round 3 camera."""
    return [project(CAMERAS["front"], (x, -0.1464, EYE_CENTRE[2]), width,
                    height) for x in (-EYE_CENTRE[0], EYE_CENTRE[0])]


REFERENCE_EYES = ((240.0, 327.0), (357.0, 327.0))      # 640x800 reference


# ------------------------------------------------------------------- 9. HQI
def read_strands(path: Path) -> list[tuple[float, ...]]:
    data = path.read_bytes()
    n = struct.unpack("<i", data[:4])[0]
    f = array.array("f")
    f.frombytes(data[4:4 + 44 * n])
    return [tuple(f[i * 11:i * 11 + 11]) for i in range(n)]


def hqi_build(strands: Sequence[tuple[float, ...]]):
    """What was rendered, as the parts the repo's HQI scorer reads.

    Same scorer, same call and same ``render_stats`` keys as round 3. Nothing
    is named after something it is not: there is no tongue, teeth, rig or
    morph target in this build, so those points are lost. The head is scored
    at subdivision 2 and scalp hairs as one root-to-tip ribbon each, to stay
    under the scorer's 600k triangle limit for its watertight test."""
    from types import SimpleNamespace

    from .materials import PBRMaterial
    from .mesh import Mesh, MeshPart

    def part(name, category, material, pos, tris, nrm=(), uv=()):
        return MeshPart(name=name, category=category, material=material,
                        mesh=Mesh(vertices=list(pos), triangles=list(tris),
                                  kind=name),
                        normals=list(nrm), uvs=list(uv))
    head = head_surface(2)
    shirt, collar, info = garment_surfaces()
    parts = [part("body_skin", "body", "skin", head.pos, head.tris, head.nrm,
                  head.uv)]
    for side, tag in ((1, "l"), (-1, "r")):
        outer, iris = eye_surfaces(side, CAMERAS["front"].pos)
        for name, keep in (("eye_cornea", lambda t: outer.uv[t[0]][0]
                            <= IRIS_MM),
                           ("eye_sclera", lambda t: outer.uv[t[0]][0]
                            > IRIS_MM)):
            tris = [t for t in outer.tris if keep(t)]
            ids = sorted({i for t in tris for i in t})
            at = {i: k for k, i in enumerate(ids)}
            parts.append(part(f"{name}_{tag}", "eyes", name,
                              [outer.pos[i] for i in ids],
                              [tuple(at[i] for i in t) for t in tris],
                              [outer.nrm[i] for i in ids],
                              [outer.uv[i] for i in ids]))
        parts.append(part(f"eye_iris_{tag}", "eyes", "eye_iris", iris.pos,
                          iris.tris, iris.nrm, iris.uv))
    kinds = {0: ("hair_strands_scalp", "hair"), 1: ("eyebrow_strands", "brow"),
             2: ("eyelash_strands", "brow"), 4: ("stubble_strands", "stubble")}
    runs: dict[int, list[list[tuple[float, ...]]]] = {k: [] for k in kinds}
    last = None
    for g in strands:
        k = int(g[0])
        if k not in kinds:
            continue
        if last is None or last[1] != g[1] or last[0] != g[0]:
            runs[k].append([])
        runs[k][-1].append(g)
        last = g
    for k, (name, mat) in kinds.items():
        pos, tris = [], []
        for run in runs[k]:
            segs = run if k else [(*run[0][:5], *run[-1][5:8], *run[0][8:])]
            for g in segs:
                a, b, r = g[2:5], g[5:8], g[8] * g[10]
                i = len(pos)
                pos += [(a[0] - r, a[1], a[2]), (a[0] + r, a[1], a[2]),
                        (b[0] - r, b[1], b[2]), (b[0] + r, b[1], b[2])]
                tris += [(i, i + 1, i + 3), (i, i + 3, i + 2)]
        if tris:
            parts.append(part(name, "hair", mat, pos, tris))
    cloth = [part("garment_top", "garment", "garment_top", shirt.pos,
                  shirt.tris, shirt.nrm, shirt.uv),
             part("garment_collar", "garment", "garment_top", collar.pos,
                  collar.tris, collar.nrm, collar.uv)]
    parts += cloth
    mats = {m.name: m for m in (
        PBRMaterial(name="skin", roughness=0.52, subsurface_weight=1.0),
        PBRMaterial(name="eye_cornea", roughness=0.02, alpha_mode="BLEND"),
        PBRMaterial(name="eye_sclera", roughness=0.05),
        PBRMaterial(name="eye_iris", roughness=0.6),
        PBRMaterial(name="hair", roughness=0.23, anisotropy=1.0),
        PBRMaterial(name="brow", roughness=0.25, anisotropy=1.0),
        PBRMaterial(name="stubble", roughness=0.23, anisotropy=1.0),
        PBRMaterial(name="garment_top", roughness=1.0))}
    tex = {"skin_albedo": "skin_male_diffuse2.png",
           "skin_normal": "skin_pore_normal.png",
           "skin_roughness": "skin_roughness_v2.png"}
    sha = hashlib.sha256()
    for p in head.pos:
        sha.update(struct.pack("<3f", *p))
    seen = info["checked_points"]
    return SimpleNamespace(
        parts=parts, garment_parts=cloth, body_parts=parts[:1],
        materials=mats, skeleton=None, dna=None, metadata={},
        textures={k: (TIER1 / "assets_cc0" / v).read_bytes()
                  for k, v in tex.items()},
        body_geometry_sha256=sha.hexdigest(), character_id="opus56",
        cloth_clipping_report={
            "protruding_pct": 100.0 * info["poke_through"] / seen})


def side_by_side(panels: Sequence[Path], out: Path, *, width: int = 480,
                 height: int = 600) -> str:
    """Area-averaged panels in one PNG, no retouching."""
    from .materials import decode_png_rgba
    cols = []
    for p in panels:
        w, h, d = decode_png_rgba(p.read_bytes())
        xs = [(x * w // width, max(x * w // width + 1, (x + 1) * w // width))
              for x in range(width)]
        rows = []
        for y in range(height):
            y0, y1 = y * h // height, max(y * h // height + 1,
                                          (y + 1) * h // height)
            row = bytearray()
            for a, b in xs:
                n = (b - a) * (y1 - y0)
                for c in range(3):
                    t = 0
                    for j in range(y0, y1):
                        for i in range(a, b):
                            t += d[(j * w + i) * 4 + c]
                    row.append(t // n)
            rows.append(bytes(row))
        cols.append(rows)
    raw = b"".join(b"".join(c[y] for c in cols) for y in range(height))
    png = png_rgb(width * len(panels), height, raw)
    out.write_bytes(png)
    return hashlib.sha256(png).hexdigest()


# --------------------------------------------------------------- 10. receipts
NOT_BUILT = {
    "articulation": "no rig, skin weights or morph targets in this build",
    "oral_interior": "mouth is closed; teeth, gums and tongue are not made",
    "realtime_view": "no three.js / WebGPU viewer in this build"}


def measured_hqi(work: Path, samples_per_pixel: float) -> dict[str, Any]:
    """Score this build with the repo's own HQI proxy, unchanged."""
    from .human_hqi import score_human_build
    work.mkdir(parents=True, exist_ok=True)
    dump = work / "strands.bin"
    cfg = write_scene(work, CAMERAS["front"], options={
        **GROOM, "vellus": 0, "width": 720, "height": 900, "spp": 1,
        "spp_base": 1, "denoise": 0, "crop": (0.0, 0.0, 0.05, 0.05),
        "dump_strands": dump})
    trace(cfg, work / "count")
    build = hqi_build(read_strands(dump))
    got = score_human_build(build, render_stats={
        "samples_per_pixel": samples_per_pixel, "render_width": 720})
    return {"hqi": got["hqi"], "verdict": got["verdict"], "raw": got["raw"],
            "weakest": [got["min_dimension"], got["min_score"]],
            "dimensions": {k: round(v["score"], 2)
                           for k, v in got["dimensions"].items()},
            "parts": got["evidence"]["part_count"],
            "scored_triangles": got["evidence"]["total_triangles"]}


def source_hashes() -> dict[str, str]:
    files = [Path(__file__), *kernel_sources()]
    return {p.name: sha256_file(p) for p in files}


def check_assets() -> dict[str, bool]:
    """CC0 inputs with a pinned hash in ``human_v9.ASSETS``."""
    used = ("base.obj", "caucasian-male-young.target.gz",
            "assets_cc0/skin_pore_normal.png")
    return {rel: sha256_file(TIER1 / rel) == ASSETS[rel] for rel in used}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Render the Opus 5.6 human")
    ap.add_argument("--view", choices=sorted(CAMERAS), default="front")
    ap.add_argument("--quality", choices=sorted(QUALITY), default="preview")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    receipt = render(args.view, args.quality, args.out)
    print(json.dumps(receipt, indent=1))
    return 0 if receipt["budget_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
