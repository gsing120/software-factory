"""Creative human build: a scanned-face shape space, a photographed room, and
a nested groom, on top of the Opus 5.6 path tracer.

Gurvir judged the Opus 5.6 human "getting there, not quite". Tuning constants
on the MakeHuman head could not fix its worst tell: the face is generic. This
module swaps the sources instead of the numbers:

* face      USC-ICT FaceKit (MIT): principal components of light stage scans.
            One fixed blend of 50 components is a person who does not exist.
* skin      the CC0 MakeHuman skin, carried over through one canonical head.
* light     a CC0 Poly Haven room photograph lights the skin, reflects in the
            eyes and blurs behind the head, so all three agree.
* hair      ``groom2.h``: guide field > locks > strand groups > frizz.

Python here is standard library only. Licences and hashes: ``provenance``.
Claim: none. Gurvir's eyes are the final gate.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from . import human_opus56 as o56
from .human_opus56 import Camera, Softbox, Vec, _smooth
from .human_v9 import TIER1, sha256_file

GOAL = Path.home() / "workspace/goals/photoreal-human-like-3d-in-rattle"
EXTERNAL = Path(os.environ.get(
    "RATTLE_HUMAN_EXTERNAL", GOAL / "hidden_files/opus56-creative/external"))
ICT = EXTERNAL / "ict-facekit"
HDRI = EXTERNAL / "polyhaven"
CACHE = o56.CACHE / "creative"

# Weights of the first 50 scan components, in standard deviations: a random
# draw, not a fit to anybody.
IDENTITY: tuple[float, ...] = (
    -0.711, -1.831, 0.543, 0.670, -0.279, 0.331, 1.539, 0.955, 0.637,
    0.619, -0.777, 0.868, -1.484, -0.299, -0.394, -1.556, -0.099, 1.479,
    -0.306, -1.087, -0.082, 0.769, 0.174, -0.002, -1.268, 0.451, 0.437,
    1.207, 1.340, 0.620, -1.478, -1.292, -0.988, 0.265, -0.709, 1.179,
    0.219, 0.328, 0.675, 0.306, -1.270, 2.207, 1.317, 1.371, -0.673,
    -1.663, -1.356, -0.948, 0.794, 0.810)
# A resting face is never blank: a trace of asymmetric muscle tone.
EXPRESSION: dict[str, float] = {
    "mouthSmile_L": 0.10, "mouthSmile_R": 0.05, "eyeSquint_L": 0.08,
    "eyeSquint_R": 0.04, "browDown_L": 0.15, "browDown_R": 0.11,  # round4: browDown hooded the eyes, killed catchlight
    "mouthPress_R": 0.08, "eyeWide_L": 0.14, "eyeWide_R": 0.11}  # round5: was 0.22/0.18, blew eye_contrast

# FaceKit vertex -> the same place on the hm08 head (metres). The warp built
# on these pairs takes any FaceKit point to "canonical" space, where skin
# paint, beard, brow and hair zones are defined once for every identity.
LANDMARKS: tuple[tuple[int, Vec], ...] = (
    (966, (0, -0.1478, 1.5105)), (5518, (0, -0.157, 1.541)),
    (5533, (0, -0.1555, 1.5512)), (0, (0, -0.1625, 1.5602)),
    (1147, (0, -0.1628, 1.5712)), (4857, (0, -0.1759, 1.5835)),
    (978, (0, -0.1534, 1.6215)), (4527, (0, -0.1582, 1.6104)),
    (4942, (0, -0.1665, 1.6)), (6213, (0.0246, -0.146, 1.5492)),
    (5708, (-0.0246, -0.146, 1.5492)), (6200, (0.016, -0.1569, 1.5571)),
    (5695, (-0.016, -0.1569, 1.5571)), (6346, (0.0169, -0.152, 1.5447)),
    (5841, (-0.0169, -0.152, 1.5447)), (3360, (0.0108, -0.1556, 1.5716)),
    (1140, (-0.0108, -0.1556, 1.5716)), (3721, (0.044, -0.131, 1.618)),
    (1507, (-0.044, -0.131, 1.618)), (3742, (0.0165, -0.141, 1.6175)),
    (1528, (-0.0165, -0.141, 1.6175)), (3751, (0.0255, -0.147, 1.6235)),
    (1537, (-0.0255, -0.147, 1.6235)), (3756, (0.035, -0.145, 1.6232)),
    (1542, (-0.035, -0.145, 1.6232)), (3725, (0.035, -0.144, 1.6158)),
    (1511, (-0.035, -0.144, 1.6158)), (3732, (0.0255, -0.146, 1.6152)),
    (1518, (-0.0255, -0.146, 1.6152)), (3615, (0.0121, -0.1565, 1.6365)),
    (1401, (-0.0121, -0.1565, 1.6365)), (4240, (0.023, -0.1557, 1.6393)),
    (2044, (-0.023, -0.1557, 1.6393)), (4114, (0.0384, -0.1508, 1.6407)),
    (1914, (-0.0384, -0.1508, 1.6407)), (2734, (0.0498, -0.1418, 1.6387)),
    (493, (-0.0498, -0.1418, 1.6387)), (2509, (0.0569, -0.1319, 1.6333)),
    (268, (-0.0569, -0.1319, 1.6333)), (3924, (0.0532, -0.0984, 1.5421)),
    (1719, (-0.0532, -0.0984, 1.5421)), (3927, (0.04, -0.1167, 1.5247)),
    (1722, (-0.04, -0.1167, 1.5247)), (4390, (0.0274, -0.1323, 1.5183)),
    (2199, (-0.0274, -0.1323, 1.5183)), (3443, (0.0664, -0.0847, 1.624)),
    (1225, (-0.0664, -0.0847, 1.624)), (4088, (0.0671, -0.0846, 1.6006)),
    (1888, (-0.0671, -0.0846, 1.6006)), (3272, (0.0642, -0.0895, 1.5812)),
    (1052, (-0.0642, -0.0895, 1.5812)), (6844, (0.0803, -0.0494, 1.6266)),
    (7571, (-0.0803, -0.0494, 1.6266)), (7122, (0.0724, -0.0568, 1.5757)),
    (7849, (-0.0724, -0.0568, 1.5757)), (6836, (0.0852, -0.0356, 1.6056)),
    (7563, (-0.0852, -0.0356, 1.6056)), (7148, (0.0711, -0.0609, 1.599)),
    (7875, (-0.0711, -0.0609, 1.599)), (10527, (0, -0.0562, 1.7293)),
    (10270, (0, 0.0439, 1.6404)), (976, (0, -0.151, 1.6731)),
    (8254, (0, -0.1386, 1.6981)), (9531, (0, 0.0192, 1.5604)),
    (9982, (0.0664, -0.0213, 1.6804)), (9969, (-0.0664, -0.0213, 1.6804)),
    (8642, (0.0628, -0.0851, 1.6652)), (8371, (-0.0628, -0.0851, 1.6652)),
    (10278, (0.0322, 0.0345, 1.6419)), (10273, (-0.0322, 0.0345, 1.6419)),
    (9115, (0.0579, -0.0404, 1.4986)), (8792, (-0.0579, -0.0404, 1.4986)),)
LIP_RING = (6213, 6200, 4275, 0, 2081, 5695, 5708, 5841, 5957, 5518, 6461,
            6346)                          # outer vermilion border, in order
SKIN_VERTS, SKIN_FACES = 14062, 14034      # face, head, mouth and eye sockets
EYE_VERTS = {1: (21451, 22221), -1: (23021, 23791)}      # sclera left, right
TEAR = {1: ((24591, 24795), (24692, 24855)),
        -1: ((24795, 24999), (24855, 25018))}


# ------------------------------------------------------------ 1. the person
def read_obj(path: Path, *, faces: bool = False):
    """Vertices, and optionally uvs and faces as ((vertex, uv), ...) rows."""
    pos, uvs, polys = [], [], []
    with open(path) as fh:
        for line in fh:
            tag = line[:2]
            if tag == "v ":
                pos.append(tuple(map(float, line.split()[1:4])))
            elif faces and tag == "vt":
                uvs.append(tuple(map(float, line.split()[1:3])))
            elif faces and tag == "f ":
                polys.append(tuple(tuple(int(k) - 1 for k in t.split("/")[:2])
                                   for t in line.split()[1:]))
    return (pos, uvs, polys) if faces else pos


def blend(weights: Sequence[float] | None = None,
          expression: dict[str, float] | None = None):
    """Neutral head plus weighted scan components and expression shapes."""
    weights = IDENTITY if weights is None else weights
    expression = EXPRESSION if expression is None else expression
    neutral, uvs, polys = read_obj(ICT / "generic_neutral_mesh.obj",
                                   faces=True)
    base = array.array("d", (c for p in neutral for c in p))
    out = array.array("d", base)
    shapes = [(f"identity{i:03d}", w) for i, w in enumerate(weights)]
    for name, w in shapes + sorted(expression.items()):
        if w:
            other = read_obj(ICT / f"{name}.obj")
            flat = (c for p in other for c in p)
            for i, (a, b) in enumerate(zip(flat, base)):
                if a != b:
                    out[i] += w * (a - b)
    person = [tuple(out[i:i + 3]) for i in range(0, len(out), 3)]
    return neutral, person, uvs, polys


def solve(matrix: list[list[float]], rhs: list[list[float]]
          ) -> list[list[float]]:
    """Gauss-Jordan with partial pivoting; small dense systems only."""
    n = len(matrix)
    rows = [list(a) + list(b) for a, b in zip(matrix, rhs)]
    for i in range(n):
        k = max(range(i, n), key=lambda j: abs(rows[j][i]))
        rows[i], rows[k] = rows[k], rows[i]
        piv = rows[i][i]
        if abs(piv) < 1e-14:
            raise ValueError("singular system")
        rows[i] = [v / piv for v in rows[i]]
        for j in range(n):
            f = rows[j][i]
            if j != i and f:
                rows[j] = [a - f * b for a, b in zip(rows[j], rows[i])]
    return [r[n:] for r in rows]


def fit_sphere(points: Sequence[Vec]) -> tuple[Vec, float]:
    """Least-squares sphere through a cloud of surface points."""
    m = [[0.0] * 4 for _ in range(4)]
    b = [[0.0] for _ in range(4)]
    for p in points:
        row = (2 * p[0], 2 * p[1], 2 * p[2], 1.0)
        r = p[0] ** 2 + p[1] ** 2 + p[2] ** 2
        for i in range(4):
            b[i][0] += row[i] * r
            for j in range(4):
                m[i][j] += row[i] * row[j]
    x, y, z, d = (r[0] for r in solve(m, b))
    return (x, y, z), math.sqrt(d + x * x + y * y + z * z)


def eyeball(points: Sequence[Vec]) -> tuple[Vec, float]:
    """Centre and radius of the ball behind the cornea (FaceKit cm)."""
    mean = sum(p[2] for p in points) / len(points)
    return fit_sphere([p for p in points if p[2] < mean + 0.3])


class Warp:
    """Thin-plate map (biharmonic + affine) through the landmark pairs."""

    def __init__(self, src: Sequence[Vec], dst: Sequence[Vec],
                 slack: float = 2e-3):
        n = len(src)
        rows = []
        for i, p in enumerate(src):
            rows.append([math.dist(p, q) - (slack if i == j else 0.0)
                         for j, q in enumerate(src)] + [1.0, *p])
        for k in range(4):
            rows.append([(1.0 if k == 0 else p[k - 1]) for p in src]
                        + [0.0] * 4)
        w = solve(rows, [list(d) for d in dst] + [[0.0] * 3] * 4)
        self.src, self.w, self.affine = list(src), w[:n], w[n:]

    def __call__(self, p: Vec) -> Vec:
        c, ax, ay, az = self.affine
        out = [c[k] + p[0] * ax[k] + p[1] * ay[k] + p[2] * az[k]
               for k in range(3)]
        for q, w in zip(self.src, self.w):
            r = math.dist(p, q)
            out[0] += r * w[0]; out[1] += r * w[1]; out[2] += r * w[2]
        return tuple(out)  # type: ignore[return-value]


def to_world(p: Vec, eye_cm: Vec) -> Vec:
    """FaceKit cm, y up, facing +z -> metres, z up, facing -y, with the eyes
    at the height and depth the hm08 build used, so cameras stay valid."""
    _, ey, ez = o56.EYE_CENTRE
    return (p[0] * 0.01, ey - (p[2] - eye_cm[2]) * 0.01,
            ez + (p[1] - eye_cm[1]) * 0.01)


def slim_neck(p: Vec, by: float = 0.098) -> Vec:
    """The drawn components widen the neck until it swallows the jaw line;
    taper it from the jaw down. Round 4: the old 58 mm ramp at by=0.13
    pinched a visible jaw-to-neck line; spread it over 90 mm, gentler."""
    w = by * (1.0 - _smooth(1.462, 1.552, p[2]))
    w *= _smooth(-0.125, -0.055, p[1])           # never the chin
    return (p[0] * (1.0 - w), p[1], p[2])


# -------------------------------------------------- 2. zones on the reference
_SIDE = ((-0.125, 1.690), (-0.108, 1.684), (-0.090, 1.664), (-0.080, 1.655),
         (-0.0745, 1.608), (-0.0630, 1.604), (-0.0585, 1.6315),
         (-0.036, 1.6320), (-0.024, 1.588), (0.000, 1.550), (0.030, 1.544))


def hairline(x: float, y: float, asym: float = 0.0) -> float:
    """Lowest hair height on the reference head: rounded front, small temple
    recession, sideburn, tight around the ear, tapered nape."""
    ax = abs(x)
    front = (1.6895 + 0.0050 * _smooth(0.010, 0.034, ax)
             - 0.0210 * _smooth(0.038, 0.060, ax))  # round4: M-recession
    # Round7 Neon Low: symmetric abs(x) centre sits 5mm below ax=34mm = V-point.
    # Opt-in asym lifts one side of centre, breaks the mirror peak.
    front += asym * (0.0022 * math.exp(-((x - 0.012) / 0.020) ** 2)
                     - 0.0012 * math.exp(-((x + 0.016) / 0.018) ** 2))
    if y <= _SIDE[0][0]:
        return front
    side = _SIDE[-1][1]
    for (y0, z0), (y1, z1) in zip(_SIDE, _SIDE[1:]):
        if y < y1:
            side = z0 + (z1 - z0) * _smooth(y0, y1, y)
            break
    k = _smooth(-0.125, -0.104, y)
    return front * (1 - k) + side * k


def scalp_weight(c: Vec, asym: float = 0.0) -> float:
    x, y, z = c
    n = o56._value_noise
    rag = (0.0040 * n(x * 90 + 5, y * 60 + z * 110, 20)
           + 0.0028 * n(x * 250, y * 250 + z * 90, 21)
           + 0.0018 * n(x * 720, z * 720, 22))
    soft = 0.0145                   # round4: hair thins over 14.5 mm, no arc (22 mm never saturated)
    line = hairline(x, y, asym)                # true distance: the edge of a
    slope = (hairline(x, y + 0.001, asym) - line) / 0.001  # sideburn upright
    return _smooth(-0.5 * soft, soft,
                   (z - line) / math.hypot(1.0, slope) + 0.7 * rag)


def closed_curve(ring: Sequence[tuple[float, float]], steps: int = 6
                 ) -> list[tuple[float, float]]:
    """Catmull-Rom through a closed ring of 2-D points."""
    out = []
    n = len(ring)
    for i in range(n):
        a, b, c, d = (ring[(i + k) % n] for k in (-1, 0, 1, 2))
        for s in range(steps):
            t = s / steps
            out.append(tuple(0.5 * (2 * b[k] + (c[k] - a[k]) * t
                                    + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k])
                                    * t * t + (3 * b[k] - a[k] - 3 * c[k]
                                               + d[k]) * t ** 3)
                             for k in range(2)))
    return out


def inside_by(curve: Sequence[tuple[float, float]], x: float, z: float
              ) -> float:
    """Signed distance to a closed polygon, positive inside."""
    best, odd = 1e9, False
    px, pz = curve[-1]
    for qx, qz in curve:
        ex, ez = qx - px, qz - pz
        t = ((x - px) * ex + (z - pz) * ez) / (ex * ex + ez * ez + 1e-18)
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
        best = min(best, math.hypot(x - px - t * ex, z - pz - t * ez))
        if (pz > z) != (qz > z) and x < px + (z - pz) / (qz - pz) * ex:
            odd = not odd
        px, pz = qx, qz
    return best if odd else -best


# ------------------------------------------------------------ 3. the meshes
class PersonField(o56.SkinField):
    """The same signed-distance query, over this person's neck."""

    def __init__(self, pos, nrm, cell: float = 0.012):
        self.pos, self.nrm, self.cell, self.grid = [], [], cell, {}
        for p, n in zip(pos, nrm):
            if 1.36 < p[2] < 1.57:
                self.grid.setdefault(tuple(int(c // cell) for c in p),
                                     []).append(len(self.pos))
                self.pos.append(p)
                self.nrm.append(n)


def _quads(polys, verts: range, uv_scale):
    """Re-index one part of the FaceKit face list to local ids."""
    vmap: dict[int, int] = {}
    umap: dict[int, int] = {}
    quads, quad_uvs = [], []
    for f in polys:
        quads.append(tuple(vmap.setdefault(v, len(vmap)) for v, _ in f))
        quad_uvs.append(tuple(umap.setdefault(u, len(umap)) for _, u in f))
    return list(vmap), list(umap), quads, quad_uvs


def person_key(levels: int, weights, expression,
               ear_sculpt_mm: float = 0.0, hairline_asym: float = 0.0) -> str:
    tag = (levels, tuple(weights), sorted(expression.items()))
    if ear_sculpt_mm or hairline_asym:
        tag = (*tag, round(ear_sculpt_mm, 3), round(hairline_asym, 3))
    h = hashlib.sha256(repr(tag).encode())
    code = Path(__file__).read_text()
    a = code.index("# FaceKit vertex ->")
    b = code.index("# ---- " "4. light")   # in two parts, or it finds itself
    h.update(code[a:b].encode())
    h.update(o56._geometry_key(levels).encode())
    h.update(sha256_file(ICT / "generic_neutral_mesh.obj").encode())
    h.update((o56.NATIVE / "bake.h").read_bytes())
    return h.hexdigest()[:16]


def build_person(levels: int = 2, weights: Sequence[float] | None = None,
                 expression: dict[str, float] | None = None,
                 ear_sculpt_mm: float = 0.0,
                 hairline_asym: float = 0.0) -> dict[str, Any]:
    """All solid parts of one person as kernel files, built once per recipe."""
    weights = IDENTITY if weights is None else weights
    expression = EXPRESSION if expression is None else expression
    key = person_key(levels, weights, expression, ear_sculpt_mm, hairline_asym)
    home = CACHE / f"person-{key}"
    note = home / "person.json"
    if note.exists():
        return json.loads(note.read_text())
    tmp = CACHE / f"person-{key}.{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    neutral, person, uvs, polys = blend(weights, expression)
    ref_eye, _ = eyeball(neutral[slice(*EYE_VERTS[1])])
    ref = [to_world(p, ref_eye) for p in neutral[:SKIN_VERTS]]
    warp = Warp([ref[i] for i, _ in LANDMARKS], [t for _, t in LANDMARKS])
    balls = {s: eyeball(person[slice(*EYE_VERTS[s])]) for s in (1, -1)}
    mid = tuple((balls[1][0][a] + balls[-1][0][a]) / 2 for a in range(3))
    ids, uv_ids, quads, quad_uvs = _quads(polys[:SKIN_FACES], range(0), None)
    pos = [to_world(person[i], mid) for i in ids]
    pos = [slim_neck(p) for p in pos]
    canon = [warp(ref[i]) for i in ids]
    tiles = [(uvs[i][0] * 0.5, uvs[i][1]) for i in uv_ids]
    q1, u1, t1 = quads, quad_uvs, tiles
    q2, u2, t2 = quads, quad_uvs, tiles
    for _ in range(levels):
        pos, q1, t1, u1 = o56.catmull_clark(pos, q1, t1, u1)
        canon, q2, t2, u2 = o56.catmull_clark(canon, q2, t2, u2)
    if ear_sculpt_mm > 0.0:
        pos = sculpt_ear_interior(pos, canon, ear_sculpt_mm)
    nrm = o56.quad_normals(pos, q1)
    shirt, collar, info = o56.garment_surfaces(PersonField(pos, nrm))
    keep = [i for i, q in enumerate(q1)            # skin under the shirt
            if min(o56._cloth_side(pos[k]) for k in q) < 0.014]
    q1, u1 = [q1[i] for i in keep], [u1[i] for i in keep]
    skin = o56._surface("body_skin", pos, q1, t1, u1)
    seen: dict[tuple[int, int], int] = {}          # canonical twin per vertex
    twin: list[Vec] = []
    for q, t in zip(q1, u1):
        for k in zip(q, t):
            if k not in seen:
                seen[k] = len(twin)
                twin.append(canon[k[0]])
    lips = closed_curve([(p[0], p[2]) for p in (warp(ref[i])
                                                for i in LIP_RING)])
    eyes = {s: (to_world(c, mid), r * 0.01) for s, (c, r) in balls.items()}
    attr = []
    for p, c in zip(skin.pos, twin):
        lip = lid = 0.0
        if abs(c[0]) < 0.034 and 1.530 < c[2] < 1.572 and c[1] < -0.128:
            lip = _smooth(-0.0008, 0.0010, inside_by(lips, c[0], c[2]))
        e, r = eyes[1 if p[0] > 0 else -1]
        d = math.dist(p, e) - r
        if d < 0.004:
            lid = 1.0 - _smooth(0.0004, 0.0019, d)
        attr.append((lip, scalp_weight(c, hairline_asym), lid, 0.0))
    skin.attr = attr
    o56.write_mesh(tmp / "body_skin.mesh", skin)
    o56.write_mesh(tmp / "garment_top.mesh", shirt)
    o56.write_mesh(tmp / "garment_collar.mesh", collar)
    with open(tmp / "canon.bin", "wb") as fh:
        array.array("f", (v for p in twin for v in p)).tofile(fh)
    for s, (vr, fr) in TEAR.items():
        vi, ui, tq, tu = _quads(polys[slice(*fr)], range(*vr), None)
        tp = [to_world(person[i], mid) for i in vi]
        tp, tq, tt, tu = o56.catmull_clark(tp, tq, [uvs[i] for i in ui], tu)
        o56.write_mesh(tmp / f"tear_{'l' if s > 0 else 'r'}.mesh",
                       o56._surface("tear", tp, tq, tt, tu))
    drift = max(math.dist(warp(ref[i]), t) for i, t in LANDMARKS)
    facts = {"key": key, "home": str(home), "eyes": {
        "l": [*eyes[1][0], eyes[1][1]], "r": [*eyes[-1][0], eyes[-1][1]]},
        "skin_vertices": len(skin.pos), "skin_triangles": len(skin.tris),
        "landmark_error_mm": round(drift * 1000, 3),
        "garment": {k: v for k, v in info.items() if k != "neckline"}}
    facts["atlas"] = bake_skin(tmp, home)
    (tmp / "person.json").write_text(json.dumps(facts, indent=1))
    shutil.rmtree(home, ignore_errors=True)
    os.replace(tmp, home)
    return facts


def sculpt_ear_interior(pos: list[Vec], canon: Sequence[Vec],
                        depth_mm: float = 3.6) -> list[Vec]:
    """Round 7 (Neon): carve concha/meatus/fossae, lift helix/antihelix/
    tragus on the subdivided skin mesh, x-displacement in canonical ear
    space. Opt-in; depth 0 returns pos unchanged (talking clip)."""
    if depth_mm <= 0.0:
        return pos
    scale = depth_mm * 0.001
    out: list[Vec] = []
    for p, c in zip(pos, canon):
        ax = abs(c[0])
        if ax < 0.064 or not (-0.075 < c[1] < -0.018 and 1.555 < c[2] < 1.645):
            out.append(p)
            continue
        side = 1.0 if c[0] > 0 else -1.0
        asym = 1.0 if side > 0 else 0.90
        u = (c[1] + 0.047) / 0.0135
        v = (c[2] - 1.603) / 0.0275
        r = math.hypot(u, v)
        th = math.atan2(v, u)
        fork = _smooth(-0.2, 0.5, v)
        h = (0.45 * math.exp(-((r - 0.88) / 0.11) ** 2)
             - 0.52 * math.exp(-((r - 0.64) / 0.11) ** 2)
             + 0.42 * math.exp(-((r - 0.42) / 0.12) ** 2)
             - 1.00 * math.exp(-((r / 0.30) ** 2)))
        h += (0.28 * math.exp(-((r - 0.55) / 0.10) ** 2)
              * _smooth(-1.2, -0.2, th) * _smooth(2.6, 1.6, th))
        h += (fork * (0.24 * math.exp(-((u + 0.28 - 0.35 * v) / 0.14) ** 2)
                      + 0.24 * math.exp(-((u - 0.30 + 0.10 * v) / 0.14) ** 2))
              * _smooth(0.1, 0.45, v) * _smooth(1.05, 0.75, v))
        h -= fork * 0.45 * math.exp(-((u / 0.23) ** 2) - (((v - 0.62) / 0.20) ** 2))
        h += 0.50 * math.exp(-(((c[1] + 0.064) / 0.0055) ** 2)
                             - (((c[2] - 1.600) / 0.0085) ** 2))
        h += 0.34 * math.exp(-(((c[1] + 0.036) / 0.0065) ** 2)
                             - (((c[2] - 1.586) / 0.0075) ** 2))
        h -= 1.38 * math.exp(-(((c[1] + 0.055) / 0.0048) ** 2)
                             - (((c[2] - 1.599) / 0.0058) ** 2))
        env = _smooth(0.064, 0.072, ax) * _smooth(1.555, 1.572, c[2]) * _smooth(1.645, 1.630, c[2])
        out.append((p[0] + side * scale * asym * h * env, p[1], p[2]))
    return out


ATLAS = (3072, 1536)


def bake_skin(work: Path, home: Path) -> dict[str, Any]:
    """Carry the CC0 skin paint from hm08 to the FaceKit atlas."""
    source = dict(o56.solid_files())["body_skin"]
    paint = o56.write_texture(TIER1 / "assets_cc0/skin_male_diffuse2.png",
                              o56.CACHE / "skin_male_diffuse2.raw")
    cfg = work / "bake.cfg"
    cfg.write_text(f"from {source}\nonto {work / 'body_skin.mesh'}\n"
                   f"canon {work / 'canon.bin'}\ntex_albedo {paint}\n"
                   f"size {ATLAS[0]} {ATLAS[1]}\n")
    run = subprocess.run([str(o56.build_kernel()), "--bake", str(cfg),
                          str(work / "albedo.raw")], capture_output=True,
                         text=True, timeout=300)
    if run.returncode:
        raise RuntimeError("skin transfer failed: " + run.stderr[-800:])
    return json.loads(run.stdout)


# ---- 4. light --------------------------------------------------------------
# Photographed rooms: file, degrees to turn it, light it puts on the face.
ROOMS: dict[str, dict[str, Any]] = {
    "loft": {"env": "photo_studio_loft_hall_2k.hdr", "env_rot": 97,
             "env_irradiance": 1.02, "env_cap": 9.5},  # round5: cap 14 blew eye gate; 1.15 pushed skin blue out
    "studio": {"env": "studio_small_08_2k.hdr", "env_rot": 275,
               "env_irradiance": 1.35},
    "brown": {"env": "brown_photostudio_02_2k.hdr", "env_rot": 188,
              "env_irradiance": 1.35}}
# One large soft source, high on the camera's left, models the face, throws
# the jaw shadow and sits in the eyes; the room gives fill, rim and backdrop.
OCTA = Softbox("octa", (-0.65, -1.16, 2.13), (0.36, 0.42),
               (1.0, 0.90, 0.79), 3.05)   # round5: wider emitter, lower peak; catchlight by area
# The subject turns, not the photographer: the same wall stays behind.
ROOM_TURN = {"three_quarter": 28, "profile": 85}
# Print grade for the portraits. The studio pair keeps the baseline's own.
GRADE = {"gamma": 1.42, "backdrop_px": 9}
PORTRAIT_APERTURE = 0.0065                 # metres; the room goes soft

# spots on the reference head: x y z, radius mm, darkness 0..1, relief um
MOLES = ((-0.0430, -0.1360, 1.5735, 0.85, 0.62, 90),
         (0.0475, -0.1190, 1.5465, 0.70, 0.55, 40),
         (0.0262, -0.1500, 1.6010, 0.45, 0.50, 0),
         (-0.0125, -0.1600, 1.5905, 0.42, 0.40, 0),
         (-0.0470, -0.1310, 1.6600, 0.60, 0.45, 0),
         (0.0300, -0.1060, 1.4890, 1.10, 0.55, 120),
         (-0.0350, -0.1020, 1.4990, 0.60, 0.40, 0),
         (0.0395, -0.1380, 1.5860, 0.38, 0.38, 0),
         (-0.0305, -0.1470, 1.5890, 0.36, 0.35, 0),
         (0.0110, -0.1530, 1.6640, 0.40, 0.35, 0))

LOOK: dict[str, Any] = {
    # hair: nested locks; light is averaged along each strand, never across
    "groom": 2, "hairs": 105000, "guides": 1100, "hair_radius_um": 38,
    "hair_melanin": 1.45, "hair_bm": 0.18, "hair_bn": 0.26,  # round5 consensus medians
    "hair_cap": 0.18,
    # round5: dormant groom2.h levers Gemini found at 0; locks/edge/fringe
    "lock_sheen": 0.62, "fringe_sweep": 0.42, "edge_rag": 0.33,
    "edge_gap": 0.12, "side_fade": 0.45, "wisps": 3500,  # 0.23 ate the fade
    # round6: these two sat inside round 5's comment; pale scalp shone through
    "scalp_rgb": (0.20, 0.14, 0.11), "scalp_soft": 0.80,
    "temple_fade": 1,   # i9: barber fade - density/length/thickness/pigment taper, fringe in clumps
    "crop_top_mm": 40, "crop_side_mm": 7, "crop_volume_mm": 15,
    "crop_lock": 0.60, "crop_group": 0.90, "crop_frizz_mm": 0.14,
    "crop_mess": 0.95, "comb_px": 2, "despeckle": 1.55, "edge_hairs": 10500,
    "brows": 760, "brow_thick": 1.12, "brow_melanin": 1.35, "brow_tail": 0.98,
    "lashes": 150, "lashes_low": 74,
    # skin: deeper pores and mid-scale relief, a real beard shadow
    "pore_um": 105, "meso_um": 30, "skin_spec": 1.0, "skin_rough": 0.48,
    "crease_up_mm": 0.5, "skin_blood": 1.25, "skin_grain": 0.10,
    "skin_depaint": 0.5, "skin_micro": 0.07, "ear_um": 300,
    "stubble": 8000, "vellus": 12000, "fuzz": 8000,
    # picture: skin texture never meets the denoiser
    "exposure": 1.52, "demodulate": 1, "spec_n": 3, "denoise": 0.75,
    "denoise_hair": 0.04, "hue_px": 2.6, "backdrop_px": 2.5, "sharpen": 0.4}

QUALITY: dict[str, dict[str, Any]] = {
    "preview": {"width": 360, "height": 450, "spp": 24, "spp_base": 12,
                "deadline": 22.0, "budget_s": 30.0},
    "proof": {"width": 720, "height": 900, "spp": 40, "spp_base": 16,
              "deadline": 75.0, "budget_s": 95.0},
    # "match" spends what the baseline final spent, for like-for-like pairs
    "match": {"width": 720, "height": 900, "spp": 220, "spp_base": 16,
              "deadline": 98.0, "budget_s": 120.0},
    "final": {"width": 720, "height": 900, "spp": 260, "spp_base": 32,
              "deadline": 205.0, "budget_s": 240.0},
    # four times the pixels: 0.18 mm each at the face, so that a pore has one
    "skin": {"width": 1440, "height": 1800, "spp": 120, "spp_base": 12,
             "deadline": 420.0, "budget_s": 480.0}}
# The baseline views, plus a headshot from where a portrait lens would stand:
# further back and tighter, a few degrees off the nose.
CAMERAS = {**o56.CAMERAS, "portrait": Camera(
    (0.11, -1.49, 1.610), (0.004, -0.10, 1.583), 0.122, PORTRAIT_APERTURE,
    (0.0, -0.146, 1.622), gaze=(0.11, -1.49, 1.588))}


def write_scene(work: Path, camera: Camera, person: dict[str, Any], *,
                lights: Sequence[Softbox] = o56.STUDIO,
                options: dict[str, Any] | None = None) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    home = Path(person["home"])
    slots = (("body_skin", 0, 0), ("garment_top", 2, 3),
             ("garment_collar", 2, 3), ("tear_l", 4, 4), ("tear_r", 4, 4))
    lines = [f"mesh {s} {m} {home / name}.mesh" for name, s, m in slots]
    lines += [f"canon {home / 'canon.bin'}",
              f"tex_albedo {ATLAS[0]} {ATLAS[1]} 3 {home / 'albedo.raw'}"]
    look = camera.gaze or camera.pos
    for side, tag in ((1, "l"), (-1, "r")):
        x, y, z, r = person["eyes"][tag]
        k = r / o56.EYE_R
        old = (o56.EYE_CENTRE[0] * side, *o56.EYE_CENTRE[1:])
        aim = tuple(old[a] + look[a] - (x, y, z)[a] for a in range(3))
        for s in o56.eye_surfaces(side, aim):
            s.pos = [tuple((x, y, z)[a] + (p[a] - old[a]) * k
                           for a in range(3)) for p in s.pos]
            path = work / f"{s.name}.mesh"
            o56.write_mesh(path, s)
            lines.append("mesh %d %d %s" % (*o56._slot(s.name), path))
        lines.append(f"eye {x:.6f} {y:.6f} {z:.6f} {r:.6f}")
    for b in lights:
        lines.append("light " + " ".join(f"{v:.6g}" for v in (
            *b.centre, *b.target, *b.size, *b.colour, b.irradiance)))
    lines += ["mole " + " ".join(f"{v:g}" for v in m) for m in MOLES]
    vals: dict[str, Any] = {
        "cam_pos": camera.pos, "cam_target": camera.target,
        "cam_tan": camera.tan, "cam_aperture": camera.aperture,
        "cam_focus": camera.focus, "ambient": o56.AMBIENT,
        "iris_mm": o56.IRIS_MM, "gamma": o56._GAMMA, "knee": o56._KNEE,
        **LOOK, **(options or {})}
    if vals.get("env"):
        vals["env"] = str(HDRI / vals["env"])
    for k, v in vals.items():                  # a list of rows repeats its key
        for row in (v if isinstance(v, list) else [v]):
            lines.append(f"{k} " + (" ".join(f"{x:.6g}" for x in row)
                                    if isinstance(row, tuple) else str(row)))
    cfg = work / "scene.cfg"
    cfg.write_text("\n".join(lines) + "\n")
    return cfg


def render(view: str, quality: str, out: Path, *, name: str,
           person: dict[str, Any] | None = None,
           camera: Camera | None = None,
           lights: Sequence[Softbox] = o56.STUDIO,
           options: dict[str, Any] | None = None,
           room: str | None = None,
           key: Softbox | None = None) -> dict[str, Any]:
    """Render one view and return a receipt. Without a room this is the
    baseline camera and studio light, so pictures compare like for like.
    ``key`` replaces the room's softbox for this one picture."""
    person = person or build_person()
    camera = camera or CAMERAS[view]
    if room:
        lit = {**GRADE, **ROOMS[room]}
        lit["env_rot"] = (lit["env_rot"] + ROOM_TURN.get(view, 0)) % 360
        lights, options = (key or OCTA,), {**lit, **(options or {})}
        camera = replace(camera, aperture=PORTRAIT_APERTURE)
    q = dict(QUALITY[quality])
    budget = q.pop("budget_s")
    out.mkdir(parents=True, exist_ok=True)
    work = CACHE / f"work-{os.getpid()}-{name}"
    t0 = time.perf_counter()
    opts = {**q, **(options or {})}
    cfg = write_scene(work, camera, person, lights=lights, options=opts)
    prep = time.perf_counter() - t0
    stats = o56.trace(cfg, work / name)
    w, h = stats["width"], stats["height"]
    png = o56.png_rgb(w, h, (work / f"{name}.rgb").read_bytes())
    path = out / f"{name}.png"
    path.write_bytes(png)
    (out / f"{name}.scene.cfg").write_text(cfg.read_text())
    shutil.rmtree(work, ignore_errors=True)
    receipt = {
        "png": str(path), "sha256": hashlib.sha256(png).hexdigest(),
        "view": view, "quality": quality, "person": person["key"],
        "camera": {"pos": camera.pos, "target": camera.target,
                   "tan": camera.tan, "aperture_m": camera.aperture,
                   "focus": camera.focus},
        "lights": [b.name for b in lights], "room": room,
        "options": {k: str(v) for k, v in (options or {}).items()},
        "budget_s": budget, "kernel_wall_s": stats["total_s"],
        "budget_met": stats["total_s"] <= budget,
        "python_prep_s": round(prep, 2), "stats": stats}
    (out / f"{name}.json").write_text(json.dumps(receipt, indent=1))
    return receipt


# ---- 5. checks -------------------------------------------------------------
def person_eyes(person: dict[str, Any], width: int, height: int,
                camera: Camera | None = None):
    """Pupils of this person in the picture, subject's right first."""
    cam = camera or CAMERAS["front"]
    out = []
    for tag in ("r", "l"):
        x, y, z, r = person["eyes"][tag]
        out.append(o56.project(cam, (x, y - r, z), width, height))
    return out


def blind_sheet(panels: dict[str, Path], out: Path, *, seed: int
                ) -> dict[str, Any]:
    """Unlabelled panels in shuffled order; the key goes to its own file so
    whoever judges can look first and check afterwards."""
    names = sorted(panels)
    random.Random(seed).shuffle(names)
    sha = o56.side_by_side([panels[n] for n in names], out)
    key = {"left_to_right": names, "sha256": sha, "sources": {
        n: {"path": str(panels[n]), "sha256": sha256_file(panels[n])}
        for n in names}}
    out.with_suffix(".key.json").write_text(json.dumps(key, indent=1))
    return key


def provenance() -> dict[str, Any]:
    """Every outside file this build reads, with licence and hash."""
    used = ["generic_neutral_mesh.obj", "LICENSE"]
    used += [f"identity{i:03d}.obj" for i, w in enumerate(IDENTITY) if w]
    used += [f"{n}.obj" for n, w in sorted(EXPRESSION.items()) if w]
    raw = "https://raw.githubusercontent.com/ICT-VGL/ICT-FaceKit/master/"
    rows = [{"file": n, "source": raw + ("" if n == "LICENSE" else
                                         "FaceXModel/") + n,
             "licence": "MIT, (c) 2020 USC Institute for Creative "
                        "Technologies", "sha256": sha256_file(ICT / n)}
            for n in used]
    for room in ROOMS.values():
        path = HDRI / room["env"]
        if path.exists():
            slug = room["env"][:-len("_2k.hdr")]
            rows.append({"file": room["env"], "licence": "CC0 1.0",
                         "source": f"https://polyhaven.com/a/{slug}",
                         "sha256": sha256_file(path)})
    for rel in ("base.obj", "caucasian-male-young.target.gz",
                "assets_cc0/skin_male_diffuse2.png"):
        rows.append({"file": rel, "licence": "CC0 1.0 (MakeHuman)",
                     "source": "https://github.com/makehumancommunity",
                     "sha256": sha256_file(TIER1 / rel)})
    return {"rule": "CC0, MIT or Apache only; no scan of a named person, no "
                    "restricted research model, nothing bought",
            "identity": "random draw in scan-component space; fictional "
                        "adult", "assets": rows}


def write_receipt(out: Path, shots: Sequence[str], *,
                  sheets: Sequence[str] = (),
                  notes: dict[str, Any] | None = None) -> dict[str, Any]:
    """One file saying what was made, from what, in how long, and which
    checks failed. A picture that changed after its shot receipt is refused."""
    person = build_person()
    got = {}
    for name in shots:
        rec = json.loads((out / f"{name}.json").read_text())
        png = out / f"{name}.png"
        if sha256_file(png) != rec["sha256"]:
            raise RuntimeError(f"{name}.png is not the picture its receipt "
                               "describes")
        if rec["view"] in ("front", "portrait"):
            w, h = rec["stats"]["width"], rec["stats"]["height"]
            rec["pixel_gates"] = o56.pixel_gates(
                png, person_eyes(person, w, h, CAMERAS[rec["view"]]))
        got[name] = rec
    boards = {}
    for name in sheets:
        key = json.loads((out / f"{name}.key.json").read_text())
        if sha256_file(out / f"{name}.png") != key["sha256"]:
            raise RuntimeError(f"{name}.png does not match its key")
        boards[name] = {"sha256": key["sha256"], "key": f"{name}.key.json"}
    receipt = {
        "schema": "opus56-creative/1",
        "claim": "none. Gurvir's eyes are the final gate.",
        "person": {k: v for k, v in person.items() if k != "home"},
        "shots": got,
        "budgets_met": all(r["budget_met"] for r in got.values()),
        "blind_sheets": boards, "provenance": provenance(), **(notes or {})}
    (out / "creative-receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--view", choices=sorted(CAMERAS), default="front")
    ap.add_argument("--quality", choices=sorted(QUALITY), default="preview")
    ap.add_argument("--room", choices=sorted(ROOMS), default=None,
                    help="photographed room light; default is the studio")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="kernel option for one experiment")
    args = ap.parse_args(argv)
    options = dict(s.split("=", 1) for s in args.set)
    got = render(args.view, args.quality, args.out, options=options,
                 room=args.room,
                 name=args.name or f"creative-{args.view}-{args.quality}")
    print(json.dumps(got["stats"]))
    return 0 if got["budget_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
