"""The creative human speaks: one line to camera, rendered by our own code.

A still costs a 32 s person build plus 9 s of loading and grooming. A clip
cannot pay that per picture, so nothing here is rebuilt per frame:

* face      every expression is a list of vertex offsets, made once. The mesh
            subdivision is linear, so offsets taken through it add up exactly.
* mouth     procedural teeth, gums and tongue, sized tooth by tooth from this
            person's own FaceKit dental arch and tied to the same jaw.
* speech    forced alignment of our own over ``lipsync``'s acoustic features,
            then ``lipsync``'s visemes and coarticulation, then this face.
* picture   ``rattle_pt --clip`` loads and grooms once, then poses, refits and
            traces. A strand rides on the triangle it grew on, so hair cannot
            boil. ``--develop`` averages neighbouring pictures where they agree.

Standard library only. The voice is an AI_DRAFT line by a fictional teacher.
Claim: none. Gurvir's eyes and ears are the final gate.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import human_creative as hc
from . import human_denoise as hd
from . import human_opus56 as o56
from . import human_skin as hs
from . import lipsync
from .human_opus56 import Camera, Softbox, Vec, _cross, _norm, _smooth

HOME = hc.GOAL / "hidden_files/opus56-video"
OUT = HOME / "round1"
VOICE = HOME / "voice-line.wav"
LINE = ("Two answers left?", "Stop guessing.",
        "Check the potassium first,", "then pick your first move.")

# ------------------------------------------------------------ 1. the channels
FACEKIT = ("jawOpen", "mouthPress_L", "mouthPress_R", "mouthRollLower",
           "mouthSmile_L", "mouthSmile_R", "browDown_L", "browDown_R",
           "browInnerUp_L", "browInnerUp_R", "browOuterUp_L", "browOuterUp_R",
           "cheekSquint_L", "cheekSquint_R", "eyeBlink_L", "eyeBlink_R",
           "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
           "mouthLeft", "noseSneer_L")
# The other side of a shape that is on this disk for one side only.
MIRRORED = {"mouthRight": "mouthLeft", "noseSneer_R": "noseSneer_L"}
# The jaw as one bone: these carry chin, lower teeth, gums and tongue together.
JAW = ("jawLeft", "jawRight", "jawForward")
JAW_MM = 5.0              # what the lower incisors travel at full pull
# Shapes that are not on this disk, written as displacement fields: muscles of
# nose, cheek, mouth corner and chin, then the lips.
FACE = ("nostrilFlare_L", "nostrilFlare_R", "cheekPuff_L", "cheekPuff_R",
        "dimple_L", "dimple_R", "mouthFrown_L", "mouthFrown_R",
        "nasolabial_L", "nasolabial_R", "mouthShrugUpper", "mouthShrugLower",
        "chinRaise")
LIPS = ("lipClose", "lipSeal", "pucker", "stretch", "upperUp", "lowerDown",
        "mouthRollUpper")
TONGUE = ("tongueUp", "tongueOut", "tongueBack")
CHANNELS = FACEKIT + tuple(MIRRORED) + JAW + FACE + LIPS + TONGUE
JAW_CAP = 0.31            # of FaceKit's full gape (35 mm at the lip): 11 mm
BLEND_TOLERANCE_MM = 0.10
SECANT = {"jawOpen": 0.3}       # push at which an offset is measured

# FaceKit vertex ranges: the mouth socket, then its 32 teeth (measured here as
# the connected pieces of the mesh)
SOCKET = range(11248, 13294)
UPPER = ((17039, 17230), (17230, 17416), (17416, 17607), (17607, 17730),
         (17730, 17895), (17895, 17991), (17991, 18067), (18067, 18143),
         (18143, 18219), (18219, 18295), (18295, 18391), (18391, 18556),
         (18556, 18679), (18679, 18870), (18870, 19056), (19056, 19247))
LOWER = ((19247, 19426), (19426, 19602), (19602, 19814), (19814, 19952),
         (19952, 20079), (20079, 20169), (20169, 20263), (20263, 20349),
         (20349, 20435), (20435, 20529), (20529, 20619), (20619, 20746),
         (20746, 20884), (20884, 21096), (21096, 21272), (21272, 21451))
# inner lip line: corner, three upper, corner, three lower (68-point order)
INNER = (5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966)
# points of FaceKit's face that the fields below hang on: this person's left,
# then right (ids and meaning from ``human_creative.LANDMARKS``)
ANCHOR = {"corner": (6213, 5708), "alar": (3360, 1140), "jaw": (3924, 1719),
          "cheek": (3272, 1052), "ear": (6836, 7563)}
CHIN, UNDER_LIP, SUBNASAL = 966, 5518, 1147
# visible crown length by tooth from the midline outwards, mm (dental anatomy
# averages: central, lateral, canine, two premolars, two molars)
CROWN = {"upper": (10.5, 9.0, 10.0, 8.5, 8.5, 7.5, 7.0),
         "lower": (8.8, 9.2, 10.5, 8.5, 8.0, 7.5, 7.0)}
# Canines as wear leaves them. The upper tip is taken back this far; the lower
# one, which this arch lets stand 2 mm proud, may pass the incisors by this.
CANINE_BACK, CANINE_PAST = 0.35, 0.8
CUSP = 0.085              # of the crown: from the tip down to its shoulders
TOOTH_ROUND, TOOTH_RINGS = 32, 18      # points round a crown, rings along it


def _mm(v: float) -> float:
    return v * 1e-3


# ---------------------------------------------------------- 2. mesh files
def read_mesh(path: Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    nv, nt = struct.unpack("<2i", raw[:8])
    f = array.array("f")
    f.frombytes(raw[8:8 + nv * 48])
    t = array.array("i")
    t.frombytes(raw[8 + nv * 48:])
    return {"pos": list(zip(f[0:3 * nv:3], f[1:3 * nv:3], f[2:3 * nv:3])),
            "attr": f[8 * nv:12 * nv], "tris": t, "nv": nv, "nt": nt}


def bodies(mesh: dict[str, Any]) -> int:
    """How many separate pieces a mesh has."""
    up = list(range(mesh["nv"]))

    def top(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    t = mesh["tris"]
    for i in range(0, len(t), 3):
        a = top(t[i])
        up[top(t[i + 1])] = a
        up[top(t[i + 2])] = a
    return len({top(i) for i in range(mesh["nv"])})


def write_basis(path: Path, nv: int, fields: dict[str, Sequence[Vec]]) -> None:
    """Offsets of a mesh made here, in the kernel's ``--basis`` layout."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<2i", len(CHANNELS), nv))
        array.array("i", range(nv)).tofile(fh)
        for name in CHANNELS:
            rows = [(i, d) for i, d in enumerate(fields.get(name, ()))
                    if max(map(abs, d)) > 1e-7]
            fh.write(struct.pack("<i", len(rows)))
            array.array("i", (i for i, _ in rows)).tofile(fh)
            array.array("f", (c for _, d in rows for c in d)).tofile(fh)


# Four virtual cores here are two real ones: a frame traced by two threads took
# 6.4 s, by four 8.0 s. The picture does not depend on it, seeds are per pixel.
THREADS = int(os.environ.get("RATTLE_THREADS", "2"))


def _few_threads() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": str(THREADS)}


def _run(mode: str, *args: Any, timeout: float = 600) -> list[dict[str, Any]]:
    run = subprocess.run([str(o56.build_kernel()), mode, *map(str, args)],
                         capture_output=True, text=True, timeout=timeout,
                         env=_few_threads())
    if run.returncode:
        raise RuntimeError(f"rattle_pt {mode} failed ({run.returncode}): "
                           + run.stderr[-1500:])
    return [json.loads(row) for row in run.stdout.splitlines() if row]


def _subdivide(work: Path, tag: str, mesh: Path, quads, levels: int,
               fields: Sequence[Sequence[Vec]]) -> dict[str, Any]:
    job = work / f"{tag}.job"
    with open(job, "wb") as fh:
        fh.write(struct.pack("<4i256s", len(fields[0]), len(quads), levels,
                             len(fields), str(mesh).encode()))
        array.array("i", (i for q in quads for i in q)).tofile(fh)
        for f in fields:
            array.array("f", (c for p in f for c in p)).tofile(fh)
    got = _run("--basis", job, work / f"{tag}.basis")[0]
    job.unlink()
    return got


# ------------------------------------------------------ 3. lips as fields
class LipFields:
    """Displacements of the mouth that FaceKit has no shape for on this disk.

    ``fall`` is how far the jaw carries a vertex, as a share of what it does
    to the middle of the lower lip: about 1 on the lower lip, 0 on the upper.
    ``part`` is how far one unit of jaw separates the lips at a column x."""

    def __init__(self, inner: Sequence[Vec], jaw: Sequence[Vec]):
        self.half = (abs(inner[0][0]) + abs(inner[4][0])) / 2
        self.zm = (inner[2][2] + inner[6][2]) / 2
        self.yf = (inner[2][1] + inner[6][1]) / 2
        self.rest = inner[2][2] - inner[6][2]
        self.full = tuple(jaw[6][a] - jaw[2][a] for a in range(3))
        self.ref = jaw[6][2]

    def part(self, x: float) -> Vec:
        k = max(0.0, 1.0 - (abs(x) / self.half) ** 2.5)
        return (0.0, self.full[1] * k, self.full[2] * k)

    def masks(self, p: Vec, fall: float) -> tuple[float, float, float]:
        x, y, z = abs(p[0]), p[1], p[2]
        near = ((1 - _smooth(self.half + 0.002, self.half + 0.016, x))
                * (1 - _smooth(self.yf + 0.015, self.yf + 0.035, y)))
        low = _smooth(0.35, 0.65, fall)
        lower = near * low * _smooth(self.zm - 0.027, self.zm - 0.012, z)
        upper = near * (1 - low) * (1 - _smooth(self.zm + 0.008,
                                                self.zm + 0.020, z))
        rho = math.hypot(p[0], 1.25 * (z - self.zm))
        ring = ((1 - _smooth(0.018, 0.045, rho))
                * (1 - _smooth(self.yf + 0.018, self.yf + 0.040, y)))
        return lower, upper, ring

    def __call__(self, p: Vec, fall: float) -> dict[str, Vec]:
        lo, up, ring = self.masks(p, fall)
        if lo + up + ring <= 0:
            return {}
        r = self.part(p[0])
        u = p[0] / self.half
        mid = max(0.0, 1.0 - (abs(p[0]) / (self.half * 1.15)) ** 2)
        flat = max(0.0, 1.0 - u ** 4)
        dz = p[2] - self.zm
        roll = 1 - _smooth(_mm(3), _mm(10), dz)
        seal = (self.rest + _mm(0.55)) * flat
        return {
            # undoes the parting of the jaw: lower lip 80 %, upper lip 20 %
            "lipClose": tuple(-0.8 * lo * c + 0.2 * up * c for c in r),
            # and the millimetre the lips of this face rest apart
            "lipSeal": (0.0, 0.0, seal * (0.55 * lo - 0.45 * up)),
            "pucker": (-0.40 * p[0] * ring,
                       -(0.0065 + 0.0065 * min(1.0, u * u)) * ring,
                       0.10 * dz * ring),
            "stretch": (0.17 * p[0] * ring, 0.0028 * min(1.0, u * u) * ring,
                        -0.10 * dz * ring),
            "upperUp": (0.0, _mm(0.6) * up * mid, _mm(3.6) * up * mid),
            "lowerDown": (0.0, _mm(0.8) * lo * mid, -_mm(4.6) * lo * mid),
            # the red turns in over the teeth and never up, so it cannot part
            # lips that touch
            "mouthRollUpper": (0.0, _mm(3.0) * up * flat * roll,
                               -_mm(0.9) * up * flat * roll)}


def _bell(*parts: tuple[float, float]) -> float:
    """A soft hill, 1 in the middle and exactly 0 from 2.8 radii outwards."""
    d = sum((a / r) ** 2 for a, r in parts)
    return 0.0 if d > 7.8 else (math.exp(-0.5 * d) - 0.02) / 0.98


class FaceFields:
    """Muscles FaceKit has no shape for on this disk, hung on landmarks of
    this person. They look only at where a point rests, never at which lip it
    belongs to: lips that touch are moved as one, and a seal stays a seal.
    ``at`` gives the resting place of a FaceKit vertex."""

    def __init__(self, at, lips: LipFields):
        self.corner, self.alar, self.jaw, self.cheek = (
            {s: at(v) for s, v in zip((1, -1), ANCHOR[k])}
            for k in ("corner", "alar", "jaw", "cheek"))
        self.chin, self.under, self.nose = map(at, (CHIN, UNDER_LIP, SUBNASAL))
        self.lips = lips

    def side(self, p: Vec, s: int) -> dict[str, Vec]:
        """One half of the face; ``s`` is 1 on the person's left."""
        x, y, z = p
        c, a = self.corner[s], self.alar[s]
        out: dict[str, Vec] = {}
        # wing of the nose, inside and out alike, but not the septum
        k = _smooth(0.003, 0.010, s * x) * _bell(
            (x - a[0] - s * _mm(3), _mm(5)), (y - a[1], _mm(7)),
            (z - a[2] - _mm(4), _mm(5)))
        out["nostrilFlare"] = (s * _mm(2.0) * k, 0.0, _mm(0.7) * k)
        # the hollow between mouth corner and jaw muscle fills with air
        b = tuple((2 * c[i] + self.jaw[s][i] + self.cheek[s][i]) / 4
                  for i in range(3))
        k = _bell(*((q - m, _mm(16)) for q, m in zip(p, b))) * _smooth(
            _mm(3), _mm(16), math.hypot(x - c[0], z - c[2]))
        out["cheekPuff"] = (s * _mm(5.2) * k, -_mm(3.6) * k, 0.0)
        front = 1 - _smooth(c[1] + _mm(14), c[1] + _mm(30), y)
        # a pit beside the corner, and the corner drawn towards it
        k = front * _bell((x - c[0] - s * _mm(9), _mm(4.4)),
                          (z - c[2] - _mm(2), _mm(5)))
        j = front * _bell((x - c[0], _mm(6)), (z - c[2], _mm(8)))
        out["dimple"] = (s * (_mm(1.3) * j - _mm(0.7) * k),
                         _mm(2.8) * k + _mm(0.5) * j, _mm(0.2) * j)
        # both lips have one height within 4 mm of the line: same pull
        off = max(0.0, abs(z - c[2]) - _mm(4))
        k = front * _bell((x - c[0], _mm(8)), (off, _mm(7)))
        out["mouthFrown"] = (s * _mm(0.8) * k, _mm(0.3) * k, -_mm(4.2) * k)
        # the fold from the wing of the nose past the corner: a groove, and
        # the cheek standing up outside it
        ax, az = a[0] + s * _mm(4), a[2] + _mm(3)
        bx, bz = c[0] + s * _mm(9), c[2] - _mm(2)
        long2 = (bx - ax) ** 2 + (bz - az) ** 2
        t = ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / long2
        d = s * ((x - ax) * (az - bz) + (z - az) * (bx - ax)) / math.sqrt(long2)
        k = front * _smooth(-0.15, 0.2, t) * (1 - _smooth(0.8, 1.15, t))
        deep = k * (_mm(1.5) * _bell((d, _mm(2.6)))
                    - _mm(1.1) * _bell((d - _mm(6.5), _mm(4))))
        out["nasolabial"] = (-s * 0.35 * deep, 0.94 * deep, 0.0)
        return out

    def __call__(self, p: Vec) -> dict[str, Vec]:
        out = {f"{name}_{tag}": d for s, tag in ((1, "L"), (-1, "R"))
               for name, d in self.side(p, s).items()}
        lips, z = self.lips, p[2]
        mid = (1 - _smooth(0.7 * lips.half, 1.35 * lips.half, abs(p[0]))) * (
            1 - _smooth(lips.yf + 0.018, lips.yf + 0.040, p[1]))
        # the chin muscle pushes the lower lip up, and that takes the upper
        # lip with it; the upper lip's own push reaches down past the line
        k = mid * _smooth(self.chin[2] - _mm(4), self.under[2], z) * (
            1 - _smooth(lips.zm + _mm(4), lips.zm + _mm(15), z))
        out["mouthShrugLower"] = (0.0, -_mm(1.2) * k, _mm(2.8) * k)
        k = mid * _smooth(lips.zm - _mm(14), lips.zm - _mm(4), z) * (
            1 - _smooth(lips.zm + _mm(9), self.nose[2], z))
        out["mouthShrugUpper"] = (0.0, -_mm(1.1) * k, _mm(1.7) * k)
        k = _bell((p[0], _mm(12)), (p[1] - self.chin[1], _mm(14)),
                  (z - (0.6 * self.chin[2] + 0.4 * self.under[2]), _mm(9)))
        out["chinRaise"] = (0.0, -_mm(0.9) * k, _mm(3.4) * k)
        return out


def mirror_pairs(pos: Sequence[Vec], wanted: Iterable[int],
                 pool: Iterable[int], cell: float = 0.3
                 ) -> tuple[dict[int, int], float]:
    """For every wanted vertex the one across the face, and the worst miss of
    a pair (FaceKit units, cm). The neutral head is even on both sides."""
    grid: dict[tuple[int, ...], list[int]] = {}
    for i in pool:
        grid.setdefault(tuple(int(c // cell) for c in pos[i]), []).append(i)
    out, worst = {}, 0.0
    for i in wanted:
        q = (-pos[i][0], *pos[i][1:])
        k = tuple(int(c // cell) for c in q)
        near = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                for j in grid.get((k[0] + a, k[1] + b, k[2] + c), ())]
        if not near:
            raise RuntimeError(f"FaceKit vertex {i} has no twin across")
        out[i] = min(near, key=lambda j: math.dist(q, pos[j]))
        worst = max(worst, math.dist(q, pos[out[i]]))
    return out, worst


def jaw_moves(p: Vec, hinge: float, front: float) -> dict[str, Vec]:
    """Where the free jaw takes a point at full pull. Sideways it turns about
    the joints in front of the ears (depth ``hinge``), so the incisors at
    depth ``front`` go ``JAW_MM`` and the back teeth less; forward it slides
    down the joint a little on its way."""
    k = _mm(JAW_MM) / (hinge - front)
    left = (k * (hinge - p[1]), k * p[0], 0.0)
    return {"jawLeft": left, "jawRight": tuple(-c for c in left),
            "jawForward": (0.0, -_mm(JAW_MM), -_mm(0.16 * JAW_MM))}


# ------------------------------------------------------ 4. teeth, gums, tongue
def _tooth_frames(person: Sequence[Vec], ranges) -> list[dict[str, Any]]:
    """Place and size of every tooth on this person's arch, back teeth last
    dropped. Tangent from the neighbours, width along it, depth across it."""
    mids = []
    for a, b in ranges:
        p = person[a:b]
        mids.append(tuple(sum(q[k] for q in p) / len(p) for k in range(3)))
    out = []
    for i, (a, b) in enumerate(ranges):
        if i in (0, 15):                       # wisdom teeth: nobody sees them
            continue
        l, r = mids[i - 1], mids[i + 1]
        t = _norm((r[0] - l[0], r[1] - l[1], 0.0))
        n = (-t[1], t[0], 0.0)
        # outward is away from the middle of the arch
        cx, cy = 0.0, max(m[1] for m in mids)
        if n[0] * (mids[i][0] - cx) + n[1] * (mids[i][1] - cy) < 0:
            n = (-n[0], -n[1], 0.0)
        s = [(q[0] - mids[i][0]) * t[0] + (q[1] - mids[i][1]) * t[1]
             for q in person[a:b]]
        d = [(q[0] - mids[i][0]) * n[0] + (q[1] - mids[i][1]) * n[1]
             for q in person[a:b]]
        zs = [q[2] for q in person[a:b]]
        k = 7 - i if i < 8 else i - 8          # 0 is the central incisor
        c = tuple(mids[i][x] + t[x] * (max(s) + min(s)) / 2
                  + n[x] * (max(d) + min(d)) / 2 for x in range(3))
        out.append({"c": c, "t": t, "n": n, "w": max(s) - min(s),
                    "d": max(d) - min(d), "lo": min(zs), "hi": max(zs),
                    "kind": k})
    return out


def _lerp_table(rows: Sequence[tuple[float, float]], t: float) -> float:
    for (a, x), (b, y) in zip(rows, rows[1:]):
        if t <= b:
            return x + (y - x) * _smooth(a, b, t)
    return rows[-1][1]


def character(jaw: str, i: int, kind: int) -> dict[str, float]:
    """What makes tooth ``i`` of a row itself: size, turn, lean, how far out
    it stands, how much its edge is worn and slanted, and its shade. Never
    wider than its place, so neighbours cannot grow into each other."""
    r = random.Random(f"natural-{jaw}-{i}")

    def near(sigma, most):
        return max(-most, min(most, r.gauss(0, sigma)))
    return {"wide": 1 - r.uniform(0.0, 0.025),              # more is a gap
            "turn": math.radians(near(3.4, 6.5)),
            "lean": math.tan(math.radians(near(1.9, 3.5))),
            "out": _mm(near(0.14, 0.22)),
            "worn": _mm(r.uniform(0.0, 0.30) + (
                r.uniform(0.35, 0.75) if kind == 1 and jaw == "upper"
                else 0.0)),
            "slant": near(0.035, 0.07) if kind < 2 else 0.0,
            "neck": _mm(near(0.30, 0.55)),
            "tint": near(0.045, 0.09) - {2: 0.10, 3: 0.05}.get(
                kind, 0.07 if kind > 3 else 0.0) - 0.04 * (jaw == "lower")}


def teeth(frames: Sequence[dict[str, Any]], jaw: str, natural: bool = False
          ) -> o56.Surface:
    """One closed body per tooth: a flat-backed crown that narrows at the
    neck, bulges below it and thins to an edge; three soft lobes run down the
    front of an incisor; a canine ends in one worn, rounded cusp, as thick as
    it is blunt. Slight turns and tints, from a fixed seed; ``natural`` gives
    every tooth its own ``character`` on top."""
    rng = random.Random(f"teeth-{jaw}")
    up = 1.0 if jaw == "upper" else -1.0       # towards the root
    pos: list[Vec] = []
    quads, attr = [], []
    around, rings = TOOTH_ROUND, TOOTH_RINGS
    row = [f["hi"] - (character(jaw, i, 0)["worn"] if natural else 0.0)
           for i, f in enumerate(frames) if f["kind"] == 0]
    row = sum(row) / len(row)                  # where the lower incisors bite
    for number, f in enumerate(frames):
        k = f["kind"]
        own = character(jaw, number, k) if natural else {}
        crown = _mm(CROWN[jaw][k]) + rng.gauss(0, _mm(0.12))
        edge = (f["lo"] if jaw == "upper" else f["hi"]) + up * abs(
            rng.gauss(0, _mm(0.12)))
        if k == 2:                       # a shorter crown on the same neck
            neck = edge + up * crown
            edge = (edge + _mm(CANINE_BACK) if jaw == "upper"
                    else min(edge, row + _mm(CANINE_PAST)))
            crown = abs(neck - edge)
        if own and k != 2:
            edge += up * own["worn"]
            crown -= own["worn"]
        turn = math.radians(rng.gauss(0, 1.6)) + own.get("turn", 0.0)
        t = tuple(f["t"][x] * math.cos(turn) + f["n"][x] * math.sin(turn)
                  for x in range(3))
        n = tuple(f["n"][x] * math.cos(turn) - f["t"][x] * math.sin(turn)
                  for x in range(3))
        tint = rng.gauss(0, 0.035) - 0.05 * (k == 2) - 0.03 * (k > 2)
        tint = own.get("tint", tint)
        blade = k <= 1
        thin = 1.0 if blade else 0.35 if k == 2 else 0.0
        width = [(0, .74), (.35, .90), (.75, 1.0), (.90, .985), (1, .90)]
        if k >= 2:
            width = [(0, .80), (.45, 1.0), (.75, .97), (1, .84 if k == 2
                                                       else .78)]
        front = [(0, .40), (.30, .50), (.70, .45), (1, .33)]
        back = [(0, -.42), (.30, -.36), (.62, -.02), (1, .20)]
        if k == 2:
            front = [(0, .40), (.30, .50), (.70, .47), (1, .36)]
            back = [(0, -.44), (.35, -.38), (.7, -.16), (1, -.02)]
        elif k > 2:
            front = [(0, .42), (.45, .50), (1, .30)]
            back = [(0, -.42), (.45, -.50), (1, -.30)]
        base = len(pos)
        power = 2.7 if blade else 2.4
        for j in range(rings):
            v = j / (rings - 1)
            h = -0.22 + 1.22 * min(1.0, v * 1.04)        # starts under the gum
            hh = max(0.0, h)
            tip = max(0.0, (h - 0.90) / 0.10)
            shrink = math.sqrt(max(0.0, 1 - 0.80 * min(1.0, tip) ** 2))
            half = f["w"] * 0.492 * _lerp_table(width, hh) * (
                1 - 0.10 * tip * tip) * own.get("wide", 1.0)
            a, b = (_lerp_table(front, hh) * f["d"],
                    _lerp_table(back, hh) * f["d"])
            cen, dep = (a + b) / 2, (a - b) / 2 * shrink
            z = edge + up * crown * (1 - h)
            for i in range(around):
                th = 2 * math.pi * i / around
                c, s = math.cos(th), math.sin(th)
                x = half * math.copysign(abs(c) ** (2 / power), c)
                y = dep * math.copysign(abs(s) ** (2 / power), s)
                if blade and s > 0:                       # developmental lobes
                    y += _mm(0.10) * s * _smooth(0.2, 0.8, hh) * math.cos(
                        3 * math.pi * x / half)
                drop = 0.0
                if k == 2:         # canine: one cusp, round on top, soft slopes
                    u = x / half
                    drop = crown * CUSP * _smooth(.6, 1, hh) * (
                        math.sqrt(u * u + 0.16) - 0.4) / 0.677
                elif k > 2:                               # cusps front, back
                    drop = _mm(0.9) * _smooth(.7, 1, hh) * (
                        0.5 + 0.5 * math.cos(2 * math.pi * x / half))
                elif tip > 0:                             # rounded corners
                    drop = _mm(0.9) * max(0.0, abs(x / half) - .55) ** 2 / .2
                if own:            # leans, stands in or out, bites at a slant
                    drop += own["slant"] * (x + half) * _smooth(.6, 1, hh)
                    x += own["lean"] * crown * (hh - 0.5)
                    y += own["out"]
                pos.append(tuple(f["c"][q] + t[q] * x + n[q] * (cen + y)
                                 for q in range(2)) + (z + up * drop,))
                attr.append((max(0.0, min(1.0, h)), tint, thin, 1.0))
        for j in range(rings - 1):
            for i in range(around):
                m = (i + 1) % around
                quads.append((base + j * around + i, base + j * around + m,
                              base + (j + 1) * around + m,
                              base + (j + 1) * around + i))
        for ring, sign in ((0, -1), (rings - 1, 1)):      # close both ends
            rim = [base + ring * around + i for i in range(around)]
            cap = len(pos)
            mean = tuple(sum(pos[i][q] for i in rim) / around
                         for q in range(3))
            top = edge if k == 2 and sign > 0 else mean[2]   # no hollow cusp
            pos.append((mean[0], mean[1], top - sign * up * _mm(0.12)))
            attr.append((1.0 if sign > 0 else 0.0, tint, thin, 1.0))
            quads += [(rim[i], rim[(i + 1) % around], cap, cap)
                      for i in range(around)]
    return _solid("teeth_" + jaw, pos, quads, attr)


def _solid(name, pos, quads, attr) -> o56.Surface:
    """A closed surface whose normals point out, whichever way it was wound."""
    vol = 0.0
    for a, b, c, d in quads:
        for x, y, z in ((a, b, c), (a, c, d)):
            vol += o56._dot(pos[x], _cross(pos[y], pos[z]))
    if vol < 0:
        quads = [(a, d, c, b) if c != d else (b, a, c, c)
                 for a, b, c, d in quads]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    out = o56.Surface(name, pos, o56.quad_normals(pos, quads),
                      [(0.0, 0.0)] * len(pos), tris, quads=quads)
    out.attr = attr
    return out


GUM_DOWN_MM = 0.9         # a natural margin covers more of the crown than round 1's


def gums(frames: Sequence[dict[str, Any]], jaw: str, natural: bool = False
         ) -> o56.Surface:
    """A tube along the arch. Its free edge dips at each tooth and rises to a
    point between two of them, so the teeth stand in it, not on it.
    ``natural``: the margin lies lower, and at another height on each tooth."""
    up = 1.0 if jaw == "upper" else -1.0
    per, ring = 10, 20
    rows = []
    n = len(frames)
    for i in range((n - 1) * per + 1):
        j = min(i // per, n - 2)
        f = i / per - j
        a, b = frames[j], frames[j + 1]
        p, q = frames[max(0, j - 1)], frames[min(n - 1, j + 2)]

        def cr(k):
            w, x, y, z = p["c"][k], a["c"][k], b["c"][k], q["c"][k]
            return 0.5 * (2 * x + (y - w) * f + (2 * w - 5 * x + 4 * y - z)
                          * f * f + (3 * x - w - 3 * y + z) * f ** 3)
        nn = _norm(tuple(a["n"][k] * (1 - f) + b["n"][k] * f
                         for k in range(3)))

        def neck(t):
            e = t["lo"] if jaw == "upper" else t["hi"]
            z = e + up * _mm(CROWN[jaw][t["kind"]])
            if natural:
                own = character(jaw, frames.index(t), t["kind"])
                z += up * (own["neck"] - _mm(GUM_DOWN_MM))
            return z
        point = math.sin(math.pi * f) ** 6 if 0 < f < 1 else 0.0
        z = neck(a) * (1 - f) + neck(b) * f - up * _mm(3.1) * point
        d = (a["d"] * (1 - f) + b["d"] * f) * 0.5
        rows.append((cr(0), cr(1), z, nn, d * (1 - 0.22 * point)))
    pos, attr, quads = [], [], []
    for x, y, z, nn, d in rows:
        for k in range(ring):
            th = 2 * math.pi * k / ring
            c, s = math.cos(th), math.sin(th)
            off = (d + _mm(0.25)) * math.copysign(abs(c) ** 0.55, c)
            h = _mm(5.5) * (1 + math.copysign(abs(s) ** 0.75, s))
            pos.append((x + nn[0] * off, y + nn[1] * off, z + up * h))
            attr.append((0.4 * h / _mm(11), 0.0, 0.0, 1.0))
    for i in range(len(rows) - 1):
        for k in range(ring):
            m = (k + 1) % ring
            quads.append((i * ring + k, i * ring + m, (i + 1) * ring + m,
                          (i + 1) * ring + k))
    for i in (0, len(rows) - 1):
        cap = len(pos)
        pos.append((rows[i][0], rows[i][1], rows[i][2] + up * _mm(5.5)))
        attr.append((0.2, 0.0, 0.0, 1.0))
        quads += [(i * ring + (k + 1) % ring, i * ring + k, cap, cap)
                  if i == 0 else (i * ring + k, i * ring + (k + 1) % ring,
                                  cap, cap) for k in range(ring)]
    return _solid("gums_" + jaw, pos, quads, attr)


def tongue(lower: Sequence[dict[str, Any]]):
    """Fills the lower arch: its tip rests a millimetre behind the lower
    incisors, its sides against the premolars, its top just above the biting
    plane. Returns the surface and its three movements."""
    front = [f for f in lower if f["kind"] == 0]
    side = [f for f in lower if f["kind"] == 4]
    back = [f for f in lower if f["kind"] == 6]
    tip = max(f["c"][1] + f["d"] / 2 for f in front) + _mm(1.0)
    wide = min(abs(f["c"][0]) - f["d"] / 2 for f in side) - _mm(0.6)
    end = max(f["c"][1] for f in back) + _mm(14)
    plane = max(f["hi"] for f in front)
    n, ring = 44, 40
    pos, attr, spots = [], [], []
    for i in range(n):
        s = i / (n - 1)
        y = tip + (end - tip) * s
        w = wide * math.sqrt(max(0.02, 1 - max(0.0, 1 - s / 0.42) ** 2.4))
        top = plane - _mm(2.6) + _mm(6.0) * _smooth(0.02, 0.55, s) \
            - _mm(1.5) * _smooth(0.7, 1.0, s)
        tall = _mm(2.0) + _mm(9.5) * _smooth(0.0, 0.5, s)
        for k in range(ring):
            th = 2 * math.pi * k / ring
            c, q = math.cos(th), math.sin(th)
            x = w * math.copysign(abs(c) ** 0.85, c)
            z = (top - tall / 2 + tall / 2
                 * math.copysign(abs(q) ** (0.7 if q > 0 else 1.0), q))
            if q > 0:                                     # the middle groove
                z -= _mm(1.1) * q * math.exp(-(x / _mm(2.6)) ** 2) * _smooth(
                    0.05, 0.3, s)
                z += _mm(0.22) * q * o56._value_noise(x * 420, y * 420, 71)
            pos.append((x, y, z))
            attr.append((1.0, 0.0, 0.0, 1.0))
            spots.append((s, max(0.0, q)))
    quads = [(i * ring + k, i * ring + (k + 1) % ring,
              (i + 1) * ring + (k + 1) % ring, (i + 1) * ring + k)
             for i in range(n - 1) for k in range(ring)]
    for i in (0, n - 1):
        cap = len(pos)
        row = pos[i * ring:(i + 1) * ring]
        pos.append((0.0, row[0][1] - (_mm(0.8) if i == 0 else 0.0),
                    sum(p[2] for p in row) / ring))
        attr.append((1.0, 0.0, 0.0, 1.0))
        spots.append((i / (n - 1), 0.5))
        quads += [(i * ring + (k + 1) % ring, i * ring + k, cap, cap)
                  if i == 0 else (i * ring + k, i * ring + (k + 1) % ring,
                                  cap, cap) for k in range(ring)]
    move = {"tongueUp": [], "tongueOut": [], "tongueBack": []}
    for s, q in spots:
        lift = math.exp(-((s - 0.06) / 0.26) ** 2)
        move["tongueUp"].append((0.0, _mm(1.5) * lift, _mm(8.5) * lift))
        k = (1 - s) ** 1.6
        move["tongueOut"].append((0.0, -_mm(13) * k, _mm(3.0) * k))
        hump = math.exp(-((s - 0.62) / 0.24) ** 2)
        move["tongueBack"].append((0.0, _mm(5.0) * (1 - s),
                                   _mm(5.5) * hump * (0.4 + 0.6 * q)))
    return _solid("tongue", pos, quads, attr), move, spots


def fit_affine(src: Sequence[Vec], dst: Sequence[Vec]):
    """Least squares p -> A p + b, and the worst miss. The lower teeth are one
    rigid body, so the miss says whether the jaw really moved as one."""
    m = [[0.0] * 4 for _ in range(4)]
    r = [[0.0] * 3 for _ in range(4)]
    for p, q in zip(src, dst):
        row = (*p, 1.0)
        for i in range(4):
            for j in range(4):
                m[i][j] += row[i] * row[j]
            for j in range(3):
                r[i][j] += row[i] * q[j]
    w = hc.solve(m, r)

    def move(p: Vec) -> Vec:
        return tuple(p[0] * w[0][k] + p[1] * w[1][k] + p[2] * w[2][k]
                     + w[3][k] for k in range(3))
    return move, max(math.dist(move(p), q) for p, q in zip(src, dst))


# ------------------------------------------------------------ 4b. the shirt
COLLAR_RING = 24                  # points round the band's section, as built
COLLAR_STEPS = o56.RIBS * 6       # sections round the neck, six to a rib
RIB_MM = 0.42                     # added height of a rib over its ditch
FOLD_MM = 11.0                    # deepest fold of the relaxed jersey


def normals_of(mesh: dict[str, Any]) -> list[Vec]:
    """Area-weighted vertex normals, on the side the stored ones are not
    needed for: garments are wound outwards."""
    t = mesh["tris"]
    return o56._tri_normals(mesh["pos"], [tuple(t[i:i + 3])
                                          for i in range(0, len(t), 3)])


def _ridge(x: float, y: float, seed: int, sharp: float = 2.0) -> float:
    """0..1, a line where the noise crosses zero: cloth folds, not bumps."""
    return max(0.0, 1.0 - 1.9 * abs(o56._value_noise(x, y, seed))) ** sharp


def fold_mm(x: float, z: float, far: float, along: float) -> float:
    """How far jersey stands off its smooth shape. ``far``: metres from the
    neckline, ``along``: metres round it. Pulls run down from the band, long
    soft folds cross the chest from the armpits, nothing moves at the seam."""
    calm = _smooth(0.004, 0.024, far)
    bend = 0.35 * o56._value_noise(far * 22, along * 9, 41)
    pull = _ridge(along * 21 + bend, far * 5.0, 43)
    pull *= _smooth(0.150, 0.030, far) if far < 0.15 else 0.0
    side = 1.0 if x > 0 else -1.0
    u = 0.80 * z + 0.60 * side * x                 # across an armpit fold
    v = 0.80 * side * x - 0.60 * z                 # along it
    drape = _ridge(u * 26 + 0.5 * o56._value_noise(v * 14, u * 8, 47),
                   v * 5 + 9 * side, 53)
    drape *= _smooth(0.030, 0.090, abs(x)) * _smooth(0.01, 0.04, far)
    slack = 0.5 + 0.5 * o56._value_noise(x * 17 + 3, z * 15, 59)
    return calm * min(FOLD_MM, 6.0 * pull + 9.0 * drape + 3.0 * slack)


def dress(src: Path, out: Path) -> dict[str, Any]:
    """Real ribs on the band and real folds in the shirt; the seam's place is
    written into the cloth (attr 1: 0..1 rib height on the band, metres from
    the neckline on the shirt; attr 2: metres round it) for the stitches."""
    def save(name, raw, m, pos, nrm, attr):
        n = m["nv"]
        raw[8:8 + n * 12] = array.array("f", (c for p in pos for c in p)
                                        ).tobytes()
        raw[8 + n * 12:8 + n * 24] = array.array(
            "f", (c for p in nrm for c in p)).tobytes()
        raw[8 + n * 32:8 + n * 48] = attr.tobytes()
        (out / name).write_bytes(raw)
    raw = bytearray((src / "garment_collar.mesh").read_bytes())
    m = read_mesh(src / "garment_collar.mesh")
    if m["nv"] != COLLAR_RING * COLLAR_STEPS:
        raise RuntimeError("the band is not built the way dress() expects")
    nrm, attr, pos = normals_of(m), m["attr"], []
    for i, (p, n) in enumerate(zip(m["pos"], nrm)):
        rib = 0.5 + 0.5 * math.cos(2 * math.pi * (i // COLLAR_RING) / 6)
        pos.append(tuple(c + _mm(RIB_MM) * rib * d for c, d in zip(p, n)))
        attr[4 * i + 1] = rib
    save("garment_collar.mesh", raw, m, pos, normals_of({**m, "pos": pos}),
         attr)
    line = [tuple(sum(m["pos"][i * COLLAR_RING + j][k]
                      for j in range(COLLAR_RING)) / COLLAR_RING
                  for k in range(3)) for i in range(0, COLLAR_STEPS, 6)]
    step = [math.dist(a, b) for a, b in zip(line, line[1:] + line[:1])]
    round_ = [sum(step[:i]) for i in range(len(step))]
    raw = bytearray((src / "garment_top.mesh").read_bytes())
    m = read_mesh(src / "garment_top.mesh")
    nrm, attr, pos, most = normals_of(m), m["attr"], [], 0.0
    half = _mm(0.36 * o56.BAND_MM + 1.0)           # the band hides its seam
    for i, (p, n) in enumerate(zip(m["pos"], nrm)):
        far, k = 0.4, 0
        if p[2] > 1.25:
            far, k = min((math.dist(p, q), j) for j, q in enumerate(line))
        far = max(0.0, far - half)
        h = fold_mm(p[0], p[2], far, round_[k])
        most = max(most, h)
        pos.append(tuple(c + _mm(h) * d for c, d in zip(p, n)))
        attr[4 * i + 1], attr[4 * i + 2] = far, round_[k]
    save("garment_top.mesh", raw, m, pos, normals_of({**m, "pos": pos}), attr)
    return {"rib_mm": RIB_MM, "deepest_fold_mm": round(most, 2)}


# ------------------------------------------------------------ 5. the rig
def eye_axis(side: int, centre: Vec, look: Vec, kappa_deg: float = 1.0):
    """Right, up and optical axis of ``human_opus56.eye_surfaces``."""
    a = _norm([look[k] - centre[k] for k in range(3)])
    k = math.radians(kappa_deg) * side
    a = _norm((a[0] * math.cos(k) - a[1] * math.sin(k),
               a[0] * math.sin(k) + a[1] * math.cos(k), a[2]))
    r = _norm(_cross(a, (0.0, 0.0, 1.0)))
    return r, _cross(r, a), a


def rig_key(person: dict[str, Any]) -> str:
    h = hashlib.sha256(person["key"].encode())
    code = Path(__file__).read_text()
    a, b = (code.index(f"- {n}\n") for n in ("1. the channels",
                                             "6. from sound to timing"))
    h.update(code[a:b].encode())
    h.update((o56.NATIVE / "clip.h").read_text().split(
        "// ----------------------------------------------------------------"
        " 2.")[0].encode())
    for name in FACEKIT:
        h.update(hc.sha256_file(hc.ICT / f"{name}.obj").encode())
    return h.hexdigest()[:16]


# FaceKit's lash strips: a side, then upper and lower lid, three layers each,
# each a sheet of 19 columns from corner to corner and 6 rows from root to tip.
LASH_FIRST, LASH_VERTS = {1: 25351, -1: 26035}, 114
LASH_LAYERS, LASH_COLUMNS, LASH_ROWS = 3, 19, 6


def lash_curves(world, uvs, polys) -> list[list[list[list[Vec]]]]:
    """[side l r][lid upper lower][layer][column from the nose out] -> six
    points from the root, metres, the root at zero. A strip has no width of a
    hair, so it is not drawn: our strands take their course from it."""
    first, last = LASH_FIRST[1], LASH_FIRST[-1] + 6 * LASH_VERTS
    where = {v: uvs[t] for f in polys for v, t in f if first <= v < last}
    out = []
    for side in (1, -1):
        lids = []
        for lid in range(2):
            layers = []
            for k in range(LASH_LAYERS):
                a = LASH_FIRST[side] + (lid * LASH_LAYERS + k) * LASH_VERTS
                rows = sorted(range(a, a + LASH_VERTS),
                              key=lambda v: -where[v][1])     # root is on top
                rows = [sorted(rows[i:i + LASH_COLUMNS],
                               key=lambda v: where[v][0])
                        for i in range(0, LASH_VERTS, LASH_COLUMNS)]
                cols = [[world[v] for v in col] for col in zip(*rows)]
                cols.sort(key=lambda c: abs(c[0][0]))
                layers.append([[tuple(p[j] - c[0][j] for j in range(3))
                                for p in c] for c in cols])
            lids.append(layers)
        out.append(lids)
    return out


def build_rig() -> dict[str, Any]:
    """Everything a clip reuses, built once: offsets of skin and tear film for
    every channel, and a mouth that fits this person."""
    person = hc.build_person()
    key = rig_key(person)
    home = hc.CACHE / f"clip-{key}"
    note = home / "rig.json"
    if note.exists():
        return json.loads(note.read_text())
    t0 = time.perf_counter()
    tmp = hc.CACHE / f"clip-{key}.{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    neutral, now, uvs, polys = hc.blend()
    balls = {s: hc.eyeball(now[slice(*hc.EYE_VERTS[s])]) for s in (1, -1)}
    mid = tuple((balls[1][0][a] + balls[-1][0][a]) / 2 for a in range(3))
    world = [hc.to_world(p, mid) for p in now]
    shapes = {}
    for name in FACEKIT:
        other = hc.read_obj(hc.ICT / f"{name}.obj")
        shapes[name] = {i: tuple(b - a for a, b in zip(p, q))
                        for i, (p, q) in enumerate(zip(neutral, other))
                        if p != q}
    twin, worst = mirror_pairs(neutral, range(hc.SKIN_VERTS),
                               range(hc.SKIN_VERTS))
    for s in (1, -1):
        film, miss = mirror_pairs(neutral, range(*hc.TEAR[s][0]),
                                  range(*hc.TEAR[-s][0]))
        twin.update(film)
        worst = max(worst, miss)
    for name, source in MIRRORED.items():
        shapes[name] = {i: (-d[0], d[1], d[2]) for i, j in twin.items()
                        if (d := shapes[source].get(j)) is not None}

    def pushed(i: int, name: str, slim: bool) -> Vec:
        d = shapes[name].get(i)
        if d is None:
            return (0.0, 0.0, 0.0)
        s = SECANT.get(name, 1.0)
        a = world[i]
        b = hc.to_world(tuple(now[i][k] + s * d[k] for k in range(3)), mid)
        if slim:
            a, b = hc.slim_neck(a), hc.slim_neck(b)
        return tuple((b[k] - a[k]) / s for k in range(3))

    # the jaw is one bone: where it takes a point, and how much of that the
    # skin over it does, which FaceKit's own open mouth tells
    arch = {"upper": _tooth_frames(world, UPPER),
            "lower": _tooth_frames(world, LOWER)}
    low = range(LOWER[1][0], LOWER[-2][1])
    push = SECANT["jawOpen"]
    jaw, miss = fit_affine([world[i] for i in low], [
        tuple(world[i][k] + push * pushed(i, "jawOpen", False)[k]
              for k in range(3)) for i in low])
    hinge = min(world[v][1] for v in ANCHOR["ear"]) - _mm(8)
    front = min(f["c"][1] - f["d"] / 2 for f in arch["lower"])

    def carried(pos, share=None):
        """The jaw's channels for points tied to it, wholly or by a share."""
        out = {c: [] for c in ("jawOpen", *JAW)}
        for j, p in enumerate(pos):
            q, w = jaw(p), 1.0 if share is None else share[j]
            way = {"jawOpen": tuple((q[k] - p[k]) / push for k in range(3)),
                   **jaw_moves(p, hinge, front)}
            for c, d in way.items():
                out[c].append(tuple(w * v for v in d))
        return out

    def tied(p: Vec, d: Vec) -> float:
        q = jaw(p)
        go = tuple((q[k] - p[k]) / push for k in range(3))
        far2 = o56._dot(go, go)
        if far2 < _mm(4) ** 2:                  # beside the joint itself
            return 0.0
        return max(0.0, (min(1.0, o56._dot(d, go) / far2) - 0.05) / 0.95)

    # skin
    src = Path(person["home"])
    for name in ("tear_l.mesh", "tear_r.mesh", "canon.bin", "albedo.raw"):
        os.symlink(src / name, tmp / name)
    cloth = dress(src, tmp)
    strips = lash_curves(world, uvs, polys)
    (tmp / "lash.curves").write_bytes(array.array("f", (
        c for a in strips for b in a for k in b for col in k for p in col
        for c in p)).tobytes())
    ids, _, quads, _ = hc._quads(polys[:hc.SKIN_FACES], range(0), None)
    rest = [hc.slim_neck(world[i]) for i in ids]
    fields = {c: [pushed(i, c, True) for i in ids] for c in shapes}
    lips = LipFields([world[i] for i in INNER],
                     [pushed(i, "jawOpen", False) for i in INNER])
    face = FaceFields(world.__getitem__, lips)
    for c in FACE + LIPS:
        fields[c] = [(0.0, 0.0, 0.0)] * len(ids)
    for j, p in enumerate(rest):
        fall = fields["jawOpen"][j][2] / lips.ref
        for c, d in (*lips(p, fall).items(), *face(p).items()):
            fields[c][j] = d
    hold = [tied(world[i], d) for i, d in zip(ids, fields["jawOpen"])]
    fields.update({c: d for c, d in carried(rest, hold).items() if c in JAW})
    none = [(0.0, 0.0, 0.0)] * len(ids)
    skin_stats = _subdivide(tmp, "body_skin", src / "body_skin.mesh", quads, 2,
                            [rest] + [fields.get(c, none) for c in CHANNELS])
    # the socket is wet mucosa, not cheek: hand it the lip's shading
    flag = [(1.0 if i in SOCKET else 0.0, fields["jawOpen"][j][2] / lips.ref,
             0.0) for j, i in enumerate(ids)]
    _subdivide(tmp, "zones", src / "body_skin.mesh", quads, 2, [rest, flag])
    raw = bytearray((src / "body_skin.mesh").read_bytes())
    nv = struct.unpack("<i", raw[:4])[0]
    zone = (tmp / "zones.basis").read_bytes()
    at = 8 + 4 * nv
    n = struct.unpack("<i", zone[at:at + 4])[0]
    zi, zd = array.array("i"), array.array("f")
    zi.frombytes(zone[at + 4:at + 4 + 4 * n])
    zd.frombytes(zone[at + 4 + 4 * n:at + 4 + 16 * n])
    attr = array.array("f")
    attr.frombytes(raw[8 + nv * 32:8 + nv * 48])
    lip_ids = {"upper": [], "lower": []}
    for j, i in enumerate(zi):
        wet = zd[3 * j]
        if 0.02 < attr[4 * i] or 0.0 < wet < 0.9:
            lip_ids["lower" if zd[3 * j + 1] > 0.5 else "upper"].append(i)
        attr[4 * i] = max(attr[4 * i], _smooth(0.2, 0.9, wet))
        attr[4 * i + 3] = wet
    got = set(zi)
    lip_ids["upper"] += [i for i in range(nv)
                         if i not in got and attr[4 * i] > 0.02]
    raw[8 + nv * 32:8 + nv * 48] = attr.tobytes()
    (tmp / "body_skin.mesh").write_bytes(raw)
    (tmp / "zones.basis").unlink()
    # tear film rides on the lids
    for s, (vr, fr) in hc.TEAR.items():
        vi, _, tq, _ = hc._quads(polys[slice(*fr)], range(*vr), None)
        tag = f"tear_{'l' if s > 0 else 'r'}"
        _subdivide(tmp, tag, src / f"{tag}.mesh", tq, 1,
                   [[world[i] for i in vi]] + [
                       [pushed(i, c, False) if c in shapes else (0., 0., 0.)
                        for i in vi] for c in CHANNELS])
    # mouth
    solids = {"teeth_upper": (teeth(arch["upper"], "upper"), {}),
              "gums_upper": (gums(arch["upper"], "upper"), {})}
    for name, make in (("teeth_lower", teeth), ("gums_lower", gums)):
        body = make(arch["lower"], "lower")
        solids[name] = (body, carried(body.pos))
    body, moves, spots = tongue(arch["lower"])
    moves.update(carried(body.pos, [1 - 0.55 * _smooth(0.45, 1.0, q[0])
                                    for q in spots]))
    solids["tongue"] = (body, moves)
    shown = sum(len(b.tris) for b, _ in solids.values())
    for name, make in (("teeth", teeth), ("gums", gums)):      # round 4's row
        solids[f"{name}_upper4"] = (make(arch["upper"], "upper", True), {})
        body = make(arch["lower"], "lower", True)
        solids[f"{name}_lower4"] = (body, carried(body.pos))
    for name, (body, off) in solids.items():
        o56.write_mesh(tmp / f"{name}.mesh", body)
        if off:
            write_basis(tmp / f"{name}.basis", len(body.pos), off)
    facts = {
        "key": key, "home": str(home), "person": person["key"],
        "person_home": person["home"], "eyes": person["eyes"],
        "channels": list(CHANNELS), "skin": skin_stats,
        "lip_ids": lip_ids, "lip_line": [lips.zm, lips.yf, lips.half],
        "lips_rest_apart_mm": round(lips.rest * 1000, 2),
        "jaw_fit_worst_mm": round(miss * 1000, 4),
        "mirror_worst_mm": round(worst * 10, 4),        # FaceKit is in cm
        "anchors_mm": {k: [round(1000 * c, 1) for c in world[v]] for k, v in (
            *((f"{n}_{t}", v) for n, vs in ANCHOR.items()
              for t, v in zip("LR", vs)),
            ("chin", CHIN), ("under_lip", UNDER_LIP), ("nose", SUBNASAL))},
        "lash_mm": {n: [round(1000 * f(sum(math.dist(p, q) for p, q in zip(
            c, c[1:])) for side in strips for k in side[i] for c in k), 2)
            for f in (min, max)] for i, n in enumerate(("upper", "lower"))},
        "cloth": cloth, "arch_mm": {j: [{"kind": f["kind"], "wide": round(f["w"] * 1000, 2),
                         "deep": round(f["d"] * 1000, 2)} for f in fs]
                    for j, fs in arch.items()},
        "mouth_triangles": shown,
        "built_in_s": round(time.perf_counter() - t0, 2)}
    (tmp / "rig.json").write_text(json.dumps(facts))
    shutil.rmtree(home, ignore_errors=True)
    os.replace(tmp, home)
    return facts


# --------------------------------------------------- 6. from sound to timing
WORDS = {"two": "T UW", "answers": "AE N S ER Z", "left": "L EH F T",
         "stop": "S T AA P", "guessing": "G EH S IH NG", "check": "CH EH K",
         "the": "DH AH", "potassium": "P AH T AE S IY AH M",
         "first": "F ER S T", "then": "DH EH N", "pick": "P IH K",
         "your": "Y AO R", "move": "M UW V"}
# what each sound looks like in lipsync's features: loudness 0..1 (top 45 dB),
# share of energy above the vowels, share in the lowest band (or don't care)
_LOOKS = {**{p: (0.92, 0.08, None) for p in lipsync._PHONEME_DUR},
          **{p: (0.80, 0.02, 0.62) for p in ("M", "N", "NG")},
          **{p: (0.42, 0.30, None) for p in ("P", "T", "K")},
          **{p: (0.62, 0.12, None) for p in ("B", "D", "G", "DH", "V")},
          **{p: (0.72, 0.82, 0.0) for p in ("S", "Z")},
          **{p: (0.70, 0.62, 0.0) for p in ("CH", "SH", "JH", "ZH")},
          "UW": (0.80, 0.04, None),        # rounded lips take the top off
          "F": (0.45, 0.50, 0.0), "TH": (0.40, 0.50, 0.0)}


def phrase_spans(frames: Sequence[lipsync.Frame], count: int
                 ) -> list[tuple[float, float]]:
    """Cut at the longest pauses, then let each phrase take in the quiet
    consonants the voicing detector leaves out at its ends."""
    voiced = lipsync.voiced_segments(list(frames))
    gaps = sorted(range(len(voiced) - 1),
                  key=lambda i: voiced[i][1] - voiced[i + 1][0])[:count - 1]
    out, a = [], 0
    for g in sorted(gaps) + [len(voiced) - 1]:
        out.append((voiced[a][0], voiced[g][1]))
        a = g + 1
    peak = max(f.rms for f in frames)
    wide = []
    for k, (a, b) in enumerate(out):
        lo = out[k - 1][1] + 0.03 if k else 0.0
        hi = out[k + 1][0] - 0.03 if k + 1 < len(out) else frames[-1].t
        i, j = (min(range(len(frames)), key=lambda q: abs(frames[q].t - t))
                for t in (a, b))
        while (i > 0 and frames[i - 1].t > max(lo, a - 0.08)
               and frames[i - 1].rms > peak / 90):
            i -= 1
        while (j + 1 < len(frames) and frames[j + 1].t < min(hi, b + 0.08)
               and frames[j + 1].rms > peak / 90):
            j += 1                     # no further: that is room, not speech
        wide.append((frames[i].t, frames[j].t + 0.01))
    return wide


def align(frames: Sequence[lipsync.Frame], phrase: str, span
          ) -> tuple[list[lipsync.Segment], list[tuple[str, float, float]]]:
    """Forced alignment: the cheapest way to cut the span into this phrase's
    sounds, comparing every 10 ms with what the sound should look like."""
    words = [w.strip("?.,").lower() for w in phrase.split()]
    sounds, owner = [], []
    for k, w in enumerate(words):
        for p in WORDS[w].split():
            sounds.append(p)
            owner.append(k)
    rows = [f for f in frames if span[0] <= f.t < span[1]]
    peak = max(f.rms for f in frames)
    seen = [(max(0.0, 1 + 20 * math.log10(f.rms / peak + 1e-6) / 45), f.high,
             f.low) for f in rows]
    weight = [lipsync._PHONEME_DUR.get(p, 0.75) for p in sounds]
    unit = len(rows) / sum(weight)
    n, m = len(rows), len(sounds)
    cost = []
    for p in sounds:
        l, h, b = _LOOKS[p]
        run = [0.0]
        for x in seen:
            c = 3 * (x[0] - l) ** 2 + 4 * (x[1] - h) ** 2
            c += 0.0 if b is None else 1.2 * (x[2] - b) ** 2
            run.append(run[-1] + c)
        cost.append(run)
    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(m + 1)]
    came = [[0] * (n + 1) for _ in range(m + 1)]
    best[0][0] = 0.0
    for i in range(m):
        want = max(3.0, unit * weight[i])
        for d in range(3, min(n, int(3.2 * want) + 4) + 1):
            slow = (0.9 if sounds[i][:1] in "AEIOU" else 1.9) * math.log(
                d / want) ** 2              # vowels stretch, consonants do not
            for a in range(0, n - d + 1):
                if best[i][a] < inf:
                    c = best[i][a] + cost[i][a + d] - cost[i][a] + slow
                    if c < best[i + 1][a + d]:
                        best[i + 1][a + d] = c
                        came[i + 1][a + d] = a
    if best[m][n] == inf:
        raise ValueError(f"cannot fit {phrase!r} into {n} frames")
    cuts = [n]
    for i in range(m, 0, -1):
        cuts.append(came[i][cuts[-1]])
    cuts.reverse()
    t0 = rows[0].t - 0.0
    segs = [lipsync.Segment(lipsync.PHONEME_TO_VISEME[p],
                            round(t0 + 0.01 * a, 4), round(t0 + 0.01 * b, 4),
                            p) for p, a, b in zip(sounds, cuts, cuts[1:])]
    spoken = []
    for k, w in enumerate(words):
        mine = [s for s, o in zip(segs, owner) if o == k]
        spoken.append((w, mine[0].start, mine[-1].end))
    return segs, spoken


def heard(voice: Path = VOICE) -> list[lipsync.Frame]:
    """``lipsync.analyze`` takes 25 s over this line, so its answer is kept
    under the hash of the sound and of the code that listened."""
    h = hashlib.sha256(Path(voice).read_bytes()
                       + Path(lipsync.__file__).read_bytes()).hexdigest()[:16]
    kept = hc.CACHE / f"heard-{h}.json"
    if not kept.exists():
        rows = [asdict(f) for f in lipsync.analyze(lipsync.read_wav(voice))]
        hc.CACHE.mkdir(parents=True, exist_ok=True)
        tmp = kept.with_suffix(f".{os.getpid()}")
        tmp.write_text(json.dumps(rows))
        os.replace(tmp, kept)
    return [lipsync.Frame(**row) for row in json.loads(kept.read_text())]


def take(voice: Path = VOICE) -> dict[str, Any]:
    """The line as timed sounds and words, with lipsync's own curve on top."""
    audio = lipsync.read_wav(voice)
    frames = heard(voice)
    segments, words = [], []
    for phrase, span in zip(LINE, phrase_spans(frames, len(LINE))):
        s, w = align(frames, phrase, span)
        segments += s
        words += w
    curve = lipsync.bake_curve(segments, audio.duration, frames, fps=100.0,
                               attack=0.075, release=0.085, blink=False)
    return {"duration": audio.duration, "segments": segments, "words": words,
            "curve": curve, "loud": loudness(frames)}


# --------------------------------------------------- 7. from timing to a face
VOWEL_TONGUE = 0.92
MOUTH_WIDE = 0.34    # of the spreading field, always on: this mouth is narrow
CROWN_LIFT = 0.42    # an open vowel lifts the upper lip off the upper teeth
# the scan expression holds the lids a little wide; a person talking to a phone
# does not, and the lid then covers the top of the iris
RELAX = {"eyeWide_L": -0.20, "eyeWide_R": -0.17, "eyeSquint_L": 0.10,
         "eyeSquint_R": 0.10}
# This face at rest has low mouth corners and high inner brows: it looked sad
# all through round 1. Somebody helping you looks easy and a little warm.
MOOD = {"mouthSmile_L": 0.38, "mouthSmile_R": 0.32, "cheekSquint_L": 0.14,
        "cheekSquint_R": 0.11, "browInnerUp_L": -0.38, "browInnerUp_R": -0.35,
        "browDown_L": 0.10, "browDown_R": 0.09}
TUCK = 0.30          # of FaceKit's lower-lip roll: the lip lands on the teeth


def _face(f: dict[str, float], seal: float, tuck: float = 0.0
          ) -> dict[str, float]:
    """lipsync's channels on the shapes this face really has. Rounding has no
    FaceKit shape on this disk, so it is the ``pucker`` field; a funnel is a
    pucker with both lips turned out."""
    g = f.get
    jaw = min(JAW_CAP, 0.37 * g("jawOpen", 0.0))
    tuck *= 1 - seal                                 # f and v, not p, b, m
    funnel, open_ = g("mouthFunnel", 0.0), 1 - seal
    wide = (g("mouthStretchLeft", 0.0) + g("mouthStretchRight", 0.0)) / 2
    smile = (g("mouthSmileLeft", 0.0) + g("mouthSmileRight", 0.0)) / 2
    return {
        "jawOpen": jaw, "lipClose": jaw * max(seal, 0.80 * tuck),
        "lipSeal": max(seal, 0.6 * g("mouthClose", 0.0)),
        "mouthPress_L": 0.35 * g("mouthPressLeft", 0.0),
        "mouthPress_R": 0.35 * g("mouthPressRight", 0.0),
        "mouthRollLower": TUCK * tuck,
        "pucker": min(1.0, 0.55 * g("mouthPucker", 0.0) + 0.30 * funnel),
        "stretch": 0.85 * wide, "mouthSmile_L": 0.32 * smile + 0.05 * wide,
        "mouthSmile_R": 0.27 * smile + 0.05 * wide,
        "upperUp": open_ * min(1.0, 0.9 * g("mouthUpperUpLeft", 0.0)
                               + 0.30 * funnel + 0.26 * g("teethUpper", 0.0)
                               + CROWN_LIFT * jaw / JAW_CAP),
        "lowerDown": open_ * min(1.0, 0.60 * g("mouthLowerDownLeft", 0.0)
                                 + 0.25 * funnel + 0.45 * g("teethLower", 0.0)
                                 ) * (1 - tuck),
        "mouthRollUpper": 1.2 * g("mouthRollUpper", 0.0),
        "mouthShrugUpper": 0.45 * g("mouthShrugUpper", 0.0),
        "mouthShrugLower": 0.45 * g("mouthShrugLower", 0.0),
        "jawForward": 0.30 * g("jawForward", 0.0),
        # an open vowel humps the tongue up behind the lower teeth; left lying
        # on the floor of the mouth it is out of sight and the mouth is a hole
        "tongueUp": max(g("tongueHeight", 0.0), VOWEL_TONGUE * jaw / JAW_CAP
                        * open_ * (1 - tuck)),
        "tongueOut": g("tongueOut", 0.0), "tongueBack": g("tongueBack", 0.0)}


def viseme_weights(viseme: str) -> dict[str, float]:
    """The face at the full target of one viseme."""
    return _face(lipsync.VISEME_POSES[viseme], float(viseme == "PP"),
                 float(viseme == "FF"))


def quiet(t: float, segments: Sequence[lipsync.Segment]) -> float:
    """1 in silence. Lips come together before and after the line; between
    phrases they only half do, because that is when air goes in."""
    far = min(max(s.start - t, t - s.end, 0.0) for s in segments)
    ends = t < segments[0].start or t > segments[-1].end
    return _smooth(0.02, 0.16, far) * (0.85 if ends else 0.55)


def held(t: float, segments: Iterable[lipsync.Segment],
         viseme: str = "PP") -> float:
    """1 while the lips of a p, b or m must touch, or an f or v must sit on
    the teeth. The release is quicker than the approach, as a plosive's is;
    the hold never drops under one frame."""
    out = 0.0
    for s in segments:
        if s.viseme != viseme:
            continue
        a, b = s.start, s.end
        if b - a < 0.050:
            a, b = (a + b) / 2 - 0.025, (a + b) / 2 + 0.025
        gone = 0.050 if viseme == "PP" else 0.095
        out = max(out, _smooth(a - 0.065, a, t)
                  * (1 - _smooth(b, b + gone, t)))
    return out


BLINKS = (1.02, 2.27, 4.16)               # in the pauses, where people blink
PARTIAL = ((3.46, 0.42), (5.20, 0.34))    # lids that dip on a beat: when, depth


def lid(t: float, side: int) -> float:
    """Closure of one lid by blinking. Down in about 85 ms, shut for 45, up in
    190; a partial one is quicker and never shuts. The right eye runs a few
    milliseconds late, opens a little slower and dips a little less."""
    late, slow, less = (0.0, 1.0, 1.0) if side > 0 else (0.009, 1.08, 0.86)
    out = 0.0
    for t0, deep in (*((b, 1.0) for b in BLINKS), *PARTIAL):
        down, hold, up = ((0.085, 0.130, 0.190) if deep == 1.0
                          else (0.060, 0.072, 0.150))
        x = t - t0 - late
        out = max(out, (deep if deep == 1.0 else deep * less)
                  * _smooth(0.0, down, x)
                  * (1 - _smooth(hold, hold + up * slow, x)))
    return out


def blink_weights(left: float, right: float) -> dict[str, float]:
    """The resting face holds the eyes a little wide; a blink lets go of it."""
    e = hc.EXPRESSION
    return {"eyeBlink_L": left, "eyeBlink_R": right,
            "eyeWide_L": -e["eyeWide_L"] * left,
            "eyeWide_R": -e["eyeWide_R"] * right,
            "eyeSquint_L": 0.10 * left, "eyeSquint_R": 0.10 * right,
            "browDown_L": 0.05 * left, "browDown_R": 0.05 * right}


BREATH_MM = 3.6           # collarbones between empty and full
# word: brows up inner, up outer, down; nod in degrees (down is positive)
STRESS = {"answers": (0.22, 0.16, 0.0, 0.7), "left": (0.42, 0.34, 0.0, -1.0),
          "stop": (0.0, 0.0, 0.42, 1.9), "guessing": (0.0, 0.0, 0.25, 0.7),
          "check": (0.18, 0.14, 0.0, 0.8),
          "potassium": (0.36, 0.28, 0.0, 1.3), "pick": (0.12, 0.10, 0.0, 0.5),
          "move": (0.24, 0.18, 0.0, 1.5)}


def _drift(t: float, seed: int, rates=(0.23, 0.47, 0.91)) -> float:
    """Smooth wandering, about -1..1, the same every time."""
    r = random.Random(seed)
    return sum(math.sin(2 * math.pi * (f * t + r.random())) / (1 + i)
               for i, f in enumerate(rates)) / 1.6


# Where he stops looking at you, and why: name -> (from, to, degrees to his left
# and up of the lens). Everywhere else the gaze keeps within 1.2 degrees.
THINK = {"weighing the two answers": (0.86, 1.46, (3.7, 2.3)),
         "finding the next words": (2.03, 2.50, (-2.4, -3.0))}
THINK_LIMIT_DEG = 5.0


def thinking(t: float) -> str | None:
    """The name of the think pause ``t`` falls into, if any."""
    return next((n for n, (a, b, _) in THINK.items() if a <= t <= b), None)


def _saccades(duration: float) -> list[tuple[float, float, float]]:
    """When the eyes jump and where to, degrees to his left and up of the
    lens: small ones round it, away and back in every think pause."""
    r = random.Random(56)
    out, t = [(0.0, 0.0, 0.0)], 0.35
    while t < duration:
        home = r.random() < 0.45                 # back to the lens, often
        x = 0.0 if home else max(-.75, min(.75, r.gauss(0, 0.62)))
        y = 0.0 if home else max(-.50, min(.50, r.gauss(0, 0.40)))
        if not any(a - 0.15 < t < b + 0.10 for a, b, _ in THINK.values()):
            out.append((t, x, y))
        t += r.uniform(0.28, 0.95)
    for a, b, (x, y) in THINK.values():
        out += [(a + 0.04, x, y), (b - 0.12, 0.0, 0.0)]
        if b - a > 0.55:                         # he looks about up there
            out.append((a + 0.26, 0.90 * x, y - 0.35))
    return sorted(out)


def gaze(t: float, jumps: Sequence[tuple[float, float, float]]
         ) -> tuple[float, float]:
    """Degrees to his left and up of the lens. A jump lasts longer the wider
    it is, shoots a little past and creeps back; between two the eye drifts."""
    t = max(0.0, t)
    j = max(k for k, q in enumerate(jumps) if q[0] <= t)
    p, q = jumps[max(0, j - 1)], jumps[j]
    x, last = t - q[0], 0.021 + 0.0022 * math.dist(p[1:], q[1:])
    k = _smooth(0.0, last, x) + 0.08 * _smooth(0.5 * last, last, x) * (
        1 - _smooth(last, last + 0.075, x))
    return tuple(p[n] + (q[n] - p[n]) * k          # type: ignore[return-value]
                 + 0.045 * _drift(t, 20 + n, (0.6, 1.7, 3.1)) for n in (1, 2))


def lid_follow(t: float, jumps) -> float:
    """How far the upper lid goes with the eye, in blinks: over zero it comes
    down, under zero it opens. It starts late and lands softly. One degree is
    0.24 mm of lid here, and a blink is 8.9."""
    return -0.027 * sum(gaze(t - 0.035 - d, jumps)[1]
                        for d in (0.0, 0.02, 0.04)) / 3


def head_follow(t: float, jumps) -> tuple[float, float]:
    """The head goes a fifth of the way after the eyes, a sixth of a second
    behind them. Degrees to his left and up."""
    past = [gaze(t - 0.06 - 0.04 * k, jumps) for k in range(7)]
    return tuple(0.22 * sum(g[n] for g in past) / 7        # type: ignore
                 for n in (0, 1))


# --------- why a face moves: air, pressure, loudness and what he means by it
# How he means each phrase of LINE, and what that does to a channel: his left,
# his right. Never the same on both sides, and not always more on one of them.
MEANS = ("ask", "warn", "teach", "cheer")
TONE: dict[str, dict[str, tuple[float, float]]] = {
    "ask": {"browOuterUp": (0.13, 0.06), "browInnerUp": (0.09, 0.07),
            "eyeWide": (0.07, 0.04), "mouthSmile": (0.03, 0.01)},
    "warn": {"browDown": (0.09, 0.05), "eyeSquint": (0.07, 0.05),
             "mouthSmile": (-0.17, -0.12)},
    "teach": {"browInnerUp": (0.05, 0.08), "browOuterUp": (0.02, 0.06),
              "mouthSmile": (-0.04, -0.06)},
    "cheer": {"browOuterUp": (0.05, 0.08), "mouthSmile": (0.15, 0.11)}}
THRUST = {"stop": 1.0, "check": 0.8, "potassium": 0.4, "move": 0.9}
SNEER = "guessing"


def phrases(got: dict[str, Any]) -> list[tuple[float, float, str]]:
    """First sound, last sound and meaning of every phrase of ``LINE``."""
    out, k = [], 0
    for text, means in zip(LINE, MEANS):
        n = len(text.split())
        out.append((got["words"][k][1], got["words"][k + n - 1][2], means))
        k += n
    return out


def lungs(t: float, spans: Sequence[tuple[float, float, str]]) -> float:
    """How full he is, 0..1: in through the pauses, the deeper the longer the
    pause, and out along the phrases."""
    first, last = spans[0], spans[-1]
    keys = [(first[0] - 0.45, 0.30), (first[0] - 0.02, 0.78)]
    for (a, b, _), nxt in zip(spans, [*(s[0] for s in spans[1:]),
                                      last[1] + 0.9]):
        low = max(0.10, keys[-1][1] - 0.50 * min(1.0, (b - a) / 1.1))
        keys += [(b, low), (nxt, min(1.0, low + 0.20 + 1.1 * (nxt - b)))]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t <= b:
            return x + (y - x) * _smooth(a, b, t)
    return keys[-1][1]


def inhale(t: float, spans) -> float:
    """Air going in, 0..1, over an eighth of a second and a little ahead: the
    nose opens for a breath before it comes. A snatched one is fastest."""
    slope = (lungs(t + 0.08, spans) - lungs(t - 0.04, spans)) / 0.12
    return max(0.0, min(1.0, slope / 3.0))


def pause(t: float, spans) -> float:
    """1 in the middle of a silence between two phrases, less in a short one."""
    out = 0.0
    for (_, a, _), (b, _, _) in zip(spans, spans[1:]):
        out = max(out, min(1.0, (b - a) / 0.25) * _smooth(a - 0.02, a + 0.10, t)
                  * (1 - _smooth(b - 0.08, b + 0.04, t)))
    return out


def burst(t: float, segments: Iterable[lipsync.Segment]) -> float:
    """Air behind the lips of a p or b: it builds while they are shut and is
    gone 90 ms after they part. An m lets it out through the nose."""
    out = 0.0
    for s in segments:
        if s.phoneme in ("P", "B"):
            out = max(out, _smooth(s.start - 0.02, s.end, t)
                      * (1 - _smooth(s.end + 0.015, s.end + 0.10, t)))
    return out


def on_word(t: float, span: tuple[float, float], late: float = 0.0) -> float:
    s, e = span
    return _smooth(s - 0.10 + late, s + 0.08 + late, t) * (
        1 - _smooth(e + late, e + 0.28 + late, t))


def _sides(word: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Strength and delay of the left and the right brow for one stress: one
    leads, by 15 to 45 ms and up to a third, and it is not always the same."""
    r = random.Random("brow-" + word)
    less, late = r.uniform(0.66, 0.92), r.uniform(0.015, 0.045)
    lead, trail = (1.0, 0.0), (less, late)
    return (lead, trail) if r.random() < 0.6 else (trail, lead)


def _tonus(t: float, seed: int, most: float) -> float:
    """0..most: a muscle is never quite still, and no two go together."""
    return most * (0.5 + 0.5 * _drift(t, seed, (0.31, 0.73, 1.37)))


def _muscles(w: dict[str, float], t: float, got: dict[str, Any],
             spans, jumps, f: dict[str, float], hush: float) -> None:
    """Add everything round 3 brought to the weights of one moment. ``f`` is
    lipsync's own curve. What lifts the upper lip lets go for a seal."""
    segs = got["segments"]
    words = {name: (s, e) for name, s, e in reversed(got["words"])}
    loud = got["loud"][min(len(got["loud"]) - 1, int(t * 100))]
    press = sum(held(t + d, segs) for d in (-.06, -.03, 0., .03, .06)) / 5
    free = (1 - held(t, segs)) * (1 - hush)
    rest, puff, flow = pause(t, spans), burst(t, segs), inhale(t, spans)
    away = _smooth(0.5, 3.0, math.hypot(*gaze(t - 0.05, jumps)))
    open_ = w["jawOpen"] / JAW_CAP
    vowel = max(f["mouthSmileLeft"], 0.5 * f["mouthStretchLeft"]) * free
    for side, tag in enumerate(("_L", "_R")):
        late = 0.05 * side
        own = 100 * (side + 1)                     # each side drifts by itself

        def add(name, v):
            w[name + tag] += v
        for (a, b, means) in spans:
            k = _smooth(a - 0.24 + late, a + 0.10 + late, t) * (
                1 - _smooth(b + 0.02 + late, b + 0.40 + late, t))
            for name, both in TONE[means].items():
                add(name, both[side] * k)
        add("browInnerUp", _tonus(t, own + 1, 0.07) + (0.08, 0.05)[side] * loud)
        add("browOuterUp", _tonus(t, own + 2, 0.06) + (0.03, 0.06)[side] * loud
            + (0.10, 0.02)[side] * away)
        add("browDown", _tonus(t, own + 3, 0.05) + (0.03, 0.06)[side] * away)
        add("eyeSquint", _tonus(t, own + 4, 0.04))
        blink, follow = w["eyeBlink" + tag], lid_follow(t, jumps)
        add("eyeBlink", (1 - min(1.0, blink)) * (
            max(0.0, follow) + _tonus(t, own + 5, 0.02)))
        add("eyeWide", (1 - blink) * (3.3 * max(0.0, -follow)
                                      + _tonus(t, own + 6, 0.05)))
        add("mouthSmile", (0.07, 0.05)[side] * vowel - 0.05 * rest
            + _tonus(t, own + 7, 0.04))
        smile = w["mouthSmile" + tag]
        # a smile, not the lips alone: cheek, lower lid, dimple and fold follow
        add("cheekSquint", 0.55 * (smile - MOOD["mouthSmile" + tag])
            + (0.10, 0.08)[side] * vowel + _tonus(t, own + 8, 0.03))
        add("eyeSquint", 0.22 * (smile - MOOD["mouthSmile" + tag]))
        on = words[SNEER]
        curl = free * _smooth(on[0] - 0.02 + late, on[0] + 0.12 + late, t) * (
            1 - _smooth(on[1] - 0.12, on[1] + 0.08, t))
        add("noseSneer", (0.16, 0.09)[side] * curl
            + free * (0.02 * loud + _tonus(t, own + 9, 0.02)))
        add("nostrilFlare", (0.50, 0.42)[side] * flow + 0.05 * loud
            + 0.10 * curl + _tonus(t, own + 10, 0.05))
        # full cheeks behind a p; an oo sucks them in
        add("cheekPuff", (0.27, 0.21)[side] * puff - 0.08 * w["pucker"]
            + _tonus(t, own + 11, 0.03))
        add("dimple", 0.75 * max(0.0, smile - 0.27) + 0.07 * press
            + _tonus(t, own + 12, 0.03))
        add("nasolabial", 0.90 * max(0.0, smile - 0.27)
            + 1.4 * w["noseSneer" + tag] + _tonus(t, own + 13, 0.03))
        add("mouthFrown", (0.21, 0.15)[side] * rest
            + _tonus(t, own + 14, 0.03))
        add("mouthPress", (0.05, 0.03)[side] * press
            + _tonus(t, own + 15, 0.03) * hush)
    # the mouth goes to one side while he weighs something, and wanders a bit
    aside = 0.045 * _drift(t, 34, (0.4, 0.9, 1.7)) * (0.4 + 0.6 * loud) \
        + 0.045 * away
    w["mouthLeft"] += max(0.0, aside)
    w["mouthRight"] += max(0.0, -aside)
    # no jaw opens straight; it comes forward for weight and for an s, but only
    # as far as it is open, or the lower incisors would run into the upper
    sway = _drift(t, 33, (0.45, 1.1, 2.1)) * (0.05 + 0.13 * open_)
    w["jawLeft"] += max(0.0, sway)
    w["jawRight"] += max(0.0, -sway)
    weight = max(v * on_word(t, words[name]) for name, v in THRUST.items())
    hiss = max((_smooth(s.start - .05, s.start + .02, t)
                * (1 - _smooth(s.end - .02, s.end + .06, t))
                for s in segs if s.viseme == "SS"), default=0.0)
    w["jawForward"] += (0.24 * weight + 0.05 * hiss) * _smooth(
        0.01, 0.07, w["jawOpen"]) + _tonus(t, 35, 0.02)
    w["chinRaise"] += 0.44 * press + 0.12 * rest + 0.10 * hush \
        + _tonus(t, 36, 0.04) * (1 - open_)
    w["mouthShrugLower"] += 0.16 * press + 0.12 * rest + 0.06 * away \
        + _tonus(t, 37, 0.03)
    w["mouthShrugUpper"] += 0.10 * press + 0.14 * rest + _tonus(t, 38, 0.03)
    w["mouthRollUpper"] += 0.10 * press + 0.08 * hush + _tonus(t, 39, 0.02)


def loudness(frames: Sequence[lipsync.Frame]) -> list[float]:
    """0..1 over the top 30 dB, one value every 10 ms, smoothed over 90."""
    peak = max(f.rms for f in frames)
    raw = [max(0.0, 1 + 20 * math.log10(f.rms / peak + 1e-6) / 30)
           for f in frames]
    out = []
    for i in range(len(raw)):
        near = raw[max(0, i - 4):i + 5]
        out.append(sum(near) / len(near))
    return out


def _curve_at(curve, t: float) -> dict[str, float]:
    """lipsync's own channels at any moment."""
    x = max(0.0, min(t * curve.fps, len(curve.frames) - 1.001))
    a, b = curve.frames[int(x)], curve.frames[int(x) + 1]
    return {c: a[c] + (b[c] - a[c]) * (x - int(x)) for c in a}


# ------------------------------------------ round 4: what follows a movement
LEAD_S = 0.065            # his left leads a smile; the right side comes after
HARD = (0.55, 1.0, 0.70)  # how hard he squeezes each of BLINKS
OPEN4 = {"eyeWide_L": 0.16, "eyeWide_R": 0.14, "browDown_L": -0.06,
         "browDown_R": -0.05}      # the round 3 lids hung over the iris
FOLDS = ("forehead", "frown", "crow_L", "crow_R", "nasolabial_L",
         "nasolabial_R", "chin", "under_eye")      # order of WR in skin2.h


def wander(t: float, seed: int, rate: float) -> float:
    """-1..1 through values drawn one by one, so it has no period at all."""
    k = math.floor(t * rate)

    def at(n):
        return random.Random(f"wander-{seed}-{n}").uniform(-1, 1)
    return at(k) + (at(k + 1) - at(k)) * _smooth(0.0, 1.0, t * rate - k)


def corrected(jumps: Sequence[tuple[float, float, float]]
              ) -> list[tuple[float, float, float]]:
    """A wide jump misses: it lands a few per cent off and a second, small one
    puts it right 130 ms later. Long looks get tiny jumps of their own."""
    r, out = random.Random(404), [jumps[0]]
    for n, (p, q) in enumerate(zip(jumps, jumps[1:])):
        end = jumps[n + 2][0] if n + 2 < len(jumps) else q[0] + 9.0
        far = math.dist(p[1:], q[1:])
        if far > 1.0 and end - q[0] > 0.20:
            miss = r.choice((-0.07, 0.05, 0.06))
            out.append((q[0], *(b + miss * (b - a) for a, b in
                                zip(p[1:], q[1:]))))
            out.append((q[0] + 0.13, q[1], q[2]))
        else:
            out.append(q)
        if 0.45 < end - q[0] < 9.0:
            out.append((q[0] + r.uniform(0.24, 0.36),
                        q[1] + r.uniform(-0.16, 0.16),
                        q[2] + r.uniform(-0.12, 0.12)))
    return out


def settle_lag(drive, t: float, hz: float = 6.5, damp: float = 0.32,
               step: float = 1 / 240) -> float:
    """Where flesh hung on ``drive`` by a soft spring stands against it now:
    it is late, swings past and comes to rest within a few tenths."""
    w, x, v = 2 * math.pi * hz, 0.0, 0.0
    n = int(0.6 / step)
    x = drive(t - n * step)
    for k in range(n, 0, -1):
        v += step * (w * w * (drive(t - (k - 1) * step) - x)
                     - 2 * damp * w * v)
        x += step * v
    return x - drive(t)


def wet_window(got: dict[str, Any], spans) -> tuple[float, float] | None:
    """The longest silence after a phrase, if there is time in it to press
    the lips together, wet them and swallow."""
    end = got["duration"]
    gaps = [(b[0] - a[1], a[1], b[0]) for a, b in zip(spans, spans[1:])]
    gaps.append((end - spans[-1][1], spans[-1][1], end))
    long, a, b = max(gaps)
    return (a + 0.06, min(b - 0.10, a + 0.62)) if long >= 0.34 else None


def folds(w: dict[str, float]) -> tuple[float, ...]:
    """How hard each fold of the skin is pulled, 0..1, from the muscles that
    pull it. The kernel deepens its lines by this (``lines4``)."""
    def g(c, tag=None):
        return w[c + tag] if tag else (w[c + "_L"] + w[c + "_R"]) / 2
    rise = g("browInnerUp") - (MOOD["browInnerUp_L"]
                               + MOOD["browInnerUp_R"]) / 2 + g("browOuterUp")
    out = [rise / 0.75, (g("browDown") + 0.3 * g("eyeSquint")) / 0.55]
    out += [0.9 * w["cheekSquint" + s] + 0.8 * w["eyeSquint" + s]
            + 0.35 * w["eyeBlink" + s] for s in ("_L", "_R")]
    out += [0.75 * w["mouthSmile" + s] + 1.3 * w["noseSneer" + s]
            + 0.12 * w["stretch"] - 0.3 * w["pucker"] for s in ("_L", "_R")]
    out += [1.7 * w["chinRaise"], 1.1 * g("eyeSquint")
            + 0.9 * g("cheekSquint") + 0.2 * g("eyeBlink")]
    return tuple(round(max(0.0, min(1.0, v)), 4) for v in out)


def _alive(now: dict[str, Any], before: dict[str, Any], got: dict[str, Any],
           spans) -> dict[str, Any]:
    """Round 4 on top of one moment: ``before`` is the same take ``LEAD_S``
    earlier. Nothing here may part lips that touch."""
    t, w, segs = now["t"], now["w"], got["segments"]
    curve = got["curve"]
    shut = max(now["seal"], quiet(t, segs))
    free = 1 - shut
    # one side leads a smile, and what hangs on it follows on that side
    for c in ("mouthSmile", "cheekSquint", "dimple", "nasolabial"):
        w[c + "_R"] = 0.90 * before["w"][c + "_R"]
    # flesh lands after the bone: jaw and cheeks swing once and settle
    def jaw(s):
        return min(JAW_CAP, 0.37 * _curve_at(curve, s)["jawOpen"]) * (
            1 - held(s, segs))
    swing = settle_lag(jaw, t)
    w["jawOpen"] = max(0.0, min(JAW_CAP, w["jawOpen"] + 0.30 * free * swing))
    w["lipClose"] = min(w["lipClose"], w["jawOpen"]) if free > 0.5 else max(
        w["lipClose"], w["jawOpen"] * shut)
    puff = settle_lag(lambda s: burst(s, segs), t, 8.0, 0.28)
    for tag, k in (("_L", 0.16), ("_R", 0.11)):
        w["cheekPuff" + tag] += k * puff + 0.55 * k * swing
        w["nasolabial" + tag] = 0.45 * w["nasolabial" + tag]   # shaded now
    # a hard blink is a squeeze, and one eye squeezes more, and longer
    for t0, hard in zip(BLINKS, HARD):
        for tag, k, late in (("_L", 1.0, 0.0), ("_R", 0.55, 0.022)):
            x = t - t0 - late
            s = hard * k * _smooth(0.03, 0.10, x) * (
                1 - _smooth(0.14, 0.36 + 0.06 * hard, x))
            w["eyeSquint" + tag] += 0.30 * s
            w["cheekSquint" + tag] += 0.16 * s
            w["browDown" + tag] += 0.12 * s
            w["noseSneer" + tag] += 0.03 * s * free
    for c, v in OPEN4.items():
        w[c] += v * (1 - min(1.0, max(0.0, w["eyeBlink" + c[-2:]])))
    # the brow gives a word away before it comes
    for word, s, _ in got["words"]:
        if word in STRESS:
            r = random.Random("twitch-" + word)
            x = t - (s - r.uniform(0.15, 0.21))
            k = _smooth(-0.045, 0.0, x) * (1 - _smooth(0.015, 0.075, x))
            one, other = ("_L", "_R") if r.random() < 0.55 else ("_R", "_L")
            w["browOuterUp" + one] += 0.13 * k
            w["browInnerUp" + one] += 0.08 * k
            w["browInnerUp" + other] += 0.03 * k
    # the deeper the breath, the wider the nose
    deep = sum(inhale(t + d, spans) * lungs(t + d + 0.14, spans)
               for d in (-0.06, -0.03, 0.0, 0.03, 0.06)) / 5     # no pop
    w["nostrilFlare_L"] += 0.15 * deep
    w["nostrilFlare_R"] += 0.11 * deep
    wet = wet_window(got, spans)
    if wet:
        a, b = wet
        k = _smooth(a, a + 0.12, t) * (1 - _smooth(b - 0.16, b, t))
        # a press, the red of both lips turned in and wetted, then a swallow
        w["lipSeal"] = max(w["lipSeal"], k)
        w["lipClose"] = max(w["lipClose"], w["jawOpen"] * k)
        for c in ("upperUp", "lowerDown"):
            w[c] *= 1 - k
        w["mouthRollLower"] += 0.20 * k
        w["mouthRollUpper"] += 0.26 * k
        w["mouthPress_L"] += 0.12 * k
        w["mouthPress_R"] += 0.07 * k
        gulp = _smooth(a + 0.16, a + 0.28, t) * (1 - _smooth(b - .10, b, t))
        w["chinRaise"] += 0.22 * gulp
        w["tongueBack"] += 0.5 * gulp
    tilt = (0.30 * wander(t, 1, 1.3) + 0.11 * wander(t, 2, 3.7),
            0.26 * wander(t, 3, 1.1) + 0.09 * wander(t, 4, 3.1),
            0.42 * wander(t, 5, 0.9) + 0.13 * wander(t, 6, 3.4))
    now["turn"] = tuple(a + math.radians(d) for a, d in zip(now["turn"], tilt))
    now["folds"] = folds(w)
    return now


def performance(got: dict[str, Any], fps: float, count: int | None = None,
                *, life: int = 0) -> list[dict[str, Any]]:
    """Every frame of the take: channel weights, head, eyes, breath, hands.
    ``life``: 0 is round 3's acting, 1 adds what follows a movement."""
    count = count or int(got["duration"] * fps + 1e-6) + 1
    if not life:
        return _acted(got, [i / fps for i in range(count)],
                      _saccades(got["duration"]))
    jumps, spans = corrected(_saccades(got["duration"])), phrases(got)
    now = _acted(got, [i / fps for i in range(count)], jumps)
    before = _acted(got, [max(0.0, i / fps - LEAD_S) for i in range(count)],
                    jumps)
    out = [_alive(a, b, got, spans) for a, b in zip(now, before)]
    if life >= 2:   # round 5: expressions read subtle; lift the acting
        # muscles 18% about their mood baseline, never jaw/lips/seal/blink
        base = {**MOOD, "cheekSquint_L": 0.14, "cheekSquint_R": 0.11}
        for f in out:
            for c in ("browInnerUp", "browOuterUp", "browDown", "cheekSquint",
                      "noseSneer", "nostrilFlare", "dimple", "chinRaise",
                      "mouthSmile", "eyeSquint"):
                for tag in ("_L", "_R"):
                    k = c + tag
                    if k in f["w"]:
                        f["w"][k] = max(-0.6, min(1.0, base.get(k, 0.0)
                            + 1.18 * (f["w"][k] - base.get(k, 0.0))))
            f["folds"] = folds(f["w"])
    return out


def _acted(got: dict[str, Any], times: Sequence[float], jumps
           ) -> list[dict[str, Any]]:
    curve, segs, spans = got["curve"], got["segments"], phrases(got)
    out = []
    for i, t in enumerate(times):
        f = _curve_at(curve, t)
        seal, hush = held(t, segs), quiet(t, segs)
        w = dict.fromkeys(CHANNELS, 0.0)
        w.update(_face(f, seal, held(t, segs, "FF")))
        w["lipSeal"] = max(w["lipSeal"], hush)
        w["lipClose"] = max(w["lipClose"], w["jawOpen"] * hush)
        for c in ("upperUp", "lowerDown", "stretch"):
            w[c] *= 1 - hush
        l, r = lid(t, 1), lid(t, -1)
        for c, v in blink_weights(l, r).items():
            w[c] += v
        for c, v in RELAX.items():
            w[c] += v * (1 - (l if c.endswith("_L") else r))
        for c, v in MOOD.items():
            w[c] += v * (1 - 0.5 * w["pucker"] * c.startswith("mouth"))
        w["stretch"] += MOUTH_WIDE * (1 - 0.8 * w["pucker"])
        nod, scowl = 0.0, {"_L": 0.0, "_R": 0.0}
        for word, s, e in got["words"]:
            if word not in STRESS:
                continue
            iu, ou, dn, deg = STRESS[word]
            for tag, (much, late) in zip(("_L", "_R"), _sides(word)):
                k = much * on_word(t, (s, e), late)
                w["browInnerUp" + tag] += iu * k
                w["browOuterUp" + tag] += ou * k
                scowl[tag] = max(scowl[tag], dn * k)    # one frown, not two
                w["eyeWide" + tag] += 0.25 * iu * k
            nod += deg * _smooth(s - 0.06, s + 0.12, t) * (
                1 - _smooth(s + 0.16, e + 0.42, t))
        for tag, v in scowl.items():
            w["browDown" + tag] += v
            w["eyeSquint" + tag] += 0.4 * v
        _muscles(w, t, got, spans, jumps, f, hush)
        eyes = tuple(round(v, 5) for v in gaze(t, jumps))
        aside, up = head_follow(t, jumps)
        ask, _, _, cheer = (
            _smooth(a - 0.24, a + 0.20, t) * (1 - _smooth(b, b + 0.5, t))
            for a, b, _ in spans)
        loud = got["loud"][min(len(got["loud"]) - 1, int(t * 100))]
        # degrees. Over zero: chin down, crown to his left, nose to his left
        turn = tuple(map(math.radians, (
            nod - up + 0.55 * _drift(t, 1) + 0.45 * loud
            - 0.5 * inhale(t, spans),
            0.50 * _drift(t, 2) + 1.4 * ask - 0.8 * cheer - 0.12 * aside,
            1.15 * _drift(t, 3) + aside)))
        full = lungs(t, spans)
        out.append({
            "i": i, "t": round(t, 5), "w": w, "seal": seal, "turn": turn,
            "shift": tuple(_mm(v) for v in (
                0.8 * _drift(t, 4), 1.0 * _drift(t, 5) - 0.7 * nod,
                0.4 * _drift(t, 6) + 0.6 * full)),
            "gaze_deg": eyes, "breath": _mm(BREATH_MM) * full,
            "hand": tuple(_mm(v) for v in (
                1.5 * _drift(t, 7, (0.31, 0.83, 1.9)),
                1.1 * _drift(t, 8, (0.29, 0.77, 1.7)),
                0.8 * _drift(t, 9, (0.37, 0.95, 2.1)),
                0.8 * _drift(t, 10, (0.33, 0.87, 2.3))))})
    return out


# ------------------------------------------------------ 8. talking to the kernel
@dataclass(frozen=True)
class Stage:
    """Where the lens and the lamps stand, and how the kernel shades.
    ``box`` and ``spp``: the finer window over the mouth, as shares of the
    frame (x, y, wide, high), and its samples per pixel. ``kappa_deg``: how
    far each eye's optical axis is turned out from the line of sight."""
    camera: Camera
    lights: tuple[Softbox, ...]
    room: dict[str, Any]
    box: tuple[float, float, float, float]
    spp: int
    kappa_deg: float = 1.0
    options: dict[str, Any] = field(default_factory=dict)
    row: str = ""         # which teeth and gums of the rig: "4" is round 4's


# the part of the frame people watch while somebody talks
WINDOW = {"box": (156 / 432, 300 / 540, 112 / 432, 70 / 540), "spp": 8}
ROUND1 = Stage(replace(hc.CAMERAS["portrait"], aperture=hc.PORTRAIT_APERTURE),
               (hc.OCTA,), hc.ROOMS["loft"], WINDOW["box"], WINDOW["spp"])
# A phone at arm's length on its 2x lens: 72 cm from the eyes, level with them.
# A real window to the left models the face and stands in both corneas; a lamp
# behind the right shoulder draws the edge of hair and cloth; the desk throws a
# little light up under the chin and into the mouth; the room is only fill.
PHONE = Camera((0.055, -0.870, 1.606), (0.004, -0.100, 1.589), 0.232, 0.0042,
               (0.0, -0.146, 1.622), gaze=(0.055, -0.870, 1.594))
PANE = Softbox("window", (-0.50, -1.08, 1.86), (0.36, 0.50),
               (1.0, 0.925, 0.845), 3.70, (0.0, -0.10, 1.60))
RIM = Softbox("rim", (0.50, 0.95, 2.02), (0.30, 0.60), (0.62, 0.82, 1.0),
              0.40, (0.0, -0.02, 1.60))
DESK = Softbox("desk", (0.16, -0.70, 1.16), (0.50, 0.34), (1.0, 0.95, 0.89),
               0.62, (0.0, -0.11, 1.55))
ROUND2 = Stage(PHONE, (PANE, RIM, DESK),
               {**hc.ROOMS["loft"], "env_irradiance": 0.58},
               (0.345, 0.555, 0.290, 0.150), 16, 0.0, {
    # light: bars in the window, mostly aimed samples, a cooler falling wall
    "boxpane": 0.07, "boxsoft": 0.015, "env_share": 0.30, "depth": 7,
    "sheen_grid": 7, "hue_rel": 1,
    "wall_tint": (0.72, 0.90, 1.10), "wall_fall": 1.5, "wall_glow": 5.0,
    "wall_at": (0.12, 0.20, 0.04), "exposure": 1.46,
    # hair: up and across, ragged edge, clippered sides, locks that differ
    "fringe_sweep": 1.0, "edge_rag": 0.50, "edge_gap": 0.26, "side_fade": 1.0,
    "wisps": 600, "edge_hairs": 500, "scalp_rgb": (0.27, 0.185, 0.145),
    "scalp_soft": 0.62, "lock_sheen": 0.85, "flyaway": 1.8,
    "crop_top_mm": 34, "hair_melanin": 2.0, "hair_spp": 6,
    # eyes
    "iris_in": (0.30, 0.150, 0.055), "iris_out": (0.150, 0.100, 0.055),
    "limbal": 0.80, "iris_fibre": 0.75, "eye_ao_mm": 1.5,
    "sclera_tint": (0.86, 0.80, 0.78), "lash_strips": 1, "lash_lift_deg": 30,
    # lips and cloth
    "lip_tone": (0.400, 0.150, 0.130), "lip_mix": 0.80, "lip_edge": 0.16,
    "rib_cavity": 0.55, "stitch": 0.7, "heather": 0.16,
    "tongue": (1.75, 1.75, 1.70), "cloth": (0.066, 0.086, 0.118),
    "cloth_bump": 4.5e-4, "cloth_maps": 1, "cloth_photo": 0.9,
    # one neighbour each way: OIDN alone is steadier than round 1 was after
    # seven pictures, so more would only smear what moves
    "time_r": 1})
# Round 2's hairline was dotted and its sides were one dark mass. The edge now
# thins out through the crop itself, with a third of the loose hairs in front of
# it; the sides are clipped shorter, let more scalp through and are paler.
ROUND3 = replace(ROUND2, options={
    **ROUND2.options, "edge_hairs": 220, "wisps": 120, "edge_rag": 0.34,
    "edge_gap": 0.20, "crop_side_mm": 4.6, "side_fade": 1.25,
    "hair_melanin": 1.7, "scalp_soft": 0.72,
    "scalp_rgb": (0.31, 0.215, 0.170), "hair_spp": 8})
# Round 3 still read as a render: a black cap with one edge, glassy dark eyes,
# one row of equal bright teeth in a black hole, burgundy lips.
# A blue lamp on brown hair is green; this rim is nearly white.
RIM4 = replace(RIM, colour=(1.0, 0.86, 0.84), irradiance=0.30)
ROUND4 = replace(ROUND3, lights=(PANE, RIM4, DESK), row="4", options={
    **ROUND3.options, "boxsoft": 0.05, "boxpane": 0.05,
    # hair: fewer, in locks that stand apart, brown to the tip, corners that
    # differ, loose hairs against the wall
    "hairs": 90000, "hair_melanin": 1.5, "root_tip": 0.40, "lock_sheen": 1.0,
    "lock_spread": 0.35, "crop_lock": 0.76, "crop_mess": 1.0, "recede": 0.27,
    "hair_tint": (0.88, 1.03, 1.0),
    "edge_rag": 0.46, "edge_gap": 0.30, "edge_hairs": 520, "wisps": 260,
    "loose_hairs": 340, "flyaway": 2.6, "scalp_rgb": (0.36, 0.245, 0.190),
    "scalp_soft": 0.60, "crop_side_mm": 4.0, "side_fade": 1.35,
    # brow_share: at 1 our own filter leaves pepper, at 0.35 OIDN paints a bar
    "brows": 1150, "brow_thick": 0.96, "brow_melanin": 0.85, "brow_tuft": 0.45,
    "brow_share": 0.65,
    "lash_melanin": 1.7, "lashes": 150, "lashes_low": 64, "lash_thick": 1.15,
    # eyes: light gathered in the iris, vessels, a bead of tears, a soft window
    "iris_in": (0.44, 0.235, 0.090), "iris_out": (0.215, 0.165, 0.095),
    "iris_caustic": 0.9, "limbal": 0.72, "iris_fibre": 0.95, "pupil_mm": 1.6,
    "sclera_tint": (0.92, 0.84, 0.81), "veins": 1.3, "meniscus": 0.55,
    "tear_ripple": 1.0, "eye_ao_mm": 1.5, "lid_fold": 1.5,
    # mouth
    "enamel": (1.10, 0.97, 0.94), "tooth_shade": 1.0, "mouth_fill": 1.0,
    "mouth_wet": 0.8, "lip_tone": (0.475, 0.215, 0.180), "lip_mix": 0.66,
    "lip_grad": 1.0, "lip_wet": 0.8, "lip_fold_um": 130})


PIVOT: Vec = (0.0, -0.015, 1.520)         # middle of the neck column
PARTS = ("body_skin", "garment_top", "garment_collar", "tear_l", "tear_r",
         "eye_cornea_l", "eye_iris_l", "eye_cornea_r", "eye_iris_r",
         "teeth_upper", "teeth_lower", "gums_upper", "gums_lower", "tongue")
MOUTH = {"teeth_upper": 5, "teeth_lower": 5, "gums_upper": 6, "gums_lower": 6,
         "tongue": 6}


def in_mouth(name: str, stage: Stage) -> str:
    """The mesh of the rig this stage shows for a part."""
    return name + stage.row if name.startswith(("teeth", "gums")) else name


def rotate(p: Vec, turn: Vec) -> Vec:
    a = math.sqrt(sum(c * c for c in turn))
    if a < 1e-9:
        return tuple(p)  # type: ignore[return-value]
    k = tuple(c / a for c in turn)
    c, s, d = math.cos(a), math.sin(a), sum(x * y for x, y in zip(k, p))
    q = _cross(k, p)
    return tuple(p[i] * c + q[i] * s + k[i] * d * (1 - c) for i in range(3))


def catchlight(eye: Sequence[float], axis, lamp: Vec, lens: Vec) -> tuple[
        float, float]:
    """Where a lamp's mirror image stands on the cornea, seen from the lens:
    millimetres to the right and up of the gaze axis (``eye_axis``)."""
    k = eye[3] / o56.EYE_R
    ball, dome = o56.EYE_R * 1000, o56.CORNEA_MM
    seat = _mm(math.sqrt(ball ** 2 - 36.0) - math.sqrt(dome ** 2 - 36.0)) * k
    r, u, a = axis
    c = tuple(eye[i] + a[i] * seat for i in range(3))
    n = a
    for _ in range(30):                    # the mirror sees both at one angle
        p = tuple(c[i] + n[i] * _mm(dome) * k for i in range(3))
        to = [_norm([q[i] - p[i] for i in range(3)]) for q in (lamp, lens)]
        n = _norm([to[0][i] + to[1][i] for i in range(3)])
    return tuple(dome * k * sum(n[i] * d[i] for i in range(3))
                 for d in (r, u))  # type: ignore[return-value]


# Poly Haven "Cotton Jersey", CC0 1.0: photographed cloth, 263.6 mm to a side.
JERSEY: dict[str, Any] = {
    "page": "https://polyhaven.com/a/cotton_jersey", "tile_mm": 263.6,
    "url": "https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/"
           "cotton_jersey/cotton_jersey_{}_1k.png",
    "maps": {
        "diff": "fcaa29ddc133f0c807e964cb92abd479"
                "83cf6b210d82f63ed557d65dbd678582",
        "disp": "6014ad2fe586c82a0213353751c00292"
                "2248cd276dd57ed38647c1493789b4ad",
        "ao": "9b7f420fddb82cc2b51640cadbbae1e4"
              "e1b9d8f2dee47823dc8bc10c396204e2"}}


def jersey() -> tuple[int, int, Path]:
    """The three maps packed for the kernel: shade about its own mean, height,
    crevices. The dye stays ours (``cloth``); a map that is not the file named
    in ``JERSEY`` is refused."""
    files = {k: hc.HDRI / f"cotton_jersey_{k}_1k.png" for k in JERSEY["maps"]}
    for k, path in files.items():
        if hc.sha256_file(path) != JERSEY["maps"][k]:
            raise RuntimeError(f"{path.name} is not the CC0 file on record")
    size, planes = (0, 0), {}
    out = hc.CACHE / f"jersey-{JERSEY['maps']['diff'][:12]}.v1.raw"
    for k, path in files.items():
        with open(path, "rb") as fh:
            size = struct.unpack(">II", fh.read(24)[16:])
        if out.exists():
            continue
        plane = subprocess.run(          # 16-bit files; our reader takes 8
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
             "-pix_fmt", "gray", "-"], capture_output=True, check=True,
            timeout=60).stdout
        lo, hi = min(plane), max(plane)
        mid = sum(plane) / len(plane)
        table = bytes(max(0, min(255, round(
            127.5 * v / mid if k != "disp"
            else 255 * (v - lo) / max(1, hi - lo)))) for v in range(256))
        planes[k] = plane.translate(
            table if k != "ao" else bytes(range(256)))
    if planes:
        w, h = size
        body = bytearray(w * h * 3)
        for c, k in enumerate(("diff", "disp", "ao")):
            body[c::3] = planes[k]
        tmp = out.with_suffix(f".{os.getpid()}")
        tmp.write_bytes(b"".join(b"\0" + body[y * w * 3:(y + 1) * w * 3]
                                 for y in range(h)))
        os.replace(tmp, out)
    return (*size, out)


def scene(work: Path, rig: dict[str, Any], quality: dict[str, Any],
          stage: Stage = ROUND1) -> Path:
    """The round-4 portrait scene of the resting person, with a mouth."""
    options = {**quality, **hc.GRADE, **stage.room, **hs.look(rig), **ORAL,
               **stage.options, **quality.get("look", {})}
    options.pop("look", None)
    options.pop("stage", None)
    options.pop("life", None)
    options.pop("clean", None)                 # a step after the tracer
    cloth = options.pop("cloth_maps", None)
    cfg = hc.write_scene(work, stage.camera, rig, lights=stage.lights,
                         options=options)
    text = cfg.read_text() + "".join(
        f"mesh 3 {m} {Path(rig['home']) / in_mouth(name, stage)}.mesh\n"
        for name, m in MOUTH.items())
    text += f"lash_curves {Path(rig['home']) / 'lash.curves'}\n"
    if cloth:
        w, h, raw = jersey()
        text += (f"tex_cloth {w} {h} 3 {raw}\n"
                 f"cloth_tile_mm {JERSEY['tile_mm']}\n")
    cfg.write_text(text)
    return cfg


def _part_lines(work: Path, rig: dict[str, Any], stage: Stage = ROUND1
                ) -> list[str]:
    home = Path(rig["home"])
    out = []
    for name in PARTS:
        base = work if name.startswith("eye_") else home
        group = ("skin" if name == "body_skin" else "body"
                 if name.startswith("garment") else
                 f"eye_{name[-1]}" if name.startswith("eye_") else "head")
        name = in_mouth(name, stage)
        basis = home / f"{name}.basis"
        out.append(f"part {group} {base / name}.mesh "
                   f"{basis if basis.exists() else '-'}")
    look = stage.camera.gaze
    axes = [c for tag, side in (("l", 1), ("r", -1)) for c in
            eye_axis(side, tuple(rig["eyes"][tag][:3]), look)[2]]
    return out + ["axes " + " ".join(f"{c:.7f}" for c in axes)]


def frame_line(kind: str, prefix: Path, seed: int, rig: dict[str, Any],
               frame: dict[str, Any], stage: Stage = ROUND1) -> str:
    """One pose as the numbers the kernel reads."""
    cam = stage.camera
    turn = frame.get("turn", (0.0, 0.0, 0.0))
    shift = frame.get("shift", (0.0, 0.0, 0.0))
    hx, hz, ax, az = frame.get("hand", (0.0,) * 4)
    pos = (cam.pos[0] + hx, cam.pos[1], cam.pos[2] + hz)
    target = (cam.target[0] + hx * 0.6 + ax, cam.target[1],
              cam.target[2] + hz * 0.6 + az)
    # what the eyes must aim at, seen from inside the moving head
    look = tuple(cam.gaze[k] + (hx, 0.0, hz)[k] - PIVOT[k] - shift[k]
                 for k in range(3))
    look = tuple(rotate(look, tuple(-c for c in turn))[k] + PIVOT[k]
                 for k in range(3))
    gx, gz = (math.radians(d) for d in frame.get("gaze_deg", (0.0, 0.0)))
    mats, axes = [], []
    for tag, side in (("l", 1), ("r", -1)):
        c = tuple(rig["eyes"][tag][:3])
        far = math.dist(look, c)
        old = eye_axis(side, c, cam.gaze)            # as the mesh was built
        new = eye_axis(side, c, (look[0] + far * gx, look[1],
                                 look[2] + far * gz), stage.kappa_deg)
        for i in range(3):
            row = [sum(new[k][i] * old[k][j] for k in range(3))
                   for j in range(3)]
            mats += row + [c[i] - sum(row[j] * c[j] for j in range(3))]
        axes += new[2]
    focus = tuple(rotate(tuple(cam.focus[k] - PIVOT[k] for k in range(3)),
                         turn)[k] + PIVOT[k] + shift[k] for k in range(3))
    w = frame.get("w", {})
    nums = [*mats, *axes, *turn, *shift, *PIVOT, *pos, *target, *focus,
            frame.get("breath", 0.0), *(w.get(c, 0.0) for c in CHANNELS),
            *frame.get("folds", ())]
    return f"{kind} {prefix} {seed} " + " ".join(f"{v:.8g}" for v in nums)


def pose_meshes(poses: dict[str, dict[str, float]], out: Path, *,
                turn: Vec = (0.0, 0.0, 0.0), stage: Stage = ROUND1):
    """Blend, move and write meshes without a picture. Returns their paths per
    pose and part, and how long the kernel took over each pose."""
    rig = build_rig()
    work = Path(out) / "scene"
    cfg = scene(work, rig, {"width": 64, "height": 80}, stage)
    lines = _part_lines(work, rig, stage)
    lines += [frame_line("mesh", Path(out) / name, 0, rig,
                         {"w": w, "turn": turn}, stage)
              for name, w in poses.items()]
    job = Path(out) / "poses.txt"
    job.write_text("\n".join(lines) + "\n")
    times = _run("--clip", cfg, job)
    return {name: {p: Path(out) / f"{name}.{i}.mesh"
                   for i, p in enumerate(PARTS)} for name in poses}, times


# --------------------------------------------------------- 9. measuring faces
def shared_error_mm(a: Sequence[Vec], b: Sequence[Vec]) -> dict[str, float]:
    """Distance between two builds of one pose, vertex by vertex. A true build
    may drop a few other quads under the shirt, which shifts later numbers, so
    vertices are paired by walking both lists together."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        d = math.dist(a[i], b[j])
        if d > 0.0008:
            for k in range(1, 400):
                if i + k < len(a) and math.dist(a[i + k], b[j]) < 0.0003:
                    i += k
                    break
                if j + k < len(b) and math.dist(a[i], b[j + k]) < 0.0003:
                    j += k
                    break
            else:
                i += 1
                j += 1
            continue
        out.append(d)
        i += 1
        j += 1
    out.sort()
    return {"shared": len(out) / max(len(a), len(b)),
            "mean_mm": 1000 * sum(out) / len(out),
            "p999_mm": 1000 * out[int(0.999 * len(out))],
            "max_mm": 1000 * out[-1]}


def lip_gap(skin: dict[str, Any], rig: dict[str, Any]) -> dict[str, Any]:
    """Opening between the lips, seen from the front, in 1 mm columns over the
    middle 70 % of the mouth. Zero or less means they touch."""
    zm, yf, half = rig["lip_line"]
    p = skin["pos"]
    up = [p[i] for i in rig["lip_ids"]["upper"] if p[i][1] < yf + 0.008]
    lo = [p[i] for i in rig["lip_ids"]["lower"] if p[i][1] < yf + 0.022]
    cols = {}
    reach = int(half * 700)
    for c in range(-reach, reach + 1):
        x = c / 1000
        a = [q[2] for q in up if abs(q[0] - x) < 0.0007]
        b = [q[2] for q in lo if abs(q[0] - x) < 0.0007]
        if a and b:
            cols[c] = 1000 * (min(a) - max(b))
    return {"max_mm": round(max(cols.values()), 3),
            "mean_mm": round(sum(cols.values()) / len(cols), 3),
            "columns": len(cols)}


def crown_shown(skin: dict[str, Any], teeth_up: dict[str, Any],
                rig: dict[str, Any]) -> float:
    """Height of upper incisor, mm, under the edge of the upper lip."""
    p = skin["pos"]
    lip = min(p[i][2] for i in rig["lip_ids"]["upper"]
              if abs(p[i][0]) < 0.004 and p[i][1] < rig["lip_line"][1] + .008)
    return 1000 * (lip - min(q[2] for q in teeth_up["pos"]
                             if abs(q[0]) < 0.007))


def mouth_share(skin: dict[str, Any], rig: dict[str, Any]) -> float:
    """Width of the vermilion over the width of the face at the cheekbones."""
    p, red = skin["pos"], skin["attr"][0::4]
    front = rig["lip_line"][1] + 0.022
    lips = [q[0] for q, r in zip(p, red) if r > 0.5 and q[1] < front]
    face = [q[0] for q in p if 1.585 < q[2] < 1.612 and q[1] < -0.055]
    return (max(lips) - min(lips)) / (max(face) - min(face))


def hairline_stats(strands: Sequence[tuple[float, ...]]) -> dict[str, float]:
    """The front hairline as numbers, from grown strands (``dump_strands``).

    ``rough_mm``: how much the lowest roots of a 3 mm column differ from the
    columns beside it. ``ramp_mm``: height over which the first third of the
    roots comes in. ``fallen_share``: strand pieces hanging more than 6 mm
    under the roots, in the middle of the forehead. ``fine_hairs``: strands
    under 26 um radius at the front."""
    seen: set[int] = set()
    cols: dict[int, list[float]] = {}
    fine, pieces = 0, []
    for s in strands:
        if s[0] != 0:                                      # scalp hair only
            continue
        x, y, z = s[2:5]
        if y < -0.085 and abs(x) < 0.048:
            pieces.append((x, min(z, s[7])))
        if s[1] in seen:
            continue
        seen.add(s[1])
        if y < -0.085 and abs(x) < 0.048 and z < 1.725:
            cols.setdefault(int(math.floor(x / 0.003)), []).append(z)
            fine += s[8] * s[10] < 2.6e-5
    edge, ramp = {}, []
    for c, zs in cols.items():
        if len(zs) >= 20:
            zs.sort()
            edge[c] = zs[int(0.03 * len(zs))]
            ramp.append(zs[int(0.33 * len(zs))] - edge[c])
    odd = [edge[c] - (edge[c - 1] + edge[c + 1]) / 2 for c in edge
           if c - 1 in edge and c + 1 in edge]
    hang = sum(1 for x, z in pieces if abs(x) < 0.030
               and z < edge.get(int(math.floor(x / 0.003)), 0) - 0.006)
    return {"rough_mm": 1000 * math.sqrt(sum(v * v for v in odd) / len(odd)),
            "ramp_mm": 1000 * sum(ramp) / len(ramp),
            "fallen_share": hang / max(1, len(pieces)), "fine_hairs": fine}


def lip_to_teeth(skin: dict[str, Any], teeth_up: dict[str, Any],
                 rig: dict[str, Any]) -> dict[str, float]:
    """For an f: how far the top of the lower lip stands in front of the upper
    incisors, and how high it reaches past their edge, mm, near the middle."""
    p = skin["pos"]
    zm, yf, _ = rig["lip_line"]
    lip = [p[i] for i in rig["lip_ids"]["lower"]
           if abs(p[i][0]) < 0.007 and p[i][1] < yf + 0.022]
    top = max(q[2] for q in lip)
    crest = [q[1] for q in lip if q[2] > top - 0.0002]
    inner = sum(crest) / len(crest)
    front = [q for q in teeth_up["pos"] if abs(q[0]) < 0.007]
    edge = min(q[2] for q in front)
    face = min(q[1] for q in front if q[2] < edge + 0.003)
    return {"depth_mm": round(1000 * (face - inner), 2),
            "overlap_mm": round(1000 * (top - edge), 2)}


def read_basis(path: Path) -> dict[str, dict[int, Vec]]:
    """Channel -> vertex -> offset at full pull, metres, as the kernel adds
    it. The other end of ``write_basis``."""
    raw = Path(path).read_bytes()
    count, nv = struct.unpack("<2i", raw[:8])
    if count != len(CHANNELS):
        raise ValueError(f"{path} holds {count} channels, not {len(CHANNELS)}")
    at, out = 8 + 4 * nv, {}
    for name in CHANNELS:
        n = struct.unpack("<i", raw[at:at + 4])[0]
        ids, d = array.array("i"), array.array("f")
        ids.frombytes(raw[at + 4:at + 4 + 4 * n])
        d.frombytes(raw[at + 4 + 4 * n:at + 4 + 16 * n])
        out[name] = dict(zip(ids, zip(d[0::3], d[1::3], d[2::3])))
        at += 4 + 16 * n
    return out


def tooth_shapes(mesh: dict[str, Any], jaw: str) -> list[dict[str, float]]:
    """Every tooth of a row in millimetres: ``kind`` 0 is the central incisor;
    ``tip_mm`` grows in the direction the row bites; width and depth of the
    section 1 mm from the tip; ``cap_past_ring_mm``: how far the closing point
    stands past the middle of the last ring. Under zero the tip is hollow."""
    bite = -1.0 if jaw == "upper" else 1.0
    around, rings = TOOTH_ROUND, TOOTH_RINGS
    n, out = around * rings + 2, []
    for k in range(mesh["nv"] // n):
        p = mesh["pos"][k * n:(k + 1) * n]
        ring = [p[j * around:(j + 1) * around] for j in range(rings)]
        a, b = ring[9][0], ring[9][around // 2]
        t = _norm((a[0] - b[0], a[1] - b[1], 0.0))
        s = [[1000 * (q[0] * t[0] + q[1] * t[1]) for q in r] for r in ring]
        d = [[1000 * (q[1] * t[0] - q[0] * t[1]) for q in r] for r in ring]
        z = [[1000 * bite * q[2] for q in r] for r in ring]
        tip = max(map(max, z))
        cut = []                             # where each column meets the level
        for i in range(around):
            for j in range(rings - 1, 0, -1):
                hi, lo = z[j][i], z[j - 1][i]
                if hi >= tip - 1 > lo:
                    f = (tip - 1 - lo) / (hi - lo)
                    cut.append([v[j - 1][i] + f * (v[j][i] - v[j - 1][i])
                                for v in (s, d)])
                    break
        mid = sum(s[-1]) / around
        half = max(s[-1]) - mid
        near = [z[-1][i] for i in range(around)
                if abs(s[-1][i] - mid) < 0.25 * half]
        spread = [max(c) - min(c) for c in zip(*cut)] if cut else [0.0, 0.0]
        out.append({"kind": 6 - k if k < 7 else k - 7, "tip_mm": tip,
                    "wide": max(max(r) - min(r) for r in s),
                    "wide_at_1mm": spread[0], "deep_at_1mm": spread[1],
                    "cap_past_ring_mm": 1000 * bite * p[-1][2]
                    - sum(near) / len(near)})
    return out


def lip_front(skin: dict[str, Any], rig: dict[str, Any]) -> float:
    """Depth of the most forward lip point (smaller is nearer the camera)."""
    p = skin["pos"]
    return min(p[i][1] for ids in rig["lip_ids"].values() for i in ids)


def lid_gap(skin: dict[str, Any], rig: dict[str, Any], side: str) -> float:
    """Widest vertical opening between the lids, mm, near the pupil."""
    x0, y0, z0, r = rig["eyes"][side]
    best = 0.0
    near = [q for q in skin["pos"] if abs(q[0] - x0) < 0.006
            and abs(q[2] - z0) < 0.014 and q[1] < y0 - 0.6 * r]
    for c in range(-4, 5):
        col = sorted(q[2] for q in near if abs(q[0] - x0 - c / 1000) < 0.0006)
        best = max([best] + [b - a for a, b in zip(col, col[1:])])
    return 1000 * best


def flicker(a: bytes, b: bytes, width: int, box: Sequence[int]
            ) -> dict[str, float]:
    """Change between two pictures inside a box, in 8-bit steps: per pixel,
    and per 8x8 block, which is the slow shimmer an eye notices."""
    x0, y0, x1, y1 = box
    tot = n = 0
    blocks: dict[tuple[int, int], list[float]] = {}
    for y in range(y0, y1):
        for x in range(x0, x1):
            i = 3 * (y * width + x)
            d = [b[i + c] - a[i + c] for c in range(3)]
            tot += sum(map(abs, d))
            n += 3
            blocks.setdefault((x // 8, y // 8), []).append(sum(d) / 3)
    means = [abs(sum(v) / len(v)) for v in blocks.values()]
    return {"mean": round(tot / n, 4),
            "block": round(sum(means) / len(means), 4)}


# ------------------------------------------------------------ 10. the pictures
# A clip has no deadline: a clock stops some tiles early, other tiles in the
# next picture, and that is flicker. Work per pixel is fixed instead.
# Hairs far thinner than a video pixel only add specks that crawl, so stubble
# and down are left out; the beard's colour stays in the skin.
# tints on the kernel's enamel and tongue, and the lining of the mouth shaded as
# wet mucosa: a light walk under skin has no flesh to walk in there
ORAL = {"enamel": (1.28, 1.09, 1.12), "tongue": (1.25, 1.40, 1.40),
        "mucosa": 1}
FAR = {"stubble": 0, "vellus": 0, "fuzz": 3000, "denoise_hair": 0.30}
# A pixel of clip2 is half a millimetre of skin. Relief finer than that cannot be
# shown, only sampled: eight samples of a 0.15 mm pore are sand that changes with
# every picture. So the finest relief is turned down, and what a phone does
# resolve, blotches, freckles and folds of a millimetre and more, is turned up.
CLIP2 = {**FAR, "pore_depth": 0.75, "pore_size": 1.6, "furrow": 0.65,
         "peel": 1.0, "relief_shade": 1.7, "mottle": 1.4, "freckle": 1.35,
         "denoise": 0.90, "denoise_hair": 0.42, "clip_aov": 1,
         "hue_px": 3.0, "sharpen": 0.12}
# Round 2's skin was called waxy. What survives OIDN is what stands in the
# surface colour, so relief, furrows and blotches are written there harder, and
# our own softer filter has less say (``clean``: grain).
CLIP3 = {**CLIP2, "pore_depth": 1.05, "pore_size": 1.7, "furrow": 0.95,
         "relief_shade": 2.5, "mottle": 1.75, "freckle": 1.5, "plug": 1.5,
         "denoise": 0.80, "hue_px": 2.2, "sharpen": 0.18}
# Round 3's skin was sand and wax at once: relief finer than a pixel turned to
# noise, and red patches a centimetre wide stood where detail was missing. Now
# a pixel is 0.37 mm instead of 0.49, relief it cannot hold is faded out by size
# (``px_mm``), a net of furrows one size up takes its place, and folds deepen
# with the muscles that make them.
CLIP4 = {**CLIP3, "px_mm": 0.37, "meso4": 1.0, "lines4": 1.0, "crease": 0.45,
         "neck4": 1.0, "relief_shade": 2.0, "pore_depth": 1.25, "furrow": 1.1,
         "mottle": 1.05, "freckle": 1.25, "blush": 1.7, "plug": 1.7,
         "oil_t": 0.8, "peach": 1.0, "ear_warm": 0.6, "ear_um": 640,
         "hue_px": 1.6, "sharpen": 0.16}
# Round 5 (combined facial+portrait loop, Dec 23): colour is deformation
# driven. The kernel measures log area stretch of the posed skin vs rest per
# vertex (clip.h); stretched skin blanches, its oil film thins so the
# highlight tightens and migrates with the live post-morph normals, SSS
# wanders further; compressed skin flushes and dulls into the fold.
# Identity anchored toward the portrait: darker less-brown hair, cheek blush
# down (the portrait loop's cheek-desat finding), expression amplitude up.
CLIP5 = {**CLIP4, "deform_color": 1.0, "blush": 1.35}
ROUND5 = replace(ROUND4, options={**ROUND4.options,
    "hair_melanin": 1.72, "scalp_rgb": (0.30, 0.20, 0.155),
    "hair_tint": (0.92, 1.0, 1.02)})
QUALITY: dict[str, dict[str, Any]] = {
    "look": {"width": 360, "height": 450, "spp": 4, "spp_base": 4,
             "deadline": 1e9, "look": FAR},
    "clip": {"width": 432, "height": 540, "spp": 4, "spp_base": 4,
             "deadline": 1e9, "look": FAR},
    "proof": {"width": 720, "height": 900, "spp": 12, "spp_base": 12,
              "deadline": 1e9, "look": {**FAR, "stubble": 6000,
                                         "denoise_hair": 0.10}},
    "clip2": {"width": 540, "height": 675, "spp": 8, "spp_base": 8,
              "deadline": 1e9, "stage": "round2", "look": CLIP2},
    "clip3": {"width": 540, "height": 675, "spp": 10, "spp_base": 10,
              "deadline": 1e9, "stage": "round3", "look": CLIP3,
              "clean": {"hair": 1.3, "grain": 0.12, "stray": True}},
    "clip4": {"width": 720, "height": 900, "spp": 7, "spp_base": 7,
              "deadline": 1e9, "stage": "round4", "life": 1, "look": CLIP4,
              "clean": {"hair": 1.3, "grain": 0.06, "stray": True}},
    "clip5": {"width": 720, "height": 900, "spp": 7, "spp_base": 7,
              "deadline": 1e9, "stage": "round5", "life": 2, "look": CLIP5,
              "clean": {"hair": 1.3, "grain": 0.06, "stray": True}}}
STAGES = {"round1": ROUND1, "round2": ROUND2, "round3": ROUND3,
          "round4": ROUND4, "round5": ROUND5}


def stage_of(quality: str) -> Stage:
    return STAGES[QUALITY[quality].get("stage", "round1")]


def clean_of(quality: str) -> dict[str, Any]:
    """How this quality mixes OIDN with our own filter."""
    return QUALITY[quality].get("clean", CLEAN)


def window_of(quality: str) -> dict[str, Any]:
    stage = stage_of(quality)
    return {"box": stage.box, "spp": stage.spp}


def window_pixels(width: int, height: int, stage: Stage = ROUND1
                  ) -> tuple[int, int, int, int]:
    x, y, w, h = stage.box
    return (round(x * width), round(y * height), round(w * width),
            round(h * height))


def join(frames: Sequence[dict[str, Any]], raw: Path, close: Path, out: Path,
         size: tuple[int, int], *, feather: int = 9,
         stage: Stage = ROUND1) -> Path:
    """Lay the finer mouth pictures into the full ones. Both are the same
    light on the same pose, still linear, so a soft edge joins them; this
    happens before any averaging over time or film."""
    x0, y0, w, h = window_pixels(*size, stage)
    out.mkdir(exist_ok=True)
    if not (out / "scene").exists():
        os.symlink(raw / "scene", out / "scene")
    keep = [_smooth(0, feather, min(x + 1, y + 1, w - x, h - y))
            for y in range(h) for x in range(w)]
    for f in frames:
        for ext, n in LAYERS.items():
            name = f"{f['i']:04d}.{ext}"
            if not (raw / name).exists():
                continue
            big, small = hd.floats(raw / name), hd.floats(close / name)
            for y in range(h):
                row = ((y0 + y) * size[0] + x0) * n
                for x in range(w):
                    k = keep[y * w + x]
                    a, b = row + n * x, (y * w + x) * n
                    for c in range(n):
                        big[a + c] += k * (small[b + c] - big[a + c])
            (out / name).write_bytes(big.tobytes())
    return out


# what the kernel leaves per picture, and its floats per pixel: light through
# our own filters, light through none, and what the camera ray met
LAYERS = {"hdr": 3, "raw": 3, "aov": hd.AOV}


def shoot(frames: Sequence[dict[str, Any]], raw: Path, quality: str, *,
          rig: dict[str, Any] | None = None, window: bool = False
          ) -> list[dict[str, Any]]:
    """Trace the frames that are not on disk yet, in one kernel process.
    Every picture leaves a row of measured times in ``raw/shots.jsonl``.
    ``window``: only the mouth, with more samples."""
    rig = rig or build_rig()
    raw.mkdir(parents=True, exist_ok=True)
    log = raw / "shots.jsonl"
    todo = [f for f in frames if not (raw / f"{f['i']:04d}.json").exists()]
    if todo:
        work = raw / "scene"
        q, stage = dict(QUALITY[quality]), stage_of(quality)
        if window:
            q.update(window=window_pixels(q["width"], q["height"], stage),
                     spp=stage.spp, spp_base=stage.spp)
        cfg = scene(work, rig, q, stage)
        job = raw / "job.txt"
        job.write_text("\n".join(_part_lines(work, rig, stage) + [
            frame_line("frame", raw / f"{f['i']:04d}", f["i"] + 1, rig, f,
                       stage) for f in todo]) + "\n")
        row: dict[str, Any] = {}
        at = iter(todo)
        with open(raw / "stderr.txt", "w+") as err, open(log, "a") as fh:
            with subprocess.Popen(
                    [str(o56.build_kernel()), "--clip", str(cfg), str(job)],
                    env=_few_threads(), stdout=subprocess.PIPE, stderr=err,
                    text=True) as run:
                for line in run.stdout:        # type: ignore[union-attr]
                    row.update(json.loads(line))
                    if "total_s" not in row:
                        continue
                    f = next(at)
                    row = {"i": f["i"], "t": f["t"], **row}
                    (raw / f"{f['i']:04d}.json").write_text(json.dumps(row))
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    row = {}
            if run.returncode:
                err.seek(0)
                raise RuntimeError("rattle_pt --clip failed: "
                                   + err.read()[-1500:])
    return [json.loads((raw / f"{f['i']:04d}.json").read_text())
            for f in frames]


def light(frames: Sequence[dict[str, Any]], raw: Path, quality: str,
          rig: dict[str, Any], *, base: Path | None = None
          ) -> dict[str, Any]:
    """Everything between a pose and linear light ready to develop: trace the
    picture, trace the mouth with more samples, join, take the noise out.
    ``denoise`` names the filter that ran: OIDN if the scene asks for it and
    the library is there, else what the kernel already did by itself."""
    stage = stage_of(quality)
    shots = shoot(frames, base or raw, quality, rig=rig)
    close = shoot(frames, raw / "mouth", quality, rig=rig, window=True)
    size = (shots[0]["width"], shots[0]["height"])
    t = time.perf_counter()
    joined = join(frames, base or raw, raw / "mouth", raw / "joined", size,
                  stage=stage)
    out = {"shots": shots, "close": close, "size": size, "raw": joined,
           "join_s": round((time.perf_counter() - t) / len(frames), 3),
           "denoise": {"path": "rattle_pt", "why": "round 1 look"}}
    if QUALITY[quality].get("look", {}).get("clip_aov"):
        lib = hd.find()
        if lib is None:
            out["denoise"]["why"] = "no OIDN library found"
            return out
        oidn = hd.Oidn(lib, THREADS)
        out["raw"] = raw / "clean"
        out["denoise"] = hd.clean(oidn, joined,
                                  [f"{f['i']:04d}" for f in frames], *size,
                                  out["raw"], **clean_of(quality))
        oidn.close()
        if not (out["raw"] / "scene").exists():
            os.symlink(joined / "scene", out["raw"] / "scene")
    return out


# Strands are thinner than a pixel and OIDN paints over them, so hair keeps our
# own filter; skin keeps a little of it, against wax.
CLEAN = {"hair": 1.3, "grain": 0.2}


def stillest(frames: Sequence[dict[str, Any]]) -> int:
    """Of all neighbours, the pair between which head and hand move least."""
    return min(range(4, len(frames) - 4), key=lambda i: sum(
        abs(a - b) for a, b in zip(frames[i]["hand"] + frames[i]["turn"],
                                   frames[i + 1]["hand"]
                                   + frames[i + 1]["turn"])))


def develop(frames: Sequence[dict[str, Any]], raw: Path) -> dict[str, Any]:
    """Average each picture with its neighbours in time, then develop it."""
    job = raw / "develop.txt"
    job.write_text("\n".join(str(raw / f"{f['i']:04d}") for f in frames))
    return _run("--develop", raw / "scene/scene.cfg", job)[0]


def save_png(raw: Path, i: int, stats: dict[str, Any], out: Path, *,
             kind: str = "dev.rgb") -> str:
    data = o56.png_rgb(stats["width"], stats["height"],
                       (raw / f"{i:04d}.{kind}").read_bytes())
    out.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def moments(got: dict[str, Any], frames: Sequence[dict[str, Any]]
            ) -> dict[str, int]:
    """Which frame of the clip shows each thing a proof has to show."""
    segs, words = got["segments"], {}
    for w, a, b in got["words"]:
        words.setdefault(w, (a, b))

    def near(t):
        return min(frames, key=lambda f: abs(f["t"] - t))["i"]

    def of(word, sound):
        a, b = words[word]
        s = next(s for s in segs if s.phoneme == sound
                 and a - 1e-6 <= s.start and s.end <= b + 1e-6)
        return s.start, s.end

    def most(span, key, pad=0.05):
        pool = [f for f in frames if span[0] - pad <= f["t"] <= span[1] + pad]
        return max(pool, key=key)["i"]
    # a face is never quite still: anything this quiet, on the lens, will do
    rest = max((f for f in frames if not thinking(f["t"])), key=lambda f: (
        -round((f["w"]["jawOpen"] + abs(f["w"]["eyeBlink_L"]) + f["seal"])
               / 0.05), -abs(f["t"] - 5.8)))["i"]
    open_eyes = [f for f in frames if f["w"]["eyeBlink_L"] < 0.25]
    a, b, _ = next(iter(THINK.values()))
    return {
        "rest": rest,
        "PP-stop": most(of("stop", "P"), lambda f: f["seal"]),
        "aa-answers": most(of("answers", "AE"), lambda f: f["w"]["jawOpen"]),
        "FF-first": most(of("first", "F"),
                         lambda f: f["w"]["mouthRollLower"]),
        "SS-stop": near(sum(of("stop", "S")) / 2),
        "blink-half": near(BLINKS[0] + 0.225),
        "widest-jaw": max(frames, key=lambda f: f["w"]["jawOpen"])["i"],
        "TH-then": most(of("then", "DH"), lambda f: f["w"]["tongueOut"]),
        "think-away": max((f for f in open_eyes if a <= f["t"] <= b),
                          key=lambda f: math.hypot(*f["gaze_deg"]))["i"],
        "sneer-guessing": max(open_eyes, key=lambda f: f["w"]["noseSneer_L"]
                              )["i"],
        "puff-pick": most(of("pick", "P"), lambda f: f["w"]["cheekPuff_L"]),
        "smile-move": max(open_eyes, key=lambda f: f["w"]["mouthSmile_L"]
                          )["i"]}


def contact_sheet(panels: Sequence[Path], out: Path, *, width: int = 360,
                  columns: int = 4) -> str:
    """Rows of pictures, joined with our own PNG code."""
    rows = []
    for k in range(0, len(panels), columns):
        part = out.with_name(f"{out.stem}.row{k // columns}.png")
        w, h, _ = hs.decode(panels[k])
        o56.side_by_side(list(panels[k:k + columns]), part, width=width,
                         height=width * h // w)
        rows.append(part)
    pics = [hs.decode(p) for p in rows]
    wide = max(w for w, _, _ in pics)
    body = bytearray()
    for w, h, rgba in pics:
        for y in range(h):
            row = rgba[y * w * 4:(y + 1) * w * 4]
            line = bytearray(wide * 3)
            for c in range(3):
                line[c:w * 3:3] = row[c::4]
            body += line
    data = o56.png_rgb(wide, len(body) // (wide * 3), bytes(body))
    out.write_bytes(data)
    for p in rows:
        p.unlink()
    return hashlib.sha256(data).hexdigest()


def pixel_sources() -> list[Path]:
    """Every file of ours that can change a pixel."""
    return [*(Path(m.__file__) for m in (hc, hd, o56, hs)), Path(__file__),
            Path(lipsync.__file__), *o56.kernel_sources()]


def raw_folder(frames: Sequence[dict[str, Any]], quality: str,
               rig: dict[str, Any], *, sources: Sequence[Path] | None = None
               ) -> Path:
    """Traced light lives under the hash of everything that shaped it, the
    source files included, so a stopped render carries on and a changed one
    cannot reuse old pictures, not even after an edit no setting shows."""
    h = hashlib.sha256()
    for p in pixel_sources() if sources is None else sources:
        h.update(f"{Path(p).name} {hc.sha256_file(p)}\n".encode())
    h.update(rig["key"].encode())
    stage = stage_of(quality)
    h.update(json.dumps([QUALITY[quality], hc.LOOK, hc.GRADE, hs.LOOK, ORAL,
                         repr(stage)], sort_keys=True, default=str).encode())
    for f in frames:
        h.update(frame_line("frame", Path("x"), f["i"], rig, f,
                            stage).encode())
    return hc.CACHE / f"clip-raw-{h.hexdigest()[:16]}"


def encode(pngs: Path, fps: float, voice: Path, out: Path) -> dict[str, Any]:
    """Pictures and voice into one file. ffmpeg only packs what we rendered:
    no interpolation, no scaling. yuv420p needs even dimensions, so an odd
    width or height (540x675) loses its last column or row to a crop."""
    run = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:g}",
         "-i", str(pngs / "%04d.png"), "-i", str(voice),
         "-vf", r"crop=iw-mod(iw\,2):ih-mod(ih\,2)",
         "-c:v", "libx264", "-preset", "slow", "-crf", "15",
         "-pix_fmt", "yuv420p", "-color_range", "tv", "-c:a", "aac",
         "-b:a", "160k", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True, timeout=600)
    if run.returncode:
        raise RuntimeError("ffmpeg: " + run.stderr[-800:])
    return {"path": str(out), "bytes": out.stat().st_size,
            "sha256": hc.sha256_file(out)}


def median(rows: Iterable[float]) -> float:
    v = sorted(rows)
    return round(v[len(v) // 2], 3) if v else 0.0


def costs(shots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Where a picture's time went: medians, and the worst one."""
    out = {k: {"median": median(s[k] for s in shots),
               "max": max(s[k] for s in shots)}
           for k in ("pose_ms", "strands_ms", "refit_ms", "trace_s", "post_s",
                     "total_s", "mean_spp")}
    once = [s for s in shots if s.get("groom_once_s")]
    out["paid_once_s"] = {"groom_and_bind": once[0]["groom_once_s"]
                          if once else None}
    return out


# where nothing should change between two pictures, as shares of the frame
STILL = {"shirt": (0.34, 0.90, 0.66, 0.985), "wall": (0.03, 0.18, 0.17, 0.42),
         "forehead": (0.40, 0.205, 0.60, 0.265)}


def flicker_report(raw: Path, pair: Sequence[int], size: tuple[int, int]
                   ) -> dict[str, Any]:
    """The same two pictures developed alone and with their neighbours. The
    hand-held camera and the breath move a little too, so this is an upper
    bound on noise, not noise alone."""
    w, h = size
    cfg = raw / "scene/scene.cfg"
    alone = raw / "alone.cfg"
    alone.write_text("time_r 0\n" + cfg.read_text())
    keep = {i: (raw / f"{i:04d}.dev.rgb").read_bytes() for i in pair}
    job = raw / "alone.txt"
    job.write_text("\n".join(str(raw / f"{i:04d}") for i in pair))
    _run("--develop", alone, job)
    single = {i: (raw / f"{i:04d}.dev.rgb").read_bytes() for i in pair}
    for i, data in keep.items():
        (raw / f"{i:04d}.dev.rgb").write_bytes(data)
    out: dict[str, Any] = {"frames": list(pair), "unit": "8-bit steps"}
    for name, (x0, y0, x1, y1) in STILL.items():
        box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        out[name] = {"box": box,
                     "alone": flicker(single[pair[0]], single[pair[1]], w, box),
                     "over_time": flicker(keep[pair[0]], keep[pair[1]], w,
                                          box)}
    return out


def seals(got: dict[str, Any], frames: Sequence[dict[str, Any]],
          rig: dict[str, Any], work: Path) -> list[dict[str, Any]]:
    """The lip gap on the posed mesh at the most closed frame of every p, m."""
    rows, poses = [], {}
    for n, s in enumerate(s for s in got["segments"] if s.viseme == "PP"):
        near = [f for f in frames if s.start - 0.045 <= f["t"] <= s.end + .045]
        f = max(near, key=lambda q: q["seal"])
        poses[f"seal{n}"] = f["w"]
        rows.append({"sound": s.phoneme, "at_s": s.start, "frame": f["i"]})
    work.mkdir(parents=True, exist_ok=True)
    paths, _ = pose_meshes(poses, work)
    for n, row in enumerate(rows):
        gap = lip_gap(read_mesh(paths[f"seal{n}"]["body_skin"]), rig)
        row.update(widest_gap_mm=gap["max_mm"], mean_gap_mm=gap["mean_mm"])
    shutil.rmtree(work, ignore_errors=True)
    return rows


def make_clip(got, frames, marks, raw: Path, quality: str, fps: float,
              out: Path, rig: dict[str, Any], base: Path | None = None
              ) -> dict[str, Any]:
    """Trace, develop, join with the voice, and write down what happened.
    ``base``: full frames somebody already traced, to be used as they are."""
    t0 = time.perf_counter()
    lit = light(frames, raw, quality, rig, base=base)
    shots, close, size, raw = (lit[k] for k in ("shots", "close", "size",
                                                "raw"))
    t1 = time.perf_counter()
    made = develop(frames, raw)
    pics = raw / "png"
    pics.mkdir(exist_ok=True)
    for f in frames:
        save_png(raw, f["i"], shots[0], pics / f"{f['i']:04d}.png")
    video = encode(pics, fps, VOICE, out / "clip.mp4")
    proofs = {}
    for name, i in marks.items():
        path = out / f"proof-{name}.png"
        shutil.copyfile(pics / f"{i:04d}.png", path)
        proofs[name] = {"frame": i, "t": frames[i]["t"], "png": str(path),
                        "sha256": hc.sha256_file(path),
                        "weights": {c: round(v, 3) for c, v in
                                    frames[i]["w"].items() if abs(v) > .005}}
    contact_sheet([Path(p["png"]) for p in proofs.values()],
                  out / "contact-sheet.png", width=size[0])
    k = stillest(frames)
    receipt = {
        "schema": "human-video/1",
        "claim": "none. Gurvir's eyes and ears are the final gate.",
        "line": " ".join(LINE), "voice": {
            "path": str(VOICE), "sha256": hc.sha256_file(VOICE),
            "label": "AI_DRAFT, fictional teacher"},
        "video": {**video, "fps": fps, "frames": len(frames),
                  "seconds": round(len(frames) / fps, 3), "size": size},
        "quality": {quality: QUALITY[quality],
                    "mouth": window_of(quality)},
        "cost": costs(shots), "cost_mouth": costs(close),
        "denoise": lit["denoise"],
        "base": None if base is None else {
            "folder": base.name, "note": "full frames traced before the last "
            "change to the mouth; every pixel of the mouth is newer"},
        "wall_s": {"trace_this_run": round(t1 - t0, 1),
                   "develop_and_pack": round(time.perf_counter() - t1, 1)},
        "over_time": made, "flicker": flicker_report(raw, (k, k + 1), size),
        "proofs": proofs, "lip_seals": seals(got, frames, rig, raw / "seal"),
        "words": got["words"],
        "sounds": [[s.phoneme, s.viseme, s.start, s.end]
                   for s in got["segments"]],
        "rig": {k: v for k, v in rig.items() if k not in ("lip_ids",)},
        "kernel": o56.build_kernel().name,
        "sources": {p.name: hc.sha256_file(p) for p in pixel_sources()},
        "stage": asdict(stage_of(quality)),
        "provenance": provenance()}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


def make_check(got, frames, marks, raw: Path, quality: str, fps: float,
               out: Path, rig: dict[str, Any]) -> dict[str, Any]:
    """The proof frames through the same steps as the clip, plus the stillest
    neighbours for flicker. What it traces, the clip finds and does not trace
    again, as long as no source file changes in between."""
    k = stillest(frames)
    r = int(stage_of(quality).options.get("time_r", 3))
    near = range(k - r, k + 2 + r)
    want = [frames[i] for i in sorted({*marks.values(), *near})]
    lit = light(want, raw, quality, rig)
    size, folder = lit["size"], lit["raw"]
    proofs, spent = {}, 0.0
    for name, i in marks.items():
        spent += develop([frames[i]], folder)["seconds"]
        path = out / f"proof-{name}.png"
        proofs[name] = {"frame": i, "t": frames[i]["t"], "png": path.name,
                        "sha256": save_png(folder, i, lit["shots"][0], path)}
    contact_sheet([out / p["png"] for p in proofs.values()],
                  out / "check-sheet.png", width=size[0], columns=4)
    made = develop([frames[i] for i in near], folder)
    cost, mouth = costs(lit["shots"]), costs(lit["close"])
    each = {"full": cost["total_s"]["median"],
            "mouth": mouth["total_s"]["median"],
            "join": lit["join_s"], "denoise": lit["denoise"].get("seconds_per_frame", 0.0),
            "develop": round(made["seconds"] / made["frames"], 3)}
    receipt = {
        "schema": "human-video-check/1",
        "claim": "none. Gurvir's eyes and ears are the final gate.",
        "quality": {quality: QUALITY[quality], "mouth": window_of(quality)},
        "size": size, "denoise": lit["denoise"], "proofs": proofs,
        "cost": cost, "cost_mouth": mouth,
        "whole_clip": {"frames": len(frames), "fps": fps,
                       "seconds_per_frame": each, "minutes": round(
                           len(frames) * sum(each.values()) / 60, 1)},
        "over_time": made,
        "flicker": flicker_report(folder, (k, k + 1), size),
        "lip_seals": seals(got, frames, rig, folder / "seal"),
        "kernel": o56.build_kernel().name,
        "sources": {p.name: hc.sha256_file(p) for p in pixel_sources()},
        "stage": asdict(stage_of(quality)), "provenance": provenance()}
    (out / "check-receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


def provenance() -> dict[str, Any]:
    """Outside files of the still, plus the expression shapes a clip adds."""
    base = hc.provenance()
    have = {r["file"] for r in base["assets"]}
    raw = ("https://raw.githubusercontent.com/ICT-VGL/ICT-FaceKit/master/"
           "FaceXModel/")
    base["assets"] += [
        {"file": f"{n}.obj", "source": raw + f"{n}.obj",
         "licence": "MIT, (c) 2020 USC Institute for Creative Technologies",
         "sha256": hc.sha256_file(hc.ICT / f"{n}.obj")}
        for n in FACEKIT if f"{n}.obj" not in have]
    base["assets"] += [
        {"file": f"cotton_jersey_{k}_1k.png", "source": JERSEY["url"].format(k),
         "licence": "CC0 1.0 (Poly Haven)",
         "sha256": hc.sha256_file(hc.HDRI / f"cotton_jersey_{k}_1k.png")}
        for k in JERSEY["maps"]]
    base["tools"] = [{"file": "oidn 2.5.1", "licence": "Apache-2.0, Intel",
                      **hd.ARCHIVE, "found": hd.find() is not None}]
    base["made_here"] = ("teeth, gums, tongue, lip closing, lip rounding, "
                         "lip spreading: procedural, sized from this "
                         "person's own FaceKit arch")
    return base


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("check", "clip"),
                    help="check: only the frames a proof needs; clip: all")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--quality", choices=sorted(QUALITY), default="clip")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--base", type=Path,
                    help="a folder of full frames already traced; only the "
                         "mouth is traced again")
    args = ap.parse_args(argv)
    rig = build_rig()
    got = take()
    frames = performance(got, args.fps,
                         life=QUALITY[args.quality].get("life", 0))
    marks = moments(got, frames)
    raw = raw_folder(frames, args.quality, rig)
    print(json.dumps({"raw": str(raw), "frames": len(frames),
                      "marks": marks}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "check":
        receipt = make_check(got, frames, marks, raw, args.quality, args.fps,
                             args.out, rig)
        print(json.dumps({k: receipt[k] for k in (
            "denoise", "cost", "cost_mouth", "whole_clip", "flicker")}))
        return 0
    receipt = make_clip(got, frames, marks, raw, args.quality, args.fps,
                        args.out, rig, args.base)
    print(json.dumps({k: receipt[k] for k in ("video", "cost", "flicker")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
