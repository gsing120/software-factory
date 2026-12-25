"""Spatial receipts: replace "looks right" with numbers that can fail.

One measurement engine for meshes and cameras. It measures, gates against
explicit tolerances, and seals the result in a canonical SHA-256 receipt.

Small public surface, usable one call at a time:

- ``Camera.look_at`` / ``Camera.from_opencv`` then ``camera.project(point)``
- ``render_ids(parts, camera)``: z-buffered part-ID image, ``.mask()`` per part
- ``Mask``, ``mask_iou(a, b)``, ``framing(mask)``: silhouettes, no mesh needed
- ``landmark_error(predicted, reference, ...)``: pixels and millimetres
- ``occlusion(parts, camera)``: hidden fraction of every part
- ``clearance(mesh_a, mesh_b)``: exact triangle gap, sampled penetration depth
- ``mass_properties(mesh)``, ``support_report(parts)``: volume, contact, balance
- ``measure`` -> ``gate`` -> ``build_spatial_receipt`` -> ``verify_spatial_receipt``

Conventions: right-handed world, +Z up, lengths in millimetres. Pixel (0, 0) is
the top-left corner of the image and pixel centres sit at .5.

What the numbers do not say: penetration depth is a lower bound, sampled at
the vertices, crossing-edge intervals and pushed-in face centres of both
solids. A gap is exact for the triangle meshes given, not for the curved
surfaces they approximate.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable, Mapping, Sequence

from .forge3d import mesh_hash
from .mesh import Mesh, MeshPart, Vec, count_non_manifold_edges, signed_volume
from .scene import build_signed_receipt, verify_signed_receipt

TOOL = "spatial-receipts"
Vec2 = tuple[float, float]


class SpatialError(ValueError):
    """Raised when a measurement cannot be taken, never swallowed into a pass."""


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a: Vec) -> Vec:
    n = math.sqrt(_dot(a, a))
    if n < 1e-12:
        raise SpatialError("zero-length direction")
    return (a[0] / n, a[1] / n, a[2] / n)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Camera:
    """Pinhole (or orthographic) camera. ``right``/``down``/``forward`` are world axes."""

    eye: Vec
    right: Vec
    down: Vec
    forward: Vec
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    near: float = 1e-3
    orthographic: bool = False  # fx/fy are then pixels per millimetre

    @classmethod
    def look_at(cls, eye: Vec, target: Vec, *, width: int, height: int,
                fov_y_deg: float = 35.0, up: Vec = (0.0, 0.0, 1.0),
                ortho_height: float | None = None, near: float = 1e-3) -> "Camera":
        """Aim at ``target``. Give ``ortho_height`` (mm) for an orthographic view."""
        forward = _unit(_sub(target, eye))
        right = _unit(_cross(forward, up))
        down = _cross(forward, right)
        if ortho_height:
            f = height / ortho_height
        else:
            f = height / (2.0 * math.tan(math.radians(fov_y_deg) / 2.0))
        return cls(eye, right, down, forward, f, f, width / 2.0, height / 2.0,
                   width, height, near, bool(ortho_height))

    @classmethod
    def from_opencv(cls, k: Sequence[Sequence[float]], r: Sequence[Sequence[float]],
                    t: Sequence[float], *, width: int, height: int, near: float = 1e-3) -> "Camera":
        """Build from an OpenCV intrinsic matrix and world-to-camera ``R | t``."""
        rows = [tuple(float(c) for c in row) for row in r]
        eye = tuple(-sum(rows[i][axis] * t[i] for i in range(3)) for axis in range(3))
        return cls(eye, rows[0], rows[1], rows[2], float(k[0][0]), float(k[1][1]),  # type: ignore[arg-type]
                   float(k[0][2]), float(k[1][2]), width, height, near)

    def to_camera(self, p: Vec) -> Vec:
        d = _sub(p, self.eye)
        return (_dot(d, self.right), _dot(d, self.down), _dot(d, self.forward))

    def project(self, p: Vec) -> Vec:
        """World point to (x px, y px, depth mm). Raises if behind the camera."""
        x, y, z = self.to_camera(p)
        if self.orthographic:
            return (self.cx + self.fx * x, self.cy + self.fy * y, z)
        if z < self.near:
            raise SpatialError("point is behind the camera")
        return (self.cx + self.fx * x / z, self.cy + self.fy * y / z, z)

    def mm_per_px(self, depth: float) -> float:
        return 1.0 / self.fy if self.orthographic else depth / self.fy


# ---------------------------------------------------------------------------
# Masks, silhouettes, framing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mask:
    """Binary image, one byte (0 or 1) per pixel, row-major from the top."""

    width: int
    height: int
    data: bytes

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or len(self.data) != self.width * self.height:
            raise SpatialError(f"mask is {len(self.data)} bytes, expected {self.width}x{self.height}")

    @classmethod
    def from_channel(cls, width: int, height: int, pixels: bytes, *, stride: int = 4,
                     channel: int = 3, threshold: int = 128) -> "Mask":
        """Threshold one channel of interleaved pixels (default: RGBA alpha)."""
        table = bytes(1 if v >= threshold else 0 for v in range(256))
        return cls(width, height, bytes(pixels[channel::stride]).translate(table))

    def _bits(self) -> int:
        return int.from_bytes(self.data.translate(_TO_BIT), "big")

    @property
    def area(self) -> int:
        return self._bits().bit_count()


_TO_BIT = bytes([0]) + bytes([1]) * 255


def mask_iou(a: Mask, b: Mask) -> float:
    """Intersection over union. Two empty masks are an error, not a perfect score."""
    if (a.width, a.height) != (b.width, b.height):
        raise SpatialError(f"mask sizes differ: {a.width}x{a.height} vs {b.width}x{b.height}")
    x, y = a._bits(), b._bits()
    union = (x | y).bit_count()
    if union == 0:
        raise SpatialError("both masks are empty; IoU is undefined")
    return (x & y).bit_count() / union


def framing(mask: Mask) -> dict[str, Any]:
    """Where the subject sits in frame. All values are fractions of the image.

    ``clipped`` lists the image borders the silhouette touches.
    """
    w, h = mask.width, mask.height
    rows = [y for y in range(h) if any(mask.data[y * w:(y + 1) * w])]
    if not rows:
        raise SpatialError("mask is empty; nothing is in frame")
    top, bottom = rows[0], rows[-1] + 1
    left, right = w, 0
    for y in rows:
        row = mask.data[y * w:(y + 1) * w].translate(_TO_BIT)
        left = min(left, row.index(1))
        right = max(right, row.rindex(1) + 1)
    borders = {"top": top == 0, "bottom": bottom == h, "left": left == 0, "right": right == w}
    return {
        "bbox_px": [left, top, right, bottom],
        "bbox_width": (right - left) / w,
        "bbox_height": (bottom - top) / h,
        "headroom": top / h,
        "footroom": (h - bottom) / h,
        "left_room": left / w,
        "right_room": (w - right) / w,
        "center_offset_x": (left + right) / (2.0 * w) - 0.5,
        "center_offset_y": (top + bottom) / (2.0 * h) - 0.5,
        "coverage": mask.area / (w * h),
        "clipped": [side for side, hit in borders.items() if hit],
    }


@dataclass
class IdImage:
    """Z-buffered render. ``ids`` holds 0 for background, else part index + 1."""

    width: int
    height: int
    names: list[str]
    ids: list[int]
    depth: list[float]

    def mask(self, name: str | None = None) -> Mask:
        """Silhouette of one part as seen (occluders removed), or of everything."""
        if name is None:
            return Mask(self.width, self.height, bytes(1 if i else 0 for i in self.ids))
        want = self.names.index(name) + 1
        return Mask(self.width, self.height, bytes(1 if i == want else 0 for i in self.ids))


def _clip_near(poly: list[Vec], near: float) -> list[Vec]:
    out: list[Vec] = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        if p[2] >= near:
            out.append(p)
        if (p[2] >= near) != (q[2] >= near):
            t = (near - p[2]) / (q[2] - p[2])
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), near))
    return out


def render_ids(parts: Sequence[MeshPart], camera: Camera) -> IdImage:
    """Rasterise parts to an ID image. A pixel is covered when its centre is."""
    w, h = camera.width, camera.height
    ids = [0] * (w * h)
    zbuf = [math.inf] * (w * h)  # stores -1/z for perspective, z for orthographic
    ortho = camera.orthographic
    for number, part in enumerate(parts, 1):
        cam = [camera.to_camera(v) for v in part.mesh.vertices]
        for tri in part.mesh.triangles:
            poly = [cam[i] for i in tri]
            if not ortho and min(p[2] for p in poly) < camera.near:
                poly = _clip_near(poly, camera.near)
                if len(poly) < 3:
                    continue
            if ortho:
                pts = [(camera.cx + camera.fx * x, camera.cy + camera.fy * y, z) for x, y, z in poly]
            else:
                pts = [(camera.cx + camera.fx * x / z, camera.cy + camera.fy * y / z, -1.0 / z)
                       for x, y, z in poly]
            for k in range(1, len(pts) - 1):
                _fill(pts[0], pts[k], pts[k + 1], number, w, h, ids, zbuf)
    depth = zbuf if ortho else [(-1.0 / z if z < 0.0 else math.inf) for z in zbuf]
    return IdImage(w, h, [p.name for p in parts], ids, depth)


def _fill(a: Vec, b: Vec, c: Vec, number: int, w: int, h: int, ids: list[int], zbuf: list[float]) -> None:
    det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(det) < 1e-12:
        return
    dzdx = ((b[2] - a[2]) * (c[1] - a[1]) - (c[2] - a[2]) * (b[1] - a[1])) / det
    dzdy = ((c[2] - a[2]) * (b[0] - a[0]) - (b[2] - a[2]) * (c[0] - a[0])) / det
    y0 = max(0, math.ceil(min(a[1], b[1], c[1]) - 0.5))
    y1 = min(h - 1, math.ceil(max(a[1], b[1], c[1]) - 0.5) - 1)
    edges = ((a, b), (b, c), (c, a))
    for y in range(y0, y1 + 1):
        yc = y + 0.5
        lo, hi = math.inf, -math.inf
        for p, q in edges:
            if (p[1] <= yc) != (q[1] <= yc):
                x = p[0] + (yc - p[1]) * (q[0] - p[0]) / (q[1] - p[1])
                lo, hi = min(lo, x), max(hi, x)
        if lo > hi:
            continue
        x0, x1 = max(0, math.ceil(lo - 0.5)), min(w - 1, math.ceil(hi - 0.5) - 1)
        z = a[2] + dzdx * (x0 + 0.5 - a[0]) + dzdy * (yc - a[1])
        at = y * w + x0
        for _ in range(x1 - x0 + 1):
            if z < zbuf[at]:
                zbuf[at], ids[at] = z, number
            z += dzdx
            at += 1


def occlusion(parts: Sequence[MeshPart], camera: Camera) -> dict[str, dict[str, Any]]:
    """Per part: pixels it would cover alone, pixels it keeps, fraction hidden."""
    together = render_ids(parts, camera)
    out: dict[str, dict[str, Any]] = {}
    for part in parts:
        alone = render_ids([part], camera).mask().area
        seen = together.mask(part.name).area
        out[part.name] = {
            "alone_px": alone, "visible_px": seen,
            "occluded": 1.0 - seen / alone if alone else None,
        }
    return out


# ---------------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------------

def landmark_error(predicted: Mapping[str, Sequence[float]], reference: Mapping[str, Sequence[float]],
                   *, camera: Camera | None = None, reference_camera: Camera | None = None,
                   mm_per_px: float | None = None) -> dict[str, Any]:
    """Compare named landmarks.

    3-D points (mm) with ``camera``: millimetres are the 3-D distance and pixels
    the distance between projections (``reference_camera`` if the two differ).
    2-D points (px): pixels directly, millimetres only if ``mm_per_px`` is given.
    Landmarks present on one side only are listed in ``missing``.
    """
    shared = sorted(set(predicted) & set(reference))
    if not shared:
        raise SpatialError("no landmark appears in both sets")
    per: dict[str, dict[str, float | None]] = {}
    for name in shared:
        p, q = tuple(map(float, predicted[name])), tuple(map(float, reference[name]))
        if len(p) != len(q) or len(p) not in (2, 3):
            raise SpatialError(f"landmark {name!r} mixes dimensions")
        px: float | None = None
        mm: float | None = None
        if len(p) == 3:
            mm = math.dist(p, q)
            if camera is not None:
                px = math.dist(camera.project(p)[:2], (reference_camera or camera).project(q)[:2])  # type: ignore[arg-type]
        else:
            px = math.dist(p, q)
            mm = px * mm_per_px if mm_per_px is not None else None
        per[name] = {"px": px, "mm": mm}

    def summary(key: str) -> dict[str, float] | None:
        values = [v[key] for v in per.values() if v[key] is not None]
        if len(values) != len(per):
            return None
        return {"mean": sum(values) / len(values), "max": max(values),  # type: ignore[arg-type,type-var]
                "rms": math.sqrt(sum(v * v for v in values) / len(values))}  # type: ignore[operator]

    return {"count": len(shared), "missing": sorted(set(predicted) ^ set(reference)),
            "per_landmark": per, "px": summary("px"), "mm": summary("mm")}


# ---------------------------------------------------------------------------
# Exact clearance, sampled penetration
# ---------------------------------------------------------------------------

def _point_tri(p: Vec, a: Vec, b: Vec, c: Vec) -> tuple[float, Vec]:
    """Squared distance and closest point on a triangle (Voronoi regions)."""
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        q = a
    else:
        bp = _sub(p, b)
        d3, d4 = _dot(ab, bp), _dot(ac, bp)
        cp = _sub(p, c)
        d5, d6 = _dot(ab, cp), _dot(ac, cp)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        if d3 >= 0.0 and d4 <= d3:
            q = b
        elif d6 >= 0.0 and d5 <= d6:
            q = c
        elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 != d3:
            t = d1 / (d1 - d3)
            q = (a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2])
        elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 != d6:
            t = d2 / (d2 - d6)
            q = (a[0] + t * ac[0], a[1] + t * ac[1], a[2] + t * ac[2])
        elif va <= 0.0 and d4 >= d3 and d5 >= d6 and (d4 - d3) + (d5 - d6) > 0.0:
            t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            q = (b[0] + t * (c[0] - b[0]), b[1] + t * (c[1] - b[1]), b[2] + t * (c[2] - b[2]))
        else:
            total = va + vb + vc
            if total == 0.0:
                q = a
            else:
                v, w = vb / total, vc / total
                q = (a[0] + v * ab[0] + w * ac[0], a[1] + v * ab[1] + w * ac[1], a[2] + v * ab[2] + w * ac[2])
    d = _sub(p, q)
    return _dot(d, d), q


def _seg_seg(p1: Vec, q1: Vec, p2: Vec, q2: Vec) -> tuple[float, Vec, Vec]:
    d1, d2, r = _sub(q1, p1), _sub(q2, p2), _sub(p1, p2)
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    c, b = _dot(d1, r), _dot(d1, d2)
    denom = a * e - b * b
    s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom > 1e-18 else 0.0
    t = (b * s + f) / e if e > 0.0 else 0.0
    if t < 0.0:
        t, s = 0.0, min(1.0, max(0.0, -c / a)) if a > 0.0 else 0.0
    elif t > 1.0:
        t, s = 1.0, min(1.0, max(0.0, (b - c) / a)) if a > 0.0 else 0.0
    x = (p1[0] + s * d1[0], p1[1] + s * d1[1], p1[2] + s * d1[2])
    y = (p2[0] + t * d2[0], p2[1] + t * d2[1], p2[2] + t * d2[2])
    d = _sub(x, y)
    return _dot(d, d), x, y


def _seg_hits_tri(p: Vec, q: Vec, a: Vec, b: Vec, c: Vec) -> float | None:
    """Parameter in [0, 1] where segment pq crosses the triangle plane inside it."""
    e1, e2, d = _sub(b, a), _sub(c, a), _sub(q, p)
    n = _cross(e1, e2)
    det = -_dot(d, n)
    scale = math.sqrt(_dot(n, n) * _dot(d, d))
    if abs(det) <= 1e-12 * scale or scale == 0.0:
        return None
    ap = _sub(p, a)
    t = _dot(ap, n) / det
    if t < 0.0 or t > 1.0:
        return None
    m = _cross(ap, d)
    u, v = _dot(e2, m) / det, -_dot(e1, m) / det
    return t if u >= -1e-9 and v >= -1e-9 and u + v <= 1.0 + 1e-9 else None


def _tri_tri(t1: tuple[Vec, Vec, Vec], t2: tuple[Vec, Vec, Vec], best: float) -> tuple[float, Vec, Vec]:
    out = (best, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    e1 = ((t1[0], t1[1]), (t1[1], t1[2]), (t1[2], t1[0]))
    e2 = ((t2[0], t2[1]), (t2[1], t2[2]), (t2[2], t2[0]))
    for p in t1:
        d, q = _point_tri(p, *t2)
        if d < out[0]:
            out = (d, p, q)
    for p in t2:
        d, q = _point_tri(p, *t1)
        if d < out[0]:
            out = (d, q, p)
    for p, q in e1:
        for r, s in e2:
            d, x, y = _seg_seg(p, q, r, s)
            if d < out[0]:
                out = (d, x, y)
    if out[0] > 0.0 and _box_gap2(_tri_box(*t1), _tri_box(*t2)) == 0.0:
        for edges, tri in ((e1, t2), (e2, t1)):
            for p, q in edges:
                t = _seg_hits_tri(p, q, *tri)
                if t is not None:
                    x = tuple(p[k] + t * (q[k] - p[k]) for k in range(3))
                    return 0.0, x, x  # type: ignore[return-value]
    return out


Box = tuple[float, float, float, float, float, float]


def _union(boxes: Iterable[Box]) -> Box:
    lo0, lo1, lo2, hi0, hi1, hi2 = zip(*boxes)
    return (min(lo0), min(lo1), min(lo2), max(hi0), max(hi1), max(hi2))


def _tri_box(a: Vec, b: Vec, c: Vec) -> Box:
    return (min(a[0], b[0], c[0]), min(a[1], b[1], c[1]), min(a[2], b[2], c[2]),
            max(a[0], b[0], c[0]), max(a[1], b[1], c[1]), max(a[2], b[2], c[2]))


def _box_gap2(a: Box, b: Box) -> float:
    x = max(a[0] - b[3], b[0] - a[3], 0.0)
    y = max(a[1] - b[4], b[1] - a[4], 0.0)
    z = max(a[2] - b[5], b[2] - a[5], 0.0)
    return x * x + y * y + z * z


TIE = 1.0 - 1e-9  # skip candidates that could only improve the answer by rounding noise


class SurfaceIndex:
    """Bounding-volume tree over a closed mesh: nearest surface, inside test, crossings."""

    LEAF = 3

    def __init__(self, mesh: Mesh, triangles: Sequence[tuple[int, int, int]] | None = None):
        v = mesh.vertices
        self.mesh = mesh
        self.tris = [(v[a], v[b], v[c]) for a, b, c in (mesh.triangles if triangles is None else triangles)]
        if not self.tris:
            raise SpatialError("cannot index a mesh without triangles")
        boxes = self.boxes = [_tri_box(*t) for t in self.tris]
        mids = [(b[0] + b[3], b[1] + b[4], b[2] + b[5]) for b in boxes]

        def build(items: list[int]) -> tuple[Box, Any, Any]:
            box = _union(boxes[i] for i in items)
            if len(items) <= self.LEAF:
                return (box, None, items)
            axis = max(range(3), key=lambda k: box[k + 3] - box[k])
            items.sort(key=lambda i: mids[i][axis])
            half = len(items) // 2
            return (box, build(items[:half]), build(items[half:]))

        self.root = build(list(range(len(self.tris))))

    def nearest(self, p: Vec) -> float:
        """Unsigned distance from ``p`` to the surface."""
        pb: Box = (*p, *p)
        best = math.inf
        stack = [(_box_gap2(pb, self.root[0]), self.root)]
        while stack:
            gap, (_, left, right) = stack.pop()
            if gap >= best:
                continue
            if left is None:
                for i in right:
                    best = min(best, _point_tri(p, *self.tris[i])[0])
                continue
            pair = sorted(((_box_gap2(pb, n[0]), n) for n in (left, right)), key=lambda g: -g[0])
            stack.extend(pair)
        return math.sqrt(best)

    def crossings(self, p: Vec, q: Vec) -> list[float]:
        """Sorted parameters where segment pq pierces the surface."""
        d = _sub(q, p)
        slopes = [(k, p[k], 1.0 / d[k]) if abs(d[k]) > 1e-15 else (k, p[k], 0.0) for k in range(3)]

        def misses(box: Box) -> bool:
            enter, leave = 0.0, 1.0
            for k, start, inverse in slopes:
                lo, hi = box[k] - 1e-9 - start, box[k + 3] + 1e-9 - start
                if inverse == 0.0:
                    if lo > 0.0 or hi < 0.0:
                        return True
                    continue
                lo, hi = lo * inverse, hi * inverse
                if lo > hi:
                    lo, hi = hi, lo
                enter, leave = max(enter, lo), min(leave, hi)
            return enter > leave

        hits: list[float] = []
        stack = [self.root]
        while stack:
            box, left, right = stack.pop()
            if misses(box):
                continue
            if left is None:
                for i in right:
                    t = _seg_hits_tri(p, q, *self.tris[i])
                    if t is not None:
                        hits.append(t)
            else:
                stack += (left, right)
        return sorted(hits)

    def contains(self, p: Vec) -> bool:
        """Outside if the first skew ray says so; inside needs two of three to agree."""
        box = self.root[0]
        if any(p[k] < box[k] or p[k] > box[k + 3] for k in range(3)):
            return False
        reach = 2.0 * math.dist(box[:3], box[3:]) + 1.0
        odd = cast = 0
        for d in ((0.5398, 0.2713, 0.7969), (-0.3331, 0.8747, -0.3520), (0.1279, -0.6143, -0.7786)):
            q = (p[0] + d[0] * reach, p[1] + d[1] * reach, p[2] + d[2] * reach)
            hits = self.crossings(p, q)
            distinct = sum(1 for i, t in enumerate(hits) if i == 0 or t - hits[i - 1] > 1e-10)
            odd += distinct % 2
            cast += 1
            if odd == 0 or (cast == 2 and odd == 2):
                break
        return odd >= 2


def _bounds(mesh: Mesh) -> Box:
    if not mesh.vertices or not mesh.triangles:
        raise SpatialError("mesh is empty")
    xs, ys, zs = zip(*mesh.vertices)
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _tris_box(mesh: Mesh, triangles: Sequence[tuple[int, int, int]]) -> Box:
    return _union((*mesh.vertices[i], *mesh.vertices[i]) for i in {i for t in triangles for i in t})


def _near(mesh: Mesh, box: Box, reach: float) -> list[tuple[int, int, int]]:
    v, r2 = mesh.vertices, reach * reach
    keep = []
    for tri in mesh.triangles:
        if _box_gap2(_tri_box(v[tri[0]], v[tri[1]], v[tri[2]]), box) <= r2:
            keep.append(tri)
    return keep


def clearance(a: Mesh, b: Mesh) -> dict[str, Any]:
    """Exact minimum gap between two closed triangle meshes, and overlap if any.

    ``gap_mm`` is 0 when surfaces touch or cross. ``penetration_mm`` is how deep
    one solid reaches into the other (a sampled lower bound, 0 for plain contact).
    ``witness`` is the pair of closest points.
    """
    box_a, box_b = _bounds(a), _bounds(b)
    # Any pair of surface points bounds the gap from above, and that prunes the rest.
    probe_a = min(a.vertices, key=lambda p: _box_gap2((*p, *p), box_b))
    probe_b = min(b.vertices, key=lambda p: math.dist(p, probe_a))
    probe_a = min(a.vertices, key=lambda p: math.dist(p, probe_b))
    reach = math.dist(probe_a, probe_b)
    near_a = _near(a, box_b, reach)
    near_b = _near(b, _tris_box(a, near_a), reach) if near_a else []
    near_a = _near(a, _tris_box(b, near_b), reach) if near_b else []
    best = reach * reach
    witness: tuple[Vec, Vec] = (probe_a, probe_b)
    if near_a and near_b and best > 0.0:
        ia, ib = SurfaceIndex(a, near_a), SurfaceIndex(b, near_b)
        stack = [(_box_gap2(ia.root[0], ib.root[0]), ia.root, ib.root)]
        while stack:
            gap, na, nb = stack.pop()
            if gap >= best * TIE:
                continue
            if na[1] is None and nb[1] is None:
                for i in na[2]:
                    for j in nb[2]:
                        if _box_gap2(ia.boxes[i], ib.boxes[j]) >= best * TIE:
                            continue
                        d, x, y = _tri_tri(ia.tris[i], ib.tris[j], best)
                        if d < best:
                            best, witness = d, (x, y)
                continue
            size = lambda n: -1.0 if n[1] is None else sum(n[0][k + 3] - n[0][k] for k in range(3))  # noqa: E731
            if size(na) >= size(nb):
                pairs = [(_box_gap2(c[0], nb[0]), c, nb) for c in na[1:]]
            else:
                pairs = [(_box_gap2(na[0], c[0]), na, c) for c in nb[1:]]
            pairs.sort(key=lambda p: -p[0])
            stack.extend(pairs)
    gap_mm = math.sqrt(best)
    depth = 0.0
    # Flush faces leave the two boxes sharing no volume, so nothing can reach inside.
    if all(min(box_a[k + 3], box_b[k + 3]) - max(box_a[k], box_b[k]) > 1e-9 for k in range(3)):
        depth = _penetration(a, b, box_a, box_b, touching=gap_mm <= 1e-9)
    return {"gap_mm": 0.0 if depth > 0.0 else gap_mm, "penetration_mm": depth,
            "witness": [list(witness[0]), list(witness[1])]}


def _penetration(a: Mesh, b: Mesh, box_a: Box, box_b: Box, *, touching: bool) -> float:
    if not touching:
        # Surfaces are apart: either disjoint or one solid swallows the other.
        for inner, outer, inner_box, outer_box in ((a, b, box_a, box_b), (b, a, box_b, box_a)):
            if all(inner_box[k] >= outer_box[k] and inner_box[k + 3] <= outer_box[k + 3] for k in range(3)):
                index = SurfaceIndex(outer)
                if index.contains(inner.vertices[0]):
                    return max(index.nearest(p) for p in inner.vertices)
        return 0.0
    ia, ib = SurfaceIndex(a), SurfaceIndex(b)
    diag = min(math.dist(box_a[:3], box_a[3:]), math.dist(box_b[:3], box_b[3:]))
    deepest = 0.0
    for mesh, own, other, other_box in ((a, ia, ib, box_b), (b, ib, ia, box_a)):
        near = _near(mesh, other_box, 0.0)
        v = mesh.vertices
        samples: list[Vec] = [v[i] for i in sorted({i for tri in near for i in tri})]
        for i, j in sorted({(min(p), max(p)) for t in near for p in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}):
            cuts = other.crossings(v[i], v[j])
            if cuts:
                stops = [0.0, *cuts, 1.0]
                for s, t in zip(stops, stops[1:]):
                    if t - s > 1e-9:
                        m = (s + t) / 2.0
                        samples.append(tuple(v[i][k] + m * (v[j][k] - v[i][k]) for k in range(3)))  # type: ignore[arg-type]
        for tri in near:
            p, q, r = (v[i] for i in tri)
            n = _cross(_sub(q, p), _sub(r, p))
            length = math.sqrt(_dot(n, n))
            if length > 1e-12:
                push = 1e-3 * diag / length
                samples.append(tuple((p[k] + q[k] + r[k]) / 3.0 - push * n[k] for k in range(3)))  # type: ignore[arg-type]
        centre = mass_properties(mesh)["centroid_mm"]
        samples.append(tuple(centre))  # type: ignore[arg-type]
        for p in samples:
            if all(other_box[k] < p[k] < other_box[k + 3] for k in range(3)):
                if other.contains(p):
                    d = other.nearest(p)
                    if d > max(deepest, 1e-9) and (own.contains(p) or own.nearest(p) < 1e-7):
                        deepest = d
    return deepest


# ---------------------------------------------------------------------------
# Mass, contact, support
# ---------------------------------------------------------------------------

def mass_properties(mesh: Mesh, density_g_cm3: float = 1.0) -> dict[str, Any]:
    """Volume, mass and centroid of a closed solid by the divergence theorem."""
    origin = mesh.vertices[0] if mesh.vertices else (0.0, 0.0, 0.0)
    total, moment = 0.0, [0.0, 0.0, 0.0]
    for tri in mesh.triangles:
        a, b, c = (_sub(mesh.vertices[i], origin) for i in tri)
        vol = _dot(a, _cross(b, c)) / 6.0
        total += vol
        for k in range(3):
            moment[k] += vol * (a[k] + b[k] + c[k]) / 4.0
    if abs(total) < 1e-12:
        raise SpatialError("solid has no volume")
    return {"volume_mm3": total, "mass_g": total * density_g_cm3 / 1000.0,
            "centroid_mm": [origin[k] + moment[k] / total for k in range(3)]}


def _hull(points: Iterable[Vec2]) -> list[Vec2]:
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts
    chains = []
    for seq in (pts, pts[::-1]):
        chain: list[Vec2] = []
        for p in seq:
            while len(chain) > 1 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                      - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])) <= 1e-12:
                chain.pop()
            chain.append(p)
        chains.append(chain[:-1])
    return chains[0] + chains[1]


def support_report(parts: Sequence[MeshPart], *, ground_z: float = 0.0, contact_tol_mm: float = 0.05,
                   densities: Mapping[str, float] | None = None,
                   gaps: Mapping[tuple[str, str], float] | None = None) -> dict[str, Any]:
    """Which parts are held up, and does the whole balance on its footprint?

    A part is supported if it reaches the ground plane or touches (within
    ``contact_tol_mm``) a supported part. ``margin_mm`` is the distance from the
    centre of mass to the edge of the support polygon: negative means it tips.
    """
    lows = {p.name: min(v[2] for v in p.mesh.vertices) for p in parts}
    touching: dict[str, set[str]] = {p.name: set() for p in parts}
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            gap = gaps.get((a.name, b.name)) if gaps else None
            if gap is None:
                far = math.sqrt(_box_gap2(_bounds(a.mesh), _bounds(b.mesh)))
                gap = far if far > contact_tol_mm else clearance(a.mesh, b.mesh)["gap_mm"]
            if gap <= contact_tol_mm:
                touching[a.name].add(b.name)
                touching[b.name].add(a.name)
    grounded = {n for n, z in lows.items() if abs(z - ground_z) <= contact_tol_mm}
    held, queue = set(grounded), sorted(grounded)
    while queue:
        for other in sorted(touching[queue.pop()] - held):
            held.add(other)
            queue.append(other)
    mass, moment = 0.0, [0.0, 0.0, 0.0]
    for p in parts:
        props = mass_properties(p.mesh, (densities or {}).get(p.name, 1.0))
        mass += props["mass_g"]
        for k in range(3):
            moment[k] += props["mass_g"] * props["centroid_mm"][k]
    com = [m / mass for m in moment]
    foot = _hull((v[0], v[1]) for p in parts if p.name in grounded
                 for v in p.mesh.vertices if abs(v[2] - ground_z) <= contact_tol_mm)
    margin: float | None = None
    if len(foot) >= 3:
        margin = math.inf
        for (x0, y0), (x1, y1) in zip(foot, foot[1:] + foot[:1]):
            cross = (x1 - x0) * (com[1] - y0) - (y1 - y0) * (com[0] - x0)
            margin = min(margin, cross / math.hypot(x1 - x0, y1 - y0))
    return {
        "grounded": sorted(grounded), "floating": sorted(set(lows) - held),
        "below_ground_mm": max(0.0, ground_z - min(lows.values())),
        "contacts": sorted([a, b] for a, near in touching.items() for b in near if a < b),
        "mass_g": mass, "center_of_mass_mm": com, "margin_mm": margin,
    }


# ---------------------------------------------------------------------------
# Measure, gate, seal, verify
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tolerances:
    """Limits. ``None`` means "not asked for"; anything set must be measured to pass."""

    require_watertight: bool = True
    max_penetration_mm: float | None = 0.0
    min_clearance_mm: float | None = None
    require_supported: bool = False
    min_support_margin_mm: float | None = None
    min_silhouette_iou: float | None = None
    max_landmark_px: float | None = None
    max_landmark_mm: float | None = None
    max_occlusion: dict[str, float] = field(default_factory=dict)
    headroom: tuple[float, float] | None = None
    bbox_height: tuple[float, float] | None = None
    allow_clipping: bool = True


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SpatialError("measurement is not finite")
        return round(value, 6) + 0.0
    if isinstance(value, Mapping):
        return {str(k): _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return value


def measure(parts: Sequence[MeshPart], *, camera: Camera | None = None,
            reference_silhouette: Mask | None = None,
            landmarks: Mapping[str, Vec] | None = None,
            reference_landmarks: Mapping[str, Vec] | None = None,
            ground_z: float | None = None, contact_tol_mm: float = 0.05,
            densities: Mapping[str, float] | None = None,
            exact_within_mm: float | None = None,
            skip_pairs: Iterable[tuple[str, str]] = ()) -> dict[str, Any]:
    """Take every measurement the inputs allow. ``skip_pairs`` are recorded, not hidden.

    Pairs whose bounding boxes are more than ``exact_within_mm`` apart keep that
    box distance, a safe lower bound on the gap, and are marked ``exact: false``.
    """
    names = [p.name for p in parts]
    if not parts or len(set(names)) != len(names):
        raise SpatialError("parts must be non-empty with unique names")
    skipped = {frozenset(p) for p in skip_pairs}
    unknown = {n for pair in skipped for n in pair} - set(names)
    if unknown:
        raise SpatialError(f"skip_pairs names unknown parts: {sorted(unknown)}")
    out: dict[str, Any] = {"parts": {}, "pairs": [],
                           "skipped_pairs": sorted(sorted(p) for p in skipped)}
    for p in parts:
        solid = {"triangles": len(p.mesh.triangles), "open_edges": count_non_manifold_edges(p.mesh),
                 "outward": signed_volume(p.mesh) > 0.0}
        solid.update(mass_properties(p.mesh, (densities or {}).get(p.name, 1.0)))
        out["parts"][p.name] = solid
    gaps: dict[tuple[str, str], float] = {}
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            if frozenset((a.name, b.name)) in skipped:
                continue
            apart = math.sqrt(_box_gap2(_bounds(a.mesh), _bounds(b.mesh)))
            if exact_within_mm is not None and apart > max(exact_within_mm, contact_tol_mm):
                c = {"gap_mm": math.floor(apart * 1e6) / 1e6, "penetration_mm": 0.0, "exact": False}  # a bound rounds down
            else:
                c = {**clearance(a.mesh, b.mesh), "exact": True}
            gaps[(a.name, b.name)] = c["gap_mm"]
            out["pairs"].append({"a": a.name, "b": b.name, **c})
    if ground_z is not None:
        out["support"] = support_report(parts, ground_z=ground_z, contact_tol_mm=contact_tol_mm,
                                        densities=densities, gaps=gaps)
    if camera is not None:
        silhouette = render_ids(parts, camera).mask()
        out["framing"] = framing(silhouette) if silhouette.area else None
        out["occlusion"] = occlusion(parts, camera)
        if reference_silhouette is not None:
            out["silhouette_iou"] = mask_iou(silhouette, reference_silhouette)
    if landmarks is not None and reference_landmarks is not None:
        out["landmarks"] = landmark_error(landmarks, reference_landmarks, camera=camera)
    return _rounded(out)


def make_check(name: str, value: Any, op: str, limit: Any) -> dict[str, Any]:
    """One gate line. ``None`` (not measured) never passes."""
    good = value is not None and {
        "<=": lambda: value <= limit, ">=": lambda: value >= limit, "==": lambda: value == limit,
        "in": lambda: limit[0] <= value <= limit[1]}[op]()
    return {"check": name, "value": value, "op": op,
            "limit": list(limit) if isinstance(limit, tuple) else limit, "passed": bool(good)}


def gate(m: Mapping[str, Any], tol: Tolerances) -> list[dict[str, Any]]:
    """Compare measurements with limits. A limit without a measurement fails."""
    checks: list[dict[str, Any]] = []

    def check(name: str, value: Any, op: str, limit: Any) -> None:
        checks.append(make_check(name, value, op, limit))

    pairs, support = m.get("pairs", []), m.get("support") or {}
    if tol.require_watertight:
        for name, part in m["parts"].items():
            check(f"watertight:{name}", part["open_edges"] if part["outward"] else -1, "==", 0)
    for p in pairs:
        if tol.max_penetration_mm is not None:
            check(f"penetration_mm:{p['a']}/{p['b']}", p["penetration_mm"], "<=", tol.max_penetration_mm)
        if tol.min_clearance_mm is not None:
            check(f"clearance_mm:{p['a']}/{p['b']}", p["gap_mm"], ">=", tol.min_clearance_mm)
    if tol.require_supported:
        floating = support.get("floating")
        check("floating_parts", None if floating is None else len(floating), "==", 0)
        check("below_ground_mm", support.get("below_ground_mm"), "<=", tol.max_penetration_mm or 0.0)
    if tol.min_support_margin_mm is not None:
        check("support_margin_mm", support.get("margin_mm"), ">=", tol.min_support_margin_mm)
    if tol.min_silhouette_iou is not None:
        check("silhouette_iou", m.get("silhouette_iou"), ">=", tol.min_silhouette_iou)
    marks = m.get("landmarks") or {}
    for unit, limit in (("px", tol.max_landmark_px), ("mm", tol.max_landmark_mm)):
        if limit is not None:
            check(f"landmark_max_{unit}", (marks.get(unit) or {}).get("max"), "<=", limit)
            check(f"landmarks_missing_{unit}", len(marks["missing"]) if marks else None, "==", 0)
    for name, limit in sorted(tol.max_occlusion.items()):
        check(f"occluded:{name}", ((m.get("occlusion") or {}).get(name) or {}).get("occluded"), "<=", limit)
    frame = m.get("framing") or {}
    if tol.headroom is not None:
        check("headroom", frame.get("headroom"), "in", tuple(tol.headroom))
    if tol.bbox_height is not None:
        check("bbox_height", frame.get("bbox_height"), "in", tuple(tol.bbox_height))
    if not tol.allow_clipping:
        check("clipped_borders", len(frame["clipped"]) if frame else None, "==", 0)
    return checks


def _verdict(checks: Sequence[Mapping[str, Any]]) -> str:
    return "pass" if checks and all(c["passed"] for c in checks) else "reject"


def build_spatial_receipt(parts: Sequence[MeshPart], tolerances: Tolerances = Tolerances(), *,
                          title: str = "", signing_key: str = "", extra: Mapping[str, Any] | None = None,
                          **measure_args: Any) -> dict[str, Any]:
    """Measure, gate and seal. Keyword arguments go to :func:`measure`."""
    camera = measure_args.get("camera")
    measurements = measure(parts, **measure_args)
    checks = gate(measurements, tolerances)
    return build_signed_receipt(TOOL, {
        "title": title,
        "geometry_sha256": {p.name: mesh_hash(p.mesh) for p in parts},
        "camera": _rounded(asdict(camera)) if camera is not None else None,
        "tolerances": _rounded(asdict(tolerances)),
        "measurements": measurements,
        "checks": checks,
        "verdict": _verdict(checks),
        "extra": _rounded(dict(extra or {})),
    }, signing_key=signing_key)


def by_check(checks: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Checks in name order. Saving a receipt sorts its keys, which reorders the gate's own list."""
    return sorted(checks, key=lambda c: str(c["check"]))


def verify_spatial_receipt(receipt: Mapping[str, Any], *, parts: Sequence[MeshPart] | None = None,
                           signing_key: str = "", **measure_args: Any) -> tuple[bool, list[str]]:
    """Check the seal, then redo the gate; with ``parts``, redo the measurements too.

    Re-hashing an edited verdict does not help a forger: the checks are recomputed
    from the recorded measurements, and those from the geometry when it is given.
    """
    ok, errors = verify_signed_receipt(dict(receipt), expected_tool=TOOL, signing_key=signing_key)
    if not ok:
        return False, errors
    known = {f.name for f in fields(Tolerances)}
    raw = {k: tuple(v) if isinstance(v, list) else v for k, v in receipt["tolerances"].items() if k in known}
    checks = gate(receipt["measurements"], Tolerances(**raw))
    if by_check(checks) != by_check(receipt["checks"]):
        errors.append("recorded checks do not follow from the recorded measurements")
    if _verdict(checks) != receipt["verdict"]:
        errors.append(f"verdict should be {_verdict(checks)!r}, receipt says {receipt['verdict']!r}")
    if parts is not None:
        if {p.name: mesh_hash(p.mesh) for p in parts} != receipt["geometry_sha256"]:
            errors.append("geometry does not match the hashes in the receipt")
        elif measure(parts, **measure_args) != receipt["measurements"]:
            errors.append("measuring the geometry again gives different numbers")
    return not errors, errors
