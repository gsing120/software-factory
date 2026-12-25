"""Measure a finished human portrait by anatomy instead of by impression.

HQI grades structure (part counts, texture sizes) and says in its own docstring
that it cannot see pixels. This module only sees pixels. Given a PNG and the
camera that made it, it finds each anatomical region by projecting the CC0 hm08
mesh, then measures what is really in the picture there: where the irises, the
mouth line and the face outline landed, how skin colour changes between zones,
how much texture there is at each physical scale, how bright the sclera is.

``compare`` puts a candidate beside a reference image and ranks the differences,
largest first, which is what the render -> score -> critique loop needs.

What this is not: a realism score. The reference is itself a render, so "closer
to the reference" means closer to an image Gurvir called decent. His eyes decide.

Standard library only. Coordinates match ``human_opus56``: metres, z up, the
face looks along -y, +x is the subject's left.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .human_v9 import TIER1, dna_vertices, load_model
from .materials import decode_png_rgba, delta_e_2000, srgb_to_lab
from .render import CameraSpec, project_point
from .spatial_receipts import Mask, mask_iou

Vec = tuple[float, float, float]
SCHEMA = "human-score/1"

EYES: dict[str, Vec] = {"iris_left": (0.0293, -0.1304, 1.6222),
                        "iris_right": (-0.0293, -0.1304, 1.6222)}
IRIS_DEPTH = 0.0139     # iris plane in front of the eye centre
IRIS_R = 0.0059
# zone: (x, z, radius) in metres; the surface point is found on the mesh
ZONES: dict[str, tuple[float, float, float]] = {
    "forehead": (0.0, 1.668, 0.0070), "nose": (0.0, 1.583, 0.0040),
    "cheek_left": (0.043, 1.588, 0.0070), "cheek_right": (-0.043, 1.588, 0.0070),
    "jaw_left": (0.040, 1.552, 0.0055), "jaw_right": (-0.040, 1.552, 0.0055),
    "chin": (0.0, 1.5215, 0.0055), "neck": (0.0, 1.478, 0.0060),
    "lip_lower": (0.0, 1.5455, 0.0022)}
LIP_SEAM_Z = 1.5512     # deepest point between the lips on the mesh midline
SKIN = ("forehead", "nose", "cheek_left", "cheek_right", "jaw_left",
        "jaw_right", "chin")
BANDS_MM = (0.6, 1.2, 2.4, 4.8)     # each band is the detail between s/2 and s
OUTLINE_Z = tuple(round(1.535 + 0.005 * k, 3) for k in range(14))


def camera(position: Vec, target: Vec, half_height_tan: float, width: int,
           height: int) -> CameraSpec:
    """A repo camera from the ``tan`` convention used by ``human_opus56``."""
    f_px = height * 0.5 / half_height_tan
    return CameraSpec(name="score", position=position, target=target,
                      focal_mm=85.0,
                      sensor_width_mm=85.0 * width / f_px, width=width,
                      height=height)


def reference_camera(width: int = 640, height: int = 800) -> CameraSpec:
    """Camera of tier1_portrait_v2.png, from render_v2.py. Its mesh is ours
    moved down 0.8 m (rms 2e-12 mm), so only z changes. Blender applies the
    36 mm sensor to the longer side."""
    a = math.radians(7.5)
    pos = (1.08 * math.sin(a), -0.055 - 1.08 * math.cos(a), 1.622)
    return camera(pos, (0.0, -0.055, 1.578), 18.0 / 85.0, width, height)


@dataclass
class Picture:
    width: int
    height: int
    rgba: bytes
    sha256: str

    @classmethod
    def load(cls, path: Path | str) -> "Picture":
        data = Path(path).read_bytes()
        w, h, rgba = decode_png_rgba(data)
        return cls(w, h, rgba, hashlib.sha256(data).hexdigest())

    def rgb(self, x: int, y: int) -> tuple[float, float, float]:
        x = min(max(x, 0), self.width - 1)
        y = min(max(y, 0), self.height - 1)
        i = (y * self.width + x) * 4
        return (self.rgba[i] / 255, self.rgba[i + 1] / 255,
                self.rgba[i + 2] / 255)

    def luma(self, x: int, y: int) -> float:
        r, g, b = self.rgb(x, y)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b


_cache: dict[str, Any] = {}


def _front() -> list[Vec]:
    """Body vertices of the head, facing the camera side."""
    if "front" not in _cache:
        model, _ = load_model(TIER1)
        verts = dna_vertices(model)
        ids = {int(t.split("/")[0]) - 1 for g, f in model["faces"]
               if g == "body" for t in f}
        _cache["front"] = [verts[i] for i in ids
                           if verts[i][2] > 1.40 and verts[i][1] < -0.02]
    return _cache["front"]


def surface_point(x: float, z: float) -> Vec:
    """Front-most mesh depth near (x, z), distance weighted."""
    near = sorted(_front(), key=lambda v: (v[0] - x) ** 2 + (v[2] - z) ** 2)[:12]
    front = min(v[1] for v in near)
    near = [v for v in near if v[1] < front + 0.012]
    w = [1 / ((v[0] - x) ** 2 + (v[2] - z) ** 2 + 1e-7) for v in near]
    return (x, sum(a * v[1] for a, v in zip(w, near)) / sum(w), z)


def px_per_mm(cam: CameraSpec, p: Vec) -> float:
    f_px = cam.focal_mm / cam.sensor_width_mm * cam.width
    return f_px / project_point(p, cam)[2] / 1000


def _disc(cx: float, cy: float, r: float) -> Iterable[tuple[int, int]]:
    for y in range(math.floor(cy - r), math.ceil(cy + r) + 1):
        for x in range(math.floor(cx - r), math.ceil(cx + r) + 1):
            if (x + .5 - cx) ** 2 + (y + .5 - cy) ** 2 <= r * r:
                yield x, y


# ---------------------------------------------------------------- landmarks
def find_iris(pic: Picture, cx: float, cy: float, r: float,
              reach: float) -> tuple[float, float, float]:
    """Centre of the dark disc whose *lower* rim best separates iris from
    sclera. The upper lid hides the top of an iris, so a whole-disc match is
    pulled down by about half a radius (measured: 5 px on the reference).
    Returns (x, y, contrast)."""
    # steps from the middle of a pixel, so the discs are centred there too
    inner = [(dx, dy) for dx, dy in _disc(.5, .5, 0.97 * r)
             if dy > 0.05 * r and dx * dx + dy * dy > (0.60 * r) ** 2]
    outer = [(dx, dy) for dx, dy in _disc(.5, .5, 1.28 * r)
             if dy > 0.05 * r and dx * dx + dy * dy > (1.04 * r) ** 2]
    x0, y0 = math.floor(cx - reach), math.floor(cy - reach)
    n = math.ceil(2 * reach) + 1
    pad = math.ceil(1.7 * r) + 2
    lum = {(x, y): pic.luma(x, y)
           for y in range(y0 - pad, y0 + n + pad)
           for x in range(x0 - pad, x0 + n + pad)}
    grid = {}
    for y in range(y0, y0 + n):
        for x in range(x0, x0 + n):
            a = sum(lum[x + i, y + j] for i, j in inner) / len(inner)
            b = sum(lum[x + i, y + j] for i, j in outer) / len(outer)
            grid[x, y] = b - a
    (bx, by), best = max(grid.items(), key=lambda kv: kv[1])

    def peak(lo: float | None, hi: float | None) -> float:
        if lo is None or hi is None or 2 * best - lo - hi < 1e-9:
            return 0.0
        return 0.5 * (hi - lo) / (2 * best - lo - hi)
    fx = peak(grid.get((bx - 1, by)), grid.get((bx + 1, by)))
    fy = peak(grid.get((bx, by - 1)), grid.get((bx, by + 1)))
    return bx + 0.5 + fx, by + 0.5 + fy, best


def find_mouth_line(pic: Picture, cx: float, cy: float, half: float,
                    reach: float) -> tuple[float, float]:
    """Row of the darkest horizontal seam near (cx, cy), and its depth."""
    cols = range(math.floor(cx - half), math.ceil(cx + half) + 1)
    rows = [statistics.fmean(pic.luma(x, y) for x in cols)
            for y in range(math.floor(cy - reach), math.ceil(cy + reach) + 1)]
    k = min(range(len(rows)), key=rows.__getitem__)
    around = statistics.fmean(rows[max(0, k - 6):k + 7])
    return math.floor(cy - reach) + k + 0.5, around - rows[k]


def _outline(pic: Picture, cy: float, cx: float, floor: float) -> tuple[float, float]:
    """Left and right edge of the subject on one row, scanning inward. The
    backdrop is tracked as the scan moves, so a lit gradient is not an edge,
    and three rows are averaged so that one noisy pixel is not one either."""
    y, ends = int(cy), []

    def px(x: int) -> list[float]:
        rows = [pic.rgb(x, y + k) for k in (-1, 0, 1)]
        return [sum(r[c] for r in rows) / 3 for c in range(3)]
    for start, step in ((0, 1), (pic.width - 1, -1)):
        seen = [px(start + step * k) for k in range(16)]
        k, run = 16, 0
        while k < pic.width and (start + step * k - cx) * step < 0:
            seen.append(px(start + step * k))
            near = seen[max(0, k - 15 - run):k - 3 - run]
            bg = [statistics.fmean(q[c] for q in near) for c in range(3)]
            d = max(abs(a - b) for a, b in zip(seen[k], bg))
            run = run + 1 if d > floor else 0
            if run == 4:
                break
            k += 1
        x = start + step * (k - 3)
        ends.append(x + (0 if step > 0 else 1))
    return float(ends[0]), float(ends[1])


def mesh_outline(cam: CameraSpec, z: float) -> tuple[float, float, float]:
    """Projected left and right extent of the bare mesh at height ``z``."""
    if "rings" not in _cache:
        model, _ = load_model(TIER1)
        verts = dna_vertices(model)
        edges = set()
        for g, f in model["faces"]:
            if g == "body":
                ids = [int(t.split("/")[0]) - 1 for t in f]
                edges.update((min(a, b), max(a, b))
                             for a, b in zip(ids, ids[1:] + ids[:1]))
        _cache["rings"] = [(verts[a], verts[b]) for a, b in edges
                           if max(verts[a][2], verts[b][2]) > 1.40
                           and abs(verts[a][0]) < 0.16]
    xs, ys = [], []
    for a, b in _cache["rings"]:
        if (a[2] - z) * (b[2] - z) <= 0 and a[2] != b[2]:
            t = (z - a[2]) / (b[2] - a[2])
            p = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
            sx, sy, _ = project_point(p, cam)
            xs.append(sx)
            ys.append(sy)
    k0, k1 = xs.index(min(xs)), xs.index(max(xs))
    return xs[k0], xs[k1], (ys[k0] + ys[k1]) / 2


def _silhouette_iou(pic: Picture, cam: CameraSpec) -> float:
    """Picture against bare mesh from jaw to ear top, where neither hair nor
    collar covers the outline. Uses the shared ``spatial_receipts`` masks."""
    want, got = bytearray(), bytearray()
    knots = [mesh_outline(cam, z) for z in OUTLINE_Z]
    knots.sort(key=lambda k: k[2])
    for y in range(math.ceil(knots[0][2]), math.floor(knots[-1][2])):
        for a, b in zip(knots, knots[1:]):
            if a[2] <= y <= b[2]:
                t = (y - a[2]) / max(b[2] - a[2], 1e-9)
                left, right = (a[k] + t * (b[k] - a[k]) for k in (0, 1))
                break
        spans = ((want, (left, right)),
                 (got, _outline(pic, y, (left + right) / 2, 0.055)))
        for buf, (lo, hi) in spans:
            buf += bytes(lo <= x + .5 <= hi for x in range(pic.width))
    rows = len(want) // pic.width
    return mask_iou(Mask(pic.width, rows, bytes(want)),
                    Mask(pic.width, rows, bytes(got)))


# -------------------------------------------------------------------- skin
def _bands(pic: Picture, cx: float, cy: float, r: float,
           scale: float) -> list[float]:
    """RMS log-luminance detail in octave bands of physical size, percent."""
    pts = list(_disc(cx, cy, r))
    big = max(1, round(BANDS_MM[-1] * scale / 2))
    x0, x1 = int(cx - r) - big - 2, int(cx + r) + big + 3
    y0, y1 = int(cy - r) - big - 2, int(cy + r) + big + 3
    w = x1 - x0
    integral = [[0.0] * (w + 1)]
    for y in range(y0, y1):
        run, prev, row = 0.0, integral[-1], [0.0]
        for i, x in enumerate(range(x0, x1)):
            run += math.log(pic.luma(x, y) + 0.02)
            row.append(prev[i + 1] + run)
        integral.append(row)

    def box(x: int, y: int, h: int) -> float:
        a, b = x - x0 - h, x - x0 + h + 1
        c, d = y - y0 - h, y - y0 + h + 1
        return (integral[d][b] - integral[c][b] - integral[d][a]
                + integral[c][a]) / ((2 * h + 1) ** 2)
    out = []
    for mm in BANDS_MM:
        lo, hi = (max(0, round((mm * scale * k - 1) / 2)) for k in (.5, 1))
        if hi <= lo:     # finer than the pixels of this picture
            out.append(float("nan"))
            continue
        d = [box(x, y, lo) - box(x, y, hi) for x, y in pts]
        m = statistics.fmean(d)
        out.append(100 * math.sqrt(statistics.fmean((v - m) ** 2 for v in d)))
    return out


def _lab(rgb: Sequence[float]) -> tuple[float, float, float]:
    return srgb_to_lab(*rgb)


def iris_centre(eye: Vec, look: Vec, kappa_deg: float) -> Vec:
    """Iris plane centre. The optical axis is turned outward from the line of
    sight by ``kappa_deg``, as in real eyes."""
    d = [look[k] - eye[k] for k in range(3)]
    n = math.hypot(*d)
    k = math.radians(kappa_deg) * (1 if eye[0] > 0 else -1)
    x, y, z = (v / n for v in d)
    x, y = x * math.cos(k) - y * math.sin(k), x * math.sin(k) + y * math.cos(k)
    return (eye[0] + x * IRIS_DEPTH, eye[1] + y * IRIS_DEPTH,
            eye[2] + z * IRIS_DEPTH)


def measure(path: Path | str, cam: CameraSpec, *, gaze: Vec | None = None,
            kappa_deg: float = 2.2) -> dict[str, Any]:
    """Everything this module can say about one picture. ``gaze`` is the point
    the subject looks at (default: the lens)."""
    pic = Picture.load(path)
    if (pic.width, pic.height) != (cam.width, cam.height):
        raise ValueError(f"picture is {pic.width}x{pic.height}, camera is "
                         f"{cam.width}x{cam.height}")
    out: dict[str, Any] = {"schema": SCHEMA, "picture": Path(path).name,
                           "sha256": pic.sha256, "landmarks": {}, "zones": {},
                           "eyes": {}, "outline": {}}
    look = gaze or cam.position
    for name, c in EYES.items():
        p = iris_centre(c, look, kappa_deg)
        sx, sy, _ = project_point(p, cam)
        s = px_per_mm(cam, p)
        x, y, contrast = find_iris(pic, sx, sy, IRIS_R * 1000 * s, 4.0 * s)
        out["landmarks"][name] = {
            "expected_px": [round(sx, 2), round(sy, 2)],
            "found_px": [round(x, 2), round(y, 2)],
            "error_mm": round(math.hypot(x - sx, y - sy) / s, 2),
            "contrast": round(contrast, 4)}
        # the brightest quarter beside the iris is sclera, not lid or lash
        side = sorted((pic.rgb(px, py) for px, py in _disc(x, y, 1.75 * 5.9 * s)
                       if abs(py + .5 - y) < 0.25 * 5.9 * s
                       and abs(px + .5 - x) > 1.2 * 5.9 * s), key=sum)
        pick = side[-max(1, len(side) // 4):]
        out["eyes"][name.replace("iris", "sclera")] = [
            round(v, 2) for v in _lab([statistics.fmean(q[c] for q in pick)
                                       for c in range(3)])]
        disc = [pic.luma(*q) for q in _disc(x, y, 5.4 * s)]
        out["eyes"][name.replace("iris", "catchlight_pct")] = round(
            100 * sum(v > 0.75 for v in disc) / len(disc), 2)
    p = surface_point(0.0, LIP_SEAM_Z)
    sx, sy, _ = project_point(p, cam)
    s = px_per_mm(cam, p)
    row, depth = find_mouth_line(pic, sx, sy, 7 * s, 6 * s)
    out["landmarks"]["mouth_line"] = {
        "expected_px": [round(sx, 2), round(sy, 2)],
        "found_px": [round(sx, 2), round(row, 2)],
        "error_mm": round(abs(row - sy) / s, 2), "contrast": round(depth, 4)}
    for z in OUTLINE_Z:
        l, r, y = mesh_outline(cam, z)
        s = px_per_mm(cam, (0.0, -0.05, z))
        a, b = _outline(pic, y, (l + r) / 2, 0.055)
        out["outline"][f"{z:.3f}"] = {
            "expected_mm": round((r - l) / s, 1), "found_mm": round((b - a) / s, 1),
            "edge_error_mm": [round((a - l) / s, 2), round((b - r) / s, 2)]}
    out["silhouette_iou"] = round(_silhouette_iou(pic, cam), 4)
    for name, (x, z, radius) in ZONES.items():
        p = surface_point(x, z)
        sx, sy, _ = project_point(p, cam)
        s = px_per_mm(cam, p)
        pts = [pic.rgb(*q) for q in _disc(sx, sy, radius * 1000 * s)]
        mean = [statistics.fmean(q[c] for q in pts) for c in range(3)]
        lum = sorted(0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2] for q in pts)
        out["zones"][name] = {
            "centre_px": [round(sx, 1), round(sy, 1)],
            "lab": [round(v, 2) for v in _lab(mean)],
            "peak_over_median": round(lum[int(len(lum) * .98)]
                                      / max(lum[len(lum) // 2], 1e-3), 3),
            "detail_pct": [round(v, 3) for v in
                           _bands(pic, sx, sy, radius * 1000 * s, s)]}
    out["summary"] = _summary(out)
    return out


def _summary(m: dict[str, Any]) -> dict[str, float]:
    z = {k: m["zones"][k] for k in SKIN}
    labs = [v["lab"] for v in z.values()]
    cheek = statistics.fmean(m["zones"][k]["lab"][0]
                             for k in ("cheek_left", "cheek_right"))
    lip, chin = m["zones"]["lip_lower"]["lab"], m["zones"]["chin"]["lab"]
    edges = [abs(e) for o in m["outline"].values() for e in o["edge_error_mm"]]
    out = {
        "landmark_error_mm": statistics.fmean(
            v["error_mm"] for v in m["landmarks"].values()),
        "outline_error_mm": statistics.fmean(edges),
        "silhouette_iou": m["silhouette_iou"],
        "skin_L": statistics.fmean(v[0] for v in labs),
        "skin_a": statistics.fmean(v[1] for v in labs),
        "skin_b": statistics.fmean(v[2] for v in labs),
        "modelling_L": max(v[0] for v in labs) - min(v[0] for v in labs),
        "redness_spread_a": statistics.pstdev(v[1] for v in labs),
        "lip_vs_skin_dE": delta_e_2000(tuple(lip), tuple(chin)),
        "sclera_vs_cheek_L": statistics.fmean(
            m["eyes"][k][0] for k in ("sclera_left", "sclera_right")) / max(cheek, 1),
        "catchlight_pct": statistics.fmean(
            m["eyes"][k] for k in ("catchlight_pct_left", "catchlight_pct_right")),
        "shine": statistics.fmean(v["peak_over_median"] for v in z.values())}
    for i, mm in enumerate(BANDS_MM):
        vals = [v["detail_pct"][i] for v in z.values()
                if not math.isnan(v["detail_pct"][i])]
        out[f"detail_{mm}mm_pct"] = statistics.median(vals) if vals else math.nan
    return {k: round(v, 4) for k, v in out.items()}


# how large a difference counts as one step, so unlike units can be ranked
_STEP = {"landmark_error_mm": 1.0, "outline_error_mm": 1.5,
         "silhouette_iou": 0.02, "skin_L": 5.0,
         "skin_a": 2.5, "skin_b": 3.0, "modelling_L": 7.0,
         "redness_spread_a": 1.2, "lip_vs_skin_dE": 4.0,
         "sclera_vs_cheek_L": 0.10, "catchlight_pct": 1.5, "shine": 0.06}


def camera_fits(measured: dict[str, Any]) -> bool:
    """False when the face is not where this camera puts it. Every other number
    is then read from the wrong pixels and means nothing."""
    s = measured["summary"]
    return s["silhouette_iou"] >= 0.93 and s["landmark_error_mm"] <= 4.0


def compare(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Differences from the reference in comparable steps, largest first.
    Texture bands compare as ratios: one step is a factor of 1.5."""
    c, r, rows = candidate["summary"], reference["summary"], []
    for k, ref in r.items():
        val = c[k]
        if k.startswith("detail_"):
            if math.isnan(val) or math.isnan(ref):
                continue
            steps = math.log(max(val, 1e-3) / max(ref, 1e-3)) / math.log(1.5)
        else:
            steps = (val - ref) / _STEP[k]
        rows.append({"measure": k, "candidate": val, "reference": ref,
                     "steps": round(steps, 2)})
    rows.sort(key=lambda q: -abs(q["steps"]))
    return {"schema": SCHEMA, "candidate_sha256": candidate["sha256"],
            "reference_sha256": reference["sha256"],
            "camera_fits": camera_fits(candidate),
            "distance": round(math.sqrt(statistics.fmean(
                q["steps"] ** 2 for q in rows)), 3),
            "ranked": rows,
            "note": "distance to another render, not a realism score"}


def noise_floor(a: Path | str, b: Path | str) -> float:
    """RMS luminance noise of one frame, percent, from two seeds."""
    p, q = Picture.load(a), Picture.load(b)
    if (p.width, p.height) != (q.width, q.height):
        raise ValueError("seeds differ in size")
    if p.sha256 == q.sha256:
        raise ValueError("same picture twice: use two different seeds")
    acc = n = 0
    for y in range(0, p.height, 3):
        for x in range(0, p.width, 3):
            acc += (p.luma(x, y) - q.luma(x, y)) ** 2
            n += 1
    return round(100 * math.sqrt(acc / n / 2), 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="software_factory.human_score")
    ap.add_argument("candidate")
    ap.add_argument("--view", choices=("reference", "front"), default="reference",
                    help="camera that made the candidate")
    ap.add_argument("--reference", default=str(TIER1 / "tier1_portrait_v2.png"))
    ap.add_argument("--out")
    x = ap.parse_args(argv)
    pic = Picture.load(x.candidate)
    if x.view == "front":
        tan = 18.0 * 900 / 720 / 85.0
        cam = camera((0.0, -0.03 - 0.23 / tan, 1.565), (0.0, -0.03, 1.550), tan,
                     pic.width, pic.height)
    else:
        cam = reference_camera(pic.width, pic.height)
    ref = Picture.load(x.reference)
    got = measure(x.candidate, cam)
    base = measure(x.reference, reference_camera(ref.width, ref.height),
                   gaze=(0.055, -1.65, 1.624), kappa_deg=7.2)
    report = {"candidate": got, "reference": base, "compare": compare(got, base)}
    text = json.dumps(report, indent=1)
    if x.out:
        Path(x.out).write_text(text + "\n")
    if not report["compare"]["camera_fits"]:
        print("no score: the %s camera does not fit this picture "
              "(silhouette %.3f, landmarks %.1f mm off). Check --view." % (
                  x.view, got["summary"]["silhouette_iou"],
                  got["summary"]["landmark_error_mm"]))
        return 2
    for row in report["compare"]["ranked"]:
        print("%-22s %9.3f  ref %9.3f  %+6.2f steps" % (
            row["measure"], row["candidate"], row["reference"], row["steps"]))
    print("distance", report["compare"]["distance"], "| not a realism score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
