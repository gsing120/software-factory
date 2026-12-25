"""Skin that holds up at full size: pores, furrows, blood, pigment and oil in
real millimetres, on top of the creative human build.

Gurvir judged the creative portrait "still dont have human skin texture".
Measured causes, in the order they mattered (docs/HUMAN-SKIN.md has numbers):

1. relief never reached the light. The tracer left the skin through the smooth
   mesh normal, so pores shaded only the thin mirror-like layer.
2. a pixel was 0.37 mm wide at the face, wider than most pores.
3. the noise filter cannot tell a pore from noise, and removed what was left.

``native/rattle_pt/skin2.h`` answers 1 and 3 with a noise-free relief ratio
that travels with the albedo, and the ``skin`` quality answers 2.

Everything here is procedural and written in this repository; the only outside
inputs are the ones ``human_creative.provenance`` already lists.
Claim: none. Gurvir's eyes are the final gate.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from . import human_creative as hc
from . import human_opus56 as o56
from .human_v9 import sha256_file

OUT = hc.GOAL / "hidden_files/opus56-creative"

# x, z on the reference head (metres; -x is the picture's left), radius mm,
# redness, pigment, height um. Depth is looked up on the real surface.
BLEMISHES: tuple[tuple[float, ...], ...] = (
    (-0.0400, 1.5600, 0.95, 2.30, 0.15, 150),    # live spot, lower cheek
    (-0.0270, 1.5790, 0.55, 1.70, 0.05, 55),     # small red one by the fold
    (0.0370, 1.5720, 1.10, 0.95, 0.75, 0),       # healed mark
    (0.0100, 1.5215, 0.80, 2.10, 0.10, 120),     # chin
    (-0.0460, 1.5420, 0.65, 1.60, 0.15, 85),     # jaw
    (-0.0215, 1.6680, 0.65, 1.35, 0.00, 75),     # forehead
    (0.0285, 1.6570, 0.45, 0.30, 0.00, 60),      # closed comedones
    (0.0243, 1.6602, 0.38, 0.25, 0.00, 50),
    (-0.0310, 1.6500, 0.85, -0.25, -0.45, -110),  # old chickenpox scar
    (0.0420, 1.5960, 0.55, 1.00, 0.20, 0),
    (-0.0500, 1.5830, 0.70, 0.70, 0.50, 0))

LOOK: dict[str, Any] = {
    "skin_model": 2,
    # relief, as multiples of the sizes written in skin2.h
    # fat_map Dec 23: adiposity colour/SSS/spec + region pores
    "pore_depth": 1.2, "pore_size": 1.12, "fat_map": 1.0, "furrow": 1.0,
    "peel": 1.08,
    "lip_fold_um": 80,
    # how much of it the light under the skin remembers
    "relief_shade": 1.22, "cavity": 0.9,  # round4
    # colour, as linear red, green, blue of a skin of brightness one; then
    # blood, pigment, oil and scattering depth, all uneven on purpose
    "skin_tone": "1.72 0.735 0.54", "skin_depaint": 0.85, "blush": 2.0,
    "mottle": 1.15, "freckle": 1.0, "plug": 1.0,
    "skin_rough": 0.49, "skin_spec": 1.04, "oil_map": 0.88, "sss_map": 1.0,
    "ear_um": 460,   # cartilage relief the scan smoothed away; ears read plain at 300
    "vellus": 16000,  # round4: fine face hair read as grey dots
    # relief is no longer in the noisy part, so the filter may do its work;
    # half the old grain and sharpening, which added more grit than a photo has
    "denoise": 0.82, "grain": 0.004, "sharpen": 0.2}  # round4: less cheek wax

# Round 6, the still portrait only: the talking clip inherits LOOK and
# ``human_creative.LOOK`` and must not change under a render in progress.
PORTRAIT: dict[str, Any] = {
    # hair: more pigment, and highlights that may differ from lock to lock.
    # Under the old cap every lock shone alike, which read as one brown mass
    "hair_melanin": 3.0, "hair_cap": 0.6, "lock_sheen": 0.85,
    "crop_lock": 0.85, "fringe_sweep": 0.31, "hair_radius_um": 42,
    # the front is longer and lies flat, so locks and gaps show on the forehead
    "crop_front_lift": 0.0, "crop_top_mm": 42,
    # brows take their pigment from the hair; this keeps them as they were
    "brow_melanin": 0.65,
    # darker fuzz at the hairline read as pepper, so there is less of it
    "edge_hairs": 4000, "wisps": 1200,
    # eyes: the iris rendered so dark that an ordinary catchlight looked
    # graphic. Lightening it lowers contrast and keeps the catchlight
    "iris_out": "0.27 0.28 0.225", "iris_in": "0.44 0.27 0.125",
    "pupil_mm": 1.55, "iris_fibre": 0.75, "limbal": 0.55,
    "sclera_tint": "0.90 0.845 0.815", "eye_ao_mm": 1.5,
    # skin: less shine, and a little more furrow for what the shine used to
    # show. 1.25 and above reads as scales on the forehead
    "skin_spec": 0.84, "skin_rough": 0.53, "furrow": 1.12,
    # stubble seen edge-on piled up into a drawn line along the jaw
    "stubble": 2000, "heather": 0.3,
    # Gemini round 6 brief, mapped to constants the tracer already reads
    # (the round's Gemini answers were blocked at 2-Step Verification, so
    # these are the brief's measured priorities, not Gemini's words; window
    # trials in hidden_files/gemini-round-6/build chose the skin values).
    # Skin regions decoupled: a furrow net one size up (meso4, faded by
    # pixel size), shine kept on forehead/nose/chin (oil_t), relief allowed
    # to shade harder, and less added grain/sharpening, which was cheek grit
    # a photograph does not have. Forehead fine 4.64 -> 4.93, cheek fine
    # 2.97 -> 3.18, cheek grit 1.63 -> 1.59 in 16-spp windows.
    "px_mm": 0.18, "meso4": 0.5, "oil_t": 0.8, "relief_shade": 1.45,
    "cavity": 1.0, "grain": 0.002, "sharpen": 0.12, "peach": 0.7,
    # ears and neck: cartilage relief, warm thin cartilage, neck rings,
    # and a lid fold, all levers the speaking clip already proved
    "ear_um": 640, "ear_warm": 0.6, "neck4": 1.0, "lid_fold": 1.2,
    # hair: roots darker than tips and locks standing apart, so the top is
    # not one mass; less frizz, which read as grey wool at the temple;
    # lashes compensated for the darker hair pigment like the brows were
    "root_tip": 0.4, "lock_spread": 0.35, "loose_hairs": 220,
    "crop_frizz_mm": 0.06, "lash_melanin": 0.55, "brow_tuft": 0.35,
    # eyes: vessels, tear meniscus and iris caustic for a living eye
    "veins": 1.0, "meniscus": 0.55, "iris_caustic": 0.7,
    "tear_ripple": 0.8,
    # lips: a graded, wet vermilion instead of flat paint; the mix is
    # halved and the gradient kept low: at 1.0 it pushed
    # painted_lip_red to 0.1448, past its 0.13 limit; at 0.35 it
    # was still 0.1331, so the tone is paler and the gradient lower
    "lip_tone": (0.40, 0.24, 0.20), "lip_mix": 0.4, "lip_grad": 0.15,
    "lip_wet": 0.6, "lip_fold_um": 110,
    # collar: rib ditches and a twin-needle seam from the mesh attributes
    # the band already carries, plus a deeper knit bump; at
    # 0.55/0.7 the band read as a black ring, so both are gentler
    "rib_cavity": 0.22, "stitch": 0.45, "cloth_bump": 0.00045,
    # Cinetic loop Dec 23 2026 (hidden_files/cinetic-loop-dec23): proof
    # iterations, one family each. SSS diffusion radii doubled toward the
    # AI Studio synthesis direction (tracer sss_mm default .75/.25/.14;
    # definitions differ, so 2x not the raw 3.67/1.37/0.68): painted lip
    # red 0.117 -> 0.087 and eye black improved at proof quality. Mild
    # blush cut is the cheek-desat grade in code (full grade with tone
    # change pushed lip red to 0.132, rejected). Temple frizz/looser
    # hairs down and lock sheen down against grey wool/one-mass hair.
    "sss_mm": "1.5 0.5 0.28", "blush": 1.8,
    # Dec 23 fat/pores/lines (hidden_files/fat-pores-lines-dec23):
    # portrait never enabled lines4 (talking clip did) = no forehead/
    # crow/nasolabial/marionette lines at rest. Resting-tone pulls;
    # clip overwrites WR per frame, so expression still drives depth.
    "lines4": 1.0, "pull0": 0.55, "pull1": 0.32, "pull2": 0.32,
    "pull3": 0.32, "pull4": 0.48, "pull5": 0.48, "pull6": 0.22,
    "pull7": 0.38, "furrow": 1.12,
    # Round 7 merged Helium+Neon+Carbon High/Medium (build log in
    # hidden_files/gemini-round-7/build). Later keys win. Cinetic winners
    # kept where Carbon's table reverted them. LOOK/clip untouched.
    "hair_melanin": 3.0, "lash_melanin": 0.50, "brow_melanin": 0.65,
    "crop_lock": 0.72, "lock_spread": 0.55, "root_tip": 0.55,
    "edge_hairs": 4000, "wisps": 1200, "hair_cap": 0.70,
    "lock_sheen": 0.95, "crop_frizz_mm": 0.05, "flyaway": 0.48,
    "top_sep": 0.5, "temple_fix": 0.5, "fringe_break": 1.0,
    "temple_coat": 0.0, "lock_part": 0.85, "lock_lift_mm": 4.2,
    "brow_break": 1.0, "brow_stray": 0.40, "brow_tuft": 0.48,
    "meso4": 0.40, "sharpen": 0.0, "plug": 0.40, "oil_map": 0.5,
    "skin_fix": 0.5, "skin_aa": 0.0, "fore_tex": 0.0, "fore_fine": 0.0,
    "cheek_dewax": 0.26, "fore_relief": 1.0, "vellus": 3000, "grain": 0.0008,
    # Dec 25: round 7's 1.75 blush and cooler key left the cheek at r/g 1.414,
    # under the photographed floor of 1.45; 1.95 with the warm key gives 1.453.
    "blush": 1.95,
    # Dec 25: round 7's "0.21 0.23 0.18" fell under the round 6 iris floor
    "iris_out": "0.22 0.24 0.19", "iris_in": "0.46 0.29 0.135",
    "limbal": 0.68, "eye_ao_mm": 2.1, "meniscus": 0.78,
    "sclera_tint": "0.86 0.815 0.785", "iris_caustic": 0.95,
    "tear_ripple": 0.95, "pupil_mm": 1.68,
    "ear_um": 640, "ear_fix": 1.0, "ear_depth": 1.0,
    "neck_clean": 0.8, "neck4": 0.7,
    "rib_cavity": 0.11, "heather": 0.42, "stitch": 0.32,
    "cloth_bump": 0.00072, "knit_soft": 1.0, "env_irradiance": 1.02}
# The still's own window: lower than ``human_creative.OCTA``, so the upper lids
# cut less of it off in the eyes, and further to the side, because light from
# the front flattened the forehead until it had no more texture than the cheek.
# Round 7 Neon flux-matched key: smaller/higher-radiance emitter, same
# total flux, crisper catchlight. Helium/Carbon keys recorded in build log.
# The colour is the clip window's: round 7's cooler (1.0, 0.94, 0.87) took
# the red out of the cheek.
PORTRAIT_KEY = replace(hc.OCTA, centre=(-0.80, -1.06, 1.96),
                       size=(0.31, 0.35), irradiance=4.35)

# where to look, in pixels of the 720 x 900 frame both versions share
CROPS: dict[str, tuple[int, int, int, int]] = {
    "cheek": (200, 405, 290, 495), "nose": (282, 392, 372, 482),
    "forehead": (270, 196, 360, 286), "chin and lips": (290, 520, 380, 610)}


def pin(person: dict[str, Any], spots: Sequence[Sequence[float]] = BLEMISHES
        ) -> list[tuple[float, ...]]:
    """Put each (x, z, ...) spot on the front of this person's skin."""
    raw = array.array("f")
    raw.frombytes((Path(person["home"]) / "canon.bin").read_bytes())
    best = [(1e9, 0.0)] * len(spots)
    for i in range(0, len(raw), 3):
        y = raw[i + 1]
        if y > -0.07:
            continue
        x, z = raw[i], raw[i + 2]
        for k, s in enumerate(spots):
            d = (x - s[0]) ** 2 + (z - s[1]) ** 2
            if d < best[k][0]:
                best[k] = (d, y)
    for (d, _), s in zip(best, spots):
        if d > 0.0015 ** 2:
            raise ValueError(f"no front-facing skin near {tuple(s[:2])}")
    return [(s[0], y, *s[1:]) for (_, y), s in zip(best, spots)]


def look(person: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**LOOK, "blemish": pin(person), **changes}


def portrait(person: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """The options of the finished still: the shared skin plus PORTRAIT."""
    return look(person, **{**PORTRAIT, **changes})


def render(view: str, out: Path, *, name: str, quality: str = "skin",
           options: dict[str, Any] | None = None) -> dict[str, Any]:
    """The creative portrait's own person, camera and light."""
    person = hc.build_person(ear_sculpt_mm=3.6, hairline_asym=1.0)
    return hc.render(view, quality, out, name=name, person=person,
                     room="loft", key=PORTRAIT_KEY,
                     options=portrait(person, **(options or {})))


# ------------------------------------------------------------- looking at it
def decode(path: Path) -> tuple[int, int, bytes]:
    from .materials import decode_png_rgba
    return decode_png_rgba(Path(path).read_bytes())


def _soften(rows: list[list[float]], sigma: float) -> list[list[float]]:
    """Separable gaussian with clamped edges; tiny grids only."""
    r = max(1, math.ceil(3 * sigma))
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-r, r + 1)]
    s = sum(k)
    k = [v / s for v in k]
    for _ in range(2):                                 # rows, then columns
        out = []
        for row in rows:
            pad = [row[0]] * r + row + [row[-1]] * r
            out.append([sum(map(float.__mul__, k, pad[i:i + 2 * r + 1]))
                        for i in range(len(row))])
        rows = [list(c) for c in zip(*out)]
    return rows


def _linear(v: int) -> float:
    c = v / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def texture(path: Path, box: Sequence[int], *, scale: float | None = None
            ) -> dict[str, float]:
    """What the skin in a box of the 720 x 900 frame is made of.

    Contrast is the spread (%) of the logarithm of linear green light in a
    band of sizes: ``grit`` below 0.1 mm, ``fine`` 0.1-0.45 mm (pores and
    furrows), ``blotch`` 0.8-3 mm. ``red`` and ``blue`` say how much of a
    fine green change those channels follow, ``skew`` is negative for dark
    dots and positive for bright grains, ``r_g`` and ``g_b`` are the mean
    colour. ``scale`` is pixels per frame unit; 0.18 mm per pixel is 2."""
    w, _, d = decode(path)
    f = w / 720 if scale is None else scale
    px = 0.36 / f if scale is None else 0.18                     # mm per pixel
    x0, y0, x1, y1 = (round(v * f) for v in box)
    lin = [max(_linear(v), 1e-3) for v in range(256)]
    logs = [math.log(v) for v in lin]
    span = [range((y * w + x0) * 4, (y * w + x1) * 4, 4)
            for y in range(y0, y1)]
    m = min(6, (min(x1 - x0, y1 - y0) - 1) // 4)      # clear of clamped edges

    def spread(c: int, lo: float, hi: float) -> list[float]:
        rows = [[logs[d[k + c]] for k in row] for row in span]
        a = _soften(rows, lo / px) if lo else rows
        q = [u - v for r, s in list(zip(a, _soften(rows, hi / px)))[m:-m]
             for u, v in list(zip(r, s))[m:-m]]
        mid = sum(q) / len(q)
        return [v - mid for v in q]

    def rms(q: list[float]) -> float:
        return math.sqrt(sum(v * v for v in q) / len(q))
    r, g, b = (spread(c, 0.10, 0.45) for c in range(3))
    power = sum(v * v for v in g) or 1e-12
    mean = [sum(lin[d[k + c]] for row in span for k in row)
            for c in range(3)]
    n = sum(map(len, span))
    return {k: round(v, 3) for k, v in {
        "mean": 255 * sum(a * b for a, b in zip(
            (0.2126, 0.7152, 0.0722), mean)) / n,
        "grit": 100 * rms(spread(1, 0, 0.10)), "fine": 100 * rms(g),
        "blotch": 100 * rms(spread(1, 0.8, 3.0)),
        "red": sum(map(float.__mul__, r, g)) / power,
        "blue": sum(map(float.__mul__, b, g)) / power,
        "skew": sum(v ** 3 for v in g) / len(g) / (rms(g) ** 3 or 1e-12),
        "r_g": mean[0] / mean[1], "g_b": mean[1] / mean[2]}.items()}


_FONT = {c: bytes.fromhex(h) for c, h in zip(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-,", (
        "7E1111117E 7F49494936 3E41414122 7F4141221C 7F49494941 7F09090901 "
        "3E4149497A 7F0808087F 00417F4100 2040413F01 7F08142241 7F40404040 "
        "7F020C027F 7F0408107F 3E4141413E 7F09090906 3E4151215E 7F09192946 "
        "4649494931 01017F0101 3F4040403F 1F2040201F 3F4038403F 6314081463 "
        "0708700807 6151494543 3E5149453E 00427F4000 4261514946 2141454B31 "
        "1814127F10 2745454539 3C4A494930 0171090503 3649494936 064949291E "
        "0060600000 0808080808 0050300000").split())}


def _write_text(px: bytearray, width: int, x: int, y: int, text: str) -> None:
    for ch in text.upper():
        for i, col in enumerate(_FONT.get(ch, b"\0" * 5)):
            for j in range(7):
                if col >> j & 1:
                    for a in range(4):                      # 2 x 2 dots
                        k = ((y + 2 * j + a // 2) * width + x + 2 * i
                             + a % 2) * 3
                        px[k:k + 3] = b"\xee\xee\xee"
        x += 12


def crop_sheet(panels: dict[str, Path], out: Path, *,
               crops: dict[str, tuple[int, int, int, int]] = CROPS,
               side: int = 400) -> dict[str, Any]:
    """The same places from every picture, enlarged to the same size. Bilinear
    only: no sharpening, no colour change."""
    gap, head = 6, 28
    width = len(panels) * (side + gap) - gap
    height = len(crops) * (side + head)
    px = bytearray(b"\x20" * (width * height * 3))
    for c, path in enumerate(panels.values()):
        w, h, d = decode(path)
        f = w / 720
        for r, (label, (x0, y0, x1, y1)) in enumerate(crops.items()):
            left, top = c * (side + gap), r * (side + head) + head
            _write_text(px, width, left + 6, top - 21,
                        f"{label} - {list(panels)[c]}")
            xs = []
            for i in range(side):
                u = (x0 + (i + 0.5) / side * (x1 - x0)) * f - 0.5
                a = min(w - 2, max(0, int(u)))
                xs.append((a * 4, u - a))
            for j in range(side):
                v = (y0 + (j + 0.5) / side * (y1 - y0)) * f - 0.5
                b = min(h - 2, max(0, int(v)))
                q = v - b
                up, dn = b * w * 4, (b + 1) * w * 4
                row = bytearray()
                for a, p in xs:
                    e, g = up + a, dn + a
                    for k in range(3):
                        t = d[e + k] + (d[e + k + 4] - d[e + k]) * p
                        s = d[g + k] + (d[g + k + 4] - d[g + k]) * p
                        row.append(int(t + (s - t) * q + 0.5))
                k = ((top + j) * width + left) * 3
                px[k:k + len(row)] = row
    png = o56.png_rgb(width, height, bytes(px))
    out.write_bytes(png)
    note = {"sha256": hashlib.sha256(png).hexdigest(),
            "columns": list(panels), "rows": {k: list(v) for k, v in
                                              crops.items()},
            "sources": {k: {"path": str(p), "sha256": sha256_file(p)}
                        for k, p in panels.items()}}
    out.with_suffix(".json").write_text(json.dumps(note, indent=1))
    return note


# ---------------------------------------------------------------- receipts
def measured_relief() -> dict[str, dict[str, float]]:
    """Ask the tracer's own height field how big its pores came out."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "skin.cfg"
        cfg.write_text("".join(f"{k} {v}\n" for k, v in LOOK.items()))
        run = subprocess.run([str(o56.build_kernel()), "--selftest", "pores",
                              str(cfg)], capture_output=True, text=True,
                             timeout=60, check=True)
    v = [float(x) for x in run.stdout.split()]
    keys = ("openings_per_cm2", "mean_width_mm", "mean_depth_um",
            "relief_rms_um")
    return {n: dict(zip(keys, v[i * 4:i * 4 + 4])) for i, n in
            enumerate(("nose", "cheek", "chin", "forehead", "neck"))}


def write_receipt(out: Path, shot: str, before: Path, *, sheet: str,
                  notes: dict[str, Any] | None = None) -> dict[str, Any]:
    """What was made, from what, how long it took and what it still fails. A
    picture that changed after its shot receipt is refused."""
    rec = json.loads((out / f"{shot}.json").read_text())
    png = out / f"{shot}.png"
    if sha256_file(png) != rec["sha256"]:
        raise RuntimeError(f"{shot}.png is not the picture its receipt "
                           "describes")
    note = json.loads((out / f"{sheet}.json").read_text())
    if sha256_file(out / f"{sheet}.png") != note["sha256"]:
        raise RuntimeError(f"{sheet}.png does not match its note")
    person = hc.build_person()
    w, h = rec["stats"]["width"], rec["stats"]["height"]
    receipt = {
        "schema": "opus56-skin/1",
        "claim": "none. Gurvir's eyes are the final gate.",
        "shot": rec, "crop_sheet": note,
        "before": {"path": str(before), "sha256": sha256_file(before)},
        "relief": measured_relief(),
        "fine_detail": {k: {"before": texture(before, b),
                            "after": texture(png, b)}
                        for k, b in CROPS.items()},
        "pixel_gates": o56.pixel_gates(png, hc.person_eyes(
            person, w, h, hc.CAMERAS[rec["view"]])),
        "licence": "skin is procedural code from this repository; outside "
                   "files are unchanged from the creative build",
        "provenance": hc.provenance(), **(notes or {})}
    (out / f"{shot}-receipt.json").write_text(json.dumps(receipt, indent=1))
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--view", choices=sorted(hc.CAMERAS), default="portrait")
    ap.add_argument("--name", default="skin-portrait-final")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="kernel option for one experiment")
    args = ap.parse_args(argv)
    got = render(args.view, args.out, name=args.name,
                 options=dict(s.split("=", 1) for s in args.set))
    print(json.dumps(got["stats"]))
    return 0 if got["budget_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
