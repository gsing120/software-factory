"""Neon cutting-edge ranking, clean-room stdlib implementations.

Licences verified 2026-12-20 via GitHub API + LICENSE files:
TressFX MIT 854*, separable-sss BSD-style 657*, Filament
Apache-2.0 20926*, Salsa Apache-2.0 3080*, FLIP BSD-3 681*,
PBRT Apache-2.0 3789*, three.js MIT 121825*, OpenSubdiv
Tomorrow/Apache-like 3100*, gsplat Apache-2.0 6101*, Perfetto
Apache-2.0 6969*, Hypothesis MPL-2.0 9431* (clean-room only).
No upstream code copied; formulas/concepts only, attributed.
"""
from __future__ import annotations

import hashlib
import json
import math

VERIFIED = [
    ("GPUOpen-Effects/TressFX", 854, "MIT"),
    ("iryoku/separable-sss", 657, "BSD-style"),
    ("google/filament", 20926, "Apache-2.0"),
    ("salsa-rs/salsa", 3080, "Apache-2.0"),
    ("NVlabs/flip", 681, "BSD-3-Clause"),
    ("mmp/pbrt-v4", 3789, "Apache-2.0"),
    ("mrdoob/three.js", 121825, "MIT"),
    ("PixarAnimationStudios/OpenSubdiv", 3100, "Tomorrow-1.0"),
    ("nerfstudio-project/gsplat", 6101, "Apache-2.0"),
    ("google/perfetto", 6969, "Apache-2.0"),
    ("HypothesisWorks/hypothesis", 9431, "MPL-2.0 clean-room"),
]


def coverage_alpha(strand_width_px, min_width_px=1.0):
    """TressFX thin-strand coverage AA: sub-pixel strands fade
    by coverage instead of aliasing as speckle."""
    if strand_width_px <= 0:
        return 0.0
    return max(0.0, min(1.0, strand_width_px / min_width_px))


def wboit_weight(depth, alpha):
    """Weighted blended OIT weight (McGuire/Bavoil concept):
    near opaque fragments dominate, order-independent."""
    a = max(0.0, min(1.0, alpha))
    return a * max(1e-4, min(3e3, 10.0 / (1e-5 + (depth / 5.0) ** 2)))


def wboit_blend(fragments):
    """fragments: [(rgb tuple 0-1, alpha, depth)] -> rgb."""
    acc = [0.0, 0.0, 0.0]
    wsum = reveal = 1.0
    reveal = 1.0
    for rgb, alpha, depth in fragments:
        w = wboit_weight(depth, alpha)
        for i in range(3):
            acc[i] += rgb[i] * alpha * w
        wsum += alpha * w
        reveal *= 1.0 - alpha
    base = [c / max(wsum - 1.0, 1e-6) for c in acc]
    return tuple(max(0.0, min(1.0, c * (1.0 - reveal)))
                 for c in base), reveal


def bilateral_sss(rgba, width, height, mask, radius=2,
                  sigma_s=1.6, sigma_r=28.0):
    """Separable-SSS concept, edge-aware: blur skin colour only
    within mask, bilateral range weight stops bleed over lips/
    eyes/hairline. Half-res callers keep timing gate."""
    out = bytearray(rgba)
    for y in range(height):
        for x in range(width):
            if not mask[y * width + x]:
                continue
            ci = (y * width + x) * 4
            acc = [0.0, 0.0, 0.0]
            wsum = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if not mask[ny * width + nx]:
                        continue
                    ni = (ny * width + nx) * 4
                    d2 = sum((int(rgba[ci + c]) - int(rgba[ni + c])) ** 2
                             for c in range(3))
                    w = math.exp(-(dx * dx + dy * dy)
                                 / (2 * sigma_s ** 2)
                                 - d2 / (2 * sigma_r ** 2))
                    for c in range(3):
                        acc[c] += rgba[ni + c] * w
                    wsum += w
            if wsum:
                for c, mix in enumerate((0.30, 0.20, 0.11)):
                    blurred = acc[c] / wsum
                    out[ci + c] = int(rgba[ci + c] * (1 - mix)
                                      + blurred * mix)
    return bytes(out)


def charlie_sheen(ndoth, roughness):
    """Filament Charlie sheen lobe (cloth/hair rim)."""
    r = max(0.05, min(1.0, roughness))
    inv_r = 1.0 / r
    cos2 = max(0.0, 1.0 - ndoth * ndoth)
    return (2.0 + inv_r) * cos2 ** (inv_r * 0.5) / (2 * math.pi)


def dual_lobe_spec(ndoth, roughness):
    """Filament dual-lobe specular: narrow + broad GGX mix."""
    def ggx(a):
        a2 = a * a
        d = ndoth * ndoth * (a2 - 1.0) + 1.0
        return a2 / max(math.pi * d * d, 1e-9)
    r = max(0.05, min(1.0, roughness))
    return 0.75 * ggx(r * 0.55) + 0.25 * ggx(min(1.0, r * 1.8))


def sh_ibl_ambient(normal, coeffs):
    """Order-2 SH IBL ambient (9 coeffs/channel, Filament concept).
    coeffs: list of 9 rgb tuples."""
    x, y, z = normal
    basis = [0.282095, 0.488603 * y, 0.488603 * z, 0.488603 * x,
             1.092548 * x * y, 1.092548 * y * z,
             0.315392 * (3 * z * z - 1), 1.092548 * x * z,
             0.546274 * (x * x - y * y)]
    return tuple(max(0.0, sum(basis[i] * coeffs[i][c]
                               for i in range(9)))
                 for c in range(3))


def pbr_neutral_tonemap(rgb):
    """Khronos PBR Neutral tonemap (Filament), rgb linear 0-1+."""
    x = min(rgb)
    offset = 0.04 if x < 0.08 else x - 6.25 * x * x
    c = [v - offset for v in rgb]
    peak = max(c)
    if peak < 0.8:
        return tuple(max(0.0, v) for v in c)
    d = 1.0 - 0.8
    new_peak = 1.0 - d * d / (peak + d - 0.8)
    scale = new_peak / peak
    return tuple(max(0.0, v * scale) for v in c)


class DagCache:
    """Salsa incremental DAG concept: memoize by input hash,
    invalidate only dependents when an input revision changes."""

    def __init__(self):
        self._store = {}
        self._deps = {}
        self.hits = self.misses = 0

    @staticmethod
    def key(name, inputs):
        blob = json.dumps([name, inputs], sort_keys=True,
                          default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def get_or_compute(self, name, inputs, fn, depends=()):
        k = self.key(name, inputs)
        if k in self._store:
            self.hits += 1
            return self._store[k]
        self.misses += 1
        value = fn()
        self._store[k] = value
        for dep in depends:
            self._deps.setdefault(dep, set()).add(k)
        return value

    def invalidate(self, dep):
        removed = 0
        for k in self._deps.pop(dep, set()):
            if self._store.pop(k, None) is not None:
                removed += 1
        return removed

    def stats(self):
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "entries": len(self._store)}


def flip_roi_error(rgba_a, rgba_b, width, height, roi=None):
    """FLIP concept, simplified: perceptually weighted error in
    ROI (face box), green-weighted, edge-aware. 0 = identical."""
    x0, y0, x1, y1 = roi or (width // 4, height // 8,
                             3 * width // 4, 5 * height // 8)
    total = count = 0.0
    for y in range(max(0, y0), min(height, y1)):
        for x in range(max(0, x0), min(width, x1)):
            i = (y * width + x) * 4
            d = (0.30 * abs(rgba_a[i] - rgba_b[i])
                 + 0.59 * abs(rgba_a[i + 1] - rgba_b[i + 1])
                 + 0.11 * abs(rgba_a[i + 2] - rgba_b[i + 2])) / 255.0
            total += d ** 1.6
            count += 1
    return round((total / max(count, 1)) ** (1 / 1.6), 5)


def chiang_hair_lut(size=16, melanin=0.35):
    """PBRT Chiang hair: precomputed R/TT/TRT lobe weights over
    cos(theta) x melanin absorption. Returns size x 3 list."""
    lut = []
    sigma_a = (0.35 + 1.4 * melanin, 0.22 + 1.1 * melanin,
               0.12 + 0.8 * melanin)
    for i in range(size):
        cos_t = -1.0 + 2.0 * i / (size - 1)
        r_lobe = math.exp(-((cos_t - 0.55) ** 2) / 0.08) * 0.45
        tt = math.exp(-((cos_t + 0.35) ** 2) / 0.18) \
            * math.exp(-sigma_a[0]) * 0.8
        trt = math.exp(-((cos_t - 0.05) ** 2) / 0.25) \
            * math.exp(-sigma_a[1] * 1.6) * 0.5
        lut.append((round(r_lobe, 5), round(tt, 5), round(trt, 5)))
    return lut


def corneal_refraction_offset(view_cos, ior=1.376):
    """three.js corneal eye concept: iris apparent shift behind
    cornea dome, stronger at grazing angles."""
    view_cos = max(0.0, min(1.0, view_cos))
    return round((1.0 - view_cos) * (1.0 - 1.0 / ior) * 0.0035, 6)


def collar_tube_smooth(points, iterations=2):
    """OpenSubdiv clean-room concept: Chaikin corner-cutting on
    collar ring, closed loop, no upstream code."""
    pts = list(points)
    for _ in range(iterations):
        out = []
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            out.append(tuple(0.75 * a[c] + 0.25 * b[c]
                             for c in range(3)))
            out.append(tuple(0.25 * a[c] + 0.75 * b[c]
                             for c in range(3)))
        pts = out
    return pts


def tile_splat_budget(width, height, tile=16, cap=256):
    """gsplat tile concept: active splats per tile capped,
    constant-time detail budget receipt."""
    tiles_x = (width + tile - 1) // tile
    tiles_y = (height + tile - 1) // tile
    return {"tiles": tiles_x * tiles_y, "tile_px": tile,
            "active_cap": cap,
            "max_splat_evals": tiles_x * tiles_y * cap}


class TraceRecorder:
    """Perfetto clean-room concept: named duration events."""

    def __init__(self):
        self.events = []

    def record(self, name, start_s, end_s):
        self.events.append({"name": name,
                            "dur_ms": round((end_s - start_s) * 1000, 3)})

    def summary(self):
        return {"events": self.events,
                "total_ms": round(sum(e["dur_ms"]
                                      for e in self.events), 3)}


def shrink_failure(params, fails, max_steps=64):
    """Hypothesis clean-room shrinker: greedily move numeric
    params toward 0/default while failure persists."""
    current = dict(params)
    steps = 0
    for key in sorted(current):
        if not isinstance(current[key], (int, float)):
            continue
        while steps < max_steps and current[key] != 0:
            trial = dict(current)
            trial[key] = current[key] / 2 if abs(current[key]) > 1 \
                else 0
            steps += 1
            if fails(trial):
                current = trial
            else:
                break
    return current
