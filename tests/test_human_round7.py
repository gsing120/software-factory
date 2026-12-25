"""Round 7 merged Gemini (Helium/Neon/Carbon + digest) checks.

Adapted from the models' unexecuted tests; wrong assumptions fixed:
meso4 0.68 <= 0.7, lash ratio uses merged hair 2.55 x lash 0.60,
PORTRAIT_KEY is Neon's flux-matched key, lines4 stays 1.0 (Dec 23
fat/lines work, Neon assumed 0), ear sculpt opt-in portrait only.
"""
import math
import re
import unittest
from pathlib import Path

from software_factory import human_creative as hc
from software_factory import human_skin as hs

NATIVE = Path(__file__).resolve().parent.parent / "native" / "rattle_pt"
NEW_KEYS = (
    "top_sep", "temple_fix", "fringe_break", "brow_break", "temple_coat",
    "lock_part", "lock_lift_mm", "brow_stray", "skin_fix", "ear_fix",
    "skin_aa", "fore_tex", "fore_fine", "fore_relief", "cheek_dewax",
    "neck_clean", "ear_depth", "knit_soft")
CLIP_KEYS = ("deform_shear", "blood_lag", "blood_tau_blanch",
             "blood_tau_flush", "clip_dt")


def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _add(a, b): return tuple(x + y for x, y in zip(a, b))
def _mul(a, s): return tuple(x * s for x in a)
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                           a[0]*b[1]-a[1]*b[0])
def _len(a): return math.sqrt(_dot(a, a))
def _clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x


def py_quad_strain(p0, p1, p2, p3, P0, P1, P2, P3):
    U = _mul(_add(_sub(P1, P0), _sub(P2, P3)), 0.5)
    W = _mul(_add(_sub(P3, P0), _sub(P2, P1)), 0.5)
    a = _len(U)
    if a < 1e-7:
        return 0.0, 0.0
    T0 = _mul(U, 1.0 / a)
    N = _cross(U, W)
    nl = _len(N)
    if nl < 1e-12:
        return 0.0, 0.0
    T1 = _cross(_mul(N, 1.0 / nl), T0)
    b, c = _dot(W, T0), _dot(W, T1)
    if abs(c) < 1e-7:
        return 0.0, 0.0
    u = _mul(_add(_sub(p1, p0), _sub(p2, p3)), 0.5)
    w = _mul(_add(_sub(p3, p0), _sub(p2, p1)), 0.5)
    f0 = _mul(u, 1.0 / a)
    f1 = _mul(_sub(w, _mul(f0, b)), 1.0 / c)
    c00, c11, c01 = _dot(f0, f0), _dot(f1, f1), _dot(f0, f1)
    det = c00 * c11 - c01 * c01
    if det < 1e-12:
        return 0.0, 0.0
    J = math.sqrt(det)
    x = max(1.0, (c00 + c11) / (2.0 * J))
    return (math.log(_clamp(J, 0.35, 2.8)),
            _clamp(math.log(x + math.sqrt(max(0.0, x*x - 1.0))), 0.0, 0.80))


def py_blood_ema(targets, dt=1.0/24.0, tau_blanch=0.25, tau_flush=1.40):
    out, prev = [], None
    for i, tgt in enumerate(targets):
        if i == 0 or dt <= 0.0:
            prev = tgt
        else:
            tau = tau_blanch if tgt < prev else tau_flush
            prev = prev + (1.0 - math.exp(-dt / max(tau, 1e-3))) * (tgt - prev)
        out.append(prev)
    return out


class WiringTest(unittest.TestCase):
    def test_new_keys_read_and_portrait_only(self):
        code = "".join(p.read_text() for p in NATIVE.glob("*.[ch]"))
        asked = set(re.findall(r'\bc[fvs]\("([a-z0-9_]+)"', code))
        shared = {**hc.LOOK, **hs.LOOK}
        for key in NEW_KEYS:
            with self.subTest(key=key):
                self.assertIn(key, asked)
                self.assertIn(key, hs.PORTRAIT)
                self.assertNotIn(key, shared)
        for key in CLIP_KEYS:  # clip levers exist, default off, not in tables
            with self.subTest(clip_key=key):
                self.assertIn(key, asked)
                self.assertNotIn(key, hs.PORTRAIT)
                self.assertNotIn(key, shared)

    def test_cinetic_and_round6_winners_kept(self):
        p = hs.PORTRAIT
        self.assertEqual(p["sss_mm"], "1.5 0.5 0.28")
        self.assertLess(p["blush"], hs.LOOK["blush"])
        self.assertLess(p["crop_frizz_mm"], 0.10)
        self.assertLess(p["rib_cavity"], 0.3)
        self.assertLess(p["lock_sheen"], 1.0)
        self.assertLessEqual(p["meso4"], 0.7)
        self.assertLess(p["furrow"], 1.25)
        self.assertLess(p["sharpen"], hs.LOOK["sharpen"])
        self.assertEqual(p["lines4"], 1.0)  # Dec 23 fat/lines, not Neon 0.28
        self.assertAlmostEqual(
            (p["hair_melanin"] * p["lash_melanin"]) / hc.LOOK["hair_melanin"],
            1.0, delta=0.15)
        # brow pigment product preserved across hair melanin change
        self.assertAlmostEqual(p["hair_melanin"] * p["brow_melanin"],
                               3.0 * 0.65, delta=0.05)

    def test_portrait_key_flux_matched(self):
        old = 0.38 * 0.44 * hc.OCTA.irradiance
        k = hs.PORTRAIT_KEY
        self.assertAlmostEqual(k.size[0] * k.size[1] * k.irradiance / old,
                               1.0, delta=0.10)
        self.assertGreater(k.irradiance / hc.OCTA.irradiance, 1.35)


class MathTest(unittest.TestCase):
    def test_lk_clamp_preserves_sublock_sign(self):
        for rnd in (0.0, 0.5, 1.0):
            lk = min(0.74, hs.PORTRAIT["crop_lock"] * (0.7 + 0.5 * rnd)
                     + 0.85 * 0.24)  # lock_part worst case, clamped after
            self.assertGreaterEqual(1.0 - min(lk, 0.74), 0.26)

    def test_forehead_rg_shift(self):
        pred = 1.523 * math.exp((-0.040 + 0.215) * 0.20)
        self.assertTrue(1.57 <= pred <= 1.61, pred)

    def test_quad_strain_invariants(self):
        rest = ((0.0, 0.0, 0.0), (0.002, 0.0, 0.0),
                (0.002, 0.002, 0.0), (0.0, 0.002, 0.0))
        rot = ((1.0, 2.0, 0.0), (1.0, 2.002, 0.0),
               (0.998, 2.002, 0.0), (0.998, 2.0, 0.0))
        a, s = py_quad_strain(*rot, *rest)
        self.assertAlmostEqual(a, 0.0, places=6)
        self.assertAlmostEqual(s, 0.0, places=6)
        iso = tuple(_mul(p, 1.3) for p in rest)
        a, s = py_quad_strain(*iso, *rest)
        self.assertAlmostEqual(a, math.log(1.69), places=5)
        self.assertAlmostEqual(s, 0.0, places=6)
        aniso = tuple((p[0] * 1.25, p[1] * 0.8, 0.0) for p in rest)
        a, s = py_quad_strain(*aniso, *rest)
        self.assertAlmostEqual(a, 0.0, places=5)
        self.assertAlmostEqual(s, math.log(1.5625), places=5)

    def test_blood_ema_asymmetric(self):
        seq = [-0.2] + [-0.5] * 6 + [0.2] * 6
        got = py_blood_ema(seq)
        self.assertEqual(got[0], -0.2)
        blanch = abs(got[1] - got[0]) / 0.3
        flush = abs(got[7] - got[6]) / abs(0.2 - got[6])
        self.assertGreater(blanch, 4.0 * flush)


class EarAndHairlineTest(unittest.TestCase):
    def test_ear_sculpt(self):
        pts = [(0.0, -0.16, 1.59), (0.075, -0.047, 1.603),
               (0.075, -0.055, 1.599), (-0.075, -0.055, 1.599),
               (0.078, -0.064, 1.600)]
        self.assertEqual(hc.sculpt_ear_interior(pts, pts, 0.0), pts)
        got = hc.sculpt_ear_interior(pts, pts, 3.6)
        self.assertEqual(got[0], pts[0])
        self.assertLess(got[1][0], pts[1][0] - 0.0020)
        self.assertLess(got[2][0], got[1][0])
        self.assertGreater(got[3][0], pts[3][0] + 0.0025)
        self.assertGreater(got[4][0], pts[4][0])

    def test_hairline_asym_breaks_centre_peak(self):
        self.assertAlmostEqual(hc.hairline(0.0, -0.130), 1.6895, places=4)
        self.assertGreater(hc.hairline(0.012, -0.130, 1.0),
                           hc.hairline(-0.016, -0.130, 1.0) + 0.001)


if __name__ == "__main__":
    unittest.main()
