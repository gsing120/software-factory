"""Round 4 Gemini consensus guards: constants every model agreed on, and
the native fixes (dens_edge band, groom cliff, relief clamp) in source."""
import unittest
from pathlib import Path

from software_factory import human_creative as hc
from software_factory import human_skin as hs

NATIVE = Path(__file__).resolve().parent.parent / "native" / "rattle_pt"


class Round4Test(unittest.TestCase):
    def test_hair_wool_constants(self):
        look = hc.LOOK
        self.assertLess(look["hair_bm"], 0.22)  # round5
        self.assertLessEqual(look["comb_px"], 3)
        self.assertLessEqual(look["denoise_hair"], 0.06)
        self.assertEqual(look["edge_hairs"], 10500)
        self.assertEqual(look["crop_frizz_mm"], 0.14)
        self.assertLessEqual(look["hair_cap"], 0.22)

    def test_eyes_unhooded_and_light_frontal(self):
        self.assertLess(hc.EXPRESSION["browDown_L"], 0.20)
        self.assertGreater(hc.EXPRESSION["eyeWide_L"], 0.08)  # round5 lowered
        self.assertGreater(hc.OCTA.centre[1], -1.30)   # frontal, in the eyes
        self.assertLess(hc.OCTA.centre[2], 2.20)       # lower than round 3
        self.assertLess(hc.ROOMS["loft"]["env_cap"], 14)  # round5

    def test_skin_look(self):
        self.assertEqual(hs.LOOK["vellus"], 16000)
        self.assertLess(hs.LOOK["denoise"], 0.9)
        self.assertGreater(hs.LOOK["relief_shade"], 1.15)

    def test_slim_neck_gentler_and_wider(self):
        x, _, _ = hc.slim_neck((0.060, 0.0, 1.460))
        self.assertAlmostEqual(x, 0.060 * (1 - 0.098), places=9)
        # mid-ramp is partial, not a pinch: z=1.52 still tapers some
        x2, _, _ = hc.slim_neck((0.060, 0.0, 1.520))
        self.assertTrue(0.060 * (1 - 0.098) < x2 < 0.060)
        self.assertEqual(hc.slim_neck((0.030, -0.130, 1.505)),
                         (0.030, -0.130, 1.505))  # chin untouched

    def test_hairline_temple_recession(self):
        centre = hc.hairline(0.0, -0.130)
        temple = hc.hairline(0.055, -0.130)
        self.assertGreater(centre - temple, 0.012)

    def test_native_round4_fixes_present(self):
        groom = (NATIVE / "groom2.h").read_text()
        self.assertIn("smooth(1.640f, 1.672f, p.z)", groom)   # dens_edge band
        self.assertNotIn("top > .06f ? KN : 4", groom)        # cliff removed
        skin = (NATIVE / "skin2.h").read_text()
        self.assertIn("clampf(a.x / b.x, .45f, 1.55f)", skin)  # relief clamp
        self.assertIn("smooth(.05f, .65f, scalp)", skin)       # shine damping
        # round 7 blends from these values; the round 4 ones are the 0 end
        self.assertIn("lerp(.78f, .92f, sf), lerp(66.f, 74.f,", skin)  # forehead
        self.assertIn("lerp(.94f, 1.04f, ft), lerp(9.f, 14.f, ft)", skin)  # cheek
        shade = (NATIVE / "shade.h").read_text()
        self.assertIn("p.z < 1.548f", shade)                   # ear lobe


if __name__ == "__main__":
    unittest.main()
