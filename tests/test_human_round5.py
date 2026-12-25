"""Round 5 Gemini consensus guards: dormant groom levers on, eye light
decoupled (area not env_cap), so hair_strand_contrast >= 0.15 and
eye_contrast <= 20 can hold at once. Constants are medians of 10 combos."""
import unittest
from pathlib import Path

from software_factory import human_creative as hc

NATIVE = Path(__file__).resolve().parent.parent / "native" / "rattle_pt"


class Round5Test(unittest.TestCase):
    def test_dormant_groom_levers_on(self):
        look = hc.LOOK
        self.assertGreaterEqual(look["lock_sheen"], 0.55)
        self.assertLessEqual(look["lock_sheen"], 0.65)
        for key in ("fringe_sweep", "edge_rag", "edge_gap", "side_fade"):
            self.assertGreater(look[key], 0, key)
        self.assertGreaterEqual(look["wisps"], 3000)

    def test_hair_wool_constants_tightened(self):
        look = hc.LOOK
        self.assertEqual((look["hair_bm"], look["hair_bn"]), (0.18, 0.26))
        self.assertEqual(look["comb_px"], 2)
        self.assertEqual(look["denoise_hair"], 0.04)
        self.assertLess(look["hair_cap"], 0.22)

    def test_eye_light_decoupled(self):
        self.assertTrue(8.5 <= hc.ROOMS["loft"]["env_cap"] <= 10.5)
        self.assertGreater(hc.OCTA.size[0] * hc.OCTA.size[1], 0.27 * 0.32)
        self.assertLess(hc.OCTA.irradiance, 3.15)
        self.assertLess(hc.EXPRESSION["eyeWide_L"], 0.22)
        self.assertLess(hc.EXPRESSION["eyeWide_R"], 0.18)

    def test_lash_melanin_softened(self):
        groom = (NATIVE / "groom2.h").read_text()
        self.assertIn("mel * 1.05f", groom)
        self.assertNotIn("mel * 1.25f", groom)
        # levers the LOOK now drives must exist natively
        for name in ("LOCK_SHEEN", "FRINGE_SWEEP", "EDGE_RAG",
                     "EDGE_GAP", "SIDE_FADE"):
            self.assertIn(name, groom)


if __name__ == "__main__":
    unittest.main()
