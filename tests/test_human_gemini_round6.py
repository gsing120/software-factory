"""Gemini round 6 brief, mapped to repo constants in human_skin.PORTRAIT.

The round's Gemini answers were blocked at Google 2-Step Verification
(hidden_files/gemini-round-6/ROUND-6-LOG.md), so these values are the
brief's measured priorities mapped onto levers the tracer already reads,
chosen by window trials. Nothing here says the portrait is good: the
pixel gates are measured on the finished render, Gurvir's eyes decide.
"""
import re
import unittest
from pathlib import Path

from software_factory import human_creative as hc
from software_factory import human_skin as hs

NATIVE = Path(__file__).resolve().parent.parent / "native" / "rattle_pt"

MAPPED = (
    "px_mm", "meso4", "oil_t", "relief_shade", "cavity", "grain",
    "sharpen", "peach", "ear_um", "ear_warm", "neck4", "lid_fold",
    "root_tip", "lock_spread", "loose_hairs", "crop_frizz_mm",
    "lash_melanin", "brow_tuft", "veins", "meniscus", "iris_caustic",
    "tear_ripple", "lip_tone", "lip_mix", "lip_grad", "lip_wet",
    "lip_fold_um", "rib_cavity", "stitch", "cloth_bump")


class MappedConstantsTest(unittest.TestCase):
    def test_every_mapped_key_is_read_by_the_tracer(self):
        """A key no C file reads would change nothing, silently."""
        code = "".join(p.read_text() for p in NATIVE.glob("*.[ch]"))
        asked = set(re.findall(r'\bc[fvs]\("([a-z0-9_]+)"', code))
        for key in MAPPED:
            with self.subTest(key=key):
                self.assertIn(key, hs.PORTRAIT)
                self.assertIn(key, asked)

    def test_the_talking_clip_does_not_inherit_them(self):
        shared = {**hc.LOOK, **hs.LOOK}
        for key in ("meso4", "oil_t", "lip_tone", "rib_cavity",
                    "root_tip", "ear_warm"):
            self.assertNotIn(key, shared)

    def test_skin_regions_are_decoupled_not_just_turned_up(self):
        look = hs.PORTRAIT
        # meso net faded by the portrait's real pixel size
        self.assertEqual(look["px_mm"], 0.18)
        self.assertTrue(0 < look["meso4"] <= 0.7)
        # cheek grit came from added grain/sharpening: both go down
        self.assertLess(look["grain"], hs.LOOK["grain"])
        self.assertLess(look["sharpen"], hs.LOOK["sharpen"])
        # forehead fine detail comes from relief shading instead
        self.assertGreater(look["relief_shade"], hs.LOOK["relief_shade"])
        self.assertLess(look["furrow"], 1.25)   # scales above this

    def test_darker_hair_does_not_darken_the_lashes(self):
        was = hc.LOOK["hair_melanin"] * 1.0     # lash_melanin default
        now = hs.PORTRAIT["hair_melanin"] * hs.PORTRAIT["lash_melanin"]
        self.assertAlmostEqual(now / was, 1.0, delta=0.15)

    def test_lip_paint_keeps_its_gate_margin(self):
        # painted_lip_red sat at 0.1202 of a 0.13 limit in round 6
        self.assertLessEqual(hs.PORTRAIT["lip_mix"], 0.4)
        self.assertLessEqual(hs.PORTRAIT["lip_grad"], 0.2)
        red, green, blue = hs.PORTRAIT["lip_tone"]
        self.assertTrue(red > green > blue)

    def test_temple_wool_levers_move_the_right_way(self):
        self.assertLess(hs.PORTRAIT["crop_frizz_mm"],
                        hc.LOOK["crop_frizz_mm"])
        self.assertGreater(hs.PORTRAIT["lock_spread"], 0)
        self.assertGreater(hs.PORTRAIT["root_tip"], 0)


if __name__ == "__main__":
    unittest.main()
