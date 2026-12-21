import unittest

from software_factory.blender_human import (
    ANCHORS, ARKIT_52, LICENCES, VISEMES_15, all_morph_names, morph_deltas,
    morph_rule,
)


class BlenderHumanSpecTest(unittest.TestCase):
    def test_52_plus_15_unique(self):
        names = all_morph_names()
        self.assertEqual(len(ARKIT_52), 52)
        self.assertEqual(len(VISEMES_15), 15)
        self.assertEqual(len(names), 67)
        self.assertEqual(len(set(names)), 67)

    def test_every_morph_has_rule_and_anchor(self):
        for name in ARKIT_52:
            anchor, direction, amp, radius = morph_rule(name)
            self.assertIn(anchor, ANCHORS)
            self.assertGreater(amp, 0)
            self.assertGreater(radius, 0)
            self.assertTrue(any(direction))

    def test_sil_empty_and_aa_moves_jaw_down(self):
        pts = [(0.0, -0.05, 0.85), (0.02, -0.055, 0.86), (0.0, 0.0, 0.5)]
        self.assertEqual(morph_deltas("viseme_sil", pts), {})
        aa = morph_deltas("viseme_aa", pts)
        self.assertTrue(aa)
        self.assertLess(aa[0][2], 0)  # jaw drops in Blender z-up

    def test_blink_moves_down_and_face_only(self):
        pts = [(-0.021, -0.052, 0.905), (0.0, 0.05, 0.905), (0.0, -0.05, 0.4)]
        blink = morph_deltas("eyeBlinkLeft", pts)
        self.assertIn(0, blink)
        self.assertLess(blink[0][2], 0)
        self.assertNotIn(1, blink)  # back of head untouched
        self.assertNotIn(2, blink)  # body untouched

    def test_licence_boundary_recorded(self):
        self.assertIn("GPL external tool", LICENCES["blender"])
        self.assertIn("none", LICENCES["addons"])
        self.assertIn("CC0", LICENCES["makehuman_helpers"])
        self.assertTrue(any("SMPL" in r for r in LICENCES["rejected"]))


if __name__ == "__main__":
    unittest.main()
