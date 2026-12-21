import unittest

from software_factory import tripo_ultra as tu


def synthetic_face():
    pts = []
    for i in range(41):
        for j in range(41):
            x = -0.05 + i * 0.0025
            y = 0.82 + j * 0.004
            pts.append((x, y, 0.055))
    return pts


class TripoUltraTest(unittest.TestCase):
    def test_morphs_nonempty_and_bounded(self):
        morphs = tu.generate_morphs(synthetic_face())
        self.assertEqual(set(morphs), set(tu.MORPH_NAMES))
        for name, entries in morphs.items():
            self.assertTrue(entries, name)
            for _, dx, dy, dz in entries:
                self.assertLess(max(abs(dx), abs(dy), abs(dz)), 0.03, name)

    def test_jaw_moves_down_blink_moves_down(self):
        morphs = tu.generate_morphs(synthetic_face())
        self.assertLess(min(e[2] for e in morphs["jawOpen"]), -0.002)
        self.assertLess(min(e[2] for e in morphs["eyeBlinkLeft"]), -0.002)

    def test_lipsync_curve_maps_channels(self):
        curve = tu.lipsync_demo_curve()
        self.assertEqual(curve["fps"], 30.0)
        self.assertGreater(len(curve["frames"]), 30)
        self.assertGreater(max(f["jawOpen"] for f in curve["frames"]), 0.5)
        self.assertGreater(max(f["viseme_PP"] for f in curve["frames"]), 0.5)

    def test_editor_embeds_no_external_urls(self):
        html = tu._EDITOR
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertIn("MAT4:16", html)


if __name__ == "__main__":
    unittest.main()
