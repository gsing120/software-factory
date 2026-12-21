import unittest

from software_factory.cloth_tear import (
    TearMaterial, apply_neural_correction, make_hoodie_panel, make_sleeve,
    tear_features,
)


class ClothTearTests(unittest.TestCase):
    def test_gravity_alone_does_not_tear(self):
        cloth = make_hoodie_panel(14, 16)
        rep = cloth.simulate(90)
        self.assertEqual(rep["torn_sticks"], 0)
        self.assertGreater(rep["max_strain"], 0.0)
        self.assertLess(rep["max_strain"], cloth.material.yield_strain)

    def test_pull_tears_and_opens_holes(self):
        cloth = make_hoodie_panel(18, 20)
        before = len(cloth.alive_triangles())
        rep = cloth.pull(cloth.nearest_point((0.2, 0.85, 0.16)),
                         (0.55, 0.5, 0.42), steps=70, hold_steps=20)
        self.assertGreater(rep["torn_sticks"], 0)
        self.assertLess(rep["alive_triangles"], before)
        self.assertTrue(all(e.reason in ("overstrain", "damage", "knit-run", "cut")
                            for e in cloth.events))

    def test_knit_run_propagates_down_wale_and_unravels(self):
        cloth = make_hoodie_panel(14, 20)
        self.assertTrue(cloth.seed_knit_run(7, 3))
        cloth.simulate(60)
        rows = sorted(r for c, r in cloth.freed_loops if c == 7)
        self.assertGreater(len(rows), 5)
        self.assertEqual(rows, list(range(3, 3 + len(rows))))  # domino, no gaps
        self.assertGreater(cloth.unravelled_yarn_m, 0.0)
        self.assertFalse(cloth.seed_knit_run(99, 0))

    def test_run_arrests_when_threshold_high(self):
        mat = TearMaterial(knit_threshold=5.0)  # friction/curvature wins
        cloth = make_hoodie_panel(12, 16, material=mat)
        cloth.seed_knit_run(6, 3)
        cloth.simulate(40)
        self.assertEqual(len(cloth.freed_loops), 1)  # seed only, arrested

    def test_strain_transparency_and_skin_blend(self):
        cloth = make_hoodie_panel(16, 18)
        cloth.pull(cloth.nearest_point((0.2, 0.85, 0.16)),
                   (0.45, 0.6, 0.35), steps=50, hold_steps=0)
        alphas, blends = cloth.vertex_alpha(), cloth.skin_blend()
        self.assertLess(min(alphas), cloth.material.base_alpha)
        self.assertGreaterEqual(min(alphas), cloth.material.min_alpha)
        self.assertGreater(max(blends), 0.0)
        self.assertTrue(all(0.0 <= b <= 1.0 for b in blends))

    def test_cut_and_sleeve_tube(self):
        sleeve = make_sleeve(14, 16)
        cut = sleeve.cut((0.42, 1.1, 0.0), 0.06)
        self.assertGreater(cut, 0)
        rep = sleeve.simulate(30)
        self.assertGreaterEqual(rep["torn_sticks"], cut)

    def test_deterministic_replay_and_receipt(self):
        def run():
            cloth = make_hoodie_panel(12, 14)
            cloth.seed_knit_run(6, 3)
            return cloth.pull(cloth.nearest_point((0.15, 0.9, 0.16)),
                              (0.4, 0.65, 0.3), steps=40, hold_steps=10)
        a, b = run(), run()
        self.assertEqual(a["positions_sha256"], b["positions_sha256"])
        self.assertEqual(a["receipt_sha256"], b["receipt_sha256"])

    def test_neural_correction_clamped_and_features(self):
        cloth = make_hoodie_panel(10, 12)
        cloth.simulate(10)
        feats = tear_features(cloth)
        self.assertEqual(len(feats), 8)

        class FakeCorrector:
            def predict(self, features):
                return (1.0, 0.0, 0.0)  # absurd delta must clamp
        delta = apply_neural_correction(cloth, FakeCorrector())
        self.assertLessEqual(abs(delta[0]), 0.02 + 1e-9)
        self.assertEqual(cloth.events, [])  # neural path never tears

    def test_material_validation(self):
        with self.assertRaises(ValueError):
            TearMaterial(yield_strain=0.9, tear_strain=0.5)


if __name__ == "__main__":
    unittest.main()
