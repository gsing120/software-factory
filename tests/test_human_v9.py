"""Geometry v9: CC0 base, licence, LOD, distillation gate (light)."""
import unittest
from software_factory.human_v9 import (LICENCE, distill_student,
                                       scalp_density, verify_assets)


class TestV9(unittest.TestCase):
    def test_assets_sha_match(self):
        self.assertTrue(all(v["match"] for v in verify_assets().values()))

    def test_licence_boundary(self):
        self.assertIn("CC0", LICENCE["assets"])
        self.assertIn("never shipped", LICENCE["program_code"])
        self.assertIn("not in app path", LICENCE["blender_cycles"])

    def test_scalp_density_ear_excluded(self):
        self.assertEqual(scalp_density(0.08, -0.04, 1.61), 0.0)
        self.assertGreater(scalp_density(0.0, 0.02, 1.70), 0.0)

    def test_distillation_gate_honest(self):
        _, r = distill_student()
        self.assertLess(r["student_rmse_mm"], r["parent_only_rmse_mm"])
        self.assertEqual(r["gate_promote"],
                         r["student_rmse_mm"] <= 0.90 * r["parent_only_rmse_mm"])
        self.assertLess(abs(r["int8_quantized_rmse_mm"]
                            - r["student_rmse_mm"]), 0.01)


if __name__ == "__main__":
    unittest.main()
