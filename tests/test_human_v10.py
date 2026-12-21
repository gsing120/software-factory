"""Geometry v10: hair/brow/collar fixes, neural gate, licence."""
import unittest

from software_factory.human_v10 import (build_v10, distill_student_v10,
                                       hair_density_v10)
from software_factory.human_v9 import LICENCE, verify_assets


class TestV10(unittest.TestCase):
    def test_assets_and_licence(self):
        self.assertTrue(all(v["match"] for v in verify_assets().values()))
        self.assertIn("CC0", LICENCE["assets"])
        self.assertIn("not in app path", LICENCE["blender_cycles"])

    def test_hair_no_side_sheets(self):
        # below ear top at the sides: no hair (v9 sheets hung to jaw)
        self.assertEqual(hair_density_v10(0.075, -0.04, 1.60), 0.0)
        self.assertEqual(hair_density_v10(-0.075, -0.04, 1.58), 0.0)
        # top and front hairline present
        self.assertGreater(hair_density_v10(0.0, -0.05, 1.72), 0.0)
        self.assertEqual(hair_density_v10(0.0, -0.14, 1.65), 0.0)

    def test_build_parts(self):
        build, materials, light, receipt, timings = build_v10(
            lod="preview")
        names = [p.name for p in build.parts]
        for want in ("hair_volume", "hair_strands", "eyebrow_l",
                     "eyebrow_r", "garment_top", "garment_collar"):
            self.assertIn(want, names)
        self.assertNotIn("teeth_upper", names)
        # no hair strand point below ear top on the visible sides
        for p in build.parts:
            if p.name.startswith("hair_strands"):
                for x, y, z in p.mesh.vertices:
                    if y < 0.010:
                        self.assertGreaterEqual(z, 1.630)
        # collar sits at base of neck, not a turtleneck
        collar = next(p for p in build.parts
                      if p.name == "garment_collar")
        zs = [v[2] for v in collar.mesh.vertices]
        self.assertLess(max(zs), 1.49)
        self.assertGreater(min(zs), 1.42)
        self.assertEqual(receipt["version"], "geometry-v10")

    def test_neural_patch_gate_honest(self):
        _, r = distill_student_v10()
        self.assertLess(r["student_rmse_mm"], r["parent_only_rmse_mm"])
        self.assertEqual(r["gate_promote"],
                         r["student_rmse_mm"]
                         <= 0.90 * r["parent_only_rmse_mm"])
        self.assertIn("spatial blocks", r["split"])
        self.assertIn("not", r["note"])  # analytic-fit caveat present


if __name__ == "__main__":
    unittest.main()
