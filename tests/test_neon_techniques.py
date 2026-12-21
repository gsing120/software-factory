import unittest

from software_factory.human_cycles import CYCLES
from software_factory.neon_techniques import (
    DagCache, VERIFIED, bilateral_sss, charlie_sheen, chiang_hair_lut,
    collar_tube_smooth, corneal_refraction_offset, coverage_alpha,
    dual_lobe_spec, flip_roi_error, pbr_neutral_tonemap,
    shrink_failure, tile_splat_budget, wboit_blend)


class NeonTechniquesTest(unittest.TestCase):
    def test_verified_licences(self):
        names = {v[0]: v[2] for v in VERIFIED}
        self.assertEqual(names["GPUOpen-Effects/TressFX"], "MIT")
        self.assertEqual(names["google/filament"], "Apache-2.0")
        self.assertIn("MPL", names["HypothesisWorks/hypothesis"])

    def test_cycles_161_176(self):
        self.assertEqual([c for c in range(161, 177) if c in CYCLES],
                         list(range(161, 177)))
        self.assertIn("candidate v176", CYCLES[176])

    def test_coverage_and_wboit(self):
        self.assertEqual(coverage_alpha(0.5), 0.5)
        self.assertEqual(coverage_alpha(2.0), 1.0)
        rgb, reveal = wboit_blend([((1, 0, 0), 0.5, 1.0),
                                   ((0, 0, 1), 0.5, 2.0)])
        self.assertTrue(0 <= reveal <= 1)
        self.assertGreater(rgb[0], rgb[2])

    def test_bilateral_sss_edge_aware(self):
        rgba = bytes([210, 160, 130, 255] * 8
                     + [40, 30, 25, 255] * 8)
        out = bilateral_sss(rgba, 4, 4, bytearray([1] * 16))
        self.assertEqual(len(out), len(rgba))
        self.assertGreater(out[0], 150)

    def test_filament_lobes_tonemap(self):
        self.assertGreater(charlie_sheen(0.2, 0.5), 0)
        self.assertGreater(dual_lobe_spec(0.9, 0.4), 0)
        mapped = pbr_neutral_tonemap((1.4, 1.1, 0.9))
        self.assertLessEqual(max(mapped), 1.0)

    def test_dag_flip_chiang_collar_tile_shrink(self):
        dag = DagCache()
        self.assertEqual(dag.get_or_compute("a", [1], lambda: 7,
                                            depends=("skin",)), 7)
        dag.get_or_compute("a", [1], lambda: 9, depends=("skin",))
        self.assertEqual(dag.stats()["hit_rate"], 0.5)
        self.assertEqual(dag.invalidate("skin"), 1)
        img = bytes([200, 150, 120, 255] * 64)
        self.assertEqual(flip_roi_error(img, img, 8, 8), 0.0)
        self.assertEqual(len(chiang_hair_lut()), 16)
        self.assertGreater(corneal_refraction_offset(0.2),
                           corneal_refraction_offset(0.95))
        pts = collar_tube_smooth([(0, 0, 0), (1, 0, 0),
                                  (1, 1, 0), (0, 1, 0)])
        self.assertEqual(len(pts), 16)
        self.assertEqual(tile_splat_budget(360, 450)["active_cap"], 256)
        shrunk = shrink_failure({"a": 8.0, "b": 4.0},
                                lambda p: p["a"] > 1)
        self.assertLessEqual(shrunk["a"], 2.0)


if __name__ == "__main__":
    unittest.main()
