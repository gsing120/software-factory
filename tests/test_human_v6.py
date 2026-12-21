"""Geometry v6: landmark optimizer, eye rebuild, bump gate, garment."""
import unittest

from software_factory.human_v6 import (
    REFERENCE_LANDMARKS_MM, landmark_error_mm, optimize_proportions,
    _predicted,
)
from software_factory.materials import PBRMaterial
from software_factory.render import _extract_material


class TestLandmarkOptimizer(unittest.TestCase):
    MEASURED = {
        "mouth_z": 54.76, "nose_base_z": 69.0, "eye_z": 122.34,
        "brow_z": 138.0, "hairline_z": 165.0, "crown_z": 215.0,
        "jaw_width": 130.0, "cheek_width": 152.0, "temple_width": 150.0,
        "ipd": 68.2, "eye_width": 23.0, "iris_diameter": 10.0,
        "nose_width": 34.0, "mouth_width": 46.0, "ear_span": 196.0,
        "nose_protrusion": 43.8,
    }

    def test_optimizer_reduces_landmark_error(self):
        before = landmark_error_mm(self.MEASURED)
        params, report = optimize_proportions(self.MEASURED)
        after = landmark_error_mm(_predicted(self.MEASURED, params))
        self.assertLess(after, before)
        self.assertLess(after, 6.0)
        self.assertGreater(report["evaluations"], 50)

    def test_optimizer_deterministic_and_bounded(self):
        p1, _ = optimize_proportions(self.MEASURED)
        p2, _ = optimize_proportions(self.MEASURED)
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(p1["eye_scale"], 1.0)
        self.assertLessEqual(p1["ear_inset"], 1.0)
        self.assertGreater(p1["nose_pullback"], 0.2)

    def test_reference_targets_present(self):
        self.assertEqual(REFERENCE_LANDMARKS_MM["iris_diameter"], 12.0)
        self.assertLess(REFERENCE_LANDMARKS_MM["nose_protrusion"], 40.0)


class TestBumpStrength(unittest.TestCase):
    def test_bump_strength_plumbs_to_shade_mat(self):
        mat = PBRMaterial(name="skin", bump_strength=2.4,
                          subsurface_weight=0.38)
        shade = _extract_material(mat, "skin")
        self.assertEqual(shade.bump_strength, 2.4)

    def test_default_bump_zero(self):
        shade = _extract_material(PBRMaterial(name="skin"), "skin")
        self.assertEqual(shade.bump_strength, 0.0)


if __name__ == "__main__":
    unittest.main()
