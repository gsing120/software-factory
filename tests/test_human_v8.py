"""Geometry v8: aperture/feather/shoulder helpers (light)."""
import unittest

from software_factory.human_v8 import (
    ANCHOR_MOE_RECEIPT, GURVIR_JUDGMENT, aperture_z_scale,
    garment_rebuild, nose_edge_feather, real_ears, shoulder_line_z,
)
from software_factory.mesh import Mesh, MeshPart


def _part(name, verts, material="skin"):
    return MeshPart(name=name, category="body", material=material,
                    mesh=Mesh(vertices=verts, triangles=[]),
                    ao=[1.0] * len(verts))


class TestAperture(unittest.TestCase):
    def test_sclera_compressed_most(self):
        self.assertLess(aperture_z_scale("eye_sclera_l"),
                        aperture_z_scale("eye_iris_l"))
        self.assertLess(aperture_z_scale("eye_iris_l"), 1.0)
        self.assertEqual(aperture_z_scale("nose_bridge"), 1.0)


class TestNoseFeather(unittest.TestCase):
    def test_edge_sinks_centre_does_not(self):
        self.assertEqual(nose_edge_feather(0.0), 0.0)
        self.assertGreater(nose_edge_feather(0.020), 0.004)
        self.assertGreater(nose_edge_feather(0.020),
                           nose_edge_feather(0.012))


class TestShoulderLine(unittest.TestCase):
    def test_slopes_down_outward(self):
        self.assertGreater(shoulder_line_z(0.05), shoulder_line_z(0.20))
        self.assertGreater(shoulder_line_z(0.20), shoulder_line_z(0.35))


class TestGarmentRebuild(unittest.TestCase):
    def test_dome_capped_and_chest_pulled_in(self):
        top = _part("garment_top",
                    [(0.30, -0.24, 1.49), (0.0, -0.24, 1.30)],
                    material="garment_top")
        garment_rebuild([top])
        (x, y, z), (_x2, y2, _z2) = top.mesh.vertices
        self.assertLess(z, 1.40)
        self.assertGreater(y, -0.24)
        self.assertGreater(y2, -0.24)


class TestRealEars(unittest.TestCase):
    def test_lobe_raised(self):
        lobe = _part("ear_lobe_l", [(0.073, -0.004, 1.580)])
        real_ears([lobe])
        self.assertGreater(lobe.mesh.vertices[0][2], 1.583)


class TestReceiptsHonest(unittest.TestCase):
    def test_one_judgment_not_claimable(self):
        self.assertEqual(GURVIR_JUDGMENT["judgments_total"], 1)
        self.assertFalse(GURVIR_JUDGMENT["claimable"])
        self.assertEqual(GURVIR_JUDGMENT["winner"], "geometry-v7")

    def test_anchor_moe_gate_not_met(self):
        self.assertTrue(ANCHOR_MOE_RECEIPT["constant_time_proved"])
        self.assertFalse(ANCHOR_MOE_RECEIPT["quality_gate_met"])


if __name__ == "__main__":
    unittest.main()
