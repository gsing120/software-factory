import unittest

from software_factory.human_v4 import (
    V4_DNA_DELTAS,
    dna_v4,
    laplacian_smooth_skin,
    sculpt_proportions,
)
from software_factory.human_v3 import hierarchical_neural_particles, particles_v3


class _Mesh:
    def __init__(self, vertices, triangles):
        self.vertices = vertices
        self.triangles = triangles
        self.normals = [(0, 0, 1)] * len(vertices)


class _Part:
    def __init__(self, name, vertices, triangles=((0, 1, 2),)):
        self.name = name
        self.mesh = _Mesh(vertices, list(triangles))


ANCHORS = {"eye_l": (0.034, -0.085, 1.629),
           "mouth_center": (0.0, -0.104, 1.562)}


class HumanV4Tests(unittest.TestCase):
    def test_dna_deltas_fix_named_flaws(self):
        dna = dna_v4()
        self.assertLess(dna.nose_length, 1.019248)       # v2 long nose
        self.assertLess(dna.carotenoid, 0.16811)          # v2 orange skin
        self.assertGreater(dna.hair_volume, 0.538756)     # v3 hair cap
        self.assertLess(dna.eye_size, 0.988541)           # stare
        self.assertGreater(dna.lip_fullness_lower, dna.lip_fullness_upper)
        self.assertLess(dna.shoulder_width, 1.0)          # shirt dome
        self.assertEqual(V4_DNA_DELTAS["camera_focal_mm"], 85.0)

    def test_sculpt_compresses_forehead_and_narrows_ears(self):
        crown = _Part("hair_volume", [(0.0, -0.05, 1.80)])
        ear = _Part("ear_pinna_l", [(0.100, 0.0, 1.60)])
        report = sculpt_proportions([crown, ear], ANCHORS)
        self.assertLess(crown.mesh.vertices[0][2], 1.80)
        self.assertLess(ear.mesh.vertices[0][0], 0.100)
        self.assertGreater(ear.mesh.vertices[0][0], 0.084)
        self.assertEqual(crown.mesh.normals, [])  # no stale facet normals
        self.assertGreater(report["max_displacement_mm"], 0)

    def test_macro_smooth_only_skin_shell(self):
        skin = _Part("body_skin",
                     [(0, 0, 1.2), (0.1, 0, 1.2), (0, 0.1, 1.3), (0, 0, 1.4)],
                     ((0, 1, 2), (0, 2, 3)))
        nose = _Part("nose_bridge", [(0, -0.12, 1.6)])
        before = list(nose.mesh.vertices)
        report = laplacian_smooth_skin([skin, nose])
        self.assertEqual(report["part"], "body_skin")
        self.assertEqual(nose.mesh.vertices, before)

    def test_v3_plumbing_receipts_kept(self):
        self.assertEqual(len(particles_v3()), 62)
        r = hierarchical_neural_particles(particles_v3(), total_budget=4080)
        self.assertTrue(r["budget_fixed"])
        self.assertLessEqual(r["child_budget"], 4080)


if __name__ == "__main__":
    unittest.main()
