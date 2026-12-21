import unittest

from software_factory.human_v5 import (
    forehead_and_nostrils,
    hairline_rooting_part,
    rebuild_eyelids,
    reshape_garment,
)


class _Mesh:
    def __init__(self, vertices, triangles=((0, 1, 2),)):
        self.vertices = list(vertices)
        self.triangles = list(triangles)
        self.normals = [(0, 0, 1)] * len(vertices)


class _Part:
    def __init__(self, name, vertices):
        self.name = name
        self.mesh = _Mesh(vertices)
        self.normals = [(0, 0, 1)] * len(vertices)
        self.ao = []


ANCHORS = {"eye_l": (0.034, -0.085, 1.629), "eye_r": (-0.034, -0.085, 1.629),
           "mouth_center": (0.0, -0.104, 1.562)}


class HumanV5Tests(unittest.TestCase):
    def test_upper_lid_margin_drops_and_dome_flattens(self):
        lid = _Part("eyelid_upper_l",
                    [(0.034, -0.098, 1.632), (0.034, -0.099, 1.645),
                     (0.050, -0.095, 1.638)])
        sclera = _Part("eye_sclera_l",
                       [(0.034, -0.097, 1.620), (0.034, -0.097, 1.638),
                        (0.040, -0.096, 1.629)])
        report = rebuild_eyelids([lid, sclera], ANCHORS)
        self.assertLess(lid.mesh.vertices[0][2], 1.632)      # margin drop
        self.assertGreater(lid.mesh.vertices[1][1], -0.099)  # dome back
        self.assertTrue(all(0.5 < a <= 0.92 for a in lid.ao))
        self.assertAlmostEqual(min(sclera.ao), 0.35, places=2)
        self.assertIn("eyelid_upper_l", report["parts"])

    def test_hairline_rooting_roots_on_forehead(self):
        skin_verts = [(x / 100.0, -0.085, z / 1000.0)
                      for x in range(-8, 9) for z in range(1660, 1741, 4)]
        skin = _Part("body_skin", skin_verts)
        part, report = hairline_rooting_part(
            [skin], ANCHORS, {"brow": 1.655}, count=60)
        self.assertIsNotNone(part)
        self.assertGreater(report["strands"], 30)
        roots_z = [v[2] for v in part.mesh.vertices[::20]]
        self.assertTrue(all(1.67 < z < 1.71 for z in roots_z))

    def test_garment_shoulder_drops_and_collar_scoops(self):
        top = _Part("garment_top",
                    [(0.19, 0.0, 1.46), (0.05, -0.10, 1.46),
                     (0.19, 0.05, 1.30)])
        collar = _Part("garment_collar",
                       [(0.0, -0.075, 1.50), (0.07, 0.0, 1.50),
                        (0.0, 0.075, 1.47)])
        reshape_garment([top, collar], ANCHORS)
        self.assertLess(top.mesh.vertices[0][2], 1.46)   # shoulder slope
        self.assertLess(min(top.ao), 0.85)               # shelf AO
        self.assertLess(collar.mesh.vertices[0][2], 1.50)  # front scoop

    def test_nostril_softens_and_forehead_compresses(self):
        nostril = _Part("nostril_l",
                        [(0.012, -0.11, 1.585), (0.020, -0.11, 1.585),
                         (0.016, -0.11, 1.595)])
        skin = _Part("body_skin", [(0.06, -0.08, 1.76), (0.0, -0.09, 1.70),
                                   (0.0, -0.09, 1.60)])
        forehead_and_nostrils([nostril, skin], ANCHORS)
        self.assertEqual(nostril.ao, [0.38, 0.38, 0.38])
        width = max(v[0] for v in nostril.mesh.vertices) \
            - min(v[0] for v in nostril.mesh.vertices)
        self.assertLess(width, 0.008)
        self.assertLess(skin.mesh.vertices[0][2], 1.76)


if __name__ == "__main__":
    unittest.main()
