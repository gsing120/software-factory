import unittest

from software_factory.human_groom2 import hairline_z, styled_hair
from software_factory.human_jump import build_jump


class Groom2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build, _, _, _ = build_jump(176)
        cls.body = next(p for p in build.parts if p.name == "body_skin")
        cls.hair, cls.stats = styled_hair(cls.body)

    def test_hairline_temples_higher_than_centre(self):
        self.assertGreater(hairline_z(0.08, -0.16),
                           hairline_z(0.0, -0.16))
        self.assertLess(hairline_z(0.0, -0.16), 1.69)

    def test_strands_and_flyaway_rate(self):
        self.assertEqual(self.stats["strands"],
                         self.stats["guides"] * 12)
        self.assertLess(self.stats["flyaways"] / self.stats["strands"],
                        0.06)

    def test_timing_triangle_budget(self):
        # jump hair was 136,944 tris; groom2 must be well under
        self.assertLess(len(self.hair.mesh.triangles), 90000)

    def test_side_tips_inside_silhouette(self):
        xs = [abs(v[0]) for v in self.hair.mesh.vertices]
        self.assertLess(max(xs), 0.115)

    def test_ao_matches_vertices(self):
        self.assertEqual(len(self.hair.ao), len(self.hair.mesh.vertices))


if __name__ == "__main__":
    unittest.main()
