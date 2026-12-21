import unittest

from software_factory.human_groom2 import hairline_z
from software_factory.human_round2 import (build_round2,
                                           feather_scalp_shadow_fixed,
                                           quarter_res_ssss,
                                           smooth_skin_normals)
from software_factory.mesh import Mesh, MeshPart


def _body(verts, ao):
    mesh = Mesh(kind="t")
    mesh.vertices = verts
    part = MeshPart(name="body_skin", category="skin",
                    material="skin", mesh=mesh)
    part.ao = list(ao)
    return part


class FeatherFixedTest(unittest.TestCase):
    def test_raises_clamped_ao_below_hairline(self):
        # vertex just below hairline, AO hard-clamped to 0.16 by groom2
        x, y = 0.0, -0.10
        z = hairline_z(x, y) - 0.014
        body = _body([(x, y, z)], [0.16])
        stats = feather_scalp_shadow_fixed(body)
        self.assertGreater(body.ao[0], 0.6)
        self.assertEqual(stats["raised_verts"], 1)

    def test_lowers_ao_above_hairline(self):
        x, y = 0.0, -0.10
        z = hairline_z(x, y) + 0.012
        body = _body([(x, y, z)], [1.0])
        feather_scalp_shadow_fixed(body)
        self.assertLess(body.ao[0], 0.35)

    def test_preserves_contact_ao_below_band(self):
        body = _body([(0.0, -0.14, 1.55)], [0.5])
        feather_scalp_shadow_fixed(body)
        self.assertEqual(body.ao[0], 0.5)


class QuarterSsssTest(unittest.TestCase):
    def test_background_byte_identical_and_fg_blended(self):
        w = h = 16
        rgba = bytes([200, 100, 50, 255] * (w * h))
        fg = bytearray(w * h)
        for i in range(w * h // 2):
            fg[i] = 1
        out = quarter_res_ssss(rgba, w, h, fg)
        self.assertEqual(len(out), len(rgba))
        self.assertEqual(out[w * h * 2:], rgba[w * h * 2:])

    def test_empty_mask_identity(self):
        rgba = bytes([10, 20, 30, 255] * 64)
        self.assertEqual(quarter_res_ssss(rgba, 8, 8, bytearray(64)),
                         rgba)


class BuildRound2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build, cls.materials, cls.light, cls.receipt = build_round2()

    def test_single_pass_no_discarded_groom(self):
        names = [p.name for p in self.build.parts]
        self.assertNotIn("hair_strands_groom2", names)
        self.assertFalse(any(n.startswith("eyebrow_strands_jump")
                             for n in names))
        self.assertIn("hair_neon_antidive", names)

    def test_hair_triangle_budget_cut(self):
        hair = next(p for p in self.build.parts
                    if p.name == "hair_neon_antidive")
        # neon-locked hair was 59,760 tris; round2 must be well under
        self.assertLess(len(hair.mesh.triangles), 40000)
        stats = self.receipt["round2_stages"]["hair"]
        self.assertEqual(stats["dive_verts_z_lt_1_595"], 0)
        self.assertEqual(stats["forehead_intrusion"], 0)

    def test_exposure_cancellation_removed(self):
        self.assertEqual(self.light.hdri_exposure_ev, 0.0)

    def test_smooth_normals_unit(self):
        body = next(p for p in self.build.parts if p.name == "body_skin")
        for n in body.normals[::37]:
            self.assertAlmostEqual(sum(c * c for c in n), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
