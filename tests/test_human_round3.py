import math
import unittest

from software_factory.human_round3 import (
    build_round3, collar_torus, comb_back_hair, feathered_brows,
    lip_torus_and_cavity, quarter_res_ssss_dark_aware, rotate_gaze,
    zoned_skin)
from software_factory.mesh import Mesh, MeshPart


class HairRound3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build, cls.materials, cls.light, cls.receipt = build_round3()
        cls.stages = cls.receipt["round3_stages"]

    def test_narrow_strand_cut(self):
        hair = self.stages["hair"]
        self.assertEqual(hair["strands"], 3600)  # 600 guides x (1+5)
        self.assertLessEqual(hair["width_m"], 0.0022)
        self.assertEqual(hair["knots"], 4)
        self.assertLess(hair["triangles"], 25000)    # round2: 37,184
        self.assertTrue(hair["gate"])

    def test_scalp_shell_present(self):
        names = [p.name for p in self.build.parts]
        self.assertIn("hair_scalp_shell_round3", names)
        self.assertGreater(self.stages["scalp_shell_triangles"], 50)

    def test_feathered_brows(self):
        brows = [p for p in self.build.parts
                 if p.name.startswith("eyebrow_strand_feather_round3")]
        self.assertEqual(len(brows), 2)
        # 180/side, 6 tris each: far under round-2 8,400 brow tris
        self.assertEqual(sum(len(p.mesh.triangles) for p in brows),
                         180 * 6 * 2)
        self.assertTrue(self.stages["brows"]["gate"])

    def test_gaze_is_rotation_not_translation(self):
        gaze = self.stages["gaze"]
        self.assertEqual(gaze["yaw_deg"], -4.2)
        self.assertTrue(gaze["translation_hack_removed"])
        # iris centres actually moved by the rotation
        self.assertNotEqual(gaze["centre_shift_x_m"]["eye_iris_l"], 0.0)

    def test_eye_materials(self):
        self.assertAlmostEqual(self.materials["eye_iris"].roughness,
                               0.065)
        self.assertLessEqual(self.materials["eye_cornea"].roughness, 0.08)
        self.assertEqual(self.materials["eye_sclera"].color_hex,
                         "#D8CBB8")

    def test_slab_collar_removed_torus_present(self):
        names = [p.name for p in self.build.parts]
        self.assertNotIn("garment_collar", names)
        self.assertNotIn("garment_collar_edge", names)
        self.assertNotIn("garment_collar_seam", names)
        self.assertIn("garment_collar_torus_round3", names)
        self.assertAlmostEqual(self.stages["collar"]["minor"], 0.008)

    def test_mouth_parts_present(self):
        names = [p.name for p in self.build.parts]
        self.assertIn("lip_upper_round3", names)
        self.assertIn("lip_lower_round3", names)
        self.assertIn("oral_cavity_round3", names)

    def test_zoned_skin_roughness(self):
        self.assertAlmostEqual(self.materials["skin_nose"].roughness, 0.29)
        self.assertAlmostEqual(self.materials["skin_cheek"].roughness, 0.50)
        self.assertAlmostEqual(self.materials["skin_forehead"].roughness,
                               0.40)
        self.assertAlmostEqual(self.materials["skin"].subsurface_weight,
                               0.40)
        zones = self.stages["skin_zones"]
        self.assertGreater(zones["nose"], 0)
        self.assertGreater(zones["cheek"], 0)
        self.assertGreater(zones["forehead"], 0)
        # no triangles lost in the split
        total = sum(zones.values())
        self.assertEqual(total, 10452)

    def test_cloth_weave(self):
        self.assertEqual(self.materials["garment_top"].fabric_pattern,
                         "knit")
        self.assertIn("cloth_weave_tex", self.build.textures)

    def test_all_finite(self):
        for part in self.build.parts:
            for v in part.mesh.vertices:
                self.assertTrue(all(math.isfinite(c) for c in v),
                                part.name)


class GeometryUnitTest(unittest.TestCase):
    def test_collar_torus_bounds(self):
        collar = collar_torus()
        vs = collar.mesh.vertices
        self.assertAlmostEqual(max(v[0] for v in vs), 0.055 + 0.008,
                               places=3)
        self.assertLess(min(v[2] for v in vs), 1.452)   # sunk front
        self.assertGreater(max(v[2] for v in vs), 1.468)
        self.assertEqual(len(collar.uvs), len(vs))
        self.assertEqual(len(collar.ao), len(vs))

    def test_lip_torus_seated_on_measured_surface(self):
        cavity, upper, lower = lip_torus_and_cavity()
        front = min(min(v[1] for v in upper.mesh.vertices),
                    min(v[1] for v in lower.mesh.vertices))
        self.assertLess(front, -0.1628)         # proud of lip surface
        self.assertGreater(front, -0.165)       # but not clown-proud
        self.assertLess(min(v[1] for v in cavity.mesh.vertices), -0.163)

    def test_brow_width_narrow(self):
        for part in feathered_brows(per_brow=10):
            self.assertEqual(len(part.mesh.triangles), 60)

    def test_rotate_gaze_moves_iris_centre(self):
        mesh = Mesh(kind="t")
        mesh.vertices = [(0.0295, -0.141, 1.6225)]
        part = MeshPart(name="eye_iris_l", category="eye",
                        material="eye_iris", mesh=mesh)

        class B:
            parts = [part]
        out = rotate_gaze(B(), yaw_deg=-4.2)
        self.assertLess(out["centre_shift_x_m"]["eye_iris_l"], -0.0005)

    def test_zoned_skin_no_triangle_loss(self):
        mesh = Mesh(kind="t")
        mesh.vertices = [(0.0, -0.16, 1.60), (0.01, -0.16, 1.60),
                         (0.0, -0.16, 1.61), (0.2, 0.0, 1.30),
                         (0.21, 0.0, 1.30), (0.2, 0.0, 1.31)]
        mesh.triangles = [(0, 1, 2), (3, 4, 5)]
        body = MeshPart(name="body_skin", category="body",
                        material="skin", mesh=mesh)
        body.ao = [1.0] * 6
        parts, stats = zoned_skin(body)
        self.assertEqual(sum(stats.values()), 2)
        self.assertEqual(stats["nose"], 1)


class DarkAwareSsssTest(unittest.TestCase):
    def test_dark_and_background_byte_identical(self):
        w = h = 16
        px = []
        for i in range(w * h):
            px += [8, 6, 5, 255] if i % 2 else [205, 150, 115, 255]
        rgba = bytes(px)
        fg = bytearray([1] * (w * h))
        out = quarter_res_ssss_dark_aware(rgba, w, h, fg)
        for i in range(1, w * h, 2):            # dark pixels untouched
            self.assertEqual(out[i * 4:(i + 1) * 4],
                             rgba[i * 4:(i + 1) * 4])
        self.assertEqual(len(out), len(rgba))

    def test_empty_mask_identity(self):
        rgba = bytes([10, 20, 30, 255] * 64)
        self.assertEqual(
            quarter_res_ssss_dark_aware(rgba, 8, 8, bytearray(64)), rgba)

    def test_dark_pixels_do_not_bleed_into_skin(self):
        # half near-black hair, half skin: skin side must stay warm,
        # i.e. grid average excludes the dark half
        w, h = 32, 8
        px = []
        for y in range(h):
            for x in range(w):
                px += [5, 5, 5, 255] if x < 16 else [210, 160, 120, 255]
        rgba = bytes(px)
        out = quarter_res_ssss_dark_aware(rgba, w, h,
                                          bytearray([1] * (w * h)))
        skin_px = out[(4 * w + 20) * 4:(4 * w + 20) * 4 + 3]
        self.assertGreater(skin_px[0], 195)


if __name__ == "__main__":
    unittest.main()
