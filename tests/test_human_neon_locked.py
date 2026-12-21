import unittest

from software_factory.human_neon_locked import (
    anti_dive_twist_hair, brow_gate, brow_surface_y, build_neon_locked,
    correct_winding, diagnose, feather_scalp_shadow, front_winding_fraction,
    lash_gate, lid_lashes, neon_light_rig, seat_collar, surface_brows)
from software_factory.mesh import Mesh, MeshPart


class TestDiagAndWinding(unittest.TestCase):
    def test_correct_winding_flips_back_facing(self):
        mesh = Mesh(kind="t", vertices=[(0, 0, 0), (1, 0, 0), (0, 0, 1)],
                    triangles=[(0, 2, 1)])  # normal +y: back-facing
        part = MeshPart(name="t", category="x", material="x", mesh=mesh)
        before = front_winding_fraction(part)
        flips = correct_winding(part)
        after = front_winding_fraction(part)
        self.assertEqual({before, after}, {0.0, 1.0})
        self.assertEqual(flips, 1 if before == 0.0 else 0)


class TestP0Brows(unittest.TestCase):
    def test_surface_offset_and_winding_gate(self):
        parts = surface_brows(per_brow=200)
        gate = brow_gate(parts)
        self.assertTrue(gate["gate"], gate)
        self.assertLess(abs(brow_surface_y(0.0) + 0.1585), 1e-9)
        # no longer floating 14 mm in front of the ridge
        self.assertGreater(min(v[1] for p in parts
                               for v in p.mesh.vertices), -0.165)


class TestP1Lashes(unittest.TestCase):
    def test_roots_on_lid_tips_forward(self):
        parts = lid_lashes(per_eye=100)
        gate = lash_gate(parts, {"lid_shadow_verts": 10})
        self.assertTrue(gate["gate"], gate)
        self.assertLessEqual(gate["max_z"], 1.635)


class TestLockedBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build, cls.materials, cls.light, cls.receipt = \
            build_neon_locked(176)
        cls.stages = cls.receipt["neon_locked_stages"]

    def test_diag_measured_incumbent_faults(self):
        diag = self.stages["diag"]
        self.assertTrue(diag["gate"])
        self.assertGreater(diag["hair_dive_verts_z_lt_1_595"], 0)
        self.assertLess(diag["brow_front_y"], -0.165)

    def test_p0_p1_p2_gates_pass(self):
        self.assertTrue(self.stages["p0_brows"]["gate"],
                        self.stages["p0_brows"])
        self.assertTrue(self.stages["p1_lashes"]["gate"],
                        self.stages["p1_lashes"])
        self.assertTrue(self.stages["p2_hair_geom"]["gate"],
                        self.stages["p2_hair_geom"])
        self.assertTrue(self.stages["p0_p2_gates_pass"])

    def test_p2_anti_dive_and_twist(self):
        hair = self.stages["p2_hair_geom"]
        self.assertEqual(hair["dive_verts_z_lt_1_595"], 0)
        self.assertEqual(hair["forehead_intrusion"], 0)
        self.assertGreater(hair["anti_dive_clamps"], 0)
        self.assertGreaterEqual(hair["twist_axis_buckets"], 8)
        self.assertLess(hair["triangles"], 75000)

    def test_p3_p5_applied_only_after_gates(self):
        self.assertIn("p3_hair_look", self.stages)
        self.assertGreater(self.stages["p3_hair_look"]["feathered_verts"], 0)
        self.assertGreaterEqual(
            self.stages["p4_collar"]["collar_parts_seated"], 1)
        self.assertEqual(self.light, neon_light_rig())
        self.assertLess(self.light.key_intensity, 3.38)
        self.assertGreater(self.light.shadow_softness, 0.65)

    def test_old_parts_replaced(self):
        names = [p.name for p in self.build.parts]
        self.assertIn("hair_neon_antidive", names)
        self.assertNotIn("hair_strands_groom2", names)
        self.assertFalse(any(n.startswith("jump_lashes") for n in names))
        self.assertFalse(any(n.startswith("eyebrow_strands_jump")
                             for n in names))

    def test_ao_lengths(self):
        for part in self.build.parts:
            if part.ao:
                self.assertEqual(len(part.ao), len(part.mesh.vertices),
                                 part.name)


if __name__ == "__main__":
    unittest.main()
