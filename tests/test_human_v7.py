"""Geometry v7: surface-form helpers (light, no full build)."""
import unittest

from software_factory.human_v7 import (
    _ss, _thin_strands, garment_fix, nose_width_factor, sculpt_brows,
)
from software_factory.mesh import Mesh, MeshPart


def _strand_part(name, strands=4, verts_per=16):
    verts = [(0.001 * i, -0.09, 1.65) for i in range(strands * verts_per)]
    tris = [(i, i + 1, i + 2) for i in range(0, len(verts) - 2, 3)]
    return MeshPart(name=name, category="hair", material="hair",
                    mesh=Mesh(vertices=verts, triangles=tris),
                    uvs=[(0.0, 0.0)] * len(verts),
                    ao=[1.0] * len(verts))


class TestSmoothstep(unittest.TestCase):
    def test_reversed_edges_fall(self):
        self.assertEqual(_ss(1.0, 0.0, 1.0), 0.0)
        self.assertEqual(_ss(1.0, 0.0, 0.0), 1.0)
        self.assertAlmostEqual(_ss(1.0, 0.0, 0.5), 0.5)

    def test_normal_edges_rise(self):
        self.assertEqual(_ss(0.0, 1.0, 0.0), 0.0)
        self.assertEqual(_ss(0.0, 1.0, 1.0), 1.0)


class TestNoseProfile(unittest.TestCase):
    def test_bridge_narrower_than_tip(self):
        self.assertLess(nose_width_factor(1.638),
                        nose_width_factor(1.590))
        self.assertGreater(nose_width_factor(1.590), 1.1)


class TestStrandThinning(unittest.TestCase):
    def test_drops_whole_strands(self):
        part = _strand_part("eyebrow_strands_l", strands=4)
        dropped = _thin_strands(part, keep_every=2)
        self.assertEqual(dropped, 2)
        self.assertEqual(len(part.mesh.vertices), 32)
        self.assertEqual(len(part.uvs), 32)
        for tri in part.mesh.triangles:
            self.assertTrue(all(0 <= i < 32 for i in tri))

    def test_brows_thinned_and_rematerialised(self):
        part = _strand_part("eyebrow_strands_l", strands=4)
        report = sculpt_brows([part])
        self.assertEqual(report["strands_dropped"], 1)
        self.assertEqual(part.material, "brow_hair")


class TestGarmentFix(unittest.TestCase):
    def test_collar_flattened(self):
        collar = MeshPart(
            name="garment_collar", category="garment",
            material="garment_top",
            mesh=Mesh(vertices=[(0.10, -0.09, 1.504),
                                (-0.10, 0.10, 1.455)],
                      triangles=[]))
        garment_fix([collar])
        xs = [abs(v[0]) for v in collar.mesh.vertices]
        zs = [v[2] for v in collar.mesh.vertices]
        self.assertLess(max(xs), 0.090)
        self.assertLess(max(zs), 1.500)


if __name__ == "__main__":
    unittest.main()
