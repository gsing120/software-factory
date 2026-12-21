import unittest

from software_factory.factory_human_cycles import _criteria
from software_factory.human_cycles import CYCLES, _ssss_skin, _taper_tubes
from software_factory.loops import MakerAttempt
from software_factory.mesh import Mesh, MeshPart


class HumanCyclesTest(unittest.TestCase):
    def test_at_least_20_cycles(self):
        self.assertGreaterEqual(len([c for c in CYCLES if c >= 10]), 20)
        self.assertIn(92, CYCLES)
        self.assertIn(108, CYCLES)

    def test_cycles_129_to_144_contiguous_candidates(self):
        self.assertEqual([c for c in range(129, 145) if c in CYCLES],
                         list(range(129, 145)))
        self.assertIn("candidate", CYCLES[136])
        self.assertIn("candidate v144", CYCLES[144])
        self.assertIn("Marschner", CYCLES[129])
        self.assertIn("GarmentCode", CYCLES[134])

    def test_cycles_153_to_160_contiguous_candidates(self):
        self.assertEqual([c for c in range(153, 161) if c in CYCLES],
                         list(range(153, 161)))
        self.assertIn("candidate v160", CYCLES[160])
        self.assertIn("de-speckle", CYCLES[153])
        self.assertIn("almond lids", CYCLES[154])
        self.assertIn("collar", CYCLES[156])
        self.assertIn("cold-start prune", CYCLES[159])

    def test_taper_tubes_root_dark_tip_thin(self):
        verts = []
        for pi in range(3):
            verts += [(pi * 0.01 - 0.001, 0, 0), (pi * 0.01 + 0.001, 0, 0),
                      (pi * 0.01, -0.001, 0), (pi * 0.01, 0.001, 0)]
        part = MeshPart(name="hair_strands", category="hair",
                        material="hair",
                        mesh=Mesh(vertices=verts, triangles=[]))
        self.assertTrue(_taper_tubes(part))
        root_w = part.mesh.vertices[1][0] - part.mesh.vertices[0][0]
        tip_w = part.mesh.vertices[9][0] - part.mesh.vertices[8][0]
        self.assertGreater(root_w, tip_w)
        self.assertLess(part.ao[0], part.ao[-1])

    def test_ssss_skin_mask(self):
        rgba = bytes([200, 150, 120, 255] * 16)
        out = _ssss_skin(rgba, 4, 4, bytearray([1] * 16))
        self.assertEqual(len(out), len(rgba))

    def test_factory_criteria_reject_missing_receipt(self):
        attempt = MakerAttempt(iteration=1, summary="x",
                               artifacts={"receipt.json": "{}"})
        results = [c.verifier(attempt)[0] for c in _criteria(92)]
        self.assertFalse(all(results))


if __name__ == "__main__":
    unittest.main()
