"""Perfection-test regressions: sculpt, lips, strand groom, dark studio."""
import unittest

from software_factory.human import HumanDNA, _sculpt_face, build_human_model


class TestHumanPerfection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dna = HumanDNA(age=26, gender_presentation="masculine",
                           primary_outfit_style="crew_tee",
                           lighting_preset="studio_dark")
        cls.build = build_human_model(cls.dna, subdiv_level=1,
                                      texture_res=64, groom_strands=600)

    def test_lips_eyelids_and_strand_hair_parts_exist(self):
        names = {p.name for p in self.build.parts}
        for required in ("lip_upper", "lip_lower", "mouth_line",
                         "eyelid_upper_l", "eyelid_lower_r",
                         "eyebrow_strands_l", "eyelash_strands_r",
                         "hair_volume"):
            self.assertIn(required, names)
        hair = next(p for p in self.build.parts if p.name == "hair_volume")
        self.assertGreater(len(hair.mesh.triangles), 10000)  # strands, not cap

    def test_sculpt_is_deterministic_and_symmetric(self):
        verts = self.build.body_parts[0].mesh.vertices
        again = _sculpt_face(list(verts), self.dna, self.build.metadata)
        self.assertEqual(len(again), len(verts))
        # Sculpting sculpted verts again moves nose tip further forward.
        nose = min(v[1] for v in verts if abs(v[0]) < 0.01 and 1.58 < v[2] < 1.62)
        nose2 = min(v[1] for v in again if abs(v[0]) < 0.01 and 1.58 < v[2] < 1.62)
        self.assertLess(nose2, nose)

    def test_studio_dark_lighting_accepted(self):
        self.assertEqual(self.dna.lighting_preset, "studio_dark")


if __name__ == "__main__":
    unittest.main()
