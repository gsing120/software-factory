import unittest
from software_factory.human_v3 import (particles_v3, project_cage, bake_atlas,
    cavity_tests, groom_strands, groom_coherence, hierarchical_neural_particles)
from software_factory.neural_skin_adapter import bench_neural_skin_mm

class HumanV3Tests(unittest.TestCase):
    def test_62_particles_cage_under_10k(self):
        p=particles_v3(); self.assertEqual(len(p),62)
        cage=project_cage(p,lon=48,lat=24)
        self.assertLess(len(cage.triangles),10000)
        self.assertLess(cage.residual_mm,5.0)
    def test_cavities_open_solids_inside(self):
        r=cavity_tests(particles_v3())
        self.assertTrue(r["cavities_open"]); self.assertTrue(r["solids_inside"])
    def test_atlas_manifest_provenance(self):
        a=bake_atlas(w=128,h=64)
        self.assertEqual(set(a["sha256"]),{"albedo","normal","roughness","ao","thickness"})
        self.assertEqual(a["provenance"]["licence"],"original")
    def test_groom_coherence_gate(self):
        self.assertGreaterEqual(groom_coherence(groom_strands(800)),0.78)
    def test_hierarchical_fixed_budget_gated(self):
        r=hierarchical_neural_particles(particles_v3(),total_budget=1024)
        self.assertTrue(r["budget_fixed"]); self.assertLessEqual(r["child_budget"],1024)
        self.assertEqual(r["accepted"],r["heldout_candidate_rmse"]<r["heldout_incumbent_rmse"])
    def test_bench_units_sane(self):
        r=bench_neural_skin_mm(train_count=16,heldout_count=4,epochs=30)
        self.assertEqual(r["units"],"mm")
        self.assertLess(r["coarse_only"]["vertex_rmse_mm"],50.0)
if __name__=="__main__": unittest.main()
