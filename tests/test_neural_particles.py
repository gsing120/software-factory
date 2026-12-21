import json
import unittest

from software_factory.neural_particles import (
    ACTIVE_CAP, CHILD_DIM, HEAD_CHILD_CAP, HEAD_PARENT_CAP, LATENT_DIM,
    NeuralParticleEngine, build_parents, contain_child, count_violations,
    sample_detail, teacher_detail,
)


class TestNeuralParticles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = NeuralParticleEngine()
        cls.initial = cls.engine.train(train_count=1800, heldout_count=360,
                                       epochs=55)

    def test_anchor_moe_shape_and_caps(self):
        parents = build_parents()
        self.assertLessEqual(len(parents), HEAD_PARENT_CAP)
        self.assertEqual(len(self.engine.experts), 6)
        self.assertGreater(self.engine.param_count_per_expert, 2500)
        self.assertLess(self.engine.param_count_per_expert, 3600)
        self.assertEqual(LATENT_DIM, 12)
        self.assertEqual(CHILD_DIM, 10)
        self.assertLessEqual(ACTIVE_CAP, 256)
        self.assertLessEqual(HEAD_CHILD_CAP, 400)

    def test_latent_12_and_deterministic(self):
        parent = build_parents()[0]
        a = parent.latent((0.2, 1.0, 1.0), (0, 0, 0, 0))
        b = parent.latent((0.8, 1.2, 1.0), (0.5, 0.5, 0, 0))
        self.assertEqual(len(a), 12)
        self.assertNotEqual(a, b)
        self.assertEqual(a, parent.latent((0.2, 1.0, 1.0), (0, 0, 0, 0)))

    def test_containment_includes_child_radii(self):
        parent = [p for p in build_parents() if p.name == "eye_1"][0]
        raw = [50.0, 50.0, -50.0, 40.0, 40.0, 40.0, 0.0, 0.5, 0.0, 1.0]
        contained = contain_child(parent, (0.7, 0.3), raw)
        violations = count_violations(parent, (0.7, 0.3), [contained])
        self.assertEqual(sum(violations.values()), 0, contained)
        self.assertGreaterEqual(contained[2], -0.5)  # no globe penetration

    def test_teacher_region_structure(self):
        parents = {p.name: p for p in build_parents()}
        nostril = teacher_detail(parents["nose"], (0.45, -0.75, 0),
                                 (0.25, 1.0), (0, 0, 0, 0))
        self.assertLess(nostril[0], -0.4)
        self.assertLess(nostril[6], 0.4)

    def test_mlp_beats_parent_only_and_ridge_heldout(self):
        self.assertLess(self.initial["mlp_rmse"],
                        self.initial["parent_only_rmse"])
        self.assertLess(self.initial["mlp_rmse"],
                        self.initial["ridge_rmse"], self.initial)
        self.assertEqual(
            sum(self.initial["violations_after_containment"].values()), 0)

    def test_active_cap_constant_across_levels(self):
        for level in (0, 1, 2, 3):
            alloc = self.engine.allocate_children(level)
            self.assertEqual(sum(alloc.values()), ACTIVE_CAP)
            result = self.engine.evaluate_detail_pass(level)
            self.assertEqual(result["evaluated"], ACTIVE_CAP)

    def test_level_concentrates_on_important_parents(self):
        low = self.engine.allocate_children(0)
        high = self.engine.allocate_children(3)
        self.assertGreater(high["eye_1"], low["eye_1"])
        self.assertGreater(high["lips"], low["lips"])

    def test_self_improve_strict_gate(self):
        before = self.engine.heldout_rmse(self.engine._heldout)
        rounds = self.engine.self_improve(rounds=3, pool=900,
                                          add_per_round=240, epochs=14)
        after = self.engine.heldout_rmse(self.engine._heldout)
        self.assertEqual(len(rounds), 3)
        self.assertLessEqual(after, before + 1e-9)
        for receipt in rounds:
            self.assertEqual(receipt["accepted"],
                             not receipt["rolled_back"])
            self.assertFalse(receipt["gate"]["trained_on_student_renders"])
            if receipt["accepted"]:
                self.assertLessEqual(
                    receipt["heldout_after"],
                    0.97 * receipt["heldout_before"])
                self.assertLessEqual(
                    receipt["heldout_after"],
                    0.90 * self.engine.ridge_rmse)

    def test_children_and_cage_adapter(self):
        parent = [p for p in self.engine.parents if p.name == "lips"][0]
        children = self.engine.children_at(parent, (0.0, 0.5))
        self.assertEqual(len(children), 8)
        self.assertTrue(all(len(c) == 10 for c in children))
        detail = self.engine.detail_at(parent, (0.0, 0.72, 0.0))
        self.assertIn("displacement_mm", detail)
        verts = [(0.0, -0.076, 0.077), (0.031, 0.011, 0.080)]
        moved = self.engine.apply_to_cage(
            verts, [(0, 0, 1), (0, 0, 1)], ["lips", "eye"])
        self.assertEqual(len(moved), 2)

    def test_serialization_round_trip(self):
        data = json.loads(json.dumps(self.engine.to_dict()))
        clone = NeuralParticleEngine.from_dict(data)
        parent = self.engine.parents[0]
        a = self.engine.detail_at(parent, (0.2, -0.3, 0.0))
        b = clone.detail_at(parent, (0.2, -0.3, 0.0))
        self.assertAlmostEqual(a["displacement_mm"],
                               b["displacement_mm"], places=9)

    def test_determinism(self):
        parents = build_parents()
        a = sample_detail(parents, 20, seed=7)
        b = sample_detail(parents, 20, seed=7)
        self.assertEqual([s.x for s in a], [s.x for s in b])
        self.assertEqual([s.y for s in a], [s.y for s in b])


if __name__ == "__main__":
    unittest.main()
