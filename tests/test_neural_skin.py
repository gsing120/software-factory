"""Tests for the neural skin / organ deformation engine.

Honesty rules under test: held-out expressions are disjoint, the
mlp_beats_ridge boolean is measured (not asserted true), generated skin
maps are labelled generated with no photoreal claim, and organ seals
actually close.
"""

import json
import math
import unittest

from software_factory.neural_skin import (
    ExpressionDrivers,
    NeuralSkinEngine,
    SkinCorrectorEnsemble,
    SkinCorrectorMLP,
    SkinCorrectorRidge,
    bench_neural_skin,
    build_face_patch,
    collect_skin_samples,
    deform_face_vertices,
    ear_micro_motion,
    eyelid_blink_positions,
    generate_skin_maps,
    lip_seal_positions,
    nostril_flare_positions,
    select_corrector,
    simulate_tissue,
)
from software_factory.neural_skin import _sample_expressions


class TissueSimTests(unittest.TestCase):
    def setUp(self):
        self.patch = build_face_patch(13, 17)

    def test_neutral_is_rest(self):
        result = simulate_tissue(self.patch, ExpressionDrivers(), quality="fine")
        for disp in result.displacements:
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in disp)), 0.0, places=9)
        self.assertAlmostEqual(result.area_ratio_mean, 1.0, places=6)

    def test_determinism(self):
        drivers = ExpressionDrivers(smile=0.8, jaw_open=0.4, blink=0.6)
        a = simulate_tissue(self.patch, drivers, quality="fine")
        b = simulate_tissue(self.patch, drivers, quality="fine")
        self.assertEqual(a.positions, b.positions)

    def test_expression_moves_regions_differently(self):
        result = simulate_tissue(
            self.patch, ExpressionDrivers(smile=0.9, jaw_open=0.6),
            quality="fine")
        def mean_disp(region):
            vals = [result.displacements[i] for i, r in enumerate(result.regions)
                    if r == region]
            return tuple(sum(v[a] for v in vals) / len(vals) for a in range(3))
        # Jaw drops, lips move more than ears (stiff cartilage).
        self.assertLess(mean_disp("jaw")[2], -0.002)
        ear = math.sqrt(sum(c * c for c in mean_disp("ear")))
        lip = math.sqrt(sum(c * c for c in mean_disp("lips")))
        self.assertLess(ear, lip)

    def test_volume_and_strain_limits(self):
        result = simulate_tissue(
            self.patch,
            ExpressionDrivers(smile=1.0, jaw_open=1.0, cheek_puff=1.0,
                              brow_raise=1.0),
            quality="fine")
        self.assertGreater(result.volume_proxy, 0.85)
        self.assertLess(result.volume_proxy, 1.20)
        self.assertLess(result.mean_abs_strain, 0.25)
        # Sliding limit honoured (10 mm fine cap).
        self.assertLessEqual(result.max_sliding_m, 0.010 + 1e-9)

    def test_facs_mapping(self):
        drivers = ExpressionDrivers.from_facs(
            {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0, "jawOpen": 0.5,
             "mouthSmileLeft": 0.8, "mouthSmileRight": 0.8})
        self.assertAlmostEqual(drivers.blink, 1.0)
        self.assertAlmostEqual(drivers.jaw_open, 0.5)
        self.assertAlmostEqual(drivers.smile, 0.8)


class OrganMotionTests(unittest.TestCase):
    def test_blink_seals_and_follows_globe(self):
        center, radius = (0.03, -0.02, 0.04), 0.012
        open_eye = eyelid_blink_positions(center, radius, 0.0)
        closed = eyelid_blink_positions(center, radius, 1.0)
        self.assertGreater(open_eye["seal_gap_m"], 0.005)
        self.assertAlmostEqual(closed["seal_gap_m"], 0.0, places=9)
        for point in closed["upper_margin"] + closed["lower_margin"]:
            dist = math.dist(point, center)
            self.assertGreaterEqual(dist, radius - 1e-9)
            self.assertLess(dist, radius + 0.004)

    def test_lip_seal_and_opening(self):
        sealed = lip_seal_positions((0.0, -0.03, -0.025),
                                    jaw_open=0.0, lip_press=1.0)
        open_mouth = lip_seal_positions((0.0, -0.03, -0.025), jaw_open=0.9)
        pursed = lip_seal_positions((0.0, -0.03, -0.025), lip_purse=1.0)
        self.assertLess(sealed["seal_gap_m"], 0.0005)
        self.assertGreater(open_mouth["seal_gap_m"], 0.01)
        self.assertLess(pursed["mouth_width_m"], sealed["mouth_width_m"])
        # Pursed lips protrude forward (-Y) past sealed lips.
        self.assertLess(min(p[1] for p in pursed["upper_lip"]),
                        min(p[1] for p in sealed["upper_lip"]))

    def test_ear_is_rigid(self):
        verts = [(0.08, 0.0, 0.02), (0.085, 0.005, 0.05), (0.078, -0.004, -0.01)]
        moved = ear_micro_motion(verts, (0.08, 0.0, 0.02),
                                 jaw_open=1.0, smile=1.0)
        for i in range(len(verts)):
            for j in range(len(verts)):
                self.assertAlmostEqual(math.dist(verts[i], verts[j]),
                                       math.dist(moved[i], moved[j]), places=12)
        # Micro-motion only: sub-millimetre to ~1 mm.
        self.assertLess(max(math.dist(a, b) for a, b in zip(verts, moved)), 0.002)

    def test_nostril_flare_widens(self):
        rest = nostril_flare_positions((0.018, -0.04, 0.0), (-0.018, -0.04, 0.0))
        flared = nostril_flare_positions((0.018, -0.04, 0.0),
                                         (-0.018, -0.04, 0.0), flare=1.0)
        self.assertGreater(flared["nostril_width_m"], rest["nostril_width_m"])
        self.assertGreater(flared["nostril_area_scale"], 1.2)


class CorrectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch = build_face_patch(13, 17)
        cls.samples = collect_skin_samples(
            _sample_expressions(40, 12345), cls.patch, cls.patch)

    def test_mlp_learns_and_serializes(self):
        mlp = SkinCorrectorMLP.fit(self.samples, hidden=16, epochs=120, seed=7)
        self.assertLess(mlp.final_loss, mlp.initial_loss)
        self.assertGreater(mlp.parameter_count, 0)
        restored = SkinCorrectorMLP.from_dict(
            json.loads(json.dumps(mlp.to_dict())))
        feats = self.samples[0].features
        for a, b in zip(mlp.predict(feats), restored.predict(feats)):
            self.assertAlmostEqual(a, b, places=12)

    def test_ridge_and_ensemble_serialize(self):
        ridge = SkinCorrectorRidge.fit(self.samples)
        restored = SkinCorrectorRidge.from_dict(
            json.loads(json.dumps(ridge.to_dict())))
        self.assertEqual(ridge.predict(self.samples[0].features),
                         restored.predict(self.samples[0].features))
        ens = SkinCorrectorEnsemble.fit(self.samples, members=2, hidden=12,
                                        epochs=60, seed=7)
        restored_ens = SkinCorrectorEnsemble.from_dict(
            json.loads(json.dumps(ens.to_dict())))
        for a, b in zip(ens.predict(self.samples[0].features),
                        restored_ens.predict(self.samples[0].features)):
            self.assertAlmostEqual(a, b, places=12)

    def test_select_corrector_is_honest(self):
        validation = collect_skin_samples(
            _sample_expressions(10, 777), self.patch, self.patch)
        chosen, receipt = select_corrector(
            self.samples, validation, members=2, hidden=12, epochs=60, seed=7)
        self.assertIn(receipt["chosen"],
                      ("neural_skin_mlp_ensemble", "neural_skin_ridge"))
        self.assertEqual(chosen.kind, receipt["chosen"])
        self.assertIsInstance(receipt["mlp_beats_ridge"], bool)

    def test_engine_adapter_and_round_trip(self):
        ridge = SkinCorrectorRidge.fit(self.samples)
        engine = NeuralSkinEngine(ridge, self.patch)
        result = engine.simulate({"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8,
                                  "jawOpen": 0.3})
        self.assertTrue(result["corrected"])
        self.assertEqual(len(result["positions"]), len(self.patch.rest))
        self.assertEqual(len(result["regions"]), len(self.patch.rest))
        restored = NeuralSkinEngine.from_dict(
            json.loads(json.dumps(engine.to_dict())))
        again = restored.simulate({"mouthSmileLeft": 0.8,
                                   "mouthSmileRight": 0.8, "jawOpen": 0.3})
        self.assertEqual(result["positions"], again["positions"])

    def test_deform_external_vertices(self):
        verts = [(0.0, -0.04, -0.025), (0.03, -0.03, 0.04),
                 (0.08, 0.0, 0.02), (0.018, -0.05, 0.0)]
        tags = ["lips", "eyelid", "ear", "nose"]
        out = deform_face_vertices(
            verts, tags, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0,
                          "noseSneerLeft": 1.0, "noseSneerRight": 1.0})
        self.assertEqual(out["region_tags"], tuple(tags))
        # Eyelid vertex travels down on blink; nostril vertex flares out.
        self.assertLess(out["vertices"][1][2], verts[1][2])
        self.assertGreater(out["vertices"][3][0], verts[3][0])


class BenchTests(unittest.TestCase):
    def test_bench_receipt_structure_and_speed(self):
        receipt = bench_neural_skin(train_count=48, heldout_count=12,
                                    epochs=140, hidden=20, members=2)
        self.assertTrue(receipt["heldout_disjoint"])
        self.assertIsInstance(receipt["mlp_beats_ridge"], bool)
        for key in ("coarse_only", "coarse_plus_ridge",
                    "coarse_plus_mlp_ensemble", "basis_oracle_floor"):
            self.assertTrue(math.isfinite(receipt[key]["vertex_rmse_mm"]))
            self.assertGreater(receipt[key]["vertex_rmse_mm"], 0.0)
        # Corrected field must not be worse than coarse by a wide margin,
        # and the fast path must actually be faster than the teacher.
        self.assertLess(receipt["coarse_plus_mlp_ensemble"]["vertex_rmse_mm"],
                        receipt["coarse_only"]["vertex_rmse_mm"] * 1.05)
        self.assertGreater(receipt["speedup_vs_fine"], 1.5)


class SkinMapTests(unittest.TestCase):
    def test_generated_maps_deterministic_and_labelled(self):
        a = generate_skin_maps(seed=42, tier="preview")
        b = generate_skin_maps(seed=42, tier="preview")
        c = generate_skin_maps(seed=43, tier="preview")
        self.assertTrue(a["generated"])
        self.assertFalse(a["external_assets"])
        self.assertFalse(a["photoreal_claim"])
        self.assertEqual(a["albedo"], b["albedo"])
        self.assertNotEqual(a["albedo"], c["albedo"])
        res = a["resolution"]
        self.assertEqual(len(a["albedo"]), res)
        self.assertEqual(len(a["roughness"][0]), res)
        self.assertEqual(len(a["height"]), res)
        self.assertEqual(len(a["sss_tint"][0]), res)
        for row in a["roughness"]:
            for value in row:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_skin_map_tiers_and_melanin(self):
        light = generate_skin_maps(seed=1, tier="preview", melanin=0.05)
        dark = generate_skin_maps(seed=1, tier="preview", melanin=0.9)
        def mean_albedo(maps):
            vals = [px[0] for row in maps["albedo"] for px in row]
            return sum(vals) / len(vals)
        self.assertGreater(mean_albedo(light), mean_albedo(dark))
        with self.assertRaises(ValueError):
            generate_skin_maps(tier="nope")


if __name__ == "__main__":
    unittest.main()
