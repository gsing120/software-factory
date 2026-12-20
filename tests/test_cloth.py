from __future__ import annotations

import unittest
from pathlib import Path

from software_factory.cloth import (
    CORRECTOR_KIND,
    CorrectionSample,
    RidgeCorrector,
    bench_neural_corrector,
    ClothConfig,
    EnsembleCorrector,
    LearnedCorrector,
    PatternPiece,
    PlaneCollider,
    Seam,
    SphereCollider,
    bench_cloth,
    build_cloth_receipt,
    build_garment,
    cloth_is_win,
    collect_correction_samples,
    completeness_inventory,
    demo_cloth,
    drape_metrics,
    extract_features,
    make_grid_cloth,
    make_replay_spec,
    make_soft_body_box,
    make_soft_body_sphere,
    make_two_panel_garment,
    run_replay,
    verify_cloth_receipt,
    verify_replay,
)
from software_factory.gates import check_rattle_contracts

REPO = Path(__file__).resolve().parents[1]


class GridClothTests(unittest.TestCase):
    def test_pinned_top_hangs_and_stays_pinned(self) -> None:
        cloth = make_grid_cloth(8, 8, spacing=0.1, origin=(0.0, 1.0, 0.0), pin="top")
        pinned_before = [p.pos for p in cloth.particles if p.pinned]
        report = cloth.simulate(30)
        self.assertEqual([p.pos for p in cloth.particles if p.pinned], pinned_before)
        self.assertLess(cloth.centroid()[1], 1.0)
        self.assertLess(report["metrics"]["max_abs_strain"], 0.25)
        self.assertGreater(report["metrics"]["sag"], 0.5)
        kinds = {c.kind for c in cloth.constraints}
        self.assertEqual(kinds, {"structural", "shear", "bend"})

    def test_wind_pushes_cloth_sideways(self) -> None:
        calm = make_grid_cloth(8, 8, spacing=0.1, pin="top", config=ClothConfig(substeps=6))
        windy = make_grid_cloth(
            8, 8, spacing=0.1, pin="top",
            config=ClothConfig(wind=(0.0, 0.0, 4.0), wind_gust=1.0, substeps=6),  # normal to sheet
        )
        calm.simulate(40)
        windy.simulate(40)
        self.assertGreater(windy.centroid()[2], calm.centroid()[2] + 0.05)

    def test_sphere_and_plane_collision_no_penetration(self) -> None:
        cloth = make_grid_cloth(
            10, 10, spacing=0.09, origin=(-0.4, 1.0, -0.4), orientation="xz", pin="none",
            colliders=[SphereCollider(center=(0.0, 0.4, 0.0), radius=0.38, friction=0.6),
                       PlaneCollider(offset=0.0)],
            config=ClothConfig(substeps=8),
        )
        cloth.simulate(50)
        self.assertAlmostEqual(cloth.penetration_depth(), 0.0, places=9)
        self.assertGreater(cloth.contact_count, 0)
        metrics = drape_metrics(cloth)
        self.assertGreater(metrics["wrinkle_angle_rad"], 0.0)

    def test_invalid_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_grid_cloth(1, 8)
        with self.assertRaises(ValueError):
            make_grid_cloth(8, 8, spacing=0.0)
        with self.assertRaises(ValueError):
            make_grid_cloth(8, 8, pin="middle")
        with self.assertRaises(ValueError):
            SphereCollider(center=(0, 0, 0), radius=-1.0)
        with self.assertRaises(ValueError):
            ClothConfig(substeps=0)
        cloth = make_grid_cloth(4, 4)
        with self.assertRaises(ValueError):
            cloth.step(0.0)


class SoftBodyTests(unittest.TestCase):
    def test_box_volume_preserved_on_drop(self) -> None:
        box = make_soft_body_box(
            0.55, segments=3, center=(0.0, 0.48, 0.0),
            colliders=[PlaneCollider(offset=0.0, friction=0.4)],
            config=ClothConfig(substeps=8),
        )
        self.assertAlmostEqual(box.rest_volume or 0.0, 0.55**3, places=6)
        box.simulate(60)
        self.assertLess(box.volume_error(), 0.02)
        self.assertAlmostEqual(box.centroid()[0], 0.0, places=2)
        self.assertAlmostEqual(box.centroid()[1], 0.275, places=2)
        self.assertAlmostEqual(box.penetration_depth(), 0.0, places=9)

    def test_sphere_volume_preserved_on_drop(self) -> None:
        ball = make_soft_body_sphere(
            0.35, center=(0.0, 0.6, 0.0),
            colliders=[PlaneCollider(offset=0.0, friction=0.4)],
            config=ClothConfig(substeps=8),
        )
        ball.simulate(60)
        self.assertLess(ball.volume_error(), 0.02)
        self.assertGreater(ball.centroid()[1], 0.2)


class GarmentTests(unittest.TestCase):
    def test_two_panel_garment_seams_hold(self) -> None:
        garment = make_two_panel_garment(
            colliders=[SphereCollider(center=(0.0, 1.0, 0.0), radius=0.24),
                       PlaneCollider(offset=0.0)],
            config=ClothConfig(wind=(0.0, 0.0, 1.5), substeps=6),
        )
        report = garment.simulate(40)
        self.assertEqual(report["metrics"]["seam_constraints"], 22)
        seam_strain = [
            abs(
                sum((garment.particles[c.a].pos[i] - garment.particles[c.b].pos[i]) ** 2
                    for i in range(3)) ** 0.5 - c.rest
            ) / c.rest
            for c in garment.constraints if c.kind == "seam"
        ]
        self.assertLess(max(seam_strain), 0.25)
        self.assertEqual(report["metrics"]["volume_error"], 0.0)  # open surface, no volume claim

    def test_mismatched_resolution_seam_and_bad_seam(self) -> None:
        front = PatternPiece("front", 0.6, 0.8, nx=7, ny=9, origin=(0.0, 1.4, 0.15))
        back = PatternPiece("back", 0.6, 0.8, nx=5, ny=6, origin=(0.0, 1.4, -0.15))
        garment = build_garment([front, back], [Seam("front", "left", "back", "left")])
        self.assertGreater(sum(1 for c in garment.constraints if c.kind == "seam"), 0)
        with self.assertRaises(ValueError):
            build_garment([front, back], [Seam("front", "left", "sleeve", "left")])
        with self.assertRaises(ValueError):
            build_garment([front, front])


class CorrectorTests(unittest.TestCase):
    def test_mlp_corrector_is_real_neural_net_trained_from_scratch(self) -> None:
        samples = collect_correction_samples(
            winds=(-3.0, -1.0, 0.0, 1.0, 3.0), wind_xs=(0.0,), steps=30)
        corrector = LearnedCorrector.fit(samples)
        description = corrector.describe()
        self.assertEqual(description["kind"], CORRECTOR_KIND)
        self.assertTrue(description["is_neural_network"])
        self.assertTrue(description["trained_from_scratch"])
        self.assertFalse(description["pretrained_weights"])
        self.assertFalse(description["external_training_data"])
        self.assertEqual(description["architecture"], [24, 16, 3])
        self.assertGreater(description["parameter_count"], 400)
        self.assertLess(description["final_loss"], description["initial_loss"])
        self.assertEqual(description["sample_count"], len(samples))
        cloth = make_grid_cloth(6, 6, pin="top")
        delta = corrector.apply(cloth, max_shift=0.01)
        self.assertLessEqual(sum(d * d for d in delta) ** 0.5, 0.01 + 1e-12)
        self.assertEqual(len(extract_features(cloth)), 24)
        # Serialization round-trip preserves predictions exactly.
        clone = LearnedCorrector.from_dict(corrector.to_dict())
        self.assertEqual(clone.predict(samples[0].features),
                         corrector.predict(samples[0].features))
        # Deterministic: same seed + samples -> identical weights.
        again = LearnedCorrector.fit(samples)
        self.assertEqual(again.weights, corrector.weights)

    def test_mlp_backprop_gradient_matches_finite_difference(self) -> None:
        samples = [
            CorrectionSample(features=(float(i), float(i * i) / 10.0, 1.0),
                             target_delta=(0.001 * i, -0.002 * i, 0.0005 * i))
            for i in range(-3, 4)
        ]
        net = LearnedCorrector.fit(samples, hidden_layers=(5,), epochs=3)
        xs = [net._standardize(s.features) for s in samples]
        ys = [tuple((s.target_delta[a] - net.target_mean[a]) / net.target_std[a]
                    for a in range(3)) for s in samples]
        grad_w, _ = net._gradients(xs, ys, 0.08)
        eps = 1e-6
        original = net.weights[0][2][1]
        net.weights[0][2][1] = original + eps
        plus = net._loss(xs, ys, 0.08)
        net.weights[0][2][1] = original - eps
        minus = net._loss(xs, ys, 0.08)
        net.weights[0][2][1] = original
        self.assertAlmostEqual(grad_w[0][2][1], (plus - minus) / (2 * eps), places=5)

    def test_ridge_baseline_still_available_and_labelled(self) -> None:
        samples = collect_correction_samples(
            winds=(-2.0, 0.0, 2.0), wind_xs=(0.0,), steps=20)
        ridge = RidgeCorrector.fit(samples)
        self.assertFalse(ridge.describe()["is_neural_network"])
        self.assertEqual(len(ridge.predict(samples[0].features)), 3)

    def test_neural_bench_heldout_helps_vs_coarse_xpbd_only(self) -> None:
        result = bench_neural_corrector(
            train_winds=(-4.0, -2.0, 0.0, 2.0, 4.0), wind_xs=(-1.5, 1.5),
            heldout_winds=(-3.0, 1.0), heldout_wind_xs=(0.0,),
            steps=30, epochs=250, repeats=1)
        rmse = result["heldout_centroid_rmse_m"]
        self.assertTrue(result["mlp_helps"], result)
        self.assertLess(rmse["coarse_plus_mlp"], rmse["coarse_xpbd_only"])
        self.assertGreater(result["mlp_error_reduction_vs_coarse_only"], 0.3)
        self.assertGreater(result["speedup_vs_fine"], 1.5)
        self.assertLess(result["final_loss"], result["initial_loss"])
        ok, errors = verify_cloth_receipt(result["receipt"])
        self.assertTrue(ok, errors)

    def test_ensemble_corrector_bagged_mlp_roundtrip(self) -> None:
        samples = collect_correction_samples(
            winds=(-3.0, -1.0, 0.0, 1.0, 3.0), wind_xs=(0.0,), steps=30)
        ens = EnsembleCorrector.fit(samples, members=3, epochs=60)
        desc = ens.describe()
        self.assertTrue(desc["is_neural_network"])
        self.assertEqual(desc["ensemble_members"], 3)
        self.assertEqual(desc["parameter_count"],
                         sum(m.parameter_count for m in ens.members))
        clone = EnsembleCorrector.from_dict(ens.to_dict())
        self.assertEqual(clone.predict(samples[0].features),
                         ens.predict(samples[0].features))
        # Deterministic given seed.
        again = EnsembleCorrector.fit(samples, members=3, epochs=60)
        self.assertEqual(again.predict(samples[0].features),
                         ens.predict(samples[0].features))
        with self.assertRaises(ValueError):
            EnsembleCorrector.fit(samples, members=0)
        with self.assertRaises(ValueError):
            EnsembleCorrector().predict((1.0,) * 24)

    def test_corrector_rejects_empty_and_unfitted(self) -> None:
        with self.assertRaises(ValueError):
            LearnedCorrector.fit([])
        with self.assertRaises(ValueError):
            LearnedCorrector().predict((1.0,) * 24)
        with self.assertRaises(ValueError):
            LearnedCorrector.fit(
                [CorrectionSample((1.0, 2.0), (0.0, 0.0, 0.0))], hidden_layers=())


class ReplayReceiptBenchTests(unittest.TestCase):
    def test_deterministic_replay_identical_hash(self) -> None:
        spec = make_replay_spec(steps=25)
        first = run_replay(spec)
        check = verify_replay(spec, first["positions_sha256"])
        self.assertTrue(check["identical"])
        other = run_replay(make_replay_spec(steps=25, wind=(0.0, 0.0, 3.0)))
        self.assertNotEqual(other["positions_sha256"], first["positions_sha256"])

    def test_receipt_verify_and_tamper_rejected(self) -> None:
        receipt = build_cloth_receipt({"positions_sha256": "abc", "steps": 3}, key="k")
        ok, errors = verify_cloth_receipt(receipt, key="k")
        self.assertTrue(ok, errors)
        tampered = dict(receipt, steps=4)
        ok, _ = verify_cloth_receipt(tampered, key="k")
        self.assertFalse(ok)

    def test_bench_sparse_vs_naive_identical_and_energy(self) -> None:
        result = bench_cloth(nx=14, ny=14, steps=6, repeats=2)
        self.assertTrue(result["identical_ish"], result)
        self.assertLessEqual(result["max_position_diff"], 1e-9)
        self.assertTrue(result["energy_check_pass"], result)
        self.assertGreater(result["speedup"], 1.0)
        ok, errors = verify_cloth_receipt(result["receipt"])
        self.assertTrue(ok, errors)

    def test_verdict_core_and_inventory_honesty(self) -> None:
        self.assertTrue(cloth_is_win(
            max_strain_bps=100, strain_budget_bps=2500, max_penetration_milli=0,
            volume_error_bps=10, volume_budget_bps=1500, replay_identical=True,
            receipt_verified=True, tamper_detected=True,
        ))
        self.assertFalse(cloth_is_win(
            max_strain_bps=9999, strain_budget_bps=2500, max_penetration_milli=0,
            volume_error_bps=10, volume_budget_bps=1500, replay_identical=True,
            receipt_verified=True, tamper_detected=True,
        ))
        inventory = completeness_inventory()
        self.assertTrue(inventory["is_neural_network"])
        self.assertTrue(any("pretrained" in item for item in inventory["missing_by_design"]))
        self.assertTrue(any("self_collision" in item for item in inventory["missing_by_design"]))

    def test_demo_wins(self) -> None:
        demo = demo_cloth()
        self.assertEqual(demo["verdict"], "win")
        self.assertTrue(demo["replay"]["identical"])
        self.assertTrue(demo["corrector"]["is_neural_network"])
        self.assertLess(demo["soft_body"]["metrics"]["volume_error"], 0.15)

    def test_contract_and_rattle_scaffold_present(self) -> None:
        contract = (REPO / "contracts" / "rattle-cloth.md").read_text(encoding="utf-8")
        for section in ("## Requires", "## Ensures", "## Failure modes", "## Assumptions"):
            self.assertIn(section, contract)
        lib = (REPO / "rattle-cloth" / "src" / "lib.rt").read_text(encoding="utf-8")
        self.assertIn("pub fn cloth_is_win", lib)
        self.assertIn("ensures", lib)
        gate = check_rattle_contracts(REPO)
        self.assertNotIn("rattle-cloth", gate.output_tail)


if __name__ == "__main__":
    unittest.main()
