import unittest

from software_factory.neural_calibration import (
    DOMAINS,
    FEATURE_NAMES,
    CalibrationEngine,
    ClaimPoint,
    bench_neural_calibration,
    brier_score,
    calibrate_master_rows,
    calibrate_registry,
    claim_features,
    current_claim_registry,
    expected_calibration_error,
    generate_synthetic_claims,
    split_archetypes,
)


class TestSchemaAndProcess(unittest.TestCase):
    def test_registry_covers_all_six_domains(self):
        registry = current_claim_registry()
        self.assertEqual({c.domain for c in registry}, set(DOMAINS))
        self.assertGreaterEqual(len(registry), 30)
        for point in registry:
            self.assertEqual(len(claim_features(point)), len(FEATURE_NAMES))

    def test_invalid_claim_rejected(self):
        with self.assertRaises(ValueError):
            ClaimPoint(id="x", product="p", domain="nope", claim="c",
                       value=1.0, claimed_confidence=0.5)
        with self.assertRaises(ValueError):
            ClaimPoint(id="x", product="p", domain="bench_speedup",
                       claim="c", value=1.0, claimed_confidence=1.5)

    def test_split_by_archetype_disjoint_and_stratified(self):
        train, val, test = split_archetypes()
        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)
        self.assertEqual((len(train), len(val), len(test)), (12, 6, 6))
        for part in (train, val, test):
            self.assertEqual(
                {a.rsplit("-", 1)[0] for a in part}, set(DOMAINS))

    def test_metrics_sane(self):
        self.assertAlmostEqual(brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(
            expected_calibration_error([0.9] * 10, [1] * 9 + [0]), 0.0,
            places=6)
        rows = generate_synthetic_claims(per_archetype=5)
        self.assertEqual(len(rows), 24 * 5)
        for row in rows:
            self.assertTrue(0.0 < row["p_true"] < 1.0)
            self.assertIn(row["label"], (0, 1))


class TestHeldOutBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = bench_neural_calibration()

    def test_calibrated_beats_uncalibrated_held_out(self):
        test = self.result["test"]
        for metric in ("brier", "ece", "log_loss"):
            self.assertLess(test["calibrated"][metric],
                            test["uncalibrated"][metric], metric)
        self.assertIn("beats uncalibrated", self.result["verdict"])
        self.assertIn("No labelled real", self.result["generation"])

    def test_overclaim_flag_has_signal(self):
        flag = self.result["test"]["overclaim_flag"]
        self.assertGreater(flag["precision"], 0.35)
        self.assertGreater(flag["recall"], 0.35)
        self.assertGreater(flag["flagged"], 0)

    def test_per_domain_reported(self):
        per = self.result["test"]["per_domain_brier"]
        self.assertEqual(set(per), set(DOMAINS))


class TestRegistryCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = calibrate_registry()
        cls.by_id = {c["id"]: c for c in cls.registry["claims"]}

    def test_known_overclaims_flagged(self):
        for claim_id in ("factory-100x-everything", "ultra-real-human",
                         "hook-score-0996", "adley-76b-views",
                         "standalone-shells", "cache-28633x"):
            self.assertEqual(self.by_id[claim_id]["flag"], "overclaim",
                             claim_id)

    def test_honest_losses_not_flagged(self):
        for claim_id in ("raw-path-slower", "hqi-29-reject",
                         "neural-morph-loss", "browse-14x",
                         "neural-cloth-win", "full-suite-green"):
            self.assertNotEqual(self.by_id[claim_id]["flag"], "overclaim",
                                claim_id)

    def test_product_confidence_aggregated(self):
        products = self.registry["product_confidence"]
        self.assertIn("rattle-human", products)
        self.assertIn("software-factory", products)
        self.assertLess(
            products["marketing-bible"]["mean_calibrated_confidence"],
            products["rattle-cloth"]["mean_calibrated_confidence"])
        self.assertIn("not a verdict", self.registry["note"])

    def test_master_rows_calibrated(self):
        rows = [
            {"id": "A", "title": "built thing", "domain": "factory",
             "status": "built", "weighted_score": 30.0, "rank": 2,
             "proof": "tests green"},
            {"id": "B", "title": "proposed thing", "domain": "human",
             "status": "proposed", "weighted_score": 33.0, "rank": 1,
             "proof": ""},
        ]
        out = calibrate_master_rows(rows)
        self.assertEqual(len(out), 2)
        by_id = {r["id"]: r for r in out}
        self.assertGreater(by_id["A"]["calibrated_confidence"],
                           by_id["B"]["calibrated_confidence"])
        self.assertEqual(by_id["B"]["rank"], 1)

    def test_engine_deterministic(self):
        point = current_claim_registry()[0]
        a = CalibrationEngine().calibrate(point)
        b = CalibrationEngine().calibrate(point)
        self.assertEqual(a["calibrated_confidence"],
                         b["calibrated_confidence"])


if __name__ == "__main__":
    unittest.main()
