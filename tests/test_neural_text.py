"""Tests for the neural expansion experiments (Recall/Decay/Taxonomy).

These tests assert measurement honesty, not neural victories: verdicts
must match the measured held-out delta whichever way it falls, splits
must be disjoint in the stated way, and training must be deterministic.
"""

from __future__ import annotations

import math
import random
import unittest

from software_factory.neural_text import (
    DECAY_FEATURE_NAMES,
    RECALL_FEATURE_NAMES,
    TAXONOMY_FEATURE_NAMES,
    MLP,
    _build_recall_corpus,
    _decay_dataset,
    _recall_features,
    _standardize,
    _taxonomy_record,
    bench_neural_text,
)


class TestMLP(unittest.TestCase):
    def _toy(self) -> tuple[list[list[float]], list[int]]:
        rng = random.Random(3)
        x, y = [], []
        for label, centre in ((0, (-1.5, -1.5)), (1, (1.5, 1.5))):
            for _ in range(60):
                x.append([rng.gauss(centre[0], 0.6), rng.gauss(centre[1], 0.6)])
                y.append(label)
        return x, y

    def test_learns_and_loss_decreases(self) -> None:
        x, y = self._toy()
        model = MLP([2, 8, 2], seed=1)
        info = model.fit(x, y, epochs=40, x_val=x, y_val=y, eval_every=5)
        self.assertLess(info["final_train_loss"], info["first_train_loss"])
        self.assertGreaterEqual(info["best_val_score"], 0.95)
        self.assertLessEqual(info["best_epoch"], 40)
        for row in model.predict_proba(x[:5]):
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertTrue(all(0.0 <= p <= 1.0 for p in row))

    def test_deterministic_given_seed(self) -> None:
        x, y = self._toy()
        a = MLP([2, 8, 2], seed=42)
        b = MLP([2, 8, 2], seed=42)
        a.fit(x, y, epochs=15)
        b.fit(x, y, epochs=15)
        self.assertEqual(a.predict_proba(x[:10]), b.predict_proba(x[:10]))
        c = MLP([2, 8, 2], seed=43)
        self.assertNotEqual(
            MLP([2, 8, 2], seed=42).predict_proba(x[:3]),
            c.predict_proba(x[:3]),
        )

    def test_shape_validation(self) -> None:
        with self.assertRaises(ValueError):
            MLP([3], seed=0)
        with self.assertRaises(ValueError):
            MLP([3, 4, 1], seed=0)  # softmax needs >= 2 outputs
        model = MLP([3, 4, 2], seed=0)
        with self.assertRaises(ValueError):
            model.fit([[1.0, 2.0]], [0], epochs=1)
        with self.assertRaises(ValueError):
            model.predict_proba([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            model.fit([], [], epochs=1)

    def test_standardize_uses_train_stats_only(self) -> None:
        train = [[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]]
        other = [[100.0, 10.0]]
        train_s, other_s = _standardize(train, other)
        self.assertAlmostEqual(sum(r[0] for r in train_s) / 3, 0.0, places=9)
        self.assertTrue(all(r[1] == 0.0 for r in train_s))  # constant column
        # Held-out row is transformed by train stats, not its own.
        self.assertGreater(other_s[0][0], 10.0)


class TestGeneratorsDeterministic(unittest.TestCase):
    def test_recall_corpus_and_baseline_feature(self) -> None:
        index_a, grades_a = _build_recall_corpus(7)
        _index_b, grades_b = _build_recall_corpus(7)
        self.assertEqual(grades_a, grades_b)
        self.assertEqual(len(index_a.chunks), len(grades_a))  # one chunk/doc
        # The reconstructed baseline_score feature must match the score
        # RecallIndex.query itself reports for the same hit.
        hits = index_a.query("mesh watertight manifold", top_k=5)["hits"]
        self.assertTrue(hits)
        doc_to_idx = {c["doc_id"]: i for i, c in enumerate(index_a.chunks)}
        for hit in hits:
            feats = _recall_features(
                index_a, "mesh watertight manifold", doc_to_idx[hit["doc_id"]]
            )
            self.assertEqual(len(feats), len(RECALL_FEATURE_NAMES))
            self.assertAlmostEqual(feats[0], hit["score"], places=3)

    def test_decay_dataset_deterministic(self) -> None:
        a = _decay_dataset(11, 50)
        b = _decay_dataset(11, 50)
        self.assertEqual(a, b)
        self.assertTrue(all(len(r["features"]) == len(DECAY_FEATURE_NAMES) for r in a))
        self.assertTrue(all(r["label_keep"] in (0, 1) for r in a))
        self.assertTrue(all(r["baseline_keep"] in (0, 1) for r in a))

    def test_taxonomy_record_deterministic(self) -> None:
        a = _taxonomy_record(random.Random(5), "noir", 0)
        b = _taxonomy_record(random.Random(5), "noir", 0)
        self.assertEqual(a.palette, b.palette)
        self.assertEqual(a.composition, b.composition)
        self.assertEqual(a.tags, ())  # no text leakage to either classifier
        self.assertEqual(a.techniques, ())


class TestBenches(unittest.TestCase):
    """One shared bench run; each lane must report honestly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = bench_neural_text()

    def _check_lane(self, lane: dict, primary: str) -> None:
        self.assertEqual(lane["primary_metric"], primary)
        for section in ("baseline", "neural", "val_baseline", "val_neural"):
            self.assertIn(primary, lane[section])
            for value in lane[section].values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        delta = lane["neural"][primary] - lane["baseline"][primary]
        self.assertAlmostEqual(lane["delta_primary"], delta, places=3)
        expected = (
            "neural_wins" if delta > 1e-9
            else "baseline_wins" if delta < -1e-9
            else "tie"
        )
        self.assertEqual(lane["verdict"], expected)
        self.assertTrue(lane["generation"])  # synthetic-data disclosure
        self.assertTrue(lane["split"])
        self.assertGreater(lane["model"]["params"], 0)
        self.assertLessEqual(
            lane["model"]["best_epoch"], lane["model"]["epochs_run"]
        )
        self.assertTrue(
            math.isfinite(lane["model"]["final_train_loss"])
        )

    def test_recall_lane(self) -> None:
        lane = self.result["lanes"]["recall"]
        self._check_lane(lane, "ndcg_at_10")
        self.assertIn("precision_at_10", lane["baseline"])
        self.assertIn("precision_at_10", lane["neural"])
        # Topic split: 9/3/4 topics x 3 queries, disjoint by construction.
        self.assertEqual(lane["n_train_queries"], 27)
        self.assertEqual(lane["n_val_queries"], 9)
        self.assertEqual(lane["n_test_queries"], 12)
        self.assertEqual(len(lane["feature_names"]), len(RECALL_FEATURE_NAMES))
        self.assertGreater(lane["test_candidate_recall_grade_ge_2"], 0.0)
        self.assertLessEqual(lane["test_candidate_recall_grade_ge_2"], 1.0)

    def test_decay_lane(self) -> None:
        lane = self.result["lanes"]["decay"]
        self._check_lane(lane, "f1_keep")
        self.assertIn("accuracy", lane["baseline"])
        self.assertIn("accuracy", lane["neural"])
        self.assertEqual(
            lane["n_train"] + lane["n_val"] + lane["n_test"], 1800
        )
        self.assertEqual(len(lane["feature_names"]), len(DECAY_FEATURE_NAMES))

    def test_taxonomy_lane(self) -> None:
        lane = self.result["lanes"]["taxonomy"]
        self._check_lane(lane, "accuracy")
        self.assertEqual(
            lane["n_train"] + lane["n_val"] + lane["n_test"],
            len(lane["classes"]) * 85,
        )
        self.assertAlmostEqual(
            lane["chance_accuracy"], 1.0 / len(lane["classes"]), places=3
        )
        self.assertEqual(len(lane["feature_names"]), len(TAXONOMY_FEATURE_NAMES))

    def test_summary_counts(self) -> None:
        lanes = self.result["lanes"]
        self.assertEqual(set(lanes), {"recall", "decay", "taxonomy"})
        self.assertEqual(
            self.result["neural_wins"]
            + self.result["baseline_wins"]
            + self.result["ties"],
            3,
        )


if __name__ == "__main__":
    unittest.main()
