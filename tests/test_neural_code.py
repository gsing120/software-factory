import ast
import unittest
from pathlib import Path

from software_factory.neural_code import (
    FASTLANE_FEATURES,
    MLP,
    SHIELD_FEATURES,
    Standardizer,
    bench_fastlane_hotspots,
    bench_shield_fp_filter,
    classification_metrics,
    extract_fastlane_features,
    extract_shield_features,
    generate_fastlane_dataset,
    generate_shield_dataset,
)
from software_factory.shield import scan_text


def _feat(names, values, name):
    return values[names.index(name)]


class MLPTests(unittest.TestCase):
    def test_gradient_check(self):
        # Analytic backprop gradients vs central finite differences.
        model = MLP(3, hidden_dim=4, seed=7, weight_decay=1e-4)
        X = [[0.5, -1.0, 2.0], [1.5, 0.0, -0.5], [-2.0, 1.0, 0.25]]
        y = [1, 0, 1]
        _, grads = model.loss_and_grads(X, y)
        eps = 1e-6

        def numeric(get, set_):
            orig = get()
            set_(orig + eps)
            plus = model.loss(X, y)
            set_(orig - eps)
            minus = model.loss(X, y)
            set_(orig)
            return (plus - minus) / (2 * eps)

        checks = [
            (grads["W1"][0][1],
             numeric(lambda: model.W1[0][1], lambda v: model.W1[0].__setitem__(1, v))),
            (grads["W1"][3][2],
             numeric(lambda: model.W1[3][2], lambda v: model.W1[3].__setitem__(2, v))),
            (grads["b1"][2],
             numeric(lambda: model.b1[2], lambda v: model.b1.__setitem__(2, v))),
            (grads["W2"][1],
             numeric(lambda: model.W2[1], lambda v: model.W2.__setitem__(1, v))),
            (grads["b2"],
             numeric(lambda: model.b2, lambda v: setattr(model, "b2", v))),
        ]
        for analytic, approx in checks:
            self.assertAlmostEqual(analytic, approx, places=5)

    def test_learns_xor_and_is_deterministic(self):
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 16
        y = [0, 1, 1, 0] * 16
        scaler = Standardizer()
        Xs = scaler.fit_transform(X)
        a = MLP(2, hidden_dim=8, seed=3).fit(Xs, y, epochs=120)
        b = MLP(2, hidden_dim=8, seed=3).fit(Xs, y, epochs=120)
        self.assertEqual(a.predict_proba(Xs), b.predict_proba(Xs))
        self.assertEqual(a.predict(scaler.transform(X[:4])), [0, 1, 1, 0])
        self.assertLess(a.loss_history[-1], a.loss_history[0])

    def test_metrics(self):
        m = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)


class FeatureTests(unittest.TestCase):
    def test_fastlane_features_nested_io_loop(self):
        src = (
            "def f(data):\n"
            "    total = 0\n"
            "    for i in range(1000):\n"
            "        for j in range(len(data)):\n"
            "            total += fetch_row(j)\n"
            "    return total\n"
        )
        feats = extract_fastlane_features(src)
        self.assertEqual(len(feats), len(FASTLANE_FEATURES))
        self.assertEqual(_feat(FASTLANE_FEATURES, feats, "loop_count"), 2.0)
        self.assertEqual(_feat(FASTLANE_FEATURES, feats, "max_loop_depth"), 2.0)
        self.assertEqual(_feat(FASTLANE_FEATURES, feats, "io_in_loop"), 1.0)
        self.assertEqual(_feat(FASTLANE_FEATURES, feats, "len_loop_count"), 1.0)
        self.assertAlmostEqual(_feat(FASTLANE_FEATURES, feats, "log10_max_range"), 3.0)

    def test_shield_features_sanitized_vs_raw(self):
        raw = "def h(v):\n    return eval(v)\n"
        safe = "def h(v):\n    return eval(str(int(v)))\n"
        raw_feats = extract_shield_features(raw, scan_text(raw, filename="x.py")[0])
        safe_feats = extract_shield_features(safe, scan_text(safe, filename="x.py")[0])
        self.assertEqual(len(raw_feats), len(SHIELD_FEATURES))
        self.assertEqual(_feat(SHIELD_FEATURES, raw_feats, "rule_eval"), 1.0)
        self.assertEqual(_feat(SHIELD_FEATURES, raw_feats, "sanitizer_on_sink_arg"), 0.0)
        self.assertEqual(_feat(SHIELD_FEATURES, safe_feats, "sanitizer_on_sink_arg"), 1.0)
        self.assertEqual(_feat(SHIELD_FEATURES, safe_feats, "int_coercion"), 1.0)


class DatasetTests(unittest.TestCase):
    def test_fastlane_dataset_deterministic_and_mixed(self):
        X1, y1, _ = generate_fastlane_dataset(120, seed=42)
        X2, y2, _ = generate_fastlane_dataset(120, seed=42)
        self.assertEqual(X1, X2)
        self.assertEqual(y1, y2)
        self.assertTrue(0 < sum(y1) < len(y1))

    def test_shield_dataset_uses_real_findings_and_is_mixed(self):
        X, y, records = generate_shield_dataset(120, seed=42)
        self.assertEqual(len(X), 120)
        self.assertTrue(0 < sum(y) < len(y))
        for record in records:
            self.assertIn("rule_id", record["finding"])
            # The finding really comes from shield on this snippet.
            again = scan_text(record["snippet"], filename=record["filename"])
            self.assertTrue(again)
            self.assertEqual(again[0]["rule_id"], record["finding"]["rule_id"])


class BenchTests(unittest.TestCase):
    def _check_bench(self, result, task):
        self.assertEqual(result["task"], task)
        self.assertEqual(result["n_train"], 640)
        self.assertEqual(result["n_test"], 400)
        self.assertTrue(0 < result["test_positives"] < result["n_test"])
        for side in ("baseline", "neural"):
            m = result[side]
            for key in ("precision", "recall", "f1", "accuracy"):
                self.assertGreaterEqual(m[key], 0.0)
                self.assertLessEqual(m[key], 1.0)
            self.assertEqual(m["tp"] + m["fp"] + m["fn"] + m["tn"], result["n_test"])
            self.assertEqual(m["tp"] + m["fn"], result["test_positives"])
        self.assertAlmostEqual(
            result["delta_f1"], result["neural"]["f1"] - result["baseline"]["f1"]
        )
        # Verdict must honestly follow the measured delta, whichever way.
        if result["delta_f1"] > 1e-9:
            self.assertEqual(result["verdict"], "neural_beats_baseline")
        elif result["delta_f1"] < -1e-9:
            self.assertEqual(result["verdict"], "neural_does_not_beat_baseline")
        else:
            self.assertEqual(result["verdict"], "tie_with_baseline")
        self.assertLess(
            result["model"]["train_loss_last"], result["model"]["train_loss_first"]
        )

    def test_bench_fastlane_hotspots(self):
        result = bench_fastlane_hotspots()
        self._check_bench(result, "fastlane_hotspot_prediction")
        # Loop-count baseline really is the >=2-loops rule.
        self.assertIn("loop_count >= 2", result["baseline_rule"])

    def test_bench_shield_fp_filter(self):
        result = bench_shield_fp_filter()
        self._check_bench(result, "shield_false_positive_filter")
        # Shield-rule-alone baseline keeps every finding.
        self.assertEqual(result["baseline"]["recall"], 1.0)
        self.assertEqual(result["baseline"]["tn"], 0)
        self.assertEqual(result["baseline"]["fn"], 0)

    def test_bench_deterministic_small(self):
        kwargs = dict(seed=99, n_train=96, n_test=64, epochs=12)
        self.assertEqual(bench_fastlane_hotspots(**kwargs), bench_fastlane_hotspots(**kwargs))
        self.assertEqual(bench_shield_fp_filter(**kwargs), bench_shield_fp_filter(**kwargs))


class StdlibOnlyTests(unittest.TestCase):
    def test_module_imports_stdlib_only(self):
        path = Path(__file__).resolve().parent.parent / "software_factory" / "neural_code.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        allowed = {"__future__", "ast", "math", "random", "re", "operator", "typing",
                   "software_factory"}
        self.assertLessEqual(imported, allowed)


if __name__ == "__main__":
    unittest.main()
