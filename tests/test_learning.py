import json
import tempfile
import unittest
from pathlib import Path

from software_factory.learning import (
    classify_failure,
    demo_learning,
    heal_report,
    promote_lessons,
    scaffold_heal,
)
from software_factory.ledger import FactoryLedger


class LearningTests(unittest.TestCase):
    def test_taxonomy_safe_vs_human(self):
        self.assertTrue(classify_failure("context token overflow")["auto_apply"])
        self.assertTrue(classify_failure("lint failed")["auto_apply"])
        for text in ("contract weakening in diff", "sealed holdout tamper", "auth rate limit 429"):
            verdict = classify_failure(text)
            self.assertFalse(verdict["auto_apply"], text)
            self.assertTrue(verdict["needs_human"], text)

    def test_promote_and_steering_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            for _ in range(3):
                ledger.record_lesson("gate test failed", ["src/a.py"], "Gate test failed; check rounding")
            ledger.record_lesson("contract clause removed", ["contracts/m.md"],
                                 "Contract clause removed; never weaken ensures")
            result = promote_lessons(repo, min_hits=2)
            self.assertEqual(result["lessons_total"], 2)
            self.assertEqual(result["promoted"], 1)
            self.assertEqual(len(result["steering_queue"]), 1)
            self.assertEqual(result["steering_queue"][0]["category"], "contract")
            lessons_md = (repo / ".factory" / "LESSONS.md").read_text()
            self.assertIn("check rounding", lessons_md)
            queue = json.loads((repo / ".factory" / "steering-queue.json").read_text())
            self.assertEqual(queue[0]["category"], "contract")

    def test_heal_report_and_demo(self):
        result = demo_learning()
        self.assertEqual(result["lessons_total"], 3)
        self.assertEqual(result["promoted"], 1)
        self.assertEqual(result["auto_healable"], 2)
        self.assertEqual(result["needs_human"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            report = heal_report(Path(tmp))
            self.assertEqual(report["lessons_total"], 0)
            self.assertEqual(len(report["loops"]), 5)

    def test_scaffold_rattle_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_heal(Path(tmp))
            self.assertTrue(written)
            source = (Path(tmp) / "rattle-heal" / "src" / "lib.rt").read_text()
            self.assertIn("ensures", source)
            self.assertNotIn("unproved", source)
            self.assertNotIn("axioms", source)


if __name__ == "__main__":
    unittest.main()


class TruthPassTests(unittest.TestCase):
    def test_signature_normalization_dedupes_timings(self):
        from software_factory.learning import normalize_signature
        a = normalize_signature("test: Ran 3 tests in 0.012s FAILED line 42")
        b = normalize_signature("test: Ran 3 tests in 1.987s FAILED line 99")
        self.assertEqual(a, b)

    def test_recall_indexes_any_repo_language(self):
        from software_factory.recall import index_repo
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "src").mkdir()
            (repo / "src" / "pay.go").write_text(
                "package pay\n// Transfer conserves total balance, invalid amounts rejected.\n")
            hits = index_repo(repo).query("payment keeps everything balanced", top_k=1)["hits"]
            self.assertEqual(hits[0]["source"], "src/pay.go")

    def test_steering_item_dedupes(self):
        from software_factory.learning import add_steering_item
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            add_steering_item(repo, {"order_id": "WO-1", "category": "auth"})
            path = add_steering_item(repo, {"order_id": "WO-1", "category": "auth"})
            self.assertEqual(len(json.loads(path.read_text())), 1)
