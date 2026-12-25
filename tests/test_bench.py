import unittest
from pathlib import Path

from software_factory.bench import bench_markdown, run_bench


class BenchTests(unittest.TestCase):
    def test_bench_all_tasks_pass_on_this_repo(self):
        report = run_bench(Path(__file__).resolve().parent.parent)
        self.assertEqual(report["passed"], report["tasks"], report["results"])
        self.assertLess(report["recall_median_ms"], 10.0)
        self.assertEqual(report["token_cost"], 0)
        self.assertIn("FactoryBench", bench_markdown(report))


class BenchMarkdownTests(unittest.TestCase):
    def test_accuracy_line_says_the_cases_are_ours(self):
        report = {"passed": 1, "tasks": 1, "pass_rate": 1.0, "recall_median_ms": 1.0,
                  "recall_corpus_chunks": 1, "fastlane_speedup": 2.0, "results": [], "honest_limits": "-",
                  "accuracy_proof": {"hostile_cases": 20,
                                     "rattle": {"tp": 20, "catch_rate": 1.0, "false_positive_rate": 0.0},
                                     "naive_baseline": {"tp": 0}}}
        self.assertIn("0% FPR on our own 20 cases", bench_markdown(report))


if __name__ == "__main__":
    unittest.main()
