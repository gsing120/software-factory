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


if __name__ == "__main__":
    unittest.main()
