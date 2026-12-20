import tempfile
import unittest
from pathlib import Path

from software_factory.trace import demo_trace, scaffold_trace, trace_report


class TraceTests(unittest.TestCase):
    def test_demo_correlates_signals(self):
        report = demo_trace()
        self.assertEqual(report["verdict"], "win")
        self.assertEqual(report["logs"]["events"], 4)
        self.assertEqual(report["metrics"]["orders_done"], 1)
        self.assertEqual(report["traces"][0]["spans"][1]["outcome"], "passed")
        self.assertEqual(report["errors"][0]["category"], "test")
        self.assertEqual(report["replay"]["steering_waiting"], 1)
        self.assertTrue(report["matches"]["events"])

    def test_empty_factory_is_empty_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(trace_report(Path(tmp))["verdict"], "empty")

    def test_scaffold_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_trace(Path(tmp))
            self.assertTrue(all(p.is_file() for p in written))
            self.assertIn("ensures", written[1].read_text())


if __name__ == "__main__":
    unittest.main()
