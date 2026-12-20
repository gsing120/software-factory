import tempfile
import unittest
from pathlib import Path

from software_factory.ecosystem import dogfood_report


class DogfoodTests(unittest.TestCase):
    def test_report_shape_without_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = dogfood_report(Path(tmp))
            self.assertIn("checks", report)
            self.assertIn("ecosystem_tools_available", report)

    def test_dogfood_on_this_repo(self):
        report = dogfood_report(Path(__file__).resolve().parent.parent)
        tools = [c["tool"] for c in report["checks"]]
        self.assertTrue(any("rattle-kit" in t for t in tools))


if __name__ == "__main__":
    unittest.main()
