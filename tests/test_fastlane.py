import tempfile
import unittest
from pathlib import Path

from software_factory.fastlane import (
    benchmark_commands,
    demo_fastlane,
    plan_fastlane,
    rattle_source_text,
    scan_repo,
)
from software_factory.gates import check_rattle_contracts


class FastlaneTests(unittest.TestCase):
    def test_scan_finds_nested_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slow.py").write_text(
                "def dedupe(names):\n    out = []\n    for n in names:\n"
                "        for m in out:\n            if m == n:\n                break\n"
                "        else:\n            out.append(n)\n    return out\n",
                encoding="utf-8",
            )
            hotspots = scan_repo(root)
            self.assertTrue(hotspots)
            self.assertTrue(any("nested-loop" in f for h in hotspots for f in h.findings))

    def test_benchmark_win_requires_identical_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slow.py").write_text("print(sum(range(2000000)))\n", encoding="utf-8")
            (root / "fast.py").write_text("print(1999999000000)\n", encoding="utf-8")
            verdict = benchmark_commands("python3 slow.py", "python3 fast.py", cwd=root, runs=5)
            self.assertEqual(verdict.verdict, "win")
            self.assertTrue(verdict.output_same)
            self.assertGreater(verdict.speedup, 1.10)

    def test_benchmark_rejects_different_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verdict = benchmark_commands("printf a", "printf b", cwd=root, runs=3)
            self.assertEqual(verdict.verdict, "rejected")
            self.assertFalse(verdict.output_same)

    def test_plan_scaffolds_rattle_contract_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("for i in range(10):\n    for j in range(10):\n        pass\n", encoding="utf-8")
            plan = plan_fastlane(root)
            self.assertTrue((root / "contracts" / "fast-anything.md").is_file())
            self.assertTrue((root / "rattle-fastlane" / "src" / "lib.rt").is_file())
            self.assertEqual(plan["work_order"]["contract"], "contracts/fast-anything.md")
            gate = check_rattle_contracts(root)
            self.assertTrue(gate.passed, gate.output_tail)

    def test_rattle_source_has_no_proof_escapes(self):
        source = rattle_source_text()
        self.assertIn("ensures", source)
        for bad in ("unproved", "axioms", "TODO"):
            self.assertNotIn(bad, source)

    def test_demo_is_a_win(self):
        result = demo_fastlane()
        self.assertEqual(result["verdict"]["verdict"], "win")
        self.assertTrue(result["verdict"]["output_same"])


if __name__ == "__main__":
    unittest.main()
