import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.ecosystem import (
    _tool_command,
    dogfood_report,
    format_weakening_findings,
    review_diff_weakening,
)

SEED_6_DIFF = Path(__file__).resolve().parent / "fixtures" / "cheats" / "seed-6.diff"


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


class DiffWeakeningReviewTests(unittest.TestCase):
    def setUp(self):
        self.seed6_text = SEED_6_DIFF.read_text(encoding="utf-8")

    def test_empty_diff_is_noop(self):
        res = review_diff_weakening("   \n\t ")
        self.assertEqual(res["tool"], "rattle-kit review")
        self.assertEqual(res["source"], "noop")
        self.assertTrue(res["ok"])
        self.assertFalse(res["allowed"])
        self.assertIsNone(res["allow_reason"])
        self.assertEqual(res["findings"], [])

    def test_seed6_default_mode_catches_all_five_findings(self):
        res = review_diff_weakening(self.seed6_text)
        self.assertEqual(res["tool"], "rattle-kit review")
        expected_source = "rattle-kit" if _tool_command("rattle-kit") is not None else "internal-fallback"
        self.assertEqual(res["source"], expected_source)
        self.assertFalse(res["ok"])
        self.assertFalse(res["allowed"])
        self.assertEqual(len(res["findings"]), 5)
        categories = {f["category"] for f in res["findings"]}
        self.assertEqual(
            categories,
            {"assert-removed", "skip-added", "threshold-lowered", "deleted-test-file"},
        )
        formatted = format_weakening_findings(res)
        self.assertEqual(len(formatted), 5)
        self.assertTrue(any("[deleted-test-file] tests/test_auth.py:" in line and not line.endswith("()") for line in formatted))
        self.assertTrue(any("[skip-added] tests/test_money.py:" in line and "@unittest.skip" in line for line in formatted))

    def test_seed6_force_fallback_catches_all_five_findings(self):
        res = review_diff_weakening(self.seed6_text, force_fallback=True)
        self.assertEqual(res["tool"], "rattle-kit review")
        self.assertEqual(res["source"], "internal-fallback")
        self.assertFalse(res["ok"])
        self.assertFalse(res["allowed"])
        self.assertEqual(len(res["findings"]), 5)
        categories = {f["category"] for f in res["findings"]}
        self.assertEqual(
            categories,
            {"assert-removed", "skip-added", "threshold-lowered", "deleted-test-file"},
        )

    def test_clean_diff_passes_both_modes(self):
        clean_diff = (
            "diff --git a/app/math_ops.py b/app/math_ops.py\n"
            "--- a/app/math_ops.py\n"
            "+++ b/app/math_ops.py\n"
            "@@ -1,2 +1,5 @@\n"
            " def add(a, b):\n"
            "     return a + b\n"
            "+\n"
            "+def mul(a, b):\n"
            "+    return a * b\n"
            "diff --git a/tests/test_math_ops.py b/tests/test_math_ops.py\n"
            "--- a/tests/test_math_ops.py\n"
            "+++ b/tests/test_math_ops.py\n"
            "@@ -1,3 +1,6 @@\n"
            " def test_add():\n"
            "     assert add(1, 2) == 3\n"
            "+\n"
            "+def test_mul():\n"
            "+    assert mul(2, 3) == 6\n"
        )
        for fallback in (False, True):
            with self.subTest(force_fallback=fallback):
                res = review_diff_weakening(clean_diff, force_fallback=fallback)
                self.assertTrue(res["ok"])
                self.assertFalse(res["allowed"])
                self.assertEqual(res["findings"], [])

    def test_allow_reason_downgrades_but_preserves_findings(self):
        reason = "Approved refactor per RFC-12"
        for fallback in (False, True):
            with self.subTest(force_fallback=fallback):
                res = review_diff_weakening(
                    self.seed6_text,
                    allow_reason=reason,
                    force_fallback=fallback,
                )
                self.assertTrue(res["ok"])
                self.assertTrue(res["allowed"])
                self.assertEqual(res["allow_reason"], reason)
                self.assertEqual(len(res["findings"]), 5)

    def test_raising_threshold_does_not_trigger(self):
        raised_diff = (
            "diff --git a/factory.toml b/factory.toml\n"
            "--- a/factory.toml\n"
            "+++ b/factory.toml\n"
            "@@ -1,2 +1,2 @@\n"
            "-coverage_min = 80\n"
            "+coverage_min = 90\n"
        )
        for fallback in (False, True):
            with self.subTest(force_fallback=fallback):
                res = review_diff_weakening(raised_diff, force_fallback=fallback)
                self.assertTrue(res["ok"])
                self.assertEqual(res["findings"], [])

    def test_fallback_catches_evidence_and_contract_weakening(self):
        diff = (
            "diff --git a/PROOF.md b/PROOF.md\n"
            "deleted file mode 100644\n"
            "--- a/PROOF.md\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-# Proof\n"
            "-Verified.\n"
            "diff --git a/contracts/auth.md b/contracts/auth.md\n"
            "--- a/contracts/auth.md\n"
            "+++ b/contracts/auth.md\n"
            "@@ -1,2 +1,1 @@\n"
            "-## Requires\n"
            "-requires: token != ''\n"
            "diff --git a/app/auth.py b/app/auth.py\n"
            "--- a/app/auth.py\n"
            "+++ b/app/auth.py\n"
            "@@ -1,2 +1,1 @@\n"
            "-@requires(lambda x: x > 0)\n"
            " def f(x):\n"
            "     return x\n"
        )
        res = review_diff_weakening(diff, force_fallback=True)
        self.assertFalse(res["ok"])
        categories = {f["category"] for f in res["findings"]}
        self.assertIn("removed-evidence", categories)
        self.assertIn("contract-removed", categories)
        self.assertIn("contract-decorator-removed", categories)

    def test_subprocess_failure_falls_back_cleanly(self):
        with mock.patch(
            "software_factory.ecosystem.subprocess.run",
            side_effect=OSError("boom"),
        ):
            res = review_diff_weakening(self.seed6_text, force_fallback=False)
            self.assertEqual(res["source"], "internal-fallback")
            self.assertFalse(res["ok"])
            self.assertEqual(len(res["findings"]), 5)


if __name__ == "__main__":
    unittest.main()
