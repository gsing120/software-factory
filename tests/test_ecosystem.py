import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.config import FactoryConfig, GateConfig
from software_factory.ecosystem import (
    _tool_command,
    dogfood_report,
    format_unslop_findings,
    format_weakening_findings,
    review_diff_weakening,
    run_unslop_scan,
)
from software_factory.gates import check_unslop_gate, run_all_gates
from software_factory.models import WorkOrder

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
        unslop_checks = [c for c in report["checks"] if c["tool"] == "rattle-unslop"]
        self.assertEqual(len(unslop_checks), 1)
        entry = unslop_checks[0]
        for key in ("tool", "available", "score", "verdict", "files_scanned", "findings_count"):
            self.assertIn(key, entry)
        expected_avail = _tool_command("rattle-unslop") is not None
        self.assertEqual(entry["available"], expected_avail)

    def test_dogfood_unslop_entry_when_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clean.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            with mock.patch("software_factory.ecosystem._tool_command", return_value=None):
                report = dogfood_report(root)
            unslop_checks = [c for c in report["checks"] if c["tool"] == "rattle-unslop"]
            self.assertEqual(len(unslop_checks), 1)
            entry = unslop_checks[0]
            self.assertFalse(entry["available"])
            self.assertEqual(entry["score"], 100)
            self.assertEqual(entry["verdict"], "clean")
            self.assertEqual(entry["files_scanned"], 1)
            self.assertEqual(entry["findings_count"], 0)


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


class UnslopScanAndGateTests(unittest.TestCase):
    def _write_sloppy_tree(self, root: Path) -> None:
        (root / "app.py").write_text(
            "def load(path):\n"
            "    # TODO: handle missing file\n"
            "    try:\n"
            "        return open(path).read()\n"
            "    except Exception:\n"
            "        pass\n"
            "\n"
            "def fallback():\n"
            "    try:\n"
            "        return 1\n"
            "    except:\n"
            "        return 0\n",
            encoding="utf-8",
        )
        (root / "widget.ts").write_text(
            "export function render(data: any) {\n"
            "  console.log(data);\n"
            "  return 'Get Started Today - Welcome to our All-in-one app 🚀';\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "README.md").write_text(
            "# Overview\n\n"
            "In today's fast-paced landscape, let us delve into a vibrant tapestry.\n"
            "Lorem ipsum dolor sit amet. In conclusion, we seamlessly leverage cutting-edge tech.\n",
            encoding="utf-8",
        )

    def test_sloppy_repo_fails_both_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_sloppy_tree(root)
            expected_default_source = (
                "rattle-unslop"
                if _tool_command("rattle-unslop") is not None
                else "internal-fallback"
            )
            for fallback, expected_source in (
                (False, expected_default_source),
                (True, "internal-fallback"),
            ):
                with self.subTest(force_fallback=fallback):
                    report = run_unslop_scan(root, min_score=80, force_fallback=fallback)
                    self.assertEqual(report["tool"], "rattle-unslop")
                    self.assertEqual(report["source"], expected_source)
                    self.assertFalse(report["ok"])
                    self.assertEqual(report["min_score"], 80)
                    self.assertLess(report["score"], 80)
                    self.assertIn(report["verdict"], ("sloppy", "slop"))
                    self.assertEqual(report["files_scanned"], 3)
                    self.assertEqual(report["findings_count"], len(report["findings"]))
                    self.assertGreaterEqual(report["findings_count"], 6)
                    for finding in report["findings"]:
                        for key in ("code", "category", "file", "line", "message", "fix"):
                            self.assertIn(key, finding)
                    formatted = format_unslop_findings(report, limit=3)
                    self.assertEqual(len(formatted), 3)

    def test_clean_repo_passes_with_score_100(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "math_ops.py").write_text(
                "def add(left: int, right: int) -> int:\n"
                "    return left + right\n",
                encoding="utf-8",
            )
            (root / "notes.md").write_text(
                "# Math Ops\n\nAdds two integers and returns the sum.\n",
                encoding="utf-8",
            )
            for fallback in (False, True):
                with self.subTest(force_fallback=fallback):
                    report = run_unslop_scan(root, min_score=80, force_fallback=fallback)
                    self.assertTrue(report["ok"])
                    self.assertEqual(report["score"], 100)
                    self.assertEqual(report["verdict"], "clean")
                    self.assertEqual(report["files_scanned"], 2)
                    self.assertEqual(report["findings_count"], 0)
                    self.assertEqual(report["findings"], [])

    def test_diff_scoped_scan_ignores_legacy_debt_and_catches_new_slop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Legacy repo has heavy slop across existing files.
            self._write_sloppy_tree(root)

            clean_diff = (
                "diff --git a/src/calc.py b/src/calc.py\n"
                "--- a/src/calc.py\n"
                "+++ b/src/calc.py\n"
                "@@ -1,1 +1,3 @@\n"
                " def sub(a: int, b: int) -> int:\n"
                "+    return a - b\n"
            )
            sloppy_diff = (
                "diff --git a/docs/pitch.md b/docs/pitch.md\n"
                "--- a/docs/pitch.md\n"
                "+++ b/docs/pitch.md\n"
                "@@ -0,0 +1,6 @@\n"
                "+In today's fast-paced world, let us delve into a tapestry.\n"
                "+It is important to note that we leverage seamless cutting-edge tools.\n"
                "+Welcome to our All-in-one platform! Get Started Today! 🚀\n"
                "+In conclusion, this game-changer will revolutionize everything.\n"
            )
            deleted_only_diff = (
                "diff --git a/old.py b/old.py\n"
                "deleted file mode 100644\n"
                "--- a/old.py\n"
                "+++ /dev/null\n"
                "@@ -1,2 +0,0 @@\n"
                "-# TODO: remove me\n"
                "-pass\n"
            )

            for fallback in (False, True):
                with self.subTest(force_fallback=fallback):
                    clean_res = run_unslop_scan(
                        root, diff_text=clean_diff, min_score=80, force_fallback=fallback
                    )
                    self.assertTrue(clean_res["ok"])
                    self.assertEqual(clean_res["score"], 100)
                    self.assertEqual(clean_res["verdict"], "clean")

                    sloppy_res = run_unslop_scan(
                        root, diff_text=sloppy_diff, min_score=80, force_fallback=fallback
                    )
                    self.assertFalse(sloppy_res["ok"])
                    self.assertLess(sloppy_res["score"], 80)
                    self.assertTrue(
                        all(f["file"].endswith("docs/pitch.md") for f in sloppy_res["findings"])
                    )

                    noop_res = run_unslop_scan(
                        root, diff_text=deleted_only_diff, min_score=80, force_fallback=fallback
                    )
                    self.assertEqual(noop_res["source"], "noop")
                    self.assertTrue(noop_res["ok"])
                    self.assertEqual(noop_res["score"], 100)
                    self.assertEqual(noop_res["verdict"], "clean")

    def test_unslop_subprocess_failure_falls_back_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_sloppy_tree(root)
            with mock.patch(
                "software_factory.ecosystem.subprocess.run",
                side_effect=OSError("unslop crashed"),
            ):
                report = run_unslop_scan(root, min_score=80, force_fallback=False)
            self.assertEqual(report["source"], "internal-fallback")
            self.assertFalse(report["ok"])
            self.assertIn("fallback_reason", report)

    def test_check_unslop_gate_and_run_all_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_sloppy_tree(root)

            gate_fail = check_unslop_gate(root, min_score=80, force_fallback=True)
            self.assertEqual(gate_fail.name, "unslop_guard")
            self.assertFalse(gate_fail.passed)
            self.assertEqual(gate_fail.exit_code, 1)
            self.assertIn("UNSLOP GUARD FAILED", gate_fail.output_tail)

            order = WorkOrder(id="WO-UNSLOP-1", title="Check unslop gate")
            cfg = GateConfig(unslop_guard=True, unslop_min_score=80, test_cmd="", extra_cmds=("echo should-not-run",))
            ok, results = run_all_gates(root, cfg, order)
            self.assertFalse(ok)
            names = [r.name for r in results]
            self.assertIn("unslop_guard", names)
            self.assertNotIn("extra_1", names)

            clean_diff = (
                "diff --git a/clean.py b/clean.py\n"
                "--- a/clean.py\n"
                "+++ b/clean.py\n"
                "@@ -0,0 +1,2 @@\n"
                "+def double(x: int) -> int:\n"
                "+    return x * 2\n"
            )
            ok_diff, results_diff = run_all_gates(root, cfg, order, diff_text=clean_diff)
            self.assertTrue(ok_diff)
            unslop_res = next(r for r in results_diff if r.name == "unslop_guard")
            self.assertTrue(unslop_res.passed)
            self.assertEqual(unslop_res.exit_code, 0)

    def test_gate_config_unslop_toml_roundtrip(self):
        default_cfg = FactoryConfig()
        self.assertFalse(default_cfg.gates.unslop_guard)
        self.assertEqual(default_cfg.gates.unslop_min_score, 80)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = FactoryConfig()
            cfg.gates.unslop_guard = True
            cfg.gates.unslop_min_score = 92
            toml_text = cfg.to_toml()
            self.assertIn("unslop_guard = true", toml_text)
            self.assertIn("unslop_min_score = 92", toml_text)

            (root / "factory.toml").write_text(toml_text, encoding="utf-8")
            loaded = FactoryConfig.load(repo_root=root, env={})
            self.assertTrue(loaded.gates.unslop_guard)
            self.assertEqual(loaded.gates.unslop_min_score, 92)


if __name__ == "__main__":
    unittest.main()
