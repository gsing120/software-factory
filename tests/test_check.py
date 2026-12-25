"""WP5: `sf check` runs every check, never calls a skip a win, and signs what it saw."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from software_factory import check as check_mod
from software_factory.check import (
    CHECK_SCHEMA,
    REGISTRY,
    build_check_receipt,
    run_check,
    verify_check_receipt,
)
from software_factory.cli import main
from software_factory.findings import CheckState, Verdict

KEY = "check-test-key"

FACTORY_TOML = """[factory]
base_branch = "main"

[gates]
lint_cmd = ""
typecheck_cmd = ""
test_cmd = "python3 -m unittest discover -s tests"

[check]
typecheck = "auto"
"""

RULES_TOML = """schema_version = "1.0"

[[rules]]
id = "SF-NO-PRINT"
engine = "regex"
scope = "diff_added"
severity = "error"
file_globs = ["*.py", "**/*.py"]
patterns = ['\\bprint\\(']
message = "Library code must use the logger."
test_positive = "print(1)\\n"
test_negative = "log.info(1)\\n"
"""

APP = "def add(a: int, b: int) -> int:\n    return a + b\n"

TEST_APP = """import unittest

from app import add


class AddTests(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(add(1, 2), 3)
"""


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


class CheckCase(unittest.TestCase):
    def setUp(self) -> None:
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SF_CHECK_DEPTH", None)
        os.environ.pop("SF_RECEIPT_KEY", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "main")
        self.write("factory.toml", FACTORY_TOML)
        self.write(".factory/rules.toml", RULES_TOML)
        self.write("app.py", APP)
        self.write("tests/test_app.py", TEST_APP)
        self.write(".gitignore", "__pycache__/\n")
        self.commit()

    def write(self, rel: str, text: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self) -> None:
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "c")

    def by_name(self, report: check_mod.CheckReport) -> dict[str, check_mod.CheckResult]:
        return {c.name: c for c in report.checks}

    def rules(self, report: check_mod.CheckReport) -> set[str]:
        return {f.rule_id for c in report.checks for f in c.findings}

    def cli(self, *argv: str) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = main(["check", "--repo", str(self.repo), *argv])
            except SystemExit as exc:
                code = int(exc.code or 0)
        return code, out.getvalue() + err.getvalue()


class RunCheckTests(CheckCase):
    def test_clean_repo_wins(self) -> None:
        report = run_check(self.repo)
        states = {c.name: (c.state, c.reason) for c in report.checks if c.required}
        self.assertEqual(report.verdict, Verdict.WIN, states)
        self.assertEqual(report.exit_code, 0)

    def test_a_win_on_an_empty_diff_says_so(self) -> None:
        clean = run_check(self.repo)
        self.assertIn("judged no lines", clean.render_text())
        self.assertEqual(build_check_receipt(clean)["changed_files"], 0)
        self.write("extra.py", "VALUE = 1\n")
        edited = run_check(self.repo)
        self.assertNotIn("judged no lines", edited.render_text())
        self.assertEqual(build_check_receipt(edited)["changed_files"], 1)

    def test_reports_all_findings_not_first(self) -> None:
        self.write("app.py", APP + "\nprint(add(1, 2))\n")
        self.write("broken.py", "def f(:\n")
        report = run_check(self.repo)
        self.assertEqual(report.verdict, Verdict.REJECTED)
        self.assertLessEqual({"SF-NO-PRINT", "SF-SYNTAX"}, self.rules(report))

    def test_missing_base_is_error_exit_1(self) -> None:
        report = run_check(self.repo, base="no-such-ref")
        self.assertEqual(report.exit_code, 1)
        self.assertEqual([c.state for c in report.checks], [CheckState.ERROR])

    def test_checker_crash_is_exit_4(self) -> None:
        def boom(_ctx: object) -> None:
            raise RuntimeError("checker bug")

        specs = [spec if spec.name != "syntax" else check_mod.replace(spec, run=boom) for spec in REGISTRY]
        with mock.patch.object(check_mod, "REGISTRY", tuple(specs)):
            report = run_check(self.repo)
        syntax = self.by_name(report)["syntax"]
        self.assertEqual(syntax.state, CheckState.ERROR)
        self.assertIn("RuntimeError", syntax.reason)
        self.assertEqual(report.exit_code, 4)
        self.assertEqual(self.by_name(report)["bans"].state, CheckState.PASS)

    def test_skip_never_wins(self) -> None:
        self.assertEqual(run_check(self.repo, skip=("tests",)).exit_code, 3)
        only = run_check(self.repo, only=("syntax",))
        self.assertEqual((only.exit_code, only.scope), (3, "custom"))
        self.assertEqual(self.by_name(only)["bans"].reason, "skipped by flag")
        self.assertEqual(run_check(self.repo, only=("syntax",), skip=("tests",)).exit_code, 3)

    def test_unknown_check_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            run_check(self.repo, skip=("no-such-check",))

    def test_leaf_lint_runs_no_subprocess(self) -> None:
        real = subprocess.run
        started: list[object] = []

        def git_only(argv: object, *args: object, **kwargs: object) -> object:
            if isinstance(argv, list) and argv and argv[0] == "git" and not kwargs.get("shell"):
                return real(argv, *args, **kwargs)
            started.append(argv)
            raise AssertionError(f"lint started a subprocess: {argv!r}")

        with mock.patch("subprocess.run", side_effect=git_only):
            report = run_check(self.repo, scope="lint")
        self.assertEqual(started, [])
        self.assertEqual(report.verdict, Verdict.WIN)
        self.assertNotIn("tests", self.by_name(report))

    def test_recursion_refused(self) -> None:
        self.write("factory.toml", FACTORY_TOML.replace('lint_cmd = ""', 'lint_cmd = "python3 -m software_factory check"'))
        self.commit()
        self.assertIn("SF-CHECK-RECURSION", self.rules(run_check(self.repo)))
        self.write("factory.toml",
                   FACTORY_TOML.replace('lint_cmd = ""', 'lint_cmd = "python3 -m software_factory check lint"'))
        self.commit()
        self.assertNotIn("SF-CHECK-RECURSION", self.rules(run_check(self.repo)))
        os.environ["SF_CHECK_DEPTH"] = "1"
        code, output = self.cli()
        self.assertEqual(code, 4, output)
        self.assertEqual(self.cli("lint")[0], 0)

    def test_composite_marks_depth_for_children(self) -> None:
        self.write("tests/test_depth.py", "import os\nimport unittest\n\n\nclass D(unittest.TestCase):\n"
                   "    def test_depth(self) -> None:\n        self.assertEqual(os.environ.get('SF_CHECK_DEPTH'), '1')\n"
                   "        self.assertNotIn('SF_RECEIPT_KEY', os.environ)\n")
        self.commit()
        os.environ["SF_RECEIPT_KEY"] = KEY
        report = run_check(self.repo, scope="full")
        tests = self.by_name(report)["tests"]
        self.assertEqual(tests.state, CheckState.PASS, [f.what for f in tests.findings])
        self.assertNotIn("SF_CHECK_DEPTH", os.environ)

    def test_policy_edit_in_worktree_is_judged_by_base(self) -> None:
        self.write(".factory/rules.toml", RULES_TOML.replace('severity = "error"', 'severity = "warning"'))
        self.write("app.py", APP + "\nprint(add(1, 2))\n")
        report = run_check(self.repo)
        self.assertLessEqual({"SF-NO-PRINT", "SF-POLICY-TOUCHED"}, self.rules(report))
        self.assertEqual(self.by_name(report)["bans"].state, CheckState.FAIL)
        self.assertEqual(report.policy_touched, (".factory/rules.toml",))
        allowed = run_check(self.repo, allow_policy_change=True)
        self.assertNotIn("SF-POLICY-TOUCHED", self.rules(allowed))
        self.assertEqual(self.by_name(allowed)["bans"].state, CheckState.FAIL)
        self.assertTrue(allowed.change_acknowledged)

    def test_broken_policy_edit_is_reported(self) -> None:
        self.write("factory.toml", FACTORY_TOML.replace("lint_cmd", "lint_cmnd"))
        report = run_check(self.repo, allow_policy_change=True)
        self.assertEqual(self.by_name(report)["policy"].state, CheckState.FAIL)

    def test_absent_mypy_is_not_run_not_pass(self) -> None:
        with mock.patch.object(check_mod, "find_tool", return_value=None):
            report = run_check(self.repo)
            static = self.by_name(report)["types-static"]
            self.assertEqual(static.state, CheckState.NOT_RUN)
            self.assertIn("mypy not installed", static.reason)
            self.assertFalse(static.required)
            self.write("factory.toml", FACTORY_TOML.replace('typecheck = "auto"', 'typecheck = "required"'))
            self.commit()
            required = run_check(self.repo)
        self.assertEqual(required.verdict, Verdict.INCOMPLETE)

    def test_zero_tests_is_a_failure(self) -> None:
        (self.repo / "tests" / "test_app.py").unlink()
        self.write("tests/__init__.py", "")
        self.commit()
        tests = self.by_name(run_check(self.repo, scope="full"))["tests"]
        self.assertEqual(tests.state, CheckState.FAIL)

    def test_uncounted_test_output_is_not_a_pass(self) -> None:
        self.write("factory.toml", FACTORY_TOML.replace("python3 -m unittest discover -s tests", "true"))
        self.commit()
        report = run_check(self.repo, scope="full")
        self.assertEqual(self.by_name(report)["tests"].state, CheckState.NOT_RUN)
        self.assertEqual(report.verdict, Verdict.INCOMPLETE)

    def test_fewer_tests_than_baseline_fails(self) -> None:
        self.write(".factory/ratchets.toml",
                   'schema = "sf-ratchets/1"\n\n[metrics.full_tests_ran]\ndirection = "up"\nvalue = 2\n')
        self.commit()
        tests = self.by_name(run_check(self.repo, scope="full"))["tests"]
        self.assertEqual(tests.state, CheckState.FAIL)
        self.assertIn("1", tests.findings[0].what)

    def test_secret_is_reported_without_its_value(self) -> None:
        secret = "AKIA" + "Q7XJ3NPLM2RTVK8W"
        self.write("app.py", APP + f'\nAWS_ACCESS_KEY_ID = "{secret}"\n')
        report = run_check(self.repo)
        self.assertEqual(self.by_name(report)["secrets"].state, CheckState.FAIL)
        self.assertNotIn(secret, json.dumps(build_check_receipt(report)))
        self.assertNotIn(secret, report.render_text())


class ReceiptTests(CheckCase):
    def test_payload_hash_stable_across_runs(self) -> None:
        first = build_check_receipt(run_check(self.repo))
        second = build_check_receipt(run_check(self.repo))
        self.assertEqual(first["payload_sha256"], second["payload_sha256"])
        self.assertEqual(first["schema"], CHECK_SCHEMA)
        self.write("app.py", APP + "\n# changed\n")
        self.assertNotEqual(build_check_receipt(run_check(self.repo))["payload_sha256"], first["payload_sha256"])

    def test_unsigned_receipt_says_so(self) -> None:
        report = run_check(self.repo)
        receipt = build_check_receipt(report)
        self.assertFalse(receipt["signed"])
        self.assertEqual(receipt["signature"], "")
        code, output = self.cli("--sign")
        self.assertEqual(code, 0, output)
        self.assertTrue(output.strip().endswith("digest only, not proof of origin"), output)

    def test_signed_receipt_verifies(self) -> None:
        receipt = build_check_receipt(run_check(self.repo), signing_key=KEY)
        self.assertEqual(verify_check_receipt(receipt, KEY), (True, []))
        self.assertFalse(verify_check_receipt(receipt, "other-key")[0])
        self.assertFalse(verify_check_receipt(receipt)[0])

    def test_tampered_receipt_fails_verify(self) -> None:
        self.write("app.py", APP + "\nprint(add(1, 2))\n")
        receipt = build_check_receipt(run_check(self.repo), signing_key=KEY)
        forged = json.loads(json.dumps(receipt))
        for entry in forged["checks"]:
            if entry["state"] == "fail":
                entry["state"], entry["findings"] = "pass", []
        forged["verdict"], forged["exit_code"] = "win", 0
        forged["payload_sha256"] = check_mod.payload_sha256(forged)
        ok, errors = verify_check_receipt(forged, KEY)
        self.assertFalse(ok)
        self.assertIn("signature", " ".join(errors))

    def test_verdict_that_contradicts_states_fails_verify(self) -> None:
        self.write("app.py", APP + "\nprint(add(1, 2))\n")
        receipt = build_check_receipt(run_check(self.repo))
        receipt["verdict"], receipt["exit_code"] = "win", 0
        receipt["payload_sha256"] = check_mod.payload_sha256(receipt)
        ok, errors = verify_check_receipt(receipt)
        self.assertFalse(ok)
        self.assertIn("verdict", " ".join(errors))


class OutputTests(CheckCase):
    def test_every_finding_has_four_parts(self) -> None:
        self.write("app.py", APP + "\nprint(add(1, 2))\nstatus = 'faild'\nAWS = 'AKIA" + "Q7XJ3NPLM2RTVK8W'\n")
        self.write("broken.py", "def f(:\n")
        self.write("factory.toml",
                   FACTORY_TOML.replace('lint_cmd = ""', 'lint_cmd = "python3 -m software_factory check"'))
        self.write("tests/test_app.py", "import unittest\n\n\nclass AddTests(unittest.TestCase):\n"
                   "    @unittest." "skip('no')\n    def test_add(self) -> None:\n        pass\n")
        report = run_check(self.repo)
        findings = [f for c in report.checks for f in c.findings]
        self.assertGreaterEqual(len({f.rule_id for f in findings}), 5, self.rules(report))
        for finding in findings:
            with self.subTest(rule=finding.rule_id):
                self.assertTrue(finding.what.strip() and finding.why.strip())
                self.assertIn("`", finding.fix)
                self.assertEqual(len(finding.render("text").splitlines()), 4)

    def test_github_format_line_shape(self) -> None:
        self.write("app.py", APP + "\nprint(add(1, 2))\n")
        code, output = self.cli("--format", "github")
        self.assertEqual(code, 1, output)
        lines = [ln for ln in output.splitlines() if ln.startswith("::error ")]
        self.assertTrue(lines, output)
        self.assertRegex(lines[0], r"^::error file=[^,]+,line=\d+,title=SF-[A-Z-]+::.+$")

    def test_json_shape_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as out_dir:
            out, receipt_path = Path(out_dir) / "report.json", Path(out_dir) / "receipt.json"
            code, output = self.cli("--format", "json", "--out", str(out), "--receipt", str(receipt_path))
            self.assertEqual(code, 0, output)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data, json.loads(receipt_path.read_text(encoding="utf-8")))
        for key in ("schema", "scope", "verdict", "exit_code", "repo", "policy", "checks", "counts",
                    "signed", "signature", "payload_sha256", "generated_at", "duration_ms"):
            self.assertIn(key, data)
        self.assertEqual(set(data["repo"]), {"base", "head", "dirty", "tree_sha256"})
        self.assertEqual(set(data["policy"]), {"source", "sha256", "touched", "change_acknowledged"})

    def test_tighten_needs_the_policy_flag(self) -> None:
        self.assertEqual(self.cli("--tighten")[0], 2)

    def test_registry_leaves_and_tiers(self) -> None:
        specs = {s.name: s for s in REGISTRY}
        self.assertEqual(specs["tests"].tier, "full")
        self.assertNotIn("bench", specs)
        self.assertNotIn("doctor", specs)
        self.assertEqual({s.name for s in REGISTRY if s.leaf == "types"}, {"types-runtime", "types-static"})
        self.assertIsNotNone(shutil.which("git"))


if __name__ == "__main__":
    unittest.main()
