"""WP4: what the guards are shown, and how they read it."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory.bans import check_bans, load_ban_rules, parse_added_lines
from software_factory.gates import check_shield_gate
from software_factory.learning import classify_failure
from software_factory.lifecycle import FailureCategory
from software_factory.worktree import WorktreeManager

BAD = "    try:\n        pass\n    except Exception:\n        pass\n"


class GuardInputTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        for args in (["init", "-q", "-b", "main"],
                     ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "a"]):
            subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True)
        self.rules = load_ban_rules(self.repo, packs=("python-stdlib",))

    def _diff(self) -> str:
        return WorktreeManager(self.repo).diff(self.repo)

    def _gate(self, diff: str):
        return check_bans(self.repo, diff, self.rules)[0]

    def test_violation_on_line_201_is_seen(self) -> None:
        body = "".join(f"x{i} = {i}\n" for i in range(200)) + "def f():\n" + BAD
        (self.repo / "new.py").write_text(body, encoding="utf-8")
        diff = self._diff()
        self.assertEqual(len(parse_added_lines(diff)["new.py"]), 205)
        self.assertFalse(self._gate(diff).passed)

    def test_plus_plus_dev_null_line_does_not_hide_rest(self) -> None:
        body = '"""\n++ /dev/null\n"""\ndef f():\n' + BAD
        (self.repo / "new.py").write_text(body, encoding="utf-8")
        added = parse_added_lines(self._diff())
        self.assertEqual(sorted(added), ["new.py"])
        self.assertEqual(len(added["new.py"]), 8)
        self.assertFalse(self._gate(self._diff()).passed)

    def test_form_feed_cannot_forge_a_header(self) -> None:
        diff = ("diff --git a/n.py b/n.py\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1,2 @@\n"
                "+a = 1  # \x0cdiff --git a/z b/z\n+b = 2\n")
        self.assertEqual(sorted(parse_added_lines(diff)["n.py"]), [1, 2])

    def test_multi_file_diff_without_git_header_still_splits(self) -> None:
        diff = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n--- a/b.py\n+++ b/b.py\n@@ -0,0 +1 @@\n+z\n"
        self.assertEqual(parse_added_lines(diff), {"a.py": {1: "y"}, "b.py": {1: "z"}})

    def test_unparseable_python_is_a_failure(self) -> None:
        (self.repo / "new.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
        gate = self._gate(self._diff())
        self.assertFalse(gate.passed)
        self.assertIn("SF-UNPARSEABLE", gate.output_tail)

    def test_shield_gate_runs_on_clean_and_bad_diff(self) -> None:
        (self.repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        self.assertTrue(check_shield_gate(self.repo, diff_text=self._diff()).passed)
        (self.repo / "a.py").write_text(
            "import os\n\ndef f(user):\n    os.system('ping ' + user)\n    eval(user)\n", encoding="utf-8")
        self.assertFalse(check_shield_gate(self.repo, diff_text=self._diff()).passed)

    def test_shield_gate_scans_tree_when_diff_is_empty(self) -> None:
        (self.repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        self.assertTrue(check_shield_gate(self.repo).passed)


class ClassifyByGateTests(unittest.TestCase):
    def test_gate_name_decides(self) -> None:
        cases = {
            "typecheck": ("error: Argument of type TokenCount", FailureCategory.TYPECHECK),
            "lint": ("contracts.py: unused import", FailureCategory.LINT),
            "ban_guard": ("author.py: failed", FailureCategory.BAN),
            "test": ("TokenCount mismatch", FailureCategory.TEST),
            "acceptance": ("auth token", FailureCategory.TEST),
            "holdout": ("x", FailureCategory.TEST),
            "extra_2": ("x", FailureCategory.TEST),
            "sealed_integrity": ("x", FailureCategory.TAMPER),
            "diff_weakening": ("x", FailureCategory.CONTRACT),
            "policy": ("x", FailureCategory.CONTRACT),
        }
        for gate, (text, expected) in cases.items():
            self.assertIs(classify_failure(text, gate=gate)["category"], expected, gate)

    def test_text_fallback_uses_whole_words(self) -> None:
        self.assertIsNot(classify_failure("error in TokenCount")["category"], FailureCategory.CONTEXT)
        self.assertIsNot(classify_failure("ContractId is undefined")["category"], FailureCategory.CONTRACT)
        self.assertIsNot(classify_failure("src/author.py broke")["category"], FailureCategory.AUTH)
        self.assertIs(classify_failure("401 Unauthorized")["category"], FailureCategory.AUTH)
        self.assertIs(classify_failure("AssertionError: 1 != 2")["category"], FailureCategory.TEST)
        self.assertIs(classify_failure("context length: too many tokens")["category"], FailureCategory.CONTEXT)


if __name__ == "__main__":
    unittest.main()
