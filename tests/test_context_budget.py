from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.context import (
    build_repo_map,
    estimate_tokens,
    match_lessons,
    pack_coder_prompt,
    pack_cold_review_prompt,
)
from software_factory.models import FailureLesson, GateResult, WorkOrder


class ContextBudgetTests(unittest.TestCase):
    def test_ast_repo_map_and_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text(
                "class Service:\n    def run(self): pass\n    def stop(self): pass\n\ndef main(): pass\n",
                encoding="utf-8",
            )
            (root / "node_modules").mkdir()
            (root / "node_modules" / "ignored.js").write_text("function nope() {}", encoding="utf-8")
            repo_map = build_repo_map(root)
            self.assertIn("app.py", repo_map)
            self.assertIn("class Service(run, stop)", repo_map)
            self.assertIn("def main()", repo_map)
            self.assertNotIn("node_modules", repo_map)

    def test_diff_only_retry_compression_is_smaller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            large_body = ("# comment line for padding\n" * 400) + "def target():\n    return 1\n"
            (root / "big.py").write_text(large_body, encoding="utf-8")
            (root / "AGENTS.md").write_text("# AGENTS\nFollow conventions.\n" * 40, encoding="utf-8")
            order = WorkOrder(
                id="WO-10",
                title="Fix target()",
                description="Return 2 instead of 1.",
                scope_files=["big.py"],
            )
            p1, est1 = pack_coder_prompt(root, order, [], max_tokens=6000, retry_context=None)
            p2, est2 = pack_coder_prompt(
                root,
                order,
                [],
                max_tokens=6000,
                retry_context={
                    "diff_stat": "big.py | 2 +-",
                    "diff": "-    return 1\n+    return 0",
                    "gate_failure": "AssertionError: 0 != 2",
                },
            )
            self.assertIn("Scoped File Contents", p1)
            self.assertIn("Diff-Only Compressed", p2)
            self.assertNotIn("Scoped File Contents", p2)
            self.assertLess(est2, est1)
            self.assertLessEqual(estimate_tokens(p1), 6050)

    def test_cold_review_isolation(self) -> None:
        order = WorkOrder(id="WO-11", title="Add widget", description="Widget returns 42.")
        gates = [GateResult(name="test", command="pytest", exit_code=0, passed=True, output_sha256="abcdef1234567890")]
        prompt, _ = pack_cold_review_prompt(
            order=order,
            diff_text="+def widget(): return 42",
            gate_results=gates,
            standards_text="Keep functions short.",
            max_tokens=4000,
        )
        self.assertIn("COLD code reviewer", prompt)
        self.assertIn("+def widget(): return 42", prompt)
        self.assertIn("[PASS] test", prompt)
        self.assertIn("NOT seen the coder's reasoning", prompt)

    def test_failure_lesson_glob_matching(self) -> None:
        lessons = [
            FailureLesson(id="L-1", signature="s1", file_globs=["auth/*.py"], lesson="Check nonce", hit_count=3),
            FailureLesson(id="L-2", signature="s2", file_globs=["ui/*.ts"], lesson="Escape HTML", hit_count=5),
            FailureLesson(id="L-3", signature="s3", file_globs=["*"], lesson="Run tests first", hit_count=1),
        ]
        matched = match_lessons(lessons, ["auth/login.py"])
        ids = [m.id for m in matched]
        self.assertIn("L-1", ids)
        self.assertIn("L-3", ids)
        self.assertNotIn("L-2", ids)


if __name__ == "__main__":
    unittest.main()
