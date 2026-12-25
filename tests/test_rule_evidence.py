"""Tests that stand behind written rules in AGENTS.md and SKILL.md (see .factory/memory.toml)."""

from __future__ import annotations

import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from software_factory.cli import main
from software_factory.config import FactoryConfig, ModelProfile
from software_factory.engine import FactoryEngine
from software_factory.mesh import Mesh, check_mesh_contract
from software_factory.models import FactoryState, WorkOrder
from software_factory.policy import hardened_git
from software_factory.runners import MockRunner

SENTINEL = "SENTINEL-CODER-TRACE-7f3a9c"
ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class RuleEvidenceTests(unittest.TestCase):
    def test_reviewer_prompt_never_holds_coder_output(self) -> None:
        prompts: list[str] = []

        def coder(meta: dict[str, object], worktree: Path, profile: ModelProfile, prompt: str) -> tuple[bool, str]:
            (worktree / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
            return True, f"thinking out loud: {SENTINEL}"

        def review(meta: dict[str, object], profile: ModelProfile, prompt: str) -> dict[str, object]:
            prompts.append(prompt)
            return {"decision": "approve", "summary": "ok", "findings": []}

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-q", "-b", "main")
            _git(repo, "config", "user.name", "t")
            _git(repo, "config", "user.email", "t@example.com")
            (repo / "a.py").write_text("def a():\n    return 0\n", encoding="utf-8")
            (repo / ".gitignore").write_text(".factory/\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "c")
            config = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            config.gates.test_cmd = ""
            runner = MockRunner(coder_handler=coder, review_handler=review)
            state = FactoryState(run_id="trace-1", repo_root=str(repo), base_branch="main", mode="dark",
                                 orders=[WorkOrder(id="WO-1", title="Change a", scope_files=["a.py"])])
            final = FactoryEngine(repo, config, runner).run(state=state)
        self.assertEqual(final.status, "completed")
        self.assertTrue(prompts, "the reviewer was never asked")
        self.assertFalse(any(SENTINEL in prompt for prompt in prompts))

    def test_model_eval_never_exports_a_rejected_mesh(self) -> None:
        def rejected(mesh: Mesh, **limits: int) -> dict[str, object]:
            return {**check_mesh_contract(mesh, **limits), "verdict": "rejected", "reasons": ["open mesh"]}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "part.stl"
            with mock.patch("software_factory.cli.check_mesh_contract", side_effect=rejected), \
                    redirect_stdout(io.StringIO()):
                code = main(["model", "eval", "box(1, 1, 1)", "--out", str(out)])
            self.assertNotEqual(code, 0)
            self.assertFalse(out.exists())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["model", "eval", "box(1, 1, 1)", "--out", str(out)]), 0)
            self.assertTrue(out.exists())

    def test_no_worktree_or_temp_artifacts_are_tracked(self) -> None:
        listed = hardened_git(ROOT, ["ls-files", "-z"], timeout_s=60)
        if listed.returncode != 0:
            raise AssertionError("git ls-files failed")
        tracked = [name for name in listed.stdout.decode("utf-8", "replace").split("\0") if name]
        junk = [name for name in tracked
                if name.startswith((".factory/worktrees/", "tmp/", "temp/")) or "__pycache__" in name
                or name.endswith((".pyc", ".log", ".tmp", ".swp"))]
        self.assertTrue(tracked)
        self.assertEqual(junk, [])


if __name__ == "__main__":
    unittest.main()
