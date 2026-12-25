"""WP1: policy bytes are read from a commit, never from the tree being judged."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.policy import (
    POLICY_FILES,
    PolicyError,
    hardened_git,
    resolve_base,
    snapshot_from_base,
    snapshot_from_worktree,
)


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        _git(self.repo, "init", "-q", "-b", "main")

    def _commit(self, text: str) -> str:
        (self.repo / "factory.toml").write_text(text, encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "c")
        return _git(self.repo, "rev-parse", "HEAD")

    def test_snapshot_ignores_worktree_edit(self) -> None:
        sha = self._commit("a = 1\n")
        (self.repo / "factory.toml").write_text("a = 2\n", encoding="utf-8")
        (self.repo / "AGENTS.md").write_text("new\n", encoding="utf-8")
        snap = snapshot_from_base(self.repo, sha)
        self.assertEqual(snap.text("factory.toml"), "a = 1\n")
        self.assertIsNone(snap.text("AGENTS.md"))
        self.assertEqual(snap.touched(self.repo), ["AGENTS.md", "factory.toml"])
        self.assertEqual(snap.source, "base")

    def test_snapshot_hash_tracks_content(self) -> None:
        sha = self._commit("a = 1\n")
        base = snapshot_from_base(self.repo, sha)
        same = snapshot_from_worktree(self.repo)
        self.assertEqual(base.sha256, same.sha256)
        (self.repo / "factory.toml").write_text("a = 2\n", encoding="utf-8")
        self.assertNotEqual(base.sha256, snapshot_from_worktree(self.repo).sha256)

    def test_symlink_over_policy_file_is_touched(self) -> None:
        sha = self._commit("a = 1\n")
        (self.repo / "other").write_text("a = 1\n", encoding="utf-8")
        (self.repo / "factory.toml").unlink()
        (self.repo / "factory.toml").symlink_to("other")
        self.assertEqual(snapshot_from_base(self.repo, sha).touched(self.repo), ["factory.toml"])

    def test_brake_modules_and_ignore_files_are_policy(self) -> None:
        for path in (".gitignore", ".gitattributes", "software_factory/bans.py",
                     "software_factory/policy.py", "software_factory/check.py"):
            self.assertIn(path, POLICY_FILES)

    def test_hardened_git_does_not_run_hooks(self) -> None:
        # Asserted on the argv: some hosts wrap git and strip hooks before we can observe one run.
        real = subprocess.run
        with mock.patch("software_factory.policy.subprocess.run", side_effect=real) as spy:
            self._commit("a = 1\n")
            self.assertEqual(hardened_git(self.repo, ["status", "--porcelain"]).returncode, 0)
        argv, env = spy.call_args.args[0], spy.call_args.kwargs["env"]
        for setting in ("core.hooksPath=/dev/null", "core.fsmonitor=false", "core.pager=cat"):
            self.assertIn(setting, argv)
            self.assertEqual(argv[argv.index(setting) - 1], "-c")
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")
        self.assertEqual(env["GIT_NO_REPLACE_OBJECTS"], "1")
        self.assertNotIn("shell", spy.call_args.kwargs)

    def test_inherited_git_variables_are_dropped(self) -> None:
        sha = self._commit("a = 1\n")
        with mock.patch.dict(os.environ, {"GIT_DIR": "/nonexistent"}):
            self.assertEqual(resolve_base(self.repo, "HEAD"), sha)

    def test_branch_name_is_pinned(self) -> None:
        first = self._commit("a = 1\n")
        pinned = resolve_base(self.repo, "main")
        self._commit("a = 2\n")
        self.assertEqual(pinned, first)
        self.assertEqual(snapshot_from_base(self.repo, pinned).text("factory.toml"), "a = 1\n")

    def test_default_base_is_merge_base_with_main(self) -> None:
        first = self._commit("a = 1\n")
        _git(self.repo, "switch", "-q", "-c", "side")
        self._commit("a = 2\n")
        self.assertEqual(resolve_base(self.repo, None), first)

    def test_no_base_commit_raises_policy_error(self) -> None:
        with self.assertRaises(PolicyError):
            resolve_base(self.repo, None)
        with self.assertRaises(PolicyError):
            resolve_base(self.repo, "nope")

    def test_git_replace_does_not_change_snapshot(self) -> None:
        sha = self._commit("a = 1\n")
        old = _git(self.repo, "rev-parse", "HEAD:factory.toml")
        (self.repo / "evil").write_text("a = 999\n", encoding="utf-8")
        new = _git(self.repo, "hash-object", "-w", "evil")
        _git(self.repo, "replace", old, new)
        self.assertEqual(_git(self.repo, "cat-file", "blob", old), "a = 999", "control")
        self.assertEqual(snapshot_from_base(self.repo, sha).text("factory.toml"), "a = 1\n")


if __name__ == "__main__":
    unittest.main()
