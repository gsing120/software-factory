"""Isolated git worktree management and Rule-of-Two environment sanitization."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Iterable

SECRET_ENV_EXACT = frozenset(
    {
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GITLAB_TOKEN",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "NPM_TOKEN",
        "PYPI_API_TOKEN",
        "PYPI_TOKEN",
        "TWINE_PASSWORD",
        "DATABASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "STRIPE_SECRET_KEY",
        "SLACK_BOT_TOKEN",
        "SF_RECEIPT_KEY",
    }
)

SECRET_ENV_PREFIXES = (
    "AWS_",
    "AZURE_",
    "GCP_",
    "GOOGLE_APPLICATION_",
    "STRIPE_",
    "SLACK_",
    "TWILIO_",
    "SENDGRID_",
)

SECRET_ENV_SUFFIXES = (
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PRIVATE_KEY",
)


def sanitized_env(
    base_env: dict[str, str] | None = None,
    extra_allowlist: Iterable[str] = (),
) -> dict[str, str]:
    """Strip write/cloud/secret credentials from coder subprocess environments.

    Follows the Rule-of-Two principle: untrusted/autonomous coding steps execute
    without push tokens, cloud credentials, or signing secrets.
    """
    source = os.environ if base_env is None else base_env
    allow = set(extra_allowlist)
    clean: dict[str, str] = {}
    for key, value in source.items():
        if key in allow:
            clean[key] = value
            continue
        upper = key.upper()
        if upper in SECRET_ENV_EXACT:
            continue
        if any(upper.startswith(p) for p in SECRET_ENV_PREFIXES):
            continue
        if any(upper.endswith(s) for s in SECRET_ENV_SUFFIXES):
            continue
        clean[key] = value
    return clean


def new_file_chunk(rel: str, content: str) -> str:
    """An untracked file rendered as a whole-file addition, never cut short."""
    lines = content.splitlines()
    body = "\n".join(f"+{ln}" for ln in lines)
    head = f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel}"
    return f"{head}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


def _git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


class WorktreeManager:
    """Manage per-work-order isolated git worktrees and serialized merges."""

    def __init__(self, repo_root: Path, worktrees_dir: Path | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.worktrees_dir = (
            Path(worktrees_dir).resolve()
            if worktrees_dir is not None
            else (self.repo_root / ".factory" / "worktrees")
        )
        self._merge_lock = threading.Lock()
        self._git_lock = threading.Lock()
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, order_id: str) -> Path:
        return self.worktrees_dir / order_id

    def branch_for(self, order_id: str) -> str:
        return f"factory/{order_id}"

    def current_branch(self) -> str:
        res = _git(["rev-parse", "--abbrev-ref", "HEAD"], self.repo_root, check=False)
        if res.returncode == 0 and res.stdout.strip() and res.stdout.strip() != "HEAD":
            return res.stdout.strip()
        return "main"

    def head_sha(self, ref: str = "HEAD") -> str:
        res = _git(["rev-parse", ref], self.repo_root, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    def ensure_branch_exists(self, branch: str) -> str:
        res = _git(["rev-parse", "--verify", branch], self.repo_root, check=False)
        if res.returncode == 0:
            return branch
        return self.current_branch()

    def create_staging_branch(self, run_id: str, base_branch: str) -> tuple[str, str]:
        """Create an isolated staging branch for transactional dark-mode merges."""
        staging_branch = f"factory/stage/{run_id}"
        with self._git_lock:
            base = self.ensure_branch_exists(base_branch)
            base_head = self.head_sha(base)
            _git(["branch", "-D", staging_branch], self.repo_root, check=False)
            res = _git(["branch", staging_branch, base], self.repo_root, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to create staging branch {staging_branch}: {res.stderr.strip() or res.stdout.strip()}"
                )
        return staging_branch, base_head

    def promote_staging(self, staging_branch: str, target_branch: str) -> tuple[bool, str, str]:
        """Atomically promote a verified staging branch into ``target_branch``."""
        ok, sha, err = self.merge_into(staging_branch, target_branch)
        if ok:
            with self._git_lock:
                _git(["branch", "-D", staging_branch], self.repo_root, check=False)
        return ok, sha, err

    def delete_branch(self, branch: str) -> None:
        with self._git_lock:
            _git(["branch", "-D", branch], self.repo_root, check=False)

    def rebase_onto(self, worktree_path: Path, target_branch: str) -> tuple[bool, str, str]:
        """Rebase ``worktree_path`` cleanly onto ``target_branch``; abort cleanly on conflict."""
        res = _git(
            [
                "-c",
                "user.name=Software Factory",
                "-c",
                "user.email=factory@localhost",
                "rebase",
                target_branch,
            ],
            worktree_path,
            check=False,
        )
        if res.returncode != 0:
            _git(["rebase", "--abort"], worktree_path, check=False)
            return False, "", f"rebase onto {target_branch} failed: {res.stderr.strip() or res.stdout.strip()}"
        sha = _git(["rev-parse", "HEAD"], worktree_path, check=True).stdout.strip()
        return True, sha, ""

    def create(self, order_id: str, base_branch: str) -> tuple[Path, str]:
        """Create a fresh isolated worktree on branch ``factory/<order_id>``."""
        wt_path = self.path_for(order_id)
        branch = self.branch_for(order_id)
        with self._git_lock:
            base = self.ensure_branch_exists(base_branch)
            if wt_path.exists():
                _git(["worktree", "remove", "--force", str(wt_path)], self.repo_root, check=False)
            _git(["worktree", "prune"], self.repo_root, check=False)
            # Delete stale branch so fresh runs start cleanly from base
            _git(["branch", "-D", branch], self.repo_root, check=False)
            res = _git(
                ["worktree", "add", "-b", branch, str(wt_path), base],
                self.repo_root,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to create git worktree for {order_id}: {res.stderr.strip() or res.stdout.strip()}"
                )
        return wt_path, branch

    def diff_stat(self, worktree_path: Path, base_ref: str = "HEAD") -> str:
        res = _git(["diff", "--stat", base_ref], worktree_path, check=False)
        status = _git(["status", "--short"], worktree_path, check=False)
        parts = [p.strip() for p in (res.stdout, status.stdout) if p.strip()]
        return "\n".join(parts)

    def diff(self, worktree_path: Path, base_ref: str = "HEAD") -> str:
        """Return unified diff including untracked files without permanently staging."""
        tracked = _git(["diff", base_ref], worktree_path, check=False).stdout
        untracked = _git(
            ["ls-files", "--others", "--exclude-standard"],
            worktree_path,
            check=False,
        ).stdout.splitlines()

        chunks: list[str] = []
        if tracked.strip():
            chunks.append(tracked.rstrip())
        for rel in untracked:
            rel = rel.strip()
            if not rel:
                continue
            full = worktree_path / rel
            if not full.is_file():
                continue
            try:
                content = full.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            chunks.append(new_file_chunk(rel, content))
        return "\n\n".join(chunks)

    def commit_all(self, worktree_path: Path, message: str) -> str | None:
        """Stage all changes in worktree and commit; return SHA or None if clean."""
        status = _git(["status", "--porcelain"], worktree_path, check=False)
        if not status.stdout.strip():
            return None
        _git(["add", "-A"], worktree_path, check=True)
        res = _git(
            [
                "-c",
                "user.name=Software Factory",
                "-c",
                "user.email=factory@localhost",
                "commit",
                "-m",
                message,
            ],
            worktree_path,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git commit failed: {res.stderr.strip() or res.stdout.strip()}")
        sha = _git(["rev-parse", "HEAD"], worktree_path, check=True).stdout.strip()
        return sha

    def merge_into(self, branch: str, target_branch: str) -> tuple[bool, str, str]:
        """Serialized merge of ``branch`` into ``target_branch``.

        Returns ``(ok, merge_sha_or_empty, error_message)``.
        """
        with self._merge_lock:
            previous_branch = self.current_branch()
            switched = False
            if previous_branch != target_branch:
                co = _git(["checkout", target_branch], self.repo_root, check=False)
                if co.returncode != 0:
                    return False, "", f"checkout {target_branch} failed: {co.stderr.strip()}"
                switched = True

            res = _git(
                [
                    "-c",
                    "user.name=Software Factory",
                    "-c",
                    "user.email=factory@localhost",
                    "merge",
                    "--no-ff",
                    "--no-edit",
                    branch,
                ],
                self.repo_root,
                check=False,
            )
            if res.returncode != 0:
                _git(["merge", "--abort"], self.repo_root, check=False)
                if switched:
                    _git(["checkout", previous_branch], self.repo_root, check=False)
                return False, "", f"merge conflict or error: {res.stderr.strip() or res.stdout.strip()}"
            sha = _git(["rev-parse", "HEAD"], self.repo_root, check=True).stdout.strip()
            if switched and target_branch.startswith("factory/stage/"):
                _git(["checkout", previous_branch], self.repo_root, check=False)
            return True, sha, ""

    def remove(self, order_id: str, delete_branch: bool = False) -> None:
        wt_path = self.path_for(order_id)
        branch = self.branch_for(order_id)
        with self._git_lock:
            if wt_path.exists():
                _git(["worktree", "remove", "--force", str(wt_path)], self.repo_root, check=False)
            _git(["worktree", "prune"], self.repo_root, check=False)
            if delete_branch:
                _git(["branch", "-D", branch], self.repo_root, check=False)
