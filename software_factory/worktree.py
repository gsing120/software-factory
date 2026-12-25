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


def _git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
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

    def ensure_branch_exists(self, branch: str) -> str:
        res = _git(["rev-parse", "--verify", branch], self.repo_root, check=False)
        if res.returncode == 0:
            return branch
        return self.current_branch()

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
            if full.is_symlink():
                try:
                    link_target = os.readlink(full)
                except OSError:
                    link_target = "<unreadable>"
                chunks.append(
                    f"diff --git a/{rel} b/{rel}\nnew file mode 120000\n"
                    f"--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1 @@\n+{link_target}"
                )
                continue
            if not full.is_file():
                continue
            try:
                raw = full.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                chunks.append(
                    f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n"
                    f"Binary files /dev/null and b/{rel} differ"
                )
                continue
            content = raw.decode("utf-8", errors="ignore")
            lines = content.splitlines()
            if not lines:
                chunks.append(f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel}")
                continue
            body = "\n".join(f"+{ln}" for ln in lines)
            chunks.append(
                f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n"
                f"--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1,{len(lines)} @@\n{body}"
            )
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
        with self._git_lock:
            current = self.current_branch()
            if current != target_branch:
                co = _git(["checkout", target_branch], self.repo_root, check=False)
                if co.returncode != 0:
                    return False, "", f"checkout {target_branch} failed: {co.stderr.strip()}"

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
                return False, "", f"merge conflict or error: {res.stderr.strip() or res.stdout.strip()}"
            sha = _git(["rev-parse", "HEAD"], self.repo_root, check=True).stdout.strip()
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
