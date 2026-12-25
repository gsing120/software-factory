"""Read the rules from a commit the judged tree cannot edit."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

POLICY_FILES: tuple[str, ...] = (
    "factory.toml",
    ".factory/rules.toml",
    ".factory/memory.toml",
    ".factory/ratchets.toml",
    "AGENTS.md",
    ".gitignore",
    ".gitattributes",
    "software_factory/context.py",
    "software_factory/findings.py",
    "software_factory/policy.py",
    "software_factory/check.py",
    "software_factory/ratchets.py",
    "software_factory/memory_audit.py",
    "software_factory/lifecycle.py",
    "software_factory/ids.py",
    "software_factory/bans.py",
)

_SHA_RE = re.compile(r"[0-9a-f]{40}")


class PolicyError(Exception):
    """The base policy cannot be established, so nothing may be judged."""


def hardened_git(repo: Path, args: Sequence[str], timeout_s: int = 20) -> subprocess.CompletedProcess[bytes]:
    """Run git so that repo config, hooks, replace refs and GIT_* cannot steer it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")
    argv = [
        "git", "-C", str(repo),
        "-c", "core.hooksPath=/dev/null",
        "-c", "core.fsmonitor=false",
        "-c", "core.pager=cat",
        "--no-pager", *args,
    ]
    try:
        return subprocess.run(argv, env=env, capture_output=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PolicyError(f"git could not run: {exc}") from exc


def resolve_base(repo: Path, ref: str | None, base_branch: str = "main") -> str:
    """Return the 40-character commit the diff is judged against, or raise."""
    if ref is None:
        args = ["merge-base", "HEAD", f"refs/heads/{base_branch}"]
    else:
        args = ["rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"]
    proc = hardened_git(repo, args)
    sha = proc.stdout.decode("ascii", "replace").strip()
    if proc.returncode != 0 or not _SHA_RE.fullmatch(sha):
        wanted = ref or f"merge base of HEAD and {base_branch}"
        raise PolicyError(f"no base commit for {wanted!r} in {repo}; pass --base <commit>")
    return sha


def _file_bytes(path: Path) -> bytes | None:
    """Bytes as git would store them: a symlink is its target, not what it points at."""
    if path.is_symlink():
        return os.fsencode(os.readlink(path))
    if not path.is_file():
        return None
    return path.read_bytes()


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """The policy files exactly as they were at one point in time."""

    source: str
    base_sha: str
    files: Mapping[str, bytes]

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        for path in sorted(self.files):
            digest.update(f"{path}\0{hashlib.sha256(self.files[path]).hexdigest()}\n".encode())
        return digest.hexdigest()

    def text(self, path: str) -> str | None:
        raw = self.files.get(path)
        return None if raw is None else raw.decode("utf-8", "replace")

    def touched(self, worktree: Path) -> list[str]:
        root = Path(worktree)
        return sorted(p for p in POLICY_FILES if _file_bytes(root / p) != self.files.get(p))


def snapshot_from_base(repo: Path, base_sha: str) -> PolicySnapshot:
    listed = hardened_git(repo, ["ls-tree", "-z", "--name-only", "--full-tree", base_sha, "--", *POLICY_FILES])
    if listed.returncode != 0:
        raise PolicyError(f"cannot read commit {base_sha} in {repo}")
    files: dict[str, bytes] = {}
    for name in listed.stdout.decode("utf-8", "replace").split("\0"):
        if not name:
            continue
        blob = hardened_git(repo, ["cat-file", "blob", f"{base_sha}:{name}"])
        if blob.returncode != 0:
            raise PolicyError(f"cannot read {name} at {base_sha}")
        files[name] = blob.stdout
    return PolicySnapshot("base", base_sha, MappingProxyType(files))


def snapshot_from_worktree(repo: Path, source: str = "worktree") -> PolicySnapshot:
    root = Path(repo)
    found = {p: raw for p in POLICY_FILES if (raw := _file_bytes(root / p)) is not None}
    head = hardened_git(root, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    sha = head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else ""
    return PolicySnapshot(source, sha, MappingProxyType(found))
