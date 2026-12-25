"""Content-addressed deterministic gate cache built on ActionCache.

Avoids re-executing unchanged deterministic gates (lint, typecheck, test,
acceptance) across retries and multi-order runs. A stored pass is served only
when everything the gate can see looks the same:
- Keys hash the content and executable bit of every file in the worktree
  (never mtimes), including ``build``, ``dist`` and installed packages, plus
  the commit and index state, gate name, command, the environment the gate
  really gets, the sandbox policy and the interpreter version. Only git's own
  files, ``.factory`` and tool caches are left out.
- Only passing gates (``passed=True`` and ``exit_code=0``) are cached. The
  holdout gate is never cached.
- TOCTOU protection: if the worktree digest changes while the gate runs
  (side-effecting command), the result is returned but never cached.
- Every lookup verifies stored bytes against SHA-256 via ``ActionCache``;
  corrupt cache entries are evicted and re-run. With ``SF_RECEIPT_KEY`` set,
  entries also carry an HMAC and one without it is ignored. Without a key,
  anything that can write to the cache directory can plant a pass.

Not seen: files outside the worktree, including what a symlink points to,
programs upgraded in place, the network and the clock. A gate that depends on
those should not be cached.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from .action_cache import ActionCache, action_key
from .ids import HmacKey, Sha256Hex
from .models import GateResult

SKIP_TREE_DIRS = frozenset(
    {
        ".git",
        ".factory",
        "__pycache__",
        ".rattle-cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

NEVER_CACHED = frozenset({"holdout"})
_KEY_ENV = "SF_RECEIPT_KEY"
# Set by the shell itself; they differ between shells and say nothing about the gate.
_SHELL_ENV = frozenset({"_", "SHLVL", "PWD", "OLDPWD"})


def worktree_tree_digest(worktree_path: Path) -> str:
    """Compute a deterministic SHA-256 digest of the file contents in ``worktree_path``."""
    root = Path(worktree_path).resolve()
    hasher = hashlib.sha256()
    entries: list[tuple[str, Path]] = []

    for path in sorted(root.rglob("*")):
        if any(part in SKIP_TREE_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_symlink():
            rel = path.relative_to(root).as_posix()
            hasher.update(b"symlink\x00" + rel.encode("utf-8") + b"\x00" + str(path.readlink()).encode("utf-8") + b"\x00")
            continue
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), path))

    entries.sort(key=lambda item: item[0])
    for rel, full in entries:
        try:
            data = full.read_bytes()
            runnable = full.stat().st_mode & 0o111
        except OSError:
            data, runnable = b"<unreadable>", 0
        file_sha = hashlib.sha256(data).hexdigest()
        hasher.update(
            b"file\x00"
            + rel.encode("utf-8")
            + b"\x00"
            + (b"x" if runnable else b"-")
            + str(len(data)).encode("ascii")
            + b"\x00"
            + file_sha.encode("ascii")
            + b"\x00"
        )
    return hasher.hexdigest()


def _git_state(root: Path) -> str:
    """Commit and index state: gates such as ``git diff`` or ``sf check`` read them."""
    if not (root / ".git").exists():
        return ""
    state = []
    for args in (["rev-parse", "HEAD"], ["status", "--porcelain=v2", "--untracked-files=no"]):
        proc = subprocess.run(["git", "--no-optional-locks", *args], cwd=str(root), capture_output=True)
        state.append(f"{proc.returncode}:{hashlib.sha256(proc.stdout).hexdigest()}")
    return " ".join(state)


def _gate_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """What the gate will see. ``None`` means it inherits this process's environment."""
    seen = {str(k): str(v) for k, v in (os.environ if env is None else env).items() if str(k) not in _SHELL_ENV}
    if _KEY_ENV in seen:
        seen[_KEY_ENV] = "set"  # the HMAC on each entry already ties it to the key's value
    return seen


def gate_cache_key(
    worktree_path: Path,
    gate_name: str,
    command: str,
    env: Mapping[str, str] | None = None,
    policy: str = "",
) -> tuple[str, str]:
    """Return ``(action_cache_key, tree_digest)`` for a deterministic gate run."""
    tree_sha = worktree_tree_digest(worktree_path)
    key = action_key(
        inputs={
            "tree_sha256": tree_sha,
            "git_state": _git_state(Path(worktree_path)),
            "gate_name": gate_name,
            "policy": policy,
        },
        command=command,
        env=_gate_env(env),
        tool_version=f"python-{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    return key, tree_sha


def _seal(signer: HmacKey, entry: Sha256Hex, data: bytes) -> str:
    return signer.sign(b"gate-cache\x00" + entry.encode("ascii") + b"\x00" + data)


def run_gate_cached(
    name: str,
    command: str,
    cwd: Path,
    *,
    cache_dir: Path,
    timeout_s: int = 180,
    env: dict[str, str] | None = None,
    runner_fn: Callable[[str, str, Path, int, dict[str, str] | None], GateResult],
    cache_stats_out: dict[str, int] | None = None,
    policy: str = "",
) -> tuple[GateResult, bool]:
    """Execute ``runner_fn`` backed by content-addressed ``ActionCache`` with TOCTOU guard.

    ``policy`` names how the gate is run (sandbox limits, for example), so that
    a pass earned under one policy is not reused under another.
    """
    if name in NEVER_CACHED:
        return runner_fn(name, command, cwd, timeout_s, env), False
    cache = ActionCache(cache_dir)
    signer = HmacKey.from_env(_KEY_ENV)
    key_before, tree_before = gate_cache_key(cwd, name, command, env=env, policy=policy)
    hit = cache.get(key_before)
    if hit is not None and signer is not None:
        if not hmac.compare_digest(str(hit.metadata.get("hmac_sha256", "")), _seal(signer, Sha256Hex(key_before), hit.data)):
            hit = None
    if hit is not None:
        try:
            payload = json.loads(hit.data.decode("utf-8"))
            if (
                isinstance(payload, dict)
                and payload.get("passed") is True
                and int(payload.get("exit_code", -1)) == 0
                and payload.get("name") == name
                and payload.get("command") == command
            ):
                if cache_stats_out is not None:
                    cache_stats_out["hits"] = cache_stats_out.get("hits", 0) + 1
                cached_res = GateResult.from_dict(payload)
                cached_res.duration_s = 0.0
                return cached_res, True
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            if cache_stats_out is not None:
                cache_stats_out["corruptions"] = cache_stats_out.get("corruptions", 0) + 1

    if cache_stats_out is not None:
        cache_stats_out["misses"] = cache_stats_out.get("misses", 0) + 1

    result = runner_fn(name, command, cwd, timeout_s, env)
    tree_after = worktree_tree_digest(cwd)
    if result.passed and result.exit_code == 0 and tree_after == tree_before:
        encoded = json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        metadata = {"gate": name, "tree_sha256": tree_before}
        if signer is not None:
            metadata["hmac_sha256"] = _seal(signer, Sha256Hex(key_before), encoded)
        cache.put(key_before, encoded, metadata=metadata)
        if cache_stats_out is not None:
            cache_stats_out["stored"] = cache_stats_out.get("stored", 0) + 1
    elif result.passed and tree_after != tree_before:
        if cache_stats_out is not None:
            cache_stats_out["toctou_skipped"] = cache_stats_out.get("toctou_skipped", 0) + 1
    return result, False
