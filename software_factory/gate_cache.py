"""Content-addressed deterministic gate cache built on ActionCache.

Avoids re-executing unchanged deterministic gates (lint, typecheck, test,
acceptance) across retries and multi-order runs while preserving strict
soundness:
- Keys hash the full content SHA-256 of every non-ignored file in the
  worktree (never mtimes), gate name, command string, deterministic safe
  environment variables, and interpreter version.
- Only passing gates (``passed=True`` and ``exit_code=0``) are cached.
- TOCTOU protection: if the worktree tree digest changes while the gate
  runs (side-effecting command), the result is returned but never cached.
- Every lookup verifies stored bytes against SHA-256 via ``ActionCache``;
  corrupt or tampered cache entries are automatically evicted and re-run.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from .action_cache import ActionCache, action_key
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
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
    }
)

_SAFE_CACHE_ENV_KEYS = frozenset(
    {
        "PATH",
        "PYTHONPATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "PYTHONHASHSEED",
        "VIRTUAL_ENV",
    }
)


def worktree_tree_digest(worktree_path: Path) -> str:
    """Compute a deterministic SHA-256 digest of all non-ignored file contents in ``worktree_path``."""
    root = Path(worktree_path).resolve()
    hasher = hashlib.sha256()
    entries: list[tuple[str, Path]] = []

    for path in sorted(root.rglob("*")):
        if any(part in SKIP_TREE_DIRS or part.endswith(".egg-info") for part in path.relative_to(root).parts):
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
        except OSError:
            data = b"<unreadable>"
        file_sha = hashlib.sha256(data).hexdigest()
        hasher.update(
            b"file\x00"
            + rel.encode("utf-8")
            + b"\x00"
            + str(len(data)).encode("ascii")
            + b"\x00"
            + file_sha.encode("ascii")
            + b"\x00"
        )
    return hasher.hexdigest()


def _cache_env_subset(env: Mapping[str, str] | None) -> dict[str, str]:
    if not env:
        return {}
    return {
        str(k): str(v)
        for k, v in env.items()
        if str(k) in _SAFE_CACHE_ENV_KEYS or str(k).startswith("SF_")
    }


def gate_cache_key(
    worktree_path: Path,
    gate_name: str,
    command: str,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Return ``(action_cache_key, tree_digest)`` for a deterministic gate run."""
    tree_sha = worktree_tree_digest(worktree_path)
    key = action_key(
        inputs={
            "tree_sha256": tree_sha,
            "gate_name": gate_name,
        },
        command=command,
        env=_cache_env_subset(env),
        tool_version=f"python-{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    return key, tree_sha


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
) -> tuple[GateResult, bool]:
    """Execute ``runner_fn`` backed by content-addressed ``ActionCache`` with TOCTOU guard."""
    cache = ActionCache(cache_dir)
    key_before, tree_before = gate_cache_key(cwd, name, command, env=env)
    hit = cache.get(key_before)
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
        cache.put(
            key_before,
            encoded,
            metadata={"gate": name, "tree_sha256": tree_before},
        )
        if cache_stats_out is not None:
            cache_stats_out["stored"] = cache_stats_out.get("stored", 0) + 1
    elif result.passed and tree_after != tree_before:
        if cache_stats_out is not None:
            cache_stats_out["toctou_skipped"] = cache_stats_out.get("toctou_skipped", 0) + 1
    return result, False
