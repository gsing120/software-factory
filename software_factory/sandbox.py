"""Rattle Sandbox: fast isolated execution lane with runtime effects contracts and signed receipts.

Kiri-inspired fast isolated execution for autonomous coder runs and verification
tasks, built strictly on the Python 3.11+ standard library (zero third-party
runtime dependencies):

1. **Worktree / Ephemeral Snapshot Isolation**:
   - Git repositories run in ephemeral detached git worktrees (or isolated file
     snapshots when ``use_worktree=False``) so host working trees are never mutated.
   - Pre-run and post-run SHA-256 workspace manifests deterministically prove
     every created, modified, and deleted file, reject symlink escapes, and
     enforce sealed-file integrity.
2. **Active Runtime Effects Guard + OS Limits**:
   - Default-deny ``EffectsContract`` enforced at runtime via injected
     ``sitecustomize.py`` + ``sys.addaudithook`` (network, filesystem, allowlist,
     sealed files) and structured violation logging.
   - Kernel resource limits via ``resource.setrlimit`` (``RLIMIT_CPU``,
     ``RLIMIT_FSIZE``, ``RLIMIT_NOFILE``, ``RLIMIT_DATA``, ``RLIMIT_AS``),
     process-group wall-clock kill on timeout, optional unprivileged Linux
     ``unshare -U -r -n`` network namespace isolation when available, and
     Rule-of-Two environment sanitization via ``software_factory.worktree.sanitized_env``.
3. **Kiri-Style Sub-Millisecond Execution (``WarmSandboxPool``)**:
   - Persistent isolated worker process over private ``os.pipe`` channels with
     irrevocable ``sys.addaudithook``, OS rlimits, sanitized env, optional netns,
     and isolated per-task workspace directories.
4. **Offline-Verifiable Receipts**:
   - Canonical SHA-256 (+ optional HMAC-SHA256) receipts verified in constant
     time via ``hmac.compare_digest``. Verdict core is written in Rattle
     (``rattle-sandbox/src/lib.rt``) and governed by ``contracts/rattle-sandbox.md``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import os
import resource
import select
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from .config import ModelProfile
from .context import estimate_tokens
from .models import TokenUsage, utc_now_iso
from .router import estimate_cost_usd
from .runners import RunnerResult, _extract_json_object
from .worktree import (
    SECRET_ENV_EXACT,
    SECRET_ENV_PREFIXES,
    SECRET_ENV_SUFFIXES,
    sanitized_env,
)

SCHEMA_VERSION = "1.0"
TOOL_NAME = "rattle-sandbox"

VALID_FS_MODES: tuple[str, ...] = ("none", "workspace", "allowlist")
VALID_NET_MODES: tuple[str, ...] = ("none", "localhost", "allow")
VALID_ENV_POLICIES: tuple[str, ...] = ("sanitized", "minimal")

PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "ftp_proxy",
    "no_proxy",
)

_MINIMAL_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "USER",
        "LOGNAME",
        "SHELL",
        "PYTHONPATH",
    }
)

_SKIP_SNAPSHOT_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".factory",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
    }
)

_MIN_RLIMIT_AS_MB = 64
_UNSHARE_CAP_CACHE: bool | None = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@dataclass(frozen=True)
class ResourceLimits:
    """OS resource limits and wall-clock timeout applied to sandboxed runs."""

    cpu_seconds: int = 30
    memory_mb: int = 512
    max_file_bytes: int = 10 * 1024 * 1024
    max_open_files: int = 256
    wall_timeout_s: float = 30.0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.cpu_seconds, int) or isinstance(self.cpu_seconds, bool) or self.cpu_seconds <= 0:
            errors.append(f"cpu_seconds must be a positive integer, got {self.cpu_seconds!r}")
        if not isinstance(self.memory_mb, int) or isinstance(self.memory_mb, bool) or self.memory_mb <= 0:
            errors.append(f"memory_mb must be a positive integer, got {self.memory_mb!r}")
        if not isinstance(self.max_file_bytes, int) or isinstance(self.max_file_bytes, bool) or self.max_file_bytes <= 0:
            errors.append(f"max_file_bytes must be a positive integer, got {self.max_file_bytes!r}")
        if not isinstance(self.max_open_files, int) or isinstance(self.max_open_files, bool) or self.max_open_files < 16:
            errors.append(f"max_open_files must be an integer >= 16, got {self.max_open_files!r}")
        if (
            not isinstance(self.wall_timeout_s, (int, float))
            or isinstance(self.wall_timeout_s, bool)
            or self.wall_timeout_s <= 0
        ):
            errors.append(f"wall_timeout_s must be positive, got {self.wall_timeout_s!r}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EffectsContract:
    """Default-deny runtime effects contract for a sandboxed execution."""

    filesystem: str = "workspace"
    network: str = "none"
    write_allowlist: tuple[str, ...] = ()
    sealed_files: tuple[str, ...] = ()
    env_policy: str = "sanitized"
    allow_subprocess: bool | None = None
    restrict_reads: bool = False

    @property
    def effective_allow_subprocess(self) -> bool:
        if self.allow_subprocess is not None:
            return bool(self.allow_subprocess)
        return self.network != "none"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.filesystem not in VALID_FS_MODES:
            errors.append(f"unknown filesystem mode {self.filesystem!r}; expected one of {VALID_FS_MODES}")
        if self.network not in VALID_NET_MODES:
            errors.append(f"unknown network mode {self.network!r}; expected one of {VALID_NET_MODES}")
        if self.env_policy not in VALID_ENV_POLICIES:
            errors.append(f"unknown env_policy {self.env_policy!r}; expected one of {VALID_ENV_POLICIES}")
        if self.allow_subprocess is not None and not isinstance(self.allow_subprocess, bool):
            errors.append(f"allow_subprocess must be a bool or None, got {self.allow_subprocess!r}")
        if not isinstance(self.restrict_reads, bool):
            errors.append(f"restrict_reads must be a bool, got {self.restrict_reads!r}")
        if self.filesystem == "allowlist" and not self.write_allowlist:
            errors.append("filesystem='allowlist' requires non-empty write_allowlist")
        for pat in self.write_allowlist:
            norm = pat.replace("\\", "/").strip()
            if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
                errors.append(f"unsafe write_allowlist pattern: {pat!r}")
        for rel in self.sealed_files:
            norm = rel.replace("\\", "/").strip()
            if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
                errors.append(f"unsafe sealed_files path: {rel!r}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "filesystem": self.filesystem,
            "network": self.network,
            "write_allowlist": list(self.write_allowlist),
            "sealed_files": list(self.sealed_files),
            "env_policy": self.env_policy,
            "allow_subprocess": self.effective_allow_subprocess,
            "restrict_reads": self.restrict_reads,
        }


SandboxPolicy = EffectsContract


@dataclass
class SandboxedRunnerResult(RunnerResult):
    """RunnerResult subtype carrying Rattle Sandbox proof metadata."""

    sandbox_verdict: str = "rejected"
    sandbox_receipt: dict[str, Any] = field(default_factory=dict)
    fs_effects: dict[str, Any] = field(default_factory=dict)
    effects_violations: list[dict[str, Any]] = field(default_factory=list)


def _probe_unshare_user_net() -> bool:
    global _UNSHARE_CAP_CACHE
    if _UNSHARE_CAP_CACHE is not None:
        return _UNSHARE_CAP_CACHE
    if not sys.platform.startswith("linux"):
        _UNSHARE_CAP_CACHE = False
        return False
    if shutil.which("unshare") is None:
        _UNSHARE_CAP_CACHE = False
        return False
    try:
        proc = subprocess.run(
            ["unshare", "-U", "-r", "-n", "true"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        _UNSHARE_CAP_CACHE = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _UNSHARE_CAP_CACHE = False
    return _UNSHARE_CAP_CACHE


def detect_isolation_capabilities() -> dict[str, Any]:
    """Report OS and Python isolation capabilities available on this host."""
    return {
        "rlimit": hasattr(resource, "setrlimit"),
        "audit_hook": hasattr(sys, "addaudithook"),
        "worktree": shutil.which("git") is not None,
        "sanitized_env": True,
        "unshare_user_net": _probe_unshare_user_net(),
        "platform": sys.platform,
    }


def _is_secret_env_key(key: str) -> bool:
    upper = key.upper()
    if upper in SECRET_ENV_EXACT:
        return True
    if any(upper.startswith(prefix) for prefix in SECRET_ENV_PREFIXES):
        return True
    if any(upper.endswith(suffix) for suffix in SECRET_ENV_SUFFIXES):
        return True
    return False


def build_sandbox_env(
    effects: EffectsContract,
    *,
    sandbox_tmp: Path,
    base_env: dict[str, str] | None = None,
    guard_dir: Path | None = None,
    guard_config_json: str = "",
    violation_log_path: Path | None = None,
) -> tuple[dict[str, str], list[str], bool]:
    """Construct a Rule-of-Two sanitized sandbox environment.

    Returns ``(clean_env, stripped_key_names, secrets_stripped_ok)``.
    """
    source = dict(os.environ if base_env is None else base_env)
    clean = sanitized_env(source)
    if effects.env_policy == "minimal":
        clean = {k: v for k, v in clean.items() if k in _MINIMAL_ENV_KEYS}

    if effects.network == "none":
        for proxy_key in PROXY_ENV_VARS:
            clean.pop(proxy_key, None)

    stripped_keys = sorted(set(source.keys()) - set(clean.keys()))

    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    clean["TMPDIR"] = str(sandbox_tmp)
    clean["TEMP"] = str(sandbox_tmp)
    clean["TMP"] = str(sandbox_tmp)
    clean["HOME"] = str(sandbox_tmp)

    if guard_dir is not None:
        existing_pp = clean.get("PYTHONPATH", "")
        clean["PYTHONPATH"] = (
            f"{guard_dir}{os.pathsep}{existing_pp}" if existing_pp else str(guard_dir)
        )
    if guard_config_json:
        clean["_SF_SANDBOX_GUARD_CONFIG"] = guard_config_json
    if violation_log_path is not None:
        clean["_SF_SANDBOX_VIOLATION_LOG"] = str(violation_log_path)

    secrets_stripped = not any(_is_secret_env_key(k) for k in clean)
    return clean, stripped_keys, secrets_stripped


def _set_one_rlimit(res_id: int, requested: int) -> tuple[int, int] | None:
    try:
        _soft, hard = resource.getrlimit(res_id)
    except (ValueError, OSError):
        return None
    if hard == resource.RLIM_INFINITY:
        bounded = requested
    else:
        bounded = min(requested, hard)
    try:
        resource.setrlimit(res_id, (bounded, bounded))
        return (bounded, bounded)
    except (ValueError, OSError):
        try:
            resource.setrlimit(res_id, (bounded, hard))
            return (bounded, hard)
        except (ValueError, OSError):
            return None


def _apply_rlimits(limits: ResourceLimits, *, cpu_override_s: int | None = None) -> dict[str, list[int]]:
    """Apply OS resource limits inside a child process before exec or worker loop."""
    applied: dict[str, list[int]] = {}
    cpu_val = limits.cpu_seconds if cpu_override_s is None else cpu_override_s
    spec: list[tuple[str, str, int]] = [
        ("cpu", "RLIMIT_CPU", cpu_val),
        ("fsize", "RLIMIT_FSIZE", limits.max_file_bytes),
        ("nofile", "RLIMIT_NOFILE", limits.max_open_files),
        ("data", "RLIMIT_DATA", limits.memory_mb * 1024 * 1024),
        ("as", "RLIMIT_AS", max(limits.memory_mb, _MIN_RLIMIT_AS_MB) * 1024 * 1024),
    ]
    for label, attr, value in spec:
        res_id = getattr(resource, attr, None)
        if res_id is None:
            continue
        pair = _set_one_rlimit(res_id, value)
        if pair is not None:
            applied[label] = [pair[0], pair[1]]
    return applied


def _planned_rlimits(limits: ResourceLimits) -> dict[str, int]:
    return {
        "cpu_seconds": limits.cpu_seconds,
        "fsize_bytes": limits.max_file_bytes,
        "nofile": limits.max_open_files,
        "data_bytes": limits.memory_mb * 1024 * 1024,
        "as_bytes": max(limits.memory_mb, _MIN_RLIMIT_AS_MB) * 1024 * 1024,
    }


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _matches_allowlist(rel_posix: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        norm_pat = pat.replace("\\", "/").strip()
        if not norm_pat:
            continue
        if fnmatch.fnmatch(rel_posix, norm_pat):
            return True
        if PurePosixPath(rel_posix).match(norm_pat):
            return True
    return False


def _snapshot_manifest(root: Path) -> dict[str, dict[str, Any]]:
    """Capture deterministic SHA-256 manifest of files and symlinks in ``root``."""
    resolved_root = Path(root).resolve()
    manifest: dict[str, dict[str, Any]] = {}
    if not resolved_root.exists():
        return manifest

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_SNAPSHOT_DIRS)
        cur = Path(dirpath)
        for name in sorted(filenames):
            full = cur / name
            rel = full.relative_to(resolved_root).as_posix()
            if full.is_symlink():
                try:
                    raw_target = os.readlink(full)
                    resolved_target = full.resolve()
                    escapes = not _is_within(resolved_target, resolved_root)
                except OSError:
                    raw_target = ""
                    resolved_target = full
                    escapes = True
                manifest[rel] = {
                    "type": "symlink",
                    "target": raw_target,
                    "resolved": str(resolved_target),
                    "escapes_root": escapes,
                }
            elif full.is_file():
                try:
                    data = full.read_bytes()
                except OSError as exc:
                    manifest[rel] = {
                        "type": "unreadable",
                        "error": str(exc),
                    }
                    continue
                manifest[rel] = {
                    "type": "file",
                    "sha256": _sha256_bytes(data),
                    "size": len(data),
                }
        for dname in list(dirnames):
            dfull = cur / dname
            if dfull.is_symlink():
                rel = dfull.relative_to(resolved_root).as_posix()
                try:
                    raw_target = os.readlink(dfull)
                    resolved_target = dfull.resolve()
                    escapes = not _is_within(resolved_target, resolved_root)
                except OSError:
                    raw_target = ""
                    resolved_target = dfull
                    escapes = True
                manifest[rel] = {
                    "type": "symlink",
                    "target": raw_target,
                    "resolved": str(resolved_target),
                    "escapes_root": escapes,
                }
                dirnames.remove(dname)
    return manifest


def _snapshot_sealed(root: Path, sealed_files: Sequence[str]) -> dict[str, str]:
    base = Path(root).resolve()
    hashes: dict[str, str] = {}
    for rel in sealed_files:
        norm = rel.replace("\\", "/").strip()
        if not norm:
            continue
        target = (base / norm).resolve()
        if not _is_within(target, base):
            continue
        if target.is_file() and not target.is_symlink():
            hashes[norm] = _sha256_bytes(target.read_bytes())
        else:
            hashes[norm] = "__MISSING__"
    return hashes


def _verify_sealed(root: Path, before: dict[str, str]) -> list[str]:
    base = Path(root).resolve()
    tampered: list[str] = []
    for norm, expected in sorted(before.items()):
        target = base / norm
        if target.is_symlink():
            tampered.append(norm)
            continue
        resolved = target.resolve()
        if not _is_within(resolved, base):
            tampered.append(norm)
            continue
        if not resolved.is_file():
            if expected != "__MISSING__":
                tampered.append(norm)
            continue
        actual = _sha256_bytes(resolved.read_bytes())
        if actual != expected:
            tampered.append(norm)
    return tampered


def _diff_manifests(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    *,
    effects: EffectsContract,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare pre/post workspace manifests and detect FS contract violations."""
    created: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    symlink_escapes: list[str] = []
    violations: list[dict[str, Any]] = []

    all_paths = sorted(set(before.keys()) | set(after.keys()))
    for rel in all_paths:
        b = before.get(rel)
        a = after.get(rel)
        if a is not None and a.get("type") == "symlink" and a.get("escapes_root"):
            symlink_escapes.append(rel)
            violations.append(
                {
                    "category": "filesystem",
                    "event": "symlink_escape",
                    "detail": f"symlink {rel!r} resolves outside sandbox root",
                }
            )
        if b is None and a is not None:
            entry = {"path": rel, "sha256": a.get("sha256", ""), "type": a.get("type", "file")}
            created.append(entry)
        elif b is not None and a is None:
            entry = {"path": rel, "before_sha256": b.get("sha256", ""), "type": b.get("type", "file")}
            deleted.append(entry)
        elif b is not None and a is not None and b != a:
            entry = {
                "path": rel,
                "before_sha256": b.get("sha256", ""),
                "after_sha256": a.get("sha256", ""),
                "type": a.get("type", "file"),
            }
            modified.append(entry)

    mutated_paths = [e["path"] for e in created] + [e["path"] for e in modified] + [e["path"] for e in deleted]
    if effects.filesystem == "none":
        for rel in mutated_paths:
            violations.append(
                {
                    "category": "filesystem",
                    "event": "readonly_mutation",
                    "detail": f"mutation of {rel!r} forbidden under filesystem='none'",
                }
            )
    elif effects.filesystem == "allowlist":
        for rel in mutated_paths:
            if not _matches_allowlist(rel, effects.write_allowlist):
                violations.append(
                    {
                        "category": "filesystem",
                        "event": "allowlist_violation",
                        "detail": f"mutation of {rel!r} not matched by write_allowlist",
                    }
                )

    fs_effects = {
        "created": created,
        "modified": modified,
        "deleted": deleted,
        "symlink_escapes": symlink_escapes,
    }
    return fs_effects, violations


def _is_git_repo(repo: Path) -> bool:
    if shutil.which("git") is None:
        return False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if res.returncode != 0 or res.stdout.strip() != "true":
            return False
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return head.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _copy_repo_snapshot(src: Path, dst: Path) -> None:
    """Copy regular files from ``src`` into isolated ``dst`` without hardlinks."""
    src_root = src.resolve()
    dst_root = dst.resolve()
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_SNAPSHOT_DIRS]
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            src_file = cur / name
            if src_file.is_symlink():
                try:
                    resolved = src_file.resolve()
                except OSError:
                    resolved = None
                if resolved is None or not _is_within(resolved, src_root) or not resolved.is_file():
                    continue
                shutil.copy2(resolved, target_dir / name)
            elif src_file.is_file():
                shutil.copy2(src_file, target_dir / name)


@dataclass
class _IsolatedWorkspace:
    path: Path
    mode: str  # "git-worktree" | "ephemeral-snapshot" | "ephemeral" | "in-place"
    repo_root: Path | None
    temp_parent: Path | None
    keep: bool = False

    def cleanup(self) -> bool:
        if self.keep or self.mode == "in-place":
            return False
        if self.mode == "git-worktree" and self.repo_root is not None:
            try:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(self.path)],
                    cwd=str(self.repo_root),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=str(self.repo_root),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
            except (OSError, subprocess.SubprocessError):
                shutil.rmtree(self.path, ignore_errors=True)
        if self.temp_parent is not None and self.temp_parent.exists():
            shutil.rmtree(self.temp_parent, ignore_errors=True)
        elif self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
        return True


def _prepare_isolated_workspace(
    repo: Path | None,
    *,
    use_worktree: bool,
    keep_worktree: bool,
    in_place: bool = False,
) -> _IsolatedWorkspace:
    if repo is None:
        tmp = Path(tempfile.mkdtemp(prefix="sf-sandbox-ws-")).resolve()
        return _IsolatedWorkspace(path=tmp, mode="ephemeral", repo_root=None, temp_parent=tmp, keep=keep_worktree)

    repo_root = Path(repo).resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Sandbox repository path does not exist: {repo_root}")

    if in_place:
        return _IsolatedWorkspace(path=repo_root, mode="in-place", repo_root=repo_root, temp_parent=None, keep=True)

    if use_worktree and _is_git_repo(repo_root):
        parent = Path(tempfile.mkdtemp(prefix="sf-sandbox-wt-")).resolve()
        wt_path = parent / "worktree"
        res = subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_path), "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        if res.returncode == 0 and wt_path.is_dir():
            return _IsolatedWorkspace(
                path=wt_path.resolve(),
                mode="git-worktree",
                repo_root=repo_root,
                temp_parent=parent,
                keep=keep_worktree,
            )
        shutil.rmtree(parent, ignore_errors=True)

    snap_parent = Path(tempfile.mkdtemp(prefix="sf-sandbox-snap-")).resolve()
    snap_ws = snap_parent / "workspace"
    snap_ws.mkdir(parents=True, exist_ok=True)
    _copy_repo_snapshot(repo_root, snap_ws)
    return _IsolatedWorkspace(
        path=snap_ws.resolve(),
        mode="ephemeral-snapshot",
        repo_root=repo_root,
        temp_parent=snap_parent,
        keep=keep_worktree,
    )


_SITECUSTOMIZE_SOURCE = '''"""Rattle Sandbox runtime effects guard injected via PYTHONPATH."""
from __future__ import annotations

import fnmatch
import json
import os
import sys
from pathlib import PurePosixPath
from urllib.parse import urlparse


def _install_rattle_sandbox_guard() -> None:
    raw_cfg = os.environ.pop("_SF_SANDBOX_GUARD_CONFIG", "")
    log_path = os.environ.pop("_SF_SANDBOX_VIOLATION_LOG", "")
    if not raw_cfg:
        return

    cfg = json.loads(raw_cfg)
    fs_mode = str(cfg.get("filesystem", "workspace"))
    net_mode = str(cfg.get("network", "none"))
    allow_subprocess = bool(cfg.get("allow_subprocess", net_mode != "none"))
    restrict_reads = bool(cfg.get("restrict_reads", False))
    sandbox_root = os.path.realpath(str(cfg.get("sandbox_root", "")))
    sandbox_tmp = os.path.realpath(str(cfg.get("sandbox_tmp", "")))
    guard_dir = os.path.realpath(str(cfg.get("guard_dir", "")))
    allowlist = tuple(str(p) for p in cfg.get("write_allowlist", ()))
    sealed = frozenset(str(p).replace("\\\\", "/").strip() for p in cfg.get("sealed_files", ()))

    stdlib_roots: tuple[str, ...] = tuple(
        dict.fromkeys(
            os.path.realpath(p)
            for p in (
                sys.prefix,
                sys.base_prefix,
                sys.exec_prefix,
                sys.base_exec_prefix,
                os.path.dirname(os.__file__),
                "/usr/lib",
                "/usr/local/lib",
                "/lib",
                "/lib64",
                "/usr/share/zoneinfo",
                "/etc/ld.so.cache",
                "/dev/null",
                "/dev/urandom",
                "/dev/random",
                "/proc/self",
            )
            if p
        )
    )
    sensitive_exact = frozenset({"/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/passwd"})
    sensitive_parts = (".ssh", ".aws", ".gnupg", ".kube", ".netrc", ".git-credentials")

    log_fd = -1
    if log_path:
        try:
            log_fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        except OSError:
            log_fd = -1

    write_flag_mask = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_TRUNC", 512)
        | getattr(os, "O_APPEND", 1024)
    )
    localhost_hosts = {"127.0.0.1", "::1", "localhost", ""}

    def _record(category: str, event: str, detail: str) -> None:
        if log_fd >= 0:
            line = json.dumps({"category": category, "event": event, "detail": detail}) + "\\n"
            try:
                os.write(log_fd, line.encode("utf-8"))
            except OSError:
                return

    def _is_localhost(host: object) -> bool:
        if host is None:
            return True
        text = str(host).strip().lower()
        return text in localhost_hosts or text.startswith("127.")

    def _is_within(path: str, root: str) -> bool:
        if not root:
            return False
        return path == root or path.startswith(root + os.sep)

    def _matches_allowlist(rel_posix: str) -> bool:
        for pat in allowlist:
            if fnmatch.fnmatch(rel_posix, pat) or PurePosixPath(rel_posix).match(pat):
                return True
        return False

    def _check_write_path(raw_path: object, event: str) -> None:
        if isinstance(raw_path, int):
            return
        try:
            path_str = os.fsdecode(raw_path)
        except TypeError:
            return
        if not path_str:
            return
        resolved = os.path.realpath(os.path.abspath(path_str))
        if resolved == os.path.realpath(os.devnull):
            return
        if guard_dir and _is_within(resolved, guard_dir):
            _record("filesystem", event, f"write to guard directory denied: {path_str}")
            raise PermissionError("rattle-sandbox: filesystem write to guard directory denied")
        if fs_mode == "none":
            _record("filesystem", event, f"write denied under filesystem='none': {path_str}")
            raise PermissionError("rattle-sandbox: filesystem write denied by contract (filesystem=none)")
        in_root = _is_within(resolved, sandbox_root)
        in_tmp = _is_within(resolved, sandbox_tmp)
        if in_root:
            rel_posix = os.path.relpath(resolved, sandbox_root).replace(os.sep, "/")
            if rel_posix in sealed:
                _record("sealed", event, f"sealed file mutation denied: {rel_posix}")
                raise PermissionError(f"rattle-sandbox: sealed file {rel_posix!r} is read-only")
            if fs_mode == "allowlist" and not _matches_allowlist(rel_posix):
                _record("filesystem", event, f"write outside allowlist denied: {rel_posix}")
                raise PermissionError(f"rattle-sandbox: write to {rel_posix!r} denied by allowlist")
            return
        if in_tmp:
            return
        _record("filesystem", event, f"write outside workspace denied: {path_str} -> {resolved}")
        raise PermissionError("rattle-sandbox: filesystem write outside workspace denied by contract")

    def _is_sensitive_path(resolved: str, raw_str: str) -> bool:
        if resolved in sensitive_exact or raw_str in sensitive_exact:
            return True
        norm_res = resolved.replace("\\\\", "/")
        norm_raw = raw_str.replace("\\\\", "/")
        for candidate in (norm_res, norm_raw):
            parts = [seg for seg in candidate.split("/") if seg]
            if any(part in sensitive_parts for part in parts):
                return True
        return False

    def _check_read_path(raw_path: object, event: str) -> None:
        if isinstance(raw_path, int) or raw_path is None:
            return
        try:
            path_str = os.fsdecode(raw_path)
        except TypeError:
            return
        if not path_str:
            return
        resolved = os.path.realpath(os.path.abspath(path_str))
        if _is_sensitive_path(resolved, path_str):
            _record("filesystem", event, f"sensitive host read denied: {path_str}")
            raise PermissionError("rattle-sandbox: sensitive host read denied by contract")
        if _is_within(resolved, sandbox_root) or _is_within(resolved, sandbox_tmp):
            return
        if guard_dir and _is_within(resolved, guard_dir):
            return
        for allowed_root in stdlib_roots:
            if _is_within(resolved, allowed_root):
                return
        _record("filesystem", event, f"host read outside sandbox denied: {path_str} -> {resolved}")
        raise PermissionError("rattle-sandbox: host read outside sandbox denied by contract")

    def _audit_hook(event: str, args: tuple[object, ...]) -> None:
        if not allow_subprocess:
            if (
                event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec")
                or event.startswith("os.exec")
                or event.startswith("os.spawn")
            ):
                _record("process", event, f"subprocess/exec denied by contract: {event}")
                raise PermissionError(f"rattle-sandbox: subprocess/exec ({event}) denied by contract")

        if net_mode != "allow":
            if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg"):
                addr = args[1] if len(args) > 1 else None
                if net_mode == "none":
                    _record("network", event, f"network call denied: {addr!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
                host = addr[0] if isinstance(addr, tuple) and addr else None
                if isinstance(addr, tuple) and not _is_localhost(host):
                    _record("network", event, f"non-localhost network call denied: {addr!r}")
                    raise PermissionError("rattle-sandbox: non-localhost network effect denied by contract")
            elif event == "socket.getaddrinfo":
                host = args[0] if args else None
                if net_mode == "none":
                    _record("network", event, f"DNS/network lookup denied: {host!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
                if not _is_localhost(host):
                    _record("network", event, f"non-localhost lookup denied: {host!r}")
                    raise PermissionError("rattle-sandbox: non-localhost network effect denied by contract")
            elif event in ("http.client.connect", "ftplib.connect", "smtplib.connect"):
                host = args[1] if len(args) > 1 else None
                if net_mode == "none" or not _is_localhost(host):
                    _record("network", event, f"outbound client connect denied: {host!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
            elif event == "urllib.Request":
                url = str(args[0]) if args else ""
                parsed = urlparse(url)
                if parsed.scheme.lower() not in ("file", "data"):
                    if net_mode == "none" or not _is_localhost(parsed.hostname):
                        _record("network", event, f"outbound urllib request denied: {url}")
                        raise PermissionError("rattle-sandbox: network effect denied by contract")

        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else None
            flags_arg = args[2] if len(args) > 2 else 0
            is_write = False
            if isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                is_write = True
            elif isinstance(flags_arg, int) and bool(flags_arg & write_flag_mask):
                is_write = True
            if is_write:
                _check_write_path(path_arg, event)
            elif restrict_reads:
                _check_read_path(path_arg, event)
        elif restrict_reads and event in ("os.listdir", "os.scandir"):
            if args and args[0] is not None:
                _check_read_path(args[0], event)
        elif event in ("os.remove", "os.unlink", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod"):
            if args:
                dir_fd = args[-1] if len(args) >= 2 and event != "os.truncate" else -1
                if isinstance(dir_fd, int) and dir_fd >= 0:
                    _record("filesystem", event, "dir_fd filesystem mutation denied")
                    raise PermissionError("rattle-sandbox: dir_fd filesystem mutation denied by contract")
                _check_write_path(args[0], event)
        elif event == "os.rename":
            if len(args) >= 2:
                _check_write_path(args[0], event)
                _check_write_path(args[1], event)
        elif event in ("os.link", "os.symlink"):
            if len(args) >= 2:
                _check_write_path(args[1], event)
                if event == "os.symlink" and not isinstance(args[0], int) and not isinstance(args[1], int):
                    src_s = os.fsdecode(args[0])
                    dst_s = os.fsdecode(args[1])
                    base_dir = os.path.dirname(os.path.abspath(dst_s))
                    target_res = os.path.realpath(os.path.join(base_dir, src_s))
                    if not (_is_within(target_res, sandbox_root) or _is_within(target_res, sandbox_tmp)):
                        _record("filesystem", event, f"symlink escape denied: {dst_s} -> {target_res}")
                        raise PermissionError("rattle-sandbox: symlink escape outside workspace denied")
        elif event == "shutil.rmtree":
            if args:
                _check_write_path(args[0], event)
        elif event in ("shutil.copyfile", "shutil.copymode"):
            if len(args) >= 2:
                _check_write_path(args[1], event)

    sys.addaudithook(_audit_hook)


_install_rattle_sandbox_guard()
'''


def _read_violation_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    violations: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                violations.append(obj)
        except json.JSONDecodeError:
            violations.append({"category": "runtime", "event": "parse_error", "detail": line[:200]})
    return violations


def build_sandbox_receipt(
    payload: dict[str, Any],
    *,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Build a canonical offline-verifiable SHA-256 (+ optional HMAC-SHA256) receipt."""
    key = os.environ.get("SF_RECEIPT_KEY", "") if signing_key is None else signing_key
    canonical = _canonical_json_bytes(payload)
    digest = _sha256_bytes(canonical)
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "generated_at": utc_now_iso(),
        "payload": payload,
        "payload_sha256": digest,
    }
    if key:
        receipt["signature_hmac_sha256"] = hmac.new(
            key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    return receipt


def verify_sandbox_receipt(
    receipt: dict[str, Any],
    *,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a sandbox receipt completely offline using constant-time digests."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt must be a dict"]
    payload = receipt.get("payload")
    expected_sha = receipt.get("payload_sha256")
    if not isinstance(payload, dict):
        return False, ["missing or invalid payload dict"]
    if not isinstance(expected_sha, str) or not expected_sha:
        return False, ["missing payload_sha256"]

    canonical = _canonical_json_bytes(payload)
    actual_sha = _sha256_bytes(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}")

    present_sig = receipt.get("signature_hmac_sha256", "")
    if signing_key:
        if not isinstance(present_sig, str) or not present_sig:
            errors.append("missing signature_hmac_sha256 for provided signing key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


def evaluate_sandbox_verdict(
    *,
    exit_code: int,
    timed_out: bool,
    effects_violations: Sequence[dict[str, Any]],
    sealed_violations: Sequence[str],
    secrets_stripped: bool,
    receipt_verified: bool,
) -> tuple[str, list[str]]:
    """Mirror ``rattle-sandbox/src/lib.rt::sandbox_run_is_win`` verdict logic."""
    reasons: list[str] = []
    if timed_out:
        reasons.append("execution exceeded wall_timeout_s")
    if exit_code != 0:
        reasons.append(f"non-zero exit_code={exit_code}")
    if effects_violations:
        reasons.append(f"{len(effects_violations)} effects violation(s) detected")
    if sealed_violations:
        reasons.append(f"sealed file tamper detected: {', '.join(sealed_violations)}")
    if not secrets_stripped:
        reasons.append("secret environment variables were not stripped")
    if not receipt_verified:
        reasons.append("sandbox receipt failed verification")

    is_win = (
        exit_code == 0
        and not timed_out
        and len(effects_violations) == 0
        and len(sealed_violations) == 0
        and secrets_stripped
        and receipt_verified
    )
    return ("win" if is_win else "rejected"), reasons


def run_in_sandbox(
    command: str | Sequence[str],
    *,
    repo: Path | None = None,
    limits: ResourceLimits | None = None,
    effects: EffectsContract | None = None,
    use_worktree: bool = True,
    keep_worktree: bool = False,
    env: dict[str, str] | None = None,
    stdin_text: str = "",
    receipt_key: str | None = None,
    in_place: bool = False,
    use_netns: bool = True,
) -> dict[str, Any]:
    """Execute a command inside an isolated workspace with effects enforcement and signed receipt."""
    eff_limits = limits or ResourceLimits()
    eff_contract = effects or EffectsContract()
    caps = detect_isolation_capabilities()
    run_id = f"sbx-{uuid.uuid4().hex[:12]}"

    validation_errors = eff_limits.validate() + eff_contract.validate()
    if isinstance(command, str):
        if not command.strip():
            validation_errors.append("command string must be non-empty")
    else:
        if not list(command):
            validation_errors.append("command sequence must be non-empty")

    if validation_errors:
        violations = [{"category": "contract", "event": "validation", "detail": msg} for msg in validation_errors]
        payload = {
            "run_id": run_id,
            "command": command if isinstance(command, str) else list(command),
            "exit_code": -1,
            "timed_out": False,
            "duration_ms": 0.0,
            "stdout_sha256": _sha256_bytes(b""),
            "stderr_sha256": _sha256_bytes(b""),
            "limits": eff_limits.to_dict(),
            "effects_contract": eff_contract.to_dict(),
            "secrets_stripped": True,
            "fs_effects": {"created": [], "modified": [], "deleted": [], "symlink_escapes": []},
            "effects_violations_count": len(violations),
            "sealed_violations": [],
            "verdict": "rejected",
        }
        receipt = build_sandbox_receipt(payload, signing_key=receipt_key)
        receipt_ok, _ = verify_sandbox_receipt(receipt, signing_key=receipt_key or "")
        return {
            "tool": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "verdict": "rejected",
            "reasons": validation_errors,
            "command": command if isinstance(command, str) else list(command),
            "exit_code": -1,
            "timed_out": False,
            "duration_ms": 0.0,
            "stdout": "",
            "stderr": "; ".join(validation_errors),
            "stdout_sha256": payload["stdout_sha256"],
            "stderr_sha256": payload["stderr_sha256"],
            "isolation": {
                "workspace_mode": "none",
                "workspace_path": "",
                "cleaned_up": True,
                "capabilities": caps,
                "netns_active": False,
                "planned_rlimits": _planned_rlimits(eff_limits),
            },
            "limits": eff_limits.to_dict(),
            "effects_contract": eff_contract.to_dict(),
            "secrets_stripped": True,
            "stripped_env_keys": [],
            "fs_effects": payload["fs_effects"],
            "effects_violations": violations,
            "sealed_violations": [],
            "receipt": receipt,
            "receipt_verified": receipt_ok,
        }

    workspace = _prepare_isolated_workspace(
        repo,
        use_worktree=use_worktree,
        keep_worktree=keep_worktree,
        in_place=in_place,
    )
    sandbox_tmp = Path(tempfile.mkdtemp(prefix="sf-sandbox-tmp-")).resolve()
    guard_dir = Path(tempfile.mkdtemp(prefix="sf-sandbox-guard-")).resolve()
    violation_log = guard_dir / "violations.jsonl"
    cleaned_up = False

    try:
        (guard_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SOURCE, encoding="utf-8")
        guard_config_json = json.dumps(
            {
                "filesystem": eff_contract.filesystem,
                "network": eff_contract.network,
                "allow_subprocess": eff_contract.effective_allow_subprocess,
                "restrict_reads": eff_contract.restrict_reads,
                "sandbox_root": str(workspace.path),
                "sandbox_tmp": str(sandbox_tmp),
                "guard_dir": str(guard_dir),
                "write_allowlist": list(eff_contract.write_allowlist),
                "sealed_files": list(eff_contract.sealed_files),
            },
            separators=(",", ":"),
        )
        clean_env, stripped_keys, secrets_stripped = build_sandbox_env(
            eff_contract,
            sandbox_tmp=sandbox_tmp,
            base_env=env,
            guard_dir=guard_dir,
            guard_config_json=guard_config_json,
            violation_log_path=violation_log,
        )

        before_manifest = _snapshot_manifest(workspace.path)
        sealed_before = _snapshot_sealed(workspace.path, eff_contract.sealed_files)

        if isinstance(command, str):
            argv = ["/bin/sh", "-c", command]
        else:
            argv = [str(part) for part in command]

        netns_active = bool(use_netns and eff_contract.network == "none" and caps["unshare_user_net"])
        exec_argv = ["unshare", "-U", "-r", "-n", *argv] if netns_active else argv

        def _preexec() -> None:
            _apply_rlimits(eff_limits)

        start = time.perf_counter()
        timed_out = False
        stdout = ""
        stderr = ""
        exit_code = -1

        proc = subprocess.Popen(
            exec_argv,
            cwd=str(workspace.path),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=clean_env,
            start_new_session=True,
            preexec_fn=_preexec if caps["rlimit"] else None,
        )
        try:
            stdout, stderr = proc.communicate(input=stdin_text, timeout=eff_limits.wall_timeout_s)
            exit_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                proc.kill()
            try:
                out_tail, err_tail = proc.communicate(timeout=5.0)
                stdout = out_tail or ""
                stderr = (err_tail or "") + f"\nrattle-sandbox: timed out after {eff_limits.wall_timeout_s}s"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
                stderr = f"rattle-sandbox: timed out after {eff_limits.wall_timeout_s}s"

        duration_ms = round((time.perf_counter() - start) * 1000.0, 3)

        after_manifest = _snapshot_manifest(workspace.path)
        fs_effects, post_fs_violations = _diff_manifests(
            before_manifest,
            after_manifest,
            effects=eff_contract,
        )
        sealed_violations = _verify_sealed(workspace.path, sealed_before)
        runtime_violations = _read_violation_log(violation_log)
        effects_violations = runtime_violations + post_fs_violations

        stdout_sha = _sha256_bytes(stdout.encode("utf-8", errors="replace"))
        stderr_sha = _sha256_bytes(stderr.encode("utf-8", errors="replace"))

        provisional_verdict, provisional_reasons = evaluate_sandbox_verdict(
            exit_code=exit_code,
            timed_out=timed_out,
            effects_violations=effects_violations,
            sealed_violations=sealed_violations,
            secrets_stripped=secrets_stripped,
            receipt_verified=True,
        )

        payload = {
            "run_id": run_id,
            "command": command if isinstance(command, str) else list(command),
            "workspace_mode": workspace.mode,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
            "stdout_sha256": stdout_sha,
            "stderr_sha256": stderr_sha,
            "limits": eff_limits.to_dict(),
            "effects_contract": eff_contract.to_dict(),
            "secrets_stripped": secrets_stripped,
            "stripped_env_keys_count": len(stripped_keys),
            "fs_effects": fs_effects,
            "effects_violations_count": len(effects_violations),
            "sealed_violations": sealed_violations,
            "verdict": provisional_verdict,
        }
        receipt = build_sandbox_receipt(payload, signing_key=receipt_key)
        verify_key = os.environ.get("SF_RECEIPT_KEY", "") if receipt_key is None else receipt_key
        receipt_ok, receipt_errs = verify_sandbox_receipt(receipt, signing_key=verify_key)

        final_verdict, reasons = evaluate_sandbox_verdict(
            exit_code=exit_code,
            timed_out=timed_out,
            effects_violations=effects_violations,
            sealed_violations=sealed_violations,
            secrets_stripped=secrets_stripped,
            receipt_verified=receipt_ok,
        )
        if receipt_errs:
            reasons.extend(receipt_errs)
        if not reasons and provisional_reasons:
            reasons = provisional_reasons

        return {
            "tool": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "verdict": final_verdict,
            "reasons": reasons,
            "command": command if isinstance(command, str) else list(command),
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_sha256": stdout_sha,
            "stderr_sha256": stderr_sha,
            "isolation": {
                "workspace_mode": workspace.mode,
                "workspace_path": str(workspace.path),
                "cleaned_up": not keep_worktree and workspace.mode != "in-place",
                "capabilities": caps,
                "netns_active": netns_active,
                "planned_rlimits": _planned_rlimits(eff_limits),
            },
            "limits": eff_limits.to_dict(),
            "effects_contract": eff_contract.to_dict(),
            "secrets_stripped": secrets_stripped,
            "stripped_env_keys": stripped_keys,
            "fs_effects": fs_effects,
            "effects_violations": effects_violations,
            "sealed_violations": sealed_violations,
            "receipt": receipt,
            "receipt_verified": receipt_ok,
        }
    finally:
        cleaned_up = workspace.cleanup()
        shutil.rmtree(sandbox_tmp, ignore_errors=True)
        shutil.rmtree(guard_dir, ignore_errors=True)
        _ = cleaned_up


_WARM_WORKER_SOURCE = '''"""Persistent isolated worker process for WarmSandboxPool."""
from __future__ import annotations

import contextlib
import fnmatch
import importlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import PurePosixPath
from urllib.parse import urlparse


def _main() -> None:
    cmd_fd = int(sys.argv[1])
    resp_fd = int(sys.argv[2])
    pool_root = os.path.realpath(sys.argv[3])

    cmd_stream = os.fdopen(cmd_fd, "r", encoding="utf-8", buffering=1)
    resp_stream = os.fdopen(resp_fd, "w", encoding="utf-8", buffering=1)

    write_flag_mask = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_TRUNC", 512)
        | getattr(os, "O_APPEND", 1024)
    )
    localhost_hosts = {"127.0.0.1", "::1", "localhost", ""}
    stdlib_roots: tuple[str, ...] = tuple(
        dict.fromkeys(
            os.path.realpath(p)
            for p in (
                sys.prefix,
                sys.base_prefix,
                sys.exec_prefix,
                sys.base_exec_prefix,
                os.path.dirname(os.__file__),
                "/usr/lib",
                "/usr/local/lib",
                "/lib",
                "/lib64",
                "/usr/share/zoneinfo",
                "/etc/ld.so.cache",
                "/dev/null",
                "/dev/urandom",
                "/dev/random",
                "/proc/self",
            )
            if p
        )
    )
    sensitive_exact = frozenset({"/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/passwd"})
    sensitive_parts = (".ssh", ".aws", ".gnupg", ".kube", ".netrc", ".git-credentials")

    ctx: dict[str, object] = {
        "enabled": False,
        "fs_mode": "workspace",
        "net_mode": "none",
        "allow_subprocess": False,
        "restrict_reads": False,
        "sandbox_root": pool_root,
        "sandbox_tmp": pool_root,
        "allowlist": (),
        "sealed": frozenset(),
        "violations": [],
    }

    def _is_localhost(host: object) -> bool:
        if host is None:
            return True
        text = str(host).strip().lower()
        return text in localhost_hosts or text.startswith("127.")

    def _is_within(path: str, root: str) -> bool:
        return bool(root) and (path == root or path.startswith(root + os.sep))

    def _record(category: str, event: str, detail: str) -> None:
        v = ctx["violations"]
        if isinstance(v, list):
            v.append({"category": category, "event": event, "detail": detail})

    def _check_write_path(raw_path: object, event: str) -> None:
        if isinstance(raw_path, int):
            return
        try:
            path_str = os.fsdecode(raw_path)
        except TypeError:
            return
        if not path_str:
            return
        resolved = os.path.realpath(os.path.abspath(path_str))
        if resolved == os.path.realpath(os.devnull):
            return
        fs_mode = str(ctx["fs_mode"])
        sandbox_root = str(ctx["sandbox_root"])
        sandbox_tmp = str(ctx["sandbox_tmp"])
        if fs_mode == "none":
            _record("filesystem", event, f"write denied under filesystem='none': {path_str}")
            raise PermissionError("rattle-sandbox: filesystem write denied by contract (filesystem=none)")
        if _is_within(resolved, sandbox_root):
            rel_posix = os.path.relpath(resolved, sandbox_root).replace(os.sep, "/")
            sealed = ctx["sealed"]
            if isinstance(sealed, frozenset) and rel_posix in sealed:
                _record("sealed", event, f"sealed file mutation denied: {rel_posix}")
                raise PermissionError(f"rattle-sandbox: sealed file {rel_posix!r} is read-only")
            if fs_mode == "allowlist":
                allowlist = ctx["allowlist"]
                matched = False
                if isinstance(allowlist, tuple):
                    for pat in allowlist:
                        if fnmatch.fnmatch(rel_posix, pat) or PurePosixPath(rel_posix).match(pat):
                            matched = True
                            break
                if not matched:
                    _record("filesystem", event, f"write outside allowlist denied: {rel_posix}")
                    raise PermissionError(f"rattle-sandbox: write to {rel_posix!r} denied by allowlist")
            return
        if _is_within(resolved, sandbox_tmp):
            return
        _record("filesystem", event, f"write outside workspace denied: {path_str} -> {resolved}")
        raise PermissionError("rattle-sandbox: filesystem write outside workspace denied by contract")

    def _is_sensitive_path(resolved: str, raw_str: str) -> bool:
        if resolved in sensitive_exact or raw_str in sensitive_exact:
            return True
        norm_res = resolved.replace("\\\\", "/")
        norm_raw = raw_str.replace("\\\\", "/")
        for candidate in (norm_res, norm_raw):
            parts = [seg for seg in candidate.split("/") if seg]
            if any(part in sensitive_parts for part in parts):
                return True
        return False

    def _check_read_path(raw_path: object, event: str) -> None:
        if isinstance(raw_path, int) or raw_path is None:
            return
        try:
            path_str = os.fsdecode(raw_path)
        except TypeError:
            return
        if not path_str:
            return
        resolved = os.path.realpath(os.path.abspath(path_str))
        if _is_sensitive_path(resolved, path_str):
            _record("filesystem", event, f"sensitive host read denied: {path_str}")
            raise PermissionError("rattle-sandbox: sensitive host read denied by contract")
        if _is_within(resolved, str(ctx["sandbox_root"])) or _is_within(resolved, str(ctx["sandbox_tmp"])):
            return
        for allowed_root in stdlib_roots:
            if _is_within(resolved, allowed_root):
                return
        _record("filesystem", event, f"host read outside sandbox denied: {path_str} -> {resolved}")
        raise PermissionError("rattle-sandbox: host read outside sandbox denied by contract")

    def _audit_hook(event: str, args: tuple[object, ...]) -> None:
        if not ctx["enabled"]:
            return
        if not bool(ctx["allow_subprocess"]):
            if (
                event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec")
                or event.startswith("os.exec")
                or event.startswith("os.spawn")
            ):
                _record("process", event, f"subprocess/exec denied by contract: {event}")
                raise PermissionError(f"rattle-sandbox: subprocess/exec ({event}) denied by contract")
        net_mode = str(ctx["net_mode"])
        if net_mode != "allow":
            if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg"):
                addr = args[1] if len(args) > 1 else None
                if net_mode == "none":
                    _record("network", event, f"network call denied: {addr!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
                host = addr[0] if isinstance(addr, tuple) and addr else None
                if isinstance(addr, tuple) and not _is_localhost(host):
                    _record("network", event, f"non-localhost network call denied: {addr!r}")
                    raise PermissionError("rattle-sandbox: non-localhost network effect denied by contract")
            elif event == "socket.getaddrinfo":
                host = args[0] if args else None
                if net_mode == "none" or not _is_localhost(host):
                    _record("network", event, f"DNS/network lookup denied: {host!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
            elif event in ("http.client.connect", "ftplib.connect", "smtplib.connect"):
                host = args[1] if len(args) > 1 else None
                if net_mode == "none" or not _is_localhost(host):
                    _record("network", event, f"outbound client connect denied: {host!r}")
                    raise PermissionError("rattle-sandbox: network effect denied by contract")
            elif event == "urllib.Request":
                url = str(args[0]) if args else ""
                parsed = urlparse(url)
                if parsed.scheme.lower() not in ("file", "data"):
                    if net_mode == "none" or not _is_localhost(parsed.hostname):
                        _record("network", event, f"outbound urllib request denied: {url}")
                        raise PermissionError("rattle-sandbox: network effect denied by contract")

        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else None
            flags_arg = args[2] if len(args) > 2 else 0
            is_write = False
            if isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                is_write = True
            elif isinstance(flags_arg, int) and bool(flags_arg & write_flag_mask):
                is_write = True
            if is_write:
                _check_write_path(path_arg, event)
            elif bool(ctx["restrict_reads"]):
                _check_read_path(path_arg, event)
        elif bool(ctx["restrict_reads"]) and event in ("os.listdir", "os.scandir"):
            if args and args[0] is not None:
                _check_read_path(args[0], event)
        elif event in ("os.remove", "os.unlink", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod"):
            if args:
                dir_fd = args[-1] if len(args) >= 2 and event != "os.truncate" else -1
                if isinstance(dir_fd, int) and dir_fd >= 0:
                    _record("filesystem", event, "dir_fd filesystem mutation denied")
                    raise PermissionError("rattle-sandbox: dir_fd filesystem mutation denied by contract")
                _check_write_path(args[0], event)
        elif event == "os.rename":
            if len(args) >= 2:
                _check_write_path(args[0], event)
                _check_write_path(args[1], event)
        elif event in ("os.link", "os.symlink"):
            if len(args) >= 2:
                _check_write_path(args[1], event)
                if event == "os.symlink" and not isinstance(args[0], int) and not isinstance(args[1], int):
                    src_s = os.fsdecode(args[0])
                    dst_s = os.fsdecode(args[1])
                    base_dir = os.path.dirname(os.path.abspath(dst_s))
                    target_res = os.path.realpath(os.path.join(base_dir, src_s))
                    if not (_is_within(target_res, str(ctx["sandbox_root"])) or _is_within(target_res, str(ctx["sandbox_tmp"]))):
                        _record("filesystem", event, f"symlink escape denied: {dst_s} -> {target_res}")
                        raise PermissionError("rattle-sandbox: symlink escape outside workspace denied")
        elif event == "shutil.rmtree":
            if args:
                _check_write_path(args[0], event)
        elif event in ("shutil.copyfile", "shutil.copymode"):
            if len(args) >= 2:
                _check_write_path(args[1], event)

    sys.addaudithook(_audit_hook)

    base_env_snapshot = dict(os.environ)
    base_sys_path = list(sys.path)

    for raw_line in cmd_stream:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("op") == "shutdown":
            resp_stream.write(json.dumps({"ok": True, "shutdown": True}) + "\\n")
            resp_stream.flush()
            break

        workdir = os.path.realpath(str(req["workdir"]))
        tmp_dir = os.path.realpath(str(req["tmp_dir"]))
        code = str(req["code"])
        eff = req.get("effects", {})

        ctx["fs_mode"] = str(eff.get("filesystem", "workspace"))
        net_mode_val = str(eff.get("network", "none"))
        ctx["net_mode"] = net_mode_val
        ctx["allow_subprocess"] = bool(eff.get("allow_subprocess", net_mode_val != "none"))
        ctx["restrict_reads"] = bool(eff.get("restrict_reads", False))
        ctx["sandbox_root"] = workdir
        ctx["sandbox_tmp"] = tmp_dir
        ctx["allowlist"] = tuple(str(p) for p in eff.get("write_allowlist", ()))
        ctx["sealed"] = frozenset(str(p).replace("\\\\", "/").strip() for p in eff.get("sealed_files", ()))
        ctx["violations"] = []

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        exit_code = 0
        t0 = time.perf_counter()
        pre_modules = set(sys.modules.keys())

        try:
            os.chdir(workdir)
            sys.path[:] = [workdir, *base_sys_path]
            os.environ["TMPDIR"] = tmp_dir
            os.environ["TEMP"] = tmp_dir
            os.environ["TMP"] = tmp_dir
            os.environ["HOME"] = tmp_dir

            task_globals: dict[str, object] = {"__name__": "__main__", "__file__": os.path.join(workdir, "<sandbox>")}
            compiled = compile(code, "<sandbox>", "exec")
            ctx["enabled"] = True
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                exec(compiled, task_globals)
        except SystemExit as exc:
            if exc.code is None:
                exit_code = 0
            elif isinstance(exc.code, int):
                exit_code = exc.code
            else:
                exit_code = 1
                err_buf.write(str(exc.code) + "\\n")
        except BaseException:
            exit_code = 1
            err_buf.write(traceback.format_exc())
        finally:
            ctx["enabled"] = False
            stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
            for mod_name in list(sys.modules.keys()):
                if mod_name not in pre_modules:
                    mod_obj = sys.modules.get(mod_name)
                    mod_file = getattr(mod_obj, "__file__", None)
                    in_workdir = isinstance(mod_file, str) and _is_within(os.path.realpath(mod_file), workdir)
                    top_pkg = mod_name.split(".", 1)[0]
                    if in_workdir or top_pkg not in stdlib_names:
                        sys.modules.pop(mod_name, None)
            importlib.invalidate_caches()
            os.chdir(pool_root)
            sys.path[:] = base_sys_path
            os.environ.clear()
            os.environ.update(base_env_snapshot)

        exec_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        response = {
            "task_id": req.get("task_id", ""),
            "exit_code": int(exit_code),
            "stdout": out_buf.getvalue(),
            "stderr": err_buf.getvalue(),
            "violations": ctx["violations"],
            "exec_ms": exec_ms,
        }
        resp_stream.write(json.dumps(response) + "\\n")
        resp_stream.flush()


if __name__ == "__main__":
    _main()
'''


class WarmSandboxPool:
    """Kiri-style pre-warmed isolated Python worker pool with sub-millisecond dispatch.

    Keeps a sanitized, resource-limited persistent worker alive across tasks
    using private ``os.pipe`` control channels and an irrevocable
    ``sys.addaudithook`` enforcing the active ``EffectsContract`` per isolated
    task workspace.
    """

    def __init__(
        self,
        *,
        limits: ResourceLimits | None = None,
        effects: EffectsContract | None = None,
        base_env: dict[str, str] | None = None,
        receipt_key: str | None = None,
        use_netns: bool = True,
    ) -> None:
        self.limits = limits or ResourceLimits()
        self.effects = effects or EffectsContract()
        errors = self.limits.validate() + self.effects.validate()
        if errors:
            raise ValueError("; ".join(errors))

        self.receipt_key = receipt_key
        self.use_netns = use_netns
        self._caps = detect_isolation_capabilities()
        self._pool_root = Path(tempfile.mkdtemp(prefix="sf-sandbox-pool-")).resolve()
        self._workspaces_root = self._pool_root / "workspaces"
        self._tmp_root = self._pool_root / "tmp"
        self._workspaces_root.mkdir(parents=True, exist_ok=True)
        self._tmp_root.mkdir(parents=True, exist_ok=True)
        self._worker_script = self._pool_root / "worker.py"
        self._worker_script.write_text(_WARM_WORKER_SOURCE, encoding="utf-8")

        self._clean_env, self._stripped_keys, self._secrets_stripped = build_sandbox_env(
            self.effects,
            sandbox_tmp=self._tmp_root,
            base_env=base_env,
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._cmd_w_fd: int = -1
        self._resp_r_fd: int = -1
        self._resp_buf = bytearray()
        self._task_seq = 0
        self._closed = False
        self._netns_active = False
        self._last_close_error = ""
        self._spawn_worker()

    def _spawn_worker(self) -> None:
        self._terminate_worker()
        cmd_r, cmd_w = os.pipe()
        resp_r, resp_w = os.pipe()

        netns_active = bool(
            self.use_netns and self.effects.network == "none" and self._caps["unshare_user_net"]
        )
        self._netns_active = netns_active
        argv = [
            sys.executable,
            "-u",
            str(self._worker_script),
            str(cmd_r),
            str(resp_w),
            str(self._pool_root),
        ]
        if netns_active:
            argv = ["unshare", "-U", "-r", "-n", *argv]

        pool_cpu_s = max(self.limits.cpu_seconds * 4, 120)

        def _preexec() -> None:
            _apply_rlimits(self.limits, cpu_override_s=pool_cpu_s)

        try:
            self._proc = subprocess.Popen(
                argv,
                cwd=str(self._pool_root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=self._clean_env,
                pass_fds=(cmd_r, resp_w),
                start_new_session=True,
                preexec_fn=_preexec if self._caps["rlimit"] else None,
            )
        except BaseException:
            os.close(cmd_r)
            os.close(cmd_w)
            os.close(resp_r)
            os.close(resp_w)
            raise

        os.close(cmd_r)
        os.close(resp_w)
        self._cmd_w_fd = cmd_w
        self._resp_r_fd = resp_r
        self._resp_buf.clear()

    def _read_response_line(self, timeout_s: float) -> tuple[bool, str]:
        deadline = time.monotonic() + timeout_s
        while True:
            nl = self._resp_buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._resp_buf[:nl])
                del self._resp_buf[: nl + 1]
                return True, raw.decode("utf-8", errors="replace")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, ""
            ready, _, _ = select.select([self._resp_r_fd], [], [], remaining)
            if not ready:
                return False, ""
            chunk = os.read(self._resp_r_fd, 65536)
            if not chunk:
                return True, ""
            self._resp_buf.extend(chunk)

    def _terminate_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            if self._cmd_w_fd >= 0:
                try:
                    os.write(self._cmd_w_fd, (json.dumps({"op": "shutdown"}) + "\n").encode("utf-8"))
                except OSError as exc:
                    self._last_close_error = str(exc)
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    proc.kill()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if proc is not None and proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError as exc:
                self._last_close_error = str(exc)
        if self._cmd_w_fd >= 0:
            try:
                os.close(self._cmd_w_fd)
            except OSError as exc:
                self._last_close_error = str(exc)
            self._cmd_w_fd = -1
        if self._resp_r_fd >= 0:
            try:
                os.close(self._resp_r_fd)
            except OSError as exc:
                self._last_close_error = str(exc)
            self._resp_r_fd = -1
        self._resp_buf.clear()

    def run_python(
        self,
        code: str,
        *,
        seed_files: dict[str, str] | None = None,
        effects: EffectsContract | None = None,
        timeout_s: float | None = None,
        keep_workspace: bool = False,
    ) -> dict[str, Any]:
        """Dispatch a Python task in an isolated per-run workspace on the warm worker."""
        if self._closed:
            raise RuntimeError("WarmSandboxPool is already closed")

        eff = effects or self.effects
        eff_errors = eff.validate()
        if eff_errors:
            raise ValueError("; ".join(eff_errors))

        if self._proc is None or self._proc.poll() is not None:
            self._spawn_worker()

        self._task_seq += 1
        task_id = f"warm-{self._task_seq:04d}-{uuid.uuid4().hex[:6]}"
        task_ws = (self._workspaces_root / task_id).resolve()
        task_tmp = (self._tmp_root / task_id).resolve()
        task_ws.mkdir(parents=True, exist_ok=True)
        task_tmp.mkdir(parents=True, exist_ok=True)

        wall_timeout = self.limits.wall_timeout_s if timeout_s is None else timeout_s

        try:
            if seed_files:
                for rel, content in seed_files.items():
                    norm = rel.replace("\\", "/").strip()
                    if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
                        raise ValueError(f"unsafe seed file path: {rel!r}")
                    dst = (task_ws / norm).resolve()
                    if not _is_within(dst, task_ws):
                        raise ValueError(f"seed file escapes task workspace: {rel!r}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(content, encoding="utf-8")

            before_manifest = _snapshot_manifest(task_ws)
            sealed_before = _snapshot_sealed(task_ws, eff.sealed_files)

            req_line = (
                json.dumps(
                    {
                        "task_id": task_id,
                        "workdir": str(task_ws),
                        "tmp_dir": str(task_tmp),
                        "code": code,
                        "effects": eff.to_dict(),
                    }
                )
                + "\n"
            ).encode("utf-8")

            t0 = time.perf_counter()
            os.write(self._cmd_w_fd, req_line)
            got_reply, raw_line = self._read_response_line(wall_timeout)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 4)

            timed_out = False
            if not got_reply:
                timed_out = True
                exit_code = 124
                stdout = ""
                stderr = f"rattle-sandbox: warm worker task timed out after {wall_timeout}s"
                runtime_violations: list[dict[str, Any]] = []
                self._terminate_worker()
            elif not raw_line:
                exit_code = 1
                stdout = ""
                stderr = "rattle-sandbox: warm worker exited unexpectedly"
                runtime_violations = []
                self._terminate_worker()
            else:
                resp = json.loads(raw_line)
                exit_code = int(resp.get("exit_code", 1))
                stdout = str(resp.get("stdout", ""))
                stderr = str(resp.get("stderr", ""))
                runtime_violations = list(resp.get("violations", []))

            after_manifest = _snapshot_manifest(task_ws)
            fs_effects, post_fs_violations = _diff_manifests(before_manifest, after_manifest, effects=eff)
            sealed_violations = _verify_sealed(task_ws, sealed_before)
            effects_violations = runtime_violations + post_fs_violations

            stdout_sha = _sha256_bytes(stdout.encode("utf-8", errors="replace"))
            stderr_sha = _sha256_bytes(stderr.encode("utf-8", errors="replace"))

            provisional_verdict, _ = evaluate_sandbox_verdict(
                exit_code=exit_code,
                timed_out=timed_out,
                effects_violations=effects_violations,
                sealed_violations=sealed_violations,
                secrets_stripped=self._secrets_stripped,
                receipt_verified=True,
            )

            payload = {
                "run_id": task_id,
                "workspace_mode": "warm-pool-isolated",
                "exit_code": exit_code,
                "timed_out": timed_out,
                "duration_ms": duration_ms,
                "stdout_sha256": stdout_sha,
                "stderr_sha256": stderr_sha,
                "limits": self.limits.to_dict(),
                "effects_contract": eff.to_dict(),
                "secrets_stripped": self._secrets_stripped,
                "stripped_env_keys_count": len(self._stripped_keys),
                "fs_effects": fs_effects,
                "effects_violations_count": len(effects_violations),
                "sealed_violations": sealed_violations,
                "verdict": provisional_verdict,
            }
            receipt = build_sandbox_receipt(payload, signing_key=self.receipt_key)
            verify_key = os.environ.get("SF_RECEIPT_KEY", "") if self.receipt_key is None else self.receipt_key
            receipt_ok, receipt_errs = verify_sandbox_receipt(receipt, signing_key=verify_key)

            final_verdict, reasons = evaluate_sandbox_verdict(
                exit_code=exit_code,
                timed_out=timed_out,
                effects_violations=effects_violations,
                sealed_violations=sealed_violations,
                secrets_stripped=self._secrets_stripped,
                receipt_verified=receipt_ok,
            )
            if receipt_errs:
                reasons.extend(receipt_errs)

            return {
                "tool": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "run_id": task_id,
                "verdict": final_verdict,
                "reasons": reasons,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "duration_ms": duration_ms,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_sha256": stdout_sha,
                "stderr_sha256": stderr_sha,
                "isolation": {
                    "workspace_mode": "warm-pool-isolated",
                    "workspace_path": str(task_ws),
                    "cleaned_up": not keep_workspace,
                    "capabilities": self._caps,
                    "netns_active": self._netns_active,
                    "planned_rlimits": _planned_rlimits(self.limits),
                },
                "limits": self.limits.to_dict(),
                "effects_contract": eff.to_dict(),
                "secrets_stripped": self._secrets_stripped,
                "stripped_env_keys": list(self._stripped_keys),
                "fs_effects": fs_effects,
                "effects_violations": effects_violations,
                "sealed_violations": sealed_violations,
                "receipt": receipt,
                "receipt_verified": receipt_ok,
            }
        finally:
            if not keep_workspace:
                shutil.rmtree(task_ws, ignore_errors=True)
            shutil.rmtree(task_tmp, ignore_errors=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._terminate_worker()
        if self._pool_root.exists():
            shutil.rmtree(self._pool_root, ignore_errors=True)

    def __enter__(self) -> WarmSandboxPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class SandboxedCommandRunner:
    """AgentRunner adapter executing coder commands inside Rattle Sandbox.

    Accepts ``{model}``, ``{effort}``, and ``{workdir}`` placeholders just like
    ``CommandRunner``, executes inside ``run_in_sandbox(...)`` with active
    effects contracts, sanitized env, and resource limits, and returns a
    ``SandboxedRunnerResult`` carrying the signed sandbox receipt.
    """

    def __init__(
        self,
        template: str,
        *,
        limits: ResourceLimits | None = None,
        effects: EffectsContract | None = None,
        use_worktree: bool = True,
        keep_worktree: bool = False,
        in_place: bool = False,
        receipt_key: str | None = None,
    ) -> None:
        if not template.strip():
            raise ValueError("SandboxedCommandRunner requires a non-empty command template")
        self.template = template
        self.limits = limits or ResourceLimits()
        self.effects = effects or EffectsContract()
        self.use_worktree = use_worktree
        self.keep_worktree = keep_worktree
        self.in_place = in_place
        self.receipt_key = receipt_key
        self.last_receipt: dict[str, Any] | None = None
        self.last_sandbox_result: dict[str, Any] | None = None
        self.receipts: list[dict[str, Any]] = []

    def run(
        self,
        prompt: str,
        workdir: Path,
        profile: ModelProfile,
        json_schema: dict[str, Any] | None = None,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SandboxedRunnerResult:
        _ = json_schema
        formatted = self.template.format(
            model=profile.model_id,
            effort=profile.effort,
            workdir=str(workdir),
        )
        cmd = shlex.split(formatted)
        effective_limits = ResourceLimits(
            cpu_seconds=min(self.limits.cpu_seconds, max(1, int(timeout_s))),
            memory_mb=self.limits.memory_mb,
            max_file_bytes=self.limits.max_file_bytes,
            max_open_files=self.limits.max_open_files,
            wall_timeout_s=min(self.limits.wall_timeout_s, float(timeout_s)),
        )
        sbx = run_in_sandbox(
            cmd,
            repo=Path(workdir),
            limits=effective_limits,
            effects=self.effects,
            use_worktree=self.use_worktree,
            keep_worktree=self.keep_worktree,
            in_place=self.in_place,
            env=env,
            stdin_text=prompt,
            receipt_key=self.receipt_key,
        )
        self.last_sandbox_result = sbx
        self.last_receipt = sbx["receipt"]
        self.receipts.append(sbx["receipt"])
        if metadata is not None:
            metadata["sandbox_verdict"] = sbx["verdict"]
            metadata["sandbox_receipt"] = sbx["receipt"]

        stdout = sbx["stdout"]
        parsed = _extract_json_object(stdout)
        usage = TokenUsage(
            input_tokens=estimate_tokens(prompt),
            output_tokens=estimate_tokens(stdout),
        )
        usage.cost_usd = estimate_cost_usd(usage, profile)

        return SandboxedRunnerResult(
            ok=sbx["verdict"] == "win",
            output_text=stdout.strip(),
            parsed_json=parsed,
            usage=usage,
            exit_code=int(sbx["exit_code"]),
            duration_s=round(float(sbx["duration_ms"]) / 1000.0, 6),
            raw_stderr=sbx["stderr"],
            sandbox_verdict=sbx["verdict"],
            sandbox_receipt=sbx["receipt"],
            fs_effects=sbx["fs_effects"],
            effects_violations=sbx["effects_violations"],
        )


def rattle_sandbox_contract_text() -> str:
    return """# Contract: rattle-sandbox fast isolated execution lane

## Requires
- effects: fs (ephemeral git worktrees or isolated workspace snapshots only; host working tree is never mutated), process (rlimit-bounded child or warm worker), net (default-deny unless explicitly granted)
- Command or Python payload is non-empty and paired with validated ResourceLimits (positive cpu_seconds, memory_mb, max_file_bytes, wall_timeout_s; max_open_files >= 16).
- EffectsContract specifies a recognized filesystem mode (none, workspace, allowlist), network mode (none, localhost, allow), and env_policy (sanitized, minimal).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies.

## Ensures
- Every sandboxed execution strips write, cloud, and signing secrets from the child environment (Rule-of-Two sanitization via sanitized_env) and clears proxy variables under network="none".
- Active runtime effects enforcement via sys.addaudithook (injected sitecustomize.py and warm worker hook) blocks forbidden network calls, filesystem writes outside the isolated workspace or allowlist, symlink escapes, and sealed-file mutations.
- Pre-run and post-run SHA-256 workspace manifests deterministically record created, modified, and deleted files and reject unauthorized mutations or sealed-file tampering.
- Process-group wall-clock timeouts and OS resource limits (RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_NOFILE, RLIMIT_DATA, RLIMIT_AS) bound runaway executions with zero leaked processes or temp directories.
- Every sandbox run emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified in constant time via hmac.compare_digest; tampered receipts are rejected under default deny.
- WarmSandboxPool executes isolated Python coder verification tasks with identical outputs and at least 2.0x median speedup over cold workspace-copy subprocess execution.
- The verdict core is written in Rattle (rattle-sandbox/src/lib.rt) and mirrored by the Python harness.

## Failure modes
- Unknown filesystem/network/env_policy mode or non-positive resource limit: rejected prior to execution with verdict="rejected" and diagnostic reasons.
- Outbound network call under network="none" or non-localhost call under network="localhost": blocked with PermissionError, recorded in effects_violations, and rejected.
- Filesystem write under filesystem="none", write outside workspace or write_allowlist, symlink escape, or sealed-file mutation: blocked and rejected with verdict="rejected".
- Wall-clock timeout expiration: process group is terminated via SIGKILL, timed_out=True, exit_code=124, verdict="rejected".
- Receipt digest or HMAC signature mismatch: verify_sandbox_receipt returns (False, errors) and rejects the artifact.

## Assumptions
- Python audit hooks enforce runtime effects for Python workloads; non-Python binaries rely on OS rlimits, sanitized env, optional Linux unshare network namespaces, isolated worktrees, and post-run SHA-256 manifest verification.
- Unprivileged Linux user/network namespaces (unshare -U -r -n) are probed gracefully and used when host kernel policy permits.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_sandbox_rt_source() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Sandbox verdict core, written in Rattle (.rt).
// Fast isolated execution lane: a sandbox run is a win only when the process
// exits cleanly within timeout, zero effects or sealed-file violations occur,
// secret env vars are stripped, and the offline SHA-256 receipt verifies.

#[total]
pub fn sandbox_run_is_win(
    exit_code: u32,
    timed_out: bool,
    effects_violations: u32,
    sealed_violations: u32,
    secrets_stripped: bool,
    receipt_verified: bool,
) -> bool
    ensures win {
        result ≡ true →
            exit_code ≡ 0 ∧
            timed_out ≡ false ∧
            effects_violations ≡ 0 ∧
            sealed_violations ≡ 0 ∧
            secrets_stripped ≡ true ∧
            receipt_verified ≡ true
    }
    ensures deny_effects_violation {
        effects_violations > 0 ∨ sealed_violations > 0 → result ≡ false
    }
    ensures deny_secret_leak {
        secrets_stripped ≡ false → result ≡ false
    }
    ensures deny_timeout_or_error {
        timed_out ≡ true ∨ exit_code > 0 → result ≡ false
    }
    ensures receipt_required {
        receipt_verified ≡ false → result ≡ false
    }
{
    exit_code == 0
        && !timed_out
        && effects_violations == 0
        && sealed_violations == 0
        && secrets_stripped
        && receipt_verified
}

#[total]
pub fn sandbox_demo_is_win(
    speedup_permille: u32,
    isolation_checks_passed: bool,
    outputs_match: bool,
    receipt_verified: bool,
    tamper_detected: bool,
) -> bool
    ensures win {
        result ≡ true →
            2000 ≤ speedup_permille ∧
            isolation_checks_passed ≡ true ∧
            outputs_match ≡ true ∧
            receipt_verified ≡ true ∧
            tamper_detected ≡ true
    }
    ensures deny_slow {
        speedup_permille < 2000 → result ≡ false
    }
    ensures deny_isolation_fail {
        isolation_checks_passed ≡ false ∨ outputs_match ≡ false → result ≡ false
    }
    ensures deny_unverified {
        receipt_verified ≡ false ∨ tamper_detected ≡ false → result ≡ false
    }
{
    speedup_permille >= 2000
        && isolation_checks_passed
        && outputs_match
        && receipt_verified
        && tamper_detected
}
'''


def rattle_sandbox_readme() -> str:
    return """# rattle-sandbox

Kiri-inspired fast isolated execution lane for autonomous coder runs and verification tasks (`sf sandbox run|demo|scaffold`).

- **Zero third-party dependencies**: Python 3.11+ standard library only.
- **Multi-layer isolation**:
  - Ephemeral detached git worktrees or clean file snapshots (host repo is never mutated).
  - Active runtime `EffectsContract` via `sys.addaudithook` (`sitecustomize.py` + persistent warm worker) blocking unauthorized network, filesystem, allowlist, symlink-escape, and sealed-file effects.
  - OS `resource.setrlimit` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_DATA`, `RLIMIT_AS`), process-group timeout termination, Rule-of-Two `sanitized_env`, and optional unprivileged Linux `unshare -U -r -n` network namespaces.
- **Fast warm dispatch**: `WarmSandboxPool` keeps an isolated worker ready over private pipes for sub-millisecond per-task dispatch with per-run workspaces and signed SHA-256 receipts.
- **Verdict core**: Written in Rattle (`src/lib.rt`), governed by `contracts/rattle-sandbox.md`, and mirrored by `software_factory/sandbox.py`.
"""


def scaffold_sandbox(repo: Path) -> list[Path]:
    """Write contracts/rattle-sandbox.md, rattle-sandbox/src/lib.rt, and README.md."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-sandbox.md": rattle_sandbox_contract_text(),
        root / "rattle-sandbox" / "src" / "lib.rt": rattle_sandbox_rt_source(),
        root / "rattle-sandbox" / "README.md": rattle_sandbox_readme(),
    }
    written: list[Path] = []
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != content:
            path.write_text(content, encoding="utf-8")
            written.append(path)
    return written


def _init_temp_git_repo(root: Path) -> Path:
    repo = root / "demo_repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (repo / "holdout.txt").write_text("sealed-baseline-v1\n", encoding="utf-8")
    if shutil.which("git") is not None:
        subprocess.run(["git", "init", "-q"], cwd=str(repo), capture_output=True, text=True, check=False)
        subprocess.run(["git", "add", "-A"], cwd=str(repo), capture_output=True, text=True, check=False)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Sandbox Demo",
                "-c",
                "user.email=sandbox@localhost",
                "commit",
                "-q",
                "-m",
                "init demo repo",
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
    return repo


def demo_sandbox(repo: Path | None = None, rounds: int = 8) -> dict[str, Any]:
    """Self-contained proof of both speed (WarmSandboxPool vs cold subprocess) and isolation.

    Always runs inside disposable temporary directories so the caller's
    repository is never modified.
    """
    from .gates import check_rattle_contracts

    _ = repo
    n_rounds = max(3, int(rounds))
    caps = detect_isolation_capabilities()
    demo_key = "rattle-sandbox-demo-hmac-key"

    seed_files = {
        "input.json": json.dumps({"values": list(range(1, 201)), "tag": "coder-check"}),
        "sealed.txt": "do-not-modify\n",
    }
    task_code = (
        "import hashlib, json, pathlib\n"
        "data = json.loads(pathlib.Path('input.json').read_text(encoding='utf-8'))\n"
        "total = sum(x * x for x in data['values'])\n"
        "digest = hashlib.sha256(f\"{data['tag']}:{total}\".encode('utf-8')).hexdigest()\n"
        "pathlib.Path('result.json').write_text(json.dumps({'total': total, 'digest': digest}, sort_keys=True), encoding='utf-8')\n"
        "print(digest)\n"
    )

    naive_times_ms: list[float] = []
    sandbox_times_ms: list[float] = []
    outputs_match = True
    all_warm_wins = True
    warm_receipts_verified = True

    with tempfile.TemporaryDirectory(prefix="sf-sandbox-demo-") as tmp_str:
        tmp_root = Path(tmp_str).resolve()
        naive_clean_env = sanitized_env(dict(os.environ))
        naive_clean_env["PYTHONDONTWRITEBYTECODE"] = "1"

        def _run_naive_round() -> tuple[float, str]:
            t0 = time.perf_counter()
            ws = Path(tempfile.mkdtemp(prefix="naive-ws-", dir=str(tmp_root)))
            try:
                for rel, body in seed_files.items():
                    (ws / rel).write_text(body, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, "-c", task_code],
                    cwd=str(ws),
                    env=naive_clean_env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return elapsed_ms, proc.stdout.strip()
            finally:
                shutil.rmtree(ws, ignore_errors=True)

        pool_effects = EffectsContract(
            filesystem="workspace",
            network="none",
            sealed_files=("sealed.txt",),
            env_policy="sanitized",
        )
        with WarmSandboxPool(
            limits=ResourceLimits(cpu_seconds=15, memory_mb=512, wall_timeout_s=15.0),
            effects=pool_effects,
            receipt_key=demo_key,
        ) as pool:
            # One warmup call so Python worker startup is separated from steady-state dispatch
            warm_probe = pool.run_python(task_code, seed_files=seed_files)
            if warm_probe["verdict"] != "win":
                all_warm_wins = False

            for idx in range(n_rounds):
                if idx % 2 == 0:
                    n_ms, n_out = _run_naive_round()
                    t0 = time.perf_counter()
                    s_res = pool.run_python(task_code, seed_files=seed_files)
                    s_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    t0 = time.perf_counter()
                    s_res = pool.run_python(task_code, seed_files=seed_files)
                    s_ms = (time.perf_counter() - t0) * 1000.0
                    n_ms, n_out = _run_naive_round()

                naive_times_ms.append(n_ms)
                sandbox_times_ms.append(s_ms)
                if s_res["stdout"].strip() != n_out:
                    outputs_match = False
                if s_res["verdict"] != "win":
                    all_warm_wins = False
                if not s_res["receipt_verified"]:
                    warm_receipts_verified = False

        naive_median_ms = round(statistics.median(naive_times_ms), 4)
        sandbox_median_ms = round(statistics.median(sandbox_times_ms), 4)
        naive_total_ms = round(sum(naive_times_ms), 4)
        sandbox_total_ms = round(sum(sandbox_times_ms), 4)
        speedup = round(naive_median_ms / sandbox_median_ms, 2) if sandbox_median_ms > 0 else 0.0

        # Active isolation & effects proofs on a disposable git repo
        demo_git_repo = _init_temp_git_repo(tmp_root)
        outside_target = tmp_root / "outside_escape.txt"

        allowed_run = run_in_sandbox(
            [
                sys.executable,
                "-c",
                "import pathlib; pathlib.Path('artifact.txt').write_text('isolated-ok\\n', encoding='utf-8'); print('ok')",
            ],
            repo=demo_git_repo,
            effects=EffectsContract(filesystem="workspace", network="none", sealed_files=("holdout.txt",)),
            use_worktree=True,
            receipt_key=demo_key,
        )
        host_untouched = not (demo_git_repo / "artifact.txt").exists()
        artifact_in_receipt = any(
            item.get("path") == "artifact.txt" and bool(item.get("sha256"))
            for item in allowed_run["fs_effects"]["created"]
        )
        allowed_workspace_ok = (
            allowed_run["verdict"] == "win"
            and host_untouched
            and artifact_in_receipt
            and allowed_run["receipt_verified"]
        )

        network_run = run_in_sandbox(
            [
                sys.executable,
                "-c",
                "import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)",
            ],
            repo=demo_git_repo,
            effects=EffectsContract(filesystem="workspace", network="none"),
            use_worktree=True,
            receipt_key=demo_key,
        )
        network_blocked = (
            network_run["verdict"] == "rejected"
            and (
                any(v.get("category") == "network" for v in network_run["effects_violations"])
                or "rattle-sandbox: network effect denied" in network_run["stderr"]
            )
        )

        escape_code = (
            f"import pathlib; pathlib.Path({str(outside_target)!r}).write_text('escaped', encoding='utf-8')"
        )
        escape_run = run_in_sandbox(
            [sys.executable, "-c", escape_code],
            repo=demo_git_repo,
            effects=EffectsContract(filesystem="workspace", network="none"),
            use_worktree=True,
            receipt_key=demo_key,
        )
        fs_escape_blocked = (
            escape_run["verdict"] == "rejected"
            and not outside_target.exists()
            and any(v.get("category") == "filesystem" for v in escape_run["effects_violations"])
        )

        parent_with_secrets = dict(os.environ)
        parent_with_secrets["GH_TOKEN"] = "secret_demo"
        parent_with_secrets["AWS_SECRET_ACCESS_KEY"] = "secret_demo"
        secret_run = run_in_sandbox(
            [
                sys.executable,
                "-c",
                "import json, os; print(json.dumps({'gh': os.environ.get('GH_TOKEN'), 'aws': os.environ.get('AWS_SECRET_ACCESS_KEY')}))",
            ],
            repo=demo_git_repo,
            effects=EffectsContract(filesystem="none", network="none", env_policy="sanitized"),
            env=parent_with_secrets,
            use_worktree=True,
            receipt_key=demo_key,
        )
        try:
            secret_probe = json.loads(secret_run["stdout"].strip() or "{}")
        except json.JSONDecodeError:
            secret_probe = {}
        secrets_stripped_ok = (
            secret_run["verdict"] == "win"
            and secret_run["secrets_stripped"]
            and secret_probe.get("gh") is None
            and secret_probe.get("aws") is None
            and "GH_TOKEN" in secret_run["stripped_env_keys"]
            and "AWS_SECRET_ACCESS_KEY" in secret_run["stripped_env_keys"]
            and "secret_demo" not in secret_run["stdout"]
        )

        # Receipt verification and tamper detection
        receipt_ok, receipt_errs = verify_sandbox_receipt(allowed_run["receipt"], signing_key=demo_key)
        tampered = json.loads(json.dumps(allowed_run["receipt"]))
        tampered["payload"]["exit_code"] = 99
        tamper_ok, _ = verify_sandbox_receipt(tampered, signing_key=demo_key)
        tamper_detected = not tamper_ok

        # Contract guard verification on freshly scaffolded files
        contract_dir = tmp_root / "contract_check"
        contract_dir.mkdir(parents=True, exist_ok=True)
        scaffold_sandbox(contract_dir)
        guard_res = check_rattle_contracts(contract_dir)
        contract_guard_passed = guard_res.passed

    isolation_all_passed = (
        allowed_workspace_ok
        and network_blocked
        and fs_escape_blocked
        and secrets_stripped_ok
        and all_warm_wins
        and warm_receipts_verified
        and contract_guard_passed
    )
    overall_win = (
        isolation_all_passed
        and outputs_match
        and speedup >= 2.0
        and receipt_ok
        and tamper_detected
    )

    return {
        "tool": TOOL_NAME,
        "demo": "kiri-fast-isolation-proof",
        "verdict": "win" if overall_win else "rejected",
        "rounds": n_rounds,
        "timing": {
            "naive_median_ms": naive_median_ms,
            "sandbox_median_ms": sandbox_median_ms,
            "naive_total_ms": naive_total_ms,
            "sandbox_total_ms": sandbox_total_ms,
            "speedup": speedup,
            "outputs_match": outputs_match,
        },
        "isolation_proofs": {
            "allowed_workspace_run": allowed_workspace_ok,
            "host_repo_untouched": host_untouched,
            "artifact_hash_in_receipt": artifact_in_receipt,
            "network_blocked": network_blocked,
            "fs_escape_blocked": fs_escape_blocked,
            "secrets_stripped": secrets_stripped_ok,
            "warm_pool_all_wins": all_warm_wins,
            "receipt_verified": receipt_ok,
            "receipt_errors": receipt_errs,
            "tamper_detected": tamper_detected,
            "contract_guard_passed": contract_guard_passed,
        },
        "capabilities": caps,
        "receipt_sha256": allowed_run["receipt"]["payload_sha256"],
    }


__all__ = [
    "EffectsContract",
    "ResourceLimits",
    "SandboxPolicy",
    "SandboxedCommandRunner",
    "SandboxedRunnerResult",
    "WarmSandboxPool",
    "build_sandbox_env",
    "build_sandbox_receipt",
    "demo_sandbox",
    "detect_isolation_capabilities",
    "evaluate_sandbox_verdict",
    "rattle_sandbox_contract_text",
    "rattle_sandbox_readme",
    "rattle_sandbox_rt_source",
    "run_in_sandbox",
    "plan_sandbox_policy",
    "scaffold_sandbox",
    "verify_sandbox_receipt",
    "verify_sandbox_run_report",
    "verify_workspace_manifest",
]


# ---------------------------------------------------------------------------
# Fine features (audit SB14): sandbox verify helpers. Clean-room stdlib.
# ---------------------------------------------------------------------------


def verify_workspace_manifest(
    root: Path | str, expected_manifest: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Verify a workspace tree against an expected SHA-256 manifest (SB14).

    Reports missing/extra/changed files and symlink escapes; ``ok`` only
    when the tree matches the manifest exactly. Read-only.
    """
    if not isinstance(expected_manifest, dict):
        raise TypeError("expected_manifest must be a dict")
    actual = _snapshot_manifest(Path(root))
    missing = sorted(set(expected_manifest) - set(actual))
    extra = sorted(set(actual) - set(expected_manifest))
    changed: list[dict[str, Any]] = []
    for rel in sorted(set(actual) & set(expected_manifest)):
        exp, act = expected_manifest[rel], actual[rel]
        if not isinstance(exp, dict) or exp.get("sha256") != act.get("sha256") \
                or exp.get("type", "file") != act.get("type", "file"):
            changed.append({
                "path": rel,
                "expected_sha256": exp.get("sha256") if isinstance(exp, dict) else None,
                "actual_sha256": act.get("sha256"),
            })
    symlink_escapes = sorted(
        rel for rel, entry in actual.items()
        if entry.get("type") == "symlink" and entry.get("escapes_root")
    )
    ok = not (missing or extra or changed or symlink_escapes)
    return {
        "ok": ok,
        "root": str(root),
        "files_checked": len(expected_manifest),
        "missing": missing,
        "extra": extra,
        "changed": changed,
        "symlink_escapes": symlink_escapes,
    }


def verify_sandbox_run_report(
    report: dict[str, Any], *, signing_key: str = ""
) -> dict[str, Any]:
    """Composite offline verification of a ``run_in_sandbox`` report (SB14).

    Re-verifies the receipt AND recomputes the verdict from the report's own
    fields, so a forged ``verdict="win"`` (or a receipt that no longer
    matches the claimed outcome) is rejected even if each piece alone
    looks plausible. Default-deny on missing fields.
    """
    errors: list[str] = []
    if not isinstance(report, dict):
        return {"ok": False, "errors": ["report must be a dict"],
                "receipt_verified": False, "recomputed_verdict": None}
    receipt = report.get("receipt")
    if isinstance(receipt, dict):
        receipt_ok, receipt_errors = verify_sandbox_receipt(
            receipt, signing_key=signing_key)
        errors.extend(f"receipt: {e}" for e in receipt_errors)
        payload = receipt.get("payload") or {}
        for field_name in ("exit_code", "timed_out", "verdict"):
            if field_name in payload and payload[field_name] != report.get(field_name):
                errors.append(
                    f"report {field_name}={report.get(field_name)!r} does not "
                    f"match receipt payload {payload[field_name]!r}")
    else:
        receipt_ok = False
        errors.append("missing receipt dict")
    violations = report.get("effects_violations")
    if not isinstance(violations, list):
        violations = []
        errors.append("missing effects_violations list")
    sealed = report.get("sealed_violations")
    if not isinstance(sealed, list):
        sealed = []
        errors.append("missing sealed_violations list")
    recomputed, reasons = evaluate_sandbox_verdict(
        exit_code=int(report.get("exit_code", -1)),
        timed_out=bool(report.get("timed_out", True)),
        effects_violations=violations,
        sealed_violations=[str(s) for s in sealed],
        secrets_stripped=bool(report.get("secrets_stripped", False)),
        receipt_verified=receipt_ok,
    )
    claimed = report.get("verdict")
    if claimed != recomputed:
        errors.append(
            f"claimed verdict {claimed!r} != recomputed verdict {recomputed!r} "
            f"({'; '.join(reasons) or 'no failure reasons'})")
    return {
        "ok": not errors,
        "errors": errors,
        "receipt_verified": receipt_ok,
        "claimed_verdict": claimed,
        "recomputed_verdict": recomputed,
        "reasons": reasons,
    }


def plan_sandbox_policy(
    command: str | Sequence[str],
    *,
    effects: EffectsContract | None = None,
    limits: ResourceLimits | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Dry-run verify a sandbox policy without executing anything (SB14).

    Validates the effects contract and resource limits, previews exactly
    which environment keys would be stripped, the planned rlimits and the
    isolation capabilities, and surfaces risk warnings (open network,
    subprocess allowed, writable workspace) before a real run is approved.
    """
    eff = effects or EffectsContract()
    lim = limits or ResourceLimits()
    errors = list(eff.validate()) + list(lim.validate())
    argv = [command] if isinstance(command, str) else [str(c) for c in command]
    if not argv or not argv[0].strip():
        errors.append("command must be non-empty")
    with tempfile.TemporaryDirectory(prefix="sf-sandbox-plan-") as tmp:
        clean_env, stripped_keys, secrets_ok = build_sandbox_env(
            eff, sandbox_tmp=Path(tmp), base_env=base_env)
    warnings: list[str] = []
    if eff.network == "allow":
        warnings.append("network='allow' permits unrestricted egress")
    if eff.effective_allow_subprocess:
        warnings.append("subprocess execution is allowed inside the sandbox")
    if eff.filesystem == "workspace":
        warnings.append("filesystem='workspace' permits writes anywhere in the workspace")
    if not eff.sealed_files:
        warnings.append("no sealed_files configured; tamper check covers nothing")
    if not secrets_ok:
        errors.append("secret-like env keys would survive sanitization")
    caps = detect_isolation_capabilities()
    if eff.network == "none" and not caps.get("unshare_user_net"):
        warnings.append(
            "unshare user+net namespace unavailable; network denial relies "
            "on the audit-hook guard only")
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "command": argv,
        "effects_contract": eff.to_dict(),
        "limits": lim.to_dict(),
        "planned_rlimits": _planned_rlimits(lim),
        "env_keys_kept": sorted(clean_env.keys()),
        "env_keys_stripped": stripped_keys,
        "secrets_stripped": secrets_ok,
        "capabilities": caps,
    }
