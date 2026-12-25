"""Rattle Oneshot: a problem goes in, a verified result and a receipt come out.

A plan is a DAG of steps. ``scaffold`` steps write files, ``run`` steps execute a
command, ``verify`` steps execute a command whose only job is to prove something.
The executor runs independent steps at the same time, replays steps whose inputs
have not changed, and writes a hash-chained receipt.

Rules that keep the cache honest:

* A step only sees the environment variables that are part of its cache key.
* A key covers the command, every declared input file, the tools it names, the
  interpreter, and the keys of the steps it depends on.  Changing one input
  therefore re-runs that step and everything downstream of it, nothing else.
* The key is computed again after the step ran.  If an input moved underneath it,
  the result is reported but never stored.
* Only a step that passed its check is stored, and the check runs again on a hit.
* A step marked ``exclusive`` runs with nothing beside it.  Checks that assert on
  their own wall-clock time need this; next to other work they fail for no reason.
* ``--audit`` records the files each Python step really opened inside the
  repository and work directory, and refuses to store a step that read a file it
  did not declare.

``--sequential --no-cache`` runs the same plan one step at a time without hashing
anything.  That is the baseline every speed-up is measured against.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import heapq
import hmac
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .action_cache import ActionCache, action_key
from .gates import verify_receipt_data
from .ledger import validate_dag
from .loops import CHAIN_GENESIS, verify_hash_chain
from .models import WorkOrder, utc_now_iso
from .worktree import sanitized_env

__all__ = [
    "Plan", "PlanError", "Step", "execute_plan", "load_plan", "main",
    "plan_problem", "verify_oneshot_receipt", "verify_oneshot_receipt_file",
]

SCHEMA_VERSION = "1.0"
KEY_FORMAT = "oneshot-1"
FACTORY_ROOT = Path(__file__).resolve().parent.parent
KINDS = ("scaffold", "run", "verify")
ROOTS = ("workdir", "repo", "factory", "abs")
DEFAULT_ENV_ALLOW = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
MAX_STEPS = 500
MAX_CACHED_BYTES = 16 * 1024 * 1024
WORKDIR_TOKEN = "{{ONESHOT_WORKDIR}}"
ABSENT = "<absent>"
UNREADABLE = "<unreadable>"
TRACKED = "@tracked"
PASSED = frozenset({"done", "hit"})

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_RAN_RE = re.compile(rb"^Ran (\d+) tests? in ", re.MULTILINE)
_SKIPPED_RE = re.compile(rb"skipped=(\d+)")
_CHECK_KEYS = {"exit", "stdout_has", "stderr_has", "stdout_equals_file", "min_tests"}
_VOLATILE = (
    (re.compile(rb"\b\d+(?:\.\d+)?\s?(?:ms|s|seconds)\b"), b"<time>"),
    (re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[0-9.+:Z]*"), b"<date>"),
    (re.compile(rb"0x[0-9a-f]{6,}"), b"<addr>"),
    (re.compile(rb"/tmp/[A-Za-z0-9_.-]+"), b"<tmp>"),
)


class PlanError(ValueError):
    """The plan or spec is not valid and nothing was executed."""


def _canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Plan model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    id: str
    kind: str
    title: str = ""
    depends_on: tuple[str, ...] = ()
    argv: tuple[str, ...] = ()
    files: Mapping[str, str] = field(default_factory=dict)
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    env_allow: tuple[str, ...] = DEFAULT_ENV_ALLOW
    tools: tuple[str, ...] = ()
    cwd: str = "workdir"
    timeout_s: float = 120.0
    cacheable: bool = True
    check: Mapping[str, Any] = field(default_factory=dict)
    est_s: float = 0.3
    exclusive: bool = False

    _TUPLES = ("depends_on", "argv", "inputs", "outputs", "env_allow", "tools")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Step":
        if not isinstance(data, Mapping):
            raise PlanError("each step must be a JSON object")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise PlanError(f"step {data.get('id', '?')!r} has unknown field(s): {', '.join(unknown)}")
        values = dict(data)
        for name in cls._TUPLES:
            if name in values:
                raw = values[name]
                if not isinstance(raw, (list, tuple)) or not all(isinstance(v, str) for v in raw):
                    raise PlanError(f"step {data.get('id', '?')!r}: {name} must be a list of strings")
                values[name] = tuple(raw)
        for name in ("files", "env"):
            raw = values.get(name, {})
            if not isinstance(raw, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
            ):
                raise PlanError(f"step {data.get('id', '?')!r}: {name} must map strings to strings")
        try:
            step = cls(**values)
        except TypeError as exc:
            raise PlanError(f"step {data.get('id', '?')!r}: {exc}") from exc
        step.validate()
        return step

    def validate(self) -> None:
        where = f"step {self.id!r}"
        if not isinstance(self.id, str) or not _ID_RE.match(self.id):
            raise PlanError(f"{where}: id must match {_ID_RE.pattern}")
        if self.kind not in KINDS:
            raise PlanError(f"{where}: kind must be one of {', '.join(KINDS)}")
        if self.kind == "scaffold":
            if not self.files or self.argv:
                raise PlanError(f"{where}: a scaffold step needs files and no argv")
        elif not self.argv or self.files:
            raise PlanError(f"{where}: a {self.kind} step needs argv and no files")
        if self.cwd not in ("workdir", "repo"):
            raise PlanError(f"{where}: cwd must be 'workdir' or 'repo'")
        for number in (self.timeout_s, self.est_s):
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not 0 < number < 86400:
                raise PlanError(f"{where}: timeout_s and est_s must be positive seconds")
        if not isinstance(self.cacheable, bool) or not isinstance(self.exclusive, bool):
            raise PlanError(f"{where}: cacheable and exclusive must be true or false")
        for rel in (*self.files, *self.outputs):
            _safe_rel(rel, where)
        for spec in self.inputs:
            root, pattern = _split_input(spec, where)
            if root != "abs" and pattern != TRACKED:
                _safe_rel(pattern, where)
        if not isinstance(self.check, Mapping):
            raise PlanError(f"{where}: check must be a JSON object")
        bad = sorted(set(self.check) - _CHECK_KEYS)
        if bad:
            raise PlanError(f"{where}: unknown check(s): {', '.join(bad)}")
        for name in ("stdout_has", "stderr_has"):
            wanted = self.check.get(name, [])
            if not isinstance(wanted, (list, tuple)) or not all(isinstance(v, str) for v in wanted):
                raise PlanError(f"{where}: {name} must be a list of strings")
        for name in ("exit", "min_tests"):
            if not isinstance(self.check.get(name, 0), int):
                raise PlanError(f"{where}: {name} must be an integer")
        if "stdout_equals_file" in self.check:
            _safe_rel(self.check["stdout_equals_file"], where)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            data[name] = list(value) if isinstance(value, tuple) else dict(value) if isinstance(value, Mapping) else value
        data["check"] = {k: list(v) if isinstance(v, tuple) else v for k, v in self.check.items()}
        return data

    def identity(self) -> dict[str, Any]:
        """The fields that decide what the step does (not its name or priority)."""
        data = self.to_dict()
        for name in ("id", "title", "est_s", "timeout_s", "depends_on", "cacheable", "exclusive"):
            data.pop(name)
        return data

    def produces(self) -> tuple[str, ...]:
        return (*self.files, *self.outputs)


def _safe_rel(rel: Any, where: str) -> str:
    path = PurePosixPath(rel) if isinstance(rel, str) else None
    if path is None or not rel or "\\" in rel or "\x00" in rel or path.is_absolute() or ".." in path.parts:
        raise PlanError(f"{where}: {rel!r} must be a relative path without '..'")
    return rel


def _split_input(spec: str, where: str = "step") -> tuple[str, str]:
    root, sep, pattern = spec.partition(":")
    if not sep:
        root, pattern = "workdir", spec
    if root not in ROOTS or not pattern:
        raise PlanError(f"{where}: input {spec!r} must look like <{'|'.join(ROOTS)}>:<path or glob>")
    if root == "abs" and not Path(pattern).is_absolute():
        raise PlanError(f"{where}: abs input {pattern!r} must be an absolute path")
    if pattern == TRACKED and root != "repo":
        raise PlanError(f"{where}: {TRACKED} is only available for the repo root")
    return root, pattern


@dataclass(frozen=True)
class Plan:
    problem: str
    template: str
    claim: str
    solves_problem: bool
    steps: tuple[Step, ...]
    params: Mapping[str, Any] = field(default_factory=dict)
    repo: str = ""
    notes: tuple[str, ...] = ()

    def body(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "problem": self.problem,
            "template": self.template,
            "claim": self.claim,
            "solves_problem": self.solves_problem,
            "params": dict(self.params),
            "repo": self.repo,
            "notes": list(self.notes),
            "steps": [step.to_dict() for step in self.steps],
        }

    @property
    def sha256(self) -> str:
        return _sha(_canonical(self.body()))

    def validate(self) -> "Plan":
        if not self.steps:
            raise PlanError("a plan needs at least one step")
        if len(self.steps) > MAX_STEPS:
            raise PlanError(f"a plan may have at most {MAX_STEPS} steps, got {len(self.steps)}")
        try:
            validate_dag([WorkOrder(id=s.id, title=s.title, depends_on=list(s.depends_on)) for s in self.steps])
        except ValueError as exc:
            raise PlanError(str(exc)) from exc
        if not any(step.kind == "verify" for step in self.steps):
            raise PlanError("a plan needs at least one verify step; nothing would prove the result")
        self._reject_races()
        return self

    def _reject_races(self) -> None:
        """Every reader of a produced file must depend on the step that writes it."""
        writer: dict[str, str] = {}
        for step in self.steps:
            for rel in step.produces():
                if rel in writer:
                    raise PlanError(f"{rel!r} is written by both {writer[rel]!r} and {step.id!r}")
                writer[rel] = step.id
        above = self.ancestors()
        for step in self.steps:
            patterns = [p for root, p in map(_split_input, step.inputs) if root == "workdir"]
            expected = step.check.get("stdout_equals_file")
            if expected:
                patterns.append(expected)
            for rel, owner in writer.items():
                if owner == step.id or owner in above[step.id]:
                    continue
                if any(_glob_regex(p).match(rel) for p in patterns):
                    raise PlanError(
                        f"race: step {step.id!r} reads {rel!r} but does not depend on {owner!r}, which writes it"
                    )

    def order(self) -> list[Step]:
        """Steps in dependency order, keeping the written order where possible."""
        by_id = {s.id: s for s in self.steps}
        seen: dict[str, None] = {}

        def visit(step: Step) -> None:
            if step.id not in seen:
                for dep in step.depends_on:
                    visit(by_id[dep])
                seen[step.id] = None

        for step in self.steps:
            visit(step)
        return [by_id[i] for i in seen]

    def ancestors(self) -> dict[str, set[str]]:
        above: dict[str, set[str]] = {}
        for step in self.order():
            above[step.id] = set(step.depends_on).union(*(above[d] for d in step.depends_on))
        return above

    def critical_path(self, seconds: Mapping[str, float]) -> tuple[float, list[str]]:
        """Longest dependency chain under the given step durations."""
        best: dict[str, tuple[float, list[str]]] = {}
        for step in self.order():
            before = max((best[d] for d in step.depends_on), key=lambda b: b[0], default=(0.0, []))
            best[step.id] = (before[0] + seconds.get(step.id, 0.0), [*before[1], step.id])
        return max(best.values(), key=lambda b: b[0])

    def analysis(self) -> dict[str, Any]:
        level: dict[str, int] = {}
        for step in self.order():
            level[step.id] = 1 + max((level[d] for d in step.depends_on), default=0)
        widths = [list(level.values()).count(n) for n in range(1, max(level.values()) + 1)]
        estimate = {s.id: s.est_s for s in self.steps}
        seconds, path = self.critical_path(estimate)
        return {
            "steps": len(self.steps),
            "critical_path_length": len(widths),
            "critical_path": path,
            "estimated_critical_seconds": round(seconds, 3),
            "estimated_serial_seconds": round(sum(estimate.values()), 3),
            "level_widths": widths,
        }

    def receipt(self) -> dict[str, Any]:
        """The plan as a receipt: hash, steps, input hashes, planned cache keys."""
        planned = _planned_keys(self)
        data = {
            "schema_version": SCHEMA_VERSION,
            "kind": "oneshot-plan",
            "plan": self.body(),
            "plan_sha256": self.sha256,
            "analysis": self.analysis(),
            "step_keys": planned,
        }
        return _seal(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Plan":
        if not isinstance(data, Mapping):
            raise PlanError("a spec must be a JSON object")
        if data.get("kind") == "oneshot-plan":
            ok, errors = verify_receipt_data(dict(data))
            if not ok:
                raise PlanError(f"plan receipt is damaged: {'; '.join(errors)}")
            data = data.get("plan", {})
        steps = data.get("steps")
        if not isinstance(steps, list):
            raise PlanError("a spec needs a 'steps' list")
        allowed = {"schema_version", "problem", "template", "claim", "solves_problem", "params", "repo", "notes", "steps"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise PlanError(f"unknown spec field(s): {', '.join(unknown)}")
        params = data.get("params", {})
        if not isinstance(params, Mapping):
            raise PlanError("params must be a JSON object")
        notes = data.get("notes", [])
        if not isinstance(notes, list):
            raise PlanError("notes must be a list")
        repo = str(data.get("repo") or "")
        return cls(
            problem=str(data.get("problem", "")),
            template=str(data.get("template", "spec")),
            claim=str(data.get("claim", "Every step in this spec passed its own check.")),
            solves_problem=bool(data.get("solves_problem", True)),
            steps=tuple(Step.from_dict(s) for s in steps),
            params=dict(params),
            repo=os.path.abspath(repo) if repo else "",
            notes=tuple(str(n) for n in notes),
        ).validate()


def load_plan(path: str | Path) -> Plan:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise PlanError(f"cannot read spec {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PlanError(f"spec {path} is not valid JSON: {exc}") from exc
    return Plan.from_dict(data)


def _seal(data: dict[str, Any], signing_key: str | None = None) -> dict[str, Any]:
    """Add the digest and optional HMAC in the format ``gates`` already verifies."""
    key = os.environ.get("SF_RECEIPT_KEY", "") if signing_key is None else signing_key
    canonical = _canonical(data)
    sealed = {**data, "payload_sha256": _sha(canonical)}
    if key:
        sealed["signature_hmac_sha256"] = hmac.new(key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return sealed


# ---------------------------------------------------------------------------
# Inputs and cache keys
# ---------------------------------------------------------------------------


def _glob_regex(pattern: str) -> re.Pattern[str]:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:[^/]+/)*", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def _is_glob(pattern: str) -> bool:
    return "*" in pattern or "?" in pattern


def _walk(base: Path, depth: int | None) -> Iterable[Path]:
    """Files below ``base``; bytecode and git internals are never inputs."""
    try:
        entries = sorted(os.scandir(base), key=lambda e: e.name)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return
    for entry in entries:
        if entry.is_dir(follow_symlinks=False):
            if entry.name not in ("__pycache__", ".git") and (depth is None or depth > 1):
                yield from _walk(Path(entry.path), None if depth is None else depth - 1)
        elif entry.is_file():
            yield Path(entry.path)


class _Inputs:
    """Resolves declared inputs to content digests."""

    def __init__(self, workdir: Path | None, repo: Path | None, virtual: Mapping[str, str] | None = None) -> None:
        self.roots = {"workdir": workdir, "repo": repo, "factory": FACTORY_ROOT}
        self.virtual = virtual
        self._digests: dict[str, tuple[tuple[int, int, int], str]] = {}
        self._burst: dict[tuple[str, str], dict[str, str]] = {}

    def forget(self) -> None:
        """Drop listings; the scheduler calls this whenever a step may have changed files."""
        self._burst.clear()

    def digest(self, path: Path) -> str:
        try:
            info = path.stat()
            stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
            known = self._digests.get(str(path))
            # Same rule as git's index: a file touched in the last two seconds could
            # change again without its timestamp moving, so it is always read again.
            settled = time.time_ns() - info.st_mtime_ns > 2_000_000_000
            if known and known[0] == stamp and settled:
                return known[1]
            value = _sha(path.read_bytes())
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return ABSENT
        except PermissionError:
            return UNREADABLE
        self._digests[str(path)] = (stamp, value)
        return value

    def _tracked(self, repo: Path) -> list[str]:
        listed = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-coz", "--exclude-standard"], capture_output=True, check=False
        )
        if listed.returncode == 0:
            names = listed.stdout.decode("utf-8", "surrogateescape").split("\0")
            return sorted(p for p in names if p and "__pycache__" not in p.split("/"))
        return [p.relative_to(repo).as_posix() for p in _walk(repo, None)]

    def resolve(self, step: Step, *, fresh: bool = False) -> dict[str, str]:
        """Label to digest for each input. ``fresh`` looks at the disk even within one burst."""
        found: dict[str, str] = {}
        for spec in step.inputs:
            root, pattern = _split_input(spec)
            if root == "abs":
                found[f"abs:{pattern}"] = self.digest(Path(pattern))
                continue
            if root == "workdir" and self.virtual is not None:
                regex = _glob_regex(pattern)
                hits = {rel: _sha(text.encode("utf-8")) for rel, text in self.virtual.items() if regex.match(rel)}
                if not hits and not _is_glob(pattern):
                    hits = {pattern: ABSENT}
            else:
                base = self.roots[root]
                if base is None:
                    raise PlanError(f"step {step.id!r} reads from {root!r} but no {root} was given")
                hits = None if fresh else self._burst.get((root, pattern))
                if hits is None:
                    hits = self._on_disk(base, pattern)
                    if not fresh:
                        self._burst[(root, pattern)] = hits
            found.update({f"{root}:{rel}": value for rel, value in hits.items()})
        return found

    def _on_disk(self, base: Path, pattern: str) -> dict[str, str]:
        if pattern == TRACKED:
            return {rel: self.digest(base / rel) for rel in self._tracked(base)}
        if not _is_glob(pattern):
            return {pattern: self.digest(base / pattern)}
        parts = PurePosixPath(pattern).parts
        fixed = next(i for i, part in enumerate(parts) if _is_glob(part))
        depth = None if any("**" in part for part in parts) else len(parts) - fixed
        regex = _glob_regex(pattern)
        cut = len(str(base)) + 1
        rels = (str(p)[cut:] for p in _walk(base.joinpath(*parts[:fixed]), depth))
        return {rel: self.digest(base / rel) for rel in rels if regex.match(rel)}


def _tool_stamp(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        return ABSENT
    info = os.stat(path)
    return f"{os.path.realpath(path)}:{info.st_size}:{info.st_mtime_ns}"


def _host_env(step: Step) -> dict[str, str]:
    """Allowlisted host variables; names that look like credentials are dropped."""
    return sanitized_env({name: os.environ[name] for name in step.env_allow if name in os.environ})


def _step_key(step: Step, digests: Mapping[str, str], upstream: Mapping[str, str], repo: Path | None) -> str:
    uses_repo = step.cwd == "repo" or any("{repo}" in part for part in (*step.argv, *step.env.values()))
    fields: list[tuple[str, str]] = [("spec", _canonical(step.identity()).decode("ascii"))]
    fields += [(f"file:{label}", value) for label, value in digests.items()]
    fields += [(f"step:{dep}", upstream[dep]) for dep in step.depends_on]
    fields += [(f"tool:{name}", _tool_stamp(name)) for name in step.tools]
    if uses_repo:
        fields.append(("repo", str(repo)))
    return action_key(
        fields, step.argv or ("scaffold",), env=_host_env(step),
        tool_version=f"{KEY_FORMAT}|{sys.executable}|{sys.version}",
    )


def _planned_keys(plan: Plan) -> dict[str, Any]:
    """Keys that are already certain before anything runs.

    A step that reads the output of a command gets its key at run time, because
    that file does not exist yet.
    """
    repo = Path(plan.repo) if plan.repo else None
    inputs = _Inputs(None, repo, virtual={rel: text for s in plan.steps for rel, text in s.files.items()})
    generated = {rel for s in plan.steps for rel in s.outputs}
    keys: dict[str, str] = {}
    planned: dict[str, Any] = {}
    for step in plan.order():
        patterns = [p for root, p in map(_split_input, step.inputs) if root == "workdir"]
        waits = any(_glob_regex(p).match(rel) for p in patterns for rel in generated)
        digests = {} if waits else inputs.resolve(step)
        ready = not waits and all(dep in keys for dep in step.depends_on)
        if ready:
            keys[step.id] = _step_key(step, digests, keys, repo)
        planned[step.id] = {
            "cache_key": keys.get(step.id),
            "input_files": len(digests),
            "inputs_sha256": _sha(_canonical(digests)) if not waits else None,
            "cacheable": step.cacheable and step.kind != "scaffold",
        }
    return planned


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@dataclass
class _Result:
    status: str
    cache: str
    key: str = ""
    seconds: float = 0.0
    start_s: float = 0.0
    end_s: float = 0.0
    exit_code: int | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    outputs: dict[str, str] = field(default_factory=dict)
    detail: str = ""
    saved_seconds: float = 0.0
    audit: dict[str, Any] | None = None

    def link_payload(self, step: Step, workdir: str) -> dict[str, Any]:
        settled = _normalise(self.stdout, workdir) + b"\0" + _normalise(self.stderr, workdir)
        payload = {
            "id": step.id,
            "kind": step.kind,
            "status": self.status,
            "cache": self.cache,
            "cache_key": self.key,
            "seconds": round(self.seconds, 6),
            "start_s": round(self.start_s, 6),
            "end_s": round(self.end_s, 6),
            "exit_code": self.exit_code,
            "stdout_sha256": _sha(self.stdout),
            "stderr_sha256": _sha(self.stderr),
            "result_sha256": _sha(_canonical([self.exit_code, self.outputs, _sha(settled)])),
            "outputs": self.outputs,
            "check_passed": self.status in PASSED,
            "detail": self.detail,
            "saved_seconds": round(self.saved_seconds, 6),
        }
        if self.audit is not None:
            payload["audit"] = self.audit
        if self.status in ("failed", "timeout"):
            payload["output_tail"] = (self.stdout + b"\n" + self.stderr)[-2000:].decode("utf-8", "replace").strip()
        return payload


def _normalise(data: bytes, workdir: str) -> bytes:
    """Blank out durations, dates and temp paths so two honest runs compare equal."""
    if workdir:
        data = data.replace(workdir.encode("utf-8"), WORKDIR_TOKEN.encode("ascii"))
    for regex, label in _VOLATILE:
        data = regex.sub(label, data)
    return data


def _evaluate(step: Step, exit_code: int, stdout: bytes, stderr: bytes, workdir: Path | None) -> tuple[bool, str]:
    check = step.check
    wanted_exit = check.get("exit", 0)
    if exit_code != wanted_exit:
        return False, f"exit {exit_code}, expected {wanted_exit}"
    for name, stream in (("stdout_has", stdout), ("stderr_has", stderr)):
        for text in check.get(name, ()):
            if text.encode("utf-8") not in stream:
                return False, f"{name[:6]} does not contain {text!r}"
    if "stdout_equals_file" in check:
        rel = check["stdout_equals_file"]
        try:
            expected = (workdir / rel).read_bytes() if workdir else b""
        except OSError as exc:
            return False, f"cannot read {rel}: {exc}"
        if stdout != expected:
            return False, f"stdout differs from {rel}"
    if "min_tests" in check:
        counts = [int(n) for n in _RAN_RE.findall(stderr)]
        ran = counts[-1] if counts else 0
        skipped = sum(int(n) for n in _SKIPPED_RE.findall(stderr))
        if ran - skipped < check["min_tests"]:
            return False, f"{ran} tests ran, {skipped} skipped, expected at least {check['min_tests']} to run"
        return True, f"{ran} tests ran, {skipped} skipped"
    return True, "check passed"


_AUDIT_HOOK = '''\
import os, sys
_fd = os.open(os.environ["ONESHOT_AUDIT_LOG"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
def _hook(event, args, _write=os.write, _fspath=os.fspath, _abspath=os.path.abspath, _fsencode=os.fsencode):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode, flags = args[1], args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        wrote = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(flags & 3)
        try:
            _write(_fd, (b"W" if wrote else b"R") + _fsencode(_abspath(_fspath(args[0]))) + b"\\0")
        except (OSError, ValueError) as exc:
            sys.stderr.write("oneshot audit: %s\\n" % exc)
sys.addaudithook(_hook)
'''


class _Audit:
    """Compares the files a step opened with the files it declared."""

    def __init__(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="oneshot-audit-"))
        (self.dir / "sitecustomize.py").write_text(_AUDIT_HOOK, encoding="utf-8")

    def env(self, step: Step, env: dict[str, str]) -> Path:
        log = self.dir / f"{_sha(step.id.encode('utf-8'))[:16]}.log"
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(self.dir), env.get("PYTHONPATH", "")) if p)
        env["ONESHOT_AUDIT_LOG"] = str(log)
        return log

    def report(self, step: Step, log: Path, inputs: _Inputs) -> dict[str, Any]:
        declared = set()
        for label in inputs.resolve(step, fresh=True):
            root, _, rel = label.partition(":")
            declared.add(os.path.realpath(rel if root == "abs" else inputs.roots[root] / rel))
        reads, writes = set(), set()
        raw = log.read_bytes() if log.exists() else b""
        roots = [os.path.realpath(r) + os.sep for r in inputs.roots.values() if r is not None]
        for record in raw.split(b"\0"):
            path = os.path.realpath(os.fsdecode(record[1:])) if record else ""
            parts = PurePosixPath(path).parts
            if not any(path.startswith(r) for r in roots) or ".git" in parts:
                continue
            if "__pycache__" in parts:
                name = PurePosixPath(path)
                path = str(name.parent.parent / (name.name.split(".")[0] + ".py"))
                if record[:1] == b"W" or not os.path.exists(path):
                    continue
            (writes if record[:1] == b"W" else reads).add(path)
        own = {os.path.realpath(inputs.roots["workdir"] / rel) for rel in step.outputs} if step.outputs else set()
        undeclared = sorted(p for p in reads - declared - writes if os.path.isfile(p))
        return {
            "python_events": len(raw.split(b"\0")) - 1,
            "undeclared_reads": undeclared,
            "undeclared_writes": sorted(writes - own),
        }

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


class _Executor:
    def __init__(
        self, plan: Plan, workdir: Path | None, cache: ActionCache | None, *, jobs: int,
        fail_fast: bool, force: bool, audit: _Audit | None,
    ) -> None:
        self.plan, self.workdir, self.cache = plan, workdir, cache
        self.jobs, self.fail_fast, self.force, self.audit = jobs, fail_fast, force, audit
        self.repo = Path(plan.repo) if plan.repo else None
        self.inputs = _Inputs(workdir, self.repo)
        self.keys: dict[str, str] = {}
        self.results: dict[str, _Result] = {}
        self.finished: list[str] = []
        self.live: set[subprocess.Popen[bytes]] = set()
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.t0 = 0.0

    # -- helpers ---------------------------------------------------------
    def _expand(self, text: str) -> str:
        for name, value in (
            ("python", sys.executable), ("workdir", self.workdir), ("repo", self.repo), ("factory", FACTORY_ROOT),
        ):
            if value is not None:
                text = text.replace("{" + name + "}", str(value))
        return text

    def _kill_live(self) -> None:
        self.cancelled.set()
        with self.lock:
            running = list(self.live)
        for proc in running:
            _kill_group(proc)

    # -- one step --------------------------------------------------------
    def _scaffold(self, step: Step) -> _Result:
        assert self.workdir is not None
        for rel, text in step.files.items():
            target = self.workdir / rel
            data = text.encode("utf-8")
            if not target.parent.resolve().is_relative_to(self.workdir) or target.is_symlink():
                return _Result("failed", "off", detail=f"{rel} leaves the work directory")
            if target.exists() and not self.force and (not target.is_file() or target.read_bytes() != data):
                return _Result("failed", "off", detail=f"{rel} exists with different content; use --force to replace it")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        outputs = {rel: _sha((self.workdir / rel).read_bytes()) for rel in step.files}
        wanted = {rel: _sha(text.encode("utf-8")) for rel, text in step.files.items()}
        ok = outputs == wanted
        return _Result("done" if ok else "failed", "off", exit_code=0 if ok else 1, outputs=outputs,
                       detail=f"{len(outputs)} files written and read back" if ok else "files changed while writing")

    def _execute(self, step: Step, key: str) -> _Result:
        """Run one command step in a worker thread."""
        env = {**_host_env(step), **{k: self._expand(v) for k, v in step.env.items()}}
        log = self.audit.env(step, env) if self.audit else None
        cwd = self.repo if step.cwd == "repo" else self.workdir
        started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [self._expand(part) for part in step.argv], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
            )
        except OSError as exc:
            return _Result("failed", "off", key, detail=f"cannot start: {exc}")
        with self.lock:
            self.live.add(proc)
        if self.cancelled.is_set():
            _kill_group(proc)
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=step.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = b"", b"output lost: a detached child kept the pipe open"
        finally:
            with self.lock:
                self.live.discard(proc)
        result = _Result("done", "off", key, seconds=time.perf_counter() - started,
                         exit_code=proc.returncode, stdout=stdout, stderr=stderr)
        if timed_out:
            result.status, result.exit_code, result.detail = "timeout", 124, f"killed after {step.timeout_s}s"
            return result
        if self.cancelled.is_set() and proc.returncode < 0:
            result.status, result.detail = "cancelled", "stopped because another step failed"
            return result
        ok, result.detail = _evaluate(step, proc.returncode, stdout, stderr, self.workdir)
        for rel in step.outputs:
            path = self.workdir / rel if self.workdir else Path(rel)
            if path.is_file():
                result.outputs[rel] = _sha(path.read_bytes())
            elif ok:
                ok, result.detail = False, f"declared output {rel} was not written"
        result.status = "done" if ok else "failed"
        if log is not None and self.audit is not None:
            result.audit = self.audit.report(step, log, self.inputs)
        if self.cache is not None:
            result.cache = self._store_state(step, key, result)
        return result

    def _store_state(self, step: Step, key: str, result: _Result) -> str:
        if not step.cacheable:
            return "uncacheable"
        if result.status != "done":
            return "miss"
        if result.audit and result.audit["undeclared_reads"]:
            return "undeclared-input"
        if _step_key(step, self.inputs.resolve(step, fresh=True), self.keys, self.repo) != key:
            return "input-moved"
        return "miss"

    # -- cache -----------------------------------------------------------
    def _store(self, step: Step, result: _Result) -> None:
        if self.cache is None or result.cache != "miss" or result.status != "done":
            return
        token, here = WORKDIR_TOKEN.encode("ascii"), str(self.workdir or "").encode("utf-8")
        files = {rel: (self.workdir / rel).read_bytes() for rel in result.outputs} if self.workdir else {}
        moved = any(_sha(data) != result.outputs[rel] for rel, data in files.items())
        streams = [s.replace(here, token) if here else s for s in (result.stdout, result.stderr)]
        too_big = sum(map(len, (*files.values(), *streams))) > MAX_CACHED_BYTES
        if moved or too_big or (here and any(here in data for data in files.values())):
            result.cache = "input-moved" if moved else "uncacheable"
            return
        blob = {
            "exit": result.exit_code,
            "stdout": base64.b64encode(streams[0]).decode("ascii"),
            "stderr": base64.b64encode(streams[1]).decode("ascii"),
            "outputs": {rel: base64.b64encode(data).decode("ascii") for rel, data in files.items()},
        }
        self.cache.put(result.key, _canonical(blob), {"step": step.id, "seconds": round(result.seconds, 6)})

    def _replay(self, step: Step, key: str) -> _Result | None:
        """Serve a stored result, or ``None`` when there is nothing trustworthy."""
        started = time.perf_counter()
        entry = self.cache.get(key) if self.cache is not None else None
        if entry is None:
            return None
        try:
            blob = json.loads(entry.data)
            stdout, stderr = (base64.b64decode(blob[name], validate=True) for name in ("stdout", "stderr"))
            files = {rel: base64.b64decode(blob["outputs"][rel], validate=True) for rel in step.outputs}
            exit_code = int(blob["exit"])
        except (KeyError, TypeError, ValueError, binascii.Error):
            return None
        here = str(self.workdir or "").encode("utf-8")
        if here:
            stdout, stderr = (s.replace(WORKDIR_TOKEN.encode("ascii"), here) for s in (stdout, stderr))
        ok, detail = _evaluate(step, exit_code, stdout, stderr, self.workdir)
        if not ok:
            return None
        for rel, data in files.items():
            target = self.workdir / rel if self.workdir else Path(rel)
            if target.is_symlink() or not target.parent.resolve().is_relative_to(self.workdir or Path()):
                return None
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return _Result(
            "hit", "hit", key, seconds=time.perf_counter() - started, exit_code=exit_code, stdout=stdout,
            stderr=stderr, outputs={rel: _sha(data) for rel, data in files.items()}, detail=detail,
            saved_seconds=float(entry.metadata.get("seconds", 0.0)),
        )

    # -- scheduling ------------------------------------------------------
    def run(self, history: Mapping[str, float]) -> float:
        steps = {s.id: s for s in self.plan.steps}
        index = {s.id: i for i, s in enumerate(self.plan.order())}
        children: dict[str, list[str]] = {i: [] for i in steps}
        missing = {s.id: len(set(s.depends_on)) for s in steps.values()}
        for step in steps.values():
            for dep in set(step.depends_on):
                children[dep].append(step.id)
        # Longest remaining chain first, using measured durations when we have them.
        weight: dict[str, float] = {}
        for step in reversed(self.plan.order()):
            own = history.get(_sha(_canonical(step.argv)), step.est_s)
            weight[step.id] = own + max((weight[c] for c in children[step.id]), default=0.0)
        # Exclusive steps wait until nothing else is ready, so they cost one drain, not many.
        rank = (lambda i: (index[i],)) if self.jobs == 1 else (lambda i: (steps[i].exclusive, -weight[i], index[i]))
        ready = [(rank(i), i) for i, count in missing.items() if count == 0]
        heapq.heapify(ready)
        running: dict[Future[_Result], tuple[str, float]] = {}
        self.t0 = time.perf_counter()

        def settle(step_id: str, result: _Result, start: float) -> None:
            result.start_s, result.end_s = start, time.perf_counter() - self.t0
            if result.seconds == 0.0:
                result.seconds = result.end_s - start
            self._store(steps[step_id], result)
            self.results[step_id] = result
            self.finished.append(step_id)
            if result.status != "hit" or result.outputs:
                self.inputs.forget()
            if result.status in PASSED:
                for child in children[step_id]:
                    missing[child] -= 1
                    if missing[child] == 0:
                        heapq.heappush(ready, (rank(child), child))
            elif self.fail_fast and result.status != "cancelled":
                self._kill_live()

        with ThreadPoolExecutor(max_workers=self.jobs, thread_name_prefix="oneshot") as pool:
            try:
                while ready or running:
                    while ready and len(running) < self.jobs and not self.cancelled.is_set():
                        if running and any(steps[i].exclusive for i in (ready[0][1], *(r[0] for r in running.values()))):
                            break
                        _, step_id = heapq.heappop(ready)
                        step, start = steps[step_id], time.perf_counter() - self.t0
                        key = ""
                        if self.cache is not None:
                            key = self.keys[step_id] = _step_key(step, self.inputs.resolve(step), self.keys, self.repo)
                        if step.kind == "scaffold":
                            result = self._scaffold(step)
                            result.key = key
                            settle(step_id, result, start)
                            continue
                        hit = self._replay(step, key) if self.cache is not None and step.cacheable else None
                        if hit is not None:
                            settle(step_id, hit, start)
                        else:
                            running[pool.submit(self._execute, step, key)] = (step_id, start)
                    if self.cancelled.is_set():
                        ready.clear()
                    if running:
                        done, _ = wait(running, return_when=FIRST_COMPLETED)
                        for future in sorted(done, key=lambda f: running[f][1]):
                            step_id, start = running.pop(future)
                            settle(step_id, future.result(), start)
            except BaseException:
                self._kill_live()
                raise
        wall = time.perf_counter() - self.t0
        for step in self.plan.order():
            if step.id not in self.results:
                blocked = any(self.results[d].status not in PASSED for d in step.depends_on if d in self.results)
                self.results[step.id] = _Result(
                    "blocked" if blocked else "skipped", "off", start_s=wall, end_s=wall,
                    detail="a step it depends on did not pass" if blocked else "not started after a failure",
                )
                self.finished.append(step.id)
        return wall


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def default_cache_dir() -> Path:
    base = os.environ.get("SF_ONESHOT_CACHE")
    if base:
        return Path(base)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "software-factory" / "oneshot"


def _load_history(path: Path) -> dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: float(v) for k, v in data.items() if isinstance(v, (int, float)) and v > 0}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def execute_plan(
    plan: Plan,
    *,
    workdir: str | Path | None = None,
    jobs: int = 0,
    sequential: bool = False,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    fail_fast: bool = False,
    force: bool = False,
    audit: bool = False,
    baseline: Mapping[str, Any] | None = None,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Run ``plan`` and return its sealed receipt.  Failures are in the receipt."""
    plan.validate()
    if jobs < 0:
        raise PlanError("jobs must be 1 or more")
    needs_workdir = any(s.cwd == "workdir" or s.produces() for s in plan.steps)
    if any(s.cwd == "repo" for s in plan.steps) and not Path(plan.repo or "/nonexistent").is_dir():
        raise PlanError(f"repo {plan.repo!r} is not a directory")
    where: Path | None = None
    if needs_workdir:
        where = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="oneshot-"))
        where.mkdir(parents=True, exist_ok=True)
        where = where.resolve()
    workers = 1 if sequential else jobs or os.cpu_count() or 1
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    cache = ActionCache(root) if use_cache else None
    history_path = root / "durations.json"
    history = _load_history(history_path) if use_cache else {}
    load = os.getloadavg()[0]
    tracer = _Audit() if audit else None
    runner = _Executor(plan, where, cache, jobs=workers, fail_fast=fail_fast, force=force, audit=tracer)
    try:
        wall = runner.run(history)
    finally:
        if tracer:
            tracer.close()
    results = runner.results
    if cache is not None:
        ran = {_sha(_canonical(s.argv)): results[s.id].seconds for s in plan.steps if results[s.id].status == "done" and s.argv}
        if ran:
            _write_json(history_path, {**history, **ran})

    by_id = {s.id: s for s in plan.steps}
    chain: list[dict[str, Any]] = []
    prev = CHAIN_GENESIS
    for number, step_id in enumerate(runner.finished, start=1):
        payload = results[step_id].link_payload(by_id[step_id], str(where or ""))
        payload_sha = _sha(_canonical(payload))
        entry = _sha(f"{prev}:{payload_sha}".encode("utf-8"))
        chain.append({"iteration": number, "prev_hash": prev, "payload": payload,
                      "payload_sha256": payload_sha, "entry_hash": entry})
        prev = entry
    runner.inputs.forget()
    final_inputs = {s.id: runner.inputs.resolve(s) for s in plan.steps}
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "oneshot-run",
        "created_at": utc_now_iso(),
        "plan": plan.body(),
        "plan_sha256": plan.sha256,
        "inputs_sha256": _sha(_canonical(final_inputs)),
        "mode": {"sequential": workers == 1, "jobs": workers, "cache": use_cache, "fail_fast": fail_fast, "audit": audit},
        "host": {"cpus": os.cpu_count(), "python": sys.version.split()[0], "load_1m_at_start": round(load, 2)},
        "workdir": str(where or ""),
        "wall_seconds": round(wall, 6),
        "chain_head": prev,
        "chain": chain,
    }
    data["summary"] = _summary(plan, [link["payload"] for link in chain])
    data["cache_stats"] = cache.stats() if cache is not None else None
    data["speedup"] = _speedup(data, baseline)
    return _seal(data, signing_key)


def _summary(plan: Plan, payloads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Everything here can be recomputed from the chain, and is, on verify."""
    seconds = {p["id"]: p["seconds"] for p in payloads}
    critical, path = plan.critical_path(seconds)
    statuses = [p["status"] for p in payloads]
    everything = bool(statuses) and all(s in PASSED for s in statuses)
    commands = [p for p in payloads if p["kind"] != "scaffold" and p["status"] in PASSED | {"failed", "timeout"}]
    edges = sorted([(p["start_s"], 1) for p in commands] + [(p["end_s"], -1) for p in commands])
    peak = now = 0
    for _, change in edges:
        now += change
        peak = max(peak, now)
    return {
        "verdict": "fail" if not everything else "pass" if plan.solves_problem else "triage",
        "steps": len(payloads),
        "passed": sum(s in PASSED for s in statuses),
        "executed": sum(p["kind"] != "scaffold" and p["status"] == "done" for p in payloads),
        "cache_hits": statuses.count("hit"),
        "step_seconds_total": round(sum(seconds.values()), 6),
        "critical_path_seconds": round(critical, 6),
        "critical_path": path,
        "peak_parallel": peak,
        "seconds_replayed_from_cache": round(sum(p["saved_seconds"] for p in payloads), 6),
    }


def _speedup(data: Mapping[str, Any], baseline: Mapping[str, Any] | None) -> dict[str, Any]:
    """A ratio only exists against a verified sequential, uncached run of the same work."""
    if baseline is None:
        return {"measured": False, "reason": "no sequential uncached receipt was given"}
    ok, errors = verify_oneshot_receipt(baseline)
    mode = baseline.get("mode", {}) if ok else {}
    problems = list(errors)
    if ok:
        if not mode.get("sequential") or mode.get("cache"):
            problems.append("baseline was not run with --sequential --no-cache")
        if baseline["plan_sha256"] != data["plan_sha256"]:
            problems.append("baseline ran a different plan")
        if baseline["inputs_sha256"] != data["inputs_sha256"]:
            problems.append("baseline read different input files")
        if baseline["summary"]["verdict"] == "fail" or data["summary"]["verdict"] == "fail":
            problems.append("both runs must pass")
    if problems:
        return {"measured": False, "reason": "; ".join(problems)}
    summary = data["summary"]
    commands = summary["cache_hits"] + summary["executed"]
    if summary["cache_hits"] == 0:
        cause = f"parallel execution on up to {data['mode']['jobs']} workers, nothing replayed"
    elif summary["executed"] == 0:
        cause = f"cache effect: all {commands} commands replayed, none executed"
    else:
        cause = f"mixed: {summary['cache_hits']} of {commands} commands replayed from cache"
    return {
        "measured": True,
        "baseline_payload_sha256": baseline["payload_sha256"],
        "baseline_wall_seconds": baseline["wall_seconds"],
        "ratio": round(baseline["wall_seconds"] / max(data["wall_seconds"], 1e-9), 2),
        "cause": cause,
    }


# ---------------------------------------------------------------------------
# Offline verification
# ---------------------------------------------------------------------------


def verify_oneshot_receipt(
    data: Mapping[str, Any], *, signing_key: str = "", workdir: str | Path | None = None
) -> tuple[bool, list[str]]:
    """Check a plan or run receipt without executing anything.

    The digest and chain catch edits.  The recomputed summary catches a receipt
    that was edited and hashed again.  Only a signing key proves who made it.
    """
    if not isinstance(data, Mapping):
        return False, ["receipt must be a JSON object"]
    kind = data.get("kind")
    if kind not in ("oneshot-run", "oneshot-plan"):
        return False, [f"unexpected receipt kind: {kind!r}"]
    _, errors = verify_receipt_data(dict(data), signing_key=signing_key)
    try:
        plan = Plan.from_dict(data["plan"])
        if _sha(_canonical(data["plan"])) != data["plan_sha256"]:
            errors.append("plan_sha256 does not match the embedded plan")
        if kind == "oneshot-plan":
            if data["analysis"] != plan.analysis():
                errors.append("analysis does not match the embedded plan")
            return not errors, errors
        chain_ok, chain_errors = verify_hash_chain(data["chain"], data["chain_head"])
        errors.extend(chain_errors)
        payloads = [link["payload"] for link in data["chain"]]
        if sorted(p["id"] for p in payloads) != sorted(s.id for s in plan.steps):
            errors.append("the chain does not hold exactly one entry per planned step")
        elif chain_ok:
            errors.extend(_check_claims(plan, data, payloads))
        if workdir is not None:
            for payload in payloads:
                for rel, digest in payload["outputs"].items():
                    path = Path(workdir) / _safe_rel(rel, "receipt")
                    if not path.is_file() or not hmac.compare_digest(_sha(path.read_bytes()), str(digest)):
                        errors.append(f"{rel} on disk does not match the receipt")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append(f"receipt is malformed: {type(exc).__name__}: {exc}")
    return not errors, errors


def _check_claims(plan: Plan, data: Mapping[str, Any], payloads: Sequence[Mapping[str, Any]]) -> list[str]:
    errors = []
    if data["summary"] != _summary(plan, payloads):
        errors.append("summary does not follow from the recorded steps")
    ended = {p["id"]: p["end_s"] for p in payloads}
    status = {p["id"]: p["status"] for p in payloads}
    for step, payload in ((s, p) for p in payloads for s in plan.steps if s.id == p["id"]):
        if payload["check_passed"] != (payload["status"] in PASSED):
            errors.append(f"{step.id}: check_passed contradicts its status")
        if payload["status"] in PASSED:
            if any(status[d] not in PASSED for d in step.depends_on):
                errors.append(f"{step.id}: passed although a dependency did not")
            if any(ended[d] > payload["start_s"] + 1e-6 for d in step.depends_on):
                errors.append(f"{step.id}: started before a dependency finished")
        if payload["end_s"] > data["wall_seconds"] + 1e-6:
            errors.append(f"{step.id}: ended after the run did")
        if payload["status"] == "hit" and not data["mode"]["cache"]:
            errors.append(f"{step.id}: cache hit in a run without a cache")
    speedup = data["speedup"]
    if speedup["measured"]:
        ratio = round(speedup["baseline_wall_seconds"] / max(data["wall_seconds"], 1e-9), 2)
        if ratio != speedup["ratio"]:
            errors.append("speedup ratio does not follow from the recorded times")
    return errors


def verify_oneshot_receipt_file(
    path: str | Path, *, signing_key: str = "", workdir: str | Path | None = None
) -> tuple[bool, list[str]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"cannot read receipt: {exc}"]
    return verify_oneshot_receipt(data, signing_key=signing_key, workdir=workdir)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def plan_problem(problem: str, **params: Any) -> Plan:
    """Turn a sentence into a plan.  See ``oneshot_recipes`` for the templates."""
    from .oneshot_recipes import plan_for

    return plan_for(problem, **params)


def _add_target(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", help="a problem in plain words, or a JSON spec / saved plan")
    parser.add_argument("--template", default="", help="skip matching and use this template")
    parser.add_argument("--repo", default="", help="repository for verify-change (default: current directory)")
    parser.add_argument("--tests", default="", help="comma-separated test modules for verify-change")
    parser.add_argument("--split-tests", action="store_true", help="one step per test method, where that is safe")
    parser.add_argument("--scan", default="", help="comma-separated paths for the shield and unslop scans")
    parser.add_argument("--input", default="", help="CSV file to clean once the tool is verified")
    parser.add_argument("--key", default="", help="comma-separated key columns for --input")


def _plan_from_args(args: argparse.Namespace) -> Plan:
    if args.target.endswith(".json") and Path(args.target).is_file():
        return load_plan(args.target)
    split = lambda text: [part.strip() for part in text.split(",") if part.strip()]
    return plan_problem(
        args.target, template=args.template, repo=args.repo, tests=split(args.tests), split_tests=args.split_tests,
        scan=split(args.scan), input_csv=args.input, key=split(args.key),
    )


def _print_plan(receipt: Mapping[str, Any]) -> None:
    plan, analysis = receipt["plan"], receipt["analysis"]
    print(f"Plan {receipt['plan_sha256'][:16]}  template={plan['template']}  steps={analysis['steps']}")
    print(f"Critical path: {analysis['critical_path_length']} levels, widths {analysis['level_widths']}")
    for step in plan["steps"]:
        key = receipt["step_keys"][step["id"]]
        after = f"  after {', '.join(step['depends_on'])}" if step["depends_on"] else ""
        print(f"  {step['kind']:8s} {step['id']:28s} key={(key['cache_key'] or 'set at run')[:12]:12s}{after}")
    for note in plan["notes"]:
        print(f"Note: {note}")
    print(f"If it passes: {plan['claim']}")


def _print_run(receipt: Mapping[str, Any], path: Path) -> None:
    summary, speedup = receipt["summary"], receipt["speedup"]
    for link in receipt["chain"]:
        p = link["payload"]
        print(f"  {p['status']:9s} {p['seconds']:8.3f}s  {p['id']:28s} {p['detail']}")
        if p.get("output_tail"):
            print("    " + p["output_tail"].replace("\n", "\n    "))
        for rel in (p.get("audit") or {}).get("undeclared_reads", []):
            print(f"    undeclared read: {rel}")
    print(f"Verdict: {summary['verdict']}  ({summary['passed']}/{summary['steps']} steps, "
          f"{summary['cache_hits']} cache hits, peak {summary['peak_parallel']} at once)")
    if summary["verdict"] != "fail":
        print(f"  {receipt['plan']['claim']}")
    print(f"Wall {receipt['wall_seconds']:.3f}s, critical path {summary['critical_path_seconds']:.3f}s, "
          f"steps added up {summary['step_seconds_total']:.3f}s")
    if speedup["measured"]:
        print(f"Speed-up {speedup['ratio']}x over {speedup['baseline_wall_seconds']:.3f}s ({speedup['cause']})")
    else:
        print(f"No speed-up claimed: {speedup['reason']}")
    if receipt["workdir"]:
        print(f"Work directory: {receipt['workdir']}")
    print(f"Receipt: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oneshot", description="Plan, run in parallel, verify and receipt a problem.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="show the validated DAG without running it")
    _add_target(p_plan)
    p_plan.add_argument("--out", default="", help="save the plan receipt; 'run' accepts it")
    p_plan.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run", help="plan and execute (exit 0 pass, 1 fail, 2 bad plan, 3 triage only)")
    _add_target(p_run)
    p_run.add_argument("--workdir", default="", help="where files are written (default: a new temp directory)")
    p_run.add_argument("--jobs", type=int, default=0, help="parallel steps (default: CPU count)")
    p_run.add_argument("--sequential", action="store_true", help="one step at a time")
    p_run.add_argument("--no-cache", action="store_true", help="do not read or write the cache")
    p_run.add_argument("--cache-dir", default="")
    p_run.add_argument("--force", action="store_true", help="replace files that differ from the scaffold")
    p_run.add_argument("--audit", action="store_true", help="record real file reads and flag undeclared ones")
    p_run.add_argument("--baseline", default="", help="receipt of a --sequential --no-cache run to compare with")
    p_run.add_argument("--receipt", default="", help="where to write the receipt")
    mode = p_run.add_mutually_exclusive_group()
    mode.add_argument("--fail-fast", action="store_true", help="stop everything at the first failure")
    mode.add_argument("--continue-on-error", action="store_true", help="only skip dependents of a failure (default)")
    p_run.add_argument("--json", action="store_true")

    p_verify = sub.add_parser("verify-receipt", help="check a plan or run receipt offline")
    p_verify.add_argument("path")
    p_verify.add_argument("--workdir", default="", help="also compare the produced files on disk")
    p_verify.add_argument("--json", action="store_true")

    sub.add_parser("templates", help="list the problem classes that have a real template")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except PlanError as exc:
        print(f"oneshot: {exc}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "templates":
        from .oneshot_recipes import TEMPLATES

        for name, (summary, _) in TEMPLATES.items():
            print(f"{name:15s} {summary}")
        return 0
    if args.command == "verify-receipt":
        key = os.environ.get("SF_RECEIPT_KEY", "")
        ok, errors = verify_oneshot_receipt_file(args.path, signing_key=key, workdir=args.workdir or None)
        if args.json:
            print(json.dumps({"ok": ok, "authenticated": bool(ok and key), "errors": errors}, indent=1))
        else:
            print(f"Receipt {'VALID' if ok else 'INVALID'}: {args.path}")
            if ok and not key:
                print("  unsigned check: contents match their own hash; author not checked (set SF_RECEIPT_KEY)")
            for error in errors:
                print(f"  - {error}")
        return 0 if ok else 1

    plan = _plan_from_args(args)
    if args.command == "plan":
        receipt = plan.receipt()
        if args.out:
            _write_json(Path(args.out), receipt)
        if args.json:
            print(json.dumps(receipt, indent=1))
        else:
            _print_plan(receipt)
        return 0

    baseline = None
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PlanError(f"cannot read baseline receipt: {exc}") from exc
    receipt = execute_plan(
        plan, workdir=args.workdir or None, jobs=args.jobs, sequential=args.sequential, use_cache=not args.no_cache,
        cache_dir=args.cache_dir or None, fail_fast=args.fail_fast, force=args.force, audit=args.audit, baseline=baseline,
    )
    if args.receipt:
        path = Path(args.receipt)
    else:
        path = default_cache_dir() / "receipts" / f"{receipt['plan_sha256'][:12]}-{receipt['payload_sha256'][:12]}.json"
    _write_json(path, receipt)
    if args.json:
        print(json.dumps({**{k: receipt[k] for k in ("summary", "speedup", "wall_seconds", "workdir")}, "receipt": str(path)}, indent=1))
    else:
        _print_run(receipt, path)
    return {"pass": 0, "fail": 1, "triage": 3}[receipt["summary"]["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
