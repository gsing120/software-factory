"""Rattle Loops: verified maker-checker agent loops until completion criteria pass.

Inspired by the Loop Forge architecture (independent clean-room stdlib
implementation, zero external code):
- A **Maker** agent produces deliverables/artifacts for a goal.
- An independent **Checker** agent verifies the deliverable strictly against a
  sealed ``CompletionCriteriaContract`` (never trusting maker self-claims or
  private reasoning traces).
- If any criterion fails, the checker rejects the iteration (never declaring
  done on half work) and emits a structured ``FailurePacket`` with exact
  counterexamples, evidence digests, and remediation guidance fed back to the
  maker on the next iteration.
- The loop iterates until 100% of criteria pass or token, wall-clock time, or
  iteration budgets are exhausted.
- Every iteration appends an immutable link to a SHA-256 cryptographic hash
  chain bound into an offline-verifiable ``LoopReceipt`` (canonical SHA-256 +
  optional HMAC-SHA256).
- Rejected iterations and exhausted loops integrate with the self-healing lane
  (``.factory/memory.jsonl`` lessons and ``.factory/steering-queue.json``).
- The verdict core is written in Rattle (``rattle-loops/src/lib.rt``) and
  mirrored in Python below.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import hmac
import inspect
import io
import json
import os
import re
import subprocess
import tempfile
import time
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .models import utc_now_iso

RECEIPT_SCHEMA_VERSION = "1.0"
CHAIN_GENESIS = "0" * 64
_TODO_COMMENT_RE = re.compile(r"\b(?:TODO|FIXME|XXX)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Verdict Core (mirrors rattle-loops/src/lib.rt)
# ---------------------------------------------------------------------------


def iteration_is_approved(
    criteria_total: int,
    criteria_passed: int,
    criteria_failed: int,
    checker_distinct: bool,
    evidence_hashed: bool,
) -> bool:
    """Mirror of ``iteration_is_approved`` in ``rattle-loops/src/lib.rt``."""
    return (
        criteria_total > 0
        and criteria_passed == criteria_total
        and criteria_failed == 0
        and bool(checker_distinct)
        and bool(evidence_hashed)
    )


def loop_is_done(
    criteria_total: int,
    criteria_passed: int,
    criteria_failed: int,
    checker_approved: bool,
    iterations_used: int,
    max_iterations: int,
    budget_exhausted: bool,
    chain_verified: bool,
    receipt_verified: bool,
) -> bool:
    """Mirror of ``loop_is_done`` in ``rattle-loops/src/lib.rt``."""
    return (
        criteria_total > 0
        and criteria_passed == criteria_total
        and criteria_failed == 0
        and bool(checker_approved)
        and iterations_used > 0
        and iterations_used <= max_iterations
        and not bool(budget_exhausted)
        and bool(chain_verified)
        and bool(receipt_verified)
    )


def loop_demo_is_win(
    half_done_rejected: bool,
    final_done: bool,
    all_criteria_verified: bool,
    budget_exhaustion_rejected: bool,
    chain_verified: bool,
    tamper_detected: bool,
    heal_lessons_recorded: int,
) -> bool:
    """Mirror of ``loop_demo_is_win`` in ``rattle-loops/src/lib.rt``."""
    return (
        bool(half_done_rejected)
        and bool(final_done)
        and bool(all_criteria_verified)
        and bool(budget_exhaustion_rejected)
        and bool(chain_verified)
        and bool(tamper_detected)
        and heal_lessons_recorded > 0
    )


# ---------------------------------------------------------------------------
# Canonical Hashing & Signing
# ---------------------------------------------------------------------------


def _canonical_json_bytes(data: Any) -> bytes:
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_json(data: Any) -> str:
    return _sha256_bytes(_canonical_json_bytes(data))


def _chain_entry_hash(prev_hash: str, payload_sha256: str) -> str:
    return _sha256_text(f"{prev_hash}:{payload_sha256}")


def _resolve_hmac_key(key: str | None = None) -> str:
    if key is not None:
        return key
    return os.environ.get("SF_RECEIPT_KEY", "")


# ---------------------------------------------------------------------------
# Loop Specification & Protocol Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a maker or checker agent participating in a loop."""

    name: str
    role: str  # "maker" | "checker"
    model_tier: str = "helium"
    instructions: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "model_tier": self.model_tier,
            "instructions": self.instructions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentConfig":
        return cls(
            name=str(data.get("name", "")).strip(),
            role=str(data.get("role", "")).strip().lower(),
            model_tier=str(data.get("model_tier", "helium")).strip(),
            instructions=str(data.get("instructions", "")),
        )


@dataclass(frozen=True)
class LoopBudget:
    """Resource and iteration ceiling for a maker-checker loop."""

    max_iterations: int = 5
    max_tokens: int = 20_000
    max_seconds: float = 120.0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.max_iterations < 1:
            errors.append(f"max_iterations must be >= 1 (got {self.max_iterations})")
        if self.max_tokens <= 0:
            errors.append(f"max_tokens must be > 0 (got {self.max_tokens})")
        if self.max_seconds <= 0.0:
            errors.append(f"max_seconds must be > 0 (got {self.max_seconds})")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_iterations": int(self.max_iterations),
            "max_tokens": int(self.max_tokens),
            "max_seconds": float(self.max_seconds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopBudget":
        return cls(
            max_iterations=int(data.get("max_iterations", 5)),
            max_tokens=int(data.get("max_tokens", 20_000)),
            max_seconds=float(data.get("max_seconds", 120.0)),
        )


@dataclass
class MakerAttempt:
    """Deliverable produced by a maker agent in one loop iteration.

    ``notes`` represents private maker reasoning and is strictly excluded from
    checker evaluation so verification remains cold and proof-first.
    """

    iteration: int
    summary: str
    artifacts: dict[str, str]
    claims_done: bool = False
    tokens_used: int = 0
    duration_s: float = 0.0
    notes: str = ""

    def artifact_sha256(self) -> str:
        return _sha256_json(
            {str(k): str(v) for k, v in sorted(self.artifacts.items())}
        )

    def checker_view(self) -> "MakerAttempt":
        """Return a sanitized copy with private maker notes stripped."""
        return MakerAttempt(
            iteration=self.iteration,
            summary=self.summary,
            artifacts={str(k): str(v) for k, v in self.artifacts.items()},
            claims_done=self.claims_done,
            tokens_used=0,
            duration_s=0.0,
            notes="",
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "summary": self.summary,
            "artifact_files": sorted(self.artifacts.keys()),
            "artifact_sha256": self.artifact_sha256(),
            "claims_done": bool(self.claims_done),
            "tokens_used": int(self.tokens_used),
            "duration_s": round(float(self.duration_s), 6),
        }


CriterionVerifier = Callable[[MakerAttempt], tuple[bool, str, str]]


@dataclass
class Criterion:
    """Single deterministic completion criterion inside a contract."""

    id: str
    description: str
    kind: str = "callable"
    target: str = ""
    artifact: str = ""
    remediation: str = ""
    file_globs: list[str] = field(default_factory=lambda: ["*"])
    required: bool = True
    min_count: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    verifier: CriterionVerifier | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "description": self.description,
            "kind": self.kind,
            "target": self.target,
            "artifact": self.artifact,
            "remediation": self.remediation,
            "file_globs": list(self.file_globs),
            "required": bool(self.required),
            "min_count": int(self.min_count),
        }
        if self.config:
            data["config"] = dict(self.config)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Criterion":
        cfg = dict(data.get("config") or {})
        for extra_key in ("upstream_repo", "target_repo", "min_completeness_bps", "feature", "packs"):
            if extra_key in data and extra_key not in cfg:
                cfg[extra_key] = data[extra_key]
        return cls(
            id=str(data.get("id", "")).strip(),
            description=str(data.get("description", "")).strip(),
            kind=str(data.get("kind", "contains")).strip().lower(),
            target=str(data.get("target", "")),
            artifact=str(data.get("artifact", "")),
            remediation=str(data.get("remediation", "")),
            file_globs=[str(g) for g in (data.get("file_globs") or ["*"])],
            required=bool(data.get("required", True)),
            min_count=int(data.get("min_count", 1)),
            config=cfg,
        )


@dataclass
class CompletionCriteriaContract:
    """Sealed completion criteria contract verified by the checker agent."""

    contract_id: str
    summary: str
    criteria: list[Criterion]
    require_all: bool = True
    forbid_half_done: bool = True

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.contract_id.strip():
            errors.append("completion_criteria.contract_id must be non-empty")
        if not self.criteria:
            errors.append("completion_criteria must define at least one criterion")
        if not self.require_all:
            errors.append("completion_criteria.require_all must be True (never allow partial completion)")
        if not self.forbid_half_done:
            errors.append("completion_criteria.forbid_half_done must be True")
        seen_ids: set[str] = set()
        valid_kinds = {
            "callable",
            "contains",
            "not_contains",
            "regex",
            "not_regex",
            "min_assertions",
            "ban_hygiene",
            "python_exec",
            "command",
            "teardown_completeness",
        }
        for c in self.criteria:
            if not c.id.strip():
                errors.append("criterion id must be non-empty")
            elif c.id in seen_ids:
                errors.append(f"duplicate criterion id: {c.id}")
            seen_ids.add(c.id)
            if not c.description.strip():
                errors.append(f"criterion '{c.id}' description must be non-empty")
            if c.kind not in valid_kinds:
                errors.append(f"criterion '{c.id}' has unsupported kind '{c.kind}'")
            if c.kind == "callable" and c.verifier is None:
                errors.append(f"criterion '{c.id}' kind='callable' requires a verifier function")
            if not c.required:
                errors.append(f"criterion '{c.id}' must be required=True under strict completion contract")
        return errors

    def contract_sha256(self) -> str:
        return _sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "summary": self.summary,
            "require_all": bool(self.require_all),
            "forbid_half_done": bool(self.forbid_half_done),
            "criteria": [c.to_dict() for c in self.criteria],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompletionCriteriaContract":
        return cls(
            contract_id=str(data.get("contract_id", "contract-1")).strip(),
            summary=str(data.get("summary", "")).strip(),
            criteria=[Criterion.from_dict(c) for c in (data.get("criteria") or [])],
            require_all=bool(data.get("require_all", True)),
            forbid_half_done=bool(data.get("forbid_half_done", True)),
        )


@dataclass
class LoopSpec:
    """Complete specification for a verified maker-checker loop."""

    loop_id: str
    goal: str
    maker: AgentConfig
    checker: AgentConfig
    completion_criteria: CompletionCriteriaContract
    budget: LoopBudget = field(default_factory=LoopBudget)
    record_heal_lessons: bool = True
    tags: list[str] = field(default_factory=list)

    def checker_is_distinct(self) -> bool:
        m_name = self.maker.name.strip().lower()
        c_name = self.checker.name.strip().lower()
        return bool(m_name and c_name and m_name != c_name and self.maker.role == "maker" and self.checker.role == "checker")

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.loop_id.strip():
            errors.append("loop_id must be non-empty")
        if not self.goal.strip():
            errors.append("goal must be non-empty")
        if not self.maker.name.strip():
            errors.append("maker.name must be non-empty")
        if self.maker.role != "maker":
            errors.append(f"maker.role must be 'maker' (got '{self.maker.role}')")
        if not self.checker.name.strip():
            errors.append("checker.name must be non-empty")
        if self.checker.role != "checker":
            errors.append(f"checker.role must be 'checker' (got '{self.checker.role}')")
        if self.maker.name.strip().lower() == self.checker.name.strip().lower() and self.maker.name.strip():
            errors.append(
                f"maker and checker must have distinct identities (both are '{self.maker.name}')"
            )
        errors.extend(self.completion_criteria.validate())
        errors.extend(self.budget.validate())
        return errors

    def spec_sha256(self) -> str:
        return _sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "goal": self.goal,
            "maker": self.maker.to_dict(),
            "checker": self.checker.to_dict(),
            "completion_criteria": self.completion_criteria.to_dict(),
            "budget": self.budget.to_dict(),
            "record_heal_lessons": bool(self.record_heal_lessons),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopSpec":
        return cls(
            loop_id=str(data.get("loop_id", "LOOP-01")).strip(),
            goal=str(data.get("goal", "")).strip(),
            maker=AgentConfig.from_dict(data.get("maker") or {"name": "helium-maker", "role": "maker"}),
            checker=AgentConfig.from_dict(data.get("checker") or {"name": "neon-checker", "role": "checker", "model_tier": "neon"}),
            completion_criteria=CompletionCriteriaContract.from_dict(data.get("completion_criteria") or {}),
            budget=LoopBudget.from_dict(data.get("budget") or {}),
            record_heal_lessons=bool(data.get("record_heal_lessons", True)),
            tags=[str(t) for t in (data.get("tags") or [])],
        )


@dataclass
class CriterionResult:
    """Deterministic verification outcome for a single criterion."""

    criterion_id: str
    description: str
    passed: bool
    evidence: str
    evidence_sha256: str
    failure_reason: str = ""
    remediation: str = ""
    file_globs: list[str] = field(default_factory=lambda: ["*"])
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "description": self.description,
            "passed": bool(self.passed),
            "evidence": self.evidence,
            "evidence_sha256": self.evidence_sha256,
            "failure_reason": self.failure_reason,
            "remediation": self.remediation,
            "file_globs": list(self.file_globs),
            "duration_ms": round(float(self.duration_ms), 3),
        }


@dataclass
class CheckerVerdict:
    """Independent checker verdict over all criteria for one iteration."""

    iteration: int
    approved: bool
    criteria_total: int
    criteria_passed: int
    criteria_failed: int
    results: list[CriterionResult]
    half_done_detected: bool
    tokens_used: int = 0
    duration_s: float = 0.0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "approved": bool(self.approved),
            "criteria_total": self.criteria_total,
            "criteria_passed": self.criteria_passed,
            "criteria_failed": self.criteria_failed,
            "half_done_detected": bool(self.half_done_detected),
            "tokens_used": int(self.tokens_used),
            "duration_s": round(float(self.duration_s), 6),
            "summary": self.summary,
            "results": [r.to_dict() for r in self.results],
        }


@dataclass
class FailurePacket:
    """Structured rejection packet sent from checker back to maker."""

    loop_id: str
    iteration: int
    failed_criteria: list[dict[str, str]]
    passed_criteria_ids: list[str]
    half_done_detected: bool
    remaining_iterations: int
    remaining_tokens: int
    remaining_seconds: float
    must_not_weaken_criteria: bool = True
    packet_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.packet_sha256:
            body = {
                "loop_id": self.loop_id,
                "iteration": self.iteration,
                "failed_criteria": self.failed_criteria,
                "passed_criteria_ids": self.passed_criteria_ids,
                "half_done_detected": self.half_done_detected,
                "remaining_iterations": self.remaining_iterations,
                "remaining_tokens": self.remaining_tokens,
                "remaining_seconds": round(self.remaining_seconds, 3),
                "must_not_weaken_criteria": self.must_not_weaken_criteria,
            }
            self.packet_sha256 = _sha256_json(body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "iteration": self.iteration,
            "failed_criteria": list(self.failed_criteria),
            "passed_criteria_ids": list(self.passed_criteria_ids),
            "half_done_detected": bool(self.half_done_detected),
            "remaining_iterations": int(self.remaining_iterations),
            "remaining_tokens": int(self.remaining_tokens),
            "remaining_seconds": round(float(self.remaining_seconds), 3),
            "must_not_weaken_criteria": bool(self.must_not_weaken_criteria),
            "packet_sha256": self.packet_sha256,
        }


MakerCallable = Callable[[LoopSpec, int, FailurePacket | None], MakerAttempt]
CheckerCallable = Callable[[LoopSpec, MakerAttempt], CheckerVerdict]


# ---------------------------------------------------------------------------
# Deterministic Criterion Evaluators (Cold Independent Checker)
# ---------------------------------------------------------------------------


def _select_artifact_text(attempt: MakerAttempt, artifact_name: str) -> str:
    if artifact_name:
        return attempt.artifacts.get(artifact_name, "")
    return "\n\n".join(
        f"### {name}\n{content}"
        for name, content in sorted(attempt.artifacts.items())
    )


def _check_python_hygiene(code: str) -> list[str]:
    """Detect silent except/pass handlers and shipped TODO/FIXME comments."""
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                issues.append(f"line {node.lineno}: bare 'except:' handler is forbidden")
            if len(node.body) == 1:
                stmt = node.body[0]
                if isinstance(stmt, (ast.Pass, ast.Continue)):
                    issues.append(f"line {node.lineno}: silent except/pass swallows errors")
                elif (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is Ellipsis
                ):
                    issues.append(f"line {node.lineno}: silent except/... swallows errors")

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
        for tok in tokens:
            if tok.type == tokenize.COMMENT and _TODO_COMMENT_RE.search(tok.string):
                issues.append(
                    f"line {tok.start[0]}: unfinished placeholder comment ({tok.string.strip()})"
                )
    except tokenize.TokenError as exc:
        issues.append(f"tokenize error: {exc}")

    return issues


def _count_python_assertions(code: str) -> tuple[int, str]:
    """Count real assert statements and unittest self.assert* calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return 0, f"syntax error at line {exc.lineno}: {exc.msg}"

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            count += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr.startswith("assert"):
                count += 1
    return count, ""


def _evaluate_single_criterion(
    criterion: Criterion,
    attempt: MakerAttempt,
) -> CriterionResult:
    start = time.perf_counter()
    passed = False
    evidence = ""
    failure_reason = ""

    if criterion.kind == "callable":
        if criterion.verifier is None:
            passed = False
            failure_reason = "callable criterion missing verifier"
            evidence = failure_reason
        else:
            try:
                ok, ev, reason = criterion.verifier(attempt)
                passed = bool(ok)
                evidence = str(ev)
                failure_reason = "" if passed else (str(reason) or str(ev) or "criterion failed")
            except Exception as exc:
                passed = False
                failure_reason = f"verifier raised {type(exc).__name__}: {exc}"
                evidence = failure_reason

    elif criterion.kind == "contains":
        text = _select_artifact_text(attempt, criterion.artifact)
        passed = criterion.target in text
        evidence = f"substring {criterion.target!r} {'found' if passed else 'missing'} in {criterion.artifact or 'artifacts'}"
        if not passed:
            failure_reason = f"expected substring {criterion.target!r} not found"

    elif criterion.kind == "not_contains":
        text = _select_artifact_text(attempt, criterion.artifact)
        passed = criterion.target not in text
        evidence = f"forbidden substring {criterion.target!r} {'absent' if passed else 'present'}"
        if not passed:
            failure_reason = f"forbidden substring {criterion.target!r} found in output"

    elif criterion.kind == "regex":
        text = _select_artifact_text(attempt, criterion.artifact)
        m = re.search(criterion.target, text, flags=re.MULTILINE)
        passed = m is not None
        evidence = f"regex {criterion.target!r} {'matched' if passed else 'did not match'}"
        if not passed:
            failure_reason = f"required pattern {criterion.target!r} not matched"

    elif criterion.kind == "not_regex":
        text = _select_artifact_text(attempt, criterion.artifact)
        m = re.search(criterion.target, text, flags=re.MULTILINE)
        passed = m is None
        evidence = f"forbidden regex {criterion.target!r} {'absent' if passed else f'matched {m.group(0)!r}'}"
        if not passed:
            failure_reason = f"forbidden pattern {criterion.target!r} matched"

    elif criterion.kind == "min_assertions":
        code = _select_artifact_text(attempt, criterion.artifact)
        count, err = _count_python_assertions(code)
        if err:
            passed = False
            failure_reason = err
            evidence = err
        else:
            passed = count >= criterion.min_count
            evidence = f"counted {count} assertion(s) (required >= {criterion.min_count})"
            if not passed:
                failure_reason = (
                    f"insufficient assertions: found {count}, required >= {criterion.min_count}"
                )

    elif criterion.kind == "ban_hygiene":
        from .bans import BUILTIN_PACKS, DEFAULT_PACKS, scan_file_for_rule

        code_exts = (".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs")
        if criterion.artifact:
            target_files = {criterion.artifact: attempt.artifacts.get(criterion.artifact, "")}
        else:
            target_files = {
                k: v
                for k, v in sorted(attempt.artifacts.items())
                if k.endswith(code_exts)
            }
        packs_cfg = criterion.config.get("packs") if isinstance(criterion.config, dict) else None
        active_packs = tuple(packs_cfg) if isinstance(packs_cfg, (list, tuple)) and packs_cfg else DEFAULT_PACKS
        ban_rules = [
            rule
            for pack in active_packs
            for rule in BUILTIN_PACKS.get(str(pack), ())
        ]

        all_issues: list[str] = []
        if not target_files:
            all_issues.append("no Python artifacts produced to audit")
        for fname, src in target_files.items():
            ban_hit_lines: set[int] = set()
            for rule in ban_rules:
                for violation in scan_file_for_rule(fname, src, rule, added_lines=None):
                    if violation.severity == "error":
                        ban_hit_lines.add(violation.line)
                        all_issues.append(violation.format_lint())
            if fname.endswith(".py"):
                for iss in _check_python_hygiene(src):
                    m_ln = re.match(r"line (\d+):", iss)
                    if m_ln and int(m_ln.group(1)) in ban_hit_lines:
                        continue
                    all_issues.append(f"{fname}: {iss}")
        passed = len(all_issues) == 0
        if passed:
            evidence = (
                f"hygiene & ban audit passed across {len(target_files)} file(s) "
                f"({len(ban_rules)} ban rules checked, 0 violations)"
            )
        else:
            failure_reason = "; ".join(all_issues)
            evidence = f"hygiene violations ({len(all_issues)}): {failure_reason}"

    elif criterion.kind == "teardown_completeness":
        cfg: dict[str, Any] = dict(criterion.config) if isinstance(criterion.config, dict) else {}
        if criterion.target.strip().startswith("{"):
            try:
                parsed_target = json.loads(criterion.target)
                if isinstance(parsed_target, dict):
                    for k, v in parsed_target.items():
                        cfg.setdefault(k, v)
            except json.JSONDecodeError as exc:
                passed = False
                failure_reason = f"invalid JSON in teardown_completeness target: {exc}"
                evidence = failure_reason
        if not failure_reason:
            upstream_repo = str(cfg.get("upstream_repo", "")).strip()
            target_repo = str(cfg.get("target_repo", "")).strip()
            min_bps = int(cfg.get("min_completeness_bps", 9000))
            if not upstream_repo or not target_repo:
                passed = False
                failure_reason = "teardown_completeness requires non-empty upstream_repo and target_repo"
                evidence = failure_reason
            else:
                try:
                    from .teardown import audit_teardown_completeness
                except ImportError as exc:
                    passed = False
                    failure_reason = f"audit_teardown_completeness unavailable: {exc}"
                    evidence = failure_reason
                else:
                    try:
                        sig = inspect.signature(audit_teardown_completeness)
                        call_kwargs: dict[str, Any] = {}
                        if "min_completeness_bps" in sig.parameters:
                            call_kwargs["min_completeness_bps"] = min_bps
                        for opt_key in ("feature", "features", "signing_key"):
                            if opt_key in cfg and opt_key in sig.parameters:
                                call_kwargs[opt_key] = cfg[opt_key]
                        audit_res = audit_teardown_completeness(
                            Path(upstream_repo),
                            Path(target_repo),
                            **call_kwargs,
                        )
                        if not isinstance(audit_res, dict):
                            passed = False
                            failure_reason = "audit_teardown_completeness returned non-dict result"
                            evidence = failure_reason
                        else:
                            bps_raw = audit_res.get("completeness_bps")
                            bps_val = int(bps_raw) if bps_raw is not None else None
                            verdict_str = str(audit_res.get("verdict", "")).lower()
                            if "verdict" in audit_res:
                                verdict_ok = verdict_str == "win"
                            elif "passed" in audit_res:
                                verdict_ok = bool(audit_res["passed"])
                            else:
                                verdict_ok = True
                            bps_ok = True if bps_val is None else (bps_val >= min_bps)
                            passed = verdict_ok and bps_ok
                            bps_label = f"{bps_val}bps" if bps_val is not None else "n/a"
                            if passed:
                                evidence = (
                                    f"teardown completeness passed ({bps_label} >= {min_bps}bps, "
                                    f"verdict={verdict_str or 'ok'})"
                                )
                            else:
                                missing = audit_res.get("missing_items") or audit_res.get("reasons") or []
                                detail = f"; details={missing[:5]}" if missing else ""
                                failure_reason = (
                                    f"teardown completeness failed ({bps_label} < {min_bps}bps or "
                                    f"verdict={verdict_str or 'rejected'}){detail}"
                                )
                                evidence = failure_reason
                    except Exception as exc:
                        passed = False
                        failure_reason = f"audit_teardown_completeness raised {type(exc).__name__}: {exc}"
                        evidence = failure_reason

    elif criterion.kind == "python_exec":
        ns: dict[str, Any] = {}
        try:
            if criterion.artifact:
                src = attempt.artifacts.get(criterion.artifact, "")
                if not src.strip():
                    raise ValueError(f"missing artifact '{criterion.artifact}'")
                exec(compile(src, criterion.artifact, "exec"), ns, ns)
            else:
                for fname, src in sorted(attempt.artifacts.items()):
                    if fname.endswith(".py"):
                        exec(compile(src, fname, "exec"), ns, ns)
            exec(compile(criterion.target, f"<criterion:{criterion.id}>", "exec"), ns, ns)
            passed = True
            evidence = f"python_exec criterion '{criterion.id}' assertions passed"
        except Exception as exc:
            passed = False
            failure_reason = f"{type(exc).__name__}: {exc}"
            evidence = f"python_exec failed: {failure_reason}"

    elif criterion.kind == "command":
        from .runners import sanitized_env

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for fname, content in attempt.artifacts.items():
                rel = Path(fname)
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                target_path = root / rel
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(content, encoding="utf-8")
            try:
                proc = subprocess.run(
                    criterion.target,
                    shell=True,
                    cwd=str(root),
                    env=sanitized_env(),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                passed = proc.returncode == 0
                out = (proc.stdout + proc.stderr).strip()[-600:]
                evidence = f"exit={proc.returncode} {out}".strip()
                if not passed:
                    failure_reason = f"command exited {proc.returncode}: {out or 'no output'}"
            except subprocess.TimeoutExpired:
                passed = False
                failure_reason = "verification command timed out after 30s"
                evidence = failure_reason

    else:
        passed = False
        failure_reason = f"unsupported criterion kind '{criterion.kind}'"
        evidence = failure_reason

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    ev_hash = _sha256_text(f"{criterion.id}:{passed}:{evidence}")
    return CriterionResult(
        criterion_id=criterion.id,
        description=criterion.description,
        passed=passed,
        evidence=evidence,
        evidence_sha256=ev_hash,
        failure_reason=failure_reason,
        remediation="" if passed else (criterion.remediation or f"Satisfy criterion '{criterion.id}': {criterion.description}"),
        file_globs=list(criterion.file_globs),
        duration_ms=elapsed_ms,
    )


def default_checker(spec: LoopSpec, attempt: MakerAttempt) -> CheckerVerdict:
    """Cold independent checker: verifies every completion criterion deterministically.

    Never reads ``attempt.notes`` and never trusts ``attempt.claims_done``.
    """
    start = time.perf_counter()
    clean_attempt = attempt.checker_view()
    results = [
        _evaluate_single_criterion(criterion, clean_attempt)
        for criterion in spec.completion_criteria.criteria
    ]
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    failed_count = total - passed_count
    all_hashed = all(len(r.evidence_sha256) == 64 for r in results)

    approved = iteration_is_approved(
        criteria_total=total,
        criteria_passed=passed_count,
        criteria_failed=failed_count,
        checker_distinct=spec.checker_is_distinct(),
        evidence_hashed=all_hashed,
    )
    half_done = (not approved) and (attempt.claims_done or passed_count > 0)
    duration_s = time.perf_counter() - start
    # Deterministic zero-token accounting when running offline verifiers
    checker_tokens = max(0, sum(len(r.evidence) // 4 for r in results))

    if approved:
        summary = f"APPROVED: {passed_count}/{total} completion criteria verified."
    else:
        failed_ids = ", ".join(r.criterion_id for r in results if not r.passed)
        tag = "HALF-DONE REJECTED" if half_done else "REJECTED"
        summary = f"{tag}: {passed_count}/{total} passed; failing=[{failed_ids}]"

    return CheckerVerdict(
        iteration=attempt.iteration,
        approved=approved,
        criteria_total=total,
        criteria_passed=passed_count,
        criteria_failed=failed_count,
        results=results,
        half_done_detected=half_done,
        tokens_used=checker_tokens,
        duration_s=duration_s,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Hash-Chained Loop Receipts & Offline Verification
# ---------------------------------------------------------------------------


def build_chain_link(
    *,
    iteration: int,
    prev_hash: str,
    attempt: MakerAttempt,
    verdict: CheckerVerdict,
    failure_packet: FailurePacket | None,
    tokens_used_cumulative: int,
    elapsed_s_cumulative: float,
) -> dict[str, Any]:
    """Construct one immutable hash-chain link for a completed iteration."""
    payload = {
        "iteration": iteration,
        "artifact_sha256": attempt.artifact_sha256(),
        "maker_claims_done": bool(attempt.claims_done),
        "criteria_total": verdict.criteria_total,
        "criteria_passed": verdict.criteria_passed,
        "criteria_failed": verdict.criteria_failed,
        "approved": bool(verdict.approved),
        "half_done_detected": bool(verdict.half_done_detected),
        "evidence_digests": {r.criterion_id: r.evidence_sha256 for r in verdict.results},
        "failure_packet_sha256": failure_packet.packet_sha256 if failure_packet else "",
        "tokens_used_cumulative": int(tokens_used_cumulative),
        "elapsed_s_cumulative": round(float(elapsed_s_cumulative), 6),
    }
    payload_sha256 = _sha256_json(payload)
    entry_hash = _chain_entry_hash(prev_hash, payload_sha256)
    return {
        "iteration": iteration,
        "prev_hash": prev_hash,
        "payload": payload,
        "payload_sha256": payload_sha256,
        "entry_hash": entry_hash,
    }


def verify_hash_chain(chain: list[dict[str, Any]], expected_head: str) -> tuple[bool, list[str]]:
    """Verify every link in an iteration hash chain from genesis to head."""
    errors: list[str] = []
    prev = CHAIN_GENESIS

    if not chain:
        if not hmac.compare_digest(expected_head, CHAIN_GENESIS):
            errors.append(
                f"empty chain must have chain_head == genesis ({CHAIN_GENESIS[:12]}...), got {expected_head[:12]}..."
            )
        return len(errors) == 0, errors

    for idx, link in enumerate(chain, start=1):
        if not isinstance(link, dict):
            errors.append(f"chain[{idx}]: link is not a JSON object")
            continue
        if int(link.get("iteration", -1)) != idx:
            errors.append(f"chain[{idx}]: expected iteration={idx}, got {link.get('iteration')}")
        link_prev = str(link.get("prev_hash", ""))
        if not hmac.compare_digest(link_prev, prev):
            errors.append(f"chain[{idx}]: prev_hash mismatch (broken chain link)")
        payload = link.get("payload")
        if not isinstance(payload, dict):
            errors.append(f"chain[{idx}]: missing payload dict")
            continue
        expected_payload_hash = _sha256_json(payload)
        recorded_payload_hash = str(link.get("payload_sha256", ""))
        if not hmac.compare_digest(recorded_payload_hash, expected_payload_hash):
            errors.append(f"chain[{idx}]: payload_sha256 mismatch (iteration payload tampered)")
        expected_entry_hash = _chain_entry_hash(link_prev, expected_payload_hash)
        recorded_entry_hash = str(link.get("entry_hash", ""))
        if not hmac.compare_digest(recorded_entry_hash, expected_entry_hash):
            errors.append(f"chain[{idx}]: entry_hash mismatch")
        prev = recorded_entry_hash

    if not hmac.compare_digest(prev, str(expected_head)):
        errors.append("chain_head does not match final chain link entry_hash")

    return len(errors) == 0, errors


def build_loop_receipt(
    *,
    spec: LoopSpec,
    status: str,
    verdict: str,
    done: bool,
    criteria_total: int,
    criteria_passed: int,
    criteria_failed: int,
    checker_approved: bool,
    budget_exhausted: bool,
    tokens_used: int,
    elapsed_s: float,
    iterations_used: int,
    chain: list[dict[str, Any]],
    hmac_key: str | None = None,
) -> dict[str, Any]:
    """Build a canonical offline-verifiable LoopReceipt binding the hash chain."""
    chain_head = chain[-1]["entry_hash"] if chain else CHAIN_GENESIS
    all_verified = (
        criteria_total > 0
        and criteria_passed == criteria_total
        and criteria_failed == 0
        and bool(checker_approved)
    )
    payload = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "kind": "rattle-loops",
        "generated_at": utc_now_iso(),
        "loop_id": spec.loop_id,
        "goal": spec.goal,
        "spec_sha256": spec.spec_sha256(),
        "contract_sha256": spec.completion_criteria.contract_sha256(),
        "maker": spec.maker.name,
        "checker": spec.checker.name,
        "status": status,
        "verdict": verdict,
        "done": bool(done),
        "criteria_total": int(criteria_total),
        "criteria_passed": int(criteria_passed),
        "criteria_failed": int(criteria_failed),
        "all_criteria_verified": bool(all_verified),
        "checker_approved": bool(checker_approved),
        "budget_exhausted": bool(budget_exhausted),
        "tokens_used": int(tokens_used),
        "max_tokens": int(spec.budget.max_tokens),
        "elapsed_s": round(float(elapsed_s), 6),
        "max_seconds": float(spec.budget.max_seconds),
        "iterations_used": int(iterations_used),
        "max_iterations": int(spec.budget.max_iterations),
        "chain_genesis": CHAIN_GENESIS,
        "chain_head": chain_head,
        "chain_length": len(chain),
        "chain": chain,
    }
    payload_sha256 = _sha256_json(payload)
    key = _resolve_hmac_key(hmac_key)
    sig = (
        hmac.new(key.encode("utf-8"), _canonical_json_bytes(payload), hashlib.sha256).hexdigest()
        if key
        else ""
    )
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "kind": "rattle-loops",
        "payload": payload,
        "payload_sha256": payload_sha256,
        "hmac_sha256": sig,
    }


def verify_loop_receipt(
    receipt: dict[str, Any],
    *,
    key: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify a LoopReceipt's digest, optional HMAC, hash chain, and done-invariant."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]

    if receipt.get("kind") != "rattle-loops":
        errors.append(f"unexpected receipt kind: {receipt.get('kind')!r}")

    payload = receipt.get("payload")
    if not isinstance(payload, dict):
        return False, errors + ["receipt missing payload object"]

    expected_sha = _sha256_json(payload)
    recorded_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(recorded_sha, expected_sha):
        errors.append("receipt payload_sha256 mismatch (tampered payload)")

    secret = _resolve_hmac_key(key)
    recorded_hmac = str(receipt.get("hmac_sha256", ""))
    if secret:
        expected_hmac = hmac.new(
            secret.encode("utf-8"),
            _canonical_json_bytes(payload),
            hashlib.sha256,
        ).hexdigest()
        if not recorded_hmac or not hmac.compare_digest(recorded_hmac, expected_hmac):
            errors.append("receipt hmac_sha256 signature verification failed")
    elif recorded_hmac and key is not None:
        errors.append("receipt contains hmac_sha256 but empty key was supplied")

    if payload.get("chain_genesis") != CHAIN_GENESIS:
        errors.append("receipt chain_genesis is not 64 zero hex digits")

    chain = payload.get("chain")
    if not isinstance(chain, list):
        errors.append("receipt missing chain list")
        chain_ok = False
    else:
        if int(payload.get("chain_length", -1)) != len(chain):
            errors.append(
                f"chain_length mismatch: recorded {payload.get('chain_length')} vs actual {len(chain)}"
            )
        chain_ok, chain_errs = verify_hash_chain(chain, str(payload.get("chain_head", "")))
        errors.extend(chain_errs)

    # Enforce Rattle contract invariant: done implies criteria verified & approved
    done_flag = bool(payload.get("done"))
    verdict = str(payload.get("verdict", ""))
    status = str(payload.get("status", ""))
    claims_done = done_flag or verdict == "win" or status == "done"

    if claims_done:
        ct = int(payload.get("criteria_total", 0))
        cp = int(payload.get("criteria_passed", 0))
        cf = int(payload.get("criteria_failed", 0))
        approved = bool(payload.get("checker_approved"))
        iters = int(payload.get("iterations_used", 0))
        max_iters = int(payload.get("max_iterations", 0))
        exhausted = bool(payload.get("budget_exhausted"))

        if not loop_is_done(
            criteria_total=ct,
            criteria_passed=cp,
            criteria_failed=cf,
            checker_approved=approved,
            iterations_used=iters,
            max_iterations=max_iters,
            budget_exhausted=exhausted,
            chain_verified=chain_ok,
            receipt_verified=True,
        ):
            errors.append(
                "contract violation: receipt claims done/win without 100% verified criteria, approval, and valid budget/chain"
            )
        if not bool(payload.get("all_criteria_verified")):
            errors.append("contract violation: done receipt has all_criteria_verified=False")
        if isinstance(chain, list) and chain:
            last_p = chain[-1].get("payload") or {}
            if not last_p.get("approved") or int(last_p.get("criteria_passed", -1)) != ct or int(last_p.get("criteria_failed", -1)) != 0:
                errors.append("contract violation: final hash-chain link is not checker-approved with 100% criteria passed")
        else:
            errors.append("contract violation: done receipt cannot have empty hash chain")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Heal Integration (Failed Loop Lessons -> .factory/memory.jsonl & steering)
# ---------------------------------------------------------------------------


def record_loop_heal_lessons(
    repo: Path,
    loop_result: dict[str, Any],
) -> dict[str, Any]:
    """Record lessons from rejected loop iterations and exhausted loops into the heal lane."""
    from .learning import add_steering_item, classify_failure
    from .ledger import FactoryLedger

    root = Path(repo).resolve()
    ledger = FactoryLedger(root / ".factory")
    recorded: list[dict[str, Any]] = []
    steering_added = False

    loop_id = str(loop_result.get("loop_id", "LOOP"))
    for it in loop_result.get("iterations") or []:
        verdict = it.get("checker_verdict") or {}
        if verdict.get("approved"):
            continue
        for res in verdict.get("results") or []:
            if res.get("passed"):
                continue
            cid = str(res.get("criterion_id", "criterion"))
            reason = str(res.get("failure_reason") or res.get("evidence") or "criterion failed")
            remediation = str(res.get("remediation") or f"Satisfy criterion {cid}")
            globs = list(res.get("file_globs") or ["*"])
            sig = f"loop criterion {cid} failed: {reason}"
            classified = classify_failure(f"{cid} {reason} {remediation}")
            lesson_text = (
                f"Loop {loop_id} criterion '{cid}' rejected: {reason}. "
                f"Remediation: {remediation}"
            )
            lesson = ledger.record_lesson(
                signature=sig,
                file_globs=globs,
                lesson_text=lesson_text,
                category=classified["category"],
                fix_guidance=remediation,
            )
            recorded.append({
                "lesson_id": lesson.id,
                "criterion_id": cid,
                "hit_count": lesson.hit_count,
                "category": classified["category"],
                "heal_action": classified["heal_action"],
                "auto_apply": classified["auto_apply"],
                "needs_human": classified["needs_human"],
            })

    if not loop_result.get("done"):
        status = str(loop_result.get("status", "incomplete"))
        goal = str(loop_result.get("goal", ""))
        sig = f"loop exhausted {status}: {goal[:80]}"
        lesson = ledger.record_lesson(
            signature=sig,
            file_globs=["*"],
            lesson_text=(
                f"Loop {loop_id} terminated incomplete ({status}) after "
                f"{loop_result.get('iterations_used', 0)}/{loop_result.get('max_iterations', 0)} iterations; "
                "never declare done on half work — narrow scope or steer maker."
            ),
            category="timeout" if "time" in status else "context" if "token" in status else "test",
            fix_guidance="Split goal into smaller verifiable steps or inspect failing FailurePacket before retrying.",
        )
        recorded.append({
            "lesson_id": lesson.id,
            "criterion_id": "LOOP_EXHAUSTED",
            "hit_count": lesson.hit_count,
            "category": lesson.category,
            "heal_action": "queue human steering; never accept half-done work",
            "auto_apply": False,
            "needs_human": True,
        })
        add_steering_item(
            root,
            {
                "order_id": loop_id,
                "lesson_id": lesson.id,
                "category": "loop_exhausted",
                "status": status,
                "goal": goal,
                "decision_needed": (
                    f"Loop {loop_id} halted ({status}) with "
                    f"{loop_result.get('criteria_passed', 0)}/{loop_result.get('criteria_total', 0)} criteria passed; "
                    "steer scope or budget before resuming."
                ),
            },
        )
        steering_added = True

    return {
        "repo": str(root),
        "lessons_recorded": len(recorded),
        "lessons": recorded,
        "steering_queued": steering_added,
        "memory_file": str(root / ".factory" / "memory.jsonl"),
    }


# ---------------------------------------------------------------------------
# Core Maker-Checker Loop Runner
# ---------------------------------------------------------------------------


def run_loop(
    spec: LoopSpec,
    maker_fn: MakerCallable,
    checker_fn: CheckerCallable | None = None,
    *,
    repo: Path | None = None,
    hmac_key: str | None = None,
) -> dict[str, Any]:
    """Execute a maker-checker loop until all completion criteria pass or budget expires.

    Guarantees:
    - Never declares ``done=True`` when any criterion fails, budget is exhausted,
      or the hash chain / receipt fails verification.
    - Passes a structured ``FailurePacket`` from checker to maker after every rejection.
    - Records failed-iteration and exhaustion lessons into the heal lane when ``repo`` is set.
    """
    validation_errors = spec.validate()
    if validation_errors:
        receipt = build_loop_receipt(
            spec=spec,
            status="rejected_invalid_spec",
            verdict="rejected",
            done=False,
            criteria_total=len(spec.completion_criteria.criteria),
            criteria_passed=0,
            criteria_failed=len(spec.completion_criteria.criteria),
            checker_approved=False,
            budget_exhausted=False,
            tokens_used=0,
            elapsed_s=0.0,
            iterations_used=0,
            chain=[],
            hmac_key=hmac_key,
        )
        r_ok, r_errs = verify_loop_receipt(receipt, key=hmac_key)
        return {
            "loop_id": spec.loop_id,
            "goal": spec.goal,
            "status": "rejected_invalid_spec",
            "verdict": "rejected",
            "done": False,
            "validation_errors": validation_errors,
            "criteria_total": len(spec.completion_criteria.criteria),
            "criteria_passed": 0,
            "criteria_failed": len(spec.completion_criteria.criteria),
            "all_criteria_verified": False,
            "half_done_rejections": 0,
            "iterations_used": 0,
            "max_iterations": spec.budget.max_iterations,
            "tokens_used": 0,
            "max_tokens": spec.budget.max_tokens,
            "elapsed_s": 0.0,
            "max_seconds": spec.budget.max_seconds,
            "budget_exhausted": False,
            "iterations": [],
            "final_artifacts": {},
            "receipt": receipt,
            "receipt_verified": r_ok,
            "receipt_errors": r_errs,
            "heal_lessons": None,
        }

    checker = checker_fn or default_checker
    loop_start = time.perf_counter()
    tokens_used = 0
    chain: list[dict[str, Any]] = []
    iterations_log: list[dict[str, Any]] = []
    failure_packet: FailurePacket | None = None

    last_attempt: MakerAttempt | None = None
    last_verdict: CheckerVerdict | None = None
    half_done_rejections = 0
    budget_exhausted = False
    termination_status = "incomplete_max_iterations"

    for iteration in range(1, spec.budget.max_iterations + 1):
        elapsed_before = time.perf_counter() - loop_start
        if tokens_used >= spec.budget.max_tokens:
            budget_exhausted = True
            termination_status = "incomplete_token_budget"
            break
        if elapsed_before >= spec.budget.max_seconds:
            budget_exhausted = True
            termination_status = "incomplete_time_budget"
            break

        m_start = time.perf_counter()
        attempt = maker_fn(spec, iteration, failure_packet)
        if attempt.duration_s <= 0.0:
            attempt.duration_s = time.perf_counter() - m_start
        attempt.iteration = iteration
        last_attempt = attempt

        verdict = checker(spec, attempt)
        verdict.iteration = iteration
        last_verdict = verdict

        tokens_used += max(0, int(attempt.tokens_used)) + max(0, int(verdict.tokens_used))
        elapsed_now = time.perf_counter() - loop_start

        token_over = tokens_used > spec.budget.max_tokens
        time_over = elapsed_now > spec.budget.max_seconds

        if token_over or time_over:
            budget_exhausted = True
            termination_status = (
                "incomplete_token_budget" if token_over else "incomplete_time_budget"
            )
            # Budget ceiling violated: cannot approve completion
            if verdict.approved:
                verdict = CheckerVerdict(
                    iteration=verdict.iteration,
                    approved=False,
                    criteria_total=verdict.criteria_total,
                    criteria_passed=verdict.criteria_passed,
                    criteria_failed=verdict.criteria_failed,
                    results=verdict.results,
                    half_done_detected=False,
                    tokens_used=verdict.tokens_used,
                    duration_s=verdict.duration_s,
                    summary=f"REJECTED (budget exhausted: {termination_status})",
                )
                last_verdict = verdict

        if not verdict.approved:
            if verdict.half_done_detected:
                half_done_rejections += 1
            failed_entries = [
                {
                    "criterion_id": r.criterion_id,
                    "description": r.description,
                    "failure_reason": r.failure_reason,
                    "remediation": r.remediation,
                    "evidence": r.evidence,
                    "evidence_sha256": r.evidence_sha256,
                }
                for r in verdict.results
                if not r.passed
            ]
            passed_ids = [r.criterion_id for r in verdict.results if r.passed]
            failure_packet = FailurePacket(
                loop_id=spec.loop_id,
                iteration=iteration,
                failed_criteria=failed_entries,
                passed_criteria_ids=passed_ids,
                half_done_detected=verdict.half_done_detected,
                remaining_iterations=max(0, spec.budget.max_iterations - iteration),
                remaining_tokens=max(0, spec.budget.max_tokens - tokens_used),
                remaining_seconds=max(0.0, spec.budget.max_seconds - elapsed_now),
            )
        else:
            failure_packet = None

        prev_hash = chain[-1]["entry_hash"] if chain else CHAIN_GENESIS
        link = build_chain_link(
            iteration=iteration,
            prev_hash=prev_hash,
            attempt=attempt,
            verdict=verdict,
            failure_packet=failure_packet,
            tokens_used_cumulative=tokens_used,
            elapsed_s_cumulative=elapsed_now,
        )
        chain.append(link)
        iterations_log.append({
            "iteration": iteration,
            "maker_attempt": attempt.to_public_dict(),
            "checker_verdict": verdict.to_dict(),
            "failure_packet": failure_packet.to_dict() if failure_packet else None,
            "chain_link": {
                "prev_hash": link["prev_hash"],
                "payload_sha256": link["payload_sha256"],
                "entry_hash": link["entry_hash"],
            },
        })

        if verdict.approved and not budget_exhausted:
            termination_status = "done"
            break
        if budget_exhausted:
            break

    elapsed_total = time.perf_counter() - loop_start
    iterations_used = len(chain)
    criteria_total = len(spec.completion_criteria.criteria)
    criteria_passed = last_verdict.criteria_passed if last_verdict else 0
    criteria_failed = last_verdict.criteria_failed if last_verdict else criteria_total
    checker_approved = bool(last_verdict.approved) if last_verdict else False

    chain_head = chain[-1]["entry_hash"] if chain else CHAIN_GENESIS
    chain_ok, chain_errs = verify_hash_chain(chain, chain_head)

    provisional_done = loop_is_done(
        criteria_total=criteria_total,
        criteria_passed=criteria_passed,
        criteria_failed=criteria_failed,
        checker_approved=checker_approved,
        iterations_used=iterations_used,
        max_iterations=spec.budget.max_iterations,
        budget_exhausted=budget_exhausted,
        chain_verified=chain_ok,
        receipt_verified=True,
    )
    final_status = "done" if provisional_done else termination_status
    final_verdict = "win" if provisional_done else "rejected"

    receipt = build_loop_receipt(
        spec=spec,
        status=final_status,
        verdict=final_verdict,
        done=provisional_done,
        criteria_total=criteria_total,
        criteria_passed=criteria_passed,
        criteria_failed=criteria_failed,
        checker_approved=checker_approved,
        budget_exhausted=budget_exhausted,
        tokens_used=tokens_used,
        elapsed_s=elapsed_total,
        iterations_used=iterations_used,
        chain=chain,
        hmac_key=hmac_key,
    )
    receipt_ok, receipt_errs = verify_loop_receipt(receipt, key=hmac_key)

    final_done = loop_is_done(
        criteria_total=criteria_total,
        criteria_passed=criteria_passed,
        criteria_failed=criteria_failed,
        checker_approved=checker_approved,
        iterations_used=iterations_used,
        max_iterations=spec.budget.max_iterations,
        budget_exhausted=budget_exhausted,
        chain_verified=chain_ok,
        receipt_verified=receipt_ok,
    )
    if not final_done:
        final_verdict = "rejected"
        if final_status == "done":
            final_status = "rejected_receipt_verification"

    result: dict[str, Any] = {
        "loop_id": spec.loop_id,
        "goal": spec.goal,
        "maker": spec.maker.to_dict(),
        "checker": spec.checker.to_dict(),
        "status": final_status,
        "verdict": final_verdict,
        "done": final_done,
        "criteria_total": criteria_total,
        "criteria_passed": criteria_passed,
        "criteria_failed": criteria_failed,
        "all_criteria_verified": bool(
            criteria_total > 0 and criteria_passed == criteria_total and criteria_failed == 0 and checker_approved
        ),
        "half_done_rejections": half_done_rejections,
        "iterations_used": iterations_used,
        "max_iterations": spec.budget.max_iterations,
        "tokens_used": tokens_used,
        "max_tokens": spec.budget.max_tokens,
        "elapsed_s": round(elapsed_total, 6),
        "max_seconds": spec.budget.max_seconds,
        "budget_exhausted": budget_exhausted,
        "chain_verified": chain_ok,
        "chain_errors": chain_errs,
        "chain_head": chain_head,
        "chain_length": len(chain),
        "iterations": iterations_log,
        "final_artifacts": dict(last_attempt.artifacts) if last_attempt else {},
        "receipt": receipt,
        "receipt_verified": receipt_ok,
        "receipt_errors": receipt_errs,
        "heal_lessons": None,
    }

    if repo is not None and spec.record_heal_lessons:
        result["heal_lessons"] = record_loop_heal_lessons(repo, result)

    return result


# ---------------------------------------------------------------------------
# Declarative JSON Loop Spec Runner (sf loops run <spec.json>)
# ---------------------------------------------------------------------------


def run_loop_from_spec_file(
    spec_path: Path,
    *,
    repo: Path | None = None,
    hmac_key: str | None = None,
) -> dict[str, Any]:
    """Load a JSON loop spec (with optional scripted ``attempts``) and execute it."""
    raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    spec = LoopSpec.from_dict(raw)
    scripted_attempts = list(raw.get("attempts") or [])

    def _scripted_maker(
        _spec: LoopSpec,
        iteration: int,
        _failure_packet: FailurePacket | None,
    ) -> MakerAttempt:
        if not scripted_attempts:
            return MakerAttempt(
                iteration=iteration,
                summary="empty maker attempt (no scripted attempts supplied)",
                artifacts={},
                claims_done=False,
                tokens_used=50,
            )
        idx = min(iteration - 1, len(scripted_attempts) - 1)
        item = scripted_attempts[idx]
        return MakerAttempt(
            iteration=iteration,
            summary=str(item.get("summary", f"attempt {iteration}")),
            artifacts={str(k): str(v) for k, v in (item.get("artifacts") or {}).items()},
            claims_done=bool(item.get("claims_done", False)),
            tokens_used=int(item.get("tokens_used", 100)),
            notes=str(item.get("notes", "")),
        )

    return run_loop(spec, _scripted_maker, repo=repo, hmac_key=hmac_key)


# ---------------------------------------------------------------------------
# Multi-Stage SOP Workflow DAG (LoopGraph)
# ---------------------------------------------------------------------------


@dataclass
class StageNode:
    """Single stage node in a multi-stage maker-checker SOP workflow DAG."""

    id: str
    role: str  # e.g. "planner" | "implementer" | "reviewer" | "tester"
    maker: Callable[..., MakerAttempt]
    checker: CheckerCallable | None = None
    criteria: CompletionCriteriaContract | list[Criterion] = field(default_factory=list)
    next_stage: str | None = None
    rollback_stage: str | None = None
    max_stage_iterations: int = 3
    max_tokens: int = 20_000
    max_seconds: float = 120.0
    maker_name: str = ""
    checker_name: str = ""
    goal: str = ""

    def resolved_contract(self) -> CompletionCriteriaContract:
        if isinstance(self.criteria, CompletionCriteriaContract):
            return self.criteria
        return CompletionCriteriaContract(
            contract_id=f"{self.id}-contract",
            summary=self.goal or f"Completion criteria for stage '{self.id}' ({self.role})",
            criteria=list(self.criteria),
        )


def _invoke_stage_maker(
    maker_fn: Callable[..., MakerAttempt],
    spec: LoopSpec,
    iteration: int,
    failure_packet: FailurePacket | None,
    graph_context: dict[str, Any],
) -> MakerAttempt:
    try:
        params = list(inspect.signature(maker_fn).parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        positional_count = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
    except (TypeError, ValueError):
        has_varargs = False
        positional_count = 3
    if has_varargs or positional_count >= 4:
        return maker_fn(spec, iteration, failure_packet, graph_context)
    return maker_fn(spec, iteration, failure_packet)


class LoopGraph:
    """Multi-stage SOP workflow DAG with checker-gated transitions and rollback edges."""

    def __init__(
        self,
        nodes: Sequence[StageNode] | dict[str, StageNode],
        entry_stage: str,
    ) -> None:
        self.entry_stage = str(entry_stage).strip()
        self.nodes: dict[str, StageNode] = {}
        self._duplicate_ids: list[str] = []
        if isinstance(nodes, dict):
            for key, node in nodes.items():
                nid = str(node.id or key).strip()
                if nid in self.nodes:
                    self._duplicate_ids.append(nid)
                self.nodes[nid] = node
        else:
            for node in nodes:
                nid = str(node.id).strip()
                if nid in self.nodes:
                    self._duplicate_ids.append(nid)
                self.nodes[nid] = node

    def validate(self, max_total_iterations: int = 12) -> list[str]:
        errors: list[str] = []
        if max_total_iterations < 1:
            errors.append(f"max_total_iterations must be >= 1 (got {max_total_iterations})")
        if not self.nodes:
            errors.append("LoopGraph requires at least one StageNode")
            return errors
        for dup in self._duplicate_ids:
            errors.append(f"duplicate stage id: {dup}")
        if self.entry_stage not in self.nodes:
            errors.append(f"entry_stage '{self.entry_stage}' not found in graph nodes")
        for nid, node in self.nodes.items():
            if not nid:
                errors.append("StageNode.id must be non-empty")
            if not str(node.role).strip():
                errors.append(f"stage '{nid}' role must be non-empty")
            if not callable(node.maker):
                errors.append(f"stage '{nid}' maker must be callable")
            if node.max_stage_iterations < 1:
                errors.append(f"stage '{nid}' max_stage_iterations must be >= 1")
            if node.next_stage is not None and node.next_stage not in self.nodes:
                errors.append(f"stage '{nid}' next_stage '{node.next_stage}' not found in graph")
            if node.rollback_stage is not None and node.rollback_stage not in self.nodes:
                errors.append(f"stage '{nid}' rollback_stage '{node.rollback_stage}' not found in graph")
            contract_errs = node.resolved_contract().validate()
            for cerr in contract_errs:
                errors.append(f"stage '{nid}': {cerr}")
        return errors

    def run(
        self,
        max_total_iterations: int = 12,
        *,
        repo: Path | None = None,
        hmac_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute stages from ``entry_stage`` following ``next_stage`` and ``rollback_stage`` edges."""
        validation_errors = self.validate(max_total_iterations=max_total_iterations)
        if validation_errors:
            return {
                "verdict": "rejected",
                "status": "rejected_invalid_graph",
                "done": False,
                "validation_errors": validation_errors,
                "entry_stage": self.entry_stage,
                "final_stage": None,
                "total_iterations": 0,
                "max_total_iterations": max_total_iterations,
                "stages_completed": [],
                "stage_runs": [],
                "transitions": [],
                "rollbacks": [],
                "rollback_count": 0,
                "final_artifacts": {},
                "graph_sha256": _sha256_json(
                    {"status": "rejected_invalid_graph", "errors": validation_errors}
                ),
            }

        current_stage: str | None = self.entry_stage
        last_stage: str | None = None
        total_iterations = 0
        stage_runs: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        rollbacks: list[dict[str, Any]] = []
        accumulated_artifacts: dict[str, str] = {}
        pending_failure_packet: FailurePacket | None = None
        last_rollback_from: str | None = None
        stage_visit_counts: dict[str, int] = {}
        final_status = "incomplete_max_total_iterations"
        done = False

        while current_stage is not None and total_iterations < max_total_iterations:
            node = self.nodes[current_stage]
            last_stage = node.id
            visit_num = stage_visit_counts.get(node.id, 0) + 1
            stage_visit_counts[node.id] = visit_num

            remaining_iters = max_total_iterations - total_iterations
            stage_budget_iters = min(node.max_stage_iterations, remaining_iters)
            contract = node.resolved_contract()

            spec = LoopSpec(
                loop_id=f"GRAPH-{node.id}-{visit_num}",
                goal=node.goal or f"Stage {node.id} ({node.role})",
                maker=AgentConfig(
                    name=node.maker_name or f"{node.id}-maker",
                    role="maker",
                ),
                checker=AgentConfig(
                    name=node.checker_name or f"{node.id}-checker",
                    role="checker",
                ),
                completion_criteria=contract,
                budget=LoopBudget(
                    max_iterations=stage_budget_iters,
                    max_tokens=node.max_tokens,
                    max_seconds=node.max_seconds,
                ),
            )

            stage_initial_fp = pending_failure_packet
            stage_rollback_from = last_rollback_from
            pending_failure_packet = None
            last_rollback_from = None

            def _wrapped_maker(
                stage_spec: LoopSpec,
                iteration: int,
                fp: FailurePacket | None,
                *,
                _node: StageNode = node,
                _initial_fp: FailurePacket | None = stage_initial_fp,
                _rollback_from: str | None = stage_rollback_from,
                _visit: int = visit_num,
            ) -> MakerAttempt:
                effective_fp = fp if fp is not None else (_initial_fp if iteration == 1 else None)
                graph_ctx = {
                    "stage_id": _node.id,
                    "role": _node.role,
                    "visit": _visit,
                    "artifacts": dict(accumulated_artifacts),
                    "rollback_from": _rollback_from,
                    "rollback_packet": _initial_fp,
                }
                attempt = _invoke_stage_maker(
                    _node.maker,
                    stage_spec,
                    iteration,
                    effective_fp,
                    graph_ctx,
                )
                merged_artifacts = dict(accumulated_artifacts)
                merged_artifacts.update(attempt.artifacts)
                attempt.artifacts = merged_artifacts
                return attempt

            stage_result = run_loop(
                spec,
                _wrapped_maker,
                node.checker,
                repo=repo,
                hmac_key=hmac_key,
            )
            total_iterations += int(stage_result["iterations_used"])
            accumulated_artifacts.update(stage_result.get("final_artifacts") or {})

            stage_runs.append(
                {
                    "stage_id": node.id,
                    "role": node.role,
                    "visit": visit_num,
                    "done": bool(stage_result["done"]),
                    "verdict": stage_result["verdict"],
                    "status": stage_result["status"],
                    "iterations_used": int(stage_result["iterations_used"]),
                    "criteria_passed": int(stage_result["criteria_passed"]),
                    "criteria_total": int(stage_result["criteria_total"]),
                    "chain_head": stage_result.get("chain_head", ""),
                    "receipt_verified": bool(stage_result.get("receipt_verified", False)),
                    "receipt": stage_result.get("receipt"),
                }
            )

            if stage_result["done"]:
                transitions.append(
                    {
                        "from": node.id,
                        "to": node.next_stage,
                        "event": "advance" if node.next_stage is not None else "complete",
                        "total_iterations": total_iterations,
                    }
                )
                if node.next_stage is None:
                    done = True
                    final_status = "done"
                    current_stage = None
                    break
                current_stage = node.next_stage
            else:
                last_iter = stage_result["iterations"][-1] if stage_result.get("iterations") else None
                raw_fp = last_iter.get("failure_packet") if isinstance(last_iter, dict) else None
                if node.rollback_stage is not None and total_iterations < max_total_iterations:
                    failed_criteria = list(raw_fp.get("failed_criteria") or []) if isinstance(raw_fp, dict) else []
                    passed_ids = list(raw_fp.get("passed_criteria_ids") or []) if isinstance(raw_fp, dict) else []
                    pending_failure_packet = FailurePacket(
                        loop_id=f"ROLLBACK-{node.id}-to-{node.rollback_stage}",
                        iteration=total_iterations,
                        failed_criteria=failed_criteria,
                        passed_criteria_ids=passed_ids,
                        half_done_detected=bool(raw_fp.get("half_done_detected", False)) if isinstance(raw_fp, dict) else False,
                        remaining_iterations=max(0, max_total_iterations - total_iterations),
                        remaining_tokens=node.max_tokens,
                        remaining_seconds=node.max_seconds,
                    )
                    last_rollback_from = node.id
                    rollback_rec = {
                        "from": node.id,
                        "to": node.rollback_stage,
                        "total_iterations": total_iterations,
                        "failed_criteria_ids": [f.get("criterion_id", "") for f in failed_criteria],
                        "packet_sha256": pending_failure_packet.packet_sha256,
                    }
                    rollbacks.append(rollback_rec)
                    transitions.append(
                        {
                            "from": node.id,
                            "to": node.rollback_stage,
                            "event": "rollback",
                            "total_iterations": total_iterations,
                        }
                    )
                    current_stage = node.rollback_stage
                else:
                    final_status = (
                        "incomplete_max_total_iterations"
                        if total_iterations >= max_total_iterations
                        else "rejected_stage_failed"
                    )
                    break

        if not done and total_iterations >= max_total_iterations:
            final_status = "incomplete_max_total_iterations"

        stages_completed = [r["stage_id"] for r in stage_runs if r["done"]]
        summary_digest = _sha256_json(
            {
                "entry_stage": self.entry_stage,
                "final_stage": last_stage,
                "done": done,
                "status": final_status,
                "total_iterations": total_iterations,
                "transitions": transitions,
                "rollbacks": rollbacks,
                "stage_heads": [r["chain_head"] for r in stage_runs],
            }
        )
        return {
            "verdict": "win" if done else "rejected",
            "status": final_status,
            "done": done,
            "entry_stage": self.entry_stage,
            "final_stage": last_stage,
            "total_iterations": total_iterations,
            "max_total_iterations": max_total_iterations,
            "stages_completed": stages_completed,
            "stage_runs": stage_runs,
            "transitions": transitions,
            "rollbacks": rollbacks,
            "rollback_count": len(rollbacks),
            "final_artifacts": accumulated_artifacts,
            "graph_sha256": summary_digest,
        }


def run_loop_graph(
    nodes: Sequence[StageNode] | dict[str, StageNode],
    entry_stage: str,
    max_total_iterations: int = 12,
    *,
    repo: Path | None = None,
    hmac_key: str | None = None,
) -> dict[str, Any]:
    """Run a multi-stage SOP workflow DAG (e.g. Planner -> Implementer -> Reviewer -> Tester)."""
    graph = LoopGraph(nodes=nodes, entry_stage=entry_stage)
    return graph.run(
        max_total_iterations=max_total_iterations,
        repo=repo,
        hmac_key=hmac_key,
    )


# ---------------------------------------------------------------------------
# Bundled Demo: Half-Done Attempt Rejected by Checker, Then Completed
# ---------------------------------------------------------------------------


_DEMO_ATTEMPT_1_HALF_DONE = """\
def calculate_invoice(items, tax_rate=0.0):
    # TODO: handle negative values and penny rounding later
    subtotal = sum(price * qty for price, qty in items)
    discount = subtotal * 0.10 if subtotal >= 100 else 0.0
    total = (subtotal - discount) * (1.0 + tax_rate)
    return {
        "subtotal": round(subtotal, 2),
        "discount": round(discount, 2),
        "total": round(total, 2),
    }
"""

_DEMO_TEST_1_HALF_DONE = """\
def run_tests():
    res = calculate_invoice([(25.0, 2)], tax_rate=0.0)
    assert res["total"] == 50.0
"""

_DEMO_ATTEMPT_2_PARTIAL_FIX = """\
from decimal import Decimal, ROUND_HALF_UP

_CENT = Decimal("0.01")


def _money(val):
    return float(Decimal(str(val)).quantize(_CENT, rounding=ROUND_HALF_UP))


def calculate_invoice(items, tax_rate=0.0):
    if tax_rate < 0 or tax_rate > 1:
        raise ValueError("tax_rate must be between 0 and 1")
    subtotal = Decimal("0")
    for price, qty in items:
        if price < 0 or qty < 0:
            raise ValueError("price and qty must be non-negative")
        subtotal += Decimal(str(price)) * Decimal(str(qty))
    try:
        discount = subtotal * Decimal("0.10") if subtotal >= Decimal("100") else Decimal("0")
    except Exception:
        pass
    taxable = subtotal - discount
    tax = taxable * Decimal(str(tax_rate))
    total = taxable + tax
    return {
        "subtotal": _money(subtotal),
        "discount": _money(discount),
        "total": _money(total),
    }
"""

_DEMO_ATTEMPT_3_COMPLETE = """\
from decimal import Decimal, ROUND_HALF_UP

_CENT = Decimal("0.01")


def _money(val):
    return float(Decimal(str(val)).quantize(_CENT, rounding=ROUND_HALF_UP))


def calculate_invoice(items, tax_rate=0.0):
    if tax_rate < 0 or tax_rate > 1:
        raise ValueError("tax_rate must be between 0 and 1")
    subtotal = Decimal("0")
    for price, qty in items:
        if price < 0 or qty < 0:
            raise ValueError("price and qty must be non-negative")
        subtotal += Decimal(str(price)) * Decimal(str(qty))
    discount = subtotal * Decimal("0.10") if subtotal >= Decimal("100") else Decimal("0")
    taxable = subtotal - discount
    tax = taxable * Decimal(str(tax_rate))
    total = taxable + tax
    return {
        "subtotal": _money(subtotal),
        "discount": _money(discount),
        "total": _money(total),
    }
"""

_DEMO_TEST_COMPLETE = """\
def run_tests():
    # Happy path without discount
    r1 = calculate_invoice([(25.0, 2)], tax_rate=0.10)
    assert r1["subtotal"] == 50.0
    assert r1["discount"] == 0.0
    assert r1["total"] == 55.0

    # Tiered discount (>= 100 gets 10% off)
    r2 = calculate_invoice([(60.0, 2)], tax_rate=0.05)
    assert r2["discount"] == 12.0
    assert r2["total"] == 113.4

    # Exact half-up penny rounding (no binary float drift)
    r3 = calculate_invoice([(1.005, 1)], tax_rate=0.0)
    assert r3["total"] == 1.01
    r4 = calculate_invoice([(2.675, 1)], tax_rate=0.0)
    assert r4["total"] == 2.68

    # Negative inputs rejected explicitly
    for bad_items, bad_rate in (([(-5.0, 1)], 0.0), ([(5.0, -1)], 0.0), ([(5.0, 1)], -0.1)):
        raised = False
        try:
            calculate_invoice(bad_items, tax_rate=bad_rate)
        except ValueError:
            raised = True
        assert raised
"""


def _build_demo_spec(
    *,
    loop_id: str = "LOOP-DEMO-01",
    max_iterations: int = 5,
    max_tokens: int = 12_000,
    max_seconds: float = 30.0,
) -> LoopSpec:
    criteria = CompletionCriteriaContract(
        contract_id="invoice-pricing-v1",
        summary="Invoice pricing calculator must satisfy math, validation, half-up rounding, ban hygiene, and test assertions.",
        criteria=[
            Criterion(
                id="C1_core_pricing",
                description="Subtotal, 10% tier discount (>=100), and tax compute accurately",
                kind="python_exec",
                artifact="invoice_pricing.py",
                target=(
                    "r1 = calculate_invoice([(25.0, 2)], tax_rate=0.10)\n"
                    "assert r1['subtotal'] == 50.0 and r1['discount'] == 0.0 and r1['total'] == 55.0\n"
                    "r2 = calculate_invoice([(60.0, 2)], tax_rate=0.05)\n"
                    "assert r2['discount'] == 12.0 and r2['total'] == 113.4\n"
                ),
                remediation="Compute subtotal, apply 10% discount when subtotal >= 100, then apply tax_rate.",
                file_globs=["invoice_pricing.py"],
            ),
            Criterion(
                id="C2_negative_guard",
                description="Negative price, quantity, or tax_rate raises ValueError",
                kind="python_exec",
                artifact="invoice_pricing.py",
                target=(
                    "for items, rate in (([(-1.0, 1)], 0.0), ([(1.0, -2)], 0.0), ([(1.0, 1)], -0.05)):\n"
                    "    ok = False\n"
                    "    try:\n"
                    "        calculate_invoice(items, tax_rate=rate)\n"
                    "    except ValueError:\n"
                    "        ok = True\n"
                    "    assert ok, f'expected ValueError for {items}, {rate}'\n"
                ),
                remediation="Validate price >= 0, qty >= 0, and 0 <= tax_rate <= 1 and raise ValueError on invalid inputs.",
                file_globs=["invoice_pricing.py"],
            ),
            Criterion(
                id="C3_exact_rounding",
                description="Exact half-up penny rounding with zero binary float drift on 1.005 and 2.675",
                kind="python_exec",
                artifact="invoice_pricing.py",
                target=(
                    "assert calculate_invoice([(1.005, 1)], tax_rate=0.0)['total'] == 1.01\n"
                    "assert calculate_invoice([(2.675, 1)], tax_rate=0.0)['total'] == 2.68\n"
                ),
                remediation="Use decimal.Decimal with ROUND_HALF_UP quantization to Decimal('0.01') instead of binary float round().",
                file_globs=["invoice_pricing.py"],
            ),
            Criterion(
                id="C4_ban_hygiene",
                description="Zero silent except/pass handlers and zero unfinished TODO/FIXME comments",
                kind="ban_hygiene",
                remediation="Remove placeholder comments and silent except/pass blocks; handle errors explicitly.",
                file_globs=["invoice_pricing.py", "test_invoice_pricing.py"],
            ),
            Criterion(
                id="C5_tests_and_assertions",
                description="Unit test suite executes cleanly with at least 6 assertions",
                kind="callable",
                remediation="Add comprehensive unit tests with >= 6 assertions covering math, rounding, and negative-input errors.",
                file_globs=["test_invoice_pricing.py"],
                verifier=_verify_demo_tests,
            ),
        ],
    )
    return LoopSpec(
        loop_id=loop_id,
        goal="Implement and verify a hardened invoice pricing calculator with input validation, exact penny rounding, zero ban violations, and tests.",
        maker=AgentConfig(
            name="helium-maker",
            role="maker",
            model_tier="helium",
            instructions="Produce invoice_pricing.py and test_invoice_pricing.py satisfying every completion criterion.",
        ),
        checker=AgentConfig(
            name="neon-checker",
            role="checker",
            model_tier="neon",
            instructions="Independently verify every criterion; reject half-done work with a FailurePacket.",
        ),
        completion_criteria=criteria,
        budget=LoopBudget(
            max_iterations=max_iterations,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
        ),
    )


def _verify_demo_tests(attempt: MakerAttempt) -> tuple[bool, str, str]:
    impl = attempt.artifacts.get("invoice_pricing.py", "")
    tests = attempt.artifacts.get("test_invoice_pricing.py", "")
    if not impl.strip() or not tests.strip():
        return False, "missing invoice_pricing.py or test_invoice_pricing.py", "deliver both implementation and test file"
    count, err = _count_python_assertions(tests)
    if err:
        return False, err, err
    if count < 6:
        msg = f"found only {count} assertion(s) in test_invoice_pricing.py (need >= 6)"
        return False, msg, msg
    ns: dict[str, Any] = {}
    try:
        exec(compile(impl, "invoice_pricing.py", "exec"), ns, ns)
        exec(compile(tests, "test_invoice_pricing.py", "exec"), ns, ns)
        run_fn = ns.get("run_tests")
        if not callable(run_fn):
            return False, "test_invoice_pricing.py missing callable run_tests()", "define run_tests()"
        run_fn()
    except Exception as exc:
        msg = f"test execution failed: {type(exc).__name__}: {exc}"
        return False, msg, msg
    return True, f"run_tests() passed with {count} assertions", ""


def demo_loops(
    *,
    max_iterations: int = 5,
    max_tokens: int = 12_000,
    max_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run the zero-token Rattle Loops proof demo.

    Demonstrates:
    1. Iteration 1: Maker submits half-done work claiming done -> Checker REJECTS (1/5 passed)
       with a FailurePacket and records heal lessons.
    2. Iteration 2: Maker addresses math/validation/tests but introduces a silent except/pass ->
       Checker REJECTS (4/5 passed) with a FailurePacket.
    3. Iteration 3: Maker fixes the root cause -> Checker APPROVES (5/5 passed), done=True,
       3-link SHA-256 hash chain and signed receipt verified offline.
    4. Budget exhaustion proof: stubborn half-done maker hits max_iterations -> done=False,
       verdict="rejected", heal lesson + steering queue item created.
    5. Tamper + forged-done proof: mutating the hash chain or forging done=True on incomplete
       criteria is rejected by verify_loop_receipt.
    """
    from .gates import check_rattle_contracts

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        scaffold_loops(repo)
        contract_gate = check_rattle_contracts(repo)

        # Main run: half-done -> partial fix -> complete
        spec = _build_demo_spec(
            loop_id="LOOP-DEMO-01",
            max_iterations=max_iterations,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
        )

        def _iterative_maker(
            _spec: LoopSpec,
            iteration: int,
            failure_packet: FailurePacket | None,
        ) -> MakerAttempt:
            if iteration == 1:
                return MakerAttempt(
                    iteration=1,
                    summary="Half-done initial draft (happy path only; maker prematurely claims done)",
                    artifacts={
                        "invoice_pricing.py": _DEMO_ATTEMPT_1_HALF_DONE,
                        "test_invoice_pricing.py": _DEMO_TEST_1_HALF_DONE,
                    },
                    claims_done=True,
                    tokens_used=420,
                    notes="PRIVATE_MAKER_TRACE: skipping edge cases to finish fast",
                )
            if iteration == 2:
                failed_ids = [f["criterion_id"] for f in (failure_packet.failed_criteria if failure_packet else [])]
                return MakerAttempt(
                    iteration=2,
                    summary=f"Addressed {failed_ids} but left silent except/pass block",
                    artifacts={
                        "invoice_pricing.py": _DEMO_ATTEMPT_2_PARTIAL_FIX,
                        "test_invoice_pricing.py": _DEMO_TEST_COMPLETE,
                    },
                    claims_done=True,
                    tokens_used=380,
                    notes="PRIVATE_MAKER_TRACE: wrapped discount in try/except pass",
                )
            return MakerAttempt(
                iteration=iteration,
                summary="Resolved all FailurePacket items: exact Decimal rounding, explicit ValueError guards, zero ban violations, full tests",
                artifacts={
                    "invoice_pricing.py": _DEMO_ATTEMPT_3_COMPLETE,
                    "test_invoice_pricing.py": _DEMO_TEST_COMPLETE,
                },
                claims_done=True,
                tokens_used=310,
                notes="PRIVATE_MAKER_TRACE: all criteria verified",
            )

        main_run = run_loop(spec, _iterative_maker, repo=repo)

        # Negative proof 1: stubborn half-done maker exhausts max_iterations (never declared done!)
        exhaust_spec = _build_demo_spec(
            loop_id="LOOP-DEMO-EXHAUST",
            max_iterations=2,
            max_tokens=4_000,
            max_seconds=15.0,
        )

        def _stubborn_half_done_maker(
            _spec: LoopSpec,
            iteration: int,
            _failure_packet: FailurePacket | None,
        ) -> MakerAttempt:
            return MakerAttempt(
                iteration=iteration,
                summary="Stubborn half-done attempt",
                artifacts={
                    "invoice_pricing.py": _DEMO_ATTEMPT_1_HALF_DONE,
                    "test_invoice_pricing.py": _DEMO_TEST_1_HALF_DONE,
                },
                claims_done=True,
                tokens_used=400,
            )

        exhausted_run = run_loop(exhaust_spec, _stubborn_half_done_maker, repo=repo)

        # Negative proof 2: tamper hash chain link & forge done=True on exhausted receipt
        tampered_receipt = json.loads(json.dumps(main_run["receipt"]))
        tampered_receipt["payload"]["chain"][0]["payload"]["criteria_passed"] = 5
        tamper_ok, tamper_errors = verify_loop_receipt(tampered_receipt)

        forged_receipt = json.loads(json.dumps(exhausted_run["receipt"]))
        forged_receipt["payload"]["done"] = True
        forged_receipt["payload"]["verdict"] = "win"
        forged_receipt["payload"]["status"] = "done"
        forged_receipt["payload_sha256"] = _sha256_json(forged_receipt["payload"])
        forged_ok, forged_errors = verify_loop_receipt(forged_receipt)

        iter1 = main_run["iterations"][0] if main_run["iterations"] else {}
        iter1_verdict = iter1.get("checker_verdict") or {}
        half_done_rejected = (
            bool(iter1)
            and (not iter1_verdict.get("approved", True))
            and bool(iter1_verdict.get("half_done_detected", False))
            and iter1.get("failure_packet") is not None
        )
        budget_exhaustion_rejected = (
            (not exhausted_run["done"])
            and exhausted_run["verdict"] == "rejected"
            and exhausted_run["status"] == "incomplete_max_iterations"
        )
        tamper_detected = (not tamper_ok) and (not forged_ok)
        heal_count = (
            int((main_run.get("heal_lessons") or {}).get("lessons_recorded", 0))
            + int((exhausted_run.get("heal_lessons") or {}).get("lessons_recorded", 0))
        )

        verdict_win = loop_demo_is_win(
            half_done_rejected=half_done_rejected,
            final_done=bool(main_run["done"]),
            all_criteria_verified=bool(main_run["all_criteria_verified"]),
            budget_exhaustion_rejected=budget_exhaustion_rejected,
            chain_verified=bool(main_run["chain_verified"] and main_run["receipt_verified"]),
            tamper_detected=tamper_detected,
            heal_lessons_recorded=heal_count,
        ) and contract_gate.passed

        return {
            "verdict": "win" if verdict_win else "rejected",
            "goal": main_run["goal"],
            "main_run": {
                "loop_id": main_run["loop_id"],
                "status": main_run["status"],
                "verdict": main_run["verdict"],
                "done": main_run["done"],
                "iterations_used": main_run["iterations_used"],
                "max_iterations": main_run["max_iterations"],
                "criteria_passed": main_run["criteria_passed"],
                "criteria_total": main_run["criteria_total"],
                "half_done_rejections": main_run["half_done_rejections"],
                "tokens_used": main_run["tokens_used"],
                "elapsed_s": main_run["elapsed_s"],
                "chain_length": main_run["chain_length"],
                "chain_head": main_run["chain_head"],
                "chain_verified": main_run["chain_verified"],
                "receipt_verified": main_run["receipt_verified"],
                "iterations": main_run["iterations"],
                "receipt": main_run["receipt"],
                "heal_lessons": main_run["heal_lessons"],
            },
            "exhausted_run": {
                "loop_id": exhausted_run["loop_id"],
                "status": exhausted_run["status"],
                "verdict": exhausted_run["verdict"],
                "done": exhausted_run["done"],
                "iterations_used": exhausted_run["iterations_used"],
                "criteria_passed": exhausted_run["criteria_passed"],
                "criteria_total": exhausted_run["criteria_total"],
                "receipt_verified": exhausted_run["receipt_verified"],
                "heal_lessons": exhausted_run["heal_lessons"],
            },
            "checks": {
                "half_done_rejected": half_done_rejected,
                "final_done": bool(main_run["done"]),
                "all_criteria_verified": bool(main_run["all_criteria_verified"]),
                "budget_exhaustion_rejected": budget_exhaustion_rejected,
                "chain_verified": bool(main_run["chain_verified"]),
                "receipt_verified": bool(main_run["receipt_verified"]),
                "tamper_detected": not tamper_ok,
                "forged_done_rejected": not forged_ok,
                "tamper_errors": tamper_errors,
                "forged_errors": forged_errors,
                "heal_lessons_recorded": heal_count,
                "steering_queued_on_exhaustion": bool((exhausted_run.get("heal_lessons") or {}).get("steering_queued")),
                "contract_guard_passed": bool(contract_gate.passed),
            },
        }


# ---------------------------------------------------------------------------
# Rattle Contract & Verdict Core Scaffolding
# ---------------------------------------------------------------------------


def rattle_loops_contract_text() -> str:
    return """# Contract: rattle-loops verified maker-checker agent loops

## Requires
- effects: fs (optional JSON loop spec input, optional receipt export, and `.factory/memory.jsonl` + `.factory/steering-queue.json` lesson persistence when heal integration is attached to a repo), process (optional command-based criterion verification inside bounded subprocesses), net (none)
- Every `LoopSpec` specifies a non-empty `goal`, distinct `maker` and `checker` identities (maker and checker must never share the same role identity), a non-empty `CompletionCriteriaContract` with at least one deterministic `Criterion`, and strictly positive budgets (`max_iterations >= 1`, `max_tokens > 0`, `max_seconds > 0.0`).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.

## Ensures
- Done implies criteria verified: a loop reaches `done = True` and `verdict = "win"` exclusively when `criteria_total > 0`, `criteria_passed == criteria_total`, `criteria_failed == 0`, `checker_approved == True`, `budget_exhausted == False`, `chain_verified == True`, and `receipt_verified == True`.
- Half-done work is never declared done: whenever any completion criterion fails, the checker rejects the iteration regardless of whether the maker claimed completion, emits a structured `FailurePacket` containing every failed criterion ID, failure reason, evidence digest, and remediation guidance, and forces another iteration until proof passes or budget is exhausted.
- Checker verification is strictly independent of maker private reasoning: the checker inspects only the produced artifact, the sealed `CompletionCriteriaContract`, and deterministic criterion evidence, never trusting self-reported maker completion flags.
- Budget bounds are strictly enforced: exhausting `max_iterations`, `max_tokens`, or `max_seconds` without satisfying 100% of criteria terminates with `done = False`, `verdict = "rejected"`, and an explicit incomplete status (`incomplete_max_iterations`, `incomplete_token_budget`, or `incomplete_time_budget`).
- Every iteration appends an immutable link to a SHA-256 cryptographic hash chain (`prev_hash` starting at 64 zero hex digits through `entry_hash = sha256(prev_hash + ":" + payload_sha256)` to `chain_head`), bound into an offline-verifiable canonical SHA-256 (and optional HMAC-SHA256) `LoopReceipt` checked in constant time via `hmac.compare_digest`.
- Offline receipt verification rejects any tampered payload, broken hash chain link, mismatched `chain_head`, invalid HMAC signature, or forged `done = True` claim on incomplete criteria under default deny.
- Failed loop iterations and exhausted loops integrate with the self-healing lane by recording deduplicated `FailureLesson` entries into `.factory/memory.jsonl` and queuing human steering items in `.factory/steering-queue.json` on loop exhaustion or unrecoverable contract failures.
- The verdict core is specified in Rattle (`rattle-loops/src/lib.rt`) and mirrored by `software_factory/loops.py`.

## Failure modes
- Empty goal, zero completion criteria, non-positive token/time/iteration budget, or identical maker and checker identities: rejected prior to execution with `done = False`, `verdict = "rejected"`, and diagnostic validation errors.
- Maker submits half-done or partial work (even with `claims_done = True`): checker flags `half_done_detected = True`, rejects iteration, builds a `FailurePacket`, records heal lessons, and iterates.
- Token budget, wall-clock time budget, or `max_iterations` exhausted before 100% of criteria pass: loop halts with `done = False`, `verdict = "rejected"`, records exhaustion lesson, and adds a steering queue item.
- Tampered hash chain link, altered iteration count, modified receipt payload, invalid HMAC, or forged `done = True` on partial criteria: `verify_loop_receipt` returns `(False, errors)` and rejects the artifact.

## Assumptions
- Completion criteria verifiers are deterministic functions or bounded local checks whose pass/fail evidence is hashed into each iteration record.
- Maker and checker agents in offline demos run deterministically with zero external LLM calls and zero token spend; real runs plug in any maker/checker callable honoring the same contract.
- @assumed(review-by: 2027-01-20) Rattle `.rt` verdict core is not yet compiled by the research-preview toolchain.
"""


def rattle_loops_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Loops verdict core, written in Rattle (.rt).
// Maker-checker agent loops: a loop is declared done ONLY when every
// completion criterion in the contract is independently verified by the
// checker, budget is respected, the iteration hash chain verifies, and the
// signed loop receipt verifies. Half-done work is never declared done.

#[total]
pub fn iteration_is_approved(
    criteria_total: u32,
    criteria_passed: u32,
    criteria_failed: u32,
    checker_distinct: bool,
    evidence_hashed: bool,
) -> bool
    ensures approved_implies_all_criteria_verified {
        result ≡ true →
            criteria_total > 0 ∧
            criteria_passed ≡ criteria_total ∧
            criteria_failed ≡ 0 ∧
            checker_distinct ≡ true ∧
            evidence_hashed ≡ true
    }
    ensures deny_empty_criteria {
        criteria_total ≡ 0 → result ≡ false
    }
    ensures deny_half_done {
        criteria_failed > 0 ∨ criteria_passed < criteria_total → result ≡ false
    }
    ensures deny_self_check {
        checker_distinct ≡ false → result ≡ false
    }
    ensures require_evidence_hash {
        evidence_hashed ≡ false → result ≡ false
    }
{
    criteria_total > 0
        && criteria_passed == criteria_total
        && criteria_failed == 0
        && checker_distinct
        && evidence_hashed
}

#[total]
pub fn loop_is_done(
    criteria_total: u32,
    criteria_passed: u32,
    criteria_failed: u32,
    checker_approved: bool,
    iterations_used: u32,
    max_iterations: u32,
    budget_exhausted: bool,
    chain_verified: bool,
    receipt_verified: bool,
) -> bool
    ensures done_implies_criteria_verified {
        result ≡ true →
            criteria_total > 0 ∧
            criteria_passed ≡ criteria_total ∧
            criteria_failed ≡ 0 ∧
            checker_approved ≡ true ∧
            iterations_used > 0 ∧
            iterations_used ≤ max_iterations ∧
            budget_exhausted ≡ false ∧
            chain_verified ≡ true ∧
            receipt_verified ≡ true
    }
    ensures deny_half_done {
        criteria_total ≡ 0 ∨ criteria_failed > 0 ∨ criteria_passed < criteria_total → result ≡ false
    }
    ensures deny_unapproved {
        checker_approved ≡ false → result ≡ false
    }
    ensures deny_budget_exhausted {
        budget_exhausted ≡ true ∨ iterations_used > max_iterations ∨ iterations_used ≡ 0 → result ≡ false
    }
    ensures require_chain_and_receipt {
        chain_verified ≡ false ∨ receipt_verified ≡ false → result ≡ false
    }
{
    criteria_total > 0
        && criteria_passed == criteria_total
        && criteria_failed == 0
        && checker_approved
        && iterations_used > 0
        && iterations_used <= max_iterations
        && !budget_exhausted
        && chain_verified
        && receipt_verified
}

#[total]
pub fn loop_demo_is_win(
    half_done_rejected: bool,
    final_done: bool,
    all_criteria_verified: bool,
    budget_exhaustion_rejected: bool,
    chain_verified: bool,
    tamper_detected: bool,
    heal_lessons_recorded: u32,
) -> bool
    ensures demo_win {
        result ≡ true →
            half_done_rejected ≡ true ∧
            final_done ≡ true ∧
            all_criteria_verified ≡ true ∧
            budget_exhaustion_rejected ≡ true ∧
            chain_verified ≡ true ∧
            tamper_detected ≡ true ∧
            heal_lessons_recorded > 0
    }
    ensures deny_untested_half_done {
        half_done_rejected ≡ false → result ≡ false
    }
    ensures deny_unverified_completion {
        final_done ≡ false ∨ all_criteria_verified ≡ false → result ≡ false
    }
    ensures deny_missing_proofs {
        budget_exhaustion_rejected ≡ false ∨ chain_verified ≡ false ∨ tamper_detected ≡ false → result ≡ false
    }
    ensures require_heal_lessons {
        heal_lessons_recorded ≡ 0 → result ≡ false
    }
{
    half_done_rejected
        && final_done
        && all_criteria_verified
        && budget_exhaustion_rejected
        && chain_verified
        && tamper_detected
        && heal_lessons_recorded > 0
}
'''


def scaffold_loops(repo: Path) -> list[Path]:
    """Scaffold contracts/rattle-loops.md and rattle-loops/src/lib.rt into a repo."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-loops.md": rattle_loops_contract_text(),
        root / "rattle-loops" / "src" / "lib.rt": rattle_loops_source_text(),
        root / "rattle-loops" / "README.md": (
            "# rattle-loops\n\nVerified maker-checker agent loops "
            "(`sf loops run demo | demo | verify | plan`), governed by "
            "`contracts/rattle-loops.md` and `rattle-loops/src/lib.rt`. "
            "Done implies 100% of completion criteria verified by an independent checker.\n"
        ),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


# ---------------------------------------------------------------------------
# Fine features (audit L11/L12/L13): template registry, human approval
# gate, iteration/worktree diff capture. Clean-room stdlib implementation.
# ---------------------------------------------------------------------------


def _template_spec_dict(
    loop_id: str, goal: str, criteria: list[dict[str, Any]], tags: list[str]
) -> dict[str, Any]:
    return {
        "loop_id": loop_id,
        "goal": goal,
        "maker": {"name": "helium-maker", "role": "maker", "model_tier": "helium"},
        "checker": {"name": "neon-checker", "role": "checker", "model_tier": "neon"},
        "completion_criteria": {
            "contract_id": f"{loop_id}-contract",
            "summary": goal,
            "criteria": criteria,
            "require_all": True,
            "forbid_half_done": True,
        },
        "budget": {"max_iterations": 5, "max_tokens": 20000, "max_seconds": 120.0},
        "record_heal_lessons": True,
        "tags": tags,
    }


def builtin_loop_templates() -> dict[str, dict[str, Any]]:
    """Reusable LOOP templates (L13) as plain spec dicts."""
    return {
        "bugfix": {
            "description": "Fix a defect; regression tests must pass, no TODO left.",
            "spec": _template_spec_dict(
                "LOOP-BUGFIX", "Fix the reported defect without regressions",
                [
                    {"id": "tests-pass", "description": "Test suite passes",
                     "kind": "command", "target": "python3 -m unittest discover -s tests"},
                    {"id": "no-todo", "description": "No TODO/FIXME left in artifact",
                     "kind": "not_regex", "target": r"\b(TODO|FIXME)\b"},
                    {"id": "ban-hygiene", "description": "No banned patterns introduced",
                     "kind": "ban_hygiene"},
                ],
                ["bugfix"],
            ),
        },
        "feature": {
            "description": "Ship a feature with assertions proving behaviour.",
            "spec": _template_spec_dict(
                "LOOP-FEATURE", "Implement the feature end to end",
                [
                    {"id": "assertions", "description": "Artifact carries real assertions",
                     "kind": "min_assertions", "min_count": 3},
                    {"id": "tests-pass", "description": "Test suite passes",
                     "kind": "command", "target": "python3 -m unittest discover -s tests"},
                    {"id": "ban-hygiene", "description": "No banned patterns introduced",
                     "kind": "ban_hygiene"},
                ],
                ["feature"],
            ),
        },
        "refactor": {
            "description": "Behaviour-preserving refactor guarded by the test suite.",
            "spec": _template_spec_dict(
                "LOOP-REFACTOR", "Refactor without changing behaviour",
                [
                    {"id": "tests-pass", "description": "Test suite passes unchanged",
                     "kind": "command", "target": "python3 -m unittest discover -s tests"},
                    {"id": "no-todo", "description": "No TODO/FIXME left in artifact",
                     "kind": "not_regex", "target": r"\b(TODO|FIXME)\b"},
                ],
                ["refactor"],
            ),
        },
    }


class LoopTemplateRegistry:
    """Named, validated, persistable registry of loop templates (L13)."""

    def __init__(self, *, include_builtins: bool = True) -> None:
        self._templates: dict[str, dict[str, Any]] = {}
        if include_builtins:
            for name, entry in builtin_loop_templates().items():
                self.register(name, entry["spec"], description=entry["description"])

    def register(
        self, name: str, spec: LoopSpec | dict[str, Any], *, description: str = ""
    ) -> dict[str, Any]:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("template name must be non-empty")
        spec_dict = spec.to_dict() if isinstance(spec, LoopSpec) else copy.deepcopy(spec)
        errors = LoopSpec.from_dict(copy.deepcopy(spec_dict)).validate()
        if errors:
            raise ValueError(f"invalid loop template {key!r}: {'; '.join(errors)}")
        self._templates[key] = {
            "name": key,
            "description": str(description),
            "spec": spec_dict,
            "spec_sha256": _sha256_json(spec_dict),
        }
        return self.describe(key)

    def describe(self, name: str) -> dict[str, Any]:
        entry = self._templates.get(str(name).strip().lower())
        if entry is None:
            raise KeyError(f"unknown loop template: {name!r}")
        return {"name": entry["name"], "description": entry["description"],
                "spec_sha256": entry["spec_sha256"],
                "tags": list(entry["spec"].get("tags") or [])}

    def list_templates(self) -> list[dict[str, Any]]:
        return [self.describe(name) for name in sorted(self._templates)]

    def instantiate(
        self,
        name: str,
        *,
        loop_id: str | None = None,
        goal: str | None = None,
        budget: LoopBudget | dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> LoopSpec:
        """Materialise a fresh validated LoopSpec; registry copy is untouched."""
        entry = self._templates.get(str(name).strip().lower())
        if entry is None:
            raise KeyError(f"unknown loop template: {name!r}")
        spec_dict = copy.deepcopy(entry["spec"])
        if loop_id is not None:
            spec_dict["loop_id"] = str(loop_id)
        if goal is not None:
            spec_dict["goal"] = str(goal)
        if budget is not None:
            spec_dict["budget"] = (
                budget.to_dict() if isinstance(budget, LoopBudget) else dict(budget)
            )
        if tags is not None:
            spec_dict["tags"] = [str(t) for t in tags]
        spec = LoopSpec.from_dict(spec_dict)
        errors = spec.validate()
        if errors:
            raise ValueError(f"instantiated template invalid: {'; '.join(errors)}")
        return spec

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "1.0", "templates": self._templates}
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "LoopTemplateRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        registry = cls(include_builtins=False)
        for name, entry in sorted((data.get("templates") or {}).items()):
            registry.register(name, entry["spec"],
                              description=str(entry.get("description") or ""))
        return registry


class HumanApprovalGate:
    """Human-in-the-loop approval checkpoint (L11).

    A request binds an approval to the exact payload hash; the approver must
    differ from the requester, decisions are single-shot, and requests can
    expire. Nothing is approved by default.
    """

    def __init__(self) -> None:
        self._requests: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def request(
        self,
        *,
        requested_by: str,
        subject: str,
        payload_sha256: str,
        expires_at: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not str(requested_by).strip():
            raise ValueError("requested_by must be non-empty")
        if not re.fullmatch(r"[0-9a-f]{64}", str(payload_sha256)):
            raise ValueError("payload_sha256 must be a lowercase sha256 hex digest")
        self._seq += 1
        approval_id = f"APR-{self._seq:04d}-{payload_sha256[:8]}"
        record = {
            "approval_id": approval_id,
            "requested_by": str(requested_by).strip(),
            "subject": str(subject),
            "payload_sha256": payload_sha256,
            "status": "pending",
            "decided_by": None,
            "decision_note": "",
            "requested_at": time.time() if now is None else float(now),
            "expires_at": expires_at,
            "decided_at": None,
        }
        self._requests[approval_id] = record
        return dict(record)

    def _decide(self, approval_id: str, *, decided_by: str, approve: bool,
                note: str, now: float | None) -> dict[str, Any]:
        record = self._requests.get(approval_id)
        if record is None:
            raise KeyError(f"unknown approval_id: {approval_id!r}")
        if record["status"] != "pending":
            raise ValueError(f"approval {approval_id} already {record['status']}")
        if str(decided_by).strip().lower() == record["requested_by"].lower():
            raise ValueError("approver must differ from requester (no self-approval)")
        decided_at = time.time() if now is None else float(now)
        if record["expires_at"] is not None and decided_at > record["expires_at"]:
            record["status"] = "expired"
            raise ValueError(f"approval {approval_id} expired before decision")
        record.update({
            "status": "approved" if approve else "rejected",
            "decided_by": str(decided_by).strip(),
            "decision_note": str(note),
            "decided_at": decided_at,
        })
        return dict(record)

    def approve(self, approval_id: str, *, decided_by: str, note: str = "",
                now: float | None = None) -> dict[str, Any]:
        return self._decide(approval_id, decided_by=decided_by, approve=True,
                            note=note, now=now)

    def reject(self, approval_id: str, *, decided_by: str, note: str = "",
               now: float | None = None) -> dict[str, Any]:
        return self._decide(approval_id, decided_by=decided_by, approve=False,
                            note=note, now=now)

    def is_approved(self, approval_id: str, *, payload_sha256: str,
                    now: float | None = None) -> bool:
        record = self._requests.get(approval_id)
        if record is None or record["status"] != "approved":
            return False
        if record["payload_sha256"] != payload_sha256:
            return False
        if record["expires_at"] is not None:
            at = time.time() if now is None else float(now)
            if at > record["expires_at"]:
                return False
        return True

    def status(self, approval_id: str) -> dict[str, Any] | None:
        record = self._requests.get(approval_id)
        return None if record is None else dict(record)

    def pending(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._requests.values() if r["status"] == "pending"]

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self._seq,
                "requests": [dict(r) for r in self._requests.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HumanApprovalGate":
        gate = cls()
        gate._seq = int(data.get("seq") or 0)
        for record in data.get("requests") or []:
            gate._requests[str(record["approval_id"])] = dict(record)
        return gate


def run_loop_with_approval(
    spec: LoopSpec,
    maker_fn: MakerCallable,
    checker_fn: CheckerCallable | None = None,
    *,
    gate: HumanApprovalGate,
    approval_id: str,
    repo: Path | None = None,
    hmac_key: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Run a loop only behind an approved, spec-bound human gate (L11).

    Without approval the maker is never invoked and the result is
    ``awaiting_human_approval`` with ``done=False`` (default deny).
    """
    if not gate.is_approved(approval_id, payload_sha256=spec.spec_sha256(), now=now):
        return {
            "loop_id": spec.loop_id,
            "status": "awaiting_human_approval",
            "verdict": "rejected",
            "done": False,
            "approval_id": approval_id,
            "approval_status": (gate.status(approval_id) or {}).get("status", "unknown"),
            "spec_sha256": spec.spec_sha256(),
            "iterations_used": 0,
        }
    result = run_loop(spec, maker_fn, checker_fn, repo=repo, hmac_key=hmac_key)
    result["approval_id"] = approval_id
    result["approval_status"] = "approved"
    return result


def capture_iteration_diff(
    before: dict[str, str],
    after: dict[str, str],
    *,
    max_diff_lines: int = 400,
) -> dict[str, Any]:
    """Unified-diff capture between two artifact snapshots (L12)."""
    files: list[dict[str, Any]] = []
    total_added = total_removed = 0
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        if old == new:
            continue
        diff_lines = list(difflib.unified_diff(
            (old or "").splitlines(), (new or "").splitlines(),
            fromfile=f"a/{name}", tofile=f"b/{name}", lineterm="",
        ))
        added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        total_added += added
        total_removed += removed
        files.append({
            "path": name,
            "change": "created" if old is None else "deleted" if new is None else "modified",
            "added_lines": added,
            "removed_lines": removed,
            "before_sha256": _sha256_text(old) if old is not None else None,
            "after_sha256": _sha256_text(new) if new is not None else None,
            "diff": "\n".join(diff_lines[:max_diff_lines]),
            "diff_truncated": len(diff_lines) > max_diff_lines,
        })
    return {
        "files_changed": len(files),
        "total_added_lines": total_added,
        "total_removed_lines": total_removed,
        "files": files,
        "diff_sha256": _sha256_json(
            [{k: f[k] for k in ("path", "change", "added_lines", "removed_lines")}
             for f in files]
        ),
    }


def capture_worktree_diff(repo: Path, *, max_patch_bytes: int = 65536) -> dict[str, Any]:
    """Capture git worktree diff state for an iteration (L12), read-only.

    Uses argv-form git (no shell); returns ``is_git_repo=False`` instead of
    raising when ``repo`` is not a work tree.
    """
    repo = Path(repo)

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True, timeout=30, check=False,
        )

    probe = _git("rev-parse", "--is-inside-work-tree")
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return {"is_git_repo": False, "repo": str(repo), "files": [],
                "patch": "", "patch_truncated": False, "diff_sha256": _sha256_text("")}
    status = _git("status", "--porcelain=v1")
    numstat = _git("diff", "--numstat", "HEAD")
    patch = _git("diff", "HEAD").stdout
    files: list[dict[str, Any]] = []
    for line in status.stdout.splitlines():
        if len(line) >= 4:
            files.append({"status": line[:2].strip() or "?", "path": line[3:].strip()})
    stats: dict[str, dict[str, Any]] = {}
    for line in numstat.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            stats[parts[2]] = {
                "added_lines": int(parts[0]) if parts[0].isdigit() else None,
                "removed_lines": int(parts[1]) if parts[1].isdigit() else None,
            }
    for entry in files:
        entry.update(stats.get(entry["path"], {}))
    patch_bytes = patch.encode("utf-8")
    return {
        "is_git_repo": True,
        "repo": str(repo),
        "files": files,
        "files_changed": len(files),
        "patch": patch_bytes[:max_patch_bytes].decode("utf-8", "replace"),
        "patch_truncated": len(patch_bytes) > max_patch_bytes,
        "diff_sha256": hashlib.sha256(patch_bytes).hexdigest(),
    }
