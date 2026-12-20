"""Serializable data models for the software factory ledger and receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TokenUsage:
        if not data:
            return cls()
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cache_read_tokens=int(data.get("cache_read_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


@dataclass
class GateResult:
    name: str
    command: str
    exit_code: int
    passed: bool
    duration_s: float = 0.0
    output_tail: str = ""
    output_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "duration_s": round(self.duration_s, 3),
            "output_tail": self.output_tail,
            "output_sha256": self.output_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateResult:
        return cls(
            name=str(data["name"]),
            command=str(data.get("command", "")),
            exit_code=int(data.get("exit_code", 0)),
            passed=bool(data.get("passed", False)),
            duration_s=float(data.get("duration_s", 0.0)),
            output_tail=str(data.get("output_tail", "")),
            output_sha256=str(data.get("output_sha256", "")),
        )


@dataclass
class ReviewFinding:
    file: str = ""
    line: int = 0
    severity: str = "medium"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "severity": self.severity,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewFinding:
        return cls(
            file=str(data.get("file", "")),
            line=int(data.get("line", 0) or 0),
            severity=str(data.get("severity", "medium")),
            message=str(data.get("message", "")),
        )


@dataclass
class ReviewVerdict:
    decision: str = "approve"  # approve | request_changes | escalate
    summary: str = ""
    findings: list[ReviewFinding] = field(default_factory=list)
    model_id: str = ""
    tokens: TokenUsage = field(default_factory=TokenUsage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "model_id": self.model_id,
            "tokens": self.tokens.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ReviewVerdict | None:
        if not data:
            return None
        return cls(
            decision=str(data.get("decision", "request_changes")),
            summary=str(data.get("summary", "")),
            findings=[ReviewFinding.from_dict(f) for f in data.get("findings", [])],
            model_id=str(data.get("model_id", "")),
            tokens=TokenUsage.from_dict(data.get("tokens")),
        )


@dataclass
class AttemptRecord:
    attempt: int
    tier: str
    model_id: str
    prompt_tokens_est: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    duration_s: float = 0.0
    gates: list[GateResult] = field(default_factory=list)
    review: ReviewVerdict | None = None
    outcome: str = "pending"  # passed | gate_failed | review_rejected | escalated | error | tamper
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "tier": self.tier,
            "model_id": self.model_id,
            "prompt_tokens_est": self.prompt_tokens_est,
            "usage": self.usage.to_dict(),
            "duration_s": round(self.duration_s, 3),
            "gates": [g.to_dict() for g in self.gates],
            "review": self.review.to_dict() if self.review else None,
            "outcome": self.outcome,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttemptRecord:
        return cls(
            attempt=int(data["attempt"]),
            tier=str(data.get("tier", "")),
            model_id=str(data.get("model_id", "")),
            prompt_tokens_est=int(data.get("prompt_tokens_est", 0)),
            usage=TokenUsage.from_dict(data.get("usage")),
            duration_s=float(data.get("duration_s", 0.0)),
            gates=[GateResult.from_dict(g) for g in data.get("gates", [])],
            review=ReviewVerdict.from_dict(data.get("review")),
            outcome=str(data.get("outcome", "pending")),
            reason=str(data.get("reason", "")),
        )


@dataclass
class WorkOrder:
    id: str
    title: str
    description: str = ""
    depends_on: list[str] = field(default_factory=list)
    scope_files: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    acceptance_cmd: str = ""
    holdout_cmd: str = ""
    sealed_files: list[str] = field(default_factory=list)
    complexity: float = 0.3
    tags: list[str] = field(default_factory=list)
    priority: int = 10
    status: str = "pending"  # pending | running | done | failed | blocked
    assigned_tier: str = ""
    attempts: list[AttemptRecord] = field(default_factory=list)
    branch: str = ""
    commit_sha: str = ""
    merge_sha: str = ""
    receipt_path: str = ""
    error: str = ""

    def total_usage(self) -> TokenUsage:
        acc = TokenUsage()
        for rec in self.attempts:
            acc = acc + rec.usage
            if rec.review:
                acc = acc + rec.review.tokens
        return acc

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "scope_files": list(self.scope_files),
            "acceptance_criteria": list(self.acceptance_criteria),
            "acceptance_cmd": self.acceptance_cmd,
            "holdout_cmd": self.holdout_cmd,
            "sealed_files": list(self.sealed_files),
            "complexity": round(float(self.complexity), 3),
            "tags": list(self.tags),
            "priority": self.priority,
            "status": self.status,
            "assigned_tier": self.assigned_tier,
            "attempts": [a.to_dict() for a in self.attempts],
            "branch": self.branch,
            "commit_sha": self.commit_sha,
            "merge_sha": self.merge_sha,
            "receipt_path": self.receipt_path,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkOrder:
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", data["id"])),
            description=str(data.get("description", "")),
            depends_on=[str(x) for x in data.get("depends_on", [])],
            scope_files=[str(x) for x in data.get("scope_files", [])],
            acceptance_criteria=[str(x) for x in data.get("acceptance_criteria", [])],
            acceptance_cmd=str(data.get("acceptance_cmd", "")),
            holdout_cmd=str(data.get("holdout_cmd", "")),
            sealed_files=[str(x) for x in data.get("sealed_files", [])],
            complexity=float(data.get("complexity", 0.3)),
            tags=[str(x) for x in data.get("tags", [])],
            priority=int(data.get("priority", 10)),
            status=str(data.get("status", "pending")),
            assigned_tier=str(data.get("assigned_tier", "")),
            attempts=[AttemptRecord.from_dict(a) for a in data.get("attempts", [])],
            branch=str(data.get("branch", "")),
            commit_sha=str(data.get("commit_sha", "")),
            merge_sha=str(data.get("merge_sha", "")),
            receipt_path=str(data.get("receipt_path", "")),
            error=str(data.get("error", "")),
        )


@dataclass
class Receipt:
    schema_version: str
    run_id: str
    work_order_id: str
    title: str
    mode: str
    branch: str
    commit_sha: str
    merge_sha: str
    model_route: list[dict[str, str]]
    gates: list[GateResult]
    review: ReviewVerdict | None
    usage: TokenUsage
    sealed_files_verified: list[str]
    created_at: str = field(default_factory=utc_now_iso)
    payload_sha256: str = ""
    signature_hmac_sha256: str = ""

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "work_order_id": self.work_order_id,
            "title": self.title,
            "mode": self.mode,
            "branch": self.branch,
            "commit_sha": self.commit_sha,
            "merge_sha": self.merge_sha,
            "model_route": list(self.model_route),
            "gates": [g.to_dict() for g in self.gates],
            "review": self.review.to_dict() if self.review else None,
            "usage": self.usage.to_dict(),
            "sealed_files_verified": list(self.sealed_files_verified),
            "created_at": self.created_at,
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.payload_dict()
        data["payload_sha256"] = self.payload_sha256
        if self.signature_hmac_sha256:
            data["signature_hmac_sha256"] = self.signature_hmac_sha256
        return data


@dataclass
class FailureLesson:
    id: str
    signature: str
    file_globs: list[str]
    lesson: str
    created_at: str = field(default_factory=utc_now_iso)
    hit_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "signature": self.signature,
            "file_globs": list(self.file_globs),
            "lesson": self.lesson,
            "created_at": self.created_at,
            "hit_count": self.hit_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FailureLesson:
        return cls(
            id=str(data["id"]),
            signature=str(data.get("signature", "")),
            file_globs=[str(x) for x in data.get("file_globs", [])],
            lesson=str(data.get("lesson", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
            hit_count=int(data.get("hit_count", 1)),
        )


@dataclass
class FactoryState:
    run_id: str
    repo_root: str
    base_branch: str
    mode: str
    orders: list[WorkOrder] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    status: str = "planned"  # planned | running | completed | failed | budget_exceeded
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    error: str = ""

    def order_map(self) -> dict[str, WorkOrder]:
        return {o.id: o for o in self.orders}

    def recompute_usage(self) -> TokenUsage:
        acc = TokenUsage()
        for order in self.orders:
            acc = acc + order.total_usage()
        self.total_usage = acc
        return acc

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "repo_root": self.repo_root,
            "base_branch": self.base_branch,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "total_usage": self.total_usage.to_dict(),
            "error": self.error,
            "orders": [o.to_dict() for o in self.orders],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactoryState:
        return cls(
            run_id=str(data.get("run_id", "run-0")),
            repo_root=str(data.get("repo_root", ".")),
            base_branch=str(data.get("base_branch", "main")),
            mode=str(data.get("mode", "light")),
            status=str(data.get("status", "planned")),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            total_usage=TokenUsage.from_dict(data.get("total_usage")),
            error=str(data.get("error", "")),
            orders=[WorkOrder.from_dict(o) for o in data.get("orders", [])],
        )
