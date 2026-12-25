"""One vocabulary for every brake: check states, findings, verdicts, exit codes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class CheckState(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    NOT_RUN = "not_run"


class Verdict(StrEnum):
    WIN = "win"
    REJECTED = "rejected"
    INCOMPLETE = "incomplete"


EXIT_WIN = 0
EXIT_REJECTED = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3
EXIT_CRASH = 4

EXIT_CODES: Mapping[Verdict, int] = MappingProxyType(
    {Verdict.WIN: EXIT_WIN, Verdict.REJECTED: EXIT_REJECTED, Verdict.INCOMPLETE: EXIT_INCOMPLETE}
)


def _escape_message(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_message(text).replace(":", "%3A").replace(",", "%2C")


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing that is wrong: where, what, why it matters, and how to fix it."""

    rule_id: str
    path: str
    line: int
    what: str
    why: str
    fix: str
    severity: str = "error"

    def __post_init__(self) -> None:
        for name in ("rule_id", "what", "why", "fix"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"Finding.{name} must not be empty")

    def to_dict(self) -> dict[str, str | int]:
        return {
            "rule_id": self.rule_id,
            "path": self.path,
            "line": self.line,
            "what": self.what,
            "why": self.why,
            "fix": self.fix,
            "severity": self.severity,
        }

    def render(self, fmt: str = "text") -> str:
        if fmt == "github":
            message = _escape_message(f"{self.what}. {self.fix}")
            return (
                f"::error file={_escape_property(self.path)},line={self.line},"
                f"title={_escape_property(self.rule_id)}::{message}"
            )
        where = f"{self.path}:{self.line}" if self.path else "(repository)"
        return f"{self.rule_id} {where}\nwhat: {self.what}\nwhy: {self.why}\nfix: {self.fix}"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of one check. A skip or a crash must say why; a failure must say where."""

    name: str
    state: CheckState
    required: bool
    duration_ms: int
    findings: tuple[Finding, ...] = ()
    reason: str = ""
    command: str = ""
    tool: str = "sf"
    tool_version: str = ""
    output_sha256: str = ""

    def __post_init__(self) -> None:
        if self.state in (CheckState.NOT_RUN, CheckState.ERROR) and not self.reason.strip():
            raise ValueError(f"check {self.name!r}: state {self.state} needs a reason")
        if self.state is CheckState.FAIL and not self.findings:
            raise ValueError(f"check {self.name!r}: a failed check needs at least one finding")


def decide_verdict(results: Iterable[CheckResult]) -> Verdict:
    """Only required checks decide; anything not proven to have passed is not a win."""
    states = {r.state for r in results if r.required}
    if states & {CheckState.FAIL, CheckState.ERROR}:
        return Verdict.REJECTED
    if not states or CheckState.NOT_RUN in states:
        return Verdict.INCOMPLETE
    return Verdict.WIN


def exit_code(verdict: Verdict) -> int:
    return EXIT_CODES[verdict]
