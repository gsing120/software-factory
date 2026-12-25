"""Closed vocabularies for every state word, and the moves between them."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import TypeVar


class OrderStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"


class AttemptOutcome(StrEnum):
    PENDING = "pending"
    PASSED = "passed"
    GATE_FAILED = "gate_failed"
    REVIEW_REJECTED = "review_rejected"
    ESCALATED = "escalated"
    ERROR = "error"
    TAMPER = "tamper"


class RunStatus(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"


class LessonStatus(StrEnum):
    OBSERVED = "observed"
    PROPOSED_CHECK = "proposed_check"
    ENFORCED_RULE = "enforced_rule"
    ENFORCED_TEST = "enforced_test"
    DISMISSED = "dismissed"


class ImproveStatus(StrEnum):
    OPEN = "open"
    TRIAGED = "triaged"
    APPLIED = "applied"
    VERIFIED = "verified"
    REJECTED = "rejected"


class ReviewDecision(StrEnum):
    APPROVE = "approve"
    REQUEST_CHANGES = "request_changes"
    ESCALATE = "escalate"


class SteeringDecision(StrEnum):
    GRADUATE = "graduate"
    ENFORCE_RULE = "enforce_rule"
    ENFORCE_TEST = "enforce_test"
    DISMISS = "dismiss"


class FailureCategory(StrEnum):
    TAMPER = "tamper"
    CONTRACT = "contract"
    AUTH = "auth"
    CONTEXT = "context"
    TIMEOUT = "timeout"
    TYPECHECK = "typecheck"
    BAN = "ban"
    LINT = "lint"
    TEST = "test"
    UNKNOWN = "unknown"


class EntryStatus(StrEnum):
    """How a person filed a written rule in ``.factory/memory.toml``."""

    CHECK = "check"
    JUDGMENT = "judgment"
    CONTRADICTED = "contradicted"


class RuleState(StrEnum):
    """What ``sf memory audit`` found for a rule or one of its references."""

    PROBED = "probed"
    LINKED = "linked"
    UNWIRED = "unwired"
    PROSE = "prose"
    JUDGMENT = "judgment"
    CONTRADICTED = "contradicted"
    UNREGISTERED = "unregistered"
    ORPHAN = "orphan"
    BROKEN = "broken"
    HOLLOW = "hollow"
    TIMEOUT = "timeout"


class IllegalTransition(ValueError):
    """A state change that the lifecycle table does not allow."""


_S = TypeVar("_S", bound=StrEnum)


def _table(enum_cls: type[_S], moves: dict[_S, tuple[_S, ...]]) -> Mapping[_S, frozenset[_S]]:
    return MappingProxyType({member: frozenset(moves.get(member, ())) for member in enum_cls})


_O, _A, _R, _L, _I = OrderStatus, AttemptOutcome, RunStatus, LessonStatus, ImproveStatus

TRANSITIONS: Mapping[type[StrEnum], Mapping[StrEnum, frozenset[StrEnum]]] = MappingProxyType({
    _O: _table(_O, {
        _O.PENDING: (_O.RUNNING, _O.BLOCKED),
        _O.RUNNING: (_O.PENDING, _O.DONE, _O.FAILED),
    }),
    _A: _table(_A, {
        _A.PENDING: (_A.PASSED, _A.GATE_FAILED, _A.REVIEW_REJECTED, _A.ESCALATED, _A.ERROR, _A.TAMPER),
        _A.PASSED: (_A.ERROR,),
    }),
    _R: _table(_R, {
        _R.PLANNED: (_R.RUNNING,),
        _R.RUNNING: (_R.RUNNING, _R.COMPLETED, _R.FAILED, _R.BUDGET_EXCEEDED),
        _R.COMPLETED: (_R.RUNNING, _R.FAILED),
        _R.FAILED: (_R.RUNNING,),
        _R.BUDGET_EXCEEDED: (_R.RUNNING,),
    }),
    _L: _table(_L, {
        _L.OBSERVED: (_L.PROPOSED_CHECK, _L.ENFORCED_RULE, _L.ENFORCED_TEST, _L.DISMISSED),
        _L.PROPOSED_CHECK: (_L.ENFORCED_RULE, _L.ENFORCED_TEST, _L.DISMISSED),
        _L.ENFORCED_RULE: (_L.DISMISSED,),
        _L.ENFORCED_TEST: (_L.ENFORCED_RULE, _L.DISMISSED),
    }),
    _I: _table(_I, {
        _I.OPEN: (_I.TRIAGED, _I.REJECTED),
        _I.TRIAGED: (_I.APPLIED, _I.REJECTED),
        _I.APPLIED: (_I.VERIFIED, _I.REJECTED),
    }),
})


def advance(current: _S, new: _S) -> _S:
    """Return ``new`` if the table allows the move, else raise and name the legal moves."""
    kind = type(current)
    legal = TRANSITIONS[kind][current]
    if type(new) is kind and new in legal:
        return new
    names = ", ".join(sorted(str(m) for m in legal)) or "none (final state)"
    raise IllegalTransition(f"{kind.__name__} {str(current)!r} cannot move to {str(new)!r}; legal moves: {names}")


def parse_state(enum_cls: type[_S], raw: str, *, legacy: Mapping[str, str] | None = None) -> _S:
    """Turn stored text into a member; unknown words raise instead of comparing False."""
    if isinstance(raw, enum_cls):
        return raw
    text = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if legacy:
        text = legacy.get(text, text)
    try:
        return enum_cls(text)
    except ValueError:
        known = ", ".join(m.value for m in enum_cls)
        raise ValueError(f"{enum_cls.__name__}: unknown value {raw!r}; known: {known}") from None


def _words(*enums: type[StrEnum]) -> frozenset[str]:
    return frozenset(member.value for enum_cls in enums for member in enum_cls)


# Field name -> every word that field may hold, across the types that use that name.
VOCAB: Mapping[str, frozenset[str]] = MappingProxyType({
    "status": _words(OrderStatus, RunStatus, LessonStatus, ImproveStatus),
    "outcome": _words(AttemptOutcome),
    "decision": _words(ReviewDecision, SteeringDecision),
})
