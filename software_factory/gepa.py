"""GEPA-style Pareto maker/checker selection (clean-room, stdlib only).

Concept adapted from GEPA (MIT-licensed project; Genetic-Pareto reflective
prompt evolution): keep a pool of candidates scored per instance instead of
collapsing to one average, select parents from the Pareto frontier (a
candidate that is best on some instances survives even if its mean is
mediocre), and mutate by reflecting on concrete failures rather than blind
crossover.  No GEPA code is used or copied.

Here the "prompt" is any maker/checker artefact text (a checker prompt, a
gate configuration, a repair instruction) and instances are evaluation
cases.  Scores are higher-is-better.  All selection is deterministic: the
same pool, seed, and round always pick the same parent, with no global RNG.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "Candidate",
    "aggregate",
    "best_candidate",
    "dominates",
    "pareto_frontier",
    "reflective_mutation_packet",
    "render_mutation_prompt",
    "select_parent",
    "select_ucb",
    "selection_weights",
]


@dataclass(frozen=True)
class Candidate:
    """One maker/checker artefact with per-instance scores (higher is better)."""

    id: str
    content: str
    scores: Mapping[str, float]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.id):
            raise ValueError("candidate id must not be empty")
        if not self.scores:
            raise ValueError(f"candidate {self.id!r} needs at least one instance score")
        cleaned: dict[str, float] = {}
        for instance, score in self.scores.items():
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"score for {instance!r} must be a number")
            value = float(score)
            if not math.isfinite(value):
                raise ValueError(f"score for {instance!r} must be finite")
            cleaned[str(instance)] = value
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "content", str(self.content))
        object.__setattr__(self, "scores", cleaned)
        object.__setattr__(self, "metadata", dict(self.metadata))


def _pool(candidates: Iterable[Candidate]) -> list[Candidate]:
    pool = list(candidates)
    if not pool:
        raise ValueError("at least one candidate is required")
    for candidate in pool:
        if not isinstance(candidate, Candidate):
            raise TypeError("candidates must be Candidate instances")
    ids = [candidate.id for candidate in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate ids must be unique")
    instance_sets = {frozenset(candidate.scores) for candidate in pool}
    if len(instance_sets) != 1:
        raise ValueError("all candidates must be scored on the same instances")
    return pool


def aggregate(candidate: Candidate) -> dict[str, float]:
    """Mean / min / max summary of one candidate's per-instance scores."""
    values = list(candidate.scores.values())
    return {
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "instances": float(len(values)),
    }


def dominates(a: Candidate, b: Candidate) -> bool:
    """True when ``a`` is >= ``b`` on every instance and > on at least one."""
    if set(a.scores) != set(b.scores):
        raise ValueError("candidates must be scored on the same instances")
    return all(a.scores[k] >= b.scores[k] for k in a.scores) and any(
        a.scores[k] > b.scores[k] for k in a.scores
    )


def pareto_frontier(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Non-dominated candidates, best mean first, ties broken by id.

    Equal candidates do not dominate each other, so duplicates both survive;
    that is deliberate, since they may differ in content/metadata.
    """
    pool = _pool(candidates)
    frontier = [
        candidate
        for candidate in pool
        if not any(other is not candidate and dominates(other, candidate) for other in pool)
    ]
    return sorted(frontier, key=lambda c: (-aggregate(c)["mean"], c.id))


def best_candidate(candidates: Iterable[Candidate]) -> Candidate:
    """Highest mean score; ties broken by best worst-case, then id."""
    pool = _pool(candidates)
    return min(
        pool,
        key=lambda c: (-aggregate(c)["mean"], -aggregate(c)["min"], c.id),
    )


def selection_weights(candidates: Iterable[Candidate]) -> dict[str, float]:
    """GEPA-style parent-selection weights over the Pareto frontier.

    Each instance awards one unit of credit split evenly among the frontier
    candidates achieving the best score on it; weights are the normalised
    credit.  Specialists that win some instances keep real selection mass
    even when another candidate has the better mean.  Dominated candidates
    get weight 0.  Weights sum to 1.
    """
    pool = _pool(candidates)
    frontier = pareto_frontier(pool)
    credit = {candidate.id: 0.0 for candidate in pool}
    instances = sorted(pool[0].scores)
    for instance in instances:
        best = max(candidate.scores[instance] for candidate in frontier)
        winners = [c for c in frontier if c.scores[instance] == best]
        for winner in winners:
            credit[winner.id] += 1.0 / len(winners)
    total = sum(credit.values())
    return {candidate_id: value / total for candidate_id, value in credit.items()}


def _deterministic_uniform(seed: int | str, round_index: int) -> float:
    digest = hashlib.sha256(f"gepa-select:{seed}:{round_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def select_parent(
    candidates: Iterable[Candidate],
    *,
    seed: int | str = 0,
    round_index: int = 0,
) -> Candidate:
    """Pick a frontier parent by selection weight, deterministically.

    ``(seed, round_index)`` hashes to a fixed uniform draw over the
    cumulative weights, so a run is exactly reproducible and resumable.
    """
    pool = _pool(candidates)
    weights = selection_weights(pool)
    draw = _deterministic_uniform(seed, round_index)
    cumulative = 0.0
    ordered = sorted(pool, key=lambda c: c.id)
    for candidate in ordered:
        cumulative += weights[candidate.id]
        if draw < cumulative:
            return candidate
    # Floating-point tail: fall back to the last candidate with real weight.
    weighted = [c for c in ordered if weights[c.id] > 0.0]
    return weighted[-1]


def select_ucb(
    candidates: Iterable[Candidate],
    pulls: Mapping[str, int] | None = None,
    *,
    exploration: float = 1.0,
) -> Candidate:
    """Bandit-style UCB pick over the frontier (deterministic, no RNG).

    Score is ``mean + exploration * sqrt(ln(total_pulls + 1) / (pulls + 1))``,
    so under-tried frontier candidates get explored and heavily pulled ones
    must win on merit.  Ties break by id.  Note the bonus is in score units;
    scale ``exploration`` to your score range.
    """
    if exploration < 0:
        raise ValueError("exploration must be non-negative")
    pool = _pool(candidates)
    frontier = pareto_frontier(pool)
    counts = {candidate.id: int((pulls or {}).get(candidate.id, 0)) for candidate in pool}
    if any(count < 0 for count in counts.values()):
        raise ValueError("pull counts must be non-negative")
    total = sum(counts[candidate.id] for candidate in frontier)

    def ucb(candidate: Candidate) -> float:
        bonus = exploration * math.sqrt(math.log(total + 1) / (counts[candidate.id] + 1))
        return aggregate(candidate)["mean"] + bonus

    return min(frontier, key=lambda c: (-ucb(c), c.id))


def reflective_mutation_packet(
    candidate: Candidate,
    failures: Sequence[Mapping[str, Any] | str] = (),
    *,
    max_failures: int = 8,
) -> dict[str, Any]:
    """Build the reflection packet used to mutate ``candidate``.

    ``failures`` are concrete checker/maker failures: mappings with any of
    ``instance``, ``feedback``, ``expected``, ``actual``, ``score`` (or plain
    strings).  They are ordered worst-first when scores are present, capped
    at ``max_failures``, and rendered into a deterministic prompt that asks
    for a targeted revision preserving what already wins.  The packet is
    data, not a model call: the factory decides which model consumes it.
    """
    if max_failures < 1:
        raise ValueError("max_failures must be at least 1")
    normalised: list[dict[str, Any]] = []
    for failure in failures:
        if isinstance(failure, str):
            normalised.append({"instance": "", "feedback": failure})
        elif isinstance(failure, Mapping):
            entry = {
                "instance": str(failure.get("instance", "")),
                "feedback": str(failure.get("feedback", "")),
            }
            for optional in ("expected", "actual"):
                if optional in failure:
                    entry[optional] = str(failure[optional])
            score = failure.get("score", candidate.scores.get(entry["instance"]))
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                entry["score"] = float(score)
            normalised.append(entry)
        else:
            raise TypeError("failures must be strings or mappings")
    normalised.sort(
        key=lambda e: (e.get("score", math.inf), e["instance"], e["feedback"])
    )
    selected = normalised[:max_failures]
    summary = aggregate(candidate)
    strengths = sorted(
        candidate.scores.items(), key=lambda item: (-item[1], item[0])
    )[:3]
    packet: dict[str, Any] = {
        "candidate_id": candidate.id,
        "content": candidate.content,
        "aggregate": summary,
        "per_instance_scores": dict(sorted(candidate.scores.items())),
        "strengths": [
            {"instance": instance, "score": score} for instance, score in strengths
        ],
        "failures": selected,
        "failures_total": len(normalised),
        "instruction": (
            "Revise the artefact below to fix the listed failures. "
            "Diagnose the shared cause before editing, make the smallest "
            "change that addresses it, and preserve the behaviour that "
            "already scores well on the strength instances. "
            "Return only the revised artefact."
        ),
    }
    packet["prompt"] = render_mutation_prompt(packet)
    return packet


def render_mutation_prompt(packet: Mapping[str, Any]) -> str:
    """Render a mutation packet as a plain-text reflective prompt."""
    lines = [
        str(packet.get("instruction", "")),
        "",
        f"Candidate: {packet.get('candidate_id', '')}",
        "Current artefact:",
        str(packet.get("content", "")),
        "",
        "Strengths to preserve:",
    ]
    strengths = packet.get("strengths") or []
    if strengths:
        lines.extend(
            f"- {item['instance']}: score {item['score']:g}" for item in strengths
        )
    else:
        lines.append("- (none recorded)")
    lines.extend(["", "Failures to fix (worst first):"])
    failures = packet.get("failures") or []
    if failures:
        for item in failures:
            label = item.get("instance") or "general"
            line = f"- [{label}] {item.get('feedback', '')}".rstrip()
            if "expected" in item or "actual" in item:
                line += (
                    f" (expected: {item.get('expected', '?')}; "
                    f"actual: {item.get('actual', '?')})"
                )
            lines.append(line)
    else:
        lines.append("- (none recorded)")
    return "\n".join(lines) + "\n"
