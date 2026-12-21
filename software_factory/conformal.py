"""Split-conformal calibration for checker gates (clean-room, stdlib only).

Concept adapted from the split-conformal prediction method popularised by
MAPIE (BSD-3-Clause project); no MAPIE code is used or copied.  The maths is
the textbook finite-sample construction:

Given ``n`` exchangeable calibration nonconformity scores (lower is better,
e.g. a checker's error/severity score on held-out work) and a miscoverage
level ``alpha``, the threshold is the ``k``-th smallest calibration score
with ``k = ceil((n + 1) * (1 - alpha))``.  Accepting a new item whose score
is at or below that threshold then carries the distribution-free marginal
guarantee ``P(accept a conforming item) >= 1 - alpha``, provided the new
item is exchangeable with the calibration set.  When ``k > n`` the data
cannot support the requested level and the threshold is ``+inf`` (accept
everything) rather than a silently over-confident finite number.

This turns a checker gate from a hand-picked magic threshold into a
threshold with an auditable coverage receipt.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "Calibration",
    "calibrate",
    "checker_gate",
    "conformal_quantile",
    "empirical_coverage",
]


def _validate_scores(scores: Iterable[float]) -> list[float]:
    values: list[float] = []
    for score in scores:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(f"calibration scores must be numbers, got {type(score).__name__}")
        value = float(score)
        if not math.isfinite(value):
            raise ValueError("calibration scores must be finite")
        values.append(value)
    if not values:
        raise ValueError("at least one calibration score is required")
    return values


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a number")
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return value


def _validate_score(score: float, name: str = "score") -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(score)
    if math.isnan(value):
        raise ValueError(f"{name} must not be NaN")
    return value


@dataclass(frozen=True)
class Calibration:
    """A split-conformal threshold plus the facts backing its guarantee."""

    threshold: float
    alpha: float
    n: int
    rank: int  # 1-based order statistic used; may exceed n (threshold = inf)
    quantile_level: float  # finite-sample corrected level, capped at 1.0

    @property
    def coverage_target(self) -> float:
        """Nominal marginal coverage, ``1 - alpha``."""
        return 1.0 - self.alpha

    @property
    def is_trivial(self) -> bool:
        """True when calibration data cannot support ``alpha`` (threshold inf)."""
        return math.isinf(self.threshold)

    @property
    def guarantee(self) -> str:
        return (
            f"marginal coverage >= {self.coverage_target:.4f} at alpha={self.alpha:g} "
            f"from n={self.n} calibration scores, under exchangeability of the "
            "new item with the calibration set"
        )

    def accepts(self, score: float) -> bool:
        """True when a nonconformity ``score`` is at or below the threshold."""
        return _validate_score(score) <= self.threshold

    def receipt(self) -> dict[str, Any]:
        """JSON-serialisable coverage receipt (inf threshold becomes null)."""
        return {
            "method": "split-conformal",
            "alpha": self.alpha,
            "coverage_target": self.coverage_target,
            "n_calibration": self.n,
            "rank": self.rank,
            "quantile_level": self.quantile_level,
            "threshold": None if self.is_trivial else self.threshold,
            "threshold_is_inf": self.is_trivial,
            "guarantee": self.guarantee,
        }


def calibrate(scores: Sequence[float] | Iterable[float], alpha: float = 0.1) -> Calibration:
    """Calibrate a checker threshold from held-out nonconformity scores.

    ``scores`` are lower-is-better nonconformity scores from items known to
    be acceptable (the calibration split).  ``alpha`` is the tolerated
    miscoverage: the gate is guaranteed to accept a fresh conforming item
    with probability at least ``1 - alpha`` under exchangeability.
    """
    values = sorted(_validate_scores(scores))
    level_alpha = _validate_alpha(alpha)
    n = len(values)
    rank = math.ceil((n + 1) * (1.0 - level_alpha))
    quantile_level = min(rank / n, 1.0)
    threshold = values[rank - 1] if rank <= n else math.inf
    return Calibration(
        threshold=threshold,
        alpha=level_alpha,
        n=n,
        rank=rank,
        quantile_level=quantile_level,
    )


def conformal_quantile(scores: Sequence[float] | Iterable[float], alpha: float = 0.1) -> float:
    """Just the finite-sample corrected conformal quantile (may be ``inf``)."""
    return calibrate(scores, alpha).threshold


def empirical_coverage(scores: Iterable[float], threshold: float) -> float:
    """Fraction of ``scores`` at or below ``threshold`` (diagnostic only)."""
    values = _validate_scores(scores)
    limit = _validate_score(threshold, "threshold")
    covered = sum(1 for value in values if value <= limit)
    return covered / len(values)


def checker_gate(
    score: float,
    calibration: Calibration,
    *,
    checker: str = "checker",
) -> dict[str, Any]:
    """Decide one checker score against a calibration, with a signed-off receipt.

    Returns a deterministic, JSON-serialisable dict.  ``receipt_sha256`` is
    the SHA-256 of the canonical JSON of every other field, so a stored
    receipt can be re-verified offline and tampering is evident.
    """
    if not isinstance(calibration, Calibration):
        raise TypeError("calibration must be a Calibration from calibrate()")
    value = _validate_score(score)
    accepted = value <= calibration.threshold
    margin = calibration.threshold - value
    receipt: dict[str, Any] = {
        "checker": str(checker),
        "decision": "accept" if accepted else "reject",
        "accepted": accepted,
        "score": value,
        "margin": None if math.isinf(margin) else margin,
        "calibration": calibration.receipt(),
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return receipt
