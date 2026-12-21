"""Blind A/B + Elo harness for human-render quality (Gemini round-1 consensus).

Every Gemini model in round 1 named the same missing proof: HQI-100 is a
structural proxy, and only blind 2AFC judging against a reference can
award real quality. This module is that harness, stdlib only:

- ``make_blind_manifest`` pairs candidate renders against reference
  renders, shuffles left/right with a seed, and labels them only by
  content hash so the judge cannot tell which is ours.
- ``record_judgment`` / ``elo_ratings`` turn judgments into Elo ratings
  with a Wilson confidence interval on the candidate win rate.
- ``blind_win_rate_for_hqi`` returns the ``blind_win_rate`` evidence
  value ``human_hqi.score_human_build`` accepts, or ``None`` when there
  are too few judgments to claim anything (anti-overclaim gate).

No judgment is ever fabricated here: with zero recorded judgments the
win rate is ``None`` and HQI stays capped.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

MIN_JUDGMENTS_FOR_CLAIM = 20


def _content_id(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


@dataclass(frozen=True)
class BlindPair:
    pair_id: str
    left_id: str
    right_id: str
    # Sealed truth: which side is the candidate. Never shown to judge UI.
    candidate_side: str  # "left" | "right"
    candidate_path: str
    reference_path: str

    def judge_view(self) -> dict[str, str]:
        """What the judge sees: two opaque ids, no provenance."""
        return {"pair_id": self.pair_id, "left": self.left_id,
                "right": self.right_id}


def make_blind_manifest(
    candidate_paths: Sequence[str | Path],
    reference_paths: Sequence[str | Path],
    *,
    seed: int = 1,
) -> list[BlindPair]:
    """Pair each candidate with a reference, randomize sides, seal truth."""
    if not candidate_paths or not reference_paths:
        raise ValueError("need at least one candidate and one reference render")
    rng = random.Random(seed)
    refs = list(reference_paths)
    rng.shuffle(refs)
    pairs: list[BlindPair] = []
    for i, cand in enumerate(candidate_paths):
        ref = refs[i % len(refs)]
        cand_id, ref_id = _content_id(cand), _content_id(ref)
        if rng.random() < 0.5:
            left, right, side = cand_id, ref_id, "left"
        else:
            left, right, side = ref_id, cand_id, "right"
        pair_id = hashlib.sha256(
            f"{seed}:{i}:{cand_id}:{ref_id}".encode()).hexdigest()[:12]
        pairs.append(BlindPair(pair_id, left, right, side,
                               str(cand), str(ref)))
    rng.shuffle(pairs)
    return pairs


@dataclass
class JudgmentLog:
    pairs: Mapping[str, BlindPair]
    judgments: list[tuple[str, str]] = field(default_factory=list)

    def record(self, pair_id: str, winner_side: str) -> None:
        if pair_id not in self.pairs:
            raise ValueError(f"unknown pair_id {pair_id!r}")
        if winner_side not in ("left", "right", "tie"):
            raise ValueError(f"winner_side must be left/right/tie, got {winner_side!r}")
        self.judgments.append((pair_id, winner_side))

    def candidate_record(self) -> tuple[float, int]:
        """(candidate wins counting ties as half, total judgments)."""
        wins = 0.0
        for pair_id, winner in self.judgments:
            if winner == "tie":
                wins += 0.5
            elif winner == self.pairs[pair_id].candidate_side:
                wins += 1.0
        return wins, len(self.judgments)


def elo_ratings(
    log: JudgmentLog, *, k: float = 32.0, start: float = 1500.0,
) -> dict[str, float]:
    """Elo for candidate vs reference pools from recorded judgments."""
    cand, ref = start, start
    for pair_id, winner in log.judgments:
        expected = 1.0 / (1.0 + 10.0 ** ((ref - cand) / 400.0))
        if winner == "tie":
            score = 0.5
        elif winner == log.pairs[pair_id].candidate_side:
            score = 1.0
        else:
            score = 0.0
        delta = k * (score - expected)
        cand += delta
        ref -= delta
    return {"candidate": round(cand, 1), "reference": round(ref, 1)}


def wilson_interval(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = wins / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def blind_win_rate_for_hqi(log: JudgmentLog) -> dict[str, Any] | None:
    """HQI evidence, or None below the minimum judgment count.

    The claimable win rate is the Wilson lower bound, not the point
    estimate, so a lucky small sample cannot inflate HQI.
    """
    wins, total = log.candidate_record()
    if total < MIN_JUDGMENTS_FOR_CLAIM:
        return None
    lo, hi = wilson_interval(wins, total)
    return {
        "blind_win_rate": round(lo, 4),
        "point_estimate": round(wins / total, 4),
        "wilson_95": (round(lo, 4), round(hi, 4)),
        "judgments": total,
        "elo": elo_ratings(log),
    }


# Blind A/B upgrades (Neon Medium stress matrix, Helium Low defect tags,
# Carbon Medium pre-gate). Carbon High 45-pair equivalence gate stays floor.
DEFECT_TAGS = ("eye_stare", "nose_blob", "lip_tube", "hairline_alias",
               "collar_box", "ear_paddle", "skin_plastic", "brow_paint")
MIN_PAIRS_EQUIVALENCE = 45


def stress_matrix_cells(
    views: Sequence[str] = ("front", "three_quarter", "profile"),
    rigs: Sequence[str] = ("rembrandt", "butterfly", "split", "daylight"),
    expressions: Sequence[str] = ("neutral", "smile", "jaw_open"),
) -> list[dict[str, str]]:
    """Views x rigs x expressions cells for the 60-pair stress matrix."""
    return [{"view": v, "rig": r, "expression": e}
            for v in views for r in rigs for e in expressions]


def ab_pre_gate(dimension_scores: Mapping[str, float]) -> dict[str, Any]:
    """No blind A/B promotion below the dimension floor (Helium Low /
    Carbon Medium): every core dimension >= 55 and HQI core mean >= 70
    before a win rate may be claimed as quality."""
    core = [dimension_scores[k] for k in
            ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9")
            if k in dimension_scores]
    if not core:
        return {"pass": False, "reason": "no dimension scores"}
    return {
        "pass": bool(min(core) >= 55.0 and sum(core) / len(core) >= 70.0),
        "min_dimension": round(min(core), 2),
        "core_mean": round(sum(core) / len(core), 2),
        "floor": 55.0,
    }
