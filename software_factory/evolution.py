"""Statistical & evolutionary brakes bridging split-conformal calibration, GEPA Pareto selection, and Rattle Loops.

Connects three clean-room stdlib engines:
1. ``conformal.py``: converts hand-picked gate thresholds into finite-sample
   distribution-free split-conformal profiles (``.factory/calibrations/*.json``)
   emitting offline-verifiable checker receipts and ``GateResult`` objects.
2. ``gepa.py`` + ``loops.py``: equips maker-checker verification loops with a
   Pareto archive (``ParetoLoopArchive``) over per-criterion attempt scores so
   specialist attempts that solve hard criteria survive, dominated attempts are
   never chosen as parents, and makers receive reflective mutation packets
   preserving strengths while fixing concrete ``FailurePacket`` failures.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .conformal import Calibration, calibrate, checker_gate, empirical_coverage
from .gepa import (
    Candidate,
    pareto_frontier,
    reflective_mutation_packet,
    select_parent,
    select_ucb,
    selection_weights,
)
from .loops import (
    CHAIN_GENESIS,
    AgentConfig,
    CheckerVerdict,
    CompletionCriteriaContract,
    Criterion,
    FailurePacket,
    LoopBudget,
    LoopSpec,
    MakerAttempt,
    build_chain_link,
    build_loop_receipt,
    default_checker,
    loop_is_done,
    verify_hash_chain,
    verify_loop_receipt,
)
from .models import GateResult, utc_now_iso

CONFORMAL_PROFILE_SCHEMA = "1.0"
CONFORMAL_PROFILE_KIND = "conformal-profile"


def _canonical_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Split-Conformal Calibration Store & Gate Evaluator
# ---------------------------------------------------------------------------


def calibrate_gate_profile(
    gate_name: str,
    scores: Sequence[float],
    *,
    alpha: float = 0.1,
    higher_is_better: bool = False,
    metric: str = "nonconformity",
) -> dict[str, Any]:
    """Calibrate a distribution-free split-conformal gate profile from held-out scores."""
    clean_name = str(gate_name).strip()
    if not clean_name:
        raise ValueError("gate_name must not be empty")
    raw_scores = [float(s) for s in scores]
    nonconf = [-s for s in raw_scores] if higher_is_better else list(raw_scores)
    cal = calibrate(nonconf, alpha=alpha)
    emp_cov = empirical_coverage(nonconf, cal.threshold)

    payload: dict[str, Any] = {
        "schema_version": CONFORMAL_PROFILE_SCHEMA,
        "kind": CONFORMAL_PROFILE_KIND,
        "generated_at": utc_now_iso(),
        "gate": clean_name,
        "metric": str(metric),
        "higher_is_better": bool(higher_is_better),
        "empirical_coverage": round(emp_cov, 6),
        "calibration": cal.receipt(),
    }
    digest = _sha256_bytes(_canonical_bytes(payload))
    return {**payload, "payload_sha256": digest}


def verify_calibration_profile(profile: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify integrity of a stored split-conformal calibration profile."""
    errors: list[str] = []
    if not isinstance(profile, Mapping):
        return False, ["profile must be a JSON object"]
    if profile.get("kind") != CONFORMAL_PROFILE_KIND:
        errors.append(f"unexpected profile kind: {profile.get('kind')!r}")
    recorded = str(profile.get("payload_sha256") or "")
    body = {k: v for k, v in profile.items() if k != "payload_sha256"}
    expected = _sha256_bytes(_canonical_bytes(body))
    if not recorded or not hmac.compare_digest(recorded, expected):
        errors.append("profile payload_sha256 mismatch")
    cal = profile.get("calibration")
    if not isinstance(cal, Mapping) or cal.get("method") != "split-conformal":
        errors.append("profile missing valid split-conformal calibration payload")
    return len(errors) == 0, errors


def _calibration_from_profile(profile: Mapping[str, Any]) -> Calibration:
    ok, errs = verify_calibration_profile(profile)
    if not ok:
        raise ValueError(f"invalid calibration profile: {'; '.join(errs)}")
    cal = profile["calibration"]
    is_inf = bool(cal.get("threshold_is_inf", False))
    threshold = math.inf if is_inf else float(cal["threshold"])
    return Calibration(
        threshold=threshold,
        alpha=float(cal["alpha"]),
        n=int(cal["n_calibration"]),
        rank=int(cal["rank"]),
        quantile_level=float(cal["quantile_level"]),
    )


def save_calibration_profile(repo_root: Path, profile: Mapping[str, Any]) -> Path:
    """Atomically save a verified conformal profile to ``.factory/calibrations/<gate>.json``."""
    ok, errs = verify_calibration_profile(profile)
    if not ok:
        raise ValueError(f"cannot save invalid calibration profile: {'; '.join(errs)}")
    gate_slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(profile["gate"]))
    dest = Path(repo_root).resolve() / ".factory" / "calibrations" / f"{gate_slug}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(profile), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def load_calibration_profile(repo_root: Path, gate_name: str) -> dict[str, Any]:
    """Load and verify a saved conformal calibration profile."""
    gate_slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(gate_name).strip())
    path = Path(repo_root).resolve() / ".factory" / "calibrations" / f"{gate_slug}.json"
    if not path.is_file():
        raise FileNotFoundError(f"calibration profile not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    ok, errs = verify_calibration_profile(data)
    if not ok:
        raise ValueError(f"corrupt calibration profile {path}: {'; '.join(errs)}")
    return data


def evaluate_calibrated_gate(
    score: float,
    profile: Mapping[str, Any],
    *,
    reject_trivial: bool = False,
) -> tuple[dict[str, Any], GateResult]:
    """Evaluate a checker score against a split-conformal profile, returning receipt + GateResult."""
    cal = _calibration_from_profile(profile)
    higher_is_better = bool(profile.get("higher_is_better", False))
    nonconf_score = -float(score) if higher_is_better else float(score)
    receipt = checker_gate(nonconf_score, cal, checker=str(profile["gate"]))
    accepted = bool(receipt["accepted"]) and not (reject_trivial and cal.is_trivial)

    if cal.is_trivial:
        limit_str = "+inf (insufficient calibration samples)"
    elif higher_is_better:
        limit_str = f">= {-cal.threshold:g}"
    else:
        limit_str = f"<= {cal.threshold:g}"

    status_word = "ACCEPT" if accepted else "REJECT"
    msg = (
        f"conformal[{profile['gate']}] {status_word}: score={float(score):g} "
        f"(limit {limit_str}, alpha={cal.alpha:g}, n={cal.n})"
    )
    gate_res = GateResult(
        name=f"conformal:{profile['gate']}",
        command="sf-conformal-gate",
        exit_code=0 if accepted else 1,
        passed=accepted,
        duration_s=0.0,
        output_tail=msg,
        output_sha256=_sha256_bytes(msg.encode("utf-8")),
    )
    return receipt, gate_res


# ---------------------------------------------------------------------------
# GEPA Pareto Maker-Checker Loop Archive & Runner
# ---------------------------------------------------------------------------


class ParetoLoopArchive:
    """Tracks maker attempts as GEPA Pareto candidates across per-criterion scores."""

    def __init__(self, criterion_ids: Sequence[str]) -> None:
        self.criterion_ids = [str(c) for c in criterion_ids]
        if not self.criterion_ids:
            raise ValueError("criterion_ids must not be empty")
        self._candidates: list[Candidate] = []
        self._attempts: dict[str, MakerAttempt] = {}
        self._verdicts: dict[str, CheckerVerdict] = {}
        self._pulls: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._candidates)

    def record(
        self,
        attempt: MakerAttempt,
        verdict: CheckerVerdict,
        *,
        continuous_scores: Mapping[str, float] | None = None,
    ) -> Candidate:
        """Record an evaluated attempt in the Pareto pool."""
        cid = f"iter-{attempt.iteration}"
        result_by_id = {r.criterion_id: r for r in verdict.results}
        scores: dict[str, float] = {}
        for crit_id in self.criterion_ids:
            if continuous_scores is not None and crit_id in continuous_scores:
                scores[crit_id] = float(continuous_scores[crit_id])
            else:
                res = result_by_id.get(crit_id)
                scores[crit_id] = 1.0 if (res is not None and res.passed) else 0.0
        content = json.dumps(attempt.artifacts, sort_keys=True)
        cand = Candidate(
            id=cid,
            content=content,
            scores=scores,
            metadata={
                "iteration": attempt.iteration,
                "summary": attempt.summary,
                "criteria_passed": verdict.criteria_passed,
                "criteria_total": verdict.criteria_total,
            },
        )
        self._candidates.append(cand)
        self._attempts[cid] = attempt
        self._verdicts[cid] = verdict
        self._pulls.setdefault(cid, 0)
        return cand

    def frontier(self) -> list[Candidate]:
        return pareto_frontier(self._candidates)

    def weights(self) -> dict[str, float]:
        return selection_weights(self._candidates)

    def select_next_parent(
        self,
        round_index: int,
        *,
        seed: int = 0,
        strategy: str = "pareto",
        exploration: float = 0.5,
    ) -> tuple[Candidate, MakerAttempt, CheckerVerdict]:
        """Select a non-dominated frontier parent deterministically."""
        if strategy == "ucb":
            parent = select_ucb(self._candidates, self._pulls, exploration=exploration)
        elif strategy == "pareto":
            parent = select_parent(self._candidates, seed=seed, round_index=round_index)
        else:
            raise ValueError(f"unknown selection strategy {strategy!r}; expected 'pareto' or 'ucb'")
        self._pulls[parent.id] = self._pulls.get(parent.id, 0) + 1
        return parent, self._attempts[parent.id], self._verdicts[parent.id]

    def build_reflection(
        self,
        parent: Candidate,
        verdict: CheckerVerdict,
        failure_packet: FailurePacket | None = None,
    ) -> dict[str, Any]:
        """Synthesize a GEPA reflective mutation packet from the chosen Pareto parent."""
        failures: list[dict[str, Any]] = []
        for res in verdict.results:
            if not res.passed:
                failures.append(
                    {
                        "instance": res.criterion_id,
                        "feedback": res.remediation or res.evidence,
                        "expected": "pass",
                        "actual": f"fail ({res.evidence[:120]})",
                        "score": parent.scores.get(res.criterion_id, 0.0),
                    }
                )
        if not failures and failure_packet is not None:
            for item in failure_packet.failed_criteria:
                failures.append(
                    {
                        "instance": str(item.get("criterion_id", "")),
                        "feedback": str(item.get("remediation") or item.get("evidence") or ""),
                    }
                )
        return reflective_mutation_packet(parent, failures)

    def summary(self) -> dict[str, Any]:
        if not self._candidates:
            return {
                "total_candidates": 0,
                "frontier_ids": [],
                "dominated_ids": [],
                "selection_weights": {},
            }
        front = self.frontier()
        front_ids = [c.id for c in front]
        front_set = set(front_ids)
        return {
            "total_candidates": len(self._candidates),
            "frontier_ids": front_ids,
            "dominated_ids": [c.id for c in self._candidates if c.id not in front_set],
            "selection_weights": self.weights(),
        }


def run_pareto_loop(
    spec: LoopSpec,
    maker_fn: Callable[
        [int, FailurePacket | None, dict[str, Any] | None, MakerAttempt | None],
        MakerAttempt,
    ],
    *,
    checker_fn: Callable[[LoopSpec, MakerAttempt], CheckerVerdict] | None = None,
    seed: int = 0,
    strategy: str = "pareto",
    hmac_key: str | None = None,
) -> dict[str, Any]:
    """Run a verified maker-checker loop guided by GEPA Pareto parent selection."""
    spec_errors = spec.validate()
    if spec_errors:
        raise ValueError(f"invalid LoopSpec: {'; '.join(spec_errors)}")

    checker = checker_fn or default_checker
    archive = ParetoLoopArchive([c.id for c in spec.completion_criteria.criteria])
    chain: list[dict[str, Any]] = []
    prev_hash = CHAIN_GENESIS

    t0 = time.perf_counter()
    tokens_used = 0
    iterations_used = 0
    budget_exhausted = False
    failure_packet: FailurePacket | None = None
    reflection_packet: dict[str, Any] | None = None
    parent_attempt: MakerAttempt | None = None
    last_verdict: CheckerVerdict | None = None
    parent_history: list[str] = []

    for iteration in range(1, spec.budget.max_iterations + 1):
        elapsed = time.perf_counter() - t0
        if tokens_used >= spec.budget.max_tokens or elapsed >= spec.budget.max_seconds:
            budget_exhausted = True
            break

        attempt = maker_fn(iteration, failure_packet, reflection_packet, parent_attempt)
        attempt.iteration = iteration
        verdict = checker(spec, attempt)
        iterations_used = iteration
        tokens_used += max(0, int(attempt.tokens_used)) + max(0, int(verdict.tokens_used))
        elapsed = time.perf_counter() - t0
        last_verdict = verdict

        archive.record(attempt, verdict)

        if verdict.approved:
            failure_packet = None
            link = build_chain_link(
                iteration=iteration,
                prev_hash=prev_hash,
                attempt=attempt,
                verdict=verdict,
                failure_packet=None,
                tokens_used_cumulative=tokens_used,
                elapsed_s_cumulative=elapsed,
            )
            chain.append(link)
            prev_hash = link["entry_hash"]
            break

        failure_packet = FailurePacket(
            loop_id=spec.loop_id,
            iteration=iteration,
            failed_criteria=[
                {
                    "criterion_id": r.criterion_id,
                    "description": r.description,
                    "failure_reason": r.failure_reason,
                    "evidence": r.evidence,
                    "remediation": r.remediation,
                }
                for r in verdict.results
                if not r.passed
            ],
            passed_criteria_ids=[r.criterion_id for r in verdict.results if r.passed],
            half_done_detected=verdict.half_done_detected,
            remaining_iterations=max(0, spec.budget.max_iterations - iteration),
            remaining_tokens=max(0, spec.budget.max_tokens - tokens_used),
            remaining_seconds=max(0.0, spec.budget.max_seconds - elapsed),
        )
        link = build_chain_link(
            iteration=iteration,
            prev_hash=prev_hash,
            attempt=attempt,
            verdict=verdict,
            failure_packet=failure_packet,
            tokens_used_cumulative=tokens_used,
            elapsed_s_cumulative=elapsed,
        )
        chain.append(link)
        prev_hash = link["entry_hash"]

        if iteration < spec.budget.max_iterations:
            parent_cand, parent_attempt, parent_verdict = archive.select_next_parent(
                round_index=iteration,
                seed=seed,
                strategy=strategy,
            )
            parent_history.append(parent_cand.id)
            reflection_packet = archive.build_reflection(
                parent_cand,
                parent_verdict,
                failure_packet=failure_packet,
            )

    elapsed_total = time.perf_counter() - t0
    if last_verdict is None:
        budget_exhausted = True
        criteria_total = len(spec.completion_criteria.criteria)
        criteria_passed = 0
        criteria_failed = criteria_total
        checker_approved = False
    else:
        criteria_total = last_verdict.criteria_total
        criteria_passed = last_verdict.criteria_passed
        criteria_failed = last_verdict.criteria_failed
        checker_approved = last_verdict.approved
        if not checker_approved and (
            iterations_used >= spec.budget.max_iterations
            or tokens_used >= spec.budget.max_tokens
            or elapsed_total >= spec.budget.max_seconds
        ):
            budget_exhausted = True

    chain_head = chain[-1]["entry_hash"] if chain else CHAIN_GENESIS
    chain_ok, _chain_errs = verify_hash_chain(chain, chain_head)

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
    status = "done" if provisional_done else ("budget_exhausted" if budget_exhausted else "rejected")
    verdict_label = "win" if provisional_done else "rejected"

    receipt = build_loop_receipt(
        spec=spec,
        status=status,
        verdict=verdict_label,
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

    return {
        "status": status,
        "verdict": verdict_label,
        "done": final_done,
        "iterations_used": iterations_used,
        "receipt_verified": receipt_ok,
        "receipt_errors": receipt_errs,
        "receipt": receipt,
        "pareto": {
            **archive.summary(),
            "parent_history": parent_history,
        },
    }


def demo_evolution() -> dict[str, Any]:
    """Zero-token deterministic proof of split-conformal gating + GEPA Pareto loop evolution."""
    # 1. Split-conformal gate calibration on 19 held-out conforming error scores
    cal_scores = [round(0.05 * i, 3) for i in range(1, 20)]
    profile = calibrate_gate_profile("hallucination_rate", cal_scores, alpha=0.1)
    acc_receipt, acc_gate = evaluate_calibrated_gate(0.40, profile)
    rej_receipt, rej_gate = evaluate_calibrated_gate(1.50, profile)

    # 2. GEPA Pareto maker-checker loop with specialist survival & dominated rejection
    spec = LoopSpec(
        loop_id="gepa-pareto-demo",
        goal="Ship safe parser passing syntax, zero-TODO, and contract invariants",
        maker=AgentConfig(name="helium-maker", role="maker", model_tier="helium"),
        checker=AgentConfig(name="neon-checker", role="checker", model_tier="neon"),
        budget=LoopBudget(max_iterations=4, max_tokens=20_000, max_seconds=30.0),
        completion_criteria=CompletionCriteriaContract(
            contract_id="pareto-demo-contract",
            summary="Port parser passes syntax/hygiene, ValueError guard, and runtime bounds",
            criteria=[
                Criterion(
                    id="C1_hygiene",
                    description="Module parses cleanly and has no TODO or silent except",
                    kind="ban_hygiene",
                    artifact="parser.py",
                    remediation="Ensure valid Python syntax with zero TODO comments or silent excepts.",
                ),
                Criterion(
                    id="C2_contains_guard",
                    description="Includes explicit ValueError bounds check",
                    kind="contains",
                    target="ValueError",
                    artifact="parser.py",
                    remediation="Raise ValueError for out-of-range ports.",
                ),
                Criterion(
                    id="C3_bounds_exec",
                    description="parse_port accepts 443 and rejects 0 and 70000",
                    kind="python_exec",
                    target=(
                        "assert parse_port('443') == 443\n"
                        "for bad in ('0', '70000'):\n"
                        "    try:\n"
                        "        parse_port(bad)\n"
                        "        raise AssertionError('expected ValueError')\n"
                        "    except ValueError:\n"
                        "        pass\n"
                    ),
                    artifact="parser.py",
                    remediation="Validate 1 <= val <= 65535 and raise ValueError otherwise.",
                ),
            ],
        ),
    )

    def pareto_maker(
        iteration: int,
        failure_packet: FailurePacket | None,
        reflection: dict[str, Any] | None,
        parent: MakerAttempt | None,
    ) -> MakerAttempt:
        if iteration == 1:
            # Passes C1 + C2, misses C3 (specialist on syntax & hygiene)
            code = "def parse_port(raw: str) -> int:\n    return int(raw)\n"
        elif iteration == 2:
            # Passes C3 (ValueError) + C1, regresses C2 (TODO comment) -> orthogonal specialist
            code = (
                "# TODO: tighten upper bound\n"
                "def parse_port(raw: str) -> int:\n"
                "    val = int(raw)\n"
                "    if val < 1:\n"
                "        raise ValueError('port must be positive')\n"
                "    return val\n"
            )
        elif iteration == 3:
            # Dominated regression: breaks C1 + C2 + C3
            code = "# TODO: broken\ndef parse_port(:\n"
        else:
            # Guided by non-dominated frontier parent + reflective mutation packet
            assert reflection is not None
            assert parent is not None
            assert parent.iteration in (1, 2)
            code = (
                "def parse_port(raw: str) -> int:\n"
                "    val = int(raw)\n"
                "    if not 1 <= val <= 65535:\n"
                "        raise ValueError('port out of range')\n"
                "    return val\n"
            )
        return MakerAttempt(
            iteration=iteration,
            summary=f"attempt {iteration}",
            artifacts={"parser.py": code},
            claims_done=(iteration >= 1),
            tokens_used=250,
        )

    loop_res = run_pareto_loop(spec, pareto_maker, seed=7, strategy="pareto")
    dominated_never_selected = "iter-3" not in loop_res["pareto"]["parent_history"]
    passed = (
        acc_gate.passed
        and (not rej_gate.passed)
        and profile["empirical_coverage"] >= 0.9
        and loop_res["done"]
        and loop_res["receipt_verified"]
        and "iter-3" in loop_res["pareto"]["dominated_ids"]
        and dominated_never_selected
    )
    return {
        "verdict": "win" if passed else "rejected",
        "conformal": {
            "profile": profile,
            "accept_decision": acc_receipt["decision"],
            "reject_decision": rej_receipt["decision"],
            "accept_receipt": acc_receipt,
            "reject_receipt": rej_receipt,
        },
        "pareto_loop": {
            "done": loop_res["done"],
            "iterations_used": loop_res["iterations_used"],
            "receipt_verified": loop_res["receipt_verified"],
            "pareto": loop_res["pareto"],
            "dominated_never_selected": dominated_never_selected,
            "receipt": loop_res["receipt"],
        },
    }
