"""Pre-flight DAG execution, parallelism, routing, and budget simulator.

Deterministically simulates a factory DAG before spending any tokens:
- Validates acyclicity and dependency references via ``validate_dag``.
- Schedules waves using the exact ``select_runnable`` and ``scopes_overlap``
  rules enforced by ``FactoryEngine``.
- Computes critical path, theoretical vs achievable parallelism, and exact
  pairs of independent work orders serialized by overlapping ``scope_files``.
- Projects per-order model routes (attempt 1, retry, hard escalation, cold
  reviewer) and computes expected vs worst-case token and USD cost envelopes
  against ``config.budget``.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

from typing import Any, Sequence

from .config import FactoryConfig
from .ledger import scopes_overlap, select_runnable, validate_dag
from .models import TokenUsage, WorkOrder
from .router import (
    choose_coder_route,
    choose_reviewer_route,
    estimate_cost_usd,
    score_complexity,
)


def _critical_path(orders: Sequence[WorkOrder]) -> list[str]:
    if not orders:
        return []
    by_id = {o.id: o for o in orders}
    memo: dict[str, list[str]] = {}

    def longest_to(oid: str) -> list[str]:
        if oid in memo:
            return memo[oid]
        order = by_id[oid]
        best_prefix: list[str] = []
        for dep in sorted(order.depends_on):
            cand = longest_to(dep)
            if len(cand) > len(best_prefix) or (len(cand) == len(best_prefix) and cand < best_prefix):
                best_prefix = cand
        memo[oid] = [*best_prefix, oid]
        return memo[oid]

    best: list[str] = []
    for order in sorted(orders, key=lambda o: o.id):
        path = longest_to(order.id)
        if len(path) > len(best) or (len(path) == len(best) and path < best):
            best = path
    return best


def _estimate_attempt_usage(
    order: WorkOrder,
    profile_max_prompt: int,
    base_input_tokens: int,
    base_output_tokens: int,
) -> TokenUsage:
    complexity, _ = score_complexity(order)
    scale = 0.75 + 0.75 * complexity + 0.1 * min(len(order.scope_files), 6)
    in_tok = min(profile_max_prompt, max(300, int(round(base_input_tokens * scale))))
    out_tok = max(150, int(round(base_output_tokens * scale)))
    return TokenUsage(input_tokens=in_tok, output_tokens=out_tok)


def simulate_dag(
    orders: Sequence[WorkOrder],
    config: FactoryConfig,
    *,
    base_input_tokens: int = 2400,
    base_output_tokens: int = 900,
    review_input_tokens: int = 1600,
    review_output_tokens: int = 350,
) -> dict[str, Any]:
    """Deterministically simulate DAG waves, scope bottlenecks, routing, and cost bounds."""
    order_list = [WorkOrder.from_dict(o.to_dict()) for o in orders]
    for order in order_list:
        order.status = "pending"
    validate_dag(order_list)

    max_parallel = max(1, int(config.budget.max_parallel))
    waves: list[dict[str, Any]] = []
    scope_conflicts: list[dict[str, Any]] = []
    seen_conflict_pairs: set[tuple[str, str]] = set()
    by_id = {o.id: o for o in order_list}

    remaining = len(order_list)
    wave_num = 0
    while remaining > 0:
        wave_num += 1
        ready_all = [
            o
            for o in order_list
            if o.status == "pending"
            and all(by_id[dep].status == "done" for dep in o.depends_on if dep in by_id)
        ]
        ready_all.sort(key=lambda o: (o.priority, o.id))
        selected = select_runnable(order_list, set(), max_parallel)
        if not selected:
            raise RuntimeError("DAG simulation stalled with pending orders remaining")
        selected_ids = {o.id for o in selected}

        deferred_scope: list[str] = []
        for cand in ready_all:
            if cand.id in selected_ids:
                continue
            for chosen in selected:
                if scopes_overlap(cand.scope_files, chosen.scope_files):
                    deferred_scope.append(cand.id)
                    pair = tuple(sorted((cand.id, chosen.id)))
                    if pair not in seen_conflict_pairs:
                        seen_conflict_pairs.add(pair)
                        scope_conflicts.append(
                            {
                                "orders": list(pair),
                                "wave": wave_num,
                                "scope_a": list(by_id[pair[0]].scope_files),
                                "scope_b": list(by_id[pair[1]].scope_files),
                            }
                        )
                    break

        waves.append(
            {
                "wave": wave_num,
                "orders": [o.id for o in selected],
                "deferred_by_scope_conflict": deferred_scope,
            }
        )
        for o in selected:
            o.status = "done"
            remaining -= 1

    crit_path = _critical_path(order_list)
    total_orders = len(order_list)
    num_waves = len(waves)
    speedup = round(total_orders / num_waves, 3) if num_waves > 0 else 1.0
    utilization = round(total_orders / (num_waves * max_parallel), 3) if num_waves > 0 else 0.0

    route_rows: list[dict[str, Any]] = []
    expected_tokens = 0
    expected_cost = 0.0
    worst_tokens = 0
    worst_cost = 0.0

    for order in sorted(order_list, key=lambda o: (o.priority, o.id)):
        comp_score, comp_reasons = score_complexity(order)
        r1 = choose_coder_route(order, attempt=1, config=config)
        rev = choose_reviewer_route(order, config=config)

        u1 = _estimate_attempt_usage(order, r1.profile.max_prompt_tokens, base_input_tokens, base_output_tokens)
        u1.cost_usd = estimate_cost_usd(u1, r1.profile)
        ur = TokenUsage(
            input_tokens=min(rev.profile.max_prompt_tokens, review_input_tokens),
            output_tokens=review_output_tokens,
        )
        ur.cost_usd = estimate_cost_usd(ur, rev.profile)

        order_exp_tok = u1.total_tokens + ur.total_tokens
        order_exp_cost = round(u1.cost_usd + ur.cost_usd, 6)
        expected_tokens += order_exp_tok
        expected_cost += order_exp_cost

        order_worst_tok = 0
        order_worst_cost = 0.0
        escalation_path: list[str] = []
        for att in range(1, config.budget.max_attempts_per_order + 1):
            ra = choose_coder_route(order, attempt=att, config=config)
            escalation_path.append(f"{ra.tier}:{ra.profile.model_id}")
            ua = _estimate_attempt_usage(
                order,
                ra.profile.max_prompt_tokens,
                base_input_tokens if att == 1 else int(base_input_tokens * 0.65),
                base_output_tokens,
            )
            ua.cost_usd = estimate_cost_usd(ua, ra.profile)
            order_worst_tok += ua.total_tokens + ur.total_tokens
            order_worst_cost += ua.cost_usd + ur.cost_usd

        worst_tokens += order_worst_tok
        worst_cost += order_worst_cost

        route_rows.append(
            {
                "id": order.id,
                "title": order.title,
                "complexity": comp_score,
                "complexity_reasons": comp_reasons,
                "attempt_1_tier": r1.tier,
                "attempt_1_model": r1.profile.model_id,
                "reviewer_tier": rev.tier,
                "reviewer_model": rev.profile.model_id,
                "escalation_path": escalation_path,
                "expected_tokens": order_exp_tok,
                "expected_cost_usd": round(order_exp_cost, 6),
                "worst_case_tokens": order_worst_tok,
                "worst_case_cost_usd": round(order_worst_cost, 6),
            }
        )

    expected_cost = round(expected_cost, 6)
    worst_cost = round(worst_cost, 6)

    warnings: list[str] = []
    recommendations: list[str] = []
    verdict = "feasible"

    if expected_tokens > config.budget.max_total_tokens:
        verdict = "exceeds_budget"
        warnings.append(
            f"expected tokens ({expected_tokens}) exceed budget.max_total_tokens ({config.budget.max_total_tokens})"
        )
        recommendations.append(
            f"Raise budget.max_total_tokens to at least {int(expected_tokens * 1.25)} or split large work orders."
        )
    elif worst_tokens > config.budget.max_total_tokens:
        verdict = "at_risk"
        warnings.append(
            f"worst-case retry tokens ({worst_tokens}) exceed budget.max_total_tokens ({config.budget.max_total_tokens})"
        )
        recommendations.append(
            f"Consider budget.max_total_tokens >= {worst_tokens} if retries are expected."
        )

    if expected_cost > config.budget.max_cost_usd:
        verdict = "exceeds_budget"
        warnings.append(
            f"expected cost (${expected_cost:.4f}) exceeds budget.max_cost_usd (${config.budget.max_cost_usd:.4f})"
        )
        recommendations.append(
            f"Raise budget.max_cost_usd to at least ${expected_cost * 1.25:.4f} or switch routine orders to antigravity preset."
        )
    elif worst_cost > config.budget.max_cost_usd:
        if verdict == "feasible":
            verdict = "at_risk"
        warnings.append(
            f"worst-case retry cost (${worst_cost:.4f}) exceeds budget.max_cost_usd (${config.budget.max_cost_usd:.4f})"
        )

    if scope_conflicts:
        warnings.append(
            f"{len(scope_conflicts)} independent order pair(s) serialized due to overlapping or empty scope_files"
        )
        recommendations.append(
            "Narrow scope_files on independent orders to unlock full max_parallel concurrency."
        )

    if config.mode == "dark" and not config.transactional_dark and total_orders > 1:
        recommendations.append(
            "Enable transactional_dark = true (or --transactional) for atomic multi-order dark-mode merges with rollback."
        )

    return {
        "orders_count": total_orders,
        "max_parallel": max_parallel,
        "waves_count": num_waves,
        "waves": waves,
        "critical_path": crit_path,
        "critical_path_length": len(crit_path),
        "speedup_over_serial": speedup,
        "parallelism_utilization": utilization,
        "scope_conflicts": scope_conflicts,
        "routes": route_rows,
        "cost_envelope": {
            "expected_tokens": expected_tokens,
            "expected_cost_usd": expected_cost,
            "worst_case_tokens": worst_tokens,
            "worst_case_cost_usd": worst_cost,
            "budget_max_tokens": config.budget.max_total_tokens,
            "budget_max_cost_usd": config.budget.max_cost_usd,
        },
        "budget_verdict": verdict,
        "warnings": warnings,
        "recommendations": recommendations,
    }


def format_simulation_report(sim: dict[str, Any]) -> str:
    """Render a compact human-readable pre-flight simulation summary."""
    env = sim["cost_envelope"]
    lines = [
        f"DAG Simulation: {sim['orders_count']} order(s), {sim['waves_count']} wave(s) "
        f"(max_parallel={sim['max_parallel']}, speedup={sim['speedup_over_serial']}x, "
        f"verdict={sim['budget_verdict']})",
        f"  critical_path ({sim['critical_path_length']}): {' -> '.join(sim['critical_path']) or '-'}",
        f"  expected:   {env['expected_tokens']:,} tokens | ${env['expected_cost_usd']:.4f} "
        f"(budget: {env['budget_max_tokens']:,} tokens / ${env['budget_max_cost_usd']:.2f})",
        f"  worst_case: {env['worst_case_tokens']:,} tokens | ${env['worst_case_cost_usd']:.4f}",
        "  waves:",
    ]
    for w in sim["waves"]:
        deferred = (
            f"  [deferred by scope conflict: {', '.join(w['deferred_by_scope_conflict'])}]"
            if w["deferred_by_scope_conflict"]
            else ""
        )
        lines.append(f"    wave {w['wave']}: {', '.join(w['orders'])}{deferred}")
    if sim["warnings"]:
        lines.append("  warnings:")
        for warn in sim["warnings"]:
            lines.append(f"    - {warn}")
    if sim["recommendations"]:
        lines.append("  recommendations:")
        for rec in sim["recommendations"]:
            lines.append(f"    - {rec}")
    return "\n".join(lines)
