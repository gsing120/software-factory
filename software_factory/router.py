"""Deterministic complexity scoring and 3-tier Neon / Helium / Carbon routing."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import FactoryConfig, ModelProfile
from .models import TokenUsage, WorkOrder

HARD_KEYWORDS = frozenset(
    {
        "security",
        "crypto",
        "cryptography",
        "auth",
        "authentication",
        "authorization",
        "oauth",
        "concurrency",
        "concurrent",
        "lock",
        "mutex",
        "deadlock",
        "race",
        "migration",
        "architecture",
        "refactor",
        "parser",
        "compiler",
        "distributed",
        "transaction",
        "consensus",
        "kernel",
        "sandbox",
        "exploit",
        "injection",
        "hard",
    }
)

SECURITY_TAGS = frozenset({"security", "crypto", "auth", "hard", "architecture"})
HARD_COMPLEXITY_THRESHOLD = 0.70


@dataclass(frozen=True)
class RouteDecision:
    tier: str
    profile: ModelProfile
    reason: str
    escalated: bool = False


def score_complexity(order: WorkOrder) -> tuple[float, list[str]]:
    """Compute a deterministic complexity score in ``[0.0, 1.0]`` with reasons."""
    reasons: list[str] = []
    score = max(0.0, min(1.0, float(order.complexity)))
    if order.complexity >= HARD_COMPLEXITY_THRESHOLD:
        reasons.append(f"explicit complexity={order.complexity:.2f}")

    lower_tags = {t.lower().strip() for t in order.tags}
    hard_tags = sorted(lower_tags & HARD_KEYWORDS)
    if hard_tags:
        bump = min(0.45, 0.25 + 0.08 * (len(hard_tags) - 1))
        score = max(score, min(1.0, 0.45 + bump))
        reasons.append(f"hard tags: {', '.join(hard_tags)}")

    text = f"{order.title} {order.description}".lower()
    words = set(re.findall(r"[a-z][a-z0-9_-]+", text))
    matched_kw = sorted((words & HARD_KEYWORDS) - lower_tags)
    if matched_kw:
        score = min(1.0, score + min(0.30, 0.12 * len(matched_kw)))
        reasons.append(f"keywords: {', '.join(matched_kw[:4])}")

    n_files = len(order.scope_files)
    if n_files >= 5:
        score = min(1.0, score + 0.22)
        reasons.append(f"wide scope ({n_files} files)")
    elif n_files >= 3:
        score = min(1.0, score + 0.08)
        reasons.append(f"multi-file scope ({n_files} files)")

    if len(order.description) > 600:
        score = min(1.0, score + 0.08)
        reasons.append("long specification")

    if not reasons:
        reasons.append(f"routine work order (score={score:.2f})")
    return round(min(1.0, score), 3), reasons


def choose_coder_route(
    order: WorkOrder,
    attempt: int,
    config: FactoryConfig,
    last_failure_reason: str = "",
    force_carbon: bool = False,
) -> RouteDecision:
    """Select Helium / Helium High / Carbon for a coder attempt."""
    score, reasons = score_complexity(order)
    reason_text = "; ".join(reasons)

    if force_carbon:
        return RouteDecision(
            tier="hard",
            profile=config.get_model("hard"),
            reason="escalated to Carbon by reviewer or repeated failure",
            escalated=True,
        )

    lower_tags = {t.lower().strip() for t in order.tags}
    if "hard" in lower_tags or score >= HARD_COMPLEXITY_THRESHOLD:
        return RouteDecision(
            tier="hard",
            profile=config.get_model("hard"),
            reason=f"hard complexity ({score:.2f} >= {HARD_COMPLEXITY_THRESHOLD:.2f}): {reason_text}",
            escalated=attempt > 1,
        )

    # Check if retry should skip Helium High and jump directly to Carbon
    lower_fail = last_failure_reason.lower()
    if attempt >= 2 and any(
        marker in lower_fail
        for marker in ("escalate", "architecture", "security", "tamper", "identical failure")
    ):
        return RouteDecision(
            tier="hard",
            profile=config.get_model("hard"),
            reason=f"direct escalation to Carbon on attempt {attempt}: {last_failure_reason[:80]}",
            escalated=True,
        )

    if attempt <= 1:
        if config.budget.max_helium_attempts == 0:
            return RouteDecision(
                tier="hard",
                profile=config.get_model("hard"),
                reason="max_helium_attempts=0; routing directly to Carbon",
                escalated=False,
            )
        return RouteDecision(
            tier="coder",
            profile=config.get_model("coder"),
            reason=f"routine complexity ({score:.2f}): {reason_text}",
            escalated=False,
        )

    if attempt <= config.budget.max_helium_attempts:
        return RouteDecision(
            tier="coder_retry",
            profile=config.get_model("coder_retry"),
            reason=f"retry attempt {attempt} bumped to Helium High",
            escalated=True,
        )

    return RouteDecision(
        tier="hard",
        profile=config.get_model("hard"),
        reason=f"Helium budget exhausted ({config.budget.max_helium_attempts}); escalating to Carbon",
        escalated=True,
    )


def choose_reviewer_route(order: WorkOrder, config: FactoryConfig) -> RouteDecision:
    """Use Carbon for cold review of hard/security/escalated orders; otherwise Neon."""
    lower_tags = {t.lower().strip() for t in order.tags}
    used_carbon = any(rec.tier == "hard" for rec in order.attempts)
    score, _ = score_complexity(order)

    if used_carbon or (lower_tags & SECURITY_TAGS) or score >= HARD_COMPLEXITY_THRESHOLD:
        return RouteDecision(
            tier="hard",
            profile=config.get_model("hard"),
            reason="cold review escalated to Carbon (hard/security/escalated order)",
            escalated=True,
        )

    return RouteDecision(
        tier="reviewer",
        profile=config.get_model("reviewer"),
        reason="routine cold review on Neon",
        escalated=False,
    )


def estimate_cost_usd(usage: TokenUsage, profile: ModelProfile) -> float:
    """Compute estimated USD cost from token counts and profile pricing."""
    cost = (
        (usage.input_tokens / 1_000_000.0) * profile.input_cost_per_1m
        + (usage.output_tokens / 1_000_000.0) * profile.output_cost_per_1m
        + (usage.cache_read_tokens / 1_000_000.0) * profile.cache_read_cost_per_1m
    )
    return round(cost, 6)
