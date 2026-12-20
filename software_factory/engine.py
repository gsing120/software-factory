"""Autonomous software factory execution engine."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

from .config import FactoryConfig
from .context import (
    build_repo_map,
    pack_coder_prompt,
    pack_cold_review_prompt,
    pack_planner_prompt,
)
from .gates import build_receipt, run_all_gates, snapshot_files
from .ledger import (
    FactoryLedger,
    mark_blocked_dependents,
    select_runnable,
    validate_dag,
)
from .models import (
    AttemptRecord,
    FactoryState,
    ReviewFinding,
    ReviewVerdict,
    TokenUsage,
    WorkOrder,
)
from .router import choose_coder_route, choose_reviewer_route
from .runners import AgentRunner
from .worktree import WorktreeManager, sanitized_env

PLAN_SCHEMA = {
    "type": "object",
    "required": ["orders"],
    "properties": {
        "orders": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "title"],
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "scope_files": {"type": "array", "items": {"type": "string"}},
                    "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                    "acceptance_cmd": {"type": "string"},
                    "holdout_cmd": {"type": "string"},
                    "sealed_files": {"type": "array", "items": {"type": "string"}},
                    "complexity": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "priority": {"type": "integer"},
                },
            },
        }
    },
}

REVIEW_SCHEMA = {
    "type": "object",
    "required": ["decision", "summary"],
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "request_changes", "escalate"]},
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": {"type": "string"},
                    "message": {"type": "string"},
                },
            },
        },
    },
}


class BudgetExceededError(RuntimeError):
    """Raised internally when cumulative run budget limits are hit."""


class FactoryEngine:
    """Orchestrates Neon planning, parallel Helium/Carbon coding, gates, cold review & receipts."""

    def __init__(
        self,
        repo_root: Path,
        config: FactoryConfig,
        runner: AgentRunner,
        ledger: FactoryLedger | None = None,
        worktrees: WorktreeManager | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.config = config
        self.runner = runner
        self.ledger = ledger or FactoryLedger(self.repo_root / ".factory")
        self.worktrees = worktrees or WorktreeManager(self.repo_root, self.ledger.factory_dir / "worktrees")
        self.log_fn = log_fn or (lambda msg: None)
        self._state_lock = threading.Lock()

    def _log(self, message: str) -> None:
        self.log_fn(message)

    def _check_budget(self, state: FactoryState, start_monotonic: float) -> str | None:
        usage = state.recompute_usage()
        elapsed = time.monotonic() - start_monotonic
        if usage.total_tokens >= self.config.budget.max_total_tokens:
            return f"max_total_tokens exceeded ({usage.total_tokens} >= {self.config.budget.max_total_tokens})"
        if usage.cost_usd >= self.config.budget.max_cost_usd:
            return f"max_cost_usd exceeded (${usage.cost_usd:.4f} >= ${self.config.budget.max_cost_usd:.4f})"
        if elapsed >= self.config.budget.max_wall_seconds:
            return f"max_wall_seconds exceeded ({elapsed:.1f}s >= {self.config.budget.max_wall_seconds}s)"
        return None

    def plan_from_spec(self, spec_text: str, run_id: str | None = None) -> FactoryState:
        """Use the Neon orchestrator to decompose a specification into a validated DAG."""
        orchestrator = self.config.get_model("orchestrator")
        repo_map = build_repo_map(self.repo_root)
        prompt, _ = pack_planner_prompt(spec_text, repo_map, orchestrator.max_prompt_tokens)
        result = self.runner.run(
            prompt=prompt,
            workdir=self.repo_root,
            profile=orchestrator,
            json_schema=PLAN_SCHEMA,
            timeout_s=self.config.agent_timeout_s,
            env=sanitized_env(),
            metadata={"role": "planner"},
        )
        if not result.ok or not result.parsed_json or "orders" not in result.parsed_json:
            raise RuntimeError(
                f"Neon orchestrator failed to emit valid work orders: {result.raw_stderr or result.output_text[:300]}"
            )

        orders = [WorkOrder.from_dict(item) for item in result.parsed_json["orders"]]
        validate_dag(orders)

        base_branch = self.worktrees.ensure_branch_exists(self.config.base_branch)
        state = FactoryState(
            run_id=run_id or f"run-{uuid.uuid4().hex[:8]}",
            repo_root=str(self.repo_root),
            base_branch=base_branch,
            mode=self.config.mode,
            orders=orders,
            total_usage=result.usage,
            status="planned",
        )
        self.ledger.save_state(state)
        self.ledger.append_event(
            "planned",
            run_id=state.run_id,
            orders=len(orders),
            model_id=orchestrator.model_id,
            tokens=result.usage.total_tokens,
        )
        return state

    def run(self, state: FactoryState | None = None, resume: bool = False) -> FactoryState:
        """Execute the DAG work orders until complete, failed, or budget exceeded."""
        if state is None:
            loaded = self.ledger.load_state()
            if loaded is None:
                raise RuntimeError("No factory state found. Run `sf plan` first.")
            state = loaded

        validate_dag(state.orders)
        state.mode = self.config.mode
        state.base_branch = self.worktrees.ensure_branch_exists(state.base_branch or self.config.base_branch)

        if resume:
            for order in state.orders:
                if order.status == "running":
                    order.status = "pending"
        state.status = "running"
        state.error = ""
        self.ledger.save_state(state)
        self.ledger.append_event("run_started", run_id=state.run_id, mode=state.mode, resume=resume)

        start_monotonic = time.monotonic()
        in_flight: dict[Future[None], str] = {}
        budget_reason: str | None = None

        with ThreadPoolExecutor(max_workers=self.config.budget.max_parallel) as pool:
            while True:
                with self._state_lock:
                    blocked = mark_blocked_dependents(state.orders)
                    for bid in blocked:
                        self.ledger.append_event("order_blocked", order_id=bid)
                    if blocked:
                        self.ledger.save_state(state)

                    budget_reason = self._check_budget(state, start_monotonic)
                    if budget_reason:
                        state.status = "budget_exceeded"
                        state.error = budget_reason
                        self.ledger.save_state(state)
                        self.ledger.append_event("budget_exceeded", reason=budget_reason)
                        self._log(f"[budget] STOP: {budget_reason}")
                        break

                    slots = self.config.budget.max_parallel - len(in_flight)
                    active_ids = set(in_flight.values())
                    ready = select_runnable(state.orders, active_ids, slots)
                    for order in ready:
                        order.status = "running"
                        fut = pool.submit(self._execute_order, state, order, start_monotonic)
                        in_flight[fut] = order.id
                        self.ledger.append_event("order_started", order_id=order.id, title=order.title)
                    if ready:
                        self.ledger.save_state(state)

                if not in_flight:
                    break

                done, _ = wait(set(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    oid = in_flight.pop(fut)
                    exc = fut.exception()
                    if exc is not None:
                        with self._state_lock:
                            order = state.order_map()[oid]
                            order.status = "failed"
                            order.error = str(exc)
                            self.ledger.save_state(state)
                            self.ledger.append_event("order_crashed", order_id=oid, error=str(exc))

        with self._state_lock:
            mark_blocked_dependents(state.orders)
            if not budget_reason:
                statuses = {o.status for o in state.orders}
                if all(s == "done" for s in statuses):
                    state.status = "completed"
                elif statuses & {"failed", "blocked"}:
                    state.status = "failed"
                else:
                    state.status = "completed"
            state.recompute_usage()
            try:
                from .learning import promote_lessons
                promote_lessons(self.repo_root, min_hits=2)
            except Exception:
                pass
            self.ledger.save_state(state)
            self.ledger.append_event(
                "run_finished",
                run_id=state.run_id,
                status=state.status,
                total_tokens=state.total_usage.total_tokens,
                cost_usd=state.total_usage.cost_usd,
            )
        return state

    def _read_standards(self) -> str:
        agents = self.repo_root / "AGENTS.md"
        if agents.is_file():
            return agents.read_text(encoding="utf-8", errors="ignore")
        return ""

    def _execute_order(self, state: FactoryState, order: WorkOrder, start_monotonic: float) -> None:
        wt_path, branch = self.worktrees.create(order.id, state.base_branch)
        order.branch = branch
        sealed_list = list(dict.fromkeys([*self.config.sealed_files, *order.sealed_files]))
        sealed_hashes = snapshot_files(wt_path, sealed_list) if sealed_list else {}

        retry_context: dict[str, str] | None = None
        last_failure_reason = ""
        last_signature = ""
        force_carbon = False
        succeeded = False
        coder_env = sanitized_env()
        standards_text = self._read_standards()

        try:
            for attempt in range(1, self.config.budget.max_attempts_per_order + 1):
                with self._state_lock:
                    budget_reason = self._check_budget(state, start_monotonic)
                if budget_reason:
                    order.status = "pending"
                    order.error = budget_reason
                    return

                route = choose_coder_route(
                    order=order,
                    attempt=attempt,
                    config=self.config,
                    last_failure_reason=last_failure_reason,
                    force_carbon=force_carbon,
                )
                order.assigned_tier = route.tier
                self._log(
                    f"[{order.id}] attempt {attempt}/{self.config.budget.max_attempts_per_order} "
                    f"-> {route.tier} ({route.profile.model_id}): {route.reason}"
                )

                lessons = self.ledger.load_lessons()
                prompt, prompt_est = pack_coder_prompt(
                    repo_root=wt_path,
                    order=order,
                    lessons=lessons,
                    max_tokens=route.profile.max_prompt_tokens,
                    retry_context=retry_context,
                )

                t0 = time.monotonic()
                run_res = self.runner.run(
                    prompt=prompt,
                    workdir=wt_path,
                    profile=route.profile,
                    timeout_s=self.config.agent_timeout_s,
                    env=coder_env,
                    metadata={
                        "role": "coder",
                        "order_id": order.id,
                        "attempt": attempt,
                        "tier": route.tier,
                        "work_order": order.title,
                    },
                )
                duration = time.monotonic() - t0
                record = AttemptRecord(
                    attempt=attempt,
                    tier=route.tier,
                    model_id=route.profile.model_id,
                    prompt_tokens_est=prompt_est,
                    usage=run_res.usage,
                    duration_s=duration,
                )

                if not run_res.ok:
                    record.outcome = "error"
                    record.reason = (run_res.raw_stderr or run_res.output_text or "coder exited non-zero")[:300]
                    with self._state_lock:
                        order.attempts.append(record)
                        self.ledger.save_state(state)
                    # Self-healing inside the engine: classify before retrying.
                    # Auth/tamper/contract never burn retries or expensive tiers.
                    from .learning import add_steering_item, classify_failure
                    verdict = classify_failure(record.reason)
                    self.ledger.record_lesson(
                        signature=f"coder {verdict['category']}: {record.reason[:120]}",
                        file_globs=order.scope_files,
                        lesson_text=f"Coder {verdict['category']} failure: {record.reason[:160]}",
                    )
                    if verdict["needs_human"]:
                        add_steering_item(self.repo_root, {
                            "order_id": order.id,
                            "category": verdict["category"],
                            "lesson": record.reason[:200],
                            "decision_needed": verdict["heal_action"],
                        })
                        order.status = "pending" if verdict["category"] == "auth" else "failed"
                        order.error = f"{verdict['category']}: {record.reason}"
                        self._log(f"[{order.id}] STEERING ({verdict['category']}): {verdict['heal_action']}")
                        return
                    last_failure_reason = f"heal:{verdict['category']} {record.reason}"
                    retry_context = {
                        "diff_stat": self.worktrees.diff_stat(wt_path, state.base_branch),
                        "diff": self.worktrees.diff(wt_path, state.base_branch),
                        "gate_failure": record.reason,
                    }
                    continue

                # Brakes 1 & 2: deterministic gates + Rattle guard + sealed holdout integrity
                worktree_diff = self.worktrees.diff(wt_path, state.base_branch)
                gates_ok, gate_results = run_all_gates(
                    worktree_path=wt_path,
                    gate_config=self.config.gates,
                    order=order,
                    sealed_hashes=sealed_hashes,
                    env=coder_env,
                    diff_text=worktree_diff,
                )
                record.gates = gate_results

                if not gates_ok:
                    failed_gate = next((g for g in gate_results if not g.passed), gate_results[-1])
                    is_tamper = failed_gate.name == "sealed_integrity"
                    record.outcome = "tamper" if is_tamper else "gate_failed"
                    record.reason = f"{failed_gate.name}: {failed_gate.output_tail[:240]}"
                    with self._state_lock:
                        order.attempts.append(record)
                        self.ledger.save_state(state)
                        self.ledger.append_event(
                            "gate_failed",
                            order_id=order.id,
                            attempt=attempt,
                            gate=failed_gate.name,
                            tamper=is_tamper,
                        )

                    from .learning import normalize_signature
                    sig = normalize_signature(f"{failed_gate.name}:{failed_gate.output_tail[:200]}")
                    self.ledger.record_lesson(
                        signature=sig,
                        file_globs=order.scope_files,
                        lesson_text=f"Gate '{failed_gate.name}' failed: {failed_gate.output_tail[:180]}",
                    )

                    if is_tamper:
                        from .learning import add_steering_item
                        add_steering_item(self.repo_root, {
                            "order_id": order.id,
                            "category": "tamper",
                            "lesson": record.reason[:200],
                            "decision_needed": "quarantine work order and escalate to human steering",
                        })
                        order.status = "failed"
                        order.error = record.reason
                        self._log(f"[{order.id}] REJECTED: {record.reason}")
                        return

                    if sig == last_signature:
                        last_failure_reason = f"identical failure: {sig}"
                    else:
                        last_failure_reason = record.reason
                    last_signature = sig

                    retry_context = {
                        "diff_stat": self.worktrees.diff_stat(wt_path, state.base_branch),
                        "diff": self.worktrees.diff(wt_path, state.base_branch),
                        "gate_failure": failed_gate.output_tail,
                    }
                    continue

                # Brake 3: Cold independent reviewer (isolated from coder trace)
                diff_text = self.worktrees.diff(wt_path, state.base_branch)
                with self._state_lock:
                    order.attempts.append(record)
                    rev_route = choose_reviewer_route(order, self.config)
                try:
                    from .recall import recall_context as _recall_context
                    _recalled, _ = _recall_context(
                        self.repo_root,
                        f"{order.title} {order.description} contract ensures standards",
                        top_k=3, max_chars=1800,
                    )
                except Exception:
                    _recalled = ""
                review_prompt, _ = pack_cold_review_prompt(
                    order=order,
                    diff_text=diff_text,
                    gate_results=gate_results,
                    standards_text=standards_text,
                    max_tokens=rev_route.profile.max_prompt_tokens,
                    recalled_standards=_recalled,
                )
                rev_res = self.runner.run(
                    prompt=review_prompt,
                    workdir=wt_path,
                    profile=rev_route.profile,
                    json_schema=REVIEW_SCHEMA,
                    timeout_s=self.config.agent_timeout_s,
                    env=coder_env,
                    metadata={
                        "role": "reviewer",
                        "order_id": order.id,
                        "attempt": attempt,
                        "tier": rev_route.tier,
                    },
                )
                verdict = _parse_review_verdict(rev_res.parsed_json, rev_res.output_text, rev_route.profile.model_id, rev_res.usage)
                record.review = verdict

                if verdict.decision == "approve":
                    record.outcome = "passed"
                    commit_sha = self.worktrees.commit_all(
                        wt_path,
                        f"factory({order.id}): {order.title}",
                    )
                    order.commit_sha = commit_sha or ""

                    if state.mode == "dark" and order.commit_sha:
                        merged, merge_sha, merge_err = self.worktrees.merge_into(
                            order.branch, state.base_branch
                        )
                        if not merged:
                            record.outcome = "error"
                            record.reason = merge_err
                            order.status = "failed"
                            order.error = merge_err
                            with self._state_lock:
                                self.ledger.save_state(state)
                            return
                        order.merge_sha = merge_sha

                    receipt = build_receipt(
                        run_id=state.run_id,
                        order=order,
                        mode=state.mode,
                        gates=gate_results,
                        review=verdict,
                        usage=order.total_usage(),
                        sealed_files_verified=sorted(sealed_hashes.keys()),
                    )
                    receipt_path = self.ledger.write_receipt(order.id, receipt.to_dict())
                    order.receipt_path = str(receipt_path)
                    order.status = "done"
                    order.error = ""
                    succeeded = True
                    with self._state_lock:
                        self.ledger.save_state(state)
                        self.ledger.append_event(
                            "order_done",
                            order_id=order.id,
                            branch=order.branch,
                            commit_sha=order.commit_sha,
                            merge_sha=order.merge_sha,
                            receipt=order.receipt_path,
                        )
                    self._log(
                        f"[{order.id}] DONE via {route.tier} (reviewed by {rev_route.profile.model_id}) "
                        f"receipt={receipt_path.name}"
                    )
                    return

                if verdict.decision == "escalate":
                    record.outcome = "escalated"
                    record.reason = verdict.summary or "reviewer requested Carbon escalation"
                    force_carbon = True
                    last_failure_reason = f"escalate: {record.reason}"
                else:
                    record.outcome = "review_rejected"
                    record.reason = verdict.summary or "cold reviewer requested changes"
                    last_failure_reason = record.reason

                self.ledger.record_lesson(
                    signature=f"review:{record.reason[:120]}",
                    file_globs=order.scope_files,
                    lesson_text=f"Cold review feedback: {record.reason[:180]}",
                )
                findings_text = "\n".join(
                    f"- [{f.severity}] {f.file}:{f.line} {f.message}" for f in verdict.findings
                )
                retry_context = {
                    "diff_stat": self.worktrees.diff_stat(wt_path, state.base_branch),
                    "diff": diff_text,
                    "review_feedback": f"{verdict.summary}\n{findings_text}".strip(),
                }
                with self._state_lock:
                    self.ledger.save_state(state)

            order.status = "failed"
            order.error = last_failure_reason or "exhausted max_attempts_per_order"
            with self._state_lock:
                self.ledger.save_state(state)
                self.ledger.append_event("order_failed", order_id=order.id, error=order.error)
        finally:
            if succeeded or not self.config.keep_failed_worktrees:
                self.worktrees.remove(order.id, delete_branch=(state.mode == "dark" and succeeded))


def _parse_review_verdict(
    parsed: dict | None,
    raw_text: str,
    model_id: str,
    usage: TokenUsage,
) -> ReviewVerdict:
    if not parsed:
        return ReviewVerdict(
            decision="request_changes",
            summary=f"Reviewer did not return valid JSON: {raw_text[:200]}",
            model_id=model_id,
            tokens=usage,
        )
    decision = str(parsed.get("decision", "request_changes")).strip().lower()
    if decision not in {"approve", "request_changes", "escalate"}:
        decision = "request_changes"
    findings = [
        ReviewFinding.from_dict(item)
        for item in parsed.get("findings", [])
        if isinstance(item, dict)
    ]
    return ReviewVerdict(
        decision=decision,
        summary=str(parsed.get("summary", "")),
        findings=findings,
        model_id=model_id,
        tokens=usage,
    )
