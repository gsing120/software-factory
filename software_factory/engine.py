"""Autonomous software factory execution engine."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

from .bans import BanReport
from .config import FactoryConfig
from .context import (
    build_repo_map,
    pack_coder_prompt,
    pack_cold_review_prompt,
    pack_planner_prompt,
)
from .gates import build_receipt, check_order_bounds, run_all_gates, snapshot_files
from .ledger import (
    FactoryLedger,
    mark_blocked_dependents,
    select_runnable,
    validate_dag,
)
from .lifecycle import AttemptOutcome, OrderStatus, RunStatus
from .models import (
    AttemptRecord,
    FactoryState,
    ReviewFinding,
    ReviewVerdict,
    TokenUsage,
    WorkOrder,
)
from .policy import resolve_base, snapshot_from_worktree
from .proof import harvest_proof_bundle, write_proof_card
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
                    "proof_cmds": {"type": "array", "items": {"type": "string"}},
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
                    "rule_candidate": {"type": "string"},
                    "banned_pattern": {"type": "string"},
                    "fix_guidance": {"type": "string"},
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
        self._attention_path = self.ledger.factory_dir / "attention.json"
        self._held_for_human: set[str] = set()
        self._gate_cache_dir = self.ledger.factory_dir / "gate-cache"

    def _prepare_attention_for_attempt(self, order: WorkOrder, sealed_list: list[str]) -> tuple[object | None, int | None]:
        if not self.config.decay_context:
            return None, None
        from .decay import AttentionLedger

        with self._state_lock:
            attn = AttentionLedger.load(self._attention_path, create_if_missing=True)
            turn = attn.current_turn + 1
            attn.current_turn = turn
            attn.touch("AGENTS.md", turn=turn, pinned=True)
            for rel in sealed_list:
                if rel.strip():
                    attn.touch(rel.strip(), turn=turn, pinned=True)
            attn.touch(f"order:{order.id}", turn=turn)
            for sf in order.scope_files:
                if sf.strip():
                    attn.touch(sf.strip(), turn=turn)
            attn.save(self._attention_path)
            return attn, turn

    def _log(self, message: str) -> None:
        self.log_fn(message)

    def _stop_for_human(self, order: WorkOrder, reason: str, category: str, decision: str) -> None:
        """No retry and no escalation: fail the order and queue the question for a person."""
        from .learning import add_steering_item

        with self._state_lock:
            add_steering_item(self.repo_root, {
                "order_id": order.id,
                "category": category,
                "lesson": reason[:200],
                "decision_needed": decision,
            })
        order.set_status(OrderStatus.FAILED)
        order.error = reason
        self._log(f"[{order.id}] STOPPED for a person ({category}): {reason}")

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
        for order in orders:
            # Only a person may let an order weaken a contract or a test.
            if order.weakening_allowance:
                self.ledger.append_event("planner_allowance_ignored", order_id=order.id)
                order.weakening_allowance = ""

        base_branch = self.worktrees.ensure_branch_exists(self.config.base_branch)
        state = FactoryState(
            run_id=run_id or f"run-{uuid.uuid4().hex[:8]}",
            repo_root=str(self.repo_root),
            base_branch=base_branch,
            mode=self.config.mode,
            orders=orders,
            total_usage=result.usage,
            status=RunStatus.PLANNED,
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
                if order.status == OrderStatus.RUNNING:
                    order.set_status(OrderStatus.PENDING)
        state.set_status(RunStatus.RUNNING)
        state.error = ""
        self._held_for_human.clear()
        staging_branch = ""
        pre_run_head = ""
        merge_target = state.base_branch
        if state.mode == "dark" and self.config.transactional_dark:
            staging_branch, pre_run_head = self.worktrees.create_staging_branch(
                state.run_id, state.base_branch
            )
            merge_target = staging_branch
            self.ledger.append_event(
                "transactional_staging_created",
                run_id=state.run_id,
                staging_branch=staging_branch,
                base_branch=state.base_branch,
                base_head=pre_run_head,
            )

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
                        state.set_status(RunStatus.BUDGET_EXCEEDED)
                        state.error = budget_reason
                        self.ledger.save_state(state)
                        self.ledger.append_event("budget_exceeded", reason=budget_reason)
                        self._log(f"[budget] STOP: {budget_reason}")
                        break

                    slots = self.config.budget.max_parallel - len(in_flight)
                    active_ids = set(in_flight.values())
                    ready = [
                        o for o in select_runnable(state.orders, active_ids, slots)
                        if o.id not in self._held_for_human
                    ]
                    for order in ready:
                        order.set_status(OrderStatus.RUNNING)
                        fut = pool.submit(
                            self._execute_order, state, order, start_monotonic, merge_target
                        )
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
                            if order.status == OrderStatus.RUNNING:
                                order.set_status(OrderStatus.FAILED)
                            elif order.status == OrderStatus.PENDING:
                                self._held_for_human.add(oid)
                            order.error = str(exc)
                            self.ledger.save_state(state)
                            self.ledger.append_event("order_crashed", order_id=oid, error=str(exc))

        with self._state_lock:
            mark_blocked_dependents(state.orders)
            if not budget_reason:
                statuses = {o.status for o in state.orders}
                waiting = bool(self._held_for_human) or bool(
                    statuses & {OrderStatus.FAILED, OrderStatus.BLOCKED}
                )
                state.set_status(RunStatus.FAILED if waiting else RunStatus.COMPLETED)
            if staging_branch:
                if state.status == "completed":
                    ok_prom, prom_sha, prom_err = self.worktrees.promote_staging(
                        staging_branch, state.base_branch
                    )
                    if ok_prom:
                        self.ledger.append_event(
                            "transactional_promoted",
                            run_id=state.run_id,
                            staging_branch=staging_branch,
                            base_branch=state.base_branch,
                            merge_sha=prom_sha,
                        )
                    else:
                        state.set_status(RunStatus.FAILED)
                        state.error = f"transactional promotion failed: {prom_err}"
                        self.worktrees.delete_branch(staging_branch)
                        self.ledger.append_event(
                            "transactional_rollback",
                            run_id=state.run_id,
                            staging_branch=staging_branch,
                            base_branch=state.base_branch,
                            preserved_head=pre_run_head,
                            reason=prom_err,
                        )
                else:
                    self.worktrees.delete_branch(staging_branch)
                    self.ledger.append_event(
                        "transactional_rollback",
                        run_id=state.run_id,
                        staging_branch=staging_branch,
                        base_branch=state.base_branch,
                        preserved_head=pre_run_head,
                        reason=state.error or f"run ended with status={state.status}",
                    )
            state.recompute_usage()
            try:
                from .learning import promote_lessons
                promote_lessons(
                    self.repo_root,
                    min_hits=2,
                    rules_file=self.config.gates.rules_file,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                self.ledger.append_event("promotion_failed", error=str(exc))
            self.ledger.append_event(
                "run_finished",
                run_id=state.run_id,
                status=state.status,
                total_tokens=state.total_usage.total_tokens,
                cost_usd=state.total_usage.cost_usd,
            )
            try:
                from .attestation import write_run_manifest
                manifest_path, dsse_path = write_run_manifest(
                    self.ledger,
                    state,
                    config=self.config,
                )
                state.manifest_path = str(manifest_path)
                state.dsse_path = str(dsse_path) if dsse_path is not None else ""
            except (OSError, ValueError) as exc:
                self.ledger.append_event("manifest_failed", error=str(exc))
            self.ledger.save_state(state)
        return state

    def _read_standards(self) -> str:
        agents = self.repo_root / "AGENTS.md"
        if agents.is_file():
            return agents.read_text(encoding="utf-8", errors="ignore")
        return ""

    def _execute_order(
        self,
        state: FactoryState,
        order: WorkOrder,
        start_monotonic: float,
        target_branch: str | None = None,
    ) -> None:
        effective_target = target_branch or state.base_branch
        wt_path, branch = self.worktrees.create(order.id, effective_target)
        order.branch = branch
        # Held before the coder runs: what the order starts from, and the rules that judge it.
        start_sha = resolve_base(wt_path, "HEAD")
        rules_file = self.config.gates.rules_file
        policy = snapshot_from_worktree(
            wt_path, "start", extra=() if Path(rules_file).is_absolute() else (rules_file,),
        )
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
                    order.set_status(OrderStatus.PENDING)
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
                attn_ledger, attn_turn = self._prepare_attention_for_attempt(order, sealed_list)
                prompt, prompt_est = pack_coder_prompt(
                    repo_root=wt_path,
                    order=order,
                    lessons=lessons,
                    max_tokens=route.profile.max_prompt_tokens,
                    retry_context=retry_context,
                    attention_ledger=attn_ledger,
                    current_turn=attn_turn,
                    decay_threshold=self.config.decay_threshold,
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
                    record.set_outcome(AttemptOutcome.ERROR)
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
                        if verdict["category"] == "auth":
                            # Stays queued for `resume`, but not for this run: the
                            # scheduler would pick it straight up again.
                            order.set_status(OrderStatus.PENDING)
                            self._held_for_human.add(order.id)
                        else:
                            order.set_status(OrderStatus.FAILED)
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

                # Brakes 1 & 2: deterministic gates + ban guard + ecosystem diff review + Rattle guard + sealed holdout integrity
                worktree_diff = self.worktrees.diff(wt_path, state.base_branch)
                ban_reports: list[BanReport] = []
                cache_stats: dict[str, int] = {}
                gates_ok, gate_results = run_all_gates(
                    worktree_path=wt_path,
                    gate_config=self.config.gates,
                    order=order,
                    sealed_hashes=sealed_hashes,
                    env=coder_env,
                    diff_text=worktree_diff,
                    ban_report_out=ban_reports,
                    gate_cache_dir=self._gate_cache_dir,
                    cache_stats_out=cache_stats,
                    policy=policy,
                    start_sha=start_sha,
                )
                if cache_stats:
                    self.ledger.append_event(
                        "gate_cache_stats",
                        order_id=order.id,
                        attempt=attempt,
                        **cache_stats,
                    )
                record.gates = gate_results
                ban_report = ban_reports[-1] if ban_reports else None

                if not gates_ok:
                    failed_gate = next((g for g in gate_results if not g.passed), gate_results[-1])
                    is_tamper = failed_gate.name == "sealed_integrity"
                    record.set_outcome(AttemptOutcome.TAMPER if is_tamper else AttemptOutcome.GATE_FAILED)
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
                    if failed_gate.name == "ban_guard" and ban_report is not None:
                        for lid in ban_report.triggered_lesson_ids:
                            self.ledger.increment_blocks_prevented(lid)

                    from .learning import classify_failure, normalize_signature
                    sig = normalize_signature(f"{failed_gate.name}:{failed_gate.output_tail[:200]}")
                    verdict_cls = classify_failure(failed_gate.output_tail[:200], gate=failed_gate.name)
                    self.ledger.record_lesson(
                        signature=sig,
                        file_globs=order.scope_files,
                        lesson_text=f"Gate '{failed_gate.name}' failed: {failed_gate.output_tail[:180]}",
                        category=verdict_cls["category"],
                    )

                    if is_tamper or verdict_cls["needs_human"]:
                        self._stop_for_human(
                            order, record.reason, str(verdict_cls["category"]),
                            "quarantine work order and escalate to human steering" if is_tamper
                            else str(verdict_cls["heal_action"]),
                        )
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

                # Proof bundle harvesting BEFORE cold review and worktree removal
                diff_text = self.worktrees.diff(wt_path, state.base_branch)
                proof_stage_dir: Path | None = None
                if order.proof_cmds:
                    proof_stage_dir = wt_path / ".factory-proof-stage"
                    proof_stage_dir.mkdir(parents=True, exist_ok=True)
                    proof_env = dict(coder_env)
                    proof_env["SF_PROOF_DIR"] = str(proof_stage_dir)
                    for idx, pcmd in enumerate(order.proof_cmds, start=1):
                        if not pcmd.strip():
                            continue
                        try:
                            proc = subprocess.run(
                                pcmd,
                                shell=True,
                                cwd=str(wt_path),
                                capture_output=True,
                                text=True,
                                timeout=self.config.gates.gate_timeout_s,
                                env=proof_env,
                            )
                            out_text = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
                            if out_text and not any(proof_stage_dir.iterdir()):
                                (proof_stage_dir / f"proof-cmd-{idx}.txt").write_text(out_text + "\n", encoding="utf-8")
                        except (OSError, subprocess.SubprocessError) as exc:
                            self.ledger.append_event("proof_cmd_failed", order_id=order.id, cmd=pcmd, error=str(exc))

                harvested_proofs, proof_dir, proof_val_errors = harvest_proof_bundle(
                    repo_root=self.repo_root,
                    worktree_path=wt_path,
                    order=order,
                    gate_results=gate_results,
                    diff_text=diff_text,
                    ban_report=ban_report.to_dict() if ban_report is not None else None,
                    stage_dir=proof_stage_dir,
                    proof_root=self.ledger.factory_dir / "proofs",
                )
                if proof_stage_dir is not None and proof_stage_dir.exists():
                    shutil.rmtree(proof_stage_dir, ignore_errors=True)
                if proof_val_errors:
                    self.ledger.append_event(
                        "proof_validation_warnings",
                        order_id=order.id,
                        errors=proof_val_errors,
                    )

                # Brake 3: Cold independent reviewer (proof-first, isolated from coder trace)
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
                except (ImportError, OSError, ValueError):
                    _recalled = ""
                review_prompt, _ = pack_cold_review_prompt(
                    order=order,
                    diff_text=diff_text,
                    gate_results=gate_results,
                    standards_text=standards_text,
                    max_tokens=rev_route.profile.max_prompt_tokens,
                    recalled_standards=_recalled,
                    proofs=harvested_proofs,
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
                    # Gates, proof commands and the reviewer all ran inside the tree
                    # since it was judged, so judge the bounds again before commit.
                    late = [
                        g for g in check_order_bounds(wt_path, policy, start_sha, order.scope_files)
                        if not g.passed
                    ]
                    if late:
                        record.set_outcome(AttemptOutcome.GATE_FAILED)
                        record.reason = f"{late[0].name}: {late[0].output_tail[:240]}"
                        record.gates = [*record.gates, *late]
                        self._stop_for_human(
                            order, record.reason, "contract",
                            "the tree changed after its gates passed; review it before any merge",
                        )
                        with self._state_lock:
                            self.ledger.save_state(state)
                        return
                    record.set_outcome(AttemptOutcome.PASSED)
                    commit_sha = self.worktrees.commit_all(
                        wt_path,
                        f"factory({order.id}): {order.title}",
                    )
                    order.commit_sha = commit_sha or ""

                    if state.mode == "dark" and order.commit_sha:
                        merged, merge_sha, merge_err = self.worktrees.merge_into(
                            order.branch, effective_target
                        )
                        if not merged and self.config.rebase_on_conflict:
                            rb_ok, rb_sha, rb_err = self.worktrees.rebase_onto(
                                wt_path, effective_target
                            )
                            if rb_ok:
                                rb_diff = self.worktrees.diff(wt_path, effective_target)
                                rb_gates_ok, rb_gate_results = run_all_gates(
                                    worktree_path=wt_path,
                                    gate_config=self.config.gates,
                                    order=order,
                                    sealed_hashes=sealed_hashes,
                                    env=coder_env,
                                    diff_text=rb_diff,
                                    gate_cache_dir=self._gate_cache_dir,
                                    policy=policy,
                                )
                                if rb_gates_ok:
                                    gate_results = rb_gate_results
                                    record.gates = rb_gate_results
                                    order.commit_sha = rb_sha
                                    self.ledger.append_event(
                                        "order_rebased_and_regaged",
                                        order_id=order.id,
                                        target_branch=effective_target,
                                        rebased_sha=rb_sha,
                                    )
                                    merged, merge_sha, merge_err = self.worktrees.merge_into(
                                        order.branch, effective_target
                                    )
                                else:
                                    failed_rb = next(
                                        (g for g in rb_gate_results if not g.passed),
                                        rb_gate_results[-1],
                                    )
                                    merge_err = f"post-rebase gate '{failed_rb.name}' failed: {failed_rb.output_tail[:200]}"
                            else:
                                merge_err = f"{merge_err}; {rb_err}"
                        if not merged:
                            record.set_outcome(AttemptOutcome.ERROR)
                            record.reason = merge_err
                            order.set_status(OrderStatus.FAILED)
                            order.error = merge_err
                            with self._state_lock:
                                self.ledger.save_state(state)
                            return
                        order.merge_sha = merge_sha

                    try:
                        proof_dir_rel = proof_dir.relative_to(self.repo_root).as_posix()
                    except ValueError:
                        proof_dir_rel = str(proof_dir)
                    proof_card_rel = f"{proof_dir_rel}/PROOF.md"

                    receipt = build_receipt(
                        run_id=state.run_id,
                        order=order,
                        mode=state.mode,
                        gates=gate_results,
                        review=verdict,
                        usage=order.total_usage(),
                        sealed_files_verified=sorted(sealed_hashes.keys()),
                        proofs=harvested_proofs,
                        proof_card_path=proof_card_rel,
                        proof_dir=proof_dir_rel,
                    )
                    proof_card_file = write_proof_card(proof_dir, receipt)
                    receipt_path = self.ledger.write_receipt(order.id, receipt.to_dict())
                    order.receipt_path = str(receipt_path)
                    order.proof_card_path = str(proof_card_file)
                    order.set_status(OrderStatus.DONE)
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
                            proof_card=order.proof_card_path,
                            proofs=len(harvested_proofs),
                        )
                    self._log(
                        f"[{order.id}] DONE via {route.tier} (reviewed by {rev_route.profile.model_id}) "
                        f"receipt={receipt_path.name} proofs={len(harvested_proofs)}"
                    )
                    return

                if verdict.decision == "escalate":
                    record.set_outcome(AttemptOutcome.ESCALATED)
                    record.reason = verdict.summary or "reviewer requested Carbon escalation"
                    force_carbon = True
                    last_failure_reason = f"escalate: {record.reason}"
                else:
                    record.set_outcome(AttemptOutcome.REVIEW_REJECTED)
                    record.reason = verdict.summary or "cold reviewer requested changes"
                    last_failure_reason = record.reason

                rule_finding = next(
                    (f for f in verdict.findings if f.rule_candidate or f.banned_pattern),
                    None,
                )
                if rule_finding is not None:
                    sig_review = (
                        f"review:{rule_finding.rule_candidate}"
                        if rule_finding.rule_candidate
                        else f"review:{record.reason[:120]}"
                    )
                    self.ledger.record_lesson(
                        signature=sig_review,
                        file_globs=[rule_finding.file] if rule_finding.file else order.scope_files,
                        lesson_text=f"Cold review feedback: {rule_finding.message or record.reason[:180]}",
                        category="ban" if rule_finding.banned_pattern else "review",
                        banned_pattern=rule_finding.banned_pattern,
                        fix_guidance=rule_finding.fix_guidance or rule_finding.message,
                    )
                else:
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

            order.set_status(OrderStatus.FAILED)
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
