"""Rattle Trace: ClickStack-style observability for factory runs, in Rattle.

ClickStack unifies logs, metrics, traces, and session replays so you can
find why production broke. A software factory needs the same for agent
runs: why did this work order fail, what did it cost, which loop broke?

Rattle Trace correlates the factory's own signals in one queryable report:
- logs: .factory/events.jsonl
- metrics: state usage, tokens, cost, attempt outcomes
- traces: per-order attempt spans with tier, duration, gates
- errors: failure lessons with hit counts and heal classification
- replay: steering queue decisions waiting on a human

Independent implementation under a Rattle contract. No ClickHouse, no
collector, no network: the factory's files are the database.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def trace_report(repo: Path, *, query: str = "") -> dict[str, Any]:
    repo = Path(repo).resolve()
    factory = repo / ".factory"
    events = _read_jsonl(factory / "events.jsonl")
    lessons = _read_jsonl(factory / "memory.jsonl")
    state: dict[str, Any] = {}
    state_path = factory / "state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    steering: list[Any] = []
    steering_path = factory / "steering-queue.json"
    if steering_path.is_file():
        try:
            steering = json.loads(steering_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            steering = []

    orders = state.get("orders", []) if isinstance(state, dict) else []
    traces = []
    for order in orders:
        spans = [{
            "attempt": a.get("attempt"), "tier": a.get("tier"),
            "model_id": a.get("model_id"), "outcome": a.get("outcome"),
            "duration_s": a.get("duration_s"),
            "gates": [{"name": g.get("name"), "passed": g.get("passed")}
                      for g in a.get("gates", [])],
        } for a in order.get("attempts", [])]
        traces.append({"order_id": order.get("id"), "title": order.get("title"),
                       "status": order.get("status"), "spans": spans})

    from .learning import classify_failure
    errors = []
    for lesson in lessons:
        text = str(lesson.get("lesson") or lesson.get("signature") or "")
        verdict = classify_failure(text)
        errors.append({"lesson": text[:160],
                       "hit_count": lesson.get("hit_count", 1),
                       "category": verdict["category"],
                       "needs_human": verdict["needs_human"]})
    errors.sort(key=lambda e: -int(e["hit_count"] or 1))

    usage = state.get("total_usage", {}) if isinstance(state, dict) else {}
    report: dict[str, Any] = {
        "repo": str(repo),
        "logs": {"events": len(events),
                 "recent": events[-10:]},
        "metrics": {
            "status": state.get("status") if isinstance(state, dict) else None,
            "orders": len(orders),
            "orders_done": sum(1 for o in orders if o.get("status") == "done"),
            "orders_failed": sum(1 for o in orders if o.get("status") == "failed"),
            "total_tokens": usage.get("total_tokens"),
            "cost_usd": usage.get("cost_usd"),
        },
        "traces": traces,
        "errors": errors[:10],
        "replay": {"steering_waiting": len(steering), "steering": steering[:10]},
        "verdict": "win" if (events or orders or lessons) else "empty",
    }
    if query:
        needle = query.lower()
        report["query"] = query
        report["matches"] = {
            "events": [e for e in events if needle in json.dumps(e).lower()][:10],
            "errors": [e for e in errors if needle in e["lesson"].lower()][:10],
            "traces": [t for t in traces
                       if needle in json.dumps(t).lower()][:10],
        }
    return report


def demo_trace() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        factory = repo / ".factory"
        factory.mkdir()
        (factory / "events.jsonl").write_text("\n".join(json.dumps(e) for e in [
            {"type": "run_started", "run_id": "demo"},
            {"type": "order_started", "order_id": "WO-01"},
            {"type": "gate_failed", "order_id": "WO-01", "gate": "test"},
            {"type": "run_finished", "status": "completed"},
        ]), encoding="utf-8")
        (factory / "state.json").write_text(json.dumps({
            "status": "completed",
            "total_usage": {"total_tokens": 3469, "cost_usd": 0.0059},
            "orders": [{"id": "WO-01", "title": "Demo order", "status": "done",
                        "attempts": [
                            {"attempt": 1, "tier": "coder", "outcome": "gate_failed",
                             "duration_s": 1.2, "gates": [{"name": "test", "passed": False}]},
                            {"attempt": 2, "tier": "hard", "outcome": "passed",
                             "duration_s": 2.0, "gates": [{"name": "test", "passed": True}]},
                        ]}],
        }), encoding="utf-8")
        (factory / "memory.jsonl").write_text(json.dumps({
            "lesson": "Gate test failed: assertion in transfer",
            "hit_count": 2}), encoding="utf-8")
        (factory / "steering-queue.json").write_text(json.dumps([
            {"order_id": "WO-02", "category": "auth",
             "decision_needed": "re-authenticate"}]), encoding="utf-8")
        return trace_report(repo, query="gate")


def rattle_trace_contract_text() -> str:
    return """# Contract: rattle-trace observability

## Requires
- effects: none
- Signals are the factory's own files: events, state, lessons, steering queue.

## Ensures
- Logs, metrics, traces, errors, and steering replay correlate by order id in one report.
- Every error carries a heal category and whether a human must decide.
- An empty factory reports verdict empty, never fabricated signals.
- Queries search all signal kinds and return only real matches.

## Failure modes
- Corrupt JSON lines are skipped, never crash the report.

## Assumptions
- @assumed(review-by: 2027-01-20) .rt verdict core not yet compiled by the research-preview Rattle toolchain.
"""


def rattle_trace_source_text() -> str:
    return """// Rattle Trace verdict core. Contract: contracts/rattle-trace.md
#[total]
fn is_trace_win(events: i64, orders: i64, errors: i64) -> bool
    ensures result == (events > 0 || orders > 0 || errors > 0)
{
    events > 0 || orders > 0 || errors > 0
}
"""


def scaffold_trace(repo: Path) -> list[Path]:
    repo = Path(repo).resolve()
    written: list[Path] = []
    contract = repo / "contracts" / "rattle-trace.md"
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(rattle_trace_contract_text(), encoding="utf-8")
    written.append(contract)
    source = repo / "rattle-trace" / "src" / "lib.rt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(rattle_trace_source_text(), encoding="utf-8")
    written.append(source)
    readme = repo / "rattle-trace" / "README.md"
    readme.write_text(
        "# rattle-trace\n\nClickStack-style observability for factory runs, "
        "under a Rattle contract. See contracts/rattle-trace.md.\n",
        encoding="utf-8")
    written.append(readme)
    return written
