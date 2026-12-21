"""Factory-orchestrated human cycles.

The software factory is the builder/orchestrator: each geometry
cycle runs as a Rattle Loops maker/checker loop with sealed
criteria, budgets and failure packets; heal lessons are recorded
and promoted; trace events/state are written; bench, neural
calibration claim check and teardown completeness gate run as
proof gates. Nothing here claims human-like quality: Gurvir's
eyes are the final gate.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from .human_cycles import CYCLES, OUT, REFERENCE, render_cycle, side_by_side
from .learning import heal_report, promote_lessons
from .loops import (AgentConfig, CompletionCriteriaContract, Criterion,
                    LoopBudget, LoopSpec, MakerAttempt, run_loop,
                    verify_loop_receipt)
from .neural_calibration import calibrate_registry
from .teardown import audit_teardown_completeness
from .trace import trace_report

RUN_DIR = OUT / "factory-runs"


def _receipt_of(attempt):
    try:
        return json.loads(attempt.artifacts.get("receipt.json", "{}"))
    except json.JSONDecodeError:
        return {}


def _criteria(cycle):
    def check(fn, ok_text, fail_text):
        def verifier(attempt):
            r = _receipt_of(attempt)
            ok = bool(fn(r))
            return ok, ok_text if ok else fail_text, "" if ok else fail_text
        return verifier
    return [
        Criterion("render_sha", "render exists, sha recorded",
                  verifier=check(lambda r: len(r.get("render", {})
                                               .get("sha256", "")) == 64,
                                 "sha present", "render sha missing"),
                  remediation="render cycle and record sha256"),
        Criterion("timing_gate", "preview wall <= 3.5s",
                  verifier=check(lambda r: r.get("render", {})
                                 .get("wall_seconds", 99) <= 3.5,
                                 "timing ok", "preview too slow"),
                  remediation="warm cache, smaller preview, cut SSSS"),
        Criterion("licence_cc0", "CC0 licence receipt",
                  verifier=check(lambda r: "CC0" in json.dumps(
                      r.get("licence", {})),
                      "CC0", "licence missing"),
                  remediation="CC0 assets only, hash receipt"),
        Criterion("blind_manifest", "blind manifest sealed",
                  verifier=check(lambda r: bool(r.get("blind_manifest")),
                                 "blind sealed", "blind missing"),
                  remediation="seal blind manifest vs reference"),
        Criterion("hqi_recorded", "HQI/dimensions recorded, no claim",
                  verifier=check(lambda r: r.get("hqi") is not None
                                 and "none" in str(r.get("claim", "")),
                                 "hqi recorded", "hqi/claim missing"),
                  remediation="record HQI, claim none"),
        Criterion("landmarks", "ear span 150-195mm",
                  verifier=check(lambda r: 150 <= r.get("landmarks", {})
                                 .get("ear_span_mm", 0) <= 195,
                                 "landmarks ok", "landmark out of range"),
                  remediation="fix proportions to reference"),
        Criterion("side_by_side", "side-by-side vs reference exists",
                  verifier=check(lambda r: bool(r.get("side_by_side")),
                                 "sbs present", "sbs missing"),
                  remediation="render side-by-side vs reference"),
    ]


def run_factory_cycles(start=73, end=92, out_dir=OUT, run_dir=RUN_DIR,
                       *, bench=True, teardown=True):
    out_dir, run_dir = Path(out_dir), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ".factory").mkdir(exist_ok=True)
    events, orders, results = [], [], []
    prev = out_dir / f"geometry-v{start - 1}.png"
    if not prev.exists():
        prev = REFERENCE
    for cycle in range(start, end + 1):
        cand = out_dir / f"geometry-v{cycle}.png"
        sbs = out_dir / f"geometry-v{cycle}-side-by-side.png"

        def maker(spec, iteration, failure_packet, cycle=cycle,
                  cand=cand, sbs=sbs, prev=prev):
            width, height = (360, 450) if iteration == 1 else (240, 300)
            receipt = render_cycle(cycle, cand, lod="preview",
                                   width=width, height=height)
            side_by_side(prev, cand, sbs)
            receipt["side_by_side"] = str(sbs)
            receipt["factory"] = {
                "loop_id": spec.loop_id, "iteration": iteration,
                "failure_packet_seen": failure_packet is not None}
            (out_dir / f"geometry-v{cycle}-receipt.json").write_text(
                json.dumps(receipt, indent=1, default=str))
            return MakerAttempt(
                iteration=iteration,
                summary=f"geometry v{cycle}: {CYCLES[cycle]}",
                artifacts={"receipt.json": json.dumps(
                    receipt, default=str)},
                claims_done=False, tokens_used=0)

        spec = LoopSpec(
            loop_id=f"HUMAN-V{cycle}",
            goal=f"geometry v{cycle} {CYCLES[cycle]} vs reference",
            maker=AgentConfig("factory-maker", "maker", "helium"),
            checker=AgentConfig("factory-checker", "checker", "neon"),
            completion_criteria=CompletionCriteriaContract(
                contract_id=f"human-v{cycle}-criteria",
                summary="render/timing/licence/blind/HQI/landmark/sbs",
                criteria=_criteria(cycle)),
            budget=LoopBudget(max_iterations=2, max_tokens=20000,
                              max_seconds=120.0),
            tags=["human", "photoreal", f"v{cycle}"])
        t0 = time.perf_counter()
        result = run_loop(spec, maker, repo=run_dir)
        elapsed = round(time.perf_counter() - t0, 3)
        ok, errs = verify_loop_receipt(result["receipt"])
        record = {
            "cycle": cycle, "fix": CYCLES[cycle],
            "loop_id": spec.loop_id, "done": result["done"],
            "status": result["status"],
            "iterations_used": result["iterations_used"],
            "criteria_passed": result["criteria_passed"],
            "criteria_total": result["criteria_total"],
            "half_done_rejections": result["half_done_rejections"],
            "elapsed_s": elapsed, "receipt_verified": ok,
            "receipt_errors": errs,
            "heal_lessons": result.get("heal_lessons"),
            "failure_packets": [
                it.get("failure_packet")
                for it in result["iterations"]
                if it.get("failure_packet")],
            "receipt": result["receipt"],
        }
        (run_dir / f"factory-cycle-v{cycle}.json").write_text(
            json.dumps(record, indent=1, default=str))
        results.append({k: record[k] for k in (
            "cycle", "fix", "done", "status", "iterations_used",
            "criteria_passed", "criteria_total",
            "half_done_rejections", "elapsed_s", "receipt_verified")})
        events.append({"type": "human_cycle", "cycle": cycle,
                       "done": result["done"], "elapsed_s": elapsed})
        orders.append({
            "id": spec.loop_id, "title": spec.goal,
            "status": "done" if result["done"] else "failed",
            "attempts": [{
                "attempt": it["iteration"], "tier": "maker",
                "outcome": "passed" if it["checker_verdict"]["approved"]
                else "gate_failed",
                "duration_s": elapsed,
                "gates": [{"name": r["criterion_id"],
                           "passed": r["passed"]}
                          for r in it["checker_verdict"]["results"]]}
                for it in result["iterations"]]})
        prev = cand
    # Trace state/events for sf trace report.
    factory = run_dir / ".factory"
    (factory / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (factory / "state.json").write_text(json.dumps({
        "status": "completed", "orders": orders,
        "total_usage": {"total_tokens": 0, "cost_usd": 0.0}}),
        encoding="utf-8")
    # Heal: promote recurring lessons to checks/rules.
    heal = {"report": heal_report(run_dir),
            "promote": promote_lessons(run_dir, min_hits=1)}
    trace = trace_report(run_dir, query="human_cycle")
    # Neural calibration claim check (triage, not verdict).
    calibration = calibrate_registry()
    # Bench timing proof gate via factory CLI.
    bench_result = None
    if bench:
        proc = subprocess.run(
            [sys.executable, "-m", "software_factory", "bench",
             "--repo", ".", "--json"],
            capture_output=True, text=True, timeout=600,
            cwd=str(Path(__file__).resolve().parent.parent))
        try:
            bench_result = json.loads(proc.stdout)
        except json.JSONDecodeError:
            bench_result = {"exit": proc.returncode,
                            "stdout_tail": proc.stdout[-800:],
                            "stderr_tail": proc.stderr[-800:]}
    # Teardown completeness: our human_cycles vs itself as target
    # feature surface (clean-room, CC0 data only).
    teardown_result = None
    if teardown:
        repo = Path(__file__).resolve().parent.parent
        try:
            teardown_result = audit_teardown_completeness(
                repo, repo, feature="human cycles",
                target_files=["software_factory/human_cycles.py",
                              "software_factory/factory_human_cycles.py"],
                min_completeness_bps=0, strict_required=False)
            teardown_result = {
                "verdict": teardown_result.get("verdict"),
                "passed": teardown_result.get("passed"),
                "summary": teardown_result.get("summary"),
                "checks": teardown_result.get("checks"),
                "blocking_failures": teardown_result.get(
                    "blocking_failures"),
                "gap_work_orders": len(teardown_result.get(
                    "gap_work_orders") or []),
                "license_audit": teardown_result.get("license_audit"),
                "note": "upstream whole factory vs human-cycle files; "
                        "rejected is honest scope gap, not hidden"}
        except Exception as exc:  # gate evidence, not silent
            teardown_result = {"error": f"{type(exc).__name__}: {exc}"}
    summary = {
        "factory": "software-factory loops/heal/trace/bench/"
                   "calibration/teardown",
        "cycles_run": len(results), "start": start, "end": end,
        "done": sum(1 for r in results if r["done"]),
        "results": results, "heal": heal, "trace": trace,
        "calibration_claim_check": calibration,
        "bench": bench_result, "teardown_completeness": teardown_result,
        "claim": "none; Gurvir's eyes final gate, reference decent bar",
    }
    (run_dir / f"factory-cycles-v{start}-v{end}-summary.json").write_text(
        json.dumps(summary, indent=1, default=str))
    (run_dir / "factory-cycles-summary.json").write_text(
        json.dumps(summary, indent=1, default=str))
    return summary
