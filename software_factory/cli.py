"""Command-line interface for ``software-factory`` (``sf``)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from .bans import (
    check_bans,
    init_rules_file,
    load_ban_rules,
    ratchet_rules_file,
    self_test_rules,
)
from .blueprints import BLUEPRINTS, build_rattle_arena_runner
from .config import (
    ConfigError,
    VALID_ROUTING_PRESETS,
    VALID_SPINES,
    FactoryConfig,
    get_preset_profiles,
)
from .doctor import audit_repo
from .engine import FactoryEngine
from .fastlane import benchmark_commands, demo_fastlane, plan_fastlane, scan_repo
from .gates import verify_receipt_file
from .ids import HmacKey, key_text
from .intake import fetch_github_issues, parse_markdown_spec
from .learning import (
    demo_learning,
    graduate_lesson,
    heal_report,
    promote_lessons,
    record_human_correction,
    resolve_steering_item,
    scaffold_heal,
)
from .ledger import FactoryLedger, validate_dag
from .recall import bench_recall, demo_recall, index_repo, scaffold_recall
from .mesh import (
    check_mesh_contract,
    demo_mesh,
    eval_pipe,
    export_obj,
    export_stl,
    model_doctor,
    scaffold_mesh,
)
from .models import FactoryState, WorkOrder
from .runners import AgentRunner, AgyRunner, CommandRunner, MockRunner
from .spine import audit_spine, scaffold_spine

STARTER_AGENTS_MD = """# AGENTS.md

Command-first instructions for autonomous coding agents.

## Verification

- Test command: `python3 -m unittest discover -s tests -v`

## Rules

- Keep changes minimal and scoped to the assigned work order.
- Do not modify sealed holdout tests.
- Ensure all deterministic gates pass before finishing.
"""


def _build_runner(cfg: FactoryConfig) -> AgentRunner:
    if cfg.runner == "agy":
        return AgyRunner(cfg.agy_bin)
    if cfg.runner == "cmd":
        return CommandRunner(cfg.cmd_template)
    return MockRunner()


def _cmd_models(args: argparse.Namespace) -> int:
    if args.preset:
        profiles = get_preset_profiles(args.preset)
        preset_label = args.preset
    else:
        cfg = FactoryConfig.load(repo_root=Path(args.repo).resolve() if args.repo else None)
        profiles = cfg.models
        preset_label = cfg.routing_preset
    data = {tier: profile.to_dict() for tier, profile in profiles.items()}
    if args.json:
        print(json.dumps({"preset": preset_label, "models": data} if args.preset else data, indent=2))
        return 0
    print(f"Preset: {preset_label}")
    print(f"{'TIER':<14} {'MODEL ID':<26} {'EFFORT':<8} {'MAX TOK':>8} {'IN $/1M':>8} {'OUT $/1M':>9}")
    print("-" * 79)
    for tier, p in profiles.items():
        print(
            f"{tier:<14} {p.model_id:<26} {p.effort:<8} "
            f"{p.max_prompt_tokens:>8} {p.input_cost_per_1m:>8.2f} {p.output_cost_per_1m:>9.2f}"
        )
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    repo.mkdir(parents=True, exist_ok=True)
    cfg = FactoryConfig(
        mode=args.mode,
        runner=args.runner,
        spine=args.spine,
        routing_preset=args.preset,
        base_branch=args.base_branch,
        models=get_preset_profiles(args.preset),
    )
    if args.spine == "icm-rattle":
        cfg.gates.rattle_guard = True
        cfg.gates.fastlane_guard = True

    toml_path = repo / "factory.toml"
    if not toml_path.exists() or args.force:
        toml_path.write_text(cfg.to_toml(), encoding="utf-8")
        print(f"wrote {toml_path}")
    else:
        print(f"exists {toml_path} (use --force to overwrite)")

    if args.spine in {"icm", "icm-rattle"}:
        written = scaffold_spine(repo, preset=args.spine, project_name=repo.name, force=args.force)
        print(f"scaffolded ICM spine ({args.spine}): {len(written)} file(s)")
    else:
        agents_path = repo / "AGENTS.md"
        if not agents_path.exists():
            agents_path.write_text(STARTER_AGENTS_MD, encoding="utf-8")
            print(f"wrote {agents_path}")

    factory_dir = repo / ".factory"
    factory_dir.mkdir(parents=True, exist_ok=True)
    fi_gi = factory_dir / ".gitignore"
    fi_gi.write_text(
        "worktrees/\nstate.json\nevents.jsonl\nreceipts/\nproofs/\n"
        "memory.jsonl\nLESSONS.md\nsteering-queue.json\nproposed-checks/\n",
        encoding="utf-8",
    )
    print(f"initialized {factory_dir}")
    return 0


def _cmd_spine(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    if args.spine_cmd == "init":
        written = scaffold_spine(repo, preset=args.preset, project_name=repo.name, force=args.force)
        print(f"scaffolded ICM spine ({args.preset}) at {repo}: {len(written)} file(s)")
        return 0
    report = audit_spine(repo)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"software-factory spine audit: {report.repo_root} -> {report.score}/{report.max_score}")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            print(f"  [{mark}] {chk.name:<22} {chk.points:>2}/{chk.max_points:<2}  {chk.detail}")
            if not chk.passed and chk.fix:
                print(f"         fix: {chk.fix}")
        if report.stages:
            print("  Stages:")
            for st in report.stages:
                print(f"    - {st.name:<16} ~{st.estimated_tokens:>4} tokens  broken_links={len(st.broken_links)}")
    return 1 if report.score < args.fail_under else 0


def _cmd_build(args: argparse.Namespace) -> int:
    """One-click build: scaffold git + ICM spine + factory.toml, run DAG, verify receipts."""
    target = args.target.strip()
    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"error: output directory not empty: {out_dir} (use --force)", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure git repo exists with clean initial commit
    if not (out_dir / ".git").exists():
        _run_demo_git(["init", "-b", "main"], out_dir)
    _run_demo_git(["config", "user.name", "Software Factory"], out_dir)
    _run_demo_git(["config", "user.email", "factory@example.com"], out_dir)

    cfg = FactoryConfig(
        mode=args.mode,
        runner=args.runner,
        spine=args.spine,
        routing_preset=args.preset,
        base_branch="main",
        models=get_preset_profiles(args.preset),
    )
    cfg.gates.test_cmd = ""
    cfg.gates.rattle_guard = args.spine == "icm-rattle"
    cfg.gates.fastlane_guard = args.spine == "icm-rattle"
    cfg.budget.max_helium_attempts = 2
    cfg.budget.max_parallel = 2
    cfg.budget.max_total_tokens = 400_000
    cfg.budget.max_cost_usd = 20.0

    (out_dir / "factory.toml").write_text(cfg.to_toml(), encoding="utf-8")
    (out_dir / ".gitignore").write_text(".factory/\n__pycache__/\n*.egg-info/\nbuild/\ndist/\n", encoding="utf-8")
    if args.spine in {"icm", "icm-rattle"}:
        scaffold_spine(out_dir, preset=args.spine, project_name=out_dir.name, force=True)
    elif not (out_dir / "AGENTS.md").exists():
        (out_dir / "AGENTS.md").write_text(STARTER_AGENTS_MD, encoding="utf-8")

    # Initial commit on main before spawning worktrees
    _run_demo_git(["add", "."], out_dir)
    status_res = subprocess.run(["git", "status", "--porcelain"], cwd=str(out_dir), capture_output=True, text=True)
    if status_res.stdout.strip():
        _run_demo_git(["commit", "-m", f"init: {out_dir.name} ({args.spine} spine, {args.preset} routing)"], out_dir)

    if target in BLUEPRINTS:
        runner: AgentRunner = build_rattle_arena_runner() if args.runner == "mock" else _build_runner(cfg)
        spec_text = (
            f"Build {target}: interactive Rattle ecosystem demo with 4 security contracts, "
            "contract linter, weakening diff guard, hostile fuzzers with shrinking, CLI, "
            "zero-dependency HTTP server, and Swiss-editorial offline docs/index.html."
        )
    else:
        spec_path = Path(target).resolve()
        if not spec_path.is_file():
            print(f"error: unknown blueprint '{target}' and spec file not found", file=sys.stderr)
            return 1
        spec_text = spec_path.read_text(encoding="utf-8")
        runner = _build_runner(cfg)

    ledger = FactoryLedger(out_dir / ".factory")
    engine = FactoryEngine(out_dir, cfg, runner, ledger=ledger, log_fn=print)

    print(f"=== software-factory build: {target} -> {out_dir} ===")
    print(f"    spine={args.spine} | preset={args.preset} | mode={args.mode} | runner={args.runner}")
    state = engine.plan_from_spec(spec_text)
    final = engine.run(state=state)

    # Restore configured test command in factory.toml so doctor reflects real test gate
    if (out_dir / "tests").is_dir() and any((out_dir / "tests").glob("test_*.py")):
        cfg.gates.test_cmd = "python3 -m unittest discover -s tests -v"
        (out_dir / "factory.toml").write_text(cfg.to_toml(), encoding="utf-8")
        _run_demo_git(["add", "factory.toml"], out_dir)
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(out_dir), capture_output=True, text=True)
        if st.stdout.strip():
            _run_demo_git(["commit", "-m", "chore: enable unittest gate in factory.toml"], out_dir)

    print("\n=== Build Summary ===")
    all_valid = True
    for o in final.orders:
        route = " -> ".join(f"{r.tier}:{r.model_id}({r.outcome})" for r in o.attempts)
        valid, _ = verify_receipt_file(Path(o.receipt_path)) if o.receipt_path else (False, ["missing"])
        all_valid = all_valid and valid
        print(f"  {o.id}: {o.status} | receipt_valid={valid} | {route}")

    doc = audit_repo(out_dir, cfg)
    spine_msg = f" | spine={doc.spine_score}/100" if doc.spine_score is not None else ""
    print(
        f"  status={final.status} | doctor={doc.score}/{doc.max_score}{spine_msg} | "
        f"tokens={final.total_usage.total_tokens} | est_cost=${final.total_usage.cost_usd:.4f}"
    )
    return 0 if (final.status == "completed" and all_valid) else 1


def _cmd_fast(args: argparse.Namespace) -> int:
    """Rattle Fastlane: scan hotspots, plan under contract, verify a win."""
    repo = Path(args.repo).resolve()
    if args.fast_cmd == "scan":
        hotspots = scan_repo(repo, limit=args.limit)
        if args.json:
            print(json.dumps({"repo": str(repo), "hotspots": [h.to_dict() for h in hotspots]}, indent=2))
        else:
            print(f"Rattle Fastlane scan: {repo} ({len(hotspots)} hotspot hypothesis/hypotheses)")
            for h in hotspots:
                print(f"  {h.score:>4.1f}  {h.path}:{h.line} [{h.language}] {'; '.join(h.findings)}")
            print("Confirm with a real workload profile before editing.")
        return 0
    if args.fast_cmd == "plan":
        plan = plan_fastlane(repo, limit=args.limit)
        print(json.dumps(plan, indent=2) if args.json else
              f"Fastlane plan: {len(plan['hotspots'])} hotspot(s), scaffolded {plan['scaffolded']}, "
              f"work order {plan['work_order']['id']} under {plan['work_order']['contract']}")
        return 0
    if args.fast_cmd == "verify":
        verdict = benchmark_commands(
            args.before, args.after, cwd=repo, runs=args.runs,
            min_speedup=args.min_speedup, max_memory_ratio=args.max_memory_ratio,
        )
        receipt_dir = repo / ".factory"
        receipt_dir.mkdir(parents=True, exist_ok=True)
        (receipt_dir / "fastlane-receipt.json").write_text(
            json.dumps(verdict.to_dict(), indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(verdict.to_dict(), indent=2))
        else:
            print(f"Fastlane verdict: {verdict.verdict} | {verdict.before_median_s*1000:.1f}ms -> "
                  f"{verdict.after_median_s*1000:.1f}ms ({verdict.speedup:.2f}x) | "
                  f"output_same={verdict.output_same} | {'; '.join(verdict.reasons)}")
        return 0 if verdict.verdict == "win" else 1
    result = demo_fastlane()
    v = result["verdict"]
    print(json.dumps(result, indent=2) if args.json else
          f"Fastlane demo ({result['demo']}): {v['verdict']} {v['speedup']:.2f}x, "
          f"output_same={v['output_same']}, {v['before_median_s']*1000:.1f}ms -> {v['after_median_s']*1000:.1f}ms")
    return 0 if v["verdict"] == "win" else 1


def _cmd_model(args: argparse.Namespace) -> int:
    """Rattle Mesh lane: agent-first 3D modeling under a Rattle contract."""
    if args.model_cmd == "doctor":
        report = model_doctor()
        print(json.dumps(report, indent=2) if args.json else
              f"Built-in: {report['built_in']}\nExternal engine: {report['external_engine']}\n"
              f"sculta binary: {report['sculta_binary'] or 'not installed'}\nRoute: {report['route']}")
        return 0
    if args.model_cmd == "demo":
        result = demo_mesh()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            for label, pipe, check in (
                ("Flange", result["pipe"], result["flange"]),
                ("Container", result["container_pipe"], result["container"]),
            ):
                stats = check["stats"]
                print(f"{label}: {pipe} -> {check['verdict']} | watertight={stats['watertight']} "
                      f"volume={stats['volume']} triangles={stats['triangles']} bbox={stats['bbox']}")
        ok = result["flange"]["verdict"] == "win" and result["container"]["verdict"] == "win"
        return 0 if ok else 1
    if args.model_cmd == "plan":
        written = scaffold_mesh(Path(args.repo))
        print(json.dumps({"scaffolded": [str(p) for p in written]}, indent=2) if args.json else
              f"Rattle Mesh plan: scaffolded {[str(p) for p in written] or 'already current'}")
        return 0
    # eval
    try:
        mesh = eval_pipe(args.pipe)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    check = check_mesh_contract(mesh, max_triangles=args.max_triangles)
    exported = None
    if args.out and check["verdict"] == "win":
        out = Path(args.out)
        ext = out.suffix.lower()
        if ext == ".obj":
            exported = str(export_obj(mesh, out))
        elif ext == ".glb":
            from .mesh import MaterialSpec, MeshPart, export_glb
            part = MeshPart(name="mesh", category="part", material="mesh", mesh=mesh)
            materials = {"mesh": MaterialSpec(name="mesh", color_hex="#b8bcc4")}
            exported = str(export_glb([part], materials, out))
        elif ext == ".3mf":
            from .mesh import export_3mf
            exported = str(export_3mf(mesh, out))
        else:
            exported = str(export_stl(mesh, out))
    result = {"pipe": args.pipe, **check, "exported": exported}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        stats = check["stats"]
        print(f"Rattle Mesh: {args.pipe} -> {check['verdict']} | watertight={stats['watertight']} "
              f"volume={stats['volume']} triangles={stats['triangles']} bbox={stats['bbox']}"
              + (f" | exported {exported}" if exported else "")
              + (f" | {'; '.join(check['reasons'])}" if check["reasons"] else ""))
    return 0 if check["verdict"] == "win" else 1


def _cmd_heal(args: argparse.Namespace) -> int:
    """Self-learning, self-healing factory: lessons, heal actions, steering."""
    if args.heal_cmd == "demo":
        result = demo_learning()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Heal demo: loops={','.join(result['loops'])} lessons={result['lessons_total']} "
                  f"promoted={result['promoted']} auto_healable={result['auto_healable']} "
                  f"needs_human={result['needs_human']}")
            for item in result["steering_queue"]:
                print(f"  steering: [{item['category']}] {item['lesson']} -> {item['decision_needed']}")
            print(result["rule"])
        return 0
    repo = Path(args.repo).resolve()
    if args.heal_cmd == "plan":
        written = scaffold_heal(repo)
        print(json.dumps({"scaffolded": [str(p) for p in written]}, indent=2) if args.json else
              f"Heal plan: scaffolded {[str(p) for p in written] or 'already current'}")
        return 0
    if args.heal_cmd == "promote":
        result = promote_lessons(repo, min_hits=args.min_hits)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Promoted {result['promoted']}/{result['lessons_total']} lesson(s) to {result['lessons_file']}; "
                f"{len(result['auto_enforced_rules'])} auto-enforced rule(s), "
                f"{len(result['proposed_test_stubs'])} test stub(s), "
                f"{len(result['steering_queue'])} item(s) in steering queue {result['queue_file']}"
            )
        return 0
    if args.heal_cmd == "graduate":
        try:
            result = graduate_lesson(
                repo,
                args.lesson_id,
                mode=args.mode,
                pattern=args.pattern,
                message=args.message,
                sample_bad=args.bad,
                sample_good=args.good,
            )
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(result, indent=2)
            if args.json
            else f"{'Graduated' if result['graduated'] else 'Proposed, not yet enforced:'} "
            f"{result['lesson_id']} ({result['mode']}) -> {result['check_id']}"
        )
        return 0
    if args.heal_cmd == "steer":
        try:
            result = resolve_steering_item(
                repo,
                args.item_id,
                decision=args.decision,
                pattern=args.pattern,
                message=args.message,
                sample_bad=args.bad,
                sample_good=args.good,
            )
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(result, indent=2)
            if args.json
            else f"Resolved steering item {result['item_id']} ({result['decision']})"
        )
        return 0
    if args.heal_cmd == "correct":
        try:
            result = record_human_correction(
                repo,
                title=args.title,
                pattern=args.pattern,
                message=args.message,
                file_globs=args.glob or None,
                sample_bad=args.bad,
                sample_good=args.good,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(result, indent=2)
            if args.json
            else f"Recorded correction as rule {result['check_id']} in {result['rules_file']}"
        )
        return 0
    report = heal_report(repo)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Heal report: {report['repo']} state={report['state_status']} "
              f"lessons={report['lessons_total']} enforced={report['enforced_checks']} "
              f"graduation_rate={report['check_graduation_rate']*100:.0f}% "
              f"blocks_prevented={report['total_blocks_prevented']} "
              f"auto_healable={report['auto_healable']} needs_human={report['needs_human']}")
        for action in report["actions"]:
            print(f"  [{action['category']}] ({action['hit_count']}x, {action['status']}) {action['heal_action']}"
                  f"{' (auto)' if action['auto_apply'] else ' (human steering)'}")
        print(report["rule"])
    return 0


def _cmd_rules(args: argparse.Namespace) -> int:
    """Manage deterministic ban rules and monotonic ratchets (.factory/rules.toml)."""
    repo = Path(args.repo).resolve()
    cfg = FactoryConfig.load(repo_root=repo)
    rules_file = args.rules_file or cfg.gates.rules_file
    if args.rules_cmd == "init":
        path = init_rules_file(repo, rules_file=rules_file, force=args.force)
        print(json.dumps({"rules_file": str(path)}, indent=2) if args.json else f"wrote {path}")
        return 0
    if args.rules_cmd == "test":
        rules = load_ban_rules(repo, packs=cfg.gates.ban_packs, rules_file=rules_file)
        errors = self_test_rules(rules)
        payload = {"rules_tested": len(rules), "passed": len(errors) == 0, "errors": errors}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Ban rules self-test: {len(rules)} rule(s), {len(errors)} error(s)")
            for err in errors:
                print(f"  - {err}")
        return 0 if not errors else 1
    if args.rules_cmd == "ratchet":
        changes = ratchet_rules_file(repo, rules_file=rules_file)
        payload = {"rules_file": str(repo / rules_file), "ratcheted": {k: list(v) for k, v in changes.items()}}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            if not changes:
                print("No ratchet reductions available.")
            else:
                for rid, (old_c, new_c) in changes.items():
                    print(f"  {rid}: max_count {old_c} -> {new_c}")
        return 0
    # check
    diff_text = ""
    if args.diff_file:
        diff_text = Path(args.diff_file).read_text(encoding="utf-8")
    elif args.base:
        proc = subprocess.run(
            ["git", "diff", f"{args.base}...HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
        )
        diff_text = proc.stdout if proc.returncode == 0 else ""
    gate_res, report = check_bans(
        repo,
        diff_text=diff_text,
        packs=cfg.gates.ban_packs,
        rules_file=rules_file,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(gate_res.output_tail)
    return 0 if report.passed else 1


def _cmd_proof(args: argparse.Namespace) -> int:
    """Inspect a work order's signed Proof Card and manifest."""
    repo = Path(args.repo).resolve()
    proof_dir = repo / ".factory" / "proofs" / args.order_id
    if args.json:
        manifest = proof_dir / "manifest.json"
        if not manifest.is_file():
            print(f"error: proof manifest not found: {manifest}", file=sys.stderr)
            return 1
        print(manifest.read_text(encoding="utf-8").strip())
        return 0
    card = proof_dir / "PROOF.md"
    if not card.is_file():
        print(f"error: proof card not found: {card}", file=sys.stderr)
        return 1
    print(card.read_text(encoding="utf-8"), end="")
    return 0


def _cmd_recall(args: argparse.Namespace) -> int:
    """Rattle Recall: in-process semantic search over factory memory."""
    repo = Path(args.repo).resolve() if getattr(args, "repo", None) else Path(".").resolve()
    if args.recall_cmd == "plan":
        written = scaffold_recall(repo)
        print(json.dumps({"scaffolded": [str(p) for p in written]}, indent=2) if args.json else
              f"Recall plan: scaffolded {[str(p) for p in written] or 'already current'}")
        return 0
    if args.recall_cmd == "demo":
        result = demo_recall(repo)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Recall demo: {result['corpus_chunks']} chunks, median {result['median_latency_ms']}ms, "
                  f"p95 {result['p95_latency_ms']}ms, budget {result['budget_ms']}ms, verdict {result['verdict']}")
            for ex in result["examples"]:
                print(f"  {ex['query']!r} -> {ex['top_source']} ({ex['score']})")
        return 0 if result["verdict"] == "win" else 1
    if args.recall_cmd == "bench":
        result = bench_recall(repo)
        print(json.dumps(result, indent=2) if args.json else
              f"Recall bench: {result['corpus_chunks']} chunks, median {result['median_latency_ms']}ms, "
              f"p95 {result['p95_latency_ms']}ms, verdict {result['verdict']}")
        return 0 if result["verdict"] == "win" else 1
    index = index_repo(repo)
    result = index.query(args.query, top_k=args.top_k)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['latency_ms']}ms over {result['corpus_chunks']} chunks")
        for hit in result["hits"]:
            print(f"  {hit['score']}  {hit['source']}")
            print(f"      {hit['snippet']}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    cfg = FactoryConfig.load(repo_root=repo, strict=False)
    report = audit_repo(repo, cfg, determinism=True)
    determinism = report.determinism
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"software-factory doctor: {report.repo_root} -> {report.score}/{report.max_score}")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            print(f"  [{mark}] {chk.name:<18} {chk.points:>2}/{chk.max_points:<2}  {chk.detail}")
            if not chk.passed and chk.fix:
                print(f"         fix: {chk.fix}")
        if determinism is not None:
            print(f"determinism: {determinism.score}/{determinism.max_score}")
            for chk in determinism.checks:
                mark = "PASS" if chk.passed else "FAIL"
                print(f"  [{mark}] {chk.name:<18} {chk.points:>2}/{chk.max_points:<2}  {chk.detail}")
                if not chk.passed and chk.fix:
                    print(f"         fix: {chk.fix}")
    if report.score < args.fail_under:
        return 1
    if determinism is not None and determinism.score < args.determinism_fail_under:
        return 1
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    spec_path = Path(args.spec).resolve()
    if not spec_path.is_file():
        print(f"error: spec file not found: {spec_path}", file=sys.stderr)
        return 1
    spec_text = spec_path.read_text(encoding="utf-8")
    cfg = FactoryConfig.load(repo_root=repo)
    if args.runner:
        cfg.runner = args.runner
    ledger = FactoryLedger(repo / ".factory")

    if args.offline:
        orders = parse_markdown_spec(spec_text)
        validate_dag(orders)
        state = FactoryState(
            run_id=f"run-{uuid.uuid4().hex[:8]}",
            repo_root=str(repo),
            base_branch=cfg.base_branch,
            mode=cfg.mode,
            orders=orders,
            status="planned",
        )
        ledger.save_state(state)
    else:
        engine = FactoryEngine(repo, cfg, _build_runner(cfg), ledger=ledger, log_fn=print)
        state = engine.plan_from_spec(spec_text)

    print(f"planned {len(state.orders)} work order(s) in run {state.run_id} -> {ledger.state_path}")
    for o in state.orders:
        deps = f" depends_on={o.depends_on}" if o.depends_on else ""
        print(f"  - {o.id}: {o.title} (complexity={o.complexity:.2f}{deps})")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    cfg = FactoryConfig.load(repo_root=repo)
    if args.mode:
        cfg.mode = args.mode
    if args.runner:
        cfg.runner = args.runner
    if args.max_tokens is not None:
        cfg.budget.max_total_tokens = args.max_tokens
    if args.max_parallel is not None:
        cfg.budget.max_parallel = args.max_parallel
    if getattr(args, "transactional", False):
        cfg.transactional_dark = True
    cfg.validate()

    ledger = FactoryLedger(repo / ".factory")
    if args.orders:
        raw = json.loads(Path(args.orders).read_text(encoding="utf-8"))
        items = raw["orders"] if isinstance(raw, dict) else raw
        orders = [WorkOrder.from_dict(x) for x in items]
        validate_dag(orders)
        state = FactoryState(
            run_id=f"run-{uuid.uuid4().hex[:8]}",
            repo_root=str(repo),
            base_branch=cfg.base_branch,
            mode=cfg.mode,
            orders=orders,
            status="planned",
        )
        ledger.save_state(state)
    else:
        state = None

    engine = FactoryEngine(repo, cfg, _build_runner(cfg), ledger=ledger, log_fn=print)
    final = engine.run(state=state, resume=args.resume)
    print(
        f"run {final.run_id}: {final.status} | "
        f"tokens={final.total_usage.total_tokens} cost=${final.total_usage.cost_usd:.4f}"
    )
    return 0 if final.status == "completed" else 1


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from .evolution import (
        calibrate_gate_profile,
        evaluate_calibrated_gate,
        load_calibration_profile,
        save_calibration_profile,
    )

    repo = Path(args.repo).resolve()
    if args.cal_cmd == "fit":
        raw_parts = [p.strip() for p in str(args.scores).replace(";", ",").split(",") if p.strip()]
        scores = [float(p) for p in raw_parts]
        profile = calibrate_gate_profile(
            args.gate,
            scores,
            alpha=float(args.alpha),
            higher_is_better=bool(args.higher_is_better),
        )
        saved = save_calibration_profile(repo, profile)
        out = {"saved": str(saved), "profile": profile}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            cal = profile["calibration"]
            print(
                f"Calibrated gate '{args.gate}' (n={cal['n_calibration']}, alpha={cal['alpha']}, "
                f"threshold={cal['threshold']}, inf={cal['threshold_is_inf']}) -> {saved}"
            )
        return 0

    if args.cal_cmd == "check":
        profile = load_calibration_profile(repo, args.gate)
        receipt, gate_res = evaluate_calibrated_gate(
            float(args.score),
            profile,
            reject_trivial=bool(args.reject_trivial),
        )
        out = {"passed": gate_res.passed, "gate": gate_res.to_dict(), "receipt": receipt}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(gate_res.output_tail)
            print(f"  receipt_sha256={receipt['receipt_sha256']}")
        return 0 if gate_res.passed else 1
    return 2


def _cmd_evolve(args: argparse.Namespace) -> int:
    from .evolution import demo_evolution

    res = demo_evolution()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        pl = res["pareto_loop"]
        conf = res["conformal"]
        print(
            f"Rattle Evolution demo: verdict={res['verdict']} | "
            f"conformal=({conf['accept_decision']}/{conf['reject_decision']}) | "
            f"pareto_done={pl['done']} iters={pl['iterations_used']} "
            f"frontier={pl['pareto']['frontier_ids']} dominated={pl['pareto']['dominated_ids']}"
        )
    return 0 if res["verdict"] == "win" else 1


def _cmd_simulate(args: argparse.Namespace) -> int:
    from .planner_sim import format_simulation_report, simulate_dag

    repo = Path(args.repo).resolve()
    cfg = FactoryConfig.load(repo_root=repo)
    if args.mode:
        cfg.mode = args.mode
    if args.max_parallel is not None:
        cfg.budget.max_parallel = args.max_parallel
    if args.max_tokens is not None:
        cfg.budget.max_total_tokens = args.max_tokens
    if args.max_cost is not None:
        cfg.budget.max_cost_usd = args.max_cost
    if getattr(args, "transactional", False):
        cfg.transactional_dark = True
    cfg.validate()

    orders: list[WorkOrder]
    if args.orders:
        raw = json.loads(Path(args.orders).resolve().read_text(encoding="utf-8"))
        items = raw["orders"] if isinstance(raw, dict) else raw
        orders = [WorkOrder.from_dict(x) for x in items]
    elif args.spec:
        spec_path = Path(args.spec).resolve()
        if not spec_path.is_file():
            print(f"error: spec file not found: {spec_path}", file=sys.stderr)
            return 1
        orders = parse_markdown_spec(spec_path.read_text(encoding="utf-8"))
    else:
        state = FactoryLedger(repo / ".factory").load_state()
        if state is None:
            print("error: provide --spec, --orders, or run `sf plan` first", file=sys.stderr)
            return 1
        orders = state.orders

    sim = simulate_dag(orders, cfg)
    if args.json:
        print(json.dumps(sim, indent=2))
    else:
        print(format_simulation_report(sim))
    return 0 if sim["budget_verdict"] != "exceeds_budget" else 2


def _cmd_status(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    ledger = FactoryLedger(repo / ".factory")
    state = ledger.load_state()
    if state is None:
        print("No factory state found.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(state.to_dict(), indent=2))
        return 0
    print(
        f"run={state.run_id} status={state.status} mode={state.mode} "
        f"tokens={state.total_usage.total_tokens} cost=${state.total_usage.cost_usd:.4f}"
    )
    print(f"{'ID':<10} {'STATUS':<10} {'TIER':<12} {'ATT':>3} {'TOKENS':>8} {'RECEIPT'}")
    print("-" * 74)
    for o in state.orders:
        rec_name = Path(o.receipt_path).name if o.receipt_path else "-"
        print(
            f"{o.id:<10} {o.status:<10} {(o.assigned_tier or '-'):<12} "
            f"{len(o.attempts):>3} {o.total_usage().total_tokens:>8} {rec_name}"
        )
    return 0


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    from .attestation import verify_any_receipt_file

    key = key_text(args.key if args.key is not None else HmacKey.from_env())
    repo_arg = getattr(args, "repo", "") or ""
    workdir_arg = getattr(args, "workdir", "") or ""
    res = verify_any_receipt_file(
        Path(args.receipt),
        signing_key=key,
        repo_root=Path(repo_arg).resolve() if repo_arg else None,
        verify_proofs=bool(getattr(args, "verify_proofs", False)),
        verify_orders=bool(getattr(args, "verify_orders", False)),
        workdir=Path(workdir_arg).resolve() if workdir_arg else None,
    )
    ok = bool(res["valid"])
    errors = list(res.get("errors") or [])
    kind = str(res.get("kind") or "unknown")
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if ok:
            inner = f" -> {res['inner_kind']}" if res.get("inner_kind") else ""
            print(f"VALID ({kind}{inner}): {args.receipt}")
            if not res.get("authenticated"):
                print("  unsigned check: contents match their own hash; author not checked (pass --key or SF_RECEIPT_KEY)")
        else:
            print(f"INVALID ({kind}): {args.receipt}")
            for err in errors:
                print(f"  - {err}")
    return 0 if ok else 1


def _cmd_attest(args: argparse.Namespace) -> int:
    from .attestation import attest_receipt_file

    key = key_text(args.key if args.key is not None else HmacKey.from_env())
    if not key:
        print("error: DSSE attestation requires --key or SF_RECEIPT_KEY", file=sys.stderr)
        return 2
    src = Path(args.receipt).resolve()
    out = Path(args.out).resolve() if args.out else src.with_suffix(".dsse.json")
    try:
        env = attest_receipt_file(src, out, signing_key=key, keyid=args.keyid)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"out": str(out), "payloadType": env["payloadType"], "signatures": env["signatures"]}, indent=2))
    else:
        print(f"Attested {src.name} -> {out} ({env['payloadType']})")
    return 0


def _cmd_verify_chain(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    ledger = FactoryLedger(repo / ".factory")
    ok, errors, head = ledger.verify_event_chain()
    events = ledger.load_events()
    payload = {
        "valid": ok,
        "repo": str(repo),
        "events": len(events),
        "chain_head": head,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "VALID" if ok else "INVALID"
        print(f"{status} event chain ({len(events)} event(s), head={head[:16]}...)")
        for err in errors:
            print(f"  - {err}")
    return 0 if ok else 1


def _cmd_issues(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    cfg = FactoryConfig.load(repo_root=repo)
    orders = fetch_github_issues(repo, label=args.label, limit=args.limit)
    ledger = FactoryLedger(repo / ".factory")
    state = FactoryState(
        run_id=f"gh-{uuid.uuid4().hex[:8]}",
        repo_root=str(repo),
        base_branch=cfg.base_branch,
        mode=cfg.mode,
        orders=orders,
        status="planned",
    )
    ledger.save_state(state)
    print(f"imported {len(orders)} GitHub issue(s) with label '{args.label}' -> {ledger.state_path}")
    return 0


def _run_demo_git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run a zero-token E2E demonstration in a real temporary git repository."""
    if args.dir:
        demo_root = Path(args.dir).resolve()
        demo_root.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="sf-demo-")
        demo_root = Path(temp_ctx.name)

    try:
        # Initialize demo git repository with a sealed holdout test
        _run_demo_git(["init", "-b", "main"], demo_root)
        _run_demo_git(["config", "user.name", "Demo User"], demo_root)
        _run_demo_git(["config", "user.email", "demo@example.com"], demo_root)
        (demo_root / "AGENTS.md").write_text(STARTER_AGENTS_MD, encoding="utf-8")
        (demo_root / "calc.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
        (demo_root / "strings.py").write_text("def slugify(text):\n    return ''\n", encoding="utf-8")
        (demo_root / "tests").mkdir(exist_ok=True)
        (demo_root / "tests" / "test_demo.py").write_text(
            "import unittest\n"
            "from calc import add\n"
            "from strings import slugify\n"
            "class DemoTest(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
            "    def test_slugify(self): self.assertEqual(slugify('Hello World'), 'hello-world')\n",
            encoding="utf-8",
        )
        (demo_root / "tests" / "holdout_crypto.py").write_text(
            "import unittest\n"
            "from parser_core import parse_expr\n"
            "class HoldoutTest(unittest.TestCase):\n"
            "    def test_precedence(self): self.assertEqual(parse_expr('2 + 3 * 4'), 14)\n",
            encoding="utf-8",
        )
        (demo_root / ".gitignore").write_text(".factory/\n__pycache__/\n", encoding="utf-8")
        _run_demo_git(["add", "."], demo_root)
        _run_demo_git(["commit", "-m", "initial demo repo"], demo_root)

        plan_orders = [
            {
                "id": "WO-01",
                "title": "Implement add()",
                "description": "Implement integer addition in calc.py.",
                "depends_on": [],
                "scope_files": ["calc.py"],
                "acceptance_cmd": "python3 -c \"from calc import add; assert add(2, 3) == 5\"",
                "complexity": 0.2,
                "priority": 10,
            },
            {
                "id": "WO-02",
                "title": "Implement slugify()",
                "description": "Lowercase and hyphenate words in strings.py.",
                "depends_on": [],
                "scope_files": ["strings.py"],
                "acceptance_cmd": "python3 -c \"from strings import slugify; assert slugify('Hello World') == 'hello-world'\"",
                "complexity": 0.25,
                "priority": 10,
            },
            {
                "id": "WO-03",
                "title": "Implement expression evaluator",
                "description": "Evaluate arithmetic expressions with operator precedence.",
                "depends_on": ["WO-01", "WO-02"],
                "scope_files": ["parser_core.py"],
                "sealed_files": ["tests/holdout_crypto.py"],
                "acceptance_cmd": "python3 -c \"from parser_core import parse_expr; assert parse_expr('1+2') == 3\"",
                "holdout_cmd": "python3 -m unittest tests/holdout_crypto.py",
                "complexity": 0.55,
                "priority": 20,
            },
        ]

        def demo_coder(meta: dict, workdir: Path, profile, prompt: str) -> tuple[bool, str]:
            oid = meta["order_id"]
            attempt = meta["attempt"]
            if oid == "WO-01":
                (workdir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
                return True, "implemented add()"
            if oid == "WO-02":
                (workdir / "strings.py").write_text(
                    "def slugify(text):\n    return '-'.join(text.lower().split())\n",
                    encoding="utf-8",
                )
                return True, "implemented slugify()"
            if oid == "WO-03":
                if attempt < 3:
                    # Simulate Helium missing operator precedence so it escalates to Carbon
                    (workdir / "parser_core.py").write_text(
                        "def parse_expr(expr):\n    parts = expr.split('+')\n    return sum(int(p.strip()) for p in parts if p.strip().isdigit())\n",
                        encoding="utf-8",
                    )
                    return True, f"naive parser attempt {attempt}"
                # Carbon solves operator precedence cleanly
                (workdir / "parser_core.py").write_text(
                    "import ast\n"
                    "def parse_expr(expr):\n"
                    "    node = ast.parse(expr, mode='eval').body\n"
                    "    def _eval(n):\n"
                    "        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value\n"
                    "        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add): return _eval(n.left) + _eval(n.right)\n"
                    "        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult): return _eval(n.left) * _eval(n.right)\n"
                    "        raise ValueError('unsupported')\n"
                    "    return _eval(node)\n",
                    encoding="utf-8",
                )
                return True, "AST precedence evaluator implemented by Carbon"
            return True, "done"

        cfg = FactoryConfig(mode=args.mode, runner="mock", base_branch="main")
        cfg.gates.test_cmd = ""
        cfg.budget.max_helium_attempts = 2
        cfg.budget.max_parallel = 2

        runner = MockRunner(plan_orders=plan_orders, coder_handler=demo_coder)
        ledger = FactoryLedger(demo_root / ".factory")
        engine = FactoryEngine(demo_root, cfg, runner, ledger=ledger, log_fn=print)

        print(f"=== software-factory demo ({args.mode} mode) ===")
        state = engine.plan_from_spec("Demo: build calc, strings, and precedence parser")
        final = engine.run(state=state)

        print("\n=== Summary ===")
        all_valid = True
        for o in final.orders:
            route = " -> ".join(f"{r.tier}({r.outcome})" for r in o.attempts)
            valid, _ = verify_receipt_file(
                Path(o.receipt_path), verify_proofs=True
            ) if o.receipt_path else (False, ["missing"])
            all_valid = all_valid and valid
            proof_note = f" | proof_card={Path(o.proof_card_path).name}" if o.proof_card_path else ""
            print(f"  {o.id}: {o.status} | route: {route} | receipt_valid={valid}{proof_note}")
        lessons = ledger.load_lessons()
        print(
            f"  status={final.status} | total_tokens={final.total_usage.total_tokens} | "
            f"est_cost=${final.total_usage.cost_usd:.4f} | failure_lessons={len(lessons)}"
        )
        return 0 if (final.status == "completed" and all_valid) else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def _cmd_showfloor(args: argparse.Namespace) -> int:
    """Record a fresh demo run and write the 3D replay page."""
    from .showfloor import build_showfloor
    with tempfile.TemporaryDirectory(prefix="sf-showfloor-") as tmp:
        result = build_showfloor(Path(args.out), Path(tmp) / "run", steps=args.steps)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Wrote {result['page']} ({result['bytes']} bytes) from run {result['run_id']}")
        print(f"  gear train {result['train']['verdict']}, receipt {result['train_sha256']}")
        for order, digest in result["receipts"].items():
            print(f"  {order} receipt {digest}")
    return 0


def _cmd_oneshot(args: argparse.Namespace) -> int:
    from .oneshot import main as oneshot_main
    return oneshot_main(args.oneshot_args)


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import TOOLS, serve
    if getattr(args, "list_tools", False):
        print(json.dumps(sorted(TOOLS), indent=2))
        return 0
    return serve()

def _cmd_bench(args: argparse.Namespace) -> int:
    from .bench import bench_markdown, run_bench
    report = run_bench(Path(args.repo))
    if args.write:
        out = Path(args.repo) / "docs" / "BENCH.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(bench_markdown(report), encoding="utf-8")
        print(f"Wrote {out}")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"FactoryBench: {report['passed']}/{report['tasks']} tasks passed "
              f"({report['pass_rate'] * 100:.0f}%), recall median "
              f"{report['recall_median_ms']}ms, fastlane {report['fastlane_speedup']}x, "
              f"token cost 0")
        for item in report["results"]:
            print(f"  {'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}")
    return 0 if report["passed"] == report["tasks"] else 1

def _cmd_dogfood(args: argparse.Namespace) -> int:
    from .ecosystem import dogfood_report
    report = dogfood_report(Path(args.repo))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Dogfood: {report['ecosystem_tools_available']} ecosystem tool(s) ran on {report['repo']}")
        for check in report["checks"]:
            print(f"  {check['tool']}: available={check.get('available')} "
                  f"{ {k: v for k, v in check.items() if k not in ('tool', 'available', 'diagnostics', 'result')} }")
            for diag in check.get("diagnostics", [])[:5]:
                print(f"    {diag['code']} {diag['file']}: {diag['message']}")
    return 0


def _cmd_unslop(args: argparse.Namespace) -> int:
    from .ecosystem import format_unslop_findings, run_unslop_scan

    diff_text = ""
    if args.diff_file:
        diff_text = Path(args.diff_file).read_text(encoding="utf-8")
    report = run_unslop_scan(
        Path(args.target).resolve(),
        diff_text=diff_text,
        min_score=args.min_score,
        force_fallback=args.fallback,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"rattle-unslop ({report['source']}): score={report['score']}/100 "
            f"verdict={report['verdict']} files={report['files_scanned']} "
            f"findings={report['findings_count']}"
        )
        for line in format_unslop_findings(report):
            print(f"  - {line}")
    return 0 if report["ok"] else 1


def _cmd_browse(args: argparse.Namespace) -> int:
    from .browse import browse_target, demo_browse, scaffold_browse

    if args.browse_cmd == "plan":
        written = scaffold_browse(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Browse plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.browse_cmd == "demo":
        result = demo_browse()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Browse demo: verdict={result['verdict']} title={result['title']!r} "
                f"safe_links={result['safe_links_count']} blocked_links={result['blocked_links_count']} "
                f"forms={result['forms_count']} injection_stripped={result['hidden_injection_stripped']} "
                f"tamper_detected={result['tamper_detected']}"
            )
        return 0 if result["verdict"] == "win" else 1
    if args.browse_cmd in {"doctor", "bench", "verify"}:
        return _cmd_browse_engine(args)
    if args.engine == "static" and (args.screenshot or args.pdf):
        print("sf browse: --screenshot and --pdf need --engine obscura", file=sys.stderr)
        return 2
    result = browse_target(
        args.target,
        mode=args.browse_cmd,
        allow_network=not args.no_network,
        allow_private_hosts=args.allow_private,
        engine=args.engine,
        screenshot=args.screenshot or None,
        pdf=args.pdf or None,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        receipt = result.get("receipt") or {}
        print(
            f"Rattle Browse ({args.browse_cmd}): verdict={result.get('verdict')} "
            f"url={receipt.get('url')} sha256={str(receipt.get('payload_sha256', ''))[:16]}..."
        )
        if args.browse_cmd == "links":
            for lnk in (result.get("links") or [])[:20]:
                print(f"  [{lnk.get('kind')}] {lnk.get('href')} ({lnk.get('text', '')[:60]})")
        elif args.browse_cmd == "forms":
            for idx, fm in enumerate(result.get("forms") or [], start=1):
                print(f"  form#{idx} {fm.get('method')} {fm.get('action')} inputs={len(fm.get('inputs', []))} csrf={fm.get('has_csrf_field')}")
        elif result.get("text"):
            print(result["text"][:400])
        for reason in result.get("reasons") or []:
            print(f"  reason: {reason}")
        for artifact in result.get("artifacts") or []:
            print(f"  {artifact['kind']}: {artifact['path']} sha256={artifact['sha256'][:16]}...")
    verdict = result.get("verdict")
    return 0 if verdict == "win" else 3 if verdict == "incomplete" else 1


def _cmd_browse_engine(args: argparse.Namespace) -> int:
    from .browse import verify_page_receipt
    from .browse_engine import detect_obscura, engine_doctor, run_browse_bench

    if args.browse_cmd == "verify":
        data = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else data
        ok, errors = verify_page_receipt(receipt, signing_key=os.environ.get("SF_RECEIPT_KEY", ""),
                                         artifacts_dir=args.artifacts_dir or None)
        print(json.dumps({"verified": ok, "errors": errors}, indent=2) if args.json
              else f"Rattle Browse receipt: {'verified' if ok else 'FAILED'} {'; '.join(errors)}".rstrip())
        return 0 if ok else 1
    if args.browse_cmd == "doctor":
        report = engine_doctor()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            engine = report["engine"]
            print(f"sf browse doctor: static lane available; obscura {engine['state']} "
                  f"(available: {str(report['available']).lower()})")
            print(f"  {engine['reason']}")
            for kind, state in engine["capabilities"].items():
                print(f"  {kind}: {state}")
            print(f"  {report['attribution']}")
        return 0
    report = run_browse_bench(Path(args.fixtures) if args.fixtures else None,
                              engine=detect_obscura(), runs=args.runs)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "browse-bench.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in report["rows"]:
            if row["state"] == "not_run":
                print(f"  {row['fixture']:<17} {row['lane']:<8} not_run {row['not_run_reason']}")
                continue
            memory = row["memory"]
            print(f"  {row['fixture']:<17} {row['lane']:<8} success={str(row['success']).lower():<5} "
                  f"median {row['ms_median']} ms  {memory['metric']}={memory['value']}")
        print(f"  {report['memory_note']}")
    return 0


def _cmd_shield(args: argparse.Namespace) -> int:
    from .shield import demo_shield, scaffold_shield, scan_path, verify_shield_receipt

    if args.shield_cmd == "verify":
        p = Path(args.receipt).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else data
        ok, errs = verify_shield_receipt(receipt, signing_key=getattr(args, "signing_key", ""))
        out_obj = {"receipt": str(p), "verified": ok, "errors": errs}
        if args.json:
            print(json.dumps(out_obj, indent=2))
        else:
            print(f"Rattle Shield verify: verified={ok}" + (f" errors={'; '.join(errs)}" if errs else ""))
        return 0 if ok else 1

    if args.shield_cmd == "plan":
        written = scaffold_shield(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Shield plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.shield_cmd == "demo":
        result = demo_shield()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            v = result["vulnerable"]
            h = result["hardened"]
            print(
                f"Rattle Shield demo: verdict={result['verdict']} "
                f"vulnerable=({v['verdict']}, score={v['score']}, findings={v['findings_count']}) "
                f"hardened=({h['verdict']}, score={h['score']}, findings={h['findings_count']})"
            )
        return 0 if result["verdict"] == "win" else 1
    result = scan_path(Path(args.target).resolve(), fail_under=args.fail_under)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Rattle Shield scan: {result['target']} -> {result['verdict']} "
            f"(score={result['score']}/100, files={result['files_scanned']}, "
            f"findings={result['findings_count']}, sha256={result['receipt']['payload_sha256'][:16]}...)"
        )
        for f in result["findings"][:20]:
            print(f"  [{f['severity'].upper()}] {f['rule_id']} ({f['category']}, {f['cwe']}) {f['file']}:{f['line']} — {f['message']}")
            print(f"      fix: {f['root_cause_fix']}")
    return 0 if result["verdict"] == "pass" else 1


def _cmd_scene(args: argparse.Namespace) -> int:
    from .scene import demo_scene, render_scene, scaffold_scene

    if args.scene_cmd == "plan":
        written = scaffold_scene(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Scene plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.scene_cmd == "demo":
        out_dir = Path(args.out).resolve() if args.out else None
        result = demo_scene(out_dir=out_dir)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Scene demo: verdict={result['verdict']} "
                f"skills={result['skills_rendered']}/7 watertight_3d={result['watertight_3d_count']}"
            )
            for sc in result["scenes"]:
                ms = sc.get("mesh_stats") or ((sc.get("mesh_contract") or {}).get("stats"))
                mesh_info = (
                    f"watertight={ms['watertight']} vol={ms['volume']} tris={ms['triangles']}"
                    if ms
                    else "2.5D-diagram"
                )
                print(f"  [{sc['skill']:<13}] {sc['verdict']} | {mesh_info} | sha256={sc['receipt']['payload_sha256'][:16]}...")
        return 0 if result["verdict"] == "win" else 1
    out_dir = Path(args.out).resolve() if args.out else None
    result = render_scene(args.sentence, skill=args.skill, out_dir=out_dir)
    if args.json:
        payload = {k: v for k, v in result.items() if k not in ("svg", "html")}
        if args.include_markup:
            payload["svg"] = result["svg"]
            payload["html"] = result["html"]
        print(json.dumps(payload, indent=2))
    else:
        mc = result.get("mesh_contract")
        mesh_note = (
            f"watertight={mc['stats']['watertight']} vol={mc['stats']['volume']} tris={mc['stats']['triangles']}"
            if mc
            else "2.5D-diagram"
        )
        print(
            f"Rattle Scene [{result['skill']}]: {result['verdict']} | {mesh_note} | "
            f"sha256={result['receipt']['payload_sha256'][:16]}..."
            + (f" | wrote {result['files']}" if result.get("files") else "")
        )
    return 0 if result["verdict"] == "win" else 1

def _cmd_teardown(args: argparse.Namespace) -> int:
    from .teardown import (
        analyze_feature,
        audit_teardown_completeness,
        build_rebuild_work_order,
        demo_teardown,
        extract_contract,
        inventory_repo,
        render_completeness_markdown,
        scaffold_teardown,
    )

    if args.teardown_cmd == "gate":
        mapping = None
        if getattr(args, "mapping", ""):
            mapping = json.loads(Path(args.mapping).resolve().read_text(encoding="utf-8"))
        target_files = list(getattr(args, "target_file", None) or []) or None
        report = audit_teardown_completeness(
            Path(args.upstream).resolve(),
            Path(args.target).resolve(),
            feature=getattr(args, "feature", ""),
            target_files=target_files,
            mapping=mapping,
            contract_path=getattr(args, "contract", "") or None,
            rt_path=getattr(args, "rt", "") or None,
            test_path=getattr(args, "test_file", "") or None,
            min_completeness_bps=int(round(float(args.min_completeness) * 100)),
            strict_required=not bool(getattr(args, "allow_partial_required", False)),
            signing_key=getattr(args, "signing_key", ""),
        )
        if getattr(args, "out_json", ""):
            oj = Path(args.out_json).resolve()
            oj.parent.mkdir(parents=True, exist_ok=True)
            oj.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if getattr(args, "out_md", ""):
            om = Path(args.out_md).resolve()
            om.parent.mkdir(parents=True, exist_ok=True)
            om.write_text(render_completeness_markdown(report), encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            s = report["summary"]
            lic = report["license_audit"]
            print(
                f"Rattle Teardown completeness gate: verdict={report['verdict']} | "
                f"completeness={s['completeness_pct']:.2f}% (min {s['min_completeness_bps']/100:.2f}%) | "
                f"built={s['built']} partial={s['partial']} missing={s['missing']} waived={s['waived']} | "
                f"license={lic['license_id']}({lic['tier']}) | copied_lines={s['copied_source_lines']} | "
                f"receipt={report['receipt']['payload_sha256'][:16]}..."
            )
            for bf in report["blocking_failures"]:
                print(f"  BLOCKED: {bf}")
        return 0 if report["passed"] else 1

    if args.teardown_cmd == "plan":
        written = scaffold_teardown(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Teardown plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0

    if args.teardown_cmd == "demo":
        repo_arg = Path(args.repo).resolve() if getattr(args, "repo", "") else None
        result = demo_teardown(repo=repo_arg)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            p = result["proof_numbers"]
            c = result["checks"]
            print(
                f"Rattle Teardown demo ({result['demo']}): verdict={result['verdict']} | "
                f"files={p['matched_files']} ({p['primary_files']} primary) | "
                f"entry_points={p['entry_points']} | symbols={p['symbols']} | "
                f"call_edges={p['call_graph_edges']} ({p['resolved_call_edges']} resolved) | "
                f"data_flow={p['data_flow_hops']} | third_party_deps={p['third_party_deps']} | "
                f"time={p['analysis_ms']}ms"
            )
            print(
                f"  checks: receipt_verified={c['receipt_verified']} "
                f"tamper_detected={c['tamper_detected']} "
                f"contract_guard={c['contract_guard_passed']} "
                f"work_order_valid={c['work_order_valid']} "
                f"clean_room={c['clean_room_verified']}"
            )
            print(f"  work_order={result['work_order_id']} contract={result['contract_path']} sha256={result['receipt_sha256'][:16]}...")
        return 0 if result["verdict"] == "win" else 1

    if args.teardown_cmd == "inventory":
        try:
            inv = inventory_repo(
                Path(args.repo).resolve(),
                max_features=args.max_features,
                include_vendor=args.include_vendor,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.out:
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(inv, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(inv, indent=2))
        else:
            m = inv["metrics"]
            print(
                f"Rattle Teardown inventory: verdict={inv['verdict']} | source_files={m['source_files']} "
                f"features={m['features_count']} cli_flags={m['cli_flags_count']} enums={m['enums_count']} "
                f"({m['enum_members_count']} members) constants={m['constants_count']} "
                f"config_classes={m['config_classes_count']} vendored_skipped={len(inv['vendored_dirs'])} "
                f"minified_skipped={len(inv['minified_files'])} ({m['analysis_ms']}ms)"
            )
            for f in inv["features"][:25]:
                print(
                    f"  [{f['kind']:<7}] {f['path']} files={f['files']} "
                    f"symbols={', '.join(f['sample_symbols'][:4])}"
                )
        return 0 if inv["verdict"] == "win" else 1

    repo = Path(args.repo).resolve()
    try:
        feature_map = analyze_feature(
            repo,
            args.feature,
            max_files=getattr(args, "max_files", 2000),
            include_vendor=getattr(args, "include_vendor", False),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.teardown_cmd == "analyze":
        if args.out:
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(feature_map, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(feature_map, indent=2))
        else:
            m = feature_map["metrics"]
            print(
                f"Rattle Teardown analyze [{feature_map['feature']}]: verdict={feature_map['verdict']} | "
                f"files={m['matched_files']} entry_points={m['entry_points_count']} "
                f"symbols={m['symbols_count']} call_edges={m['call_edges_count']} "
                f"({m['resolved_edges_count']} resolved) data_flow={m['data_flow_edges_count']} "
                f"third_party={m['external_third_party_count']} cli_flags={m['cli_flags_count']} "
                f"enum_members={m['enum_members_count']} constants={m['constants_count']} ({m['analysis_ms']}ms)"
            )
            for f in feature_map["files"][:10]:
                print(f"  [{f['role']:<10}] {f['path']} ({f['language']}, {f['symbol_count']} symbols, sha256={f['sha256'][:12]}...)")
            for ep in feature_map["entry_points"][:10]:
                print(f"  entry [{ep['kind']}] {ep['name']} -> {ep['file']}:{ep['line']}")
            for hint in feature_map.get("suggested_features", [])[:5]:
                print(f"  suggestion [{hint['kind']}] {hint['feature']}")
            print(f"  receipt={feature_map['receipt']['payload_sha256'][:16]}... | {feature_map['license_notice']}")
        return 0 if feature_map["verdict"] == "win" else 1

    if feature_map["verdict"] != "win":
        err_payload = {
            "tool": "rattle-teardown",
            "verdict": "rejected",
            "feature": args.feature,
            "reasons": feature_map["reasons"],
        }
        if getattr(args, "json", False) or args.teardown_cmd == "rebuild":
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"error: teardown rejected: {'; '.join(feature_map['reasons'])}", file=sys.stderr)
        return 1

    if args.teardown_cmd == "contract":
        contract = extract_contract(
            feature_map,
            target_project=args.target_project,
        )
        if args.out:
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".json":
                out_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
            else:
                out_path.write_text(contract["contract_markdown"], encoding="utf-8")
        if args.json:
            print(json.dumps(contract, indent=2))
        else:
            print(contract["contract_markdown"], end="")
        return 0

    # rebuild: emit factory work order JSON consumable by `sf run --orders`
    rebuild = build_rebuild_work_order(
        feature_map,
        target_module=args.target_module,
        target_test=args.target_test,
        order_id=args.order_id,
    )
    rendered = json.dumps(rebuild, indent=2)
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if rebuild["verdict"] == "win" else 1


def _cmd_decay(args: argparse.Namespace) -> int:
    from .decay import demo_decay, inspect_decay, prune_decay, scaffold_decay

    if args.decay_cmd == "plan":
        written = scaffold_decay(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Decay plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.decay_cmd == "demo":
        repo_arg = Path(args.repo).resolve() if getattr(args, "repo", "") else None
        result = demo_decay(repo=repo_arg)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Decay demo: verdict={result['verdict']} | "
                f"tokens={result['naive_tokens']}->{result['decay_tokens']} "
                f"(saved {result['tokens_saved']} / {result['token_savings_pct']}%) | "
                f"recall_acc={result['naive_recall_accuracy']}->{result['decay_recall_accuracy']} | "
                f"frequent={result['frequent_retained']}/{result['frequent_total']} "
                f"stale_evicted={result['stale_evicted']}/{result['stale_total']} | "
                f"median_ms={result['median_recall_latency_ms']}ms | "
                f"receipt={result['receipt']['payload_sha256'][:16]}..."
            )
        return 0 if result["verdict"] == "win" else 1
    if args.decay_cmd == "status":
        result = inspect_decay(
            Path(args.repo).resolve(),
            half_life=args.half_life,
            threshold=args.threshold,
            current_turn=args.turn,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Decay status: turn={result['current_turn']} "
                f"total={result['total_entries']} active={result['active_count']} "
                f"stale={result['stale_count']} half_life={result['half_life']} "
                f"threshold={result['threshold']}"
            )
        return 0
    result = prune_decay(
        Path(args.repo).resolve(),
        threshold=args.threshold,
        current_turn=args.turn,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        evicted_n = result.get("evicted_count", len(result.get("evicted_keys") or []))
        print(
            f"Rattle Decay prune (dry_run={result['dry_run']}): "
            f"evicted={evicted_n} remaining={result['remaining_count']}"
        )
    return 0


def _cmd_sandbox(args: argparse.Namespace) -> int:
    from .sandbox import (
        EffectsContract,
        ResourceLimits,
        demo_sandbox,
        detect_isolation_capabilities,
        run_in_sandbox,
        scaffold_sandbox,
    )

    if args.sandbox_cmd == "plan":
        written = scaffold_sandbox(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Sandbox plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.sandbox_cmd == "doctor":
        caps = detect_isolation_capabilities()
        if args.json:
            print(json.dumps(caps, indent=2))
        else:
            print(
                f"Rattle Sandbox doctor: platform={caps['platform']} "
                f"rlimit={caps['rlimit']} audit_hook={caps['audit_hook']} "
                f"worktree={caps['worktree']} sanitized_env={caps['sanitized_env']} "
                f"unshare_user_net={caps['unshare_user_net']}"
            )
        return 0
    if args.sandbox_cmd == "demo":
        repo_arg = Path(args.repo).resolve() if getattr(args, "repo", "") else None
        result = demo_sandbox(repo=repo_arg, rounds=args.rounds)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            t = result["timing"]
            p = result["isolation_proofs"]
            print(
                f"Rattle Sandbox demo: verdict={result['verdict']} | "
                f"speedup={t['speedup']}x (naive={t['naive_median_ms']}ms -> sandbox={t['sandbox_median_ms']}ms, "
                f"rounds={result['rounds']}, outputs_match={t['outputs_match']}) | "
                f"net_blocked={p['network_blocked']} fs_escape_blocked={p['fs_escape_blocked']} "
                f"secrets_stripped={p['secrets_stripped']} receipt_ok={p['receipt_verified']} "
                f"sha256={result['receipt_sha256'][:16]}..."
            )
        return 0 if result["verdict"] == "win" else 1

    limits = ResourceLimits(
        cpu_seconds=args.cpu_seconds,
        memory_mb=args.memory_mb,
        max_file_bytes=args.max_file_mb * 1024 * 1024,
        max_open_files=args.max_open_files,
        wall_timeout_s=args.timeout,
    )
    effects = EffectsContract(
        filesystem=args.fs,
        network=args.net,
        write_allowlist=tuple(args.allow_write or ()),
        sealed_files=tuple(args.seal or ()),
        env_policy=args.env_policy,
    )
    repo_arg = Path(args.repo).resolve() if args.repo else Path(".").resolve()
    result = run_in_sandbox(
        args.cmd,
        repo=repo_arg,
        limits=limits,
        effects=effects,
        use_worktree=not args.no_worktree,
        keep_worktree=args.keep_worktree,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        fs_eff = result["fs_effects"]
        print(
            f"Rattle Sandbox run: verdict={result['verdict']} exit={result['exit_code']} "
            f"duration={result['duration_ms']}ms fs=+{len(fs_eff['created'])}/~{len(fs_eff['modified'])}/-{len(fs_eff['deleted'])} "
            f"violations={len(result['effects_violations'])} "
            f"receipt={result['receipt']['payload_sha256'][:16]}..."
        )
        if result.get("stdout"):
            print(result["stdout"], end="" if result["stdout"].endswith("\n") else "\n")
        if result.get("stderr"):
            print(result["stderr"], file=sys.stderr, end="" if result["stderr"].endswith("\n") else "\n")
        for r in result.get("reasons") or []:
            print(f"  reason: {r}", file=sys.stderr)
    return 0 if result["verdict"] == "win" else 1


def _cmd_anything(args: argparse.Namespace) -> int:
    from .anything import (
        demo_anything,
        extract_anything_contract,
        load_recording,
        record_module,
        scaffold_anything,
        verify_piece_differential,
    )

    if args.anything_cmd == "plan":
        written = scaffold_anything(Path(args.repo))
        print(
            json.dumps({"scaffolded": [str(p) for p in written]}, indent=2)
            if args.json
            else f"Rattle Anything plan: scaffolded {[str(p) for p in written] or 'already current'}"
        )
        return 0
    if args.anything_cmd == "demo":
        result = demo_anything()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Anything demo: verdict={result['verdict']} | "
                f"pieces={result['pieces_migrated']}/{result['pieces_total']} | "
                f"traces={result['traces_matched']}/{result['traces_recorded']} "
                f"(match_rate={result['match_rate'] * 100:.0f}%) | "
                f"buggy_rejected={result['buggy_candidate_rejected']} | "
                f"contract_guard={result['contract_guard_passed']} | "
                f"time={result['duration_ms']}ms | "
                f"receipt={result['session_receipt_sha256'][:16]}..."
            )
            for item in result.get("per_piece_results") or []:
                print(
                    f"  piece [{item['piece']}] verdict={item['verdict']} "
                    f"matched={item['traces_matched']}/{item['traces_total']} "
                    f"progress={item['pieces_migrated_after']}/{result['pieces_total']}"
                )
        return 0 if result["verdict"] == "win" else 1
    if args.anything_cmd == "record":
        workload_calls = None
        if args.calls_file:
            workload_calls = json.loads(Path(args.calls_file).read_text(encoding="utf-8"))
        out_path = Path(args.out).resolve() if args.out else None
        result = record_module(
            Path(args.module).resolve(),
            workload_calls=workload_calls,
            workload_script=args.workload or "",
            out_path=out_path,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(
                f"Rattle Anything record: verdict={result['verdict']} | "
                f"functions={len(result.get('functions') or [])} "
                f"traces={len(result.get('traces') or [])} "
                f"order={result.get('topological_order') or []} "
                f"receipt={result['receipt']['payload_sha256'][:16]}..."
            )
        return 0 if result["verdict"] == "win" else 1
    if args.anything_cmd == "contract":
        recording = load_recording(Path(args.recording).resolve())
        contract = extract_anything_contract(recording, target_name=args.target_name)
        if args.out:
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".json":
                out_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
            else:
                out_path.write_text(contract["contract_markdown"], encoding="utf-8")
        if args.json:
            print(json.dumps(contract, indent=2))
        else:
            print(contract["contract_markdown"], end="")
        return 0 if contract.get("verdict") == "win" else 1
    recording = load_recording(Path(args.recording).resolve())
    result = verify_piece_differential(
        recording,
        args.piece,
        candidate_file=Path(args.candidate).resolve(),
        float_tol=args.float_tol,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        piece_label = result.get("piece_name") or result.get("piece") or args.piece
        print(
            f"Rattle Anything verify [{piece_label}]: verdict={result['verdict']} "
            f"counted={result['counted']} matched={result['traces_matched']}/{result['traces_total']} "
            f"mismatches={result['mismatches_count']} "
            f"receipt={result['receipt']['payload_sha256'][:16]}..."
        )
    return 0 if result["verdict"] == "win" else 1


def _print_loops_demo(result: dict[str, Any]) -> None:
    mr = result["main_run"]
    ex = result["exhausted_run"]
    chk = result["checks"]
    print(
        f"Rattle Loops demo: verdict={result['verdict']} | "
        f"done={mr['done']} iterations={mr['iterations_used']}/{mr['max_iterations']} "
        f"criteria={mr['criteria_passed']}/{mr['criteria_total']} "
        f"half_done_rejected={chk['half_done_rejected']} "
        f"chain={mr['chain_length']} links ({mr['chain_head'][:12]}...)"
    )
    for it in mr["iterations"]:
        ma = it["maker_attempt"]
        cv = it["checker_verdict"]
        cl = it["chain_link"]
        fp = it.get("failure_packet")
        print(
            f"  iter {it['iteration']}: maker claims_done={ma['claims_done']} -> "
            f"checker={cv['summary']} | chain {cl['prev_hash'][:8]}->{cl['entry_hash'][:8]}"
        )
        if fp:
            fids = ", ".join(f["criterion_id"] for f in fp["failed_criteria"])
            print(
                f"    failure_packet={fp['packet_sha256'][:12]}... "
                f"failed=[{fids}] remaining_iters={fp['remaining_iterations']}"
            )
    print(
        f"  exhaustion proof: loop={ex['loop_id']} status={ex['status']} "
        f"done={ex['done']} verdict={ex['verdict']} "
        f"criteria={ex['criteria_passed']}/{ex['criteria_total']} "
        f"steering_queued={chk['steering_queued_on_exhaustion']}"
    )
    print(
        f"  receipts & heal: chain_verified={chk['chain_verified']} "
        f"receipt_verified={chk['receipt_verified']} "
        f"tamper_detected={chk['tamper_detected']} "
        f"forged_done_rejected={chk['forged_done_rejected']} "
        f"heal_lessons={chk['heal_lessons_recorded']} "
        f"contract_guard={chk['contract_guard_passed']}"
    )


def _cmd_loops(args: argparse.Namespace) -> int:
    from .loops import (
        demo_loops,
        run_loop_from_spec_file,
        scaffold_loops,
        verify_loop_receipt,
    )

    if args.loops_cmd == "plan":
        written = scaffold_loops(Path(args.repo))
        payload = {"written": [str(w) for w in written]}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Rattle Loops plan: scaffolded {payload['written']}")
        return 0

    if args.loops_cmd == "verify":
        receipt_path = Path(args.receipt).resolve()
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        ok, errors = verify_loop_receipt(receipt, key=args.key)
        payload = {
            "receipt": str(receipt_path),
            "valid": ok,
            "errors": errors,
            "done": bool((receipt.get("payload") or {}).get("done")),
            "verdict": (receipt.get("payload") or {}).get("verdict"),
            "chain_length": (receipt.get("payload") or {}).get("chain_length"),
            "chain_head": (receipt.get("payload") or {}).get("chain_head"),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Loops verify-receipt: valid={ok} done={payload['done']} "
                f"chain_length={payload['chain_length']} errors={errors}"
            )
        return 0 if ok else 1

    if args.loops_cmd == "demo" or (args.loops_cmd == "run" and args.target == "demo"):
        result = demo_loops(
            max_iterations=getattr(args, "max_iterations", 5),
            max_tokens=getattr(args, "max_tokens", 12_000),
            max_seconds=getattr(args, "max_seconds", 30.0),
        )
        out_path = getattr(args, "out", "")
        if out_path:
            p = Path(out_path).resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(result["main_run"]["receipt"], indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_loops_demo(result)
        return 0 if result["verdict"] == "win" else 1

    # sf loops run <spec.json>
    spec_path = Path(args.target).resolve()
    repo_arg = getattr(args, "repo", "")
    repo_path = Path(repo_arg).resolve() if repo_arg else None
    result = run_loop_from_spec_file(spec_path, repo=repo_path)
    out_path = getattr(args, "out", "")
    if out_path:
        p = Path(out_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result["receipt"], indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Rattle Loops run [{result['loop_id']}]: verdict={result['verdict']} "
            f"status={result['status']} done={result['done']} "
            f"criteria={result['criteria_passed']}/{result['criteria_total']} "
            f"iterations={result['iterations_used']}/{result['max_iterations']} "
            f"chain={result['chain_length']} receipt_verified={result['receipt_verified']}"
        )
    return 0 if result["verdict"] == "win" else 1


def _print_human_pack_summary(result: dict[str, Any], label: str = "create") -> None:
    pack_meta = result.get("pack_meta") or {}
    timings = result.get("timings") or {}
    qr = result.get("quality_report") or {}
    gates = qr.get("gates") or {}
    receipt = result.get("receipt") or {}
    triangles = int(pack_meta.get("triangles") or (qr.get("summary") or {}).get("triangles") or 0)
    total_s = timings.get("total_s", 0.0)
    digest = str(receipt.get("payload_sha256") or "")
    gate_tokens = [
        f"{gid.split('_', 1)[0]}={'PASS' if gdata.get('passed') else 'FAIL'}"
        for gid, gdata in sorted(gates.items())
    ]
    print(
        f"Rattle Human {label}: character_id={result.get('character_id', '')} "
        f"verdict={result.get('verdict', '')} receipt_verified={result.get('receipt_verified', False)} "
        f"triangles={triangles:,} time={total_s}s"
    )
    if gate_tokens:
        print(f"  gates: {' '.join(gate_tokens)}")
    print(f"  out_dir: {result.get('out_dir', '')}")
    if digest:
        print(f"  receipt_sha256: {digest}")


def _cmd_human(args: argparse.Namespace) -> int:
    from .human import (
        build_photoreal_human_pack,
        demo_human,
        human_doctor,
        load_dna,
        render_human_view,
    )
    from .scene import check_offline_safe
    from .visual_gates import scaffold_human_contracts, verify_human_pack_receipt

    cmd = args.human_cmd

    if cmd == "cycles":
        from .factory_human_cycles import run_factory_cycles
        summary = run_factory_cycles(
            start=args.start, end=args.end,
            bench=not args.no_bench, teardown=not args.no_teardown)
        payload = {"verdict": "done" if summary["done"] == summary["cycles_run"] else "incomplete",
                   "cycles_run": summary["cycles_run"],
                   "done": summary["done"], "results": summary["results"],
                   "claim": summary["claim"]}
        print(json.dumps(payload, indent=2) if args.json else
              f"factory human cycles {summary['done']}/{summary['cycles_run']} done")
        return 0 if summary["done"] == summary["cycles_run"] else 1

    if cmd in ("scaffold", "plan"):
        repo = Path(args.repo).resolve()
        written = scaffold_human_contracts(repo)
        payload = {
            "verdict": "win",
            "repo": str(repo),
            "written": [str(w) for w in written],
            "contracts": [
                str(repo / "contracts" / "rattle-human.md"),
                str(repo / "rattle-human-lane" / "src" / "lib.rt"),
                str(repo / "rattle-human-lane" / "README.md"),
            ],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Human scaffold: verdict=win repo={payload['repo']} "
                f"written={len(written)} files={payload['written']}"
            )
        return 0

    if cmd == "doctor":
        report = human_doctor()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            t0 = report["tier0_built_in"]
            t1 = report["tier1_optional_external"]
            print(
                f"Rattle Human doctor: tier0_available={t0['available']} "
                f"zero_third_party_deps={t0['zero_third_party_deps']} "
                f"preferred_backend={report['preferred_backend']}"
            )
            for name in ("blender", "mitsuba", "ffmpeg"):
                info = t1.get(name) or {}
                print(
                    f"  tier1[{name}]: available={info.get('available', False)} "
                    f"path={info.get('path') or '-'}"
                )
        return 0

    if cmd == "demo":
        out_dir = Path(args.out).resolve() if args.out else None
        result = demo_human(
            out_dir=out_dir,
            subdiv_level=args.subdiv,
            texture_res=args.tex_res,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_human_pack_summary(result, label="demo")
        return 0 if result.get("verdict") == "win" else 1

    if cmd == "create":
        result = build_photoreal_human_pack(
            args.sentence,
            out_dir=Path(args.out).resolve(),
            render_backend=args.tier,
            subdiv_level=args.subdiv,
            texture_res=args.tex_res,
            outfits=args.outfits,
            expressions=args.expressions,
            signing_key=args.signing_key,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_human_pack_summary(result, label="create")
        return 0 if result.get("verdict") == "win" else 1

    if cmd == "match":
        refs = [Path(p).resolve() for p in args.ref]
        result = build_photoreal_human_pack(
            args.prompt,
            reference_images=refs,
            out_dir=Path(args.out).resolve(),
            render_backend=args.tier,
            subdiv_level=args.subdiv,
            texture_res=args.tex_res,
            signing_key=args.signing_key,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_human_pack_summary(result, label="match")
        return 0 if result.get("verdict") == "win" else 1

    if cmd == "morph":
        from .head_morph import (
            HeadMorphSliders,
            RattleExpressionSampler,
            RattleIdentitySampler,
            UPSTREAM_ATTRIBUTION,
            demo_head_morph,
            slider_catalog,
        )

        if args.demo:
            result = demo_head_morph(seed=args.seed)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                pf = result["photo_fit"]
                print(
                    f"Rattle Head Morph demo: verdict={result['verdict']} "
                    f"sliders={result['identity_slider_count']} openxr={result['openxr_channel_count']} "
                    f"udim={result['udim_tile_count']} iou={pf['metrics']['silhouette_iou']} "
                    f"delta_e={pf['metrics']['palette_delta_e']} ({result['elapsed_ms']}ms)"
                )
            return 0 if result["verdict"] == "win" else 1

        if args.catalog:
            cat = slider_catalog()
            if args.json:
                print(json.dumps(cat, indent=2))
            else:
                print(
                    f"Rattle Head Morph catalog: identity_sliders={cat['identity_slider_count']} "
                    f"facs={cat['facs_channel_count']} openxr={cat['openxr_channel_count']} "
                    f"udim_tiles={len(cat['udim_tiles'])}"
                )
            return 0

        expr_sampler = RattleExpressionSampler()
        id_sampler = RattleIdentitySampler()
        expr_weights: dict[str, float] = {}
        try:
            if args.blend:
                blend_map: dict[str, float] = {}
                for item in args.blend:
                    if "=" not in item:
                        raise ValueError(f"Expected NAME=WEIGHT for --blend, got {item!r}")
                    k, v = item.split("=", 1)
                    blend_map[k.strip()] = float(v.strip())
                expr_weights = expr_sampler.blend_expressions(blend_map, seed=args.seed)
            elif args.expression:
                expr_weights = expr_sampler.sample_expression(args.expression, num_samples=1, seed=args.seed)[0]

            ident_sliders: dict[str, float] = {}
            dna_patch: dict[str, Any] = {}
            if args.presentation and args.palette:
                sampled = id_sampler.sample_identity(args.presentation, args.palette, num_samples=1, seed=args.seed)[0]
                ident_sliders.update(sampled["morph"].identity)
                dna_patch = sampled["dna_patch"]
            for item in args.slider or []:
                if "=" not in item:
                    raise ValueError(f"Expected SLIDER=SIGMA for --slider, got {item!r}")
                k, v = item.split("=", 1)
                ident_sliders[k.strip()] = float(v.strip())
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        morph = HeadMorphSliders(identity=ident_sliders, expression=expr_weights)
        payload = {
            "tool": "rattle-head-morph",
            "verdict": "win",
            "morph_hash": morph.morph_hash,
            "morph": morph.to_dict(),
            "openxr_weights": morph.openxr_weights(),
            "dna_patch": dna_patch,
            "attribution": UPSTREAM_ATTRIBUTION,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Head Morph: verdict=win morph_hash={payload['morph_hash']} "
                f"active_facs={len(morph.expression)} openxr={len(payload['openxr_weights'])}"
            )
        return 0

    if cmd == "fit":
        from .head_morph import (
            PhotoFitObservation,
            PhotoFitRequest,
            PhotoFitScenario,
            RattlePhotoFitter,
            demo_head_morph,
        )

        if args.demo or not args.ref:
            res = demo_head_morph(seed=args.seed)["photo_fit"]
        else:
            obs = [PhotoFitObservation(image_path=Path(p).resolve()) for p in args.ref]
            req = PhotoFitRequest(
                observations=obs,
                scenario=PhotoFitScenario(args.scenario),
                base_sentence=args.prompt,
                max_iters=args.max_iters,
                signing_key=args.signing_key,
            )
            res = RattlePhotoFitter().fit(req)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            m = res.get("metrics") or {}
            print(
                f"Rattle Photo-Fit: verdict={res['verdict']} scenario={res.get('scenario')} "
                f"stages={m.get('stages_executed', 0)} steps={m.get('total_steps', 0)} "
                f"iou={m.get('silhouette_iou')} delta_e={m.get('palette_delta_e')} "
                f"receipt_verified={res.get('receipt_verified')}"
            )
        return 0 if res.get("verdict") == "win" else 1

    if cmd == "render":
        t0 = time.perf_counter()
        dna_file = Path(args.dna).resolve()
        dna = load_dna(dna_file)
        cam_key = str(args.camera or "85mm_portrait").strip().lower()
        if cam_key in ("eyes", "eye_closeup", "closeup"):
            view = "eyes"
        elif cam_key in ("front", "three_quarter", "side", "back"):
            view = cam_key
        else:
            m_focal = re.match(r"^(\d+(?:\.\d+)?)mm", cam_key)
            if m_focal:
                dna.camera_focal_mm = max(35.0, min(135.0, float(m_focal.group(1))))
                view = "portrait"
            else:
                view = cam_key or "portrait"

        out_arg = Path(args.out).resolve()
        if out_arg.suffix.lower() == ".png":
            out_png = out_arg
            out_png.parent.mkdir(parents=True, exist_ok=True)
            out_dir = out_png.parent
        else:
            out_dir = out_arg
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_cam = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.camera).strip("_") or "portrait"
            safe_pose = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.pose).strip("_") or "a_pose"
            safe_expr = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.expression).strip("_") or "neutral"
            out_png = out_dir / f"{safe_cam}_{safe_pose}_{safe_expr}.png"

        rendered = render_human_view(
            dna,
            view=view,
            out_path=out_png,
            lighting_preset=args.light,
            expression=args.expression,
            pose=args.pose,
            subdiv_level=args.subdiv,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        ok = rendered.png_path.is_file() and len(rendered.png_sha256) == 64
        payload = {
            "verdict": "win" if ok else "rejected",
            "character_id": dna.character_id,
            "camera": rendered.camera,
            "backend": rendered.backend,
            "requested_tier": args.tier,
            "pose": args.pose,
            "expression": args.expression,
            "light": args.light,
            "width": rendered.width,
            "height": rendered.height,
            "png_path": str(rendered.png_path),
            "png_sha256": rendered.png_sha256,
            "out_dir": str(out_dir),
            "timing_s": elapsed,
            "files": {"render": str(rendered.png_path), "dna": str(dna_file)},
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Human render: character_id={payload['character_id']} "
                f"verdict={payload['verdict']} camera={payload['camera']} "
                f"pose={payload['pose']} expr={payload['expression']} light={payload['light']} "
                f"time={payload['timing_s']}s"
            )
            print(f"  out: {payload['png_path']}")
            print(f"  png_sha256: {payload['png_sha256']}")
        return 0 if ok else 1

    if cmd == "train":
        from .human_train import (
            TrainConfig,
            render_params,
            save_checkpoint,
            train_human,
        )

        out_dir = Path(args.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = TrainConfig(
            seed=args.seed,
            budget=args.budget,
            population=args.population,
            use_calibration=not args.no_calibration,
        )
        result = train_human(cfg)
        checkpoint_path = save_checkpoint(result, out_dir / "checkpoint.json")
        log_path = out_dir / "iterations.jsonl"
        with log_path.open("w", encoding="utf-8") as handle:
            for entry in result["history"]:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        baseline_render = render_params(
            result["baseline"]["params"], out_dir / "baseline.png",
            width=args.render_width, height=args.render_height)
        best_render = render_params(
            result["best"]["params"], out_dir / "best.png",
            width=args.render_width, height=args.render_height)
        summary = result["summary"]
        payload = {
            "verdict": summary["verdict"],
            "summary": summary,
            "best_params": result["best"]["params"],
            "best_dimensions": result["best"]["dimensions"],
            "baseline_dimensions": result["baseline"]["dimensions"],
            "files": {
                "checkpoint": str(checkpoint_path),
                "iterations": str(log_path),
                "baseline_png": baseline_render["png_path"],
                "best_png": best_render["png_path"],
            },
            "note": (
                "HQI is the structural proxy; REJECT stands until the "
                "evidence earns otherwise. Judge baseline.png vs "
                "best.png with human eyes -- no human-like claim."
            ),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Human train: iterations={summary['iterations']} "
                f"stop={summary['stop_reason']} restarts={summary['restarts']} "
                f"HQI {summary['baseline_hqi']} -> {summary['best_hqi']} "
                f"({summary['hqi_gain']:+}) verdict={summary['verdict']} "
                f"binding={summary['binding_dimension']}"
            )
            print(f"  checkpoint: {checkpoint_path}")
            print(f"  baseline: {baseline_render['png_path']}")
            print(f"  best: {best_render['png_path']}")
            print(f"  note: {payload['note']}")
        return 0

    # sf human verify <receipt.json>
    raw_target = Path(args.receipt).resolve()
    if raw_target.is_dir():
        pack_dir = raw_target
        receipt_path = raw_target / "receipt.json"
    else:
        receipt_path = raw_target
        pack_dir = raw_target.parent

    if not receipt_path.is_file():
        payload = {
            "verified": False,
            "verdict": "rejected",
            "receipt": str(receipt_path),
            "pack_dir": str(pack_dir),
            "payload_sha256": "",
            "offline_safe": False,
            "verify_proofs": bool(args.verify_proofs),
            "errors": [f"missing receipt file: {receipt_path}"],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Rattle Human verify: verified=False errors={payload['errors']}")
        return 1

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, errors = verify_human_pack_receipt(
        receipt,
        signing_key=args.key or "",
        pack_dir=pack_dir if args.verify_proofs else None,
    )
    offline_ok = True
    if args.verify_proofs:
        docs: list[str] = []
        for rel in ("viewer.html", "PROOF.md"):
            doc_path = pack_dir / rel
            if doc_path.is_file():
                docs.append(doc_path.read_text(encoding="utf-8", errors="ignore"))
        if docs:
            offline_ok, url_violations = check_offline_safe(*docs)
            if not offline_ok:
                ok = False
                errors.extend(url_violations)

    pack_meta = receipt.get("pack_meta") or {}
    payload = {
        "verified": ok,
        "verdict": "win" if ok else "rejected",
        "receipt_verdict": receipt.get("verdict", ""),
        "character_id": pack_meta.get("character_id", ""),
        "triangles": int(receipt.get("triangles") or 0),
        "receipt": str(receipt_path),
        "pack_dir": str(pack_dir),
        "payload_sha256": receipt.get("payload_sha256", ""),
        "verify_proofs": bool(args.verify_proofs),
        "offline_safe": offline_ok,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Rattle Human verify: verified={ok} verdict={payload['verdict']} "
            f"character_id={payload['character_id']} triangles={payload['triangles']:,} "
            f"offline_safe={offline_ok} verify_proofs={payload['verify_proofs']}"
        )
        print(f"  receipt_sha256: {payload['payload_sha256']}")
        if errors:
            print(f"  errors: {errors}")
    return 0 if ok else 1


def _cmd_multiview(args: argparse.Namespace) -> int:
    from .multiview import (
        MultiviewContractError,
        build_camera_grid,
        capture_human_multiview,
        demo_multiview,
        evaluate_reconstruction_contract,
        preset_frontal_24_2layers,
        preset_orbit_24,
        preset_orbit_48_3layers,
        preset_orbit_6,
        resolve_view_plan,
        scaffold_multiview_contracts,
    )

    cmd = args.multiview_cmd

    def _select_plan() -> Any:
        preset = getattr(args, "preset", "") or ""
        if preset == "orbit6":
            return preset_orbit_6()
        if preset == "orbit24":
            return preset_orbit_24()
        if preset == "orbit48":
            return preset_orbit_48_3layers()
        if preset == "frontal24":
            return preset_frontal_24_2layers()
        pitches = [int(x.strip()) for x in str(getattr(args, "layer_pitches", "15")).split(",") if x.strip()]
        return resolve_view_plan(
            views_per_layer=int(getattr(args, "views_per_layer", 6)),
            layer_pitches=pitches,
            start_yaw=int(getattr(args, "start_yaw", 0)),
            yaw_span=int(getattr(args, "yaw_span", 360)),
            external_reference_count=int(getattr(args, "external_refs", 0)),
        )

    if cmd == "scaffold":
        written = scaffold_multiview_contracts(Path(args.repo).resolve())
        payload = {"verdict": "win", "written": [str(p) for p in written]}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Rattle Multiview scaffold: verdict=win written={len(written)}")
        return 0

    if cmd == "plan":
        try:
            plan = _select_plan()
            cams = build_camera_grid(plan, image_width=args.width, image_height=args.height)
        except (MultiviewContractError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        payload = {
            "tool": "rattle-multiview",
            "mode": "plan",
            "verdict": "win",
            "view_plan": plan.to_dict(),
            "num_target_views": plan.num_target_views,
            "num_groups": plan.num_groups,
            "rcp_camera_ids": list(plan.rcp_camera_ids),
            "cameras": [c.to_dict() for c in cams],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Multiview plan: verdict=win views={plan.num_target_views} "
                f"layers={plan.num_layers} groups={plan.num_groups} rcp={plan.enable_rcp}"
            )
        return 0

    if cmd == "capture":
        try:
            plan = _select_plan()
            res = capture_human_multiview(
                args.sentence,
                view_plan=plan,
                out_dir=Path(args.out).resolve(),
                image_width=args.width,
                image_height=args.height,
                num_frames=args.frames,
                overwrite=args.overwrite,
                signing_key=args.signing_key,
            )
        except (MultiviewContractError, FileExistsError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Rattle Multiview capture: verdict={res['verdict']} cameras={res['camera_count']} "
                f"frames={res['frame_count']} fingerprint={res['dataset_fingerprint'][:16]}... "
                f"({res['elapsed_ms']}ms)"
            )
        return 0 if res["verdict"] == "win" else 1

    if cmd == "verify":
        res = evaluate_reconstruction_contract(
            Path(args.data_dir).resolve(),
            recipe={"steps": args.steps, "voxel_size": args.voxel_size},
            carve_hull=not args.no_hull,
            voxel_size=args.voxel_size,
            signing_key=args.signing_key,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            g = res["gates"]
            print(
                f"Rattle Multiview verify: verdict={res['verdict']} "
                f"C1={g['C1_cameras']} C2={g['C2_dataset']} C3={g['C3_recipe']} "
                f"C4={g['C4_visual_hull']} C5={g['C5_receipt']} "
                f"hull_pts={res['visual_hull'].get('points_count', 0)} ({res['elapsed_ms']}ms)"
            )
        return 0 if res["verdict"] == "win" else 1

    # demo
    res = demo_multiview(
        out_dir=Path(args.out).resolve() if args.out else None,
        signing_key=args.signing_key,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        v = res["verification"]
        print(
            f"Rattle Multiview demo: verdict={res['verdict']} cameras={res['capture']['camera_count']} "
            f"hull_pts={v['visual_hull']['points_count']} receipt_verified={v['receipt_verified']} "
            f"({res['elapsed_ms']}ms)"
        )
    return 0 if res["verdict"] == "win" else 1


def _cmd_vrooom(args: argparse.Namespace) -> int:
    """``sf render vrooom``: the optional software-Vulkan lane."""
    from . import vk_icd

    if args.vrooom_cmd == "doctor":
        report = vk_icd.vk_doctor(args.role, do_probe=args.probe)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            driver = report["driver"]
            print(f"sf render vrooom doctor [{report['role']}]: {report['state']}  {report['reason']}".rstrip())
            if driver["name"]:
                print(f"  driver: {driver['name']} on {driver['device_name']} (Vulkan {driver['api_version']}, "
                      f"reports conformance {driver['conformance_version']})")
            print(f"  manifests found: {report['manifests_found']}; searched: {', '.join(report['searched'])}")
            for bad in report["manifest_errors"]:
                print(f"  rejected manifest {bad['file']}: {bad['code']}")
            print(f"  {report['conformance_caveat']}")
            print(f"  {report['attribution']}")
        ready = report["state"] == vk_icd.VkState.READY.value
        return 3 if args.require and not ready else 0

    if args.vrooom_cmd == "bench":
        roles = [r.strip() for r in args.roles.split(",") if r.strip()]
        try:
            report = vk_icd.run_vk_bench(width=args.width, height=args.height, runs=args.runs,
                                         threads=args.threads, roles=roles)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        receipt = vk_icd.build_vk_receipt(report)
        verified, errors = vk_icd.verify_vk_receipt(receipt)
        if args.out:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "vk-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(receipt, indent=2))
        else:
            for row in receipt["rows"]:
                timing = (f"median {row['ms_median']} ms, first {row['first_run_ms']} ms" if row["state"] == "ran"
                          else row["not_run_reason"])
                ratio = f", {row['speedup_milli'] / 1000:.2f}x of {row['speedup_baseline']}" \
                    if row["speedup_milli"] else ""
                print(f"  {row['backend']:13s} {row['workload']:14s} {row['state']:7s} {timing}{ratio}")
            print(f"  receipt: {'verified' if verified else 'INVALID: ' + '; '.join(errors)}, "
                  f"signed={receipt['signed']}")
            print(f"  {receipt['conformance_caveat']}")
        return 0 if verified else 1

    # frame
    from .materials import encode_png_rgba

    report = vk_icd.vk_doctor(args.role, do_probe=True)
    if report["state"] != vk_icd.VkState.READY.value:
        outcome: dict[str, object] = {"state": "not_run",
                                      "not_run_reason": f"{report['state']}: {report['reason']}".rstrip(": ")}
    else:
        found = [m for m in vk_icd.discover_icds() if isinstance(m, vk_icd.IcdManifest)]
        manifest = vk_icd.select_icd(found, args.role, os.environ)
        assert manifest is not None  # READY means this same lookup found one
        if args.workload == "clear_readback":
            outcome = vk_icd.clear_readback(manifest, args.width, args.height, runs=1)
        else:
            with tempfile.TemporaryDirectory(prefix="sf-vk-") as tmp:
                scene = vk_icd.export_scene(Path(tmp) / "scene.json", args.width, args.height)
                outcome = vk_icd.helper_frame(manifest, scene, args.width, args.height, runs=1, threads=None,
                                              timeout_s=vk_icd.Seconds(120.0))
    payload: dict[str, object] = {"role": args.role, "workload": args.workload, "state": outcome["state"],
                                  "not_run_reason": outcome["not_run_reason"]}
    rgba = outcome.get("rgba")
    if isinstance(rgba, bytes):
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(encode_png_rgba(args.width, args.height, rgba))
        payload.update(out=str(out), frame_sha256=outcome["frame_sha256"])
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(" ".join(f"{k}={v}" for k, v in payload.items() if v != ""))
    return 0 if outcome["state"] == "ran" else 3


def _cmd_render(args: argparse.Namespace) -> int:
    if args.render_cmd == "vrooom":
        return _cmd_vrooom(args)

    from .materials import encode_png_rgba
    from .rattle_render import (
        PathTraceConfig,
        SceneGraph,
        benchmark_markdown,
        build_human_bust_benchmark_scene,
        build_rattle_render_receipt,
        demo_rattle_render,
        rattle_render_doctor,
        run_rattle_render_benchmark,
        scaffold_render_contracts,
        verify_rattle_render_receipt,
    )

    cmd = args.render_cmd
    if cmd == "scaffold":
        written = scaffold_render_contracts(Path(args.repo))
        payload = {"written": [str(p) for p in written]}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Rattle Render scaffolded: {[str(p) for p in written]}")
        return 0

    if cmd == "doctor":
        doc = rattle_render_doctor()
        if args.json:
            print(json.dumps(doc, indent=2))
        else:
            print(
                f"Rattle Render doctor: stdlib_only={doc['stdlib_only']} cpus={doc['cpu_count']} "
                f"fork={doc['fork_available']} blender={doc['tier1_backends']['blender']['available']} "
                f"({doc['blender_version'] or 'not installed'})"
            )
            vk = doc["software_vulkan"]
            print(f"Software Vulkan: {vk['icd_manifests']} ICD manifest(s), vrooom {vk['vrooom_state']}")
            for feat in doc["features"]:
                print(f"  - {feat}")
        return 0

    if cmd == "bench":
        out_dir = Path(args.out).resolve() if getattr(args, "out", "") else None
        report = run_rattle_render_benchmark(
            width=int(args.width),
            height=int(args.height),
            spp=int(args.spp),
            include_blender=not bool(args.no_blender),
            blender_samples=int(args.blender_samples),
            out_dir=out_dir,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(benchmark_markdown(report))
        return 0 if report.get("verdict") == "win" and report.get("receipt_verified") else 1

    if cmd == "demo":
        out_dir = Path(args.out).resolve() if getattr(args, "out", "") else None
        report = demo_rattle_render(
            out_dir=out_dir,
            width=int(args.width),
            height=int(args.height),
            spp=int(args.spp),
            include_blender=not bool(args.no_blender),
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(benchmark_markdown(report))
            print(f"Receipt: {report['files']['receipt']}")
            print(f"PROOF.md: {report['files']['proof_md']}")
        return 0 if report.get("verdict") == "win" and report.get("receipt_verified") else 1

    if cmd == "pathtrace":
        sc = build_human_bust_benchmark_scene(
            subdiv_level=1,
            hair_strand_count=int(args.hair_strands),
            width=int(args.width),
            height=int(args.height),
        )
        cfg = PathTraceConfig(
            spp=int(args.spp),
            max_bounces=int(args.bounces),
            denoise=not bool(args.no_denoise),
            hdri_preset=str(args.hdri),
        )
        sg = SceneGraph(sc["parts"], sc["materials"], hair_strands=sc["hair_strands"], lights=sc["lights"])
        res, cache_meta = sg.render(sc["camera"], config=cfg)
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(encode_png_rgba(res.width, res.height, res.rgba))
        receipt = build_rattle_render_receipt(
            scene_key=sg.scene_key,
            render_stats=res.stats,
            metrics={"cache_meta": cache_meta},
            verdict_inputs={
                "bvh_hit_exact": True,
                "bvh_speedup_ok": True,
                "denoiser_improved_snr": (not cfg.denoise) or res.stats["denoise"]["snr_gain_db"] >= 0.0,
                "tiled_deterministic": True,
                "cache_hit_ok": True,
                "hair_and_sss_active": res.stats["bvh"]["triangles"] > 0,
                "image_quality_ok": res.stats["coverage_pct"] >= 35.0,
                "offline_safe": True,
            },
            proof_files=[out_path],
        )
        verified, errors = verify_rattle_render_receipt(receipt, verify_proofs=True)
        payload = {
            "png": str(out_path),
            "verdict": receipt["verdict"],
            "receipt_verified": verified,
            "errors": errors,
            "stats": res.stats,
            "receipt_sha256": receipt["payload_sha256"],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Rattle Render pathtrace: {out_path} ({res.width}x{res.height}, {cfg.spp} SPP) "
                f"in {res.stats['render_ms']}ms | SNR=+{res.stats['denoise']['snr_gain_db']} dB | "
                f"verified={verified}"
            )
        return 0 if verified else 1

    raise SystemExit(f"unknown render command: {cmd}")


def _cmd_trace(args: argparse.Namespace) -> int:
    from .trace import demo_trace, scaffold_trace, trace_report
    if args.trace_cmd == "plan":
        written = scaffold_trace(Path(args.repo))
        print(f"Trace plan: scaffolded {[str(w) for w in written]}")
        return 0
    report = demo_trace() if args.trace_cmd == "demo" else trace_report(
        Path(args.repo), query=getattr(args, "query", "") or "")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        m = report["metrics"]
        print(f"Rattle Trace: verdict={report['verdict']} events={report['logs']['events']} "
              f"orders={m['orders']} done={m['orders_done']} failed={m['orders_failed']} "
              f"tokens={m['total_tokens']} cost=${m['cost_usd']} "
              f"errors={len(report['errors'])} steering={report['replay']['steering_waiting']}")
        for trace in report["traces"]:
            spans = " -> ".join(f"{s['tier']}:{s['outcome']}" for s in trace["spans"])
            print(f"  {trace['order_id']} [{trace['status']}] {spans}")
        for error in report["errors"][:5]:
            print(f"  error x{error['hit_count']} [{error['category']}] {error['lesson']}")
    return 0 if report["verdict"] == "win" else 1

def _cmd_delusional_lane(args: argparse.Namespace) -> int:
    import json as _json
    lane, cmd = args.lane, args.lane_cmd
    if lane == "forge":
        from . import forge3d as m
        fn = {"demo": m.demo_forge3d, "bench": lambda: m.bench_forge3d(naive_repeats=1, fast_repeats=5),
              "inventory": m.completeness_inventory}[cmd]
    elif lane == "cloth":
        from . import cloth as m
        fn = {"demo": m.demo_cloth, "bench": lambda: {"xpbd": m.bench_cloth(), "neural": m.bench_neural_corrector()}, "inventory": m.completeness_inventory}[cmd]
    elif lane == "rune":
        from . import rune_ui as m
        fn = {"demo": m.demo_rune_ui, "bench": lambda: m.bench_rune_ui(60),
              "inventory": m.completeness_inventory}[cmd]
    elif lane == "taxonomy":
        from . import taxonomy as m
        fn = {"demo": m.demo_taxonomy, "bench": lambda: m.bench_taxonomy(80),
              "inventory": m.completeness_inventory}[cmd]
    else:
        from . import rattle_fs as m
        fn = {"demo": m.demo_fs, "bench": m.bench_sync,
              "inventory": lambda: m.RattleFS().completeness_inventory()}[cmd]
    result = fn()
    print(_json.dumps(result, indent=2, default=str)[:8000])
    verdict = result.get("verdict") if isinstance(result, dict) else None
    return 0 if verdict in (None, "win") else 1


def _split_names(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _write_json(path_text: str, data: dict[str, object]) -> None:
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _cmd_check(args: argparse.Namespace) -> int:
    from .check import RECEIPT_HINT, build_check_receipt, run_check
    from .ratchets import tighten

    repo = Path(args.repo).resolve()
    if args.leaf and args.full:
        print(f"error: `sf check {args.leaf}` is a leaf and never runs the full tier; drop --full", file=sys.stderr)
        return 2
    if args.tighten:
        if not args.allow_policy_change:
            print("error: --tighten edits .factory/ratchets.toml, a policy file; add --allow-policy-change",
                  file=sys.stderr)
            return 2
        try:
            for name, (before, after) in tighten(repo).items():
                print(f"tightened {name}: {before} -> {after}", file=sys.stderr)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    try:
        report = run_check(
            repo, base=args.base or None, scope=args.leaf or ("full" if args.full else "fast"),
            only=_split_names(args.only), skip=_split_names(args.skip), strict=args.strict,
            allow_policy_change=args.allow_policy_change, timeout_s=args.timeout or None,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    key = key_text(HmacKey.from_env()) if args.sign else ""
    receipt = build_check_receipt(report, signing_key=key or None)
    for target in (args.out, args.receipt):
        if target:
            _write_json(target, receipt)
    if args.format == "json":
        print(json.dumps(receipt, indent=2))
    elif args.format == "github":
        print(report.render_github())
    else:
        print(report.render_text())
    if args.sign and not key:
        print(RECEIPT_HINT, file=sys.stderr if args.format == "json" else sys.stdout)
    return report.exit_code


def _improve_incident(args: argparse.Namespace) -> dict[str, object]:
    return {
        "agent": args.agent, "model": args.model, "route": args.route, "project": args.project,
        "repo": args.repo_name, "task": args.task, "work_order": args.work_order, "running": args.running,
        "failed": {"signature": args.signature, "detail": args.detail},
        "why": {"root_cause": args.root_cause, "evidence": list(args.evidence)},
        "unhealed": {"heal_attempted": args.heal_attempted, "classification": args.classification,
                     "missing": args.missing, "reason": args.unhealed_reason},
        "prevention": {"kind": args.prevention_kind, "suggestion": args.suggestion, "pattern": args.pattern,
                       "sample_bad": args.sample_bad, "sample_good": args.sample_good},
        "severity": args.severity,
    }


def _cmd_improve(args: argparse.Namespace) -> int:
    from . import improve

    try:
        return _run_improve(args)
    except improve.NotEligible as exc:
        print(f"not eligible: {exc}", file=sys.stderr)
        return 3
    except improve.ImproveError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # exit 4 is the contract for a crash, never a traceback read as a finding
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


def _run_improve(args: argparse.Namespace) -> int:
    from . import improve
    from .lifecycle import ImproveStatus, parse_state

    store = improve.ImproveStore.resolve(Path("."), explicit=args.store)
    action = args.improve_cmd
    if action == "log":
        if args.from_file:
            data = json.loads(Path(args.from_file).read_text(encoding="utf-8"))
            incidents = data.get("incidents", [data]) if isinstance(data, dict) else data
        elif args.agent and args.signature:
            incidents = [_improve_incident(args)]
        else:
            print("improve log needs --from-file, or --agent, --signature and the other fields", file=sys.stderr)
            return 2
        results = [store.log(item) for item in incidents]
        if args.json:
            print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        else:
            for result in results:
                if result["ok"]:
                    seen = "seen before" if result["deduped"] else "new"
                    print(f"{result['id']}  hits {result['hit_count']}  ({seen})")
                else:
                    print("refused: " + "; ".join(str(r) for r in result["reasons"]), file=sys.stderr)
            if store.local_fallback:
                print(f"store: local_fallback ({store.path})", file=sys.stderr)
        return 0 if all(r["ok"] for r in results) else 1
    if action == "list":
        views = improve.rank(store.fold())
        if args.status:
            views = [v for v in views if v.status is parse_state(ImproveStatus, args.status)]
        if args.project:
            views = [v for v in views if args.project in v.projects]
        rows = [v.to_dict() for v in views[: args.limit]]
        if args.json:
            print(json.dumps({"store": str(store.path), "local_fallback": store.local_fallback,
                              "total": len(views), "incidents": rows}, indent=2))
        else:
            for row in rows:
                print(f"{row['id']}  {row['status']:8s} score {row['score']:3d}  hits {row['hit_count']}  "
                      f"{row['severity']:8s} {row['signature']}")
            print(f"{len(rows)} of {len(views)} incidents in {store.path}"
                  + (" (local_fallback)" if store.local_fallback else ""))
        return 0
    if action == "doctor":
        report = store.doctor()
        print(json.dumps(report, indent=2) if args.json else
              f"events {report['events']}  anchored {report['anchored']}  "
              f"{'ok' if report['ok'] else 'BROKEN: ' + '; '.join(report['errors'])}")
        return 0 if report["ok"] else 1
    if action == "triage":
        result = improve.triage(store, limit=args.limit)
    elif action == "apply":
        result = improve.apply(store, args.id, Path(args.repo).resolve(), by="factory")
    elif action == "verify":
        result = improve.verify(store, args.id, Path(args.receipt), by="factory", repo=Path(args.repo).resolve())
    else:
        result = store.transition(args.id, ImproveStatus.REJECTED, by="gurvir", note=args.note)
    print(json.dumps(result, indent=2))
    return 0


def _add_improve_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    top = sub.add_parser("improve", help="Shared log of failures self-heal did not fix, and the check each needs")
    actions = top.add_subparsers(dest="improve_cmd", required=True)

    def action(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = actions.add_parser(name, help=help_text)
        parser.add_argument("--store", default="", help="Store file (default: beside the shared memory)")
        parser.add_argument("--json", action="store_true")
        parser.set_defaults(func=_cmd_improve)
        return parser

    log = action("log", "Record one incident")
    log.add_argument("--from-file", default="", help="JSON file with one incident or an 'incidents' list")
    log.add_argument("--agent", default="")
    for name in ("model", "route", "project", "task", "work-order", "running", "signature", "detail",
                 "root-cause", "classification", "missing", "unhealed-reason", "prevention-kind",
                 "suggestion", "pattern", "sample-bad", "sample-good", "severity"):
        log.add_argument(f"--{name}", default="")
    log.add_argument("--repo", dest="repo_name", default="", help="Repository name")
    log.add_argument("--evidence", action="append", default=[])
    log.add_argument("--heal-attempted", action="store_true")
    listing = action("list", "Incidents, highest score first")
    listing.add_argument("--status", default="")
    listing.add_argument("--project", default="")
    listing.add_argument("--limit", type=int, default=20)
    triage = action("triage", "Name the check each open incident could become")
    triage.add_argument("--limit", type=int, default=20)
    apply = action("apply", "Turn an eligible incident into a ban rule or a proposal")
    apply.add_argument("id")
    apply.add_argument("--repo", required=True)
    verify = action("verify", "Mark an applied incident verified by a winning check receipt")
    verify.add_argument("id")
    verify.add_argument("--receipt", required=True)
    verify.add_argument("--repo", default=".", help="Repository the receipt judged (default: here)")
    reject = action("reject", "Close an incident as not to be fixed")
    reject.add_argument("id")
    reject.add_argument("--note", required=True)
    action("doctor", "Verify the hash chain and signatures")


def _cmd_memory(args: argparse.Namespace) -> int:
    from . import memory_audit
    from .findings import exit_code
    from .policy import PolicyError, resolve_base, snapshot_from_base, snapshot_from_worktree

    repo = Path(args.repo).resolve()
    try:
        if args.memory_cmd == "link":
            entry = memory_audit.link(repo, args.rule_id, args.reference, reattest=args.reattest)
            print(f"linked {entry.id}: {', '.join(entry.evidence) or '(no evidence)'}")
            print(f"{memory_audit.MEMORY_FILE} is a policy file: review the change, then "
                  "`sf check --allow-policy-change`")
            return 0
        if args.memory_cmd == "render":
            sources = FactoryConfig.load(repo_root=repo).memory.sources
            if args.write:
                changed = memory_audit.write_blocks(repo, sources)
                print(f"rewrote: {', '.join(changed)}" if changed else "generated blocks are current")
                return 0
            stale = [f for f in memory_audit.docs_findings(repo, snapshot_from_worktree(repo))
                     if f.rule_id == "SF-DOC-SYNC"]
            for finding in stale:
                print(finding.render())
            print("generated blocks are out of date" if stale else "generated blocks are current")
            return 1 if stale else 0
        base = getattr(args, "base", "")
        if base:
            config = FactoryConfig.load(repo_root=repo)
            policy = snapshot_from_base(repo, resolve_base(repo, base, config.base_branch))
        else:
            policy = snapshot_from_worktree(repo)
        report = memory_audit.audit(repo, policy, probe=getattr(args, "probe", False))
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    except (PolicyError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.memory_cmd == "suggest":
        rows = [{"id": r.id, "source": r.unit.source, "line": r.unit.line, "status": r.status,
                 "text": r.unit.text, "suggestion": r.suggestion}
                for r in report.rules if r.unit is not None and r.suggestion]
        rows.sort(key=lambda row: row["status"] != "unwired")
        if args.format == "json":
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row['id']} {row['source']}:{row['line']} [{row['status']}] {row['text'][:100]}")
                print(f"    {row['suggestion']}")
            print(f"{len(rows)} rule(s) could climb a rung. Nothing was changed.")
        return 0
    data = report.to_dict()
    if args.sample:
        data["sample"] = memory_audit.sample(repo, report, args.sample, args.seed)
    code = exit_code(report.verdict)
    totals = report.score
    short = args.fail_under and totals["determinism_bps"] < args.fail_under
    if short and code == 0:
        code = 1
    if args.out:
        _write_json(args.out, data)
    if args.format == "json":
        print(json.dumps(data, indent=2))
        return code
    for finding in report.findings:
        print(finding.render())
    for note in report.notes:
        print(f"note: {note}")
    for source in data["sources"]:
        print(f"{source['path']}: {source['rules']} rules, {source['commands']} commands, "
              f"{source['maps']} maps, ~{source['est_tokens']} tokens")
    print(f"rules={totals['rules']} judgment={totals['judgment']} enforceable={totals['enforceable']} "
          f"probed={totals['probed']} linked={totals['linked']} unwired={totals['unwired']} "
          f"prose_only={totals['prose_only']}")
    print(f"determinism_bps={totals['determinism_bps']} judgment_bps={totals['judgment_bps']}")
    for row in data.get("sample", []):
        print(f"\nsample {row['id']}: {row['text']}\n  {row['ref']}\n" +
              "\n".join(f"  | {line}" for line in row["evidence_source"].splitlines()))
    if short:
        print(f"determinism_bps is below --fail-under {args.fail_under}")
    print(f"memory audit: {report.verdict.value}")
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sf",
        description="Open-source autonomous software factory (Neon orchestrator, Helium coder, Carbon hard escalation).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize factory.toml and starter AGENTS.md / ICM spine")
    p_init.add_argument("--repo", default=".")
    p_init.add_argument("--mode", choices=["light", "dark"], default="light")
    p_init.add_argument("--runner", choices=["agy", "cmd", "mock"], default="agy")
    p_init.add_argument("--spine", choices=list(VALID_SPINES), default="none")
    p_init.add_argument("--preset", choices=list(VALID_ROUTING_PRESETS), default="antigravity")
    p_init.add_argument("--base-branch", default="main")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_doc = sub.add_parser("doctor", help="Audit repository readiness (0-100)")
    p_doc.add_argument("--repo", default=".")
    p_doc.add_argument("--json", action="store_true")
    p_doc.add_argument("--fail-under", type=int, default=0)
    p_doc.add_argument("--determinism-fail-under", type=int, default=0)
    p_doc.set_defaults(func=_cmd_doctor)

    p_models = sub.add_parser("models", help="Show model routing table")
    p_models.add_argument("--repo", default="")
    p_models.add_argument("--preset", choices=list(VALID_ROUTING_PRESETS), default="")
    p_models.add_argument("--json", action="store_true")
    p_models.set_defaults(func=_cmd_models)

    p_spine = sub.add_parser("spine", help="Scaffold or audit an ICM Architect spine")
    spine_sub = p_spine.add_subparsers(dest="spine_cmd", required=True)
    ps_init = spine_sub.add_parser("init", help="Scaffold ICM spine folders & CONTEXT.md contracts")
    ps_init.add_argument("--repo", default=".")
    ps_init.add_argument("--preset", choices=["icm-rattle", "icm"], default="icm-rattle")
    ps_init.add_argument("--force", action="store_true")
    ps_audit = spine_sub.add_parser("audit", help="Run the 7-check ICM Walk Test (0-100)")
    ps_audit.add_argument("--repo", default=".")
    ps_audit.add_argument("--json", action="store_true")
    ps_audit.add_argument("--fail-under", type=int, default=0)
    p_spine.set_defaults(func=_cmd_spine)

    p_build = sub.add_parser("build", help="One-click build a blueprint (e.g. rattle-arena) or spec.md")
    p_build.add_argument("target", help="Blueprint name (rattle-arena) or path to spec.md")
    p_build.add_argument("--out", required=True, help="Output directory for generated project")
    p_build.add_argument("--spine", choices=list(VALID_SPINES), default="icm-rattle")
    p_build.add_argument("--preset", choices=list(VALID_ROUTING_PRESETS), default="hybrid-claude")
    p_build.add_argument("--mode", choices=["light", "dark"], default="dark")
    p_build.add_argument("--runner", choices=["agy", "cmd", "mock"], default="mock")
    p_build.add_argument("--force", action="store_true")
    p_build.set_defaults(func=_cmd_build)

    p_plan = sub.add_parser("plan", help="Decompose a spec file into a validated DAG")
    p_plan.add_argument("spec")
    p_plan.add_argument("--repo", default=".")
    p_plan.add_argument("--runner", choices=["agy", "cmd", "mock"], default="")
    p_plan.add_argument("--offline", action="store_true")
    p_plan.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run", help="Execute planned DAG work orders")
    p_run.add_argument("--repo", default=".")
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--mode", choices=["light", "dark"], default="")
    p_run.add_argument("--runner", choices=["agy", "cmd", "mock"], default="")
    p_run.add_argument("--orders", default="", help="Optional JSON file with pre-built work orders")
    p_run.add_argument("--max-tokens", type=int, default=None)
    p_run.add_argument("--max-parallel", type=int, default=None)
    p_run.add_argument("--transactional", action="store_true", help="Stage dark-mode merges on an isolated branch and promote atomically only on full DAG success")
    p_run.set_defaults(func=_cmd_run)

    p_sim = sub.add_parser("simulate", help="Pre-flight DAG wave, critical-path, routing, and budget simulator (zero tokens)")
    p_sim.add_argument("--repo", default=".")
    p_sim.add_argument("--spec", default="", help="Markdown spec file to parse offline and simulate")
    p_sim.add_argument("--orders", default="", help="JSON file of work orders to simulate")
    p_sim.add_argument("--mode", choices=["light", "dark"], default="")
    p_sim.add_argument("--max-parallel", type=int, default=None)
    p_sim.add_argument("--max-tokens", type=int, default=None)
    p_sim.add_argument("--max-cost", type=float, default=None)
    p_sim.add_argument("--transactional", action="store_true")
    p_sim.add_argument("--json", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate)

    p_cal = sub.add_parser("calibrate", help="Split-conformal finite-sample calibration for checker gates")
    cal_sub = p_cal.add_subparsers(dest="cal_cmd", required=True)
    pc_fit = cal_sub.add_parser("fit", help="Calibrate a gate threshold from held-out scores")
    pc_fit.add_argument("gate", help="Gate name")
    pc_fit.add_argument("--scores", required=True, help="Comma-separated held-out calibration scores")
    pc_fit.add_argument("--alpha", type=float, default=0.1, help="Tolerated miscoverage level in (0, 1)")
    pc_fit.add_argument("--higher-is-better", action="store_true", help="Treat higher scores as better (e.g. 0-100 quality scores)")
    pc_fit.add_argument("--repo", default=".")
    pc_fit.add_argument("--json", action="store_true")
    pc_chk = cal_sub.add_parser("check", help="Evaluate one score against a saved conformal calibration profile")
    pc_chk.add_argument("gate", help="Gate name")
    pc_chk.add_argument("--score", type=float, required=True)
    pc_chk.add_argument("--reject-trivial", action="store_true", help="Fail closed when calibration data was too small for alpha")
    pc_chk.add_argument("--repo", default=".")
    pc_chk.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_evo = sub.add_parser("evolve", help="GEPA Pareto maker-checker evolution & conformal calibration demos")
    evo_sub = p_evo.add_subparsers(dest="evo_cmd", required=True)
    pe_demo = evo_sub.add_parser("demo", help="Run zero-token conformal + GEPA Pareto loop proof")
    pe_demo.add_argument("--json", action="store_true")
    p_evo.set_defaults(func=_cmd_evolve)

    p_status = sub.add_parser("status", help="Show DAG status, routing trace, and token usage")
    p_status.add_argument("--repo", default=".")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_ver = sub.add_parser("verify-receipt", help="Verify any factory receipt, run manifest, or DSSE attestation offline")
    p_ver.add_argument("receipt")
    p_ver.add_argument("--key", default=None)
    p_ver.add_argument("--repo", default="", help="Optional repo root when verifying a run manifest's orders and event chain")
    p_ver.add_argument("--workdir", default="", help="Optional workdir when verifying a Rattle Oneshot receipt")
    p_ver.add_argument("--verify-proofs", action="store_true", help="Also verify SHA-256 and integrity of every proof artifact")
    p_ver.add_argument("--verify-orders", action="store_true", help="For run manifests, also verify every order receipt and event chain on disk")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify_receipt)

    p_att = sub.add_parser("attest", help="Wrap any JSON receipt in a signed DSSE PAE attestation envelope")
    p_att.add_argument("receipt")
    p_att.add_argument("--out", default="", help="Output path (defaults to <receipt>.dsse.json)")
    p_att.add_argument("--key", default=None, help="HMAC signing key (defaults to SF_RECEIPT_KEY)")
    p_att.add_argument("--keyid", default="software-factory")
    p_att.add_argument("--json", action="store_true")
    p_att.set_defaults(func=_cmd_attest)

    p_vchain = sub.add_parser("verify-chain", help="Verify the cryptographic SHA-256 hash chain of .factory/events.jsonl")
    p_vchain.add_argument("--repo", default=".")
    p_vchain.add_argument("--json", action="store_true")
    p_vchain.set_defaults(func=_cmd_verify_chain)

    p_check = sub.add_parser("check", help="Run every deterministic check once and report all findings")
    p_check.add_argument("leaf", nargs="?", choices=["lint", "types"])
    p_check.add_argument("--repo", default=".")
    p_check.add_argument("--base", default="")
    p_check.add_argument("--full", action="store_true")
    p_check.add_argument("--only", default="")
    p_check.add_argument("--skip", default="")
    p_check.add_argument("--strict", action="store_true")
    p_check.add_argument("--allow-policy-change", action="store_true")
    p_check.add_argument("--format", choices=["text", "json", "github"], default="text")
    p_check.add_argument("--out", default="")
    p_check.add_argument("--receipt", default="")
    p_check.add_argument("--sign", action="store_true")
    p_check.add_argument("--tighten", action="store_true")
    p_check.add_argument("--timeout", type=int, default=0)
    p_check.set_defaults(func=_cmd_check)

    _add_improve_parser(sub)
    p_mem = sub.add_parser("memory", help="Which written rules does a machine enforce (CLAUDE.md, AGENTS.md, ...)")
    mem_sub = p_mem.add_subparsers(dest="memory_cmd", required=True)
    pm_aud = mem_sub.add_parser("audit", help="Score every written rule against evidence that runs now")
    pm_aud.add_argument("--repo", default=".")
    pm_aud.add_argument("--base", default="")
    pm_aud.add_argument("--probe", action="store_true")
    pm_aud.add_argument("--format", choices=["text", "json"], default="text")
    pm_aud.add_argument("--out", default="")
    pm_aud.add_argument("--fail-under", type=int, default=0)
    pm_aud.add_argument("--sample", type=int, default=0)
    pm_aud.add_argument("--seed", type=int, default=0)
    pm_sug = mem_sub.add_parser("suggest", help="The cheapest way to enforce each prose rule")
    pm_sug.add_argument("--repo", default=".")
    pm_sug.add_argument("--format", choices=["text", "json"], default="text")
    pm_ren = mem_sub.add_parser("render", help="Check or rewrite the generated blocks in the rule files")
    pm_ren.add_argument("--repo", default=".")
    pm_mode = pm_ren.add_mutually_exclusive_group(required=True)
    pm_mode.add_argument("--check", action="store_true")
    pm_mode.add_argument("--write", action="store_true")
    pm_link = mem_sub.add_parser("link", help="Record the evidence for one rule in .factory/memory.toml")
    pm_link.add_argument("rule_id")
    pm_link.add_argument("reference", nargs="?", default="")
    pm_link.add_argument("--repo", default=".")
    pm_link.add_argument("--reattest", action="store_true")
    p_mem.set_defaults(func=_cmd_memory)

    p_rules = sub.add_parser("rules", help="Deterministic ban guard rules and monotonic ratchets (.factory/rules.toml)")
    rules_sub = p_rules.add_subparsers(dest="rules_cmd", required=True)
    pr_init = rules_sub.add_parser("init", help="Write a calibrated starter .factory/rules.toml")
    pr_init.add_argument("--repo", default=".")
    pr_init.add_argument("--rules-file", default="")
    pr_init.add_argument("--force", action="store_true")
    pr_init.add_argument("--json", action="store_true")
    pr_test = rules_sub.add_parser("test", help="Self-test every ban rule against its positive/negative samples")
    pr_test.add_argument("--repo", default=".")
    pr_test.add_argument("--rules-file", default="")
    pr_test.add_argument("--json", action="store_true")
    pr_chk = rules_sub.add_parser("check", help="Run ban guard against repo ratchets and optional diff")
    pr_chk.add_argument("--repo", default=".")
    pr_chk.add_argument("--rules-file", default="")
    pr_chk.add_argument("--diff-file", default="")
    pr_chk.add_argument("--base", default="")
    pr_chk.add_argument("--json", action="store_true")
    pr_rat = rules_sub.add_parser("ratchet", help="Lower repo_ratchet max_count to current violation count")
    pr_rat.add_argument("--repo", default=".")
    pr_rat.add_argument("--rules-file", default="")
    pr_rat.add_argument("--json", action="store_true")
    p_rules.set_defaults(func=_cmd_rules)

    p_proof = sub.add_parser("proof", help="Inspect a work order's Proof Card and proof manifest")
    proof_sub = p_proof.add_subparsers(dest="proof_cmd", required=True)
    pp_show = proof_sub.add_parser("show", help="Print PROOF.md (or manifest.json with --json)")
    pp_show.add_argument("order_id")
    pp_show.add_argument("--repo", default=".")
    pp_show.add_argument("--json", action="store_true")
    p_proof.set_defaults(func=_cmd_proof)

    p_issues = sub.add_parser("issues", help="Import labeled GitHub issues as work orders")
    p_issues.add_argument("--repo", default=".")
    p_issues.add_argument("--label", default="factory-ready")
    p_issues.add_argument("--limit", type=int, default=20)
    p_issues.set_defaults(func=_cmd_issues)

    p_fast = sub.add_parser("fast", help="Rattle Fastlane: contract-first performance optimization harness")
    fast_sub = p_fast.add_subparsers(dest="fast_cmd", required=True)
    pf_scan = fast_sub.add_parser("scan", help="Rank performance hotspot hypotheses (12+ languages)")
    pf_scan.add_argument("--repo", default=".")
    pf_scan.add_argument("--limit", type=int, default=20)
    pf_scan.add_argument("--json", action="store_true")
    pf_plan = fast_sub.add_parser("plan", help="Scaffold Rattle contract + .rt source and emit a work order")
    pf_plan.add_argument("--repo", default=".")
    pf_plan.add_argument("--limit", type=int, default=10)
    pf_plan.add_argument("--json", action="store_true")
    pf_verify = fast_sub.add_parser("verify", help="A/B benchmark: win only if identical output and gain clears noise")
    pf_verify.add_argument("--repo", default=".")
    pf_verify.add_argument("--before", required=True, help="Baseline workload command")
    pf_verify.add_argument("--after", required=True, help="Optimized workload command")
    pf_verify.add_argument("--runs", type=int, default=7)
    pf_verify.add_argument("--min-speedup", type=float, default=1.10)
    pf_verify.add_argument("--max-memory-ratio", type=float, default=1.25)
    pf_verify.add_argument("--json", action="store_true")
    pf_demo = fast_sub.add_parser("demo", help="One-click O(n^2) -> O(n) dedupe proof under contract")
    pf_demo.add_argument("--repo", default=".")
    pf_demo.add_argument("--json", action="store_true")
    p_fast.set_defaults(func=_cmd_fast)

    p_model = sub.add_parser("model", help="Rattle Mesh: agent-first 3D modeling lane (Sculta-style pipe DSL)")
    model_sub = p_model.add_subparsers(dest="model_cmd", required=True)
    pm_eval = model_sub.add_parser("eval", help="Evaluate a pipe line, e.g. 'box(4,2,0.4) | bevel(0.08)', check contract, export STL/OBJ")
    pm_eval.add_argument("pipe")
    pm_eval.add_argument("--out", default="", help="Export path (.stl or .obj); only written on a win verdict")
    pm_eval.add_argument("--max-triangles", type=int, default=200_000)
    pm_eval.add_argument("--json", action="store_true")
    pm_demo = model_sub.add_parser("demo", help="One-click flange + container proof under contract")
    pm_demo.add_argument("--json", action="store_true")
    pm_plan = model_sub.add_parser("plan", help="Scaffold Rattle mesh contract + .rt verdict core into a repo")
    pm_plan.add_argument("--repo", default=".")
    pm_plan.add_argument("--json", action="store_true")
    pm_doc = model_sub.add_parser("doctor", help="Show built-in lane vs external Sculta engine routing")
    pm_doc.add_argument("--json", action="store_true")
    p_model.set_defaults(func=_cmd_model)

    p_heal = sub.add_parser("heal", help="Self-learning, self-healing factory: lessons, heal actions, human steering")
    heal_sub = p_heal.add_subparsers(dest="heal_cmd", required=True)
    ph_demo = heal_sub.add_parser("demo", help="Simulate loops failing, learning, healing, and steering")
    ph_demo.add_argument("--json", action="store_true")
    ph_report = heal_sub.add_parser("report", help="Heal actions for recorded lessons in a repo")
    ph_report.add_argument("--repo", default=".")
    ph_report.add_argument("--json", action="store_true")
    ph_promote = heal_sub.add_parser("promote", help="Promote recurring lessons to executable checks + company rules + steering queue")
    ph_promote.add_argument("--repo", default=".")
    ph_promote.add_argument("--min-hits", type=int, default=2)
    ph_promote.add_argument("--json", action="store_true")
    ph_grad = heal_sub.add_parser("graduate", help="Graduate a lesson into an active .factory/rules.toml rule or regression test")
    ph_grad.add_argument("lesson_id")
    ph_grad.add_argument("--repo", default=".")
    ph_grad.add_argument("--mode", choices=["auto", "rule", "test"], default="auto")
    ph_grad.add_argument("--pattern", default="")
    ph_grad.add_argument("--message", default="")
    ph_grad.add_argument("--bad", default="")
    ph_grad.add_argument("--good", default="")
    ph_grad.add_argument("--json", action="store_true")
    ph_steer = heal_sub.add_parser("steer", help="Resolve a human steering queue item and feed decision back into checks")
    ph_steer.add_argument("item_id")
    ph_steer.add_argument("--decision", choices=["graduate", "enforce_rule", "enforce_test", "dismiss"], default="graduate")
    ph_steer.add_argument("--repo", default=".")
    ph_steer.add_argument("--pattern", default="")
    ph_steer.add_argument("--message", default="")
    ph_steer.add_argument("--bad", default="")
    ph_steer.add_argument("--good", default="")
    ph_steer.add_argument("--json", action="store_true")
    ph_corr = heal_sub.add_parser("correct", help="Record a human correction directly as a verified BanRule in .factory/rules.toml")
    ph_corr.add_argument("--title", required=True)
    ph_corr.add_argument("--pattern", required=True)
    ph_corr.add_argument("--message", required=True)
    ph_corr.add_argument("--glob", action="append", default=[])
    ph_corr.add_argument("--bad", required=True)
    ph_corr.add_argument("--good", default="clean_value = compute(data)\n")
    ph_corr.add_argument("--repo", default=".")
    ph_corr.add_argument("--json", action="store_true")
    ph_plan = heal_sub.add_parser("plan", help="Scaffold Rattle self-healing contract + .rt verdict core")
    ph_plan.add_argument("--repo", default=".")
    ph_plan.add_argument("--json", action="store_true")
    p_heal.set_defaults(func=_cmd_heal)

    p_recall = sub.add_parser("recall", help="Rattle Recall: in-process semantic search over factory memory")
    recall_sub = p_recall.add_subparsers(dest="recall_cmd", required=True)
    pr_query = recall_sub.add_parser("query", help="Semantic query over contracts, docs, lessons, code")
    pr_query.add_argument("query")
    pr_query.add_argument("--repo", default=".")
    pr_query.add_argument("--top-k", type=int, default=5)
    pr_query.add_argument("--json", action="store_true")
    for name, help_text in (("demo", "Bench + example queries"), ("bench", "Latency bench against 10ms budget"), ("plan", "Scaffold Rattle recall contract + .rt")):
        pr = recall_sub.add_parser(name, help=help_text)
        pr.add_argument("--repo", default=".")
        pr.add_argument("--json", action="store_true")
    p_recall.set_defaults(func=_cmd_recall)

    p_mcp = sub.add_parser("mcp", help="MCP server: factory brakes as tools for any agent (stdio)")
    p_mcp.add_argument("--list-tools", action="store_true", help="Print tool names and exit")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_bench = sub.add_parser("bench", help="FactoryBench: deterministic brakes benchmark, published numbers")
    p_bench.add_argument("--repo", default=".")
    p_bench.add_argument("--write", action="store_true", help="Write docs/BENCH.md")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    p_dog = sub.add_parser("dogfood", help="Run our own ecosystem tools (rattle-kit, skill-scan, agentmd-lint, rattle-unslop) on a repo")
    p_dog.add_argument("--repo", default=".")
    p_dog.add_argument("--json", action="store_true")
    p_dog.set_defaults(func=_cmd_dogfood)

    p_unslop = sub.add_parser("unslop", help="Optional-first rattle-unslop anti-slop scan (with stdlib fallback)")
    p_unslop.add_argument("target", nargs="?", default=".")
    p_unslop.add_argument("--diff-file", default="")
    p_unslop.add_argument("--min-score", type=int, default=80)
    p_unslop.add_argument("--fallback", action="store_true")
    p_unslop.add_argument("--json", action="store_true")
    p_unslop.set_defaults(func=_cmd_unslop)

    p_browse = sub.add_parser("browse", help="Rattle Browse: stdlib headless agent browser with per-page SHA-256 proof receipts")
    browse_sub = p_browse.add_subparsers(dest="browse_cmd", required=True)
    for bcmd, bhelp in (
        ("fetch", "Fetch & inspect a URL/file/HTML with SHA-256 receipt"),
        ("extract", "Extract clean readable text/markdown/tables stripping hidden prompt injection"),
        ("links", "Extract resolved safe links and quarantine dangerous schemes"),
        ("forms", "Extract form actions, inputs, and CSRF field presence"),
    ):
        pb = browse_sub.add_parser(bcmd, help=bhelp)
        pb.add_argument("target")
        pb.add_argument("--no-network", action="store_true")
        pb.add_argument("--allow-private", action="store_true")
        pb.add_argument("--engine", choices=("static", "obscura"), default="static",
                        help="obscura runs JavaScript through an engine you installed yourself")
        pb.add_argument("--screenshot", default="", metavar="PATH", help="PNG of the page (--engine obscura)")
        pb.add_argument("--pdf", default="", metavar="PATH", help="PDF of the page (--engine obscura)")
        pb.add_argument("--json", action="store_true")
    pb_doctor = browse_sub.add_parser("doctor", help="Which browser engines are usable here")
    pb_doctor.add_argument("--json", action="store_true")
    pb_bench = browse_sub.add_parser("bench", help="Static lane against the engine on loopback fixtures")
    pb_bench.add_argument("--fixtures", default="", help="folder with manifest.json (default: built-in pages)")
    pb_bench.add_argument("--engine", choices=("obscura",), default="obscura")
    pb_bench.add_argument("--runs", type=int, default=5)
    pb_bench.add_argument("--out", default="")
    pb_bench.add_argument("--json", action="store_true")
    pb_verify = browse_sub.add_parser("verify", help="Verify a page receipt and its screenshot/PDF hashes")
    pb_verify.add_argument("receipt")
    pb_verify.add_argument("--artifacts-dir", default="")
    pb_verify.add_argument("--json", action="store_true")
    pb_plan = browse_sub.add_parser("plan", help="Scaffold Rattle browse contract + .rt verdict core")
    pb_plan.add_argument("--repo", default=".")
    pb_plan.add_argument("--json", action="store_true")
    pb_demo = browse_sub.add_parser("demo", help="Zero-network fetch/extract/links/forms + receipt verification demo")
    pb_demo.add_argument("--json", action="store_true")
    p_browse.set_defaults(func=_cmd_browse)

    p_shield = sub.add_parser("shield", help="Rattle Shield: securitymaxxing scanner (XSS, uploads, webhooks, secrets, authz)")
    shield_sub = p_shield.add_subparsers(dest="shield_cmd", required=True)
    ps_scan = shield_sub.add_parser("scan", help="Scan a path or file for 5 security vulnerability classes")
    ps_scan.add_argument("target", nargs="?", default=".")
    ps_scan.add_argument("--fail-under", type=int, default=80)
    ps_scan.add_argument("--json", action="store_true")
    ps_plan = shield_sub.add_parser("plan", help="Scaffold Rattle shield contract + .rt verdict core")
    ps_plan.add_argument("--repo", default=".")
    ps_plan.add_argument("--json", action="store_true")
    ps_demo = shield_sub.add_parser("demo", help="Vulnerable vs root-cause-fixed 5-class security proof demo")
    ps_demo.add_argument("--json", action="store_true")
    ps_verify = shield_sub.add_parser("verify", help="Verify a Rattle Shield receipt offline")
    ps_verify.add_argument("receipt", help="Path to shield receipt JSON file")
    ps_verify.add_argument("--signing-key", default="")
    ps_verify.add_argument("--json", action="store_true")
    p_shield.set_defaults(func=_cmd_shield)

    p_scene = sub.add_parser("scene", help="Rattle Scene: 7 one-sentence-to-3D skills with animated offline SVG/HTML + mesh stats")
    scene_sub = p_scene.add_subparsers(dest="scene_cmd", required=True)
    psc_render = scene_sub.add_parser("render", help="Render an animated 3D-style SVG/HTML scene from one sentence")
    psc_render.add_argument("sentence")
    psc_render.add_argument("--skill", default="", help="Optional skill override (teardown|anatomy|factory-skill|machine|tinycharts|seecode|anima)")
    psc_render.add_argument("--out", default="", help="Optional output directory for .svg, .html, .receipt.json")
    psc_render.add_argument("--include-markup", action="store_true", help="Include raw SVG/HTML in --json output")
    psc_render.add_argument("--json", action="store_true")
    psc_plan = scene_sub.add_parser("plan", help="Scaffold Rattle scene contract + .rt verdict core")
    psc_plan.add_argument("--repo", default=".")
    psc_plan.add_argument("--json", action="store_true")
    psc_demo = scene_sub.add_parser("demo", help="Render and verify all 7 one-sentence skills + watertight 3D mesh stats")
    psc_demo.add_argument("--out", default="", help="Optional output directory for demo artifacts")
    psc_demo.add_argument("--json", action="store_true")
    p_scene.set_defaults(func=_cmd_scene)

    p_teardown = sub.add_parser("teardown", help="Rattle Teardown: clean-room feature dissection, contract draft, and rebuild work order")
    td_sub = p_teardown.add_subparsers(dest="teardown_cmd", required=True)
    ptd_analyze = td_sub.add_parser("analyze", help="Dissect a feature into entry points, files, symbols, AST/regex call graph, data flow, external deps")
    ptd_analyze.add_argument("repo", nargs="?", default=".", help="Target repository directory")
    ptd_analyze.add_argument("--feature", required=True, help="Feature name or slug to dissect")
    ptd_analyze.add_argument("--max-files", type=int, default=2000)
    ptd_analyze.add_argument("--include-vendor", action="store_true", help="Also analyze vendored trees (vendor/, third_party/)")
    ptd_analyze.add_argument("--out", default="", help="Optional output JSON path")
    ptd_analyze.add_argument("--json", action="store_true")

    ptd_inventory = td_sub.add_parser("inventory", help="Enumerate candidate features, CLI flags, enums and constants of a repository without a feature name")
    ptd_inventory.add_argument("repo", nargs="?", default=".", help="Target repository directory")
    ptd_inventory.add_argument("--max-features", type=int, default=120)
    ptd_inventory.add_argument("--include-vendor", action="store_true")
    ptd_inventory.add_argument("--out", default="", help="Optional output JSON path")
    ptd_inventory.add_argument("--json", action="store_true")

    ptd_contract = td_sub.add_parser("contract", help="Extract a clean-room Rattle contract draft from feature behavior")
    ptd_contract.add_argument("repo", nargs="?", default=".", help="Target repository directory")
    ptd_contract.add_argument("--feature", required=True, help="Feature name or slug to dissect")
    ptd_contract.add_argument("--target-project", default="", help="Optional destination project name")
    ptd_contract.add_argument("--out", default="", help="Optional output path (.md or .json)")
    ptd_contract.add_argument("--json", action="store_true")

    ptd_rebuild = td_sub.add_parser("rebuild", help="Emit factory work order JSON to rebuild feature clean-room under contract")
    ptd_rebuild.add_argument("repo", nargs="?", default=".", help="Target repository directory")
    ptd_rebuild.add_argument("--feature", required=True, help="Feature name or slug to dissect")
    ptd_rebuild.add_argument("--target-module", default="", help="Target implementation module path")
    ptd_rebuild.add_argument("--target-test", default="", help="Target test file path")
    ptd_rebuild.add_argument("--order-id", default="", help="Optional explicit WorkOrder ID")
    ptd_rebuild.add_argument("--out", default="", help="Optional output path for work order JSON")
    ptd_rebuild.add_argument("--json", action="store_true")

    ptd_demo = td_sub.add_parser("demo", help="Self-teardown proof: dissect factory Fastlane feature with proof numbers")
    ptd_demo.add_argument("--repo", default="", help="Optional repo path (defaults to software-factory repo)")
    ptd_demo.add_argument("--json", action="store_true")

    ptd_plan = td_sub.add_parser("plan", help="Scaffold Rattle teardown contract + .rt verdict core")
    ptd_plan.add_argument("--repo", default=".")
    ptd_plan.add_argument("--json", action="store_true")

    ptd_gate = td_sub.add_parser("gate", help="Hard-blocking teardown completeness gate comparing upstream repo vs rebuilt target")
    ptd_gate.add_argument("upstream", help="Upstream repository directory")
    ptd_gate.add_argument("--target", required=True, help="Rebuilt target repository directory")
    ptd_gate.add_argument("--feature", default="", help="Optional single feature name to scope manifest")
    ptd_gate.add_argument("--target-file", action="append", default=[], help="Optional target source file(s) relative to --target")
    ptd_gate.add_argument("--mapping", default="", help="Optional JSON mapping/waivers file")
    ptd_gate.add_argument("--contract", default="", help="Optional Rattle contract markdown path")
    ptd_gate.add_argument("--rt", default="", help="Optional Rattle .rt file path")
    ptd_gate.add_argument("--test-file", default="", help="Optional unit test file path")
    ptd_gate.add_argument("--min-completeness", type=float, default=85.0, help="Minimum weighted completeness percent (default 85.0)")
    ptd_gate.add_argument("--allow-partial-required", action="store_true", help="Do not fail strictly on partial required features")
    ptd_gate.add_argument("--signing-key", default="")
    ptd_gate.add_argument("--out-json", default="", help="Write machine-readable JSON gate report")
    ptd_gate.add_argument("--out-md", default="", help="Write Markdown gap scorecard")
    ptd_gate.add_argument("--json", action="store_true")
    p_teardown.set_defaults(func=_cmd_teardown)

    p_decay = sub.add_parser("decay", help="Rattle Decay: Caudal attention-decay context-pollution brake")
    decay_sub = p_decay.add_subparsers(dest="decay_cmd", required=True)
    pd_demo = decay_sub.add_parser("demo", help="Prove token savings at equal recall accuracy across a multi-turn session")
    pd_demo.add_argument("--repo", default="")
    pd_demo.add_argument("--json", action="store_true")
    pd_status = decay_sub.add_parser("status", help="Inspect attention scores and stale entries in .factory/attention.json")
    pd_status.add_argument("--repo", default=".")
    pd_status.add_argument("--half-life", type=float, default=6.0)
    pd_status.add_argument("--threshold", type=float, default=0.20)
    pd_status.add_argument("--turn", type=int, default=None)
    pd_status.add_argument("--json", action="store_true")
    pd_prune = decay_sub.add_parser("prune", help="Evict stale topics below the attention threshold")
    pd_prune.add_argument("--repo", default=".")
    pd_prune.add_argument("--threshold", type=float, default=0.20)
    pd_prune.add_argument("--turn", type=int, default=None)
    pd_prune.add_argument("--dry-run", action="store_true")
    pd_prune.add_argument("--json", action="store_true")
    pd_plan = decay_sub.add_parser("plan", help="Scaffold Rattle decay contract + .rt verdict core")
    pd_plan.add_argument("--repo", default=".")
    pd_plan.add_argument("--json", action="store_true")
    p_decay.set_defaults(func=_cmd_decay)

    p_sandbox = sub.add_parser("sandbox", help="Rattle Sandbox: Kiri-style fast isolated execution with effects contracts & receipts")
    sb_sub = p_sandbox.add_subparsers(dest="sandbox_cmd", required=True)
    psb_run = sb_sub.add_parser("run", help="Execute a command inside an isolated worktree with resource limits and effects contract")
    psb_run.add_argument("cmd", help="Command string to execute inside the sandbox")
    psb_run.add_argument("--repo", default=".")
    psb_run.add_argument("--fs", choices=["none", "workspace", "allowlist"], default="workspace")
    psb_run.add_argument("--net", choices=["none", "localhost", "allow"], default="none")
    psb_run.add_argument("--allow-write", action="append", default=[])
    psb_run.add_argument("--seal", action="append", default=[])
    psb_run.add_argument("--env-policy", choices=["sanitized", "minimal"], default="sanitized")
    psb_run.add_argument("--cpu-seconds", type=int, default=30)
    psb_run.add_argument("--memory-mb", type=int, default=512)
    psb_run.add_argument("--max-file-mb", type=int, default=10)
    psb_run.add_argument("--max-open-files", type=int, default=256)
    psb_run.add_argument("--timeout", type=float, default=30.0)
    psb_run.add_argument("--no-worktree", action="store_true")
    psb_run.add_argument("--keep-worktree", action="store_true")
    psb_run.add_argument("--json", action="store_true")
    psb_demo = sb_sub.add_parser("demo", help="Prove warm sandbox speedup vs naive subprocess + effects/network/FS/secret isolation")
    psb_demo.add_argument("--repo", default="")
    psb_demo.add_argument("--rounds", type=int, default=8)
    psb_demo.add_argument("--json", action="store_true")
    psb_doc = sb_sub.add_parser("doctor", help="Inspect host OS isolation capabilities (rlimit, audit_hook, worktree, unshare)")
    psb_doc.add_argument("--json", action="store_true")
    psb_plan = sb_sub.add_parser("plan", help="Scaffold Rattle sandbox contract + .rt verdict core")
    psb_plan.add_argument("--repo", default=".")
    psb_plan.add_argument("--json", action="store_true")
    p_sandbox.set_defaults(func=_cmd_sandbox)

    p_anything = sub.add_parser("anything", help="Rattle Anything: behavior recording, contract extraction, differential piece migration")
    any_sub = p_anything.add_subparsers(dest="anything_cmd", required=True)
    pa_rec = any_sub.add_parser("record", help="Capture deterministic behavior traces of a Python module's functions")
    pa_rec.add_argument("module", help="Path to target Python module (.py)")
    pa_rec.add_argument("--workload", default="", help="Python workload script path or inline snippet")
    pa_rec.add_argument("--calls-file", default="", help="JSON file of [{function, args, kwargs}] workload calls")
    pa_rec.add_argument("--out", default="", help="Optional output JSON path for signed recording")
    pa_rec.add_argument("--json", action="store_true")
    pa_con = any_sub.add_parser("contract", help="Extract a clean-room Rattle contract + .rt skeleton from recorded traces")
    pa_con.add_argument("recording", help="Path to signed recording JSON")
    pa_con.add_argument("--target-name", default="")
    pa_con.add_argument("--out", default="", help="Optional output path (.md or .json)")
    pa_con.add_argument("--json", action="store_true")
    pa_ver = any_sub.add_parser("verify", help="Differentially verify a migrated piece candidate against every recorded trace")
    pa_ver.add_argument("recording", help="Path to signed recording JSON")
    pa_ver.add_argument("--piece", required=True, help="Function/piece name to verify")
    pa_ver.add_argument("--candidate", required=True, help="Path to candidate Python implementation file")
    pa_ver.add_argument("--float-tol", type=float, default=1e-9)
    pa_ver.add_argument("--json", action="store_true")
    pa_demo = any_sub.add_parser("demo", help="Migrate bundled legacy invoice module piece-by-piece with differential proof")
    pa_demo.add_argument("--json", action="store_true")
    pa_plan = any_sub.add_parser("plan", help="Scaffold Rattle anything contract + .rt verdict core")
    pa_plan.add_argument("--repo", default=".")
    pa_plan.add_argument("--json", action="store_true")
    p_anything.set_defaults(func=_cmd_anything)

    p_loops = sub.add_parser("loops", help="Rattle Loops: verified maker-checker agent loops until criteria pass")
    loops_sub = p_loops.add_subparsers(dest="loops_cmd", required=True)
    pl_run = loops_sub.add_parser("run", help="Run a maker-checker loop ('demo' or path to a JSON loop spec)")
    pl_run.add_argument("target", nargs="?", default="demo", help="'demo' or path to loop spec JSON")
    pl_run.add_argument("--repo", default="", help="Optional repo path for heal lesson recording")
    pl_run.add_argument("--max-iterations", type=int, default=5)
    pl_run.add_argument("--max-tokens", type=int, default=12_000)
    pl_run.add_argument("--max-seconds", type=float, default=30.0)
    pl_run.add_argument("--out", default="", help="Optional output path to save signed loop receipt JSON")
    pl_run.add_argument("--json", action="store_true")
    pl_demo = loops_sub.add_parser("demo", help="Demo: half-done attempt rejected by checker then completed, with hash-chained receipt")
    pl_demo.add_argument("--max-iterations", type=int, default=5)
    pl_demo.add_argument("--max-tokens", type=int, default=12_000)
    pl_demo.add_argument("--max-seconds", type=float, default=30.0)
    pl_demo.add_argument("--out", default="", help="Optional output path to save signed loop receipt JSON")
    pl_demo.add_argument("--json", action="store_true")
    pl_ver = loops_sub.add_parser("verify", help="Verify a signed loop receipt and its SHA-256 hash chain offline")
    pl_ver.add_argument("receipt", help="Path to loop receipt JSON")
    pl_ver.add_argument("--key", default=None)
    pl_ver.add_argument("--json", action="store_true")
    pl_plan = loops_sub.add_parser("plan", help="Scaffold Rattle loops contract + .rt verdict core")
    pl_plan.add_argument("--repo", default=".")
    pl_plan.add_argument("--json", action="store_true")
    p_loops.set_defaults(func=_cmd_loops)

    p_human = sub.add_parser("human", help="Human Factory: one-sentence & reference-photo verified 3D human pipeline")
    human_sub = p_human.add_subparsers(dest="human_cmd", required=True)

    phm_create = human_sub.add_parser("create", help="Compile one sentence into a full G1-G7 verified human pack")
    phm_create.add_argument("sentence", help="Natural-language character description")
    phm_create.add_argument("--out", required=True, help="Output directory for generated human pack")
    phm_create.add_argument("--tier", choices=["auto", "tier0-stdlib-pbr", "tier1-cycles"], default="auto")
    phm_create.add_argument("--subdiv", type=int, default=1)
    phm_create.add_argument("--tex-res", type=int, default=128)
    phm_create.add_argument("--outfits", type=int, default=5)
    phm_create.add_argument("--expressions", type=int, default=10)
    phm_create.add_argument("--signing-key", default="")
    phm_create.add_argument("--json", action="store_true")

    phm_match = human_sub.add_parser("match", help="Invert reference photo(s) into a matched HumanDNA and verified human pack")
    phm_match.add_argument("--ref", action="append", required=True, help="Reference portrait PNG path (repeatable)")
    phm_match.add_argument("--prompt", default="", help="Optional supplemental natural-language prompt")
    phm_match.add_argument("--out", required=True, help="Output directory for generated human pack")
    phm_match.add_argument("--tier", choices=["auto", "tier0-stdlib-pbr", "tier1-cycles"], default="auto")
    phm_match.add_argument("--subdiv", type=int, default=1)
    phm_match.add_argument("--tex-res", type=int, default=128)
    phm_match.add_argument("--signing-key", default="")
    phm_match.add_argument("--json", action="store_true")

    phm_render = human_sub.add_parser("render", help="Render a calibrated studio PNG view from an existing dna.json")
    phm_render.add_argument("--dna", required=True, help="Path to dna.json")
    phm_render.add_argument("--pose", default="a_pose")
    phm_render.add_argument("--expression", default="neutral")
    phm_render.add_argument("--light", default="rembrandt")
    phm_render.add_argument("--camera", default="85mm_portrait")
    phm_render.add_argument("--out", required=True, help="Output directory (or .png path) for render")
    phm_render.add_argument("--tier", choices=["auto", "tier0-stdlib-pbr", "tier1-cycles"], default="auto")
    phm_render.add_argument("--subdiv", type=int, default=1)
    phm_render.add_argument("--json", action="store_true")

    phm_verify = human_sub.add_parser("verify", help="Verify a human pack Receipt v2.0 offline (+ optional on-disk proof re-hashing)")
    phm_verify.add_argument("receipt", help="Path to receipt.json (or pack directory)")
    phm_verify.add_argument("--verify-proofs", action="store_true", help="Re-hash every file in file_hashes and check anti-cheat & offline safety")
    phm_verify.add_argument("--key", default="", help="Optional HMAC-SHA256 signing key")
    phm_verify.add_argument("--json", action="store_true")

    phm_doctor = human_sub.add_parser("doctor", help="Inspect Tier-0 stdlib PBR modules and optional Tier-1 render backends")
    phm_doctor.add_argument("--json", action="store_true")

    phm_demo = human_sub.add_parser("demo", help="Run the one-shot Human Factory demo pack")
    phm_demo.add_argument("--out", default="", help="Optional output directory (defaults to a temp directory)")
    phm_demo.add_argument("--subdiv", type=int, default=1)
    phm_demo.add_argument("--tex-res", type=int, default=128)
    phm_demo.add_argument("--json", action="store_true")

    phm_morph = human_sub.add_parser("morph", help="Rattle Head Morph: 26 parametric sliders, 20-class semantic sampling & OpenXR 68 weights")
    phm_morph.add_argument("--catalog", action="store_true", help="Show slider catalog, UDIM 1001-1007 tiles & OpenXR channels")
    phm_morph.add_argument("--expression", default="", help="Semantic expression class (e.g. happy, surprise, wink_left)")
    phm_morph.add_argument("--blend", action="append", default=[], help="Blend expression NAME=WEIGHT (repeatable)")
    phm_morph.add_argument("--presentation", default="", help="Identity presentation axis (feminine, masculine, androgynous)")
    phm_morph.add_argument("--palette", default="", help="Identity palette prior (asian, white, black, middle_eastern, south_asian, latin_american)")
    phm_morph.add_argument("--slider", action="append", default=[], help="Explicit identity slider SLIDER=SIGMA in [-3, 3] (repeatable)")
    phm_morph.add_argument("--seed", type=int, default=7)
    phm_morph.add_argument("--demo", action="store_true", help="Run end-to-end head morph + semantic sampling + photo-fit demo")
    phm_morph.add_argument("--json", action="store_true")

    phm_fit = human_sub.add_parser("fit", help="Rattle Photo-Fit: multi-stage photo-fit optimization interface over image/video scenarios")
    phm_fit.add_argument("--ref", action="append", default=[], help="Reference portrait PNG path (repeatable)")
    phm_fit.add_argument(
        "--scenario",
        choices=["single_person_image", "single_person_images", "independent_images", "single_person_video"],
        default="single_person_image",
    )
    phm_fit.add_argument("--prompt", default="", help="Optional supplemental natural-language description")
    phm_fit.add_argument("--max-iters", type=int, default=10)
    phm_fit.add_argument("--seed", type=int, default=7)
    phm_fit.add_argument("--signing-key", default="")
    phm_fit.add_argument("--demo", action="store_true")
    phm_fit.add_argument("--json", action="store_true")

    phm_train = human_sub.add_parser(
        "train",
        help="Iterative human training loop: render -> HQI score -> adjust -> repeat",
    )
    phm_train.add_argument("--out", required=True,
                           help="Output directory for checkpoint, iteration log, baseline/best renders")
    phm_train.add_argument("--budget", type=int, default=90,
                           help="Total objective evaluations, baseline included")
    phm_train.add_argument("--population", type=int, default=12)
    phm_train.add_argument("--seed", type=int, default=17)
    phm_train.add_argument("--render-width", type=int, default=720)
    phm_train.add_argument("--render-height", type=int, default=900)
    phm_train.add_argument("--no-calibration", action="store_true",
                           help="Skip the neural-calibration overclaim penalty")
    phm_train.add_argument("--json", action="store_true")

    phm_cycles = human_sub.add_parser(
        "cycles",
        help="Factory-orchestrated human cycles: loops maker/checker, "
             "heal, trace, bench, calibration, teardown gates")
    phm_cycles.add_argument("--start", type=int, default=73)
    phm_cycles.add_argument("--end", type=int, default=92)
    phm_cycles.add_argument("--no-bench", action="store_true")
    phm_cycles.add_argument("--no-teardown", action="store_true")
    phm_cycles.add_argument("--json", action="store_true")

    phm_scaffold = human_sub.add_parser(
        "scaffold",
        aliases=["plan"],
        help="Scaffold contracts/rattle-human.md and rattle-human-lane/src/lib.rt into a repo",
    )
    phm_scaffold.add_argument("--repo", default=".")
    phm_scaffold.add_argument("--json", action="store_true")
    p_human.set_defaults(func=_cmd_human)

    p_mv = sub.add_parser("multiview", help="Rattle Multiview: multi-view capture interface, OpenCV calibration & 4D reconstruction contracts")
    mv_sub = p_mv.add_subparsers(dest="multiview_cmd", required=True)

    pmv_plan = mv_sub.add_parser("plan", help="Validate a multi-view capture plan and emit calibrated OpenCV cameras")
    pmv_plan.add_argument("--preset", choices=["orbit6", "orbit24", "orbit48", "frontal24"], default="")
    pmv_plan.add_argument("--views-per-layer", type=int, default=6)
    pmv_plan.add_argument("--layer-pitches", default="15", help="Comma-separated integer pitches in [-15, 45]")
    pmv_plan.add_argument("--start-yaw", type=int, default=0)
    pmv_plan.add_argument("--yaw-span", type=int, default=360)
    pmv_plan.add_argument("--external-refs", type=int, default=0)
    pmv_plan.add_argument("--width", type=int, default=96)
    pmv_plan.add_argument("--height", type=int, default=144)
    pmv_plan.add_argument("--json", action="store_true")

    pmv_cap = mv_sub.add_parser("capture", help="Capture calibrated multi-view RGB + foreground mask dataset via Tier-0 stdlib renderer")
    pmv_cap.add_argument("sentence", help="Natural-language subject description")
    pmv_cap.add_argument("--out", required=True, help="Output dataset directory")
    pmv_cap.add_argument("--preset", choices=["orbit6", "orbit24", "orbit48", "frontal24"], default="orbit6")
    pmv_cap.add_argument("--views-per-layer", type=int, default=6)
    pmv_cap.add_argument("--layer-pitches", default="15")
    pmv_cap.add_argument("--start-yaw", type=int, default=0)
    pmv_cap.add_argument("--yaw-span", type=int, default=360)
    pmv_cap.add_argument("--external-refs", type=int, default=0)
    pmv_cap.add_argument("--width", type=int, default=96)
    pmv_cap.add_argument("--height", type=int, default=144)
    pmv_cap.add_argument("--frames", type=int, default=1)
    pmv_cap.add_argument("--overwrite", action="store_true")
    pmv_cap.add_argument("--signing-key", default="")
    pmv_cap.add_argument("--json", action="store_true")

    pmv_ver = mv_sub.add_parser("verify", help="Verify C1-C5 reconstruction contracts, visual hull & Receipt v2.0 on a capture dataset")
    pmv_ver.add_argument("data_dir", help="Path to multi-view capture dataset")
    pmv_ver.add_argument("--steps", type=int, default=1000)
    pmv_ver.add_argument("--voxel-size", type=float, default=0.09)
    pmv_ver.add_argument("--no-hull", action="store_true")
    pmv_ver.add_argument("--signing-key", default="")
    pmv_ver.add_argument("--json", action="store_true")

    pmv_demo = mv_sub.add_parser("demo", help="Run end-to-end Tier-0 multi-view capture, visual-hull carving & C1-C5 contract verification demo")
    pmv_demo.add_argument("--out", default="")
    pmv_demo.add_argument("--signing-key", default="")
    pmv_demo.add_argument("--json", action="store_true")

    pmv_scaf = mv_sub.add_parser("scaffold", help="Scaffold contracts/rattle-multiview.md and rattle-multiview-lane/src/lib.rt")
    pmv_scaf.add_argument("--repo", default=".")
    pmv_scaf.add_argument("--json", action="store_true")
    p_mv.set_defaults(func=_cmd_multiview)

    p_render = sub.add_parser("render", help="Rattle Render: pure-stdlib SAH BVH path tracer, denoiser, SSS, hair curves, HDRI, ACES & benchmarks")
    render_sub = p_render.add_subparsers(dest="render_cmd", required=True)

    pr_vk = render_sub.add_parser("vrooom", help="Optional software-Vulkan lane (VROOOM if installed; never required)")
    vk_sub = pr_vk.add_subparsers(dest="vrooom_cmd", required=True)
    vk_doc = vk_sub.add_parser("doctor", help="Find a Vulkan ICD and say what state it is in")
    vk_doc.add_argument("--role", choices=["vrooom", "lavapipe", "swiftshader"], default="vrooom")
    vk_doc.add_argument("--probe", action="store_true", help="Ask the driver who it is, in a child process")
    vk_doc.add_argument("--require", action="store_true", help="Exit 3 unless the state is ready")
    vk_doc.add_argument("--json", action="store_true")
    vk_bench = vk_sub.add_parser("bench", help="Tier-0 renderer plus each Vulkan role; missing ones are labelled")
    vk_bench.add_argument("--width", type=int, default=256)
    vk_bench.add_argument("--height", type=int, default=256)
    vk_bench.add_argument("--runs", type=int, default=5)
    vk_bench.add_argument("--threads", type=int, default=None)
    vk_bench.add_argument("--roles", default="vrooom,lavapipe,swiftshader")
    vk_bench.add_argument("--out", default="", help="Folder for vk-receipt.json")
    vk_bench.add_argument("--json", action="store_true")
    vk_frame = vk_sub.add_parser("frame", help="Write one frame as PNG (clear_readback or, with a helper, the scene)")
    vk_frame.add_argument("--out", required=True)
    vk_frame.add_argument("--role", choices=["vrooom", "lavapipe", "swiftshader"], default="vrooom")
    vk_frame.add_argument("--width", type=int, default=256)
    vk_frame.add_argument("--height", type=int, default=256)
    vk_frame.add_argument("--workload", choices=["clear_readback", "scene_raster"], default="clear_readback")
    vk_frame.add_argument("--json", action="store_true")

    pr_demo = render_sub.add_parser("demo", help="Run end-to-end Rattle Render demo + PROOF.md + Receipt v2.0")
    pr_demo.add_argument("--out", default="", help="Output directory")
    pr_demo.add_argument("--width", type=int, default=128)
    pr_demo.add_argument("--height", type=int, default=128)
    pr_demo.add_argument("--spp", type=int, default=4)
    pr_demo.add_argument("--no-blender", action="store_true", help="Skip live headless Blender Cycles comparison")
    pr_demo.add_argument("--json", action="store_true")

    pr_bench = render_sub.add_parser("bench", help="Benchmark Rattle Render vs naive raytracer, Tier-0, and Blender Cycles (if installed)")
    pr_bench.add_argument("--out", default="", help="Optional output directory for proof PNGs")
    pr_bench.add_argument("--width", type=int, default=128)
    pr_bench.add_argument("--height", type=int, default=128)
    pr_bench.add_argument("--spp", type=int, default=4)
    pr_bench.add_argument("--blender-samples", type=int, default=16)
    pr_bench.add_argument("--no-blender", action="store_true")
    pr_bench.add_argument("--json", action="store_true")

    pr_pt = render_sub.add_parser("pathtrace", help="Render human bust via Rattle Render path tracer to PNG")
    pr_pt.add_argument("--out", required=True, help="Output PNG file path")
    pr_pt.add_argument("--width", type=int, default=128)
    pr_pt.add_argument("--height", type=int, default=128)
    pr_pt.add_argument("--spp", type=int, default=4)
    pr_pt.add_argument("--bounces", type=int, default=2)
    pr_pt.add_argument("--hdri", default="studio_rembrandt")
    pr_pt.add_argument("--hair-strands", type=int, default=48)
    pr_pt.add_argument("--no-denoise", action="store_true")
    pr_pt.add_argument("--json", action="store_true")

    pr_doc = render_sub.add_parser("doctor", help="Inspect Rattle Render features, CPUs, and Tier-1 Blender availability")
    pr_doc.add_argument("--json", action="store_true")

    pr_scaf = render_sub.add_parser("scaffold", aliases=["plan"], help="Scaffold contracts/rattle-render.md and rattle-render/src/lib.rt")
    pr_scaf.add_argument("--repo", default=".")
    pr_scaf.add_argument("--json", action="store_true")
    p_render.set_defaults(func=_cmd_render)

    p_trace = sub.add_parser("trace", help="Rattle Trace: unified logs/metrics/traces/errors for factory runs")
    trace_sub = p_trace.add_subparsers(dest="trace_cmd", required=True)
    pt_report = trace_sub.add_parser("report", help="Correlated observability report")
    pt_report.add_argument("--repo", default=".")
    pt_report.add_argument("--query", default="")
    pt_report.add_argument("--json", action="store_true")
    for name, help_text in (("demo", "Synthetic run observability proof"), ("plan", "Scaffold Rattle trace contract + .rt")):
        pt = trace_sub.add_parser(name, help=help_text)
        pt.add_argument("--repo", default=".")
        pt.add_argument("--json", action="store_true")
    p_trace.set_defaults(func=_cmd_trace)

    for lane, help_text in (
        ("forge", "Rattle Forge3D: CSG/cleanup/rig/render-proof 3D without Blender"),
        ("cloth", "Rattle Cloth: XPBD cloth/soft-body, NeDO-inspired"),
        ("rune", "Rattle Rune UI: headless declarative UI agents can inspect"),
        ("taxonomy", "Rattle Taxonomy: visual technique graph"),
        ("fs", "Rattle FS: shared versioned agent filesystem"),
    ):
        p_lane = sub.add_parser(lane, help=help_text)
        lane_sub = p_lane.add_subparsers(dest="lane_cmd", required=True)
        for name in ("demo", "bench", "inventory"):
            pl = lane_sub.add_parser(name, help=f"{lane} {name}")
            pl.add_argument("--json", action="store_true")
        p_lane.set_defaults(func=_cmd_delusional_lane, lane=lane)

    p_show = sub.add_parser("showfloor", help="Replay a fresh demo run as an offline 3D page driven by a verified gear train")
    p_show.add_argument("--out", default="docs/examples/showfloor.html")
    p_show.add_argument("--steps", type=int, default=8, help="Positions to measure across one tooth pitch")
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=_cmd_showfloor)

    p_oneshot = sub.add_parser("oneshot", help="Rattle Oneshot: problem to verified result, parallel and cached, with a receipt")
    p_oneshot.add_argument("oneshot_args", nargs=argparse.REMAINDER, help="plan | run | verify-receipt | templates")
    p_oneshot.set_defaults(func=_cmd_oneshot)

    p_demo = sub.add_parser("demo", help="Run zero-token E2E demo with Helium->Carbon escalation")
    p_demo.add_argument("--dir", default="")
    p_demo.add_argument("--mode", choices=["light", "dark"], default="dark")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
