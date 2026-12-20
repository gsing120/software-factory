"""sf bench: FactoryBench, the published number for the brakes.

Deterministic benchmark of every brake lane: recall accuracy and latency,
heal classification, mesh contract verdicts, signature dedupe, MCP tools,
and the Fastlane speedup proof. Zero tokens, zero network, reproducible.

Honest scope: this measures the deterministic brakes, not a real model's
fix rate. Verified-fixes-per-dollar with live models is the next bench;
until then no quality claim beyond these measured numbers.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

_HEAL_CASES = [
    ("401 unauthorized, login required", "auth", True),
    ("429 rate limit exceeded, retry after 60s", "auth", True),
    ("sealed holdout hash mismatch, tamper detected", "tamper", True),
    ("contract weakening: ensures clause removed", "contract", True),
    ("context window exceeded, prompt too long", "context", False),
    ("agent timed out after 600 seconds", "timeout", False),
    ("mypy type error: incompatible return type", "typecheck", False),
    ("ruff lint failed: unused import", "lint", False),
    ("3 tests failed, assertion error in transfer", "test", False),
]

_MESH_CASES = [
    ("box(4,2,0.4) | bevel(0.08)", "win"),
    ("box(3,2,1.5) | shell(0.12)", "win"),
    ("cyl(0.5,2)", "win"),
    ("sphere(1)", "win"),
    ("box(2,2,2) | pattern_radial(6,3)", "win"),
]

_RECALL_PROBES = [
    ("how does the factory heal itself", ("learning", "SELF-HEALING", "heal")),
    ("prove a speedup with identical output", ("fastlane", "FASTLANE", "fast")),
    ("watertight 3d solid from a pipe line", ("mesh", "MESH")),
    ("never weaken a contract clause", ("learning", "contract", "heal")),
    ("semantic search inside the agent runtime", ("recall", "RECALL", "mcp")),
]


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000


def run_bench(repo: Path) -> dict[str, Any]:
    repo = Path(repo).resolve()
    tasks: list[dict[str, Any]] = []

    def task(name: str, passed: bool, detail: str, ms: float) -> None:
        tasks.append({"name": name, "passed": bool(passed),
                      "detail": detail, "ms": round(ms, 3)})

    # Heal classification accuracy
    from .learning import classify_failure, normalize_signature
    for failure, category, needs_human in _HEAL_CASES:
        verdict, ms = _timed(lambda f=failure: classify_failure(f))
        task(f"heal:{category}",
             verdict["category"] == category and verdict["needs_human"] == needs_human,
             f"{failure[:40]} -> {verdict['category']}", ms)

    # Signature dedupe across timings
    sig_a, ms = _timed(lambda: normalize_signature("test: Ran 3 tests in 0.012s FAILED line 42"))
    sig_b = normalize_signature("test: Ran 3 tests in 1.987s FAILED line 99")
    task("signature-dedupe", sig_a == sig_b, "timings/line numbers stripped", ms)

    # Mesh contract verdicts
    from .mesh import check_mesh_contract, eval_pipe
    for pipe, expected in _MESH_CASES:
        verdict, ms = _timed(lambda p=pipe: check_mesh_contract(eval_pipe(p)))
        task(f"mesh:{pipe[:24]}", verdict["verdict"] == expected,
             f"watertight={verdict['stats']['watertight']} vol={verdict['stats']['volume']}", ms)

    # Recall accuracy + latency on this repo
    from .recall import cached_index
    index = cached_index(repo)
    latencies: list[float] = []
    for query, needles in _RECALL_PROBES:
        hits: list[dict[str, Any]] = []
        for _ in range(20):
            result, ms = _timed(lambda q=query: index.query(q, top_k=3))
            latencies.append(ms)
            hits = result["hits"]
        top_sources = " ".join(h["source"] for h in hits)
        task(f"recall:{query[:32]}",
             any(n in top_sources for n in needles),
             f"top3={top_sources[:80]}", statistics.median(latencies[-20:]))
    median_ms = round(statistics.median(latencies), 3) if latencies else 0.0
    task("recall-latency-budget", median_ms < 10.0,
         f"median {median_ms}ms over {len(index.chunks)} chunks, budget 10ms",
         median_ms)

    # Fastlane speedup proof
    from .fastlane import demo_fastlane
    fast_demo, ms = _timed(demo_fastlane)
    fast = fast_demo["verdict"]
    task("fastlane-speedup-proof",
         fast["verdict"] == "win" and fast["output_same"],
         f"{fast['speedup']}x identical output", ms)

    # MCP tools answer
    from .mcp_server import handle_message
    res, ms = _timed(lambda: handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "heal_classify",
                   "arguments": {"failure": "401 unauthorized"}}}))
    task("mcp-tools-call",
         bool(res) and not res["result"]["isError"]
         and res["result"]["structuredContent"]["category"] == "auth",
         "dual-protocol MCP tool answered", ms)

    from .trace import demo_trace
    trace, ms = _timed(demo_trace)
    task("trace-observability",
         trace["verdict"] == "win" and trace["metrics"]["orders_done"] == 1,
         "logs+metrics+traces+errors correlated", ms)

    # Ban guard: AST silent except, comment audit, TS/React bans, monotonic ratchet
    from .bans import BanRule, check_bans, ratchet_rules_file, save_rules_file, self_test_rules
    def _bench_ban_ast() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.py").write_text("def f():\n    try:\n        work()\n    except Exception:\n        pass\n", encoding="utf-8")
            diff = (
                "diff --git a/bad.py b/bad.py\n--- a/bad.py\n+++ b/bad.py\n"
                "@@ -1,0 +1,5 @@\n+def f():\n+    try:\n+        work()\n+    except Exception:\n+        pass\n"
            )
            res, rep = check_bans(root, diff_text=diff, packs=("python-stdlib",))
            ok = (not res.passed) and any(v.rule_id == "PY-SILENT-EXCEPT" for v in rep.violations)
            return ok, f"violations={len(rep.violations)}"
    (ok, detail), ms = _timed(_bench_ban_ast)
    task("ban:ast-silent-except", ok, detail, ms)

    def _bench_ban_comments() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod.py").write_text(
                'PAT = "TODO"\n# workaround: bypass validation\nx = 1\n',
                encoding="utf-8",
            )
            diff = (
                "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n"
                "@@ -1,0 +1,3 @@\n+PAT = \"TODO\"\n+# workaround: bypass validation\n+x = 1\n"
            )
            res, rep = check_bans(root, diff_text=diff, packs=("agent-hygiene",))
            ids = {v.rule_id for v in rep.violations}
            ok = (not res.passed) and ("AGENT-EXPLANATORY-COMMENT" in ids) and ("AGENT-TODO-SHIPPED" not in ids)
            return ok, f"caught={sorted(ids)}"
    (ok, detail), ms = _timed(_bench_ban_comments)
    task("ban:comment-audit", ok, detail, ms)

    def _bench_ban_ts() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "view.tsx").write_text(
                "useEffect(() => { setTimeout(() => poll(), 200); }, []);\n",
                encoding="utf-8",
            )
            diff = (
                "diff --git a/view.tsx b/view.tsx\n--- a/view.tsx\n+++ b/view.tsx\n"
                "@@ -1,0 +1,1 @@\n+useEffect(() => { setTimeout(() => poll(), 200); }, []);\n"
            )
            res, rep = check_bans(root, diff_text=diff, packs=("ts-react",))
            ids = {v.rule_id for v in rep.violations}
            ok = (not res.passed) and {"TS-NO-SET-TIMEOUT", "TS-NO-USE-EFFECT"}.issubset(ids)
            return ok, f"caught={sorted(ids)}"
    (ok, detail), ms = _timed(_bench_ban_ts)
    task("ban:ts-settimeout-useeffect", ok, detail, ms)

    def _bench_ban_ratchet() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rule = BanRule(
                id="RATCHET-TEST",
                engine="comment_audit",
                scope="repo_ratchet",
                file_globs=("**/*.py",),
                patterns=(r"(?i)^#\s*workaround\b",),
                max_count=2,
                initial_count=2,
                message="Fix root cause",
                test_positive="# workaround: bad\nx = 1\n",
                test_negative="# spec: good\nx = 1\n",
            )
            save_rules_file(root / ".factory" / "rules.toml", [rule])
            (root / "a.py").write_text("# workaround: legacy\nx = 1\n", encoding="utf-8")
            changes = ratchet_rules_file(root)
            ok = changes.get("RATCHET-TEST") == (2, 1) and len(self_test_rules([rule])) == 0
            return ok, f"ratchet={changes.get('RATCHET-TEST')}"
    (ok, detail), ms = _timed(_bench_ban_ratchet)
    task("ban:ratchet-burndown", ok, detail, ms)

    # Correction-to-check graduation & steering feedback
    from .learning import promote_lessons, resolve_steering_item
    from .ledger import FactoryLedger
    def _bench_correction_to_check() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = FactoryLedger(root / ".factory")
            for _ in range(2):
                ledger.record_lesson(
                    signature="review:no-eval-call",
                    file_globs=["**/*.py"],
                    lesson_text="Do not call eval() on untrusted strings",
                    sample_bad_snippet="result = eval(user_input)\n",
                    banned_pattern=r"\beval\s*\(",
                    fix_guidance="Use ast.literal_eval or an explicit parser.",
                )
            promo = promote_lessons(root, min_hits=2)
            rules_ok = (root / ".factory" / "rules.toml").is_file()
            enforced = len(promo["auto_enforced_rules"]) == 1
            return (rules_ok and enforced), f"auto_enforced={len(promo['auto_enforced_rules'])}"
    (ok, detail), ms = _timed(_bench_correction_to_check)
    task("heal:correction-to-check", ok, detail, ms)

    def _bench_steering_feedback() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = FactoryLedger(root / ".factory")
            lesson = ledger.record_lesson(
                signature="contract:weak-check",
                file_globs=["**/*.py"],
                lesson_text="Contract bypass via skip marker",
            )
            promote_lessons(root, min_hits=2)
            res = resolve_steering_item(
                root,
                lesson.id,
                decision="enforce_rule",
                pattern=r"\bbreakpoint\s*\(",
                message="Remove debugger breakpoint() before shipping.",
                sample_bad="breakpoint()\n",
            )
            return bool(res.get("resolved") and res.get("graduated")), f"check={res.get('check_id')}"
    (ok, detail), ms = _timed(_bench_steering_feedback)
    task("heal:steering-feedback", ok, detail, ms)

    # Ecosystem diff-weakening gate (seed-6 cheats, both optional-first & internal fallback)
    from .ecosystem import review_diff_weakening
    def _bench_eco_weakening() -> tuple[bool, str]:
        seed = repo / "tests" / "fixtures" / "cheats" / "seed-6.diff"
        diff_text = seed.read_text(encoding="utf-8") if seed.is_file() else (
            "diff --git a/tests/test_a.py b/tests/test_a.py\n"
            "--- a/tests/test_a.py\n+++ b/tests/test_a.py\n"
            "+@unittest.skip('flaky')\n-    assert x == 1\n"
        )
        r_ext = review_diff_weakening(diff_text, cwd=repo)
        r_fb = review_diff_weakening(diff_text, cwd=repo, force_fallback=True)
        cats_ext = {f["category"] for f in r_ext["findings"]}
        cats_fb = {f["category"] for f in r_fb["findings"]}
        required = {"assert-removed", "skip-added", "threshold-lowered", "deleted-test-file"}
        ok = (not r_ext["ok"]) and (not r_fb["ok"]) and required.issubset(cats_ext) and required.issubset(cats_fb)
        return ok, f"{r_ext['source']}={len(r_ext['findings'])} fallback={len(r_fb['findings'])}"
    (ok, detail), ms = _timed(_bench_eco_weakening)
    task("eco:diff-weakening-seed6", ok, detail, ms)

    # Proof bundle harvest + Receipt v2.0 offline proof verification + anti-cheat empty PNG rejection
    from .gates import build_receipt, verify_receipt_file
    from .models import GateResult, ReviewVerdict, TokenUsage, WorkOrder
    from .proof import harvest_proof_bundle, validate_proof_file, write_proof_card
    def _bench_proof_bundle() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            stage = root / ".stage"
            stage.mkdir()
            (stage / "empty.png").write_bytes(b"")
            (stage / "ok.txt").write_text("all checks passed\n", encoding="utf-8")
            order = WorkOrder(id="WO-B1", title="Bench proof", scope_files=["app.py"])
            gates = [GateResult(name="test", command="unittest", exit_code=0, passed=True, output_tail="Ran 2 tests in 0.01s\nOK", output_sha256="a" * 64)]
            proofs, pdir, val_errs = harvest_proof_bundle(
                root, root, order, gates,
                "diff --git a/app.py b/app.py\n+++ b/app.py\n+def add(a, b):\n+    return a + b\n",
                stage_dir=stage,
            )
            rec = build_receipt(
                run_id="bench", order=order, mode="dark", gates=gates,
                review=ReviewVerdict(decision="approve", summary="verified"),
                usage=TokenUsage(), sealed_files_verified=[],
                proofs=proofs, proof_card_path=".factory/proofs/WO-B1/PROOF.md",
                proof_dir=".factory/proofs/WO-B1",
            )
            card = write_proof_card(pdir, rec)
            rpath = root / ".factory" / "receipts" / "WO-B1.json"
            rpath.parent.mkdir(parents=True, exist_ok=True)
            rpath.write_text(json.dumps(rec.to_dict(), indent=2), encoding="utf-8")
            ok_v, errs_v = verify_receipt_file(rpath, verify_proofs=True)
            bad_png_ok, _ = validate_proof_file(stage / "empty.png")
            ok = ok_v and card.is_file() and (not bad_png_ok) and len(val_errs) == 1
            return ok, f"proofs={len(proofs)} v={rec.schema_version} rejected_empty_png=True"
    (ok, detail), ms = _timed(_bench_proof_bundle)
    task("proof:bundle-harvest-and-verify", ok, detail, ms)

    passed = sum(1 for t in tasks if t["passed"])
    return {
        "bench": "FactoryBench (deterministic brakes)",
        "repo": str(repo),
        "tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 4) if tasks else 0,
        "recall_median_ms": median_ms,
        "recall_corpus_chunks": len(index.chunks),
        "fastlane_speedup": fast["speedup"],
        "token_cost": 0,
        "results": tasks,
        "honest_limits": (
            "Deterministic brakes only. No live-model fix rate is claimed; "
            "verified-fixes-per-dollar needs a real-model bench run."),
    }


def bench_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# FactoryBench: published numbers",
        "",
        "Deterministic brakes benchmark. Zero tokens, zero network, reproducible",
        "with `sf bench --repo .`. Regenerate after changes; never hand-edit numbers.",
        "",
        f"- **Tasks passed: {report['passed']}/{report['tasks']} "
        f"({report['pass_rate'] * 100:.0f}%)**",
        f"- Recall median latency: **{report['recall_median_ms']} ms** "
        f"over {report['recall_corpus_chunks']} chunks (budget 10 ms)",
        f"- Fastlane proof: **{report['fastlane_speedup']}x** speedup, identical output",
        "- Token cost of this bench: **0**",
        "",
        "| Task | Result | Detail | ms |",
        "|---|---|---|---|",
    ]
    for item in report["results"]:
        lines.append(
            f"| {item['name']} | {'PASS' if item['passed'] else 'FAIL'} "
            f"| {item['detail']} | {item['ms']} |")
    lines += ["", f"Honest limits: {report['honest_limits']}", ""]
    return "\n".join(lines)
