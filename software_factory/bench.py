"""sf bench: FactoryBench, the published number for the brakes.

Deterministic benchmark of every brake lane: recall accuracy and latency,
heal classification, mesh contract verdicts, signature dedupe, MCP tools,
and the Fastlane speedup proof. Zero tokens, zero network, reproducible.

Honest scope: this measures the deterministic brakes, not a real model's
fix rate. Verified-fixes-per-dollar with live models is the next bench;
until then no quality claim beyond these measured numbers.
"""

from __future__ import annotations

import statistics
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
