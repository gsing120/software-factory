"""sf mcp: the factory's brakes as tools for every agent.

Agents are the factory's main users, so the deterministic lanes are exposed
over MCP stdio JSON-RPC. Any harness (Claude Code, Codex, Antigravity,
Cursor) can call recall, healing classification, mesh contract checks,
hotspot scans, and the doctor without adopting the whole factory.

Dual protocol: current MCP revision 2026-07-28 (stateless, server/discover,
per-request _meta) and legacy 2024-11-05 (initialize handshake). Read-only
tools only: nothing here writes to a repo, sends mail, or spends tokens.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable

CURRENT_PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "software-factory", "version": "0.2.0"}


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _tool_recall_query(args: dict[str, Any]) -> dict[str, Any]:
    from .recall import cached_index

    repo = Path(str(args.get("repo") or ".")).resolve()
    return cached_index(repo).query(
        str(args["query"]), top_k=int(args.get("top_k") or 5))


def _tool_heal_classify(args: dict[str, Any]) -> dict[str, Any]:
    from .learning import classify_failure

    return classify_failure(str(args["failure"]))


def _tool_heal_report(args: dict[str, Any]) -> dict[str, Any]:
    from .learning import heal_report

    return heal_report(Path(str(args.get("repo") or ".")).resolve())


def _tool_mesh_eval(args: dict[str, Any]) -> dict[str, Any]:
    from .mesh import check_mesh_contract, eval_pipe

    mesh = eval_pipe(str(args["pipe"]))
    return check_mesh_contract(
        mesh, max_triangles=int(args.get("max_triangles") or 200_000))


def _tool_fast_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .fastlane import scan_repo

    repo = Path(str(args.get("repo") or ".")).resolve()
    hotspots = scan_repo(repo, limit=int(args.get("limit") or 10))
    return {"repo": str(repo), "hotspots": _jsonable(hotspots),
            "note": "rankings are hypotheses; confirm with a workload benchmark"}


def _tool_trace_report(args: dict[str, Any]) -> dict[str, Any]:
    from .trace import trace_report

    return trace_report(Path(str(args.get("repo") or ".")).resolve(),
                        query=str(args.get("query") or ""))


def _tool_doctor(args: dict[str, Any]) -> dict[str, Any]:
    from .doctor import audit_repo

    report = audit_repo(Path(str(args.get("repo") or ".")).resolve())
    return _jsonable(report)


def _tool_unslop_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .ecosystem import run_unslop_scan

    target = Path(str(args.get("repo") or args.get("target") or ".")).resolve()
    return run_unslop_scan(
        target,
        diff_text=str(args.get("diff_text") or ""),
        min_score=int(args.get("min_score") if args.get("min_score") is not None else 80),
        force_fallback=bool(args.get("force_fallback", False)),
    )


def _tool_browse_page(args: dict[str, Any]) -> dict[str, Any]:
    from .browse import browse_target

    return browse_target(
        str(args["target"]),
        mode=str(args.get("mode") or "fetch"),
        allow_network=bool(args.get("allow_network", True)),
        allow_private_hosts=bool(args.get("allow_private_hosts", False)),
    )


def _tool_shield_scan(args: dict[str, Any]) -> dict[str, Any]:
    from .shield import scan_path, scan_text

    if args.get("text") is not None:
        filename = str(args.get("filename") or "<input>")
        findings = scan_text(str(args["text"]), filename=filename)
        return {
            "tool": "rattle-shield",
            "filename": filename,
            "findings_count": len(findings),
            "findings": findings,
            "verdict": "pass" if not findings else "blocked",
        }
    target = Path(str(args.get("target") or args.get("repo") or ".")).resolve()
    return scan_path(
        target,
        fail_under=int(args.get("fail_under") if args.get("fail_under") is not None else 80),
    )


def _tool_scene_render(args: dict[str, Any]) -> dict[str, Any]:
    from .scene import render_scene

    res = render_scene(
        str(args["sentence"]),
        skill=str(args.get("skill") or ""),
    )
    return {
        "skill": res["skill"],
        "sentence": res["sentence"],
        "is_3d": res["is_3d"],
        "animated": res["animated"],
        "offline_safe": res["offline_safe"],
        "verdict": res["verdict"],
        "mesh_contract": res["mesh_contract"],
        "receipt": res["receipt"],
        "svg": res["svg"],
    }


def _tool_teardown_analyze(args: dict[str, Any]) -> dict[str, Any]:
    from .teardown import analyze_feature

    repo = Path(str(args.get("repo") or ".")).resolve()
    return analyze_feature(
        repo,
        str(args["feature"]),
        max_files=int(args.get("max_files") or 2000),
    )


def _tool_decay_context(args: dict[str, Any]) -> dict[str, Any]:
    from .decay import evaluate_decay_budget, inspect_decay

    if args.get("items") is not None:
        return evaluate_decay_budget(
            list(args["items"]),
            max_tokens=int(args.get("max_tokens") or 2000),
            current_turn=int(args.get("current_turn") if args.get("current_turn") is not None else 20),
            half_life=float(args.get("half_life") if args.get("half_life") is not None else 6.0),
            threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.20),
        )
    repo = Path(str(args.get("repo") or ".")).resolve()
    return inspect_decay(
        repo,
        half_life=float(args.get("half_life") if args.get("half_life") is not None else 6.0),
        threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.20),
        current_turn=int(args["current_turn"]) if args.get("current_turn") is not None else None,
    )


def _tool_sandbox_run(args: dict[str, Any]) -> dict[str, Any]:
    from .sandbox import EffectsContract, ResourceLimits, run_in_sandbox

    repo = Path(str(args.get("repo") or ".")).resolve()
    limits = ResourceLimits(
        cpu_seconds=int(args.get("cpu_seconds") or 30),
        memory_mb=int(args.get("memory_mb") or 512),
        wall_timeout_s=float(args.get("timeout_s") or 30.0),
    )
    effects = EffectsContract(
        filesystem=str(args.get("filesystem") or "workspace"),
        network=str(args.get("network") or "none"),
        write_allowlist=tuple(args.get("write_allowlist") or ()),
        sealed_files=tuple(args.get("sealed_files") or ()),
        env_policy=str(args.get("env_policy") or "sanitized"),
    )
    return run_in_sandbox(
        str(args["command"]),
        repo=repo,
        limits=limits,
        effects=effects,
        use_worktree=bool(args.get("use_worktree", True)),
        keep_worktree=False,
    )


def _tool_anything_record(args: dict[str, Any]) -> dict[str, Any]:
    from .anything import extract_anything_contract, record_module

    recording = record_module(
        Path(str(args["module"])).resolve(),
        workload_calls=args.get("workload_calls"),
        workload_script=str(args.get("workload_script") or ""),
    )
    if bool(args.get("extract_contract", False)) and recording.get("verdict") == "win":
        recording = dict(recording)
        recording["extracted_contract"] = extract_anything_contract(
            recording,
            target_name=str(args.get("target_name") or ""),
        )
    return recording


def _tool_anything_verify(args: dict[str, Any]) -> dict[str, Any]:
    from .anything import load_recording, verify_piece_differential

    raw_rec = args["recording"]
    recording = load_recording(Path(str(raw_rec)).resolve()) if isinstance(raw_rec, str) else dict(raw_rec)
    candidate_file = Path(str(args["candidate_file"])).resolve() if args.get("candidate_file") else None
    return verify_piece_differential(
        recording,
        str(args["piece"]),
        candidate_code=str(args.get("candidate_code") or ""),
        candidate_file=candidate_file,
        float_tol=float(args.get("float_tol") if args.get("float_tol") is not None else 1e-9),
    )


def _tool_loops_demo(args: dict[str, Any]) -> dict[str, Any]:
    from .loops import demo_loops

    return demo_loops(
        max_iterations=int(args.get("max_iterations") or 5),
        max_tokens=int(args.get("max_tokens") or 12_000),
        max_seconds=float(args.get("max_seconds") or 30.0),
    )


TOOLS: dict[str, dict[str, Any]] = {
    "recall_query": {
        "description": "Semantic search over a repo's contracts, docs, lessons and code, in-process under a 10ms budget. Ask in your own words before editing.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "top_k": {"type": "integer", "default": 5}},
            "required": ["query"]},
        "handler": _tool_recall_query,
    },
    "heal_classify": {
        "description": "Classify a failure into the factory taxonomy: safe auto-heal or human steering. Auth, tamper and contract failures never auto-heal.",
        "inputSchema": {"type": "object", "properties": {
            "failure": {"type": "string"}}, "required": ["failure"]},
        "handler": _tool_heal_classify,
    },
    "heal_report": {
        "description": "Self-healing report for a repo: loops, lessons, auto-healable vs needs-human, recalled precedents.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."}}},
        "handler": _tool_heal_report,
    },
    "mesh_eval": {
        "description": "Evaluate a Rattle Mesh pipe line like box(4,2,0.4) | bevel(0.08) and check the watertight contract. CSG booleans route to external Sculta.",
        "inputSchema": {"type": "object", "properties": {
            "pipe": {"type": "string"},
            "max_triangles": {"type": "integer", "default": 200000}},
            "required": ["pipe"]},
        "handler": _tool_mesh_eval,
    },
    "fast_scan": {
        "description": "Rank performance hotspot hypotheses across 12+ languages. Confirm with an A/B benchmark before optimizing.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "limit": {"type": "integer", "default": 10}}},
        "handler": _tool_fast_scan,
    },
    "trace_report": {
        "description": "Unified factory observability: logs, metrics, attempt traces, classified errors, steering replay, correlated by order id.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "query": {"type": "string", "default": ""}}},
        "handler": _tool_trace_report,
    },
    "doctor": {
        "description": "Audit a repo's factory readiness 0-100: tests, guidance, contracts, gates.",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."}}},
        "handler": _tool_doctor,
    },
    "unslop_scan": {
        "description": "Optional-first rattle-unslop anti-slop scan over a repo, path, or unified diff (falls back to stdlib scanner if rattle-unslop is absent).",
        "inputSchema": {"type": "object", "properties": {
            "repo": {"type": "string", "default": "."},
            "target": {"type": "string"},
            "diff_text": {"type": "string", "default": ""},
            "min_score": {"type": "integer", "default": 80},
            "force_fallback": {"type": "boolean", "default": False}}},
        "handler": _tool_unslop_scan,
    },
    "browse_page": {
        "description": "Rattle Browse headless stdlib page inspector (fetch, extract, links, forms) with SSRF/XSS/prompt-injection brakes and a per-page SHA-256 proof receipt.",
        "inputSchema": {"type": "object", "properties": {
            "target": {"type": "string"},
            "mode": {"type": "string", "enum": ["fetch", "extract", "links", "forms"], "default": "fetch"},
            "allow_network": {"type": "boolean", "default": True},
            "allow_private_hosts": {"type": "boolean", "default": False}},
            "required": ["target"]},
        "handler": _tool_browse_page,
    },
    "shield_scan": {
        "description": "Rattle Shield securitymaxxing static scanner for XSS sinks, insecure uploads, unverified webhooks, hardcoded secrets, and missing authz with root-cause fixes and SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "target": {"type": "string", "default": "."},
            "repo": {"type": "string"},
            "text": {"type": "string"},
            "filename": {"type": "string", "default": "<input>"},
            "fail_under": {"type": "integer", "default": 80}}},
        "handler": _tool_shield_scan,
    },
    "scene_render": {
        "description": "Rattle Scene one-sentence-to-3D generator across 7 skills (teardown, anatomy, factory-skill, machine, tinycharts, seecode, anima) with animated offline SVG, watertight 3D mesh stats, and SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "sentence": {"type": "string"},
            "skill": {"type": "string", "default": ""}},
            "required": ["sentence"]},
        "handler": _tool_scene_render,
    },
    "teardown_analyze": {
        "description": "Rattle Teardown clean-room feature dissection: maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), data flow, and external deps with an offline-verifiable SHA-256 receipt. Analyze only code you have legal rights to inspect.",
        "inputSchema": {"type": "object", "properties": {
            "feature": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "max_files": {"type": "integer", "default": 2000}},
            "required": ["feature"]},
        "handler": _tool_teardown_analyze,
    },
    "decay_context": {
        "description": "Rattle Decay (Caudal context-pollution brake): compute decayed attention scores over context items or repo ledger, evict stale threads while preserving frequent topics, and return token savings with a SHA-256 receipt.",
        "inputSchema": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object"}},
            "repo": {"type": "string", "default": "."},
            "max_tokens": {"type": "integer", "default": 2000},
            "current_turn": {"type": "integer"},
            "half_life": {"type": "number", "default": 6.0},
            "threshold": {"type": "number", "default": 0.20}}},
        "handler": _tool_decay_context,
    },
    "sandbox_run": {
        "description": "Rattle Sandbox (Kiri-style fast isolated execution): run a command inside an ephemeral worktree/snapshot with OS resource limits, sanitized env, filesystem/network effects contract, and a per-run SHA-256 proof receipt.",
        "inputSchema": {"type": "object", "properties": {
            "command": {"type": "string"},
            "repo": {"type": "string", "default": "."},
            "filesystem": {"type": "string", "enum": ["none", "workspace", "allowlist"], "default": "workspace"},
            "network": {"type": "string", "enum": ["none", "localhost", "allow"], "default": "none"},
            "write_allowlist": {"type": "array", "items": {"type": "string"}},
            "sealed_files": {"type": "array", "items": {"type": "string"}},
            "env_policy": {"type": "string", "enum": ["sanitized", "minimal"], "default": "sanitized"},
            "cpu_seconds": {"type": "integer", "default": 30},
            "memory_mb": {"type": "integer", "default": 512},
            "timeout_s": {"type": "number", "default": 30.0},
            "use_worktree": {"type": "boolean", "default": True}},
            "required": ["command"]},
        "handler": _tool_sandbox_run,
    },
    "anything_record": {
        "description": "Rattle Anything: capture deterministic behavior traces of a Python module's functions (inputs, outputs, exceptions, topological order) with a SHA-256 receipt, and optionally extract a clean-room Rattle contract.",
        "inputSchema": {"type": "object", "properties": {
            "module": {"type": "string"},
            "workload_calls": {"type": "array", "items": {"type": "object"}},
            "workload_script": {"type": "string", "default": ""},
            "extract_contract": {"type": "boolean", "default": False},
            "target_name": {"type": "string", "default": ""}},
            "required": ["module"]},
        "handler": _tool_anything_record,
    },
    "anything_verify": {
        "description": "Rattle Anything: differentially verify a migrated piece candidate against every recorded trace; a piece only counts when 100% of traces match.",
        "inputSchema": {"type": "object", "properties": {
            "recording": {"type": ["object", "string"]},
            "piece": {"type": "string"},
            "candidate_code": {"type": "string", "default": ""},
            "candidate_file": {"type": "string", "default": ""},
            "float_tol": {"type": "number", "default": 1e-9}},
            "required": ["recording", "piece"]},
        "handler": _tool_anything_verify,
    },
    "loops_demo": {
        "description": "Rattle Loops: run the verified maker-checker agent loop demo proving a half-done attempt is rejected with a FailurePacket, iterated to completion, bound into a hash-chained SHA-256 receipt, and integrated with self-healing lessons.",
        "inputSchema": {"type": "object", "properties": {
            "max_iterations": {"type": "integer", "default": 5},
            "max_tokens": {"type": "integer", "default": 12000},
            "max_seconds": {"type": "number", "default": 30.0}}},
        "handler": _tool_loops_demo,
    },
}


def _result(request_id: Any, payload: dict[str, Any], new_style: bool) -> dict[str, Any]:
    body = dict(payload)
    if new_style:
        body.setdefault("resultType", "complete")
    return {"jsonrpc": "2.0", "id": request_id, "result": body}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message}}


def handle_message(message: dict[str, Any]) -> dict[str, Any] | None:
    method = str(message.get("method") or "")
    request_id = message.get("id")
    params = message.get("params") or {}
    meta = params.get("_meta") or {}
    new_style = method == "server/discover" or "protocolVersion" in meta

    if method == "notifications/initialized":
        return None
    if method in ("server/discover", "initialize"):
        return _result(request_id, {
            "protocolVersion": (CURRENT_PROTOCOL_VERSION if new_style
                                else LEGACY_PROTOCOL_VERSION),
            "serverInfo": SERVER_INFO,
            "capabilities": {"tools": {}},
            "instructions": (
                "Deterministic factory brakes as tools. Recall before editing, "
                "classify failures before retrying, never weaken a contract."),
        }, new_style)
    if method == "tools/list":
        tools = [{"name": name, "description": spec["description"],
                  "inputSchema": spec["inputSchema"]}
                 for name, spec in TOOLS.items()]
        payload: dict[str, Any] = {"tools": tools}
        if new_style:
            payload["ttlMs"] = 300_000
            payload["cacheScope"] = "public"
        return _result(request_id, payload, new_style)
    if method == "tools/call":
        name = str(params.get("name") or "")
        spec = TOOLS.get(name)
        if spec is None:
            return _error(request_id, -32602, f"unknown tool: {name}")
        try:
            output = _jsonable(spec["handler"](params.get("arguments") or {}))
        except Exception as exc:  # tool errors are results, not crashes
            return _result(request_id, {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                "isError": True,
            }, new_style)
        return _result(request_id, {
            "content": [{"type": "text", "text": json.dumps(output, indent=2)}],
            "structuredContent": output,
            "isError": False,
        }, new_style)
    if method == "ping" and not new_style:
        return _result(request_id, {}, new_style)
    return _error(request_id, -32601, f"method not found: {method}")


def serve(stdin: Any = None, stdout: Any = None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle_message(message)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
    return 0
