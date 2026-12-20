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
