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
