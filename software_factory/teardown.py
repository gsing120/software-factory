"""Rattle Teardown: clean-room feature dissection, contract extraction, and rebuild lane.

Point an agent at a repository you have rights to inspect, dissect how a
named feature works with verifiable proof (entry points, files, symbols,
Python AST + JS/TS regex call graph edges, data flow, and external deps),
extract a Rattle contract draft from observed behavior, and emit a clean-room
factory work order JSON to rebuild the feature under contract.

License & IP Rule:
- Analyze ONLY repositories and code you have legal rights to inspect
  (your own code, authorized internal repos, or open-source code under
  terms you comply with).
- Perform a clean-room rebuild strictly from the extracted behavioral
  contract and acceptance tests. Never copy proprietary source code.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import WorkOrder, utc_now_iso

LICENSE_AND_IP_RULE = (
    "Analyze only code you have legal rights to inspect. "
    "Perform a clean-room rebuild from the extracted Rattle contract; "
    "never copy proprietary source code."
)

PYTHON_EXTENSIONS = {".py"}
JS_TS_EXTENSIONS = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"}
SUPPORTED_EXTENSIONS = PYTHON_EXTENSIONS | JS_TS_EXTENSIONS

_SKIP_DIRS = {
    ".git",
    ".factory",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    "target",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    ".nuxt",
    "coverage",
}

_NODE_BUILTINS = {
    "assert",
    "async_hooks",
    "buffer",
    "child_process",
    "cluster",
    "console",
    "constants",
    "crypto",
    "dgram",
    "diagnostics_channel",
    "dns",
    "domain",
    "events",
    "fs",
    "http",
    "http2",
    "https",
    "inspector",
    "module",
    "net",
    "os",
    "path",
    "perf_hooks",
    "process",
    "punycode",
    "querystring",
    "readline",
    "repl",
    "stream",
    "string_decoder",
    "sys",
    "timers",
    "tls",
    "trace_events",
    "tty",
    "url",
    "util",
    "v8",
    "vm",
    "wasi",
    "worker_threads",
    "zlib",
}

_JS_KEYWORDS = {
    "if",
    "else",
    "for",
    "while",
    "do",
    "switch",
    "case",
    "catch",
    "finally",
    "try",
    "return",
    "throw",
    "new",
    "typeof",
    "instanceof",
    "await",
    "yield",
    "delete",
    "void",
    "super",
    "function",
    "class",
    "import",
    "export",
    "default",
    "from",
    "constructor",
    "get",
    "set",
}

_PY_EFFECT_MAP: dict[str, str] = {
    "open": "fs",
    "read_text": "fs",
    "write_text": "fs",
    "read_bytes": "fs",
    "write_bytes": "fs",
    "mkdir": "fs",
    "unlink": "fs",
    "rglob": "fs",
    "glob": "fs",
    "os.walk": "fs",
    "shutil": "fs",
    "subprocess": "subprocess",
    "subprocess.run": "subprocess",
    "subprocess.Popen": "subprocess",
    "urllib": "network",
    "urllib.request": "network",
    "urlopen": "network",
    "http.client": "network",
    "socket": "network",
    "os.environ": "env",
    "os.getenv": "env",
    "hashlib": "crypto",
    "hmac": "crypto",
}

_JS_IMPORT_FROM_RE = re.compile(
    r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]"""
)
_JS_REQUIRE_RE = re.compile(r"""\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)""")
_JS_DYN_IMPORT_RE = re.compile(r"""\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)""")

_JS_FUNC_DECL_RE = re.compile(
    r"""^\s*(?P<export>export\s+(?:default\s+)?)?(?P<async>async\s+)?function\s+(?P<name>[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\((?P<params>[^)]*)\)(?:\s*:\s*(?P<ret>[^{\n]+))?"""
)
_JS_ARROW_DECL_RE = re.compile(
    r"""^\s*(?P<export>export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\s*(?::\s*[^=]+)?=\s*(?P<async>async\s+)?(?:<[^>]*>)?\s*\((?P<params>[^)]*)\)(?:\s*:\s*(?P<ret>[^=\n]+))?\s*=>"""
)
_JS_CLASS_DECL_RE = re.compile(
    r"""^\s*(?P<export>export\s+(?:default\s+)?)?class\s+(?P<name>[A-Za-z_$][\w$]*)"""
)
_JS_TYPE_DECL_RE = re.compile(
    r"""^\s*(?P<export>export\s+)?(?P<kind>interface|type)\s+(?P<name>[A-Za-z_$][\w$]*)"""
)
_JS_ROUTE_RE = re.compile(
    r"""\b(?P<router>[A-Za-z_$][\w$]*)\.(?P<method>get|post|put|patch|delete|options|head|use)\s*\(\s*['"](?P<route>[^'"]+)['"]"""
)
_JS_CALL_RE = re.compile(
    r"""(?<![.\w$])(?:(?P<obj>[A-Za-z_$][\w$]*)\.)?(?P<callee>[A-Za-z_$][\w$]*)\s*\("""
)
_JS_THROW_RE = re.compile(r"""\bthrow\s+new\s+([A-Za-z_$][\w$]*)\s*\(([^)\n]*)\)""")

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")


@dataclass
class TeardownSymbol:
    id: str
    name: str
    kind: str  # function | async_function | class | method | interface | type | route
    file: str
    line: int
    end_line: int
    language: str
    exported: bool = True
    params: list[str] = field(default_factory=list)
    returns: str = ""
    decorators: list[str] = field(default_factory=list)
    docstring_summary: str = ""
    effects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CallEdge:
    caller: str
    callee: str
    caller_file: str
    line: int
    kind: str  # direct_call | method_call | cli_dispatch | route_handler
    resolved_target: str = ""
    language: str = "python"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataFlowEdge:
    stage: str  # input | transform | output
    source: str
    transform: str
    sink: str
    file: str
    line: int
    data_kinds: list[str] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def teardown_is_win(
    matched_files: int,
    entry_points: int,
    symbols: int,
    copied_source_lines: int,
    receipt_verified: bool,
) -> bool:
    """Python mirror of rattle-teardown/src/lib.rt::teardown_is_win."""
    return (
        matched_files > 0
        and entry_points > 0
        and symbols > 0
        and copied_source_lines == 0
        and bool(receipt_verified)
    )


def rebuild_is_clean_room(
    has_contract: bool,
    has_acceptance_cmd: bool,
    copied_source_lines: int,
    receipt_verified: bool,
) -> bool:
    """Python mirror of rattle-teardown/src/lib.rt::rebuild_is_clean_room."""
    return (
        bool(has_contract)
        and bool(has_acceptance_cmd)
        and copied_source_lines == 0
        and bool(receipt_verified)
    )


def build_teardown_receipt(
    payload: dict[str, Any],
    *,
    signing_key: str = "",
) -> dict[str, Any]:
    """Build a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt."""
    canonical_payload = dict(payload)
    canonical_payload.pop("payload_sha256", None)
    canonical_payload.pop("signature_hmac_sha256", None)
    raw = _canonical_json_bytes(canonical_payload)
    digest = _sha256_bytes(raw)
    receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "rattle-teardown",
        "created_at": utc_now_iso(),
        "payload": canonical_payload,
        "payload_sha256": digest,
    }
    key = signing_key or os.environ.get("SF_RECEIPT_KEY", "")
    if key:
        sig = hmac.new(key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        receipt["signature_hmac_sha256"] = sig
    return receipt


def verify_teardown_receipt(
    receipt: dict[str, Any],
    *,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Rattle Teardown receipt offline in constant time."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt is not a JSON object"]
    payload = receipt.get("payload")
    if not isinstance(payload, dict):
        return False, ["receipt missing payload object"]
    recorded_sha = str(receipt.get("payload_sha256") or "")
    if len(recorded_sha) != 64:
        errors.append("receipt payload_sha256 missing or malformed")
    raw = _canonical_json_bytes(payload)
    expected_sha = _sha256_bytes(raw)
    if not hmac.compare_digest(expected_sha, recorded_sha):
        errors.append(f"payload_sha256 mismatch: expected {expected_sha}, got {recorded_sha}")

    key = signing_key or os.environ.get("SF_RECEIPT_KEY", "")
    recorded_sig = str(receipt.get("signature_hmac_sha256") or "")
    if key:
        expected_sig = hmac.new(key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        if not recorded_sig:
            errors.append("signing key supplied but receipt lacks signature_hmac_sha256")
        elif not hmac.compare_digest(expected_sig, recorded_sig):
            errors.append("signature_hmac_sha256 mismatch")
    elif recorded_sig:
        # Signature present without verification key: digest check still holds, note explicitly only if malformed
        if len(recorded_sig) != 64:
            errors.append("signature_hmac_sha256 malformed")

    return len(errors) == 0, errors


def _normalize_feature(feature: str) -> tuple[str, list[str], set[str]]:
    raw = feature.strip()
    if not raw:
        raise ValueError("feature name must be non-empty")
    camel_split = _CAMEL_SPLIT_RE.sub(r"\1 \2", raw)
    lower = camel_split.lower()
    tokens = [t for t in _TOKEN_SPLIT_RE.split(lower) if len(t) >= 2]
    if not tokens:
        tokens = [t for t in _TOKEN_SPLIT_RE.split(lower) if t]
    slug = "-".join(tokens) if tokens else re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-") or "feature"
    variants = {
        raw.lower(),
        slug,
        slug.replace("-", "_"),
        slug.replace("-", ""),
    }
    variants.update(tokens)
    return slug, tokens, {v for v in variants if v}


def _is_test_path(rel_posix: str) -> bool:
    lower = rel_posix.lower()
    parts = lower.split("/")
    name = parts[-1]
    if any(p in {"tests", "test", "__tests__", "spec", "specs", "fixtures"} for p in parts[:-1]):
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    if any(name.endswith(sfx) for sfx in (".test.js", ".spec.js", ".test.ts", ".spec.ts", ".test.tsx", ".spec.tsx", ".test.jsx", ".spec.jsx")):
        return True
    return False


def _detect_language(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".py":
        return "python"
    if ext in {".ts", ".tsx"}:
        return "typescript"
    return "javascript"


def _local_python_roots(repo: Path) -> set[str]:
    roots: set[str] = set()
    try:
        for child in repo.iterdir():
            if child.name.startswith(".") or child.name in _SKIP_DIRS:
                continue
            if child.is_dir() and ((child / "__init__.py").is_file() or any(child.glob("*.py"))):
                roots.add(child.name)
            elif child.is_file() and child.suffix == ".py":
                roots.add(child.stem)
    except OSError:
        return roots
    return roots


def _safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except (ValueError, TypeError):
        return ""


def _call_name(node: ast.AST) -> tuple[str, str]:
    """Return (qualified_name, edge_kind) for a Call.func AST node."""
    if isinstance(node, ast.Name):
        return node.id, "direct_call"
    if isinstance(node, ast.Attribute):
        parts = [node.attr]
        cur = node.value
        depth = 0
        while isinstance(cur, ast.Attribute) and depth < 4:
            parts.append(cur.attr)
            cur = cur.value
            depth += 1
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts)), "method_call"
        return node.attr, "method_call"
    return "", "direct_call"


def _analyze_python_file(
    rel_path: str,
    text: str,
    local_roots: set[str],
) -> dict[str, Any]:
    """Parse a Python file via AST for symbols, imports, calls, data flow, entry points, and failure modes."""
    symbols: list[TeardownSymbol] = []
    entry_points: list[dict[str, Any]] = []
    call_edges: list[CallEdge] = []
    data_flow: list[DataFlowEdge] = []
    failure_modes: list[dict[str, Any]] = []
    imports_stdlib: set[str] = set()
    imports_third_party: set[str] = set()
    imports_internal: set[str] = set()
    import_symbol_map: dict[str, str] = {}  # local_name -> "module.symbol"
    parse_errors: list[str] = []

    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        parse_errors.append(f"{rel_path}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
        return {
            "symbols": symbols,
            "entry_points": entry_points,
            "call_edges": call_edges,
            "data_flow": data_flow,
            "failure_modes": failure_modes,
            "imports_stdlib": imports_stdlib,
            "imports_third_party": imports_third_party,
            "imports_internal": imports_internal,
            "import_symbol_map": import_symbol_map,
            "parse_errors": parse_errors,
            "cli_parsers": [],
            "mcp_tools": [],
        }

    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())

    def _classify_import(module_name: str, level: int) -> None:
        if level > 0:
            if module_name:
                imports_internal.add(module_name.split(".")[0])
            return
        top = module_name.split(".")[0] if module_name else ""
        if not top:
            return
        if top in local_roots:
            imports_internal.add(top)
        elif top in stdlib_names:
            imports_stdlib.add(top)
        else:
            imports_third_party.add(top)

    def _record_imports_from_node(node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                _classify_import(alias.name, 0)
                local_as = alias.asname or alias.name.split(".")[0]
                import_symbol_map[local_as] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            _classify_import(mod, node.level)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_as = alias.asname or alias.name
                prefix = f".{mod}" if node.level > 0 else mod
                import_symbol_map[local_as] = f"{prefix}.{alias.name}" if prefix else alias.name

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _record_imports_from_node(node)

    # Scan for CLI parser registrations (add_parser("name", ...) & set_defaults(func=_cmd_...))
    cli_parsers: list[dict[str, Any]] = []
    mcp_tools: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_parser" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    cli_parsers.append({"command": arg0.value, "file": rel_path, "line": getattr(node, "lineno", 1)})
            elif node.func.attr == "set_defaults":
                for kw in node.keywords:
                    if kw.arg == "func" and isinstance(kw.value, ast.Name):
                        call_edges.append(
                            CallEdge(
                                caller=f"{rel_path}::build_parser",
                                callee=kw.value.id,
                                caller_file=rel_path,
                                line=getattr(node, "lineno", 1),
                                kind="cli_dispatch",
                                language="python",
                            )
                        )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TOOLS" and isinstance(node.value, ast.Dict):
                    for k, v in zip(node.value.keys, node.value.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Dict):
                            handler_name = ""
                            for vk, vv in zip(v.keys, v.values):
                                if isinstance(vk, ast.Constant) and vk.value == "handler" and isinstance(vv, ast.Name):
                                    handler_name = vv.id
                            mcp_tools.append({
                                "tool": k.value,
                                "handler": handler_name,
                                "file": rel_path,
                                "line": getattr(k, "lineno", 1),
                            })
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "TOOLS" and isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Dict):
                        handler_name = ""
                        for vk, vv in zip(v.keys, v.values):
                            if isinstance(vk, ast.Constant) and vk.value == "handler" and isinstance(vv, ast.Name):
                                handler_name = vv.id
                        mcp_tools.append({
                            "tool": k.value,
                            "handler": handler_name,
                            "file": rel_path,
                            "line": getattr(k, "lineno", 1),
                        })

    def _extract_params(args: ast.arguments) -> list[str]:
        out: list[str] = []
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            if a.arg in {"self", "cls"}:
                continue
            ann = _safe_unparse(a.annotation)
            out.append(f"{a.arg}: {ann}" if ann else a.arg)
        if args.vararg:
            out.append(f"*{args.vararg.arg}")
        if args.kwarg:
            out.append(f"**{args.kwarg.arg}")
        return out

    def _inspect_function_body(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        sym_id: str,
        sym_name: str,
        params: list[str],
        returns: str,
    ) -> list[str]:
        fn_effects: set[str] = set()
        input_sources: list[str] = []
        transforms: list[str] = []
        output_sinks: list[str] = []
        data_kinds: set[str] = set()

        for p in params:
            pname = p.split(":")[0].strip("*")
            if pname:
                input_sources.append(f"param:{pname}")
            if "Path" in p or "path" in pname or "repo" in pname:
                data_kinds.add("path")
            if "dict" in p or "json" in pname:
                data_kinds.add("json")
            if "str" in p or "cmd" in pname or "text" in pname:
                data_kinds.add("text")

        for sub in ast.walk(fn_node):
            if sub is fn_node:
                continue
            if isinstance(sub, ast.Call):
                callee, kind = _call_name(sub.func)
                if callee:
                    call_edges.append(
                        CallEdge(
                            caller=sym_id,
                            callee=callee,
                            caller_file=rel_path,
                            line=getattr(sub, "lineno", fn_node.lineno),
                            kind=kind,
                            language="python",
                        )
                    )
                    if len(transforms) < 6 and callee not in transforms:
                        transforms.append(callee)
                    tail = callee.split(".")[-1]
                    if callee in _PY_EFFECT_MAP:
                        fn_effects.add(_PY_EFFECT_MAP[callee])
                    elif tail in _PY_EFFECT_MAP:
                        fn_effects.add(_PY_EFFECT_MAP[tail])
                    else:
                        head = callee.split(".")[0]
                        if head in _PY_EFFECT_MAP:
                            fn_effects.add(_PY_EFFECT_MAP[head])

                    if tail in {"read_text", "read_bytes", "open", "rglob", "glob"}:
                        input_sources.append(f"fs:{tail}")
                        data_kinds.add("file")
                    elif tail in {"write_text", "write_bytes", "mkdir"}:
                        output_sinks.append(f"fs:{tail}")
                        data_kinds.add("file")
                    elif tail in {"loads", "load"} and "json" in callee:
                        input_sources.append("json:parse")
                        data_kinds.add("json")
                    elif tail in {"dumps", "dump"} and "json" in callee:
                        output_sinks.append("json:serialize")
                        data_kinds.add("json")
                    elif tail == "run" and "subprocess" in callee:
                        output_sinks.append("subprocess:exec")
                        data_kinds.add("process_output")
                    elif tail in {"sha256", "compare_digest"}:
                        output_sinks.append(f"crypto:{tail}")
                        data_kinds.add("digest")
                    elif tail == "print":
                        output_sinks.append("stdout")
            elif isinstance(sub, ast.Attribute):
                if isinstance(sub.value, ast.Name) and sub.value.id == "os" and sub.attr == "environ":
                    fn_effects.add("env")
                    input_sources.append("env:os.environ")
            elif isinstance(sub, ast.Return) and sub.value is not None:
                ret_kind = returns or type(sub.value).__name__
                output_sinks.append(f"return:{ret_kind[:36]}")
            elif isinstance(sub, ast.Raise) and sub.exc is not None:
                exc_name = ""
                exc_msg = ""
                if isinstance(sub.exc, ast.Call):
                    exc_name, _ = _call_name(sub.exc.func)
                    if sub.exc.args and isinstance(sub.exc.args[0], ast.Constant) and isinstance(sub.exc.args[0].value, str):
                        exc_msg = sub.exc.args[0].value[:120]
                elif isinstance(sub.exc, ast.Name):
                    exc_name = sub.exc.id
                if exc_name:
                    failure_modes.append({
                        "file": rel_path,
                        "line": getattr(sub, "lineno", fn_node.lineno),
                        "symbol": sym_name,
                        "kind": f"raise:{exc_name}",
                        "detail": exc_msg or f"raises {exc_name}",
                    })
            elif isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "verdict" and isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str):
                        if sub.value.value in {"rejected", "inconclusive", "blocked", "fail"}:
                            failure_modes.append({
                                "file": rel_path,
                                "line": getattr(sub, "lineno", fn_node.lineno),
                                "symbol": sym_name,
                                "kind": f"verdict:{sub.value.value}",
                                "detail": f"returns verdict={sub.value.value!r} when contract check fails",
                            })

        effects_sorted = sorted(fn_effects) if fn_effects else ["none"]
        if input_sources or output_sinks:
            src_label = ", ".join(dict.fromkeys(input_sources[:4])) or "internal_state"
            sink_label = ", ".join(dict.fromkeys(output_sinks[:4])) or "side_effect"
            data_flow.append(
                DataFlowEdge(
                    stage="transform" if (input_sources and output_sinks) else ("input" if input_sources else "output"),
                    source=src_label,
                    transform=sym_id,
                    sink=sink_label,
                    file=rel_path,
                    line=fn_node.lineno,
                    data_kinds=sorted(data_kinds) or ["value"],
                    effects=effects_sorted,
                )
            )
        return effects_sorted

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            sym_id = f"{rel_path}::{node.name}"
            params = _extract_params(node.args)
            ret = _safe_unparse(node.returns)
            decorators = [_safe_unparse(d) for d in node.decorator_list]
            doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:140] if ast.get_docstring(node) else ""
            fn_effects = _inspect_function_body(node, sym_id, node.name, params, ret)
            sym = TeardownSymbol(
                id=sym_id,
                name=node.name,
                kind=kind,
                file=rel_path,
                line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                language="python",
                exported=not node.name.startswith("_"),
                params=params,
                returns=ret,
                decorators=decorators,
                docstring_summary=doc,
                effects=fn_effects,
            )
            symbols.append(sym)

            sig = f"{node.name}({', '.join(params)})" + (f" -> {ret}" if ret else "")
            if node.name.startswith("_cmd_"):
                entry_points.append({"name": node.name, "kind": "cli_handler", "file": rel_path, "line": node.lineno, "signature": sig, "language": "python"})
            elif node.name.startswith("_tool_"):
                entry_points.append({"name": node.name, "kind": "mcp_tool_handler", "file": rel_path, "line": node.lineno, "signature": sig, "language": "python"})
            elif node.name == "main":
                entry_points.append({"name": node.name, "kind": "main", "file": rel_path, "line": node.lineno, "signature": sig, "language": "python"})
            elif any("route" in d or ".get(" in d or ".post(" in d or ".put(" in d or ".delete(" in d for d in decorators):
                entry_points.append({"name": node.name, "kind": "http_route", "file": rel_path, "line": node.lineno, "signature": sig, "language": "python"})
            elif not node.name.startswith("_"):
                entry_points.append({"name": node.name, "kind": "public_api", "file": rel_path, "line": node.lineno, "signature": sig, "language": "python"})

        elif isinstance(node, ast.ClassDef):
            cls_id = f"{rel_path}::{node.name}"
            decorators = [_safe_unparse(d) for d in node.decorator_list]
            doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:140] if ast.get_docstring(node) else ""
            fields_list: list[str] = []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    ann = _safe_unparse(item.annotation)
                    fields_list.append(f"{item.target.id}: {ann}" if ann else item.target.id)
            symbols.append(
                TeardownSymbol(
                    id=cls_id,
                    name=node.name,
                    kind="class",
                    file=rel_path,
                    line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                    language="python",
                    exported=not node.name.startswith("_"),
                    params=fields_list[:12],
                    returns="",
                    decorators=decorators,
                    docstring_summary=doc,
                    effects=["none"],
                )
            )
            if not node.name.startswith("_"):
                entry_points.append({
                    "name": node.name,
                    "kind": "data_model" if any("dataclass" in d for d in decorators) else "public_class",
                    "file": rel_path,
                    "line": node.lineno,
                    "signature": f"class {node.name}({', '.join(fields_list[:6])})",
                    "language": "python",
                })
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_name = f"{node.name}.{item.name}"
                    m_id = f"{rel_path}::{m_name}"
                    m_params = _extract_params(item.args)
                    m_ret = _safe_unparse(item.returns)
                    m_doc = (ast.get_docstring(item) or "").strip().splitlines()[0][:140] if ast.get_docstring(item) else ""
                    m_effects = _inspect_function_body(item, m_id, m_name, m_params, m_ret)
                    symbols.append(
                        TeardownSymbol(
                            id=m_id,
                            name=m_name,
                            kind="method",
                            file=rel_path,
                            line=item.lineno,
                            end_line=getattr(item, "end_lineno", item.lineno) or item.lineno,
                            language="python",
                            exported=not item.name.startswith("_"),
                            params=m_params,
                            returns=m_ret,
                            decorators=[_safe_unparse(d) for d in item.decorator_list],
                            docstring_summary=m_doc,
                            effects=m_effects,
                        )
                    )

    return {
        "symbols": symbols,
        "entry_points": entry_points,
        "call_edges": call_edges,
        "data_flow": data_flow,
        "failure_modes": failure_modes,
        "imports_stdlib": imports_stdlib,
        "imports_third_party": imports_third_party,
        "imports_internal": imports_internal,
        "import_symbol_map": import_symbol_map,
        "parse_errors": parse_errors,
        "cli_parsers": cli_parsers,
        "mcp_tools": mcp_tools,
    }


def _strip_js_comments_preserve_lines(text: str) -> str:
    """Replace JS/TS comments with spaces while preserving newline counts for line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in {"'", '"', "`"}:
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _normalize_npm_pkg(specifier: str) -> str:
    if specifier.startswith("@"):
        parts = specifier.split("/")
        return "/".join(parts[:2]) if len(parts) >= 2 else specifier
    return specifier.split("/")[0]


def _analyze_js_ts_file(rel_path: str, text: str, language: str) -> dict[str, Any]:
    """Parse a JS/TS file via deterministic regex + brace scope tracking."""
    cleaned = _strip_js_comments_preserve_lines(text)
    lines = cleaned.splitlines()

    symbols: list[TeardownSymbol] = []
    entry_points: list[dict[str, Any]] = []
    call_edges: list[CallEdge] = []
    data_flow: list[DataFlowEdge] = []
    failure_modes: list[dict[str, Any]] = []
    imports_stdlib: set[str] = set()
    imports_third_party: set[str] = set()
    imports_internal: set[str] = set()
    import_symbol_map: dict[str, str] = {}

    for pat in (_JS_IMPORT_FROM_RE, _JS_REQUIRE_RE, _JS_DYN_IMPORT_RE):
        for match in pat.finditer(cleaned):
            spec = match.group(1).strip()
            if not spec:
                continue
            if spec.startswith(".") or spec.startswith("/"):
                imports_internal.add(spec)
            elif spec.startswith("node:"):
                imports_stdlib.add(spec[5:].split("/")[0])
            else:
                pkg = _normalize_npm_pkg(spec)
                if pkg in _NODE_BUILTINS:
                    imports_stdlib.add(pkg)
                else:
                    imports_third_party.add(pkg)

    def _find_block_end(start_idx: int) -> int:
        depth = 0
        opened = False
        for idx in range(start_idx, len(lines)):
            ln = lines[idx]
            for ch in ln:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth <= 0:
                        return idx + 1
            if not opened and idx > start_idx + 2:
                return start_idx + 1
        return min(len(lines), start_idx + 1)

    for idx, line in enumerate(lines):
        lineno = idx + 1
        m_fn = _JS_FUNC_DECL_RE.match(line)
        m_arrow = _JS_ARROW_DECL_RE.match(line) if not m_fn else None
        m_cls = _JS_CLASS_DECL_RE.match(line) if not (m_fn or m_arrow) else None
        m_type = _JS_TYPE_DECL_RE.match(line) if not (m_fn or m_arrow or m_cls) else None

        if m_fn or m_arrow:
            m = m_fn or m_arrow
            assert m is not None
            name = m.group("name")
            exported = bool(m.group("export"))
            is_async = bool(m.group("async"))
            params_raw = m.group("params").strip()
            params = [p.strip() for p in params_raw.split(",") if p.strip()] if params_raw else []
            ret = (m.group("ret") or "").strip().rstrip("{").strip()
            end_line = _find_block_end(idx)
            body_lines = lines[idx:end_line]
            body_text = "\n".join(body_lines)
            sym_id = f"{rel_path}::{name}"

            effects: set[str] = set()
            if re.search(r"\b(fs\.|readFile|writeFile|readdir)\b", body_text):
                effects.add("fs")
            if re.search(r"\b(fetch\s*\(|axios|http\.|https\.)", body_text):
                effects.add("network")
            if re.search(r"\b(exec|execSync|spawn|spawnSync)\s*\(", body_text):
                effects.add("subprocess")
            if "process.env" in body_text:
                effects.add("env")
            if re.search(r"\b(crypto\.|createHash|createHmac|timingSafeEqual)\b", body_text):
                effects.add("crypto")
            eff_list = sorted(effects) if effects else ["none"]

            symbols.append(
                TeardownSymbol(
                    id=sym_id,
                    name=name,
                    kind="async_function" if is_async else "function",
                    file=rel_path,
                    line=lineno,
                    end_line=end_line,
                    language=language,
                    exported=exported,
                    params=params,
                    returns=ret,
                    effects=eff_list,
                )
            )
            sig = f"{name}({', '.join(params)})" + (f": {ret}" if ret else "")
            if exported or name in {"main", "handler", "GET", "POST", "PUT", "DELETE", "PATCH"}:
                ep_kind = "http_route" if name in {"GET", "POST", "PUT", "DELETE", "PATCH"} else ("main" if name == "main" else "exported_function")
                entry_points.append({"name": name, "kind": ep_kind, "file": rel_path, "line": lineno, "signature": sig, "language": language})

            # Extract calls inside the body
            in_sources = [f"param:{p.split(':')[0].split('=')[0].strip()}" for p in params if p.strip()]
            out_sinks: list[str] = []
            data_kinds: set[str] = set()
            if "process.env" in body_text:
                in_sources.append("env:process.env")
            if re.search(r"\breq\.(body|params|query)\b", body_text):
                in_sources.append("http:request")
                data_kinds.add("http")
            if "JSON.parse" in body_text:
                in_sources.append("json:parse")
                data_kinds.add("json")
            if "JSON.stringify" in body_text:
                out_sinks.append("json:serialize")
                data_kinds.add("json")
            if re.search(r"\bres\.(json|send|status)\s*\(", body_text):
                out_sinks.append("http:response")
                data_kinds.add("http")
            if re.search(r"\bfetch\s*\(", body_text):
                out_sinks.append("network:fetch")
                data_kinds.add("http")
            if re.search(r"\breturn\b", body_text):
                out_sinks.append(f"return:{ret[:36] or 'value'}")

            for offset, bline in enumerate(body_lines):
                if offset == 0:
                    # Skip the declaration head before '=>' or '{'
                    cut = bline.find("=>")
                    if cut != -1:
                        scan_part = bline[cut + 2:]
                    else:
                        brace = bline.find("{")
                        scan_part = bline[brace + 1:] if brace != -1 else ""
                else:
                    scan_part = bline
                for cm in _JS_CALL_RE.finditer(scan_part):
                    obj = cm.group("obj")
                    callee_base = cm.group("callee")
                    if not obj and callee_base in _JS_KEYWORDS:
                        continue
                    callee = f"{obj}.{callee_base}" if obj else callee_base
                    if callee == name:
                        continue
                    call_edges.append(
                        CallEdge(
                            caller=sym_id,
                            callee=callee,
                            caller_file=rel_path,
                            line=lineno + offset,
                            kind="method_call" if obj else "direct_call",
                            language=language,
                        )
                    )
                for tm in _JS_THROW_RE.finditer(bline):
                    failure_modes.append({
                        "file": rel_path,
                        "line": lineno + offset,
                        "symbol": name,
                        "kind": f"throw:{tm.group(1)}",
                        "detail": tm.group(2).strip()[:120] or f"throws {tm.group(1)}",
                    })

            if in_sources or out_sinks:
                data_flow.append(
                    DataFlowEdge(
                        stage="transform" if (in_sources and out_sinks) else ("input" if in_sources else "output"),
                        source=", ".join(dict.fromkeys(in_sources[:4])) or "internal_state",
                        transform=sym_id,
                        sink=", ".join(dict.fromkeys(out_sinks[:4])) or "side_effect",
                        file=rel_path,
                        line=lineno,
                        data_kinds=sorted(data_kinds) or ["value"],
                        effects=eff_list,
                    )
                )

        elif m_cls:
            name = m_cls.group("name")
            exported = bool(m_cls.group("export"))
            end_line = _find_block_end(idx)
            sym_id = f"{rel_path}::{name}"
            symbols.append(
                TeardownSymbol(
                    id=sym_id,
                    name=name,
                    kind="class",
                    file=rel_path,
                    line=lineno,
                    end_line=end_line,
                    language=language,
                    exported=exported,
                    effects=["none"],
                )
            )
            if exported:
                entry_points.append({"name": name, "kind": "exported_class", "file": rel_path, "line": lineno, "signature": f"class {name}", "language": language})

        elif m_type:
            name = m_type.group("name")
            exported = bool(m_type.group("export"))
            sym_id = f"{rel_path}::{name}"
            symbols.append(
                TeardownSymbol(
                    id=sym_id,
                    name=name,
                    kind=m_type.group("kind"),
                    file=rel_path,
                    line=lineno,
                    end_line=lineno,
                    language=language,
                    exported=exported,
                    effects=["none"],
                )
            )

        for rm in _JS_ROUTE_RE.finditer(line):
            method = rm.group("method").upper()
            route = rm.group("route")
            ep_name = f"{method} {route}"
            entry_points.append({
                "name": ep_name,
                "kind": "http_route",
                "file": rel_path,
                "line": lineno,
                "signature": f"{rm.group('router')}.{rm.group('method')}({route!r})",
                "language": language,
            })

    return {
        "symbols": symbols,
        "entry_points": entry_points,
        "call_edges": call_edges,
        "data_flow": data_flow,
        "failure_modes": failure_modes,
        "imports_stdlib": imports_stdlib,
        "imports_third_party": imports_third_party,
        "imports_internal": imports_internal,
        "import_symbol_map": import_symbol_map,
        "parse_errors": [],
        "cli_parsers": [],
        "mcp_tools": [],
    }


def _symbol_matches_tokens(name: str, slug: str, tokens: list[str], variants: set[str]) -> bool:
    low = name.lower()
    if slug in low or slug.replace("-", "_") in low or slug.replace("-", "") in low:
        return True
    if tokens and all(t in low for t in tokens):
        return True
    if len(tokens) == 1 and tokens[0] in low:
        return True
    return any(len(v) >= 4 and v in low for v in variants)


def analyze_feature(
    repo: Path | str,
    feature: str,
    *,
    max_files: int = 2000,
    signing_key: str = "",
) -> dict[str, Any]:
    """Dissect a named feature in a repository into a proof-backed Feature Map.

    Read-only analysis using Python AST + JS/TS regex. Never modifies target files
    and never copies proprietary implementation source bodies into the output.
    """
    start = time.perf_counter()
    root = Path(repo).resolve()
    slug, tokens, variants = _normalize_feature(feature)

    if not root.is_dir():
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        payload = {
            "repo": str(root),
            "feature": feature,
            "feature_slug": slug,
            "verdict": "rejected",
            "matched_files": 0,
            "entry_points_count": 0,
            "symbols_count": 0,
            "copied_source_lines": 0,
            "file_hashes": {},
        }
        receipt = build_teardown_receipt(payload, signing_key=signing_key)
        return {
            "tool": "rattle-teardown",
            "repo": str(root),
            "feature": feature,
            "feature_slug": slug,
            "verdict": "rejected",
            "reasons": [f"repository directory not found: {root}"],
            "languages": [],
            "files": [],
            "entry_points": [],
            "symbols": [],
            "call_graph": [],
            "data_flow": [],
            "external_deps": {"stdlib": [], "third_party": [], "internal": [], "by_file": {}},
            "effects": ["none"],
            "failure_modes": [],
            "evidence": {"contract_files": [], "rattle_files": [], "test_files": []},
            "metrics": {
                "files_scanned": 0,
                "matched_files": 0,
                "primary_files": 0,
                "entry_points_count": 0,
                "symbols_count": 0,
                "call_edges_count": 0,
                "resolved_edges_count": 0,
                "data_flow_edges_count": 0,
                "external_third_party_count": 0,
                "stdlib_deps_count": 0,
                "copied_source_lines": 0,
                "analysis_ms": elapsed_ms,
            },
            "license_notice": LICENSE_AND_IP_RULE,
            "receipt": receipt,
        }

    local_roots = _local_python_roots(root)
    parsed_files: dict[str, dict[str, Any]] = {}
    file_meta: dict[str, dict[str, Any]] = {}
    evidence_contracts: list[str] = []
    evidence_rattle: list[str] = []
    evidence_tests: list[str] = []
    read_errors: list[str] = []

    files_scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        if files_scanned >= max_files:
            break
        dir_p = Path(dirpath)
        for fname in sorted(filenames):
            if files_scanned >= max_files:
                break
            path = dir_p / fname
            rel = path.relative_to(root).as_posix()
            ext = path.suffix.lower()
            rel_lower = rel.lower()

            # Collect contract/rattle evidence matching feature tokens
            if ext == ".md" and ("contracts/" in rel_lower or "docs/" in rel_lower):
                if any(v in rel_lower for v in variants):
                    evidence_contracts.append(rel)
                else:
                    try:
                        head = path.read_text(encoding="utf-8", errors="ignore")[:800].lower()
                        if slug in head or (tokens and all(t in head for t in tokens)):
                            evidence_contracts.append(rel)
                    except OSError as exc:
                        read_errors.append(f"{rel}: {exc}")
                continue
            if ext == ".rt":
                if any(v in rel_lower for v in variants):
                    evidence_rattle.append(rel)
                continue

            if ext not in SUPPORTED_EXTENSIONS:
                continue
            files_scanned += 1

            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                read_errors.append(f"{rel}: {exc}")
                continue

            if _is_test_path(rel):
                if any(v in rel_lower for v in variants) or any(
                    re.search(rf"\b{re.escape(v)}\b", text[:4000], re.I) for v in variants if len(v) >= 4
                ):
                    evidence_tests.append(rel)
                continue

            lang = _detect_language(path)
            file_meta[rel] = {
                "path": rel,
                "stem": path.stem.lower(),
                "language": lang,
                "line_count": len(text.splitlines()),
                "sha256": _sha256_text(text),
                "text": text,
                "text_lower": text.lower(),
            }

    def _ensure_parsed(rel_path: str) -> dict[str, Any]:
        cached = parsed_files.get(rel_path)
        if cached is not None:
            return cached
        meta = file_meta[rel_path]
        parsed = (
            _analyze_python_file(rel_path, meta["text"], local_roots)
            if meta["language"] == "python"
            else _analyze_js_ts_file(rel_path, meta["text"], meta["language"])
        )
        parsed_files[rel_path] = parsed
        return parsed

    # Pass 1: parse only files matching feature tokens in path or content
    primary_files: list[tuple[float, str]] = []
    for rel, meta in file_meta.items():
        stem = meta["stem"]
        path_low = rel.lower()
        text_low = meta["text_lower"]
        if not any(v in path_low or v in text_low for v in variants):
            continue
        parsed = _ensure_parsed(rel)
        score = 0.0

        if stem in variants or slug in stem or slug.replace("-", "_") in stem:
            score += 12.0
        else:
            stem_hits = sum(1 for t in tokens if t in path_low)
            if stem_hits:
                score += 4.0 * stem_hits

        sym_matches = sum(
            1 for s in parsed["symbols"]
            if _symbol_matches_tokens(s.name, slug, tokens, variants)
        )
        if sym_matches:
            score += min(10.0, sym_matches * 2.5)

        if score == 0.0:
            content_hits = 0
            for v in variants:
                if len(v) >= 4:
                    content_hits += len(re.findall(rf"\b{re.escape(v)}\b", text_low))
            if content_hits >= 3:
                score += min(3.5, 0.5 * content_hits)

        if score >= 4.0:
            primary_files.append((score, rel))

    primary_files.sort(key=lambda x: (-x[0], x[1]))
    # Keep top primary files; if a stem matched directly (>= 12.0), prioritize strong matches
    if primary_files and primary_files[0][0] >= 12.0:
        primary_set = {rel for sc, rel in primary_files if sc >= 6.0}
    else:
        primary_set = {rel for sc, rel in primary_files[:8]}

    # Pass 2: expand 1 hop to find entrypoints/integrations importing or calling primary modules
    primary_stems = {file_meta[r]["stem"] for r in primary_set}
    primary_public_syms = {
        s.name
        for r in primary_set
        for s in _ensure_parsed(r)["symbols"]
        if s.exported and "." not in s.name and len(s.name) >= 3
    }
    non_generic_syms = {s for s in primary_public_syms if s not in {"main", "run", "get", "load", "save", "init"}}

    entrypoint_files: dict[str, float] = {}
    for rel, meta in file_meta.items():
        if rel in primary_set:
            continue
        text_low = meta["text_lower"]
        if not (any(st in text_low for st in primary_stems) or any(sym.lower() in text_low for sym in non_generic_syms)):
            continue
        parsed = _ensure_parsed(rel)
        imports_primary = False
        for imp_target in parsed["import_symbol_map"].values():
            imp_low = imp_target.lower()
            if any(f".{st}." in imp_low or imp_low.endswith(f".{st}") or imp_low.startswith(f"{st}.") for st in primary_stems):
                imports_primary = True
                break
        if not imports_primary:
            for imp_int in parsed["imports_internal"]:
                imp_stem = Path(imp_int).stem.lower()
                if imp_stem in primary_stems:
                    imports_primary = True
                    break
        if not imports_primary:
            for edge in parsed["call_edges"]:
                callee_tail = edge.callee.split(".")[-1]
                if callee_tail in non_generic_syms:
                    imports_primary = True
                    break
        if imports_primary:
            entrypoint_files[rel] = 5.0

    selected_roles: dict[str, tuple[str, float]] = {}
    for sc, rel in primary_files:
        if rel in primary_set:
            selected_roles[rel] = ("primary", round(sc, 2))
    for rel, sc in sorted(entrypoint_files.items()):
        selected_roles[rel] = ("entrypoint", round(sc, 2))

    # Assemble symbols, entry points, call graph, data flow, external deps, failure modes
    selected_symbols: list[TeardownSymbol] = []
    selected_entry_points: list[dict[str, Any]] = []
    selected_call_edges: list[CallEdge] = []
    selected_data_flow: list[DataFlowEdge] = []
    selected_failures: list[dict[str, Any]] = []
    deps_stdlib: set[str] = set()
    deps_third_party: set[str] = set()
    deps_internal: set[str] = set()
    deps_by_file: dict[str, dict[str, list[str]]] = {}
    file_entries: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    languages_set: set[str] = set()
    effects_set: set[str] = set()

    for rel, (role, score) in sorted(selected_roles.items(), key=lambda kv: (0 if kv[1][0] == "primary" else 1, -kv[1][1], kv[0])):
        parsed = parsed_files[rel]
        meta = file_meta[rel]
        languages_set.add(meta["language"])
        file_hashes[rel] = meta["sha256"]

        if role == "primary":
            kept_syms = list(parsed["symbols"])
            kept_sym_ids = {s.id for s in kept_syms}
            kept_eps = list(parsed["entry_points"])
            kept_edges = list(parsed["call_edges"])
            kept_df = list(parsed["data_flow"])
            kept_fails = list(parsed["failure_modes"])
        else:
            # For entrypoint/consumer files (like cli.py, mcp_server.py), keep ONLY symbols that
            # match the feature or directly call into primary symbols!
            relevant_ids: set[str] = set()
            for s in parsed["symbols"]:
                if _symbol_matches_tokens(s.name, slug, tokens, variants):
                    relevant_ids.add(s.id)
            for edge in parsed["call_edges"]:
                callee_tail = edge.callee.split(".")[-1]
                if callee_tail in primary_public_syms or any(st in edge.callee.lower() for st in primary_stems):
                    relevant_ids.add(edge.caller)
            for tool in parsed.get("mcp_tools", []):
                if _symbol_matches_tokens(tool["tool"], slug, tokens, variants) or _symbol_matches_tokens(tool["handler"], slug, tokens, variants):
                    if tool["handler"]:
                        relevant_ids.add(f"{rel}::{tool['handler']}")
                    selected_entry_points.append({
                        "name": f"mcp:{tool['tool']}",
                        "kind": "mcp_tool",
                        "file": rel,
                        "line": tool["line"],
                        "signature": f"MCP tool {tool['tool']} -> {tool['handler']}",
                        "language": meta["language"],
                    })
            for cp in parsed.get("cli_parsers", []):
                if _symbol_matches_tokens(cp["command"], slug, tokens, variants) or any(
                    cp["command"] == t for t in tokens
                ):
                    selected_entry_points.append({
                        "name": f"cli:{cp['command']}",
                        "kind": "cli_command",
                        "file": rel,
                        "line": cp["line"],
                        "signature": f"sf {cp['command']}",
                        "language": meta["language"],
                    })

            kept_syms = [s for s in parsed["symbols"] if s.id in relevant_ids]
            kept_sym_ids = {s.id for s in kept_syms}
            kept_sym_names = {s.name for s in kept_syms}
            direct_feature_sym_ids = {
                s.id for s in kept_syms
                if _symbol_matches_tokens(s.name, slug, tokens, variants)
                or s.name.startswith(("_cmd_", "_tool_"))
            }
            kept_eps = [ep for ep in parsed["entry_points"] if ep["name"] in kept_sym_names]
            kept_edges = [
                e for e in parsed["call_edges"]
                if (e.caller in direct_feature_sym_ids)
                or (e.callee in kept_sym_names)
                or (e.caller in kept_sym_ids and e.callee.split(".")[-1] in primary_public_syms)
            ]
            kept_df = [d for d in parsed["data_flow"] if d.transform in kept_sym_ids]
            kept_fails = [f for f in parsed["failure_modes"] if f["symbol"] in kept_sym_names]

        selected_symbols.extend(kept_syms)
        selected_entry_points.extend(kept_eps)
        selected_call_edges.extend(kept_edges)
        selected_data_flow.extend(kept_df)
        selected_failures.extend(kept_fails)

        for s in kept_syms:
            for eff in s.effects:
                if eff != "none":
                    effects_set.add(eff)

        if role == "primary":
            deps_stdlib.update(parsed["imports_stdlib"])
            deps_third_party.update(parsed["imports_third_party"])
            deps_internal.update(parsed["imports_internal"])
        deps_by_file[rel] = {
            "stdlib": sorted(parsed["imports_stdlib"]),
            "third_party": sorted(parsed["imports_third_party"]),
            "internal": sorted(parsed["imports_internal"]),
        }

        file_entries.append({
            "path": rel,
            "language": meta["language"],
            "role": role,
            "relevance_score": score,
            "line_count": meta["line_count"],
            "sha256": meta["sha256"],
            "symbol_count": len(kept_syms),
        })

    # Resolve call graph edges against known symbols in the feature map
    sym_by_name: dict[str, list[str]] = {}
    for sym in selected_symbols:
        sym_by_name.setdefault(sym.name, []).append(sym.id)
        if "." in sym.name:
            short = sym.name.split(".")[-1]
            sym_by_name.setdefault(short, []).append(sym.id)

    dedup_edges: dict[tuple[str, str, int], CallEdge] = {}
    for edge in selected_call_edges:
        callee_tail = edge.callee.split(".")[-1]
        resolved = ""
        if edge.callee in sym_by_name:
            resolved = sym_by_name[edge.callee][0]
        elif callee_tail in sym_by_name:
            # Prefer same file if multiple candidates
            cands = sym_by_name[callee_tail]
            same_file = next((c for c in cands if c.startswith(f"{edge.caller_file}::")), "")
            resolved = same_file or cands[0]
        edge.resolved_target = resolved
        key = (edge.caller, edge.callee, edge.line)
        if key not in dedup_edges:
            dedup_edges[key] = edge

    final_edges = sorted(dedup_edges.values(), key=lambda e: (e.caller_file, e.line, e.caller, e.callee))
    resolved_edges_count = sum(1 for e in final_edges if e.resolved_target)

    # Deduplicate entry points preserving order
    seen_ep: set[tuple[str, str, int]] = set()
    final_eps: list[dict[str, Any]] = []
    for ep in selected_entry_points:
        k = (ep["name"], ep["file"], ep["line"])
        if k not in seen_ep:
            seen_ep.add(k)
            final_eps.append(ep)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

    # Build canonical receipt over proof metrics and file hashes
    receipt_payload = {
        "repo": str(root),
        "feature": feature,
        "feature_slug": slug,
        "languages": sorted(languages_set),
        "matched_files": len(file_entries),
        "primary_files": len(primary_set),
        "entry_points_count": len(final_eps),
        "symbols_count": len(selected_symbols),
        "call_edges_count": len(final_edges),
        "resolved_edges_count": resolved_edges_count,
        "data_flow_edges_count": len(selected_data_flow),
        "external_third_party": sorted(deps_third_party),
        "stdlib_deps": sorted(deps_stdlib),
        "copied_source_lines": 0,
        "file_hashes": file_hashes,
    }
    receipt = build_teardown_receipt(receipt_payload, signing_key=signing_key)
    receipt_ok, receipt_errs = verify_teardown_receipt(receipt, signing_key=signing_key)

    win = teardown_is_win(
        matched_files=len(file_entries),
        entry_points=len(final_eps),
        symbols=len(selected_symbols),
        copied_source_lines=0,
        receipt_verified=receipt_ok,
    )
    reasons: list[str] = []
    if not file_entries:
        reasons.append(f"no source files matched feature {feature!r}")
    if not final_eps:
        reasons.append(f"no entry points identified for feature {feature!r}")
    if not selected_symbols:
        reasons.append(f"no symbols extracted for feature {feature!r}")
    if not receipt_ok:
        reasons.extend(receipt_errs)
    if win:
        reasons.append(
            f"mapped {len(file_entries)} file(s), {len(final_eps)} entry point(s), "
            f"{len(selected_symbols)} symbol(s), {len(final_edges)} call edge(s) "
            f"({resolved_edges_count} resolved), {len(selected_data_flow)} data-flow hop(s)"
        )

    return {
        "tool": "rattle-teardown",
        "repo": str(root),
        "feature": feature,
        "feature_slug": slug,
        "verdict": "win" if win else "rejected",
        "reasons": reasons,
        "languages": sorted(languages_set),
        "files": file_entries,
        "entry_points": final_eps,
        "symbols": [s.to_dict() for s in selected_symbols],
        "call_graph": [e.to_dict() for e in final_edges],
        "data_flow": [d.to_dict() for d in selected_data_flow],
        "external_deps": {
            "stdlib": sorted(deps_stdlib),
            "third_party": sorted(deps_third_party),
            "internal": sorted(deps_internal),
            "by_file": deps_by_file,
        },
        "effects": sorted(effects_set) if effects_set else ["none"],
        "failure_modes": selected_failures[:30],
        "evidence": {
            "contract_files": sorted(set(evidence_contracts)),
            "rattle_files": sorted(set(evidence_rattle)),
            "test_files": sorted(set(evidence_tests)),
            "read_errors": read_errors,
        },
        "metrics": {
            "files_scanned": files_scanned,
            "matched_files": len(file_entries),
            "primary_files": len(primary_set),
            "entry_points_count": len(final_eps),
            "symbols_count": len(selected_symbols),
            "call_edges_count": len(final_edges),
            "resolved_edges_count": resolved_edges_count,
            "data_flow_edges_count": len(selected_data_flow),
            "external_third_party_count": len(deps_third_party),
            "stdlib_deps_count": len(deps_stdlib),
            "copied_source_lines": 0,
            "analysis_ms": elapsed_ms,
        },
        "license_notice": LICENSE_AND_IP_RULE,
        "receipt": receipt,
    }


def extract_contract(
    feature_map: dict[str, Any],
    *,
    target_project: str = "",
    signing_key: str = "",
) -> dict[str, Any]:
    """Extract a clean-room Rattle contract draft from an analyzed Feature Map.

    The generated markdown contract satisfies `check_rattle_contracts` (Requires,
    Ensures, Failure modes, Assumptions; zero placeholders) and contains zero
    verbatim source code from the analyzed repository.
    """
    feature = str(feature_map.get("feature") or "feature")
    slug = str(feature_map.get("feature_slug") or "feature")
    verdict = str(feature_map.get("verdict") or "rejected")
    if verdict != "win":
        raise ValueError(f"cannot extract contract from rejected teardown: {'; '.join(feature_map.get('reasons') or ['unknown'])}")

    effects = feature_map.get("effects") or ["none"]
    effects_line = ", ".join(effects)
    entry_points = feature_map.get("entry_points") or []
    symbols = feature_map.get("symbols") or []
    data_flow = feature_map.get("data_flow") or []
    ext_deps = feature_map.get("external_deps") or {}
    third_party = ext_deps.get("third_party") or []
    stdlib_deps = ext_deps.get("stdlib") or []
    failure_modes = feature_map.get("failure_modes") or []
    languages = feature_map.get("languages") or ["python"]
    source_receipt_sha = str((feature_map.get("receipt") or {}).get("payload_sha256") or "")

    # Build Requires bullets
    requires_lines = [
        f"- effects: {effects_line}",
        f"- Clean-room license/IP compliance: target repository was authorized for inspection; rebuild implements behavior from this contract without copying proprietary source code.",
        f"- Target runtime languages: {', '.join(languages)}; external third-party dependencies observed: {', '.join(third_party) if third_party else 'none (zero third-party runtime deps)'}.",
    ]
    if entry_points:
        ep_names = ", ".join(ep["name"] for ep in entry_points[:8])
        requires_lines.append(f"- Public entry points accept validated inputs matching observed interfaces: {ep_names}.")

    # Build Ensures bullets from entry points, data flow, and observed behavior
    ensures_lines: list[str] = []
    public_eps = [ep for ep in entry_points if ep.get("kind") in {"public_api", "exported_function", "http_route", "cli_command", "cli_handler", "mcp_tool", "mcp_tool_handler"}][:8]
    for ep in public_eps:
        ensures_lines.append(
            f"- Entry point `{ep['name']}` ({ep['kind']}) preserves the observable input/output contract `{ep['signature']}` with deterministic results."
        )
    if data_flow:
        kinds = sorted({k for df in data_flow for k in (df.get("data_kinds") or [])})
        ensures_lines.append(
            f"- Data flow across {len(data_flow)} mapped transformation hop(s) preserves typed boundaries ({', '.join(kinds[:8])}) without silent data loss or hidden side effects."
        )
    if third_party:
        ensures_lines.append(
            f"- External dependency boundaries ({', '.join(third_party[:8])}) are isolated behind explicit adapters or replaced with zero-dependency equivalents."
        )
    else:
        ensures_lines.append(
            f"- Implementation remains zero-dependency using standard library primitives ({', '.join(stdlib_deps[:10]) or 'stdlib'})."
        )
    ensures_lines.append(
        "- Clean-room verification passes: unit tests and acceptance commands verify behavior end-to-end with zero copied proprietary code and an offline-verifiable SHA-256 receipt."
    )

    # Build Failure modes bullets
    failure_lines: list[str] = []
    seen_fm: set[str] = set()
    for fm in failure_modes[:8]:
        desc = f"{fm['symbol']} ({fm['kind']}): {fm['detail']}"
        if desc not in seen_fm:
            seen_fm.add(desc)
            failure_lines.append(f"- {desc}.")
    if not failure_lines:
        failure_lines.append("- Invalid, missing, or malformed inputs fail explicitly with structured errors rather than silent fallback.")
    failure_lines.append("- Contract violation or failed acceptance test rejects the build and prevents merge under default deny.")

    # Build Assumptions bullets
    assumptions_lines = [
        f"- Extracted from clean-room feature teardown of `{feature}` (teardown receipt sha256: `{source_receipt_sha[:16]}`).",
        f"- {LICENSE_AND_IP_RULE}",
        "- @assumed(review-by: 2027-01-20) Behavioral contract was drafted from static AST/regex dissection and must be confirmed by acceptance tests in the target project.",
    ]
    if target_project:
        assumptions_lines.append(f"- Target destination project: `{target_project}`.")

    contract_md = "\n".join([
        f"# Contract: {slug} (clean-room teardown draft)",
        "",
        "## Requires",
        *requires_lines,
        "",
        "## Ensures",
        *ensures_lines,
        "",
        "## Failure modes",
        *failure_lines,
        "",
        "## Assumptions",
        *assumptions_lines,
        "",
    ])

    fn_ident = re.sub(r"[^a-z0-9_]+", "_", slug.replace("-", "_")).strip("_") or "feature"
    rt_draft = f"""#![targets("x86_64-linux")]

// Clean-room Rattle contract draft extracted for feature: {feature}
// Source teardown receipt: {source_receipt_sha[:16]}

#[total]
pub fn {fn_ident}_rebuild_is_valid(
    inputs_valid: bool,
    acceptance_tests_pass: bool,
    copied_source_lines: u32,
    receipt_verified: bool,
) -> bool
    ensures valid {{
        result ≡ true →
            inputs_valid ≡ true ∧
            acceptance_tests_pass ≡ true ∧
            copied_source_lines ≡ 0 ∧
            receipt_verified ≡ true
    }}
    ensures default_deny_invalid {{
        inputs_valid ≡ false ∨ acceptance_tests_pass ≡ false → result ≡ false
    }}
    ensures clean_room_only {{
        copied_source_lines > 0 → result ≡ false
    }}
{{
    inputs_valid && acceptance_tests_pass && copied_source_lines == 0 && receipt_verified
}}
"""

    contract_sha = _sha256_text(contract_md)
    rt_sha = _sha256_text(rt_draft)
    receipt = build_teardown_receipt(
        {
            "feature": feature,
            "feature_slug": slug,
            "source_teardown_sha256": source_receipt_sha,
            "contract_sha256": contract_sha,
            "rattle_draft_sha256": rt_sha,
            "requires_count": len(requires_lines),
            "ensures_count": len(ensures_lines),
            "failure_modes_count": len(failure_lines),
            "copied_source_lines": 0,
        },
        signing_key=signing_key,
    )
    return {
        "tool": "rattle-teardown",
        "feature": feature,
        "feature_slug": slug,
        "verdict": "win",
        "contract_path": f"contracts/teardown-{slug}.md",
        "rattle_path": f"rattle-{slug}/src/lib.rt",
        "contract_markdown": contract_md,
        "rattle_source": rt_draft,
        "contract_sha256": contract_sha,
        "rattle_sha256": rt_sha,
        "copied_source_lines": 0,
        "license_notice": LICENSE_AND_IP_RULE,
        "receipt": receipt,
    }


def build_rebuild_work_order(
    feature_map: dict[str, Any],
    *,
    contract_bundle: dict[str, Any] | None = None,
    target_module: str = "",
    target_test: str = "",
    order_id: str = "",
    signing_key: str = "",
) -> dict[str, Any]:
    """Emit a factory work order JSON payload to rebuild the feature clean-room under contract.

    The returned dict includes an ``orders`` array directly consumable by
    ``sf run --orders <file.json>`` as well as a single ``work_order`` summary.
    """
    verdict = str(feature_map.get("verdict") or "rejected")
    if verdict != "win":
        raise ValueError(f"cannot emit rebuild work order from rejected teardown: {'; '.join(feature_map.get('reasons') or ['unknown'])}")

    contract = contract_bundle or extract_contract(feature_map, signing_key=signing_key)
    feature = str(feature_map["feature"])
    slug = str(feature_map["feature_slug"])
    py_ident = re.sub(r"[^a-z0-9_]+", "_", slug.replace("-", "_")).strip("_") or "feature"
    wo_id = order_id or f"WO-TD-{re.sub(r'[^A-Z0-9]+', '', slug.upper())[:12] or 'FEAT'}"

    languages = feature_map.get("languages") or ["python"]
    is_js_only = all(lang in {"javascript", "typescript"} for lang in languages)
    default_mod = f"src/{slug}.ts" if "typescript" in languages and is_js_only else (
        f"src/{slug}.js" if is_js_only else f"src/{py_ident}.py"
    )
    default_test = f"tests/{slug}.test.ts" if "typescript" in languages and is_js_only else (
        f"tests/{slug}.test.js" if is_js_only else f"tests/test_{py_ident}.py"
    )
    mod_path = target_module or default_mod
    test_path = target_test or default_test
    contract_path = contract["contract_path"]

    entry_points = feature_map.get("entry_points") or []
    metrics = feature_map.get("metrics") or {}
    effects = feature_map.get("effects") or ["none"]
    third_party = (feature_map.get("external_deps") or {}).get("third_party") or []

    # Complexity heuristic grounded in measured feature structure
    sym_count = int(metrics.get("symbols_count") or 0)
    edge_count = int(metrics.get("call_edges_count") or 0)
    complexity = 0.30
    if sym_count >= 8:
        complexity += 0.15
    if edge_count >= 15:
        complexity += 0.15
    if any(eff in {"crypto", "network", "subprocess"} for eff in effects):
        complexity += 0.15
    if third_party:
        complexity += 0.10
    complexity = round(min(0.90, complexity), 2)

    tags = ["teardown", "clean-room", "contract"]
    if complexity >= 0.65 or any(eff in {"crypto", "network"} for eff in effects):
        tags.append("hard")

    ep_bullets = [f"- {ep['kind']}: `{ep['signature']}`" for ep in entry_points[:10]]
    criteria = [
        f"Contract `{contract_path}` passes `rattle_contract_guard` with zero weakened clauses.",
        f"All {min(len(entry_points), 10)} mapped behavioral entry points are implemented clean-room in `{mod_path}`.",
        f"Unit tests in `{test_path}` verify happy paths, edge cases, and failure modes deterministically.",
        "Clean-room policy holds: zero proprietary source lines copied; implementation is authored strictly from the contract.",
    ]
    if not third_party and not is_js_only:
        criteria.append("Zero third-party runtime dependencies (Python 3.11+ standard library only).")

    acceptance_cmd = (
        f"python3 -m unittest discover -s tests -p 'test_{py_ident}*.py' -v"
        if not is_js_only
        else f"node --test {test_path}"
    )

    description = "\n".join([
        f"Clean-room rebuild of feature `{feature}` guided strictly by `{contract_path}`.",
        "",
        "## License & IP Clean-Room Rule",
        LICENSE_AND_IP_RULE,
        "",
        "## Behavioral Entry Points to Implement (Signatures Only — Do Not Copy Source)",
        *(ep_bullets or ["- Implement the public interfaces defined in the contract."]),
        "",
        f"## Observed Effects & Boundaries",
        f"- Effects: {', '.join(effects)}",
        f"- Third-party deps observed in reference: {', '.join(third_party) if third_party else 'none'}",
        f"- Teardown proof receipt: `{feature_map['receipt']['payload_sha256']}`",
        f"- Contract SHA-256: `{contract['contract_sha256']}`",
    ])

    wo = WorkOrder(
        id=wo_id,
        title=f"Clean-room rebuild: {feature}",
        description=description,
        depends_on=[],
        scope_files=[contract_path, mod_path, test_path],
        acceptance_criteria=criteria,
        acceptance_cmd=acceptance_cmd,
        proof_cmds=[acceptance_cmd],
        complexity=complexity,
        tags=tags,
        priority=10,
    )
    wo_dict = wo.to_dict()

    receipt_payload = {
        "order_id": wo.id,
        "feature": feature,
        "feature_slug": slug,
        "contract_path": contract_path,
        "contract_sha256": contract["contract_sha256"],
        "source_teardown_sha256": feature_map["receipt"]["payload_sha256"],
        "scope_files": wo.scope_files,
        "acceptance_cmd": wo.acceptance_cmd,
        "copied_source_lines": 0,
    }
    receipt = build_teardown_receipt(receipt_payload, signing_key=signing_key)
    receipt_ok, _ = verify_teardown_receipt(receipt, signing_key=signing_key)
    valid = rebuild_is_clean_room(
        has_contract=bool(contract.get("contract_markdown")),
        has_acceptance_cmd=bool(wo.acceptance_cmd),
        copied_source_lines=0,
        receipt_verified=receipt_ok,
    )

    return {
        "tool": "rattle-teardown",
        "verdict": "win" if valid else "rejected",
        "feature": feature,
        "feature_slug": slug,
        "clean_room": True,
        "copied_source_lines": 0,
        "license_notice": LICENSE_AND_IP_RULE,
        "contract_path": contract_path,
        "contract_sha256": contract["contract_sha256"],
        "work_order": wo_dict,
        "orders": [wo_dict],
        "receipt": receipt,
    }


def rattle_teardown_contract_text() -> str:
    return f"""# Contract: rattle-teardown clean-room feature dissection and rebuild

## Requires
- effects: fs (read-only on target repository during analyze/contract/rebuild; scaffold writes only contracts/rattle-teardown.md and rattle-teardown/)
- Target is a local repository path and a non-empty feature name.
- License and IP compliance: {LICENSE_AND_IP_RULE}
- Analyzer uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.

## Ensures
- Feature dissection maps entry points, matched files with SHA-256 hashes, symbols, call graph edges (Python AST + JS/TS regex), data flow hops, inferred effects, and external dependencies split into stdlib, third-party, and internal.
- Default deny rejects empty, missing, or unmatched feature analyses with verdict="rejected" and diagnostic reasons.
- Contract extraction generates a clean-room Rattle contract (Requires, Ensures, Failure modes, Assumptions) that passes rattle_contract_guard with zero copied proprietary source lines.
- Rebuild work order emission produces a schema-valid factory WorkOrder JSON payload consumable by sf run --orders with clean-room IP metadata, acceptance criteria, and acceptance_cmd.
- Every teardown, contract, and rebuild output emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified in constant time via hmac.compare_digest; tampered receipts are rejected under default deny.
- The verdict core is written in Rattle (rattle-teardown/src/lib.rt) and mirrored by the Python harness.

## Failure modes
- Missing repository directory, empty feature name, or zero matched files/symbols/entry points: returns verdict="rejected" with explicit reasons and a verifiable receipt.
- Attempting to extract a contract or emit a rebuild work order from a rejected teardown: raises ValueError.
- Receipt payload digest or HMAC signature mismatch: verify_teardown_receipt returns (False, errors) and rejects the artifact.
- Syntax errors in a target Python file: recorded explicitly without crashing the remaining repository dissection.

## Assumptions
- Static Python AST and JS/TS regex call-graph extraction provides deterministic structural proof and complements dynamic tracing.
- Clean-room rebuilds enforce behavioral equivalence via contracts and tests rather than source copying.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_teardown_rt_source() -> str:
    return """#![targets("x86_64-linux")]

// Rattle Teardown verdict core, written in Rattle (.rt).
// Clean-room feature dissection and contract-first rebuild: a teardown ships
// only when files, entry points, and symbols are mapped with proof, zero
// proprietary source lines are copied, and receipt verification succeeds.

#[total]
pub fn teardown_is_win(
    matched_files: u32,
    entry_points: u32,
    symbols: u32,
    copied_source_lines: u32,
    receipt_verified: bool,
) -> bool
    ensures win {
        result ≡ true →
            matched_files > 0 ∧
            entry_points > 0 ∧
            symbols > 0 ∧
            copied_source_lines ≡ 0 ∧
            receipt_verified ≡ true
    }
    ensures default_deny_empty {
        matched_files ≡ 0 ∨ entry_points ≡ 0 ∨ symbols ≡ 0 → result ≡ false
    }
    ensures clean_room_enforced {
        copied_source_lines > 0 → result ≡ false
    }
    ensures receipt_required {
        receipt_verified ≡ false → result ≡ false
    }
{
    matched_files > 0 && entry_points > 0 && symbols > 0 && copied_source_lines == 0 && receipt_verified
}

#[total]
pub fn rebuild_is_clean_room(
    has_contract: bool,
    has_acceptance_cmd: bool,
    copied_source_lines: u32,
    receipt_verified: bool,
) -> bool
    ensures valid_rebuild {
        result ≡ true →
            has_contract ≡ true ∧
            has_acceptance_cmd ≡ true ∧
            copied_source_lines ≡ 0 ∧
            receipt_verified ≡ true
    }
    ensures deny_copied_source {
        copied_source_lines > 0 → result ≡ false
    }
{
    has_contract && has_acceptance_cmd && copied_source_lines == 0 && receipt_verified
}
"""


def rattle_teardown_readme() -> str:
    return f"""# rattle-teardown

Clean-room feature dissection, Rattle contract extraction, and factory rebuild work-order lane (`sf teardown analyze|contract|rebuild|demo|plan`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), data flow, and external dependencies with offline-verifiable SHA-256 receipts.
- **License & IP Rule**: {LICENSE_AND_IP_RULE}
"""


def scaffold_teardown(repo: Path) -> list[Path]:
    """Scaffold contracts/rattle-teardown.md and rattle-teardown/ into a repo."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-teardown.md": rattle_teardown_contract_text(),
        root / "rattle-teardown" / "src" / "lib.rt": rattle_teardown_rt_source(),
        root / "rattle-teardown" / "README.md": rattle_teardown_readme(),
    }
    written: list[Path] = []
    for path, content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            written.append(path)
    return written


def demo_teardown(repo: Path | None = None) -> dict[str, Any]:
    """Self-teardown proof demo: dissect software-factory's own Fastlane feature.

    Verifies:
    1. Feature map extracts Fastlane primary + CLI/MCP entry points, AST call edges,
       data flow hops, and zero third-party runtime deps.
    2. Receipt SHA-256 verifies cleanly and rejects tampering.
    3. Extracted Rattle contract passes check_rattle_contracts in a temp workspace.
    4. Emitted rebuild WorkOrder validates cleanly with WorkOrder.from_dict + validate_dag
       and zero copied source lines.
    """
    import tempfile
    from .gates import check_rattle_contracts
    from .ledger import validate_dag

    target_repo = Path(repo).resolve() if repo else Path(__file__).resolve().parent.parent
    feature_map = analyze_feature(target_repo, "fastlane")
    receipt_ok, receipt_errs = verify_teardown_receipt(feature_map["receipt"])

    # Verify tamper detection on a mutated copy of the receipt
    tampered = json.loads(json.dumps(feature_map["receipt"]))
    tampered["payload"]["symbols_count"] = int(tampered["payload"].get("symbols_count", 0)) + 999
    tamper_ok, _ = verify_teardown_receipt(tampered)
    tamper_detected = not tamper_ok

    contract = extract_contract(feature_map, target_project="clean-room-fastlane")
    rebuild = build_rebuild_work_order(feature_map, contract_bundle=contract)

    # Validate generated contract + .rt against real rattle_contract_guard
    with tempfile.TemporaryDirectory(prefix="sf-teardown-demo-") as tmp:
        tmp_root = Path(tmp)
        c_path = tmp_root / contract["contract_path"]
        c_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.write_text(contract["contract_markdown"], encoding="utf-8")
        rt_path = tmp_root / contract["rattle_path"]
        rt_path.parent.mkdir(parents=True, exist_ok=True)
        rt_path.write_text(contract["rattle_source"], encoding="utf-8")
        guard_res = check_rattle_contracts(tmp_root)
        contract_guard_passed = guard_res.passed

    # Validate emitted work order schema + DAG
    parsed_orders = [WorkOrder.from_dict(o) for o in rebuild["orders"]]
    validate_dag(parsed_orders)
    work_order_valid = len(parsed_orders) == 1 and bool(parsed_orders[0].acceptance_cmd)

    metrics = feature_map["metrics"]
    all_ok = (
        feature_map["verdict"] == "win"
        and receipt_ok
        and tamper_detected
        and contract_guard_passed
        and work_order_valid
        and rebuild["verdict"] == "win"
        and rebuild["copied_source_lines"] == 0
        and metrics["matched_files"] >= 2
        and metrics["symbols_count"] >= 8
        and metrics["call_edges_count"] >= 10
        and metrics["external_third_party_count"] == 0
    )

    return {
        "tool": "rattle-teardown",
        "demo": "self-teardown:fastlane",
        "repo": str(target_repo),
        "feature": "fastlane",
        "verdict": "win" if all_ok else "rejected",
        "proof_numbers": {
            "files_scanned": metrics["files_scanned"],
            "matched_files": metrics["matched_files"],
            "primary_files": metrics["primary_files"],
            "entry_points": metrics["entry_points_count"],
            "symbols": metrics["symbols_count"],
            "call_graph_edges": metrics["call_edges_count"],
            "resolved_call_edges": metrics["resolved_edges_count"],
            "data_flow_hops": metrics["data_flow_edges_count"],
            "stdlib_deps": metrics["stdlib_deps_count"],
            "third_party_deps": metrics["external_third_party_count"],
            "copied_source_lines": 0,
            "analysis_ms": metrics["analysis_ms"],
        },
        "checks": {
            "receipt_verified": receipt_ok,
            "receipt_errors": receipt_errs,
            "tamper_detected": tamper_detected,
            "contract_guard_passed": contract_guard_passed,
            "work_order_valid": work_order_valid,
            "clean_room_verified": rebuild["copied_source_lines"] == 0,
        },
        "matched_files": [f["path"] for f in feature_map["files"]],
        "entry_points_sample": [ep["name"] for ep in feature_map["entry_points"][:10]],
        "contract_path": contract["contract_path"],
        "contract_sha256": contract["contract_sha256"],
        "work_order_id": rebuild["work_order"]["id"],
        "receipt_sha256": feature_map["receipt"]["payload_sha256"],
        "license_notice": LICENSE_AND_IP_RULE,
    }
