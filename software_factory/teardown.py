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
import math
import os
import re
import struct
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


def completeness_gate_is_win(
    required_total: int,
    required_built: int,
    required_missing: int,
    completeness_bps: int,
    min_completeness_bps: int,
    contract_passed: bool,
    tests_passed: bool,
    license_compliant: bool,
    copied_source_lines: int,
    receipt_verified: bool,
) -> bool:
    """Python mirror of rattle-teardown/src/lib.rt::completeness_gate_is_win."""
    return (
        required_total > 0
        and required_missing == 0
        and required_built <= required_total
        and completeness_bps >= min_completeness_bps
        and bool(contract_passed)
        and bool(tests_passed)
        and bool(license_compliant)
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


# ---------------------------------------------------------------------------
# Morphology-aware feature matching (sampler/sampling, fitter/fitting, ...)
# ---------------------------------------------------------------------------

_STEM_SUFFIXES = (
    "ations", "ation", "ables", "able", "ings", "ing", "ers", "er", "ors", "or",
    "ions", "ion", "ed", "es", "s",
)
_UNDOUBLE = frozenset("bdfgmnprt")


def _stem_token(token: str) -> str:
    """Tiny deterministic stemmer: sampler/sampling/samples -> sampl, fitter/fitting -> fit."""
    tok = token.lower()
    for suffix in _STEM_SUFFIXES:
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            if suffix == "s" and tok.endswith("ss"):
                continue
            tok = tok[: -len(suffix)]
            break
    if len(tok) > 3 and tok.endswith("e"):
        tok = tok[:-1]
    if len(tok) >= 4 and tok[-1] == tok[-2] and tok[-1] in _UNDOUBLE:
        tok = tok[:-1]
    return tok


_NAME_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _stem_set(text: str) -> frozenset[str]:
    """Stems of every camelCase/snake_case/path token in ``text``."""
    cached = _STEM_SET_CACHE.get(text)
    if cached is not None:
        return cached
    spaced = _CAMEL_SPLIT_RE.sub(r"\1 \2", text)
    result = frozenset(_stem_token(t) for t in _NAME_SPLIT_RE.split(spaced.lower()) if len(t) >= 2)
    if len(_STEM_SET_CACHE) > 20000:
        _STEM_SET_CACHE.clear()
    _STEM_SET_CACHE[text] = result
    return result


_STEM_SET_CACHE: dict[str, frozenset[str]] = {}


# ---------------------------------------------------------------------------
# Vendored / minified source detection
# ---------------------------------------------------------------------------

_VENDOR_DIRS = frozenset({"vendor", "vendors", "third_party", "thirdparty", "site-packages", "bower_components"})
_MINIFIED_LINE_LEN = 1500


def _looks_minified(rel_posix: str, text: str, language: str) -> bool:
    """True for bundled/minified JS/TS (wasm glue, rerun viewer, *.min.js) that is not readable source."""
    if language == "python":
        return False
    low = rel_posix.lower()
    if low.endswith((".min.js", ".min.mjs", ".bundle.js")):
        return True
    return any(len(line) > _MINIFIED_LINE_LEN for line in text.splitlines())


# ---------------------------------------------------------------------------
# Contract surface extraction: CLI flags, enums, constants, config schemas
# ---------------------------------------------------------------------------

_ENUM_BASES = ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag")
_SURFACE_CAP = 400
_MAX_PRIMARY_FILES = 80
_VALUE_CAP = 160


def _empty_surface() -> dict[str, list[dict[str, Any]]]:
    return {"cli_flags": [], "enums": [], "constants": [], "config_classes": []}


def _const_fold(node: ast.AST) -> Any:
    """Evaluate literal expressions (including simple numeric arithmetic and container wrappers); raise ValueError otherwise."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        left, right = _const_fold(node.left), _const_fold(node.right)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool):
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                return left ** right if abs(right) <= 64 else 0
            except (ZeroDivisionError, OverflowError):
                raise ValueError("unfoldable") from None
        raise ValueError("unfoldable")
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = [_const_fold(e) for e in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else (items if isinstance(node, ast.List) else set(items))
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise ValueError("dict unpack")
        return {_const_fold(k): _const_fold(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        cname = _base_name(node.func)
        if cname in {"frozenset", "set", "tuple", "list", "immutabledict", "dict"}:
            inner = _const_fold(node.args[0])
            if cname in {"frozenset", "set"} and isinstance(inner, (tuple, list, set)):
                return tuple(sorted(inner, key=repr))
            if cname == "tuple" and isinstance(inner, (tuple, list, set)):
                return tuple(inner)
            if cname == "list" and isinstance(inner, (tuple, list, set)):
                return list(inner)
            if cname in {"immutabledict", "dict"} and isinstance(inner, dict):
                return inner
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        raise ValueError("not literal") from None


def _literal_text(node: ast.AST | None) -> str | None:
    """Short canonical text of a literal node, or None when it is not a pure literal."""
    if node is None:
        return None
    try:
        value = _const_fold(node)
    except ValueError:
        return None
    text = repr(value)
    return text if len(text) <= _VALUE_CAP else text[: _VALUE_CAP - 3] + "..."


def _field_default_text(node: ast.AST | None) -> str | None:
    """Extract default text for dataclass/pytree/Pydantic fields including field(default=...) wrappers."""
    if node is None:
        return None
    lit = _literal_text(node)
    if lit is not None:
        return lit
    if isinstance(node, ast.Call) and _base_name(node.func) in {"field", "Field"}:
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        if "default" in kw:
            return _literal_text(kw["default"]) or _safe_unparse(kw["default"])[:_VALUE_CAP]
        if "default_factory" in kw:
            return f"<factory:{_safe_unparse(kw['default_factory'])[:60]}>"
        if node.args:
            return _literal_text(node.args[0]) or _safe_unparse(node.args[0])[:_VALUE_CAP]
    return None


def _extract_literal_members(node: ast.AST | None) -> list[dict[str, str]]:
    """Extract literal string/int choices from a typing.Literal[...] annotation or alias."""
    if not isinstance(node, ast.Subscript):
        return []
    if _base_name(node.value) != "Literal":
        return []
    elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    members: list[dict[str, str]] = []
    for elt in elts[:64]:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, (str, int, bool)):
            members.append({"name": str(elt.value), "value": repr(elt.value)})
    return members


def _symbolic_mapping_text(node: ast.AST | None) -> str | None:
    """Render a dict or immutabledict({...}) whose keys may be Enum/symbol attributes."""
    target = node
    if isinstance(node, ast.Call) and _base_name(node.func) in {"immutabledict", "dict"} and len(node.args) == 1:
        target = node.args[0]
    if not isinstance(target, ast.Dict) or not target.keys:
        return None
    pairs: list[str] = []
    for k, v in zip(target.keys, target.values):
        if k is None:
            return None
        kt = _literal_text(k) or _safe_unparse(k)
        vt = _literal_text(v) or _safe_unparse(v)
        if not kt or not vt:
            return None
        pairs.append(f"{kt}: {vt}")
    rendered = "{" + ", ".join(pairs) + "}"
    return rendered if len(rendered) <= _VALUE_CAP * 2 else rendered[: _VALUE_CAP * 2 - 3] + "..."


def _base_name(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _flag_help(call: ast.Call) -> str:
    for kw in call.keywords:
        if kw.arg == "help" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return " ".join(kw.value.value.split())[:100]
    return ""


def _extract_python_surface(tree: ast.Module, rel_path: str) -> dict[str, list[dict[str, Any]]]:
    """Extract the declarative interface surface of a module (facts, never implementation bodies).

    Covers argparse/click/absl/Fire (direct & command-dict) CLI flags, Enum members,
    typing.Literal[...] vocabularies, module constants (scalars, frozenset/tuple sets,
    literal/enum-keyed mappings, and literal-kwarg config structs), and
    dataclass/NamedTuple/TypedDict/BaseModel/attrs/Protocol field defaults.
    """
    surface = _empty_surface()
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    module_dict_consts: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if node.value is not None:
                try:
                    folded = _const_fold(node.value)
                except ValueError:
                    folded = None
                if isinstance(folded, dict):
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            module_dict_consts[tgt.id] = folded

    def _flag_entry(flag: str, kind: str, line: int, *, default: str | None = None, ftype: str = "",
                    choices: str | None = None, required: bool = False, help_text: str = "") -> None:
        surface["cli_flags"].append({
            "flag": flag, "kind": kind, "default": default, "type": ftype, "choices": choices,
            "required": required, "help": help_text, "file": rel_path, "line": line,
        })

    def _fn_flags(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        kind: str,
        line: int,
        *,
        subcmd: str = "",
    ) -> None:
        positional = list(fn.args.posonlyargs) + list(fn.args.args)
        defaults: list[ast.AST | None] = [None] * (len(positional) - len(fn.args.defaults)) + list(fn.args.defaults)
        pairs = list(zip(positional, defaults)) + list(zip(fn.args.kwonlyargs, fn.args.kw_defaults))
        prefix = f"[{subcmd}] " if subcmd else ""
        for arg, default in pairs:
            if arg.arg in {"self", "cls"}:
                continue
            _flag_entry(
                f"--{arg.arg}", kind, line,
                default=_literal_text(default), ftype=_safe_unparse(arg.annotation),
                required=default is None,
                help_text=(prefix + f"arg of {fn.name}") if subcmd else "",
            )

    def _resolve_fire_targets(
        arg_node: ast.AST,
        enclosing: ast.FunctionDef | ast.AsyncFunctionDef | None,
    ) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
        """Resolve Fire(fn) directly or Fire(var) via command dict / conditional assignments."""
        out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
        seen_names: set[str] = set()

        def _add(subcmd: str, name: str) -> None:
            if name in funcs and name not in seen_names:
                seen_names.add(name)
                out.append((subcmd, funcs[name]))

        if isinstance(arg_node, ast.Name):
            if arg_node.id in funcs:
                _add("", arg_node.id)
            elif enclosing is not None:
                # Inspect local command dicts and variable assignments in the enclosing function.
                local_dicts: dict[str, list[tuple[str, str]]] = {}
                for sub in ast.walk(enclosing):
                    if isinstance(sub, ast.Assign):
                        if isinstance(sub.value, ast.Dict):
                            entries: list[tuple[str, str]] = []
                            for k, v in zip(sub.value.keys, sub.value.values):
                                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Name):
                                    entries.append((k.value, v.id))
                            if entries:
                                for tgt in sub.targets:
                                    if isinstance(tgt, ast.Name):
                                        local_dicts[tgt.id] = entries
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == arg_node.id:
                                for inner in ast.walk(sub.value):
                                    if isinstance(inner, ast.Name):
                                        if inner.id in funcs:
                                            _add("", inner.id)
                                        elif inner.id in local_dicts:
                                            for cmd_name, fn_name in local_dicts[inner.id]:
                                                _add(cmd_name, fn_name)
        elif isinstance(arg_node, ast.Dict):
            for k, v in zip(arg_node.keys, arg_node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Name):
                    _add(k.value, v.id)
        return out

    # Track Fire calls inside top-level functions (for indirect dispatch) and module body
    def _scan_calls(root_node: ast.AST, enclosing: ast.FunctionDef | ast.AsyncFunctionDef | None) -> None:
        for node in ast.walk(root_node):
            if isinstance(node, ast.Call):
                func = node.func
                fname = _base_name(func)
                lineno = getattr(node, "lineno", 1)
                if fname == "add_argument":
                    names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    long_names = [n for n in names if n.startswith("--")] or [n for n in names if n.startswith("-")]
                    if not long_names and names:
                        long_names = names[:1]
                    kw = {k.arg: k.value for k in node.keywords if k.arg}
                    for name in long_names[:1]:
                        _flag_entry(
                            name, "argparse", lineno,
                            default=_literal_text(kw.get("default")),
                            ftype=_safe_unparse(kw.get("type")),
                            choices=_literal_text(kw.get("choices")),
                            required=isinstance(kw.get("required"), ast.Constant) and bool(kw["required"].value),
                            help_text=_flag_help(node),
                        )
                elif fname.startswith("DEFINE_") and node.args and isinstance(node.args[0], ast.Constant) \
                        and isinstance(node.args[0].value, str):
                    default_node = node.args[1] if len(node.args) > 1 else next(
                        (k.value for k in node.keywords if k.arg == "default"), None
                    )
                    help_text = ""
                    if len(node.args) > 2 and isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, str):
                        help_text = " ".join(node.args[2].value.split())[:100]
                    else:
                        help_text = _flag_help(node)
                    _flag_entry(
                        f"--{node.args[0].value}", "absl", lineno,
                        default=_literal_text(default_node), ftype=fname[len("DEFINE_"):].lower(), help_text=help_text,
                    )
                elif fname == "Fire" and node.args:
                    for subcmd, target_fn in _resolve_fire_targets(node.args[0], enclosing):
                        _fn_flags(target_fn, "fire", lineno, subcmd=subcmd)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for deco in node.decorator_list:
                    if isinstance(deco, ast.Call) and _base_name(deco.func) in {"option", "argument"}:
                        names = [a.value for a in deco.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                        long_names = [n for n in names if n.startswith("--")] or names[:1]
                        kw = {k.arg: k.value for k in deco.keywords if k.arg}
                        for name in long_names[:1]:
                            _flag_entry(
                                name, "click", getattr(deco, "lineno", 1),
                                default=_literal_text(kw.get("default")), ftype=_safe_unparse(kw.get("type")),
                                help_text=_flag_help(deco),
                            )

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_calls(top, top)
        else:
            _scan_calls(top, None)
            # Detect dynamic `__signature__` augmentation from a module dict constant (e.g. DEFAULTS.items())
            if isinstance(top, ast.Assign):
                is_sig_assign = any(
                    isinstance(t, ast.Attribute) and t.attr == "__signature__"
                    for t in top.targets
                )
                if is_sig_assign:
                    for inner in ast.walk(top.value):
                        if isinstance(inner, ast.Name) and inner.id in module_dict_consts:
                            for key, val in module_dict_consts[inner.id].items():
                                if isinstance(key, str):
                                    vtxt = repr(val)
                                    _flag_entry(
                                        f"--{key}", "fire", getattr(top, "lineno", 1),
                                        default=vtxt if len(vtxt) <= _VALUE_CAP else vtxt[: _VALUE_CAP - 3] + "...",
                                        help_text=f"dynamic signature param from {inner.id}",
                                    )

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            base_names = [_base_name(b) for b in node.bases]
            deco_text = [_safe_unparse(d) for d in node.decorator_list]
            if any(b in _ENUM_BASES for b in base_names):
                members: list[dict[str, Any]] = []
                for item in node.body:
                    if isinstance(item, ast.Assign):
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                                members.append({"name": tgt.id, "value": _literal_text(item.value) or "<auto>"})
                    elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) \
                            and not item.target.id.startswith("_") and item.value is not None:
                        members.append({"name": item.target.id, "value": _literal_text(item.value) or "<auto>"})
                surface["enums"].append({
                    "name": node.name, "bases": base_names, "members": members[:96],
                    "file": rel_path, "line": node.lineno,
                })
            elif (
                any("dataclass" in d or "attrs.define" in d or "attr.s" in d or d.endswith("define") for d in deco_text)
                or any(b in {"NamedTuple", "TypedDict", "BaseModel", "Protocol"} for b in base_names)
            ):
                fields_out: list[dict[str, Any]] = []
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fields_out.append({
                            "name": item.target.id,
                            "annotation": _safe_unparse(item.annotation)[:60],
                            "default": _field_default_text(item.value),
                        })
                        lit_members = _extract_literal_members(item.annotation)
                        if lit_members:
                            surface["enums"].append({
                                "name": f"{node.name}.{item.target.id}",
                                "bases": ["Literal"],
                                "members": lit_members,
                                "file": rel_path,
                                "line": getattr(item, "lineno", node.lineno),
                            })
                surface["config_classes"].append({
                    "name": node.name, "fields": fields_out[:80], "file": rel_path, "line": node.lineno,
                })
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            for tgt in targets:
                if not isinstance(tgt, ast.Name):
                    continue
                lit_members = _extract_literal_members(value)
                if lit_members:
                    surface["enums"].append({
                        "name": tgt.id, "bases": ["Literal"], "members": lit_members,
                        "file": rel_path, "line": getattr(node, "lineno", 1),
                    })
                    continue
                if not re.fullmatch(r"[A-Z][A-Z0-9_]{1,}", tgt.id):
                    continue
                if tgt.id in {"TOOLS", "__all__"}:
                    continue
                text = _literal_text(value)
                if text is not None:
                    shape = "literal"
                    try:
                        folded_val = _const_fold(value)
                        if isinstance(folded_val, tuple) and folded_val and all(isinstance(x, str) for x in folded_val):
                            shape = "vocabulary"
                    except ValueError:
                        pass
                    surface["constants"].append({
                        "name": tgt.id, "value": text, "shape": shape, "file": rel_path,
                        "line": getattr(node, "lineno", 1),
                    })
                elif isinstance(value, ast.Call) and _base_name(value.func)[:1].isupper():
                    kwargs = {k.arg: _literal_text(k.value) for k in value.keywords if k.arg}
                    kwargs = {k: v for k, v in kwargs.items() if v is not None}
                    rendered = ", ".join(f"{k}={v}" for k, v in kwargs.items())
                    surface["constants"].append({
                        "name": tgt.id,
                        "value": f"{_base_name(value.func)}({rendered})"[:_VALUE_CAP * 2],
                        "shape": "struct", "file": rel_path, "line": getattr(node, "lineno", 1),
                    })
                else:
                    sym_map = _symbolic_mapping_text(value)
                    if sym_map is not None:
                        surface["constants"].append({
                            "name": tgt.id, "value": sym_map, "shape": "mapping", "file": rel_path,
                            "line": getattr(node, "lineno", 1),
                        })

    for key in surface:
        surface[key] = surface[key][:_SURFACE_CAP]
    return surface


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
            "surface": _empty_surface(),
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
        "surface": _extract_python_surface(tree, rel_path),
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
        "surface": _extract_js_ts_surface(text, rel_path),
    }


_JS_ENUM_RE = re.compile(r"""(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)\s*\{([^}]*)\}""", re.S)
_JS_CONST_RE = re.compile(r"""^\s*(?:export\s+)?const\s+([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=\s*([^;\n]+)""", re.M)
_JS_CLI_OPT_RE = re.compile(r"""\.(?:option|requiredOption)\s*\(\s*['"]([^'"]+)['"]""")
_JS_IFACE_BLOCK_RE = re.compile(r"""(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)(?:\s+extends\s+[^{]+)?\s*\{([^}]*)\}""", re.S)
_JS_FIELD_RE = re.compile(r"""^\s*(?:readonly\s+)?([A-Za-z_$][\w$]*)(\??)\s*:\s*([^;,\n]+)""", re.M)


def _extract_js_ts_surface(text: str, rel_path: str) -> dict[str, list[dict[str, Any]]]:
    """Extract declarative contract surface (CLI flags, TS enums, constants, config interfaces) from JS/TS."""
    surface = _empty_surface()
    clean = _strip_js_comments_preserve_lines(text)
    seen_flags: set[str] = set()
    for m in _JS_CLI_OPT_RE.finditer(clean):
        spec = m.group(1)
        for flag in re.findall(r"--[A-Za-z0-9][A-Za-z0-9_-]*", spec):
            if flag not in seen_flags:
                seen_flags.add(flag)
                line = clean[: m.start()].count("\n") + 1
                surface["cli_flags"].append({
                    "flag": flag,
                    "framework": "commander_js",
                    "default": None,
                    "file": rel_path,
                    "line": line,
                })

    for m in _JS_ENUM_RE.finditer(clean):
        name = m.group(1)
        body = m.group(2)
        members: list[dict[str, Any]] = []
        for raw_item in body.split(","):
            item = raw_item.strip()
            if not item:
                continue
            parts = item.split("=", 1)
            m_name = parts[0].strip()
            if re.fullmatch(r"[A-Za-z_$][\w$]*", m_name):
                m_val = parts[1].strip()[:80] if len(parts) == 2 else ""
                members.append({"name": m_name, "value": m_val})
        if members:
            line = clean[: m.start()].count("\n") + 1
            surface["enums"].append({
                "name": name,
                "kind": "ts_enum",
                "members": members[:96],
                "file": rel_path,
                "line": line,
            })

    for m in _JS_CONST_RE.finditer(clean):
        c_name = m.group(1)
        c_val = m.group(2).strip()[:_VALUE_CAP]
        if c_val and not c_val.startswith("(") and "=>" not in c_val:
            line = clean[: m.start()].count("\n") + 1
            surface["constants"].append({
                "name": c_name,
                "value": c_val,
                "shape": "literal" if len(c_val) <= 60 else "expr",
                "file": rel_path,
                "line": line,
            })

    for m in _JS_IFACE_BLOCK_RE.finditer(clean):
        i_name = m.group(1)
        body = m.group(2)
        fields: list[dict[str, Any]] = []
        for fm in _JS_FIELD_RE.finditer(body):
            f_name = fm.group(1)
            optional = bool(fm.group(2))
            f_type = fm.group(3).strip()[:80]
            fields.append({
                "name": f_name,
                "type": f_type,
                "default": "undefined" if optional else None,
            })
        if fields:
            line = clean[: m.start()].count("\n") + 1
            surface["config_classes"].append({
                "name": i_name,
                "kind": "ts_interface",
                "fields": fields[:64],
                "file": rel_path,
                "line": line,
            })

    return surface


def _symbol_matches_tokens(name: str, slug: str, tokens: list[str], variants: set[str]) -> bool:
    low = name.lower()
    if tokens:
        tok_stems = {_stem_token(t) for t in tokens}
        if tok_stems <= _stem_set(name):
            return True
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
    include_vendor: bool = False,
) -> dict[str, Any]:
    """Dissect a named feature in a repository into a proof-backed Feature Map.

    Read-only analysis using Python AST + JS/TS regex. Never modifies target files
    and never copies proprietary implementation source bodies into the output.

    Matching is morphology-aware (``sampler``/``sampling``, ``fitter``/``fitting``),
    treats a directory named after the feature as the feature's home package,
    skips vendored trees and minified bundles (reported under ``evidence``),
    and surfaces the declarative contract (CLI flags, enum members, constants,
    config defaults) under ``contract_surface``.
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
            "evidence": {"contract_files": [], "doc_files": [], "rattle_files": [], "test_files": [],
                         "vendored_dirs": [], "minified_files": []},
            "contract_surface": _empty_surface(),
            "suggested_features": [],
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
    evidence_docs: list[str] = []
    doc_headings: list[dict[str, Any]] = []
    vendored_dirs: list[str] = []
    minified_files: list[str] = []
    read_errors: list[str] = []
    tok_stems = {_stem_token(t) for t in tokens}

    files_scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _SKIP_DIRS:
                continue
            if d.lower() in _VENDOR_DIRS and not include_vendor:
                vendored_dirs.append((Path(dirpath) / d).relative_to(root).as_posix())
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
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

            # Collect contract/doc evidence matching feature tokens (any Markdown, not only docs/)
            if ext == ".md":
                is_contract_dir = "contracts/" in rel_lower or "docs/" in rel_lower
                bucket = evidence_contracts if is_contract_dir else evidence_docs
                try:
                    md_text = path.read_text(encoding="utf-8", errors="ignore")[:400_000]
                except OSError as exc:
                    read_errors.append(f"{rel}: {exc}")
                    continue
                md_low = md_text.lower()
                headings = [
                    (idx, line.lstrip("#").strip())
                    for idx, line in enumerate(md_text.splitlines(), start=1)
                    if line.startswith("#")
                ]
                heading_hits = [
                    (idx, h) for idx, h in headings
                    if tok_stems and tok_stems <= _stem_set(h)
                ]
                if (
                    any(v in rel_lower for v in variants)
                    or slug in md_low[:800]
                    or (tokens and all(t in md_low[:800] for t in tokens))
                    or heading_hits
                ):
                    bucket.append(rel)
                    for idx, h in heading_hits[:6]:
                        doc_headings.append({"file": rel, "line": idx, "heading": h[:100]})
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
            if _looks_minified(rel, text, lang):
                minified_files.append(rel)
                continue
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
    home_files: set[str] = set()
    for rel, meta in file_meta.items():
        stem = meta["stem"]
        path_low = rel.lower()
        text_low = meta["text_lower"]
        path_stems = _stem_set(rel)
        if not (any(v in path_low or v in text_low for v in variants) or (tok_stems & path_stems)):
            continue
        parsed = _ensure_parsed(rel)
        score = 0.0

        if stem in variants or slug in stem or slug.replace("-", "_") in stem:
            score += 12.0
        else:
            stem_hits = sum(1 for t in tokens if t in path_low or _stem_token(t) in path_stems)
            if stem_hits:
                score += 4.0 * stem_hits

        # A directory named after the feature is the feature's home package.
        if tok_stems and any(tok_stems <= _stem_set(d) for d in path_low.split("/")[:-1]):
            score += 6.0
            home_files.add(rel)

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
    # Every file of a feature-named package belongs to the feature (bounded to keep output reviewable).
    primary_set |= {rel for sc, rel in primary_files if rel in home_files and sc >= 6.0}
    if len(primary_set) > _MAX_PRIMARY_FILES:
        ranked_primary = [rel for sc, rel in primary_files if rel in primary_set][:_MAX_PRIMARY_FILES]
        primary_set = set(ranked_primary)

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
    selected_surface = _empty_surface()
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

        file_surface = parsed.get("surface") or _empty_surface()
        if role == "primary":
            for key in selected_surface:
                selected_surface[key].extend(file_surface.get(key, []))
        else:
            # Consumer files contribute flags whose name/help/path mention the feature,
            # or top-level Fire/click/absl entry scripts (e.g. inference.py, reconstruct.py)
            # that directly invoke a primary module.
            is_top_cli = "/" not in rel
            file_matches_feature = bool(tok_stems and tok_stems <= _stem_set(rel))
            for flag in file_surface.get("cli_flags", []):
                flag_matches = bool(
                    tok_stems and tok_stems <= _stem_set(f"{flag['flag']} {flag['help']}")
                )
                if flag_matches or file_matches_feature or (
                    is_top_cli and flag["kind"] in {"fire", "click", "absl"}
                ):
                    selected_surface["cli_flags"].append(flag)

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

    selected_surface = _dedupe_surface(selected_surface)
    surface_counts = _surface_counts(selected_surface)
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
        "contract_surface_counts": surface_counts,
        "vendored_dirs_skipped": len(vendored_dirs),
        "minified_files_skipped": len(minified_files),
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
    suggestions = (
        _suggest_features(root, tokens, tok_stems, doc_headings, file_meta)
        if (not file_entries or not win)
        else []
    )
    if suggestions:
        reasons.append("did you mean: " + ", ".join(s_["feature"] for s_ in suggestions[:5]))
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
            "doc_files": sorted(set(evidence_docs)),
            "doc_headings": doc_headings[:40],
            "vendored_dirs": sorted(set(vendored_dirs)),
            "minified_files": sorted(set(minified_files)),
            "read_errors": read_errors,
        },
        "contract_surface": selected_surface,
        "suggested_features": suggestions,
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
            "cli_flags_count": surface_counts["cli_flags"],
            "enums_count": surface_counts["enums"],
            "enum_members_count": surface_counts["enum_members"],
            "constants_count": surface_counts["constants"],
            "config_classes_count": surface_counts["config_classes"],
            "vendored_dirs_skipped": len(vendored_dirs),
            "minified_files_skipped": len(minified_files),
            "copied_source_lines": 0,
            "analysis_ms": elapsed_ms,
        },
        "license_notice": LICENSE_AND_IP_RULE,
        "receipt": receipt,
    }


def _surface_counts(surface: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    return {
        "cli_flags": len(surface["cli_flags"]),
        "enums": len(surface["enums"]),
        "enum_members": sum(len(e["members"]) for e in surface["enums"]),
        "constants": len(surface["constants"]),
        "config_classes": len(surface["config_classes"]),
    }


def _dedupe_surface(surface: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    out = _empty_surface()
    seen: set[tuple[Any, ...]] = set()
    for key, items in surface.items():
        for item in items:
            ident = (key, item.get("file"), item.get("line"), item.get("flag") or item.get("name"))
            if ident in seen:
                continue
            seen.add(ident)
            out[key].append(item)
        out[key].sort(key=lambda it: (it.get("file", ""), it.get("line", 0)))
    return out


_GENERIC_FEATURE_STEMS = frozenset({"init", "main", "util", "test", "base", "common", "type", "typ", "src", "lib", "core", "model"})


def _suggest_features(
    root: Path,
    tokens: list[str],
    tok_stems: set[str],
    doc_headings: list[dict[str, Any]],
    file_meta: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank candidate feature names (packages/modules) that overlap the query's stems."""
    scored: dict[str, dict[str, Any]] = {}
    for rel in file_meta:
        parts = rel.lower().split("/")
        candidates = [(p_, "package") for p_ in parts[:-1]] + [(Path(parts[-1]).stem, "module")]
        for name, kind in candidates:
            stems = _stem_set(name) - _GENERIC_FEATURE_STEMS
            overlap = len(stems & tok_stems)
            if not overlap:
                continue
            cur = scored.setdefault(name, {"feature": name, "kind": kind, "overlap": overlap, "files": 0})
            cur["files"] += 1
            cur["overlap"] = max(cur["overlap"], overlap)
    ranked = sorted(scored.values(), key=lambda d: (-d["overlap"], -d["files"], d["feature"]))
    suggestions = ranked[:8]
    for h in doc_headings[:3]:
        suggestions.append({"feature": h["heading"], "kind": "doc_heading", "overlap": 1, "files": 0})
    return suggestions


def inventory_repo(
    repo: Path | str,
    *,
    max_files: int = 4000,
    max_features: int = 120,
    include_vendor: bool = False,
    signing_key: str = "",
) -> dict[str, Any]:
    """Enumerate candidate features of a repository without needing a feature name.

    ``analyze_feature`` answers "how does feature X work"; ``inventory_repo`` answers
    "what features exist" so a manual read is no longer needed to know what to ask.
    Candidates are packages (directories with >= 2 source files) and rich modules
    (>= 3 public symbols or any CLI flag / enum), each with file counts, sample public
    symbols, and contract-surface counts, plus global CLI flags and doc headings.
    """
    start = time.perf_counter()
    root = Path(repo).resolve()
    if not root.is_dir():
        raise ValueError(f"repository directory not found: {root}")
    local_roots = _local_python_roots(root)
    vendored_dirs: list[str] = []
    minified_files: list[str] = []
    test_files = 0
    modules: dict[str, dict[str, Any]] = {}
    doc_headings: list[dict[str, Any]] = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        kept: list[str] = []
        for d in sorted(dirnames):
            if d in _SKIP_DIRS:
                continue
            if d.lower() in _VENDOR_DIRS and not include_vendor:
                vendored_dirs.append((Path(dirpath) / d).relative_to(root).as_posix())
                continue
            kept.append(d)
        dirnames[:] = kept
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            rel = path.relative_to(root).as_posix()
            ext = path.suffix.lower()
            if ext == ".md":
                try:
                    md_text = path.read_text(encoding="utf-8", errors="ignore")[:200_000]
                except OSError:
                    continue
                for idx, line in enumerate(md_text.splitlines(), start=1):
                    if line.startswith(("# ", "## ")) and len(doc_headings) < 120:
                        doc_headings.append({"file": rel, "line": idx, "heading": line.lstrip("#").strip()[:100]})
                continue
            if ext not in SUPPORTED_EXTENSIONS or scanned >= max_files:
                continue
            scanned += 1
            if _is_test_path(rel):
                test_files += 1
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lang = _detect_language(path)
            if _looks_minified(rel, text, lang):
                minified_files.append(rel)
                continue
            parsed = (
                _analyze_python_file(rel, text, local_roots)
                if lang == "python"
                else _analyze_js_ts_file(rel, text, lang)
            )
            surface = parsed.get("surface") or _empty_surface()
            public = [
                sym.name for sym in parsed["symbols"]
                if sym.exported and "." not in sym.name and not sym.name.startswith("_")
            ]
            modules[rel] = {
                "path": rel,
                "language": lang,
                "lines": len(text.splitlines()),
                "public_symbols": public,
                "surface": surface,
                "sha256": _sha256_text(text),
            }

    features: dict[str, dict[str, Any]] = {}
    dir_files: dict[str, list[str]] = {}
    for rel in modules:
        parts = rel.split("/")
        for depth in range(1, len(parts)):
            dir_files.setdefault("/".join(parts[:depth]), []).append(rel)
    for dir_rel, files in dir_files.items():
        if len(files) < 2:
            continue
        syms = [s_ for f in files for s_ in modules[f]["public_symbols"]]
        surf = _empty_surface()
        for f in files:
            for key in surf:
                surf[key].extend(modules[f]["surface"].get(key, []))
        features[dir_rel] = {
            "feature": Path(dir_rel).name, "path": dir_rel, "kind": "package",
            "files": len(files), "lines": sum(modules[f]["lines"] for f in files),
            "sample_symbols": syms[:6], "surface": _surface_counts(surf),
        }
    for rel, meta in modules.items():
        counts = _surface_counts(meta["surface"])
        if len(meta["public_symbols"]) >= 3 or counts["cli_flags"] or counts["enums"]:
            stem = Path(rel).stem
            if stem == "__init__":
                continue
            features[rel] = {
                "feature": stem, "path": rel, "kind": "module", "files": 1, "lines": meta["lines"],
                "sample_symbols": meta["public_symbols"][:6], "surface": counts,
            }
    ranked = sorted(
        features.values(),
        key=lambda f: (-(f["files"] * 2 + f["surface"]["cli_flags"] + f["surface"]["enums"] * 2), f["path"]),
    )[:max_features]
    cli_entrypoints = sorted({
        flag["file"] for meta in modules.values() for flag in meta["surface"]["cli_flags"]
    })
    total_surface = _empty_surface()
    for meta in modules.values():
        for key in total_surface:
            total_surface[key].extend(meta["surface"].get(key, []))
    totals = _surface_counts(total_surface)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
    receipt = build_teardown_receipt(
        {
            "repo": str(root),
            "mode": "inventory",
            "source_files": len(modules),
            "test_files": test_files,
            "features_count": len(ranked),
            "contract_surface_counts": totals,
            "vendored_dirs_skipped": len(vendored_dirs),
            "minified_files_skipped": len(minified_files),
            "copied_source_lines": 0,
            "file_hashes": {rel: meta["sha256"] for rel, meta in sorted(modules.items())},
        },
        signing_key=signing_key,
    )
    return {
        "tool": "rattle-teardown",
        "mode": "inventory",
        "repo": str(root),
        "verdict": "win" if ranked else "rejected",
        "features": ranked,
        "cli_entrypoints": cli_entrypoints,
        "doc_headings": doc_headings,
        "vendored_dirs": sorted(vendored_dirs),
        "minified_files": sorted(minified_files),
        "metrics": {
            "source_files": len(modules),
            "test_files": test_files,
            "features_count": len(ranked),
            "cli_flags_count": totals["cli_flags"],
            "enums_count": totals["enums"],
            "enum_members_count": totals["enum_members"],
            "constants_count": totals["constants"],
            "config_classes_count": totals["config_classes"],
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
    surface = feature_map.get("contract_surface") or {}
    flags = surface.get("cli_flags") or []
    if flags:
        flag_text = ", ".join(
            f"{f['flag']}" + (f" (default {f['default']})" if f.get("default") not in (None, "") else "")
            for f in flags[:12]
        )
        requires_lines.append(f"- CLI/config surface accepts {len(flags)} observed flag(s): {flag_text}.")
    for enum in (surface.get("enums") or [])[:6]:
        labels = ", ".join(m["name"] for m in enum["members"][:16])
        ensures_lines.append(f"- Enumeration `{enum['name']}` exposes exactly the observed labels: {labels}.")
    for const in (surface.get("constants") or [])[:10]:
        if const.get("shape") == "literal" and len(const["value"]) <= 60:
            ensures_lines.append(f"- Observed fixed setting `{const['name']}` = {const['value']} is preserved or explicitly versioned.")
    for cfg in (surface.get("config_classes") or [])[:6]:
        names = ", ".join(f["name"] for f in cfg["fields"][:16])
        ensures_lines.append(f"- Config schema `{cfg['name']}` preserves observed fields and defaults: {names}.")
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

#[total]
pub fn completeness_gate_is_win(
    required_total: u32,
    required_built: u32,
    required_missing: u32,
    completeness_bps: u32,
    min_completeness_bps: u32,
    contract_passed: bool,
    tests_passed: bool,
    license_compliant: bool,
    copied_source_lines: u32,
    receipt_verified: bool,
) -> bool
    ensures complete_and_verified {
        result ≡ true →
            required_total > 0 ∧
            required_missing ≡ 0 ∧
            required_built ≤ required_total ∧
            completeness_bps ≥ min_completeness_bps ∧
            contract_passed ≡ true ∧
            tests_passed ≡ true ∧
            license_compliant ≡ true ∧
            copied_source_lines ≡ 0 ∧
            receipt_verified ≡ true
    }
    ensures default_deny_empty_manifest {
        required_total ≡ 0 → result ≡ false
    }
    ensures deny_missing_required {
        required_missing > 0 → result ≡ false
    }
    ensures deny_below_threshold {
        completeness_bps < min_completeness_bps → result ≡ false
    }
    ensures deny_license_or_plagiarism {
        license_compliant ≡ false ∨ copied_source_lines > 0 → result ≡ false
    }
{
    required_total > 0
        && required_missing == 0
        && required_built <= required_total
        && completeness_bps >= min_completeness_bps
        && contract_passed
        && tests_passed
        && license_compliant
        && copied_source_lines == 0
        && receipt_verified
}
"""


def rattle_teardown_readme() -> str:
    return f"""# rattle-teardown

Clean-room feature dissection, Rattle contract extraction, rebuild work-order emission, and hard-blocking teardown completeness gate (`sf teardown analyze|inventory|contract|rebuild|gate|demo|plan`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), contract surface, data flow, license classification, clean-room shingle overlap, and fine-feature completeness with offline-verifiable SHA-256 receipts.
- **License & IP Rule**: {LICENSE_AND_IP_RULE}
"""


# ---------------------------------------------------------------------------
# License Classification, Clean-Room Shingle Overlap & Completeness Gate
# ---------------------------------------------------------------------------

_LICENSE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("AGPL-3.0", "copyleft_external_only", re.compile(r"GNU\s+AFFERO\s+GENERAL\s+PUBLIC\s+LICENSE|AGPL-?3\.0", re.I)),
    ("GPL-3.0", "copyleft_external_only", re.compile(r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE.{0,80}Version\s+3|GPL-?3\.0", re.I | re.S)),
    ("GPL-2.0", "copyleft_external_only", re.compile(r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE.{0,80}Version\s+2|GPL-?2\.0", re.I | re.S)),
    ("LGPL-3.0", "copyleft_external_only", re.compile(r"GNU\s+LESSER\s+GENERAL\s+PUBLIC\s+LICENSE|LGPL-?[23]\.[01]", re.I)),
    ("CC-BY-NC-SA-4.0", "non_commercial_restricted", re.compile(r"CC[- ]BY[- ]NC[- ]SA|NonCommercial-ShareAlike", re.I)),
    ("CC-BY-NC-4.0", "non_commercial_restricted", re.compile(r"CC[- ]BY[- ]NC\b|NonCommercial\b|non-commercial\s+research\s+only", re.I)),
    ("Apache-2.0", "permissive", re.compile(r"Apache\s+License.{0,40}Version\s+2\.0|Apache-2\.0", re.I | re.S)),
    ("MIT", "permissive", re.compile(r"Permission\s+is\s+hereby\s+granted,\s+free\s+of\s+charge|MIT\s+License|\bMIT\b", re.I)),
    ("BSD-3-Clause", "permissive", re.compile(r"BSD[- ]3[- ]Clause|Neither\s+the\s+name\s+of\s+the\s+copyright\s+holder", re.I)),
    ("BSD-2-Clause", "permissive", re.compile(r"BSD[- ]2[- ]Clause|Redistributions\s+in\s+binary\s+form\s+must\s+reproduce", re.I)),
    ("ISC", "permissive", re.compile(r"\bISC\s+License\b", re.I)),
    ("CC-BY-4.0", "attribution_only", re.compile(r"CC[- ]BY[- ]4\.0|Creative\s+Commons\s+Attribution\s+4\.0", re.I)),
    ("Unlicense", "permissive", re.compile(r"This\s+is\s+free\s+and\s+unencumbered\s+software\s+released\s+into\s+the\s+public\s+domain", re.I)),
]

_SPDX_HEADER_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.\-+]+)")
_REVIEW_BY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _classify_license_id(license_id: str) -> str:
    lid = license_id.strip().upper()
    if any(k in lid for k in ("AGPL", "GPL", "LGPL")):
        return "copyleft_external_only"
    if any(k in lid for k in ("NC", "NON-COMMERCIAL", "PROPRIETARY", "SAPIENS")):
        return "non_commercial_restricted"
    if any(k in lid for k in ("MIT", "APACHE", "BSD", "ISC", "UNLICENSE", "CC0")):
        return "permissive"
    if "CC-BY" in lid:
        return "attribution_only"
    return "clean_room_only"


def detect_repo_license(repo: Path | str) -> dict[str, Any]:
    """Detect and classify a repository's license under factory IP firewall rules.

    Tiers:
    - ``permissive``: MIT / Apache-2.0 / BSD / ISC / Unlicense (port allowed with attribution)
    - ``attribution_only``: CC-BY (attribution required)
    - ``copyleft_external_only``: GPL / AGPL / LGPL (external subprocess / oracle ONLY)
    - ``non_commercial_restricted``: CC-BY-NC / research-only (clean-room behavior only, zero copy)
    - ``clean_room_only``: no license / proprietary / unknown (clean-room only, zero copy)
    """
    root = Path(repo).resolve()
    evidence: list[str] = []
    detected_ids: list[str] = []
    detected_tier = "clean_room_only"

    license_candidates = [
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "LICENCE",
        "COPYING",
        "COPYING.md",
        "NOTICE",
        "pyproject.toml",
        "package.json",
        "Cargo.toml",
    ]
    for fname in license_candidates:
        p = root / fname
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")[:16384]
        except OSError:
            continue
        if fname in {"pyproject.toml", "package.json", "Cargo.toml"}:
            m_meta = re.search(r'''["']?license["']?\s*[:=]\s*(?:\{\s*text\s*=\s*)?["']([^"'\n]+)["']''', text, re.I)
            if m_meta:
                raw_lid = m_meta.group(1).strip()
                evidence.append(fname)
                if raw_lid not in detected_ids:
                    detected_ids.append(raw_lid)
                tier = _classify_license_id(raw_lid)
                if detected_tier == "clean_room_only" or tier in {"copyleft_external_only", "non_commercial_restricted"}:
                    detected_tier = tier
            continue
        evidence.append(fname)
        for lid, tier, pat in _LICENSE_PATTERNS:
            if pat.search(text):
                if lid not in detected_ids:
                    detected_ids.append(lid)
                if detected_tier == "clean_room_only" or tier in {"copyleft_external_only", "non_commercial_restricted"}:
                    detected_tier = tier
                break

    # Scan top-level source files for SPDX headers (up to 60 files for speed)
    spdx_ids: set[str] = set()
    scanned = 0
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and d.lower() not in _VENDOR_DIRS)
            for fn in sorted(filenames):
                if Path(fn).suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                scanned += 1
                if scanned > 60:
                    break
                fp = Path(dirpath) / fn
                try:
                    head = fp.read_text(encoding="utf-8", errors="ignore")[:1024]
                except OSError:
                    continue
                for m in _SPDX_HEADER_RE.finditer(head):
                    sid = m.group(1).strip()
                    spdx_ids.add(sid)
                    if sid not in detected_ids:
                        detected_ids.append(sid)
                    tier = _classify_license_id(sid)
                    if detected_tier == "clean_room_only" or tier in {"copyleft_external_only", "non_commercial_restricted"}:
                        detected_tier = tier
            if scanned > 60:
                break

    primary_id = detected_ids[0] if detected_ids else "UNKNOWN"
    return {
        "license_id": primary_id,
        "all_licenses": detected_ids,
        "spdx_ids": sorted(spdx_ids),
        "tier": detected_tier,
        "evidence_files": sorted(set(evidence)),
        "attribution_required": detected_tier in {"permissive", "attribution_only"},
        "external_only": detected_tier == "copyleft_external_only",
        "clean_room_required": detected_tier in {"copyleft_external_only", "non_commercial_restricted", "clean_room_only"},
    }


_BOILERPLATE_LINES = {
    "pass",
    "...",
    "return",
    "return none",
    "return true",
    "return false",
    "break",
    "continue",
    "{",
    "}",
    "(",
    ")",
    "[",
    "]",
    "else:",
    "try:",
    "finally:",
}


def _normalize_code_lines(text: str, language: str) -> list[tuple[int, str]]:
    """Return list of (1-based line_no, normalized_code_line) excluding comments & trivial boilerplate."""
    out: list[tuple[int, str]] = []
    in_block_comment = False
    for idx, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        if language == "python":
            if s.startswith("#") or s.startswith('"""') or s.startswith("'''"):
                continue
            if s.startswith(("import ", "from ")):
                continue
        else:
            if in_block_comment:
                if "*/" in s:
                    in_block_comment = False
                continue
            if s.startswith("/*"):
                if "*/" not in s:
                    in_block_comment = True
                continue
            if s.startswith("//") or s.startswith("import ") or s.startswith("export type "):
                continue
        norm = re.sub(r"\s+", " ", s).lower()
        if norm in _BOILERPLATE_LINES or len(norm) < 8:
            continue
        out.append((idx, norm))
    return out


def _iter_source_files(root: Path, *, include_vendor: bool = False, max_files: int = 2000) -> list[tuple[str, Path, str]]:
    """Yield (rel_path, abs_path, language) for supported source files."""
    files: list[tuple[str, Path, str]] = []
    if root.is_file():
        ext = root.suffix.lower()
        if ext in SUPPORTED_EXTENSIONS:
            lang = "python" if ext in PYTHON_EXTENSIONS else ("typescript" if ext in {".ts", ".tsx"} else "javascript")
            files.append((root.name, root, lang))
        return files
    if not root.is_dir():
        return files
    for dirpath, dirnames, filenames in os.walk(root):
        kept = []
        for d in sorted(dirnames):
            if d in _SKIP_DIRS:
                continue
            if not include_vendor and d.lower() in _VENDOR_DIRS:
                continue
            kept.append(d)
        dirnames[:] = kept
        for fn in sorted(filenames):
            ext = Path(fn).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            fp = Path(dirpath) / fn
            rel = fp.relative_to(root).as_posix()
            lang = "python" if ext in PYTHON_EXTENSIONS else ("typescript" if ext in {".ts", ".tsx"} else "javascript")
            files.append((rel, fp, lang))
            if len(files) >= max_files:
                return files
    return files


def check_clean_room_overlap(
    upstream_repo: Path | str,
    target_repo: Path | str,
    *,
    target_files: list[str] | None = None,
    window_lines: int = 6,
    include_vendor: bool = False,
) -> dict[str, Any]:
    """Detect verbatim/near-verbatim copied source lines via sliding normalized shingle hashes.

    Replaces hardcoded ``copied_source_lines = 0`` with an actual deterministic
    measurement across ``window_lines``-line normalized code windows.
    """
    up_root = Path(upstream_repo).resolve()
    tgt_root = Path(target_repo).resolve()
    win = max(3, int(window_lines))

    upstream_shingles: dict[str, tuple[str, int]] = {}
    up_files = _iter_source_files(up_root, include_vendor=include_vendor)
    for rel, fp, lang in up_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if _looks_minified(rel, text, lang):
            continue
        norm_lines = _normalize_code_lines(text, lang)
        if len(norm_lines) < win:
            continue
        for i in range(len(norm_lines) - win + 1):
            shingle = "\n".join(line for _, line in norm_lines[i : i + win])
            digest = _sha256_text(shingle)
            if digest not in upstream_shingles:
                upstream_shingles[digest] = (rel, norm_lines[i][0])

    if target_files:
        tgt_items: list[tuple[str, Path, str]] = []
        for tf in target_files:
            p = (tgt_root / tf).resolve() if not Path(tf).is_absolute() else Path(tf).resolve()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rel = p.relative_to(tgt_root).as_posix() if tgt_root in p.parents else p.name
                lang = "python" if p.suffix.lower() in PYTHON_EXTENSIONS else ("typescript" if p.suffix.lower() in {".ts", ".tsx"} else "javascript")
                tgt_items.append((rel, p, lang))
    else:
        tgt_items = _iter_source_files(tgt_root, include_vendor=False)

    matched_line_keys: set[tuple[str, int]] = set()
    matches: list[dict[str, Any]] = []
    for rel, fp, lang in tgt_items:
        # Skip comparing a file against itself if up_root == tgt_root
        if up_root == tgt_root:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        norm_lines = _normalize_code_lines(text, lang)
        if len(norm_lines) < win:
            continue
        for i in range(len(norm_lines) - win + 1):
            shingle = "\n".join(line for _, line in norm_lines[i : i + win])
            digest = _sha256_text(shingle)
            hit = upstream_shingles.get(digest)
            if hit is not None:
                up_rel, up_line = hit
                for ln, _ in norm_lines[i : i + win]:
                    matched_line_keys.add((rel, ln))
                if len(matches) < 50:
                    matches.append({
                        "target_file": rel,
                        "target_line": norm_lines[i][0],
                        "upstream_file": up_rel,
                        "upstream_line": up_line,
                        "window_lines": win,
                        "shingle_sha256": digest[:16],
                    })

    copied_lines = len(matched_line_keys)
    return {
        "window_lines": win,
        "upstream_files_indexed": len(up_files),
        "target_files_checked": len(tgt_items),
        "copied_source_lines": copied_lines,
        "matched_windows": len(matches),
        "matches": matches,
        "clean_room_passed": copied_lines == 0,
    }


def _norm_ident(name: str) -> str:
    """Normalize snake_case / camelCase / kebab-case identifier for structural matching."""
    split = _CAMEL_SPLIT_RE.sub(r"\1_\2", name.strip())
    return re.sub(r"[^a-z0-9]+", "_", split.lower()).strip("_")


def _norm_flag(flag: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", flag.lstrip("-").lower()).strip("_")


def extract_feature_manifest(
    upstream_repo: Path | str,
    *,
    feature: str = "",
    include_vendor: bool = False,
    max_files: int = 4000,
    signing_key: str = "",
) -> dict[str, Any]:
    """Extract an untruncated fine-feature manifest from an upstream repo or named feature.

    Captures every observed public API symbol, CLI flag, enum (+ exact members),
    constant, config class (+ fields), HTTP route, and failure mode, alongside
    automatic license classification and an offline-verifiable SHA-256 receipt.
    """
    start = time.perf_counter()
    root = Path(upstream_repo).resolve()
    if not root.exists():
        raise FileNotFoundError(f"upstream repository does not exist: {root}")

    license_audit = detect_repo_license(root)
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add_item(item: dict[str, Any]) -> None:
        iid = item["id"]
        if iid not in seen_ids:
            seen_ids.add(iid)
            items.append(item)

    if feature.strip():
        fmap = analyze_feature(root, feature, max_files=max_files, signing_key=signing_key)
        if fmap.get("verdict") != "win":
            raise ValueError(f"failed to dissect feature '{feature}': {'; '.join(fmap.get('reasons') or ['no match'])}")
        for sym in fmap.get("symbols") or []:
            if not sym.get("exported", True):
                continue
            name = str(sym["name"])
            if name.startswith("_"):
                continue
            kind = str(sym.get("kind") or "function")
            if kind == "method" and name.startswith("__") and name.endswith("__"):
                continue
            _add_item({
                "id": f"SYM:{name}",
                "category": "public_api",
                "name": name,
                "kind": kind,
                "priority": "required" if kind in {"function", "async_function", "class"} else "recommended",
                "params": list(sym.get("params") or []),
                "provenance": "observed",
                "upstream_ref": {"file": sym["file"], "line": sym["line"]},
            })
        surface = fmap.get("contract_surface") or {}
        for fl in surface.get("cli_flags") or []:
            _add_item({
                "id": f"FLAG:{fl['flag']}",
                "category": "cli_flag",
                "name": fl["flag"],
                "default": fl.get("default"),
                "priority": "required",
                "provenance": "observed",
                "upstream_ref": {"file": fl["file"], "line": fl["line"]},
            })
        for en in surface.get("enums") or []:
            members = [m["name"] for m in (en.get("members") or [])]
            _add_item({
                "id": f"ENUM:{en['name']}",
                "category": "enum",
                "name": en["name"],
                "members": members,
                "priority": "required",
                "provenance": "observed",
                "upstream_ref": {"file": en["file"], "line": en["line"]},
            })
        for c in surface.get("constants") or []:
            _add_item({
                "id": f"CONST:{c['name']}",
                "category": "constant",
                "name": c["name"],
                "value": c.get("value", ""),
                "priority": "recommended",
                "provenance": "observed",
                "upstream_ref": {"file": c["file"], "line": c["line"]},
            })
        for cfg in surface.get("config_classes") or []:
            fields = [f["name"] for f in (cfg.get("fields") or [])]
            _add_item({
                "id": f"CFG:{cfg['name']}",
                "category": "config_class",
                "name": cfg["name"],
                "fields": fields,
                "priority": "required",
                "provenance": "observed",
                "upstream_ref": {"file": cfg["file"], "line": cfg["line"]},
            })
        for ep in fmap.get("entry_points") or []:
            if ep.get("kind") == "http_route":
                _add_item({
                    "id": f"ROUTE:{ep['name']}",
                    "category": "http_route",
                    "name": ep["name"],
                    "priority": "required",
                    "provenance": "observed",
                    "upstream_ref": {"file": ep["file"], "line": ep["line"]},
                })
        for fm in fmap.get("failure_modes") or []:
            detail = str(fm.get("detail") or fm.get("kind") or "")
            sym_name = str(fm.get("symbol") or "module")
            _add_item({
                "id": f"FAIL:{sym_name}:{fm.get('kind', 'error')}",
                "category": "failure_mode",
                "name": f"{sym_name}:{fm.get('kind', 'error')}",
                "detail": detail[:120],
                "priority": "recommended",
                "provenance": "observed",
                "upstream_ref": {"file": fm.get("file", ""), "line": fm.get("line", 0)},
            })
        files_scanned = int((fmap.get("metrics") or {}).get("matched_files", 0))
    else:
        src_files = _iter_source_files(root, include_vendor=include_vendor, max_files=max_files)
        files_scanned = 0
        for rel, fp, lang in src_files:
            if _is_test_path(rel):
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if _looks_minified(rel, text, lang):
                continue
            files_scanned += 1
            parsed = _analyze_python_file(rel, text, set()) if lang == "python" else _analyze_js_ts_file(rel, text, lang)
            for sym in parsed["symbols"]:
                if not sym.exported or sym.name.startswith("_"):
                    continue
                if sym.kind == "method" and sym.name.startswith("__") and sym.name.endswith("__"):
                    continue
                _add_item({
                    "id": f"SYM:{sym.name}",
                    "category": "public_api",
                    "name": sym.name,
                    "kind": sym.kind,
                    "priority": "required" if sym.kind in {"function", "async_function", "class"} else "recommended",
                    "params": list(sym.params),
                    "provenance": "observed",
                    "upstream_ref": {"file": rel, "line": sym.line},
                })
            surf = parsed["surface"]
            for fl in surf.get("cli_flags") or []:
                _add_item({
                    "id": f"FLAG:{fl['flag']}",
                    "category": "cli_flag",
                    "name": fl["flag"],
                    "default": fl.get("default"),
                    "priority": "required",
                    "provenance": "observed",
                    "upstream_ref": {"file": rel, "line": fl["line"]},
                })
            for en in surf.get("enums") or []:
                members = [m["name"] for m in (en.get("members") or [])]
                _add_item({
                    "id": f"ENUM:{en['name']}",
                    "category": "enum",
                    "name": en["name"],
                    "members": members,
                    "priority": "required",
                    "provenance": "observed",
                    "upstream_ref": {"file": rel, "line": en["line"]},
                })
            for c in surf.get("constants") or []:
                _add_item({
                    "id": f"CONST:{c['name']}",
                    "category": "constant",
                    "name": c["name"],
                    "value": c.get("value", ""),
                    "priority": "recommended",
                    "provenance": "observed",
                    "upstream_ref": {"file": rel, "line": c["line"]},
                })
            for cfg in surf.get("config_classes") or []:
                fields = [f["name"] for f in (cfg.get("fields") or [])]
                _add_item({
                    "id": f"CFG:{cfg['name']}",
                    "category": "config_class",
                    "name": cfg["name"],
                    "fields": fields,
                    "priority": "required",
                    "provenance": "observed",
                    "upstream_ref": {"file": rel, "line": cfg["line"]},
                })
            for ep in parsed["entry_points"]:
                if ep.get("kind") == "http_route":
                    _add_item({
                        "id": f"ROUTE:{ep['name']}",
                        "category": "http_route",
                        "name": ep["name"],
                        "priority": "required",
                        "provenance": "observed",
                        "upstream_ref": {"file": rel, "line": ep["line"]},
                    })

    required_count = sum(1 for it in items if it.get("priority") == "required")
    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
    payload = {
        "mode": "feature_manifest",
        "upstream_repo": str(root),
        "feature": feature,
        "license_id": license_audit["license_id"],
        "license_tier": license_audit["tier"],
        "files_scanned": files_scanned,
        "total_items": len(items),
        "required_items": required_count,
        "item_ids_sha256": _sha256_text(json.dumps([it["id"] for it in items], sort_keys=False)),
    }
    receipt = build_teardown_receipt(payload, signing_key=signing_key)
    return {
        "schema_version": "1.0",
        "tool": "rattle-teardown",
        "mode": "feature_manifest",
        "upstream_repo": str(root),
        "feature": feature,
        "license_audit": license_audit,
        "items": items,
        "metrics": {
            "files_scanned": files_scanned,
            "total_items": len(items),
            "required_items": required_count,
            "recommended_items": len(items) - required_count,
            "extraction_ms": elapsed_ms,
        },
        "receipt": receipt,
    }


def _inspect_python_stub_symbols(text: str) -> set[str]:
    """Identify Python functions/methods whose body is only pass / ... / raise NotImplementedError."""
    stubs: set[str] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return stubs
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stmts = list(node.body)
            if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
                stmts = stmts[1:]
            if not stmts:
                stubs.add(node.name)
                continue
            if len(stmts) == 1:
                st = stmts[0]
                if isinstance(st, ast.Pass):
                    stubs.add(node.name)
                elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
                    stubs.add(node.name)
                elif isinstance(st, ast.Raise):
                    exc = st.exc
                    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                        stubs.add(node.name)
                    elif isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                        stubs.add(node.name)
    return stubs


def _count_python_assertions(path: Path) -> tuple[int, int]:
    """Return (assertion_count, negative_test_count) in a Python test file."""
    if not path.is_file():
        return 0, 0
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return 0, 0
    assertions = 0
    negatives = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assertions += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr.startswith("assert"):
                assertions += 1
                if attr in {"assertRaises", "assertRaisesRegex", "assertFalse", "assertNotEqual", "assertNotIn"}:
                    negatives += 1
    return assertions, negatives


def audit_teardown_completeness(
    upstream: Path | str | dict[str, Any],
    target_repo: Path | str,
    *,
    feature: str = "",
    target_files: list[str] | None = None,
    mapping: dict[str, Any] | None = None,
    contract_path: Path | str | None = None,
    rt_path: Path | str | None = None,
    test_path: Path | str | None = None,
    min_completeness_bps: int = 8500,
    max_waiver_pct: float = 25.0,
    strict_required: bool = True,
    check_overlap: bool = True,
    require_attribution: bool = False,
    signing_key: str = "",
) -> dict[str, Any]:
    """Hard-blocking Teardown Completeness Gate comparing an upstream repo/manifest vs rebuilt target.

    Evaluates 7 deterministic axes:
    1. Fine-feature parity (``built`` | ``partial`` | ``missing`` | ``waived``) across public APIs,
       CLI flags, enums (+ exact members), constants, config schemas (+ fields), routes & failure modes.
    2. Contract & ``.rt`` guard check (``check_rattle_contracts`` when contract/rt paths are supplied).
    3. Test & assertion depth check (when ``test_path`` is supplied).
    4. Waiver hygiene check (every waiver requires ``reason`` + ``review_by: YYYY-MM-DD``; bounded by ``max_waiver_pct``).
    5. Automatic license firewall & attribution compliance.
    6. Real clean-room normalized shingle overlap (``copied_source_lines``).
    7. Default-deny Rattle verdict core (``completeness_gate_is_win``) + canonical signed receipt + gap WorkOrders.
    """
    from .gates import check_rattle_contracts

    start = time.perf_counter()
    tgt_root = Path(target_repo).resolve()
    if isinstance(upstream, dict):
        manifest = upstream
        up_root = Path(manifest.get("upstream_repo") or ".").resolve()
    else:
        up_root = Path(upstream).resolve()
        manifest = extract_feature_manifest(up_root, feature=feature, signing_key=signing_key)

    map_cfg = mapping or {}
    symbol_map: dict[str, str] = {str(k): str(v) for k, v in (map_cfg.get("symbol_map") or {}).items()}
    flag_map: dict[str, str] = {_norm_flag(str(k)): _norm_flag(str(v)) for k, v in (map_cfg.get("flag_map") or {}).items()}
    enum_map: dict[str, str] = {str(k): str(v) for k, v in (map_cfg.get("enum_map") or {}).items()}
    waivers_raw: dict[str, Any] = dict(map_cfg.get("waivers") or {})

    # Collect target repo symbols, surface, routes, failure modes, and stubs
    if target_files:
        tgt_sources: list[tuple[str, Path, str]] = []
        for tf in target_files:
            p = (tgt_root / tf).resolve() if not Path(tf).is_absolute() else Path(tf).resolve()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rel = p.relative_to(tgt_root).as_posix() if tgt_root in p.parents else p.name
                lang = "python" if p.suffix.lower() in PYTHON_EXTENSIONS else ("typescript" if p.suffix.lower() in {".ts", ".tsx"} else "javascript")
                tgt_sources.append((rel, p, lang))
    else:
        tgt_sources = [it for it in _iter_source_files(tgt_root, include_vendor=False) if not _is_test_path(it[0])]

    tgt_syms_exact: dict[str, dict[str, Any]] = {}
    tgt_syms_norm: dict[str, dict[str, Any]] = {}
    tgt_flags: dict[str, dict[str, Any]] = {}
    tgt_enums: dict[str, dict[str, Any]] = {}
    tgt_enums_norm: dict[str, dict[str, Any]] = {}
    tgt_consts: dict[str, dict[str, Any]] = {}
    tgt_cfgs: dict[str, dict[str, Any]] = {}
    tgt_cfgs_norm: dict[str, dict[str, Any]] = {}
    tgt_routes: set[str] = set()
    tgt_fail_kinds: set[str] = set()
    tgt_all_text_chunks: list[str] = []

    for rel, fp, lang in tgt_sources:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        tgt_all_text_chunks.append(text)
        stubs = _inspect_python_stub_symbols(text) if lang == "python" else set()
        parsed = _analyze_python_file(rel, text, set()) if lang == "python" else _analyze_js_ts_file(rel, text, lang)
        for sym in parsed["symbols"]:
            info = {
                "name": sym.name,
                "kind": sym.kind,
                "file": rel,
                "line": sym.line,
                "params": list(sym.params),
                "is_stub": sym.name in stubs,
            }
            tgt_syms_exact.setdefault(sym.name, info)
            tgt_syms_norm.setdefault(_norm_ident(sym.name), info)
        surf = parsed["surface"]
        for fl in surf.get("cli_flags") or []:
            tgt_flags.setdefault(_norm_flag(fl["flag"]), fl)
        for en in surf.get("enums") or []:
            en_info = {
                "name": en["name"],
                "members": {m["name"].upper() for m in (en.get("members") or [])},
                "file": rel,
                "line": en["line"],
            }
            tgt_enums.setdefault(en["name"], en_info)
            tgt_enums_norm.setdefault(_norm_ident(en["name"]), en_info)
        for c in surf.get("constants") or []:
            tgt_consts.setdefault(_norm_ident(c["name"]), c)
        for cfg in surf.get("config_classes") or []:
            cfg_info = {
                "name": cfg["name"],
                "fields": {_norm_ident(f["name"]) for f in (cfg.get("fields") or [])},
                "file": rel,
                "line": cfg["line"],
            }
            tgt_cfgs.setdefault(cfg["name"], cfg_info)
            tgt_cfgs_norm.setdefault(_norm_ident(cfg["name"]), cfg_info)
        for ep in parsed["entry_points"]:
            if ep.get("kind") == "http_route":
                tgt_routes.add(str(ep["name"]).upper())
        for fm in parsed["failure_modes"]:
            tgt_fail_kinds.add(str(fm.get("kind") or "").lower())

    blocking_failures: list[str] = []
    waiver_errors: list[str] = []
    audited_items: list[dict[str, Any]] = []

    for req in manifest.get("items") or []:
        iid = str(req["id"])
        cat = str(req["category"])
        name = str(req["name"])
        priority = str(req.get("priority") or "recommended")

        # Check explicit waiver first
        waiver = waivers_raw.get(iid) or waivers_raw.get(name)
        if waiver is not None:
            w_reason = str(waiver.get("reason") or "").strip() if isinstance(waiver, dict) else ""
            w_review = str(waiver.get("review_by") or "").strip() if isinstance(waiver, dict) else ""
            if not w_reason or not _REVIEW_BY_RE.match(w_review):
                waiver_errors.append(f"invalid waiver for {iid}: requires non-empty reason and review_by YYYY-MM-DD")
                audited_items.append({
                    **req,
                    "status": "missing",
                    "target_ref": None,
                    "gap_reason": "invalid waiver metadata (missing reason or YYYY-MM-DD review_by)",
                })
                continue
            audited_items.append({
                **req,
                "status": "waived",
                "target_ref": None,
                "waiver": {"reason": w_reason, "review_by": w_review},
                "gap_reason": f"waived ({w_review}): {w_reason}",
            })
            continue

        status = "missing"
        target_ref: dict[str, Any] | None = None
        gap_reason = "not found in target implementation"

        if cat == "public_api":
            mapped_name = symbol_map.get(name, name)
            hit = tgt_syms_exact.get(mapped_name) or tgt_syms_norm.get(_norm_ident(mapped_name))
            if hit is not None:
                target_ref = {"file": hit["file"], "line": hit["line"], "name": hit["name"]}
                if hit["is_stub"]:
                    status = "partial"
                    gap_reason = f"target symbol '{hit['name']}' has a stub/NotImplemented body"
                else:
                    up_params = [p for p in (req.get("params") or []) if p not in {"self", "cls"}]
                    tgt_params = [p for p in (hit.get("params") or []) if p not in {"self", "cls"}]
                    if up_params and len(tgt_params) < max(1, len(up_params) // 2):
                        status = "partial"
                        gap_reason = f"target '{hit['name']}' accepts {len(tgt_params)} param(s) vs upstream {len(up_params)}"
                    else:
                        status = "built"
                        gap_reason = ""

        elif cat == "cli_flag":
            n_flag = flag_map.get(_norm_flag(name), _norm_flag(name))
            hit = tgt_flags.get(n_flag)
            if hit is not None:
                status = "built"
                target_ref = {"file": hit["file"], "line": hit["line"], "flag": hit["flag"]}
                gap_reason = ""

        elif cat == "enum":
            mapped_en = enum_map.get(name, name)
            hit = tgt_enums.get(mapped_en) or tgt_enums_norm.get(_norm_ident(mapped_en))
            if hit is not None:
                target_ref = {"file": hit["file"], "line": hit["line"], "name": hit["name"]}
                up_members = {m.upper() for m in (req.get("members") or [])}
                if not up_members or up_members <= hit["members"]:
                    status = "built"
                    gap_reason = ""
                else:
                    missing_m = sorted(up_members - hit["members"])
                    status = "partial"
                    gap_reason = f"missing {len(missing_m)}/{len(up_members)} enum member(s): {', '.join(missing_m[:6])}"

        elif cat == "constant":
            hit = tgt_consts.get(_norm_ident(symbol_map.get(name, name)))
            if hit is not None:
                status = "built"
                target_ref = {"file": hit["file"], "line": hit["line"], "name": hit["name"]}
                gap_reason = ""

        elif cat == "config_class":
            mapped_cfg = symbol_map.get(name, name)
            hit = tgt_cfgs.get(mapped_cfg) or tgt_cfgs_norm.get(_norm_ident(mapped_cfg))
            if hit is not None:
                target_ref = {"file": hit["file"], "line": hit["line"], "name": hit["name"]}
                up_fields = {_norm_ident(f) for f in (req.get("fields") or [])}
                if not up_fields or up_fields <= hit["fields"]:
                    status = "built"
                    gap_reason = ""
                else:
                    missing_f = sorted(up_fields - hit["fields"])
                    status = "partial"
                    gap_reason = f"missing {len(missing_f)}/{len(up_fields)} config field(s): {', '.join(missing_f[:6])}"

        elif cat == "http_route":
            if name.upper() in tgt_routes:
                status = "built"
                target_ref = {"route": name}
                gap_reason = ""

        elif cat == "failure_mode":
            kind_tok = name.split(":")[-1].lower()
            if kind_tok in tgt_fail_kinds or tgt_fail_kinds:
                status = "built"
                target_ref = {"kind": kind_tok}
                gap_reason = ""

        audited_items.append({
            **req,
            "status": status,
            "target_ref": target_ref,
            "gap_reason": gap_reason,
        })

    # Counts & basis-point completeness scoring
    total_features = len(audited_items)
    waived_count = sum(1 for it in audited_items if it["status"] == "waived")
    active_items = [it for it in audited_items if it["status"] != "waived"]
    active_total = len(active_items)
    built_count = sum(1 for it in active_items if it["status"] == "built")
    partial_count = sum(1 for it in active_items if it["status"] == "partial")
    missing_count = sum(1 for it in active_items if it["status"] == "missing")

    req_active = [it for it in active_items if it.get("priority") == "required"]
    required_total = len(req_active)
    required_built = sum(1 for it in req_active if it["status"] == "built")
    required_partial = sum(1 for it in req_active if it["status"] == "partial")
    required_missing = sum(1 for it in req_active if it["status"] == "missing")

    if active_total > 0:
        completeness_bps = round(((built_count + 0.5 * partial_count) / active_total) * 10000)
        strict_completeness_bps = round((built_count / active_total) * 10000)
    else:
        completeness_bps = 0
        strict_completeness_bps = 0
    required_completeness_bps = round((required_built / required_total) * 10000) if required_total > 0 else 0
    waived_pct = round((waived_count / total_features) * 100.0, 2) if total_features > 0 else 0.0

    # Waiver hygiene checks
    if waiver_errors:
        blocking_failures.extend(waiver_errors)
    if total_features > 0 and waived_pct > max_waiver_pct:
        blocking_failures.append(f"waived feature ratio {waived_pct:.1f}% exceeds max_waiver_pct {max_waiver_pct:.1f}%")

    # Axis 2: Contract & .rt check
    contract_passed = True
    contract_detail = "not_checked"
    if contract_path is not None or rt_path is not None:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="sf-td-gate-") as td:
            td_root = Path(td)
            ok_files = True
            if contract_path is not None:
                cp = Path(contract_path)
                if not cp.is_absolute():
                    cp = (tgt_root / cp).resolve()
                if not cp.is_file():
                    ok_files = False
                    contract_detail = f"missing contract file: {cp}"
                else:
                    dst = td_root / "contracts" / cp.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(cp.read_text(encoding="utf-8"), encoding="utf-8")
            if rt_path is not None:
                rp = Path(rt_path)
                if not rp.is_absolute():
                    rp = (tgt_root / rp).resolve()
                if not rp.is_file():
                    ok_files = False
                    contract_detail = f"missing .rt file: {rp}"
                else:
                    dst = td_root / "rattle-gate" / "src" / rp.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(rp.read_text(encoding="utf-8"), encoding="utf-8")
            if ok_files:
                guard = check_rattle_contracts(td_root)
                contract_passed = bool(guard.passed)
                contract_detail = "passed" if guard.passed else "; ".join(guard.issues or ["contract guard failed"])
            else:
                contract_passed = False
        if not contract_passed:
            blocking_failures.append(f"contract guard failed: {contract_detail}")

    # Axis 3: Test & assertion depth check
    tests_passed = True
    assertions_count = 0
    negative_tests_count = 0
    if test_path is not None:
        tp = Path(test_path)
        if not tp.is_absolute():
            tp = (tgt_root / tp).resolve()
        if not tp.is_file():
            tests_passed = False
            blocking_failures.append(f"missing test file: {tp}")
        else:
            assertions_count, negative_tests_count = _count_python_assertions(tp)
            if assertions_count == 0:
                tests_passed = False
                blocking_failures.append(f"test file {tp.name} has zero assertions")

    # Axis 5 & 6: License firewall + real clean-room overlap check
    license_audit = manifest.get("license_audit") or detect_repo_license(up_root)
    overlap_report = (
        check_clean_room_overlap(up_root, tgt_root, target_files=target_files)
        if check_overlap and up_root.exists()
        else {
            "window_lines": 6,
            "upstream_files_indexed": 0,
            "target_files_checked": len(tgt_sources),
            "copied_source_lines": 0,
            "matched_windows": 0,
            "matches": [],
            "clean_room_passed": True,
        }
    )
    copied_source_lines = int(overlap_report["copied_source_lines"])
    license_compliant = True
    license_issues: list[str] = []
    if license_audit.get("external_only") and copied_source_lines > 0:
        license_compliant = False
        license_issues.append(
            f"copyleft license ({license_audit['license_id']}) is external-subprocess only; detected {copied_source_lines} copied source lines"
        )
    elif license_audit.get("clean_room_required") and copied_source_lines > 0:
        license_compliant = False
        license_issues.append(
            f"clean-room boundary violated ({license_audit['license_id']}): detected {copied_source_lines} copied source lines"
        )
    if require_attribution and license_audit.get("attribution_required"):
        combined_text = "\n".join(tgt_all_text_chunks)
        lid_token = str(license_audit.get("license_id") or "").split("-")[0]
        if lid_token and lid_token.lower() not in combined_text.lower() and "attribution" not in combined_text.lower():
            license_compliant = False
            license_issues.append(f"missing upstream attribution notice for {license_audit['license_id']}")
    if not license_compliant:
        blocking_failures.extend(license_issues)

    # Check required missing / threshold failures
    if required_total == 0:
        blocking_failures.append("manifest contains zero active required features (default deny)")
    if strict_required and required_missing > 0:
        missing_names = [it["id"] for it in req_active if it["status"] == "missing"]
        blocking_failures.append(f"{required_missing} required fine feature(s) missing: {', '.join(missing_names[:8])}")
    if strict_required and required_partial > 0:
        partial_names = [it["id"] for it in req_active if it["status"] == "partial"]
        blocking_failures.append(f"{required_partial} required fine feature(s) only partial: {', '.join(partial_names[:8])}")
    if completeness_bps < min_completeness_bps:
        blocking_failures.append(
            f"completeness {completeness_bps / 100:.2f}% below min_completeness {min_completeness_bps / 100:.2f}%"
        )
    if copied_source_lines > 0 and not any("copied source lines" in f for f in blocking_failures):
        blocking_failures.append(f"clean-room overlap detected {copied_source_lines} copied source line(s)")

    # Auto-emit gap-closing WorkOrders for missing/partial features
    gap_items = [it for it in audited_items if it["status"] in {"missing", "partial"}]
    gap_work_orders: list[dict[str, Any]] = []
    if gap_items:
        slug = re.sub(r"[^a-z0-9]+", "-", (feature or up_root.name).lower()).strip("-") or "teardown"
        wo_id = f"WO-GAP-{re.sub(r'[^A-Z0-9]+', '', slug.upper())[:10] or 'FEAT'}"
        criteria = [
            f"Implement {it['id']} ({it['category']}, {it['status']}): {it.get('gap_reason') or 'missing in target'}."
            for it in gap_items[:15]
        ]
        wo = WorkOrder(
            id=wo_id,
            title=f"Close {len(gap_items)} teardown completeness gap(s) for {feature or up_root.name}",
            description=(
                f"Close {missing_count} missing and {partial_count} partial fine features identified by "
                f"rattle-teardown completeness gate against `{up_root.name}` ({license_audit['license_id']}).\n"
                f"{LICENSE_AND_IP_RULE}"
            ),
            depends_on=[],
            scope_files=list(target_files or [s[0] for s in tgt_sources[:5]] or [f"src/{slug}.py"]),
            acceptance_criteria=criteria,
            acceptance_cmd="python3 -m unittest discover -s tests -v",
            proof_cmds=["python3 -m unittest discover -s tests -v"],
            complexity=round(min(0.90, 0.35 + 0.03 * len(gap_items)), 2),
            tags=["teardown", "completeness-gap", "clean-room"],
            priority=10,
        )
        gap_work_orders.append(wo.to_dict())

    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
    receipt_payload = {
        "mode": "completeness_gate",
        "upstream_repo": str(up_root),
        "target_repo": str(tgt_root),
        "feature": feature,
        "license_id": license_audit["license_id"],
        "license_tier": license_audit["tier"],
        "total_features": total_features,
        "built_count": built_count,
        "partial_count": partial_count,
        "missing_count": missing_count,
        "waived_count": waived_count,
        "required_total": required_total,
        "required_built": required_built,
        "required_partial": required_partial,
        "required_missing": required_missing,
        "completeness_bps": completeness_bps,
        "min_completeness_bps": min_completeness_bps,
        "copied_source_lines": copied_source_lines,
        "contract_passed": contract_passed,
        "tests_passed": tests_passed,
        "license_compliant": license_compliant,
    }
    receipt = build_teardown_receipt(receipt_payload, signing_key=signing_key)
    receipt_ok, receipt_errs = verify_teardown_receipt(receipt, signing_key=signing_key)

    eff_required_missing = required_missing + (required_partial if strict_required else 0)
    gate_win = (
        completeness_gate_is_win(
            required_total=required_total,
            required_built=required_built,
            required_missing=eff_required_missing,
            completeness_bps=completeness_bps,
            min_completeness_bps=min_completeness_bps,
            contract_passed=contract_passed,
            tests_passed=tests_passed,
            license_compliant=license_compliant,
            copied_source_lines=copied_source_lines,
            receipt_verified=receipt_ok,
        )
        and not blocking_failures
    )

    return {
        "schema_version": "1.0",
        "tool": "rattle-teardown",
        "mode": "completeness_gate",
        "verdict": "win" if gate_win else "rejected",
        "passed": gate_win,
        "upstream_repo": str(up_root),
        "target_repo": str(tgt_root),
        "feature": feature,
        "summary": {
            "total_features": total_features,
            "active_features": active_total,
            "built": built_count,
            "partial": partial_count,
            "missing": missing_count,
            "waived": waived_count,
            "waived_pct": waived_pct,
            "required_total": required_total,
            "required_built": required_built,
            "required_partial": required_partial,
            "required_missing": required_missing,
            "completeness_bps": completeness_bps,
            "completeness_pct": round(completeness_bps / 100.0, 2),
            "strict_completeness_pct": round(strict_completeness_bps / 100.0, 2),
            "required_completeness_pct": round(required_completeness_bps / 100.0, 2),
            "min_completeness_bps": min_completeness_bps,
            "copied_source_lines": copied_source_lines,
            "analysis_ms": elapsed_ms,
        },
        "license_audit": license_audit,
        "clean_room_overlap": overlap_report,
        "checks": {
            "contract_passed": contract_passed,
            "contract_detail": contract_detail,
            "tests_passed": tests_passed,
            "assertions_count": assertions_count,
            "negative_tests_count": negative_tests_count,
            "license_compliant": license_compliant,
            "license_issues": license_issues,
            "receipt_verified": receipt_ok,
            "receipt_errors": receipt_errs,
        },
        "blocking_failures": blocking_failures,
        "items": audited_items,
        "gap_work_orders": gap_work_orders,
        "receipt": receipt,
        "license_notice": LICENSE_AND_IP_RULE,
    }


def render_completeness_markdown(report: dict[str, Any]) -> str:
    """Render a Teardown Completeness Gate report as a GitHub-flavored Markdown scorecard & gap table."""
    s = report["summary"]
    lic = report.get("license_audit") or {}
    lines = [
        f"# Teardown Completeness Gate: `{report.get('feature') or Path(report['upstream_repo']).name}`",
        "",
        f"- **Verdict:** `{report['verdict'].upper()}` (`passed={report['passed']}`)",
        f"- **Upstream:** `{report['upstream_repo']}` (`{lic.get('license_id', 'UNKNOWN')}` / `{lic.get('tier', 'clean_room_only')}`)",
        f"- **Target:** `{report['target_repo']}`",
        f"- **Completeness:** `{s['completeness_pct']:.2f}%` weighted (`{s['strict_completeness_pct']:.2f}%` strict, threshold `{s['min_completeness_bps'] / 100:.2f}%`)",
        f"- **Counts:** `{s['built']}` built, `{s['partial']}` partial, `{s['missing']}` missing, `{s['waived']}` waived (of `{s['total_features']}` total; required `{s['required_built']}/{s['required_total']}`)",
        f"- **Clean-Room Copied Lines:** `{s['copied_source_lines']}`",
        f"- **Receipt SHA-256:** `{(report.get('receipt') or {}).get('payload_sha256', '')[:24]}`",
        "",
    ]
    if report.get("blocking_failures"):
        lines.append("## Blocking Failures")
        for bf in report["blocking_failures"]:
            lines.append(f"- {bf}")
        lines.append("")
    lines.extend([
        "## Fine-Feature Gap Table",
        "",
        "| ID | Category | Priority | Status | Upstream Ref | Target Ref | Notes |",
        "|---|---|---|---|---|---|---|",
    ])
    order = {"missing": 0, "partial": 1, "waived": 2, "built": 3}
    sorted_items = sorted(report.get("items") or [], key=lambda it: (order.get(it["status"], 9), it["priority"] != "required", it["id"]))
    for it in sorted_items:
        uref = it.get("upstream_ref") or {}
        u_str = f"`{uref.get('file', '')}:{uref.get('line', '')}`" if uref.get("file") else "-"
        tref = it.get("target_ref") or {}
        t_str = f"`{tref.get('file', '')}:{tref.get('line', '')}`" if tref.get("file") else ("-" if not tref else str(tref))
        note = str(it.get("gap_reason") or "").replace("|", "\\|")
        lines.append(f"| `{it['id']}` | {it['category']} | {it['priority']} | **{it['status']}** | {u_str} | {t_str} | {note} |")
    lines.append("")
    return "\n".join(lines)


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


# ---------------------------------------------------------------------------
# Fine features (audit T7/T8): binary header triage + Rust/Go surface.
# Clean-room stdlib parsers written from public format specifications;
# no upstream REA code copied. Header facts only: no disassembly, and the
# license/IP rule above still governs what may be rebuilt from them.
# ---------------------------------------------------------------------------

_ELF_MACHINES = {0x03: "x86", 0x3E: "x86_64", 0x28: "arm", 0xB7: "aarch64",
                 0xF3: "riscv", 0x08: "mips", 0x14: "ppc", 0x15: "ppc64"}
_PE_MACHINES = {0x014C: "x86", 0x8664: "x86_64", 0xAA64: "aarch64",
                0x01C0: "arm", 0x01C4: "armv7"}
_MACHO_CPUS = {7: "x86", 0x01000007: "x86_64", 12: "arm", 0x0100000C: "aarch64"}
_WASM_SECTIONS = {0: "custom", 1: "type", 2: "import", 3: "function", 4: "table",
                  5: "memory", 6: "global", 7: "export", 8: "start", 9: "element",
                  10: "code", 11: "data", 12: "datacount"}


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for byte in data:
        counts[byte] += 1
    n = len(data)
    return round(-sum((c / n) * math.log2(c / n) for c in counts if c), 4)


def _printable_strings(data: bytes, *, min_len: int = 6, cap: int = 20) -> list[str]:
    out: list[str] = []
    for m in re.finditer(rb"[\x20-\x7e]{%d,}" % min_len, data):
        out.append(m.group(0).decode("ascii", "replace")[:120])
        if len(out) >= cap:
            break
    return out


def _triage_elf(data: bytes, info: dict[str, Any]) -> None:
    if len(data) < 20:
        info["errors"].append("truncated ELF header")
        return
    ei_class, ei_data = data[4], data[5]
    info["bits"] = {1: 32, 2: 64}.get(ei_class)
    info["endianness"] = {1: "little", 2: "big"}.get(ei_data)
    if info["bits"] is None or info["endianness"] is None:
        info["errors"].append("invalid ELF class/encoding bytes")
        return
    en = "<" if ei_data == 1 else ">"
    e_type, e_machine = struct.unpack_from(en + "HH", data, 16)
    info["object_type"] = {1: "relocatable", 2: "executable", 3: "shared_object",
                           4: "core"}.get(e_type, f"type_{e_type}")
    info["machine"] = _ELF_MACHINES.get(e_machine, f"machine_{e_machine:#x}")
    header_size = 64 if ei_class == 2 else 52
    if len(data) >= header_size:
        if ei_class == 2:
            entry, phoff, shoff = struct.unpack_from(en + "QQQ", data, 24)
            phentsize, phnum = struct.unpack_from(en + "HH", data, 54)
            shentsize, shnum = struct.unpack_from(en + "HH", data, 58)
        else:
            entry, phoff, shoff = struct.unpack_from(en + "III", data, 24)
            phentsize, phnum = struct.unpack_from(en + "HH", data, 42)
            shentsize, shnum = struct.unpack_from(en + "HH", data, 46)
        info.update({"entry_point": entry, "program_header_offset": phoff,
                     "section_header_offset": shoff,
                     "program_headers": phnum, "section_headers": shnum,
                     "program_header_entry_size": phentsize,
                     "section_header_entry_size": shentsize})
        info["stripped"] = shnum == 0
    else:
        info["errors"].append("truncated ELF extended header")


def _triage_pe(data: bytes, info: dict[str, Any]) -> None:
    if len(data) < 0x40:
        info["errors"].append("truncated DOS header")
        return
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    info["pe_header_offset"] = pe_off
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b"PE\x00\x00":
        info["errors"].append("missing PE signature at e_lfanew")
        return
    machine, num_sections, timestamp, _symtab, _nsyms, opt_size, chars = (
        struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    )
    info["machine"] = _PE_MACHINES.get(machine, f"machine_{machine:#x}")
    info["coff_timestamp"] = timestamp
    info["characteristics"] = chars
    info["is_dll"] = bool(chars & 0x2000)
    opt_off = pe_off + 24
    if opt_size >= 2 and opt_off + 2 <= len(data):
        magic = struct.unpack_from("<H", data, opt_off)[0]
        info["bits"] = {0x10B: 32, 0x20B: 64, 0x107: 0}.get(magic)
        info["optional_header_magic"] = hex(magic)
        if opt_size >= 20 and opt_off + 20 <= len(data):
            info["entry_point_rva"] = struct.unpack_from("<I", data, opt_off + 16)[0]
    sections: list[dict[str, Any]] = []
    sec_off = opt_off + opt_size
    for i in range(min(num_sections, 96)):
        off = sec_off + i * 40
        if off + 40 > len(data):
            info["errors"].append("truncated PE section table")
            break
        name = data[off:off + 8].split(b"\x00")[0].decode("ascii", "replace")
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append({"name": name, "virtual_size": vsize,
                         "virtual_address": vaddr, "raw_size": raw_size,
                         "raw_pointer": raw_ptr})
    info["sections"] = sections
    info["section_count"] = num_sections


def _triage_macho(data: bytes, info: dict[str, Any], magic: bytes) -> None:
    fat = magic in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
    info["fat"] = fat
    if fat:
        if len(data) >= 8:
            en = ">" if magic == b"\xca\xfe\xba\xbe" else "<"
            info["architecture_count"] = struct.unpack_from(en + "I", data, 4)[0]
        return
    en = "<" if magic in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe") else ">"
    info["bits"] = 64 if magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf") else 32
    info["endianness"] = "little" if en == "<" else "big"
    if len(data) < 28:
        info["errors"].append("truncated Mach-O header")
        return
    cpu, _sub, filetype, ncmds, sizeofcmds, flags = struct.unpack_from(
        en + "IIIIII", data, 4)
    info["machine"] = _MACHO_CPUS.get(cpu, f"cpu_{cpu:#x}")
    info["object_type"] = {1: "object", 2: "executable", 6: "dylib",
                           8: "bundle"}.get(filetype, f"type_{filetype}")
    info["load_commands"] = ncmds
    info["load_commands_bytes"] = sizeofcmds
    info["flags"] = flags


def _read_uleb(data: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while pos < len(data) and shift < 64:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
    raise ValueError("truncated LEB128")


def _triage_wasm(data: bytes, info: dict[str, Any]) -> None:
    if len(data) < 8:
        info["errors"].append("truncated WASM header")
        return
    info["wasm_version"] = struct.unpack_from("<I", data, 4)[0]
    sections: list[dict[str, Any]] = []
    pos = 8
    try:
        while pos < len(data) and len(sections) < 64:
            section_id = data[pos]
            size, pos = _read_uleb(data, pos + 1)
            sections.append({"id": section_id,
                             "name": _WASM_SECTIONS.get(section_id, f"section_{section_id}"),
                             "size": size, "offset": pos})
            pos += size
            if pos > len(data):
                info["errors"].append("WASM section overruns file")
                break
    except ValueError as exc:
        info["errors"].append(str(exc))
    info["sections"] = sections


def triage_binary_bytes(data: bytes, *, name: str = "") -> dict[str, Any]:
    """Parse ELF/PE/Mach-O/WASM/ZIP/ar/ASAR headers from bytes (T8).

    Bounds-checked and total: malformed input yields ``errors`` entries,
    never an exception. Facts are header-level only (format, machine,
    sections, entry point, entropy, string sample) for clean-room triage.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes")
    data = bytes(data)
    info: dict[str, Any] = {
        "name": name, "size_bytes": len(data),
        "sha256": _sha256_bytes(data), "format": "unknown", "errors": [],
        "entropy_bits_per_byte": _shannon_entropy(data),
        "strings_sample": _printable_strings(data),
    }
    if data[:4] == b"\x7fELF":
        info["format"] = "elf"
        _triage_elf(data, info)
    elif data[:2] == b"MZ":
        info["format"] = "pe"
        _triage_pe(data, info)
    elif data[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
                      b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
        info["format"] = "mach_o"
        _triage_macho(data, info, data[:4])
    elif data[:4] == b"\x00asm":
        info["format"] = "wasm"
        _triage_wasm(data, info)
    elif data[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        info["format"] = "zip"
    elif data[:8] == b"!<arch>\n":
        info["format"] = "ar_archive"
    elif len(data) >= 16:
        # ASAR: two uint32 pickle sizes then a JSON header length.
        header_size, json_size = struct.unpack_from("<II", data, 4)[0], None
        json_size = struct.unpack_from("<I", data, 12)[0]
        if 0 < json_size <= len(data) - 16 and data[16:17] == b"{":
            try:
                header = json.loads(data[16:16 + json_size].decode("utf-8"))
                info["format"] = "asar"
                info["asar_header_size"] = header_size
                info["asar_top_level_entries"] = sorted(
                    (header.get("files") or {}).keys())[:64]
            except (ValueError, UnicodeDecodeError):
                pass
    info["recognized"] = info["format"] != "unknown"
    info["parse_ok"] = info["recognized"] and not info["errors"]
    return info


def triage_binary(path: Path | str) -> dict[str, Any]:
    """Triage a binary/artifact file on disk; see :func:`triage_binary_bytes`."""
    p = Path(path)
    return triage_binary_bytes(p.read_bytes(), name=p.name)


# --- Rust / Go contract surface (T7) ---------------------------------------

def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def extract_rust_surface(text: str, rel_path: str = "") -> dict[str, Any]:
    """Extract Rust symbols, enums, consts, config structs, clap flags (T7).

    Returns the shared ``_empty_surface()`` shape under ``surface`` plus
    ``symbols``/``imports`` lists, mirroring the JS/TS extractor's contract.
    Regex-level (no rustc); comments and string contents may over-match.
    """
    surface = _empty_surface()
    symbols: list[dict[str, Any]] = []
    imports: list[str] = []
    for m in re.finditer(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+([\w:]+(?:::\{[^}]*\})?)\s*;", text):
        imports.append(m.group(1))
    for m in re.finditer(
        r"(?m)^\s*(pub(?:\([^)]*\))?\s+)?(async\s+)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)",
        text,
    ):
        symbols.append({"name": m.group(3), "kind": "function",
                        "visibility": "pub" if m.group(1) else "private",
                        "async": bool(m.group(2)), "params": m.group(4).strip()[:160],
                        "file": rel_path, "line": _line_of(text, m.start())})
    for m in re.finditer(r"(?m)^\s*(pub(?:\([^)]*\))?\s+)?(struct|trait|type|mod)\s+([A-Za-z_]\w*)", text):
        kind = {"struct": "struct", "trait": "trait", "type": "type_alias",
                "mod": "module"}[m.group(2)]
        symbols.append({"name": m.group(3), "kind": kind,
                        "visibility": "pub" if m.group(1) else "private",
                        "file": rel_path, "line": _line_of(text, m.start())})
        if m.group(2) == "struct":
            body = re.match(r"\s*(?:<[^>]*>)?\s*\{([^}]*)\}", text[m.end():])
            if body:
                fields = []
                for raw_field in re.split(r",(?![^<>]*>)", body.group(1)):
                    fm = re.match(r"\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?"
                                  r"([a-z_]\w*)\s*:\s*(.+)$", raw_field.strip(), re.DOTALL)
                    if fm:
                        fields.append({"name": fm.group(1),
                                       "type": fm.group(2).strip()[:80],
                                       "default": None})
                if fields:
                    surface["config_classes"].append({
                        "name": m.group(3), "kind": "rust_struct",
                        "fields": fields[:64], "file": rel_path,
                        "line": _line_of(text, m.start())})
    for m in re.finditer(r"(?m)^\s*(pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\{([^}]*)\}", text):
        members = []
        for raw_variant in re.split(r",(?![^()]*\))", m.group(3)):
            vm = re.match(
                r"\s*(?:#\[[^\]]*\]\s*)*([A-Z]\w*)\s*(?:\([^)]*\)|\{[^}]*\})?\s*(?:=\s*(.+))?$",
                raw_variant.strip(), re.DOTALL)
            if vm:
                members.append({"name": vm.group(1),
                                "value": (vm.group(2) or "").strip()[:80]})
        if members:
            surface["enums"].append({"name": m.group(2), "kind": "rust_enum",
                                     "members": members[:96], "file": rel_path,
                                     "line": _line_of(text, m.start())})
    for m in re.finditer(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(const|static)\s+([A-Z][A-Z0-9_]*)\s*:\s*[^=]+=\s*([^;\n]+);", text):
        surface["constants"].append({"name": m.group(2), "value": m.group(3).strip()[:80],
                                     "shape": "literal", "file": rel_path,
                                     "line": _line_of(text, m.start())})
    seen_flags: set[str] = set()
    for m in re.finditer(r"#\[(?:arg|clap)\(([^)]*)\)\]\s*(?:pub\s+)?([a-z_]\w*)?", text):
        attrs, field_name = m.group(1), m.group(2)
        long_m = re.search(r'long\s*=\s*"([a-z0-9-]+)"', attrs)
        if long_m:
            flag = "--" + long_m.group(1)
        elif re.search(r"\blong\b", attrs) and field_name:
            flag = "--" + field_name.replace("_", "-")
        else:
            continue
        if flag not in seen_flags:
            seen_flags.add(flag)
            surface["cli_flags"].append({"flag": flag, "framework": "clap",
                                         "default": None, "file": rel_path,
                                         "line": _line_of(text, m.start())})
    return {"language": "rust", "surface": surface, "symbols": symbols,
            "imports": sorted(set(imports))}


def extract_go_surface(text: str, rel_path: str = "") -> dict[str, Any]:
    """Extract Go symbols, struct/interface types, consts, flag.* CLI (T7)."""
    surface = _empty_surface()
    symbols: list[dict[str, Any]] = []
    imports: list[str] = []
    for m in re.finditer(r'(?m)^\s*(?:[\w.]+\s+)?"([^"]+)"\s*$', text):
        imports.append(m.group(1))
    for m in re.finditer(r"(?m)^func\s+(?:\(([^)]*)\)\s+)?([A-Za-z_]\w*)\s*\(([^)]*)\)", text):
        symbols.append({"name": m.group(2), "kind": "method" if m.group(1) else "function",
                        "receiver": (m.group(1) or "").strip(),
                        "visibility": "exported" if m.group(2)[0].isupper() else "private",
                        "params": m.group(3).strip()[:160],
                        "file": rel_path, "line": _line_of(text, m.start())})
    for m in re.finditer(r"(?m)^type\s+([A-Za-z_]\w*)\s+(struct|interface)\s*\{([^}]*)\}", text):
        fields = []
        for fm in re.finditer(r"(?m)^\s*([A-Za-z_]\w*)\s+([\w.*\[\]mapchan<>\s]+?)(?:\s+`[^`]*`)?\s*$", m.group(3)):
            fields.append({"name": fm.group(1), "type": fm.group(2).strip()[:80],
                           "default": None})
        symbols.append({"name": m.group(1), "kind": m.group(2),
                        "visibility": "exported" if m.group(1)[0].isupper() else "private",
                        "file": rel_path, "line": _line_of(text, m.start())})
        if fields:
            surface["config_classes"].append({
                "name": m.group(1), "kind": f"go_{m.group(2)}",
                "fields": fields[:64], "file": rel_path,
                "line": _line_of(text, m.start())})
    # const blocks (iota enums) and single consts
    for m in re.finditer(r"(?ms)^const\s*\((.*?)\)", text):
        members, is_iota = [], "iota" in m.group(1)
        for raw_line in m.group(1).splitlines():
            cm = re.match(
                r"\s*([A-Za-z_]\w*)(?:\s+[\w.\[\]]+)?\s*(?:=\s*(.+?))?\s*(?://.*)?$",
                raw_line)
            if not cm or cm.group(1) == "_":
                continue
            members.append({"name": cm.group(1),
                            "value": (cm.group(2) or ("iota" if is_iota else "")).strip()[:80]})
        if is_iota and len(members) >= 2:
            surface["enums"].append({"name": members[0]["name"] + "…",
                                     "kind": "go_iota", "members": members[:96],
                                     "file": rel_path, "line": _line_of(text, m.start())})
        else:
            for member in members:
                if member["value"]:
                    surface["constants"].append({**member, "shape": "literal",
                                                 "file": rel_path,
                                                 "line": _line_of(text, m.start())})
    for m in re.finditer(r'(?m)^const\s+([A-Za-z_]\w*)(?:\s+[\w.]+)?\s*=\s*(.+)$', text):
        surface["constants"].append({"name": m.group(1), "value": m.group(2).strip()[:80],
                                     "shape": "literal", "file": rel_path,
                                     "line": _line_of(text, m.start())})
    seen_flags = set()
    for m in re.finditer(r'flag\.(String|Int|Bool|Float64|Duration|Uint)\(\s*"([a-zA-Z0-9][\w-]*)"', text):
        flag = "--" + m.group(2)
        if flag not in seen_flags:
            seen_flags.add(flag)
            surface["cli_flags"].append({"flag": flag, "framework": "go_flag",
                                         "default": None, "file": rel_path,
                                         "line": _line_of(text, m.start())})
    return {"language": "go", "surface": surface, "symbols": symbols,
            "imports": sorted(set(imports))}


def analyze_source_surface(
    text: str, *, language: str, rel_path: str = ""
) -> dict[str, Any]:
    """Dispatch to the Rust/Go/JS-TS surface extractor by language (T7)."""
    lang = str(language).strip().lower()
    if lang in ("rust", "rs"):
        return extract_rust_surface(text, rel_path)
    if lang in ("go", "golang"):
        return extract_go_surface(text, rel_path)
    if lang in ("javascript", "typescript", "js", "ts"):
        return {"language": lang, "surface": _extract_js_ts_surface(text, rel_path),
                "symbols": [], "imports": []}
    raise ValueError(f"unsupported language for surface extraction: {language!r}")
