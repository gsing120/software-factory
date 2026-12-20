"""Rattle Anything: behavior recording, contract extraction, and differentially-verified migration.

Inspired by Rust-Anything-style incremental legacy migration:
1. Record real execution behavior (inputs, outputs, exceptions, timing, AST call
   graph, and leaf-first topological order) from a target Python module with
   offline-verifiable SHA-256/HMAC receipts.
2. Extract a clean-room Rattle behavioral contract (markdown + starter `.rt`
   skeleton) directly from recorded traces and validate it against
   ``rattle_contract_guard``.
3. Migrate piece-by-piece in leaf-first topological order. A candidate piece
   counts as migrated ONLY when 100% of recorded traces match (both normal
   returns and expected exception classes) with zero mismatches and a valid
   receipt. Anything else is rejected under default deny.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import hmac
import importlib
import importlib.util
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable

from .models import utc_now_iso

RECEIPT_SCHEMA_VERSION = "1.0"
DEFAULT_FLOAT_TOL = 1e-9
_MAX_JSON_DEPTH = 32


# ---------------------------------------------------------------------------
# Verdict Core (mirrors rattle-anything/src/lib.rt)
# ---------------------------------------------------------------------------


def recording_is_valid(
    functions_count: int,
    traces_count: int,
    syntax_errors: int,
    receipt_verified: bool,
) -> bool:
    """Mirror of ``recording_is_valid`` in ``rattle-anything/src/lib.rt``."""
    return (
        functions_count > 0
        and traces_count > 0
        and syntax_errors == 0
        and bool(receipt_verified)
    )


def piece_differential_is_win(
    traces_total: int,
    traces_matched: int,
    mismatches: int,
    receipt_verified: bool,
) -> bool:
    """Mirror of ``piece_differential_is_win`` in ``rattle-anything/src/lib.rt``."""
    return (
        traces_total > 0
        and traces_matched == traces_total
        and mismatches == 0
        and bool(receipt_verified)
    )


def migration_is_complete(
    pieces_total: int,
    pieces_migrated: int,
    total_traces_verified: int,
    receipt_verified: bool,
) -> bool:
    """Mirror of ``migration_is_complete`` in ``rattle-anything/src/lib.rt``."""
    return (
        pieces_total > 0
        and pieces_migrated == pieces_total
        and total_traces_verified > 0
        and bool(receipt_verified)
    )


# ---------------------------------------------------------------------------
# Canonical Serialization, Value Equality & Offline Receipts
# ---------------------------------------------------------------------------


def _canonical_json_bytes(data: Any) -> bytes:
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(data: Any) -> str:
    return _sha256_bytes(_canonical_json_bytes(data))


def _to_json_safe(value: Any, *, _depth: int = 0) -> Any:
    """Convert any Python value to a deterministic JSON-safe deep copy."""
    if _depth > _MAX_JSON_DEPTH:
        return {"__repr__": repr(value)}
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item, _depth=_depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _to_json_safe(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (set, frozenset)):
        items = [_to_json_safe(item, _depth=_depth + 1) for item in value]
        items.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True))
        return items
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_hex__": bytes(value).hex()}
    return {"__repr__": repr(value)}


def _value_type_name(value: Any) -> str:
    if value is None:
        return "NoneType"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        if "__float__" in value and len(value) == 1:
            return "float"
        if "__bytes_hex__" in value and len(value) == 1:
            return "bytes"
        return "dict"
    return type(value).__name__


def _values_equal(
    expected: Any,
    actual: Any,
    *,
    float_tol: float = DEFAULT_FLOAT_TOL,
) -> bool:
    """Semantic equality: exact for bool/int/str/None/list/dict, bounded tolerance for float."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, int) and isinstance(actual, int):
        return expected == actual
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(expected, actual, rel_tol=float_tol, abs_tol=float_tol)
    if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
        return False
    if isinstance(expected, str) and isinstance(actual, str):
        return expected == actual
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(
            _values_equal(exp_item, act_item, float_tol=float_tol)
            for exp_item, act_item in zip(expected, actual)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return False
        return all(
            _values_equal(expected[k], actual[k], float_tol=float_tol)
            for k in expected
        )
    return False


def _resolve_signing_key(receipt_key: str | None) -> str:
    if receipt_key is not None:
        return receipt_key
    return os.environ.get("SF_RECEIPT_KEY", "")


def build_anything_receipt(
    payload: dict[str, Any],
    *,
    receipt_type: str = "recording",
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Build a canonical offline-verifiable SHA-256 (+ optional HMAC) receipt."""
    key = _resolve_signing_key(receipt_key)
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": "rattle-anything",
        "receipt_type": receipt_type,
        "created_at": utc_now_iso(),
        "payload": payload,
    }
    canonical = _canonical_json_bytes(envelope)
    digest = _sha256_bytes(canonical)
    signature = (
        hmac.new(key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
        if key
        else ""
    )
    return {
        **envelope,
        "payload_sha256": digest,
        "signature_hmac_sha256": signature,
    }


def verify_recording_receipt(
    data: dict[str, Any],
    *,
    receipt_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Rattle Anything receipt or recording bundle completely offline.

    Accepts either a full bundle dict containing a ``receipt`` key (recording,
    contract, differential result, or session progress) or a standalone receipt
    dict. Uses constant-time ``hmac.compare_digest`` for all digest checks.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return False, ["receipt container must be a dictionary"]

    outer: dict[str, Any] | None = None
    if "receipt" in data and isinstance(data["receipt"], dict):
        outer = data
        receipt = data["receipt"]
    else:
        receipt = data

    expected_sha = receipt.get("payload_sha256")
    if not expected_sha or not isinstance(expected_sha, str):
        return False, ["missing payload_sha256 field"]

    unsigned = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(unsigned)
    actual_sha = _sha256_bytes(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(
            f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}"
        )

    present_sig = receipt.get("signature_hmac_sha256", "")
    if receipt_key:
        if not present_sig or not isinstance(present_sig, str):
            errors.append("missing signature_hmac_sha256 for provided receipt_key")
        else:
            expected_sig = hmac.new(
                receipt_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    if outer is not None and isinstance(receipt.get("payload"), dict):
        payload = receipt["payload"]
        if "traces" in outer and "traces_sha256" in payload:
            actual_traces_sha = _sha256_json(outer["traces"])
            if not hmac.compare_digest(actual_traces_sha, str(payload["traces_sha256"])):
                errors.append("traces_sha256 mismatch against recording traces")
        if "traces" in outer and "traces_count" in payload:
            if len(outer["traces"]) != int(payload["traces_count"]):
                errors.append("traces_count mismatch against recording traces")
        if "source_sha256" in outer and "source_sha256" in payload:
            if not hmac.compare_digest(
                str(outer["source_sha256"]), str(payload["source_sha256"])
            ):
                errors.append("source_sha256 mismatch against receipt payload")
        if "verdict" in outer and "verdict" in payload:
            if str(outer["verdict"]) != str(payload["verdict"]):
                errors.append("verdict mismatch against receipt payload")
        if "contract_markdown" in outer and "contract_sha256" in payload:
            actual_contract_sha = _sha256_bytes(
                str(outer["contract_markdown"]).encode("utf-8")
            )
            if not hmac.compare_digest(
                actual_contract_sha, str(payload["contract_sha256"])
            ):
                errors.append("contract_sha256 mismatch against contract_markdown")

    return len(errors) == 0, errors


verify_anything_receipt = verify_recording_receipt


# ---------------------------------------------------------------------------
# AST Discovery & Leaf-First Topological Ordering
# ---------------------------------------------------------------------------


def _format_function_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, list[dict[str, Any]], str]:
    params: list[dict[str, Any]] = []
    args = node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    pos_defaults_offset = len(pos_args) - len(args.defaults)

    parts: list[str] = []
    for idx, arg in enumerate(pos_args):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        has_default = idx >= pos_defaults_offset
        default_repr = (
            ast.unparse(args.defaults[idx - pos_defaults_offset])
            if has_default
            else ""
        )
        kind = "posonly" if idx < len(args.posonlyargs) else "positional_or_keyword"
        params.append(
            {
                "name": arg.arg,
                "kind": kind,
                "annotation": ann,
                "has_default": has_default,
                "default_repr": default_repr,
            }
        )
        piece = f"{arg.arg}: {ann}" if ann else arg.arg
        if has_default:
            piece = f"{piece} = {default_repr}"
        parts.append(piece)

    if args.vararg is not None:
        ann = ast.unparse(args.vararg.annotation) if args.vararg.annotation else ""
        params.append(
            {
                "name": args.vararg.arg,
                "kind": "var_positional",
                "annotation": ann,
                "has_default": False,
                "default_repr": "",
            }
        )
        parts.append(f"*{args.vararg.arg}: {ann}" if ann else f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")

    for kw_arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        ann = ast.unparse(kw_arg.annotation) if kw_arg.annotation is not None else ""
        has_default = kw_default is not None
        default_repr = ast.unparse(kw_default) if kw_default is not None else ""
        params.append(
            {
                "name": kw_arg.arg,
                "kind": "keyword_only",
                "annotation": ann,
                "has_default": has_default,
                "default_repr": default_repr,
            }
        )
        piece = f"{kw_arg.arg}: {ann}" if ann else kw_arg.arg
        if has_default:
            piece = f"{piece} = {default_repr}"
        parts.append(piece)

    if args.kwarg is not None:
        ann = ast.unparse(args.kwarg.annotation) if args.kwarg.annotation else ""
        params.append(
            {
                "name": args.kwarg.arg,
                "kind": "var_keyword",
                "annotation": ann,
                "has_default": False,
                "default_repr": "",
            }
        )
        parts.append(f"**{args.kwarg.arg}: {ann}" if ann else f"**{args.kwarg.arg}")

    ret_ann = ast.unparse(node.returns) if node.returns is not None else ""
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else ""
    sig = f"{prefix}{node.name}({', '.join(parts)})"
    if ret_ann:
        sig = f"{sig} -> {ret_ann}"
    return sig, params, ret_ann


def _compute_topological_order(
    fn_meta: dict[str, dict[str, Any]],
) -> tuple[list[str], bool]:
    """Compute deterministic leaf-first topological order (callees before callers)."""
    names = list(fn_meta.keys())
    in_degree: dict[str, int] = {}
    callers_of: dict[str, list[str]] = {n: [] for n in names}

    for fn in names:
        deps = [d for d in fn_meta[fn].get("depends_on", []) if d in fn_meta and d != fn]
        in_degree[fn] = len(deps)
        for dep in deps:
            callers_of[dep].append(fn)

    sort_key = lambda n: (int(fn_meta[n].get("lineno", 0)), n)
    ready = sorted([n for n in names if in_degree[n] == 0], key=sort_key)
    order: list[str] = []

    while ready:
        current = ready.pop(0)
        order.append(current)
        for caller in callers_of[current]:
            in_degree[caller] -= 1
            if in_degree[caller] == 0:
                ready.append(caller)
                ready.sort(key=sort_key)

    has_cycle = len(order) < len(names)
    if has_cycle:
        remaining = sorted([n for n in names if n not in order], key=sort_key)
        order.extend(remaining)
    return order, has_cycle


def _inspect_module_ast(
    source_text: str,
    module_path: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]], list[str], bool]:
    tree = ast.parse(source_text, filename=str(module_path))
    fn_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    fn_names = {node.name for node in fn_nodes}
    fn_meta: dict[str, dict[str, Any]] = {}
    call_edges: list[dict[str, str]] = []

    for node in fn_nodes:
        sig, params, ret_ann = _format_function_signature(node)
        callees: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                callee = child.func.id
                if callee in fn_names and callee != node.name:
                    callees.add(callee)
        sorted_callees = sorted(callees)
        for callee in sorted_callees:
            call_edges.append({"caller": node.name, "callee": callee})
        fn_meta[node.name] = {
            "name": node.name,
            "lineno": node.lineno,
            "end_lineno": getattr(node, "end_lineno", node.lineno),
            "is_async": isinstance(node, ast.AsyncFunctionDef),
            "signature": sig,
            "parameters": params,
            "return_annotation": ret_ann,
            "docstring": ast.get_docstring(node) or "",
            "depends_on": sorted_callees,
        }

    topo_order, has_cycle = _compute_topological_order(fn_meta)
    return fn_meta, call_edges, topo_order, has_cycle


# ---------------------------------------------------------------------------
# Behavior Recording
# ---------------------------------------------------------------------------


def _update_bounds(bounds: dict[str, Any], value: Any) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        cur_min = bounds.get("min")
        cur_max = bounds.get("max")
        bounds["min"] = value if cur_min is None else min(cur_min, value)
        bounds["max"] = value if cur_max is None else max(cur_max, value)
    elif isinstance(value, (str, list, dict)):
        length = len(value)
        cur_min = bounds.get("min_len")
        cur_max = bounds.get("max_len")
        bounds["min_len"] = length if cur_min is None else min(cur_min, length)
        bounds["max_len"] = length if cur_max is None else max(cur_max, length)


def _summarize_function_traces(
    fn_meta: dict[str, dict[str, Any]],
    traces: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    traces_by_fn: dict[str, list[dict[str, Any]]] = {name: [] for name in fn_meta}
    for trace in traces:
        fn_name = str(trace.get("function", ""))
        if fn_name in traces_by_fn:
            traces_by_fn[fn_name].append(trace)

    for fn_name, meta in fn_meta.items():
        fn_traces = traces_by_fn[fn_name]
        ok_count = sum(1 for t in fn_traces if t.get("returned"))
        error_count = len(fn_traces) - ok_count
        arg_types: dict[str, set[str]] = {}
        arg_bounds: dict[str, dict[str, Any]] = {}
        return_types: set[str] = set()
        return_bounds: dict[str, Any] = {}
        exceptions: set[str] = set()
        param_names = [p["name"] for p in meta.get("parameters", [])]

        for t in fn_traces:
            for idx, arg_val in enumerate(t.get("args", [])):
                label = param_names[idx] if idx < len(param_names) else f"arg_{idx}"
                arg_types.setdefault(label, set()).add(_value_type_name(arg_val))
                _update_bounds(arg_bounds.setdefault(label, {}), arg_val)
            for k, v in (t.get("kwargs") or {}).items():
                arg_types.setdefault(str(k), set()).add(_value_type_name(v))
                _update_bounds(arg_bounds.setdefault(str(k), {}), v)
            if t.get("returned"):
                ret_val = t.get("return_value")
                return_types.add(_value_type_name(ret_val))
                _update_bounds(return_bounds, ret_val)
            elif t.get("exception_type"):
                exceptions.add(str(t["exception_type"]))

        summaries[fn_name] = {
            **meta,
            "call_count": len(fn_traces),
            "ok_count": ok_count,
            "error_count": error_count,
            "observed_arg_types": {
                k: sorted(v) for k, v in sorted(arg_types.items())
            },
            "observed_arg_bounds": {
                k: v for k, v in sorted(arg_bounds.items()) if v
            },
            "observed_return_types": sorted(return_types),
            "observed_return_bounds": return_bounds,
            "observed_exceptions": sorted(exceptions),
        }
    return summaries


def _rejected_recording(
    module_path: Path,
    reasons: list[str],
    *,
    source_sha256: str = "",
    functions: dict[str, dict[str, Any]] | None = None,
    call_graph_edges: list[dict[str, str]] | None = None,
    topological_order: list[str] | None = None,
    syntax_errors: int = 0,
    out_path: Path | None = None,
    receipt_key: str | None = None,
) -> dict[str, Any]:
    fns = functions or {}
    edges = call_graph_edges or []
    topo = topological_order or []
    traces: list[dict[str, Any]] = []
    payload = {
        "module_name": module_path.stem,
        "module_path": str(module_path),
        "source_sha256": source_sha256,
        "functions_count": len(fns),
        "traces_count": 0,
        "syntax_errors": syntax_errors,
        "topological_order": topo,
        "traces_sha256": _sha256_json(traces),
        "verdict": "rejected",
    }
    receipt = build_anything_receipt(
        payload, receipt_type="recording", receipt_key=receipt_key
    )
    result = {
        "tool": "rattle-anything",
        "verdict": "rejected",
        "reasons": list(reasons),
        "module_name": module_path.stem,
        "module_path": str(module_path),
        "source_sha256": source_sha256,
        "functions": fns,
        "call_graph_edges": edges,
        "topological_order": topo,
        "has_cycle": False,
        "traces": traces,
        "traces_count": 0,
        "syntax_errors": syntax_errors,
        "receipt": receipt,
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


class _CaptureStream(io.StringIO):
    """Nested-call-safe stdio capture stream that forwards to outer captures only."""

    def __init__(self, parent: Any) -> None:
        super().__init__()
        self._parent = parent if isinstance(parent, _CaptureStream) else None

    def write(self, data: str) -> int:
        written = super().write(data)
        if self._parent is not None:
            self._parent.write(data)
        return written

    def flush(self) -> None:
        super().flush()
        if self._parent is not None:
            self._parent.flush()


def record_module(
    module_path: Path,
    *,
    workload_calls: list[dict[str, Any]] | None = None,
    workload_script: str = "",
    workload_fn: Callable[[Any], None] | None = None,
    out_path: Path | None = None,
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Inspect a Python module, execute a workload, and record signed behavioral traces."""
    target = Path(module_path).resolve()
    if not target.is_file():
        return _rejected_recording(
            target,
            [f"module not found: {target}"],
            out_path=out_path,
            receipt_key=receipt_key,
        )

    try:
        source_bytes = target.read_bytes()
        source_text = source_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _rejected_recording(
            target,
            [f"failed to read module source: {exc}"],
            out_path=out_path,
            receipt_key=receipt_key,
        )

    source_sha256 = _sha256_bytes(source_bytes)
    try:
        fn_meta, call_edges, topo_order, has_cycle = _inspect_module_ast(
            source_text, target
        )
    except SyntaxError as exc:
        return _rejected_recording(
            target,
            [f"syntax error at line {exc.lineno}: {exc.msg}"],
            source_sha256=source_sha256,
            syntax_errors=1,
            out_path=out_path,
            receipt_key=receipt_key,
        )

    if not fn_meta:
        return _rejected_recording(
            target,
            ["module defines zero top-level functions"],
            source_sha256=source_sha256,
            out_path=out_path,
            receipt_key=receipt_key,
        )

    synth_name = f"_rattle_anything_mod_{source_sha256[:12]}_{time.monotonic_ns()}"
    spec = importlib.util.spec_from_file_location(synth_name, str(target))
    if spec is None or spec.loader is None:
        return _rejected_recording(
            target,
            [f"unable to create module import spec for {target}"],
            source_sha256=source_sha256,
            functions=fn_meta,
            call_graph_edges=call_edges,
            topological_order=topo_order,
            out_path=out_path,
            receipt_key=receipt_key,
        )

    mod = importlib.util.module_from_spec(spec)
    sys.modules[synth_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        return _rejected_recording(
            target,
            [f"module load failed: {type(exc).__name__}: {exc}"],
            source_sha256=source_sha256,
            functions=fn_meta,
            call_graph_edges=call_edges,
            topological_order=topo_order,
            out_path=out_path,
            receipt_key=receipt_key,
        )
    finally:
        sys.modules.pop(synth_name, None)

    traces: list[dict[str, Any]] = []
    call_counter = 0

    def _make_wrapper(fn_name: str, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_counter
            call_counter += 1
            call_id = f"call-{call_counter:04d}"
            snap_args = [_to_json_safe(a) for a in args]
            snap_kwargs = {str(k): _to_json_safe(v) for k, v in kwargs.items()}
            input_sha256 = _sha256_json(
                {"function": fn_name, "args": snap_args, "kwargs": snap_kwargs}
            )
            slot_idx = len(traces)
            traces.append({})
            prev_out = sys.stdout
            prev_err = sys.stderr
            out_cap = _CaptureStream(prev_out)
            err_cap = _CaptureStream(prev_err)
            sys.stdout = out_cap
            sys.stderr = err_cap
            t0 = time.perf_counter()
            try:
                ret_val = orig_fn(*args, **kwargs)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                captured_out = out_cap.getvalue()
                captured_err = err_cap.getvalue()
                sys.stdout = prev_out
                sys.stderr = prev_err
                exc_type = type(exc).__name__
                output_sha256 = _sha256_json(
                    {
                        "returned": False,
                        "return_value": None,
                        "exception_type": exc_type,
                    }
                )
                traces[slot_idx] = {
                    "call_id": call_id,
                    "function": fn_name,
                    "args": snap_args,
                    "kwargs": snap_kwargs,
                    "returned": False,
                    "return_value": None,
                    "exception_type": exc_type,
                    "exception_message": str(exc),
                    "stdout": captured_out,
                    "stderr": captured_err,
                    "duration_ms": duration_ms,
                    "input_sha256": input_sha256,
                    "output_sha256": output_sha256,
                }
                raise
            finally:
                if sys.stdout is out_cap:
                    sys.stdout = prev_out
                if sys.stderr is err_cap:
                    sys.stderr = prev_err
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            captured_out = out_cap.getvalue()
            captured_err = err_cap.getvalue()
            snap_ret = _to_json_safe(ret_val)
            output_sha256 = _sha256_json(
                {
                    "returned": True,
                    "return_value": snap_ret,
                    "exception_type": None,
                }
            )
            traces[slot_idx] = {
                "call_id": call_id,
                "function": fn_name,
                "args": snap_args,
                "kwargs": snap_kwargs,
                "returned": True,
                "return_value": snap_ret,
                "exception_type": None,
                "exception_message": "",
                "stdout": captured_out,
                "stderr": captured_err,
                "duration_ms": duration_ms,
                "input_sha256": input_sha256,
                "output_sha256": output_sha256,
            }
            return ret_val

        _wrapped.__name__ = getattr(orig_fn, "__name__", fn_name)
        _wrapped.__doc__ = getattr(orig_fn, "__doc__", None)
        return _wrapped

    for fn_name in fn_meta:
        orig = getattr(mod, fn_name, None)
        if callable(orig):
            setattr(mod, fn_name, _make_wrapper(fn_name, orig))

    workload_errors: list[str] = []
    recorded_call_exceptions: list[dict[str, str]] = []

    if workload_calls:
        for idx, call_spec in enumerate(workload_calls):
            fn_name = str(call_spec.get("function", ""))
            fn_obj = getattr(mod, fn_name, None)
            if not callable(fn_obj):
                workload_errors.append(
                    f"workload_calls[{idx}]: unknown or non-callable function '{fn_name}'"
                )
                continue
            call_args = copy.deepcopy(list(call_spec.get("args", [])))
            call_kwargs = copy.deepcopy(dict(call_spec.get("kwargs", {})))
            try:
                fn_obj(*call_args, **call_kwargs)
            except Exception as exc:
                recorded_call_exceptions.append(
                    {"function": fn_name, "exception_type": type(exc).__name__}
                )

    if workload_fn is not None:
        try:
            workload_fn(mod)
        except Exception as exc:
            workload_errors.append(
                f"workload_fn raised unhandled {type(exc).__name__}: {exc}"
            )

    if workload_script and workload_script.strip():
        script_text = workload_script
        script_filename = "<workload_script>"
        if "\n" not in workload_script:
            candidate_script_path = Path(workload_script)
            if candidate_script_path.is_file():
                script_text = candidate_script_path.read_text(encoding="utf-8")
                script_filename = str(candidate_script_path)
        exec_ns: dict[str, Any] = {
            "__name__": "__rattle_anything_workload__",
            "module": mod,
            "mod": mod,
            target.stem: mod,
        }
        for fn_name in fn_meta:
            exec_ns[fn_name] = getattr(mod, fn_name, None)
        try:
            compiled = compile(script_text, script_filename, "exec")
            exec(compiled, exec_ns)
        except Exception as exc:
            workload_errors.append(
                f"workload_script raised unhandled {type(exc).__name__}: {exc}"
            )

    completed_traces = [t for t in traces if t]
    fn_summaries = _summarize_function_traces(fn_meta, completed_traces)
    reasons: list[str] = []
    if not completed_traces:
        reasons.append("zero behavior traces recorded")
    if workload_errors:
        reasons.extend(workload_errors)

    pre_ok = (
        len(fn_summaries) > 0
        and len(completed_traces) > 0
        and len(reasons) == 0
    )
    receipt_payload = {
        "module_name": target.stem,
        "module_path": str(target),
        "source_sha256": source_sha256,
        "functions_count": len(fn_summaries),
        "traces_count": len(completed_traces),
        "syntax_errors": 0,
        "topological_order": topo_order,
        "traces_sha256": _sha256_json(completed_traces),
        "verdict": "win" if pre_ok else "rejected",
    }
    receipt = build_anything_receipt(
        receipt_payload, receipt_type="recording", receipt_key=receipt_key
    )
    verify_key = _resolve_signing_key(receipt_key)
    receipt_ok, receipt_errs = verify_recording_receipt(
        receipt, receipt_key=verify_key
    )
    if not receipt_ok:
        reasons.extend(receipt_errs)

    final_win = (
        recording_is_valid(len(fn_summaries), len(completed_traces), 0, receipt_ok)
        and len(reasons) == 0
    )
    result: dict[str, Any] = {
        "tool": "rattle-anything",
        "verdict": "win" if final_win else "rejected",
        "reasons": reasons,
        "module_name": target.stem,
        "module_path": str(target),
        "source_sha256": source_sha256,
        "functions": fn_summaries,
        "call_graph_edges": call_edges,
        "topological_order": topo_order,
        "has_cycle": has_cycle,
        "traces": completed_traces,
        "traces_count": len(completed_traces),
        "recorded_exceptions_count": len(recorded_call_exceptions),
        "syntax_errors": 0,
        "receipt": receipt,
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def record_from_unittest(
    module_path: Path,
    test_module_path_or_dir: Path,
    *,
    pattern: str = "test*.py",
    import_name: str = "",
    require_tests_pass: bool = True,
    out_path: Path | None = None,
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Run unittest discovery against an instrumented module to record real behavior traces."""
    target = Path(module_path).resolve()
    test_target = Path(test_module_path_or_dir).resolve()
    if not test_target.exists():
        return _rejected_recording(
            target,
            [f"unittest target not found: {test_target}"],
            out_path=out_path,
            receipt_key=receipt_key,
        )

    unittest_summary: dict[str, Any] = {
        "tests_run": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "was_successful": False,
        "test_target": str(test_target),
    }

    def _run_suite(mod: Any) -> None:
        alias_names: list[str] = []
        primary_name = import_name.strip() or target.stem
        alias_names.append(primary_name)
        if not import_name.strip() and (target.parent / "__init__.py").is_file():
            pkg_alias = f"{target.parent.name}.{target.stem}"
            if pkg_alias not in alias_names:
                alias_names.append(pkg_alias)

        saved_modules: dict[str, Any] = {}
        pre_modules = set(sys.modules.keys())
        orig_sys_path = list(sys.path)
        search_dirs: list[str] = [str(target.parent)]
        if (target.parent / "__init__.py").is_file():
            search_dirs.append(str(target.parent.parent))
        test_dir = test_target if test_target.is_dir() else test_target.parent
        if str(test_dir) not in search_dirs:
            search_dirs.append(str(test_dir))

        try:
            for sdir in reversed(search_dirs):
                if sdir not in sys.path:
                    sys.path.insert(0, sdir)
            for name in alias_names:
                if name in sys.modules:
                    saved_modules[name] = sys.modules[name]
                sys.modules[name] = mod

            loader = unittest.TestLoader()
            if test_target.is_file():
                suite = loader.discover(
                    start_dir=str(test_target.parent),
                    pattern=test_target.name,
                )
            else:
                suite = loader.discover(
                    start_dir=str(test_target),
                    pattern=pattern,
                )

            runner_buf = io.StringIO()
            runner = unittest.TextTestRunner(stream=runner_buf, verbosity=0)
            result = runner.run(suite)
            unittest_summary.update(
                {
                    "tests_run": int(result.testsRun),
                    "failures": len(result.failures),
                    "errors": len(result.errors),
                    "skipped": len(result.skipped),
                    "was_successful": bool(result.wasSuccessful()),
                }
            )
            if require_tests_pass and not result.wasSuccessful():
                raise RuntimeError(
                    f"unittest discovery failed: {len(result.failures)} failure(s), {len(result.errors)} error(s)"
                )
        finally:
            sys.path[:] = orig_sys_path
            for mod_name in list(sys.modules.keys()):
                if mod_name not in pre_modules and mod_name not in alias_names:
                    mod_obj = sys.modules.get(mod_name)
                    mod_file = getattr(mod_obj, "__file__", None)
                    if isinstance(mod_file, str):
                        try:
                            resolved_mf = Path(mod_file).resolve()
                            if resolved_mf == test_target or test_dir in resolved_mf.parents:
                                sys.modules.pop(mod_name, None)
                        except OSError:
                            sys.modules.pop(mod_name, None)
            for name in alias_names:
                if name in saved_modules:
                    sys.modules[name] = saved_modules[name]
                else:
                    sys.modules.pop(name, None)
            importlib.invalidate_caches()

    recording = record_module(
        target,
        workload_fn=_run_suite,
        out_path=out_path,
        receipt_key=receipt_key,
    )
    recording["unittest_summary"] = unittest_summary
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(recording, indent=2, sort_keys=True), encoding="utf-8")
    return recording


def analyze_worth_it(recording: dict[str, Any]) -> dict[str, Any]:
    """Aggregate trace timings and call counts to rank functions by migration ROI / speedup ceiling."""
    if not isinstance(recording, dict):
        raise ValueError("recording must be a dictionary")
    traces = list(recording.get("traces") or [])
    functions = dict(recording.get("functions") or {})

    durations_by_fn: dict[str, list[float]] = {name: [] for name in functions}
    for trace in traces:
        fn_name = str(trace.get("function") or "")
        if not fn_name:
            continue
        dur = max(0.0, float(trace.get("duration_ms", 0.0)))
        durations_by_fn.setdefault(fn_name, []).append(dur)

    module_total_ms = sum(sum(vals) for vals in durations_by_fn.values())
    ranked: list[dict[str, Any]] = []

    for fn_name, durs in durations_by_fn.items():
        call_count = len(durs)
        total_ms = sum(durs)
        avg_ms = (total_ms / call_count) if call_count > 0 else 0.0
        if call_count > 0:
            sorted_durs = sorted(durs)
            p95_idx = min(call_count - 1, max(0, math.ceil(0.95 * call_count) - 1))
            p95_ms = sorted_durs[p95_idx]
            max_ms = sorted_durs[-1]
        else:
            p95_ms = 0.0
            max_ms = 0.0

        share = (total_ms / module_total_ms) if module_total_ms > 0.0 else 0.0
        share_pct = round(share * 100.0, 2)
        speedup_ceiling = round(1.0 / max(1.0 - share, 0.01), 2) if share > 0.0 else 1.0
        meta = functions.get(fn_name, {})
        depends_on = list(meta.get("depends_on") or [])
        is_leaf = len(depends_on) == 0
        roi_score = round(total_ms * (1.0 + 0.1 * math.log1p(call_count)), 4)

        if share_pct >= 25.0:
            recommendation = "high"
        elif share_pct >= 5.0:
            recommendation = "medium"
        else:
            recommendation = "low"

        worth_it = call_count > 0 and (share_pct >= 10.0 or total_ms >= 1.0)
        ranked.append(
            {
                "name": fn_name,
                "call_count": call_count,
                "total_duration_ms": round(total_ms, 4),
                "avg_duration_ms": round(avg_ms, 4),
                "p95_duration_ms": round(p95_ms, 4),
                "max_duration_ms": round(max_ms, 4),
                "share_of_total_time_pct": share_pct,
                "amdahl_speedup_ceiling": speedup_ceiling,
                "roi_score": roi_score,
                "depends_on": depends_on,
                "is_leaf": is_leaf,
                "worth_it": worth_it,
                "recommendation": recommendation,
            }
        )

    ranked.sort(
        key=lambda item: (
            -item["roi_score"],
            -item["total_duration_ms"],
            -item["call_count"],
            item["name"],
        )
    )
    return {
        "tool": "rattle-anything",
        "module_name": str(recording.get("module_name") or ""),
        "total_calls": len(traces),
        "total_duration_ms": round(module_total_ms, 4),
        "ranked_functions": ranked,
        "hotspots": [item["name"] for item in ranked if item["worth_it"]],
        "top_candidate": ranked[0]["name"] if ranked else None,
    }


def load_recording(
    path: Path,
    *,
    verify: bool = True,
    receipt_key: str = "",
) -> dict[str, Any]:
    """Load a recorded JSON behavior artifact and optionally verify its receipt."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"recording file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("recording JSON root must be an object")
    if verify:
        ok, errs = verify_recording_receipt(data, receipt_key=receipt_key)
        if not ok:
            raise ValueError(f"recording receipt verification failed: {'; '.join(errs)}")
    return data


# ---------------------------------------------------------------------------
# Contract Extraction (Markdown + Starter Rattle .rt Skeleton)
# ---------------------------------------------------------------------------


def _format_bounds_clause(bounds: dict[str, Any]) -> str:
    parts: list[str] = []
    if "min" in bounds and "max" in bounds:
        parts.append(f"range [{bounds['min']}..{bounds['max']}]")
    if "min_len" in bounds and "max_len" in bounds:
        parts.append(f"len [{bounds['min_len']}..{bounds['max_len']}]")
    return ", ".join(parts)


def _sanitize_rt_ident(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"fn_{cleaned}"
    return cleaned


def _build_rt_skeleton(
    target_name: str,
    recording: dict[str, Any],
) -> str:
    topo = list(recording.get("topological_order") or [])
    functions = recording.get("functions") or {}
    traces_count = int(recording.get("traces_count", len(recording.get("traces") or [])))

    lines: list[str] = [
        '#! [targets("x86_64-linux")]'.replace("#! ", "#!"),
        "",
        f"// Auto-extracted Rattle Anything migration skeleton for `{target_name}`.",
        f"// Derived from {traces_count} recorded behavior trace(s) across {len(topo)} piece(s).",
        f"// Leaf-first topological order: {' -> '.join(topo)}",
        "",
    ]

    for fn_name in topo:
        meta = functions.get(fn_name, {})
        call_count = int(meta.get("call_count", 0))
        ok_count = int(meta.get("ok_count", 0))
        err_count = int(meta.get("error_count", 0))
        rt_ident = _sanitize_rt_ident(fn_name)
        deps = meta.get("depends_on") or []
        dep_note = f" (depends on: {', '.join(deps)})" if deps else " (leaf piece)"
        lines.extend(
            [
                f"// Piece: {meta.get('signature', fn_name)}{dep_note}",
                f"// Observed traces: total={call_count}, ok={ok_count}, error={err_count}",
                "#[total]",
                f"pub fn verify_{rt_ident}_piece(",
                "    traces_total: u32,",
                "    traces_matched: u32,",
                "    mismatches: u32,",
                "    receipt_verified: bool,",
                ") -> bool",
                "    ensures exact_differential_match {",
                "        result ≡ true →",
                "            traces_total > 0 ∧",
                "            traces_matched ≡ traces_total ∧",
                "            mismatches ≡ 0 ∧",
                "            receipt_verified ≡ true",
                "    }",
                "    ensures deny_divergence {",
                "        traces_total ≡ 0 ∨ mismatches > 0 → result ≡ false",
                "    }",
                "{",
                "    traces_total > 0 && traces_matched == traces_total && mismatches == 0 && receipt_verified",
                "}",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def extract_anything_contract(
    recording: dict[str, Any],
    *,
    target_name: str = "",
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Extract a clean-room Rattle contract and starter .rt skeleton from recorded traces."""
    from .gates import check_rattle_contracts

    if not isinstance(recording, dict):
        raise ValueError("recording must be a dictionary")
    if recording.get("verdict") != "win":
        reasons = recording.get("reasons") or ["recording verdict is not 'win'"]
        raise ValueError(
            f"cannot extract contract from rejected recording: {'; '.join(map(str, reasons))}"
        )
    traces = recording.get("traces") or []
    if not traces:
        raise ValueError("cannot extract contract from recording with zero traces")

    verify_key = receipt_key if receipt_key is not None else ""
    rec_ok, rec_errs = verify_recording_receipt(recording, receipt_key=verify_key)
    if not rec_ok:
        raise ValueError(
            f"cannot extract contract from unverified recording: {'; '.join(rec_errs)}"
        )

    mod_name = target_name.strip() or str(recording.get("module_name") or "target-module")
    source_sha = str(recording.get("source_sha256") or "")
    topo = list(recording.get("topological_order") or [])
    functions = recording.get("functions") or {}

    requires_lines: list[str] = [
        f"- Target module `{mod_name}` (source SHA-256 `{source_sha[:16]}...`) recorded with {len(traces)} deterministic trace(s) across {len(topo)} function piece(s).",
        "- Replay executes in isolation using Python 3.11+ standard library only with zero external network calls or host state mutations.",
    ]
    ensures_lines: list[str] = [
        f"- Every candidate implementation reproduces 100% of the {len(traces)} recorded behavioral trace(s) with zero silent divergence (`traces_matched == traces_total` and `mismatches == 0`).",
        f"- Piece-by-piece migration proceeds in deterministic leaf-first topological order: `{' -> '.join(topo)}`.",
        "- A candidate piece increments `pieces_migrated` exclusively when differential replay achieves a verified `win` verdict and offline SHA-256 receipt verification passes.",
    ]
    failure_lines: list[str] = [
        "- Any candidate that diverges on even one recorded trace, returns a value when an exception was recorded, or raises a different exception class is rejected (`counted=False`, `verdict=\"rejected\"`).",
        "- Recordings with zero traces, syntax errors, or tampered SHA-256/HMAC receipts are rejected under default deny.",
    ]

    per_function_specs: list[dict[str, Any]] = []
    for fn_name in topo:
        meta = functions.get(fn_name, {})
        sig = str(meta.get("signature") or fn_name)
        arg_types = meta.get("observed_arg_types") or {}
        arg_bounds = meta.get("observed_arg_bounds") or {}
        ret_types = meta.get("observed_return_types") or []
        ret_bounds = meta.get("observed_return_bounds") or {}
        exceptions = meta.get("observed_exceptions") or []
        call_count = int(meta.get("call_count", 0))
        ok_count = int(meta.get("ok_count", 0))
        error_count = int(meta.get("error_count", 0))

        arg_desc_parts: list[str] = []
        for param, types in arg_types.items():
            b_str = _format_bounds_clause(arg_bounds.get(param, {}))
            t_str = "|".join(types)
            arg_desc_parts.append(
                f"`{param}: {t_str}` ({b_str})" if b_str else f"`{param}: {t_str}`"
            )
        if arg_desc_parts:
            requires_lines.append(
                f"- `{sig}` observed inputs: {', '.join(arg_desc_parts)}."
            )
        else:
            requires_lines.append(f"- `{sig}` accepts zero-argument or unrecorded invocations.")

        ret_desc = "|".join(ret_types) if ret_types else "none-observed"
        ret_bound_str = _format_bounds_clause(ret_bounds)
        ret_clause = f"`{ret_desc}` ({ret_bound_str})" if ret_bound_str else f"`{ret_desc}`"
        ensures_lines.append(
            f"- `{fn_name}` preserves deterministic outputs of type {ret_clause} across {ok_count} normal trace(s) and {call_count} total recorded trace(s)."
        )

        if exceptions:
            exc_list = ", ".join(f"`{e}`" for e in exceptions)
            failure_lines.append(
                f"- `{fn_name}`: invalid inputs observed in {error_count} error trace(s) raise exact exception class(es) {exc_list}; migrated candidate must raise the identical class."
            )

        per_function_specs.append(
            {
                "name": fn_name,
                "signature": sig,
                "call_count": call_count,
                "ok_count": ok_count,
                "error_count": error_count,
                "observed_arg_types": arg_types,
                "observed_arg_bounds": arg_bounds,
                "observed_return_types": ret_types,
                "observed_return_bounds": ret_bounds,
                "observed_exceptions": exceptions,
                "depends_on": list(meta.get("depends_on") or []),
            }
        )

    assumptions_lines = [
        "- Recorded traces capture the representative normal, boundary, and error paths required for behavioral equivalence.",
        f"- Floating-point outputs allow bounded tolerance ({DEFAULT_FLOAT_TOL}) while integers, strings, booleans, lists, and dictionaries require exact equality.",
        "- @assumed(review-by: 2027-01-20) Starter Rattle .rt skeleton is not yet compiled by the research-preview toolchain.",
    ]

    contract_markdown = (
        f"# Contract: {mod_name} behavioral migration\n\n"
        "## Requires\n"
        + "\n".join(requires_lines)
        + "\n\n## Ensures\n"
        + "\n".join(ensures_lines)
        + "\n\n## Failure modes\n"
        + "\n".join(failure_lines)
        + "\n\n## Assumptions\n"
        + "\n".join(assumptions_lines)
        + "\n"
    )
    rt_skeleton = _build_rt_skeleton(mod_name, recording)

    with tempfile.TemporaryDirectory(prefix="sf-anything-contract-") as tmp:
        tmp_root = Path(tmp)
        c_file = tmp_root / "contracts" / f"{_sanitize_rt_ident(mod_name)}.md"
        c_file.parent.mkdir(parents=True, exist_ok=True)
        c_file.write_text(contract_markdown, encoding="utf-8")
        rt_file = tmp_root / "src" / "lib.rt"
        rt_file.parent.mkdir(parents=True, exist_ok=True)
        rt_file.write_text(rt_skeleton, encoding="utf-8")
        guard_res = check_rattle_contracts(tmp_root)

    if not guard_res.passed:
        raise ValueError(
            f"extracted contract failed rattle_contract_guard: {guard_res.output_tail}"
        )

    contract_sha256 = _sha256_bytes(contract_markdown.encode("utf-8"))
    rt_skeleton_sha256 = _sha256_bytes(rt_skeleton.encode("utf-8"))
    source_recording_sha256 = str(recording["receipt"]["payload_sha256"])

    receipt_payload = {
        "target_name": mod_name,
        "source_recording_sha256": source_recording_sha256,
        "source_sha256": source_sha,
        "traces_analyzed": len(traces),
        "pieces_count": len(topo),
        "topological_order": topo,
        "contract_sha256": contract_sha256,
        "rt_skeleton_sha256": rt_skeleton_sha256,
        "contract_guard_passed": True,
        "verdict": "win",
    }
    receipt = build_anything_receipt(
        receipt_payload, receipt_type="contract", receipt_key=receipt_key
    )
    return {
        "tool": "rattle-anything",
        "verdict": "win",
        "target_name": mod_name,
        "source_recording_sha256": source_recording_sha256,
        "source_sha256": source_sha,
        "traces_analyzed": len(traces),
        "pieces_count": len(topo),
        "topological_order": topo,
        "contract_markdown": contract_markdown,
        "contract_sha256": contract_sha256,
        "rt_skeleton": rt_skeleton,
        "rt_skeleton_sha256": rt_skeleton_sha256,
        "contract_guard_passed": guard_res.passed,
        "contract_guard_output": guard_res.output_tail,
        "per_function_specs": per_function_specs,
        "receipt": receipt,
    }


# ---------------------------------------------------------------------------
# Piece-by-Piece Differential Verification & Migration Session
# ---------------------------------------------------------------------------


def _load_candidate_callable(
    piece_name: str,
    candidate_fn: Callable[..., Any] | None,
    candidate_code: str,
    candidate_file: Path | None,
) -> tuple[Callable[..., Any] | None, str]:
    if candidate_fn is not None:
        if callable(candidate_fn):
            return candidate_fn, ""
        return None, "provided candidate_fn is not callable"

    if candidate_code and candidate_code.strip():
        ns: dict[str, Any] = {"__name__": "__rattle_anything_candidate__"}
        try:
            compiled = compile(candidate_code, f"<candidate:{piece_name}>", "exec")
            exec(compiled, ns)
        except Exception as exc:
            return None, f"candidate_code failed to load: {type(exc).__name__}: {exc}"
        fn_obj = ns.get(piece_name)
        if not callable(fn_obj):
            return None, f"candidate_code does not define callable '{piece_name}'"
        return fn_obj, ""

    if candidate_file is not None:
        cpath = Path(candidate_file).resolve()
        if not cpath.is_file():
            return None, f"candidate_file not found: {cpath}"
        synth_name = f"_rattle_anything_cand_{piece_name}_{time.monotonic_ns()}"
        spec = importlib.util.spec_from_file_location(synth_name, str(cpath))
        if spec is None or spec.loader is None:
            return None, f"unable to create import spec for {cpath}"
        mod = importlib.util.module_from_spec(spec)
        sys.modules[synth_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:
            return None, f"candidate_file failed to load: {type(exc).__name__}: {exc}"
        finally:
            sys.modules.pop(synth_name, None)
        fn_obj = getattr(mod, piece_name, None)
        if not callable(fn_obj):
            return None, f"candidate_file '{cpath.name}' does not define callable '{piece_name}'"
        return fn_obj, ""

    return None, "no candidate_fn, candidate_code, or candidate_file provided"


def verify_piece_differential(
    recording: dict[str, Any],
    piece_name: str,
    candidate_fn: Callable[..., Any] | None = None,
    *,
    candidate_code: str = "",
    candidate_file: Path | None = None,
    float_tol: float = DEFAULT_FLOAT_TOL,
    verify_stdio: bool = False,
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Replay every recorded trace for ``piece_name`` against a candidate implementation."""
    t_start = time.perf_counter()
    reasons: list[str] = []
    mismatches: list[dict[str, Any]] = []

    verify_key = receipt_key if receipt_key is not None else ""
    rec_ok, rec_errs = verify_recording_receipt(recording, receipt_key=verify_key)
    source_rec_sha = (
        str(recording.get("receipt", {}).get("payload_sha256", ""))
        if isinstance(recording, dict)
        else ""
    )

    if not rec_ok:
        reasons.append(f"recording receipt invalid: {'; '.join(rec_errs)}")
        return _finalize_piece_result(
            piece_name=piece_name,
            source_rec_sha=source_rec_sha,
            traces_total=0,
            traces_matched=0,
            mismatches=[],
            reasons=reasons,
            t_start=t_start,
            receipt_key=receipt_key,
        )

    if recording.get("verdict") != "win":
        reasons.append("recording verdict is not 'win'")
        return _finalize_piece_result(
            piece_name=piece_name,
            source_rec_sha=source_rec_sha,
            traces_total=0,
            traces_matched=0,
            mismatches=[],
            reasons=reasons,
            t_start=t_start,
            receipt_key=receipt_key,
        )

    piece_traces = [
        t for t in (recording.get("traces") or []) if t.get("function") == piece_name
    ]
    traces_total = len(piece_traces)
    if traces_total == 0:
        reasons.append(f"no recorded traces found for piece '{piece_name}'")
        return _finalize_piece_result(
            piece_name=piece_name,
            source_rec_sha=source_rec_sha,
            traces_total=0,
            traces_matched=0,
            mismatches=[],
            reasons=reasons,
            t_start=t_start,
            receipt_key=receipt_key,
        )

    fn_obj, load_err = _load_candidate_callable(
        piece_name, candidate_fn, candidate_code, candidate_file
    )
    if fn_obj is None:
        reasons.append(load_err)
        return _finalize_piece_result(
            piece_name=piece_name,
            source_rec_sha=source_rec_sha,
            traces_total=traces_total,
            traces_matched=0,
            mismatches=[],
            reasons=reasons,
            t_start=t_start,
            receipt_key=receipt_key,
        )

    traces_matched = 0
    for trace in piece_traces:
        call_id = str(trace.get("call_id", ""))
        replay_args = copy.deepcopy(trace.get("args") or [])
        replay_kwargs = copy.deepcopy(trace.get("kwargs") or {})
        expected_returned = bool(trace.get("returned"))
        expected_stdout = str(trace.get("stdout", ""))
        expected_stderr = str(trace.get("stderr", ""))

        def _invoke_candidate() -> tuple[bool, Any, Exception | None, str, str]:
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                try:
                    val = fn_obj(*replay_args, **replay_kwargs)
                    return True, val, None, out_buf.getvalue(), err_buf.getvalue()
                except Exception as exc:
                    return False, None, exc, out_buf.getvalue(), err_buf.getvalue()

        if expected_returned:
            expected_val = trace.get("return_value")
            if verify_stdio:
                ok_ret, actual_raw, raised_exc, act_out, act_err = _invoke_candidate()
            else:
                act_out, act_err = "", ""
                try:
                    actual_raw = fn_obj(*replay_args, **replay_kwargs)
                    ok_ret, raised_exc = True, None
                except Exception as exc:
                    ok_ret, actual_raw, raised_exc = False, None, exc

            if not ok_ret and raised_exc is not None:
                mismatches.append(
                    {
                        "call_id": call_id,
                        "args": trace.get("args") or [],
                        "kwargs": trace.get("kwargs") or {},
                        "expected": {"returned": True, "return_value": expected_val},
                        "actual": {
                            "returned": False,
                            "exception_type": type(raised_exc).__name__,
                            "exception_message": str(raised_exc),
                        },
                        "reason": f"expected return value but raised {type(raised_exc).__name__}: {raised_exc}",
                    }
                )
                continue
            actual_safe = _to_json_safe(actual_raw)
            val_ok = _values_equal(expected_val, actual_safe, float_tol=float_tol)
            stdio_ok = (not verify_stdio) or (act_out == expected_stdout and act_err == expected_stderr)
            if val_ok and stdio_ok:
                traces_matched += 1
            elif not val_ok:
                mismatches.append(
                    {
                        "call_id": call_id,
                        "args": trace.get("args") or [],
                        "kwargs": trace.get("kwargs") or {},
                        "expected": {"returned": True, "return_value": expected_val},
                        "actual": {"returned": True, "return_value": actual_safe},
                        "reason": "return value mismatch",
                    }
                )
            else:
                mismatches.append(
                    {
                        "call_id": call_id,
                        "args": trace.get("args") or [],
                        "kwargs": trace.get("kwargs") or {},
                        "expected": {
                            "returned": True,
                            "return_value": expected_val,
                            "stdout": expected_stdout,
                            "stderr": expected_stderr,
                        },
                        "actual": {
                            "returned": True,
                            "return_value": actual_safe,
                            "stdout": act_out,
                            "stderr": act_err,
                        },
                        "reason": "stdout/stderr side-effect mismatch",
                    }
                )
        else:
            expected_exc = str(trace.get("exception_type") or "")
            if verify_stdio:
                ok_ret, actual_raw, raised_exc, act_out, act_err = _invoke_candidate()
            else:
                act_out, act_err = "", ""
                try:
                    actual_raw = fn_obj(*replay_args, **replay_kwargs)
                    ok_ret, raised_exc = True, None
                except Exception as exc:
                    ok_ret, actual_raw, raised_exc = False, None, exc

            if not ok_ret and raised_exc is not None:
                actual_exc = type(raised_exc).__name__
                exc_ok = actual_exc == expected_exc
                stdio_ok = (not verify_stdio) or (act_out == expected_stdout and act_err == expected_stderr)
                if exc_ok and stdio_ok:
                    traces_matched += 1
                elif not exc_ok:
                    mismatches.append(
                        {
                            "call_id": call_id,
                            "args": trace.get("args") or [],
                            "kwargs": trace.get("kwargs") or {},
                            "expected": {
                                "returned": False,
                                "exception_type": expected_exc,
                            },
                            "actual": {
                                "returned": False,
                                "exception_type": actual_exc,
                                "exception_message": str(raised_exc),
                            },
                            "reason": f"expected exception {expected_exc} but raised {actual_exc}",
                        }
                    )
                else:
                    mismatches.append(
                        {
                            "call_id": call_id,
                            "args": trace.get("args") or [],
                            "kwargs": trace.get("kwargs") or {},
                            "expected": {
                                "returned": False,
                                "exception_type": expected_exc,
                                "stdout": expected_stdout,
                                "stderr": expected_stderr,
                            },
                            "actual": {
                                "returned": False,
                                "exception_type": actual_exc,
                                "exception_message": str(raised_exc),
                                "stdout": act_out,
                                "stderr": act_err,
                            },
                            "reason": "stdout/stderr side-effect mismatch",
                        }
                    )
            else:
                mismatches.append(
                    {
                        "call_id": call_id,
                        "args": trace.get("args") or [],
                        "kwargs": trace.get("kwargs") or {},
                        "expected": {
                            "returned": False,
                            "exception_type": expected_exc,
                        },
                        "actual": {
                            "returned": True,
                            "return_value": _to_json_safe(actual_raw),
                        },
                        "reason": f"expected exception {expected_exc} but returned normally",
                    }
                )

    if mismatches:
        reasons.append(
            f"{len(mismatches)} of {traces_total} recorded trace(s) mismatched for '{piece_name}'"
        )

    return _finalize_piece_result(
        piece_name=piece_name,
        source_rec_sha=source_rec_sha,
        traces_total=traces_total,
        traces_matched=traces_matched,
        mismatches=mismatches,
        reasons=reasons,
        t_start=t_start,
        receipt_key=receipt_key,
    )


def _finalize_piece_result(
    *,
    piece_name: str,
    source_rec_sha: str,
    traces_total: int,
    traces_matched: int,
    mismatches: list[dict[str, Any]],
    reasons: list[str],
    t_start: float,
    receipt_key: str | None,
) -> dict[str, Any]:
    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
    mismatches_count = len(mismatches)
    pre_win = (
        traces_total > 0
        and traces_matched == traces_total
        and mismatches_count == 0
        and len(reasons) == 0
    )
    payload = {
        "piece_name": piece_name,
        "source_recording_sha256": source_rec_sha,
        "traces_total": traces_total,
        "traces_matched": traces_matched,
        "mismatches_count": mismatches_count,
        "verdict": "win" if pre_win else "rejected",
    }
    receipt = build_anything_receipt(
        payload, receipt_type="piece_differential", receipt_key=receipt_key
    )
    verify_key = _resolve_signing_key(receipt_key)
    receipt_ok, receipt_errs = verify_recording_receipt(receipt, receipt_key=verify_key)
    if not receipt_ok:
        reasons.extend(receipt_errs)

    is_win = (
        piece_differential_is_win(
            traces_total, traces_matched, mismatches_count, receipt_ok
        )
        and len(reasons) == 0
    )
    match_rate = round(traces_matched / traces_total, 6) if traces_total > 0 else 0.0
    return {
        "tool": "rattle-anything",
        "piece_name": piece_name,
        "status": "migrated" if is_win else "rejected",
        "verdict": "win" if is_win else "rejected",
        "counted": is_win,
        "traces_total": traces_total,
        "traces_matched": traces_matched,
        "mismatches_count": mismatches_count,
        "match_rate": match_rate,
        "mismatches": mismatches,
        "reasons": reasons,
        "duration_ms": duration_ms,
        "receipt_verified": receipt_ok,
        "receipt": receipt,
    }


class MigrationSession:
    """Tracks piece-by-piece migration in leaf-first topological order with strict differential gating."""

    def __init__(
        self,
        recording: dict[str, Any],
        *,
        state_path: Path | None = None,
        float_tol: float = DEFAULT_FLOAT_TOL,
        verify_stdio: bool = False,
        enforce_order: bool = True,
        receipt_key: str | None = None,
    ) -> None:
        if not isinstance(recording, dict) or recording.get("verdict") != "win":
            raise ValueError("MigrationSession requires a valid recording with verdict='win'")
        verify_key = receipt_key if receipt_key is not None else ""
        rec_ok, rec_errs = verify_recording_receipt(recording, receipt_key=verify_key)
        if not rec_ok:
            raise ValueError(
                f"MigrationSession recording receipt verification failed: {'; '.join(rec_errs)}"
            )
        topo = list(recording.get("topological_order") or [])
        if not topo:
            raise ValueError("MigrationSession requires a non-empty topological_order")

        self.recording = recording
        self.state_path = Path(state_path) if state_path is not None else None
        self.float_tol = float_tol
        self.verify_stdio = bool(verify_stdio)
        self.enforce_order = bool(enforce_order)
        self.receipt_key = receipt_key
        self.module_name = str(recording.get("module_name") or "target-module")
        self.source_recording_sha256 = str(recording["receipt"]["payload_sha256"])
        self.topological_order = topo
        functions = recording.get("functions") or {}

        self.pieces: dict[str, dict[str, Any]] = {}
        for piece in topo:
            meta = functions.get(piece, {})
            self.pieces[piece] = {
                "name": piece,
                "status": "legacy",
                "attempts": 0,
                "rejected_attempts": 0,
                "traces_matched": 0,
                "traces_total": int(meta.get("call_count", 0)),
                "receipt_sha256": "",
                "depends_on": list(meta.get("depends_on") or []),
                "last_verdict": "",
            }

        if self.state_path is not None and self.state_path.is_file():
            self._load_state()

    def _load_state(self) -> None:
        assert self.state_path is not None
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("corrupted migration session state file")
        if raw.get("source_recording_sha256") != self.source_recording_sha256:
            raise ValueError(
                "migration session state does not match recording receipt SHA-256"
            )
        saved_pieces = raw.get("pieces") or {}
        for piece in self.topological_order:
            if piece in saved_pieces and isinstance(saved_pieces[piece], dict):
                self.pieces[piece].update(saved_pieces[piece])

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.progress(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def attempt_piece(
        self,
        piece_name: str,
        candidate_fn: Callable[..., Any] | None = None,
        *,
        candidate_code: str = "",
        candidate_file: Path | None = None,
        enforce_order: bool | None = None,
        verify_stdio: bool | None = None,
    ) -> dict[str, Any]:
        """Differentially verify a candidate for ``piece_name`` and update session state."""
        if piece_name not in self.pieces:
            return _finalize_piece_result(
                piece_name=piece_name,
                source_rec_sha=self.source_recording_sha256,
                traces_total=0,
                traces_matched=0,
                mismatches=[],
                reasons=[f"unknown piece '{piece_name}' for module '{self.module_name}'"],
                t_start=time.perf_counter(),
                receipt_key=self.receipt_key,
            )

        entry = self.pieces[piece_name]
        should_enforce = self.enforce_order if enforce_order is None else bool(enforce_order)
        if should_enforce:
            missing_callees = [
                dep
                for dep in entry.get("depends_on") or []
                if dep in self.pieces and self.pieces[dep]["status"] != "migrated"
            ]
            if missing_callees:
                reason = (
                    f"leaf-first order violation: cannot migrate '{piece_name}' before "
                    f"unmigrated callee(s): {', '.join(missing_callees)}"
                )
                result = _finalize_piece_result(
                    piece_name=piece_name,
                    source_rec_sha=self.source_recording_sha256,
                    traces_total=int(entry.get("traces_total", 0)),
                    traces_matched=0,
                    mismatches=[],
                    reasons=[reason],
                    t_start=time.perf_counter(),
                    receipt_key=self.receipt_key,
                )
                result["missing_dependencies"] = missing_callees
                entry["attempts"] = int(entry["attempts"]) + 1
                entry["rejected_attempts"] = int(entry["rejected_attempts"]) + 1
                entry["last_verdict"] = "rejected"
                self._save_state()
                return result

        check_stdio = self.verify_stdio if verify_stdio is None else bool(verify_stdio)
        result = verify_piece_differential(
            self.recording,
            piece_name,
            candidate_fn,
            candidate_code=candidate_code,
            candidate_file=candidate_file,
            float_tol=self.float_tol,
            verify_stdio=check_stdio,
            receipt_key=self.receipt_key,
        )
        entry["attempts"] = int(entry["attempts"]) + 1
        entry["last_verdict"] = result["verdict"]
        entry["traces_total"] = int(result["traces_total"])

        if result["verdict"] == "win" and result["counted"] is True:
            entry["status"] = "migrated"
            entry["traces_matched"] = int(result["traces_matched"])
            entry["receipt_sha256"] = str(result["receipt"]["payload_sha256"])
        else:
            entry["rejected_attempts"] = int(entry["rejected_attempts"]) + 1

        self._save_state()
        return result

    def progress(self) -> dict[str, Any]:
        """Return current migration progress and a signed offline-verifiable session receipt."""
        pieces_total = len(self.topological_order)
        pieces_migrated = sum(
            1 for p in self.topological_order if self.pieces[p]["status"] == "migrated"
        )
        pieces_remaining = pieces_total - pieces_migrated
        completion_pct = (
            round((pieces_migrated / pieces_total) * 100.0, 2)
            if pieces_total > 0
            else 0.0
        )
        next_piece = next(
            (p for p in self.topological_order if self.pieces[p]["status"] != "migrated"),
            None,
        )
        total_traces_verified = sum(
            int(self.pieces[p]["traces_matched"])
            for p in self.topological_order
            if self.pieces[p]["status"] == "migrated"
        )
        pre_complete = (
            pieces_total > 0
            and pieces_migrated == pieces_total
            and total_traces_verified > 0
        )
        payload = {
            "module_name": self.module_name,
            "source_recording_sha256": self.source_recording_sha256,
            "pieces_total": pieces_total,
            "pieces_migrated": pieces_migrated,
            "pieces_remaining": pieces_remaining,
            "completion_pct": completion_pct,
            "total_traces_verified": total_traces_verified,
            "topological_order": list(self.topological_order),
            "piece_receipts": {
                p: self.pieces[p]["receipt_sha256"] for p in self.topological_order
            },
            "verdict": "win" if pre_complete else "in_progress",
        }
        receipt = build_anything_receipt(
            payload, receipt_type="migration_session", receipt_key=self.receipt_key
        )
        verify_key = _resolve_signing_key(self.receipt_key)
        receipt_ok, _ = verify_recording_receipt(receipt, receipt_key=verify_key)
        all_migrated = migration_is_complete(
            pieces_total, pieces_migrated, total_traces_verified, receipt_ok
        )
        return {
            "tool": "rattle-anything",
            "module_name": self.module_name,
            "source_recording_sha256": self.source_recording_sha256,
            "pieces_total": pieces_total,
            "pieces_migrated": pieces_migrated,
            "pieces_remaining": pieces_remaining,
            "completion_pct": completion_pct,
            "next_piece": next_piece,
            "all_migrated": all_migrated,
            "total_traces_verified": total_traces_verified,
            "topological_order": list(self.topological_order),
            "pieces": copy.deepcopy(self.pieces),
            "verdict": "win" if all_migrated else "in_progress",
            "receipt_verified": receipt_ok,
            "receipt": receipt,
        }


# ---------------------------------------------------------------------------
# Bundled Legacy Module, Modern Candidates, Demo & Scaffold
# ---------------------------------------------------------------------------


BUNDLED_LEGACY_INVOICE_SOURCE = '''"""Messy legacy billing and invoice processor for Rattle Anything demo."""

_LEGACY_SCRATCH = []


def parse_line_item(raw: str) -> dict:
    """Parse 'SKU:qty:unit_cents' into a line-item dictionary."""
    if not isinstance(raw, str):
        raise ValueError("line item must be a string")
    parts = raw.strip().split(":")
    if len(parts) != 3:
        raise ValueError("malformed line item")
    sku = parts[0].strip().upper()
    if not sku:
        raise ValueError("empty sku")
    try:
        qty = int(parts[1].strip())
        unit_cents = int(parts[2].strip())
    except ValueError as exc:
        raise ValueError("non-integer quantity or price") from exc
    if qty <= 0:
        raise ValueError("quantity must be positive")
    if unit_cents < 0:
        raise ValueError("unit price must be non-negative")
    return {
        "sku": sku,
        "qty": qty,
        "unit_cents": unit_cents,
        "line_total_cents": qty * unit_cents,
    }


def compute_discount_cents(subtotal_cents: int, tier: str) -> int:
    """Compute integer discount in cents for a customer tier."""
    if isinstance(subtotal_cents, bool) or not isinstance(subtotal_cents, int):
        raise ValueError("subtotal must be an integer")
    if subtotal_cents < 0:
        raise ValueError("negative subtotal")
    if not isinstance(tier, str):
        raise ValueError("tier must be a string")
    norm = tier.strip().lower()
    if norm == "standard":
        return 0
    if norm == "silver":
        return (subtotal_cents * 5) // 100
    if norm == "gold":
        return (subtotal_cents * 12) // 100
    if norm == "enterprise":
        rate = 20 if subtotal_cents >= 10000 else 15
        return (subtotal_cents * rate) // 100
    raise ValueError(f"unknown tier: {tier}")


def compute_tax_cents(taxable_cents: int, region: str) -> int:
    """Compute regional tax in cents using integer half-up rounding."""
    if isinstance(taxable_cents, bool) or not isinstance(taxable_cents, int):
        raise ValueError("taxable amount must be an integer")
    if taxable_cents < 0:
        raise ValueError("negative taxable amount")
    if not isinstance(region, str):
        raise ValueError("region must be a string")
    norm = region.strip().upper()
    rates_bps = {
        "US-CA": 825,
        "US-NY": 888,
        "US-OR": 0,
        "EU-DE": 1900,
        "UK-LDN": 2000,
    }
    if norm not in rates_bps:
        raise ValueError(f"unknown region: {region}")
    return (taxable_cents * rates_bps[norm] + 5000) // 10000


def summarize_invoice(
    raw_items: list[str],
    tier: str = "standard",
    region: str = "US-CA",
) -> dict:
    """Legacy O(n^2) invoice aggregator with global scratch list."""
    global _LEGACY_SCRATCH
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise ValueError("invoice requires at least one line item")
    _LEGACY_SCRATCH = []
    for raw in raw_items:
        parsed = parse_line_item(raw)
        found = False
        for existing in _LEGACY_SCRATCH:
            if existing["sku"] == parsed["sku"]:
                existing["qty"] = existing["qty"] + parsed["qty"]
                existing["line_total_cents"] = (
                    existing["line_total_cents"] + parsed["line_total_cents"]
                )
                existing["unit_cents"] = parsed["unit_cents"]
                found = True
                break
        if not found:
            _LEGACY_SCRATCH.append(dict(parsed))

    # Bubble sort SKUs in-place
    n = len(_LEGACY_SCRATCH)
    for i in range(n):
        for j in range(0, n - i - 1):
            if _LEGACY_SCRATCH[j]["sku"] > _LEGACY_SCRATCH[j + 1]["sku"]:
                _LEGACY_SCRATCH[j], _LEGACY_SCRATCH[j + 1] = (
                    _LEGACY_SCRATCH[j + 1],
                    _LEGACY_SCRATCH[j],
                )

    subtotal_cents = 0
    total_qty = 0
    items_out = []
    for row in _LEGACY_SCRATCH:
        subtotal_cents += row["line_total_cents"]
        total_qty += row["qty"]
        items_out.append(dict(row))

    discount_cents = compute_discount_cents(subtotal_cents, tier)
    taxable_cents = subtotal_cents - discount_cents
    tax_cents = compute_tax_cents(taxable_cents, region)
    total_cents = taxable_cents + tax_cents
    return {
        "items": items_out,
        "item_count": len(items_out),
        "total_qty": total_qty,
        "subtotal_cents": subtotal_cents,
        "discount_cents": discount_cents,
        "taxable_cents": taxable_cents,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
        "tier": tier.strip().lower(),
        "region": region.strip().upper(),
    }
'''

BUNDLED_LEGACY_MODULE_SOURCE = BUNDLED_LEGACY_INVOICE_SOURCE

_DEMO_WORKLOAD_CALLS: list[dict[str, Any]] = [
    # Direct parse_line_item valid & edge cases
    {"function": "parse_line_item", "args": ["widget:2:1500"]},
    {"function": "parse_line_item", "args": ["  bolt : 10 : 0 "]},
    {"function": "parse_line_item", "args": ["gadget:1:9999"]},
    # Direct parse_line_item error cases
    {"function": "parse_line_item", "args": ["broken_format"]},
    {"function": "parse_line_item", "args": [":2:500"]},
    {"function": "parse_line_item", "args": ["sku:0:500"]},
    {"function": "parse_line_item", "args": ["sku:2:-10"]},
    {"function": "parse_line_item", "args": ["sku:abc:500"]},
    # Direct compute_discount_cents valid & error cases
    {"function": "compute_discount_cents", "args": [0, "standard"]},
    {"function": "compute_discount_cents", "args": [4500, "silver"]},
    {"function": "compute_discount_cents", "args": [8000, "gold"]},
    {"function": "compute_discount_cents", "args": [9999, "enterprise"]},
    {"function": "compute_discount_cents", "args": [10000, "enterprise"]},
    {"function": "compute_discount_cents", "args": [-50, "gold"]},
    {"function": "compute_discount_cents", "args": [1000, "platinum"]},
    # Direct compute_tax_cents valid & error cases
    {"function": "compute_tax_cents", "args": [1000, "US-CA"]},
    {"function": "compute_tax_cents", "args": [12345, "US-NY"]},
    {"function": "compute_tax_cents", "args": [5000, "US-OR"]},
    {"function": "compute_tax_cents", "args": [3333, "EU-DE"]},
    {"function": "compute_tax_cents", "args": [7777, "UK-LDN"]},
    {"function": "compute_tax_cents", "args": [-1, "US-CA"]},
    {"function": "compute_tax_cents", "args": [1000, "JP-TYO"]},
    # End-to-end summarize_invoice calls (also trigger leaf calls)
    {
        "function": "summarize_invoice",
        "args": [["widget:2:1500", "cable:3:400", "widget:1:1500"]],
        "kwargs": {"tier": "gold", "region": "US-CA"},
    },
    {
        "function": "summarize_invoice",
        "args": [["server:1:12000", "rack:2:2500"]],
        "kwargs": {"tier": "enterprise", "region": "EU-DE"},
    },
    {
        "function": "summarize_invoice",
        "args": [["sticker:5:100"]],
        "kwargs": {"tier": "standard", "region": "US-OR"},
    },
    {
        "function": "summarize_invoice",
        "args": [["kit:4:2250", "kit:1:2250"]],
        "kwargs": {"tier": "silver", "region": "UK-LDN"},
    },
    # End-to-end error paths
    {
        "function": "summarize_invoice",
        "args": [[]],
        "kwargs": {"tier": "standard", "region": "US-CA"},
    },
    {
        "function": "summarize_invoice",
        "args": [["widget:2:1500"]],
        "kwargs": {"tier": "vip", "region": "US-CA"},
    },
]


def _modern_parse_line_item(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("line item must be a string")
    segments = [seg.strip() for seg in raw.strip().split(":")]
    if len(segments) != 3:
        raise ValueError("malformed line item")
    sku_raw, qty_raw, unit_raw = segments
    sku = sku_raw.upper()
    if not sku:
        raise ValueError("empty sku")
    try:
        qty = int(qty_raw)
        unit_cents = int(unit_raw)
    except ValueError as exc:
        raise ValueError("non-integer quantity or price") from exc
    if qty <= 0:
        raise ValueError("quantity must be positive")
    if unit_cents < 0:
        raise ValueError("unit price must be non-negative")
    return {
        "sku": sku,
        "qty": qty,
        "unit_cents": unit_cents,
        "line_total_cents": qty * unit_cents,
    }


def _modern_compute_discount_cents(subtotal_cents: int, tier: str) -> int:
    if isinstance(subtotal_cents, bool) or not isinstance(subtotal_cents, int):
        raise ValueError("subtotal must be an integer")
    if subtotal_cents < 0:
        raise ValueError("negative subtotal")
    if not isinstance(tier, str):
        raise ValueError("tier must be a string")
    tier_rates = {
        "standard": 0,
        "silver": 5,
        "gold": 12,
        "enterprise": 20 if subtotal_cents >= 10000 else 15,
    }
    norm = tier.strip().lower()
    if norm not in tier_rates:
        raise ValueError(f"unknown tier: {tier}")
    return (subtotal_cents * tier_rates[norm]) // 100


def _buggy_compute_discount_cents(subtotal_cents: int, tier: str) -> int:
    """Deliberately buggy off-by-one candidate used to prove the negative brake."""
    if isinstance(subtotal_cents, bool) or not isinstance(subtotal_cents, int):
        raise ValueError("subtotal must be an integer")
    if subtotal_cents < 0:
        raise ValueError("negative subtotal")
    if not isinstance(tier, str):
        raise ValueError("tier must be a string")
    tier_rates = {
        "standard": 0,
        "silver": 5,
        "gold": 12,
        "enterprise": 20 if subtotal_cents > 10000 else 15,
    }
    norm = tier.strip().lower()
    if norm not in tier_rates:
        raise ValueError(f"unknown tier: {tier}")
    return (subtotal_cents * tier_rates[norm]) // 100 + (1 if norm == "gold" else 0)


def _modern_compute_tax_cents(taxable_cents: int, region: str) -> int:
    if isinstance(taxable_cents, bool) or not isinstance(taxable_cents, int):
        raise ValueError("taxable amount must be an integer")
    if taxable_cents < 0:
        raise ValueError("negative taxable amount")
    if not isinstance(region, str):
        raise ValueError("region must be a string")
    rates_bps = {
        "US-CA": 825,
        "US-NY": 888,
        "US-OR": 0,
        "EU-DE": 1900,
        "UK-LDN": 2000,
    }
    norm = region.strip().upper()
    if norm not in rates_bps:
        raise ValueError(f"unknown region: {region}")
    return (taxable_cents * rates_bps[norm] + 5000) // 10000


def _modern_summarize_invoice(
    raw_items: list[str],
    tier: str = "standard",
    region: str = "US-CA",
) -> dict[str, Any]:
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("invoice requires at least one line item")
    by_sku: dict[str, dict[str, Any]] = {}
    for raw in raw_items:
        parsed = _modern_parse_line_item(raw)
        sku = parsed["sku"]
        if sku in by_sku:
            by_sku[sku]["qty"] += parsed["qty"]
            by_sku[sku]["line_total_cents"] += parsed["line_total_cents"]
            by_sku[sku]["unit_cents"] = parsed["unit_cents"]
        else:
            by_sku[sku] = parsed

    items_out = [by_sku[sku] for sku in sorted(by_sku)]
    subtotal_cents = sum(row["line_total_cents"] for row in items_out)
    total_qty = sum(row["qty"] for row in items_out)
    discount_cents = _modern_compute_discount_cents(subtotal_cents, tier)
    taxable_cents = subtotal_cents - discount_cents
    tax_cents = _modern_compute_tax_cents(taxable_cents, region)
    total_cents = taxable_cents + tax_cents
    return {
        "items": items_out,
        "item_count": len(items_out),
        "total_qty": total_qty,
        "subtotal_cents": subtotal_cents,
        "discount_cents": discount_cents,
        "taxable_cents": taxable_cents,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
        "tier": tier.strip().lower(),
        "region": region.strip().upper(),
    }


def demo_anything() -> dict[str, Any]:
    """Run an end-to-end Rattle Anything behavior recording, contract, and migration proof demo."""
    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sf-anything-demo-") as tmp:
        tmp_root = Path(tmp)
        legacy_path = tmp_root / "legacy_invoice.py"
        recording_path = tmp_root / "recording.json"
        state_path = tmp_root / "migration_state.json"
        legacy_path.write_text(BUNDLED_LEGACY_INVOICE_SOURCE, encoding="utf-8")

        # 1. Record legacy behavior across all 4 functions (>= 24 traces)
        recording = record_module(
            legacy_path,
            workload_calls=_DEMO_WORKLOAD_CALLS,
            out_path=recording_path,
        )
        loaded_recording = load_recording(recording_path, verify=True)

        # 2. Extract Rattle contract + topological order and verify rattle_contract_guard
        contract = extract_anything_contract(
            loaded_recording, target_name="legacy-invoice"
        )
        contract_guard_passed = bool(contract.get("contract_guard_passed"))

        # 3. Negative brake proof: buggy off-by-one candidate MUST be rejected
        session = MigrationSession(loaded_recording, state_path=state_path)
        buggy_result = session.attempt_piece(
            "compute_discount_cents", _buggy_compute_discount_cents
        )
        progress_after_buggy = session.progress()
        buggy_candidate_rejected = (
            buggy_result["counted"] is False
            and buggy_result["verdict"] == "rejected"
            and progress_after_buggy["pieces_migrated"] == 0
            and buggy_result["mismatches_count"] > 0
        )

        # 4. Piece-by-piece migration in leaf-first topological order
        modern_candidates: dict[str, Callable[..., Any]] = {
            "parse_line_item": _modern_parse_line_item,
            "compute_discount_cents": _modern_compute_discount_cents,
            "compute_tax_cents": _modern_compute_tax_cents,
            "summarize_invoice": _modern_summarize_invoice,
        }
        per_piece_results: list[dict[str, Any]] = []
        progression_strictly_monotonic = True
        expected_migrated = 0
        for piece_name in loaded_recording["topological_order"]:
            res = session.attempt_piece(piece_name, modern_candidates[piece_name])
            expected_migrated += 1
            prog = session.progress()
            if prog["pieces_migrated"] != expected_migrated:
                progression_strictly_monotonic = False
            per_piece_results.append(
                {
                    "piece": piece_name,
                    "verdict": res["verdict"],
                    "counted": res["counted"],
                    "traces_matched": res["traces_matched"],
                    "traces_total": res["traces_total"],
                    "match_rate": res["match_rate"],
                    "pieces_migrated_after": prog["pieces_migrated"],
                    "receipt_sha256": res["receipt"]["payload_sha256"],
                }
            )

        final_progress = session.progress()

        # 5. Verify end-to-end receipts AND tamper detection
        rec_ok, _ = verify_recording_receipt(loaded_recording)
        sess_ok, _ = verify_recording_receipt(final_progress)
        receipt_verified = rec_ok and sess_ok

        tampered = copy.deepcopy(loaded_recording)
        tampered["traces"][0]["return_value"]["qty"] = 999999
        tamper_ok, _ = verify_recording_receipt(tampered)
        tamper_detected = not tamper_ok

    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    traces_recorded = int(loaded_recording["traces_count"])
    traces_matched = int(final_progress["total_traces_verified"])
    match_rate = (
        round(traces_matched / traces_recorded, 6) if traces_recorded > 0 else 0.0
    )

    all_ok = (
        loaded_recording["verdict"] == "win"
        and traces_recorded >= 24
        and traces_matched == traces_recorded
        and contract_guard_passed
        and buggy_candidate_rejected
        and progression_strictly_monotonic
        and final_progress["all_migrated"] is True
        and final_progress["pieces_migrated"] == final_progress["pieces_total"] == 4
        and receipt_verified
        and tamper_detected
    )

    return {
        "tool": "rattle-anything",
        "demo": "legacy-invoice-migration",
        "verdict": "win" if all_ok else "rejected",
        "pieces_total": final_progress["pieces_total"],
        "pieces_migrated": final_progress["pieces_migrated"],
        "traces_recorded": traces_recorded,
        "traces_matched": traces_matched,
        "match_rate": match_rate,
        "buggy_candidate_rejected": buggy_candidate_rejected,
        "buggy_mismatches_count": buggy_result["mismatches_count"],
        "contract_guard_passed": contract_guard_passed,
        "receipt_verified": receipt_verified,
        "tamper_detected": tamper_detected,
        "topological_order": list(loaded_recording["topological_order"]),
        "per_piece_results": per_piece_results,
        "duration_ms": duration_ms,
        "contract_sha256": contract["contract_sha256"],
        "recording_receipt_sha256": loaded_recording["receipt"]["payload_sha256"],
        "session_receipt_sha256": final_progress["receipt"]["payload_sha256"],
    }


def rattle_anything_contract_text() -> str:
    return """# Contract: rattle-anything behavior-recorded differential migration

## Requires
- effects: fs (read-only on target Python module during recording; optional output JSON for recordings and migration session state; scaffold writes only contracts/rattle-anything.md and rattle-anything/)
- Target is a local Python module with at least one top-level function and a deterministic workload (workload_calls, workload_fn, or workload_script).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.
- Analyze and migrate only codebases you have legal rights to inspect and rewrite.

## Ensures
- Behavior recording inspects top-level functions via Python AST, computes intra-module call graph edges and leaf-first topological migration order, and snapshots JSON-safe input arguments prior to invocation so in-place mutations cannot corrupt recorded inputs.
- Both normal return values and raised exception classes are recorded deterministically with input/output SHA-256 digests and re-raised transparently to callers.
- Default deny rejects missing modules, syntax errors, zero-function modules, and zero-trace workloads with verdict="rejected" and diagnostic reasons.
- Contract extraction generates a clean-room Rattle behavioral contract (Requires, Ensures, Failure modes, Assumptions) and a starter `.rt` skeleton verified against rattle_contract_guard.
- Differential piece verification replays every recorded trace for a target piece against a candidate implementation; `counted=True` and `verdict="win"` occur exclusively when `traces_total > 0`, `traces_matched == traces_total`, `mismatches == 0`, and offline receipt verification passes.
- MigrationSession increments `pieces_migrated` exclusively on 100% differential match; rejected candidates never increment migration progress.
- Every recording, contract, differential verification, and migration session emits an offline-verifiable canonical SHA-256 (and optional HMAC-SHA256) receipt checked in constant time via `hmac.compare_digest`.
- The verdict core is specified in Rattle (`rattle-anything/src/lib.rt`) and mirrored by the Python harness.

## Failure modes
- Missing module path, syntax error, module import failure, zero top-level functions, or zero recorded traces: returns `verdict="rejected"` with explicit diagnostic reasons and a verifiable receipt.
- Attempting contract extraction or session initialization from a rejected or unverified recording: raises `ValueError`.
- Even a single return-value mismatch, unexpected exception, missing exception, or wrong exception class during differential replay: returns `counted=False` and `verdict="rejected"` with exact per-trace mismatch details (`call_id`, `args`, `kwargs`, `expected`, `actual`).
- Tampered trace payload, modified receipt digest, or invalid HMAC signature: `verify_recording_receipt` returns `(False, errors)` and blocks downstream contract extraction or verification.

## Assumptions
- Recorded workloads exercise the representative normal, boundary, and error paths of each migrated piece.
- Floating-point outputs allow bounded tolerance (`1e-9`) while integers, strings, booleans, lists, and dictionaries require exact semantic equality.
- @assumed(review-by: 2027-01-20) Rattle `.rt` verdict core is not yet compiled by the research-preview toolchain.
"""


def rattle_anything_rt_source() -> str:
    return """#![targets("x86_64-linux")]

// Rattle Anything verdict core, written in Rattle (.rt).
// Behavior-recorded, contract-extracted, piece-by-piece differentially-verified
// migration: a piece counts as migrated only when every recorded trace matches
// with zero mismatches and offline receipt verification passes.

#[total]
pub fn recording_is_valid(
    functions_count: u32,
    traces_count: u32,
    syntax_errors: u32,
    receipt_verified: bool,
) -> bool
    ensures valid_recording {
        result ≡ true →
            functions_count > 0 ∧
            traces_count > 0 ∧
            syntax_errors ≡ 0 ∧
            receipt_verified ≡ true
    }
    ensures default_deny_empty {
        functions_count ≡ 0 ∨ traces_count ≡ 0 → result ≡ false
    }
    ensures deny_syntax_errors {
        syntax_errors > 0 → result ≡ false
    }
    ensures receipt_required {
        receipt_verified ≡ false → result ≡ false
    }
{
    functions_count > 0 && traces_count > 0 && syntax_errors == 0 && receipt_verified
}

#[total]
pub fn piece_differential_is_win(
    traces_total: u32,
    traces_matched: u32,
    mismatches: u32,
    receipt_verified: bool,
) -> bool
    ensures win {
        result ≡ true →
            traces_total > 0 ∧
            traces_matched ≡ traces_total ∧
            mismatches ≡ 0 ∧
            receipt_verified ≡ true
    }
    ensures default_deny_zero_traces {
        traces_total ≡ 0 → result ≡ false
    }
    ensures zero_tolerance_mismatch {
        mismatches > 0 ∨ traces_matched ≠ traces_total → result ≡ false
    }
    ensures receipt_required {
        receipt_verified ≡ false → result ≡ false
    }
{
    traces_total > 0 && traces_matched == traces_total && mismatches == 0 && receipt_verified
}

#[total]
pub fn migration_is_complete(
    pieces_total: u32,
    pieces_migrated: u32,
    total_traces_verified: u32,
    receipt_verified: bool,
) -> bool
    ensures complete {
        result ≡ true →
            pieces_total > 0 ∧
            pieces_migrated ≡ pieces_total ∧
            total_traces_verified > 0 ∧
            receipt_verified ≡ true
    }
    ensures default_deny_incomplete {
        pieces_total ≡ 0 ∨ pieces_migrated < pieces_total → result ≡ false
    }
    ensures traces_required {
        total_traces_verified ≡ 0 → result ≡ false
    }
{
    pieces_total > 0 && pieces_migrated == pieces_total && total_traces_verified > 0 && receipt_verified
}
"""


def rattle_anything_readme() -> str:
    return """# rattle-anything

Behavior-recorded, contract-extracted, piece-by-piece differentially-verified legacy migration lane (`sf anything record|contract|verify|demo|scaffold`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Records real execution traces (pre-call deep-copied inputs, outputs, exact exception classes, AST call graph, and leaf-first topological order) with offline-verifiable SHA-256/HMAC receipts.
- Extracts clean-room Rattle contracts + starter `.rt` skeletons validated by `rattle_contract_guard`.
- Enforces mandatory 100% differential match per migrated piece: even a single trace mismatch rejects the candidate (`counted=False`) and never increments migration progress.
"""


def scaffold_anything(repo: Path) -> list[Path]:
    """Scaffold contracts/rattle-anything.md and rattle-anything/ into a repository."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-anything.md": rattle_anything_contract_text(),
        root / "rattle-anything" / "src" / "lib.rt": rattle_anything_rt_source(),
        root / "rattle-anything" / "README.md": rattle_anything_readme(),
    }
    written: list[Path] = []
    for path, content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            written.append(path)
    return written


# ---------------------------------------------------------------------------
# Fine features (audit A12/A13/A15): clock/RNG pinning, shadow proxy,
# black-box CLI recorder. Clean-room stdlib; no upstream code copied.
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def pinned_clock_and_rng(
    *,
    seed: int = 0,
    epoch: float = 1_700_000_000.0,
    tick_s: float = 0.001,
):
    """Pin ``time.time``/``time.time_ns`` and the ``random`` module (A12).

    Inside the block, ``time.time()`` returns ``epoch`` plus a deterministic
    ``tick_s`` increment per call and ``random`` is seeded with ``seed``;
    both are restored exactly on exit (including the prior RNG state), so
    differential replays of clock/RNG-sensitive pieces are reproducible.
    Scope note: code holding its own ``from time import time`` reference or
    calling ``datetime.now`` directly is not pinned.
    """
    if not math.isfinite(epoch):
        raise ValueError("epoch must be finite")
    if tick_s < 0:
        raise ValueError("tick_s must be >= 0")
    real_time, real_time_ns = time.time, time.time_ns
    rng_state = random.getstate()
    calls = {"n": 0}

    def _pinned_time() -> float:
        value = epoch + calls["n"] * tick_s
        calls["n"] += 1
        return value

    def _pinned_time_ns() -> int:
        return int(_pinned_time() * 1_000_000_000)

    time.time = _pinned_time  # type: ignore[misc]
    time.time_ns = _pinned_time_ns  # type: ignore[misc]
    random.seed(seed)
    try:
        yield {"seed": seed, "epoch": epoch, "tick_s": tick_s}
    finally:
        time.time = real_time  # type: ignore[misc]
        time.time_ns = real_time_ns  # type: ignore[misc]
        random.setstate(rng_state)


class ShadowProxy:
    """Strangler-fig shadow wrapper (A13).

    The legacy callable stays authoritative: its return value (or exception)
    is what the caller sees. The candidate runs on deep-copied arguments,
    its outcome is compared, and mismatches are recorded for a cutover
    decision. Candidate exceptions never leak to the caller.
    """

    def __init__(
        self,
        legacy: Callable[..., Any],
        candidate: Callable[..., Any],
        *,
        name: str = "shadow",
        float_tol: float = DEFAULT_FLOAT_TOL,
    ) -> None:
        if not callable(legacy) or not callable(candidate):
            raise TypeError("legacy and candidate must be callable")
        self.legacy, self.candidate = legacy, candidate
        self.name = str(name) or "shadow"
        self.float_tol = float_tol
        self.comparisons: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        cand_args, cand_kwargs = copy.deepcopy(args), copy.deepcopy(kwargs)
        cand_result: Any = None
        cand_exc: BaseException | None = None
        try:
            cand_result = self.candidate(*cand_args, **cand_kwargs)
        except BaseException as exc:  # recorded, never raised to caller
            cand_exc = exc
        try:
            legacy_result = self.legacy(*args, **kwargs)
        except BaseException as legacy_exc:
            match = cand_exc is not None and type(cand_exc) is type(legacy_exc)
            self.comparisons.append({
                "args": _to_json_safe(list(args)),
                "kwargs": _to_json_safe(kwargs),
                "legacy": {"exception": type(legacy_exc).__name__},
                "candidate": (
                    {"exception": type(cand_exc).__name__}
                    if cand_exc is not None
                    else {"return": _to_json_safe(cand_result)}
                ),
                "match": bool(match),
            })
            raise
        if cand_exc is not None:
            match, cand_view = False, {"exception": type(cand_exc).__name__}
        else:
            match = _values_equal(
                _to_json_safe(legacy_result), _to_json_safe(cand_result),
                float_tol=self.float_tol,
            )
            cand_view = {"return": _to_json_safe(cand_result)}
        self.comparisons.append({
            "args": _to_json_safe(list(args)),
            "kwargs": _to_json_safe(kwargs),
            "legacy": {"return": _to_json_safe(legacy_result)},
            "candidate": cand_view,
            "match": bool(match),
        })
        return legacy_result

    def report(self) -> dict[str, Any]:
        calls = len(self.comparisons)
        matches = sum(1 for c in self.comparisons if c["match"])
        return {
            "name": self.name,
            "calls": calls,
            "matches": matches,
            "mismatches": calls - matches,
            "match_rate": round(matches / calls, 6) if calls else 0.0,
            "ready_to_cutover": calls > 0 and matches == calls,
            "mismatch_details": [c for c in self.comparisons if not c["match"]][:20],
        }

    def reset(self) -> None:
        self.comparisons.clear()


_BLACK_BOX_OUTPUT_CAP = 8192


def _run_black_box_case(
    command: list[str], case: dict[str, Any], *, timeout_s: float, cwd: str | None
) -> dict[str, Any]:
    argv = [str(a) for a in (case.get("argv") or [])]
    stdin = case.get("stdin")
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command + argv,
            input=None if stdin is None else str(stdin),
            capture_output=True, text=True, timeout=timeout_s, cwd=cwd,
            env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"},
            check=False,
        )
        exit_code, stdout, stderr, timed_out = (
            proc.returncode, proc.stdout, proc.stderr, False,
        )
    except subprocess.TimeoutExpired as exc:
        exit_code, timed_out = -1, True
        stdout = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return {
        "name": str(case.get("name") or "case"),
        "argv": argv,
        "stdin": None if stdin is None else str(stdin),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout": stdout[:_BLACK_BOX_OUTPUT_CAP],
        "stderr": stderr[:_BLACK_BOX_OUTPUT_CAP],
        "stdout_sha256": _sha256_bytes(stdout.encode("utf-8")),
        "stderr_sha256": _sha256_bytes(stderr.encode("utf-8")),
        "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }


def record_black_box(
    command: list[str] | tuple[str, ...],
    cases: list[dict[str, Any]],
    *,
    timeout_s: float = 10.0,
    cwd: str | Path | None = None,
    receipt_key: str | None = None,
) -> dict[str, Any]:
    """Record golden traces from a CLI/binary as a black box (A15).

    ``command`` must be an argv list (never a shell string); each case is
    ``{name, argv, stdin}``. Environment is reduced to PATH/LANG so secrets
    do not leak into the recorded process. Returns traces plus a signed
    receipt verifiable with :func:`verify_recording_receipt`.
    """
    if isinstance(command, str) or not command:
        raise ValueError("command must be a non-empty argv list, not a shell string")
    if not cases:
        raise ValueError("cases must be non-empty")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    cmd = [str(c) for c in command]
    traces = [
        _run_black_box_case(cmd, case, timeout_s=timeout_s,
                            cwd=None if cwd is None else str(cwd))
        for case in cases
    ]
    payload = {
        "kind": "black_box",
        "command": cmd,
        "traces_count": len(traces),
        "traces_sha256": _sha256_json(traces),
    }
    return {
        "kind": "black_box",
        "command": cmd,
        "traces": traces,
        "receipt": build_anything_receipt(
            payload, receipt_type="black_box_recording", receipt_key=receipt_key
        ),
    }


def verify_black_box(
    recording: dict[str, Any],
    candidate_command: list[str] | tuple[str, ...],
    *,
    timeout_s: float = 10.0,
    cwd: str | Path | None = None,
    receipt_key: str = "",
) -> dict[str, Any]:
    """Replay a black-box recording against a candidate binary (A15).

    Default-deny: ``win`` only when the recording receipt verifies and every
    case reproduces exit code, stdout and stderr exactly.
    """
    if isinstance(candidate_command, str) or not candidate_command:
        raise ValueError("candidate_command must be a non-empty argv list")
    receipt_ok, receipt_errors = verify_recording_receipt(
        recording, receipt_key=receipt_key
    )
    traces = recording.get("traces") or []
    results: list[dict[str, Any]] = []
    for trace in traces:
        replay = _run_black_box_case(
            [str(c) for c in candidate_command],
            {"name": trace.get("name"), "argv": trace.get("argv") or [],
             "stdin": trace.get("stdin")},
            timeout_s=timeout_s, cwd=None if cwd is None else str(cwd),
        )
        match = (
            replay["exit_code"] == trace.get("exit_code")
            and replay["stdout_sha256"] == trace.get("stdout_sha256")
            and replay["stderr_sha256"] == trace.get("stderr_sha256")
            and not replay["timed_out"]
        )
        results.append({"name": trace.get("name"), "match": bool(match),
                        "expected_exit_code": trace.get("exit_code"),
                        "actual_exit_code": replay["exit_code"]})
    matched = sum(1 for r in results if r["match"])
    win = receipt_ok and bool(results) and matched == len(results)
    return {
        "verdict": "win" if win else "rejected",
        "receipt_verified": receipt_ok,
        "receipt_errors": receipt_errors,
        "cases_total": len(results),
        "cases_matched": matched,
        "results": results,
    }
