"""Signed Proof Bundle collector, verifier, and Proof Card renderer.

Harvests deterministic behavioral evidence (gate logs, test summaries, ban/ratchet
reports, AST diff summaries, Fastlane performance receipts, Mesh 3D wireframe
previews, and staged ``$SF_PROOF_DIR`` visual/transcript artifacts) into
``.factory/proofs/<work-order-id>/`` with SHA-256 content integrity and anti-cheat
file validation. Zero third-party runtime dependencies.
"""

from __future__ import annotations

import ast
import hashlib
import json
import mimetypes
import re
import struct
from pathlib import Path
from typing import Any

from .models import GateResult, ProofArtifact, Receipt, WorkOrder

MAX_GATE_LOG_BYTES = 65_536
MAX_TRANSCRIPT_EXCERPT_CHARS = 400

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_WEBM_MAGIC = b"\x1a\x45\xdf\xa3"

_MIME_OVERRIDES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
}

_KIND_BY_EXT: dict[str, str] = {
    ".png": "screenshot",
    ".jpg": "screenshot",
    ".jpeg": "screenshot",
    ".webp": "screenshot",
    ".svg": "screenshot",
    ".webm": "video",
    ".mp4": "video",
    ".html": "dom_snapshot",
    ".htm": "dom_snapshot",
    ".txt": "cli_transcript",
    ".log": "cli_transcript",
    ".md": "cli_transcript",
    ".json": "artifact",
}

_UNITTEST_RE = re.compile(r"Ran\s+(\d+)\s+tests?(?:\s+in\s+([0-9.]+)s)?")
_PYTEST_SUMMARY_RE = re.compile(
    r"(?:^|=+\s*|\s)(\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed)"
    r"(?:,\s*\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed))*)"
    r"(?:\s+in\s+([0-9.]+)s)?",
    re.MULTILINE,
)
_PYTEST_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)")
_CARGO_TEST_RE = re.compile(
    r"test result:\s+(?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored"
)
_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _sanitize_name(name: str, fallback: str = "artifact") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _write_json(path: Path, payload: dict[str, Any]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return raw


def _escape_md_cell(text: str, max_len: int = 120) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) > max_len:
        compact = compact[: max_len - 3].rstrip() + "..."
    return compact.replace("|", "\\|")


def validate_proof_file(path: Path) -> tuple[bool, str]:
    """Anti-cheat integrity check for harvested proof files.

    Rejects missing files, 0-byte files, spoofed image/video headers,
    malformed SVG/JSON payloads, and whitespace-only text transcripts.
    """
    file_path = Path(path)
    if not file_path.is_file():
        return False, f"proof file does not exist: {file_path.name}"

    try:
        data = file_path.read_bytes()
    except OSError as exc:
        return False, f"unreadable proof file: {exc}"

    if len(data) == 0:
        return False, "empty proof file (0 bytes)"

    ext = file_path.suffix.lower()

    if ext == ".png":
        if not data.startswith(_PNG_MAGIC):
            return False, "invalid PNG magic bytes"
        return True, ""

    if ext in {".jpg", ".jpeg"}:
        if not data.startswith(_JPEG_MAGIC):
            return False, "invalid JPEG magic bytes"
        return True, ""

    if ext == ".webp":
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            return False, "invalid WebP header (expected RIFF...WEBP)"
        return True, ""

    if ext == ".webm":
        if not data.startswith(_WEBM_MAGIC):
            return False, "invalid WebM EBML magic bytes"
        return True, ""

    if ext == ".svg":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return False, f"invalid UTF-8 in SVG: {exc}"
        if "<svg" not in text.lower():
            return False, "invalid SVG content (missing <svg element)"
        return True, ""

    if ext == ".json":
        try:
            json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return False, f"invalid JSON proof file: {exc}"
        return True, ""

    if ext in {".txt", ".log", ".md", ".html", ".htm"}:
        text = data.decode("utf-8", errors="replace")
        if not text.strip():
            return False, "empty text proof file (whitespace only)"
        return True, ""

    return True, ""


def _parse_gate_test_counts(output: str) -> tuple[int, float]:
    """Extract (tests_run, parsed_duration_s) from unittest, pytest, or cargo output."""
    if not output:
        return 0, 0.0

    unittest_matches = list(_UNITTEST_RE.finditer(output))
    if unittest_matches:
        total = sum(int(m.group(1)) for m in unittest_matches)
        duration = sum(float(m.group(2)) for m in unittest_matches if m.group(2))
        return total, duration

    cargo_matches = list(_CARGO_TEST_RE.finditer(output))
    if cargo_matches:
        total = sum(
            int(m.group(1)) + int(m.group(2)) + int(m.group(3))
            for m in cargo_matches
        )
        return total, 0.0

    pytest_matches = list(_PYTEST_SUMMARY_RE.finditer(output))
    if pytest_matches:
        total = 0
        duration = 0.0
        for match in pytest_matches:
            for count_str, _label in _PYTEST_COUNT_RE.findall(match.group(1)):
                total += int(count_str)
            if match.group(2):
                duration += float(match.group(2))
        return total, duration

    return 0, 0.0


def _bound_gate_log(gate: GateResult) -> bytes:
    header = (
        f"gate: {gate.name}\n"
        f"command: {gate.command}\n"
        f"exit_code: {gate.exit_code}\n"
        f"passed: {gate.passed}\n"
        f"duration_s: {gate.duration_s:.3f}\n"
        f"output_sha256: {gate.output_sha256}\n\n"
    ).encode("utf-8")
    body = gate.output_tail.encode("utf-8", errors="replace")
    if len(header) + len(body) <= MAX_GATE_LOG_BYTES:
        return header + body

    marker = b"... [truncated to 64 KB] ...\n"
    budget = max(0, MAX_GATE_LOG_BYTES - len(header) - len(marker))
    if budget == 0:
        return (header + body)[:MAX_GATE_LOG_BYTES]
    tail = body[-budget:]
    return header + marker + tail


def collect_test_proof(
    proof_dir: Path,
    gate_results: list[GateResult],
) -> ProofArtifact | None:
    """Write bounded per-gate logs and an aggregated ``artifacts/test-summary.json``."""
    if not gate_results:
        return None

    proof_dir = Path(proof_dir)
    gates_dir = proof_dir / "gates"
    artifacts_dir = proof_dir / "artifacts"
    gates_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tests_run = 0
    parsed_duration_s = 0.0
    gate_entries: list[dict[str, Any]] = []

    for idx, gate in enumerate(gate_results, start=1):
        safe_gate = _sanitize_name(gate.name, fallback=f"gate_{idx}")
        log_path = gates_dir / f"{safe_gate}.log"
        log_bytes = _bound_gate_log(gate)
        log_path.write_bytes(log_bytes)

        is_test_gate = gate.name in {"test", "acceptance", "holdout"} or "test" in gate.name.lower()
        gate_tests = 0
        if is_test_gate:
            gate_tests, gate_parsed_dur = _parse_gate_test_counts(gate.output_tail)
            tests_run += gate_tests
            parsed_duration_s += gate_parsed_dur

        gate_entries.append(
            {
                "name": gate.name,
                "passed": gate.passed,
                "exit_code": gate.exit_code,
                "duration_s": round(gate.duration_s, 3),
                "tests_run": gate_tests,
                "log_path": f"gates/{log_path.name}",
                "output_sha256": gate.output_sha256,
            }
        )

    passed_gates = sum(1 for g in gate_results if g.passed)
    total_gates = len(gate_results)
    total_duration = round(sum(g.duration_s for g in gate_results), 3)
    if total_duration == 0.0 and parsed_duration_s > 0.0:
        total_duration = round(parsed_duration_s, 3)

    if tests_run > 0:
        summary = f"{passed_gates}/{total_gates} gates passed; {tests_run} tests ran"
    else:
        summary = f"{passed_gates}/{total_gates} gates passed"
    if total_duration > 0.0:
        summary = f"{summary} in {total_duration:.2f}s"

    payload = {
        "passed": passed_gates == total_gates,
        "passed_gates": passed_gates,
        "total_gates": total_gates,
        "tests_run": tests_run,
        "duration_s": total_duration,
        "summary": summary,
        "gates": gate_entries,
    }
    dest = artifacts_dir / "test-summary.json"
    raw = _write_json(dest, payload)

    return ProofArtifact(
        kind="test_summary",
        label="Test & gate summary",
        path="artifacts/test-summary.json",
        mime_type="application/json",
        sha256=_sha256_bytes(raw),
        size_bytes=len(raw),
        summary=summary,
        metrics={
            "passed": passed_gates == total_gates,
            "passed_gates": passed_gates,
            "total_gates": total_gates,
            "tests_run": tests_run,
            "duration_s": total_duration,
        },
    )


def _format_ratchet_status(ratchet_status: Any) -> str:
    if isinstance(ratchet_status, str):
        return ratchet_status.strip()
    if not isinstance(ratchet_status, dict) or not ratchet_status:
        return ""
    parts: list[str] = []
    for rule_id, info in list(ratchet_status.items())[:3]:
        if isinstance(info, dict):
            if "before" in info and "after" in info:
                parts.append(f"{rule_id}: {info['before']}->{info['after']}")
            elif "previous" in info and "current" in info:
                parts.append(f"{rule_id}: {info['previous']}->{info['current']}")
            elif "current" in info and ("max_count" in info or "max" in info):
                mx = info.get("max_count", info.get("max"))
                parts.append(f"{rule_id}: {info['current']}/{mx}")
            else:
                parts.append(f"{rule_id}={info}")
        elif isinstance(info, (list, tuple)) and len(info) == 2:
            parts.append(f"{rule_id}: {info[0]}/{info[1]}")
        else:
            parts.append(f"{rule_id}: {info}")
    return ", ".join(parts)


def collect_ban_proof(
    proof_dir: Path,
    ban_report_dict: dict[str, Any] | None,
    gate_results: list[GateResult],
) -> ProofArtifact | None:
    """Write ``gates/ban_guard.json`` from a ban report or ``ban_guard`` gate."""
    ban_gate = next((g for g in gate_results if g.name == "ban_guard"), None)
    if ban_report_dict is None and ban_gate is None:
        return None

    proof_dir = Path(proof_dir)
    dest = proof_dir / "gates" / "ban_guard.json"

    if ban_report_dict is not None:
        raw_violations = ban_report_dict.get("violations", [])
        if isinstance(raw_violations, list):
            violation_count = len(raw_violations)
            violations_val: Any = raw_violations
        else:
            violation_count = int(raw_violations or 0)
            violations_val = violation_count

        raw_rules = ban_report_dict.get("rules_checked", 0)
        rules_checked = len(raw_rules) if isinstance(raw_rules, list) else int(raw_rules or 0)
        ratchet_status = ban_report_dict.get(
            "ratchet_status",
            ban_report_dict.get("ratchets", ban_report_dict.get("ratchet_deltas", {})),
        )
        passed = bool(ban_report_dict.get("passed", violation_count == 0))
        payload: dict[str, Any] = dict(ban_report_dict)
        payload.update(
            {
                "passed": passed,
                "violation_count": violation_count,
                "violations": violations_val,
                "rules_checked": rules_checked,
                "ratchet_status": ratchet_status,
            }
        )
    else:
        assert ban_gate is not None
        tail = ban_gate.output_tail or ""
        v_match = re.search(r"(\d+)\s+violation", tail, re.IGNORECASE)
        r_match = re.search(r"(\d+)\s+rule", tail, re.IGNORECASE)
        violation_count = int(v_match.group(1)) if v_match else (0 if ban_gate.passed else 1)
        rules_checked = int(r_match.group(1)) if r_match else 0
        ratchet_status = {}
        passed = ban_gate.passed
        payload = {
            "passed": passed,
            "violation_count": violation_count,
            "violations": violation_count,
            "rules_checked": rules_checked,
            "ratchet_status": ratchet_status,
            "exit_code": ban_gate.exit_code,
            "output_tail": tail,
        }

    if rules_checked > 0:
        summary = f"{violation_count} violations across {rules_checked} rules"
    else:
        summary = f"{violation_count} violations"

    ratchet_text = _format_ratchet_status(ratchet_status)
    if ratchet_text:
        summary = f"{summary} ({ratchet_text})"

    raw = _write_json(dest, payload)
    return ProofArtifact(
        kind="ban_report",
        label="Ban guard & ratchet",
        path="gates/ban_guard.json",
        mime_type="application/json",
        sha256=_sha256_bytes(raw),
        size_bytes=len(raw),
        summary=summary,
        metrics={
            "passed": passed,
            "violations": violation_count,
            "rules_checked": rules_checked,
            "ratchet_status": ratchet_status,
        },
    )


def _extract_python_symbols(file_path: Path, changed_lines: set[int]) -> list[str]:
    """Return top-level Python symbols touched by ``changed_lines`` (or all top-level symbols)."""
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError, ValueError):
        return []

    all_symbols: list[str] = []
    touched_symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            all_symbols.append(node.name)
            start = getattr(node, "lineno", 0)
            end = getattr(node, "end_lineno", start) or start
            if changed_lines and any(start <= ln <= end for ln in changed_lines):
                touched_symbols.append(node.name)
    return touched_symbols or all_symbols


def _parse_unified_diff(diff_text: str) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    current_path = ""
    current_line = 0

    def ensure_entry(rel_path: str) -> dict[str, Any]:
        if rel_path not in files:
            files[rel_path] = {"added": 0, "removed": 0, "changed_lines": set()}
        return files[rel_path]

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_part = parts[3]
                if b_part.startswith("b/"):
                    b_part = b_part[2:]
                current_path = b_part
                ensure_entry(current_path)
            current_line = 0
            continue

        if line.startswith("+++ "):
            target = line[4:].strip()
            if target != "/dev/null":
                if target.startswith("b/"):
                    target = target[2:]
                current_path = target
                ensure_entry(current_path)
            continue

        if line.startswith("--- "):
            source = line[4:].strip()
            if not current_path and source != "/dev/null":
                if source.startswith("a/"):
                    source = source[2:]
                current_path = source
                ensure_entry(current_path)
            continue

        hunk_match = _DIFF_HUNK_RE.match(line)
        if hunk_match:
            current_line = int(hunk_match.group(1))
            continue

        if not current_path:
            continue

        entry = ensure_entry(current_path)
        if line.startswith("+"):
            entry["added"] += 1
            if current_line > 0:
                entry["changed_lines"].add(current_line)
                current_line += 1
        elif line.startswith("-"):
            entry["removed"] += 1
            if current_line > 0:
                entry["changed_lines"].add(current_line)
        elif line.startswith(" "):
            if current_line > 0:
                current_line += 1

    return files


def collect_diff_summary(
    proof_dir: Path,
    worktree_path: Path,
    diff_text: str,
) -> ProofArtifact:
    """Summarize changed files, +/- line counts, and changed Python top-level symbols."""
    proof_dir = Path(proof_dir)
    worktree_path = Path(worktree_path)
    parsed = _parse_unified_diff(diff_text)

    file_records: list[dict[str, Any]] = []
    symbols_by_file: dict[str, list[str]] = {}
    total_added = 0
    total_removed = 0

    for rel_path in sorted(parsed):
        stats = parsed[rel_path]
        added = int(stats["added"])
        removed = int(stats["removed"])
        total_added += added
        total_removed += removed

        symbols: list[str] = []
        if rel_path.endswith(".py"):
            candidate = worktree_path / rel_path
            if candidate.is_file():
                symbols = _extract_python_symbols(candidate, stats["changed_lines"])
                if symbols:
                    symbols_by_file[rel_path] = symbols

        file_records.append(
            {
                "path": rel_path,
                "added": added,
                "removed": removed,
                "symbols": symbols,
            }
        )

    files_changed = len(file_records)
    summary = f"{files_changed} file(s) changed (+{total_added} / -{total_removed})"
    payload = {
        "files_changed": files_changed,
        "lines_added": total_added,
        "lines_removed": total_removed,
        "files": file_records,
        "symbols": symbols_by_file,
    }
    dest = proof_dir / "artifacts" / "diff-summary.json"
    raw = _write_json(dest, payload)

    return ProofArtifact(
        kind="diff_summary",
        label="Scope & symbol delta",
        path="artifacts/diff-summary.json",
        mime_type="application/json",
        sha256=_sha256_bytes(raw),
        size_bytes=len(raw),
        summary=summary,
        metrics={
            "files_changed": files_changed,
            "lines_added": total_added,
            "lines_removed": total_removed,
            "files": [rec["path"] for rec in file_records],
            "symbols": symbols_by_file,
        },
    )


def collect_fastlane_proof(
    proof_dir: Path,
    worktree_path: Path,
) -> ProofArtifact | None:
    """Harvest ``.factory/fastlane-receipt.json`` into ``artifacts/fastlane-receipt.json``."""
    src = Path(worktree_path) / ".factory" / "fastlane-receipt.json"
    if not src.is_file():
        return None

    try:
        raw = src.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    dest = Path(proof_dir) / "artifacts" / "fastlane-receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)

    verdict = str(data.get("verdict", "unknown"))
    speedup = float(data.get("speedup", 0.0) or 0.0)
    output_same = bool(data.get("output_same", False))
    memory_ratio = data.get("memory_ratio")
    summary = f"verdict={verdict}, speedup={speedup:.2f}x, output_same={output_same}"

    return ProofArtifact(
        kind="perf_receipt",
        label="Fastlane A/B benchmark",
        path="artifacts/fastlane-receipt.json",
        mime_type="application/json",
        sha256=_sha256_bytes(raw),
        size_bytes=len(raw),
        summary=summary,
        metrics={
            "verdict": verdict,
            "passed": verdict == "win",
            "speedup": speedup,
            "output_same": output_same,
            "memory_ratio": memory_ratio,
        },
    )


def render_mesh_svg(
    triangles: list[Any],
    width: int = 320,
    height: int = 240,
) -> str:
    """Render a pure-Python orthographic isometric SVG wireframe from 3D triangles."""
    projected_tris: list[tuple[float, list[tuple[float, float]]]] = []
    all_pts: list[tuple[float, float]] = []

    for tri in triangles:
        if not isinstance(tri, (list, tuple)) or len(tri) != 3:
            continue
        pts_2d: list[tuple[float, float]] = []
        depth_acc = 0.0
        valid = True
        for vertex in tri:
            if not isinstance(vertex, (list, tuple)) or len(vertex) < 3:
                valid = False
                break
            x, y, z = float(vertex[0]), float(vertex[1]), float(vertex[2])
            px = x - y * 0.5
            py = z + y * 0.35
            pts_2d.append((px, py))
            depth_acc += y - x * 0.1
        if valid and len(pts_2d) == 3:
            projected_tris.append((depth_acc / 3.0, pts_2d))
            all_pts.extend(pts_2d)

    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'  <rect width="100%" height="100%" fill="#f8fafc" />\n'
    )

    if not projected_tris or not all_pts:
        return (
            header
            + f'  <text x="{width / 2:.1f}" y="{height / 2:.1f}" '
            + 'text-anchor="middle" font-family="monospace" font-size="12" fill="#64748b">'
            + "Empty mesh</text>\n</svg>\n"
        )

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = (max_x - min_x) or 1.0
    span_y = (max_y - min_y) or 1.0

    pad = min(width, height) * 0.1
    scale = min((width - 2.0 * pad) / span_x, (height - 2.0 * pad) / span_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    # Painter's sort: draw farther faces (larger y) first.
    projected_tris.sort(key=lambda item: item[0], reverse=True)

    lines = [header]
    for _depth, tri_2d in projected_tris:
        coords = []
        for px, py in tri_2d:
            sx = width / 2.0 + (px - cx) * scale
            sy = height / 2.0 - (py - cy) * scale
            coords.append(f"{sx:.2f},{sy:.2f}")
        points_attr = " ".join(coords)
        lines.append(
            f'  <polygon points="{points_attr}" fill="#cbd5e1" fill-opacity="0.65" '
            f'stroke="#0f172a" stroke-width="1" stroke-linejoin="round" />\n'
        )
    lines.append("</svg>\n")
    return "".join(lines)


def _resolve_mesh_triangles(data: dict[str, Any]) -> list[Any]:
    raw_tris = data.get("triangles")
    if not isinstance(raw_tris, list) or not raw_tris:
        return []

    first = raw_tris[0]
    if isinstance(first, (list, tuple)) and len(first) == 3:
        if all(isinstance(v, (list, tuple)) and len(v) >= 3 for v in first):
            return raw_tris
        vertices = data.get("vertices")
        if isinstance(vertices, list) and all(isinstance(i, int) for i in first):
            resolved: list[Any] = []
            for a, b, c in raw_tris:
                if 0 <= a < len(vertices) and 0 <= b < len(vertices) and 0 <= c < len(vertices):
                    resolved.append([vertices[a], vertices[b], vertices[c]])
            return resolved
    return []


def collect_mesh_proof(
    proof_dir: Path,
    worktree_path: Path,
) -> ProofArtifact | None:
    """Harvest mesh stats and optionally render ``artifacts/mesh-preview.svg``."""
    factory_dir = Path(worktree_path) / ".factory"
    src = factory_dir / "mesh-receipt.json"
    if not src.is_file():
        src = factory_dir / "mesh-stats.json"
    if not src.is_file():
        return None

    try:
        raw_stats = src.read_bytes()
        data = json.loads(raw_stats.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None

    artifacts_dir = Path(proof_dir) / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    stats_dest = artifacts_dir / src.name
    stats_dest.write_bytes(raw_stats)

    stats = data.get("stats") if isinstance(data.get("stats"), dict) else data
    watertight = stats.get("watertight")
    volume = stats.get("volume")
    verdict = str(data.get("verdict", "win" if watertight is not False else "rejected"))

    triangles = _resolve_mesh_triangles(data)
    tri_count = stats.get("triangles")
    if not isinstance(tri_count, int):
        tri_count = len(triangles)

    parts: list[str] = []
    if watertight is not None:
        parts.append(f"watertight={bool(watertight)}")
    if isinstance(volume, (int, float)):
        parts.append(f"vol={float(volume):.3f}")
    if tri_count:
        parts.append(f"{tri_count} tris")
    summary = ", ".join(parts) if parts else f"verdict={verdict}"

    metrics: dict[str, Any] = {
        "verdict": verdict,
        "passed": verdict == "win" and watertight is not False,
        "watertight": watertight,
        "volume": volume,
        "triangles": tri_count,
        "stats_path": f"artifacts/{stats_dest.name}",
    }

    if triangles:
        svg_text = render_mesh_svg(triangles)
        svg_bytes = svg_text.encode("utf-8")
        svg_dest = artifacts_dir / "mesh-preview.svg"
        svg_dest.write_bytes(svg_bytes)
        metrics["preview_svg"] = "artifacts/mesh-preview.svg"
        summary = f"{summary} (artifacts/mesh-preview.svg)"
        return ProofArtifact(
            kind="mesh_report",
            label="Mesh geometry preview",
            path="artifacts/mesh-preview.svg",
            mime_type="image/svg+xml",
            sha256=_sha256_bytes(svg_bytes),
            size_bytes=len(svg_bytes),
            summary=summary,
            metrics=metrics,
        )

    return ProofArtifact(
        kind="mesh_report",
        label="Mesh geometry report",
        path=f"artifacts/{stats_dest.name}",
        mime_type="application/json",
        sha256=_sha256_bytes(raw_stats),
        size_bytes=len(raw_stats),
        summary=summary,
        metrics=metrics,
    )


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 24 and data.startswith(_PNG_MAGIC) and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return int(width), int(height)
    return None


def collect_staged_artifacts(
    proof_dir: Path,
    stage_dir: Path | None,
) -> tuple[list[ProofArtifact], list[str]]:
    """Validate and harvest staged ``$SF_PROOF_DIR`` files into ``proof_dir/artifacts/``."""
    if stage_dir is None:
        return [], []
    stage_path = Path(stage_dir)
    if not stage_path.is_dir():
        return [], []

    artifacts_dir = Path(proof_dir) / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[ProofArtifact] = []
    validation_errors: list[str] = []
    used_names: set[str] = {p.name for p in artifacts_dir.iterdir() if p.is_file()}

    staged_files = sorted(
        (p for p in stage_path.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(stage_path).as_posix(),
    )

    for src in staged_files:
        rel_src = src.relative_to(stage_path).as_posix()
        ok, reason = validate_proof_file(src)
        if not ok:
            validation_errors.append(f"{rel_src}: {reason}")
            continue

        flat_name = rel_src.replace("/", "_")
        stem = _sanitize_name(Path(flat_name).stem, fallback="proof")
        ext = src.suffix.lower()
        safe_name = f"{stem}{ext}"
        counter = 1
        while safe_name in used_names:
            safe_name = f"{stem}-{counter}{ext}"
            counter += 1
        used_names.add(safe_name)

        data = src.read_bytes()
        dest = artifacts_dir / safe_name
        dest.write_bytes(data)

        kind = _KIND_BY_EXT.get(ext, "artifact")
        mime_type = _guess_mime(dest)
        size_bytes = len(data)
        sha256 = _sha256_bytes(data)
        rel_artifact_path = f"artifacts/{safe_name}"
        label = src.stem.replace("-", " ").replace("_", " ").strip() or safe_name

        metrics: dict[str, Any] = {}
        if ext == ".png":
            dims = _png_dimensions(data)
            if dims:
                metrics["width"], metrics["height"] = dims
                summary = f"{rel_artifact_path} ({dims[0]}x{dims[1]}, {_format_size(size_bytes)})"
            else:
                summary = f"{rel_artifact_path} ({_format_size(size_bytes)})"
        elif kind == "cli_transcript":
            text = data.decode("utf-8", errors="replace")
            line_count = len(text.splitlines())
            metrics["lines"] = line_count
            metrics["excerpt"] = text.strip()[:MAX_TRANSCRIPT_EXCERPT_CHARS]
            summary = f"{rel_artifact_path} ({line_count} lines, {_format_size(size_bytes)})"
        else:
            summary = f"{rel_artifact_path} ({_format_size(size_bytes)})"

        artifacts.append(
            ProofArtifact(
                kind=kind,
                label=label,
                path=rel_artifact_path,
                mime_type=mime_type,
                sha256=sha256,
                size_bytes=size_bytes,
                summary=summary,
                metrics=metrics,
            )
        )

    return artifacts, validation_errors


def harvest_proof_bundle(
    repo_root: Path,
    worktree_path: Path,
    order: WorkOrder,
    gate_results: list[GateResult],
    diff_text: str,
    *,
    ban_report: dict[str, Any] | None = None,
    stage_dir: Path | None = None,
    proof_root: Path | None = None,
) -> tuple[list[ProofArtifact], Path, list[str]]:
    """Harvest all built-in and staged proof artifacts into ``.factory/proofs/<order-id>/``."""
    base_root = Path(proof_root) if proof_root is not None else (Path(repo_root) / ".factory" / "proofs")
    order_dir_name = _sanitize_name(order.id, fallback="order")
    proof_dir = base_root / order_dir_name
    (proof_dir / "gates").mkdir(parents=True, exist_ok=True)
    (proof_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    proofs: list[ProofArtifact] = []

    test_proof = collect_test_proof(proof_dir, gate_results)
    if test_proof is not None:
        proofs.append(test_proof)

    ban_proof = collect_ban_proof(proof_dir, ban_report, gate_results)
    if ban_proof is not None:
        proofs.append(ban_proof)

    diff_proof = collect_diff_summary(proof_dir, Path(worktree_path), diff_text)
    proofs.append(diff_proof)

    fastlane_proof = collect_fastlane_proof(proof_dir, Path(worktree_path))
    if fastlane_proof is not None:
        proofs.append(fastlane_proof)

    mesh_proof = collect_mesh_proof(proof_dir, Path(worktree_path))
    if mesh_proof is not None:
        proofs.append(mesh_proof)

    staged_proofs, validation_errors = collect_staged_artifacts(proof_dir, stage_dir)
    proofs.extend(staged_proofs)

    manifest = {
        "work_order_id": order.id,
        "title": order.title,
        "proofs": [p.to_dict() for p in proofs],
        "validation_errors": list(validation_errors),
    }
    _write_json(proof_dir / "manifest.json", manifest)

    return proofs, proof_dir, validation_errors


def _artifact_status_label(artifact: ProofArtifact) -> str:
    if artifact.kind in {"test_summary", "ban_report", "perf_receipt", "mesh_report"}:
        if "passed" in artifact.metrics:
            return "PASS" if artifact.metrics["passed"] else "FAIL"
        verdict = str(artifact.metrics.get("verdict", "")).lower()
        if verdict:
            return "PASS" if verdict in {"win", "pass", "passed", "approve"} else "FAIL"
        return "PASS"
    return "CAPTURED"


def render_proof_card(
    receipt: Receipt,
    proofs: list[ProofArtifact] | None = None,
) -> str:
    """Render a 1-screen human-scannable Markdown ``PROOF.md`` card."""
    active_proofs = list(proofs) if proofs is not None else list(receipt.proofs)

    if receipt.review:
        decision = receipt.review.decision.upper()
        verdict_str = f"{decision} (`{receipt.review.model_id}`)" if receipt.review.model_id else decision
    else:
        all_ok = all(g.passed for g in receipt.gates)
        verdict_str = "PASS" if all_ok else "FAIL"

    attempts = len(receipt.model_route)
    if receipt.model_route:
        route_parts = [
            f"`{r.get('tier', 'coder')} ({r.get('model_id', 'unknown')})`"
            for r in receipt.model_route
        ]
        route_str = " -> ".join(route_parts)
    else:
        route_str = "`none`"

    cost_str = f"${receipt.usage.cost_usd:.4f}"
    receipt_rel = f".factory/receipts/{receipt.work_order_id}.json"

    lines: list[str] = [
        f"# Proof Card: {receipt.work_order_id} — {receipt.title}",
        "",
        f"**Verdict:** {verdict_str} · **Route:** {route_str} ({attempts} attempt(s), {cost_str}) · **Mode:** `{receipt.mode}`",
        f"**Receipt:** `{receipt_rel}` · **Verify offline:** `sf verify-receipt {receipt_rel} --verify-proofs`",
        "",
        "## Behavioral Proof",
        "| Check / Artifact | Result | Key Evidence | SHA-256 |",
        "|---|---|---|---|",
    ]

    for gate in receipt.gates:
        result = "PASS" if gate.passed else "FAIL"
        first_line = next((ln.strip() for ln in gate.output_tail.splitlines() if ln.strip()), "")
        evidence = _escape_md_cell(first_line) if first_line else f"exit={gate.exit_code} ({gate.duration_s:.2f}s)"
        sha_cell = f"`{gate.output_sha256[:12]}`" if gate.output_sha256 else "—"
        lines.append(f"| `{gate.name}` | {result} | {evidence} | {sha_cell} |")

    for art in active_proofs:
        result = _artifact_status_label(art)
        evidence = _escape_md_cell(art.summary)
        sha_cell = f"`{art.sha256[:12]}`" if art.sha256 else "—"
        lines.append(f"| `{art.kind}` ({_escape_md_cell(art.label, 40)}) | {result} | {evidence} | {sha_cell} |")

    diff_art = next((a for a in active_proofs if a.kind == "diff_summary"), None)
    if diff_art is not None:
        lines.append("")
        lines.append("## Scope & Symbol Delta")
        files_changed = diff_art.metrics.get("files_changed", 0)
        lines_added = diff_art.metrics.get("lines_added", 0)
        lines_removed = diff_art.metrics.get("lines_removed", 0)
        file_list = diff_art.metrics.get("files", [])
        symbols_map = diff_art.metrics.get("symbols", {})
        if isinstance(file_list, list) and file_list:
            formatted_files: list[str] = []
            for rel in file_list[:10]:
                syms = symbols_map.get(rel, []) if isinstance(symbols_map, dict) else []
                if syms:
                    sym_str = ", ".join(f"`{s}`" for s in syms[:6])
                    formatted_files.append(f"`{rel}` ({sym_str})")
                else:
                    formatted_files.append(f"`{rel}`")
            extra = f", +{len(file_list) - 10} more" if len(file_list) > 10 else ""
            lines.append(
                f"- {files_changed} file(s) changed (`+{lines_added} / -{lines_removed}`): "
                f"{', '.join(formatted_files)}{extra}"
            )
        else:
            lines.append(f"- {diff_art.summary}")

    image_exts = {".png", ".svg", ".jpg", ".jpeg", ".webp"}
    image_proofs = [
        a for a in active_proofs
        if a.kind == "screenshot"
        or (a.mime_type.startswith("image/") and Path(a.path).suffix.lower() in image_exts)
    ]
    if image_proofs:
        lines.append("")
        for img in image_proofs:
            lines.append(f"![{img.label}]({img.path})")

    return "\n".join(lines) + "\n"


def write_proof_card(proof_dir: Path, receipt: Receipt) -> Path:
    """Write ``PROOF.md`` into ``proof_dir`` and return its path."""
    target_dir = Path(proof_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    card_path = target_dir / "PROOF.md"
    card_path.write_text(render_proof_card(receipt), encoding="utf-8")
    return card_path


def format_proof_manifest_for_review(
    proofs: list[ProofArtifact],
    gate_results: list[GateResult],
) -> str:
    """Format a compact ``## Verified Proof Manifest`` for proof-first cold review.

    Contains only deterministic gate verdicts and SHA-256-verified proof summaries
    (plus bounded CLI transcript excerpts up to 400 chars). Never includes coder
    reasoning traces.
    """
    lines: list[str] = ["## Verified Proof Manifest"]

    if gate_results:
        lines.append("Deterministic gates:")
        for gate in gate_results:
            tag = "PASS" if gate.passed else "FAIL"
            sha_prefix = gate.output_sha256[:12] if gate.output_sha256 else "none"
            lines.append(
                f"- [{tag}] {gate.name} (exit={gate.exit_code}, "
                f"{gate.duration_s:.2f}s, sha256={sha_prefix})"
            )

    if proofs:
        lines.append("Verified artifacts:")
        for art in proofs:
            sha_prefix = art.sha256[:12] if art.sha256 else "none"
            lines.append(
                f"- [{art.kind}] {art.label}: {art.summary} "
                f"({art.size_bytes} bytes, sha256={sha_prefix})"
            )
            if art.kind == "cli_transcript":
                excerpt = str(art.metrics.get("excerpt", "")).strip()
                if excerpt:
                    bounded = excerpt[:MAX_TRANSCRIPT_EXCERPT_CHARS]
                    lines.append("  Transcript excerpt:")
                    for ex_line in bounded.splitlines():
                        lines.append(f"    {ex_line}")

    if not gate_results and not proofs:
        lines.append("- (no deterministic gates or proof artifacts recorded)")

    return "\n".join(lines)


def _receipt_allowed_root(resolved_receipt: Path) -> Path:
    """Return the root directory that a receipt's proofs may reference."""
    if resolved_receipt.parent.name == "receipts" and resolved_receipt.parent.parent.name == ".factory":
        return resolved_receipt.parent.parent.parent
    if resolved_receipt.parent.name == ".factory":
        return resolved_receipt.parent.parent
    return resolved_receipt.parent


def _resolve_proof_dir(receipt_data: dict[str, Any], receipt_path: Path) -> Path:
    resolved_receipt = Path(receipt_path).resolve()
    raw_proof_dir = str(receipt_data.get("proof_dir", "") or "").strip()
    work_order_id = str(receipt_data.get("work_order_id", "") or "").strip()

    if raw_proof_dir:
        candidate = Path(raw_proof_dir)
        if candidate.is_absolute():
            return candidate
        bases = [
            resolved_receipt.parent.parent.parent,  # repo root (for .factory/proofs/<id>)
            resolved_receipt.parent.parent,         # .factory/ (for proofs/<id>)
            resolved_receipt.parent,                # .factory/receipts/
        ]
        for base in bases:
            full = (base / candidate).resolve()
            if full.is_dir():
                return full
        if raw_proof_dir.startswith(".factory"):
            return (resolved_receipt.parent.parent.parent / candidate).resolve()
        return (resolved_receipt.parent.parent / candidate).resolve()

    order_dir_name = _sanitize_name(work_order_id, fallback="order")
    return (resolved_receipt.parent.parent / "proofs" / order_dir_name).resolve()


def verify_proof_artifacts(
    receipt_data: dict[str, Any],
    receipt_path: Path,
) -> list[str]:
    """Verify every Receipt v2.0 proof artifact offline against disk bytes.

    Checks existence, exact ``size_bytes``, recomputed ``sha256``, and
    ``validate_proof_file`` integrity for every artifact in ``receipt_data["proofs"]``.
    Returns a list of error messages (empty list means all proofs verified).
    """
    raw_proofs = receipt_data.get("proofs")
    if not raw_proofs:
        return []
    if not isinstance(raw_proofs, list):
        return ["receipt 'proofs' field must be a list"]

    raw_proof_dir = str(receipt_data.get("proof_dir", "") or "").strip()
    if raw_proof_dir:
        norm_proof_dir = raw_proof_dir.replace("\\", "/")
        if ".." in Path(norm_proof_dir).parts:
            return ["proof_dir escapes receipt directory"]

    resolved_receipt = Path(receipt_path).resolve()
    allowed_root = _receipt_allowed_root(resolved_receipt)
    proof_dir = _resolve_proof_dir(receipt_data, Path(receipt_path))
    proof_dir_resolved = proof_dir.resolve()
    if not proof_dir_resolved.is_relative_to(allowed_root):
        return ["proof_dir escapes receipt directory"]
    errors: list[str] = []

    for idx, entry in enumerate(raw_proofs):
        if not isinstance(entry, dict):
            errors.append(f"proof[{idx}]: expected object, got {type(entry).__name__}")
            continue

        rel_path = str(entry.get("path", "")).strip()
        if not rel_path:
            errors.append(f"proof[{idx}]: missing 'path' field")
            continue

        raw_artifact_path = proof_dir_resolved / rel_path
        if raw_artifact_path.is_symlink():
            errors.append(f"{rel_path}: symlink proof artifact rejected")
            continue

        artifact_path = raw_artifact_path.resolve()
        if not artifact_path.is_relative_to(proof_dir_resolved):
            errors.append(f"{rel_path}: path escapes proof directory")
            continue

        if not artifact_path.is_file():
            errors.append(f"{rel_path}: missing proof file at {artifact_path}")
            continue

        try:
            data = artifact_path.read_bytes()
        except OSError as exc:
            errors.append(f"{rel_path}: unreadable proof file ({exc})")
            continue

        expected_size = entry.get("size_bytes")
        if expected_size is not None:
            if isinstance(expected_size, bool):
                errors.append(f"{rel_path}: invalid size_bytes value {expected_size!r}")
                expected_size_int = None
            else:
                try:
                    expected_size_int = int(expected_size)
                except (TypeError, ValueError):
                    errors.append(f"{rel_path}: invalid size_bytes value {expected_size!r}")
                    expected_size_int = None
            if expected_size_int is not None and len(data) != expected_size_int:
                errors.append(
                    f"{rel_path}: size_bytes mismatch "
                    f"(expected {expected_size_int}, actual {len(data)})"
                )

        expected_sha = str(entry.get("sha256", "")).strip()
        actual_sha = _sha256_bytes(data)
        if not expected_sha:
            errors.append(f"{rel_path}: missing expected sha256")
        elif actual_sha != expected_sha:
            errors.append(
                f"{rel_path}: sha256 mismatch "
                f"(expected {expected_sha}, actual {actual_sha})"
            )

        ok, reason = validate_proof_file(artifact_path)
        if not ok:
            errors.append(f"{rel_path}: integrity validation failed ({reason})")

    return errors
