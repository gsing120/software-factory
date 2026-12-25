"""Rattle Fastlane: contract-first performance optimization for the factory harness.

Inspired by the workflow popularized by EL4CTEO/fast-anything (profile a real
command, test a fix in a private copy, prove the time saved with the diff and
memory cost). This is an independent Rattle-ecosystem implementation: a
speedup only counts as a win when the Rattle contract holds -- identical
output, project checks pass, gain clear of benchmark noise, memory inside
budget, and no contract weakening. Anything else is ``inconclusive`` or
``rejected`` and cannot be applied by the factory.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FASTLANE_SCHEMA_VERSION = "1.0"
FASTLANE_TOOL_NAME = "rattle-fastlane"

SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".php": "php",
    ".rb": "ruby",
    ".go": "go",
    ".java": "java",
    ".cs": "csharp",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".rs": "rust",
    ".rt": "rattle",
    ".r": "r",
}

_SKIP_DIRS = {".git", ".factory", "node_modules", "__pycache__", "build", "dist", "target", ".venv", "venv"}

_PATTERNS: list[tuple[str, re.Pattern[str], float, str]] = [
    ("nested-loop", re.compile(r"^\s*(for|while)\b"), 3.0, "loop nested inside another loop (possible O(n^2))"),
    ("io-or-query-in-loop", re.compile(r"\b(execute|query|fetch|requests\.|urlopen|open\(|readFile|await\s)"), 2.5, "I/O, query, or await inside a loop"),
    ("quadratic-accumulation", re.compile(r"(\+=|\.append\(|\.push\(|concat\()"), 1.5, "accumulation inside a loop"),
    ("sort-in-loop", re.compile(r"\b(sorted\(|\.sort\(|sort_by|OrderBy)"), 2.0, "sorting inside a loop"),
    ("regex-compile-in-loop", re.compile(r"\b(re\.compile|new RegExp|Regex::new)"), 1.5, "regex compiled inside a loop"),
    ("membership-scan-in-loop", re.compile(r"\b(in\s+\w+\s*:|includes\(|indexOf\(|contains\()"), 1.5, "linear membership scan inside a loop"),
]


@dataclass
class Hotspot:
    path: str
    line: int
    language: str
    score: float
    findings: list[str] = field(default_factory=list)
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkVerdict:
    verdict: str  # win | inconclusive | rejected
    before_median_s: float
    after_median_s: float
    speedup: float
    noise_s: float
    output_same: bool
    exit_same: bool
    before_output_sha256: str
    after_output_sha256: str
    memory_ratio: float | None
    runs: int
    reasons: list[str] = field(default_factory=list)
    deterministic_baseline: bool = True
    checks_pass: bool = True
    before_peak_kb: int = 0
    after_peak_kb: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scan_repo(repo: Path, *, limit: int = 20, max_files: int = 4000) -> list[Hotspot]:
    """Static hotspot scan across 12+ languages. Rankings are hypotheses:
    the factory must confirm with a real workload before editing."""
    root = Path(repo).resolve()
    hotspots: dict[tuple[str, int], Hotspot] = {}
    scanned = 0
    for path in sorted(root.rglob("*")):
        if scanned >= max_files:
            break
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        scanned += 1
        language = SUPPORTED_EXTENSIONS[path.suffix.lower()]
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        loop_indents: list[int] = []
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "*")):
                continue
            indent = len(line) - len(line.lstrip())
            loop_indents = [i for i in loop_indents if indent > i]
            is_loop = bool(re.match(r"(for|while|foreach)\b", stripped)) or "for (" in stripped
            if is_loop and loop_indents:
                _add(hotspots, root, path, idx, language, 3.0, "nested-loop: loop inside another loop (possible O(n^2))", stripped)
            if loop_indents or is_loop:
                for name, pattern, weight, detail in _PATTERNS[1:]:
                    if pattern.search(line):
                        _add(hotspots, root, path, idx, language, weight, f"{name}: {detail}", stripped)
            if is_loop:
                loop_indents.append(indent)
    ranked = sorted(hotspots.values(), key=lambda h: (-h.score, h.path, h.line))
    return ranked[:limit]


def _add(store, root, path, line, language, weight, finding, snippet) -> None:
    key = (path.relative_to(root).as_posix(), line)
    hotspot = store.get(key)
    if hotspot is None:
        hotspot = Hotspot(path=key[0], line=line, language=language, score=0.0, snippet=snippet[:160])
        store[key] = hotspot
    hotspot.score += weight
    if finding not in hotspot.findings:
        hotspot.findings.append(finding)


def _normalize_stdout(raw: bytes, ignore_patterns: list[re.Pattern[str]]) -> bytes:
    if not ignore_patterns:
        return raw
    text = raw.decode("utf-8", errors="replace")
    for pat in ignore_patterns:
        text = pat.sub("", text)
    return text.encode("utf-8")


_WAIT4_WRAPPER = (
    "import os, subprocess, sys, time; "
    "t0 = time.perf_counter(); "
    "p = subprocess.Popen(sys.argv[1], shell=True, cwd=sys.argv[2]); "
    "_, st, ru = os.wait4(p.pid, 0); "
    "dt = time.perf_counter() - t0; "
    "open(sys.argv[3], 'w', encoding='utf-8').write(f'{dt:.9f},{int(ru.ru_maxrss)}'); "
    "sys.exit(os.waitstatus_to_exitcode(st))"
)


def _run_once(
    command: str,
    cwd: Path,
    timeout_s: int,
    ignore_patterns: list[re.Pattern[str]] | None = None,
) -> tuple[float, int, str, int]:
    patterns = ignore_patterns or []
    if hasattr(os, "wait4"):
        with tempfile.NamedTemporaryFile(prefix="sf-fl-rss-", suffix=".txt", delete=False) as mf:
            metrics_path = Path(mf.name)
        try:
            proc = subprocess.run(
                [sys.executable, "-S", "-c", _WAIT4_WRAPPER, command, str(cwd), str(metrics_path)],
                capture_output=True,
                timeout=timeout_s,
            )
            stdout_bytes = _normalize_stdout(proc.stdout or b"", patterns)
            digest = hashlib.sha256(stdout_bytes).hexdigest()
            raw_metrics = metrics_path.read_text(encoding="utf-8").strip() if metrics_path.is_file() else ""
            if "," in raw_metrics:
                dt_s, rss_s = raw_metrics.split(",", 1)
                return float(dt_s), proc.returncode, digest, int(rss_s)
            return 0.0, proc.returncode, digest, 0
        finally:
            try:
                metrics_path.unlink(missing_ok=True)
            except OSError:
                pass

    start = time.perf_counter()
    proc = subprocess.run(command, shell=True, cwd=str(cwd), capture_output=True, timeout=timeout_s)
    elapsed = time.perf_counter() - start
    stdout_bytes = _normalize_stdout(proc.stdout or b"", patterns)
    digest = hashlib.sha256(stdout_bytes).hexdigest()
    peak_kb = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return elapsed, proc.returncode, digest, peak_kb


def benchmark_commands(
    before_cmd: str,
    after_cmd: str,
    *,
    cwd: Path,
    runs: int = 7,
    warmup: int = 1,
    timeout_s: int = 120,
    min_speedup: float = 1.10,
    max_memory_ratio: float = 1.25,
    check_cmd: str | None = None,
    stdout_ignore_regexes: list[str] | tuple[str, ...] | None = None,
) -> BenchmarkVerdict:
    """Interleaved A/B benchmark. A win must clear the noise floor.

    Workloads run with the caller's permissions: use trusted projects and
    disposable data, exactly as with any profiler.
    """
    cwd = Path(cwd).resolve()
    ignore_patterns = [re.compile(rx) for rx in (stdout_ignore_regexes or ())]
    for _ in range(max(0, warmup)):
        _run_once(before_cmd, cwd, timeout_s, ignore_patterns)
        _run_once(after_cmd, cwd, timeout_s, ignore_patterns)
    before_times: list[float] = []
    after_times: list[float] = []
    before_exits: list[int] = []
    after_exits: list[int] = []
    before_hashes: list[str] = []
    after_hashes: list[str] = []
    before_peak = after_peak = 0
    for i in range(max(3, runs)):
        order = [(before_cmd, "before"), (after_cmd, "after")] if i % 2 == 0 else [(after_cmd, "after"), (before_cmd, "before")]
        for command, label in order:
            elapsed, code, digest, peak = _run_once(command, cwd, timeout_s, ignore_patterns)
            if label == "before":
                before_times.append(elapsed)
                before_exits.append(code)
                before_hashes.append(digest)
                before_peak = max(before_peak, peak)
            else:
                after_times.append(elapsed)
                after_exits.append(code)
                after_hashes.append(digest)
                after_peak = max(after_peak, peak)

    checks_pass = True
    check_fail_reason = ""
    if check_cmd is not None and check_cmd.strip():
        chk = subprocess.run(check_cmd, shell=True, cwd=str(cwd), capture_output=True, timeout=timeout_s)
        if chk.returncode != 0:
            checks_pass = False
            check_fail_reason = f"check_cmd failed with exit code {chk.returncode}"

    before_median = statistics.median(before_times)
    after_median = statistics.median(after_times)
    mad = statistics.median([abs(t - before_median) for t in before_times] + [abs(t - after_median) for t in after_times])
    noise = max(2.0 * mad, 0.02 * before_median)
    speedup = before_median / after_median if after_median > 0 else 0.0

    before_unique = set(before_hashes)
    after_unique = set(after_hashes)
    deterministic_baseline = len(before_unique) == 1
    deterministic_after = len(after_unique) == 1
    before_hash = before_hashes[0] if before_hashes else ""
    after_hash = after_hashes[0] if after_hashes else ""
    output_same = deterministic_baseline and deterministic_after and before_hash == after_hash
    before_exit = before_exits[-1] if before_exits else 0
    after_exit = after_exits[-1] if after_exits else 0
    exit_same = len(set(before_exits)) == 1 and len(set(after_exits)) == 1 and before_exit == after_exit
    memory_ratio = (after_peak / before_peak) if before_peak > 0 and after_peak > 0 else None

    reasons: list[str] = []
    if not deterministic_baseline:
        reasons.append("baseline stdout is non-deterministic across runs")
    if not deterministic_after:
        reasons.append("candidate stdout is non-deterministic across runs")
    if not output_same and deterministic_baseline and deterministic_after:
        reasons.append("output differs: equivalence contract broken")
    if not exit_same:
        reasons.append(f"exit code differs: before={before_exit} after={after_exit}")
    if not checks_pass:
        reasons.append(check_fail_reason or "project checks failed")
    if memory_ratio is not None and memory_ratio > max_memory_ratio:
        reasons.append(f"memory ratio {memory_ratio:.2f}x exceeds budget {max_memory_ratio:.2f}x")
    if reasons:
        verdict = "rejected"
    elif speedup < min_speedup:
        verdict = "inconclusive"
        reasons.append(f"speedup {speedup:.2f}x below required {min_speedup:.2f}x")
    elif (before_median - after_median) <= noise:
        verdict = "inconclusive"
        reasons.append("gain is inside benchmark noise; rerun with a longer workload")
    else:
        verdict = "win"
        reasons.append(f"speedup {speedup:.2f}x clear of noise with identical output")
    return BenchmarkVerdict(
        verdict=verdict,
        before_median_s=round(before_median, 6),
        after_median_s=round(after_median, 6),
        speedup=round(speedup, 4),
        noise_s=round(noise, 6),
        output_same=output_same,
        exit_same=exit_same,
        before_output_sha256=before_hash,
        after_output_sha256=after_hash,
        memory_ratio=round(memory_ratio, 4) if memory_ratio is not None else None,
        runs=len(before_times),
        reasons=reasons,
        deterministic_baseline=deterministic_baseline,
        checks_pass=checks_pass,
        before_peak_kb=before_peak,
        after_peak_kb=after_peak,
    )


_PROFILER_RUNNER = r"""
import cProfile, json, os, pstats, runpy, sys, time, tracemalloc

target = sys.argv[1]
is_file = sys.argv[2] == "1"
top_n = int(sys.argv[3])

prof = cProfile.Profile()
tracemalloc.start()
t0 = time.perf_counter()
if is_file:
    with open(target, "r", encoding="utf-8") as _fh:
        _src = _fh.read()
    code_obj = compile(_src, target, "exec")
    ns = {"__name__": "__main__", "__file__": target}
    prof.enable()
    try:
        exec(code_obj, ns, ns)
    finally:
        prof.disable()
else:
    code_obj = compile(target, "<inline>", "exec")
    ns = {"__name__": "__main__"}
    prof.enable()
    try:
        exec(code_obj, ns, ns)
    finally:
        prof.disable()
elapsed = time.perf_counter() - t0
current_mem, peak_mem = tracemalloc.get_traced_memory()
snap = tracemalloc.take_snapshot()
file_mem = {}
for stat in snap.statistics("filename"):
    if stat.traceback:
        fn = stat.traceback[0].filename
        file_mem[fn] = file_mem.get(fn, 0) + stat.size
tracemalloc.stop()

stats = pstats.Stats(prof)
items = []
for (filename, lineno, func_name), (cc, nc, tt, ct, _callers) in stats.stats.items():
    items.append({
        "file::func": f"{filename}::{func_name}",
        "function": f"{filename}::{func_name}",
        "file": filename,
        "line": lineno,
        "func": func_name,
        "tottime": round(tt, 6),
        "cumtime": round(ct, 6),
        "calls": nc,
        "primitive_calls": cc,
        "peak_mem_bytes": int(peak_mem),
        "file_mem_bytes": int(file_mem.get(filename, 0)),
    })
items.sort(key=lambda x: (-x["cumtime"], -x["tottime"], x["file::func"]))
payload = {
    "total_time_s": round(elapsed, 6),
    "peak_mem_bytes": int(peak_mem),
    "current_mem_bytes": int(current_mem),
    "top_functions": items[:max(1, top_n)],
}
sys.stdout.write("\n__FASTLANE_PROFILE_JSON__\n" + json.dumps(payload))
"""


def profile_command(
    python_code_or_script: str | Path,
    cwd: Path | str | None = None,
    top_n: int = 10,
    *,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Profile inline Python code or a Python script via stdlib cProfile + pstats + tracemalloc."""
    resolved_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    target_str = str(python_code_or_script)
    candidate_path = Path(target_str)
    if not candidate_path.is_absolute():
        candidate_path = resolved_cwd / candidate_path
    is_file = False
    if "\n" not in target_str and candidate_path.is_file():
        is_file = True
        run_target = str(candidate_path.resolve())
    else:
        run_target = target_str

    proc = subprocess.run(
        [sys.executable, "-c", _PROFILER_RUNNER, run_target, "1" if is_file else "0", str(max(1, int(top_n)))],
        cwd=str(resolved_cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"profile_command failed (exit {proc.returncode}): {proc.stderr.strip()}")
    marker = "\n__FASTLANE_PROFILE_JSON__\n"
    idx = proc.stdout.rfind(marker)
    if idx < 0:
        raise RuntimeError("profile_command failed to capture profiler JSON output")
    data = json.loads(proc.stdout[idx + len(marker):])
    data["target"] = target_str
    data["is_script"] = is_file
    data["cwd"] = str(resolved_cwd)
    return data


def inspect_project(repo: Path | str) -> dict[str, Any]:
    """Non-executing discovery of project manifests, languages, and candidate test commands."""
    root = Path(repo).resolve()
    manifests: list[str] = []
    languages: set[str] = set()
    test_commands: list[str] = []
    details: dict[str, Any] = {}

    def _add_test_cmd(cmd: str) -> None:
        if cmd and cmd not in test_commands:
            test_commands.append(cmd)

    # 1. pyproject.toml
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        manifests.append("pyproject.toml")
        languages.add("python")
        try:
            py_data = tomllib.loads(pyproject.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, tomllib.TOMLDecodeError):
            py_data = {}
        project_meta = py_data.get("project", {}) if isinstance(py_data, dict) else {}
        tool_meta = py_data.get("tool", {}) if isinstance(py_data, dict) else {}
        details["pyproject.toml"] = {
            "name": project_meta.get("name", ""),
            "tools": sorted(tool_meta.keys()) if isinstance(tool_meta, dict) else [],
        }
        has_pytest = "pytest" in tool_meta
        if not has_pytest:
            deps_blob = json.dumps(project_meta).lower()
            has_pytest = "pytest" in deps_blob
        if has_pytest:
            _add_test_cmd("pytest")
        _add_test_cmd("python3 -m unittest discover")

    # 2. package.json
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        manifests.append("package.json")
        languages.add("javascript")
        try:
            pkg_data = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            pkg_data = {}
        scripts = pkg_data.get("scripts", {}) if isinstance(pkg_data, dict) else {}
        deps = {}
        if isinstance(pkg_data, dict):
            deps.update(pkg_data.get("dependencies", {}) or {})
            deps.update(pkg_data.get("devDependencies", {}) or {})
        if "typescript" in deps:
            languages.add("typescript")
        details["package.json"] = {
            "name": pkg_data.get("name", "") if isinstance(pkg_data, dict) else "",
            "scripts": dict(scripts) if isinstance(scripts, dict) else {},
        }
        if isinstance(scripts, dict) and scripts.get("test"):
            _add_test_cmd("npm test")

    # 3. Makefile
    makefile = root / "Makefile"
    if makefile.is_file():
        manifests.append("Makefile")
        try:
            mk_text = makefile.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            mk_text = ""
        targets = re.findall(r"^([A-Za-z0-9_.-]+)\s*:(?!=)", mk_text, flags=re.MULTILINE)
        details["Makefile"] = {"targets": list(dict.fromkeys(targets))}
        if "test" in targets:
            _add_test_cmd("make test")

    # 4. Cargo.toml
    cargo = root / "Cargo.toml"
    if cargo.is_file():
        manifests.append("Cargo.toml")
        languages.add("rust")
        try:
            cargo_data = tomllib.loads(cargo.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, tomllib.TOMLDecodeError):
            cargo_data = {}
        pkg = cargo_data.get("package", {}) if isinstance(cargo_data, dict) else {}
        details["Cargo.toml"] = {"name": pkg.get("name", "") if isinstance(pkg, dict) else ""}
        _add_test_cmd("cargo test")

    # 5. go.mod
    gomod = root / "go.mod"
    if gomod.is_file():
        manifests.append("go.mod")
        languages.add("go")
        try:
            go_text = gomod.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            go_text = ""
        m_mod = re.search(r"^\s*module\s+(\S+)", go_text, flags=re.MULTILINE)
        details["go.mod"] = {"module": m_mod.group(1) if m_mod else ""}
        _add_test_cmd("go test ./...")

    # Scan source file extensions (bounded, non-executing)
    scanned = 0
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if scanned >= 2000:
                break
            if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            if path.is_file():
                lang = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
                if lang:
                    languages.add(lang)
                scanned += 1

    if not test_commands and "python" in languages:
        _add_test_cmd("python3 -m unittest discover")

    return {
        "repo": str(root),
        "manifests": manifests,
        "languages": sorted(languages),
        "test_commands": test_commands,
        "details": details,
    }


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def build_fastlane_receipt(
    verdict_dict: dict[str, Any] | BenchmarkVerdict,
    signing_key: str = "",
) -> dict[str, Any]:
    """Seal a Fastlane benchmark verdict in a canonical SHA-256 (+ optional HMAC-SHA256) receipt."""
    raw = verdict_dict.to_dict() if isinstance(verdict_dict, BenchmarkVerdict) else dict(verdict_dict)
    payload: dict[str, Any] = {
        k: v
        for k, v in raw.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    payload["tool"] = FASTLANE_TOOL_NAME
    payload["schema_version"] = FASTLANE_SCHEMA_VERSION
    payload.setdefault(
        "created_at",
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    canonical = _canonical_json_bytes(payload)
    receipt = dict(payload)
    receipt["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    else:
        receipt["signature_hmac_sha256"] = ""
    return receipt


def verify_fastlane_receipt(
    receipt: dict[str, Any],
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Fastlane receipt offline using constant-time SHA-256 / HMAC-SHA256 comparison."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]
    errors: list[str] = []
    if receipt.get("tool") != FASTLANE_TOOL_NAME:
        errors.append(f"unexpected tool: {receipt.get('tool')!r}")
    if receipt.get("verdict") not in {"win", "inconclusive", "rejected"}:
        errors.append(f"invalid verdict: {receipt.get('verdict')!r}")
    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or not expected_sha.isascii():
        errors.append("missing or invalid payload_sha256")
        return False, errors

    payload = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(payload)
    actual_sha = hashlib.sha256(canonical).hexdigest()
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}")

    if signing_key:
        sig = receipt.get("signature_hmac_sha256", "")
        if not isinstance(sig, str) or not sig:
            errors.append("missing signature_hmac_sha256 for provided signing_key")
        elif not sig.isascii():
            errors.append("invalid signature_hmac_sha256 format")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


def rattle_contract_text(hotspot: Hotspot | None = None) -> str:
    where = f"{hotspot.path}:{hotspot.line}" if hotspot else "the measured hotspot"
    return f"""# Contract: fast-anything optimization ({where})

## Requires
- A repeatable workload command with deterministic output exists before any edit.
- The baseline is profiled first; the hotspot is measured, not guessed.
- Edits happen in a private copy or factory worktree, never directly on main.

## Ensures
- Optimized output is byte-identical to baseline output on the workload (equivalence).
- Project checks and tests pass unchanged; no test is deleted or weakened.
- Median speedup is at least 1.10x and the gain is clear of benchmark noise.
- Peak memory stays within 1.25x of baseline unless the contract is renegotiated.
- The diff touches only the hotspot scope; contracts are never silently weakened.
- A signed receipt records before/after medians, noise, output hashes, and verdict.

## Failure modes
- Output differs, exit code differs, or memory budget is exceeded: verdict rejected, patch cannot apply.
- Gain inside noise or below 1.10x: verdict inconclusive, patch cannot apply; rerun longer.
- Workload is non-deterministic: stop and fix the workload before optimizing.

## Assumptions
- Timing is measured on one machine with interleaved A/B runs; absolute numbers do not transfer.
- Static hotspot scores are hypotheses until a profile confirms them.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Fastlane verdict core, written in Rattle (.rt).
// The factory harness mirrors this decision in Python until the
// research-preview Rattle toolchain is available in CI. A speedup is a
// win only under the full contract: same output, checks pass, gain
// clear of noise, memory inside budget. Never weaken these clauses
// to make a benchmark pass.

#[total]
pub fn is_win(
    output_same: bool,
    checks_pass: bool,
    speedup_permille: u32,
    gain_clear_of_noise: bool,
    memory_permille: u32,
) -> bool
    ensures win {
        result ≡ true →
            output_same ≡ true ∧ checks_pass ≡ true ∧
            gain_clear_of_noise ≡ true ∧ 1100 ≤ speedup_permille ∧
            memory_permille ≤ 1250
    }
    ensures lose {
        output_same ≡ false → result ≡ false
    }
{
    output_same
        && checks_pass
        && gain_clear_of_noise
        && speedup_permille >= 1100
        && memory_permille <= 1250
}

#[total]
pub fn dedupe_count(total: u32, duplicates: u32) -> u32
    requires { duplicates ≤ total }
    ensures { result + duplicates ≡ total }
{
    total - duplicates
}
'''


def scaffold_fastlane(repo: Path, hotspot: Hotspot | None = None) -> list[Path]:
    """Write the Rattle contract + .rt scaffold into a target repo."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "fast-anything.md": rattle_contract_text(hotspot),
        root / "rattle-fastlane" / "src" / "lib.rt": rattle_source_text(),
        root / "rattle-fastlane" / "specs" / "Lib.antt": (
            "-- Fastlane spec scaffold. Paste the standard AnTT import block\n"
            "-- from the official rattle skill before compiling with Bazel.\n"
            "-- Spec: a win requires identical output, passing checks,\n"
            "-- speedup >= 1100 permille, gain clear of noise, memory <= 1250 permille.\n"
        ),
        root / "rattle-fastlane" / "proofs" / "Lib.antt": (
            "-- Proof scaffold: open goals are expected until the research-preview\n"
            "-- toolchain runs here. Never add unproved/axioms to force a pass.\n"
        ),
        root / "rattle-fastlane" / "README.md": (
            "# rattle-fastlane\n\nContract-first performance optimization, written in Rattle "
            "(`src/lib.rt`) and mirrored by the software-factory harness "
            "(`sf fast scan|plan|verify|demo`). Honest limit: the .rt scaffold is "
            "not yet compiled/proved by Anthropic's research-preview toolchain in CI.\n"
        ),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def plan_fastlane(repo: Path, *, limit: int = 10) -> dict[str, Any]:
    """Scan, scaffold the Rattle contract, and emit a factory work order."""
    root = Path(repo).resolve()
    hotspots = scan_repo(root, limit=limit)
    top = hotspots[0] if hotspots else None
    written = scaffold_fastlane(root, top)
    return {
        "repo": str(root),
        "hotspots": [h.to_dict() for h in hotspots],
        "scaffolded": [str(p.relative_to(root)) for p in written],
        "work_order": {
            "id": "WO-FAST-01",
            "title": "Optimize measured hotspot under Rattle fast-anything contract",
            "route": "neon-orchestrator -> helium-coder -> carbon/claude-opus-verify",
            "scope_files": [top.path] if top else [],
            "acceptance": "sf fast verify verdict == win (identical output, >=1.10x clear of noise, memory <=1.25x)",
            "contract": "contracts/fast-anything.md",
            "rattle_source": "rattle-fastlane/src/lib.rt",
        },
    }


def demo_fastlane() -> dict[str, Any]:
    """One-click proof: O(n^2) fuzzy dedupe vs O(n) Rattle-contract rewrite."""
    import tempfile

    slow = (
        "import json\n"
        "names=[f'user-{i%400}' for i in range(4000)]\n"
        "out=[]\n"
        "for n in names:\n"
        "    found=False\n"
        "    for m in out:\n"
        "        if m.lower()==n.lower(): found=True; break\n"
        "    if not found: out.append(n)\n"
        "print(json.dumps(out))\n"
    )
    fast = (
        "import json\n"
        "names=[f'user-{i%400}' for i in range(4000)]\n"
        "seen=set(); out=[]\n"
        "for n in names:\n"
        "    k=n.lower()\n"
        "    if k not in seen: seen.add(k); out.append(n)\n"
        "print(json.dumps(out))\n"
    )
    with tempfile.TemporaryDirectory(prefix="sf-fastlane-") as tmp:
        root = Path(tmp)
        (root / "slow.py").write_text(slow, encoding="utf-8")
        (root / "fast.py").write_text(fast, encoding="utf-8")
        verdict = benchmark_commands("python3 slow.py", "python3 fast.py", cwd=root, runs=7)
        hotspots = scan_repo(root)
    return {"demo": "fuzzy-dedupe O(n^2) -> O(n)", "verdict": verdict.to_dict(),
            "hotspots": [h.to_dict() for h in hotspots[:3]]}


# ---------------------------------------------------------------------------
# Fine lanes A: toolchain doctor (FL4) + diff-scope enforcement (FL9)
# ---------------------------------------------------------------------------

def fast_doctor() -> dict[str, Any]:
    """Check profiler/runtime toolchain availability without executing workloads.

    Pure stdlib, non-executing: only ``shutil.which`` / ``find_spec`` probes.
    Verdict is ``win`` when the in-process Python profilers fastlane relies on
    (cProfile + tracemalloc) and git (for diff-scope) are present.
    """
    import importlib.util
    import platform
    import shutil

    def _module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    runtimes = {
        name: shutil.which(name)
        for name in ("python3", "node", "go", "cargo", "java", "ruby", "php", "dotnet")
    }
    profilers = {
        "cProfile": _module("cProfile"),
        "tracemalloc": _module("tracemalloc"),
        "pstats": _module("pstats"),
        "perf": shutil.which("perf"),
        "py-spy": shutil.which("py-spy"),
        "hyperfine": shutil.which("hyperfine"),
        "time": shutil.which("time"),
    }
    git_path = shutil.which("git")
    reasons: list[str] = []
    if not profilers["cProfile"]:
        reasons.append("cProfile unavailable: profile_command cannot run")
    if not profilers["tracemalloc"]:
        reasons.append("tracemalloc unavailable: memory profiling degraded")
    if not git_path:
        reasons.append("git unavailable: diff-scope enforcement needs a diff text")
    return {
        "verdict": "win" if not reasons else "inconclusive",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "runtimes": runtimes,
        "runtimes_available": sorted(k for k, v in runtimes.items() if v),
        "profilers": profilers,
        "git": git_path,
        "resource_module": _module("resource"),
        "reasons": reasons,
    }


def parse_diff_changed_files(diff_text: str) -> list[str]:
    """Changed paths from a unified diff (``+++ b/`` and rename targets)."""
    changed: list[str] = []
    for line in (diff_text or "").splitlines():
        path = ""
        if line.startswith("+++ "):
            path = line[4:].strip().split("\t")[0]
        elif line.startswith("rename to "):
            path = line[len("rename to "):].strip()
        elif line.startswith("copy to "):
            path = line[len("copy to "):].strip()
        if path.startswith("b/"):
            path = path[2:]
        if path and path != "/dev/null" and path not in changed:
            changed.append(path)
    return changed


def check_diff_scope(
    allowed: list[str] | tuple[str, ...],
    *,
    diff_text: str = "",
    changed_files: list[str] | tuple[str, ...] | None = None,
    repo: Path | str | None = None,
) -> dict[str, Any]:
    """Enforce that a change only touches the hotspot scope (FL9).

    ``allowed`` entries are exact paths, directory prefixes (``src/``), or
    fnmatch globs (``src/*.py``). Source of changed files, in order:
    ``changed_files``, ``diff_text``, or ``git -C repo diff --name-only HEAD``
    plus untracked files. Empty diff is ``inconclusive`` (nothing proved);
    any out-of-scope file is ``rejected`` (fail closed).
    """
    import fnmatch

    if changed_files is not None:
        changed = list(changed_files)
    elif diff_text:
        changed = parse_diff_changed_files(diff_text)
    elif repo is not None:
        changed = []
        for argv in (
            ["git", "-C", str(repo), "diff", "--name-only", "HEAD"],
            ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
        ):
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            if proc.returncode != 0:
                return {"verdict": "rejected", "changed_files": [], "in_scope": [],
                        "out_of_scope": [], "allowed": list(allowed),
                        "reasons": [f"git diff failed: {proc.stderr.strip()[:200]}"]}
            for line in proc.stdout.splitlines():
                if line.strip() and line.strip() not in changed:
                    changed.append(line.strip())
    else:
        changed = []

    def _in_scope(path: str) -> bool:
        norm = path.replace("\\", "/").lstrip("./")
        for entry in allowed:
            pat = str(entry).replace("\\", "/").lstrip("./")
            if norm == pat or norm.startswith(pat.rstrip("/") + "/"):
                return True
            if any(ch in pat for ch in "*?[") and fnmatch.fnmatch(norm, pat):
                return True
        return False

    in_scope = [p for p in changed if _in_scope(p)]
    out_scope = [p for p in changed if not _in_scope(p)]
    if not changed:
        verdict, reasons = "inconclusive", ["empty diff: no change to scope-check"]
    elif out_scope:
        verdict = "rejected"
        reasons = [f"out-of-scope file: {p}" for p in out_scope]
    else:
        verdict, reasons = "win", []
    return {"verdict": verdict, "changed_files": changed, "in_scope": in_scope,
            "out_of_scope": out_scope, "allowed": list(allowed), "reasons": reasons}
