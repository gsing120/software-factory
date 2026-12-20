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

import hashlib
import json
import re
import resource
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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


def _run_once(command: str, cwd: Path, timeout_s: int) -> tuple[float, int, str, int]:
    start = time.perf_counter()
    proc = subprocess.run(command, shell=True, cwd=str(cwd), capture_output=True, timeout=timeout_s)
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(proc.stdout or b"").hexdigest()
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
) -> BenchmarkVerdict:
    """Interleaved A/B benchmark. A win must clear the noise floor.

    Workloads run with the caller's permissions: use trusted projects and
    disposable data, exactly as with any profiler.
    """
    cwd = Path(cwd).resolve()
    for _ in range(max(0, warmup)):
        _run_once(before_cmd, cwd, timeout_s)
        _run_once(after_cmd, cwd, timeout_s)
    before_times: list[float] = []
    after_times: list[float] = []
    before_exit = after_exit = 0
    before_hash = after_hash = ""
    before_peak = after_peak = 0
    for i in range(max(3, runs)):
        order = [(before_cmd, "before"), (after_cmd, "after")] if i % 2 == 0 else [(after_cmd, "after"), (before_cmd, "before")]
        for command, label in order:
            elapsed, code, digest, peak = _run_once(command, cwd, timeout_s)
            if label == "before":
                before_times.append(elapsed); before_exit = code; before_hash = digest; before_peak = max(before_peak, peak)
            else:
                after_times.append(elapsed); after_exit = code; after_hash = digest; after_peak = max(after_peak, peak)
    before_median = statistics.median(before_times)
    after_median = statistics.median(after_times)
    mad = statistics.median([abs(t - before_median) for t in before_times] + [abs(t - after_median) for t in after_times])
    noise = max(2.0 * mad, 0.02 * before_median)
    speedup = before_median / after_median if after_median > 0 else 0.0
    output_same = before_hash == after_hash
    exit_same = before_exit == after_exit
    memory_ratio = (after_peak / before_peak) if before_peak > 0 and after_peak > 0 else None
    reasons: list[str] = []
    if not output_same:
        reasons.append("output differs: equivalence contract broken")
    if not exit_same:
        reasons.append(f"exit code differs: before={before_exit} after={after_exit}")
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
    )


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
