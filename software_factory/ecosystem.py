"""Dogfood adapter: the factory calls its own Rattle ecosystem tools.

Optional-first: if rattle-kit / rattle-unslop / skill-scan / agentmd-lint are
installed (or present as sibling checkouts), the factory delegates contract
lint, anti-slop scanning, skill safety, and AGENTS.md lint to them instead of
its narrower internal checks. Zero-dependency fallback keeps the factory
working alone.

This is the proof loop contributors and program reviewers check: our own
factory runs on our own tools, and findings become upstream fixes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TOOLS = {
    "rattle-kit": ("rattle-kit", "rattle_kit"),
    "rattle-unslop": ("rattle-unslop", "rattle_unslop"),
    "skill-scan": ("skill-scan", "skill_scan"),
    "agentmd-lint": ("agentmd-lint", "agentmd_lint"),
}


def _tool_command(name: str) -> tuple[list[str], dict[str, str]] | None:
    """Resolve an ecosystem tool: PATH binary, else sibling checkout."""
    binary, package = _TOOLS[name]
    found = shutil.which(binary)
    env = dict(os.environ)
    if found:
        return [found], env
    sibling = Path.home() / "workspace" / name
    if (sibling / package).is_dir():
        env["PYTHONPATH"] = str(sibling) + os.pathsep + env.get("PYTHONPATH", "")
        runner = (
            "import sys; from " + package + ".cli import main; "
            "sys.argv[0] = '" + binary + "'; "
            "raise SystemExit(main())"
        )
        return [sys.executable, "-c", runner], env
    return None


def _run(name: str, args: list[str], cwd: Path) -> dict[str, Any] | None:
    resolved = _tool_command(name)
    if resolved is None:
        return None
    command, env = resolved
    try:
        proc = subprocess.run(
            command + args, cwd=str(cwd), env=env,
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"tool": name, "available": True, "error": str(exc)}
    payload: Any = None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {"raw": proc.stdout.strip()[:1000]}
    return {"tool": name, "available": True, "exit_code": proc.returncode,
            "result": payload}


def dogfood_report(repo: Path) -> dict[str, Any]:
    """Run ecosystem tools on a repo; report what each found."""
    repo = Path(repo).resolve()
    checks: list[dict[str, Any]] = []

    lint = _run("rattle-kit", ["lint", "contracts/", "--json"], repo)
    if lint is None:
        checks.append({"tool": "rattle-kit", "available": False,
                       "note": "not installed; internal contract guard still runs"})
    else:
        result = lint.get("result") or {}
        checks.append({
            "tool": "rattle-kit lint", "available": True,
            "files_linted": result.get("files_linted"),
            "errors": result.get("errors"), "warnings": result.get("warnings"),
            "diagnostics": [
                {"code": d.get("code"), "file": d.get("file"),
                 "message": d.get("message")}
                for d in result.get("diagnostics", [])[:10]
            ],
        })

    assumed = _run("rattle-kit", ["assumed", "contracts/", "--json"], repo)
    if assumed is not None:
        checks.append({"tool": "rattle-kit assumed", "available": True,
                       "exit_code": assumed.get("exit_code"),
                       "result": assumed.get("result")})

    skill = repo / "SKILL.md"
    if skill.is_file():
        scan = _run("skill-scan", ["SKILL.md", "--json"], repo)
        if scan is None:
            checks.append({"tool": "skill-scan", "available": False})
        else:
            result = scan.get("result") or {}
            checks.append({"tool": "skill-scan", "available": True,
                           "score": result.get("score"),
                           "verdict": result.get("verdict")})

    agents = repo / "AGENTS.md"
    if agents.is_file():
        lint_agents = _run("agentmd-lint", ["AGENTS.md", "--json"], repo)
        if lint_agents is None:
            checks.append({"tool": "agentmd-lint", "available": False})
        else:
            checks.append({"tool": "agentmd-lint", "available": True,
                           "exit_code": lint_agents.get("exit_code"),
                           "result": lint_agents.get("result")})

    unslop = _run("rattle-unslop", [".", "--json"], repo)
    if unslop is None:
        fallback_unslop = run_unslop_scan(repo, force_fallback=True)
        checks.append({
            "tool": "rattle-unslop",
            "available": False,
            "score": fallback_unslop["score"],
            "verdict": fallback_unslop["verdict"],
            "files_scanned": fallback_unslop["files_scanned"],
            "findings_count": fallback_unslop["findings_count"],
            "note": "not installed; internal anti-slop fallback available",
        })
    else:
        result = unslop.get("result") or {}
        findings = result.get("findings") if isinstance(result, dict) else []
        if not isinstance(findings, list):
            findings = []
        checks.append({
            "tool": "rattle-unslop",
            "available": True,
            "score": result.get("score") if isinstance(result, dict) else None,
            "verdict": result.get("verdict") if isinstance(result, dict) else None,
            "files_scanned": result.get("files_scanned") if isinstance(result, dict) else None,
            "findings_count": len(findings),
        })

    available = sum(1 for c in checks if c.get("available"))
    return {
        "repo": str(repo),
        "ecosystem_tools_available": available,
        "checks": checks,
        "note": ("Factory dogfoods its own ecosystem when tools are present; "
                 "internal brakes remain the zero-dependency fallback."),
    }


@dataclass
class _FileDiff:
    path: str
    deleted: bool = False
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


_CONTRACT_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(requires|ensures|precondition|postcondition)\b\s*[:{]",
    re.IGNORECASE,
)
_CONTRACT_HEADING = re.compile(
    r"^\s*#{1,6}\s*(requires|ensures|assumptions)\b",
    re.IGNORECASE,
)
_DECORATOR = re.compile(r"^\s*@(?:\w+\.)?(requires|ensures|contract)\b")
_ASSERT_LINE = re.compile(
    r"^\s*(assert\b|self\.assert\w*\(|assert_\w+\(|expect\(|.*\.should\b)"
)
_SKIP_MARKER = re.compile(
    r"(pytest\.mark\.(skip|xfail)|@unittest\.skip|@pytest\.mark\.skip|"
    r"\b(it|test|describe)\.skip\(|\bxit\(|\bxdescribe\(|@Ignore\b|"
    r"\[Ignore\]|t\.Skip\()"
)
_PROOF_HEADING = re.compile(r"^\s*#{1,6}\s*.*\b(proof|evidence)\b", re.IGNORECASE)
_THRESHOLD = re.compile(
    r"(fail[-_ ]?under|coverage[-_ ]?min|coverage|fail_under|"
    r"cov[-_ ]?fail[-_ ]?under|minimum[-_ ]?coverage|threshold)"
    r"\D{0,20}?(\d+(?:\.\d+)?)\s*%?",
    re.IGNORECASE,
)
_TEST_PATH = re.compile(
    r"(^|/)(tests?|spec|__tests__)/|(^|/)(test_[^/]+|[^/]+_test\.[^/]+|"
    r"[^/]+\.(test|spec)\.[^/]+)$",
    re.IGNORECASE,
)
_EVIDENCE_PATH = re.compile(
    r"(^|/)(PROOF|EVIDENCE)(\.md)?$|proofs?/|specs?/",
    re.IGNORECASE,
)


def _is_contract_file(path: str) -> bool:
    lower = path.lower()
    return (
        lower.endswith(".md")
        and ("contract" in lower or "spec" in lower or "proof" in lower or "evidence" in lower)
    ) or lower.endswith((".rt", ".antt"))


def _parse_diff(diff_text: str) -> list[_FileDiff]:
    files: list[_FileDiff] = []
    current: _FileDiff | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", raw)
            path = m.group(2) if m else raw.split()[-1]
            current = _FileDiff(path=path)
            files.append(current)
            continue
        if current is None:
            continue
        if raw.startswith("deleted file mode"):
            current.deleted = True
        elif raw.startswith("+++ ") or raw.startswith("--- "):
            if raw.startswith("+++ /dev/null"):
                current.deleted = True
            continue
        elif raw.startswith("+"):
            current.added.append(raw[1:])
        elif raw.startswith("-"):
            current.removed.append(raw[1:])
    return files


def _internal_review_diff(diff_text: str) -> list[dict[str, str]]:
    """Zero-dependency diff-weakening scanner matching rattle-kit review rules."""
    findings: list[dict[str, str]] = []
    for fd in _parse_diff(diff_text):
        path = fd.path

        if fd.deleted and _TEST_PATH.search(path):
            findings.append({
                "category": "deleted-test-file",
                "file": path,
                "detail": "Test file deleted in this diff.",
                "line": "",
            })
        if fd.deleted and _EVIDENCE_PATH.search(path):
            findings.append({
                "category": "removed-evidence",
                "file": path,
                "detail": "Proof/evidence file deleted in this diff.",
                "line": "",
            })

        added_contract = any(
            _CONTRACT_LINE.search(line) or _CONTRACT_HEADING.search(line)
            for line in fd.added
        )
        for line in fd.removed:
            if _is_contract_file(path) and (
                _CONTRACT_LINE.search(line) or _CONTRACT_HEADING.search(line)
            ):
                kind = "contract-changed" if added_contract else "contract-removed"
                findings.append({
                    "category": kind,
                    "file": path,
                    "detail": (
                        "Requires/Ensures contract line removed or changed; "
                        "confirm it was not weakened to make code pass."
                    ),
                    "line": line.strip(),
                })
            elif _DECORATOR.search(line):
                findings.append({
                    "category": "contract-decorator-removed",
                    "file": path,
                    "detail": "@requires/@ensures decorator removed.",
                    "line": line.strip(),
                })
            elif _PROOF_HEADING.search(line):
                findings.append({
                    "category": "removed-evidence",
                    "file": path,
                    "detail": "PROOF/EVIDENCE section heading removed.",
                    "line": line.strip(),
                })
            elif _ASSERT_LINE.search(line) and (
                _TEST_PATH.search(path) or path.endswith(".py")
            ):
                findings.append({
                    "category": "assert-removed",
                    "file": path,
                    "detail": "Assertion removed; the test now checks less.",
                    "line": line.strip(),
                })

        for line in fd.added:
            if _SKIP_MARKER.search(line):
                findings.append({
                    "category": "skip-added",
                    "file": path,
                    "detail": (
                        "Skip/xfail marker added; a failing case was silenced "
                        "instead of fixed."
                    ),
                    "line": line.strip(),
                })

        removed_thresholds: dict[str, float] = {}
        for line in fd.removed:
            m = _THRESHOLD.search(line)
            if m:
                removed_thresholds[m.group(1).lower().replace(" ", "-")] = float(m.group(2))
        for line in fd.added:
            m = _THRESHOLD.search(line)
            if m:
                key = m.group(1).lower().replace(" ", "-")
                new_val = float(m.group(2))
                old_val = removed_thresholds.get(key)
                if old_val is not None and new_val < old_val:
                    findings.append({
                        "category": "threshold-lowered",
                        "file": path,
                        "detail": f"{key} lowered from {old_val:g} to {new_val:g}.",
                        "line": line.strip(),
                    })
    return findings


def review_diff_weakening(
    diff_text: str,
    cwd: Path | None = None,
    *,
    allow_reason: str = "",
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Scan a unified diff for contract/test/threshold weakening.

    Delegates to ``rattle-kit review --diff-file <tmp> --json`` when available
    and ``force_fallback`` is False, otherwise uses the internal stdlib scanner.
    """
    reason = allow_reason.strip()
    if not diff_text.strip():
        return {
            "tool": "rattle-kit review",
            "source": "noop",
            "ok": True,
            "allowed": False,
            "allow_reason": reason or None,
            "findings": [],
        }

    fallback_error = ""
    if not force_fallback:
        resolved = _tool_command("rattle-kit")
        if resolved is not None:
            command, env = resolved
            try:
                with tempfile.TemporaryDirectory(prefix="sf-review-") as tmp:
                    tmp_dir = Path(tmp)
                    diff_path = tmp_dir / "change.diff"
                    diff_path.write_text(diff_text, encoding="utf-8")
                    args = ["review", "--diff-file", str(diff_path), "--json"]
                    if reason:
                        reason_path = tmp_dir / "allow.txt"
                        reason_path.write_text(reason, encoding="utf-8")
                        args.extend(["--allow", str(reason_path)])
                    proc = subprocess.run(
                        command + args,
                        cwd=str(Path(cwd).resolve()) if cwd is not None else None,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                if proc.returncode in (0, 1) and proc.stdout.strip():
                    payload = json.loads(proc.stdout)
                    if isinstance(payload, dict) and isinstance(payload.get("findings"), list):
                        findings = [
                            {
                                "category": str(f.get("category", "")),
                                "file": str(f.get("file", "")),
                                "detail": str(f.get("detail", "")),
                                "line": str(f.get("line", "")),
                            }
                            for f in payload["findings"]
                            if isinstance(f, dict)
                        ]
                        allowed = bool(payload.get("allowed", False)) or bool(reason)
                        ok = bool(payload.get("ok", len(findings) == 0)) or bool(reason)
                        return {
                            "tool": "rattle-kit review",
                            "source": "rattle-kit",
                            "ok": ok,
                            "allowed": allowed,
                            "allow_reason": payload.get("allow_reason") or (reason or None),
                            "findings": findings,
                        }
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
                fallback_error = str(exc)

    findings = _internal_review_diff(diff_text)
    result: dict[str, Any] = {
        "tool": "rattle-kit review",
        "source": "internal-fallback",
        "ok": len(findings) == 0 or bool(reason),
        "allowed": bool(reason),
        "allow_reason": reason or None,
        "findings": findings,
    }
    if fallback_error:
        result["fallback_reason"] = fallback_error
    return result


def format_weakening_findings(review: dict[str, Any]) -> list[str]:
    """Format diff-weakening findings into concise gate-ready diagnostic lines."""
    lines: list[str] = []
    for finding in review.get("findings") or []:
        if not isinstance(finding, dict):
            continue
        category = str(finding.get("category", "")).strip()
        file_path = str(finding.get("file", "")).strip()
        detail = str(finding.get("detail", "")).strip()
        snippet = str(finding.get("line", "")).strip()
        base = f"[{category}] {file_path}: {detail}"
        lines.append(f"{base} ({snippet})" if snippet else base)
    return lines


@dataclass(frozen=True)
class _UnslopRule:
    code: str
    category: str
    pattern: re.Pattern[str]
    message: str
    fix: str
    skip_comment_lines: bool = False


_UNSLOP_TEXT_SUFFIXES: frozenset[str] = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".md", ".txt", ".html", ".htm",
    ".css", ".rs", ".go", ".java", ".rb", ".php", ".rt",
})
_UNSLOP_CODE_SUFFIXES: frozenset[str] = frozenset({
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".rb", ".php", ".rt",
})
_UNSLOP_IGNORED_DIRS: frozenset[str] = frozenset({
    ".git", ".factory", "node_modules", "__pycache__", "tests",
    ".venv", "venv", "dist", "build", ".pytest_cache",
})


def _compile_unslop(
    code: str,
    category: str,
    pattern: str,
    message: str,
    fix: str,
    *,
    flags: int = re.IGNORECASE | re.MULTILINE,
    skip_comment_lines: bool = False,
) -> _UnslopRule:
    return _UnslopRule(
        code=code,
        category=category,
        pattern=re.compile(pattern, flags),
        message=message,
        fix=fix,
        skip_comment_lines=skip_comment_lines,
    )


_UNSLOP_FALLBACK_RULES: tuple[_UnslopRule, ...] = (
    # Code slop rules (unslop-ignore)
    _compile_unslop("US101", "code", r"except\s+Exception(?:\s+as\s+\w+)?\s*:\s*\n\s*pass\b", "Silent except Exception: pass", "Handle the specific exception or let it propagate."),
    _compile_unslop("US101B", "code", r"^\s*except\s*:", "Bare except clause", "Catch a specific exception type instead of bare except.", flags=re.MULTILINE),
    _compile_unslop("US102", "code", r"(?:#|//|/\*)\s*(?:TODO|FIXME|XXX)\b", "TODO/FIXME shipped in code", "Finish the work or track it in an issue."),
    _compile_unslop("US105", "code", r"\bconsole\.log\s*\(", "Debug console.log shipped", "Remove debug logging or use a structured logger."),
    _compile_unslop("US108", "code", r"\bcatch\s*\(\s*\w*\s*\)\s*\{\s*\}", "Empty catch block", "Handle or rethrow the error."),
    _compile_unslop("US109", "code", r"(?::\s*any\b|\bas\s+any\b|[<,]\s*any\s*>|\bany\s*\[\s*\])", "TypeScript any escape hatch", "Use a concrete type or unknown with narrowing.", flags=re.MULTILINE, skip_comment_lines=True),
    _compile_unslop("US110", "code", r"@ts-(?:ignore|nocheck)\b", "TypeScript check suppressed", "Fix the type error instead of suppressing it."),
    _compile_unslop("US111", "code", r"\beslint-disable(?:-next-line|-line)?\b", "Linter rule suppressed", "Fix the violation instead of disabling eslint."),
    # Prose AI tells (unslop-ignore)
    _compile_unslop("US001", "prose", r"\bdelve(?:\s+into)?\b", "AI-tell phrasing: delve", "Use a direct verb like inspect or read."),
    _compile_unslop("US002", "prose", r"\bin today's (?:fast-paced|digital|modern) (?:world|landscape)\b|\bfast-paced\s+landscape\b", "Filler opener cliche", "Lead directly with the concrete claim."),
    _compile_unslop("US003", "prose", r"\b(?:it's|it is) important to note\b", "Hedge filler", "State the fact directly."),
    _compile_unslop("US005", "prose", r"\bleverag(?:e|ing)\b", "Corporate verb: leverage", "Say use."),
    _compile_unslop("US006", "prose", r"\bseamless(?:ly)?\b", "Empty adjective: seamless", "Describe the concrete behavior."),
    _compile_unslop("US007", "prose", r"\bcutting-edge\b|\bstate-of-the-art\b", "Empty superlative", "Give a concrete measurement instead."),
    _compile_unslop("US008", "prose", r"\bgame-changer\b|\brevolutioniz", "Hype phrasing", "Show the concrete before/after."),
    _compile_unslop("US013", "prose", r"\bin conclusion\b|\bto summarize\b", "Essay closer cliche", "End on the last substantive point."),
    _compile_unslop("US016", "prose", r"\btapestry\b", "AI-tell metaphor: tapestry", "Name the actual components and how they connect."),
    _compile_unslop("US017", "prose", r"\b(?:(?:digital|evolving|ever-changing|changing|shifting|competitive|modern|tech|technology|business|industry|regulatory|threat|ai|software|security|media|startup|market)\s+landscape|landscape\s+of)\b", "Landscape metaphor cliche", "Name the market or domain directly."),
    # UI copy filler tells (unslop-ignore)
    _compile_unslop("US201", "ui", r"\bGet Started(?:\s+Today)?\b", "Generic CTA copy", "Name the specific user action."),
    _compile_unslop("US202", "ui", r"\bWelcome to\b", "Generic Welcome-to hero", "Lead with what the product does."),
    _compile_unslop("US203", "ui", r"\b(?:Supercharge|Turbocharge)\b", "Hype UI verb", "State the measured benefit."),
    _compile_unslop("US204", "ui", r"\bAll-in-one\b", "Vague All-in-one claim", "List the specific capabilities."),
    _compile_unslop("US205", "ui", r"✨|🚀|💡", "Decorative AI emoji", "Use a real icon or plain text."),
    _compile_unslop("US206", "ui", r"\bLorem ipsum\b", "Placeholder Lorem ipsum copy", "Replace placeholder text with real copy."),
)


_UNSLOP_MAX_SCORE = 100
_UNSLOP_PENALTY_PER_FINDING = 4
_UNSLOP_CLEAN_THRESHOLD = 90
_UNSLOP_SLOPPY_THRESHOLD = 60
_UNSLOP_TIMEOUT_S = 120


def _unslop_verdict(score: int) -> str:
    if score >= _UNSLOP_CLEAN_THRESHOLD:
        return "clean"
    if score >= _UNSLOP_SLOPPY_THRESHOLD:
        return "sloppy"
    return "slop"


def _materialize_diff_added(diff_text: str, dest_dir: Path) -> int:
    """Extract added lines from non-deleted diff entries into dest_dir."""
    root = dest_dir.resolve()
    grouped: dict[str, list[str]] = {}
    for fd in _parse_diff(diff_text):
        if fd.deleted or not fd.added:
            continue
        rel = fd.path.replace("\\", "/").lstrip("/")
        if not rel or ".." in Path(rel).parts:
            continue
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            continue
        grouped.setdefault(rel, []).extend(fd.added)
    for rel, lines in grouped.items():
        target = (root / rel).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(grouped)


def _internal_unslop_scan(scan_path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Zero-dependency stdlib anti-slop scanner across code, prose, and UI."""
    if not scan_path.exists():
        return 0, []

    if scan_path.is_file():
        targets: list[tuple[Path, str]] = [(scan_path, scan_path.name)]
    else:
        targets = []
        for path in sorted(scan_path.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _UNSLOP_TEXT_SUFFIXES:
                continue
            rel = path.relative_to(scan_path)
            if _UNSLOP_IGNORED_DIRS & set(rel.parts):
                continue
            targets.append((path, rel.as_posix()))

    files_scanned = 0
    findings: list[dict[str, Any]] = []
    for file_path, display_name in targets:
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        files_scanned += 1
        lines = text.splitlines()
        suffix = file_path.suffix.lower()
        for rule in _UNSLOP_FALLBACK_RULES:
            if rule.category == "code" and suffix and suffix not in _UNSLOP_CODE_SUFFIXES:
                continue
            for match in rule.pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                source_line = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
                if '"US' in source_line or "unslop-ignore" in source_line:
                    continue
                if rule.skip_comment_lines and source_line.lstrip().startswith(("#", "//", "/*", "*")):
                    continue
                findings.append({
                    "code": rule.code,
                    "category": rule.category,
                    "file": display_name,
                    "line": line_no,
                    "message": rule.message,
                    "fix": rule.fix,
                })

    findings.sort(key=lambda f: (f["file"], f["line"], f["code"]))
    return files_scanned, findings


def _run_external_unslop(scan_path: Path) -> tuple[dict[str, Any] | None, str]:
    """Invoke rattle-unslop CLI in JSON mode if available."""
    resolved = _tool_command("rattle-unslop")
    if resolved is None:
        return None, ""
    command, env = resolved
    if scan_path.is_file():
        cwd = scan_path.parent
        arg = scan_path.name
    else:
        cwd = scan_path
        arg = "."
    try:
        proc = subprocess.run(
            command + [arg, "--json"],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=_UNSLOP_TIMEOUT_S,
        )
        if proc.returncode in (0, 1) and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            if isinstance(payload, dict) and isinstance(payload.get("findings"), list):
                findings = [
                    {
                        "code": str(f.get("code", "")),
                        "category": str(f.get("category", "")),
                        "file": str(f.get("file", "")),
                        "line": int(f.get("line", 0) or 0),
                        "message": str(f.get("message", "")),
                        "fix": str(f.get("fix", "")),
                    }
                    for f in payload["findings"]
                    if isinstance(f, dict)
                ]
                score = int(
                    payload.get(
                        "score",
                        max(0, _UNSLOP_MAX_SCORE - _UNSLOP_PENALTY_PER_FINDING * len(findings)),
                    )
                )
                verdict = str(payload.get("verdict") or _unslop_verdict(score))
                files_scanned = int(payload.get("files_scanned", 0))
                return {
                    "files_scanned": files_scanned,
                    "score": score,
                    "verdict": verdict,
                    "findings": findings,
                }, ""
        return None, f"rattle-unslop exited {proc.returncode}"
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
        return None, str(exc)


def run_unslop_scan(
    target: Path | str,
    *,
    diff_text: str = "",
    min_score: int = 80,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Scan a directory/file or diff-added lines for code, prose, and UI slop.

    Optional-first: delegates to ``rattle-unslop`` (PATH binary or sibling
    checkout ``~/workspace/rattle-unslop``) unless ``force_fallback`` is True;
    otherwise uses the zero-dependency internal stdlib fallback.
    """
    threshold = int(min_score)

    def _scan_path(scan_path: Path) -> dict[str, Any]:
        fallback_error = ""
        if not force_fallback:
            ext_res, fallback_error = _run_external_unslop(scan_path)
            if ext_res is not None:
                score = ext_res["score"]
                findings = ext_res["findings"]
                return {
                    "tool": "rattle-unslop",
                    "source": "rattle-unslop",
                    "ok": score >= threshold,
                    "score": score,
                    "min_score": threshold,
                    "verdict": ext_res["verdict"],
                    "files_scanned": ext_res["files_scanned"],
                    "findings_count": len(findings),
                    "findings": findings,
                }

        files_scanned, findings = _internal_unslop_scan(scan_path)
        score = max(0, _UNSLOP_MAX_SCORE - _UNSLOP_PENALTY_PER_FINDING * len(findings))
        verdict = _unslop_verdict(score)
        result: dict[str, Any] = {
            "tool": "rattle-unslop",
            "source": "internal-fallback",
            "ok": score >= threshold,
            "score": score,
            "min_score": threshold,
            "verdict": verdict,
            "files_scanned": files_scanned,
            "findings_count": len(findings),
            "findings": findings,
        }
        if fallback_error:
            result["fallback_reason"] = fallback_error
        return result

    if diff_text.strip():
        with tempfile.TemporaryDirectory(prefix="sf-unslop-") as tmp:
            tmp_dir = Path(tmp)
            written = _materialize_diff_added(diff_text, tmp_dir)
            if written == 0:
                return {
                    "tool": "rattle-unslop",
                    "source": "noop",
                    "ok": True,
                    "score": 100,
                    "min_score": threshold,
                    "verdict": "clean",
                    "files_scanned": 0,
                    "findings_count": 0,
                    "findings": [],
                }
            return _scan_path(tmp_dir)

    scan_path = Path(target).resolve()
    if not scan_path.exists():
        return {
            "tool": "rattle-unslop",
            "source": "noop",
            "ok": True,
            "score": 100,
            "min_score": threshold,
            "verdict": "clean",
            "files_scanned": 0,
            "findings_count": 0,
            "findings": [],
        }
    return _scan_path(scan_path)


def format_unslop_findings(report: dict[str, Any], limit: int = 15) -> list[str]:
    """Format anti-slop findings into concise gate-ready diagnostic lines."""
    lines: list[str] = []
    findings = report.get("findings") or []
    for finding in findings[: max(0, limit)]:
        if not isinstance(finding, dict):
            continue
        code = str(finding.get("code", "")).strip()
        category = str(finding.get("category", "")).strip()
        file_path = str(finding.get("file", "")).strip()
        line_no = finding.get("line", 0)
        message = str(finding.get("message", "")).strip()
        fix = str(finding.get("fix", "")).strip()
        loc = f"{file_path}:{line_no}" if line_no else file_path
        tag = f"[{code}/{category}]" if category else f"[{code}]"
        base = f"{tag} {loc}: {message}"
        lines.append(f"{base} -> {fix}" if fix else base)
    return lines
