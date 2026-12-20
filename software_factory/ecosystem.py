"""Dogfood adapter: the factory calls its own Rattle ecosystem tools.

Optional-first: if rattle-kit / skill-scan / agentmd-lint are installed
(or present as sibling checkouts), the factory delegates contract lint,
skill safety, and AGENTS.md lint to them instead of its narrower internal
checks. Zero-dependency fallback keeps the factory working alone.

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
