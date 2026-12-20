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
import shutil
import subprocess
import sys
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
