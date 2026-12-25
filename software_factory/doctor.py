"""Repository readiness audit (``sf doctor``) scored 0-100."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bans import load_ban_rules, self_test_rules
from .config import FactoryConfig
from .runners import resolve_agy_bin
from .spine import audit_spine, has_icm_spine


@dataclass
class CheckResult:
    name: str
    passed: bool
    points: int
    max_points: int
    detail: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "points": self.points,
            "max_points": self.max_points,
            "detail": self.detail,
            "fix": self.fix,
        }


@dataclass
class DoctorReport:
    repo_root: str
    score: int
    max_score: int
    checks: list[CheckResult] = field(default_factory=list)
    spine_score: int | None = None
    spine_audit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "repo_root": self.repo_root,
            "score": self.score,
            "max_score": self.max_score,
            "checks": [c.to_dict() for c in self.checks],
        }
        if self.spine_score is not None:
            data["spine_score"] = self.spine_score
            data["spine_audit"] = self.spine_audit
        return data


def _detect_test_command(repo_root: Path) -> str:
    if (repo_root / "tests").is_dir() and any((repo_root / "tests").glob("test_*.py")):
        return "python3 -m unittest discover -s tests -v"
    if (repo_root / "pyproject.toml").is_file():
        return "python3 -m unittest discover -v"
    if (repo_root / "package.json").is_file():
        return "npm test"
    if (repo_root / "go.mod").is_file():
        return "go test ./..."
    if (repo_root / "Cargo.toml").is_file():
        return "cargo test"
    return ""


def audit_repo(repo_root: Path, config: FactoryConfig | None = None) -> DoctorReport:
    root = Path(repo_root).resolve()
    cfg = config if config is not None else FactoryConfig.load(repo_root=root)
    checks: list[CheckResult] = []

    # 1. Git repository (15 pts)
    is_git = (root / ".git").exists()
    if not is_git:
        res = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=str(root), capture_output=True, text=True)
        is_git = res.returncode == 0
    checks.append(
        CheckResult(
            name="git_repo",
            passed=is_git,
            points=15 if is_git else 0,
            max_points=15,
            detail="git repository detected" if is_git else "not a git repository",
            fix="" if is_git else "Run `git init` and create an initial commit.",
        )
    )

    # 2. AGENTS.md guidance layer (20 pts)
    agents_md = root / "AGENTS.md"
    if agents_md.is_file():
        line_count = len(agents_md.read_text(encoding="utf-8", errors="ignore").splitlines())
        concise = line_count <= 300
        checks.append(
            CheckResult(
                name="agents_md",
                passed=concise,
                points=20 if concise else 12,
                max_points=20,
                detail=f"AGENTS.md present ({line_count} lines)" if concise else f"AGENTS.md too long ({line_count} lines > 300)",
                fix="" if concise else "Trim AGENTS.md under 300 lines; move deep references into docs/.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="agents_md",
                passed=False,
                points=0,
                max_points=20,
                detail="AGENTS.md missing",
                fix="Run `sf init` to generate a command-first AGENTS.md.",
            )
        )

    # 3. factory.toml config (15 pts)
    has_cfg = (root / "factory.toml").is_file()
    checks.append(
        CheckResult(
            name="factory_toml",
            passed=has_cfg,
            points=15 if has_cfg else 0,
            max_points=15,
            detail="factory.toml present" if has_cfg else "factory.toml missing",
            fix="" if has_cfg else "Run `sf init` to create factory.toml.",
        )
    )

    # 4. Deterministic test gate (20 pts)
    test_cmd = cfg.gates.test_cmd.strip() or _detect_test_command(root)
    has_tests = bool(test_cmd)
    checks.append(
        CheckResult(
            name="test_gate",
            passed=has_tests,
            points=20 if has_tests else 0,
            max_points=20,
            detail=f"test command configured: `{test_cmd}`" if has_tests else "no test command detected",
            fix="" if has_tests else "Add tests and set `[gates].test_cmd` in factory.toml.",
        )
    )

    # 5. .gitignore excludes .factory/worktrees (10 pts)
    gitignore = root / ".gitignore"
    ignores_factory = False
    if gitignore.is_file():
        gi_text = gitignore.read_text(encoding="utf-8", errors="ignore")
        ignores_factory = ".factory" in gi_text
    checks.append(
        CheckResult(
            name="gitignore_factory",
            passed=ignores_factory,
            points=10 if ignores_factory else 0,
            max_points=10,
            detail=".gitignore excludes .factory runtime files" if ignores_factory else ".gitignore does not ignore .factory/",
            fix="" if ignores_factory else "Add `.factory/worktrees/` and `.factory/state.json` to .gitignore.",
        )
    )

    # 6. Agent runner availability (10 pts)
    if cfg.runner == "mock":
        runner_ok, runner_detail = True, "mock runner enabled"
    elif cfg.runner == "cmd":
        runner_ok = bool(cfg.cmd_template.strip())
        runner_detail = "command template configured" if runner_ok else "cmd_template is empty"
    else:
        agy_path = resolve_agy_bin(cfg.agy_bin)
        runner_ok = agy_path is not None
        runner_detail = f"agy CLI found at {agy_path}" if runner_ok else "agy CLI not found on PATH"
    checks.append(
        CheckResult(
            name="runner_available",
            passed=runner_ok,
            points=10 if runner_ok else 0,
            max_points=10,
            detail=runner_detail,
            fix="" if runner_ok else "Install `agy` or set `runner = \"cmd\"` / `\"mock\"` in factory.toml.",
        )
    )

    # 7. GitHub CLI (optional PR/issue intake) (5 pts)
    gh_path = shutil.which("gh")
    checks.append(
        CheckResult(
            name="github_cli",
            passed=gh_path is not None,
            points=5 if gh_path else 0,
            max_points=5,
            detail="gh CLI available for issue intake & draft PRs" if gh_path else "gh CLI not found (optional)",
            fix="" if gh_path else "Install GitHub CLI (`gh`) for issue intake and PR handoff.",
        )
    )

    # 8. Active Ban Guard & self-tested rules (5 pts)
    if cfg.gates.ban_guard:
        try:
            loaded_rules = load_ban_rules(
                root,
                packs=cfg.gates.ban_packs,
                rules_file=cfg.gates.rules_file,
            )
            rule_errors = self_test_rules(loaded_rules)
            ban_ok = len(loaded_rules) > 0 and len(rule_errors) == 0
            ban_detail = (
                f"ban_guard active ({len(loaded_rules)} self-tested rule(s))"
                if ban_ok
                else f"ban_guard rule self-test failed: {rule_errors[0] if rule_errors else 'no rules'}"
            )
            ban_fix = "" if ban_ok else "Run `sf rules test` and fix failing rule patterns."
        except (OSError, ValueError, re.error) as exc:
            ban_ok = False
            ban_detail = f"failed loading ban rules: {exc}"
            ban_fix = "Run `sf rules init` to generate a valid .factory/rules.toml."
    else:
        ban_ok = False
        ban_detail = "ban_guard disabled in factory.toml"
        ban_fix = "Set `ban_guard = true` under `[gates]` in factory.toml."
    checks.append(
        CheckResult(
            name="ban_guard",
            passed=ban_ok,
            points=5 if ban_ok else 0,
            max_points=5,
            detail=ban_detail,
            fix=ban_fix,
        )
    )

    score = sum(c.points for c in checks)
    max_score = sum(c.max_points for c in checks)
    spine_score: int | None = None
    spine_dict: dict[str, Any] | None = None
    if has_icm_spine(root):
        s_report = audit_spine(root)
        spine_score = s_report.score
        spine_dict = s_report.to_dict()
    return DoctorReport(
        repo_root=str(root),
        score=score,
        max_score=max_score,
        checks=checks,
        spine_score=spine_score,
        spine_audit=spine_dict,
    )
