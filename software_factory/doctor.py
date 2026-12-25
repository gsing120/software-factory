"""Repository readiness audit (``sf doctor``) scored 0-100."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bans import load_ban_rules, parse_rules_toml, self_test_rules
from .config import FactoryConfig, parse_factory_toml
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
    determinism: DeterminismReport | None = None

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
        if self.determinism is not None:
            data["determinism"] = self.determinism.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class DeterminismReport:
    """How much of this repository's rules a machine decides, scored separately from readiness."""

    score: int
    max_score: int
    checks: tuple[CheckResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "max_score": self.max_score, "checks": [c.to_dict() for c in self.checks]}


_CHECKERS = frozenset({
    "ruff", "flake8", "pylint", "mypy", "pyright", "basedpyright", "pytype", "pyre", "eslint", "biome", "tsc",
    "golangci-lint", "shellcheck",
})


def _is_checker(words: list[str]) -> bool:
    head = Path(words[0]).name
    if head in ("python", "python3") and "-m" in words:
        rest = words[words.index("-m") + 1:]
        if rest[:2] == ["software_factory", "check"]:
            return True
        return bool(rest) and rest[0] in _CHECKERS
    if head == "sf":
        return words[1:2] == ["check"]
    if head == "npx":
        return bool(words[1:]) and words[1] in _CHECKERS
    if head == "cargo":
        return words[1:2] in (["clippy"], ["check"])
    if head == "go":
        return words[1:2] == ["vet"]
    return head in _CHECKERS


def gate_is_a_checker(command: str) -> bool:
    """A lint or type gate counts only if every part of it can actually fail on bad code."""
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if not words or any(w in ("||", ";", "|") or w.endswith(";") for w in words):
        return False
    parts: list[list[str]] = [[]]
    for word in words:
        if word == "&&":
            parts.append([])
        else:
            parts[-1].append(word)
    return all(part and _is_checker(part) for part in parts)


def _det(name: str, points: int, maximum: int, detail: str, fix: str) -> CheckResult:
    return CheckResult(name, points == maximum, points, maximum, detail, "" if points == maximum else fix)


def _policy_problems(root: Path, config: FactoryConfig) -> list[str]:
    from .memory_audit import MEMORY_FILE, parse_memory_toml
    from .ratchets import RATCHETS_FILE, parse_baselines

    problems: list[str] = []
    for name, parse in (("factory.toml", parse_factory_toml), (config.gates.rules_file, parse_rules_toml),
                        (MEMORY_FILE, parse_memory_toml), (RATCHETS_FILE, parse_baselines)):
        path = root / name
        if path.is_file():
            try:
                parse(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                problems.append(f"{name}: {exc}")
    return problems


def audit_determinism(repo_root: Path, config: FactoryConfig | None = None) -> DeterminismReport:
    """Empty gates and unenforced rules score nothing, whatever the readiness score says."""
    from .check import run_check, runs_composite_check
    from .findings import EXIT_CRASH
    from .ids import REGISTRY, self_probe
    from .memory_audit import audit
    from .ratchets import RATCHETS_FILE, parse_baselines

    root = Path(repo_root).resolve()
    cfg = config if config is not None else FactoryConfig.load(repo_root=root, strict=False)
    checks: list[CheckResult] = []
    for name, command, leaf in (("lint_gate_set", cfg.gates.lint_cmd, "lint"),
                                ("type_gate_set", cfg.gates.typecheck_cmd, "types")):
        command = command.strip()
        ok = gate_is_a_checker(command) and not runs_composite_check(command)
        detail = command if ok else (f"not a checker: {command}" if command else "not set")
        checks.append(_det(name, 15 if ok else 0, 15, detail,
                           f"Set it to `python3 -m software_factory check {leaf}` or a real checker."))

    try:
        report = run_check(root, scope="lint")
        ran = report.exit_code != EXIT_CRASH and bool(report.base_sha)
        detail = f"verdict {report.verdict.value}" if ran else "NOT_RUN: no base commit or a checker crashed"
    except (OSError, ValueError) as exc:
        ran, detail = False, f"NOT_RUN: {exc}"
    checks.append(_det("check_runs", 10 if ran else 0, 10, detail, "Run `sf check lint` and repair what stops it."))

    problems = _policy_problems(root, cfg)
    checks.append(_det("policy_strict", 0 if problems else 10, 10,
                       problems[0] if problems else "policy files parse strictly", "Fix the named setting."))
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD"],
                          capture_output=True, check=False)
    checks.append(_det("policy_snapshot", 10 if head.returncode == 0 else 0, 10,
                       "a commit to judge policy from" if head.returncode == 0 else "no commit yet",
                       "Make an initial commit."))
    signed = bool(os.environ.get("SF_RECEIPT_KEY"))
    checks.append(_det("signing_key", 5 if signed else 0, 5,
                       "receipts can be signed" if signed else "receipts are digests only",
                       "Set SF_RECEIPT_KEY where receipts are produced."))
    try:
        bps = audit(root).score["determinism_bps"]
        detail = f"{bps} bps of enforceable rules are machine checked"
    except (OSError, ValueError) as exc:
        bps, detail = 0, f"NOT_RUN: {exc}"
    checks.append(_det("memory_audit", 20 * bps // 10000, 20, detail, "See `sf memory suggest`."))
    ratchets = root / RATCHETS_FILE
    try:
        held = ratchets.is_file() and "memory_prose_only" in parse_baselines(ratchets.read_text(encoding="utf-8"))
    except ValueError:
        held = False
    checks.append(_det("prose_ratchet", 5 if held else 0, 5,
                       "prose-only rules are ratcheted" if held else "no memory_prose_only baseline",
                       f"Add memory_prose_only to {RATCHETS_FILE}."))
    typed = not self_probe() and len(REGISTRY) >= 5
    checks.append(_det("type_brands", 10 if typed else 0, 10,
                       f"{len(REGISTRY)} validating types" if typed else "the type registry probe failed",
                       "Run `sf check types`."))
    return DeterminismReport(sum(c.points for c in checks), sum(c.max_points for c in checks), tuple(checks))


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


def audit_repo(repo_root: Path, config: FactoryConfig | None = None, *, determinism: bool = False) -> DoctorReport:
    root = Path(repo_root).resolve()
    cfg = config if config is not None else FactoryConfig.load(repo_root=root, strict=False)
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
        except (OSError, ValueError) as exc:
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
        determinism=audit_determinism(root, cfg) if determinism else None,
    )
