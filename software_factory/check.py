"""``sf check``: every brake, one run, one verdict, and no skip that counts as a pass."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .bans import (
    IGNORED_DIRS,
    BanRule,
    check_bans,
    parse_added_lines,
    parse_rules_toml,
    rules_from_text,
    self_test_rules,
)
from .config import ConfigError, FactoryConfig, parse_factory_toml
from .findings import (
    EXIT_CRASH,
    CheckResult,
    CheckState,
    Finding,
    Verdict,
    decide_verdict,
    exit_code,
)
from .gates import check_diff_weakening, check_rattle_contracts, run_gate
from .ids import HmacKey, key_text, self_probe
from .policy import (
    POLICY_FILES,
    PolicyError,
    PolicySnapshot,
    hardened_git,
    resolve_base,
    rules_change_is_append_only,
    snapshot_from_base,
    snapshot_from_worktree,
)
from .ratchets import RATCHETS_FILE, compare, measure, parse_baselines
from .worktree import new_file_chunk, sanitized_env

if TYPE_CHECKING:
    from .memory_audit import AuditReport

CHECK_SCHEMA = "sf-check/1"
RECEIPT_HINT = "digest only, not proof of origin"
DEPTH_VAR = "SF_CHECK_DEPTH"
_VOLATILE = ("generated_at", "duration_ms", "signed", "signature", "payload_sha256")
_SCOPE_TIERS: Mapping[str, tuple[str, ...]] = {"fast": ("fast",), "full": ("fast", "full")}
_LEAVES = ("lint", "types")
MEMORY_FILE = ".factory/memory.toml"
RULES_FILE = ".factory/rules.toml"

find_tool = shutil.which


@dataclass(frozen=True, slots=True)
class CheckSpec:
    name: str
    tier: str
    required: bool
    leaf: str
    run: Callable[["CheckContext"], CheckResult]


@dataclass(frozen=True, slots=True)
class CheckContext:
    repo: Path
    base_sha: str
    diff_text: str
    changed_paths: tuple[str, ...]
    policy: PolicySnapshot
    config: FactoryConfig
    timeout_s: int
    allow_policy_change: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CheckReport:
    scope: str
    checks: tuple[CheckResult, ...]
    base_sha: str
    head_sha: str
    dirty: bool
    tree_sha256: str
    policy_source: str
    policy_sha256: str
    policy_touched: tuple[str, ...]
    change_acknowledged: bool
    duration_ms: int
    crashed: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    changed_files: int = 0

    @property
    def verdict(self) -> Verdict:
        return decide_verdict(self.checks)

    @property
    def exit_code(self) -> int:
        return EXIT_CRASH if self.crashed else exit_code(self.verdict)

    @property
    def findings(self) -> tuple[Finding, ...]:
        return tuple(f for c in self.checks for f in c.findings)

    def counts(self) -> dict[str, int]:
        tally = {state.value: 0 for state in CheckState}
        for check in self.checks:
            tally[check.state.value] += 1
        return {**tally, "findings": len(self.findings)}

    def render_text(self) -> str:
        blocks = [finding.render("text") for finding in self.findings]
        for check in self.checks:
            tail = f" ({check.reason})" if check.reason else ""
            advisory = "" if check.required else " [advisory]"
            blocks.append(f"{check.state.value.upper():8s} {check.name}{advisory} {check.duration_ms}ms{tail}")
        blocks.extend(self.notes)
        blocks.append(f"verdict: {self.verdict.value} (scope {self.scope}, exit {self.exit_code})")
        return "\n".join(blocks)

    def render_github(self) -> str:
        lines = [finding.render("github") for finding in self.findings]
        lines.append(f"verdict: {self.verdict.value} (scope {self.scope}, exit {self.exit_code})")
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers

def _one_line(text: str, limit: int = 300) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _finding(rule_id: str, path: str, line: int, what: str, why: str, fix: str, severity: str = "error") -> Finding:
    return Finding(rule_id, path, line, _one_line(what), _one_line(why), _one_line(fix, 500), severity)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _result(name: str, findings: Sequence[Finding], *, output: str = "", command: str = "",
            tool: str = "sf", tool_version: str = "") -> CheckResult:
    """PASS unless a finding has error severity."""
    failed = any(f.severity == "error" for f in findings)
    state = CheckState.FAIL if failed else CheckState.PASS
    return CheckResult(name, state, True, 0, tuple(findings), "", command, tool, tool_version,
                       _sha(output) if output else "")


def _not_run(name: str, reason: str) -> CheckResult:
    return CheckResult(name, CheckState.NOT_RUN, True, 0, reason=reason)


def python_files(repo: Path) -> list[tuple[str, Path]]:
    """Walk the folder, so a file hidden from git by an ignore rule is still read."""
    found: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not (Path(root) / d / "pyvenv.cfg").exists())
        for name in sorted(files):
            if name.endswith(".py"):
                path = Path(root) / name
                found.append((path.relative_to(repo).as_posix(), path))
    return found


def _policy_in_force(ctx: CheckContext) -> PolicySnapshot:
    """The base snapshot, or the working tree when a person passed ``--allow-policy-change``."""
    return snapshot_from_worktree(ctx.repo) if ctx.allow_policy_change else ctx.policy


def _memory_report(ctx: CheckContext, *, probe: bool = False) -> AuditReport:
    from .memory_audit import audit

    report = audit(ctx.repo, _policy_in_force(ctx), probe=probe)
    if not ctx.allow_policy_change:
        return report
    kept = tuple(f for f in report.findings if f.rule_id != "SF-MEM-RULE-DROPPED")
    failed = any(f.severity == "error" for f in kept)
    verdict = Verdict.REJECTED if failed else Verdict.WIN if report.verdict is Verdict.REJECTED else report.verdict
    return replace(report, findings=kept, verdict=verdict)


# ---------------------------------------------------------------- checks

_PARSERS: Mapping[str, Callable[[str], object]] = {
    "factory.toml": parse_factory_toml,
    RULES_FILE: parse_rules_toml,
    RATCHETS_FILE: parse_baselines,
}


def _parse_errors(source: str, texts: Mapping[str, str | None]) -> list[Finding]:
    parsers = dict(_PARSERS)
    if texts.get(MEMORY_FILE) is not None:
        from .memory_audit import parse_memory_toml

        parsers[MEMORY_FILE] = parse_memory_toml
    findings: list[Finding] = []
    for path, parse in parsers.items():
        text = texts.get(path)
        if text is None:
            continue
        try:
            parse(text)
        except (ValueError, tomllib.TOMLDecodeError) as exc:
            findings.append(_finding(
                "SF-POLICY", path, 1, f"the {source} copy of {path} does not load: {exc}",
                "a policy file that is read loosely can silently switch a brake off",
                f"edit `{path}` so it loads, then run `sf check`",
            ))
    return findings


def _check_policy(ctx: CheckContext) -> CheckResult:
    base_texts = {path: ctx.policy.text(path) for path in (*_PARSERS, MEMORY_FILE)}
    findings = _parse_errors("base", base_texts)
    touched = ctx.policy.touched(ctx.repo)
    here: dict[str, str | None] = {}
    for path in (*_PARSERS, MEMORY_FILE):
        if path in touched and (ctx.repo / path).is_file():
            here[path] = (ctx.repo / path).read_text(encoding="utf-8", errors="replace")
    findings += _parse_errors("working tree", here)
    if not ctx.allow_policy_change:
        for path in touched:
            appended = path == RULES_FILE and here.get(path) is not None and rules_change_is_append_only(
                ctx.policy.text(path) or "", here[path] or "")
            if appended:
                continue
            findings.append(_finding(
                "SF-POLICY-TOUCHED", path, 1, f"{path} differs from the base commit",
                "the code being judged must not be able to edit what judges it",
                f"revert with `git checkout {ctx.base_sha[:12]} -- {path}`, or have a person pass `--allow-policy-change`",
            ))
    return _result("policy", findings, output="\n".join(touched))


_SHELL_BREAKS = frozenset({"&&", "||", ";", "|", "&", "(", ")", ";;"})
_VALUE_OPTIONS = frozenset({"--repo", "--base", "--only", "--skip", "--format", "--out", "--receipt", "--timeout"})


def runs_composite_check(command: str) -> bool:
    """True when a gate command would start ``sf check`` itself (not a leaf)."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token in _SHELL_BREAKS:
            segments.append([])
        else:
            segments[-1].append(token)
    for words in segments:
        for i, word in enumerate(words):
            name = word.rsplit("/", 1)[-1]
            starts = name in ("sf", "software-factory", "software_factory", "software_factory.cli")
            if not starts or words[i + 1 : i + 2] != ["check"]:
                continue
            rest = words[i + 2 :]
            j, leaf = 0, ""
            while j < len(rest):
                if rest[j] in _VALUE_OPTIONS:
                    j += 2
                    continue
                if not rest[j].startswith("-"):
                    leaf = rest[j]
                    break
                j += 1
            if leaf not in _LEAVES:
                return True
    return False


def _gate_commands(config: FactoryConfig) -> list[tuple[str, str]]:
    gates = config.gates
    named = [("lint_cmd", gates.lint_cmd), ("typecheck_cmd", gates.typecheck_cmd), ("test_cmd", gates.test_cmd)]
    return named + [("extra_cmds", cmd) for cmd in gates.extra_cmds]


def _check_recursion(ctx: CheckContext) -> CheckResult:
    configs = [ctx.config]
    local = ctx.repo / "factory.toml"
    if local.is_file():
        try:
            configs.append(parse_factory_toml(local.read_text(encoding="utf-8")))
        except ValueError:
            ctx.notes.append("recursion: the working-tree factory.toml does not load; `policy` reports it")
    bad = sorted({(key, cmd) for cfg in configs for key, cmd in _gate_commands(cfg) if runs_composite_check(cmd)})
    findings = [
        _finding("SF-CHECK-RECURSION", "factory.toml", 1, f"{key} runs the whole of sf check: {cmd!r}",
                 "sf check runs the gates, so a gate that runs sf check never ends",
                 f"set {key} to `python3 -m software_factory check lint` or `python3 -m software_factory check types`")
        for key, cmd in bad
    ]
    return _result("recursion", findings)


def _check_syntax(ctx: CheckContext) -> CheckResult:
    findings: list[Finding] = []
    for rel, path in python_files(ctx.repo):
        try:
            ast.parse(path.read_bytes(), filename=rel)
        except (SyntaxError, ValueError) as exc:
            findings.append(_finding(
                "SF-SYNTAX", rel, getattr(exc, "lineno", None) or 1,
                f"file does not parse: {getattr(exc, 'msg', exc)}",
                "no lint, type check or test can see inside a file that does not parse",
                f"fix the syntax, then confirm with `python3 -m py_compile {rel}`",
            ))
    return _result("syntax", findings)


def _snapshot_rules(ctx: CheckContext) -> list[BanRule]:
    text = ctx.policy.text(ctx.config.gates.rules_file) or ""
    rules = rules_from_text(text, packs=ctx.config.gates.ban_packs)
    if ctx.allow_policy_change or RULES_FILE in ctx.policy.touched(ctx.repo):
        local = ctx.repo / ctx.config.gates.rules_file
        if local.is_file():
            mine = local.read_text(encoding="utf-8", errors="replace")
            try:
                if rules_change_is_append_only(text, mine):
                    known = {r.id for r in rules}
                    rules += [r for r in rules_from_text(mine, packs=()) if r.id not in known]
            except ValueError:
                ctx.notes.append("bans: the working-tree rules file does not load; `policy` reports it")
    return rules


def _check_bans(ctx: CheckContext) -> CheckResult:
    rules = _snapshot_rules(ctx)
    findings: list[Finding] = []
    for error in self_test_rules(rules):
        rule_id = error.split(":", 1)[0]
        findings.append(_finding(
            "SF-BAN-SELFTEST", ctx.config.gates.rules_file, 1, error,
            "a rule that fails its own samples is not doing what it says",
            f"repair the samples or pattern of `{rule_id}`, then run `sf rules test`",
        ))
    gate, report = check_bans(ctx.repo, ctx.diff_text, rules)
    for hit in report.violations:
        message = hit.message or f"rule {hit.rule_id} matched"
        findings.append(_finding(
            hit.rule_id, hit.file, hit.line, f"{hit.rule_id} matched" + (f": {hit.snippet}" if hit.snippet else ""),
            message, f"remove the matched construct, then run `sf check --only bans` ({_one_line(message, 120)})",
            "error" if hit.severity == "error" else "warning",
        ))
    if not gate.passed and not any(f.severity == "error" for f in findings):
        findings.append(_finding(
            "SF-BAN-RATCHET", ctx.config.gates.rules_file, 1, gate.output_tail.splitlines()[-1],
            "a repository-wide count went above its ceiling", "remove the new case and run `sf rules check`",
        ))
    return _result("bans", findings)


def _added_line_numbers(ctx: CheckContext) -> dict[str, set[int]]:
    return {path: set(lines) for path, lines in parse_added_lines(ctx.diff_text).items()}


def _check_ratchets(ctx: CheckContext) -> CheckResult:
    text = _policy_in_force(ctx).text(RATCHETS_FILE)
    lanes = measure(ctx.repo, lanes=True)
    if any(lanes.values()):
        ctx.notes.append("lanes (reported, never failed): " + " ".join(f"{k}={v}" for k, v in sorted(lanes.items()) if v))
    if text is None:
        return _result("ratchets", [])
    baselines = {name: m for name, m in parse_baselines(text).items() if name != "full_tests_ran"}
    head = measure(ctx.repo)
    if {"memory_prose_only", "memory_determinism_bps"} & set(baselines):
        score = _memory_report(ctx).score
        head.update(memory_prose_only=score["prose_only"], memory_determinism_bps=score["determinism_bps"])
    findings = compare(baselines, head, _added_line_numbers(ctx), repo=ctx.repo)
    return _result("ratchets", findings, output=json.dumps(head, sort_keys=True))


def _check_docs_sync(ctx: CheckContext) -> CheckResult:
    from .memory_audit import docs_findings

    return _result("docs-sync", docs_findings(ctx.repo, ctx.policy))


def _check_types_runtime(ctx: CheckContext) -> CheckResult:
    return _result("types-runtime", self_probe())


_TYPE_LINE = re.compile(r"^(?P<path>[^:\n]+):(?P<line>\d+):(?:\d+:)?\s*(?:error:|- error:)\s*(?P<msg>.+)$", re.M)


def _child_env() -> dict[str, str]:
    env = sanitized_env(dict(os.environ))
    env.pop("SF_RECEIPT_KEY", None)
    env[DEPTH_VAR] = "1"
    return env


def _check_types_static(ctx: CheckContext) -> CheckResult:
    mode = ctx.config.check.typecheck
    if mode == "off":
        return _not_run("types-static", '[check] typecheck = "off"')
    tool = next((name for name in ("mypy", "pyright") if find_tool(name)), "")
    if not tool:
        return _not_run("types-static", "mypy not installed, and no pyright either")
    configured = "[tool.mypy]" in (ctx.policy.text("pyproject.toml") or _read(ctx.repo / "pyproject.toml"))
    argv = [str(find_tool(tool))] + ([] if tool == "pyright" or configured else ["."])
    try:
        proc = subprocess.run(argv, cwd=ctx.repo, env=_child_env(), capture_output=True, text=True,
                              timeout=ctx.timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult("types-static", CheckState.ERROR, True, 0, reason=f"{tool} did not finish: {exc}")
    output = proc.stdout + proc.stderr
    findings = [
        _finding("SF-TYPES", m["path"].strip(), int(m["line"]), m["msg"],
                 "a type error is a mistake the checker can prove without running anything",
                 f"fix the type at that line, then run `{tool}`")
        for m in _TYPE_LINE.finditer(output)
    ][:200]
    if proc.returncode != 0 and not findings:
        findings = [_finding("SF-TYPES", "pyproject.toml", 1, f"{tool} exited {proc.returncode}: {output[-200:]}",
                             "the type checker did not report a clean run", f"run `{tool}` and fix what it prints")]
    return _result("types-static", findings, output=output, command=" ".join(argv), tool=tool)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _gate_messages(output: str) -> list[tuple[str, int, str]]:
    """``(path, line, message)`` for each ``- ...`` line a reused gate printed."""
    rows: list[tuple[str, int, str]] = []
    for text in (ln[2:] for ln in output.splitlines() if ln.startswith("- ")):
        located = re.match(r"^(?:\[[\w-]+\] )?(?P<path>[\w./-]+\.\w+)(?::(?P<line>\d+))?:\s*(?P<msg>.*)$", text)
        if located:
            rows.append((located["path"], int(located["line"] or 1), text))
        else:
            rows.append(("", 0, text))
    return rows


def _check_contracts(ctx: CheckContext) -> CheckResult:
    gate = check_rattle_contracts(ctx.repo, ctx.diff_text)
    messages = [] if gate.passed else _gate_messages(gate.output_tail)
    findings = [
        _finding("SF-CONTRACT", path or "contracts", line, msg,
                 "a contract that is missing, empty or weakened no longer says what the code must do",
                 "restore the clause in `contracts/`, then run `sf check --only contracts`")
        for path, line, msg in messages if not msg.startswith("diff-weakening")
    ]
    if not gate.passed and not messages:
        findings = [_finding("SF-CONTRACT", "contracts", 1, gate.output_tail[-200:], "the contract guard failed",
                             "read the message and repair `contracts/`")]
    return _result("contracts", findings, output=gate.output_tail, command=gate.command)


def _check_weakening(ctx: CheckContext) -> CheckResult:
    gate = check_diff_weakening(ctx.repo, ctx.diff_text)
    findings = [
        _finding("SF-WEAKENING", path, line, msg,
                 "removing a test, assertion or threshold hides a failure instead of fixing it",
                 "restore what was removed, then run `sf check --only weakening`")
        for path, line, msg in ([] if gate.passed else _gate_messages(gate.output_tail))
    ]
    if not gate.passed and not findings:
        findings = [_finding("SF-WEAKENING", "", 0, gate.output_tail[-200:], "the weakening guard failed",
                             "restore what was removed, then run `sf check --only weakening`")]
    return _result("weakening", findings, output=gate.output_tail if findings else "", command=gate.command)


def _check_secrets(ctx: CheckContext) -> CheckResult:
    from .shield import scan_diff_text

    report = scan_diff_text(ctx.diff_text, repo_root=ctx.repo)
    findings = [
        _finding("SF-SECRET", hit["file"], hit["line"], f"{hit['rule_id']}: a credential is written into the source",
                 "anything committed can be read by everyone with the repository",
                 "rotate it, then read it from the environment, e.g. `os.environ.get(\"API_KEY\")`")
        for hit in report["findings"] if hit["category"] == "secret"
    ]
    return _result("secrets", findings)


def _check_memory(ctx: CheckContext) -> CheckResult:
    report = _memory_report(ctx)
    findings = [f for f in report.findings if f.rule_id not in ("SF-DOC-CMD", "SF-DOC-PATH")]
    return _result("memory", findings, output=json.dumps(dict(report.score), sort_keys=True))


def _check_memory_probe(ctx: CheckContext) -> CheckResult:
    report = _memory_report(ctx, probe=True)
    result = _result("memory-probe", list(report.findings))
    if result.state is CheckState.PASS and report.verdict is Verdict.INCOMPLETE:
        return _not_run("memory-probe", "a probe timed out")
    return result


_LANG_TIMEOUT_S = 300


def _lang_jobs(repo: Path) -> list[tuple[str, str, list[str] | None]]:
    """``(language, found config, argv or None when no local tool)``."""
    jobs: list[tuple[str, str, list[str] | None]] = []
    if (repo / "tsconfig.json").is_file():
        tsc = repo / "node_modules" / ".bin" / "tsc"
        jobs.append(("typescript", "tsconfig.json", [str(tsc), "--noEmit"] if tsc.is_file() else None))
    if any((repo / n).is_file() for n in ("eslint.config.js", "eslint.config.mjs", ".eslintrc.json", ".eslintrc.js")):
        eslint = repo / "node_modules" / ".bin" / "eslint"
        jobs.append(("javascript", "eslint config", [str(eslint), "."] if eslint.is_file() else None))
    if (repo / "Cargo.toml").is_file():
        cargo = find_tool("cargo")
        jobs.append(("rust", "Cargo.toml", [cargo, "check", "--offline", "--quiet"] if cargo else None))
    if (repo / "go.mod").is_file():
        go = find_tool("go")
        jobs.append(("go", "go.mod", [go, "vet", "./..."] if go else None))
    return jobs


def _check_lang(ctx: CheckContext) -> CheckResult:
    jobs = _lang_jobs(ctx.repo)
    if not jobs:
        return _not_run("lang", "no TypeScript, ESLint, Rust or Go configuration found")
    findings: list[Finding] = []
    skipped: list[str] = []
    env = {**_child_env(), "GOPROXY": "off", "GOFLAGS": "-mod=readonly", "CARGO_NET_OFFLINE": "true"}
    for language, config_name, argv in jobs:
        if argv is None:
            skipped.append(f"{language}: found {config_name}, no local tool")
            continue
        try:
            proc = subprocess.run(argv, cwd=ctx.repo, env=env, capture_output=True, text=True,
                                  timeout=min(ctx.timeout_s, _LANG_TIMEOUT_S), check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            skipped.append(f"{language}: did not finish ({type(exc).__name__})")
            continue
        if proc.returncode != 0:
            findings.append(_finding(
                "SF-LANG", config_name if (ctx.repo / config_name).is_file() else "", 1,
                f"{language} checker exited {proc.returncode}: {(proc.stdout + proc.stderr)[-200:]}",
                "the target language's own checker found a problem",
                f"run `{' '.join([Path(argv[0]).name, *argv[1:]])}` and fix what it prints"))
    if skipped and not findings:
        return _not_run("lang", "; ".join(skipped))
    return _result("lang", findings)


_RAN = re.compile(r"^Ran (\d+) tests? in ", re.M)
_PYTEST = re.compile(r"^=+ .*?\b(\d+) passed\b.* =+$", re.M)
_TIMING = re.compile(r"\bin \d+(?:\.\d+)?s\b")


def count_tests(output: str) -> int | None:
    """How many tests the command says it ran, or ``None`` if it does not say."""
    found = _RAN.findall(output) or _PYTEST.findall(output)
    return sum(int(n) for n in found) if found else None


def _check_tests(ctx: CheckContext) -> CheckResult:
    command = ctx.config.gates.test_cmd
    if not command.strip():
        return _not_run("tests", "no test_cmd is set")
    gate = run_gate("test", command, ctx.repo, ctx.timeout_s, env=_child_env())
    if gate.exit_code == 124 and gate.output_tail.startswith("TIMEOUT"):
        return CheckResult("tests", CheckState.ERROR, True, 0, reason=f"timed out after {ctx.timeout_s}s", command=command)
    count = count_tests(gate.output_tail)
    findings: list[Finding] = []
    if not gate.passed:
        failing = [ln for ln in gate.output_tail.splitlines() if ln.startswith(("FAIL:", "ERROR:"))]
        findings = [
            _finding("SF-TEST", "factory.toml", 1, line, "a failing test means the change does not do what it claims",
                     f"run `{command}` and fix the code, not the test")
            for line in failing[:50]
        ] or [_finding("SF-TEST", "factory.toml", 1, f"exit {gate.exit_code}: {gate.output_tail[-200:]}",
                       "the test command did not succeed", f"run `{command}` and fix what it prints")]
    elif count == 0:
        findings = [_finding("SF-TEST", "factory.toml", 1, "the test command ran 0 tests",
                             "no tests is not a passing result", f"check the discovery path in `{command}`")]
    elif count is None:
        return _not_run("tests", "the test command printed no `Ran N tests` or `N passed` line")
    ratchets = ctx.policy.text(RATCHETS_FILE)
    wanted = parse_baselines(ratchets).get("full_tests_ran") if ratchets else None
    if wanted and count is not None and count < wanted.value:
        findings.append(_finding(
            "SF-RATCHET", RATCHETS_FILE, 1, f"full_tests_ran went from {wanted.value} to {count}",
            "a suite that quietly shrinks stops guarding what it used to",
            "restore the missing tests, then run `sf check --full`"))
    result = _result("tests", findings, output=_TIMING.sub("in <t>s", gate.output_tail), command=command)
    ctx.notes.append(f"tests ran: {count}")
    return result


REGISTRY: tuple[CheckSpec, ...] = (
    CheckSpec("policy", "fast", True, "", _check_policy),
    CheckSpec("recursion", "fast", True, "", _check_recursion),
    CheckSpec("syntax", "fast", True, "lint", _check_syntax),
    CheckSpec("bans", "fast", True, "lint", _check_bans),
    CheckSpec("ratchets", "fast", True, "lint", _check_ratchets),
    CheckSpec("docs-sync", "fast", True, "lint", _check_docs_sync),
    CheckSpec("types-runtime", "fast", True, "types", _check_types_runtime),
    CheckSpec("types-static", "fast", False, "types", _check_types_static),
    CheckSpec("contracts", "fast", True, "", _check_contracts),
    CheckSpec("weakening", "fast", True, "", _check_weakening),
    CheckSpec("secrets", "fast", True, "", _check_secrets),
    CheckSpec("memory", "fast", True, "", _check_memory),
    CheckSpec("lang", "fast", False, "", _check_lang),
    CheckSpec("tests", "full", True, "", _check_tests),
    CheckSpec("memory-probe", "full", False, "", _check_memory_probe),
)


# ---------------------------------------------------------------- runner

def _trusted_base_branch(repo: Path) -> str:
    """Take ``base_branch`` from main or master, so a branch cannot choose its own judge."""
    for branch in ("main", "master"):
        probe = hardened_git(repo, ["cat-file", "blob", f"refs/heads/{branch}:factory.toml"])
        if probe.returncode == 0:
            try:
                return parse_factory_toml(probe.stdout.decode("utf-8", "replace")).base_branch
            except ValueError:
                return branch
        if hardened_git(repo, ["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"]).returncode == 0:
            return branch
    try:
        return parse_factory_toml(_read(repo / "factory.toml")).base_branch
    except ValueError:
        return "main"


def collect_diff(repo: Path, base_sha: str) -> tuple[str, tuple[str, ...]]:
    """Unified diff of the working tree against ``base_sha``, untracked files included."""
    flags = ["--no-ext-diff", "--no-textconv", "--no-color"]
    tracked = hardened_git(repo, ["diff", *flags, base_sha, "--"], timeout_s=120)
    names = hardened_git(repo, ["diff", "--name-only", "-z", *flags, base_sha, "--"], timeout_s=120)
    others = hardened_git(repo, ["ls-files", "--others", "--exclude-standard", "-z"], timeout_s=120)
    if tracked.returncode or names.returncode or others.returncode:
        raise PolicyError(f"cannot diff {repo} against {base_sha}")
    chunks = [tracked.stdout.decode("utf-8", "replace").rstrip()]
    untracked = sorted(n for n in others.stdout.decode("utf-8", "replace").split("\0") if n)
    for rel in untracked:
        path = repo / rel
        if path.is_file() and not path.is_symlink():
            chunks.append(new_file_chunk(rel, path.read_text(encoding="utf-8", errors="ignore")))
    changed = {n for n in names.stdout.decode("utf-8", "replace").split("\0") if n} | set(untracked)
    return "\n\n".join(c for c in chunks if c) + "\n", tuple(sorted(changed))


def tree_sha256(repo: Path) -> str:
    """Hash of every tracked and untracked, non-ignored file: path and content."""
    listed = hardened_git(repo, ["ls-files", "--cached", "--others", "--exclude-standard", "-z"], timeout_s=120)
    digest = hashlib.sha256()
    for rel in sorted(set(listed.stdout.decode("utf-8", "surrogateescape").split("\0")) - {""}):
        path = repo / rel
        if path.is_symlink():
            raw = os.fsencode(os.readlink(path))
        elif path.is_file():
            raw = path.read_bytes()
        else:
            continue
        digest.update(os.fsencode(rel) + b"\0" + hashlib.sha256(raw).digest())
    return digest.hexdigest()


def _select(scope: str, only: Sequence[str], skip: Sequence[str]) -> tuple[list[CheckSpec], set[str], str]:
    """``(checks to report, names to run, recorded scope)``."""
    names = {spec.name for spec in REGISTRY}
    unknown = sorted((set(only) | set(skip)) - names)
    if unknown:
        raise ValueError(f"unknown check {', '.join(unknown)}; known: {', '.join(s.name for s in REGISTRY)}")
    if scope in _LEAVES:
        universe = [s for s in REGISTRY if s.leaf == scope]
    elif scope in _SCOPE_TIERS:
        universe = [s for s in REGISTRY if s.tier in _SCOPE_TIERS[scope] or s.name in {*only, *skip}]
    else:
        raise ValueError(f"unknown scope {scope!r}; expected lint, types, fast or full")
    chosen = {s.name for s in universe if (not only or s.name in only) and s.name not in skip}
    return universe, chosen, "custom" if only or skip else scope


def _run_one(spec: CheckSpec, ctx: CheckContext) -> tuple[CheckResult, bool]:
    start = time.monotonic()
    crashed = False
    try:
        result = spec.run(ctx)
    except ConfigError as exc:
        result = CheckResult(spec.name, CheckState.ERROR, True, 0, reason=f"ConfigError: {exc}")
    except Exception as exc:  # a broken check must reject, never vanish
        crashed = True
        result = CheckResult(spec.name, CheckState.ERROR, True, 0, reason=_one_line(f"{type(exc).__name__}: {exc}"))
    elapsed = int((time.monotonic() - start) * 1000)
    return replace(result, duration_ms=elapsed), crashed


def run_check(
    repo: Path, *, base: str | None = None, scope: str = "fast", only: Sequence[str] = (),
    skip: Sequence[str] = (), strict: bool = False, allow_policy_change: bool = False,
    timeout_s: int | None = None,
) -> CheckReport:
    """Run every selected check, even after a failure, and report all of it."""
    start = time.monotonic()
    root = Path(repo).resolve()
    universe, chosen, recorded = _select(scope, only, skip)
    if recorded not in ("lint", "types") and os.environ.get(DEPTH_VAR):
        nested = CheckResult("recursion", CheckState.ERROR, True, 0,
                             reason=f"{DEPTH_VAR} is set: this composite check was started by a composite check")
        return CheckReport(recorded, (nested,), "", "", True, "", "base", "", (), False, 0, ("recursion",))
    try:
        base_sha = resolve_base(root, base, _trusted_base_branch(root))
        policy = snapshot_from_base(root, base_sha)
        diff_text, changed = collect_diff(root, base_sha)
    except PolicyError as exc:
        failed = CheckResult("policy", CheckState.ERROR, True, 0, reason=str(exc))
        return CheckReport(recorded, (failed,), "", "", True, "", "base", "", (), False,
                           int((time.monotonic() - start) * 1000))

    notes: list[str] = []
    try:
        config = parse_factory_toml(policy.text("factory.toml") or "")
    except ValueError as exc:
        config = FactoryConfig()
        notes.append(f"base factory.toml does not load, defaults used: {exc}")
    if not diff_text.strip():
        notes.append(f"note: nothing differs from the base commit {base_sha[:12]}, so the checks that read a diff "
                     "(bans, weakening, secrets) judged no lines; name an earlier commit with --base to judge some")
    limit = timeout_s if timeout_s is not None else config.check.full_timeout_s
    ctx = CheckContext(root, base_sha, diff_text, changed, policy, config, limit, allow_policy_change, notes)
    strict = strict or config.check.strict

    results: list[CheckResult] = []
    crashed: list[str] = []
    for spec in universe:
        required = spec.required or strict
        if spec.name == "types-static":
            required = strict or config.check.typecheck == "required"
        if spec.name not in chosen:
            if required:
                results.append(CheckResult(spec.name, CheckState.NOT_RUN, True, 0, reason="skipped by flag"))
            continue
        result, broke = _run_one(spec, ctx)
        results.append(replace(result, required=required))
        if broke:
            crashed.append(spec.name)

    head = hardened_git(root, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    status = hardened_git(root, ["status", "--porcelain", "-z"], timeout_s=120)
    touched = tuple(policy.touched(root))
    return CheckReport(
        recorded, tuple(results), base_sha, head.stdout.decode("ascii", "replace").strip(),
        bool(status.stdout.strip()), tree_sha256(root), policy.source, policy.sha256, touched,
        bool(touched) and allow_policy_change, int((time.monotonic() - start) * 1000), tuple(crashed), tuple(notes),
        len(changed),
    )


# ---------------------------------------------------------------- receipts

def payload_sha256(data: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical(data)).hexdigest()


def _canonical(data: Mapping[str, object]) -> bytes:
    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in _VOLATILE}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return json.dumps(strip(dict(data)), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def build_check_receipt(report: CheckReport, signing_key: HmacKey | str | None = None) -> dict[str, object]:
    data: dict[str, object] = {
        "schema": CHECK_SCHEMA,
        "scope": report.scope,
        "verdict": report.verdict.value,
        "exit_code": report.exit_code,
        "repo": {"base": report.base_sha, "head": report.head_sha, "dirty": report.dirty,
                 "tree_sha256": report.tree_sha256},
        "changed_files": report.changed_files,
        "policy": {"source": report.policy_source, "sha256": report.policy_sha256,
                   "touched": list(report.policy_touched), "change_acknowledged": report.change_acknowledged},
        "checks": [
            {"name": c.name, "state": c.state.value, "required": c.required, "reason": c.reason, "tool": c.tool,
             "tool_version": c.tool_version, "command": c.command, "output_sha256": c.output_sha256,
             "duration_ms": c.duration_ms, "findings": [f.to_dict() for f in c.findings]}
            for c in report.checks
        ],
        "counts": report.counts(),
        "signed": False,
        "signature": "",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_ms": report.duration_ms,
    }
    data["payload_sha256"] = payload_sha256(data)
    key = key_text(signing_key)
    if key:
        data["signed"] = True
        data["signature"] = hmac.new(key.encode("utf-8"), _canonical(data), hashlib.sha256).hexdigest()
    return data


def verify_check_receipt(data: Mapping[str, object], signing_key: HmacKey | str = "") -> tuple[bool, list[str]]:
    """Digest, signature, and whether the verdict follows from the recorded states."""
    errors: list[str] = []
    if data.get("schema") != CHECK_SCHEMA:
        return False, [f"not a {CHECK_SCHEMA} receipt"]
    if data.get("payload_sha256") != payload_sha256(data):
        errors.append("payload_sha256 does not match the receipt body")
    key = key_text(signing_key)
    signed = bool(data.get("signed"))
    if key:
        expected = hmac.new(key.encode("utf-8"), _canonical(data), hashlib.sha256).hexdigest()
        if not signed or not hmac.compare_digest(str(data.get("signature", "")), expected):
            errors.append("signature missing or wrong for this key")
    elif signed:
        errors.append("signature present but no key was given to check the signature")
    try:
        recorded = data["checks"]
        if not isinstance(recorded, list):
            raise TypeError("checks is not a list")
        states = [
            CheckResult(str(c["name"]), CheckState(c["state"]), bool(c["required"]), 0,
                        reason="recorded", findings=tuple(Finding(**f) for f in c["findings"]))
            for c in recorded
        ]
    except (KeyError, TypeError, ValueError) as exc:
        return False, [*errors, f"checks are malformed: {exc}"]
    verdict = decide_verdict(states)
    if data.get("verdict") != verdict.value:
        errors.append(f"verdict {data.get('verdict')!r} does not follow from the check states ({verdict.value})")
    crashed = data.get("exit_code") == EXIT_CRASH and any(c.state is CheckState.ERROR for c in states)
    if not crashed and data.get("exit_code") != exit_code(verdict):
        errors.append(f"exit_code {data.get('exit_code')!r} does not match verdict {verdict.value}")
    return not errors, errors


__all__ = [
    "CHECK_SCHEMA", "CheckContext", "CheckReport", "CheckResult", "CheckSpec", "POLICY_FILES", "REGISTRY",
    "build_check_receipt", "collect_diff", "payload_sha256", "replace", "run_check", "runs_composite_check",
    "verify_check_receipt",
]
