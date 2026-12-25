"""``sf memory``: which written rules does a machine enforce, proven in this run, not by label."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from types import MappingProxyType

from .bans import rules_from_text, self_test_rules
from .config import ConfigError, FactoryConfig, MemoryConfig, nearest, parse_factory_toml
from .context import estimate_tokens
from .findings import CheckState, Finding, Verdict, exit_code
from .ids import REGISTRY as BRAND_REGISTRY
from .learning import choose_rung_text
from .lifecycle import EntryStatus, RuleState
from .policy import PolicySnapshot, hardened_git, snapshot_from_worktree
from .ratchets import RATCHETS_FILE, parse_baselines

AUDIT_SCHEMA = "sf-memory-audit/1"
MEMORY_SCHEMA = "sf-memory/1"
MEMORY_FILE = ".factory/memory.toml"
W_PROBED = 10000
W_LINKED = 5000
JUDGMENT_CAP_BPS = 3000
DRIFT_JACCARD_BPS = 6000
PROBE_TIMEOUT_S = 120
TRUNCATION_CAP_LIMIT = 1500
MAX_RULES_PER_REFERENCE = 2
JUDGMENT_MAX_DAYS = 180
WAIVER_MAX_DAYS = 30

_STATUSES = tuple(member.value for member in EntryStatus)
_ENTRY_KEYS = ("id", "source", "text", "text_sha", "status", "evidence", "reason", "review_by",
               "attested_by", "attested_on", "probe")
_PROBE_KEYS = ("evidence", "file", "find", "replace")
_RANK: Mapping[str, int] = MappingProxyType({RuleState.PROBED: 3, RuleState.LINKED: 2, RuleState.UNWIRED: 1})
_LIST_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$")
_NORMATIVE = re.compile(r"\b(never|must|always|only|do not|don't|required|not|no)\b", re.I)
_RULE_WORD = re.compile(r"\b(never|must|always|only|do not|don't|required)\b", re.I)
_CODE_SPAN = re.compile(r"`([^`]+)`")
_FILE_SPAN = re.compile(r"^[\w./*<>-]+(?:\.(?:py|md|toml|json|ya?ml|rs|rt|ts|js|sh)|/)$")
_OWN_COMMAND = re.compile(r"^(?:python3? -m software_factory|sf )")
_GENERATED = re.compile(r"(<!-- sf:generated ([\w-]+) -->\n)(.*?)(<!-- /sf:generated -->)", re.S)


@dataclass(frozen=True, slots=True)
class RuleUnit:
    source: str
    line: int
    text: str
    norm: str
    text_sha: str
    kind: str


@dataclass(frozen=True, slots=True)
class Probe:
    evidence: str
    file: str
    find: str
    replace: str


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    id: str
    source: str
    text: str
    text_sha: str
    status: str
    evidence: tuple[str, ...] = ()
    reason: str = ""
    review_by: str = ""
    attested_by: str = ""
    attested_on: str = ""
    probes: tuple[Probe, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceResult:
    ref: str
    resolved: bool
    status: str
    detail: str


@dataclass(frozen=True, slots=True)
class RuleStatus:
    id: str
    unit: RuleUnit | None
    status: str
    evidence: tuple[EvidenceResult, ...]
    suggestion: str
    drifted: bool = False


@dataclass(frozen=True, slots=True)
class AuditReport:
    sources: tuple[dict[str, str | int], ...]
    rules: tuple[RuleStatus, ...]
    score: Mapping[str, int]
    findings: tuple[Finding, ...]
    verdict: Verdict
    baseline: Mapping[str, int]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        rules = [
            {"id": r.id, "source": r.unit.source if r.unit else "", "line": r.unit.line if r.unit else 0,
             "text": r.unit.text if r.unit else "", "text_sha": r.unit.text_sha if r.unit else "",
             "kind": r.unit.kind if r.unit else "rule", "status": r.status, "drifted": r.drifted,
             "evidence": [{"ref": e.ref, "resolved": e.resolved, "status": e.status, "detail": e.detail}
                          for e in r.evidence],
             "suggestion": r.suggestion}
            for r in self.rules
        ]
        data: dict[str, object] = {
            "schema": AUDIT_SCHEMA,
            "verdict": self.verdict.value,
            "exit_code": exit_code(self.verdict),
            "sources": list(self.sources),
            "score": {**self.score, "baseline": dict(self.baseline)},
            "rules": rules,
            "findings": [f.to_dict() for f in self.findings],
            "notes": list(self.notes),
        }
        body = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        data["payload_sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return data


# ---------------------------------------------------------------- units

def normalize_text(text: str) -> str:
    """Lowercase, markers and emphasis stripped, whitespace collapsed."""
    bare = re.sub(r"\*\*|__|~~|(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)", "", text)
    bare = bare.replace("`", "")
    return " ".join(bare.lower().split())


def text_sha(norm: str) -> str:
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _label_and_rest(text: str) -> tuple[str, str]:
    head, sep, tail = text.partition(":")
    if sep and "`" not in head:
        return head, tail.strip()
    return "", text.strip()


def _kind(text: str) -> str:
    label, rest = _label_and_rest(text)
    whole_span = re.fullmatch(r"`([^`]+)`\.?", rest)
    if whole_span and _OWN_COMMAND.match(whole_span.group(1)):
        return "rule" if _RULE_WORD.search(label) else "command"
    spans = _CODE_SPAN.findall(text)
    words = _CODE_SPAN.sub(" \x00 ", text).split()
    words = [w for w in words if re.search(r"[\w\x00]", w)]
    files = sum(1 for span in spans if _FILE_SPAN.match(span))
    if words and files * 2 >= len(words) and not _RULE_WORD.search(label):
        return "map"
    return "rule"


def _unit(source: str, line: int, text: str, kind: str = "") -> RuleUnit:
    norm = normalize_text(text)
    return RuleUnit(source, line, " ".join(text.split()), norm, text_sha(norm), kind or _kind(text))


def extract_units(source: str, text: str) -> list[RuleUnit]:
    """List items (with continuation lines), plus normative sentences outside lists."""
    units: list[RuleUnit] = []
    item: list[str] = []
    item_line = 0
    item_indent = 0
    para: list[str] = []
    para_line = 0
    fence = ""
    generated = False
    lines = text.splitlines()
    start = 0
    if lines and lines[0].strip() == "---":
        closing = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
        start = closing + 1 if closing else 0

    def flush_item() -> None:
        nonlocal item
        if item:
            units.append(_unit(source, item_line, " ".join(item)))
        item = []

    def flush_para() -> None:
        nonlocal para
        if para:
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(para)):
                if _RULE_WORD.search(sentence):
                    units.append(_unit(source, para_line, sentence))
        para = []

    for number in range(start, len(lines)):
        raw = lines[number]
        stripped = raw.strip()
        if fence:
            if stripped.startswith(fence):
                fence = ""
            continue
        if stripped.startswith("<!-- sf:generated"):
            flush_item()
            flush_para()
            generated = True
            continue
        if generated:
            generated = not stripped.startswith("<!-- /sf:generated")
            continue
        if stripped.startswith(("```", "~~~")):
            flush_item()
            flush_para()
            fence = stripped[:3]
            continue
        matched = _LIST_ITEM.match(raw)
        if matched:
            flush_item()
            flush_para()
            item, item_line, item_indent = [matched.group(2)], number + 1, len(matched.group(1))
            continue
        if not stripped or stripped.startswith(("#", "|", "<!--", ">")):
            flush_item()
            flush_para()
            continue
        if item and len(raw) - len(raw.lstrip()) > item_indent:
            item.append(stripped)
            continue
        flush_item()
        if not para:
            para_line = number + 1
        para.append(stripped)
    flush_item()
    flush_para()
    return units


# ---------------------------------------------------------------- memory.toml

def parse_memory_toml(text: str) -> list[MemoryEntry]:
    """Strict: an unknown key or status is an error, never ignored."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError("memory", "memory.toml", f"is not valid TOML: {exc}") from exc
    for key in data:
        if key not in ("schema", "rule"):
            raise ConfigError("memory", key, f"is not part of a memory file.{nearest(key, ('schema', 'rule'))}")
    if data.get("schema") != MEMORY_SCHEMA:
        raise ConfigError("memory", "schema", f"must be {MEMORY_SCHEMA!r}")
    raw_rules = data.get("rule", [])
    if not isinstance(raw_rules, list):
        raise ConfigError("memory", "rule", "must be a [[rule]] array of tables")
    entries: list[MemoryEntry] = []
    for raw in raw_rules:
        name = str(raw.get("id") or "") if isinstance(raw, dict) else ""
        if not name:
            raise ConfigError("memory", "id", "is missing: every [[rule]] needs an id")
        for key, value in raw.items():
            if key not in _ENTRY_KEYS:
                raise ConfigError("memory", key, f"is not a setting in rule {name}.{nearest(key, _ENTRY_KEYS)}")
            if key == "evidence" and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise ConfigError("memory", key, f"in rule {name} must be a list of strings")
            if key not in ("evidence", "probe") and not isinstance(value, str):
                raise ConfigError("memory", key, f"in rule {name} must be a string")
        if raw.get("status") not in _STATUSES:
            raise ConfigError("memory", "status", f"in rule {name} must be one of: {', '.join(_STATUSES)}")
        for key in ("source", "text", "text_sha"):
            if not raw.get(key):
                raise ConfigError("memory", key, f"is missing in rule {name}")
        if raw.get("review_by"):
            try:
                date.fromisoformat(raw["review_by"])
            except ValueError as exc:
                raise ConfigError("memory", "review_by", f"in rule {name} must be YYYY-MM-DD") from exc
        probes: list[Probe] = []
        for probe in raw.get("probe", []):
            if set(probe) != set(_PROBE_KEYS) or not all(isinstance(v, str) for v in probe.values()):
                raise ConfigError("memory", "probe", f"in rule {name} needs exactly: {', '.join(_PROBE_KEYS)}")
            probes.append(Probe(**probe))
        entries.append(MemoryEntry(
            id=name, source=raw["source"], text=raw["text"], text_sha=raw["text_sha"], status=raw["status"],
            evidence=tuple(raw.get("evidence", ())), reason=raw.get("reason", ""),
            review_by=raw.get("review_by", ""), attested_by=raw.get("attested_by", ""),
            attested_on=raw.get("attested_on", ""), probes=tuple(probes),
        ))
    ids = [e.id for e in entries]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ConfigError("memory", "id", f"is used twice: {', '.join(repeated)}")
    keys = [(e.source, e.text_sha) for e in entries]
    doubled = sorted(e.id for e in entries if keys.count((e.source, e.text_sha)) > 1)
    if doubled:
        raise ConfigError("memory", "text_sha", f"is shared by rules {', '.join(doubled)}; keep one entry per rule")
    return entries


def _toml(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_memory_toml(entries: Sequence[MemoryEntry]) -> str:
    out = ["# Which check enforces which written rule. A policy file: change it with --allow-policy-change.",
           f"schema = {_toml(MEMORY_SCHEMA)}"]
    for e in entries:
        out += ["", "[[rule]]", f"id = {_toml(e.id)}", f"source = {_toml(e.source)}", f"text = {_toml(e.text)}",
                f"text_sha = {_toml(e.text_sha)}", f"status = {_toml(e.status)}",
                f"evidence = [{', '.join(_toml(r) for r in e.evidence)}]", f"reason = {_toml(e.reason)}",
                f"review_by = {_toml(e.review_by)}"]
        if e.attested_by or e.attested_on:
            out += [f"attested_by = {_toml(e.attested_by)}", f"attested_on = {_toml(e.attested_on)}"]
        for p in e.probes:
            out += ["", "[[rule.probe]]", f"evidence = {_toml(p.evidence)}", f"file = {_toml(p.file)}",
                    f"find = {_toml(p.find)}", f"replace = {_toml(p.replace)}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- evidence

def _config_of(policy: PolicySnapshot) -> FactoryConfig:
    try:
        return parse_factory_toml(policy.text("factory.toml") or "")
    except ValueError:
        return FactoryConfig()


def _resolve_ban(name: str, repo: Path, policy: PolicySnapshot) -> tuple[bool, str, str]:
    config = _config_of(policy)
    rules = rules_from_text(policy.text(config.gates.rules_file) or "", packs=config.gates.ban_packs)
    rule = next((r for r in rules if r.id == name), None)
    if rule is None:
        return False, RuleState.BROKEN, f"no ban rule {name} in the policy"
    if rule.severity != "error":
        return False, RuleState.BROKEN, f"{name} is severity {rule.severity}, which blocks nothing"
    if not rule.test_positive.strip() or not rule.test_negative.strip():
        return False, RuleState.BROKEN, f"{name} lacks a positive or negative sample"
    errors = self_test_rules([rule])
    if errors:
        return False, RuleState.BROKEN, errors[0]
    return True, RuleState.PROBED, "flags its positive sample and passes its negative one"


def _refuses(cls: type, value: object) -> bool:
    try:
        cls(value)
    except (ValueError, TypeError):
        return True
    return False


def _resolve_type(name: str) -> tuple[bool, str, str]:
    spec = BRAND_REGISTRY.get(name)
    if spec is None:
        return False, RuleState.BROKEN, f"{name} is not a registered type.{nearest(name, BRAND_REGISTRY)}"
    accepted = [value for value in spec.bad if not _refuses(spec.cls, value)]
    if accepted:
        return False, RuleState.BROKEN, f"{name} accepted bad sample {accepted[0]!r}"
    return True, RuleState.PROBED, f"rejects its {len(spec.bad)} bad samples"


@dataclass(frozen=True, slots=True)
class _TestInfo:
    ok: bool
    detail: str
    imports: tuple[str, ...] = ()


def _package_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """``(names bound from the package, repo modules imported)``."""
    bound: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "software_factory":
            bound.update(a.asname or a.name for a in node.names)
            modules.add(node.module)
            modules.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "software_factory":
                    bound.add(alias.asname or alias.name.split(".")[0])
                    modules.add(alias.name)
    return bound, modules


def _inspect_test(repo: Path, ref: str) -> _TestInfo:
    path_text, _, qualified = ref.partition("::")
    class_name, _, method_name = qualified.partition("::")
    path = repo / path_text
    if not method_name or not path.is_file():
        return _TestInfo(False, f"no test file or method for {ref}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, ValueError) as exc:
        return _TestInfo(False, f"{path_text} does not parse: {exc}")
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    method = next((n for n in (cls.body if cls else [])
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == method_name), None)
    if cls is None or method is None:
        return _TestInfo(False, f"{class_name}.{method_name} does not exist")
    decorators = " ".join(ast.unparse(d) for d in [*cls.decorator_list, *method.decorator_list])
    body = ast.unparse(method)
    if re.search(r"skip|expectedFailure", decorators) or re.search(r"\.skipTest\(|raise \w*SkipTest", body):
        return _TestInfo(False, f"{method_name} can be skipped or is expected to fail")
    bound, modules = _package_names(tree)
    local: set[str] = set(bound)
    for stmt in ast.walk(cls):
        if isinstance(stmt, ast.Assign) and any(
            isinstance(n, ast.Name) and n.id in local for n in ast.walk(stmt.value)
        ):
            for target in stmt.targets:
                local.update(n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(target)
                             if isinstance(n, (ast.Name, ast.Attribute)))
        elif isinstance(stmt, ast.With):
            for item in stmt.items:
                if item.optional_vars is not None and any(
                    isinstance(n, ast.Name) and n.id in local for n in ast.walk(item.context_expr)
                ):
                    local.update(n.id for n in ast.walk(item.optional_vars) if isinstance(n, ast.Name))
    local.discard("self")
    asserts: list[ast.AST] = []
    for node in ast.walk(method):
        if isinstance(node, ast.Assert):
            asserts.append(node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("assert"):
            asserts.append(node)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            raising = any(isinstance(i.context_expr, ast.Call) and "assertRaises" in ast.unparse(i.context_expr.func)
                          for i in node.items)
            if raising:
                asserts.append(node)
    if not asserts:
        return _TestInfo(False, f"{method_name} asserts nothing")
    helpers = {n.name for n in cls.body if isinstance(n, ast.FunctionDef) and any(
        isinstance(x, ast.Name) and x.id in bound for x in ast.walk(n))}

    def names_package(node: ast.AST) -> bool:
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in local:
                return True
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" \
                    and (n.attr in helpers or n.attr in local):
                return True
        return False

    if not any(names_package(a) for a in asserts):
        return _TestInfo(False, f"no assertion in {method_name} refers to anything from the package")
    return _TestInfo(True, "exists, runs and asserts on package code", tuple(sorted(modules)))


def _run_test(copy: Path, ref: str) -> tuple[int, str] | None:
    """Exit code and output of one test method in the copy, or ``None`` on timeout."""
    path_text, _, qualified = ref.partition("::")
    path = Path(path_text)
    argv = [sys.executable, "-B", "-m", "unittest", f"{path.stem}.{qualified.replace('::', '.')}"]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(copy), "PYTHONPATH": f"{copy}:{copy / path.parent}"}
    try:
        done = subprocess.run(argv, cwd=copy, env=env, capture_output=True, timeout=PROBE_TIMEOUT_S,
                              check=False)
        return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return None


def _copy_tracked(repo: Path, target: Path) -> None:
    listed = hardened_git(repo, ["ls-files", "--cached", "--others", "--exclude-standard", "-z"], timeout_s=120)
    for rel in listed.stdout.decode("utf-8", "surrogateescape").split("\0"):
        source = repo / rel
        if rel and source.is_file():
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target / rel)


def _run_probe(repo: Path, ref: str, probe: Probe, imports: Sequence[str]) -> tuple[bool, str, str]:
    module = probe.file.removesuffix(".py").replace("/", ".")
    if module not in imports:
        return False, RuleState.BROKEN, f"the probe changes {probe.file}, which the test never imports"
    with tempfile.TemporaryDirectory(prefix="sf-probe-") as tmp:
        copy = Path(tmp)
        _copy_tracked(repo, copy)
        target = copy / probe.file
        source = target.read_text(encoding="utf-8") if target.is_file() else ""
        if source.count(probe.find) != 1:
            return False, RuleState.BROKEN, f"probe text must occur exactly once in {probe.file}"
        before = _run_test(copy, ref)
        if before is None:
            return False, RuleState.TIMEOUT, "the unchanged test run timed out"
        if before[0] != 0:
            return False, RuleState.BROKEN, "the test does not pass before the probe"
        broken = source.replace(probe.find, probe.replace)
        try:
            ast.parse(broken)
        except (SyntaxError, ValueError):
            return False, RuleState.BROKEN, "the probe breaks the syntax, which any test would notice"
        target.write_text(broken, encoding="utf-8")
        after = _run_test(copy, ref)
    if after is None:
        return False, RuleState.TIMEOUT, "the probe run timed out"
    if after[0] == 0:
        return False, RuleState.HOLLOW, "the test still passes with the code broken"
    if "unittest.loader._FailedTest" in after[1] or not re.search(r"^Ran 1 test", after[1], re.M):
        return False, RuleState.BROKEN, "the probe breaks the import, which any test would notice"
    return True, RuleState.PROBED, "the test fails when the code is broken"


def probe_passes(repo: Path, test_file: str) -> bool:
    """True when a ``[[rule.probe]]`` on ``test_file`` breaks the code and the test notices."""
    memory_path = Path(repo) / MEMORY_FILE
    if not memory_path.is_file():
        return False
    try:
        entries = parse_memory_toml(memory_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    wanted = f"test:{test_file}::"
    for entry in entries:
        for probe in entry.probes:
            if probe.evidence.startswith(wanted):
                result = resolve_evidence(
                    probe.evidence, Path(repo), snapshot_from_worktree(Path(repo)),
                    probe=True, probes=entry.probes,
                )
                if result.status == RuleState.PROBED:
                    return True
    return False


# The settings that switch a gate on. Timeouts, paths and sandbox limits are not evidence of one.
_GATE_FIELDS: Mapping[str, str] = {
    "lint": "lint_cmd", "typecheck": "typecheck_cmd", "test": "test_cmd",
    **{name: name for name in ("rattle_guard", "fastlane_guard", "ban_guard", "diff_weakening_guard",
                               "unslop_guard", "sandbox_gates")},
}


def resolve_evidence(
    ref: str, repo: Path, policy: PolicySnapshot, *, probe: bool = False, probes: Sequence[Probe] = (),
) -> EvidenceResult:
    """A reference counts only if it proves itself right now."""
    scheme, _, name = ref.partition(":")
    ok, status, detail = False, RuleState.BROKEN, f"unknown reference type {scheme!r}"
    if scheme == "ban":
        ok, status, detail = _resolve_ban(name, repo, policy)
    elif scheme == "type":
        ok, status, detail = _resolve_type(name)
    elif scheme == "test":
        info = _inspect_test(repo, name)
        ok, status, detail = info.ok, RuleState.LINKED if info.ok else RuleState.BROKEN, info.detail
        match = next((p for p in probes if p.evidence == ref), None)
        if ok and probe and match is not None:
            ok, status, detail = _run_probe(repo, name, match, info.imports)
    elif scheme == "gate":
        gates = _config_of(policy).gates
        field_name = _GATE_FIELDS.get(name, "")
        ok = bool(field_name and getattr(gates, field_name))
        status = RuleState.LINKED if ok else RuleState.BROKEN
        detail = f"gate {name} is on" if ok else f"gate {name} is off, empty or unknown"
    elif scheme == "check":
        from .check import REGISTRY

        spec = next((s for s in REGISTRY if s.name == name), None)
        ok = spec is not None and spec.required
        status = RuleState.LINKED if ok else RuleState.BROKEN
        detail = "required check in sf check" if ok else f"{name} is not a required check"
    elif scheme == "unwired":
        ok = _command_problem(["sf", *name.split()]) == ""
        status = RuleState.UNWIRED if ok else RuleState.BROKEN
        detail = "works, but no gate runs it" if ok else f"sf {name} is not a command"
    return EvidenceResult(ref, ok, status, detail)


# ---------------------------------------------------------------- commands, maps, generated blocks

def _subparsers(parser: argparse.ArgumentParser) -> Mapping[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def _command_problem(words: Sequence[str]) -> str:
    """Empty when the command path exists in the CLI, else what is wrong."""
    from .cli import build_parser

    parser = build_parser()
    rest = list(words[3:] if words[:2] in (["python3", "-m"], ["python", "-m"]) else words[1:])
    for word in rest:
        choices = _subparsers(parser)
        if not choices or word.startswith(("-", "<", "[")):
            break
        if word not in choices:
            return f"{word!r} is not a command.{nearest(word, choices)}"
        parser = choices[word]
    return ""


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=\.)\s", " ".join(text.split()), maxsplit=1)[0]


def render_blocks(repo: Path) -> dict[str, str]:
    """Marker name -> the text that belongs between its markers."""
    from .mcp_server import TOOLS

    writers = sum(1 for spec in TOOLS.values() if spec["writes"])
    lines = [f"{len(TOOLS)} tools ({len(TOOLS) - writers} read-only, {writers} can write files). "
             "Generated by `sf memory render --write`."]
    lines.append("")
    for name, spec in TOOLS.items():
        mode = "writes" if spec["writes"] else "read-only"
        gate = ", listed only with a verified Obscura engine" if spec.get("needs_engine") else ""
        lines.append(f"- `{name}` ({mode}{gate}): {_first_sentence(spec['description'])}")
    return {"mcp-tools": "\n".join(lines) + "\n"}


def write_blocks(repo: Path, sources: Sequence[str]) -> list[str]:
    """Rewrite every generated block in the given files; return the files that changed."""
    blocks = render_blocks(repo)
    changed: list[str] = []
    for source in sources:
        path = repo / source
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        new = _GENERATED.sub(lambda m: m.group(1) + blocks.get(m.group(2), m.group(3)) + m.group(4), text)
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(source)
    return changed


def _sources(policy: PolicySnapshot) -> MemoryConfig:
    return _config_of(policy).memory


def _read_source(repo: Path, source: str) -> str | None:
    path = repo / source
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None


def _finding(rule_id: str, path: str, line: int, what: str, why: str, fix: str, severity: str = "error") -> Finding:
    return Finding(rule_id, path, line, " ".join(what.split())[:300], why, fix, severity)


def docs_findings(repo: Path, policy: PolicySnapshot) -> list[Finding]:
    """Generated blocks are current, listed commands exist, listed paths exist."""
    findings: list[Finding] = []
    names = {p.name for p in repo.rglob("*") if ".git" not in p.parts}
    blocks: dict[str, str] = {}
    for source in _sources(policy).sources:
        text = _read_source(repo, source)
        if text is None:
            continue
        for match in _GENERATED.finditer(text):
            blocks = blocks or render_blocks(repo)
            if match.group(3) != blocks.get(match.group(2)):
                line = text[: match.start()].count("\n") + 1
                findings.append(_finding(
                    "SF-DOC-SYNC", source, line, f"the generated block {match.group(2)!r} is out of date",
                    "a hand-kept list drifts from the code and then misleads the next agent",
                    "run `sf memory render --write`"))
        for unit in extract_units(source, text):
            if unit.kind == "command":
                span = _CODE_SPAN.findall(unit.text)[-1]
                problem = _command_problem(span.split())
                if problem:
                    findings.append(_finding(
                        "SF-DOC-CMD", source, unit.line, f"`{span}`: {problem}",
                        "a documented command that does not exist sends the reader nowhere",
                        "fix the command or delete the line; `sf --help` lists the real ones"))
            elif unit.kind == "map":
                for span in _CODE_SPAN.findall(unit.text):
                    if not _FILE_SPAN.match(span) or any(c in span for c in "*<>"):
                        continue
                    if not (repo / span).exists() and Path(span.rstrip("/")).name not in names:
                        findings.append(_finding(
                            "SF-DOC-PATH", source, unit.line, f"`{span}` does not exist",
                            "a map to a missing file sends the reader nowhere",
                            f"correct the path or remove `{span}`"))
    return findings


# ---------------------------------------------------------------- audit

def _words(norm: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", norm))


def _normative(norm: str) -> list[str]:
    return [w.lower() for w in _NORMATIVE.findall(norm)]


def _is_drift(entry: MemoryEntry, unit: RuleUnit) -> bool:
    old = normalize_text(entry.text)
    a, b = _words(old), _words(unit.norm)
    if not a or not b or _normative(old) != _normative(unit.norm):
        return False
    return 10000 * len(a & b) // len(a | b) >= DRIFT_JACCARD_BPS


def suggest(unit: RuleUnit) -> str:
    """The cheapest rung that could enforce this rule, and the next command."""
    rung = choose_rung_text(unit.text)
    rule_id = f"r-{unit.text_sha[:8]}"
    nxt = {
        "branded_type": f"add the type to software_factory/ids.py, then `sf memory link {rule_id} type:Name`",
        "enum": f"add the words to software_factory/lifecycle.py, then `sf memory link {rule_id} ban:SF-VOCAB`",
        "transition": f"add the moves to software_factory/lifecycle.py, then `sf memory link {rule_id} test:...`",
        "ban": f"`sf heal graduate <lesson> --mode rule`, then `sf memory link {rule_id} ban:RULE-ID`",
        "test": f"write a test with a probe, then `sf memory link {rule_id} test:path::Class::method`",
        "policy": f"make it a sealed or policy file, then `sf memory link {rule_id} check:policy`",
        "judgment": f"keep as prose: mark {rule_id} judgment with a reason and a review_by date",
    }[rung]
    return f"rung: {rung} -> {nxt}"


def _expiry_findings(entry: MemoryEntry, today: date) -> list[Finding]:
    limit = {"judgment": JUDGMENT_MAX_DAYS, "contradicted": WAIVER_MAX_DAYS}[entry.status]
    due = date.fromisoformat(entry.review_by) if entry.review_by else None
    if due is None or due < today:
        what = f"rule {entry.id} ({entry.status}) has " + ("no review_by date" if due is None else f"expired on {due}")
    elif due > today + timedelta(days=limit):
        what = f"rule {entry.id}: review_by {due} is more than {limit} days ahead"
    else:
        return []
    return [_finding("SF-MEM-EXPIRED", MEMORY_FILE, 1, what,
                     "an exemption with no end date is a rule that was quietly dropped",
                     f"set `review_by` within {limit} days after a person has looked at it")]


def _dropped_findings(repo: Path, policy: PolicySnapshot, sources: Sequence[str], units: Sequence[RuleUnit],
                      entries: Sequence[MemoryEntry], probed: set[str]) -> list[Finding]:
    """Rules present at the base commit and gone now."""
    if not policy.base_sha:
        return []
    findings: list[Finding] = []
    here = {(u.source, u.text_sha) for u in units}
    registered_probed = {(e.source, e.text_sha) for e in entries if e.id in probed}
    for source in sources:
        blob = hardened_git(repo, ["cat-file", "blob", f"{policy.base_sha}:{source}"])
        if blob.returncode != 0:
            continue
        current = [u for u in units if u.source == source and u.kind == "rule"]
        for unit in extract_units(source, blob.stdout.decode("utf-8", "replace")):
            key = (unit.source, unit.text_sha)
            if unit.kind != "rule" or key in here or key in registered_probed:
                continue
            old = MemoryEntry("", source, unit.text, unit.text_sha, EntryStatus.CHECK)
            if any(_is_drift(old, u) for u in current):
                continue
            findings.append(_finding(
                "SF-MEM-RULE-DROPPED", source, unit.line, f"a rule was removed or rewritten: {unit.text[:160]}",
                "deleting an unenforced rule raises the score without enforcing anything",
                "restore the line, or have a person accept it with `--allow-policy-change`"))
    return findings


def score(rules: Sequence[RuleStatus], *, total: int | None = None) -> dict[str, int]:
    """Plain integers: nothing is blended, so nothing can be traded against."""
    live = [r for r in rules if r.status != RuleState.ORPHAN]
    count = len(live) if total is None else total
    judgment = sum(1 for r in live if r.status == RuleState.JUDGMENT)
    enforceable = count - judgment
    probed = sum(1 for r in live if r.status == RuleState.PROBED)
    linked = sum(1 for r in live if r.status == RuleState.LINKED)
    return {
        "rules": count,
        "judgment": judgment,
        "enforceable": enforceable,
        "probed": probed,
        "linked": linked,
        "unwired": sum(1 for r in live if r.status == RuleState.UNWIRED),
        "prose_only": enforceable - probed - linked,
        "determinism_bps": (W_PROBED * probed + W_LINKED * linked) // enforceable if enforceable else 0,
        "judgment_bps": 10000 * judgment // count if count else 0,
    }


def _evidence_status(results: Sequence[EvidenceResult]) -> str:
    if not results:
        return RuleState.PROSE
    if any(not r.resolved for r in results):
        return RuleState.BROKEN
    return max((r.status for r in results), key=lambda s: _RANK.get(s, 0))


def audit(repo: Path, policy: PolicySnapshot | None = None, *, probe: bool = False,
          today: date | None = None) -> AuditReport:
    """Match every written rule to its evidence and check that the evidence still holds."""
    root = Path(repo).resolve()
    policy = policy or snapshot_from_worktree(root)
    today = today or date.today()
    settings = _sources(policy)
    memory_text = policy.text(MEMORY_FILE)
    entries = parse_memory_toml(memory_text) if memory_text is not None else []

    units: list[RuleUnit] = []
    sources: list[dict[str, str | int]] = []
    for source in settings.sources:
        text = _read_source(root, source)
        if text is None:
            continue
        found = extract_units(source, text)
        units += found
        sources.append({
            "path": source, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "units": len(found),
            "rules": sum(u.kind == "rule" for u in found), "commands": sum(u.kind == "command" for u in found),
            "maps": sum(u.kind == "map" for u in found), "est_tokens": estimate_tokens(text),
        })
    rule_units = [u for u in units if u.kind == "rule"]

    by_key = {(e.source, e.text_sha): e for e in entries}
    matched: dict[tuple[str, str], tuple[MemoryEntry, bool]] = {
        (u.source, u.text_sha): (by_key[(u.source, u.text_sha)], False)
        for u in rule_units if (u.source, u.text_sha) in by_key
    }
    used = {e.id for e, _ in matched.values()}
    for unit in rule_units:
        key = (unit.source, unit.text_sha)
        if key in matched:
            continue
        near = [e for e in entries if e.id not in used and e.source == unit.source and _is_drift(e, unit)]
        if len(near) == 1:
            matched[key] = (near[0], True)
            used.add(near[0].id)

    findings: list[Finding] = []
    statuses: list[RuleStatus] = []
    notes: list[str] = []
    uses: dict[str, int] = {}
    timed_out = False
    for unit in rule_units:
        hit = matched.get((unit.source, unit.text_sha))
        if hit is None:
            statuses.append(RuleStatus(f"r-{unit.text_sha[:8]}", unit, RuleState.UNREGISTERED, (), suggest(unit)))
            if settings.require_registration:
                findings.append(_finding(
                    "SF-MEM-UNREGISTERED", unit.source, unit.line, f"rule has no entry: {unit.text[:160]}",
                    "an unlisted rule is invisible to the score",
                    f"run `sf memory link r-{unit.text_sha[:8]} <reference>`, or add it to {MEMORY_FILE}"))
            continue
        entry, drifted = hit
        if drifted:
            notes.append(f"drifted: {entry.id} ({unit.source}:{unit.line}); "
                         f"`sf memory link {entry.id} --reattest` records the new text")
        if entry.status == EntryStatus.JUDGMENT:
            findings += _expiry_findings(entry, today)
            status = RuleState.JUDGMENT if entry.reason.strip() else RuleState.PROSE
            statuses.append(RuleStatus(entry.id, unit, status, (), "", drifted))
            continue
        results: list[EvidenceResult] = []
        for ref in entry.evidence:
            uses[ref] = uses.get(ref, 0) + 1
            if uses[ref] > MAX_RULES_PER_REFERENCE:
                notes.append(f"{entry.id}: {ref} already counts for {MAX_RULES_PER_REFERENCE} rules")
                continue
            result = resolve_evidence(ref, root, policy, probe=probe, probes=entry.probes)
            results.append(result)
            if result.status == RuleState.HOLLOW:
                findings.append(_finding(
                    "SF-MEM-HOLLOW", unit.source, unit.line, f"{entry.id}: {ref} {result.detail}",
                    "a test that cannot fail proves nothing", "make the test exercise the real function, then re-run `sf memory audit --probe`"))
            timed_out = timed_out or result.status == RuleState.TIMEOUT
        if entry.status == EntryStatus.CONTRADICTED:
            findings += _expiry_findings(entry, today)
            statuses.append(RuleStatus(entry.id, unit, RuleState.CONTRADICTED, tuple(results), suggest(unit), drifted))
            continue
        results = [replace(r, status=RuleState.BROKEN) if r.status in (RuleState.HOLLOW, RuleState.TIMEOUT) else r
                   for r in results]
        status = _evidence_status(results)
        if status == RuleState.BROKEN:
            for bad in (r for r in results if not r.resolved):
                findings.append(_finding(
                    "SF-MEM-BROKEN", unit.source, unit.line, f"{entry.id}: {bad.ref}: {bad.detail}",
                    "a link that no longer holds claims protection that is not there",
                    f"repair the check or run `sf memory link {entry.id} <reference>` with a live one"))
        statuses.append(RuleStatus(entry.id, unit, status, tuple(results),
                                   suggest(unit) if status in (RuleState.PROSE, RuleState.UNWIRED) else "", drifted))
    for entry in entries:
        if entry.id not in used:
            statuses.append(RuleStatus(entry.id, None, RuleState.ORPHAN, (), ""))
            findings.append(_finding(
                "SF-MEM-ORPHAN", MEMORY_FILE, 1, f"entry {entry.id} matches no rule in {entry.source}",
                "an entry without a rule is left over from text that changed meaning or was removed",
                f"delete the entry, or run `sf memory link {entry.id} --reattest` after checking the new text"))

    totals = score(statuses)
    baseline: dict[str, int] = {}
    ratchet_text = policy.text(RATCHETS_FILE)
    for name, metric in (parse_baselines(ratchet_text) if ratchet_text else {}).items():
        if name.startswith("memory_"):
            baseline[name.removeprefix("memory_")] = metric.value
    if totals["prose_only"] > baseline.get("prose_only", totals["prose_only"]):
        findings.append(_finding(
            "SF-MEM-PROSE", RATCHETS_FILE, 1,
            f"prose-only rules went from {baseline['prose_only']} to {totals['prose_only']}",
            "new rules that nothing enforces are the drift this audit exists to stop",
            "enforce the new rule; `sf memory suggest` names the cheapest way"))
    if totals["determinism_bps"] < baseline.get("determinism_bps", 0):
        findings.append(_finding(
            "SF-MEM-SCORE", RATCHETS_FILE, 1,
            f"determinism_bps fell from {baseline['determinism_bps']} to {totals['determinism_bps']}",
            "fewer rules are machine-checked than before", "restore the lost check, then run `sf memory audit`"))
    if totals["judgment_bps"] > settings.judgment_cap_bps:
        findings.append(_finding(
            "SF-MEM-JUDGMENT", MEMORY_FILE, 1,
            f"judgment rules are {totals['judgment_bps']} bps of all rules, above {settings.judgment_cap_bps}",
            "marking hard rules as taste would empty the score of meaning", "give some of them `evidence` instead"))
    probed = {r.id for r in statuses if r.status == RuleState.PROBED}
    findings += _dropped_findings(root, policy, settings.sources, units, entries, probed)

    config = _config_of(policy)
    coder = config.models.get("coder")
    cap = min(TRUNCATION_CAP_LIMIT, (coder.max_prompt_tokens if coder else 12_000) // 5)
    agents = _read_source(root, "AGENTS.md")
    if agents is not None and estimate_tokens(agents) > cap:
        findings.append(_finding(
            "SF-MEM-TRUNCATION", "AGENTS.md", 1,
            f"AGENTS.md is about {estimate_tokens(agents)} tokens and the prompt keeps {cap}",
            "the prompt builder cuts the tail, which is where the Definition of Done sits",
            "shorten `AGENTS.md`, or move detail into docs/"))

    failed = any(f.severity == "error" for f in findings)
    verdict = Verdict.REJECTED if failed else Verdict.INCOMPLETE if timed_out else Verdict.WIN
    return AuditReport(tuple(sources), tuple(statuses), MappingProxyType(totals), tuple(findings), verdict,
                       MappingProxyType(baseline), tuple(notes))


def _evidence_source(repo: Path, ref: str) -> str:
    """The text a person reads to judge whether this evidence covers the rule."""
    scheme, _, name = ref.partition(":")
    if scheme == "test":
        path_text, _, qualified = name.partition("::")
        class_name, _, method_name = qualified.partition("::")
        source = _read_source(repo, path_text) or ""
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method_name:
                        return ast.get_source_segment(source, item) or ""
        return ""
    if scheme == "ban":
        config = _config_of(snapshot_from_worktree(repo))
        rules = rules_from_text(_read_source(repo, config.gates.rules_file) or "", packs=config.gates.ban_packs)
        return next((f"{r.id} [{r.severity}] {r.message}" for r in rules if r.id == name), "")
    return resolve_evidence(ref, repo, snapshot_from_worktree(repo)).detail


def sample(repo: Path, report: AuditReport, count: int, seed: int) -> list[dict[str, str]]:
    """``count`` linked rules with their evidence, chosen the same way for the same seed."""
    linked = [r for r in report.rules if r.unit is not None and r.status in (RuleState.PROBED, RuleState.LINKED)]
    linked.sort(key=lambda r: hashlib.sha256(f"{seed}:{r.id}".encode()).hexdigest())
    return [
        {"id": r.id, "text": r.unit.text if r.unit else "", "ref": e.ref,
         "evidence_source": _evidence_source(Path(repo), e.ref)}
        for r in linked[:max(count, 0)] for e in r.evidence[:1]
    ]


def link(repo: Path, rule_id: str, reference: str = "", *, reattest: bool = False) -> MemoryEntry:
    """Record evidence for a rule in ``.factory/memory.toml`` (a policy change a person reviews)."""
    root = Path(repo).resolve()
    policy = snapshot_from_worktree(root)
    path = root / MEMORY_FILE
    entries = parse_memory_toml(path.read_text(encoding="utf-8")) if path.is_file() else []
    report = audit(root, policy)
    status = next((r for r in report.rules if r.id == rule_id and r.unit is not None), None)
    index = next((i for i, e in enumerate(entries) if e.id == rule_id), None)
    if status is None:
        raise KeyError(f"no rule unit matches {rule_id!r}; `sf memory audit` lists the ids")
    assert status.unit is not None
    entry = entries[index] if index is not None else MemoryEntry(
        rule_id, status.unit.source, status.unit.norm, status.unit.text_sha, EntryStatus.CHECK)
    if reattest:
        entry = replace(entry, text=status.unit.norm, text_sha=status.unit.text_sha)
    elif status.drifted:
        raise ValueError(f"{rule_id} has drifted; check the new text, then pass --reattest")
    if reference:
        if reference not in entry.evidence:
            entry = replace(entry, evidence=(*entry.evidence, reference), status=EntryStatus.CHECK)
    elif not reattest:
        raise ValueError("give a reference, or --reattest")
    if index is None:
        entries.append(entry)
    else:
        entries[index] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_memory_toml(entries), encoding="utf-8")
    return entry


__all__ = [
    "AUDIT_SCHEMA", "AuditReport", "CheckState", "EvidenceResult", "MemoryEntry", "RuleStatus", "RuleUnit", "audit",
    "docs_findings", "extract_units", "link", "parse_memory_toml", "render_blocks", "render_memory_toml",
    "resolve_evidence", "sample", "score", "suggest", "write_blocks",
]
