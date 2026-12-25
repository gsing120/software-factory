"""Deterministic Ban Guard and monotonic ratchet gate.

Enforces repo-configurable ban rules in Brake 1 using Python 3.11+ standard
library only (zero third-party runtime dependencies). Supports regex, Python
AST, and token/lexer comment auditing across diff-added lines, changed files,
and whole-repo monotonic ratchets.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import tokenize
import tomllib
from typing import Any

from .config import ConfigError, TomlValue, nearest, typed_value
from .ids import RuleId
from .lifecycle import VOCAB
from .models import GateResult
from .ratchets import is_lane

RULES_SCHEMA_VERSION = "1.0"
MAX_OUTPUT_TAIL_CHARS = 4000
DEFAULT_PACKS: tuple[str, ...] = ("agent-hygiene", "python-stdlib", "ts-react")

IGNORED_DIRS: frozenset[str] = frozenset({
    ".git",
    ".factory",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".rattle-cache",
})

_C_STYLE_EXTS: frozenset[str] = frozenset({
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".java",
    ".cs",
})

_PYTHON_EXTS: frozenset[str] = frozenset({".py", ".pyi"})
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_HUNK_OLD_RE = re.compile(r"^@@ -\d+(?:,(\d+))? ")
_SHELL_SUBPROCESS_CALLS: frozenset[str] = frozenset({
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _toml_string(value: str) -> str:
    """Encode any string as a guaranteed-valid TOML basic string."""
    return json.dumps(value, ensure_ascii=False)


def _toml_str_array(values: Sequence[str]) -> str:
    if not values:
        return "[]"
    if len(values) == 1 and len(values[0]) < 80:
        return f"[{_toml_string(values[0])}]"
    items = ",\n".join(f"  {_toml_string(v)}" for v in values)
    return f"[\n{items},\n]"


def _as_str_tuple(raw: TomlValue, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if raw is None:
        return default
    if isinstance(raw, str):
        return (raw,) if raw else ()
    return tuple(str(item) for item in raw)


def _as_opt_int(raw: TomlValue) -> int | None:
    if raw is None or raw == "":
        return None
    return int(raw)


@dataclass
class BanRule:
    """One deterministic ban or monotonic ratchet rule."""

    id: str
    severity: str = "error"
    engine: str = "regex"
    scope: str = "diff_added"
    file_globs: tuple[str, ...] = ("**/*",)
    patterns: tuple[str, ...] = ()
    ast_check: str = ""
    banned_calls: tuple[str, ...] = ()
    allow_prefixes: tuple[str, ...] = ()
    max_count: int | None = None
    initial_count: int | None = None
    message: str = ""
    origin_lesson_id: str = ""
    test_positive: str = ""
    test_negative: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "severity": self.severity,
            "engine": self.engine,
            "scope": self.scope,
            "file_globs": list(self.file_globs),
            "patterns": list(self.patterns),
            "ast_check": self.ast_check,
            "banned_calls": list(self.banned_calls),
            "allow_prefixes": list(self.allow_prefixes),
            "max_count": self.max_count,
            "initial_count": self.initial_count,
            "message": self.message,
            "origin_lesson_id": self.origin_lesson_id,
            "test_positive": self.test_positive,
            "test_negative": self.test_negative,
        }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BanRule:
        return cls(
            id=RuleId(str(data["id"])),
            severity=str(data.get("severity", "error")),
            engine=str(data.get("engine", "regex")),
            scope=str(data.get("scope", "diff_added")),
            file_globs=_as_str_tuple(data.get("file_globs"), ("**/*",)),
            patterns=_as_str_tuple(data.get("patterns"), ()),
            ast_check=str(data.get("ast_check", "")),
            banned_calls=_as_str_tuple(data.get("banned_calls"), ()),
            allow_prefixes=_as_str_tuple(data.get("allow_prefixes"), ()),
            max_count=_as_opt_int(data.get("max_count")),
            initial_count=_as_opt_int(data.get("initial_count")),
            message=str(data.get("message", "")),
            origin_lesson_id=str(data.get("origin_lesson_id", "")),
            test_positive=str(data.get("test_positive", "")),
            test_negative=str(data.get("test_negative", "")),
        )

    def to_toml_block(self) -> str:
        """Serialize this rule as a valid TOML ``[[rules]]`` table entry."""
        lines = [
            "[[rules]]",
            f"id = {_toml_string(self.id)}",
            f"severity = {_toml_string(self.severity)}",
            f"engine = {_toml_string(self.engine)}",
            f"scope = {_toml_string(self.scope)}",
            f"file_globs = {_toml_str_array(self.file_globs)}",
        ]
        if self.patterns:
            lines.append(f"patterns = {_toml_str_array(self.patterns)}")
        if self.ast_check:
            lines.append(f"ast_check = {_toml_string(self.ast_check)}")
        if self.banned_calls:
            lines.append(f"banned_calls = {_toml_str_array(self.banned_calls)}")
        if self.allow_prefixes:
            lines.append(f"allow_prefixes = {_toml_str_array(self.allow_prefixes)}")
        if self.max_count is not None:
            lines.append(f"max_count = {int(self.max_count)}")
        if self.initial_count is not None:
            lines.append(f"initial_count = {int(self.initial_count)}")
        lines.append(f"message = {_toml_string(self.message)}")
        if self.origin_lesson_id:
            lines.append(f"origin_lesson_id = {_toml_string(self.origin_lesson_id)}")
        if self.test_positive:
            lines.append(f"test_positive = {_toml_string(self.test_positive)}")
        if self.test_negative:
            lines.append(f"test_negative = {_toml_string(self.test_negative)}")
        return "\n".join(lines)


@dataclass
class BanViolation:
    """One deterministic ban violation with root-cause remediation guidance."""

    rule_id: str
    severity: str
    file: str
    line: int
    snippet: str
    message: str
    origin_lesson_id: str = ""
    in_diff: bool = True

    def format_lint(self) -> str:
        clean_snippet = " ".join(self.snippet.strip().splitlines())
        if len(clean_snippet) > 120:
            clean_snippet = clean_snippet[:117] + "..."
        clean_msg = " ".join(self.message.strip().splitlines())
        return f"[{self.rule_id}] {self.file}:{self.line} | matched: {clean_snippet} | FIX: {clean_msg}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "snippet": self.snippet,
            "message": self.message,
            "origin_lesson_id": self.origin_lesson_id,
            "in_diff": self.in_diff,
        }


@dataclass
class BanReport:
    """Aggregate report returned alongside ``GateResult`` by ``check_bans``."""

    passed: bool
    rules_checked: int
    violations: list[BanViolation] = field(default_factory=list)
    ratchet_status: dict[str, dict[str, int]] = field(default_factory=dict)
    duration_s: float = 0.0
    triggered_lesson_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rules_checked": self.rules_checked,
            "violations": [v.to_dict() for v in self.violations],
            "ratchet_status": {k: dict(v) for k, v in self.ratchet_status.items()},
            "duration_s": round(self.duration_s, 4),
            "triggered_lesson_ids": list(self.triggered_lesson_ids),
        }


BUILTIN_PACKS: dict[str, tuple[BanRule, ...]] = {
    "agent-hygiene": (
        BanRule(
            id="AGENT-TODO-SHIPPED",
            severity="error",
            engine="comment_audit",
            scope="diff_added",
            file_globs=("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx", "**/*.go", "**/*.rs"),
            patterns=(r"(?i)\b(?:TODO|FIXME|XXX)\b",),
            message=(
                "Do not ship unfinished TODO/FIXME/XXX placeholders in comments. "
                "Complete the implementation before merging or track follow-up scope in a dedicated work order."
            ),
            test_positive="# TODO: finish implementing error handling later\nresult = 1\n",
            test_negative='label = "TODO: user-facing checklist item"\n# Validate payload before saving\n',
        ),
        BanRule(
            id="AGENT-EXPLANATORY-COMMENT",
            severity="error",
            engine="comment_audit",
            scope="diff_added",
            file_globs=("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx", "**/*.go", "**/*.rs"),
            patterns=(
                r"(?i)^(?:#|//|/\*+)\s*(?:fix|fixed|workaround|hack|kludge|changed|updated)\b",
                r"(?i)^(?:#|//|/\*+)\s*(?:note\s*:\s*)?(?:we\s+do\s+this\s+because|this\s+is\s+a\s+(?:hack|workaround))\b",
            ),
            message=(
                "Agents weaponize narrative/workaround comments ('# Fix:', '# workaround', '# hack', '# changed', '# note: we do this because') "
                "to excuse brittle patches instead of fixing root causes. Remove the apology comment and fix the underlying code, types, or contract."
            ),
            test_positive="# Fix: workaround because caller sometimes passes None\nvalue = item or 0\n",
            test_negative="# RFC 9110 section 12.5: retry only idempotent HTTP methods\nvalue = retry(req)\n",
        ),
        BanRule(
            id="AGENT-HARDCODED-HOME",
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=(
                "**/*.py",
                "**/*.ts",
                "**/*.tsx",
                "**/*.js",
                "**/*.jsx",
                "**/*.go",
                "**/*.rs",
                "!tests/**",
                "!**/test_*.py",
                "!**/*_test.py",
                "!**/*.test.ts",
                "!**/*.test.tsx",
                "!**/*.spec.ts",
            ),
            patterns=(
                r"/Users/[A-Za-z0-9._-]+/",
                r"/home/[A-Za-z0-9._-]+/",
            ),
            message=(
                "Hardcoded machine-specific home paths (/Users/... or /home/...) break CI and other developers' environments. "
                "Use Path.home(), environment variables, or paths relative to the workspace root."
            ),
            test_positive='DATA_DIR = "/Users' + '/alice/workspace/data"\n',
            test_negative='DATA_DIR = Path.home() / "workspace" / "data"\n',
        ),
        BanRule(
            id="AGENT-LINT-SUPPRESS",
            severity="error",
            engine="comment_audit",
            scope="diff_added",
            file_globs=("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"),
            patterns=(
                r"(?i)#\s*noqa\b",
                r"(?i)#\s*type:\s*ignore\b",
                r"(?i)(?://|/\*)\s*eslint-disable\b",
                r"(?i)(?://|/\*)\s*@ts-(?:ignore|nocheck)\b",
            ),
            message=(
                "Do not silence linters or type checkers (# noqa, # type: ignore, eslint-disable, @ts-ignore, @ts-nocheck). "
                "Fix the underlying type mismatch or lint defect directly."
            ),
            test_positive="result = untyped_call()  # type: ignore\n",
            test_negative="result: int = typed_call()  # Explicit integer return contract\n",
        ),
    ),
    "python-stdlib": (
        BanRule(
            id="PY-SILENT-EXCEPT",
            severity="error",
            engine="python_ast",
            ast_check="bare_or_silent_except",
            scope="diff_added",
            file_globs=("**/*.py",),
            message=(
                "Bare 'except:' or silent exception swallowing ('except ...: pass / ... / continue') hides real failures from the self-healing loop. "
                "Catch specific exception types and log, handle, or re-raise explicitly."
            ),
            test_positive="try:\n    run_step()\nexcept Exception:\n    pass\n",
            test_negative="try:\n    run_step()\nexcept OSError as exc:\n    report_error(exc)\n    return False\n",
        ),
        BanRule(
            id="PY-SLEEP-IN-TESTS",
            severity="error",
            engine="python_ast",
            ast_check="banned_call",
            banned_calls=("time.sleep", "sleep"),
            scope="diff_added",
            file_globs=("tests/**/*.py", "**/test_*.py"),
            message=(
                "Using time.sleep() in tests introduces timing races and slows down verification. "
                "Synchronize with deterministic events, fake clocks, or direct state assertions instead."
            ),
            test_positive="import time\ntime.sleep(0.25)\n",
            test_negative="ready_event.wait(timeout=1.0)\n",
        ),
        BanRule(
            id="PY-ZERO-DEP-IMPORT",
            severity="error",
            engine="python_ast",
            ast_check="non_stdlib_import",
            allow_prefixes=("software_factory",),
            scope="diff_added",
            file_globs=("software_factory/**/*.py",),
            message=(
                "software_factory must stay Python 3.11+ standard library only with zero third-party runtime dependencies. "
                "Replace third-party imports with stdlib modules (urllib, tomllib, sqlite3, ast, subprocess)."
            ),
            test_positive="import requests\n",
            test_negative="import urllib.request\nfrom software_factory.models import GateResult\n",
        ),
    ),
    "ts-react": (
        BanRule(
            id="TS-NO-SET-TIMEOUT",
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=("**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"),
            patterns=(
                r"\bsetTimeout\s*\(",
                r"\bsetInterval\s*\(",
            ),
            message=(
                "Imperative setTimeout/setInterval timers cause race conditions, leaked handles, and flaky UI behavior. "
                "Drive transitions from explicit events, awaited promises, or deterministic state machines."
            ),
            test_positive="setTimeout(() => refreshPanel(), 250);\n",
            test_negative="await refreshPanel();\n",
        ),
        BanRule(
            id="TS-NO-USE-EFFECT",
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=("**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"),
            patterns=(r"\buseEffect\s*\(",),
            message=(
                "useEffect triggers hidden synchronization cascades, double-invocations, and stale closures. "
                "Derive state directly during render or trigger side effects in explicit event handlers and controllers."
            ),
            test_positive="useEffect(() => { setTotal(items.length); }, [items]);\n",
            test_negative="const total = items.length;\n",
        ),
    ),
}


def _builtin_rule_map() -> dict[str, BanRule]:
    mapping: dict[str, BanRule] = {}
    for pack_rules in BUILTIN_PACKS.values():
        for rule in pack_rules:
            mapping[rule.id] = rule
    return mapping


def _normalize_rel_path(path: str) -> str:
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def parse_added_lines(diff_text: str) -> dict[str, dict[int, str]]:
    """Parse a unified diff into ``{rel_path: {line_no: line_content}}``."""
    added: dict[str, dict[int, str]] = {}
    if not diff_text:
        return added

    current_file: str | None = None
    new_line: int | None = None
    old_left = new_left = 0

    # Split on "\n" only, as git does: form feeds and friends are content, not line breaks.
    for raw_line in diff_text.split("\n"):
        raw_line = raw_line.removesuffix("\r")
        if raw_line.startswith("diff --git "):
            current_file = None
            new_line = None
            old_left = new_left = 0
            continue
        in_hunk = old_left > 0 or new_left > 0
        if not in_hunk and raw_line.startswith("--- "):
            continue
        if not in_hunk and raw_line.startswith("+++ "):
            target = raw_line[4:].split("\t", 1)[0].strip()
            if target.startswith('"') and target.endswith('"') and len(target) >= 2:
                target = target[1:-1]
            if target == "/dev/null":
                current_file = None
            else:
                if target.startswith("b/"):
                    target = target[2:]
                current_file = _normalize_rel_path(target)
            new_line = None
            continue
        match = _HUNK_HEADER_RE.match(raw_line)
        if match:
            new_line = int(match.group(1))
            new_left = int(match.group(2)) if match.group(2) is not None else 1
            counts = _HUNK_OLD_RE.match(raw_line)
            old_left = int(counts.group(1)) if counts and counts.group(1) is not None else 1
            continue
        if new_line is None or not raw_line or raw_line.startswith("\\"):
            continue
        # Hunk counts advance even for a deleted file, or the next header reads as content.
        if raw_line.startswith("-"):
            old_left -= 1
            continue
        if raw_line.startswith("+"):
            if current_file is not None:
                added.setdefault(current_file, {})[new_line] = raw_line[1:]
        else:
            old_left -= 1
        new_line += 1
        new_left -= 1

    return added


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    norm = _normalize_rel_path(pattern)
    parts: list[str] = ["^"]
    idx = 0
    length = len(norm)
    while idx < length:
        if norm[idx:idx + 3] == "**/":
            parts.append("(?:.+/)?")
            idx += 3
        elif norm[idx:idx + 3] == "/**":
            parts.append("(?:/.*)?")
            idx += 3
        elif norm[idx:idx + 2] == "**":
            parts.append(".*")
            idx += 2
        elif norm[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif norm[idx] == "?":
            parts.append("[^/]")
            idx += 1
        elif norm[idx] == "[":
            end = norm.find("]", idx + 1)
            if end == -1:
                parts.append(re.escape("["))
                idx += 1
            else:
                content = norm[idx + 1:end]
                if content.startswith("!"):
                    content = "^" + content[1:]
                parts.append(f"[{content}]")
                idx = end + 1
        else:
            parts.append(re.escape(norm[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def _match_single_glob(rel_path: str, pattern: str) -> bool:
    norm_pat = _normalize_rel_path(pattern)
    if not norm_pat:
        return False
    regex = _glob_to_regex(norm_pat)
    if regex.match(rel_path):
        return True
    if "/" not in norm_pat:
        basename = rel_path.rsplit("/", 1)[-1]
        return bool(regex.match(basename))
    return False


def match_file_globs(rel_path: str, globs: Sequence[str]) -> bool:
    """Match a repo-relative POSIX path against globs (supports ``**`` and ``!`` excludes)."""
    norm_path = _normalize_rel_path(rel_path)
    if not globs:
        return True

    includes: list[str] = []
    excludes: list[str] = []
    for raw in globs:
        pat = raw.strip()
        if not pat:
            continue
        if pat.startswith("!"):
            excludes.append(pat[1:])
        else:
            includes.append(pat)

    if includes and not any(_match_single_glob(norm_path, p) for p in includes):
        return False
    if any(_match_single_glob(norm_path, p) for p in excludes):
        return False
    return True


def _extract_python_comments_fallback(source: str, min_line: int = 1) -> list[tuple[int, str]]:
    """Fallback scanner for incomplete Python snippets where tokenize hits EOF."""
    comments: list[tuple[int, str]] = []
    for line_no, line in enumerate(source.splitlines(), start=1):
        if line_no < min_line:
            continue
        in_single = False
        in_double = False
        escaped = False
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and (in_single or in_double):
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double:
                comments.append((line_no, line[idx:]))
                break
    return comments


def _extract_python_comments(source: str) -> list[tuple[int, str]]:
    comments: list[tuple[int, str]] = []
    last_line = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            last_line = max(last_line, tok.end[0])
            if tok.type == tokenize.COMMENT:
                comments.append((tok.start[0], tok.string))
    except (tokenize.TokenError, IndentationError):
        seen_lines = {ln for ln, _ in comments}
        for ln, text in _extract_python_comments_fallback(source, min_line=max(1, last_line)):
            if ln not in seen_lines:
                comments.append((ln, text))
    return comments


def _is_rust_char_literal(source: str, idx: int) -> bool:
    """Distinguish Rust char literals ('x', '\\n') from lifetime ticks ('a)."""
    length = len(source)
    if idx + 2 >= length:
        return False
    if source[idx + 1] == "\\":
        close = source.find("'", idx + 3)
        return close != -1 and (close - idx) <= 10 and "\n" not in source[idx:close]
    return source[idx + 2] == "'" and source[idx + 1] != "\n"


def _extract_c_style_comments(source: str, is_rust: bool = False) -> list[tuple[int, str]]:
    """Extract ``//`` and ``/* ... */`` comments while skipping string literals."""
    comments: list[tuple[int, str]] = []
    idx = 0
    length = len(source)
    line = 1
    state = "normal"

    while idx < length:
        ch = source[idx]
        nxt = source[idx + 1] if idx + 1 < length else ""

        if state == "normal":
            if ch == "\n":
                line += 1
                idx += 1
            elif ch == '"':
                state = "double"
                idx += 1
            elif ch == "'":
                if not is_rust or _is_rust_char_literal(source, idx):
                    state = "single"
                idx += 1
            elif ch == "`":
                state = "backtick"
                idx += 1
            elif ch == "/" and nxt == "/":
                start = idx
                start_line = line
                idx += 2
                while idx < length and source[idx] != "\n":
                    idx += 1
                comments.append((start_line, source[start:idx]))
            elif ch == "/" and nxt == "*":
                start = idx
                start_line = line
                idx += 2
                while idx < length:
                    if source[idx] == "*" and idx + 1 < length and source[idx + 1] == "/":
                        idx += 2
                        break
                    if source[idx] == "\n":
                        line += 1
                    idx += 1
                raw_block = source[start:idx]
                block_lines = raw_block.splitlines()
                if len(block_lines) <= 1:
                    comments.append((start_line, raw_block))
                else:
                    for offset, piece in enumerate(block_lines):
                        if piece.strip():
                            comments.append((start_line + offset, piece))
            else:
                idx += 1
        elif state in ("single", "double"):
            quote = "'" if state == "single" else '"'
            if ch == "\\":
                if nxt == "\n":
                    line += 1
                idx += 2
            elif ch == quote:
                state = "normal"
                idx += 1
            elif ch == "\n":
                state = "normal"
                line += 1
                idx += 1
            else:
                idx += 1
        elif state == "backtick":
            if ch == "\\":
                if nxt == "\n":
                    line += 1
                idx += 2
            elif ch == "`":
                state = "normal"
                idx += 1
            elif ch == "\n":
                line += 1
                idx += 1
            else:
                idx += 1

    return comments


def extract_comments(path_hint: str, source: str) -> list[tuple[int, str]]:
    """Extract 1-indexed ``(line_no, comment_text)`` pairs ignoring string literals."""
    ext = Path(path_hint).suffix.lower()
    if ext in _C_STYLE_EXTS:
        return _extract_c_style_comments(source, is_rust=(ext == ".rs"))
    if ext in _PYTHON_EXTS or not ext:
        return _extract_python_comments(source)
    return _extract_python_comments_fallback(source)


def _merge_rule_override(base: BanRule, raw: dict[str, TomlValue]) -> BanRule:
    merged = base.to_dict()
    for key, value in raw.items():
        merged[key] = value
    return BanRule.from_dict(merged)


_RULE_CHOICES: dict[str, tuple[str, ...]] = {
    "severity": ("error", "warning"),
    "engine": ("regex", "python_ast", "comment_audit"),
    "scope": ("diff_added", "changed_files", "repo_ratchet"),
}
_RULE_LISTS = ("file_globs", "patterns", "banned_calls", "allow_prefixes")
_RULE_COUNTS = ("max_count", "initial_count")


def _check_rule_entry(entry: TomlValue) -> dict[str, TomlValue]:
    if not isinstance(entry, dict) or not entry.get("id"):
        raise ConfigError("rules", "id", "is missing: every [[rules]] entry needs an id")
    name = f"rule {entry['id']}"
    known = [f.name for f in fields(BanRule)]
    for key, value in entry.items():
        if key not in known:
            raise ConfigError("rules", key, f"is not a setting in {name}.{nearest(key, known)}")
        if key in _RULE_COUNTS:
            typed_value("rules", f"{name} {key}", value, "int")
        elif key in _RULE_LISTS:
            if not isinstance(value, str):
                typed_value("rules", f"{name} {key}", value, "tuple[str, ...]")
        else:
            typed_value("rules", f"{name} {key}", value, "str")
        if key in _RULE_CHOICES and value not in _RULE_CHOICES[key]:
            raise ConfigError("rules", key, f"in {name} must be one of: {', '.join(_RULE_CHOICES[key])}")
    return entry


def parse_rules_toml(text: str) -> list[dict[str, TomlValue]]:
    """Validate the ``[[rules]]`` entries of a rules file. A typo never drops a rule quietly."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError("rules", "rules.toml", f"is not valid TOML: {exc}") from exc
    for key in data:
        if key not in ("schema_version", "rules"):
            raise ConfigError("rules", key, f"is not part of a rules file.{nearest(key, ('schema_version', 'rules'))}")
    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list):
        raise ConfigError("rules", "rules", "must be a [[rules]] array of tables")
    return [_check_rule_entry(entry) for entry in raw_rules]


def _load_rules_toml_only(rules_path: Path) -> list[dict[str, Any]]:
    if not rules_path.is_file():
        return []
    return parse_rules_toml(rules_path.read_text(encoding="utf-8"))


def _merge_packs(entries: Sequence[dict[str, TomlValue]], packs: Sequence[str]) -> list[BanRule]:
    by_id: dict[str, BanRule] = {}
    for pack_name in packs:
        for rule in BUILTIN_PACKS.get(pack_name, ()):
            by_id[rule.id] = rule

    all_builtins = _builtin_rule_map()
    for raw in entries:
        rule_id = str(raw["id"])
        base = by_id.get(rule_id) or all_builtins.get(rule_id)
        if base is not None:
            by_id[rule_id] = _merge_rule_override(base, raw)
        else:
            by_id[rule_id] = BanRule.from_dict(raw)

    return list(by_id.values())


def rules_from_text(text: str, packs: Sequence[str] = DEFAULT_PACKS) -> list[BanRule]:
    """The same merge as ``load_ban_rules`` for rules held in memory, e.g. from a base commit."""
    return _merge_packs(parse_rules_toml(text), packs)


def load_ban_rules(
    repo_root: Path,
    packs: Sequence[str] = DEFAULT_PACKS,
    rules_file: str = ".factory/rules.toml",
) -> list[BanRule]:
    """Load built-in pack rules merged with repo overrides from ``.factory/rules.toml``."""
    rules_path = Path(rules_file) if Path(rules_file).is_absolute() else Path(repo_root) / rules_file
    return _merge_packs(_load_rules_toml_only(rules_path), packs)


def save_rules_file(path: Path, rules: Sequence[BanRule]) -> Path:
    """Write rules to TOML and validate roundtrip with ``tomllib.loads``."""
    target = Path(path)
    blocks = [
        "# Deterministic Ban Guard rules and monotonic ratchets",
        f'schema_version = "{RULES_SCHEMA_VERSION}"',
    ]
    for rule in rules:
        blocks.append("")
        blocks.append(rule.to_toml_block())
    content = "\n".join(blocks).rstrip() + "\n"

    parsed = tomllib.loads(content)
    parsed_rules = parsed.get("rules", [])
    if len(parsed_rules) != len(rules):
        raise ValueError(
            f"TOML roundtrip mismatch: wrote {len(rules)} rule(s), parsed {len(parsed_rules)}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def upsert_rule_in_file(path: Path, rule: BanRule) -> Path:
    """Insert or replace one ``BanRule`` in a TOML rules file."""
    target = Path(path)
    existing_raw = _load_rules_toml_only(target)
    all_builtins = _builtin_rule_map()
    existing_rules: list[BanRule] = []
    replaced = False

    for raw in existing_raw:
        rid = str(raw["id"])
        if rid == rule.id:
            existing_rules.append(rule)
            replaced = True
        else:
            base = all_builtins.get(rid)
            existing_rules.append(_merge_rule_override(base, raw) if base else BanRule.from_dict(raw))

    if not replaced:
        existing_rules.append(rule)

    return save_rules_file(target, existing_rules)


def _is_silent_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Pass, ast.Continue)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return stmt.value.value is Ellipsis
    return False


def _dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _build_import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                aliases[bound] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                aliases[bound] = f"{node.module}.{alias.name}"
    return aliases


def _resolve_call_name(raw_name: str, aliases: dict[str, str]) -> str:
    if not raw_name:
        return ""
    head, sep, tail = raw_name.partition(".")
    if head in aliases:
        resolved_head = aliases[head]
        return f"{resolved_head}.{tail}" if sep else resolved_head
    return raw_name


def _is_dynamic_command_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.JoinedStr):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mod)):
        return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "format":
        return True
    return False


def _string_literals(node: ast.expr) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.Set, ast.List)):
        return [text for item in node.elts for text in _string_literals(item)]
    return []


def _vocab_typos(tree: ast.AST) -> list[tuple[int, int]]:
    """Lines where a state field meets a word that no lifecycle knows."""
    spans: list[tuple[int, int]] = []

    def judge(node: ast.AST, field: str, value: ast.expr) -> None:
        if any(word not in VOCAB[field] for word in _string_literals(value)):
            spans.append((node.lineno, node.end_lineno or node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            for side in sides:
                if isinstance(side, ast.Attribute) and side.attr in VOCAB:
                    for other in sides:
                        judge(node, side.attr, other)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr in VOCAB:
                    judge(node, target.attr, node.value)
        elif isinstance(node, ast.keyword) and node.arg in VOCAB:
            judge(node.value, node.arg, node.value)
    return sorted(set(spans))


def _written_state_fields(target: ast.expr) -> int:
    if isinstance(target, (ast.Tuple, ast.List)):
        return sum(_written_state_fields(item) for item in target.elts)
    if isinstance(target, ast.Starred):
        return _written_state_fields(target.value)
    if isinstance(target, ast.Attribute):
        return int(target.attr in VOCAB)
    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute):
        key = target.slice
        return int(target.value.attr == "__dict__" and isinstance(key, ast.Constant) and key.value in VOCAB)
    return 0


def _state_assignments(tree: ast.AST) -> list[tuple[int, int]]:
    """Writes to a state field that do not go through the transition table."""
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        written = 0
        if isinstance(node, ast.Assign):
            written = sum(_written_state_fields(target) for target in node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            written = _written_state_fields(node.target)
        elif (
            isinstance(node, ast.Call)
            and _dotted_name(node.func) == "setattr"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in VOCAB
        ):
            written = 1
        if written:
            spans.extend([(node.lineno, node.end_lineno or node.lineno)] * written)
    return spans


def _scan_python_ast(
    rel_path: str,
    source: str,
    rule: BanRule,
) -> list[tuple[int, int, str]]:
    """Return ``(start_line, end_line, snippet)`` matches for Python AST rules."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return []

    lines = source.splitlines()

    def line_text(ln: int) -> str:
        if 1 <= ln <= len(lines):
            return lines[ln - 1].strip()
        return ""

    hits: list[tuple[int, int, str]] = []
    check = rule.ast_check

    if check == "bare_or_silent_except":
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_bare = node.type is None
                is_silent = bool(node.body) and all(_is_silent_stmt(stmt) for stmt in node.body)
                if is_bare or is_silent:
                    end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                    body_preview = line_text(node.body[0].lineno) if node.body else ""
                    header = line_text(node.lineno)
                    snippet = f"{header} {body_preview}".strip() if body_preview and end_ln > node.lineno else header
                    hits.append((node.lineno, end_ln, snippet))

    elif check == "non_stdlib_import":
        stdlib = sys.stdlib_module_names
        allowed = tuple(rule.allow_prefixes)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    full_name = alias.name
                    top = full_name.split(".")[0]
                    if top in stdlib or any(full_name == p or full_name.startswith(p + ".") or top == p for p in allowed):
                        continue
                    end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                    hits.append((node.lineno, end_ln, line_text(node.lineno)))
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 or not node.module:
                    continue
                full_name = node.module
                top = full_name.split(".")[0]
                if top in stdlib or any(full_name == p or full_name.startswith(p + ".") or top == p for p in allowed):
                    continue
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                hits.append((node.lineno, end_ln, line_text(node.lineno)))

    elif check == "banned_call":
        banned = set(rule.banned_calls)
        aliases = _build_import_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                raw_name = _dotted_name(node.func)
                resolved = _resolve_call_name(raw_name, aliases)
                if raw_name in banned or resolved in banned:
                    end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                    hits.append((node.lineno, end_ln, line_text(node.lineno)))

    elif check == "shell_true_fstring":
        aliases = _build_import_aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            raw_name = _dotted_name(node.func)
            resolved = _resolve_call_name(raw_name, aliases)
            cmd_expr: ast.expr | None = None
            is_shell_call = False
            if resolved in _SHELL_SUBPROCESS_CALLS or raw_name in _SHELL_SUBPROCESS_CALLS:
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        is_shell_call = True
                    elif kw.arg == "args":
                        cmd_expr = kw.value
                if cmd_expr is None and node.args:
                    cmd_expr = node.args[0]
            elif resolved == "os.system" or raw_name == "os.system":
                is_shell_call = True
                if node.args:
                    cmd_expr = node.args[0]
            if is_shell_call and cmd_expr is not None and _is_dynamic_command_expr(cmd_expr):
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                hits.append((node.lineno, end_ln, line_text(node.lineno)))

    elif check in ("vocab_literal", "lifecycle_assign") and not is_lane(rel_path):
        finder = _vocab_typos if check == "vocab_literal" else _state_assignments
        hits.extend((line, end, line_text(line)) for line, end in finder(tree))

    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


def scan_file_for_rule(
    rel_path: str,
    source: str,
    rule: BanRule,
    added_lines: dict[int, str] | None = None,
) -> list[BanViolation]:
    """Evaluate one rule against one file's source, honoring rule scope."""
    norm_path = _normalize_rel_path(rel_path)
    if not match_file_globs(norm_path, rule.file_globs):
        return []

    violations: list[BanViolation] = []

    if rule.engine == "regex":
        compiled = [re.compile(pat) for pat in rule.patterns if pat]
        if not compiled:
            return []
        for line_no, line_text in enumerate(source.replace("\r\n", "\n").split("\n"), start=1):
            in_added = added_lines is not None and line_no in added_lines
            if rule.scope == "diff_added" and added_lines is not None and not in_added:
                continue
            for regex in compiled:
                if regex.search(line_text):
                    in_diff = in_added if rule.scope == "repo_ratchet" else (added_lines is None or in_added)
                    violations.append(
                        BanViolation(
                            rule_id=rule.id,
                            severity=rule.severity,
                            file=norm_path,
                            line=line_no,
                            snippet=line_text.strip(),
                            message=rule.message,
                            origin_lesson_id=rule.origin_lesson_id,
                            in_diff=in_diff,
                        )
                    )
                    break

    elif rule.engine == "comment_audit":
        compiled = [re.compile(pat) for pat in rule.patterns if pat]
        if not compiled:
            return []
        for line_no, comment_text in extract_comments(norm_path, source):
            in_added = added_lines is not None and line_no in added_lines
            if rule.scope == "diff_added" and added_lines is not None and not in_added:
                continue
            for regex in compiled:
                if regex.search(comment_text):
                    in_diff = in_added if rule.scope == "repo_ratchet" else (added_lines is None or in_added)
                    violations.append(
                        BanViolation(
                            rule_id=rule.id,
                            severity=rule.severity,
                            file=norm_path,
                            line=line_no,
                            snippet=comment_text.strip(),
                            message=rule.message,
                            origin_lesson_id=rule.origin_lesson_id,
                            in_diff=in_diff,
                        )
                    )
                    break

    elif rule.engine == "python_ast":
        for start_ln, end_ln, snippet in _scan_python_ast(norm_path, source, rule):
            if added_lines is None:
                in_diff = rule.scope != "repo_ratchet"
                report_ln = start_ln
            else:
                matched_lines = [ln for ln in range(start_ln, end_ln + 1) if ln in added_lines]
                in_diff = bool(matched_lines)
                report_ln = start_ln if start_ln in added_lines else (matched_lines[0] if matched_lines else start_ln)
            if rule.scope == "diff_added" and added_lines is not None and not in_diff:
                continue
            violations.append(
                BanViolation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    file=norm_path,
                    line=report_ln,
                    snippet=snippet,
                    message=rule.message,
                    origin_lesson_id=rule.origin_lesson_id,
                    in_diff=in_diff,
                )
            )

    return violations


def _iter_repo_files(repo_root: Path) -> list[tuple[str, Path]]:
    root = Path(repo_root).resolve()
    found: list[tuple[str, Path]] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            file_path = Path(dirpath) / filename
            rel_path = file_path.relative_to(root).as_posix()
            found.append((rel_path, file_path))
    return found


def _read_text_file(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace")


def _reconstruct_source_from_added(added_lines: dict[int, str]) -> str:
    max_ln = max(added_lines.keys(), default=0)
    if max_ln <= 0:
        return ""
    buf = [""] * max_ln
    for ln, text in added_lines.items():
        if ln >= 1:
            buf[ln - 1] = text
    return "\n".join(buf) + "\n"


def scan_repo_baseline(
    repo_root: Path,
    rule: BanRule,
    added_by_file: dict[str, dict[int, str]] | None = None,
) -> list[BanViolation]:
    """Scan all matching repository files for a rule, skipping ignored directories."""
    violations: list[BanViolation] = []
    seen_files: set[str] = set()

    for rel_path, file_path in _iter_repo_files(repo_root):
        if not match_file_globs(rel_path, rule.file_globs):
            continue
        source = _read_text_file(file_path)
        if source is None:
            continue
        seen_files.add(rel_path)
        file_added = added_by_file.get(rel_path) if added_by_file is not None else None
        violations.extend(scan_file_for_rule(rel_path, source, rule, added_lines=file_added))

    if added_by_file:
        for rel_path, added_lines in sorted(added_by_file.items()):
            if rel_path in seen_files or not match_file_globs(rel_path, rule.file_globs):
                continue
            source = _reconstruct_source_from_added(added_lines)
            violations.extend(scan_file_for_rule(rel_path, source, rule, added_lines=added_lines))

    return violations


def _unparseable(
    root: Path, added_by_file: dict[str, dict[int, str]], rules: Sequence[BanRule]
) -> list[BanViolation]:
    """Changed Python files that AST rules apply to but cannot read."""
    found: list[BanViolation] = []
    ast_globs = [rule.file_globs for rule in rules if rule.engine == "python_ast"]
    for rel_path in sorted(added_by_file):
        target = root / rel_path
        if Path(rel_path).suffix not in _PYTHON_EXTS or not target.is_file():
            continue
        if not any(match_file_globs(rel_path, globs) for globs in ast_globs):
            continue
        source = _read_text_file(target)
        if source is None:
            continue
        try:
            ast.parse(source, filename=rel_path)
        except (SyntaxError, ValueError) as exc:
            found.append(BanViolation(
                rule_id="SF-UNPARSEABLE",
                severity="error",
                file=rel_path,
                line=getattr(exc, "lineno", None) or 1,
                snippet="",
                message="This file does not parse, so the AST rules cannot see into it. Fix the syntax error.",
                origin_lesson_id="",
                in_diff=True,
            ))
    return found


def check_bans(
    worktree_path: Path,
    diff_text: str = "",
    rules: Sequence[BanRule] | None = None,
    *,
    packs: Sequence[str] = DEFAULT_PACKS,
    rules_file: str = ".factory/rules.toml",
) -> tuple[GateResult, BanReport]:
    """Run deterministic ban rules and monotonic ratchets against a worktree/diff."""
    start = time.monotonic()
    root = Path(worktree_path).resolve()
    active_rules = list(rules) if rules is not None else load_ban_rules(root, packs=packs, rules_file=rules_file)
    added_by_file = parse_added_lines(diff_text)

    violations: list[BanViolation] = []
    ratchet_status: dict[str, dict[str, int]] = {}
    ratchet_failures: list[str] = []

    for rule in active_rules:
        if rule.scope in ("diff_added", "changed_files"):
            for rel_path, added_lines in sorted(added_by_file.items()):
                if not match_file_globs(rel_path, rule.file_globs):
                    continue
                target = root / rel_path
                source = _read_text_file(target) if target.is_file() else _reconstruct_source_from_added(added_lines)
                if source is None:
                    continue
                violations.extend(scan_file_for_rule(rel_path, source, rule, added_lines=added_lines))

        elif rule.scope == "repo_ratchet":
            all_hits = scan_repo_baseline(root, rule, added_by_file=added_by_file)
            total_count = len(all_hits)
            max_c = rule.max_count if rule.max_count is not None else 0
            init_c = rule.initial_count if rule.initial_count is not None else max_c
            delta = total_count - max_c
            ratchet_status[rule.id] = {
                "current": total_count,
                "max_count": max_c,
                "initial_count": init_c,
                "delta": delta,
            }
            in_diff_hits = [hit for hit in all_hits if hit.in_diff]
            if in_diff_hits:
                violations.extend(in_diff_hits)
            if total_count > max_c:
                ratchet_failures.append(
                    f"[{rule.id}] RATCHET EXCEEDED: {total_count} violation(s) > max_count {max_c} "
                    f"(initial={init_c}, delta=+{delta}) | FIX: {' '.join(rule.message.split())}"
                )
                if not in_diff_hits:
                    violations.extend(all_hits)

    violations.extend(_unparseable(root, added_by_file, active_rules))

    has_blocking_error = any(v.severity == "error" for v in violations) or bool(ratchet_failures)
    passed = not has_blocking_error

    triggered_lesson_ids: list[str] = []
    for violation in violations:
        if violation.origin_lesson_id and violation.origin_lesson_id not in triggered_lesson_ids:
            triggered_lesson_ids.append(violation.origin_lesson_id)

    duration_s = time.monotonic() - start
    report = BanReport(
        passed=passed,
        rules_checked=len(active_rules),
        violations=violations,
        ratchet_status=ratchet_status,
        duration_s=duration_s,
        triggered_lesson_ids=triggered_lesson_ids,
    )

    if not passed:
        lines = ["BAN GUARD FAILED:"]
        for violation in violations:
            lines.append(violation.format_lint())
        lines.extend(ratchet_failures)
        output = "\n".join(lines)
        gate = GateResult(
            name="ban_guard",
            command="sf-ban-guard",
            exit_code=1,
            passed=False,
            duration_s=duration_s,
            output_tail=output[-MAX_OUTPUT_TAIL_CHARS:],
            output_sha256=_sha256_bytes(output.encode("utf-8")),
        )
    else:
        lines = [f"Ban guard passed ({len(active_rules)} rule(s) checked, 0 blocking violations)"]
        for rule_id, status in sorted(ratchet_status.items()):
            lines.append(
                f"  ratchet {rule_id}: {status['current']}/{status['max_count']} "
                f"(initial={status['initial_count']}, delta={status['delta']:+d})"
            )
        for warning in violations:
            lines.append(f"WARN {warning.format_lint()}")
        output = "\n".join(lines)
        gate = GateResult(
            name="ban_guard",
            command="sf-ban-guard",
            exit_code=0,
            passed=True,
            duration_s=duration_s,
            output_tail=output[-MAX_OUTPUT_TAIL_CHARS:],
            output_sha256=_sha256_bytes(output.encode("utf-8")),
        )

    return gate, report


def _synthetic_path_for_rule(rule: BanRule) -> str:
    first_glob = next((g.strip() for g in rule.file_globs if g.strip() and not g.strip().startswith("!")), "**/*")
    norm = _normalize_rel_path(first_glob)
    candidate = norm.replace("**/", "")
    candidate = candidate.replace("/**", "/sample")
    candidate = candidate.replace("**", "sample")
    candidate = candidate.replace("*", "sample")
    candidate = candidate.replace("?", "x")
    candidate = candidate.lstrip("/")
    if not candidate or candidate.endswith("/"):
        candidate = candidate + "sample.py"
    if "." not in Path(candidate).name:
        candidate = candidate + ".py"
    return candidate


def self_test_rules(rules: Sequence[BanRule]) -> list[str]:
    """Verify each rule's ``test_positive`` triggers and ``test_negative`` stays clean."""
    errors: list[str] = []
    for rule in rules:
        synthetic_path = _synthetic_path_for_rule(rule)
        if not match_file_globs(synthetic_path, rule.file_globs):
            errors.append(
                f"{rule.id}: synthetic path {synthetic_path!r} does not match file_globs {rule.file_globs!r}"
            )
            continue

        if not rule.test_positive.strip():
            errors.append(f"{rule.id}: missing test_positive snippet")
        else:
            pos_hits = scan_file_for_rule(synthetic_path, rule.test_positive, rule, added_lines=None)
            if len(pos_hits) < 1:
                errors.append(f"{rule.id}: test_positive produced 0 violations (expected >= 1)")

        if not rule.test_negative.strip():
            errors.append(f"{rule.id}: missing test_negative snippet")
        else:
            neg_hits = scan_file_for_rule(synthetic_path, rule.test_negative, rule, added_lines=None)
            if neg_hits:
                errors.append(
                    f"{rule.id}: test_negative produced {len(neg_hits)} violation(s) "
                    f"(expected 0): {neg_hits[0].format_lint()}"
                )
    return errors


def ratchet_rules_file(
    repo_root: Path,
    rules_file: str = ".factory/rules.toml",
) -> dict[str, tuple[int, int]]:
    """Recalculate ``repo_ratchet`` rules and lower ``max_count`` when debt shrinks."""
    root = Path(repo_root).resolve()
    rules_path = Path(rules_file) if Path(rules_file).is_absolute() else root / rules_file
    raw_entries = _load_rules_toml_only(rules_path)
    if not raw_entries:
        return {}

    all_builtins = _builtin_rule_map()
    rules: list[BanRule] = []
    ratcheted: dict[str, tuple[int, int]] = {}

    for raw in raw_entries:
        rid = str(raw["id"])
        base = all_builtins.get(rid)
        rule = _merge_rule_override(base, raw) if base else BanRule.from_dict(raw)
        if rule.scope == "repo_ratchet":
            current = len(scan_repo_baseline(root, rule))
            old_max = rule.max_count if rule.max_count is not None else current
            if current < old_max:
                init_count = rule.initial_count if rule.initial_count is not None else old_max
                rule = replace(rule, max_count=current, initial_count=init_count)
                ratcheted[rule.id] = (old_max, current)
        rules.append(rule)

    if ratcheted:
        save_rules_file(rules_path, rules)
    return ratcheted


def init_rules_file(
    repo_root: Path,
    rules_file: str = ".factory/rules.toml",
    *,
    force: bool = False,
) -> Path:
    """Create a starter ``.factory/rules.toml`` with calibrated baseline ratchets."""
    root = Path(repo_root).resolve()
    target = Path(rules_file) if Path(rules_file).is_absolute() else root / rules_file
    if target.is_file() and not force:
        return target

    builtins = _builtin_rule_map()
    has_sf_pkg = (root / "software_factory").is_dir()
    py_globs = ("software_factory/**/*.py",) if has_sf_pkg else ("**/*.py",)

    explanatory = replace(
        builtins["AGENT-EXPLANATORY-COMMENT"],
        scope="repo_ratchet",
        file_globs=py_globs,
    )
    baseline = len(scan_repo_baseline(root, explanatory))
    explanatory = replace(explanatory, max_count=baseline, initial_count=baseline)

    starter: list[BanRule] = [
        replace(builtins["PY-SILENT-EXCEPT"], scope="diff_added", file_globs=py_globs),
        replace(builtins["AGENT-TODO-SHIPPED"], scope="diff_added"),
        explanatory,
        replace(builtins["TS-NO-SET-TIMEOUT"], scope="diff_added"),
        replace(builtins["TS-NO-USE-EFFECT"], scope="diff_added"),
        replace(
            builtins["PY-ZERO-DEP-IMPORT"],
            scope="diff_added",
            file_globs=py_globs,
            allow_prefixes=("software_factory",) if has_sf_pkg else (),
        ),
    ]
    return save_rules_file(target, starter)
