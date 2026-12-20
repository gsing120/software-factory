"""Token-efficient context packing: AST repo map, diff-only retries, cold review."""

from __future__ import annotations

import ast
import fnmatch
import re
from pathlib import Path
from typing import Iterable

from .models import FailureLesson, GateResult, WorkOrder
from .spine import detect_stage_for_order, has_icm_spine, load_stage_context_bundle

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".factory",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

_NON_PY_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|func|struct)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimate (never undercounts non-empty text)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def truncate_to_tokens(text: str, max_tokens: int, suffix: str = "\n...[truncated]") -> str:
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    char_budget = max(0, max_tokens * 4 - len(suffix))
    return text[:char_budget] + suffix


def _python_outline(path: Path) -> list[str]:
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return []
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if methods:
                preview = ", ".join(methods[:6])
                extra = f", +{len(methods) - 6}" if len(methods) > 6 else ""
                symbols.append(f"class {node.name}({preview}{extra})")
            else:
                symbols.append(f"class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(f"def {node.name}()")
    return symbols[:12]


def _generic_outline(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    symbols: list[str] = []
    for line in text.splitlines()[:250]:
        match = _NON_PY_SYMBOL_RE.match(line)
        if match:
            symbols.append(match.group(1))
            if len(symbols) >= 10:
                break
    return symbols


def build_repo_map(repo_root: Path, max_files: int = 80) -> str:
    """Build a compact directory tree with top-level symbol outlines."""
    root = Path(repo_root)
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
            if len(files) >= max_files:
                break

    lines: list[str] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        symbols: list[str] = []
        if path.suffix == ".py":
            symbols = _python_outline(path)
        elif path.suffix in {".ts", ".tsx", ".js", ".jsx", ".go", ".rs"}:
            symbols = _generic_outline(path)
        if symbols:
            lines.append(f"- {rel}: {', '.join(symbols)}")
        else:
            lines.append(f"- {rel}")
    return "\n".join(lines) if lines else "(empty repository)"


def match_lessons(lessons: Iterable[FailureLesson], scope_files: Iterable[str]) -> list[FailureLesson]:
    """Return failure lessons matching any file in ``scope_files`` (or global lessons)."""
    scopes = [s.replace("\\", "/") for s in scope_files]
    matched: list[FailureLesson] = []
    for lesson in lessons:
        if not lesson.file_globs or "*" in lesson.file_globs:
            matched.append(lesson)
            continue
        if not scopes:
            matched.append(lesson)
            continue
        if any(fnmatch.fnmatch(sf, pat) for sf in scopes for pat in lesson.file_globs):
            matched.append(lesson)
    matched.sort(key=lambda x: (-x.hit_count, x.id))
    return matched[:6]


def _format_lessons(lessons: list[FailureLesson]) -> str:
    if not lessons:
        return ""
    lines = ["## Failure Memory (Avoid Repeating)"]
    for item in lessons:
        lines.append(f"- ({item.hit_count}x) {item.lesson}")
    return "\n".join(lines)


def _recalled_memory(repo_root: Path, order: WorkOrder, extra: str = "") -> str:
    """Semantic recall of relevant contracts/lessons/docs for this order."""
    try:
        from .recall import recall_context
    except ImportError:
        return ""
    query = " ".join([order.title, order.description,
                      " ".join(order.acceptance_criteria),
                      " ".join(order.scope_files), extra])
    text, _hits = recall_context(
        repo_root, query, top_k=4,
        exclude_sources=set(order.scope_files),
        max_chars=2400,
    )
    return text


def _format_order_header(order: WorkOrder) -> str:
    lines = [
        f"## Work Order {order.id}: {order.title}",
        order.description.strip() or "(no description)",
    ]
    if order.scope_files:
        lines.append(f"Scope files: {', '.join(order.scope_files)}")
    if order.acceptance_criteria:
        lines.append("Acceptance criteria:")
        for crit in order.acceptance_criteria:
            lines.append(f"- {crit}")
    if order.acceptance_cmd:
        lines.append(f"Acceptance command: `{order.acceptance_cmd}`")
    if order.sealed_files:
        lines.append(f"SEALED (DO NOT MODIFY): {', '.join(order.sealed_files)}")
    return "\n".join(lines)


def _read_agents_md(repo_root: Path, cap_tokens: int = 1500) -> str:
    agents = Path(repo_root) / "AGENTS.md"
    if not agents.is_file():
        return ""
    content = agents.read_text(encoding="utf-8", errors="ignore").strip()
    return truncate_to_tokens(content, cap_tokens)


def pack_coder_prompt(
    repo_root: Path,
    order: WorkOrder,
    lessons: list[FailureLesson],
    max_tokens: int,
    retry_context: dict[str, str] | None = None,
) -> tuple[str, int]:
    """Pack a token-budgeted prompt for a coder run.

    On attempt 1 (``retry_context is None``), includes AGENTS.md, compact repo map,
    scoped file contents, and matching failure lessons.

    On retries (``retry_context`` provided), applies **diff-only compression**:
    omits full unchanged source files and sends only the work order, diff stat,
    bounded diff, failing gate tail, cold reviewer feedback, and lessons.
    """
    relevant_lessons = match_lessons(lessons, order.scope_files)
    sections: list[str] = [
        "You are an autonomous coding agent executing one atomic work order inside an isolated git worktree.",
        "Edit only what is required. Do NOT modify sealed/holdout test files. Verify before finishing.",
        _format_order_header(order),
    ]

    if relevant_lessons:
        sections.append(_format_lessons(relevant_lessons))

    recalled = _recalled_memory(
        repo_root, order,
        extra=(retry_context or {}).get("gate_failure", ""),
    )
    if recalled:
        sections.append(recalled)

    if retry_context is not None:
        # Diff-only compressed retry prompt
        sections.append("## Retry Context (Diff-Only Compressed)")
        if retry_context.get("diff_stat"):
            sections.append(f"### Diff Stat\n{truncate_to_tokens(retry_context['diff_stat'], 400)}")
        if retry_context.get("diff"):
            sections.append(f"### Current Diff\n```diff\n{truncate_to_tokens(retry_context['diff'], max(600, max_tokens // 3))}\n```")
        if retry_context.get("gate_failure"):
            sections.append(f"### Failing Gate Output\n```\n{truncate_to_tokens(retry_context['gate_failure'], 1200)}\n```")
        if retry_context.get("review_feedback"):
            sections.append(f"### Cold Review Feedback\n{truncate_to_tokens(retry_context['review_feedback'], 1000)}")
        prompt = truncate_to_tokens("\n\n".join(sections), max_tokens)
        return prompt, estimate_tokens(prompt)

    # Attempt 1: compact guidance + ICM stage contract (when present) OR repo map + scoped files
    agents_text = _read_agents_md(repo_root, cap_tokens=min(1500, max_tokens // 5))
    if agents_text:
        sections.append(f"## Repository Guidance (AGENTS.md)\n{agents_text}")

    if has_icm_spine(repo_root):
        stage_dir = detect_stage_for_order(repo_root, order)
        if stage_dir is not None:
            bundle, _ = load_stage_context_bundle(
                repo_root, stage_dir, max_tokens=min(8_000, max(600, max_tokens // 2))
            )
            if bundle:
                sections.append(
                    f"## ICM Stage Contract (L2 + L3 References, <=8k Budget)\n{bundle}"
                )
    else:
        repo_map = build_repo_map(repo_root, max_files=80)
        sections.append(f"## Repo Map\n{truncate_to_tokens(repo_map, max(400, max_tokens // 5))}")

    used_tokens = estimate_tokens("\n\n".join(sections))
    remaining = max(0, max_tokens - used_tokens - 120)

    root = Path(repo_root)
    if order.scope_files and remaining > 200:
        per_file_cap = max(250, remaining // len(order.scope_files))
        file_blocks: list[str] = ["## Scoped File Contents"]
        for rel in order.scope_files:
            candidate = (root / rel).resolve()
            try:
                candidate.relative_to(root.resolve())
            except ValueError:
                continue
            if candidate.is_file():
                body = candidate.read_text(encoding="utf-8", errors="ignore")
                file_blocks.append(f"### {rel}\n```\n{truncate_to_tokens(body, per_file_cap)}\n```")
            else:
                file_blocks.append(f"### {rel}\n(new file — does not exist yet)")
        sections.append("\n\n".join(file_blocks))

    prompt = truncate_to_tokens("\n\n".join(sections), max_tokens)
    return prompt, estimate_tokens(prompt)


def pack_cold_review_prompt(
    order: WorkOrder,
    diff_text: str,
    gate_results: list[GateResult],
    standards_text: str,
    max_tokens: int,
    recalled_standards: str = "",
) -> tuple[str, int]:
    """Build a strictly isolated cold review prompt.

    By design this function accepts NO coder logs, reasoning trace, or tool transcript.
    """
    gate_lines = [
        f"- [{ 'PASS' if g.passed else 'FAIL' }] {g.name} (exit={g.exit_code}, sha256={g.output_sha256[:12]})"
        for g in gate_results
    ]
    sections = [
        "You are an independent COLD code reviewer. You have NOT seen the coder's reasoning.",
        "Review ONLY the diff against the work order spec, deterministic gate outcomes, and repo standards.",
        "Respond with strict JSON: {\"decision\": \"approve|request_changes|escalate\", \"summary\": \"...\", \"findings\": [{\"file\": \"...\", \"line\": 0, \"severity\": \"low|medium|high\", \"message\": \"...\"}]}",
        _format_order_header(order),
        "## Deterministic Gate Results\n" + ("\n".join(gate_lines) if gate_lines else "(none)"),
    ]
    if standards_text.strip():
        sections.append(f"## Repository Standards\n{truncate_to_tokens(standards_text.strip(), 1200)}")
    if recalled_standards.strip():
        sections.append(truncate_to_tokens(recalled_standards.strip(), 700))

    used = estimate_tokens("\n\n".join(sections))
    diff_budget = max(500, max_tokens - used - 120)
    sections.append(f"## Unified Git Diff\n```diff\n{truncate_to_tokens(diff_text, diff_budget)}\n```")

    prompt = truncate_to_tokens("\n\n".join(sections), max_tokens)
    return prompt, estimate_tokens(prompt)


def pack_planner_prompt(spec_text: str, repo_map: str, max_tokens: int) -> tuple[str, int]:
    """Build the Neon orchestrator planning prompt returning a DAG JSON array."""
    sections = [
        "You are the Neon Orchestrator of an autonomous software factory.",
        "Decompose the specification below into atomic work orders that each fit in ONE fresh context window.",
        "Rules:",
        "- Keep scope_files minimal and disjoint so independent orders run in parallel.",
        "- Set explicit depends_on IDs for true data/API dependencies (no cycles).",
        "- Set verifiable acceptance_cmd for each order.",
        "- Set complexity in [0.0, 1.0]; >= 0.70 routes directly to Carbon (hard).",
        "Respond ONLY with a JSON object: {\"orders\": [{\"id\": \"WO-01\", \"title\": \"...\", \"description\": \"...\", \"depends_on\": [], \"scope_files\": [], \"acceptance_criteria\": [], \"acceptance_cmd\": \"\", \"holdout_cmd\": \"\", \"sealed_files\": [], \"complexity\": 0.3, \"tags\": [], \"priority\": 10}]}",
        f"## Repo Map\n{truncate_to_tokens(repo_map, max(600, max_tokens // 4))}",
        f"## Specification\n{truncate_to_tokens(spec_text, max(1000, max_tokens // 2))}",
    ]
    prompt = truncate_to_tokens("\n\n".join(sections), max_tokens)
    return prompt, estimate_tokens(prompt)
