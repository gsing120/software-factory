"""Token-efficient context packing: AST repo map, diff-only retries, cold review."""

from __future__ import annotations

import ast
import fnmatch
import re
from pathlib import Path
from typing import Any, Iterable

from .models import FailureLesson, GateResult, ProofArtifact, WorkOrder
from .proof import format_proof_manifest_for_review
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
    max_chars = max_tokens * 4
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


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


def _recalled_memory(
    repo_root: Path,
    order: WorkOrder,
    extra: str = "",
    *,
    attention_ledger: Any | None = None,
    current_turn: int | None = None,
    decay_threshold: float = 0.20,
) -> str:
    """Semantic recall of relevant contracts/lessons/docs for this order."""
    try:
        from .recall import recall_context
    except ImportError:
        return ""
    query = " ".join([order.title, order.description,
                      " ".join(order.acceptance_criteria),
                      " ".join(order.scope_files), extra])
    if attention_ledger is None:
        text, _hits = recall_context(
            repo_root, query, top_k=4,
            exclude_sources=set(order.scope_files),
            max_chars=2400,
        )
        return text
    text, _hits = recall_context(
        repo_root,
        query,
        top_k=4,
        exclude_sources=set(order.scope_files),
        max_chars=2400,
        attention_ledger=attention_ledger,
        current_turn=current_turn,
        decay_threshold=decay_threshold,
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


def _assemble_budgeted(sections: list[tuple[int, str]], max_tokens: int) -> str:
    """Priority budgeter: cut lowest-priority sections first, never tail-cut.

    Priorities: 100 protected (order, scoped files, gate tail, review
    feedback), 50 diff, 40 AGENTS.md, 30 lessons, 20 recall, 10 repo map.
    """
    items = [(pri, text) for pri, text in sections if text.strip()]
    total = sum(estimate_tokens(text) for _pri, text in items)
    if total <= max_tokens:
        return "\n\n".join(text for _pri, text in items)
    overflow = total - max_tokens
    # shrink lowest priority first, down to a 60-token floor each
    shrunk: dict[int, str] = {}
    for idx in sorted(range(len(items)), key=lambda i: items[i][0]):
        if overflow <= 0:
            break
        pri, text = items[idx]
        if pri >= 100:
            continue
        current = estimate_tokens(text)
        cut = min(overflow, max(0, current - 60))
        if cut > 0:
            shrunk[idx] = truncate_to_tokens(text, current - cut)
            overflow -= cut
    out = [shrunk.get(idx, text) for idx, (_pri, text) in enumerate(items)]
    prompt = "\n\n".join(out)
    if estimate_tokens(prompt) > max_tokens:
        # last resort: protected sections alone exceed budget; keep head+tail
        prompt = truncate_to_tokens(prompt, max_tokens)
    return prompt


def stable_prefix(repo_root: Path, max_tokens: int) -> str:
    """L0 cache-first prefix: byte-identical across orders and attempts.

    Preamble + AGENTS.md + promoted LESSONS.md + repo map. Provider prompt
    caches match on prefix, so volatile per-order content must come after.
    """
    sections = [
        "You are an autonomous coding agent executing one atomic work order inside an isolated git worktree.",
        "Edit only what is required. Do NOT modify sealed/holdout test files. Verify before finishing.",
    ]
    agents_text = _read_agents_md(repo_root, cap_tokens=min(1500, max_tokens // 5))
    if agents_text:
        sections.append(f"## Repository Guidance (AGENTS.md)\n{agents_text}")
    lessons_md = Path(repo_root) / ".factory" / "LESSONS.md"
    if lessons_md.is_file():
        text = lessons_md.read_text(encoding="utf-8", errors="ignore")
        marker = "## Enforced Deterministically"
        if marker in text:
            text = text.split(marker, 1)[0]
        text = text.strip()
        if text:
            sections.append(
                f"## Promoted Company Lessons\n{truncate_to_tokens(text, 800)}")
    if not has_icm_spine(repo_root):
        repo_map = build_repo_map(repo_root, max_files=80)
        sections.append(
            f"## Repo Map\n{truncate_to_tokens(repo_map, max(400, max_tokens // 5))}")
    return "\n\n".join(sections)


def _normalize_decay_section(idx: int, raw: dict[str, Any] | tuple[Any, ...]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return {
            "order_idx": idx,
            "key": str(raw.get("key") or f"section_{idx}"),
            "priority": int(raw.get("priority", 50)),
            "text": str(raw.get("text", "")),
            "pinned": bool(raw.get("pinned", False)),
        }
    if isinstance(raw, tuple):
        if len(raw) == 4:
            pri, key, text, pinned = raw
            return {
                "order_idx": idx,
                "key": str(key),
                "priority": int(pri),
                "text": str(text),
                "pinned": bool(pinned),
            }
        if len(raw) == 3:
            pri, key, text = raw
            return {
                "order_idx": idx,
                "key": str(key),
                "priority": int(pri),
                "text": str(text),
                "pinned": False,
            }
        if len(raw) == 2:
            pri, text = raw
            return {
                "order_idx": idx,
                "key": f"section_{idx}",
                "priority": int(pri),
                "text": str(text),
                "pinned": False,
            }
    raise TypeError(f"Unsupported section entry at index {idx}: {type(raw).__name__}")


def pack_decayed_context(
    sections: Iterable[dict[str, Any] | tuple[Any, ...]],
    *,
    attention_ledger: Any,
    max_tokens: int,
    current_turn: int | None = None,
    eviction_threshold: float = 0.20,
) -> dict[str, Any]:
    """Pack context sections with attention decay, evicting stale topics first.

    Protected sections (``priority >= 100`` or ``pinned=True``, or pinned in
    ``attention_ledger``) are never evicted. Non-protected sections keyed by
    topic/source have their effective priority scaled by decayed attention
    score; stale sections below ``eviction_threshold`` are evicted before any
    active/frequent topic is truncated.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    if eviction_threshold < 0:
        raise ValueError("eviction_threshold must be >= 0")
    if attention_ledger is None:
        raise ValueError("attention_ledger is required")

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(sections):
        item = _normalize_decay_section(idx, raw)
        if item["text"].strip():
            normalized.append(item)

    tokens_before = estimate_tokens("\n\n".join(item["text"] for item in normalized))
    if not normalized:
        return {
            "text": "",
            "tokens_before": 0,
            "tokens_after": 0,
            "tokens_saved": 0,
            "savings_pct": 0.0,
            "kept_topics": [],
            "evicted_topics": [],
            "dropped_for_budget": [],
            "protected_topics": [],
            "section_scores": {},
        }

    entries_map = getattr(attention_ledger, "entries", {})
    evicted_topics: list[str] = []
    protected_topics: list[str] = []
    section_scores: dict[str, float] = {}
    surviving: list[dict[str, Any]] = []

    for item in normalized:
        key = item["key"]
        priority = item["priority"]
        tracked = key in attention_ledger
        ledger_entry = entries_map.get(key) if isinstance(entries_map, dict) else None
        ledger_pinned = bool(getattr(ledger_entry, "pinned", False))
        is_protected = priority >= 100 or item["pinned"] or ledger_pinned
        attn_score = (
            float(attention_ledger.score(key, current_turn=current_turn))
            if tracked
            else 1.0
        )
        section_scores[key] = round(attn_score, 4)

        if (
            not is_protected
            and tracked
            and eviction_threshold > 0.0
            and bool(
                attention_ledger.is_stale(
                    key,
                    current_turn=current_turn,
                    threshold=eviction_threshold,
                )
            )
        ):
            evicted_topics.append(key)
            continue

        if is_protected:
            protected_topics.append(key)
            eff_priority = max(100.0, float(priority))
        else:
            eff_priority = float(priority) * max(0.05, attn_score)

        surviving.append(
            {
                **item,
                "is_protected": is_protected,
                "attention_score": attn_score,
                "effective_priority": eff_priority,
            }
        )

    texts: dict[int, str] = {i: s["text"] for i, s in enumerate(surviving)}
    dropped_indices: set[int] = set()
    dropped_for_budget: list[str] = []

    def _current_tokens() -> int:
        active = [texts[i] for i in range(len(surviving)) if i not in dropped_indices]
        return estimate_tokens("\n\n".join(active))

    overflow = _current_tokens() - max_tokens
    if overflow > 0:
        non_protected_order = sorted(
            (i for i, s in enumerate(surviving) if not s["is_protected"]),
            key=lambda i: (surviving[i]["effective_priority"], surviving[i]["order_idx"]),
        )
        for i in non_protected_order:
            if overflow <= 0:
                break
            cur_tok = estimate_tokens(texts[i])
            cut = min(overflow, max(0, cur_tok - 60))
            if cut > 0:
                texts[i] = truncate_to_tokens(texts[i], cur_tok - cut)
                overflow = _current_tokens() - max_tokens

        if overflow > 0:
            for i in non_protected_order:
                if overflow <= 0:
                    break
                dropped_indices.add(i)
                dropped_for_budget.append(surviving[i]["key"])
                overflow = _current_tokens() - max_tokens

    kept_items = [
        (surviving[i]["key"], texts[i])
        for i in range(len(surviving))
        if i not in dropped_indices
    ]
    prompt = "\n\n".join(text for _key, text in kept_items)
    if estimate_tokens(prompt) > max_tokens:
        prompt = truncate_to_tokens(prompt, max_tokens)

    tokens_after = estimate_tokens(prompt)
    tokens_saved = max(0, tokens_before - tokens_after)
    savings_pct = round((tokens_saved / tokens_before) * 100.0, 2) if tokens_before > 0 else 0.0

    return {
        "text": prompt,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved": tokens_saved,
        "savings_pct": savings_pct,
        "kept_topics": [key for key, _text in kept_items],
        "evicted_topics": evicted_topics,
        "dropped_for_budget": dropped_for_budget,
        "protected_topics": protected_topics,
        "section_scores": section_scores,
    }


def _format_scoped_files(repo_root: Path, order: WorkOrder, max_tokens: int) -> str:
    if not order.scope_files:
        return ""
    root = Path(repo_root)
    resolved_root = root.resolve()
    per_file_cap = max(250, (max_tokens // 2) // len(order.scope_files))
    file_blocks: list[str] = ["## Scoped File Contents"]
    for rel in order.scope_files:
        candidate = (root / rel).resolve()
        if not candidate.is_relative_to(resolved_root):
            continue
        if candidate.is_file():
            body = candidate.read_text(encoding="utf-8", errors="ignore")
            file_blocks.append(f"### {rel}\n```\n{truncate_to_tokens(body, per_file_cap)}\n```")
        else:
            file_blocks.append(f"### {rel}\n(new file \u2014 does not exist yet)")
    return "\n\n".join(file_blocks)


def pack_coder_prompt(
    repo_root: Path,
    order: WorkOrder,
    lessons: list[FailureLesson],
    max_tokens: int,
    retry_context: dict[str, str] | None = None,
    *,
    attention_ledger: Any | None = None,
    current_turn: int | None = None,
    decay_threshold: float = 0.20,
) -> tuple[str, int]:
    """Cache-first prompt: L0 stable prefix, L1 order+files, L2 volatile.

    Retries apply diff-only compression. A priority budgeter cuts repo map,
    recall, and lessons before ever touching scoped files, the gate tail,
    or review feedback. When ``attention_ledger`` is provided, stale non-protected
    sections and recalled hits decay out before truncating active topics.
    """
    relevant_lessons = match_lessons(lessons, order.scope_files)
    if attention_ledger is not None:
        relevant_lessons = [
            lesson
            for lesson in relevant_lessons
            if not (
                lesson.id in attention_ledger
                and decay_threshold > 0.0
                and attention_ledger.is_stale(
                    lesson.id,
                    current_turn=current_turn,
                    threshold=decay_threshold,
                )
            )
        ]

    # L0 stable (cacheable) - split so budgeter can shrink map/agents only
    prefix = stable_prefix(repo_root, max_tokens)
    if attention_ledger is None:
        sections: list[tuple[int, str]] = [(40, prefix)]
        # L1 per order
        sections.append((100, _format_order_header(order)))

        if retry_context is not None:
            if relevant_lessons:
                sections.append((30, _format_lessons(relevant_lessons)))
            recalled = _recalled_memory(
                repo_root, order, extra=retry_context.get("gate_failure", ""))
            if recalled:
                sections.append((20, recalled))
            sections.append((60, "## Retry Context (Diff-Only Compressed)"))
            if retry_context.get("diff_stat"):
                sections.append((50, f"### Diff Stat\n{truncate_to_tokens(retry_context['diff_stat'], 400)}"))
            if retry_context.get("diff"):
                sections.append((50, f"### Current Diff\n```diff\n{truncate_to_tokens(retry_context['diff'], max(600, max_tokens // 3))}\n```"))
            if retry_context.get("gate_failure"):
                sections.append((100, f"### Failing Gate Output\n```\n{truncate_to_tokens(retry_context['gate_failure'], 1200)}\n```"))
            if retry_context.get("review_feedback"):
                sections.append((100, f"### Cold Review Feedback\n{truncate_to_tokens(retry_context['review_feedback'], 1000)}"))
            prompt = _assemble_budgeted(sections, max_tokens)
            return prompt, estimate_tokens(prompt)

        if has_icm_spine(repo_root):
            stage_dir = detect_stage_for_order(repo_root, order)
            if stage_dir is not None:
                bundle, _ = load_stage_context_bundle(
                    repo_root, stage_dir, max_tokens=min(8_000, max(600, max_tokens // 2))
                )
                if bundle:
                    sections.append((45, f"## ICM Stage Contract (L2 + L3 References, <=8k Budget)\n{bundle}"))

        scoped_text = _format_scoped_files(repo_root, order, max_tokens)
        if scoped_text:
            sections.append((100, scoped_text))

        # L2 volatile last
        if relevant_lessons:
            sections.append((30, _format_lessons(relevant_lessons)))
        recalled = _recalled_memory(repo_root, order)
        if recalled:
            sections.append((20, recalled))

        prompt = _assemble_budgeted(sections, max_tokens)
        return prompt, estimate_tokens(prompt)

    keyed_sections: list[dict[str, Any]] = [
        {"key": "__stable_prefix__", "priority": 40, "text": prefix, "pinned": False},
        {"key": f"order:{order.id}", "priority": 100, "text": _format_order_header(order), "pinned": True},
    ]

    if retry_context is not None:
        if relevant_lessons:
            keyed_sections.append({"key": "lessons", "priority": 30, "text": _format_lessons(relevant_lessons)})
        recalled = _recalled_memory(
            repo_root,
            order,
            extra=retry_context.get("gate_failure", ""),
            attention_ledger=attention_ledger,
            current_turn=current_turn,
            decay_threshold=decay_threshold,
        )
        if recalled:
            keyed_sections.append({"key": "recall", "priority": 20, "text": recalled})
        keyed_sections.append({"key": "retry_header", "priority": 60, "text": "## Retry Context (Diff-Only Compressed)"})
        if retry_context.get("diff_stat"):
            keyed_sections.append({
                "key": "diff_stat",
                "priority": 50,
                "text": f"### Diff Stat\n{truncate_to_tokens(retry_context['diff_stat'], 400)}",
            })
        if retry_context.get("diff"):
            keyed_sections.append({
                "key": "diff",
                "priority": 50,
                "text": f"### Current Diff\n```diff\n{truncate_to_tokens(retry_context['diff'], max(600, max_tokens // 3))}\n```",
            })
        if retry_context.get("gate_failure"):
            keyed_sections.append({
                "key": "gate_failure",
                "priority": 100,
                "pinned": True,
                "text": f"### Failing Gate Output\n```\n{truncate_to_tokens(retry_context['gate_failure'], 1200)}\n```",
            })
        if retry_context.get("review_feedback"):
            keyed_sections.append({
                "key": "review_feedback",
                "priority": 100,
                "pinned": True,
                "text": f"### Cold Review Feedback\n{truncate_to_tokens(retry_context['review_feedback'], 1000)}",
            })
        packed = pack_decayed_context(
            keyed_sections,
            attention_ledger=attention_ledger,
            max_tokens=max_tokens,
            current_turn=current_turn,
            eviction_threshold=decay_threshold,
        )
        return packed["text"], packed["tokens_after"]

    if has_icm_spine(repo_root):
        stage_dir = detect_stage_for_order(repo_root, order)
        if stage_dir is not None:
            bundle, _ = load_stage_context_bundle(
                repo_root, stage_dir, max_tokens=min(8_000, max(600, max_tokens // 2))
            )
            if bundle:
                keyed_sections.append({
                    "key": "icm_spine",
                    "priority": 45,
                    "text": f"## ICM Stage Contract (L2 + L3 References, <=8k Budget)\n{bundle}",
                })

    scoped_text = _format_scoped_files(repo_root, order, max_tokens)
    if scoped_text:
        keyed_sections.append({
            "key": "scoped_files",
            "priority": 100,
            "pinned": True,
            "text": scoped_text,
        })

    if relevant_lessons:
        keyed_sections.append({"key": "lessons", "priority": 30, "text": _format_lessons(relevant_lessons)})
    recalled = _recalled_memory(
        repo_root,
        order,
        attention_ledger=attention_ledger,
        current_turn=current_turn,
        decay_threshold=decay_threshold,
    )
    if recalled:
        keyed_sections.append({"key": "recall", "priority": 20, "text": recalled})

    packed = pack_decayed_context(
        keyed_sections,
        attention_ledger=attention_ledger,
        max_tokens=max_tokens,
        current_turn=current_turn,
        eviction_threshold=decay_threshold,
    )
    return packed["text"], packed["tokens_after"]

def pack_cold_review_prompt(
    order: WorkOrder,
    diff_text: str,
    gate_results: list[GateResult],
    standards_text: str,
    max_tokens: int,
    recalled_standards: str = "",
    proofs: list[ProofArtifact] | None = None,
) -> tuple[str, int]:
    """Build a strictly isolated, proof-first cold review prompt.

    By design this function accepts NO coder logs, reasoning trace, or tool transcript.
    """
    proof_manifest = format_proof_manifest_for_review(list(proofs or []), gate_results)
    # Cache-first: stable reviewer instructions + standards first, proof manifest prioritized over raw diff.
    sections: list[tuple[int, str]] = [
        (40, "You are an independent COLD code reviewer. You have NOT seen the coder's reasoning.\n"
             "Review the Verified Proof Manifest FIRST against the work order spec, acceptance criteria, "
             "and deterministic gate outcomes, then spot-check the diff against repo standards.\n"
             "If a finding represents a reusable anti-pattern agents should never repeat, populate "
             "`rule_candidate`, `banned_pattern`, and `fix_guidance` so the factory can turn it into an automated check.\n"
             "Respond with strict JSON: {\"decision\": \"approve|request_changes|escalate\", \"summary\": \"...\", "
             "\"findings\": [{\"file\": \"...\", \"line\": 0, \"severity\": \"low|medium|high\", \"message\": \"...\", "
             "\"rule_candidate\": \"\", \"banned_pattern\": \"\", \"fix_guidance\": \"\"}]}"),
    ]
    if standards_text.strip():
        sections.append((40, f"## Repository Standards\n{truncate_to_tokens(standards_text.strip(), 1200)}"))
    if recalled_standards.strip():
        sections.append((20, truncate_to_tokens(recalled_standards.strip(), 700)))
    sections.append((100, _format_order_header(order)))
    sections.append((100, proof_manifest))
    used = sum(estimate_tokens(text) for _pri, text in sections)
    diff_budget = max(400, max_tokens - used - 120)
    sections.append((70, f"## Targeted Unified Diff (Spot-Check)\n```diff\n{truncate_to_tokens(diff_text, diff_budget)}\n```"))
    prompt = _assemble_budgeted(sections, max_tokens)
    return prompt, estimate_tokens(prompt)


def pack_planner_prompt(spec_text: str, repo_map: str, max_tokens: int) -> tuple[str, int]:
    """Build the Neon orchestrator planning prompt returning a DAG JSON array."""
    sections = [
        "You are the Neon Orchestrator of an autonomous software factory.",
        "Decompose the specification below into atomic work orders that each fit in ONE fresh context window.",
        "Rules:",
        "- Keep scope_files minimal and disjoint so independent orders run in parallel.",
        "- Set explicit depends_on IDs for true data/API dependencies (no cycles).",
        "- Set verifiable acceptance_cmd and optional proof_cmds (writing artifacts to $SF_PROOF_DIR) for each order.",
        "- Set complexity in [0.0, 1.0]; >= 0.70 routes directly to Carbon (hard).",
        "Respond ONLY with a JSON object: {\"orders\": [{\"id\": \"WO-01\", \"title\": \"...\", \"description\": \"...\", \"depends_on\": [], \"scope_files\": [], \"acceptance_criteria\": [], \"acceptance_cmd\": \"\", \"holdout_cmd\": \"\", \"proof_cmds\": [], \"sealed_files\": [], \"complexity\": 0.3, \"tags\": [], \"priority\": 10}]}",
        f"## Repo Map\n{truncate_to_tokens(repo_map, max(600, max_tokens // 4))}",
        f"## Specification\n{truncate_to_tokens(spec_text, max(1000, max_tokens // 2))}",
    ]
    prompt = truncate_to_tokens("\n\n".join(sections), max_tokens)
    return prompt, estimate_tokens(prompt)
