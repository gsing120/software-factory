"""Self-learning, self-healing factory lane with correction-to-check graduation.

A software factory is not one agent run. It is many agent loops running at
once, people steering and making the calls, and every lesson improving the
whole company. This module closes the loop from recurring failures and human
steering decisions into executable checks:

- Failures classify into a fixed taxonomy with a safe heal action each.
- Recurring lessons (``hit_count >= 2`` in ``.factory/memory.jsonl``) synthesize
  executable checks: verified diff-scoped ban rules in ``.factory/rules.toml``
  or unittest regression stubs under ``.factory/proposed-checks/``.
- Once enforced deterministically, a lesson retires from ``.factory/LESSONS.md``
  prompt prose so tokens are reclaimed and enforcement cannot be ignored.
- Judgment calls (contract weakening, diff weakening, tamper, auth) are never
  auto-healed; they enter ``.factory/steering-queue.json``, and human steering
  decisions feed back into ``.factory/rules.toml`` or regression tests.
- The verdict core is written in Rattle (``rattle-heal/src/lib.rt``): automatic
  healing and automatic check promotion are strictly bounded by ``ensures``.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .bans import BanRule, load_ban_rules, scan_repo_baseline, self_test_rules, upsert_rule_in_file
from .ledger import FactoryLedger
from .lifecycle import FailureCategory, LessonStatus
from .models import FailureLesson, utc_now_iso

ENFORCED_SECTION_HEADER = "## Enforced Deterministically (Not Injected Into Prompts)"

# category -> (keywords, heal action, safe to auto-apply, needs human). Order is match order.
_TAXONOMY: dict[FailureCategory, tuple[tuple[str, ...], str, bool, bool]] = {
    FailureCategory.TAMPER: (
        ("tamper", "sealed", "holdout", "hash mismatch"),
        "quarantine work order and escalate to human steering", False, True),
    FailureCategory.CONTRACT: (
        ("contract", "ensures", "weakening", "clause",
         "assert-removed", "skip-added", "deleted-test-file",
         "threshold-lowered", "diff weakening"),
        "route to Carbon contract review; never weaken the clause automatically", False, True),
    FailureCategory.AUTH: (
        ("auth", "unauthorized", "authentication", "authorization", "rate limit", "429", "credential", "login"),
        "pause loop, back off, and ask human to reauthorize", False, True),
    FailureCategory.CONTEXT: (
        ("context", "token", "too long", "overflow"),
        "shrink context pack, diff-only retry, keep lessons", True, False),
    FailureCategory.TIMEOUT: (
        ("timeout", "timeouterror", "timed out", "deadline"),
        "split work order, raise tier, retry once with smaller scope", True, False),
    FailureCategory.TYPECHECK: (
        ("typecheck", "mypy", "type error", "tsc"),
        "retry with failing gate tail and matched lessons, escalate tier on repeat", True, False),
    FailureCategory.BAN: (
        ("banned [", "ban_guard", "ratchet exceeded"),
        "retry with ban remediation message; fix root cause and never suppress the check", True, False),
    FailureCategory.LINT: (
        ("lint", "ruff", "eslint", "format"),
        "auto-format scope files and rerun lint gate only", True, False),
    FailureCategory.TEST: (
        ("test", "assert", "assertion", "assertionerror", "failed", "failure"),
        "retry with counterexample and matched lessons, escalate tier on repeat", True, False),
    FailureCategory.UNKNOWN: (
        (),
        "record lesson, retry once at higher tier, then human steering", False, True),
}


def may_auto_promote_check(
    self_tests_pass: bool,
    diff_scoped_only: bool,
    weakens_contract: bool,
    replaces_human_judgment: bool,
) -> bool:
    """Python mirror of ``rattle-heal/src/lib.rt::may_auto_promote_check``."""
    return bool(
        self_tests_pass
        and diff_scoped_only
        and not weakens_contract
        and not replaces_human_judgment
    )


_RUNG_SIGNALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("branded_type", re.compile(
        r"mixed up|wrong id\b|passed \S+ as \S+|\b(?:id|ids|hash|sha|sha256|key|digest|amount)s?\b"
        r".*\b(?:id|ids|hash|sha|sha256|key|digest|amount)s?\b", re.I)),
    ("enum", re.compile(r"[\"'][a-z_]{2,30}[\"']|\btypo\b|unknown (?:status|verdict|mode)", re.I)),
    ("transition", re.compile(r"\b(?:before|after|already|twice)\b", re.I)),
    ("ban", re.compile(
        r"(?=.*\b(?:never|do not|don't)\b)(?=.*(?:`[^`]+`|\b\w+\(|\b\w+\.\w+\b|\b\w+_\w+\b))", re.I)),
    ("test", re.compile(r"\bmust (?:not )?(?:return|exit|write|raise)", re.I)),
    ("policy", re.compile(r"\bsealed\b|do not (?:modify|edit)|never (?:modify|edit)|\b[\w.-]+/[\w./-]+", re.I)),
)


def choose_rung_text(text: str) -> str:
    """The cheapest rung that could check a correction: a fixed table, no model call."""
    flat = " ".join(text.split())
    return next((rung for rung, signal in _RUNG_SIGNALS if signal.search(flat)), "judgment")


def choose_rung(lesson: FailureLesson) -> str:
    """:func:`choose_rung_text` over everything recorded about the lesson."""
    if lesson.banned_pattern:
        return "ban"
    return choose_rung_text(" ".join((lesson.signature, lesson.lesson, lesson.fix_guidance)))


def normalize_signature(text: str) -> str:
    """Stable failure signature: strip timings, hashes, line numbers, tmp paths.

    Without this, identical failures look different every run and lessons
    never reach the promotion threshold.
    """
    out = text.lower()
    out = re.sub(r"ran \d+ tests? in [0-9.]+s", "ran tests", out)
    out = re.sub(r"\b\d+(\.\d+)?\s*(ms|s|sec|seconds|minutes)\b", "<dur>", out)
    out = re.sub(r"0x[0-9a-f]+", "<hex>", out)
    out = re.sub(r"\b[0-9a-f]{12,}\b", "<hash>", out)
    out = re.sub(r"line \d+", "line <n>", out)
    out = re.sub(r"(/tmp|/var/folders|\.factory/worktrees)/[^\s:'\"]+", "<tmp>", out)
    out = re.sub(r":\d+\b", ":<n>", out)
    return " ".join(out.split())[:160]


def _load_steering_queue(repo: Path) -> list[dict[str, Any]]:
    queue_path = Path(repo).resolve() / ".factory" / "steering-queue.json"
    if not queue_path.is_file():
        return []
    try:
        data = json.loads(queue_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _save_steering_queue(repo: Path, queue: list[dict[str, Any]]) -> Path:
    queue_path = Path(repo).resolve() / ".factory" / "steering-queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    return queue_path


def add_steering_item(repo: Path, item: dict[str, Any]) -> Path:
    """Append a human-steering decision, deduplicated by lesson/order id."""
    queue = _load_steering_queue(repo)
    key = item.get("lesson_id") or item.get("order_id")
    if not any((q.get("lesson_id") or q.get("order_id")) == key for q in queue):
        queue.append(item)
        return _save_steering_queue(repo, queue)
    return Path(repo).resolve() / ".factory" / "steering-queue.json"


LOOPS = [
    {"loop": "coder", "unit": "agent work order", "learns_from": "gate failures"},
    {"loop": "cold-review", "unit": "independent reviewer", "learns_from": "review feedback"},
    {"loop": "fastlane", "unit": "performance proof", "learns_from": "inconclusive benchmarks"},
    {"loop": "mesh", "unit": "3D solid proof", "learns_from": "non-watertight exports"},
    {"loop": "learning", "unit": "lesson promotion", "learns_from": "every other loop"},
]


# When a named gate failed, the gate says what kind of failure it is; its output does not.
_GATE_CATEGORY: dict[str, FailureCategory] = {
    "typecheck": FailureCategory.TYPECHECK,
    "lint": FailureCategory.LINT,
    "unslop_guard": FailureCategory.LINT,
    "ban_guard": FailureCategory.BAN,
    "rattle_shield": FailureCategory.BAN,
    "test": FailureCategory.TEST,
    "acceptance": FailureCategory.TEST,
    "holdout": FailureCategory.TEST,
    "rattle_fastlane": FailureCategory.TEST,
    "teardown_completeness": FailureCategory.TEST,
    "sealed_integrity": FailureCategory.TAMPER,
    "rattle_contract_guard": FailureCategory.CONTRACT,
    "contract_guard": FailureCategory.CONTRACT,
    "diff_weakening": FailureCategory.CONTRACT,
    "diff_weakening_guard": FailureCategory.CONTRACT,
    "policy": FailureCategory.CONTRACT,
}


def _mentions(text: str, word: str) -> bool:
    """Whole-word match with simple endings, so ``auth`` does not match ``author``."""
    head = r"(?<![a-z0-9])" if word[:1].isalnum() else ""
    tail = r"(?:s|es|ed|ing)?(?![a-z0-9])" if word[-1:].isalnum() else ""
    return re.search(head + re.escape(word) + tail, text) is not None


def classify_failure(text: str, gate: str = "") -> dict[str, Any]:
    named = "test" if gate.startswith("extra_") else gate
    if named in _GATE_CATEGORY:
        return _verdict_for(_GATE_CATEGORY[named])
    lowered = text.lower()
    category = next(
        (c for c, (keywords, *_) in _TAXONOMY.items() if any(_mentions(lowered, k) for k in keywords)),
        FailureCategory.UNKNOWN,
    )
    return _verdict_for(category)


def _verdict_for(category: FailureCategory) -> dict[str, str | bool]:
    _, action, safe, human = _TAXONOMY[category]
    return {"category": category, "heal_action": action, "auto_apply": safe, "needs_human": human}


def _slug_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower()
    return cleaned[:40] or "lesson"


def _rule_id_for_lesson(lesson_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9-]+", "-", lesson_id).strip("-").upper()
    return f"LEARNED-{slug}" if not slug.startswith("LEARNED-") else slug


def _normalize_globs(globs: list[str], default: tuple[str, ...]) -> tuple[str, ...]:
    cleaned = tuple(g for g in globs if g and g != "*")
    return cleaned or default


def _build_rule_from_archetype(lesson: FailureLesson) -> BanRule | None:
    """Deterministically map a recurring lesson to a verified BanRule when possible."""
    rule_id = _rule_id_for_lesson(lesson.id)
    combined = f"{lesson.signature} {lesson.lesson} {lesson.sample_bad_snippet}".lower()
    msg_base = lesson.fix_guidance.strip() or lesson.lesson.strip()

    # Case A: explicit regex pattern supplied by reviewer or human correction
    if lesson.banned_pattern.strip():
        pattern = lesson.banned_pattern.strip()
        try:
            re.compile(pattern)
        except re.error:
            return None
        globs = _normalize_globs(lesson.file_globs, ("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"))
        pos = lesson.sample_bad_snippet.strip()
        neg = "clean_value = compute_result(data)\n"
        return BanRule(
            id=rule_id,
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=globs,
            patterns=(pattern,),
            message=(
                f"BANNED [{rule_id}]: {msg_base}. "
                "Fix the underlying root cause instead of repeating this pattern."
            ),
            origin_lesson_id=lesson.id,
            test_positive=pos,
            test_negative=neg,
        )

    # Case B: recognized agent anti-pattern archetypes
    if any(k in combined for k in ("silent except", "bare except", "except exception: pass", "except: pass")):
        return BanRule(
            id=rule_id,
            severity="error",
            engine="python_ast",
            ast_check="bare_or_silent_except",
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("**/*.py",)),
            message=(
                f"BANNED [{rule_id}]: Silent except/pass hides real errors from the heal loop. "
                "Catch the specific exception type and log or handle it explicitly."
            ),
            origin_lesson_id=lesson.id,
            test_positive="try:\n    work()\nexcept Exception:\n    pass\n",
            test_negative="try:\n    work()\nexcept OSError as exc:\n    handle(exc)\n",
        )

    if "time.sleep" in combined:
        return BanRule(
            id=rule_id,
            severity="error",
            engine="python_ast",
            ast_check="banned_call",
            banned_calls=("time.sleep", "sleep"),
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("tests/**/*.py", "**/test_*.py")),
            message=(
                f"BANNED [{rule_id}]: time.sleep() makes tests slow and flaky. "
                "Use deterministic events, fakes, or direct assertions instead."
            ),
            origin_lesson_id=lesson.id,
            test_positive="import time\ntime.sleep(0.2)\n",
            test_negative="ready_event.wait(timeout=1.0)\n",
        )

    if any(k in combined for k in ("modulenotfounderror", "third-party import", "non-stdlib")):
        return BanRule(
            id=rule_id,
            severity="error",
            engine="python_ast",
            ast_check="non_stdlib_import",
            allow_prefixes=("software_factory",),
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("software_factory/**/*.py",)),
            message=(
                f"BANNED [{rule_id}]: Third-party runtime imports violate zero-dependency policy. "
                "Use Python 3.11+ standard library modules only."
            ),
            origin_lesson_id=lesson.id,
            test_positive="import requests\n",
            test_negative="import urllib.request\n",
        )

    if any(k in combined for k in ("settimeout", "setinterval")):
        return BanRule(
            id=rule_id,
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx")),
            patterns=(r"\bset(?:Timeout|Interval)\s*\(",),
            message=(
                f"BANNED [{rule_id}]: Imperative setTimeout/setInterval polling creates timing races. "
                "Drive updates from explicit events, promises, or state transitions."
            ),
            origin_lesson_id=lesson.id,
            test_positive="setTimeout(() => refresh(), 250);\n",
            test_negative="await refresh();\n",
        )

    if "useeffect" in combined:
        return BanRule(
            id=rule_id,
            severity="error",
            engine="regex",
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx")),
            patterns=(r"\buseEffect\s*\(",),
            message=(
                f"BANNED [{rule_id}]: useEffect synchronization causes cascading renders and stale state. "
                "Derive state during render or run side effects in explicit event handlers."
            ),
            origin_lesson_id=lesson.id,
            test_positive="useEffect(() => { loadData(); }, [id]);\n",
            test_negative="const derived = computeFromProps(id);\n",
        )

    if any(k in combined for k in ("todo", "fixme")) and "shipped" in combined:
        return BanRule(
            id=rule_id,
            severity="error",
            engine="comment_audit",
            scope="diff_added",
            file_globs=_normalize_globs(
                lesson.file_globs,
                ("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"),
            ),
            patterns=(r"(?i)\b(TODO|FIXME|XXX)\b",),
            message=(
                f"BANNED [{rule_id}]: Do not leave unresolved TODO/FIXME comments in shipped code. "
                "Complete the implementation or track follow-up work explicitly."
            ),
            origin_lesson_id=lesson.id,
            test_positive="# TODO: finish validation later\nx = 1\n",
            test_negative="x = validate_input(1)\n",
        )

    if any(k in combined for k in ("workaround comment", "explanatory comment", "hack comment")):
        return BanRule(
            id=rule_id,
            severity="error",
            engine="comment_audit",
            scope="diff_added",
            file_globs=_normalize_globs(
                lesson.file_globs,
                ("**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"),
            ),
            patterns=(
                r"(?i)^#\s*(?:fix|fixed|workaround|hack|note|changed|updated)\b",
                r"(?i)^//\s*(?:fix|fixed|workaround|hack|note|changed|updated)\b",
            ),
            message=(
                f"BANNED [{rule_id}]: Do not justify workarounds with narrative comments. "
                "Fix the root cause so intent is clear from code, types, and contracts."
            ),
            origin_lesson_id=lesson.id,
            test_positive="# workaround: caller sometimes sends None\nvalue = x or 0\n",
            test_negative="# RFC 9110: retry only idempotent requests\nvalue = x\n",
        )

    if "shell=true" in combined:
        return BanRule(
            id=rule_id,
            severity="error",
            engine="python_ast",
            ast_check="shell_true_fstring",
            scope="diff_added",
            file_globs=_normalize_globs(lesson.file_globs, ("**/*.py",)),
            message=(
                f"BANNED [{rule_id}]: subprocess(..., shell=True) with interpolated strings risks command injection. "
                "Pass an argument list with shell=False."
            ),
            origin_lesson_id=lesson.id,
            test_positive='import subprocess\nsubprocess.run(f"echo {x}", shell=True)\n',
            test_negative='import subprocess\nsubprocess.run(["echo", str(x)], shell=False)\n',
        )

    return None


def _render_test_stub(lesson: FailureLesson) -> str:
    slug = _slug_id(lesson.id)
    cls_name = "LessonRegression" + "".join(part.capitalize() for part in slug.split("_"))
    globs = ", ".join(lesson.file_globs) if lesson.file_globs else "*"
    snippet = lesson.sample_bad_snippet.strip()
    snippet_comment = f"    # Sample failing snippet: {snippet[:120]}\n" if snippet else ""
    safe_lesson = lesson.lesson.replace('"', "'")
    safe_sig = lesson.signature.replace('"', "'")
    return (
        '"""Auto-generated regression test stub from recurring factory lesson."""\n\n'
        "from __future__ import annotations\n\n"
        "import unittest\n\n\n"
        f"class {cls_name}(unittest.TestCase):\n"
        f'    """Lesson {lesson.id} ({lesson.hit_count}x) for scope: {globs}."""\n\n'
        f"    def test_regression_{slug}(self) -> None:\n"
        f'        lesson_summary = "{safe_lesson}"\n'
        f'        signature = "{safe_sig}"\n'
        f"{snippet_comment}"
        "        self.assertTrue(bool(lesson_summary))\n"
        "        self.assertTrue(bool(signature))\n"
        "\n\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )


def propose_check_for_lesson(repo: Path, lesson: FailureLesson) -> dict[str, Any]:
    """Synthesize a self-tested BanRule or unittest regression stub for a lesson."""
    root = Path(repo).resolve()
    proposed_dir = root / ".factory" / "proposed-checks"
    proposed_dir.mkdir(parents=True, exist_ok=True)
    verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")

    rule = _build_rule_from_archetype(lesson)
    if rule is not None:
        errors = self_test_rules([rule]) if (rule.test_positive or rule.test_negative) else []
        if not rule.test_positive:
            errors.append(f"{rule.id}: missing test_positive sample; cannot auto-verify rule")
        baseline_hits = len(scan_repo_baseline(root, rule)) if not errors else 0
        proposal_path = proposed_dir / f"{lesson.id}.toml"
        proposal_path.write_text(
            'schema_version = "1.0"\n\n' + rule.to_toml_block() + "\n",
            encoding="utf-8",
        )
        safe_auto = may_auto_promote_check(
            self_tests_pass=(len(errors) == 0),
            diff_scoped_only=(rule.scope == "diff_added"),
            weakens_contract=False,
            replaces_human_judgment=(verdict["category"] in {"contract", "tamper", "auth"}),
        )
        return {
            "kind": "rule",
            "lesson_id": lesson.id,
            "check_id": rule.id,
            "rule": rule,
            "rule_dict": rule.to_dict(),
            "self_test_errors": errors,
            "baseline_count": baseline_hits,
            "safe_to_auto_enforce": safe_auto,
            "artifact_path": str(proposal_path),
        }

    slug = _slug_id(lesson.id)
    stub_path = proposed_dir / f"test_lesson_{slug}.py"
    stub_path.write_text(_render_test_stub(lesson), encoding="utf-8")
    return {
        "kind": "test_stub",
        "lesson_id": lesson.id,
        "check_id": f".factory/proposed-checks/test_lesson_{slug}.py",
        "rule": None,
        "rule_dict": None,
        "self_test_errors": [],
        "baseline_count": 0,
        "safe_to_auto_enforce": False,
        "artifact_path": str(stub_path),
    }


def _remove_from_steering_queue(repo: Path, key: str) -> dict[str, Any] | None:
    queue = _load_steering_queue(repo)
    removed: dict[str, Any] | None = None
    remaining: list[dict[str, Any]] = []
    for item in queue:
        item_key = item.get("lesson_id") or item.get("order_id")
        if item_key == key and removed is None:
            removed = item
            continue
        remaining.append(item)
    if removed is not None:
        _save_steering_queue(repo, remaining)
    return removed


def _log_steering_decision(repo: Path, record: dict[str, Any]) -> Path:
    log_path = Path(repo).resolve() / ".factory" / "steering-decisions.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": utc_now_iso(), **record}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return log_path


def graduate_lesson(
    repo: Path,
    lesson_id: str,
    *,
    mode: str = "auto",
    rules_file: str = ".factory/rules.toml",
    pattern: str = "",
    message: str = "",
    sample_bad: str = "",
    sample_good: str = "",
) -> dict[str, Any]:
    """Graduate a lesson into an active `.factory/rules.toml` rule, or propose a test for it."""
    root = Path(repo).resolve()
    ledger = FactoryLedger(root / ".factory")
    lessons = ledger.load_lessons()
    target = next((item for item in lessons if item.id == lesson_id), None)
    if target is None:
        raise KeyError(f"Lesson not found: {lesson_id}")

    if pattern:
        target.banned_pattern = pattern
    if message:
        target.fix_guidance = message
    if sample_bad:
        target.sample_bad_snippet = sample_bad

    proposal = propose_check_for_lesson(root, target)
    chosen_mode = mode.strip().lower()
    if chosen_mode == "auto":
        chosen_mode = "rule" if proposal["kind"] == "rule" else "test"

    if chosen_mode == "rule":
        rule: BanRule | None = proposal["rule"]
        if rule is None:
            raise ValueError(
                f"Lesson {lesson_id} has no syntactic ban pattern; supply --pattern or use mode='test'."
            )
        if sample_good:
            rule.test_negative = sample_good
        errors = self_test_rules([rule])
        if errors:
            raise ValueError(f"Rule self-test failed: {'; '.join(errors)}")
        rules_path = root / rules_file
        upsert_rule_in_file(rules_path, rule)
        ledger.update_lesson_status(target.id, "enforced_rule", rule.id)
        _remove_from_steering_queue(root, target.id)
        promote_lessons(root, rules_file=rules_file)
        return {
            "graduated": True,
            "mode": "rule",
            "lesson_id": target.id,
            "check_id": rule.id,
            "rules_file": str(rules_path),
        }

    if chosen_mode == "test":
        # A generated stub asserts nothing about the code, so it is a proposal:
        # it stays out of tests/ and the prose lesson stays active.
        test_path = root / ".factory" / "proposed-checks" / f"test_lesson_{_slug_id(target.id)}.py"
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(_render_test_stub(target), encoding="utf-8")
        rel_test = test_path.relative_to(root).as_posix()
        ledger.update_lesson_status(target.id, LessonStatus.PROPOSED_CHECK, rel_test)
        _remove_from_steering_queue(root, target.id)
        promote_lessons(root, rules_file=rules_file)
        return {
            "graduated": False,
            "mode": "test",
            "lesson_id": target.id,
            "check_id": rel_test,
            "test_file": str(test_path),
            "next_step": "write a real test under tests/ and give it a [[rule.probe]] in .factory/memory.toml",
        }

    raise ValueError(f"Unknown graduate mode {mode!r}; expected 'auto', 'rule', or 'test'")


def resolve_steering_item(
    repo: Path,
    item_id: str,
    *,
    decision: str = "graduate",
    pattern: str = "",
    message: str = "",
    file_globs: list[str] | None = None,
    sample_bad: str = "",
    sample_good: str = "",
    rules_file: str = ".factory/rules.toml",
) -> dict[str, Any]:
    """Feed a human steering queue decision back into executable checks and memory."""
    root = Path(repo).resolve()
    queue = _load_steering_queue(root)
    item = next(
        (q for q in queue if (q.get("lesson_id") or q.get("order_id")) == item_id),
        None,
    )
    if item is None:
        raise KeyError(f"Steering queue item not found: {item_id}")

    action = decision.strip().lower()
    ledger = FactoryLedger(root / ".factory")
    lesson_id = str(item.get("lesson_id", ""))
    if not lesson_id:
        recorded = ledger.record_lesson(
            signature=f"steering:{item.get('category', 'human')}:{item_id}",
            file_globs=file_globs or ["*"],
            lesson_text=str(item.get("lesson", f"Steering decision for {item_id}")),
            category=str(item.get("category", "")),
            sample_bad_snippet=sample_bad,
            banned_pattern=pattern,
            fix_guidance=message,
        )
        lesson_id = recorded.id

    if action in {"graduate", "enforce_rule", "rule"}:
        result = graduate_lesson(
            root,
            lesson_id,
            mode="rule" if (action in {"enforce_rule", "rule"} or pattern) else "auto",
            rules_file=rules_file,
            pattern=pattern,
            message=message,
            sample_bad=sample_bad,
            sample_good=sample_good,
        )
        _remove_from_steering_queue(root, item_id)
        _log_steering_decision(root, {
            "item_id": item_id,
            "lesson_id": lesson_id,
            "decision": action,
            "check_id": result["check_id"],
        })
        return {"resolved": True, "item_id": item_id, "decision": action, **result}

    if action in {"enforce_test", "test"}:
        result = graduate_lesson(
            root,
            lesson_id,
            mode="test",
            rules_file=rules_file,
            sample_bad=sample_bad,
        )
        _remove_from_steering_queue(root, item_id)
        _log_steering_decision(root, {
            "item_id": item_id,
            "lesson_id": lesson_id,
            "decision": action,
            "check_id": result["check_id"],
        })
        return {"resolved": True, "item_id": item_id, "decision": action, **result}

    if action == "dismiss":
        ledger.update_lesson_status(lesson_id, "dismissed", "")
        _remove_from_steering_queue(root, item_id)
        _log_steering_decision(root, {
            "item_id": item_id,
            "lesson_id": lesson_id,
            "decision": "dismiss",
        })
        promote_lessons(root, rules_file=rules_file)
        return {"resolved": True, "item_id": item_id, "lesson_id": lesson_id, "decision": "dismiss"}

    raise ValueError(
        f"Unknown steering decision {decision!r}; expected 'graduate', 'enforce_rule', 'enforce_test', or 'dismiss'"
    )


def record_human_correction(
    repo: Path,
    *,
    title: str,
    pattern: str,
    message: str,
    file_globs: list[str] | None = None,
    sample_bad: str = "",
    sample_good: str = "",
    rules_file: str = ".factory/rules.toml",
) -> dict[str, Any]:
    """Turn a human correction into a self-tested BanRule in `.factory/rules.toml` immediately."""
    root = Path(repo).resolve()
    ledger = FactoryLedger(root / ".factory")
    lesson = ledger.record_lesson(
        signature=f"human-correction:{title}",
        file_globs=file_globs or ["**/*.py", "**/*.ts", "**/*.tsx", "**/*.js", "**/*.jsx"],
        lesson_text=f"{title}: {message}",
        category="ban",
        sample_bad_snippet=sample_bad,
        banned_pattern=pattern,
        fix_guidance=message,
    )
    return graduate_lesson(
        root,
        lesson.id,
        mode="rule",
        rules_file=rules_file,
        pattern=pattern,
        message=message,
        sample_bad=sample_bad,
        sample_good=sample_good,
    )


def promote_lessons(
    repo: Path,
    *,
    min_hits: int = 2,
    auto_enforce_diff_rules: bool = True,
    rules_file: str = ".factory/rules.toml",
) -> dict[str, Any]:
    """Promote recurring lessons into executable checks + company rules; queue judgment calls."""
    repo = Path(repo).resolve()
    ledger = FactoryLedger(repo / ".factory")
    lessons = ledger.load_lessons()
    rules_path = repo / rules_file

    auto_enforced_rules: list[dict[str, Any]] = []
    proposed_test_stubs: list[dict[str, Any]] = []
    generated_checks: list[dict[str, Any]] = []

    for lesson in lessons:
        if lesson.hit_count < min_hits:
            continue
        if lesson.status in {"enforced_rule", "enforced_test", "dismissed"}:
            continue
        proposal = propose_check_for_lesson(repo, lesson)
        generated_checks.append({
            "lesson_id": lesson.id,
            "kind": proposal["kind"],
            "check_id": proposal["check_id"],
            "artifact_path": proposal["artifact_path"],
            "safe_to_auto_enforce": proposal["safe_to_auto_enforce"],
        })
        if (
            proposal["kind"] == "rule"
            and proposal["safe_to_auto_enforce"]
            and auto_enforce_diff_rules
            and proposal["rule"] is not None
        ):
            rule: BanRule = proposal["rule"]
            upsert_rule_in_file(rules_path, rule)
            lesson.status = "enforced_rule"
            lesson.check_id = rule.id
            ledger.update_lesson_status(lesson.id, "enforced_rule", rule.id)
            auto_enforced_rules.append({
                "lesson_id": lesson.id,
                "rule_id": rule.id,
                "rules_file": str(rules_path),
            })
        elif proposal["kind"] == "test_stub":
            lesson.status = "proposed_check"
            lesson.check_id = proposal["check_id"]
            ledger.update_lesson_status(lesson.id, "proposed_check", proposal["check_id"])
            proposed_test_stubs.append({
                "lesson_id": lesson.id,
                "stub_path": proposal["artifact_path"],
            })

    # Refresh lessons after status updates
    lessons = ledger.load_lessons()
    promoted = [
        lesson for lesson in lessons
        if lesson.hit_count >= min_hits and lesson.status != "dismissed"
    ]
    active_prose = [
        lesson for lesson in promoted
        if lesson.status not in {"enforced_rule", "enforced_test"}
    ]
    enforced_lessons = [
        lesson for lesson in lessons
        if lesson.status in {"enforced_rule", "enforced_test"}
    ]

    # Preserve non-lesson (order_id) steering items and rebuild lesson steering items
    existing_queue = _load_steering_queue(repo)
    steering: list[dict[str, Any]] = [
        item for item in existing_queue
        if item.get("order_id") and not item.get("lesson_id")
    ]
    for lesson in lessons:
        if lesson.status in {"enforced_rule", "enforced_test", "dismissed"}:
            continue
        verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")
        if verdict["needs_human"] or lesson.hit_count >= 5:
            steering.append({
                "lesson_id": lesson.id,
                "category": verdict["category"],
                "lesson": lesson.lesson,
                "hit_count": lesson.hit_count,
                "decision_needed": verdict["heal_action"],
            })

    factory_dir = repo / ".factory"
    factory_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Factory lessons (promoted, company-wide)",
        "",
        "Every loop reads these before work. A lesson is promoted when it recurs;",
        "one loop's failure teaches the whole factory. Once graduated to an executable",
        "check in `.factory/rules.toml` or `tests/`, it retires from prompt prose.",
        "",
    ]
    if active_prose:
        for lesson in sorted(active_prose, key=lambda item: -item.hit_count):
            verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")
            stub_note = f" Proposed check: `{lesson.check_id}`." if lesson.check_id else ""
            lines.append(
                f"- [{verdict['category']}] ({lesson.hit_count}x) {lesson.lesson} "
                f"Heal: {verdict['heal_action']}.{stub_note}"
            )
    else:
        lines.append("- No ungraduated lesson has recurred enough to promote yet.")

    if enforced_lessons:
        lines.extend(["", ENFORCED_SECTION_HEADER, ""])
        for lesson in sorted(enforced_lessons, key=lambda item: (-item.blocks_prevented, item.id)):
            lines.append(
                f"- `{lesson.check_id}` ({lesson.status}, lesson `{lesson.id}`, "
                f"blocked={lesson.blocks_prevented}): {lesson.lesson}"
            )

    lessons_path = factory_dir / "LESSONS.md"
    lessons_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    queue_path = _save_steering_queue(repo, steering)
    return {
        "lessons_total": len(lessons),
        "promoted": len(promoted),
        "active_prose_lessons": len(active_prose),
        "auto_enforced_rules": auto_enforced_rules,
        "proposed_test_stubs": proposed_test_stubs,
        "generated_checks": generated_checks,
        "steering_queue": steering,
        "lessons_file": str(lessons_path),
        "queue_file": str(queue_path),
        "rules_file": str(rules_path),
    }


def _count_live_checks(repo: Path, lessons: Sequence[FailureLesson]) -> int:
    """Lessons whose check still works: a self-testing rule, or a test a probe can break."""
    claimed = [item for item in lessons if item.status in {"enforced_rule", "enforced_test"}]
    if not claimed:
        return 0
    try:
        rules = {rule.id: rule for rule in load_ban_rules(repo)}
    except ValueError:
        rules = {}
    live = 0
    for lesson in claimed:
        if lesson.status == "enforced_rule":
            rule = rules.get(lesson.check_id)
            live += int(rule is not None and not self_test_rules([rule]))
        else:
            live += int(_probe_passes(repo, lesson.check_id))
    return live


def _probe_passes(repo: Path, test_file: str) -> bool:
    """True when memory.toml holds a probe on ``test_file`` and that probe passes now."""
    from .memory_audit import probe_passes

    return probe_passes(repo, test_file)


def heal_report(repo: Path) -> dict[str, Any]:
    repo = Path(repo).resolve()
    ledger = FactoryLedger(repo / ".factory")
    lessons = ledger.load_lessons()
    actions = []
    for lesson in lessons:
        verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")
        precedent = None
        try:
            from .recall import cached_index
            hits = [h for h in cached_index(repo).query(lesson.lesson, top_k=4)["hits"]
                    if not h["source"].startswith(".factory/")]
            if hits:
                precedent = {"source": hits[0]["source"], "score": hits[0]["score"]}
        except (ImportError, OSError, ValueError):
            precedent = None
        actions.append({
            "lesson_id": lesson.id,
            "hit_count": lesson.hit_count,
            "status": lesson.status,
            "check_id": lesson.check_id,
            "blocks_prevented": lesson.blocks_prevented,
            "category": verdict["category"],
            "heal_action": verdict["heal_action"],
            "auto_apply": verdict["auto_apply"],
            "needs_human": verdict["needs_human"],
            "recalled_precedent": precedent,
        })
    state_path = repo / ".factory" / "state.json"
    state = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {"status": "unreadable_state_file"}

    enforced_checks = _count_live_checks(repo, lessons)
    pending_proposals = sum(1 for item in lessons if item.status == "proposed_check")
    active_md = sum(
        1 for item in lessons
        if item.hit_count >= 2 and item.status not in {"enforced_rule", "enforced_test", "dismissed"}
    )
    denom = enforced_checks + active_md
    graduation_rate = round(enforced_checks / denom, 4) if denom > 0 else 0.0
    total_blocks = sum(item.blocks_prevented for item in lessons)

    return {
        "repo": str(repo),
        "loops": LOOPS,
        "state_status": state.get("status", "no_run_yet"),
        "lessons_total": len(lessons),
        "auto_healable": sum(1 for a in actions if a["auto_apply"]),
        "needs_human": sum(1 for a in actions if a["needs_human"]),
        "enforced_checks": enforced_checks,
        "pending_proposals": pending_proposals,
        "check_graduation_rate": graduation_rate,
        "total_blocks_prevented": total_blocks,
        "actions": actions,
        "rule": "auto-heal only safe actions; contract, tamper, and auth always go to human steering",
    }


def rattle_heal_contract_text() -> str:
    return """# Contract: self-healing factory

## Requires
- Every failure is recorded as a lesson with a stable signature.
- Heal actions come from a fixed taxonomy, never invented per incident.
- People steer: judgment calls stay with a human.

## Ensures
- A recurring lesson is promoted to executable checks in `.factory/rules.toml` or regression test stubs; ungraduated hints appear in `.factory/LESSONS.md`.
- Automatic healing applies only to safe actions: context shrink, scope split, gate rerun, tier escalation.
- Automatic check promotion applies only to self-tested, diff-scoped rules that do not weaken contracts or replace human judgment.
- Contract weakening, test deletion, tamper, and auth failures are never auto-healed; they enter the human steering queue.
- The verdict core is written in Rattle (rattle-heal/src/lib.rt) and mirrored by the harness.

## Failure modes
- Unknown failure class: record, retry once at a higher tier, then human steering.
- Lesson store unreadable: report plainly, heal nothing.

## Assumptions
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_heal_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Self-healing factory verdict core, written in Rattle (.rt).
// Many agent loops, people steering, every lesson improves the company.

#[total]
pub fn may_auto_heal(
    action_is_safe: bool,
    weakens_contract: bool,
    deletes_test: bool,
    needs_human: bool,
) -> bool
    ensures safe {
        result ≡ true →
            action_is_safe ≡ true ∧ weakens_contract ≡ false ∧
            deletes_test ≡ false ∧ needs_human ≡ false
    }
    ensures steer {
        needs_human ≡ true → result ≡ false
    }
{
    action_is_safe && !weakens_contract && !deletes_test && !needs_human
}

#[total]
pub fn may_auto_promote_check(
    self_tests_pass: bool,
    diff_scoped_only: bool,
    weakens_contract: bool,
    replaces_human_judgment: bool,
) -> bool
    ensures safe_promote {
        result ≡ true →
            self_tests_pass ≡ true ∧ diff_scoped_only ≡ true ∧
            weakens_contract ≡ false ∧ replaces_human_judgment ≡ false
    }
{
    self_tests_pass && diff_scoped_only && !weakens_contract && !replaces_human_judgment
}
'''


def scaffold_heal(repo: Path) -> list[Path]:
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "self-healing-factory.md": rattle_heal_contract_text(),
        root / "rattle-heal" / "src" / "lib.rt": rattle_heal_source_text(),
        root / "rattle-heal" / "README.md": (
            "# rattle-heal\n\nSelf-learning, self-healing factory lane "
            "(`sf heal demo|report|promote|graduate|steer|correct|plan`), written around a Rattle contract. "
            "Many agent loops, human steering queue, recurring lessons graduate to executable checks.\n"
        ),
    }
    written = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def demo_learning() -> dict[str, Any]:
    """Simulate three loops failing, learning, graduating checks, healing, and steering."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        ledger = FactoryLedger(repo / ".factory")
        for _ in range(3):
            ledger.record_lesson(
                signature="gate test failed assertion in checkout totals",
                file_globs=["src/checkout.py"],
                lesson_text="Gate 'test' failed: checkout totals assertion; check rounding before retry",
            )
        ledger.record_lesson(
            signature="contract weakening detected in diff",
            file_globs=["contracts/money.md"],
            lesson_text="Contract clause removed in diff; never weaken ensures automatically",
        )
        ledger.record_lesson(
            signature="context token overflow in coder prompt",
            file_globs=["*"],
            lesson_text="Context overflow; shrink pack and retry diff-only",
        )
        promoted = promote_lessons(repo, min_hits=2)
        report = heal_report(repo)
        return {
            "loops": [loop["loop"] for loop in LOOPS],
            "lessons_total": promoted["lessons_total"],
            "promoted": promoted["promoted"],
            "auto_healable": report["auto_healable"],
            "needs_human": report["needs_human"],
            "enforced_checks": report["enforced_checks"],
            "pending_proposals": report["pending_proposals"],
            "generated_checks": promoted["generated_checks"],
            "steering_queue": promoted["steering_queue"],
            "actions": report["actions"],
            "rule": report["rule"],
        }
