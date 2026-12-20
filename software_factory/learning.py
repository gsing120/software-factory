"""Self-learning, self-healing factory lane.

A software factory is not one agent run. It is many agent loops running at
once, people steering and making the calls, and every lesson improving the
whole company. This module is that loop made explicit and checkable:

- Failures are classified into a small taxonomy with a safe heal action each.
- Lessons already recorded by the engine (``.factory/memory.jsonl``) are
  promoted into company-wide rules (``.factory/LESSONS.md``) once they recur,
  so one loop's failure teaches every other loop.
- Judgment calls (contract weakening, tamper, auth) are never auto-healed.
  They go to a human steering queue (``.factory/steering-queue.json``).
- The heal verdict core is written in Rattle (``rattle-heal/src/lib.rt``):
  an automatic heal is allowed only when the action is safe and does not
  weaken a contract or delete a test.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from .ledger import FactoryLedger

# category -> (keywords, heal action, safe to auto-apply, needs human)
_TAXONOMY: list[tuple[str, tuple[str, ...], str, bool, bool]] = [
    ("tamper", ("tamper", "sealed", "holdout", "hash mismatch"),
     "quarantine work order and escalate to human steering", False, True),
    ("contract", ("contract", "ensures", "weakening", "clause"),
     "route to Carbon contract review; never weaken the clause automatically", False, True),
    ("auth", ("auth", "rate limit", "429", "credential", "login"),
     "pause loop, back off, and ask human to reauthorize", False, True),
    ("context", ("context", "token", "too long", "overflow"),
     "shrink context pack, diff-only retry, keep lessons", True, False),
    ("timeout", ("timeout", "timed out", "deadline"),
     "split work order, raise tier, retry once with smaller scope", True, False),
    ("typecheck", ("typecheck", "mypy", "type error", "tsc"),
     "retry with failing gate tail and matched lessons, escalate tier on repeat", True, False),
    ("lint", ("lint", "ruff", "eslint", "format"),
     "auto-format scope files and rerun lint gate only", True, False),
    ("test", ("test", "assert", "failed", "failure"),
     "retry with counterexample and matched lessons, escalate tier on repeat", True, False),
]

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


def add_steering_item(repo: Path, item: dict[str, Any]) -> Path:
    """Append a human-steering decision, deduplicated by lesson/order id."""
    queue_path = Path(repo).resolve() / ".factory" / "steering-queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue: list[dict[str, Any]] = []
    if queue_path.is_file():
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            queue = []
    key = item.get("lesson_id") or item.get("order_id")
    if not any((q.get("lesson_id") or q.get("order_id")) == key for q in queue):
        queue.append(item)
        queue_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue_path

LOOPS = [
    {"loop": "coder", "unit": "agent work order", "learns_from": "gate failures"},
    {"loop": "cold-review", "unit": "independent reviewer", "learns_from": "review feedback"},
    {"loop": "fastlane", "unit": "performance proof", "learns_from": "inconclusive benchmarks"},
    {"loop": "mesh", "unit": "3D solid proof", "learns_from": "non-watertight exports"},
    {"loop": "learning", "unit": "lesson promotion", "learns_from": "every other loop"},
]


def classify_failure(text: str) -> dict[str, Any]:
    lowered = text.lower()
    for category, keywords, action, safe, human in _TAXONOMY:
        if any(keyword in lowered for keyword in keywords):
            return {"category": category, "heal_action": action,
                    "auto_apply": safe, "needs_human": human}
    return {"category": "unknown",
            "heal_action": "record lesson, retry once at higher tier, then human steering",
            "auto_apply": False, "needs_human": True}


def promote_lessons(repo: Path, *, min_hits: int = 2) -> dict[str, Any]:
    """Promote recurring lessons to company rules; queue judgment calls."""
    repo = Path(repo).resolve()
    ledger = FactoryLedger(repo / ".factory")
    lessons = ledger.load_lessons()
    promoted = [lesson for lesson in lessons if lesson.hit_count >= min_hits]
    steering = []
    for lesson in lessons:
        verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")
        if verdict["needs_human"] or lesson.hit_count >= 5:
            steering.append({
                "lesson_id": lesson.id, "category": verdict["category"],
                "lesson": lesson.lesson, "hit_count": lesson.hit_count,
                "decision_needed": verdict["heal_action"],
            })
    factory_dir = repo / ".factory"
    factory_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Factory lessons (promoted, company-wide)",
        "",
        "Every loop reads these before work. A lesson is promoted when it recurs;",
        "one loop's failure teaches the whole factory.",
        "",
    ]
    if promoted:
        for lesson in sorted(promoted, key=lambda item: -item.hit_count):
            verdict = classify_failure(f"{lesson.signature} {lesson.lesson}")
            lines.append(f"- [{verdict['category']}] ({lesson.hit_count}x) {lesson.lesson} "
                         f"Heal: {verdict['heal_action']}.")
    else:
        lines.append("- No lesson has recurred enough to promote yet.")
    lessons_path = factory_dir / "LESSONS.md"
    lessons_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    queue_path = factory_dir / "steering-queue.json"
    queue_path.write_text(json.dumps(steering, indent=2), encoding="utf-8")
    return {
        "lessons_total": len(lessons),
        "promoted": len(promoted),
        "steering_queue": steering,
        "lessons_file": str(lessons_path),
        "queue_file": str(queue_path),
    }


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
        except Exception:
            precedent = None
        actions.append({
            "lesson_id": lesson.id, "hit_count": lesson.hit_count,
            "category": verdict["category"], "heal_action": verdict["heal_action"],
            "auto_apply": verdict["auto_apply"], "needs_human": verdict["needs_human"],
            "recalled_precedent": precedent,
        })
    state_path = repo / ".factory" / "state.json"
    state = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {"status": "unreadable_state_file"}
    return {
        "repo": str(repo),
        "loops": LOOPS,
        "state_status": state.get("status", "no_run_yet"),
        "lessons_total": len(lessons),
        "auto_healable": sum(1 for a in actions if a["auto_apply"]),
        "needs_human": sum(1 for a in actions if a["needs_human"]),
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
- A recurring lesson is promoted to company-wide rules every loop reads.
- Automatic healing applies only to safe actions: context shrink, scope split, gate rerun, tier escalation.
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
'''


def scaffold_heal(repo: Path) -> list[Path]:
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "self-healing-factory.md": rattle_heal_contract_text(),
        root / "rattle-heal" / "src" / "lib.rt": rattle_heal_source_text(),
        root / "rattle-heal" / "README.md": (
            "# rattle-heal\n\nSelf-learning, self-healing factory lane "
            "(`sf heal demo|report|promote|plan`), written around a Rattle contract. "
            "Many agent loops, human steering queue, lessons promoted company-wide.\n"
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
    """Simulate three loops failing, learning, healing, and steering."""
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
            "steering_queue": promoted["steering_queue"],
            "actions": report["actions"],
            "rule": report["rule"],
        }
