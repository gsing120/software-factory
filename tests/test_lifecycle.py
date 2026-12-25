"""WP2: closed vocabularies and legal moves."""

from __future__ import annotations

import itertools
import json
import unittest
from pathlib import Path

from software_factory.bans import load_ban_rules, scan_file_for_rule, self_test_rules
from software_factory.learning import _TAXONOMY, classify_failure
from software_factory.lifecycle import (
    TRANSITIONS,
    AttemptOutcome,
    FailureCategory,
    IllegalTransition,
    ImproveStatus,
    LessonStatus,
    OrderStatus,
    ReviewDecision,
    RunStatus,
    advance,
    parse_state,
)
from software_factory.models import FactoryState, FailureLesson, ReviewVerdict, WorkOrder

ROOT = Path(__file__).resolve().parent.parent


def _rule(rule_id: str):
    rules = load_ban_rules(ROOT, packs=(), rules_file=".factory/rules.toml")
    return next(r for r in rules if r.id == rule_id)


class LifecycleTests(unittest.TestCase):
    def test_every_move_in_table_and_no_other(self) -> None:
        self.assertEqual(
            set(TRANSITIONS), {OrderStatus, AttemptOutcome, RunStatus, LessonStatus, ImproveStatus}
        )
        for enum_cls, table in TRANSITIONS.items():
            self.assertEqual(set(table), set(enum_cls), enum_cls)
            for current, new in itertools.product(enum_cls, repeat=2):
                if new in table[current]:
                    self.assertIs(advance(current, new), new)
                else:
                    with self.assertRaises(IllegalTransition):
                        advance(current, new)

    def test_done_to_pending_raises_with_legal_moves_in_message(self) -> None:
        with self.assertRaisesRegex(IllegalTransition, "final"):
            advance(OrderStatus.DONE, OrderStatus.PENDING)
        with self.assertRaisesRegex(IllegalTransition, "blocked, running"):
            advance(OrderStatus.PENDING, OrderStatus.DONE)

    def test_set_status_refuses_illegal_move_and_allows_repeat(self) -> None:
        order = WorkOrder(id="a", title="t")
        order.set_status(OrderStatus.RUNNING)
        order.set_status(OrderStatus.DONE)
        order.set_status(OrderStatus.DONE)
        with self.assertRaises(IllegalTransition):
            order.set_status(OrderStatus.PENDING)

    def test_parse_state_accepts_legacy_spellings(self) -> None:
        self.assertIs(parse_state(AttemptOutcome, "GATE-FAILED"), AttemptOutcome.GATE_FAILED)
        self.assertIs(parse_state(RunStatus, " Budget Exceeded "), RunStatus.BUDGET_EXCEEDED)
        self.assertIs(parse_state(OrderStatus, "complete", legacy={"complete": "done"}), OrderStatus.DONE)
        with self.assertRaisesRegex(ValueError, "known: pending, running"):
            parse_state(OrderStatus, "faild")

    def test_from_dict_types_states_and_keeps_json(self) -> None:
        order = WorkOrder.from_dict({"id": "a", "title": "t", "status": "running"})
        self.assertIs(order.status, OrderStatus.RUNNING)
        self.assertEqual(json.loads(json.dumps(order.to_dict()))["status"], "running")
        state = FactoryState.from_dict({"run_id": "r", "objective": "o", "status": "planned"})
        self.assertIs(state.status, RunStatus.PLANNED)
        lesson = FailureLesson.from_dict({"id": "L-1", "signature": "s", "lesson": "x", "file_globs": []})
        self.assertIs(lesson.status, LessonStatus.OBSERVED)

    def test_unknown_review_decision_still_asks_for_changes(self) -> None:
        for raw in ("approved", "yes", ""):
            self.assertIs(ReviewVerdict.from_dict({"decision": raw}).decision, ReviewDecision.REQUEST_CHANGES)

    def test_taxonomy_is_exhaustive(self) -> None:
        self.assertEqual(set(_TAXONOMY), set(FailureCategory))
        self.assertIs(classify_failure("nothing familiar here")["category"], FailureCategory.UNKNOWN)

    def test_existing_ledgers_and_receipts_still_load(self) -> None:
        loaded = 0
        for path in sorted([*(ROOT / "tests").rglob("*.json"), *(ROOT / "docs" / "examples").rglob("*.json")]):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "orders" in data and "run_id" in data:
                FactoryState.from_dict(data)
                loaded += 1
        record = {"run_id": "r", "objective": "o", "status": "completed", "orders": [
            {"id": "a", "title": "t", "status": "done",
             "attempts": [{"attempt": 1, "tier": "coder", "outcome": "passed",
                           "review": {"decision": "approve"}}]}]}
        self.assertEqual(FactoryState.from_dict(record).to_dict()["orders"][0]["attempts"][0]["outcome"], "passed")


class VocabLintTests(unittest.TestCase):
    def _hits(self, rule_id: str, source: str, path: str = "software_factory/engine.py") -> int:
        return len(scan_file_for_rule(path, source, _rule(rule_id), added_lines=None))

    def test_vocab_lint_flags_typo(self) -> None:
        for bad in ('if order.status == "faild":\n    pass\n', 'order.status = "don"\n',
                    'R(outcome="pased")\n', 'x = v.decision in ("approve", "aprove")\n'):
            self.assertEqual(self._hits("SF-VOCAB", bad), 1, bad)

    def test_vocab_lint_passes_known_value(self) -> None:
        good = 'if order.status == "failed" or v.decision in ("approve", "enforce_rule"):\n    pass\n'
        self.assertEqual(self._hits("SF-VOCAB", good), 0)

    def test_vocab_lint_skips_lane_modules(self) -> None:
        self.assertEqual(self._hits("SF-VOCAB", 'x.status = "weird"\n', "software_factory/human.py"), 0)

    def test_lifecycle_lint_counts_direct_assign(self) -> None:
        for bad in ("order.status = new\n", "setattr(order, 'status', new)\n",
                    "order.__dict__['outcome'] = new\n", "a.decision, b = c\n"):
            self.assertEqual(self._hits("SF-LIFECYCLE", bad), 1, bad)
        self.assertEqual(self._hits("SF-LIFECYCLE", "order.set_status(new)\n"), 0)
        self.assertEqual(self._hits("SF-LIFECYCLE", "o.status = n\n", "software_factory/models.py"), 0)

    def test_brand_bypass_rule(self) -> None:
        bad = "x = str.__new__(OrderId, 'junk')\n"
        self.assertEqual(self._hits("SF-BRAND-BYPASS", bad), 1)
        self.assertEqual(self._hits("SF-BRAND-BYPASS", bad, "software_factory/ids.py"), 0)

    def test_repo_rules_pass_their_own_samples(self) -> None:
        rules = load_ban_rules(ROOT, rules_file=".factory/rules.toml")
        self.assertEqual(self_test_rules(rules), [])


if __name__ == "__main__":
    unittest.main()
