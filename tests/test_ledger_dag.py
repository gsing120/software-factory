from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.ledger import (
    FactoryLedger,
    mark_blocked_dependents,
    scopes_overlap,
    select_runnable,
    validate_dag,
)
from software_factory.models import FactoryState, WorkOrder


class LedgerDagTests(unittest.TestCase):
    def test_validate_dag_cycles_and_missing(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing ID"):
            validate_dag([WorkOrder(id="A", title="A", depends_on=["NOPE"])])

        with self.assertRaisesRegex(ValueError, "Cycle detected"):
            validate_dag(
                [
                    WorkOrder(id="A", title="A", depends_on=["B"]),
                    WorkOrder(id="B", title="B", depends_on=["C"]),
                    WorkOrder(id="C", title="C", depends_on=["A"]),
                ]
            )

        validate_dag(
            [
                WorkOrder(id="A", title="A"),
                WorkOrder(id="B", title="B", depends_on=["A"]),
            ]
        )

    def test_file_scope_conflict_avoidance(self) -> None:
        self.assertTrue(scopes_overlap(["src/app.py"], ["src/app.py"]))
        self.assertTrue(scopes_overlap(["src"], ["src/app.py"]))
        self.assertTrue(scopes_overlap([], ["src/app.py"]))
        self.assertFalse(scopes_overlap(["src/a.py"], ["src/b.py"]))

        orders = [
            WorkOrder(id="WO-1", title="One", scope_files=["app.py"], priority=1),
            WorkOrder(id="WO-2", title="Two", scope_files=["app.py"], priority=2),
            WorkOrder(id="WO-3", title="Three", scope_files=["utils.py"], priority=3),
            WorkOrder(id="WO-4", title="Four", depends_on=["WO-1"], scope_files=["api.py"], priority=0),
        ]
        ready = select_runnable(orders, in_flight_ids=set(), max_slots=4)
        self.assertEqual([o.id for o in ready], ["WO-1", "WO-3"])

        # While WO-1 is in flight, WO-2 (same scope) must wait
        ready2 = select_runnable(orders, in_flight_ids={"WO-1"}, max_slots=2)
        self.assertEqual([o.id for o in ready2], ["WO-3"])

    def test_mark_blocked_dependents(self) -> None:
        orders = [
            WorkOrder(id="A", title="A", status="failed"),
            WorkOrder(id="B", title="B", depends_on=["A"], status="pending"),
            WorkOrder(id="C", title="C", depends_on=["B"], status="pending"),
            WorkOrder(id="D", title="D", status="pending"),
        ]
        blocked = mark_blocked_dependents(orders)
        self.assertEqual(set(blocked), {"B", "C"})
        self.assertEqual(orders[3].status, "pending")

    def test_atomic_persistence_and_lesson_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = FactoryLedger(Path(tmp) / ".factory")
            state = FactoryState(
                run_id="run-1",
                repo_root=tmp,
                base_branch="main",
                mode="light",
                orders=[WorkOrder(id="WO-1", title="Test")],
            )
            ledger.save_state(state)
            reloaded = ledger.load_state()
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(reloaded.run_id, "run-1")
            self.assertEqual(reloaded.orders[0].id, "WO-1")

            l1 = ledger.record_lesson("Test: Fail X", ["a.py"], "Avoid X")
            l2 = ledger.record_lesson("test: fail x", ["b.py"], "Avoid X clearly")
            self.assertEqual(l1.id, l2.id)
            self.assertEqual(l2.hit_count, 2)
            self.assertEqual(set(l2.file_globs), {"a.py", "b.py"})


if __name__ == "__main__":
    unittest.main()
