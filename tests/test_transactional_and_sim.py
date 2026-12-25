"""Tests for Cycle 2: Transactional dark-mode merges, rebase-on-conflict recovery, and pre-flight DAG simulator."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory.cli import main as cli_main
from software_factory.config import FactoryConfig
from software_factory.engine import FactoryEngine
from software_factory.ledger import FactoryLedger
from software_factory.mcp_server import handle_message
from software_factory.models import FactoryState, WorkOrder
from software_factory.planner_sim import format_simulation_report, simulate_dag
from software_factory.runners import MockRunner


def _init_repo(path: Path) -> str:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "AGENTS.md").write_text("# AGENTS\nKeep tests clean.\n", encoding="utf-8")
    (path / "a.py").write_text("def a(): return 0\n", encoding="utf-8")
    (path / "b.py").write_text("def b(): return 0\n", encoding="utf-8")
    (path / "shared.py").write_text("X = 0\n\n\n\n\n\n\n\n\n\nY = 0\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(path), check=True, capture_output=True)
    return subprocess.run(
        ["git", "rev-parse", "main"], cwd=str(path), check=True, capture_output=True, text=True
    ).stdout.strip()


class TransactionalDarkModeTests(unittest.TestCase):
    def test_transactional_dark_rolls_back_main_when_downstream_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            head_before = _init_repo(repo)
            cfg = FactoryConfig(
                mode="dark",
                runner="mock",
                base_branch="main",
                transactional_dark=True,
            )
            cfg.gates.test_cmd = ""
            cfg.budget.max_attempts_per_order = 1

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["order_id"] == "WO-1":
                    (wt / "a.py").write_text("def a(): return 42\n", encoding="utf-8")
                    return True, "wo1 done"
                (wt / "b.py").write_text("def b(): return -1\n", encoding="utf-8")
                return True, "wo2 broken"

            ledger = FactoryLedger(repo / ".factory")
            state = FactoryState(
                run_id="tx-fail",
                repo_root=str(repo),
                base_branch="main",
                mode="dark",
                orders=[
                    WorkOrder(
                        id="WO-1",
                        title="Update a",
                        scope_files=["a.py"],
                        acceptance_cmd='python3 -c "from a import a; assert a() == 42"',
                    ),
                    WorkOrder(
                        id="WO-2",
                        title="Broken downstream",
                        depends_on=["WO-1"],
                        scope_files=["b.py"],
                        acceptance_cmd='python3 -c "from b import b; assert b() == 99"',
                    ),
                ],
            )
            final = FactoryEngine(repo, cfg, MockRunner(coder_handler=coder), ledger=ledger).run(state=state)
            self.assertEqual(final.status, "failed")
            self.assertEqual(final.orders[0].status, "done")
            self.assertEqual(final.orders[1].status, "failed")

            head_after = subprocess.run(
                ["git", "rev-parse", "main"], cwd=str(repo), check=True, capture_output=True, text=True
            ).stdout.strip()
            self.assertEqual(head_before, head_after)
            self.assertEqual((repo / "a.py").read_text(encoding="utf-8"), "def a(): return 0\n")

            events = [e["event"] for e in ledger.load_events()]
            self.assertIn("transactional_staging_created", events)
            self.assertIn("transactional_rollback", events)
            ok_chain, errs, _ = ledger.verify_event_chain()
            self.assertTrue(ok_chain, errs)

    def test_transactional_dark_promotes_atomically_when_all_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            head_before = _init_repo(repo)
            cfg = FactoryConfig(
                mode="dark",
                runner="mock",
                base_branch="main",
                transactional_dark=True,
            )
            cfg.gates.test_cmd = ""

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["order_id"] == "WO-1":
                    (wt / "a.py").write_text("def a(): return 11\n", encoding="utf-8")
                else:
                    (wt / "b.py").write_text("def b(): return 22\n", encoding="utf-8")
                return True, "ok"

            ledger = FactoryLedger(repo / ".factory")
            state = FactoryState(
                run_id="tx-ok",
                repo_root=str(repo),
                base_branch="main",
                mode="dark",
                orders=[
                    WorkOrder(
                        id="WO-1",
                        title="Update a",
                        scope_files=["a.py"],
                        acceptance_cmd='python3 -c "from a import a; assert a() == 11"',
                    ),
                    WorkOrder(
                        id="WO-2",
                        title="Update b after a",
                        depends_on=["WO-1"],
                        scope_files=["b.py"],
                        acceptance_cmd='python3 -c "from a import a; from b import b; assert a() + b() == 33"',
                    ),
                ],
            )
            final = FactoryEngine(repo, cfg, MockRunner(coder_handler=coder), ledger=ledger).run(state=state)
            self.assertEqual(final.status, "completed")
            head_after = subprocess.run(
                ["git", "rev-parse", "main"], cwd=str(repo), check=True, capture_output=True, text=True
            ).stdout.strip()
            self.assertNotEqual(head_before, head_after)
            self.assertEqual((repo / "a.py").read_text(encoding="utf-8"), "def a(): return 11\n")
            self.assertEqual((repo / "b.py").read_text(encoding="utf-8"), "def b(): return 22\n")
            events = [e["event"] for e in ledger.load_events()]
            self.assertIn("transactional_promoted", events)

    def test_rebase_on_conflict_recovers_and_reruns_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            cfg = FactoryConfig(
                mode="dark",
                runner="mock",
                base_branch="main",
                rebase_on_conflict=True,
            )
            cfg.gates.test_cmd = ""

            # Simulate main advancing cleanly on another file while WO-1 edits a.py,
            # forcing a rebase path if merge_into initially encounters a conflict.
            from software_factory.worktree import WorktreeManager
            wt_mgr = WorktreeManager(repo, repo / ".factory" / "worktrees")
            original_merge = wt_mgr.merge_into
            first_call = {"done": False}

            def flaky_merge(branch: str, target_branch: str):
                if not first_call["done"]:
                    first_call["done"] = True
                    # Advance main on an orthogonal file while WO-1 is merging
                    (repo / "b.py").write_text("def b(): return 7\n", encoding="utf-8")
                    subprocess.run(["git", "add", "b.py"], cwd=str(repo), check=True, capture_output=True)
                    subprocess.run(["git", "commit", "-m", "concurrent main advance"], cwd=str(repo), check=True, capture_output=True)
                    return False, "", "simulated conflict requiring rebase"
                return original_merge(branch, target_branch)

            wt_mgr.merge_into = flaky_merge  # type: ignore[method-assign]

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                (wt / "a.py").write_text("def a(): return 5\n", encoding="utf-8")
                return True, "ok"

            ledger = FactoryLedger(repo / ".factory")
            state = FactoryState(
                run_id="rb-1",
                repo_root=str(repo),
                base_branch="main",
                mode="dark",
                orders=[
                    WorkOrder(
                        id="WO-RB",
                        title="Update a with rebase",
                        scope_files=["a.py"],
                        acceptance_cmd='python3 -c "from a import a; assert a() == 5"',
                    )
                ],
            )
            final = FactoryEngine(repo, cfg, MockRunner(coder_handler=coder), ledger=ledger, worktrees=wt_mgr).run(state=state)
            self.assertEqual(final.status, "completed")
            events = [e["event"] for e in ledger.load_events()]
            self.assertIn("order_rebased_and_regaged", events)
            self.assertEqual((repo / "a.py").read_text(encoding="utf-8"), "def a(): return 5\n")
            self.assertEqual((repo / "b.py").read_text(encoding="utf-8"), "def b(): return 7\n")


class DagSimulatorTests(unittest.TestCase):
    def test_simulate_dag_waves_critical_path_scope_conflicts_and_budget(self) -> None:
        cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
        cfg.budget.max_parallel = 2
        orders = [
            WorkOrder(id="WO-1", title="Core module", scope_files=["src/core.py"], complexity=0.2),
            WorkOrder(id="WO-2", title="Overlaps core", scope_files=["src/core.py"], complexity=0.2),
            WorkOrder(id="WO-3", title="Independent CLI", scope_files=["src/cli.py"], complexity=0.3),
            WorkOrder(
                id="WO-4",
                title="Hard security integration",
                depends_on=["WO-1", "WO-3"],
                scope_files=["src/auth.py"],
                tags=["security"],
                complexity=0.8,
            ),
        ]
        sim = simulate_dag(orders, cfg)
        self.assertEqual(sim["orders_count"], 4)
        self.assertEqual(sim["critical_path_length"], 2)
        self.assertGreaterEqual(len(sim["scope_conflicts"]), 1)
        self.assertEqual(sim["scope_conflicts"][0]["orders"], ["WO-1", "WO-2"])
        self.assertEqual(sim["budget_verdict"], "feasible")

        # Hard security order routes directly to Carbon
        wo4 = next(r for r in sim["routes"] if r["id"] == "WO-4")
        self.assertEqual(wo4["attempt_1_tier"], "hard")
        self.assertIn("carbon", wo4["attempt_1_model"])

        report = format_simulation_report(sim)
        self.assertIn("DAG Simulation:", report)
        self.assertIn("critical_path", report)

        # Tiny token budget triggers exceeds_budget
        cfg.budget.max_total_tokens = 100
        sim_over = simulate_dag(orders, cfg)
        self.assertEqual(sim_over["budget_verdict"], "exceeds_budget")
        self.assertTrue(sim_over["warnings"])

    def test_cli_and_mcp_simulate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orders_file = root / "orders.json"
            orders_file.write_text(
                json.dumps(
                    {
                        "orders": [
                            {"id": "WO-1", "title": "A", "scope_files": ["a.py"]},
                            {"id": "WO-2", "title": "B", "scope_files": ["b.py"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc = cli_main(["simulate", "--repo", str(root), "--orders", str(orders_file)])
            self.assertEqual(rc, 0)

            rc_over = cli_main(
                ["simulate", "--repo", str(root), "--orders", str(orders_file), "--max-tokens", "50"]
            )
            self.assertEqual(rc_over, 2)

            mcp_res = handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 201,
                    "method": "tools/call",
                    "params": {
                        "name": "simulate_dag",
                        "arguments": {
                            "spec_text": "# Demo\n- [ ] Build parser\n- [ ] Harden auth security\n",
                            "max_parallel": 2,
                        },
                    },
                }
            )
            self.assertFalse(mcp_res["result"]["isError"])
            sc = mcp_res["result"]["structuredContent"]
            self.assertEqual(sc["orders_count"], 2)
            self.assertEqual(sc["budget_verdict"], "feasible")


if __name__ == "__main__":
    unittest.main()
