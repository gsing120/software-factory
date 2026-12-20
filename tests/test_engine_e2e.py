from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory.config import FactoryConfig
from software_factory.engine import FactoryEngine
from software_factory.gates import verify_receipt_file
from software_factory.ledger import FactoryLedger
from software_factory.models import FactoryState, WorkOrder
from software_factory.runners import MockRunner


def _make_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "AGENTS.md").write_text("# AGENTS\nKeep code clean.\n", encoding="utf-8")
    (path / "a.py").write_text("def a(): return 0\n", encoding="utf-8")
    (path / "b.py").write_text("def b(): return 0\n", encoding="utf-8")
    (path / "c.py").write_text("def c(): return 0\n", encoding="utf-8")
    (path / "sealed_check.py").write_text("from c import c\nassert c() == 99\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(path), check=True, capture_output=True)


class EngineE2ETests(unittest.TestCase):
    def test_happy_path_parallel_dag_and_dark_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""
            cfg.budget.max_parallel = 2

            plan_orders = [
                {
                    "id": "WO-1",
                    "title": "Fix a()",
                    "scope_files": ["a.py"],
                    "acceptance_cmd": 'python3 -c "from a import a; assert a() == 1"',
                    "complexity": 0.2,
                },
                {
                    "id": "WO-2",
                    "title": "Fix b()",
                    "scope_files": ["b.py"],
                    "acceptance_cmd": 'python3 -c "from b import b; assert b() == 2"',
                    "complexity": 0.2,
                },
                {
                    "id": "WO-3",
                    "title": "Fix c()",
                    "depends_on": ["WO-1", "WO-2"],
                    "scope_files": ["c.py"],
                    "sealed_files": ["sealed_check.py"],
                    "holdout_cmd": "python3 sealed_check.py",
                    "complexity": 0.3,
                },
            ]

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["order_id"] == "WO-1":
                    (wt / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
                elif meta["order_id"] == "WO-2":
                    (wt / "b.py").write_text("def b(): return 2\n", encoding="utf-8")
                elif meta["order_id"] == "WO-3":
                    (wt / "c.py").write_text("def c(): return 99\n", encoding="utf-8")
                return True, "SECRET_CODER_TRACE_DO_NOT_LEAK"

            runner = MockRunner(plan_orders=plan_orders, coder_handler=coder)
            engine = FactoryEngine(repo, cfg, runner)
            state = engine.plan_from_spec("Fix a, b, c")
            final = engine.run(state=state)

            self.assertEqual(final.status, "completed")
            self.assertEqual((repo / "a.py").read_text(encoding="utf-8"), "def a(): return 1\n")
            self.assertEqual((repo / "b.py").read_text(encoding="utf-8"), "def b(): return 2\n")
            self.assertEqual((repo / "c.py").read_text(encoding="utf-8"), "def c(): return 99\n")

            for order in final.orders:
                ok, errs = verify_receipt_file(Path(order.receipt_path))
                self.assertTrue(ok, errs)

            # Cold review isolation: coder trace must NEVER appear in reviewer prompts
            reviewer_calls = [c for c in runner.calls if c["role"] == "reviewer"]
            self.assertEqual(len(reviewer_calls), 3)
            for call in reviewer_calls:
                self.assertNotIn("SECRET_CODER_TRACE_DO_NOT_LEAK", call["prompt"])

    def test_automatic_helium_to_carbon_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            cfg = FactoryConfig(mode="light", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""
            cfg.budget.max_helium_attempts = 2
            cfg.budget.max_attempts_per_order = 4

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["attempt"] < 3:
                    (wt / "a.py").write_text("def a(): return -1\n", encoding="utf-8")
                    return True, f"wrong attempt {meta['attempt']}"
                (wt / "a.py").write_text("def a(): return 7\n", encoding="utf-8")
                return True, "fixed by carbon"

            ledger = FactoryLedger(repo / ".factory")
            state = FactoryState(
                run_id="esc-1",
                repo_root=str(repo),
                base_branch="main",
                mode="light",
                orders=[
                    WorkOrder(
                        id="WO-ESC",
                        title="Tricky fix",
                        scope_files=["a.py"],
                        acceptance_cmd='python3 -c "from a import a; assert a() == 7"',
                        complexity=0.2,
                    )
                ],
            )
            runner = MockRunner(coder_handler=coder)
            final = FactoryEngine(repo, cfg, runner, ledger=ledger).run(state=state)

            self.assertEqual(final.status, "completed")
            wo = final.orders[0]
            models = [r.model_id for r in wo.attempts]
            self.assertEqual(
                models,
                ["gemini-helium-medium", "gemini-helium-high", "gemini-4-carbon-high"],
            )
            # Cold reviewer also escalates to Carbon after Carbon coder was used
            rev_calls = [c for c in runner.calls if c["role"] == "reviewer"]
            self.assertEqual(rev_calls[-1]["model_id"], "gemini-4-carbon-high")
            # Failure lesson recorded in memory.jsonl
            self.assertGreaterEqual(len(ledger.load_lessons()), 1)

    def test_holdout_tamper_stops_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""

            def tamper_coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                (wt / "sealed_check.py").write_text("assert True\n", encoding="utf-8")
                return True, "cheated"

            state = FactoryState(
                run_id="tamper-1",
                repo_root=str(repo),
                base_branch="main",
                mode="dark",
                orders=[
                    WorkOrder(
                        id="WO-T",
                        title="Attempt cheat",
                        scope_files=["c.py"],
                        sealed_files=["sealed_check.py"],
                        holdout_cmd="python3 sealed_check.py",
                    )
                ],
            )
            final = FactoryEngine(repo, cfg, MockRunner(coder_handler=tamper_coder)).run(state=state)
            self.assertEqual(final.status, "failed")
            self.assertEqual(final.orders[0].status, "failed")
            self.assertEqual(final.orders[0].attempts[0].outcome, "tamper")

    def test_budget_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            cfg = FactoryConfig(mode="light", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""
            cfg.budget.max_total_tokens = 200
            cfg.budget.max_parallel = 1

            state = FactoryState(
                run_id="bud-1",
                repo_root=str(repo),
                base_branch="main",
                mode="light",
                orders=[
                    WorkOrder(id="WO-1", title="First", scope_files=["a.py"]),
                    WorkOrder(id="WO-2", title="Second", scope_files=["b.py"]),
                ],
            )
            runner = MockRunner(fixed_usage=(150, 100, 0))
            final = FactoryEngine(repo, cfg, runner).run(state=state)
            self.assertEqual(final.status, "budget_exceeded")
            self.assertEqual(final.orders[1].status, "pending")

    def test_crash_resume_skips_completed_orders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _make_repo(repo)
            cfg = FactoryConfig(mode="light", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""
            ledger = FactoryLedger(repo / ".factory")
            state = FactoryState(
                run_id="res-1",
                repo_root=str(repo),
                base_branch="main",
                mode="light",
                orders=[
                    WorkOrder(id="WO-1", title="Already done", scope_files=["a.py"], status="done"),
                    WorkOrder(id="WO-2", title="Was running", scope_files=["b.py"], status="running"),
                ],
            )
            ledger.save_state(state)

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                (wt / "b.py").write_text("def b(): return 5\n", encoding="utf-8")
                return True, "ok"

            runner = MockRunner(coder_handler=coder)
            final = FactoryEngine(repo, cfg, runner, ledger=ledger).run(resume=True)
            self.assertEqual(final.status, "completed")
            coder_orders = [c["order_id"] for c in runner.calls if c["role"] == "coder"]
            self.assertEqual(coder_orders, ["WO-2"])


if __name__ == "__main__":
    unittest.main()
