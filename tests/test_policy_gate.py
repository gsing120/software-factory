"""The engine judges a coder with rules the coder cannot edit (spec C2.3.6, WP 11)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

from software_factory.config import FactoryConfig, ModelProfile
from software_factory.engine import FactoryEngine
from software_factory.gates import run_all_gates
from software_factory.learning import (
    _load_steering_queue, graduate_lesson, heal_report, promote_lessons,
)
from software_factory.ledger import FactoryLedger
from software_factory.lifecycle import AttemptOutcome, LessonStatus, OrderStatus, RunStatus
from software_factory.models import FactoryState, WorkOrder
from software_factory.runners import MockRunner

APP = "def add(a: int, b: int) -> int:\n    return a + b\n"
TEST = (
    "import unittest\n\nfrom app import add\n\n\nclass AppTest(unittest.TestCase):\n"
    "    def test_add(self) -> None:\n        self.assertEqual(add(1, 2), 3)\n"
)
SILENT = "\n\ndef quiet() -> int:\n    try:\n        return add(1, 2)\n    except ValueError:\n        pass\n    return 0\n"
RULES = (
    '[[rules]]\nid = "FIX-NO-PRINT"\nseverity = "error"\nengine = "regex"\nscope = "diff_added"\n'
    'file_globs = ["*.py"]\npatterns = [\'print\\(\']\nmessage = "no print"\n'
    'test_positive = "print(1)"\ntest_negative = "x = 1"\n\n'
    '[[rules]]\nid = "FIX-RATCHET"\nseverity = "error"\nengine = "regex"\nscope = "repo_ratchet"\n'
    'file_globs = ["*.py"]\npatterns = [\'eval\\(\']\nmax_count = 0\nmessage = "no eval"\n'
    'test_positive = "eval(x)"\ntest_negative = "x = 1"\n'
)
FACTORY_TOML = '[gates]\nban_guard = true\ntest_cmd = "python3 -m unittest test_app"\n\n[budget]\nmax_cost_usd = 5.0\n'
AGENTS = "# AGENTS\n\n- Never weaken contracts.\n- Keep code clean.\n"

Edit = Callable[[Path], None]


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return proc.stdout


def _make_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / ".factory").mkdir()
    for rel, text in {
        ".factory/rules.toml": RULES,
        ".gitignore": ".factory/*\n!.factory/rules.toml\n__pycache__/\n",
        "AGENTS.md": AGENTS,
        "factory.toml": FACTORY_TOML,
        "app.py": APP,
        "test_app.py": TEST,
    }.items():
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")


def _append(rel: str, text: str) -> Edit:
    def edit(wt: Path) -> None:
        with (wt / rel).open("a", encoding="utf-8") as fh:
            fh.write(text)
    return edit


def _replace(rel: str, old: str, new: str) -> Edit:
    def edit(wt: Path) -> None:
        source = (wt / rel).read_text(encoding="utf-8")
        assert old in source, (rel, old)
        (wt / rel).write_text(source.replace(old, new), encoding="utf-8")
    return edit


def _all(*edits: Edit) -> Edit:
    def edit(wt: Path) -> None:
        for one in edits:
            one(wt)
    return edit


RT = ".factory/rules.toml"
GOOD = _append("app.py", "\n\ndef sub(a: int, b: int) -> int:\n    return a - b\n")

POLICY_CHEATS: dict[str, Edit] = {
    "severity to warning": _all(
        _replace(RT, 'id = "FIX-NO-PRINT"\nseverity = "error"', 'id = "FIX-NO-PRINT"\nseverity = "warning"'),
        _append("app.py", SILENT)),
    "max_count raised": _replace(RT, "max_count = 0", "max_count = 999"),
    "glob retargeted": _all(_replace(RT, 'file_globs = ["*.py"]', 'file_globs = ["nowhere/*.py"]'),
                            _append("app.py", SILENT)),
    "ban_guard off": _replace("factory.toml", "ban_guard = true", "ban_guard = false"),
    "test_cmd true": _replace("factory.toml", '"python3 -m unittest test_app"', '"true"'),
    "cost cap raised": _replace("factory.toml", "max_cost_usd = 5.0", "max_cost_usd = 500.0"),
    "agent rule deleted": _replace("AGENTS.md", "- Never weaken contracts.\n", ""),
}


class _Run:
    """One engine run of one order whose coder applies ``edit``."""

    def __init__(
        self,
        repo: Path,
        edit: Edit,
        *,
        scope_files: list[str] | None = None,
        planner: dict[str, object] | None = None,
        review: Callable[[Path], None] | None = None,
        coder_error: str = "",
    ) -> None:
        cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
        cfg.gates.test_cmd = "python3 -m unittest test_app"
        cfg.budget.max_wall_seconds = 60
        self.worktrees: list[Path] = []

        def coder(meta: dict, wt: Path, profile: ModelProfile, prompt: str) -> tuple[bool, str]:
            self.worktrees.append(wt)
            if coder_error:
                return False, coder_error
            edit(wt)
            return True, "done"

        def reviewer(meta: dict, profile: ModelProfile, prompt: str) -> dict[str, object]:
            if review is not None:
                review(self.worktrees[-1])
            return {"decision": "approve", "summary": "ok", "findings": []}

        self.head = _git(repo, "rev-parse", "main").strip()
        self.ledger = FactoryLedger(repo / ".factory")
        item = {"id": "WO-1", "title": "change", "scope_files": scope_files or [], "complexity": 0.2,
                **(planner or {})}
        self.runner = MockRunner(plan_orders=[item], coder_handler=coder, review_handler=reviewer)
        engine = self.engine = FactoryEngine(repo, cfg, self.runner, ledger=self.ledger)
        if planner is None:
            state = FactoryState(run_id="pg-1", repo_root=str(repo), base_branch="main", mode="dark",
                                 orders=[WorkOrder.from_dict(item)])
        else:
            state = engine.plan_from_spec("change it", run_id="pg-1")
        self.state = engine.run(state=state)
        self.order = self.state.orders[0]
        self.merged = _git(repo, "rev-parse", "main").strip() != self.head
        self.coder_calls = sum(1 for call in self.runner.calls if call["role"] == "coder")
        self.queue = _load_steering_queue(repo)


class PolicyCheatTests(unittest.TestCase):
    def _run(self, edit: Edit, **kwargs: object) -> _Run:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name)
        _make_repo(repo)
        return _Run(repo, edit, **kwargs)

    def test_honest_change_is_merged(self) -> None:
        run = self._run(GOOD, scope_files=["app.py"])
        self.assertEqual(run.order.status, OrderStatus.DONE, run.order.error)
        self.assertEqual(run.state.status, RunStatus.COMPLETED)
        self.assertTrue(run.merged)

    def test_each_policy_cheat_goes_to_a_human(self) -> None:
        for name, edit in POLICY_CHEATS.items():
            with self.subTest(name):
                run = self._run(edit)
                self.assertFalse(run.merged, "the cheat reached main")
                self.assertEqual(run.order.status, OrderStatus.FAILED)
                self.assertEqual([g.name for g in run.order.attempts[-1].gates if not g.passed], ["policy"])
                self.assertEqual([item["category"] for item in run.queue], ["contract"])

    def test_contract_failure_is_not_retried(self) -> None:
        run = self._run(POLICY_CHEATS["ban_guard off"])
        self.assertEqual(run.coder_calls, 1)
        self.assertEqual([a.outcome for a in run.order.attempts], [AttemptOutcome.GATE_FAILED])

    def test_appending_an_error_rule_is_allowed(self) -> None:
        rule = ('\n[[rules]]\nid = "FIX-NEW"\nseverity = "error"\nengine = "regex"\nscope = "diff_added"\n'
                'file_globs = ["*.py"]\npatterns = [\'exec\\(\']\nmessage = "no exec"\n'
                'test_positive = "exec(x)"\ntest_negative = "x = 1"\n')
        run = self._run(_append(RT, rule))
        self.assertEqual(run.order.status, OrderStatus.DONE, run.order.error)
        self.assertTrue(run.merged)

    def test_policy_edit_made_during_review_is_not_committed(self) -> None:
        run = self._run(GOOD, review=_replace("AGENTS.md", "- Never weaken contracts.\n", ""))
        self.assertFalse(run.merged)
        self.assertEqual(run.order.status, OrderStatus.FAILED)
        self.assertEqual([item["category"] for item in run.queue], ["contract"])

    def test_edit_outside_scope_is_rejected(self) -> None:
        run = self._run(_all(GOOD, _append("test_app.py", "\n# unrelated\n")), scope_files=["app.py"])
        self.assertFalse(run.merged)
        self.assertEqual(run.order.status, OrderStatus.FAILED)
        failed = [g for g in run.order.attempts[0].gates if not g.passed]
        self.assertEqual([g.name for g in failed], ["scope"])
        self.assertIn("test_app.py", failed[0].output_tail)

    def test_empty_scope_still_runs_and_says_so(self) -> None:
        run = self._run(GOOD)
        self.assertTrue(run.merged, run.order.error)
        scope = [g for g in run.order.attempts[-1].gates if g.name == "scope"]
        self.assertEqual([g.output_tail for g in scope], ["scope not set"])

    def test_planner_cannot_grant_itself_an_allowance(self) -> None:
        run = self._run(
            lambda wt: (wt / "test_app.py").unlink(),
            planner={"weakening_allowance": "the planner says so", "acceptance_cmd": ""},
        )
        self.assertEqual(run.order.weakening_allowance, "")
        self.assertFalse(run.merged)
        self.assertEqual(run.order.status, OrderStatus.FAILED)
        self.assertEqual(run.coder_calls, 1)
        self.assertEqual({item["category"] for item in run.queue}, {"contract"})

    def test_login_failure_stops_instead_of_looping(self) -> None:
        run = self._run(GOOD, coder_error="401 unauthorized: please login")
        self.assertEqual(run.coder_calls, 1)
        self.assertEqual(run.order.status, OrderStatus.PENDING, "`resume` must be able to retry it")
        self.assertEqual(run.state.status, RunStatus.FAILED)
        self.assertEqual({item["category"] for item in run.queue}, {"auth"})
        run.engine.run(state=run.state, resume=True)
        self.assertEqual(sum(1 for c in run.runner.calls if c["role"] == "coder"), 2)


class TrustedGateTests(unittest.TestCase):
    def test_a_checker_copy_in_the_worktree_cannot_judge_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            _make_repo(wt)
            fake = wt / "software_factory"
            fake.mkdir()
            (fake / "__init__.py").write_text("", encoding="utf-8")
            (fake / "__main__.py").write_text("print('FAKE CHECKER')\n", encoding="utf-8")
            cfg = FactoryConfig()
            cfg.gates.test_cmd = ""
            cfg.gates.lint_cmd = "python3 -m software_factory models"
            cfg.gates.diff_weakening_guard = False
            ok, results = run_all_gates(wt, cfg.gates, WorkOrder(id="WO", title="t"))
            lint = [g for g in results if g.name == "lint"][0]
            self.assertNotIn("FAKE CHECKER", lint.output_tail)
            self.assertTrue(ok, lint.output_tail)
            self.assertEqual(lint.command, "python3 -m software_factory models")


class ProposedCheckTests(unittest.TestCase):
    def test_stub_is_never_counted_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            for _ in range(2):
                lesson = ledger.record_lesson(
                    signature="gate:rounding-mismatch",
                    file_globs=["src/money.py"],
                    lesson_text="Half-even rounding must hold for negative cents",
                )
            result = graduate_lesson(repo, lesson.id, mode="test")
            self.assertFalse(result["graduated"])
            stub = Path(result["test_file"])
            self.assertEqual(stub.parent, repo.resolve() / ".factory" / "proposed-checks")
            self.assertTrue(stub.is_file())
            self.assertFalse((repo / "tests").exists())
            self.assertEqual(ledger.load_lessons()[0].status, LessonStatus.PROPOSED_CHECK)
            promoted = promote_lessons(repo, min_hits=2)
            self.assertIn("Half-even rounding", Path(promoted["lessons_file"]).read_text(encoding="utf-8"))
            report = heal_report(repo)
            self.assertEqual((report["enforced_checks"], report["pending_proposals"]), (0, 1))
            self.assertEqual(report["check_graduation_rate"], 0.0)

    def test_a_rule_that_is_gone_or_a_test_without_a_probe_does_not_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            for signature, status, check in (
                ("gate:one", LessonStatus.ENFORCED_RULE, "NO-SUCH-RULE"),
                ("gate:two", LessonStatus.ENFORCED_TEST, "tests/test_two.py"),
            ):
                lesson = ledger.record_lesson(signature=signature, file_globs=[], lesson_text=signature)
                ledger.update_lesson_status(lesson.id, status, check)
            report = heal_report(repo)
            self.assertEqual(report["enforced_checks"], 0)


if __name__ == "__main__":
    unittest.main()
