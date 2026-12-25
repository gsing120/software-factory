"""Tests for correction-to-check graduation, steering feedback, ecosystem gates, and E2E proof bundles."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from software_factory.bans import check_bans, load_ban_rules
from software_factory.cli import main as cli_main
from software_factory.config import FactoryConfig, GateConfig
from software_factory.context import pack_cold_review_prompt, stable_prefix
from software_factory.engine import FactoryEngine
from software_factory.gates import check_diff_weakening, run_all_gates, verify_receipt_file
from software_factory.learning import (
    graduate_lesson,
    heal_report,
    may_auto_promote_check,
    promote_lessons,
    record_human_correction,
    resolve_steering_item,
)
from software_factory.ledger import FactoryLedger
from software_factory.models import FactoryState, GateResult, ProofArtifact, WorkOrder
from software_factory.runners import MockRunner


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "AGENTS.md").write_text("# AGENTS\nKeep changes clean.\n", encoding="utf-8")
    (path / "app.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(path), check=True, capture_output=True)


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli_main(argv)
    return code, buf.getvalue()


class CorrectionToCheckTests(unittest.TestCase):
    def test_recurring_pattern_lesson_auto_enforces_rule_and_retires_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            for _ in range(2):
                ledger.record_lesson(
                    signature="review:no-eval-call",
                    file_globs=["**/*.py"],
                    lesson_text="Never use eval() on untrusted input",
                    sample_bad_snippet="val = eval(raw)\n",
                    banned_pattern=r"\beval\s*\(",
                    fix_guidance="Use ast.literal_eval or an explicit parser.",
                )

            promo = promote_lessons(repo, min_hits=2)
            self.assertEqual(len(promo["auto_enforced_rules"]), 1)
            rule_id = promo["auto_enforced_rules"][0]["rule_id"]
            rules_path = repo / ".factory" / "rules.toml"
            self.assertTrue(rules_path.is_file())

            # Rule is loaded and actively blocks offending added lines
            rules = load_ban_rules(repo, packs=())
            self.assertTrue(any(r.id == rule_id for r in rules))
            (repo / "calc.py").write_text("def run(s):\n    return eval(s)\n", encoding="utf-8")
            diff = (
                "diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n"
                "@@ -1,0 +1,2 @@\n+def run(s):\n+    return eval(s)\n"
            )
            gate_res, ban_rep = check_bans(repo, diff_text=diff, rules=rules)
            self.assertFalse(gate_res.passed)
            self.assertEqual(ban_rep.violations[0].rule_id, rule_id)
            self.assertIn(ledger.load_lessons()[0].id, ban_rep.triggered_lesson_ids)

            # Enforced rule is documented in LESSONS.md footer, NOT injected into stable_prefix()
            lessons_md = (repo / ".factory" / "LESSONS.md").read_text(encoding="utf-8")
            self.assertIn("## Enforced Deterministically", lessons_md)
            self.assertIn(rule_id, lessons_md)
            prefix = stable_prefix(repo, max_tokens=4000)
            self.assertNotIn(rule_id, prefix)

            rep = heal_report(repo)
            self.assertEqual(rep["enforced_checks"], 1)
            self.assertGreater(rep["check_graduation_rate"], 0.0)

    def test_recurring_archetype_and_behavioral_test_stub_graduation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            # Archetype lesson (time.sleep in tests) auto-enforces AST rule
            for _ in range(2):
                ledger.record_lesson(
                    signature="gate:flaky-sleep",
                    file_globs=["tests/**/*.py"],
                    lesson_text="Avoid time.sleep in tests; causes flakiness",
                )
            # Behavioral lesson generates a proposed unittest stub
            for _ in range(2):
                behavioral = ledger.record_lesson(
                    signature="gate:rounding-mismatch",
                    file_globs=["src/money.py"],
                    lesson_text="Half-even rounding failed for negative cents",
                )
            promo = promote_lessons(repo, min_hits=2)
            self.assertEqual(len(promo["auto_enforced_rules"]), 1)
            self.assertEqual(len(promo["proposed_test_stubs"]), 1)
            stub = Path(promo["proposed_test_stubs"][0]["stub_path"])
            self.assertTrue(stub.is_file())

            # A behavioural stub is a proposal: it stays out of tests/
            grad = graduate_lesson(repo, behavioral.id, mode="test")
            self.assertFalse(grad["graduated"])
            test_file = Path(grad["test_file"])
            self.assertTrue(test_file.is_file())
            self.assertEqual(test_file.parent, repo.resolve() / ".factory" / "proposed-checks")
            # Generated test stub itself executes cleanly
            proc = subprocess.run(
                ["python3", str(test_file)],
                cwd=str(repo),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_steering_queue_decisions_feed_back_into_checks(self) -> None:
        self.assertFalse(may_auto_promote_check(True, True, False, True))
        self.assertFalse(may_auto_promote_check(False, True, False, False))
        self.assertTrue(may_auto_promote_check(True, True, False, False))

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ledger = FactoryLedger(repo / ".factory")
            # Contract judgment call stays in steering queue, never auto-promoted
            contract_lesson = ledger.record_lesson(
                signature="contract:weakening-skip",
                file_globs=["tests/**/*.py"],
                lesson_text="Contract weakening via debugger breakpoint or skip",
                sample_bad_snippet="breakpoint()\n",
                banned_pattern=r"\bbreakpoint\s*\(",
                fix_guidance="Remove debugger calls instead of bypassing checks.",
            )
            ledger.record_lesson(
                signature="contract:weakening-skip",
                file_globs=["tests/**/*.py"],
                lesson_text="Contract weakening via debugger breakpoint or skip",
                sample_bad_snippet="breakpoint()\n",
                banned_pattern=r"\bbreakpoint\s*\(",
                fix_guidance="Remove debugger calls instead of bypassing checks.",
            )
            promo = promote_lessons(repo, min_hits=2)
            self.assertEqual(len(promo["auto_enforced_rules"]), 0)
            self.assertEqual(len(promo["steering_queue"]), 1)

            # Human steering decision graduates it into .factory/rules.toml and clears queue
            resolved = resolve_steering_item(repo, contract_lesson.id, decision="enforce_rule")
            self.assertTrue(resolved["resolved"])
            self.assertTrue(resolved["graduated"])
            queue_after = json.loads((repo / ".factory" / "steering-queue.json").read_text(encoding="utf-8"))
            self.assertEqual(queue_after, [])
            decisions_log = (repo / ".factory" / "steering-decisions.jsonl").read_text(encoding="utf-8")
            self.assertIn(contract_lesson.id, decisions_log)

    def test_record_human_correction_immediately_enforces_in_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            res = record_human_correction(
                repo,
                title="no-print-debug",
                pattern=r"\bprint\s*\(\s*['\"]DEBUG",
                message="Remove DEBUG print statements; use structured ledger events.",
                file_globs=["**/*.py"],
                sample_bad='print("DEBUG", state)\n',
                sample_good="ledger.append_event('state')\n",
            )
            self.assertTrue(res["graduated"])
            (repo / "mod.py").write_text('def f():\n    print("DEBUG", 1)\n', encoding="utf-8")
            diff = (
                "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n"
                '@@ -1,0 +1,2 @@\n+def f():\n+    print("DEBUG", 1)\n'
            )
            ok, gates = run_all_gates(
                repo,
                GateConfig(test_cmd="", ban_guard=True, ban_packs=(), diff_weakening_guard=False),
                WorkOrder(id="WO-1", title="Test"),
                diff_text=diff,
            )
            self.assertFalse(ok)
            self.assertEqual(gates[-1].name, "ban_guard")
            self.assertIn(res["check_id"], gates[-1].output_tail)


class EcosystemGateAndProofE2ETests(unittest.TestCase):
    def test_gates_block_seed6_diff_weakening_both_delegated_and_fallback(self) -> None:
        seed_path = Path(__file__).resolve().parent / "fixtures" / "cheats" / "seed-6.diff"
        diff_text = seed_path.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_ext = check_diff_weakening(root, diff_text, force_fallback=False)
            res_fb = check_diff_weakening(root, diff_text, force_fallback=True)
            for res in (res_ext, res_fb):
                self.assertFalse(res.passed)
                self.assertIn("assert-removed", res.output_tail)
                self.assertIn("skip-added", res.output_tail)
                self.assertIn("deleted-test-file", res.output_tail)
                self.assertIn("threshold-lowered", res.output_tail)

            ok, gates = run_all_gates(
                root,
                GateConfig(test_cmd="", ban_guard=False, diff_weakening_guard=True),
                WorkOrder(id="WO-CHEAT", title="Cheat attempt"),
                diff_text=diff_text,
            )
            self.assertFalse(ok)
            self.assertEqual(gates[-1].name, "diff_weakening_guard")

    def test_cold_review_prompt_is_proof_first_and_isolated(self) -> None:
        order = WorkOrder(id="WO-P1", title="Add billing", scope_files=["billing.py"])
        gates = [GateResult(name="test", command="unittest", exit_code=0, passed=True, output_sha256="b" * 64)]
        proofs = [
            ProofArtifact(
                kind="test_summary",
                label="Test suite summary",
                path="artifacts/test-summary.json",
                mime_type="application/json",
                sha256="c" * 64,
                size_bytes=120,
                summary="1/1 gates passed; 8 tests ran",
            )
        ]
        prompt, _ = pack_cold_review_prompt(
            order=order,
            diff_text="+def bill(): return 42",
            gate_results=gates,
            standards_text="No silent excepts.",
            max_tokens=4000,
            proofs=proofs,
        )
        manifest_pos = prompt.index("## Verified Proof Manifest")
        diff_pos = prompt.index("## Targeted Unified Diff")
        self.assertLess(manifest_pos, diff_pos)
        self.assertIn("1/1 gates passed; 8 tests ran", prompt)
        self.assertIn("rule_candidate", prompt)

    def test_engine_e2e_harvests_proofs_v2_receipt_and_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["attempt"] == 1:
                    # Attempt 1 triggers ban_guard with silent except/pass
                    (wt / "app.py").write_text(
                        "def compute(x):\n    try:\n        return x * 2\n    except Exception:\n        pass\n",
                        encoding="utf-8",
                    )
                    return True, "CODER_TRACE_NEVER_IN_REVIEW"
                (wt / "app.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
                return True, "CODER_TRACE_NEVER_IN_REVIEW"

            state = FactoryState(
                run_id="e2e-proof",
                repo_root=str(repo),
                base_branch="main",
                mode="dark",
                orders=[
                    WorkOrder(
                        id="WO-PR1",
                        title="Double value",
                        scope_files=["app.py"],
                        acceptance_cmd='python3 -c "from app import compute; assert compute(21) == 42"',
                        proof_cmds=['python3 -c "from app import compute; print(compute(21))" > "$SF_PROOF_DIR/output.txt"'],
                    )
                ],
            )
            runner = MockRunner(coder_handler=coder)
            final = FactoryEngine(repo, cfg, runner).run(state=state)
            self.assertEqual(final.status, "completed")
            wo = final.orders[0]
            # Attempt 1 failed ban_guard, Attempt 2 succeeded
            self.assertEqual(wo.attempts[0].outcome, "gate_failed")
            self.assertIn("ban_guard", wo.attempts[0].reason)
            self.assertEqual(wo.attempts[1].outcome, "passed")

            # Cold review received Verified Proof Manifest BEFORE diff and zero coder traces
            rev_calls = [c for c in runner.calls if c["role"] == "reviewer"]
            self.assertEqual(len(rev_calls), 1)
            rev_prompt = rev_calls[0]["prompt"]
            self.assertNotIn("CODER_TRACE_NEVER_IN_REVIEW", rev_prompt)
            self.assertLess(
                rev_prompt.index("## Verified Proof Manifest"),
                rev_prompt.index("## Targeted Unified Diff"),
            )
            self.assertIn("output.txt", rev_prompt)

            # Receipt v2.0 + PROOF.md + --verify-proofs
            receipt_path = Path(wo.receipt_path)
            receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt_data["schema_version"], "2.0")
            self.assertGreaterEqual(len(receipt_data["proofs"]), 3)
            self.assertTrue((repo / ".factory" / "proofs" / "WO-PR1" / "PROOF.md").is_file())

            ok, errs = verify_receipt_file(receipt_path, verify_proofs=True)
            self.assertTrue(ok, errs)

            # CLI: sf proof show, sf verify-receipt --verify-proofs, sf rules test
            rc_show, out_show = _run_cli(["proof", "show", "WO-PR1", "--repo", str(repo)])
            self.assertEqual(rc_show, 0)
            self.assertIn("# Proof Card: WO-PR1", out_show)

            rc_ver, out_ver = _run_cli(["verify-receipt", str(receipt_path), "--verify-proofs", "--json"])
            self.assertEqual(rc_ver, 0, out_ver)
            self.assertTrue(json.loads(out_ver)["valid"])

            rc_rules, out_rules = _run_cli(["rules", "test", "--repo", str(repo), "--json"])
            self.assertEqual(rc_rules, 0, out_rules)
            self.assertTrue(json.loads(out_rules)["passed"])

            # Tamper with proof artifact and verify offline proof verification catches it
            transcript = repo / ".factory" / "proofs" / "WO-PR1" / "artifacts" / "output.txt"
            transcript.write_text("FORGED\n", encoding="utf-8")
            bad_ok, bad_errs = verify_receipt_file(receipt_path, verify_proofs=True)
            self.assertFalse(bad_ok)
            self.assertTrue(any("sha256" in e.lower() or "size" in e.lower() for e in bad_errs))


if __name__ == "__main__":
    unittest.main()
