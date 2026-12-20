from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from software_factory.cli import main
from software_factory.gates import check_rattle_contracts
from software_factory.learning import promote_lessons
from software_factory.ledger import FactoryLedger
from software_factory.loops import (
    CHAIN_GENESIS,
    AgentConfig,
    CompletionCriteriaContract,
    Criterion,
    FailurePacket,
    LoopBudget,
    LoopSpec,
    MakerAttempt,
    _sha256_json,
    default_checker,
    demo_loops,
    iteration_is_approved,
    loop_demo_is_win,
    loop_is_done,
    rattle_loops_contract_text,
    rattle_loops_source_text,
    run_loop,
    run_loop_from_spec_file,
    scaffold_loops,
    verify_hash_chain,
    verify_loop_receipt,
)


def _simple_spec(
    *,
    loop_id: str = "LOOP-TEST-01",
    max_iterations: int = 4,
    max_tokens: int = 5000,
    max_seconds: float = 30.0,
) -> LoopSpec:
    return LoopSpec(
        loop_id=loop_id,
        goal="Write a clean adder function with validation and tests",
        maker=AgentConfig(name="helium-maker", role="maker", model_tier="helium"),
        checker=AgentConfig(name="neon-checker", role="checker", model_tier="neon"),
        completion_criteria=CompletionCriteriaContract(
            contract_id="adder-v1",
            summary="Adder must compute accurately, reject strings, stay clean, and have >= 2 assertions.",
            criteria=[
                Criterion(
                    id="C1_add",
                    description="add(2, 3) == 5 and add(-1, 4) == 3",
                    kind="python_exec",
                    artifact="adder.py",
                    target="assert add(2, 3) == 5\nassert add(-1, 4) == 3\n",
                    remediation="Implement add(a, b) returning a + b.",
                ),
                Criterion(
                    id="C2_type_guard",
                    description="add rejects string inputs with TypeError instead of concatenating",
                    kind="python_exec",
                    artifact="adder.py",
                    target=(
                        "raised = False\n"
                        "try:\n"
                        "    add('a', 'b')\n"
                        "except TypeError:\n"
                        "    raised = True\n"
                        "assert raised\n"
                    ),
                    remediation="Validate isinstance(a, (int, float)) and isinstance(b, (int, float)) or raise TypeError.",
                ),
                Criterion(
                    id="C3_hygiene",
                    description="No silent except/pass or unfinished placeholder comments",
                    kind="ban_hygiene",
                    artifact="adder.py",
                    remediation="Remove placeholder comments and silent except blocks.",
                ),
                Criterion(
                    id="C4_assertions",
                    description="Test file contains at least 2 assertions",
                    kind="min_assertions",
                    artifact="test_adder.py",
                    min_count=2,
                    remediation="Write at least 2 real assert statements in test_adder.py.",
                ),
            ],
        ),
        budget=LoopBudget(
            max_iterations=max_iterations,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
        ),
    )


class RattleLoopsTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_verdict_core_mirrors_rattle_ensures(self) -> None:
        self.assertTrue(iteration_is_approved(5, 5, 0, True, True))
        self.assertFalse(iteration_is_approved(0, 0, 0, True, True))
        self.assertFalse(iteration_is_approved(5, 4, 1, True, True))
        self.assertFalse(iteration_is_approved(5, 5, 0, False, True))
        self.assertFalse(iteration_is_approved(5, 5, 0, True, False))

        self.assertTrue(loop_is_done(5, 5, 0, True, 3, 5, False, True, True))
        self.assertFalse(loop_is_done(5, 4, 1, False, 3, 5, False, True, True))
        self.assertFalse(loop_is_done(5, 5, 0, False, 3, 5, False, True, True))
        self.assertFalse(loop_is_done(5, 5, 0, True, 3, 5, True, True, True))
        self.assertFalse(loop_is_done(5, 5, 0, True, 6, 5, False, True, True))
        self.assertFalse(loop_is_done(5, 5, 0, True, 0, 5, False, True, True))
        self.assertFalse(loop_is_done(5, 5, 0, True, 3, 5, False, False, True))
        self.assertFalse(loop_is_done(5, 5, 0, True, 3, 5, False, True, False))

        self.assertTrue(loop_demo_is_win(True, True, True, True, True, True, 3))
        self.assertFalse(loop_demo_is_win(False, True, True, True, True, True, 3))
        self.assertFalse(loop_demo_is_win(True, True, True, True, True, True, 0))

    def test_spec_validation_default_deny(self) -> None:
        bad_spec = LoopSpec(
            loop_id="",
            goal="",
            maker=AgentConfig(name="same-agent", role="maker"),
            checker=AgentConfig(name="same-agent", role="checker"),
            completion_criteria=CompletionCriteriaContract(
                contract_id="c",
                summary="s",
                criteria=[],
                require_all=False,
                forbid_half_done=False,
            ),
            budget=LoopBudget(max_iterations=0, max_tokens=-10, max_seconds=0.0),
        )
        errs = bad_spec.validate()
        self.assertGreaterEqual(len(errs), 7)

        res = run_loop(bad_spec, lambda s, i, fp: MakerAttempt(iteration=i, summary="x", artifacts={}))
        self.assertFalse(res["done"])
        self.assertEqual(res["verdict"], "rejected")
        self.assertEqual(res["status"], "rejected_invalid_spec")
        self.assertTrue(res["receipt_verified"])

    def test_half_done_rejected_with_failure_packet_then_completed(self) -> None:
        spec = _simple_spec()
        seen_packets: list[FailurePacket | None] = []
        checker_saw_notes: list[str] = []

        def _maker(_spec: LoopSpec, iteration: int, fp: FailurePacket | None) -> MakerAttempt:
            seen_packets.append(fp)
            if iteration == 1:
                return MakerAttempt(
                    iteration=1,
                    summary="Half-done attempt claiming done",
                    artifacts={
                        "adder.py": "def add(a, b):\n    # " + "TODO: add validation\n    return a + b\n",
                        "test_adder.py": "assert add(2, 3) == 5\n",
                    },
                    claims_done=True,
                    tokens_used=200,
                    notes="SECRET_PRIVATE_REASONING_TRACE",
                )
            return MakerAttempt(
                iteration=iteration,
                summary="Complete implementation addressing all criteria",
                artifacts={
                    "adder.py": (
                        "def add(a, b):\n"
                        "    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):\n"
                        "        raise TypeError('numbers required')\n"
                        "    return a + b\n"
                    ),
                    "test_adder.py": "assert add(2, 3) == 5\nassert add(-1, 4) == 3\n",
                },
                claims_done=True,
                tokens_used=250,
                notes="SECOND_PRIVATE_TRACE",
            )

        def _spy_checker(s: LoopSpec, attempt: MakerAttempt):
            view = attempt.checker_view()
            checker_saw_notes.append(view.notes)
            return default_checker(s, attempt)

        res = run_loop(spec, _maker, _spy_checker)
        self.assertTrue(res["done"])
        self.assertEqual(res["verdict"], "win")
        self.assertEqual(res["status"], "done")
        self.assertEqual(res["iterations_used"], 2)
        self.assertEqual(res["half_done_rejections"], 1)
        self.assertEqual(res["criteria_passed"], 4)
        self.assertEqual(res["criteria_total"], 4)
        self.assertTrue(res["chain_verified"])
        self.assertTrue(res["receipt_verified"])

        # Checker never received private maker notes
        self.assertEqual(checker_saw_notes, ["", ""])

        # Iteration 1 got None packet; iteration 2 received FailurePacket with C2, C3, C4
        self.assertIsNone(seen_packets[0])
        self.assertIsNotNone(seen_packets[1])
        fp2 = seen_packets[1]
        assert fp2 is not None
        failed_ids = {f["criterion_id"] for f in fp2.failed_criteria}
        self.assertEqual(failed_ids, {"C2_type_guard", "C3_hygiene", "C4_assertions"})
        self.assertEqual(fp2.passed_criteria_ids, ["C1_add"])
        self.assertTrue(fp2.half_done_detected)
        self.assertTrue(fp2.must_not_weaken_criteria)

    def test_budget_exhaustion_never_declares_done(self) -> None:
        # 1. Max iterations exhausted
        spec_iter = _simple_spec(max_iterations=2, max_tokens=10_000)
        res_iter = run_loop(
            spec_iter,
            lambda s, i, fp: MakerAttempt(
                iteration=i,
                summary="always half-done",
                artifacts={"adder.py": "def add(a, b):\n    return a + b\n", "test_adder.py": "assert add(1, 1) == 2\n"},
                claims_done=True,
                tokens_used=100,
            ),
        )
        self.assertFalse(res_iter["done"])
        self.assertEqual(res_iter["verdict"], "rejected")
        self.assertEqual(res_iter["status"], "incomplete_max_iterations")
        self.assertEqual(res_iter["iterations_used"], 2)
        self.assertTrue(res_iter["receipt_verified"])

        # 2. Token budget exhausted even on an otherwise valid attempt
        spec_tok = _simple_spec(max_iterations=3, max_tokens=100)
        res_tok = run_loop(
            spec_tok,
            lambda s, i, fp: MakerAttempt(
                iteration=i,
                summary="over token budget",
                artifacts={
                    "adder.py": (
                        "def add(a, b):\n"
                        "    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):\n"
                        "        raise TypeError('numbers required')\n"
                        "    return a + b\n"
                    ),
                    "test_adder.py": "assert add(2, 3) == 5\nassert add(-1, 4) == 3\n",
                },
                claims_done=True,
                tokens_used=500,
            ),
        )
        self.assertFalse(res_tok["done"])
        self.assertEqual(res_tok["verdict"], "rejected")
        self.assertEqual(res_tok["status"], "incomplete_token_budget")
        self.assertTrue(res_tok["budget_exhausted"])
        self.assertTrue(res_tok["receipt_verified"])

        # 3. Wall-clock time budget exhausted (tiny budget exceeded during maker step)
        spec_time = _simple_spec(max_iterations=3, max_tokens=10_000, max_seconds=0.000001)
        res_time = run_loop(
            spec_time,
            lambda s, i, fp: MakerAttempt(
                iteration=i,
                summary="over time budget",
                artifacts={"adder.py": "def add(a, b):\n    return a + b\n"},
                claims_done=True,
                tokens_used=10,
            ),
        )
        self.assertFalse(res_time["done"])
        self.assertEqual(res_time["verdict"], "rejected")
        self.assertEqual(res_time["status"], "incomplete_time_budget")
        self.assertTrue(res_time["budget_exhausted"])
        self.assertTrue(res_time["receipt_verified"])

    def test_hash_chain_hmac_and_tamper_detection(self) -> None:
        spec = _simple_spec()
        res = run_loop(
            spec,
            lambda s, i, fp: MakerAttempt(
                iteration=i,
                summary="attempt",
                artifacts={
                    "adder.py": (
                        "def add(a, b):\n"
                        "    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):\n"
                        "        raise TypeError('numbers required')\n"
                        "    return a + b\n"
                    ) if i >= 2 else "def add(a, b):\n    return a + b\n",
                    "test_adder.py": "assert add(2, 3) == 5\nassert add(-1, 4) == 3\n",
                },
                claims_done=True,
                tokens_used=120,
            ),
            hmac_key="test-loop-secret",
        )
        receipt = res["receipt"]
        self.assertTrue(res["done"])
        self.assertTrue(receipt["hmac_sha256"])

        ok, errs = verify_loop_receipt(receipt, key="test-loop-secret")
        self.assertTrue(ok, errs)

        # Wrong HMAC key fails
        ok_bad_key, errs_bad_key = verify_loop_receipt(receipt, key="wrong-secret")
        self.assertFalse(ok_bad_key)
        self.assertTrue(any("hmac" in e.lower() for e in errs_bad_key))

        # Chain starts at genesis and links sequentially
        chain = receipt["payload"]["chain"]
        self.assertEqual(len(chain), 2)
        self.assertEqual(chain[0]["prev_hash"], CHAIN_GENESIS)
        self.assertEqual(chain[1]["prev_hash"], chain[0]["entry_hash"])
        self.assertEqual(receipt["payload"]["chain_head"], chain[1]["entry_hash"])
        c_ok, c_errs = verify_hash_chain(chain, receipt["payload"]["chain_head"])
        self.assertTrue(c_ok, c_errs)

        # Tampering prev_hash breaks chain verification
        bad_chain = json.loads(json.dumps(chain))
        bad_chain[1]["prev_hash"] = "f" * 64
        bc_ok, _ = verify_hash_chain(bad_chain, receipt["payload"]["chain_head"])
        self.assertFalse(bc_ok)

        # Forging done=True on an incomplete receipt (even re-hashing payload_sha256!) is rejected
        incomplete = run_loop(
            _simple_spec(max_iterations=1),
            lambda s, i, fp: MakerAttempt(
                iteration=i,
                summary="half-done",
                artifacts={"adder.py": "def add(a, b):\n    return a + b\n"},
                claims_done=True,
                tokens_used=50,
            ),
        )
        forged = json.loads(json.dumps(incomplete["receipt"]))
        forged["payload"]["done"] = True
        forged["payload"]["verdict"] = "win"
        forged["payload"]["status"] = "done"
        forged["payload_sha256"] = _sha256_json(forged["payload"])
        f_ok, f_errs = verify_loop_receipt(forged)
        self.assertFalse(f_ok)
        self.assertTrue(any("contract violation" in e for e in f_errs))

    def test_heal_integration_records_lessons_and_steering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            spec = _simple_spec(loop_id="LOOP-HEAL-1", max_iterations=2)
            res = run_loop(
                spec,
                lambda s, i, fp: MakerAttempt(
                    iteration=i,
                    summary="always missing type guard",
                    artifacts={"adder.py": "def add(a, b):\n    return a + b\n", "test_adder.py": "assert add(1, 2) == 3\n"},
                    claims_done=True,
                    tokens_used=100,
                ),
                repo=repo,
            )
            self.assertFalse(res["done"])
            hl = res["heal_lessons"]
            self.assertIsNotNone(hl)
            assert hl is not None
            self.assertGreaterEqual(hl["lessons_recorded"], 3)
            self.assertTrue(hl["steering_queued"])

            ledger = FactoryLedger(repo / ".factory")
            lessons = ledger.load_lessons()
            self.assertGreaterEqual(len(lessons), 2)
            # Recurring failed criteria across 2 iterations should have hit_count >= 2
            self.assertTrue(any(ls.hit_count >= 2 for ls in lessons))

            queue = json.loads((repo / ".factory" / "steering-queue.json").read_text(encoding="utf-8"))
            self.assertTrue(any(item.get("order_id") == "LOOP-HEAL-1" for item in queue))

            promoted = promote_lessons(repo, min_hits=2)
            self.assertGreaterEqual(promoted["promoted"], 1)

    def test_demo_loops_and_cli_commands(self) -> None:
        demo = demo_loops()
        self.assertEqual(demo["verdict"], "win")
        chk = demo["checks"]
        self.assertTrue(chk["half_done_rejected"])
        self.assertTrue(chk["final_done"])
        self.assertTrue(chk["all_criteria_verified"])
        self.assertTrue(chk["budget_exhaustion_rejected"])
        self.assertTrue(chk["chain_verified"])
        self.assertTrue(chk["receipt_verified"])
        self.assertTrue(chk["tamper_detected"])
        self.assertTrue(chk["forged_done_rejected"])
        self.assertTrue(chk["steering_queued_on_exhaustion"])
        self.assertTrue(chk["contract_guard_passed"])
        self.assertGreater(chk["heal_lessons_recorded"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            receipt_file = Path(tmp) / "loop_receipt.json"
            # Both `sf loops run demo` and `sf loops demo` work
            code1, out1 = self._run_cli(["loops", "run", "demo", "--out", str(receipt_file)])
            self.assertEqual(code1, 0, out1)
            self.assertIn("HALF-DONE REJECTED", out1)
            self.assertIn("APPROVED", out1)
            self.assertTrue(receipt_file.is_file())

            code_v, out_v = self._run_cli(["loops", "verify", str(receipt_file), "--json"])
            self.assertEqual(code_v, 0, out_v)
            vdata = json.loads(out_v)
            self.assertTrue(vdata["valid"])
            self.assertTrue(vdata["done"])
            self.assertEqual(vdata["chain_length"], 3)

            code2, out2 = self._run_cli(["loops", "demo", "--json"])
            self.assertEqual(code2, 0, out2)
            self.assertEqual(json.loads(out2)["verdict"], "win")

            # Declarative JSON spec via `sf loops run <spec.json>`
            spec_file = Path(tmp) / "spec.json"
            spec_file.write_text(
                json.dumps({
                    "loop_id": "LOOP-SPEC-JSON",
                    "goal": "Emit greeting with sign-off",
                    "maker": {"name": "helium-maker", "role": "maker"},
                    "checker": {"name": "neon-checker", "role": "checker", "model_tier": "neon"},
                    "completion_criteria": {
                        "contract_id": "greet-v1",
                        "summary": "Must contain greeting and sign-off",
                        "criteria": [
                            {"id": "C1", "description": "has Hello", "kind": "contains", "target": "Hello"},
                            {"id": "C2", "description": "has Verified", "kind": "contains", "target": "Verified"},
                        ],
                    },
                    "budget": {"max_iterations": 3, "max_tokens": 2000, "max_seconds": 10.0},
                    "attempts": [
                        {"summary": "half done", "artifacts": {"msg.txt": "Hello"}, "claims_done": True},
                        {"summary": "complete", "artifacts": {"msg.txt": "Hello — Verified"}, "claims_done": True},
                    ],
                }),
                encoding="utf-8",
            )
            code3, out3 = self._run_cli(["loops", "run", str(spec_file), "--json"])
            self.assertEqual(code3, 0, out3)
            run_data = json.loads(out3)
            self.assertTrue(run_data["done"])
            self.assertEqual(run_data["iterations_used"], 2)
            self.assertEqual(run_data["half_done_rejections"], 1)

            # `sf loops plan` scaffolds valid Rattle contract + .rt
            plan_repo = Path(tmp) / "scaffolded"
            code4, _ = self._run_cli(["loops", "plan", "--repo", str(plan_repo)])
            self.assertEqual(code4, 0)
            gate = check_rattle_contracts(plan_repo)
            self.assertTrue(gate.passed, gate.output_tail)

    def test_repo_contract_and_rt_in_sync_and_valid(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        contract_path = repo_root / "contracts" / "rattle-loops.md"
        rt_path = repo_root / "rattle-loops" / "src" / "lib.rt"
        self.assertTrue(contract_path.is_file())
        self.assertTrue(rt_path.is_file())
        self.assertEqual(contract_path.read_text(encoding="utf-8"), rattle_loops_contract_text())
        self.assertEqual(rt_path.read_text(encoding="utf-8"), rattle_loops_source_text())
        gate = check_rattle_contracts(repo_root)
        self.assertTrue(gate.passed, gate.output_tail)


if __name__ == "__main__":
    unittest.main()
