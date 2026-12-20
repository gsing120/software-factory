"""Tests for Lane 3: Rattle Anything (behavior recording, contract extraction, differential migration)."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from software_factory.anything import (
    BUNDLED_LEGACY_INVOICE_SOURCE,
    BUNDLED_LEGACY_MODULE_SOURCE,
    MigrationSession,
    demo_anything,
    extract_anything_contract,
    load_recording,
    migration_is_complete,
    piece_differential_is_win,
    record_module,
    recording_is_valid,
    scaffold_anything,
    verify_piece_differential,
    verify_recording_receipt,
)
from software_factory.gates import check_rattle_contracts


class TestAnythingVerdictCore(unittest.TestCase):
    def test_verdict_core_invariants(self) -> None:
        self.assertTrue(recording_is_valid(4, 24, 0, True))
        self.assertFalse(recording_is_valid(0, 24, 0, True))
        self.assertFalse(recording_is_valid(4, 0, 0, True))
        self.assertFalse(recording_is_valid(4, 24, 1, True))
        self.assertFalse(recording_is_valid(4, 24, 0, False))

        self.assertTrue(piece_differential_is_win(10, 10, 0, True))
        self.assertFalse(piece_differential_is_win(0, 0, 0, True))
        self.assertFalse(piece_differential_is_win(10, 9, 1, True))
        self.assertFalse(piece_differential_is_win(10, 10, 1, True))
        self.assertFalse(piece_differential_is_win(10, 10, 0, False))

        self.assertTrue(migration_is_complete(4, 4, 40, True))
        self.assertFalse(migration_is_complete(0, 0, 0, True))
        self.assertFalse(migration_is_complete(4, 3, 30, True))
        self.assertFalse(migration_is_complete(4, 4, 0, True))
        self.assertFalse(migration_is_complete(4, 4, 40, False))


class TestBehaviorRecording(unittest.TestCase):
    def test_record_missing_syntax_empty_and_zero_trace_default_deny(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-anything-neg-") as tmp:
            root = Path(tmp)

            # 1. Missing module
            res_missing = record_module(root / "does_not_exist.py")
            self.assertEqual(res_missing["verdict"], "rejected")
            self.assertTrue(res_missing["reasons"])
            ok, errs = verify_recording_receipt(res_missing)
            self.assertTrue(ok, errs)

            # 2. Syntax error
            bad_syntax = root / "broken.py"
            bad_syntax.write_text("def oops(:\n    return 1\n", encoding="utf-8")
            res_syntax = record_module(bad_syntax)
            self.assertEqual(res_syntax["verdict"], "rejected")
            self.assertEqual(res_syntax["syntax_errors"], 1)

            # 3. Zero functions
            no_fns = root / "constants.py"
            no_fns.write_text("ANSWER = 42\n", encoding="utf-8")
            res_nofns = record_module(no_fns)
            self.assertEqual(res_nofns["verdict"], "rejected")
            self.assertIn("zero top-level functions", res_nofns["reasons"][0])

            # 4. Zero traces (no workload supplied)
            valid_mod = root / "simple.py"
            valid_mod.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            res_zero = record_module(valid_mod)
            self.assertEqual(res_zero["verdict"], "rejected")
            self.assertIn("zero behavior traces recorded", res_zero["reasons"])

    def test_record_preserves_pre_call_mutated_inputs_and_exceptions(self) -> None:
        source = (
            "def mutate_and_sum(items: list[int]) -> int:\n"
            "    if not items:\n"
            "        raise ValueError('empty list')\n"
            "    total = sum(items)\n"
            "    items.append(999)\n"
            "    return total\n"
        )
        with tempfile.TemporaryDirectory(prefix="sf-anything-mut-") as tmp:
            root = Path(tmp)
            mod_path = root / "mutator.py"
            out_path = root / "recording.json"
            mod_path.write_text(source, encoding="utf-8")

            rec = record_module(
                mod_path,
                workload_calls=[
                    {"function": "mutate_and_sum", "args": [[1, 2, 3]]},
                    {"function": "mutate_and_sum", "args": [[]]},
                ],
                out_path=out_path,
                receipt_key="test-hmac-secret",
            )
            self.assertEqual(rec["verdict"], "win")
            self.assertEqual(rec["traces_count"], 2)
            # First trace must have captured pre-call input [1, 2, 3], NOT [1, 2, 3, 999]
            t0 = rec["traces"][0]
            self.assertEqual(t0["args"], [[1, 2, 3]])
            self.assertTrue(t0["returned"])
            self.assertEqual(t0["return_value"], 6)
            # Second trace must have captured ValueError
            t1 = rec["traces"][1]
            self.assertFalse(t1["returned"])
            self.assertEqual(t1["exception_type"], "ValueError")
            self.assertIn("empty list", t1["exception_message"])

            # Load & verify HMAC receipt
            loaded = load_recording(out_path, verify=True, receipt_key="test-hmac-secret")
            self.assertEqual(loaded["traces_count"], 2)

            # Wrong HMAC key must fail verification
            ok_wrong, errs_wrong = verify_recording_receipt(loaded, receipt_key="wrong-key")
            self.assertFalse(ok_wrong)
            self.assertTrue(any("signature_hmac_sha256" in e for e in errs_wrong))

            # Tampered trace must fail load_recording
            tampered_path = root / "tampered.json"
            tampered = copy.deepcopy(loaded)
            tampered["traces"][0]["return_value"] = 7
            tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_recording(tampered_path, verify=True, receipt_key="test-hmac-secret")

    def test_record_workload_fn_and_workload_script_inline_and_file(self) -> None:
        source = (
            "def leaf(x: int) -> int:\n"
            "    return x * 2\n\n"
            "def caller(x: int) -> int:\n"
            "    return leaf(x) + 1\n"
        )
        with tempfile.TemporaryDirectory(prefix="sf-anything-wl-") as tmp:
            root = Path(tmp)
            mod_path = root / "chain.py"
            mod_path.write_text(source, encoding="utf-8")

            # workload_fn
            rec_fn = record_module(
                mod_path,
                workload_fn=lambda mod: [mod.caller(3), mod.caller(5)],
            )
            self.assertEqual(rec_fn["verdict"], "win")
            self.assertEqual(rec_fn["topological_order"], ["leaf", "caller"])
            self.assertEqual(rec_fn["functions"]["caller"]["depends_on"], ["leaf"])
            self.assertEqual(rec_fn["traces_count"], 4)

            # Inline workload_script
            rec_inline = record_module(
                mod_path,
                workload_script="assert caller(4) == 9\n",
            )
            self.assertEqual(rec_inline["verdict"], "win")
            self.assertEqual(rec_inline["traces_count"], 2)

            # File-based workload_script
            script_path = root / "run_wl.py"
            script_path.write_text("assert mod.caller(10) == 21\n", encoding="utf-8")
            rec_file = record_module(mod_path, workload_script=str(script_path))
            self.assertEqual(rec_file["verdict"], "win")
            self.assertEqual(rec_file["traces_count"], 2)


class TestContractExtractionAndDifferentialVerification(unittest.TestCase):
    def _record_bundled_legacy(self, root: Path) -> dict:
        legacy_path = root / "legacy_invoice.py"
        legacy_path.write_text(BUNDLED_LEGACY_INVOICE_SOURCE, encoding="utf-8")
        return record_module(
            legacy_path,
            workload_calls=[
                {"function": "parse_line_item", "args": ["abc:2:500"]},
                {"function": "parse_line_item", "args": ["bad"]},
                {"function": "compute_discount_cents", "args": [10000, "enterprise"]},
                {"function": "compute_discount_cents", "args": [-5, "gold"]},
                {"function": "compute_tax_cents", "args": [2000, "US-CA"]},
                {"function": "compute_tax_cents", "args": [2000, "NOPE"]},
                {
                    "function": "summarize_invoice",
                    "args": [["abc:2:500", "abc:1:500"]],
                    "kwargs": {"tier": "silver", "region": "US-NY"},
                },
            ],
        )

    def test_extract_contract_validates_against_rattle_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-anything-contract-") as tmp:
            root = Path(tmp)
            rec = self._record_bundled_legacy(root)
            self.assertEqual(rec["verdict"], "win")
            self.assertEqual(
                rec["topological_order"],
                [
                    "parse_line_item",
                    "compute_discount_cents",
                    "compute_tax_cents",
                    "summarize_invoice",
                ],
            )
            contract = extract_anything_contract(rec, target_name="invoice-core")
            self.assertEqual(contract["verdict"], "win")
            self.assertTrue(contract["contract_guard_passed"])
            self.assertIn("@assumed(review-by: 2027-01-20)", contract["contract_markdown"])
            self.assertIn("ValueError", contract["contract_markdown"])
            self.assertIn("#[total]", contract["rt_skeleton"])
            self.assertIn("ensures exact_differential_match", contract["rt_skeleton"])
            ok, errs = verify_recording_receipt(contract)
            self.assertTrue(ok, errs)

    def test_extract_contract_rejects_failed_or_tampered_recording(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-anything-bad-contract-") as tmp:
            root = Path(tmp)
            rejected = record_module(root / "missing.py")
            with self.assertRaises(ValueError):
                extract_anything_contract(rejected)

            rec = self._record_bundled_legacy(root)
            tampered = copy.deepcopy(rec)
            tampered["traces"][0]["return_value"]["qty"] = 999
            with self.assertRaises(ValueError):
                extract_anything_contract(tampered)

    def test_differential_verification_exactness_exceptions_float_tol_and_sources(self) -> None:
        source = (
            "def divide_scaled(a: float, b: float) -> float:\n"
            "    if b == 0:\n"
            "        raise ZeroDivisionError('division by zero')\n"
            "    return a / b\n\n"
            "def flag_value(x: int) -> bool:\n"
            "    return x > 0\n"
        )
        with tempfile.TemporaryDirectory(prefix="sf-anything-diff-") as tmp:
            root = Path(tmp)
            mod_path = root / "math_mod.py"
            mod_path.write_text(source, encoding="utf-8")
            rec = record_module(
                mod_path,
                workload_calls=[
                    {"function": "divide_scaled", "args": [1.0, 3.0]},
                    {"function": "divide_scaled", "args": [5.0, 0.0]},
                    {"function": "flag_value", "args": [1]},
                    {"function": "flag_value", "args": [0]},
                ],
            )
            self.assertEqual(rec["verdict"], "win")

            # Candidate within float_tol + matching ZeroDivisionError -> win
            res_ok = verify_piece_differential(
                rec,
                "divide_scaled",
                candidate_code=(
                    "def divide_scaled(a, b):\n"
                    "    if b == 0:\n"
                    "        raise ZeroDivisionError('zero')\n"
                    "    return (a / b) + 1e-12\n"
                ),
            )
            self.assertTrue(res_ok["counted"])
            self.assertEqual(res_ok["verdict"], "win")
            self.assertEqual(res_ok["traces_matched"], 2)

            # Candidate raises WRONG exception class (ValueError instead of ZeroDivisionError) -> rejected
            res_wrong_exc = verify_piece_differential(
                rec,
                "divide_scaled",
                candidate_code=(
                    "def divide_scaled(a, b):\n"
                    "    if b == 0:\n"
                    "        raise ValueError('wrong type')\n"
                    "    return a / b\n"
                ),
            )
            self.assertFalse(res_wrong_exc["counted"])
            self.assertEqual(res_wrong_exc["verdict"], "rejected")
            self.assertEqual(res_wrong_exc["mismatches_count"], 1)
            self.assertEqual(
                res_wrong_exc["mismatches"][0]["expected"]["exception_type"],
                "ZeroDivisionError",
            )
            self.assertEqual(
                res_wrong_exc["mismatches"][0]["actual"]["exception_type"],
                "ValueError",
            )

            # Candidate returns int 1/0 instead of bool True/False -> rejected (strict bool vs int!)
            res_bool_int = verify_piece_differential(
                rec,
                "flag_value",
                lambda x: 1 if x > 0 else 0,
            )
            self.assertFalse(res_bool_int["counted"])
            self.assertEqual(res_bool_int["verdict"], "rejected")
            self.assertEqual(res_bool_int["mismatches_count"], 2)

            # Candidate loaded from candidate_file -> win
            cand_file = root / "candidate_flag.py"
            cand_file.write_text("def flag_value(x: int) -> bool:\n    return bool(x > 0)\n", encoding="utf-8")
            res_file = verify_piece_differential(rec, "flag_value", candidate_file=cand_file)
            self.assertTrue(res_file["counted"])
            self.assertEqual(res_file["verdict"], "win")

            # Unknown piece (zero traces) -> rejected
            res_missing = verify_piece_differential(rec, "nonexistent_fn", lambda: None)
            self.assertFalse(res_missing["counted"])
            self.assertEqual(res_missing["verdict"], "rejected")


class TestMigrationSessionAndDemo(unittest.TestCase):
    def test_migration_session_blocks_buggy_and_persists_state(self) -> None:
        source = (
            "def step_a(x: int) -> int:\n"
            "    return x + 10\n\n"
            "def step_b(x: int) -> int:\n"
            "    return step_a(x) * 2\n"
        )
        with tempfile.TemporaryDirectory(prefix="sf-anything-sess-") as tmp:
            root = Path(tmp)
            mod_path = root / "pipeline.py"
            state_path = root / "session.json"
            mod_path.write_text(source, encoding="utf-8")
            rec = record_module(
                mod_path,
                workload_calls=[
                    {"function": "step_b", "args": [1]},
                    {"function": "step_b", "args": [5]},
                ],
            )
            session = MigrationSession(rec, state_path=state_path)
            self.assertEqual(session.progress()["next_piece"], "step_a")
            self.assertEqual(session.progress()["pieces_migrated"], 0)

            # Buggy attempt must NOT increment pieces_migrated
            bad = session.attempt_piece("step_a", lambda x: x + 11)
            self.assertFalse(bad["counted"])
            self.assertEqual(bad["verdict"], "rejected")
            prog1 = session.progress()
            self.assertEqual(prog1["pieces_migrated"], 0)
            self.assertEqual(prog1["pieces"]["step_a"]["rejected_attempts"], 1)

            # Correct step_a counts -> 1/2
            good_a = session.attempt_piece("step_a", lambda x: x + 10)
            self.assertTrue(good_a["counted"])
            self.assertEqual(session.progress()["pieces_migrated"], 1)
            self.assertEqual(session.progress()["next_piece"], "step_b")

            # Reload persisted session from disk
            reloaded = MigrationSession(rec, state_path=state_path)
            self.assertEqual(reloaded.progress()["pieces_migrated"], 1)
            self.assertEqual(reloaded.progress()["next_piece"], "step_b")

            # Migrate step_b -> 2/2 complete
            good_b = reloaded.attempt_piece("step_b", lambda x: (x + 10) * 2)
            self.assertTrue(good_b["counted"])
            final_prog = reloaded.progress()
            self.assertTrue(final_prog["all_migrated"])
            self.assertEqual(final_prog["pieces_migrated"], 2)
            self.assertEqual(final_prog["completion_pct"], 100.0)
            self.assertIsNone(final_prog["next_piece"])
            ok, errs = verify_recording_receipt(final_prog)
            self.assertTrue(ok, errs)

    def test_demo_anything_end_to_end(self) -> None:
        self.assertEqual(BUNDLED_LEGACY_MODULE_SOURCE, BUNDLED_LEGACY_INVOICE_SOURCE)
        report = demo_anything()
        self.assertEqual(report["verdict"], "win")
        self.assertEqual(report["pieces_total"], 4)
        self.assertEqual(report["pieces_migrated"], 4)
        self.assertGreaterEqual(report["traces_recorded"], 24)
        self.assertEqual(report["traces_matched"], report["traces_recorded"])
        self.assertEqual(report["match_rate"], 1.0)
        self.assertTrue(report["buggy_candidate_rejected"])
        self.assertGreater(report["buggy_mismatches_count"], 0)
        self.assertTrue(report["contract_guard_passed"])
        self.assertTrue(report["receipt_verified"])
        self.assertTrue(report["tamper_detected"])
        self.assertEqual(
            report["topological_order"],
            [
                "parse_line_item",
                "compute_discount_cents",
                "compute_tax_cents",
                "summarize_invoice",
            ],
        )

    def test_scaffold_anything_and_repo_rattle_contract_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-anything-scaf-") as tmp:
            root = Path(tmp)
            written = scaffold_anything(root)
            self.assertEqual(len(written), 3)
            # Idempotent second call writes nothing
            self.assertEqual(scaffold_anything(root), [])
            guard = check_rattle_contracts(root)
            self.assertTrue(guard.passed, guard.output_tail)

        # Also validate live repository contracts + rattle-anything/src/lib.rt
        repo_root = Path(__file__).resolve().parent.parent
        repo_guard = check_rattle_contracts(repo_root)
        self.assertTrue(repo_guard.passed, repo_guard.output_tail)


if __name__ == "__main__":
    unittest.main()
