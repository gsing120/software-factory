"""Fast deterministic CLI coverage tests for untested commands & error exits."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.cli import main as cli_main
from software_factory.fastlane import verify_fastlane_receipt
from software_factory.gates import build_receipt
from software_factory.models import GateResult, TokenUsage, WorkOrder
from software_factory.proof import harvest_proof_bundle, write_proof_card


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(argv)
    return rc, out.getvalue(), err.getvalue()


class CliHardeningTests(unittest.TestCase):
    def test_models_presets_and_status_empty_error(self) -> None:
        rc, out, _ = _run_cli(["models", "--preset", "hybrid-claude", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["preset"], "hybrid-claude")
        self.assertEqual(data["models"]["hard"]["model_id"], "claude-opus-5-5-high")

        with tempfile.TemporaryDirectory() as td:
            rc_st, _, err_st = _run_cli(["status", "--repo", td])
            self.assertEqual(rc_st, 1)
            self.assertIn("No factory state", err_st)

            rc_pl, _, err_pl = _run_cli(["plan", str(Path(td) / "missing.md"), "--repo", td])
            self.assertEqual(rc_pl, 1)
            self.assertIn("spec file not found", err_pl)

    def test_rules_cli_init_test_check_and_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "mod.py").write_text("# workaround: temp\nx = 1\n", encoding="utf-8")

            rc_init, out_init, _ = _run_cli(["rules", "init", "--repo", str(repo), "--json"])
            self.assertEqual(rc_init, 0)
            self.assertTrue(Path(json.loads(out_init)["rules_file"]).is_file())

            rc_test, out_test, _ = _run_cli(["rules", "test", "--repo", str(repo), "--json"])
            self.assertEqual(rc_test, 0, out_test)
            self.assertTrue(json.loads(out_test)["passed"])

            diff_file = repo / "bad.diff"
            diff_file.write_text(
                "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n"
                "@@ -1,2 +1,5 @@\n+# TODO: finish\n+try:\n+    f()\n+except Exception:\n+    pass\n",
                encoding="utf-8",
            )
            rc_chk, out_chk, _ = _run_cli(["rules", "check", "--repo", str(repo), "--diff-file", str(diff_file), "--json"])
            self.assertEqual(rc_chk, 1)
            self.assertFalse(json.loads(out_chk)["passed"])

            # Remove explanatory comment and verify ratchet drops
            (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
            rc_rat, out_rat, _ = _run_cli(["rules", "ratchet", "--repo", str(repo), "--json"])
            self.assertEqual(rc_rat, 0)
            rat = json.loads(out_rat)["ratcheted"]
            self.assertEqual(rat["AGENT-EXPLANATORY-COMMENT"], [1, 0])

    def test_proof_show_and_verify_receipt_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            rc_miss, _, err_miss = _run_cli(["proof", "show", "WO-NOPE", "--repo", str(repo)])
            self.assertEqual(rc_miss, 1)
            self.assertIn("not found", err_miss)

            wt = repo / "wt"
            wt.mkdir()
            order = WorkOrder(id="WO-42", title="Show proof")
            gates = [GateResult(name="test", command="unittest", exit_code=0, passed=True, output_tail="Ran 1 test in 0.01s\nOK", output_sha256="a" * 64)]
            proofs, pdir, _ = harvest_proof_bundle(repo, wt, order, gates, "")
            rec = build_receipt(
                run_id="r",
                order=order,
                mode="light",
                gates=gates,
                review=None,
                usage=TokenUsage(),
                sealed_files_verified=[],
                proofs=proofs,
                proof_dir=f".factory/proofs/{order.id}",
            )
            write_proof_card(pdir, rec)
            rpath = repo / ".factory" / "receipts" / "WO-42.json"
            rpath.parent.mkdir(parents=True, exist_ok=True)
            rpath.write_text(json.dumps(rec.to_dict()), encoding="utf-8")

            rc_md, out_md, _ = _run_cli(["proof", "show", "WO-42", "--repo", str(repo)])
            self.assertEqual(rc_md, 0)
            self.assertIn("WO-42", out_md)

            rc_js, out_js, _ = _run_cli(["proof", "show", "WO-42", "--repo", str(repo), "--json"])
            self.assertEqual(rc_js, 0)
            self.assertEqual(json.loads(out_js)["work_order_id"], "WO-42")

            rc_vr, out_vr, _ = _run_cli(["verify-receipt", str(rpath), "--verify-proofs", "--json"])
            self.assertEqual(rc_vr, 0, out_vr)
            self.assertTrue(json.loads(out_vr)["valid"])

            rc_vr_miss, out_vr_miss, _ = _run_cli(["verify-receipt", str(repo / "missing.json"), "--json"])
            self.assertEqual(rc_vr_miss, 1)
            self.assertFalse(json.loads(out_vr_miss)["valid"])

    def test_run_orders_trace_build_errors_and_heal_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo), check=True, capture_output=True)
            (repo / ".gitignore").write_text(".factory/\n", encoding="utf-8")
            (repo / "x.py").write_text("X = 1\n", encoding="utf-8")
            (repo / "factory.toml").write_text('[factory]\nmode = "light"\nrunner = "mock"\n\n[gates]\ntest_cmd = ""\n', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

            # Trace on empty factory returns exit 1
            rc_tr_empty, out_tr_empty, _ = _run_cli(["trace", "report", "--repo", str(repo), "--json"])
            self.assertEqual(rc_tr_empty, 1)
            self.assertEqual(json.loads(out_tr_empty)["verdict"], "empty")

            # Run from --orders JSON
            orders_file = repo / "orders.json"
            orders_file.write_text(
                json.dumps({"orders": [{"id": "WO-1", "title": "Check", "scope_files": ["x.py"]}]}),
                encoding="utf-8",
            )
            rc_run, out_run, _ = _run_cli([
                "run", "--repo", str(repo), "--runner", "mock", "--mode", "light", "--orders", str(orders_file),
            ])
            self.assertEqual(rc_run, 0, out_run)
            self.assertIn("completed", out_run)

            # Now trace succeeds with events & state
            rc_tr, out_tr, _ = _run_cli(["trace", "report", "--repo", str(repo), "--json"])
            self.assertEqual(rc_tr, 0)
            self.assertEqual(json.loads(out_tr)["verdict"], "win")

            # Build refuses non-empty directory without --force and rejects unknown target
            nonempty = repo / "out_nonempty"
            nonempty.mkdir()
            (nonempty / "keep.txt").write_text("hi", encoding="utf-8")
            rc_b1, _, err_b1 = _run_cli(["build", "rattle-arena", "--out", str(nonempty)])
            self.assertEqual(rc_b1, 1)
            self.assertIn("not empty", err_b1)

            rc_b2, _, err_b2 = _run_cli(["build", "nonexistent-blueprint", "--out", str(repo / "out_empty")])
            self.assertEqual(rc_b2, 1)
            self.assertIn("unknown blueprint", err_b2)

            # Heal CLI: correct + report + promote
            rc_hc, out_hc, _ = _run_cli([
                "heal", "correct",
                "--repo", str(repo),
                "--title", "Ban print",
                "--pattern", r"\bprint\s*\(",
                "--message", "Use structured logging",
                "--bad", "print('hi')\n",
                "--json",
            ])
            self.assertEqual(rc_hc, 0, out_hc)
            self.assertTrue(json.loads(out_hc)["graduated"])

            rc_hr, out_hr, _ = _run_cli(["heal", "report", "--repo", str(repo), "--json"])
            self.assertEqual(rc_hr, 0)
            self.assertEqual(json.loads(out_hr)["enforced_checks"], 1)

    def test_fast_verify_seals_signed_fastlane_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "slow.py").write_text(
                "print(sum(i * i for i in range(1200000)))\n",
                encoding="utf-8",
            )
            (repo / "fast.py").write_text(
                "print(1200000 * 1199999 * 2399999 // 6)\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "cli-fast-key"}):
                rc, out, err = _run_cli([
                    "fast",
                    "verify",
                    "--before",
                    f"{sys.executable} -S slow.py",
                    "--after",
                    f"{sys.executable} -S fast.py",
                    "--repo",
                    str(repo),
                    "--runs",
                    "3",
                    "--json",
                ])
            self.assertEqual(rc, 0, err or out)
            cli_payload = json.loads(out)
            self.assertEqual(cli_payload["verdict"], "win")
            self.assertIn("payload_sha256", cli_payload)
            receipt_file = repo / ".factory" / "fastlane-receipt.json"
            self.assertTrue(receipt_file.is_file())
            disk_receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
            self.assertTrue(verify_fastlane_receipt(disk_receipt, signing_key="cli-fast-key")[0])
            self.assertFalse(verify_fastlane_receipt(disk_receipt, signing_key="wrong-key")[0])


if __name__ == "__main__":
    unittest.main()
