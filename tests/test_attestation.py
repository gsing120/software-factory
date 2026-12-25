"""Tests for Cycle 1: Run-level Merkle attestation, hash-chained events, DSSE wiring & universal verifier."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.attestation import (
    RUN_MANIFEST_KIND,
    attest_receipt_file,
    detect_receipt_kind,
    merkle_root,
    verify_any_receipt,
    verify_any_receipt_file,
    verify_run_manifest,
    write_run_manifest,
)
from software_factory.cli import main as cli_main
from software_factory.config import FactoryConfig
from software_factory.conformal import calibrate, checker_gate
from software_factory.dsse import attest_receipt
from software_factory.engine import FactoryEngine
from software_factory.ledger import EVENT_CHAIN_GENESIS, FactoryLedger
from software_factory.loops import demo_loops
from software_factory.mcp_server import handle_message
from software_factory.oneshot import execute_plan, plan_problem
from software_factory.runners import MockRunner


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "AGENTS.md").write_text("# AGENTS\nKeep tests green.\n", encoding="utf-8")
    (path / "alpha.py").write_text("def alpha(): return 0\n", encoding="utf-8")
    (path / "beta.py").write_text("def beta(): return 0\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(path), check=True, capture_output=True)


class EventChainTests(unittest.TestCase):
    def test_event_chain_links_across_restarts_and_catches_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            factory_dir = Path(tmp) / ".factory"
            ledger1 = FactoryLedger(factory_dir)
            ledger1.append_event("run_started", run_id="r1")
            ledger1.append_event("order_started", order_id="WO-1")

            # Second ledger instance simulates crash-resume across processes
            ledger2 = FactoryLedger(factory_dir)
            ledger2.append_event("run_finished", run_id="r1", status="completed")

            ok, errs, head = ledger2.verify_event_chain()
            self.assertTrue(ok, errs)
            self.assertEqual(len(head), 64)
            self.assertNotEqual(head, EVENT_CHAIN_GENESIS)

            # Tamper with event 2 payload
            lines = ledger2.events_path.read_text(encoding="utf-8").splitlines()
            rec2 = json.loads(lines[1])
            rec2["order_id"] = "WO-999"
            lines[1] = json.dumps(rec2, sort_keys=True)
            ledger2.events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok2, errs2, _ = ledger2.verify_event_chain()
            self.assertFalse(ok2)
            self.assertTrue(any("payload_sha256" in e for e in errs2), errs2)

            # Deleting first event breaks seq + prev_hash from genesis
            ledger2.events_path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
            ok3, errs3, _ = ledger2.verify_event_chain()
            self.assertFalse(ok3)
            self.assertTrue(any("seq" in e or "prev_hash" in e for e in errs3), errs3)


class RunManifestAndDsseTests(unittest.TestCase):
    def test_merkle_root_deterministic_and_sensitive(self) -> None:
        r1 = merkle_root([("WO-2", "bbb"), ("WO-1", "aaa")])
        r2 = merkle_root([("WO-1", "aaa"), ("WO-2", "bbb")])
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1, merkle_root([("WO-1", "aaa"), ("WO-2", "bbc")]))
        self.assertEqual(merkle_root([]), EVENT_CHAIN_GENESIS)

    def test_engine_emits_verified_run_manifest_and_dsse_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            cfg.gates.test_cmd = ""
            cfg.budget.max_parallel = 2

            orders = [
                {
                    "id": "WO-1",
                    "title": "Update alpha",
                    "scope_files": ["alpha.py"],
                    "acceptance_cmd": 'python3 -c "from alpha import alpha; assert alpha() == 10"',
                    "complexity": 0.2,
                },
                {
                    "id": "WO-2",
                    "title": "Update beta",
                    "scope_files": ["beta.py"],
                    "acceptance_cmd": 'python3 -c "from beta import beta; assert beta() == 20"',
                    "complexity": 0.2,
                },
            ]

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                if meta["order_id"] == "WO-1":
                    (wt / "alpha.py").write_text("def alpha(): return 10\n", encoding="utf-8")
                else:
                    (wt / "beta.py").write_text("def beta(): return 20\n", encoding="utf-8")
                return True, "done"

            old_key = os.environ.get("SF_RECEIPT_KEY")
            os.environ["SF_RECEIPT_KEY"] = "cycle1-test-signing-key"
            try:
                engine = FactoryEngine(repo, cfg, MockRunner(plan_orders=orders, coder_handler=coder))
                state = engine.plan_from_spec("Update alpha and beta", run_id="attest-run-1")
                final = engine.run(state=state)
            finally:
                if old_key is None:
                    os.environ.pop("SF_RECEIPT_KEY", None)
                else:
                    os.environ["SF_RECEIPT_KEY"] = old_key

            self.assertEqual(final.status, "completed")
            self.assertTrue(Path(final.manifest_path).is_file())
            self.assertTrue(Path(final.dsse_path).is_file())

            # Verify run manifest including every on-disk order receipt, proofs, and event chain
            mres = verify_any_receipt_file(
                Path(final.manifest_path),
                signing_key="cycle1-test-signing-key",
                repo_root=repo,
                verify_orders=True,
                verify_proofs=True,
            )
            self.assertTrue(mres["valid"], mres)
            self.assertEqual(mres["kind"], RUN_MANIFEST_KIND)

            # Verify DSSE envelope recursively verifies the inner manifest AND order receipts
            dres = verify_any_receipt_file(
                Path(final.dsse_path),
                signing_key="cycle1-test-signing-key",
                repo_root=repo,
                verify_orders=True,
                verify_proofs=True,
            )
            self.assertTrue(dres["valid"], dres)
            self.assertEqual(dres["kind"], "dsse-attestation")
            self.assertEqual(dres["inner_kind"], RUN_MANIFEST_KIND)

            # Wrong key fails closed
            bad_key = verify_any_receipt_file(Path(final.dsse_path), signing_key="wrong-key")
            self.assertFalse(bad_key["valid"])

            # Re-hashing a manifest with forged summary/merkle root still fails
            raw_m = json.loads(Path(final.manifest_path).read_text(encoding="utf-8"))
            raw_m["summary"]["done_orders"] = 99
            ok_tamper, errs_tamper = verify_run_manifest(raw_m)
            self.assertFalse(ok_tamper)
            self.assertTrue(any("summary" in e for e in errs_tamper), errs_tamper)

            # Appending an unmanifested event is caught when verify_orders=True checks event_chain_head
            FactoryLedger(repo / ".factory").append_event("sneaky_after_manifest", note="injected")
            drift = verify_any_receipt_file(
                Path(final.manifest_path),
                signing_key="cycle1-test-signing-key",
                repo_root=repo,
                verify_orders=True,
            )
            self.assertFalse(drift["valid"])
            self.assertTrue(any("event_chain_head" in e for e in drift["errors"]), drift["errors"])


class UniversalVerifierAndMcpTests(unittest.TestCase):
    def test_verifies_multiple_lane_receipts_and_rejects_tampered(self) -> None:
        # 1. Rattle Loops receipt
        loop_res = demo_loops()
        loop_receipt = loop_res["main_run"]["receipt"]
        v_loop = verify_any_receipt(loop_receipt)
        self.assertTrue(v_loop["valid"], v_loop)
        self.assertEqual(v_loop["kind"], "rattle-loops")
        bad_loop = json.loads(json.dumps(loop_receipt))
        bad_loop["payload"]["done"] = False
        self.assertFalse(verify_any_receipt(bad_loop)["valid"])

        # 1b. Rattle Decay receipt
        from software_factory.decay import demo_decay
        decay_receipt = demo_decay()["receipt"]
        v_decay = verify_any_receipt(decay_receipt)
        self.assertTrue(v_decay["valid"], v_decay)
        self.assertEqual(v_decay["kind"], "rattle-decay")

        # 1c. Spatial receipt
        from software_factory.mesh import MeshPart, box_mesh
        from software_factory.spatial_receipts import Tolerances, build_spatial_receipt
        part = MeshPart(name="block", category="solid", material="steel", mesh=box_mesh(1.0, 1.0, 1.0))
        sp_receipt = build_spatial_receipt([part], Tolerances(max_penetration_mm=0.0))
        v_sp = verify_any_receipt(sp_receipt)
        self.assertTrue(v_sp["valid"], v_sp)
        self.assertEqual(v_sp["kind"], "spatial-receipts")
        bad_sp = dict(sp_receipt, verdict="reject" if sp_receipt["verdict"] == "pass" else "pass")
        self.assertFalse(verify_any_receipt(bad_sp)["valid"])

        # 2. Split-Conformal checker receipt
        cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
        conf_rec = checker_gate(0.4, cal, checker="unslop")
        v_conf = verify_any_receipt(conf_rec)
        self.assertTrue(v_conf["valid"], v_conf)
        self.assertEqual(v_conf["kind"], "conformal-checker")
        bad_conf = dict(conf_rec, accepted=False)
        self.assertFalse(verify_any_receipt(bad_conf)["valid"])

        # 3. DSSE wrapped around conformal receipt
        dsse_env = attest_receipt(conf_rec, b"k-secret", keyid="k1")
        v_dsse = verify_any_receipt(dsse_env, signing_key="k-secret")
        self.assertTrue(v_dsse["valid"], v_dsse)
        self.assertEqual(v_dsse["inner_kind"], "conformal-checker")
        self.assertFalse(verify_any_receipt(dsse_env, signing_key="")["valid"])

        # 4. Rattle Oneshot receipt
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "work"
            plan = plan_problem("remove duplicate rows from a CSV")
            one_receipt = execute_plan(plan, workdir=wd, use_cache=False)
            v_one = verify_any_receipt(one_receipt, workdir=wd)
            self.assertTrue(v_one["valid"], v_one)
            self.assertEqual(v_one["kind"], "rattle-oneshot")

        # 5. Unknown schema fails closed
        self.assertEqual(detect_receipt_kind({"hello": "world"}), "unknown")
        v_unk = verify_any_receipt({"hello": "world"})
        self.assertFalse(v_unk["valid"])

    def test_a_key_rejects_every_receipt_that_carries_no_signature(self) -> None:
        from software_factory.decay import demo_decay
        from software_factory.mesh import MeshPart, box_mesh
        from software_factory.spatial_receipts import build_spatial_receipt

        page = (Path(__file__).parent.parent / "docs" / "examples" / "showfloor.html").read_text(encoding="utf-8")
        # The committed page holds a real measured train; measuring one again takes a minute.
        train = json.JSONDecoder().raw_decode(page, page.index('{"', page.index('"train_receipt":')))[0]
        cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
        block = MeshPart(name="block", category="solid", material="steel", mesh=box_mesh(1.0, 1.0, 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            plan = plan_problem("remove duplicate rows from a CSV")
            unsigned = [
                demo_loops()["main_run"]["receipt"],
                demo_decay()["receipt"],
                build_spatial_receipt([block]),
                train,
                checker_gate(0.4, cal, checker="unslop"),
                execute_plan(plan, workdir=Path(tmp) / "work", use_cache=False),
            ]
            for receipt in unsigned:
                with self.subTest(detect_receipt_kind(receipt)):
                    plain = verify_any_receipt(receipt)
                    self.assertTrue(plain["valid"], plain)
                    self.assertFalse(plain["authenticated"])
                    keyed = verify_any_receipt(receipt, signing_key="k")
                    self.assertFalse(keyed["valid"], keyed)
                    self.assertFalse(keyed["authenticated"])

    def test_a_forged_field_around_a_good_receipt_is_not_valid(self) -> None:
        cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
        rejected = checker_gate(9.0, cal, checker="unslop")
        self.assertTrue(verify_any_receipt({"receipt": rejected})["valid"])
        forged = verify_any_receipt({"receipt": rejected, "passed": True, "verdict": "pass"})
        self.assertFalse(forged["valid"])
        self.assertIn("passed, verdict", "; ".join(forged["errors"]))

    def test_cli_says_when_a_valid_receipt_proves_no_author(self) -> None:
        cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            plain, sealed = Path(tmp) / "gate.json", Path(tmp) / "gate.dsse.json"
            receipt = checker_gate(0.3, cal, checker="gate")
            plain.write_text(json.dumps(receipt), encoding="utf-8")
            sealed.write_text(json.dumps(attest_receipt(receipt, b"k", keyid="k1")), encoding="utf-8")
            for args, expected in (([str(plain)], True), ([str(sealed), "--key", "k"], False)):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": ""}):
                    self.assertEqual(cli_main(["verify-receipt", *args]), 0)
                self.assertIs("author not checked" in out.getvalue(), expected, out.getvalue())

    def test_cli_and_mcp_attestation_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = FactoryLedger(root / ".factory")
            ledger.append_event("run_started", run_id="cli-1")
            ledger.append_event("run_finished", run_id="cli-1", status="completed")

            # CLI verify-chain
            self.assertEqual(cli_main(["verify-chain", "--repo", str(root)]), 0)

            # CLI attest + verify-receipt
            cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
            rec_file = root / "gate.json"
            rec_file.write_text(json.dumps(checker_gate(0.3, cal, checker="gate")), encoding="utf-8")
            dsse_file = root / "gate.dsse.json"
            self.assertEqual(
                cli_main(["attest", str(rec_file), "--out", str(dsse_file), "--key", "my-key"]),
                0,
            )
            self.assertEqual(
                cli_main(["verify-receipt", str(dsse_file), "--key", "my-key"]),
                0,
            )
            self.assertEqual(
                cli_main(["verify-receipt", str(dsse_file), "--key", "bad-key"]),
                1,
            )

            # MCP verify_receipt + verify_event_chain
            mcp_r = handle_message({
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "verify_receipt",
                    "arguments": {"receipt": str(dsse_file), "signing_key": "my-key"},
                },
            })
            self.assertFalse(mcp_r["result"]["isError"])
            self.assertTrue(mcp_r["result"]["structuredContent"]["valid"])

            mcp_c = handle_message({
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "verify_event_chain",
                    "arguments": {"repo": str(root)},
                },
            })
            self.assertFalse(mcp_c["result"]["isError"])
            self.assertTrue(mcp_c["result"]["structuredContent"]["valid"])
            self.assertEqual(mcp_c["result"]["structuredContent"]["events"], 2)


if __name__ == "__main__":
    unittest.main()
