"""Tests for Cycle 4: Split-conformal calibrated gates & GEPA Pareto maker-checker loop evolution."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from software_factory.attestation import verify_any_receipt
from software_factory.cli import main as cli_main
from software_factory.evolution import (
    ParetoLoopArchive,
    calibrate_gate_profile,
    demo_evolution,
    evaluate_calibrated_gate,
    load_calibration_profile,
    save_calibration_profile,
    verify_calibration_profile,
)
from software_factory.mcp_server import handle_message


class ConformalBridgeTests(unittest.TestCase):
    def test_profile_save_load_tamper_and_higher_is_better(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # Higher-is-better quality scores (e.g. unslop scores on 19 clean repos)
            scores = [85 + (i % 10) for i in range(19)]
            profile = calibrate_gate_profile("unslop", scores, alpha=0.1, higher_is_better=True)
            ok, errs = verify_calibration_profile(profile)
            self.assertTrue(ok, errs)
            self.assertGreaterEqual(profile["empirical_coverage"], 0.9)

            saved = save_calibration_profile(repo, profile)
            self.assertTrue(saved.is_file())
            loaded = load_calibration_profile(repo, "unslop")
            self.assertEqual(loaded["payload_sha256"], profile["payload_sha256"])

            # High quality passes; low quality fails
            rec_ok, gate_ok = evaluate_calibrated_gate(90.0, loaded)
            rec_bad, gate_bad = evaluate_calibrated_gate(50.0, loaded)
            self.assertTrue(gate_ok.passed)
            self.assertFalse(gate_bad.passed)
            self.assertTrue(verify_any_receipt(rec_ok)["valid"])
            self.assertTrue(verify_any_receipt(rec_bad)["valid"])

            # Tampering with saved profile fails closed on load
            tampered = dict(loaded, alpha=0.5)
            saved.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_calibration_profile(repo, "unslop")

    def test_trivial_small_sample_can_fail_closed(self) -> None:
        tiny = calibrate_gate_profile("tiny", [0.1, 0.2, 0.3], alpha=0.1)
        self.assertTrue(tiny["calibration"]["threshold_is_inf"])
        _, gate_open = evaluate_calibrated_gate(99.0, tiny, reject_trivial=False)
        _, gate_strict = evaluate_calibrated_gate(99.0, tiny, reject_trivial=True)
        self.assertTrue(gate_open.passed)
        self.assertFalse(gate_strict.passed)


class ParetoEvolutionAndCliMcpTests(unittest.TestCase):
    def test_demo_evolution_proves_conformal_and_pareto_survival(self) -> None:
        res = demo_evolution()
        self.assertEqual(res["verdict"], "win", res)
        self.assertEqual(res["conformal"]["accept_decision"], "accept")
        self.assertEqual(res["conformal"]["reject_decision"], "reject")
        self.assertTrue(verify_any_receipt(res["conformal"]["accept_receipt"])["valid"])

        pl = res["pareto_loop"]
        self.assertTrue(pl["done"])
        self.assertTrue(pl["receipt_verified"])
        self.assertTrue(pl["dominated_never_selected"])
        self.assertIn("iter-3", pl["pareto"]["dominated_ids"])
        self.assertTrue(verify_any_receipt(pl["receipt"])["valid"])

    def test_cli_and_mcp_calibrate_and_evolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            rc_fit = cli_main([
                "calibrate", "fit", "quality",
                "--scores", "82,84,86,88,90,91,92,93,94,95,87,89,90,91,92,93,94,95,96",
                "--alpha", "0.1",
                "--higher-is-better",
                "--repo", str(repo),
            ])
            self.assertEqual(rc_fit, 0)
            self.assertEqual(
                cli_main(["calibrate", "check", "quality", "--score", "91", "--repo", str(repo)]),
                0,
            )
            self.assertEqual(
                cli_main(["calibrate", "check", "quality", "--score", "40", "--repo", str(repo)]),
                1,
            )
            self.assertEqual(cli_main(["evolve", "demo"]), 0)

            # MCP conformal_calibrate
            m_cal = handle_message({
                "jsonrpc": "2.0",
                "id": 401,
                "method": "tools/call",
                "params": {
                    "name": "conformal_calibrate",
                    "arguments": {
                        "gate": "err_rate",
                        "scores": [0.05 * i for i in range(1, 20)],
                        "alpha": 0.1,
                        "score": 0.4,
                    },
                },
            })
            self.assertFalse(m_cal["result"]["isError"])
            self.assertTrue(m_cal["result"]["structuredContent"]["evaluation"]["passed"])

            # MCP gepa_evolve with custom candidates + failures
            m_evo = handle_message({
                "jsonrpc": "2.0",
                "id": 402,
                "method": "tools/call",
                "params": {
                    "name": "gepa_evolve",
                    "arguments": {
                        "candidates": [
                            {"id": "gen", "content": "v1", "scores": {"c1": 0.8, "c2": 0.8}},
                            {"id": "spec", "content": "v2", "scores": {"c1": 1.0, "c2": 0.3}},
                            {"id": "weak", "content": "v3", "scores": {"c1": 0.5, "c2": 0.5}},
                        ],
                        "failures": [{"instance": "c2", "feedback": "handle empty input"}],
                        "seed": 3,
                        "round_index": 1,
                    },
                },
            })
            self.assertFalse(m_evo["result"]["isError"])
            sc = m_evo["result"]["structuredContent"]
            self.assertEqual(sc["dominated_ids"], ["weak"])
            self.assertNotEqual(sc["selected_parent_id"], "weak")
            self.assertIn("handle empty input", sc["mutation_packet"]["prompt"])


if __name__ == "__main__":
    unittest.main()
