"""Tests for ICM Architect Rattle spine, Claude routing, Rattle guard, and sf build."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.cli import main as cli_main
from software_factory.config import FactoryConfig, get_preset_profiles
from software_factory.context import estimate_tokens, pack_coder_prompt
from software_factory.gates import check_rattle_contracts, verify_receipt_file
from software_factory.models import AttemptRecord, WorkOrder
from software_factory.router import choose_coder_route, choose_reviewer_route
from software_factory.spine import (
    MAX_STEP_TOKENS,
    audit_spine,
    detect_stage_for_order,
    load_stage_context_bundle,
    scaffold_spine,
)


class SpineAndClaudeRoutingTests(unittest.TestCase):
    def test_hybrid_claude_and_claude_presets(self) -> None:
        hc = get_preset_profiles("hybrid-claude")
        self.assertEqual(hc["orchestrator"].model_id, "gemini-4-neon-high")
        self.assertEqual(hc["coder"].model_id, "gemini-helium-medium")
        self.assertEqual(hc["coder_retry"].model_id, "claude-sonnet-5-5-medium")
        self.assertEqual(hc["hard"].model_id, "claude-opus-5-5-high")
        self.assertEqual(hc["reviewer"].model_id, "claude-sonnet-5-5-high")
        self.assertEqual(hc["reviewer_hard"].model_id, "claude-opus-5-5-high")

        cl = get_preset_profiles("claude")
        self.assertEqual(cl["orchestrator"].model_id, "claude-opus-5-5-medium")
        self.assertEqual(cl["coder"].model_id, "claude-sonnet-5-5-medium")
        self.assertEqual(cl["hard"].model_id, "claude-opus-5-5-high")

    def test_rattle_boundary_routes_to_claude_opus_and_cross_family_review(self) -> None:
        cfg = FactoryConfig(
            routing_preset="hybrid-claude",
            models=get_preset_profiles("hybrid-claude"),
        )
        routine = WorkOrder(id="WO-R", title="Format helper", description="Small helper", scope_files=["util.py"], complexity=0.2)
        self.assertEqual(choose_coder_route(routine, 1, cfg).profile.model_id, "gemini-helium-medium")
        self.assertEqual(choose_coder_route(routine, 2, cfg).profile.model_id, "claude-sonnet-5-5-medium")
        self.assertEqual(choose_coder_route(routine, 3, cfg).profile.model_id, "claude-opus-5-5-high")
        # Cross-family cold review: routine Gemini edit reviewed by Claude Sonnet 5.5
        self.assertEqual(choose_reviewer_route(routine, cfg).profile.model_id, "claude-sonnet-5-5-high")

        # Rattle contract boundary jumps directly to Claude Opus 5.5 High
        rattle_wo = WorkOrder(id="WO-C", title="Token spec", scope_files=["contracts/auth.md"], tags=["contract"], complexity=0.2)
        self.assertEqual(choose_coder_route(rattle_wo, 1, cfg).profile.model_id, "claude-opus-5-5-high")
        rattle_wo.attempts.append(AttemptRecord(attempt=1, tier="hard", model_id="claude-opus-5-5-high"))
        self.assertEqual(choose_reviewer_route(rattle_wo, cfg).profile.model_id, "claude-opus-5-5-high")

    def test_env_override_routing_preset_and_spine(self) -> None:
        cfg = FactoryConfig.load(env={"SF_ROUTING_PRESET": "hybrid-claude", "SF_SPINE": "icm-rattle"})
        self.assertEqual(cfg.routing_preset, "hybrid-claude")
        self.assertEqual(cfg.spine, "icm-rattle")
        self.assertEqual(cfg.get_model("hard").model_id, "claude-opus-5-5-high")

    def test_icm_rattle_spine_scaffold_audit_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            written = scaffold_spine(root, preset="icm-rattle", project_name="demo-app")
            self.assertGreaterEqual(len(written), 12)
            report = audit_spine(root)
            self.assertEqual(report.score, 100, f"expected 100/100: {report.to_dict()}")

            # Stage detection & <= 8k token context packing
            wo = WorkOrder(id="WO-1", title="Contract", scope_files=["contracts/a.md"], tags=["contract"])
            stage = detect_stage_for_order(root, wo)
            self.assertIsNotNone(stage)
            self.assertEqual(stage.name, "01_contracts")
            bundle, toks = load_stage_context_bundle(root, stage, max_tokens=MAX_STEP_TOKENS)
            self.assertIn("Rattle Contract-First Brief", bundle)
            self.assertLessEqual(toks, MAX_STEP_TOKENS)

            prompt, p_toks = pack_coder_prompt(root, wo, [], max_tokens=12_000)
            self.assertIn("ICM Stage Contract", prompt)
            self.assertLessEqual(p_toks, 12_000)

            # Bloated AGENTS.md and broken link must drop audit score
            (root / "AGENTS.md").write_text("\n".join(f"line {i}" for i in range(70)), encoding="utf-8")
            ctx = root / "01_contracts" / "CONTEXT.md"
            ctx.write_text(
                ctx.read_text(encoding="utf-8").replace(
                    "## Inputs\n",
                    "## Inputs\n- Reference (every run): `../_shared/missing.md`\n",
                    1,
                ),
                encoding="utf-8",
            )
            bad_report = audit_spine(root)
            self.assertLess(bad_report.score, 100)
            failed_names = {c.name for c in bad_report.checks if not c.passed}
            self.assertIn("agents_md_concise", failed_names)
            self.assertIn("links_resolve", failed_names)

    def test_rattle_contract_guard_catches_weak_contracts_diffs_and_check_md(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "contracts").mkdir()
            (root / "contracts" / "good.md").write_text(
                "# Good\n\n## Requires\n- x >= 0\n\n## Ensures\n- result >= x; invalid input is rejected\n\n"
                "## Failure modes\n- negative rejected\n\n## Assumptions\n- int input\n",
                encoding="utf-8",
            )
            self.assertTrue(check_rattle_contracts(root).passed)

            # Trivial ensures + TODO + undated @assumed
            (root / "contracts" / "bad.md").write_text(
                "# Bad\n\n## Requires\n- x\n\n## Ensures\n- always true // @assumed\n\n"
                "## Failure modes\n- TODO\n\n## Assumptions\n- none\n",
                encoding="utf-8",
            )
            res_bad = check_rattle_contracts(root)
            self.assertFalse(res_bad.passed)
            self.assertIn("trivial", res_bad.output_tail.lower())
            self.assertIn("todo", res_bad.output_tail.lower())
            self.assertIn("review-by", res_bad.output_tail.lower())

            # Remove bad.md and test diff weakening + fail check.md
            (root / "contracts" / "bad.md").unlink()
            diff = (
                "diff --git a/contracts/good.md b/contracts/good.md\n"
                "+++ b/contracts/good.md\n"
                "- - result >= x; invalid input is rejected\n"
            ).replace("- - ", "-- ")
            # Clean proper unified diff format
            diff = (
                "diff --git a/contracts/good.md b/contracts/good.md\n"
                "--- a/contracts/good.md\n"
                "+++ b/contracts/good.md\n"
                "-- result >= x; invalid input is rejected\n"
                "+- returns ok\n"
            )
            res_diff = check_rattle_contracts(root, diff_text=diff)
            self.assertFalse(res_diff.passed)
            self.assertIn("trivial", res_diff.output_tail.lower())

            (root / "01_contracts" / "output").mkdir(parents=True)
            (root / "01_contracts" / "output" / "check.md").write_text("fail: missing proof\n", encoding="utf-8")
            res_chk = check_rattle_contracts(root)
            self.assertFalse(res_chk.passed)
            self.assertIn("check.md", res_chk.output_tail.lower())

    def test_one_click_build_rattle_arena_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rattle-arena"
            rc = cli_main([
                "build",
                "rattle-arena",
                "--out",
                str(out),
                "--spine",
                "icm-rattle",
                "--preset",
                "hybrid-claude",
                "--mode",
                "dark",
                "--runner",
                "mock",
                "--force",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "docs" / "index.html").is_file())
            self.assertTrue((out / "contracts" / "money-transfer.md").is_file())
            self.assertEqual(audit_spine(out).score, 100)
            receipts = sorted((out / ".factory" / "receipts").glob("*.json"))
            self.assertEqual(len(receipts), 5)
            for rec in receipts:
                ok, errs = verify_receipt_file(rec)
                self.assertTrue(ok, f"{rec.name}: {errs}")
            # Confirm stage check budgets <= 8,000 tokens
            self.assertLessEqual(estimate_tokens((out / "AGENTS.md").read_text(encoding="utf-8")), 1500)


if __name__ == "__main__":
    unittest.main()
