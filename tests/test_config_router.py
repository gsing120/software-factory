from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.config import FactoryConfig
from software_factory.models import AttemptRecord, TokenUsage, WorkOrder
from software_factory.router import (
    choose_coder_route,
    choose_reviewer_route,
    estimate_cost_usd,
    score_complexity,
)


class ConfigAndRouterTests(unittest.TestCase):
    def test_default_model_ids(self) -> None:
        cfg = FactoryConfig()
        self.assertEqual(cfg.get_model("orchestrator").model_id, "gemini-4-neon-high")
        self.assertEqual(cfg.get_model("coder").model_id, "gemini-helium-medium")
        self.assertEqual(cfg.get_model("coder_retry").model_id, "gemini-helium-high")
        self.assertEqual(cfg.get_model("hard").model_id, "gemini-4-carbon-high")
        self.assertEqual(cfg.get_model("reviewer").model_id, "gemini-4-neon-high")
        self.assertEqual(cfg.get_model("triage").model_id, "gemini-4-hydrogen-low")

    def test_toml_roundtrip_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = FactoryConfig(mode="dark", runner="mock", base_branch="main")
            cfg.budget.max_total_tokens = 123456
            (root / "factory.toml").write_text(cfg.to_toml(), encoding="utf-8")

            loaded = FactoryConfig.load(
                repo_root=root,
                env={"SF_MODE": "light", "SF_MAX_TOKENS": "55000", "SF_MAX_PARALLEL": "3"},
            )
            self.assertEqual(loaded.runner, "mock")
            self.assertEqual(loaded.mode, "light")
            self.assertEqual(loaded.budget.max_total_tokens, 55000)
            self.assertEqual(loaded.budget.max_parallel, 3)

    def test_routine_vs_hard_routing(self) -> None:
        cfg = FactoryConfig()
        routine = WorkOrder(id="WO-1", title="Fix typo", description="Update README wording", scope_files=["README.md"], complexity=0.2)
        score, _ = score_complexity(routine)
        self.assertLess(score, 0.70)
        self.assertEqual(choose_coder_route(routine, 1, cfg).tier, "coder")
        self.assertEqual(choose_coder_route(routine, 1, cfg).profile.model_id, "gemini-helium-medium")

        hard = WorkOrder(
            id="WO-2",
            title="Implement OAuth concurrency lock",
            description="Fix race condition during token rotation",
            tags=["security"],
            scope_files=["auth.py", "lock.py", "store.py", "api.py", "tests/test_auth.py"],
            complexity=0.4,
        )
        hard_score, reasons = score_complexity(hard)
        self.assertGreaterEqual(hard_score, 0.70)
        self.assertTrue(reasons)
        route = choose_coder_route(hard, 1, cfg)
        self.assertEqual(route.tier, "hard")
        self.assertEqual(route.profile.model_id, "gemini-4-carbon-high")

    def test_retry_escalation_ladder(self) -> None:
        cfg = FactoryConfig()
        cfg.budget.max_helium_attempts = 2
        order = WorkOrder(id="WO-3", title="Implement helper", complexity=0.25)

        r1 = choose_coder_route(order, 1, cfg)
        r2 = choose_coder_route(order, 2, cfg, last_failure_reason="assertion error")
        r3 = choose_coder_route(order, 3, cfg, last_failure_reason="still failing")
        self.assertEqual(r1.profile.model_id, "gemini-helium-medium")
        self.assertEqual(r2.profile.model_id, "gemini-helium-high")
        self.assertEqual(r3.profile.model_id, "gemini-4-carbon-high")

        # Direct jump to Carbon on identical failure or security escalation
        r2_jump = choose_coder_route(order, 2, cfg, last_failure_reason="identical failure: test:boom")
        self.assertEqual(r2_jump.tier, "hard")

    def test_reviewer_escalation_and_cost(self) -> None:
        cfg = FactoryConfig()
        order = WorkOrder(id="WO-4", title="Simple edit", complexity=0.2)
        self.assertEqual(choose_reviewer_route(order, cfg).profile.model_id, "gemini-4-neon-high")

        order.attempts.append(AttemptRecord(attempt=3, tier="hard", model_id="gemini-4-carbon-high"))
        self.assertEqual(choose_reviewer_route(order, cfg).profile.model_id, "gemini-4-carbon-high")

        usage = TokenUsage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=500_000)
        cost = estimate_cost_usd(usage, cfg.get_model("coder"))
        expected = 0.35 + 0.25 + 0.045
        self.assertAlmostEqual(cost, expected, places=5)


if __name__ == "__main__":
    unittest.main()
