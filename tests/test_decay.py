from __future__ import annotations

import copy
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory.context import (
    estimate_tokens,
    pack_coder_prompt,
    pack_decayed_context,
    stable_prefix,
)
from software_factory.decay import (
    ATTENTION_LEDGER_RELPATH,
    AttentionEntry,
    AttentionLedger,
    build_decay_receipt,
    decay_is_win,
    demo_decay,
    entry_is_stale,
    evaluate_decay_budget,
    inspect_decay,
    prune_decay,
    scaffold_decay,
    verify_decay_receipt,
)
from software_factory.gates import check_rattle_contracts
from software_factory.models import FailureLesson, WorkOrder
from software_factory.recall import RecallIndex, recall_context


class AttentionLedgerTests(unittest.TestCase):
    def test_exact_decay_formula_and_half_life(self) -> None:
        ledger = AttentionLedger(half_life=6.0, frequency_boost=0.65)
        ledger.touch("topic/a", turn=0, weight=1.5)
        expected_t0 = 1.5 * 1.0 * (1.0 + 0.65 * math.log1p(1))
        self.assertAlmostEqual(ledger.score("topic/a", current_turn=0), expected_t0, places=5)

        expected_t6 = expected_t0 * 0.5
        self.assertAlmostEqual(ledger.score("topic/a", current_turn=6), expected_t6, places=5)

        expected_t12 = expected_t0 * 0.25
        self.assertAlmostEqual(ledger.score("topic/a", current_turn=12), expected_t12, places=5)

    def test_frequency_reinforcement_outscores_single_touch(self) -> None:
        ledger = AttentionLedger(half_life=6.0, frequency_boost=0.65)
        for turn in (1, 3, 5, 7, 9):
            ledger.touch("topic/frequent", turn=turn)
        ledger.touch("topic/once", turn=9)

        self.assertGreater(
            ledger.score("topic/frequent", current_turn=12),
            ledger.score("topic/once", current_turn=12),
        )
        ranked = ledger.rank_keys(current_turn=12)
        self.assertEqual(ranked[0]["key"], "topic/frequent")
        self.assertEqual(ranked[1]["key"], "topic/once")

    def test_pinned_entries_never_stale_or_evicted(self) -> None:
        ledger = AttentionLedger(half_life=4.0, pinned_floor=1.0)
        ledger.touch("system/core", turn=0, pinned=True)
        ledger.touch("temp/noise", turn=0, pinned=False)
        ledger.advance_turn(60)

        self.assertGreaterEqual(ledger.score("system/core"), 1.0)
        self.assertFalse(ledger.is_stale("system/core", threshold=0.20))
        self.assertFalse(ledger.is_stale("system/core", threshold=5.0))
        self.assertTrue(ledger.is_stale("temp/noise", threshold=0.20))

        evicted = ledger.evict_stale(threshold=0.20)
        self.assertEqual(evicted, ["temp/noise"])
        self.assertIn("system/core", ledger)
        self.assertNotIn("temp/noise", ledger)

    def test_touch_preserves_pinned_and_advances_turn(self) -> None:
        ledger = AttentionLedger()
        ledger.touch("sys/rules", turn=2, pinned=True)
        ledger.touch("sys/rules", turn=5)
        self.assertEqual(ledger.current_turn, 5)
        self.assertTrue(ledger.entries["sys/rules"].pinned)
        self.assertEqual(ledger.entries["sys/rules"].access_count, 2)
        self.assertEqual(ledger.entries["sys/rules"].created_turn, 2)
        self.assertEqual(ledger.entries["sys/rules"].last_turn, 5)

    def test_rank_keys_include_stale_and_snapshot(self) -> None:
        ledger = AttentionLedger(half_life=6.0)
        ledger.touch("active", turn=20)
        ledger.touch("stale", turn=0)
        ledger.touch("pinned", turn=0, pinned=True)
        ledger.current_turn = 24

        active_only = ledger.rank_keys(include_stale=False, threshold=0.20)
        keys = [item["key"] for item in active_only]
        self.assertIn("active", keys)
        self.assertIn("pinned", keys)
        self.assertNotIn("stale", keys)

        snap = ledger.snapshot(threshold=0.20)
        self.assertEqual(snap["total_entries"], 3)
        self.assertEqual(snap["active_count"], 2)
        self.assertEqual(snap["stale_count"], 1)
        self.assertEqual(snap["pinned_count"], 1)
        self.assertEqual(snap["stale_keys"], ["stale"])

    def test_json_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ATTENTION_LEDGER_RELPATH
            ledger = AttentionLedger(half_life=5.0, frequency_boost=0.5, current_turn=10)
            ledger.touch("a", turn=10, weight=1.25)
            ledger.touch("b", turn=2, pinned=True)
            ledger.save(path)

            loaded = AttentionLedger.load(path)
            self.assertEqual(loaded.to_dict(), ledger.to_dict())
            self.assertEqual(loaded.score("a"), ledger.score("a"))
            self.assertEqual(loaded.score("b"), ledger.score("b"))

            missing = Path(tmp) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                AttentionLedger.load(missing)
            created = AttentionLedger.load(missing, create_if_missing=True)
            self.assertEqual(len(created), 0)

            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                AttentionLedger.load(bad)

    def test_default_deny_validation(self) -> None:
        with self.assertRaises(ValueError):
            AttentionLedger(half_life=0.0)
        with self.assertRaises(ValueError):
            AttentionLedger(half_life=-3.0)
        with self.assertRaises(ValueError):
            AttentionLedger(half_life=float("nan"))
        with self.assertRaises(ValueError):
            AttentionLedger(frequency_boost=-0.1)
        with self.assertRaises(ValueError):
            AttentionLedger(current_turn=-1)

        ledger = AttentionLedger()
        with self.assertRaises(ValueError):
            ledger.touch("")
        with self.assertRaises(ValueError):
            ledger.touch("x", weight=0.0)
        with self.assertRaises(ValueError):
            ledger.advance_turn(-1)
        with self.assertRaises(ValueError):
            ledger.is_stale("x", threshold=-0.01)
        with self.assertRaises(ValueError):
            ledger.evict_stale(threshold=-0.5)
        with self.assertRaises(ValueError):
            AttentionEntry(key="   ")


class DecayReceiptTests(unittest.TestCase):
    def test_sha256_and_hmac_receipts_and_tamper_rejection(self) -> None:
        payload = {"tokens_saved": 900, "verdict": "win"}
        receipt = build_decay_receipt(payload, key="")
        ok, errs = verify_decay_receipt(receipt, key="")
        self.assertTrue(ok, errs)
        self.assertEqual(receipt["signature_hmac_sha256"], "")

        tampered = copy.deepcopy(receipt)
        tampered["payload"]["tokens_saved"] = 9999
        ok_t, errs_t = verify_decay_receipt(tampered, key="")
        self.assertFalse(ok_t)
        self.assertTrue(errs_t)

        signed = build_decay_receipt(payload, key="secret-factory-key")
        self.assertTrue(signed["signature_hmac_sha256"])
        ok_s, errs_s = verify_decay_receipt(signed, key="secret-factory-key")
        self.assertTrue(ok_s, errs_s)

        ok_wrong_key, _ = verify_decay_receipt(signed, key="wrong-key")
        self.assertFalse(ok_wrong_key)

        ok_missing_sig, _ = verify_decay_receipt(receipt, key="secret-factory-key")
        self.assertFalse(ok_missing_sig)

        with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "env-signing-key"}):
            env_signed = build_decay_receipt(payload)
            ok_env, errs_env = verify_decay_receipt(env_signed)
            self.assertTrue(ok_env, errs_env)

    def test_invalid_receipt_shapes_rejected(self) -> None:
        ok, _ = verify_decay_receipt({"payload": {}})
        self.assertFalse(ok)
        ok_type, _ = verify_decay_receipt("not-a-dict")
        self.assertFalse(ok_type)


class DecayRecallIntegrationTests(unittest.TestCase):
    def _build_index(self) -> RecallIndex:
        index = RecallIndex()
        index.add(
            "active/auth.md",
            "Auth token rotation signing key rollover and replay verification rules.",
        )
        index.add(
            "stale/old_auth.md",
            "Auth token rotation legacy draft signing key rollover notes from sprint zero.",
        )
        index.add(
            "untracked/guide.md",
            "Auth token rotation architecture overview reference document.",
        )
        return index.build()

    def test_fast_path_unchanged_without_ledger(self) -> None:
        index = self._build_index()
        res = index.query("auth token rotation signing key rollover", top_k=3)
        self.assertNotIn("dropped_stale", res)
        self.assertTrue(res["hits"])
        self.assertNotIn("attention_score", res["hits"][0])
        self.assertLess(res["latency_ms"], 10.0)

    def test_decay_ranks_active_above_stale_and_drops_below_threshold(self) -> None:
        index = self._build_index()
        ledger = AttentionLedger(half_life=6.0)
        for t in (2, 6, 10, 14, 18, 22):
            ledger.touch("active/auth.md", turn=t)
        ledger.touch("stale/old_auth.md", turn=1)
        ledger.current_turn = 24

        # Without threshold: both returned, active ranked first with higher attention_score
        res_soft = index.query(
            "auth token rotation signing key rollover",
            top_k=3,
            attention_ledger=ledger,
            current_turn=24,
            decay_threshold=0.0,
        )
        self.assertEqual(res_soft["hits"][0]["source"], "active/auth.md")
        self.assertIn("attention_score", res_soft["hits"][0])
        self.assertEqual(res_soft["dropped_stale"], 0)

        # With threshold=0.20: stale tracked source dropped, untracked source preserved
        res_hard = index.query(
            "auth token rotation signing key rollover",
            top_k=3,
            attention_ledger=ledger,
            current_turn=24,
            decay_threshold=0.20,
            record_hits=True,
        )
        sources = [h["source"] for h in res_hard["hits"]]
        self.assertEqual(sources[0], "active/auth.md")
        self.assertNotIn("stale/old_auth.md", sources)
        self.assertIn("untracked/guide.md", sources)
        self.assertGreaterEqual(res_hard["dropped_stale"], 1)
        self.assertLess(res_hard["latency_ms"], 10.0)
        # record_hits touched active/auth.md and untracked/guide.md at turn 24
        self.assertEqual(ledger.entries["active/auth.md"].last_turn, 24)
        self.assertIn("untracked/guide.md", ledger)

    def test_recall_context_with_decay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "contracts").mkdir()
            (repo / "contracts" / "active_pay.md").write_text(
                "# Active Payment Contract\n\nConserve total transfer balance atomically.\n",
                encoding="utf-8",
            )
            (repo / "contracts" / "stale_pay.md").write_text(
                "# Old Payment Notes\n\nConserve total transfer balance legacy prototype.\n",
                encoding="utf-8",
            )
            ledger = AttentionLedger(half_life=6.0)
            for t in (4, 10, 16, 22):
                ledger.touch("contracts/active_pay.md", turn=t)
            ledger.touch("contracts/stale_pay.md", turn=1)
            ledger.current_turn = 24

            text, hits = recall_context(
                repo,
                "conserve total transfer balance",
                top_k=4,
                attention_ledger=ledger,
                current_turn=24,
                decay_threshold=0.20,
            )
            hit_sources = [h["source"] for h in hits]
            self.assertIn("contracts/active_pay.md", hit_sources)
            self.assertNotIn("contracts/stale_pay.md", hit_sources)
            self.assertIn("contracts/active_pay.md", text)

            with self.assertRaises(ValueError):
                recall_context(repo, "balance", attention_ledger=ledger, decay_threshold=-0.1)


class DecayContextBudgetTests(unittest.TestCase):
    def test_pack_decayed_context_evicts_stale_and_protects_pinned(self) -> None:
        ledger = AttentionLedger(half_life=6.0)
        ledger.touch("system/rules", turn=1, pinned=True)
        for t in (4, 10, 16, 22):
            ledger.touch("active/feature", turn=t)
        ledger.touch("warm/helper", turn=18)
        ledger.touch("stale/tangent", turn=1)
        ledger.current_turn = 24

        sections = [
            {"key": "system/rules", "priority": 100, "pinned": True, "text": "PROTECTED RULES " * 20},
            {"key": "active/feature", "priority": 50, "text": "ACTIVE FEATURE SPEC " * 30},
            {"key": "warm/helper", "priority": 50, "text": "WARM HELPER NOTES " * 30},
            {"key": "stale/tangent", "priority": 50, "text": "STALE TANGENT BLOAT " * 80},
        ]
        packed = pack_decayed_context(
            sections,
            attention_ledger=ledger,
            max_tokens=1000,
            current_turn=24,
            eviction_threshold=0.20,
        )
        self.assertIn("stale/tangent", packed["evicted_topics"])
        self.assertIn("system/rules", packed["kept_topics"])
        self.assertIn("active/feature", packed["kept_topics"])
        self.assertIn("warm/helper", packed["kept_topics"])
        self.assertNotIn("STALE TANGENT BLOAT", packed["text"])
        self.assertGreater(packed["tokens_saved"], 0)
        self.assertGreater(packed["savings_pct"], 30.0)
        self.assertLessEqual(packed["tokens_after"], 1000)

        # Under tight budget, lower-attention warm/helper shrinks/drops before active/feature
        tight = pack_decayed_context(
            sections,
            attention_ledger=ledger,
            max_tokens=320,
            current_turn=24,
            eviction_threshold=0.20,
        )
        self.assertIn("PROTECTED RULES", tight["text"])
        self.assertIn("ACTIVE FEATURE SPEC", tight["text"])
        self.assertIn("stale/tangent", tight["evicted_topics"])
        self.assertLessEqual(estimate_tokens(tight["text"]), 325)

    def test_pack_coder_prompt_backward_compat_and_decay_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "AGENTS.md").write_text("# Guidance\nRun tests.\n", encoding="utf-8")
            (repo / "src").mkdir()
            (repo / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
            order = WorkOrder(
                id="WO-1",
                title="Update app",
                description="Keep run deterministic",
                scope_files=["src/app.py"],
            )
            lessons = [
                FailureLesson(id="L-ACTIVE", signature="s1", file_globs=["*"], lesson="Always check return code", hit_count=4),
                FailureLesson(id="L-STALE", signature="s2", file_globs=["*"], lesson="Obsolete legacy migration tip", hit_count=1),
            ]

            prefix = stable_prefix(repo, 4000)
            baseline, _ = pack_coder_prompt(repo, order, lessons, 4000)
            self.assertTrue(baseline.startswith(prefix))
            self.assertIn("Obsolete legacy migration tip", baseline)

            ledger = AttentionLedger(half_life=6.0)
            for t in (5, 11, 17, 23):
                ledger.touch("L-ACTIVE", turn=t)
            ledger.touch("L-STALE", turn=1)
            ledger.current_turn = 24

            decayed_prompt, _ = pack_coder_prompt(
                repo,
                order,
                lessons,
                4000,
                attention_ledger=ledger,
                current_turn=24,
                decay_threshold=0.20,
            )
            self.assertTrue(decayed_prompt.startswith(prefix))
            self.assertIn("Always check return code", decayed_prompt)
            self.assertNotIn("Obsolete legacy migration tip", decayed_prompt)


class DecayWorkflowAndDemoTests(unittest.TestCase):
    def test_demo_decay_proves_win(self) -> None:
        result = demo_decay()
        self.assertEqual(result["lane"], "rattle-decay")
        self.assertEqual(result["verdict"], "win")
        self.assertGreaterEqual(result["token_savings_pct"], 40.0)
        self.assertLess(result["decay_tokens"], result["naive_tokens"])
        self.assertGreaterEqual(result["decay_recall_accuracy"], result["naive_recall_accuracy"])
        self.assertEqual(result["decay_recall_accuracy"], 1.0)
        self.assertEqual(result["frequent_retained"], result["frequent_total"])
        self.assertEqual(result["stale_evicted"], result["stale_total"])
        self.assertGreater(result["stale_evicted"], 0)
        self.assertTrue(result["receipt_verified"])
        self.assertTrue(result["tamper_detected"])
        self.assertTrue(result["contract_guard_passed"])
        self.assertLess(result["median_recall_latency_ms"], 10.0)

        ok, errs = verify_decay_receipt(result["receipt"])
        self.assertTrue(ok, errs)

    def test_inspect_and_prune_decay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            empty_info = inspect_decay(repo)
            self.assertFalse(empty_info["exists"])
            self.assertEqual(empty_info["total_entries"], 0)
            self.assertTrue(empty_info["receipt_verified"])

            empty_prune = prune_decay(repo)
            self.assertFalse(empty_prune["exists"])
            self.assertEqual(empty_prune["evicted_count"], 0)

            ledger = AttentionLedger(half_life=6.0)
            for t in (4, 10, 16, 22):
                ledger.touch("active/topic", turn=t)
            ledger.touch("stale/topic", turn=1)
            ledger.touch("pinned/topic", turn=1, pinned=True)
            ledger.current_turn = 24
            ledger.save(repo / ATTENTION_LEDGER_RELPATH)

            info = inspect_decay(repo, half_life=6.0, threshold=0.20)
            self.assertTrue(info["exists"])
            self.assertEqual(info["total_entries"], 3)
            self.assertEqual(info["stale_keys"], ["stale/topic"])
            self.assertTrue(info["receipt_verified"])

            dry = prune_decay(repo, threshold=0.20, dry_run=True)
            self.assertEqual(dry["evicted_keys"], ["stale/topic"])
            self.assertEqual(dry["remaining_count"], 2)
            self.assertEqual(len(AttentionLedger.load(repo / ATTENTION_LEDGER_RELPATH)), 3)

            real = prune_decay(repo, threshold=0.20, dry_run=False)
            self.assertEqual(real["evicted_keys"], ["stale/topic"])
            self.assertEqual(real["remaining_count"], 2)
            self.assertTrue(real["receipt_verified"])
            reloaded = AttentionLedger.load(repo / ATTENTION_LEDGER_RELPATH)
            self.assertNotIn("stale/topic", reloaded)
            self.assertIn("active/topic", reloaded)
            self.assertIn("pinned/topic", reloaded)

    def test_evaluate_decay_budget_entrypoint(self) -> None:
        empty = evaluate_decay_budget([])
        self.assertEqual(empty["verdict"], "rejected")
        self.assertTrue(empty["receipt_verified"])

        items = [
            {"key": "sys", "text": "System invariants " * 15, "last_turn": 1, "access_count": 1, "pinned": True},
            {"key": "hot", "text": "Active auth rotation " * 25, "last_turn": 19, "access_count": 6},
            {"key": "old", "text": "Stale brainstorming " * 60, "last_turn": 1, "access_count": 1},
        ]
        res = evaluate_decay_budget(
            items,
            max_tokens=1000,
            current_turn=20,
            half_life=6.0,
            threshold=0.20,
            signing_key="test-key",
        )
        self.assertEqual(res["verdict"], "win")
        self.assertIn("sys", res["kept_keys"])
        self.assertIn("hot", res["kept_keys"])
        self.assertEqual(res["evicted_keys"], ["old"])
        self.assertGreater(res["tokens_saved"], 0)
        self.assertTrue(res["receipt_verified"])
        ok, errs = verify_decay_receipt(res["receipt"], key="test-key")
        self.assertTrue(ok, errs)

    def test_scaffold_and_rattle_contract_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            written = scaffold_decay(repo)
            self.assertEqual(len(written), 3)
            # Second call is idempotent
            self.assertEqual(scaffold_decay(repo), [])

            rt = (repo / "rattle-decay" / "src" / "lib.rt").read_text(encoding="utf-8")
            self.assertIn("#[total]", rt)
            self.assertIn("ensures", rt)
            self.assertNotIn("unproved", rt)

            gate = check_rattle_contracts(repo)
            self.assertTrue(gate.passed, gate.output_tail)

    def test_verdict_core_mirrors(self) -> None:
        self.assertTrue(
            decay_is_win(
                naive_tokens=1000,
                decay_tokens=400,
                naive_accuracy_bps=10000,
                decay_accuracy_bps=10000,
                frequent_retained=4,
                frequent_total=4,
                stale_evicted=12,
                receipt_verified=True,
                tamper_detected=True,
            )
        )
        # Reject accuracy regression
        self.assertFalse(
            decay_is_win(
                naive_tokens=1000,
                decay_tokens=400,
                naive_accuracy_bps=10000,
                decay_accuracy_bps=9000,
                frequent_retained=4,
                frequent_total=4,
                stale_evicted=12,
                receipt_verified=True,
                tamper_detected=True,
            )
        )
        # Reject no token savings
        self.assertFalse(
            decay_is_win(
                naive_tokens=1000,
                decay_tokens=1000,
                naive_accuracy_bps=10000,
                decay_accuracy_bps=10000,
                frequent_retained=4,
                frequent_total=4,
                stale_evicted=12,
                receipt_verified=True,
                tamper_detected=True,
            )
        )
        # Reject dropped frequent topic
        self.assertFalse(
            decay_is_win(
                naive_tokens=1000,
                decay_tokens=400,
                naive_accuracy_bps=10000,
                decay_accuracy_bps=10000,
                frequent_retained=3,
                frequent_total=4,
                stale_evicted=12,
                receipt_verified=True,
                tamper_detected=True,
            )
        )
        # Reject unverified receipt or missed tamper
        self.assertFalse(
            decay_is_win(
                naive_tokens=1000,
                decay_tokens=400,
                naive_accuracy_bps=10000,
                decay_accuracy_bps=10000,
                frequent_retained=4,
                frequent_total=4,
                stale_evicted=12,
                receipt_verified=False,
                tamper_detected=True,
            )
        )
        self.assertFalse(entry_is_stale(50, 200, pinned=True))
        self.assertTrue(entry_is_stale(50, 200, pinned=False))
        self.assertFalse(entry_is_stale(200, 200, pinned=False))


if __name__ == "__main__":
    unittest.main()
