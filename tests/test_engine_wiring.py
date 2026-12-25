"""Tests for Cycle 3: Content-addressed gate cache, AttentionLedger engine wiring, and sandboxed gates."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from software_factory.action_cache import ActionCache
from software_factory.config import FactoryConfig, GateConfig
from software_factory.decay import AttentionLedger
from software_factory.engine import FactoryEngine
from software_factory.gate_cache import gate_cache_key, run_gate_cached
from software_factory.gates import run_all_gates, run_gate
from software_factory.ledger import FactoryLedger
from software_factory.models import FactoryState, GateResult, WorkOrder
from software_factory.runners import MockRunner


def _init_small_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "AGENTS.md").write_text("# AGENTS\nKeep code clean.\n", encoding="utf-8")
    (path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(path), check=True, capture_output=True)


class GateCacheTests(unittest.TestCase):
    def test_gate_cache_hit_invalidation_toctou_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wt = root / "wt"
            wt.mkdir()
            (wt / "mod.py").write_text("VAL = 1\n", encoding="utf-8")
            cache_dir = root / "cache"
            counter = root / "runs.txt"

            cmd = (
                f"python3 -B -c \"from pathlib import Path; "
                f"p=Path({str(counter)!r}); "
                f"p.write_text(str(int(p.read_text())+1 if p.exists() else 1)); "
                f"import mod; assert mod.VAL == 1\""
            )
            stats: dict[str, int] = {}

            # 1. Cold miss executes command and stores result
            res1, hit1 = run_gate_cached(
                "acceptance", cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=stats
            )
            self.assertTrue(res1.passed)
            self.assertFalse(hit1)
            self.assertEqual(counter.read_text(), "1")

            # 2. Warm hit skips subprocess completely
            res2, hit2 = run_gate_cached(
                "acceptance", cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=stats
            )
            self.assertTrue(res2.passed)
            self.assertTrue(hit2)
            self.assertEqual(counter.read_text(), "1")
            self.assertEqual(stats.get("hits"), 1)

            # 3. Corrupting cached bytes triggers auto-eviction and re-execution
            key, _ = gate_cache_key(wt, "acceptance", cmd)
            bin_path = cache_dir / key[:2] / f"{key}.bin"
            bin_path.write_bytes(b"corrupted-payload")
            res3, hit3 = run_gate_cached(
                "acceptance", cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=stats
            )
            self.assertTrue(res3.passed)
            self.assertFalse(hit3)
            self.assertEqual(counter.read_text(), "2")

            # 4. Modifying 1 byte invalidates cache key; failing gate is NEVER cached
            (wt / "mod.py").write_text("VAL = 2\n", encoding="utf-8")
            res4, hit4 = run_gate_cached(
                "acceptance", cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=stats
            )
            self.assertFalse(res4.passed)
            self.assertFalse(hit4)
            res5, hit5 = run_gate_cached(
                "acceptance", cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=stats
            )
            self.assertFalse(res5.passed)
            self.assertFalse(hit5)

            # 5. TOCTOU guard: command that mutates worktree is NOT cached
            mut_cmd = "python3 -c \"from pathlib import Path; Path('side_effect.txt').write_text('x')\""
            mut_stats: dict[str, int] = {}
            res_m, hit_m = run_gate_cached(
                "acceptance", mut_cmd, wt, cache_dir=cache_dir, runner_fn=run_gate, cache_stats_out=mut_stats
            )
            self.assertTrue(res_m.passed)
            self.assertFalse(hit_m)
            self.assertEqual(mut_stats.get("toctou_skipped"), 1)


class GateCacheSoundnessTests(unittest.TestCase):
    """A stored pass must never stand in for a gate that would fail now."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wt = self.root / "wt"
        self.wt.mkdir()

    def gate(self, command: str, name: str = "test", **kwargs: Any) -> tuple[bool, bool]:
        result, hit = run_gate_cached(
            name, command, self.wt, cache_dir=self.root / "cache", runner_fn=run_gate, **kwargs)
        return result.passed, hit

    def test_a_change_under_a_build_directory_is_seen(self) -> None:
        for folder in ("build", "dist", "venv", "node_modules"):
            with self.subTest(folder):
                target = self.wt / folder / "out.txt"
                target.parent.mkdir()
                target.write_text("good", encoding="utf-8")
                command = f"grep -q good {folder}/out.txt"
                self.assertEqual(self.gate(command), (True, False))
                target.write_text("bad", encoding="utf-8")
                self.assertEqual(self.gate(command), (False, False))

    def test_losing_the_executable_bit_is_seen(self) -> None:
        script = self.wt / "run.sh"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)
        self.assertEqual(self.gate("./run.sh"), (True, False))
        script.chmod(0o644)
        self.assertEqual(self.gate("./run.sh"), (False, False))

    def test_the_environment_the_gate_really_gets_is_part_of_the_key(self) -> None:
        with mock.patch.dict(os.environ, {"GATE_MODE": "ok"}):
            self.assertEqual(self.gate('test "$GATE_MODE" = ok'), (True, False))
            self.assertEqual(self.gate('test "$GATE_MODE" = ok'), (True, True))
            os.environ["GATE_MODE"] = "broken"
            self.assertEqual(self.gate('test "$GATE_MODE" = ok'), (False, False))

    def test_a_pass_from_one_policy_is_not_reused_under_another(self) -> None:
        self.assertEqual(self.gate("true", policy="open"), (True, False))
        self.assertEqual(self.gate("true", policy="sandboxed"), (True, False))
        self.assertEqual(self.gate("true", policy="open"), (True, True))

    def test_the_holdout_gate_always_runs(self) -> None:
        for _ in range(2):
            self.assertEqual(self.gate("true", name="holdout"), (True, False))

    def test_a_planted_pass_is_not_served_when_there_is_a_key(self) -> None:
        with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "k"}):
            self.assertEqual(self.gate("true"), (True, False))
            self.assertEqual(self.gate("true"), (True, True))
            key, _ = gate_cache_key(self.wt, "test", "false")
            planted = GateResult(name="test", command="false", exit_code=0, passed=True, duration_s=0.0,
                                 output_tail="", output_sha256="0" * 64)
            ActionCache(self.root / "cache").put(key, json.dumps(planted.to_dict()).encode("utf-8"), metadata={})
            self.assertEqual(self.gate("false"), (False, False))


class SandboxedGateTests(unittest.TestCase):
    def test_sandbox_gate_passes_clean_and_blocks_network_egress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            (wt / "ok.py").write_text("X = 7\n", encoding="utf-8")
            gcfg = GateConfig(
                test_cmd="",
                ban_guard=False,
                diff_weakening_guard=False,
                sandbox_gates=True,
                sandbox_network="none",
                sandbox_filesystem="none",
                sandbox_cpu_seconds=15,
                sandbox_memory_mb=512,
            )

            clean_order = WorkOrder(
                id="WO-SB-OK",
                title="Clean sandboxed check",
                acceptance_cmd='python3 -c "import ok; assert ok.X == 7"',
            )
            ok_pass, res_pass = run_all_gates(wt, gcfg, clean_order)
            self.assertTrue(ok_pass, [r.to_dict() for r in res_pass])

            net_order = WorkOrder(
                id="WO-SB-NET",
                title="Forbidden network egress",
                acceptance_cmd='python3 -c "import socket; s=socket.socket(); s.connect((\'1.1.1.1\', 80))"',
            )
            ok_net, res_net = run_all_gates(wt, gcfg, net_order)
            self.assertFalse(ok_net)
            self.assertTrue(
                any("SANDBOX" in r.output_tail or "network" in r.output_tail.lower() or r.exit_code != 0 for r in res_net),
                [r.to_dict() for r in res_net],
            )


class EngineDecayAndCacheWiringTests(unittest.TestCase):
    def test_engine_persists_attention_ledger_and_caches_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_small_repo(repo)

            # Pre-seed a stale lesson and stale attention topic at turn 0
            ledger = FactoryLedger(repo / ".factory")
            stale_lesson = ledger.record_lesson(
                signature="stale-topic-old",
                file_globs=["*"],
                lesson_text="STALE_DECAY_SENTINEL_DO_NOT_INJECT",
            )
            attn_path = repo / ".factory" / "attention.json"
            attn = AttentionLedger(half_life=2.0, current_turn=25)
            attn.touch(f"lesson:{stale_lesson.id}", turn=0)
            attn.touch("legacy_spike.py", turn=0)
            attn.save(attn_path)

            cfg = FactoryConfig(mode="light", runner="mock", base_branch="main", decay_context=True)
            cfg.gates.test_cmd = ""
            cfg.gates.gate_cache = True

            def coder(meta: dict, wt: Path, profile, prompt: str) -> tuple[bool, str]:
                (wt / "calc.py").write_text("def add(a, b): return a + b + 0\n", encoding="utf-8")
                return True, "updated"

            state = FactoryState(
                run_id="wire-1",
                repo_root=str(repo),
                base_branch="main",
                mode="light",
                orders=[
                    WorkOrder(
                        id="WO-1",
                        title="Check add",
                        scope_files=["calc.py"],
                        acceptance_cmd='python3 -c "from calc import add; assert add(2, 3) == 5"',
                    )
                ],
            )
            runner = MockRunner(coder_handler=coder)
            final = FactoryEngine(repo, cfg, runner, ledger=ledger).run(state=state)
            self.assertEqual(final.status, "completed")

            # Attention ledger advanced, pinned AGENTS.md, touched calc.py and order:WO-1
            loaded = AttentionLedger.load(attn_path)
            self.assertGreater(loaded.current_turn, 25)
            self.assertIn("calc.py", loaded)
            self.assertIn("order:WO-1", loaded)
            self.assertTrue(loaded.entries["AGENTS.md"].pinned)

            # Gate cache persisted passing acceptance gate and logged telemetry event
            events = [e["event"] for e in ledger.load_events()]
            self.assertIn("gate_cache_stats", events)
            self.assertTrue((repo / ".factory" / "gate-cache").is_dir())


if __name__ == "__main__":
    unittest.main()
