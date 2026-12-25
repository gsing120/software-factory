"""Fast deterministic tests for benchmarks/factory_brakes_bench.py & fastlane/bench contracts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from software_factory.bench import bench_markdown
from software_factory.fastlane import (
    benchmark_commands,
    build_fastlane_receipt,
    check_diff_scope,
    fast_doctor,
    inspect_project,
    profile_command,
    verify_fastlane_receipt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class CoreBrakesBenchmarkTests(unittest.TestCase):
    def test_core_brakes_bench_check_and_gate_passes_fast(self) -> None:
        bench_script = REPO_ROOT / "benchmarks" / "factory_brakes_bench.py"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(bench_script), "--check", "--gate", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertLess(elapsed, 8.0)
        data = json.loads(proc.stdout)
        self.assertTrue(data["deterministic"])
        self.assertTrue(data["gate_ok"])
        self.assertGreaterEqual(data["total"], 12)
        self.assertEqual(data["passed"], data["total"])
        self.assertEqual(len(data["deterministic_sha256"]), 64)

    def test_bench_markdown_rendering_without_heavy_runs(self) -> None:
        synthetic = {
            "passed": 2,
            "tasks": 2,
            "pass_rate": 1.0,
            "recall_median_ms": 0.42,
            "recall_corpus_chunks": 120,
            "fastlane_speedup": 4.5,
            "speed_proofs": [
                {
                    "name": "recall-warm",
                    "baseline": "cold build",
                    "naive_ms": 10.0,
                    "rattle_ms": 0.5,
                    "speedup": 20.0,
                    "output_equivalent": True,
                }
            ],
            "speedup_geomean": 20.0,
            "speedup_peak": 20.0,
            "accuracy_proof": {
                "hostile_cases": 2,
                "clean_cases": 1,
                "rattle": {"tp": 2, "fn": 0, "fp": 0, "tn": 1, "catch_rate": 1.0, "precision": 1.0, "f1": 1.0, "false_positive_rate": 0.0},
                "naive_baseline": {"tp": 0, "fn": 2, "fp": 0, "tn": 1, "catch_rate": 0.0},
            },
            "results": [
                {"name": "t1", "passed": True, "detail": "ok", "ms": 0.4},
                {"name": "t2", "passed": True, "detail": "ok", "ms": 0.5},
            ],
            "honest_limits": "Deterministic synthetic benchmark test only.",
        }
        md = bench_markdown(synthetic)
        self.assertIn("FactoryBench: published numbers", md)
        self.assertIn("2/2 (100%)", md)
        self.assertIn("recall-warm", md)
        self.assertIn("Deterministic synthetic benchmark test only.", md)


class FastlaneEdgeTests(unittest.TestCase):
    def test_benchmark_commands_check_cmd_failure_and_ignore_regex(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ts.py").write_text("import time; print(f'ts={time.time_ns()} val=7')\n", encoding="utf-8")
            verdict = benchmark_commands(
                f"{sys.executable} -S ts.py",
                f"{sys.executable} -S ts.py",
                cwd=root,
                runs=3,
                warmup=0,
                min_speedup=100.0,
                stdout_ignore_regexes=[r"ts=\d+\s*"],
            )
            self.assertTrue(verdict.deterministic_baseline)
            self.assertTrue(verdict.output_same)
            self.assertEqual(verdict.verdict, "inconclusive")  # min_speedup=100x impossible for identical script

            # Failing check_cmd forces rejected even on fast candidate
            verdict_chk = benchmark_commands(
                f"{sys.executable} -S -c 'print(1)'",
                f"{sys.executable} -S -c 'print(1)'",
                cwd=root,
                runs=3,
                warmup=0,
                check_cmd=f"{sys.executable} -S -c 'raise SystemExit(1)'",
            )
            self.assertEqual(verdict_chk.verdict, "rejected")
            self.assertFalse(verdict_chk.checks_pass)

    def test_profile_inspect_doctor_and_diff_scope(self) -> None:
        doc = fast_doctor()
        self.assertEqual(doc["verdict"], "win")
        self.assertTrue(doc["profilers"]["cProfile"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text("[package]\nname = 'demo'\n", encoding="utf-8")
            (root / "Makefile").write_text("test:\n\techo ok\n", encoding="utf-8")
            info = inspect_project(root)
            self.assertIn("Cargo.toml", info["manifests"])
            self.assertIn("Makefile", info["manifests"])
            self.assertIn("cargo test", info["test_commands"])
            self.assertIn("make test", info["test_commands"])

            prof = profile_command("print(sum(i * i for i in range(500)))", cwd=root, top_n=3)
            self.assertGreaterEqual(prof["peak_mem_bytes"], 0)
            self.assertTrue(prof["top_functions"])

        ok_scope = check_diff_scope(["src/*.py"], changed_files=["src/hot.py"])
        self.assertEqual(ok_scope["verdict"], "win")
        bad_scope = check_diff_scope(["src/*.py"], changed_files=["src/hot.py", "tests/test_hot.py"])
        self.assertEqual(bad_scope["verdict"], "rejected")
        empty_scope = check_diff_scope(["src/*.py"], changed_files=[])
        self.assertEqual(empty_scope["verdict"], "inconclusive")

        rec = build_fastlane_receipt({"verdict": "win", "speedup": 2.0}, signing_key="k")
        self.assertTrue(verify_fastlane_receipt(rec, signing_key="k")[0])


if __name__ == "__main__":
    unittest.main()
