import sys
import tempfile
import unittest
from pathlib import Path

from software_factory.fastlane import (
    benchmark_commands,
    build_fastlane_receipt,
    demo_fastlane,
    inspect_project,
    plan_fastlane,
    profile_command,
    rattle_source_text,
    scan_repo,
    verify_fastlane_receipt,
)
from software_factory.gates import check_rattle_contracts


class FastlaneTests(unittest.TestCase):
    def test_scan_finds_nested_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slow.py").write_text(
                "def dedupe(names):\n    out = []\n    for n in names:\n"
                "        for m in out:\n            if m == n:\n                break\n"
                "        else:\n            out.append(n)\n    return out\n",
                encoding="utf-8",
            )
            hotspots = scan_repo(root)
            self.assertTrue(hotspots)
            self.assertTrue(any("nested-loop" in f for h in hotspots for f in h.findings))

    def test_benchmark_win_requires_identical_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slow.py").write_text("print(sum(i * i for i in range(1200000)))\n", encoding="utf-8")
            (root / "fast.py").write_text("print(1200000 * 1199999 * 2399999 // 6)\n", encoding="utf-8")
            verdict = benchmark_commands(f"{sys.executable} -S slow.py", f"{sys.executable} -S fast.py", cwd=root, runs=5)
            self.assertEqual(verdict.verdict, "win")
            self.assertTrue(verdict.output_same)
            self.assertGreater(verdict.speedup, 1.10)

    def test_benchmark_rejects_different_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            verdict = benchmark_commands("printf a", "printf b", cwd=root, runs=3)
            self.assertEqual(verdict.verdict, "rejected")
            self.assertFalse(verdict.output_same)

    def test_plan_scaffolds_rattle_contract_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("for i in range(10):\n    for j in range(10):\n        pass\n", encoding="utf-8")
            plan = plan_fastlane(root)
            self.assertTrue((root / "contracts" / "fast-anything.md").is_file())
            self.assertTrue((root / "rattle-fastlane" / "src" / "lib.rt").is_file())
            self.assertEqual(plan["work_order"]["contract"], "contracts/fast-anything.md")
            gate = check_rattle_contracts(root)
            self.assertTrue(gate.passed, gate.output_tail)

    def test_rattle_source_has_no_proof_escapes(self):
        source = rattle_source_text()
        self.assertIn("ensures", source)
        for bad in ("unproved", "axioms", "TODO"):
            self.assertNotIn(bad, source)

    def test_demo_is_a_win(self):
        result = demo_fastlane()
        self.assertEqual(result["verdict"]["verdict"], "win")
        self.assertTrue(result["verdict"]["output_same"])

    def test_nondeterministic_baseline_rejected_and_ignore_regex_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nondet.py").write_text(
                "import time; print('ts=' + str(time.time_ns()), 'val=42')\n",
                encoding="utf-8",
            )
            verdict = benchmark_commands(
                f"{sys.executable} nondet.py",
                f"{sys.executable} nondet.py",
                cwd=root,
                runs=3,
                warmup=0,
            )
            self.assertEqual(verdict.verdict, "rejected")
            self.assertFalse(verdict.deterministic_baseline)
            self.assertFalse(verdict.output_same)

            # Ignoring volatile timestamp makes baseline deterministic
            (root / "slow_ts.py").write_text(
                "import time; s = sum(i * i for i in range(1200000)); print('ts=' + str(time.time_ns()), s)\n",
                encoding="utf-8",
            )
            (root / "fast_ts.py").write_text(
                "import time; print('ts=' + str(time.time_ns()), 1200000 * 1199999 * 2399999 // 6)\n",
                encoding="utf-8",
            )
            v2 = benchmark_commands(
                f"{sys.executable} -S slow_ts.py",
                f"{sys.executable} -S fast_ts.py",
                cwd=root,
                runs=3,
                warmup=0,
                stdout_ignore_regexes=[r"ts=\d+"],
            )
            self.assertTrue(v2.deterministic_baseline)
            self.assertTrue(v2.output_same)
            self.assertEqual(v2.verdict, "win")

    def test_per_command_peak_rss_independent_via_wait4(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Before allocates ~40 MB, after allocates ~1 MB
            (root / "heavy.py").write_text(
                "buf = bytearray(40 * 1024 * 1024)\n"
                "for i in range(0, len(buf), 4096): buf[i] = 1\n"
                "print(len(buf))\n",
                encoding="utf-8",
            )
            (root / "light.py").write_text(
                "print(41943040)\n",
                encoding="utf-8",
            )
            v = benchmark_commands(
                f"{sys.executable} heavy.py",
                f"{sys.executable} light.py",
                cwd=root,
                runs=3,
                warmup=0,
            )
            self.assertGreater(v.before_peak_kb, v.after_peak_kb)
            self.assertIsNotNone(v.memory_ratio)
            self.assertLess(v.memory_ratio, 0.8)

            # Reverse: after allocates ~40 MB -> memory budget exceeded -> rejected
            v_mem_fail = benchmark_commands(
                f"{sys.executable} light.py",
                f"{sys.executable} heavy.py",
                cwd=root,
                runs=3,
                warmup=0,
                max_memory_ratio=1.25,
            )
            self.assertEqual(v_mem_fail.verdict, "rejected")
            self.assertGreater(v_mem_fail.memory_ratio, 1.25)

    def test_check_cmd_passes_and_rejects_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slow.py").write_text("print(sum(i * i for i in range(1200000)))\n", encoding="utf-8")
            (root / "fast.py").write_text("print(1200000 * 1199999 * 2399999 // 6)\n", encoding="utf-8")

            ok_v = benchmark_commands(
                f"{sys.executable} -S slow.py",
                f"{sys.executable} -S fast.py",
                cwd=root,
                runs=3,
                warmup=0,
                check_cmd=f"{sys.executable} -S -c 'assert 1 + 1 == 2'",
            )
            self.assertTrue(ok_v.checks_pass)
            self.assertEqual(ok_v.verdict, "win")

            bad_v = benchmark_commands(
                f"{sys.executable} -S slow.py",
                f"{sys.executable} -S fast.py",
                cwd=root,
                runs=3,
                warmup=0,
                check_cmd=f"{sys.executable} -S -c 'import sys; sys.exit(1)'",
            )
            self.assertFalse(bad_v.checks_pass)
            self.assertEqual(bad_v.verdict, "rejected")
            self.assertTrue(any("check_cmd" in r for r in bad_v.reasons))

    def test_profile_command_inline_and_script(self):
        code = (
            "def work(n):\n"
            "    data = [i * i for i in range(n)]\n"
            "    return sum(data)\n"
            "work(20000)\n"
        )
        prof = profile_command(code, top_n=5)
        self.assertGreater(prof["peak_mem_bytes"], 0)
        self.assertTrue(prof["top_functions"])
        self.assertLessEqual(len(prof["top_functions"]), 5)
        top0 = prof["top_functions"][0]
        for key in ("file::func", "tottime", "cumtime", "calls", "peak_mem_bytes"):
            self.assertIn(key, top0)
        self.assertTrue(any("work" in fn["file::func"] for fn in prof["top_functions"]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "sample.py"
            script.write_text(code, encoding="utf-8")
            prof_file = profile_command("sample.py", cwd=root, top_n=5)
            self.assertTrue(prof_file["is_script"])
            self.assertTrue(any("sample.py::work" in fn["file::func"] for fn in prof_file["top_functions"]))

    def test_inspect_project_discovers_manifests_languages_and_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "demo"\ndependencies = ["pytest"]\n',
                encoding="utf-8",
            )
            (root / "package.json").write_text(
                '{"name": "web", "scripts": {"test": "jest"}, "devDependencies": {"typescript": "^5.0"}}\n',
                encoding="utf-8",
            )
            (root / "Makefile").write_text("all:\n\techo hi\ntest:\n\tpytest\n", encoding="utf-8")
            (root / "Cargo.toml").write_text('[package]\nname = "core"\nversion = "0.1.0"\n', encoding="utf-8")
            (root / "go.mod").write_text("module example.com/svc\n\ngo 1.22\n", encoding="utf-8")

            info = inspect_project(root)
            for manifest in ("pyproject.toml", "package.json", "Makefile", "Cargo.toml", "go.mod"):
                self.assertIn(manifest, info["manifests"])
            for lang in ("python", "javascript", "typescript", "rust", "go"):
                self.assertIn(lang, info["languages"])
            for cmd in ("pytest", "npm test", "make test", "cargo test", "go test ./..."):
                self.assertIn(cmd, info["test_commands"])

    def test_fastlane_receipt_sign_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v = benchmark_commands("printf a", "printf b", cwd=root, runs=3, warmup=0)
            receipt = build_fastlane_receipt(v.to_dict(), signing_key="k-fast-123")
            ok, errs = verify_fastlane_receipt(receipt, signing_key="k-fast-123")
            self.assertTrue(ok, errs)

            bad_key_ok, _ = verify_fastlane_receipt(receipt, signing_key="wrong")
            self.assertFalse(bad_key_ok)

            tampered = dict(receipt)
            tampered["verdict"] = "win"
            tamper_ok, tamper_errs = verify_fastlane_receipt(tampered, signing_key="k-fast-123")
            self.assertFalse(tamper_ok)
            self.assertTrue(any("payload_sha256" in e for e in tamper_errs))


if __name__ == "__main__":
    unittest.main()
