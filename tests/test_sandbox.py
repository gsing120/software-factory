"""Tests for Lane 2: Rattle Sandbox (fast isolated execution, effects contracts, signed receipts)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from software_factory.config import ModelProfile
from software_factory.gates import check_rattle_contracts
from software_factory.runners import RunnerResult
from software_factory.sandbox import (
    EffectsContract,
    ResourceLimits,
    SandboxPolicy,
    SandboxedCommandRunner,
    SandboxedRunnerResult,
    WarmSandboxPool,
    build_sandbox_receipt,
    demo_sandbox,
    detect_isolation_capabilities,
    evaluate_sandbox_verdict,
    run_in_sandbox,
    scaffold_sandbox,
    verify_sandbox_receipt,
)


def _create_git_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hello.txt").write_text("hello baseline\n", encoding="utf-8")
    (repo / "holdout.txt").write_text("sealed-secret-test\n", encoding="utf-8")
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test User",
            "-c",
            "user.email=test@localhost",
            "commit",
            "-q",
            "-m",
            "initial commit",
        ],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    return repo


class TestContractsAndValidation(unittest.TestCase):
    def test_resource_limits_default_and_validation(self) -> None:
        self.assertEqual(ResourceLimits().validate(), [])
        self.assertTrue(ResourceLimits(cpu_seconds=0).validate())
        self.assertTrue(ResourceLimits(memory_mb=-1).validate())
        self.assertTrue(ResourceLimits(max_file_bytes=0).validate())
        self.assertTrue(ResourceLimits(max_open_files=4).validate())
        self.assertTrue(ResourceLimits(wall_timeout_s=0.0).validate())
        self.assertTrue(ResourceLimits(cpu_seconds=True).validate())

    def test_effects_contract_default_deny_validation(self) -> None:
        self.assertEqual(EffectsContract().validate(), [])
        self.assertTrue(EffectsContract(filesystem="root").validate())
        self.assertTrue(EffectsContract(network="internet").validate())
        self.assertTrue(EffectsContract(env_policy="raw").validate())
        self.assertTrue(EffectsContract(filesystem="allowlist", write_allowlist=()).validate())
        self.assertTrue(EffectsContract(filesystem="allowlist", write_allowlist=("../escape.txt",)).validate())
        self.assertTrue(EffectsContract(filesystem="allowlist", write_allowlist=("/etc/passwd",)).validate())
        self.assertTrue(EffectsContract(sealed_files=("../holdout.txt",)).validate())

    def test_invalid_contract_rejected_before_execution(self) -> None:
        res = run_in_sandbox(
            [sys.executable, "-c", "print('should-not-run')"],
            effects=EffectsContract(network="invalid-mode"),
        )
        self.assertEqual(res["verdict"], "rejected")
        self.assertEqual(res["exit_code"], -1)
        self.assertEqual(res["stdout"], "")
        self.assertTrue(res["receipt_verified"])

    def test_evaluate_verdict_mirrors_rattle_core(self) -> None:
        v, r = evaluate_sandbox_verdict(
            exit_code=0,
            timed_out=False,
            effects_violations=[],
            sealed_violations=[],
            secrets_stripped=True,
            receipt_verified=True,
        )
        self.assertEqual(v, "win")
        self.assertEqual(r, [])

        for kwargs in (
            {"exit_code": 1},
            {"timed_out": True},
            {"effects_violations": [{"category": "network"}]},
            {"sealed_violations": ["holdout.txt"]},
            {"secrets_stripped": False},
            {"receipt_verified": False},
        ):
            base = {
                "exit_code": 0,
                "timed_out": False,
                "effects_violations": [],
                "sealed_violations": [],
                "secrets_stripped": True,
                "receipt_verified": True,
            }
            base.update(kwargs)
            verdict, reasons = evaluate_sandbox_verdict(**base)
            self.assertEqual(verdict, "rejected")
            self.assertTrue(reasons)


class TestWorktreeAndFilesystemIsolation(unittest.TestCase):
    def test_git_worktree_isolation_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-test-") as tmp:
            repo = _create_git_repo(Path(tmp))
            res = run_in_sandbox(
                [
                    sys.executable,
                    "-c",
                    (
                        "import pathlib; "
                        "pathlib.Path('new_file.txt').write_text('created\\n', encoding='utf-8'); "
                        "pathlib.Path('hello.txt').write_text('modified\\n', encoding='utf-8'); "
                        "pathlib.Path('src/app.py').unlink(); "
                        "print('done')"
                    ),
                ],
                repo=repo,
                use_worktree=True,
                effects=EffectsContract(filesystem="workspace", network="none", sealed_files=("holdout.txt",)),
            )
            self.assertEqual(res["verdict"], "win", res)
            self.assertEqual(res["isolation"]["workspace_mode"], "git-worktree")
            self.assertTrue(res["isolation"]["cleaned_up"])
            self.assertFalse(Path(res["isolation"]["workspace_path"]).exists())

            # Host repo must be completely untouched
            self.assertFalse((repo / "new_file.txt").exists())
            self.assertEqual((repo / "hello.txt").read_text(encoding="utf-8"), "hello baseline\n")
            self.assertTrue((repo / "src" / "app.py").is_file())

            # Manifest records created, modified, deleted
            self.assertEqual([c["path"] for c in res["fs_effects"]["created"]], ["new_file.txt"])
            self.assertEqual([m["path"] for m in res["fs_effects"]["modified"]], ["hello.txt"])
            self.assertEqual([d["path"] for d in res["fs_effects"]["deleted"]], ["src/app.py"])

            # Git worktree list must have no leftover ephemeral worktrees
            wt_list = subprocess.run(
                ["git", "worktree", "list", "--porcelain"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertEqual(wt_list.count("worktree "), 1)

    def test_ephemeral_snapshot_no_hardlink_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-snap-") as tmp:
            plain = Path(tmp) / "plain"
            plain.mkdir()
            target = plain / "data.txt"
            target.write_text("original", encoding="utf-8")

            res = run_in_sandbox(
                [
                    sys.executable,
                    "-c",
                    "with open('data.txt', 'r+', encoding='utf-8') as fh: fh.write('MUTATED!')",
                ],
                repo=plain,
                use_worktree=False,
            )
            self.assertEqual(res["verdict"], "win", res)
            self.assertEqual(res["isolation"]["workspace_mode"], "ephemeral-snapshot")
            self.assertEqual(target.read_text(encoding="utf-8"), "original")
            self.assertFalse(Path(res["isolation"]["workspace_path"]).exists())

    def test_filesystem_none_blocks_writes_allows_reads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-ro-") as tmp:
            repo = _create_git_repo(Path(tmp))
            ok_read = run_in_sandbox(
                [sys.executable, "-c", "import pathlib; print(pathlib.Path('hello.txt').read_text().strip())"],
                repo=repo,
                effects=EffectsContract(filesystem="none", network="none"),
            )
            self.assertEqual(ok_read["verdict"], "win", ok_read)
            self.assertEqual(ok_read["stdout"].strip(), "hello baseline")

            blocked_write = run_in_sandbox(
                [sys.executable, "-c", "import pathlib; pathlib.Path('nope.txt').write_text('x')"],
                repo=repo,
                effects=EffectsContract(filesystem="none", network="none"),
            )
            self.assertEqual(blocked_write["verdict"], "rejected")
            self.assertTrue(any(v["category"] == "filesystem" for v in blocked_write["effects_violations"]))

    def test_filesystem_escape_and_symlink_escape_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-esc-") as tmp:
            root = Path(tmp).resolve()
            repo = _create_git_repo(root)
            outside = root / "escaped.txt"

            res = run_in_sandbox(
                [sys.executable, "-c", f"open({str(outside)!r}, 'w').write('bad')"],
                repo=repo,
                effects=EffectsContract(filesystem="workspace", network="none"),
            )
            self.assertEqual(res["verdict"], "rejected")
            self.assertFalse(outside.exists())
            self.assertTrue(any(v["category"] == "filesystem" for v in res["effects_violations"]))

            sym_res = run_in_sandbox(
                [sys.executable, "-c", f"import os; os.symlink({str(root)!r}, 'escape_dir')"],
                repo=repo,
                effects=EffectsContract(filesystem="workspace", network="none"),
            )
            self.assertEqual(sym_res["verdict"], "rejected")
            self.assertTrue(any(v["category"] == "filesystem" for v in sym_res["effects_violations"]))

    def test_filesystem_allowlist_and_sealed_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-al-") as tmp:
            repo = _create_git_repo(Path(tmp))
            eff = EffectsContract(
                filesystem="allowlist",
                network="none",
                write_allowlist=("out/*.json",),
                sealed_files=("holdout.txt",),
            )
            ok = run_in_sandbox(
                [
                    sys.executable,
                    "-c",
                    "import pathlib; pathlib.Path('out').mkdir(); pathlib.Path('out/res.json').write_text('{}')",
                ],
                repo=repo,
                effects=EffectsContract(
                    filesystem="allowlist",
                    network="none",
                    write_allowlist=("out", "out/*.json"),
                    sealed_files=("holdout.txt",),
                ),
            )
            self.assertEqual(ok["verdict"], "win", ok)

            denied = run_in_sandbox(
                [sys.executable, "-c", "import pathlib; pathlib.Path('src/app.py').write_text('VALUE = 0')"],
                repo=repo,
                effects=eff,
            )
            self.assertEqual(denied["verdict"], "rejected")
            self.assertTrue(any(v["category"] == "filesystem" for v in denied["effects_violations"]))

            # Sealed file tamper blocked in Python AND caught post-run for non-Python shell
            sealed_py = run_in_sandbox(
                [sys.executable, "-c", "import pathlib; pathlib.Path('holdout.txt').write_text('hacked')"],
                repo=repo,
                effects=EffectsContract(filesystem="workspace", network="none", sealed_files=("holdout.txt",)),
            )
            self.assertEqual(sealed_py["verdict"], "rejected")
            self.assertTrue(any(v["category"] == "sealed" for v in sealed_py["effects_violations"]))

            sealed_sh = run_in_sandbox(
                "echo tampered > holdout.txt",
                repo=repo,
                effects=EffectsContract(filesystem="workspace", network="none", sealed_files=("holdout.txt",)),
            )
            self.assertEqual(sealed_sh["verdict"], "rejected")
            self.assertEqual(sealed_sh["sealed_violations"], ["holdout.txt"])


class TestNetworkAndEnvEnforcement(unittest.TestCase):
    def test_network_none_blocks_socket_urllib_and_caught_attempts(self) -> None:
        for snippet in (
            "import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)",
            "import urllib.request; urllib.request.urlopen('http://1.1.1.1/', timeout=2)",
            "import socket; s = socket.socket(); s.bind(('0.0.0.0', 0))",
            # Even if script swallows PermissionError and exits 0, violation log rejects run
            "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=2)\nexcept PermissionError:\n    print('caught')",
        ):
            res = run_in_sandbox(
                [sys.executable, "-c", snippet],
                effects=EffectsContract(filesystem="none", network="none"),
            )
            self.assertEqual(res["verdict"], "rejected", f"Expected rejection for: {snippet}")
            self.assertTrue(any(v["category"] == "network" for v in res["effects_violations"]), res)

    def test_network_localhost_allows_loopback_denies_external(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def _serve_once() -> None:
            try:
                conn, _ = server.accept()
                conn.sendall(b"pong")
                conn.close()
            finally:
                server.close()

        thread = threading.Thread(target=_serve_once, daemon=True)
        thread.start()

        ok = run_in_sandbox(
            [
                sys.executable,
                "-c",
                f"import socket; s = socket.create_connection(('127.0.0.1', {port}), timeout=2); print(s.recv(16).decode()); s.close()",
            ],
            effects=EffectsContract(filesystem="none", network="localhost"),
            use_netns=False,
        )
        thread.join(timeout=3.0)
        self.assertEqual(ok["verdict"], "win", ok)
        self.assertEqual(ok["stdout"].strip(), "pong")

        denied = run_in_sandbox(
            [sys.executable, "-c", "import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)"],
            effects=EffectsContract(filesystem="none", network="localhost"),
            use_netns=False,
        )
        self.assertEqual(denied["verdict"], "rejected")
        self.assertTrue(any(v["category"] == "network" for v in denied["effects_violations"]))

    def test_secret_and_proxy_env_stripping(self) -> None:
        dirty_env = dict(os.environ)
        dirty_env.update(
            {
                "GH_TOKEN": "ghp_secret_value",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_value",
                "CUSTOM_PASSWORD": "pw_secret_value",
                "SF_RECEIPT_KEY": "signing_secret_value",
                "HTTP_PROXY": "http://proxy.invalid:8080",
                "SAFE_NON_SECRET_VAR": "visible_value",
            }
        )
        res = run_in_sandbox(
            [
                sys.executable,
                "-c",
                "import json, os; print(json.dumps({k: os.environ.get(k) for k in ['GH_TOKEN', 'AWS_SECRET_ACCESS_KEY', 'CUSTOM_PASSWORD', 'SF_RECEIPT_KEY', 'HTTP_PROXY', 'SAFE_NON_SECRET_VAR']}))",
            ],
            env=dirty_env,
            effects=EffectsContract(filesystem="none", network="none", env_policy="sanitized"),
        )
        self.assertEqual(res["verdict"], "win", res)
        self.assertTrue(res["secrets_stripped"])
        seen = json.loads(res["stdout"])
        self.assertIsNone(seen["GH_TOKEN"])
        self.assertIsNone(seen["AWS_SECRET_ACCESS_KEY"])
        self.assertIsNone(seen["CUSTOM_PASSWORD"])
        self.assertIsNone(seen["SF_RECEIPT_KEY"])
        self.assertIsNone(seen["HTTP_PROXY"])
        self.assertEqual(seen["SAFE_NON_SECRET_VAR"], "visible_value")

        minimal = run_in_sandbox(
            [sys.executable, "-c", "import os; print(os.environ.get('SAFE_NON_SECRET_VAR', 'MISSING'))"],
            env=dirty_env,
            effects=EffectsContract(filesystem="none", network="none", env_policy="minimal"),
        )
        self.assertEqual(minimal["verdict"], "win", minimal)
        self.assertEqual(minimal["stdout"].strip(), "MISSING")


class TestResourceLimitsAndTimeouts(unittest.TestCase):
    def test_wall_timeout_kills_process_group(self) -> None:
        res = run_in_sandbox(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            limits=ResourceLimits(wall_timeout_s=0.4, cpu_seconds=5),
            effects=EffectsContract(filesystem="none", network="none"),
        )
        self.assertEqual(res["verdict"], "rejected")
        self.assertTrue(res["timed_out"])
        self.assertEqual(res["exit_code"], 124)

    def test_memory_and_fsize_rlimits_enforced(self) -> None:
        caps = detect_isolation_capabilities()
        if not caps["rlimit"]:
            self.skipTest("rlimit unavailable on this platform")

        mem_res = run_in_sandbox(
            [sys.executable, "-c", "buf = bytearray(128 * 1024 * 1024); print(len(buf))"],
            limits=ResourceLimits(memory_mb=64, cpu_seconds=5, wall_timeout_s=5.0),
            effects=EffectsContract(filesystem="none", network="none"),
        )
        self.assertEqual(mem_res["verdict"], "rejected")
        self.assertNotEqual(mem_res["exit_code"], 0)
        self.assertIn("MemoryError", mem_res["stderr"])

        fsize_res = run_in_sandbox(
            [sys.executable, "-c", "open('big.bin', 'wb').write(b'x' * (2 * 1024 * 1024))"],
            limits=ResourceLimits(max_file_bytes=64 * 1024, cpu_seconds=5, wall_timeout_s=5.0),
            effects=EffectsContract(filesystem="workspace", network="none"),
        )
        self.assertEqual(fsize_res["verdict"], "rejected")
        self.assertNotEqual(fsize_res["exit_code"], 0)


class TestReceiptsWarmPoolAndRunner(unittest.TestCase):
    def test_receipt_hmac_and_tamper_detection(self) -> None:
        receipt = build_sandbox_receipt({"run_id": "r1", "verdict": "win", "exit_code": 0}, signing_key="secret-k")
        ok, errs = verify_sandbox_receipt(receipt, signing_key="secret-k")
        self.assertTrue(ok, errs)

        bad_key_ok, _ = verify_sandbox_receipt(receipt, signing_key="wrong-k")
        self.assertFalse(bad_key_ok)

        tampered = json.loads(json.dumps(receipt))
        tampered["payload"]["exit_code"] = 7
        tampered_ok, _ = verify_sandbox_receipt(tampered, signing_key="secret-k")
        self.assertFalse(tampered_ok)

    def test_warm_sandbox_pool_isolation_effects_and_timeout_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-warm-outside-") as outside_dir:
            outside_file = Path(outside_dir) / "escape.txt"
            with WarmSandboxPool(
                limits=ResourceLimits(cpu_seconds=10, memory_mb=512, wall_timeout_s=3.0),
                effects=EffectsContract(filesystem="workspace", network="none", sealed_files=("sealed.txt",)),
                receipt_key="warm-key",
            ) as pool:
                pool_root = pool._pool_root

                # Task 1 writes file inside its isolated workspace
                r1 = pool.run_python(
                    "import pathlib; pathlib.Path('only_in_t1.txt').write_text('t1'); print('t1-ok')",
                    seed_files={"sealed.txt": "keep"},
                )
                self.assertEqual(r1["verdict"], "win", r1)
                self.assertEqual(r1["stdout"].strip(), "t1-ok")
                self.assertTrue(r1["receipt_verified"])

                # Task 2 must not see Task 1's file
                r2 = pool.run_python("import pathlib; print(pathlib.Path('only_in_t1.txt').exists())")
                self.assertEqual(r2["verdict"], "win", r2)
                self.assertEqual(r2["stdout"].strip(), "False")

                # Network blocked inside warm worker
                r_net = pool.run_python("import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)")
                self.assertEqual(r_net["verdict"], "rejected")
                self.assertTrue(any(v["category"] == "network" for v in r_net["effects_violations"]))

                # FS escape blocked inside warm worker
                r_esc = pool.run_python(f"open({str(outside_file)!r}, 'w').write('nope')")
                self.assertEqual(r_esc["verdict"], "rejected")
                self.assertFalse(outside_file.exists())

                # Sealed file mutation blocked inside warm worker
                r_seal = pool.run_python(
                    "import pathlib; pathlib.Path('sealed.txt').write_text('tampered')",
                    seed_files={"sealed.txt": "keep"},
                )
                self.assertEqual(r_seal["verdict"], "rejected")
                self.assertTrue(any(v["category"] == "sealed" for v in r_seal["effects_violations"]))

                # Timeout kills worker cleanly and next call respawns and passes
                r_to = pool.run_python("import time; time.sleep(5)", timeout_s=0.3)
                self.assertEqual(r_to["verdict"], "rejected")
                self.assertTrue(r_to["timed_out"])

                r_after = pool.run_python("print('recovered')")
                self.assertEqual(r_after["verdict"], "win", r_after)
                self.assertEqual(r_after["stdout"].strip(), "recovered")

            # Pool temp root must be cleaned up on close
            self.assertFalse(pool_root.exists())

    def test_sandboxed_command_runner_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-runner-test-") as tmp:
            repo = _create_git_repo(Path(tmp))
            profile = ModelProfile(
                tier="coder",
                model_id="gemini-helium-medium",
                effort="medium",
            )
            runner = SandboxedCommandRunner(
                f"{sys.executable} -c \"import json, sys; print(json.dumps(dict(echo=sys.stdin.read().strip(), model='{{model}}')))\"",
                effects=EffectsContract(filesystem="workspace", network="none"),
                receipt_key="runner-key",
            )
            meta: dict[str, object] = {"role": "coder", "order_id": "WO-1"}
            res = runner.run("hello prompt", repo, profile, timeout_s=15, metadata=meta)
            self.assertIsInstance(res, RunnerResult)
            self.assertIsInstance(res, SandboxedRunnerResult)
            self.assertTrue(res.ok, res)
            self.assertEqual(res.sandbox_verdict, "win")
            self.assertEqual(res.parsed_json, {"echo": "hello prompt", "model": "gemini-helium-medium"})
            self.assertIsNotNone(runner.last_receipt)
            ok, errs = verify_sandbox_receipt(res.sandbox_receipt, signing_key="runner-key")
            self.assertTrue(ok, errs)
            self.assertEqual(meta["sandbox_verdict"], "win")

    def test_scaffold_contract_guard_and_demo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-scaf-test-") as tmp:
            root = Path(tmp)
            written = scaffold_sandbox(root)
            self.assertEqual(len(written), 3)
            # Second call is idempotent
            self.assertEqual(scaffold_sandbox(root), [])
            guard = check_rattle_contracts(root)
            self.assertTrue(guard.passed, guard.output_tail)

        # Repo-level contract guard passes with our checked-in contract & .rt
        repo_root = Path(__file__).resolve().parent.parent
        repo_guard = check_rattle_contracts(repo_root)
        self.assertTrue(repo_guard.passed, repo_guard.output_tail)

        # Demo passes with real speedup and all isolation proofs
        demo = demo_sandbox(rounds=5)
        self.assertEqual(demo["verdict"], "win", demo)
        self.assertGreaterEqual(demo["timing"]["speedup"], 2.0)
        self.assertTrue(demo["timing"]["outputs_match"])
        for key in (
            "allowed_workspace_run",
            "host_repo_untouched",
            "artifact_hash_in_receipt",
            "network_blocked",
            "fs_escape_blocked",
            "secrets_stripped",
            "warm_pool_all_wins",
            "receipt_verified",
            "tamper_detected",
            "contract_guard_passed",
        ):
            self.assertTrue(demo["isolation_proofs"][key], f"demo isolation check failed: {key}")


class TestAuditHardeningAndWarmModuleIsolation(unittest.TestCase):
    def test_audit_hook_blocks_subprocess_and_exec_when_disallowed(self) -> None:
        self.assertIs(SandboxPolicy, EffectsContract)
        # Default under network='none' blocks subprocess/exec in cold sandbox
        for snippet in (
            "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'print(1)'])",
            "import os; os.system('true')",
            "import os; os.posix_spawn('/bin/true', ['true'], os.environ)",
            "import os; os.execv('/bin/true', ['true'])",
        ):
            res = run_in_sandbox(
                [sys.executable, "-c", snippet],
                effects=SandboxPolicy(filesystem="none", network="none"),
            )
            self.assertEqual(res["verdict"], "rejected", f"Expected rejection for: {snippet}")
            self.assertTrue(
                any(v["category"] == "process" for v in res["effects_violations"]),
                f"Expected process violation for {snippet}, got: {res['effects_violations']}",
            )

        # Explicit allow_subprocess=False blocks even when network='allow'
        res_explicit_deny = run_in_sandbox(
            [sys.executable, "-c", "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'pass'])"],
            effects=SandboxPolicy(filesystem="none", network="allow", allow_subprocess=False),
        )
        self.assertEqual(res_explicit_deny["verdict"], "rejected")
        self.assertTrue(any(v["category"] == "process" for v in res_explicit_deny["effects_violations"]))

        # Explicit allow_subprocess=True permits subprocess execution
        res_allow = run_in_sandbox(
            [
                sys.executable,
                "-c",
                "import subprocess, sys; p = subprocess.run([sys.executable, '-c', 'print(42)'], capture_output=True, text=True); print(p.stdout.strip())",
            ],
            effects=SandboxPolicy(filesystem="none", network="none", allow_subprocess=True),
        )
        self.assertEqual(res_allow["verdict"], "win", res_allow)
        self.assertEqual(res_allow["stdout"].strip(), "42")

        # WarmSandboxPool enforces subprocess/exec blocking as well
        with WarmSandboxPool(
            effects=SandboxPolicy(filesystem="workspace", network="none"),
        ) as pool:
            for snippet in (
                "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'print(1)'])",
                "import os; os.system('true')",
                "import os; os.posix_spawn('/bin/true', ['true'], os.environ)",
                "import os; os.execv('/bin/true', ['true'])",
            ):
                wres = pool.run_python(snippet)
                self.assertEqual(wres["verdict"], "rejected", f"Warm pool failed to block: {snippet}")
                self.assertTrue(
                    any(v["category"] == "process" for v in wres["effects_violations"]),
                    wres,
                )

    def test_restrict_reads_blocks_sensitive_and_outside_host_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sf-sbx-rread-") as tmp:
            root = Path(tmp).resolve()
            repo = _create_git_repo(root)
            outside_secret = root / "host_secret.txt"
            outside_secret.write_text("top-secret-host-data\n", encoding="utf-8")
            fake_ssh = root / ".ssh"
            fake_ssh.mkdir()
            ssh_key = fake_ssh / "id_rsa"
            ssh_key.write_text("PRIVATE-KEY-DATA\n", encoding="utf-8")

            policy = SandboxPolicy(filesystem="none", network="none", restrict_reads=True)

            # Reading inside workspace + stdlib imports succeeds
            ok_res = run_in_sandbox(
                [sys.executable, "-c", "import json, pathlib; print(json.dumps(pathlib.Path('hello.txt').read_text().strip()))"],
                repo=repo,
                effects=policy,
            )
            self.assertEqual(ok_res["verdict"], "win", ok_res)
            self.assertEqual(json.loads(ok_res["stdout"]), "hello baseline")

            # Sensitive paths and host paths outside sandbox root are blocked
            for forbidden in ("/etc/shadow", str(ssh_key), str(outside_secret)):
                bad = run_in_sandbox(
                    [sys.executable, "-c", f"open({forbidden!r}, 'r').read()"],
                    repo=repo,
                    effects=policy,
                )
                self.assertEqual(bad["verdict"], "rejected", f"Expected read denial for {forbidden}")
                self.assertTrue(
                    any(v["category"] == "filesystem" for v in bad["effects_violations"]),
                    bad,
                )

            # WarmSandboxPool also enforces restrict_reads
            with WarmSandboxPool(effects=SandboxPolicy(filesystem="workspace", network="none", restrict_reads=True)) as pool:
                w_ok = pool.run_python(
                    "import pathlib; print(pathlib.Path('data.txt').read_text().strip())",
                    seed_files={"data.txt": "inside-ok"},
                )
                self.assertEqual(w_ok["verdict"], "win", w_ok)
                self.assertEqual(w_ok["stdout"].strip(), "inside-ok")

                for forbidden in ("/etc/shadow", str(ssh_key), str(outside_secret)):
                    w_bad = pool.run_python(f"open({forbidden!r}, 'r').read()")
                    self.assertEqual(w_bad["verdict"], "rejected", f"Warm pool failed to block read: {forbidden}")
                    self.assertTrue(
                        any(v["category"] == "filesystem" for v in w_bad["effects_violations"]),
                        w_bad,
                    )

    def test_warm_sandbox_pool_module_isolation_prevents_state_leak(self) -> None:
        with WarmSandboxPool(
            effects=SandboxPolicy(filesystem="workspace", network="none"),
        ) as pool:
            # Task 1 imports a local module and mutates its global state
            r1 = pool.run_python(
                "import temp_state_mod; temp_state_mod.VALUE = 'MUTATED'; print(temp_state_mod.VALUE)",
                seed_files={"temp_state_mod.py": "VALUE = 'task1'\n"},
            )
            self.assertEqual(r1["verdict"], "win", r1)
            self.assertEqual(r1["stdout"].strip(), "MUTATED")

            # Task 2 has no temp_state_mod.py; it MUST NOT see Task 1's cached sys.modules entry
            r2 = pool.run_python(
                "import sys\nprint('temp_state_mod' in sys.modules)\n"
                "try:\n    import temp_state_mod\n    print('LEAKED:' + temp_state_mod.VALUE)\n"
                "except ModuleNotFoundError:\n    print('ISOLATED')\n"
            )
            self.assertEqual(r2["verdict"], "win", r2)
            self.assertEqual(r2["stdout"].strip().splitlines(), ["False", "ISOLATED"])

            # Task 3 seeds its own temp_state_mod.py and sees fresh Task 3 state
            r3 = pool.run_python(
                "import temp_state_mod; print(temp_state_mod.VALUE)",
                seed_files={"temp_state_mod.py": "VALUE = 'task3-fresh'\n"},
            )
            self.assertEqual(r3["verdict"], "win", r3)
            self.assertEqual(r3["stdout"].strip(), "task3-fresh")


if __name__ == "__main__":
    unittest.main()
