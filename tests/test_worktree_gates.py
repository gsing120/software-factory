from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory.config import GateConfig
from software_factory.gates import (
    build_receipt,
    run_all_gates,
    snapshot_files,
    verify_receipt_data,
)
from software_factory.models import AttemptRecord, ReviewVerdict, TokenUsage, WorkOrder
from software_factory.worktree import WorktreeManager, sanitized_env


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(path), check=True, capture_output=True)
    (path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (path / "holdout_test.py").write_text("assert True\n", encoding="utf-8")
    (path / ".gitignore").write_text(".factory/\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(path), check=True, capture_output=True)


class WorktreeAndGatesTests(unittest.TestCase):
    def test_rule_of_two_env_sanitization(self) -> None:
        dirty = {
            "PATH": "/usr/bin",
            "HOME": "/tmp",
            "GH_TOKEN": "secret-gh",
            "GITHUB_TOKEN": "secret-github",
            "AWS_SECRET_ACCESS_KEY": "secret-aws",
            "MY_API_TOKEN": "secret-api",
            "SF_RECEIPT_KEY": "secret-hmac",
            "SAFE_VAR": "ok",
        }
        clean = sanitized_env(dirty)
        self.assertIn("PATH", clean)
        self.assertIn("SAFE_VAR", clean)
        for key in ("GH_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "MY_API_TOKEN", "SF_RECEIPT_KEY"):
            self.assertNotIn(key, clean)

    def test_worktree_lifecycle_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            mgr = WorktreeManager(repo)
            wt, branch = mgr.create("WO-1", "main")
            self.assertTrue(wt.is_dir())
            (wt / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
            (wt / "new_file.txt").write_text("hello\n", encoding="utf-8")
            diff_text = mgr.diff(wt, "main")
            self.assertIn("+VALUE = 42", diff_text)
            self.assertIn("new_file.txt", diff_text)

            sha = mgr.commit_all(wt, "update app")
            self.assertIsNotNone(sha)
            ok, merge_sha, err = mgr.merge_into(branch, "main")
            self.assertTrue(ok, err)
            self.assertTrue(merge_sha)
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "VALUE = 42\n")
            mgr.remove("WO-1", delete_branch=True)
            self.assertFalse(wt.exists())

    def test_sealed_holdout_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "holdout_test.py").write_text("assert 1 == 2\n", encoding="utf-8")
            before = snapshot_files(root, ["holdout_test.py"])
            # Tamper with sealed file to make it pass trivially
            (root / "holdout_test.py").write_text("assert True\n", encoding="utf-8")

            order = WorkOrder(id="WO-2", title="Tamper attempt", holdout_cmd="python3 holdout_test.py")
            ok, results = run_all_gates(root, GateConfig(test_cmd=""), order, sealed_hashes=before)
            self.assertFalse(ok)
            self.assertEqual(results[0].name, "sealed_integrity")
            self.assertIn("TAMPER DETECTED", results[0].output_tail)

    def test_receipt_signing_and_tamper_detection(self) -> None:
        order = WorkOrder(
            id="WO-3",
            title="Receipt check",
            branch="factory/WO-3",
            commit_sha="abc123",
            attempts=[AttemptRecord(attempt=1, tier="coder", model_id="gemini-helium-medium", outcome="passed")],
        )
        verdict = ReviewVerdict(decision="approve", summary="Looks good", model_id="gemini-4-neon-high")
        receipt = build_receipt(
            run_id="run-1",
            order=order,
            mode="light",
            gates=[],
            review=verdict,
            usage=TokenUsage(input_tokens=100, output_tokens=50, cost_usd=0.01),
            sealed_files_verified=["holdout_test.py"],
            signing_key="test-hmac-key",
        )
        data = receipt.to_dict()
        ok, errs = verify_receipt_data(data, signing_key="test-hmac-key")
        self.assertTrue(ok, errs)

        bad_key_ok, _ = verify_receipt_data(data, signing_key="wrong-key")
        self.assertFalse(bad_key_ok)

        tampered = dict(data)
        tampered["title"] = "Tampered title"
        tampered_ok, _ = verify_receipt_data(tampered, signing_key="test-hmac-key")
        self.assertFalse(tampered_ok)


if __name__ == "__main__":
    unittest.main()
