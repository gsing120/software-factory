from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from software_factory.cli import main
from software_factory.config import FactoryConfig
from software_factory.doctor import audit_determinism, audit_repo


class CliAndDoctorTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_models_json(self) -> None:
        code, out = self._run_cli(["models", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["orchestrator"]["model_id"], "gemini-4-neon-high")
        self.assertEqual(data["coder"]["model_id"], "gemini-helium-medium")
        self.assertEqual(data["hard"]["model_id"], "gemini-4-carbon-high")

    def test_init_doctor_offline_plan_status_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo), check=True, capture_output=True)
            (repo / ".gitignore").write_text(".factory/\n", encoding="utf-8")

            code, _ = self._run_cli(["init", "--repo", str(repo), "--mode", "light", "--runner", "mock"])
            self.assertEqual(code, 0)
            self.assertTrue((repo / "factory.toml").is_file())
            self.assertTrue((repo / "AGENTS.md").is_file())

            code, out = self._run_cli(["doctor", "--repo", str(repo), "--json", "--fail-under", "80"])
            self.assertEqual(code, 0, out)
            report = json.loads(out)
            self.assertGreaterEqual(report["score"], 80)

            spec = repo / "spec.md"
            spec.write_text("# Feature\n- [ ] Add parser\n- [ ] Add security auth guard\n", encoding="utf-8")
            code, _ = self._run_cli(["plan", str(spec), "--repo", str(repo), "--offline"])
            self.assertEqual(code, 0)

            code, status_out = self._run_cli(["status", "--repo", str(repo), "--json"])
            self.assertEqual(code, 0)
            state = json.loads(status_out)
            self.assertEqual(len(state["orders"]), 2)
            self.assertIn("hard", state["orders"][1]["tags"])

    def test_demo_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demo"
            code, out = self._run_cli(["demo", "--dir", str(demo_dir), "--mode", "dark"])
            self.assertEqual(code, 0, out)
            self.assertIn("receipt_valid=True", out)
            self.assertIn("status=completed", out)

            receipt_path = demo_dir / ".factory" / "receipts" / "WO-03.json"
            self.assertTrue(receipt_path.is_file())
            vcode, vout = self._run_cli(["verify-receipt", str(receipt_path), "--json"])
            self.assertEqual(vcode, 0, vout)
            self.assertTrue(json.loads(vout)["valid"])

            # Mutate receipt and ensure verify-receipt rejects it
            data = json.loads(receipt_path.read_text(encoding="utf-8"))
            data["title"] = "Forged"
            receipt_path.write_text(json.dumps(data), encoding="utf-8")
            bad_code, _ = self._run_cli(["verify-receipt", str(receipt_path)])
            self.assertEqual(bad_code, 1)

    def _determinism_repo(self, tmp: str, gates: str) -> Path:
        repo = Path(tmp)
        for args in (["init", "-b", "main"], ["config", "user.name", "T"], ["config", "user.email", "t@e.com"]):
            subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)
        (repo / "factory.toml").write_text(f"[gates]\n{gates}\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
        return repo

    def _doctor(self, repo: Path, *extra: str) -> tuple[int, dict]:
        code, out = self._run_cli(["doctor", "--repo", str(repo), "--json", *extra])
        return code, json.loads(out)

    @staticmethod
    def _points(report: dict) -> dict:
        return {c["name"]: c["points"] for c in report["determinism"]["checks"]}

    def test_readiness_score_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._determinism_repo(tmp, 'lint_cmd = ""')
            self.assertEqual(self._doctor(repo)[1]["score"], audit_repo(repo).score)

    def test_empty_gates_score_zero_on_both_gate_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            points = self._points(self._doctor(self._determinism_repo(tmp, 'lint_cmd = ""'))[1])
            self.assertEqual((points["lint_gate_set"], points["type_gate_set"]), (0, 0))

    def test_gates_that_cannot_fail_score_zero(self) -> None:
        for command in ("true", ":", "exit 0", "echo lint ok", "ruff check . || true", "make lint",
                        "python3 -m software_factory check"):
            with self.subTest(command=command):
                config = FactoryConfig()
                config.gates.lint_cmd = config.gates.typecheck_cmd = command
                with tempfile.TemporaryDirectory() as tmp:
                    report = audit_determinism(self._determinism_repo(tmp, 'lint_cmd = ""'), config)
                points = {c.name: c.points for c in report.checks}
                self.assertEqual((points["lint_gate_set"], points["type_gate_set"]), (0, 0))

    def test_determinism_fail_under(self) -> None:
        gates = ('lint_cmd = "python3 -m software_factory check lint"\n'
                 'typecheck_cmd = "python3 -m software_factory check types"')
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._determinism_repo(tmp, gates)
            code, report = self._doctor(repo)
            self.assertEqual(code, 0)
            self.assertEqual((self._points(report)["lint_gate_set"], self._points(report)["type_gate_set"]), (15, 15))
            self.assertEqual(self._doctor(repo, "--determinism-fail-under", "101")[0], 1)

    def test_missing_item_says_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = audit_determinism(Path(tmp))
            details = {c.name: c.detail for c in report.checks}
            self.assertIn("NOT_RUN", details["check_runs"])


if __name__ == "__main__":
    unittest.main()
