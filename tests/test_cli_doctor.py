from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from software_factory.cli import main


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


if __name__ == "__main__":
    unittest.main()
