"""CLI tests for `sf human` Photoreal Human Factory subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from software_factory import cli


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


class CliHumanTests(unittest.TestCase):
    def test_human_doctor_and_scaffold(self) -> None:
        rc, out, _ = _run_cli(["human", "doctor"])
        self.assertEqual(rc, 0)
        self.assertIn("Rattle Human doctor:", out)
        self.assertIn("tier0_available=True", out)

        rc_json, out_json, _ = _run_cli(["human", "doctor", "--json"])
        self.assertEqual(rc_json, 0)
        doc = json.loads(out_json)
        self.assertTrue(doc["tier0_built_in"]["available"])
        self.assertTrue(doc["tier0_built_in"]["zero_third_party_deps"])
        self.assertIn("preferred_backend", doc)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            rc_scaf, out_scaf, _ = _run_cli(["human", "scaffold", "--repo", str(repo), "--json"])
            self.assertEqual(rc_scaf, 0)
            scaf = json.loads(out_scaf)
            self.assertEqual(scaf["verdict"], "win")
            self.assertEqual(len(scaf["written"]), 3)
            self.assertTrue((repo / "contracts" / "rattle-human.md").is_file())
            self.assertTrue((repo / "rattle-human-lane" / "src" / "lib.rt").is_file())
            self.assertTrue((repo / "rattle-human-lane" / "README.md").is_file())

            # Alias `plan` works idempotently
            rc_plan, out_plan, _ = _run_cli(["human", "plan", "--repo", str(repo)])
            self.assertEqual(rc_plan, 0)
            self.assertIn("Rattle Human scaffold:", out_plan)

    def test_human_demo_and_verify_proofs_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo_dir = Path(td) / "demo_pack"
            rc, out, _ = _run_cli([
                "human", "demo",
                "--out", str(demo_dir),
                "--subdiv", "1",
                "--tex-res", "128",
            ])
            self.assertEqual(rc, 0, out)
            self.assertIn("verdict=win", out)
            self.assertIn("G1=PASS", out)
            self.assertIn("G7=PASS", out)
            self.assertIn("receipt_sha256:", out)

            receipt_path = demo_dir / "receipt.json"
            self.assertTrue(receipt_path.is_file())

            # Verify valid receipt + proofs
            rc_ver, out_ver, _ = _run_cli([
                "human", "verify", str(receipt_path), "--verify-proofs", "--json",
            ])
            self.assertEqual(rc_ver, 0, out_ver)
            ver = json.loads(out_ver)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["verdict"], "win")
            self.assertTrue(ver["offline_safe"])
            self.assertEqual(ver["errors"], [])

            # Tamper with receipt and confirm exit code 1
            tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
            tampered["triangles"] = int(tampered["triangles"]) + 99
            tampered_path = demo_dir / "tampered_receipt.json"
            tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

            rc_bad, out_bad, _ = _run_cli([
                "human", "verify", str(tampered_path), "--verify-proofs", "--json",
            ])
            self.assertEqual(rc_bad, 1)
            bad = json.loads(out_bad)
            self.assertFalse(bad["verified"])
            self.assertEqual(bad["verdict"], "rejected")
            self.assertTrue(bad["errors"])

    def test_human_create_render_verify_signed_and_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_dir = root / "created_pack"
            render_dir = root / "render_out"
            match_dir = root / "matched_pack"

            # 1. sf human create (with HMAC signing key)
            rc_c, out_c, _ = _run_cli([
                "human", "create",
                "34-year-old Kenyan astrophysicist, warm confident smile, coiled short hair, charcoal wool blazer over rust turtleneck, Rembrandt studio portrait",
                "--out", str(create_dir),
                "--tier", "auto",
                "--subdiv", "1",
                "--tex-res", "128",
                "--outfits", "5",
                "--expressions", "10",
                "--signing-key", "test-hmac-secret",
                "--json",
            ])
            self.assertEqual(rc_c, 0, out_c)
            created = json.loads(out_c)
            self.assertEqual(created["verdict"], "win")
            self.assertTrue(created["receipt_verified"])
            dna_path = Path(created["files"]["dna"])
            receipt_path = Path(created["files"]["receipt"])
            self.assertTrue(dna_path.is_file())
            self.assertTrue(receipt_path.is_file())

            # 2. sf human verify with matching key passes; wrong key fails
            rc_vk, out_vk, _ = _run_cli([
                "human", "verify", str(receipt_path),
                "--verify-proofs", "--key", "test-hmac-secret",
            ])
            self.assertEqual(rc_vk, 0, out_vk)
            self.assertIn("verified=True", out_vk)

            rc_wk, _, _ = _run_cli([
                "human", "verify", str(receipt_path),
                "--verify-proofs", "--key", "wrong-secret",
            ])
            self.assertEqual(rc_wk, 1)

            # 3. sf human render
            rc_r, out_r, _ = _run_cli([
                "human", "render",
                "--dna", str(dna_path),
                "--pose", "a_pose",
                "--expression", "warm_smile",
                "--light", "rembrandt",
                "--camera", "85mm_portrait",
                "--out", str(render_dir),
                "--tier", "tier0-stdlib-pbr",
                "--subdiv", "1",
                "--json",
            ])
            self.assertEqual(rc_r, 0, out_r)
            rendered = json.loads(out_r)
            self.assertEqual(rendered["verdict"], "win")
            rendered_png = Path(rendered["png_path"])
            self.assertTrue(rendered_png.is_file())

            # 4. sf human match using the rendered portrait PNG
            rc_m, out_m, _ = _run_cli([
                "human", "match",
                "--ref", str(rendered_png),
                "--prompt", "studio portrait, charcoal wool blazer",
                "--out", str(match_dir),
                "--tier", "auto",
                "--subdiv", "1",
                "--tex-res", "128",
                "--json",
            ])
            self.assertEqual(rc_m, 0, out_m)
            matched = json.loads(out_m)
            self.assertEqual(matched["verdict"], "win")
            self.assertTrue(matched["receipt_verified"])
            self.assertIsNotNone(matched["ref_report"])


if __name__ == "__main__":
    unittest.main()
