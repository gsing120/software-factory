"""Unit tests for Signed Proof Bundle harvesting, rendering, and offline verification."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from software_factory.models import (
    GateResult,
    ProofArtifact,
    Receipt,
    ReviewVerdict,
    TokenUsage,
    WorkOrder,
)
from software_factory.proof import (
    MAX_GATE_LOG_BYTES,
    MAX_TRANSCRIPT_EXCERPT_CHARS,
    collect_ban_proof,
    collect_diff_summary,
    collect_fastlane_proof,
    collect_mesh_proof,
    collect_staged_artifacts,
    collect_test_proof,
    format_proof_manifest_for_review,
    harvest_proof_bundle,
    render_mesh_svg,
    render_proof_card,
    validate_proof_file,
    verify_proof_artifacts,
    write_proof_card,
)


def _minimal_png_bytes(width: int = 128, height: int = 64) -> bytes:
    """Build valid PNG header + IHDR chunk bytes (enough for magic & dimension checks)."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend_chunk = struct.pack(">I", 0) + b"IEND" + b"\xaeB`\x82"
    return sig + ihdr_chunk + iend_chunk


def _cube_triangles() -> list[list[tuple[float, float, float]]]:
    v = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
    ]
    return [[v[a], v[b], v[c]] for a, b, c in faces]


class TestValidateProofFile(unittest.TestCase):
    def test_rejects_missing_and_empty_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok, reason = validate_proof_file(root / "does-not-exist.png")
            self.assertFalse(ok)
            self.assertIn("does not exist", reason)

            empty = root / "empty.png"
            empty.write_bytes(b"")
            ok, reason = validate_proof_file(empty)
            self.assertFalse(ok)
            self.assertEqual(reason, "empty proof file (0 bytes)")

    def test_validates_image_and_video_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            fake_png = root / "fake.png"
            fake_png.write_text("not really a png", encoding="utf-8")
            ok, reason = validate_proof_file(fake_png)
            self.assertFalse(ok)
            self.assertIn("PNG", reason)

            good_png = root / "good.png"
            good_png.write_bytes(_minimal_png_bytes(640, 480))
            self.assertEqual(validate_proof_file(good_png), (True, ""))

            bad_jpg = root / "bad.jpg"
            bad_jpg.write_bytes(b"JFIF-bad")
            self.assertFalse(validate_proof_file(bad_jpg)[0])

            good_jpg = root / "good.jpeg"
            good_jpg.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")
            self.assertEqual(validate_proof_file(good_jpg), (True, ""))

            bad_webp = root / "bad.webp"
            bad_webp.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            self.assertFalse(validate_proof_file(bad_webp)[0])

            good_webp = root / "good.webp"
            good_webp.write_bytes(b"RIFF\x12\x00\x00\x00WEBPVP8 ")
            self.assertEqual(validate_proof_file(good_webp), (True, ""))

            bad_webm = root / "bad.webm"
            bad_webm.write_bytes(b"0000webm")
            self.assertFalse(validate_proof_file(bad_webm)[0])

            good_webm = root / "good.webm"
            good_webm.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01")
            self.assertEqual(validate_proof_file(good_webm), (True, ""))

    def test_validates_svg_json_and_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_svg = root / "bad.svg"
            bad_svg.write_text("<html>not svg</html>", encoding="utf-8")
            self.assertFalse(validate_proof_file(bad_svg)[0])

            good_svg = root / "good.svg"
            good_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
            self.assertEqual(validate_proof_file(good_svg), (True, ""))

            bad_json = root / "bad.json"
            bad_json.write_text("{broken json", encoding="utf-8")
            self.assertFalse(validate_proof_file(bad_json)[0])

            good_json = root / "good.json"
            good_json.write_text('{"ok": true}', encoding="utf-8")
            self.assertEqual(validate_proof_file(good_json), (True, ""))

            ws_txt = root / "blank.txt"
            ws_txt.write_text("   \n\t  \n", encoding="utf-8")
            self.assertFalse(validate_proof_file(ws_txt)[0])

            good_txt = root / "transcript.log"
            good_txt.write_text("Ran 4 tests in 0.01s\nOK\n", encoding="utf-8")
            self.assertEqual(validate_proof_file(good_txt), (True, ""))


class TestBuiltInCollectors(unittest.TestCase):
    def test_collect_test_proof_parses_counts_and_bounds_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proof_dir = Path(tmp) / "WO-01"
            oversized_tail = ("line of output\n" * 6000) + "Ran 12 tests in 0.42s\n\nOK\n"
            gates = [
                GateResult(
                    name="test",
                    command="python3 -m unittest",
                    exit_code=0,
                    passed=True,
                    duration_s=0.45,
                    output_tail=oversized_tail,
                    output_sha256="a" * 64,
                ),
                GateResult(
                    name="acceptance",
                    command="pytest -q",
                    exit_code=0,
                    passed=True,
                    duration_s=0.30,
                    output_tail="5 passed, 1 skipped in 0.28s\n",
                    output_sha256="b" * 64,
                ),
            ]
            art = collect_test_proof(proof_dir, gates)
            self.assertIsNotNone(art)
            assert art is not None
            self.assertEqual(art.kind, "test_summary")
            self.assertEqual(art.path, "artifacts/test-summary.json")
            self.assertEqual(art.metrics["passed_gates"], 2)
            self.assertEqual(art.metrics["total_gates"], 2)
            self.assertEqual(art.metrics["tests_run"], 18)
            self.assertIn("2/2 gates passed; 18 tests ran", art.summary)

            test_log = proof_dir / "gates" / "test.log"
            self.assertTrue(test_log.is_file())
            self.assertLessEqual(test_log.stat().st_size, MAX_GATE_LOG_BYTES)
            self.assertTrue((proof_dir / "gates" / "acceptance.log").is_file())

            summary_data = json.loads((proof_dir / "artifacts" / "test-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_data["tests_run"], 18)

            self.assertIsNone(collect_test_proof(proof_dir, []))

    def test_collect_ban_proof_from_report_and_gate_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proof_dir = Path(tmp) / "WO-BAN"
            report = {
                "passed": True,
                "violations": [],
                "rules_checked": 6,
                "ratchet_status": {"AGENT-EXPLANATORY-COMMENT": {"before": 12, "after": 10}},
            }
            art = collect_ban_proof(proof_dir, report, [])
            self.assertIsNotNone(art)
            assert art is not None
            self.assertEqual(art.kind, "ban_report")
            self.assertEqual(art.path, "gates/ban_guard.json")
            self.assertIn("0 violations across 6 rules", art.summary)
            self.assertIn("12->10", art.summary)
            self.assertTrue((proof_dir / "gates" / "ban_guard.json").is_file())

            # Fallback from ban_guard GateResult when ban_report_dict is None
            proof_dir_2 = Path(tmp) / "WO-BAN-2"
            gate = GateResult(
                name="ban_guard",
                command="sf-ban-guard",
                exit_code=0,
                passed=True,
                output_tail="ban_guard: 0 violations across 4 rules",
                output_sha256="c" * 64,
            )
            art2 = collect_ban_proof(proof_dir_2, None, [gate])
            self.assertIsNotNone(art2)
            assert art2 is not None
            self.assertIn("0 violations across 4 rules", art2.summary)

            self.assertIsNone(collect_ban_proof(proof_dir_2, None, []))

    def test_collect_diff_summary_extracts_python_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wt = root / "wt"
            proof_dir = root / "proof"
            (wt / "pkg").mkdir(parents=True)
            (wt / "pkg" / "bevel.py").write_text(
                "class BevelEngine:\n    pass\n\ndef apply_bevel(x):\n    return x * 2\n",
                encoding="utf-8",
            )
            diff_text = (
                "diff --git a/pkg/bevel.py b/pkg/bevel.py\n"
                "--- a/pkg/bevel.py\n"
                "+++ b/pkg/bevel.py\n"
                "@@ -1,3 +1,5 @@\n"
                " class BevelEngine:\n"
                "     pass\n"
                "+def apply_bevel(x):\n"
                "+    return x * 2\n"
                "-# old comment\n"
            )
            art = collect_diff_summary(proof_dir, wt, diff_text)
            self.assertEqual(art.kind, "diff_summary")
            self.assertEqual(art.path, "artifacts/diff-summary.json")
            self.assertEqual(art.metrics["files_changed"], 1)
            self.assertEqual(art.metrics["lines_added"], 2)
            self.assertEqual(art.metrics["lines_removed"], 1)
            self.assertIn("apply_bevel", art.metrics["symbols"]["pkg/bevel.py"])

    def test_collect_fastlane_and_mesh_proofs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wt = root / "wt"
            proof_dir = root / "proof"
            (wt / ".factory").mkdir(parents=True)

            # Fastlane receipt
            (wt / ".factory" / "fastlane-receipt.json").write_text(
                json.dumps({"verdict": "win", "speedup": 2.45, "output_same": True, "memory_ratio": 1.02}),
                encoding="utf-8",
            )
            fast_art = collect_fastlane_proof(proof_dir, wt)
            self.assertIsNotNone(fast_art)
            assert fast_art is not None
            self.assertEqual(fast_art.kind, "perf_receipt")
            self.assertIn("speedup=2.45x", fast_art.summary)
            self.assertIn("output_same=True", fast_art.summary)

            # Mesh receipt with triangles -> SVG wireframe
            mesh_payload = {
                "verdict": "win",
                "stats": {"watertight": True, "volume": 1.0, "triangles": 12},
                "triangles": _cube_triangles(),
            }
            (wt / ".factory" / "mesh-receipt.json").write_text(json.dumps(mesh_payload), encoding="utf-8")
            mesh_art = collect_mesh_proof(proof_dir, wt)
            self.assertIsNotNone(mesh_art)
            assert mesh_art is not None
            self.assertEqual(mesh_art.kind, "mesh_report")
            self.assertEqual(mesh_art.path, "artifacts/mesh-preview.svg")
            svg_file = proof_dir / "artifacts" / "mesh-preview.svg"
            self.assertTrue(svg_file.is_file())
            self.assertEqual(validate_proof_file(svg_file), (True, ""))
            self.assertIn("<polygon", svg_file.read_text(encoding="utf-8"))

    def test_render_mesh_svg_cube_and_empty(self) -> None:
        svg = render_mesh_svg(_cube_triangles(), width=400, height=300)
        self.assertIn('<svg xmlns="http://www.w3.org/2000/svg"', svg)
        self.assertIn('width="400" height="300"', svg)
        self.assertEqual(svg.count("<polygon"), 12)
        self.assertTrue(svg.strip().endswith("</svg>"))

        empty_svg = render_mesh_svg([])
        self.assertIn("<svg", empty_svg)
        self.assertIn("Empty mesh", empty_svg)

    def test_collect_staged_artifacts_classifies_and_rejects_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proof_dir = root / "proof"
            stage_dir = root / "stage"
            stage_dir.mkdir()

            (stage_dir / "after-ui.png").write_bytes(_minimal_png_bytes(1280, 720))
            (stage_dir / "walkthrough.webm").write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81")
            (stage_dir / "dom.html").write_text("<div>ok</div>", encoding="utf-8")
            (stage_dir / "cli-transcript.txt").write_text("hello world\nstatus: ok\n", encoding="utf-8")
            (stage_dir / "metrics.json").write_text('{"latency_ms": 12}', encoding="utf-8")
            # Invalid files that must be rejected
            (stage_dir / "fake.png").write_text("not a png", encoding="utf-8")
            (stage_dir / "empty.txt").write_bytes(b"")

            arts, errors = collect_staged_artifacts(proof_dir, stage_dir)
            by_kind = {a.kind: a for a in arts}
            self.assertEqual(set(by_kind.keys()), {"screenshot", "video", "dom_snapshot", "cli_transcript", "artifact"})
            self.assertEqual(by_kind["screenshot"].metrics["width"], 1280)
            self.assertEqual(by_kind["screenshot"].metrics["height"], 720)
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("fake.png" in e for e in errors))
            self.assertTrue(any("empty.txt" in e for e in errors))


class TestHarvestCardReviewAndVerify(unittest.TestCase):
    def _build_bundle(self, repo_root: Path) -> tuple[WorkOrder, list[GateResult], list[ProofArtifact], Path, list[str]]:
        wt = repo_root / "wt"
        stage = repo_root / "stage"
        (wt / "src").mkdir(parents=True)
        stage.mkdir(parents=True)

        (wt / "src" / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
        (stage / "after-ui.png").write_bytes(_minimal_png_bytes(800, 600))
        (stage / "cli-out.txt").write_text("CLI output line 1\n" + ("x" * 500), encoding="utf-8")
        (stage / "spoofed.png").write_text("fake png", encoding="utf-8")

        order = WorkOrder(id="WO-04", title="Add greeting preview")
        gates = [
            GateResult(
                name="test",
                command="python3 -m unittest",
                exit_code=0,
                passed=True,
                duration_s=0.22,
                output_tail="Ran 7 tests in 0.21s\n\nOK\n",
                output_sha256="1" * 64,
            ),
            GateResult(
                name="ban_guard",
                command="sf-ban-guard",
                exit_code=0,
                passed=True,
                duration_s=0.01,
                output_tail="0 violations across 6 rules",
                output_sha256="2" * 64,
            ),
        ]
        diff_text = (
            "diff --git a/src/app.py b/src/app.py\n"
            "--- /dev/null\n"
            "+++ b/src/app.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def greet(name):\n"
            "+    return f'hi {name}'\n"
        )
        ban_report = {
            "passed": True,
            "violations": [],
            "rules_checked": 6,
            "ratchet_status": {"AGENT-EXPLANATORY-COMMENT": {"before": 5, "after": 4}},
        }
        proofs, proof_dir, errors = harvest_proof_bundle(
            repo_root,
            wt,
            order,
            gates,
            diff_text,
            ban_report=ban_report,
            stage_dir=stage,
        )
        return order, gates, proofs, proof_dir, errors

    def test_harvest_proof_bundle_layout_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            order, _gates, proofs, proof_dir, errors = self._build_bundle(repo_root)

            self.assertEqual(proof_dir, repo_root / ".factory" / "proofs" / order.id)
            self.assertTrue((proof_dir / "manifest.json").is_file())
            self.assertTrue((proof_dir / "gates" / "test.log").is_file())
            self.assertTrue((proof_dir / "gates" / "ban_guard.log").is_file())
            self.assertTrue((proof_dir / "gates" / "ban_guard.json").is_file())
            self.assertTrue((proof_dir / "artifacts" / "test-summary.json").is_file())
            self.assertTrue((proof_dir / "artifacts" / "diff-summary.json").is_file())
            self.assertTrue((proof_dir / "artifacts" / "after-ui.png").is_file())
            self.assertTrue((proof_dir / "artifacts" / "cli-out.txt").is_file())
            self.assertFalse((proof_dir / "artifacts" / "spoofed.png").exists())

            self.assertEqual(len(errors), 1)
            self.assertIn("spoofed.png", errors[0])

            manifest = json.loads((proof_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["work_order_id"], "WO-04")
            self.assertEqual(len(manifest["proofs"]), len(proofs))
            self.assertEqual(manifest["validation_errors"], errors)

    def test_render_and_write_proof_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            order, gates, proofs, proof_dir, _errors = self._build_bundle(repo_root)

            receipt = Receipt(
                schema_version="2.0",
                run_id="run-1",
                work_order_id=order.id,
                title=order.title,
                mode="light",
                branch="sf/WO-04",
                commit_sha="abc123",
                merge_sha="def456",
                model_route=[{"attempt": "1", "tier": "coder", "model_id": "gemini-helium-medium", "outcome": "passed"}],
                gates=gates,
                review=ReviewVerdict(decision="approve", summary="Looks good", model_id="gemini-4-neon-high"),
                usage=TokenUsage(input_tokens=1000, output_tokens=200, cost_usd=0.014),
                sealed_files_verified=[],
                proofs=proofs,
                proof_card_path=f".factory/proofs/{order.id}/PROOF.md",
                proof_dir=f".factory/proofs/{order.id}",
            )

            card_text = render_proof_card(receipt)
            self.assertIn("# Proof Card: WO-04 — Add greeting preview", card_text)
            self.assertIn("APPROVE (`gemini-4-neon-high`)", card_text)
            self.assertIn("sf verify-receipt .factory/receipts/WO-04.json --verify-proofs", card_text)
            self.assertIn("## Behavioral Proof", card_text)
            self.assertIn("## Scope & Symbol Delta", card_text)
            self.assertIn("`greet`", card_text)
            self.assertIn("![after ui](artifacts/after-ui.png)", card_text)
            for art in proofs:
                self.assertIn(art.sha256[:12], card_text)

            card_path = write_proof_card(proof_dir, receipt)
            self.assertEqual(card_path, proof_dir / "PROOF.md")
            self.assertEqual(card_path.read_text(encoding="utf-8"), card_text)

    def test_format_proof_manifest_for_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            _order, gates, proofs, _proof_dir, _errors = self._build_bundle(repo_root)

            manifest_md = format_proof_manifest_for_review(proofs, gates)
            self.assertIn("## Verified Proof Manifest", manifest_md)
            self.assertIn("[PASS] test", manifest_md)
            self.assertIn("[PASS] ban_guard", manifest_md)
            for art in proofs:
                self.assertIn(art.kind, manifest_md)
                self.assertIn(art.sha256[:12], manifest_md)
            # Transcript excerpt must be present and bounded to MAX_TRANSCRIPT_EXCERPT_CHARS
            self.assertIn("CLI output line 1", manifest_md)
            self.assertNotIn("x" * (MAX_TRANSCRIPT_EXCERPT_CHARS + 20), manifest_md)

    def test_verify_proof_artifacts_intact_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            order, gates, proofs, proof_dir, _errors = self._build_bundle(repo_root)

            receipt_dir = repo_root / ".factory" / "receipts"
            receipt_dir.mkdir(parents=True, exist_ok=True)
            receipt_path = receipt_dir / f"{order.id}.json"

            receipt = Receipt(
                schema_version="2.0",
                run_id="run-1",
                work_order_id=order.id,
                title=order.title,
                mode="light",
                branch="sf/WO-04",
                commit_sha="abc123",
                merge_sha="def456",
                model_route=[],
                gates=gates,
                review=None,
                usage=TokenUsage(),
                sealed_files_verified=[],
                proofs=proofs,
                proof_card_path=f".factory/proofs/{order.id}/PROOF.md",
                proof_dir=f".factory/proofs/{order.id}",
            )
            receipt_data = receipt.to_dict()
            receipt_path.write_text(json.dumps(receipt_data), encoding="utf-8")

            # 1. Intact bundle passes
            self.assertEqual(verify_proof_artifacts(receipt_data, receipt_path), [])

            # 2. Fallback resolution without proof_dir also passes
            no_dir_data = dict(receipt_data)
            no_dir_data["proof_dir"] = ""
            self.assertEqual(verify_proof_artifacts(no_dir_data, receipt_path), [])

            # 3. Modifying an artifact fails sha256 + size checks
            png_path = proof_dir / "artifacts" / "after-ui.png"
            original_png = png_path.read_bytes()
            png_path.write_bytes(original_png + b"tamper")
            mod_errors = verify_proof_artifacts(receipt_data, receipt_path)
            self.assertTrue(any("sha256 mismatch" in e for e in mod_errors))
            self.assertTrue(any("size_bytes mismatch" in e for e in mod_errors))

            # 4. Replacing PNG with empty bytes fails even if hashes were updated in receipt
            png_path.write_bytes(b"")
            corrupt_data = json.loads(json.dumps(receipt_data))
            for entry in corrupt_data["proofs"]:
                if entry["path"] == "artifacts/after-ui.png":
                    entry["size_bytes"] = 0
                    entry["sha256"] = hashlib.sha256(b"").hexdigest()
            empty_errors = verify_proof_artifacts(corrupt_data, receipt_path)
            self.assertTrue(any("empty proof file (0 bytes)" in e for e in empty_errors))

            # 5. Replacing PNG with ASCII fake bytes fails magic byte validation
            fake_bytes = b"not a real png"
            png_path.write_bytes(fake_bytes)
            for entry in corrupt_data["proofs"]:
                if entry["path"] == "artifacts/after-ui.png":
                    entry["size_bytes"] = len(fake_bytes)
                    entry["sha256"] = hashlib.sha256(fake_bytes).hexdigest()
            corrupt_errors = verify_proof_artifacts(corrupt_data, receipt_path)
            self.assertTrue(any("invalid PNG magic bytes" in e for e in corrupt_errors))

            # 6. Deleting an artifact fails existence check
            png_path.unlink()
            del_errors = verify_proof_artifacts(receipt_data, receipt_path)
            self.assertTrue(any("missing proof file" in e for e in del_errors))

            # 7. Path traversal rejected
            escape_data = {
                "work_order_id": order.id,
                "proof_dir": f".factory/proofs/{order.id}",
                "proofs": [{"path": "../../../etc/passwd", "size_bytes": 1, "sha256": "0" * 64}],
            }
            esc_errors = verify_proof_artifacts(escape_data, receipt_path)
            self.assertTrue(any("escapes proof directory" in e for e in esc_errors))

            # 8. v1.0 receipt without proofs passes cleanly
            self.assertEqual(verify_proof_artifacts({"schema_version": "1.0", "work_order_id": "WO-00"}, receipt_path), [])


if __name__ == "__main__":
    unittest.main()
