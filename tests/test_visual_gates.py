"""Unit tests for Wave 3-4 Quantitative Visual & Geometric Proof Gates, Rattle `.rt`
Verdict Core, Receipt v2.0, `PROOF.md`, Loop Forge FailurePacket integration, and
Adversarial Broken-Human Gate Suite.
"""

from __future__ import annotations

import copy
import math
import struct
import tempfile
import unittest
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.materials import encode_png_rgba
from software_factory.mesh import (
    Mesh,
    MeshPart,
    box_mesh,
    compute_vertex_normals,
    translate_mesh,
)
from software_factory.rigging import FACS_52_NAMES, Skeleton, build_humanoid_skeleton
from software_factory.scene import sha256_bytes
from software_factory.visual_gates import (
    HUMAN_TRIANGLE_BUDGET_HERO,
    HUMAN_TRIANGLE_BUDGET_RT,
    _build_clean_human_fixture,
    _render_synthetic_portrait_png,
    _render_synthetic_turnaround_png,
    build_human_pack_receipt,
    check_anatomy_gates,
    check_geometry_gates,
    check_identity_gates,
    check_ref_match_gate,
    check_rig_and_cloth_gates,
    check_security_gates,
    check_visual_render_gates,
    evaluate_human_pack_gates,
    human_pack_is_win,
    rattle_human_contract_text,
    rattle_human_readme_text,
    rattle_human_source_text,
    render_human_proof_md,
    run_adversarial_human_gate_suite,
    scaffold_human_contracts,
    verify_human_pack_receipt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_minimal_valid_glb() -> bytes:
    """Create a minimal 4-byte aligned binary glTF 2.0 container."""
    json_chunk = b'{"asset":{"version":"2.0"}}'
    pad = (-len(json_chunk)) % 4
    json_chunk += b" " * pad
    total_len = 12 + 8 + len(json_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    return header + chunk_hdr + json_chunk


def _make_solid_png(width: int, height: int, rgba: tuple[int, int, int, int]) -> bytes:
    buf = bytes(rgba) * (width * height)
    return encode_png_rgba(width, height, buf)


class TestRattleContractsAndVerdictCore(unittest.TestCase):
    def test_repo_contract_files_exist_and_pass_guard(self) -> None:
        contract_path = REPO_ROOT / "contracts" / "rattle-human.md"
        rt_path = REPO_ROOT / "rattle-human-lane" / "src" / "lib.rt"
        readme_path = REPO_ROOT / "rattle-human-lane" / "README.md"

        self.assertTrue(contract_path.is_file())
        self.assertTrue(rt_path.is_file())
        self.assertTrue(readme_path.is_file())

        self.assertEqual(contract_path.read_text(encoding="utf-8"), rattle_human_contract_text())
        self.assertEqual(rt_path.read_text(encoding="utf-8"), rattle_human_source_text())
        self.assertEqual(readme_path.read_text(encoding="utf-8"), rattle_human_readme_text())

        rt_text = rt_path.read_text(encoding="utf-8")
        self.assertIn('#![targets("x86_64-linux")]', rt_text)
        self.assertIn("#[total]", rt_text)
        self.assertIn("pub fn human_pack_is_win", rt_text)
        self.assertIn("ensures win", rt_text)
        self.assertIn("ensures deny_flat_or_broken", rt_text)
        self.assertNotIn("unproved", rt_text)
        self.assertNotIn("axioms", rt_text)

        guard_res = check_rattle_contracts(REPO_ROOT)
        self.assertTrue(guard_res.passed, msg=guard_res.output_tail)

    def test_scaffold_human_contracts_in_temp_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            written = scaffold_human_contracts(tmp_root)
            self.assertEqual(len(written), 3)
            # Second call is idempotent (writes nothing).
            self.assertEqual(scaffold_human_contracts(tmp_root), [])

            guard_res = check_rattle_contracts(tmp_root)
            self.assertTrue(guard_res.passed, msg=guard_res.output_tail)

    def test_human_pack_is_win_mirror(self) -> None:
        self.assertEqual(HUMAN_TRIANGLE_BUDGET_RT, 200_000)
        self.assertEqual(HUMAN_TRIANGLE_BUDGET_HERO, 500_000)

        valid_kwargs = {
            "watertight_all": True,
            "outward_all": True,
            "triangles": 45_000,
            "triangle_budget": HUMAN_TRIANGLE_BUDGET_RT,
            "proportions_ok": True,
            "rig_and_facs_ok": True,
            "cloth_clipping_ok": True,
            "visual_gates_ok": True,
            "eye_catchlights_ok": True,
            "identity_locked": True,
            "offline_safe": True,
            "ref_match_ok": True,
        }
        self.assertTrue(human_pack_is_win(**valid_kwargs))

        # Every single boolean predicate must be required.
        bool_fields = [
            "watertight_all",
            "outward_all",
            "proportions_ok",
            "rig_and_facs_ok",
            "cloth_clipping_ok",
            "visual_gates_ok",
            "eye_catchlights_ok",
            "identity_locked",
            "offline_safe",
            "ref_match_ok",
        ]
        for field in bool_fields:
            mutated = dict(valid_kwargs, **{field: False})
            self.assertFalse(human_pack_is_win(**mutated), msg=f"Should reject {field}=False")

        # Triangle bounds & type safety.
        self.assertFalse(human_pack_is_win(**dict(valid_kwargs, triangles=0)))
        self.assertFalse(human_pack_is_win(**dict(valid_kwargs, triangles=-10)))
        self.assertFalse(human_pack_is_win(**dict(valid_kwargs, triangles=HUMAN_TRIANGLE_BUDGET_RT + 1)))
        self.assertTrue(
            human_pack_is_win(**dict(valid_kwargs, triangles=350_000, triangle_budget=HUMAN_TRIANGLE_BUDGET_HERO))
        )
        self.assertFalse(human_pack_is_win(**dict(valid_kwargs, triangles=True)))


class TestG1GeometryGates(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _build_clean_human_fixture()

    def test_clean_parts_pass(self) -> None:
        res = check_geometry_gates(self.fx["parts"])
        self.assertTrue(res["passed"], msg=res["failures"])
        self.assertTrue(res["checks"]["manifold_watertight"]["passed"])
        self.assertTrue(res["checks"]["outward_winding"]["passed"])
        self.assertTrue(res["checks"]["triangle_budget"]["passed"])
        self.assertTrue(res["checks"]["tangent_uv_integrity"]["passed"])

    def test_hair_card_exempt_from_watertight_and_winding(self) -> None:
        # Open single-quad hair card should NOT fail watertightness or winding.
        card_mesh = Mesh(
            vertices=[(0.0, 0.0, 1.6), (0.05, 0.0, 1.6), (0.05, 0.0, 1.7), (0.0, 0.0, 1.7)],
            triangles=[(0, 1, 2), (0, 2, 3)],
            kind="hair_card",
        )
        card_part = MeshPart(
            name="hair_strand_01",
            category="hair_card",
            material="hair_pbr",
            mesh=card_mesh,
            normals=[(0.0, -1.0, 0.0)] * 4,
            tangents=[(1.0, 0.0, 0.0, 1.0)] * 4,
        )
        res = check_geometry_gates([*self.fx["parts"], card_part])
        self.assertTrue(res["passed"], msg=res["failures"])

    def test_non_manifold_open_mesh_fails(self) -> None:
        open_box = box_mesh(0.2, 0.2, 0.2)
        open_box.triangles.pop()  # remove a triangle -> open boundary edges
        part = MeshPart(name="broken_box", category="body", material="skin", mesh=open_box)
        res = check_geometry_gates([part])
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["manifold_watertight"]["passed"])

    def test_inverted_winding_fails(self) -> None:
        b = box_mesh(0.2, 0.2, 0.2)
        inv = Mesh(vertices=list(b.vertices), triangles=[(x, z, y) for x, y, z in b.triangles])
        part = MeshPart(name="inside_out", category="body", material="skin", mesh=inv)
        res = check_geometry_gates([part])
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["outward_winding"]["passed"])

    def test_triangle_budget_overflow_fails(self) -> None:
        res = check_geometry_gates(self.fx["parts"], triangle_budget=10)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["triangle_budget"]["passed"])

    def test_nan_and_zero_normals_tangents_fail(self) -> None:
        part = copy.deepcopy(self.fx["head_part"])
        part.normals[0] = (0.0, 0.0, 0.0)
        res_zero = check_geometry_gates([part])
        self.assertFalse(res_zero["passed"])
        self.assertFalse(res_zero["checks"]["tangent_uv_integrity"]["passed"])

        part_nan = copy.deepcopy(self.fx["head_part"])
        part_nan.tangents[0] = (math.nan, 0.0, 0.0, 1.0)
        res_nan = check_geometry_gates([part_nan])
        self.assertFalse(res_nan["passed"])
        self.assertFalse(res_nan["checks"]["tangent_uv_integrity"]["passed"])


class TestG2AnatomyGates(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _build_clean_human_fixture()

    def test_clean_anatomy_with_and_without_metadata(self) -> None:
        res_meta = check_anatomy_gates(self.fx["parts"], self.fx["pack_meta"])
        self.assertTrue(res_meta["passed"], msg=res_meta["failures"])

        # Also passes when computed directly from geometry without explicit metadata values!
        res_geom = check_anatomy_gates(self.fx["parts"], {})
        self.assertTrue(res_geom["passed"], msg=res_geom["failures"])

    def test_out_of_range_head_ratio_and_asymmetry_fail(self) -> None:
        res_short = check_anatomy_gates(
            self.fx["parts"],
            {"head_to_body_ratio": 5.2, "bilateral_symmetry_error_m": 0.0005},
        )
        self.assertFalse(res_short["passed"])
        self.assertFalse(res_short["checks"]["human_proportions"]["passed"])

        res_asym = check_anatomy_gates(
            self.fx["parts"],
            {"head_to_body_ratio": 7.5, "bilateral_symmetry_error_m": 0.005},
        )
        self.assertFalse(res_asym["passed"])
        self.assertFalse(res_asym["checks"]["human_proportions"]["passed"])

        # Geometric asymmetry without metadata (shifted +1cm in X)
        shifted = copy.deepcopy(self.fx["body_part"])
        shifted.mesh = translate_mesh(shifted.mesh, 0.01, 0.0, 0.0)
        res_shift = check_anatomy_gates([shifted, self.fx["head_part"]], {"head_to_body_ratio": 7.5})
        self.assertFalse(res_shift["passed"])
        self.assertFalse(res_shift["checks"]["human_proportions"]["passed"])

    def test_floating_or_sunk_feet_fail(self) -> None:
        lifted = copy.deepcopy(self.fx["body_part"])
        lifted.mesh = translate_mesh(lifted.mesh, 0.0, 0.0, 0.05)
        res = check_anatomy_gates([lifted], self.fx["pack_meta"])
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["ground_contact"]["passed"])

        sunk = copy.deepcopy(self.fx["body_part"])
        sunk.mesh = translate_mesh(sunk.mesh, 0.0, 0.0, -0.01)
        res_sunk = check_anatomy_gates([sunk], self.fx["pack_meta"])
        self.assertFalse(res_sunk["passed"])
        self.assertFalse(res_sunk["checks"]["ground_contact"]["passed"])


class TestG3RigAndClothGates(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _build_clean_human_fixture()

    def test_clean_rig_facs_and_cloth_pass(self) -> None:
        res = check_rig_and_cloth_gates(
            self.fx["body_part"],
            self.fx["skeleton"],
            [self.fx["shirt_part"]],
            expression_count=12,
        )
        self.assertTrue(res["passed"], msg=res["failures"])

    def test_wrong_bone_count_or_bad_weights_fail(self) -> None:
        short_skel = Skeleton(
            bones=self.fx["skeleton"].bones[:64],
            inverse_bind_matrices=self.fx["skeleton"].inverse_bind_matrices[:64],
        )
        res_bones = check_rig_and_cloth_gates(self.fx["body_part"], short_skel, [self.fx["shirt_part"]])
        self.assertFalse(res_bones["passed"])
        self.assertFalse(res_bones["checks"]["skin_weight_validity"]["passed"])

        bad_skin = copy.deepcopy(self.fx["body_part"])
        bad_skin.weights[0] = (0.5, 0.5, 0.5, 0.0)  # sum = 1.5
        res_w = check_rig_and_cloth_gates(bad_skin, self.fx["skeleton"], [self.fx["shirt_part"]])
        self.assertFalse(res_w["passed"])
        self.assertFalse(res_w["checks"]["skin_weight_validity"]["passed"])

    def test_missing_or_dead_facs_or_low_expressions_fail(self) -> None:
        missing_skin = copy.deepcopy(self.fx["body_part"])
        del missing_skin.morph_targets[FACS_52_NAMES[0]]
        res_miss = check_rig_and_cloth_gates(missing_skin, self.fx["skeleton"], [self.fx["shirt_part"]])
        self.assertFalse(res_miss["passed"])
        self.assertFalse(res_miss["checks"]["facs_completeness"]["passed"])

        dead_skin = copy.deepcopy(self.fx["body_part"])
        dead_skin.morph_targets[FACS_52_NAMES[3]] = [(0.0, 0.0, 0.0)] * len(dead_skin.mesh.vertices)
        res_dead = check_rig_and_cloth_gates(dead_skin, self.fx["skeleton"], [self.fx["shirt_part"]])
        self.assertFalse(res_dead["passed"])
        self.assertFalse(res_dead["checks"]["facs_completeness"]["passed"])

        res_expr = check_rig_and_cloth_gates(
            self.fx["body_part"],
            self.fx["skeleton"],
            [self.fx["shirt_part"]],
            expression_count=6,
        )
        self.assertFalse(res_expr["passed"])
        self.assertFalse(res_expr["checks"]["facs_completeness"]["passed"])

    def test_cloth_clipping_report_failure_and_pass(self) -> None:
        res_ok = check_rig_and_cloth_gates(
            self.fx["body_part"],
            self.fx["skeleton"],
            cloth_clipping_report={"protruding_pct": 0.12, "max_poke_through_mm": 1.4},
        )
        self.assertTrue(res_ok["passed"], msg=res_ok["failures"])

        res_fail = check_rig_and_cloth_gates(
            self.fx["body_part"],
            self.fx["skeleton"],
            cloth_clipping_report={"protruding_pct": 5.4, "max_poke_through_mm": 6.2},
        )
        self.assertFalse(res_fail["passed"])
        self.assertFalse(res_fail["checks"]["cloth_interpenetration"]["passed"])


class TestG4IdentityGates(unittest.TestCase):
    def test_identity_lock_and_determinism(self) -> None:
        sha = sha256_bytes(b"body-v1")
        res_ok = check_identity_gates(sha, [sha] * 5, True)
        self.assertTrue(res_ok["passed"])

        res_dict_ok = check_identity_gates(sha, {f"o{i}": sha for i in range(6)}, True)
        self.assertTrue(res_dict_ok["passed"])

        # Too few outfits
        res_few = check_identity_gates(sha, [sha] * 4, True)
        self.assertFalse(res_few["passed"])
        self.assertFalse(res_few["checks"]["cross_outfit_lock"]["passed"])

        # Drifted outfit body hash
        drifted = [sha] * 4 + [sha256_bytes(b"body-drifted")]
        res_drift = check_identity_gates(sha, drifted, True)
        self.assertFalse(res_drift["passed"])
        self.assertFalse(res_drift["checks"]["cross_outfit_lock"]["passed"])

        # Non-deterministic roundtrip
        res_rt = check_identity_gates(sha, [sha] * 5, False)
        self.assertFalse(res_rt["passed"])
        self.assertFalse(res_rt["checks"]["roundtrip_determinism"]["passed"])


class TestG5VisualRenderGates(unittest.TestCase):
    def setUp(self) -> None:
        self.portrait_png, self.eye_boxes, self.skin_roi = _render_synthetic_portrait_png(
            skin_hex="#D8A482",
            with_catchlights=True,
            flat_facets=False,
        )
        self.turnaround_png = _render_synthetic_turnaround_png(skin_hex="#D8A482")

    def test_clean_visual_renders_and_glb_on_disk_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_path = root / "portrait.png"
            t_path = root / "turnaround.png"
            g_path = root / "human.glb"
            p_path.write_bytes(self.portrait_png)
            t_path.write_bytes(self.turnaround_png)
            g_path.write_bytes(_make_minimal_valid_glb())

            res = check_visual_render_gates(
                p_path,
                t_path,
                eye_boxes=self.eye_boxes,
                skin_roi=self.skin_roi,
                target_skin_hex="#D8A482",
                glb_path=g_path,
            )
            self.assertTrue(res["passed"], msg=res["failures"])
            chroma = res["checks"]["skin_chromaticity"]["measured"]
            self.assertIn("raw_delta_e_2000", chroma)
            self.assertIn("exposure_normalized_delta_e_2000", chroma)
            self.assertLessEqual(chroma["exposure_normalized_delta_e_2000"], 6.0)

    def test_corrupt_png_and_bad_glb_fail_integrity(self) -> None:
        res_bad_png = check_visual_render_gates(b"NOT A PNG FILE")
        self.assertFalse(res_bad_png["passed"])
        self.assertFalse(res_bad_png["checks"]["proof_file_integrity"]["passed"])

        with tempfile.TemporaryDirectory() as tmp:
            bad_glb = Path(tmp) / "bad.glb"
            bad_glb.write_bytes(b"NOPE" + b"\x00" * 16)
            res = check_visual_render_gates(
                self.portrait_png,
                eye_boxes=self.eye_boxes,
                skin_roi=self.skin_roi,
                glb_path=bad_glb,
            )
            self.assertFalse(res["passed"])
            self.assertFalse(res["checks"]["proof_file_integrity"]["passed"])

    def test_exposure_flat_and_clipped_fail(self) -> None:
        flat_mid = _make_solid_png(64, 64, (128, 128, 128, 255))
        res_flat = check_visual_render_gates(flat_mid)
        self.assertFalse(res_flat["passed"])
        self.assertFalse(res_flat["checks"]["exposure_dynamic_range"]["passed"])

        pure_black = _make_solid_png(64, 64, (0, 0, 0, 255))
        res_blk = check_visual_render_gates(pure_black)
        self.assertFalse(res_blk["checks"]["exposure_dynamic_range"]["passed"])

    def test_missing_catchlights_fail(self) -> None:
        png, eyes, roi = _render_synthetic_portrait_png(with_catchlights=False)
        res = check_visual_render_gates(png, eye_boxes=eyes, skin_roi=roi)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["eye_catchlight_proof"]["passed"])

    def test_flat_faceted_skin_fails_smoothness(self) -> None:
        png, eyes, roi = _render_synthetic_portrait_png(with_catchlights=True, flat_facets=True)
        res = check_visual_render_gates(png, eye_boxes=eyes, skin_roi=roi)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["shading_smoothness"]["passed"])
        self.assertGreater(res["checks"]["shading_smoothness"]["measured"]["facet_score"], 0.12)

    def test_green_or_grey_plastic_skin_fails_chromaticity(self) -> None:
        green_png, eyes, roi = _render_synthetic_portrait_png(skin_hex="#60C070", with_catchlights=True)
        res_green = check_visual_render_gates(green_png, eye_boxes=eyes, skin_roi=roi, target_skin_hex="#D8A482")
        self.assertFalse(res_green["passed"])
        self.assertFalse(res_green["checks"]["skin_chromaticity"]["passed"])
        self.assertFalse(res_green["checks"]["skin_chromaticity"]["measured"]["physiological_gamut_ok"])

        grey_png, eyes_g, roi_g = _render_synthetic_portrait_png(skin_hex="#9A9A9A", with_catchlights=True)
        res_grey = check_visual_render_gates(grey_png, eye_boxes=eyes_g, skin_roi=roi_g, target_skin_hex="#D8A482")
        self.assertFalse(res_grey["passed"])
        self.assertFalse(res_grey["checks"]["skin_chromaticity"]["passed"])


class TestG6RefMatchAndG7SecurityReceiptProof(unittest.TestCase):
    def test_ref_match_gate_disabled_and_enabled(self) -> None:
        res_none = check_ref_match_gate(None)
        self.assertTrue(res_none["passed"])
        self.assertEqual(res_none["checks"]["ref_match"]["measured"]["mode"], "none")

        res_t1_ok = check_ref_match_gate({"enabled": True, "landmark_rmse_iod": 0.032, "palette_delta_e": 4.1})
        self.assertTrue(res_t1_ok["passed"])

        res_t0_ok = check_ref_match_gate({"enabled": True, "silhouette_iou": 0.72, "palette_delta_e": 5.0})
        self.assertTrue(res_t0_ok["passed"])

        res_bad_lm = check_ref_match_gate({"enabled": True, "landmark_rmse_iod": 0.08, "palette_delta_e": 3.0})
        self.assertFalse(res_bad_lm["passed"])

        res_bad_iou = check_ref_match_gate({"enabled": True, "silhouette_iou": 0.50, "palette_delta_e": 3.0})
        self.assertFalse(res_bad_iou["passed"])

        res_bad_pal = check_ref_match_gate({"enabled": True, "landmark_rmse_iod": 0.02, "palette_delta_e": 9.5})
        self.assertFalse(res_bad_pal["passed"])

    def test_receipt_v2_signing_tamper_and_on_disk_rehash(self) -> None:
        fx = _build_clean_human_fixture()
        signing_key = "test-human-factory-hmac-key"

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            renders = pack_dir / "renders"
            renders.mkdir(parents=True)
            (renders / "portrait.png").write_bytes(fx["portrait_png"])
            (renders / "turnaround.png").write_bytes(fx["turnaround_png"])
            (pack_dir / "viewer.html").write_text(fx["viewer_html"], encoding="utf-8")

            report = evaluate_human_pack_gates(
                parts=fx["parts"],
                metadata=fx["pack_meta"],
                skin_part=fx["body_part"],
                skeleton=fx["skeleton"],
                garment_parts=[fx["shirt_part"]],
                expression_count=10,
                primary_body_sha=fx["primary_body_sha"],
                outfit_body_shas=fx["outfit_body_shas"],
                roundtrip_match=True,
                portrait_png=renders / "portrait.png",
                turnaround_png=renders / "turnaround.png",
                eye_boxes=fx["eye_boxes"],
                skin_roi=fx["skin_roi"],
                target_skin_hex="#D8A482",
                documents=[fx["viewer_html"]],
            )
            self.assertTrue(report["passed"], msg=report["failure_packets"])

            receipt = build_human_pack_receipt(
                fx["pack_meta"],
                report,
                fx["file_hashes"],
                signing_key=signing_key,
            )
            self.assertEqual(receipt["tool"], "rattle-human-factory")
            self.assertEqual(receipt["schema_version"], "2.0")
            self.assertEqual(len(receipt["payload_sha256"]), 64)
            self.assertEqual(len(receipt["signature_hmac_sha256"]), 64)

            ok, errs = verify_human_pack_receipt(receipt, signing_key=signing_key, pack_dir=pack_dir)
            self.assertTrue(ok, msg=errs)

            # Wrong HMAC key rejected
            ok_wrong, errs_wrong = verify_human_pack_receipt(receipt, signing_key="wrong-key", pack_dir=pack_dir)
            self.assertFalse(ok_wrong)
            self.assertTrue(any("signature_hmac_sha256" in e for e in errs_wrong))

            # Tampered field rejected
            tampered = copy.deepcopy(receipt)
            tampered["triangles"] = 123456
            ok_tamp, errs_tamp = verify_human_pack_receipt(tampered, signing_key=signing_key, pack_dir=pack_dir)
            self.assertFalse(ok_tamp)
            self.assertTrue(any("payload_sha256" in e for e in errs_tamp))

            # Tampered on-disk file rejected
            (pack_dir / "viewer.html").write_text("<html>tampered</html>", encoding="utf-8")
            ok_disk, errs_disk = verify_human_pack_receipt(receipt, signing_key=signing_key, pack_dir=pack_dir)
            self.assertFalse(ok_disk)
            self.assertTrue(any("file hash mismatch" in e for e in errs_disk))

            # G7 security gate catches CDN leak and tampered receipt
            sec_leak = check_security_gates(
                ['<script src="https://cdn.example.com/lib.js"></script>'],
                receipt=tampered,
                signing_key=signing_key,
            )
            self.assertFalse(sec_leak["passed"])
            self.assertFalse(sec_leak["checks"]["offline_safe"]["passed"])
            self.assertFalse(sec_leak["checks"]["receipt_v2_crypto"]["passed"])

            # PROOF.md generation
            proof_md = render_human_proof_md(
                fx["pack_meta"],
                report,
                receipt,
                render_rel_paths={
                    "Portrait": "renders/portrait.png",
                    "Turnaround": "renders/turnaround.png",
                },
            )
            self.assertIn("tier0-stdlib-pbr", proof_md)
            self.assertIn("![Portrait](renders/portrait.png)", proof_md)
            self.assertIn("![Turnaround](renders/turnaround.png)", proof_md)
            self.assertIn(receipt["payload_sha256"], proof_md)
            self.assertIn("`G1_geometry`", proof_md)
            self.assertIn("`G5_visual_proof`", proof_md)
            self.assertIn("`G7_security_crypto`", proof_md)


class TestAdversarialBrokenHumanGateSuite(unittest.TestCase):
    def test_adversarial_suite_100_percent_catch_rate_zero_fpr(self) -> None:
        suite = run_adversarial_human_gate_suite()
        self.assertTrue(suite["passed"], msg=suite["cases"])
        self.assertEqual(suite["hostile_cases"], 7)
        self.assertEqual(suite["tp"], 7)
        self.assertEqual(suite["fn"], 0)
        self.assertEqual(suite["fp"], 0)
        self.assertEqual(suite["tn"], 1)
        self.assertEqual(suite["catch_rate"], 1.0)
        self.assertEqual(suite["false_positive_rate"], 0.0)

        by_name = {c["name"]: c for c in suite["cases"]}
        expected_cases = {
            "clean_control": (True, None),
            "inside_out_mesh": (False, "G1_geometry.outward_winding"),
            "missing_eye_catchlight": (False, "G5_visual_proof.eye_catchlight_proof"),
            "flat_polygon_facets": (False, "G5_visual_proof.shading_smoothness"),
            "floating_feet": (False, "G2_anatomy.ground_contact"),
            "poking_cloth": (False, "G3_rig_cloth.cloth_interpenetration"),
            "cdn_leak_html": (False, "G7_security_crypto.offline_safe"),
            "tampered_receipt": (False, "G7_security_crypto.receipt_v2_crypto"),
        }
        for name, (exp_win, exp_fail) in expected_cases.items():
            self.assertIn(name, by_name)
            case = by_name[name]
            self.assertEqual(case["actual_win"], exp_win, msg=case)
            self.assertTrue(case["caught_expected"], msg=case)
            if exp_fail is not None:
                self.assertIn(exp_fail, case["failed_checks"], msg=case)


if __name__ == "__main__":
    unittest.main()
