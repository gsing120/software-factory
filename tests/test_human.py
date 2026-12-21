"""Unit and end-to-end verification tests for the One-Sentence Photoreal Human Factory lane."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from software_factory.human import (
    DEFAULT_HUMAN_OUTFITS,
    DEMO_SENTENCE,
    HumanDNA,
    build_human_model,
    build_outfit_specs_for_dna,
    build_photoreal_human_pack,
    compile_sentence_to_dna,
    demo_human,
    human_doctor,
    load_dna,
    match_reference_images,
    render_human_view,
    save_dna,
    verify_human_pack,
)
from software_factory.mesh import count_non_manifold_edges, signed_volume
from software_factory.rigging import FACS_52_NAMES, HUMANOID_BONE_COUNT, validate_skin_weights
from software_factory.scene import check_offline_safe
from software_factory.visual_gates import (
    _measure_geometric_cloth_clipping,
    check_ref_match_gate,
    verify_human_pack_receipt,
)


class TestHumanDNAAndCompiler(unittest.TestCase):
    def test_dna_has_80_plus_parameters_and_roundtrips(self) -> None:
        dna = HumanDNA()
        data = dna.to_dict()
        self.assertGreaterEqual(len(data), 80)

        with tempfile.TemporaryDirectory() as td:
            p = save_dna(dna, Path(td) / "dna.json")
            reloaded = load_dna(p)
            self.assertEqual(dna.character_id, reloaded.character_id)
            self.assertEqual(dna.to_dict(), reloaded.to_dict())

    def test_dna_clamps_invalid_bounds(self) -> None:
        dna = HumanDNA(
            age=150.0,
            height=4.0,
            head_size=3.0,
            gender_presentation="invalid_gender",
            hair_style="not_a_style",
            lighting_preset="unknown_light",
            skin_hex="bad_hex",
        )
        self.assertEqual(dna.age, 85.0)
        self.assertEqual(dna.height, 2.10)
        self.assertLessEqual(dna.head_size, 1.12)
        self.assertEqual(dna.gender_presentation, "androgynous")
        self.assertEqual(dna.hair_style, "short_crop")
        self.assertEqual(dna.lighting_preset, "rembrandt")
        self.assertTrue(dna.skin_hex.startswith("#"))

    def test_compile_sentence_diverse_prompts_and_determinism(self) -> None:
        d1 = compile_sentence_to_dna(DEMO_SENTENCE, seed=0)
        d2 = compile_sentence_to_dna(DEMO_SENTENCE, seed=0)
        self.assertEqual(d1.character_id, d2.character_id)
        self.assertEqual(d1.age, 34.0)
        self.assertEqual(d1.ethnicity_hint, "east_african")
        self.assertEqual(d1.hair_style, "tight_coils")
        self.assertEqual(d1.expression, "warm_smile")
        self.assertEqual(d1.lighting_preset, "rembrandt")
        self.assertEqual(d1.primary_weave, "wool")
        self.assertEqual(d1.primary_top_hex, "#393F47")
        self.assertEqual(d1.primary_accent_hex, "#A84A2C")

        icelandic = compile_sentence_to_dna(
            "28-year-old Icelandic woman with freckles, long wavy blonde hair, emerald eyes, navy wool coat, butterfly studio lighting"
        )
        self.assertEqual(icelandic.age, 28.0)
        self.assertEqual(icelandic.gender_presentation, "feminine")
        self.assertEqual(icelandic.ethnicity_hint, "nordic")
        self.assertEqual(icelandic.hair_style, "long_wavy")
        self.assertEqual(icelandic.lighting_preset, "butterfly")
        self.assertGreaterEqual(icelandic.freckle_density, 0.50)
        self.assertLess(icelandic.melanin, d1.melanin)

        sailor = compile_sentence_to_dna(
            "62-year-old weathered Mediterranean man, silver hair, full beard, determined expression, split lighting"
        )
        self.assertEqual(sailor.age, 62.0)
        self.assertEqual(sailor.gender_presentation, "masculine")
        self.assertEqual(sailor.facial_hair, "full_beard")
        self.assertEqual(sailor.expression, "determined")
        self.assertEqual(sailor.lighting_preset, "split")
        self.assertGreaterEqual(sailor.graying_ratio, 0.70)

    def test_compile_sentence_handles_empty_and_weird_input(self) -> None:
        for weird in ("", "   ", "??? ### 12345 🚀", "a" * 500):
            dna = compile_sentence_to_dna(weird)
            self.assertIsInstance(dna, HumanDNA)
            self.assertEqual(len(dna.character_id), 16)


class TestHumanModelRigClothAndIdentity(unittest.TestCase):
    def test_build_human_model_geometry_rig_facs_cloth_and_5_outfits(self) -> None:
        dna = compile_sentence_to_dna(DEMO_SENTENCE)
        specs = build_outfit_specs_for_dna(dna, count=5)
        self.assertEqual(len(specs), 5)
        self.assertEqual(len(DEFAULT_HUMAN_OUTFITS), 4)

        primary = build_human_model(dna, outfit=specs[0], subdiv_level=1, texture_res=64, bake_textures=True)

        # 1. Every part is watertight manifold with strictly positive outward volume & valid attributes
        part_names = {p.name for p in primary.parts}
        for required in (
            "body_skin",
            "eye_sclera_l",
            "eye_sclera_r",
            "eye_iris_l",
            "eye_iris_r",
            "eye_cornea_l",
            "eye_cornea_r",
            "eyebrow_strands_l",
            "eyebrow_strands_r",
            "eyelash_strands_l",
            "eyelash_strands_r",
            "scalp_undercoat",
            "teeth_upper",
            "teeth_lower",
            "hair_volume",
            "garment_collar",
            "garment_top",
            "garment_sleeve_l",
            "garment_sleeve_r",
            "garment_pelvis",
            "garment_trouser_l",
            "garment_trouser_r",
            "garment_shoe_l",
            "garment_shoe_r",
        ):
            self.assertIn(required, part_names)

        for part in primary.parts:
            self.assertEqual(count_non_manifold_edges(part.mesh), 0, f"{part.name} has non-manifold edges")
            self.assertGreater(signed_volume(part.mesh), 0.0, f"{part.name} is not outward-oriented")
            self.assertEqual(len(part.normals), len(part.mesh.vertices))
            self.assertEqual(len(part.uvs), len(part.mesh.vertices))
            self.assertEqual(len(part.tangents), len(part.mesh.vertices))

        # 2. Exact 65-bone skeleton + validated normalized skin weights
        self.assertEqual(len(primary.skeleton.bones), HUMANOID_BONE_COUNT)
        skin_part = primary.body_parts[0]
        sw_ok, sw_errs = validate_skin_weights(skin_part.joints, skin_part.weights, HUMANOID_BONE_COUNT)
        self.assertTrue(sw_ok, f"Invalid skin weights: {sw_errs[:3]}")

        # 3. Exact 52 non-zero FACS blendshape targets
        self.assertEqual(set(skin_part.morph_targets.keys()), set(FACS_52_NAMES))
        for fname in FACS_52_NAMES:
            deltas = skin_part.morph_targets[fname]
            self.assertEqual(len(deltas), len(skin_part.mesh.vertices))
            max_mag = max((dx * dx + dy * dy + dz * dz) ** 0.5 for dx, dy, dz in deltas)
            self.assertGreater(max_mag, 1e-5, f"FACS target {fname} is dead/zero")

        # 4. Cloth clipping < 0.25% & <= 3.0 mm (checked independently via visual_gates)
        self.assertLess(primary.cloth_clipping_report["protruding_pct"], 0.25)
        self.assertLessEqual(primary.cloth_clipping_report["max_poke_through_mm"], 3.0)
        direct_clip = _measure_geometric_cloth_clipping(skin_part, primary.garment_parts)
        self.assertLess(direct_clip["protruding_pct"], 0.25)
        self.assertLessEqual(direct_clip["max_poke_through_mm"], 3.0)

        # 5. Ground contact flush at z = 0.0
        for p in primary.parts:
            if p.category in ("body", "footwear"):
                z_min = min(v[2] for v in p.mesh.vertices)
                self.assertLessEqual(abs(z_min), 0.002, f"{p.name} ground contact z_min={z_min}")

        # 6. Cross-outfit identity lock across all 5 outfits
        for spec in specs[1:]:
            variant = build_human_model(
                dna,
                outfit=spec,
                subdiv_level=1,
                texture_res=64,
                bake_textures=False,
                shared_body=primary,
            )
            self.assertEqual(variant.body_geometry_sha256, primary.body_geometry_sha256)
            self.assertLess(variant.cloth_clipping_report["protruding_pct"], 0.25)
            self.assertLessEqual(variant.cloth_clipping_report["max_poke_through_mm"], 3.0)


class TestReferenceImageInversion(unittest.TestCase):
    def test_match_reference_images_on_rendered_portrait(self) -> None:
        dna_ref = compile_sentence_to_dna(
            "30-year-old Mediterranean woman, warm smile, short crop brown hair, Rembrandt portrait"
        )
        with tempfile.TemporaryDirectory() as td:
            ref_png = Path(td) / "ref_portrait.png"
            render_human_view(dna_ref, view="portrait", out_path=ref_png, width=256, height=256, texture_res=64)
            self.assertTrue(ref_png.is_file())

            matched_dna, report = match_reference_images([ref_png], max_iters=10)
            self.assertIsInstance(matched_dna, HumanDNA)
            self.assertTrue(report["enabled"])
            self.assertEqual(report["mode"], "tier0-stdlib-inversion")
            self.assertLessEqual(report["palette_delta_e"], 6.0)
            self.assertGreaterEqual(report["silhouette_iou"], 0.65)

            g6 = check_ref_match_gate(report)
            self.assertTrue(g6["passed"], f"G6 ref match gate failed: {g6}")


class TestEndToEndDemoHumanAndCryptoVerification(unittest.TestCase):
    def test_human_doctor(self) -> None:
        doc = human_doctor()
        self.assertTrue(doc["tier0_built_in"]["available"])
        self.assertTrue(doc["tier0_built_in"]["zero_third_party_deps"])
        self.assertIn("blender", doc["tier1_optional_external"])

    def test_demo_human_end_to_end_under_15s_and_passes_all_g1_to_g7_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "human_pack"
            t0 = time.perf_counter()
            result = demo_human(out_dir=out_dir, subdiv_level=1, texture_res=128)
            wall_s = time.perf_counter() - t0

            # Strict < 15s runtime budget
            self.assertLess(wall_s, 15.0, f"demo_human took {wall_s:.2f}s (limit < 15.0s)")

            # 100% G1-G7 pass & win verdict
            self.assertEqual(result["verdict"], "win", f"Failures: {result['quality_report']['failure_packets']}")
            self.assertTrue(result["passed"])
            self.assertTrue(result["receipt_verified"])
            self.assertEqual(result["receipt_errors"], [])
            self.assertEqual(result["quality_report"]["failure_packets"], [])
            for gid in (
                "G1_geometry",
                "G2_anatomy",
                "G3_rig_cloth",
                "G4_identity",
                "G5_visual_proof",
                "G6_ref_match",
                "G7_security_crypto",
            ):
                self.assertTrue(
                    result["quality_report"]["gates"][gid]["passed"],
                    f"Gate {gid} failed: {result['quality_report']['gates'][gid]}",
                )

            # All expected pack files exist and are non-empty
            expected_files = [
                out_dir / "dna.json",
                out_dir / "character.glb",
                out_dir / "character.obj",
                out_dir / "character.mtl",
                out_dir / "character.stl",
                out_dir / "viewer.html",
                out_dir / "quality_report.json",
                out_dir / "PROOF.md",
                out_dir / "receipt.json",
                out_dir / "renders" / "hero_portrait_85mm.png",
                out_dir / "renders" / "turnaround_sheet.png",
                out_dir / "renders" / "eye_skin_closeup.png",
                out_dir / "renders" / "expressions_10x.png",
                out_dir / "renders" / "outfits_5x.png",
                out_dir / "textures" / "skin_albedo.png",
                out_dir / "textures" / "skin_normal.png",
                out_dir / "textures" / "skin_orm.png",
                out_dir / "textures" / "skin_sss.png",
                out_dir / "textures" / "eye_iris.png",
                out_dir / "textures" / "eye_sclera.png",
                out_dir / "textures" / "hair_albedo.png",
                out_dir / "textures" / "hair_alpha.png",
                out_dir / "textures" / "hair_tangent.png",
                out_dir / "textures" / "fabric_albedo.png",
                out_dir / "textures" / "fabric_normal.png",
                out_dir / "textures" / "fabric_orm.png",
            ]
            for fp in expected_files:
                self.assertTrue(fp.is_file(), f"Missing pack artifact: {fp}")
                self.assertGreater(fp.stat().st_size, 0, f"Empty pack artifact: {fp}")

            outfit_glbs = sorted((out_dir / "outfits").glob("*.glb"))
            self.assertEqual(len(outfit_glbs), 5)

            # Offline safety (zero external URLs)
            viewer_text = (out_dir / "viewer.html").read_text(encoding="utf-8")
            proof_text = (out_dir / "PROOF.md").read_text(encoding="utf-8")
            offline_ok, violations = check_offline_safe(viewer_text, proof_text)
            self.assertTrue(offline_ok, f"Offline URL leak: {violations}")

            # Offline Receipt v2.0 verification
            receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
            ok_rec, rec_errs = verify_human_pack_receipt(receipt, pack_dir=out_dir)
            self.assertTrue(ok_rec, f"Offline receipt verify failed: {rec_errs}")

            verify_res = verify_human_pack(out_dir)
            self.assertTrue(verify_res["verified"])

            # Tamper detection: mutating viewer.html must break offline receipt verification
            (out_dir / "viewer.html").write_text(viewer_text + "\n<!-- tampered -->", encoding="utf-8")
            ok_tampered, tamper_errs = verify_human_pack_receipt(receipt, pack_dir=out_dir)
            self.assertFalse(ok_tampered)
            self.assertTrue(any("viewer.html" in e for e in tamper_errs))

    def test_signed_pack_with_hmac_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "signed_pack"
            key = "test-human-signing-key-2026"
            res = build_photoreal_human_pack(
                "30-year-old Indian woman, warm smile, braids, amber eyes, olive blazer, Rembrandt studio portrait",
                out_dir=out_dir,
                subdiv_level=1,
                texture_res=64,
                signing_key=key,
            )
            self.assertEqual(res["verdict"], "win")
            self.assertIn("signature_hmac_sha256", res["receipt"])
            v_ok = verify_human_pack(out_dir, signing_key=key)
            self.assertTrue(v_ok["verified"])
            v_bad = verify_human_pack(out_dir, signing_key="wrong-key")
            self.assertFalse(v_bad["verified"])


if __name__ == "__main__":
    unittest.main()
