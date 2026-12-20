"""Tests for Rattle Head Morph: sliders, UDIM, OpenXR 68, semantic sampling & photo-fit."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from software_factory import cli
from software_factory.head_morph import (
    ATTRIBUTION_NOTICE,
    IDENTITY_SLIDER_SPECS,
    OPENXR_68_NAMES,
    TEMPORAL_LOSS_TERMS,
    HeadMorphSliders,
    PhotoFitObservation,
    PhotoFitRequest,
    PhotoFitScenario,
    RattleAncestryPalette,
    RattleExpressionClass,
    RattleExpressionSampler,
    RattleIdentitySampler,
    RattlePhotoFitter,
    RattlePresentationClass,
    StdlibMlpDecoder,
    UdimTile,
    apply_head_morph_to_dna,
    demo_head_morph,
    facs_to_openxr_weights,
    head_morph_from_dna,
    morph_head_mesh,
    offset_uvs_to_udim,
    openxr_to_facs_weights,
    presets_for_scenario,
    slider_catalog,
    tile_from_udim_uv,
    udim_tile_for_part,
    verify_head_morph_receipt,
    warmup_cosine_lr,
)
from software_factory.human import HumanDNA
from software_factory.mcp_server import handle_message
from software_factory.mesh import signed_volume, sphere_mesh, translate_mesh


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class HeadMorphTests(unittest.TestCase):
    def test_sliders_roundtrip_udim_and_openxr_68(self) -> None:
        self.assertIn("Apache-2.0", ATTRIBUTION_NOTICE)
        self.assertIn("GNM", ATTRIBUTION_NOTICE)
        self.assertEqual(len(IDENTITY_SLIDER_SPECS), 26)
        self.assertEqual(len(OPENXR_68_NAMES), 68)
        self.assertEqual(len(set(OPENXR_68_NAMES)), 68)

        cat = slider_catalog()
        self.assertEqual(cat["identity_slider_count"], 26)
        self.assertEqual(cat["openxr_channel_count"], 68)
        self.assertEqual(len(cat["udim_tiles"]), 7)

        # Clamping & JSON round-trip
        m = HeadMorphSliders(
            identity={"jaw_width": 9.9, "nose_width": -8.0, "cheekbone_width": 1.25},
            expression={"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "tongueOut": 0.6, "unknown_ch": 1.0},
            pose={"neck_yaw_deg": 120.0, "jaw_open_deg": 12.0},
            translation=(0.01, -0.02, 0.03),
        )
        self.assertEqual(m.identity["jaw_width"], 3.0)
        self.assertEqual(m.identity["nose_width"], -3.0)
        self.assertEqual(m.pose["neck_yaw_deg"], 65.0)
        self.assertNotIn("unknown_ch", m.expression)

        m2 = HeadMorphSliders.from_dict(m.to_dict())
        self.assertEqual(m.morph_hash, m2.morph_hash)

        # OpenXR 68 bidirectional mapping
        oxr = facs_to_openxr_weights(m.expression)
        self.assertEqual(len(oxr), 68)
        self.assertGreater(oxr["tongueTipInterdental"], 0.0)
        back = openxr_to_facs_weights(oxr)
        self.assertAlmostEqual(back["mouthSmileLeft"], 0.8, places=4)

        # UDIM 1001-1007 mapping
        self.assertEqual(udim_tile_for_part("eye_cornea_l"), UdimTile.LEFT_EYE_EXTERIOR)
        self.assertEqual(udim_tile_for_part("teeth"), UdimTile.TEETH_AND_GUMS)
        udim_uvs = offset_uvs_to_udim([(0.25, 0.5)], UdimTile.RIGHT_EYE_INTERIOR)
        self.assertEqual(tile_from_udim_uv(*udim_uvs[0]), int(UdimTile.RIGHT_EYE_INTERIOR))

        # DNA <-> morph round-trip & mesh deformation preserves positive signed volume
        base_dna = HumanDNA()
        updated = apply_head_morph_to_dna(base_dna, m)
        self.assertNotEqual(updated.jaw_width, base_dna.jaw_width)
        recovered = head_morph_from_dna(updated)
        self.assertGreater(recovered.identity["cheekbone_width"], 0.5)

        head = translate_mesh(sphere_mesh(radius=0.115, segments=14), 0.0, 0.0, 1.58)
        morphed = morph_head_mesh(head, m, head_center=(0.0, 0.0, 1.58), head_radius=0.115)
        self.assertEqual(len(morphed.triangles), len(head.triangles))
        self.assertGreater(signed_volume(morphed), 0.0)
        self.assertNotEqual(morphed.vertices, head.vertices)

    def test_semantic_expression_and_identity_samplers_and_custom_mlp(self) -> None:
        es = RattleExpressionSampler()
        self.assertEqual(len(es.expression_names), 20)
        s1 = es.sample_expression(RattleExpressionClass.HAPPY, num_samples=2, seed=42)
        s2 = es.sample_expression("happy", num_samples=2, seed=42)
        self.assertEqual(s1, s2)
        self.assertGreater(s1[0]["mouthSmileLeft"], 0.5)

        # Blending normalization + error checks
        b1 = es.blend_expressions({"happy": 2.0, "surprise": 2.0}, seed=11)
        b2 = es.blend_expressions({RattleExpressionClass.HAPPY: 0.5, RattleExpressionClass.SURPRISE: 0.5}, seed=11)
        self.assertEqual(b1, b2)
        with self.assertRaises(ValueError):
            es.blend_expressions({})
        with self.assertRaises(ValueError):
            es.blend_expressions({"happy": -0.5})
        with self.assertRaises(ValueError):
            es.blend_expressions({"happy": 0.0})

        rand_exprs = es.randomize_expressions(num_samples=3, max_categories=3, seed=5)
        self.assertEqual(len(rand_exprs), 3)

        # Identity sampler & blender
        ids = RattleIdentitySampler()
        explained = ids.explain_classes()
        self.assertIn("presentation", explained)
        self.assertIn("palette", explained)
        id1 = ids.sample_identity(RattlePresentationClass.FEMININE, RattleAncestryPalette.ASIAN, seed=9)[0]
        id2 = ids.sample_identity("female", "east_asian", seed=9)[0]
        self.assertEqual(id1["morph"].morph_hash, id2["morph"].morph_hash)
        blended_id = ids.blend_identities({"feminine": 0.6, "masculine": 0.4}, {"white": 0.5, "black": 0.5}, seed=3)[0]
        self.assertTrue(blended_id["dna_patch"]["skin_hex"].startswith("#"))

        # Custom JSON MLP decoder validation + inference
        with tempfile.TemporaryDirectory() as td:
            dec_path = Path(td) / "decoder.json"
            dec_path.write_text(
                json.dumps({
                    "latent_dim": 2,
                    "condition_dim": 3,
                    "layers": [
                        {"kernel": [[0.2, 0.1], [0.1, 0.2], [0.5, 0.0], [0.0, 0.5], [0.2, 0.2]], "bias": [0.1, 0.1], "activation": "relu"},
                        {"kernel": [[0.5, 0.5], [0.5, 0.5]], "bias": [0.2, 0.3], "activation": "linear"},
                    ],
                }),
                encoding="utf-8",
            )
            dec = StdlibMlpDecoder.from_json_file(dec_path)
            out = dec.predict([0.0, 0.0], [1.0, 0.0, 0.0])
            self.assertEqual(len(out), 2)
            custom_sampler = RattleExpressionSampler.from_custom_file(dec_path)
            vec = custom_sampler.sample_expression(0, seed=1)[0]
            self.assertTrue(vec)

            with self.assertRaises(ValueError):
                StdlibMlpDecoder(latent_dim=2, condition_dim=2, layers=[([[1.0]] * 4, [0.0], "sigmoid")])

    def test_photo_fit_interface_scenarios_receipt_cli_and_mcp(self) -> None:
        # Scenario presets & warmup-cosine schedule
        for sc in PhotoFitScenario:
            stages = presets_for_scenario(sc)
            self.assertGreaterEqual(len(stages), 1)
            if sc != PhotoFitScenario.SINGLE_PERSON_VIDEO:
                for st in stages:
                    self.assertEqual(st.disabled_terms, TEMPORAL_LOSS_TERMS)
        self.assertAlmostEqual(warmup_cosine_lr(0, 100), 1e-3, places=6)
        self.assertAlmostEqual(warmup_cosine_lr(100, 100), 6e-4, places=6)

        # End-to-end demo + receipt verification + tamper rejection
        demo = demo_head_morph(seed=7)
        self.assertEqual(demo["verdict"], "win")
        pf = demo["photo_fit"]
        self.assertTrue(pf["receipt_verified"])
        ok, errs = verify_head_morph_receipt(pf["receipt"])
        self.assertTrue(ok, errs)

        tampered = dict(pf["receipt"])
        tampered["morph_hash"] = "0000000000000000"
        ok_bad, errs_bad = verify_head_morph_receipt(tampered)
        self.assertFalse(ok_bad)
        self.assertTrue(errs_bad)

        # Scenario cardinality error fails closed
        bad_req = PhotoFitRequest(observations=[], scenario=PhotoFitScenario.SINGLE_PERSON_IMAGE)
        bad_res = RattlePhotoFitter().fit(bad_req)
        self.assertEqual(bad_res["verdict"], "rejected")

        # Pluggable PhotoFitBackend protocol test
        class MockBackend:
            name = "mock-tier1-regressor"

            def predict_initial_morph(self, observation: PhotoFitObservation) -> HeadMorphSliders:
                return HeadMorphSliders(identity={"jaw_width": 0.4}, expression={"mouthSmileLeft": 0.5})

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            demo_with_files = demo_head_morph(out_dir=d, seed=3)
            ref_png = d / "ref_portrait.png"
            self.assertTrue(ref_png.is_file())
            custom_fit = RattlePhotoFitter(backend=MockBackend()).fit(
                PhotoFitRequest(
                    observations=[PhotoFitObservation(image_path=ref_png)],
                    scenario=PhotoFitScenario.SINGLE_PERSON_IMAGE,
                    max_iters=4,
                    signing_key="hmac-secret",
                )
            )
            self.assertEqual(custom_fit["verdict"], "win")
            self.assertEqual(custom_fit["backend"], "mock-tier1-regressor")
            ok_hmac, _ = verify_head_morph_receipt(custom_fit["receipt"], signing_key="hmac-secret")
            self.assertTrue(ok_hmac)
            ok_wrong, _ = verify_head_morph_receipt(custom_fit["receipt"], signing_key="wrong-key")
            self.assertFalse(ok_wrong)

        # CLI & MCP checks
        rc, out, _ = _run_cli(["human", "morph", "--blend", "happy=0.6", "--blend", "surprise=0.4", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["verdict"], "win")
        self.assertEqual(len(parsed["openxr_weights"]), 68)

        mcp_res = handle_message({
            "jsonrpc": "2.0",
            "id": 41,
            "method": "tools/call",
            "params": {"name": "human_head_morph", "arguments": {"expression": "wink_left", "seed": 2}},
        })
        self.assertFalse(mcp_res["result"]["isError"])
        self.assertEqual(mcp_res["result"]["structuredContent"]["verdict"], "win")
        self.assertEqual(len(mcp_res["result"]["structuredContent"]["openxr_weights"]), 68)


if __name__ == "__main__":
    unittest.main()
