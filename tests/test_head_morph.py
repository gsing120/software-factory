"""Tests for Rattle Head Morph: sliders, UDIM, OpenXR 68, semantic sampling & photo-fit."""

from __future__ import annotations

import contextlib
import io
import json
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from software_factory import cli
from software_factory.head_morph import (
    ATTRIBUTION_NOTICE,
    IDENTITY_SLIDER_SPECS,
    OPENXR_68_NAMES,
    TEMPORAL_LOSS_TERMS,
    XR_ANDROID_68_NAMES,
    ChunkSampler,
    EyeLookConverter,
    EyeWinkPostprocessor,
    HeadMorphSliders,
    LinearMorphModel,
    PhotoFitObservation,
    PhotoFitRequest,
    PhotoFitScenario,
    RattleAncestryPalette,
    RattleExpressionClass,
    RattleExpressionSampler,
    RattleIdentitySampler,
    RattlePhotoFitter,
    RattlePresentationClass,
    SelectiveSmoothingPostprocessor,
    StdlibMlpDecoder,
    TonguePostprocessor,
    UdimTile,
    UniformFrameSampler,
    apply_head_morph_to_dna,
    axis_angle_to_rotation_matrix,
    canonical_face_landmarks_3d,
    demo_head_morph,
    eyeball_collision_loss,
    facs_to_openxr_weights,
    facs_to_xr_android_68,
    head_morph_from_dna,
    iter_chunks,
    landmark_reprojection_loss,
    morph_head_mesh,
    normalize_landmark_weights,
    offset_uvs_to_udim,
    openxr_to_facs_weights,
    pixel_reprojection_metric,
    presets_for_scenario,
    regularized_least_squares,
    rotation_matrix_to_axis_angles,
    slider_catalog,
    split_triangles_by_tile,
    temporal_smoothness_loss,
    tile_from_udim_uv,
    udim_tile_for_part,
    uniform_frame_indices,
    verify_head_morph_receipt,
    vertex_group_indices,
    vertex_group_mask,
    vertices_and_landmarks,
    warmup_cosine_lr,
    xr_android_68_to_facs,
)
from software_factory.human import HumanDNA
from software_factory.mcp_server import handle_message
from software_factory.mesh import signed_volume, sphere_mesh, translate_mesh
from software_factory.rigging import FACS_52_NAMES


def _make_npy_bytes(
    *,
    version: tuple[int, int],
    descr: str,
    shape: tuple[int, ...],
    payload: bytes,
    fortran_order: bool = False,
) -> bytes:
    """Build a spec-compliant NumPy .npy binary buffer (v1.0, v2.0, or v3.0) using stdlib only."""
    header_dict = f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}"
    major, minor = version
    if (major, minor) == (1, 0):
        raw_hdr = header_dict.encode("latin1")
        pad = (64 - ((10 + len(raw_hdr) + 1) % 64)) % 64
        hdr = raw_hdr + b" " * pad + b"\n"
        return b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(hdr)) + hdr + payload
    if (major, minor) in ((2, 0), (3, 0)):
        enc = "utf-8" if major == 3 else "latin1"
        raw_hdr = header_dict.encode(enc)
        pad = (64 - ((12 + len(raw_hdr) + 1) % 64)) % 64
        hdr = raw_hdr + b" " * pad + b"\n"
        return b"\x93NUMPY" + bytes((major, minor)) + struct.pack("<I", len(hdr)) + hdr + payload
    raise ValueError(f"Unsupported version {version}")


def _write_npz(path: Path, arrays: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, raw in arrays.items():
            zf.writestr(f"{name}.npy", raw)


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

    def test_identity_sampler_decoder_invocation_and_randomize_identities(self) -> None:
        # 2 latent + 9 condition (3 presentation + 6 palette) -> 4 identity sliders
        latent_dim = 2
        cond_dim = len(RattlePresentationClass) + len(RattleAncestryPalette)
        in_dim = latent_dim + cond_dim
        kernel = [[0.0, 0.0, 0.0, 0.0] for _ in range(in_dim)]
        # Presentation FEMININE (cond idx 0 -> row 2) drives slider 0 ("head_scale") = +1.5
        kernel[latent_dim + int(RattlePresentationClass.FEMININE)][0] = 1.5
        # Palette ASIAN (cond idx 3 + 1 = 4 -> row 6) drives slider 1 ("jaw_width") = -1.25
        kernel[latent_dim + len(RattlePresentationClass) + int(RattleAncestryPalette.ASIAN)][1] = -1.25
        # Bias drives slider 2 ("jaw_angle") = 4.5 (should clamp to +3.0) and slider 3 ("chin_length") = -0.4
        bias = [0.0, 0.0, 4.5, -0.4]
        dec = StdlibMlpDecoder(latent_dim=latent_dim, condition_dim=cond_dim, layers=[(kernel, bias, "linear")])

        sampler = RattleIdentitySampler(decoder=dec)
        sample = sampler.sample_identity(
            RattlePresentationClass.FEMININE,
            RattleAncestryPalette.ASIAN,
            num_samples=1,
            seed=12,
            latent_scale=0.0,
        )[0]
        morph = sample["morph"]
        self.assertAlmostEqual(morph.identity[IDENTITY_SLIDER_SPECS[0].name], 1.5, places=4)
        self.assertAlmostEqual(morph.identity[IDENTITY_SLIDER_SPECS[1].name], -1.25, places=4)
        self.assertAlmostEqual(morph.identity[IDENTITY_SLIDER_SPECS[2].name], 3.0, places=4)
        self.assertAlmostEqual(morph.identity[IDENTITY_SLIDER_SPECS[3].name], -0.4, places=4)
        self.assertTrue(sample["dna_patch"]["skin_hex"].startswith("#"))

        # Blending with custom decoder combines condition weights proportionally
        blended = sampler.blend_identities(
            {RattlePresentationClass.FEMININE: 0.5, RattlePresentationClass.MASCULINE: 0.5},
            {RattleAncestryPalette.ASIAN: 0.5, RattleAncestryPalette.WHITE: 0.5},
            num_samples=1,
            seed=3,
            latent_scale=0.0,
        )[0]
        self.assertAlmostEqual(blended["morph"].identity[IDENTITY_SLIDER_SPECS[0].name], 0.75, places=4)
        self.assertAlmostEqual(blended["morph"].identity[IDENTITY_SLIDER_SPECS[1].name], -0.625, places=4)

        # randomize_identities determinism, count, bounds, and error handling
        default_sampler = RattleIdentitySampler()
        r1 = default_sampler.randomize_identities(num_samples=4, max_categories=3, seed=99)
        r2 = default_sampler.randomize_identities(4, 3, 99)
        self.assertEqual(len(r1), 4)
        self.assertEqual([x["morph"].morph_hash for x in r1], [x["morph"].morph_hash for x in r2])
        self.assertGreater(len({x["morph"].morph_hash for x in r1}), 1)
        r_dec = sampler.randomize_identities(num_samples=2, max_categories=2, seed=5)
        self.assertEqual(len(r_dec), 2)
        with self.assertRaises(ValueError):
            default_sampler.randomize_identities(num_samples=0)
        with self.assertRaises(ValueError):
            default_sampler.randomize_identities(num_samples=1, max_categories=0)

    def test_stdlib_mlp_decoder_from_npz_versions_and_validation(self) -> None:
        # 2-layer MLP: (latent=2, cond=3) -> hidden=2 (relu) -> out=2 (linear)
        k0 = [[1.0, -1.0], [0.5, 0.5], [0.2, 0.3], [-0.4, 0.8], [0.1, -0.2]]
        b0 = [0.1, -0.2]
        k1 = [[0.5, -0.5], [0.25, 0.75]]
        b1 = [0.3, 0.4]
        ref_dec = StdlibMlpDecoder(latent_dim=2, condition_dim=3, layers=[(k0, b0, "relu"), (k1, b1, "linear")])
        expected = ref_dec.predict([0.5, -0.25], [1.0, 0.0, 0.5])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # 1) .npy v1.0 with float32 (<f4) + |S6 activations
            p_v1 = d / "dec_v1.npz"
            _write_npz(p_v1, {
                "latent_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "condition_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 3)),
                "activations": _make_npy_bytes(
                    version=(1, 0), descr="|S6", shape=(2,), payload=b"relu\x00\x00linear"
                ),
                "kernel_0": _make_npy_bytes(
                    version=(1, 0), descr="<f4", shape=(5, 2),
                    payload=struct.pack("<10f", *[v for row in k0 for v in row]),
                ),
                "bias_0": _make_npy_bytes(
                    version=(1, 0), descr="<f4", shape=(2,), payload=struct.pack("<2f", *b0),
                ),
                "kernel_1": _make_npy_bytes(
                    version=(1, 0), descr="<f4", shape=(2, 2),
                    payload=struct.pack("<4f", *[v for row in k1 for v in row]),
                ),
                "bias_1": _make_npy_bytes(
                    version=(1, 0), descr="<f4", shape=(2,), payload=struct.pack("<2f", *b1),
                ),
            })
            dec_v1 = StdlibMlpDecoder.from_npz_file(p_v1)
            out_v1 = dec_v1.predict([0.5, -0.25], [1.0, 0.0, 0.5])
            for a, b in zip(out_v1, expected):
                self.assertAlmostEqual(a, b, places=5)

            # Auto-dispatch via RattleExpressionSampler / RattleIdentitySampler
            self.assertTrue(RattleExpressionSampler.from_custom_file(p_v1).sample_expression(0, seed=1)[0])
            self.assertEqual(len(RattleIdentitySampler.from_custom_file(p_v1).sample_identity(0, 0, seed=1)), 1)

            # 2) .npy v2.0 with float64 (<f8) + <U6 unicode activations
            p_v2 = d / "dec_v2.npz"
            act_u6 = "relu\x00\x00".encode("utf-32-le") + "linear".encode("utf-32-le")
            _write_npz(p_v2, {
                "latent_dim": _make_npy_bytes(version=(2, 0), descr="<i8", shape=(1,), payload=struct.pack("<q", 2)),
                "condition_dim": _make_npy_bytes(version=(2, 0), descr="<i8", shape=(1,), payload=struct.pack("<q", 3)),
                "activations": _make_npy_bytes(version=(2, 0), descr="<U6", shape=(2,), payload=act_u6),
                "kernel_0": _make_npy_bytes(
                    version=(2, 0), descr="<f8", shape=(5, 2),
                    payload=struct.pack("<10d", *[v for row in k0 for v in row]),
                ),
                "bias_0": _make_npy_bytes(
                    version=(2, 0), descr="<f8", shape=(2,), payload=struct.pack("<2d", *b0),
                ),
                "kernel_1": _make_npy_bytes(
                    version=(2, 0), descr="<f8", shape=(2, 2),
                    payload=struct.pack("<4d", *[v for row in k1 for v in row]),
                ),
                "bias_1": _make_npy_bytes(
                    version=(2, 0), descr="<f8", shape=(2,), payload=struct.pack("<2d", *b1),
                ),
            })
            out_v2 = StdlibMlpDecoder.from_npz_file(p_v2).predict([0.5, -0.25], [1.0, 0.0, 0.5])
            for a, b in zip(out_v2, expected):
                self.assertAlmostEqual(a, b, places=10)

            # 3) .npy v3.0 with Fortran-order 2D kernel
            p_v3 = d / "dec_v3.npz"
            k0_col_major = [k0[r][c] for c in range(2) for r in range(5)]
            _write_npz(p_v3, {
                "latent_dim": _make_npy_bytes(version=(3, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "condition_dim": _make_npy_bytes(version=(3, 0), descr="<i4", shape=(), payload=struct.pack("<i", 3)),
                "activations": _make_npy_bytes(
                    version=(3, 0), descr="|S6", shape=(2,), payload=b"relu\x00\x00linear"
                ),
                "kernel_0": _make_npy_bytes(
                    version=(3, 0), descr="<f4", shape=(5, 2), fortran_order=True,
                    payload=struct.pack("<10f", *k0_col_major),
                ),
                "bias_0": _make_npy_bytes(
                    version=(3, 0), descr="<f4", shape=(2,), payload=struct.pack("<2f", *b0),
                ),
                "kernel_1": _make_npy_bytes(
                    version=(3, 0), descr="<f4", shape=(2, 2),
                    payload=struct.pack("<4f", *[v for row in k1 for v in row]),
                ),
                "bias_1": _make_npy_bytes(
                    version=(3, 0), descr="<f4", shape=(2,), payload=struct.pack("<2f", *b1),
                ),
            })
            out_v3 = StdlibMlpDecoder.from_npz_file(p_v3).predict([0.5, -0.25], [1.0, 0.0, 0.5])
            for a, b in zip(out_v3, expected):
                self.assertAlmostEqual(a, b, places=5)

            # Validation failures: bad activation, NaN weight, non-zip, big-endian dtype
            bad_act = d / "bad_act.npz"
            _write_npz(bad_act, {
                "latent_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "condition_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "activations": _make_npy_bytes(version=(1, 0), descr="|S7", shape=(1,), payload=b"sigmoid"),
                "kernel_0": _make_npy_bytes(version=(1, 0), descr="<f4", shape=(4, 1), payload=struct.pack("<4f", 1, 1, 1, 1)),
                "bias_0": _make_npy_bytes(version=(1, 0), descr="<f4", shape=(1,), payload=struct.pack("<f", 0.0)),
            })
            with self.assertRaises(ValueError):
                StdlibMlpDecoder.from_npz_file(bad_act)

            bad_nan = d / "bad_nan.npz"
            _write_npz(bad_nan, {
                "latent_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "condition_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "activations": _make_npy_bytes(version=(1, 0), descr="|S6", shape=(1,), payload=b"linear"),
                "kernel_0": _make_npy_bytes(
                    version=(1, 0), descr="<f4", shape=(4, 1), payload=struct.pack("<4f", float("nan"), 0.0, 0.0, 0.0)
                ),
                "bias_0": _make_npy_bytes(version=(1, 0), descr="<f4", shape=(1,), payload=struct.pack("<f", 0.0)),
            })
            with self.assertRaises(ValueError):
                StdlibMlpDecoder.from_npz_file(bad_nan)

            bad_be = d / "bad_be.npz"
            _write_npz(bad_be, {
                "latent_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "condition_dim": _make_npy_bytes(version=(1, 0), descr="<i4", shape=(), payload=struct.pack("<i", 2)),
                "activations": _make_npy_bytes(version=(1, 0), descr="|S6", shape=(1,), payload=b"linear"),
                "kernel_0": _make_npy_bytes(version=(1, 0), descr=">f4", shape=(4, 1), payload=struct.pack(">4f", 1, 1, 1, 1)),
                "bias_0": _make_npy_bytes(version=(1, 0), descr="<f4", shape=(1,), payload=struct.pack("<f", 0.0)),
            })
            with self.assertRaises(ValueError):
                StdlibMlpDecoder.from_npz_file(bad_be)

            not_zip = d / "not_a_zip.npz"
            not_zip.write_bytes(b"plain text not a zip")
            with self.assertRaises(ValueError):
                StdlibMlpDecoder.from_npz_file(not_zip)

    def test_xr_android_68_canonical_names_and_bidirectional_mapping(self) -> None:
        # Backward compatibility of legacy OPENXR_68_NAMES
        self.assertIn("tongueTipInterdental", OPENXR_68_NAMES)
        self.assertEqual(len(OPENXR_68_NAMES), 68)

        # Canonical Khronos XR_ANDROID_face_tracking 68-channel table
        self.assertEqual(len(XR_ANDROID_68_NAMES), 68)
        self.assertEqual(len(set(XR_ANDROID_68_NAMES)), 68)
        self.assertEqual(XR_ANDROID_68_NAMES[0], "BrowLowererL")
        self.assertEqual(XR_ANDROID_68_NAMES[12], "EyesClosedL")
        self.assertEqual(XR_ANDROID_68_NAMES[24], "JawDrop")
        self.assertEqual(XR_ANDROID_68_NAMES[28], "LidTightenerL")
        self.assertEqual(XR_ANDROID_68_NAMES[50], "LipsToward")
        self.assertEqual(XR_ANDROID_68_NAMES[62], "UpperLipRaiserR")
        self.assertEqual(
            XR_ANDROID_68_NAMES[63:],
            ("TongueOut", "TongueLeft", "TongueRight", "TongueUp", "TongueDown"),
        )

        # Every single FACS-52 channel round-trips cleanly through XR_ANDROID_68
        full_facs = {name: round(0.15 + (i % 7) * 0.11, 5) for i, name in enumerate(FACS_52_NAMES)}
        xr68 = facs_to_xr_android_68(full_facs)
        self.assertEqual(tuple(xr68.keys()), XR_ANDROID_68_NAMES)
        self.assertAlmostEqual(xr68["EyesLookLeftL"], full_facs["eyeLookOutLeft"], places=5)
        self.assertAlmostEqual(xr68["EyesLookRightL"], full_facs["eyeLookInLeft"], places=5)
        self.assertAlmostEqual(xr68["EyesLookLeftR"], full_facs["eyeLookInRight"], places=5)
        self.assertAlmostEqual(xr68["EyesLookRightR"], full_facs["eyeLookOutRight"], places=5)

        recovered_dict = xr_android_68_to_facs(xr68)
        recovered_seq = xr_android_68_to_facs([xr68[k] for k in XR_ANDROID_68_NAMES])
        self.assertEqual(recovered_dict, recovered_seq)
        for ch, expected_v in full_facs.items():
            self.assertAlmostEqual(recovered_dict[ch], expected_v, places=4, msg=f"Mismatch on {ch}")

    def test_rodrigues_so3_math_and_eye_pose_deformation(self) -> None:
        # Zero angle (singularity check)
        r0 = axis_angle_to_rotation_matrix((0.0, 0.0, 0.0))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(r0[i][j], 1.0 if i == j else 0.0, places=12)
        rv0 = rotation_matrix_to_axis_angles(r0)
        for c in rv0:
            self.assertAlmostEqual(c, 0.0, places=12)

        # Tiny angle (Taylor branch)
        tiny = (1e-9, -2e-9, 3e-9)
        rv_tiny = rotation_matrix_to_axis_angles(axis_angle_to_rotation_matrix(tiny))
        for a, b in zip(tiny, rv_tiny):
            self.assertAlmostEqual(a, b, places=14)

        # Pi singularity along X, Y, Z, and arbitrary diagonal axis
        pi_axes = [
            (math.pi, 0.0, 0.0),
            (0.0, math.pi, 0.0),
            (0.0, 0.0, math.pi),
            (math.pi / math.sqrt(3.0), math.pi / math.sqrt(3.0), math.pi / math.sqrt(3.0)),
            (0.4, -0.7, 1.1),
        ]
        for rv in pi_axes:
            R = axis_angle_to_rotation_matrix(rv)
            # Check orthogonality R^T R == I
            for i in range(3):
                for j in range(3):
                    dot = sum(R[k][i] * R[k][j] for k in range(3))
                    self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=11)
            # Check det(R) == +1
            det = (
                R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
                - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
            )
            self.assertAlmostEqual(det, 1.0, places=11)
            # Round-trip R -> rv -> R' == R
            rv_back = rotation_matrix_to_axis_angles(R)
            R_back = axis_angle_to_rotation_matrix(rv_back)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(R[i][j], R_back[i][j], places=11)

        # Eye pose deforms eye region in morph_head_mesh while preserving positive volume
        head = translate_mesh(sphere_mesh(radius=0.115, segments=16), 0.0, 0.0, 1.58)
        neutral = morph_head_mesh(head, HeadMorphSliders(), head_center=(0.0, 0.0, 1.58), head_radius=0.115)
        eye_posed = morph_head_mesh(
            head,
            HeadMorphSliders(pose={"eye_yaw_deg": 25.0, "eye_pitch_deg": -15.0}),
            head_center=(0.0, 0.0, 1.58),
            head_radius=0.115,
        )
        self.assertGreater(signed_volume(eye_posed), 0.0)
        self.assertEqual(len(eye_posed.triangles), len(head.triangles))
        front_eye_disps = []
        back_head_disps = []
        for (vx, vy, vz), p_neu, p_eye in zip(head.vertices, neutral.vertices, eye_posed.vertices):
            disp = math.sqrt(sum((a - b) ** 2 for a, b in zip(p_neu, p_eye)))
            if vy < -0.05 and abs(vz - 1.58 - 0.15 * 0.115) < 0.03:
                front_eye_disps.append(disp)
            elif vy > 0.05:
                back_head_disps.append(disp)
        self.assertGreater(max(front_eye_disps), 1e-3)
        self.assertAlmostEqual(max(back_head_disps), 0.0, places=12)

    def test_eye_look_converter_and_openxr_postprocessors(self) -> None:
        conv = EyeLookConverter()
        base = {name: 0.0 for name in XR_ANDROID_68_NAMES}

        # Pure downward gaze (+15 deg = 0.5 of 30 deg max) + inward right eye (+15 deg = 0.5 of 30 deg in_max)
        # Left eye outward (+17.5 deg = 0.5 of 35 deg out_max)
        out = conv(
            base,
            left_eye_rotation=(math.radians(15.0), 0.0, 0.0),
            right_eye_rotation=(-math.radians(7.5), 0.0, 0.0),
        )
        assert isinstance(out, dict)
        self.assertAlmostEqual(out["EyesLookDownL"], 0.5, places=5)
        self.assertAlmostEqual(out["EyesLookUpL"], 0.0, places=5)
        self.assertAlmostEqual(out["EyesLookUpR"], 0.5, places=5)
        self.assertAlmostEqual(out["EyesLookDownR"], 0.0, places=5)

        # Horizontal asymmetry (in=30 deg vs out=35 deg)
        out_h = conv(
            base,
            left_eye_rotation=(0.0, math.radians(17.5), 0.0),   # left eye looking left (outward)
            right_eye_rotation=(0.0, math.radians(15.0), 0.0),  # right eye looking left (inward)
        )
        assert isinstance(out_h, dict)
        self.assertAlmostEqual(out_h["EyesLookLeftL"], 0.5, places=5)
        self.assertAlmostEqual(out_h["EyesLookLeftR"], 0.5, places=5)

        # Lid close cutoff damping (0.75 -> damp = 0.5) & downward gaze lid reduction
        half_closed = dict(base, EyesClosedL=0.75, EyesClosedR=1.0)
        out_d = conv(
            half_closed,
            left_eye_rotation=(math.radians(30.0), 0.0, 0.0),
            right_eye_rotation=(math.radians(30.0), 0.0, 0.0),
        )
        assert isinstance(out_d, dict)
        self.assertAlmostEqual(out_d["EyesLookDownL"], 0.5, places=5)
        self.assertAlmostEqual(out_d["EyesClosedL"], 0.75 - 0.5 * 0.5, places=5)
        self.assertAlmostEqual(out_d["EyesLookDownR"], 0.0, places=5)

        # Sequence mode parity
        seq_out = conv([0.0] * 68, (math.radians(15.0), 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertIsInstance(seq_out, list)
        self.assertAlmostEqual(seq_out[XR_ANDROID_68_NAMES.index("EyesLookDownL")], 0.5, places=5)

        # 1) SelectiveSmoothingPostprocessor: strong smoothing near 0.5, zero smoothing at 0/1
        smoother = SelectiveSmoothingPostprocessor(max_smoothing=0.8, momentum=0.75)
        f0 = dict(base, JawDrop=0.5, TongueOut=0.0, BrowLowererL=0.4)
        p0 = smoother.postprocess(f0)
        assert isinstance(p0, dict)
        self.assertAlmostEqual(p0["JawDrop"], 0.5, places=6)
        f1 = dict(base, JawDrop=0.55, TongueOut=1.0, BrowLowererL=0.9)
        p1 = smoother.postprocess(f1)
        assert isinstance(p1, dict)
        # Mid-range JawDrop is pulled back toward 0.5
        self.assertLess(p1["JawDrop"], 0.53)
        self.assertGreater(p1["JawDrop"], 0.50)
        # Extreme TongueOut=1.0 is NOT smoothed
        self.assertAlmostEqual(p1["TongueOut"], 1.0, places=6)
        # Unrelated channel untouched
        self.assertAlmostEqual(p1["BrowLowererL"], 0.9, places=6)

        # 2) TonguePostprocessor: 9-frame median removes isolated spike + collision rules
        tp = TonguePostprocessor()
        for val in (0.0, 0.0, 0.9, 0.0, 0.0):
            res_t = tp.postprocess(dict(base, JawDrop=0.8, TongueOut=val))
        assert isinstance(res_t, dict)
        self.assertAlmostEqual(res_t["TongueOut"], 0.0, places=5)

        tp2 = TonguePostprocessor()
        coll = tp2.postprocess(dict(base, JawDrop=0.1, TongueOut=0.8, TongueUp=0.9, LipsToward=0.8))
        assert isinstance(coll, dict)
        self.assertGreaterEqual(coll["JawDrop"], 0.549)
        self.assertLessEqual(coll["TongueUp"], coll["TongueOut"] ** 2 + 1e-6)
        self.assertAlmostEqual(coll["LipsToward"], 0.0, places=5)

        # 3) EyeWinkPostprocessor: threshold interpolation 0.70 -> 0.80
        ew = EyeWinkPostprocessor()
        r_low = ew.postprocess(dict(base, EyesClosedL=0.4, LidTightenerL=0.2))   # wink=0.5 <= 0.70
        r_mid = ew.postprocess(dict(base, EyesClosedL=0.65, LidTightenerL=0.2))  # wink=0.75 (t=0.5)
        r_hi = ew.postprocess(dict(base, EyesClosedL=0.8, LidTightenerL=0.2))    # wink=0.90 > 0.80
        assert isinstance(r_low, dict) and isinstance(r_mid, dict) and isinstance(r_hi, dict)
        self.assertAlmostEqual(r_low["EyesClosedL"], 0.4, places=6)
        self.assertAlmostEqual(r_mid["EyesClosedL"], 0.65 * 0.5 + 0.9 * 0.5, places=6)
        self.assertAlmostEqual(r_hi["EyesClosedL"], 0.9, places=6)

    def test_tikhonov_rls_linear_morph_model_vertex_groups_and_udim_split(self) -> None:
        # Tikhonov RLS exact & multi-RHS solve
        A = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        b = [2.0, 3.0, 5.0]
        x_exact = regularized_least_squares(A, b, gamma=0.0)
        assert isinstance(x_exact, list) and not isinstance(x_exact[0], list)
        self.assertAlmostEqual(x_exact[0], 2.0, places=10)
        self.assertAlmostEqual(x_exact[1], 3.0, places=10)
        x_reg = regularized_least_squares(A, b, gamma=1.0)
        assert isinstance(x_reg, list) and not isinstance(x_reg[0], list)
        self.assertLess(x_reg[0] ** 2 + x_reg[1] ** 2, x_exact[0] ** 2 + x_exact[1] ** 2)

        x_2d = regularized_least_squares(A, [[2.0, 1.0], [3.0, -1.0], [5.0, 0.0]], gamma=0.0)
        assert isinstance(x_2d[0], list)
        self.assertAlmostEqual(x_2d[0][1], 1.0, places=10)
        self.assertAlmostEqual(x_2d[1][1], -1.0, places=10)

        # LinearMorphModel evaluate, joint regressor, and project_on_basis
        template = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        id_basis = [
            [(0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.0)],
            [(0.0, 0.1, 0.0), (0.0, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 0.1)],
        ]
        expr_basis = [
            [(0.0, 0.0, 0.2), (0.0, 0.0, -0.1), (0.0, 0.0, 0.1), (0.0, 0.1, 0.0)],
        ]
        joint_reg = [
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.5, 0.0, 0.0],
        ]
        model = LinearMorphModel(template, id_basis, expr_basis, joint_regressor=joint_reg)
        target = model.evaluate(identity=[1.5, -0.75], expression=[0.6])
        joints = model.regress_joints(target)
        self.assertEqual(len(joints), 2)
        proj = model.project_on_basis(target, gamma=1e-9)
        self.assertAlmostEqual(proj["identity"][0], 1.5, places=5)
        self.assertAlmostEqual(proj["identity"][1], -0.75, places=5)
        self.assertAlmostEqual(proj["expression"][0], 0.6, places=5)
        self.assertLess(proj["rmse"], 1e-6)
        self.assertEqual(len(proj["joints"]), 2)

        # Vertex group boolean algebra (&group, -group, ~group)
        groups = {
            "head": [True, True, True, False, False],
            "eye": [False, True, True, True, False],
            "teeth": [False, False, True, False, True],
        }
        self.assertEqual(vertex_group_mask(groups, "head", "&eye"), [False, True, True, False, False])
        self.assertEqual(vertex_group_mask(groups, "head", "-teeth"), [True, True, False, False, False])
        self.assertEqual(vertex_group_mask(groups, "~head"), [False, False, False, True, True])
        self.assertEqual(vertex_group_indices(groups, "head", "eye", "-teeth"), [0, 1, 3])
        with self.assertRaises(KeyError):
            vertex_group_mask(groups, "nonexistent")

        # Per-face UDIM split with min-of-corners upper boundary + disjointness check
        tris = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
        face_uvs = [
            ((0.8, 0.2), (1.0, 0.2), (1.0, 0.9)),  # Touches u=1.0 -> must stay in tile 1001
            ((1.1, 0.1), (1.9, 0.1), (1.5, 0.8)),  # Tile 1002
            ((5.2, 0.1), (5.8, 0.2), (5.5, 0.7)),  # Tile 1006
        ]
        split = split_triangles_by_tile(tris, face_uvs)
        self.assertEqual(sorted(split.keys()), [1001, 1002, 1006])
        self.assertEqual(split[1001]["triangle_indices"], [0])
        self.assertEqual(split[1001]["local_uvs"][0][1], (1.0, 0.2))
        self.assertEqual(split[1002]["triangle_indices"], [1])
        self.assertEqual(split[1006]["triangle_indices"], [2])

        # Straddling triangle rejected by disjointness check
        with self.assertRaises(ValueError):
            split_triangles_by_tile([(0, 1, 2)], [((0.8, 0.2), (1.2, 0.2), (0.9, 0.5))])

    def test_landmarks_losses_frame_samplers_and_photo_fit_landmark_optimization(self) -> None:
        # 1) Barycentric 3D landmark extraction
        verts = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]
        out_v, lms = vertices_and_landmarks(
            verts,
            [
                ((0, 1, 2), (1.0, 0.0, 0.0)),
                ((0, 1, 2), (0.5, 0.5, 0.0)),
                {"indices": (0, 1, 2), "weights": (0.25, 0.25, 0.5)},
            ],
        )
        self.assertEqual(len(out_v), 3)
        self.assertEqual(lms[0], (0.0, 0.0, 0.0))
        self.assertEqual(lms[1], (1.0, 0.0, 0.0))
        self.assertEqual(lms[2], (0.5, 1.0, 0.0))

        # 2) Log-space landmark weight normalization (scale & detector invariance + OOF zeroing)
        pts = [(10.0, 10.0), (50.0, 40.0), (30.0, 25.0), (150.0, 20.0)]
        sigmas = [1.0, 4.0, 2.0, 1.0]
        w_base = normalize_landmark_weights(sigmas, pts, (100.0, 100.0), out_of_frame_zero=True, target_scale=1.0)
        self.assertEqual(w_base[3], 0.0)  # Out-of-frame zeroed
        # Doubling image & landmark scale divides weights by 4 (D_bbox^2 scaling)
        pts_2x = [(x * 2.0, y * 2.0) for x, y in pts]
        w_2x = normalize_landmark_weights(sigmas, pts_2x, (200.0, 200.0), out_of_frame_zero=True, target_scale=1.0)
        for i in range(3):
            self.assertAlmostEqual(w_2x[i] * 4.0, w_base[i], places=10)
        # Scaling all sigmas by 10x leaves weights completely invariant
        w_10s = normalize_landmark_weights([s * 10.0 for s in sigmas], pts, (100.0, 100.0), target_scale=1.0)
        for i in range(4):
            self.assertAlmostEqual(w_10s[i], w_base[i], places=10)
        # Relative uncertainty compression: sigma=4 vs sigma=1 -> weight ratio = (1/16)^0.25 = 0.5
        self.assertAlmostEqual(w_base[1] / w_base[0], 0.5, places=10)

        # 3) Landmark reprojection loss (L1 & L2) + pixel metric
        lm3d = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)]
        # With focal=100, cx=50, cy=50 -> projected = (50, 50) and (60, 50)
        lm2d_exact = [(50.0, 50.0), (60.0, 50.0)]
        self.assertAlmostEqual(
            landmark_reprojection_loss(lm3d, lm2d_exact, [1.0, 1.0], 100.0, 50.0, 50.0, robustifier="l1"),
            0.0,
            places=10,
        )
        lm2d_shift = [(53.0, 50.0), (60.0, 53.0)]  # exact 3px Euclidean error on each
        l1 = landmark_reprojection_loss(lm3d, lm2d_shift, [1.0, 1.0], 100.0, 50.0, 50.0, robustifier="l1")
        l2 = landmark_reprojection_loss(lm3d, lm2d_shift, [1.0, 1.0], 100.0, 50.0, 50.0, robustifier="l2")
        pm = pixel_reprojection_metric(lm3d, lm2d_shift, 100.0, 50.0, 50.0)
        self.assertAlmostEqual(l1, 3.0, places=10)
        self.assertAlmostEqual(l2, 9.0, places=10)
        self.assertAlmostEqual(pm["mean_px"], 3.0, places=10)
        self.assertAlmostEqual(pm["rmse_px"], 3.0, places=10)

        # 4) Temporal smoothness loss (order 1 & 2)
        self.assertAlmostEqual(temporal_smoothness_loss([1.0, 1.0, 1.0, 1.0], order=1, fps=30.0), 0.0, places=10)
        self.assertAlmostEqual(temporal_smoothness_loss([0.0, 1.0, 2.0, 3.0], order=1, fps=30.0), 900.0, places=10)
        self.assertAlmostEqual(temporal_smoothness_loss([0.0, 1.0, 2.0, 3.0], order=2, fps=30.0), 0.0, places=10)
        self.assertGreater(temporal_smoothness_loss([0.0, 1.0, 4.0, 9.0], order=2, fps=10.0), 0.0)

        # 5) Eyeball collision loss with corneal bulge
        r_sclera = 0.012
        outside_loss = eyeball_collision_loss(
            [(0.0, 0.0, 0.020)], (0.0, 0.0, 0.0), r_sclera, (0.0, 0.0, 1.0), cornea_bulge=0.0025
        )
        self.assertAlmostEqual(outside_loss, 0.0, places=12)
        # Same radial distance 0.0125 along cornea apex vs sclera side -> cornea apex penetrates bulge!
        cornea_loss = eyeball_collision_loss(
            [(0.0, 0.0, 0.0125)], (0.0, 0.0, 0.0), r_sclera, (0.0, 0.0, 1.0), cornea_bulge=0.0025
        )
        sclera_loss = eyeball_collision_loss(
            [(0.0125, 0.0, 0.0)], (0.0, 0.0, 0.0), r_sclera, (0.0, 0.0, 1.0), cornea_bulge=0.0025
        )
        self.assertGreater(cornea_loss, sclera_loss)

        # 6) UniformFrameSampler & ChunkSampler
        u_idx = uniform_frame_indices(250, max_frames=100)
        self.assertEqual(len(u_idx), 100)
        self.assertEqual(u_idx[0], 0)
        self.assertEqual(u_idx[-1], 249)
        self.assertEqual(UniformFrameSampler(10).sample(5), [0, 1, 2, 3, 4])

        chunks = list(iter_chunks(150, chunk_size=65, overlap=1))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][-1], 149)
        covered = {i for c in chunks for i in c}
        self.assertEqual(covered, set(range(150)))
        for prev_c, next_c in zip(chunks[:-1], chunks[1:]):
            self.assertGreaterEqual(len(set(prev_c) & set(next_c)), 1)
        cs = ChunkSampler(chunk_size=10, overlap=2, freeze_overlap=True)
        c_masks = cs.chunks_with_masks(18)
        self.assertTrue(all(c_masks[0][1]))
        self.assertFalse(c_masks[1][1][0])
        self.assertFalse(c_masks[1][1][1])
        self.assertTrue(c_masks[1][1][-1])

        # 7) Real multi-stage landmark optimization in RattlePhotoFitter.fit()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            demo_head_morph(out_dir=d, seed=5)
            ref_png = d / "ref_portrait.png"

            # Project ground-truth target morph landmarks at 96x96 (focal_mm=50 -> focal_px=133.333)
            focal_px = (50.0 / 36.0) * 96.0
            cx, cy = 48.0, 48.0

            def _project_morph(m: HeadMorphSliders) -> tuple[tuple[float, float], ...]:
                pts3 = canonical_face_landmarks_3d(m, count=16)
                return tuple((focal_px * (x / z) + cx, focal_px * (y / z) + cy) for x, y, z in pts3)

            target_morph = HeadMorphSliders(
                identity={"jaw_width": 1.1, "nose_length": -0.8, "cheekbone_width": 0.9},
                expression={"mouthSmileLeft": 0.75, "mouthSmileRight": 0.75, "jawOpen": 0.4},
                pose={"neck_yaw_deg": 12.0, "neck_pitch_deg": -7.0, "neck_roll_deg": 4.0},
                translation=(0.025, -0.015, 0.03),
            )
            target_lm2d = _project_morph(target_morph)

            res_single = RattlePhotoFitter().fit(
                PhotoFitRequest(
                    observations=[
                        PhotoFitObservation(
                            image_path=ref_png,
                            focal_mm=50.0,
                            landmarks_2d=target_lm2d,
                            landmark_sigmas=tuple(1.0 for _ in target_lm2d),
                        )
                    ],
                    scenario=PhotoFitScenario.SINGLE_PERSON_IMAGE,
                    initial_morph=HeadMorphSliders(),
                    max_iters=14,
                )
            )
            self.assertEqual(res_single["verdict"], "win")
            self.assertTrue(res_single["receipt_verified"])
            init_px = res_single["metrics"]["initial_reprojection_px"]
            final_px = res_single["metrics"]["final_reprojection_px"]
            self.assertGreater(init_px, 2.0)
            self.assertLess(final_px, init_px * 0.35)

            # Multi-frame SINGLE_PERSON_VIDEO with shared identity & temporal smoothness
            video_morphs = [
                HeadMorphSliders(
                    identity={"jaw_width": 0.8},
                    expression={"mouthSmileLeft": 0.2 + 0.25 * t, "mouthSmileRight": 0.2 + 0.25 * t},
                    pose={"neck_yaw_deg": -6.0 + 6.0 * t},
                    translation=(0.01 * (t - 1), 0.0, 0.0),
                )
                for t in range(3)
            ]
            video_obs = [
                PhotoFitObservation(
                    image_path=ref_png,
                    frame_id=t,
                    focal_mm=50.0,
                    landmarks_2d=_project_morph(vm),
                )
                for t, vm in enumerate(video_morphs)
            ]
            res_video = RattlePhotoFitter().fit(
                PhotoFitRequest(
                    observations=video_obs,
                    scenario=PhotoFitScenario.SINGLE_PERSON_VIDEO,
                    initial_morph=HeadMorphSliders(),
                    max_iters=10,
                )
            )
            self.assertEqual(res_video["verdict"], "win")
            self.assertTrue(res_video["receipt_verified"])
            self.assertEqual(len(res_video["per_frame_morphs"]), 3)
            # Shared identity across video frames
            self.assertEqual(
                res_video["per_frame_morphs"][0]["identity"],
                res_video["per_frame_morphs"][2]["identity"],
            )
            self.assertLess(
                res_video["metrics"]["final_reprojection_px"],
                res_video["metrics"]["initial_reprojection_px"] * 0.5,
            )


if __name__ == "__main__":
    unittest.main()
