"""Tests for Rattle Multiview: capture interface, OpenCV calibration, visual hull & reconstruction contracts."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from software_factory import cli
from software_factory.materials import encode_png_rgba
from software_factory.mcp_server import handle_message
from software_factory.multiview import (
    ATTRIBUTION_NOTICE,
    CaptureViewPlan,
    MultiviewContractError,
    build_camera_grid,
    camera_to_rattle_spec,
    capture_human_multiview,
    demo_multiview,
    evaluate_reconstruction_contract,
    preset_frontal_24_2layers,
    preset_orbit_24,
    preset_orbit_48_3layers,
    preset_orbit_6,
    project_world_points,
    resolve_view_plan,
    validate_cameras_contract,
    validate_reconstruction_recipe,
    validate_training_dataset,
    verify_multiview_receipt,
)
from software_factory.render import project_point


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class MultiviewTests(unittest.TestCase):
    def test_view_plan_validation_and_presets(self) -> None:
        self.assertIn("Apache-2.0", ATTRIBUTION_NOTICE)
        self.assertIn("4DAnyone", ATTRIBUTION_NOTICE)

        p6 = preset_orbit_6()
        self.assertEqual(p6.num_target_views, 6)
        self.assertEqual(p6.num_groups, 1)
        self.assertFalse(p6.enable_rcp)

        p24 = preset_orbit_24()
        self.assertTrue(p24.is_canonical_target_ring)
        self.assertTrue(p24.enable_rcp)
        self.assertEqual(p24.rcp_reference_indices, (0, 1, 2, 3))

        p48 = preset_orbit_48_3layers()
        self.assertEqual(p48.num_target_views, 48)
        self.assertEqual(p48.num_layers, 3)

        pf24 = preset_frontal_24_2layers()
        self.assertEqual(pf24.num_target_views, 24)
        self.assertEqual(pf24.start_yaw, -90)
        self.assertEqual(pf24.yaw_span, 180)
        self.assertEqual(CaptureViewPlan.from_dict(pf24.to_dict()), pf24)

        # Partial external references activate RCP fill priority
        sparse = resolve_view_plan(views_per_layer=24, external_reference_count=2)
        self.assertTrue(sparse.enable_rcp)
        self.assertEqual(len(sparse.rcp_reference_indices), 2)
        full_refs = resolve_view_plan(views_per_layer=24, external_reference_count=4)
        self.assertFalse(full_refs.enable_rcp)

        # Invalid plans raise MultiviewContractError
        for bad_kwargs in (
            {"views_per_layer": 5, "layer_pitches": (15,)},  # not divisible by 6
            {"views_per_layer": 6, "layer_pitches": (15, 15)},  # duplicate pitches
            {"views_per_layer": 6, "layer_pitches": (60,)},  # pitch > 45
            {"views_per_layer": 6, "yaw_span": 0},  # yaw_span out of range
            {"views_per_layer": 6, "external_reference_count": 5},  # > 4 refs
        ):
            with self.assertRaises(MultiviewContractError):
                resolve_view_plan(**bad_kwargs)

    def test_opencv_camera_grid_matches_rattle_render_projection_exact(self) -> None:
        plan = preset_orbit_6()
        target = (0.0, 0.0, 0.95)
        cams = build_camera_grid(plan, image_width=128, image_height=192, target_height=0.95)
        ok, errs, parsed = validate_cameras_contract({
            "camera_model": "OPENCV",
            "cameras": [c.to_dict() for c in cams],
        })
        self.assertTrue(ok, errs)
        self.assertEqual(len(parsed), 6)

        test_pts = [(0.0, 0.0, 0.95), (0.18, -0.05, 1.45), (-0.22, 0.08, 0.45)]
        for cam in cams:
            spec = camera_to_rattle_spec(cam, target=target)
            cv_proj = project_world_points(test_pts, cam)
            for pt, (u_cv, v_cv, z_cv, valid) in zip(test_pts, cv_proj):
                u_rt, v_rt, z_rt = project_point(pt, spec)
                self.assertTrue(valid)
                self.assertAlmostEqual(u_cv, u_rt, places=5)
                self.assertAlmostEqual(v_cv, v_rt, places=5)
                self.assertAlmostEqual(z_cv, z_rt, places=5)

    def test_recipe_validation_and_resume_invariance(self) -> None:
        ok, errs, resolved = validate_reconstruction_recipe({"steps": 2000, "batch_size": 4})
        self.assertTrue(ok, errs)
        self.assertEqual(resolved["densify_until"], 1000)
        self.assertEqual(resolved["prune_until"], 2000)

        # Resume changing only execution-only field (loader_workers, save_every) succeeds
        ok_res, errs_res, _ = validate_reconstruction_recipe(
            {"steps": 2000, "batch_size": 4, "loader_workers": 8, "save_every": 500},
            previous_recipe={"steps": 2000, "batch_size": 4},
        )
        self.assertTrue(ok_res, errs_res)

        # Resume changing non-execution field (voxel_size or l1_weight) fails
        ok_bad, errs_bad, _ = validate_reconstruction_recipe(
            {"steps": 2000, "voxel_size": 0.05},
            previous_recipe={"steps": 2000, "voxel_size": 0.025},
        )
        self.assertFalse(ok_bad)
        self.assertTrue(any("resume invariance" in e for e in errs_bad))

        # Bad bounds / near >= far / unknown background rejected
        ok_b, _, _ = validate_reconstruction_recipe({"near": 5.0, "far": 2.0, "background_color": "neon"})
        self.assertFalse(ok_b)

    def test_capture_verify_adversarial_tamper_cli_and_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "orbit6_ds"
            cap = capture_human_multiview(
                "30-year-old runner, standing pose",
                view_plan=preset_orbit_6(),
                out_dir=ds_dir,
                image_width=96,
                image_height=144,
                num_frames=1,
                signing_key="mv-secret",
            )
            self.assertEqual(cap["verdict"], "win")
            self.assertTrue(cap["receipt_verified"])

            ver = evaluate_reconstruction_contract(ds_dir, recipe={"steps": 1000}, voxel_size=0.09, signing_key="mv-secret")
            self.assertEqual(ver["verdict"], "win")
            self.assertTrue(all(ver["gates"].values()))
            self.assertGreaterEqual(ver["visual_hull"]["points_count"], 50)

            # Receipt tamper detection
            tampered = dict(ver["receipt"])
            tampered["hull_points"] = 999999
            ok_t, _ = verify_multiview_receipt(tampered, signing_key="mv-secret")
            self.assertFalse(ok_t)

            # Adversarial C2 tamper: unknown metadata key fails C2
            meta_p = ds_dir / "metadata.json"
            orig_meta = meta_p.read_text(encoding="utf-8")
            bad_meta = json.loads(orig_meta)
            bad_meta["rogue_field"] = True
            meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
            ver_c2 = evaluate_reconstruction_contract(ds_dir, carve_hull=False)
            self.assertEqual(ver_c2["verdict"], "rejected")
            self.assertFalse(ver_c2["gates"]["C2_dataset"])
            meta_p.write_text(orig_meta, encoding="utf-8")

            # Adversarial C1 tamper: flip determinant of camera 00 rotation -> C1 fails
            cam_p = ds_dir / "cameras.json"
            orig_cams = cam_p.read_text(encoding="utf-8")
            bad_cams = json.loads(orig_cams)
            bad_cams["cameras"][0]["camera_to_world"][0][0] *= -1.0
            bad_cams["cameras"][0]["camera_to_world"][0][1] *= -1.0
            bad_cams["cameras"][0]["camera_to_world"][0][2] *= -1.0
            cam_p.write_text(json.dumps(bad_cams), encoding="utf-8")
            ver_c1 = evaluate_reconstruction_contract(ds_dir, carve_hull=False)
            self.assertEqual(ver_c1["verdict"], "rejected")
            self.assertFalse(ver_c1["gates"]["C1_cameras"])
            cam_p.write_text(orig_cams, encoding="utf-8")

            # Adversarial C4 tamper: blank mask -> visual hull empty -> C4 fails
            blank = encode_png_rgba(96, 144, bytes([0, 0, 0, 255] * (96 * 144)))
            (ds_dir / "fmasks" / "00" / "0000.png").write_bytes(blank)
            ver_c4 = evaluate_reconstruction_contract(ds_dir, carve_hull=True, voxel_size=0.09)
            self.assertEqual(ver_c4["verdict"], "rejected")
            self.assertFalse(ver_c4["gates"]["C4_visual_hull"])

            # CLI scaffold + demo
            scaf_repo = root / "scaf"
            rc_s, _, _ = _run_cli(["multiview", "scaffold", "--repo", str(scaf_repo), "--json"])
            self.assertEqual(rc_s, 0)
            self.assertTrue((scaf_repo / "contracts" / "rattle-multiview.md").is_file())
            self.assertTrue((scaf_repo / "rattle-multiview-lane" / "src" / "lib.rt").is_file())

            # MCP tool end-to-end demo
            mcp_res = handle_message({
                "jsonrpc": "2.0",
                "id": 55,
                "method": "tools/call",
                "params": {"name": "multiview_capture_verify", "arguments": {"demo": True}},
            })
            self.assertFalse(mcp_res["result"]["isError"])
            self.assertEqual(mcp_res["result"]["structuredContent"]["verdict"], "win")

    def test_demo_multiview(self) -> None:
        res = demo_multiview()
        self.assertEqual(res["verdict"], "win")
        self.assertTrue(res["verification"]["receipt_verified"])


if __name__ == "__main__":
    unittest.main()
