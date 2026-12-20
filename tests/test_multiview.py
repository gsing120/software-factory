"""Tests for Rattle Multiview: capture interface, OpenCV calibration, visual hull & reconstruction contracts."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path

from software_factory import cli
from software_factory.materials import decode_png_rgba, encode_png_rgba
from software_factory.mcp_server import handle_message
from software_factory.multiview import (
    ATTRIBUTION_NOTICE,
    SCHEDULE_BASE24,
    SCHEDULE_TURBO4,
    VALID_RENDER_BACKGROUNDS,
    VALID_TRAINING_BACKGROUNDS,
    CaptureViewPlan,
    Crop,
    MultiviewContractError,
    build_camera_grid,
    build_orbit_trajectory,
    camera_to_nerfstudio,
    camera_to_rattle_spec,
    capture_human_multiview,
    carve_colored_visual_hull,
    center_crop,
    compute_ssim_l1_loss,
    covariance4,
    crop_from_bounds,
    cyclic_groups,
    demo_multiview,
    denoising_camera_order,
    evaluate_conditional_4d,
    evaluate_reconstruction_contract,
    expand_bounds,
    export_nerfstudio,
    initial_viewer_pose,
    lock_output,
    mask_bounds,
    normalize_reference_paths,
    opencv_to_opengl_matrix,
    points_to_nerfstudio,
    preset_frontal_24_2layers,
    preset_orbit_24,
    preset_orbit_48_3layers,
    preset_orbit_6,
    project_world_points,
    resolve_view_plan,
    rotation4,
    routing_steps,
    sh_color,
    sha256_file,
    solve_clip_framing,
    solve_radius,
    transform_intrinsics,
    validate_4dgs_render_schema,
    validate_cameras_contract,
    validate_reconstruction_recipe,
    validate_routes,
    validate_training_dataset,
    verify_multiview_receipt,
    viewer_orbit_camera,
    visual_hull_center,
    write_sparse_point_cloud_ply,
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

    def test_recipe_parity_all_fields_and_training_backgrounds(self) -> None:
        self.assertEqual(VALID_TRAINING_BACKGROUNDS, ("black", "random"))
        self.assertEqual(VALID_RENDER_BACKGROUNDS, ("black", "white", "gray"))

        # Valid training backgrounds pass; render-only white/gray rejected during training
        for bg in ("black", "random"):
            ok, errs, _ = validate_reconstruction_recipe({"background_color": bg})
            self.assertTrue(ok, f"expected {bg!r} valid, got {errs}")
        for bg in ("white", "gray", "transparent"):
            ok, errs, _ = validate_reconstruction_recipe({"background_color": bg})
            self.assertFalse(ok, f"expected training to reject {bg!r}")
            self.assertTrue(any("background_color" in e for e in errs))

        # Valid edge overrides pass
        ok_good, errs_good, resolved = validate_reconstruction_recipe({
            "point_fraction": 1.0,
            "image_scale": 0.5,
            "marginal_threshold": 0.25,
            "initial_opacity": 0.5,
            "sh_degree": 0,
            "perceptual_include_rgb": True,
            "checkpoint_steps": [100, 500, 1000],
            "min_gradient": 0.0,
            "min_screen_radius": -1e-5,
        })
        self.assertTrue(ok_good, errs_good)
        self.assertEqual(resolved["checkpoint_steps"], [100, 500, 1000])

        # Every invalid constraint across all recipe fields must be rejected
        bad_cases = [
            {"point_fraction": 0.0},
            {"point_fraction": 1.01},
            {"point_fraction": float("nan")},
            {"image_scale": 0.0},
            {"image_scale": 1.5},
            {"marginal_threshold": 0.0},
            {"marginal_threshold": 1.0},
            {"initial_opacity": 0.0},
            {"initial_opacity": 1.0},
            {"sh_degree": -1},
            {"sh_degree": 4},
            {"sh_degree": True},
            {"densify_every": 0},
            {"opacity_reset_every": 0},
            {"sh_every": 0},
            {"lr_steps": 0},
            {"save_every": 0},
            {"log_every": 0},
            {"carve_chunk": 0},
            {"perceptual_include_rgb": 1},
            {"perceptual_weights": 123},
            {"xyz_lr": -1e-4},
            {"xyz_lr_final": float("inf")},
            {"time_lr": float("nan")},
            {"scale_lr": -0.001},
            {"rotation_lr": -0.001},
            {"opacity_lr": -0.01},
            {"dc_lr": -0.001},
            {"sh_lr": -0.001},
            {"gradient_threshold": -1e-4},
            {"sh_gradient_threshold": -1e-6},
            {"size_threshold": -0.01},
            {"min_opacity": -0.01},
            {"min_opacity": 1.0},
            {"discard_opacity": 1.0},
            {"view_dependent_ratio": 1.2},
            {"min_screen_radius": float("inf")},
            {"initial_scale": 0.0},
            {"initial_span": 0.0},
            {"opacity_reset_radius": 0.0},
            {"max_scene_scale": 0.0},
            {"checkpoint_steps": [0]},
            {"checkpoint_steps": [-10]},
            {"checkpoint_steps": [True]},
            {"checkpoint_steps": "100,200"},
        ]
        for case in bad_cases:
            ok, errs, _ = validate_reconstruction_recipe(case)
            self.assertFalse(ok, f"expected invalid recipe for {case!r}")
            self.assertTrue(errs, f"expected error messages for {case!r}")

    def test_tcr_hamiltonian_camera_router_and_schedules(self) -> None:
        # 1. Canonical 24-view single-layer ring
        p24 = preset_orbit_24()
        order24 = denoising_camera_order(p24)
        self.assertEqual(order24, tuple(range(24)))

        # 2. Verify Hamiltonian cycle adjacency on multiple 2D grids (even rows, odd rows/even cols, odd yaw/even rows, unsorted pitches)
        multi_plans = [
            preset_frontal_24_2layers(),  # 2 x 12
            preset_orbit_48_3layers(),  # 3 x 16 (odd layers, even yaw -> transpose)
            resolve_view_plan(views_per_layer=3, layer_pitches=(-10, 0, 15, 35)),  # 4 x 3 (even layers, odd yaw)
            resolve_view_plan(views_per_layer=3, layer_pitches=(30, -10)),  # 2 x 3 unsorted pitches
        ]
        for plan in multi_plans:
            order = denoising_camera_order(plan)
            self.assertEqual(len(order), plan.num_target_views)
            self.assertEqual(set(order), set(range(plan.num_target_views)))
            sorted_layers = sorted(range(plan.num_layers), key=lambda i: plan.layer_pitches[i])
            layer_rank = {orig: rank for rank, orig in enumerate(sorted_layers)}
            vpl = plan.views_per_layer
            coords = [(layer_rank[cid // vpl], cid % vpl) for cid in order]
            for i in range(len(coords)):
                r0, c0 = coords[i]
                r1, c1 = coords[(i + 1) % len(coords)]
                manhattan = abs(r0 - r1) + abs(c0 - c1)
                self.assertEqual(
                    manhattan,
                    1,
                    f"Non-adjacent step {coords[i]} -> {coords[(i + 1) % len(coords)]} for plan {plan}",
                )

        # 3. cyclic_groups shift & wraparound
        g0 = cyclic_groups(order24, group_size=6, shift=0)
        g1 = cyclic_groups(order24, group_size=6, shift=1)
        self.assertEqual(g0[0], (0, 1, 2, 3, 4, 5))
        self.assertEqual(g1[0], (1, 2, 3, 4, 5, 6))
        self.assertEqual(g1[-1], (19, 20, 21, 22, 23, 0))
        with self.assertRaises(MultiviewContractError):
            cyclic_groups(order24, group_size=5)

        # 4. routing_steps with BASE24 vs TURBO4 freeze_tcr_after_one_cycle
        routes_b24 = routing_steps(p24, SCHEDULE_BASE24)
        self.assertEqual(len(routes_b24), 24)
        ok_b24, errs_b24 = validate_routes(routes_b24, 24)
        self.assertTrue(ok_b24, errs_b24)
        self.assertEqual(routes_b24[0][0][0], 0)
        self.assertEqual(routes_b24[1][0][0], 1)
        self.assertEqual(routes_b24[5][0][0], 5)

        routes_t4 = routing_steps(p24, SCHEDULE_TURBO4)
        self.assertEqual(len(routes_t4), 4)
        ok_t4, errs_t4 = validate_routes(routes_t4, 24)
        self.assertTrue(ok_t4, errs_t4)
        # stride=2 -> shifts 0, 2, 4, then raw_shift=6 >= 6 freezes back to shift=0
        self.assertEqual([step[0][0] for step in routes_t4], [0, 2, 4, 0])

        # TCR disabled -> identical groups every step
        p24_notcr = resolve_view_plan(views_per_layer=24, layer_pitches=(15,), enable_tcr=False)
        routes_static = routing_steps(p24_notcr, SCHEDULE_TURBO4)
        self.assertTrue(all(step == routes_static[0] for step in routes_static))

        # 5. validate_routes catches duplicates, missing views, out-of-range views
        ok_dup, _ = validate_routes([[(0, 1, 2), (2, 4, 5)]], 6)
        self.assertFalse(ok_dup)
        ok_miss, _ = validate_routes([[(0, 1, 2), (3, 4)]], 6)
        self.assertFalse(ok_miss)
        ok_extra, _ = validate_routes([[(0, 1, 2), (3, 4, 6)]], 6)
        self.assertFalse(ok_extra)

    def test_crop_intrinsics_transform_and_reference_paths(self) -> None:
        # center_crop on wide, tall, and square sources
        c_wide = center_crop(1920, 1080, 2.0 / 3.0)
        self.assertEqual(c_wide.height, 1080)
        self.assertEqual(c_wide.width, 720)
        self.assertEqual(c_wide.left, 600)
        self.assertEqual(c_wide.top, 0)

        c_tall = center_crop(600, 1200, 1.0)
        self.assertEqual(c_tall, Crop(left=0, top=300, width=600, height=600))

        # mask_bounds -> expand_bounds -> crop_from_bounds
        empty_grid = [[0.0] * 10 for _ in range(10)]
        self.assertIsNone(mask_bounds(empty_grid))

        grid = [[0.0] * 20 for _ in range(30)]
        for y in range(6, 22):
            for x in range(4, 14):
                grid[y][x] = 0.8
        b = mask_bounds(grid, threshold=0.5)
        self.assertEqual(b, (4, 6, 14, 22))

        eb = expand_bounds(b, 20, 30, margin_ratio=0.1)
        self.assertAlmostEqual(eb[0], 3.0)
        self.assertAlmostEqual(eb[1], 4.4)
        self.assertAlmostEqual(eb[2], 15.0)
        self.assertAlmostEqual(eb[3], 23.6)

        crop_tight = crop_from_bounds(eb, 20, 30)
        self.assertEqual(crop_tight, Crop(left=3, top=4, width=12, height=20))

        crop_aspect = crop_from_bounds(eb, 20, 30, target_aspect=0.75)
        self.assertGreaterEqual(crop_aspect.left, 0)
        self.assertLessEqual(crop_aspect.right, 20)
        self.assertGreaterEqual(crop_aspect.top, 0)
        self.assertLessEqual(crop_aspect.bottom, 30)
        self.assertAlmostEqual(crop_aspect.aspect, 0.75, places=1)

        # transform_intrinsics exact projection equivalence under crop + resize
        K = ((1000.0, 0.0, 400.0), (0.0, 1000.0, 300.0), (0.0, 0.0, 1.0))
        crop = Crop(left=80, top=50, width=400, height=500)
        dst_w, dst_h = 200, 250
        K_new = transform_intrinsics(K, crop, dst_w, dst_h)
        for xc, yc, zc in [(0.15, -0.25, 2.5), (-0.3, 0.4, 3.2), (0.0, 0.0, 1.8)]:
            u_orig = K[0][0] * (xc / zc) + K[0][2]
            v_orig = K[1][1] * (yc / zc) + K[1][2]
            u_expected = (u_orig - crop.left) * (dst_w / crop.width)
            v_expected = (v_orig - crop.top) * (dst_h / crop.height)
            u_got = K_new[0][0] * (xc / zc) + K_new[0][2]
            v_got = K_new[1][1] * (yc / zc) + K_new[1][2]
            self.assertAlmostEqual(u_got, u_expected, places=9)
            self.assertAlmostEqual(v_got, v_expected, places=9)

        # normalize_reference_paths validation
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.mp4"
            refs = [root / f"ref_{i}.png" for i in range(5)]
            src.write_bytes(b"src")
            for r in refs:
                r.write_bytes(b"ref")

            ok_refs = normalize_reference_paths(src, refs[:4], must_exist=True)
            self.assertEqual(len(ok_refs), 4)
            self.assertEqual(normalize_reference_paths(src, None), ())

            # > 4 refs rejected
            with self.assertRaises(MultiviewContractError):
                normalize_reference_paths(src, refs)
            # Duplicate of source rejected
            with self.assertRaises(MultiviewContractError):
                normalize_reference_paths(src, [refs[0], src])
            # Duplicate within reference_paths rejected
            with self.assertRaises(MultiviewContractError):
                normalize_reference_paths(src, [refs[0], refs[1], refs[0]])
            # Non-existent file rejected when must_exist=True
            with self.assertRaises(MultiviewContractError):
                normalize_reference_paths(src, [root / "missing.png"], must_exist=True)

    def test_source_aware_clip_framing_solver(self) -> None:
        # Adult-sized human bounding points (~1.75m tall, 0.35m radial span)
        adult_pts = [
            (x, y, z)
            for x in (-0.30, 0.0, 0.30)
            for y in (-0.20, 0.0, 0.20)
            for z in (0.0, 0.90, 1.75)
        ]
        r_adult = solve_radius(adult_pts, 1.3, 128, 192, 0.875, height_ratio=0.80, width_ratio=0.90)
        self.assertGreater(r_adult, 1.5)
        self.assertLess(r_adult, 8.0)

        # Verify every point projects strictly within the 80% H / 90% W frame across all 24 orbit cameras (pitch 0)
        plan = resolve_view_plan(views_per_layer=24, layer_pitches=(0,))
        cams = build_camera_grid(
            plan,
            image_width=128,
            image_height=192,
            radius=r_adult,
            target_height=0.875,
            focal_normalized=1.3,
        )
        for cam in cams:
            for u, v, zc, valid in project_world_points(adult_pts, cam):
                self.assertTrue(valid)
                self.assertGreater(zc, 0.0)
                self.assertLessEqual(abs(u - 64.0), 0.5 * 0.90 * 128.0 + 1e-3)
                self.assertLessEqual(abs(v - 96.0), 0.5 * 0.80 * 192.0 + 1e-3)

        # Clip framing across moving frames
        frame0 = adult_pts
        frame1 = [(x + 0.05, y - 0.05, z + 0.10) for (x, y, z) in adult_pts]
        framing_adult = solve_clip_framing([frame0, frame1], 128, 192, target_ratio=0.80)
        self.assertAlmostEqual(framing_adult["target_height"], 0.925, places=6)
        self.assertAlmostEqual(framing_adult["focal_normalized"], 1.3, places=4)
        self.assertGreater(framing_adult["radius"], 1.5)
        self.assertTrue(framing_adult["fits_frame"])

        # Small subject triggers focal zoom binary search inside [1.3, 4.0] at min_radius=1.5m
        small_pts = [
            (x, y, z)
            for x in (-0.12, 0.12)
            for y in (-0.10, 0.10)
            for z in (0.10, 0.60)
        ]
        framing_small = solve_clip_framing([small_pts], 128, 192, target_ratio=0.80)
        self.assertAlmostEqual(framing_small["radius"], 1.5, places=5)
        self.assertGreater(framing_small["focal_normalized"], 1.35)
        self.assertLessEqual(framing_small["focal_normalized"], 4.0)
        self.assertTrue(framing_small["fits_frame"])

    def test_coordinate_conversions_hull_center_colored_hull_ply_and_nerfstudio_export(self) -> None:
        # 1. opencv_to_opengl_matrix properties
        m = opencv_to_opengl_matrix()
        self.assertEqual(m[0][0], 1.0)
        self.assertEqual(m[1][1], -1.0)
        self.assertEqual(m[2][2], -1.0)
        self.assertEqual(m[3][3], 1.0)

        # 2. camera_to_nerfstudio & points_to_nerfstudio invariance for both Z-up and Y-up inputs
        plan = preset_orbit_6()
        cams = build_camera_grid(plan, image_width=96, image_height=144, center=(0.35, -0.42, 0.0), target_height=1.15)
        # Least-squares optical-axis intersection recovers exact center
        ctr = visual_hull_center(cams)
        self.assertAlmostEqual(ctr[0], 0.35, places=6)
        self.assertAlmostEqual(ctr[1], -0.42, places=6)
        self.assertAlmostEqual(ctr[2], 1.15, places=6)

        # Degenerate single camera fails visual_hull_center
        with self.assertRaises(MultiviewContractError):
            visual_hull_center(cams[:1])

        # Verify point + camera transform consistency for both y_up_input=False and y_up_input=True
        test_pt = (0.4, -0.3, 1.2)
        for y_up in (False, True):
            ns_cam = camera_to_nerfstudio(cams[0], y_up_input=y_up)
            ns_pt = points_to_nerfstudio([test_pt], y_up_input=y_up)[0]
            c2w_ns = ns_cam["transform_matrix"]
            # Invert rigid SE(3) c2w_ns and transform ns_pt into Nerfstudio camera space
            R_ns = [row[:3] for row in c2w_ns[:3]]
            t_ns = [c2w_ns[0][3], c2w_ns[1][3], c2w_ns[2][3]]
            diff = [ns_pt[i] - t_ns[i] for i in range(3)]
            p_cam_ns = [sum(R_ns[r][c] * diff[r] for r in range(3)) for c in range(3)]

            # Original OpenCV camera-space coordinates
            w2c_cv = cams[0].world_to_camera
            p_cam_cv = [
                w2c_cv[r][0] * test_pt[0] + w2c_cv[r][1] * test_pt[1] + w2c_cv[r][2] * test_pt[2] + w2c_cv[r][3]
                for r in range(3)
            ]
            # OpenGL camera frame flips Y and Z relative to OpenCV
            self.assertAlmostEqual(p_cam_ns[0], p_cam_cv[0], places=6)
            self.assertAlmostEqual(p_cam_ns[1], -p_cam_cv[1], places=6)
            self.assertAlmostEqual(p_cam_ns[2], -p_cam_cv[2], places=6)

        # 3. Colored visual hull, binary PLY round-trip & Nerfstudio exporter on real captured dataset
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "ds"
            ns_dir = root / "nerfstudio_out"
            cap = capture_human_multiview(
                "30-year-old runner, red jacket, standing pose",
                view_plan=preset_orbit_6(),
                out_dir=ds_dir,
                image_width=96,
                image_height=144,
                num_frames=1,
            )
            self.assertEqual(cap["verdict"], "win")

            hull = carve_colored_visual_hull(ds_dir, frame_index=0, voxel_size=0.10)
            self.assertTrue(hull["ok"])
            self.assertGreater(hull["points_count"], 20)
            self.assertEqual(len(hull["points_xyz"]), len(hull["colors_rgb"]))
            for r, g, b in hull["colors_rgb"]:
                self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)

            # Binary PLY exact round-trip check
            ply_path = root / "test.ply"
            write_sparse_point_cloud_ply(ply_path, hull["points_xyz"], hull["colors_rgb"])
            raw_ply = ply_path.read_bytes()
            marker = b"end_header\n"
            idx = raw_ply.index(marker)
            header_text = raw_ply[: idx + len(marker)].decode("ascii")
            self.assertIn("format binary_little_endian 1.0", header_text)
            self.assertIn(f"element vertex {hull['points_count']}", header_text)
            body = raw_ply[idx + len(marker) :]
            self.assertEqual(len(body), hull["points_count"] * 15)
            x0, y0, z0, r0, g0, b0 = struct.unpack_from("<fffBBB", body, 0)
            self.assertAlmostEqual(x0, hull["points_xyz"][0][0], places=5)
            self.assertAlmostEqual(y0, hull["points_xyz"][0][1], places=5)
            self.assertAlmostEqual(z0, hull["points_xyz"][0][2], places=5)
            self.assertEqual((r0, g0, b0), hull["colors_rgb"][0])

            # Full Nerfstudio export
            exp = export_nerfstudio(ds_dir, ns_dir, frame_index=0, voxel_size=0.10)
            self.assertEqual(exp["camera_count"], 6)
            self.assertGreater(exp["points_count"], 20)
            self.assertTrue((ns_dir / "transforms.json").is_file())
            self.assertTrue((ns_dir / "sparse_pcd.ply").is_file())

            tf = json.loads((ns_dir / "transforms.json").read_text(encoding="utf-8"))
            self.assertEqual(tf["ply_file_path"], "sparse_pcd.ply")
            self.assertEqual(len(tf["frames"]), 6)
            for fr in tf["frames"]:
                img_file = ns_dir / fr["file_path"]
                self.assertTrue(img_file.is_file())
                w, h, rgba = decode_png_rgba(img_file.read_bytes())
                self.assertEqual((w, h), (96, 144))
                # Alpha channel contains both transparent background (0) and opaque foreground (255)
                alphas = {rgba[i * 4 + 3] for i in range(w * h)}
                self.assertIn(0, alphas)
                self.assertIn(255, alphas)

    def test_4d_gaussian_math_schema_and_ssim_l1(self) -> None:
        # 1. SO(4) rotation4 orthogonality and identity
        I4 = rotation4((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        for r in range(4):
            for c in range(4):
                self.assertAlmostEqual(I4[r][c], 1.0 if r == c else 0.0, places=9)

        R4 = rotation4((1.0, 2.0, -0.5, 0.3), (-0.7, 0.2, 1.4, -0.9))
        # Check R4^T R4 == I4
        for i in range(4):
            for j in range(4):
                dot = sum(R4[k][i] * R4[k][j] for k in range(4))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=9)

        # 2. covariance4 trace, symmetry, and Schur complement conditioning
        scales = (0.2, 0.35, 0.5, 0.8)
        cov4 = covariance4((1.0, 2.0, -0.5, 0.3), (-0.7, 0.2, 1.4, -0.9), scales)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(cov4[i][j], cov4[j][i], places=9)
        trace = sum(cov4[i][i] for i in range(4))
        self.assertAlmostEqual(trace, sum(s * s for s in scales), places=9)

        mean4 = (0.1, -0.2, 1.0, 0.5)
        cond0 = evaluate_conditional_4d(mean4, cov4, t=0.5)
        self.assertAlmostEqual(cond0["marginal_weight"], 1.0, places=9)
        for k in range(3):
            self.assertAlmostEqual(cond0["mean3"][k], mean4[k], places=9)

        # Check Schur complement determinant identity: det(cov4) == det(cov3) * sigma_t^2
        c3 = cond0["cov3"]
        det_c3 = (
            c3[0][0] * (c3[1][1] * c3[2][2] - c3[1][2] * c3[2][1])
            - c3[0][1] * (c3[1][0] * c3[2][2] - c3[1][2] * c3[2][0])
            + c3[0][2] * (c3[1][0] * c3[2][1] - c3[1][1] * c3[2][0])
        )
        expected_det4 = math.prod(s * s for s in scales)
        self.assertAlmostEqual(det_c3 * cov4[3][3], expected_det4, places=9)

        # Check linear mean drift and Gaussian temporal weight at t = mu_t + sigma_t
        sigma_t = cond0["sigma_t"]
        cond1 = evaluate_conditional_4d(mean4, cov4, t=mean4[3] + sigma_t)
        self.assertAlmostEqual(cond1["marginal_weight"], math.exp(-0.5), places=9)
        for k in range(3):
            self.assertAlmostEqual(
                cond1["mean3"][k],
                mean4[k] + cond0["velocity"][k] * sigma_t,
                places=9,
            )

        # 3. Spherical harmonics degree 0..3
        zero_sh = [(0.0, 0.0, 0.0)] * 16
        self.assertEqual(sh_color(zero_sh, (0.0, 0.0, 1.0), degree=3), (0.5, 0.5, 0.5))
        dc_only = [(1.0, -0.5, 0.25)]
        c_dir1 = sh_color(dc_only, (1.0, 0.0, 0.0), degree=0)
        c_dir2 = sh_color(dc_only, (0.0, 1.0, 0.0), degree=0)
        self.assertEqual(c_dir1, c_dir2)

        sh16 = [(0.2, 0.1, -0.1)] + [(0.05 * ((k % 3) - 1), 0.04, -0.03) for k in range(1, 16)]
        c_front = sh_color(sh16, (0.0, 1.0, 0.0), degree=3)
        c_side = sh_color(sh16, (1.0, 0.0, 0.0), degree=3)
        self.assertNotEqual(c_front, c_side)
        self.assertTrue(all(0.0 <= ch <= 1.0 for ch in c_front + c_side))

        # 4. 4dgs-render/1 schema validator
        valid_payload = {
            "format": "4dgs-render/1",
            "num_gaussians": 1000,
            "sh_degree": 3,
            "marginal_threshold": 0.05,
            "time_range": [0.0, 2.0],
            "fps": "24",
            "tensors": {
                "xyz": {"shape": [1000, 3], "dtype": "float32"},
                "time": {"shape": [1000, 1], "dtype": "float32"},
                "scale": {"shape": [1000, 4], "dtype": "float16"},
                "rot_left": {"shape": [1000, 4], "dtype": "float16"},
                "rot_right": {"shape": [1000, 4], "dtype": "float16"},
                "opacity": {"shape": [1000, 1], "dtype": "float16"},
                "sh_dc": {"shape": [1000, 1, 3], "dtype": "float16"},
                "sh_rest": {"shape": [1000, 15, 3], "dtype": "float16"},
            },
        }
        ok_s, errs_s = validate_4dgs_render_schema(valid_payload)
        self.assertTrue(ok_s, errs_s)

        # Bad format, mismatched sh_rest count, bad dtype, mismatched N
        bad_fmt = {**valid_payload, "format": "3dgs-legacy/0"}
        self.assertFalse(validate_4dgs_render_schema(bad_fmt)[0])
        bad_sh = {
            **valid_payload,
            "tensors": {**valid_payload["tensors"], "sh_rest": {"shape": [1000, 8, 3], "dtype": "float16"}},
        }
        self.assertFalse(validate_4dgs_render_schema(bad_sh)[0])
        bad_dtype = {
            **valid_payload,
            "tensors": {**valid_payload["tensors"], "xyz": {"shape": [1000, 3], "dtype": "int32"}},
        }
        self.assertFalse(validate_4dgs_render_schema(bad_dtype)[0])
        bad_n = {
            **valid_payload,
            "tensors": {**valid_payload["tensors"], "time": {"shape": [999, 1], "dtype": "float32"}},
        }
        self.assertFalse(validate_4dgs_render_schema(bad_n)[0])

        # 5. Pure-stdlib 11x11 Gaussian-windowed SSIM + L1 evaluator
        w, h = 24, 24
        grad_a = bytearray()
        grad_near = bytearray()
        grad_inv = bytearray()
        for y in range(h):
            for x in range(w):
                r = int(255 * x / (w - 1))
                g = int(255 * y / (h - 1))
                b = int(128 + 127 * math.sin(0.3 * (x + y)))
                grad_a.extend((r, g, b, 255))
                grad_near.extend((min(255, r + 10), max(0, g - 10), b, 255))
                grad_inv.extend((255 - r, 255 - g, 255 - b, 255))

        same = compute_ssim_l1_loss(bytes(grad_a), bytes(grad_a), w, h)
        self.assertAlmostEqual(same["l1"], 0.0, places=9)
        self.assertAlmostEqual(same["ssim"], 1.0, places=9)
        self.assertAlmostEqual(same["loss"], 0.0, places=9)
        self.assertEqual(same["psnr"], float("inf"))

        near = compute_ssim_l1_loss(bytes(grad_a), bytes(grad_near), w, h)
        near_rev = compute_ssim_l1_loss(bytes(grad_near), bytes(grad_a), w, h)
        inv = compute_ssim_l1_loss(bytes(grad_a), bytes(grad_inv), w, h)
        self.assertAlmostEqual(near["loss"], near_rev["loss"], places=9)
        self.assertGreater(near["ssim"], 0.9)
        self.assertLess(inv["ssim"], near["ssim"])
        self.assertGreater(inv["loss"], near["loss"])

    def test_orbit_bspline_viewer_camera_lock_and_sha256_file(self) -> None:
        # 1. Periodic cubic B-spline orbit360 and orbit180
        cams24 = build_camera_grid(preset_orbit_24(), image_width=128, image_height=192, target_height=0.95)
        traj360 = build_orbit_trajectory(cams24, num_steps=36, mode="orbit360")
        self.assertEqual(len(traj360), 36)
        ok360, errs360, _ = validate_cameras_contract({
            "camera_model": "OPENCV",
            "cameras": [c.to_dict() for c in traj360],
        })
        self.assertTrue(ok360, errs360)

        # Verify smooth step distances around the entire 360-deg loop including wraparound seam 35 -> 0
        step_dists = [
            math.dist(traj360[i].position, traj360[(i + 1) % 36].position)
            for i in range(36)
        ]
        self.assertLess(max(step_dists) - min(step_dists), 0.05)

        # Verify smooth orientation continuity across the 360-deg seam (no double-cover quaternion flip)
        for i in range(36):
            r_a = traj360[i].camera_to_world
            r_b = traj360[(i + 1) % 36].camera_to_world
            # Optical axis dot product between consecutive frames (10 deg apart -> cos(10 deg) ~ 0.985)
            fwd_dot = r_a[0][2] * r_b[0][2] + r_a[1][2] * r_b[1][2] + r_a[2][2] * r_b[2][2]
            self.assertGreater(fwd_dot, 0.95)

        traj180 = build_orbit_trajectory(cams24, num_steps=19, mode="orbit180")
        self.assertEqual(len(traj180), 19)
        ok180, errs180, _ = validate_cameras_contract({
            "camera_model": "OPENCV",
            "cameras": [c.to_dict() for c in traj180],
        })
        self.assertTrue(ok180, errs180)
        # Midpoint camera sits near frontal yaw 0 (-Y side)
        mid_pos = traj180[9].position
        self.assertAlmostEqual(mid_pos[0], 0.0, places=2)
        self.assertLess(mid_pos[1], -2.0)

        # 2. viewer_orbit_camera & initial_viewer_pose
        vcam = viewer_orbit_camera((0.1, 0.2, 0.95), 3.0, yaw_deg=0.0, pitch_deg=15.0)
        ok_vc, errs_vc, _ = validate_cameras_contract({"camera_model": "OPENCV", "cameras": [vcam.to_dict()]})
        self.assertTrue(ok_vc, errs_vc)
        self.assertAlmostEqual(math.dist(vcam.position, (0.1, 0.2, 0.95)), 3.0, places=6)

        # Custom Y-up world_up supported
        vcam_yup = viewer_orbit_camera((0.0, 1.0, 0.0), 2.5, yaw_deg=30.0, pitch_deg=10.0, world_up=(0.0, 1.0, 0.0))
        ok_vy, errs_vy, _ = validate_cameras_contract({"camera_model": "OPENCV", "cameras": [vcam_yup.to_dict()]})
        self.assertTrue(ok_vy, errs_vy)

        pose = initial_viewer_pose(cams24)
        self.assertAlmostEqual(pose["center"][0], 0.0, places=5)
        self.assertAlmostEqual(pose["center"][1], 0.0, places=5)
        self.assertAlmostEqual(pose["center"][2], 0.95, places=5)
        self.assertAlmostEqual(pose["yaw_deg"], 0.0, places=4)
        self.assertAlmostEqual(pose["pitch_deg"], 15.0, places=4)

        # 3. Crash-safe lock_output (fcntl.flock + O_NOFOLLOW) & streaming sha256_file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "run_out"
            with lock_output(out_dir, blocking=False) as lock_path:
                self.assertTrue(lock_path.is_file())
                # Contended non-blocking lock raises BlockingIOError
                with self.assertRaises(BlockingIOError):
                    with lock_output(out_dir, blocking=False):
                        pass
            # After release, re-acquiring succeeds
            with lock_output(out_dir, blocking=False):
                pass

            # Symlink at lock path rejected by O_NOFOLLOW
            sym_target = root / "real_file"
            sym_target.write_text("x", encoding="utf-8")
            sym_out = root / "sym_out"
            sym_lock = root / ".sym_out.lock"
            os.symlink(sym_target, sym_lock)
            with self.assertRaises(OSError):
                with lock_output(sym_out, blocking=False):
                    pass

            # Streaming sha256_file matches hashlib.sha256 across tiny chunk boundaries
            blob_path = root / "payload.bin"
            blob = bytes((i * 37 + 13) % 256 for i in range(4099))
            blob_path.write_bytes(blob)
            expected_digest = hashlib.sha256(blob).hexdigest()
            self.assertEqual(sha256_file(blob_path, chunk_size=17), expected_digest)
            self.assertEqual(sha256_file(blob_path), expected_digest)


if __name__ == "__main__":
    unittest.main()
