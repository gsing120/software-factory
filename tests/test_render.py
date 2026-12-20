"""Unit tests for Wave 2 camera rig, studio lighting, pure-stdlib PBR rasterizer,
offline zero-CDN WebGL2 PBR viewer, and Tier-1 Cycles bridge (`software_factory.render`).
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from software_factory import materials, mesh, render, scene, subdiv


def _rgba_metrics(rgba: bytes, width: int, height: int) -> dict[str, float]:
    total = width * height
    lumas: list[float] = []
    clip_black = 0
    clip_white = 0
    for i in range(total):
        p = i * 4
        luma = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]
        lumas.append(luma)
        if luma <= 4.0:
            clip_black += 1
        if luma >= 250.0:
            clip_white += 1
    mean = sum(lumas) / total
    std = math.sqrt(sum((v - mean) ** 2 for v in lumas) / total)
    return {
        "clip_black_pct": 100.0 * clip_black / total,
        "clip_white_pct": 100.0 * clip_white / total,
        "mean_luma": mean,
        "std_luma": std,
    }


def _bbox_peak_luma(rgba: bytes, width: int, bbox: tuple[int, int, int, int]) -> tuple[float, int]:
    x0, y0, x1, y1 = bbox
    peak = 0.0
    bright = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            p = (y * width + x) * 4
            luma = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]
            if luma > peak:
                peak = luma
            if luma > 210.0:
                bright += 1
    return peak, bright


class TestCameraAndLighting(unittest.TestCase):
    def test_camera_basis_orthonormal_z_up(self) -> None:
        cam = render.CameraSpec(
            name="front",
            position=(0.0, -2.0, 1.5),
            target=(0.0, 0.0, 1.5),
            up=(0.0, 0.0, 1.0),
        )
        right, cam_up, forward = render.camera_basis(cam)
        self.assertAlmostEqual(forward[0], 0.0, places=6)
        self.assertAlmostEqual(forward[1], 1.0, places=6)
        self.assertAlmostEqual(forward[2], 0.0, places=6)
        # Character faces -Y, so +X (character's left) is viewer's right
        self.assertAlmostEqual(right[0], 1.0, places=6)
        self.assertAlmostEqual(cam_up[2], 1.0, places=6)
        # Orthonormal check
        for v in (right, cam_up, forward):
            self.assertAlmostEqual(sum(c * c for c in v), 1.0, places=6)
        self.assertAlmostEqual(sum(a * b for a, b in zip(right, forward)), 0.0, places=6)
        self.assertAlmostEqual(sum(a * b for a, b in zip(right, cam_up)), 0.0, places=6)
        self.assertAlmostEqual(sum(a * b for a, b in zip(cam_up, forward)), 0.0, places=6)

    def test_project_point_perspective_and_orthographic(self) -> None:
        cam_p = render.CameraSpec(
            name="persp",
            projection="perspective",
            position=(0.0, -2.0, 1.0),
            target=(0.0, 0.0, 1.0),
            focal_mm=85.0,
            sensor_width_mm=36.0,
            width=400,
            height=300,
        )
        sx, sy, depth = render.project_point((0.0, 0.0, 1.0), cam_p)
        self.assertAlmostEqual(sx, 200.0, places=4)
        self.assertAlmostEqual(sy, 150.0, places=4)
        self.assertAlmostEqual(depth, 2.0, places=4)

        # +X moves right (+sx), +Z moves up (-sy in top-down image coords)
        sx_r, sy_u, _ = render.project_point((0.2, 0.0, 1.2), cam_p)
        self.assertGreater(sx_r, 200.0)
        self.assertLess(sy_u, 150.0)

        cam_o = render.CameraSpec(
            name="ortho",
            projection="orthographic",
            position=(0.0, -3.0, 1.0),
            target=(0.0, 0.0, 1.0),
            ortho_height=2.0,
            width=200,
            height=400,
        )
        # scale = 400 / 2.0 = 200 px/m
        ox, oy, od = render.project_point((0.25, 0.5, 1.5), cam_o)
        self.assertAlmostEqual(ox, 100.0 + 0.25 * 200.0, places=4)
        self.assertAlmostEqual(oy, 200.0 - 0.50 * 200.0, places=4)
        self.assertAlmostEqual(od, 3.5, places=4)

    def test_project_sphere_bbox_perspective_and_ortho(self) -> None:
        cam_p = render.CameraSpec(
            name="persp",
            projection="perspective",
            position=(0.0, -1.0, 0.0),
            target=(0.0, 0.0, 0.0),
            focal_mm=50.0,
            sensor_width_mm=36.0,
            width=200,
            height=200,
        )
        x0, y0, x1, y1 = render.project_sphere_bbox((0.0, 0.0, 0.0), 0.1, cam_p)
        self.assertGreaterEqual(x0, 0)
        self.assertGreaterEqual(y0, 0)
        self.assertLessEqual(x1, 200)
        self.assertLessEqual(y1, 200)
        self.assertLess(x0, 100)
        self.assertGreater(x1, 100)
        self.assertLess(y0, 100)
        self.assertGreater(y1, 100)

        cam_o = render.CameraSpec(
            name="ortho",
            projection="orthographic",
            position=(0.0, -2.0, 0.0),
            target=(0.0, 0.0, 0.0),
            ortho_height=1.0,
            width=100,
            height=100,
        )
        bx0, by0, bx1, by1 = render.project_sphere_bbox((0.0, 0.0, 0.0), 0.2, cam_o)
        # r_px = 0.2 * 100 = 20 -> [30, 70]
        self.assertEqual((bx0, by0, bx1, by1), (30, 30, 70, 70))

    def test_camera_presets_and_aces_and_lights(self) -> None:
        cams = render.make_turnaround_cameras(1.74)
        self.assertEqual([c.name for c in cams], ["front", "three_quarter", "side", "back"])
        for c in cams:
            self.assertEqual(c.projection, "orthographic")
            self.assertAlmostEqual(c.target[2], 1.74 * 0.50, places=5)
            self.assertAlmostEqual(c.ortho_height, 1.74 * 1.18, places=5)
            self.assertEqual((c.width, c.height), (192, 320))
        self.assertLess(cams[0].position[1], 0.0)   # front at -Y
        self.assertGreater(cams[3].position[1], 0.0)  # back at +Y

        self.assertEqual(render.aces_filmic(-1.0), 0.0)
        self.assertEqual(render.aces_filmic(0.0), 0.0)
        self.assertGreater(render.aces_filmic(1.0), 0.75)
        self.assertLessEqual(render.aces_filmic(100.0), 1.0)

        for preset in ("rembrandt", "butterfly", "split", "daylight"):
            ld = render.light_rig_lights(render.LightRig(preset=preset))
            self.assertEqual(ld["preset"], preset)
            for k in ("key", "fill", "rim"):
                d = ld[k]["direction"]
                self.assertAlmostEqual(sum(c * c for c in d), 1.0, places=5)
                self.assertEqual(len(ld[k]["color"]), 3)
            for k in ("sky_ambient", "ground_ambient", "backdrop_center", "backdrop_edge"):
                self.assertEqual(len(ld[k]), 3)


class TestSoftwarePBRRasterizer(unittest.TestCase):
    def test_subdivided_sphere_and_cornea_eye_dome_png_and_catchlights(self) -> None:
        # Build a realistic head sphere + recessed left/right iris + convex transparent cornea domes
        head_poly = subdiv.loft_poly_mesh(
            [
                [
                    (
                        0.105 * math.sin(math.pi * r / 10) * math.cos(2.0 * math.pi * i / 16),
                        0.115 * math.sin(math.pi * r / 10) * math.sin(2.0 * math.pi * i / 16),
                        1.60 + 0.12 * math.cos(math.pi * r / 10),
                    )
                    for i in range(16)
                ]
                for r in range(1, 10)
            ],
            bottom_pole=(0.0, 0.0, 1.48),
            top_pole=(0.0, 0.0, 1.72),
        )
        head_sub = subdiv.catmull_clark_subdivide(head_poly, levels=1, return_poly=True)
        head_mesh, head_uvs = subdiv.poly_to_mesh(head_sub)
        head_norms = subdiv.compute_smooth_normals(head_mesh)

        eye_r = 0.015
        eye_l = (0.036, -0.108, 1.615)
        eye_r_pos = (-0.036, -0.108, 1.615)
        iris_sphere = mesh.sphere_mesh(eye_r, segments=20)
        cornea_sphere = mesh.sphere_mesh(eye_r * 1.08, segments=20)

        parts = [
            mesh.MeshPart(name="head", category="head", material="skin", mesh=head_mesh, uvs=head_uvs, normals=head_norms),
            mesh.MeshPart(name="eye_l", category="eye", material="eye_iris", mesh=mesh.translate_mesh(iris_sphere, *eye_l)),
            mesh.MeshPart(name="eye_r", category="eye", material="eye_iris", mesh=mesh.translate_mesh(iris_sphere, *eye_r_pos)),
            mesh.MeshPart(name="cornea_l", category="cornea", material="eye_cornea", mesh=mesh.translate_mesh(cornea_sphere, *eye_l)),
            mesh.MeshPart(name="cornea_r", category="cornea", material="eye_cornea", mesh=mesh.translate_mesh(cornea_sphere, *eye_r_pos)),
        ]
        mats = {
            "skin": materials.skin_material("#D8A482"),
            "eye_iris": materials.eye_iris_material("#355C48"),
            "eye_cornea": materials.eye_cornea_material(),
        }
        cam = render.CameraSpec(
            name="eye_dome_test",
            position=(0.0, -0.85, 1.60),
            target=(0.0, 0.0, 1.60),
            focal_mm=85.0,
            width=256,
            height=256,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "sphere_eye.png"
            res = render.render_parts_to_png(parts, mats, cam, out_png)
            self.assertEqual(res.backend, "tier0-stdlib-pbr")
            self.assertEqual((res.width, res.height), (256, 256))
            raw = out_png.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(res.png_sha256, hashlib.sha256(raw).hexdigest())

            dec_w, dec_h, rgba = materials.decode_png_rgba(raw)
            self.assertEqual((dec_w, dec_h), (256, 256))
            self.assertGreater(res.metadata["coverage_pct"], 15.0)

            metrics = _rgba_metrics(rgba, dec_w, dec_h)
            self.assertLess(metrics["clip_black_pct"], 2.0)
            self.assertLess(metrics["clip_white_pct"], 1.5)
            self.assertGreaterEqual(metrics["std_luma"], 20.0)

            # Verify crisp catchlights inside BOTH left and right projected eye bboxes
            for epos in (eye_l, eye_r_pos):
                bbox = render.project_sphere_bbox(epos, eye_r * 1.12, cam)
                peak, bright_px = _bbox_peak_luma(rgba, dec_w, bbox)
                self.assertGreater(peak, 210.0, f"Expected catchlight peak > 210 in {bbox}, got {peak}")
                self.assertGreaterEqual(bright_px, 2)

    def test_real_seamless_human_cage_level1_portrait_and_turnaround(self) -> None:
        cage, meta = subdiv.build_seamless_human_cage(height=1.74)
        sub_poly = subdiv.catmull_clark_subdivide(cage, levels=1, return_poly=True)
        body_mesh, body_uvs = subdiv.poly_to_mesh(sub_poly)
        body_normals = subdiv.compute_smooth_normals(body_mesh)
        self.assertEqual(len(body_mesh.triangles), 5536)

        anc = meta["anchors"]
        eye_r = anc["eye_radius"]
        iris = mesh.sphere_mesh(eye_r, segments=16)
        cornea = mesh.sphere_mesh(eye_r * 1.07, segments=16)

        parts = [
            mesh.MeshPart(name="body", category="body", material="skin", mesh=body_mesh, uvs=body_uvs, normals=body_normals),
            mesh.MeshPart(name="eye_l", category="eye", material="eye_iris", mesh=mesh.translate_mesh(iris, *anc["eye_l"])),
            mesh.MeshPart(name="eye_r", category="eye", material="eye_iris", mesh=mesh.translate_mesh(iris, *anc["eye_r"])),
            mesh.MeshPart(name="cornea_l", category="cornea", material="eye_cornea", mesh=mesh.translate_mesh(cornea, *anc["eye_l"])),
            mesh.MeshPart(name="cornea_r", category="cornea", material="eye_cornea", mesh=mesh.translate_mesh(cornea, *anc["eye_r"])),
        ]
        mats = {
            "skin": materials.skin_material("#D8A482"),
            "eye_iris": materials.eye_iris_material("#3A5F4B"),
            "eye_cornea": materials.eye_cornea_material(),
        }

        cam_portrait = render.make_portrait_camera(anc["head_center"], anc["head_radius"])
        rgba, fg_mask, stats = render.render_parts_to_rgba(parts, mats, cam_portrait)
        self.assertLess(stats["render_seconds"], 2.0, f"Portrait render too slow: {stats['render_seconds']}s")
        self.assertGreaterEqual(stats["coverage_pct"], 45.0)
        self.assertLessEqual(stats["coverage_pct"], 65.0)
        # Zero cropped pixels along the top edge
        self.assertEqual(sum(fg_mask[: cam_portrait.width]), 0)

        metrics = _rgba_metrics(rgba, cam_portrait.width, cam_portrait.height)
        self.assertLess(metrics["clip_black_pct"], 2.0)
        self.assertLess(metrics["clip_white_pct"], 1.5)
        self.assertGreaterEqual(metrics["std_luma"], 30.0)

        # Dual catchlights on both eyes in 85mm portrait
        for epos in (anc["eye_l"], anc["eye_r"]):
            bbox = render.project_sphere_bbox(epos, eye_r * 1.15, cam_portrait)
            peak, _ = _bbox_peak_luma(rgba, cam_portrait.width, bbox)
            self.assertGreater(peak, 210.0)

        # Turnaround orthographic front view speed & framing
        turn_cams = render.make_turnaround_cameras(1.74)
        _, t_mask, t_stats = render.render_parts_to_rgba(parts, mats, turn_cams[0])
        self.assertLess(t_stats["render_seconds"], 1.0)
        self.assertEqual(sum(t_mask[: turn_cams[0].width]), 0)
        self.assertGreater(t_stats["coverage_pct"], 15.0)

        # Eye closeup camera sanity
        cam_eye = render.make_eye_closeup_camera(anc["eye_l"], anc["eye_r"], eye_r)
        _, _, e_stats = render.render_parts_to_rgba(parts, mats, cam_eye, shadows=False)
        self.assertGreater(e_stats["coverage_pct"], 40.0)

    def test_textured_and_anisotropic_hair_rendering(self) -> None:
        # Verify albedo PNG texture sampling + anisotropic hair shading execute cleanly
        tex_w, tex_h = 16, 16
        tex_rgba = bytearray(tex_w * tex_h * 4)
        for i in range(tex_w * tex_h):
            tex_rgba[i * 4 : i * 4 + 4] = bytes((210, 150, 120, 255))
        tex_png = materials.encode_png_rgba(tex_w, tex_h, bytes(tex_rgba))

        sp = mesh.sphere_mesh(0.12, segments=16)
        uvs = [(0.5, 0.5)] * len(sp.vertices)
        parts = [
            mesh.MeshPart(name="textured_head", category="head", material="skin_tex", mesh=sp, uvs=uvs),
            mesh.MeshPart(name="hair_cap", category="hair", material="hair", mesh=mesh.translate_mesh(mesh.sphere_mesh(0.11, segments=16), 0.0, 0.02, 0.06)),
        ]
        mats = {
            "skin_tex": materials.skin_material("#D8A482", textures={"albedo": "skin_albedo"}),
            "hair": materials.hair_material("#2B211B"),
        }
        cam = render.CameraSpec(name="tex_hair", position=(0.0, -0.7, 0.03), target=(0.0, 0.0, 0.03), width=128, height=128)
        rgba, _, stats = render.render_parts_to_rgba(
            parts,
            mats,
            cam,
            lights=render.LightRig(preset="daylight"),
            textures={"skin_albedo": tex_png},
        )
        self.assertEqual(len(rgba), 128 * 128 * 4)
        self.assertGreater(stats["coverage_pct"], 10.0)


class TestImageGridAndViewerAndBackends(unittest.TestCase):
    def test_compose_image_grid_dimensions_and_pixels(self) -> None:
        t1 = (32, 48, bytes((200, 50, 50, 255)) * (32 * 48))
        t2 = (32, 48, bytes((50, 200, 50, 255)) * (32 * 48))
        t3 = (32, 48, bytes((50, 50, 200, 255)) * (32 * 48))
        t4 = (32, 48, bytes((200, 200, 50, 255)) * (32 * 48))
        w, h, comp = render.compose_image_grid([t1, t2, t3, t4], cols=2, rows=2, pad=8)
        self.assertEqual(w, 2 * 32 + 3 * 8)
        self.assertEqual(h, 2 * 48 + 3 * 8)
        self.assertEqual(len(comp), w * h * 4)
        # Pixel inside top-left tile (8, 8) should match t1 color
        p = (8 * w + 8) * 4
        self.assertEqual((comp[p], comp[p + 1], comp[p + 2], comp[p + 3]), (200, 50, 50, 255))
        # Pixel inside bottom-right tile
        bx = 8 + 32 + 8 + 4
        by = 8 + 48 + 8 + 4
        pb = (by * w + bx) * 4
        self.assertEqual((comp[pb], comp[pb + 1], comp[pb + 2], comp[pb + 3]), (200, 200, 50, 255))

        with self.assertRaises(ValueError):
            render.compose_image_grid([], cols=2, rows=2)

    def test_build_webgl2_pbr_viewer_offline_features_and_xss_safety(self) -> None:
        parts = [
            mesh.MeshPart(name="head", category="head", material="skin", mesh=mesh.sphere_mesh(0.12, segments=14)),
            mesh.MeshPart(name="cornea", category="cornea", material="eye_cornea", mesh=mesh.translate_mesh(mesh.sphere_mesh(0.02, segments=10), 0.0, -0.11, 0.0)),
            mesh.MeshPart(name="shirt", category="top", material="top_fabric", mesh=mesh.translate_mesh(mesh.box_mesh(0.3, 0.16, 0.35), 0.0, 0.0, -0.30)),
        ]
        mats = {
            "skin": materials.skin_material("#D8A482"),
            "eye_cornea": materials.eye_cornea_material(),
            "top_fabric": materials.PBRMaterial(name="top_fabric", color_hex="#2D3648", roughness=0.72),
        }
        xss_name = '</script><script>alert("xss")</script><img src=x onerror=alert(1)>'
        html_doc = render.build_webgl2_pbr_viewer(
            parts,
            mats,
            character_name=xss_name,
            glb_filename='bad"<script>.glb',
            receipt={"schema_version": "2.0", "sha256": "a" * 64, "verdict": "win"},
            quality_report={"gates": {"G1": True, "G2": True, "G7": True}},
        )

        # Strict offline zero-CDN check
        offline_ok, violations = scene.check_offline_safe(html_doc)
        self.assertTrue(offline_ok, f"Viewer failed offline safety: {violations}")
        self.assertNotIn("http://", html_doc)
        self.assertNotIn("https://", html_doc)

        # Core WebGL2 PBR & UI features present
        for token in (
            "#version 300 es",
            "acesFilmic",
            "D_GGX",
            "pointermove",
            "wheel",
            'data-light="rembrandt"',
            'data-light="butterfly"',
            'data-light="split"',
            'data-light="daylight"',
            'data-cam="portrait"',
            'data-cam="fullbody"',
            'data-cam="eyes"',
            'data-cam="side"',
            "outfitButtons",
            "exprButtons",
            "2D Canvas Fallback",
        ):
            self.assertIn(token, html_doc)

        # XSS payload must NOT appear unescaped anywhere in HTML or inline JSON script block
        self.assertNotIn('<script>alert("xss")</script>', html_doc)
        self.assertNotIn("<img src=x onerror=alert(1)>", html_doc)
        self.assertIn("&lt;/script&gt;&lt;script&gt;", html_doc)

    def test_detect_tier1_backends_and_render_pack_views(self) -> None:
        info = render.detect_tier1_backends()
        self.assertTrue(info["tier0_stdlib_pbr"]["available"])
        self.assertEqual(info["preferred_backend"], "tier0-stdlib-pbr")
        for key in ("blender", "mitsuba", "ffmpeg"):
            self.assertIn(key, info)
            self.assertIsInstance(info[key]["available"], bool)

        parts = [
            mesh.MeshPart(name="ball", category="body", material="skin", mesh=mesh.sphere_mesh(0.25, segments=14)),
        ]
        mats = {"skin": materials.skin_material("#C89270")}
        cams = [
            render.CameraSpec(name="v1", position=(0.0, -1.2, 0.0), target=(0.0, 0.0, 0.0), width=96, height=96),
            render.CameraSpec(name="v2", position=(1.2, 0.0, 0.0), target=(0.0, 0.0, 0.0), width=96, height=96),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            outs = render.render_pack_views(parts, mats, cams, render.LightRig(), Path(tmp), backend="auto")
            self.assertEqual(len(outs), 2)
            for out in outs:
                self.assertEqual(out.backend, "tier0-stdlib-pbr")
                self.assertTrue(out.png_path.exists())
                self.assertEqual(len(out.png_sha256), 64)

            # tier1-cycles without glb_path raises clear RuntimeError
            with self.assertRaises(RuntimeError):
                render.render_pack_views(parts, mats, cams, render.LightRig(), Path(tmp), backend="tier1-cycles")

            # GPU-optional: detection reported, honest CPU fallback, never claimed
            self.assertIn("gpu", info)
            self.assertFalse(info["gpu"]["gpu_usable_by_this_lane"])
            gpu_outs = render.render_pack_views(
                parts, mats, cams, render.LightRig(), Path(tmp), backend="gpu")
            for out in gpu_outs:
                self.assertEqual(out.backend, "tier0-stdlib-pbr")
                self.assertFalse(out.metadata["gpu_used"])
                self.assertIn("gpu_fallback_reason", out.metadata)

            with self.assertRaises(ValueError):
                render.render_pack_views(parts, mats, cams, render.LightRig(), Path(tmp), backend="nonexistent-backend")


if __name__ == "__main__":
    unittest.main()
