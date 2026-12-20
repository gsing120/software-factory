"""Unit tests for Rattle Render: SAH BVH, Monte Carlo path tracer, À-Trous wavelet
denoiser, Christensen-Burley SSS skin, 3D Marschner hair curves, equirectangular HDRI
with 2D CDF importance sampling, fitted ACES Filmic, GPU-style spiral tiled parallelism,
progressive preview, cache-first scene graph, Receipt v2.0, CLI, and MCP tools.
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from software_factory import materials, mesh, render
from software_factory.cli import main as cli_main
from software_factory.mcp_server import handle_message


class TestRattleRenderCore(unittest.TestCase):
    def test_aces_fitted_and_burley_sss_and_hair_bsdf(self) -> None:
        # ACES fitted monotonicity, clamping, and exposure EV scaling
        r0, g0, b0 = render.aces_fitted(0.0, 0.0, 0.0)
        self.assertEqual((r0, g0, b0), (0.0, 0.0, 0.0))
        r1, g1, b1 = render.aces_fitted(1.0, 0.5, 0.25)
        self.assertGreater(r1, g1)
        self.assertGreater(g1, b1)
        self.assertLessEqual(r1, 1.0)
        r_hi, _, _ = render.aces_fitted(1.0, 0.5, 0.25, exposure_ev=2.0)
        self.assertGreater(r_hi, r1)

        # Christensen-Burley normalized diffusion profile:
        # at far-field radius (2.5 mm), red (d=1.0) scatters much farther than green/blue
        b_red = render.burley_diffusion_profile(2.5, 1.0)
        b_grn = render.burley_diffusion_profile(2.5, 0.37)
        b_blu = render.burley_diffusion_profile(2.5, 0.23)
        self.assertGreater(b_red, b_grn)
        self.assertGreater(b_grn, b_blu)
        # near entry point (0.2 mm), tighter blue/green density peaks higher (unit integral)
        self.assertGreater(
            render.burley_diffusion_profile(0.2, 0.23),
            render.burley_diffusion_profile(0.2, 1.0),
        )

        # Skin SSS terminator glow: at raw_ndl = -0.1 (just past terminator), red > blue
        sr, sg, sb = render.eval_sss_skin_diffuse(
            0.65, 0.45, 0.32,
            0.85, 0.80, 0.25, 0.12,
            (1.0, 0.37, 0.23),
            raw_ndl=-0.10,
            back_transmittance=0.4,
        )
        self.assertGreater(sr, sg)
        self.assertGreater(sg, sb)
        self.assertGreater(sr, 0.0)

        # Marschner / Kajiya-Kay hair BSDF produces positive finite RGB with backlight TT glow
        hr, hg, hb = render.eval_hair_bsdf(
            0.0, 0.0, -1.0,
            0.0, 1.0, 0.2,   # backlit
            0.0, -1.0, 0.0,  # viewer
            0.18, 0.10, 0.06,
            roughness=0.28,
        )
        self.assertGreater(hr, 0.0)
        self.assertGreater(hg, 0.0)
        self.assertGreater(hb, 0.0)
        self.assertTrue(all(math.isfinite(c) for c in (hr, hg, hb)))

    def test_hdri_environment_eval_and_2d_cdf_sampling(self) -> None:
        for preset in ("studio_rembrandt", "studio_softbox", "golden_hour", "overcast_daylight", "cyber_rim"):
            env = render.HDRIEnvironment(preset=preset, width=32, height=16)
            r, g, b = env.eval(-0.54, -0.74, 0.40)
            self.assertGreater(r + g + b, 0.0)
            dx, dy, dz, sr, sg, sb, pdf = env.sample(0.37, 0.63)
            self.assertAlmostEqual(dx * dx + dy * dy + dz * dz, 1.0, places=4)
            self.assertGreater(pdf, 0.0)
            self.assertGreater(sr + sg + sb, 0.0)
            self.assertEqual(len(env.digest()), 64)

    def test_bvh_exact_match_and_speedup_with_hair_curves(self) -> None:
        sc = render.build_human_bust_benchmark_scene(subdiv_level=1, hair_strand_count=36, width=64, height=64)
        bvh = render.RenderBVH(sc["parts"], sc["materials"], hair_strands=sc["hair_strands"])
        self.assertGreater(bvh.triangle_count, 5000)
        self.assertEqual(bvh.curve_segment_count, 36 * 5)
        self.assertGreater(bvh.node_count, 100)

        cam = sc["camera"]
        right, cam_up, forward = render.camera_basis(cam)
        rx, ry, rz = right
        ux, uy, uz = cam_up
        fx, fy, fz = forward
        cpx, cpy, cpz = cam.position
        persp_inv_f = max(cam.sensor_width_mm, 1e-6) / (max(cam.focal_mm, 1e-6) * max(cam.width, 1))

        hits_tri = 0
        hits_curve = 0
        for gy in range(12):
            py = int((gy + 0.5) * cam.height / 12)
            sy_n = (cam.height * 0.5 - (py + 0.5)) * persp_inv_f
            for gx in range(12):
                px = int((gx + 0.5) * cam.width / 12)
                sx_n = (px + 0.5 - cam.width * 0.5) * persp_inv_f
                dx = fx + sx_n * rx + sy_n * ux
                dy = fy + sx_n * ry + sy_n * uy
                dz = fz + sx_n * rz + sy_n * uz
                dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                ray = (cpx, cpy, cpz, dx / dl, dy / dl, dz / dl)
                nh = bvh.trace_closest_naive(*ray)
                bh = bvh.trace_closest(*ray)
                if nh is None:
                    self.assertIsNone(bh)
                else:
                    self.assertIsNotNone(bh)
                    assert bh is not None
                    self.assertAlmostEqual(nh[0], bh[0], places=5)
                    self.assertEqual(nh[1], bh[1])
                    if bh[1] >= 0:
                        hits_tri += 1
                    else:
                        hits_curve += 1
        self.assertGreater(hits_tri, 20)
        self.assertGreater(hits_curve, 0)

    def test_tiled_determinism_denoiser_progressive_and_cache_first_scene_graph(self) -> None:
        sc = render.build_human_bust_benchmark_scene(subdiv_level=0, hair_strand_count=20, width=64, height=64)
        parts = sc["parts"]
        mats = sc["materials"]
        hair = sc["hair_strands"]
        cam = sc["camera"]
        lights = sc["lights"]

        # Spiral tiles cover every pixel exactly once
        tiles = render.generate_spiral_tiles(64, 64, tile_size=16)
        self.assertEqual(len(tiles), 16)
        covered = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in tiles)
        self.assertEqual(covered, 64 * 64)

        # Tiled multi-core vs single-core pixel-identical SHA-256 + denoiser SNR gain
        bvh = render.RenderBVH(parts, mats, hair_strands=hair)
        cfg1 = render.PathTraceConfig(spp=2, max_bounces=2, tile_size=16, workers=1, denoise=True, denoise_iterations=3)
        cfg2 = render.PathTraceConfig(spp=2, max_bounces=2, tile_size=16, workers=2, denoise=True, denoise_iterations=3)
        r1 = render.render_pathtrace(parts, mats, cam, lights, hair_strands=hair, config=cfg1, bvh=bvh)
        r2 = render.render_pathtrace(parts, mats, cam, lights, hair_strands=hair, config=cfg2, bvh=bvh)
        self.assertEqual(r1.stats["rgba_sha256"], r2.stats["rgba_sha256"])
        self.assertGreater(r1.stats["denoise"]["snr_gain_db"], 0.0)
        self.assertGreater(r1.stats["coverage_pct"], 35.0)

        # Progressive preview: Pass 0 coarse faster than full render, 3 passes emitted
        seen_passes: list[int] = []
        prog = render.render_progressive(
            parts,
            mats,
            cam,
            lights,
            hair_strands=hair,
            stages=((0.25, 1, False), (0.50, 1, True), (1.00, 2, True)),
            base_config=cfg2,
            bvh=bvh,
            on_pass=lambda p: seen_passes.append(p.pass_index),
        )
        self.assertEqual(seen_passes, [0, 1, 2])
        self.assertEqual(len(prog.passes), 3)
        self.assertEqual(len(prog.passes[0].rgba_preview), 64 * 64 * 4)
        self.assertLess(prog.passes[0].pass_ms, prog.passes[2].pass_ms)

        # Cache-first SceneGraph: cold -> warm orbit (BVH hit) -> warm exact frame (frame hit) -> mutation invalidates
        sg = render.SceneGraph(parts, mats, hair_strands=hair, lights=lights)
        k0 = sg.geometry_key
        _, m_cold = sg.render(cam, config=cfg2)
        self.assertFalse(m_cold["frame_cache_hit"])
        self.assertFalse(m_cold["bvh_cache_hit"])

        cam_moved = render.CameraSpec(
            name="moved",
            position=(cam.position[0] + 0.05, cam.position[1], cam.position[2]),
            target=cam.target,
            width=cam.width,
            height=cam.height,
        )
        _, m_orbit = sg.render(cam_moved, config=cfg2)
        self.assertFalse(m_orbit["frame_cache_hit"])
        self.assertTrue(m_orbit["bvh_cache_hit"])
        self.assertTrue(m_orbit["hdri_cache_hit"])

        _, m_warm = sg.render(cam, config=cfg2)
        self.assertTrue(m_warm["frame_cache_hit"])
        self.assertLess(m_warm["wall_ms"], m_cold["wall_ms"])

        sg.set_hair_strands([])
        self.assertNotEqual(sg.geometry_key, k0)

    def test_render_pack_views_pathtrace_backend_and_receipt_tamper_detection(self) -> None:
        parts = [
            mesh.MeshPart(name="ball", category="body", material="skin", mesh=mesh.sphere_mesh(0.24, segments=14)),
        ]
        mats = {"skin": materials.skin_material("#D8A482")}
        cam = render.CameraSpec(name="pt_view", position=(0.0, -1.1, 0.0), target=(0.0, 0.0, 0.0), width=48, height=48)
        with tempfile.TemporaryDirectory() as td:
            outs = render.render_pack_views(parts, mats, [cam], render.LightRig(), Path(td), backend="rattle-pathtrace")
            self.assertEqual(len(outs), 1)
            self.assertEqual(outs[0].backend, "rattle-pathtrace")
            self.assertTrue(outs[0].png_path.exists())
            self.assertEqual(len(outs[0].png_sha256), 64)

            # Receipt v2.0 signing, verification, and tamper detection
            rcpt = render.build_rattle_render_receipt(
                scene_key="a" * 64,
                render_stats=outs[0].metadata,
                metrics={"bvh_speedup": 50.0},
                verdict_inputs={
                    "bvh_hit_exact": True,
                    "bvh_speedup_ok": True,
                    "denoiser_improved_snr": True,
                    "tiled_deterministic": True,
                    "cache_hit_ok": True,
                    "hair_and_sss_active": True,
                    "image_quality_ok": True,
                    "offline_safe": True,
                },
                proof_files=[outs[0].png_path],
                signing_key="test-secret-key",
            )
            ok, errs = render.verify_rattle_render_receipt(rcpt, verify_proofs=True, signing_key="test-secret-key")
            self.assertTrue(ok, errs)

            # Tamper with verdict -> must fail verification
            tampered = copy.deepcopy(rcpt)
            tampered["payload"]["metrics"]["bvh_speedup"] = 9999.0
            ok_t, errs_t = render.verify_rattle_render_receipt(tampered, verify_proofs=False, signing_key="test-secret-key")
            self.assertFalse(ok_t)
            self.assertTrue(any("mismatch" in e for e in errs_t))

            # Total verdict predicate denies any single False condition
            self.assertFalse(render.rattle_render_is_win(False, True, True, True, True, True, True, True))
            self.assertTrue(render.rattle_render_is_win(True, True, True, True, True, True, True, True))

    def test_contracts_mcp_and_cli_integration(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        self.assertTrue((repo / "contracts" / "rattle-render.md").is_file())
        rt_src = (repo / "rattle-render" / "src" / "lib.rt").read_text(encoding="utf-8")
        self.assertIn("pub fn rattle_render_is_win", rt_src)

        # MCP tools listed and executable
        listed = handle_message({"jsonrpc": "2.0", "id": 50, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertIn("render_pathtrace", names)
        self.assertIn("render_benchmark", names)

        r_pt = handle_message({
            "jsonrpc": "2.0",
            "id": 51,
            "method": "tools/call",
            "params": {
                "name": "render_pathtrace",
                "arguments": {"width": 48, "height": 48, "spp": 2, "progressive": True, "hair_strands": 16},
            },
        })
        self.assertFalse(r_pt["result"]["isError"])
        sc = r_pt["result"]["structuredContent"]
        self.assertEqual(sc["verdict"], "win")
        self.assertTrue(sc["receipt_verified"])
        self.assertIsNotNone(sc["progressive"])

        # CLI doctor + pathtrace
        self.assertEqual(cli_main(["render", "doctor", "--json"]), 0)
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "cli_pt.png"
            rc = cli_main([
                "render", "pathtrace",
                "--out", str(out_png),
                "--width", "48", "--height", "48", "--spp", "2", "--hair-strands", "16", "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(out_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
