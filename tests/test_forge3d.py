"""Forge3D lane tests: cleanup, CSG, selectors, transactions, rig/animate,
render proof, export, inventory, bench. Inspiration licences are asserted
so the GPL-external rule for Sculta can never silently regress."""

import math
import tempfile
import unittest
from pathlib import Path

from software_factory.forge3d import (
    AnimationClip,
    ForgeDocument,
    Keyframe,
    auto_rig,
    bench_forge3d,
    completeness_inventory,
    csg_boolean,
    decimate,
    demo_forge3d,
    eval_forge_pipe,
    export_forge,
    fast_preview,
    forge3d_is_win,
    mesh_hash,
    normals_report,
    pose_mesh,
    preview_png,
    procedural_clip,
    render_proof,
    repair_mesh,
    select,
    solve_two_bone_ik,
    weld_vertices,
)
from software_factory.mesh import Mesh, eval_pipe, mesh_stats


class CleanupTests(unittest.TestCase):
    def test_repair_fills_hole_and_restores_volume(self):
        broken = eval_pipe("box(2,2,2)")
        broken.triangles = broken.triangles[2:]
        fixed, report = repair_mesh(broken)
        self.assertEqual(report["holes"]["holes_found"], 1)
        self.assertTrue(mesh_stats(fixed)["watertight"])
        self.assertAlmostEqual(mesh_stats(fixed)["volume"], 8.0, places=6)

    def test_repair_welds_soup_and_drops_degenerate(self):
        box = eval_pipe("box(1,1,1)")
        verts, tris = [], []
        for a, b, c in box.triangles:
            base = len(verts)
            verts.extend((box.vertices[a], box.vertices[b], box.vertices[c]))
            tris.append((base, base + 1, base + 2))
        tris.append((0, 0, 1))  # degenerate
        soup = Mesh(vertices=verts, triangles=tris)
        fixed, report = repair_mesh(soup)
        self.assertGreater(report["vertices_welded_away"], 0)
        self.assertEqual(report["degenerate_removed"], 1)
        self.assertTrue(mesh_stats(fixed)["watertight"])

    def test_weld_and_normals(self):
        sphere = eval_pipe("sphere(1,16)")
        welded = weld_vertices(sphere, 1e-6)
        self.assertLessEqual(len(welded.vertices), len(sphere.vertices))
        report = normals_report(sphere)
        self.assertLess(report["vertex_unit_error_max"], 1e-6)
        self.assertEqual(report["zero_face_normals"], 0)

    def test_decimate_hits_target(self):
        sphere = eval_pipe("sphere(1,24)")
        small, report = decimate(sphere, ratio=0.25)
        self.assertLessEqual(len(small.triangles), report["target_triangles"])
        self.assertLess(len(small.triangles), len(sphere.triangles))
        self.assertIn("not QEM", report["method"])


class CsgTests(unittest.TestCase):
    def test_cut_box_minus_cylinder_genus_and_volume(self):
        mesh, report = csg_boolean(eval_pipe("box(2,2,2)"),
                                   eval_pipe("cyl(0.5,3,24)"), "cut",
                                   resolution=24)
        stats = mesh_stats(mesh)
        self.assertTrue(stats["watertight"])
        self.assertEqual(stats["genus"], 1)
        analytic = 8.0 - math.pi * 0.25 * 2.0
        self.assertLess(abs(stats["volume"] - analytic) / analytic, 0.02)
        self.assertEqual(report["op"], "cut")

    def test_union_intersect_xor_volumes_ordered(self):
        a, b = eval_pipe("box(2,2,2)"), eval_pipe("sphere(1.2,20)")
        volumes = {}
        for op in ("union", "intersect", "xor"):
            mesh, _ = csg_boolean(a, b, op, resolution=20)
            self.assertTrue(mesh_stats(mesh)["watertight"], op)
            volumes[op] = mesh_stats(mesh)["volume"]
        self.assertGreater(volumes["union"], volumes["intersect"])
        self.assertGreater(volumes["xor"], 0.0)

    def test_csg_rejects_bad_op_and_empty(self):
        with self.assertRaises(ValueError):
            csg_boolean(eval_pipe("box(1,1,1)"), eval_pipe("box(1,1,1)"), "nope")
        with self.assertRaises(ValueError):
            csg_boolean(eval_pipe("box(1,1,1)"),
                        eval_pipe("box(3,3,3)"), "cut", resolution=12)


class PipeAndSelectorTests(unittest.TestCase):
    def test_pipe_extensions(self):
        mesh, report = eval_forge_pipe(
            "box(2,2,2) | cut(cyl(0.5,3,24), 24) | cleanup | ground")
        stats = mesh_stats(mesh)
        self.assertTrue(stats["watertight"])
        self.assertAlmostEqual(stats["bounds_min"][2], 0.0, places=6)
        self.assertEqual(len(report["steps"]), 4)

    def test_pipe_deform_and_errors(self):
        mesh, _ = eval_forge_pipe("cyl(0.5,2,16) | twist(90) | taper(0.5)")
        self.assertTrue(mesh_stats(mesh)["watertight"])
        with self.assertRaises(ValueError):
            eval_forge_pipe("box(1,1,1) | frobnicate(3)")
        with self.assertRaises(ValueError):
            eval_forge_pipe("box(1,1,1) | cut(cyl(0.2,2)")

    def test_semantic_selectors_on_box(self):
        box = eval_pipe("box(2,2,2)")
        self.assertEqual(select(box, "top")["count"], 2)
        self.assertEqual(select(box, "bottom")["count"], 2)
        self.assertEqual(select(box, "sides")["count"], 8)
        self.assertEqual(select(box, "top_rim")["count"], 4)
        self.assertEqual(select(box, "outer_rim")["count"], 8)
        self.assertGreater(select(box, "vertical")["count"], 0)
        with self.assertRaises(ValueError):
            select(box, "diagonal-ish")


class TransactionTests(unittest.TestCase):
    def test_apply_undo_redo_snapshot_diff(self):
        doc = ForgeDocument(eval_pipe("box(2,2,2)"), require_watertight=True)
        base = doc.snapshot("base")
        doc.apply("grow", lambda m: eval_pipe("box(3,3,3)"))
        self.assertNotEqual(doc.history()["current_sha256"], base["sha256"])
        self.assertGreater(doc.diff("base")["volume_delta"], 0)
        doc.undo()
        self.assertEqual(doc.history()["current_sha256"], base["sha256"])
        doc.redo()
        self.assertNotEqual(doc.history()["current_sha256"], base["sha256"])
        doc.restore("base")
        self.assertTrue(doc.diff("base")["identical"])

    def test_failed_apply_rolls_back(self):
        doc = ForgeDocument(eval_pipe("box(2,2,2)"))
        before = doc.history()["current_sha256"]

        def explode(_mesh):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            doc.apply("explode", explode)
        self.assertEqual(doc.history()["current_sha256"], before)
        self.assertEqual(doc.history()["undo_depth"], 0)


class RigAnimateTests(unittest.TestCase):
    def test_chain_and_humanoid_rigs_pose(self):
        mesh = eval_pipe("capsule(0.3,1.2,16,6)")
        for kind, rotations in (("chain", {"chain_2": (0.0, 0.0, 40.0)}),
                                ("humanoid", {"upper_arm_l": (0.0, 30.0, 0.0)})):
            rig = auto_rig(mesh, kind=kind)
            self.assertTrue(rig.stats()["weights_valid"], kind)
            posed = pose_mesh(mesh, rig, rotations)
            moved = sum(abs(a[d] - b[d])
                        for a, b in zip(mesh.vertices, posed.vertices)
                        for d in range(3))
            self.assertGreater(moved, 0.01, kind)

    def test_clip_sample_loop_and_bake(self):
        clip = AnimationClip(
            name="test", loop="loop",
            keyframes=[Keyframe(0.0, {"chain_1": (0.0, 0.0, 170.0)}),
                       Keyframe(1.0, {"chain_1": (0.0, 0.0, -170.0)})])
        mid = clip.sample(0.5).rotations_deg["chain_1"][2]
        self.assertAlmostEqual(abs(mid), 180.0, places=6)  # wrap-aware
        self.assertAlmostEqual(clip.sample(1.5).rotations_deg["chain_1"][2],
                               clip.sample(0.5).rotations_deg["chain_1"][2])
        mesh = eval_pipe("capsule(0.3,1.2,12,4)")
        baked = procedural_clip("wave", bone="chain_2").bake(
            mesh, auto_rig(mesh, kind="chain"), fps=6.0)
        self.assertGreater(baked["distinct_frames"], 1)

    def test_two_bone_ik_exact(self):
        result = solve_two_bone_ik((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.8, 0.8)
        self.assertTrue(result["reachable"])
        self.assertLess(result["segment_a_error"], 1e-9)
        self.assertLess(result["segment_b_error"], 1e-9)


class RenderExportInventoryTests(unittest.TestCase):
    def test_render_proof_wins_and_is_deterministic(self):
        mesh, _ = eval_forge_pipe("box(2,2,2) | cut(cyl(0.5,3,24), 20)")
        proof = render_proof(mesh, size=64)
        self.assertEqual(proof["verdict"], "win")
        self.assertEqual(proof["invariants_passed"], 9)
        rgba_a, stats_a = fast_preview(mesh, width=48, height=48)
        rgba_b, _ = fast_preview(mesh, width=48, height=48)
        self.assertEqual(rgba_a, rgba_b)
        self.assertGreater(stats_a["coverage_pct"], 1.0)

    def test_exports_and_preview_png(self):
        mesh = eval_pipe("sphere(1,16)")
        rig = auto_rig(mesh, kind="chain", chain_bones=4)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("glb", "obj", "stl"):
                result = export_forge(mesh, Path(tmp) / f"m.{ext}", rig=rig)
                self.assertGreater(result["bytes"], 0)
                self.assertEqual(len(result["sha256"]), 64)
            glb = (Path(tmp) / "m.glb").read_bytes()
            self.assertEqual(glb[:4], b"glTF")
            png = preview_png(mesh, Path(tmp) / "p.png", size=64)
            self.assertGreater(png["bytes"], 0)
            with self.assertRaises(ValueError):
                export_forge(mesh, Path(tmp) / "m.xyz")

    def test_inventory_licences_and_honest_gaps(self):
        inventory = completeness_inventory()
        licences = {i["repo"]: i["licence"] for i in inventory["inspirations"]}
        self.assertEqual(licences["wrong-nebula/sculta"], "GPL-3.0")
        self.assertIn("external", inventory["inspirations"][0]["use"])
        self.assertGreater(inventory["summary"]["implemented"], 0)
        self.assertGreater(inventory["summary"]["partial"], 0)
        self.assertGreater(inventory["summary"]["not_claimed"], 0)

    def test_verdict_predicate(self):
        self.assertTrue(forge3d_is_win(
            cleanup_watertight=True, csg_watertight=True,
            selectors_nonempty=True, snapshot_undo_ok=True,
            rig_weights_valid=True, clip_baked=True, render_proof_win=True,
            exports_ok=True, bench_identical=True))
        self.assertFalse(forge3d_is_win(
            cleanup_watertight=True, csg_watertight=False,
            selectors_nonempty=True, snapshot_undo_ok=True,
            rig_weights_valid=True, clip_baked=True, render_proof_win=True,
            exports_ok=True, bench_identical=True))

    def test_rattle_core_has_ensures_only(self):
        root = Path(__file__).resolve().parents[1]
        rt = (root / "rattle-forge3d" / "src" / "lib.rt").read_text()
        self.assertIn("ensures win", rt)
        self.assertNotIn("unproved", rt)
        self.assertNotIn("axiom", rt)
        self.assertTrue((root / "contracts" / "rattle-forge3d.md").exists())


class BenchDemoTests(unittest.TestCase):
    def test_bench_identical_output_and_speedup(self):
        bench = bench_forge3d(naive_repeats=2, fast_repeats=10)
        self.assertTrue(bench["identical_output"])
        self.assertGreater(bench["speedup"], 1.0)
        self.assertTrue(bench["csg_watertight"])
        self.assertEqual(bench["verdict"], "win")

    def test_demo_wins(self):
        demo = demo_forge3d()
        self.assertEqual(demo["verdict"], "win")
        self.assertTrue(demo["pipe_stats"]["watertight"])
        self.assertEqual(demo["render_proof"]["invariants_passed"], 9)
        self.assertEqual(mesh_hash(eval_pipe("box(1,1,1)")),
                         mesh_hash(eval_pipe("box(1,1,1)")))


if __name__ == "__main__":
    unittest.main()
