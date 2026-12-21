import unittest

from software_factory.humanoit_steal import (
    ByteCache, FrameBudget, Garment, HairRibbons, McpViewport,
    MorphSliders, PatternPanel, bench_vs_incumbent, export_measurements_csv,
    export_obj, export_project, licence_receipt, run_worker_jobs,
)


class TestLicences(unittest.TestCase):
    def test_no_restricted_harvest(self):
        r = licence_receipt()
        self.assertEqual(r["copied_code_lines"], 0)
        self.assertEqual(r["restricted_assets_bundled"], 0)
        self.assertFalse(r["training_on_restricted_outputs"])
        rejected = {c["component"] for c in r["components"]
                    if c["action"] == "rejected"}
        self.assertTrue(any("DNA" in c for c in rejected))
        self.assertTrue(any("SAFE-Hair" in c for c in rejected))
        self.assertTrue(any("GPL" in c or "NeDO Blender" in c
                            for c in rejected))
        for c in r["components"]:
            if c["action"] != "rejected":
                self.assertNotIn("publisher", c["licence"])


class TestFrameBudget(unittest.TestCase):
    def test_pressure_steps_and_recovery(self):
        b = FrameBudget()
        self.assertAlmostEqual(b.budget_ms, 8.333, places=2)
        for _ in range(9):
            b.observe(12.0)
        self.assertEqual(b.pressure, 3)
        self.assertEqual(b.render_scale, 0.625)
        self.assertFalse(b.global_illumination)
        for _ in range(90):
            b.observe(4.0)
        self.assertEqual(b.pressure, 0)
        self.assertEqual(b.render_scale, 1.0)

    def test_temporal_refinement(self):
        b = FrameBudget()
        self.assertEqual(b.temporal_plan(100)["accumulate"], 0)
        self.assertEqual(b.temporal_plan(300, dragging=True)["accumulate"], 0)
        plan = b.temporal_plan(400)
        self.assertGreaterEqual(plan["accumulate"], 2)
        self.assertLessEqual(plan["accumulate"], 5)


class TestHair(unittest.TestCase):
    def test_counts_and_lod(self):
        h = HairRibbons(strands=12000)
        self.assertEqual(h.triangles, 12000 * 46)
        self.assertEqual(h.lod(1.0)["strands_drawn"], 12000)
        self.assertEqual(h.lod(4.0)["strands_drawn"], 3000)
        with self.assertRaises(ValueError):
            HairRibbons(strands=20001)

    def test_groom_tools_change_geometry(self):
        h = HairRibbons(strands=480, locks=24)
        before = list(h.centers)
        h.comb(0, (0.01, 0.0, 0.0), 1.0)
        h.curl(1)
        h.trim(2, 0.5)
        h.tint_lock(3, (0.5, 0.2, 0.6))
        self.assertNotEqual(before, h.centers)
        self.assertEqual(h.tint[60], (0.5, 0.2, 0.6))


class TestGarmentCacheMorph(unittest.TestCase):
    def test_garment_fit_key_and_preview(self):
        g = Garment(panels=[
            PatternPanel("front", [(0, 0), (0.4, 0), (0.4, 0.6), (0, 0.6)]),
            PatternPanel("back", [(0, 0), (0.4, 0), (0.4, 0.6), (0, 0.6)],
                         pleats=4)])
        g.sew("front", "back")
        self.assertAlmostEqual(g.panels[0].area(), 0.24)
        k1 = g.fit_key({"chest_m": 0.96})
        self.assertEqual(k1, g.fit_key({"chest_m": 0.96}))
        self.assertNotEqual(k1, g.fit_key({"chest_m": 1.02}))
        poses = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]] * 50
        self.assertEqual(g.dynamic_preview(poses)["fps"], 10.0)
        mid = Garment.interpolate_pose(
            [[(0.0, 0.0, 0.0)], [(2.0, 0.0, 0.0)]] * 25, 0.01)
        self.assertAlmostEqual(mid[0][0], 1.0)

    def test_byte_cache_lru(self):
        c = ByteCache(100)
        self.assertTrue(c.put("a", b"x" * 60))
        self.assertTrue(c.put("b", b"y" * 60))  # evicts a
        self.assertIsNone(c.get("a"))
        self.assertIsNotNone(c.get("b"))
        self.assertFalse(c.put("big", b"z" * 101))
        self.assertEqual(c.stats()["evictions"], 1)

    def test_morph_pin_holds(self):
        base = [(0.0, 1.6, 0.0)] * 10
        m = MorphSliders(
            base=base,
            bases={"height": {0: (0, 0.05, 0)}, "jaw": {1: (0.01, 0, 0)}},
            measurement_effect={"height": {"height_m": 0.05},
                                "jaw": {"height_m": -0.01}})
        m.pin("height_m", 0.0)
        m.set("jaw", 0.5)
        self.assertAlmostEqual(m.measurement("height_m"), 0.0, places=9)
        self.assertNotEqual(m.values["height"], 0.0)


class TestWorkersMcpExportBench(unittest.TestCase):
    def test_workers(self):
        out = run_worker_jobs({"measurement": lambda: 3,
                               "hair-order": lambda: [2, 1]})
        self.assertEqual(out["results"]["measurement"], 3)
        with self.assertRaises(ValueError):
            run_worker_jobs({"nope": lambda: 1})

    def test_mcp_scopes_and_tools(self):
        hair = HairRibbons(strands=240, locks=12)
        vp = McpViewport(hair=hair, scopes=("control", "capture"))
        self.assertTrue(vp.manifest())
        self.assertIn("camera", vp.call("viewport.orbit",
                                        {"azimuth_deg": 30}))
        self.assertIn("hair", vp.call("hair.groom",
                                      {"tool": "curl", "lock": 0}))
        with self.assertRaises(PermissionError):
            vp.call("project.export", {"format": "obj"})

    def test_export_and_bench(self):
        obj = export_obj([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        self.assertIn("f 1 2 3", obj)
        csv_text = export_measurements_csv(
            [{"measurement": "height_m", "target": 1.75, "fitted": 1.74,
              "min": 1.5, "max": 1.95}])
        self.assertIn("height_m", csv_text)
        self.assertTrue(export_project({"dna": {"height": 0.5}})[:2] == b"PK")
        bench = bench_vs_incumbent(strands=2000)
        self.assertEqual(bench["incumbent_v176"]["verdict"], "REJECT")
        self.assertGreater(
            bench["humanoit_architecture_target"]
            ["preview_speedup_vs_incumbent_x"][0], 100)
        self.assertEqual(bench["measured_clean_room"]["hair"]["strands"],
                         2000)


if __name__ == "__main__":
    unittest.main()
