import time
import unittest

from software_factory.human_converged import (
    GuideHair, SoABuffers, collar_tube, contact_ao, dual_shell_eyes,
    hair_ribbon_part, scalp_mask, strand_brows)
from software_factory.humanoit_steal import (
    ByteCache, FrameBudget, Garment, HairRibbons, MorphSliders,
    licence_receipt)


class TestLicenceCleanup(unittest.TestCase):
    def test_sss_and_porcelain_rejected_until_proven(self):
        comps = {c["component"]: c for c in licence_receipt()["components"]}
        for name in ("Soft Porcelain v1 texture maps",
                     "separable SSS scattering"):
            self.assertEqual(comps[name]["action"], "rejected")
            self.assertIn("unproven", comps[name]["licence"])


class TestP1Fixes(unittest.TestCase):
    def test_trim_idempotent(self):
        h = HairRibbons(strands=480, locks=24)
        h.trim(0, 0.5)
        once = list(h.centers)
        h.trim(0, 0.5)
        self.assertEqual(once, h.centers)
        h.trim(0, 1.0)
        h.trim(0, 0.5)
        self.assertEqual(once, h.centers)

    def test_cache_o1_lru(self):
        c = ByteCache(1000)
        for i in range(200):
            c.put(str(i), b"x" * 10)
        self.assertEqual(c.used, 1000)
        self.assertIsNotNone(c.get("199"))
        c.put("new", b"y" * 10)  # evicts LRU, not 199
        self.assertIsNotNone(c.get("199"))
        self.assertLessEqual(c.used, 1000)

    def test_garment_catmull_rom_smooth(self):
        poses = [[(float(i), 0.0, 0.0)] for i in range(50)]
        # exact at pose points, C1-ish between (no velocity pop)
        self.assertAlmostEqual(
            Garment.interpolate_pose(poses, 10 / 50)[0][0], 10.0, places=6)
        mid = Garment.interpolate_pose(poses, 10.5 / 50)[0][0]
        self.assertAlmostEqual(mid, 10.5, places=6)

    def test_framebudget_taa_no_stale(self):
        b = FrameBudget()
        p1 = b.temporal_plan(200)
        self.assertGreater(p1["accumulate"], 0)
        self.assertEqual(len(p1["jitter"]), p1["accumulate"])
        drag = b.temporal_plan(400, dragging=True)
        self.assertEqual(drag["accumulated"], 0)
        self.assertTrue(drag["reset_history"])
        p2 = b.temporal_plan(1000)
        self.assertEqual(p2["accumulated"], 5)
        self.assertTrue(p2["complete"])

    def test_multi_pin_solver_and_incremental(self):
        base = [(0.0, 1.6, 0.0)] * 20
        m = MorphSliders(
            base=base,
            bases={"a": {0: (0.01, 0, 0)}, "b": {1: (0, 0.01, 0)},
                   "c": {2: (0, 0, 0.01)}, "d": {3: (0.005, 0, 0)}},
            measurement_effect={
                "a": {"height": 0.05, "chest": 0.02},
                "b": {"height": -0.03, "chest": 0.04},
                "c": {"height": 0.01, "chest": -0.05},
                "d": {"height": 0.02, "chest": 0.01}})
        m.pin("height", 0.0)
        m.pin("chest", 0.0)
        m.set("a", 0.6)
        self.assertAlmostEqual(m.measurement("height"), 0.0, places=9)
        self.assertAlmostEqual(m.measurement("chest"), 0.0, places=9)
        self.assertTrue(m.last_dirty)
        self.assertLess(len(m.last_dirty), 20)
        verts1 = m.apply()
        self.assertEqual(m.last_dirty, set())  # incremental no-op
        self.assertEqual(verts1, m.apply())


class TestConvergedCore(unittest.TestCase):
    def test_soa_buffers(self):
        buf = SoABuffers()
        buf.append((1, 2, 3), ao=0.5)
        self.assertEqual(buf.count, 1)
        self.assertEqual(buf.pos(0), (1.0, 2.0, 3.0))
        self.assertEqual(buf.positions.typecode, "f")

    def test_scalp_mask(self):
        self.assertEqual(scalp_mask((0, 0, 1)), 1.0)       # crown
        self.assertEqual(scalp_mask((0, -1, -0.2)), 0.0)   # face
        self.assertEqual(scalp_mask((0, 1, -0.1)), 1.0)    # back

    def test_guide_hair_collision_and_stratified_lod(self):
        hair = GuideHair(guides=60, children_per_guide=20, knots=8).build()
        self.assertEqual(hair.strands, 1200)
        self.assertEqual(hair.buffers.count, 1200 * 8)
        lod = hair.lod_strands(4.0)
        self.assertTrue(0 < len(lod) < 1200)
        guides_present = {s // 20 for s in lod}
        self.assertGreater(len(guides_present), 50)  # clumps survive
        part = hair_ribbon_part(hair)
        self.assertTrue(part.mesh.triangles)

    def test_eyes_brows_collar_ao(self):
        eyes = dual_shell_eyes()
        self.assertEqual(len(eyes), 8)
        brows = strand_brows(per_brow=50)
        self.assertTrue(all(p.mesh.triangles for p in brows))
        collar = collar_tube()
        self.assertTrue(collar.ao)
        receipt = contact_ao([collar])
        self.assertEqual(receipt["occluders"], 4)

    def test_bench_speed(self):
        t0 = time.perf_counter()
        hair = GuideHair().build()
        self.assertLess(time.perf_counter() - t0, 5.0)
        self.assertEqual(hair.strands, 12000)


if __name__ == "__main__":
    unittest.main()
