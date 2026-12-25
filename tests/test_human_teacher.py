"""The teacher must stay anatomically intact when posed, stay inside the
scrubs, and come out of the renderer with correct transparency."""
import array
import math
import tempfile
import unittest
from pathlib import Path

from software_factory import human_opus56 as o
from software_factory import human_teacher as t
from software_factory.human_v9 import TIER1
from software_factory.materials import decode_png_rgba

needs_assets = unittest.skipUnless((TIER1 / "base.obj").exists(),
                                   "CC0 hm08 assets not on this machine")


@needs_assets
class PoseTest(unittest.TestCase):
    def test_bones_keep_their_length(self):
        chain = ["l-shoulder", "l-elbow", "l-hand"]
        for a, b in zip(chain, chain[1:]):
            p, q = t.joint(a), t.joint(b)
            moved = math.dist(t.lower_arm(p, 1.0), t.lower_arm(q, 1.0))
            self.assertAlmostEqual(moved, math.dist(p, q), delta=0.004)

    def test_hands_meet_in_front_below_the_chest(self):
        x, y, z = t.lower_arm(t.joint("l-hand"), 1.0)
        self.assertLess(abs(x), t.joint("l-shoulder")[0])
        self.assertLess(y, -0.12)
        self.assertLess(z, 1.05)

    def test_only_arms_are_weighted(self):
        pos, _, _, _, tags = t.posed_body()
        for p, (_, w) in zip(pos, tags):
            if p[2] > 1.50 or (abs(p[0]) < 0.10 and p[2] > 1.15):
                self.assertEqual(w, 0.0)
        arm = [p for p, (_, w) in zip(pos, tags) if w > 0.99]
        self.assertGreater(len(arm), 800)
        self.assertLess(max(p[1] for p in arm), 0.10)   # nothing behind him
        self.assertAlmostEqual(max(p[0] for p in arm),
                               -min(p[0] for p in arm), delta=0.01)


@needs_assets
class BlinkTest(unittest.TestCase):
    def ball(self, az, el, r):
        a, e, (cx, cy, cz) = math.radians(az), math.radians(el), o.EYE_CENTRE
        return (cx + r * math.cos(e) * math.sin(a),
                cy - r * math.cos(e) * math.cos(a), cz + r * math.sin(e))

    def elevation(self, p):
        cx, cy, cz = o.EYE_CENTRE
        return math.degrees(math.atan2(p[2] - cz, math.hypot(p[0] - cx, cy - p[1])))

    def test_the_margins_meet_and_clear_the_eyeball(self):
        for az in (-30, -10, 10, 30, 55):
            top, low = t.lid_margins(az)
            p = t.close_lid(self.ball(az, top, o.EYE_R + 0.0005), 1.0)
            self.assertAlmostEqual(self.elevation(p), low, delta=2.0)
            self.assertGreater(math.dist(p, o.EYE_CENTRE), o.EYE_R + 0.001)

    def test_lower_lid_brow_and_open_eye_do_not_move(self):
        low = self.ball(10, -30, o.EYE_R + 0.001)
        self.assertEqual(t.close_lid(low, 1.0), low)
        brow = (0.03, -0.158, 1.650)
        self.assertLess(math.dist(t.close_lid(brow, 1.0), brow), 0.0015)
        p = self.ball(10, 8, o.EYE_R)
        self.assertEqual(t.close_lid(p, 0.0), p)

    def test_both_sides_mirror(self):
        p = self.ball(12, 9, o.EYE_R + 0.001)
        a = t.close_lid(p, 0.7)
        b = t.close_lid((-p[0], p[1], p[2]), 0.7)
        self.assertAlmostEqual(a[0], -b[0], places=9)
        self.assertEqual(a[1:], b[1:])


@needs_assets
class ScrubTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skin = t.skin_surfaces(1)
        cls.cloth, cls.info = t.scrub_top(1)

    def test_neck_and_two_sleeves(self):
        self.assertEqual(set(self.info["trims"]),
                         {"garment_neck", "garment_hem_l", "garment_hem_r"})
        l, r = (self.info["trims"][f"garment_hem_{k}"] for k in "lr")
        self.assertAlmostEqual(l, r, delta=0.03)

    def test_the_top_is_shirt_sized(self):
        # an unposed fingertip once ended up inside a 1.2 m wide garment
        xs = [p[0] for p in self.cloth[0].pos]
        self.assertLess(max(xs) - min(xs), 0.62)
        self.assertGreater(max(xs) - min(xs), 0.45)

    def test_no_skin_shows_through_the_cloth(self):
        got = t.poke_through(self.skin, self.cloth, t.plate_camera())
        self.assertGreater(got["cloth_px"], 8000)
        self.assertGreater(got["skin_px"], 2500)
        self.assertEqual(got["leak_px"], 0, got)

    def test_leak_check_notices_a_tight_shirt(self):
        tight = [o.Surface(s.name, [
            tuple(p[a] - 0.022 * n[a] for a in range(3))
            for p, n in zip(s.pos, s.nrm)], s.nrm, s.uv, s.tris)
            for s in self.cloth]
        got = t.poke_through(self.skin, tight, t.plate_camera())
        self.assertGreater(got["leak_px"], 100)

    def test_pocket_sits_on_the_chest(self):
        pocket = next(s for s in self.cloth if s.name == "garment_pocket")
        cloth = t.Cloth(self.cloth[0].pos, self.cloth[0].nrm)
        x0, x1, z0, z1 = t.POCKET
        raised = 0
        for p in pocket.pos[::11]:
            self.assertLess(p[1], -0.05)               # on the front
            q, n = cloth.lay(p, 0.0)
            h = sum((p[a] - q[a]) * n[a] for a in range(3))
            self.assertLess(abs(h), 0.008)
            raised += h > 0.0005
        self.assertGreater(raised, len(pocket.pos[::11]) * 0.7)
        self.assertGreater(t.pocket_height((x0 + x1) / 2, (z0 + z1) / 2), 0.001)
        self.assertLess(t.pocket_height(x0 + 0.001, z0 + 0.001), 0)

    def test_v_neck_points_down_at_the_middle(self):
        neck = next(s for s in self.cloth if s.name == "garment_neck")
        x, _, z = min(neck.pos, key=lambda p: p[2])
        self.assertLess(abs(x), 0.02)
        self.assertGreater(z, 1.30)

    def test_trims_lie_on_the_cloth(self):
        cloth = t.Cloth(self.cloth[0].pos, self.cloth[0].nrm)
        for s in self.cloth[1:4]:
            for p in s.pos[6::14 * 9]:            # mid-width row
                q, _ = cloth.lay(p, 0.0)
                self.assertLess(math.dist(p, q), 0.004, s.name)


class DevelopTest(unittest.TestCase):
    def test_alpha_and_colour_of_a_known_frame(self):
        # 8x8: left half solid grey, one column half covered, rest empty
        w = h = 8
        hdr, aov = array.array("f"), array.array("f")
        for _ in range(h):
            for x in range(w):
                a = 1.0 if x < 4 else 0.5 if x == 4 else 0.0
                hdr.extend([0.4 * a] * 3)
                aov.extend([0, 0, 0, 0, 0, 0, 2.5 * a, 0])
        with tempfile.TemporaryDirectory() as d:
            for ext, data in (("hdr", hdr), ("aov", aov)):
                Path(d, f"x.{ext}").write_bytes(data.tobytes())
            png, info = t.develop(Path(d) / "x", w, h)
        _, _, px = decode_png_rgba(png)
        row = [tuple(px[i * 4:i * 4 + 4]) for i in range(w)]
        self.assertEqual([p[3] for p in row], [255] * 4 + [128, 0, 0, 0])
        self.assertEqual(row[0][:3], row[4][:3])      # no dark fringe
        self.assertEqual(info["bbox_px"], [0, 0, 5, 8])

    def test_a_lone_hair_is_faint_not_black(self):
        w = h = 24                        # solid block below, one strand above
        hdr, aov = array.array("f"), array.array("f")
        for y in range(h):
            for x in range(w):
                a = 1.0 if y >= 12 else 0.10 if (x, y) == (6, 3) else 0.0
                hdr.extend([0.4 * a] * 3)
                aov.extend([0, 0, 0, 0, 0, 0, 2.8 * a, 0])
        with tempfile.TemporaryDirectory() as d:
            for ext, data in (("hdr", hdr), ("aov", aov)):
                Path(d, f"x.{ext}").write_bytes(data.tobytes())
            png, _ = t.develop(Path(d) / "x", w, h)
        _, _, px = decode_png_rgba(png)
        hair, block = (px[(y * w + x) * 4:(y * w + x) * 4 + 4]
                       for x, y in ((6, 3), (6, 20)))
        self.assertLess(hair[3], 40)
        self.assertLess(abs(hair[0] - block[0]), 12)

    @needs_assets
    def test_scene_file_leaves_the_portrait_module_alone(self):
        before = o.solid_files
        with tempfile.TemporaryDirectory() as d:
            cfg = t.scene_file(Path(d), t.plate_camera(),
                               {"body_skin": Path("/x/body_skin.mesh")})
            text = cfg.read_text()
        self.assertIs(o.solid_files, before)
        self.assertIn("mesh 0 0 /x/body_skin.mesh", text)
        self.assertNotIn("garment", text)
        self.assertIn("backdrop_in 0 0 0", text)


if __name__ == "__main__":
    unittest.main()
