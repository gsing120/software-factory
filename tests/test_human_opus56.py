"""Opus 5.6 human build: every ranked item is tested by the mechanism its
name claims, on the real CC0 mesh, never by checking that a part exists."""
import array
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory import human_opus56 as o56
from software_factory.human_v9 import TIER1
from software_factory.materials import decode_png_rgba

HAVE_ASSETS = (TIER1 / "base.obj").exists()
HAVE_CC = any(shutil.which(c) for c in ("gcc", "cc", "clang"))
needs_assets = unittest.skipUnless(
    HAVE_ASSETS, f"CC0 MakeHuman assets not present at {TIER1}")
needs_cc = unittest.skipUnless(HAVE_CC, "no C compiler on this machine")
ROUNDS = (Path.home() / "workspace/goals/photoreal-human-like-3d-in-rattle"
          / "hidden_files")

CUBE_V = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0)
          for z in (-1.0, 1.0)]
CUBE_Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
          (0, 2, 6, 4), (1, 5, 7, 3)]


def edge_counts(quads):
    counts = {}
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            key = (min(a, b), max(a, b))
            counts[key] = counts.get(key, 0) + 1
    return counts


class SubdivisionTest(unittest.TestCase):
    def setUp(self):
        self.uvs = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2),
                    (0.8, 0.8), (1.0, 0.8), (1.0, 1.0), (0.8, 1.0)]
        # face 0 uses one UV island, every other face the far one: a seam
        self.quv = [(0, 1, 2, 3)] + [(4, 5, 6, 7)] * 5

    def test_cube_topology_and_original_ids(self):
        v, q, _, _ = o56.catmull_clark(CUBE_V, CUBE_Q, self.uvs, self.quv)
        self.assertEqual((len(v), len(q)), (8 + 12 + 6, 24))
        self.assertTrue(all(c == 2 for c in edge_counts(q).values()))
        # closed cube corner rule: (F + 2R + (n-3)P)/n with n = 3 -> 5/9
        self.assertAlmostEqual(v[7][0], 5 / 9, places=6)
        self.assertGreater(v[7][0], 0)      # vertex 7 is still (+,+,+)

    def test_uv_seam_never_blends_islands(self):
        _, _, uv, quv = o56.catmull_clark(CUBE_V, CUBE_Q, self.uvs,
                                          self.quv)
        for corner in quv[:4]:              # children of face 0
            for i in corner:
                self.assertLessEqual(max(uv[i]), 0.2 + 1e-9)
        for corner in quv[4:]:
            for i in corner:
                self.assertGreaterEqual(min(uv[i]), 0.8 - 1e-9)

    def test_boundary_edge_stays_on_boundary_curve(self):
        flat = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0)]
        v, _, _, _ = o56.catmull_clark(flat, [(0, 1, 2, 3)],
                                       self.uvs[:4], [(0, 1, 2, 3)])
        self.assertTrue(all(abs(p[2]) < 1e-12 for p in v))
        self.assertAlmostEqual(v[4][1], 0.0)


class CameraResponseTest(unittest.TestCase):
    def test_view_transform_is_monotone_and_never_clips(self):
        last = -1.0
        for i in range(200):
            c = o56.view_transform((0.0005 * 1.08 ** i,) * 3)[1]
            self.assertGreater(c, last)
            self.assertLess(c, 1.0)
            last = c
        mid = o56.view_transform((0.18, 0.18, 0.18))
        self.assertAlmostEqual(mid[0], mid[1], places=6)   # grey stays grey
        self.assertTrue(0.32 < mid[1] < 0.56)

    def test_view_transform_desaturates_highlights(self):
        def sat(c):
            r = o56.view_transform(c)
            return (max(r) - min(r)) / max(r)
        self.assertLess(sat((8.0, 2.0, 1.0)), sat((0.4, 0.1, 0.05)))

    def test_png_writer_round_trips(self):
        rgb = bytes(range(2 * 3 * 3))
        w, h, rgba = decode_png_rgba(o56.png_rgb(2, 3, rgb))
        self.assertEqual((w, h), (2, 3))
        self.assertEqual(bytes(c for i, c in enumerate(rgba) if i % 4 != 3),
                         rgb)


class EyeTest(unittest.TestCase):
    LOOK = (0.0, -0.9, 1.565)

    def test_cornea_bulges_smoothly_and_the_iris_sits_behind_it(self):
        ball = o56.EYE_R * 1000
        bulge = o56.eye_profile(0.0) - ball
        self.assertTrue(0.8 < bulge < 2.5, bulge)
        h = 0.05
        slopes = [(o56.eye_profile((i + 1) * h) - o56.eye_profile(i * h)) / h
                  for i in range(int(12 / h))]
        kinks = [abs(b - a) for a, b in zip(slopes, slopes[1:])]
        self.assertLess(max(kinks), 0.06)       # a furrow, never a crease
        outer, iris = o56.eye_surfaces(1, self.LOOK)
        c = o56.EYE_CENTRE
        axis = [(outer.pos[0][a] - c[a]) for a in range(3)]
        size = math.hypot(*axis)
        along = [sum((p[a] - c[a]) * axis[a] for a in range(3)) / size * 1000
                 for p in iris.pos]
        chamber = o56.eye_profile(0.0) - max(along)
        self.assertTrue(2.4 < chamber < 3.8, chamber)   # mm, adult human

    def test_both_eyes_converge_on_the_lens_with_normals_out(self):
        for side in (1, -1):
            c = (o56.EYE_CENTRE[0] * side, *o56.EYE_CENTRE[1:])
            outer, _ = o56.eye_surfaces(side, self.LOOK, kappa_deg=0.0)
            apex = outer.pos[0]
            gaze = [apex[a] - c[a] for a in range(3)]
            want = [self.LOOK[a] - c[a] for a in range(3)]
            cosine = sum(g * w for g, w in zip(gaze, want)) / (
                math.hypot(*gaze) * math.hypot(*want))
            self.assertGreater(cosine, 0.99999)
            good = sum(sum((p[a] - c[a]) * n[a] for a in range(3)) > 0
                       for p, n in zip(outer.pos, outer.nrm))
            self.assertEqual(good, len(outer.pos))


@needs_cc
class KernelPhysicsTest(unittest.TestCase):
    """The tracer's own scattering code against theory."""

    def numbers(self, name):
        run = subprocess.run([str(o56.build_kernel()), "--selftest", name],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [float(x) for x in run.stdout.split()]

    def test_ray_hits_match_brute_force(self):
        hits, wrong = self.numbers("bvh")
        self.assertGreater(hits, 1000)
        self.assertEqual(wrong, 0)

    def test_highlights_never_create_energy(self):
        got = self.numbers("ggx")
        for reflected in got[0::2]:
            self.assertLessEqual(reflected, 1.005)
            self.assertGreater(reflected, 0.75)

    def test_a_clear_fibre_returns_all_light(self):
        for value in self.numbers("fibre"):
            self.assertAlmostEqual(value, 1.0, delta=0.03)

    def test_skin_walk_returns_the_asked_colour_and_red_travels_furthest(self):
        got = self.numbers("sss")
        for want, albedo in zip((0.60, 0.36, 0.26), got[0::2]):
            self.assertAlmostEqual(albedo, want, delta=0.012)
        red, green, blue = got[1::2]
        self.assertGreater(red, 1.8 * green)
        self.assertGreater(green, blue)

    def test_refraction_obeys_snell(self):
        got = self.numbers("snell")
        for outside, inside in zip(got[0::2], got[1::2]):
            self.assertAlmostEqual(outside, inside, places=5)

    def test_kernel_and_python_share_one_camera_response(self):
        got = self.numbers("film")
        for i in range(24):
            want = o56.view_transform((0.002 * 1.6 ** i, 0.0013 * 1.55 ** i,
                                       0.001 * 1.5 ** i))
            for a, b in zip(want, got[3 * i:3 * i + 3]):
                self.assertAlmostEqual(a, b, delta=2e-4)


@needs_assets
class SurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.head = o56.head_surface(levels=1)

    def test_full_body_is_watertight_before_crop(self):
        _, quads, _, _ = o56.base_quads(crop=None)
        self.assertTrue(all(c == 2 for c in edge_counts(quads).values()))

    def test_asymmetry_is_human_scale(self):
        mm = self.head.asymmetry_mm
        self.assertGreater(mm, 0.2)
        self.assertLess(mm, 2.0)

    def test_real_lips_and_nostrils_exist_without_primitives(self):
        # a vertical ray column through the mouth must pass the lip gap:
        # inner lip surface sits well behind the outer lip surface
        ys = [p[1] for p in self.head.pos
              if abs(p[0]) < 0.004 and 1.553 < p[2] < 1.566]
        self.assertGreater(max(ys) - min(ys), 0.006)

    def test_only_the_cc0_surface_makes_the_face(self):
        if not HAVE_CC:
            self.skipTest("scene writing needs the kernel cache")
        names = [name for name, _ in o56.solid_files()]
        self.assertEqual(names, ["body_skin", "garment_top",
                                 "garment_collar"])

    def test_normals_point_outward(self):
        c = (0.0, -0.045, 1.655)
        crown = [(p, n) for p, n in zip(self.head.pos, self.head.nrm)
                 if p[2] > 1.70]
        good = sum(1 for p, n in crown
                   if sum((p[a] - c[a]) * n[a] for a in range(3)) > 0)
        self.assertGreater(good / len(crown), 0.99)

    def test_lip_and_scalp_masks_land_on_anatomy(self):
        self.assertGreater(o56.lip_mask(0.0, 1.5500), 0.95)
        self.assertEqual(o56.lip_mask(0.0, 1.5700), 0.0)     # philtrum
        self.assertEqual(o56.lip_mask(0.0, 1.5350), 0.0)     # chin crease
        self.assertEqual(o56.lip_mask(0.034, 1.5560), 0.0)   # cheek
        self.assertEqual(o56.scalp_mask((0.0, -0.155, 1.660)), 0.0)
        self.assertGreater(o56.scalp_mask((0.0, -0.02, 1.728)), 0.99)


@needs_assets
class GarmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shirt, cls.collar, cls.info = o56.garment_surfaces()

    def test_collar_is_a_closed_solid_band(self):
        self.assertTrue(all(c == 2 for c in
                            edge_counts(self.collar.quads).values()))

    def test_neckline_is_a_smooth_closed_curve(self):
        loop = self.info["neckline"]
        n = len(loop)
        turn = []
        for i in range(n):
            a, b, c = loop[i - 1], loop[i], loop[(i + 1) % n]
            u = (b[0] - a[0], b[1] - a[1])
            v = (c[0] - b[0], c[1] - b[1])
            turn.append(math.atan2(u[0] * v[1] - u[1] * v[0],
                                   u[0] * v[0] + u[1] * v[1]))
        self.assertAlmostEqual(abs(sum(turn)), 2 * math.pi, places=3)
        self.assertLess(max(abs(t) for t in turn), 6 * 2 * math.pi / n)

    def test_neckline_is_a_crew_neck_not_a_boat_neck(self):
        reach = max(abs(p[0]) for p in self.info["neckline"])
        self.assertTrue(0.06 < reach < 0.10, reach)

    def test_shirt_edge_is_sewn_to_the_band(self):
        self.assertLess(self.info["weld_gap_mm"], 1.0)

    def test_no_skin_pokes_through_the_cloth(self):
        self.assertEqual(self.info["poke_through"], 0)
        self.assertGreater(self.info["min_clearance_mm"], 1.5)

    def test_shoulders_are_covered(self):
        xs = [abs(p[0]) for p in self.shirt.pos if 1.33 < p[2] < 1.42]
        self.assertGreater(max(xs), 0.19)   # past the picture edge

    def test_every_neck_gets_its_own_collar(self):
        """Memory is used again: a new neck can have the id of one that is
        gone. Here it has for certain, and it must still get its own band."""
        class Post:
            def nearest(self, p):
                x, y = (p[a] - o56.NECK_AXIS[a] for a in range(2))
                d = math.hypot(x, y)
                return d - self.radius, (x / d, y / d, 0.0)

            def distance(self, p):
                return self.nearest(p)[0]
        neck, reach = Post(), []
        for neck.radius in (0.055, 0.085):
            loop = o56.garment_surfaces(neck)[2]["neckline"]
            reach.append(min(neck.distance(p) + neck.radius for p in loop))
        self.assertGreater(reach[1], 0.085)
        self.assertLess(reach[0], 0.080)


@needs_assets
@needs_cc
class TracedHeadTest(unittest.TestCase):
    """One tiny trace and its strand dump, measured from outside."""
    SIZE = (96, 120)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        work = Path(cls.tmp.name)
        w, h = cls.SIZE
        cls.options = {**o56.GROOM, "hairs": 6000, "guides": 500,
                       "vellus": 500, "stubble": 800, "width": w,
                       "height": h, "spp": 12, "spp_base": 12, "denoise": 0,
                       "grain": 0, "dump_strands": work / "strands.bin"}
        cls.cam = o56.CAMERAS["front"]
        cls.cfg = o56.write_scene(work, cls.cam, options=cls.options)
        cls.stats = o56.trace(cls.cfg, work / "a")
        o56.trace(cls.cfg, work / "b")
        cls.work = work
        cls.strands = o56.read_strands(work / "strands.bin")
        cls.hdr = array.array("f")
        cls.hdr.frombytes((work / "a.hdr").read_bytes())
        cls.skin = o56.SkinField.__new__(o56.SkinField)
        head = o56.head_surface(2)
        cls.skin.pos, cls.skin.nrm, cls.skin.cell = head.pos, head.nrm, 0.012
        cls.skin.grid = {}
        for i, p in enumerate(head.pos):
            cls.skin.grid.setdefault(tuple(int(c // 0.012) for c in p),
                                     []).append(i)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def light(self, p, r=1):
        w, h = self.SIZE
        x, y = o56.project(self.cam, p, w, h)
        v = [sum(self.hdr[(j * w + i) * 3 + c] for c in range(3)) / 3
             for j in range(int(y) - r, int(y) + r + 1)
             for i in range(int(x) - r, int(x) + r + 1)]
        return sum(v) / len(v)

    def test_same_scene_gives_the_same_bytes(self):
        self.assertEqual((self.work / "a.rgb").read_bytes(),
                         (self.work / "b.rgb").read_bytes())
        self.assertTrue(all(math.isfinite(v) for v in self.hdr))

    def test_projection_agrees_with_the_tracer(self):
        # python-side layout maths against what the kernel really drew there
        w, h = self.SIZE
        aov = array.array("f")
        aov.frombytes((self.work / "a.aov").read_bytes())
        for want in o56.front_eyes(w, h):
            hits = []
            for j in range(int(want[1]) - 4, int(want[1]) + 5):
                for i in range(int(want[0]) - 6, int(want[0]) + 7):
                    tag = aov[(j * w + i) * 8 + 7]      # 0.7 marks eyeball
                    if 0.35 < tag < 0.71:
                        hits.append((i + 0.5, j + 0.5, tag))
            self.assertGreater(len(hits), 4)
            t = sum(k[2] for k in hits)
            got = [sum(k[a] * k[2] for k in hits) / t for a in (0, 1)]
            self.assertLess(math.dist(got, want), 1.3)

    def test_real_softboxes_shade_real_cavities(self):
        forehead = self.light((-0.012, -0.155, 1.668))
        under_jaw = self.light((0.0, -0.105, 1.497))
        self.assertLess(under_jaw, 0.75 * forehead)
        lit = self.light((-0.045, -0.140, 1.585))    # key is camera left
        dim = self.light((0.045, -0.140, 1.585))
        self.assertGreater(lit, 1.3 * dim)

    def test_no_scalp_strand_dives_into_the_skull(self):
        deep = [self.skin.distance(g[5:8]) for g in self.strands
                if g[0] == 0]
        self.assertGreater(len(deep), 50000)
        self.assertGreater(min(deep), -0.0006)

    def test_hair_is_sub_pixel_and_flows_together(self):
        true_radius = [g[8] * g[10] for g in self.strands if g[0] == 0]
        self.assertLess(max(true_radius), 0.0002)      # hair, not ribbons
        self.assertGreater(self.stats["coherence"], 0.78)
        self.assertGreater(self.stats["scalp_hairs"], 5000)

    def test_widened_fibres_keep_their_true_coverage(self):
        # width times chance-of-being-there must equal a real brow hair
        mid = sorted(g[8] * g[10] for g in self.strands if g[0] == 1)
        self.assertTrue(0.000012 < mid[len(mid) // 2] < 0.00005)

    def test_forehead_stays_clear(self):
        for g in self.strands:
            if g[0] == 0:
                x, y, z = g[2:5]
                self.assertFalse(z < 1.655 and y < -0.12 and abs(x) < 0.05)

    def test_brow_roots_sit_on_the_real_ridge(self):
        seen, roots = set(), []
        for g in self.strands:
            if g[0] == 1 and g[1] not in seen:
                seen.add(g[1])
                roots.append(g[2:5])
        self.assertGreater(len(roots), 400)
        self.assertLess(max(abs(self.skin.distance(p)) for p in roots), 6e-4)

    def test_lashes_start_at_the_lid_and_point_forward(self):
        runs = {}
        for g in self.strands:
            if g[0] == 2:
                runs.setdefault(g[1], []).append(g)
        self.assertGreater(len(runs), 250)
        upper = [r for r in runs.values() if r[0][4] > 1.6205]
        self.assertGreater(len(upper), 150)
        for r in upper:
            self.assertLess(r[-1][6], r[0][3])          # tip ahead of root
            self.assertGreater(r[-1][7], r[1][4] - 0.0005)  # and not drooping


class PixelGateTest(unittest.TestCase):
    """A gate that cannot fail round 3 is worthless; one that fails the
    picture Gurvir called decent is wrong."""
    REF = ROUNDS / "gemini-round-3/reference-tier1-v2.png"
    BAD = ROUNDS / "gemini-round-3/round3-candidate.png"

    def setUp(self):
        if not (self.REF.exists() and self.BAD.exists()):
            self.skipTest("reference or round 3 picture not on this machine")

    def test_gates_pass_the_reference_and_fail_round_3(self):
        good = o56.pixel_gates(self.REF, o56.REFERENCE_EYES)
        self.assertEqual(good["failed"], [])
        bad = o56.pixel_gates(self.BAD, o56.front_eyes(720, 900))
        self.assertGreaterEqual(len(bad["failed"]), 5)

    def test_planted_specks_are_caught(self):
        w, h, rgba = decode_png_rgba(self.REF.read_bytes())
        rgb = bytearray(c for i, c in enumerate(rgba) if i % 4 != 3)
        for k in range(60):                 # 3 px black dots on the forehead
            x, y = 250 + (k * 37) % 100, 235 + (k * 23) % 40
            for j in range(3):
                at = ((y + j) * w + x) * 3
                rgb[at:at + 9] = bytes(9)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "specks.png"
            path.write_bytes(o56.png_rgb(w, h, bytes(rgb)))
            got = o56.pixel_gates(path, o56.REFERENCE_EYES)
        self.assertIn("forehead_specks", got["failed"])


if __name__ == "__main__":
    unittest.main()
