"""Creative human build: outside face components, photographed rooms, nested
groom. Each test checks the mechanism against numbers known beforehand."""
import array
import json
import math
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory import human_creative as hc
from software_factory import human_opus56 as o56
from software_factory.human_v9 import TIER1, sha256_file

HAVE_CC = any(shutil.which(c) for c in ("gcc", "cc", "clang"))
HAVE_ICT = ((hc.ICT / "generic_neutral_mesh.obj").exists()
            and (TIER1 / "base.obj").exists())
HAVE_ROOM = (hc.HDRI / hc.ROOMS["loft"]["env"]).exists()
needs_cc = unittest.skipUnless(HAVE_CC, "no C compiler on this machine")
needs_person = unittest.skipUnless(
    HAVE_CC and HAVE_ICT, f"face components not present at {hc.ICT}")


def read_mesh(path):
    raw = Path(path).read_bytes()
    nv, nt = struct.unpack_from("<2i", raw)
    flat = array.array("f", raw[8:8 + nv * 48])
    pos = [tuple(flat[i * 3:i * 3 + 3]) for i in range(nv)]
    nrm = [tuple(flat[(nv + i) * 3:(nv + i) * 3 + 3]) for i in range(nv)]
    attr = [tuple(flat[nv * 8 + i * 4:nv * 8 + i * 4 + 4]) for i in range(nv)]
    return pos, nrm, attr, nt


class SolverTest(unittest.TestCase):
    def test_known_system(self):
        got = hc.solve([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]],
                       [[7.0], [3.0], [6.0]])           # x = 1, y = 2, z = 3
        for a, b in zip((r[0] for r in got), (1.0, 2.0, 3.0)):
            self.assertAlmostEqual(a, b, places=9)

    def test_singular_is_refused(self):
        with self.assertRaises(ValueError):
            hc.solve([[1.0, 2.0], [2.0, 4.0]], [[1.0], [2.0]])

    def test_sphere_from_a_cap_only(self):
        rng = random.Random(4)
        pts = []
        for _ in range(300):                    # the back 60 degrees only
            t, p = rng.uniform(0, 1.0), rng.uniform(0, 2 * math.pi)
            pts.append((1 + 5 * math.sin(t) * math.cos(p),
                        -2 + 5 * math.sin(t) * math.sin(p),
                        3 - 5 * math.cos(t)))
        c, r = hc.fit_sphere(pts)
        self.assertLess(math.dist(c, (1, -2, 3)), 1e-6)
        self.assertAlmostEqual(r, 5, places=6)


class WarpTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(9)
        self.src = [tuple(rng.uniform(-0.1, 0.1) for _ in range(3))
                    for _ in range(40)]

    def test_affine_map_is_reproduced_between_landmarks(self):
        f = lambda p: (1.2 * p[0] + 0.1 * p[2] + 0.01, 0.9 * p[1] - 0.02,
                       p[2] + 0.2 * p[0])
        warp = hc.Warp(self.src, [f(p) for p in self.src])
        for p in ((0.01, 0.02, -0.03), (-0.05, 0.04, 0.06)):
            self.assertLess(math.dist(warp(p), f(p)), 1e-6)

    def test_landmarks_are_met_when_the_map_bends(self):
        f = lambda p: (p[0] + 0.004 * math.sin(30 * p[1]), p[1],
                       p[2] + 0.003 * math.cos(20 * p[0]))
        warp = hc.Warp(self.src, [f(p) for p in self.src])
        self.assertLess(max(math.dist(warp(p), f(p)) for p in self.src),
                        1.5e-3)


class ZoneTest(unittest.TestCase):
    def test_curve_distance_sign_and_size(self):
        ring = [(math.cos(a * math.pi / 8), math.sin(a * math.pi / 8))
                for a in range(16)]
        curve = hc.closed_curve(ring)
        self.assertAlmostEqual(hc.inside_by(curve, 0, 0), 1, delta=0.02)
        self.assertAlmostEqual(hc.inside_by(curve, 1.5, 0), -0.5, delta=0.02)

    def test_hair_stays_off_the_face_and_covers_the_crown(self):
        self.assertEqual(hc.scalp_weight((0.0, -0.150, 1.640)), 0)   # brow
        self.assertEqual(hc.scalp_weight((0.060, -0.09, 1.600)), 0)  # cheek
        self.assertEqual(hc.scalp_weight((0.0, 0.0, 1.725)), 1)      # crown

    def test_hairline_is_soft_and_uneven(self):
        starts, widths = [], []
        for i in range(-20, 21):
            x = i * 0.0018
            col = [hc.scalp_weight((x, -0.130, 1.670 + k * 0.0005))
                   for k in range(80)]
            lo = next(k for k, w in enumerate(col) if w > 0.05)
            hi = next(k for k, w in enumerate(col) if w > 0.95)
            starts.append(1.670 + lo * 0.0005)
            widths.append((hi - lo) * 0.5)
        self.assertGreater(max(starts) - min(starts), 0.004)
        self.assertGreater(min(widths), 2.0)                  # millimetres

    def test_neck_is_tapered_and_the_chin_is_not(self):
        x, y, z = hc.slim_neck((0.060, 0.0, 1.460))
        self.assertAlmostEqual(x, 0.060 * (1 - 0.098), places=9)  # round4
        self.assertEqual((y, z), (0.0, 1.460))
        for p in ((0.030, -0.130, 1.505), (0.065, -0.06, 1.560)):
            self.assertEqual(hc.slim_neck(p), p)


@needs_cc
class KernelTest(unittest.TestCase):
    def selftest(self, *args):
        run = subprocess.run([str(o56.build_kernel()), "--selftest", *args],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [float(v) for v in run.stdout.split()]

    @staticmethod
    def write_room(path, w=64, h=32):
        """A dim room with one small, very bright window, run-length coded."""
        out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n"
                        % (h, w))
        for y in range(h):
            row = [(60, 70, 80, 126)] * w
            if 8 <= y < 12:
                row[20:24] = [(200, 180, 150, 134)] * 4
            out += bytes((2, 2, w >> 8, w & 255))
            for c in range(4):
                out += bytes((w,)) + bytes(p[c] for p in row)
        Path(path).write_bytes(bytes(out))

    def test_room_light_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            room, cfg = Path(tmp) / "room.hdr", Path(tmp) / "env.cfg"
            self.write_room(room)
            for rot, cap in ((0, 0), (97, 0), (97, 4)):     # cap: curtains
                cfg.write_text(f"env {room}\nenv_rot {rot}\nenv_cap {cap}\n"
                               "env_irradiance 2.0\n")
                one, received, worst = self.selftest("env", str(cfg))
                self.assertAlmostEqual(one, 1, delta=0.03)    # density
                self.assertAlmostEqual(received, 2, delta=0.06)
                self.assertLess(worst, 2e-3)                  # directions

    def test_damaged_room_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            room, cfg = Path(tmp) / "room.hdr", Path(tmp) / "env.cfg"
            self.write_room(room)
            room.write_bytes(room.read_bytes()[:700])
            cfg.write_text(f"env {room}\n")
            run = subprocess.run([str(o56.build_kernel()), "--selftest",
                                  "env", str(cfg)], capture_output=True,
                                 text=True, timeout=60)
            self.assertEqual(run.returncode, 2)

    def test_despeckle_keeps_strands_and_catchlights(self):
        held, lone, eye, strand = self.selftest("glints")
        # the lone pixel, plus the last two pixels at either end of the
        # strand, which run out of lit neighbours at the picture's edge
        self.assertEqual(held, 1 + 4)
        self.assertAlmostEqual(lone, 1.25 * 0.2 + 0.002, places=3)
        self.assertAlmostEqual(eye, 5, places=3)
        self.assertAlmostEqual(strand, 0.9, places=3)

    def test_picture_filters_against_known_answers(self):
        (noise0, noise1, bright, dark, hue0, hue1, brightness, full, edge,
         bleed) = self.selftest("layers")
        self.assertLess(noise1, 0.45 * noise0)       # smooth along a strand
        self.assertAlmostEqual(bright, 0.6, delta=0.06)     # sharp across it
        self.assertAlmostEqual(dark, 0.2, delta=0.03)
        self.assertLess(hue1, 0.35 * hue0)           # colour noise goes
        self.assertLess(brightness, 2e-3)            # brightness does not
        self.assertAlmostEqual(full, 1, places=3)
        self.assertAlmostEqual(edge, 0.5, places=3)  # half-covered pixel
        self.assertEqual(bleed, 0)                   # never onto the subject


@needs_person
class PersonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.person = hc.build_person()
        cls.home = Path(cls.person["home"])
        cls.pos, cls.nrm, cls.attr, _ = read_mesh(cls.home / "body_skin.mesh")
        canon = array.array("f", (cls.home / "canon.bin").read_bytes())
        cls.canon = [tuple(canon[i:i + 3]) for i in range(0, len(canon), 3)]

    def test_landmarks_and_twin(self):
        self.assertEqual(len(self.canon), len(self.pos))
        self.assertLess(self.person["landmark_error_mm"], 1.5)

    def test_adult_eye_spacing_and_level_gaze(self):
        left, right = self.person["eyes"]["l"], self.person["eyes"]["r"]
        self.assertTrue(54 < (left[0] - right[0]) * 1000 < 74)   # adult range
        self.assertLess(abs(left[2] - right[2]) * 1000, 1.0)

    def test_nobody_is_perfectly_symmetric(self):
        """Mirror the face: a drawn face must differ, but only by a bit."""
        grid = {}
        for p in self.pos[::3]:
            grid.setdefault((round(p[0] * 250), round(p[2] * 250)),
                            []).append(p)
        gaps = []
        for p in self.pos[::97]:
            if p[1] < -0.10 and 1.52 < p[2] < 1.66 and p[0] > 0.012:
                near = [q for i in (-1, 0, 1) for j in (-1, 0, 1)
                        for q in grid.get((round(-p[0] * 250) + i,
                                           round(p[2] * 250) + j), ())]
                if near:
                    gaps.append(min(math.dist((-p[0], p[1], p[2]), q)
                                    for q in near))
        self.assertGreater(len(gaps), 100)
        mean = sum(gaps) / len(gaps) * 1000
        self.assertTrue(0.3 < mean < 6, mean)

    def test_lips_are_painted_where_the_lips_are(self):
        lips = [c for c, a in zip(self.canon, self.attr) if a[0] > 0.9]
        self.assertGreater(len(lips), 500)
        self.assertLess(max(abs(c[0]) for c in lips), 0.030)
        self.assertGreater(min(c[2] for c in lips), 1.535)
        self.assertLess(max(c[2] for c in lips), 1.566)

    def test_no_shirt_shows_through_visible_skin(self):
        """Skin left in the mesh must not lie outside the cloth next to it."""
        shirt, _, _, _ = read_mesh(self.home / "garment_top.mesh")
        cell, grid = 0.008, {}
        for i, p in enumerate(self.pos):
            if p[2] < 1.56:
                grid.setdefault(tuple(int(v // cell) for v in p),
                                []).append(i)
        bad = checked = 0
        for s in shirt[::3]:
            k = tuple(int(v // cell) for v in s)
            near = [i for a in (-1, 0, 1) for b in (-1, 0, 1)
                    for c in (-1, 0, 1)
                    for i in grid.get((k[0] + a, k[1] + b, k[2] + c), ())]
            if near:
                i = min(near, key=lambda j: math.dist(s, self.pos[j]))
                d = sum((s[a] - self.pos[i][a]) * self.nrm[i][a]
                        for a in range(3))
                checked += 1
                bad += d < -0.0005
        self.assertGreater(checked, 50)
        self.assertEqual(bad, 0)

    def test_skin_paint_has_no_socket_red_and_no_holes(self):
        w, h = hc.ATLAS
        raw = (self.home / "albedo.raw").read_bytes()
        row = w * 3 + 1                # PNG scanlines: a filter byte leads
        self.assertEqual(len(raw), row * h)
        self.assertEqual(set(raw[::row]), {0})
        flat = array.array("f", (self.home / "body_skin.mesh").read_bytes()[8:
                           8 + len(self.pos) * 48])
        n = len(self.pos)
        red = seen = blank = 0
        for i in range(0, n, 11):
            c, a = self.canon[i], self.attr[i]
            if c[1] < -0.09 and 1.60 < c[2] < 1.65 and a[0] == 0:
                u, v = flat[n * 6 + i * 2], flat[n * 6 + i * 2 + 1]
                x = min(w - 1, int(u * w))
                y = min(h - 1, int((1 - v) * h))
                at = y * row + 1 + x * 3
                r, g, b = raw[at:at + 3]
                blank += r + g + b == 0
                seen += 1
                red += r > 2.6 * max(g, 1)
        self.assertGreater(seen, 300)
        self.assertEqual(blank, 0)
        self.assertLess(red / seen, 0.01)


@needs_person
class PersonKeyTest(unittest.TestCase):
    """A stored person is used again only while the code behind it is the same."""

    def key(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "human_creative.py"
            copy.write_text(code)
            with mock.patch.object(hc, "__file__", str(copy)):
                return hc.person_key(1, hc.IDENTITY, hc.EXPRESSION)

    def test_editing_any_step_of_the_build_makes_a_new_person(self):
        code = Path(hc.__file__).read_text()
        for step in ("blend", "slim_neck", "build_person",
                     "sculpt_ear_interior", "bake_skin"):
            with self.subTest(step):
                edited = code.replace(f"\ndef {step}(", f"\n#\ndef {step}(")
                self.assertNotEqual(edited, code)
                self.assertNotEqual(self.key(edited), self.key(code))

    def test_editing_the_light_keeps_the_person(self):
        code = Path(hc.__file__).read_text()
        at = code.rindex("# ---- 4. light")
        self.assertEqual(self.key(code[:at] + code[at:].replace(
            "\ndef ", "\n#\ndef ")), self.key(code))


@needs_person
class GroomTest(unittest.TestCase):
    """Grow a small crop on the real person and measure the strands."""

    @classmethod
    def setUpClass(cls):
        cls.hairs = 5000
        person = hc.build_person()
        home = Path(person["home"])
        cls.pos, cls.nrm, _, _ = read_mesh(home / "body_skin.mesh")
        canon = array.array("f", (home / "canon.bin").read_bytes())
        cls.canon = [tuple(canon[i:i + 3]) for i in range(0, len(canon), 3)]
        cls.grid = {}
        for i, p in enumerate(cls.pos):
            if p[2] > 1.50:                      # the nape hairline is at 1.54
                cls.grid.setdefault(tuple(int(c // 0.006) for c in p),
                                    []).append(i)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            cfg = hc.write_scene(work, hc.CAMERAS["front"], person, options={
                "width": 40, "height": 50, "spp": 1, "spp_base": 1,
                "hairs": cls.hairs, "guides": 400, "edge_hairs": 900,
                "brows": 0, "lashes": 0, "lashes_low": 0, "stubble": 0, "wisps": 0,  # round5 wisps would join the edge pool
                "vellus": 0, "fuzz": 0, "dump_strands": work / "s.bin"})
            cls.stats = o56.trace(cfg, work / "a")
            strands = {}
            for seg in o56.read_strands(work / "s.bin"):
                strands.setdefault(int(seg[1]), []).append(seg)
        ids = sorted(strands)
        cls.crop = [strands[i] for i in ids if i < cls.hairs]
        cls.edge = [strands[i] for i in ids if i >= cls.hairs]

    def nearest(self, p):
        k = tuple(int(c // 0.006) for c in p)
        near = [i for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                for i in self.grid.get((k[0] + a, k[1] + b, k[2] + c), ())]
        return min(near, key=lambda i: math.dist(p, self.pos[i]),
                   default=None)

    @staticmethod
    def length(strand):
        return sum(math.dist(s[2:5], s[5:8]) for s in strand)

    def test_every_hair_grows_out_of_the_skin(self):
        for strand in self.crop[::25] + self.edge[::5]:
            i = self.nearest(strand[0][2:5])
            self.assertIsNotNone(i)
            self.assertLess(math.dist(strand[0][2:5], self.pos[i]), 0.0025)

    def test_no_hair_runs_through_the_skull(self):
        deep = seen = 0
        for strand in self.crop[::12] + self.edge[::3]:
            for seg in strand:
                i = self.nearest(seg[5:8])
                if i is not None:
                    seen += 1
                    deep += sum((seg[5 + a] - self.pos[i][a])
                                * self.nrm[i][a] for a in range(3)) < -0.001
        self.assertGreater(seen, 1000)
        self.assertLess(deep / seen, 0.005)

    def test_hairline_fades_into_short_fine_hairs_on_bare_skin(self):
        self.assertGreater(len(self.edge), 500)
        roots = [self.canon[self.nearest(s[0][2:5])] for s in self.edge]
        bare = sum(hc.scalp_weight(c) < 0.02 for c in roots) / len(roots)
        self.assertGreater(bare, 0.25)               # they step past the edge
        self.assertLess(max(map(self.length, self.edge)), 0.0125)
        top = sorted(map(self.length, self.crop))[-len(self.crop) // 4]
        self.assertLess(sorted(map(self.length, self.edge))
                        [len(self.edge) // 2], 0.35 * top)
        thick = [sum(s[0][8] * s[0][10] for s in g) / len(g)
                 for g in (self.edge, self.crop)]
        self.assertLess(thick[0], 0.85 * thick[1])
        on_ear = [c for c in roots
                  if c[1] > -0.064 and c[2] < 1.643 and abs(c[0]) > 0.068]
        self.assertEqual(on_ear, [])


class SheetTest(unittest.TestCase):
    def test_labels_never_reach_the_blind_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            panels = {}
            for i, name in enumerate(("alpha", "beta", "gamma")):
                p = Path(tmp) / f"{name}.png"
                p.write_bytes(o56.png_rgb(8, 10, bytes((40 * i + 20,) * 240)))
                panels[name] = p
            out = Path(tmp) / "sheet.png"
            key = hc.blind_sheet(panels, out, seed=3)
            self.assertEqual(sorted(key["left_to_right"]), sorted(panels))
            for name in panels:
                self.assertNotIn(name.encode(), out.read_bytes())
            saved = json.loads(out.with_suffix(".key.json").read_text())
            self.assertEqual(saved["sha256"], sha256_file(out))
            orders = {tuple(hc.blind_sheet(panels, out, seed=s)
                            ["left_to_right"]) for s in range(12)}
            self.assertGreater(len(orders), 1)


@unittest.skipUnless(HAVE_ICT and HAVE_ROOM, "outside assets not present")
class ProvenanceTest(unittest.TestCase):
    def test_every_asset_has_an_open_licence_and_a_hash(self):
        rows = hc.provenance()["assets"]
        self.assertGreater(len(rows), 50)
        for r in rows:
            self.assertTrue(r["licence"].startswith(("MIT", "CC0",
                                                     "Apache")), r)
            self.assertRegex(r["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(r["source"].startswith("https://"))

    def test_licence_file_travels_with_the_scans(self):
        text = (hc.ICT / "LICENSE").read_text()
        self.assertIn("MIT License", text)
        self.assertIn("Permission is hereby granted, free of charge", text)


if __name__ == "__main__":
    unittest.main()
