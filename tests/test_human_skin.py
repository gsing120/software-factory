"""Skin texture: pores and furrows with real sizes, and proof that they reach
the picture instead of dying in the light transport or the noise filter."""
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from software_factory import human_creative as hc
from software_factory import human_opus56 as o56
from software_factory import human_skin as hs
from software_factory.human_v9 import TIER1

HAVE_CC = any(shutil.which(c) for c in ("gcc", "cc", "clang"))
HAVE_PERSON = (HAVE_CC and (hc.ICT / "generic_neutral_mesh.obj").exists()
               and (TIER1 / "base.obj").exists()
               and (hc.HDRI / hc.ROOMS["loft"]["env"]).exists())
needs_cc = unittest.skipUnless(HAVE_CC, "no C compiler on this machine")
needs_person = unittest.skipUnless(HAVE_PERSON, "face components not present")


@needs_cc
class ReliefTest(unittest.TestCase):
    """The height field itself, measured on a 12 mm square of each region."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = Path(cls.tmp.name) / "skin.cfg"
        cfg.write_text("".join(f"{k} {v}\n" for k, v in hs.LOOK.items()))
        cls.cfg = str(cfg)
        rows = cls.selftest("pores")
        cls.region = {name: tuple(rows[i * 4:i * 4 + 4]) for i, name in
                      enumerate(("nose", "cheek", "chin", "forehead", "neck"))}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def selftest(cls, name):
        run = subprocess.run([str(o56.build_kernel()), "--selftest", name,
                              cls.cfg], capture_output=True, text=True,
                             timeout=60)
        assert run.returncode == 0, run.stderr
        return [float(v) for v in run.stdout.split()]

    def test_openings_are_pore_sized_everywhere(self):
        for name, (per_cm2, width, depth, rough) in self.region.items():
            with self.subTest(region=name):
                self.assertTrue(20 < per_cm2 < 200, per_cm2)
                self.assertTrue(0.05 < width < 0.45, width)       # mm
                self.assertTrue(10 < depth < 150, depth)          # um
                self.assertTrue(5 < rough < 45, rough)            # um

    def test_regions_differ_the_way_faces_do(self):
        width = {k: v[1] for k, v in self.region.items()}
        self.assertGreater(width["nose"], 1.1 * width["cheek"])
        self.assertGreater(width["cheek"], 1.1 * width["forehead"])
        self.assertGreater(width["forehead"], 1.1 * width["neck"])
        self.assertGreater(self.region["nose"][0], self.region["neck"][0] * 2)

    def test_skin_noise_shows_no_grid(self):
        """Noise on a square lattice prints a canvas pattern on a cheek."""
        lattice, grain, blotch = self.selftest("grid")
        self.assertGreater(lattice, 0.10)      # the old noise, for contrast
        self.assertLess(abs(grain), 0.03)
        self.assertLess(abs(blotch), 0.03)

    def test_furrows_run_the_way_skin_folds(self):
        """How far relief stays alike sideways, over how far it does
        downwards: forehead lines lie flat, a chin has no direction."""
        fore, eye, chin = self.selftest("weave")
        self.assertGreater(fore, 1.5)
        self.assertGreater(eye, 1.5)
        self.assertTrue(0.7 < chin < 1.45, chin)

    def test_detail_is_red_filtered(self):
        """Photographs: fine red contrast is 0.3-0.45 of green, blue 1-1.5."""
        v = self.selftest("relief_light")
        toward, away = v[3:6], v[6:9]
        red, blue = (math.log(toward[c] / away[c])
                     / math.log(toward[1] / away[1]) for c in (0, 2))
        self.assertTrue(0.25 < red < 0.50, red)
        self.assertTrue(1.05 < blue < 1.50, blue)

    def test_relief_light_is_a_noise_free_ratio(self):
        v = self.selftest("relief_light")
        smooth, mean, noise = v[:3]
        toward, away, hidden, pit = v[3:6], v[6:9], v[9], v[10:13]
        self.assertEqual(smooth, 1.0)              # nothing to see, no change
        self.assertAlmostEqual(mean, 1.0, delta=0.06)   # keeps the exposure
        self.assertEqual(noise, 0.0)
        self.assertTrue(all(a > 1.05 for a in toward))
        self.assertTrue(all(a < 0.95 for a in away))
        self.assertAlmostEqual(hidden, 1.0, places=4)   # a lamp it cannot see
        self.assertLess(toward[0], toward[1])           # red forgets relief
        self.assertLess(toward[1], toward[2])
        self.assertGreater(pit[0], pit[1])              # openings look warm
        self.assertTrue(all(0.4 < p < 0.8 for p in pit))


class SettingsTest(unittest.TestCase):
    def test_the_first_skin_is_still_the_default(self):
        self.assertNotIn("skin_model", hc.LOOK)
        self.assertEqual(hs.LOOK["skin_model"], 2)

    def test_every_relief_setting_is_in_the_table(self):
        """The four that docs/HUMAN-SKIN.md names. A comment written in front
        of ``peel`` once took it out, and the kernel used its own default."""
        for name in ("furrow", "pore_depth", "pore_size", "peel"):
            self.assertIn(name, hs.LOOK)

    def test_a_pore_is_wider_than_a_pixel(self):
        cam, q = hc.CAMERAS["portrait"], hc.QUALITY["skin"]
        reach = sum((a - b) ** 2 for a, b in zip(cam.pos, cam.focus)) ** 0.5
        pixel_mm = 2000 * cam.tan * reach / q["height"]
        self.assertLess(pixel_mm, 0.2)
        self.assertGreater(
            2000 * cam.tan * reach / hc.QUALITY["final"]["height"], 0.35)

    def test_rows_repeat_their_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            person = {"home": tmp, "eyes": {"l": [0.03, -0.13, 1.62, 0.015],
                                            "r": [-0.03, -0.13, 1.62, 0.015]}}
            cfg = hc.write_scene(tmp, hc.CAMERAS["portrait"], person, options={
                "blemish": [(1.0, 2.0), (3.0, 4.0)], "skin_model": 2})
            text = cfg.read_text().splitlines()
        self.assertEqual([t for t in text if t.startswith("blemish")],
                         ["blemish 1 2", "blemish 3 4"])


@needs_person
class PictureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.person = hc.build_person()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def shot(self, name, options, box):
        w, h = 1440, 1800
        crop = tuple(v * 2 / d for v, d in zip(box, (w, h, w, h)))
        got = hc.render("portrait", "skin", self.out, name=name, room="loft",
                        person=self.person, options={
                            "width": w, "height": h, "spp": 8, "spp_base": 8,
                            "crop": crop, "hairs": 0, "fuzz": 0, "vellus": 0,
                            "stubble": 0, "grain": 0, **options})
        return hs.texture(Path(got["png"]), box)

    def test_a_window_is_that_place_of_the_whole_frame(self):
        bare = {"width": 160, "height": 200, "spp": 4, "spp_base": 4,
                "hairs": 0, "fuzz": 0, "vellus": 0, "stubble": 0, "veil": 0,
                "denoise": 0, "denoise_light": 0, "hue_px": 0, "sharpen": 0,
                "backdrop_px": 0, "despeckle": 0, "skin_model": 2}
        pic = {}
        for name, extra in (("whole", {}), ("part", {
                "window": (50, 80, 40, 30)})):
            got = hc.render("portrait", "skin", self.out, name=name,
                            person=self.person, room="loft",
                            options={**bare, **extra})
            pic[name] = hs.decode(Path(got["png"]))
        w, h, whole = pic["whole"]
        self.assertEqual((w, h), (160, 200))
        self.assertEqual(pic["part"][:2], (40, 30))
        same = [whole[((80 + y) * w + 50) * 4:((80 + y) * w + 90) * 4]
                == pic["part"][2][y * 160:(y + 1) * 160] for y in range(30)]
        self.assertTrue(all(same), f"{same.count(False)} rows differ")

    def test_shine_needs_no_sampling(self):
        """The closed form against brute force, for a softbox and a room."""
        cfg = self.out / "shine.cfg"
        room = hc.ROOMS["loft"]
        look = {**hs.LOOK, **room, "env": hc.HDRI / room["env"]}
        b = hc.OCTA
        cfg.write_text("".join(f"{k} {v}\n" for k, v in look.items())
                       + "light " + " ".join(map(str, (
                           *b.centre, *b.target, *b.size, *b.colour,
                           b.irradiance))) + "\n")
        run = subprocess.run([str(o56.build_kernel()), "--selftest", "sheen",
                              str(cfg)], capture_output=True, text=True,
                             timeout=100)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = [tuple(map(float, t.split())) for t in
                run.stdout.splitlines()]
        self.assertEqual(len(rows), 12)
        for want, got, wobble in rows:
            self.assertAlmostEqual(got / want, 1.0, delta=0.12)
            self.assertLess(wobble, 0.03)         # spread between two pixels

    def test_nostrils_are_dark(self):
        got = {}
        for name, box in {"hole": (300, 465, 306, 471),
                          "tip": (316, 436, 326, 446)}.items():
            shot = hc.render("portrait", "skin", self.out, name=name,
                             room="loft", person=self.person,
                             options=hs.look(self.person, **{
                                 "spp": 12, "spp_base": 12, "hairs": 0,
                                 "vellus": 0, "stubble": 0, "window": tuple(
                                     2 * v for v in (*box[:2], box[2] - box[0],
                                                     box[3] - box[1]))}))
            w, h, d = hs.decode(Path(shot["png"]))
            got[name] = [sum(hs._linear(v) for v in d[c::4]) / (w * h)
                         for c in range(3)]
        # photographs: 0.005 to 0.03 of the tip
        self.assertLess(got["hole"][0], 0.06 * got["tip"][0])

    def test_pores_survive_the_noise_filter(self):
        box = (312, 432, 352, 472)                      # tip of the nose
        old = self.shot("old", {}, box)
        new = self.shot("new", hs.look(self.person, vellus=0), box)
        self.assertGreater(new["fine"], 1.5 * old["fine"])
        self.assertAlmostEqual(new["mean"] / old["mean"], 1.0, delta=0.12)

    def test_regions_look_as_different_as_on_photographs(self):
        """A crisp forehead beside a quiet cheek, red-filtered detail, and a
        skin colour. Photographed ranges are in docs/HUMAN-SKIN.md."""
        got = {}
        for name, (x, y, w, h) in {"forehead": (560, 400, 180, 130),
                                   "cheek": (410, 810, 130, 140),
                                   "nose": (615, 840, 75, 80)}.items():
            shot = hc.render("portrait", "skin", self.out, name=name,
                             room="loft", person=self.person,
                             options=hs.look(self.person, **{
                                 "spp": 10, "spp_base": 10, "hairs": 0,
                                 "stubble": 0, "window": (x, y, w, h)}))
            got[name] = hs.texture(Path(shot["png"]), (0, 0, w, h), scale=1.0)
        self.assertGreater(got["forehead"]["fine"], 1.4 * got["cheek"]["fine"])
        for name, v in got.items():
            with self.subTest(region=name):
                self.assertTrue(0.25 < v["red"] < 0.60, v["red"])
                self.assertTrue(1.0 < v["blue"] < 1.5, v["blue"])
                self.assertTrue(1.45 < v["r_g"] < 2.0, v["r_g"])
                self.assertTrue(1.15 < v["g_b"] < 1.40, v["g_b"])
        self.assertGreater(got["nose"]["r_g"], got["cheek"]["r_g"])

    def test_spots_sit_on_the_skin_and_nowhere_else(self):
        got = hs.pin(self.person)
        self.assertEqual(len(got), len(hs.BLEMISHES))
        for row, spot in zip(got, hs.BLEMISHES):
            self.assertEqual((row[0], row[2]), spot[:2])
            self.assertTrue(-0.18 < row[1] < -0.07)
        with self.assertRaises(ValueError):
            hs.pin(self.person, [(0.30, 1.60, 1, 1, 0, 0)])


class TextureTest(unittest.TestCase):
    """The ruler itself, on pictures whose right answer is known."""

    def ruler(self, value):
        """``value(x, y)`` gives linear light per channel, 0..1."""
        def enc(c):
            c = 12.92 * c if c <= .0031308 else 1.055 * c ** (1 / 2.4) - .055
            return max(0, min(255, round(255 * c)))
        w = h = 1440 // 12
        px = bytes(enc(c) for y in range(h) for x in range(w)
                   for c in value(x, y))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.png"
            path.write_bytes(o56.png_rgb(w, h, px))
            return hs.texture(path, (0, 0, w, h), scale=1.0)

    def test_red_filtered_detail_reads_as_red_filtered(self):
        def wave(x, y):
            s = 0.10 * math.sin(2 * math.pi * x / 6)
            return tuple(0.4 * math.exp(k * s) for k in (0.4, 1.0, 1.3))
        got = self.ruler(wave)
        self.assertAlmostEqual(got["red"], 0.4, delta=0.04)
        self.assertAlmostEqual(got["blue"], 1.3, delta=0.06)
        self.assertGreater(got["fine"], 4.0)             # 7 % rms, band-passed
        self.assertAlmostEqual(got["skew"], 0.0, delta=0.15)

    def test_dark_dots_and_tone(self):
        def dots(x, y):
            k = 0.6 if x % 10 == 5 and y % 10 == 5 else 1.0
            return 0.48 * k, 0.30 * k, 0.24 * k
        got = self.ruler(dots)
        self.assertLess(got["skew"], -2.0)
        self.assertAlmostEqual(got["r_g"], 1.60, delta=0.03)
        self.assertAlmostEqual(got["g_b"], 1.25, delta=0.03)


class SheetTest(unittest.TestCase):
    def test_sheet_shows_the_same_place_and_names_its_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            small = bytes(v for y in range(900) for x in range(720)
                          for v in (x % 256, y % 256, 90))
            large = bytes(v for y in range(1800) for x in range(1440)
                          for v in (x // 2 % 256, y // 2 % 256, 90))
            a, b = tmp / "a.png", tmp / "b.png"
            a.write_bytes(o56.png_rgb(720, 900, small))
            b.write_bytes(o56.png_rgb(1440, 1800, large))
            got = hs.crop_sheet({"before": a, "after": b}, tmp / "s.png",
                                crops={"cheek": (200, 405, 220, 425)}, side=80)
            self.assertEqual(got["columns"], ["before", "after"])
            self.assertEqual(json.loads(
                (tmp / "s.json").read_text())["sha256"], got["sha256"])
            w, h, d = hs.decode(tmp / "s.png")
            y = h - 40
            for c in range(3):                 # same place, same colour
                self.assertAlmostEqual(d[(y * w + 40) * 4 + c],
                                       d[(y * w + w - 40) * 4 + c], delta=3)


if __name__ == "__main__":
    unittest.main()
