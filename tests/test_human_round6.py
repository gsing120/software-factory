"""Round 6: every lever that changed, proved where it acts. The scalp keys
were once swallowed by a comment, so the tests read the scene file the
tracer is given, not only the table it is written from. Nothing here says the
portrait is good: the pixel gates are measured on the finished render."""
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from software_factory import human_creative as hc
from software_factory import human_opus56 as o56
from software_factory import human_skin as hs

NATIVE = Path(__file__).resolve().parent.parent / "native" / "rattle_pt"
HAVE_PERSON = ((hc.ICT / "generic_neutral_mesh.obj").exists()
               and (hc.HDRI / hc.ROOMS["loft"]["env"]).exists()
               and any(shutil.which(c) for c in ("gcc", "cc", "clang")))
needs_person = unittest.skipUnless(HAVE_PERSON, "face components not present")


def triple(value):
    """A setting as numbers, whether it is written '1 2 3', (1, 2, 3) or 1."""
    if isinstance(value, str):
        return tuple(map(float, value.split()))
    return tuple(map(float, value if isinstance(value, tuple) else (value,)))


def luma(value):
    return sum(a * b for a, b in zip((0.2126, 0.7152, 0.0722), triple(value)))


@needs_person
class SceneFileTest(unittest.TestCase):
    """A scene written exactly as ``human_skin.render`` writes it."""

    @classmethod
    def setUpClass(cls):
        person = hc.build_person()
        room = {**hc.GRADE, **hc.ROOMS["loft"]}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = hc.write_scene(
                Path(tmp), hc.CAMERAS["portrait"], person,
                lights=(hs.PORTRAIT_KEY,),
                options={**room, **hs.portrait(person)})
            rows = [ln.split(None, 1) for ln in cfg.read_text().splitlines()]
        cls.scene = dict(rows)

    def test_scalp_keys_reach_the_tracer(self):
        self.assertEqual(hc.LOOK["scalp_rgb"], (0.20, 0.14, 0.11))
        self.assertEqual(hc.LOOK["scalp_soft"], 0.80)
        self.assertEqual(triple(self.scene["scalp_rgb"]), (0.20, 0.14, 0.11))
        self.assertEqual(float(self.scene["scalp_soft"]), 0.80)

    def test_every_look_key_reaches_the_tracer(self):
        """The general form of the scalp bug: nothing set may go missing."""
        want = {**hc.LOOK, **hc.GRADE, **hs.LOOK, **hs.PORTRAIT}
        for key, value in want.items():
            with self.subTest(key=key):
                self.assertIn(key, self.scene)
                for a, b in zip(triple(self.scene[key]), triple(value),
                                strict=True):
                    self.assertAlmostEqual(a, b, places=5)

    def test_the_tracer_asks_for_every_portrait_key(self):
        """A key no C file reads would change nothing, silently."""
        code = "".join(p.read_text() for p in NATIVE.glob("*.[ch]"))
        asked = set(re.findall(r'\bc[fvs]\("([a-z0-9_]+)"', code))
        # families read by a built name: snprintf(k, ..., "pull%d", i)
        for stem, count in re.findall(
                r'for \(int i = 0; i < (\d+); i\+\+\) \{[^}]*?'
                r'snprintf\(k, sizeof k, "([a-z0-9_]+)%d", i\);'
                r'[^}]*?\bc[fv]\(k,', code):
            asked.update(f"{count}{i}" for i in range(int(stem)))
        for key in (*hs.PORTRAIT, "scalp_rgb", "scalp_soft"):
            self.assertIn(key, asked)


class PortraitTableTest(unittest.TestCase):
    def test_the_talking_clip_does_not_inherit_it(self):
        """human_video reads LOOK and look(); a still must not restyle it."""
        self.assertEqual(hc.LOOK["hair_melanin"], 1.45)
        self.assertEqual(hc.LOOK["stubble"], 8000)
        self.assertNotIn("iris_out", {**hc.LOOK, **hs.LOOK})

    def test_an_experiment_still_wins_over_the_table(self):
        person = {"home": ""}
        pin, hs.pin = hs.pin, lambda p: []
        try:
            got = hs.portrait(person, stubble=7)
        finally:
            hs.pin = pin
        self.assertEqual(got["stubble"], 7)
        self.assertEqual(got["hair_melanin"], hs.PORTRAIT["hair_melanin"])

    def test_hair_is_darker_and_the_fringe_stays_swept(self):
        look = hs.PORTRAIT
        self.assertGreater(look["hair_melanin"], 1.5 * hc.LOOK["hair_melanin"])
        self.assertGreater(look["hair_cap"], hc.LOOK["hair_cap"])
        self.assertGreater(look["lock_sheen"], hc.LOOK["lock_sheen"])
        # 0.25 and below hung a clump in the middle of the forehead again
        self.assertGreaterEqual(look["fringe_sweep"], 0.30)

    def test_darker_hair_does_not_darken_the_brows(self):
        """The tracer multiplies brow by hair pigment. The first full render
        doubled the brows that way and failed forehead_specks."""
        was = hc.LOOK["hair_melanin"] * hc.LOOK["brow_melanin"]
        now = hs.PORTRAIT["hair_melanin"] * hs.PORTRAIT["brow_melanin"]
        self.assertAlmostEqual(now / was, 1.0, delta=0.05)

    def test_stubble_no_longer_draws_the_jaw(self):
        """Seen edge-on, 8000 short hairs were a pencil line on the neck."""
        self.assertTrue(500 <= hs.PORTRAIT["stubble"] <= 3000)

    def test_shine_is_lower_and_furrows_are_not_scales(self):
        look = hs.PORTRAIT
        self.assertLess(look["skin_spec"], hs.LOOK["skin_spec"])
        self.assertGreater(look["skin_rough"], hs.LOOK["skin_rough"])
        self.assertTrue(1.0 < look["furrow"] < 1.25, look["furrow"])

    def test_strands_are_thicker_than_noise_but_still_hair(self):
        radius = hs.PORTRAIT["hair_radius_um"]
        self.assertGreater(radius, hc.LOOK["hair_radius_um"])
        self.assertLessEqual(2 * radius, 100)       # human hair: 50-100 um
        for key in ("edge_hairs", "wisps"):         # dark fuzz was pepper
            self.assertTrue(0 < hs.PORTRAIT[key] < hc.LOOK[key], key)

    def test_the_still_has_its_own_window(self):
        """Lower and more to the side than the clip's, same colour and light.

        Round 7 made the emitter smaller and brighter for a crisper
        catchlight, so "same strength" is now area times radiance, against
        the 0.38 x 0.44 round 6 emitter."""
        key, old = hs.PORTRAIT_KEY, hc.OCTA
        self.assertEqual((old.centre, old.size),
                         ((-0.65, -1.16, 2.13), (0.36, 0.42)))
        self.assertLess(key.centre[2], old.centre[2])
        self.assertGreater(abs(key.centre[0]), abs(old.centre[0]))
        self.assertAlmostEqual(
            key.size[0] * key.size[1] * key.irradiance
            / (0.38 * 0.44 * old.irradiance), 1.0, delta=0.10)
        self.assertEqual(key.colour, old.colour)

    def test_iris_is_lighter_than_before_and_darker_than_the_white(self):
        look = hs.PORTRAIT
        self.assertGreater(luma(look["iris_out"]), 1.4 * 0.165)
        self.assertLess(luma(look["iris_in"]), 0.6 * luma(look["sclera_tint"]))
        red, green, blue = triple(look["sclera_tint"])
        self.assertTrue(red > green > blue)          # warm, not paper white
        self.assertTrue(1.2 <= look["pupil_mm"] <= 2.0)       # radius, indoors


@needs_person
class PortraitPictureTest(unittest.TestCase):
    """Small windows of the real portrait at few samples."""

    @classmethod
    def setUpClass(cls):
        cls.person = hc.build_person()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def shot(self, name, box, **changes):
        got = hs.render("portrait", self.out, name=name, options={
            "spp": 8, "spp_base": 8, "hairs": 0, "wisps": 0, "edge_hairs": 0,
            "window": box, **changes})
        return Path(got["png"])

    def test_eye_contrast_has_margin_and_a_living_catchlight(self):
        """The same cells and quartile as ``pixel_gates``, on the worse eye."""
        w, h = 1440, 1800
        eyes = hc.person_eyes(self.person, w, h, hc.CAMERAS["portrait"])
        d = eyes[1][0] - eyes[0][0]
        x, y = eyes[1]
        box = (int(x - 0.12 * d), int(y - 0.11 * d), int(0.24 * d),
               int(0.22 * d))
        bw, bh, px = hs.decode(self.shot("eye", box))
        cell = d / o56.CELL
        lum = []
        for j in range(int(bh / cell)):
            for i in range(int(bw / cell)):
                got = [luma(tuple(hs._linear(v) for v in px[k:k + 3]))
                       for yy in range(int(j * cell), int((j + 1) * cell))
                       for xx in range(int(i * cell), int((i + 1) * cell))
                       for k in ((yy * bw + xx) * 4,)]
                lum.append(sum(got) / len(got))
        lum.sort()
        self.assertLess(lum[-1] / lum[len(lum) // 4], 20.0)
        self.assertGreater(lum[-1], 5 * lum[len(lum) // 2])

    def test_portrait_skin_keeps_the_photographed_ratios(self):
        got = {}
        # the windows and samples of tests/test_human_skin.py
        for name, (x, y, w, h) in {"forehead": (560, 400, 180, 130),
                                   "cheek": (410, 810, 130, 140)}.items():
            png = self.shot(name, (x, y, w, h), stubble=0, spp=10,
                            spp_base=10)
            got[name] = hs.texture(png, (0, 0, w, h), scale=1.0)
        self.assertGreater(got["forehead"]["fine"], 1.4 * got["cheek"]["fine"])
        for name, v in got.items():
            with self.subTest(region=name):
                self.assertTrue(1.45 < v["r_g"] < 2.0, v["r_g"])
                self.assertTrue(1.15 < v["g_b"] < 1.40, v["g_b"])


if __name__ == "__main__":
    unittest.main()
