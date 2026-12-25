"""human_score must be right on pictures whose answer is known, and must notice
when a picture is wrong."""
import contextlib
import io
import math
import random
import tempfile
import unittest
from pathlib import Path

from software_factory import human_score as hs
from software_factory.human_v9 import TIER1
from software_factory.materials import encode_png_rgba

REFERENCE = TIER1 / "tier1_portrait_v2.png"
GAZE = {"gaze": (0.055, -1.65, 1.624), "kappa_deg": 7.2}
needs_reference = unittest.skipUnless(
    REFERENCE.exists(), "tier-1 reference render not on this machine")


def write(path, w, h, fn):
    out = bytearray()
    for y in range(h):
        for x in range(w):
            out += bytes(max(0, min(255, round(255 * c))) for c in fn(x, y))
            out.append(255)
    Path(path).write_bytes(encode_png_rgba(w, h, bytes(out)))
    return path


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_iris_is_found_under_a_drooping_lid(self):
        cx, cy, r = 61.3, 48.6, 11.0

        def eye(x, y):
            if y + .5 < cy - 0.35 * r:              # lid covers the top third
                return (0.75, 0.6, 0.5)
            d = math.hypot(x + .5 - cx, y + .5 - cy)
            return (0.2, 0.15, 0.1) if d < r else (0.8, 0.8, 0.78)
        pic = hs.Picture.load(write(self.dir / "eye.png", 120, 100, eye))
        x, y, contrast = hs.find_iris(pic, 57.0, 52.0, r, 8.0)
        self.assertLess(math.hypot(x - cx, y - cy), 0.8)
        self.assertGreater(contrast, 0.3)

    def test_iris_centre_leans_to_no_side(self):
        """The middle of a pixel is half a step in. With that left out of the
        rim, every iris came out a fifth of a pixel right of its place and
        below it."""
        r, off = 9.0, []
        for k in range(8):
            cx, cy = 24 + k / 8, 24 + (3 * k % 8) / 8

            def eye(x, y):
                d = math.hypot(x + .5 - cx, y + .5 - cy)
                return (0.8 - 0.6 * max(0.0, min(1.0, r - d + .5)),) * 3
            pic = hs.Picture.load(write(self.dir / f"{k}.png", 48, 48, eye))
            x, y, _ = hs.find_iris(pic, 24.5, 24.5, r, 3.0)
            off.append((x - cx, y - cy))
        for axis in (0, 1):
            self.assertLess(abs(sum(o[axis] for o in off) / len(off)), 0.1)

    def test_mouth_line_row(self):
        pic = hs.Picture.load(write(
            self.dir / "m.png", 60, 60,
            lambda x, y: (0.2,) * 3 if y in (33, 34) else (0.7, 0.5, 0.45)))
        row, depth = hs.find_mouth_line(pic, 30, 30, 10, 10)
        self.assertLess(abs(row - 34), 1.0)
        self.assertGreater(depth, 0.2)

    def test_outline_ignores_a_lit_noisy_backdrop(self):
        rng = random.Random(5)

        def scene(x, y):
            back = 0.10 + 0.22 * math.sin(math.pi * x / 200)
            v = 0.62 if 61 <= x < 142 else back
            return (v + rng.gauss(0, 0.012),) * 3
        pic = hs.Picture.load(write(self.dir / "o.png", 200, 24, scene))
        for y in (4, 12, 19):
            left, right = hs._outline(pic, y, 100, 0.055)
            self.assertLess(abs(left - 61), 1.6)
            self.assertLess(abs(right - 142), 1.6)

    def test_noise_floor_recovers_a_known_sigma(self):
        def noisy(seed):
            rng = random.Random(seed)
            return lambda x, y: (0.5 + rng.gauss(0, 0.02),) * 3
        a = write(self.dir / "a.png", 150, 150, noisy(1))
        b = write(self.dir / "b.png", 150, 150, noisy(2))
        self.assertAlmostEqual(hs.noise_floor(a, b), 2.0, delta=0.15)

    def test_noise_floor_refuses_one_seed_twice(self):
        a = write(self.dir / "a.png", 20, 20, lambda x, y: (0.5,) * 3)
        with self.assertRaises(ValueError):
            hs.noise_floor(a, a)

    def test_texture_bands_separate_scales(self):
        # 10 px/mm, a 2 mm wave: detail belongs in the 2.4 mm band
        pic = hs.Picture.load(write(
            self.dir / "t.png", 200, 200,
            lambda x, y: (0.5 + 0.05 * math.sin(2 * math.pi * x / 20),) * 3))
        bands = dict(zip(hs.BANDS_MM, hs._bands(pic, 100, 100, 50, 10.0)))
        self.assertEqual(max(bands, key=bands.get), 2.4)

    def test_wrong_size_is_refused(self):
        a = write(self.dir / "a.png", 20, 20, lambda x, y: (0.5,) * 3)
        with self.assertRaises(ValueError):
            hs.measure(a, hs.reference_camera())


@needs_reference
class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam = hs.reference_camera()
        cls.base = hs.measure(REFERENCE, cls.cam, **GAZE)

    def test_camera_and_detectors_agree_within_a_millimetre(self):
        for name, v in self.base["landmarks"].items():
            self.assertLess(v["error_mm"], 1.0, name)
        self.assertLess(self.base["summary"]["outline_error_mm"], 1.2)
        self.assertGreater(self.base["silhouette_iou"], 0.97)

    def test_a_shifted_picture_is_caught(self):
        pic, dx = hs.Picture.load(REFERENCE), 9
        w = pic.width * 4
        rows = [pic.rgba[y * w:(y + 1) * w] for y in range(pic.height)]
        moved = b"".join(r[:dx * 4] + r[:-dx * 4] for r in rows)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "moved.png"
            path.write_bytes(encode_png_rgba(pic.width, pic.height, moved))
            got = hs.measure(path, self.cam, **GAZE)
        s = hs.px_per_mm(self.cam, (0.0, -0.05, 1.585))
        shift = got["outline"]["1.585"]["edge_error_mm"][0] - \
            self.base["outline"]["1.585"]["edge_error_mm"][0]
        self.assertAlmostEqual(shift, dx / s, delta=0.3)
        self.assertLess(got["silhouette_iou"],
                        self.base["silhouette_iou"] - 0.03)
        self.assertGreater(got["summary"]["landmark_error_mm"],
                           3 * self.base["summary"]["landmark_error_mm"])

    def test_the_wrong_camera_gives_no_score(self):
        self.assertTrue(hs.camera_fits(self.base))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = hs.main([str(REFERENCE), "--view", "front"])
        self.assertEqual(code, 2)
        self.assertIn("no score", out.getvalue())
        self.assertNotIn("distance", out.getvalue())

    def test_compare_ranks_the_worst_first(self):
        same = hs.compare(self.base, self.base)
        self.assertEqual(same["distance"], 0.0)
        worse = {**self.base, "summary": {**self.base["summary"],
                                          "lip_vs_skin_dE": 60.0,
                                          "skin_L": self.base["summary"]["skin_L"] + 3}}
        ranked = hs.compare(worse, self.base)["ranked"]
        self.assertEqual(ranked[0]["measure"], "lip_vs_skin_dE")
        self.assertEqual(ranked[1]["measure"], "skin_L")


if __name__ == "__main__":
    unittest.main()
