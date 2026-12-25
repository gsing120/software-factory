"""The talking clip: what each name promises is measured on real geometry.

Nothing is mocked. Poses come out of the same kernel that renders, through its
``mesh`` command, which writes the posed parts instead of a picture.
"""
import array
import math
import os
import random
import statistics
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory import human_creative as hc
from software_factory import human_denoise as hd
from software_factory import human_opus56 as o56
from software_factory import human_video as hv
from software_factory import lipsync

READY = (hc.ICT / "jawOpen.obj").exists() and hv.VOICE.exists()


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Speech(unittest.TestCase):
    """Sound to timing to muscle weights. No kernel needed."""

    @classmethod
    def setUpClass(cls):
        cls.take = hv.take()

    def test_words_land_on_their_sound(self):
        frames = hv.heard()

        def mean(seg, what):
            got = [getattr(f, what) for f in frames if seg.start <= f.t < seg.end]
            return sum(got) / max(1, len(got))
        hiss = [s for s in self.take["segments"] if s.phoneme in ("S", "Z")]
        open_ = [s for s in self.take["segments"] if s.phoneme in ("AA", "AE")]
        self.assertGreaterEqual(len(hiss), 6)
        self.assertGreater(min(mean(s, "high") for s in hiss),
                           max(mean(s, "high") for s in open_))

    def test_segments_are_in_order_and_inside_the_clip(self):
        last = 0.0
        for s in self.take["segments"]:
            self.assertGreaterEqual(s.start, last - 1e-9)
            self.assertGreaterEqual(s.end - s.start, 0.029)
            last = s.end
        self.assertLessEqual(last, self.take["duration"])

    def test_every_viseme_moves_the_face_its_own_way(self):
        seen = {}
        for v in lipsync.VISEMES:
            w = hv.viseme_weights(v)
            self.assertLessEqual(set(w), set(hv.CHANNELS))
            key = tuple(round(w.get(c, 0.0), 3) for c in hv.CHANNELS)
            self.assertNotIn(key, seen, f"{v} looks like {seen.get(key)}")
            seen[key] = v
        self.assertEqual(len(seen), 15)

    def test_jaw_stays_in_speech_range(self):
        jaw = [f["w"]["jawOpen"] for f in hv.performance(self.take, 24)]
        self.assertLessEqual(max(jaw), hv.JAW_CAP)
        self.assertGreater(max(jaw), 0.4 * hv.JAW_CAP)

    def test_every_bilabial_gets_a_sealed_frame(self):
        frames = hv.performance(self.take, 24)
        for s in self.take["segments"]:
            if s.viseme == "PP":
                near = [f for f in frames
                        if s.start - 0.045 <= f["t"] <= s.end + 0.045]
                self.assertGreaterEqual(max(f["seal"] for f in near), 0.98)

    def test_blinks_close_fast_open_slow_and_not_in_unison(self):
        t0 = hv.BLINKS[0]
        ts = [t0 + k / 500 for k in range(-20, 260)]
        left = [hv.lid(t, 1) for t in ts]
        right = [hv.lid(t, -1) for t in ts]
        self.assertEqual(max(left), 1.0)
        self.assertGreater(max(right), 0.97)
        self.assertEqual((left[0], left[-1]), (0.0, 0.0))
        peak = left.index(1.0)
        shut = sum(v == 1.0 for v in left)
        down = sum(v > 0 for v in left[:peak])
        up = sum(v > 0 for v in left[peak:]) - shut
        self.assertGreater(up, 1.4 * down)
        self.assertNotEqual(left, right)

    def test_same_take_twice_is_the_same_performance(self):
        self.assertEqual(hv.performance(hv.take(), 24),
                         hv.performance(self.take, 24))

    def test_gaze_never_leaves_the_lens_by_more_than_a_saccade(self):
        """Only the named think pauses may; they have their own limit below."""
        frames = hv.performance(self.take, 24)
        off = [math.hypot(*f["gaze_deg"]) for f in frames
               if not hv.thinking(f["t"])]
        self.assertLess(max(off), 1.2)
        self.assertGreater(len({f["gaze_deg"] for f in frames}), 5)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Geometry(unittest.TestCase):
    """Posed meshes, measured in millimetres."""

    @classmethod
    def setUpClass(cls):
        cls.rig = hv.build_rig()
        cls.tmp = tempfile.TemporaryDirectory(dir=hc.CACHE)   # 0.5 GB of meshes
        jaw = {"jawOpen": 0.3}
        poses = {"rest": {}, "jaw30": jaw, "aa": {"jawOpen": hv.JAW_CAP},
                 "pp_shut_jaw": {"lipSeal": 1.0},
                 "pp_open_jaw": {"jawOpen": 0.10, "lipClose": 0.10,
                                 "lipSeal": 1.0},
                 "blink": hv.blink_weights(1.0, 1.0),
                 "ff": hv.viseme_weights("FF"),
                 "vowel": hv.viseme_weights("aa"),
                 "silence": hv.performance(hv.take(), 24)[-1]["w"],
                 "th": {"jawOpen": 0.12, "tongueOut": 1.0}}
        cls.got, cls.times = hv.pose_meshes(poses, Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def part(self, pose, name):
        return hv.read_mesh(self.got[pose][name])

    def test_cached_offsets_match_a_true_build(self):
        true = hc.build_person(expression={**hc.EXPRESSION, "jawOpen": 0.3})
        a = self.part("jaw30", "body_skin")["pos"]
        b = hv.read_mesh(Path(true["home"]) / "body_skin.mesh")["pos"]
        err = hv.shared_error_mm(a, b)
        self.assertGreater(err["shared"], 0.99)
        self.assertLess(err["p999_mm"], hv.BLEND_TOLERANCE_MM)
        self.assertLess(err["max_mm"], 3 * hv.BLEND_TOLERANCE_MM)
        rest = self.part("rest", "body_skin")["pos"]
        moved = max(math.dist(p, q) for p, q in zip(a[::50], rest[::50]))
        self.assertGreater(moved, 0.009)      # it had something to get wrong

    def test_blend_and_write_take_milliseconds(self):
        # the box is shared and swaps, so one pose may stall: judge the median
        self.assertLess(statistics.median(t["pose_ms"] for t in self.times),
                        400)
        self.assertLess(statistics.median(t["write_ms"] for t in self.times),
                        400)

    def test_resting_pose_is_the_still(self):
        a = self.part("rest", "body_skin")["pos"]
        b = hv.read_mesh(Path(self.rig["person_home"]) / "body_skin.mesh")["pos"]
        self.assertLess(max(math.dist(p, q) for p, q in zip(a, b)), 2e-6)

    def test_lips_meet_for_a_bilabial(self):
        for pose in ("pp_shut_jaw", "pp_open_jaw"):
            gap = hv.lip_gap(self.part(pose, "body_skin"), self.rig)
            self.assertLessEqual(gap["max_mm"], 0.05, pose)
            self.assertGreater(gap["max_mm"], -2.5, pose)
        self.assertGreater(hv.lip_gap(self.part("aa", "body_skin"),
                                      self.rig)["max_mm"], 5.0)

    def test_lower_lip_lands_on_the_upper_teeth_for_f(self):
        skin, up = self.part("ff", "body_skin"), self.part("ff", "teeth_upper")
        for pose, near in (("ff", True), ("rest", False)):
            gap = hv.lip_to_teeth(self.part(pose, "body_skin"), up, self.rig)
            self.assertEqual(gap["depth_mm"] < 2.0, near, (pose, gap))
            self.assertGreater(gap["overlap_mm"], 0.0, pose)
        self.assertGreater(hv.lip_gap(skin, self.rig)["max_mm"], 0.5)

    def test_lips_touch_before_the_line_starts(self):
        gap = hv.lip_gap(self.part("silence", "body_skin"), self.rig)
        self.assertLessEqual(gap["max_mm"], 0.05)

    def test_teeth_and_tongue_stay_behind_the_lips(self):
        for pose in ("rest", "aa"):
            skin = self.part(pose, "body_skin")
            front = hv.lip_front(skin, self.rig)
            for name in ("teeth_upper", "teeth_lower", "tongue"):
                p = self.part(pose, name)["pos"]
                self.assertGreater(min(q[1] for q in p), front + 0.0008,
                                   (pose, name))
                self.assertLess(max(abs(q[0]) for q in p), 0.040)

    def test_only_the_lower_teeth_follow_the_jaw(self):
        def low(pose, name):
            return min(q[2] for q in self.part(pose, name)["pos"])
        self.assertLess(abs(low("aa", "teeth_upper")
                            - low("rest", "teeth_upper")), 1e-6)
        drop = low("rest", "teeth_lower") - low("aa", "teeth_lower")
        self.assertGreater(drop, 0.005)
        self.assertLess(drop, 0.015)

    def test_teeth_are_separate_bodies(self):
        self.assertEqual(hv.bodies(self.part("rest", "teeth_upper")), 14)
        self.assertEqual(hv.bodies(self.part("rest", "teeth_lower")), 14)

    def test_an_open_vowel_shows_the_tongue_over_the_lower_teeth(self):
        def top(pose, name):
            return max(q[2] for q in self.part(pose, name)["pos"]
                       if abs(q[0]) < 0.008)
        self.assertGreater(top("vowel", "tongue"),
                           top("vowel", "teeth_lower") + 0.001)
        roof = max(q[2] for q in self.part("vowel", "gums_upper")["pos"])
        self.assertLess(top("vowel", "tongue"), roof)

    def test_lining_flag_marks_only_skin_inside_the_mouth(self):
        skin = self.part("rest", "body_skin")
        zm, _, half = self.rig["lip_line"]
        front = hv.lip_front(skin, self.rig)
        lined = [q for q, f in zip(skin["pos"], skin["attr"][3::4]) if f > .5]
        self.assertGreater(len(lined), 1000)
        self.assertGreater(min(q[1] for q in lined), front)
        self.assertLess(max(abs(q[0]) for q in lined), half + 0.02)
        self.assertLess(max(abs(q[2] - zm) for q in lined), 0.06)

    def test_tongue_reaches_between_the_teeth_for_th(self):
        tip = min(q[1] for q in self.part("th", "tongue")["pos"])
        back = min(q[1] for q in self.part("rest", "tongue")["pos"])
        self.assertGreater(back - tip, 0.006)

    def test_blink_covers_the_eye_without_cutting_it(self):
        skin = self.part("blink", "body_skin")
        for side in ("l", "r"):
            self.assertLess(hv.lid_gap(skin, self.rig, side), 1.0)
        self.assertGreater(hv.lid_gap(self.part("rest", "body_skin"),
                                      self.rig, "l"), 6.0)

    def test_posing_twice_gives_the_same_bytes(self):
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            again, _ = hv.pose_meshes({"aa": {"jawOpen": hv.JAW_CAP}}, Path(d))
            for name, path in again["aa"].items():
                self.assertEqual(path.read_bytes(),
                                 self.got["aa"][name].read_bytes(), name)

    def test_head_turn_leaves_the_collar_alone(self):
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            got, _ = hv.pose_meshes({"turn": {}}, Path(d),
                                    turn=(0.03, 0.02, 0.04))
            a = hv.read_mesh(got["turn"]["body_skin"])["pos"]
            b = self.part("rest", "body_skin")["pos"]
            under = [math.dist(p, q) for p, q in zip(a, b)
                     if q[2] - q[1] / 3 < 1.490]
            top = [math.dist(p, q) for p, q in zip(a, b) if q[2] > 1.70]
            self.assertLess(max(under), 1e-6)
            self.assertGreater(min(top), 0.004)


class Flicker(unittest.TestCase):
    def test_metric_counts_change_and_only_inside_the_box(self):
        a = bytes([100] * 300)
        b = bytearray(a)
        b[0:3] = b"\x6e\x6e\x6e"                     # pixel 0,0 up by ten
        self.assertEqual(hv.flicker(a, a, 10, (0, 0, 10, 10))["mean"], 0.0)
        self.assertAlmostEqual(
            hv.flicker(a, bytes(b), 10, (0, 0, 10, 10))["mean"], 0.1)
        self.assertEqual(hv.flicker(a, bytes(b), 10, (5, 5, 10, 10))["mean"],
                         0.0)


class MouthWindow(unittest.TestCase):
    def test_fine_mouth_replaces_the_middle_and_nothing_outside(self):
        w, h = 432, 540
        x0, y0, ww, wh = hv.window_pixels(w, h)
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            raw, close = Path(d, "raw"), Path(d, "close")
            for path, n, v in ((raw, w * h, 0.25), (close, ww * wh, 0.75)):
                path.mkdir()
                (path / "0003.hdr").write_bytes(
                    array.array("f", [v]).tobytes() * (3 * n))
            out = hv.join([{"i": 3}], raw, close, Path(d, "out"), (w, h))
            got = array.array("f")
            got.frombytes((out / "0003.hdr").read_bytes())

        def at(x, y):
            return got[(y * w + x) * 3]
        self.assertEqual(len(got), w * h * 3)
        self.assertEqual(at(x0 + ww // 2, y0 + wh // 2), 0.75)
        for x, y in ((x0 - 1, y0 + 9), (x0 + ww, y0 + 9), (x0 + 9, y0 - 1),
                     (x0 + 9, y0 + wh)):
            self.assertEqual(at(x, y), 0.25)
        edge = [at(x0 + k, y0 + wh // 2) for k in range(12)]
        self.assertEqual(edge, sorted(edge))
        self.assertLess(max(b - a for a, b in zip(edge, edge[1:])), 0.1)


class Round2Settings(unittest.TestCase):
    """Fixed numbers of the second take, and the first take left as it was."""

    def test_clip2_is_fixed_work_at_540_by_675(self):
        q = hv.QUALITY["clip2"]
        self.assertEqual((q["width"], q["height"], q["spp"], q["spp_base"]),
                         (540, 675, 8, 8))
        self.assertGreaterEqual(q["deadline"], 1e9)
        self.assertEqual(hv.window_of("clip2")["spp"], 16)

    def test_round_one_numbers_did_not_move(self):
        q = hv.QUALITY["clip"]
        self.assertEqual((q["width"], q["height"], q["spp"], q["spp_base"]),
                         (432, 540, 4, 4))
        self.assertEqual(hv.window_of("clip")["spp"], 8)
        self.assertEqual(hv.window_pixels(432, 540), (156, 300, 112, 70))
        self.assertIs(hv.stage_of("clip"), hv.ROUND1)

    def test_changed_source_never_finds_old_light(self):
        rig = {"key": "k", "eyes": {"l": [.03, -.13, 1.622, .0155],
                                    "r": [-.03, -.13, 1.622, .0155]}}
        names = {p.name for p in hv.pixel_sources()}
        self.assertLessEqual({"human_video.py", "human_creative.py",
                              "human_opus56.py", "human_skin.py", "clip.h",
                              "rattle_pt.c", "groom2.h", "shade.h"}, names)
        with tempfile.TemporaryDirectory() as d:
            copies = []
            for p in hv.pixel_sources():
                copies.append(Path(d, p.name))
                copies[-1].write_bytes(p.read_bytes())
            seen = {hv.raw_folder([], "clip2", rig, sources=copies)}
            self.assertEqual(seen, {hv.raw_folder([], "clip2", rig)})
            for c in copies:
                old = c.read_bytes()
                c.write_bytes(old + b"\n")
                seen.add(hv.raw_folder([], "clip2", rig, sources=copies))
                c.write_bytes(old)
        self.assertEqual(len(seen), 1 + len(copies))


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round2Light(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig, cls.stage = hv.build_rig(), hv.stage_of("clip2")

    def test_the_window_lands_on_both_irises_beside_the_pupil(self):
        lid = 4.2                 # mm the resting upper lid stands over centre
        for tag, side in (("l", 1), ("r", -1)):
            eye = self.rig["eyes"][tag]
            c = tuple(eye[:3])
            axis = hv.eye_axis(side, c, self.stage.camera.gaze,
                               self.stage.kappa_deg)
            x, y = hv.catchlight(eye, axis, self.stage.lights[0].centre,
                                 self.stage.camera.pos)
            self.assertLess(math.hypot(x, y), o56.IRIS_MM - 0.8, tag)
            self.assertGreater(math.hypot(x, y), 0.6, tag)
            self.assertLess(y, lid - 0.8, tag)
            self.assertGreater(y, 0.3, tag)

    def test_reflection_obeys_the_mirror_law(self):
        eye = self.rig["eyes"]["l"]
        cam = self.stage.camera.pos
        axis = hv.eye_axis(1, tuple(eye[:3]), cam, 0.0)
        x, y = hv.catchlight(eye, axis, cam, cam)     # a lamp on the lens
        self.assertLess(math.hypot(x, y), 0.02)

    def test_key_models_and_rim_comes_from_behind(self):
        key, rim = self.stage.lights[0], self.stage.lights[1]
        head = (0.0, -0.10, 1.60)
        a = math.degrees(math.atan2(abs(key.centre[0]),
                                    head[1] - key.centre[1]))
        self.assertTrue(25 < a < 60, a)
        self.assertGreater(rim.centre[1], head[1] + 0.2)
        self.assertLess(rim.centre[0] * key.centre[0], 0)

    def test_the_eyes_converge_on_the_lens(self):
        ends = []
        for tag, side in (("l", 1), ("r", -1)):
            c = tuple(self.rig["eyes"][tag][:3])
            gaze = self.stage.camera.gaze
            a = hv.eye_axis(side, c, gaze, self.stage.kappa_deg)[2]
            far = math.dist(c, gaze)
            ends.append([c[k] + a[k] * far for k in range(3)])
        self.assertLess(math.dist(*ends), 0.008)

    def test_iris_size_is_human_and_unchanged(self):
        for e in self.rig["eyes"].values():
            wide = 2 * o56.IRIS_MM * e[3] / o56.EYE_R
            self.assertTrue(11.2 < wide < 12.3, wide)


class KernelCase(unittest.TestCase):
    """Numbers out of the same C functions that shade the picture."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=hc.CACHE)
        cls.rig = hv.build_rig()
        cls.grown = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def probe(self, what, **options):
        cfg = Path(self.tmp.name, f"{what}.cfg")
        cfg.write_text("".join(
            f"{k} {' '.join(map(str, v)) if isinstance(v, tuple) else v}\n"
            for k, v in options.items()))
        run = subprocess.run([str(o56.build_kernel()), "--selftest", what,
                              str(cfg)], capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [[float(v) for v in row.split()]
                for row in run.stdout.splitlines()]

    def strands(self, name, quality="clip2", **look):
        """Every strand segment of one groom; the same one is grown once."""
        key = (quality, *sorted(look.items()))
        if key not in self.grown:
            self.grown[key] = self._grow(name, quality, look)
        return self.grown[key]

    def _grow(self, name, quality, look):
        work = Path(self.tmp.name, name)
        stage = hv.stage_of(quality)
        dump = work / "strands.bin"
        q = {**hv.QUALITY[quality], "spp": 1, "spp_base": 1,
             "window": (0, 0, 16, 16)}
        q["look"] = {**q["look"], "hairs": 30000, "vellus": 0, "stubble": 0,
                     "fuzz": 0, "dump_strands": dump, **look}
        cfg = hv.scene(work, self.rig, q, stage)
        job = work / "job.txt"
        frame = {"i": 0, "w": {}}
        job.write_text("\n".join(hv._part_lines(work, self.rig, stage) + [
            hv.frame_line("frame", work / "f", 1, self.rig, frame, stage)])
            + "\n")
        hv._run("--clip", cfg, job)
        return o56.read_strands(dump)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round2Kernel(KernelCase):
    def test_iris_has_a_dark_limbal_ring_and_radial_fibres(self):
        look = hv.stage_of("clip2").options
        keys = ("limbal", "iris_fibre")
        new = self.probe("iris", **{k: look[k] for k in keys})
        old = self.probe("iris")
        mid, ring = new[0][0], new[0][1]
        self.assertLess(ring, 0.35 * mid)
        self.assertLess(ring / mid, old[0][1] / old[0][0])
        self.assertGreater(new[0][2], 1.15 * old[0][2])   # contrast around it
        self.assertGreater(new[0][2], 2.0 * new[0][3])    # not along a radius

    def test_window_bars_darken_the_middle_and_keep_the_light(self):
        plain = self.probe("pane", boxsoft=.02, boxhot=0)[0]
        barred = self.probe("pane", boxsoft=.02, boxhot=0, boxpane=.08)[0]
        self.assertAlmostEqual(plain[0], 1.0, places=2)
        self.assertLess(barred[0], 0.1)
        self.assertGreater(barred[1], 1.0)
        self.assertAlmostEqual(barred[2], plain[2], delta=0.03 * plain[2])

    def test_hairline_is_even_enough_to_be_cut_and_not_a_line(self):
        """Round 1 spilled roots down the forehead: next columns of its edge
        differ by centimetres. A cut hairline wanders by a millimetre or
        three, and comes in over about one centimetre."""
        new = hv.hairline_stats(self.strands("new"))
        old = hv.hairline_stats(self.strands("old", "clip"))
        self.assertGreater(old["rough_mm"], 10)
        self.assertTrue(0.8 < new["rough_mm"] < 4, new)
        self.assertTrue(5 < new["ramp_mm"] < 20, new)
        self.assertLess(new["ramp_mm"], old["ramp_mm"])
        self.assertLess(new["fallen_share"], old["fallen_share"])

    def test_lashes_follow_the_facekit_strips(self):
        """Same roots, another course: as long as the strips say, curling up;
        the switch brings the drawn ones back."""
        def lashes(name, **look):
            hairs = {}
            for s in self.strands(name, **look):
                if s[0] == LASH:
                    hairs.setdefault(s[1], []).append(s)
            return list(hairs.values())

        def reach(hair):
            return 1000 * max(math.dist(hair[0][2:5], s[5:8]) for s in hair)
        ours, strips = lashes("drawn", lash_strips=0), lashes("strips")
        self.assertEqual(len(ours), len(strips))
        self.assertGreater(len(strips), 250)
        far = sorted(map(reach, strips))
        self.assertTrue(2 < far[len(far) // 2] < 9, far[len(far) // 2])
        self.assertLess(far[-1], 12.0)
        moved = [math.dist(a[-1][5:8], b[-1][5:8]) * 1000
                 for a, b in zip(ours, strips)]
        self.assertGreater(statistics.median(moved), 0.5)
        low, high = self.rig["lash_mm"]["lower"], self.rig["lash_mm"]["upper"]
        self.assertLess(low[1], high[1])
        self.assertTrue(3 < low[0] and high[1] < 14)

    def test_a_pale_lip_does_not_turn_the_dark_mouth_green(self):
        new, old = self.probe("darkhue", hue_rel=1)[0], self.probe(
            "darkhue")[0]
        lip = (0.55 - 0.62) / (0.2126 * 0.55 + 0.7152 * 0.62 + 0.0722 * 0.60)
        self.assertGreaterEqual(new[0], lip)    # never greener than the lip
        self.assertLess(old[0], 5 * lip)        # what made the green fringe
        self.assertAlmostEqual(new[1], 1.0, delta=0.05)

    def test_ribs_are_geometry_and_the_shirt_has_folds(self):
        rig = self.rig
        band = hv.read_mesh(Path(rig["home"], "garment_collar.mesh"))
        plain = hv.read_mesh(Path(rig["person_home"], "garment_collar.mesh"))
        ring = hv.COLLAR_RING

        def swing(m):
            """Peak to valley of the outer face round one stretch of band."""
            face = [min(range(ring), key=lambda j: m["pos"][i * ring + j][1])
                    for i in range(600, 640)]
            d = [math.hypot(m["pos"][i * ring + j][0],
                            m["pos"][i * ring + j][1] + 0.024)
                 for i, j in zip(range(600, 640), face)]
            slope = [(d[0] + (d[-1] - d[0]) * k / 39) for k in range(40)]
            res = [a - b for a, b in zip(d, slope)]
            return 1000 * statistics.pstdev(
                res[k] - (res[k - 3] + res[k + 3]) / 2 for k in range(3, 37))
        self.assertGreater(swing(band), 1.5 * swing(plain))
        top = hv.read_mesh(Path(rig["home"], "garment_top.mesh"))["pos"]
        was = hv.read_mesh(Path(rig["person_home"], "garment_top.mesh"))["pos"]
        moved = [math.dist(a, b) for a, b in zip(top, was)]
        self.assertGreater(max(moved), 0.004)
        self.assertLess(max(moved), 0.020)

    def test_cloth_never_moves_towards_the_body(self):
        rig = self.rig
        a = hv.read_mesh(Path(rig["home"], "garment_top.mesh"))
        b = hv.read_mesh(Path(rig["person_home"], "garment_top.mesh"))
        n = hv.normals_of(b)
        inward = min(sum((p[k] - q[k]) * m[k] for k in range(3))
                     for p, q, m in zip(a["pos"], b["pos"], n))
        self.assertGreater(inward, -1e-6)


LASH = 2                                            # the kernel's K_LASH


class Round2Sources(unittest.TestCase):
    """Outside files: the one on record, or none at all."""

    def test_oidn_is_found_named_or_absent(self):
        with mock.patch.dict(os.environ, RATTLE_OIDN="off"):
            self.assertIsNone(hd.find())
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.dict(os.environ, RATTLE_OIDN=empty):
            self.assertIsNone(hd.find())
        self.assertRegex(hd.ARCHIVE["sha256"], "^[0-9a-f]{64}$")
        self.assertIn("RenderKit/oidn/releases", hd.ARCHIVE["url"])

    @unittest.skipUnless(READY, "the assets are not on this disk")
    def test_every_outside_file_has_a_free_licence_and_its_hash(self):
        rows = hv.provenance()["assets"]
        names = {r["file"] for r in rows}
        self.assertLessEqual({f"cotton_jersey_{k}_1k.png"
                              for k in ("diff", "disp", "ao")}, names)
        self.assertIn(hv.ROUND2.room["env"], names)
        self.assertIn("generic_neutral_mesh.obj", names)
        for r in rows:
            self.assertRegex(r["licence"], "^(CC0|MIT)", r["file"])
            self.assertRegex(r["sha256"], "^[0-9a-f]{64}$")
        tool = hv.provenance()["tools"][0]
        self.assertTrue(tool["licence"].startswith("Apache-2.0"))

    @unittest.skipUnless(READY, "the assets are not on this disk")
    def test_a_swapped_cloth_picture_is_refused(self):
        w, h, raw = hv.jersey()
        self.assertEqual(raw.stat().st_size, h * (w * 3 + 1))
        with mock.patch.dict(hv.JERSEY["maps"], diff="0" * 64):
            with self.assertRaises(RuntimeError):
                hv.jersey()


@unittest.skipUnless(hd.find(), "OIDN is not unpacked on this disk")
class Round2Denoise(unittest.TestCase):
    """The real library on small pictures whose clean version is known."""
    W, H = 96, 64

    @classmethod
    def setUpClass(cls):
        cls.oidn = hd.Oidn(hd.find())

    @classmethod
    def tearDownClass(cls):
        cls.oidn.close()

    def picture(self):
        """Fine stripes in the surface colour, even light, heavy noise."""
        rnd = random.Random(4)
        clean, noisy, aov = (array.array("f") for _ in range(3))
        for y in range(self.H):
            for x in range(self.W):
                a = 0.5 if x // 2 % 2 else 0.4
                clean.extend((a, a, a))
                noisy.extend(a * rnd.gammavariate(4, 0.25) for _ in range(3))
                aov.extend((a, a, a, 0, -1, 0, 1, float(x < 32)))
        return clean, noisy, aov

    @staticmethod
    def off(a, b):
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)) / len(a))

    def test_it_says_what_it_is(self):
        self.assertRegex(self.oidn.about["version"], r"^2\.\d+\.\d+$")
        self.assertRegex(self.oidn.about["library_sha256"], "^[0-9a-f]{64}$")

    def test_surface_colour_saves_detail_that_noise_hides(self):
        clean, noisy, aov = self.picture()
        with_aov = self.oidn.run(noisy, self.W, self.H, aov)
        alone = self.oidn.run(noisy, self.W, self.H)
        self.assertLess(self.off(with_aov, clean),
                        0.25 * self.off(noisy, clean))
        self.assertLess(self.off(with_aov, clean),
                        0.8 * self.off(alone, clean))
        with self.assertRaises(ValueError):
            self.oidn.run(noisy, self.W, self.H + 1, aov)

    def test_hair_keeps_our_own_filter(self):
        clean, noisy, aov = self.picture()
        own = array.array("f", [9.0] * len(noisy))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for ext, data in (("raw", noisy), ("hdr", own), ("aov", aov)):
                (d / f"0000.{ext}").write_bytes(data.tobytes())
            how = hd.clean(self.oidn, d, ["0000"], self.W, self.H, d / "o",
                           hair=1.0)
            got = hd.floats(d / "o/0000.hdr")
        self.assertEqual(how["aov"], ["albedo", "normal"])
        for x, want in ((5, 9.0), (60, 0.45)):
            self.assertAlmostEqual(got[(30 * self.W + x) * 3], want, delta=.1)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round2Path(unittest.TestCase):
    """A stamp-sized picture through the very steps a clip takes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=hc.CACHE)
        cls.rig = hv.build_rig()
        cls.frames = [hv.performance(hv.take(), 24.0)[8]]
        small = {"width": 96, "height": 120, "spp": 2, "spp_base": 2,
                 "deadline": 1e9}
        cls.q = {"tiny2": {**small, "stage": "round2", "look": {
            **hv.CLIP2, "hairs": 9000}},
            "tiny1": {**small, "look": {**hv.FAR, "hairs": 9000}}}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def go(self, quality, env):
        raw = Path(self.tmp.name, quality)
        with mock.patch.dict(hv.QUALITY, self.q), \
                mock.patch.dict(os.environ, env):
            return hv.light(self.frames, raw, quality, self.rig)

    def test_path_is_the_library_or_the_kernel_and_says_which(self):
        off = self.go("tiny2", {"RATTLE_OIDN": "off"})
        self.assertEqual(off["denoise"]["path"], "rattle_pt")
        name = f"{self.frames[0]['i']:04d}"
        aov = hd.floats(off["raw"] / f"{name}.aov")
        self.assertEqual(len(aov), 96 * 120 * hd.AOV)
        self.assertGreater(max(aov[0::8]), 0.2)              # skin colour
        self.assertLessEqual(max(aov[0::8]), 1.6)
        self.assertLess(min(aov[4::8]), -0.5)                # facing the lens
        self.assertGreater(max(aov[7::8]), 0.5)              # hair was met
        self.assertLess(aov[7 + 8 * (96 * 60 + 40)], 0.2)    # but not on skin
        own = (off["raw"] / f"{name}.hdr").read_bytes()
        self.assertNotEqual(own, (off["raw"] / f"{name}.raw").read_bytes())
        if hd.find():
            on = self.go("tiny2", {})
            self.assertEqual(on["denoise"]["path"], "oidn")
            self.assertNotEqual(own, (on["raw"] / f"{name}.hdr").read_bytes())
        cfg = (off["raw"] / "scene/scene.cfg").read_text()
        for line in ("tex_cloth ", "lash_curves ", "tear_l.mesh"):
            self.assertIn(line, cfg)

    def test_round_one_asks_for_none_of_it(self):
        one = self.go("tiny1", {})
        self.assertEqual(one["denoise"]["path"], "rattle_pt")
        self.assertFalse(list(one["raw"].glob("*.aov")))
        self.assertNotIn("tex_cloth", (one["raw"] / "scene/scene.cfg"
                                       ).read_text())


class Round2Mouth(Geometry):
    """The posed mouth of the second take. Everything the first take proved
    about this rig is run again by inheritance."""

    def test_an_open_vowel_shows_more_than_the_first_take_did(self):
        skin = self.part("vowel", "body_skin")
        gap = hv.lip_gap(skin, self.rig)
        self.assertGreater(gap["max_mm"], 11.0)
        self.assertLess(gap["max_mm"], 20.0)
        crown = hv.crown_shown(skin, self.part("vowel", "teeth_upper"),
                               self.rig)
        self.assertGreater(crown, 3.0)
        self.assertLess(crown, 9.5)

    def test_the_mouth_is_as_wide_as_a_face_wants(self):
        rest = hv.performance(hv.take(), 24)[0]["w"]
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            got, _ = hv.pose_meshes({"r": rest}, Path(d))
            share = hv.mouth_share(hv.read_mesh(got["r"]["body_skin"]),
                                   self.rig)
        self.assertTrue(0.34 < share < 0.42, share)

    def test_every_bilabial_of_the_line_still_seals(self):
        got = hv.take()
        frames = hv.performance(got, 24)
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            rows = hv.seals(got, frames, self.rig, Path(d, "seal"))
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertLessEqual(r["widest_gap_mm"], 0.05, r)
            self.assertGreater(r["widest_gap_mm"], -2.5, r)


# ------------------------------------------------------------------ round 3
# How far the skin (or the jaw) may travel in this quiet line, mm: at least so
# much that it is a movement, at most what a face does without acting.
TRAVEL_MM = {"noseSneer": (0.2, 2.5), "nostrilFlare": (0.3, 1.6),
             "cheekPuff": (0.4, 2.5), "dimple": (0.2, 1.5),
             "mouthFrown": (0.2, 1.5), "mouthShrugUpper": (0.1, 1.2),
             "mouthShrugLower": (0.2, 1.8), "mouthRollUpper": (0.1, 1.5),
             "mouthLeft": (0.2, 2.0), "mouthRight": (0.2, 2.0),
             "jawLeft": (0.2, 1.5), "jawRight": (0.2, 1.5),
             "jawForward": (0.4, 2.2), "chinRaise": (0.5, 2.5),
             "nasolabial": (0.1, 1.0)}
NEW = [c for c in hv.CHANNELS if c.split("_")[0] in TRAVEL_MM]
PAIRS = [(c, c[:-1] + "R") for c in hv.CHANNELS if c.endswith("_L")]


def size(d):
    return math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round3Channels(unittest.TestCase):
    """Every new muscle at full pull, read from the offsets a clip uses."""

    @classmethod
    def setUpClass(cls):
        cls.rig = hv.build_rig()
        home = Path(cls.rig["home"])
        cls.rest = hv.read_mesh(home / "body_skin.mesh")
        cls.skin = hv.read_basis(home / "body_skin.basis")
        cls.solid = {n: hv.read_basis(home / f"{n}.basis") for n in (
            "teeth_lower", "gums_lower", "tongue")}

    def pushed(self, weights):
        """The resting skin with these channels added, as the kernel does."""
        pos = list(self.rest["pos"])
        for name, w in weights.items():
            for i, d in self.skin[name].items():
                pos[i] = tuple(a + w * b for a, b in zip(pos[i], d))
        return {**self.rest, "pos": pos}

    def test_every_asked_for_channel_exists_and_moves_something(self):
        self.assertEqual({c.split("_")[0] for c in NEW}, set(TRAVEL_MM))
        for c in ("noseSneer", "nostrilFlare", "cheekPuff", "dimple",
                  "mouthFrown", "nasolabial"):
            self.assertLessEqual({c + "_L", c + "_R"}, set(NEW))
        self.assertLessEqual(len(hv.CHANNELS), 96)      # the kernel's array
        for c in NEW:
            most = 1000 * max(map(size, self.skin[c].values()))
            self.assertTrue(0.8 < most < 20, (c, most))   # mouthLeft: 18.8

    def test_left_is_the_persons_left_and_right_is_its_twin(self):
        def side(c):
            """Where the movement sits, weighed by its size, mm."""
            w = {i: size(d) for i, d in self.skin[c].items()}
            return 1000 * sum(self.rest["pos"][i][0] * v for i, v in
                              w.items()) / sum(w.values())
        for c in NEW:
            if c.endswith("_L"):
                other = c[:-1] + "R"
                self.assertGreater(side(c), 4, c)
                self.assertLess(side(other), -4, other)
                a, b = (max(map(size, self.skin[k].values()))
                        for k in (c, other))
                self.assertAlmostEqual(a / b, 1.0, delta=0.15, msg=c)

    def test_mirrored_shapes_found_every_twin(self):
        self.assertEqual(set(hv.MIRRORED), {"noseSneer_R", "mouthRight"})
        self.assertLess(self.rig["mirror_worst_mm"], 0.2)
        x = {c: statistics.fmean(d[0] for d in self.skin[c].values())
             for c in ("mouthLeft", "mouthRight")}
        self.assertGreater(x["mouthLeft"], 0)
        self.assertAlmostEqual(x["mouthLeft"], -x["mouthRight"],
                               delta=0.1 * x["mouthLeft"])

    def test_the_jaw_takes_teeth_gums_tongue_and_chin_along(self):
        way = {"jawLeft": (0, 1), "jawRight": (0, -1), "jawForward": (1, -1)}
        chin = [i for i, p in enumerate(self.rest["pos"])
                if abs(p[0]) < 0.006 and p[1] < -0.12 and 1.505 < p[2] < 1.53]
        brow = [i for i, p in enumerate(self.rest["pos"]) if p[2] > 1.62]
        for c, (axis, sign) in way.items():
            for name, basis in self.solid.items():
                far = max(sign * d[axis] for d in basis[c].values())
                self.assertTrue(0.004 < far < 0.0065, (c, name, far))
            teeth = max(sign * d[axis] for d in
                        self.solid["teeth_lower"][c].values())
            got = statistics.fmean(sign * self.skin[c].get(i, (0, 0, 0))[axis]
                                   for i in chin)
            self.assertGreater(got, 0.75 * teeth, c)
            self.assertFalse([i for i in brow if i in self.skin[c]], c)
        home = Path(self.rig["home"])
        for name in ("teeth_upper", "gums_upper"):       # bolted to the skull
            self.assertFalse((home / f"{name}.basis").exists())

    def test_no_field_opens_lips_that_touch(self):
        """Half pull, more than the line ever asks for."""
        shut = {"lipSeal": 1.0}
        for c in NEW:
            if c.startswith(("jaw", "noseSneer", "mouthLeft", "mouthRight")):
                continue
            gap = hv.lip_gap(self.pushed({**shut, c: 0.5}), self.rig)
            self.assertLessEqual(gap["max_mm"], 0.05, c)

    def test_flare_widens_the_nose_and_nothing_else(self):
        alar = self.rig["anchors_mm"]["alar_L"]
        wing = [i for i, p in enumerate(self.rest["pos"])     # before the crease
                if 1000 * p[1] < alar[1] - 2 and 0 < 1000 * p[2] - alar[2] < 10]

        def wide(skin):
            x = [skin["pos"][i][0] for i in wing]
            return 1000 * (max(x) - min(x))
        both = {"nostrilFlare_L": 1.0, "nostrilFlare_R": 1.0}
        grown = wide(self.pushed(both)) - wide(self.rest)
        self.assertTrue(1.5 < grown < 5.0, grown)
        for i in self.skin["nostrilFlare_L"]:
            self.assertGreater(self.rest["pos"][i][0], 0.0)
            self.assertLess(self.rest["pos"][i][2], 1.60)

    def test_puff_goes_out_dimple_goes_in_frown_goes_down(self):
        def biggest(c):
            return max(self.skin[c].values(), key=size)
        for s, tag in ((1, "_L"), (-1, "_R")):
            self.assertGreater(s * biggest("cheekPuff" + tag)[0], 0.002)
            self.assertLess(biggest("cheekPuff" + tag)[1], 0)      # forward
            self.assertGreater(biggest("dimple" + tag)[1], 0.001)  # inward
            self.assertLess(biggest("mouthFrown" + tag)[2], -0.002)
        self.assertGreater(biggest("chinRaise")[2], 0.002)
        self.assertGreater(biggest("mouthShrugLower")[2], 0.001)
        self.assertGreater(biggest("mouthRollUpper")[1], 0.001)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round3Acting(unittest.TestCase):
    """The take itself: what moves, when, how far and with what."""

    @classmethod
    def setUpClass(cls):
        cls.take = hv.take()
        cls.frames = hv.performance(cls.take, 24)
        cls.jumps = hv._saccades(cls.take["duration"])
        cls.word = {}
        for w, a, b in cls.take["words"]:
            cls.word.setdefault(w, (a, b))
        skin = hv.read_basis(Path(hv.build_rig()["home"], "body_skin.basis"))
        cls.reach = {c: 1000 * max(map(size, skin[c].values())) for c in NEW}

    def of(self, c):
        return [f["w"][c] for f in self.frames]

    def when(self, a, b):
        return [f for f in self.frames if a <= f["t"] <= b]

    def mean(self, c, frames):
        return statistics.fmean(f["w"][c] for f in frames)

    def pauses(self):
        """Between two phrases, clear of the sounds on both sides."""
        s = self.take["segments"]
        return [(a.end + 0.04, b.start - 0.04) for a, b in zip(s, s[1:])
                if b.start - a.end > 0.12]

    def together(self, a, b):
        return statistics.correlation(self.of(a), self.of(b))

    # ---- all of it moves
    def test_no_channel_is_constant(self):
        still = {c: round(max(self.of(c)) - min(self.of(c)), 4)
                 for c in hv.CHANNELS
                 if max(self.of(c)) - min(self.of(c)) < 0.02}
        self.assertEqual(still, {})

    def test_no_part_of_the_face_rests_for_half_a_second(self):
        parts = {"brows": "brow", "eyes": "eye", "cheeks": "cheek",
                 "nose": "nos", "corners": ("dimple", "mouthFrown",
                                            "nasolabial"),
                 "mouth": ("mouth", "lip", "pucker", "stretch"),
                 "jaw": ("jaw", "chin")}
        for part, names in parts.items():
            mine = [c for c in hv.CHANNELS if c.startswith(names)]
            step = [sum(abs(b["w"][c] - a["w"][c]) for c in mine)
                    for a, b in zip(self.frames, self.frames[1:])]
            calm = min(sum(step[i:i + 12]) for i in range(len(step) - 11))
            self.assertGreater(calm, 0.01, part)
        for name in ("turn", "gaze_deg", "shift"):
            seen = [f[name] for f in self.frames]
            self.assertEqual(len(set(seen)), len(seen), name)

    def test_every_travel_is_human_small(self):
        for c in NEW:
            low, high = TRAVEL_MM[c.split("_")[0]]
            far = self.reach[c] * max(map(abs, self.of(c)))
            self.assertTrue(low <= far <= high, (c, round(far, 2)))
        for c in hv.CHANNELS:
            self.assertLessEqual(max(map(abs, self.of(c))), 1.0, c)
        for f in self.frames:
            for deg in map(math.degrees, f["turn"]):
                self.assertLess(abs(deg), 5.0)

    def test_nothing_pops(self):
        calm = [c for c in hv.CHANNELS if c in NEW
                or c.startswith(("brow", "cheekSquint"))]
        for c in calm:
            v = self.of(c)
            self.assertLess(max(abs(b - a) for a, b in zip(v, v[1:])), 0.25, c)

    def test_left_and_right_are_never_one_curve(self):
        """Not equal, and not one a fixed share of the other either."""
        for a, b in PAIRS:
            l, r = self.of(a), self.of(b)
            k = sum(p * q for p, q in zip(l, r)) / sum(q * q for q in r)
            miss = math.sqrt(sum((p - k * q) ** 2 for p, q in zip(l, r))
                             / sum(p * p for p in l))
            self.assertGreater(miss, 0.03, (a, b))

    # ---- eyes
    def test_blinks_are_full_and_partial(self):
        for t0 in hv.BLINKS:
            self.assertGreater(max(f["w"]["eyeBlink_L"] for f in
                                   self.when(t0, t0 + 0.2)), 0.9)
        self.assertGreaterEqual(len(hv.PARTIAL), 2)
        for t0, deep in hv.PARTIAL:
            v = [hv.lid(t0 - 0.02 + k / 500, 1) for k in range(170)]
            self.assertAlmostEqual(max(v), deep, delta=0.02)
            self.assertTrue(0.2 < max(v) < 0.7)
            top = v.index(max(v))
            self.assertGreater(sum(q > 0.01 for q in v[top:]),
                               1.4 * sum(q > 0.01 for q in v[:top]))
            for full in hv.BLINKS:
                self.assertGreater(abs(full - t0), 0.55)

    def test_a_saccade_is_fast_overshoots_a_little_and_settles(self):
        big = [(p, q, n) for p, q, n in zip(
            self.jumps, self.jumps[1:],
            [j[0] for j in self.jumps[2:]] + [9e9])
            if math.dist(p[1:], q[1:]) > 1.0]
        self.assertGreaterEqual(len(big), 4)
        for p, q, end in big:
            far = math.dist(p[1:], q[1:])

            def along(t):
                g = hv.gaze(t, self.jumps)
                return sum((g[k] - p[k + 1]) * (q[k + 1] - p[k + 1])
                           for k in (0, 1)) / far ** 2
            path = [along(q[0] + k / 1000) for k in range(151)]
            self.assertTrue(1.02 < max(path) < 1.20, max(path))
            self.assertLess(next(k for k, v in enumerate(path) if v > .9), 50)
            if end - q[0] > 0.15:
                self.assertAlmostEqual(path[-1], 1.0, delta=0.08)

    def test_think_pauses_look_away_and_come_back(self):
        """The one exception to the 1.2 degrees, with its own limit."""
        self.assertGreaterEqual(len(hv.THINK), 1)
        spent = 0.0
        for name, (a, b, aim) in hv.THINK.items():
            off = [math.hypot(*f["gaze_deg"]) for f in self.when(a, b)]
            self.assertGreater(max(off), 2.0, name)
            self.assertLess(max(off), hv.THINK_LIMIT_DEG, name)
            self.assertLess(max(math.hypot(*hv.gaze(a + (b - a) * k / 300,
                                                    self.jumps))
                                for k in range(301)), hv.THINK_LIMIT_DEG)
            for t in (a, b):                 # begins and ends on the listener
                self.assertLess(math.hypot(*hv.gaze(t, self.jumps)), 1.2, name)
            self.assertTrue(any(a < end and start < b
                                for start, end in self.pauses()), name)
            self.assertEqual(hv.thinking((a + b) / 2), name)
            spent += b - a
        self.assertLessEqual(hv.THINK_LIMIT_DEG, 5.0)
        self.assertLess(spent, 0.25 * self.take["duration"])
        self.assertIsNone(hv.thinking(3.3))

    def test_the_lid_rides_on_the_vertical_gaze_and_lags(self):
        down, up = [], []
        for a, b, aim in hv.THINK.values():
            ts = [a + k / 1000 for k in range(int((b - a) * 1000))]
            eye = [hv.gaze(t, self.jumps)[1] for t in ts]
            lid = [hv.lid_follow(t, self.jumps) for t in ts]
            (down if aim[1] < 0 else up).append(max(lid, key=abs))
            half_eye = next(k for k, v in enumerate(eye)
                            if abs(v) > 0.5 * abs(aim[1]))
            half_lid = next(k for k, v in enumerate(lid)
                            if abs(v) > 0.5 * max(map(abs, lid)))
            self.assertTrue(10 <= half_lid - half_eye <= 80)
        self.assertTrue(down and up)
        self.assertGreater(min(down), 0.03)          # looking down closes
        self.assertLess(max(up), -0.03)              # looking up opens

    # ---- head and body
    def test_a_nod_brings_the_forehead_forward(self):
        a, b = self.word["stop"]
        before = self.when(a - 0.14, a - 0.06)
        during = self.when(a + 0.08, b)

        def lean(f):                                 # mm at the hairline
            return 1000 * (hv.rotate((0.0, 0.0, 0.19), f["turn"])[1])
        self.assertLess(min(map(lean, during)),
                        statistics.fmean(map(lean, before)) - 1.5)

    def test_the_head_follows_the_eyes_late_and_less(self):
        for a, b, aim in hv.THINK.values():
            ts = [a + k / 200 for k in range(int((b - a) * 200) + 30)]
            yaw = [hv.head_follow(t, self.jumps)[0] for t in ts]
            most = max(yaw, key=abs)
            self.assertGreater(most * aim[0], 0)
            self.assertTrue(0.05 < abs(most / aim[0]) < 0.45, most)
            eye = [hv.gaze(t, self.jumps)[0] for t in ts]
            self.assertGreater(yaw.index(most), next(
                k for k, v in enumerate(eye) if abs(v) > 0.8 * abs(aim[0])))

    def test_the_shoulders_breathe_and_the_nose_with_them(self):
        air = [1000 * f["breath"] for f in self.frames]
        self.assertTrue(2.0 < max(air) - min(air) < 4.5)
        self.assertGreater(min(abs(b - a) for a, b in zip(air, air[1:])), 0)
        starts = [b for _, b in self.pauses()]
        for c in ("nostrilFlare_L", "nostrilFlare_R"):
            v = self.of(c)
            t = self.frames[v.index(max(v))]["t"]
            self.assertTrue(any(s - 0.45 < t < s + 0.06 for s in starts), t)

    # ---- cheeks, nose, corners, jaw, chin
    def test_cheeks_puff_when_a_p_bursts_and_not_for_an_m(self):
        bursts = [s for s in self.take["segments"] if s.phoneme in ("P", "B")]
        self.assertGreaterEqual(len(bursts), 3)
        for s in bursts:
            near = self.when(s.end - 0.045, s.end + 0.06)
            self.assertGreater(max(f["w"]["cheekPuff_L"] for f in near), 0.08)
        for s in self.take["segments"]:
            if s.phoneme == "M":
                self.assertLess(self.mean("cheekPuff_L", self.when(
                    s.start - 0.02, s.end + 0.02)), 0.05)

    def test_the_sneer_is_a_trace_on_guessing(self):
        a, b = self.word["guessing"]
        for c in ("noseSneer_L", "noseSneer_R"):
            v = self.of(c)
            t = self.frames[v.index(max(v))]["t"]
            self.assertTrue(a - 0.05 < t < b + 0.05, (c, t))
            self.assertLess(max(v), 0.35)

    def test_cheeks_and_dimples_go_with_the_smile(self):
        for tag in ("_L", "_R"):
            self.assertGreater(self.together("cheekSquint" + tag,
                                             "mouthSmile" + tag), 0.5)
            self.assertGreater(self.together("dimple" + tag,
                                             "mouthSmile" + tag), 0.5)

    def test_corners_drop_in_the_pauses(self):
        quiet = [f for a, b in self.pauses() for f in self.when(a, b)]
        loud = [f for f in self.frames if f not in quiet]
        for c in ("mouthFrown_L", "mouthFrown_R"):
            self.assertGreater(self.mean(c, quiet), 1.5 * self.mean(c, loud))

    def test_the_chin_rises_to_close_the_lips(self):
        for s in self.take["segments"]:
            if s.viseme == "PP":
                near = self.when(s.start - 0.045, s.end + 0.045)
                shut = max(near, key=lambda f: f["seal"])
                self.assertGreater(shut["w"]["chinRaise"], 0.2)
        wide = max(self.frames, key=lambda f: f["w"]["jawOpen"])
        self.assertLess(wide["w"]["chinRaise"], 0.12)

    def test_the_jaw_sways_both_ways_and_thrusts_on_emphasis(self):
        l, r = self.of("jawLeft"), self.of("jawRight")
        self.assertGreater(min(max(l), max(r)), 0.04)
        self.assertEqual(max(min(a, b) for a, b in zip(l, r)), 0.0)
        stressed = [f for w in ("stop", "check", "move")
                    for f in self.when(*self.word[w])]
        rest = [f for f in self.frames if f not in stressed]
        self.assertGreater(self.mean("jawForward", stressed),
                           1.5 * self.mean("jawForward", rest))


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round3Posed(unittest.TestCase):
    """The frames that pull hardest, on the posed mesh."""

    @classmethod
    def setUpClass(cls):
        cls.rig = hv.build_rig()
        cls.tmp = tempfile.TemporaryDirectory(dir=hc.CACHE)
        frames = hv.performance(hv.take(), 24)
        cls.poses = {c: max(frames, key=lambda f: f["w"][c])["w"] for c in (
            "jawForward", "jawLeft", "noseSneer_L", "mouthLeft")}
        got, _ = hv.pose_meshes(cls.poses, Path(cls.tmp.name))
        cls.mesh = {c: {n: hv.read_mesh(got[c][n]) for n in (
            "body_skin", "teeth_upper", "teeth_lower", "tongue")}
            for c in cls.poses}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_tooth_comes_through_a_lip(self):
        for c, m in self.mesh.items():
            front = hv.lip_front(m["body_skin"], self.rig)
            for name in ("teeth_upper", "teeth_lower", "tongue"):
                self.assertGreater(min(q[1] for q in m[name]["pos"]),
                                   front + 0.0008, (c, name))

    def test_the_lower_incisors_stay_behind_the_upper_ones(self):
        """Where both rows overlap in height, the lower one is further in."""
        for c, m in self.mesh.items():
            up = [q for q in m["teeth_upper"]["pos"] if abs(q[0]) < 0.007]
            lo = [q for q in m["teeth_lower"]["pos"] if abs(q[0]) < 0.007]
            edge = min(q[2] for q in up)
            inside = [q[1] for q in lo if q[2] > edge]
            if inside:
                face = min(q[1] for q in up if q[2] < edge + 0.003)
                self.assertGreater(min(inside), face + 0.0005, c)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round3Teeth(unittest.TestCase):
    """A canine ends in a blunt, thick tip that lines up with its row. The
    round 2 one was a hollow blade cut to a V."""

    @classmethod
    def setUpClass(cls):
        home = Path(hv.build_rig()["home"])
        cls.rows = {j: hv.tooth_shapes(hv.read_mesh(home / f"teeth_{j}.mesh"),
                                       j) for j in ("upper", "lower")}

    def test_canines_are_blunt_wide_and_thick(self):
        for jaw, row in self.rows.items():
            dogs = [t for t in row if t["kind"] == 2]
            self.assertEqual(len(dogs), 2)
            for t in dogs:
                self.assertGreater(t["wide_at_1mm"], 0.55 * t["wide"], jaw)
                self.assertGreater(t["deep_at_1mm"], 1.6, jaw)
                self.assertLess(t["wide_at_1mm"], 0.92 * t["wide"], jaw)
                self.assertGreaterEqual(t["cap_past_ring_mm"], 0.0, jaw)

    def test_canines_do_not_stick_out_of_the_row(self):
        """Between the biting edge in front and the premolar behind, or one
        millimetre past the front. Round 2's lower ones stood 2.2 mm out."""
        def tips(row, kind):
            return [t["tip_mm"] for t in row if t["kind"] == kind]
        for jaw, row in self.rows.items():
            front = statistics.fmean(tips(row, 0))
            for dog, behind in zip(tips(row, 2), tips(row, 3)):
                self.assertLess(dog, front + 1.0, jaw)
                self.assertGreater(dog, min(behind, front) - 0.1, jaw)

    def test_incisors_are_still_blades(self):
        for t in self.rows["upper"]:
            if t["kind"] == 0:
                self.assertGreater(t["wide_at_1mm"], 0.8 * t["wide"])


class Round3Settings(unittest.TestCase):
    """New numbers under new names; the old takes stay what they were."""

    def test_clip3_is_fixed_work_at_the_size_of_clip2(self):
        q, old = hv.QUALITY["clip3"], hv.QUALITY["clip2"]
        self.assertEqual((q["width"], q["height"]), (540, 675))
        self.assertEqual(q["spp"], q["spp_base"])
        self.assertGreaterEqual(q["spp"], old["spp"])
        self.assertGreaterEqual(q["deadline"], 1e9)
        self.assertIs(hv.stage_of("clip3"), hv.ROUND3)
        self.assertIs(hv.stage_of("clip2"), hv.ROUND2)

    def test_round_two_numbers_did_not_move(self):
        o = hv.ROUND2.options
        self.assertEqual((o["edge_hairs"], o["wisps"], o["edge_rag"],
                          o["side_fade"], o["hair_melanin"]),
                         (500, 600, 0.50, 1.0, 2.0))
        self.assertNotIn("crop_side_mm", o)
        self.assertEqual((hv.CLIP2["pore_depth"], hv.CLIP2["relief_shade"],
                          hv.CLIP2["denoise"]), (0.75, 1.7, 0.90))
        self.assertEqual(hv.clean_of("clip2"), {"hair": 1.3, "grain": 0.2})

    def test_clip3_asks_for_more_skin_and_less_hair_at_the_edge(self):
        new, old = hv.CLIP3, hv.CLIP2
        for k in ("pore_depth", "relief_shade", "furrow", "mottle"):
            self.assertGreater(new[k], old[k], k)
        self.assertLess(new["denoise"], old["denoise"])
        new, old = hv.ROUND3.options, hv.ROUND2.options
        self.assertLess(new["edge_hairs"] + new["wisps"],
                        0.6 * (old["edge_hairs"] + old["wisps"]))
        self.assertLess(new["crop_side_mm"], hc.LOOK["crop_side_mm"])
        self.assertGreater(new["side_fade"], old["side_fade"])
        self.assertLess(new["side_fade"], 1 / 0.7)       # density stays > 0
        self.assertTrue(hv.clean_of("clip3")["stray"])


@unittest.skipUnless(hd.find(), "OIDN is not unpacked on this disk")
class Round3Denoise(unittest.TestCase):
    """One strand hit in eight samples is not a dark spot on the skin."""
    W, H = 96, 64

    def picture(self):
        """Even skin with stray strand hits on the left, solid hair right."""
        rnd = random.Random(9)
        skin, hair = 0.55, 0.06
        noisy, own, aov = (array.array("f") for _ in range(3))
        self.hits = []
        for y in range(self.H):
            for x in range(self.W):
                share = 1.0 if x >= 72 else (
                    0.125 if x < 60 and rnd.random() < 0.04 else 0.0)
                if 0 < share < 1:
                    self.hits.append(y * self.W + x)
                v = skin * (1 - share) + hair * share
                noisy.extend(v * rnd.gammavariate(40, 1 / 40)
                             for _ in range(3))
                own.extend((v, v, v))
                aov.extend([0.6 * (1 - share) + share * c
                            for c in hd.HAIR_COLOUR])
                aov.extend((0, -1, 0, 1, share))
        return noisy, own, aov

    def dots(self, **options):
        """How dark the stray hits are against the skin round them, and the
        middle of the hair."""
        noisy, own, aov = self.picture()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for ext, data in (("raw", noisy), ("hdr", own), ("aov", aov)):
                (d / f"0000.{ext}").write_bytes(data.tobytes())
            oidn = hd.Oidn(hd.find())
            hd.clean(oidn, d, ["0000"], self.W, self.H, d / "o", hair=1.3,
                     grain=0.1, **options)
            oidn.close()
            got = hd.floats(d / "o/0000.hdr")[1::3]
        clear = [i for y in range(4, 60) for i in range(
            y * self.W + 4, y * self.W + 56)]
        skin = statistics.median(got[i] for i in clear)
        inner = [i for i in self.hits if i in set(clear)]
        return (statistics.fmean(1 - got[i] / skin for i in inner),
                got[32 * self.W + 88])

    def test_stray_hits_leave_no_dots_and_hair_stays_hair(self):
        old, _ = self.dots()
        new, hair = self.dots(stray=True)
        self.assertGreater(old, 0.03)                 # what round 2 showed
        self.assertLess(new, 0.35 * old)
        self.assertAlmostEqual(hair, 0.06, delta=0.01)


class Round3Settle(unittest.TestCase):
    def test_a_stray_hit_at_the_edge_looks_at_a_pixel_it_touches(self):
        """In memory the next pixel after a row's last is on the other side of
        the picture."""
        w = h = 9
        aov = array.array("f")
        for y in range(h):
            for x in range(w):               # the direction names its pixel
                aov.extend((0.5, 0.4, 0.3, x, y, 1.0, 1.0, 0.0))
        hits = ((0, 4), (w - 2, 6), (w - 1, 6))
        for x, y in hits:
            aov[(y * w + x) * hd.AOV + 7] = 0.12
        hd.settle(aov, w, h)
        for x, y in hits:
            a = (y * w + x) * hd.AOV + 3
            self.assertEqual(math.dist(aov[a:a + 2], (x, y)), 1.0, (x, y))


# ------------------------------------------------------------------ round 4
class Round4Settings(unittest.TestCase):
    """The fourth take under its own names, the third left as it was."""

    def test_clip4_is_fixed_work_and_larger(self):
        q = hv.QUALITY["clip4"]
        self.assertEqual((q["width"], q["height"]), (720, 900))
        self.assertEqual(q["spp"], q["spp_base"])
        self.assertGreaterEqual(q["deadline"], 1e9)
        self.assertIs(hv.stage_of("clip4"), hv.ROUND4)
        self.assertEqual(q["life"], 1)
        # relief is faded by the size of a pixel on the face: keep them in step
        cam = hv.ROUND4.camera
        self.assertEqual(cam, hv.ROUND3.camera)
        self.assertLess(hv.CLIP4["px_mm"], 0.49)

    def test_round_three_numbers_did_not_move(self):
        q = hv.QUALITY["clip3"]
        self.assertEqual((q["width"], q["height"], q["spp"]), (540, 675, 10))
        self.assertNotIn("life", q)
        self.assertEqual(q["clean"], {"hair": 1.3, "grain": 0.12,
                                      "stray": True})
        o = hv.ROUND3.options
        self.assertEqual((o["edge_hairs"], o["wisps"], o["edge_rag"],
                          o["side_fade"], o["hair_melanin"], o["scalp_soft"]),
                         (220, 120, 0.34, 1.25, 1.7, 0.72))
        self.assertEqual((hv.CLIP3["pore_depth"], hv.CLIP3["relief_shade"],
                          hv.CLIP3["denoise"]), (1.05, 2.5, 0.80))
        self.assertEqual(hv.ROUND3.row, "")

    def test_the_kernel_reads_every_new_setting_and_defaults_to_off(self):
        """A name nobody reads would be a look that never happens. What only
        round 4 asks for must do nothing where it is not asked for."""
        code = "\n".join(p.read_text() for p in o56.kernel_sources())
        new = {k for k, v in hv.ROUND4.options.items()
               if hv.ROUND3.options.get(k) != v}
        new |= {k for k, v in hv.CLIP4.items() if hv.CLIP3.get(k) != v}
        self.assertGreater(len(new), 50)
        for k in sorted(new):
            self.assertRegex(code, rf'c[fv]\("{k}"', k)
        for k in ("lines4", "px_mm", "meso4", "oil_t", "peach", "ear_warm",
                  "lid_fold", "neck4", "lip_grad", "lip_wet", "iris_caustic",
                  "veins", "meniscus", "tear_ripple", "tooth_shade",
                  "mouth_fill", "mouth_wet", "root_tip", "recede",
                  "lock_spread", "brow_tuft", "loose_hairs"):
            self.assertRegex(code, rf'cf\("{k}", 0\)', k)
            self.assertNotIn(k, {**hv.ROUND3.options, **hv.CLIP3})


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round5Settings(unittest.TestCase):
    """Combined facial+portrait loop: deformation-driven colour, identity."""

    def test_clip5_deform_colour_and_identity(self):
        q = hv.QUALITY["clip5"]
        self.assertIs(hv.stage_of("clip5"), hv.ROUND5)
        self.assertEqual(q["life"], 2)
        self.assertEqual(hv.CLIP5["deform_color"], 1.0)
        self.assertLess(hv.CLIP5["blush"], hv.CLIP4["blush"])
        self.assertGreater(hv.ROUND5.options["hair_melanin"],
                           hv.ROUND4.options["hair_melanin"])
        code = "\n".join(p.read_text() for p in o56.kernel_sources())
        self.assertRegex(code, r'cf\("deform_color", 0\)')
        self.assertIn("tri_stretch", code)
        self.assertNotIn("deform_color", hv.CLIP4)


class Round4Light(Round2Light):
    """The window still stands in both eyes, off the pupil and under the lid."""

    @classmethod
    def setUpClass(cls):
        cls.rig, cls.stage = hv.build_rig(), hv.stage_of("clip4")


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round4Acting(Round3Acting):
    """All that round 3 promised of a take, asked of this one by inheritance,
    and what follows a movement on top."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old, cls.plain = cls.frames, cls.jumps
        cls.frames = hv.performance(cls.take, 24, life=1)
        cls.jumps = hv.corrected(cls.plain)
        cls.spans = hv.phrases(cls.take)

    def test_same_take_twice_is_the_same_performance(self):
        self.assertEqual(self.frames, hv.performance(hv.take(), 24, life=1))

    def test_round_three_acting_is_still_there_to_compare(self):
        self.assertFalse(any("folds" in f for f in self.old))
        self.assertTrue(all("folds" in f for f in self.frames))
        self.assertNotEqual([f["w"] for f in self.old],
                            [f["w"] for f in self.frames])

    def test_gaze_never_leaves_the_lens_by_more_than_a_saccade(self):
        off = [math.hypot(*f["gaze_deg"]) for f in self.frames
               if not hv.thinking(f["t"])]
        self.assertLess(max(off), 1.2)

    def test_every_bilabial_gets_a_sealed_frame(self):
        for s in self.take["segments"]:
            if s.viseme == "PP":
                near = self.when(s.start - 0.045, s.end + 0.045)
                shut = max(near, key=lambda f: f["seal"])
                self.assertGreaterEqual(shut["seal"], 0.98)
                self.assertGreaterEqual(shut["w"]["lipSeal"], 0.98)
                self.assertLess(shut["w"]["upperUp"], 0.05)

    def test_a_saccade_is_fast_overshoots_a_little_and_settles(self):
        """Here a wide one misses by a few per cent and a second, small jump
        within a fifth of a second puts it right."""
        wide = [(p, q) for p, q in zip(self.plain, self.plain[1:])
                if math.dist(p[1:], q[1:]) > 1.0]
        fixed = 0
        for p, q in wide:
            far = math.dist(p[1:], q[1:])
            n = next(k for k, j in enumerate(self.jumps) if j[0] == q[0])
            miss = math.dist(self.jumps[n][1:], q[1:]) / far
            if miss:
                fixed += 1
                self.assertTrue(0.03 < miss < 0.10, miss)
                after = self.jumps[n + 1]
                self.assertEqual(after[1:], q[1:])
                self.assertTrue(0.08 < after[0] - q[0] < 0.20)
            at = [math.dist(hv.gaze(q[0] + k / 1000, self.jumps), p[1:]) / far
                  for k in range(60)]
            self.assertLess(next(k for k, v in enumerate(at) if v > 0.85), 50)
            self.assertLess(max(at), 1.25)
        self.assertGreaterEqual(fixed, 3)
        times = [j[0] for j in self.jumps]
        self.assertEqual(times, sorted(times))

    def test_one_side_leads_the_smile(self):
        """The right corner makes the left one's movements two frames late."""
        def moves(c, frames):
            v = [f["w"][c] for f in frames]
            return [b - a for a, b in zip(v, v[1:])]

        def lag(frames):
            l, r = (moves("mouthSmile" + s, frames) for s in ("_L", "_R"))
            return max(range(5), key=lambda d: statistics.correlation(
                l[:len(l) - d], r[d:]))
        self.assertEqual(lag(self.old), 0)
        self.assertIn(lag(self.frames), (1, 2))

    def test_flesh_swings_once_and_settles(self):
        """The spring on a sudden step: behind, past it, then at rest."""
        off = [hv.settle_lag(lambda s: float(s > 0), t / 1000)
               for t in range(1, 600)]
        self.assertLess(min(off), -0.8)                          # it is late
        self.assertTrue(0.15 < max(off) < 0.50, max(off))        # swings past
        self.assertLess(max(map(abs, off[400:])), 0.03)          # and stops
        moved = max(abs(a["w"]["jawOpen"] - b["w"]["jawOpen"])
                    for a, b in zip(self.old, self.frames))
        self.assertTrue(0.005 < moved < 0.05, moved)

    def test_a_hard_blink_squeezes_one_eye_more(self):
        self.assertGreater(max(hv.HARD) - min(hv.HARD), 0.2)
        t0 = hv.BLINKS[hv.HARD.index(max(hv.HARD))]
        near = [(a, b) for a, b in zip(self.old, self.frames)
                if t0 + 0.05 <= a["t"] <= t0 + 0.25]
        for c in ("eyeSquint", "cheekSquint", "browDown"):
            l, r = (max(b["w"][c + s] - a["w"][c + s] for a, b in near)
                    for s in ("_L", "_R"))
            self.assertGreater(l, 0.05, c)
            self.assertGreater(l, 1.25 * r, c)

    def test_a_brow_gives_the_stressed_word_away(self):
        """Within a quarter of a second before the word, on one side more."""
        seen = 0
        for word, s, _ in self.take["words"]:
            if word not in hv.STRESS or s < 0.25:
                continue
            up = [max(b["w"]["browOuterUp" + side] - a["w"]["browOuterUp" + side]
                      for a, b in zip(self.old, self.frames)
                      if s - 0.26 <= a["t"] <= s - 0.08)
                  for side in ("_L", "_R")]
            seen += max(up) > 0.05 and max(up) > 1.5 * abs(min(up))
        self.assertGreaterEqual(seen, 4)

    def test_the_head_never_repeats_itself(self):
        """No shift in time lays the added motion over itself."""
        for seed, rate in ((1, 1.3), (3, 1.1), (5, 0.9)):
            v = [hv.wander(k / 24, seed, rate) for k in range(24 * 60)]
            self.assertGreater(statistics.pstdev(v), 0.25)
            self.assertLessEqual(max(map(abs, v)), 1.0)
            for d in range(48, 24 * 30, 6):
                self.assertLess(statistics.correlation(v[:-d], v[d:]), 0.6)
        for k in range(3):
            d = [math.degrees(b["turn"][k] - a["turn"][k])
                 for a, b in zip(self.old, self.frames)]
            self.assertTrue(0.15 < max(map(abs, d)) < 0.8, (k, d))

    def test_a_deeper_breath_opens_the_nose_further(self):
        more = [(hv.inhale(a["t"], self.spans) * hv.lungs(
            a["t"] + 0.14, self.spans),
            b["w"]["nostrilFlare_L"] - a["w"]["nostrilFlare_L"])
            for a, b in zip(self.old, self.frames)]
        self.assertGreater(statistics.correlation(*map(list, zip(*more))), 0.8)

    def test_he_wets_his_lips_in_the_longest_pause(self):
        a, b = hv.wet_window(self.take, self.spans)
        self.assertGreater(b - a, 0.25)
        self.assertTrue(any(p[1] < a and b < q[0] for p, q in zip(
            self.spans, self.spans[1:])))
        for s in self.take["segments"]:                 # never over a sound
            self.assertTrue(s.end <= a or s.start >= b, s)
        mid = min(self.frames, key=lambda f: abs(f["t"] - (a + b) / 2))["w"]
        self.assertGreater(mid["lipSeal"], 0.95)
        self.assertGreater(mid["mouthRollUpper"], 0.2)
        was = self.old[self.frames.index(next(
            f for f in self.frames if f["w"] is mid))]["w"]
        self.assertGreater(mid["mouthRollLower"], was["mouthRollLower"] + 0.1)
        self.assertGreater(max(f["w"]["tongueBack"] for f in self.when(a, b)),
                           0.2)
        self.assertIsNone(hv.wet_window({"duration": 3.0}, [
            (0.0, 1.0, "ask"), (1.2, 2.8, "cheer")]))    # no time, no wetting

    def test_folds_follow_their_muscles(self):
        rows = list(zip(*(f["folds"] for f in self.frames)))
        self.assertEqual(len(rows), len(hv.FOLDS))
        for name, v in zip(hv.FOLDS, rows):
            self.assertGreaterEqual(min(v), 0.0, name)
            self.assertLessEqual(max(v), 1.0, name)
            self.assertGreater(max(v) - min(v), 0.25, name)
        rest = dict.fromkeys(hv.CHANNELS, 0.0)
        for c, name in (("browOuterUp_L", "forehead"), ("browDown_L", "frown"),
                        ("cheekSquint_L", "crow_L"),
                        ("mouthSmile_R", "nasolabial_R"),
                        ("chinRaise", "chin"), ("eyeSquint_R", "under_eye")):
            k = hv.FOLDS.index(name)
            self.assertGreater(hv.folds({**rest, c: 0.6})[k],
                               hv.folds(rest)[k] + 0.1, name)

    def test_the_kernel_gets_the_folds_behind_the_channels(self):
        rig, f = hv.build_rig(), self.frames[40]
        long = hv.frame_line("frame", Path("x"), 1, rig, f, hv.ROUND4).split()
        bare = {k: v for k, v in f.items() if k != "folds"}
        short = hv.frame_line("frame", Path("x"), 1, rig, bare,
                              hv.ROUND4).split()
        self.assertEqual(long[:len(short)], short)
        self.assertEqual([float(v) for v in long[len(short):]],
                         [float(f"{v:.8g}") for v in f["folds"]])


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round4Posed(unittest.TestCase):
    """The mouth of this take on the posed mesh, with its own teeth."""

    @classmethod
    def setUpClass(cls):
        cls.rig, cls.take = hv.build_rig(), hv.take()
        cls.frames = hv.performance(cls.take, 24, life=1)
        cls.tmp = tempfile.TemporaryDirectory(dir=hc.CACHE)
        cls.poses = {c: max(cls.frames, key=lambda f: f["w"][c])["w"] for c in (
            "jawForward", "jawOpen", "noseSneer_L", "mouthLeft")}
        a, b = hv.wet_window(cls.take, hv.phrases(cls.take))
        cls.poses["wet"] = min(cls.frames, key=lambda f: abs(
            f["t"] - (a + b) / 2))["w"]
        got, _ = hv.pose_meshes(cls.poses, Path(cls.tmp.name),
                                stage=hv.ROUND4)
        cls.mesh = {c: {n: hv.read_mesh(got[c][n]) for n in (
            "body_skin", "teeth_upper", "teeth_lower", "tongue")}
            for c in cls.poses}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_bilabial_still_seals(self):
        with tempfile.TemporaryDirectory(dir=hc.CACHE) as d:
            rows = hv.seals(self.take, self.frames, self.rig, Path(d, "seal"))
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertLessEqual(r["widest_gap_mm"], 0.05, r)
            self.assertGreater(r["widest_gap_mm"], -2.5, r)

    def test_wetted_lips_are_shut(self):
        gap = hv.lip_gap(self.mesh["wet"]["body_skin"], self.rig)
        self.assertLessEqual(gap["max_mm"], 0.05)

    def test_no_tooth_comes_through_a_lip(self):
        for c, m in self.mesh.items():
            front = hv.lip_front(m["body_skin"], self.rig)
            for name in ("teeth_upper", "teeth_lower", "tongue"):
                self.assertGreater(min(q[1] for q in m[name]["pos"]),
                                   front + 0.0008, (c, name))

    def test_the_lower_incisors_stay_behind_the_upper_ones(self):
        for c, m in self.mesh.items():
            up = [q for q in m["teeth_upper"]["pos"] if abs(q[0]) < 0.007]
            lo = [q for q in m["teeth_lower"]["pos"] if abs(q[0]) < 0.007]
            edge = min(q[2] for q in up)
            inside = [q[1] for q in lo if q[2] > edge]
            if inside:
                face = min(q[1] for q in up if q[2] < edge + 0.003)
                self.assertGreater(min(inside), face + 0.0005, c)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round4Teeth(Round3Teeth):
    """The same standards for canines and blades, and no two teeth alike."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        home = Path(hv.build_rig()["home"])
        cls.even = cls.rows
        cls.mesh = {j: hv.read_mesh(home / f"teeth_{j}4.mesh")
                    for j in ("upper", "lower")}
        cls.rows = {j: hv.tooth_shapes(m, j) for j, m in cls.mesh.items()}

    def test_teeth_are_separate_bodies(self):
        for m in self.mesh.values():
            self.assertEqual(hv.bodies(m), 14)

    def test_a_tooth_is_not_the_mirror_of_its_twin(self):
        """Left against right of every pair: round 4 differs more than the
        even row did, in width and in how far the edge comes down."""
        def odd(row, what):
            pairs = [[t[what] for t in row if t["kind"] == k]
                     for k in range(4)]
            return statistics.fmean(abs(a - b) for a, b in pairs)
        up, even = self.rows["upper"], self.even["upper"]
        self.assertGreater(odd(up, "tip_mm"), odd(even, "tip_mm"))
        self.assertTrue(0.05 < odd(up, "wide") < 0.8, odd(up, "wide"))
        self.assertGreater(odd(up, "wide"), odd(even, "wide"))
        side = statistics.fmean(t["tip_mm"] for t in up if t["kind"] == 1)
        front = statistics.fmean(t["tip_mm"] for t in up if t["kind"] == 0)
        self.assertGreater(front - side, 0.2)      # laterals are shorter

    def test_neighbours_differ_in_shade(self):
        for m in self.mesh.values():
            n = m["nv"] // 14
            tint = [m["attr"][4 * k * n + 1] for k in range(14)]
            self.assertGreater(max(tint) - min(tint), 0.08)
            self.assertLess(max(map(abs, tint)), 0.35)
            self.assertEqual(len({round(t, 5) for t in tint}), 14)

    def test_no_gap_opens_between_front_teeth(self):
        """Uneven, not gappy: neighbours come within half a millimetre (the
        even row: a third). A pixel is 0.37 mm."""
        n = hv.TOOTH_ROUND * hv.TOOTH_RINGS + 2
        p = self.mesh["upper"]["pos"]
        for k in range(4, 9):
            a, b = p[k * n:(k + 1) * n], p[(k + 1) * n:(k + 2) * n]
            near = min(math.dist(q, r) for q in a[::2] for r in b)
            self.assertLess(1000 * near, 0.5, k)

    def test_character_is_small_and_always_the_same(self):
        for jaw in ("upper", "lower"):
            for i in range(14):
                kind = 6 - i if i < 7 else i - 7
                c = hv.character(jaw, i, kind)
                self.assertEqual(c, hv.character(jaw, i, kind))
                self.assertTrue(0.9 < c["wide"] <= 1.0)
                self.assertLess(abs(math.degrees(c["turn"])), 7)
                self.assertLess(abs(c["out"]), 0.0003)
                self.assertTrue(0 <= c["worn"] < 0.0012)


@unittest.skipUnless(READY, "FaceKit and the voice line are not on this disk")
class Round4Kernel(KernelCase):
    """Skin, eyes and hair as numbers, against round 3's settings."""

    def look(self, quality):
        return {k: v for k, v in {**hv.stage_of(quality).options,
                                  **hv.QUALITY[quality]["look"]}.items()
                if isinstance(v, (int, float, tuple))}

    def test_a_fold_deepens_with_its_muscle_and_only_there(self):
        rows = self.probe("lines4", **self.look("clip4"))
        self.assertEqual(len(rows), len(hv.FOLDS) + 1)
        for name, (rest, pulled) in zip(hv.FOLDS, rows):
            self.assertGreater(pulled, 1.8 * rest, name)
            self.assertTrue(3 < pulled < 120, (name, pulled))      # um
        self.assertAlmostEqual(*rows[-1], delta=0.1)      # no fold, no change
        for rest, pulled in self.probe("lines4", **self.look("clip3")):
            self.assertEqual((rest, pulled), (0.0, 0.0))

    def test_more_skin_and_a_smaller_share_of_sand(self):
        """Steps over 0.1 mm are sand at this size, steps over 1 mm are skin.
        Cheek, then forehead. The fade by pixel size works on the forehead,
        whose net is finer; on the cheek it is the larger net that counts."""
        new, old, full = (self.probe("sand", **look) for look in (
            self.look("clip4"), self.look("clip3"),
            {**self.look("clip4"), "px_mm": 0}))
        for (sand, skin), (sand0, skin0) in zip(new, old):
            self.assertLess(sand / skin, 0.95 * sand0 / skin0)
            self.assertGreater(skin, skin0)
        self.assertLess(new[1][0], 0.9 * full[1][0])
        self.assertGreater(new[1][1], 0.85 * full[1][1])

    def test_the_white_of_the_eye_is_pinker_in_the_corner(self):
        new = self.probe("sclera", **self.look("clip4"))[0]
        old = self.probe("sclera", **self.look("clip3"))[0]
        self.assertGreater(new[1], new[0] + 0.05)     # corner over iris side
        self.assertGreater(new[1] - new[0], 1.3 * (old[1] - old[0]))
        self.assertLess(new[1], 1.2)                  # not a sore eye

    def test_the_iris_is_lighter_and_keeps_its_ring(self):
        new = self.probe("iris", **self.look("clip4"))[0]
        old = self.probe("iris", **self.look("clip3"))[0]
        self.assertTrue(1.2 * old[0] < new[0] < 2.5 * old[0], (new, old))
        self.assertLess(new[1], 0.45 * new[0])
        self.assertGreater(new[2], old[2])            # more fibre

    def test_the_window_is_softer_and_as_bright(self):
        new, old = (self.probe("pane", boxhot=0, **{
            k: self.look(q)[k] for k in ("boxsoft", "boxpane")})[0]
            for q in ("clip4", "clip3"))
        self.assertGreater(hv.ROUND4.options["boxsoft"],
                           2 * hv.ROUND3.options["boxsoft"])
        self.assertLess(new[2], old[2] * 1.02)
        self.assertGreater(new[2], 0.75 * old[2])

    def test_hairline_is_ragged_with_more_fine_hairs(self):
        new, old = (hv.hairline_stats(self.strands(q, q))
                    for q in ("clip4", "clip3"))
        self.assertTrue(0.8 < new["rough_mm"] < 5, new)
        self.assertTrue(5 < new["ramp_mm"] < 20, new)
        self.assertLess(new["fallen_share"], 0.05)
        self.assertGreater(new["fine_hairs"], old["fine_hairs"])

    def test_the_corners_thin_out_and_his_left_one_more(self):
        """Roots of the crop over each temple. They get fewer; the lowest of
        them stays where it was, so this is thinning, not a higher line."""
        def roots(name, **look):
            first = {s[1]: s for s in reversed(self.strands(
                name, "clip4", edge_hairs=0, wisps=0, loose_hairs=0, **look))
                if s[0] == 0}.values()
            return [sum(0.032 < side * s[2] < 0.048 and s[3] < -0.05
                        for s in first) for side in (1, -1)]
        full, thin = roots("full", recede=0), roots("thin")
        lost = [1 - b / a for a, b in zip(full, thin)]
        self.assertGreater(min(lost), 0.02)
        self.assertGreater(lost[0], 1.3 * lost[1])
        self.assertLess(max(lost), 0.5)

    def test_brows_are_single_hairs_and_lashes_taper(self):
        brow, lash = {}, {}
        for s in self.strands("brows", "clip4"):
            for kind, pool in ((BROW, brow), (LASH, lash)):
                if s[0] == kind:
                    pool.setdefault(s[1], []).append(s)
        self.assertTrue(700 < len(brow) <= 2 * 1150, len(brow))
        self.assertGreater(len(lash), 250)
        way = [math.atan2(h[-1][7] - h[0][4], abs(h[-1][5]) - abs(h[0][2]))
               for h in brow.values()]
        self.assertGreater(statistics.pstdev(way), 0.25)     # not one comb
        thin = [h[-1][9] / h[0][8] for h in lash.values()]
        self.assertLess(statistics.median(thin), 0.6)


BROW = 1                                            # the kernel's K_BROW


if __name__ == "__main__":
    unittest.main()
