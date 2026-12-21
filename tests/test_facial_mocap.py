import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from software_factory import facial_mocap as fm
from software_factory import lipsync


class TestFacialMocap(unittest.TestCase):
    def test_morph_contract_67(self):
        self.assertEqual(len(fm.ARKIT_52), 52)
        self.assertEqual(len(fm.MORPH_67), 67)
        self.assertIn("tongueOut", fm.ARKIT_52)
        self.assertIn("viseme_PP", fm.MORPH_67)
        frame = fm.MocapFrame(t=0.0, blendshapes={"jawOpen": 0.5})
        self.assertEqual(len(frame.morph_weights()), 67)

    def test_mediapipe_categories_parse(self):
        raw = [{"t": 0.0, "categories": [
            {"categoryName": "jawOpen", "score": 0.8},
            {"categoryName": "_neutral", "score": 0.1},
            {"categoryName": "tongueOut", "score": 0.6}]}]
        take = fm.parse_frames(raw)
        self.assertAlmostEqual(take.frames[0].blendshapes["jawOpen"], 0.8)
        self.assertAlmostEqual(take.frames[0].blendshapes["tongueOut"], 0.6)

    def test_landmark_estimate_jaw_blink_no_tongue(self):
        neutral = {
            "mouth_left": (0.40, 0.60), "mouth_right": (0.60, 0.60),
            "lip_upper": (0.50, 0.595), "lip_lower": (0.50, 0.605),
            "lip_upper_outer": (0.50, 0.58), "lip_lower_outer": (0.50, 0.62),
            "eye_l_inner": (0.44, 0.40), "eye_l_outer": (0.36, 0.40),
            "eye_l_top": (0.40, 0.385), "eye_l_bottom": (0.40, 0.415),
            "eye_r_inner": (0.56, 0.40), "eye_r_outer": (0.64, 0.40),
            "eye_r_top": (0.60, 0.385), "eye_r_bottom": (0.60, 0.415),
            "brow_l_inner": (0.44, 0.34), "brow_l_outer": (0.36, 0.34),
            "brow_r_inner": (0.56, 0.34), "brow_r_outer": (0.64, 0.34),
            "nose_tip": (0.50, 0.50), "nose_l": (0.47, 0.52),
            "nose_r": (0.53, 0.52), "cheek_l": (0.35, 0.55),
            "cheek_r": (0.65, 0.55), "chin": (0.50, 0.75),
            "forehead": (0.50, 0.20), "iris_l": (0.40, 0.40),
            "iris_r": (0.60, 0.40)}
        scream = dict(neutral)
        scream["lip_lower"] = (0.50, 0.72)
        scream["eye_l_top"] = scream["eye_l_bottom"] = (0.40, 0.40)
        bs = fm.estimate_from_landmarks(scream, neutral)
        self.assertGreater(bs["jawOpen"], 0.7)
        self.assertGreater(bs["eyeBlinkLeft"], 0.8)
        self.assertEqual(bs["tongueOut"], 0.0)  # honest: unobservable

    def test_calibration_removes_identity_neutral(self):
        take = fm.synth_performer()
        fm.process(take, exaggeration=1.15)
        early = take.frames[10].blendshapes  # neutral beat, identity only
        self.assertLess(early["mouthSmileLeft"], 0.05)
        peak = lambda name: max(f.blendshapes[name] for f in take.frames)
        self.assertGreater(peak("jawOpen"), 0.85)      # scream survives
        self.assertGreater(peak("tongueOut"), 0.85)    # tongue extreme
        self.assertGreater(peak("mouthSmileLeft"), 0.7)
        self.assertGreater(peak("eyeBlinkLeft"), 0.6)  # wink

    def test_smoothing_reduces_jitter_keeps_peak(self):
        raw = fm.synth_performer(jitter=0.05)
        before = [f.blendshapes["jawOpen"] for f in raw.frames[:25]]
        jitter_before = sum(abs(b - a) for a, b in zip(before, before[1:]))
        fm.process(raw)
        after = [f.blendshapes["jawOpen"] for f in raw.frames[:25]]
        jitter_after = sum(abs(b - a) for a, b in zip(after, after[1:]))
        self.assertLess(jitter_after, jitter_before)
        self.assertGreater(max(f.blendshapes["jawOpen"]
                               for f in raw.frames), 0.8)

    def test_low_confidence_holds_pose(self):
        raw = [{"t": i / 30, "blendshapes": {"jawOpen": 0.0},
                "confidence": 1.0} for i in range(5)]
        raw += [{"t": i / 30, "blendshapes": {"jawOpen": 0.8},
                 "confidence": 1.0} for i in range(5, 25)]
        raw.append({"t": 25 / 30, "blendshapes": {"jawOpen": 0.0},
                    "confidence": 0.1})
        take = fm.process(fm.parse_frames(raw), neutral_frames=5)
        self.assertGreater(take.frames[-1].blendshapes["jawOpen"], 0.5)
        self.assertIn("held", take.frames[-1].source)

    def test_viseme_derivation_and_lipsync_fusion(self):
        bs = {name: 0.0 for name in fm.ARKIT_52}
        bs.update({"mouthClose": 1.0, "mouthPressLeft": 0.55,
                   "mouthPressRight": 0.55, "jawOpen": 0.03})
        vis = fm.derive_visemes(bs)
        self.assertEqual(max(vis, key=vis.get), "PP")
        self.assertAlmostEqual(sum(vis.values()), 1.0, places=6)
        # Fusion: lipsync closure seals even if mocap mouth is open.
        take = fm.synth_performer(duration=2.2)
        curve = lipsync.lipsync(lipsync.synth_phrase(),
                                transcript="mama see fish")
        fm.process(take, lipsync_curve=curve)
        sealed = [f for f in take.frames
                  if f.visemes.get("PP", 0) > 0.5]
        self.assertTrue(sealed)
        self.assertGreater(max(f.blendshapes["mouthClose"]
                               for f in sealed), 0.8)

    def test_exports_round_trip(self):
        take = fm.process(fm.synth_performer(duration=1.0))
        data = json.loads(take.to_json())
        self.assertEqual(data["format"], "rattle-facial-mocap/1")
        self.assertEqual(len(data["morphs"]), 67)
        self.assertEqual(len(data["frames"][0]["weights"]), 67)
        csv_text = take.to_csv()
        self.assertIn("viseme_PP", csv_text.splitlines()[0])
        script = fm.blender_script(take)
        self.assertIn("keyframe_insert", script)
        compile(script, "blender_mocap.py", "exec")
        self.assertIn("MocapTake", fm.rust_snippet())
        self.assertIn("MediaPipe", fm.editor_spec()["capture"])

    def test_gaze_derivation(self):
        gaze = fm.derive_gaze({"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8,
                               "eyeLookUpLeft": 0.5, "eyeLookUpRight": 0.5})
        self.assertGreater(gaze["x"], 0.5)
        self.assertGreater(gaze["y"], 0.3)


if __name__ == "__main__":
    unittest.main()
