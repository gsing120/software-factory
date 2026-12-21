import math
import tempfile
import unittest
from pathlib import Path

from software_factory import tone_rhythm as tr
from software_factory.lipsync import Audio, synth_vowel, write_wav


class ScriptMode(unittest.TestCase):
    def test_rhythmic_beats_flat(self):
        d = tr.demo()
        self.assertGreater(d["rhythmic"]["score"], d["flat"]["score"])
        self.assertIn(d["rhythmic"]["band"],
                      ("good_rhythmic", "better_tone_rhythm", "perfect"))

    def test_beat_marks(self):
        beats = tr.split_beats("Stop. // Hit *this* word / then land it.")
        pauses = [b.pause_after_s for b in beats]
        self.assertIn(0.8, pauses)
        self.assertIn(0.35, pauses)
        self.assertTrue(any("this" in b.emphasis for b in beats))

    def test_run_on_and_flat_fixes(self):
        long_line = " ".join(["word"] * 40) + "."
        r = tr.score_script(long_line, "ugc", 60)
        self.assertTrue(any("28 words" in f for f in r["fixes"]))
        self.assertEqual(r["gate"], "rewrite before recording")

    def test_pace_fit_long_script(self):
        script = ". ".join([" ".join(["word"] * 12)] * 10) + "."
        r = tr.score_script(script, "ugc", 20)
        self.assertTrue(any("runs long" in f for f in r["fixes"]))

    def test_empty(self):
        self.assertEqual(tr.score_script("")["score"], 0.0)

    def test_interview_profile_slower(self):
        self.assertLess(tr.PROFILES["interview"]["wpm"],
                        tr.PROFILES["ugc"]["wpm"])
        self.assertTrue(tr.delivery_direction("interview"))


def _take(sr=16000, contour=True, pauses=True, seconds=6.0):
    """Synthetic take: vowel bursts, optional pitch/energy contour."""
    samples: list[float] = []
    t = 0.0
    i = 0
    while t < seconds:
        dur = 0.45 if i % 3 else 0.8
        f0 = (110 + 55 * math.sin(i * 1.7)) if contour else 120.0
        amp = (0.55 if i % 3 == 0 else 0.28) if contour else 0.4
        seg = synth_vowel(sr, dur, f0, [500, 1500, 2500])
        raw = seg.samples if hasattr(seg, "samples") else seg
        samples += [s * amp / 0.5 for s in raw]
        t += dur
        if pauses:
            gap = 0.5 if i % 3 == 2 else 0.3
            samples += [0.0] * int(sr * gap)
            t += gap
        i += 1
    return Audio(sr, samples)


class AudioMode(unittest.TestCase):
    def _score(self, audio, transcript=None, profile="ugc"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "take.wav"
            write_wav(p, audio)
            return tr.score_audio(p, transcript, profile)

    def test_contour_beats_flat(self):
        lively = self._score(_take(contour=True, pauses=True),
                             " ".join(["word"] * 18))
        flat = self._score(_take(contour=False, pauses=False),
                           " ".join(["word"] * 18))
        self.assertGreater(lively["score"], flat["score"])
        self.assertGreater(
            lively["dimensions"]["pitch_range_semitones"],
            flat["dimensions"]["pitch_range_semitones"])

    def test_rushing_caps_band(self):
        # 60 words claimed over ~4s of speech = rushing, band capped.
        r = self._score(_take(seconds=4.0), " ".join(["word"] * 90))
        self.assertLessEqual(r["score"], 34.0)
        self.assertEqual(r["band"], "bad_rushing")
        self.assertTrue(any("rushing" in f for f in r["fixes"]))

    def test_no_transcript_estimate_labelled(self):
        r = self._score(_take())
        self.assertIn("estimate", r["pace_basis"])
        self.assertIn("honesty", r)

    def test_band_labels_cover_scale(self):
        labels = [tr._band(s)[1] for s in (10, 45, 65, 80, 95)]
        self.assertEqual(labels, [label for _, label in tr.SCALE])


class NeuralBibleIntegration(unittest.TestCase):
    def test_script_carries_delivery_plan(self):
        from software_factory import neural_bible as nb
        topic = nb.TOPIC_BY_ID["potassium"]
        script = nb.generate_script(topic, "Stop. The rate is the trap.")
        self.assertIn("delivery", script)
        self.assertIn("tone_rhythm", script["delivery"])
        self.assertTrue(script["delivery"]["plan"])
        self.assertIn("AI_DRAFT", script["labels"])


if __name__ == "__main__":
    unittest.main()
