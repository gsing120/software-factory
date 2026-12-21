import unittest

from software_factory import reel_editor as R


def words(spec):
    return [R.Word(t, s, s + d, emphasis=t.isupper() and len(t) > 2)
            for t, s, d in spec]


class TestTranscript(unittest.TestCase):
    def test_whisper_json(self):
        w = R.parse_word_json({"segments": [{"words": [
            {"word": " Hello", "start": 0.1, "end": 0.5,
             "probability": 0.9},
            {"word": "TRAP", "start": 0.6, "end": 1.0}]}]})
        self.assertEqual([x.text for x in w], ["Hello", "TRAP"])
        self.assertTrue(w[1].emphasis)

    def test_srt(self):
        w = R.parse_srt_vtt(
            "1\n00:00:01,000 --> 00:00:02,000\nhello brave world\n")
        self.assertEqual(len(w), 3)
        self.assertTrue(all(x.estimated for x in w))
        self.assertAlmostEqual(w[0].start, 1.0)


class TestCuts(unittest.TestCase):
    def test_silence_and_filler_cut(self):
        w = words([("Um,", 0.5, 0.3), ("hello", 2.0, 0.4),
                   ("world", 2.5, 0.4), ("uh", 4.0, 0.3),
                   ("again", 5.5, 0.4)])
        plan = R.build_plan(w, 6.5)
        self.assertLess(plan["output_duration"], 3.0)
        self.assertEqual(len(plan["filler_words_cut"]), 2)
        texts = [x["text"] for x in plan["words_out"]]
        self.assertNotIn("Um,", texts)
        self.assertIn("hello", texts)
        # output words monotonic, first near 0 (hook timing)
        starts = [x["start"] for x in plan["words_out"]]
        self.assertEqual(starts, sorted(starts))
        self.assertLess(starts[0], 0.2)

    def test_weak_filler_kept_when_fluent(self):
        w = words([("I", 0.0, 0.2), ("like", 0.25, 0.25),
                   ("this", 0.55, 0.3)])
        cuts = R.plan_cuts(w, 1.0)
        self.assertEqual(cuts["filler_words"], [])


class TestCaptionsZoomsBroll(unittest.TestCase):
    def setUp(self):
        self.w = words([("Watch", 0.1, 0.3), ("the", 0.45, 0.15),
                        ("MECHANISM", 0.65, 0.6), ("proof", 2.0, 0.4),
                        ("chart", 3.0, 0.4)])

    def test_ass_safe_zone_and_hook(self):
        ass = R.build_ass(self.w, hook_text="The trap")
        self.assertIn("PlayResX: 1080", ass)
        self.assertIn("THE TRAP", ass)
        self.assertIn(r"\pos(540,", ass)
        qa = R.caption_qa(self.w)
        self.assertTrue(qa["hook_in_first_2s"])
        self.assertLessEqual(qa["caption_y"],
                             1920 - R.SAFE["bottom"])

    def test_zooms_and_broll(self):
        zooms = R.punch_zooms(self.w, 4.0)
        self.assertTrue(zooms)
        self.assertTrue(all(1.0 <= z["scale"] <= 1.25 for z in zooms))
        slots = R.broll_slots(self.w)
        cues = {s["cue_word"].lower() for s in slots}
        self.assertTrue({"mechanism", "proof", "chart"} & cues)
        self.assertTrue(all("slot only" in s["source"] for s in slots))

    def test_audio_plan_ducking(self):
        plan = R.audio_plan(R.punch_zooms(self.w, 4.0), 4.0)
        self.assertTrue(plan["music"]["sidechain"])
        self.assertEqual(plan["loudness_target"]["integrated_lufs"], -14)


class TestScriptGate(unittest.TestCase):
    def test_gate_runs(self):
        g = R.script_gate(R.DEMO_SCRIPT, target_seconds=12)
        self.assertIn("score", g)
        self.assertIn(g["gate"], ("pass", "rewrite before recording"))


if __name__ == "__main__":
    unittest.main()
