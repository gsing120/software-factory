import unittest

from software_factory import neural_bible as nb
from software_factory import tone_rhythm as tr

ALT = ("When potassium is pushed too fast into a vein the heart "
       "membrane loses its stable resting gradient very quickly. "
       "That is the trap. "
       "The rate matters more than the total dose because the "
       "kidneys cannot clear the load instantly. Slow wins. "
       "Check the rhythm before you ever increase the infusion "
       "rate on a busy ward shift. Mechanism first.")
FLAT = " ".join(
    ["Potassium matters for nurses on the ward every day and "
     "checking levels keeps patients safe during treatment."] * 4)
FRAGMENTS = "Stop. Wait. Look. Now. Go. Fast. Safe. Done."


class SentenceRhythm(unittest.TestCase):
    def test_alternation_beats_flat(self):
        self.assertGreater(tr.sentence_rhythm(ALT)["score"],
                           tr.sentence_rhythm(FLAT)["score"])
        self.assertTrue(tr.sentence_rhythm(ALT)["gate"])
        self.assertFalse(tr.sentence_rhythm(FLAT)["gate"])

    def test_classes_and_insert_cap(self):
        r = tr.sentence_rhythm(ALT)
        self.assertEqual(r["classes"][0], "long")
        self.assertEqual(r["classes"][1], "short")
        self.assertTrue(all(n <= 5 for n, c in
                            zip(r["lengths"], r["classes"])
                            if c == "short"))

    def test_auto_suggestions_insert_short(self):
        r = tr.sentence_rhythm(FLAT)
        inserts = [s for s in r["suggestions"]
                   if s["action"] == "insert_short"]
        self.assertTrue(inserts)
        self.assertTrue(all(s["insert_words"] <= 5 for s in inserts))
        self.assertIn(inserts[0]["insert"], r["suggested_script"])
        self.assertGreater(tr.sentence_rhythm(r["suggested_script"])
                           ["score"], r["score"])

    def test_overlong_split_suggestion(self):
        long_line = " ".join(["word"] * 40) + ". Short one."
        r = tr.sentence_rhythm(long_line)
        self.assertTrue(any(s["action"] == "split_long"
                            for s in r["suggestions"]))

    def test_fragment_run_penalized(self):
        r = tr.sentence_rhythm(FRAGMENTS)
        self.assertFalse(r["gate"])
        self.assertTrue(any("long builds" in f or "fragments" in f
                            for f in r["fixes"]))

    def test_empty(self):
        self.assertEqual(tr.sentence_rhythm("")["score"], 0.0)

    def test_score_script_carries_sentence_rhythm(self):
        r = tr.score_script(ALT, "ugc", 30)
        self.assertIn("sentence_rhythm", r)
        self.assertIn("sentence_rhythm", r["dimensions"])

    def test_neural_checker_and_generated_script(self):
        self.assertTrue(nb.sentence_rhythm_check(ALT)["gate"])
        topic = nb.TOPIC_BY_ID["potassium"]
        script = nb.generate_script(topic, "Stop. The rate is the trap.")
        self.assertIn("sentence_rhythm", script)
        self.assertIn("suggestions", script["sentence_rhythm"])


if __name__ == "__main__":
    unittest.main()
