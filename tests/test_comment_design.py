"""Comment-design-in-reverse (Adley, paraphrased) checker tests."""
import unittest

from software_factory.neural_bible import (
    FEATURE_NAMES, HOOK_TEMPLATES, TOPICS, build_candidates,
    comment_design_check, dimension_scores, generate_script,
    hook_features, render_hook,
)

STRONG = (
    "Spot it: the trap card on the desk, timer in the background. "
    "Which one is safe or trap? Comment TRAP and I will send "
    "today's trap card checklist."
)
BAIT = STRONG + " Sexy nurse wardrobe malfunction thirst trap."
FAKE = STRONG + " Planted error, wrong dose on purpose, fake typo."
CLINICAL = STRONG + " Ignore the alarm, real patient chart behind me."
PLAIN = "Today we talk about potassium. Thanks for watching."


class TestCommentDesign(unittest.TestCase):
    def test_features_and_dimension(self):
        for name in ("desired_comment", "benign_detail",
                     "comment_question", "warm_keyword",
                     "deceptive_bait", "fake_mistake",
                     "clinical_trust_risk"):
            self.assertIn(name, FEATURE_NAMES)
        topic = TOPICS[0]
        f = hook_features(render_hook(HOOK_TEMPLATES[0], topic),
                          topic, HOOK_TEMPLATES[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
        self.assertIn("comment_design", dimension_scores(f))

    def test_benign_design_passes(self):
        r = comment_design_check(STRONG)
        self.assertTrue(r["gate"], r)
        self.assertGreater(r["parts"]["benign_detail"], 0)
        self.assertGreater(r["parts"]["warm_keyword"], 0)
        self.assertIn("unverified", r["claims_note"])
        self.assertTrue(r["nursing_safe_variants"])

    def test_deceptive_bait_fails_gate(self):
        r = comment_design_check(BAIT)
        self.assertFalse(r["gate"])
        self.assertGreater(r["penalties"]["deceptive_bait"], 0)

    def test_fake_mistake_fails_gate(self):
        r = comment_design_check(FAKE)
        self.assertFalse(r["gate"])
        self.assertGreater(r["penalties"]["fake_mistake"], 0)

    def test_clinical_trust_risk_fails_gate(self):
        r = comment_design_check(CLINICAL)
        self.assertFalse(r["gate"])
        self.assertGreater(r["penalties"]["clinical_trust_risk"], 0)

    def test_plain_scores_below_designed(self):
        self.assertLess(comment_design_check(PLAIN)["score"],
                        comment_design_check(STRONG)["score"])
        self.assertFalse(comment_design_check(PLAIN)["gate"])

    def test_script_carries_checker(self):
        topic = TOPICS[0]
        script = generate_script(topic, render_hook(HOOK_TEMPLATES[0], topic))
        self.assertIn("comment_design", script)
        self.assertIn("parts", script["comment_design"])

    def test_candidates_feature_length(self):
        for c in build_candidates(TOPICS[0]):
            self.assertEqual(len(c.features), len(FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
