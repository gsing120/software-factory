"""You-are-the-niche (Mind Grains, paraphrased) checker tests."""
import unittest

from software_factory.neural_bible import (
    FEATURE_NAMES, HOOK_TEMPLATES, TOPICS, build_candidates,
    dimension_scores, generate_script, hook_features, render_hook,
    you_are_niche_check,
)

STRONG = (
    "Same trap, two worlds: on the ward the mechanism decides, "
    "and in the 3D organ render the mechanism decides. Day one lens, final-year builder "
    "in scrubs, follow the series for receipts."
)
RANDOM = "Nursing tips, AI news and random photos, whatever, just posting."
BOXED = "My niche is only nursing, pick one topic and stay in my niche."
PERSONAL = STRONG + " Post on my personal page too."


class TestYouAreNiche(unittest.TestCase):
    def test_features_and_dimension(self):
        for name in ("pov_lens", "pillar_coherence", "lens_transfer",
                     "follow_lens", "random_topics", "niche_box",
                     "personal_posting"):
            self.assertIn(name, FEATURE_NAMES)
        topic = TOPICS[0]
        f = hook_features(render_hook(HOOK_TEMPLATES[0], topic),
                          topic, HOOK_TEMPLATES[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
        self.assertIn("you_are_niche", dimension_scores(f))

    def test_lens_across_pillars_passes(self):
        r = you_are_niche_check(STRONG)
        self.assertTrue(r["gate"], r)
        self.assertGreaterEqual(len(r["active_pillars"]), 2)
        self.assertGreater(r["parts"]["pov_lens"], 0)
        self.assertGreater(r["parts"]["lens_transfer"], 0)
        self.assertTrue(r["brand_accounts_only"])

    def test_random_surfaces_fail(self):
        r = you_are_niche_check(RANDOM)
        self.assertFalse(r["gate"])
        self.assertGreater(r["penalties"]["random_topics"], 0)

    def test_topic_box_penalized(self):
        r = you_are_niche_check(BOXED)
        self.assertGreater(r["penalties"]["niche_box"], 0)
        self.assertLess(r["score"], you_are_niche_check(STRONG)["score"])

    def test_personal_posting_fails_gate(self):
        r = you_are_niche_check(PERSONAL)
        self.assertFalse(r["gate"])
        self.assertGreater(r["penalties"]["personal_posting"], 0)

    def test_single_pillar_through_lens_coherent(self):
        r = you_are_niche_check(
            "Bedrock trap card: the mechanism decides, day one proof.")
        self.assertEqual(r["active_pillars"], ["bedrock"])
        self.assertGreaterEqual(r["parts"]["pillar_coherence"], 0.5)

    def test_script_carries_checker(self):
        topic = TOPICS[0]
        script = generate_script(topic, render_hook(HOOK_TEMPLATES[0], topic))
        self.assertIn("you_are_niche", script)
        self.assertIn("pillars", script["you_are_niche"])
        self.assertIn("brand accounts only", script["labels"])

    def test_candidates_feature_length(self):
        for c in build_candidates(TOPICS[0]):
            self.assertEqual(len(c.features), len(FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
