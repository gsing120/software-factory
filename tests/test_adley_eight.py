import unittest

from software_factory.neural_bible import (
    FEATURE_NAMES, TOPIC_BY_ID, adley_eight_check, build_candidates,
    dimension_scores, generate_script, hook_features, HOOK_TEMPLATES,
    render_hook, TOPICS,
)

STRONG = (
    "Stop memorizing this wrong. Here's why the mechanism decides shifts: "
    "there's a name for that exact habit every cohort has on day one. "
    "Save this checklist, comment TRAP and I'll send today's trap card. "
    "Final-year scrubs, builder, proof series: clearer thinking, "
    "easier shifts, less lonely studying. Dangerous trap, spot it."
)
WEAK = (
    "Hey guys, maybe just be yourself, just my opinion, everyone is right. "
    "Our app features include flashcards, buy now, sign up today."
)


class TestAdleyEight(unittest.TestCase):
    def test_features_present_and_aligned(self):
        for name in ("viewer_smart", "strong_pov", "persona_specific",
                     "service_media", "business_substance",
                     "hundred_people", "guarded_edge", "follow_promise",
                     "polite_hedging", "vague_self", "boring_business"):
            self.assertIn(name, FEATURE_NAMES)
        f = hook_features(render_hook(HOOK_TEMPLATES[0], TOPICS[0]),
                          TOPICS[0], HOOK_TEMPLATES[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
        self.assertIn("adley_eight", dimension_scores(f))

    def test_strong_beats_polite_boring(self):
        strong, weak = adley_eight_check(STRONG), adley_eight_check(WEAK)
        self.assertGreater(strong["score"], weak["score"])
        self.assertTrue(strong["gate"])
        self.assertFalse(weak["gate"])
        self.assertGreater(weak["penalties"]["polite_hedging"], 0)
        self.assertGreater(weak["penalties"]["vague_self"], 0)
        self.assertGreater(weak["penalties"]["boring_business"], 0)
        self.assertTrue(weak["fixes"])

    def test_edge_never_bought_with_fear(self):
        r = adley_eight_check(
            "Dangerous trap, fail the exam, hurt someone, guaranteed pass")
        self.assertEqual(r["tips"]["guarded_edge"], 0.0)
        self.assertFalse(r["gate"])

    def test_claims_labelled_unverified(self):
        r = adley_eight_check(STRONG)
        self.assertIn("unverified", r["claims_note"])

    def test_script_carries_checker(self):
        script = generate_script(TOPIC_BY_ID["potassium"], STRONG)
        self.assertIn("adley_eight", script)
        self.assertIn("tips", script["adley_eight"])
        self.assertEqual(len(script["adley_eight"]["tips"]), 8)

    def test_candidates_still_build(self):
        cands = build_candidates(TOPIC_BY_ID["potassium"])
        self.assertTrue(cands)
        for c in cands:
            self.assertEqual(len(c.features), len(FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
