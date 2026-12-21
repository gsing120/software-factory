"""Marketing-books frameworks (ideas paraphrased, no book text)."""
import unittest

from software_factory.neural_bible import (
    FEATURE_NAMES, HOOK_TEMPLATES, TOPICS, build_candidates,
    contagious_check, dimension_scores, generate_script,
    hook_features, marketing_books_check, offer_value_check,
    positioning_check, predictable_pipeline_check, render_hook,
)

POSITIONING = (
    "Instead of the manual way and spreadsheet status quo, this is "
    "the only one mechanism-first system, so you can see clearer "
    "which means fewer traps. Built for final-year students who "
    "care most, not for crammers. Category: trap-first binder "
    "platform, not a flashcard app."
)
CONTAGIOUS = (
    "Insider secret worth sending: send this to a friend and look "
    "smart. Every morning when the alarm goes and coffee hits, "
    "relief finally clicked. Post your badge, visible on screen. "
    "Save this checklist, step by step trap card, useful. Last "
    "shift story, remember when it clicked."
)
PIPELINE = (
    "Ideal customer is the best-fit account, right buyer named. "
    "Inbound, referral and outbound partner lead source mix. "
    "Qualify and disqualify on real pain, timeline, decision "
    "maker. Pipeline math: conversion, coverage, forecast, reply "
    "rate. Follow up every week, cadence sequence, booked call "
    "next step."
)
OFFER = (
    "Dream outcome: walk in confident, clear head, outcome you "
    "want. Proof with receipts, worked example, verified demo, "
    "show you it working. First win in minutes, same day quick "
    "start. Done for you, one tap, guided, low effort."
)
STRONG = " ".join([POSITIONING, CONTAGIOUS, PIPELINE, OFFER])
PLAIN = "Today we talk about our product. Thanks for watching."


class TestMarketingBooks(unittest.TestCase):
    def test_features_and_dimensions(self):
        for name in ("competitive_alternative", "unique_attribute",
                     "value_theme", "best_fit_customer",
                     "market_category", "social_currency",
                     "trigger_cue", "public_visibility",
                     "practical_value", "story_carrier",
                     "pipeline_icp", "pipeline_source",
                     "pipeline_qualification", "pipeline_math",
                     "pipeline_cadence", "dream_outcome",
                     "likelihood_proof", "fast_first_win",
                     "low_effort", "fake_guarantee",
                     "fake_scarcity", "hype_claim"):
            self.assertIn(name, FEATURE_NAMES)
        topic = TOPICS[0]
        f = hook_features(render_hook(HOOK_TEMPLATES[0], topic),
                          topic, HOOK_TEMPLATES[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
        dims = dimension_scores(f)
        for name in ("positioning", "contagious",
                     "predictable_pipeline", "offer_value"):
            self.assertIn(name, dims)
        for c in build_candidates(topic):
            self.assertEqual(len(c.features), len(FEATURE_NAMES))

    def test_positioning_passes_and_plain_fails(self):
        self.assertTrue(positioning_check(POSITIONING)["gate"])
        self.assertFalse(positioning_check(PLAIN)["gate"])
        self.assertLess(positioning_check(PLAIN)["score"],
                        positioning_check(POSITIONING)["score"])

    def test_contagious_passes_fear_gets_no_credit(self):
        self.assertTrue(contagious_check(CONTAGIOUS)["gate"])
        fear = contagious_check(
            CONTAGIOUS + " Fail the exam and hurt someone.")
        self.assertFalse(fear["gate"])

    def test_pipeline_passes(self):
        r = predictable_pipeline_check(PIPELINE)
        self.assertTrue(r["gate"], r)
        self.assertFalse(predictable_pipeline_check(PLAIN)["gate"])

    def test_offer_value_equation_and_guardrails(self):
        r = offer_value_check(OFFER)
        self.assertTrue(r["gate"], r)
        self.assertGreater(r["value_equation_index"], 0)
        slow = offer_value_check(
            "Dream outcome clear head. Proof receipts verified.")
        self.assertLess(slow["value_equation_index"],
                        r["value_equation_index"])
        for bad in (" Guaranteed pass, guaranteed income.",
                    " Only 3 spots, doors close tonight.",
                    " 2.5x cheaper, viral guaranteed."):
            self.assertFalse(offer_value_check(OFFER + bad)["gate"],
                             bad)

    def test_combined_gate_and_claims_note(self):
        r = marketing_books_check(STRONG)
        self.assertTrue(r["gate"], r)
        self.assertIn("unverified", r["claims_note"])
        self.assertFalse(marketing_books_check(PLAIN)["gate"])

    def test_script_carries_checker(self):
        topic = TOPICS[0]
        script = generate_script(
            topic, render_hook(HOOK_TEMPLATES[0], topic))
        self.assertIn("marketing_books", script)
        self.assertIn("positioning", script["marketing_books"])
        self.assertIn("offer_value", script["marketing_books"])


if __name__ == "__main__":
    unittest.main()
