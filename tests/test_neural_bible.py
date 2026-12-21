import unittest

from software_factory.neural_bible import (
    FEATURE_NAMES,
    HOOK_TEMPLATES,
    TOPICS,
    TOPIC_BY_ID,
    BibleEngine,
    bench_neural_bible,
    bible_score,
    build_candidates,
    dimension_scores,
    generate_script,
    guardrail_ok,
    hook_features,
    rank_hooks,
    render_hook,
    split_topics,
)


class TestKnowledgeBase(unittest.TestCase):
    def test_topics_have_depth_fields(self):
        self.assertGreaterEqual(len(TOPICS), 24)
        for t in TOPICS:
            for value in (t.trap, t.right, t.mechanism, t.dialogue,
                          t.beginner_q, t.universal, t.scene, t.diamond):
                self.assertTrue(value.strip(), t.id)
            self.assertIn(t.maslow, (1, 2, 3, 4))

    def test_split_is_by_topic_and_disjoint(self):
        train, val, test = split_topics()
        ids = [{t.id for t in part} for part in (train, val, test)]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse(ids[0] & ids[2])
        self.assertFalse(ids[1] & ids[2])
        self.assertEqual(sum(len(i) for i in ids), len(TOPICS))

    def test_bible_score_rewards_combo_over_parts(self):
        topic = TOPIC_BY_ID["potassium"]
        by_family = {c.family: c for c in build_candidates(topic)}
        self.assertGreater(by_family["mirror_name"].true_score,
                           by_family["demographic_callout"].true_score)
        self.assertGreater(by_family["curiosity_scene"].true_score,
                           by_family["greeting_logo"].true_score)
        self.assertLess(by_family["fear_shame"].true_score,
                        by_family["beginner_q"].true_score)

    def test_features_match_names(self):
        topic = TOPICS[0]
        f = hook_features(render_hook(HOOK_TEMPLATES[0], topic),
                          topic, HOOK_TEMPLATES[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
        self.assertEqual(set(dimension_scores(f)),
                         {"psychological_mirror", "beginner_mind",
                          "barnum_identity", "adley_retention",
                          "maslow_match", "wide_net", "adley_eight",
                          "you_are_niche", "comment_design",
                          "positioning", "contagious",
                          "predictable_pipeline", "offer_value"})
        self.assertGreaterEqual(bible_score(f), 0.0)


class TestGuardrailsAndScript(unittest.TestCase):
    def test_guardrail_blocks_fear_and_fake(self):
        self.assertFalse(guardrail_ok("Guaranteed pass, buy now"))
        self.assertTrue(guardrail_ok("You know that feeling? There's a name for it."))

    def test_script_structure_and_labels(self):
        topic = TOPIC_BY_ID["potassium"]
        script = generate_script(topic, "Hook line.")
        beats = [s["beat"] for s in script["structure"]]
        self.assertEqual(beats, ["hook_0_2s", "stakes_2_8s",
                                 "escalation_8_30s", "turn_30_45s",
                                 "payoff_45_55s", "cta_55_60s"])
        self.assertIn("AI_DRAFT", script["labels"])
        self.assertIn("no personal socials", script["labels"])
        with self.assertRaises(ValueError):
            generate_script(topic, "Hook.", cta="BUY")


class TestNeuralBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = bench_neural_bible(epochs=90)

    def test_neural_beats_template_baseline_held_out(self):
        r = self.result
        self.assertGreater(r["neural"]["top1_true_score"],
                           r["template_baseline"]["top1_true_score"])
        self.assertGreater(r["neural"]["ndcg_at_5"],
                           r["template_baseline"]["ndcg_at_5"])
        self.assertGreater(r["neural"]["pairwise_accuracy"],
                           r["template_baseline"]["pairwise_accuracy"])
        self.assertIn("beats template", r["verdict"])
        self.assertIn("not real engagement", r["generation"])

    def test_ranked_hooks_pass_guardrails(self):
        engine = BibleEngine(epochs=90)
        engine.train()
        for topic_id in ("potassium", "prioritization"):
            ranked = rank_hooks(engine, TOPIC_BY_ID[topic_id], top=5)
            self.assertEqual(len(ranked), 5)
            for row in ranked:
                self.assertTrue(guardrail_ok(row["hook"]))
                self.assertNotEqual(row["family"], "fear_shame")
                self.assertIn("psychological_mirror", row["dimensions"])


if __name__ == "__main__":
    unittest.main()
