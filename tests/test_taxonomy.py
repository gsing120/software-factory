"""Tests for the Rattle Taxonomy visual-technique lane."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.taxonomy import (
    DOMAINS, OPERATIONS, ImageRecord, TaxonomyIndex, audit_taxonomy,
    bench_taxonomy, classify_image, completeness_inventory, connect_images,
    demo_records, demo_taxonomy, explain_connection, match_styles,
    nearest_images, palette_analysis, recommend_techniques, scaffold_taxonomy,
    seed_graph, style_distance, style_kb, taxonomy_is_win, technique_kb,
    technique_vector,
)

ROOT = Path(__file__).resolve().parent.parent


class TestKnowledgeBase(unittest.TestCase):
    def test_kb_coverage(self) -> None:
        kb = technique_kb()
        self.assertGreaterEqual(len(kb), 40)
        for t in kb.values():
            self.assertIn(t.domain, DOMAINS)
            self.assertIn(t.operation, OPERATIONS)
            self.assertTrue(t.cues and t.effects and t.guidance and t.description)
        self.assertEqual({t.operation for t in kb.values()}, set(OPERATIONS))
        self.assertEqual({t.domain for t in kb.values()}, set(DOMAINS))

    def test_style_kb_references_real_techniques(self) -> None:
        kb = technique_kb()
        self.assertGreaterEqual(len(style_kb()), 10)
        for style in style_kb():
            for tid in style["techniques"]:
                self.assertIn(tid, kb)


class TestGraph(unittest.TestCase):
    def test_seed_graph_no_orphans(self) -> None:
        g = seed_graph()
        for tid in technique_kb():
            self.assertTrue(g.neighbors(f"tech:{tid}"), tid)
        self.assertEqual(len(g.components()), 1)

    def test_paths_and_analytics(self) -> None:
        g = seed_graph()
        path = g.shortest_path("tech:semantic-compounding", "op:infer")
        self.assertEqual(path[0], "tech:semantic-compounding")
        self.assertEqual(path[-1], "op:infer")
        ranks = g.pagerank()
        self.assertAlmostEqual(sum(ranks.values()), 1.0, places=4)
        between = g.betweenness()
        self.assertTrue(all(v >= 0 for v in between.values()))
        with self.assertRaises(KeyError):
            g.shortest_path("tech:nope", "op:infer")
        with self.assertRaises(KeyError):
            g.add_edge("tech:symmetry", "tech:ghost", "synergises")


class TestClassification(unittest.TestCase):
    def test_palette_math(self) -> None:
        comp = palette_analysis(("#ff0000", "#00ffff"))
        self.assertTrue(comp["complementary"])
        mono = palette_analysis(("#1e3a8a", "#2563eb", "#93c5fd"))
        self.assertTrue(mono["monochrome"])
        with self.assertRaises(ValueError):
            palette_analysis(("not-a-colour",))

    def test_classify_with_evidence(self) -> None:
        record = ImageRecord("x", "Minimal poster", ("negative space",),
                             palette=("#fafafa", "#111111", "#e11d48"),
                             composition={"negative_space": 0.8, "text_ratio": 0.5})
        hits = classify_image(record)
        ids = [h.technique for h in hits]
        self.assertIn("negative-space", ids)
        self.assertIn("type-as-image", ids)
        self.assertTrue(all(h.evidence for h in hits))
        self.assertEqual(hits, classify_image(record))  # deterministic

    def test_explicit_and_unknown_technique(self) -> None:
        record = ImageRecord("x", techniques=("closure",))
        self.assertEqual(technique_vector(record)["closure"], 1.0)
        with self.assertRaises(ValueError):
            classify_image(ImageRecord("y", techniques=("made-up",)))


class TestConnecting(unittest.TestCase):
    def test_connect_demo_corpus(self) -> None:
        result = connect_images(demo_records())
        self.assertTrue(result["edges"])
        for edge in result["edges"]:
            self.assertTrue(edge["shared_techniques"])
            self.assertIn("connect through", edge["explanation"])
        clustered = [rid for cluster in result["clusters"] for rid in cluster]
        self.assertEqual(sorted(clustered), sorted(r.id for r in demo_records()))

    def test_identical_images_connect_strongly(self) -> None:
        a = ImageRecord("a", tags=("minimal",), techniques=("negative-space", "symmetry"))
        b = ImageRecord("b", tags=("minimal",), techniques=("negative-space", "symmetry"))
        explained = explain_connection(a, b)
        self.assertEqual(explained["jaccard"], 1.0)
        self.assertIn("negative-space", explained["shared_techniques"])
        self.assertEqual(nearest_images(a, [a, b])[0]["id"], "b")

    def test_unrelated_images_do_not_connect(self) -> None:
        a = ImageRecord("a", techniques=("closure",))
        b = ImageRecord("b", techniques=("motion-blur",))
        self.assertEqual(connect_images([a, b])["edges"], [])
        with self.assertRaises(ValueError):
            connect_images([a, b], metric="euclidean")


class TestRecommendAndStyles(unittest.TestCase):
    def test_recommender_ranks_and_explains(self) -> None:
        rec = recommend_techniques(operation="infer", effects=("meaning", "memorability"),
                                   existing=("negative-space",),
                                   goal="travel built into the product")
        self.assertTrue(rec["standouts"])
        self.assertLessEqual(len(rec["standouts"]), 3)
        self.assertEqual(rec["standouts"][0]["technique"], "semantic-compounding")
        self.assertTrue(all(s["reasons"] and s["guidance"] for s in rec["ranked"]))

    def test_recommender_conflict_penalty_and_validation(self) -> None:
        rec = recommend_techniques(operation="differentiate", existing=("symmetry",),
                                   effects=("energy",), k=20)
        diag = next((s for s in rec["ranked"] if s["technique"] == "diagonal-dynamics"), None)
        if diag is not None:
            self.assertTrue(any("CONFLICT" in r for r in diag["reasons"]))
        with self.assertRaises(ValueError):
            recommend_techniques(operation="vibes")
        with self.assertRaises(ValueError):
            recommend_techniques(existing=("nope",))

    def test_style_matching_and_distance(self) -> None:
        poster = demo_records()[0]
        top = match_styles(poster, k=3)
        self.assertEqual(len(top), 3)
        self.assertGreaterEqual(top[0]["score"], top[-1]["score"])
        self.assertEqual(style_distance("swiss-editorial", "swiss-editorial"), 0.0)
        self.assertGreater(style_distance("swiss-editorial", "maximalist-collage"), 0.5)
        with self.assertRaises(KeyError):
            style_distance("swiss-editorial", "nope")


class TestSearchBenchAudit(unittest.TestCase):
    def test_index_matches_naive(self) -> None:
        index = TaxonomyIndex(demo_records())
        for query in ("negative space", "portrait gaze", "collage", "zzzz"):
            self.assertEqual(index.search(query), index.search_naive(query), query)
        self.assertEqual(index.search(""), [])

    def test_bench_identical_output(self) -> None:
        result = bench_taxonomy(150)
        self.assertTrue(result["search_identical"])
        self.assertTrue(result["connect_identical"])
        self.assertGreater(result["search_speedup"], 2)

    def test_audit_and_verdict(self) -> None:
        audit = audit_taxonomy(demo_records())
        self.assertEqual(audit["verdict"], "win")
        self.assertEqual(audit["kb_orphans"], [])
        self.assertTrue(taxonomy_is_win(classified=3, total=3, evidence_hits=5,
                                        connections=2, orphan_techniques=0))
        self.assertFalse(taxonomy_is_win(classified=2, total=3, evidence_hits=5,
                                         connections=2, orphan_techniques=0))
        self.assertEqual(audit_taxonomy([])["verdict"], "reject")

    def test_completeness_honest(self) -> None:
        inv = completeness_inventory()
        self.assertGreaterEqual(inv["techniques"], 40)
        self.assertGreater(inv["counts"]["missing"], 0)  # no learned vision
        self.assertLess(inv["score"], 1.0)

    def test_demo(self) -> None:
        demo = demo_taxonomy()
        self.assertEqual(demo["audit"]["verdict"], "win")
        self.assertTrue(demo["edges"])

    def test_scaffold_and_contract_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_taxonomy(tmp)
            self.assertEqual(len(written), 2)
            for path in written:
                self.assertTrue(Path(path).exists())
        self.assertTrue((ROOT / "contracts" / "rattle-taxonomy.md").exists())
        rt = (ROOT / "rattle-taxonomy" / "src" / "lib.rt").read_text()
        self.assertIn("ensures", rt)
        self.assertIn("taxonomy_is_win", rt)
        result = check_rattle_contracts(ROOT)
        self.assertTrue(result.passed, result.output_tail)


if __name__ == "__main__":
    unittest.main()
