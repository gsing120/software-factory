import tempfile
import unittest
from pathlib import Path

from software_factory.recall import (
    RecallIndex,
    bench_recall,
    build_recall_receipt,
    load_index,
    save_index,
    scaffold_recall,
    verify_recall_receipt,
)


class RecallTests(unittest.TestCase):
    def _index(self):
        index = RecallIndex()
        index.add("contracts/heal.md", "The factory heals itself. Recurring lessons "
                                       "promote to company-wide rules every loop reads.")
        index.add("contracts/fast.md", "Prove a speedup with identical output. "
                                       "Median gain must clear benchmark noise.")
        index.add("contracts/mesh.md", "A watertight 3D solid from one pipe line. "
                                       "Every edge shared by exactly two triangles.")
        return index.build()

    def test_paraphrase_retrieval(self):
        index = self._index()
        self.assertEqual(index.query("how does it repair and learn")["hits"][0]["source"],
                         "contracts/heal.md")
        self.assertEqual(index.query("make it faster, same result")["hits"][0]["source"],
                         "contracts/fast.md")
        self.assertEqual(index.query("closed 3d model export")["hits"][0]["source"],
                         "contracts/mesh.md")

    def test_deterministic_and_latency(self):
        index = self._index()
        first = index.query("heal itself")
        second = index.query("heal itself")
        self.assertEqual([h["source"] for h in first["hits"]],
                         [h["source"] for h in second["hits"]])
        self.assertLess(first["latency_ms"], 10.0)

    def test_bench_and_scaffold(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "contracts").mkdir()
            (repo / "contracts" / "a.md").write_text(
                "# Contract\n\nSemantic search inside the agent runtime under ten milliseconds.\n")
            bench = bench_recall(repo, queries=["semantic search runtime"], rounds=10)
            self.assertEqual(bench["verdict"], "win")
            self.assertLess(bench["median_latency_ms"], 10.0)
            scaffold_recall(repo)
            source = (repo / "rattle-recall" / "src" / "lib.rt").read_text()
            self.assertIn("ensures", source)
            self.assertNotIn("unproved", source)

    def test_bench_contract_parity_empty_and_zero_hits_rejected_with_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_repo = Path(tmp) / "empty"
            empty_repo.mkdir()
            bench_empty = bench_recall(empty_repo, queries=["anything"], rounds=3, signing_key="rk-1")
            self.assertEqual(bench_empty["corpus_chunks"], 0)
            self.assertEqual(bench_empty["hit_count"], 0)
            self.assertEqual(bench_empty["verdict"], "rejected")
            ok, errs = verify_recall_receipt(bench_empty["receipt"], signing_key="rk-1")
            self.assertTrue(ok, errs)

            # Non-empty repo, but zero hits on unmatched query -> rejected
            repo = Path(tmp) / "nonempty"
            (repo / "docs").mkdir(parents=True)
            (repo / "docs" / "note.md").write_text("Alpha beta gamma delta epsilon zeta.\n")
            bench_miss = bench_recall(repo, queries=["zzzzqwxjklm"], rounds=3, signing_key="rk-1")
            self.assertGreater(bench_miss["corpus_chunks"], 0)
            self.assertEqual(bench_miss["hit_count"], 0)
            self.assertEqual(bench_miss["verdict"], "rejected")
            ok_m, errs_m = verify_recall_receipt(bench_miss["receipt"], signing_key="rk-1")
            self.assertTrue(ok_m, errs_m)

            # Tampered receipt rejected
            tampered = dict(bench_miss["receipt"])
            tampered["verdict"] = "win"
            ok_t, _ = verify_recall_receipt(tampered, signing_key="rk-1")
            self.assertFalse(ok_t)

            # Wrong key rejected
            ok_k, _ = verify_recall_receipt(bench_miss["receipt"], signing_key="wrong")
            self.assertFalse(ok_k)

    def test_bm25_stemmer_alpha_metadata_filters_and_min_score(self):
        idx = RecallIndex(k1=1.5, b=0.75, alpha=0.5)
        idx.add(
            "docs/perf.md",
            "Benchmarking pipelines optimizes compilation throughput and latency.",
            doc_id="doc-perf",
            metadata={"lane": "fastlane", "tier": "p0"},
        )
        idx.add(
            "docs/sec.md",
            "Static analyzers detect credential leaks and authorization bypasses.",
            doc_id="doc-sec",
            metadata={"lane": "shield", "tier": "p1"},
        )
        idx.build()

        # Stemming match: "optimized" matches "optimizes", "compiled" matches "compilation"
        res_stem = idx.query("optimized pipeline benchmark")
        self.assertTrue(res_stem["hits"])
        self.assertEqual(res_stem["hits"][0]["source"], "docs/perf.md")
        self.assertEqual(res_stem["hits"][0]["metadata"]["lane"], "fastlane")

        # Pure BM25 (alpha=0.0) vs pure cosine (alpha=1.0)
        res_bm25 = idx.query("credential leaks authorization", alpha=0.0)
        res_cos = idx.query("credential leaks authorization", alpha=1.0)
        self.assertEqual(res_bm25["hits"][0]["source"], "docs/sec.md")
        self.assertEqual(res_cos["hits"][0]["source"], "docs/sec.md")

        # Metadata filtering
        res_filt = idx.query("pipeline credential", filters={"lane": "shield"})
        self.assertTrue(res_filt["hits"])
        self.assertTrue(all(h["metadata"]["lane"] == "shield" for h in res_filt["hits"]))

        # min_score cutoff
        res_cut = idx.query("pipeline benchmark", min_score=99.0)
        self.assertEqual(res_cut["hits"], [])

    def test_upsert_delete_and_persistent_disk_cache(self):
        idx = RecallIndex()
        idx.upsert_doc("d1", "docs/a.md", "Watertight torus mesh export to 3MF archive.", {"tag": "mesh"})
        idx.upsert_doc("d2", "docs/b.md", "Cryptographic HMAC receipt verification in constant time.", {"tag": "sec"})
        self.assertEqual(idx.query("torus 3mf")["hits"][0]["doc_id"], "d1")

        # Upsert replaces existing doc_id
        idx.upsert_doc("d1", "docs/a.md", "Autonomous workflow scheduling with timers and cron.", {"tag": "ops"})
        self.assertEqual(idx.query("torus 3mf", min_score=0.1)["hits"], [])
        self.assertFalse(any("torus" in c["text"].lower() for c in idx.chunks))
        self.assertEqual(idx.query("workflow scheduling timers")["hits"][0]["doc_id"], "d1")
        self.assertEqual(idx.query("workflow scheduling timers")["hits"][0]["metadata"]["tag"], "ops")

        # Persist to JSON and reload
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "recall_index.json"
            save_index(idx, cache_path)
            self.assertTrue(cache_path.is_file())
            reloaded = load_index(cache_path)
            self.assertEqual(len(reloaded.chunks), len(idx.chunks))
            self.assertEqual(
                reloaded.query("workflow scheduling")["hits"][0]["doc_id"],
                "d1",
            )
            self.assertEqual(
                reloaded.query("hmac receipt")["hits"][0]["doc_id"],
                "d2",
            )

        # Delete removes doc_id cleanly
        removed = idx.delete_doc("d2")
        self.assertGreater(removed, 0)
        self.assertEqual(idx.query("hmac receipt")["hits"], [])


if __name__ == "__main__":
    unittest.main()


class RecallImprovesFactoryTests(unittest.TestCase):
    def _repo(self, tmp):
        repo = Path(tmp)
        (repo / "contracts").mkdir()
        (repo / "contracts" / "money.md").write_text(
            "# Money contract\n\nTransfers conserve total balance. "
            "Invalid amounts are rejected and balances remain unchanged.\n")
        (repo / "src").mkdir()
        (repo / "src" / "pay.py").write_text("def pay():\n    return True\n")
        return repo

    def test_coder_prompt_recalls_governing_contract(self):
        from software_factory.context import pack_coder_prompt
        from software_factory.models import WorkOrder
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(tmp)
            order = WorkOrder(id="WO-1", title="Fix payment transfer balances",
                              description="conserve total balance on transfer",
                              scope_files=["src/pay.py"])
            prompt, _ = pack_coder_prompt(repo, order, [], max_tokens=4000)
            self.assertIn("Recalled Factory Memory", prompt)
            self.assertIn("contracts/money.md", prompt)
            self.assertIn("conserve total balance", prompt)

    def test_heal_report_recalls_precedent(self):
        from software_factory.learning import heal_report
        from software_factory.ledger import FactoryLedger
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(tmp)
            ledger = FactoryLedger(repo / ".factory")
            ledger.record_lesson("transfer balance changed on invalid amount",
                                 ["src/pay.py"],
                                 "Transfer changed balances on invalid amount; conserve total")
            report = heal_report(repo)
            self.assertEqual(report["actions"][0]["recalled_precedent"]["source"],
                             "contracts/money.md")
