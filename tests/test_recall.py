import tempfile
import unittest
from pathlib import Path

from software_factory.recall import RecallIndex, bench_recall, scaffold_recall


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
