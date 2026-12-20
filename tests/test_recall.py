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
