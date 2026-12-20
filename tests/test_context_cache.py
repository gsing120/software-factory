import tempfile
import unittest
from pathlib import Path

from software_factory.context import pack_coder_prompt, stable_prefix
from software_factory.models import WorkOrder


class CacheFirstPromptTests(unittest.TestCase):
    def _repo(self, tmp):
        repo = Path(tmp)
        (repo / "AGENTS.md").write_text("# Guidance\nRun tests. Never weaken contracts.\n")
        (repo / "src").mkdir()
        (repo / "src" / "a.py").write_text("def a():\n    return 1\n")
        (repo / "src" / "b.py").write_text("def b():\n    return 2\n")
        return repo

    def test_stable_prefix_identical_across_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(tmp)
            prefix = stable_prefix(repo, 8000)
            for oid, scope in (("WO-1", ["src/a.py"]), ("WO-2", ["src/b.py"])):
                order = WorkOrder(id=oid, title=f"Task {oid}",
                                  description="do it", scope_files=scope)
                prompt, _ = pack_coder_prompt(repo, order, [], 8000)
                self.assertTrue(prompt.startswith(prefix), oid)
                self.assertGreater(prompt.index(oid), len(prefix) - 10)

    def test_review_feedback_survives_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._repo(tmp)
            order = WorkOrder(id="WO-1", title="Task", description="do it",
                              scope_files=["src/a.py"])
            retry = {
                "diff": "x " * 4000,
                "gate_failure": "FAILED test_transfer assertion",
                "review_feedback": "CRITICAL-FEEDBACK-MARKER fix the balance check",
            }
            prompt, est = pack_coder_prompt(repo, order, [], 1200, retry_context=retry)
            self.assertIn("CRITICAL-FEEDBACK-MARKER", prompt)
            self.assertIn("FAILED test_transfer", prompt)


if __name__ == "__main__":
    unittest.main()
