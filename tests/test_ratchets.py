"""WP5: counts that may only get better."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.ratchets import Metric, compare, locate, measure, parse_baselines, tighten


class RatchetTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        (self.repo / "software_factory").mkdir()

    def write(self, name: str, source: str) -> None:
        (self.repo / "software_factory" / name).write_text(source, encoding="utf-8")

    def test_any_alias_is_counted(self) -> None:
        for source in (
            "from typing import Any as A\ndef f(x: A) -> None: ...\n",
            "from typing import Any\nJSON = Any\ndef f(x: JSON) -> None: ...\n",
            "def f(x: 'Any') -> None: ...\n",
            "import typing as t\ndef f(x: t.Any) -> None: ...\n",
        ):
            self.write("engine.py", source)
            found = measure(self.repo)
            self.assertGreaterEqual(found["core_any_nodes"], 1, source)
            self.assertEqual(found["core_weak_params"], 1, source)

    def test_each_metric_counts_its_case(self) -> None:
        self.write("engine.py", (
            "def f(a, order_id: str, signing_key: str, d: dict) -> None:\n"
            "    try:\n        g()\n    except ValueError:\n        pass\n"
            "    k.reveal()\n    y = 1  # type: ignore\n    s = '# type: ignore'\n"
        ))
        found = measure(self.repo)
        expected = {"core_unannotated_functions": 1, "core_weak_params": 1, "core_raw_id_params": 2,
                    "core_raw_secret_params": 1, "core_silent_except": 1, "core_hmac_reveal_sites": 1,
                    "core_type_ignore": 1}
        self.assertEqual({k: found[k] for k in expected}, expected)
        self.assertEqual(locate(self.repo, "core_silent_except"), [("software_factory/engine.py", 4)])

    def test_ratchet_up_fails_down_passes(self) -> None:
        self.write("engine.py", "from typing import Any\nx: Any = 1\ny: Any = 2\n")
        base = {"core_any_nodes": Metric("core_any_nodes", 1, "down")}
        found = compare(base, measure(self.repo), {"software_factory/engine.py": {3}}, repo=self.repo)
        self.assertEqual([(f.rule_id, f.path, f.line) for f in found],
                         [("SF-RATCHET", "software_factory/engine.py", 3)])
        self.assertIn("1 to 2", found[0].what)
        self.assertEqual(compare({"core_any_nodes": Metric("core_any_nodes", 3, "down")}, measure(self.repo), {}), [])

    def test_up_metric_must_not_fall(self) -> None:
        base = {"memory_determinism_bps": Metric("memory_determinism_bps", 500, "up")}
        self.assertEqual(len(compare(base, {"memory_determinism_bps": 400}, {})), 1)
        self.assertEqual(compare(base, {"memory_determinism_bps": 600}, {}), [])

    def test_lane_growth_reports_only(self) -> None:
        self.write("human.py", "from typing import Any\nx: Any = 1\n")
        self.assertEqual(measure(self.repo)["core_any_nodes"], 0)
        self.assertEqual(measure(self.repo, lanes=True)["core_any_nodes"], 1)

    def test_tighten_lowers_only_and_refuses_when_worse(self) -> None:
        (self.repo / ".factory").mkdir()
        path = self.repo / ".factory" / "ratchets.toml"
        path.write_text('schema = "sf-ratchets/1"\n[metrics.core_any_nodes]\ndirection = "down"\nvalue = 5\n')
        self.write("engine.py", "from typing import Any\nx: Any = 1\n")
        self.assertEqual(tighten(self.repo), {"core_any_nodes": (5, 1)})
        self.assertEqual(parse_baselines(path.read_text())["core_any_nodes"].value, 1)
        self.write("engine.py", "from typing import Any\nx: Any = 1\ny: Any = 1\n")
        with self.assertRaisesRegex(ValueError, "worse"):
            tighten(self.repo)


if __name__ == "__main__":
    unittest.main()
