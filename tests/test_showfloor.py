"""Show floor: the replay must follow a real run, and refuse to dress one up."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

from software_factory.assembly import PlanetarySpec, build_planetary, drive_sun, verify_train_receipt
from software_factory.forge3d import mesh_hash
from software_factory.mesh import box_mesh
from software_factory.scene import build_signed_receipt
from software_factory.showfloor import (
    ShowfloorError, build_page, build_timeline, load_run, pack_mesh, record_run, stations_of,
)

PAGE = Path(__file__).resolve().parent.parent / "docs" / "examples" / "showfloor.html"


def page_data(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))


class RealRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.dir = Path(cls.tmp.name) / "run"
        cls.run_ = record_run(cls.dir)
        cls.line = build_timeline(cls.run_)

    def test_the_browser_hashes_the_bytes_the_factory_signed(self):
        for o in self.run_["orders"]:
            self.assertEqual(hashlib.sha256(o["canonical"].encode()).hexdigest(), o["sha256"])
            changed = o["canonical"].replace('"passed":true', '"passed":false')
            self.assertNotEqual(hashlib.sha256(changed.encode()).hexdigest(), o["sha256"])

    def test_the_sealed_gate_throws_the_parser_out_twice(self):
        thrown = [t for t in self.line["travellers"] if t["rejected"]]
        self.assertEqual([(t["order"], t["attempt"]) for t in thrown], [("WO-03", 1), ("WO-03", 2)])
        for t in thrown:
            self.assertEqual(self.line["stations"][t["stops"][-1]["station"]], "holdout")
        reasons = [g["reason"] for a in self.run_["orders"][2]["attempts"] for g in a["gates"] if not g["passed"]]
        self.assertTrue(all("AssertionError" in r for r in reasons), reasons)

    def test_no_two_travellers_share_a_nest(self):
        for step in range(self.line["steps"]):
            at = [step - t["load"] for t in self.line["travellers"] if t["load"] <= step <= t["end"]]
            self.assertEqual(len(at), len(set(at)))

    def test_nothing_loads_before_its_dependencies_ship(self):
        shipped = {t["order"]: t["end"] for t in self.line["travellers"] if not t["rejected"]}
        for o in self.run_["orders"]:
            first = min(t["load"] for t in self.line["travellers"] if t["order"] == o["id"])
            for d in o["depends_on"]:
                self.assertGreater(first, shipped[d])

    def test_every_gate_of_the_run_has_a_station(self):
        used = {g["name"] for o in self.run_["orders"] for a in o["attempts"] for g in a["gates"]}
        self.assertLessEqual(used, set(stations_of(self.run_)))

    def test_disagreeing_gates_and_outcome_are_refused(self):
        run = copy.deepcopy(self.run_)
        for g in run["orders"][2]["attempts"][0]["gates"]:
            g["passed"] = True
        with self.assertRaisesRegex(ShowfloorError, "disagree"):
            build_timeline(run)

    def test_an_edited_receipt_is_refused(self):
        path = self.dir / ".factory" / "receipts" / "WO-01.json"
        original = path.read_text(encoding="utf-8")
        self.addCleanup(path.write_text, original, encoding="utf-8")
        path.write_text(original.replace("Implement add()", "Implement everything"), encoding="utf-8")
        with self.assertRaisesRegex(ShowfloorError, "WO-01"):
            load_run(self.dir)

    def test_a_used_directory_is_not_overwritten(self):
        with self.assertRaisesRegex(ShowfloorError, "not empty"):
            record_run(self.dir)

    def test_a_rejected_train_cannot_drive_the_page(self):
        sealed = build_signed_receipt("gear-train", {"sweep": {"limits": {}}, "verdict": "pass"})
        sealed["verdict"] = "reject"
        with self.assertRaisesRegex(ShowfloorError, "not verified"):
            build_page(self.run_, sealed)


class PackTest(unittest.TestCase):
    def test_a_box_keeps_hard_edges_and_its_size(self):
        packed = pack_mesh(box_mesh(10, 20, 30))
        raw = base64.b64decode(packed["pos"])
        self.assertEqual(len(raw) // 6, 24)
        xyz = struct.unpack(f"<{len(raw) // 2}h", raw)
        self.assertAlmostEqual(max(xyz[2::3]) * packed["scale"], 15.0, places=3)


class CommittedPageTest(unittest.TestCase):
    """The page in docs/examples is a real, sealed, self-contained artifact."""

    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text(encoding="utf-8")
        cls.data = page_data(cls.page)

    def test_receipts_inside_the_page_verify(self):
        for o in self.data["run"]["orders"]:
            self.assertEqual(hashlib.sha256(o["canonical"].encode()).hexdigest(), o["sha256"])
            signed = {g["name"]: g["passed"] for g in json.loads(o["canonical"])["gates"]}
            shown = {g["name"]: g["passed"] for g in o["attempts"][-1]["gates"]}
            self.assertEqual(signed, shown)

    def test_the_sealed_train_verifies_and_matches_the_kernel(self):
        receipt = self.data["train_receipt"]
        self.assertEqual(verify_train_receipt(receipt), (True, []))
        self.assertEqual(receipt["verdict"], "pass")
        self.assertEqual(receipt["payload_sha256"], self.data["train"]["sha256"])
        self.assertEqual(receipt["at_rest"]["measurements"]["support"]["floating"], [])
        asm = build_planetary(PlanetarySpec(**receipt["spec"]))
        drive_sun(asm, 0.0)
        self.assertEqual({p.name: mesh_hash(p.mesh) for p in asm.placed()}, receipt["at_rest"]["geometry_sha256"])
        edited = copy.deepcopy(receipt)
        edited["sweep"]["pairs"]["sun/planet1"]["penetration_mm"] = 0.4
        self.assertFalse(verify_train_receipt(edited)[0])

    def test_the_timeline_follows_from_the_run(self):
        self.assertEqual(build_timeline(self.data["run"]), self.data["line"])

    def test_nothing_is_loaded_from_outside(self):
        self.assertIsNone(re.search(r"https?://|<link|<script[^>]+src=|@import|\bfetch\(|/home/", self.page))

    def test_reduced_motion_and_keyboard_are_wired(self):
        self.assertIn("prefers-reduced-motion", self.page)
        self.assertIn('tabindex="0"', self.page)
        self.assertIn('aria-live="polite"', self.page)


if __name__ == "__main__":
    unittest.main()
