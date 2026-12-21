import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from software_factory.human_editor import LICENCE_RECEIPT, build_editor

SRC = Path(os.environ.get(
    "RATTLE_CC0_SRC",
    Path.home() / "workspace/proactivity/tier1-human"))


@unittest.skipUnless((SRC / "human.obj").exists(), "CC0 base not present")
class HumanEditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.receipt = build_editor(Path(cls.tmp.name), SRC)
        cls.html = Path(cls.receipt["page"]).read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mesh_real_cc0_base(self):
        self.assertGreater(self.receipt["verts"], 14000)
        self.assertGreater(self.receipt["tris"], 20000)

    def test_no_external_urls_or_restricted_assets(self):
        self.assertIsNone(re.search(r"https?://|src=[\"']//", self.html))
        text = re.sub(r"[A-Za-z0-9+/=]{200,}", "", self.html).lower()
        for bad in ("metahuman", "safe-hair", "smpl", "texturingxyz"):
            self.assertNotIn(bad, text)
        self.assertIn("CC0", LICENCE_RECEIPT["geometry"])

    def test_features_present(self):
        for token in ("webgl2", "translucency", "hairDensity", "frame",
                      "SCALES=[1,.86,.72,.625]", "Export OBJ",
                      "Export DNA", "morph()", "garment(", "browLash()",
                      "shadowPCF", "hairMode", "normTex", "specTex",
                      "roughTex", "feather", "HALTON", "accum",
                      "draw calls", "download", "__bench", "collar tube"):
            self.assertIn(token, self.html)

    def test_receipt_honest_claim(self):
        self.assertIn("NOT claimed", self.receipt["claim"])
        saved = json.loads(Path(
            self.tmp.name, "human-editor-receipt.json").read_text())
        self.assertEqual(saved["sha256"], self.receipt["sha256"])
        self.assertLess(self.receipt["download_mb"],
                        self.receipt["download_gate_mb"])
        self.assertLessEqual(self.receipt["draw_call_budget"], 35)
        for feat in ("shadow_map_pcf", "temporal_refinement_accumulation",
                     "anisotropic_hair", "cc0_normal_spec_rough_maps"):
            self.assertIn(feat, self.receipt["features"])


if __name__ == "__main__":
    unittest.main()
