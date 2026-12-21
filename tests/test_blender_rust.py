import json
import math
import unittest
from pathlib import Path

from software_factory import blender_rust as br
from software_factory.blender_human import ARKIT_52, VISEMES_15

OUT = (Path.home() / "workspace/goals/photoreal-human-like-3d-in-rattle"
       / "hidden_files/blender-rust")


class ContractTest(unittest.TestCase):
    def test_contract_morphs(self):
        self.assertEqual(len(br.CONTRACT["morphs"]), 67)
        self.assertEqual(br.CONTRACT["morphs"][:52], list(ARKIT_52))
        self.assertEqual(br.CONTRACT["morphs"][52],
                         f"viseme_{VISEMES_15[0]}")

    def test_licences(self):
        lic = br.CONTRACT["licences"]
        self.assertIn("GPL external", lic["blender"])
        self.assertIn("paid", lic["tripo"])
        self.assertTrue(any("SMPL" in r for r in lic["rejected"]))

    def test_procedural_blink_and_gaze(self):
        w = br.procedural_weights(0.074, {})  # blink peak ~0.02*3.7
        self.assertGreater(w["eyeBlinkLeft"], 0.9)
        w2 = br.procedural_weights(1.0, {"jawOpen": 0.3})
        self.assertGreater(w2["jawOpen"], 0.3)
        self.assertAlmostEqual(br.breathing_scale(0.0), 1.0)
        self.assertGreater(br.breathing_scale(1.0), 1.01)

    @unittest.skipUnless((OUT / "human-blender-rust.glb").exists(),
                         "Blender export not present")
    def test_exported_glb_contract(self):
        gltf, buf = br.parse_glb(OUT / "human-blender-rust.glb")
        v = br.validate_contract(gltf)
        self.assertEqual(v["morphs"], 67)
        self.assertTrue(v["morph_names_match"])
        self.assertEqual(v["joints"], 65)
        self.assertTrue(v["has_uv_joints_weights"])

    @unittest.skipUnless((OUT / "equivalence-rust.json").exists(),
                         "Rust equivalence dump not present")
    def test_python_rust_equivalence(self):
        py = json.loads((OUT / "equivalence-python.json").read_text())
        rs = json.loads((OUT / "equivalence-rust.json").read_text())
        worst = 0.0
        for idx, p in py["positions"].items():
            r = rs["positions"][idx]
            worst = max(worst, math.dist(p, r))
        self.assertLess(worst, 2e-4, f"max vertex deviation {worst}")


if __name__ == "__main__":
    unittest.main()
