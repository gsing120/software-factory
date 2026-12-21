import unittest
from pathlib import Path
from software_factory.tripo_character import (
    LICENCES, animation, audit_glb, fit_proportions, generate_morphs, load_obj)
from software_factory.rigging import FACS_52_NAMES
from software_factory.lipsync import VISEMES

TRIPO = Path.home() / "workspace/user/files/young_man_3d_model.glb"
BASE = Path.home() / "workspace/proactivity/tier1-human/human.obj"

class TestTripoCharacter(unittest.TestCase):
    def test_licence_traps_rejected(self):
        self.assertIn("non-commercial", " ".join(LICENCES["anny"]["traps"]))
        self.assertEqual(LICENCES["smpl_flame_metahuman_reallusion"]["verdict"], "rejected")
        self.assertEqual(LICENCES["charbaby"]["verdict"], "ideas-only")

    @unittest.skipUnless(TRIPO.exists() and BASE.exists(), "local assets absent")
    def test_audit_painted_face(self):
        a = audit_glb(TRIPO)
        self.assertGreater(a["verts"], 5000)
        self.assertEqual(a["skins"], 0); self.assertEqual(a["morph_targets"], 0)
        self.assertTrue(a["diagnosis"]["painted_face_no_cavity"])

    @unittest.skipUnless(BASE.exists(), "base absent")
    def test_morphs_52_plus_15_and_anatomy(self):
        pos, groups = load_obj(BASE)
        self.assertTrue(any("teeth" in g for g in groups))
        self.assertTrue(any("tongue" in g for g in groups))
        morphs, _ = generate_morphs(pos)
        self.assertEqual(len(morphs), 67)
        for n in FACS_52_NAMES: self.assertIn(n, morphs)
        for v in VISEMES: self.assertIn(f"viseme_{v}", morphs)
        self.assertTrue(morphs["jawOpen"]); self.assertTrue(morphs["viseme_PP"])
        jaw = max(abs(d[1]) for d in morphs["jawOpen"].values())
        self.assertGreater(jaw, 0.01)

    def test_animation_layers_bounded(self):
        a = animation(duration=2.0)
        self.assertEqual(len(a["frames"]), 60)
        for f in a["frames"]:
            self.assertIn("breath", f["channels"]); self.assertIn("gazeX", f["channels"])
            self.assertLessEqual(f["channels"]["eyeBlinkLeft"], 1.0)

    def test_fit_improves_synthetic(self):
        base = [(x/100, y/10, 0.0) for y in range(11) for x in range(-10, 11)]
        tripo = [(x/50, y/10, 0.0) for y in range(11) for x in range(-10, 11)]
        _, fit = fit_proportions(tripo, base)
        self.assertLess(fit["profile_rmse_after"], fit["profile_rmse_before"])

if __name__ == "__main__":
    unittest.main()
