import unittest
from pathlib import Path
from software_factory.tripo_character_v2 import (
    build_clothing, build_hair, build_skeleton, parse_obj_full,
    pose_displacement, skin_weights, tripo_palette)
from software_factory.tripo_character import LICENCES

BASE = Path.home() / "workspace/proactivity/tier1-human/human.obj"

class TestTripoV2(unittest.TestCase):
    def test_skeleton_61_unique_parents_first(self):
        b = build_skeleton()
        self.assertEqual(len(b), 61)
        self.assertEqual(len({x["name"] for x in b}), 61)
        for i, x in enumerate(b):
            self.assertLess(x["parent"], i)
        names = {x["name"] for x in b}
        for n in ("pelvis","head","jaw","eyeL","eyeR","handL","thumb3R",
                  "pinky3L","toeL","toeR"):
            self.assertIn(n, names)

    def test_palette_and_licence(self):
        pos = [(0,.8,0),(0,.9,0),(0,.4,0),(0,.3,0)]
        cols = [(200,140,110),(20,15,15),(30,35,70),(180,140,110)]
        pal = tripo_palette(pos, cols)
        self.assertGreater(pal["skin"][0], pal["skin"][2])
        self.assertLess(sum(pal["hair"]), 120)
        self.assertIn("non-commercial", " ".join(LICENCES["anny"]["traps"]))

    @unittest.skipUnless(BASE.exists(), "base absent")
    def test_weights_pose_hair_clothing(self):
        pos, uvs, faces = parse_obj_full(BASE)
        bones = build_skeleton()
        w = skin_weights(pos[:800], bones)
        for weights in w:
            self.assertLessEqual(len(weights), 4)
            self.assertAlmostEqual(sum(x[1] for x in weights), 1.0, places=2)
        full_w = skin_weights(pos, bones)
        head = pose_displacement(pos, full_w, bones, "head", "y", 30)
        jaw = pose_displacement(pos, full_w, bones, "jaw", "x", 18)
        self.assertGreater(head["max_displacement_m"], .03)
        self.assertGreater(head["verts_moved"], 1000)
        self.assertGreater(jaw["verts_moved"], 100)
        pal = {"skin":(193,122,98),"hair":(29,21,24),"cloth":(33,35,52),
               "cloth_accent":(180,137,123),"lip":(194,120,95)}
        hair = build_hair(pos, faces, pal, strands=120)
        cloth = build_clothing(pos, faces, pal)
        self.assertGreater(len(hair["tris"]), 500)
        self.assertGreater(len(cloth["tris"]), 1000)
        self.assertTrue(all(0 <= i < len(hair["pos"])
                            for t in hair["tris"] for i in t))

if __name__ == "__main__":
    unittest.main()
