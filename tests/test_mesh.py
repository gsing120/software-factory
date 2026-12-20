import tempfile
import unittest
from pathlib import Path

from software_factory.mesh import (
    check_mesh_contract,
    demo_mesh,
    eval_pipe,
    export_stl,
    scaffold_mesh,
)


class MeshTests(unittest.TestCase):
    def test_primitives_and_ops_are_watertight_wins(self):
        for pipe in [
            "box(4, 2, 0.4)",
            "box(4, 2, 0.4) | bevel(0.08)",
            "box(3, 2, 1.5) | shell(0.12)",
            "cyl(0.5, 1)",
            "sphere(1)",
            "cone(1, 2)",
            "cyl(0.2, 0.5) | pattern_radial(6, 1.5)",
            "box(1, 1, 1) | pattern_linear(3, 1.2, 0, 0)",
        ]:
            with self.subTest(pipe=pipe):
                check = check_mesh_contract(eval_pipe(pipe))
                self.assertEqual(check["verdict"], "win", check)
                self.assertTrue(check["stats"]["watertight"])
                self.assertGreater(check["stats"]["volume"], 0)

    def test_bevel_keeps_bbox_and_volume_close(self):
        plain = check_mesh_contract(eval_pipe("box(4, 2, 0.4)"))["stats"]
        beveled = check_mesh_contract(eval_pipe("box(4, 2, 0.4) | bevel(0.08)"))["stats"]
        self.assertEqual(beveled["bbox"], plain["bbox"])
        self.assertLess(beveled["volume"], plain["volume"])
        self.assertGreater(beveled["volume"], plain["volume"] * 0.95)

    def test_csg_routes_to_external_engine(self):
        with self.assertRaisesRegex(ValueError, "Sculta"):
            eval_pipe("box(4, 2, 0.4) | cut(cyl(0.5, 1))")

    def test_unknown_and_nonprimitive_start_rejected(self):
        with self.assertRaises(ValueError):
            eval_pipe("bevel(0.1)")
        with self.assertRaises(ValueError):
            eval_pipe("box(1, 1, 1) | frobnicate(2)")

    def test_stl_export_is_deterministic(self):
        mesh = eval_pipe("box(4, 2, 0.4) | bevel(0.08)")
        with tempfile.TemporaryDirectory() as tmp:
            a = export_stl(mesh, Path(tmp) / "a.stl").read_bytes()
            b = export_stl(mesh, Path(tmp) / "b.stl").read_bytes()
            self.assertEqual(a, b)
            self.assertEqual(len(a), 84 + 50 * len(mesh.triangles))

    def test_demo_and_scaffold(self):
        result = demo_mesh()
        self.assertEqual(result["flange"]["verdict"], "win")
        self.assertEqual(result["container"]["verdict"], "win")
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_mesh(Path(tmp))
            self.assertTrue(written)
            contract = (Path(tmp) / "contracts" / "rattle-mesh.md").read_text()
            self.assertIn("watertight", contract)
            source = (Path(tmp) / "rattle-mesh" / "src" / "lib.rt").read_text()
            self.assertIn("ensures", source)
            self.assertNotIn("unproved", source)
            self.assertNotIn("axioms", source)


if __name__ == "__main__":
    unittest.main()
