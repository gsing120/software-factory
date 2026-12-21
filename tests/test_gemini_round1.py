"""Gemini round-1 invariant/proof gates (all-model consensus)."""

import unittest

from software_factory.human import (
    build_human_model,
    build_outfit_specs_for_dna,
    compile_sentence_to_dna,
)
from software_factory.human_groom import groom_metrics
from software_factory.mesh import validate_mesh_integrity
from software_factory.neural_skin_adapter import (
    coarse_soft_tissue_step,
    evaluate_deformation,
    generated_skin_map_provenance,
    organ_asset_report,
)
from software_factory.render import apply_ssss, ssss_kernel
from tests.test_human import DEMO_SENTENCE


class TestRound1Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dna = compile_sentence_to_dna(DEMO_SENTENCE)
        specs = build_outfit_specs_for_dna(dna, count=1)
        cls.build = build_human_model(
            dna, outfit=specs[0], subdiv_level=1, texture_res=64)
        cls.parts = {p.name: p for p in cls.build.parts}

    def test_organ_assets_present(self) -> None:
        report = organ_asset_report(self.build.parts)
        for organ in ("ears", "mouth", "eyes"):
            self.assertGreaterEqual(report[organ]["coverage"], 0.8, organ)

    def test_mesh_integrity_all_parts(self) -> None:
        for part in self.build.parts:
            rep = validate_mesh_integrity(part.mesh, material=part.material)
            self.assertTrue(rep["ok"], f"{part.name}: {rep}")

    def test_ao_baked_and_bounded(self) -> None:
        for part in self.build.parts:
            self.assertEqual(len(part.ao), len(part.mesh.vertices), part.name)
            self.assertTrue(all(0.0 < a <= 1.0 for a in part.ao), part.name)
        # Nostril cavity AO is dark (round-1 table <= 0.25).
        nostril = [p for n, p in self.parts.items() if "nostril" in n]
        if nostril:
            self.assertLessEqual(max(nostril[0].ao), 0.25)

    def test_ear_span_and_collar_gap(self) -> None:
        ears = [p for n, p in self.parts.items() if n.startswith("ear_")]
        if ears:
            xs = [abs(v[0]) for p in ears for v in p.mesh.vertices]
            self.assertGreater(max(xs), 0.075)  # ears stand proud
        collar = self.parts["garment_collar"]
        xs = [abs(v[0]) for v in collar.mesh.vertices]
        self.assertLess(max(xs), 0.14)  # hug-neck, not trap disc

    def test_groom_metrics_measured(self) -> None:
        metrics = groom_metrics(self.build.parts)
        self.assertGreater(metrics["strand_count"], 100)
        self.assertGreater(metrics["orientation_coherence"], 0.5)
        self.assertGreaterEqual(metrics["baby_hair_ratio"], 0.0)

    def test_ssss_kernel_and_mask(self) -> None:
        for sigma in (2.25, 0.82, 0.36):
            self.assertAlmostEqual(sum(ssss_kernel(sigma)), 1.0, places=6)
        rgba = bytes([200, 120, 90, 255] * 16)
        mask = bytearray([1] * 16)
        out = apply_ssss(rgba, 4, 4, mask)
        self.assertEqual(len(out), len(rgba))

    def test_neural_skin_adapter_honest(self) -> None:
        rest = [(0.0, 0.0, 0.0), (0.01, 0.0, 0.0)]
        target = [(0.0, -0.005, 0.002), (0.01, -0.004, 0.001)]
        coarse = coarse_soft_tissue_step(rest, target)
        self.assertEqual(len(coarse), 2)
        result = evaluate_deformation(rest, [(target, target)])
        self.assertIn("coarse_rmse_m", result)
        with self.assertRaises(ValueError):
            generated_skin_map_provenance(
                generator="x", licence="unknown scraped", seed=1)


if __name__ == "__main__":
    unittest.main()
