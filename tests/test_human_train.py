"""Tests for the iterative human training loop (human_train.py).

The optimizer tests use a fake quadratic objective so they run in
milliseconds; one real-evaluator smoke test builds/scores/renders the
actual figure at small settings.  The full-budget real run is a CLI
exercise (``sf human train``), not a unit test.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from software_factory.human_train import (
    PARAM_SPECS,
    HumanEvaluator,
    TrainConfig,
    baseline_params,
    baseline_vector,
    decode_vector,
    encode_params,
    load_checkpoint,
    pixel_metrics,
    pixel_penalty,
    save_checkpoint,
    sep_cma_optimize,
    train_human,
)


def _quadratic(target: float = 0.7):
    def evaluate(vector):
        return {
            "objective": -sum((v - target) ** 2 for v in vector),
            "hqi": 30.0,
            "verdict": "REJECT",
            "min_dimension": "D9",
            "dimensions": {f"D{i}": 20.0 for i in range(1, 11)},
            "params": decode_vector(vector),
        }
    return evaluate


class TestParameterVector(unittest.TestCase):
    def test_baseline_round_trips(self):
        params = baseline_params()
        self.assertEqual(params["build"]["subdiv_level"], 1)
        self.assertEqual(params["build"]["texture_res"], 128)
        self.assertEqual(params["build"]["groom_strands"], 1400)
        vector = encode_params(params)
        self.assertEqual(len(vector), len(PARAM_SPECS))
        for a, b in zip(vector, baseline_vector()):
            self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(decode_vector(vector), params)

    def test_decode_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            decode_vector([0.5, 0.5])

    def test_discrete_scales_decode_to_ints(self):
        params = decode_vector([1.0] * len(PARAM_SPECS))
        self.assertEqual(params["build"]["subdiv_level"], 3)
        self.assertEqual(params["build"]["texture_res"], 1024)
        self.assertIsInstance(params["build"]["groom_strands"], int)


class TestOptimizer(unittest.TestCase):
    def test_deterministic_for_fixed_seed(self):
        first = sep_cma_optimize(_quadratic(), [0.3] * len(PARAM_SPECS),
                                 budget=49, seed=3, population=12)
        second = sep_cma_optimize(_quadratic(), [0.3] * len(PARAM_SPECS),
                                  budget=49, seed=3, population=12)
        self.assertEqual(first["best"]["vector"], second["best"]["vector"])
        self.assertEqual(
            [e["objective"] for e in first["history"]],
            [e["objective"] for e in second["history"]],
        )

    def test_improves_and_logs_every_iteration(self):
        result = sep_cma_optimize(_quadratic(), [0.3] * len(PARAM_SPECS),
                                  budget=61, seed=3, population=12)
        self.assertTrue(result["improved"])
        self.assertGreater(result["objective_gain"], 0.0)
        self.assertEqual(result["iterations"], 61)
        self.assertEqual(len(result["history"]), 61)
        self.assertEqual(result["history"][0]["iteration"], 0)
        self.assertEqual(result["baseline"]["objective"],
                         result["history"][0]["objective"])
        # Best is never worse than the starting point.
        self.assertGreaterEqual(result["best"]["objective"],
                                result["baseline"]["objective"])
        self.assertIn(result["stop_reason"],
                      ("budget", "plateau", "step_collapsed"))

    def test_plateau_stops_early_on_flat_objective(self):
        def flat(vector):
            return {"objective": 1.0, "hqi": 30.0, "verdict": "REJECT",
                    "min_dimension": "D9",
                    "dimensions": {f"D{i}": 20.0 for i in range(1, 11)},
                    "params": decode_vector(vector)}

        result = sep_cma_optimize(flat, baseline_vector(), budget=500,
                                  seed=5, population=12, patience=2,
                                  max_restarts=0)
        self.assertLess(result["iterations"], 500)
        self.assertIn(result["stop_reason"], ("plateau", "step_collapsed"))
        self.assertFalse(result["improved"])


class TestPixelGuardrails(unittest.TestCase):
    def test_metrics_and_penalty_intervals(self):
        # 4x4 image: half skin-toned, half dark background.
        skin = bytes([200, 150, 110, 255])
        dark = bytes([10, 10, 12, 255])
        rgba = skin * 8 + dark * 8
        metrics = pixel_metrics(rgba, 4, 4)
        self.assertEqual(metrics["skin_frac"], 0.5)
        self.assertEqual(metrics["skin_red_excess"], 50.0)
        # Skin coverage 0.5 is outside the framing interval: penalized.
        self.assertGreater(pixel_penalty(metrics), 0.0)
        inside = dict(metrics, skin_frac=0.14, skin_saturation=80.0,
                      foreground_luma=70.0, highlight_clip_frac=0.0)
        self.assertEqual(pixel_penalty(inside), 0.0)


class TestCheckpoint(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        result = train_human(
            TrainConfig(seed=3, budget=25, population=12,
                        use_calibration=False),
            evaluator=_quadratic(),
        )
        with tempfile.TemporaryDirectory() as td:
            path = save_checkpoint(result, Path(td) / "checkpoint.json")
            loaded = load_checkpoint(path)
        self.assertEqual(loaded["best_params"], result["best"]["params"])
        self.assertEqual(loaded["best_hqi"], result["best"]["hqi"])
        self.assertEqual(loaded["summary"]["verdict"], "REJECT")
        json.dumps(loaded)  # checkpoint is plain JSON data


    def test_checkpoint_round_trip_discrete_vector(self):
        # A subdiv unit of 0.9 decodes to level 3 but re-encodes to
        # 1.0; checkpoint validation must compare decoded params.
        vector = baseline_vector()
        vector[0] = 0.9  # subdiv_level
        params = decode_vector(vector)
        self.assertEqual(params["build"]["subdiv_level"], 3)
        result = {
            "config": {}, "summary": {"verdict": "REJECT"},
            "best": {"vector": vector, "params": params,
                     "objective": 1.0, "hqi": 29.0,
                     "dimensions": {f"D{i}": 20.0 for i in range(1, 11)}},
            "baseline": {"params": baseline_params(), "hqi": 28.0},
            "iterations": 2, "stop_reason": "budget",
        }
        with tempfile.TemporaryDirectory() as td:
            path = save_checkpoint(result, Path(td) / "checkpoint.json")
            loaded = load_checkpoint(path)
        self.assertEqual(loaded["best_params"]["build"]["subdiv_level"], 3)


class TestRealEvaluatorSmoke(unittest.TestCase):
    def test_baseline_evaluation_is_real_and_cached(self):
        evaluator = HumanEvaluator(TrainConfig(
            use_calibration=False, render_width=96, render_height=120))
        result = evaluator(baseline_vector())
        # Structural proxy of the current figure: REJECT, D9 binding.
        self.assertEqual(result["verdict"], "REJECT")
        self.assertEqual(result["min_dimension"], "D9")
        self.assertGreater(result["hqi"], 20.0)
        self.assertLess(result["hqi"], 35.0)
        self.assertEqual(set(result["dimensions"]),
                         {f"D{i}" for i in range(1, 11)})
        self.assertGreater(result["evidence"]["total_triangles"], 50_000)
        self.assertFalse(result["cached"])
        again = evaluator(baseline_vector())
        self.assertTrue(again["cached"])
        self.assertEqual(again["objective"], result["objective"])


if __name__ == "__main__":
    unittest.main()
