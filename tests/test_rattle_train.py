from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from software_factory.rattle_train import (
    DEFAULT_SPEC, Checkpoint, TrainSpec, check_generated_equivalence,
    emit_rattle, forward, generated_constants, parse_rattle,
    promotion_is_allowed, smoke_train, teacher_row, transpile_pytorch,
)

ROOT = Path(__file__).resolve().parents[1]


class SpecContractTests(unittest.TestCase):
    def test_default_spec_valid_and_matches_gpu_max(self) -> None:
        self.assertEqual(DEFAULT_SPEC.validate(), [])
        self.assertEqual(len(DEFAULT_SPEC.regions), 17)
        self.assertEqual(DEFAULT_SPEC.dataset.train_n, 262_144)
        self.assertEqual(DEFAULT_SPEC.optimizer.epochs, 60)
        self.assertEqual(DEFAULT_SPEC.model.hidden_sweep, (24, 48, 96, 192))

    def test_invalid_specs_rejected(self) -> None:
        bad = replace(DEFAULT_SPEC, dataset=replace(
            DEFAULT_SPEC.dataset, student_renders_allowed=True))
        self.assertTrue(any("student" in e for e in bad.validate()))
        with self.assertRaises(ValueError):
            emit_rattle(bad)
        with self.assertRaises(ValueError):
            transpile_pytorch(bad)

    def test_rt_roundtrip_exact_and_deterministic(self) -> None:
        rt1, rt2 = emit_rattle(), emit_rattle()
        self.assertEqual(rt1, rt2)
        self.assertEqual(parse_rattle(rt1), DEFAULT_SPEC)
        self.assertIn("ensures promote", rt1)
        self.assertIn("ensures default_deny", rt1)

    def test_committed_lib_rt_matches_spec(self) -> None:
        lib = (ROOT / "rattle-train" / "src" / "lib.rt").read_text()
        self.assertEqual(lib, emit_rattle())
        self.assertEqual(parse_rattle(lib).spec_hash(), DEFAULT_SPEC.spec_hash())

    def test_hand_edited_rt_rejected_by_hash(self) -> None:
        rt = emit_rattle().replace("EPOCHS: u32 = 60", "EPOCHS: u32 = 61")
        with self.assertRaises(ValueError):
            parse_rattle(rt)


class GateTests(unittest.TestCase):
    def test_promotion_gate_boundaries(self) -> None:
        self.assertTrue(promotion_is_allowed(0.90, 1.0, None, 0))
        self.assertFalse(promotion_is_allowed(0.901, 1.0, None, 0))
        self.assertTrue(promotion_is_allowed(0.80, 1.0, 0.90, 0))   # <=0.97*0.90
        self.assertFalse(promotion_is_allowed(0.89, 1.0, 0.90, 0))  # beats ridge, not incumbent
        self.assertFalse(promotion_is_allowed(0.50, 1.0, None, 1))  # violations
        self.assertFalse(promotion_is_allowed(0.50, 0.0, None, 0))  # default deny

    def test_checkpoint_promote_and_rollback(self) -> None:
        ck = Checkpoint(spec_hash=DEFAULT_SPEC.spec_hash())
        r1 = ck.apply_candidate("hair", 0.80, 1.0, weights=[1])
        self.assertEqual(r1["action"], "promoted")
        r2 = ck.apply_candidate("hair", 0.79, 1.0, weights=[2])
        self.assertEqual(r2["action"], "rolled_back")  # 0.79 > 0.97*0.80
        self.assertEqual(ck.best["hair"]["weights"], [1])
        r3 = ck.apply_candidate("hair", 0.70, 1.0, weights=[3])
        self.assertEqual(r3["action"], "promoted")
        self.assertEqual(ck.best["hair"]["weights"], [3])
        json.loads(ck.to_json())  # serializable receipt


class TranspilerTests(unittest.TestCase):
    def test_generated_deterministic_and_equivalent(self) -> None:
        gen1, gen2 = transpile_pytorch(), transpile_pytorch()
        self.assertEqual(gen1, gen2)
        self.assertEqual(check_generated_equivalence(DEFAULT_SPEC, gen1), [])
        self.assertIn("DO NOT HAND-EDIT", gen1)
        self.assertIn(DEFAULT_SPEC.spec_hash(), gen1)

    def test_generated_constants_track_spec_change(self) -> None:
        spec = replace(DEFAULT_SPEC, hours=3.0,
                       optimizer=replace(DEFAULT_SPEC.optimizer, epochs=7))
        gen = transpile_pytorch(spec)
        self.assertEqual(check_generated_equivalence(spec, gen), [])
        self.assertEqual(generated_constants(gen)["EPOCHS"], 7)
        self.assertNotEqual(spec.spec_hash(), DEFAULT_SPEC.spec_hash())

    def test_equivalence_catches_tampering(self) -> None:
        gen = transpile_pytorch().replace("EPOCHS = 60", "EPOCHS = 61")
        self.assertTrue(check_generated_equivalence(DEFAULT_SPEC, gen))


class StdlibExecutorTests(unittest.TestCase):
    def test_teacher_row_shape_deterministic(self) -> None:
        x = [0.1 * i for i in range(18)]
        self.assertEqual(len(teacher_row(x, 0)), 80)
        self.assertEqual(teacher_row(x, 0), teacher_row(x, 0))
        self.assertNotEqual(teacher_row(x, 0), teacher_row(x, 1))

    def test_forward_matches_manual_silu_mlp(self) -> None:
        # Identity-ish tiny net: hidden=1 chain, check SiLU math.
        weights = [[[1.0]], [0.0], [[1.0]], [0.0], [[2.0]], [0.5]]
        import math
        silu = lambda v: v / (1 + math.exp(-v))
        self.assertAlmostEqual(forward(weights, [1.0])[0],
                               2.0 * silu(silu(1.0)) + 0.5)

    def test_smoke_train_deterministic_and_gated(self) -> None:
        a = smoke_train(epochs=5, n=256)
        b = smoke_train(epochs=5, n=256)
        self.assertEqual(a["rmse"], b["rmse"])
        self.assertEqual(a["ridge"], b["ridge"])
        self.assertEqual(a["promote"],
                         promotion_is_allowed(a["rmse"], a["ridge"], None, 0))
        self.assertEqual(len(forward(a["weights"], [0.0] * 18)), 80)
        self.assertEqual(a["backend"], "stdlib_smoke_proof_not_gpu")


if __name__ == "__main__":
    unittest.main()
