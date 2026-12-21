"""Blind A/B Elo harness tests (Gemini round-1 renderer/A-B item)."""

import math
import tempfile
import unittest
from pathlib import Path

from software_factory.human_ab import (
    JudgmentLog,
    blind_win_rate_for_hqi,
    elo_ratings,
    make_blind_manifest,
    wilson_interval,
)
from software_factory.materials import _worley_pore_field


def _png(path: Path, payload: bytes) -> Path:
    path.write_bytes(b"\x89PNG" + payload)
    return path


class TestBlindManifest(unittest.TestCase):
    def test_judge_view_hides_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cand = _png(Path(td) / "ours.png", b"candidate")
            ref = _png(Path(td) / "ref.png", b"reference")
            pairs = make_blind_manifest([cand], [ref], seed=3)
            view = pairs[0].judge_view()
            self.assertEqual(set(view), {"pair_id", "left", "right"})
            self.assertNotIn("ours", str(view))
            self.assertNotIn("ref.png", str(view))

    def test_no_judgments_no_claim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cand = _png(Path(td) / "a.png", b"a")
            ref = _png(Path(td) / "b.png", b"b")
            pairs = make_blind_manifest([cand] * 5, [ref], seed=1)
            log = JudgmentLog({p.pair_id: p for p in pairs})
            self.assertIsNone(blind_win_rate_for_hqi(log))

    def test_elo_and_wilson_lower_bound_claim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cand = _png(Path(td) / "a.png", b"a")
            ref = _png(Path(td) / "b.png", b"b")
            pairs = make_blind_manifest([cand] * 25, [ref], seed=2)
            log = JudgmentLog({p.pair_id: p for p in pairs})
            for pair in pairs[:20]:
                log.record(pair.pair_id, pair.candidate_side)
            for pair in pairs[20:]:
                log.record(pair.pair_id, "tie")
            claim = blind_win_rate_for_hqi(log)
            self.assertIsNotNone(claim)
            assert claim is not None
            self.assertLess(claim["blind_win_rate"], claim["point_estimate"])
            self.assertGreater(claim["elo"]["candidate"], 1500.0)
            lo, hi = wilson_interval(22.5, 25)
            self.assertLess(lo, 0.9)
            self.assertGreater(hi, 0.9)
            self.assertEqual(elo_ratings(log)["candidate"],
                             claim["elo"]["candidate"])


class TestPoreFieldSpectrum(unittest.TestCase):
    def test_worley_field_has_high_frequency_energy(self) -> None:
        # Carbon-Medium FFT check, stdlib version: pore field must carry
        # real high-frequency power, not smooth blotches.
        res = 128
        field = _worley_pore_field(res, 42, seed=97)
        mean = sum(field) / len(field)
        var = sum((v - mean) ** 2 for v in field) / len(field)
        self.assertGreater(var, 0.005)
        # Lag-1 autocorrelation well below 1: pits are local, not blobs.
        num = 0.0
        for y in range(res):
            row = y * res
            for x in range(res - 1):
                num += (field[row + x] - mean) * (field[row + x + 1] - mean)
        autocorr = num / ((res * (res - 1)) * var)
        self.assertLess(autocorr, 0.92)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in field))
        self.assertTrue(math.isfinite(mean))


if __name__ == "__main__":
    unittest.main()
