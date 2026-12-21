"""Deterministic tests for conformal / action_cache / dsse / gepa."""

import base64
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from software_factory.action_cache import ActionCache, action_key
from software_factory.conformal import (
    calibrate,
    checker_gate,
    conformal_quantile,
    empirical_coverage,
)
from software_factory.dsse import (
    RECEIPT_PAYLOAD_TYPE,
    attest_receipt,
    decode_payload,
    pae,
    sign_envelope,
    verify_and_extract,
    verify_envelope,
    verify_receipt_attestation,
)
from software_factory.gepa import (
    Candidate,
    best_candidate,
    dominates,
    pareto_frontier,
    reflective_mutation_packet,
    select_parent,
    select_ucb,
    selection_weights,
)


class ConformalTests(unittest.TestCase):
    def test_finite_sample_correction_rank(self):
        # n=9, alpha=0.1 -> rank ceil(10*0.9)=9 -> max score, not the naive
        # 90th percentile (which would interpolate below the max).
        cal = calibrate([0.1 * i for i in range(1, 10)], alpha=0.1)
        self.assertEqual(cal.rank, 9)
        self.assertAlmostEqual(cal.threshold, 0.9)
        self.assertAlmostEqual(cal.coverage_target, 0.9)
        self.assertFalse(cal.is_trivial)

    def test_unsorted_scores_and_quantile_helper(self):
        self.assertEqual(conformal_quantile([5.0, 1.0, 3.0], alpha=0.5), 3.0)

    def test_too_little_data_is_trivial_not_overconfident(self):
        # n=4, alpha=0.1 -> rank ceil(5*0.9)=5 > n -> inf threshold.
        cal = calibrate([0.1, 0.2, 0.3, 0.4], alpha=0.1)
        self.assertTrue(math.isinf(cal.threshold))
        self.assertTrue(cal.is_trivial)
        self.assertTrue(cal.accepts(1e9))
        receipt = cal.receipt()
        self.assertIsNone(receipt["threshold"])
        self.assertTrue(receipt["threshold_is_inf"])
        json.dumps(receipt)  # must stay JSON-serialisable

    def test_empirical_coverage_on_calibration_meets_target(self):
        scores = [i / 100 for i in range(100)]
        cal = calibrate(scores, alpha=0.1)
        self.assertGreaterEqual(empirical_coverage(scores, cal.threshold), 0.9)

    def test_checker_gate_accept_reject_and_receipt_hash(self):
        cal = calibrate([0.1 * i for i in range(1, 20)], alpha=0.1)
        ok = checker_gate(0.5, cal, checker="hqi")
        bad = checker_gate(99.0, cal, checker="hqi")
        self.assertEqual(ok["decision"], "accept")
        self.assertEqual(bad["decision"], "reject")
        self.assertIn("exchangeability", ok["calibration"]["guarantee"])
        body = {k: v for k, v in ok.items() if k != "receipt_sha256"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(ok["receipt_sha256"], hashlib.sha256(canonical).hexdigest())
        json.dumps(ok)

    def test_validation(self):
        with self.assertRaises(ValueError):
            calibrate([], alpha=0.1)
        with self.assertRaises(ValueError):
            calibrate([0.1], alpha=0.0)
        with self.assertRaises(ValueError):
            calibrate([0.1], alpha=1.0)
        with self.assertRaises(ValueError):
            calibrate([float("nan")], alpha=0.1)
        with self.assertRaises(TypeError):
            calibrate([True], alpha=0.1)


class ActionCacheTests(unittest.TestCase):
    def test_key_deterministic_and_sensitive(self):
        base = action_key({"a.py": b"x=1", "b.py": b"y=2"}, ["python", "-m", "build"])
        reordered = action_key({"b.py": b"y=2", "a.py": b"x=1"}, ["python", "-m", "build"])
        self.assertEqual(base, reordered)
        self.assertEqual(len(base), 64)
        self.assertNotEqual(base, action_key({"a.py": b"x=2", "b.py": b"y=2"},
                                             ["python", "-m", "build"]))
        self.assertNotEqual(base, action_key({"a.py": b"x=1", "b.py": b"y=2"},
                                             ["python", "-m", "test"]))
        self.assertNotEqual(base, action_key({"a.py": b"x=1", "b.py": b"y=2"},
                                             ["python", "-m", "build"],
                                             env={"MODE": "fast"}))
        self.assertNotEqual(base, action_key({"a.py": b"x=1", "b.py": b"y=2"},
                                             ["python", "-m", "build"],
                                             tool_version="2"))
        # Field-boundary ambiguity must not collide.
        self.assertNotEqual(action_key({"ab": b"c"}, "run"),
                            action_key({"a": b"bc"}, "run"))

    def test_key_from_path_uses_content_not_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            one = Path(tmp) / "one" / "atlas.png"
            two = Path(tmp) / "two" / "atlas.png"
            one.parent.mkdir(); two.parent.mkdir()
            one.write_bytes(b"pixels"); two.write_bytes(b"pixels")
            self.assertEqual(action_key({"atlas": one}, "bake"),
                             action_key({"atlas": two}, "bake"))

    def test_put_get_round_trip_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ActionCache(Path(tmp) / "cache")
            key = ActionCache.key_for({"in": b"data"}, "render --final")
            self.assertIsNone(cache.get(key))
            stored = cache.put(key, b"result-bytes", {"exit_code": 0})
            self.assertEqual(stored.sha256, hashlib.sha256(b"result-bytes").hexdigest())
            hit = cache.get(key)
            self.assertIsNotNone(hit)
            self.assertEqual(hit.data, b"result-bytes")
            self.assertEqual(hit.metadata, {"exit_code": 0})
            self.assertIn(key, cache)
            stats = cache.stats()
            self.assertEqual((stats["hits"], stats["misses"], stats["puts"]), (1, 1, 1))
            self.assertAlmostEqual(stats["hit_rate"], 0.5)
            # A fresh instance over the same dir still hits (disk-backed).
            self.assertEqual(ActionCache(Path(tmp) / "cache").get(key).data, b"result-bytes")

    def test_corrupt_entry_is_evicted_never_served(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ActionCache(tmp)
            key = action_key({"in": b"data"}, "bake")
            cache.put(key, b"good")
            data_path = Path(tmp) / key[:2] / f"{key}.bin"
            data_path.write_bytes(b"tampered!")
            self.assertIsNone(cache.get(key))
            self.assertEqual(cache.stats()["corruptions"], 1)
            self.assertNotIn(key, cache)
            cache.put(key, b"good-again")
            self.assertEqual(cache.get(key).data, b"good-again")

    def test_get_or_compute_runs_producer_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ActionCache(tmp)
            key = action_key({"in": b"data"}, "bake")
            calls = []
            entry, was_hit = cache.get_or_compute(
                key, lambda: calls.append(1) or b"computed")
            self.assertFalse(was_hit)
            entry2, was_hit2 = cache.get_or_compute(
                key, lambda: calls.append(1) or b"other")
            self.assertTrue(was_hit2)
            self.assertEqual(entry.data, entry2.data)
            self.assertEqual(len(calls), 1)

    def test_bad_key_and_bad_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ActionCache(tmp)
            with self.assertRaises(ValueError):
                cache.get("../../etc/passwd")
            with self.assertRaises(TypeError):
                cache.put(action_key({}, "x"), b"y", {"bad": object()})


class DsseTests(unittest.TestCase):
    KEY = b"test-key-supplied-by-caller"

    def test_pae_encoding_exact(self):
        self.assertEqual(pae("application/json", b"{}"),
                         b"DSSEv1 16 application/json 2 {}")

    def test_sign_verify_round_trip(self):
        envelope = sign_envelope({"verdict": "pass"}, self.KEY, keyid="factory-1")
        self.assertEqual(envelope["payloadType"], "application/json")
        self.assertEqual(envelope["signatures"][0]["keyid"], "factory-1")
        self.assertTrue(verify_envelope(envelope, self.KEY))
        self.assertEqual(decode_payload(envelope, self.KEY), {"verdict": "pass"})
        self.assertEqual(verify_and_extract(envelope, self.KEY),
                         b'{"verdict":"pass"}')

    def test_tamper_wrong_key_and_type_mismatch_fail(self):
        envelope = sign_envelope(b"payload", self.KEY, payload_type="text/plain")
        self.assertFalse(verify_envelope(envelope, b"other-key"))
        self.assertFalse(verify_envelope(
            envelope, self.KEY, expected_payload_type="application/json"))
        tampered = dict(envelope)
        tampered["payload"] = base64.b64encode(b"payloae").decode()
        self.assertFalse(verify_envelope(tampered, self.KEY))
        retyped = dict(envelope, payloadType="application/json")
        self.assertFalse(verify_envelope(retyped, self.KEY))
        with self.assertRaises(ValueError):
            verify_and_extract(tampered, self.KEY)

    def test_malformed_envelopes_fail_closed(self):
        self.assertFalse(verify_envelope({}, self.KEY))
        self.assertFalse(verify_envelope({"payloadType": "x", "payload": "!!",
                                          "signatures": [{"sig": "AA=="}]}, self.KEY))
        with self.assertRaises(ValueError):
            sign_envelope(b"x", b"")
        with self.assertRaises(TypeError):
            sign_envelope(b"x", "not-bytes")  # type: ignore[arg-type]

    def test_receipt_attestation_round_trip(self):
        receipt = {"work_order_id": "WO-1", "verdict": "pass", "gates": 3}
        envelope = attest_receipt(receipt, self.KEY, keyid="factory-1")
        self.assertEqual(envelope["payloadType"], RECEIPT_PAYLOAD_TYPE)
        self.assertEqual(verify_receipt_attestation(envelope, self.KEY), receipt)

    def test_receipt_attestation_rejects_swapped_predicate(self):
        # Even a validly signed envelope fails if the subject digest does
        # not match the predicate (forged statement, real key misuse aside,
        # this pins the digest check itself).
        statement = {
            "_type": "https://in-toto.io/Statement/v1",
            "subject": [{"name": "receipt", "digest": {"sha256": "0" * 64}}],
            "predicateType": "https://software-factory.local/receipt/v1",
            "predicate": {"work_order_id": "WO-9"},
        }
        envelope = sign_envelope(statement, self.KEY,
                                 payload_type=RECEIPT_PAYLOAD_TYPE)
        self.assertTrue(verify_envelope(envelope, self.KEY))
        with self.assertRaises(ValueError):
            verify_receipt_attestation(envelope, self.KEY)


def _pool():
    return [
        Candidate("generalist", "check everything", {"a": 0.8, "b": 0.8, "c": 0.8}),
        Candidate("specialist", "check a deeply", {"a": 1.0, "b": 0.4, "c": 0.4}),
        Candidate("dominated", "check weakly", {"a": 0.7, "b": 0.7, "c": 0.7}),
    ]


class GepaTests(unittest.TestCase):
    def test_pareto_frontier_keeps_specialist_drops_dominated(self):
        frontier = pareto_frontier(_pool())
        self.assertEqual([c.id for c in frontier], ["generalist", "specialist"])
        pool = _pool()
        self.assertTrue(dominates(pool[0], pool[2]))
        self.assertFalse(dominates(pool[0], pool[1]))
        self.assertFalse(dominates(pool[1], pool[0]))

    def test_equal_candidates_both_survive(self):
        twins = [Candidate("one", "x", {"a": 1.0}), Candidate("two", "y", {"a": 1.0})]
        self.assertEqual(len(pareto_frontier(twins)), 2)

    def test_selection_weights_sum_to_one_and_zero_for_dominated(self):
        weights = selection_weights(_pool())
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(weights["dominated"], 0.0)
        # generalist wins b,c (2/3); specialist wins a (1/3).
        self.assertAlmostEqual(weights["generalist"], 2 / 3)
        self.assertAlmostEqual(weights["specialist"], 1 / 3)

    def test_select_parent_deterministic_and_never_dominated(self):
        pool = _pool()
        picks = [select_parent(pool, seed=7, round_index=r).id for r in range(30)]
        again = [select_parent(pool, seed=7, round_index=r).id for r in range(30)]
        self.assertEqual(picks, again)
        self.assertNotIn("dominated", picks)
        self.assertIn("specialist", picks)  # specialists keep selection mass

    def test_select_ucb_explores_under_pulled_frontier(self):
        pool = _pool()
        fresh = select_ucb(pool, {"generalist": 0, "specialist": 0}, exploration=0.1)
        self.assertEqual(fresh.id, "generalist")  # merit wins when counts tie
        explored = select_ucb(pool, {"generalist": 50, "specialist": 0},
                              exploration=1.0)
        self.assertEqual(explored.id, "specialist")
        with self.assertRaises(ValueError):
            select_ucb(pool, {"generalist": -1})

    def test_best_candidate_and_validation(self):
        self.assertEqual(best_candidate(_pool()).id, "generalist")
        with self.assertRaises(ValueError):
            pareto_frontier([])
        with self.assertRaises(ValueError):
            pareto_frontier([Candidate("x", "x", {"a": 1.0}),
                             Candidate("y", "y", {"b": 1.0})])
        with self.assertRaises(ValueError):
            Candidate("x", "x", {})
        with self.assertRaises(ValueError):
            Candidate("x", "x", {"a": float("inf")})

    def test_reflective_mutation_packet(self):
        candidate = _pool()[1]  # specialist: strong a, weak b/c
        packet = reflective_mutation_packet(candidate, [
            {"instance": "b", "feedback": "missed edge case",
             "expected": "reject", "actual": "accept"},
            {"instance": "c", "feedback": "too slow"},
            "general: verbose output",
        ])
        self.assertEqual(packet["candidate_id"], "specialist")
        self.assertEqual(packet["strengths"][0]["instance"], "a")
        self.assertEqual(packet["failures_total"], 3)
        # Worst-scored failures first (b/c at 0.4 before unscored general).
        self.assertEqual([f["instance"] for f in packet["failures"][:2]], ["b", "c"])
        prompt = packet["prompt"]
        self.assertIn("missed edge case", prompt)
        self.assertIn("expected: reject", prompt)
        self.assertIn("preserve", prompt)
        json.dumps(packet)

    def test_mutation_packet_caps_failures(self):
        candidate = _pool()[0]
        failures = [{"instance": "a", "feedback": f"f{i}", "score": i / 10}
                    for i in range(20)]
        packet = reflective_mutation_packet(candidate, failures, max_failures=3)
        self.assertEqual(len(packet["failures"]), 3)
        self.assertEqual(packet["failures_total"], 20)
        self.assertEqual(packet["failures"][0]["feedback"], "f0")


if __name__ == "__main__":
    unittest.main()
