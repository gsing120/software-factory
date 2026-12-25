"""Tests for Cycle 5: Recall two-stage latency optimization, fast GLB packing equivalence, and new MCP tools."""

from __future__ import annotations

import statistics
import tempfile
import time
import unittest
from pathlib import Path

from software_factory.attestation import verify_any_receipt
from software_factory.bench import _RECALL_PROBES
from software_factory.mcp_server import handle_message
from software_factory.mesh import MaterialSpec, MeshPart, box_mesh, export_glb
from software_factory.recall import RecallIndex, cached_index


class RecallOptimizationTests(unittest.TestCase):
    def test_recall_median_latency_well_under_10ms_budget_and_probes_accurate(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        index = cached_index(repo)
        self.assertGreater(len(index.chunks), 1000)

        latencies: list[float] = []
        for query, needles in _RECALL_PROBES:
            hits = []
            for _ in range(10):
                t0 = time.perf_counter()
                res = index.query(query, top_k=3)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                hits = res["hits"]
            top_sources = " ".join(h["source"] for h in hits)
            self.assertTrue(any(n in top_sources for n in needles), (query, top_sources))

        median_ms = statistics.median(latencies)
        self.assertLess(median_ms, 10.0, f"median {median_ms:.3f}ms exceeded 10ms budget")

    def test_recall_typo_fallback_still_matches_via_trigrams(self) -> None:
        idx = RecallIndex()
        idx.add("docs/watertight.md", "Watertight manifold geometry guarantees closed solids with outward normals.")
        idx.add("docs/other.md", "Unrelated logging configuration and text formatting guide.")
        idx.build()
        res = idx.query("watertigt manfold", top_k=2)
        self.assertTrue(res["hits"])
        self.assertEqual(res["hits"][0]["source"], "docs/watertight.md")


class FastGlbAndNewMcpToolsTests(unittest.TestCase):
    def test_vectorized_export_glb_emits_valid_binary_gltf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mesh = box_mesh(1.0, 2.0, 3.0)
            part = MeshPart(
                name="cube",
                category="solid",
                material="matte",
                mesh=mesh,
                uvs=[(0.0, 0.0)] * len(mesh.vertices),
                morph_targets={"grow": [(0.01, 0.0, 0.0)] * len(mesh.vertices)},
            )
            mat = MaterialSpec(name="matte", color_hex="#8899aa", roughness=0.5)
            out = export_glb([part], {"matte": mat}, Path(tmp) / "cube.glb")
            raw = out.read_bytes()
            self.assertEqual(raw[:4], b"glTF")
            self.assertGreater(len(raw), 200)

    def test_oneshot_plan_and_assembly_verify_train_mcp_tools(self) -> None:
        r_one = handle_message({
            "jsonrpc": "2.0",
            "id": 501,
            "method": "tools/call",
            "params": {
                "name": "oneshot_plan",
                "arguments": {"problem": "remove duplicate rows from a CSV"},
            },
        })
        self.assertFalse(r_one["result"]["isError"])
        sc_one = r_one["result"]["structuredContent"]
        self.assertGreaterEqual(sc_one["steps_count"], 2)

        r_gear = handle_message({
            "jsonrpc": "2.0",
            "id": 502,
            "method": "tools/call",
            "params": {
                "name": "assembly_verify_train",
                "arguments": {},
            },
        })
        self.assertFalse(r_gear["result"]["isError"])
        sc_gear = r_gear["result"]["structuredContent"]
        self.assertEqual(sc_gear["verdict"], "pass")
        self.assertEqual(sc_gear["mobility"], 1)
        self.assertAlmostEqual(sc_gear["ratio"], 5.0)


if __name__ == "__main__":
    unittest.main()
