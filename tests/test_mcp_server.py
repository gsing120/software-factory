import io
import json
import unittest

from software_factory.mcp_server import handle_message, serve


class McpServerTests(unittest.TestCase):
    def test_discover_new_protocol(self):
        res = handle_message({"jsonrpc": "2.0", "id": 1, "method": "server/discover",
                              "params": {"_meta": {"protocolVersion": "2026-07-28"}}})
        self.assertEqual(res["result"]["protocolVersion"], "2026-07-28")
        self.assertEqual(res["result"]["resultType"], "complete")

    def test_initialize_legacy(self):
        res = handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(res["result"]["protocolVersion"], "2024-11-05")

    def test_tools_list_and_call(self):
        res = handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                              "params": {"_meta": {"protocolVersion": "2026-07-28"}}})
        names = [t["name"] for t in res["result"]["tools"]]
        self.assertIn("recall_query", names)
        self.assertIn("ttlMs", res["result"])
        call = handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                               "params": {"name": "heal_classify",
                                          "arguments": {"failure": "401 unauthorized, login required"}}})
        self.assertFalse(call["result"]["isError"])
        self.assertEqual(call["result"]["structuredContent"]["category"], "auth")
        self.assertTrue(call["result"]["structuredContent"]["needs_human"])

    def test_mesh_tool_and_unknown_tool(self):
        call = handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                               "params": {"name": "mesh_eval",
                                          "arguments": {"pipe": "box(4,2,0.4) | bevel(0.08)"}}})
        self.assertEqual(call["result"]["structuredContent"]["verdict"], "win")
        bad = handle_message({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                              "params": {"name": "nope", "arguments": {}}})
        self.assertIn("error", bad)

    def test_stdio_roundtrip(self):
        lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "recall_query",
                                   "arguments": {"query": "heal itself", "repo": "."}}}),
        ]) + "\n"
        out = io.StringIO()
        self.assertEqual(serve(io.StringIO(lines), out), 0)
        responses = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(responses), 2)
        self.assertFalse(responses[1]["result"]["isError"])

    def test_new_ecosystem_and_lane_mcp_tools(self):
        listed = handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertTrue({"unslop_scan", "browse_page", "shield_scan", "scene_render"}.issubset(names))

        # unslop_scan on clean diff
        diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ a/a.py\n@@ -0,0 +1,2 @@\n+def add(a: int, b: int) -> int:\n+    return a + b\n"
        r_unslop = handle_message({"jsonrpc": "2.0", "id": 11, "method": "tools/call",
                                   "params": {"name": "unslop_scan", "arguments": {"diff_text": diff}}})
        self.assertFalse(r_unslop["result"]["isError"])
        self.assertTrue(r_unslop["result"]["structuredContent"]["ok"])

        # browse_page on inline HTML
        html = "<html><head><title>Demo</title></head><body><h1>Hi</h1><a href='https://example.com'>Ok</a></body></html>"
        r_browse = handle_message({"jsonrpc": "2.0", "id": 12, "method": "tools/call",
                                   "params": {"name": "browse_page",
                                              "arguments": {"target": html, "mode": "links", "allow_network": False}}})
        self.assertFalse(r_browse["result"]["isError"])
        self.assertEqual(r_browse["result"]["structuredContent"]["verdict"], "win")
        self.assertIn("payload_sha256", r_browse["result"]["structuredContent"]["receipt"])

        # shield_scan on XSS sink
        r_shield = handle_message({"jsonrpc": "2.0", "id": 13, "method": "tools/call",
                                   "params": {"name": "shield_scan",
                                              "arguments": {"text": "el.innerHTML = userInput;\n", "filename": "app.js"}}})
        self.assertFalse(r_shield["result"]["isError"])
        self.assertEqual(r_shield["result"]["structuredContent"]["verdict"], "blocked")
        self.assertGreaterEqual(r_shield["result"]["structuredContent"]["findings_count"], 1)

        # scene_render on 3D teardown prompt
        r_scene = handle_message({"jsonrpc": "2.0", "id": 14, "method": "tools/call",
                                  "params": {"name": "scene_render",
                                             "arguments": {"sentence": "Exploded teardown of a compact drone camera"}}})
        self.assertFalse(r_scene["result"]["isError"])
        sc = r_scene["result"]["structuredContent"]
        self.assertEqual(sc["verdict"], "win")
        self.assertTrue(sc["mesh_contract"]["stats"]["watertight"])
        self.assertIn("<svg", sc["svg"])

    def test_decay_sandbox_anything_mcp_tools(self):
        import tempfile
        from pathlib import Path

        listed = handle_message({"jsonrpc": "2.0", "id": 20, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertTrue({"decay_context", "sandbox_run", "anything_record", "anything_verify"}.issubset(names))

        # decay_context: frequent item kept, stale pollution item evicted
        r_decay = handle_message({
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {
                "name": "decay_context",
                "arguments": {
                    "current_turn": 24,
                    "half_life": 6.0,
                    "threshold": 0.20,
                    "max_tokens": 500,
                    "items": [
                        {"key": "active:payments", "text": "Transfer balance conservation contract.", "last_turn": 23, "access_count": 8},
                        {"key": "stale:notes", "text": "Abandoned spike from turn one. " * 20, "last_turn": 1, "access_count": 1},
                    ],
                },
            },
        })
        self.assertFalse(r_decay["result"]["isError"])
        dc = r_decay["result"]["structuredContent"]
        self.assertIn("active:payments", dc["kept_keys"])
        self.assertIn("stale:notes", dc["evicted_keys"])
        self.assertGreater(dc["tokens_saved"], 0)
        self.assertIn("payload_sha256", dc["receipt"])

        # sandbox_run: isolated execution with network=none and signed receipt
        with tempfile.TemporaryDirectory() as td:
            r_sb = handle_message({
                "jsonrpc": "2.0", "id": 22, "method": "tools/call",
                "params": {
                    "name": "sandbox_run",
                    "arguments": {
                        "command": "python3 -c \"print('sandbox-ok')\"",
                        "repo": td,
                        "filesystem": "workspace",
                        "network": "none",
                        "use_worktree": False,
                    },
                },
            })
            self.assertFalse(r_sb["result"]["isError"])
            sb = r_sb["result"]["structuredContent"]
            self.assertEqual(sb["verdict"], "win")
            self.assertIn("sandbox-ok", sb["stdout"])
            self.assertIn("payload_sha256", sb["receipt"])

            # anything_record + anything_verify
            mod = Path(td) / "legacy_math.py"
            mod.write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
            r_rec = handle_message({
                "jsonrpc": "2.0", "id": 23, "method": "tools/call",
                "params": {
                    "name": "anything_record",
                    "arguments": {
                        "module": str(mod),
                        "workload_calls": [
                            {"function": "double", "args": [3], "kwargs": {}},
                            {"function": "double", "args": [7], "kwargs": {}},
                        ],
                        "extract_contract": True,
                    },
                },
            })
            self.assertFalse(r_rec["result"]["isError"])
            rec = r_rec["result"]["structuredContent"]
            self.assertEqual(rec["verdict"], "win")
            self.assertEqual(len(rec["traces"]), 2)
            self.assertIn("extracted_contract", rec)

            r_ver = handle_message({
                "jsonrpc": "2.0", "id": 24, "method": "tools/call",
                "params": {
                    "name": "anything_verify",
                    "arguments": {
                        "recording": rec,
                        "piece": "double",
                        "candidate_code": "def double(x: int) -> int:\n    return x + x\n",
                    },
                },
            })
            self.assertFalse(r_ver["result"]["isError"])
            ver = r_ver["result"]["structuredContent"]
            self.assertEqual(ver["verdict"], "win")
            self.assertTrue(ver["counted"])
            self.assertEqual(ver["traces_matched"], 2)

    def test_loops_demo_mcp_tool(self):
        listed = handle_message({"jsonrpc": "2.0", "id": 30, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertIn("loops_demo", names)

        r_loops = handle_message({
            "jsonrpc": "2.0", "id": 31, "method": "tools/call",
            "params": {"name": "loops_demo", "arguments": {}},
        })
        self.assertFalse(r_loops["result"]["isError"])
        ld = r_loops["result"]["structuredContent"]
        self.assertEqual(ld["verdict"], "win")
        self.assertTrue(ld["checks"]["half_done_rejected"])
        self.assertTrue(ld["checks"]["final_done"])
        self.assertTrue(ld["checks"]["all_criteria_verified"])
        self.assertTrue(ld["checks"]["budget_exhaustion_rejected"])
        self.assertTrue(ld["checks"]["chain_verified"])
        self.assertTrue(ld["checks"]["receipt_verified"])
        self.assertTrue(ld["checks"]["tamper_detected"])
        self.assertTrue(ld["checks"]["forged_done_rejected"])
        self.assertGreater(ld["checks"]["heal_lessons_recorded"], 0)

    def test_human_mcp_tools(self):
        import tempfile
        from pathlib import Path

        listed = handle_message({"jsonrpc": "2.0", "id": 40, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertTrue(
            {"human_create", "human_match", "human_render", "human_verify"}.issubset(names)
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            create_dir = root / "created"
            render_dir = root / "rendered"
            match_dir = root / "matched"

            # 1. human_create
            r_create = handle_message({
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": {
                    "name": "human_create",
                    "arguments": {
                        "sentence": "34-year-old Kenyan astrophysicist, warm confident smile, coiled short hair, charcoal wool blazer over rust turtleneck, Rembrandt studio portrait",
                        "out_dir": str(create_dir),
                        "tier": "auto",
                        "subdiv_level": 1,
                        "texture_res": 128,
                        "outfits": 5,
                        "expressions": 10,
                    },
                },
            })
            self.assertFalse(r_create["result"]["isError"], r_create)
            hc = r_create["result"]["structuredContent"]
            self.assertEqual(hc["verdict"], "win")
            self.assertTrue(hc["receipt_verified"])
            self.assertIn("quality_report", hc)
            self.assertIn("files", hc)
            self.assertGreater(hc["timing_s"], 0.0)
            dna_path = hc["files"]["dna"]
            receipt_path = hc["files"]["receipt"]
            self.assertTrue(Path(dna_path).is_file())
            self.assertTrue(Path(receipt_path).is_file())

            # 2. human_render
            r_render = handle_message({
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "human_render",
                    "arguments": {
                        "dna_path": dna_path,
                        "pose": "a_pose",
                        "expression": "warm_smile",
                        "light": "rembrandt",
                        "camera": "85mm_portrait",
                        "out_dir": str(render_dir),
                    },
                },
            })
            self.assertFalse(r_render["result"]["isError"], r_render)
            hr = r_render["result"]["structuredContent"]
            self.assertEqual(hr["verdict"], "win")
            self.assertIn("quality_report", hr)
            self.assertIn("files", hr)
            self.assertGreater(hr["timing_s"], 0.0)
            rendered_png = hr["files"]["render"]
            self.assertTrue(Path(rendered_png).is_file())

            # 3. human_verify (with verify_proofs=True)
            r_verify = handle_message({
                "jsonrpc": "2.0",
                "id": 43,
                "method": "tools/call",
                "params": {
                    "name": "human_verify",
                    "arguments": {
                        "receipt_path": receipt_path,
                        "verify_proofs": True,
                    },
                },
            })
            self.assertFalse(r_verify["result"]["isError"], r_verify)
            hv = r_verify["result"]["structuredContent"]
            self.assertTrue(hv["verified"])
            self.assertTrue(hv["receipt_verified"])
            self.assertEqual(hv["verdict"], "win")
            self.assertTrue(hv["offline_safe"])
            self.assertIn("quality_report", hv)
            self.assertIn("files", hv)
            self.assertGreaterEqual(hv["timing_s"], 0.0)

            # 4. human_match on the rendered portrait PNG
            r_match = handle_message({
                "jsonrpc": "2.0",
                "id": 44,
                "method": "tools/call",
                "params": {
                    "name": "human_match",
                    "arguments": {
                        "reference_images": [rendered_png],
                        "sentence": "studio portrait, charcoal wool blazer",
                        "out_dir": str(match_dir),
                        "subdiv_level": 1,
                        "texture_res": 128,
                    },
                },
            })
            self.assertFalse(r_match["result"]["isError"], r_match)
            hm = r_match["result"]["structuredContent"]
            self.assertEqual(hm["verdict"], "win")
            self.assertTrue(hm["receipt_verified"])
            self.assertIsNotNone(hm.get("ref_report"))
            self.assertIn("quality_report", hm)
            self.assertIn("files", hm)
            self.assertGreater(hm["timing_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
