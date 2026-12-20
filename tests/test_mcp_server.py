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


if __name__ == "__main__":
    unittest.main()
