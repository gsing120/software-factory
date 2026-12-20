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


if __name__ == "__main__":
    unittest.main()
