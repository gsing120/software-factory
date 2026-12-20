from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from software_factory.config import ModelProfile
from software_factory.runners import AgyRunner, CommandRunner, MockRunner, parse_agy_output


class RunnerTests(unittest.TestCase):
    def test_agy_build_command(self) -> None:
        runner = AgyRunner()
        profile = ModelProfile(tier="coder", model_id="gemini-helium-medium", effort="medium")
        cmd = runner.build_command("/usr/local/bin/agy", profile, timeout_s=120, schema_path=Path("/tmp/s.json"))
        self.assertEqual(cmd[0], "/usr/local/bin/agy")
        self.assertIn("--print", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-helium-medium")
        self.assertEqual(cmd[cmd.index("--effort") + 1], "medium")
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertIn("--dangerously-skip-permissions", cmd)
        self.assertEqual(cmd[cmd.index("--json-schema") + 1], "/tmp/s.json")

    def test_parse_agy_output_envelope_and_fallback(self) -> None:
        profile = ModelProfile(
            tier="coder",
            model_id="gemini-helium-medium",
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
            cache_read_cost_per_1m=0.5,
        )
        envelope = json.dumps(
            {
                "result": json.dumps({"decision": "approve", "summary": "ok", "findings": []}),
                "usage": {"input_tokens": 1000, "output_tokens": 500, "cache_read_tokens": 200},
            }
        )
        text, parsed, usage = parse_agy_output(envelope, "hello", profile)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["decision"], "approve")
        self.assertEqual(usage.total_tokens, 1700)
        self.assertGreater(usage.cost_usd, 0.0)
        self.assertIn("approve", text)

        # Plain-text fallback estimates tokens
        plain_text, plain_parsed, plain_usage = parse_agy_output("plain non-json response", "12345678", profile)
        self.assertEqual(plain_text, "plain non-json response")
        self.assertIsNone(plain_parsed)
        self.assertGreater(plain_usage.input_tokens, 0)
        self.assertGreater(plain_usage.output_tokens, 0)

    def test_command_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmd = f'{sys.executable} -c "import sys, json; data=sys.stdin.read(); print(json.dumps(dict(echo=len(data))))"'
            runner = CommandRunner(cmd)
            profile = ModelProfile(tier="coder", model_id="m", effort="low")
            res = runner.run("hello world", Path(tmp), profile)
            self.assertTrue(res.ok, res.raw_stderr)
            self.assertEqual(res.parsed_json, {"echo": 11})

    def test_mock_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = MockRunner(plan_orders=[{"id": "WO-1", "title": "Init"}])
            profile = ModelProfile(tier="orchestrator", model_id="gemini-4-neon-high", effort="high")
            res = runner.run("plan", Path(tmp), profile, metadata={"role": "planner"})
            self.assertTrue(res.ok)
            self.assertEqual(res.parsed_json["orders"][0]["id"], "WO-1")


if __name__ == "__main__":
    unittest.main()
