"""WP4: every MCP tool calls its lane with arguments that lane accepts."""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path

from software_factory.cli import main
from software_factory.mcp_server import TOOLS


def _package_calls(handler: object) -> list[tuple[str, ast.Call]]:
    """``(module.name, call)`` for each call to a name the handler imports from the package."""
    tree = ast.parse(inspect.getsource(handler))
    imported = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 1
        for alias in node.names
    }
    return [
        (".".join(imported[node.func.id]), node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imported
    ]


class McpBindingTests(unittest.TestCase):
    def test_every_tool_call_binds(self) -> None:
        checked = 0
        for name, tool in TOOLS.items():
            for target, call in _package_calls(tool["handler"]):
                module, attr = target.rsplit(".", 1)
                signature = inspect.signature(getattr(importlib.import_module(f"software_factory.{module}"), attr))
                if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                    continue
                with self.subTest(tool=name, call=target):
                    signature.bind_partial(*[None] * len(call.args), **{k.arg: None for k in call.keywords})
                    checked += 1
        self.assertGreater(checked, 30)

    def test_every_tool_declares_writes(self) -> None:
        for name, tool in TOOLS.items():
            self.assertIsInstance(tool.get("writes"), bool, name)
        for name in ("loops_run", "sandbox_run", "human_create", "anything_record", "render_pathtrace"):
            self.assertTrue(TOOLS[name]["writes"], name)
        for name in ("recall_query", "heal_report", "shield_scan", "doctor"):
            self.assertFalse(TOOLS[name]["writes"], name)

    def test_loops_run_and_verify_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "spec.json"
            spec.write_text(json.dumps({"name": "t", "goal": "g", "max_iterations": 1}), encoding="utf-8")
            ran = TOOLS["loops_run"]["handler"]({"spec_path": str(spec), "signing_key": "k"})
            self.assertIsInstance(ran, dict)
            verified = TOOLS["loops_verify"]["handler"]({"receipt": ran.get("receipt", ran), "signing_key": "k"})
            self.assertEqual(verified["tool"], "rattle-loops")


class CliExportTests(unittest.TestCase):
    def test_glb_export_writes_a_glb_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "x.glb"
            self.assertEqual(main(["model", "eval", "box(10,10,10)", "--out", str(out)]), 0)
            self.assertEqual(out.read_bytes()[:4], b"glTF")


if __name__ == "__main__":
    unittest.main()
