"""Clean-room Rust Blender MCP bridge: contract + security defaults.

Unit tests need no Blender. Integration test runs only when the release
binary and Blender are present (skips otherwise, never fakes a pass).
"""
import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRIDGE = ROOT / "rust-blender-bridge"
BIN = BRIDGE / "target" / "release" / "rust-blender-bridge"


class TestContract(unittest.TestCase):
    def test_files_and_licence(self):
        for name in ("Cargo.toml", "src/main.rs", "blender_bridge.py", "README.md"):
            self.assertTrue((BRIDGE / name).exists(), name)
        self.assertIn('license = "MIT"', (BRIDGE / "Cargo.toml").read_text())

    def test_security_defaults_in_source(self):
        rust = (BRIDGE / "src/main.rs").read_text()
        py = (BRIDGE / "blender_bridge.py").read_text()
        self.assertIn('exec: "off"', rust)               # exec off by default
        self.assertNotIn("TcpListener", rust)            # no TCP listener
        self.assertIn("AF_UNIX", py)                     # unix socket only
        self.assertIn("compare_digest", py)              # token checked
        self.assertIn("0o600", py)                       # socket perms
        self.assertIn("allowed_path", py)                # path allowlist
        self.assertIn("use_denoising = False", py)       # VM Blender, no OIDN

    def test_no_upstream_code_copied(self):
        for f in (BRIDGE / "src/main.rs", BRIDGE / "blender_bridge.py"):
            text = f.read_text()
            self.assertNotIn("EL4CTEO", text.replace(
                "no code copied from EL4CTEO/rust-blender-mcp", ""))


@unittest.skipUnless(BIN.exists(), "release binary not built")
class TestToolsList(unittest.TestCase):
    def test_typed_tools(self):
        out = subprocess.run([str(BIN), "--tools"], capture_output=True,
                             text=True, timeout=30)
        names = {t["name"] for t in json.loads(out.stdout)}
        self.assertTrue({"scene_info", "batch", "import_glb", "human_audit",
                         "set_shape_key", "render_preview", "export_glb",
                         "exec"} <= names)


@unittest.skipUnless(BIN.exists() and os.system("which blender >/dev/null") == 0,
                     "needs built binary + Blender")
class TestLiveBridge(unittest.TestCase):
    def test_scene_and_exec_refused(self):
        env = dict(os.environ, RBB_BRIDGE_PY=str(BRIDGE / "blender_bridge.py"))
        p = subprocess.Popen([str(BIN)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env=env)
        try:
            def req(i, name, args=None):
                p.stdin.write(json.dumps(
                    {"jsonrpc": "2.0", "id": i, "method": "tools/call",
                     "params": {"name": name, "arguments": args or {}}}) + "\n")
                p.stdin.flush()
                return json.loads(p.stdout.readline())
            scene = req(1, "scene_info")
            self.assertIn("result", scene)
            refused = req(2, "exec", {"code": "result = 1"})
            self.assertIn("error", refused)
            self.assertIn("exec is off", refused["error"]["message"])
            escape = req(3, "import_glb", {"path": "/etc/passwd"})
            self.assertIn("error", escape)
        finally:
            p.stdin.close()
            p.wait(timeout=30)


if __name__ == "__main__":
    unittest.main()
