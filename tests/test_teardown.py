"""Tests for Rattle Teardown: inventory, morphology matching, vendor/minified skip & contract surface."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from software_factory.mcp_server import handle_message
from software_factory.teardown import (
    analyze_feature,
    demo_teardown,
    extract_contract,
    inventory_repo,
    verify_teardown_receipt,
)


def _make_sample_repo(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "sampler.py").write_text(
        '''"""Semantic sampler module."""
import dataclasses
import enum
from typing import Literal

ModeName = Literal["fast", "accurate"]
SUPPORTED_MODES = frozenset({"relu", "linear"})
TILE_MAP = immutabledict({1001: "skin", 1002: "eye"})


class Mood(enum.IntEnum):
    HAPPY = 0
    SURPRISE = 1


@dataclasses.dataclass
class SamplerConfig:
    steps: int = dataclasses.field(default=16)
    tags: list[str] = dataclasses.field(default_factory=list)
    mode: Literal["auto", "manual"] = "auto"


def sample_mood(mood: Mood) -> int:
    return int(mood)
''',
        encoding="utf-8",
    )
    # Indirect Fire CLI script with command dict + dynamic __signature__ DEFAULTS
    (root / "run_cli.py").write_text(
        '''"""Indirect Fire entrypoint."""
import inspect
from pkg import sampler

DEFAULTS = {"steps": 100, "voxel_size": 0.025}


def train(data_dir: str, resume: bool = True, **training):
    return sampler.sample_mood(sampler.Mood.HAPPY)


train.__signature__ = inspect.signature(train).replace(
    parameters=[inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, default=v) for k, v in DEFAULTS.items()]
)


def view(model: str, port: int = 7861):
    return model


def main():
    commands = {"view": view}
    fn = commands["view"] if False else train
    Fire(fn)
''',
        encoding="utf-8",
    )
    # Unrelated example script with absl flags that should not pollute semantic-only queries
    (root / "examples").mkdir()
    (root / "examples" / "video_demo.py").write_text(
        '''"""Unrelated video example."""
from absl import flags
from pkg import sampler

FLAGS = flags.FLAGS
flags.DEFINE_string("video_input", "", "Input video path")
flags.DEFINE_integer("fps", 30, "Target frame rate")


def run_video():
    return sampler.sample_mood(sampler.Mood.HAPPY)
''',
        encoding="utf-8",
    )
    # Vendored directory and minified JS bundle (must be skipped by default)
    (root / "third_party" / "ext").mkdir(parents=True)
    (root / "third_party" / "ext" / "lib.py").write_text("SECRET_VENDOR = 1\ndef vendor_fn(): return 1\n", encoding="utf-8")
    (root / "web").mkdir()
    (root / "web" / "viewer.min.js").write_text("function a(){return 1;}" + "x" * 2000, encoding="utf-8")
    (root / "README.md").write_text("# Sample Repo\n\n## Semantic Sampling\nDetails.\n\n## Ghost Widget\nDocs only.\n", encoding="utf-8")


class TeardownTests(unittest.TestCase):
    def test_inventory_surface_vendor_and_minified_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)

            inv = inventory_repo(root)
            self.assertEqual(inv["verdict"], "win")
            self.assertIn("third_party", inv["vendored_dirs"])
            self.assertIn("web/viewer.min.js", inv["minified_files"])
            self.assertEqual(inv["metrics"]["copied_source_lines"], 0)
            ok, errs = verify_teardown_receipt(inv["receipt"])
            self.assertTrue(ok, errs)

            # Indirect Fire CLI flags + dynamic DEFAULTS extracted from run_cli.py
            self.assertIn("run_cli.py", inv["cli_entrypoints"])
            self.assertGreaterEqual(inv["metrics"]["cli_flags_count"], 6)
            # Enum + Literal vocabularies + frozenset/immutabledict constants extracted
            self.assertGreaterEqual(inv["metrics"]["enums_count"], 3)  # Mood + ModeName + SamplerConfig.mode
            self.assertGreaterEqual(inv["metrics"]["constants_count"], 2)

            # include_vendor=True includes third_party
            inv_vendor = inventory_repo(root, include_vendor=True)
            self.assertEqual(inv_vendor["vendored_dirs"], [])
            self.assertGreater(inv_vendor["metrics"]["source_files"], inv["metrics"]["source_files"])

    def test_morphology_matching_field_defaults_and_consumer_flag_precision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)

            # Query "sampling" matches "sampler.py" via stemmer
            fmap = analyze_feature(root, "sampling")
            self.assertEqual(fmap["verdict"], "win")
            paths = {f["path"] for f in fmap["files"]}
            self.assertIn("pkg/sampler.py", paths)

            surface = fmap["contract_surface"]
            # Dataclass field(default=16) and field(default_factory=list) unwrapped
            cfgs = {c["name"]: c["fields"] for c in surface["config_classes"]}
            self.assertIn("SamplerConfig", cfgs)
            by_name = {f["name"]: f for f in cfgs["SamplerConfig"]}
            self.assertEqual(by_name["steps"]["default"], "16")
            self.assertEqual(by_name["tags"]["default"], "<factory:list>")

            # Constants include frozenset & enum/mapping constants
            const_names = {c["name"] for c in surface["constants"]}
            self.assertIn("SUPPORTED_MODES", const_names)
            self.assertIn("TILE_MAP", const_names)

            # Consumer precision: top-level run_cli.py Fire flags included,
            # but unrelated nested examples/video_demo.py absl flags (--video_input, --fps) excluded!
            flag_names = {f["flag"] for f in surface["cli_flags"]}
            self.assertIn("--data_dir", flag_names)
            self.assertIn("--voxel_size", flag_names)
            self.assertIn("--port", flag_names)
            self.assertNotIn("--video_input", flag_names)
            self.assertNotIn("--fps", flag_names)

            # Contract draft surfaces flags, enums, constants, and config classes
            contract = extract_contract(fmap)
            contract_md = contract["contract_markdown"]
            self.assertIn("SamplerConfig", contract_md)
            self.assertIn("Mood", contract_md)
            self.assertIn("ModeName", contract_md)
            self.assertIn("TILE_MAP", contract_md)

    def test_suggestions_on_missing_feature_and_mcp_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)

            miss = analyze_feature(root, "ghost-widget")
            self.assertEqual(miss["verdict"], "rejected")
            suggested = [s["feature"] for s in miss["suggested_features"]]
            self.assertIn("Ghost Widget", suggested)

            res = handle_message({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "teardown_inventory", "arguments": {"repo": str(root)}},
            })
            self.assertFalse(res["result"]["isError"])
            sc = res["result"]["structuredContent"]
            self.assertEqual(sc["verdict"], "win")

    def test_self_demo_and_optional_external_repos(self) -> None:
        demo = demo_teardown(Path(".").resolve())
        self.assertEqual(demo["verdict"], "win")
        self.assertTrue(demo["checks"]["receipt_verified"])
        self.assertTrue(demo["checks"]["tamper_detected"])
        self.assertTrue(demo["checks"]["contract_guard_passed"])
        self.assertTrue(demo["checks"]["work_order_valid"])
        self.assertTrue(demo["checks"]["clean_room_verified"])
        self.assertEqual(demo["checks"]["receipt_errors"], [])

        # If GNM / 4DAnyone skill-scan clones exist locally, verify improved extraction on them
        gnm_dir = Path.home() / "workspace" / "skill-scan" / "gnm"
        if gnm_dir.is_dir():
            fmap = analyze_feature(gnm_dir, "semantic-sampler")
            self.assertEqual(fmap["verdict"], "win")
            self.assertEqual(fmap["metrics"]["cli_flags_count"], 0)
            self.assertGreaterEqual(fmap["metrics"]["enum_members_count"], 26)

        fda_dir = Path.home() / "workspace" / "skill-scan" / "4danyone"
        if fda_dir.is_dir():
            inv = inventory_repo(fda_dir)
            self.assertEqual(inv["verdict"], "win")
            self.assertIn("reconstruct.py", inv["cli_entrypoints"])
            self.assertGreaterEqual(inv["metrics"]["cli_flags_count"], 40)


if __name__ == "__main__":
    unittest.main()
