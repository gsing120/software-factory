"""Tests for Rattle Teardown: inventory, morphology matching, vendor/minified skip & contract surface."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from software_factory.mcp_server import handle_message
from software_factory.teardown import (
    analyze_feature,
    audit_teardown_completeness,
    check_clean_room_overlap,
    completeness_gate_is_win,
    demo_teardown,
    detect_repo_license,
    extract_contract,
    extract_feature_manifest,
    inventory_repo,
    render_completeness_markdown,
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

    def test_license_classifier_and_js_ts_surface(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LICENSE").write_text("GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n", encoding="utf-8")
            (root / "cli.ts").write_text(
                '''
export enum RenderMode {
    FAST = "fast",
    QUALITY = "quality",
}
export const MAX_SAMPLES = 64;
export interface RenderOptions {
    width: number;
    height?: number;
}
program.option("--output-dir <path>", "output").option("--fps <n>", "fps");
export function renderScene(opts: RenderOptions): number { return MAX_SAMPLES; }
''',
                encoding="utf-8",
            )
            lic = detect_repo_license(root)
            self.assertEqual(lic["license_id"], "GPL-3.0")
            self.assertEqual(lic["tier"], "copyleft_external_only")
            self.assertTrue(lic["external_only"])
            self.assertTrue(lic["clean_room_required"])

            manifest = extract_feature_manifest(root)
            ids = {it["id"] for it in manifest["items"]}
            self.assertIn("ENUM:RenderMode", ids)
            self.assertIn("CONST:MAX_SAMPLES", ids)
            self.assertIn("CFG:RenderOptions", ids)
            self.assertIn("FLAG:--output-dir", ids)
            self.assertIn("SYM:renderScene", ids)

            # Check real GNM / 4DAnyone Apache-2.0 detection if present
            gnm_dir = Path.home() / "workspace" / "skill-scan" / "gnm"
            if gnm_dir.is_dir():
                g_lic = detect_repo_license(gnm_dir)
                self.assertEqual(g_lic["license_id"], "Apache-2.0")
                self.assertEqual(g_lic["tier"], "permissive")

    def test_completeness_gate_passes_complete_port_and_blocks_gaps_stubs_and_plagiarism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            up = root / "upstream"
            up.mkdir()
            (up / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge\n", encoding="utf-8")
            (up / "engine.py").write_text(
                '''"""Upstream engine."""
import dataclasses
import enum

DEFAULT_LIMIT = 42


class Priority(enum.Enum):
    LOW = 1
    HIGH = 2


@dataclasses.dataclass
class EngineConfig:
    limit: int = 42
    strict: bool = True


def compute_score(values: list[float], scale: float = 1.0) -> float:
    if not values:
        raise ValueError("empty")
    total = 0.0
    for idx, val in enumerate(values):
        weight = 1.0 + (idx * 0.1)
        adjusted = val * scale * weight
        if adjusted > DEFAULT_LIMIT:
            adjusted = float(DEFAULT_LIMIT)
        total += adjusted
    return round(total / len(values), 4)
''',
                encoding="utf-8",
            )

            # 1. Complete clean-room target repo passes gate
            tgt = root / "target_ok"
            tgt.mkdir()
            (tgt / "rebuilt.py").write_text(
                '''"""Clean-room MIT attribution rebuild of upstream engine."""
import dataclasses
import enum

DEFAULT_LIMIT = 42


class Priority(enum.Enum):
    LOW = "low"
    HIGH = "high"


@dataclasses.dataclass
class EngineConfig:
    limit: int = 42
    strict: bool = True


def compute_score(values: list[float], scale: float = 1.0) -> float:
    if len(values) == 0:
        raise ValueError("must pass values")
    acc = sum(min(float(DEFAULT_LIMIT), v * scale * (1.0 + 0.1 * i)) for i, v in enumerate(values))
    return round(acc / len(values), 4)
''',
                encoding="utf-8",
            )
            (tgt / "test_rebuilt.py").write_text(
                '''import unittest
class T(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(1, 1)
        self.assertFalse(False)
''',
                encoding="utf-8",
            )

            res_ok = audit_teardown_completeness(
                up,
                tgt,
                test_path=tgt / "test_rebuilt.py",
                min_completeness_bps=9500,
                require_attribution=True,
                signing_key="gate-key",
            )
            self.assertEqual(res_ok["verdict"], "win", res_ok["blocking_failures"])
            self.assertTrue(res_ok["passed"])
            self.assertEqual(res_ok["summary"]["missing"], 0)
            self.assertEqual(res_ok["summary"]["copied_source_lines"], 0)
            ok_r, errs_r = verify_teardown_receipt(res_ok["receipt"], signing_key="gate-key")
            self.assertTrue(ok_r, errs_r)
            md = render_completeness_markdown(res_ok)
            self.assertIn("Teardown Completeness Gate", md)
            self.assertIn("WIN", md)

            # Tampered receipt rejected
            bad_receipt = json.loads(json.dumps(res_ok["receipt"]))
            bad_receipt["payload"]["missing_count"] = 99
            ok_bad, _ = verify_teardown_receipt(bad_receipt, signing_key="gate-key")
            self.assertFalse(ok_bad)

            # 2. Incomplete / stubbed target (missing HIGH enum member + stubbed compute_score) is BLOCKED
            tgt_gap = root / "target_gap"
            tgt_gap.mkdir()
            (tgt_gap / "rebuilt.py").write_text(
                '''import dataclasses, enum
class Priority(enum.Enum):
    LOW = 1
@dataclasses.dataclass
class EngineConfig:
    limit: int = 42
def compute_score(values, scale=1.0):
    raise NotImplementedError
''',
                encoding="utf-8",
            )
            res_gap = audit_teardown_completeness(up, tgt_gap, min_completeness_bps=8500)
            self.assertEqual(res_gap["verdict"], "rejected")
            self.assertFalse(res_gap["passed"])
            self.assertGreaterEqual(res_gap["summary"]["partial"], 2)
            self.assertTrue(res_gap["gap_work_orders"])
            self.assertTrue(res_gap["blocking_failures"])

            # 3. Verbatim copy-paste triggers real clean-room overlap (> 0 copied_source_lines) & BLOCKS
            tgt_copy = root / "target_copy"
            tgt_copy.mkdir()
            (tgt_copy / "copied.py").write_text((up / "engine.py").read_text(encoding="utf-8"), encoding="utf-8")
            overlap = check_clean_room_overlap(up, tgt_copy, window_lines=5)
            self.assertGreater(overlap["copied_source_lines"], 0)
            self.assertFalse(overlap["clean_room_passed"])
            res_copy = audit_teardown_completeness(up, tgt_copy, min_completeness_bps=8500)
            self.assertEqual(res_copy["verdict"], "rejected")
            self.assertGreater(res_copy["summary"]["copied_source_lines"], 0)

            # 4. Invalid waiver (missing review_by) is BLOCKED; valid waiver passes within cap
            res_bad_w = audit_teardown_completeness(
                up,
                tgt_gap,
                mapping={"waivers": {"SYM:compute_score": {"reason": "no date"}}},
            )
            self.assertFalse(res_bad_w["passed"])
            self.assertTrue(any("invalid waiver" in b for b in res_bad_w["blocking_failures"]))

            # 5. Pure verdict mirror sanity check
            self.assertFalse(completeness_gate_is_win(0, 0, 0, 10000, 8500, True, True, True, 0, True))
            self.assertFalse(completeness_gate_is_win(5, 5, 0, 10000, 8500, True, True, True, 3, True))
            self.assertTrue(completeness_gate_is_win(5, 5, 0, 10000, 8500, True, True, True, 0, True))

            # 6. CLI `sf teardown gate` & MCP `teardown_completeness_gate`
            import contextlib, io
            from software_factory import cli
            from software_factory.gates import check_teardown_completeness

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ok = cli.main(["teardown", "gate", str(up), "--target", str(tgt), "--json"])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(json.loads(buf.getvalue())["passed"])

            buf_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_fail):
                rc_fail = cli.main(["teardown", "gate", str(up), "--target", str(tgt_gap), "--json"])
            self.assertEqual(rc_fail, 1)
            self.assertFalse(json.loads(buf_fail.getvalue())["passed"])

            gate_res = check_teardown_completeness(up, tgt)
            self.assertTrue(gate_res.passed)
            gate_res_bad = check_teardown_completeness(up, tgt_gap)
            self.assertFalse(gate_res_bad.passed)

            mcp_gate = handle_message({
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "teardown_completeness_gate", "arguments": {"upstream": str(up), "target": str(tgt)}},
            })
            self.assertFalse(mcp_gate["result"]["isError"])
            self.assertTrue(mcp_gate["result"]["structuredContent"]["passed"])


if __name__ == "__main__":
    unittest.main()
