"""Fine-feature lane B tests: decay/anything/loops/teardown/sandbox gaps.

Covers audit items D15/D16, A12/A13/A15, L11/L12/L13, T7/T8, SB14.
Stdlib unittest only; binary fixtures are synthesized in-memory.
"""

import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from software_factory import anything as anything_mod
from software_factory import decay as decay_mod
from software_factory import loops as loops_mod
from software_factory import sandbox as sandbox_mod
from software_factory import teardown as teardown_mod


class DecayEntityTests(unittest.TestCase):
    def test_extract_entities_kinds_and_ranking(self):
        text = (
            "Fix software_factory/decay.py: AttentionLedger.touch fails with "
            "--dry-run and SHIELD-SECRET-002; decay.py again, run extract_entities twice "
            "extract_entities."
        )
        entities = decay_mod.extract_entities(text)
        by_key = {e["key"]: e for e in entities}
        self.assertIn("path:software_factory/decay.py", by_key)
        self.assertIn("flag:--dry-run", by_key)
        self.assertIn("code:SHIELD-SECRET-002", by_key)
        self.assertIn("symbol:AttentionLedger", by_key)
        self.assertEqual(by_key["symbol:extract_entities"]["count"], 2)
        # deterministic: sorted by (-count, key)
        self.assertEqual(entities, sorted(entities, key=lambda e: (-e["count"], e["key"])))

    def test_ingest_and_refresh_plan(self):
        ledger = decay_mod.AttentionLedger(half_life=2.0)
        summary = decay_mod.ingest_text_into_ledger(
            ledger, "Work on software_factory/loops.py and LoopGraph now", turn=0)
        self.assertGreaterEqual(summary["links_created"], 1)
        self.assertIn("path:software_factory/loops.py", ledger)
        ledger.touch("symbol:OldTopic", turn=0)
        ledger.advance_turn(40)
        ledger.touch("path:software_factory/loops.py", turn=40)
        plan = decay_mod.plan_context_refresh(ledger, top_k=5)
        self.assertIn("symbol:OldTopic", plan["evict_candidate_keys"])
        self.assertIn("path:software_factory/loops.py", plan["keep_keys"])
        # plan is pure: nothing evicted
        self.assertIn("symbol:OldTopic", ledger)


class AnythingFineTests(unittest.TestCase):
    def test_pinned_clock_and_rng_deterministic_and_restored(self):
        import random
        real_before = time.time()
        with anything_mod.pinned_clock_and_rng(seed=7, epoch=1000.0, tick_s=0.5):
            self.assertEqual(time.time(), 1000.0)
            self.assertEqual(time.time(), 1000.5)
            first = [random.random() for _ in range(3)]
        with anything_mod.pinned_clock_and_rng(seed=7, epoch=1000.0, tick_s=0.5):
            self.assertEqual([random.random() for _ in range(3)], first)
        self.assertGreaterEqual(time.time(), real_before)

    def test_shadow_proxy_legacy_authoritative(self):
        def legacy(x):
            if x < 0:
                raise ValueError("neg")
            return x * 2

        def candidate(x):
            if x < 0:
                raise ValueError("neg")
            return x * 2 if x != 3 else 999

        proxy = anything_mod.ShadowProxy(legacy, candidate, name="double")
        self.assertEqual(proxy(2), 4)
        self.assertEqual(proxy(3), 6)  # legacy wins despite candidate mismatch
        with self.assertRaises(ValueError):
            proxy(-1)
        report = proxy.report()
        self.assertEqual(report["calls"], 3)
        self.assertEqual(report["matches"], 2)
        self.assertFalse(report["ready_to_cutover"])
        proxy.reset()
        proxy(1)
        self.assertTrue(proxy.report()["ready_to_cutover"])

    def test_black_box_record_and_verify(self):
        script = "import sys; print('hi ' + sys.argv[1]); sys.exit(0 if sys.argv[1] != 'bad' else 3)"
        command = [sys.executable, "-c", script]
        cases = [{"name": "ok", "argv": ["there"]}, {"name": "bad", "argv": ["bad"]}]
        recording = anything_mod.record_black_box(command, cases)
        self.assertEqual(recording["traces"][0]["stdout"], "hi there\n")
        self.assertEqual(recording["traces"][1]["exit_code"], 3)
        ok, errors = anything_mod.verify_recording_receipt(recording)
        self.assertTrue(ok, errors)
        result = anything_mod.verify_black_box(recording, command)
        self.assertEqual(result["verdict"], "win")
        wrong = [sys.executable, "-c", "print('different')"]
        self.assertEqual(anything_mod.verify_black_box(recording, wrong)["verdict"], "rejected")
        with self.assertRaises(ValueError):
            anything_mod.record_black_box("echo hi", cases)  # no shell strings


class LoopsFineTests(unittest.TestCase):
    def test_template_registry_roundtrip_and_instantiate(self):
        registry = loops_mod.LoopTemplateRegistry()
        names = {t["name"] for t in registry.list_templates()}
        self.assertTrue({"bugfix", "feature", "refactor"} <= names)
        spec = registry.instantiate("bugfix", loop_id="LOOP-42", goal="Fix the parser")
        self.assertEqual(spec.loop_id, "LOOP-42")
        self.assertEqual(spec.validate(), [])
        # mutating the instance must not poison the registry copy
        spec.goal = "changed"
        self.assertEqual(registry.instantiate("bugfix").goal,
                         "Fix the reported defect without regressions")
        with tempfile.TemporaryDirectory() as tmp:
            path = registry.save(Path(tmp) / "templates.json")
            loaded = loops_mod.LoopTemplateRegistry.load(path)
            self.assertEqual(loaded.instantiate("feature").validate(), [])
        with self.assertRaises(KeyError):
            registry.instantiate("nope")

    def test_human_approval_gate_blocks_unapproved_run(self):
        registry = loops_mod.LoopTemplateRegistry()
        spec = registry.instantiate("bugfix")
        gate = loops_mod.HumanApprovalGate()
        calls = []

        def maker(s, iteration, packet):
            calls.append(iteration)
            return loops_mod.MakerAttempt(iteration=iteration, summary="x", artifacts={})

        record = gate.request(requested_by="maker-bot", subject="run bugfix loop",
                              payload_sha256=spec.spec_sha256())
        blocked = loops_mod.run_loop_with_approval(
            spec, maker, gate=gate, approval_id=record["approval_id"])
        self.assertEqual(blocked["status"], "awaiting_human_approval")
        self.assertFalse(blocked["done"])
        self.assertEqual(calls, [])  # maker never invoked
        with self.assertRaises(ValueError):
            gate.approve(record["approval_id"], decided_by="maker-bot")  # self-approval
        gate.approve(record["approval_id"], decided_by="gurvir")
        self.assertTrue(gate.is_approved(record["approval_id"],
                                         payload_sha256=spec.spec_sha256()))
        # approval is bound to the exact spec hash
        other = registry.instantiate("feature")
        self.assertFalse(gate.is_approved(record["approval_id"],
                                          payload_sha256=other.spec_sha256()))
        with self.assertRaises(ValueError):
            gate.approve(record["approval_id"], decided_by="gurvir")  # single-shot

    def test_capture_iteration_and_worktree_diff(self):
        diff = loops_mod.capture_iteration_diff(
            {"a.py": "x = 1\n", "gone.py": "old\n"},
            {"a.py": "x = 2\ny = 3\n", "new.py": "fresh\n"},
        )
        self.assertEqual(diff["files_changed"], 3)
        by_path = {f["path"]: f for f in diff["files"]}
        self.assertEqual(by_path["new.py"]["change"], "created")
        self.assertEqual(by_path["gone.py"]["change"], "deleted")
        self.assertEqual(by_path["a.py"]["added_lines"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(loops_mod.capture_worktree_diff(Path(tmp))["is_git_repo"])
            subprocess.run(["git", "init", "-q", tmp], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.email", "t@t.t"], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.name", "t"], check=True)
            (Path(tmp) / "f.txt").write_text("one\n")
            subprocess.run(["git", "-C", tmp, "add", "."], check=True)
            subprocess.run(["git", "-C", tmp, "commit", "-qm", "init"], check=True)
            (Path(tmp) / "f.txt").write_text("one\ntwo\n")
            wt = loops_mod.capture_worktree_diff(Path(tmp))
            self.assertTrue(wt["is_git_repo"])
            self.assertIn("+two", wt["patch"])
            self.assertEqual(wt["files"][0]["added_lines"], 1)


def _elf64() -> bytes:
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4], header[5], header[6] = 2, 1, 1
    struct.pack_into("<HH", header, 16, 3, 0x3E)          # shared obj, x86_64
    struct.pack_into("<I", header, 20, 1)
    struct.pack_into("<QQQ", header, 24, 0x1000, 64, 0)   # entry, phoff, shoff
    struct.pack_into("<HH", header, 54, 56, 2)            # phentsize, phnum
    struct.pack_into("<HH", header, 58, 64, 0)            # shentsize, shnum=0
    return bytes(header) + b"\x00" * 112


def _pe64() -> bytes:
    data = bytearray(512)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 1700000000, 0, 0, 240, 0x0022)
    struct.pack_into("<H", data, 0x98, 0x20B)             # PE32+ magic
    struct.pack_into("<I", data, 0x98 + 16, 0x1000)       # entry RVA
    sec = 0x98 + 240
    data[sec:sec + 5] = b".text"
    struct.pack_into("<IIII", data, sec + 8, 0x100, 0x1000, 0x200, 0x400)
    return bytes(data)


class TeardownFineTests(unittest.TestCase):
    def test_triage_elf_pe_wasm_macho_and_garbage(self):
        elf = teardown_mod.triage_binary_bytes(_elf64(), name="libx.so")
        self.assertEqual((elf["format"], elf["machine"], elf["bits"]), ("elf", "x86_64", 64))
        self.assertEqual(elf["entry_point"], 0x1000)
        self.assertTrue(elf["stripped"])
        self.assertTrue(elf["parse_ok"])

        pe = teardown_mod.triage_binary_bytes(_pe64(), name="app.exe")
        self.assertEqual((pe["format"], pe["machine"], pe["bits"]), ("pe", "x86_64", 64))
        self.assertEqual(pe["sections"][0]["name"], ".text")
        self.assertFalse(pe["is_dll"])

        wasm = teardown_mod.triage_binary_bytes(
            b"\x00asm\x01\x00\x00\x00" + bytes([1, 4, 1, 0x60, 0, 0]) + bytes([7, 7, 1, 3]) + b"run\x00\x00")
        self.assertEqual(wasm["format"], "wasm")
        self.assertEqual([s["name"] for s in wasm["sections"]], ["type", "export"])

        macho = bytearray(32)
        macho[:4] = b"\xcf\xfa\xed\xfe"
        struct.pack_into("<IIIIII", macho, 4, 0x0100000C, 0, 2, 3, 100, 0)
        info = teardown_mod.triage_binary_bytes(bytes(macho))
        self.assertEqual((info["format"], info["machine"]), ("mach_o", "aarch64"))

        junk = teardown_mod.triage_binary_bytes(b"\x7fELF\x09\x09" + b"\x00" * 4)
        self.assertFalse(junk["parse_ok"])
        self.assertTrue(junk["errors"])
        self.assertEqual(teardown_mod.triage_binary_bytes(b"hello world")["format"], "unknown")

    def test_rust_surface(self):
        src = '''
use std::collections::HashMap;
pub const MAX_RETRIES: u32 = 3;
pub enum Mode { Fast, Slow = 2, Turbo }
pub struct Config { pub host: String, pub port: u16 }
pub async fn run_server(cfg: Config) -> Result<(), Error> { todo!() }
fn helper() {}
#[derive(Parser)]
struct Args {
    #[arg(long)]
    dry_run: bool,
    #[arg(long = "output-dir")]
    out: String,
}
'''
        result = teardown_mod.extract_rust_surface(src, "src/main.rs")
        names = {s["name"] for s in result["symbols"]}
        self.assertTrue({"run_server", "helper", "Config"} <= names)
        surface = result["surface"]
        self.assertEqual(surface["enums"][0]["name"], "Mode")
        self.assertEqual([m["name"] for m in surface["enums"][0]["members"]],
                         ["Fast", "Slow", "Turbo"])
        self.assertEqual(surface["constants"][0]["name"], "MAX_RETRIES")
        flags = {f["flag"] for f in surface["cli_flags"]}
        self.assertEqual(flags, {"--dry-run", "--output-dir"})
        config = [c for c in surface["config_classes"] if c["name"] == "Config"][0]
        self.assertEqual([f["name"] for f in config["fields"]], ["host", "port"])

    def test_go_surface(self):
        src = '''
package main

import "flag"

const MaxWorkers = 8

const (
    StateIdle = iota
    StateRunning
    StateDone
)

type Server struct {
    Host string
    Port int
}

func (s *Server) Start() error { return nil }
func main() {
    name := flag.String("config", "x.toml", "path")
    _ = name
}
'''
        result = teardown_mod.analyze_source_surface(src, language="go", rel_path="main.go")
        names = {s["name"] for s in result["symbols"]}
        self.assertTrue({"Start", "main", "Server"} <= names)
        surface = result["surface"]
        self.assertEqual(surface["enums"][0]["kind"], "go_iota")
        self.assertEqual(len(surface["enums"][0]["members"]), 3)
        self.assertIn("MaxWorkers", {c["name"] for c in surface["constants"]})
        self.assertEqual({f["flag"] for f in surface["cli_flags"]}, {"--config"})
        with self.assertRaises(ValueError):
            teardown_mod.analyze_source_surface("", language="cobol")


class SandboxVerifyTests(unittest.TestCase):
    def test_verify_workspace_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("alpha")
            (root / "b.txt").write_text("beta")
            manifest = sandbox_mod._snapshot_manifest(root)
            self.assertTrue(sandbox_mod.verify_workspace_manifest(root, manifest)["ok"])
            (root / "a.txt").write_text("tampered")
            (root / "c.txt").write_text("extra")
            result = sandbox_mod.verify_workspace_manifest(root, manifest)
            self.assertFalse(result["ok"])
            self.assertEqual([c["path"] for c in result["changed"]], ["a.txt"])
            self.assertEqual(result["extra"], ["c.txt"])

    def test_verify_run_report_rejects_forged_win(self):
        payload = {"exit_code": 1, "timed_out": False, "verdict": "rejected"}
        receipt = sandbox_mod.build_sandbox_receipt(payload)
        honest = {
            "verdict": "rejected", "exit_code": 1, "timed_out": False,
            "effects_violations": [], "sealed_violations": [],
            "secrets_stripped": True, "receipt": receipt,
        }
        self.assertTrue(sandbox_mod.verify_sandbox_run_report(honest)["ok"])
        forged = dict(honest, verdict="win")
        result = sandbox_mod.verify_sandbox_run_report(forged)
        self.assertFalse(result["ok"])
        self.assertEqual(result["recomputed_verdict"], "rejected")

    def test_plan_sandbox_policy_dry_run(self):
        plan = sandbox_mod.plan_sandbox_policy(
            ["python3", "-c", "pass"],
            effects=sandbox_mod.EffectsContract(network="allow", filesystem="workspace"),
            base_env={"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-secret", "HOME": "/home/x"},
        )
        self.assertTrue(plan["ok"], plan["errors"])
        self.assertIn("OPENAI_API_KEY", plan["env_keys_stripped"])
        self.assertNotIn("OPENAI_API_KEY", plan["env_keys_kept"])
        self.assertTrue(any("network='allow'" in w for w in plan["warnings"]))
        bad = sandbox_mod.plan_sandbox_policy(
            [], effects=sandbox_mod.EffectsContract(filesystem="allowlist"))
        self.assertFalse(bad["ok"])


if __name__ == "__main__":
    unittest.main()
