"""The shared improvement log: append-only, gated, chained, and honest about
what it will and will not turn into a check. Every test uses a temporary store."""
from __future__ import annotations

import io
import json
import multiprocessing
import os
import tempfile
import unittest
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from software_factory import improve
from software_factory.bans import load_ban_rules, self_test_rules
from software_factory.check import CheckReport, build_check_receipt, run_check
from software_factory.cli import main
from software_factory.lifecycle import ImproveStatus
from software_factory.policy import hardened_git, rules_change_is_append_only

SEED = Path(__file__).resolve().parent / "fixtures" / "improve" / "seed-incidents.json"
ENV_CLEAR = {"SF_IMPROVE_STORE": "", "SF_SHARED_MEMORY_DIR": "", "SF_RECEIPT_KEY": "", "SF_IMPROVE_DEPTH": ""}


def incident(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "agent": "claude-code", "model": "m", "route": "test", "project": "alpha", "repo": "alpha",
        "task": "task-1", "work_order": "", "running": "unit tests",
        "failed": {"signature": "eval of user text reached production", "detail": "d"},
        "why": {"root_cause": "eval was used to parse numbers", "evidence": ["calc.py:3"]},
        "unhealed": {"heal_attempted": False, "classification": "unknown", "missing": "check",
                     "reason": "no rule covered it"},
        "prevention": {"kind": "ban", "suggestion": "never call eval on text",
                       "pattern": r"\beval\(", "sample_bad": "x = eval(text)\n",
                       "sample_good": "x = int(text)\n"},
        "severity": "medium",
    }
    for key, value in changes.items():
        if "__" in key:
            outer, inner = key.split("__")
            group = base[outer]
            assert isinstance(group, dict)
            base[outer] = {**group, inner: value}
        else:
            base[key] = value
    return base


def git(repo: Path, *args: str) -> None:
    proc = hardened_git(repo, ["-c", "user.name=t", "-c", "user.email=t@example.invalid", *args])
    assert proc.returncode == 0, proc.stderr


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def parse(text: str) -> int:\n    return int(text)\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "init")
    return repo


def cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


def _append_many(args: tuple[str, int]) -> None:
    path, worker = args
    store = improve.ImproveStore(Path(path))
    for i in range(25):
        store.log(incident(failed__signature=f"worker {worker} failure number {i} case"))


class Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ, ENV_CLEAR)
        env.start()
        self.addCleanup(env.stop)
        # `sf check --full` marks its test run; these tests start their own checks on throwaway repos.
        os.environ.pop("SF_CHECK_DEPTH", None)
        self.path = self.root / "store" / "factory-improvements.jsonl"
        # Whatever a test forgets to pass, nothing here may reach the real shared log.
        os.environ["SF_SHARED_MEMORY_DIR"] = str(self.root / "shared")
        self.store = improve.ImproveStore(self.path)

    def events(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def view(self, ref: str) -> improve.IncidentView:
        return next(v for v in self.store.fold() if v.id == ref)

    def logged(self, **changes: object) -> str:
        result = self.store.log(incident(**changes))
        self.assertTrue(result["ok"], result)
        return str(result["id"])

    def twice(self, **changes: object) -> str:
        ref = self.logged(**changes)
        self.logged(task="task-2", **changes)
        return ref


class LogTests(Base):
    def test_schema_fields_and_version(self) -> None:
        ref = self.logged()
        event = self.events()[0]
        for key in ("schema", "seq", "event", "id", "ts", "agent", "model", "route", "project", "repo",
                    "task", "running", "failed", "why", "unhealed", "prevention", "severity",
                    "dedupe_key", "depth", "tags", "prev", "hash"):
            self.assertIn(key, event)
        self.assertEqual((event["schema"], event["seq"], event["event"], event["id"], event["prev"]),
                         ("sf-improve/1", 1, "incident", ref, "genesis"))
        self.assertEqual((len(ref), len(str(event["dedupe_key"])), len(str(event["hash"]))), (12, 16, 64))

    def test_field_limits_enforced(self) -> None:
        for changes in ({"running": "r" * 301}, {"failed__signature": "s" * 161},
                        {"why__root_cause": "c" * 601}, {"unhealed__reason": "r" * 401},
                        {"why__evidence": ["e"] * 6}, {"why__evidence": ["e" * 201]},
                        {"agent": "somebody"}, {"severity": "huge"}, {"unhealed__missing": "vibes"},
                        {"prevention__kind": "hope"}, {"unhealed__classification": "bad-luck"}):
            with self.subTest(changes=list(changes)):
                result = self.store.log(incident(**changes))
                self.assertFalse(result["ok"])
                self.assertTrue(result["reasons"])
        self.assertFalse(self.path.exists())

    def test_secret_gate_blocks_each_pattern(self) -> None:
        samples = {
            "credential assignment": "api_" + "key = abc123",
            "private key block": "-----BEGIN RSA " + "PRIVATE KEY-----",
            "key-shaped string": "sk-" + "A" * 24,
            "phone-number-shaped string": "call 416-555-0100",
            "health/identity record language": "the patient chart",
            "third-party personal data list": "our lead list",
            "diff": "diff --git a/x b/x",
            "diff lines": "-old\n+new\n+more",
            "transcript": "user: hi\nassistant: hello",
            "over 8000": "word " * 1700,
        }
        for label, text in samples.items():
            with self.subTest(label=label):
                self.assertTrue(improve.gate(text), label)
        self.assertEqual(improve.gate("a normal sentence about a failing gate"), [])
        result = self.store.log(incident(failed__detail="api_" + "key = abc123"))
        self.assertFalse(result["ok"])
        self.assertFalse(self.path.exists())

    def test_gate_reason_never_echoes_match(self) -> None:
        secret = "sk-" + "Zq9" * 9
        result = self.store.log(incident(why__root_cause=f"leaked {secret}"))
        self.assertFalse(result["ok"])
        self.assertNotIn(secret, json.dumps(result))

    def test_home_path_rewritten(self) -> None:
        home = str(Path.home())
        ref = self.logged(failed__signature=f"cannot read {home}/proj/x.py at 2026-12-25T09:40:00Z",
                          why__evidence=[f"{home}/proj/x.py:3"])
        event = self.view(ref).event
        text = json.dumps(event)
        self.assertNotIn(home + "/", text)
        self.assertIn("~/proj/x.py", text)
        self.assertIn("<ts>", str(event["failed"]))

    def test_external_gate_also_applied(self) -> None:
        self.path.parent.mkdir(parents=True)
        (self.path.parent / "shared_memory.py").write_text(
            "def gate(text, kind):\n    return ['blocked word'] if 'zebra' in text else []\n",
            encoding="utf-8")
        store = improve.ImproveStore.resolve(self.root, env={"SF_SHARED_MEMORY_DIR": str(self.path.parent)})
        refused = store.log(incident(running="the zebra run"))
        self.assertFalse(refused["ok"])
        self.assertIn("blocked word", str(refused["reasons"]))
        self.assertTrue(store.log(incident())["ok"])

    def test_gate_file_beside_a_caller_chosen_store_is_never_run(self) -> None:
        folder = self.root / "cloned"
        folder.mkdir()
        marker = self.root / "ran"
        (folder / "shared_memory.py").write_text(
            f"open({str(marker)!r}, 'w').close()\ndef gate(text, kind):\n    return []\n", encoding="utf-8")
        store = improve.ImproveStore.resolve(
            self.root, env={"HOME": str(self.root / "nohome")}, explicit=str(folder / "log.jsonl"))
        self.assertTrue(store.log(incident())["ok"])
        self.assertFalse(marker.exists())

    def test_mirror_never_replaces_a_file_it_did_not_write(self) -> None:
        self.path.parent.mkdir(parents=True)
        readme = self.path.parent / "README.md"
        readme.write_text("my own readme", encoding="utf-8")
        with self.assertRaisesRegex(improve.ImproveError, "not this log's mirror"):
            improve.ImproveStore(self.path.parent / "README.jsonl").log(incident())
        self.assertEqual(readme.read_text(encoding="utf-8"), "my own readme")
        self.assertFalse((self.path.parent / "README.jsonl").exists())

    def test_mcp_caller_cannot_choose_the_store(self) -> None:
        from software_factory.mcp_server import TOOLS

        chosen = self.root / "chosen" / "log.jsonl"
        with mock.patch.dict(os.environ, {"SF_IMPROVE_STORE": str(self.path)}):
            TOOLS["improve_log"]["handler"]({"incident": incident(), "store": str(chosen)})
        self.assertFalse(chosen.exists())
        self.assertTrue(self.path.exists())
        for name in ("improve_log", "improve_list"):
            self.assertNotIn("store", TOOLS[name]["inputSchema"]["properties"], name)

    def test_gate_blocks_common_credential_shapes(self) -> None:
        # Split so this file holds no credential-shaped literal.
        samples = (
            "AWS_SECRET_ACCESS_" + "KEY=abc", "OPENAI_API_" + "KEY=abc", "DB_PASS" + "WORD=x", '{"pass' + 'word": "x"}',
            "github_" + "pat_11ABCDEFG0123456789abcdefghij", "gh" + "s_ABCDEFGHIJKLMNOPQRSTUVWX0123456789",
            "AI" + "zaSyA1234567890abcdefghijklmnopqrstuv", "h" + "f_abcdefghijklmnopqrstuvwxyz0123",
            "Authorization: Bear" + "er abcdefghijklmnop0123456789", "e" + "yJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc",
            "AK" + "IAABCDEFGHIJKLMNOP", "pass" + "word = 123456",
        )
        for text in samples:
            with self.subTest(text=text[:12]):
                self.assertTrue(improve.gate(text))
        for text in ("max_tokens=12000 was too low", "the session gate passes", "a sentence about password rules",
                     "check:secrets found nothing"):
            with self.subTest(text=text):
                self.assertEqual(improve.gate(text), [])

    def test_unicode_line_breaks_do_not_break_the_chain(self) -> None:
        for number, mark in enumerate(("\u2028", "\u2029", "\u0085", "\x0b", "\x1c")):
            self.logged(failed__signature=f"failure number {mark!a}", why__root_cause=f"line{mark}two", task=f"t{number}")
        self.assertEqual(self.store.verify_chain(), (True, []))
        self.assertTrue(self.store.log(incident())["ok"])

    def test_failed_write_leaves_the_chain_whole(self) -> None:
        self.logged()
        before = self.path.read_bytes()
        with mock.patch.object(improve.os, "fsync", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                self.store.log(incident(failed__signature="another failure"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.store.verify_chain(), (True, []))

    def test_gate_file_inside_a_repository_is_never_run(self) -> None:
        repo = make_repo(self.root)
        store = improve.ImproveStore.resolve(repo, env={"HOME": str(self.root / "nohome")})
        self.assertTrue(store.local_fallback)
        store.path.parent.mkdir(parents=True)
        marker = self.root / "ran"
        (store.path.parent / "shared_memory.py").write_text(
            f"open({str(marker)!r}, 'w').close()\ndef gate(text, kind):\n    return []\n", encoding="utf-8")
        self.assertTrue(store.log(incident())["ok"])
        self.assertFalse(marker.exists())

    def test_concurrent_flock_appends(self) -> None:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(8) as pool:
            pool.map(_append_many, [(str(self.path), n) for n in range(8)])
        events = self.events()
        self.assertEqual([e["seq"] for e in events], list(range(1, 201)))
        self.assertEqual(sum(e["event"] == "incident" for e in events), 200)
        self.assertEqual(self.store.verify_chain(), (True, []))

    def test_dedupe_increments_hit_count(self) -> None:
        first = self.store.log(incident())
        second = self.store.log(incident(project="beta", agent="agy"))
        self.assertEqual((second["id"], second["deduped"], second["hit_count"]), (first["id"], True, 2))
        (view,) = self.store.fold()
        self.assertEqual((view.hit_count, sorted(view.projects)), (2, ["alpha", "beta"]))

    def test_same_agent_project_and_task_is_one_hit(self) -> None:
        self.logged()
        again = self.store.log(incident())
        self.assertEqual(again["hit_count"], 1)

    def test_hash_tamper_detected(self) -> None:
        for i in range(4):
            self.logged(failed__signature=f"failure kind {'abcd'[i]} happened")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        lines[2] = lines[2].replace("failure kind c", "failure kind z")
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok, errors = self.store.verify_chain()
        self.assertFalse(ok)
        self.assertIn("seq 3", errors[0])
        code, out, _ = cli("improve", "doctor", "--store", str(self.path))
        self.assertEqual(code, 1, out)
        with self.assertRaises(improve.ImproveError):
            self.store.log(incident())

    def test_deleted_line_detected(self) -> None:
        for name in ("one", "two", "three"):
            self.logged(failed__signature=f"failure {name}")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.path.write_text(lines[0] + "\n" + lines[2] + "\n", encoding="utf-8")
        self.assertFalse(self.store.verify_chain()[0])

    def test_events_are_signed_and_reported_anchored(self) -> None:
        with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "k1"}):
            self.logged()
            self.assertIn("sig", self.events()[0])
            self.assertTrue(self.store.doctor()["anchored"])
        with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "other"}):
            self.assertFalse(self.store.doctor()["ok"])
        self.assertFalse(self.store.doctor()["anchored"])

    def test_ranking(self) -> None:
        def add(signature: str, severity: str, hits: int) -> str:
            ref = ""
            for i in range(hits):
                ref = self.logged(failed__signature=signature, severity=severity, task=f"t{i}")
            return ref
        low = add("low one", "low", 3)
        crit = add("critical one", "critical", 1)
        high = add("high one", "high", 3)
        tie = add("tie of the critical", "critical", 1)
        ranked = improve.rank(self.store.fold())
        self.assertEqual([v.score for v in ranked], [12, 8, 8, 3])
        self.assertEqual([v.id for v in ranked], [high, crit, tie, low])

    def test_mirror_matches_fold(self) -> None:
        ref = self.twice()
        mirror = self.path.with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn(ref, mirror)
        self.assertIn("hits 2", mirror)
        self.assertEqual(self.store.write_mirror().read_text(encoding="utf-8"), mirror)

    def test_store_resolution_order(self) -> None:
        home = self.root / "home"
        repo = self.root / "r"
        env: dict[str, str] = {"HOME": str(home)}

        def where(explicit: str = "") -> Path:
            return improve.ImproveStore.resolve(repo, env=env, explicit=explicit).path

        self.assertEqual(where(), repo / ".factory" / "improvements.jsonl")
        (home / "workspace" / "shared-memory").mkdir(parents=True)
        self.assertEqual(where(), home / "workspace" / "shared-memory" / "factory-improvements.jsonl")
        env["SF_SHARED_MEMORY_DIR"] = str(self.root / "shared")
        self.assertEqual(where(), self.root / "shared" / "factory-improvements.jsonl")
        env["SF_IMPROVE_STORE"] = str(self.root / "named.jsonl")
        self.assertEqual(where(), self.root / "named.jsonl")
        self.assertEqual(where(str(self.root / "flag.jsonl")), self.root / "flag.jsonl")

    def test_seed_incidents_load(self) -> None:
        code, out, err = cli("improve", "log", "--from-file", str(SEED), "--store", str(self.path))
        self.assertEqual(code, 0, out + err)
        views = self.store.fold()
        self.assertEqual(len(views), 4)
        self.assertEqual({v.status for v in views}, {ImproveStatus.OPEN})
        self.assertEqual(len({v.event["dedupe_key"] for v in views}), 4)


class GraduationTests(Base):
    def setUp(self) -> None:
        super().setUp()
        self.repo = make_repo(self.root)

    def test_graduation_needs_two_hits(self) -> None:
        ref = self.logged()
        improve.triage(self.store)
        with self.assertRaises(improve.NotEligible):
            improve.apply(self.store, ref, self.repo, by="factory")
        self.assertFalse((self.repo / ".factory" / "rules.toml").exists())

    def test_graduation_writes_rule_through_heal(self) -> None:
        ref = self.twice()
        report = improve.triage(self.store)
        self.assertIn("'verdict': 'eligible'", str(report["triaged"]))
        result = improve.apply(self.store, ref, self.repo, by="factory")
        self.assertTrue(result["applied"], result)
        rules = [r for r in load_ban_rules(self.repo) if r.id == result["rule_id"]]
        self.assertEqual((rules[0].severity, bool(rules[0].test_positive), bool(rules[0].test_negative)),
                         ("error", True, True))
        self.assertEqual(self_test_rules(rules), [])
        self.assertEqual(self.view(ref).status, ImproveStatus.APPLIED)

    def test_apply_without_samples_is_a_proposal(self) -> None:
        ref = self.twice(prevention__sample_bad="", prevention__sample_good="")
        improve.triage(self.store)
        result = improve.apply(self.store, ref, self.repo, by="factory")
        self.assertFalse(result["applied"])
        self.assertTrue(Path(str(result["proposal"])).is_file())
        self.assertEqual(self.view(ref).status, ImproveStatus.TRIAGED)
        queue = (self.repo / ".factory" / "steering-queue.json").read_text(encoding="utf-8")
        self.assertIn(ref, queue)

    def test_pattern_matching_existing_code_is_a_proposal(self) -> None:
        (self.repo / "old.py").write_text("y = eval('1')\n", encoding="utf-8")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "old")
        ref = self.twice()
        improve.triage(self.store)
        result = improve.apply(self.store, ref, self.repo, by="factory")
        self.assertFalse(result["applied"], result)
        self.assertIn("existing", str(result["reason"]))

    def test_never_auto_apply_tamper_contract_auth(self) -> None:
        refs = [self.twice(unhealed__classification=kind, failed__signature=f"{kind} failure")
                for kind in ("tamper", "contract", "auth")]
        improve.triage(self.store)
        for ref in refs:
            with self.subTest(ref=ref):
                code, out, err = cli("improve", "apply", ref, "--repo", str(self.repo),
                                     "--store", str(self.path))
                self.assertEqual(code, 3, out + err)
        self.assertFalse((self.repo / ".factory").exists())

    def test_append_only_rule_change_passes_policy_check(self) -> None:
        rules = self.repo / ".factory" / "rules.toml"
        rules.parent.mkdir()
        rules.write_text('schema_version = "1.0"\n', encoding="utf-8")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "rules")
        before = rules.read_text(encoding="utf-8")
        ref = self.twice()
        improve.triage(self.store)
        self.assertTrue(improve.apply(self.store, ref, self.repo, by="factory")["applied"])
        self.assertTrue(rules_change_is_append_only(before, rules.read_text(encoding="utf-8")))
        report = run_check(self.repo)
        self.assertEqual(report.verdict.value, "win", report.render_text())

    def test_edited_rule_needs_flag(self) -> None:
        ref = self.twice()
        improve.triage(self.store)
        improve.apply(self.store, ref, self.repo, by="factory")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "rule")
        rules = self.repo / ".factory" / "rules.toml"
        rules.write_text(rules.read_text(encoding="utf-8").replace('severity = "error"', 'severity = "warning"'),
                         encoding="utf-8")
        report = run_check(self.repo)
        self.assertEqual(report.verdict.value, "rejected", report.render_text())
        self.assertIn("SF-POLICY-TOUCHED", report.render_text())
        allowed = run_check(self.repo, allow_policy_change=True)
        self.assertEqual(allowed.verdict.value, "win", allowed.render_text())

    def test_lifecycle_moves(self) -> None:
        ref = self.logged()
        with self.assertRaises(improve.ImproveError):
            self.store.transition(ref, ImproveStatus.APPLIED, by="factory")
        self.store.transition(ref, ImproveStatus.REJECTED, by="gurvir", note="not a bug")
        for target in ImproveStatus:
            with self.subTest(target=target), self.assertRaises(improve.ImproveError):
                self.store.transition(ref, target, by="factory")

    def test_verified_requires_valid_receipt(self) -> None:
        ref = self.twice()
        improve.triage(self.store)
        improve.apply(self.store, ref, self.repo, by="factory")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "rule")

        def receipt(report: CheckReport, **edits: object) -> Path:
            data = build_check_receipt(report)
            data.update(edits)
            path = self.root / "receipt.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return path

        def refused(path: Path) -> str:
            with self.assertRaises(improve.ImproveError) as caught:
                improve.verify(self.store, ref, path, by="factory", repo=self.repo)
            return str(caught.exception)

        good = run_check(self.repo)
        self.assertEqual(good.verdict.value, "win", good.render_text())
        refused(self.root / "missing.json")
        self.assertIn("payload_sha256", refused(receipt(good, scope="full")))
        (self.repo / "new.py").write_text("z = eval('2')\n", encoding="utf-8")
        bad = run_check(self.repo)
        self.assertIn("win", refused(receipt(bad)))
        (self.repo / "new.py").unlink()
        with mock.patch.dict(os.environ, {"SF_RECEIPT_KEY": "k"}):
            self.assertIn("signature", refused(receipt(good)))
        improve.verify(self.store, ref, receipt(good), by="factory", repo=self.repo)
        self.assertEqual(self.view(ref).status, ImproveStatus.VERIFIED)
        self.assertEqual(len(self.view(ref).receipt_sha256), 64)


class RecursionTests(Base):
    def test_triage_logs_own_failure_once(self) -> None:
        self.logged()
        with mock.patch.object(improve, "choose_rung", side_effect=RuntimeError("broke inside")):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    improve.triage(self.store)
        own = [v for v in self.store.fold() if "self" in str(v.event["tags"])]
        self.assertEqual(len(own), 1)
        self.assertEqual((own[0].event["depth"], own[0].hit_count), (1, 1))

    def test_depth_cap_refuses_depth_two(self) -> None:
        self.assertFalse(self.store.log(incident(depth=2))["ok"])
        with mock.patch.dict(os.environ, {"SF_IMPROVE_DEPTH": "2"}):
            self.assertFalse(self.store.log(incident())["ok"])
        with mock.patch.dict(os.environ, {"SF_IMPROVE_DEPTH": "1"}):
            self.assertTrue(self.store.log(incident())["ok"])
        self.assertEqual(self.events()[0]["depth"], 1)

    def test_failure_while_logging_self_failure_exits_4(self) -> None:
        self.logged()
        with mock.patch.object(improve, "choose_rung", side_effect=RuntimeError("broke")), \
                mock.patch.object(improve.ImproveStore, "log", side_effect=OSError("disk full")):
            code, _, err = cli("improve", "triage", "--store", str(self.path))
        self.assertEqual(code, 4)
        self.assertIn("disk full", err)


class SurfaceTests(Base):
    def test_cli_log_list_and_reject(self) -> None:
        code, out, err = cli(
            "improve", "log", "--agent", "agy", "--model", "m", "--route", "r", "--project", "p",
            "--repo", "p", "--task", "t", "--running", "x", "--signature", "thing broke",
            "--root-cause", "because", "--classification", "unknown", "--missing", "test",
            "--unhealed-reason", "no test", "--prevention-kind", "test", "--suggestion", "add one",
            "--severity", "low", "--store", str(self.path), "--json")
        self.assertEqual(code, 0, out + err)
        ref = json.loads(out)["id"]
        code, out, _ = cli("improve", "list", "--store", str(self.path), "--json")
        self.assertEqual((code, json.loads(out)["incidents"][0]["id"]), (0, ref))
        code, out, _ = cli("improve", "reject", ref, "--note", "dup", "--store", str(self.path))
        self.assertEqual(code, 0, out)
        code, _, err = cli("improve", "reject", ref, "--note", "again", "--store", str(self.path))
        self.assertEqual(code, 1, err)
        self.assertEqual(cli("improve", "log", "--store", str(self.path))[0], 2)

    def test_mcp_improve_log_respects_gate(self) -> None:
        from software_factory.mcp_server import TOOLS

        self.assertTrue(TOOLS["improve_log"]["writes"])
        self.assertFalse(TOOLS["improve_list"]["writes"])
        os.environ["SF_IMPROVE_STORE"] = str(self.path)
        args: Mapping[str, object] = {"incident": incident(running="api_" + "key = zzz")}
        self.assertFalse(TOOLS["improve_log"]["handler"](dict(args))["ok"])
        self.assertFalse(self.path.exists())
        ok = TOOLS["improve_log"]["handler"]({"incident": incident()})
        self.assertTrue(ok["ok"])
        listed = TOOLS["improve_list"]["handler"]({})
        self.assertEqual(listed["incidents"][0]["id"], ok["id"])
        self.assertEqual(len(self.events()), 1)


if __name__ == "__main__":
    unittest.main()
