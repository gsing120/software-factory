"""Tests for the oneshot lane: planner, parallel executor, cache, receipts, templates."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from software_factory import oneshot
from software_factory.oneshot import (
    Plan, PlanError, Step, execute_plan, load_plan, plan_problem, verify_oneshot_receipt,
)
from software_factory.oneshot_recipes import import_closure, plan_for, select_tests, split_test_module

PY = "{python}"


def step(step_id, code="", *deps, kind="verify", **extra):
    argv = [] if kind == "scaffold" else [PY, "-c", code]
    return {"id": step_id, "kind": kind, "argv": argv, "depends_on": list(deps), **extra}


def write(step_id, files, *deps):
    return {"id": step_id, "kind": "scaffold", "files": files, "depends_on": list(deps)}


def spec(*steps, **extra):
    return Plan.from_dict({"problem": "test", "steps": list(steps), **extra})


def by_id(receipt):
    return {link["payload"]["id"]: link["payload"] for link in receipt["chain"]}


def statuses(receipt):
    return {name: payload["status"] for name, payload in by_id(receipt).items()}


class Workspace(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()
        self.cache = self.tmp / "cache"
        self.runs = 0

    def run_plan(self, plan, **options):
        self.runs += 1
        options.setdefault("workdir", self.tmp / f"work{self.runs}")
        options.setdefault("cache_dir", self.cache)
        return execute_plan(plan, **options)


class PlannerTests(Workspace):
    def test_cycle_is_rejected_with_its_path(self):
        with self.assertRaisesRegex(PlanError, "Cycle detected: a -> c -> b -> a"):
            spec(step("a", "", "c"), step("b", "", "a"), step("c", "", "b"))

    def test_bad_specs_are_rejected_before_anything_runs(self):
        ok = step("a")
        cases = {
            "missing ID": [step("a", "", "ghost")],
            "Duplicate": [ok, ok],
            "at least one verify": [step("a", kind="run")],
            "unknown field": [{**ok, "shell": True}],
            "unknown check": [{**ok, "check": {"looks_good": True}}],
            "without '..'": [{**ok, "outputs": ["../escape"]}],
            "relative path": [write("w", {"/etc/x": ""}), ok],
            "needs argv": [{**ok, "argv": []}],
            "written by both": [write("w", {"f": "1"}), write("x", {"f": "2"}), ok],
            "list of strings": [{**ok, "argv": "rm -rf"}],
            "positive seconds": [{**ok, "timeout_s": 0}],
        }
        for message, steps in cases.items():
            with self.subTest(message), self.assertRaisesRegex(PlanError, message):
                spec(*steps)

    def test_spec_level_mistakes_are_plan_errors(self):
        good = {"problem": "p", "steps": [step("a")]}
        for change in ({"steps": None}, {"steps": []}, {"steps": [1]}, {"notes": 3}, {"params": []}, {"extra": 1}):
            with self.subTest(change), self.assertRaises(PlanError):
                Plan.from_dict({**good, **change})
        self.assertEqual(Plan.from_dict({**good, "repo": "."}).repo, os.getcwd())

    def test_reading_a_file_without_depending_on_its_writer_is_a_race(self):
        writer = write("w", {"src/a.py": "x"})
        with self.assertRaisesRegex(PlanError, "race: step 'r' reads 'src/a.py'"):
            spec(writer, step("r", inputs=["src/*.py"]))
        spec(writer, step("mid", "", "w", kind="run"), step("r", "", "mid", inputs=["src/*.py"]))

    def test_critical_path_is_the_longest_chain(self):
        plan = spec(step("a", est_s=1), step("b", "", "a", est_s=5), step("c", "", "a", est_s=1), step("d", "", "b", "c", est_s=1))
        analysis = plan.analysis()
        self.assertEqual(analysis["critical_path"], ["a", "b", "d"])
        self.assertEqual((analysis["critical_path_length"], analysis["level_widths"]), (3, [1, 2, 1]))
        self.assertEqual((analysis["estimated_critical_seconds"], analysis["estimated_serial_seconds"]), (7, 8))

    def test_planned_keys_are_the_keys_used_at_run_time(self):
        plan = spec(write("w", {"a.txt": "x"}), step("r", "", "w", inputs=["*.txt"]),
                    step("out", "open('o','w').write('1')", "w", kind="run", outputs=["o"]),
                    step("late", "", "out", inputs=["o"]))
        planned = plan.receipt()["step_keys"]
        actual = by_id(self.run_plan(plan))
        for name in ("w", "r", "out"):
            self.assertEqual(planned[name]["cache_key"], actual[name]["cache_key"], name)
        self.assertIsNone(planned["late"]["cache_key"])
        self.assertTrue(actual["late"]["cache_key"])

    def test_unknown_problems_become_triage_and_never_claim_success(self):
        odd = ["make me a sandwich", "??", "csv", "{workdir} {0}", "\u2603 \u0000 text", "x" * 20000, "--help me", "../../etc/passwd"]
        for problem in odd:
            with self.subTest(problem[:20]):
                plan = plan_problem(problem)
                self.assertEqual((plan.template, plan.solves_problem), ("generic", False))
        receipt = self.run_plan(plan_problem(odd[0]))
        self.assertEqual(receipt["summary"]["verdict"], "triage")
        for empty in ("", "  \n"):
            with self.assertRaises(PlanError):
                plan_problem(empty)

    def test_sentences_reach_the_right_template(self):
        for problem, template in {
            "remove duplicate rows from a CSV": "csv-dedupe",
            "dedupe contacts.csv": "csv-dedupe",
            "find duplicate photos on my disk": "dupe-files",
            "verify my change in this repo": "verify-change",
        }.items():
            with self.subTest(problem), mock.patch("software_factory.oneshot_recipes._change_plan") as change:
                change.return_value = plan_problem("csv dedupe")
                with mock.patch.dict("software_factory.oneshot_recipes.TEMPLATES", {"verify-change": ("", change)}):
                    plan = plan_problem(problem)
                self.assertEqual("verify-change" if change.called else plan.template, template)

    def test_saved_plan_is_a_receipt_and_can_be_loaded(self):
        plan = spec(step("a"))
        path = self.tmp / "plan.json"
        path.write_text(json.dumps(plan.receipt()))
        self.assertEqual(load_plan(path).sha256, plan.sha256)
        path.write_text(path.read_text().replace('"test"', '"changed"'))
        with self.assertRaisesRegex(PlanError, "damaged"):
            load_plan(path)


class ExecutorTests(Workspace):
    # Each side opens a pipe the other must hold open, so both finish only if both are alive together.
    def handshake(self):
        for name in ("p1", "p2"):
            os.mkfifo(self.tmp / name)
        one, two = str(self.tmp / "p1"), str(self.tmp / "p2")
        return (step("left", f"open({one!r},'w').write('x'); open({two!r}).read()", timeout_s=20),
                step("right", f"open({one!r}).read(); open({two!r},'w').write('x')", timeout_s=20))

    def test_independent_steps_really_overlap(self):
        receipt = self.run_plan(spec(*self.handshake()), jobs=2)
        self.assertEqual(receipt["summary"]["verdict"], "pass")
        self.assertEqual(receipt["summary"]["peak_parallel"], 2)

    def test_sequential_mode_never_overlaps(self):
        left, right = self.handshake()
        receipt = self.run_plan(spec({**left, "timeout_s": 0.5}, {**right, "timeout_s": 0.5}), sequential=True, use_cache=False)
        self.assertEqual(statuses(receipt), {"left": "timeout", "right": "timeout"})
        self.assertEqual(receipt["summary"]["peak_parallel"], 1)

    def test_exclusive_steps_run_with_nothing_beside_them(self):
        steps = [step(f"s{i}", "print(1)") for i in range(4)] + [step("alone", exclusive=True), step("alone2", exclusive=True)]
        rows = by_id(self.run_plan(spec(*steps), jobs=4))
        for name in ("alone", "alone2"):
            others = [r for other, r in rows.items() if other != name]
            self.assertTrue(all(r["end_s"] <= rows[name]["start_s"] or r["start_s"] >= rows[name]["end_s"] for r in others))

    def test_dependents_wait_and_see_the_output(self):
        plan = spec(step("make", "open('n','w').write('42')", kind="run", outputs=["n"]),
                    step("use", "print(int(open('n').read()) + 1)", "make", inputs=["n"], check={"stdout_has": ["43"]}))
        rows = by_id(self.run_plan(plan, jobs=4))
        self.assertGreaterEqual(rows["use"]["start_s"], rows["make"]["end_s"])

    def test_continue_on_error_only_blocks_dependents(self):
        plan = spec(step("bad", "raise SystemExit(3)"), step("child", "", "bad"), step("grandchild", "", "child"), step("free"))
        receipt = self.run_plan(plan, jobs=2)
        self.assertEqual(statuses(receipt), {"bad": "failed", "child": "blocked", "grandchild": "blocked", "free": "done"})
        self.assertEqual(receipt["summary"]["verdict"], "fail")
        self.assertTrue(verify_oneshot_receipt(receipt)[0])

    def test_fail_fast_stops_running_steps(self):
        os.mkfifo(self.tmp / "never")
        plan = spec(step("stuck", f"open({str(self.tmp / 'never')!r}).read()", timeout_s=30),
                    step("bad", "raise SystemExit(1)"), step("later", "", "stuck"))
        receipt = self.run_plan(plan, jobs=2, fail_fast=True)
        self.assertEqual(statuses(receipt), {"stuck": "cancelled", "bad": "failed", "later": "blocked"})
        self.assertLess(receipt["wall_seconds"], 20)

    def test_timeout_also_kills_grandchildren(self):
        os.mkfifo(self.tmp / "hold")
        child = f"open({str(self.tmp / 'hold')!r}).read()"
        code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
        row = by_id(self.run_plan(spec(step("slow", code, timeout_s=1))))["slow"]
        self.assertEqual((row["status"], row["exit_code"]), ("timeout", 124))
        self.assertLess(row["seconds"], 5)

    def test_a_step_is_only_done_when_its_check_passes(self):
        fake = "import sys; sys.stderr.write('Ran {} tests in 0.1s\\n\\nOK{}')"
        cases = {
            "expected 0": step("x", "raise SystemExit(1)"),
            "does not contain": step("x", "print('no')", check={"stdout_has": ["yes"]}),
            "was not written": step("x", outputs=["missing"]),
            "0 tests ran": step("x", check={"min_tests": 1}),
            "2 skipped": step("x", fake.format(2, " (skipped=2)"), check={"min_tests": 1}),
            "cannot start": {**step("x"), "argv": ["/no/such/program"]},
        }
        for message, one in cases.items():
            with self.subTest(message):
                row = by_id(self.run_plan(spec(one)))["x"]
                self.assertEqual(row["status"], "failed")
                self.assertIn(message, row["detail"])

    def test_edited_files_are_not_overwritten_without_force(self):
        plan, work = spec(write("w", {"a.txt": "ours"}), step("v", "", "w")), self.tmp / "mine"
        work.mkdir()
        (work / "a.txt").write_text("edited by hand")
        self.assertEqual(statuses(self.run_plan(plan, workdir=work))["w"], "failed")
        self.assertEqual((work / "a.txt").read_text(), "edited by hand")
        self.assertEqual(statuses(self.run_plan(plan, workdir=work, force=True))["w"], "done")

    def test_scaffold_does_not_follow_a_link_out_of_the_work_directory(self):
        work, outside = self.tmp / "work", self.tmp / "outside"
        work.mkdir(), outside.mkdir()
        (work / "sub").symlink_to(outside)
        receipt = self.run_plan(spec(write("w", {"sub/a": "x"}), step("v", "", "w")), workdir=work)
        self.assertEqual(statuses(receipt)["w"], "failed")
        self.assertEqual(list(outside.iterdir()), [])


class CacheTests(Workspace):
    def diamond(self, left="1", right="1"):
        read = "print(open('{}').read())"
        return spec(
            write("wl", {"l.txt": left}), write("wr", {"r.txt": right}),
            step("left", read.format("l.txt"), "wl", inputs=["l.txt"]),
            step("right", read.format("r.txt"), "wr", inputs=["r.txt"]),
            step("join", "", "left", "right"), step("apart"),
        )

    def hits(self, receipt):
        return {name for name, row in by_id(receipt).items() if row["cache"] == "hit"}

    def test_replay_does_not_write_through_a_link(self):
        code = "import os; open('new','w').write('made'); os.replace('new', 'out.txt')"
        make = spec(step("make", code, outputs=["out.txt"]))
        self.run_plan(make, workdir=self.tmp / "first")
        work, outside = self.tmp / "second", self.tmp / "outside.txt"
        work.mkdir()
        outside.write_text("mine")
        (work / "out.txt").symlink_to(outside)
        row = by_id(self.run_plan(make, workdir=work))["make"]
        self.assertNotEqual(row["cache"], "hit")
        self.assertEqual(((work / "out.txt").read_text(), outside.read_text()), ("made", "mine"))

    def test_second_run_replays_everything_with_the_same_results(self):
        cold, warm = self.run_plan(self.diamond()), self.run_plan(self.diamond())
        self.assertEqual(self.hits(cold), set())
        self.assertEqual(self.hits(warm), {"left", "right", "join", "apart"})
        self.assertEqual(warm["summary"]["executed"], 0)
        for name, row in by_id(cold).items():
            for part in ("stdout_sha256", "stderr_sha256", "result_sha256", "outputs"):
                self.assertEqual(row[part], by_id(warm)[name][part], (name, part))

    def test_one_changed_input_reruns_exactly_its_dependents(self):
        self.run_plan(self.diamond())
        after = self.run_plan(self.diamond(left="2"))
        self.assertEqual(self.hits(after), {"right", "apart"})
        self.assertEqual({n for n, r in by_id(after).items() if r["cache"] == "miss"}, {"left", "join"})

    def test_repo_file_environment_and_command_are_part_of_the_key(self):
        repo = self.tmp / "repo"
        repo.mkdir()
        (repo / "a").write_text("1")
        one = step("s", "print(open('a').read())", cwd="repo", inputs=["repo:a"], env_allow=["PATH", "ONESHOT_T"])
        plan = spec(one, repo=str(repo))
        self.run_plan(plan)
        self.assertEqual(self.hits(self.run_plan(plan)), {"s"})
        (repo / "a").write_text("2")
        self.assertEqual(self.hits(self.run_plan(plan)), set())
        with mock.patch.dict(os.environ, {"ONESHOT_T": "x"}):
            self.assertEqual(self.hits(self.run_plan(plan)), set())
        (repo / "a").write_text("1")
        self.assertEqual(self.hits(self.run_plan(plan)), {"s"})
        self.assertEqual(self.hits(self.run_plan(spec({**one, "argv": [PY, "-c", "pass"]}, repo=str(repo)))), set())

    def test_a_file_that_appears_later_changes_the_key(self):
        one = step("s", "import os; print(os.path.exists('maybe'))", inputs=["maybe"])
        work = self.tmp / "w"
        self.run_plan(spec(one), workdir=work)
        (work / "maybe").write_text("")
        self.assertEqual(self.hits(self.run_plan(spec(one), workdir=work)), set())

    def test_damaged_entries_are_misses(self):
        plan = spec(step("s", "print('real')"))
        key = by_id(self.run_plan(plan))["s"]["cache_key"]
        blob = self.cache / key[:2] / f"{key}.bin"
        good = blob.read_bytes()
        for damage in (good[:-1], good.replace(b"stdout", b"stdOut"), b""):
            blob.write_bytes(damage)
            receipt = self.run_plan(plan)
            self.assertEqual(by_id(receipt)["s"]["cache"], "miss")
            self.assertEqual(receipt["cache_stats"]["corruptions"], 1)
            self.assertEqual(blob.read_bytes(), good)
        # A well-formed entry whose content is nonsense is not served either.
        from software_factory.action_cache import ActionCache
        for nonsense in (b"[]", b'{"exit":0}', b'{"exit":1,"stdout":"","stderr":"","outputs":{}}'):
            ActionCache(self.cache).put(key, nonsense)
            self.assertEqual(by_id(self.run_plan(plan))["s"]["status"], "done")

    def test_failures_and_uncacheable_steps_always_run(self):
        plan = spec(step("bad", "raise SystemExit(1)"), step("live", cacheable=False))
        for _ in range(2):
            self.assertEqual(self.hits(self.run_plan(plan)), set())

    def test_no_cache_neither_reads_nor_writes(self):
        self.run_plan(self.diamond(), use_cache=False)
        self.assertFalse(self.cache.exists())
        self.run_plan(self.diamond())
        self.assertEqual(self.hits(self.run_plan(self.diamond(), use_cache=False)), set())

    def test_input_that_moves_during_the_run_is_not_stored(self):
        repo = self.tmp / "repo"
        repo.mkdir()
        (repo / "a").write_text("1")
        plan = spec(step("s", "open('a','a').write('+')", cwd="repo", inputs=["repo:a"]), repo=str(repo))
        self.assertEqual(by_id(self.run_plan(plan))["s"]["cache"], "input-moved")
        self.assertEqual(self.hits(self.run_plan(plan)), set())

    def test_a_file_a_step_changed_is_seen_by_the_next_step(self):
        repo = self.tmp / "repo"
        repo.mkdir()
        (repo / "a").write_text("1")
        read = "print(open('a').read())"
        plan = spec(step("before", "", cwd="repo", inputs=["repo:a"]),
                    step("change", "open('a','w').write('2')", "before", kind="run", cwd="repo", cacheable=False),
                    step("after", read, "change", cwd="repo", inputs=["repo:a"], check={"stdout_has": ["2"]}), repo=str(repo))
        planned = plan.receipt()["step_keys"]["after"]["cache_key"]
        first = by_id(self.run_plan(plan))["after"]
        self.assertEqual((first["status"], first["cache"]), ("done", "miss"))
        self.assertNotEqual(first["cache_key"], planned, "the key must come from the changed file, not the first listing")
        (repo / "a").write_text("1")
        self.assertEqual(self.hits(self.run_plan(plan)), {"before", "after"})

    def test_audit_finds_an_undeclared_read_and_refuses_to_store_it(self):
        plan = spec(write("w", {"told": "1", "untold": "2"}), step("sly", "open('told'); open('untold')", "w", inputs=["told"]))
        for _ in range(2):
            row = by_id(self.run_plan(plan, audit=True))["sly"]
            self.assertEqual([Path(p).name for p in row["audit"]["undeclared_reads"]], ["untold"])
            self.assertEqual(row["cache"], "undeclared-input")

    def test_steps_do_not_see_undeclared_or_secret_variables(self):
        show = step("s", "import os; print(sorted(os.environ))", env_allow=["PATH", "GITHUB_TOKEN"])
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "hidden", "ONESHOT_OTHER": "x"}):
            self.run_plan(spec({**show, "check": {"stdout_has": ["PATH"]}}))
            for name in ("GITHUB_TOKEN", "ONESHOT_OTHER"):
                row = by_id(self.run_plan(spec({**show, "check": {"stdout_has": [name]}})))["s"]
                self.assertEqual(row["status"], "failed", name)

    def test_replayed_text_names_the_current_work_directory(self):
        plan = spec(write("w", {"a": ""}), step("pwd", "import os; print(os.getcwd())", "w", inputs=["a"]))
        self.run_plan(plan)
        warm = self.run_plan(plan)
        want = oneshot._sha(f"{warm['workdir']}\n".encode())
        self.assertEqual((self.hits(warm), by_id(warm)["pwd"]["stdout_sha256"]), ({"pwd"}, want))


class ReceiptTests(Workspace):
    def setUp(self):
        super().setUp()
        self.plan = spec(write("w", {"a": "1"}), step("v", "", "w", inputs=["a"]), step("v2"))
        self.receipt = self.run_plan(self.plan)

    def reseal(self, receipt):
        for name in ("payload_sha256", "signature_hmac_sha256"):
            receipt.pop(name, None)
        return oneshot._seal(receipt, "")

    def rechain(self, receipt):
        prev = oneshot.CHAIN_GENESIS
        for link in receipt["chain"]:
            sha = oneshot._sha(oneshot._canonical(link["payload"]))
            link.update(prev_hash=prev, payload_sha256=sha, entry_hash=oneshot._sha(f"{prev}:{sha}".encode()))
            prev = link["entry_hash"]
        receipt["chain_head"] = prev
        return self.reseal(receipt)

    def assertBroken(self, receipt, message):
        ok, errors = verify_oneshot_receipt(receipt)
        self.assertFalse(ok)
        self.assertIn(message, "; ".join(errors))

    def test_a_real_receipt_verifies_after_a_round_trip(self):
        self.assertEqual(verify_oneshot_receipt(json.loads(json.dumps(self.receipt))), (True, []))

    def test_any_edit_breaks_the_digest(self):
        for name in ("wall_seconds", "plan_sha256", "workdir", "inputs_sha256", "chain_head"):
            changed = copy.deepcopy(self.receipt)
            changed[name] = "0"
            self.assertBroken(changed, "payload_sha256 mismatch")

    def test_editing_a_step_and_hashing_the_outside_again_breaks_the_chain(self):
        changed = copy.deepcopy(self.receipt)
        changed["chain"][1]["payload"]["seconds"] = 0.0
        self.assertBroken(self.reseal(changed), "payload tampered")
        reordered = copy.deepcopy(self.receipt)
        reordered["chain"].reverse()
        self.assertBroken(self.reseal(reordered), "broken chain link")
        dropped = copy.deepcopy(self.receipt)
        dropped["chain"].pop()
        self.assertBroken(self.reseal(dropped), "chain_head")

    def test_hashing_everything_again_still_has_to_add_up(self):
        lie = copy.deepcopy(self.receipt)
        lie["summary"]["critical_path_seconds"] = 0.001
        self.assertBroken(self.reseal(lie), "summary does not follow")
        lie = copy.deepcopy(self.receipt)
        lie["chain"][-1]["payload"]["status"] = "failed"
        self.assertBroken(self.rechain(lie), "check_passed contradicts")
        lie = copy.deepcopy(self.receipt)
        del lie["chain"][-1]
        self.assertBroken(self.rechain(lie), "one entry per planned step")
        lie = copy.deepcopy(self.receipt)
        lie["plan"]["steps"][1]["check"] = {}
        lie["plan"]["steps"][1]["argv"] = ["true"]
        self.assertBroken(self.reseal(lie), "plan_sha256 does not match")

    def test_garbage_is_invalid_not_a_crash(self):
        for junk in ([], {}, {"kind": "oneshot-run"}, {**self.receipt, "chain": [1]}, {**self.receipt, "summary": None}):
            self.assertFalse(verify_oneshot_receipt(junk)[0])

    def test_signing_key_catches_a_consistent_forgery(self):
        signed = self.run_plan(self.plan, signing_key="k")
        self.assertTrue(verify_oneshot_receipt(signed, signing_key="k")[0])
        self.assertFalse(verify_oneshot_receipt(signed, signing_key="other")[0])
        self.assertFalse(verify_oneshot_receipt(self.reseal(dict(signed)), signing_key="k")[0])

    def test_files_on_disk_can_be_checked_against_the_receipt(self):
        work = Path(self.receipt["workdir"])
        self.assertTrue(verify_oneshot_receipt(self.receipt, workdir=work)[0])
        (work / "a").write_text("changed")
        self.assertFalse(verify_oneshot_receipt(self.receipt, workdir=work)[0])

    def test_no_ratio_without_an_honest_baseline(self):
        slow = self.run_plan(self.plan, sequential=True, use_cache=False)
        fast = self.run_plan(self.plan, baseline=slow)
        self.assertEqual(fast["speedup"]["ratio"], round(slow["wall_seconds"] / fast["wall_seconds"], 2))
        self.assertIn("cache effect", fast["speedup"]["cause"])
        self.assertTrue(verify_oneshot_receipt(fast)[0])
        lie = copy.deepcopy(fast)
        lie["speedup"]["ratio"] = 100.0
        self.assertBroken(self.reseal(lie), "ratio does not follow")

        other = spec(write("w", {"a": "2"}), step("v", "", "w", inputs=["a"]), step("v2"))
        tampered = {**slow, "wall_seconds": 999.0}
        for baseline, reason in (
            (None, "no sequential"), (self.receipt, "--sequential --no-cache"), (tampered, "mismatch"),
            (self.run_plan(other, sequential=True, use_cache=False), "different plan"),
        ):
            speedup = self.run_plan(self.plan, baseline=baseline)["speedup"]
            self.assertFalse(speedup["measured"])
            self.assertNotIn("ratio", speedup)
            self.assertIn(reason, speedup["reason"])


class CommandLineTests(Workspace):
    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = oneshot.main([str(a) for a in args])
        return code, out.getvalue(), err.getvalue()

    def test_plan_run_verify_round_trip_and_exit_codes(self):
        source = self.tmp / "spec.json"
        source.write_text(json.dumps({"problem": "p", "steps": [step("a", "print(1)")]}))
        saved, receipt = self.tmp / "plan.json", self.tmp / "r.json"
        self.assertEqual(self.call("plan", source, "--out", saved)[0], 0)
        self.assertEqual(self.call("run", saved, "--cache-dir", self.cache, "--receipt", receipt)[0], 0)
        self.assertEqual(self.call("verify-receipt", receipt)[0], 0)
        self.assertEqual(self.call("verify-receipt", saved)[0], 0)
        receipt.write_text(receipt.read_text().replace('"verdict": "pass"', '"verdict": "fail"'))
        self.assertEqual(self.call("verify-receipt", receipt)[0], 1)

        source.write_text(json.dumps({"problem": "p", "steps": [step("a", "raise SystemExit(1)")]}))
        self.assertEqual(self.call("run", source, "--no-cache", "--receipt", receipt)[0], 1)
        source.write_text("{")
        code, _, err = self.call("run", source)
        self.assertEqual((code, "Traceback" in err), (2, False))
        code, out, _ = self.call("run", "water the plants", "--no-cache", "--receipt", receipt, "--workdir", self.tmp / "g")
        self.assertEqual(code, 3)
        self.assertIn("NOT solved", out)

    def test_factory_command_line_reaches_oneshot(self):
        done = subprocess.run([sys.executable, "-m", "software_factory", "oneshot", "templates"], capture_output=True,
                              text=True, cwd=oneshot.FACTORY_ROOT)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("csv-dedupe", done.stdout)


class CsvTemplateTests(unittest.TestCase):
    """One shared set of runs, because each run executes the whole scaffolded project."""

    @classmethod
    def setUpClass(cls):
        holder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(holder.cleanup)
        cls.tmp = Path(holder.name).resolve()
        cls.data = cls.tmp / "people.csv"
        cls.data.write_text("email,name\nx@a,X\ny@a,Y\nx@a,X again\n")
        cls.plan = plan_problem(f"dedupe {cls.data} by email")
        cls.old = execute_plan(cls.plan, workdir=cls.tmp / "old", sequential=True, use_cache=False)
        options = {"cache_dir": cls.tmp / "cache", "baseline": cls.old}
        cls.cold = execute_plan(cls.plan, workdir=cls.tmp / "cold", audit=True, **options)
        cls.warm = execute_plan(cls.plan, workdir=cls.tmp / "warm", **options)

    def test_every_mode_passes_and_its_receipt_verifies(self):
        for receipt in (self.old, self.cold, self.warm):
            self.assertEqual(receipt["summary"]["verdict"], "pass", [r for r in by_id(receipt).values() if not r["check_passed"]])
            self.assertEqual(verify_oneshot_receipt(receipt, workdir=receipt["workdir"]), (True, []))
        self.assertIn("14 tests ran, 0 skipped", by_id(self.old)["unit-tests"]["detail"])

    def test_parallel_and_replayed_runs_give_the_same_results_as_the_old_way(self):
        # Shield prints a digest that depends on the absolute path it scanned, so its text differs per folder.
        def results(receipt):
            return {name: row["result_sha256"] for name, row in by_id(receipt).items() if name != "security-scan"}

        self.assertEqual(results(self.cold), results(self.old))
        self.assertEqual(results(self.warm), results(self.old))
        self.assertEqual({by_id(r)["security-scan"]["exit_code"] for r in (self.old, self.cold, self.warm)}, {0})
        self.assertEqual(self.old["summary"]["peak_parallel"], 1)
        self.assertEqual(self.warm["summary"]["executed"], 1, "only git-init is never replayed")

    def test_declared_inputs_cover_every_file_the_steps_read(self):
        for name, row in by_id(self.cold).items():
            if row["kind"] != "scaffold" and name != "git-init":
                self.assertGreater(row["audit"]["python_events"], 0, name)
            self.assertEqual((row.get("audit") or {}).get("undeclared_reads", []), [], name)

    def test_the_real_file_is_cleaned_and_left_untouched(self):
        for folder in ("old", "cold", "warm"):
            self.assertEqual((self.tmp / folder / "deduped.csv").read_text(), "email,name\nx@a,X\ny@a,Y\n")
        self.assertEqual(self.data.read_text().count("\n"), 4)

    def test_a_broken_tool_cannot_pass_and_never_touches_the_real_file(self):
        broken = []
        for one in self.plan.steps:
            if one.id == "write-tool":
                source = one.files["csv_dedupe.py"]
                bug = source.replace("cells = [cell.casefold() for cell in cells]", "cells = [cell.upper()[:3] for cell in cells]")
                self.assertNotEqual(source, bug)
                one = dataclasses.replace(one, files={"csv_dedupe.py": bug})
            broken.append(one)
        receipt = execute_plan(dataclasses.replace(self.plan, steps=tuple(broken)), workdir=self.tmp / "bug",
                               cache_dir=self.tmp / "cache", baseline=self.old)
        rows = by_id(receipt)
        self.assertEqual((receipt["summary"]["verdict"], rows["oracle"]["status"]), ("fail", "failed"))
        self.assertEqual(rows["doctor"]["cache"], "hit", "the doctor does not depend on the tool")
        self.assertIn(rows["clean-file"]["status"], ("blocked", "skipped"))
        self.assertFalse((self.tmp / "bug" / "deduped.csv").exists())
        self.assertFalse(receipt["speedup"]["measured"])

    def test_bad_requests_are_explained(self):
        with self.assertRaisesRegex(PlanError, "no column phone; it has email, name"):
            plan_problem("dedupe csv", input_csv=str(self.data), key=["phone"])
        with self.assertRaisesRegex(PlanError, "cannot read"):
            plan_problem("dedupe csv", input_csv=str(self.tmp / "none.csv"))


class OtherTemplateTests(Workspace):
    def test_duplicate_file_finder_passes_its_own_run(self):
        receipt = self.run_plan(plan_problem("find duplicate files in a folder"), audit=True)
        self.assertEqual(receipt["summary"]["verdict"], "pass", [r for r in by_id(receipt).values() if not r["check_passed"]])
        self.assertEqual([r["audit"]["undeclared_reads"] for r in by_id(receipt).values() if "audit" in r and r["audit"]["undeclared_reads"]], [])


class ChangeTemplateTests(Workspace):
    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        files = {
            "pkg/__init__.py": "", "pkg/low.py": "X = 1\n", "pkg/high.py": "from .low import X\n", "pkg/lone.py": "Y = 2\n",
            "tests/test_high.py": "import unittest\nfrom pkg.high import X\n\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertEqual(X, 1)\n\n    def test_y(self):\n        self.assertTrue(X)\n",
            "tests/test_lone.py": "import unittest\nfrom pkg import lone\n\nclass T(unittest.TestCase):\n    def test_y(self):\n        self.assertEqual(lone.Y, 2)\n",
            "tests/test_self.py": "import unittest\nHERE = __file__\n\nclass T(unittest.TestCase):\n    def test_z(self):\n        self.assertTrue(HERE)\n",
        }
        for rel, text in files.items():
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(text)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)

    def closure(self, name):
        files, reason = import_closure(self.repo, self.repo / "tests" / name)
        return {p.relative_to(self.repo).as_posix() for p in files}, reason

    def test_import_closure_follows_every_form_and_admits_what_it_cannot_see(self):
        self.assertEqual(self.closure("test_high.py"), ({"tests/test_high.py", "pkg/__init__.py", "pkg/high.py", "pkg/low.py"}, ""))
        self.assertEqual(self.closure("test_lone.py")[0], {"tests/test_lone.py", "pkg/__init__.py", "pkg/lone.py"})
        self.assertIn("__file__", self.closure("test_self.py")[1])
        (self.repo / "tests/test_sub.py").write_text("ARGS = ['-m', 'pkg']\n")
        self.assertIn("names 'pkg'", self.closure("test_sub.py")[1])

    def test_only_tests_that_reach_the_change_are_selected(self):
        self.assertEqual(select_tests(self.repo, {"pkg/low.py"}), (["test_high"], []))
        self.assertEqual(select_tests(self.repo, {"pkg/__init__.py"}, limit=1), (["test_lone"], ["test_high"]))

    def test_editing_a_module_reruns_only_the_tests_that_import_it(self):
        full = plan_for("verify change", template="verify-change", repo=str(self.repo), tests=["test_high", "test_lone", "test_self"])
        tests = dataclasses.replace(full, steps=tuple(s for s in full.steps if s.id.startswith("test:")))
        self.assertEqual(self.run_plan(tests)["summary"]["verdict"], "pass")
        self.assertEqual(self.run_plan(tests)["summary"]["cache_hits"], 3)
        (self.repo / "pkg/low.py").write_text("X = 1  # edited\n")
        rows = by_id(self.run_plan(tests))
        self.assertEqual({n: r["cache"] for n, r in rows.items()},
                         {"test:test_high": "miss", "test:test_lone": "hit", "test:test_self": "miss"})

    def test_tests_that_assert_on_time_run_alone(self):
        (self.repo / "tests/test_quick.py").write_text("import unittest\nclass T(unittest.TestCase):\n def test_a(self): self.assertLess({'latency_ms': 1}['latency_ms'], 10)\n")
        plan = plan_for("verify change", template="verify-change", repo=str(self.repo), tests=["test_high", "test_quick"])
        self.assertEqual({s.id for s in plan.steps if s.exclusive}, {"test:test_quick"})
        self.assertTrue(any("test_quick asserts on timing" in note for note in plan.notes))

    def test_splitting_keeps_every_test_or_refuses(self):
        self.assertEqual(split_test_module(self.repo / "tests/test_high.py"), ["T.test_x", "T.test_y"])
        shared = self.repo / "tests/test_shared.py"
        for text in ("def setUpModule(): pass\n", "class Base(unittest.TestCase):\n def test_a(self): pass\nclass B(Base): pass\n",
                     "class M(Mixin, unittest.TestCase):\n def test_a(self): pass\n"):
            shared.write_text("import unittest\n" + text)
            self.assertEqual(split_test_module(shared), [])

    def test_unknown_test_module_and_outside_scan_are_plan_errors(self):
        for options in ({"tests": ["test_none"]}, {"scan": ["../x.py"], "tests": ["test_high"]}):
            with self.assertRaises(PlanError):
                plan_for("verify change", template="verify-change", repo=str(self.repo), **options)


if __name__ == "__main__":
    unittest.main()
