"""WP6: a written rule counts only when evidence proves itself in this run."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from pathlib import Path

from software_factory import memory_audit as audit_mod
from software_factory.cli import main
from software_factory.config import ConfigError
from software_factory.findings import Verdict
from software_factory.mcp_server import TOOLS

RULES_TOML = """schema_version = "1.0"

[[rules]]
id = "SF-NO-PRINT"
engine = "regex"
scope = "diff_added"
severity = "error"
file_globs = ["**/*.py"]
patterns = ['\\bprint\\(']
message = "Library code must use the logger."
test_positive = "print(1)\\n"
test_negative = "log.info(1)\\n"

[[rules]]
id = "SF-WARN-ONLY"
engine = "regex"
scope = "diff_added"
severity = "warning"
file_globs = ["**/*.py"]
patterns = ['\\beval\\(']
message = "Avoid eval."
test_positive = "eval(1)\\n"
test_negative = "int(1)\\n"

[[rules]]
id = "SF-NO-SAMPLE"
engine = "regex"
scope = "diff_added"
severity = "error"
file_globs = ["**/*.py"]
patterns = ['\\bexec\\(']
message = "Never exec."
test_positive = ""
test_negative = "int(1)\\n"
"""

CALC = "def double(value: int) -> int:\n    return value * 2\n"

TESTS = """import unittest
from unittest import mock

from software_factory import calc


class CalcTests(unittest.TestCase):
    def test_double(self) -> None:
        self.assertEqual(calc.double(2), 4)

    def test_hollow(self) -> None:
        with mock.patch.object(calc, "double", return_value=4):
            self.assertEqual(calc.double(2), 4)

    def test_literal(self) -> None:
        self.assertTrue(bool("x"))
"""

# Built in two pieces so the diff-weakening guard does not read this fixture as a skip in the real suite.
TESTS += """
    @unittest.""" """skip("later")
    def test_skipped(self) -> None:
        self.assertEqual(calc.double(2), 4)
"""

PROBE = 'file = "software_factory/calc.py"\nfind = "value * 2"\nreplace = "value * 3"\n'
SOON = (date.today() + timedelta(days=20)).isoformat()


def _git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True)


class AuditCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "main")
        self.write(".factory/rules.toml", RULES_TOML)
        self.write("software_factory/__init__.py", "")
        self.write("software_factory/calc.py", CALC)
        self.write("tests/__init__.py", "")
        self.write("tests/test_calc.py", TESTS)
        self.entries: list[str] = []

    def write(self, rel: str, text: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self) -> None:
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "c")

    def rules_file(self, *lines: str) -> None:
        self.write("AGENTS.md", "# Rules\n\n" + "".join(f"- {line}\n" for line in lines))

    def entry(self, rule_id: str, text: str, *evidence: str, status: str = "check", reason: str = "",
              review_by: str = "", probe: str = "") -> None:
        norm = audit_mod.normalize_text(text)
        block = [
            "[[rule]]", f'id = "{rule_id}"', 'source = "AGENTS.md"', f"text = {json.dumps(norm)}",
            f'text_sha = "{audit_mod.text_sha(norm)}"', f'status = "{status}"',
            f"evidence = {json.dumps(list(evidence))}", f'reason = "{reason}"', f'review_by = "{review_by}"',
        ]
        if probe:
            block += ["[[rule.probe]]", f'evidence = "{evidence[0]}"', probe]
        self.entries.append("\n".join(block) + "\n")
        self.write(".factory/memory.toml", 'schema = "sf-memory/1"\n\n' + "\n".join(self.entries))

    def audit(self, **kwargs: bool) -> audit_mod.AuditReport:
        return audit_mod.audit(self.repo, **kwargs)

    def status(self, report: audit_mod.AuditReport, rule_id: str) -> str:
        return next(r.status for r in report.rules if r.id == rule_id)

    def ids(self, report: audit_mod.AuditReport) -> set[str]:
        return {f.rule_id for f in report.findings}


class ParsingTests(AuditCase):
    FIXTURE = """# Guide

## Commands

- Run demo: `python3 -m software_factory demo`
- Doctor: `python3 -m software_factory doctor --fail-under 80`
- Bench: `python3 -m software_factory bench --repo .`
- Models: `python3 -m software_factory models`
- Heal: `sf heal demo`
- Recall: `sf recall demo --repo .`

```
- never counted, this is fenced
```

## Map

- Engine: `engine.py`, `router.py`

## Rules

- Never leak secrets.
- Keep modules deep and cohesive,
  and never add dependencies.
- Gates decide, models advise.
"""

    def test_unit_count_is_reproducible(self) -> None:
        units = audit_mod.extract_units("AGENTS.md", self.FIXTURE)
        kinds = [u.kind for u in units]
        self.assertEqual((kinds.count("command"), kinds.count("rule"), kinds.count("map")), (6, 3, 1), units)

    def test_rule_disguised_as_command(self) -> None:
        units = audit_mod.extract_units("AGENTS.md", "- You must always run: `sf check --full`\n")
        self.assertEqual([u.kind for u in units], ["rule"])

    def test_sentences_outside_lists(self) -> None:
        units = audit_mod.extract_units("S.md", "Nothing to see. You must never push.\nTables follow.\n")
        self.assertEqual([u.text for u in units], ["You must never push."])

    def test_unknown_key_is_an_error(self) -> None:
        with self.assertRaises(ConfigError):
            audit_mod.parse_memory_toml('schema = "sf-memory/1"\n[[rule]]\nid = "a"\nevidnce = []\n')

    def test_two_entries_for_one_rule_is_an_error(self) -> None:
        self.rules_file("Never push.")
        self.entry("a", "Never push.")
        self.entry("b", "Never push.")
        with self.assertRaises(ConfigError):
            self.audit()

    def test_repeated_id_is_an_error(self) -> None:
        self.rules_file("Never push.")
        self.entry("a", "Never push.")
        self.entry("a", "Never push.")
        with self.assertRaises(ConfigError):
            self.audit()


class EvidenceTests(AuditCase):
    RULE = "Never print from library code."

    def test_similarity_never_enforces(self) -> None:
        self.rules_file("Always double the value.")
        report = self.audit()
        self.assertEqual([r.status for r in report.rules], ["unregistered"])
        self.assertEqual(report.score["prose_only"], 1)

    def test_ban_link_needs_error_severity_and_samples(self) -> None:
        self.rules_file(self.RULE, "Never use eval.", "Never use exec.")
        self.entry("ok", self.RULE, "ban:SF-NO-PRINT")
        self.entry("warn", "Never use eval.", "ban:SF-WARN-ONLY")
        self.entry("nosample", "Never use exec.", "ban:SF-NO-SAMPLE")
        report = self.audit()
        self.assertEqual([self.status(report, i) for i in ("ok", "warn", "nosample")], ["probed", "broken", "broken"])
        self.assertIn("SF-MEM-BROKEN", self.ids(report))
        self.assertEqual(report.verdict, Verdict.REJECTED)

    def test_type_link_runs_the_bad_samples(self) -> None:
        self.rules_file("Never mix up run ids.", "Never mix up order ids.")
        self.entry("t", "Never mix up run ids.", "type:RunId")
        self.entry("u", "Never mix up order ids.", "type:NoSuchType")
        report = self.audit()
        self.assertEqual([self.status(report, "t"), self.status(report, "u")], ["probed", "broken"])

    def test_real_test_is_linked(self) -> None:
        self.rules_file("Doubling must return twice the value.")
        self.entry("d", "Doubling must return twice the value.", "test:tests/test_calc.py::CalcTests::test_double")
        self.assertEqual(self.status(self.audit(), "d"), "linked")

    def test_deleted_test_breaks_link(self) -> None:
        self.rules_file("Doubling must return twice the value.")
        self.entry("d", "Doubling must return twice the value.", "test:tests/test_calc.py::CalcTests::test_gone")
        report = self.audit()
        self.assertEqual(self.status(report, "d"), "broken")
        self.assertIn("SF-MEM-BROKEN", self.ids(report))

    def test_skipped_test_breaks_link(self) -> None:
        self.rules_file("Doubling must return twice the value.")
        self.entry("d", "Doubling must return twice the value.", "test:tests/test_calc.py::CalcTests::test_skipped")
        self.assertEqual(self.status(self.audit(), "d"), "broken")

    def test_assert_true_literal_is_not_linked(self) -> None:
        self.rules_file("Doubling must return twice the value.")
        self.entry("d", "Doubling must return twice the value.", "test:tests/test_calc.py::CalcTests::test_literal")
        self.assertEqual(self.status(self.audit(), "d"), "broken")

    def test_gate_check_and_unwired_links(self) -> None:
        self.write("factory.toml", '[gates]\nlint_cmd = "python3 -m software_factory check lint"\n')
        self.rules_file("Never ship lint.", "Never ship secrets.", "Always scan hotspots.", "Never frob.")
        self.entry("g", "Never ship lint.", "gate:lint")
        self.entry("c", "Never ship secrets.", "check:secrets")
        self.entry("u", "Always scan hotspots.", "unwired:fast scan")
        self.entry("x", "Never frob.", "check:lang")
        report = self.audit()
        self.assertEqual([self.status(report, i) for i in "gcux"], ["linked", "linked", "unwired", "broken"])
        self.assertEqual(report.score["unwired"], 1)

    def test_gate_evidence_must_name_a_gate(self) -> None:
        settings = ("gate_timeout_s", "sandbox_network", "rules_file", "sandbox_cpu_seconds", "extra_cmds")
        texts = [f"Never ship number {i}." for i in range(len(settings))]
        self.write("factory.toml", '[gates]\nban_guard = true\nextra_cmds = ["true"]\n')
        self.rules_file(*texts, "Never ship a ban.")
        for name, text in zip(settings, texts):
            self.entry(name, text, f"gate:{name}")
        self.entry("real", "Never ship a ban.", "gate:ban_guard")
        report = self.audit()
        self.assertEqual({self.status(report, name) for name in settings}, {"broken"})
        self.assertEqual(self.status(report, "real"), "linked")

    def test_evidence_reuse_cap(self) -> None:
        texts = ["Never print one.", "Never print two.", "Never print three."]
        self.rules_file(*texts)
        for index, text in enumerate(texts):
            self.entry(f"r{index}", text, "ban:SF-NO-PRINT")
        report = self.audit()
        self.assertEqual([self.status(report, f"r{i}") for i in range(3)], ["probed", "probed", "prose"])


class ProbeTests(AuditCase):
    RULE = "Doubling must return twice the value."

    def test_probe_confirms_real_test(self) -> None:
        self.rules_file(self.RULE)
        self.entry("d", self.RULE, "test:tests/test_calc.py::CalcTests::test_double", probe=PROBE)
        self.commit()
        self.assertEqual(self.status(self.audit(probe=True), "d"), "probed")
        self.assertEqual(self.status(self.audit(), "d"), "linked")
        self.assertIn("value * 2", (self.repo / "software_factory/calc.py").read_text())

    def test_probe_that_only_breaks_the_syntax_proves_nothing(self) -> None:
        self.rules_file(self.RULE)
        self.entry("d", self.RULE, "test:tests/test_calc.py::CalcTests::test_double", probe=(
            'file = "software_factory/calc.py"\nfind = "value * 2"\nreplace = "value * ("\n'))
        self.commit()
        self.assertEqual(self.status(self.audit(probe=True), "d"), "broken")

    def test_probe_that_only_breaks_the_import_proves_nothing(self) -> None:
        self.rules_file(self.RULE)
        self.entry("d", self.RULE, "test:tests/test_calc.py::CalcTests::test_double", probe=(
            'file = "software_factory/calc.py"\nfind = "def double"\nreplace = "import nowhere_at_all\\ndef double"\n'))
        self.commit()
        self.assertEqual(self.status(self.audit(probe=True), "d"), "broken")

    def test_probe_detects_hollow_test(self) -> None:
        self.rules_file(self.RULE)
        self.entry("d", self.RULE, "test:tests/test_calc.py::CalcTests::test_hollow", probe=PROBE)
        self.commit()
        report = self.audit(probe=True)
        self.assertEqual(self.status(report, "d"), "broken")
        self.assertIn("SF-MEM-HOLLOW", self.ids(report))


class LifecycleTests(AuditCase):
    RULE = "Never push a commit without running the whole test suite first."

    def test_typo_fix_is_drift_not_loss(self) -> None:
        self.rules_file(self.RULE.replace("suite", "suit"))
        self.entry("p", self.RULE.replace("suite", "suit"), "ban:SF-NO-PRINT")
        before = self.audit().score
        self.rules_file(self.RULE)
        after = self.audit()
        self.assertTrue(next(r for r in after.rules if r.id == "p").drifted)
        self.assertEqual(after.score, before)
        self.rules_file("Always squash before merging into the release branch.")
        rewritten = self.audit()
        self.assertEqual(sorted(r.status for r in rewritten.rules), ["orphan", "unregistered"])
        self.assertIn("SF-MEM-ORPHAN", self.ids(rewritten))

    def test_never_to_sometimes_is_orphan(self) -> None:
        self.rules_file(self.RULE)
        self.entry("p", self.RULE, "ban:SF-NO-PRINT")
        self.rules_file(self.RULE.replace("Never", "Sometimes"))
        self.assertEqual(self.status(self.audit(), "p"), "orphan")

    def test_dropped_rule(self) -> None:
        self.rules_file(self.RULE, "Never print from library code.")
        self.entry("p", "Never print from library code.", "ban:SF-NO-PRINT")
        self.commit()
        self.assertNotIn("SF-MEM-RULE-DROPPED", self.ids(self.audit()))
        self.rules_file("Never print from library code.")
        self.assertIn("SF-MEM-RULE-DROPPED", self.ids(self.audit()))

    def test_link_and_reattest(self) -> None:
        self.rules_file(self.RULE)
        rule_id = self.audit().rules[0].id
        audit_mod.link(self.repo, rule_id, "ban:SF-NO-PRINT")
        self.assertEqual(self.status(self.audit(), rule_id), "probed")
        self.rules_file(self.RULE.replace("whole", "entire"))
        with self.assertRaises(ValueError):
            audit_mod.link(self.repo, rule_id, "ban:SF-NO-PRINT")
        audit_mod.link(self.repo, rule_id, reattest=True)
        self.assertFalse(self.audit().rules[0].drifted)


class ScoreTests(AuditCase):
    def test_score_formula(self) -> None:
        unit = audit_mod.extract_units("AGENTS.md", "- Never x.\n")[0]
        statuses = ["probed"] * 2 + ["linked"] * 3 + ["judgment"] + ["prose"] * 4
        rules = [audit_mod.RuleStatus(f"r{i}", unit, s, (), "") for i, s in enumerate(statuses)]
        totals = audit_mod.score(rules)
        self.assertEqual((totals["enforceable"], totals["determinism_bps"], totals["prose_only"]), (9, 3888, 4))

    def test_commands_do_not_enter_score(self) -> None:
        self.rules_file("Never print from library code.")
        self.entry("p", "Never print from library code.", "ban:SF-NO-PRINT")
        before = self.audit().score
        self.rules_file("Never print from library code.", "Demo: `python3 -m software_factory demo`")
        self.entry("cmd", "Demo: `python3 -m software_factory demo`", "ban:SF-NO-PRINT")
        after = self.audit()
        self.assertEqual(after.score["determinism_bps"], before["determinism_bps"])
        self.assertEqual(after.score["rules"], before["rules"])

    def _judged(self, judged: int, review_by: str = SOON) -> audit_mod.AuditReport:
        texts = [f"Never do thing number {i}." for i in range(10)]
        self.rules_file(*texts)
        for index, text in enumerate(texts[:judged]):
            self.entry(f"j{index}", text, status="judgment", reason="taste", review_by=review_by)
        return self.audit()

    def test_judgment_cap_passes_at_three_of_ten(self) -> None:
        self.assertNotIn("SF-MEM-JUDGMENT", self.ids(self._judged(3)))

    def test_judgment_cap_fails_at_four_of_ten(self) -> None:
        self.assertIn("SF-MEM-JUDGMENT", self.ids(self._judged(4)))

    def test_expired_review_date_fails(self) -> None:
        report = self._judged(1, (date.today() - timedelta(days=1)).isoformat())
        self.assertIn("SF-MEM-EXPIRED", self.ids(report))
        self.assertEqual(report.verdict, Verdict.REJECTED)

    def test_contradicted_waiver_expires(self) -> None:
        self.rules_file("Never print from library code.")
        self.entry("k", "Never print from library code.", status="contradicted", reason="old code", review_by=SOON)
        self.assertEqual(self.audit().verdict, Verdict.WIN)
        self.entries.clear()
        self.entry("k", "Never print from library code.", status="contradicted", reason="old code",
                   review_by=(date.today() - timedelta(days=1)).isoformat())
        self.assertEqual(self.audit().verdict, Verdict.REJECTED)

    def test_prose_and_score_baselines(self) -> None:
        self.rules_file("Never one.", "Never two.")
        self.write(".factory/ratchets.toml",
                   'schema = "sf-ratchets/1"\n[metrics.memory_prose_only]\ndirection = "down"\nvalue = 1\n'
                   '[metrics.memory_determinism_bps]\ndirection = "up"\nvalue = 5000\n')
        self.assertLessEqual({"SF-MEM-PROSE", "SF-MEM-SCORE"}, self.ids(self.audit()))

    def test_truncation_risk(self) -> None:
        self.write("AGENTS.md", "word " * 1400)
        self.assertIn("SF-MEM-TRUNCATION", self.ids(self.audit()))

    def test_unregistered_fails_when_registration_is_required(self) -> None:
        self.rules_file("Never push.")
        self.write("factory.toml", "[memory]\nrequire_registration = true\n")
        self.assertIn("SF-MEM-UNREGISTERED", self.ids(self.audit()))


class DocsAndCliTests(AuditCase):
    def cli(self, *argv: str) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["memory", argv[0], "--repo", str(self.repo), *argv[1:]])
        return code, out.getvalue() + err.getvalue()

    def docs(self) -> set[str]:
        policy = audit_mod.snapshot_from_worktree(self.repo)
        return {f.rule_id for f in audit_mod.docs_findings(self.repo, policy)}

    def test_mcp_block_matches_tools(self) -> None:
        self.write("SKILL.md", "# Skill\n\n<!-- sf:generated mcp-tools -->\nsix tools\n<!-- /sf:generated -->\n")
        self.assertIn("SF-DOC-SYNC", self.docs())
        self.assertEqual(self.cli("render", "--check")[0], 1)
        self.assertEqual(self.cli("render", "--write")[0], 0)
        listed = [ln for ln in (self.repo / "SKILL.md").read_text().splitlines() if ln.startswith("- `")]
        self.assertEqual(len(listed), len(TOOLS))
        self.assertNotIn("SF-DOC-SYNC", self.docs())
        self.assertEqual(self.cli("render", "--check")[0], 0)

    def test_unknown_command_in_agents_md_fails(self) -> None:
        self.rules_file("Frob: `sf frobnicate`")
        self.assertIn("SF-DOC-CMD", self.docs())
        self.rules_file("Heal: `sf heal demo`")
        self.assertNotIn("SF-DOC-CMD", self.docs())

    def test_missing_mapped_path_fails(self) -> None:
        self.rules_file("Core: `calc.py`, `ghost.py`")
        self.assertIn("SF-DOC-PATH", self.docs())

    def test_audit_json_fail_under_and_sample(self) -> None:
        self.rules_file("Never print from library code.", "Doubling must return twice the value.")
        self.entry("p", "Never print from library code.", "ban:SF-NO-PRINT")
        self.entry("d", "Doubling must return twice the value.", "test:tests/test_calc.py::CalcTests::test_double")
        code, output = self.cli("audit", "--format", "json", "--sample", "2", "--seed", "7")
        self.assertEqual(code, 0, output)
        data = json.loads(output)
        self.assertEqual(data["schema"], "sf-memory-audit/1")
        self.assertEqual(data["score"]["determinism_bps"], 7500)
        self.assertEqual(sorted(row["id"] for row in data["sample"]), ["d", "p"])
        self.assertIn("calc.double(2)", next(r["evidence_source"] for r in data["sample"] if r["id"] == "d"))
        self.assertEqual(self.cli("audit", "--fail-under", "8000")[0], 1)

    def test_suggest_changes_nothing(self) -> None:
        self.rules_file("Never call `eval` here.")
        code, output = self.cli("suggest")
        self.assertEqual(code, 0, output)
        self.assertIn("rung: ban", output)
        self.assertFalse((self.repo / ".factory/memory.toml").exists())


if __name__ == "__main__":
    unittest.main()
